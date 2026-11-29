"""DCS / OUC-CGE: automated "fun-fact" tests (dataset properties, no deep model).

Needs: outputs/ouc_cge/data/clips.csv (audit) and <scan>/scan.csv + <scan>/frames/ (ouc_cge_scan.py).

Tests (plain words):
  T1 format      Does the file format (resolution) give the label away?
  T2 thumbnail   Can a 16x9-pixel thumbnail of ONE frame predict the label? (1-NN and random forest,
                 official split). If yes, a model can score by recognising the recording, not engagement.
  T3 neighbours  For each test clip: how close is its nearest train clip, and does it share the label?
  T4 id order    Are clip numbers (viewN) in time order? (neighbouring numbers look alike vs random pairs)
  T5 scenes      Group clips into "scenes" (same room + camera + seating) by clustering the thumbnails.
                 How mixed are the labels inside one scene?
  T6 grouped     Re-test thumbnail / file-property / motion models when whole scenes are held out
                 (GroupKFold) vs a random per-clip 5-fold. The drop = how much the per-clip split inflates scores.
  T7 motion      Does simple motion (pixel change) differ between levels?

Usage: python scripts/dcs/ouc_cge_tests.py --clips outputs/ouc_cge/data/clips.csv --scan <scan dir>
       --out outputs/dcs/ouc_cge --fig docs/dcs/figures/ouc_cge [--k-scenes 40]
"""
import argparse
import json
import os
import re

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

LEVELS = ["low", "mid", "high"]
COLORS = {"low": "#d1495b", "mid": "#edae49", "high": "#00798c"}
SEED = 0


def mf1(y, p):
    return float(f1_score(y, p, average="macro"))


def load(a):
    clips = pd.read_csv(a.clips)
    scan = pd.read_csv(os.path.join(a.scan, "scan.csv"))
    df = clips.merge(scan, on="clip_id", how="inner")
    df = df[df["ok"] == 1].copy()
    df["num"] = df["stem"].str.extract(r"(\d+)").astype(int)
    df["y"] = df["level"].map({l: i for i, l in enumerate(LEVELS)})
    df["fmt"] = df["width"].astype(str) + "x" + df["height"].astype(str)
    df["bps"] = df["bytes"] / df["duration_s"].clip(lower=0.1)
    sig_cols = [c for c in df.columns if c.startswith("sig_")]
    return df.reset_index(drop=True), sig_cols


def t1_format(df, R, fig):
    tab = pd.crosstab(df["fmt"], df["level"])[LEVELS]
    R["T1_format_by_level"] = tab.to_dict(orient="index")
    pure = {f: LEVELS[int(np.argmax(r))] for f, r in tab.iterrows() if (r > 0).sum() == 1}
    R["T1_formats_with_one_level"] = pure
    ax = tab.plot(kind="barh", stacked=True, color=[COLORS[l] for l in LEVELS], figsize=(7, 3))
    ax.set_xscale("log")
    ax.set_xlabel("clips (log scale)")
    ax.set_title("OUC-CGE: video resolution by engagement level")
    plt.tight_layout()
    plt.savefig(os.path.join(fig, "t1_format_by_level.png"), dpi=130)
    plt.close()


def thumbs(df, sig_cols):
    X = df[sig_cols].to_numpy(np.float32) / 255.0
    return X


def t2_thumbnail(df, X, R):
    tr, te, va = (df["split"] == s for s in ["train", "test", "val"])
    out = {}
    knn = KNeighborsClassifier(1).fit(X[tr], df.y[tr])
    for name, m in [("val", va), ("test", te)]:
        p = knn.predict(X[m])
        out[f"1nn_{name}"] = {"acc": float(accuracy_score(df.y[m], p)), "macro_f1": mf1(df.y[m], p)}
    rf = RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced").fit(X[tr], df.y[tr])
    for name, m in [("val", va), ("test", te)]:
        p = rf.predict(X[m])
        out[f"rf_{name}"] = {"acc": float(accuracy_score(df.y[m], p)), "macro_f1": mf1(df.y[m], p)}
    R["T2_thumbnail_official_split"] = out


def t3_neighbours(df, X, R, fig, a):
    tr = (df["split"] == "train").to_numpy()
    te = (df["split"] == "test").to_numpy()
    Xtr, Xte = X[tr], X[te]
    from sklearn.neighbors import NearestNeighbors
    dist, idx = NearestNeighbors(n_neighbors=1).fit(Xtr).kneighbors(Xte)
    j = idx[:, 0]
    dmin = dist[:, 0] / np.sqrt(X.shape[1])  # RMS difference per pixel value (0-1)
    same = df.y[te].to_numpy() == df.y[tr].to_numpy()[j]
    # typical distance between two random clips, for scale
    rng = np.random.default_rng(SEED)
    ii, jj = rng.integers(0, len(X), 2000), rng.integers(0, len(X), 2000)
    rand = ((X[ii] - X[jj]) ** 2).mean(-1) ** 0.5
    R["T3_nearest_train_neighbour"] = {
        "median_rms_to_nearest_train": float(np.median(dmin)),
        "median_rms_random_pair": float(np.median(rand)),
        "share_nearest_has_same_label": float(same.mean()),
        "share_with_near_duplicate_rms_lt_0.03": float((dmin < 0.03).mean()),
        "same_label_among_near_duplicates": float(same[dmin < 0.03].mean()) if (dmin < 0.03).any() else None,
    }
    plt.figure(figsize=(6, 3.2))
    bins = np.linspace(0, max(rand.max(), dmin.max()), 60)
    plt.hist(rand, bins, alpha=.6, label="two random clips", density=True)
    plt.hist(dmin, bins, alpha=.6, label="test clip vs its nearest train clip", density=True)
    plt.xlabel("difference between 16x9 thumbnails (RMS, 0-1)")
    plt.legend()
    plt.title("Most test clips have a near-twin in train")
    plt.tight_layout()
    plt.savefig(os.path.join(fig, "t3_nearest_neighbour_distance.png"), dpi=130)
    plt.close()
    # gallery: 6 test clips with their nearest train clip
    te_idx, tr_idx = np.where(te)[0], np.where(tr)[0]
    pick = rng.choice(len(te_idx), 6, replace=False)
    rows = []
    for k in pick:
        a_id, b_id = df.clip_id[te_idx[k]], df.clip_id[tr_idx[j[k]]]
        ims = []
        for cid, tag in [(a_id, "TEST"), (b_id, "TRAIN")]:
            im = cv2.imread(os.path.join(a.scan, "frames", cid + ".jpg"))
            cv2.rectangle(im, (0, 0), (320, 18), (0, 0, 0), -1)
            cv2.putText(im, f"{tag} {cid}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
            ims.append(im)
        rows.append(np.hstack(ims))
    cv2.imwrite(os.path.join(fig, "t3_test_vs_nearest_train.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def t4_id_order(df, X, R):
    out = {}
    for lv in LEVELS:
        s = df[df.level == lv].sort_values("num")
        Xs = X[s.index]
        adj = ((Xs[1:] - Xs[:-1]) ** 2).mean(-1) ** 0.5
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(len(Xs))
        rnd = ((Xs[perm][1:] - Xs[perm][:-1]) ** 2).mean(-1) ** 0.5
        out[lv] = {"median_rms_adjacent_ids": float(np.median(adj)), "median_rms_shuffled": float(np.median(rnd))}
    R["T4_id_order"] = out


def t5_scenes(df, X, R, fig, a):
    Z = PCA(20, random_state=SEED).fit_transform(X)
    lab = AgglomerativeClustering(n_clusters=a.k_scenes, linkage="ward").fit_predict(Z)
    df["scene"] = lab
    tab = pd.crosstab(df.scene, df.level)[LEVELS]
    purity = (tab.max(axis=1) / tab.sum(axis=1))
    w_purity = float((tab.max(axis=1).sum()) / tab.values.sum())
    R["T5_scenes"] = {
        "k": a.k_scenes,
        "weighted_label_purity": w_purity,
        "scenes_with_purity_ge_0.9": int((purity >= 0.9).sum()),
        "clips_in_scenes_with_purity_ge_0.9": int(tab[purity >= 0.9].values.sum()),
        "majority_label_share_overall": float(df.level.value_counts(normalize=True).max()),
        "table": tab.to_dict(orient="index"),
        "split_mix": pd.crosstab(df.scene, df.split).to_dict(orient="index"),
    }
    # heatmap
    order = tab.sum(axis=1).sort_values(ascending=False).index
    frac = tab.loc[order].div(tab.loc[order].sum(axis=1), axis=0)
    fig_, ax = plt.subplots(figsize=(8, 3.2))
    ax.imshow(frac.T.values, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    ax.set_yticks(range(3)), ax.set_yticklabels(LEVELS)
    ax.set_xticks(range(len(order))), ax.set_xticklabels([str(int(tab.loc[o].sum())) for o in order], rotation=90, fontsize=6)
    ax.set_xlabel("scene clusters (number = clips in the scene), largest first")
    ax.set_title(f"Share of each level inside each scene (weighted purity {w_purity:.2f})")
    plt.tight_layout()
    plt.savefig(os.path.join(fig, "t5_scene_label_mix.png"), dpi=130)
    plt.close()
    # montage: one frame per scene (medoid-ish: first clip), largest 20 scenes
    tiles = []
    for o in order[:20]:
        cid = df[df.scene == o].clip_id.iloc[0]
        im = cv2.resize(cv2.imread(os.path.join(a.scan, "frames", cid + ".jpg")), (240, 135))
        t = tab.loc[o]
        cv2.rectangle(im, (0, 0), (240, 16), (0, 0, 0), -1)
        cv2.putText(im, f"L{t['low']} M{t['mid']} H{t['high']}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imwrite(os.path.join(fig, "t5_scene_examples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return df


def cv_score(Xf, y, groups, model_fn, grouped):
    preds = np.empty_like(y)
    split = GroupKFold(5).split(Xf, y, groups) if grouped else StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xf, y)
    for tr, te in split:
        m = model_fn().fit(Xf[tr], y[tr])
        preds[te] = m.predict(Xf[te])
    return {"acc": float(accuracy_score(y, preds)), "macro_f1": mf1(y, preds)}


def t6_grouped(df, X, R):
    y = df.y.to_numpy()
    g = df.scene.to_numpy()
    feats = {
        "thumbnail_1nn": (X, lambda: KNeighborsClassifier(1)),
        "thumbnail_rf": (X, lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")),
        "file_properties_rf": (df[["duration_s", "fps", "width", "height", "bps"]].to_numpy(float),
                               lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")),
        "motion_rf": (df[["motion_mean", "motion_frac", "motion_max"]].to_numpy(float),
                      lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")),
    }
    out = {}
    for name, (Xf, fn) in feats.items():
        out[name] = {"random_5fold": cv_score(Xf, y, g, fn, False), "scene_held_out_5fold": cv_score(Xf, y, g, fn, True)}
        print(name, out[name], flush=True)
    R["T6_random_vs_scene_held_out"] = out


def t7_motion(df, R, fig):
    out = {}
    for lv in LEVELS:
        s = df[df.level == lv]
        out[lv] = {c: {"median": float(s[c].median()), "q25": float(s[c].quantile(.25)), "q75": float(s[c].quantile(.75))}
                   for c in ["motion_mean", "motion_frac", "bright", "sharp"]}
    R["T7_motion_by_level"] = out
    fig_, axs = plt.subplots(1, 3, figsize=(10, 3))
    for ax, c, t in zip(axs, ["motion_frac", "bright", "sharp"], ["share of moving pixels", "brightness", "sharpness (Laplacian var.)"]):
        ax.boxplot([df[df.level == l][c] for l in LEVELS], showfliers=False)
        ax.set_xticks([1, 2, 3], LEVELS)
        ax.set_title(t, fontsize=9)
    plt.suptitle("Simple picture statistics by engagement level")
    plt.tight_layout()
    plt.savefig(os.path.join(fig, "t7_simple_stats_by_level.png"), dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--k-scenes", type=int, default=40)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    df, sig_cols = load(a)
    X = thumbs(df, sig_cols)
    R = {"n_clips": int(len(df)), "by_level": df.level.value_counts().to_dict()}
    t1_format(df, R, a.fig); print("T1", flush=True)
    t2_thumbnail(df, X, R); print("T2", R["T2_thumbnail_official_split"], flush=True)
    t3_neighbours(df, X, R, a.fig, a); print("T3", R["T3_nearest_train_neighbour"], flush=True)
    t4_id_order(df, X, R); print("T4", R["T4_id_order"], flush=True)
    df = t5_scenes(df, X, R, a.fig, a); print("T5 purity", R["T5_scenes"]["weighted_label_purity"], flush=True)
    t6_grouped(df, X, R)
    t7_motion(df, R, a.fig)
    df[["clip_id", "level", "split", "scene", "motion_mean", "motion_frac", "bright", "sharp"]].to_csv(
        os.path.join(a.out, "clips_scenes.csv"), index=False)
    with open(os.path.join(a.out, "tests.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("saved")


if __name__ == "__main__":
    main()
