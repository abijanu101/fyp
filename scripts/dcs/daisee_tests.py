"""DCS / DAiSEE: automated tests (dataset properties, no deep model).

Needs: the audit table (clips.csv: clip, user, split, Boredom/Engagement/Confusion/Frustration) and
<scan>/scan.csv from daisee_scan.py.

  D1 floor        majority answer per split and affect; binary engagement (0-1 vs 2-3)
  D2 thumbnail    16x9 thumbnail of one frame -> engagement. Official split (people kept apart) vs random
                  per-clip folds (same person on both sides) vs person-held-out folds. The gap = how much
                  "recognising the person" is worth.
  D3 person only  predict each clip with the person's usual label (from their other clips): how far does
                  "who it is" go?
  D4 rooms        cluster clips into scenes by thumbnail; do scenes (rooms) cross the official split?
                  room-held-out folds vs person-held-out folds.
  D5 stickiness   within a person, do neighbouring clip numbers share the label more than chance?
  D6 clip code    the clip number's suffix (e.g. 1xxx / 2xxx): does it go with the labels?
  D7 simple stats movement, brightness, sharpness by engagement level
Usage: python scripts/dcs/daisee_tests.py --clips <clips.csv> --scan <scan dir> --out <dir> --fig <dir>
"""
import argparse
import json
import os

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

AFF = ["Engagement", "Boredom", "Confusion", "Frustration"]
SEED = 0


def sc(y, p):
    return {"acc": round(float(accuracy_score(y, p)), 3), "macro_f1": round(float(f1_score(y, p, average="macro")), 3)}


def load(a):
    c = pd.read_csv(a.clips, dtype={"clip": str, "user": str})
    s = pd.read_csv(os.path.join(a.scan, "scan.csv"), dtype={"clip_id": str})
    df = c.merge(s, left_on="clip", right_on="clip_id")
    df = df[(df.ok == 1) & df.Engagement.notna()].copy()
    for k in AFF:
        df[k] = df[k].astype(int)
    df["suffix"] = df["clip"].str[len("000000"):]
    df["code"] = df["suffix"].str[0]
    df["num"] = pd.to_numeric(df["suffix"], errors="coerce")
    sig = [c for c in df.columns if c.startswith("sig_")]
    return df.reset_index(drop=True), df[sig].to_numpy(np.float32) / 255.0


def cv(X, y, groups, fn, mode):
    pred = np.empty_like(y)
    split = (StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y) if mode == "random"
             else GroupKFold(5).split(X, y, groups))
    for tr, te in split:
        pred[te] = fn().fit(X[tr], y[tr]).predict(X[te])
    return sc(y, pred)


def main():
    ap = argparse.ArgumentParser()
    for k in ["clips", "scan", "out", "fig"]:
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    df, X = load(a)
    R = {"n_clips": int(len(df)), "n_people": int(df.user.nunique())}
    y = df.Engagement.to_numpy()

    # D1 floor
    fl = {}
    for k in AFF:
        tr = df[df.split == "train"][k]
        maj = int(tr.mode()[0])
        fl[k] = {sp: {"majority_label": maj, **sc(df[df.split == sp][k], np.full((df.split == sp).sum(), maj))}
                 for sp in ["validation", "test"]}
    te = df[df.split == "test"]
    fl["Engagement_binary_test_share_engaged"] = round(float((te.Engagement >= 2).mean()), 3)
    R["D1_floor"] = fl
    print("D1", json.dumps(fl["Engagement"]), fl["Engagement_binary_test_share_engaged"], flush=True)

    rf = lambda: RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced")
    nn = lambda: KNeighborsClassifier(1)
    # D2 thumbnail
    tr_m, te_m = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
    d2 = {}
    for name, fn in [("rf", rf), ("1nn", nn)]:
        d2[name + "_official_test"] = sc(y[te_m], fn().fit(X[tr_m], y[tr_m]).predict(X[te_m]))
        d2[name + "_random_5fold"] = cv(X, y, None, fn, "random")
        d2[name + "_person_held_out_5fold"] = cv(X, y, df.user.to_numpy(), fn, "group")
    R["D2_thumbnail_engagement"] = d2
    print("D2", d2, flush=True)

    # D3 person only: leave-one-clip-out person mode
    p_only = []
    for u, g in df.groupby("user"):
        for i in g.index:
            rest = g.drop(i).Engagement
            p_only.append((i, int(rest.mode()[0]) if len(rest) else 2))
    po = pd.Series(dict(p_only)).loc[df.index].to_numpy()
    R["D3_person_usual_label"] = sc(y, po)
    # between-person share of variance
    for k in AFF:
        tot = df[k].var()
        within = df.groupby("user")[k].var().mul(df.groupby("user").size() - 1).sum() / (len(df) - 1)
        R.setdefault("D3_between_person_share", {})[k] = round(float(1 - within / tot), 3)
    print("D3", R["D3_person_usual_label"], R["D3_between_person_share"], flush=True)

    # D4 rooms
    Z = PCA(20, random_state=SEED).fit_transform(X)
    df["scene"] = AgglomerativeClustering(n_clusters=15, linkage="ward").fit_predict(Z)
    mix = pd.crosstab(df.scene, df.split)
    R["D4_rooms"] = {
        "scenes": 15,
        "scenes_in_more_than_one_split": int((mix > 0).sum(axis=1).gt(1).sum()),
        "people_per_scene_median": float(df.groupby("scene").user.nunique().median()),
        "engagement_mean_by_scene": df.groupby("scene").Engagement.mean().round(2).to_dict(),
        "scene_held_out_rf": cv(X, y, df.scene.to_numpy(), rf, "group"),
    }
    print("D4", {k: v for k, v in R["D4_rooms"].items() if k != "engagement_mean_by_scene"}, flush=True)
    tiles = []
    import cv2
    for s_ in mix.sum(axis=1).sort_values(ascending=False).index[:15]:
        g = df[df.scene == s_]
        im = cv2.resize(cv2.imread(os.path.join(a.scan, "frames", g["clip"].iloc[0] + ".jpg")), (240, 135))
        sp = "/".join(f"{x[:2]}{int((g.split == x).sum())}" for x in ["train", "validation", "test"])
        cv2.rectangle(im, (0, 0), (240, 16), (0, 0, 0), -1)
        cv2.putText(im, f"{g.user.nunique()} ppl {sp}", (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
    grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, 15, 5)])
    cv2.imwrite(os.path.join(a.fig, "d4_scenes_across_splits.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])

    # D5 stickiness
    same, exp = [], []
    rng = np.random.default_rng(SEED)
    for u, g in df.sort_values("num").groupby("user"):
        e = g.Engagement.to_numpy()
        if len(e) < 3:
            continue
        same.append((e[1:] == e[:-1]).mean())
        sh = [(lambda z: (z[1:] == z[:-1]).mean())(rng.permutation(e)) for _ in range(50)]
        exp.append(np.mean(sh))
    R["D5_stickiness"] = {"neighbour_same_label": round(float(np.mean(same)), 3), "if_shuffled_within_person": round(float(np.mean(exp)), 3),
                          "people_where_neighbours_agree_more": int(np.sum(np.array(same) > np.array(exp))), "people": len(same)}
    print("D5", R["D5_stickiness"], flush=True)

    # D6 clip code
    R["D6_clip_code"] = {"counts": df.code.value_counts().to_dict(),
                         "engagement_mean": df.groupby("code").Engagement.mean().round(2).to_dict(),
                         "boredom_mean": df.groupby("code").Boredom.mean().round(2).to_dict()}
    print("D6", R["D6_clip_code"], flush=True)

    # D7 simple stats
    R["D7_by_engagement"] = {int(l): {c: round(float(g[c].median()), 3) for c in ["motion_frac", "motion_mean", "bright", "sharp"]}
                             for l, g in df.groupby("Engagement")}
    fig, axs = plt.subplots(1, 3, figsize=(10, 3))
    for ax, c, t in zip(axs, ["motion_frac", "bright", "sharp"], ["share of moving pixels", "brightness", "sharpness"]):
        ax.boxplot([df[df.Engagement == l][c] for l in range(4)], showfliers=False)
        ax.set_xticks([1, 2, 3, 4], ["0", "1", "2", "3"])
        ax.set_xlabel("engagement")
        ax.set_title(t, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "d7_simple_stats_by_engagement.png"), dpi=130)
    plt.close()
    fig = plt.figure(figsize=(6, 3))
    vc = df.Engagement.value_counts().sort_index()
    plt.bar([str(i) for i in vc.index], vc.values, color=["#d1495b", "#edae49", "#66a182", "#00798c"])
    for i, v in enumerate(vc.values):
        plt.text(i, v, f"{v} ({v / len(df):.1%})", ha="center", va="bottom", fontsize=8)
    plt.title("DAiSEE: clips per engagement level")
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "d1_engagement_counts.png"), dpi=130)
    with open(os.path.join(a.out, "tests.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("saved")


if __name__ == "__main__":
    main()
