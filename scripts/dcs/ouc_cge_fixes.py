"""DCS / OUC-CGE: follow-up tests from the self-critique (05_critique.md).

F1  Thumbnail shortcut without the resolution shortcut: repeat the official-split thumbnail models on
    1920x1080 clips only, with 95% confidence intervals (bootstrap over test clips).
F2  People in the frame: YOLO person boxes on every middle frame. Count people and "tall" boxes
    (height/width >= 1.8, i.e. someone standing, often the teacher). Compare levels overall AND inside
    each scene cluster (so a room difference cannot explain it).
Usage: python scripts/dcs/ouc_cge_fixes.py --clips outputs/ouc_cge/data/clips.csv --scan <scan dir>
       --scenes outputs/dcs/ouc_cge/clips_scenes.csv --weights <yolo .pt> --out outputs/dcs/ouc_cge --fig docs/dcs/figures/ouc_cge
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(__file__))
from ouc_cge_tests import LEVELS, load, thumbs  # noqa: E402


def boot_ci(y, p, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def f1(y, p):
    return f1_score(y, p, average="macro")


def score(y, p):
    return {"acc": float(accuracy_score(y, p)), "acc_ci95": boot_ci(y, p, accuracy_score),
            "macro_f1": float(f1(y, p)), "macro_f1_ci95": boot_ci(y, p, f1), "n": int(len(y))}


def f1_resolution(df, X, R):
    out = {}
    for name, keep in [("all_clips", np.ones(len(df), bool)), ("only_1920x1080", (df.fmt == "1920x1080").to_numpy())]:
        tr = keep & (df.split == "train").to_numpy()
        te = keep & (df.split == "test").to_numpy()
        y_tr, y_te = df.y.to_numpy()[tr], df.y.to_numpy()[te]
        res = {}
        p = KNeighborsClassifier(1).fit(X[tr], y_tr).predict(X[te])
        res["1nn"] = score(y_te, p)
        p = RandomForestClassifier(300, random_state=0, n_jobs=-1, class_weight="balanced").fit(X[tr], y_tr).predict(X[te])
        res["rf"] = score(y_te, p)
        maj = np.bincount(y_tr).argmax()
        res["majority"] = score(y_te, np.full_like(y_te, maj))
        out[name] = res
        print(name, {k: (round(v["acc"], 3), round(v["macro_f1"], 3)) for k, v in res.items()}, flush=True)
    R["F1_thumbnail_official_split"] = out


def f2_people(df, a, R):
    from ultralytics import YOLO
    cache = os.path.join(a.out, "people.csv")
    if not os.path.exists(cache):
        model = YOLO(a.weights)
        rows = []
        paths = [os.path.join(a.scan, "frames", c + ".jpg") for c in df.clip_id]
        for k in range(0, len(paths), 64):
            res = model.predict(paths[k:k + 64], imgsz=640, conf=0.35, classes=[0], verbose=False)
            for cid, r in zip(df.clip_id[k:k + 64], res):
                b = r.boxes.xywh.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
                tall = int(((b[:, 3] / np.maximum(b[:, 2], 1)) >= 1.8).sum()) if len(b) else 0
                rows.append({"clip_id": cid, "people": int(len(b)), "tall": tall})
            if k % 1280 == 0:
                print("yolo", k, flush=True)
        pd.DataFrame(rows).to_csv(cache, index=False)
    P = pd.read_csv(cache)
    sc = pd.read_csv(a.scenes)[["clip_id", "scene"]]
    d = df[["clip_id", "level"]].merge(P, on="clip_id").merge(sc, on="clip_id")
    d["standing"] = (d.tall > 0).astype(int)
    overall = d.groupby("level").agg(people_median=("people", "median"), people_mean=("people", "mean"),
                                     share_with_standing=("standing", "mean"), n=("clip_id", "size")).loc[LEVELS]
    # within-scene: for scenes that have both low and high clips, difference in standing share
    diffs = []
    for s, g in d.groupby("scene"):
        lo, hi = g[g.level == "low"], g[g.level == "high"]
        if len(lo) >= 10 and len(hi) >= 10:
            diffs.append({"scene": int(s), "n_low": len(lo), "n_high": len(hi),
                          "standing_low": float(lo.standing.mean()), "standing_high": float(hi.standing.mean()),
                          "people_low": float(lo.people.mean()), "people_high": float(hi.people.mean())})
    D = pd.DataFrame(diffs)
    R["F2_people"] = {
        "overall": overall.round(3).to_dict(orient="index"),
        "within_scene_pairs": len(D),
        "scenes_where_high_has_more_standing": int((D.standing_high > D.standing_low).sum()) if len(D) else 0,
        "median_within_scene_standing_diff_high_minus_low": float((D.standing_high - D.standing_low).median()) if len(D) else None,
        "median_within_scene_people_diff_high_minus_low": float((D.people_high - D.people_low).median()) if len(D) else None,
    }
    print(R["F2_people"], flush=True)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3))
    axs[0].bar(LEVELS, overall.share_with_standing, color=["#d1495b", "#edae49", "#00798c"])
    axs[0].set_title("share of clips with someone standing", fontsize=9)
    if len(D):
        for _, r in D.iterrows():
            axs[1].plot([0, 1], [r.standing_low, r.standing_high], "-o", color="grey", alpha=.6, ms=3)
        axs[1].set_xticks([0, 1], ["low", "high"])
        axs[1].set_title("same scene: standing share, low vs high", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "f2_people_standing.png"), dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    df, sig = load(a)
    X = thumbs(df, sig)
    R = {}
    f1_resolution(df, X, R)
    f2_people(df, a, R)
    with open(os.path.join(a.out, "fixes.json"), "w") as f:
        json.dump(R, f, indent=1)
    print("saved")


if __name__ == "__main__":
    main()
