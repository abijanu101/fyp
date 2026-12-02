"""DCS / OUC-CGE: how does the held-out-scene score change with how coarse the scene groups are?

If the score keeps falling as groups get coarser (fewer, bigger scenes), the remaining score at fine
grouping was still leakage (pieces of one recording on both sides). Also adds a time-block grouping:
clips grouped by level + consecutive viewN number blocks (low ids are in time order, see T4).
Usage: python scripts/dcs/ouc_cge_group_sensitivity.py --clips ... --scan ... --out outputs/dcs/ouc_cge --fig docs/dcs/figures/ouc_cge
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, os.path.dirname(__file__))
from ouc_cge_tests import cv_score, load, thumbs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    df, sig = load(a)
    X = thumbs(df, sig)
    y = df.y.to_numpy()
    Z = PCA(20, random_state=0).fit_transform(X)
    rf = lambda: RandomForestClassifier(200, random_state=0, n_jobs=-1, class_weight="balanced")
    nn = lambda: KNeighborsClassifier(1)
    res = {"scene_k": {}, "id_blocks": {}}
    ks = [6, 10, 20, 40, 80, 160]
    for k in ks:
        g = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
        res["scene_k"][k] = {"thumb_rf": cv_score(X, y, g, rf, True)["macro_f1"], "thumb_1nn": cv_score(X, y, g, nn, True)["macro_f1"]}
        print(k, res["scene_k"][k], flush=True)
    for size in [25, 100, 400]:
        g = (df.level + "_" + (df.num // size).astype(str)).astype("category").cat.codes.to_numpy()
        res["id_blocks"][size] = {"thumb_rf": cv_score(X, y, g, rf, True)["macro_f1"], "thumb_1nn": cv_score(X, y, g, nn, True)["macro_f1"]}
        print("block", size, res["id_blocks"][size], flush=True)
    res["random_5fold"] = {"thumb_rf": cv_score(X, y, None, rf, False)["macro_f1"], "thumb_1nn": cv_score(X, y, None, nn, False)["macro_f1"]}
    with open(os.path.join(a.out, "group_sensitivity.json"), "w") as f:
        json.dump(res, f, indent=1)
    plt.figure(figsize=(6.5, 3.3))
    for key, lab, c in [("thumb_rf", "random forest", "#00798c"), ("thumb_1nn", "nearest neighbour", "#d1495b")]:
        plt.plot(ks, [res["scene_k"][k][key] for k in ks], "o-", color=c, label=f"{lab}, scenes held out")
        plt.axhline(res["random_5fold"][key], color=c, ls=":", label=f"{lab}, random per-clip folds")
    plt.axhline(1 / 3, color="grey", ls="--", lw=.8, label="chance (macro-F1 ≈ 0.33)")
    plt.xscale("log")
    plt.xticks(ks, [str(k) for k in ks])
    plt.xlabel("number of scene groups (fewer = coarser, stricter)")
    plt.ylabel("macro-F1")
    plt.ylim(0, 1.02)
    plt.title("16x9 thumbnail models: score vs how strictly scenes are held out", fontsize=10)
    plt.legend(fontsize=7, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "t6_group_sensitivity.png"), dpi=130)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
