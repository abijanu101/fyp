"""DCS / PAFE: automated tests (dataset properties, no deep model).

Needs pafe/data (probe files) and the pafe_scan.py output (<scan>/<p>.npz, <scan>/frames/<p>/<k>_<off>.jpg).
Answers: y = Focused, n = Not-Focused (mind-wandering), p = Skip (inferred; the paper does not give the keys).

  P1 labels        per person: counts, share of n; n share by quarter of the lecture; time from ding to answer
  P2 movement      movement in the 20 s before the ding, n vs y, inside each person (so a person's camera or
                   habits cannot explain it); and in the 5 s after the ding (pressing the key)
  P3 unusual pose  how different the frame 1 s before the ding is from that person's usual frame
  P4 thumbnail     16x12 thumbnail of the frame 1 s before the ding -> n vs y: random folds over probes
                   (same person on both sides) vs leave-one-person-out. Plus "person's usual rate" only.
Scores use AUC (0.5 = coin flip, 1 = perfect), because 83% of answers are y.
Usage: python scripts/dcs/pafe_tests.py --data <pafe/data> --scan <scan dir> --out <dir> --fig <dir>
"""
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

SEED = 0


def probes(data):
    rows = []
    for p in sorted(os.listdir(data), key=lambda s: int(s[1:])):
        snd = None
        k = -1
        for line in open(os.path.join(data, p, "probe_main_video.txt")):
            f = line.strip().split(",")
            if len(f) >= 3 and f[2] == "sound":
                k += 1
                snd = (float(f[0]), float(f[1]))
            elif len(f) >= 4 and f[2] == "probe" and snd:
                rows.append({"p": p, "k": k, "lecture_s": snd[0] / 1000, "t_sound": snd[1],
                             "latency_s": float(f[1]) - snd[1], "ans": f[3]})
                snd = None
    return pd.DataFrame(rows)


def window(npz, t0, a, b, key):
    m = (npz["t"] >= t0 + a) & (npz["t"] < t0 + b)
    v = npz[key][m]
    v = v[~np.isnan(v)]
    return float(v.mean()) if len(v) else np.nan


def thumb(path):
    im = cv2.imread(path)
    if im is None:
        return None
    return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (16, 12), interpolation=cv2.INTER_AREA).reshape(-1) / 255.0


def main():
    ap = argparse.ArgumentParser()
    for k in ["data", "scan", "out", "fig"]:
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    df = probes(a.data)
    R = {}
    # P1
    per = df.groupby("p").ans.value_counts().unstack(fill_value=0)
    per["n_share_of_yn"] = (per.get("n", 0) / (per.get("n", 0) + per.get("y", 0))).round(3)
    R["P1_per_person"] = per.to_dict(orient="index")
    yn = df[df.ans.isin(["y", "n"])].copy()
    yn["quarter"] = pd.cut(yn.lecture_s, [0, 900, 1800, 2700, 3700], labels=["0-15", "15-30", "30-45", "45-60"])
    R["P1_n_share_by_quarter"] = yn.groupby("quarter", observed=True).ans.apply(lambda s: round(float((s == "n").mean()), 3)).to_dict()
    R["P1_latency_median_s"] = df.groupby("ans").latency_s.median().round(2).to_dict()
    # latency inside person: n minus y
    lat = [(g[g.ans == "n"].latency_s.median() - g[g.ans == "y"].latency_s.median()) for _, g in yn.groupby("p") if (g.ans == "n").sum() >= 3]
    R["P1_latency_n_minus_y_within_person"] = {"median_s": round(float(np.median(lat)), 2), "people_slower_when_n": int(np.sum(np.array(lat) > 0)), "people": len(lat)}
    print("P1", R["P1_n_share_by_quarter"], R["P1_latency_median_s"], R["P1_latency_n_minus_y_within_person"], flush=True)

    # P2/P3 per probe
    feats = []
    for p, g in yn.groupby("p"):
        npz = np.load(os.path.join(a.scan, p + ".npz"))
        fdir = os.path.join(a.scan, "frames", p)
        thumbs = {}
        for _, r in g.iterrows():
            th = thumb(os.path.join(fdir, f"{int(r.k):02d}_-01.jpg"))
            thumbs[r.k] = th
            feats.append({"p": p, "k": r.k, "ans": r.ans,
                          "move_before": window(npz, r.t_sound, -20, 0, "motion"),
                          "move_last5": window(npz, r.t_sound, -5, 0, "motion"),
                          "move_after": window(npz, r.t_sound, 0, 5, "motion"),
                          "bright_before": window(npz, r.t_sound, -20, 0, "bright"), "thumb": th})
        ok = [v for v in thumbs.values() if v is not None]
        med = np.median(np.stack(ok), 0) if ok else None
        for f in feats:
            if f["p"] == p:
                f["unusual"] = float(np.abs(f["thumb"] - med).mean()) if f["thumb"] is not None and med is not None else np.nan
    F = pd.DataFrame(feats)
    F["is_n"] = (F.ans == "n").astype(int)
    out = {}
    for c in ["move_before", "move_last5", "move_after", "unusual", "bright_before"]:
        z = F.groupby("p")[c].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9))
        ok = z.notna()
        diffs = [g[c][g.is_n == 1].mean() - g[c][g.is_n == 0].mean() for _, g in F.groupby("p") if (g.is_n == 1).sum() >= 3]
        out[c] = {"auc_within_person_z": round(float(roc_auc_score(F.is_n[ok], z[ok])), 3),
                  "people_higher_when_n": int(np.sum(np.array(diffs) > 0)), "people": len(diffs)}
    # keypress contamination: after vs before
    out["after_vs_before_ratio_median"] = round(float((F.move_after / F.move_before).median()), 2)
    R["P2_P3_within_person"] = out
    print("P2/3", out, flush=True)

    # P4 thumbnail shortcut
    G = F[F.thumb.notna()].reset_index(drop=True)
    X = np.stack(G.thumb.to_numpy())
    y = G.is_n.to_numpy()
    groups = G.p.to_numpy()

    def auc_cv(mode):
        sc = np.zeros(len(y))
        sp = (StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y) if mode == "random"
              else GroupKFold(len(set(groups))).split(X, y, groups))
        for tr, te in sp:
            m = RandomForestClassifier(300, random_state=SEED, n_jobs=-1, class_weight="balanced").fit(X[tr], y[tr])
            sc[te] = m.predict_proba(X[te])[:, 1]
        return round(float(roc_auc_score(y, sc)), 3)

    # person's usual rate (leave-one-probe-out)
    rate = G.groupby("p").is_n.transform(lambda s: (s.sum() - s) / (len(s) - 1))
    R["P4_thumbnail"] = {"random_folds_auc": auc_cv("random"), "leave_one_person_out_auc": auc_cv("group"),
                         "person_usual_rate_auc": round(float(roc_auc_score(y, rate)), 3), "n_probes": int(len(y))}
    print("P4", R["P4_thumbnail"], flush=True)

    # figures
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    s = per.sort_values("n_share_of_yn")
    axs[0].barh(s.index, s.n_share_of_yn, color="#d1495b")
    axs[0].set_title("share of 'not focused' answers per student", fontsize=9)
    q = R["P1_n_share_by_quarter"]
    axs[1].bar(list(q.keys()), list(q.values()), color="#00798c")
    axs[1].set_title("share of 'not focused' by minute of the lecture", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "p1_labels.png"), dpi=130)
    plt.close()
    fig = plt.figure(figsize=(6, 3.2))
    for c, col in [("move_before", "#d1495b"), ("unusual", "#00798c")]:
        d = [g[c][g.is_n == 1].mean() / g[c].mean() for _, g in F.groupby("p") if (g.is_n == 1).sum() >= 3]
        plt.scatter([c] * len(d), d, color=col, alpha=.7)
    plt.axhline(1, color="grey", ls="--", lw=.8)
    plt.ylabel("'not focused' value / person's average")
    plt.title("Per student: is movement / unusual pose higher before 'not focused'?", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "p2_within_person.png"), dpi=130)
    F.drop(columns=["thumb"]).to_csv(os.path.join(a.out, "probe_features.csv"), index=False)
    with open(os.path.join(a.out, "tests.json"), "w") as f:
        json.dump(R, f, indent=1, default=str)
    print("saved")


if __name__ == "__main__":
    main()
