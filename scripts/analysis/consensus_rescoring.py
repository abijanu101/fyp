"""Experiment 10's saved held-out predictions (group split) scored against each entry's own rating
and against the experts' consensus at the entry's time: the mean of every expert's rating in force on
the same student, with all experts and with the entry's own labeler left out (experiment 10c §7).
Rating tracks are rebuilt from the saved entries (an approximation: moments when a student was not
tracked are missing). No model is trained.

  python -m scripts.analysis.consensus_rescoring [predictions.csv.gz]
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "outputs/experiments/10_clustering_v2/ablation/ablation_predictions.csv.gz", usecols=["entry_id", "rating", "pred", "track", "split", "arm"])
d = d[(d["split"] == "group") & (d["track"] == "experts")]
d = d.groupby(["arm", "entry_id"], as_index=False).agg(pred=("pred", "mean"), rating=("rating", "first"))
p = d["entry_id"].str.split("/", expand=True)
d["stu"] = p[0] + "/" + p[1] + "/" + p[2]
d["lab"] = p[3]
d["t"] = p[4].astype(float)

# consensus at each entry's time: every expert's last rating at or before t on the same student
ent = d[d["arm"] == "base"][["entry_id", "stu", "lab", "t", "rating"]]
tracks = {k: (g["t"].to_numpy(), g["rating"].to_numpy()) for k, g in
          ent.sort_values("t").groupby(["stu", "lab"])}
by_stu = {}
for (stu, lab), tr in tracks.items():
    by_stu.setdefault(stu, []).append((lab, tr))
cons_all, cons_oth, n_in = {}, {}, {}
for eid, stu, lab, t in ent[["entry_id", "stu", "lab", "t"]].itertuples(index=False):
    vals, oth = [], []
    for l2, (tt, vv) in by_stu[stu]:
        i = np.searchsorted(tt, t + 1e-6, side="right") - 1
        if i >= 0:
            vals.append(vv[i])
            if l2 != lab:
                oth.append(vv[i])
    cons_all[eid] = np.mean(vals)
    cons_oth[eid] = np.mean(oth) if oth else np.nan
    n_in[eid] = len(vals)
d["cons_all"] = d["entry_id"].map(cons_all)
d["cons_oth"] = d["entry_id"].map(cons_oth)
d["n_in"] = d["entry_id"].map(n_in)


def sp(x, y):
    m = np.isfinite(x) & np.isfinite(y)
    return spearmanr(x[m], y[m]).statistic


def within(df, col):
    v = [sp(g["pred"].to_numpy(), g[col].to_numpy()) for _, g in df.groupby("stu")
         if len(g) >= 10 and g[col].nunique() > 1]
    return np.nanmean(v)


def between(df, col):
    m = df.groupby("stu")[["pred", col]].mean()
    return sp(m["pred"].to_numpy(), m[col].to_numpy())


b = d[d["arm"] == "base"]
print(f"expert entries {len(b)}; experts in force at an entry: median {np.median(b['n_in']):.0f}; "
      f"SD own rating {b['rating'].std():.3f}, SD consensus {b['cons_all'].std():.3f}")
print(f"\nhuman yardstick: Spearman(own rating, other experts' consensus) {sp(b['rating'].to_numpy(), b['cons_oth'].to_numpy()):+.3f}")
print("\nSpearman of the model's score (held-out groups) with:")
print(f"{'arm':22s} {'own rating':>11s} {'consensus (all)':>16s} {'consensus (others)':>19s} | within student: own / cons | between students: own / cons")
for arm, g in d.groupby("arm"):
    print(f"{arm:22s} {sp(g['pred'].to_numpy(), g['rating'].to_numpy()):+11.3f} {sp(g['pred'].to_numpy(), g['cons_all'].to_numpy()):+16.3f} "
          f"{sp(g['pred'].to_numpy(), g['cons_oth'].to_numpy()):+19.3f} | {within(g, 'rating'):+.3f} / {within(g, 'cons_all'):+.3f} "
          f"| {between(g, 'rating'):+.3f} / {between(g, 'cons_all'):+.3f}")
# what a constant does on each target (MAE), for scale
for col in ("rating", "cons_all"):
    y = b[col].to_numpy()
    print(f"constant (median) MAE on {col}: {np.mean(np.abs(y - np.median(y))):.3f}; constant (mean) RMSE {y.std():.3f}")
