"""What do the experts' ratings depend on? Variance decomposition and agreement on the full-data
entries (experiment 10c §1). Reads experiment 10's saved held-out predictions only for their entries
(entry id, rating); no model is used.

  python -m scripts.analysis.rating_sources [predictions.csv.gz]
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "outputs/experiments/10_clustering_v2/ablation/ablation_predictions.csv.gz", usecols=["entry_id", "rating", "track", "split", "arm"])
d = d[(d["split"] == "group") & (d["arm"] == "base")].drop_duplicates("entry_id")
p = d["entry_id"].str.split("/", expand=True)
d["group"], d["exp"], d["sid"], d["lab"], d["t"] = p[0], p[1], p[2], p[3], p[4].astype(float)
d["cls"] = d["group"] + "/" + d["exp"]
d["stu"] = d["cls"] + "/" + d["sid"]           # student-session
d["person"] = d["group"] + "/" + d["sid"]      # same subject id across activities of a group
d["cell"] = d["stu"] + "|" + d["lab"]
t0 = d.groupby("cls")["t"].transform("min")
t1 = d.groupby("cls")["t"].transform("max")
d["tfrac"] = (d["t"] - t0) / (t1 - t0)
E = d[d["lab"] != "self_labeling"].copy()
S = d[d["lab"] == "self_labeling"].copy()
print(f"expert entries {len(E)}, self entries {len(S)}, student-sessions {E['stu'].nunique()}, classes {E['cls'].nunique()}")


def r2_additive(df, factors):
    y = df["rating"].to_numpy(float)
    cols, off = [], 0
    rows_i, cols_i = [], []
    for f in factors:
        codes, _ = pd.factorize(df[f])
        rows_i.append(np.arange(len(df)))
        cols_i.append(codes + off)
        off += codes.max() + 1
    X = sparse.csr_matrix((np.ones(sum(len(r) for r in rows_i)), (np.concatenate(rows_i), np.concatenate(cols_i))),
                          shape=(len(df), off))
    b = lsqr(X, y - y.mean(), atol=1e-10, btol=1e-10, iter_lim=5000)[0]
    res = y - y.mean() - X @ b
    return 1 - res.var() / y.var()


print("\n== share of the experts' rating variance explained (entries)")
for name, fs in [("labeler", ["lab"]), ("activity (class session)", ["cls"]), ("student-session", ["stu"]),
                 ("labeler + student-session (additive)", ["lab", "stu"]),
                 ("labeler x student-session (each labeler's own level per student)", ["cell"])]:
    print(f"  {name:66s} {r2_additive(E, fs):.3f}")
# time within session, on top of cells
E["cell_mean"] = E.groupby("cell")["rating"].transform("mean")
print("\n== within each labeler-student pair (what is left: change over the session)")
w = []
for _, g in E.groupby("cell"):
    if len(g) >= 10 and g["rating"].nunique() > 1:
        w.append(spearmanr(g["tfrac"], g["rating"]).statistic)
print(f"  Spearman of rating with time in session, mean over pairs: {np.nanmean(w):+.3f} (pairs {len(w)})")
print(f"  activity means: " + ", ".join(f"{k} {v:.2f}" for k, v in E.groupby("exp")["rating"].mean().items()))

print("\n== do the experts agree on WHO is attentive (student means) and WHEN (within student)?")
cm = E.groupby(["stu", "lab"])["rating"].mean().unstack()
labs = [c for c in cm.columns if cm[c].notna().sum() >= 30]
pairs = []
for i, a in enumerate(labs):
    for b in labs[i + 1:]:
        m = cm[[a, b]].dropna()
        if len(m) >= 20:
            pairs.append((a, b, len(m), spearmanr(m[a], m[b]).statistic))
for a, b, n, r in pairs:
    print(f"  {a} vs {b}: student-mean Spearman {r:+.3f} (n {n})")
print(f"  mean over pairs: {np.mean([p[3] for p in pairs]):+.3f}")

print("\n== is a student's level a trait? the same student across activities (each labeler)")
for lab in labs:
    g = E[E["lab"] == lab].groupby(["person", "exp"])["rating"].mean().unstack()
    rs = []
    ex = list(g.columns)
    for i, a in enumerate(ex):
        for b in ex[i + 1:]:
            m = g[[a, b]].dropna()
            if len(m) >= 10:
                rs.append(spearmanr(m[a], m[b]).statistic)
    if rs:
        print(f"  {lab}: mean Spearman of student means between activities {np.nanmean(rs):+.3f} ({len(rs)} activity pairs)")

print("\n== self-report against the experts, per student-session mean")
sm = S.groupby("stu")["rating"].mean()
em = E.groupby("stu")["rating"].mean()
m = pd.concat([sm, em], axis=1, keys=["self", "experts"]).dropna()
print(f"  Spearman {spearmanr(m['self'], m['experts']).statistic:+.3f} (n {len(m)})")
print("  self-report variance explained: student-session "
      f"{r2_additive(S, ['stu']):.3f}, activity {r2_additive(S, ['cls']):.3f}")
gs = S.groupby(["person", "exp"])["rating"].mean().unstack()
rs = []
for i, a in enumerate(gs.columns):
    for b in gs.columns[i + 1:]:
        mm = gs[[a, b]].dropna()
        if len(mm) >= 10:
            rs.append(spearmanr(mm[a], mm[b]).statistic)
print(f"  self: student means between activities {np.nanmean(rs):+.3f}")

print("\n== how each labeler uses the scale (share of 2/3/4/5, entries per student-session)")
for lab in labs:
    g = E[E["lab"] == lab]
    sh = g["rating"].clip(2, 5).value_counts(normalize=True).reindex([2, 3, 4, 5]).fillna(0)
    print(f"  {lab}: " + " / ".join(f"{x:.2f}" for x in sh) + f"; {len(g) / g['stu'].nunique():.1f} entries per student")
