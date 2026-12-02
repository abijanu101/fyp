#!/usr/bin/env python
"""Side-by-side report of the two loss arms of frag.visual_gru and the train-mean baseline.

Both arms (``weighted``: the Thesis's bin-weighted MSE; ``unweighted``: plain MSE) are fixed in
advance and both are reported; this script does not pick one. For each split it reads every run's
test predictions (``outputs/frag/results/<arm>/predictions/*_test.csv``), lines the two arms up row
by row, and reports:

* per arm: test MAE / RMSE / R2 pooled over folds, mean and SD over seeds;
* the train-mean constant baseline (the fold's training-target mean, as in visual_gru);
* paired differences with a subject-cluster bootstrap 95% CI:
  arm - baseline for each arm, and unweighted - weighted.
  A difference uses each row's error averaged over seeds (the "average seed"), so it matches the
  mean-over-seeds headline. Students are the resampling unit, as in the Thesis's bootstrap; rows of
  one student are strongly dependent, so rows are never resampled on their own.

Writes ``outputs/frag/results/comparison_<split>.csv`` and prints the tables.

    python -m frag.compare
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {"weighted": "{split}", "unweighted": "{split}_unweighted"}
KEYS = ["fold", "subject_experiment_id", "time_sec"]
RUN_RE = re.compile(r"_seed(\d+)_test\.csv$")


def load_arm(arm_dir: Path) -> pd.DataFrame:
    """All test predictions of one arm: KEYS + subject_id + true + one pred_<seed> column per seed."""
    files = sorted((arm_dir / "predictions").glob("*_test.csv"))
    if not files:
        raise FileNotFoundError(f"No test predictions in {arm_dir / 'predictions'}")
    by_seed: dict[int, list[pd.DataFrame]] = {}
    for f in files:
        match = RUN_RE.search(f.name)
        if not match:
            continue
        frame = pd.read_csv(f, usecols=KEYS + ["subject_id", "true", "pred"])
        by_seed.setdefault(int(match.group(1)), []).append(frame)
    merged = None
    for seed, parts in sorted(by_seed.items()):
        frame = pd.concat(parts, ignore_index=True).rename(columns={"pred": f"pred_{seed}"})
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{arm_dir}: duplicate prediction rows for seed {seed}")
        if merged is None:
            merged = frame
        else:
            before = len(merged)
            merged = merged.merge(frame.drop(columns=["subject_id", "true"]), on=KEYS, how="inner")
            if len(merged) != before:
                raise ValueError(f"{arm_dir}: seed {seed} predicts different rows than the other seeds")
    return merged


def baseline_means(arm_dir: Path) -> dict[str, float]:
    """Each fold's train-target mean (the constant baseline's prediction)."""
    desc = pd.read_csv(arm_dir / "split_description.csv")
    train = desc[desc["split"] == "train"]
    return dict(zip(train["fold"].astype(str), train["target_mean"].astype(float)))


def metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - true
    ss_tot = float(np.sum((true - true.mean()) ** 2))
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")}


def cluster_bootstrap_diff(subject: np.ndarray, err_a: np.ndarray, err_b: np.ndarray,
                           n_boot: int, seed: int) -> dict:
    """Difference in MAE and in RMSE between a and b, with a subject-cluster bootstrap 95% CI.

    err_a / err_b: rows x 2 arrays, column 0 = |error|, column 1 = error^2 (each already averaged
    over seeds). Each bootstrap draw resamples students with replacement and weights their rows by
    how often they were drawn."""
    codes, uniq = pd.factorize(subject)
    n_sub = len(uniq)
    count = np.bincount(codes, minlength=n_sub).astype(float)
    sums = {name: np.vstack([np.bincount(codes, weights=e[:, k], minlength=n_sub) for k in (0, 1)])
            for name, e in (("a", err_a), ("b", err_b))}

    def stat(weights):
        n = np.dot(weights, count)
        a_mae, a_mse = (np.dot(sums["a"][k], weights) / n for k in (0, 1))
        b_mae, b_mse = (np.dot(sums["b"][k], weights) / n for k in (0, 1))
        return a_mae - b_mae, np.sqrt(a_mse) - np.sqrt(b_mse)

    point = stat(np.ones(n_sub))
    rng = np.random.default_rng(seed)
    draws = np.array([stat(np.bincount(rng.integers(0, n_sub, n_sub), minlength=n_sub).astype(float))
                      for _ in range(n_boot)])
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return {"d_mae": point[0], "d_mae_ci_low": lo[0], "d_mae_ci_high": hi[0],
            "d_rmse": point[1], "d_rmse_ci_low": lo[1], "d_rmse_ci_high": hi[1],
            "subjects": n_sub}


def per_row_errors(frame: pd.DataFrame, pred_cols: list[str]) -> np.ndarray:
    """Rows x 2: mean over seeds of |error| and of error^2."""
    err = frame[pred_cols].to_numpy(float) - frame[["true"]].to_numpy(float)
    return np.column_stack([np.abs(err).mean(axis=1), (err ** 2).mean(axis=1)])


def compare_split(results_root: Path, split: str, n_boot: int, seed: int) -> pd.DataFrame | None:
    dirs = {arm: results_root / pattern.format(split=split) for arm, pattern in ARMS.items()}
    present = {arm: d for arm, d in dirs.items() if (d / "predictions").is_dir()}
    if not present:
        print(f"[{split}] no runs found; skipped")
        return None
    arms = {arm: load_arm(d) for arm, d in present.items()}
    means = baseline_means(next(iter(present.values())))
    for arm, d in present.items():
        other = baseline_means(d)
        if other.keys() != means.keys() or not all(np.isclose(other[k], means[k]) for k in means):
            raise ValueError(f"[{split}] the arms were trained on different splits ({arm})")

    names = list(arms)
    if len(arms) == 2:
        a, b = (arms[n] for n in names)
        joined = a.merge(b.drop(columns=["subject_id", "true"]), on=KEYS, how="inner",
                         suffixes=("", "_other"))
        if len(joined) != len(a) or len(joined) != len(b):
            raise ValueError(f"[{split}] the two arms predict different rows")
        base = a[KEYS + ["subject_id", "true"]]
    else:
        base = arms[names[0]][KEYS + ["subject_id", "true"]]
    rows_key = base.set_index(KEYS).index
    true = base["true"].to_numpy(float)
    subject = base["subject_id"].to_numpy()
    baseline_pred = base["fold"].astype(str).map(means).to_numpy(float)
    if np.isnan(baseline_pred).any():
        raise ValueError(f"[{split}] a fold has no training mean in split_description.csv")
    base_err = np.column_stack([np.abs(baseline_pred - true), (baseline_pred - true) ** 2])

    records, errors = [], {}
    for arm, frame in arms.items():
        frame = frame.set_index(KEYS).loc[rows_key].reset_index()
        pred_cols = [c for c in frame.columns if c.startswith("pred_")]
        per_seed = pd.DataFrame([metrics(true, frame[c].to_numpy(float)) for c in pred_cols])
        errors[arm] = per_row_errors(frame, pred_cols)
        diff = cluster_bootstrap_diff(subject, errors[arm], base_err, n_boot, seed)
        records.append({"split": split, "row": f"{arm} model", "seeds": len(pred_cols),
                        "mae_mean": per_seed["mae"].mean(), "mae_sd": per_seed["mae"].std(),
                        "rmse_mean": per_seed["rmse"].mean(), "rmse_sd": per_seed["rmse"].std(),
                        "r2_mean": per_seed["r2"].mean(), "r2_sd": per_seed["r2"].std(),
                        "vs": "baseline", **diff})
    b = metrics(true, baseline_pred)
    records.append({"split": split, "row": "train-mean baseline", "seeds": 0,
                    "mae_mean": b["mae"], "rmse_mean": b["rmse"], "r2_mean": b["r2"],
                    "subjects": len(np.unique(subject))})
    if len(errors) == 2:
        diff = cluster_bootstrap_diff(subject, errors["unweighted"], errors["weighted"], n_boot, seed)
        records.append({"split": split, "row": "unweighted - weighted", "vs": "weighted", **diff})
    return pd.DataFrame(records)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, default=Path("outputs/frag/results"))
    p.add_argument("--splits", nargs="+", default=["logo", "random"])
    p.add_argument("--bootstrap-runs", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    found = False
    for split in args.splits:
        table = compare_split(args.results_dir, split, args.bootstrap_runs, args.seed)
        if table is None:
            continue
        found = True
        out = args.results_dir / f"comparison_{split}.csv"
        table.to_csv(out, index=False)
        show = [c for c in ["row", "seeds", "mae_mean", "mae_sd", "rmse_mean", "r2_mean", "vs",
                            "d_mae", "d_mae_ci_low", "d_mae_ci_high", "d_rmse", "d_rmse_ci_low",
                            "d_rmse_ci_high"] if c in table.columns]
        print(f"\n=== {split} (students: {int(table['subjects'].max())}; a negative d_ means lower error)")
        print(table[show].round(4).to_string(index=False))
        print(f"saved {out}")
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
