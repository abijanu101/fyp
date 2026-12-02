#!/usr/bin/env python
"""Train and evaluate the Thesis visual GRU on the FYP seat-crop dataset.

A script version of ``Visual Baseline.ipynb``: the same per-second grid, 10-second sequences,
missing-frame flags, CLIP ViT-L/14 features, ``Feature_GRU``, weighted MSE loss, Adam,
ReduceLROnPlateau, early stopping on validation RMSE and ten training seeds. What differs:

* Input: seat crops from the classroom cameras (``frag/seat_crops.py``), not face images.
* No demographics. The notebook chose its split with age and gender; here the splits use no
  demographic attribute, and no group-fairness metric is computed.
* Two evaluation schemes (``--split``):
    - ``logo`` (headline, matches the FYP): each DIPSER group is the test set once; validation
      subjects for early stopping are drawn from the training groups only.
    - ``random``: one random 70/15/15 subject split (the notebook's proportions, no stratification),
      for a rough comparison with the thesis's own numbers.
* A frame whose crop has no CLIP feature (extraction failed) counts as a missing frame (flag 1);
  the notebook would have fed a zero vector with flag 0.
* Loss-weight bins cover the whole 1-5 scale ([1, 2, 2.5, 3, 3.5, 5]); the notebook's
  [2, ..., 4.75] left ratings below 2 or above 4.75 unbinned (weight 1), and seat-crop targets
  reach both ends of the scale.
* Features are kept in memory (on the GPU when there is one) instead of a DataLoader over a memmap.
* A diagnostic quadratic kappa on ratings rounded to 1-5 is reported next to MAE/RMSE/R2.
* Two loss arms, both fixed before any full run (``--loss``): ``weighted`` is the notebook's
  inverse-frequency weighted MSE (alpha 0.5); ``unweighted`` is plain MSE (alpha 0). Both are
  reported side by side (``python -m frag.compare``); neither is picked on test results.

Nothing is chosen on test data: the split, the hyperparameters and the early-stopping rule are
fixed before training, and early stopping sees only validation subjects.

Adapted from github.com/cfragiadakis/Thesis (Visual Baseline.ipynb), MIT licence
(frag/THESIS_LICENSE). Run from the FYP repository root::

    python -m frag.visual_gru --split logo
    python -m frag.visual_gru --split logo --loss unweighted
    python -m frag.visual_gru --split random
    python -m frag.visual_gru --split random --loss unweighted
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import train_test_split

from frag import evaluation as ev

SEQUENCE_LENGTH = 10
MAX_MISSING_VISUAL_FRAMES = SEQUENCE_LENGTH - 1  # drop a sequence only if every frame is missing
ATTENTION_BINS = [1, 2, 2.5, 3, 3.5, 5]
WEIGHT_ALPHA = 0.5
LOSS_ALPHA = {"weighted": WEIGHT_ALPHA, "unweighted": 0.0}  # alpha 0: every sample weight 1
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 50
PATIENCE = 7
RUN_SEEDS = [42, 100, 2000, 2025, 2026, 2027, 2048, 4096, 7000, 8192]
SPLIT_SEED = 42
VAL_FRACTION_LOGO = 0.15
EXPERIMENT_NAME = "FYP Seat Crops Visual GRU"


# ----------------------------------------------------------------------------- data


def load_frames(dataset_path: Path, index_path: Path) -> pd.DataFrame:
    """Dataset rows with a ``feature_row`` into the CLIP feature store (-1 if none)."""
    df = pd.read_parquet(dataset_path)
    index = pd.read_parquet(index_path)
    row_by_path = dict(zip(index["image_path"], index["feature_row"]))
    df["feature_row"] = df["image_path"].map(row_by_path).fillna(-1).astype(np.int64)
    return df


def per_second_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Every second from each sequence's first to last frame; absent seconds are missing input."""
    parts = []
    keep = ["subject_experiment_id", "subject_id", "group", "time_sec", "feature_row", "attention"]
    for sequence_id, seq in df[keep].groupby("subject_experiment_id", sort=True):
        seq = seq.sort_values("time_sec").drop_duplicates("time_sec", keep="first")
        seconds = pd.DataFrame({"time_sec": np.arange(seq["time_sec"].min(), seq["time_sec"].max() + 1)})
        grid = seconds.merge(seq, on="time_sec", how="left")
        grid["subject_experiment_id"] = sequence_id
        grid["subject_id"] = seq["subject_id"].iloc[0]
        grid["group"] = seq["group"].iloc[0]
        grid["feature_row"] = grid["feature_row"].fillna(-1).astype(np.int64)
        parts.append(grid)
    grid = pd.concat(parts, ignore_index=True)
    grid["missing_visual_input"] = (grid["feature_row"] < 0).astype(np.float32)
    return grid


def build_sequences(grid: pd.DataFrame, length: int = SEQUENCE_LENGTH,
                    max_missing: int = MAX_MISSING_VISUAL_FRAMES) -> pd.DataFrame:
    """One sample per second that has a target: the previous ``length`` seconds of features."""
    records = []
    for sequence_id, seq in grid.groupby("subject_experiment_id", sort=True):
        seq = seq.sort_values("time_sec")
        if len(seq) < length:
            continue
        rows = seq["feature_row"].to_numpy(np.int64)
        missing = seq["missing_visual_input"].to_numpy(np.float32)
        target = seq["attention"].to_numpy(float)
        seconds = seq["time_sec"].to_numpy(int)
        window_rows = np.lib.stride_tricks.sliding_window_view(rows, length)
        window_missing = np.lib.stride_tricks.sliding_window_view(missing, length)
        end_target = target[length - 1:]
        keep = ~np.isnan(end_target) & (window_missing.sum(axis=1) <= max_missing)
        for k in np.flatnonzero(keep):
            records.append({
                "subject_experiment_id": sequence_id,
                "subject_id": seq["subject_id"].iloc[0],
                "group": seq["group"].iloc[0],
                "time_sec": int(seconds[k + length - 1]),
                "feature_rows": window_rows[k].copy(),
                "missing_flags": window_missing[k].copy(),
                "target": float(end_target[k]),
            })
    return pd.DataFrame(records)


# ----------------------------------------------------------------------------- splits


def random_subject_split(subjects, seed: int = SPLIT_SEED):
    """70/15/15 split of subject ids, no stratification (the notebook's proportions)."""
    subjects = np.array(sorted(set(subjects)))
    if len(subjects) < 3:
        raise ValueError(f"Need at least 3 subjects for a train/val/test split, got {len(subjects)}")
    train, temp = train_test_split(subjects, test_size=0.3, random_state=seed)
    if len(temp) < 2:
        raise ValueError("Too few subjects to give validation and test at least one each")
    val, test = train_test_split(temp, test_size=0.5, random_state=seed)
    return [{"fold": "random", "train": set(train), "val": set(val), "test": set(test)}]


def logo_folds(sequences: pd.DataFrame, seed: int = SPLIT_SEED, val_fraction: float = VAL_FRACTION_LOGO):
    """Each group is the test set once; validation subjects come from the training groups."""
    subject_group = sequences[["subject_id", "group"]].drop_duplicates()
    if subject_group["subject_id"].duplicated().any():
        raise ValueError("A subject_id appears in more than one group")
    groups = sorted(subject_group["group"].unique())
    if len(groups) < 2:
        raise ValueError(f"Leave-one-group-out needs at least 2 groups, got {groups}")
    folds = []
    for i, held_out in enumerate(groups):
        test = set(subject_group.loc[subject_group["group"] == held_out, "subject_id"])
        pool = np.array(sorted(set(subject_group["subject_id"]) - test))
        if len(pool) < 2:
            raise ValueError(f"Fold {held_out}: fewer than 2 training subjects")
        n_val = max(1, int(round(val_fraction * len(pool))))
        rng = np.random.default_rng(seed + i)
        val = set(rng.choice(pool, size=n_val, replace=False))
        folds.append({"fold": held_out, "train": set(pool) - val, "val": val, "test": test})
    return folds


def check_fold(fold: dict) -> None:
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = fold[a] & fold[b]
        if overlap:
            raise AssertionError(f"Fold {fold['fold']}: subjects in both {a} and {b}: {sorted(overlap)[:5]}")
    for name in ("train", "val", "test"):
        if not fold[name]:
            raise AssertionError(f"Fold {fold['fold']}: empty {name} set")


def add_attention_bin_weights(train_df, val_df, test_df, alpha=WEIGHT_ALPHA):
    """Inverse-frequency weights per attention bin, learned on train only (as in the notebook)."""
    out = [d.copy() for d in (train_df, val_df, test_df)]
    train_bins = pd.cut(out[0]["target"], bins=ATTENTION_BINS, include_lowest=True)
    counts = train_bins.value_counts().sort_index()
    nonzero = counts[counts > 0]
    weights = (len(out[0]) / (len(nonzero) * nonzero)) ** alpha
    for d in out:
        bins = pd.cut(d["target"], bins=ATTENTION_BINS, include_lowest=True)
        d["attention_bin"] = bins.astype(str)
        d["sample_weight"] = bins.map(weights).astype(float).fillna(1.0)
    mean_w = out[0]["sample_weight"].mean()
    for d in out:
        d["sample_weight"] = d["sample_weight"] / mean_w
    table = pd.DataFrame({"bin": counts.index.astype(str), "train_count": counts.values,
                          "weight": [float(weights.get(b, np.nan) / mean_w) for b in counts.index]})
    return (*out, table)


# ----------------------------------------------------------------------------- model


class Feature_GRU(nn.Module):
    """Unchanged from Visual Baseline.ipynb."""

    def __init__(self, feature_dim=768, hidden_size=128, dropout=0.3):
        super().__init__()
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim + 1, 512), nn.LayerNorm(512), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(input_size=512, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.temporal_norm = nn.LayerNorm(hidden_size)
        self.regressor = nn.Sequential(
            nn.Linear(hidden_size, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, visual_features, missing_flags):
        features = torch.cat([visual_features, missing_flags.unsqueeze(-1)], dim=-1)
        output, _ = self.gru(self.feature_projection(features))
        return self.regressor(self.temporal_norm(output[:, -1, :])).squeeze(1)


class SplitTensors:
    """A split's sequences as device tensors; features are gathered per batch."""

    def __init__(self, seq_df: pd.DataFrame, device):
        self.df = seq_df.reset_index(drop=True)
        self.rows = torch.as_tensor(np.stack(self.df["feature_rows"].to_numpy()), device=device)
        self.flags = torch.as_tensor(np.stack(self.df["missing_flags"].to_numpy()), device=device)
        self.target = torch.as_tensor(self.df["target"].to_numpy(np.float32), device=device)
        self.weight = torch.as_tensor(self.df["sample_weight"].to_numpy(np.float32), device=device)

    def __len__(self):
        return len(self.df)

    def batch(self, features: torch.Tensor, idx: torch.Tensor):
        rows = self.rows[idx]
        valid = (rows >= 0).unsqueeze(-1).to(features.dtype)
        x = features[rows.clamp_min(0)] * valid
        return x, self.flags[idx], self.target[idx], self.weight[idx]


def run_arm(split: str, loss: str) -> str:
    """Results/models folder name: the split, plus a suffix for the non-default loss arm.

    The weighted arm keeps the plain split name so earlier runs stay where they were."""
    return split if loss == "weighted" else f"{split}_{loss}"


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def qwk_rounded(y_true, y_pred) -> float:
    """Diagnostic only: quadratic kappa after rounding both to the 1-5 scale."""
    t = np.clip(np.rint(y_true), 1, 5).astype(int)
    p = np.clip(np.rint(y_pred), 1, 5).astype(int)
    if len(np.unique(t)) < 2 and len(np.unique(p)) < 2:
        return float("nan")
    return float(cohen_kappa_score(t, p, weights="quadratic", labels=[1, 2, 3, 4, 5]))


def predict(model, split: SplitTensors, features, batch_size: int) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(split), batch_size * 8):
            idx = torch.arange(start, min(start + batch_size * 8, len(split)), device=split.rows.device)
            x, flags, _, _ = split.batch(features, idx)
            out.append(model(x, flags).float().cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def prediction_frame(split: SplitTensors, pred: np.ndarray) -> pd.DataFrame:
    frame = split.df[["subject_experiment_id", "subject_id", "group", "time_sec", "attention_bin"]].copy()
    frame.insert(0, "true", split.df["target"].to_numpy(float))
    frame.insert(0, "pred", pred.astype(float))
    return frame


def metrics_of(frame: pd.DataFrame) -> dict:
    out = ev.compute_prediction_metrics(frame)
    out["qwk_rounded"] = qwk_rounded(frame["true"].to_numpy(), frame["pred"].to_numpy())
    return out


def train_run(train: SplitTensors, val: SplitTensors, features, seed: int, model_path: Path,
              device, epochs: int, patience: int, batch_size: int, log=print):
    set_global_seed(seed)
    model = Feature_GRU(feature_dim=features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.3, patience=3)
    criterion = nn.MSELoss(reduction="none")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best, best_epoch, bad_epochs, history = float("inf"), None, 0, []

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(train), generator=generator).to(device)
        total, preds, trues, n_batches = 0.0, [], [], 0
        for start in range(0, len(train), batch_size):
            idx = order[start:start + batch_size]
            x, flags, y, w = train.batch(features, idx)
            pred = model(x, flags)
            loss = (criterion(pred, y) * w).sum() / w.sum().clamp_min(1e-8)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += float(loss.item())
            n_batches += 1
            preds.append(pred.detach().float().cpu().numpy())
            trues.append(y.detach().cpu().numpy())
        preds, trues = np.concatenate(preds), np.concatenate(trues)
        val_pred = predict(model, val, features, batch_size)
        val_true = val.df["target"].to_numpy(float)
        val_rmse = float(np.sqrt(np.mean((val_pred - val_true) ** 2)))
        val_mae = float(np.mean(np.abs(val_pred - val_true)))
        scheduler.step(val_rmse)
        history.append({"epoch": epoch + 1, "train_loss": total / max(n_batches, 1),
                        "train_mae": float(np.mean(np.abs(preds - trues))),
                        "train_rmse": float(np.sqrt(np.mean((preds - trues) ** 2))),
                        "val_mae": val_mae, "val_rmse": val_rmse})
        log(f"    epoch {epoch + 1:02d} | train MAE {history[-1]['train_mae']:.4f} | "
            f"val MAE {val_mae:.4f} | val RMSE {val_rmse:.4f}")
        if val_rmse < best:
            best, best_epoch, bad_epochs = val_rmse, epoch, 0
            torch.save(copy.deepcopy(model.state_dict()), model_path)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                log("    early stopping")
                break

    if best_epoch is None:
        raise RuntimeError(f"Validation RMSE was never finite (seed {seed}); training diverged")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    return model, {"best_epoch": best_epoch + 1, "num_epochs_run": len(history),
                   "best_val_rmse": best, "history": history}


# ----------------------------------------------------------------------------- reporting


def describe(name: str, seq: pd.DataFrame) -> dict:
    return {"split": name, "sequences": int(len(seq)), "subjects": int(seq["subject_id"].nunique()),
            "groups": sorted(seq["group"].unique().tolist()),
            "target_mean": float(seq["target"].mean()) if len(seq) else None,
            "visual_missing_rate": float(np.mean(np.stack(seq["missing_flags"].to_numpy()))) if len(seq) else None}


def code_version() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return None


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", type=Path, default=Path("outputs/frag/data/fyp_seat_crops.parquet"))
    p.add_argument("--features", type=Path,
                   default=Path("outputs/frag/data/clip_vitl14_features/ALL_clip_vitl14_frame_features.npy"))
    p.add_argument("--index", type=Path,
                   default=Path("outputs/frag/data/clip_vitl14_features/ALL_clip_vitl14_frame_index.parquet"))
    p.add_argument("--split", choices=["logo", "random"], default="logo")
    p.add_argument("--loss", choices=sorted(LOSS_ALPHA), default="weighted",
                   help="weighted: the notebook's bin-weighted MSE (default); unweighted: plain MSE.")
    p.add_argument("--seeds", type=int, nargs="+", default=RUN_SEEDS)
    p.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    p.add_argument("--patience", type=int, default=PATIENCE)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    p.add_argument("--bootstrap-runs", type=int, default=1000)
    p.add_argument("--results-dir", type=Path, default=Path("outputs/frag/results"))
    p.add_argument("--models-dir", type=Path, default=Path("outputs/frag/models"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--quiet", action="store_true", help="Do not print every epoch.")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    device = torch.device(args.device)
    log_epoch = (lambda *_: None) if args.quiet else print
    arm = run_arm(args.split, args.loss)
    alpha = LOSS_ALPHA[args.loss]
    results_dir = args.results_dir / arm
    models_dir = args.models_dir / arm
    (results_dir / "predictions").mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"Torch {torch.__version__}, device {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # ---- data and data checks
    frames = load_frames(args.dataset, args.index)
    no_feature = int(((frames["feature_row"] < 0)).sum())
    print(f"Dataset: {len(frames)} crops, {frames['subject_experiment_id'].nunique()} sequences, "
          f"{frames['subject_id'].nunique()} subjects; crops without a CLIP feature: {no_feature}")
    features_np = np.load(args.features, mmap_mode="r")
    if frames["feature_row"].max() >= len(features_np):
        raise ValueError("feature_row beyond the feature store: index and features do not match")
    features = torch.as_tensor(np.ascontiguousarray(features_np), device=device)
    grid = per_second_grid(frames)
    sequences = build_sequences(grid)
    if sequences.empty:
        raise ValueError("No sequences: every subject has fewer than 10 seconds or no target")
    print(f"Sequences: {len(sequences)} from {sequences['subject_experiment_id'].nunique()} subject sessions; "
          f"seconds missing a crop: {float(grid['missing_visual_input'].mean()):.3%}")

    folds = (logo_folds(sequences) if args.split == "logo"
             else random_subject_split(sequences["subject_id"].unique()))
    membership = []
    for fold in folds:
        check_fold(fold)
        for name in ("train", "val", "test"):
            membership += [{"fold": fold["fold"], "split": name, "subject_id": s} for s in sorted(fold[name])]
    pd.DataFrame(membership).to_csv(results_dir / "split_membership.csv", index=False)

    # ---- training
    run_rows, fold_rows, descriptions, imbalance = [], [], [], []
    test_frames = {seed: [] for seed in args.seeds}
    baseline_frames = []
    histories = {}
    for fold in folds:
        tr = sequences[sequences["subject_id"].isin(fold["train"])]
        va = sequences[sequences["subject_id"].isin(fold["val"])]
        te = sequences[sequences["subject_id"].isin(fold["test"])]
        tr, va, te, table = add_attention_bin_weights(tr, va, te, alpha=alpha)
        imbalance.append(table.assign(fold=fold["fold"]))
        for name, d in (("train", tr), ("val", va), ("test", te)):
            descriptions.append({"fold": fold["fold"], **describe(name, d)})
        print(f"\n=== fold {fold['fold']}: train {len(tr)} seq / {tr.subject_id.nunique()} subj, "
              f"val {len(va)} / {va.subject_id.nunique()}, test {len(te)} / {te.subject_id.nunique()}")
        if min(len(tr), len(va), len(te)) == 0:
            raise ValueError(f"Fold {fold['fold']}: an empty split; not enough labelled sequences")
        baseline_frames.append(ev.make_mean_baseline_predictions(tr, te).assign(group=te["group"].to_numpy()))
        train_t, val_t, test_t = (SplitTensors(d, device) for d in (tr, va, te))

        for seed in args.seeds:
            run_name = f"visual_gru_{arm}_{fold['fold']}_seed{seed}"
            print(f"  -- {run_name}")
            model, info = train_run(train_t, val_t, features, seed, models_dir / f"{run_name}.pt", device,
                                    args.epochs, args.patience, args.batch_size, log=log_epoch)
            val_frame = prediction_frame(val_t, predict(model, val_t, features, args.batch_size))
            test_frame = prediction_frame(test_t, predict(model, test_t, features, args.batch_size))
            test_frame.insert(0, "fold", fold["fold"])
            test_frames[seed].append(test_frame)
            histories[run_name] = info["history"]
            ev.save_prediction_frame(test_frame, results_dir / "predictions" / f"{run_name}_test.csv")
            vm, tm = metrics_of(val_frame), metrics_of(test_frame)
            print(f"     best epoch {info['best_epoch']} | val MAE {vm['mae']:.4f} | test MAE {tm['mae']:.4f} "
                  f"| test RMSE {tm['rmse']:.4f} | test R2 {tm['r2']:.4f}")
            fold_rows.append({"run_name": run_name, "fold": fold["fold"], "seed": seed,
                              "best_epoch": info["best_epoch"], "num_epochs_run": info["num_epochs_run"],
                              "model_path": (models_dir / f"{run_name}.pt").as_posix(),
                              **{f"val_{k}": v for k, v in vm.items() if not isinstance(v, (list, dict))},
                              **{f"test_{k}": v for k, v in tm.items() if not isinstance(v, (list, dict))}})

    # ---- pooled results per seed (for logo: every subject is tested exactly once)
    pooled = {}
    for seed, parts in test_frames.items():
        frame = pd.concat(parts, ignore_index=True)
        pooled[f"seed{seed}"] = frame
        m = metrics_of(frame)
        run_rows.append({"seed": seed, **{f"test_{k}": v for k, v in m.items() if not isinstance(v, (list, dict))}})
    seed_results = pd.DataFrame(run_rows)
    summary_cols = ["test_mae", "test_rmse", "test_r2", "test_qwk_rounded", "test_one_off_accuracy"]
    seed_summary = seed_results[summary_cols].agg(["mean", "std", "min", "median", "max"]).T.reset_index(names="metric")

    baseline = pd.concat(baseline_frames, ignore_index=True)
    ensemble = next(iter(pooled.values())).copy()
    ensemble["pred"] = np.mean([f["pred"].to_numpy(float) for f in pooled.values()], axis=0)
    reference = pd.DataFrame([
        {"model": "train-mean constant baseline", **metrics_of(baseline)},
        {"model": f"{len(pooled)}-seed prediction ensemble (diagnostic)", **metrics_of(ensemble)},
    ]).drop(columns=["binary_confusion_matrix"])
    bootstrap, _ = ev.bootstrap_table(pooled, cluster_col="subject_id", n_boot=args.bootstrap_runs, seed=SPLIT_SEED)

    pd.DataFrame(fold_rows).to_csv(results_dir / "fold_seed_results.csv", index=False)
    seed_results.to_csv(results_dir / "seed_results.csv", index=False)
    seed_summary.to_csv(results_dir / "seed_summary.csv", index=False)
    reference.to_csv(results_dir / "reference_baselines.csv", index=False)
    bootstrap.to_csv(results_dir / "subject_bootstrap_summary.csv", index=False)
    pd.DataFrame(descriptions).to_csv(results_dir / "split_description.csv", index=False)
    pd.concat(imbalance, ignore_index=True).to_csv(results_dir / "train_bin_weights.csv", index=False)
    ev.save_prediction_frame(ensemble, results_dir / "seed_ensemble_test_predictions.csv")

    manifest = {
        "experiment": EXPERIMENT_NAME, "split": args.split, "loss_arm": args.loss, "arm": arm,
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "constants": {"sequence_length": SEQUENCE_LENGTH, "max_missing": MAX_MISSING_VISUAL_FRAMES,
                      "attention_bins": ATTENTION_BINS, "weight_alpha": alpha,
                      "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
                      "split_seed": SPLIT_SEED, "val_fraction_logo": VAL_FRACTION_LOGO,
                      "loss": "bin-weighted MSE" if alpha else "MSE", "early_stopping": "validation RMSE"},
        "data": {"dataset_rows": int(len(frames)), "crops_without_feature": no_feature,
                 "sequences": int(len(sequences)), "subjects": int(sequences["subject_id"].nunique()),
                 "seconds_missing_crop": float(grid["missing_visual_input"].mean())},
        "split_description": descriptions,
        "seed_summary": seed_summary.to_dict("records"),
        "reference": reference.to_dict("records"),
        "code_commit": code_version(),
        "versions": {"python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "platform": platform.platform()},
        "histories": histories,
        "seconds": round(time.time() - started, 1),
    }
    (results_dir / "run_manifest.json").write_text(json.dumps(json_safe(manifest), indent=2, default=str),
                                                   encoding="utf-8")
    print("\nPer-seed test metrics (pooled over folds):")
    print(seed_summary.round(4).to_string(index=False))
    print("\nReference:")
    print(reference[["model", "mae", "rmse", "r2", "qwk_rounded"]].round(4).to_string(index=False))
    print(f"\nSaved results to {results_dir} and models to {models_dir} ({manifest['seconds']} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
