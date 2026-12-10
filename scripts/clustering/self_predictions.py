"""Held-out self-report predictions of one experiment 10 arm on any clip, for the self-report viewer
(scripts/data_visualization/self_viewer.py), which calls these functions itself. Everything is
cached in tmp/self_viewer/<arm>/ and computed on first use:

  models.joblib     the arm's three fold models, refitted exactly as scripts.clustering.ablation fits
                    them on the group split (leave one group out; the default arm, `normalised+sync`,
                    is the best self-report input so far, experiment 10b). About 6 minutes, once
  grid/<stem>.csv   one clip's prediction for every (2 s grid window, track), by the fold model that
                    never saw the clip's group, with the arm's synchrony features computed for those
                    windows with the run's settings (the candidates' params.json). About a minute per clip

  python -m scripts.clustering.self_predictions [--arm normalised+sync] [--force]

trains (or retrains with --force) the fold models ahead of time and prints each fold's self-report
Spearman, each entry counted once as train_models.per_entry counts it; for normalised+sync this
matches experiment 10b's fold results (0.111 / 0.093 / 0.033, mean 0.079).
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.clustering.ablation import arm_spec
from scripts.clustering.candidates import window_candidates
from scripts.clustering.common import (SELF, TrackStandardiser, available_channels, base_columns,
                                       candidate_columns, descriptor_sets, fit_model, fold_context, folds,
                                       label_table, latest_candidates, load, load_candidates, load_session,
                                       per_track_normalised)
from src.labels.interp import to_rating

CACHE = Path("tmp/self_viewer")
DEFAULT_ARM = "normalised+sync"


def cache_dir(arm: str) -> Path:
    return CACHE / arm


def train_fold_models(cfg: dict, out: Path, arm: str = DEFAULT_ARM, log=print) -> dict:
    """Fit the arm's three fold models (group split), save them to the cache and return the bundle."""
    t0 = time.monotonic()
    log("training the fold models (once; about 6 minutes) ...")
    log("  loading the label rows ...")
    rows, windows = label_table(cfg, with_windows=True)
    cdir = latest_candidates(Path(out), None)
    log(f"  loading the candidate features ({cdir.name}; the slow part) ...")
    rows = load_candidates(rows, cdir)
    base, cands = base_columns(cfg, rows), candidate_columns(rows)
    which, extra = arm_spec(arm, cands)
    if which not in ("rows", "normed"):
        raise SystemExit(f"arm {arm!r}: only arms on the plain or normalised rows are supported")
    cols = base + extra
    log(f"  {arm}: {len(cols)} inputs ({len(extra)} synchrony), {len(rows)} rows; normalising per student ...")
    data = per_track_normalised(cfg, rows, base) if which == "normed" else rows
    X = data.reindex(columns=cols).to_numpy(float)
    models = {}
    for g, tr, te in folds(rows, "group"):
        G = fold_context(cfg, data, windows, tr, "classified", "group")
        model = fit_model(cfg, data, cols, tr)
        models[g] = model
        held = rows.loc[te, ["entry_id", "labeler", "rating"]].assign(pred=to_rating(model.predict(X[te], G[te])[SELF]))
        s = held[held["labeler"] == SELF].groupby("entry_id").agg(pred=("pred", "mean"), rating=("rating", "first"))
        log(f"  fold {g} trained: held-out self-report Spearman {spearmanr(s['pred'], s['rating'])[0]:+.3f} "
            f"on {len(s)} entries")
    bundle = {"arm": arm, "which": which, "base": base, "extra": extra, "cols": cols, "g_width": G.shape[1],
              "candidates": cdir.name, "candidate_params": json.loads((cdir / "params.json").read_text()),
              "models": models}
    d = cache_dir(arm)
    if (d / "grid").exists():
        shutil.rmtree(d / "grid")                  # clip predictions of older models are stale
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / "models.joblib")
    log(f"  saved {d / 'models.joblib'} ({(time.monotonic() - t0) / 60:.1f} min)")
    return bundle


def load_or_train(cfg: dict, out: Path, arm: str = DEFAULT_ARM, log=print) -> dict:
    path = cache_dir(arm) / "models.joblib"
    if path.exists():
        log(f"fold models: cached ({path})")
        return joblib.load(path)
    return train_fold_models(cfg, out, arm, log)


def grid_predictions(cfg: dict, out: Path, bundle: dict, stem: str, log=print) -> pd.DataFrame:
    """Held-out self-report prediction for every (grid window, track) of one clip: window, t (the
    window's centre, camera clock), tid, pred (1-5). Cached per clip."""
    path = cache_dir(bundle["arm"]) / "grid" / f"{stem}.csv"
    if path.exists():
        log(f"clip predictions: cached ({path})")
        return pd.read_csv(path)
    t0 = time.monotonic()
    log("computing this clip's predictions for every 2 s window (once per clip; about a minute) ...")
    model = bundle["models"][stem.split("__")[0]]          # the fold that held this clip's group out
    sd = load_session(cfg, stem)
    grid = sd.tracks
    if grid.empty:
        return pd.DataFrame(columns=["window", "t", "tid", "pred"])
    data = grid.copy()
    if bundle["which"] == "normed":
        trk = [c for c in bundle["base"] if c.startswith("trk.") and c in grid]
        data[trk] = TrackStandardiser(grid, trk).transform(grid)
    if bundle["extra"]:
        p = bundle["candidate_params"]
        std = TrackStandardiser(grid, descriptor_sets(list(grid.columns), Path(out))[p["set_name"]])
        chans = [c for c in p["channels"] if c in available_channels(sd)]
        recs = []
        for wi, w in enumerate(sd.windows):
            tracks, gw = sd.visible(w), grid[grid["window"] == wi]
            if tracks and not gw.empty:
                Xg = pd.DataFrame(std.transform(gw), index=gw["tid"].astype(int).to_numpy())
                X = Xg[~Xg.index.duplicated()].reindex([int(tr.tid) for tr in tracks]).to_numpy(float)
                recs += [{"window": wi, **r} for r in window_candidates(sd, w, tracks, X, chans, p)]
            if (wi + 1) % 25 == 0 or wi + 1 == len(sd.windows):
                log(f"  synchrony features: window {wi + 1}/{len(sd.windows)} ({time.monotonic() - t0:.0f} s)")
        if recs:
            data = data.merge(pd.DataFrame(recs), on=["window", "tid"], how="left")
    X = data.reindex(columns=bundle["cols"]).to_numpy(float)
    G = np.full((len(X), bundle["g_width"]), 1.0 / bundle["g_width"])   # one shared expert: context unused
    win = data["window"].astype(int).to_numpy()
    mid = np.array([(w.t_start + w.t_end) / 2 for w in sd.windows])
    df = pd.DataFrame({"window": win, "t": mid[win], "tid": data["tid"].astype(int).to_numpy(),
                       "pred": to_rating(model.predict(X, G)[SELF])})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log(f"  done ({time.monotonic() - t0:.0f} s), cached in {path}")
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="docs/experiments/10_clustering.json")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/experiments/10_clustering_v2")
    ap.add_argument("--arm", default=DEFAULT_ARM)
    ap.add_argument("--force", action="store_true", help="retrain even if the fold models are cached")
    args = ap.parse_args()
    cfg, out = load(args)
    if args.force:
        train_fold_models(cfg, out, args.arm, lambda m: print(m, flush=True))
    else:
        load_or_train(cfg, out, args.arm, lambda m: print(m, flush=True))


if __name__ == "__main__":
    main()
