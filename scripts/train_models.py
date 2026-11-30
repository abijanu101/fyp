"""Train and evaluate the SPU gate and engagement experts under leave-one-group-out (design §7, §8, §11).

  python -m scripts.train_models [--config configs/deliverable3.json] [--set labels.tau_att=3 ...]

Reads features cached by `run_pipeline extract`, attaches labels, and writes
  <output_dir>/results/<config hash>.json   every metric, tagged with the full config hash
  <output_dir>/models/<config hash>.joblib  gate + mixture fit on all groups, for `run_pipeline infer`

Aggregation (config engagement.aggregate, see src/experts/levels.py):
  early  the experts see one row per window (Vec) and are trained on window labels;
  late   the experts see one row per (window, visible student): that student's features (+ the
         window's Vec if engagement.use_class_context) and are trained on that student's own label.
         Tracks are linked to students with SID-TID association (training only, design §4).
Either way the window score is the mean of its rows' probabilities, and every metric is computed
on window labels, so the two modes are directly comparable.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.run_pipeline import features_dir, parse_sets, session_stem, tracks_dir
from src.core import jsonio
from src.core.config import use_class_context, config_hash, load_config
from src.experts.columns import add_class_relative, model_columns, track_inputs
from src.core.pipeline import SCENE_PREFIX, VEC_PREFIX
from src.core.store import load_track
from src.core.types import SessionKey, Window
from src.datasets import DipserIndex
from src.evaluation import binary_metrics, context_metrics
from src.experts import (EXPERTS, EngagementRows, ExpertMixture, HandWeightedExpert, decision_threshold,
                         early_rows, fit_engagement, late_rows, predict_windows, student_key)
from src.ingestion import aug_tag, hflip_boxes
from src.labels import label_session, labeler_labels_session, student_labels_session
from src.spu import GATES, context_probs, logo_splits
from src.tracking import associate_sids


# Session-cameras the dataset does not have, per (group, experiment): how many of its in-scope cameras
# may be absent (docs/experiments/01_dipser.md §6: group_02/experiment_05 has one front camera).
KNOWN_ABSENT = {("group_02", "experiment_05"): 2}


def data_manifest(cfg: dict) -> dict:
    """What a training run is built from: the in-scope session-cameras (config `dataset`), those whose
    ZIP is on disk, and those with a cached window table. `complete` is True when every in-scope
    recording the dataset has is extracted (only KNOWN_ABSENT may be missing). `digest` identifies
    the extracted inputs (names and sizes of their window tables)."""
    import hashlib

    index = DipserIndex.from_config(cfg)
    d = cfg["dataset"]
    expected = [SessionKey(g, e, c) for g in d["groups"] for e in d["experiments"] for c in d["cameras"]]
    on_disk = {session_stem(k) for k in index.sessions()}
    csvs = window_csvs(cfg)
    extracted = sorted(p.stem for p in csvs)
    missing = [k for k in expected if session_stem(k) not in set(extracted)]
    by_session: dict = {}
    for k in missing:
        by_session[(k.group, k.experiment)] = by_session.get((k.group, k.experiment), 0) + 1
    unexplained = [session_stem(k) for k in missing
                   if by_session[(k.group, k.experiment)] > KNOWN_ABSENT.get((k.group, k.experiment), 0)]
    sig = json.dumps([(p.stem, p.stat().st_size) for p in csvs])
    return {"expected": len(expected), "on_disk": len(on_disk), "extracted": len(extracted),
            "missing_unexplained": unexplained, "complete": not unexplained, "recordings": extracted,
            "digest": hashlib.sha256(sig.encode()).hexdigest()}


def code_commit() -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              timeout=10).stdout.strip() or None
    except Exception:
        return None


def package_versions() -> dict:
    """Versions of the packages a run's numbers depend on (None where not installed)."""
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in ("numpy", "pandas", "scikit-learn", "scipy", "torch", "ultralytics", "boxmot", "opencv-python"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def run_identity(cfg: dict, partial: bool) -> tuple[str, dict]:
    """(run id, provenance). A complete run is named by its config hash, as before. A run on part of
    the data must be asked for (--partial) and gets its own name, so it never overwrites the full
    run's results, predictions or model."""
    h, m = config_hash(cfg), data_manifest(cfg)
    if not m["complete"] and not partial:
        raise SystemExit(f"{len(m['missing_unexplained'])} in-scope recordings have no window table "
                         f"(e.g. {m['missing_unexplained'][:3]}); {m['extracted']} of {m['expected']} extracted. "
                         f"Extract them, or pass --partial to train on what is there under a separate run id.")
    rid = h if m["complete"] else f"{h[:16]}-partial-{m['digest'][:8]}"
    return rid, {"run_id": rid, "config_hash": h, "partial": not m["complete"], "code_commit": code_commit(),
                 "packages": package_versions(),
                 "manifest": m}


def window_csvs(cfg: dict) -> list[Path]:
    """The cached window CSVs of the sessions in scope (config `dataset`). The feature folder may
    hold more (it is shared by every config with the same feature hash), and those are ignored."""
    scope = {session_stem(k) for k in DipserIndex.from_config(cfg).sessions()}
    return sorted(p for p in features_dir(cfg).glob("*.csv")
                  if not p.name.endswith(".tracks.csv") and p.stem in scope)


def load_table(cfg: dict) -> pd.DataFrame:
    """One row per window over all cached sessions, with window labels attached."""
    index = DipserIndex.from_config(cfg)
    parts = []
    for csv in window_csvs(cfg):
        key = SessionKey(*csv.stem.split("__"))
        df = pd.read_csv(csv)
        windows = [Window(a, b) for a, b in zip(df.t_start, df.t_end)]
        labels = label_session(index, key, windows, cfg["labels"])
        # every added column in one concat: adding them one by one to this wide table fragments it
        # and floods the console with pandas PerformanceWarnings (docs/run_reports/10_clustering.md §5)
        extra = pd.DataFrame({"session": str(key), "group": key.group, "exp": key.exp_id,
                              "window_local": np.arange(len(df)),
                              "y": [np.nan if l.engaged is None else l.engaged for l in labels],
                              "share": [l.share_engaged for l in labels],
                              "n_labeled": [l.n_labeled for l in labels],
                              "stem": csv.stem, "flip_width": 0, "aug": False}, index=df.index)
        parts.append(pd.concat([df, extra], axis=1))
    if not parts:
        raise SystemExit(f"No cached features in {features_dir(cfg)}; run `run_pipeline extract` first.")
    return pd.concat(parts, ignore_index=True)


def with_augmented(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Append the augmented copies (config augmentation.copies) of every session in `df`. A copy has
    the same timestamps, so the same windows and window labels as its original; `aug` marks it,
    `flip_width` is the frame width when it is mirrored (0 otherwise). Training only: callers must
    keep `aug` rows out of every test fold (`heldout_splits`)."""
    aug = cfg.get("augmentation", {})
    copies = aug.get("copies", 0)
    if not copies:
        return df
    parts = [df]
    for c in range(1, copies + 1):
        tag = aug_tag(aug, c)
        for session, sdf in df.groupby("session", sort=False):
            stem = f"{sdf['stem'].iloc[0]}.{tag}"
            csv, manifest = features_dir(cfg) / f"{stem}.csv", features_dir(cfg) / f"{stem}.manifest.json"
            if not csv.exists():
                raise SystemExit(f"{session}: augmented copy {c} not extracted ({csv.name}); run "
                                 f"`run_pipeline extract --reuse` with the same config")
            a = pd.read_csv(csv)
            if len(a) != len(sdf):
                raise SystemExit(f"{csv.name}: {len(a)} windows, original has {len(sdf)}")
            p = json.loads(manifest.read_text(encoding="utf-8"))["augmentation"]
            labels = sdf[["session", "group", "exp", "window_local", "y", "share", "n_labeled"]].reset_index(drop=True)
            a = pd.concat([a, labels], axis=1).copy()
            a["session"] = a["session"] + f"#{tag}"
            a["stem"], a["flip_width"], a["aug"] = stem, p["frame_wh"][0] if p["hflip"] else 0, True
            parts.append(a)
    return pd.concat(parts, ignore_index=True)


def heldout_splits(df: pd.DataFrame):
    """Leave-one-group-out over the original sessions; augmented copies of the training groups train,
    and no augmented row is ever scored."""
    aug = df["aug"].to_numpy(bool)
    for g, tr, te in logo_splits(df["group"].to_numpy()):
        yield g, tr, te[~aug[te]]


def engagement_rows(cfg: dict, df: pd.DataFrame, vec_cols: list[str], per_labeler: bool = False) -> EngagementRows:
    """The rows the experts see, per config engagement.aggregate. per_labeler (late only): also
    attach each labeler's own label per row and whether that labeler rated the row's student."""
    mode = cfg["engagement"]["aggregate"]
    per_labeler = per_labeler or cfg["engagement"].get("labelers", "consensus") == "ensemble"
    if mode == "early" and per_labeler:
        raise SystemExit("engagement.labelers='ensemble' needs per-student rows: set engagement.aggregate='late'")
    if mode == "early":
        X, cols, window = early_rows(df, vec_cols)
        return EngagementRows(X, cols, window, df["exp"].to_numpy(), df["y"].to_numpy(float))
    if mode != "late":
        raise SystemExit(f"engagement.aggregate must be 'early' or 'late', got {mode!r}")

    index = DipserIndex.from_config(cfg)
    assoc = cfg["association"]
    tables, ys, per_session = [], [], []
    for session, sdf in df.groupby("session", sort=False):
        key = SessionKey(*session.split("#")[0].split("/"))         # "#<tag>" marks an augmented copy
        stem = sdf["stem"].iloc[0] if "stem" in sdf else session_stem(key)
        tracks_csv = features_dir(cfg) / f"{stem}.tracks.csv"
        track_npz = tracks_dir(cfg) / f"{stem}.npz"
        if not tracks_csv.exists() or not track_npz.exists():
            raise SystemExit(f"{session}: per-student rows or frame-pass cache missing; "
                             f"run `run_pipeline extract --reuse` (recomputes them from cached tracks)")
        t = pd.read_csv(tracks_csv)
        subjects = index.annotations(key)
        width = int(sdf["flip_width"].iloc[0]) if "flip_width" in sdf else 0
        if width:                                                   # mirrored copy: mirror the manual boxes
            subjects = {s: hflip_boxes(b[None], width)[0] for s, b in subjects.items()}
        tid_to_sid = associate_sids(load_track(track_npz).tracklets, subjects,
                                    assoc["min_iou"], assoc["min_match_share"], assoc.get("method", "per_frame"))
        windows = [Window(a, b) for a, b in zip(sdf.t_start, sdf.t_end)]
        labels = student_labels_session(index, key, windows, cfg["labels"])
        local = t["window"].to_numpy(int)
        sids = [tid_to_sid.get(int(tid)) for tid in t["tid"]]
        ys.append(np.array([labels[s][w] if s in labels else np.nan for s, w in zip(sids, local)], float))
        if per_labeler:
            by = labeler_labels_session(index, key, windows, cfg["labels"])
            per_session.append({name: (np.array([v[s][w] if s in v else np.nan for s, w in zip(sids, local)], float),
                                       np.array([s in v for s in sids], bool)) for name, v in by.items()})
        t["window"] = sdf.index.to_numpy()[local]                   # local window -> global row of df
        tables.append(t)
    tracks = pd.concat(tables, ignore_index=True)
    X, cols, window = late_rows(df, tracks, context=use_class_context(cfg))
    rows = EngagementRows(X, cols, window, df["exp"].to_numpy()[window], np.concatenate(ys))
    if per_labeler:                                                 # a labeler absent from a session: NaN / not rated
        names = sorted({n for s in per_session for n in s})
        sizes = [len(y) for y in ys]
        rows.y_by_labeler = {n: np.concatenate([s[n][0] if n in s else np.full(k, np.nan)
                                                for s, k in zip(per_session, sizes)]) for n in names}
        rows.rated_by = {n: np.concatenate([s[n][1] if n in s else np.zeros(k, bool)
                                            for s, k in zip(per_session, sizes)]) for n in names}
    return rows


def expert_factory(cfg: dict, feature_names: list[str], name: str | None = None):
    """make_expert(exp_id) for ExpertMixture; feature_names are the row columns (hand_weighted reads by name)."""
    name = name or cfg["expert"]["name"]
    if name == "hand_weighted":
        hw = dict(cfg["hand_weighted"])
        if cfg["engagement"]["aggregate"] == "late":     # weight each student's own feature, not the class mean
            hw["weights"] = {student_key(k): v for k, v in hw["weights"].items()}
            hw["phone_key"] = student_key(hw["phone_key"]) if hw.get("phone_key") else None
        return lambda exp_id: HandWeightedExpert(feature_names, exp_id=exp_id, **hw)
    pca = cfg["expert"].get("pca")             # optional PCA inside the expert's pipeline (classifiers.py)
    return lambda exp_id: EXPERTS.build(name, seed=cfg["seed"], **({"pca": pca} if pca else {}),
                                        **cfg["expert"].get("params", {}))


def mixture_factory(cfg: dict, rows: EngagementRows, expert_name: str | None, scope: str, mode: str):
    return lambda: ExpertMixture(cfg["classes"], expert_factory(cfg, rows.cols, expert_name), scope, mode)


def summarize(folds: list[dict]) -> dict:
    keys = [k for k in folds[0] if isinstance(folds[0][k], (int, float))]
    return {k: {"mean": float(np.nanmean([f[k] for f in folds])),
                "std": float(np.nanstd([f[k] for f in folds]))} for k in keys}


# ----------------------------------------------------------------------------- per-labeler training
# engagement.labelers = "per_labeler" (docs/misc/targets.md §7): one model per labeler, trained on
# windows centred on each rating entry, evaluated per label against the entries as made.

def label_rows(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Training/evaluation rows for every session in `df` (augmented copies included): one per
    (rating entry, linked track of the rated student visible in the entry-centred window). Feature
    tables of the centred windows are cached per session as <stem>.labelwin.csv next to the window
    CSVs (they depend on the feature settings and the entry times, not on the training target)."""
    from src.core.pipeline import Pipeline
    from src.experts import entry_windows, join_entries, label_window_features
    from src.labels import label_entries

    index, assoc, pipe = DipserIndex.from_config(cfg), cfg["association"], None
    length = float(cfg["window"]["length_s"])
    parts = []
    for session, sdf in df.groupby("session", sort=False):
        key = SessionKey(*session.split("#")[0].split("/"))
        stem = sdf["stem"].iloc[0]
        entries = label_entries(index, key, cfg)
        if entries.empty:
            continue
        st = load_track(tracks_dir(cfg) / f"{stem}.npz")
        centres, windows = entry_windows(entries, length)
        cache = features_dir(cfg) / f"{stem}.labelwin.csv"
        built = cache.with_name(f"{stem}.labelwin.centres.npy")   # every centre the cache covers, rows or not
        feats = None
        if cache.exists() and built.exists() and set(np.round(centres, 3)) <= set(np.round(np.load(built), 3)):
            feats = pd.read_csv(cache)
        if feats is None:
            pipe = pipe or Pipeline(cfg)
            feats = label_window_features(*pipe.window_features(st, windows), centres)
            # write-then-rename, the centre list last: a reader never sees a half-written cache, and
            # centres where no student is tracked (no rows) no longer make the cache look stale
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
            feats.to_csv(tmp, index=False)
            os.replace(tmp, cache)
            tmp = built.with_name(f"{stem}.labelwin.centres.{os.getpid()}.tmp.npy")
            np.save(tmp, np.asarray(centres, float))
            os.replace(tmp, built)
        if cfg["engagement"].get("class_relative"):          # rel.hp.*: against the window's other students
            feats = add_class_relative(feats, "t_centre")
        subjects = index.annotations(key)
        width = int(sdf["flip_width"].iloc[0])
        if width:                                                   # mirrored copy: mirror the manual boxes
            subjects = {s: hflip_boxes(b[None], width)[0] for s, b in subjects.items()}
        tid_to_sid = associate_sids(st.tracklets, subjects, assoc["min_iou"], assoc["min_match_share"],
                                    assoc.get("method", "per_frame"))
        rows = join_entries(entries, feats, tid_to_sid)
        if rows.empty:
            continue
        parts.append(rows.assign(session=session, group=key.group, exp=key.exp_id, aug=bool(sdf["aug"].iloc[0]),
                                 entry_id=[f"{key.group}/{key.experiment}/{s}/{l}/{t:.3f}"
                                           for s, l, t in zip(rows.sid, rows.labeler, rows.t)]))
    if not parts:
        raise SystemExit("no label rows: no rated student has a linked track in any entry window")
    return pd.concat(parts, ignore_index=True)


def per_entry(rows: pd.DataFrame, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entries seen by several cameras/tracks have several rows: average their predictions so every
    entry counts once. Returns (entered rating, mean prediction) per entry."""
    t = pd.DataFrame({"e": rows["entry_id"].to_numpy(), "y": rows["rating"].to_numpy(float), "p": pred})
    t = t[np.isfinite(t["p"])].groupby("e").agg(y=("y", "first"), p=("p", "mean"))
    return t["y"].to_numpy(), t["p"].to_numpy()


def prediction_rows(rows: pd.DataFrame, pred: np.ndarray, fold, variant: str, split: str) -> pd.DataFrame:
    """One row per (entry, linked track): what a fold's model predicted for its own labeler, so new
    metrics can be computed from outputs/predictions/<hash>.csv.gz without retraining. Average the rows
    of one entry_id (several tracks or cameras) to score per entry, as per_entry does."""
    return pd.DataFrame({"fold": fold, "variant": variant, "split": split, "entry_id": rows["entry_id"].to_numpy(),
                         "labeler": rows["labeler"].to_numpy(), "rating": rows["rating"].to_numpy(float),
                         "pred": np.round(np.asarray(pred, float), 5)})


def score_with_perspectives(folds: dict, key: str, g, rows: pd.DataFrame, pred: np.ndarray, tau_att: float,
                            levels: np.ndarray | None = None, **extra) -> None:
    """Append one fold's scores under `key` (every entry of the track pooled), and under
    `key/by_labeler/<labeler>` for each labeler's own entries (perspectivism: each labeler is scored
    separately; the aggregate rows are the pooled key and the macro mean of the per-labeler keys)."""
    from src.evaluation import rating_metrics

    folds.setdefault(key, []).append({"held_out": g, **rating_metrics(*per_entry(rows, pred), tau_att, levels), **extra})
    labelers = rows["labeler"].to_numpy()
    for lab in sorted(set(labelers.tolist())):
        m = labelers == lab
        y, p = per_entry(rows.iloc[np.flatnonzero(m)], pred[m])
        if len(y):
            folds.setdefault(f"{key}/by_labeler/{lab}", []).append({"held_out": g, **rating_metrics(y, p, tau_att, levels)})


LABEL_CENTRED = ("per_labeler", "pooled")      # engagement.labelers values trained on label-centred windows


def is_pooled(cfg: dict) -> bool:
    """engagement.labelers = "pooled": one model on every labeler's rows, scored per labeler."""
    return cfg["engagement"].get("labelers") == "pooled"


def per_labeler_factory(cfg: dict, row_cols: list[str], scope: str):
    """make_mixture() for one labeler's model: the configured expert and mixture mode."""
    return lambda: ExpertMixture(cfg["classes"], expert_factory(cfg, row_cols), scope, cfg["mixture"]["mode"])


def grid_rows(cfg: dict, df: pd.DataFrame, row_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-student rows of the regular window grid (what inference scores): (X, global window index,
    track id) for every session in `df`, columns fixed to the trained model's `row_cols`."""
    Xs, ws, tids = [], [], []
    for _, sdf in df.groupby("session", sort=False):
        t = pd.read_csv(features_dir(cfg) / f"{sdf['stem'].iloc[0]}.tracks.csv")
        if t.empty:
            continue
        t = track_inputs(t, row_cols, "window")                           # as Pipeline.predict
        t["window"] = sdf.index.to_numpy()[t["window"].to_numpy(int)]      # local -> global row of df
        X, _, w = late_rows(df, t, context=False, cols=row_cols)
        Xs.append(X)
        ws.append(w)
        tids.append(t["tid"].to_numpy(int))
    if not Xs:
        return np.zeros((0, len(row_cols))), np.zeros(0, int), np.zeros(0, int)
    return np.vstack(Xs), np.concatenate(ws), np.concatenate(tids)


def heldout_curves(cfg: dict, df: pd.DataFrame, rows: pd.DataFrame | None = None) -> dict:
    """Per-labeler curves on the window grid, every window predicted by models that never saw its
    group (leave-one-group-out; augmented copies train, never predicted). Returns {"final": (W,),
    "curves": {labeler: (W,)}, "g": (W, K) gate probabilities, "rows": the label rows} over the rows
    of `df` (NaN for augmented copies), plus the per-track grid predictions behind the curves:
    "grid_window", "grid_tid" (R,) and "grid_curves" {labeler: (R,) rating, NaN where not predicted}."""
    from src.experts import PerLabelerModel, train_keep_mask, window_curves
    from src.labels.interp import to_rating

    classes, mcfg, out = cfg["classes"], cfg["mixture"], cfg["output"]
    rows = label_rows(cfg, df) if rows is None else rows
    keep = train_keep_mask(rows, cfg["labels"].get("train_keep"), cfg["seed"])
    vec_cols = sorted(c for c in df if c.startswith(VEC_PREFIX))
    gate_cols = sorted(c for c in df if c.startswith(SCENE_PREFIX)) + (vec_cols if cfg["gate_uses_vec"] else [])
    row_cols = model_columns(cfg, list(rows.columns), vec_cols)
    Xg, exp_w = df[gate_cols].to_numpy(float), df["exp"].to_numpy()
    Xgrid, wgrid, tgrid = grid_rows(cfg, df, row_cols)
    X = rows.reindex(columns=row_cols).to_numpy(float)
    n = len(df)
    final, g, curves, grid = np.full(n, np.nan), np.zeros((n, len(classes))), {}, {}
    for grp, tr, te in heldout_splits(df):
        gate = GATES.build(cfg["gate"]["name"], classes=classes, seed=cfg["seed"],
                           **cfg["gate"].get("params", {})).fit(Xg[tr], exp_w[tr])
        g[te] = gate.predict_proba(Xg[te])
        rtr = (rows["group"].to_numpy() != grp) & keep
        model = PerLabelerModel.fit(per_labeler_factory(cfg, row_cols, mcfg["expert_scope"]), X[rtr],
                                    rows["target"].to_numpy(float)[rtr], rows["exp"].to_numpy()[rtr],
                                    rows["labeler"].to_numpy()[rtr], pooled=is_pooled(cfg))
        pos = np.full(n, -1)
        pos[te] = np.arange(len(te))
        sel = np.isin(wgrid, te)
        preds = model.predict(Xgrid[sel], g[wgrid[sel]]) if sel.any() else {k: np.zeros(0) for k in model.labelers}
        f, c = window_curves(model, Xgrid[sel], g[wgrid[sel]], pos[wgrid[sel]], len(te),
                             out["prediction"], float(out["majority_resolution"]), preds)
        final[te] = f
        for name, v in c.items():
            curves.setdefault(name, np.full(n, np.nan))[te] = v
        for name, v in preds.items():
            grid.setdefault(name, np.full(len(wgrid), np.nan))[sel] = to_rating(v)
    return {"final": final, "curves": curves, "g": g, "rows": rows,
            "grid_window": wgrid, "grid_tid": tgrid, "grid_curves": grid}


def main_per_labeler(cfg: dict, partial: bool = False) -> None:
    from src.evaluation import rating_metrics
    from src.experts import PerLabelerModel, train_keep_mask
    from src.labels.interp import majority_rating, rating_levels, to_rating

    (h, prov), classes, mcfg = run_identity(cfg, partial), cfg["classes"], cfg["mixture"]
    tau_att, res = float(cfg["labels"]["tau_att"]), float(cfg["output"]["majority_resolution"])
    levels = rating_levels(cfg["labels"].get("collapse"))           # 1-5, or e.g. 1, 3, 5 (LOW / MID / HIGH)
    df = with_augmented(cfg, load_table(cfg))
    scene_cols = sorted(c for c in df if c.startswith(SCENE_PREFIX))
    vec_cols = sorted(c for c in df if c.startswith(VEC_PREFIX))
    gate_cols = scene_cols + (vec_cols if cfg["gate_uses_vec"] else [])
    rows = label_rows(cfg, df)
    row_cols = model_columns(cfg, list(rows.columns), vec_cols)       # engagement.columns / class_relative
    X = rows.reindex(columns=row_cols).to_numpy(float)
    Xg_rows = rows.reindex(columns=gate_cols).to_numpy(float)
    target, labeler = rows["target"].to_numpy(float), rows["labeler"].to_numpy()
    exp_r, group_r, aug_r = rows["exp"].to_numpy(), rows["group"].to_numpy(), rows["aug"].to_numpy(bool)
    is_self = labeler == "self_labeling"
    keep = train_keep_mask(rows, cfg["labels"].get("train_keep"), cfg["seed"])   # rebalancing: training rows only
    Xg, exp_w, group_w = df[gate_cols].to_numpy(float), df["exp"].to_numpy(), df["group"].to_numpy()
    aug_w = df["aug"].to_numpy(bool)

    variants = {"configured": mcfg["expert_scope"], "shared_expert": "shared"}
    folds: dict[str, list] = {}
    saved: list[pd.DataFrame] = []                       # per-entry-row predictions, for offline metrics
    gate_folds = []
    for g in sorted(set(group_r.tolist())):
        trw = group_w != g
        tr, te = group_r != g, (group_r == g) & ~aug_r
        gate = GATES.build(cfg["gate"]["name"], classes=classes, seed=cfg["seed"],
                           **cfg["gate"].get("params", {})).fit(Xg[trw], exp_w[trw])
        tew = (group_w == g) & ~aug_w
        gm = context_metrics(exp_w[tew], np.array(classes)[gate.predict_proba(Xg[tew]).argmax(1)], classes)
        gate_folds.append({"held_out": g, "accuracy": gm["accuracy"], "macro_f1": gm["macro_f1"]})
        contexts = {"classified": gate.predict_proba(Xg_rows[te]),
                    "oracle": context_probs("oracle", classes, exp_r[te])}
        tracks = (("experts", ~is_self[te]), ("self", is_self[te]))
        for track, sel in tracks:
            sub = rows[te].iloc[np.flatnonzero(sel)]
            if sub.empty:
                continue
            in_track = is_self if track == "self" else ~is_self
            train_mean = float(to_rating(target[tr & in_track].mean()))
            fit_sub = rows[tr & ~aug_r & in_track]                 # the same constants on the training entries
            for name, value in (("constant_3", 3.0), ("train_mean", train_mean)):
                score_with_perspectives(folds, f"{track}/{name}", g, sub, np.full(len(sub), value), tau_att, levels)
                if not fit_sub.empty:
                    score_with_perspectives(folds, f"{track}/{name}/train", g, fit_sub,
                                            np.full(len(fit_sub), value), tau_att, levels)
        for vname, scope in variants.items():
            trk = tr & keep
            model = PerLabelerModel.fit(per_labeler_factory(cfg, row_cols, scope),
                                        X[trk], target[trk], exp_r[trk], labeler[trk], pooled=is_pooled(cfg))
            # the same model on its own training entries (originals only, classified context): train
            # against held-out tells underfitting (both near chance) from overfitting
            fit_rows = trk & ~aug_r
            p_fit = model.predict(X[fit_rows], gate.predict_proba(Xg_rows[fit_rows]))
            own_fit = np.array([to_rating(p_fit[l][i]) if l in p_fit else np.nan
                                for i, l in enumerate(labeler[fit_rows])])
            saved.append(prediction_rows(rows[fit_rows], own_fit, g, vname, "train"))
            for track, sel in (("experts", ~is_self[fit_rows]), ("self", is_self[fit_rows])):
                sub = rows[fit_rows].iloc[np.flatnonzero(sel)]
                if not sub.empty:
                    score_with_perspectives(folds, f"{track}/{vname}/train/own_labeler", g, sub, own_fit[sel], tau_att,
                                            levels)
            for ctx, G in contexts.items():
                ratings = {n: to_rating(p) for n, p in model.predict(X[te], G).items()}
                own = np.array([ratings[l][i] if l in ratings else np.nan for i, l in enumerate(labeler[te])])
                if ctx == "classified":
                    saved.append(prediction_rows(rows[te], own, g, vname, "test"))
                stack = np.column_stack(list(ratings.values()))
                kinds = {"own_labeler": own, "median": np.median(stack, axis=1),
                         "majority": majority_rating(stack, res)}
                for track, sel in tracks:
                    sub = rows[te].iloc[np.flatnonzero(sel)]
                    if sub.empty:
                        continue
                    sub_exp = sub["exp"].to_numpy()
                    for kind, pred in kinds.items():
                        y, p = per_entry(sub, pred[sel])
                        by_exp = {}                                 # per activity: where a mixture helps or hurts
                        for c in classes:
                            m = sub_exp == c
                            if m.any():
                                by_exp[c] = rating_metrics(*per_entry(sub.iloc[np.flatnonzero(m)], pred[sel][m]),
                                                           tau_att, levels)
                        if kind == "own_labeler":
                            score_with_perspectives(folds, f"{track}/{vname}/{ctx}/{kind}", g, sub, pred[sel],
                                                    tau_att, levels, per_experiment=by_exp)
                        else:
                            folds.setdefault(f"{track}/{vname}/{ctx}/{kind}", []).append(
                                {"held_out": g, **rating_metrics(y, p, tau_att, levels), "per_experiment": by_exp})
        print(f"  fold {g}: {int(te.sum())} held-out rows, {int((tr & keep).sum())} training rows", flush=True)

    entries = rows[~aug_r].drop_duplicates("entry_id")
    results = {
        **prov, "config": cfg, "mode": "per_labeler", "labelers": cfg["engagement"]["labelers"],
        "data": {"n_entry_rows": int((~aug_r).sum()), "n_entries": int(len(entries)),
                 "entries_by_labeler": entries["labeler"].value_counts().to_dict(),
                 "augmented_rows_for_training": int(aug_r.sum()),
                 "window_length_s": float(cfg["window"]["length_s"]),
                 "train_target": cfg["labels"]["train_target"], "interp": cfg["labels"]["interp"],
                 "levels": levels.tolist(),
                 # entries per label value, before and after labels.train_keep (originals only)
                 "entries_by_rating": entries["rating"].value_counts().sort_index().to_dict(),
                 "kept_entries_by_rating": rows[~aug_r & keep].drop_duplicates("entry_id")["rating"]
                                           .value_counts().sort_index().to_dict()},
        "gate": {"summary": summarize(gate_folds), "folds": gate_folds},
        "evaluation": {k: {"summary": summarize(v), "folds": v} for k, v in folds.items()},
    }
    out = Path(cfg["output_dir"])
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / f"{h}.json").write_text(jsonio.dumps(results, indent=2), encoding="utf-8")
    (out / "predictions").mkdir(parents=True, exist_ok=True)
    pd.concat(saved, ignore_index=True).to_csv(out / "predictions" / f"{h}.csv.gz", index=False)

    gate = GATES.build(cfg["gate"]["name"], classes=classes, seed=cfg["seed"],
                       **cfg["gate"].get("params", {})).fit(Xg, exp_w)
    model = PerLabelerModel.fit(per_labeler_factory(cfg, row_cols, mcfg["expert_scope"]), X[keep], target[keep],
                                exp_r[keep], labeler[keep], pooled=is_pooled(cfg))
    (out / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"config_hash": prov["config_hash"], "run_id": h, "kind": "per_labeler", "gate": gate,
                 "gate_cols": gate_cols, "classes": list(classes),
                 "model": model, "row_cols": row_cols, "tau_att": tau_att},
                out / "models" / f"{h}.joblib")

    print(f"config {h[:12]}  {cfg['engagement']['labelers']}  entries={len(entries)}  rows={int((~aug_r).sum())}"
          f"  window={cfg['window']['length_s']}s  target={cfg['labels']['train_target']}")
    print("gate (classified) accuracy:", results["gate"]["summary"]["accuracy"])
    print_train_test(results["evaluation"])


def print_train_test(ev: dict) -> None:
    """Held-out and training scores side by side (mean over held-out groups), for the model's own
    labeler (classified context) and the two constants. sd = prediction SD; r = Pearson."""
    cols = ("mae", "rmse", "pred_sd", "sd_ratio", "pearson", "calib_ratio", "share_pred_3", "auc", "spearman")
    def fmt(key):
        if key not in ev:
            return " ".join(f"{'-':>6s}" for _ in cols)
        m = ev[key]["summary"]
        return " ".join(f"{m[c]['mean']:6.3f}" if c in m and np.isfinite(m[c]["mean"]) else f"{'-':>6s}"
                        for c in cols)
    head = " ".join(f"{c[:6]:>6s}" for c in cols)
    for track in ("experts", "self"):
        print(f"\n{track} entries{'':30s}{head}")
        for label, held, train in (
                ("model (configured)", f"{track}/configured/classified/own_labeler", f"{track}/configured/train/own_labeler"),
                ("model (shared expert)", f"{track}/shared_expert/classified/own_labeler",
                 f"{track}/shared_expert/train/own_labeler"),
                ("constant 3", f"{track}/constant_3", f"{track}/constant_3/train"),
                ("training mean", f"{track}/train_mean", f"{track}/train_mean/train")):
            print(f"  {label:24s} held-out  {fmt(held)}")
            print(f"  {'':24s} train     {fmt(train)}")
        held, train = f"{track}/configured/classified/own_labeler", f"{track}/configured/train/own_labeler"
        labs = sorted({k.rsplit("/", 1)[1] for k in ev if k.startswith(held + "/by_labeler/")})
        if len(labs) > 1:
            print(f"\n  by labeler (model, configured){'':12s}{head}")
            for lab in labs:
                print(f"  {lab:24s} held-out  {fmt(f'{held}/by_labeler/{lab}')}")
                print(f"  {'':24s} train     {fmt(f'{train}/by_labeler/{lab}')}")
            for split, key in (("held-out", held), ("train", train)):
                macro = {c: np.nanmean([ev[f"{key}/by_labeler/{l}"]["summary"][c]["mean"] for l in labs
                                        if f"{key}/by_labeler/{l}" in ev]) for c in cols}
                print(f"  {'macro (mean of labelers)':24s} {split:9s} "
                      + " ".join(f"{macro[c]:6.3f}" if np.isfinite(macro[c]) else f"{'-':>6s}" for c in cols))
            print(f"  {'pooled (all entries)':24s} held-out  {fmt(held)}")
    print("\nall pooled keys (held-out unless /train):")
    for k, v in ev.items():
        if "/by_labeler/" in k:
            continue
        m = v["summary"]
        print(f"  {k:44s} MAE {m['mae']['mean']:.3f}  RMSE {m['rmse']['mean']:.3f}  sd {m['pred_sd']['mean']:.3f}  "
              f"acc {m['accuracy']['mean']:.3f}  macroF1 {m['macro_f1']['mean']:.3f}  AUC {m['auc']['mean']:.3f}  "
              f"rho {m['spearman']['mean']:.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/deliverable3.json")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--partial", action="store_true",
                    help="train on the extracted part of the scope, under a separate run id")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_sets(args.set))
    if cfg["engagement"].get("labelers") in LABEL_CENTRED:
        return main_per_labeler(cfg, args.partial)
    (h, prov), classes, mcfg = run_identity(cfg, args.partial), cfg["classes"], cfg["mixture"]
    tau = decision_threshold(cfg["engagement"]["aggregate"], mcfg["tau"], cfg["labels"]["tau_share"])

    df = with_augmented(cfg, load_table(cfg))        # + augmented copies (training only), if configured
    orig = ~df["aug"].to_numpy(bool)
    vec_cols = sorted(c for c in df if c.startswith(VEC_PREFIX))
    scene_cols = sorted(c for c in df if c.startswith(SCENE_PREFIX))
    gate_cols = scene_cols + (vec_cols if cfg["gate_uses_vec"] else [])
    Xg = df[gate_cols].to_numpy(float)
    exp, groups = df["exp"].to_numpy(), df["group"].to_numpy()
    labeled = df["y"].notna().to_numpy()
    y = df["y"].fillna(0).to_numpy(int)
    rows = engagement_rows(cfg, df, vec_cols)

    # Mixture variants: (name, expert name, scope, mode). The configured one is the headline.
    variants = [("configured", None, mcfg["expert_scope"], mcfg["mode"]),
                ("hard_top1", None, mcfg["expert_scope"], "hard"),
                ("shared_expert", None, "shared", mcfg["mode"]),
                ("hand_weighted", "hand_weighted", "per_experiment", mcfg["mode"])]

    gate_folds, eng_folds = [], {}
    for g, tr, te in heldout_splits(df):
        gate = GATES.build(cfg["gate"]["name"], classes=classes, seed=cfg["seed"],
                           **cfg["gate"].get("params", {})).fit(Xg[tr], exp[tr])
        G = {"classified": gate.predict_proba(Xg[te]), "oracle": context_probs("oracle", classes, exp[te])}
        gm = context_metrics(exp[te], np.array(classes)[G["classified"].argmax(1)], classes)
        gate_folds.append({"held_out": g, "accuracy": gm["accuracy"], "macro_f1": gm["macro_f1"], "detail": gm})

        trl, tel = tr[labeled[tr]], labeled[te]
        if tel.sum() == 0 or len(trl) == 0:
            continue
        majority = float(y[trl].mean())
        eng_folds.setdefault("majority", []).append(
            {"held_out": g, **binary_metrics(y[te][tel], np.full(tel.sum(), majority), 0.5)})
        for name, expert_name, scope, mode in variants:
            mix, fill = fit_engagement(cfg["engagement"], mixture_factory(cfg, rows, expert_name, scope, mode),
                                       rows, tr)
            for ctx, Gc in G.items():
                p = predict_windows(mix, rows, te, Gc, fill)
                m = binary_metrics(y[te][tel], p[tel], tau)
                m["per_experiment"] = {c: binary_metrics(y[te][tel & (exp[te] == c)], p[tel & (exp[te] == c)],
                                                         tau) for c in classes}
                eng_folds.setdefault(f"{name}/{ctx}", []).append({"held_out": g, **m})

    row_orig = orig[rows.window]
    row_labeled = np.isfinite(rows.y) & row_orig
    lab = labeled & orig                                  # data summary: original footage only
    results = {
        **prov,
        "config": cfg,
        "data": {"n_sessions": int(df.loc[orig, "session"].nunique()), "n_windows": int(orig.sum()),
                 "label_coverage": float(labeled[orig].mean()),
                 "pos_rate": float(y[lab].mean()) if lab.any() else None,
                 "pos_rate_by_exp": {c: float(y[lab & (exp == c)].mean()) if (lab & (exp == c)).any()
                                     else None for c in classes},
                 "aggregate": cfg["engagement"]["aggregate"], "n_rows": int(row_orig.sum()),
                 "row_label_coverage": float(row_labeled.sum() / max(row_orig.sum(), 1)),
                 "row_pos_rate": float(rows.y[row_labeled].mean()) if row_labeled.any() else None,
                 "augmentation_copies": int(cfg.get("augmentation", {}).get("copies", 0)),
                 "augmented_windows_for_training": int((~orig).sum()),
                 "augmented_row_label_coverage": (float(np.isfinite(rows.y[~row_orig]).mean())
                                                  if (~row_orig).any() else None)},
        "gate": {"summary": summarize(gate_folds), "folds": gate_folds},
        "engagement": {k: {"summary": summarize(v), "folds": v} for k, v in eng_folds.items()},
    }
    out = Path(cfg["output_dir"])
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results" / f"{h}.json").write_text(jsonio.dumps(results, indent=2), encoding="utf-8")

    # Final models on all groups, for inference.
    gate = GATES.build(cfg["gate"]["name"], classes=classes, seed=cfg["seed"],
                       **cfg["gate"].get("params", {})).fit(Xg, exp)
    mix, fill = fit_engagement(cfg["engagement"], mixture_factory(cfg, rows, None, mcfg["expert_scope"], mcfg["mode"]), rows,
                         np.arange(len(df)))
    (out / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump({"config_hash": prov["config_hash"], "run_id": h, "gate": gate, "mixture": mix, "gate_cols": gate_cols,
                 "classes": list(classes),
                 "aggregate": cfg["engagement"]["aggregate"], "row_cols": rows.cols, "fill": fill, "tau": tau},
                out / "models" / f"{h}.joblib")

    d = results["data"]
    print(f"config {h[:12]}  aggregate={d['aggregate']}  windows={d['n_windows']}  rows={d['n_rows']}  "
          f"window label coverage={d['label_coverage']:.2f}  row label coverage={d['row_label_coverage']:.2f}"
          + (f"  | +{d['augmented_windows_for_training']} augmented windows for training "
             f"({d['augmentation_copies']} copies)" if d["augmentation_copies"] else ""))
    print("gate (classified) accuracy:", results["gate"]["summary"]["accuracy"])
    for k, v in results["engagement"].items():
        s = v["summary"]
        print(f"  {k:32s} F1 {s['f1']['mean']:.3f}+/-{s['f1']['std']:.3f}  AUC {s['auc']['mean']:.3f}  "
              f"bAcc {s['balanced_acc']['mean']:.3f}")


if __name__ == "__main__":
    main()
