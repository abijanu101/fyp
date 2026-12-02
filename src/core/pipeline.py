"""Pipeline wiring (design §3). Every stage is built by registry name from the config.

Two passes, so the expensive one runs once per tracking setup:
    track()     frame pass: ingestion, detection, tracking, pixel-level BFMU signals, scene
                features -> SessionTrack (persisted by core.store; keyed by tracking_hash)
    features()  feature pass: tracklet filtering, window BFMU, aggregation (Vec), scene windows
                -> SessionFeatures (keyed by feature_hash; seconds per session from a cached track)
    predict()   stages 7-9: gate, mixture, graph records, from SessionFeatures + trained models

Training (scripts/train_models.py) and inference (scripts/run_pipeline.py) share track() and
features(), so a model is trained on features produced by exactly the code that serves it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..aggregation import WindowAggregator, frames_in, make_windows
from ..bfmu import FEATURE_EXTRACTORS
from ..cfmu import CLUSTER_EXTRACTORS
from ..detection import DETECTORS
from ..evaluation import StageTimer
from ..experts.levels import EngagementRows, early_rows, late_rows, predict_windows
from ..ingestion import FRAME_SOURCES, AugmentedZipFrameSource, timing_audit
from ..output import build_graph
from ..spu import SCENE_EXTRACTORS
from ..tracking import TRACKERS, TrackletBuilder, filter_visible
from .config import config_hash
from .types import SCENE_PREFIX, TRACK_PREFIX, VEC_PREFIX, SessionFeatures, SessionKey, SessionTrack



def _build(registry, entry: dict):
    """Build from a {"name": ..., **kwargs} config entry."""
    kwargs = dict(entry)
    return registry.build(kwargs.pop("name"), **kwargs)


def _frame_level_bfmu(cfg: dict) -> list[dict]:
    return [e for e in cfg["bfmu"] if FEATURE_EXTRACTORS.get(e["name"]).uses_frames]


def tracking_hash(cfg: dict) -> str:
    """Everything the frame pass depends on. Dataset scope is excluded: it selects sessions,
    it does not change any one session's result."""
    return config_hash({k: cfg[k] for k in ("ingestion", "detector", "tracker", "scene")}
                       | {"bfmu_frame": _frame_level_bfmu(cfg)})


def feature_hash(cfg: dict) -> str:
    """Everything SessionFeatures depends on: the frame pass plus the feature-pass settings."""
    return config_hash({"tracking": tracking_hash(cfg)}
                       | {k: cfg[k] for k in ("tracklets", "bfmu", "cfmu", "window", "aggregation")})


class Pipeline:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.hash = config_hash(cfg)
        self._detector = None
        self.extractors = [_build(FEATURE_EXTRACTORS, e) for e in cfg["bfmu"]]
        self.scene = _build(SCENE_EXTRACTORS, cfg["scene"])
        self.aggregator = WindowAggregator(self.extractors, _build(CLUSTER_EXTRACTORS, cfg["cfmu"]),
                                           **cfg["aggregation"])

    @property
    def detector(self):
        """Built on first use so the pipeline can be constructed (and tested) without a GPU."""
        if self._detector is None:
            self._detector = _build(DETECTORS, self.cfg["detector"])
        return self._detector

    def new_tracker(self):
        return TRACKERS.build(self.cfg["tracker"]["name"], **self.cfg["tracker"].get("options", {}))

    # ------------------------------------------------------------------ frame pass
    def track(self, path: str | Path, key: SessionKey | None = None, augment: dict | None = None) -> SessionTrack:
        """augment: one augmented copy's parameters (`sample_augmentation`), applied to frames as they are
        read; None (always at inference) reads the footage as it is."""
        timer = StageTimer()
        with timer.stage("ingestion_index"):
            if augment is None:
                source = _build(FRAME_SOURCES, {**self.cfg["ingestion"], "path": path})
            else:
                opts = dict(self.cfg["ingestion"])
                if opts.pop("name") != "zip":
                    raise ValueError("augmented copies are read from camera ZIPs (ingestion.name 'zip')")
                source = AugmentedZipFrameSource(path, augment, **opts)
        tracker = self.new_tracker()
        frame_extractors = [e for e in self.extractors if e.uses_frames]
        for e in frame_extractors:
            e.reset()
        self.scene.reset()
        builder = TrackletBuilder()
        frame_t, scene_rows, frame_wh = [], [], (1, 1)

        frames = iter(source)
        while True:
            with timer.stage("ingestion_decode"):
                frame = next(frames, None)
            if frame is None:
                break
            frame_wh = (frame.image.shape[1], frame.image.shape[0])
            with timer.stage("detection"):
                dets = self.detector.detect(frame)
            with timer.stage("tracking"):
                tracks = tracker.update(frame, dets)
            signals: dict[int, dict[str, float]] = {}
            for e in frame_extractors:                      # timed per extractor: they differ a lot in cost
                with timer.stage(f"bfmu_frame.{type(e).__name__}"):
                    for tid, vals in e.frame_signals(frame, tracks).items():
                        signals.setdefault(tid, {}).update(vals)
            builder.add(frame.t, tracks, signals)
            with timer.stage("scene"):
                frame_t.append(frame.t)
                scene_rows.append(self.scene.frame_features(frame))

        return SessionTrack(key, np.asarray(frame_t, float), frame_wh, builder.build(), scene_rows,
                            timing_audit(np.asarray(frame_t, float)), timer.report())

    # ------------------------------------------------------------------ feature pass
    def window_features(self, st: SessionTrack, windows: list, tracklets: list | None = None):
        """(Vec per window, per-track rows {"window": i, "tid", trk keys...}, scene features per window)
        for any list of windows: the regular grid (features) or windows centred on label entries
        (training, docs/misc/targets.md §7.1 item 6). tracklets: already filtered, else filtered here."""
        fps = st.timing.get("fps") or 1.0
        if tracklets is None:
            tracklets = filter_visible(st.tracklets, st.frame_t, fps, **self.cfg["tracklets"])
        vec, track_rows = [], []
        for i, w in enumerate(windows):
            v, rows = self.aggregator.aggregate_with_tracks(w, tracklets, fps, st.frame_wh)
            vec.append(v)
            track_rows += [{"window": i, **r} for r in rows]
        ft = np.asarray(st.frame_t, float)
        if len(ft) < 2 or np.all(np.diff(ft) >= 0):              # ascending: binary search per window
            bounds = np.searchsorted(ft, [[w.t_start, w.t_end] for w in windows], side="left") if windows else []
            scene = [self.scene.window_features(st.scene_rows[int(a):int(b)]) for a, b in bounds]
        else:
            scene = [self.scene.window_features([st.scene_rows[i] for i in frames_in(ft, w)]) for w in windows]
        return vec, track_rows, scene

    def features(self, st: SessionTrack) -> SessionFeatures:
        timer = StageTimer()
        fps = st.timing.get("fps") or 1.0
        with timer.stage("tracklets"):
            tracklets = filter_visible(st.tracklets, st.frame_t, fps, **self.cfg["tracklets"])
        windows = make_windows(st.timing.get("t_first", 0.0), st.timing.get("t_last", 0.0), **self.cfg["window"])
        with timer.stage("aggregation"):
            vec, track_rows, scene = self.window_features(st, windows, tracklets)
        manifest = {"session": str(st.key) if st.key else None, "timing": st.timing,
                    "n_raw_tracks": len(st.tracklets), "n_tracklets": len(tracklets),
                    "frame_wh": list(st.frame_wh), "stage_seconds": {**st.stage_seconds, **timer.report()},
                    "config_hash": self.hash, "tracking_hash": tracking_hash(self.cfg),
                    "feature_hash": feature_hash(self.cfg)}
        return SessionFeatures(st.key, windows, vec, scene, manifest, track_rows)

    def extract(self, path: str | Path, key: SessionKey | None = None) -> SessionFeatures:
        return self.features(self.track(path, key))

    # ------------------------------------------------------------------ stages 7-9
    def predict(self, feats: SessionFeatures, models: dict) -> list[dict]:
        """models: bundle saved by scripts/train_models.py (gate, mixture, aggregation mode, columns)."""
        from ..experts.columns import track_inputs
        from ..labels.interp import rating_levels

        df = to_frame(feats)
        if df.empty:                                   # shorter than one window: nothing to rate
            return []
        classes = self.cfg["classes"]
        if models.get("classes") is not None and list(models["classes"]) != list(classes):
            raise ValueError(f"model context classes {models['classes']} differ from config classes {classes}")
        missing = [c for c in models["gate_cols"] if c not in df.columns]
        if missing:
            raise ValueError(f"window table lacks {len(missing)} gate input columns the model was trained on, "
                             f"e.g. {missing[:5]}: features extracted with a different config?")
        tracks = track_inputs(to_track_frame(feats), models["row_cols"], "window")   # as held-out evaluation
        absent = [c for c in models["row_cols"] if c.startswith(TRACK_PREFIX) and len(tracks) and c not in tracks.columns]
        if absent:
            import warnings
            warnings.warn(f"{len(absent)} per-student input columns are absent here and will be imputed, "
                          f"e.g. {absent[:5]}")
        X_gate = df.reindex(columns=models["gate_cols"]).to_numpy(float)
        g = models["gate"].predict_proba(X_gate)
        if models.get("kind") == "per_labeler":                  # one model per labeler (targets.md §7)
            from ..experts.per_labeler import window_curves
            from ..output import build_rating_graph
            out = self.cfg["output"]
            X, _, window = late_rows(df, tracks, context=False, cols=models["row_cols"])
            final, curves = window_curves(models["model"], X, g[window], window, len(df),
                                          out["prediction"], float(out["majority_resolution"]))
            return build_rating_graph(feats.windows, g, classes, final, curves,
                                      df[VEC_PREFIX + "n_tracks"].to_numpy(), models["tau_att"], out["prediction"],
                                      levels=rating_levels(self.cfg["labels"].get("collapse")))
        if models["aggregate"] == "late":
            X, _, window = late_rows(df, tracks, context=False, cols=models["row_cols"])
        else:
            X, _, window = early_rows(df, models["row_cols"])
        rows = EngagementRows(X, models["row_cols"], window, np.zeros(len(window)), np.zeros(len(window)))
        p = predict_windows(models["mixture"], rows, np.arange(len(df)), g, models["fill"])
        return build_graph(feats.windows, g, classes, p, df[VEC_PREFIX + "n_tracks"].to_numpy(),
                           tau=models["tau"])


def to_track_frame(feats: SessionFeatures) -> pd.DataFrame:
    """One row per (window, visible track): window, tid and trk.* per-track features."""
    rows = [{"window": r["window"], "tid": r["tid"],
             **{TRACK_PREFIX + k: v for k, v in r.items() if k not in ("window", "tid")}}
            for r in feats.track_rows]
    return pd.DataFrame(rows, columns=None if rows else ["window", "tid"])


def to_frame(feats: SessionFeatures) -> pd.DataFrame:
    """One row per window: t_start, t_end, vec.* and scene.* columns."""
    rows = [{"t_start": w.t_start, "t_end": w.t_end,
             **{VEC_PREFIX + k: v for k, v in vec.items()},
             **{SCENE_PREFIX + k: v for k, v in sc.items()}}
            for w, vec, sc in zip(feats.windows, feats.vec, feats.scene)]
    return pd.DataFrame(rows)
