"""Per-second inputs for a sequence model (experiment 13): each tracked student's per-frame channels
from the frame pass, averaged per second, normalised per student over the session, and cut into the
seconds before each rating entry.

Per recording (original recordings only), cached in outputs/cache/sequence/<tracks hash>-<settings
hash>/<stem>.npz:
  tid, sec (whole seconds on the recording's clock), X (n, C) per-second channel means, normalised,
  vis (n,) the share of the second's expected frames in which the student was tracked.

Rules, each chosen against a fault found in published code on this dataset (docs/misc/benchmarks.md
§3.3):
  - A second's values come from the same frames for every channel: frames are binned whole, each
    channel is the mean over the frames of the bin where that channel is defined.
  - Causal: an entry at time t gets the `steps` whole seconds that end at or before t; no frame after
    t is ever used.
  - Coverage is reported, never silently zero-filled: a second without the student has vis 0 and
    X 0 (the student's session mean after normalising), and the share of such seconds is printed.
Normalised per student, causally: each second's channels minus the student's own mean over their
seconds so far (track joined across tracker-id pieces), over their SD so far, floored at SD_FLOOR of
the recording's median SD over students as of that second (as experiment 10's TrackStandardiser, but
from the past only), clipped to +-Z_CLIP. Uses no labels, and no frame after the second.

Channels: kg.speed (Kalman centre speed over the box diagonal), rf.total and the nine residual-flow
cells, head pose (hp.yaw, hp.head_height, hp.face_conf, hp.ear_asym) and the SCB behaviours
(scb.read, scb.write, scb.m0.obj, scb.hand_raising), where the recording has them.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SD_FLOOR = 0.25
Z_CLIP = 5.0
CHANNELS = ["kg.speed", "rf.total", "rf.mag_00", "rf.mag_01", "rf.mag_02", "rf.mag_10", "rf.mag_11", "rf.mag_12",
            "rf.mag_20", "rf.mag_21", "rf.mag_22", "hp.yaw", "hp.head_height", "hp.face_conf", "hp.ear_asym",
            "scb.read", "scb.write", "scb.m0.obj", "scb.hand_raising"]


def frame_channels(t: np.ndarray, xyxy: np.ndarray, velocity: np.ndarray, signals: dict) -> np.ndarray:
    """(T, len(CHANNELS)) per-frame values of one track; NaN where a channel is undefined."""
    T = len(t)
    out = np.full((T, len(CHANNELS)), np.nan)
    diag = np.hypot(xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]) if T else np.zeros(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sp = np.hypot(velocity[:, 0], velocity[:, 1]) / np.where(diag > 1, diag, np.nan) if T else np.zeros(0)
    cells = [k for k in CHANNELS if k.startswith("rf.mag_") and k in signals]
    for j, name in enumerate(CHANNELS):
        if name == "kg.speed":
            out[:, j] = sp
        elif name == "rf.total":
            if cells:
                st = np.stack([np.asarray(signals[k], float) for k in cells])
                n = np.isfinite(st).sum(0)
                out[:, j] = np.where(n > 0, np.nansum(st, 0) / np.maximum(n, 1), np.nan)
        elif name in signals:
            out[:, j] = np.asarray(signals[name], float)
    return out


def per_second(t: np.ndarray, V: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(sec, M, vis): whole seconds floor(t) with at least one frame, the mean of each channel over
    that second's frames (NaN where the channel is undefined in all of them), and the share of the
    second's expected frames (fps) present, capped at 1."""
    if len(t) == 0:
        return np.zeros(0, int), np.zeros((0, V.shape[1])), np.zeros(0)
    sec = np.floor(t).astype(np.int64)
    u, inv, cnt = np.unique(sec, return_inverse=True, return_counts=True)
    ok = np.isfinite(V)
    S = np.zeros((len(u), V.shape[1]))
    N = np.zeros((len(u), V.shape[1]))
    np.add.at(S, inv, np.where(ok, V, 0.0))
    np.add.at(N, inv, ok.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        M = np.where(N > 0, S / np.maximum(N, 1), np.nan)
    return u, M, np.minimum(cnt / max(fps, 1e-9), 1.0)


def normalise(per_track: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict[int, np.ndarray]:
    """Causal per-student normalisation. per_track: {tid: (sec, M)} with sec sorted. Each second's
    channels minus the student's mean over their seconds up to and including it, over their SD over
    the same seconds; the SD is floored at SD_FLOOR of the median, over the recording's students, of
    each student's SD as of that second (their latest second at or before it). Clipped to +-Z_CLIP;
    NaN (undefined), and seconds with no spread yet anywhere, become 0. Nothing after a second
    changes its value."""
    if not per_track:
        return {}
    exp_mu, exp_sd = {}, {}
    for tid, (sec, M) in per_track.items():
        ok = np.isfinite(M)
        V = np.where(ok, M, 0.0)
        n = np.cumsum(ok, 0)
        s1, s2 = np.cumsum(V, 0), np.cumsum(V * V, 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = np.where(n > 0, s1 / np.maximum(n, 1), np.nan)
            var = np.where(n > 0, s2 / np.maximum(n, 1) - mu * mu, np.nan)
        exp_mu[tid], exp_sd[tid] = mu, np.sqrt(np.maximum(var, 0.0))
    grid = np.unique(np.concatenate([np.asarray(sec) for sec, _ in per_track.values()]))
    C = next(iter(per_track.values()))[1].shape[1]
    G = np.full((len(per_track), len(grid), C), np.nan)
    for i, (tid, (sec, _)) in enumerate(per_track.items()):
        if len(sec) == 0:
            continue
        j = np.searchsorted(sec, grid, side="right") - 1
        have = j >= 0
        G[i, have] = exp_sd[tid][j[have]]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(np.where(G > 0, G, np.nan), 0)              # (len(grid), C)
    out = {}
    for tid, (sec, M) in per_track.items():
        if len(sec) == 0:
            out[tid] = np.zeros((0, C))
            continue
        floor = SD_FLOOR * med[np.searchsorted(grid, sec)]
        den = np.fmax(exp_sd[tid], floor)                             # fmax: NaN floor -> own SD
        with np.errstate(invalid="ignore", divide="ignore"):
            Z = np.where(den > 0, (M - exp_mu[tid]) / den, np.nan)
        out[tid] = np.clip(np.where(np.isfinite(Z), Z, 0.0), -Z_CLIP, Z_CLIP)
    return out


def recording_table(tracklets: list, fps: float) -> dict:
    """{tid, sec, X, vis} for one recording from its kept tracklets (pieces of a tracker id joined)."""
    pieces: dict[int, list] = {}
    for tr in tracklets:
        pieces.setdefault(int(tr.tid), []).append(tr)
    per, secs, viss = {}, {}, {}
    for tid, ps in pieces.items():
        ps = sorted(ps, key=lambda tr: tr.t[0] if len(tr.t) else 0)
        t = np.concatenate([np.asarray(tr.t, float) for tr in ps])
        V = np.concatenate([frame_channels(np.asarray(tr.t, float), np.asarray(tr.xyxy, float),
                                           np.asarray(tr.velocity, float), tr.signals) for tr in ps])
        o = np.argsort(t, kind="stable")
        secs[tid], per[tid], viss[tid] = per_second(t[o], V[o], fps)
    Z = normalise({k: (secs[k], per[k]) for k in per})
    tids = sorted(per)
    if not tids:
        return {"tid": np.zeros(0, int), "sec": np.zeros(0, int), "X": np.zeros((0, len(CHANNELS))), "vis": np.zeros(0)}
    return {"tid": np.concatenate([np.full(len(secs[k]), k) for k in tids]),
            "sec": np.concatenate([secs[k] for k in tids]),
            "X": np.concatenate([Z[k] for k in tids]).astype(np.float32),
            "vis": np.concatenate([viss[k] for k in tids]).astype(np.float32)}


def sequences(table: dict, tids: np.ndarray, ts: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """(len(ts), steps, C + 1) inputs and (len(ts),) share of visible seconds: for each (tid, t) the
    `steps` whole seconds [floor(t) - steps, floor(t)), i.e. ending at or before t, oldest first; the
    last feature is vis. Seconds without the student are zeros."""
    C = table["X"].shape[1]
    out = np.zeros((len(ts), steps, C + 1), np.float32)
    have = np.zeros(len(ts))
    idx = {}
    for i, (k, s) in enumerate(zip(table["tid"].tolist(), table["sec"].tolist())):
        idx[(k, s)] = i
    for r, (k, t) in enumerate(zip(np.asarray(tids).tolist(), np.asarray(ts, float).tolist())):
        end = int(np.floor(t))                         # second `end` covers [end, end + 1): it reaches past t
        for j, s in enumerate(range(end - steps, end)):
            i = idx.get((int(k), s))
            if i is not None:
                out[r, j, :C] = table["X"][i]
                out[r, j, C] = table["vis"][i]
                have[r] += 1
    return out, have / steps


def settings_hash(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def build_cache(cfg: dict, stems: list[str]) -> Path:
    """Write <stem>.npz for every original recording in stems (skipping existing files); returns
    the cache folder."""
    from scripts.run_pipeline import tracks_dir
    from src.core.store import load_track
    from src.tracking.tracklets import filter_visible

    settings = {"channels": CHANNELS, "sd_floor": SD_FLOOR, "z_clip": Z_CLIP, "tracklets": cfg["tracklets"],
                "speed": "over box diagonal", "normalise": "causal: expanding per student, floor from the past"}
    d = Path(cfg["output_dir"]) / "cache" / "sequence" / f"{tracks_dir(cfg).name}-{settings_hash(settings)}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    for stem in stems:
        p = d / f"{stem}.npz"
        if p.exists():
            continue
        st = load_track(tracks_dir(cfg) / f"{stem}.npz")
        fps = st.timing.get("fps") or 1.0
        kept = filter_visible(st.tracklets, st.frame_t, fps, **cfg["tracklets"])
        tab = recording_table(kept, fps)
        tmp = d / f"{stem}.tmp.npz"
        np.savez(tmp, **tab)
        tmp.replace(p)
    return d


def load_table(d: Path, stem: str) -> dict | None:
    p = d / f"{stem}.npz"
    if not p.exists():
        return None
    z = np.load(p)
    return {k: z[k] for k in ("tid", "sec", "X", "vis")}


def row_sequences(d: Path, rows: pd.DataFrame, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Inputs for every row (columns stem, tid, t) of original recordings; rows of a recording
    without a cache get zeros and coverage 0."""
    C = len(CHANNELS)
    X = np.zeros((len(rows), steps, C + 1), np.float32)
    cov = np.zeros(len(rows))
    stems = rows["stem"].to_numpy()
    for stem in pd.unique(stems):
        pos = np.flatnonzero(stems == stem)
        tab = load_table(d, stem)
        if tab is None:
            continue
        X[pos], cov[pos] = sequences(tab, rows["tid"].to_numpy()[pos], rows["t"].to_numpy(float)[pos], steps)
    return X, cov
