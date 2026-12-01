"""Experiment 12: facial emotion as inputs. Does what a student's face shows add to the 1-5 ratings,
on top of experiment 10's inputs, with experiment 11a's output and scoring?

  python -m scripts.clustering.emotion [--config docs/experiments/12_emotion.json] [--set k=v ...]
         [--boot 1000] [--out outputs/experiments/10_clustering_v2]

The emotion comes with DIPSER: per frame of each student's own desk camera (about 8 per second), the
seven DeepFace probabilities (angry, disgust, fear, happy, sad, surprise, neutral), kept by the
downloader in subject_XX.zip/emotion.json on the same clock as the labels (the dataset paper: clocks
within 0.5 s). A frame is missing where no face was found. The demographic attributes DeepFace also
gives are never read. No GPU: the frames are not needed.

Per label row (one per camera and entry), over the frames within window.length_s / 2 of the entry's
time, as every other input (posture.window_features):
  em.<emotion>   mean probability (0-1), seven columns
  em.valence     mean of happy minus (angry + disgust + fear + sad)
  em.entropy     mean entropy of the seven (bits): low = one clear expression, high = unsure
  em.face        share of the window's half-second bins with a face found (low = face turned away,
                 down or covered)
Rows whose window has no face keep em.face = 0 and NaN elsewhere (median-imputed in the fit).
  normalised     the same ten, each minus the student's own mean over the session, over the student's
                 SD (floored at a quarter of the median SD over students, as experiment 10's
                 TrackStandardiser), clipped to +-5: DeepFace's level differs a lot between faces (one
                 student 'sad' in 96% of frames, another 'neutral' in 83%), and experiment 10 found that
                 only change within a session carries information. Uses no labels. The clip: disgust
                 and surprise are near 0 for most faces, so their floored SD turns noise into z of 10
                 and more, which would dominate a linear model.

Arms, each a ridge per labeler (training_variants' O0 pipeline: inner CV grouped by class session
inside the training groups, augmented copies included: emotion is per student, so a photometric copy
of a camera has the same emotion):
  E0  base inputs (experiment 10's `base` columns)       = training_variants' O0, the reference
  E1  base + emotion, raw
  E2  base + emotion, normalised per student
  E3  emotion only, normalised                           (context: emotion's own signal)
Scores become ratings by experiment 11a's cut points per labeler; metrics as experiment 11a.

Fixed before the run: four primary comparisons, QWK E1 - E0 and E2 - E0 on the experts' labels and
on the self-report, each at 98.75% (Bonferroni for four); bootstrap over class sessions (1,000),
paired on the same entries. The self-report is primary too: the students rated the previous day's
session afterwards (the dataset paper), most plausibly from their own images, so their face is a
likely basis for their rating, and the body inputs found nothing there. E0 against experiment 10's saved `base` predictions
checks the pipeline (95%). Also descriptive: each emotion column's Spearman with the rating (original
rows, one value per entry), within each labeler (mean over labelers) and within each student-labeler
pair (mean over pairs with at least 10 entries: change within a session only).
Written to <out>/emotion/emotion.json.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.core.clock import parse_clock

EMOTIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
NEGATIVE = ("angry", "disgust", "fear", "sad")
COLUMNS = tuple(f"em.{e}" for e in EMOTIONS) + ("em.valence", "em.entropy", "em.face")
BIN_S = 0.5
SD_FLOOR = 0.25
Z_CLIP = 5.0
PRIMARY_ALPHA = 0.05 / 4


# ------------------------------------------------------------------ reading
def load_emotion(path: Path | str, offset_s: float = 0.0) -> tuple[np.ndarray, np.ndarray] | None:
    """(t (n,), P (n, 7) probabilities 0-1, rows summing to 1) from a subject ZIP's emotion.json,
    sorted by time, on the labels' clock (+ offset_s, as the labels). Frames with a missing or
    non-finite value are dropped. None without the file or a usable frame."""
    try:
        with zipfile.ZipFile(path) as z:
            if "emotion.json" not in z.namelist():
                return None
            raw = json.loads(z.read("emotion.json"))
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError):
        return None
    t, P = [], []
    for k, d in raw.items():
        if not isinstance(d, dict):
            continue
        v = np.array([d.get(e) if isinstance(d.get(e), (int, float)) else np.nan for e in EMOTIONS], float)
        if not np.all(np.isfinite(v)) or v.sum() <= 0:
            continue
        try:
            t.append(parse_clock(k) + offset_s)
        except ValueError:
            continue
        P.append(v / v.sum())
    if not t:
        return None
    o = np.argsort(t, kind="stable")
    return np.asarray(t, float)[o], np.asarray(P, float)[o]


def frame_signals(P: np.ndarray) -> np.ndarray:
    """(n, 9): the seven probabilities, valence, entropy (bits)."""
    neg = P[:, [EMOTIONS.index(e) for e in NEGATIVE]].sum(1)
    val = P[:, EMOTIONS.index("happy")] - neg
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(P > 0, P * np.log2(P), 0.0), 1)
    return np.column_stack([P, val, ent])


# ------------------------------------------------------------------ windows
def window_features(t: np.ndarray, S: np.ndarray, centres: np.ndarray, length_s: float) -> np.ndarray:
    """(len(centres), 10): the mean of each frame signal over the frames within length_s/2 of each
    centre, and the share of the window's BIN_S bins with at least one frame (em.face). Windows with
    no frame: NaN, em.face 0. Vectorised with cumulative sums."""
    half = length_s / 2
    c = np.asarray(centres, float)
    out = np.full((len(c), S.shape[1] + 1), np.nan)
    lo = np.searchsorted(t, c - half, side="left")
    hi = np.searchsorted(t, c + half, side="right")
    cs = np.vstack([np.zeros(S.shape[1]), np.cumsum(S, 0)])
    n = hi - lo
    ok = n > 0
    out[ok, :S.shape[1]] = (cs[hi[ok]] - cs[lo[ok]]) / n[ok, None]
    # face share: bins of BIN_S from the window start; a frame's bin by its offset from the start
    nb = max(1, int(round(length_s / BIN_S)))
    face = np.zeros(len(c))
    for i in np.flatnonzero(ok):
        b = np.floor((t[lo[i]:hi[i]] - (c[i] - half)) / BIN_S).astype(int)
        face[i] = len(np.unique(np.clip(b, 0, nb - 1))) / nb
    out[:, -1] = face
    return out


def student_norms(t: np.ndarray, S: np.ndarray, length_s: float, step_s: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Mean and SD of each window column over the student's session (windows every step_s from the
    first to the last frame): the reference for the normalised columns."""
    grid = np.arange(t[0], t[-1] + 1e-9, step_s)
    W = window_features(t, S, grid, length_s)
    with np.errstate(invalid="ignore"):
        return np.nanmean(W, 0), np.nanstd(W, 0)


def emotion_columns(rows: pd.DataFrame, emo: dict, length_s: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(raw, normalised) emotion columns for rows (columns student_key, t), emo: student_key ->
    (t, P) or None. Students without emotion: NaN, em.face NaN too (no camera, not no face)."""
    raw = np.full((len(rows), len(COLUMNS)), np.nan)
    keys, ts = rows["student_key"].to_numpy(), rows["t"].to_numpy(float)
    norms = {}
    for k in pd.unique(keys):
        e = emo.get(k)
        if e is None:
            continue
        t, P = e
        S = frame_signals(P)
        pos = np.flatnonzero(keys == k)
        raw[pos] = window_features(t, S, ts[pos], length_s)
        norms[k] = student_norms(t, S, length_s)
    norm = np.full_like(raw, np.nan)
    if norms:
        sds = np.array([v[1] for v in norms.values()])
        floor = SD_FLOOR * np.nanmedian(sds, 0)
        for k, (mu, sd) in norms.items():
            pos = np.flatnonzero(keys == k)
            norm[pos] = np.clip((raw[pos] - mu) / np.maximum(np.where(np.isfinite(sd), sd, 0.0), floor), -Z_CLIP, Z_CLIP)
    names = list(COLUMNS)
    return (pd.DataFrame(raw, index=rows.index, columns=[f"trk.{c}" for c in names]),
            pd.DataFrame(norm, index=rows.index, columns=[f"trk.{c}.z" for c in names]))


def student_key(r: pd.DataFrame) -> pd.Series:
    """group/experiment/subject: one student in one session, whichever camera."""
    return r["session"].str.split("#").str[0].str.split("/").str[:2].str.join("/") + "/" + r["sid"].astype(str)


def load_all(cfg: dict, r: pd.DataFrame) -> dict:
    """student_key -> (t, P) or None, from the subject archives (DipserIndex.subject_zips)."""
    from src.core.types import SessionKey
    from src.datasets import DipserIndex

    index, off = DipserIndex.from_config(cfg), float(cfg["labels"]["offset_s"])
    out = {}
    for session, sid in r[["session", "sid"]].drop_duplicates().itertuples(index=False):
        g, e, cam = session.split("#")[0].split("/")
        k = f"{g}/{e}/{sid}"
        if k in out:
            continue
        p = index.subject_zips(SessionKey(g, e, cam)).get(sid)
        out[k] = load_emotion(p, off) if p is not None else None
    return out


def data_checks(emo: dict, length_s: float) -> dict:
    """What the full run must confirm about the emotion data, per student with a file: the median
    spacing of frames (the camera gives ~10 fps), the share of whole seconds without a frame (faces
    not found), the dominant emotion's share of frames (DeepFace's per-face level); summarised as
    median and range over students; and per column the share of students whose SD is floored."""
    sp, empty, dom, sds = [], [], [], []
    for e in emo.values():
        if e is None or len(e[0]) < 2:
            continue
        t, P = e
        sp.append(float(np.median(np.diff(t))))
        sec = np.bincount((t - t[0]).astype(int))
        empty.append(float(np.mean(sec == 0)))
        dom.append(float(np.bincount(np.argmax(P, 1), minlength=len(EMOTIONS)).max() / len(P)))
        sds.append(student_norms(t, frame_signals(P), length_s)[1])
    def summ(v):
        return {"median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v else {}
    out = {"frame_spacing_s": summ(sp), "share_of_seconds_without_frame": summ(empty),
           "dominant_emotion_share": summ(dom)}
    if sds:
        S = np.array(sds)
        floor = SD_FLOOR * np.nanmedian(S, 0)
        out["share_of_students_floored"] = {c: float(np.mean(~(S[:, i] >= floor[i]))) for i, c in enumerate(COLUMNS)}
    return out


def descriptive(r: pd.DataFrame, cols: pd.DataFrame, in_track: np.ndarray) -> dict:
    """Per column, the Spearman between the entry-level column (mean over cameras) and the rating,
    original rows only: {"within_labeler": mean over labelers with >= 50 entries, "within_student":
    mean over student-labeler pairs with >= 10 entries (change within a session only)}."""
    from scripts.clustering.training_variants import rank_corr

    m = in_track & ~r["aug"].astype(bool).to_numpy()
    d = pd.concat([r.loc[m, ["entry_id", "labeler", "sess", "rating"]], cols.loc[m]], axis=1)
    e = d.groupby("entry_id").agg({"labeler": "first", "sess": "first", "rating": "first",
                                   **{c: "mean" for c in cols.columns}})
    def mean_of(groups, n_min, c):
        v = [rank_corr(g[c], g["rating"]) for _, g in groups if len(g) >= n_min]
        v = [x for x in v if np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")
    return {c: {"within_labeler": mean_of(e.groupby("labeler"), 50, c),
                "within_student": mean_of(e.groupby(["labeler", "sess"]), 10, c)} for c in cols.columns}


# ------------------------------------------------------------------ the run
def main() -> None:
    import warnings

    from scripts.analysis.imbalance_scoring import levels_of, to_levels
    from scripts.clustering.common import SELF, base_columns, base_parser, folds, label_table, load
    from scripts.clustering.training_variants import RIDGE_GRID, entry_scores, evaluate, fit_predict

    warnings.filterwarnings("ignore", message="Mean of empty slice")
    ap = base_parser(__doc__)
    ap.set_defaults(config="docs/experiments/12_emotion.json", out="outputs/experiments/10_clustering_v2")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg, out = load(args)
    rng = np.random.default_rng(args.seed)

    r = label_table(cfg).reset_index(drop=True).copy()
    parts = r["session"].str.split("/")
    r["cls"] = parts.str[0] + "/" + parts.str[1]
    r["sess"] = r["cls"] + "/" + r["sid"].astype(str)
    r["student_key"] = student_key(r)
    cols = base_columns(cfg, r)
    X = r[cols].to_numpy(float)
    emo = load_all(cfg, r)
    raw, norm = emotion_columns(r, emo, float(cfg["window"]["length_s"]))
    orig = ~r["aug"].astype(bool).to_numpy()
    have = np.array([emo.get(k) is not None for k in r["student_key"]])
    n_st = len(emo)
    n_ok = sum(v is not None for v in emo.values())
    face = raw["trk.em.face"].to_numpy()
    print(f"{len(r)} rows ({orig.sum()} original), {len(cols)} base columns; emotion for {n_ok} of {n_st} "
          f"students, {have[orig].mean():.1%} of original rows; a face in the window for "
          f"{np.mean(face[orig & have] > 0):.1%} of those, mean face share {np.nanmean(face[orig & have]):.2f}",
          flush=True)
    if n_ok == 0:
        raise SystemExit("no emotion.json in any subject archive: check data/DIPSER/.../subjects/")
    X1 = np.column_stack([X, raw.to_numpy(float)])
    X2 = np.column_stack([X, norm.to_numpy(float)])
    X3 = norm.to_numpy(float)
    rating = r["rating"].to_numpy(float)
    checks = data_checks(emo, float(cfg["window"]["length_s"]))
    z = norm.to_numpy(float)[orig]
    checks["share_clipped"] = {c: float(np.mean(np.abs(z[:, i][np.isfinite(z[:, i])]) >= Z_CLIP))
                               for i, c in enumerate(norm.columns)}
    print("data checks: " + json.dumps({k: v for k, v in checks.items() if k in ("frame_spacing_s",
          "share_of_seconds_without_frame", "dominant_emotion_share")}), flush=True)
    res = {"settings": {k: v for k, v in vars(args).items() if k != "set"}, "columns": list(raw.columns) + list(norm.columns),
           "coverage": {"students": n_st, "students_with_emotion": n_ok,
                        "original_rows_with_emotion": float(have[orig].mean()),
                        "face_in_window": float(np.mean(face[orig & have] > 0)),
                        "mean_face_share": float(np.nanmean(face[orig & have]))},
           "data_checks": checks,
           "tracks": {}}
    saved = None
    sp = out / "ablation" / "ablation_predictions.csv.gz"
    if sp.exists():
        saved = pd.read_csv(sp)
        saved = saved[(saved["split"] == "group") & (saved["arm"] == "base")]
    for track in ("experts", "self"):
        in_track = (r["labeler"] != SELF).to_numpy() if track == "experts" else (r["labeler"] == SELF).to_numpy()
        y = to_levels(rating, levels_of(track))
        arms = {"E0": X, "E1": X1, "E2": X2, "E3": X3}
        preds = {a: [] for a in arms}
        chosen = {a: {} for a in arms}
        for name, tr, te in folds(r, "group"):
            for arm, XX in arms.items():
                p, ch = fit_predict(r, XX, y, tr & in_track, te & in_track, "ridge", True, RIDGE_GRID, rng=rng)
                ok = te & in_track & np.isfinite(p)
                preds[arm].append(entry_scores(r, ok, p[ok]))
                chosen[arm][name] = ch
            print(f"  {track} fold {name}: done", flush=True)
        e_by_arm = {a: pd.concat(v, ignore_index=True) for a, v in preds.items()}
        common = set.intersection(*(set(e["entry_id"]) for e in e_by_arm.values()))
        if len(common) < 20:
            print(f"\n=== {track}: only {len(common)} entries scored by every arm; skipped", flush=True)
            res["tracks"][track] = {"skipped": f"{len(common)} entries scored by every arm"}
            continue
        if saved is not None:
            s = saved[saved["track"] == track].groupby("entry_id", as_index=False)["pred"].mean()
            ref = e_by_arm["E0"].drop(columns="pred").merge(s, on="entry_id", how="inner")
            if len(ref) >= 0.9 * len(e_by_arm["E0"]):
                e_by_arm["base (exp. 10)"] = ref
        n_cls = r.loc[in_track & orig, "cls"].nunique()
        W = (rng.multinomial(n_cls, np.full(n_cls, 1 / n_cls), size=args.boot) if args.boot and n_cls >= 3
             else np.zeros((0, n_cls)))
        pairs = [("E1", "E0"), ("E2", "E0"), ("E3", "E0"), ("E0", "base (exp. 10)")]
        ev = evaluate(e_by_arm, track, W, pairs,
                      lambda a, b: PRIMARY_ALPHA if (a, b) in (("E1", "E0"), ("E2", "E0")) else 0.05)
        ev["strengths"] = chosen
        ev["spearman_by_column"] = descriptive(r, pd.concat([raw, norm], axis=1), in_track)
        res["tracks"][track] = ev
        print(f"\n=== {track}: {next(iter(ev['arms'].values()))['entries']} entries scored by every arm")
        for arm, m in ev["arms"].items():
            print(f"  {arm:16s} QWK {m['qwk']:+.3f}  macro-F1 {m['macro_f1']:.3f}  balanced acc {m['balanced_acc']:.3f}  "
                  f"Spearman {m['spearman']:+.3f} (within labeler {m['spearman_within_labeler']:+.3f})  MAE {m['mae']:.3f}")
        for name, d in ev["differences"].items():
            q = d["qwk"]
            print(f"  {name:20s} QWK {q['diff']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}] ({q['level']:.2%})  "
                  f"macro-F1 {d['macro_f1']['diff']:+.3f}  balanced acc {d['balanced_acc']['diff']:+.3f}")
        for how in ("within_labeler", "within_student"):
            sc = {k: v[how] for k, v in ev["spearman_by_column"].items() if np.isfinite(v[how])}
            top = sorted(sc.items(), key=lambda kv: -abs(kv[1]))[:6]
            print(f"  strongest columns (Spearman {how.replace('_', ' ')}): " + ", ".join(f"{k} {v:+.3f}" for k, v in top))
        for arm, ch in chosen.items():
            edge = [f for f, units in ch.items() for u, v in units.items() if v["strength"] in (RIDGE_GRID[0], RIDGE_GRID[-1])]
            if edge:
                print(f"  note: {arm} strength at the edge of its grid in {len(edge)} fits")
    d = out / "emotion"
    d.mkdir(parents=True, exist_ok=True)
    (d / "emotion.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {d / 'emotion.json'}")


if __name__ == "__main__":
    main()
