"""Score the classroom curve the deliverable exports, on the regular window grid, against a
classroom-level reference built the same way (docs/misc/targets.md §7.3, "scoring the retention
curve"; audit of 1 December 2026).

  python -m scripts.analysis.curve_score [--config configs/deliverable3.json] [--set k=v ...] [--partial]

The prediction: train_models.heldout_curves, i.e. per window the median over labeler models (or the
majority curve) of each model's mean rating over the window's visible students, every window
predicted by models that never saw its group. Exactly what Pipeline.predict exports, held out.

The reference, per window of a recording: for each expert, the mean over the recording's rated
students (those whose label rows link them to a track in this camera) of the rating in force at the
window's centre; then the median over the experts who rate at least one of them. The same
aggregation as the prediction (per labeler, mean over students, median over labelers), applied to
the labels. The self-report gets its own reference (the mean over students of their self-ratings).

Scored only on windows the graph shows (at least one visible student); coverage is reported.
Metrics: MAE and RMSE against a held-out constant (the reference mean in the other groups) and
constant 3; Spearman pooled, within each recording (mean) and between recordings (recording means);
agreement of the engaged decision (labels.interp.is_engaged on the prediction, reference >= tau_att).
Writes <output_dir>/results/curve_<run id>.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SELF = "self_labeling"


def class_reference(tracks: dict, students: dict, t_mid: np.ndarray, sessions: np.ndarray, self_ref: bool) -> np.ndarray:
    """Per window: median over labelers of the mean over the recording's students of the rating in
    force at t_mid (self_ref: only the self-report, so the mean over students of self-ratings).
    tracks: {(sess, labeler): AttentionTrack}; students: {session: [sess, ...]}."""
    by_sess: dict = {}
    for (sess, lab), tr in tracks.items():
        if (lab == SELF) == self_ref:
            by_sess.setdefault(sess, []).append((lab, tr))
    out = np.full(len(t_mid), np.nan)
    for i, (session, t) in enumerate(zip(sessions, t_mid)):
        per_lab: dict = {}
        for sess in students.get(session, []):
            for lab, tr in by_sess.get(sess, []):
                v = tr.at(float(t))
                if np.isfinite(v):
                    per_lab.setdefault(lab, []).append(v)
        if per_lab:
            out[i] = float(np.median([np.mean(v) for v in per_lab.values()]))
    return out


def scores(pred: np.ndarray, ref: np.ndarray, session: np.ndarray, group: np.ndarray, tau_att: float,
           levels: np.ndarray | None = None) -> dict:
    """Curve metrics on windows where both are defined; the constant is held out by group."""
    from scripts.clustering.training_variants import rank_corr
    from src.labels.interp import is_engaged

    ok = np.isfinite(pred) & np.isfinite(ref)
    p, y, s, g = pred[ok], ref[ok], session[ok], group[ok]
    if len(y) < 10:
        return {"windows": int(len(y))}
    const = np.array([np.mean(y[g != gg]) if (g != gg).any() else np.mean(y) for gg in g])
    within = [rank_corr(p[s == k], y[s == k]) for k in np.unique(s) if (s == k).sum() >= 10]
    within = [x for x in within if np.isfinite(x)]
    m = pd.DataFrame({"s": s, "p": p, "y": y}).groupby("s").mean()
    pe, ye = is_engaged(p, tau_att, levels), y >= tau_att
    return {"windows": int(len(y)), "recordings": int(len(np.unique(s))),
            "mae": float(np.mean(np.abs(p - y))), "rmse": float(np.sqrt(np.mean((p - y) ** 2))),
            "mae_heldout_constant": float(np.mean(np.abs(const - y))),
            "rmse_heldout_constant": float(np.sqrt(np.mean((const - y) ** 2))),
            "mae_constant_3": float(np.mean(np.abs(3 - y))),
            "spearman": rank_corr(p, y),
            "spearman_within_recording": float(np.mean(within)) if within else np.nan,
            "spearman_between_recordings": rank_corr(m["p"], m["y"]),
            "engaged_share_reference": float(ye.mean()), "engaged_share_predicted": float(pe.mean()),
            "engaged_agreement": float(np.mean(pe == ye))}


def main() -> None:
    from scripts.clustering.feature_similarity import load_tracks
    from scripts.run_pipeline import parse_sets
    from scripts.train_models import heldout_curves, load_table, run_identity, with_augmented
    from src.core import jsonio
    from src.core.config import load_config
    from src.core.pipeline import VEC_PREFIX
    from src.labels.interp import rating_levels

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/deliverable3.json")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--partial", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, parse_sets(args.set))
    rid, prov = run_identity(cfg, args.partial)
    tau, levels = float(cfg["labels"]["tau_att"]), rating_levels(cfg["labels"].get("collapse"))

    df = with_augmented(cfg, load_table(cfg))
    res = heldout_curves(cfg, df)
    orig = ~df["aug"].to_numpy(bool)
    rows = res["rows"]
    rows = rows[~rows["aug"].astype(bool)].copy()
    rows["sess"] = rows["session"].astype(str) + "/" + rows["sid"].astype(str)
    ent = rows.drop_duplicates(["session", "sid"])
    tracks = load_tracks(cfg, ent)
    students = {k: sorted(v) for k, v in ent.groupby("session")["sess"].unique().items()}

    session = df["session"].astype(str).to_numpy()
    t_mid = ((df["t_start"] + df["t_end"]) / 2).to_numpy(float)
    seen = df[VEC_PREFIX + "n_tracks"].to_numpy(float) > 0
    group = df["group"].to_numpy()
    pred = np.where(orig & seen, res["final"], np.nan)
    out = {**prov, "coverage": {"windows": int(orig.sum()), "observed_windows": int((orig & seen).sum()),
                                "observed_share": float((orig & seen).sum() / max(orig.sum(), 1))},
           "prediction": cfg["output"]["prediction"], "tau_att": tau}
    for name, self_ref in (("experts", False), ("self", True)):
        ref = np.where(orig, class_reference(tracks, students, t_mid, session, self_ref), np.nan)
        out[name] = scores(pred, ref, session, group, tau, levels)
        out[name]["reference_defined_share"] = float(np.isfinite(ref[orig & seen]).mean()) if (orig & seen).any() else 0.0
        m = out[name]
        if "mae" in m:
            print(f"{name}: {m['windows']} windows over {m['recordings']} recordings; MAE {m['mae']:.3f} "
                  f"(held-out constant {m['mae_heldout_constant']:.3f}, constant 3 {m['mae_constant_3']:.3f}); "
                  f"Spearman {m['spearman']:+.3f}, within recording {m['spearman_within_recording']:+.3f}, "
                  f"between {m['spearman_between_recordings']:+.3f}; engaged agreement {m['engaged_agreement']:.2f}")
    print(f"coverage: {out['coverage']['observed_share']:.1%} of windows have a visible student")
    d = Path(cfg["output_dir"]) / "results"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"curve_{rid}.json").write_text(jsonio.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {d / f'curve_{rid}.json'}")


if __name__ == "__main__":
    main()
