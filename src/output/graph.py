"""Retention graph assembly and writers (design §9).

retention_graph.json carries only aggregate, time-indexed records: no bbox, TID, SID or
per-student value can reach it, because build_graph only accepts window-level arrays.

A window with no visible student has nothing to rate: its record has "observed": false and null
rating, engaged and labeler values (the models' fallback values are not shown as a judgment), and
the plot leaves a gap there. coverage() summarises how much of the recording is observed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core.types import Window


def build_graph(windows: list[Window], context_probs: np.ndarray, classes: list[str],
                engagement_prob: np.ndarray, n_tracks: np.ndarray, tau: float,
                layout_family: str = "grid") -> list[dict]:
    t0 = windows[0].t_start if windows else 0.0
    records = []
    for i, w in enumerate(windows):
        k = int(np.argmax(context_probs[i]))
        seen = int(n_tracks[i]) > 0
        records.append({
            "t_start": round(w.t_start - t0, 3),
            "t_end": round(w.t_end - t0, 3),
            "predicted_context": {"label": classes[k], "confidence": round(float(context_probs[i, k]), 4)},
            "layout_family": layout_family,
            "observed": seen,
            "engaged": ("Y" if engagement_prob[i] >= tau else "N") if seen else None,
            "engagement_prob": round(float(engagement_prob[i]), 4) if seen else None,
            "n_visible_tracks": int(n_tracks[i]),
        })
    return records


def coverage(records: list[dict]) -> dict:
    """How much of the recording the graph actually observes: windows with at least one visible
    student, and the mean number of visible students."""
    n = len(records)
    seen = sum(bool(r.get("observed", True)) for r in records)
    return {"windows": n, "observed_windows": seen, "observed_share": seen / n if n else 0.0,
            "mean_visible_tracks": float(np.mean([r["n_visible_tracks"] for r in records])) if n else 0.0}


def build_rating_graph(windows: list[Window], context_probs: np.ndarray, classes: list[str],
                       rating: np.ndarray, labeler_ratings: dict[str, np.ndarray], n_tracks: np.ndarray,
                       tau_att: float, mode: str, layout_family: str = "grid",
                       levels: np.ndarray | None = None) -> list[dict]:
    """Per-labeler output (docs/misc/targets.md §7.1 items 8-9): the final class rating per window
    (median of the labeler curves, or the majority curve), every labeler model's class curve, and
    engaged by labels.interp.is_engaged (the final rating rounded to the nearest of `levels`, then
    >= tau_att), the same decision as the evaluation. Window-level arrays only, like build_graph."""
    from ..labels.interp import is_engaged

    t0 = windows[0].t_start if windows else 0.0
    engaged = is_engaged(np.asarray(rating, float), tau_att, levels)
    records = []
    for i, w in enumerate(windows):
        k = int(np.argmax(context_probs[i]))
        seen = int(n_tracks[i]) > 0
        records.append({
            "t_start": round(w.t_start - t0, 3),
            "t_end": round(w.t_end - t0, 3),
            "predicted_context": {"label": classes[k], "confidence": round(float(context_probs[i, k]), 4)},
            "layout_family": layout_family,
            "prediction": mode,
            "observed": seen,
            "rating": round(float(rating[i]), 4) if seen else None,
            "engaged": ("Y" if engaged[i] else "N") if seen else None,
            "labeler_ratings": {n: (round(float(r[i]), 4) if seen else None) for n, r in labeler_ratings.items()},
            "n_visible_tracks": int(n_tracks[i]),
        })
    return records


def write_graph_json(records: list[dict], out_dir: Path) -> Path:
    path = Path(out_dir) / "retention_graph.json"
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return path


def write_graph_png(records: list[dict], out_dir: Path, smooth_windows: int = 5) -> Path:
    """Smoothed engagement_prob curve with context-segment shading."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.array([(r["t_start"] + r["t_end"]) / 2 for r in records])
    rated = "rating" in records[0]
    num = lambda v: np.nan if v is None else float(v)
    p = np.array([num(r["rating" if rated else "engagement_prob"]) for r in records])
    k = max(1, min(smooth_windows, len(p)))

    def smoothed(v: np.ndarray) -> np.ndarray:
        """Moving mean over the observed windows only; unobserved windows stay gaps (NaN)."""
        ok = np.isfinite(v)
        pad = lambda a: np.pad(a, (k // 2, k - 1 - k // 2), mode="edge")
        s = np.convolve(pad(np.where(ok, v, 0.0)), np.ones(k), mode="valid")
        c = np.convolve(pad(ok.astype(float)), np.ones(k), mode="valid")
        return np.where(ok & (c > 0), s / np.maximum(c, 1), np.nan)

    smooth = smoothed(p)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    labels = [r["predicted_context"]["label"] for r in records]
    palette = plt.get_cmap("tab10")
    seen = set()
    start = 0
    for i in range(1, len(records) + 1):
        if i == len(records) or labels[i] != labels[start]:
            lab = labels[start]
            ax.axvspan(records[start]["t_start"], records[i - 1]["t_end"], alpha=0.12,
                       color=palette(int(lab) % 10), label=None if lab in seen else f"context {lab}", lw=0)
            seen.add(lab)
            start = i
    if rated:                                   # per-labeler curves: experts one colour, self another
        names = list(records[0]["labeler_ratings"])
        for n in names:
            own = n == "self_labeling"
            ax.plot(t, smoothed(np.array([num(r["labeler_ratings"][n]) for r in records])), lw=1.0, alpha=0.7,
                    color="tab:orange" if own else "tab:blue",
                    label=("self" if own else ("experts" if n == next(x for x in names if x != "self_labeling")
                                               else None)))
        final = "median" if records[0]["prediction"] == "per_labeler" else "majority"
        ax.plot(t, smooth, color="black", lw=2.6, label=final)
        ax.set_ylim(1, 5)
        ax.set_ylabel("attention rating (1-5)")
    else:
        ax.plot(t, smooth, color="black", lw=1.8)
        ax.set_ylim(0, 1)
        ax.set_ylabel("engagement probability")
    ax.set_xlabel("time (s)")
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    fig.tight_layout()
    path = Path(out_dir) / "retention_graph.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def write_manifest(manifest: dict, out_dir: Path) -> Path:
    path = Path(out_dir) / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return path
