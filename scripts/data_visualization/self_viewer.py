"""Self-report viewer: play a clip with each student's self-reports and the self-report model's
held-out prediction.

    python -m scripts.data_visualization.self_viewer group_01 experiment_03 context_cam_01
    python -m scripts.data_visualization.self_viewer group_02 experiment_04 context_cam_02 --start 60
    python -m scripts.data_visualization.self_viewer group_03 experiment_01 context_cam_01 --snapshot out.png

The model is experiment 10's best self-report input, `normalised+sync` (logistic regression), and
every prediction is held out: it comes from the fold model that never saw the clip's group (leave
one group out). Everything is cached in tmp/self_viewer/<arm>/ and computed on first use, with
progress in the console: the three fold models (about 6 minutes, once) and each clip's prediction
for every 2 s window (about a minute per clip, once). Reads the frame pass and feature pass of the
config given (default experiment 10's), the manual seat boxes (abi_labels) to name the tracks, and
the students' label archives.

What you see
  video     every kept track in this frame. Linked students (SID) are coloured red (1) -> green (5)
            by the model's prediction nearest in time (within --near-s); labelled with the SID, the
            self-report in force (S) and that prediction (P); white = linked but no prediction near
            this moment; thin grey = not linked to a labelled student
  header    clip, time, model, and the clip's self-report entries: count and Spearman against the
            prediction nearest each entry
  timeline  one row per student with a self-report in this clip, scale 1-5 (dashed = 3):
            white step = their self-report (dots = the moments they entered one),
            orange = the model's prediction (one point per 2 s window the student is visible in,
            joined when < --gap-s apart);
            white vertical line = now. Click any row to seek

This is a development tool: per-student predictions and identities exist only here and in training,
never in the pipeline's outputs.

Mouse     click the timeline to seek
Keys      space play/pause      left/right  -/+1 frame     , .  -/+5 s     [ ]  -/+30 s
          + -   playback speed  q / Esc quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.clustering.common import SELF, load_session
from scripts.run_pipeline import parse_sets, session_stem, tracks_dir
from src.core.config import load_config
from src.core.store import load_track
from src.core.types import SessionKey
from src.datasets import DipserIndex
from src.ingestion import ZipFrameSource

FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER_H, LEFT, STRIP_H = 64, 52, 54
KEY_LEFT, KEY_RIGHT = (2424832, 65361), (2555904, 65363)   # Windows, X11
WIN = "Self-report viewer"
ORANGE = (12, 120, 232)


def rating_colour(v: float) -> tuple[int, int, int]:
    """BGR from red (1) through yellow (3) to green (5)."""
    x = float(np.clip((v - 1) / 4, 0, 1))
    return (40, int(255 * min(1, 2 * x)), int(255 * min(1, 2 * (1 - x))))


class SelfViewer:
    def __init__(self, args, cfg: dict):
        self.key = SessionKey(args.group, args.experiment, args.camera)
        self.stem = session_stem(self.key)
        try:
            self.sd = load_session(cfg, self.stem)
        except FileNotFoundError as e:
            raise SystemExit(f"{self.key} is not extracted under this config ({e}). Run:\n  python -m "
                             f"scripts.run_pipeline extract --reuse --session {self.key} [same --set values]")
        index = DipserIndex.from_config(cfg)
        self.source = ZipFrameSource(index.frames_zip(self.key))
        self.t = self.source.timestamps
        self.near_s, self.gap_s, self.arm = args.near_s, args.gap_s, args.arm

        # boxes per frame: every kept tracklet observation
        self.boxes: dict[int, list[tuple[int, np.ndarray]]] = {}
        for tr in self.sd.tracklets:
            for x, b in zip(tr.t, tr.xyxy):
                i = int(np.searchsorted(self.t, x - 1e-6))
                if i < len(self.t) and abs(self.t[i] - x) < 1e-4:
                    self.boxes.setdefault(i, []).append((int(tr.tid), b))

        # track -> student (SID), as the label pipeline links them
        from src.labels.session import _students_and_labeler
        from src.tracking import associate_sids
        raw = load_track(tracks_dir(cfg) / f"{self.stem}.npz").tracklets
        a = cfg["association"]
        self.sid = associate_sids(raw, index.annotations(self.key), a["min_iou"], a["min_match_share"],
                                  a.get("method", "per_frame"))
        students, _ = _students_and_labeler(index, self.key, cfg["labels"])
        self.self_track = {s: tr[SELF] for s, tr in students.items() if SELF in tr}

        # held-out predictions for every 2 s window of this clip; models and predictions are cached in
        # tmp/self_viewer/<arm>/ and computed here the first time
        from scripts.clustering.self_predictions import grid_predictions, load_or_train
        log = lambda m: print(m, flush=True)
        bundle = load_or_train(cfg, Path(args.out), args.arm, log)
        g = grid_predictions(cfg, Path(args.out), bundle, self.stem, log)
        g = g.assign(subject=g["tid"].map(self.sid)).dropna(subset=["subject"])
        self.pred = {s: d.groupby(d["t"].round(1))["pred"].mean().sort_index() for s, d in g.groupby("subject")}
        self.students = sorted(s for s in self.self_track if s in self.pred) or sorted(self.pred)

        # how the predictions follow the self-reports in this clip: each entry against the prediction
        # nearest in time (within --near-s)
        pairs = [(self.pred_at(s, float(t)), float(v)) for s, tr in self.self_track.items()
                 for t, v in zip(tr.t, tr.value) if self.t[0] <= t <= self.t[-1]]
        pairs = [(p, v) for p, v in pairs if np.isfinite(p)]
        self.n_entries = len(pairs)
        self.rho = spearmanr(*zip(*pairs))[0] if len(pairs) > 2 else np.nan
        print(f"{self.key}: {len(self.students)} students with a self-report and predictions; "
              f"{self.n_entries} self-report entries, Spearman {self.rho:+.3f}", flush=True)

        self.img_cache: tuple[int | None, np.ndarray | None] = (None, None)
        self.scale = args.scale
        h, w_ = self.frame_image(0).shape[:2]
        self.vw, self.vh = int(w_ * self.scale), int(h * self.scale)
        self.plot_w = self.vw - LEFT - 10
        self.idx = min(int(np.searchsorted(self.t, self.t[0] + args.start)), len(self.t) - 1)
        self.playing, self.speed = False, 1.0
        self._restart_clock()

    # -- data
    def frame_image(self, i: int) -> np.ndarray:
        if self.img_cache[0] != i:
            f = self.source.read(i)
            self.img_cache = (i, f.image if f is not None else np.zeros((720, 1280, 3), np.uint8))
        return self.img_cache[1]

    def near_boxes(self, i: int) -> list:
        """Boxes of frame i, or of the most recent analysed frame up to 3 back (stride > 1)."""
        for j in range(i, max(i - 4, -1), -1):
            if j in self.boxes:
                return self.boxes[j]
        return []

    def pred_at(self, sid: str, t: float) -> float:
        s = self.pred.get(sid)
        if s is None or s.empty:
            return np.nan
        i = int(np.argmin(np.abs(s.index.to_numpy() - t)))
        return float(s.iloc[i]) if abs(s.index[i] - t) <= self.near_s else np.nan

    def self_at(self, sid: str, t: float) -> float:
        tr = self.self_track.get(sid)
        return tr.at(t) if tr is not None else np.nan

    # -- rendering
    def render(self) -> np.ndarray:
        t = float(self.t[self.idx])
        img = cv2.resize(self.frame_image(self.idx), (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        s = self.scale
        for tid, b in self.near_boxes(self.idx):
            p1, p2 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            sid = self.sid.get(tid)
            if not sid:
                cv2.rectangle(img, p1, p2, (150, 150, 150), 1)
                continue
            pv, sv = self.pred_at(sid, t), self.self_at(sid, t)
            col = rating_colour(pv) if np.isfinite(pv) else (235, 235, 235)
            cv2.rectangle(img, p1, p2, col, 3 if np.isfinite(pv) else 2)
            text = (f"{sid.replace('subject_', 'S')}  S{sv:.0f}" if np.isfinite(sv) else
                    f"{sid.replace('subject_', 'S')}  S-") + (f"  P{pv:.1f}" if np.isfinite(pv) else "  P-")
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.45, 1)
            cv2.rectangle(img, (p1[0], p1[1] - th - 6), (p1[0] + tw + 6, p1[1]), col, -1)
            cv2.putText(img, text, (p1[0] + 3, p1[1] - 4), FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([self.header(t), img, self.timeline()])

    def header(self, t: float) -> np.ndarray:
        img = np.full((HEADER_H, self.vw, 3), 30, np.uint8)
        line1 = (f"{self.key}  +{t - self.t[0]:.1f}s  frame {self.idx + 1}/{len(self.t)}  "
                 f"{'PLAY' if self.playing else 'PAUSE'} x{self.speed:g}")
        cv2.putText(img, line1, (8, 18), FONT, 0.45, (235, 235, 235), 1, cv2.LINE_AA)
        rho = f"{self.rho:+.3f}" if np.isfinite(self.rho) else "-"
        line2 = f"model: {self.arm}, held out (leave one group out), every 2 s window"
        line3 = f"this clip: {self.n_entries} self-report entries, Spearman {rho} (prediction vs report)"
        cv2.putText(img, line2, (8, 38), FONT, 0.45, (150, 200, 240), 1, cv2.LINE_AA)
        cv2.putText(img, line3, (8, 58), FONT, 0.45, (150, 200, 240), 1, cv2.LINE_AA)
        return img

    def x_of(self, t: float) -> int:
        return LEFT + int((t - self.t[0]) / max(self.t[-1] - self.t[0], 1e-9) * self.plot_w)

    def timeline(self) -> np.ndarray:
        n = len(self.students)
        img = np.full((n * STRIP_H + 30, self.vw, 3), 22, np.uint8)
        t_end = float(self.t[-1])
        for r, sid in enumerate(self.students):
            y0 = r * STRIP_H
            y_of = lambda v, y0=y0: y0 + 3 + int((5 - v) / 4 * (STRIP_H - 8))
            cv2.rectangle(img, (LEFT, y0 + 1), (LEFT + self.plot_w, y0 + STRIP_H - 2), (32, 32, 32), -1)
            cv2.line(img, (LEFT, y_of(3)), (LEFT + self.plot_w, y_of(3)), (70, 70, 70), 1)
            for v in (1, 3, 5):
                cv2.putText(img, str(v), (LEFT - 10, y_of(v) + 4), FONT, 0.3, (120, 120, 120), 1, cv2.LINE_AA)
            cv2.putText(img, sid.replace("subject_", "S"), (6, y0 + STRIP_H // 2 + 4), FONT, 0.4,
                        (210, 210, 210), 1, cv2.LINE_AA)
            # self-report: step line, dots at the entries
            tr = self.self_track.get(sid)
            if tr is not None and len(tr.t):
                ts = [max(float(x), float(self.t[0])) for x in tr.t] + [t_end]
                for k in range(len(tr.t)):
                    if ts[k + 1] <= self.t[0] or ts[k] >= t_end:
                        continue
                    y = y_of(float(tr.value[k]))
                    cv2.line(img, (self.x_of(ts[k]), y), (self.x_of(min(ts[k + 1], t_end)), y), (230, 230, 230), 1)
                    if k + 1 < len(tr.t):
                        cv2.line(img, (self.x_of(ts[k + 1]), y), (self.x_of(ts[k + 1]), y_of(float(tr.value[k + 1]))),
                                 (230, 230, 230), 1)
                    if self.t[0] <= tr.t[k] <= t_end:
                        cv2.circle(img, (self.x_of(float(tr.t[k])), y), 2, (255, 255, 255), -1)
            # prediction: points, joined where consecutive points are close in time
            sp = self.pred.get(sid)
            if sp is not None and not sp.empty:
                xs = np.array([self.x_of(x) for x in sp.index])
                ys = np.array([y_of(v) for v in sp.to_numpy()])
                tt = sp.index.to_numpy()
                for k in range(len(xs)):
                    if k and tt[k] - tt[k - 1] <= self.gap_s:
                        cv2.line(img, (xs[k - 1], ys[k - 1]), (xs[k], ys[k]), ORANGE, 2, cv2.LINE_AA)
                    cv2.circle(img, (xs[k], ys[k]), 1, ORANGE, -1)
        legend = "rows 1-5   white: self-report (dots: entries)   orange: prediction   grey: 3   click: seek"
        cv2.putText(img, legend, (LEFT, n * STRIP_H + 20), FONT, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
        x = self.x_of(float(self.t[self.idx]))
        cv2.line(img, (x, 0), (x, n * STRIP_H), (255, 255, 255), 1)
        self.timeline_y0 = HEADER_H + self.vh
        return img

    # -- interaction
    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and y >= getattr(self, "timeline_y0", 1 << 30) and x >= LEFT:
            self.seek(self.t[0] + (x - LEFT) / self.plot_w * (self.t[-1] - self.t[0]))

    def seek(self, t: float) -> None:
        self.idx = int(np.clip(np.searchsorted(self.t, t), 0, len(self.t) - 1))
        self._restart_clock()

    def step(self, n: int) -> None:
        self.idx = int(np.clip(self.idx + n, 0, len(self.t) - 1))
        self._restart_clock()

    def _restart_clock(self) -> None:
        self.wall0, self.play_t0 = time.monotonic(), float(self.t[self.idx])

    def run(self) -> None:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.setMouseCallback(WIN, self.on_mouse)
        first = True
        while True:
            if self.playing:
                target = self.play_t0 + (time.monotonic() - self.wall0) * self.speed
                self.idx = min(int(np.searchsorted(self.t, target, side="right")) - 1, len(self.t) - 1)
                if self.idx >= len(self.t) - 1:
                    self.playing = False
            img = self.render()
            cv2.imshow(WIN, img)
            if first:
                cv2.resizeWindow(WIN, img.shape[1], min(img.shape[0], 1000))
                first = False
            key = cv2.waitKeyEx(15)
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                self.playing = not self.playing
                self._restart_clock()
            elif key in KEY_LEFT:
                self.step(-1)
            elif key in KEY_RIGHT:
                self.step(1)
            elif key in (ord(","), ord(".")):
                self.seek(float(self.t[self.idx]) + (-5 if key == ord(",") else 5))
            elif key in (ord("["), ord("]")):
                self.seek(float(self.t[self.idx]) + (-30 if key == ord("[") else 30))
            elif key in (ord("+"), ord("=")):
                self.speed = min(self.speed * 2, 32)
                self._restart_clock()
            elif key in (ord("-"), ord("_")):
                self.speed = max(self.speed / 2, 0.25)
                self._restart_clock()
        cv2.destroyAllWindows()


def print_controls() -> None:
    """Print the controls section of this module's docstring to the terminal."""
    lines = __doc__.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("Mouse"))
    print("\n".join(lines[start:]).rstrip() + "\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", nargs="?", default="group_01")
    ap.add_argument("experiment", nargs="?", default="experiment_03")
    ap.add_argument("camera", nargs="?", default="context_cam_01")
    ap.add_argument("--config", default="docs/experiments/10_clustering.json")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--out", default="outputs/experiments/10_clustering_v2",
                    help="experiment 10's run folder (its candidate features and descriptor subset)")
    ap.add_argument("--arm", default="normalised+sync", help="experiment 10 arm whose self-report model to show")
    ap.add_argument("--near-s", type=float, default=5.0,
                    help="a box shows the prediction nearest in time, if within this many seconds")
    ap.add_argument("--gap-s", type=float, default=8.0,
                    help="join consecutive prediction points closer than this many seconds")
    ap.add_argument("--start", type=float, default=0.0, help="start this many seconds into the clip")
    ap.add_argument("--scale", type=float, default=0.6, help="video display scale")
    ap.add_argument("--snapshot", help="render the frame at --start to this PNG and exit (no window)")
    args = ap.parse_args()
    if not args.snapshot:
        print(f"Self-report viewer: {args.group}/{args.experiment}/{args.camera}, model {args.arm}\n"
              f"Other clips:  python -m scripts.data_visualization.self_viewer <group> <experiment> <camera>"
              f"  (--help for options)\n")
        print_controls()
        print("Loading ...", flush=True)
    t0 = time.monotonic()
    viewer = SelfViewer(args, load_config(args.config, parse_sets(args.set)))
    if args.snapshot:
        cv2.imwrite(args.snapshot, viewer.render())
        print(f"wrote {args.snapshot}")
        return
    print(f"Done: loaded in {time.monotonic() - t0:.0f} s. The viewer window is open "
          f"(press space to play, q or Esc to quit).", flush=True)
    viewer.run()


if __name__ == "__main__":
    main()
