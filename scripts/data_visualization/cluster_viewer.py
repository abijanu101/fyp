"""Clustering viewer: play a session with experiment 10's class-relative groups drawn on it.

    python -m scripts.data_visualization.cluster_viewer group_01 experiment_03 context_cam_01
    python -m scripts.data_visualization.cluster_viewer group_02 experiment_05 context_cam_02 --space sync:rf.total
    python -m scripts.data_visualization.cluster_viewer group_01 experiment_03 context_cam_01 --start 60 --snapshot out.png

Reads only cached results, as the output viewer does: the frame pass (`tracks/<hash>/<session>.npz`)
and the feature pass (`features/<hash>/<session>.csv` and `.tracks.csv`, from `run_pipeline
extract`), under the config given (default experiment 10's). Every window of the session's grid is
clustered once at start-up with experiment 10's functions and settings (src/cfmu/classrel.py, the
values in docs/experiments/10_clustering_settings.json), so scrubbing is instant:

  desc        agglomerative clustering (Ward) of the visible students' window descriptors, each
              standardised per track over the session (TrackStandardiser, SD floor 0.25), cut at
              --tau-desc (2.0); descriptors: experiment 10's subset (<out>/descriptor_subset.json),
              else every trk.* column (--set-name)
  hdb         HDBSCAN on the same descriptors (min cluster size --hdb-min, 3); grey = noise, "fits
              no group of classmates"
  sync:<ch>   synchrony space: average linkage on 1 - r of one per-frame channel (rf.total,
              kg.speed, hp.yaw, scb.write, ...), over the --context-s (24 s) ending with the
              window, pairs sharing at least --min-common-share of its frames, cut at --tau-sync (0.7)
Windows with fewer than 4 visible students are not clustered (experiment 10's rule).

What you see
  video     every kept track in this frame, coloured by its group in the current window. A colour
            follows a group from window to window (matched by shared members), so a stable group
            keeps its colour; white = alone (a singleton or HDBSCAN noise); thin grey = tracked but
            not visible enough in this window (aggregation.min_coverage), or dropped by the
            tracklet filter (`d`). Label: track id, group letter, and with `l` the linked student
            (SID) and the experts' mean rating in force (E) and the self-report (S)
  header    space and settings, window, visible students, groups, largest group's share,
            singletons; for desc also chaos and fragmentation, for sync the mean pairwise r
  timeline  green = largest group's share, orange = groups per student (n_clusters / n); below,
            one row per student (track id): its group's colour in every window, white = alone,
            dark = not visible. Click to seek

This is a development tool: identities and ratings exist only here and in training.

Mouse     click the timeline to seek
Keys      space play/pause      left/right  -/+1 frame     , .  -/+5 s     [ ]  -/+30 s
          + -   playback speed  m / n  next / previous space      l  labels and SIDs
          d  dropped tracks     q / Esc quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from scripts.clustering.common import (SD_FLOOR, TrackStandardiser, available_channels, descriptor_sets,
                                       full_tracks, load_session, series_matrix)
from scripts.run_pipeline import parse_sets, session_stem
from src.aggregation import frames_in
from src.cfmu.classrel import (MIN_CLUSTER_N, MIN_COMMON, agglomerative_labels, cluster_features,
                               correlation_distance, hdbscan_labels, pairwise_corr)
from src.core.config import load_config
from src.core.types import SessionKey, Window
from src.datasets import DipserIndex
from src.ingestion import ZipFrameSource

FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER_H, PLOT_H, LEFT, ROW_H = 64, 80, 44, 4
KEY_LEFT, KEY_RIGHT = (2424832, 65361), (2555904, 65363)   # Windows, X11
WIN = "Clustering viewer"
ALONE = (235, 235, 235)
HIDDEN = (40, 40, 40)
# well-separated BGR colours for groups; white is kept for "alone"
PALETTE = [(60, 76, 231), (113, 204, 46), (219, 152, 52), (15, 196, 241), (182, 89, 155), (34, 126, 230),
           (160, 160, 22), (133, 160, 255), (80, 127, 255), (200, 200, 120), (96, 48, 176), (0, 140, 90)]
EXP10_CHANNELS = ["rf.total", "scb.read", "scb.write", "scb.m0.obj", "scb.hand_raising", "kg.speed",
                  "hp.head_height", "hp.ear_asym", "hp.yaw", "hp.face_conf"]


def stable_colours(groups: list[dict[int, int]]) -> list[dict[int, int]]:
    """Per window {tid: group id} -> per window {tid: colour index, or -1 alone}. A group takes the
    colour of the previous window's group it shares most members with (greedily, largest groups
    first), else the free colour unused for longest; groups of one are 'alone'."""
    out, prev = [], {}
    last_used = np.full(len(PALETTE), -1)
    for wi, g in enumerate(groups):
        members: dict[int, list[int]] = {}
        for tid, c in g.items():
            members.setdefault(c, []).append(tid)
        col, taken = {}, set()
        for c, tids in sorted(members.items(), key=lambda kv: -len(kv[1])):
            if c < 0 or len(tids) < 2:
                continue
            votes: dict[int, int] = {}
            for tid in tids:
                k = prev.get(tid, -1)
                if k >= 0 and k not in taken:
                    votes[k] = votes.get(k, 0) + 1
            if votes:
                k = max(votes, key=lambda x: (votes[x], -x))
            else:
                free = [k for k in range(len(PALETTE)) if k not in taken]
                k = min(free, key=lambda x: last_used[x]) if free else len(taken) % len(PALETTE)
            taken.add(k)
            last_used[k] = wi
            col[c] = k
        cur = {tid: col.get(c, -1) for tid, c in g.items()}
        out.append(cur)
        prev = {tid: k for tid, k in cur.items() if k >= 0} or prev
    return out


def letter(k: int) -> str:
    return "-" if k < 0 else chr(ord("A") + k)


class ClusterViewer:
    def __init__(self, args, cfg: dict):
        self.key = SessionKey(args.group, args.experiment, args.camera)
        stem = session_stem(self.key)
        try:
            self.sd = load_session(cfg, stem)
        except FileNotFoundError as e:
            raise SystemExit(f"{self.key} is not extracted under this config ({e}). Run:\n  python -m "
                             f"scripts.run_pipeline extract --reuse --session {self.key} [same --set values]")
        index = DipserIndex.from_config(cfg)
        self.source = ZipFrameSource(index.frames_zip(self.key))
        self.t = self.source.timestamps
        sd = self.sd
        self.length = float(cfg["window"]["length_s"])
        self.t0w = np.array([w.t_start for w in sd.windows])
        self.t1w = np.array([w.t_end for w in sd.windows])
        self.mid = (self.t0w + self.t1w) / 2

        # boxes per frame: every kept tracklet observation
        self.boxes: dict[int, list[tuple[int, np.ndarray]]] = {}
        for tr in sd.tracklets:
            for x, b in zip(tr.t, tr.xyxy):
                i = int(np.searchsorted(self.t, x - 1e-6))
                if i < len(self.t) and abs(self.t[i] - x) < 1e-4:
                    self.boxes.setdefault(i, []).append((int(tr.tid), b))
        self.dropped = self._dropped_boxes(cfg) if args.dropped else {}

        # descriptor columns: experiment 10's subset if the run folder has it, else a named set
        sets = descriptor_sets(list(sd.tracks.columns), Path(args.out))
        name = args.set_name or ("subset" if "subset" in sets else "all")
        if name not in sets:
            raise SystemExit(f"descriptor set {name!r} not available; have {sorted(sets)}")
        self.cols = sets[name]
        missing = [c for c in self._wanted_subset(Path(args.out), name) if c not in self.cols]
        if missing:
            print(f"note: {len(missing)} descriptors of the subset are not in this cache: {', '.join(missing)}")
        self.set_name = name
        self.p = {"tau_desc": args.tau_desc, "tau_sync": args.tau_sync, "hdb_min": args.hdb_min,
                  "context_s": args.context_s, "min_common_share": args.min_common_share}
        have = available_channels(sd)
        chans = args.channels or [c for c in EXP10_CHANNELS if c in have]
        self.spaces = ["desc", "hdb"] + [f"sync:{c}" for c in chans if c in have]
        if args.space not in self.spaces:
            raise SystemExit(f"--space {args.space!r} not available; choose from {', '.join(self.spaces)}")
        t_start = time.monotonic()
        self.result = {s: self._cluster_space(s) for s in self.spaces}
        self.colours = {s: stable_colours(r["groups"]) for s, r in self.result.items()}
        print(f"{self.key}: {len(sd.windows)} windows, {len(sd.tracklets)} kept tracklets, {len(self.cols)} "
              f"descriptors ({name}); clustered {len(self.spaces)} spaces in {time.monotonic() - t_start:.1f} s")
        self.space_i = self.spaces.index(args.space)

        # labels and identities (development only)
        self.sid, self.ratings = {}, {}
        if args.labels:
            self._load_labels(cfg, index)
        self.show_labels, self.show_dropped = bool(self.sid), bool(self.dropped)
        self.tids = sorted({int(t) for g in self.result["desc"]["groups"] for t in g} |
                           {int(tr.tid) for tr in sd.tracklets})
        self.img_cache: tuple[int | None, np.ndarray | None] = (None, None)
        self.scale = args.scale
        h, w_ = self.frame_image(0).shape[:2]
        self.vw, self.vh = int(w_ * self.scale), int(h * self.scale)
        self.plot_w = self.vw - LEFT - 10
        self.idx = min(int(np.searchsorted(self.t, self.t[0] + args.start)), len(self.t) - 1)
        self.playing, self.speed = False, 1.0
        self._restart_clock()

    # -- clustering, once per window and space
    @staticmethod
    def _wanted_subset(out: Path, name: str) -> list[str]:
        import json
        p = out / "descriptor_subset.json"
        if name != "subset" or not p.exists():
            return []
        return json.loads(p.read_text(encoding="utf-8"))["subset"]

    def _cluster_space(self, space: str) -> dict:
        sd, p = self.sd, self.p
        std = TrackStandardiser(sd.tracks, self.cols, floor=SD_FLOOR) if space in ("desc", "hdb") else None
        groups, stats = [], []
        for wi, w in enumerate(sd.windows):
            tracks = sd.visible(w)
            tids = [int(tr.tid) for tr in tracks]
            st = {"n": len(tids)}
            if len(tids) < MIN_CLUSTER_N:
                groups.append({t: -1 for t in tids})
                stats.append(st)
                continue
            if std is not None:
                rows = sd.tracks[sd.tracks["window"] == wi]
                Xg = (np.full((0, len(self.cols)), np.nan) if rows.empty else
                      std.transform(rows))
                lookup = {int(t): Xg[i] for i, t in enumerate(rows["tid"].to_numpy())} if not rows.empty else {}
                X = np.array([lookup.get(t, np.full(len(self.cols), np.nan)) for t in tids], float)
                if space == "desc":
                    lab = agglomerative_labels(p["tau_desc"], X=X)
                    _, wd = cluster_features(lab, X=X)
                    st.update(chaos=wd["chaos"], fragmentation=wd["fragmentation"])
                else:
                    lab, _ = hdbscan_labels(X=X, min_cluster_size=p["hdb_min"])
                    _, wd = cluster_features(lab, X=X)
                    st.update(noise=wd["noise_share"])
            else:
                ch = space.split(":", 1)[1]
                ctx = Window(w.t_end - max(p["context_s"], w.t_end - w.t_start), w.t_end)
                S = series_matrix(sd, ctx, full_tracks(sd, tids), ch)
                n_frames = len(frames_in(sd.frame_t, ctx))
                C = pairwise_corr(S, max(MIN_COMMON, int(np.ceil(p["min_common_share"] * n_frames))))
                D = correlation_distance(C)
                lab = agglomerative_labels(p["tau_sync"], D=D)
                _, wd = cluster_features(lab, D=D)
                with np.errstate(all="ignore"):
                    st.update(mean_r=float(np.nanmean(C)) if np.isfinite(C).any() else np.nan)
            ids, counts = np.unique(lab[lab >= 0], return_counts=True) if (lab >= 0).any() else (np.zeros(0), np.zeros(0))
            st.update(groups=int((counts >= 2).sum()), alone=int(len(tids) - counts[counts >= 2].sum()),
                      largest=wd["largest_share"], per=wd["n_clusters"])
            groups.append({t: int(c) for t, c in zip(tids, lab)})
            stats.append(st)
        return {"groups": groups, "stats": stats}

    def _dropped_boxes(self, cfg: dict) -> dict[int, list[np.ndarray]]:
        """Observations the tracklet filter removed (thin grey), from the raw frame pass."""
        from scripts.run_pipeline import tracks_dir
        from src.core.store import load_track
        st = load_track(tracks_dir(cfg) / f"{self.sd.stem}.npz")
        kept = {(int(tr.tid), round(float(x), 6)) for tr in self.sd.tracklets for x in tr.t}
        out: dict[int, list[np.ndarray]] = {}
        for tr in st.tracklets:
            for x, b in zip(tr.t, tr.xyxy):
                if (int(tr.tid), round(float(x), 6)) in kept:
                    continue
                i = int(np.searchsorted(self.t, x - 1e-6))
                if i < len(self.t) and abs(self.t[i] - x) < 1e-4:
                    out.setdefault(i, []).append(b)
        self._raw_tracklets = st.tracklets
        return out

    def _load_labels(self, cfg: dict, index) -> None:
        from scripts.run_pipeline import tracks_dir
        from src.core.store import load_track
        from src.labels.attention import SELF_LABELER
        from src.labels.session import _students_and_labeler
        from src.tracking import associate_sids

        raw = getattr(self, "_raw_tracklets", None) or load_track(tracks_dir(cfg) / f"{self.sd.stem}.npz").tracklets
        a = cfg["association"]
        self.sid = associate_sids(raw, index.annotations(self.key), a["min_iou"], a["min_match_share"],
                                  a.get("method", "per_frame"))
        students, _ = _students_and_labeler(index, self.key, cfg["labels"])
        self.ratings = students
        self.self_name = SELF_LABELER

    def rating_text(self, sid: str, t: float) -> str:
        tracks = self.ratings.get(sid, {})
        ex = [tr.at(t) for name, tr in tracks.items() if name != self.self_name]
        ex = [v for v in ex if np.isfinite(v)]
        sf = tracks.get(self.self_name)
        s = sf.at(t) if sf is not None else np.nan
        return (f" E{np.mean(ex):.1f}" if ex else " E-") + (f" S{s:.0f}" if np.isfinite(s) else " S-")

    # -- data
    @property
    def space(self) -> str:
        return self.spaces[self.space_i]

    def frame_image(self, i: int) -> np.ndarray:
        if self.img_cache[0] != i:
            f = self.source.read(i)
            self.img_cache = (i, f.image if f is not None else np.zeros((720, 1280, 3), np.uint8))
        return self.img_cache[1]

    def near(self, table: dict, i: int) -> list:
        """Entries of frame i, or of the most recent analysed frame up to 3 back (stride > 1)."""
        for j in range(i, max(i - 4, -1), -1):
            if j in table:
                return table[j]
        return []

    def window_at(self, t: float) -> int | None:
        """The window containing t whose centre is nearest (windows overlap by 50%)."""
        inside = np.flatnonzero((self.t0w <= t) & (t < self.t1w))
        return int(inside[np.argmin(np.abs(self.mid[inside] - t))]) if len(inside) else None

    # -- rendering
    def render(self) -> np.ndarray:
        t = float(self.t[self.idx])
        wi = self.window_at(t)
        img = cv2.resize(self.frame_image(self.idx), (self.vw, self.vh), interpolation=cv2.INTER_AREA)
        s = self.scale
        if self.show_dropped:
            for b in self.near(self.dropped, self.idx):
                cv2.rectangle(img, (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s)), (110, 110, 110), 1)
        groups = self.result[self.space]["groups"][wi] if wi is not None else {}
        cols = self.colours[self.space][wi] if wi is not None else {}
        for tid, b in self.near(self.boxes, self.idx):
            p1, p2 = (int(b[0] * s), int(b[1] * s)), (int(b[2] * s), int(b[3] * s))
            if tid not in groups:                       # tracked, but not visible enough in this window
                cv2.rectangle(img, p1, p2, (150, 150, 150), 1)
                continue
            k = cols.get(tid, -1)
            col = PALETTE[k] if k >= 0 else ALONE
            cv2.rectangle(img, p1, p2, col, 3 if k >= 0 else 2)
            text = f"{tid} {letter(k)}"
            sid = self.sid.get(tid)
            if self.show_labels and sid:
                text += f" {sid.replace('subject_', 'S')}" + self.rating_text(sid, t)
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.42, 1)
            cv2.rectangle(img, (p1[0], p1[1] - th - 6), (p1[0] + tw + 6, p1[1]), col, -1)
            cv2.putText(img, text, (p1[0] + 3, p1[1] - 4), FONT, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        return np.vstack([self.header(t, wi), img, self.timeline(wi)])

    def settings_text(self) -> str:
        if self.space == "desc":
            return f"agglomerative (Ward) on {len(self.cols)} descriptors ({self.set_name}), tau {self.p['tau_desc']:g}"
        if self.space == "hdb":
            return f"HDBSCAN on {len(self.cols)} descriptors ({self.set_name}), min size {self.p['hdb_min']}"
        return (f"synchrony of {self.space[5:]} over {self.p['context_s']:g} s, average linkage on 1 - r, "
                f"tau {self.p['tau_sync']:g}")

    def header(self, t: float, wi: int | None) -> np.ndarray:
        img = np.full((HEADER_H, self.vw, 3), 30, np.uint8)
        line1 = (f"{self.key}  +{t - self.t[0]:.1f}s  frame {self.idx + 1}/{len(self.t)}  "
                 f"{'PLAY' if self.playing else 'PAUSE'} x{self.speed:g}   "
                 f"[l] labels {'on' if self.show_labels else 'off'}  [d] dropped {'on' if self.show_dropped else 'off'}")
        cv2.putText(img, line1, (8, 18), FONT, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
        line_s = f"[m/n] space {self.space_i + 1}/{len(self.spaces)}: {self.settings_text()}"
        cv2.putText(img, line_s, (8, 38), FONT, 0.42, (230, 210, 150), 1, cv2.LINE_AA)
        if wi is None:
            line2 = "no window here (session edge)"
        else:
            st = self.result[self.space]["stats"][wi]
            if "groups" not in st:
                line2 = f"window {wi + 1}/{len(self.mid)}  {st['n']} visible students: too few to cluster (< {MIN_CLUSTER_N})"
            else:
                g_ = st["groups"]
                line2 = (f"window {wi + 1}/{len(self.mid)}  {st['n']} visible  |  {g_} group{'' if g_ == 1 else 's'}, "
                         f"{st['alone']} alone, largest group {st['largest']:.0%} of the class")
                if self.space == "desc":
                    line2 += f"  |  chaos {st['chaos']:.2f}  fragmentation {st['fragmentation']:.2f}"
                elif self.space == "hdb":
                    line2 += f"  |  noise {st['noise']:.0%}"
                else:
                    r = st.get("mean_r", np.nan)
                    line2 += f"  |  mean pairwise r {r:+.2f}" if np.isfinite(r) else "  |  mean pairwise r -"
        cv2.putText(img, line2, (8, 58), FONT, 0.42, (200, 230, 200), 1, cv2.LINE_AA)
        return img

    def x_of(self, t: float) -> int:
        return LEFT + int((t - self.t[0]) / max(self.t[-1] - self.t[0], 1e-9) * self.plot_w)

    def timeline(self, wi: int | None) -> np.ndarray:
        rows_h = ROW_H * len(self.tids)
        img = np.full((PLOT_H + rows_h + 26, self.vw, 3), 22, np.uint8)
        y_of = lambda v: 6 + int((1 - v) * (PLOT_H - 12))
        if wi is not None:
            cv2.rectangle(img, (self.x_of(self.t0w[wi]), 4), (self.x_of(self.t1w[wi]), PLOT_H - 4), (55, 55, 55), -1)
        for v in (0, 0.5, 1):
            cv2.putText(img, f"{v:g}", (8, y_of(v) + 4), FONT, 0.35, (150, 150, 150), 1, cv2.LINE_AA)
            cv2.line(img, (LEFT, y_of(v)), (LEFT + self.plot_w, y_of(v)), (45, 45, 45), 1)
        stats = self.result[self.space]["stats"]
        xs = np.array([self.x_of(m) for m in self.mid])
        for key, col in (("largest", (90, 200, 90)), ("per", (40, 150, 240))):
            v = np.array([s.get(key, np.nan) for s in stats], float)
            ok = np.isfinite(v)
            if ok.sum() > 1:
                for seg in np.split(np.flatnonzero(ok), np.flatnonzero(np.diff(np.flatnonzero(ok)) > 1) + 1):
                    if len(seg) > 1:
                        pts = np.stack([xs[seg], [y_of(x) for x in v[seg]]], 1).astype(np.int32)
                        cv2.polylines(img, [pts], False, col, 2, cv2.LINE_AA)
        # membership raster: one row per track, its group's colour per window
        y0 = PLOT_H
        half = (self.mid[1] - self.mid[0]) / 2 if len(self.mid) > 1 else self.length / 2
        cols = self.colours[self.space]
        groups = self.result[self.space]["groups"]
        for r, tid in enumerate(self.tids):
            y = y0 + r * ROW_H
            for i in range(len(self.mid)):
                if tid not in groups[i]:
                    c = HIDDEN
                else:
                    k = cols[i].get(tid, -1)
                    c = PALETTE[k] if k >= 0 else ALONE
                cv2.rectangle(img, (self.x_of(self.mid[i] - half), y), (self.x_of(self.mid[i] + half), y + ROW_H - 2), c, -1)
        cv2.putText(img, "tracks", (4, y0 + min(rows_h, 12)), FONT, 0.32, (200, 200, 200), 1, cv2.LINE_AA)
        legend = ("green: largest group's share   orange: groups per student   rows: each track's group per window "
                  "(white alone, dark not visible)")
        cv2.putText(img, legend, (LEFT, y0 + rows_h + 16), FONT, 0.35, (200, 200, 200), 1, cv2.LINE_AA)
        x = self.x_of(float(self.t[self.idx]))
        cv2.line(img, (x, 2), (x, y0 + rows_h), (255, 255, 255), 1)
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
            elif key in (ord("m"), ord("n")):
                self.space_i = (self.space_i + (1 if key == ord("m") else -1)) % len(self.spaces)
            elif key == ord("l") and self.sid:
                self.show_labels = not self.show_labels
            elif key == ord("d") and self.dropped:
                self.show_dropped = not self.show_dropped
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
                    help="experiment 10's run folder, for its descriptor subset")
    ap.add_argument("--space", default="desc", help="desc, hdb or sync:<channel> (switch with m / n)")
    ap.add_argument("--channels", nargs="*", default=None, help="synchrony channels (default: experiment 10's)")
    ap.add_argument("--set-name", default=None, help="descriptor set (default: subset if available, else all)")
    ap.add_argument("--tau-desc", type=float, default=2.0)
    ap.add_argument("--tau-sync", type=float, default=0.7)
    ap.add_argument("--hdb-min", type=int, default=3)
    ap.add_argument("--context-s", type=float, default=24.0)
    ap.add_argument("--min-common-share", type=float, default=0.5)
    ap.add_argument("--no-labels", dest="labels", action="store_false", help="skip the SIDs and ratings")
    ap.add_argument("--no-dropped", dest="dropped", action="store_false", help="skip the dropped tracks")
    ap.add_argument("--start", type=float, default=0.0, help="start this many seconds into the session")
    ap.add_argument("--scale", type=float, default=0.75, help="video display scale")
    ap.add_argument("--snapshot", help="render the frame at --start to this PNG and exit (no window)")
    args = ap.parse_args()
    viewer = ClusterViewer(args, load_config(args.config, parse_sets(args.set)))
    if args.snapshot:
        cv2.imwrite(args.snapshot, viewer.render())
        print(f"wrote {args.snapshot}")
        return
    print_controls()
    viewer.run()


if __name__ == "__main__":
    main()
