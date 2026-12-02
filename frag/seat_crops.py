#!/usr/bin/env python
"""Build the Thesis frame dataset from the FYP's DIPSER classroom cameras and manual seat boxes.

The Thesis notebooks expect one row per student frame with an ``image_path`` (a picture of that
student), an ``attention`` target and ``subject_experiment_id`` / ``subject_id`` / ``time_sec``.
The original Thesis used DIPSER's per-student face images; the FYP's copy of DIPSER has only the
classroom (context) cameras, plus one static seat box per student and camera that we annotated
(``abi_labels``). This script crops each student's seat box out of the classroom frames, one frame
per second, and attaches the attention target from the subject label files.

Input (the FYP layout, ``--dipser-root`` = ``<fyp>/data/DIPSER``)::

    abi_labels/group_XX/experiment_YY.json             {camera: {subject_NN: {x, y, w, h}}}
    DIPSEER/group_XX/experiment_YY/context_cam_ZZ.zip  images/HH_MM_SS_ffffff.png
    DIPSEER/group_XX/experiment_YY/subjects/subject_NN.zip  labels/<labeler>.json

Output (``--output-dir``, default ``outputs/frag/data``)::

    fyp_seat_crops/<group>/<experiment>/<camera>/<subject>/<frame stem>.<ext>
    fyp_seat_crops.parquet          one row per crop (the Thesis dataset contract, no demographics)
    fyp_seat_crops_manifest.json    scope, settings, counts and every skipped subject with a reason

Target: as in the Thesis (src/preprocessing/dipser_dataset.py), the mean over the non-self
labelers of each labeler's last rating at or before the frame time; a labeler who has not rated
yet does not count. Ratings outside 1-5 are ignored (DIPSER has at least one attention "7").
Labels and frames share one wall clock (the FYP pipeline uses offset 0).

Demographics (age, gender, race) are deliberately not read.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image

SELF_LABELER = "self_labeling"
VALID_ATTENTION = frozenset(range(1, 6))
DEFAULT_GROUPS = ["group_01", "group_02", "group_03"]
DEFAULT_EXPERIMENTS = [f"experiment_{i:02d}" for i in range(1, 7)]
DEFAULT_CAMERAS = ["context_cam_01", "context_cam_02", "context_cam_03"]
MIN_CROP_SIDE = 16  # pixels; a clipped box smaller than this is unusable

_CLOCK = re.compile(r"(\d{1,2})[_:](\d{2})[_:](\d{2})[_:](\d+)")


# ----------------------------------------------------------------------------- clock and labels


def parse_clock(text: str) -> float:
    """Seconds since midnight from '10_56_17_164720' (frames) or '10:56:17:027710' (labels)."""
    match = _CLOCK.fullmatch(text.strip())
    if not match:
        raise ValueError(f"Not a HH?MM?SS?frac timestamp: {text!r}")
    hours, minutes, seconds, frac = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(frac) / 10 ** len(frac)


def attention_track(events: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """One labeler's events -> (times, values) of a step function, sorted by time.

    Only events with an attention value in 1-5 count. Events at the same instant keep file order,
    so the later one wins (value_at uses the last index at a tied time)."""
    points = []
    for order, event in enumerate(events):
        raw = str(event.get("attention", "")).strip()
        if not raw:
            continue
        try:
            value = int(float(raw))
        except ValueError:
            continue
        if value not in VALID_ATTENTION or float(raw) != value:
            continue
        points.append((parse_clock(str(event["datetime"])), order, float(value)))
    points.sort()
    times = np.array([p[0] for p in points], dtype=float)
    values = np.array([p[2] for p in points], dtype=float)
    return times, values


def value_at(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Value in force at each query time; NaN before the first rating."""
    query = np.asarray(query, dtype=float)
    out = np.full(query.shape, np.nan)
    if len(times) == 0:
        return out
    idx = np.searchsorted(times, query, side="right") - 1
    ok = idx >= 0
    out[ok] = values[idx[ok]]
    return out


def labeler_mean(labels: dict[str, list[dict]], query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean attention over the non-self labelers at each query time, and how many counted."""
    query = np.asarray(query, dtype=float)
    columns = [value_at(*attention_track(events), query)
               for name, events in sorted(labels.items()) if name != SELF_LABELER]
    if not columns:
        return np.full(query.shape, np.nan), np.zeros(query.shape, dtype=int)
    stacked = np.vstack(columns)
    counted = np.sum(~np.isnan(stacked), axis=0)
    total = np.nansum(stacked, axis=0)
    mean = np.where(counted > 0, total / np.maximum(counted, 1), np.nan)
    return mean, counted.astype(int)


def read_subject_labels(subject_zip: Path) -> dict[str, list[dict]]:
    """{labeler name: event list} from labels/*.json inside a subject ZIP."""
    out = {}
    with zipfile.ZipFile(subject_zip) as zf:
        for member in sorted(zf.namelist()):
            path = PurePosixPath(member)
            if path.parent.name == "labels" and path.suffix.lower() == ".json":
                out[path.stem] = json.loads(zf.read(member))
    return out


# ----------------------------------------------------------------------------- frames and boxes


def list_frames(zf: zipfile.ZipFile) -> tuple[pd.DataFrame, int]:
    """PNG frames in a camera ZIP as a frame (member, t), sorted by t; plus unparsable count."""
    rows, bad = [], 0
    for member in zf.namelist():
        path = PurePosixPath(member)
        if path.suffix.lower() != ".png":
            continue
        try:
            rows.append((member, parse_clock(path.stem)))
        except ValueError:
            bad += 1
    frames = pd.DataFrame(rows, columns=["member", "t"])
    frames = frames.sort_values(["t", "member"], kind="mergesort").reset_index(drop=True)
    return frames, bad


def one_frame_per_second(frames: pd.DataFrame) -> pd.DataFrame:
    """First frame of each whole second since the camera's first frame (adds ``time_sec``).

    Seconds with no frame are simply absent; the training script marks them as missing input."""
    if frames.empty:
        return frames.assign(time_sec=pd.Series(dtype=int))
    t0 = float(frames["t"].min())
    out = frames.copy()
    # The small epsilon keeps a frame stamped exactly on a second boundary in that second
    # despite float error in (t - t0).
    out["time_sec"] = np.floor(out["t"] - t0 + 1e-6).astype(int)
    return out.drop_duplicates("time_sec", keep="first").reset_index(drop=True)


def clip_box(box: dict, width: int, height: int, margin: float = 0.0):
    """Annotated {x, y, w, h} -> integer (x0, y0, x1, y1) inside the frame, or None if too small.

    ``margin`` grows the box by that fraction of its width/height on every side."""
    x, y, w, h = (float(box[k]) for k in ("x", "y", "w", "h"))
    if w <= 0 or h <= 0:
        return None
    x0, y0 = x - margin * w, y - margin * h
    x1, y1 = x + w + margin * w, y + h + margin * h
    x0, y0 = int(round(max(0.0, x0))), int(round(max(0.0, y0)))
    x1, y1 = int(round(min(float(width), x1))), int(round(min(float(height), y1)))
    if x1 - x0 < MIN_CROP_SIDE or y1 - y0 < MIN_CROP_SIDE:
        return None
    return x0, y0, x1, y1


def choose_cameras(boxes: dict[str, dict[str, dict]], cameras: list[str], mode: str) -> dict[str, list[str]]:
    """{subject: [camera, ...]} among ``cameras`` (those on disk and in scope) that box the subject.

    mode 'largest': the one camera with the biggest annotated box (ties: lowest camera name), so a
    student is not repeated as near-duplicate sequences. mode 'all': every camera that boxes them."""
    if mode not in {"largest", "all"}:
        raise ValueError(f"Unknown camera mode {mode!r}")
    per_subject: dict[str, list[tuple[float, str]]] = {}
    for camera in sorted(cameras):
        for subject, box in boxes.get(camera, {}).items():
            area = float(box["w"]) * float(box["h"])
            if area > 0:
                per_subject.setdefault(subject, []).append((area, camera))
    chosen = {}
    for subject, options in sorted(per_subject.items()):
        if mode == "all":
            chosen[subject] = [camera for _, camera in options]
        else:
            best_area = max(area for area, _ in options)
            chosen[subject] = [min(camera for area, camera in options if area == best_area)]
    return chosen


# ----------------------------------------------------------------------------- one camera session


def read_frame(zf: zipfile.ZipFile, member: str) -> Image.Image | None:
    """The frame as RGB, or None if it cannot be decoded: DIPSER contains empty (0-byte) PNGs
    (see src/ingestion/source.py), and a damaged one would stop the whole run."""
    try:
        data = zf.read(member)
        if not data:
            return None
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGB")
    except (OSError, ValueError, zipfile.BadZipFile):   # PIL's UnidentifiedImageError is an OSError
        return None


def process_camera(job: dict) -> dict:
    """Crop every chosen subject from one camera ZIP; return rows and per-subject problems."""
    zip_path = Path(job["zip_path"])
    crop_root = Path(job["crop_root"])
    ext = job["image_format"]
    rows, problems = [], []
    with zipfile.ZipFile(zip_path) as zf:
        frames, bad = list_frames(zf)
        selected = one_frame_per_second(frames)
        if selected.empty:
            return {"rows": [], "problems": [{"camera_zip": str(zip_path), "reason": "no frames"}],
                    "frames_total": 0, "frames_selected": 0, "unparsable_frames": bad}

        first = next((im for im in (read_frame(zf, m) for m in selected["member"]) if im is not None), None)
        if first is None:
            return {"rows": [], "problems": [{"camera_zip": str(zip_path), "reason": "no readable frame"}],
                    "frames_total": int(len(frames)), "frames_selected": int(len(selected)),
                    "unparsable_frames": bad}
        size = first.size

        subjects = {}
        for subject, box in job["subjects"].items():
            xyxy = clip_box(box, size[0], size[1], job["margin"])
            if xyxy is None:
                problems.append({"group": job["group"], "experiment": job["experiment"],
                                 "camera": job["camera"], "subject": subject,
                                 "reason": f"box {box} is outside the {size[0]}x{size[1]} frame or too small"})
                continue
            attention, n_labelers = labeler_mean(job["labels"][subject], selected["t"].to_numpy())
            out_dir = crop_root / job["group"] / job["experiment"] / job["camera"] / subject
            out_dir.mkdir(parents=True, exist_ok=True)
            subjects[subject] = (xyxy, out_dir, attention, n_labelers)

        for i, frame in selected.iterrows():
            stem = PurePosixPath(frame["member"]).stem
            out_paths = {s: out_dir / f"{stem}.{ext}" for s, (_, out_dir, _, _) in subjects.items()}
            to_write = [s for s, p in out_paths.items() if not (job["skip_existing"] and p.is_file())]
            if to_write:
                image = read_frame(zf, frame["member"])
                if image is None:
                    problems.append({"camera_zip": str(zip_path), "frame": frame["member"],
                                     "reason": "frame cannot be decoded (empty or damaged image); frame skipped"})
                    continue
                if image.size != size:
                    problems.append({"camera_zip": str(zip_path), "frame": frame["member"],
                                     "reason": f"frame size {image.size} differs from {size}; frame skipped"})
                    continue
                for subject in to_write:
                    image.crop(subjects[subject][0]).save(out_paths[subject])
            for subject, (xyxy, out_dir, attention, n_labelers) in subjects.items():
                out_path = out_paths[subject]
                rows.append({
                    "group": job["group"],
                    "experiment": job["experiment"],
                    "camera": job["camera"],
                    "subject": subject,
                    "subject_id": f"{job['group']}_{subject}",
                    "subject_experiment_id": job["sequence_ids"][subject],
                    "time": float(frame["t"]),
                    "time_sec": int(frame["time_sec"]),
                    "frame_member": frame["member"],
                    "image_path": out_path.as_posix(),
                    "crop_x0": xyxy[0], "crop_y0": xyxy[1], "crop_x1": xyxy[2], "crop_y1": xyxy[3],
                    "attention": float(attention[i]),
                    "n_labelers": int(n_labelers[i]),
                })
    return {"rows": rows, "problems": problems, "frames_total": int(len(frames)),
            "frames_selected": int(len(selected)), "unparsable_frames": bad}


# ----------------------------------------------------------------------------- planning


def plan_jobs(args) -> tuple[list[dict], list[dict]]:
    """One job per camera ZIP that has at least one chosen subject; plus skipped subjects."""
    root = Path(args.dipser_root)
    jobs, skipped = [], []
    for group in args.groups:
        for experiment in args.experiments:
            ann_path = root / "abi_labels" / group / f"{experiment}.json"
            session_dir = root / "DIPSEER" / group / experiment
            if not ann_path.is_file():
                skipped.append({"group": group, "experiment": experiment, "reason": "no abi_labels file"})
                continue
            if not session_dir.is_dir():
                skipped.append({"group": group, "experiment": experiment, "reason": "session not downloaded"})
                continue
            boxes = json.loads(ann_path.read_text(encoding="utf-8"))
            on_disk = [c for c in args.cameras if (session_dir / f"{c}.zip").is_file()]
            for camera in args.cameras:
                if camera not in on_disk:
                    skipped.append({"group": group, "experiment": experiment, "camera": camera,
                                    "reason": "camera ZIP not on disk"})
            chosen = choose_cameras(boxes, on_disk, args.camera_mode)

            labels, by_camera = {}, {}
            for subject, cameras in chosen.items():
                subject_zip = session_dir / "subjects" / f"{subject}.zip"
                if not subject_zip.is_file():
                    skipped.append({"group": group, "experiment": experiment, "subject": subject,
                                    "reason": "no subject ZIP (no labels)"})
                    continue
                subject_labels = read_subject_labels(subject_zip)
                if not any(name != SELF_LABELER for name in subject_labels):
                    skipped.append({"group": group, "experiment": experiment, "subject": subject,
                                    "reason": "no non-self labeler files"})
                    continue
                labels[subject] = subject_labels
                for camera in cameras:
                    by_camera.setdefault(camera, []).append(subject)

            for camera, subjects in sorted(by_camera.items()):
                if args.camera_mode == "all":
                    sequence_ids = {s: f"{group}_{experiment}_{camera}_{s}" for s in subjects}
                else:
                    sequence_ids = {s: f"{group}_{experiment}_{s}" for s in subjects}
                jobs.append({
                    "group": group, "experiment": experiment, "camera": camera,
                    "zip_path": str(session_dir / f"{camera}.zip"),
                    "crop_root": str(Path(args.output_dir) / "fyp_seat_crops"),
                    "subjects": {s: boxes[camera][s] for s in subjects},
                    "labels": {s: labels[s] for s in subjects},
                    "sequence_ids": sequence_ids,
                    "image_format": args.image_format,
                    "margin": args.margin,
                    "skip_existing": args.skip_existing,
                })
    return jobs, skipped


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dipser-root", type=Path, default=Path("data/DIPSER"),
                        help="The DIPSER folder (contains abi_labels/ and DIPSEER/); default data/DIPSER.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/frag/data"))
    parser.add_argument("--groups", nargs="+", default=DEFAULT_GROUPS)
    parser.add_argument("--experiments", nargs="+", default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--cameras", nargs="+", default=DEFAULT_CAMERAS)
    parser.add_argument("--camera-mode", choices=["largest", "all"], default="largest",
                        help="largest: one camera per student (default); all: one sequence per camera.")
    parser.add_argument("--margin", type=float, default=0.0,
                        help="Grow each seat box by this fraction on every side (default 0).")
    parser.add_argument("--image-format", choices=["png", "jpg"], default="png")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-existing", action="store_true",
                        help="Reuse crops already on disk (rows are still rebuilt).")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    started = time.time()
    jobs, skipped = plan_jobs(args)
    if not jobs:
        print("Nothing to do: no camera ZIP with annotated, labelled subjects in scope.", file=sys.stderr)
        for item in skipped:
            print("  skipped:", item, file=sys.stderr)
        return 1
    print(f"{len(jobs)} camera sessions to crop ({sum(len(j['subjects']) for j in jobs)} subject sequences)")

    results = []
    if args.num_workers > 1:
        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            for job, result in zip(jobs, pool.map(process_camera, jobs)):
                print(f"  done {job['group']}/{job['experiment']}/{job['camera']}: {len(result['rows'])} crops")
                results.append(result)
    else:
        for job in jobs:
            result = process_camera(job)
            print(f"  done {job['group']}/{job['experiment']}/{job['camera']}: {len(result['rows'])} crops")
            results.append(result)

    rows = [row for result in results for row in result["rows"]]
    problems = skipped + [p for result in results for p in result["problems"]]
    df = pd.DataFrame(rows)
    if df.empty:
        print("No crops were produced.", file=sys.stderr)
        return 1
    df = df.sort_values(["subject_experiment_id", "time_sec"]).reset_index(drop=True)
    if df.duplicated(["subject_experiment_id", "time_sec"]).any():
        raise RuntimeError("Duplicate (subject_experiment_id, time_sec) rows; check the camera mode.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / "fyp_seat_crops.parquet"
    df.to_parquet(out_path, index=False)

    labelled = df["attention"].notna()
    manifest = {
        "script": "frag/seat_crops.py",
        "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "dataset_path": out_path.as_posix(),
        "rows": int(len(df)),
        "rows_with_target": int(labelled.sum()),
        "sequences": int(df["subject_experiment_id"].nunique()),
        "subjects": int(df["subject_id"].nunique()),
        "camera_sessions": len(jobs),
        "frames_total": int(sum(r["frames_total"] for r in results)),
        "frames_selected": int(sum(r["frames_selected"] for r in results)),
        "unparsable_frames": int(sum(r["unparsable_frames"] for r in results)),
        "per_group": df.groupby("group").agg(sequences=("subject_experiment_id", "nunique"),
                                             subjects=("subject_id", "nunique"),
                                             rows=("image_path", "size")).reset_index().to_dict("records"),
        "target": {
            "mean": float(df.loc[labelled, "attention"].mean()) if labelled.any() else None,
            "histogram_rounded": {str(k): int(v) for k, v in
                                  df.loc[labelled, "attention"].round().value_counts().sort_index().items()},
            "labelers_counted": {str(k): int(v) for k, v in df["n_labelers"].value_counts().sort_index().items()},
        },
        "skipped": problems,
        "seconds": round(time.time() - started, 1),
    }
    manifest_path = args.output_dir / "fyp_seat_crops_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote {out_path} ({len(df)} rows, {labelled.sum()} with a target, "
          f"{manifest['sequences']} sequences, {manifest['subjects']} subjects)")
    print(f"Manifest: {manifest_path} ({len(problems)} skipped items)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
