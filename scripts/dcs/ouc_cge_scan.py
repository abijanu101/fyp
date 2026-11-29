"""DCS / OUC-CGE: one pass over every clip; cheap per-clip numbers + a small middle frame.

Per clip (frames sampled at ~2 fps, resized to 160x90 grey for motion):
  motion_mean   mean absolute grey difference between consecutive samples (0-255 scale)
  motion_frac   mean fraction of pixels whose difference is > 15 ("how much of the picture moves")
  motion_max    largest single-step motion_mean
  bright        mean grey level
  sharp         variance of the Laplacian on the 640x360 middle frame (blur measure)
  sig_*         16x9 colour thumbnail of the middle frame (432 numbers), a "scene fingerprint"
Also saves the middle frame as a 320x180 JPEG (for contact sheets and clustering checks).

Usage:  python scripts/dcs/ouc_cge_scan.py --root <OUC-CGE dir> --clips outputs/ouc_cge/data/clips.csv --out <dir> [--workers 7]
"""
import argparse
import csv
import os
from multiprocessing import Pool

import cv2
import numpy as np

SAMPLE_FPS = 2.0


def scan(args):
    clip_id, path, out_dir = args
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return {"clip_id": clip_id, "ok": 0}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = max(1, int(round(fps / SAMPLE_FPS)))
    greys, mid_frame, i = [], None, 0
    mid_idx = n // 2 if n > 0 else 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0 or i == mid_idx:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if i % step == 0:
                g = cv2.cvtColor(cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                greys.append(g.astype(np.int16))
            if i == mid_idx or mid_frame is None:
                mid_frame = frame
        i += 1
    cap.release()
    if mid_frame is None or len(greys) < 2:
        return {"clip_id": clip_id, "ok": 0, "n_samples": len(greys)}
    diffs = [np.abs(greys[k + 1] - greys[k]) for k in range(len(greys) - 1)]
    mm = [float(d.mean()) for d in diffs]
    mf = [float((d > 15).mean()) for d in diffs]
    m640 = cv2.resize(mid_frame, (640, 360), interpolation=cv2.INTER_AREA)
    gray640 = cv2.cvtColor(m640, cv2.COLOR_BGR2GRAY)
    sig = cv2.resize(mid_frame, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1)
    cv2.imwrite(os.path.join(out_dir, "frames", clip_id + ".jpg"),
                cv2.resize(mid_frame, (320, 180), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    row = {"clip_id": clip_id, "ok": 1, "n_samples": len(greys),
           "motion_mean": float(np.mean(mm)), "motion_frac": float(np.mean(mf)),
           "motion_max": float(np.max(mm)), "bright": float(gray640.mean()),
           "sharp": float(cv2.Laplacian(gray640, cv2.CV_64F).var())}
    for k, v in enumerate(sig):
        row[f"sig_{k}"] = round(float(v), 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    with open(a.clips, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["readable"] == "True"]
    if a.limit:
        rows = rows[: a.limit]
    jobs = [(r["clip_id"], os.path.join(a.root, r["path"]), a.out) for r in rows]
    results = []
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(scan, jobs, chunksize=8)):
            results.append(res)
            if k % 250 == 0:
                print(f"{k}/{len(jobs)}", flush=True)
    keys = sorted({k for r in results for k in r}, key=lambda s: (s.startswith("sig_"), int(s[4:]) if s.startswith("sig_") else 0, s))
    with open(os.path.join(a.out, "scan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(results)
    print("done", len(results), "ok", sum(r.get("ok", 0) for r in results))


if __name__ == "__main__":
    main()
