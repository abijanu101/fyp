"""DCS / PAFE: one pass over each participant's face video.

Time mapping: recording.mp4 is constant 30 fps with as many frames as video_timeline.txt has lines,
so decoded frame i (from its own timestamp, i = round(ms * 30 / 1000)) happened at Unix time timeline[i].
(OpenCV may skip repeated frames, which is why the frame's timestamp is used, not a counter.)

Per participant, writes <out>/<p>.npz with, every ~0.5 s:
  t (Unix time), motion (mean abs grey difference vs previous sample, 160x120), bright (mean grey)
and saves a 320x240 JPEG once per second from 20 s before to 5 s after every probe "ding":
  <out>/frames/<p>/<probe#>_<offset>.jpg   (offset -20 ... +5)
Usage: python scripts/dcs/pafe_scan.py --data <pafe/data> --out <dir> [--workers 4]
"""
import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np

FPS = 30.0


def read_probes(path):
    sounds, probes = [], []
    for line in open(path):
        f = line.strip().split(",")
        if len(f) >= 3 and f[2] == "sound":
            sounds.append(float(f[1]))
        elif len(f) >= 4 and f[2] == "probe":
            probes.append((float(f[1]), f[3]))
    return sounds, probes


def run(args):
    p, data, out = args
    d = os.path.join(data, p)
    dst = os.path.join(out, p + ".npz")
    if os.path.exists(dst):
        return p
    tl = np.array([float(x.split(",")[0]) for x in open(os.path.join(d, "video_timeline.txt")) if x.strip()])
    sounds, _ = read_probes(os.path.join(d, "probe_main_video.txt"))
    want = {}  # frame index -> (probe#, offset)
    for k, s in enumerate(sounds):
        for off in range(-20, 6):
            i = int(np.searchsorted(tl, s + off))
            if 0 <= i < len(tl):
                want[i] = (k, off)
    fdir = os.path.join(out, "frames", p)
    os.makedirs(fdir, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(d, "recording.mp4"))
    ts, mo, br, prev, last_i = [], [], [], None, -10**9
    want_sorted = sorted(want)
    wptr = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        i = int(round(cap.get(cv2.CAP_PROP_POS_MSEC) * FPS / 1000.0))
        i = min(max(i, 0), len(tl) - 1)
        need_sample = i - last_i >= 15
        while wptr < len(want_sorted) and want_sorted[wptr] < i:
            wptr += 1
        need_frame = wptr < len(want_sorted) and want_sorted[wptr] == i
        if not (need_sample or need_frame):
            continue
        ok, f = cap.retrieve()
        if not ok:
            break
        if need_frame:
            k, off = want[i]
            cv2.imwrite(os.path.join(fdir, f"{k:02d}_{off:+03d}.jpg"), cv2.resize(f, (320, 240)), [cv2.IMWRITE_JPEG_QUALITY, 85])
            wptr += 1
        if need_sample:
            g = cv2.cvtColor(cv2.resize(f, (160, 120), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
            ts.append(tl[i])
            mo.append(float(np.abs(g - prev).mean()) if prev is not None else np.nan)
            br.append(float(g.mean()))
            prev, last_i = g, i
    cap.release()
    np.savez_compressed(dst, t=np.array(ts), motion=np.array(mo), bright=np.array(br))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ps = sorted(os.listdir(a.data), key=lambda s: int(s[1:]))
    with Pool(a.workers) as pool:
        for p in pool.imap_unordered(run, [(p, a.data, a.out) for p in ps]):
            print("done", p, flush=True)


if __name__ == "__main__":
    main()
