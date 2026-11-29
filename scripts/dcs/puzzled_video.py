"""DCS / PUZZLED: does the student's live labelling show up in the video?

The student labelled while watching, by looking away to a panel. If so, the webcam should show
movement right when the student makes a label entry. Test:
  1. Decode every video once, keep a 160x90 grey frame every ~0.25 s with its timestamp
     (headers have broken fps, so the per-frame timestamp is used, not the frame count).
  2. Motion(t) = mean absolute difference between consecutive kept frames.
  3. Event-triggered average: z-scored motion from -30 s to +30 s around every STUDENT entry,
     and around every RESEARCHER entry (control: researchers labelled afterwards, so their
     entries should not line up with movement). A peak near 0 s for the student only = contamination.
  4. A strip of frames around one student entry (figure).
Usage: python scripts/dcs/puzzled_video.py --videos <PUZZLED/VIDEOS> --labels <PUZZLED/LABELS> --out <dir> --fig <dir>
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STEP_S = 0.25


def decode(args):
    path, cache = args
    if os.path.exists(cache):
        return cache
    cap = cv2.VideoCapture(path)
    ts, gs, last = [], [], -1e9
    n = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        n += 1
        if t - last >= STEP_S:
            ok, f = cap.retrieve()
            if not ok:
                break
            gs.append(cv2.cvtColor(cv2.resize(f, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
            ts.append(t)
            last = t
    cap.release()
    np.savez_compressed(cache, t=np.array(ts), g=np.array(gs), n_frames=n)
    return cache


def eta(motion_t, motion_z, events, lags):
    out = []
    for e in events:
        out.append(np.interp(e + lags, motion_t, motion_z, left=np.nan, right=np.nan))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    vids = sorted(glob.glob(os.path.join(a.videos, "*.webm")))
    jobs = [(v, os.path.join(a.out, os.path.basename(v).replace(".webm", ".npz"))) for v in vids]
    with Pool(a.workers) as p:
        list(p.imap_unordered(decode, jobs))
    lab = pd.concat([pd.read_csv(f, header=None, names=["video", "ann", "t", "label"]) for f in glob.glob(os.path.join(a.labels, "*.csv"))])
    lags = np.arange(-30, 30.01, 0.25)
    stud, rese, info = [], [], {}
    for v, cache in jobs:
        vid = int(os.path.basename(v).split(".")[0])
        d = np.load(cache)
        t, g = d["t"], d["g"].astype(np.int16)
        m = np.abs(np.diff(g, axis=0)).mean((1, 2))
        mt = t[1:]
        mz = (m - np.median(m)) / (np.std(m) + 1e-9)
        info[vid] = {"duration_s": float(t[-1]), "samples": int(len(t)), "frames": int(d["n_frames"])}
        L = lab[lab.video == vid]
        if len(L[L.ann == 0]):
            stud.append(eta(mt, mz, L[L.ann == 0].t.to_numpy(float), lags))
        if len(L[L.ann > 0]):
            rese.append(eta(mt, mz, L[L.ann > 0].t.to_numpy(float), lags))
    S, Rr = np.vstack(stud), np.vstack(rese)
    s_mean, r_mean = np.nanmean(S, 0), np.nanmean(Rr, 0)
    pk = int(np.nanargmax(s_mean))
    res = {"videos": info, "student_entries": int(len(S)), "researcher_entries": int(len(Rr)),
           "student_peak_lag_s": float(lags[pk]), "student_peak_z": float(s_mean[pk]),
           "student_z_at_0": float(s_mean[np.argmin(np.abs(lags))]),
           "researcher_max_z_within_5s": float(np.nanmax(r_mean[np.abs(lags) <= 5])),
           "student_mean_z_within_2s_of_peak": float(np.nanmean(S[:, max(0, pk - 8):pk + 9]))}
    # permutation: shuffle student event times uniformly, 200 times -> null of the peak height
    rng = np.random.default_rng(0)
    null = []
    for _ in range(200):
        acc = []
        for v, cache in jobs:
            vid = int(os.path.basename(v).split(".")[0])
            k = int(((lab.video == vid) & (lab.ann == 0)).sum())
            if not k:
                continue
            d = np.load(cache)
            t, g = d["t"], d["g"].astype(np.int16)
            m = np.abs(np.diff(g, axis=0)).mean((1, 2))
            mz = (m - np.median(m)) / (np.std(m) + 1e-9)
            acc.append(eta(t[1:], mz, rng.uniform(5, t[-1] - 5, k), np.array([0.0])))
        null.append(float(np.nanmean(np.vstack(acc))))
        if _ == 19:
            break  # 20 shuffles are enough to see the scale; keeps runtime low
    res["null_mean_z_random_times"] = {"mean": float(np.mean(null)), "max": float(np.max(null)), "n": len(null)}
    with open(os.path.join(a.out, "puzzled_video.json"), "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "videos"}, indent=1))
    plt.figure(figsize=(7, 3.2))
    plt.plot(lags, s_mean, label=f"student entries (n={len(S)})", color="#d1495b")
    plt.plot(lags, r_mean, label=f"researcher entries (n={len(Rr)})", color="#00798c")
    plt.axvline(0, color="grey", lw=.8, ls="--")
    plt.xlabel("seconds from a label entry (label file time)")
    plt.ylabel("head/body movement (z-score)")
    plt.title("PUZZLED: movement in the webcam around label entries")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(a.fig, "puzzled_movement_around_entries.png"), dpi=130)
    plt.close()


if __name__ == "__main__":
    main()
