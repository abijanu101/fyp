"""DCS / PAFE: manual-inspection figures from the pafe_scan.py frames.

strips:  for each listed participant, 2 'y' (focused) and 2 'n' (not focused) probes (fixed seed), frames at
         -15, -10, -5, -1 s before the ding and +2 s after it.
people:  one frame per participant (1 s before their first probe) to see settings and people.
Usage: python scripts/dcs/pafe_examples.py --data <pafe/data> --scan <scan dir> --fig <dir> --people p0,p1 [--all]
"""
import argparse
import os
import random

import cv2
import numpy as np

OFFS = [-15, -10, -5, -1, 2]


def answers(path):
    out, k = [], -1
    for line in open(path):
        f = line.strip().split(",")
        if len(f) >= 3 and f[2] == "sound":
            k += 1
        elif len(f) >= 4 and f[2] == "probe":
            out.append((k, f[3]))
    return out


def tile(path, text):
    im = cv2.imread(path)
    im = cv2.resize(im, (256, 192)) if im is not None else np.zeros((192, 256, 3), np.uint8)
    cv2.rectangle(im, (0, 0), (256, 16), (0, 0, 0), -1)
    cv2.putText(im, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scan", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--people", default="")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.fig, exist_ok=True)
    rng = random.Random(0)
    for p in [x for x in a.people.split(",") if x]:
        ans = answers(os.path.join(a.data, p, "probe_main_video.txt"))
        rows = []
        for lab in ["y", "n"]:
            ks = [k for k, v in ans if v == lab]
            for k in sorted(rng.sample(ks, min(2, len(ks)))):
                rows.append(np.hstack([tile(os.path.join(a.scan, "frames", p, f"{k:02d}_{o:+03d}.jpg"),
                                            f"{p} probe {k} ans={lab} {o:+d}s") for o in OFFS]))
        cv2.imwrite(os.path.join(a.fig, f"manual_{p}_focused_vs_not.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
        print("strip", p)
    if a.all:
        ps = sorted(os.listdir(a.data), key=lambda s: int(s[1:]))
        tiles = [tile(os.path.join(a.scan, "frames", p, "00_-01.jpg"), p) for p in ps]
        while len(tiles) % 5:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
        cv2.imwrite(os.path.join(a.fig, "manual_all_participants.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print("people sheet")


if __name__ == "__main__":
    main()
