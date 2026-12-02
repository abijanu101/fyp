"""DCS / PUZZLED: example frames. For each of 4 videos: one moment everyone (student + 3 researchers)
calls OK, and one moment the STUDENT calls Challenged.
Usage: python scripts/dcs/puzzled_examples.py --videos <VIDEOS> --labels <LABELS> --fig <dir>
"""
import argparse
import glob
import os

import cv2
import numpy as np
import pandas as pd

T = 575


def series(L, ann):
    s = np.ones(T, int)
    for _, r in L[L.ann == ann].sort_values("t").iterrows():
        s[int(max(0, min(T - 1, round(r.t)))):] = int(r.label)
    return s


def grab_at(path, times):
    cap = cv2.VideoCapture(path)
    want, out = sorted(times), {}
    k = 0
    while k < len(want):
        ok = cap.grab()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if t >= want[k]:
            ok, f = cap.retrieve()
            out[want[k]] = f
            k += 1
    cap.release()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--fig", required=True)
    a = ap.parse_args()
    lab = pd.concat([pd.read_csv(f, header=None, names=["video", "ann", "t", "label"]) for f in glob.glob(os.path.join(a.labels, "*.csv"))])
    rows = []
    for vid in [163904405748, 163965258378, 164002054426, 164007913498]:
        L = lab[lab.video == vid]
        S = {k: series(L, k) for k in range(4)}
        all_ok = np.where((S[0] == 1) & (S[1] == 1) & (S[2] == 1) & (S[3] == 1))[0]
        ch = np.where(S[0] == 2)[0]
        if not len(all_ok) or not len(ch):
            continue
        t_ok, t_ch = float(all_ok[len(all_ok) // 2]), float(ch[len(ch) // 2])
        fr = grab_at(os.path.join(a.videos, f"{vid}.webm"), [t_ok, t_ch])
        tiles = []
        for t, tag in [(t_ok, "all four say OK"), (t_ch, "student says Challenged")]:
            im = cv2.resize(fr.get(t, np.zeros((720, 1280, 3), np.uint8)), (400, 225))
            rs = "/".join("OCLB"[S[k][int(t)] - 1] for k in range(1, 4))
            cv2.rectangle(im, (0, 0), (400, 20), (0, 0, 0), -1)
            cv2.putText(im, f"{vid} t={int(t)}s {tag} | researchers {rs}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        rows.append(np.hstack(tiles))
    os.makedirs(a.fig, exist_ok=True)
    cv2.imwrite(os.path.join(a.fig, "puzzled_ok_vs_challenged.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("ok", len(rows))


if __name__ == "__main__":
    main()
