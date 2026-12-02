"""DCS / DAiSEE: contact sheets for manual inspection.

One sheet per engagement level (0-3) with N random clips (fixed seed), plus sheets for the clips
rated 3 on boredom, confusion and frustration. Each row = one clip, 4 frames (10/37/63/90 %),
header: clip, person, split, and all four labels (E B C F).
Usage: python scripts/dcs/daisee_contact.py --root <DAiSEE/DAiSEE> --clips <daisee clips.csv> --out <dir> [--n 8 --seed 0]
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

W, H = 320, 240


def row(path, header):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    tiles = []
    for q in (0.1, 0.37, 0.63, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(q * max(n - 1, 0)))
        ok, f = cap.read()
        tiles.append(cv2.resize(f, (W, H)) if ok else np.zeros((H, W, 3), np.uint8))
    cap.release()
    cv2.rectangle(tiles[0], (0, 0), (W, 18), (0, 0, 0), -1)
    cv2.putText(tiles[0], header, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .38, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack(tiles)


def sheet(df, root, dst):
    rows = []
    for _, r in df.iterrows():
        h = f'{r["clip"]} p{r.user} {r.split[:5]} E{int(r.Engagement)} B{int(r.Boredom)} C{int(r.Confusion)} F{int(r.Frustration)}'
        rows.append(row(os.path.join(root, r.path.replace("\\", os.sep)), h))
    cv2.imwrite(dst, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.clips, dtype={"clip": str, "user": str})
    df = df[(df.readable == True) & df.Engagement.notna()]  # noqa: E712
    for lv in range(4):
        s = df[df.Engagement == lv].sample(min(a.n, (df.Engagement == lv).sum()), random_state=a.seed)
        sheet(s, a.root, os.path.join(a.out, f"manual_engagement_{lv}.jpg"))
        print(lv, s["clip"].tolist(), flush=True)
    for col in ["Boredom", "Confusion", "Frustration"]:
        s = df[df[col] == 3].sample(min(6, (df[col] == 3).sum()), random_state=a.seed)
        sheet(s, a.root, os.path.join(a.out, f"manual_{col.lower()}_3.jpg"))
        print(col, s["clip"].tolist(), flush=True)


if __name__ == "__main__":
    main()
