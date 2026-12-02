"""DCS / OUC-CGE: contact sheets for manual inspection.

Picks N random decodable clips per level (fixed seed), takes 4 frames per clip (10/37/63/90 % of
its length) and writes one sheet per level: one row per clip, the clip id written on the first frame.
Usage: python scripts/dcs/ouc_cge_contact.py --root <OUC-CGE> --clips outputs/ouc_cge/data/clips.csv --out <dir> [--n 8 --seed 0]
       add --ids a,b,c to draw specific clips into sheet_custom.jpg
"""
import argparse
import csv
import os
import random

import cv2
import numpy as np

W, H = 400, 225


def frames(path, k=4):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out = []
    for q in np.linspace(0.1, 0.9, k):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(q * max(n - 1, 0)))
        ok, f = cap.read()
        out.append(cv2.resize(f, (W, H)) if ok else np.zeros((H, W, 3), np.uint8))
    cap.release()
    return out


def sheet(rows, root, dst):
    lines = []
    for r in rows:
        fr = frames(os.path.join(root, r["path"]))
        txt = f'{r["clip_id"]}  {r["split"]}  {float(r["duration_s"]):.1f}s'
        cv2.rectangle(fr[0], (0, 0), (W, 22), (0, 0, 0), -1)
        cv2.putText(fr[0], txt, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        lines.append(np.hstack(fr))
    cv2.imwrite(dst, np.vstack(lines), [cv2.IMWRITE_JPEG_QUALITY, 82])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids", default="")
    ap.add_argument("--name", default="sheet_custom.jpg")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with open(a.clips, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["readable"] == "True"]
    if a.ids:
        want = a.ids.split(",")
        by = {r["clip_id"]: r for r in rows}
        sheet([by[i] for i in want if i in by], a.root, os.path.join(a.out, a.name))
        return
    rng = random.Random(a.seed)
    for level in ["low", "mid", "high"]:
        pool = [r for r in rows if r["level"] == level]
        pick = rng.sample(pool, a.n)
        sheet(pick, a.root, os.path.join(a.out, f"sheet_{level}_seed{a.seed}.jpg"))
        print(level, [r["clip_id"] for r in pick])


if __name__ == "__main__":
    main()
