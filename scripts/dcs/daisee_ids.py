"""DCS / DAiSEE: can one person hide under two IDs (and cross the person-independent split)?

For every person-ID folder: middle frame of up to 6 clips (evenly spread), 32x24 colour thumbnail,
averaged into one "look" vector (face + clothes + background). Then rank all ID pairs by distance and
draw the closest pairs side by side for a human to check. Thumbnails catch same room + same person;
the gallery is what decides, not the number.
Usage: python scripts/dcs/daisee_ids.py --root <DAiSEE/DataSet> --out <dir> --fig <dir> [--top 16]
"""
import argparse
import json
import os

import cv2
import numpy as np


def mid_frame(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n // 2))
    ok, f = cap.read()
    cap.release()
    return f if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", required=True)
    ap.add_argument("--top", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.fig, exist_ok=True)
    users = []
    for split in ["Train", "Validation", "Test"]:
        for u in sorted(os.listdir(os.path.join(a.root, split))):
            d = os.path.join(a.root, split, u)
            if not os.path.isdir(d):
                continue
            clips = sorted(c for c in os.listdir(d) if os.path.isdir(os.path.join(d, c)))
            pick = [clips[i] for i in np.linspace(0, len(clips) - 1, min(6, len(clips))).astype(int)] if clips else []
            vecs, show = [], None
            for c in pick:
                vids = [f for f in os.listdir(os.path.join(d, c)) if f.lower().endswith((".avi", ".mp4"))]
                if not vids:
                    continue
                f = mid_frame(os.path.join(d, c, vids[0]))
                if f is None:
                    continue
                vecs.append(cv2.resize(f, (32, 24), interpolation=cv2.INTER_AREA).astype(np.float32).reshape(-1) / 255)
                if show is None:
                    show = cv2.resize(f, (240, 180))
            if vecs:
                users.append({"user": u, "split": split, "n_clips": len(clips), "vec": np.mean(vecs, 0), "img": show})
    V = np.stack([u["vec"] for u in users])
    D = np.sqrt(((V[:, None] - V[None]) ** 2).mean(-1))
    iu = np.triu_indices(len(users), 1)
    order = np.argsort(D[iu])
    pairs = [(int(iu[0][k]), int(iu[1][k]), float(D[iu][k])) for k in order]
    rand_med = float(np.median(D[iu]))
    out = {"n_ids": len(users), "median_distance_all_pairs": rand_med, "closest_pairs": []}
    rows = []
    for i, j, d in pairs[: a.top]:
        A, B = users[i], users[j]
        out["closest_pairs"].append({"a": A["user"], "a_split": A["split"], "b": B["user"], "b_split": B["split"],
                                     "distance": d, "cross_split": A["split"] != B["split"]})
        ims = []
        for U in (A, B):
            im = U["img"].copy()
            cv2.rectangle(im, (0, 0), (240, 18), (0, 0, 0), -1)
            cv2.putText(im, f'{U["user"]} {U["split"]}', (3, 13), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 1, cv2.LINE_AA)
            ims.append(im)
        rows.append(np.hstack(ims))
    while len(rows) % 2:
        rows.append(np.zeros_like(rows[0]))
    grid = np.vstack([np.hstack([rows[k], np.full((180, 8, 3), 255, np.uint8), rows[k + 1]]) for k in range(0, len(rows), 2)])
    cv2.imwrite(os.path.join(a.fig, "daisee_closest_id_pairs.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    with open(os.path.join(a.out, "daisee_ids.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
