"""DCS / PAFE: blind human check kit, and its scoring.

make:  picks 20 'y' (focused) and 20 'n' (not focused) probes, spread over participants who have at least
       3 'n' answers (fixed seed), cuts the 20 s of video BEFORE each ding (no audio) to <kit>/clips/clip_NN.mp4
       in shuffled order, writes rating_sheet.csv (blank) and _key.csv (do not open before rating).
       Needs ffmpeg on PATH.
score: python ... score --kit <kit> --sheets a.csv b.csv   (ratings: focused / not, or f / n, or y / n)
       -> agreement with the student's own answer, Cohen's kappa, and rater-vs-rater kappa.
Question to raters: "In the last seconds of this clip, was the student thinking about the lecture?"
"""
import argparse
import csv
import os
import random
import subprocess

import numpy as np


def probes(path):
    out, snd = [], None
    for line in open(path):
        f = line.strip().split(",")
        if len(f) >= 3 and f[2] == "sound":
            snd = float(f[1])
        elif len(f) >= 4 and f[2] == "probe" and snd is not None:
            out.append((snd, f[3]))
            snd = None
    return out


def make(a):
    rng = random.Random(a.seed)
    pool = {"y": [], "n": []}
    for p in sorted(os.listdir(a.data), key=lambda s: int(s[1:])):
        pr = probes(os.path.join(a.data, p, "probe_main_video.txt"))
        if sum(v == "n" for _, v in pr) < 3:
            continue
        for t, v in pr:
            if v in pool:
                pool[v].append((p, t, v))
    pick = rng.sample(pool["y"], a.per_class) + rng.sample(pool["n"], a.per_class)
    rng.shuffle(pick)
    os.makedirs(os.path.join(a.kit, "clips"), exist_ok=True)
    tl_cache = {}
    with open(os.path.join(a.kit, "rating_sheet.csv"), "w", newline="") as f, open(os.path.join(a.kit, "_key.csv"), "w", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "rating", "note"])
        wk.writerow(["item", "participant", "t_sound", "answer"])
        for i, (p, t, v) in enumerate(pick, 1):
            if p not in tl_cache:
                tl_cache[p] = np.array([float(x.split(",")[0]) for x in open(os.path.join(a.data, p, "video_timeline.txt")) if x.strip()])
            idx = int(np.searchsorted(tl_cache[p], t))
            start = max(0.0, idx / 30.0 - 20.0)
            item = f"clip_{i:02d}"
            dst = os.path.join(a.kit, "clips", item + ".mp4")
            if not (os.path.exists(dst) and os.path.getsize(dst) > 10000):
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-i", os.path.join(a.data, p, "recording.mp4"),
                                "-t", "20", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26", dst], check=True)
            w.writerow([item, "", ""])
            wk.writerow([item, p, f"{t:.3f}", v])
            print(item, flush=True)


def norm(v):
    v = v.strip().lower()
    return {"focused": "y", "f": "y", "y": "y", "yes": "y", "not": "n", "not focused": "n", "n": "n", "no": "n"}.get(v)


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in "yn")
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), po


def score(a):
    key = {r["item"]: r["answer"] for r in csv.DictReader(open(os.path.join(a.kit, "_key.csv")))}
    sheets = {}
    for p in a.sheets:
        sheets[os.path.basename(p)] = {r["item"]: norm(r["rating"]) for r in csv.DictReader(open(p, encoding="utf-8-sig")) if norm(r["rating"])}
    for name, s in sheets.items():
        items = [i for i in key if i in s]
        k, po = kappa([key[i] for i in items], [s[i] for i in items])
        hit_n = sum(1 for i in items if key[i] == "n" and s[i] == "n")
        print(f"{name}: {len(items)} rated | agreement with student {po:.2f} | kappa {k:.2f} | "
              f"caught {hit_n} of {sum(key[i] == 'n' for i in items)} 'not focused'")
    names = list(sheets)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            A, B = sheets[names[x]], sheets[names[y]]
            items = [i for i in key if i in A and i in B]
            k, po = kappa([A[i] for i in items], [B[i] for i in items])
            print(f"{names[x]} vs {names[y]}: agreement {po:.2f}, kappa {k:.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--data", required=True)
    m.add_argument("--kit", required=True)
    m.add_argument("--per-class", type=int, default=20)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--kit", required=True)
    s.add_argument("--sheets", nargs="+", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
