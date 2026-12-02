"""DCS / DAiSEE: blind human check kit (engagement), and its scoring.

make:  10 clips per engagement level 0-3 (fixed seed, at most 2 clips per person per level), copied to
       <kit>/clips/clip_NN.avi in shuffled order; rating_sheet.csv (blank) and _key.csv (do not open).
score: python ... score --kit <kit> --sheets a.csv b.csv   (ratings 0, 1, 2 or 3)
Rubric: 0 = very low (not watching / clearly elsewhere), 1 = low, 2 = high, 3 = very high (fully absorbed).
"""
import argparse
import csv
import os
import random
import shutil

import numpy as np
import pandas as pd


def make(a):
    df = pd.read_csv(a.clips, dtype={"clip": str, "user": str})
    df = df[(df.readable == True) & df.Engagement.notna()]  # noqa: E712
    rng = random.Random(a.seed)
    pick = []
    for lv in range(4):
        g = df[df.Engagement == lv].sample(frac=1, random_state=a.seed)
        g = g.groupby("user").head(2)
        pick += g.head(a.per_level).to_dict("records")
    rng.shuffle(pick)
    os.makedirs(os.path.join(a.kit, "clips"), exist_ok=True)
    with open(os.path.join(a.kit, "rating_sheet.csv"), "w", newline="") as f, open(os.path.join(a.kit, "_key.csv"), "w", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "rating", "note"])
        wk.writerow(["item", "clip", "user", "split", "engagement"])
        for i, r in enumerate(pick, 1):
            item = f"clip_{i:02d}"
            shutil.copy(os.path.join(a.root, r["path"].replace("\\", os.sep)), os.path.join(a.kit, "clips", item + ".avi"))
            w.writerow([item, "", ""])
            wk.writerow([item, r["clip"], r["user"], r["split"], int(r["Engagement"])])
    print("kit:", len(pick))


def score(a):
    key = {r["item"]: int(r["engagement"]) for r in csv.DictReader(open(os.path.join(a.kit, "_key.csv")))}
    sheets = {}
    for p in a.sheets:
        s = {}
        for r in csv.DictReader(open(p, encoding="utf-8-sig")):
            v = r["rating"].strip()
            if v in {"0", "1", "2", "3"}:
                s[r["item"]] = int(v)
        sheets[os.path.basename(p)] = s

    def qwk(x, y):  # quadratic weighted kappa
        x, y = np.array(x), np.array(y)
        O = np.zeros((4, 4))
        for i, j in zip(x, y):
            O[i, j] += 1
        E = np.outer(O.sum(1), O.sum(0)) / O.sum()
        W = np.array([[(i - j) ** 2 for j in range(4)] for i in range(4)]) / 9
        return 1 - (W * O).sum() / (W * E).sum()

    for name, s in sheets.items():
        it = [i for i in key if i in s]
        x, y = [key[i] for i in it], [s[i] for i in it]
        print(f"\n{name}: {len(it)} rated | exact {np.mean(np.array(x) == np.array(y)):.2f} | "
              f"engaged-or-not {np.mean((np.array(x) >= 2) == (np.array(y) >= 2)):.2f} | weighted kappa {qwk(x, y):.2f}")
        print("rows = dataset label 0-3, columns = rater 0-3")
        for t in range(4):
            print(t, [sum(1 for i in it if key[i] == t and s[i] == p) for p in range(4)])
    n = list(sheets)
    for i in range(len(n)):
        for j in range(i + 1, len(n)):
            it = [k for k in key if k in sheets[n[i]] and k in sheets[n[j]]]
            print(f"\n{n[i]} vs {n[j]}: weighted kappa {qwk([sheets[n[i]][k] for k in it], [sheets[n[j]][k] for k in it]):.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--root", required=True)
    m.add_argument("--clips", required=True)
    m.add_argument("--kit", required=True)
    m.add_argument("--per-level", type=int, default=10)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--kit", required=True)
    s.add_argument("--sheets", nargs="+", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
