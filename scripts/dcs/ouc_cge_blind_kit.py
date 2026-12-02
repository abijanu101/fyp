"""DCS / OUC-CGE: blind human spot-check kit, and its scoring.

make:   picks 20 clips per level (decodable, >= 4 s, fixed seed), copies them to <kit>/clips/ as
        clip_01.mp4 ... clip_60.mp4 in shuffled order, writes <kit>/rating_sheet.csv (blank 'rating'
        column) and keeps the answer key in <kit>/_key.csv (do not open it before rating).
score:  python ... score --kit <kit> --sheets rater1.csv rater2.csv
        -> agreement of each rater with the dataset label (accuracy, Cohen's kappa, confusion matrix)
           and between raters (Cohen's kappa). Ratings: low / mid / high (or 0/1/2).

Rubric to give raters (the paper's own words, shortened):
  low  = most of the group disengaged: eyes barely open, yawning, slumped
  mid  = leaning forward, often head resting on one hand, neutral faces
  high = leaning forward intently, taking notes, listening, positive emotions
Watch each clip once, rate the GROUP, do not go back.
"""
import argparse
import csv
import os
import random
import shutil

LEVELS = ["low", "mid", "high"]


def make(a):
    rows = [r for r in csv.DictReader(open(a.clips, encoding="utf-8")) if r["readable"] == "True" and float(r["duration_s"]) >= 4]
    rng = random.Random(a.seed)
    pick = []
    for lv in LEVELS:
        pick += rng.sample([r for r in rows if r["level"] == lv], a.per_level)
    rng.shuffle(pick)
    os.makedirs(os.path.join(a.kit, "clips"), exist_ok=True)
    with open(os.path.join(a.kit, "rating_sheet.csv"), "w", newline="") as f, \
         open(os.path.join(a.kit, "_key.csv"), "w", newline="") as k:
        w, wk = csv.writer(f), csv.writer(k)
        w.writerow(["item", "rating", "note"])
        wk.writerow(["item", "clip_id", "level", "split"])
        for i, r in enumerate(pick, 1):
            item = f"clip_{i:02d}"
            shutil.copy(os.path.join(a.root, r["path"]), os.path.join(a.kit, "clips", item + ".mp4"))
            w.writerow([item, "", ""])
            wk.writerow([item, r["clip_id"], r["level"], r["split"]])
    print("kit ready:", len(pick), "clips in", a.kit)


def read_sheet(p):
    m = {"0": "low", "1": "mid", "2": "high", "l": "low", "m": "mid", "h": "high", "medium": "mid"}
    out = {}
    for r in csv.DictReader(open(p, encoding="utf-8-sig")):
        v = r["rating"].strip().lower()
        v = m.get(v, v)
        if v in LEVELS:
            out[r["item"]] = v
    return out


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in LEVELS)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan"), po


def score(a):
    key = {r["item"]: r["level"] for r in csv.DictReader(open(os.path.join(a.kit, "_key.csv")))}
    sheets = {os.path.basename(p): read_sheet(p) for p in a.sheets}
    for name, s in sheets.items():
        items = [i for i in key if i in s]
        k, po = kappa([key[i] for i in items], [s[i] for i in items])
        print(f"\n{name}: {len(items)} rated | agreement with dataset label {po:.2f} | Cohen's kappa {k:.2f}")
        print("rows = dataset label, columns = this rater")
        print("        " + "  ".join(f"{l:>5}" for l in LEVELS))
        for t in LEVELS:
            print(f"{t:>6}  " + "  ".join(f"{sum(1 for i in items if key[i] == t and s[i] == p):5d}" for p in LEVELS))
    names = list(sheets)
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            A, B = sheets[names[x]], sheets[names[y]]
            items = [i for i in key if i in A and i in B]
            k, po = kappa([A[i] for i in items], [B[i] for i in items])
            print(f"\n{names[x]} vs {names[y]}: {len(items)} items, agreement {po:.2f}, kappa {k:.2f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--root", required=True)
    m.add_argument("--clips", required=True)
    m.add_argument("--kit", required=True)
    m.add_argument("--per-level", type=int, default=20)
    m.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("score")
    s.add_argument("--kit", required=True)
    s.add_argument("--sheets", nargs="+", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)


if __name__ == "__main__":
    main()
