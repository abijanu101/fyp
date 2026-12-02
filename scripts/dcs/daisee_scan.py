"""DCS / DAiSEE: one pass over every clip (same measurements as ouc_cge_scan.py).

Reads the audit table (classroom_attention_fyp/dcs/outputs/daisee/clips.csv: clip, user, split, path, readable)
and writes <out>/scan.csv + <out>/frames/<clip>.jpg (middle frame 320x240 is fine; the scan keeps 320x180).
Usage: python scripts/dcs/daisee_scan.py --root <DAiSEE/DAiSEE> --clips <daisee clips.csv> --out <dir> [--workers 6]
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(__file__))
from ouc_cge_scan import scan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.clips, encoding="utf-8")) if r["readable"] == "True"]
    jobs = [(r["clip"], os.path.join(a.root, r["path"].replace("\\", os.sep)), a.out) for r in rows]
    res = []
    with Pool(a.workers) as p:
        for k, r in enumerate(p.imap_unordered(scan, jobs, chunksize=16)):
            res.append(r)
            if k % 500 == 0:
                print(k, len(jobs), flush=True)
    keys = sorted({k for r in res for k in r}, key=lambda s: (s.startswith("sig_"), int(s[4:]) if s.startswith("sig_") else 0, s))
    with open(os.path.join(a.out, "scan.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(res)
    print("done", len(res))


if __name__ == "__main__":
    main()
