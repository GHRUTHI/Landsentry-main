"""
Collect every runs/*/eval_*.json into one table: mean +/- std over seeds.
Run names must follow <experiment>_s<seed>, e.g. loeo_wayanad_siam_raw_s0.

    python scripts/summarize_runs.py --runs_dir runs --out outputs/results_v2.csv

This is the ONLY way numbers should reach the paper: no hand-typed values.
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--out", default="outputs/results_v2.csv")
    a = ap.parse_args()
    groups = defaultdict(list)
    for p in sorted(glob.glob(os.path.join(a.runs_dir, "*", "eval_*.json"))):
        r = json.load(open(p))
        run = os.path.basename(os.path.dirname(p))
        exp = re.sub(r"_s\d+$", "", run)
        groups[(exp, r["test_name"])].append(r)
    rows = []
    for (exp, test), rs in sorted(groups.items()):
        row = {"experiment": exp, "test": test, "n_seeds": len(rs)}
        for k in ("f1", "iou", "precision", "recall"):
            v = np.array([r["pixel_at_threshold"][k] for r in rs])
            row[f"{k}_mean"] = round(float(v.mean()), 4)
            row[f"{k}_std"] = round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 4)
        d = np.array([r["objects_at_threshold"]["detection_rate"] for r in rs])
        fa = np.array([r["objects_at_threshold"]["false_alarm_objects_per_km2"] for r in rs])
        row["object_detection_rate_mean"] = round(float(d.mean()), 3)
        row["false_alarms_per_km2_mean"] = round(float(fa.mean()), 2)
        rows.append(row)
        print(f"{exp:45s} {test:15s} n={len(rs)}  F1 {row['f1_mean']:.3f} +/- {row['f1_std']:.3f}  "
              f"IoU {row['iou_mean']:.3f}  det {row['object_detection_rate_mean']:.2f}")
    if rows:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
