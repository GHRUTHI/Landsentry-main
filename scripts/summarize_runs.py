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
        # baseline JSONs have no "test_name": derive it from eval_<name>.json
        test = r.get("test_name") or os.path.basename(p)[len("eval_"):-len(".json")]
        groups[(exp, test)].append(r)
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
        if all("points" in r for r in rs):
            for key in ("at_threshold", "at_2pct_area", "at_5pct_area"):
                v = np.array([r["points"][key]["detection_rate"] for r in rs])
                row[f"points_{key}_mean"] = round(float(v.mean()), 3)
                row[f"points_{key}_std"] = round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 3)
        rows.append(row)
        extra = (f"  points@5%area {row['points_at_5pct_area_mean']:.3f} +/- {row['points_at_5pct_area_std']:.3f}"
                 if "points_at_5pct_area_mean" in row else "")
        print(f"{exp:45s} {test:15s} n={len(rs)}  F1 {row['f1_mean']:.3f} +/- {row['f1_std']:.3f}  "
              f"IoU {row['iou_mean']:.3f}  det {row['object_detection_rate_mean']:.2f}{extra}")
    if rows:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        fields = []
        for r in rows:
            fields += [k for k in r if k not in fields]
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
