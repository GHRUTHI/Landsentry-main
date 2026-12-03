"""
Non-learned baseline: NDVI-drop change detection, threshold tuned on validation.

    python scripts/baseline_ndvi_threshold.py --val data/ml_v2/kodagu/validation \
        --test data/ml_v2/wayanad2024/test --out runs/baseline_ndvi/eval_wayanad.json

Score = pre_NDVI - post_NDVI (bigger drop = more likely landslide). The
threshold on that score is chosen to maximise F1 on --val only.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataset_v2 import load_split  # noqa: E402
from utils.metrics_v2 import (bootstrap_ci, counts, load_points_for, object_metrics,  # noqa: E402
                              per_unit_counts, point_report, scores)


def ndvi_drop(dirs):
    S, M = [], []
    for d in dirs:
        x, y, names = load_split(d)
        g = {n: i for i, n in enumerate(names)}
        nd = lambda r, n: (x[:, n] - x[:, r]) / (x[:, n] + x[:, r] + 1e-6)  # noqa: E731
        S.append(nd(g["pre_B4"], g["pre_B8"]) - nd(g["post_B4"], g["post_B8"]))
        M.append(y)
    return np.concatenate(S), np.concatenate(M)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sv, mv = ndvi_drop(a.val)
    grid = np.round(np.arange(0.02, 0.61, 0.01), 2)
    thr = max((scores(*counts(sv, mv, t))["f1"], float(t)) for t in grid)[1]
    st, mt = ndvi_drop(a.test)
    uc = per_unit_counts(st, mt, thr, list(range(len(mt))))
    test_name = os.path.basename(a.out)
    test_name = test_name[5:-5] if test_name.startswith("eval_") and test_name.endswith(".json") else test_name
    out = {"method": "NDVI drop threshold", "test_name": test_name, "val": a.val, "test": a.test, "threshold": thr,
           "pixel_at_threshold": scores(*counts(st, mt, thr)),
           "ci95_at_threshold": bootstrap_ci(uc), "objects_at_threshold": object_metrics(st, mt, thr)}
    pts = load_points_for(a.test)
    if pts:
        out["points"] = point_report(st, mt, pts, thr)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    p = out["pixel_at_threshold"]
    print(f"NDVI-drop baseline thr={thr}: F1 {p['f1']:.4f} IoU {p['iou']:.4f} P {p['precision']:.3f} R {p['recall']:.3f}")
    if pts:
        pr = out["points"]
        print(f"   points: detected {pr['at_threshold']['detection_rate']:.3f} at thr; "
              f"at 2% area {pr['at_2pct_area']['detection_rate']:.3f}; at 5% area {pr['at_5pct_area']['detection_rate']:.3f}")


if __name__ == "__main__":
    main()
