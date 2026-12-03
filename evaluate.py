"""
LandSentry v2 evaluation. Uses the normalisation stats and decision threshold
stored in the checkpoint (both fixed on the TRAINING/VALIDATION data only),
and writes one JSON per (run, test set) so every table cell is traceable.

    python evaluate.py --run runs/siam_kodagu_s0 --test data/ml_v2/kodagu/test --name kodagu_test
    python evaluate.py --run runs/loeo_wayanad_siam_s0 --test data/ml_v2/wayanad2024/test --name wayanad

Outputs runs/<run>/eval_<name>.json with pixel metrics at the tuned threshold
and at 0.5, bootstrap 95% CIs (over spatial blocks when available, else
patches), and object-level detection rates.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.dataset_v2 import LandslideDatasetV2
from train import build_model, predict
from utils.metrics_v2 import (bootstrap_ci, counts, load_points_for, object_metrics, per_unit_counts,
                              point_report, scores)


def spatial_units(test_dirs):
    units = []
    for d in test_dirs:
        p = os.path.join(d, "patches.json")
        meta = json.load(open(p)) if os.path.exists(p) else None
        n = len(np.load(os.path.join(d, "masks.npy"), mmap_mode="r"))
        for i in range(n):
            if meta and "block" in meta[i]:
                units.append(f"{d}|b{meta[i]['block'][0]}_{meta[i]['block'][1]}")
            else:
                units.append(f"{d}|p{i}")
    return units


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="runs/<run_name> (contains best.pt)")
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(os.path.join(args.run, "best.pt"), map_location=device, weights_only=False)
    cfg = ckpt["config"]
    if "threshold" not in ckpt:
        raise SystemExit("checkpoint has no tuned threshold; re-run train.py to completion")
    ds = LandslideDatasetV2(args.test, stats=ckpt["stats"], use_ndvi=not cfg["no_ndvi"])
    if ds.channel_labels != cfg["channel_labels"]:
        raise SystemExit(f"test channels {ds.channel_labels} != training channels {cfg['channel_labels']}")
    model = build_model(cfg["model"], cfg["in_channels"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    probs, masks = predict(model, DataLoader(ds, batch_size=args.batch_size), device)

    thr = ckpt["threshold"]
    units = spatial_units(args.test)
    uc = per_unit_counts(probs, masks, thr, units)
    out = {
        "run": args.run, "test": args.test, "test_name": args.name,
        "model": cfg["model"], "loss": cfg["loss"], "seed": cfg["seed"], "train": cfg["train"],
        "threshold": thr, "patches": len(ds), "spatial_units": len(uc),
        "pixel_at_threshold": scores(*counts(probs, masks, thr)),
        "pixel_at_0.5": scores(*counts(probs, masks, 0.5)),
        "ci95_at_threshold": bootstrap_ci(uc, n_boot=args.n_boot),
        "objects_at_threshold": object_metrics(probs, masks, thr),
        "positive_fraction": ds.positive_fraction(),
    }
    pts = load_points_for(args.test)
    if pts:  # point-labelled test area: detection rate is the meaningful metric
        out["points"] = point_report(probs, masks, pts, thr)
    path = os.path.join(args.run, f"eval_{args.name}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    p = out["pixel_at_threshold"]
    ci = out["ci95_at_threshold"]["f1"]
    print(f"{args.run} -> {args.name}: F1 {p['f1']:.4f} [{ci[0]:.3f}, {ci[1]:.3f}]  IoU {p['iou']:.4f}  "
          f"P {p['precision']:.3f}  R {p['recall']:.3f}  thr {thr}  "
          f"objects detected {out['objects_at_threshold']['detection_rate']:.2f}")
    if pts:
        pr = out["points"]
        print(f"   points: detected {pr['at_threshold']['detection_rate']:.3f} at thr "
              f"(alarm area {pr['at_threshold']['alarm_area_fraction']:.3f}); "
              f"at 2% area {pr['at_2pct_area']['detection_rate']:.3f}; at 5% area {pr['at_5pct_area']['detection_rate']:.3f}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
