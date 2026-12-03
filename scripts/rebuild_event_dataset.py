"""
Build a v2 ML dataset for ONE event from a pre/post raster pair and an
INDEPENDENT reference polygon file (never from thresholds of the same imagery).

Replaces the v1 Wayanad pipeline, which had four problems:
  * labels = NDVI-loss threshold of the input images (circular),
  * that NDVI used Blue as Red (band 0 of a B2,B3,B4,B8 export),
  * images were raw DN while Kodagu was reflectance,
  * 64-px patches at stride 32 were split randomly (train/test overlap).

Usage (Wayanad, existing export, provisional NRSC-traced reference):
    python scripts/rebuild_event_dataset.py \
        --event wayanad2024 \
        --pre data/processed/wayanad_event/pre.tif \
        --post data/processed/wayanad_event/post.tif \
        --src_bands B2,B3,B4,B8 \
        --reference data/reference/wayanad_reference_provisional.geojson \
        --mode test_only

--mode test_only   : the whole event is one held-out test set (leave-one-event-out)
--mode blocked     : spatial-block train/validation/test split inside the event
Optional --extra name=path.tif adds co-registered layers (e.g. the harmonic
anomaly from scripts/gee_export_event.py) as extra channels after post.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from utils.raster_io import (IGNORE_INDEX, is_point_file, load_points, load_polygons,  # noqa: E402
                             rasterize_points, rasterize_polygons, read_raster, tile_array)
from scripts.rebuild_kodagu_dataset import assign_splits, M_PER_DEG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--pre", required=True)
    ap.add_argument("--post", required=True)
    ap.add_argument("--src_bands", required=True, help="band names in file order, e.g. B2,B3,B4,B8")
    ap.add_argument("--reference", required=True, help="GeoJSON of reference landslide polygons")
    ap.add_argument("--extra", action="append", default=[], help="name=path.tif, appended as channels")
    ap.add_argument("--also_valid", action="append", default=[],
                    help="other rasters on the same grid that must also be valid (keeps patches and splits "
                         "identical across input variants, e.g. the other pre-image candidates)")
    ap.add_argument("--dn_scale", type=float, default=10000.0, help="divide pre/post by this (1 if already reflectance)")
    ap.add_argument("--mode", choices=["test_only", "blocked"], default="test_only")
    ap.add_argument("--patch", type=int, default=config.PATCH_SIZE)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--fractions", default="0.7,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_root", default="data/ml_v2")
    args = ap.parse_args()

    src = args.src_bands.split(",")
    missing = [b for b in config.CANONICAL_BANDS if b not in src]
    if missing:
        raise SystemExit(f"source lacks canonical bands {missing}")
    reorder = [src.index(b) for b in config.CANONICAL_BANDS]

    pre, post = read_raster(args.pre), read_raster(args.post)
    if pre.data.shape != post.data.shape or not np.allclose([pre.x0, pre.y0], [post.x0, post.y0]):
        raise SystemExit("pre and post are not on the same grid")
    if pre.data.shape[0] != len(src):
        raise SystemExit(f"{args.pre} has {pre.data.shape[0]} bands but --src_bands lists {len(src)}")

    def scale(a):
        return np.clip(a, 0, args.dn_scale) / args.dn_scale

    layers = [scale(pre.data[reorder]), scale(post.data[reorder])]
    names = [f"pre_{b}" for b in config.CANONICAL_BANDS] + [f"post_{b}" for b in config.CANONICAL_BANDS]
    for spec in args.extra:
        nm, path = spec.split("=", 1)
        ex = read_raster(path)
        if ex.data.shape[1:] != pre.data.shape[1:]:
            raise SystemExit(f"--extra {nm} is not on the pre/post grid")
        layers.append(ex.data)
        names += [f"{nm}_{i}" for i in range(ex.data.shape[0])]
    img = np.concatenate(layers, 0).astype(np.float32)

    valid = np.all(np.isfinite(img), 0) & (pre.data[reorder].max(0) > 0) & (post.data[reorder].max(0) > 0)
    for path in args.also_valid:
        other = read_raster(path)
        if other.data.shape[1:] != pre.data.shape[1:]:
            raise SystemExit(f"--also_valid {path} is not on the pre/post grid")
        valid &= np.all(np.isfinite(other.data), 0) & (other.data.max(0) > 0)
    img[:, ~valid] = 0
    h, w = valid.shape
    points = None
    if is_point_file(args.reference):
        points = load_points(args.reference)
        lab, ign = rasterize_points(points, pre.x0, pre.y0, pre.px, pre.py, h, w)
        lab = np.where(ign, IGNORE_INDEX, lab)
        label_type = "points (core disk = 1, ring = ignore, rest = unlabelled 0)"
    else:
        lab = rasterize_polygons(load_polygons(args.reference), pre.x0, pre.y0, pre.px, pre.py, h, w)
        label_type = "polygons"
    mask = np.where(valid, lab, IGNORE_INDEX).astype(np.uint8)
    print(f"{args.event}: grid {h}x{w}, landslide px {int((mask == 1).sum())}, invalid px {int((~valid).sum())}")

    ims, mks, org = tile_array(img, mask, args.patch, min_valid=0.3)
    B = args.block
    blocks = sorted({(r // args.patch // B, c // args.patch // B) for r, c in org})
    if args.mode == "test_only":
        split_of_block = {b: "test" for b in blocks}
    else:
        fr = dict(zip(["train", "validation", "test"], [float(v) for v in args.fractions.split(",")]))
        bpos = {b: 0 for b in blocks}
        for (r, c), m in zip(org, mks):
            bpos[(r // args.patch // B, c // args.patch // B)] += int((m == 1).sum())
        a = assign_splits([bpos[b] for b in blocks], fr, args.seed)
        split_of_block = {b: a[i] for i, b in enumerate(blocks)}
    where = {(r // args.patch, c // args.patch): split_of_block[(r // args.patch // B, c // args.patch // B)]
             for r, c in org}

    out = os.path.join(args.out_root, args.event)
    meta = {"event": args.event, "bands": list(config.CANONICAL_BANDS), "channels": names,
            "units": f"pre/post reflectance = DN / {args.dn_scale:g}", "ignore_index": IGNORE_INDEX,
            "reference": os.path.abspath(args.reference), "mode": args.mode, "patch_size": args.patch,
            "stride": args.patch, "block_patches": B, "seed": args.seed, "label_type": label_type,
            "pixel_deg": [pre.px, pre.py], "splits": {}}
    for split in ("train", "validation", "test"):
        sel = []
        for i, (r, c) in enumerate(org):
            gr, gc = r // args.patch, c // args.patch
            if where[(gr, gc)] != split:
                continue
            if split == "train" and any(where.get((gr + a, gc + b), "train") != "train"
                                        for a in (-1, 0, 1) for b in (-1, 0, 1)):
                continue  # buffer
            sel.append(i)
        if not sel:
            continue
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "images.npy"), ims[sel])
        np.save(os.path.join(d, "masks.npy"), mks[sel])
        with open(os.path.join(d, "patches.json"), "w") as f:
            json.dump([{"row": org[i][0], "col": org[i][1],
                        "lon0": pre.x0 + org[i][1] * pre.px, "lat0": pre.y0 - org[i][0] * pre.py} for i in sel], f)
        if points is not None:  # points inside this split's patches, for detection metrics
            P = args.patch
            index = {org[i]: k for k, i in enumerate(sel)}
            plist = []
            for lon, lat, area in points:
                c, r = int((lon - pre.x0) / pre.px), int((pre.y0 - lat) / pre.py)
                key = (r // P * P, c // P * P)
                if key in index and mks[sel[index[key]]][r - key[0], c - key[1]] != IGNORE_INDEX:
                    plist.append({"patch": index[key], "r": r - key[0], "c": c - key[1], "area_m2": float(area)})
            with open(os.path.join(d, "points.json"), "w") as f:
                json.dump(plist, f)
        Y = mks[sel]
        meta["splits"][split] = {"patches": len(sel), "landslide_pixels": int((Y == 1).sum()),
                                 "positive_fraction": float((Y == 1).sum() / max((Y != IGNORE_INDEX).sum(), 1))}
        print(f"  {split:10s} patches={len(sel):4d} landslide_px={int((Y == 1).sum()):6d}")
    if "train" in meta["splits"]:
        X = np.load(os.path.join(out, "train", "images.npy"))
        Y = np.load(os.path.join(out, "train", "masks.npy"))
        flat = np.moveaxis(X, 1, 0)[:, Y != IGNORE_INDEX]
        meta["train_stats"] = {"mean": flat.mean(1).tolist(), "std": (flat.std(1) + 1e-6).tolist()}
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
