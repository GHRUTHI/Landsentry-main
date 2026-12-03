"""
Rebuild the Kodagu ML dataset WITHOUT the two flaws of the v1 pipeline:

  * v1 painted only the target polygon into each 300 m-buffered tile, so other
    inventory landslides inside the tile were labelled background
    (139 of 169 tiles affected).
  * v1 split tiles randomly although tiles overlap, so 17 of 27 test landslides
    were inside a training tile (labelled background there).

What this script does instead
  1. Reads every exported tile (pre/post/mask.tif) - all on one EPSG:4326 grid.
  2. Groups tiles into spatial clusters: tiles whose bounds come within
     --cluster_gap_m of each other are merged (union-find).
  3. Mosaics each cluster onto one grid (no duplicated pixels), marks
     uncovered pixels as IGNORE (255).
  4. Rasterises the FULL inventory onto each mosaic.
  5. Cuts non-overlapping patches on ONE global patch grid, groups them into
     spatial blocks (default 4x4 patches, ~2.6 km) and assigns whole blocks to
     train/validation/test (seeded, balanced on landslide pixels). Training
     patches touching a val/test patch are dropped as a buffer.
  6. Writes data/ml_v2/kodagu/<split>/ + metadata.json (incl. train stats).

Reflectance = DN / 10000, bands reordered to config.CANONICAL_BANDS.

Usage:
    python scripts/rebuild_kodagu_dataset.py
    python scripts/rebuild_kodagu_dataset.py --cluster_gap_m 1000 --seed 1
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config  # noqa: E402
from utils.raster_io import IGNORE_INDEX, load_polygons, rasterize_polygons, read_raster, tile_array  # noqa: E402

SRC_BANDS = ("B4", "B3", "B2", "B8")  # order used by scripts/build_kodagu_dataset.py
M_PER_DEG = 111_320.0


def find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def cluster_tiles(bounds, gap_deg_x, gap_deg_y):
    n = len(bounds)
    parent = list(range(n))
    for i in range(n):
        a = bounds[i]
        for j in range(i + 1, n):
            b = bounds[j]
            if (a[0] - gap_deg_x <= b[2] and b[0] - gap_deg_x <= a[2]
                    and a[1] - gap_deg_y <= b[3] and b[1] - gap_deg_y <= a[3]):
                parent[find(parent, i)] = find(parent, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(parent, i), []).append(i)
    return list(groups.values())


def assign_splits(cluster_pos, fractions, seed):
    """
    Seeded assignment of spatial units to splits.
    Units WITH landslides are balanced on landslide pixels; units WITHOUT
    landslides are balanced separately on their count, so every split also gets
    its share of stable (landslide-free) terrain.
    """
    rng = np.random.default_rng(seed)
    names = list(fractions)
    out = {}
    pos_units = [k for k in rng.permutation(len(cluster_pos)) if cluster_pos[k] > 0]
    pos_units = sorted(pos_units, key=lambda k: -cluster_pos[k])
    total = max(sum(cluster_pos), 1)
    got = {s: 0.0 for s in names}
    for k in pos_units:
        deficit = {s: fractions[s] - got[s] / total for s in names}
        sname = max(deficit, key=deficit.get)
        out[k] = sname
        got[sname] += cluster_pos[k]
    zero_units = [k for k in rng.permutation(len(cluster_pos)) if cluster_pos[k] <= 0]
    cnt = {s: 0 for s in names}
    for n_done, k in enumerate(zero_units, start=1):
        deficit = {s: fractions[s] - cnt[s] / n_done for s in names}
        sname = max(deficit, key=deficit.get)
        out[k] = sname
        cnt[sname] += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles_dir", default="data/processed/kodagu_batch")
    ap.add_argument("--inventory", default="data/clean/kodagu/kodagu_landslides_clean.geojson")
    ap.add_argument("--out_dir", default="data/ml_v2/kodagu")
    ap.add_argument("--patch", type=int, default=config.PATCH_SIZE)
    ap.add_argument("--cluster_gap_m", type=float, default=500.0,
                    help="tiles closer than this are kept in the same split")
    ap.add_argument("--block", type=int, default=4, help="block side in patches (4 x 64 px x 10 m = 2.6 km)")
    ap.add_argument("--min_valid", type=float, default=0.3, help="min fraction of covered pixels per patch")
    ap.add_argument("--fractions", default="0.7,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    fr = [float(v) for v in args.fractions.split(",")]
    fractions = dict(zip(["train", "validation", "test"], fr))
    reorder = [SRC_BANDS.index(b) for b in config.CANONICAL_BANDS if b in SRC_BANDS]
    bands = [b for b in config.CANONICAL_BANDS if b in SRC_BANDS]

    tiles = []
    for d in sorted(glob.glob(os.path.join(args.tiles_dir, "sample_*"))):
        if not all(os.path.exists(os.path.join(d, f)) for f in ("pre.tif", "post.tif", "mask.tif")):
            continue
        pre = read_raster(os.path.join(d, "pre.tif"))
        post = read_raster(os.path.join(d, "post.tif"))
        if pre.data.shape != post.data.shape or not np.allclose([pre.x0, pre.y0], [post.x0, post.y0]):
            print(f"skip {d}: pre/post grids differ")
            continue
        tiles.append((os.path.basename(d), pre, post))
    if not tiles:
        raise SystemExit(f"No tiles found in {args.tiles_dir}")
    px, py = tiles[0][1].px, tiles[0][1].py
    print(f"tiles: {len(tiles)}  pixel: {px:.3e} deg")

    lat = np.mean([t[1].y0 for t in tiles])
    gx = args.cluster_gap_m / (M_PER_DEG * np.cos(np.radians(lat)))
    gy = args.cluster_gap_m / M_PER_DEG
    clusters = cluster_tiles([t[1].bounds() for t in tiles], gx, gy)
    print(f"spatial clusters (gap {args.cluster_gap_m:.0f} m): {len(clusters)}")

    polys = load_polygons(args.inventory)
    print(f"inventory polygons: {len(polys)}")

    mosaics = []
    for ci, members in enumerate(clusters):
        cols0 = [int(round(tiles[i][1].x0 / px)) for i in members]
        rows0 = [int(round(-tiles[i][1].y0 / py)) for i in members]
        cols1 = [c + tiles[i][1].shape_hw[1] for c, i in zip(cols0, members)]
        rows1 = [r + tiles[i][1].shape_hw[0] for r, i in zip(rows0, members)]
        C0, R0, C1, R1 = min(cols0), min(rows0), max(cols1), max(rows1)
        h, w = R1 - R0, C1 - C0
        nb = len(reorder)
        img = np.zeros((2 * nb, h, w), np.float32)
        valid = np.zeros((h, w), bool)
        for i, c, r in zip(members, cols0, rows0):
            _, pre, post = tiles[i]
            th, tw = pre.shape_hw
            ok = np.all(np.isfinite(pre.data), 0) & np.all(np.isfinite(post.data), 0)
            ok &= (pre.data[reorder].max(0) > 0) & (post.data[reorder].max(0) > 0)
            region = (slice(r - R0, r - R0 + th), slice(c - C0, c - C0 + tw))
            take = ok & ~valid[region]
            stack = np.concatenate([pre.data[reorder], post.data[reorder]], 0)
            img[:, region[0], region[1]][:, take] = stack[:, take]
            valid[region] |= ok
        img = np.clip(img, 0, 10000) / 10000.0
        x0, y0 = C0 * px, -R0 * py
        lab = rasterize_polygons(polys, x0, y0, px, py, h, w)
        mask = np.where(valid, lab, IGNORE_INDEX).astype(np.uint8)
        mosaics.append(dict(id=ci, members=[tiles[i][0] for i in members], img=img, mask=mask,
                            x0=x0, y0=y0, pos=int((mask == 1).sum())))

    # ---- Spatial-block split on a GLOBAL patch grid -------------------------
    # Patches are aligned to a grid anchored at (0, 0) so every cluster shares it.
    # Blocks of block x block patches are assigned whole to one split; training
    # patches that touch (8-neighbour) a val/test patch are dropped as a buffer.
    P = args.patch
    patches = []  # (global_row, global_col, mosaic_index, local_r, local_c)
    for k, m in enumerate(mosaics):
        R0 = int(round(-m["y0"] / py)); C0 = int(round(m["x0"] / px))
        # pad mosaic so its origin falls on the global patch grid
        pr, pc = R0 % P, C0 % P
        h, w = m["mask"].shape
        img = np.zeros((m["img"].shape[0], h + pr, w + pc), np.float32)
        msk = np.full((h + pr, w + pc), IGNORE_INDEX, np.uint8)
        img[:, pr:, pc:] = m["img"]; msk[pr:, pc:] = m["mask"]
        m["img"], m["mask"] = img, msk
        m["y0"] += pr * py; m["x0"] -= pc * px
        gr0, gc0 = (R0 - pr) // P, (C0 - pc) // P
        ims, mks, org = tile_array(img, msk, P, min_valid=args.min_valid)
        m["tiles"] = (ims, mks)
        for t, (r, c) in enumerate(org):
            patches.append((gr0 + r // P, gc0 + c // P, k, t))
    B = args.block
    block_of = {(g[0] // B, g[1] // B) for g in patches}
    blocks = sorted(block_of)
    bpos = {b: 0 for b in blocks}
    for gr, gc, k, t in patches:
        bpos[(gr // B, gc // B)] += int((mosaics[k]["tiles"][1][t] == 1).sum())
    assign = assign_splits([bpos[b] for b in blocks], fractions, args.seed)
    split_of_block = {b: assign[i] for i, b in enumerate(blocks)}
    where = {(gr, gc): split_of_block[(gr // B, gc // B)] for gr, gc, _, _ in patches}

    os.makedirs(args.out_dir, exist_ok=True)
    summary = {"dataset": "Kodagu 2018 (v2: full-inventory labels, spatial-block splits)",
               "bands": bands, "channel_layout": "pre bands then post bands",
               "units": "surface reflectance (DN / 10000)", "ignore_index": IGNORE_INDEX,
               "patch_size": P, "stride": P, "block_patches": B,
               "block_size_m": round(B * P * px * M_PER_DEG * np.cos(np.radians(lat))),
               "buffer": "train patches 8-adjacent to val/test patches dropped",
               "seed": args.seed, "pixel_deg": [px, py], "splits": {}}
    dropped = 0
    for split in fractions:
        X, Y, meta = [], [], []
        for gr, gc, k, t in patches:
            if where[(gr, gc)] != split:
                continue
            if split == "train" and any(where.get((gr + a, gc + b), "train") != "train"
                                        for a in (-1, 0, 1) for b in (-1, 0, 1)):
                dropped += 1
                continue
            X.append(mosaics[k]["tiles"][0][t]); Y.append(mosaics[k]["tiles"][1][t])
            meta.append({"grid_row": gr, "grid_col": gc, "block": [gr // B, gc // B],
                         "lon0": gc * P * px, "lat0": -gr * P * py})
        X = np.stack(X) if X else np.zeros((0, 2 * len(bands), P, P), np.float32)
        Y = np.stack(Y) if Y else np.zeros((0, P, P), np.uint8)
        d = os.path.join(args.out_dir, split)
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "images.npy"), X.astype(np.float32))
        np.save(os.path.join(d, "masks.npy"), Y)
        with open(os.path.join(d, "patches.json"), "w") as f:
            json.dump(meta, f)
        valid = Y != IGNORE_INDEX
        info = {"blocks": sum(1 for b in blocks if split_of_block[b] == split),
                "patches": int(len(X)),
                "positive_patches": int(((Y == 1).reshape(len(Y), -1).any(1)).sum()) if len(Y) else 0,
                "landslide_pixels": int((Y == 1).sum()),
                "valid_pixels": int(valid.sum()),
                "positive_fraction": float((Y == 1).sum() / max(valid.sum(), 1))}
        summary["splits"][split] = info
        print(f"{split:10s} blocks={info['blocks']:3d} patches={info['patches']:4d} "
              f"pos_patches={info['positive_patches']:4d} ls_pixels={info['landslide_pixels']:6d} "
              f"pos_frac={info['positive_fraction']:.4f}")
    summary["buffer_dropped_train_patches"] = dropped
    print(f"buffer: dropped {dropped} training patches adjacent to val/test")

    # Training-split normalisation statistics (valid pixels only)
    X = np.load(os.path.join(args.out_dir, "train", "images.npy"))
    Y = np.load(os.path.join(args.out_dir, "train", "masks.npy"))
    v = (Y != IGNORE_INDEX)
    flat = np.moveaxis(X, 1, 0)[:, v]
    summary["train_stats"] = {"mean": flat.mean(1).tolist(), "std": (flat.std(1) + 1e-6).tolist()}
    with open(os.path.join(args.out_dir, "metadata.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {args.out_dir}/metadata.json")


if __name__ == "__main__":
    main()
