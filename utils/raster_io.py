"""
Minimal, dependency-tolerant raster helpers used by the v2 dataset builders.

Reads GeoTIFFs with rasterio when it is installed, otherwise with tifffile
(enough for the north-up EPSG:4326 tiles exported from Earth Engine).
Polygons are rasterised at pixel centres (same rule as rasterio's default
all_touched=False) with matplotlib.path, so no GDAL/shapely is required.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

IGNORE_INDEX = 255  # mask value for no-data pixels: excluded from loss and metrics


@dataclass
class Raster:
    data: np.ndarray        # [C, H, W] float32 (or [H, W] for masks)
    x0: float               # longitude of the upper-left corner
    y0: float               # latitude of the upper-left corner
    px: float               # pixel width (degrees, > 0)
    py: float               # pixel height (degrees, > 0)

    @property
    def shape_hw(self):
        return self.data.shape[-2:]

    def bounds(self):
        h, w = self.shape_hw
        return (self.x0, self.y0 - h * self.py, self.x0 + w * self.px, self.y0)


def read_raster(path: str) -> Raster:
    try:
        import rasterio  # type: ignore

        with rasterio.open(path) as src:
            data = src.read().astype(np.float32)
            t = src.transform
            if t.b != 0 or t.d != 0:
                raise ValueError(f"{path}: rotated rasters are not supported")
            return Raster(data, t.c, t.f, t.a, -t.e)
    except ImportError:
        pass

    import tifffile

    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        arr = page.asarray()
        tags = {page.tags[k].name: page.tags[k].value for k in page.tags.keys()}
    if "ModelTransformationTag" in tags:
        m = tags["ModelTransformationTag"]
        x0, px, y0, py = m[3], m[0], m[7], -m[5]
    elif "ModelPixelScaleTag" in tags and "ModelTiepointTag" in tags:
        sx, sy = tags["ModelPixelScaleTag"][:2]
        tp = tags["ModelTiepointTag"]
        x0, y0, px, py = tp[3] - tp[0] * sx, tp[4] + tp[1] * sy, sx, sy
    else:
        raise ValueError(f"{path}: no georeferencing tags found")
    arr = arr.astype(np.float32)
    if arr.ndim == 3:  # tifffile returns [H, W, C]
        arr = np.moveaxis(arr, -1, 0)
    else:
        arr = arr[None]
    return Raster(arr, float(x0), float(y0), float(px), float(py))


def load_polygons(geojson_path: str):
    """Return a list of exterior+hole rings (each an [N, 2] lon/lat array) per feature."""
    with open(geojson_path, "r", encoding="utf-8") as f:
        gj = json.load(f)
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    polys = []
    for feat in feats:
        geom = feat["geometry"] if "geometry" in feat else feat
        if geom is None:
            continue
        if geom["type"] == "Polygon":
            parts = [geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            parts = geom["coordinates"]
        else:
            continue
        for rings in parts:
            polys.append([np.asarray(r, dtype=np.float64)[:, :2] for r in rings])
    return polys


def rasterize_polygons(polys, x0, y0, px, py, h, w) -> np.ndarray:
    """Burn polygons (with holes) into an [h, w] uint8 grid at pixel centres."""
    from matplotlib.path import Path

    out = np.zeros((h, w), dtype=bool)
    xmin, xmax = x0, x0 + w * px
    ymin, ymax = y0 - h * py, y0
    for rings in polys:
        ext = rings[0]
        if ext[:, 0].max() < xmin or ext[:, 0].min() > xmax or ext[:, 1].max() < ymin or ext[:, 1].min() > ymax:
            continue
        c0 = max(int(np.floor((ext[:, 0].min() - x0) / px)), 0)
        c1 = min(int(np.ceil((ext[:, 0].max() - x0) / px)) + 1, w)
        r0 = max(int(np.floor((y0 - ext[:, 1].max()) / py)), 0)
        r1 = min(int(np.ceil((y0 - ext[:, 1].min()) / py)) + 1, h)
        if c1 <= c0 or r1 <= r0:
            continue
        cols = np.arange(c0, c1)
        rows = np.arange(r0, r1)
        cx = x0 + (cols + 0.5) * px
        cy = y0 - (rows + 0.5) * py
        gx, gy = np.meshgrid(cx, cy)
        pts = np.c_[gx.ravel(), gy.ravel()]
        inside = Path(ext).contains_points(pts)
        for hole in rings[1:]:
            inside &= ~Path(hole).contains_points(pts)
        out[r0:r1, c0:c1] |= inside.reshape(len(rows), len(cols))
    return out.astype(np.uint8)


def tile_array(image, mask, patch, stride=None, min_valid=0.5):
    """
    Cut [C,H,W] image + [H,W] mask into non-overlapping patches (stride=patch by
    default). Partial edge windows are padded with IGNORE_INDEX in the mask.
    Returns (patches [N,C,p,p], masks [N,p,p], origins [(row, col)]).
    """
    stride = stride or patch
    c, h, w = image.shape
    H = max(int(np.ceil((h - patch) / stride)) * stride + patch, patch)
    W = max(int(np.ceil((w - patch) / stride)) * stride + patch, patch)
    img = np.zeros((c, H, W), dtype=np.float32)
    msk = np.full((H, W), IGNORE_INDEX, dtype=np.uint8)
    img[:, :h, :w] = image
    msk[:h, :w] = mask
    ims, mks, org = [], [], []
    for r in range(0, H - patch + 1, stride):
        for q in range(0, W - patch + 1, stride):
            m = msk[r:r + patch, q:q + patch]
            if np.mean(m != IGNORE_INDEX) < min_valid:
                continue
            ims.append(img[:, r:r + patch, q:q + patch])
            mks.append(m)
            org.append((r, q))
    if not ims:
        return np.zeros((0, c, patch, patch), np.float32), np.zeros((0, patch, patch), np.uint8), []
    return np.stack(ims), np.stack(mks), org
