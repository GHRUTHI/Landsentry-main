"""
v2 evaluation metrics (numpy, framework-free so they can be unit-tested).

* Pixel metrics are micro-averaged over ALL valid pixels of the test set.
* Bootstrap CIs resample spatial units (blocks if given, else patches).
* Object metrics: a reference landslide (8-connected component of the mask)
  counts as detected when >= `min_overlap` of its pixels are predicted;
  false-alarm objects are predicted components with no reference overlap.
"""
import numpy as np
from scipy import ndimage

IGNORE_INDEX = 255


def counts(prob, mask, thr):
    """TP, FP, FN over valid pixels. prob: [N,H,W] float, mask: [N,H,W] uint8."""
    v = mask != IGNORE_INDEX
    p = (prob >= thr) & v
    t = (mask == 1) & v
    return int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())


def scores(tp, fp, fn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "iou": iou}


def best_threshold(prob, mask, grid=None):
    """Threshold maximising F1 (choose on VALIDATION, then freeze for test)."""
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2) if grid is None else grid
    res = [(scores(*counts(prob, mask, t))["f1"], float(t)) for t in grid]
    return max(res)[1]


def per_unit_counts(prob, mask, thr, units):
    """Aggregate TP/FP/FN per spatial unit id (len(units) == N patches)."""
    units = np.asarray(units)
    keys = sorted(set(units.tolist()))
    out = np.zeros((len(keys), 3), np.int64)
    for k, u in enumerate(keys):
        sel = units == u
        out[k] = counts(prob[sel], mask[sel], thr)
    return out


def bootstrap_ci(unit_counts, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI for F1 / IoU / precision / recall by resampling units."""
    rng = np.random.default_rng(seed)
    n = len(unit_counts)
    stats = {k: [] for k in ("precision", "recall", "f1", "iou")}
    for _ in range(n_boot):
        s = unit_counts[rng.integers(0, n, n)].sum(0)
        for k, v in scores(*s).items():
            stats[k].append(v)
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.percentile(v, lo)), float(np.percentile(v, hi))] for k, v in stats.items()}


def object_metrics(prob, mask, thr, min_overlap=0.1, pixel_area_m2=100.0,
                   size_bins_m2=(0, 1000, 5000, 20000, np.inf)):
    """Detection rate per reference-object size class + false alarms per km2."""
    st = np.ones((3, 3), bool)
    det_by_bin = np.zeros(len(size_bins_m2) - 1)
    tot_by_bin = np.zeros(len(size_bins_m2) - 1)
    false_alarms, valid_px = 0, 0
    for p, m in zip(prob, mask):
        v = m != IGNORE_INDEX
        valid_px += int(v.sum())
        pred = (p >= thr) & v
        ref = (m == 1)
        lab, n = ndimage.label(ref, st)
        for i in range(1, n + 1):
            obj = lab == i
            area = obj.sum() * pixel_area_m2
            b = np.searchsorted(size_bins_m2, area, side="right") - 1
            tot_by_bin[b] += 1
            if (pred & obj).sum() >= min_overlap * obj.sum():
                det_by_bin[b] += 1
        plab, pn = ndimage.label(pred, st)
        for j in range(1, pn + 1):
            if not (ref & (plab == j)).any():
                false_alarms += 1
    km2 = valid_px * pixel_area_m2 / 1e6
    bins = [f"{int(a)}-{'inf' if np.isinf(b) else int(b)} m2" for a, b in zip(size_bins_m2[:-1], size_bins_m2[1:])]
    return {
        "objects": int(tot_by_bin.sum()),
        "detection_rate": float(det_by_bin.sum() / max(tot_by_bin.sum(), 1)),
        "detection_rate_by_size": {k: (float(d / t) if t else None) for k, d, t in zip(bins, det_by_bin, tot_by_bin)},
        "objects_by_size": {k: int(t) for k, t in zip(bins, tot_by_bin)},
        "false_alarm_objects_per_km2": float(false_alarms / max(km2, 1e-9)),
        "note": "objects cut by patch borders are counted per patch",
    }


# ---------------------------------------------------------------------------
# Point-inventory metrics (e.g. Kerala 2018: initiation points + area only)
# ---------------------------------------------------------------------------
def load_points_for(dirs):
    """Concatenate <dir>/points.json of several split dirs, offsetting patch ids."""
    import json
    import os
    pts, offset = [], 0
    for d in dirs:
        n = len(np.load(os.path.join(d, "masks.npy"), mmap_mode="r"))
        p = os.path.join(d, "points.json")
        if os.path.exists(p):
            for q in json.load(open(p)):
                pts.append(dict(q, patch=q["patch"] + offset))
        offset += n
    return pts


def threshold_for_area(prob, mask, area_frac):
    """Threshold that flags `area_frac` of all valid pixels (equal alarm budget for every method)."""
    v = prob[mask != IGNORE_INDEX]
    return float(np.quantile(v, 1 - area_frac)) if v.size else 1.0


def point_detection(prob, mask, points, thr, pixel_m=10.0, tol_m=10.0):
    """
    A landslide point counts as detected if any pixel at or above `thr` lies
    within (equivalent radius + tol_m) of it. Returns rate, Wilson 95% CI and
    the share of valid pixels flagged (alarm area).
    """
    hit = 0
    for q in points:
        p = prob[q["patch"]] >= thr
        R = int(np.ceil((np.sqrt(q["area_m2"] / np.pi) + tol_m) / pixel_m))
        r, c = q["r"], q["c"]
        r0, r1, c0, c1 = max(r - R, 0), r + R + 1, max(c - R, 0), c + R + 1
        rr, cc = np.mgrid[r0:min(r1, p.shape[0]), c0:min(c1, p.shape[1])]
        near = np.hypot(rr - r, cc - c) <= R
        if (p[rr, cc] & near).any():
            hit += 1
    n = len(points)
    rate = hit / n if n else 0.0
    z = 1.96
    den = 1 + z * z / max(n, 1)
    mid = (rate + z * z / (2 * max(n, 1))) / den
    half = z * np.sqrt(rate * (1 - rate) / max(n, 1) + z * z / (4 * max(n, 1) ** 2)) / den
    alarm = float(((prob >= thr) & (mask != IGNORE_INDEX)).sum() / max((mask != IGNORE_INDEX).sum(), 1))
    return {"points": n, "detected": hit, "detection_rate": rate,
            "ci95": [float(mid - half), float(mid + half)], "alarm_area_fraction": alarm}


def point_report(prob, mask, points, thr, budgets=(0.01, 0.02, 0.05)):
    out = {"at_threshold": point_detection(prob, mask, points, thr)}
    for b in budgets:
        t = threshold_for_area(prob, mask, b)
        out[f"at_{int(b * 100)}pct_area"] = point_detection(prob, mask, points, t)
    return out
