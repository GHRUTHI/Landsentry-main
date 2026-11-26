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
