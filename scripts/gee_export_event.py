"""
Export everything one event needs, on ONE pixel grid, from Google Earth Engine.

Outputs in --out_dir (all GeoTIFF, EPSG:4326, the same grid as the v1 tiles):
    pre.tif            median, cloud-masked, [event - pre_days, event)          (DN)
    pre_sameseason.tif median of the post window shifted back one year            (DN)
    expected.tif       C1: per-pixel harmonic prediction at the post-window centre,
                       fitted on --history_years of observations before the event (DN)
    sigma.tif          C1: per-band RMS residual of that harmonic fit             (DN)
    post.tif           median, cloud-masked, post window                          (DN)
    slope.tif          Copernicus GLO-30 slope (degrees)
    export_info.json   every parameter, image counts, band names

Bands (all optical files): B2,B3,B4,B8,B11,B12 (set config.CANONICAL_BANDS to match), in
that order. Cloud masking: Cloud Score+ (cs_cdf >= --cs_threshold). Default collection: L1C TOA
(--collection toa), because L2A coverage of India before late 2018 is incomplete.

Then build ML arrays for the three input variants of the paper:
    raw         --pre pre.tif
    sameseason  --pre pre_sameseason.tif
    harmonic    --pre expected.tif          (+ optionally --extra sigma=sigma.tif)
e.g.
    python scripts/rebuild_event_dataset.py --event wayanad2024_harmonic \
        --pre exports/wayanad2024/expected.tif --post exports/wayanad2024/post.tif \
        --src_bands B2,B3,B4,B8,B11,B12 --reference data/reference/wayanad_reference_provisional.geojson

Usage
    python scripts/gee_export_event.py --event wayanad2024 \
        --bbox 76.125,11.455,76.175,11.515 --event_date 2024-07-30 \
        --post_start 2024-08-01 --post_end 2024-10-15 --out_dir exports/wayanad2024

Large AOIs (e.g. Kerala 2018): add --to_drive and download the files from Drive.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PIX = 8.983152841195215e-05  # degrees; identical to the v1 Kodagu/Wayanad grid
BANDS = ["B2", "B3", "B4", "B8", "B11", "B12"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--project", default=os.environ.get("LANDSENTRY_GEE_PROJECT"),
                    help="GCP project registered for Earth Engine (default: LANDSENTRY_GEE_PROJECT)")
    ap.add_argument("--bbox", required=True, help="lon_min,lat_min,lon_max,lat_max")
    ap.add_argument("--event_date", required=True, help="YYYY-MM-DD (first day of the trigger)")
    ap.add_argument("--pre_days", type=int, default=120)
    ap.add_argument("--post_start", required=True)
    ap.add_argument("--post_end", required=True)
    ap.add_argument("--history_years", type=float, default=3.0)
    ap.add_argument("--collection", choices=["toa", "sr"], default="toa",
                    help="toa = L1C COPERNICUS/S2_HARMONIZED (full coverage from 2015/16, use for 2018 events "
                         "and for consistency across events); sr = L2A COPERNICUS/S2_SR_HARMONIZED")
    ap.add_argument("--harmonics", type=int, default=2)
    ap.add_argument("--cs_threshold", type=float, default=0.6)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--to_drive", action="store_true")
    ap.add_argument("--only", default="",
                    help="comma-separated subset of pre,pre_sameseason,expected,sigma,post,slope "
                         "(e.g. to restart only the exports that did not start)")
    ap.add_argument("--drive_folder", default="landsentry_exports")
    return ap.parse_args()


def main():
    a = parse()
    import ee

    ee.Initialize(project=a.project)
    os.makedirs(a.out_dir, exist_ok=True)

    lon0, lat0, lon1, lat1 = [float(v) for v in a.bbox.split(",")]
    # snap the region to the global pixel grid so every export shares one grid
    c0, c1 = math.floor(lon0 / PIX), math.ceil(lon1 / PIX)
    r0, r1 = math.floor(-lat1 / PIX), math.ceil(-lat0 / PIX)
    x0, y0 = c0 * PIX, -r0 * PIX
    width, height = c1 - c0, r1 - r0
    crs_transform = [PIX, 0, x0, 0, -PIX, y0]
    region = ee.Geometry.Rectangle([x0, y0 - height * PIX, x0 + width * PIX, y0], "EPSG:4326", False)

    ev = dt.date.fromisoformat(a.event_date)
    ps, pe = dt.date.fromisoformat(a.post_start), dt.date.fromisoformat(a.post_end)
    pre_s = ev - dt.timedelta(days=a.pre_days)
    hist_s = ev - dt.timedelta(days=int(round(365.25 * a.history_years)))
    t0 = hist_s
    post_mid = ps + (pe - ps) / 2

    s2_id = "COPERNICUS/S2_HARMONIZED" if a.collection == "toa" else "COPERNICUS/S2_SR_HARMONIZED"
    s2 = ee.ImageCollection(s2_id).filterBounds(region)
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def masked(start, end):
        col = s2.filterDate(str(start), str(end)).linkCollection(cs, ["cs_cdf"])
        return col.map(lambda im: im.updateMask(im.select("cs_cdf").gte(a.cs_threshold)).select(BANDS))

    def composite(start, end):
        col = masked(start, end)
        return col.median().toInt16(), col.size()

    pre, n_pre = composite(pre_s, ev)
    post, n_post = composite(ps, pe + dt.timedelta(days=1))
    shift = dt.timedelta(days=365)
    same, n_same = composite(ps - shift, pe - shift + dt.timedelta(days=1))

    # ---- C1: harmonic expected state ---------------------------------------
    H = a.harmonics
    xnames = ["const", "t"] + [f"{f}{k}" for k in range(1, H + 1) for f in ("cos", "sin")]

    def with_time(im):
        t = ee.Date(im.get("system:time_start")).difference(ee.Date(str(t0)), "year")
        parts = [ee.Image.constant(1).rename("const"), ee.Image.constant(t).rename("t")]
        for k in range(1, H + 1):
            w = t.multiply(2 * math.pi * k)
            parts += [ee.Image.constant(w.cos()).rename(f"cos{k}"), ee.Image.constant(w.sin()).rename(f"sin{k}")]
        x = ee.Image.cat(parts).float()
        y = im.select(BANDS).float()
        return x.addBands(y).updateMask(y.mask().reduce(ee.Reducer.min()))

    hist = masked(hist_s, ev).map(with_time)
    n_hist = hist.size()
    fit = hist.select(xnames + BANDS).reduce(
        ee.Reducer.linearRegression(numX=len(xnames), numY=len(BANDS)))
    tp = (post_mid - t0).days / 365.25
    xp = [1.0, tp] + [v for k in range(1, H + 1)
                      for v in (math.cos(2 * math.pi * k * tp), math.sin(2 * math.pi * k * tp))]
    xrow = ee.Image.constant(xp).toArray().toArray(1).arrayTranspose()        # [1, numX]
    expected = (xrow.matrixMultiply(fit.select("coefficients"))              # [1, numY]
                .arrayProject([1]).arrayFlatten([BANDS])
                .clamp(0, 10000).toInt16())
    sigma = fit.select("residuals").arrayFlatten([BANDS]).toFloat()

    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").select("DEM").filterBounds(region).mosaic()
    slope = ee.Terrain.slope(dem.setDefaultProjection("EPSG:4326", None, 30)).toFloat().rename("slope")

    info = {
        "event": a.event, "bbox_requested": [lon0, lat0, lon1, lat1],
        "grid": {"crs": "EPSG:4326", "crs_transform": crs_transform, "width": width, "height": height},
        "bands": BANDS, "units": "DN (reflectance x 10000) except sigma (DN) and slope (deg)",
        "event_date": a.event_date, "pre_window": [str(pre_s), str(ev)],
        "post_window": [a.post_start, a.post_end], "sameseason_window": [str(ps - shift), str(pe - shift)],
        "history_window": [str(hist_s), str(ev)], "harmonics": H, "predicted_at": str(post_mid),
        "cloud_mask": f"Cloud Score+ cs_cdf >= {a.cs_threshold}", "collection": s2_id,
        "image_counts": {"pre": n_pre.getInfo(), "post": n_post.getInfo(),
                         "sameseason": n_same.getInfo(), "history": n_hist.getInfo()},
    }
    print(json.dumps(info["image_counts"]))
    if info["image_counts"]["history"] < 20:
        print("WARNING: fewer than 20 clear history images - the harmonic fit (C1) will be unreliable")
    if min(info["image_counts"].values()) == 0:
        raise SystemExit("an input window has no cloud-free images - widen it")

    outputs = {"pre": pre, "pre_sameseason": same, "expected": expected, "sigma": sigma,
               "post": post, "slope": slope}
    if a.only:
        keep = [k.strip() for k in a.only.split(",") if k.strip()]
        bad = [k for k in keep if k not in outputs]
        if bad:
            raise SystemExit(f"--only: unknown names {bad}; choose from {list(outputs)}")
        outputs = {k: outputs[k] for k in keep}
    for name, img in outputs.items():
        if a.to_drive:
            ee.batch.Export.image.toDrive(
                image=img, description=f"{a.event}_{name}", folder=a.drive_folder,
                fileNamePrefix=f"{a.event}_{name}", region=region, crs="EPSG:4326",
                crsTransform=crs_transform, maxPixels=1e10).start()
            print(f"started Drive export {a.event}_{name}")
        else:
            import geemap
            path = os.path.join(a.out_dir, f"{name}.tif")
            geemap.ee_export_image(img, filename=path, crs="EPSG:4326", crs_transform=crs_transform,
                                   region=region, file_per_band=False)
            print(f"saved {path}")
    with open(os.path.join(a.out_dir, "export_info.json"), "w") as f:
        json.dump(info, f, indent=2)


if __name__ == "__main__":
    main()
