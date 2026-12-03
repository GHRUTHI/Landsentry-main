"""
Build all v3 datasets from the Earth Engine exports (scripts/gee_export_event.py).

    python scripts/build_v3_datasets.py --exports /content/drive/MyDrive/landsentry_exports

For every event and every input variant it writes data/ml_v3/<event>_<variant>/:
    raw         pre  = <event>_pre.tif             (composite before the event)
    sameseason  pre  = <event>_pre_sameseason.tif  (same months, one year earlier)
    harmonic    pre  = <event>_expected.tif        (C1: per-pixel harmonic expectation)
post = <event>_post.tif and slope = <event>_slope.tif (static channel) in all variants.
All three variants share ONE validity mask, so patches and spatial splits are
identical and the comparison isolates the effect of the pre-image (C1).
Large Drive exports split into tiles (<prefix>-0000000000-0000000000.tif) are merged.
"""
import argparse
import glob
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EVENTS = {
    # event:                (reference file,                                         mode)
    "kodagu2018":           ("data/clean/kodagu/kodagu_landslides_clean.geojson",    "blocked"),
    "kerala2018_idukki":    ("data/reference/kerala2018_points.geojson",             "blocked"),
    "kerala2018_palakkad":  ("data/reference/kerala2018_points.geojson",             "test_only"),
    "wayanad2024":          ("data/reference/wayanad_reference_v1.geojson",          "test_only"),
}
VARIANTS = {"raw": "pre", "sameseason": "pre_sameseason", "harmonic": "expected"}
BANDS = "B2,B3,B4,B8,B11,B12"


def find(exports, prefix, workdir):
    exact = os.path.join(exports, f"{prefix}.tif")
    if os.path.exists(exact):
        return exact
    tiles = sorted(glob.glob(os.path.join(exports, f"{prefix}-*.tif")))
    if not tiles:
        raise SystemExit(f"missing export {prefix}.tif in {exports} (is the Earth Engine task finished?)")
    merged = os.path.join(workdir, f"{prefix}.tif")
    if not os.path.exists(merged):
        import rasterio
        from rasterio.merge import merge
        srcs = [rasterio.open(t) for t in tiles]
        arr, tr = merge(srcs)
        prof = srcs[0].profile
        prof.update(height=arr.shape[1], width=arr.shape[2], transform=tr)
        with rasterio.open(merged, "w", **prof) as dst:
            dst.write(arr)
        print(f"merged {len(tiles)} tiles -> {merged}")
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", required=True)
    ap.add_argument("--out_root", default="data/ml_v3")
    ap.add_argument("--events", nargs="+", default=list(EVENTS))
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--workdir", default="/tmp/landsentry_merged")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    for ev in a.events:
        ref, mode = EVENTS[ev]
        pres = {v: find(a.exports, f"{ev}_{VARIANTS[v]}", a.workdir) for v in VARIANTS}
        post = find(a.exports, f"{ev}_post", a.workdir)
        slope = find(a.exports, f"{ev}_slope", a.workdir)
        for v in a.variants:
            cmd = [sys.executable, os.path.join(ROOT, "scripts", "rebuild_event_dataset.py"),
                   "--event", f"{ev}_{v}", "--pre", pres[v], "--post", post, "--src_bands", BANDS,
                   "--reference", os.path.join(ROOT, ref), "--extra", f"slope={slope}",
                   "--mode", mode, "--out_root", a.out_root]
            for other in VARIANTS:
                if other != v:
                    cmd += ["--also_valid", pres[other]]
            print("\n>>>", ev, v)
            subprocess.run(cmd, check=True, cwd=ROOT)
    print("\nALL DATASETS BUILT in", a.out_root)


if __name__ == "__main__":
    main()
