# LandSentry v2: what changed and why

## Verified problems in v1 (reproduced from the repo files)
| Problem | Evidence | v2 fix |
| --- | --- | --- |
| Wayanad label = NDVI-loss threshold of the input images | Regenerating with `legacy/clean_wayanad_mask_v1_CIRCULAR_LABELS.py` logic reproduces `mask.tif` exactly (IoU 1.000) | Independent reference polygon traced from the NRSC/ISRO impact map: `data/reference/wayanad_reference_provisional.geojson` (verify in QGIS) |
| That NDVI used Blue as Red | Export order is B2,B3,B4,B8; script read band 0 | Bands looked up by name everywhere (`config.CANONICAL_BANDS`) |
| Wayanad raw DN vs Kodagu reflectance | Wayanad arrays 16 to 9112; Kodagu 0 to 1 | All builders divide by 10000 |
| Band order differed between events | Kodagu B4,B3,B2,B8 vs Wayanad B2,B3,B4,B8 | Canonical order B2,B3,B4,B8 (+B11,B12 when re-exported) |
| Different input channels per checkpoint | Kodagu ckpts 4 ch, Wayanad ckpts 5 ch | Config + channel names stored in every checkpoint, checked at eval |
| Kodagu masks painted only the target polygon | 155 of 176 tiles gain labels when the full inventory is rasterised (median 1.36x more landslide pixels) | Full inventory rasterised onto merged mosaics |
| Kodagu spatial leakage | Tiles overlap; 17 of 27 test landslides were inside a training tile; ground counted 1.73x | Merged mosaics on one grid, 2.6 km spatial blocks, 1-patch buffer |
| Wayanad stride-32 overlapping patches split randomly | 64 patches from a 302 x 306 raster | Non-overlapping tiles; event used as a held-out test set |
| Untraceable numbers | `generate_final_summary.py` hard-coded Kodagu rows ("guess from earlier logs") | Moved to `legacy/`; numbers only via `evaluate.py` JSON + `scripts/summarize_runs.py` |
| Per-batch averaged validation Dice, fixed 0.5 threshold, single seed | `train.py` v1 | Global TP/FP/FN, threshold tuned on validation, seeds, bootstrap CIs, object metrics |
| Dashboard always shows detections | Top-10%, spectral-fallback and top-2% substitutions when the model finds little | Disabled for v2 checkpoints; warning instead |
| Secrets committed | `.streamlit/secrets.toml` (plain passwords in comments), `auth_url.txt`, `auth_verifier.txt` | Removed; `.streamlit/secrets.toml.example`; `.gitignore` updated |

## First v2 numbers (no deep learning involved)
NDVI-drop threshold baseline, threshold tuned on Kodagu v2 validation only:

| Test set | F1 | 95% CI | IoU | Precision | Recall | Objects detected |
| --- | --- | --- | --- | --- | --- | --- |
| Kodagu v2 test (spatial blocks) | 0.622 | 0.557 to 0.673 | 0.452 | 0.656 | 0.592 | 0.86 |
| Wayanad 2024 (provisional reference) | 0.648 | 0.532 to 0.789 | 0.479 | 0.926 | 0.499 | 0.83 |

The v1 deep models reported Dice 0.39 / 0.14 / 0.00 on comparable tasks. Any v2
model has to beat this baseline to be worth publishing.

## You still need to do (cannot be done from here)
1. **Rotate credentials**: the Earth Engine / Google OAuth material and the dashboard
   passwords were public on GitHub. Change them, then purge history
   (`git filter-repo --path .streamlit/secrets.toml --path auth_url.txt --path auth_verifier.txt --invert-paths`).
2. **Verify the Wayanad reference** in QGIS over Sentinel-2/Google imagery; close the
   ~1 km downstream runout inside NRSC inset box "b".
3. **Re-export events** with `scripts/gee_export_event.py` (SWIR, Cloud Score+,
   larger Wayanad AOI covering the full ~8 km flow, harmonic expected state).
4. **Add Kerala 2018** (Hao et al. 2020, 4,728 landslides, CC-BY 4.0,
   doi:10.17026/dans-x6c-y7x2) and at least one more event.
5. **Run training on a GPU** (Colab/Kaggle): `tests/test_v2_pipeline.py` torch tests
   first, then the commands in the README.
