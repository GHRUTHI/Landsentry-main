@echo off
REM LandSentry Day 2: start all Earth Engine exports (they run on Google's servers).
REM Results appear in Google Drive > landsentry_exports (takes a few hours).
REM Run from the Landsentry-main folder:   scripts\run_exports.bat

REM Kodagu 2018 (all inventory polygons + ~1 km margin)
python scripts\gee_export_event.py --event kodagu2018 --bbox 75.45,12.37,75.85,12.70 --event_date 2018-08-08 --pre_days 210 --post_start 2018-09-01 --post_end 2018-12-31 --out_dir exports\kodagu2018 --to_drive

REM Kerala 2018, Idukki (1,442 inventory points)
python scripts\gee_export_event.py --event kerala2018_idukki --bbox 76.86,9.83,77.08,10.19 --event_date 2018-08-08 --pre_days 210 --post_start 2018-09-01 --post_end 2018-12-31 --out_dir exports\kerala2018_idukki --to_drive

REM Kerala 2018, Palakkad (303 inventory points, larger landslides)
python scripts\gee_export_event.py --event kerala2018_palakkad --bbox 76.62,10.41,76.81,10.59 --event_date 2018-08-08 --pre_days 210 --post_start 2018-09-01 --post_end 2018-12-31 --out_dir exports\kerala2018_palakkad --to_drive

REM Wayanad 2024 (whole debris flow + margin)
python scripts\gee_export_event.py --event wayanad2024 --bbox 76.12,11.455,76.18,11.52 --event_date 2024-07-30 --pre_days 210 --post_start 2024-09-15 --post_end 2024-12-31 --out_dir exports\wayanad2024 --to_drive

echo.
echo All export tasks submitted. Check progress at https://code.earthengine.google.com/tasks
pause
