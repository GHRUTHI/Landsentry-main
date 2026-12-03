@echo off
REM Starts only the exports that did not start in the first run.
python scripts\gee_export_event.py --event kerala2018_palakkad --bbox 76.62,10.41,76.81,10.59 --event_date 2018-08-08 --pre_days 210 --post_start 2018-09-01 --post_end 2018-12-31 --out_dir exports\kerala2018_palakkad --to_drive --only sigma,post,slope
python scripts\gee_export_event.py --event wayanad2024 --bbox 76.12,11.455,76.18,11.52 --event_date 2024-07-30 --pre_days 210 --post_start 2024-09-15 --post_end 2024-12-31 --out_dir exports\wayanad2024 --to_drive
echo.
echo Done. Check https://code.earthengine.google.com/tasks
pause
