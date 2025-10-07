@echo off
call setenv.bat

set ALL_SCORED_CSV=data\all_scored.csv
set ELITE_META_CSV=data\meta_elites.csv

echo [1/3] Scoring all images to identify the elites...
REM 為所有圖片統一評分
%PY% scripts\score_images.py --out_csv %ALL_SCORED_CSV%

IF ERRORLEVEL 1 (
    echo [ERROR] Scoring failed. Aborting.
    pause
    exit /b
)

echo [2/3] Filtering top 50%% images to create an elite pool...
REM 篩選出前 50% 的菁英
%PY% scripts\filter_by_percentile.py --scored_csv %ALL_SCORED_CSV% --meta_csv_dir data --out_csv %ELITE_META_CSV% --top_percent 0.5

IF ERRORLEVEL 1 (
    echo [ERROR] Filtering failed. Aborting.
    pause
    exit /b
)

echo [3/3] Launching Active Learning UI for ELITE images only...
REM 只對菁英圖片進行主動學習標註
%PY% scripts\pair_ui_offline.py --meta_csv %ELITE_META_CSV% --pair_strategy active_learning --scored_csv %ALL_SCORED_CSV%

echo [Done]