@echo off
setlocal
set PROFILE=%1

if /I "%PROFILE%"=="nsfw" (call config_nsfw.bat) else (call config_sfw.bat)

echo [Label] Starting: Label elite pairs for profile: %PROFILE%

set ALL_SCORED_CSV=data_%PROFILE%\all_scored.csv
set ELITE_META_CSV=data_%PROFILE%\meta_elites.csv

REM --- 步驟 1: 為所有圖片評分 ---
%PY% scripts\score_images.py --meta_csv "data_%PROFILE%\round*_meta.csv" --out_csv %ALL_SCORED_CSV% --model_dir %MODEL_DIR%
IF ERRORLEVEL 1 (echo [ERROR] Scoring failed. & goto :eof)

REM --- 步驟 2: 篩選出菁英圖片 ---
%PY% scripts\filter_by_percentile.py --scored_csv %ALL_SCORED_CSV% --meta_csv_dir "data_%PROFILE%" --out_csv %ELITE_META_CSV%
IF ERRORLEVEL 1 (echo [ERROR] Filtering failed. & goto :eof)

REM --- 步驟 3: 啟動標註介面 ---
%PY% scripts\pair_ui_offline.py --meta_csv %ELITE_META_CSV% --pair_strategy active_learning --scored_csv %ALL_SCORED_CSV% --out_csv %PAIRS_CSV%

echo [Done]
:eof
endlocal