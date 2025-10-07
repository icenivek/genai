@echo off
call setenv.bat

set ALL_SCORED_CSV=data\all_scored.csv

echo [1/2] Active Learning: Scoring all images first...
%PY% scripts\score_images.py ^
  --out_csv %ALL_SCORED_CSV% ^
  --use_cache

IF ERRORLEVEL 1 (
    echo [ERROR] Scoring failed. Aborting.
    pause
    exit /b
)

echo [2/2] Launching Pair UI with Active Learning strategy...
%PY% scripts\pair_ui_offline.py ^
  --out_csv %PAIRS_CSV% ^
  --pair_strategy active_learning ^
  --scored_csv %ALL_SCORED_CSV% ^
  --max_pairs 10000 ^
  --seed %SEED%

echo [Done]