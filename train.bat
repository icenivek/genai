@echo off
setlocal
set PROFILE=%1

if /I "%PROFILE%"=="nsfw" (call config_nsfw.bat) else (call config_sfw.bat)

echo [Train] Starting: Train and score for profile: %PROFILE%

REM --- 步驟 1: 訓練偏好模型 ---
echo [1/3] Training preference model...
%PY% scripts\train_pref_model.py --pairs_dir "data_%PROFILE%\pairs" --meta_dir "data_%PROFILE%" --feat_cache %FEAT_CACHE% --out_dir %MODEL_DIR%
IF ERRORLEVEL 1 (echo [ERROR] Preference model training failed. & goto :eof)

REM --- 步驟 2: 為當前回合的圖片評分 ---
echo [2/3] Scoring images for current round...
%PY% scripts\score_images.py --meta_csv %META_CSV% --out_csv %SCORED_CSV% --model_dir %MODEL_DIR%
IF ERRORLEVEL 1 (echo [ERROR] Scoring failed. & goto :eof)

REM --- 步驟 3: 更新 Token 分數 ---
echo [3/3] Making new token scores...
%PY% scripts\make_token_scores.py --scored_csv %SCORED_CSV% --out_csv %TOKEN_SCORES% --vocab %VOCAB%

echo [Done]
:eof
endlocal