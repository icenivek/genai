@echo off
setlocal
set PROFILE=%1

if /I "%PROFILE%"=="nsfw" (call config_nsfw.bat) else (call config_sfw.bat)

echo [Generate] Starting: Generate new images for Round %ROUND%
echo [Generate] Using profile: %PROFILE%

%PY% scripts\gen_prompts.py ^
    --n %N% ^
    --vocab %VOCAB% ^
    --out_file %OUT_PROMPTS% ^
    --negative_out %OUT_NEG% ^
    --negative_keys "negative_common,negative_censorship,negative_quality,negative_solo_male" ^
    --dedup ^
    REM --- ★★★ 使用新的參數來控制「多選題」的密度 ★★★ ---
    --min_per_multi 1 ^
    --max_per_multi 2

IF ERRORLEVEL 1 (echo [ERROR] Prompt generation failed. & goto :eof)

%PY% -u scripts\generate_images.py ^
    --prompts %OUT_PROMPTS% ^
    --negatives %OUT_NEG% ^
    --model %MODEL% ^
    --out_dir %IMG_DIR% ^
    --csv_out %META_CSV% ^
    --pref_model %MODEL_DIR% ^
    --steps %STEPS% ^
    --guidance %GUIDANCE% ^
    --width %WIDTH% ^
    --height %HEIGHT% ^
    --per_prompt %PER_PROMPT% ^
    --seed %SEED%

echo [Done]
:eof
endlocal