@echo off
call setenv.bat

REM --- Switch to the next round ---
set PREV_ROUND=%ROUND%
set ROUND=%NEXT_ROUND%

set OUT_PROMPTS=outputs\%ROUND%_prompts.txt
set OUT_NEG=outputs\%ROUND%_negative.txt
set OUT_STATE=outputs\%ROUND%_state.csv
set IMG_DIR=data\%ROUND%_images
set META_CSV=data\%ROUND%_meta.csv

@echo [1/2] Mutate prompts from %PREV_ROUND% -> %ROUND%
%PY% scripts\gen_prompts.py ^
  --vocab %VOCAB% ^
  --out_file %OUT_PROMPTS% ^
  --negative_out %OUT_NEG% ^
  --negative_keys negative_common,negative_faces,negative_artifacts,negative_deformities ^
  --n %N% ^
  --seed %SEED% ^
  --mode mutate ^
  --input_prompts outputs\%PREV_ROUND%_prompts.txt ^
  --token_scores %TOKEN_SCORES% ^
  --score_threshold %SCORE_THRESHOLD% ^
  --replace_ratio %REPLACE_RATIO% ^
  --dedup ^
  --state_out %OUT_STATE% ^
  --max_tokens %MAXTOK% ^
  --max_tokens_neg %MAXTOK_NEG%

echo [2/2] Render images for %ROUND%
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