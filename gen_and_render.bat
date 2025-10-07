@echo off
call setenv.bat
echo [1/2] Generate prompts for %ROUND%
%PY% scripts\gen_prompts.py ^
  --vocab %VOCAB% ^
  --out_file %OUT_PROMPTS% ^
  --negative_out %OUT_NEG% ^
  --negative_keys negative_common,negative_faces,negative_artifacts ^
  --n %N% ^
  --min_per_cat 1 --max_per_cat 2 ^
  --all_random --dedup ^
  --state_out %OUT_STATE% ^
  --max_tokens %MAXTOK% --max_tokens_neg %MAXTOK_NEG%

echo [2/2] Render images for %ROUND%
%PY% -u scripts\generate_images.py ^
  --prompts %OUT_PROMPTS% ^
  --negatives %OUT_NEG% ^
  --model %MODEL% ^
  --out_dir %IMG_DIR% ^
  --csv_out %META_CSV% ^
  --steps %STEPS% ^
  --guidance %GUIDANCE% ^
  --width %WIDTH% --height %HEIGHT% ^
  --per_prompt 1 ^
  --seed %SEED%
