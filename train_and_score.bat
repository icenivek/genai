@echo off
call setenv.bat

echo [1/3] Train preference model
%PY% scripts\train_pref_model.py ^
  --feat_cache %FEAT_CACHE% ^
  --out_dir %MODEL_DIR% ^
  --epochs 30 ^
  --model_type mlp ^
  --hidden_dim 512 ^
  --lr 0.001

echo [2/3] Score all images
%PY% scripts\score_images.py ^
  --meta_csv %META_CSV% ^
  --out_csv %SCORED_CSV% ^
  --feat_cache %FEAT_CACHE% ^
  --use_cache

echo [3/3] Make token scores
%PY% scripts\make_token_scores.py ^
  --scored_csv %SCORED_CSV% ^
  --min_count 3 ^
  --out_csv %TOKEN_SCORES%
