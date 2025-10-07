@echo off
REM ========= NSFW Project Settings =========
set PY=python
set ROUND=round1
set NEXT_ROUND=round2
set VOCAB=vocab\vocab_nsfw.yaml
set MODEL=RunDiffusion/Juggernaut-XL-v9

REM --- 生成數量與進化參數 ---
set N=100
set PER_PROMPT=1
set MAXTOK=72
set MAXTOK_NEG=68
set SCORE_THRESHOLD=0.1
set REPLACE_RATIO=0.3

REM --- 影像設定 ---
set WIDTH=960
set HEIGHT=1280
set STEPS=24
set GUIDANCE=6.0
set SEED=20251008

REM --- ★★★ 核心修改點：將所有路徑指向 nsfw 子資料夾 ★★★ ---
set OUT_PROMPTS=outputs_nsfw\%ROUND%_prompts.txt
set OUT_NEG=outputs_nsfw\%ROUND%_negative.txt
set OUT_STATE=outputs_nsfw\%ROUND%_state.csv
set IMG_DIR=data_nsfw\%ROUND%_images
set META_CSV=data_nsfw\%ROUND%_meta.csv

set PAIRS_CSV=data_nsfw\pairs\pairs_all.csv

set FEAT_CACHE=cache_nsfw\clip_feats_%ROUND%.parquet
set MODEL_DIR=models_nsfw
set SCORED_CSV=data_nsfw\%ROUND%_scored.csv
set TOKEN_SCORES=outputs_nsfw\token_scores.csv