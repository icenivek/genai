@echo off
REM ========= General Settings =========
set PY=python
set ROUND=round16
set NEXT_ROUND=round17
set VOCAB=vocab\default_sexy.yaml
set MODEL=RunDiffusion/Juggernaut-XL-v9

REM --- Generation & Token Control ---
set N=100
set PER_PROMPT=3
set MAXTOK=72
set MAXTOK_NEG=68

REM --- Image Settings ---
set WIDTH=960
set HEIGHT=1280
set STEPS=24
set GUIDANCE=6.0

REM --- Seed ---
set SEED=20251003

REM --- Input/Output Paths (by ROUND) ---
set OUT_PROMPTS=outputs\%ROUND%_prompts.txt
set OUT_NEG=outputs\%ROUND%_negative.txt
set OUT_STATE=outputs\%ROUND%_state.csv
set IMG_DIR=data\%ROUND%_images
set META_CSV=data\%ROUND%_meta.csv

REM --- Labeling Output ---
set PAIRS_CSV=data\pairs\pairs_all.csv

REM --- Training & Scoring ---
set FEAT_CACHE=cache\clip_feats_%ROUND%.parquet
set MODEL_DIR=models
set SCORED_CSV=data\%ROUND%_scored.csv
set TOKEN_SCORES=outputs\token_scores.csv

REM --- Mutation Parameters ---
REM Score threshold: tokens below this score may be replaced.
set SCORE_THRESHOLD=0.1

REM Replace ratio: probability of replacing a token if it's below the threshold.
set REPLACE_RATIO=0.3