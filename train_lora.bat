@echo off
call setenv.bat

echo [START] Starting DPO LoRA training for the main model...

accelerate launch scripts/train_dpo_lora.py ^
    --model_id %MODEL% ^
    --pairs_csv %PAIRS_CSV% ^
    --output_dir "models/dpo_lora" ^
    --learning_rate 1e-5 ^
    --max_train_steps 500 ^
    --lora_rank 64

echo [DONE] Training complete. The LoRA adapter is saved in models/dpo_lora/
pause