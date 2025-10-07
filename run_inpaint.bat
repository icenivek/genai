@echo off
call setenv.bat

REM --- 在這裡輸入您的詠唱 ---
set INPAINT_PROMPT="Cute face, eating penis, with a smile, she has black hair with bangs, on clear background, young and cute girl, icon"

echo [Step 2] Running Inpainting with the following prompt:
echo %INPAINT_PROMPT%
echo --------------------------------------------------

%PY% scripts\inpaint_image.py --model %MODEL% --prompt %INPAINT_PROMPT%