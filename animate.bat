@echo off
call setenv.bat

REM %1 允許你從命令列傳入第一個參數作為圖片路徑
set INPUT_IMG=%1

if "%INPUT_IMG%"=="" (
    echo [ERROR] Please provide the path to an input image.
    echo Usage: animate.bat path\to\your\image.png
    goto :eof
)

echo [START] Animating image: %INPUT_IMG%

%PY% scripts/generate_video.py --input_image %INPUT_IMG%

:eof