@echo off
cd /d "%~dp0"
title Table Watch

set PY=python
where python >nul 2>nul || set PY=py

%PY% -c "import streamlit, ultralytics, lap, imageio_ffmpeg" 2>nul
if errorlevel 1 (
  echo First start: installing what the app needs. This takes 5 to 15 minutes, only once.
  %PY% -m pip install -r requirements.txt
  if errorlevel 1 goto fail
)

echo Starting Table Watch. Your browser will open. Keep this window open while you use the app.
%PY% -m streamlit run app.py
pause
exit /b

:fail
echo.
echo Install failed. Take a screenshot of this window and send it.
pause
