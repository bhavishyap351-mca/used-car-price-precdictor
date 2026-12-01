@echo off
REM One-click launcher for Windows. Just double-click this file.
cd /d "%~dp0"

REM 1) Find Python
set PY=
where py >nul 2>nul && set PY=py -3
if "%PY%"=="" (where python >nul 2>nul && set PY=python)
if "%PY%"=="" (
  echo Python was not found.
  echo Install Python 3.9 or newer from https://www.python.org/downloads/
  echo IMPORTANT: tick "Add Python to PATH" in the installer, then double-click run.bat again.
  pause
  exit /b 1
)

REM 2) Create a private environment (first time only)
if not exist venv (
  echo Creating environment - first time only...
  %PY% -m venv venv
  if errorlevel 1 ( echo Could not create the environment. & pause & exit /b 1 )
)
call venv\Scripts\activate.bat

REM 3) Install the libraries (first time only)
if not exist venv\.installed (
  echo Installing libraries - first time only, takes 1-3 minutes...
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt
  if errorlevel 1 ( echo Install failed. Check your internet connection and run again. & pause & exit /b 1 )
  echo done> venv\.installed
)

REM 4) Skip Streamlit's first-run email question
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
  mkdir "%USERPROFILE%\.streamlit" 2>nul
  (echo [general]& echo email = "") > "%USERPROFILE%\.streamlit\credentials.toml"
)

REM 5) Start the app (opens in your browser at http://localhost:8501)
echo Starting the app. Close this window to stop it.
python -m streamlit run app.py
pause
