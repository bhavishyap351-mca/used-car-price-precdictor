#!/usr/bin/env bash
# One-command launcher for Mac / Linux.   Usage:  bash run.sh
cd "$(dirname "$0")" || exit 1

# 1) Find Python 3
PY=$(command -v python3 || command -v python)
if [ -z "$PY" ]; then
  echo "Python 3 was not found. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

# 2) Create a private environment (first time only)
if [ ! -d "venv" ]; then
  echo "Creating environment (first time only)..."
  "$PY" -m venv venv || { echo "Could not create the environment. On Ubuntu/Debian run: sudo apt install python3-venv"; exit 1; }
fi
source venv/bin/activate

# 3) Install the libraries (first time only; later runs skip this)
if [ ! -f "venv/.installed" ]; then
  echo "Installing libraries (first time only, takes 1-3 minutes)..."
  python -m pip install --upgrade pip -q
  python -m pip install -r requirements.txt || { echo "Install failed. Check your internet connection and run again."; exit 1; }
  touch venv/.installed
fi

# 4) Skip Streamlit's first-run email question
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"

# 5) Start the app (it opens in your browser at http://localhost:8501)
echo "Starting the app... press Ctrl+C in this window to stop it."
python -m streamlit run app.py
