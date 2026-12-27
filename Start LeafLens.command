#!/bin/bash
# macOS / Linux: double-click to start LeafLens. The browser opens by itself.
cd "$(dirname "$0")" || exit 1

stop() { echo; echo "  $1"; read -r -p "  Press Enter to close."; exit 1; }

# The first start on a new computer installs everything (about 2 GB, one time).
if ! .venv/bin/python -c "import sys, importlib.util as u; sys.exit(not all(u.find_spec(m) for m in ('fastapi', 'tensorflow', 'ultralytics', 'pillow_heif')))" 2>/dev/null; then
  if ! .venv/bin/python -c "" 2>/dev/null; then
    PYTHON="$(command -v python3.11 || command -v python3.12 || command -v python3.10)"
    [ -n "$PYTHON" ] || stop "Please install Python 3.11 from python.org, then try again."
    "$PYTHON" -m venv .venv || stop "Could not create the Python environment."
  fi
  echo "  First start: installing LeafLens. This takes about 10 minutes..."
  .venv/bin/python -m pip --version >/dev/null 2>&1 || .venv/bin/python -m ensurepip
  .venv/bin/python -m pip install -r requirements.txt \
    || stop "The installation failed. Check your internet connection and try again."
fi
.venv/bin/python -m src.api.main || stop "LeafLens stopped because of the error above."
