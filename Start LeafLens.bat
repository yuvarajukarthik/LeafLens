@echo off
rem Windows: double-click to start LeafLens. The browser opens by itself.
cd /d "%~dp0"
.venv\Scripts\python -c "import sys, importlib.util as u; sys.exit(not all(u.find_spec(m) for m in ('fastapi', 'tensorflow', 'ultralytics', 'pillow_heif')))" 2>nul && goto run

echo   First start: installing LeafLens. This takes about 10 minutes...
if not exist .venv\Scripts\python.exe py -3.11 -m venv .venv || goto nopython
.venv\Scripts\python -m pip install -r requirements.txt || goto failed

:run
.venv\Scripts\python -m src.api.main
if errorlevel 1 goto failed
exit /b

:nopython
echo   Please install Python 3.11 from python.org, then try again.
pause
exit /b 1

:failed
echo   Something went wrong. See the message above.
pause
exit /b 1
