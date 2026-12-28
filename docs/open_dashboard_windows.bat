@echo off
REM Double-click to open the dashboard. Keep this window open while you use it.
cd /d "%~dp0"
set PORT=8000
where py >nul 2>nul && (set PY=py) || (set PY=python)
start "" http://localhost:%PORT%/index.html
echo Dashboard running at http://localhost:%PORT%  -  close this window to stop it.
%PY% -m http.server %PORT%
if errorlevel 1 (echo. & echo Python was not found. Install it from https://www.python.org/downloads/ and tick "Add python.exe to PATH". & pause)
