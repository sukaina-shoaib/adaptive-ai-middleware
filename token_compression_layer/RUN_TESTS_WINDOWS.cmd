@echo off
setlocal
cd /d "%~dp0"
if defined ASKLY_VENV_DIR (set "VENV_DIR=%ASKLY_VENV_DIR%") else (set "VENV_DIR=%~dp0.venv")
if not exist "%VENV_DIR%\Scripts\python.exe" (
 echo [ERROR] Launch START_WINDOWS.cmd first to create the environment.
 pause
 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -m pip install --no-cache-dir pytest httpx
if errorlevel 1 (
 echo [ERROR] Test dependencies could not be installed. Check disk space.
 pause
 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -m pytest -q
if errorlevel 1 (
 echo [ERROR] Tests failed.
 pause
 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" benchmark_all.py
pause
