@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Askly AST ADT - Windows launcher

REM Prevent pip from filling the drive with wheel download caches.
set "PIP_NO_CACHE_DIR=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_INPUT=1"

REM Optional: set ASKLY_VENV_DIR=C:\AsklyPythonEnv to store packages on another drive.
if defined ASKLY_VENV_DIR (
    set "VENV_DIR=%ASKLY_VENV_DIR%"
) else (
    set "VENV_DIR=%~dp0.venv"
)

if exist "%VENV_DIR%\Scripts\python.exe" goto have_env

REM Prefer Python 3.12/3.11 with broad prebuilt wheel support.
set "PY_LAUNCHER="
where py >nul 2>&1
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_LAUNCHER=py -3.12"
)
if not defined PY_LAUNCHER (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.11 -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PY_LAUNCHER=py -3.11"
    )
)
if not defined PY_LAUNCHER (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.13 -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PY_LAUNCHER=py -3.13"
    )
)
if not defined PY_LAUNCHER (
    where py >nul 2>&1
    if not errorlevel 1 (
        py -3.10 -c "import sys" >nul 2>&1
        if not errorlevel 1 set "PY_LAUNCHER=py -3.10"
    )
)
if not defined PY_LAUNCHER (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_LAUNCHER=python"
)
if not defined PY_LAUNCHER (
    echo [ERROR] Python not found. Install Python 3.11 or 3.12 and retry.
    pause
    exit /b 1
)

echo Using Python launcher: %PY_LAUNCHER%
echo Creating environment: "%VENV_DIR%"
%PY_LAUNCHER% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [ERROR] Cannot create Python environment. Check free disk space and permissions.
    pause
    exit /b 1
)

:have_env
set "APP_PY=%VENV_DIR%\Scripts\python.exe"
echo Virtual environment: "%VENV_DIR%"
"%APP_PY%" -c "import sys; print('Python:', sys.version.split()[0])"
if errorlevel 1 (
    echo [ERROR] Virtual environment is incomplete. Remove the .venv folder or point ASKLY_VENV_DIR elsewhere.
    pause
    exit /b 1
)

REM Skip pip entirely when all required imports work.
"%APP_PY%" -c "import fastapi, uvicorn, multipart, pymupdf, docx, pptx, openpyxl, PIL, markdown_it; assert pymupdf.VersionBind" >nul 2>&1
if errorlevel 1 (
    echo Installing missing dependencies without pip download cache...
    "%APP_PY%" -m pip install --no-cache-dir --prefer-binary -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Dependency installation failed.
        echo If you saw Errno 28, free space on the environment drive, then run again.
        echo You can also set ASKLY_VENV_DIR to a location with enough space.
        pause
        exit /b 1
    )
)

"%APP_PY%" -c "import fastapi, uvicorn, multipart, pymupdf, docx, pptx, openpyxl, PIL, markdown_it; print('Dependencies ready, PyMuPDF', pymupdf.VersionBind)"
if errorlevel 1 (
    echo [ERROR] Dependencies are incomplete. Check the messages above.
    pause
    exit /b 1
)

echo.
echo Askly starting at http://127.0.0.1:8090/
"%APP_PY%" -m askly_layer
if errorlevel 1 (
    echo [ERROR] Askly stopped because of an error. See the traceback above.
    pause
    exit /b 1
)
pause
exit /b 0
