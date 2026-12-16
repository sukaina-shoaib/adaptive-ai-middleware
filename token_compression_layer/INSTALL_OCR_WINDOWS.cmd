@echo off
setlocal
cd /d "%~dp0"
if defined ASKLY_VENV_DIR (set "VENV_DIR=%ASKLY_VENV_DIR%") else (set "VENV_DIR=%~dp0.venv")
if not exist "%VENV_DIR%\Scripts\python.exe" (
 echo ERROR: Start Askly with START_WINDOWS.cmd first to create the .venv environment.
 exit /b 1
)
echo Installing OCR adapter into the SAME Python environment used by Askly...
"%VENV_DIR%\Scripts\python.exe" -m pip install --no-cache-dir pytesseract
if errorlevel 1 (
 echo ERROR: pytesseract installation failed. Check disk space / network.
 exit /b 1
)
echo.
echo The native Tesseract OCR program must also be installed on Windows.
echo If it is installed in C:\Program Files\Tesseract-OCR, detection is automatic.
echo Otherwise set TESSERACT_CMD to the full tesseract.exe path before starting Askly.
echo Restart the Askly server after installation.
echo.
call "%~dp0CHECK_OCR_WINDOWS.cmd"
