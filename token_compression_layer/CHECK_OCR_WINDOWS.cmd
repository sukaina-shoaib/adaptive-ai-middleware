@echo off
setlocal
cd /d "%~dp0"
if defined ASKLY_VENV_DIR (set "VENV_DIR=%ASKLY_VENV_DIR%") else (set "VENV_DIR=%~dp0.venv")
if not exist "%VENV_DIR%\Scripts\python.exe" (
 echo ERROR: Run START_WINDOWS.cmd first.
 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" ocr_self_test.py
if errorlevel 1 (
 echo.
 echo OCR verification FAILED. Check native Tesseract and pytesseract.
 exit /b 1
)
echo OCR verification passed. Restart Askly and upload a document with OCR checked.
