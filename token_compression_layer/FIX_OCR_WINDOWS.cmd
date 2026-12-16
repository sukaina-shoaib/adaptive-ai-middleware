@echo off
setlocal
cd /d "%~dp0"
echo Askly OCR setup: first install native Tesseract OCR from a trusted installer.
echo For Windows it is commonly installed to C:\Program Files\Tesseract-OCR\tesseract.exe
echo.
call "%~dp0INSTALL_OCR_WINDOWS.cmd"
if errorlevel 1 exit /b 1
echo.
echo If OCR is still unavailable, install native Tesseract and run CHECK_OCR_WINDOWS.cmd again.
