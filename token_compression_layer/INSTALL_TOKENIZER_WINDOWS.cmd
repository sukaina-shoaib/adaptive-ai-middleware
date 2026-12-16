@echo off
setlocal
cd /d "%~dp0"
if defined ASKLY_VENV_DIR (set "VENV_DIR=%ASKLY_VENV_DIR%") else (set "VENV_DIR=%~dp0.venv")
if not exist "%VENV_DIR%\Scripts\python.exe" (
 echo [ERROR] Run START_WINDOWS.cmd to set up Askly first.
 exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -m pip install --no-cache-dir tiktoken
if errorlevel 1 exit /b 1
"%VENV_DIR%\Scripts\python.exe" -c "from askly_layer.tokenizer import TokenCounter; t=TokenCounter(); print('Tokenizer:',t.name,' exact:',t.exact); assert t.exact"
