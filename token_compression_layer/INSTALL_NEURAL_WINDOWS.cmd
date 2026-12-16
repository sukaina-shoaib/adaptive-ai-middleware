@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo ERROR: Run START_WINDOWS.cmd once first to create .venv.
  exit /b 1
)
".venv\Scripts\python.exe" -m pip install -r requirements-neural.txt
if errorlevel 1 exit /b 1
echo Neural dependencies installed. First inference downloads model weights and requires Internet.
".venv\Scripts\python.exe" -c "from askly_layer.neural_factoring import _models; _models(); print('MiniLM and DeBERTa loaded')"
if errorlevel 1 exit /b 1
echo SUCCESS: Restart Askly using START_WINDOWS.cmd
