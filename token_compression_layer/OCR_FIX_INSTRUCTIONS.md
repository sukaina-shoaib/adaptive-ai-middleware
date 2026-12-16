# Askly OCR fix (Windows)

OCR runs inside the SDTC / Token Compression microservice. Input Processing does NOT convert documents to Markdown. Nothing here changes the external API endpoints.

1. Install the native **Tesseract OCR** Windows application from a trusted source. Install English language data. Common path: `C:\Program Files\Tesseract-OCR\tesseract.exe`.
2. Stop Askly (`Ctrl+C` in its terminal). In the extracted project directory run `FIX_OCR_WINDOWS.cmd` (PowerShell: `.\FIX_OCR_WINDOWS.cmd`). This installs `pytesseract` into Askly's **actual** virtual environment, then checks recognition on a synthetic image.
3. If your native Tesseract is in a custom location, set `$env:TESSERACT_CMD = 'D:\Tools\Tesseract-OCR\tesseract.exe'` before launching Askly from that same PowerShell window. Replace with the real executable path.
4. Start `START_WINDOWS.cmd`, check `http://127.0.0.1:8090/health`, enable OCR, and test the same DOCX. Text recognized in embedded screenshots will appear under `OCR transcription (unverified)` after the corresponding asset. Exact recognition must be checked manually against the screenshot.

OCR is optional, not a pretrained model added to the SDTC pipeline. When OCR is unavailable, images are still forwarded through the vision payload unchanged/pixel-preserved. Installed OCR cannot be activated remotely on your computer by this ZIP.

**Important:** A document's converted Markdown may have 0% AST/ADT reduction if it has little repeated structural text. That is the correct fallback, not a bug. Image byte-size savings are not AI prompt-token savings. Exact Markdown recovery does not mean lossless DOCX styling or guaranteed correct AI answers.
