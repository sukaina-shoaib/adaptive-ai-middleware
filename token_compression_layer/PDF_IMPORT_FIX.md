# PDF import repair

The previous layer used `import fitz`. On a damaged/incomplete PyMuPDF installation, its internal `mupdf` extension was missing, producing `No module named mupdf` on PDF uploads.

Changes:
- Both PDF extraction and PDF image collection now use the canonical `import pymupdf as fitz` import.
- PyMuPDF version floor increased to 1.24.4, which provides the `pymupdf` import.
- Windows launcher checks that `pymupdf` actually imports; if not, it force-reinstalls its wheel from the Python package index using `--no-cache-dir`.
- Other file types, AST/ADT compression, ZIP and model handoff remain unchanged.

If manual repair is needed, run from the project directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y PyMuPDF
.\.venv\Scripts\python.exe -m pip install --no-cache-dir --force-reinstall PyMuPDF
.\.venv\Scripts\python.exe -c "import pymupdf; print(pymupdf.VersionBind)"
```

For a scanned PDF you may also need Tesseract separately if OCR is requested. A normal text PDF does not require Tesseract.
