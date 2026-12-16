"""Check Tesseract availability without downloading or running any AI model."""
from __future__ import annotations
import shutil
import os
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=1)
def ocr_status() -> dict:
    try:
        import pytesseract
    except ImportError:
        return {"available": False, "reason": "pytesseract Python package not installed", "installation": "pip install pytesseract; install Tesseract OCR separately"}
    binary = os.environ.get('TESSERACT_CMD') or getattr(pytesseract.pytesseract, 'tesseract_cmd', 'tesseract')
    # Windows installers often do not add the native program to PATH.
    if not shutil.which(str(binary)) and os.name == 'nt':
        candidates = [Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'Tesseract-OCR' / 'tesseract.exe',
                      Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Tesseract-OCR' / 'tesseract.exe',
                      Path(os.environ.get('LOCALAPPDATA', r'C:\Users\Public\AppData\Local')) / 'Programs' / 'Tesseract-OCR' / 'tesseract.exe']
        for candidate in candidates:
            if candidate.is_file():
                binary = str(candidate)
                break
    if not shutil.which(str(binary)) and not Path(str(binary)).is_file():
        return {"available": False, "reason": "Tesseract executable not found on PATH", "installation": "Install Tesseract OCR and add its directory to PATH; restart Askly"}
    try:
        pytesseract.pytesseract.tesseract_cmd = str(binary)
        return {"available": True, "version": str(pytesseract.get_tesseract_version()),
                "executable": str(binary), "recognition_verified": False}
    except Exception as exc:
        return {"available": False, "reason": f"Tesseract not usable: {type(exc).__name__}", "installation": "Check native Tesseract OCR installation"}
