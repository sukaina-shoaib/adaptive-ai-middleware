# Safe Code References and OCR Fix

## Critical change: protect executable code

Experimental model-readable ADT references are **disabled for code files and all Markdown with fenced literal/code blocks**. This is intentional: replacing substrings inside f-strings, JS templates, SQL strings, JSON, or comments may preserve codec round trips but make prompts unreliable for downstream language models. Source code continues to use reversible ADT structural transport; it is not rewritten by the glossary encoder. Native Python AST rewrite remains optional and uses independent safety checks.

## OCR on Windows

1. Start Askly once with `START_WINDOWS.cmd` and make sure the virtual environment exists.
2. Run `INSTALL_OCR_WINDOWS.cmd` to install the Python `pytesseract` adapter without pip cache. It cannot install the native Tesseract executable.
3. Install native Tesseract OCR separately from a trusted installer. When not on PATH, set `TESSERACT_CMD` to the path of `tesseract.exe` before launching Askly.
4. Run `CHECK_OCR_WINDOWS.cmd` to test installation and a simple recognition example.
5. Restart the web service; enable the OCR checkbox **before uploading** an image or scanned PDF.

OCR accuracy can be incomplete. The original file and image assets are preserved, and OCR text should be reviewed before using as an authoritative source.

## Limitations

Token counts use `word_punctuation_estimate` unless optional `tiktoken` is installed, and `cl100k_base` is not a guarantee of actual provider billing. Model-answer equivalence and complete routing integration require external service evaluation. Image references are not equivalent to image-token cost. Code beyond Python is losslessly parsed/retained; no universal semantic-rewrite engine is claimed.
