# Askly OCR and document preservation update

## Fixed

- Optional OCR now handles raster screenshots embedded inside DOCX (including inline and unanchored image media) and PPTX picture shapes, not only raw images/scanned PDF pages.
- PDF embedded screenshots can be OCR'd when their page also has native text; textless/scanned PDF pages continue using page-level OCR.
- Repeated embedded image bytes are OCR'd only once per document to avoid inflating the model prompt with identical recognized text.
- OCR-transcribed text is explicitly marked **unverified**. Original images remain available to Model Routing, and original source bytes remain in the full ZIP.
- OCR requires both the Python `pytesseract` package and the separate native Tesseract executable; `FIX_OCR_WINDOWS.cmd` installs the Python package in the same virtual environment as Askly and checks the native executable.
- The UI displays how many image/page OCR transcripts were extracted for each job.
- PDF vector-page audit warns about raster previews accurately when they were rendered.
- Markdown conversion remains fully inside SDTC / Token Compression; Input Processing need not convert files to Markdown.

## Validation

- 118 automated tests passing, including actual OCR of embedded generated DOCX/PPTX screenshots.
- An available real sample `C- LAB-6 habiba.docx` yielded 24 OCR transcripts and exact converted Markdown reconstruction in the current environment. OCR text recognition itself remains unverified against each original screenshot.
- If `AST/ADT-only` token savings are 0%, this is valid for inputs without profitable structural redundancy. Zero should never be "fixed" by removing important details or using text substitutions inside executable code.
- Image file-size / ZIP savings are **not** model-token savings. Real semantic equivalence of AI answers requires a downstream model test.

## Run on Windows

1. Extract ZIP to a fresh directory, enter `Askly_SDTC_One_Go`.
2. Start `START_WINDOWS.cmd` at least once to create the environment, then stop Askly (`Ctrl+C`).
3. Install native Tesseract OCR if absent and English traineddata.
4. Run `FIX_OCR_WINDOWS.cmd` (PowerShell `./FIX_OCR_WINDOWS.cmd`). It installs `pytesseract` and performs actual OCR on an image.
5. Restart `START_WINDOWS.cmd`; enable **OCR**; re-upload DOCX/PPTX/PDF/PNG; inspect the `OCR transcription (unverified)` passages and compare them to images.

See `OCR_FIX_INSTRUCTIONS.md` for details and custom install paths.
