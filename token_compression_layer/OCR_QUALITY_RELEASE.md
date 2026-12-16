# Askly SDTC — conservative OCR quality safeguards

This release builds upon `Askly_SDTC_OCR_DOCX_PPTX_Fixed.zip` without changing the AST/ADT compression architecture or relocating Markdown conversion from SDTC.

## Improvements

- OCR now uses Tesseract's per-word confidence values (`image_to_data`) rather than always publishing the entire raw OCR transcript.
- The median of valid word confidences must be >= 60/100; additionally, for four or more words, no more than half may have confidence below 35/100. These are conservative engineering thresholds, **not** calibrated measures of actual OCR correctness.
- Low-confidence OCR is **not sent as model-ready text**, and a warning is shown instead. The source image remains available in the model-routing payload, so rejected text is not discarded from the original media.
- Small screenshots are enlarged moderately before OCR; grayscale and contrast enhancement aim to help recognition of printed UI text. No neural vision models are added.
- OCR that resembles code or commands is marked `possible code: indentation/syntax not verified`. OCR strings are not compiled or executed and must not be treated as authoritative syntax. The original image is the source of truth.
- OCR on scanned PDFs, Word/PPTX images, and image uploads uses the same quality gate. Exact Markdown reconstruction and image link integrity remain in force.

## Important limits

- Tesseract confidence is not a calibrated probability of correct transcription. High-confidence OCR can still be wrong, especially with handwriting, small icons, URLs, code punctuation, and mixed-language screenshots.
- Rejected OCR can reduce the total amount of model-readable text; the original source image must be routed to a vision-capable model if its contents are important. An image-only routing path without vision will miss the image contents.
- Confidence filtering does not correct source text, restore code indentation, prove meaning preservation, or improve the actual compression ratio automatically.
- 'Converted Markdown exact recovery' verifies reconstruction of *extracted* text, not pixel-exact PDF/Word/PPT visual equivalence.
- Do not report image ZIP byte reduction as token reduction. No AI-model answer-equivalence test was run.

## Windows

1. Extract the ZIP in a NEW folder.
2. Run `START_WINDOWS.cmd`, then stop with Ctrl+C if necessary.
3. Run `FIX_OCR_WINDOWS.cmd` if Tesseract/pytesseract was not installed in the NEW folder's `.venv`.
4. Run `CHECK_OCR_WINDOWS.cmd` and restart `START_WINDOWS.cmd`.
5. Enable OCR and re-upload the same document. Compare unverified OCR with original screenshots. Check warning messages for low-confidence results.

## Validation

`python -m pytest -q`: 123 passed in the authoring environment, including targeted quality-gate, image retention, and code warning cases. Windows has not been executed here.
