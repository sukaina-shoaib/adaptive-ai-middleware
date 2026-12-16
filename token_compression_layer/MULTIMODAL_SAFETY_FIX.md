# Askly multimodal safety fix

- Model-readability: the complete converted Markdown is compared to its alias-shortened representation using the same tokenizer/estimator. If aliases increase estimated tokens, the original links are kept and package paths follow the selected names. No fake positive savings are reported.
- OCR health: GET /v1/health and job summaries report `ocr.available`/`ocr_status.available`. `pytesseract` and the separate native Tesseract executable must both exist. If OCR is missing, no text is invented; image bytes remain available.
- Model routing: GET /v1/jobs/{job_id}/dispatch?include_image_data=true includes per-image base64 and data_url alongside relative asset URL, MIME and hash. The router must adapt this to provider-specific vision input. No AI or RAG model is invoked in compression. The ordinary endpoint avoids base64 overhead by default. Files above 10 MB require asset retrieval. Image *token* cost is not measured here.
- Honest packaging: compress/file and compress/text report `package_is_smaller_than_source` and `recommended_transfer`. A JPEG ZIP may be bigger, so use the original or direct image API in that case.
- Pure image text token counts only cover the Markdown image reference, not what a vision model bills for image input.
- AST/ADT exact transport still reconstructs extracted Markdown only; DOCX/PPTX/PDF visual equivalence is not claimed.

Test: `.venv\Scripts\python.exe -m pytest -q` on Windows after setup.
