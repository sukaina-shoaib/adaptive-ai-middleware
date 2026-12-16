# Verification record

Tested in the provided Python environment (Linux) using `python -m pytest -q`.

**18 tests passed**, covering Markdown AST repeated-section detection, exact ADT1 reconstruction, dictionary reference collisions, TXT/Markdown, syntax-preserving Python AST compaction, code-comment preservation, JSON/CSV, native PDF, DOCX, PPTX, XLSX formulas, image original preservation, ZIP integrity, API upload/export/decode, and unsupported formats.

## Real-file smoke tests

The tests below were **run against attached files** with **OCR off** and use `word_punctuation_estimate` because `tiktoken` was not installed. Bytes are UTF-8 sizes of the text representation, **not the size of a visually equivalent document**.

| File | Original bytes | Converted Markdown bytes | ADT output bytes | Estimated tokens before -> after |
|---|---:|---:|---:|---:|
| INTRODUCTION.docx | 23,991 | 12,235 | 12,235 | 2,226 -> 2,226 |
| C- LAB-6 habiba.docx | 1,665,660 | 3,023 | 2,940 | 723 -> 719 |
| SDTC_PDF_Test.pdf | 27,621 | 1,377 | 1,377 | 217 -> 217 |
| Pasted markdown(6).md | 11,743 | 11,743 | 11,703 | 2,498 -> 2,495 |

The Lab 06 Word source contains **24 media assets** retained in the original DOCX. Its Markdown does **not** contain the entire visual content. Its big file-byte drop is mostly the removal of image bytes in the *text-only* representation, not AST/ADT lossless multimodal compression.

A synthetic repetitive Markdown test passed exact reconstruction and showed reduction in both measured text bytes and estimated tokens. No forced compression is applied to unique documents.

## Unverified aspects

Full Windows execution, model-provider interpretation of shared dictionary references, end-to-end Askly routing integration, accurate OCR, and actual billed model tokens were **not tested**. The UI is a local FastAPI demo. Installing `tiktoken` is recommended before presenting exact BPE metrics.
