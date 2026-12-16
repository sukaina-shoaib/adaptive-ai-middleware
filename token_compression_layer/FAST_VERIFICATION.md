# Fast10 verification (16 December 2026)

- Python test suite: **153 passed** (includes previous 145 tests and eight new fast-profile tests).
- Exact tokenizer: cl100k_base via tiktoken.
- Full OCR benchmark on two actual supplied documents, eight OCR workers, local CPU environment; no installed sentence-transformers/checkpoints here. Neural status is explicitly unavailable when eligible neural work is attempted. The prior Kaggle T4 test is the user-provided comparator, not a measurement in this runtime.

| File | Markdown tokens | Routed tokens | Reduction | OCR tasks | Accepted OCR transcripts | Local elapsed | Within 10 s |
|---|---:|---:|---:|---:|---:|---:|---|
| Askly_Complete.docx | 40,751 | 37,205 | 8.70% | 114 | 86 | 21.430 s | No |
| DWDM ASSIGNMENT.pdf | 4,005 | 3,233 | 19.28% | 60 | 33 | 12.693 s | No |
| Combined | 44,756 | 40,438 | 9.65% | 174 | 119 | 34.123 s | 0/2 |

Both files verified canonical round-trip, phrase expansion and actual dispatch matching model-ready text. The report's model-ready selection alone took 2.215 s, and the DWDM PDF's 0.134 s. OCR/native conversion accounted for 17.788 s and 12.291 s respectively. The local Word OCR-disabled comparison retained 26,080 → 23,833 tokens (8.62%) and took 4.64 s versus 20.17 s on the previous local version, measured before the final expanded-label change; neither comparison included OCR. These times are not a claim of all-file ten-second completion. Real 18-file Kaggle run with OCR and real checkpoints is required for the final benchmark and any claim about overall improvement. Image token usage, source layout preservation, downstream answer equivalence, and OCR recognition correctness are not implied by the canonical round-trip result.

The fast benchmark CSV and total JSON contain the actual timing flags; the API reports processing if still incomplete after its bounded wait. Full original source files can be downloaded from each job's full export; none of the user's test inputs or extracted content is included in this software ZIP.
