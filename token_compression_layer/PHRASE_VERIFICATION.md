# Measured verification on local CPU

The 18-file Kaggle result supplied by the user was 105,836 to 101,266 text
tokens (4.32%). This release has NOT rerun that exact aggregate.

- 145 automated tests passed, including new AST phrase factoring, exact
  expansion, protected code and links, table/OCR, collision, CRLF, and layout
  tests. Real MiniLM/DeBERTa checkpoints were not executed in local tests;
  they are unchanged from the previously successful T4 benchmark.
- Real Askly_Complete.docx, retrieved from the user's Library, full native
  conversion with OCR disabled, exact cl100k_base. Previous exact-only
  route on the same canonical input: 26,080 -> 25,660 (1.61%). New route:
  26,080 -> 23,833 (8.62%); 1,827 additional tokens saved; 226 phrase groups.
  Canonical reconstruction verified. Not directly comparable with the prior
  OCR-enabled GPU benchmark (40,781 tokens).
- Same actual DOCX, plain native paragraphs only (not complete converted
  document): 22,442 -> 20,657 (7.95%); previous exact block route unchanged.
- Synthetic 100-section repeated-phrase fixture: 4,600 -> 2,449 (46.76%),
  four phrase factors, 600 occurrences. Exact expansion passed.
- DWDM ASSIGNMENT.pdf with OCR disabled: 960 -> 780 (18.75%); identical to
  previous exact route; no additional profitable phrase factor in that sample.
- Asset packaging on the same report: earlier in this revision 69.227 s,
  after bounded fast lossless image encoding 10.006 s. Overall local native
  conversion + codec + model-ready comparison ~20.171 s in final run. These
  timings are local observations, not a promise for Kaggle or OCR-heavy files.

The output is a readable self-contained glossary plus Markdown. Exact expansion
of that glossary restores its input, which can be a layout-normalized or
neural-consolidated candidate. The canonical codec independently restores the
original converted Markdown exactly. Language-model response quality and visual
equivalence to the original document are not established by these checks.
