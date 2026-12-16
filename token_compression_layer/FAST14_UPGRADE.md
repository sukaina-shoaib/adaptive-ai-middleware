# Fast14
Based on Fast13. Standalone image OCR quote blocks are now eligible for exact AST/ADT line factoring; MiniLM/DeBERTa candidate retrieval/validation remains automatic for eligible distinct lines, but semantic OCR rewrites are not applied because OCR is unverified. Code-like OCR quotes remain excluded. Original image bytes and canonical Markdown are retained. No forced token reduction or vision token estimates. Existing document and audio algorithms unchanged. OCR confidence medians are exposed for accepted transcripts.

Interactive: install requirements-dev.txt, requirements-neural.txt, pytesseract and gradio>=5,<7; install native Tesseract. Run python interactive_ui.py locally, or python interactive_ui.py --share on Kaggle (password printed; external link, avoid sensitive files). Existing browser UI also defaults OCR on and allows prompt mode selection.

Benchmark: run kaggle_fast14.py in Kaggle with original dataset and Fast14 ZIP attached. GPU and Internet enabled. Real model checkpoints and BPE must be verified on Kaggle. Local regression tests use existing test doubles and tokenizer fallback where necessary.
