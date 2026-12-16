# Askly SDTC — Kaggle AST/ADT repair

Your existing Tesla T4, Python packages, Tesseract and Internet settings can
be reused. **No dependency reinstallation is needed if your current notebook
already imports MiniLM, DeBERTa, tiktoken, and Tesseract successfully.**

## 1. Attach the corrected ZIP as a new private Kaggle dataset

Upload the ZIP into a private Kaggle dataset (e.g. askly-sdtc-ast-adt-fixed).
Attach it using Add Input in your existing notebook. Keep the old project and
your 18-file test dataset attached.

## 2. Run this cell to copy the corrected project

The following handles either an extracted dataset or a ZIP-containing one.
It does not modify your previous working project.

    from pathlib import Path
    import shutil, zipfile, sys, subprocess

    root = Path('/kaggle/input')
    target = Path('/kaggle/working/Askly_SDTC_AST_ADT_Fixed')
    sources = sorted(root.rglob('kaggle_benchmark.py'))
    if sources:
        source = sources[0].parent
    else:
        archives = sorted(root.rglob('Askly_SDTC_AST_ADT_Kaggle_Fixed.zip'))
        assert len(archives) == 1, "Attach the new corrected ZIP dataset first"
        stage = Path('/kaggle/working/Askly_SDTC_AST_ADT_extract')
        with zipfile.ZipFile(archives[0]) as z:
            z.extractall(stage)
        source = stage / 'Askly_SDTC_One_Go'
    shutil.copytree(source, target, dirs_exist_ok=True)
    assert (target / 'kaggle_benchmark.py').exists()
    print("Corrected project:", target)

## 3. Run the real model smoke check

A fresh subprocess uses new source rather than old cached imports. Run:

    subprocess.run([sys.executable, str(target/'kaggle_benchmark.py'),
                    '--smoke-only'], cwd=target, check=True)

This prints actual checkpoint devices, NLI labels, positive/negative pair
checks, and measured real-model fixture results. A failed pair decision is
reported rather than hidden.

## 4. Test Software Project Management PDF first

    pdf = next(p for p in Path('/kaggle/input').rglob('*.pdf')
               if 'Software Project Management' in p.name)
    print(pdf)
    subprocess.run([sys.executable, str(target/'kaggle_benchmark.py'),
                    '--file', str(pdf),
                    '--out', '/kaggle/working/askly_spm_results'],
                    cwd=target, check=True)

The benchmark performs conversion, OCR, canonical AST/ADT, exact and neural
factoring, token-cost selection, and routing audit. Results are automatically
written after each file.

## 5. Benchmark your 18 test files

If all 18 documents are in the same dataset folder:

    test_root = pdf.parent
    print('Files:', len([p for p in test_root.rglob('*') if p.is_file()]))
    subprocess.run([sys.executable, str(target/'kaggle_benchmark.py'),
                    '--root', str(test_root),
                    '--out', '/kaggle/working/askly_all_results'],
                    cwd=target, check=True)

If your documents have nested folders, set test_root to the common root of
the test dataset, not the project source dataset.

    import pandas as pd
    display(pd.read_csv('/kaggle/working/askly_all_results/results.csv'))

Each result subfolder contains model_ready.md (actual selected routing input),
canonical.md (complete converted content), and manifest.json (full diagnostics).

## Regression tests

    subprocess.run([sys.executable, '-m', 'pytest', '-q'], cwd=target, check=True)

Unit tests intentionally avoid checkpoint downloads and use controlled
test doubles. Step 3 and the full benchmark use real checkpoints.

## What changed

- Markdown CommonMark AST source spans now identify complete multiline
  paragraphs and simple unordered list items. Code, inline links, tables,
  HTML, image and quoted OCR nodes are protected. Exact List/Map factoring can
  also reuse identical soft-wrapped lines without relocating their content.
- The neural path no longer rejects whole documents over 500 candidate lines.
  All eligible exact AST content is processed. Up to 8,192 distinct blocks are
  embedded; if exceeded, neural sampling is explicitly reported.
- MiniLM compares candidates sharing structural context and numeric/identifier
  signatures, with configurable similarity threshold default 0.80, eight
  neighbors per block, and 128-row similarity batches. DeBERTa requires
  bidirectional entailment >= 0.95 and contradiction <= 0.02 using the
  checkpoint's actual label mapping. No silent model-input truncation.
- At most 256 pair comparisons, 512 directed NLI checks, and only directly
  validated representative-member groups. Reference labels remain in their
  original positions; no transitive merging. Full output token cost includes
  reference definitions and explanation. Neural candidate must beat exact-only.
- Prompts and Markdown/TXT require particularly strong wording preservation:
  they use exact reference factoring; neural candidates can be checked but
  paraphrase substitutions are not applied. Source-code files bypass these
  transformations. The original file and canonical Markdown are retained.
- PDF raster previews beyond page 25 are no longer silently omitted.
  A one-megapixel per-page resolution bound limits allocation; visual fidelity
  to the original is not claimed. Generated image aliases and bytes remain
  separate from text tokens. User-authored alt text is not removed by default.
- The new route mode=canonical returns the complete converted Markdown without
  shared references. Use it for strict source wording and answer-quality checks.

## Measurements and limitations

The benchmark reports true cl100k_base text counts when tiktoken is loaded,
otherwise clearly labeled estimates. Compare markdown_tokens and
model_ready_tokens, not ADT transport or ZIP bytes. The neural incremental
saving is measured beyond the best exact-only AST/ADT candidate.

A 0% saving can be appropriate for unique text. A fixed 5%, 50% or 70% is not
guaranteed. Exact canonical reconstruction does not prove downstream model
interpretation. Neural paraphrases are probabilistically validated, not
mathematically proven equivalent. OCR remains unverified. Vision tokens depend
on the downstream model and are not estimated using image file size.

Time complexity of neural retrieval is O(n²d) in the worst case for n embeddings
of dimension d. Its score storage is bounded to batches of 128 rows instead
of one n-by-n matrix, with up to eight stored neighbor edges per block. Unit
tests include a 1,400-block case, NLI label order, rejection of changed numbers,
non-transitive grouping, OCR/code protection and PDF previews after page 25.
