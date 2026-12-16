# Kaggle: run Fast12 in one cell

1. Upload Askly_SDTC_AST_ADT_Fast12.zip as a new private input dataset. Keep the original 18 test documents attached.
2. Enable GPU and Internet. If a new session reset the environment, run the dependency installation and import checks from KAGGLE_RUN.md first.
3. Paste the cell below. It copies only the new version to a new writable directory, runs unit tests, warms both real models (smoke test), runs all documents, saves per-file Markdown and manifests, and displays actual ten-second completion flags.

```python
from pathlib import Path
import shutil, zipfile, subprocess, sys
import pandas as pd

root = Path('/kaggle/input')
target = Path('/kaggle/working/Askly_SDTC_Fast12')
out = Path('/kaggle/working/Askly_Fast12_Results')

markers = list(root.rglob('FAST12_UPGRADE.md'))
if markers:
    source = markers[0].parent
else:
    archive = next(root.rglob('Askly_SDTC_AST_ADT_Fast12.zip'))
    stage = Path('/kaggle/working/Askly_Fast12_extract')
    with zipfile.ZipFile(archive) as z:
        z.extractall(stage)
    source = stage / 'Askly_SDTC_One_Go'
shutil.copytree(source, target, dirs_exist_ok=True)
assert (target/'FAST12_UPGRADE.md').exists()

pdf = next(p for p in root.rglob('*.pdf')
           if 'Software Project Management' in p.name)
test_root = pdf.parent
print('Test folder:', test_root)

subprocess.run([sys.executable, '-m', 'pytest', '-q'],
               cwd=target, check=True)
subprocess.run([sys.executable, str(target/'kaggle_benchmark.py'),
                '--root', str(test_root), '--out', str(out),
                '--profile', 'fast', '--target-seconds', '10'],
               cwd=target, check=True)

df = pd.read_csv(out/'results.csv')
display(df[['file','markdown_tokens','model_ready_tokens',
            'reduction_percent','phrase_groups','exact_phrase_eligible_spans','ocr_cache_hits','code_ast_tokens_saved',
            'audio_method','audio_bytes_before','audio_bytes_after','audio_reduction_percent','audio_roundtrip','canonical_roundtrip','total_seconds','within_target']])
print((out/'totals.json').read_text())
shutil.make_archive(str(out), 'zip', root_dir=out)
print('Saved:', str(out)+'.zip')
```

If the test files are not all in the PDF's parent directory, change `test_root` to the dataset's common root. The final report should show 18 files. Download the result ZIP from Kaggle's output panel. The benchmark writes results.csv after every file, even if session interruption prevents the last file from completing. If interrupted, completed per-file data is still available while the notebook's working storage exists; a fully ended session may erase it unless you saved the output.

Fast does not guarantee every large OCR document finishes within 10 seconds. The benchmark records real completion times. The web API's bounded status workflow is separate from the benchmark. Do not disable OCR for the main comparison (different baseline).

For an audio test, attach an integer PCM WAV file to the test dataset. If it is
outside the document directory, run the same benchmark with `--file /path/to/sample.wav`
instead of `--root`. Audio payload byte savings are reported separately from
document text-token savings. Download the per-file audio.sdtca (or audio.wav)
from the benchmark output directory and decode it as documented in FAST12_UPGRADE.md.
