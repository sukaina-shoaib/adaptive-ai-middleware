# One-cell upgrade and test on Kaggle

Attach the new ZIP as an input dataset. Keep your original 18 test files attached.
If your notebook session is still available and imports work, do NOT reinstall.
Run this Python cell (not in PowerShell):

```python
from pathlib import Path
import shutil, zipfile, subprocess, sys
root = Path('/kaggle/input')
target = Path('/kaggle/working/Askly_SDTC_Phrase_Optimized')
markers = list(root.rglob('PHRASE_UPGRADE.md'))
if markers:
    source = markers[0].parent
else:
    archive = next(root.rglob('Askly_SDTC_AST_ADT_Phrase_Optimized.zip'))
    stage = Path('/kaggle/working/phrase_upgrade_extract')
    with zipfile.ZipFile(archive) as z:
        z.extractall(stage)
    source = stage / 'Askly_SDTC_One_Go'
shutil.copytree(source, target, dirs_exist_ok=True)
assert (target / 'askly_layer/phrase_factoring.py').exists()

# Reuse previous outputs if they exist (fast A/B replay).
working = Path('/kaggle/working')
prior = next((p.parent for p in working.rglob('results.csv')
              if any(p.parent.rglob('canonical.md'))), None)
if prior:
    out = working / 'Askly_Phrase_Replay_Results'
    subprocess.run([sys.executable, str(target/'phrase_replay.py'),
                    '--previous', str(prior), '--out', str(out)],
                   cwd=target, check=True)
    import pandas as pd
    display(pd.read_csv(out/'replay_results.csv'))
else:
    print('Previous results unavailable. Run the full benchmark below.')
```

## Full 18-file benchmark

```python
pdf = next(p for p in Path('/kaggle/input').rglob('*.pdf')
           if 'Software Project Management' in p.name)
# If files were saved in subdirectories of one dataset, use its common root.
test_root = pdf.parent
out = Path('/kaggle/working/Askly_Phrase_Final_Results')
subprocess.run([sys.executable, str(target/'kaggle_benchmark.py'),
                '--root', str(test_root), '--out', str(out)],
               cwd=target, check=True)
import pandas as pd
df = pd.read_csv(out/'results.csv')
display(df[['file','markdown_tokens','model_ready_tokens','reduction_percent',
            'phrase_groups','phrase_tokens_saved','canonical_roundtrip','total_seconds']])
good = df[df['error'].fillna('') == '']
before = good.markdown_tokens.sum()
after = good.model_ready_tokens.sum()
print(f'Overall: {before} -> {after} = {(before-after)/before*100:.2f}%')
shutil.make_archive(str(out), 'zip', root_dir=out)
```

Save/download the CSV and result ZIP from Kaggle output before the session ends.
