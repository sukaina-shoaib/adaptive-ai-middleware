# Fast13 Kaggle run — one cell

Attach Askly_SDTC_AST_ADT_Fast13.zip and the test documents, enable GPU and
Internet. This cell reuses the previous six prompt test files if present, or
creates the same test cases; it explicitly marks prompts rather than relying on
filename heuristics. WAV is generated only when no real WAV or previous sample
exists. The benchmark runs real checkpoints, reports actual completed times
and preserves separate audio byte metrics.

```python
from pathlib import Path
import shutil, zipfile, subprocess, sys, json, wave, math, struct
from datetime import datetime
import pandas as pd
from IPython.display import display

root=Path('/kaggle/input')
work=Path('/kaggle/working')
run=datetime.now().strftime('%Y%m%d_%H%M%S')
target=work/f'Askly_SDTC_Fast13_{run}'
out=work/f'Fast13_Results_{run}'
stage=work/f'Fast13_extract_{run}'

archives=list(root.rglob('Askly_SDTC_AST_ADT_Fast13.zip'))
markers=list(root.rglob('FAST13_UPGRADE.md'))
if archives:
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(stage)
    source=stage/'Askly_SDTC_One_Go'
elif markers:
    source=markers[0].parent
else:
    raise FileNotFoundError('Attach Fast13 ZIP first')
shutil.copytree(source,target)
assert (target/'FAST13_UPGRADE.md').exists()

subprocess.run([sys.executable,'-m','pip','install','-q',
                '-r',str(target/'requirements-dev.txt'),
                '-r',str(target/'requirements-neural.txt'),'pytesseract'],check=True)
if not shutil.which('tesseract'):
    subprocess.run(['apt-get','update','-qq'],check=True)
    subprocess.run(['apt-get','install','-y','tesseract-ocr'],check=True)
subprocess.run([sys.executable,'-m','pytest','-q'],cwd=target,check=True)

ext=set(json.loads(subprocess.check_output(
    [sys.executable,'-c','import json; from kaggle_benchmark import EXTENSIONS; print(json.dumps(sorted(EXTENSIONS)))'],
    cwd=target,text=True)))
anchors=list(root.rglob('Askly_Complete.docx'))+list(root.rglob('DWDM ASSIGNMENT.pdf'))
anchors += [p for p in root.rglob('*.pdf') if 'Software Project Management' in p.name]
files={p for a in anchors for p in a.parent.rglob('*') if p.is_file() and p.suffix.lower() in ext}
# If documents are in a different folder, add their paths to files manually.
assert files,'Document inputs not found. Attach the original test dataset.'
files.update(root.rglob('*.wav'))
files.update(root.rglob('*.wave'))
if not any(p.suffix.lower() in ('.wav','.wave') for p in files):
    files.update(work.glob('Fast12_Audio_Samples_*/generated_audio_test.wav'))
if not any(p.suffix.lower() in ('.wav','.wave') for p in files):
    sample=work/'Fast13_generated_audio_test.wav'
    with wave.open(str(sample),'wb') as w:
        w.setparams((1,2,16000,0,'NONE',''))
        w.writeframes(b''.join(struct.pack('<h',int(12000*math.sin(2*math.pi*440*i/16000)+3000*math.sin(2*math.pi*220*i/16000))) for i in range(80000)))
    files.add(sample)

prompt_root=work/'Fast12_Prompt_Tests'
if not len(list(prompt_root.glob('prompt_*.txt')))==6:
    prompt_root=work/f'Fast13_Prompt_Tests_{run}'
    prompt_root.mkdir(exist_ok=True)
    prompts={
        'prompt_01_redundancy.txt': 'Explain cloud computing in simple words.\nUse simple words when explaining cloud computing.\nProvide practical examples of cloud computing.\nInclude real-world examples for better understanding.\nExplain the advantages and disadvantages.\nDiscuss both benefits and limitations.\nKeep the explanation suitable for beginners.',
        'prompt_02_technical.txt': 'Develop a Kubernetes deployment for an Nginx web server\nwith three replicas. Use port 80 and create a persistent\nvolume with 5Gi storage. Mount the persistent volume at\n/usr/share/nginx/html. Provide YAML configuration files\nand verification commands. Preserve all technical\nspecifications, numerical values and configuration paths.',
        'prompt_03_constraints.txt': 'Explain token compression using AST and ADT.\nDo not use LLMLingua.\nDo not use hardcoded phrase replacements.\nDo not introduce additional pretrained models.\nMiniLM must be used for semantic similarity.\nDeBERTa must be used for semantic validation.\nPreserve grammar, context, meaning and all user constraints.\nAST and ADT must remain the primary compression mechanisms.',
        'prompt_04_unique.txt': 'Compare private cloud and public cloud using a table.\nExplain CAPEX, OPEX, scalability, security and maintenance.\nProvide one practical business example for each cloud type.',
        'prompt_05_optimized.txt': 'Task: Explain Kubernetes architecture.\nAudience: Undergraduate software engineering students.\nRequirements: Explain control plane, worker nodes, pods,\ndeployments, services and persistent volumes.\nOutput: Structured explanations with examples and commands.\nConstraints: Use simple language, preserve technical accuracy,\navoid unnecessary details and include all required components.',
        'prompt_06_long_repeated.txt': '\n\n'.join(['Create a cloud computing tutorial suitable for beginners.\nEvery explanation must preserve technical accuracy and use\nsimple language with practical real-world examples.']+[f'Explain {topic}. Every explanation must preserve\ntechnical accuracy and use simple language with practical\nreal-world examples.' for topic in ['virtual machines','containers','Kubernetes','cloud storage']])
    }
    for name,value in prompts.items():
        (prompt_root/name).write_text(value,encoding='utf-8')

cmd=[sys.executable,str(target/'kaggle_benchmark.py'),'--out',str(out),
     '--profile','fast','--ocr-workers','4','--target-seconds','10',
     '--prompt-root',str(prompt_root)]
for p in sorted(files):
    cmd.extend(['--file',str(p)])
print('Documents/audio:',len(files),'Prompts:',len(list(prompt_root.glob('*.txt'))))
run_result=subprocess.run(cmd,cwd=target,check=False)
df=pd.read_csv(out/'results.csv')
prompt_df=df[df['prompt_mode']==True]
columns=['file','markdown_tokens','model_ready_tokens','reduction_percent',
         'eligible_ast_blocks','embedded_unique_blocks','nli_pairs_checked',
         'validated_pairs','prompt_context_pairs_checked','prompt_pruned_instructions',
         'ast_adt_routed_tokens_saved','canonical_roundtrip','total_seconds','within_target',
         'neural_status']
display(prompt_df[[c for c in columns if c in prompt_df.columns]])
display(df[[c for c in ['file','markdown_tokens','model_ready_tokens','reduction_percent',
    'audio_method','audio_reduction_percent','audio_roundtrip','total_seconds','within_target','error'] if c in df.columns]])
prompt_df.to_csv(out/'prompt_results.csv',index=False)
print((out/'real_model_smoke.json').read_text())
print((out/'totals.json').read_text())
print('Benchmark exit status:',run_result.returncode)
print('Download:',shutil.make_archive(str(out),'zip',root_dir=out))
```
