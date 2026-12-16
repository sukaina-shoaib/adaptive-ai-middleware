"""Quick A/B test saved benchmark Markdown without repeated conversion or OCR."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
from time import perf_counter
from askly_layer.tokenizer import TokenCounter
from askly_layer.phrase_factoring import factor_phrases, decode_phrases
from askly_layer.ast_optimizer import optimize_generated_image_nodes
from askly_layer.layout_factoring import normalize_layout
from askly_layer.path_optimizer import image_link_sources
from askly_layer.source_tree import CODE_EXTENSIONS, NOTEBOOK_EXTENSIONS, XML_EXTENSIONS

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    counter=TokenCounter()
    if not counter.exact:
        parser.error('Exact tokenizer unavailable. Install tiktoken and rerun.')
    manifests=sorted(args.previous.rglob('manifest.json'))
    if not manifests:
        parser.error('No saved per-file manifest.json found; run kaggle_benchmark.py instead.')
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for mpath in manifests:
        folder=mpath.parent
        if not (folder/'model_ready.md').is_file() or not (folder/'canonical.md').is_file():
            continue
        meta=json.loads(mpath.read_text(encoding='utf-8'))
        filename=meta['file_name']
        if meta.get('tokenizer',counter.name)!=counter.name:
            raise ValueError(f'Tokenizer mismatch: {filename}')
        old=(folder/'model_ready.md').read_bytes().decode('utf-8')
        canonical=(folder/'canonical.md').read_bytes().decode('utf-8')
        previous_count=counter.count(old)
        if meta['plain_model_ready_tokens']!=previous_count:
            raise ValueError(f'Saved model-ready token count mismatch: {filename}')
        before=meta['original_converted_markdown_tokens']
        t0=perf_counter()
        method='previous_model_ready_unchanged'
        chosen=old
        result=None
        suffix=Path(filename).suffix.lower()
        if suffix not in CODE_EXTENSIONS | NOTEBOOK_EXTENSIONS | XML_EXTENSIONS | {'.json'}:
            seeds=[('previous_model_ready',old),('canonical',canonical)]
            if suffix in {'.pdf','.pptx','.docx'}:
                seeds.append(('image_ast',optimize_generated_image_nodes(canonical)[0]))
            seeds.extend((name+'_layout_ast',normalize_layout(seed,counter)) for name,seed in list(seeds))
            visited=set()
            for name,seed in seeds:
                if seed in visited:
                    continue
                visited.add(seed)
                if image_link_sources(seed)==image_link_sources(canonical) and counter.count(seed)<counter.count(chosen):
                    chosen=seed; result=None; method=name
                proposed=factor_phrases(seed,counter)
                if proposed.groups and (decode_phrases(proposed.text)==seed and
                    image_link_sources(proposed.text)==image_link_sources(canonical) and
                    proposed.tokens_after < counter.count(chosen)):
                    chosen=proposed.text; result=proposed; method=name+'_phrase_adt'
        after=counter.count(chosen)
        row={'file':filename,'markdown_tokens':before,'previous_model_ready_tokens':previous_count,
             'model_ready_tokens':after,'extra_tokens_saved':previous_count-after,
             'reduction_percent':round(100*(before-after)/before,2) if before else 0,
             'phrase_groups':result.groups if result else 0,
             'phrase_occurrences':result.occurrences if result else 0,
             'phrase_roundtrip':result.exact_roundtrip if result else True,
             'method':method,'seconds':round(perf_counter()-t0,3)}
        rows.append(row)
        target=args.out/f'{len(rows):02d}_{Path(filename).stem[:64]}'
        target.mkdir(exist_ok=True)
        (target/'model_ready.md').write_bytes(chosen.encode('utf-8'))
        (target/'canonical.md').write_bytes(canonical.encode('utf-8'))
        (target/'replay_metrics.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        print(json.dumps(row,ensure_ascii=False),flush=True)
        with (args.out/'replay_results.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
    if not rows:
        parser.error('No complete saved per-file outputs found.')
    before=sum(r['markdown_tokens'] for r in rows)
    previous=sum(r['previous_model_ready_tokens'] for r in rows)
    after=sum(r['model_ready_tokens'] for r in rows)
    total={'files':len(rows),'markdown_tokens':before,'previous_model_ready_tokens':previous,
           'model_ready_tokens':after,'extra_saved':previous-after,
           'previous_reduction_percent':round(100*(before-previous)/before,2) if before else 0,
           'new_reduction_percent':round(100*(before-after)/before,2) if before else 0,
           'note':'Same saved source and tokenizer. Only new phrase stage replayed; no conversion/model rerun. Exact expansion does not prove downstream answer equivalence.'}
    print(json.dumps(total,indent=2),flush=True)
    (args.out/'replay_total.json').write_text(json.dumps(total,indent=2),encoding='utf-8')
if __name__=='__main__':
    main()
