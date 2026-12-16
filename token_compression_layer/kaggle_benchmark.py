"""Actual GPU/CPU checkpoint and full pipeline measurement; no fabricated scores."""
from __future__ import annotations
import argparse, csv, gc, json, sys
from pathlib import Path
from time import perf_counter
try:
    import resource
except ImportError:
    resource = None
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec
from askly_layer.tokenizer import TokenCounter
from askly_layer.neural_factoring import _models, _nli_batch, factor_semantic_pages
from askly_layer.ocr_health import ocr_status
from askly_layer.source_tree import CODE_EXTENSIONS, IMAGE_EXTENSIONS, NOTEBOOK_EXTENSIONS, XML_EXTENSIONS

from askly_layer.audio_delta import AUDIO_EXTENSIONS

EXTENSIONS = AUDIO_EXTENSIONS | CODE_EXTENSIONS | IMAGE_EXTENSIONS | NOTEBOOK_EXTENSIONS | XML_EXTENSIONS | {
    '.pdf','.docx','.pptx','.xlsx','.csv','.json','.txt','.md','.markdown'
}


def real_model_smoke():
    start = perf_counter()
    try:
        mini,nli = _models()
        a = 'Software project planning helps teams coordinate development activities and manage project risks effectively.'
        b = 'Planning a software project helps teams coordinate development work and effectively manage project risks.'
        c = 'Software project planning does not help teams coordinate development activities or manage project risks.'
        decisions = _nli_batch(nli, [(a,b),(a,c)])
        fixture = ''.join(f'## Page {i}\n\n{[a,b][i%2]}\n\n' for i in range(1,13))
        result = factor_semantic_pages(fixture)
        from askly_layer.prompt_ast import factor_prompt
        prompt_fixture = 'Explain cloud computing in simple words. Use simple words when explaining cloud computing. Provide practical examples.'
        prompt_result = factor_prompt(prompt_fixture,model_pair=(mini,nli))
        return {'models_loaded':True,'minilm_device':str(mini.device),
                'deberta_device':str(nli.device),'nli_labels':nli.model.config.id2label,
                'expected_positive_pair_accepted':bool(decisions[0]),
                'expected_negative_pair_rejected':not bool(decisions[1]),
                'real_fixture_tokens_before':result.tokens_before,
                'real_fixture_tokens_after':result.tokens_after,
                'real_fixture_semantic_groups':result.semantic_groups,
                'real_fixture_status':result.status,
                'prompt_fixture_before':prompt_result.tokens_before,
                'prompt_fixture_after':prompt_result.tokens_after,
                'prompt_fixture_nli_pairs':prompt_result.pairs_checked,
                'prompt_fixture_status':prompt_result.status,
                'seconds':round(perf_counter()-start,3)}
    except Exception as exc:
        return {'models_loaded':False,'error':f'{type(exc).__name__}: {exc}',
                'seconds':round(perf_counter()-start,3)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path)
    ap.add_argument('--file',type=Path,action='append',default=[])
    ap.add_argument('--prompt-file',type=Path,action='append',default=[],help='Explicit prompt input (plain text/Markdown)')
    ap.add_argument('--prompt-root',type=Path,help='Directory of plain text/Markdown prompt inputs')
    ap.add_argument('--match',default='')
    ap.add_argument('--out',type=Path,default=Path('/kaggle/working/askly_benchmark'))
    ap.add_argument('--no-ocr',action='store_true')
    ap.add_argument('--smoke-only',action='store_true')
    ap.add_argument('--profile',choices=['fast','full'],default='fast')
    ap.add_argument('--ocr-workers',type=int,default=None)
    ap.add_argument('--target-seconds',type=float,default=10.0)
    ap.add_argument('--skip-smoke',action='store_true',help='Skip checkpoint smoke test (report will label it skipped)')
    args=ap.parse_args()
    if args.target_seconds<=0:ap.error('Target must be positive')
    args.out.mkdir(parents=True,exist_ok=True)
    try:
        import torch
    except (ImportError,OSError):
        torch=None
    cuda=bool(torch is not None and torch.cuda.is_available())
    counter=TokenCounter()
    print('Project:',Path(__file__).resolve(),flush=True)
    print('GPU:',torch.cuda.get_device_name(0) if cuda else 'CPU',flush=True)
    print('Tokenizer:',counter.name,'exact:',counter.exact,flush=True)
    print('OCR:',ocr_status(),flush=True)
    smoke={'models_loaded':False,'skipped':True} if args.skip_smoke else real_model_smoke()
    print('Real checkpoint smoke:',json.dumps(smoke,indent=2),flush=True)
    (args.out/'real_model_smoke.json').write_text(json.dumps(smoke,indent=2),encoding='utf-8')
    if args.smoke_only:
        return 0 if smoke['models_loaded'] else 1
    prompt_files={p.resolve() for p in args.prompt_file}
    if args.prompt_root:
        prompt_files.update(p.resolve() for p in args.prompt_root.rglob('*') if p.is_file() and p.suffix.lower() in {'.txt','.md','.markdown'})
    files={p.resolve() for p in args.file} | prompt_files
    if args.root:
        files.update(p.resolve() for p in args.root.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
    files=sorted(p for p in files if args.match.casefold() in p.name.casefold())
    if not files:
        ap.error('No test files found. Supply --file PATH or --root DATASET_FOLDER.')
    rows=[]
    print('Profile:',args.profile,'completion target:',args.target_seconds,'seconds; no truncation or early completion.',flush=True)
    for i,path in enumerate(files,1):
        print(f'[{i}/{len(files)}] {path.name}',flush=True)
        if cuda: torch.cuda.reset_peak_memory_stats()
        t0=perf_counter()
        row={'file':path.name}
        try:
            data=path.read_bytes()
            job=CompressionService(profile=args.profile,ocr_workers=args.ocr_workers).compress_file(path.name,data,ocr=not args.no_ocr,prompt=path.resolve() in prompt_files)
            t1=perf_counter()
            ready=job.model_ready()
            t2=perf_counter()
            m=job.summary()
            d=m.get('neural_diagnostics',{})
            verified=ADTCodec.decode(job.compressed.compact)==job.markdown.markdown
            try:
                routed=job.dispatch_payload()['text']==ready
                handoff_error=''
            except ValueError as exc:
                routed=False
                handoff_error=str(exc)
            t3=perf_counter()
            base=m['original_converted_markdown_tokens']
            after=counter.count(ready)
            row.update({
                'source_bytes':len(data),
                'prompt_mode':m['prompt_mode'],
                'prompt_pruned_instructions':m['prompt_pruned_instructions'],
                'prompt_context_pairs_checked':m['prompt_context_pairs_checked'],
                'audio_method':(m['audio'] or {}).get('method',''),
                'audio_bytes_before':m['audio_bytes_before'],
                'audio_bytes_after':m['audio_bytes_after'],
                'audio_reduction_percent':(m['audio'] or {}).get('reduction_percent'),
                'audio_roundtrip':(m['audio'] or {}).get('exact_roundtrip_verified'),
                'audio_tokens_measured':False,'markdown_tokens':base,'model_ready_tokens':after,
                'model_ready_tokens_saved':base-after,'reduction_percent':round(100*(base-after)/base,2) if base else 0,
                'tokenizer':counter.name,'token_count_exact':counter.exact,
                'method':m['selected_model_ready_method'],
                'profile':args.profile,'ocr_workers':m['ocr_workers'],'ocr_tasks':m['ocr_tasks'],
                'code_ast_tokens_saved':m.get('model_ready_code_tokens_saved',0),
                'eligible_ast_blocks':d.get('eligible_blocks',0),
                'exact_phrase_eligible_spans':m.get('model_ready_exact_phrase_eligible_spans',0),
                'ocr_cache_hits':m.get('ocr_cache_hits',0),
                'embedded_unique_blocks':d.get('unique_blocks_embedded',0),
                'retrieved_pairs':d.get('retrieved_pairs',0),'max_similarity':d.get('max_similarity'),
                'nli_pairs_checked':d.get('pairs_checked',0),'nli_directions':d.get('nli_directions',0),
                'validated_pairs':d.get('validated_pairs',0),'exact_groups':d.get('exact_groups',0),
                'exact_line_groups':d.get('exact_line_groups',0),'semantic_groups':d.get('semantic_groups',0),
                'ast_adt_routed_tokens_saved':m.get('model_ready_ast_adt_tokens_saved',0),
                'phrase_groups':m.get('model_ready_phrase_groups',0),
                'phrase_occurrences':m.get('model_ready_phrase_occurrences',0),
                'phrase_tokens_saved':m.get('model_ready_phrase_tokens_saved',0),
                'phrase_roundtrip':m.get('model_ready_phrase_roundtrip',True),
                **{key+'_seconds':value for key,value in m.get('stage_seconds',{}).items()},
                'neural_incremental_tokens_saved':m.get('model_ready_neural_incremental_tokens_saved',0),
                'neural_status':m['neural_run_status'],'canonical_roundtrip':verified and m['exact_markdown_reconstruction_verified'],
                'dispatch_matches_model_ready':routed,'handoff_error':handoff_error,
                'image_bytes_before':m['image_bytes_before'],'image_bytes_after':m['image_bytes_after'],
                'image_tokens_measured':False,'ocr_transcripts':m['ocr_transcripts_extracted'],
                'conversion_codec_seconds':round(t1-t0,3),'model_ready_seconds':round(t2-t1,3),
                'summary_and_audit_seconds':round(t3-t2,3),'total_seconds':round(t3-t0,3),
                'process_peak_rss_mb_cumulative':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2) if resource else None,
                'gpu_peak_allocated_mb_includes_models':round(torch.cuda.max_memory_allocated()/1024**2,2) if cuda else 0,
                'error':'',
            })
            folder=args.out/f'{i:02d}_{path.stem[:64]}'
            folder.mkdir(exist_ok=True)
            (folder/'model_ready.md').write_text(ready,encoding='utf-8')
            (folder/'canonical.md').write_text(job.markdown.markdown,encoding='utf-8')
            (folder/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf-8')
            if job.audio_result:
                (folder/job.audio_result.filename).write_bytes(job.audio_result.packet)
            del job,data,ready,m
            gc.collect()
        except Exception as exc:
            row['error']=f'{type(exc).__name__}: {exc}'
            row['total_seconds']=round(perf_counter()-t0,3)
        row['target_seconds']=args.target_seconds
        row['within_target']=not row.get('error') and row['total_seconds']<=args.target_seconds
        rows.append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (args.out/'results.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    good=[r for r in rows if not r.get('error')]
    text_rows=[r for r in good if not r.get('audio_method')]
    before=sum(r['markdown_tokens'] for r in text_rows); after=sum(r['model_ready_tokens'] for r in text_rows)
    print(f'Weighted total across {len(good)}/{len(rows)} files: {before} -> {after}; '
          f'{100*(before-after)/before if before else 0:.2f}% text-token reduction. '
          'Image tokens and ZIP bytes are not counted.',flush=True)
    within=sum(bool(r['within_target']) for r in rows)
    print(f'Completed within {args.target_seconds:g}s: {within}/{len(rows)}; missed or failed: {len(rows)-within}',flush=True)
    total={'profile':args.profile,'files':len(rows),'completed':len(good),'within_target':within,
           'target_seconds':args.target_seconds,'markdown_tokens':before,'model_ready_tokens':after,
           'tokens_saved':before-after,'reduction_percent':round(100*(before-after)/before,2) if before else 0,
           'total_processing_seconds':round(sum(r['total_seconds'] for r in rows),3),
           'max_processing_seconds':max(r['total_seconds'] for r in rows),
           'all_canonical_roundtrips':all(r['canonical_roundtrip'] for r in good) and len(good)==len(rows),
           'audio_files':sum(bool(r.get('audio_method')) for r in good),
           'audio_bytes_before':sum(r.get('audio_bytes_before',0) for r in good),
           'audio_bytes_after':sum(r.get('audio_bytes_after',0) for r in good),
           'all_audio_roundtrips':all(r['audio_roundtrip'] for r in good if r.get('audio_method')),
           'all_dispatches_match':all(r['dispatch_matches_model_ready'] for r in good) and len(good)==len(rows),
           'checkpoint_smoke':smoke,'timing_scope':'file read, conversion, OCR, assets, codec, compression, summary and routing audit; excludes checkpoint warm-up, disk saving, ZIP creation and upload'}
    (args.out/'totals.json').write_text(json.dumps(total,indent=2),encoding='utf-8')
    print('Results:',args.out/'results.csv',flush=True)
    return 0 if len(good)==len(rows) else 1

if __name__=='__main__':
    sys.exit(main())
