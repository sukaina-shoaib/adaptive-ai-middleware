"""Interactive Fast18 tester; uses the same service as the benchmark."""
import argparse
import tempfile
from pathlib import Path
from time import perf_counter
from askly_layer.service import CompressionService


def compress_input(prompt, upload, prompt_mode):
    prompt = prompt or ''
    if not prompt.strip() and not upload:
        return '', '', {'status': 'Enter a prompt or upload a file.'}, {}, None
    from askly_layer.repository import CompressionRepository
    import os
    service = CompressionService(profile='fast', ocr_workers=4, repository=CompressionRepository(os.environ.get('ASKLY_DB_PATH','data/compression.sqlite3')))
    start = perf_counter()
    if upload:
        path = Path(upload)
        job = service.compress_file(path.name, path.read_bytes(), ocr=True)
    else:
        job = service.compress_file('prompt.txt', prompt.encode(), prompt=prompt_mode)
    if upload and prompt.strip():
        import io, zipfile
        prompt_job = service.compress_file('prompt.txt', prompt.encode(), prompt=prompt_mode)
        output = Path(tempfile.mkdtemp(prefix='askly_combined_')) / 'result.zip'
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('prompt.zip', prompt_job.output_zip())
            archive.writestr('attachment.zip', job.output_zip())
        summaries = {'prompt': prompt_job.summary(), 'attachment': job.summary()}
        return ('Prompt:\n'+prompt_job.original_markdown+'\n\nAttachment:\n'+job.original_markdown, 'Prompt:\n'+prompt_job.model_ready()+'\n\nAttachment:\n'+job.model_ready(), {'version':'Fast18 Parallel Final','prompt':summaries['prompt'],'attachment':summaries['attachment'],'interactive_processing_seconds':round(perf_counter()-start,3)}, summaries, str(output))
    summary = job.summary()
    summary['version'] = 'Fast18 Parallel Final'
    summary['interactive_processing_seconds'] = round(perf_counter()-start, 3)
    output = Path(tempfile.mkdtemp(prefix='askly_fast17_')) / 'result.zip'
    output.write_bytes(job.output_zip())
    metrics = {k: summary.get(k) for k in ('version','original_converted_markdown_tokens','model_ready_text_tokens','model_ready_token_reduction_percent','model_ready_ast_adt_tokens_saved','neural_run_status','neural_diagnostics','ocr_confidence_medians','image_bytes_before','image_bytes_after','audio','exact_markdown_reconstruction_verified','interactive_processing_seconds')}
    return job.original_markdown, job.model_ready(), metrics, summary, str(output)


def launch(share=False, auth=None):
    import gradio as gr
    with gr.Blocks(title='Askly Fast18') as app:
        gr.Markdown('# Askly Fast18 Parallel Final — Interactive testing\nEnter a prompt, upload one file, or provide both. OCR runs automatically for supported images and documents. Vision/audio provider tokens are not measured.')
        prompt=gr.Textbox(label='Prompt or optimized prompt',lines=7)
        upload=gr.File(label='Upload file',type='filepath')
        mode=gr.Checkbox(value=True,label='Treat pasted text as prompt')
        clear=gr.Button('Clear inputs')
        clear.click(lambda: ('', None), outputs=[prompt,upload])
        run=gr.Button('Compress and test',variant='primary')
        with gr.Row():
            before=gr.Textbox(label='Original converted text',lines=12)
            after=gr.Textbox(label='Compressed model-ready text',lines=12)
        metrics=gr.JSON(label='Compression results')
        with gr.Accordion('Full diagnostics',open=False):
            details=gr.JSON()
        download=gr.File(label='Download result ZIP')
        run.click(compress_input,[prompt,upload,mode],[before,after,metrics,details,download],concurrency_limit=1)
    app.queue().launch(share=share,auth=auth)

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--share',action='store_true'); args=parser.parse_args()
    if args.share:
        import secrets
        password=secrets.token_urlsafe(12)
        print('Gradio login: askly / '+password,flush=True)
        launch(True,('askly',password))
    else:
        launch()
