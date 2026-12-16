"""Use python benchmark_all.py [optional file paths...] from project root.
Runs local measurement; eligible document blocks may load neural checkpoints.
"""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from io import BytesIO
from sys import argv
from askly_layer.service import CompressionService
from askly_layer.codec import ADTCodec

CASES = {
    'python.py': b'def add(a,b):\n    return a+b\n',
    'main.rs': b'fn add(a: i32, b: i32) -> i32 { a + b }\n',
    'app.js': b'function greet(name) { return `Hello ${name}`; }\n',
    'page.html': b'<main><h1>Hi</h1></main>',
    'repeat.md': ('## Checklist\nNever drop a constraint; preserve the requested details.\n\n'*35).encode(),
}

def main():
    source_files = {**CASES}
    for path in argv[1:]:
        item = Path(path)
        source_files[item.name] = item.read_bytes()
    service = CompressionService()
    print('file,source_bytes,markdown_tokens,safe_tokens,optimized_tokens,reference_tokens,safe_reduction_percent,reference_reduction_percent,adt_entries,roundtrip,safe_handoff,tokenizer,exact')
    for name,data in source_files.items():
        job = service.compress_file(name,data)
        manifest = job.summary()
        assert ADTCodec.decode(job.compressed.compact) == job.markdown.markdown
        with ZipFile(BytesIO(job.output_zip())) as z:
            assert sha256(z.read('original/'+name)).digest() == sha256(data).digest()
        print(','.join(str(v) for v in [name,len(data),manifest['original_converted_markdown_tokens'],manifest['model_ready_text_tokens'],
              manifest['optimized_readable_tokens'],manifest['experimental_references_tokens'],
              manifest['model_ready_token_reduction_percent'],
              round(100*(manifest['original_converted_markdown_tokens']-manifest['experimental_references_tokens'])/manifest['original_converted_markdown_tokens'],2) if manifest['original_converted_markdown_tokens'] else 0,
              manifest['adt']['dictionary_entries'],manifest['exact_markdown_reconstruction_verified'],
              manifest['handoff_audit']['safe_for_model_handoff'],
              manifest['adt']['tokenizer'],manifest['adt']['token_count_exact']]))
if __name__ == '__main__': main()
