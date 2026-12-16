"""Run from project root: python benchmark_references.py"""
from askly_layer.service import CompressionService

cases = {
    'repeated_sections': ('## Repeated audit procedure\nConfirm the evidence, inspect the controls, and record the finding exactly.\n\n' * 30),
    'unique_cv': '## CV\nBachelor of Software Engineering\nPython, Java, SQL, Docker and REST APIs\n',
    'code': 'def run(a, b):\n    return a + b\n',
}
service = CompressionService()
for label, source in cases.items():
    job = service.compress_text(source, label+'.md')
    stats=job.summary()
    print(f"{label}: default={stats['model_ready_text_tokens']} optional={stats['experimental_references_tokens']} "
          f"saved={stats['experimental_references_tokens_saved']} "
          f"method={stats['experimental_references_method']} "
          f"tokenizer={stats['adt']['tokenizer']} exact={stats['adt']['token_count_exact']}")
