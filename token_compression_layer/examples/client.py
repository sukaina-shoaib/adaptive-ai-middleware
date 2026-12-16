"""Example of invoking the Askly Token Compression layer from another service."""
from pathlib import Path
import requests

file=Path('sample.md')
if not file.exists():file.write_text('## Topic\nRepeated facts.\n\n## Another\nRepeated facts.\n',encoding='utf-8')
with file.open('rb') as stream:
    response=requests.post('http://127.0.0.1:8090/v1/compress/file',files={'file':(file.name,stream)},timeout=90)
response.raise_for_status()
result=response.json()
print('Model-ready content:\n',result['model_ready_markdown'])
print('Compression metrics:\n',result['adt'])
