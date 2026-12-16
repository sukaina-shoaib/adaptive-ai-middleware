import json
from fastapi.testclient import TestClient
from askly_layer.api import app, repository

def test_batch_mixed():
    packet={'contract_version':'3.0','compression_units':[{'unit_id':'G1','prompt':'Explain cloud computing.','atomic':True}]}
    for parallel in ('true','false'):
        with TestClient(app) as client:
            r=client.post('/v1/compress/batch',data={'request_id':'batch-test','parallel':parallel,'ocr':'false','compression_input':json.dumps(packet)},files=[('files',('a.txt',b'Hello world.')),('files',('b.py',b'x = 1\nprint(x)\n'))])
        assert r.status_code==200,r.text
        out=r.json()
        assert [f['source_id'] for f in out['files']]==['S1','S2']
        assert all(f['status']=='completed' for f in out['files'])
        assert repository.get(out['files'][0]['job_id'])['original']==b'Hello world.'
        assert out['packet']['compression_input']['request_id']=='batch-test'
        assert repository.get(out['batch_id'])['kind']=='batch'
