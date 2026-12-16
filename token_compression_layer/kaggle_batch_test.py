import os, json, time, sqlite3, uuid
from pathlib import Path
from fastapi.testclient import TestClient
from askly_layer.api import app, repository

root=Path('/kaggle/input')
folders=[p for p in root.rglob('askly-test-files') if p.is_dir()]
assert folders, 'Attach askly-test-files dataset'
files=sorted(p for p in folders[0].rglob('*') if p.is_file() and p.suffix.lower() in {'.pdf','.docx','.pptx','.png','.jpg','.jpeg','.py','.java','.wav','.md','.txt','.ipynb'})[:20]
assert files, 'No test files found'
packet={'contract_version':'3.0','compression_units':[{'unit_id':'G1','prompt':'Explain cloud computing. Explain cloud computing.','atomic':True}]}
with TestClient(app) as client:
    client.post('/v1/compress/packet',json=packet).raise_for_status()
    times=[]
    for parallel in (False,True):
        uploads=[('files',(p.name,p.read_bytes(),'application/octet-stream')) for p in files]
        start=time.perf_counter()
        r=client.post('/v1/compress/batch',data={'request_id':uuid.uuid4().hex,'parallel':str(parallel).lower(),'compression_input':json.dumps(packet)},files=uploads)
        elapsed=time.perf_counter()-start
        r.raise_for_status()
        result=r.json(); times.append(elapsed)
        print('Parallel:',parallel,'HTTP:',r.status_code,'seconds:',round(elapsed,3))
        for p,item in zip(files,result['files']):
            record=repository.get(item.get('job_id') or item['record_id'])
            assert record['original']==p.read_bytes()
            m=item.get('metrics',{})
            print(item['source_id'],p.name,item['status'],item['elapsed_seconds'],m.get('original_converted_markdown_tokens'),m.get('model_ready_text_tokens'))
        assert len(result['files'])==len(files)
        print('Batch record:',repository.get(result['batch_id'])['kind'])
        Path('/kaggle/working/batch_'+str(parallel)+'.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('Sequential/parallel speedup:',times[0]/times[1])
