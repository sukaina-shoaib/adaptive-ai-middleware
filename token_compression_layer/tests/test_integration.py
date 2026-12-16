from copy import deepcopy
from types import SimpleNamespace
import pytest
from askly_layer.repository import CompressionRepository
from askly_layer.integration import PacketCompressionService

class FakeCompressor:
    def compress_prompt(self,text):
        return SimpleNamespace(model_ready=lambda: text.split('. ')[0]+'.')

def test_packet_preserves_metadata_and_atomic_group(tmp_path):
    repo=CompressionRepository(tmp_path/'db.sqlite')
    service=PacketCompressionService(FakeCompressor(),repo)
    packet={'contract_version':'3.0','protected_metadata':{'styles':['simple']},'compression_units':[{'unit_id':'G1','atomic':True,'prompt':'Explain cloud computing. Explain cloud computing.','dependencies':[]},{'unit_id':'G2','atomic':True,'prompt':'Explain Docker. Explain VMs.','dependencies':['G1']}]}
    original=deepcopy(packet)
    result=service.compress(packet)
    assert packet==original
    out=result['compression_input']
    assert out['compression_units'][0]['prompt']=='Explain cloud computing.'
    assert out['compression_units'][1]==packet['compression_units'][1]
    assert out['protected_metadata']==packet['protected_metadata']
    import json
    record=repo.get(result['record_id'])
    assert json.loads(record['original'])==packet and json.loads(record['compressed'])==out

def test_invalid_packet(tmp_path):
    service=PacketCompressionService(FakeCompressor(),CompressionRepository(tmp_path/'db.sqlite'))
    with pytest.raises(ValueError): service.compress({'contract_version':'2.0'})

def test_binary_persistence(tmp_path):
    repo=CompressionRepository(tmp_path/'db.sqlite')
    repo.save('job','file','a.pdf',b'\x00\xff',b'PK',{'count':1})
    assert repo.get('job')['original']==b'\x00\xff'
    assert repo.get('job')['compressed']==b'PK'

def test_parallel_packets_order_failure_and_persistence(tmp_path):
    from threading import Barrier, Lock
    from concurrent.futures import ThreadPoolExecutor
    from askly_layer.integration import WORKERS
    if WORKERS < 4: pytest.skip("Concurrency fixture requires four workers")
    barrier=Barrier(4,timeout=5)
    lock=Lock()
    seen=[]
    class ConcurrentCompressor:
        def compress_prompt(self,text):
            with lock: seen.append(text)
            barrier.wait()
            if text.startswith('Fail'): raise RuntimeError('test failure')
            return SimpleNamespace(model_ready=lambda: text.split('. ')[0]+'.')
    repo=CompressionRepository(tmp_path/'parallel.sqlite')
    service=PacketCompressionService(ConcurrentCompressor(),repo)
    def packet(request_id,types):
        return {'contract_version':'3.0','request_id':request_id,'compression_units':[{'unit_id':str(i),'prompt':('Fail image.' if t=='image' else 'Create '+t+'. Create '+t+'.'),'atomic':True,'output_type':t,'dependencies':[] if i==0 else ['0']} for i,t in enumerate(types)]}
    packets=[packet('A',['code','image']),packet('B',['diagram','text'])]
    with ThreadPoolExecutor(max_workers=2) as executor:
        results=list(executor.map(service.compress,packets))
    assert len(seen)==4
    for original,result in zip(packets,results):
        output=result['compression_input']
        assert output['request_id']==original['request_id']
        for a,b in zip(original['compression_units'],output['compression_units']):
            assert {k:v for k,v in a.items() if k!='prompt'}=={k:v for k,v in b.items() if k!='prompt'}
        assert repo.get(result['record_id'])['kind']=='packet'
    assert results[0]['metrics'][1]['status']=='fallback_original'
    assert results[0]['compression_input']['compression_units'][1]['prompt']=='Fail image.'
    assert results[1]['metrics'][0]['status']=='compressed'
