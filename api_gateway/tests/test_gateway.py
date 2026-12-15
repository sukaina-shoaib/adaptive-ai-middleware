from fastapi.testclient import TestClient
from presentation_layer.api import APIGateway

class MockServices:
    async def process(self,c,prompt,files,spell=False,input_type='text'):
        return {'text':prompt,'original_text':prompt,'attachments':[{'filename':f.filename,'attachment_id':'mock'} for f in files]}
    async def predict(self,prompt):
        return {'intents':['Text'],'detected_prohibitions':[]}
    async def optimize(self,payload):
        if 'unclear' in payload['prompt'] and 'details' not in payload['prompt']:
            return {'action':'clarify','question':'Which details?'}
        return {'action':'ready','engineered_prompts':[{'prompt':payload['prompt']}],'compression_input':{'test':True}}

def test_flow():
    gateway=APIGateway(MockServices())
    with TestClient(gateway.app) as client:
        r=client.post('/api/requests',data={'prompt':'Explain AST'},files={'files':('a.txt',b'hello')}).json()
        assert r['status']=='awaiting_selection'
        path='/api/requests/'+r['request_id']
        assert client.post(path+'/confirm',json={'selected_output_types':['text'],'styles':['simple']}).json()['status']=='ready_for_compression'
        assert gateway.sessions.requests[r['request_id']].result['compression_input']=={'test':True}
        assert client.post(path+'/confirm',json={'selected_output_types':['text'],'styles':['simple']}).status_code==400
        client.cookies.clear()
        assert client.get(path).status_code==404

def test_clarification():
    with TestClient(APIGateway(MockServices()).app) as client:
        r=client.post('/api/requests',data={'prompt':'unclear'}).json()
        path='/api/requests/'+r['request_id']
        selection={'selected_output_types':['text'],'styles':['simple']}
        assert client.post(path+'/confirm',json=selection).json()['status']=='clarify'
        assert client.post(path+'/clarify',data={'prompt':'details'}).json()['status']=='awaiting_selection'
        assert client.post(path+'/confirm',json=selection).json()['status']=='ready_for_compression'

def test_validation():
    with TestClient(APIGateway(MockServices()).app) as client:
        assert client.post('/api/requests',data={'prompt':' '}).status_code==400
        assert client.post('/api/requests',data={'prompt':'x'*24001}).status_code==413
        r=client.post('/api/requests',data={'prompt':'hello'}).json()
        assert client.post('/api/requests/'+r['request_id']+'/confirm',json={'selected_output_types':['video'],'styles':['simple']}).status_code==400

def test_history_and_empty_files(tmp_path, monkeypatch):
    monkeypatch.setenv('ASKLY_CHAT_DB',str(tmp_path/'history.sqlite3'))
    from uuid import uuid4
    id=str(uuid4())
    class SpellingServices(MockServices):
        async def process(self,c,prompt,files,spell=False,input_type='text'):
            assert spell is True
            return await super().process(c,prompt,files,spell,input_type)
    with TestClient(APIGateway(SpellingServices()).app) as client:
        assert client.post('/api/requests',files={'files':(None,'')},data={'prompt':'hello','spelling_correction':'false'}).status_code==200
        assert client.get('/api/chats').json()==[]
        cookie=client.cookies.get('askly_owner')
        assert client.put('/api/chats/'+id,json={'title':'Hello','messages':[{'text':'hello','user':True}]}).status_code==200
    with TestClient(APIGateway(MockServices()).app) as client:
        client.cookies.set('askly_owner',cookie)
        assert client.get('/api/chats/'+id).json()['messages'][0]['text']=='hello'
        assert len(client.get('/api/chats').json())==1
        client.cookies.clear()
        assert client.get('/api/chats/'+id).status_code==404
        assert client.put('/api/chats/'+id,json={'title':'Other','messages':[]}).status_code==404
        client.cookies.set('askly_owner',cookie)
        assert client.delete('/api/chats/'+id).status_code==200
        assert client.get('/api/chats/'+id).status_code==404


def test_history_restart_and_ownership(tmp_path, monkeypatch):
    monkeypatch.setenv('ASKLY_CHAT_DB', str(tmp_path/'history.sqlite3'))
    from uuid import uuid4
    path='/api/chats/'+str(uuid4())
    body={'title':'Cloud','messages':[{'text':'Hello','user':True}]}
    with TestClient(APIGateway(MockServices()).app) as client:
        client.get('/api/chats')
        cookie=client.cookies.get('askly_owner')
        assert client.put(path,json=body).status_code==200
    with TestClient(APIGateway(MockServices()).app) as client:
        client.cookies.set('askly_owner',cookie)
        assert client.get(path).json()['messages']==body['messages']
        client.cookies.clear()
        assert client.get(path).status_code==404
        assert client.put(path,json=body).status_code==404
        client.cookies.set('askly_owner',cookie)
        assert client.delete(path).status_code==200
        assert client.get(path).status_code==404

def test_automatic_spelling_and_empty_file():
    class Spy(MockServices):
        async def process(self,c,prompt,files,spell=False,input_type='text'):
            assert spell is True
            return await super().process(c,prompt,files,spell,input_type)
    with TestClient(APIGateway(Spy()).app) as client:
        r=client.post('/api/requests',data={'prompt':'hello','spelling_correction':'false','files':''})
        assert r.status_code==200
