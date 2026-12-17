"""Gateway contract tests: fake selector and services, real SQLite/extraction."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from presentation_layer.api import APIGateway
from context_manager_v8.gateway_context import ContextCoordinator
from context_manager_v8.extract import extract_text

class Selector:
    """Deterministic stand-in; this tests plumbing, not V8 linguistic accuracy."""
    def select(self,memory,prompt):
        if prompt == 'ambiguous':
            status, ids = 'clarify', []
        elif 'from notes.txt' in prompt:
            ids = [i for i in memory.uploads if memory.items[i].filename == 'notes.txt']
            status = 'selected' if ids else 'clarify'
        elif 'from broken.pdf' in prompt:
            ids = [i for i in memory.uploads if memory.items[i].filename == 'broken.pdf']
            status = 'selected' if ids else 'clarify'
        elif prompt == 'previous answer':
            ids = [i for i in memory.order if memory.items[i].kind == 'message']
            status = 'selected' if ids else 'clarify'
        else:
            status, ids = 'independent', []
        payload = [dict(item_id=i,kind=memory.items[i].kind,filename=memory.items[i].filename,
                        text=memory.items[i].text,original_request=memory.items[i].prompt)
                   for i in ids]
        return dict(status=status, selected=ids, payload=payload, reason='Specify source',
                    context_tokens=sum(len(p['text'].split()) for p in payload))

class Services:
    def __init__(self):
        self.payloads = []
        self.files = {}
    async def process(self,c,prompt,files,spell=False,input_type='text'):
        attachments = []
        for file in files:
            id = uuid4().hex
            self.files[id] = await file.read()
            attachments.append({'filename':file.filename,'attachment_id':id})
        return dict(text=prompt,original_text=prompt,attachments=attachments)
    async def fetch_attachment(self,c,id):
        return self.files[id]
    async def predict(self,prompt):
        return dict(intents=['Text'])
    async def optimize(self,payload):
        self.payloads.append(payload)
        return dict(action='ready',routing_groups=[{'prompt':payload['prompt']}])

class ContextIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = Path(self.tmp.name)/'context.sqlite3'
        self.env = patch.dict(os.environ,{'ASKLY_CHAT_DB':str(Path(self.tmp.name)/'chat.sqlite3'),'ASKLY_CONTEXT_V8':'0'})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.services = Services()
        self.coordinator = ContextCoordinator(None,self.db,selector=Selector())
        self.gateway = APIGateway(self.services,self.coordinator)
        self.chat = str(uuid4())
        self.selection = dict(selected_output_types=['text'],styles=['simple'])

    def turn(self,client,prompt,chat=None,files=None):
        r = client.post('/api/requests',data={'prompt':prompt,'chat_id':chat or self.chat},files=files)
        self.assertEqual(r.status_code,200,r.text)
        id = r.json()['request_id']
        c = client.post('/api/requests/'+id+'/confirm',json=self.selection)
        self.assertEqual(c.status_code,200,c.text)
        return c.json(),id

    def test_related_then_unrelated(self):
        with TestClient(self.gateway.app) as cli:
            r,_ = self.turn(cli,'Five questions from notes.txt',files={'files':('notes.txt',b'Private notes')})
            self.assertEqual(r['context_status'],'selected')
            self.assertEqual(len(self.services.payloads[-1]['context']),1)
            self.assertEqual(next(iter(self.services.payloads[-1]['context'].values()))['text'],'Private notes')
            self.turn(cli,'Five questions about Python')
            self.assertEqual(self.services.payloads[-1]['context'],{})
            self.turn(cli,'Code five questions from notes.txt')
            self.assertEqual(next(iter(self.services.payloads[-1]['context'].values()))['text'],'Private notes')

    def test_persistent_chat_reopen_and_isolation(self):
        with TestClient(self.gateway.app) as cli:
            self.turn(cli,'Read from notes.txt',files={'files':('notes.txt',b'secret')})
            cookie = cli.cookies.get('askly_owner')
        restarted = APIGateway(self.services,ContextCoordinator(None,self.db,selector=Selector()))
        with TestClient(restarted.app) as cli:
            cli.cookies.set('askly_owner',cookie)
            r,_ = self.turn(cli,'Read from notes.txt')
            self.assertEqual(r['context_status'],'selected')
            count = len(self.services.payloads)
            r,_ = self.turn(cli,'Read from notes.txt',str(uuid4()))
            self.assertEqual(r['status'],'clarify')
            cli.cookies.clear()
            r,_ = self.turn(cli,'Read from notes.txt')
            self.assertEqual(r['status'],'clarify')
            self.assertEqual(len(self.services.payloads),count)
            cli.cookies.set('askly_owner',cookie)
            self.assertEqual(cli.delete('/api/chats/'+self.chat).status_code,200)
            r,_ = self.turn(cli,'Read from notes.txt')
            self.assertEqual(r['status'],'clarify')

    def test_clarify_with_unreadable_source_stops_pe(self):
        with TestClient(self.gateway.app) as cli:
            r,id = self.turn(cli,'Read from broken.pdf',files={'files':('broken.pdf',b'not pdf')})
            self.assertEqual(r['status'],'clarify')
            self.assertEqual(r['selected_source_ids'],[])
            self.assertEqual(self.services.payloads,[])
            self.assertIn('broken.pdf',r['question'])

    def test_final_response_is_not_optimized_prompt(self):
        with TestClient(self.gateway.app) as cli:
            r,id = self.turn(cli,'Read from notes.txt',files={'files':('notes.txt',b'source')})
            c = self.gateway.sessions.requests[id]
            self.assertEqual(len(self.coordinator.rows(c)),1)
            self.gateway.orchestrator.record_final_response(c,'Actual final answer')
            r2,_ = self.turn(cli,'previous answer')
            self.assertEqual(r2['context_status'],'selected')
            payload = next(iter(self.services.payloads[-1]['context'].values()))
            self.assertEqual(payload['text'],'Actual final answer')
            self.assertEqual(payload['original_request'],'Read from notes.txt')

    def test_existing_mode_unchanged(self):
        with TestClient(APIGateway(self.services).app) as cli:
            r,_ = self.turn(cli,'Explain AST',files={'files':('notes.txt',b'a')})
            self.assertIsNone(r['context_status'])
            self.assertEqual(self.services.payloads[-1]['context']['attachment_1']['filename'],'notes.txt')

    def test_native_text_readers(self):
        from io import BytesIO
        from docx import Document
        from openpyxl import Workbook
        from pptx import Presentation
        d = Document(); d.add_paragraph('AST and ADT'); pool = BytesIO(); d.save(pool)
        self.assertIn('AST and ADT',extract_text('report.docx',pool.getvalue()))
        w = Workbook(); w.active['A1']='Context'; pool = BytesIO(); w.save(pool)
        self.assertIn('Context',extract_text('sheet.xlsx',pool.getvalue()))
        p = Presentation(); slide = p.slides.add_slide(p.slide_layouts[0]); slide.shapes.title.text='Context'
        pool = BytesIO(); p.save(pool)
        self.assertIn('Context',extract_text('slides.pptx',pool.getvalue()))
        self.assertEqual(extract_text('data.csv',b'a,b\n1,2'),'a,b\n1,2')

if __name__ == '__main__':
    unittest.main()
