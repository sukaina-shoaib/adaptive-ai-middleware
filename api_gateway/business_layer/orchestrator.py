from time import perf_counter, monotonic
import asyncio
from config import GatewayConfig as C

class Orchestrator:
    def __init__(self, services, sessions, context_v8=None):
        self.services = services
        self.sessions = sessions
        self.context_v8 = context_v8

    async def timed(self, context, name, operation):
        start = perf_counter()
        try:
            return await operation
        finally:
            context.timings[name] = round((perf_counter()-start)*1000,2)
            context.updated = monotonic()

    def view(self, c):
        return dict(request_id=c.request_id, session_id=c.session_id, status=c.state,
            predicted_output_types=c.prediction.get('intents',[]),
            detected_prohibitions=c.prediction.get('detected_prohibitions',[]),
            original_text=c.processed.get('original_text',''), corrected_text=c.processed.get('text',''),
            question=c.result.get('question',''), timings_ms=c.timings,
            context_status=c.context_decision.get('status'),
            selected_source_ids=c.context_decision.get('selected',[]),
            optimized_prompt='\n\n'.join(g['prompt'] for g in c.result.get('routing_groups',[]) if 'prompt' in g),
            message='Prompt optimization completed. SDTC is not connected yet.' if c.state=='ready_for_compression' else '')

    async def start(self, owner, session, prompt, files, spell, input_type, chat_id=''):
        c = self.sessions.create(owner,session,chat_id)
        c.state = 'processing'
        try:
            c.processed = await self.timed(c,'input',self.services.process(c,prompt,files,spell,input_type))
            if not c.processed.get('text','').strip():
                c.state = 'clarify'
                c.result = {'question':'What would you like to do with the attached files?'}
            else:
                await self.detect(c)
            return self.view(c)
        except BaseException:
            c.state = 'failed'
            raise

    async def detect(self,c):
        c.prediction = await self.timed(c,'intent',self.services.predict(c.processed['text']))
        c.state = 'awaiting_selection'
        c.result = {}

    async def confirm(self,c,types,styles,prompt_choice):
        if c.state != 'awaiting_selection':
            raise ValueError('Request is not awaiting selection')
        types = list(dict.fromkeys(t.strip().lower() for t in types))
        if not types or not set(types)<=C.TYPES or not styles or len(styles)>10 or any(not s.strip() or len(s)>100 for s in styles):
            raise ValueError('Choose valid output types and styles')
        if prompt_choice not in {'original','corrected'}:
            raise ValueError('Invalid prompt choice')
        c.selection = dict(selected_output_types=types,styles=styles)
        c.state = 'optimizing'
        try:
            if prompt_choice=='original' and c.processed['text'] != c.processed['original_text']:
                c.processed['text'] = c.processed['original_text']
                c.prediction = await self.timed(c,'intent_review',self.services.predict(c.processed['text']))
            return await self.optimize(c)
        except BaseException:
            c.state = 'awaiting_selection'
            raise

    async def optimize(self,c):
        attachments = c.processed.get('attachments',[])
        context = {f'attachment_{i+1}':a for i,a in enumerate(attachments)}
        # V8 is a gateway sidecar. It passes only selected text to the
        # unchanged Prompt Engineering API, after the user's prompt choice.
        if self.context_v8 is not None:
            await self.timed(c,'context_ingestion',self.context_v8.ingest(c,self.services))
            decision = await self.timed(c,'context_selection',asyncio.to_thread(self.context_v8.select,c))
            c.context_decision = decision
            if decision['status'] == 'clarify':
                c.state = 'clarify'
                c.result = {'question': decision['reason'] + ' Please specify the source or ask a standalone question.'}
                return self.view(c)
            if decision['status'] not in {'selected','independent'}:
                raise ValueError('Invalid context decision')
            # The V8 source ID is a stable key; the content includes its origin.
            context = {p['item_id']:p for p in decision['payload']}
        payload = dict(prompt=c.processed['text'], **c.selection, context=context, source_content='',
                       ml_output_types=[t.lower() for t in c.prediction.get('intents',[])])
        c.result = await self.timed(c,'optimization',self.services.optimize(payload))
        action = c.result.get('action')
        c.state = {'ready':'ready_for_compression','clarify':'clarify','error':'failed'}.get(action,'failed')
        return self.view(c)

    async def clarify(self,c,prompt,files):
        if c.state != 'clarify':
            raise ValueError('Request is not awaiting clarification')
        c.state = 'processing'
        previous = c.processed.copy()
        try:
            extra = await self.timed(c,'clarification_input',self.services.process(c,prompt,files,True))
            combined = '\n'.join(filter(None,[previous.get('text'),extra.get('text')]))
            if len(combined)>24000 or len(previous.get('attachments',[]))+len(extra.get('attachments',[]))>5:
                raise ValueError('Combined request exceeds limits')
            c.processed = dict(previous,text=combined,original_text="\n".join(filter(None,[previous.get("original_text"),extra.get("original_text")])),attachments=previous.get('attachments',[])+extra.get('attachments',[]))
            c.context_decision = {}
            # Clarification may change intent; ask for confirmation again.
            await self.detect(c)
            return self.view(c)
        except BaseException:
            c.processed = previous
            c.state = 'clarify'
            raise


    def record_final_response(self,c,response):
        # Future dispatcher/synthesizer calls this only after a real final answer.
        # The current POC stops at compression readiness, so it never calls this.
        if self.context_v8 is not None:
            self.context_v8.record_final_response(c,response)
