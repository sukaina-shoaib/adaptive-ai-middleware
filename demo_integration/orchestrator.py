from business_layer.demo_pipeline import DemoPipeline
from business_layer.context_memory import ContextMemory
from time import perf_counter, monotonic
from config import GatewayConfig as C

class Orchestrator:
    def __init__(self, services, sessions):
        self.services = services
        self.sessions = sessions
        self.memory = ContextMemory()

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
            optimized_prompt='\n\n'.join(g['prompt'] for g in c.result.get('routing_groups',[]) if 'prompt' in g),
            compressed_prompt=c.result.get('compressed_prompt',''),
            compression_metrics=c.result.get('compression_metrics',{}),
            compression_validation=c.result.get('compression_validation',{}),
            semantic_validation_passed=c.result.get('semantic_validation_passed'),
            attachment_results=c.result.get('attachment_results',[]),
            comparison=c.result.get('comparison'),
            context_metrics=c.result.get('context_metrics',{}),
            message=c.result.get('compression_message') or c.result.get('question',''))

    async def start(self, owner, session, prompt, files, spell, input_type, chat_id=None):
        c = self.sessions.create(owner,session)
        c.chat_id = chat_id or c.session_id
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
        c.memory_selection = await self.timed(c, 'context_selection', self.memory.select(c,self.services))
        if c.memory_selection["hint"]:
            context["saved_conversation"] = c.memory_selection["hint"]
        payload = dict(prompt=c.processed['text'], **c.selection, context=context, source_content='',
                       ml_output_types=[t.lower() for t in c.prediction.get('intents',[])])
        c.result = await self.timed(c,'optimization',self.services.optimize(payload))
        action = c.result.get('action')
        c.result["context_metrics"] = c.memory_selection["metrics"]
        c.state = {'ready':'ready_for_compression','clarify':'clarify','error':'failed'}.get(action,'failed')
        if action == 'ready':
            # Keep the user turn even if provider generation fails; update it
            # with the real canonical response after dispatch.
            self.memory.save_turn(c)
            try:
                await DemoPipeline(self.services, self.memory).run(c)
            finally:
                self.memory.save_turn(c)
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
            # Clarification may change intent; ask for confirmation again.
            await self.detect(c)
            return self.view(c)
        except BaseException:
            c.processed = previous
            c.state = 'clarify'
            raise

