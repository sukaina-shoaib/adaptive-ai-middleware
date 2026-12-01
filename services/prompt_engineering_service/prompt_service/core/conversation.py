"""Session ordering, persisted clarification and actual answer storage."""
from threading import Lock
from copy import deepcopy
from time import perf_counter
import hashlib
import json
import re
from prompt_service.core.validation import prepare_original
from prompt_service.core.optimizer import intelligent_prompt_engineering, user_facing_result, compression_payload
from prompt_service.core.context_manager import select_context, ContextLimit, CONTEXT_MAX
from prompt_service.config import MAX_INPUT_TOKENS, MAX_OPTIMIZATION_CALLS
# Conversation-aware wrapper around the SAME Qwen engine.
# The HTTP API authenticates users before supplying these IDs.
class RequestConflict(RuntimeError):
    """The same request ID was used for different input."""


class ConversationEngine:
    def __init__(self, store, generator, count_tokens, backend_mode=None):
        self.store = store
        self.generator = generator
        self.count_tokens = count_tokens
        self.backend_mode = backend_mode
        # Fixed lock pool: serialize a session without growing a dictionary of locks.
        self.locks = [Lock() for _ in range(64)]

    def lock_for(self, session_id):
        return self.locks[hash(session_id) % len(self.locks)]

    def create_session(self, user_id):
        return self.store.create_session(user_id)

    @staticmethod
    def user_message(original):
        return {'role': 'user', 'content': original['raw'],
                'output_types': original['output_types'], 'styles': original['styles'],
                'source_content': original['source_content']}

    def cancel_active(self, user_id, session_id):
        with self.lock_for(session_id):
            active = self.store.active(user_id, session_id)
            if active:
                self.store.save(user_id, session_id, active['transcript'], active['original'], 'cancelled', active['id'])

    def delete_session(self, user_id, session_id):
        with self.lock_for(session_id):
            return self.store.delete_session(user_id, session_id)

    def restore_session(self, user_id, session_id):
        with self.lock_for(session_id):
            self.store.restore_session(user_id, session_id)

    def permanently_delete_session(self, user_id, session_id):
        with self.lock_for(session_id):
            self.store.permanently_delete_session(user_id, session_id)

    def record_answer(self, user_id, session_id, exchange_id, answer):
        # Call only with the ACTUAL final answer, not the optimizer's task plan.
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError('Assistant response cannot be empty')
        with self.lock_for(session_id):
            # Retrying the same answer after a lost response is harmless.
            row = self.store.get(user_id, session_id, exchange_id)
            if row['state'] == 'complete' and row['transcript'][-1] == {
                    'role': 'assistant', 'content': answer}:
                return
            active = self.store.active(user_id, session_id)
            if not active or active['id'] != exchange_id or active['state'] != 'awaiting_answer':
                raise ValueError('No matching request awaiting a final answer')
            transcript = active['transcript'] + [{'role': 'assistant', 'content': answer}]
            self.store.save(user_id, session_id, transcript, active['original'], 'complete', exchange_id)

    def prepare_pending_exchange(self, active, prompt, output_types, styles,
                                 source_content, history_ids, started):
        """Resume a clarification, including the exact prior questions and replies."""
        if history_ids is not None:
            raise ValueError('Resolve or cancel the pending clarification before changing history selection')
        saved = active['original']
        reply = prepare_original(prompt, [],
            saved['output_types'] if output_types is None else output_types,
            saved['styles'] if styles is None else styles, source_content)
        sources = saved['source_content'] + reply['source_content']
        base_original = prepare_original(saved['raw'], saved['context'], reply['output_types'], reply['styles'], sources)
        # Preserve prior raw prompts AND actual clarification questions in order.
        chain = [m['role'].capitalize() + ': ' + m['content'] for m in active['transcript']]
        context = base_original['context'] + chain
        original = prepare_original(prompt, context, reply['output_types'], reply['styles'], sources)
        base = self.count_tokens(original, [])
        final = self.count_tokens(original, context)
        if final > MAX_INPUT_TOKENS or max(0, final-base) > CONTEXT_MAX:
            raise ContextLimit('The pending clarification and previous context no longer fit. Cancel it and resubmit a focused complete request.')
        metrics = {'selected_exchange_ids': [], 'pending_exchange_id': active['id'],
                   'context_tokens_reserved': max(0, final-base), 'input_tokens_reserved': final,
                   'base_input_tokens_reserved': base, 'context_budget': CONTEXT_MAX,
                   'selection_ms': (perf_counter()-started)*1000}
        transcript = active['transcript'] + [self.user_message(reply)]
        exchange_id = active['id']
        return original, base_original, transcript, exchange_id, metrics, reply

    def prepare_new_exchange(self, user_id, session_id, prompt, output_types,
                             styles, source_content, detected_output_types,
                             new_topic, history_ids):
        """Select bounded history for a new request."""
        original = prepare_original(prompt, [], output_types if output_types is not None else detected_output_types,
                                    styles, source_content)
        context, metrics = select_context(self.store, user_id, session_id, original,
                                          new_topic, history_ids, self.count_tokens)
        # Only inherit preferences from a retrieved reference. Explicit caller
        # choices and classifier results always win. A standalone request starts
        # with defaults. For a revision, previous output type is a useful default.
        reference_id = metrics.get('preference_exchange_id')
        if reference_id is not None and (styles is None or (output_types is None and detected_output_types is None)):
            previous = self.store.get(user_id, session_id, reference_id)['original']
            inherited_styles = previous['styles'] if styles is None else original['styles']
            inherited_outputs = original['output_types']
            revision = re.search(r'\b(?:same|continue|instead|(?:change|convert|make|rewrite) it)\b', prompt, re.I)
            if output_types is None and detected_output_types is None and revision:
                inherited_outputs = previous['output_types']
            if inherited_styles != original['styles'] or inherited_outputs != original['output_types']:
                original = prepare_original(prompt, [], inherited_outputs, inherited_styles, source_content)
                # Recount using the exact inherited preferences; no extra inference.
                context, metrics = select_context(self.store, user_id, session_id, original,
                                                  new_topic, history_ids, self.count_tokens)
                metrics['inherited_preferences'] = True
        original['context'] = context
        base_original = deepcopy(original)
        transcript = [self.user_message(original)]
        exchange_id = None
        return original, base_original, transcript, exchange_id, metrics

    def handle(self, user_id, session_id, prompt, output_types=None, styles=None,
               source_content=None, detected_output_types=None, new_topic=False, history_ids=None,
               require_pending=False, request_id=None):
        started = perf_counter()
        with self.lock_for(session_id):
            active = self.store.active(user_id, session_id)  # owner check
            fingerprint = None
            if request_id is not None:
                # Include all caller-supplied fields in the fingerprint.
                inputs = [prompt, output_types, styles, source_content,
                          detected_output_types, new_topic, history_ids, require_pending,
                          self.backend_mode]
                fingerprint = hashlib.sha256(json.dumps(
                    inputs, ensure_ascii=True, sort_keys=True).encode()).hexdigest()
                saved_receipt = self.store.receipt(user_id, session_id, request_id)
                if saved_receipt is not None:
                    if saved_receipt['fingerprint'] != fingerprint:
                        raise RequestConflict('Request ID already used for different input.')
                    old = self.store.get(user_id, session_id,
                                         saved_receipt['response']['exchange_id'])
                    if old['state'] == 'cancelled':
                        raise RequestConflict('Request was cancelled. Use a new request ID.')
                    # Historical token counts remain for compatibility; replay spends no new calls.
                    response = deepcopy(saved_receipt['response'])
                    response['memory_metrics']['model_calls_this_request'] = 0
                    response['memory_metrics']['model_call_limit'] = MAX_OPTIMIZATION_CALLS
                    return dict(response, replayed=True, result=None)
            if require_pending and (not active or active['state'] != 'clarification'):
                raise ValueError('No clarification pending in this session')
            if active and active['state'] == 'awaiting_answer':
                raise RuntimeError('Previous request is awaiting its final answer. Record it or cancel first.')
            # An explicit new-topic selection may abandon a pending clarification.
            # Do not abandon it for an ambiguous ordinary reply or an invalid new input.
            pending_to_cancel = active if active and new_topic and not require_pending else None
            if pending_to_cancel:
                active = None
            if not active:
                self.store.verify_exchange_capacity(user_id, session_id)
            try:
                if active:
                    (original, base_original, transcript, exchange_id,
                     metrics, reply) = self.prepare_pending_exchange(
                        active, prompt, output_types, styles, source_content,
                        history_ids, started)
                else:
                    (original, base_original, transcript, exchange_id,
                     metrics) = self.prepare_new_exchange(
                        user_id, session_id, prompt, output_types, styles,
                        source_content, detected_output_types, new_topic, history_ids)
            except ContextLimit as exc:
                # Do not call Qwen or silently truncate. This is a context-selection
                # error, not a model clarification; user must resubmit a complete request.
                return {'action': 'resubmit', 'message': str(exc), 'exchange_id': None,
                        'payload': None, 'result': None, 'memory_metrics': {'wall_ms': (perf_counter()-started)*1000,
                            'model_calls_this_request': 0, 'model_call_limit': MAX_OPTIMIZATION_CALLS}}

            if pending_to_cancel:
                self.store.save(user_id, session_id, pending_to_cancel['transcript'],
                                pending_to_cancel['original'], 'cancelled', pending_to_cancel['id'])
            # Use actual stored user messages for inherited-constraint checks.
            # Source text or an assistant answer cannot impersonate a user here.
            reference_id = metrics.get('preference_exchange_id')
            previous_exchange = active if active else None
            if reference_id is not None and previous_exchange is None:
                previous_exchange = self.store.get(user_id, session_id, reference_id)
            prior_user_prompts = [message['content'] for message in previous_exchange['transcript']
                                  if message['role'] == 'user'] if previous_exchange else []
            result = intelligent_prompt_engineering(prompt=original['raw'], context=original['context'],
                output_types=original['output_types'], styles=original['styles'],
                source_content=original['source_content'], generator=self.generator,
                prior_user_prompts=prior_user_prompts)
            action = user_facing_result(result)
            payload = None
            if result['ready_to_route']:
                payload = compression_payload(result)
            # Capture processing metrics before committing a durable receipt.
            metrics['wall_ms'] = (perf_counter()-started)*1000
            metrics['actual_input_tokens_all_attempts'] = result['input_tokens']
            metrics['actual_output_tokens_all_attempts'] = result['output_tokens']
            metrics['generation_seconds_all_attempts'] = result['execution_time']
            # Numeric/status diagnostics only; do not expose prompt snippets.
            metrics['optimization_attempts'] = result['attempts']
            # These count logical generator submissions, including failed attempts.
            metrics['model_calls_this_request'] = result['attempts']
            metrics['model_call_limit'] = MAX_OPTIMIZATION_CALLS
            metrics['total_reported_tokens'] = result['input_tokens'] + result['output_tokens']
            metrics['optimization_status'] = result['status']
            metrics['review_warning_count'] = sum(
                warning.get('severity') == 'review' for warning in result['warnings'])
            receipt = None
            if request_id is not None and (result['ready_to_route'] or result['requires_user_input']):
                receipt = {'request_id': request_id, 'fingerprint': fingerprint,
                           'response': {**action, 'payload': payload, 'memory_metrics': metrics}}
            if result['ready_to_route']:
                exchange_id = self.store.save(user_id, session_id, transcript, base_original,
                                              'awaiting_answer', exchange_id, receipt=receipt,
                                              optimized_payload=payload)
            elif result['requires_user_input']:
                transcript.append({'role': 'assistant', 'content': result['clarification']})
                exchange_id = self.store.save(user_id, session_id, transcript, base_original,
                                              'clarification', exchange_id, receipt=receipt)
            elif not active:
                exchange_id = self.store.save(user_id, session_id, transcript, base_original, 'failed')
            else:
                # Keep the previous pending request intact if inference fails.
                # Retrying will not duplicate the failed reply in the model context.
                self.store.save(user_id, session_id, [self.user_message(reply)], reply, 'failed')
            return {**action, 'exchange_id': exchange_id, 'payload': payload,
                    'result': result, 'memory_metrics': metrics, 'replayed': False}


