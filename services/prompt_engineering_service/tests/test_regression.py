from pathlib import Path
import json
from prompt_service.config import Settings
from prompt_service.infrastructure.model_backend import MockModelBackend as Backend
from prompt_service.core.optimizer import intelligent_prompt_engineering, compression_payload, user_facing_result, continue_clarification
from prompt_service.core.validation import prepare_original
from prompt_service.infrastructure.database import ConversationStore
from prompt_service.core.context_manager import select_context, ContextLimit
from prompt_service.core.conversation import ConversationEngine
from prompt_service.infrastructure.scheduler import BatchScheduler
backend = Backend(Settings())
prepare_job = backend.prepare
input_count = backend.count
# 12. Software-only tests (no GPU generation)
def fake_generator(predictions):
    predictions = iter(predictions)
    def generate(**kwargs):
        prediction = next(predictions)
        if isinstance(prediction, Exception):
            raise prediction
        return {"prediction": prediction, "input_tokens": 20,
                "output_tokens": 10, "execution_time": 0.1}
    return generate


def valid_prediction(prompt, types=None):
    return json.dumps({"status": "valid", "tasks": [{
        "output_types": ["text"] if types is None else types,
        "optimized_prompt": prompt}], "clarification": ""})


def question_prediction(status, question):
    return json.dumps({"status": status, "tasks": [], "clarification": question})


def test_existing_optimizer():
    r = intelligent_prompt_engineering("What is Python?", generator=fake_generator([
        valid_prediction("What is Python?")]))
    assert r["ready_to_route"] and r["attempts"] == 1
    print("PASS: Single inference")

    r = intelligent_prompt_engineering("Explain Python.", generator=fake_generator([
        "invalid JSON", valid_prediction("Explain Python.")]))
    assert r["ready_to_route"] and r["attempts"] == 2
    print("PASS: Structural retry")

    r = intelligent_prompt_engineering("Use a budget of 6500.", generator=fake_generator([
        valid_prediction("Use a budget."), valid_prediction("Use a budget of 6500.")]))
    assert r["status"] == "valid" and r["selected_candidate"] == "Full"
    print("PASS: Preservation recovery")

    r = intelligent_prompt_engineering("Use a budget of 6500.", generator=fake_generator([
        valid_prediction("Use a budget."), valid_prediction("Determine the budget.")]))
    assert r["status"] == "original_fallback" and r["ready_to_route"]
    assert compression_payload(r)["tasks"][0]["optimized_prompt"] == "Use a budget of 6500."
    print("PASS: Original fallback")

    r = intelligent_prompt_engineering("Write code without recursion.", output_types=["code"],
        generator=fake_generator([valid_prediction("Write iterative code.", ["code"])]))
    assert r["ready_to_route"] and r["attempts"] == 1 and r["warnings"]
    print("PASS: Advisory warning does not trigger retry")

    r = intelligent_prompt_engineering("Write exactly 50 and 100 words.", generator=fake_generator([
        question_prediction("conflict", "Which word count?")]))
    assert not r["ready_to_route"] and user_facing_result(r)["action"] == "ask_user"
    print("PASS: Conflict blocked")

    pending = intelligent_prompt_engineering("Create my actual sales chart.", output_types=["chart"],
        styles=["structured"], generator=fake_generator([
            question_prediction("needs_clarification", "What are your sales figures?")]))
    assert pending["requires_user_input"]
    try:
        compression_payload(pending)
    except ValueError:
        print("PASS: Unresolved request blocked")
    else:
        raise AssertionError("Unresolved request routed")

    r = continue_clarification(pending, "January 100.", generator=fake_generator([
        valid_prediction("Create a sales chart for January 100.", ["chart"])]))
    assert r["ready_to_route"] and r["original"]["styles"] == ["structured"]
    assert r["original"]["output_types"] == ["chart"]
    assert "Create my actual sales chart." in " ".join(r["original"]["context"])
    print("PASS: Clarification context retained")

    r = intelligent_prompt_engineering("Explain Python.", generator=fake_generator([
        RuntimeError("GPU unavailable")]))
    assert not r["ready_to_route"] and user_facing_result(r)["action"] == "error"
    print("PASS: Inference failure handled")

    r = intelligent_prompt_engineering("Explain Python.", generator=fake_generator([
        "invalid JSON", "invalid JSON again"]))
    assert not r["ready_to_route"] and r["attempts"] == 2
    print("PASS: Retry limit")

    print("All software checks passed.")


def test_existing_scheduler_and_contract():
    # New CPU-only tests for rolling metrics and the handoff contract.
    from concurrent.futures import ThreadPoolExecutor


    def echo_runner(jobs):
        return [job["ids"][0] for job in jobs]

    s = BatchScheduler(max_batch=4, history_limit=5, runner=echo_runner, on_oom=None)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            outputs = list(pool.map(lambda i: s.submit({"ids": [i]}), range(40)))
        assert outputs == list(range(40))
        m = s.metrics()
        assert m["inference_attempts_finished"] == 40
        assert m["recent_record_count"] == 5
        assert m["recent_event_count"] <= 5
        assert m["gpu_generation_attempts"] >= m["recent_event_count"]
        print("PASS: bounded history, exact lifetime counters and request ordering")
    finally:
        s.close()

    r = intelligent_prompt_engineering("Explain trees", generator=fake_generator([
        valid_prediction("Explain trees.")]))
    payload = compression_payload(r)
    assert payload["schema_version"] == "1.0"
    assert payload["authority"] == "original" and payload["task_plan_is_advisory"]
    assert payload["original"]["raw"] == "Explain trees"
    payload["original"]["raw"] = "Changed"
    assert r["original"]["raw"] == "Explain trees"
    print("PASS: version, authority and independent copies")

    r = intelligent_prompt_engineering("Use a budget of 6500.", generator=fake_generator([
        valid_prediction("Use a budget."), valid_prediction("Use a budget.")]))
    payload = compression_payload(r)
    assert payload["routing_mode"] == "unsplit"
    assert payload["tasks"][0]["optimized_prompt"] == payload["original"]["raw"]
    print("PASS: fallback handoff")

    r = intelligent_prompt_engineering("Create my sales chart", output_types=["chart"],
        generator=fake_generator([question_prediction("needs_clarification", "Provide sales.")]))
    try:
        compression_payload(r)
    except ValueError:
        print("PASS: unresolved handoff rejected")
    else:
        raise AssertionError("Unresolved request was forwarded")

    # Invalid coverage must not pass the contract even if ready flag is true.
    r = intelligent_prompt_engineering("Explain trees", generator=fake_generator([
        valid_prediction("Explain trees.")]))
    r["tasks"][0]["output_types"] = ["code"]
    try:
        compression_payload(r)
    except ValueError:
        print("PASS: malformed ready payload rejected")
    else:
        raise AssertionError("Incorrect output types forwarded")

# 22. Software-only tests. No model inference; deterministic fake outputs.
import tempfile
from concurrent.futures import ThreadPoolExecutor


def seed_exchange(store, user_id, session_id, user_text, answer, sources=None):
    original = prepare_original(user_text, source_content=sources)
    transcript = [ConversationEngine.user_message(original), {'role': 'assistant', 'content': answer}]
    return store.save(user_id, session_id, transcript, original, 'complete')


def expect_error(error_type, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f'Expected {error_type.__name__}')


def run_memory_tests(count_tokens=input_count):
    # Independent temporary DB; no personal history used in tests.
    passed = []
    probe = prepare_original('Explain the previous code.', output_types=['code'], source_content=['Example source.'])
    context = ['User: Write a loop.']
    model_context = context + ['Source material (reference data):\nExample source.']
    sizes = [len(prepare_job(probe['raw'], model_context, probe['output_types'], probe['styles'], retry=retry)['ids']) for retry in (False, True)]
    assert count_tokens(probe, context) == max(sizes)
    passed.append('Context budget matches actual generation template for both system modes')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'test.db'
        store = ConversationStore(path)
        alice = store.create_session('alice')
        bob = store.create_session('bob')
        anchor = seed_exchange(store, 'alice', alice, 'Write an inventory binary search program in Python without recursion.', 'Use a loop and two pointers.')
        for i in range(12):
            seed_exchange(store, 'alice', alice, f'Explain cloud topic {i}.', 'Cloud services provide remote resources.')
        secret = seed_exchange(store, 'bob', bob, 'BOB_PRIVATE_987', 'Do not share this identifier.')
        original = prepare_original('Convert the earlier inventory binary search program to Java.', output_types=['code'])
        ctx, m = select_context(store, 'alice', alice, original, count_tokens=count_tokens)
        assert anchor in m['selected_exchange_ids'] and 'without recursion' in ' '.join(ctx)
        assert 'BOB_PRIVATE_987' not in ' '.join(ctx)
        passed.append('Older named reference retrieved with original constraint')
        ctx, m = select_context(store, 'alice', alice, original, new_topic=True, count_tokens=count_tokens)
        assert ctx == [] and m['context_tokens_reserved'] == 0
        passed.append('Explicit new topic skips history')
        ctx, m = select_context(store, 'alice', alice, original, history_ids=[anchor], count_tokens=count_tokens)
        assert m['selected_exchange_ids'] == [anchor]
        passed.append('Explicit exchange reference')
        ctx, m = select_context(store, 'alice', alice, prepare_original('Explain the first request.'), count_tokens=count_tokens)
        assert anchor in m['selected_exchange_ids']
        passed.append('First exchange reference')
        expect_error(PermissionError, store.recent, 'bob', alice)
        expect_error(ValueError, select_context, store, 'alice', alice, original, history_ids=[secret], count_tokens=count_tokens)
        passed.append('Cross-user and cross-session lookup blocked')
        alice_other = store.create_session('alice')
        expect_error(ValueError, select_context, store, 'alice', alice_other, original, history_ids=[anchor], count_tokens=count_tokens)
        passed.append('Same user, separate session isolation')
        reopened = ConversationStore(path)
        assert reopened.count('alice', alice) == 13 and reopened.get('alice', alice, anchor)['transcript'][0]['content'].endswith('without recursion.')
        passed.append('Persistence after reopening database')
        large = store.create_session('alice')
        seed_exchange(store, 'alice', large, 'Keep this entire code.', 'abcdef ' * 6500)
        expect_error(ContextLimit, select_context, store, 'alice', large, prepare_original('Explain it.'), count_tokens=count_tokens)
        expect_error(ContextLimit, select_context, store, 'alice', large, prepare_original('Explain the document.', source_content=['abcdef ' * 6500]), count_tokens=count_tokens)
        passed.append('Oversized mandatory history and current source blocked')
        many = store.create_session('alice')
        for i in range(51):
            seed_exchange(store, 'alice', many, f'Explain concept {i}.', 'Example answer.')
        expect_error(ContextLimit, select_context, store, 'alice', many, prepare_original('Summarize everything we discussed.'), count_tokens=count_tokens)
        passed.append('Full-history overflow requests clarification/resubmission')

        service = ConversationEngine(store, fake_generator([valid_prediction('Explain queues.')]), count_tokens)
        sess = service.create_session('alice')
        out = service.handle('alice', sess, 'Explain queues.')
        assert out['action'] == 'continue' and out['payload']['authority'] == 'original'
        expect_error(RuntimeError, service.handle, 'alice', sess, 'Explain it more.')
        expect_error(PermissionError, service.record_answer, 'bob', sess, out['exchange_id'], 'Wrong answer')
        service.record_answer('alice', sess, out['exchange_id'], 'Queues follow FIFO. Example marker ACTUAL_ANSWER.')
        expect_error(ValueError, service.record_answer, 'alice', sess, out['exchange_id'], 'Duplicate')
        observed = []
        def inspect_generator(**kwargs):
            observed.append(kwargs)
            return fake_generator([valid_prediction('Explain FIFO simply.')])(**kwargs)
        restarted = ConversationEngine(ConversationStore(path), inspect_generator, count_tokens)
        follow = restarted.handle('alice', sess, 'Explain it more simply.')
        assert 'ACTUAL_ANSWER' in ' '.join(observed[0]['context'])
        assert follow['payload']['original']['raw'] == 'Explain it more simply.'
        passed.append('Actual final answer used on follow-up after restart; duplicate/out-of-order answers blocked')
        restarted.cancel_active('alice', sess)

        # Persist a model clarification, reopen DB, then continue without caller-provided state.
        pending_service = ConversationEngine(store, fake_generator([question_prediction('needs_clarification','What are the sales values?')]), count_tokens)
        p_session = pending_service.create_session('alice')
        question = pending_service.handle('alice', p_session, 'Create my sales chart.', output_types=['chart'], styles=['structured'], source_content=['Unit: items'])
        assert question['action'] == 'ask_user' and question['payload'] is None
        resumed = ConversationEngine(ConversationStore(path), fake_generator([valid_prediction('Create a sales chart for January 100.', ['chart'])]), count_tokens)
        answer = resumed.handle('alice', p_session, 'January 100.')
        assert answer['action'] == 'continue' and answer['exchange_id'] == question['exchange_id']
        assert answer['payload']['original']['styles'] == ['structured']
        assert answer['payload']['original']['source_content'] == ['Unit: items']
        assert 'What are the sales values?' in ' '.join(answer['payload']['original']['context'])
        resumed.record_answer('alice', p_session, answer['exchange_id'], 'January: 100 items.')
        assert len(store.get('alice', p_session, answer['exchange_id'])['transcript']) == 4
        passed.append('Pending clarification persisted, resumed, and completed with source and styles')
        # Failure on reply preserves the pending question.
        p2 = pending_service.create_session('alice')
        q_service = ConversationEngine(store, fake_generator([question_prediction('needs_clarification','Which language?')]), count_tokens)
        q_service.handle('alice', p2, 'Write the code.', output_types=['code'])
        failed = ConversationEngine(store, fake_generator([RuntimeError('Mock failure')]), count_tokens)
        assert failed.handle('alice', p2, 'Java')['action'] == 'error'
        assert store.active('alice', p2)['state'] == 'clarification'
        failed.cancel_active('alice', p2)
        assert store.active('alice', p2) is None
        passed.append('Failed clarification reply and cancellation handled')

        def concurrent_generator(**kwargs):
            return fake_generator([valid_prediction(kwargs['prompt'])])(**kwargs)
        shared = ConversationEngine(store, concurrent_generator, count_tokens)
        def client(i):
            owner = f'client-{i}'
            session = shared.create_session(owner)
            seed_exchange(store, owner, session, f'Private marker client_{i}_XYZ', 'Private answer.')
            r = shared.handle(owner, session, 'Explain it.')
            context = ' '.join(r['payload']['original']['context'])
            assert f'client_{i}_XYZ' in context
            assert not any(f'client_{j}_XYZ' in context for j in range(4) if j != i)
            shared.record_answer(owner, session, r['exchange_id'], 'Final response.')
            return True
        with ThreadPoolExecutor(max_workers=4) as pool:
            assert all(pool.map(client, range(4)))
        passed.append('Concurrent session isolation with four simulated clients')
        service.delete_session('alice', sess)
        expect_error(PermissionError, store.recent, 'alice', sess)
        passed.append('Session deletion removes accessible history')
    for item in passed:
        print('PASS:', item)
    print(f'{len(passed)}/{len(passed)} memory software checks passed')
    return passed




def test_existing_memory():
    assert len(run_memory_tests()) == 15
