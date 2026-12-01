"""Software checks for the experiment; no real Qwen weights required."""
import json
from threading import Lock

from scripts.compare_system_prompts import (build_cases, INSTRUCTIONS, score_structure,
                                    run_comparison, summarize, write_review, summarize_review)
from prompt_service.config import Settings, SYSTEM, EXTENDED_SYSTEM, FULL_SYSTEM
from prompt_service.infrastructure.model_backend import MockModelBackend, QwenModelBackend


def test_runtime_uses_minimal_and_full_not_extended():
    assert SYSTEM == 'Optimize prompts. Return JSON.'
    backend = MockModelBackend(Settings())
    first = backend.prepare('hello')
    retry = backend.prepare('hello', retry=True)
    assert first['mode'] == 'Minimal' and retry['mode'] == 'Full'
    assert len(first['ids']) < len(retry['ids'])
    assert 'typos' in EXTENDED_SYSTEM and 'spelling mistakes' in FULL_SYSTEM


def test_no_system_arm_does_not_add_default_qwen_system():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return 'system:' + messages[0]['content']
        def __call__(self, rendered, **kwargs):
            self.rendered = rendered
            return {'input_ids': [1, 2]}
    backend = QwenModelBackend.__new__(QwenModelBackend)
    backend.lock = Lock()
    backend.tokenizer = FakeTokenizer()
    backend.token_ids(None, {'prompt': 'hello'})
    assert backend.tokenizer.rendered == '<|im_start|>user\n{"prompt": "hello"}<|im_end|>\n<|im_start|>assistant\n'
    backend.token_ids(SYSTEM, {'prompt': 'hello'})
    assert backend.tokenizer.rendered == 'system:' + SYSTEM


def test_experiment_has_unique_cases_and_three_equal_arms():
    cases = build_cases()
    assert len(cases) == 36
    assert len({case['case_id'] for case in cases}) == 36
    assert set(INSTRUCTIONS) == {'none', 'minimal', 'extended'}
    assert sum(case['expected_status'] == 'conflict' for case in cases) == 2


def test_score_checks_structure_not_semantics():
    case = build_cases()[0]
    # This wrong answer satisfies the structural contract; not semantic success.
    response = json.dumps({'status': 'valid', 'tasks': [{'output_types': ['text'],
                           'optimized_prompt': 'Explain something unrelated.'}], 'clarification': ''})
    result = score_structure(response, case)
    assert result['schema_valid'] and result['status_match']
    assert 'semantic_pass' not in result
    assert not score_structure('invalid JSON', case)['schema_valid']


def test_comparison_and_blind_review(tmp_path):
    # Controlled test backend, not a real-model benchmark.
    class FakeBackend:
        def token_ids(self, system, request):
            return [1] * (len(system or '') + 1)
        def run_batch(self, jobs):
            return [{'prediction': '{"status":"valid","tasks":[{"output_types":["text"],"optimized_prompt":"Test output"}],"clarification":""}',
                     'output_tokens': 20, 'execution_time': 0.01}]
        def clear_memory(self):
            pass
    rows = list(run_comparison(FakeBackend(), build_cases()[:2]))
    assert len(rows) == 6
    for index, row in enumerate(rows):
        row['review_id'] = str(index)
    summary = summarize(rows)
    assert all(row['cases'] == 2 for row in summary)
    (tmp_path / 'raw_results.jsonl').write_text('\n'.join(json.dumps(row) for row in rows), encoding='utf-8')
    write_review(tmp_path, rows)
    assert 'instruction_mode' not in (tmp_path / 'blind_review.csv').read_text(encoding='utf-8-sig').splitlines()[0]
    summarize_review(tmp_path)
    assert 'semantic_pass_rate_pct' in (tmp_path / 'reviewed_summary.csv').read_text(encoding='utf-8-sig')
