"""Model backend. Mock mode is only for testing software, not intelligence."""
import json
import re
import gc
import logging
from threading import Lock
from time import perf_counter
from prompt_service.config import SYSTEM, FULL_SYSTEM, MAX_INPUT_TOKENS, MAX_NEW_TOKENS


def serialize_model_request(request):
    """Keep literal chat-control markers from becoming actual role delimiters.

    Only change the serialized copy sent to the model; stored input is untouched.
    This reduces one injection mechanism, not all natural-language injection.
    """
    text = json.dumps(request, ensure_ascii=False)
    return re.sub(r"<\|[A-Za-z0-9_]+\|>",
                  lambda match: r"\u003c" + match.group(0)[1:], text)


class PromptInputFormatter:
    """Common chat formatting and exact/approximate token accounting."""

    def __init__(self, settings):
        self.mode = settings.mode
        self.lock = Lock()
        self.oom_type = MemoryError

    def token_ids(self, system, request):
        raise NotImplementedError

    def clear_memory(self):
        gc.collect()

    def prepare(self, prompt, context=None, output_types=None, styles=None, retry=False, _enforce_limit=True):
        request = {'prompt': prompt, 'context': [] if context is None else context,
                   'output_types': ['text'] if output_types is None else output_types,
                   'styles': ['default'] if styles is None else styles}
        system = FULL_SYSTEM if retry else SYSTEM
        ids = self.token_ids(system, request)
        if _enforce_limit and len(ids) > MAX_INPUT_TOKENS:
            raise ValueError('Input exceeds the prototype token limit.')
        return {'ids': ids, 'mode': 'Full' if retry else 'Minimal', 'request': request}

    def count(self, original, context):
        context = list(context) + ['Source material (reference data):\n' + s for s in original['source_content']]
        # Reserve for both system instructions; measure full formatted input, even if oversized.
        return max(len(self.prepare(original['raw'], context, original['output_types'], original['styles'], retry, _enforce_limit=False)['ids']) for retry in (False, True))


class MockModelBackend(PromptInputFormatter):
    """Echo instructions for software tests; never use as real AI output."""

    def token_ids(self, system, request):
        # Approximate counts only: not the Qwen tokenizer.
        raw = system + serialize_model_request(request)
        size = 12 + sum(max(1, (len(piece) + 3) // 4)
                        for piece in re.findall(r'\w+|[^\w\s]', raw))
        ids = [0] * size
        return ids

    def run_batch(self, jobs):
        results = []
        for job in jobs:
            request = job['request']
            prediction = {
                'status': 'valid',
                'tasks': [{
                    'output_types': request['output_types'],
                    'optimized_prompt': request['prompt'],
                }],
                'clarification': '',
            }
            results.append({
                'prediction': json.dumps(prediction),
                'input_tokens': len(job['ids']),
                'output_tokens': 0,
                'execution_time': 0.0,
                'system_mode': job['mode'],
            })
        return results


class QwenModelBackend(PromptInputFormatter):
    """Load the existing FP32 base model and V4 LoRA adapter once."""

    def __init__(self, settings):
        super().__init__(settings)
        # Heavy dependencies are imported only when real inference is enabled.
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import PeftModel
        self.torch = torch
        self.oom_type = torch.OutOfMemoryError
        path = settings.adapter_path
        for name in ('adapter_config.json', 'adapter_model.safetensors'):
            if not (path / name).is_file():
                raise FileNotFoundError(f'Missing {name} in {path}. Extract the V4 adapter here.')
        adapter_config = json.loads((path / 'adapter_config.json').read_text(encoding='utf-8'))
        base_name = adapter_config['base_model_name_or_path']
        revision = settings.model_revision
        if revision is None:
            saved_revision = adapter_config.get('revision')
            if isinstance(saved_revision, str) and re.fullmatch(r'[0-9a-fA-F]{40}', saved_revision):
                revision = saved_revision
        if revision is None:
            logging.getLogger(__name__).warning('Base model revision is not pinned; set FYP_MODEL_REVISION')
        self.device = 'cuda:0' if self.mode == 'cuda' else 'cpu'
        if self.mode == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use cpu or mock mode.')
        if self.mode == 'cpu':
            torch.set_num_threads(settings.cpu_threads)
        if (path / 'tokenizer.json').exists():
            self.tokenizer = AutoTokenizer.from_pretrained(str(path), trust_remote_code=False)
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(base_name, revision=revision,
                                                          trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = 'left'
        base = AutoModelForCausalLM.from_pretrained(base_name, revision=revision, dtype=torch.float32,
                 device_map={'': 0} if self.mode == 'cuda' else None, attn_implementation='eager', trust_remote_code=False, use_safetensors=True)
        self.model = PeftModel.from_pretrained(base, str(path), adapter_name='V4',
                        is_trainable=False, autocast_adapter_dtype=False)
        self.model.set_adapter('V4')
        self.model.requires_grad_(False)
        self.model.to(dtype=torch.float32)
        self.model.config.use_cache = True
        self.model.eval()

    def token_ids(self, system, request):
        with self.lock:
            if system is None:
                # Evaluation only: Qwen's chat template may insert a default system
                # message. Match the original no-system Qwen ChatML experiment.
                rendered = ("<|im_start|>user\n" + serialize_model_request(request)
                            + "<|im_end|>\n<|im_start|>assistant\n")
            else:
                rendered = self.tokenizer.apply_chat_template([
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': serialize_model_request(request)}
                ], tokenize=False, add_generation_prompt=True)
            ids = self.tokenizer(rendered, add_special_tokens=False)['input_ids']
        return ids

    def run_batch(self, jobs):
        torch = self.torch
        with self.lock:
            encoded = self.tokenizer.pad({'input_ids': [j['ids'] for j in jobs]}, padding=True, return_attention_mask=True, return_tensors='pt')
        encoded = encoded.to(self.device)
        width = encoded['input_ids'].shape[1]
        if self.mode == 'cuda':
            torch.cuda.synchronize()
        start = perf_counter()
        with torch.inference_mode():
            output = self.model.generate(**encoded, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                        temperature=None, top_p=None, top_k=None, use_cache=True,
                        pad_token_id=self.tokenizer.pad_token_id)
        if self.mode == 'cuda':
            torch.cuda.synchronize()
        elapsed = perf_counter() - start
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        results = []
        for job, row in zip(jobs, output):
            ids = row[width:].tolist()
            for i, token in enumerate(ids):
                if token in eos_ids:
                    ids = ids[:i+1]
                    break
            with self.lock:
                prediction = self.tokenizer.decode(ids, skip_special_tokens=True).strip()
            results.append({'prediction': prediction, 'input_tokens': len(job['ids']),
                            'output_tokens': len(ids), 'execution_time': round(elapsed, 2), 'system_mode': job['mode']})
        return results

    def clear_memory(self):
        gc.collect()
        if self.mode == 'cuda':
            self.torch.cuda.empty_cache()


def create_model_backend(settings):
    """Factory: configuration selects a strategy without changing the optimizer."""
    if settings.mode == 'mock':
        return MockModelBackend(settings)
    return QwenModelBackend(settings)
