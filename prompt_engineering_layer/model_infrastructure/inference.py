import os
import json
from pathlib import Path
from model_infrastructure.configuration import CheckpointVerifier


class AcceleratedDecoder:
    def decode(self, text):
        # Accept one complete plan, optionally fenced. Never silently discard a second plan.
        text = text.strip().lstrip('\ufeff').strip()
        if text.startswith('```'):
            first, sep, rest = text.partition('\n')
            if not sep or first.lower() not in ('```', '```json'):
                raise ValueError('Invalid JSON fence')
            text = rest.strip()
        obj, end = json.JSONDecoder().raw_decode(text)
        tail = text[end:].strip()
        if tail not in ('', '```', '<|im_end|>', '<|endoftext|>'):
            raise ValueError('Unexpected trailing content after plan')
        if not isinstance(obj, dict):
            raise ValueError('Expected a JSON plan object')
        return obj


def generation_schema(config):
    from business.domain import TaskPlan
    if getattr(config, "unified_first", False):
        from business.unified_plan import UnifiedOutput
        return UnifiedOutput.model_json_schema()
    if config.task_first:
        from business.adaptive_plan import AdaptiveOutput
        return AdaptiveOutput.model_json_schema()
    if config.compact_plan:
        from business.structured_plan import Compact
        schema = Compact.model_json_schema()
        for obj in [schema, *schema.get('$defs', {}).values()]:
            obj['required'] = list(obj['properties'])
            for prop in obj['properties'].values():
                prop.pop('default', None)
    else:
        schema = TaskPlan.model_json_schema()
        job = schema['$defs']['EngineeredJob']
        for field in ('plan','status'):
            job['properties'].pop(field,None)
        for obj in (schema,job):
            obj['required'] = list(obj['properties'])
            obj['additionalProperties'] = False
    return schema


class InferenceBackend:
    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        CheckpointVerifier().verify(config)
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.model_name)
        quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16)
        if config.backend == 'fp16':
            base = AutoModelForCausalLM.from_pretrained(config.model_name,device_map={'':0},torch_dtype=torch.float16,attn_implementation='sdpa')
            self.model = PeftModel.from_pretrained(base,config.adapter).merge_and_unload().eval()
        else:
            base = AutoModelForCausalLM.from_pretrained(config.model_name,quantization_config=quant,device_map={'':0},torch_dtype=torch.float16)
            self.model = PeftModel.from_pretrained(base,config.adapter).eval()
        for key in ('temperature','top_p','top_k'):
            setattr(self.model.generation_config,key,None)
        self.decoder = AcceleratedDecoder()
        self.grammar = None
        if config.structured:
            import xgrammar as xgr
            from business.domain import TaskPlan
            info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.model.config.vocab_size)
            schema = generation_schema(config)
            self.grammar = xgr.GrammarCompiler(info).compile_json_schema(schema)
    def generate(self, messages):
        import torch
        text = self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs = self.tokenizer(text,return_tensors='pt',add_special_tokens=False).to(self.model.device)
        if inputs.input_ids.shape[1] > self.config.max_input_tokens:
            raise ValueError('Context exceeds supported input budget')
        options = {}
        if self.grammar is not None:
            from xgrammar.contrib.hf import LogitsProcessor
            from transformers import LogitsProcessorList
            options['logits_processor'] = LogitsProcessorList([LogitsProcessor(self.grammar)])
        with torch.inference_mode():
            output = self.model.generate(**inputs,max_new_tokens=self.config.max_tokens,do_sample=False,use_cache=True,pad_token_id=self.tokenizer.eos_token_id,**options)
        raw = self.tokenizer.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        self.last_raw = raw
        self.last_token_counts = {"input_tokens": int(inputs.input_ids.shape[1]), "generated_tokens": int(output.shape[1] - inputs.input_ids.shape[1])}
        return self.decoder.decode(raw)


