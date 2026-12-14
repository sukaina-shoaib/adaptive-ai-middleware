import json, hashlib, random, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from business.single_pass import style_contract
from business.structured_plan import CompactPlan
from business.semantic_policy import FINAL_GUIDANCE as GUIDANCE
from business.domain import EngineerRequest, PlanBuilder

def train():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
    from peft import PeftModel, prepare_model_for_kbit_training
    name = 'Qwen/Qwen3-4B'
    tokenizer = AutoTokenizer.from_pretrained(name)
    rows = [json.loads(line) for line in Path('training/final43_train.jsonl').read_text().splitlines() if line.strip()]
    if len(rows)<100: raise ValueError('Add at least 100 reviewed examples before training; preferably thousands.')
    random.Random(42).shuffle(rows)
    validation_rows = [json.loads(line) for line in Path("training/final43_validation.jsonl").read_text().splitlines() if line.strip()]
    train_count = len(rows)
    samples=[]
    for row in rows + validation_rows:
        req=EngineerRequest.model_validate(row['input'])
        CompactPlan().build(row["output"],req,PlanBuilder(strict=True))
        messages=[{"role":"system","content":GUIDANCE},{"role":"user","content":json.dumps({**req.model_dump(),"style_requirements":style_contract(req.styles)},ensure_ascii=False,separators=(",",":"))}]
        prefix=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        target=json.dumps(row['output'],ensure_ascii=False,separators=(',',':'))+tokenizer.eos_token
        a=tokenizer(prefix,add_special_tokens=False).input_ids
        b=tokenizer(target,add_special_tokens=False).input_ids
        if len(a)+len(b)>2048: raise ValueError('Training example exceeds 2048 tokens; review it')
        samples.append({'input_ids':a+b,'labels':[-100]*len(a)+b})
    def collate(batch):
        size=max(len(x['input_ids']) for x in batch)
        return {k:torch.tensor([x[k]+[pad]*(size-len(x[k])) for x in batch]) for k,pad in [('input_ids',tokenizer.pad_token_id),('labels',-100)]} | {'attention_mask':torch.tensor([[1]*len(x['input_ids'])+[0]*(size-len(x['input_ids'])) for x in batch])}
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16)
    model=AutoModelForCausalLM.from_pretrained(name,quantization_config=quant,device_map={'':0},torch_dtype=torch.float16)
    model=prepare_model_for_kbit_training(model)
    model=PeftModel.from_pretrained(model,os.environ['PE_TRAINING_PARENT_ADAPTER'],is_trainable=True)
    model.config.use_cache=False
    cut=train_count
    args=TrainingArguments(output_dir='checkpoints_final43',per_device_train_batch_size=1,per_device_eval_batch_size=1,gradient_accumulation_steps=8,num_train_epochs=float(os.getenv("PE_EPOCHS", "1")),learning_rate=1e-5,fp16=False,gradient_checkpointing=True,optim='paged_adamw_8bit',eval_strategy='steps',save_strategy='steps',eval_steps=25,save_steps=25,save_total_limit=2,load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,report_to='none',remove_unused_columns=False,seed=42)
    trainer=Trainer(model=model,args=args,train_dataset=samples[:cut],eval_dataset=samples[cut:],data_collator=collate)
    from transformers.trainer_utils import get_last_checkpoint
    from transformers import EarlyStoppingCallback
    trainer.add_callback(EarlyStoppingCallback(early_stopping_patience=2))
    checkpoint = get_last_checkpoint("checkpoints_final43") if Path("checkpoints_final43").exists() else None
    trainer.train(resume_from_checkpoint=checkpoint)
    print("Peak allocated GPU GiB:", torch.cuda.max_memory_allocated()/1024**3)
    folder=Path('models/final43_candidate'); model.save_pretrained(folder)
    with (folder/'adapter_model.safetensors').open('rb') as f: (folder/'sha256.txt').write_text(hashlib.file_digest(f,'sha256').hexdigest())
    (folder/'training_log.json').write_text(json.dumps(trainer.state.log_history,indent=2))
if __name__=='__main__': train()
