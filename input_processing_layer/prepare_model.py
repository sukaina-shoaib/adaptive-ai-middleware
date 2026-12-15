"""Download once, export DistilBERT and quantize its linear layers for CPU."""
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='models/spelling')
    args = parser.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForMaskedLM
    from onnxruntime.quantization import quantize_dynamic, QuantType
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    name = 'distilbert/distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForMaskedLM.from_pretrained(name, attn_implementation='eager').eval()
    class ExportModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model
        def forward(self, input_ids, attention_mask):
            return self.model(input_ids=input_ids, attention_mask=attention_mask).logits
    batch = tokenizer('wear a [MASK]', return_tensors='pt')
    raw = folder / 'model.fp32.onnx'
    with torch.no_grad():
        torch.onnx.export(ExportModel().eval(), (batch['input_ids'], batch['attention_mask']), str(raw), input_names=['input_ids','attention_mask'], output_names=['logits'], dynamic_axes={'input_ids':{0:'batch',1:'sequence'},'attention_mask':{0:'batch',1:'sequence'},'logits':{0:'batch',1:'sequence'}}, opset_version=17, dynamo=False)
    quantize_dynamic(str(raw), str(folder / 'model.int8.onnx'), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'], per_channel=True)
    tokenizer.save_pretrained(folder)
    from business_layer.spell_corrector import ContextScorer
    scorer = ContextScorer(folder)
    assert scorer.score('I wear a', '', ['sock','socket'])
    raw.unlink()
    print('INT8 model ready:', folder.resolve())

if __name__ == '__main__':
    main()
