"""Experimental predictor; always exposes the candidate, never silently deploys it."""
from .contextual_predictor import HybridIntentPredictor
from intelligence_layer.config import LABELS
from .reconciliation import reconcile

class FinalRulePredictor:
    def __init__(self):
        self.model = HybridIntentPredictor(policy={'name': 'v42_retained'})

    def collect(self, prompt):
        return self.model.collect(prompt)

    def predict(self, prompt):
        row = self.collect(prompt)
        result = reconcile(row)
        return {**row, 'target_vector': result['vector'],
                'intents': [label for label, bit in zip(LABELS, result['vector']) if bit],
                'changes': result['changes'], 'abstentions': result['abstentions'],
                'policy': 'fixed_rules_experimental'}

    def close(self):
        self.model.close()
