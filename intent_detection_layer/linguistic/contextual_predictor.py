import json
import time
from pathlib import Path
from .baseline_reasoning import HybridIntentPredictor as V42
from intelligence_layer.config import LABELS
from .contextual_roles import ContextualRoleExtractor
from .contextual_policy import reconcile

ROOT=Path(__file__).resolve().parent
POLICY_PATH=ROOT/'artifacts'/'selected_policy.json'

class HybridIntentPredictor:
    def __init__(self, policy=None):
        self.policy=policy if policy is not None else json.loads(POLICY_PATH.read_text(encoding='utf-8'))['policy']
        self.old=V42()
        self.extractor=ContextualRoleExtractor()

    def collect(self,prompt):
        start=time.perf_counter()
        old=self.old.predict(prompt)
        base={'vector':old['v41_vector'],'marginals':old['v41_marginals'],'state_probabilities':old['state_probabilities']}
        evidence=[]
        error=old.get('parser_error')
        # Reuse loaded parser/classifier, not another copy of the models.
        if not error:
            try:
                analysis=self.old.analyzer.analyze(prompt)
                raw=self.extractor.extract(analysis['trees'])
                if len(raw)>24:
                    error='V42.1 evidence limit exceeded'
                else:
                    evidence=self.old.classifier.classify_evidence(raw)
            except Exception as exc:
                error=f'{type(exc).__name__}: {exc}'
        return {'prompt':prompt,'base':base,'v42':old['target_vector'],'evidence':evidence,'error':error,'seconds':time.perf_counter()-start}

    def predict(self,prompt):
        row=self.collect(prompt)
        vector,changes=reconcile(row['base'],row['v42'],row['evidence'],self.policy)
        return {**row,'target_vector':vector,'intents':[l for l,v in zip(LABELS,vector) if v],'changes':changes,'policy':self.policy['name']}

    def close(self):
        self.old.close()
