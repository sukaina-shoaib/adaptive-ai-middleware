"""API adapter. Keep the original V41 adapter and reuse its loaded ML model."""
import logging
import os
from threading import RLock

from intelligence_layer.config import LABELS
from intelligence_layer.v41_service_predictor import FinalIntentPredictor as V41Adapter

LOG = logging.getLogger(__name__)


def checked_vector(value):
    value = list(value)
    if len(value) != len(LABELS) or any(x not in (0, 1) for x in value):
        raise ValueError('Invalid intent vector')
    return [int(x) for x in value]


class FinalIntentPredictor:
    def __init__(self):
        self.mode = os.environ.get('ASKLY_PREDICTOR', 'hybrid').strip().lower()
        if self.mode not in ('v41', 'hybrid'):
            raise ValueError('ASKLY_PREDICTOR must be v41 or hybrid')
        self.lock = RLock()
        self.closed = False
        self.hybrid = None
        if self.mode == 'v41':
            self.baseline = V41Adapter()
            self.model_version = self.baseline.model_version
        else:
            from linguistic.hybrid_predictor import FinalRulePredictor
            self.hybrid = FinalRulePredictor()
            try:
                # Bypass the original adapter constructor to avoid loading a
                # second model. The existing adapter uses self.model and
                # self.model_version; check the original file before installing.
                self.baseline = V41Adapter.__new__(V41Adapter)
                self.baseline.model = self.hybrid.model.old.model
                self.baseline.model_version = 'V41'
                self.model_version = 'Askly-Hybrid'
            except Exception:
                self.hybrid.close()
                raise
        self.model = self.baseline.model

    def predict(self, prompt):
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Prompt must be a nonempty string')
        with self.lock:
            if self.closed:
                raise RuntimeError('Predictor closed')
            # Preserve the existing detailed response format and baseline scores.
            baseline = self.baseline.predict(prompt)
            if self.mode == 'v41':
                return baseline
            original = checked_vector(baseline['target_vector'])
            result = dict(baseline)
            result['model'] = self.model_version
            self._set_vector(result, original)
            reason = None
            try:
                candidate = self.hybrid.predict(prompt.strip())
                if checked_vector(candidate['base']['vector']) != original:
                    reason = 'baseline_mismatch'
                elif candidate.get('error'):
                    reason = ('evidence_limit' if candidate['error'] == 'V42.1 evidence limit exceeded'
                              else 'evidence_processing_error')
                else:
                    vector = checked_vector(candidate['target_vector'])
                    self._set_vector(result, vector)
            except Exception as exc:
                # Never log prompts or exception text, which may contain inputs.
                LOG.warning('Hybrid exception type=%s', type(exc).__name__)
                reason = 'hybrid_exception'
            if reason:
                LOG.warning('Hybrid retained V41: %s', reason)
            # Scores in the original detailed schema are V41 scores, not
            # calibrated probabilities for the rule-adjusted combination.
            result['fusion_candidate'] = str(baseline.get('fusion_candidate', 'V41')) + (
                '|v41_fallback:' + reason if reason else '|hybrid:baseline_scores')
            return result

    @staticmethod
    def _set_vector(result, vector):
        result['target_vector'] = vector
        result['intents'] = [label for label, bit in zip(LABELS, vector) if bit]

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            if self.hybrid is not None:
                self.hybrid.close()
            elif callable(getattr(self.baseline, 'close', None)):
                self.baseline.close()
