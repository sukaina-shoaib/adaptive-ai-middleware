from threading import Lock
from intelligence_layer.config import LABELS
from intelligence_layer.final_predictor import FinalIntentPredictor

class IntentService:
    """Load the predictor and validate its response for the API."""

    def __init__(self):
        self.predictor = None
        self.lock = Lock()
        self.model_version = 'not_loaded'

    def load_model(self):
        with self.lock:
            if self.predictor is None:
                print('Loading final intent model...')
                self.predictor = FinalIntentPredictor()
                self.model_version = self.predictor.model_version
                print(f'Intent model loaded: {self.model_version}')

    def is_ready(self):
        return self.predictor is not None

    def predict(self, prompt):
        if not isinstance(prompt, str):
            raise TypeError('Prompt must be a string.')
        if not prompt.strip():
            raise ValueError('Prompt cannot be empty.')
        with self.lock:
            if self.predictor is None:
                raise RuntimeError('Intent model is not loaded.')
            result = self.predictor.predict(prompt)
        vector = [int(value) for value in result['target_vector']]
        if len(vector) != len(LABELS):
            raise RuntimeError('Invalid model output dimension.')
        if any(value not in (0, 1) for value in vector):
            raise RuntimeError('Invalid model output values.')
        expected_intents = [label for label, value in zip(LABELS, vector) if value == 1]
        if result['intents'] != expected_intents:
            raise RuntimeError('Inconsistent model output.')
        result['target_vector'] = vector
        result['prompt'] = prompt
        result['status'] = 'success' if expected_intents else 'clarification_required'
        return result

intent_service = IntentService()
