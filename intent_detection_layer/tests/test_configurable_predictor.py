"""Adapter-only smoke tests with fake models; no production weights loaded."""
import importlib.util
import os
from pathlib import Path
import sys
import types
from unittest.mock import patch


def module(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


class Base:
    def __init__(self):
        self.model = object()
        self.model_version = 'V41'

    def predict(self, prompt):
        return {'prompt': prompt, 'model': self.model_version, 'target_vector': [0,0,1,0,0],
                'intents': ['Image'], 'confidence': .91, 'fusion_candidate': 'test'}


class Hybrid:
    def __init__(self):
        self.model = types.SimpleNamespace(old=types.SimpleNamespace(model=object()))
        self.response = {'base': {'vector': [0,0,1,0,0]}, 'target_vector': [1,0,0,0,0], 'error': None}
        self.closed = False

    def predict(self, prompt):
        if self.response is None:
            raise RuntimeError('fake error')
        return self.response

    def close(self):
        self.closed = True


def main():
    mods = {'intelligence_layer.config': module('intelligence_layer.config', LABELS=['Text','Code','Image','Diagram','Chart']),
            'intelligence_layer.v41_service_predictor': module('intelligence_layer.v41_service_predictor', FinalIntentPredictor=Base),
            'linguistic.hybrid_predictor': module('linguistic.hybrid_predictor', FinalRulePredictor=Hybrid)}
    with patch.dict(sys.modules, mods):
        path = Path(__file__).resolve().parents[1] / 'intelligence_layer' / 'configurable_predictor.py'
        spec = importlib.util.spec_from_file_location('adapter_under_test', path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        with patch.dict(os.environ, {'ASKLY_PREDICTOR':'v41'}):
            p = m.FinalIntentPredictor()
            assert p.predict('x')['intents'] == ['Image']
            p.close()
        print('PASS: baseline mode')
        with patch.dict(os.environ, {'ASKLY_PREDICTOR':'hybrid'}):
            p = m.FinalIntentPredictor()
            assert p.baseline.model is p.hybrid.model.old.model
            assert p.predict(' x ')['intents'] == ['Text']
            assert p.predict(' x ')['prompt'] == ' x '
            assert p.predict('x')['confidence'] == .91
            print('PASS: shared model, hybrid vector, baseline metadata')
            p.hybrid.response['error'] = 'V42.1 evidence limit exceeded'
            assert p.predict('x')['intents'] == ['Image']
            print('PASS: controlled fallback')
            p.hybrid.response['error'] = None
            p.hybrid.response['base']['vector'] = [1,0,0,0,0]
            assert p.predict('x')['intents'] == ['Image']
            print('PASS: baseline mismatch fallback')
            p.hybrid.response = None
            assert p.predict('x')['intents'] == ['Image']
            print('PASS: exception fallback')
            try:
                p.predict(' ')
            except ValueError:
                pass
            else:
                raise AssertionError('blank accepted')
            p.close(); p.close()
            assert p.hybrid.closed
            print('PASS: input validation and close')
        with patch.dict(os.environ, {'ASKLY_PREDICTOR':'typo'}):
            try:
                m.FinalIntentPredictor()
            except ValueError:
                pass
            else:
                raise AssertionError('invalid mode accepted')
        print('PASS: invalid configuration rejected')

if __name__ == '__main__':
    main()
