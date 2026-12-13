"""Live API checks and comparison against the original saved evaluation."""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen

LABELS = ['Text', 'Code', 'Image', 'Diagram', 'Chart']
PROMPT = 'Explain binary search and draw its workflow, but do not generate code.'

class HybridVerifier:
    def __init__(self, url):
        self.url = url.rstrip('/')

    def request(self, path, prompt=None):
        body = None if prompt is None else json.dumps({'prompt': prompt}).encode()
        req = Request(self.url + path, data=body, headers={'Content-Type': 'application/json'})
        with urlopen(req, timeout=180) as response:
            return json.load(response)

    def check(self):
        for path in ('/', '/ready'):
            result = self.request(path)
            assert result['model'] == 'Askly-Hybrid', result
            print('PASS', path, result['model'])
        result = self.request('/predict', PROMPT)
        print(json.dumps(result, indent=2))
        assert result['model'] == 'Askly-Hybrid', result
        assert result['target_vector'] == [1,0,0,1,0], result
        assert 'Code' in result['detected_prohibitions'], 'Code prohibition not detected'
        states = result['state_probabilities']['Code']
        assert states['prohibited'] > max(states['neutral'], states['requested']), states
        print('PASS explicit Code prohibition')

    def benchmark(self, original=None):
        rows = json.loads((Path(__file__).parent/'tests/reference_cases.json').read_text())
        results = []
        for i, row in enumerate(rows, 1):
            result = self.request('/predict', row['prompt'])
            assert result['model'] == 'Askly-Hybrid', result
            vector = result['target_vector']
            assert len(vector) == 5 and all(x in (0,1) for x in vector), result
            old = original.request('/predict', row['prompt']) if original else None
            if old is not None:
                assert old['model'] == 'Askly-Hybrid', old
            expected_old = old['target_vector'] if old else row['candidate']
            prohibited = {label for label, bit in zip(LABELS, row['prohibited']) if bit == 1}
            detected = set(result['detected_prohibitions'])
            known = {label for label, bit in zip(LABELS, row['prohibited']) if bit in (0,1)}
            results.append(dict(index=i, correct=vector==row['expected'], original_correct=expected_old==row['expected'], match=vector==expected_old, violation=any(a==b==1 for a,b in zip(vector,row['prohibited'])), tp=len(detected & prohibited), fp=len((detected & known)-prohibited), fn=len(prohibited-detected), fallback='v41_fallback:' in result['fusion_candidate'], vector=vector, original_vector=expected_old))
            print(f'{i}/{len(rows)} match={results[-1]["match"]} correct={results[-1]["correct"]}', flush=True)
        summary={k:sum(r[k] for r in results) for k in ('correct','original_correct','match','violation','tp','fp','fn','fallback')}
        summary['total']=len(rows)
        summary['comparison']='live original API' if original else 'saved original candidate vectors'
        Path('hybrid_verification.json').write_text(json.dumps({'summary':summary,'results':results},indent=2))
        print(json.dumps(summary,indent=2))
        if summary['match'] != len(rows):
            raise SystemExit('Prediction differences found; inspect hybrid_verification.json')

if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--url',default='http://127.0.0.1:8000')
    parser.add_argument('--benchmark',action='store_true')
    parser.add_argument('--original-url')
    args=parser.parse_args()
    verifier=HybridVerifier(args.url)
    if args.benchmark:
        verifier.benchmark(HybridVerifier(args.original_url) if args.original_url else None)
    else:
        verifier.check()
