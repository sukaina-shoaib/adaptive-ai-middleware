"""Beginner-friendly client: test the HTTP interface without changing service code."""
import argparse
import getpass
import json
import re
from time import perf_counter
from uuid import uuid4
import httpx


def run_test(base_url, api_key, require_real_model=False):
    with httpx.Client(base_url=base_url, headers={'X-API-Key': api_key}, timeout=900,
                      trust_env=False) as client:
        def call(method, path, **kwargs):
            response = client.request(method, path, **kwargs)
            if response.status_code == 401:
                raise RuntimeError('Invalid API key. Use the current private key for this database volume.')
            response.raise_for_status()
            return response.json()

        health = call('GET', '/health')
        print('Health:', health)
        if require_real_model and health['mode'] == 'mock':
            raise RuntimeError('Real model required, but the server is running in mock mode.')
        session_id = call('POST', '/sessions')['session_id']
        print('Session:', session_id)
        prompts = ['Explain queues using easy words.', 'Explain it with an example.']
        for index, prompt in enumerate(prompts):
            started = perf_counter()
            result = call('POST', '/optimize', json={
                'session_id': session_id, 'prompt': prompt, 'output_types': ['text'],
                'styles': ['beginner'], 'request_id': uuid4().hex})
            print(json.dumps(result, indent=2, ensure_ascii=False))
            print(f'HTTP elapsed: {perf_counter() - started:.3f} seconds')
            if result['action'] != 'continue':
                raise RuntimeError('Smoke fixture did not yield a runnable plan. Inspect output and cancel the pending exchange if needed.')
            if require_real_model and result['metrics']['actual_output_tokens_all_attempts'] <= 0:
                raise RuntimeError('No real generated tokens were reported.')
            if index == 1 and not result['payload']['original']['context']:
                raise RuntimeError('Previous context is missing.')
            # Only a fixture: this service does not generate the final assistant answer.
            call('POST', '/messages', json={'session_id': session_id,
                 'exchange_id': result['exchange_id'],
                 'answer': 'Test fixture: a queue follows FIFO, first in first out.'})
        history = call('GET', '/history/' + session_id)
        if len(history['exchanges']) != 2 or any(row['state'] != 'complete' for row in history['exchanges']):
            raise RuntimeError('Conversation history check failed.')
        print('History:', json.dumps(history, indent=2, ensure_ascii=False))
        print('PASS: HTTP conversation smoke test. Test session retained for inspection.')
        print('Real-model semantics require separate review; test answers are fixtures.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--visible-key', action='store_true', help='Visible input for terminals with hidden paste issues')
    parser.add_argument('--require-real-model', action='store_true')
    args = parser.parse_args()
    if args.visible_key:
        print('Visible key entry: do not share this terminal output.')
        key = input('Enter private API key: ').strip()
    else:
        key = getpass.getpass('Paste private API key (hidden): ').strip()
    if not re.fullmatch(r'[A-Za-z0-9_-]{20,256}', key):
        parser.exit(1, 'Invalid key format. Paste only the generated key, without its label.\n')
    try:
        run_test(args.url, key, args.require_real_model)
    except (httpx.HTTPError, RuntimeError, KeyError) as error:
        # Do not print credentials or raw exception request headers.
        if isinstance(error, httpx.HTTPStatusError):
            message = f'HTTP {error.response.status_code}; check server output and /docs.'
        elif isinstance(error, httpx.HTTPError):
            message = 'Cannot complete HTTP request. Check the server and port.'
        else:
            message = str(error)
        parser.exit(1, 'Test failed: ' + message + '\n')


if __name__ == '__main__':
    main()
