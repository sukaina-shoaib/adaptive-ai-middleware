from fastapi.testclient import TestClient
from main import create_app
from persistence_layer.temporary_file_store import TemporaryFileStore


def test_pipeline(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'local-demo-key'}
    text = 'def f():\n    return 1\n'
    response = client.post('/process', data={'text':text}, files={'files':('main.py',text.encode())}, headers=headers)
    assert response.status_code == 200
    result = response.json()
    assert result['text'] == text
    attachment = result['attachments'][0]
    assert attachment['modality'] == 'code'
    path = '/attachments/' + attachment['attachment_id']
    assert client.get(path, headers=headers).content == text.encode()
    assert client.get(path).status_code == 401
    assert client.post('/process', data={'text':' '}, headers=headers).status_code == 400
    assert client.post('/process', data={'text':'read'}, files={'files':('fake.pdf',b'bad')}, headers=headers).status_code == 400
    assert client.post('/process', data={'text':'hello','input_type':'voice'}, headers=headers).json()['input_type'] == 'voice'


def test_video_rejected(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    for extension in ('mp4', 'webm', 'mov'):
        response = client.post('/process', data={'text':'Analyze this'}, files={'files':('video.' + extension, b'example')}, headers={'X-Service-Key':'local-demo-key'})
        assert response.status_code == 400


def test_configured_limits(tmp_path):
    from config import InputConfig
    from business_layer.input_validator import InputValidator
    validator = InputValidator()
    assert validator.size_limit('slides.pptx') == 100 * InputConfig.MB
    assert validator.size_limit('notes.txt') == 10 * InputConfig.MB
    assert validator.size_limit('data.xlsx') == 50 * InputConfig.MB

    class SmallConfig(InputConfig):
        MB = 10  # Small test units to exercise boundaries without huge files.
        MAX_TOTAL_SIZE_MB = 15
        MAX_PROMPT_LENGTH = 20

    client = TestClient(create_app(TemporaryFileStore(tmp_path), SmallConfig))
    headers = {'X-Service-Key': 'local-demo-key'}
    def send(files, text='read'):
        return client.post('/process', data={'text': text}, files=files, headers=headers)
    assert send([('files', ('a.txt', b'a' * 100))]).status_code == 200
    assert send([('files', ('a.txt', b'a' * 101))]).status_code == 400
    assert send([('files', ('a.txt', b'a' * 75))] * 2).status_code == 200
    assert send([('files', ('a.txt', b'a' * 76))] * 2).status_code == 400
    assert send([('files', ('a.txt', b'a'))] * 5).status_code == 200
    assert send([('files', ('a.txt', b'a'))] * 6).status_code == 400
    assert send([], 'x' * 21).status_code == 400


def test_spelling_and_audio(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'local-demo-key'}
    import io, wave
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b'\x00\x00' * 80)
    raw = buffer.getvalue()
    prompt = 'genrate a class digram'
    result = client.post('/process', data={'text':prompt,'input_type':'voice'}, files={'files':('lecture.wav',raw)}, headers=headers).json()
    assert result['original_text'] == prompt
    assert result['text'] == 'generate a class diagram'
    assert result['spelling_corrected']
    assert result['input_type'] == 'voice'
    attachment = result['attachments'][0]
    assert attachment['modality'] == 'audio'
    assert client.get('/attachments/'+attachment['attachment_id'],headers=headers).content == raw
    from business_layer.spell_corrector import SpellCorrector
    text = 'Use AST and Qwen with `computng` and https://example.com/documnet'
    assert SpellCorrector().correct(text)[0] == text


def test_real_world_validation(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'local-demo-key'}
    for name in ('fake.png', 'fake.wav', 'fake.mp3', 'fake.doc'):
        assert client.post('/process', data={'text':'read'}, files={'files':(name,b'bad')}, headers=headers).status_code == 400
    response = client.post('/process', data={'text':'genrate a digram','auto_correct':'false'}, files={'files':('data.json',b'{"a":1}')}, headers=headers)
    assert response.status_code == 200
    result = response.json()
    assert result['text'] == 'genrate a digram'
    assert result['attachments'][0]['modality'] == 'structured_data'


def test_short_conversational_typos(tmp_path):
    from business_layer.spell_corrector import SpellCorrector
    result = SpellCorrector().correct('heyy hwo are yu')
    assert result[0] == 'hey hwo are you'  # Ambiguous without a contextual model.
    assert len(result[1]) == 2


def test_contextual_candidate_selection():
    from business_layer.spell_corrector import SpellCorrector
    class FakeScorer:
        def score(self, left, right, candidates):
            # Test double only: verifies ranking and integration, not model accuracy.
            target = 'sock' if 'wearing' in left else 'socket' if 'client' in left else 'how' if 'are' in right else 'you'
            assert target in candidates
            return {w: -1.0 if w == target else -10.0 for w in candidates}
    corrector = SpellCorrector(FakeScorer())
    assert corrector.correct('I am wearing a soc')[0] == 'I am wearing a sock'
    assert corrector.correct('Connect the client using a soc')[0] == 'Connect the client using a socket'
    assert corrector.correct('heyy hwo are yu')[0] == 'hey how are you'
    assert corrector.correct('Explain SOC and Qwen')[0] == 'Explain SOC and Qwen'
    assert SpellCorrector().correct('I am wearing a soc')[0] == 'I am wearing a soc'


def test_short_word_context_overrides_frequency():
    from business_layer.spell_corrector import SpellCorrector
    class Scorer:
        def score(self, left, right, candidates):
            target = 'how' if 'are' in right else 'you'
            assert target in candidates
            return {w: -1 if w == target else -12 for w in candidates}
    assert SpellCorrector(Scorer()).correct('heyy hw are yo')[0] == 'hey how are you'


def test_text_encodings_and_jsonl(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'local-demo-key'}
    for name, raw in [('notes.txt', 'caf\u00e9'.encode('cp1252')), ('notes.txt', 'hello'.encode('utf-16')), ('data.jsonl', b'{"a":1}\n{"a":2}\n')]:
        response = client.post('/process', data={'text':'read'}, files={'files':(name,raw)}, headers=headers)
        assert response.status_code == 200, response.text
        attachment = response.json()['attachments'][0]
        assert client.get('/attachments/'+attachment['attachment_id'],headers=headers).content == raw


def test_professional_formats_and_rollback(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'local-demo-key'}
    for name in ('.env', 'messenger.sqlite3', 'video.mp4'):
        assert client.post('/process', data={'text':'read'}, files={'files':(name,b'abc')}, headers=headers).status_code == 400
    response = client.post('/process', data={'text':'read'}, files={'files':('.env.example',b'PORT=8000')}, headers=headers)
    assert response.status_code == 200
    assert response.json()['processing_ms'] >= 0
    before = set(tmp_path.iterdir())
    response = client.post('/process', data={'text':'read'}, files=[('files',('a.txt',b'abc')),('files',('bad.pdf',b'bad'))], headers=headers)
    assert response.status_code == 400
    assert set(tmp_path.iterdir()) == before


def test_hw_candidate():
    from business_layer.spell_corrector import SpellCorrector
    class Scorer:
        def score(self, left, right, candidates):
            assert 'how' in candidates
            return {w: -1 if w == 'how' else -12 for w in candidates}
    assert SpellCorrector(Scorer()).correct('hey hw are you')[0] == 'hey how are you'


def test_attachment_only_and_duplicate(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    h = {'X-Service-Key':'local-demo-key'}
    r = client.post('/process', files=[('files',('a.txt',b'hello')),('files',('b.txt',b'hello'))], headers=h)
    assert r.status_code == 200, r.text
    assert r.json()['clarification_required'] and len(r.json()['attachments']) == 2
    assert r.json()['warnings'][0]['code'] == 'duplicate_attachment'
    assert client.post('/process', data={'text':'hello','session_id':'../bad'},headers=h).status_code == 400


def test_degraded_model(monkeypatch):
    from business_layer.spell_corrector import SpellCorrector
    monkeypatch.setenv('ASKLY_SPELL_MODEL','nonexistent-model')
    assert SpellCorrector().scorer is None
    assert SpellCorrector().correct('hello دنیا')[0] == 'hello دنیا'


def test_early_request_guard(tmp_path):
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    assert client.post('/process',data={'text':'hello'}).status_code == 401
    assert client.post('/process',data={'text':'hello'},headers={'X-Service-Key':'local-demo-key','Content-Length':str(300*1024*1024)}).status_code == 413


def test_unrelated_short_candidates_rejected():
    from business_layer.spell_corrector import SpellCorrector
    class Scorer:
        def score(self, left, right, candidates):
            assert 'who' not in candidates
            assert 'you' in candidates
            return {w: -1 if w == 'you' else -10 for w in candidates}
    assert SpellCorrector(Scorer()).correct('hey how are yo')[0] == 'hey how are you'


def test_uncertain_context_preserved():
    from business_layer.spell_corrector import SpellCorrector
    class Scorer:
        def score(self, left, right, candidates):
            return {w: -2 for w in candidates}
    assert SpellCorrector(Scorer()).correct('hey how are yo')[0] == 'hey how are yo'
