from uuid import uuid4
from pathlib import Path
from hashlib import sha256
import mimetypes
from .spell_corrector import SpellCorrector
from .speech_processor import SpeechProcessor


class InputProcessor:
    """Business component; independent of HTTP and concrete storage."""
    def __init__(self, validator, store, base_url, corrector=None, speech=None):
        self.validator = validator
        self.corrector = corrector or SpellCorrector()
        self.speech = speech or SpeechProcessor()
        self.store = store
        self.base_url = base_url.rstrip('/')

    def process(self, text, files, session_id=None, input_type='text', auto_correct=True, user_id="local-demo"):
        self.validator.prompt(text, allow_empty=bool(files) and input_type == "text")
        if input_type not in ('text', 'voice'):
            raise ValueError('Invalid input type.')
        if len(files) > self.validator.config.MAX_ATTACHMENTS:
            raise ValueError('Too many attachments.')
        if sum(size for _, _, size in files) > self.validator.config.MAX_TOTAL_SIZE_MB * self.validator.config.MB:
            raise ValueError("Combined attachment size exceeds limit.")
        original_text = self.speech.prepare(text) if input_type == 'voice' else text
        text, corrections = self.corrector.correct(original_text) if auto_correct else (original_text, [])
        self.validator.prompt(text, allow_empty=bool(files) and input_type == "text")
        if session_id and (len(session_id) > 128 or not all(c.isascii() and (c.isalnum() or c in '-_') for c in session_id)):
            raise ValueError('Invalid session ID.')
        session_id = session_id or uuid4().hex
        request_id = uuid4().hex
        prepared = []
        seen = set()
        warnings = []
        for name, stream, size in files:
            stream.seek(0)
            data = stream.read(size + 1)
            if len(data) != size:
                raise ValueError("Attachment size changed.")
            name = Path(name.replace('\\', '/')).name
            modality, extension = self.validator.attachment(name, data)
            digest = sha256(data).hexdigest()
            if digest in seen:
                warnings.append({'code': 'duplicate_attachment', 'filename': name})
            seen.add(digest)
            prepared.append((stream, dict(filename=name, modality=modality, format=extension,
                size_bytes=len(data), sha256=digest,
                content_type=('text/csv' if extension == 'csv' else mimetypes.guess_type(name)[0] or 'application/octet-stream'),
                session_id=session_id, request_id=request_id, user_id=user_id)))
        attachments = []
        try:
            for stream, metadata in prepared:
                stream.seek(0)
                file_id = self.store.save_stream(stream, metadata)
                attachments.append(dict(metadata, attachment_id=file_id,
                    file_reference=f'{self.base_url}/attachments/{file_id}'))
        except Exception:
            for item in attachments:
                self.store.delete(item['attachment_id'], user_id)
            raise
        return dict(schema_version='1.0', session_id=session_id, request_id=request_id,
                    text=text, original_text=original_text, input_type=input_type,
                    spelling_corrected=bool(corrections), corrections=corrections,
                    attachments=attachments, accepted=True, warnings=warnings, clarification_required=not bool(text.strip()))
