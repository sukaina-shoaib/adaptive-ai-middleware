from pathlib import Path
from uuid import uuid4
from threading import RLock
from contextlib import contextmanager
from io import BytesIO
import json
import time
import shutil


class StorageLimitError(OSError):
    pass


class TemporaryFileStore:
    """Single-process filesystem store with owner checks and bounded capacity."""
    def __init__(self, root, ttl=86400, user_limit=500*1024**2,
                 total_limit=2*1024**3, reserve=256*1024**2):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ttl = ttl
        self.user_limit = user_limit
        self.total_limit = total_limit
        self.reserve = reserve
        self.lock = RLock()
        self.active = {}

    def save(self, data, metadata):
        return self.save_stream(BytesIO(data), dict(metadata, size_bytes=len(data)))

    def save_stream(self, stream, metadata):
        owner = metadata.get('user_id', 'local-demo')
        metadata = dict(metadata, user_id=owner)
        size = metadata['size_bytes']
        with self.lock:
            self.cleanup()
            total = user_total = 0
            for folder in self.root.iterdir():
                if not folder.is_dir():
                    continue
                content = folder / 'content'
                if content.exists():
                    used = content.stat().st_size
                    total += used
                    try:
                        saved = json.loads((folder / 'metadata.json').read_text())
                        if saved.get('user_id') == owner:
                            user_total += used
                    except (OSError, ValueError):
                        pass
            if total + size > self.total_limit or user_total + size > self.user_limit:
                raise StorageLimitError('Attachment storage quota exceeded')
            if shutil.disk_usage(self.root).free < size + self.reserve:
                raise StorageLimitError('Insufficient free disk space')
            file_id = uuid4().hex
            staging = self.root / ('.pending-' + file_id)
            staging.mkdir()
            try:
                with (staging / 'content').open('wb') as target:
                    remaining = size
                    while remaining:
                        chunk = stream.read(min(1024**2, remaining))
                        if not chunk:
                            raise ValueError('Attachment size changed')
                        target.write(chunk)
                        remaining -= len(chunk)
                    if stream.read(1):
                        raise ValueError('Attachment size changed')
                (staging / 'metadata.json').write_text(json.dumps(metadata), encoding='utf-8')
                staging.rename(self.root / file_id)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise
            return file_id

    def get(self, file_id, user_id='local-demo', session_id=None):
        with self.lock:
            if len(file_id) != 32 or any(c not in '0123456789abcdef' for c in file_id):
                raise FileNotFoundError()
            folder = self.root / file_id
            if not folder.is_dir() or time.time() - folder.stat().st_mtime > self.ttl:
                raise FileNotFoundError()
            metadata = json.loads((folder / 'metadata.json').read_text())
            if metadata.get('user_id') != user_id or (session_id is not None and metadata.get('session_id') != session_id):
                raise FileNotFoundError()
            return folder / 'content', metadata

    @contextmanager
    def lease(self, file_id, user_id, session_id):
        with self.lock:
            path, metadata = self.get(file_id, user_id, session_id)
            self.active[file_id] = self.active.get(file_id, 0) + 1
        try:
            yield path, metadata
        finally:
            with self.lock:
                self.active[file_id] -= 1
                if not self.active[file_id]:
                    del self.active[file_id]

    def delete(self, file_id, user_id='local-demo'):
        with self.lock:
            self.get(file_id, user_id)
            if file_id not in self.active:
                shutil.rmtree(self.root / file_id)

    def cleanup(self):
        with self.lock:
            for folder in self.root.iterdir():
                if folder.is_dir() and folder.name not in self.active and time.time() - folder.stat().st_mtime > self.ttl:
                    shutil.rmtree(folder, ignore_errors=True)
