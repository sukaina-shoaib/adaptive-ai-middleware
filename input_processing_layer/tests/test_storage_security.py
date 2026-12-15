from concurrent.futures import ThreadPoolExecutor
import os
import time
import pytest
from fastapi.testclient import TestClient
from main import create_app
from persistence_layer.temporary_file_store import TemporaryFileStore, StorageLimitError


def test_owner_and_session(tmp_path, monkeypatch):
    monkeypatch.setenv('ASKLY_SERVICE_KEY', 'test-private-key')
    client = TestClient(create_app(TemporaryFileStore(tmp_path)))
    headers = {'X-Service-Key': 'test-private-key', 'X-User-ID': 'alice'}
    response = client.post('/process', headers=headers, data={'text':'read'}, files={'files':('a.txt',b'hello')})
    assert response.status_code == 200
    result = response.json()
    url = '/attachments/' + result['attachments'][0]['attachment_id']
    headers['X-Session-ID'] = result['session_id']
    assert client.get(url, headers=headers).content == b'hello'
    assert client.get(url, headers=dict(headers, **{'X-User-ID':'bob'})).status_code == 404
    assert client.get(url, headers=dict(headers, **{'X-Session-ID':'wrong'})).status_code == 404
    assert client.get(url, headers={'X-Service-Key':'test-private-key'}).status_code == 400


def test_concurrent_quota(tmp_path):
    store = TemporaryFileStore(tmp_path, user_limit=20, total_limit=100, reserve=0)
    def save(i):
        try:
            return store.save(b'12345', {'user_id':'alice'})
        except StorageLimitError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(filter(None, pool.map(save, range(20))))
    assert len(ids) == len(set(ids)) == 4
    assert store.save(b'12345', {'user_id':'bob'})


def test_total_quota(tmp_path):
    store = TemporaryFileStore(tmp_path, total_limit=5, reserve=0)
    store.save(b'12345', {'user_id':'alice'})
    with pytest.raises(StorageLimitError):
        store.save(b'1', {'user_id':'bob'})


def test_lease_cleanup(tmp_path):
    store = TemporaryFileStore(tmp_path, ttl=10)
    fid = store.save(b'hello', {'user_id':'alice','session_id':'s'})
    with store.lease(fid,'alice','s') as (path, _):
        old = time.time()-20
        os.utime(path.parent,(old,old))
        store.cleanup()
        assert path.read_bytes() == b'hello'
    store.cleanup()
    assert not path.exists()


def test_disk_reserve(tmp_path):
    store = TemporaryFileStore(tmp_path, reserve=10**20)
    with pytest.raises(StorageLimitError):
        store.save(b'a', {'user_id':'alice'})
    assert not list(tmp_path.iterdir())
