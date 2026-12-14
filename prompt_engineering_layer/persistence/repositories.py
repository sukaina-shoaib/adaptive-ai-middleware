import json


class SessionRepository:
    def __init__(self, storage):
        self.storage = storage
    def create_session(self):
        import uuid
        sid = str(uuid.uuid4())
        with self.storage.connection() as db:
            db.execute('INSERT INTO sessions VALUES (?)',(sid,))
        return sid
    def add_record(self, sid, record):
        with self.storage.connection() as db:
            db.execute('INSERT INTO records(session_id,text) VALUES (?,?)',(sid,json.dumps(record)))
    def get_records(self, sid):
        with self.storage.connection() as db:
            if not db.execute('SELECT id FROM sessions WHERE id=?',(sid,)).fetchone():
                raise KeyError(sid)
            return [json.loads(r[0]) for r in db.execute('SELECT text FROM records WHERE session_id=? ORDER BY id',(sid,))]
    def delete_session(self, sid):
        with self.storage.connection() as db:
            db.execute('DELETE FROM sessions WHERE id=?',(sid,))


class ExactResultRepository:
    def __init__(self, storage):
        self.storage = storage
    def get_exact(self, key):
        with self.storage.connection() as db:
            row = db.execute('SELECT result_json FROM exact_results WHERE cache_key=?',(key,)).fetchone()
            return json.loads(row[0]) if row else None
    def store_exact(self, key, value):
        with self.storage.connection() as db:
            db.execute('INSERT OR REPLACE INTO exact_results VALUES (?,?)',(key,json.dumps(value)))


