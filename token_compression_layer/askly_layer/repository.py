"""Persistence layer: SQLite records, original bytes and compressed output."""
import sqlite3
import json
from pathlib import Path
from contextlib import closing

class CompressionRepository:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute('CREATE TABLE IF NOT EXISTS records (id TEXT PRIMARY KEY, kind TEXT NOT NULL, filename TEXT NOT NULL, original BLOB NOT NULL, compressed BLOB NOT NULL, metrics TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)')
    def save(self, identifier, kind, filename, original, compressed, metrics):
        with closing(sqlite3.connect(self.path, timeout=30)) as db, db:
            db.execute('INSERT INTO records(id,kind,filename,original,compressed,metrics) VALUES (?,?,?,?,?,?)', (identifier,kind,filename,original,compressed,json.dumps(metrics,ensure_ascii=False)))
    def get(self, identifier):
        with closing(sqlite3.connect(self.path)) as db:
            row=db.execute('SELECT kind,filename,original,compressed,metrics FROM records WHERE id=?',(identifier,)).fetchone()
        if row is None: raise KeyError(identifier)
        return dict(zip(('kind','filename','original','compressed','metrics'),(*row[:4],json.loads(row[4]))))
