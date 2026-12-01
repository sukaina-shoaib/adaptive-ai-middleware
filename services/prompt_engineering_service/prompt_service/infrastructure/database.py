"""Service-owned SQLite storage from the memory notebook."""
# SQLite: complete conversations, separate from the Qwen context window.
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone, timedelta
import json
import os
from time import time

RECEIPT_TTL_SECONDS = 24 * 60 * 60
RECEIPT_LIMIT = 64  # Keep recent retry results per conversation, not forever.


class StorageQuotaError(Exception):
    """The user must remove data or use a different session."""


def now():
    return datetime.now(timezone.utc).isoformat()


class ConversationStore:
    def __init__(self, path, retention_days=30, sessions_per_user=100, exchanges_per_session=1000):
        self.retention_days = retention_days
        self.sessions_per_user = sessions_per_user
        self.exchanges_per_session = exchanges_per_session
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Restrict new database files on POSIX; Windows uses filesystem ACLs.
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        with self.connect() as db:
            db.execute('PRAGMA journal_mode=WAL')
            self.migrate_database_names(db)
            db.executescript('''
                CREATE TABLE IF NOT EXISTS conversations (
                    session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL,
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                    deleted_at TEXT, purge_after TEXT);
                CREATE TABLE IF NOT EXISTS conversation_exchanges (
                    exchange_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES conversations(session_id),
                    conversation_messages TEXT NOT NULL, original_request TEXT NOT NULL,
                    optimized_prompt_data TEXT,
                    exchange_status TEXT NOT NULL CHECK(exchange_status IN
                        ('clarification','awaiting_answer','complete','failed','cancelled')),
                    created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS session_history
                    ON conversation_exchanges(session_id, exchange_status, exchange_id);
                CREATE UNIQUE INDEX IF NOT EXISTS one_active_exchange
                    ON conversation_exchanges(session_id) WHERE exchange_status IN ('clarification','awaiting_answer');
                CREATE TABLE IF NOT EXISTS request_replay_cache (
                    session_id TEXT NOT NULL REFERENCES conversations(session_id),
                    request_id TEXT NOT NULL,
                    request_hash TEXT NOT NULL,
                    saved_response TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY(session_id, request_id));
                CREATE INDEX IF NOT EXISTS receipt_expiry ON request_replay_cache(created_at);
            ''')
            # Upgrade existing databases without deleting or rewriting old conversations.
            columns = {row["name"] for row in db.execute("PRAGMA table_info(conversation_exchanges)")}
            if "optimized_prompt_data" not in columns:
                db.execute("ALTER TABLE conversation_exchanges ADD COLUMN optimized_prompt_data TEXT")
            session_columns = {row["name"] for row in db.execute("PRAGMA table_info(conversations)")}
            for column in ("deleted_at", "purge_after"):
                if column not in session_columns:
                    db.execute(f"ALTER TABLE conversations ADD COLUMN {column} TEXT")
            db.execute("CREATE INDEX IF NOT EXISTS deleted_conversations_by_expiry ON conversations(purge_after)")
            db.execute("CREATE INDEX IF NOT EXISTS conversations_by_owner ON conversations(user_id, deleted_at)")
            db.execute("DELETE FROM request_replay_cache WHERE created_at < ?",
                       (time() - RECEIPT_TTL_SECONDS,))
            # FTS5 is built into most Python SQLite distributions. No vector model.
            try:
                db.execute('CREATE VIRTUAL TABLE IF NOT EXISTS conversation_search USING fts5(searchable_text)')
                db.execute("INSERT INTO conversation_search(rowid, searchable_text) SELECT e.exchange_id, e.conversation_messages FROM conversation_exchanges e JOIN conversations c ON c.session_id=e.session_id WHERE e.exchange_status='complete' AND c.deleted_at IS NULL AND e.exchange_id NOT IN (SELECT rowid FROM conversation_search)")
                self.fts = True
            except sqlite3.OperationalError as exc:
                if 'no such module' not in str(exc).lower():
                    raise
                self.fts = False

        self.purge_expired_conversations()

    @staticmethod
    def migrate_database_names(db):
        """Rename legacy tables/columns atomically; preserve IDs and JSON values."""
        db.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for old, new in (("sessions", "conversations"),
                         ("exchanges", "conversation_exchanges"),
                         ("request_receipts", "request_replay_cache")):
            if old in tables:
                if new in tables:
                    raise RuntimeError("Conflicting database schemas; restore backup before migrating")
                db.execute(f"ALTER TABLE {old} RENAME TO {new}")
        for table, columns in {
            "conversation_exchanges": {"id": "exchange_id", "transcript": "conversation_messages",
                "original": "original_request", "optimized_payload": "optimized_prompt_data",
                "state": "exchange_status"},
            "request_replay_cache": {"fingerprint": "request_hash", "response": "saved_response"},
        }.items():
            existing = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
            for old, new in columns.items():
                if old in existing:
                    db.execute(f"ALTER TABLE {table} RENAME COLUMN {old} TO {new}")
        # FTS is a derived index; rebuild from completed messages on startup.
        if "history_search" in tables:
            db.execute("DROP TABLE history_search")
        db.commit()

    @contextmanager
    def connect(self):
        # Each call owns its connection; never share a SQLite connection between threads.
        with closing(sqlite3.connect(self.path, timeout=5)) as db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            db.execute('PRAGMA secure_delete=ON')
            with db:
                yield db

    def check_owner(self, db, user_id, session_id, include_deleted=False):
        row = db.execute('SELECT deleted_at, purge_after FROM conversations WHERE session_id=? AND user_id=?',
                         (session_id, user_id)).fetchone()
        if (row is None or (row['deleted_at'] is not None and
                (not include_deleted or row['purge_after'] <= now()))):
            raise PermissionError('Session not found or not owned by this user')

    def verify_session(self, user_id, session_id, include_deleted=False):
        # A read-only ownership check before spending an AI queue slot.
        with self.connect() as db:
            self.check_owner(db, user_id, session_id, include_deleted)

    def receipt(self, user_id, session_id, request_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            row = db.execute(
                "SELECT request_hash, saved_response FROM request_replay_cache "
                "WHERE session_id=? AND request_id=? AND created_at>=?",
                (session_id, request_id, time() - RECEIPT_TTL_SECONDS)
            ).fetchone()
            if row is None:
                return None
            return {"fingerprint": row["request_hash"],
                    "response": json.loads(row["saved_response"])}

    def check_exchange_quota(self, db, session_id):
        count = db.execute('SELECT COUNT(*) FROM conversation_exchanges WHERE session_id=?',
                           (session_id,)).fetchone()[0]
        if count >= self.exchanges_per_session:
            raise StorageQuotaError('Conversation exchange limit reached. Start a new session.')

    def verify_exchange_capacity(self, user_id, session_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            self.check_exchange_quota(db, session_id)

    def create_session(self, user_id):
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError('User ID required')
        session_id = str(uuid4())
        with self.connect() as db:
            # Serialize quota check and insertion, including concurrent requests.
            db.execute('BEGIN IMMEDIATE')
            count = db.execute('SELECT COUNT(*) FROM conversations WHERE user_id=?', (user_id,)).fetchone()[0]
            if count >= self.sessions_per_user:
                raise StorageQuotaError('Session limit reached. Permanently delete an unused conversation.')
            db.execute('INSERT INTO conversations(session_id,user_id,created_at,updated_at) VALUES (?,?,?,?)',
                       (session_id, user_id, now(), now()))
        return session_id

    @staticmethod
    def decode(row):
        if row is None:
            return None
        row = dict(row)
        # Keep the existing Python and HTTP contract stable after SQL renaming.
        for stored_name, api_name in (("exchange_id", "id"),
                                      ("conversation_messages", "transcript"),
                                      ("original_request", "original"),
                                      ("optimized_prompt_data", "optimized_payload"),
                                      ("exchange_status", "state")):
            if stored_name in row:
                row[api_name] = row.pop(stored_name)
        row['transcript'] = json.loads(row['transcript'])
        row['original'] = json.loads(row['original'])
        if row.get('optimized_payload') is not None:
            row['optimized_payload'] = json.loads(row['optimized_payload'])
        return row

    def active(self, user_id, session_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            row = db.execute("SELECT * FROM conversation_exchanges WHERE session_id=? AND exchange_status IN ('clarification','awaiting_answer')", (session_id,)).fetchone()
            return self.decode(row)

    def get(self, user_id, session_id, exchange_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            row = db.execute('SELECT * FROM conversation_exchanges WHERE session_id=? AND exchange_id=?',
                             (session_id, exchange_id)).fetchone()
            if row is None:
                raise ValueError('Exchange not found in this session')
            return self.decode(row)

    def recent(self, user_id, session_id, limit=4):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            rows = db.execute("SELECT exchange_id, session_id, conversation_messages, original_request, exchange_status, created_at, updated_at FROM conversation_exchanges WHERE session_id=? AND exchange_status='complete' ORDER BY exchange_id DESC LIMIT ?", (session_id, limit)).fetchall()
            return [self.decode(row) for row in rows]

    def count(self, user_id, session_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            return db.execute("SELECT COUNT(*) FROM conversation_exchanges WHERE session_id=? AND exchange_status='complete'", (session_id,)).fetchone()[0]

    def first(self, user_id, session_id):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            return self.decode(db.execute("SELECT exchange_id, session_id, conversation_messages, original_request, exchange_status, created_at, updated_at FROM conversation_exchanges WHERE session_id=? AND exchange_status='complete' ORDER BY exchange_id LIMIT 1", (session_id,)).fetchone())

    def search(self, user_id, session_id, words, limit=6):
        if not words:
            return []
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            if self.fts:
                # Words are alphanumeric; quote each term and bind parameters.
                query = ' OR '.join('"' + w + '"' for w in words)
                rows = db.execute('''SELECT e.exchange_id, e.session_id, e.conversation_messages, e.original_request, e.exchange_status, e.created_at, e.updated_at FROM conversation_search
                    JOIN conversation_exchanges e ON e.exchange_id=conversation_search.rowid
                    WHERE conversation_search MATCH ? AND e.session_id=? AND e.exchange_status='complete'
                    ORDER BY bm25(conversation_search), e.exchange_id DESC LIMIT ?''',
                    (query, session_id, limit)).fetchall()
            else:
                # Portable fallback; slower, but still session-scoped.
                clauses = ' OR '.join('lower(conversation_messages) LIKE ?' for _ in words)
                rows = db.execute("SELECT exchange_id, session_id, conversation_messages, original_request, exchange_status, created_at, updated_at FROM conversation_exchanges WHERE session_id=? AND exchange_status='complete' AND (" + clauses + ') ORDER BY exchange_id DESC LIMIT ?',
                                  (session_id, *['%' + w + '%' for w in words], limit)).fetchall()
            return [self.decode(row) for row in rows]

    def save(self, user_id, session_id, transcript, original, state, exchange_id=None,
             receipt=None, optimized_payload=None):
        # Internal trusted method, not a public endpoint.
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            self.check_owner(db, user_id, session_id)
            text = json.dumps(transcript, ensure_ascii=False)
            data = json.dumps(original, ensure_ascii=False)
            # Store the accepted handoff even when no retry request ID was supplied.
            payload_json = (json.dumps(optimized_payload, ensure_ascii=False)
                            if optimized_payload is not None else None)
            if exchange_id is None:
                self.check_exchange_quota(db, session_id)
                cursor = db.execute('INSERT INTO conversation_exchanges(session_id,conversation_messages,original_request,exchange_status,created_at,updated_at,optimized_prompt_data) VALUES (?,?,?,?,?,?,?)',
                                    (session_id, text, data, state, now(), now(), payload_json))
                exchange_id = cursor.lastrowid
            else:
                cursor = db.execute("UPDATE conversation_exchanges SET conversation_messages=?, original_request=?, exchange_status=?, updated_at=?, optimized_prompt_data=COALESCE(?, optimized_prompt_data) WHERE exchange_id=? AND session_id=? AND exchange_status IN ('clarification','awaiting_answer')",
                                    (text, data, state, now(), payload_json, exchange_id, session_id))
                if cursor.rowcount != 1:
                    raise ValueError('Exchange is not active')
            if state == 'complete' and self.fts:
                db.execute('INSERT INTO conversation_search(rowid,searchable_text) VALUES (?,?)', (exchange_id, text))
            db.execute('UPDATE conversations SET updated_at=? WHERE session_id=?', (now(), session_id))
            if receipt is not None:
                # Save the response and exchange in ONE transaction.
                # A lost HTTP response can then be retrieved without another Qwen call.
                response = dict(receipt['response'], exchange_id=exchange_id)
                timestamp = time()
                db.execute("DELETE FROM request_replay_cache WHERE created_at < ?",
                           (timestamp - RECEIPT_TTL_SECONDS,))
                db.execute("INSERT INTO request_replay_cache VALUES (?,?,?,?,?)",
                           (session_id, receipt['request_id'], receipt['fingerprint'],
                            json.dumps(response, ensure_ascii=False), timestamp))
                db.execute("""DELETE FROM request_replay_cache WHERE session_id=?
                    AND request_id NOT IN (
                        SELECT request_id FROM request_replay_cache WHERE session_id=?
                        ORDER BY created_at DESC, request_id DESC LIMIT ?)""",
                           (session_id, session_id, RECEIPT_LIMIT))
            return exchange_id

    def delete_session(self, user_id, session_id):
        """Move to recycle bin; keep original prompts, optimized plans and answers."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.check_owner(db, user_id, session_id, include_deleted=True)
            row = db.execute("SELECT deleted_at, purge_after FROM conversations WHERE session_id=?",
                             (session_id,)).fetchone()
            if row['deleted_at'] is not None:
                return dict(row)  # Repeated deletion does not extend retention.
            deletion_time = datetime.now(timezone.utc)
            deleted_at = deletion_time.isoformat()
            purge_after = (deletion_time + timedelta(days=self.retention_days)).isoformat()
            db.execute("UPDATE conversations SET deleted_at=?, purge_after=?, updated_at=? WHERE session_id=?",
                       (deleted_at, purge_after, deleted_at, session_id))
            # Do not revive an unfinished downstream request on restoration.
            db.execute("UPDATE conversation_exchanges SET exchange_status='cancelled', updated_at=? "
                       "WHERE session_id=? AND exchange_status IN ('clarification','awaiting_answer')",
                       (deleted_at, session_id))
            self.remove_search_entries(db, session_id)
            return {"deleted_at": deleted_at, "purge_after": purge_after}

    def list_deleted_conversations(self, user_id, limit=20, offset=0):
        with self.connect() as db:
            rows = db.execute("SELECT session_id, created_at, updated_at, deleted_at, purge_after "
                              "FROM conversations WHERE user_id=? AND deleted_at IS NOT NULL "
                              "AND purge_after>? ORDER BY deleted_at DESC, session_id LIMIT ? OFFSET ?",
                              (user_id, now(), limit, offset)).fetchall()
            return [dict(row) for row in rows]

    def restore_session(self, user_id, session_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            self.check_owner(db, user_id, session_id, include_deleted=True)
            changed = db.execute("UPDATE conversations SET deleted_at=NULL, purge_after=NULL, updated_at=? "
                                 "WHERE session_id=? AND deleted_at IS NOT NULL", (now(), session_id))
            if changed.rowcount and self.fts:
                db.execute("INSERT INTO conversation_search(rowid, searchable_text) "
                           "SELECT exchange_id, conversation_messages FROM conversation_exchanges "
                           "WHERE session_id=? AND exchange_status='complete'", (session_id,))

    def remove_search_entries(self, db, session_id):
        if self.fts:
            db.execute("DELETE FROM conversation_search WHERE rowid IN "
                       "(SELECT exchange_id FROM conversation_exchanges WHERE session_id=?)", (session_id,))

    def remove_conversation_records(self, db, session_id):
        self.remove_search_entries(db, session_id)
        db.execute("DELETE FROM request_replay_cache WHERE session_id=?", (session_id,))
        db.execute("DELETE FROM conversation_exchanges WHERE session_id=?", (session_id,))
        db.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))

    def permanently_delete_session(self, user_id, session_id):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # Allow immediate permanent deletion even for an active conversation.
            self.check_owner(db, user_id, session_id, include_deleted=True)
            self.remove_conversation_records(db, session_id)

    def purge_expired_conversations(self):
        """Called at startup and periodically while the service is running."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT session_id FROM conversations WHERE deleted_at IS NOT NULL AND purge_after<=?",
                              (now(),)).fetchall()
            for row in rows:
                self.remove_conversation_records(db, row['session_id'])
            return len(rows)

    def history(self, user_id, session_id, limit=20, before=None):
        with self.connect() as db:
            self.check_owner(db, user_id, session_id)
            rows = db.execute("SELECT exchange_id, conversation_messages, original_request, optimized_prompt_data, exchange_status, created_at, updated_at FROM conversation_exchanges WHERE session_id=? AND (? IS NULL OR exchange_id < ?) ORDER BY exchange_id DESC LIMIT ?", (session_id, before, before, limit)).fetchall()
            return [self.decode(row) for row in rows]
