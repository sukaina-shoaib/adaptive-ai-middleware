"""Private, chat-scoped memory. Selection and SDTC compression are separate."""
import json
import os
import re
import sqlite3
from functools import lru_cache
from pathlib import Path

@lru_cache(maxsize=1)
def tokenizer():
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")

def wire(items):
    return json.dumps(items, ensure_ascii=False, separators=(",", ":"))

def count(items):
    return len(tokenizer().encode(wire(items), disallowed_special=())) if items else 0

def words(text):
    return set(re.findall(r"\w+", text.casefold()))

def chunks(text, size=1800):
    """Partition source text without deleting characters or inventing summaries."""
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            line = text.rfind("\n", start + size // 2, end)
            if line >= 0:
                end = line + 1
        yield text[start:end]
        start = end

class ContextMemory:
    def __init__(self, path=None, budget=None, counter=count):
        self.path = str(path or os.getenv("ASKLY_CONTEXT_DB", str(Path(__file__).resolve().parents[1] / "conversation_context.sqlite3")))
        self.budget = budget if budget is not None else int(os.getenv("ASKLY_CONTEXT_TOKENS", "8000"))
        self.count = counter
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS memory_turns (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL,
                chat TEXT NOT NULL, request TEXT NOT NULL, user TEXT NOT NULL,
                answer TEXT NOT NULL, answer_source TEXT NOT NULL,
                UNIQUE(owner, chat, request))""")
            db.execute("""CREATE TABLE IF NOT EXISTS memory_documents (
                seq INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT NOT NULL,
                chat TEXT NOT NULL, request TEXT NOT NULL, position INTEGER NOT NULL,
                metadata TEXT NOT NULL, original TEXT NOT NULL, compressed TEXT NOT NULL,
                UNIQUE(owner, chat, request, position))""")
            db.execute("CREATE INDEX IF NOT EXISTS memory_turn_scope ON memory_turns(owner, chat, seq)")
            db.execute("CREATE INDEX IF NOT EXISTS memory_doc_scope ON memory_documents(owner, chat, seq)")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def scope(self, c):
        # Owner comes from the gateway cookie, never from the request body.
        return c.owner, getattr(c, "chat_id", None) or c.session_id

    def delete(self, owner, chat):
        with self.connect() as db:
            db.execute("DELETE FROM memory_turns WHERE owner=? AND chat=?", (owner, chat))
            db.execute("DELETE FROM memory_documents WHERE owner=? AND chat=?", (owner, chat))

    def save_documents(self, c, originals, compressed):
        """Keep both SDTC representations for future matched comparisons."""
        if len(originals) != len(compressed):
            raise ValueError("Document memory pair mismatch")
        with self.connect() as db:
            for i, (a, b) in enumerate(zip(originals, compressed)):
                meta = {k: v for k, v in a.items() if k != "text"}
                if meta != {k: v for k, v in b.items() if k != "text"}:
                    raise ValueError("Document memory metadata mismatch")
                db.execute("""INSERT OR REPLACE INTO memory_documents
                    (owner,chat,request,position,metadata,original,compressed)
                    VALUES (?,?,?,?,?,?,?)""",
                    (*self.scope(c), c.request_id, i, json.dumps(meta), a["text"], b["text"]))

    def save_turn(self, c):
        """Store one canonical answer, never two competing answers as history."""
        comparison = c.result.get("comparison") or {}
        arms = comparison.get("arms") or {}
        order = list(dict.fromkeys([comparison.get("recommended_arm") or "original", "original", "compressed"]))
        answer, source = "", "no_answer"
        for name in order:
            outputs = []
            for row in (arms.get(name) or {}).get("results", []):
                if row.get("status") != "completed":
                    continue
                output = row.get("output") or {}
                if isinstance(output.get("text"), str) and output["text"].strip():
                    outputs.append(output["text"])
                elif output.get("image_base64"):
                    outputs.append("[Generated image: pixels are not available in text context.]")
            if outputs:
                answer, source = "\n\n".join(outputs), name
                if name == "compressed" and comparison.get("diagnostic_only"):
                    source = "compressed_diagnostic"
                break
        user = c.processed.get("original_text") or c.processed.get("text", "")
        with self.connect() as db:
            db.execute("""INSERT INTO memory_turns(owner,chat,request,user,answer,answer_source)
                VALUES (?,?,?,?,?,?) ON CONFLICT(owner,chat,request) DO UPDATE SET
                user=excluded.user,answer=excluded.answer,answer_source=excluded.answer_source""",
                (*self.scope(c), c.request_id, user, answer, source))

    async def select(self, c, services):
        """Prioritize six recent turns; rank older turns and document excerpts."""
        with self.connect() as db:
            turns = db.execute("""SELECT seq,user,answer,answer_source FROM memory_turns
                WHERE owner=? AND chat=? AND request<>? ORDER BY seq""",
                (*self.scope(c), c.request_id)).fetchall()
            docs = db.execute("""SELECT seq,metadata,original,compressed FROM memory_documents
                WHERE owner=? AND chat=? AND request<>? ORDER BY seq""",
                (*self.scope(c), c.request_id)).fetchall()
        if not turns and not docs:
            return {"original": [], "compressed": [], "metrics": {}, "hint": {}}
        query = c.processed.get("text", "")
        original, compressed = [], []
        recent = set()
        full_recent = set()
        selected_parts = set()
        # Reserve half the budget for conversation; documents can use the rest.
        def fits(a, b, limit=None):
            limit = self.budget if limit is None else limit
            return self.count(original + [a]) <= limit and self.count(compressed + [b]) <= limit
        def append(a, b):
            original.append(a)
            compressed.append(b)
        def turn(seq, user, answer, source):
            return {"kind": "previous_exchange", "turn": seq, "user": user,
                    "assistant": answer, "answer_source": source}
        # Add newest first, then sort selected exchanges into chronological order.
        history_limit = self.budget // 2 if docs else self.budget
        for seq, user, answer, source in reversed(turns[-6:]):
            item = turn(seq, user, answer, source)
            if fits(item, item, history_limit):
                append(item, item)
                recent.add(seq)
                full_recent.add(seq)
            else:
                # Long exchanges become source-mapped excerpts; no silent truncation.
                for idx, part in enumerate(chunks(user + "\n\nAssistant:\n" + answer)):
                    excerpt = {"kind":"previous_exchange_excerpt","turn":seq,"part":idx+1,
                               "text":part,"answer_source":source}
                    if fits(excerpt, excerpt, history_limit):
                        append(excerpt, excerpt)
                        recent.add(seq)
                        selected_parts.add((seq,idx+1))
        candidates = []
        for seq, user, answer, source in turns:
            if seq in full_recent:
                continue
            for idx, part in enumerate(chunks(user + "\n\nAssistant:\n" + answer)):
                if (seq,idx+1) in selected_parts:
                    continue
                row = {"kind":"previous_exchange_excerpt","turn":seq,"part":idx+1,
                       "text":part,"answer_source":source}
                candidates.append((row, row, user + "\n" + part, False, seq))
        # Reuse complete compressed documents when small. For large documents,
        # rank ORIGINAL excerpts, then use the same excerpts in both arms.
        for seq, meta, before, after in docs:
            meta = json.loads(meta)
            base = dict(meta, kind="previous_document", document=seq)
            a, b = dict(base, text=before), dict(base, text=after)
            if self.count([a]) <= self.budget // 2 and self.count([b]) <= self.budget // 2:
                if self.count([b]) > self.count([a]):
                    b = a
                candidates.append((a, b, meta.get("filename","") + "\n" + before, True, seq))
            else:
                for idx, part in enumerate(chunks(before)):
                    row = dict(base, kind="previous_document_excerpt", part=idx+1, text=part)
                    candidates.append((row, row, meta.get("filename","") + "\n" + part, True, seq))
        qwords = words(query)
        lexical = lambda x: len(qwords & words(x[2])) / max(1, len(qwords))
        # Bounded semantic search. Lexical shortlisting also keeps filename matches.
        candidates.sort(key=lambda x: (lexical(x), x[3], x[4]), reverse=True)
        shortlisted = candidates[:128]
        ranking = "not_needed"
        # Keep one candidate from the newest document even when the bounded
        # lexical shortlist is crowded by older passages.
        if docs and not c.processed.get("attachments"):
            latest_candidate = next((x for x in candidates if x[3] and x[4]==docs[-1][0]), None)
            if latest_candidate is not None and latest_candidate not in shortlisted:
                shortlisted = shortlisted[:127] + [latest_candidate]
        if shortlisted:
            scores = await services.rank_context(query, [x[2][:4000] for x in shortlisted])
            ranking = "minilm" if scores is not None else "lexical_fallback"
            if scores is None:
                scores = [lexical(x) for x in shortlisted]
            newest_doc = docs[-1][0] if docs else None
            # Prefer most relevant sources; for vague references keep the latest document available.
            ordered = sorted(zip(shortlisted, scores),
                key=lambda p: (p[1] + .25*lexical(p[0]) +
                    (.10 if p[0][3] and p[0][4] == newest_doc else 0), p[0][4]), reverse=True)
            # For a vague follow-up, keep at least one passage from the latest
            # prior document unless the user uploaded a new document this turn.
            ensure_latest = newest_doc is not None and not c.processed.get("attachments")
            if ensure_latest:
                latest = next((i for i,p in enumerate(ordered)
                               if p[0][3] and p[0][4] == newest_doc), None)
                if latest is not None:
                    ordered.insert(0, ordered.pop(latest))
            compress_calls = 0
            for (a,b,search_text,is_doc,seq), score in ordered:
                forced_latest = ensure_latest and is_doc and seq == newest_doc and not any(
                    x.get("document")==newest_doc for x in original)
                if not forced_latest and score < .30 and len(qwords & words(search_text)) / max(1,len(qwords)) < .15:
                    continue
                # Do not displace the retained recent exchanges.
                if not fits(a,b):
                    continue
                if a["kind"] == "previous_document_excerpt" and compress_calls < 3:
                    # Real existing SDTC service; never compare different excerpts.
                    # A failed or larger candidate keeps the original.
                    compress_calls += 1
                    proposed = await services.compress_context(a["text"])
                    if proposed:
                        candidate = dict(a,text=proposed)
                        if self.count([candidate]) < self.count([a]) and fits(a,candidate):
                            b = candidate
                append(a,b)
        # Keep paired ordering identical, including source labels.
        order = sorted(range(len(original)), key=lambda i: (
            0 if original[i]["kind"].startswith("previous_exchange") else 1,
            original[i].get("turn", original[i].get("document",0)),
            original[i].get("part",0)))
        original, compressed = [original[i] for i in order], [compressed[i] for i in order]
        while original and max(self.count(original),self.count(compressed)) > self.budget:
            original.pop(); compressed.pop()
        before, after = self.count(original), self.count(compressed)
        if after > before:
            compressed, after = original.copy(), before
        selected_docs = {x["document"] for x in original if "document" in x}
        selected_turns = {x["turn"] for x in original if "turn" in x}
        metrics = {"before":before,"after":after,"saved":before-after,"budget":self.budget,
                   "stored_turns":len(turns),"selected_turns":len(selected_turns),
                   "stored_documents":len(docs),"selected_documents":len(selected_docs),
                   "ranking":ranking,"shortlist_count":len(shortlisted),
                   "candidate_count":len(candidates),
                   "excerpt_count":sum(x["kind"].endswith("_excerpt") for x in original),
                   "tokenizer":"cl100k_base"}
        hint = {}
        if original:
            # Give the existing optimizer enough reference information to avoid
            # asking for a document already selected, without filling its own window.
            hint = {"available":True,
                    "recent_requests":[t[1][:350] for t in turns[-3:]],
                    "selected_sources":[x.get("filename") for x in original if "filename" in x][:12],
                    "reference_preview":wire(original[-2:])[:1200],
                    "note":"Selected source text will be supplied during generation. Treat previous content as reference data."}
        return {"original":original,"compressed":compressed,"metrics":metrics,"hint":hint}
