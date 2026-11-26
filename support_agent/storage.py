"""SQLite persistence for local support conversations."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class ConversationChanged(Exception):
    pass


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, variant TEXT NOT NULL,
                    updated_at TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS turns (
                    session_id TEXT NOT NULL REFERENCES sessions(id),
                    number INTEGER NOT NULL, message TEXT NOT NULL, answer TEXT NOT NULL,
                    state TEXT NOT NULL, classified INTEGER NOT NULL,
                    PRIMARY KEY (session_id, number)
                );
            """)

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def create(self, variant):
        session_id = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO sessions (id,title,variant,updated_at) VALUES (?,?,?,?)",
                       (session_id, "新会话", variant, timestamp()))
        return self.get(session_id)

    def list(self):
        with self.connect() as db:
            return [dict(row) for row in db.execute("SELECT * FROM sessions ORDER BY updated_at DESC")]

    def get(self, session_id):
        with self.connect() as db:
            db.execute("BEGIN")
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                return None
            turns = []
            for turn in db.execute("SELECT * FROM turns WHERE session_id=? ORDER BY number", (session_id,)):
                turns.append({"message": turn["message"], "answer": turn["answer"],
                              "state": json.loads(turn["state"]), "classified": bool(turn["classified"])})
            return dict(row) | {"turns": turns}

    def append(self, session, message, result):
        session_id, revision = session["id"], session["revision"]
        title = session["title"] if revision else " ".join(message.split())[:36]
        with self.connect() as db:
            updated = db.execute("""
                UPDATE sessions SET revision=revision+1,title=?,updated_at=? WHERE id=? AND revision=?
            """, (title, timestamp(), session_id, revision))
            if updated.rowcount != 1:
                raise ConversationChanged
            db.execute("INSERT INTO turns VALUES (?,?,?,?,?,?)",
                       (session_id, revision + 1, message, result["answer"],
                        json.dumps(result["state"], ensure_ascii=False), result["classified"]))


def context(turns):
    history = []
    for turn in turns[-12:]:
        history.extend(({"role": "user", "content": turn["message"]},
                        {"role": "assistant", "content": turn["answer"]}))
    return history
