"""Transactional storage of joint steps, episode summaries and restart state."""

import json
import platform
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .seeds import fingerprint


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


@contextmanager
def open_journal(path, *, source, resume=False, every=1, stop_after=None):
    """Require an explicit restart. Never replace an existing run on a fresh start."""
    if type(every) is not int or every < 1 or not source:
        raise ValueError("Expected a positive checkpoint interval and source version")
    if stop_after is not None and (type(stop_after) is not int or stop_after < 1):
        raise ValueError("Expected a positive stop position")
    path = Path(path)
    if not resume:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=False)
    elif not path.is_file():
        raise FileNotFoundError(path)
    try:
        with closing(
            sqlite3.connect(path.resolve().as_uri() + "?mode=rw", uri=True)
        ) as db:
            if not resume:
                db.executescript("""
                    CREATE TABLE history (seq INTEGER PRIMARY KEY, raw TEXT NOT NULL, summary TEXT);
                    CREATE TABLE restart (id INTEGER PRIMARY KEY CHECK(id=1), body TEXT, checksum TEXT);
                """)
            yield Journal(db, source, resume, every, stop_after)
            # close() rolls back any steps since the last committed checkpoint.
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Cannot read or write checkpoint {path}: {exc}") from exc


class Journal:
    def __init__(self, db, source, resume, every, stop_after):
        self.db, self.resume, self.every, self.stop_after = (
            db,
            resume,
            every,
            stop_after,
        )
        self.identity = dict(format=1, source=source, python=platform.python_version())
        self.count = 0
        self.chain = ""

    def load(self, **settings):
        self.identity["settings"] = settings
        if not self.resume:
            return None
        row = self.db.execute("SELECT body,checksum FROM restart WHERE id=1").fetchone()
        if row is None or fingerprint(row[0]) != row[1]:
            raise ValueError("Missing or corrupt checkpoint")
        saved = json.loads(row[0])
        if saved["identity"] != self.identity:
            raise ValueError("Incompatible code, config, policies, seed or run")
        for seq, raw, summary in self.db.execute(
            "SELECT seq,raw,summary FROM history ORDER BY seq"
        ):
            self.count += 1
            if self.count != seq:
                raise ValueError("Noncontiguous log")
            self.chain = fingerprint([self.chain, raw, summary])
        if (self.count, self.chain) != (saved["completed"], saved["chain"]):
            raise ValueError("Log does not match checkpoint")
        if self.stop_after is not None and self.stop_after <= self.count:
            raise ValueError("Stop position already reached")
        return saved["state"]

    def history(self, start=0):
        for raw, summary in self.db.execute(
            "SELECT raw,summary FROM history WHERE seq>? ORDER BY seq", (start,)
        ):
            yield json.loads(raw), json.loads(summary) if summary else None

    def append(self, row, summary, snapshot):
        raw, total = _encode(row), _encode(summary) if summary is not None else None
        self.count += 1
        self.chain = fingerprint([self.chain, raw, total])
        self.db.execute("INSERT INTO history VALUES (?,?,?)", (self.count, raw, total))
        stopping = self.count == self.stop_after
        if stopping or summary is not None or self.count % self.every == 0:
            body = _encode(
                dict(
                    identity=self.identity,
                    completed=self.count,
                    chain=self.chain,
                    state=snapshot(),
                )
            )
            self.db.execute(
                "INSERT OR REPLACE INTO restart VALUES (1,?,?)",
                (body, fingerprint(body)),
            )
            self.db.commit()
        return stopping
