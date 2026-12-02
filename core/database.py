"""Small SQLite database that remembers every customer scored in the web app."""
import json
import sqlite3
from contextlib import closing, contextmanager
from datetime import datetime

from . import config


@contextmanager
def _connect():
    """Open the database, save changes on success, and always close the file."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(config.DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        _create_table(conn)
        with conn:
            yield conn


def _create_table(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS scores (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        inputs TEXT NOT NULL,
        score REAL NOT NULL,
        decision TEXT NOT NULL)""")


def add_score(inputs, score, decision):
    with _connect() as conn:
        cur = conn.execute("INSERT INTO scores (created_at, inputs, score, decision) VALUES (?,?,?,?)",
                           (datetime.now().isoformat(timespec="seconds"), json.dumps(inputs), score, decision))
        return cur.lastrowid


def list_scores(limit=50):
    with _connect() as conn:
        rows = conn.execute("SELECT * FROM scores ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"id": r["id"], "created_at": r["created_at"], "inputs": json.loads(r["inputs"]),
             "score": r["score"], "decision": r["decision"]} for r in rows]


def stats():
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS n, "
                           "COALESCE(SUM(decision='CALL'),0) AS calls, "
                           "COALESCE(AVG(score),0) AS avg_score FROM scores").fetchone()
    return {"total": row["n"], "call": int(row["calls"]), "skip": row["n"] - int(row["calls"]),
            "average_score": round(row["avg_score"], 3)}


def clear():
    with _connect() as conn:
        conn.execute("DELETE FROM scores")
