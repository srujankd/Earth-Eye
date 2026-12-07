"""SQLite persistence: saved profiles, sessions and every turn of a session.

Profiles survive app restarts (spec 4.1), and each session keeps the full
history of versions so follow-ups have context (spec 4.4).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime

from backend import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    name        TEXT PRIMARY KEY,
    data_json   TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_name TEXT,
    profile_json TEXT NOT NULL,
    title        TEXT,
    created_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  INTEGER NOT NULL REFERENCES sessions(id),
    version     INTEGER NOT NULL,
    request     TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def connect(db_path=None):
    con = sqlite3.connect(db_path or config.DB_PATH)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


# --- profiles ---------------------------------------------------------------
def save_profile(name: str, profile: dict, db_path=None) -> None:
    with connect(db_path) as con:
        con.execute("INSERT INTO profiles(name, data_json, updated_at) VALUES (?,?,?) "
                    "ON CONFLICT(name) DO UPDATE SET data_json=excluded.data_json, "
                    "updated_at=excluded.updated_at",
                    (name, json.dumps(profile), _now()))


def load_profile(name: str, db_path=None) -> dict | None:
    with connect(db_path) as con:
        row = con.execute("SELECT data_json FROM profiles WHERE name=?", (name,)).fetchone()
    return json.loads(row["data_json"]) if row else None


def list_profiles(db_path=None) -> list[str]:
    with connect(db_path) as con:
        return [r["name"] for r in
                con.execute("SELECT name FROM profiles ORDER BY updated_at DESC")]


def delete_profile(name: str, db_path=None) -> None:
    with connect(db_path) as con:
        con.execute("DELETE FROM profiles WHERE name=?", (name,))


# --- sessions and turns -----------------------------------------------------
def new_session(profile_name: str, profile: dict, title: str, db_path=None) -> int:
    with connect(db_path) as con:
        cur = con.execute("INSERT INTO sessions(profile_name, profile_json, title, created_at) "
                          "VALUES (?,?,?,?)",
                          (profile_name, json.dumps(profile), title[:120], _now()))
        return int(cur.lastrowid)


def add_turn(session_id: int, version: int, request: str, result: dict, db_path=None) -> None:
    with connect(db_path) as con:
        con.execute("INSERT INTO turns(session_id, version, request, result_json, created_at) "
                    "VALUES (?,?,?,?,?)",
                    (session_id, version, request, json.dumps(result, default=str), _now()))


def load_turns(session_id: int, db_path=None) -> list[dict]:
    with connect(db_path) as con:
        rows = con.execute("SELECT result_json FROM turns WHERE session_id=? ORDER BY version",
                           (session_id,)).fetchall()
    return [json.loads(r["result_json"]) for r in rows]


def list_sessions(limit: int = 20, db_path=None) -> list[dict]:
    with connect(db_path) as con:
        rows = con.execute(
            "SELECT s.id, s.title, s.profile_name, s.created_at, COUNT(t.id) AS n "
            "FROM sessions s LEFT JOIN turns t ON t.session_id = s.id "
            "GROUP BY s.id ORDER BY s.id DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]


def session_profile(session_id: int, db_path=None) -> tuple[str, dict]:
    with connect(db_path) as con:
        r = con.execute("SELECT profile_name, profile_json FROM sessions WHERE id=?",
                        (session_id,)).fetchone()
    return r["profile_name"], json.loads(r["profile_json"])
