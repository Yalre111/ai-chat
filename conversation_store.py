"""对话与分支的持久化层：SQLite 单文件。"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DB_PATH = Path(
    os.environ.get("CONVERSATION_DB_PATH")
    or (Path(__file__).resolve().parent / "conversations.db")
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL DEFAULT '',
    parent_id INTEGER,
    fork_point_message_id INTEGER,
    prompt_id INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL DEFAULT '',
    reasoning_content TEXT NOT NULL DEFAULT '',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at INTEGER NOT NULL,
    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
CREATE INDEX IF NOT EXISTS idx_conversations_parent ON conversations(parent_id);
"""

_initialized = False


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    global _initialized
    if _initialized:
        return
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _conn() as conn:
        conn.executescript(_SCHEMA)
    _initialized = True


def create_conversation(title: str = "", prompt_id: int | None = None) -> int:
    now = int(time.time())
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, parent_id, fork_point_message_id, "
            "prompt_id, created_at, updated_at) VALUES (?, NULL, NULL, ?, ?, ?)",
            (title or "", prompt_id, now, now),
        )
        return int(cur.lastrowid)


def list_conversations() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC, id DESC").fetchall()
    return [dict(r) for r in rows]


def get_conversation(conversation_id: int) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
    return dict(row) if row else None


def list_branches(root_id: int) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM conversations ORDER BY id").fetchall()
    all_conv = {r["id"]: dict(r) for r in rows}
    children: dict[int, list[int]] = {}
    for cid, c in all_conv.items():
        pid = c.get("parent_id")
        if pid is not None:
            children.setdefault(pid, []).append(cid)
    out: list[dict[str, Any]] = []
    queue = [root_id]
    while queue:
        cid = queue.pop(0)
        if cid not in all_conv:
            continue
        out.append(all_conv[cid])
        queue.extend(children.get(cid, []))
    return out


def update_conversation_prompt(conversation_id: int, prompt_id: int | None) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE conversations SET prompt_id = ?, updated_at = ? WHERE id = ?",
            (prompt_id, int(time.time()), conversation_id),
        )


def rename_conversation(conversation_id: int, title: str) -> None:
    with _conn() as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, int(time.time()), conversation_id),
        )


def fork_conversation(parent_id: int, fork_point_message_id: int | None = None,
                      new_title: str | None = None, prompt_id: int | None = None) -> int:
    parent = get_conversation(parent_id)
    if not parent:
        raise ValueError(f"父对话不存在：{parent_id}")
    parent_msgs = list_messages(parent_id)
    if fork_point_message_id is None:
        cut = len(parent_msgs)
    else:
        idx = next((i for i, m in enumerate(parent_msgs) if m["id"] == fork_point_message_id), None)
        cut = (idx + 1) if idx is not None else len(parent_msgs)
    inherited = parent_msgs[:cut]
    now = int(time.time())
    final_prompt_id = parent["prompt_id"] if prompt_id is None else prompt_id
    title = new_title if new_title is not None else f"{parent['title'] or parent_id} · 分支"
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO conversations (title, parent_id, fork_point_message_id, "
            "prompt_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (title, parent_id, fork_point_message_id, final_prompt_id, now, now),
        )
        child_id = int(cur.lastrowid)
        for m in inherited:
            conn.execute(
                "INSERT INTO messages (conversation_id, role, content, "
                "reasoning_content, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (child_id, m["role"], m["content"], m["reasoning_content"], m["meta_json"], m["created_at"]),
            )
        return child_id


def delete_conversation(conversation_id: int) -> None:
    tree = list_branches(conversation_id)
    ids = [c["id"] for c in tree]
    if not ids:
        return
    with _conn() as conn:
        conn.execute(f"DELETE FROM conversations WHERE id IN ({','.join('?' * len(ids))})", ids)


def list_messages(conversation_id: int) -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
            (conversation_id,),
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["meta"] = json.loads(d.get("meta_json") or "{}")
        except json.JSONDecodeError:
            d["meta"] = {}
        out.append(d)
    return out


def append_message(conversation_id: int, role: str, content: str = "",
                   reasoning_content: str = "", meta: dict | None = None) -> int:
    now = int(time.time())
    with _conn() as conn:
        cur = conn.execute(
            "INSERT INTO messages (conversation_id, role, content, "
            "reasoning_content, meta_json, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (conversation_id, role, content or "", reasoning_content or "",
             json.dumps(meta or {}, ensure_ascii=False), now),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
        return int(cur.lastrowid)


def pop_last_message(conversation_id: int, role: str | None = None) -> None:
    with _conn() as conn:
        if role:
            row = conn.execute(
                "SELECT id FROM messages WHERE conversation_id = ? AND role = ? ORDER BY id DESC LIMIT 1",
                (conversation_id, role),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT id FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT 1",
                (conversation_id,),
            ).fetchone()
        if row:
            conn.execute("DELETE FROM messages WHERE id = ?", (row["id"],))


def last_message(conversation_id: int) -> dict[str, Any] | None:
    msgs = list_messages(conversation_id)
    return msgs[-1] if msgs else None
