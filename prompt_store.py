"""Prompt 模板持久化层：SQLite 单文件，提供 CRUD。"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DB_PATH = Path(
    os.environ.get("PROMPT_DB_PATH")
    or (Path(__file__).resolve().parent / "prompts.db")
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    system_prompt TEXT NOT NULL DEFAULT '',
    prefill_messages_json TEXT NOT NULL DEFAULT '[]',
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);
"""

ALLOWED_ROLES = ("user", "assistant")
_initialized = False


@contextmanager
def _conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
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
        had_table = (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prompts'"
            ).fetchone()
            is not None
        )
        conn.executescript(_SCHEMA)
        if not had_table:
            now = int(time.time())
            conn.execute(
                "INSERT INTO prompts (name, system_prompt, prefill_messages_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                ("默认助手", "你是一个有帮助的 AI 助手。", "[]", now, now),
            )
    _initialized = True


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": row["name"],
        "system_prompt": row["system_prompt"],
        "prefill_messages_json": row["prefill_messages_json"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def list_prompts() -> list[dict[str, Any]]:
    with _conn() as conn:
        rows = conn.execute(
            "SELECT * FROM prompts ORDER BY updated_at DESC, id DESC"
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_prompt(prompt_id: int) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM prompts WHERE id = ?", (prompt_id,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def get_prompt_by_name(name: str) -> dict[str, Any] | None:
    with _conn() as conn:
        row = conn.execute(
            "SELECT * FROM prompts WHERE name = ?", (name,)
        ).fetchone()
    return _row_to_dict(row) if row else None


def validate_prefill(messages: Any) -> list[dict[str, str]]:
    if messages is None:
        return []
    if not isinstance(messages, list):
        raise ValueError("prefill 必须是 JSON 数组")
    out: list[dict[str, str]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            raise ValueError(f"第 {i + 1} 条消息不是对象")
        role = m.get("role")
        content = m.get("content")
        if role not in ALLOWED_ROLES:
            raise ValueError(f"第 {i + 1} 条消息 role 必须是 user 或 assistant")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"第 {i + 1} 条消息 content 必须是非空字符串")
        out.append({"role": role, "content": content})
    return out


def _normalize_prefill_input(prefill: Any) -> str:
    if isinstance(prefill, str):
        if not prefill.strip():
            return "[]"
        try:
            parsed = json.loads(prefill)
        except json.JSONDecodeError as e:
            raise ValueError(f"prefill JSON 解析失败：{e}") from e
    else:
        parsed = prefill
    cleaned = validate_prefill(parsed)
    return json.dumps(cleaned, ensure_ascii=False)


def create_prompt(name: str, system_prompt: str = "", prefill: Any = None) -> int:
    name = (name or "").strip()
    if not name:
        raise ValueError("模板名称不能为空")
    prefill_json = _normalize_prefill_input(prefill)
    now = int(time.time())
    with _conn() as conn:
        try:
            cur = conn.execute(
                "INSERT INTO prompts (name, system_prompt, prefill_messages_json, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (name, system_prompt or "", prefill_json, now, now),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError(f"模板名已存在：{name}") from e
        return int(cur.lastrowid)


def update_prompt(prompt_id: int, name: str, system_prompt: str = "", prefill: Any = None) -> None:
    name = (name or "").strip()
    if not name:
        raise ValueError("模板名称不能为空")
    prefill_json = _normalize_prefill_input(prefill)
    now = int(time.time())
    with _conn() as conn:
        try:
            cur = conn.execute(
                "UPDATE prompts SET name = ?, system_prompt = ?, "
                "prefill_messages_json = ?, updated_at = ? WHERE id = ?",
                (name, system_prompt or "", prefill_json, now, prompt_id),
            )
        except sqlite3.IntegrityError as e:
            raise ValueError(f"模板名已存在：{name}") from e
        if cur.rowcount == 0:
            raise ValueError(f"模板不存在：id={prompt_id}")


def delete_prompt(prompt_id: int) -> None:
    with _conn() as conn:
        conn.execute("DELETE FROM prompts WHERE id = ?", (prompt_id,))


def duplicate_prompt(prompt_id: int, new_name: str | None = None) -> int:
    src = get_prompt(prompt_id)
    if not src:
        raise ValueError("模板不存在")
    if not new_name:
        base = f"{src['name']} (副本)"
        candidate = base
        n = 2
        while get_prompt_by_name(candidate):
            candidate = f"{base} {n}"
            n += 1
        new_name = candidate
    return create_prompt(new_name, src["system_prompt"], json.loads(src["prefill_messages_json"] or "[]"))


def prefill_messages(prompt: dict[str, Any] | None) -> list[dict[str, str]]:
    if not prompt:
        return []
    try:
        raw = json.loads(prompt.get("prefill_messages_json") or "[]")
    except json.JSONDecodeError:
        return []
    try:
        return validate_prefill(raw)
    except ValueError:
        return []


def prefill_to_editor_rows(prompt: dict | None) -> list[dict]:
    if not prompt:
        return []
    try:
        raw = json.loads(prompt.get("prefill_messages_json") or "[]")
        return validate_prefill(raw)
    except (json.JSONDecodeError, ValueError):
        return []


def editor_rows_to_prefill(rows: list[dict]) -> str:
    cleaned = validate_prefill(rows)
    return json.dumps(cleaned, ensure_ascii=False)
