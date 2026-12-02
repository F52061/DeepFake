"""SQLite data access layer for the face anti-spoofing system.

本模块集中管理数据库连接、建表与增删改查逻辑。业务路由不直接拼接 SQL，
从而降低耦合，便于后续从 SQLite 平滑迁移到 MySQL。
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "system.db"

# 允许通过环境变量指定数据库位置，便于测试与部署。
DATABASE_PATH = Path(os.environ.get("FAS_DB_PATH", str(DEFAULT_DB_PATH)))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT    NOT NULL UNIQUE,
    password_hash TEXT    NOT NULL,
    created_at    TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS detection_records (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id      INTEGER NOT NULL,
    image_path   TEXT    NOT NULL,
    thumb_path   TEXT    NOT NULL,
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    format       TEXT    NOT NULL,
    probability  REAL    NOT NULL,
    threshold    REAL    NOT NULL,
    result_label TEXT    NOT NULL,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime')),
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_records_user_time
    ON detection_records (user_id, created_at DESC, id DESC);
"""


def set_database_path(path: str | Path) -> None:
    """Override the database file path (mainly used by tests).

    覆盖数据库路径，主要供测试或特殊部署场景使用。
    """
    global DATABASE_PATH
    DATABASE_PATH = Path(path).expanduser().resolve()


def get_connection() -> sqlite3.Connection:
    """Create a configured SQLite connection.

    每次操作使用独立连接，避免 Flask 多线程环境下的连接复用问题。
    """
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DATABASE_PATH), timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 5000")
    return connection


def init_db() -> None:
    """Create tables and indexes when they do not exist.

    初始化数据库结构；重复执行是安全的。
    """
    with closing(get_connection()) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA_SQL)
        connection.commit()


def create_user(username: str, password_hash: str) -> int:
    """Insert a user and return the new primary key.

    新增用户并返回自增主键。
    """
    with closing(get_connection()) as connection:
        cursor = connection.execute(
            "INSERT INTO users (username, password_hash, created_at) "
            "VALUES (?, ?, ?)",
            (username, password_hash, _now_text()),
        )
        connection.commit()
        return int(cursor.lastrowid)


def get_user_by_username(username: str) -> Optional[dict[str, Any]]:
    """Fetch one user by login name.

    按用户名查询用户，不存在时返回 None。
    """
    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, created_at "
            "FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> Optional[dict[str, Any]]:
    """Fetch one user by primary key.

    按主键查询用户，不存在时返回 None。
    """
    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT id, username, password_hash, created_at " "FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return dict(row) if row else None


def ensure_default_user(username: str, password_hash: str) -> None:
    """Create the demo account only when the username is free.

    仅在用户名不存在时创建演示账号，避免覆盖已有密码。
    """
    with closing(get_connection()) as connection:
        connection.execute(
            "INSERT OR IGNORE INTO users (username, password_hash, created_at) "
            "VALUES (?, ?, ?)",
            (username, password_hash, _now_text()),
        )
        connection.commit()


def add_detection_record(
    user_id: int,
    image_path: str,
    thumb_path: str,
    width: int,
    height: int,
    image_format: str,
    probability: float,
    threshold: float,
    result_label: str,
) -> dict[str, Any]:
    """Persist one detection result and return its identity.

    写入一条检测记录，并返回记录编号与检测时间。
    """
    created_at = _now_text()
    with closing(get_connection()) as connection:
        cursor = connection.execute(
            "INSERT INTO detection_records ("
            "user_id, image_path, thumb_path, width, height, format, "
            "probability, threshold, result_label, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                image_path,
                thumb_path,
                int(width),
                int(height),
                image_format,
                float(probability),
                float(threshold),
                result_label,
                created_at,
            ),
        )
        connection.commit()
        record_id = int(cursor.lastrowid)
    return {"record_id": record_id, "created_at": created_at}


def get_detection_record(
    record_id: int,
    user_id: int,
) -> Optional[dict[str, Any]]:
    """Fetch one record owned by the current user.

    查询属于指定用户的单条检测记录，防止越权访问。
    """
    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT r.*, u.username "
            "FROM detection_records AS r "
            "JOIN users AS u ON u.id = r.user_id "
            "WHERE r.id = ? AND r.user_id = ?",
            (record_id, user_id),
        ).fetchone()
    return dict(row) if row else None


def list_detection_records(
    user_id: int,
    page: int = 1,
    size: int = 10,
) -> tuple[int, list[dict[str, Any]]]:
    """Return paginated records for one user, newest first.

    分页返回当前用户的历史记录，按检测时间倒序排列。
    """
    page = max(1, int(page))
    size = min(50, max(1, int(size)))
    offset = (page - 1) * size

    with closing(get_connection()) as connection:
        total = int(
            connection.execute(
                "SELECT COUNT(*) FROM detection_records WHERE user_id = ?",
                (user_id,),
            ).fetchone()[0]
        )
        rows = connection.execute(
            "SELECT id, thumb_path, width, height, format, probability, "
            "threshold, result_label, created_at "
            "FROM detection_records "
            "WHERE user_id = ? "
            "ORDER BY created_at DESC, id DESC "
            "LIMIT ? OFFSET ?",
            (user_id, size, offset),
        ).fetchall()

    return total, [dict(row) for row in rows]


def _now_text() -> str:
    """Return a database-friendly local timestamp.

    返回与数据库字段一致的本地时间字符串。
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
