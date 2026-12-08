"""SQLite data access layer for the face anti-spoofing system.

本模块集中管理检测记录的持久化、分页查询与数据库初始化。
当前版本不包含用户体系，检测记录为本机共享数据。
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "database" / "system.db"

# 允许通过环境变量指定数据库位置，便于测试与部署。
DATABASE_PATH = Path(os.environ.get("FAS_DB_PATH", str(DEFAULT_DB_PATH)))

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS detection_records (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    image_path   TEXT    NOT NULL,
    thumb_path   TEXT    NOT NULL,
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    format       TEXT    NOT NULL,
    probability  REAL    NOT NULL,
    threshold    REAL    NOT NULL,
    result_label TEXT    NOT NULL,
    created_at   TEXT    NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE INDEX IF NOT EXISTS idx_records_time
    ON detection_records (created_at DESC, id DESC);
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
    """Create the detection table and index when they do not exist.

    初始化数据库结构；重复执行是安全的。
    """
    with closing(get_connection()) as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.executescript(SCHEMA_SQL)
        connection.commit()


def add_detection_record(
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
            "image_path, thumb_path, width, height, format, "
            "probability, threshold, result_label, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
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


def list_detection_records(
    page: int = 1,
    size: int = 10,
) -> tuple[int, list[dict[str, Any]]]:
    """Return paginated detection records, newest first.

    分页返回全部历史检测记录，按检测时间倒序排列。
    """
    page = max(1, int(page))
    size = min(50, max(1, int(size)))
    offset = (page - 1) * size

    with closing(get_connection()) as connection:
        total = int(
            connection.execute("SELECT COUNT(*) FROM detection_records").fetchone()[0]
        )
        rows = connection.execute(
            "SELECT id, thumb_path, width, height, format, probability, "
            "threshold, result_label, created_at "
            "FROM detection_records "
            "ORDER BY created_at DESC, id DESC "
            "LIMIT ? OFFSET ?",
            (size, offset),
        ).fetchall()

    return total, [dict(row) for row in rows]


def _now_text() -> str:
    """Return a database-friendly local timestamp.

    返回与数据库字段一致的本地时间字符串。
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
