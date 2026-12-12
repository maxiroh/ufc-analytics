"""Подключение к SQLite и применение миграций.

Весь код, который знает, что мы используем именно SQLite, сосредоточен в этой папке.
Если позже понадобится PostgreSQL, менять придётся в основном этот модуль и SQL-файлы.
"""

from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path

from ufc import config

logger = logging.getLogger(__name__)

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_NAME = re.compile(r"^(\d{4})_([a-z0-9_]+)\.sql$")


def connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Открывает соединение с базой.

    db_path=None      -> файл из настроек (data/ufc.db)
    db_path=":memory:" -> временная база в памяти (для тестов)
    """
    if db_path is None:
        db_path = config.DB_PATH

    if str(db_path) == ":memory:":
        conn = sqlite3.connect(":memory:")
    else:
        path = Path(db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path, timeout=10)
        # WAL: безопаснее и быстрее при одновременном чтении и записи.
        conn.execute("PRAGMA journal_mode = WAL")

    conn.row_factory = sqlite3.Row
    # В SQLite проверка внешних ключей по умолчанию выключена, включаем.
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def list_migrations() -> list[tuple[int, str, Path]]:
    """Возвращает [(версия, имя, путь)] всех миграций по возрастанию версии."""
    found: list[tuple[int, str, Path]] = []
    for path in sorted(MIGRATIONS_DIR.glob("*.sql")):
        match = _MIGRATION_NAME.match(path.name)
        if not match:
            raise ValueError(
                f"Неверное имя файла миграции: {path.name} (нужно вид 0001_name.sql)"
            )
        found.append((int(match.group(1)), match.group(2), path))

    versions = [v for v, _, _ in found]
    if len(versions) != len(set(versions)):
        raise ValueError("Найдены миграции с одинаковым номером версии")
    return sorted(found)


def apply_migrations(conn: sqlite3.Connection) -> list[int]:
    """Применяет все ещё не применённые миграции. Возвращает номера применённых.

    Повторный вызов безопасен: уже применённые миграции пропускаются.
    Каждая миграция выполняется одной транзакцией: либо целиком, либо никак.
    """
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations ("
        " version INTEGER PRIMARY KEY,"
        " name TEXT NOT NULL,"
        " applied_at TEXT NOT NULL)"
    )
    conn.commit()

    done = {row[0] for row in conn.execute("SELECT version FROM schema_migrations")}
    applied: list[int] = []

    for version, name, path in list_migrations():
        if version in done:
            continue
        logger.info("Применяю миграцию %04d_%s", version, name)
        sql = path.read_text(encoding="utf-8")
        script = (
            "BEGIN;\n"
            f"{sql}\n"
            "INSERT INTO schema_migrations (version, name, applied_at) "
            f"VALUES ({int(version)}, '{name}', strftime('%Y-%m-%dT%H:%M:%fZ', 'now'));\n"
            "COMMIT;"
        )
        try:
            conn.executescript(script)
        except sqlite3.Error:
            conn.rollback()
            logger.exception("Миграция %04d_%s не применена, изменения отменены", version, name)
            raise
        applied.append(version)

    return applied


def init_db(db_path: str | Path | None = None) -> list[int]:
    """Создаёт файл базы (если его нет) и применяет миграции."""
    conn = connect(db_path)
    try:
        return apply_migrations(conn)
    finally:
        conn.close()


def get_db_info(conn: sqlite3.Connection) -> dict:
    """Краткая сводка: версия схемы, таблицы и число строк в каждой."""
    tables = [
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
    ]
    counts = {
        name: conn.execute(f'SELECT COUNT(*) FROM "{name}"').fetchone()[0]
        for name in tables
    }
    version_row = (
        conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        if "schema_migrations" in tables
        else None
    )
    integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
    return {
        "sqlite_version": sqlite3.sqlite_version,
        "schema_version": version_row[0] if version_row else None,
        "integrity_check": integrity,
        "row_counts": counts,
    }
