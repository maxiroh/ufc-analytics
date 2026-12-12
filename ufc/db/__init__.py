"""Работа с базой данных (SQLite)."""

from ufc.db.connection import (  # noqa: F401
    apply_migrations,
    connect,
    get_db_info,
    init_db,
    list_migrations,
)
