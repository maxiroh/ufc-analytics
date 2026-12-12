"""Запись разобранных данных в базу с защитой от дублей.

Правила:
  * Один турнир/боец/бой = одна строка, ключ - идентификатор источника (UNIQUE в схеме).
  * Повторный импорт безопасен: совпадающие данные остаются без изменений.
  * Пустое значение (None) никогда не затирает уже известное.
  * Завершённый турнир/бой не возвращается в статус «предстоящий».
  * Состав участников боя не меняется молча: расхождение пропускается и попадает в предупреждения.
  * Функции не делают commit: транзакцией управляет вызывающий код.
"""

from __future__ import annotations

import logging
import sqlite3

from ufc import config
from ufc.ingest.models import EventSummary, FighterRef, FightRow

logger = logging.getLogger(__name__)

INSERTED = "inserted"
UPDATED = "updated"
UNCHANGED = "unchanged"
SKIPPED = "skipped"

_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ', 'now')"


def get_source_id(conn: sqlite3.Connection, name: str = config.SOURCE_UFCSTATS) -> int:
    row = conn.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise RuntimeError(f"Источник {name!r} не найден. Выполните: python -m ufc init-db")
    return row[0]


def _merge_update(conn, table: str, row_id: int, old: sqlite3.Row, new: dict) -> str:
    """Обновляет только изменившиеся поля. None не затирает существующее значение."""
    changes = {k: v for k, v in new.items() if v is not None and old[k] != v}
    if not changes:
        return UNCHANGED
    assignments = ", ".join(f"{k} = ?" for k in changes)
    conn.execute(
        f"UPDATE {table} SET {assignments}, updated_at = {_NOW} WHERE id = ?",
        (*changes.values(), row_id),
    )
    return UPDATED


def upsert_event(conn, source_id: int, ev: EventSummary) -> tuple[int, str]:
    row = conn.execute(
        "SELECT * FROM events WHERE source_id = ? AND source_event_id = ?",
        (source_id, ev.source_event_id),
    ).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO events (source_id, source_event_id, name, event_date, location, status, source_url)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (source_id, ev.source_event_id, ev.name, ev.event_date, ev.location, ev.status, ev.url),
        )
        return cur.lastrowid, INSERTED

    status = ev.status
    if row["status"] == "completed" and status == "upcoming":
        status = "completed"
    result = _merge_update(
        conn,
        "events",
        row["id"],
        row,
        {
            "name": ev.name,
            "event_date": ev.event_date,
            "location": ev.location,
            "status": status,
            "source_url": ev.url,
        },
    )
    return row["id"], result


def upsert_fighter(conn, source_id: int, ref: FighterRef) -> tuple[int, str]:
    row = conn.execute(
        "SELECT * FROM fighters WHERE source_id = ? AND source_fighter_id = ?",
        (source_id, ref.source_fighter_id),
    ).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO fighters (source_id, source_fighter_id, full_name, source_url) VALUES (?, ?, ?, ?)",
            (source_id, ref.source_fighter_id, ref.full_name, ref.url),
        )
        return cur.lastrowid, INSERTED

    if row["full_name"] != ref.full_name:
        logger.warning(
            "Боец %s: имя на странице %r отличается от сохранённого %r, оставлено сохранённое",
            ref.source_fighter_id,
            ref.full_name,
            row["full_name"],
        )
    return row["id"], _merge_update(conn, "fighters", row["id"], row, {"source_url": ref.url})


def upsert_fight(conn, source_id: int, event_id: int, fight: FightRow) -> tuple[int, str]:
    row = conn.execute(
        "SELECT * FROM fights WHERE source_id = ? AND source_fight_id = ?",
        (source_id, fight.source_fight_id),
    ).fetchone()
    if row is None:
        cur = conn.execute(
            "INSERT INTO fights (source_id, source_fight_id, event_id, bout_order, weight_class,"
            " is_title_bout, status, method, method_detail, end_round, end_time_seconds, source_url)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                source_id,
                fight.source_fight_id,
                event_id,
                fight.bout_order,
                fight.weight_class,
                int(fight.is_title_bout),
                fight.status,
                fight.method,
                fight.method_detail,
                fight.end_round,
                fight.end_time_seconds,
                fight.url,
            ),
        )
        return cur.lastrowid, INSERTED

    status = fight.status
    if row["status"] == "completed" and status == "scheduled":
        status = "completed"
    result = _merge_update(
        conn,
        "fights",
        row["id"],
        row,
        {
            "event_id": event_id,
            "bout_order": fight.bout_order,
            "weight_class": fight.weight_class,
            "is_title_bout": int(fight.is_title_bout),
            "status": status,
            "method": fight.method,
            "method_detail": fight.method_detail,
            "end_round": fight.end_round,
            "end_time_seconds": fight.end_time_seconds,
            "source_url": fight.url,
        },
    )
    return row["id"], result


def sync_participants(
    conn, fight_id: int, fighter_ids: tuple[int, int], outcomes: tuple[str | None, str | None]
) -> str:
    """Приводит участников боя в соответствие со страницей. Состав не меняет молча."""
    existing = {
        r["fighter_id"]: (r["slot"], r["outcome"])
        for r in conn.execute(
            "SELECT fighter_id, slot, outcome FROM fight_participants WHERE fight_id = ?",
            (fight_id,),
        )
    }
    wanted = {
        fighter_ids[0]: (1, outcomes[0]),
        fighter_ids[1]: (2, outcomes[1]),
    }

    if not existing:
        for fighter_id, (slot, outcome) in wanted.items():
            conn.execute(
                "INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) VALUES (?, ?, ?, ?)",
                (fight_id, fighter_id, slot, outcome),
            )
        return INSERTED

    if set(existing) != set(wanted):
        return SKIPPED  # состав бойцов изменился: нужна ручная проверка

    # Результат, уже известный, не затираем пустым.
    merged = {
        fid: (slot, outcome if outcome is not None else existing[fid][1])
        for fid, (slot, outcome) in wanted.items()
    }
    if merged == existing:
        return UNCHANGED

    # Порядок слотов мог поменяться (после боя победитель идёт первым). Пересоздаём строки,
    # а проверку внешних ключей откладываем до конца транзакции, чтобы не потерять статистику раундов.
    conn.execute("PRAGMA defer_foreign_keys = ON")
    conn.execute("DELETE FROM fight_participants WHERE fight_id = ?", (fight_id,))
    for fighter_id, (slot, outcome) in merged.items():
        conn.execute(
            "INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) VALUES (?, ?, ?, ?)",
            (fight_id, fighter_id, slot, outcome),
        )
    return UPDATED
