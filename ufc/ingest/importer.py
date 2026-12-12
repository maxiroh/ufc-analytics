"""Импорт сохранённых HTML-страниц UFCStats в базу данных.

Для каждой страницы: определяем тип, сохраняем копию в кэш (data/raw_html/),
записываем в журнал raw_pages, разбираем и загружаем в базу одной транзакцией.
"""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from ufc import config
from ufc.ingest import repository as repo
from ufc.ingest.models import EventSummary
from ufc.ingest.parsers import (
    ParseError,
    detect_page_type,
    parse_event_detail,
    parse_events_list,
)

logger = logging.getLogger(__name__)

_EVENT_ID = re.compile(r"^[0-9a-f]{16}$")


class ImportProblem(Exception):
    """Страницу импортировать нельзя. Сообщение понятно пользователю."""


@dataclass
class ImportResult:
    path: str
    page_type: str
    counts: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def summary(self) -> str:
        parts = []
        for table in ("events", "fighters", "fights", "participants"):
            c = self.counts.get(table)
            if c:
                parts.append(
                    f"{table}: +{c.get('inserted', 0)} новых, "
                    f"{c.get('updated', 0)} обновлено, {c.get('unchanged', 0)} без изменений"
                    + (f", {c['skipped']} пропущено" if c.get("skipped") else "")
                )
        return "; ".join(parts) if parts else "нет данных"


def _read_html(path: Path) -> tuple[str, bytes]:
    data = path.read_bytes()
    return data.decode("utf-8", errors="replace"), data


def _cache_raw(conn, source_id: int, kind: str, path: Path, data: bytes, raw_dir: Path) -> str:
    sha = hashlib.sha256(data).hexdigest()
    dest = raw_dir / kind / f"{sha}.html"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)
    except OSError as exc:
        logger.warning("Не удалось сохранить копию в кэш (%s): %s", dest, exc)
        dest = None
    conn.execute(
        "INSERT OR IGNORE INTO raw_pages (source_id, url, fetched_at, http_status, content_sha256, file_path)"
        " VALUES (?, ?, ?, NULL, ?, ?)",
        (
            source_id,
            f"local-file:{path.name}",
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            sha,
            str(dest) if dest else None,
        ),
    )
    return sha


def _count(counter: dict, table: str, action: str) -> None:
    counter.setdefault(table, Counter())[action] += 1


def import_events_list(
    conn: sqlite3.Connection,
    path: Path,
    upcoming: bool = False,
    raw_dir: Path | None = None,
) -> ImportResult:
    html, data = _read_html(path)
    try:
        parsed = parse_events_list(html, default_status="upcoming" if upcoming else "completed")
    except ParseError as exc:
        raise ImportProblem(str(exc)) from exc

    source_id = repo.get_source_id(conn)
    result = ImportResult(str(path), "events_list", warnings=list(parsed.warnings))
    with conn:
        _cache_raw(conn, source_id, "events_list", path, data, raw_dir or config.RAW_HTML_DIR)
        for event in parsed.events:
            _, action = repo.upsert_event(conn, source_id, event)
            _count(result.counts, "events", action)
    return result


def _find_event_id(conn, source_id: int, name: str, event_date: str | None) -> int | None:
    rows = conn.execute(
        "SELECT id FROM events WHERE source_id = ? AND name = ? AND event_date IS ?",
        (source_id, name, event_date),
    ).fetchall()
    if len(rows) > 1:
        raise ImportProblem(
            f"В базе несколько турниров с названием {name!r} и датой {event_date}. "
            "Укажите идентификатор: --event-id"
        )
    return rows[0][0] if rows else None


def import_event_detail(
    conn: sqlite3.Connection,
    path: Path,
    event_id: str | None = None,
    raw_dir: Path | None = None,
) -> ImportResult:
    html, data = _read_html(path)
    try:
        detail = parse_event_detail(html)
    except ParseError as exc:
        raise ImportProblem(str(exc)) from exc

    if event_id is not None and not _EVENT_ID.match(event_id):
        raise ImportProblem("--event-id должен состоять из 16 символов 0-9 a-f (часть ссылки на турнир)")

    source_id = repo.get_source_id(conn)
    result = ImportResult(str(path), "event_detail", warnings=list(detail.warnings))

    with conn:
        # В сохранённой странице нет собственного идентификатора, поэтому ищем турнир по названию и дате.
        if event_id:
            row = conn.execute(
                "SELECT id FROM events WHERE source_id = ? AND source_event_id = ?",
                (source_id, event_id),
            ).fetchone()
            db_event_id = row[0] if row else None
        else:
            db_event_id = _find_event_id(conn, source_id, detail.name, detail.event_date)

        if db_event_id is None:
            if not event_id:
                raise ImportProblem(
                    f"Турнир {detail.name!r} ({detail.event_date}) не найден в базе. "
                    "Сначала импортируйте страницу списка турниров или укажите --event-id."
                )
            db_event_id, action = repo.upsert_event(
                conn,
                source_id,
                EventSummary(
                    source_event_id=event_id,
                    name=detail.name,
                    event_date=detail.event_date,
                    location=detail.location,
                    status="completed",
                    url=f"http://ufcstats.com/event-details/{event_id}",
                ),
            )
            _count(result.counts, "events", action)
        else:
            # Дополняем данные турнира (например, место), не затирая известное.
            row = conn.execute("SELECT * FROM events WHERE id = ?", (db_event_id,)).fetchone()
            _count(
                result.counts,
                "events",
                repo._merge_update(conn, "events", db_event_id, row, {"location": detail.location}),
            )

        _cache_raw(conn, source_id, "event_detail", path, data, raw_dir or config.RAW_HTML_DIR)

        for fight in detail.fights:
            fighter_ids = []
            for ref in fight.fighters:
                fid, action = repo.upsert_fighter(conn, source_id, ref)
                _count(result.counts, "fighters", action)
                fighter_ids.append(fid)

            fight_id, action = repo.upsert_fight(conn, source_id, db_event_id, fight)
            _count(result.counts, "fights", action)

            p_action = repo.sync_participants(
                conn, fight_id, (fighter_ids[0], fighter_ids[1]), fight.outcomes
            )
            _count(result.counts, "participants", p_action)
            if p_action == repo.SKIPPED:
                result.warnings.append(
                    f"Бой {fight.source_fight_id}: состав бойцов в базе отличается от страницы, "
                    "участники не изменены (нужна ручная проверка)"
                )

    return result


def import_html_file(
    conn: sqlite3.Connection,
    path: Path,
    upcoming: bool = False,
    event_id: str | None = None,
    raw_dir: Path | None = None,
) -> ImportResult:
    """Определяет тип страницы и импортирует её."""
    if not path.is_file():
        raise ImportProblem(f"Файл не найден: {path}")
    html, _ = _read_html(path)
    page_type = detect_page_type(html)

    if page_type == "events_list":
        return import_events_list(conn, path, upcoming=upcoming, raw_dir=raw_dir)
    if page_type == "event_detail":
        return import_event_detail(conn, path, event_id=event_id, raw_dir=raw_dir)
    if page_type == "challenge":
        raise ImportProblem(
            "Это страница проверки браузера, а не данные UFCStats. "
            "Откройте нужную страницу в обычном браузере, дождитесь её загрузки и сохраните заново."
        )
    raise ImportProblem(
        "Тип страницы не распознан или пока не поддерживается "
        "(страницы боёв и бойцов будут добавлены на Этапе 3)."
    )
