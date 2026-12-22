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
from ufc.ingest.fight_parser import check_consistency, parse_fight_page
from ufc.ingest.fighter_parser import parse_fighter_page
from ufc.ingest.models import STAT_FIELDS, EventSummary
from ufc.ingest.parsers import (
    BASE_URL,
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
        for table in ("events", "fighters", "fights", "participants", "round_stats", "fight_pages", "fighter_profiles"):
            c = self.counts.get(table)
            if c:
                parts.append(
                    f"{table}: +{c.get('inserted', 0)} новых, "
                    f"{c.get('updated', 0)} обновлено, {c.get('unchanged', 0)} без изменений"
                    + (f", {c['skipped']} пропущено" if c.get("skipped") else "")
                )
        return "; ".join(parts) if parts else "нет данных"


def _read_html(path: Path, data: bytes | None = None) -> tuple[str, bytes]:
    """Читает страницу из файла или берёт уже загруженные байты (data)."""
    if data is None:
        data = path.read_bytes()
    return data.decode("utf-8", errors="replace"), data


def _cache_raw(
    conn, source_id: int, kind: str, path: Path, data: bytes, raw_dir: Path, url: str | None = None
) -> tuple[str, int]:
    """Сохраняет копию страницы в кэш и записывает её в журнал. Возвращает (sha256, id записи)."""
    sha = hashlib.sha256(data).hexdigest()
    dest = raw_dir / kind / f"{sha}.html"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_bytes(data)
    except OSError as exc:
        logger.warning("Не удалось сохранить копию в кэш (%s): %s", dest, exc)
        dest = None
    http_status = 200 if url else None  # настоящий адрес есть только у скачанных страниц
    url = url or f"local-file:{path.name}"
    conn.execute(
        "INSERT OR IGNORE INTO raw_pages (source_id, url, fetched_at, http_status, content_sha256, file_path)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            source_id,
            url,
            datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            http_status,
            sha,
            str(dest) if dest else None,
        ),
    )
    page_id = conn.execute(
        "SELECT id FROM raw_pages WHERE url = ? AND content_sha256 = ?", (url, sha)
    ).fetchone()[0]
    return sha, page_id


def _count(counter: dict, table: str, action: str) -> None:
    counter.setdefault(table, Counter())[action] += 1


def _count_n(counter: dict, table: str, action: str, n: int) -> None:
    counter.setdefault(table, Counter())[action] += n


def import_events_list(
    conn: sqlite3.Connection,
    path: Path,
    upcoming: bool = False,
    raw_dir: Path | None = None,
    data: bytes | None = None,
    source_url: str | None = None,
) -> ImportResult:
    html, data = _read_html(path, data)
    try:
        parsed = parse_events_list(html, default_status="upcoming" if upcoming else "completed")
    except ParseError as exc:
        raise ImportProblem(str(exc)) from exc

    source_id = repo.get_source_id(conn)
    result = ImportResult(str(path), "events_list", warnings=list(parsed.warnings))
    with conn:
        _cache_raw(conn, source_id, "events_list", path, data, raw_dir or config.RAW_HTML_DIR, source_url)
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
    data: bytes | None = None,
    source_url: str | None = None,
) -> ImportResult:
    html, data = _read_html(path, data)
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
                    url=f"{BASE_URL}/event-details/{event_id}",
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

        _cache_raw(conn, source_id, "event_detail", path, data, raw_dir or config.RAW_HTML_DIR, source_url)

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


_FIND_FIGHT_SQL = """
SELECT f.id
FROM fights f
JOIN events e ON e.id = f.event_id
JOIN fight_participants p1 ON p1.fight_id = f.id
JOIN fighters a ON a.id = p1.fighter_id
JOIN fight_participants p2 ON p2.fight_id = f.id AND p2.fighter_id <> p1.fighter_id
JOIN fighters b ON b.id = p2.fighter_id
WHERE e.source_id = ? AND e.source_event_id = ?
  AND a.source_fighter_id = ? AND b.source_fighter_id = ?
"""

_ROUND_COLUMNS = ("fight_id", "fighter_id", "round_number") + STAT_FIELDS


def import_fight_detail(
    conn: sqlite3.Connection,
    path: Path,
    raw_dir: Path | None = None,
    data: bytes | None = None,
    source_url: str | None = None,
    expected_fight_id: str | None = None,
) -> ImportResult:
    """Импорт страницы боя: статистика по раундам и дополнения к карточке боя.

    Бой в базе ищется по турниру и паре бойцов (в самой странице нет идентификатора боя),
    поэтому страница турнира должна быть импортирована раньше.
    """
    html, data = _read_html(path, data)
    try:
        page = parse_fight_page(html)
    except ParseError as exc:
        raise ImportProblem(str(exc)) from exc

    if page.source_event_id is None:
        raise ImportProblem("На странице боя нет ссылки на турнир: бой нельзя сопоставить с базой.")

    source_id = repo.get_source_id(conn)
    result = ImportResult(str(path), "fight_detail", warnings=list(page.warnings))
    id_a, id_b = (f.source_fighter_id for f in page.fighters)

    with conn:
        rows = conn.execute(_FIND_FIGHT_SQL, (source_id, page.source_event_id, id_a, id_b)).fetchall()
        if not rows:
            raise ImportProblem(
                f"Бой {page.fighters[0].full_name} - {page.fighters[1].full_name} не найден в базе. "
                "Сначала импортируйте страницу турнира."
            )
        if len(rows) > 1:
            raise ImportProblem("В базе найдено несколько боёв этой пары на одном турнире: нужна ручная проверка.")
        fight_id = rows[0][0]
        if expected_fight_id is not None:
            actual = conn.execute("SELECT source_fight_id FROM fights WHERE id = ?", (fight_id,)).fetchone()[0]
            if actual != expected_fight_id:
                raise ImportProblem(
                    f"Страница по адресу боя {expected_fight_id} содержит другой бой ({actual}). Данные не записаны."
                )

        fighter_db_id = {
            r["source_fighter_id"]: r["id"]
            for r in conn.execute(
                "SELECT fi.id, fi.source_fighter_id FROM fight_participants p "
                "JOIN fighters fi ON fi.id = p.fighter_id WHERE p.fight_id = ?",
                (fight_id,),
            )
        }

        # Результат со страницы боя сверяем с тем, что уже в базе. Расхождение не перезаписываем.
        for pf in page.fighters:
            row = conn.execute(
                "SELECT outcome FROM fight_participants WHERE fight_id = ? AND fighter_id = ?",
                (fight_id, fighter_db_id[pf.source_fighter_id]),
            ).fetchone()
            if pf.outcome and row["outcome"] and row["outcome"] != pf.outcome:
                result.warnings.append(
                    f"{pf.full_name}: результат на странице боя ({pf.outcome}) "
                    f"отличается от сохранённого ({row['outcome']}), оставлено сохранённое"
                )

        _, raw_page_id = _cache_raw(
            conn, source_id, "fight_detail", path, data, raw_dir or config.RAW_HTML_DIR, source_url
        )

        # Дополняем карточку боя тем, чего нет на странице турнира.
        fight_row = conn.execute("SELECT * FROM fights WHERE id = ?", (fight_id,)).fetchone()
        updates = {"scheduled_rounds": page.scheduled_rounds, "referee": page.referee}
        if page.is_title_bout:
            updates["is_title_bout"] = 1
        _count(result.counts, "fights", repo._merge_update(conn, "fights", fight_id, fight_row, updates))

        # Проверка применимости: схема рассчитана на раунды по 5 минут и не более 5 раундов.
        nonstandard = any(m > 5 for m in page.round_minutes) or any(
            l.round_number > 5 or (l.values.get("control_seconds") or 0) > 300 for l in page.rounds
        )
        if nonstandard:
            result.warnings.append(
                "Нестандартный формат раундов (дольше 5 минут): статистика раундов не записана. "
                "Поддержку добавим, когда появятся реальные примеры таких боёв."
            )
            return result

        if not page.rounds:
            result.warnings.append("На странице нет статистики по раундам: записывать нечего.")
            return result

        problems = check_consistency(page)
        for text in problems:
            result.warnings.append(f"Проверка согласованности: {text}")

        new_rows = []
        for line in page.rounds:
            db_fighter = fighter_db_id[line.source_fighter_id]
            new_rows.append(
                (fight_id, db_fighter, line.round_number, *[line.values.get(f) for f in STAT_FIELDS])
            )

        existing = [
            tuple(r)
            for r in conn.execute(
                f"SELECT {', '.join(_ROUND_COLUMNS)} FROM round_stats WHERE fight_id = ? "
                "ORDER BY round_number, fighter_id",
                (fight_id,),
            )
        ]
        if sorted(existing) == sorted(new_rows):
            _count_n(result.counts, "round_stats", "unchanged", len(new_rows))
        else:
            conn.execute("DELETE FROM round_stats WHERE fight_id = ?", (fight_id,))
            conn.executemany(
                f"INSERT INTO round_stats ({', '.join(_ROUND_COLUMNS)}) "
                f"VALUES ({', '.join('?' for _ in _ROUND_COLUMNS)})",
                new_rows,
            )
            _count_n(result.counts, "round_stats", "updated" if existing else "inserted", len(new_rows))

        # Запись о качестве данных: к какому файлу относится статистика и сошлись ли проверки.
        conn.execute(
            "DELETE FROM metric_observations WHERE subject_type = 'fight' AND subject_id = ? "
            "AND metric = 'stats_consistency'",
            (fight_id,),
        )
        conn.execute(
            "INSERT INTO metric_observations (subject_type, subject_id, metric, value_num, value_text,"
            " kind, source_id, raw_page_id, n_obs) VALUES ('fight', ?, 'stats_consistency', ?, ?, 'derived', ?, ?, ?)",
            (
                fight_id,
                0.0 if problems else 1.0,
                "; ".join(problems) if problems else "ok",
                source_id,
                raw_page_id,
                len(page.rounds),
            ),
        )
    return result


def import_fighter_page(
    conn: sqlite3.Connection,
    path: Path,
    fighter_id: str | None = None,
    raw_dir: Path | None = None,
    data: bytes | None = None,
    source_url: str | None = None,
) -> ImportResult:
    """Импорт страницы бойца: рост, размах, стойка, дата рождения, прозвище."""
    html, data = _read_html(path, data)
    try:
        page = parse_fighter_page(html)
    except ParseError as exc:
        raise ImportProblem(str(exc)) from exc

    if fighter_id is not None:
        if not _EVENT_ID.match(fighter_id):
            raise ImportProblem("--fighter-id должен состоять из 16 символов 0-9 a-f (часть ссылки на бойца)")
        source_fighter_id = fighter_id
    elif len(page.candidate_ids) == 1:
        source_fighter_id = next(iter(page.candidate_ids))
    else:
        raise ImportProblem(
            "Не удалось определить идентификатор бойца по истории боёв на странице. "
            "Укажите его вручную: --fighter-id (часть ссылки .../fighter-details/<id>)."
        )

    source_id = repo.get_source_id(conn)
    result = ImportResult(str(path), "fighter_detail", warnings=list(page.warnings))
    with conn:
        row = conn.execute(
            "SELECT * FROM fighters WHERE source_id = ? AND source_fighter_id = ?",
            (source_id, source_fighter_id),
        ).fetchone()
        if row is None:
            raise ImportProblem(
                f"Боец {page.full_name!r} ({source_fighter_id}) не найден в базе. "
                "Сначала импортируйте страницу турнира, где он дрался."
            )
        if row["full_name"] != page.full_name:
            result.warnings.append(
                f"Имя на странице {page.full_name!r} отличается от сохранённого {row['full_name']!r}, "
                "имя оставлено прежним"
            )
        _cache_raw(conn, source_id, "fighter_detail", path, data, raw_dir or config.RAW_HTML_DIR, source_url)
        action = repo._merge_update(
            conn,
            "fighters",
            row["id"],
            row,
            {
                "nickname": page.nickname,
                "height_cm": page.height_cm,
                "weight_lbs": page.weight_lbs,
                "reach_cm": page.reach_cm,
                "stance": page.stance,
                "date_of_birth": page.date_of_birth,
            },
        )
        _count(result.counts, "fighter_profiles", action)
    return result


def import_html_file(
    conn: sqlite3.Connection,
    path: Path,
    upcoming: bool = False,
    event_id: str | None = None,
    fighter_id: str | None = None,
    raw_dir: Path | None = None,
    data: bytes | None = None,
    source_url: str | None = None,
    expected_fight_id: str | None = None,
    expected_type: str | None = None,
) -> ImportResult:
    """Определяет тип страницы и импортирует её.

    expected_type: если задан (при автоматической загрузке), страница другого типа отклоняется.
    """
    if data is None and not path.is_file():
        raise ImportProblem(f"Файл не найден: {path}")
    html, data = _read_html(path, data)
    page_type = detect_page_type(html)
    if expected_type is not None and page_type != expected_type:
        raise ImportProblem(
            f"Ожидалась страница типа {expected_type}, а получена {page_type}. Данные не записаны."
        )

    if page_type == "events_list":
        return import_events_list(
            conn, path, upcoming=upcoming, raw_dir=raw_dir, data=data, source_url=source_url
        )
    if page_type == "event_detail":
        return import_event_detail(
            conn, path, event_id=event_id, raw_dir=raw_dir, data=data, source_url=source_url
        )
    if page_type == "fight_detail":
        return import_fight_detail(
            conn,
            path,
            raw_dir=raw_dir,
            data=data,
            source_url=source_url,
            expected_fight_id=expected_fight_id,
        )
    if page_type == "fighter_detail":
        return import_fighter_page(
            conn, path, fighter_id=fighter_id, raw_dir=raw_dir, data=data, source_url=source_url
        )
    if page_type == "challenge":
        raise ImportProblem(
            "Это страница проверки браузера, а не данные UFCStats. "
            "Откройте нужную страницу в обычном браузере, дождитесь её загрузки и сохраните заново."
        )
    raise ImportProblem("Тип страницы не распознан: это не страница UFCStats из поддерживаемых типов.")
