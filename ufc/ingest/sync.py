"""Пошаговая загрузка и импорт страниц UFCStats порциями.

Порядок (каждый следующий шаг опирается на предыдущий):
    events        список всех завершённых турниров (1 запрос)
    event-pages   страницы турниров: бои, бойцы, результаты (по 1 запросу на турнир)
    fights        страницы боёв: статистика по раундам (по 1 запросу на бой)
    fighters      страницы бойцов: рост, размах, стойка, дата рождения (по 1 запросу на бойца)

Каждая страница импортируется отдельной транзакцией, поэтому остановка в любой момент
(Ctrl+C, блокировка сайта, сбой сети) ничего не портит, а следующий запуск продолжает с места остановки.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path

from ufc import config
from ufc.ingest import repository as repo
from ufc.ingest.fetcher import (
    AccessBlocked,
    FetchError,
    PoliteFetcher,
    RobotsDisallowed,
)
from ufc.ingest.importer import ImportProblem, import_html_file

logger = logging.getLogger(__name__)

SITE = "https://www.ufcstats.com"
EVENTS_LIST_URL = f"{SITE}/statistics/events/completed?page=all"
TARGETS = ("events", "event-pages", "fights", "fighters")
MAX_CONSECUTIVE_FAILURES = 3
RECENT_DAYS = 7  # столько дней не повторяем запрос к адресу, который ответил «не найдено»


@dataclass
class Task:
    kind: str  # events_list / event_detail / fight_detail / fighter_detail
    url: str
    label: str
    event_id: str | None = None
    fight_id: str | None = None
    fighter_id: str | None = None


@dataclass
class SyncReport:
    target: str
    planned: int = 0
    imported: int = 0
    missing: int = 0  # сайт ответил «не найдено»
    skipped_robots: int = 0
    failed: int = 0
    requests: int = 0
    stopped_reason: str | None = None
    messages: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Что нужно загрузить
# ---------------------------------------------------------------------------

_RECENT_FAIL = (
    "NOT EXISTS (SELECT 1 FROM raw_pages rp WHERE rp.url = {url} AND rp.http_status IN (404, 410) "
    f"AND rp.fetched_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-{RECENT_DAYS} days'))"
)
_ALREADY_FETCHED = "NOT EXISTS (SELECT 1 FROM raw_pages rp WHERE rp.url = {url} AND rp.http_status = 200)"


def plan_tasks(conn: sqlite3.Connection, target: str, limit: int, oldest_first: bool = False) -> list[Task]:
    order = "ASC" if oldest_first else "DESC"
    if target == "events":
        return [Task("events_list", EVENTS_LIST_URL, "список завершённых турниров")]

    if target == "event-pages":
        url_expr = f"('{SITE}/event-details/' || e.source_event_id)"
        rows = conn.execute(
            "SELECT e.source_event_id, e.name, e.event_date FROM events e "
            "WHERE e.status = 'completed' "
            "AND NOT EXISTS (SELECT 1 FROM fights f WHERE f.event_id = e.id) "
            f"AND {_RECENT_FAIL.format(url=url_expr)} "
            f"ORDER BY e.event_date {order}, e.id LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            Task("event_detail", f"{SITE}/event-details/{r[0]}", f"турнир {r[1]} ({r[2]})", event_id=r[0])
            for r in rows
        ]

    if target == "fights":
        url_expr = f"('{SITE}/fight-details/' || f.source_fight_id)"
        rows = conn.execute(
            "SELECT f.source_fight_id, e.name, e.event_date FROM fights f JOIN events e ON e.id = f.event_id "
            "WHERE f.status = 'completed' "
            "AND NOT EXISTS (SELECT 1 FROM round_stats r WHERE r.fight_id = f.id) "
            f"AND {_ALREADY_FETCHED.format(url=url_expr)} AND {_RECENT_FAIL.format(url=url_expr)} "
            f"ORDER BY e.event_date {order}, f.bout_order LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            Task("fight_detail", f"{SITE}/fight-details/{r[0]}", f"бой на турнире {r[1]} ({r[2]})", fight_id=r[0])
            for r in rows
        ]

    if target == "fighters":
        url_expr = f"('{SITE}/fighter-details/' || fi.source_fighter_id)"
        rows = conn.execute(
            "SELECT fi.source_fighter_id, fi.full_name, MAX(e.event_date) AS last_date "
            "FROM fighters fi "
            "JOIN fight_participants p ON p.fighter_id = fi.id "
            "JOIN fights f ON f.id = p.fight_id JOIN events e ON e.id = f.event_id "
            "WHERE fi.date_of_birth IS NULL AND fi.height_cm IS NULL AND fi.reach_cm IS NULL AND fi.stance IS NULL "
            f"AND {_ALREADY_FETCHED.format(url=url_expr)} AND {_RECENT_FAIL.format(url=url_expr)} "
            f"GROUP BY fi.id ORDER BY last_date {order}, fi.id LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            Task("fighter_detail", f"{SITE}/fighter-details/{r[0]}", f"боец {r[1]}", fighter_id=r[0])
            for r in rows
        ]

    raise ValueError(f"Неизвестная цель: {target}")


def _recently_fetched_list(conn, url: str, hours: float) -> bool:
    row = conn.execute(
        "SELECT 1 FROM raw_pages WHERE url = ? AND http_status = 200 "
        "AND fetched_at >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', ?)",
        (url, f"-{int(hours * 60)} minutes"),
    ).fetchone()
    return row is not None


# ---------------------------------------------------------------------------
# Выполнение
# ---------------------------------------------------------------------------


def _record_missing(conn: sqlite3.Connection, url: str, status: int) -> None:
    source_id = repo.get_source_id(conn)
    with conn:
        conn.execute(
            "INSERT INTO raw_pages (source_id, url, fetched_at, http_status, content_sha256, file_path)"
            " VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), ?, NULL, NULL)",
            (source_id, url, status),
        )


def run_sync(
    conn: sqlite3.Connection,
    target: str,
    fetcher: PoliteFetcher,
    limit: int = 5,
    oldest_first: bool = False,
    force: bool = False,
    raw_dir: Path | None = None,
    log=print,
) -> SyncReport:
    report = SyncReport(target=target)
    tasks = plan_tasks(conn, target, limit, oldest_first)
    if target == "events" and not force and _recently_fetched_list(conn, EVENTS_LIST_URL, hours=6):
        log("Список турниров уже загружался за последние 6 часов. Для повторной загрузки добавьте --force.")
        return report
    report.planned = len(tasks)

    consecutive_failures = 0
    try:
        for index, task in enumerate(tasks, start=1):
            log(f"[{index}/{len(tasks)}] {task.label}")
            try:
                result = fetcher.get(task.url)
            except RobotsDisallowed as exc:
                report.skipped_robots += 1
                report.messages.append(str(exc))
                log(f"    пропущено: {exc}")
                continue
            except FetchError as exc:
                report.failed += 1
                consecutive_failures += 1
                log(f"    сбой загрузки: {exc}")
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    report.stopped_reason = f"{MAX_CONSECUTIVE_FAILURES} сбоя подряд: остановлено, проверьте сеть"
                    break
                continue
            finally:
                report.requests = fetcher.requests_made

            if result.status != 200:
                _record_missing(conn, task.url, result.status)
                report.missing += 1
                consecutive_failures = 0
                log(f"    на сайте нет такой страницы (HTTP {result.status}), запомнено")
                continue

            try:
                imported = import_html_file(
                    conn,
                    Path(f"{task.kind}.html"),
                    event_id=task.event_id,
                    fighter_id=task.fighter_id,
                    raw_dir=raw_dir,
                    data=result.body,
                    source_url=task.url,
                    expected_fight_id=task.fight_id,
                    expected_type=task.kind,
                )
            except (ImportProblem, sqlite3.Error) as exc:
                report.failed += 1
                consecutive_failures += 1
                failed_dir = (raw_dir or config.RAW_HTML_DIR) / "_failed"
                failed_dir.mkdir(parents=True, exist_ok=True)
                saved = failed_dir / f"{task.kind}_{task.url.rsplit('/', 1)[-1].split('?')[0]}.html"
                saved.write_bytes(result.body)
                log(f"    страница загружена, но не импортирована: {exc}\n    копия сохранена: {saved}")
                if consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                    report.stopped_reason = (
                        f"{MAX_CONSECUTIVE_FAILURES} ошибки импорта подряд: возможно, изменилась разметка сайта"
                    )
                    break
                continue

            consecutive_failures = 0
            report.imported += 1
            log(f"    готово: {imported.summary()}")
            for warning in imported.warnings:
                log(f"    ! {warning}")
    except AccessBlocked as exc:
        report.stopped_reason = f"ДОСТУП ОГРАНИЧЕН: {exc}"
    except KeyboardInterrupt:
        report.stopped_reason = "остановлено пользователем (Ctrl+C), уже загруженное сохранено"
    report.requests = fetcher.requests_made
    return report
