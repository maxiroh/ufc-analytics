"""Командная строка проекта.

Примеры:
    python -m ufc init-db
    python -m ufc db-info
    python -m ufc import-html data/inbox
    python -m ufc check-env --deep
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

from ufc import __version__, config
from ufc.db import connect, get_db_info, init_db
from ufc.envcheck import run_checks
from ufc.ingest.importer import ImportProblem, import_html_file
from ufc.logging_setup import setup_logging

logger = logging.getLogger("ufc.cli")


def _cmd_init_db(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    try:
        applied = init_db(path)
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.error("Не удалось подготовить базу данных %s: %s", path, exc)
        return 1
    if applied:
        print(f"База данных готова: {path}")
        print(f"Применены миграции: {', '.join(f'{v:04d}' for v in applied)}")
    else:
        print(f"База данных уже актуальна: {path}")
    return 0


def _cmd_db_info(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    try:
        conn = connect(path)
        try:
            info = get_db_info(conn)
        finally:
            conn.close()
    except sqlite3.Error as exc:
        logger.error("Ошибка чтения базы %s: %s", path, exc)
        return 1

    print(f"Файл базы:       {path}")
    print(f"Версия SQLite:   {info['sqlite_version']}")
    print(f"Версия схемы:    {info['schema_version']}")
    print(f"Проверка целостности: {info['integrity_check']}")
    print("Таблицы и число строк:")
    for name, count in info["row_counts"].items():
        print(f"  {name:<22} {count}")
    return 0


def _collect_html_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_dir():
            files.extend(sorted(p.glob("*.html")))
        else:
            files.append(p)
    return files


def _cmd_import_html(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    files = _collect_html_files(args.paths)
    if not files:
        print("HTML-файлы не найдены.")
        return 1
    if (args.event_id or args.fighter_id) and len(files) != 1:
        print("Параметры --event-id и --fighter-id можно использовать только с одним файлом.")
        return 1

    failures = 0
    conn = connect(path)
    try:
        for file in files:
            try:
                result = import_html_file(
                    conn,
                    file,
                    upcoming=args.upcoming,
                    event_id=args.event_id,
                    fighter_id=args.fighter_id,
                )
            except ImportProblem as exc:
                failures += 1
                print(f"[ОШИБКА] {file.name}: {exc}")
                continue
            except sqlite3.Error as exc:
                failures += 1
                logger.exception("Ошибка базы при импорте %s", file)
                print(f"[ОШИБКА] {file.name}: ошибка базы данных, изменения отменены ({exc})")
                continue
            print(f"[OK] {file.name} ({result.page_type}) -> {result.summary()}")
            for warning in result.warnings:
                print(f"     ! {warning}")
    finally:
        conn.close()
    return 1 if failures else 0


def _cmd_check_env(args: argparse.Namespace) -> int:
    return run_checks(deep=args.deep)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ufc", description="UFC Analytics & Fight Prediction")
    parser.add_argument("--version", action="version", version=f"ufc {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="подробный лог")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="создать базу данных и применить миграции")
    p_init.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_init.set_defaults(func=_cmd_init_db)

    p_info = sub.add_parser("db-info", help="показать сводку по базе данных")
    p_info.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_info.set_defaults(func=_cmd_db_info)

    p_imp = sub.add_parser(
        "import-html", help="импортировать сохранённые HTML-страницы UFCStats (файлы или папки)"
    )
    p_imp.add_argument("paths", nargs="+", help="файлы .html или папки с ними")
    p_imp.add_argument("--upcoming", action="store_true", help="страница списка ПРЕДСТОЯЩИХ турниров")
    p_imp.add_argument("--event-id", help="16-символьный идентификатор турнира (для страницы турнира)")
    p_imp.add_argument("--fighter-id", help="16-символьный идентификатор бойца (для страницы бойца)")
    p_imp.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_imp.set_defaults(func=_cmd_import_html)

    p_env = sub.add_parser("check-env", help="проверить Python, macOS и библиотеки")
    p_env.add_argument("--deep", action="store_true", help="мини-обучение моделей")
    p_env.set_defaults(func=_cmd_check_env)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
