"""Командная строка проекта.

Примеры:
    python -m ufc init-db
    python -m ufc db-info
    python -m ufc import-html data/inbox
    python -m ufc sync events --dry-run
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
from ufc.evaluation.walkforward import NotEnoughData, evaluate, format_report
from ufc.features.records import load_fight_records
from ufc.ingest.dataset import DatasetError, import_dataset, write_unresolved
from ufc.ingest.fetcher import PoliteFetcher
from ufc.ingest.importer import ImportProblem, import_html_file
from ufc.ingest.sync import TARGETS, plan_tasks, run_sync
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


def _cmd_evaluate(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    conn = connect(path)
    try:
        records, skipped = load_fight_records(conn, args.source)
    finally:
        conn.close()
    print(f"Загружено боёв: {len(records)}. Пропущено: без даты {skipped['no_date']}, без результата {skipped['no_outcome']}.")
    try:
        report = evaluate(records)
    except NotEnoughData as exc:
        print(exc)
        print("Загрузите больше турниров (python -m ufc sync event-pages) или проверьте механику: python -m ufc demo-synthetic")
        return 1
    print(format_report(report, f"Оценка Elo на данных {args.source}"))
    return 0


def _cmd_demo_synthetic(args: argparse.Namespace) -> int:
    from ufc.db import apply_migrations
    from ufc.synthetic import SOURCE, generate, oracle_for

    path = Path(args.db) if args.db else config.DATA_DIR / "synthetic.db"
    for suffix in ("", "-wal", "-shm"):
        Path(str(path) + suffix).unlink(missing_ok=True)
    conn = connect(path)
    try:
        apply_migrations(conn)
        truth = generate(conn, seed=args.seed)
        records, _ = load_fight_records(conn, SOURCE)
    finally:
        conn.close()
    print(f"Создана искусственная база: {path} (боёв: {len(records)}, зерно {args.seed}).")
    report = evaluate(records, oracle=oracle_for(records, truth))
    print(format_report(report, "Демонстрация на искусственных данных", synthetic=True))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    try:  # библиотеки машинного обучения нужны только этой команде
        from ufc.models.train import format_train_report, train_and_compare
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        print("Выполните: python -m pip install -r requirements-ml.txt")
        return 1
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    conn = connect(path)
    try:
        report = train_and_compare(conn, args.source, final=args.final, log=print)
    except NotEnoughData as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    print(format_train_report(report))
    return 0


def _cmd_train_method(args: argparse.Namespace) -> int:
    try:
        from ufc.models.method import evaluate_method, format_method_report
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        return 1
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}")
        return 1
    conn = connect(path)
    try:
        report = evaluate_method(conn, args.source, final=args.final)
    except NotEnoughData as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    print(format_method_report(report))
    return 0


def _cmd_style(args: argparse.Namespace) -> int:
    from datetime import date

    try:
        from ufc.predict import PredictError, find_fighter
        from ufc.style import NotEnoughStats, format_style, style_profile
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        return 1
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}")
        return 1
    try:
        as_of = date.fromisoformat(args.date).isoformat() if args.date else date.today().isoformat()
    except ValueError:
        print("Дата должна быть в формате ГГГГ-ММ-ДД.")
        return 1
    conn = connect(path)
    try:
        fighter = find_fighter(conn, " ".join(args.name), args.source)
        profile = style_profile(conn, fighter["id"], as_of)
    except (PredictError, NotEnoughStats) as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    print(format_style(fighter["full_name"], as_of, profile))
    return 0


def _cmd_matchup_test(args: argparse.Namespace) -> int:
    try:
        from ufc.models.train import format_matchup_report, test_matchup
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        return 1
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}")
        return 1
    conn = connect(path)
    try:
        report = test_matchup(conn, args.source)
    except NotEnoughData as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    print(format_matchup_report(report))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    try:
        from ufc.predict import PredictError, format_prediction, predict, save_prediction, split_matchup
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        print("Выполните: python -m pip install -r requirements-ml.txt")
        return 1
    from datetime import date

    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    today = date.today().isoformat()
    try:
        as_of = date.fromisoformat(args.date).isoformat() if args.date else today
    except ValueError:
        print("Дата должна быть в формате ГГГГ-ММ-ДД, например 2027-01-16.")
        return 1
    init_db(path)  # добавляет таблицу журнала, если её ещё нет
    conn = connect(path)
    try:
        query_a, query_b = split_matchup(args.matchup)
        result = predict(
            conn, query_a, query_b, as_of=as_of, today=today, source=args.source,
            rounds=args.rounds, weight_class=args.weight,
        )
        if as_of >= today and not args.no_save:
            save_prediction(conn, result, today)
    except (PredictError, NotEnoughData) as exc:
        print(exc)
        return 1
    finally:
        conn.close()
    print(format_prediction(result))
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    try:
        from ufc.predict import format_history, history
    except ImportError as exc:
        print(f"Не установлены библиотеки машинного обучения ({exc.name}).")
        return 1
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}")
        return 1
    init_db(path)
    conn = connect(path)
    try:
        print(format_history(history(conn)))
    finally:
        conn.close()
    return 0


_DATASET_LABELS = [
    ("events_new", "турниров добавлено"),
    ("fighters_new", "бойцов добавлено"),
    ("fights_new", "боёв добавлено"),
    ("fights_existing", "боёв уже было в базе"),
    ("rounds_new", "строк статистики раундов добавлено"),
    ("rounds_match", "строк раундов совпало с уже сохранёнными"),
    ("rounds_differ", "строк раундов отличается"),
    ("fights_stats_flagged", "боёв с расхождениями внутри статистики (помечены)"),
    ("fights_stats_nonstandard", "боёв со старым форматом раундов (статистика не записана)"),
    ("fights_skipped_names", "боёв пропущено из-за неоднозначных или неизвестных имён"),
    ("fights_skipped_no_event", "боёв пропущено: нет турнира"),
    ("fights_skipped_bad_row", "боёв пропущено: непонятная строка"),
    ("stat_rows_unmatched", "строк статистики не привязано к бою"),
    ("events_skipped", "строк турниров пропущено"),
]


def _cmd_import_dataset(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    folder = Path(args.folder).expanduser()
    overrides = folder.parent / "name_overrides.csv"
    conn = connect(path)
    try:
        report = import_dataset(conn, folder, overrides_path=overrides, dry_run=args.dry_run)
    except DatasetError as exc:
        print(f"[ОШИБКА] {exc}")
        return 1
    except sqlite3.Error as exc:
        logger.exception("Ошибка базы при импорте набора")
        print(f"[ОШИБКА] Ошибка базы данных, изменения отменены: {exc}")
        return 1
    finally:
        conn.close()

    print("ПРОБНЫЙ ПРОГОН: база не изменена." if report.dry_run else "Импорт завершён.")
    for key, label in _DATASET_LABELS:
        print(f"  {label:<60}{report.counts[key]:>7}")
    print(f"  {'расхождений с уже сохранёнными данными':<60}{len(report.conflicts):>7}")
    for text in report.conflicts[:10]:
        print(f"     ! {text}")
    if report.bad_rows:
        print("Примеры строк, которые не удалось разобрать:")
        for text in report.bad_rows[:5]:
            print(f"     ? {text}")
    if report.unresolved:
        target = folder.parent / "unresolved_names.csv"
        write_unresolved(report, folder, target)
        print(f"Неоднозначные имена с вариантами записаны в {target}")
    return 0


_DEFAULT_LIMITS = {"events": 1, "event-pages": 5, "fights": 20, "fighters": 20}


def _cmd_sync(args: argparse.Namespace) -> int:
    path = Path(args.db) if args.db else config.DB_PATH
    if not path.exists():
        print(f"Файл базы не найден: {path}\nСначала выполните: python -m ufc init-db")
        return 1
    limit = args.limit if args.limit is not None else _DEFAULT_LIMITS[args.target]
    if limit < 1:
        print("--limit должен быть не меньше 1.")
        return 1
    try:
        fetcher = PoliteFetcher(delay=args.delay)
    except ValueError as exc:
        print(exc)
        return 1

    conn = connect(path)
    try:
        if args.dry_run:
            tasks = plan_tasks(conn, args.target, limit, args.oldest_first)
            seconds = (len(tasks) + 1) * args.delay  # +1: файл robots.txt
            print(f"Пробный запуск: будет загружено страниц: {len(tasks)} (плюс robots.txt).")
            print(f"Ориентировочное время: не менее {seconds / 60:.1f} мин при паузе {args.delay:g} с.")
            for task in tasks[:5]:
                print(f"  {task.label}")
            if len(tasks) > 5:
                print(f"  ... и ещё {len(tasks) - 5}")
            print("Ничего не загружено. Уберите --dry-run, чтобы начать.")
            return 0

        print(f"Загрузка: {args.target}, не более {limit}, пауза {args.delay:g} с. Остановить: Ctrl+C.")
        report = run_sync(
            conn,
            args.target,
            fetcher,
            limit=limit,
            oldest_first=args.oldest_first,
            force=args.force,
        )
    finally:
        conn.close()

    print(
        f"\nИтог: запланировано {report.planned}, импортировано {report.imported}, "
        f"нет на сайте {report.missing}, пропущено по robots.txt {report.skipped_robots}, "
        f"сбоев {report.failed}, сетевых запросов {report.requests}."
    )
    if report.stopped_reason:
        print(f"Остановлено: {report.stopped_reason}")
    return 1 if (report.stopped_reason or report.failed) else 0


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

    p_sync = sub.add_parser(
        "sync",
        help="аккуратно загрузить страницы UFCStats порциями и импортировать (events, event-pages, fights, fighters)",
    )
    p_sync.add_argument("target", choices=TARGETS, help="что загружать (порядок: events, event-pages, fights, fighters)")
    p_sync.add_argument("--limit", type=int, help="сколько страниц за запуск (по умолчанию 1/5/20/20)")
    p_sync.add_argument(
        "--delay",
        type=float,
        default=config.MIN_DELAY_SECONDS,
        help=f"пауза между запросами, секунд (не меньше {config.MIN_DELAY_SECONDS:g})",
    )
    p_sync.add_argument("--oldest-first", action="store_true", help="начинать со старых турниров")
    p_sync.add_argument("--dry-run", action="store_true", help="только показать план, ничего не загружать")
    p_sync.add_argument("--force", action="store_true", help="для events: загрузить список, даже если он свежий")
    p_sync.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_sync.set_defaults(func=_cmd_sync)

    p_eval = sub.add_parser("evaluate", help="честная оценка рейтинга Elo на данных из базы (по времени)")
    p_eval.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе (по умолчанию ufcstats)")
    p_eval.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_demo = sub.add_parser("demo-synthetic", help="проверка механики на искусственных данных с известной силой бойцов")
    p_demo.add_argument("--seed", type=int, default=1, help="зерно генератора (по умолчанию 1)")
    p_demo.add_argument("--db", help="файл искусственной базы (по умолчанию data/synthetic.db)")
    p_demo.set_defaults(func=_cmd_demo_synthetic)

    p_data = sub.add_parser("import-dataset", help="импортировать CSV-набор Greco1899/scrape_ufc_stats из папки")
    p_data.add_argument("folder", help="папка с файлами ufc_*.csv")
    p_data.add_argument("--dry-run", action="store_true", help="всё проверить и посчитать, но базу не менять")
    p_data.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_data.set_defaults(func=_cmd_import_dataset)

    p_train = sub.add_parser("train", help="обучить и сравнить модели (логрегрессия, лес, бустинг) с Elo")
    p_train.add_argument("--final", action="store_true", help="показать также результат на тестовых боях")
    p_train.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе (по умолчанию ufcstats)")
    p_train.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_train.set_defaults(func=_cmd_train)

    p_pred = sub.add_parser("predict", help="прогноз боя: predict Имя Фамилия vs Имя Фамилия")
    p_pred.add_argument("matchup", nargs="+", help="два имени через vs")
    p_pred.add_argument("--date", help="дата боя ГГГГ-ММ-ДД (по умолчанию сегодня)")
    p_pred.add_argument("--rounds", type=int, choices=(3, 5), default=3, help="длина боя (главные и титульные: 5)")
    p_pred.add_argument("--weight", help='весовая категория, например "Welterweight"')
    p_pred.add_argument("--no-save", action="store_true", help="не записывать прогноз в журнал")
    p_pred.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе")
    p_pred.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_pred.set_defaults(func=_cmd_predict)

    p_hist = sub.add_parser("history", help="журнал прогнозов и фактические исходы")
    p_hist.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_hist.set_defaults(func=_cmd_history)

    p_method = sub.add_parser("train-method", help="проверить модель способа победы")
    p_method.add_argument("--final", action="store_true", help="показать результат на тестовых боях")
    p_method.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе")
    p_method.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_method.set_defaults(func=_cmd_train_method)

    p_style = sub.add_parser("style", help="профиль стиля бойца по статистике")
    p_style.add_argument("name", nargs="+", help="имя бойца")
    p_style.add_argument("--date", help="на какую дату (по умолчанию сегодня)")
    p_style.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе")
    p_style.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_style.set_defaults(func=_cmd_style)

    p_match = sub.add_parser("matchup-test", help="проверить, помогают ли стилистические взаимодействия прогнозу")
    p_match.add_argument("--source", default=config.SOURCE_UFCSTATS, help="источник в базе")
    p_match.add_argument("--db", help="путь к файлу базы (по умолчанию data/ufc.db)")
    p_match.set_defaults(func=_cmd_matchup_test)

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
