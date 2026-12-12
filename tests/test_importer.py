"""Тесты импорта в базу: дубликаты, повторный импорт, защита данных, транзакции."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.ingest.importer import ImportProblem, import_event_detail, import_events_list, import_html_file

FIXTURES = Path(__file__).parent / "fixtures"
LIST_FILE = FIXTURES / "events_completed.html"
DETAIL_FILE = FIXTURES / "event_detail.html"


def need_fixtures():
    if not (LIST_FILE.exists() and DETAIL_FILE.exists()):
        raise unittest.SkipTest("Нет файлов в tests/fixtures/")


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


class ImporterTests(unittest.TestCase):
    def setUp(self):
        need_fixtures()
        self.tmp = tempfile.TemporaryDirectory()
        self.raw = Path(self.tmp.name) / "raw"
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)

    def tearDown(self):
        self.tmp.cleanup()

    def import_both(self):
        r1 = import_events_list(self.conn, LIST_FILE, raw_dir=self.raw)
        r2 = import_event_detail(self.conn, DETAIL_FILE, raw_dir=self.raw)
        return r1, r2

    def test_first_import_counts(self):
        r1, r2 = self.import_both()
        self.assertEqual(r1.counts["events"]["inserted"], 25)
        self.assertEqual(count(self.conn, "events"), 25)
        self.assertEqual(count(self.conn, "fights"), 14)
        self.assertEqual(count(self.conn, "fighters"), 28)
        self.assertEqual(count(self.conn, "fight_participants"), 28)
        self.assertEqual(r2.counts["fights"]["inserted"], 14)

    def test_detail_attached_to_correct_event(self):
        self.import_both()
        row = self.conn.execute(
            "SELECT e.source_event_id FROM fights f JOIN events e ON e.id = f.event_id "
            "WHERE f.source_fight_id = '87d213d3fe0bfe05'"
        ).fetchone()
        self.assertEqual(row[0], "a1bf037613180253")

    def test_statuses(self):
        self.import_both()
        up = self.conn.execute("SELECT COUNT(*) FROM events WHERE status='upcoming'").fetchone()[0]
        self.assertEqual(up, 1)

    def test_reimport_creates_no_duplicates(self):
        self.import_both()
        r1, r2 = self.import_both()
        for table, expected in (("events", 25), ("fights", 14), ("fighters", 28), ("fight_participants", 28)):
            self.assertEqual(count(self.conn, table), expected, table)
        self.assertEqual(r1.counts["events"]["unchanged"], 25)
        self.assertEqual(r2.counts["fights"]["unchanged"], 14)
        self.assertEqual(r2.counts["fighters"]["unchanged"], 28)
        self.assertEqual(r2.counts["participants"]["unchanged"], 14)

    def test_raw_cache_and_log(self):
        self.import_both()
        self.import_both()  # повтор не должен плодить копии
        files = list(self.raw.rglob("*.html"))
        self.assertEqual(len(files), 2)
        self.assertEqual(count(self.conn, "raw_pages"), 2)

    def test_detail_before_list_is_clear_error(self):
        with self.assertRaises(ImportProblem) as ctx:
            import_event_detail(self.conn, DETAIL_FILE, raw_dir=self.raw)
        self.assertIn("списка турниров", str(ctx.exception))
        self.assertEqual(count(self.conn, "fights"), 0)

    def test_detail_with_explicit_event_id_without_list(self):
        import_event_detail(self.conn, DETAIL_FILE, event_id="a1bf037613180253", raw_dir=self.raw)
        self.assertEqual(count(self.conn, "events"), 1)
        self.assertEqual(count(self.conn, "fights"), 14)

    def test_bad_event_id_rejected(self):
        with self.assertRaises(ImportProblem):
            import_event_detail(self.conn, DETAIL_FILE, event_id="не-идентификатор", raw_dir=self.raw)

    def test_completed_event_not_downgraded_to_upcoming(self):
        self.import_both()
        # Старый список снова показывает этот турнир как предстоящий.
        import_events_list(self.conn, LIST_FILE, upcoming=True, raw_dir=self.raw)
        completed = self.conn.execute(
            "SELECT status FROM events WHERE source_event_id='a1bf037613180253'"
        ).fetchone()[0]
        self.assertEqual(completed, "completed")

    def test_null_does_not_erase_known_values(self):
        self.import_both()
        self.conn.execute("UPDATE events SET location='Custom place' WHERE source_event_id='fa2fca260beeb9c0'")
        # повторный импорт списка перезапишет место реальным значением со страницы, а не пустым
        import_events_list(self.conn, LIST_FILE, raw_dir=self.raw)
        loc = self.conn.execute(
            "SELECT location FROM events WHERE source_event_id='fa2fca260beeb9c0'"
        ).fetchone()[0]
        self.assertEqual(loc, "Las Vegas, Nevada, USA")

    def test_slot_swap_keeps_round_stats(self):
        self.import_both()
        fight_id, f1, f2 = self.conn.execute(
            "SELECT p1.fight_id, p1.fighter_id, p2.fighter_id FROM fight_participants p1 "
            "JOIN fight_participants p2 ON p1.fight_id = p2.fight_id AND p1.slot = 1 AND p2.slot = 2 "
            "JOIN fights f ON f.id = p1.fight_id WHERE f.source_fight_id = '87d213d3fe0bfe05'"
        ).fetchone()
        # Статистика раунда уже есть (будущий Этап 3), а порядок слотов в базе «перепутан».
        self.conn.execute(
            "INSERT INTO round_stats (fight_id, fighter_id, round_number, sig_str_landed, sig_str_att) "
            "VALUES (?, ?, 1, 10, 20)",
            (fight_id, f1),
        )
        self.conn.execute("PRAGMA defer_foreign_keys = ON")
        self.conn.execute("DELETE FROM fight_participants WHERE fight_id = ?", (fight_id,))
        self.conn.execute("INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (?, ?, 1)", (fight_id, f2))
        self.conn.execute("INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (?, ?, 2)", (fight_id, f1))
        self.conn.commit()

        result = import_event_detail(self.conn, DETAIL_FILE, raw_dir=self.raw)
        self.assertGreaterEqual(result.counts["participants"]["updated"], 1)
        slots = dict(
            self.conn.execute(
                "SELECT fighter_id, slot FROM fight_participants WHERE fight_id = ?", (fight_id,)
            ).fetchall()
        )
        self.assertEqual(slots[f1], 1)
        self.assertEqual(slots[f2], 2)
        self.assertEqual(count(self.conn, "round_stats"), 1)

    def test_changed_fighters_not_silently_replaced(self):
        self.import_both()
        fight_id = self.conn.execute(
            "SELECT id FROM fights WHERE source_fight_id = '87d213d3fe0bfe05'"
        ).fetchone()[0]
        intruder = self.conn.execute(
            "INSERT INTO fighters (source_id, source_fighter_id, full_name) VALUES (1, 'ffffffffffffffff', 'Intruder')"
        ).lastrowid
        self.conn.execute(
            "UPDATE fight_participants SET fighter_id = ? WHERE fight_id = ? AND slot = 2", (intruder, fight_id)
        )
        self.conn.commit()
        result = import_event_detail(self.conn, DETAIL_FILE, raw_dir=self.raw)
        self.assertEqual(result.counts["participants"]["skipped"], 1)
        self.assertTrue(any("ручная проверка" in w for w in result.warnings))
        still = self.conn.execute(
            "SELECT fighter_id FROM fight_participants WHERE fight_id = ? AND slot = 2", (fight_id,)
        ).fetchone()[0]
        self.assertEqual(still, intruder)

    def test_failed_import_rolls_back_everything(self):
        import_events_list(self.conn, LIST_FILE, raw_dir=self.raw)
        # Ломаем базу так, чтобы вставка боя упала на середине страницы.
        self.conn.execute("CREATE TRIGGER boom BEFORE INSERT ON fights BEGIN SELECT RAISE(ABORT, 'boom'); END")
        import sqlite3

        with self.assertRaises(sqlite3.Error):
            import_event_detail(self.conn, DETAIL_FILE, raw_dir=self.raw)
        self.assertEqual(count(self.conn, "fights"), 0)
        self.assertEqual(count(self.conn, "fighters"), 0)

    def test_challenge_page_rejected(self):
        bad = Path(self.tmp.name) / "challenge.html"
        bad.write_text("<html><title>Just a moment...</title><body>Checking your browser</body></html>", encoding="utf-8")
        with self.assertRaises(ImportProblem) as ctx:
            import_html_file(self.conn, bad, raw_dir=self.raw)
        self.assertIn("проверки браузера", str(ctx.exception))

    def test_missing_file(self):
        with self.assertRaises(ImportProblem):
            import_html_file(self.conn, Path(self.tmp.name) / "nope.html", raw_dir=self.raw)


class CliImportTests(unittest.TestCase):
    def test_cli_import_flow(self):
        need_fixtures()
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["init-db", "--db", db]), 0)
                # порядок файлов намеренно «неудобный»: сначала турнир, потом список в одной команде
                code = main(["import-html", str(DETAIL_FILE), str(LIST_FILE), "--db", db])
            out = buf.getvalue()
            self.assertEqual(code, 1)  # первый файл не импортирован: турнира ещё нет в базе
            self.assertIn("[ОШИБКА] event_detail.html", out)
            self.assertIn("[OK] events_completed.html", out)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = main(["import-html", str(DETAIL_FILE), "--db", db])
            self.assertEqual(code, 0)
            self.assertIn("[OK] event_detail.html", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
