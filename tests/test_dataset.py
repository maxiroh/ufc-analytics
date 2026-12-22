"""Тесты импорта CSV-набора. Наборы в тестах маленькие, выдуманные, но в настоящем формате."""

import contextlib
import csv
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.ingest.dataset import (
    FILES,
    DatasetError,
    import_dataset,
    method_of,
    weight_class_of,
    write_unresolved,
)
from ufc.ingest.parsers import parse_date

TODAY = date(2026, 12, 22)
HEADERS = {
    "events": "EVENT,URL,DATE,LOCATION",
    "results": "EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT,REFEREE,DETAILS,URL",
    "stats": "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,SIG.STR. %,TOTAL STR.,TD,TD %,SUB.ATT,REV.,CTRL,"
             "HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND",
    "tott": "FIGHTER,HEIGHT,WEIGHT,REACH,STANCE,DOB,URL",
    "names": "FIRST,LAST,NICKNAME,URL",
}
EV = "e" * 15 + "1"
F1 = "f" * 15 + "1"
ALPHA, BETA, TWIN1, TWIN2 = "a" * 16, "b" * 16, "c" * 16, "d" * 16


def url(kind, ident):
    return f"http://ufcstats.com/{kind}-details/{ident}"


def stat_row(rnd, fighter, sig="10 of 20", ctrl="1:00", bout="Alpha One vs. Beta Two"):
    return ["Test Night", bout, f"Round {rnd}", fighter, "0.0", sig, "50%", sig, "1 of 2", "50%",
            "0.0", "0.0", ctrl, sig, "0 of 0", "0 of 0", sig, "0 of 0", "0 of 0"]


def default_data():
    return {
        "events": [["Test Night", url("event", EV), "December 05, 2026", "Kyiv, Ukraine"]],
        # пробелы в хвостах - как в настоящих файлах
        "results": [["Test Night ", "Alpha One vs. Beta Two", "L/W", "UFC Lightweight Title Bout",
                     "Decision - Unanimous ", "2", "5:00", "3 Rnd (5-5-5)", "Ref", "x", url("fight", F1)]],
        "stats": [stat_row(1, "Alpha One"), stat_row(2, "Alpha One"),
                  stat_row(1, "Beta Two"), stat_row(2, "Beta Two")],
        "tott": [["Alpha One", "5' 11\"", "155 lbs.", "72\"", "Orthodox", "Jul 13, 1990", url("fighter", ALPHA)],
                 ["Beta Two", "--", "155 lbs.", "--", "", "--", url("fighter", BETA)]],
        "names": [["Alpha", "One", "The First", url("fighter", ALPHA)], ["Beta", "Two", "", url("fighter", BETA)]],
    }


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "set"
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        self.data = default_data()

    def write(self):
        self.folder.mkdir(exist_ok=True)
        for key, rows in self.data.items():
            with (self.folder / FILES[key]).open("w", encoding="utf-8", newline="") as handle:
                handle.write(HEADERS[key] + "\n")
                csv.writer(handle).writerows(rows)

    def run_import(self, **kw):
        self.write()
        return import_dataset(self.conn, self.folder, today=TODAY, **kw)

    def one(self, sql):
        return tuple(self.conn.execute(sql).fetchone())

    def count(self, table):
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def test_values_are_parsed(self):
        report = self.run_import()
        self.assertEqual((report.counts["fights_new"], report.counts["rounds_new"]), (1, 4))
        self.assertEqual(
            self.one("SELECT weight_class, is_title_bout, method, end_round, end_time_seconds, scheduled_rounds FROM fights"),
            ("Lightweight", 1, "U-DEC", 2, 300, 3),
        )
        outcomes = dict(self.conn.execute(
            "SELECT f.full_name, p.outcome FROM fight_participants p JOIN fighters f ON f.id = p.fighter_id").fetchall())
        self.assertEqual(outcomes, {"Alpha One": "loss", "Beta Two": "win"})
        self.assertEqual(
            self.one("SELECT height_cm, reach_cm, stance, date_of_birth, nickname FROM fighters WHERE full_name='Alpha One'"),
            (180.3, 182.9, "Orthodox", "1990-07-13", "The First"),
        )
        self.assertEqual(self.one("SELECT knockdowns, control_seconds, sig_str_att FROM round_stats LIMIT 1"), (0, 60, 20))
        self.assertEqual(self.one("SELECT value_num FROM metric_observations WHERE metric='stats_consistency'"), (1.0,))
        self.assertEqual(self.one("SELECT value_text FROM metric_observations WHERE metric='origin'"),
                         ("Greco1899/scrape_ufc_stats",))

    def test_dry_run_changes_nothing(self):
        report = self.run_import(dry_run=True)
        self.assertEqual(report.counts["fights_new"], 1)
        for table in ("events", "fighters", "fights", "round_stats", "raw_pages"):
            self.assertEqual(self.count(table), 0, table)
        self.assertEqual(self.count("sources"), 1)

    def test_reimport_adds_nothing(self):
        self.run_import()
        report = self.run_import()
        self.assertEqual((report.counts["fights_new"], report.counts["rounds_new"]), (0, 0))
        self.assertEqual(report.counts["rounds_match"], 4)
        self.assertEqual(report.conflicts, [])
        self.assertEqual((self.count("fights"), self.count("round_stats"), self.count("fighters")), (1, 4, 2))

    def test_existing_values_are_not_overwritten(self):
        self.run_import()
        self.data["results"][0][2] = "W/L"
        self.data["results"][0][4] = "Submission"
        self.data["stats"][0] = stat_row(1, "Alpha One", sig="11 of 20")
        report = self.run_import()
        self.assertEqual(self.one("SELECT method FROM fights"), ("U-DEC",))
        self.assertEqual(report.counts["rounds_differ"], 1)
        self.assertTrue(any("результат" in c for c in report.conflicts))
        self.assertTrue(any("method" in c for c in report.conflicts))
        self.assertEqual(self.one("SELECT MAX(sig_str_landed) FROM round_stats"), (10,))

    def test_same_profile_conflict_reported_once(self):
        self.conn.execute(
            "INSERT INTO fighters (source_id, source_fighter_id, full_name, date_of_birth) "
            "VALUES (1, ?, 'Alpha One', '1991-01-01')", (ALPHA,))
        self.conn.commit()
        second = list(self.data["results"][0])
        second[-1] = url("fight", "f" * 15 + "2")
        self.data["results"].append(second)
        report = self.run_import()
        self.assertEqual(report.counts["fights_new"], 2)
        self.assertEqual(len([c for c in report.conflicts if "date_of_birth" in c]), 1)

    def test_twins_are_skipped_until_user_decides(self):
        self.data["results"][0][1] = "Alpha One vs. Twin Name"
        self.data["stats"] = []
        for ident, dob in ((TWIN1, "Jan 01, 1990"), (TWIN2, "Feb 02, 1995")):
            self.data["tott"].append(["Twin Name", "--", "155 lbs.", "--", "", dob, url("fighter", ident)])
        report = self.run_import()
        self.assertEqual(report.counts["fights_skipped_names"], 1)
        self.assertEqual(self.count("fights"), 0)
        target = Path(self.tmp.name) / "unresolved_names.csv"
        write_unresolved(report, self.folder, target)
        with target.open(encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["NAME"] for r in rows}, {"Twin Name"})

        overrides = Path(self.tmp.name) / "name_overrides.csv"
        overrides.write_text(f"NAME,WEIGHTCLASS,URL\nTwin Name,Lightweight,{url('fighter', TWIN2)}\n", encoding="utf-8")
        report = self.run_import(overrides_path=overrides)
        self.assertEqual(report.counts["fights_new"], 1)
        self.assertEqual(self.one("SELECT COUNT(*) FROM fighters WHERE source_fighter_id = 'dddddddddddddddd'"), (1,))

    def test_old_format_and_long_time_not_corrupted(self):
        self.data["results"][0][6] = "12:34"
        self.data["results"][0][7] = "No Time Limit"
        report = self.run_import()
        self.assertEqual(report.counts["fights_stats_nonstandard"], 1)
        self.assertEqual(self.count("round_stats"), 0)
        self.assertEqual(self.one("SELECT end_time_seconds, scheduled_rounds FROM fights"), (None, None))

    def test_inconsistent_stats_are_flagged(self):
        self.data["stats"] = self.data["stats"][:3]  # у второго бойца нет второго раунда
        report = self.run_import()
        self.assertEqual(report.counts["fights_stats_flagged"], 1)
        self.assertEqual(self.one("SELECT value_num FROM metric_observations WHERE metric='stats_consistency'"), (0.0,))

    def test_upcoming_event_becomes_completed(self):
        self.conn.execute(
            "INSERT INTO events (source_id, source_event_id, name, event_date, status) "
            "VALUES (1, ?, 'Test Night', '2026-12-05', 'upcoming')", (EV,))
        self.conn.commit()
        self.run_import()
        self.assertEqual(self.one("SELECT status FROM events"), ("completed",))
        self.assertEqual(self.count("events"), 1)

    def test_broken_format_writes_nothing(self):
        self.write()
        (self.folder / FILES["stats"]).write_text("A,B\n1,2\n", encoding="utf-8")
        with self.assertRaises(DatasetError):
            import_dataset(self.conn, self.folder, today=TODAY)
        self.assertEqual(self.count("events"), 0)

    def test_cli(self):
        self.write()
        db = str(Path(self.tmp.name) / "t.db")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            main(["init-db", "--db", db])
            code_dry = main(["import-dataset", str(self.folder), "--dry-run", "--db", db])
            code = main(["import-dataset", str(self.folder), "--db", db])
        self.assertEqual((code_dry, code), (0, 0))
        self.assertIn("ПРОБНЫЙ ПРОГОН", out.getvalue())
        self.assertIn("Импорт завершён", out.getvalue())


class ValueTests(unittest.TestCase):
    def test_short_month_names(self):
        self.assertEqual(parse_date("Jul 13, 1978"), "1978-07-13")
        self.assertEqual(parse_date("Sept 01, 2000"), "2000-09-01")
        self.assertEqual(parse_date("December 05, 2026"), "2026-12-05")
        self.assertIsNone(parse_date("Juk 13, 1978"))

    def test_fighter_page_with_short_month_dob(self):
        fixture = Path(__file__).parent / "fixtures" / "fighter.html"
        if not fixture.exists():
            self.skipTest("нет fighter.html")
        from ufc.ingest.fighter_parser import parse_fighter_page

        page = parse_fighter_page(fixture.read_text(encoding="utf-8").replace("May 04, 1992", "Jul 04, 1992"))
        self.assertEqual(page.date_of_birth, "1992-07-04")

    def test_weight_class_and_method(self):
        self.assertEqual(weight_class_of("UFC Light Heavyweight Title Bout"), ("Light Heavyweight", True))
        self.assertEqual(weight_class_of("Women's Flyweight Bout"), ("Women's Flyweight", False))
        self.assertEqual(weight_class_of("UFC 1 Tournament Title Bout"), (None, True))
        self.assertEqual(method_of("TKO - Doctor's Stoppage "), "KO/TKO")


if __name__ == "__main__":
    unittest.main()
