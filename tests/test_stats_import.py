"""Тесты импорта страниц боёв и бойцов (Этап 3)."""

import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.ingest.importer import (
    ImportProblem,
    import_event_detail,
    import_events_list,
    import_fight_detail,
    import_fighter_page,
    import_html_file,
)

FIXTURES = Path(__file__).parent / "fixtures"
NEEDED = ("events_completed", "event_detail", "fight_5round_dec", "fight_ko", "fight_sub", "fighter")


def fx(name: str) -> Path:
    return FIXTURES / f"{name}.html"


def count(conn, table):
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


class StatsImportTests(unittest.TestCase):
    def setUp(self):
        for n in NEEDED:
            if not fx(n).exists():
                raise unittest.SkipTest(f"Нет файла {fx(n)}")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = Path(self.tmp.name) / "raw"
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        import_events_list(self.conn, fx("events_completed"), raw_dir=self.raw)
        import_event_detail(self.conn, fx("event_detail"), raw_dir=self.raw)

    def write_variant(self, name, transform):
        text = fx(name).read_text(encoding="utf-8")
        out = Path(self.tmp.name) / f"{name}_variant.html"
        out.write_text(transform(text), encoding="utf-8")
        return out

    def fight_db_id(self, source_fight_id):
        return self.conn.execute(
            "SELECT id FROM fights WHERE source_fight_id = ?", (source_fight_id,)
        ).fetchone()[0]

    # ---- обычный сценарий ----
    def test_import_three_fights(self):
        for name, expected in (("fight_5round_dec", 10), ("fight_ko", 8), ("fight_sub", 2)):
            result = import_fight_detail(self.conn, fx(name), raw_dir=self.raw)
            self.assertEqual(result.counts["round_stats"]["inserted"], expected)
            self.assertEqual(result.warnings, [])
        self.assertEqual(count(self.conn, "round_stats"), 20)

    def test_fight_card_enriched(self):
        import_fight_detail(self.conn, fx("fight_5round_dec"), raw_dir=self.raw)
        import_fight_detail(self.conn, fx("fight_sub"), raw_dir=self.raw)
        row = self.conn.execute(
            "SELECT scheduled_rounds, referee, method FROM fights WHERE source_fight_id='87d213d3fe0bfe05'"
        ).fetchone()
        self.assertEqual(tuple(row), (5, "Marc Goddard", "U-DEC"))  # метод со страницы турнира не затёрт
        row = self.conn.execute(
            "SELECT scheduled_rounds, referee FROM fights WHERE source_fight_id='c9ebf0a49e7c2d75'"
        ).fetchone()
        self.assertEqual(tuple(row), (3, "Aaron Wallace"))

    def test_values_attached_to_right_fighters_despite_order(self):
        import_fight_detail(self.conn, fx("fight_5round_dec"), raw_dir=self.raw)
        row = self.conn.execute(
            "SELECT r.sig_str_landed, r.td_landed, r.control_seconds FROM round_stats r "
            "JOIN fighters f ON f.id = r.fighter_id "
            "WHERE f.full_name = 'Roman Kopylov' AND r.round_number = 5"
        ).fetchone()
        self.assertEqual(tuple(row), (15, 3, 67))
        row = self.conn.execute(
            "SELECT r.sig_str_landed FROM round_stats r JOIN fighters f ON f.id = r.fighter_id "
            "WHERE f.full_name = 'Israel Adesanya' AND r.round_number = 5"
        ).fetchone()
        self.assertEqual(row[0], 18)

    def test_totals_in_db_match_event_page(self):
        for name in ("fight_5round_dec", "fight_ko", "fight_sub"):
            import_fight_detail(self.conn, fx(name), raw_dir=self.raw)
        # значимые удары за бой по данным базы = значения со страницы турнира (76 и 114)
        rows = dict(
            self.conn.execute(
                "SELECT f.full_name, SUM(r.sig_str_landed) FROM round_stats r "
                "JOIN fighters f ON f.id = r.fighter_id GROUP BY f.id"
            ).fetchall()
        )
        self.assertEqual(rows["Roman Kopylov"], 76)
        self.assertEqual(rows["Israel Adesanya"], 114)
        self.assertEqual(rows["Ian Machado Garry"], 50)

    def test_consistency_observation_recorded(self):
        import_fight_detail(self.conn, fx("fight_ko"), raw_dir=self.raw)
        row = self.conn.execute(
            "SELECT value_num, value_text, kind, n_obs, raw_page_id FROM metric_observations "
            "WHERE metric='stats_consistency'"
        ).fetchone()
        self.assertEqual((row["value_num"], row["value_text"], row["kind"], row["n_obs"]), (1.0, "ok", "derived", 8))
        self.assertIsNotNone(row["raw_page_id"])

    def test_reimport_unchanged_and_no_duplicates(self):
        import_fight_detail(self.conn, fx("fight_ko"), raw_dir=self.raw)
        result = import_fight_detail(self.conn, fx("fight_ko"), raw_dir=self.raw)
        self.assertEqual(result.counts["round_stats"]["unchanged"], 8)
        self.assertEqual(count(self.conn, "round_stats"), 8)
        self.assertEqual(count(self.conn, "metric_observations"), 1)

    def test_changed_source_values_replace_rows(self):
        import_fight_detail(self.conn, fx("fight_ko"), raw_dir=self.raw)
        variant = self.write_variant("fight_ko", lambda t: t.replace("0:16", "0:17", 1))
        result = import_fight_detail(self.conn, variant, raw_dir=self.raw)
        self.assertEqual(result.counts["round_stats"]["updated"], 8)
        seconds = self.conn.execute(
            "SELECT r.control_seconds FROM round_stats r JOIN fighters f ON f.id = r.fighter_id "
            "WHERE f.full_name = 'Ian Machado Garry' AND r.round_number = 4"
        ).fetchone()[0]
        self.assertEqual(seconds, 17)
        self.assertEqual(count(self.conn, "round_stats"), 8)

    # ---- защитные случаи ----
    def test_fight_before_event_page_is_clear_error(self):
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        with self.assertRaises(ImportProblem) as ctx:
            import_fight_detail(conn, fx("fight_ko"), raw_dir=self.raw)
        self.assertIn("страницу турнира", str(ctx.exception))

    def test_inconsistent_stats_imported_but_flagged(self):
        variant = self.write_variant("fight_ko", lambda t: t.replace("50 of 91", "51 of 91", 1))
        result = import_fight_detail(self.conn, variant, raw_dir=self.raw)
        self.assertTrue(any("Проверка согласованности" in w for w in result.warnings))
        self.assertEqual(count(self.conn, "round_stats"), 8)
        row = self.conn.execute("SELECT value_num, value_text FROM metric_observations").fetchone()
        self.assertEqual(row["value_num"], 0.0)
        self.assertIn("sig_str_landed", row["value_text"])

    def test_nonstandard_round_format_skipped_not_corrupted(self):
        variant = self.write_variant("fight_sub", lambda t: t.replace("3 Rnd (5-5-5)", "1 Rnd + OT (12-3)"))
        result = import_fight_detail(self.conn, variant, raw_dir=self.raw)
        self.assertEqual(count(self.conn, "round_stats"), 0)
        self.assertTrue(any("Нестандартный формат" in w for w in result.warnings))

    def test_result_mismatch_warns_and_keeps_database_value(self):
        # В базе победитель Кополов (win). Страница боя «утверждает» обратное: переставляем метки W/L.
        def swap(t):
            return t.replace(">L</i>", ">TMP</i>").replace(">W</i>", ">L</i>").replace(">TMP</i>", ">W</i>")

        variant = self.write_variant("fight_5round_dec", swap)
        result = import_fight_detail(self.conn, variant, raw_dir=self.raw)
        self.assertTrue(any("отличается от сохранённого" in w for w in result.warnings))
        outcome = self.conn.execute(
            "SELECT p.outcome FROM fight_participants p JOIN fighters f ON f.id = p.fighter_id "
            "WHERE f.full_name = 'Roman Kopylov'"
        ).fetchone()[0]
        self.assertEqual(outcome, "win")

    def test_failed_write_rolls_back(self):
        self.conn.execute("CREATE TRIGGER boom BEFORE INSERT ON round_stats BEGIN SELECT RAISE(ABORT, 'boom'); END")
        with self.assertRaises(sqlite3.Error):
            import_fight_detail(self.conn, fx("fight_ko"), raw_dir=self.raw)
        self.assertEqual(count(self.conn, "round_stats"), 0)
        self.assertEqual(count(self.conn, "metric_observations"), 0)
        referee = self.conn.execute(
            "SELECT referee FROM fights WHERE source_fight_id='31241b65fa0fe5a4'"
        ).fetchone()[0]
        self.assertIsNone(referee)  # даже дополнение карточки откатилось

    # ---- страница бойца ----
    def test_fighter_profile_import(self):
        result = import_fighter_page(self.conn, fx("fighter"), raw_dir=self.raw)
        self.assertEqual(result.counts["fighter_profiles"]["updated"], 1)
        row = self.conn.execute(
            "SELECT height_cm, weight_lbs, reach_cm, stance, date_of_birth FROM fighters "
            "WHERE source_fighter_id = '9d83f6da776ff7d6'"
        ).fetchone()
        self.assertEqual(tuple(row), (182.9, 185.0, 190.5, "Southpaw", "1992-05-04"))
        again = import_fighter_page(self.conn, fx("fighter"), raw_dir=self.raw)
        self.assertEqual(again.counts["fighter_profiles"]["unchanged"], 1)

    def test_fighter_not_in_database(self):
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        with self.assertRaises(ImportProblem) as ctx:
            import_fighter_page(conn, fx("fighter"), raw_dir=self.raw)
        self.assertIn("не найден в базе", str(ctx.exception))

    def test_fighter_id_cannot_be_determined(self):
        def strip_history(t):
            return t.replace("/fighter-details/", "/x/")

        variant = self.write_variant("fighter", strip_history)
        with self.assertRaises(ImportProblem) as ctx:
            import_fighter_page(self.conn, variant, raw_dir=self.raw)
        self.assertIn("--fighter-id", str(ctx.exception))
        result = import_fighter_page(self.conn, variant, fighter_id="9d83f6da776ff7d6", raw_dir=self.raw)
        self.assertEqual(result.counts["fighter_profiles"]["updated"], 1)

    def test_null_profile_does_not_erase_known_values(self):
        import_fighter_page(self.conn, fx("fighter"), raw_dir=self.raw)
        variant = self.write_variant("fighter", lambda t: t.replace("75&quot;", "--"))
        import_fighter_page(self.conn, variant, raw_dir=self.raw)
        reach = self.conn.execute(
            "SELECT reach_cm FROM fighters WHERE source_fighter_id = '9d83f6da776ff7d6'"
        ).fetchone()[0]
        self.assertEqual(reach, 190.5)

    # ---- диспетчер и CLI ----
    def test_dispatcher_routes_all_types(self):
        kinds = {}
        for name in ("fight_sub", "fighter"):
            kinds[name] = import_html_file(self.conn, fx(name), raw_dir=self.raw).page_type
        self.assertEqual(kinds, {"fight_sub": "fight_detail", "fighter": "fighter_detail"})


class CliStage3Tests(unittest.TestCase):
    def test_full_flow_through_cli(self):
        for n in NEEDED:
            if not fx(n).exists():
                raise unittest.SkipTest(f"Нет файла {fx(n)}")
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(main(["init-db", "--db", db]), 0)
                code = main(
                    ["import-html", *(str(fx(n)) for n in NEEDED), "--db", db]
                )
            out = buf.getvalue()
            self.assertEqual(code, 0, out)
            self.assertIn("round_stats: +10 новых", out)
            self.assertIn("fighter_profiles: +0 новых, 1 обновлено", out)
            conn = connect(db)
            try:
                self.assertEqual(count(conn, "round_stats"), 20)
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
