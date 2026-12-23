"""Тесты профиля стиля и проверки стилистических признаков."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.features.pit import build_vectors, matchup_features
from ufc.features.records import load_fight_records
from ufc.style import NotEnoughStats, Ruler, format_style, labels, opponent_type, style_profile
from ufc.synthetic import SyntheticConfig, generate

try:
    import sklearn  # noqa: F401

    ML = True
except ImportError:
    ML = False

WRESTLER, STRIKER, ROOKIE = 1, 2, 9


def build_world(conn, strikers_later_wrestle=False):
    """Боец 1 - борец, боец 2 - ударник, 3..8 - средние. Все бои по 15 минут."""
    profile = {WRESTLER: (8, 600, 40), STRIKER: (0, 0, 120)}  # попытки тейкдаунов, контроль, удары
    for i in range(3, 9):
        profile[i] = (2, 100 + i, 60 + i)
    with conn:
        for i in list(profile) + [ROOKIE]:
            conn.execute("INSERT INTO fighters (id, source_id, source_fighter_id, full_name) VALUES (?, 1, ?, ?)",
                         (i, f"{i:016x}", f"Fighter {i}"))
        pairs = [(1, 3), (2, 4), (5, 6), (7, 8), (1, 4), (2, 3), (5, 7), (6, 8), (1, 5), (2, 6), (1, 7), (2, 8),
                 (1, 2), (1, 2)]
        for n, (a, b) in enumerate(pairs, start=1):
            day = f"20{10 + n:02d}-01-01"
            conn.execute("INSERT INTO events (id, source_id, source_event_id, name, event_date) VALUES (?, 1, ?, 'E', ?)",
                         (n, str(n), day))
            conn.execute("INSERT INTO fights (id, source_id, source_fight_id, event_id, end_round, end_time_seconds)"
                         " VALUES (?, 1, ?, ?, 3, 300)", (n, str(n), n))
            for slot, fighter in enumerate((a, b), start=1):
                conn.execute("INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) VALUES (?, ?, ?, ?)",
                             (n, fighter, slot, "win" if slot == 1 else "loss"))
                td, ctrl, strikes = profile[fighter]
                if strikers_later_wrestle and fighter == STRIKER and n == 14:
                    td, ctrl = 12, 700
                conn.execute(
                    "INSERT INTO round_stats (fight_id, fighter_id, round_number, knockdowns, sig_str_landed,"
                    " sig_str_att, td_landed, td_att, sub_att, control_seconds, head_att, leg_att, distance_att,"
                    " clinch_att, ground_att) VALUES (?, ?, 1, 0, ?, ?, 0, ?, 0, ?, ?, ?, ?, 0, 0)",
                    (n, fighter, strikes // 2, strikes, td, min(ctrl, 300), strikes - strikes // 4, strikes // 4,
                     strikes))


class StyleTests(unittest.TestCase):
    def setUp(self):
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)

    def test_wrestler_and_striker_are_told_apart(self):
        build_world(self.conn)
        wrestler = style_profile(self.conn, WRESTLER, "2030-01-01")
        striker = style_profile(self.conn, STRIKER, "2030-01-01")
        self.assertGreater(wrestler.scores["wrestling"], 75)
        self.assertLess(striker.scores["wrestling"], 25)
        self.assertGreater(striker.scores["volume"], 75)
        self.assertTrue(any("Борец" in l for l in wrestler.labels))
        self.assertTrue(any("Высокий темп" in l for l in striker.labels))
        self.assertIn("против ударников", wrestler.versus)
        self.assertEqual(wrestler.versus["против ударников"], [2, 0])
        text = format_style("Fighter 1", "2030-01-01", wrestler)
        self.assertIn("Выборки по одному бойцу малы", text)

    def test_only_past_fights_are_used(self):
        build_world(self.conn)
        before = style_profile(self.conn, WRESTLER, "2020-01-01")
        with self.conn:
            self.conn.execute("UPDATE round_stats SET td_att = 0, control_seconds = 0 WHERE fight_id IN "
                              "(SELECT f.id FROM fights f JOIN events e ON e.id = f.event_id "
                              "WHERE e.event_date >= '2020-01-01')")
        after = style_profile(self.conn, WRESTLER, "2020-01-01")
        self.assertEqual((before.scores, before.versus), (after.scores, after.versus))

    def test_style_change_is_reported(self):
        build_world(self.conn, strikers_later_wrestle=True)
        profile = style_profile(self.conn, STRIKER, "2030-01-01")
        self.assertTrue(any(title.startswith("Борьба") and recent > career for title, career, recent in profile.changes),
                        profile.changes)

    def test_not_enough_data(self):
        build_world(self.conn)
        with self.assertRaises(NotEnoughStats):
            style_profile(self.conn, ROOKIE, "2030-01-01")

    def test_percentiles_and_labels(self):
        ruler = Ruler([{"volume": v} for v in (1.0, 2.0, 3.0, 4.0)])
        self.assertEqual(ruler.percentile("volume", 0.5), 0)
        self.assertEqual(ruler.percentile("volume", 2.0), 37.5)
        self.assertEqual(ruler.percentile("volume", 9.0), 100)
        self.assertIsNone(ruler.percentile("volume", None))
        self.assertEqual(labels({}), ["Без ярко выраженных акцентов"])
        self.assertEqual([opponent_type(v) for v in (None, 80, 20, 50)],
                         ["мало данных о сопернике", "против борцов", "против ударников", "против смешанных"])


class MatchupTests(unittest.TestCase):
    def test_features_flip_sign_when_fighters_swap(self):
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        build_world(conn)
        records, _ = load_fight_records(conn, "ufcstats")
        vectors = build_vectors(conn, records)
        last = records[-1].fight_id
        direct = matchup_features(vectors, last)
        swapped = matchup_features({last: vectors[last][::-1]}, last)
        for x, y in zip(direct, swapped):
            self.assertAlmostEqual(x, -y)
        self.assertNotEqual(direct, [0.0] * 5)

    @unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
    def test_experiment_report(self):
        from ufc.models.train import format_matchup_report, test_matchup

        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        generate(conn, SyntheticConfig(events=80), seed=2)
        report = test_matchup(conn, "synthetic", settings=(0.01,))
        self.assertEqual(report.base.n, report.extended.n)
        # в искусственном мире стилей нет: улучшения быть не должно
        self.assertGreaterEqual(report.difference[2], 0)
        self.assertIn("Стилистические признаки", format_matchup_report(report))


class CliStyleTests(unittest.TestCase):
    @unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
    def test_style_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            conn = connect(db)
            apply_migrations(conn)
            build_world(conn)
            conn.close()
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["style", "Fighter", "1", "--db", db]), 0)
                self.assertEqual(main(["style", "Fighter", "9", "--db", db]), 1)
            self.assertIn("Стиль: Fighter 1", out.getvalue())


if __name__ == "__main__":
    unittest.main()
