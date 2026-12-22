"""Тесты Этапа 5: признаки «на дату боя» и честное сравнение моделей."""

import contextlib
import io
import random
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.features.pit import FEATURE_NAMES, build_features
from ufc.features.records import load_fight_records
from ufc.ratings.elo import run_elo
from ufc.synthetic import SyntheticConfig, generate

try:
    import numpy as np
    import sklearn  # noqa: F401

    ML = True
except ImportError:
    ML = False


def add_random_stats(conn, seed=3):
    """Добавляет искусственным боям случайную статистику раундов, чтобы проверить признаки из неё."""
    rng = random.Random(seed)
    with conn:
        conn.execute("UPDATE fights SET end_round = 1, end_time_seconds = 300")
        for fight_id, fighter_id in conn.execute("SELECT fight_id, fighter_id FROM fight_participants").fetchall():
            landed = rng.randint(1, 30)
            td = rng.randint(0, 3)
            conn.execute(
                "INSERT INTO round_stats (fight_id, fighter_id, round_number, knockdowns, sig_str_landed, sig_str_att,"
                " td_landed, td_att, sub_att, control_seconds) VALUES (?, ?, 1, ?, ?, ?, ?, ?, ?, ?)",
                (fight_id, fighter_id, rng.randint(0, 1), landed, landed + rng.randint(0, 30), td,
                 td + rng.randint(0, 3), rng.randint(0, 1), rng.randint(0, 150)),
            )


def ratings_of(records):
    return {p.record.fight_id: (p.rating_a, p.rating_b) for p in run_elo(records, k=40)[0]}


def features_of(conn, records):
    return build_features(conn, records, ratings_of(records))


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        generate(self.conn, SyntheticConfig(events=60), seed=4)
        add_random_stats(self.conn)
        self.records, _ = load_fight_records(self.conn, "synthetic")
        self.full = features_of(self.conn, self.records)

    def test_vector_shape(self):
        self.assertTrue(all(len(v) == len(FEATURE_NAMES) for v in self.full.values()))

    def test_future_fights_do_not_change_past_features(self):
        for cut in (40, 250, 500):
            part = features_of(self.conn, self.records[:cut])
            for fight_id, vector in part.items():
                self.assertEqual(vector, self.full[fight_id])

    def test_future_stats_and_results_do_not_change_past_features(self):
        cut_date = self.records[300].date
        later = [r for r in self.records if r.date > cut_date]
        with self.conn:
            for r in later:
                self.conn.execute("UPDATE round_stats SET sig_str_landed = 0, control_seconds = 299 WHERE fight_id = ?",
                                  (r.fight_id,))
        flipped = [replace(r, result={"a": "b", "b": "a"}.get(r.result, r.result)) if r.date > cut_date else r
                   for r in self.records]
        other = features_of(self.conn, flipped)
        for r in self.records:
            if r.date <= cut_date and r.fight_id in self.full:
                self.assertEqual(other[r.fight_id], self.full[r.fight_id])

    def test_same_day_order_does_not_matter(self):
        self.assertEqual(features_of(self.conn, list(reversed(self.records))), self.full)

    def test_swapping_fighters_negates_features(self):
        swapped = [
            replace(r, a_id=r.b_id, b_id=r.a_id, result={"a": "b", "b": "a"}.get(r.result, r.result))
            for r in self.records
        ]
        other = features_of(self.conn, swapped)
        for fight_id, vector in self.full.items():
            for x, y in zip(vector, other[fight_id]):
                self.assertAlmostEqual(x, -y, places=9)

    def test_debut_values_and_missing_profile(self):
        first_day = self.records[0].date
        for r in self.records:
            if r.date == first_day and r.fight_id in self.full:
                # в первый день истории все бойцы дебютанты и без профиля: все разности равны нулю
                self.assertEqual(self.full[r.fight_id], [0.0] * len(FEATURE_NAMES))

    def test_hand_checked_values(self):
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        with conn:
            for i, dob in ((1, "1990-01-01"), (2, "2000-01-01"), (3, None)):
                conn.execute("INSERT INTO fighters (id, source_id, source_fighter_id, full_name, date_of_birth) "
                             "VALUES (?, 1, ?, ?, ?)", (i, str(i), str(i), dob))
        from ufc.features.records import FightRecord

        records = [
            FightRecord(1, "x", "2020-01-01", 1, 3, "1", "3", "a"),
            FightRecord(2, "y", "2021-01-01", 1, 2, "1", "2", "a"),
        ]
        vector = dict(zip(FEATURE_NAMES, features_of(conn, records)[2]))
        self.assertAlmostEqual(vector["win_rate"], 2 / 3 - 1 / 2)
        self.assertEqual(vector["streak"], 1.0)
        self.assertEqual(vector["debut"], -1.0)
        self.assertAlmostEqual(vector["age"], 10.0, delta=0.02)
        self.assertGreater(vector["elo"], 0)


class StatFeatureTests(unittest.TestCase):
    def test_rates_from_previous_fight_hand_calculated(self):
        from ufc.features.records import FightRecord

        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        with conn:
            for i in (1, 2, 3):
                conn.execute("INSERT INTO fighters (id, source_id, source_fighter_id, full_name) VALUES (?, 1, ?, ?)",
                             (i, str(i), str(i)))
            conn.execute("INSERT INTO events (id, source_id, source_event_id, name) VALUES (1, 1, 'e', 'E')")
            conn.execute("INSERT INTO fights (id, source_id, source_fight_id, event_id, end_round, end_time_seconds) "
                         "VALUES (1, 1, 'x', 1, 1, 300)")
            for slot, fighter, landed, att, ctrl in ((1, 1, 30, 60, 150), (2, 3, 10, 40, 0)):
                conn.execute("INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (1, ?, ?)",
                             (fighter, slot))
                conn.execute(
                    "INSERT INTO round_stats (fight_id, fighter_id, round_number, knockdowns, sig_str_landed,"
                    " sig_str_att, td_landed, td_att, sub_att, control_seconds) VALUES (1, ?, 1, 0, ?, ?, 0, 0, 0, ?)",
                    (fighter, landed, att, ctrl))
        records = [
            FightRecord(1, "x", "2020-01-01", 1, 3, "1", "3", "a"),
            FightRecord(2, "y", "2021-01-01", 1, 2, "1", "2", "a"),
        ]
        v = dict(zip(FEATURE_NAMES, features_of(conn, records)[2]))
        # среднее по прошлому: 4 удара в минуту; боец 1: (30 + 40) / 900 * 60 = 4.667; дебютант: 4.0
        self.assertAlmostEqual(v["sig_per_min"], 70 / 900 * 60 - 4.0)
        self.assertAlmostEqual(v["str_accuracy"], 46 / 100 - 0.4)
        self.assertAlmostEqual(v["control_share"], 300 / 900 - 0.25)


@unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
class ModelTests(unittest.TestCase):
    def test_symmetric_predictions(self):
        from sklearn.ensemble import RandomForestClassifier

        from ufc.models.train import symmetric_predict

        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 3))
        y = (x[:, 0] + rng.normal(size=300) > 0).astype(int)
        model = RandomForestClassifier(n_estimators=20, random_state=0).fit(x, y)
        np.testing.assert_allclose(symmetric_predict(model, x) + symmetric_predict(model, -x), 1.0)

    def test_walk_forward_ignores_the_future(self):
        from sklearn.linear_model import LogisticRegression

        from ufc.models.train import walk_forward, year_blocks

        rng = np.random.default_rng(1)
        x = rng.normal(size=(400, 3))
        y = (x[:, 0] + rng.normal(size=400) > 0).astype(int)
        dates = [f"{2015 + i // 80}-06-01" for i in range(400)]
        self.assertEqual(year_blocks(dates, 160, 400), [(160, 240), (240, 320), (320, 400)])
        base = walk_forward(LogisticRegression, x, y, dates, 160, 400)
        x2, y2 = x.copy(), y.copy()
        x2[320:] *= 5
        y2[320:] = 1 - y2[320:]
        other = walk_forward(LogisticRegression, x2, y2, dates, 160, 400)
        np.testing.assert_allclose(base[:160], other[:160])

    def test_bootstrap_difference(self):
        from ufc.models.train import bootstrap_difference

        y = [1, 0] * 200
        dates = [f"d{i // 10}" for i in range(400)]
        same = [0.6] * 400
        self.assertEqual(bootstrap_difference(same, same, y, dates), (0.0, 0.0, 0.0))
        good = [0.8 if v else 0.2 for v in y]
        diff, low, high = bootstrap_difference(good, [0.5] * 400, y, dates)
        self.assertLess(high, 0)
        self.assertLessEqual(low, diff + 1e-9)

    def test_train_end_to_end(self):
        from ufc.models.train import format_train_report, make_logistic, train_and_compare

        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        generate(conn, SyntheticConfig(events=80), seed=2)
        add_random_stats(conn)
        grid = {"Логистическая регрессия": {"C=0.1": lambda: make_logistic(0.1)}}
        hidden = train_and_compare(conn, "synthetic", grid=grid)
        self.assertEqual(hidden.test, {})
        self.assertIn("Тест не показан", format_train_report(hidden))
        shown = train_and_compare(conn, "synthetic", final=True, grid=grid)
        self.assertEqual(shown.validation["Логистическая регрессия"], hidden.validation["Логистическая регрессия"])
        self.assertIn("Логистическая регрессия", shown.test)
        self.assertEqual(len(shown.differences), 2)
        self.assertEqual(shown.n_test, shown.test["Логистическая регрессия"].n)


class CliTrainTests(unittest.TestCase):
    def test_train_on_empty_database_is_polite(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["init-db", "--db", db])
                code = main(["train", "--db", db])
            self.assertEqual(code, 1)
            self.assertTrue("Нужно не менее" in out.getvalue() or "requirements-ml" in out.getvalue())


if __name__ == "__main__":
    unittest.main()
