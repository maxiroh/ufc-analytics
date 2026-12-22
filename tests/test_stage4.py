"""Тесты Этапа 4: метрики, Elo, защита от утечки данных из будущего, оценка по времени."""

import contextlib
import io
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.evaluation.metrics import accuracy, brier_score, calibration_bins, log_loss
from ufc.evaluation.walkforward import K_GRID, NotEnoughData, evaluate, split_points
from ufc.features.records import FightRecord, load_fight_records, orientation_swap
from ufc.ingest.importer import import_event_detail, import_events_list
from ufc.ratings.baselines import win_rate_baseline
from ufc.ratings.elo import expected_score, run_elo
from ufc.synthetic import SyntheticConfig, generate, oracle_for

FIXTURES = Path(__file__).parent / "fixtures"


def rec(i, date, a, b, result="a"):
    return FightRecord(i, f"f{i}", date, a, b, f"s{a}", f"s{b}", result)


def make_synthetic(test, seed=1, **kw):
    conn = connect(":memory:")
    test.addCleanup(conn.close)
    apply_migrations(conn)
    truth = generate(conn, SyntheticConfig(**kw) if kw else None, seed=seed)
    records, skipped = load_fight_records(conn, "synthetic")
    return conn, truth, records, skipped


class MetricTests(unittest.TestCase):
    def test_hand_calculated_values(self):
        p, y = [0.8, 0.6], [1, 0]
        self.assertAlmostEqual(log_loss(p, y), (-math.log(0.8) - math.log(0.4)) / 2, places=9)
        self.assertAlmostEqual(log_loss(p, y), 0.569715, places=5)
        self.assertAlmostEqual(brier_score(p, y), 0.2, places=9)
        self.assertEqual(accuracy(p, y), 0.5)

    def test_coin_flip_reference_values(self):
        y = [1, 0, 1, 1, 0, 0]
        p = [0.5] * 6
        self.assertAlmostEqual(log_loss(p, y), math.log(2), places=9)
        self.assertAlmostEqual(brier_score(p, y), 0.25, places=9)
        self.assertEqual(accuracy(p, y), 0.5)

    def test_extreme_wrong_probability_is_finite(self):
        self.assertTrue(math.isfinite(log_loss([0.0], [1])))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            log_loss([], [])
        with self.assertRaises(ValueError):
            brier_score([0.5], [1, 0])

    def test_calibration_bins(self):
        rows = calibration_bins([0.52, 0.53, 0.9], [1, 0, 1])
        self.assertEqual(sum(r[2] for r in rows), 3)
        first = rows[0]
        self.assertEqual(first[2], 2)
        self.assertAlmostEqual(first[3], 0.525)
        self.assertAlmostEqual(first[4], 0.5)


class EloTests(unittest.TestCase):
    def test_first_fight_is_even_and_update_is_zero_sum(self):
        preds, ratings = run_elo([rec(1, "2020-01-01", 1, 2, "a")], k=32)
        self.assertEqual(preds[0].p_a, 0.5)
        self.assertAlmostEqual(ratings[1], 1516.0)
        self.assertAlmostEqual(ratings[2], 1484.0)
        self.assertAlmostEqual(sum(ratings.values()), 3000.0)

    def test_second_fight_uses_updated_rating(self):
        preds, _ = run_elo([rec(1, "2020-01-01", 1, 2, "a"), rec(2, "2020-02-01", 1, 3, "a")], k=32)
        self.assertGreater(preds[1].p_a, 0.5)
        self.assertEqual((preds[1].n_prior_a, preds[1].n_prior_b), (1, 0))

    def test_draw_between_equals_changes_nothing_and_nc_skipped(self):
        preds, ratings = run_elo(
            [rec(1, "2020-01-01", 1, 2, "draw"), rec(2, "2020-02-01", 1, 2, "nc")], k=32
        )
        self.assertEqual(len(preds), 1)  # nc не попадает в прогнозы
        self.assertEqual(ratings[1], 1500.0)
        self.assertEqual(ratings[2], 1500.0)

    def test_expected_score_symmetry(self):
        self.assertAlmostEqual(expected_score(1600, 1400) + expected_score(1400, 1600), 1.0)
        self.assertAlmostEqual(expected_score(1500, 1500), 0.5)


class NoFutureLeakageTests(unittest.TestCase):
    """Главное свойство: прогноз боя не зависит ни от каких боёв, случившихся позже."""

    @classmethod
    def setUpClass(cls):
        conn = connect(":memory:")
        apply_migrations(conn)
        generate(conn, SyntheticConfig(events=80), seed=5)
        cls.records, _ = load_fight_records(conn, "synthetic")
        conn.close()

    def snapshot(self, preds):
        return {p.record.fight_id: (p.p_a, p.rating_a, p.rating_b, p.n_prior_a, p.n_prior_b) for p in preds}

    def test_removing_future_changes_nothing(self):
        full = self.snapshot(run_elo(self.records, k=30)[0])
        for cut in (50, 200, 500):
            part = self.snapshot(run_elo(self.records[:cut], k=30)[0])
            for fid, values in part.items():
                self.assertEqual(values, full[fid], f"cut={cut}, fight={fid}")

    def test_flipping_future_outcomes_changes_nothing(self):
        cut = 300
        flipped = [
            replace(r, result={"a": "b", "b": "a"}.get(r.result, r.result)) if i >= cut else r
            for i, r in enumerate(self.records)
        ]
        base = self.snapshot(run_elo(self.records, k=30)[0])
        alt = self.snapshot(run_elo(flipped, k=30)[0])
        for r in self.records[:cut]:
            self.assertEqual(base.get(r.fight_id), alt.get(r.fight_id))

    def test_same_day_order_does_not_matter(self):
        by_day = {}
        for r in self.records:
            by_day.setdefault(r.date, []).append(r)
        reversed_records = [r for day in sorted(by_day) for r in reversed(by_day[day])]
        a = self.snapshot(run_elo(self.records, k=30)[0])
        b = self.snapshot(run_elo(reversed_records, k=30)[0])
        self.assertEqual(a, b)

    def test_baseline_is_also_causal(self):
        full = win_rate_baseline(self.records)
        for cut in (100, 400):
            part = win_rate_baseline(self.records[:cut])
            for fid, p in part.items():
                self.assertEqual(p, full[fid])
        cut = 250
        flipped = [
            replace(r, result={"a": "b", "b": "a"}.get(r.result, r.result)) if i >= cut else r
            for i, r in enumerate(self.records)
        ]
        alt = win_rate_baseline(flipped)
        for r in self.records[:cut]:
            if r.fight_id in full:
                self.assertEqual(full[r.fight_id], alt[r.fight_id])


class RecordsTests(unittest.TestCase):
    def test_orientation_is_deterministic_and_hides_the_winner(self):
        self.assertEqual(orientation_swap("abc"), orientation_swap("abc"))
        _, _, records, skipped = make_synthetic(self)
        self.assertEqual(skipped, {"no_date": 0, "no_outcome": 0})
        decisive = [r for r in records if r.result in ("a", "b")]
        share_a = sum(1 for r in decisive if r.result == "a") / len(decisive)
        # В базе победитель всегда записан первым (slot 1), но A/B назначены случайно: доля ~0.5.
        self.assertGreater(share_a, 0.44)
        self.assertLess(share_a, 0.56)

    def test_draws_and_no_contests_loaded(self):
        _, _, records, _ = make_synthetic(self)
        kinds = {r.result for r in records}
        self.assertTrue({"a", "b", "draw", "nc"} <= kinds)

    def test_real_fixture_fights_load(self):
        for n in ("events_completed", "event_detail"):
            if not (FIXTURES / f"{n}.html").exists():
                self.skipTest(f"нет {n}.html")
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        apply_migrations(conn)
        import_events_list(conn, FIXTURES / "events_completed.html", raw_dir=Path(tempfile.mkdtemp()))
        import_event_detail(conn, FIXTURES / "event_detail.html", raw_dir=Path(tempfile.mkdtemp()))
        records, skipped = load_fight_records(conn, "ufcstats")
        self.assertEqual(len(records), 14)
        self.assertEqual(skipped, {"no_date": 0, "no_outcome": 0})
        a_wins = sum(1 for r in records if r.result == "a")
        self.assertTrue(0 < a_wins < 14, f"A выиграл {a_wins} из 14: ориентация не скрывает победителя")


class SyntheticAndSplitTests(unittest.TestCase):
    def test_reproducible(self):
        _, t1, r1, _ = make_synthetic(self, seed=7, events=30)
        _, t2, r2, _ = make_synthetic(self, seed=7, events=30)
        _, t3, r3, _ = make_synthetic(self, seed=8, events=30)
        self.assertEqual(t1, t2)
        self.assertEqual([r.result for r in r1], [r.result for r in r2])
        self.assertNotEqual(t1, t3)

    def test_split_points_do_not_cut_a_day(self):
        dates = ["d1"] * 3 + ["d2"] * 4 + ["d3"] * 3 + ["d4"] * 5 + ["d5"] * 5
        i1, i2 = split_points(dates)
        self.assertTrue(0 < i1 < i2 < len(dates))
        self.assertNotEqual(dates[i1 - 1], dates[i1])
        self.assertNotEqual(dates[i2 - 1], dates[i2])


class EndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        conn = connect(":memory:")
        apply_migrations(conn)
        truth = generate(conn, seed=1)
        cls.records, _ = load_fight_records(conn, "synthetic")
        conn.close()
        cls.report = evaluate(cls.records, oracle=oracle_for(cls.records, truth))

    def test_elo_beats_coin_flip_and_simple_rule_but_not_the_oracle(self):
        t = self.report.test
        coin = t["Случайное угадывание 50/50"]
        elo = next(v for k, v in t.items() if k.startswith("Elo"))
        rule = t["Доля побед (простое правило)"]
        self.assertAlmostEqual(coin.log_loss, math.log(2), places=6)
        self.assertLess(elo.log_loss, coin.log_loss - 0.03)
        self.assertLess(elo.log_loss, rule.log_loss)
        self.assertLess(self.report.oracle.log_loss, elo.log_loss)
        self.assertGreater(elo.accuracy, 0.58)

    def test_report_structure(self):
        r = self.report
        self.assertIn(r.chosen_k, K_GRID)
        self.assertEqual(set(r.k_scores), set(K_GRID))
        self.assertLess(r.burn_in_end, r.validation_end)
        self.assertLess(r.validation_end, r.last_date)
        n_test = next(v for k, v in r.test.items() if k.startswith("Elo")).n
        self.assertEqual(sum(row[2] for row in r.calibration), n_test)
        self.assertGreater(n_test, 500)

    def test_chosen_k_does_not_depend_on_test_outcomes(self):
        # Переворачиваем результаты всех боёв ПОСЛЕ валидации: выбор K и оценки на валидации не должны измениться.
        cut = self.report.validation_end
        altered = [
            replace(r, result={"a": "b", "b": "a"}.get(r.result, r.result)) if r.date > cut else r
            for r in self.records
        ]
        other = evaluate(altered)
        self.assertEqual(other.chosen_k, self.report.chosen_k)
        self.assertEqual(other.k_scores, self.report.k_scores)
        self.assertNotEqual(
            [v.log_loss for v in other.test.values()], [v.log_loss for v in self.report.test.values()]
        )

    def test_too_little_data_is_refused(self):
        with self.assertRaises(NotEnoughData):
            evaluate(self.records[:60])


class CliStage4Tests(unittest.TestCase):
    def test_demo_and_evaluate_on_empty_real_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            demo_db = str(Path(tmp) / "syn.db")
            real_db = str(Path(tmp) / "real.db")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code_demo = main(["demo-synthetic", "--db", demo_db, "--seed", "2"])
                main(["init-db", "--db", real_db])
                code_eval = main(["evaluate", "--db", real_db])
            text = out.getvalue()
            self.assertEqual(code_demo, 0)
            self.assertIn("Эталон: истинные вероятности", text)
            self.assertIn("искусственных данных", text)
            self.assertEqual(code_eval, 1)
            self.assertIn("нужно не менее", text)


if __name__ == "__main__":
    unittest.main()
