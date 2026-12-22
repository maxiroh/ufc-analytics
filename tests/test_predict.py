"""Тесты прогноза и журнала прогнозов (на искусственных данных)."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.synthetic import SyntheticConfig, generate

try:
    import numpy  # noqa: F401
    import sklearn  # noqa: F401

    from ufc.predict import (
        PredictError,
        find_fighter,
        format_history,
        format_prediction,
        history,
        predict,
        save_prediction,
        split_matchup,
    )

    ML = True
except ImportError:
    ML = False

SRC = "synthetic"
A, B = "Synthetic Fighter 0100", "Synthetic Fighter 0101"


@unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
class PredictTests(unittest.TestCase):
    def setUp(self):
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        generate(self.conn, SyntheticConfig(events=80), seed=2)

    def run_predict(self, a=A, b=B, as_of="2012-06-01", today="2012-06-01"):
        return predict(self.conn, a, b, as_of=as_of, today=today, source=SRC)

    def test_matchup_parsing(self):
        self.assertEqual(split_matchup("Islam Makhachev vs Ilia Topuria".split()), ("Islam Makhachev", "Ilia Topuria"))
        self.assertEqual(split_matchup(["A B vs. C"]), ("A B", "C"))
        with self.assertRaises(PredictError):
            split_matchup(["only", "one"])

    def test_find_fighter(self):
        self.assertEqual(find_fighter(self.conn, "synthetic fighter 0100", SRC)["full_name"], A)
        self.assertEqual(find_fighter(self.conn, "syn-f0100", SRC)["full_name"], A)
        self.assertEqual(find_fighter(self.conn, "0100 Fighter", SRC)["full_name"], A)
        with self.assertRaises(PredictError) as many:
            find_fighter(self.conn, "Synthetic", SRC)
        self.assertIn("нескольким", str(many.exception))
        with self.assertRaises(PredictError) as none:
            find_fighter(self.conn, "Synthetic Fightr 0100", SRC)
        self.assertIn("Возможно", str(none.exception))
        with self.assertRaises(PredictError):
            self.run_predict(A, A)

    def test_order_of_names_does_not_change_probability(self):
        self.assertAlmostEqual(self.run_predict(A, B).p_a, 1 - self.run_predict(B, A).p_a, places=9)

    def test_future_fights_do_not_change_prediction(self):
        before = self.run_predict().p_a
        with self.conn:
            self.conn.execute(
                "DELETE FROM fight_participants WHERE fight_id IN (SELECT f.id FROM fights f "
                "JOIN events e ON e.id = f.event_id WHERE e.event_date >= '2012-06-01')")
        self.assertEqual(self.run_predict().p_a, before)

    def test_report_and_data_cutoff(self):
        p = self.run_predict()
        self.assertLess(p.data_last_date, "2012-06-01")
        self.assertTrue(all(h["event_date"] < "2012-06-01" for h in p.a["history"] + p.b["history"]))
        text = format_prediction(p)
        for part in ("Вероятность победы", "Надёжность", "Что повлияло", "Последние бои", "Источники"):
            self.assertIn(part, text)

    def test_too_early_date_refused(self):
        with self.assertRaises(PredictError):
            self.run_predict(as_of="2010-03-01")

    def test_history_is_resolved_by_later_fight(self):
        row = self.conn.execute(
            "SELECT e.event_date, a.full_name, b.full_name FROM fights f JOIN events e ON e.id = f.event_id "
            "JOIN fight_participants p ON p.fight_id = f.id AND p.slot = 1 "
            "JOIN fight_participants q ON q.fight_id = f.id AND q.slot = 2 "
            "JOIN fighters a ON a.id = p.fighter_id JOIN fighters b ON b.id = q.fighter_id "
            "WHERE p.outcome = 'win' AND e.event_date > '2012-06-01' ORDER BY e.event_date LIMIT 1").fetchone()
        date_, winner, loser = tuple(row)
        day_before = date_  # данные берутся строго до этой даты
        p = self.run_predict(winner, loser, as_of=day_before, today=day_before)
        save_prediction(self.conn, p, day_before)
        save_prediction(self.conn, p, day_before)  # повтор не создаёт вторую запись
        items = history(self.conn)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["fight_date"], date_)
        won_low = items[0]["outcome"] == "win"
        self.assertEqual(items[0]["low"] if won_low else items[0]["high"], winner)
        self.assertIn("Проверено боёв: 1", format_history(items))

    def test_empty_history(self):
        self.assertIn("Журнал пуст", format_history(history(self.conn)))


@unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
class CliPredictTests(unittest.TestCase):
    def test_cli_saves_future_but_not_past(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "s.db")
            conn = connect(db)
            apply_migrations(conn)
            generate(conn, SyntheticConfig(events=80), seed=2)
            conn.close()
            base = ["predict", *A.split(), "vs", *B.split(), "--source", SRC, "--db", db]
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(base + ["--date", "2012-06-01"]), 0)
                self.assertEqual(main(["history", "--db", db]), 0)
                self.assertIn("Журнал пуст", out.getvalue())
                self.assertEqual(main(base), 0)
                self.assertEqual(main(["history", "--db", db]), 0)
            self.assertIn("ещё не было боя", out.getvalue())


if __name__ == "__main__":
    unittest.main()
