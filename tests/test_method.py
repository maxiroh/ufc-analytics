"""Тесты модели способа победы."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.synthetic import SyntheticConfig, generate

try:
    import numpy as np
    import sklearn  # noqa: F401

    from ufc.models.method import (
        base_rates,
        evaluate_method,
        fit_method,
        format_method_report,
        method_class,
        predict_method,
        weight_limit,
    )
    from ufc.models.train import make_logistic
    from ufc.predict import format_prediction, predict

    ML = True
except ImportError:
    ML = False

A, B = "Synthetic Fighter 0100", "Synthetic Fighter 0101"


def logistic_grid():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {"логрегрессия": lambda: make_pipeline(StandardScaler(), make_logistic(1.0))}


@unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
class MethodUnitTests(unittest.TestCase):
    def test_classes_and_limits(self):
        self.assertEqual([method_class(m) for m in ("KO/TKO", "SUB", "U-DEC", "S-DEC", "M-DEC")], [0, 1, 2, 2, 2])
        self.assertIsNone(method_class("DQ"))
        self.assertIsNone(method_class(None))
        self.assertEqual(weight_limit("Women's Flyweight"), 125)
        self.assertEqual(weight_limit(None), 170)

    def test_base_rates_hand_checked(self):
        y = np.array([0, 0, 0, 1])
        keys = [("HW", False)] * 3 + [("FLY", False)]
        overall = np.array([4, 2, 1]) / 7
        np.testing.assert_allclose(base_rates(y, keys, ("HW", False), strength=1), (np.array([3, 0, 0]) + overall) / 4)
        np.testing.assert_allclose(base_rates(y, keys, ("нет такой", True)), overall)

    def signal(self, informative: bool):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1500, 4))
        if informative:
            y = np.digitize(x[:, 0] + 0.3 * rng.normal(size=1500), [-0.4, 0.4])
        else:
            y = rng.integers(0, 3, size=1500)
        dates = [f"{2005 + i // 100}-03-{1 + i % 28:02d}" for i in range(1500)]
        dates.sort()
        return x, y, dates, [("W", False)] * 1500

    def test_model_used_only_when_it_really_helps(self):
        _, useful = fit_method(*self.signal(True), "W", 3, grid=logistic_grid())
        self.assertTrue(useful)
        data = self.signal(False)
        info, useful = fit_method(*data, "W", 3, grid=logistic_grid())
        self.assertFalse(useful)
        shown = predict_method(*data, {}, {}, "W", 3, info)  # частоты, показатели бойцов не нужны
        self.assertAlmostEqual(float(shown.sum()), 1.0)


@unittest.skipUnless(ML, "нужны библиотеки из requirements-ml.txt")
class MethodIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        generate(self.conn, SyntheticConfig(events=80), seed=2)

    def run_predict(self, a=A, b=B, **kw):
        return predict(self.conn, a, b, as_of="2012-06-01", today="2012-06-01", source="synthetic", **kw)

    def test_probabilities_add_up(self):
        p = self.run_predict()
        self.assertAlmostEqual(sum(m[1] for m in p.methods), p.p_a, places=9)
        self.assertAlmostEqual(sum(m[2] for m in p.methods), 1 - p.p_a, places=9)

    def test_order_of_names_does_not_matter(self):
        one, two = self.run_predict(A, B), self.run_predict(B, A)
        for x, y in zip(one.methods, two.methods):
            self.assertAlmostEqual(x[1], y[2], places=9)
            self.assertAlmostEqual(x[2], y[1], places=9)

    def test_future_does_not_change_method_probabilities(self):
        before = self.run_predict().methods
        with self.conn:
            self.conn.execute(
                "UPDATE fights SET method = 'SUB' WHERE event_id IN "
                "(SELECT id FROM events WHERE event_date >= '2012-06-01')")
        self.assertEqual(self.run_predict().methods, before)

    def test_rounds_and_weight_options(self):
        p = self.run_predict(rounds=5, weight_class="Heavyweight")
        self.assertEqual((p.rounds, p.weight_class), (5, "Heavyweight"))
        text = format_prediction(p)
        self.assertIn("Heavyweight, 5 раунда", text)
        self.assertIn("Досрочное завершение", text)

    def test_evaluation_report(self):
        hidden = evaluate_method(self.conn, "synthetic", grid=logistic_grid())
        self.assertEqual(hidden.test, {})
        shown = evaluate_method(self.conn, "synthetic", final=True, grid=logistic_grid())
        self.assertEqual(shown.validation, hidden.validation)
        self.assertEqual(len(shown.test), 2)
        self.assertIn("Разница LogLoss", format_method_report(shown))


class CliMethodTests(unittest.TestCase):
    def test_empty_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                main(["init-db", "--db", db])
                code = main(["train-method", "--db", db])
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
