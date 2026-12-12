"""Тесты командной строки."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main


def run(*args):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = main(list(args))
    return code, out.getvalue()


class CliTests(unittest.TestCase):
    def test_init_then_info(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            code, text = run("init-db", "--db", db)
            self.assertEqual(code, 0)
            self.assertIn("Применены миграции", text)

            code, text = run("init-db", "--db", db)
            self.assertEqual(code, 0)
            self.assertIn("уже актуальна", text)

            code, text = run("db-info", "--db", db)
            self.assertEqual(code, 0)
            self.assertIn("fighters", text)
            self.assertIn("ok", text)

    def test_info_without_db_returns_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, text = run("db-info", "--db", str(Path(tmp) / "missing.db"))
            self.assertEqual(code, 1)
            self.assertIn("не найден", text)

    def test_check_env_runs(self):
        code, text = run("check-env")
        self.assertIn("Проверка окружения", text)
        self.assertIn(code, (0, 1))


if __name__ == "__main__":
    unittest.main()
