"""Тесты базы данных. Запуск: python -m unittest discover -s tests -v"""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from ufc.db import apply_migrations, connect, get_db_info, init_db, list_migrations

EXPECTED_TABLES = {
    "sources",
    "raw_pages",
    "events",
    "fighters",
    "fights",
    "fight_participants",
    "round_stats",
    "metric_observations",
    "schema_migrations",
}


def make_db(test: unittest.TestCase) -> sqlite3.Connection:
    conn = connect(":memory:")
    test.addCleanup(conn.close)
    apply_migrations(conn)
    return conn


def add_event(conn, source_event_id="e1"):
    cur = conn.execute(
        "INSERT INTO events (source_id, source_event_id, name, event_date) "
        "VALUES (1, ?, 'UFC Test', '2024-01-01')",
        (source_event_id,),
    )
    return cur.lastrowid


def add_fighter(conn, source_fighter_id, name="Test Fighter"):
    cur = conn.execute(
        "INSERT INTO fighters (source_id, source_fighter_id, full_name) VALUES (1, ?, ?)",
        (source_fighter_id, name),
    )
    return cur.lastrowid


def add_fight(conn, event_id, source_fight_id="f1"):
    cur = conn.execute(
        "INSERT INTO fights (source_id, source_fight_id, event_id) VALUES (1, ?, ?)",
        (source_fight_id, event_id),
    )
    return cur.lastrowid


class MigrationTests(unittest.TestCase):
    def test_migrations_found_and_ordered(self):
        versions = [v for v, _, _ in list_migrations()]
        self.assertGreaterEqual(len(versions), 1)
        self.assertEqual(versions, sorted(versions))

    def test_creates_all_tables(self):
        conn = make_db(self)
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        self.assertTrue(EXPECTED_TABLES.issubset(tables), EXPECTED_TABLES - tables)

    def test_second_run_applies_nothing(self):
        conn = connect(":memory:")
        self.addCleanup(conn.close)
        first = apply_migrations(conn)
        second = apply_migrations(conn)
        self.assertTrue(first)
        self.assertEqual(second, [])

    def test_seed_source_present(self):
        conn = make_db(self)
        row = conn.execute("SELECT id FROM sources WHERE name='ufcstats'").fetchone()
        self.assertEqual(row[0], 1)

    def test_init_db_creates_file_and_is_repeatable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sub" / "test.db"
            self.assertTrue(init_db(path))
            self.assertTrue(path.exists())
            self.assertEqual(init_db(path), [])

    def test_db_info(self):
        conn = make_db(self)
        info = get_db_info(conn)
        self.assertEqual(info["integrity_check"], "ok")
        self.assertEqual(info["schema_version"], max(v for v, _, _ in list_migrations()))
        self.assertIn("fighters", info["row_counts"])


class ConstraintTests(unittest.TestCase):
    def setUp(self):
        self.conn = make_db(self)

    def test_duplicate_fighter_rejected(self):
        add_fighter(self.conn, "abc")
        with self.assertRaises(sqlite3.IntegrityError):
            add_fighter(self.conn, "abc")

    def test_duplicate_event_rejected(self):
        add_event(self.conn, "e1")
        with self.assertRaises(sqlite3.IntegrityError):
            add_event(self.conn, "e1")

    def test_duplicate_fight_rejected(self):
        ev = add_event(self.conn)
        add_fight(self.conn, ev, "f1")
        with self.assertRaises(sqlite3.IntegrityError):
            add_fight(self.conn, ev, "f1")

    def test_fight_requires_existing_event(self):
        with self.assertRaises(sqlite3.IntegrityError):
            add_fight(self.conn, event_id=999)

    def test_participant_slots_unique(self):
        ev = add_event(self.conn)
        fight = add_fight(self.conn, ev)
        a = add_fighter(self.conn, "a")
        b = add_fighter(self.conn, "b")
        self.conn.execute(
            "INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (?,?,1)", (fight, a)
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (?,?,1)",
                (fight, b),
            )

    def test_invalid_outcome_rejected(self):
        ev = add_event(self.conn)
        fight = add_fight(self.conn, ev)
        a = add_fighter(self.conn, "a")
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) "
                "VALUES (?,?,1,'maybe')",
                (fight, a),
            )

    def _participant(self):
        ev = add_event(self.conn)
        fight = add_fight(self.conn, ev)
        a = add_fighter(self.conn, "a")
        self.conn.execute(
            "INSERT INTO fight_participants (fight_id, fighter_id, slot) VALUES (?,?,1)", (fight, a)
        )
        return fight, a

    def test_round_stats_valid_row(self):
        fight, a = self._participant()
        self.conn.execute(
            "INSERT INTO round_stats (fight_id, fighter_id, round_number, sig_str_landed, "
            "sig_str_att, control_seconds) VALUES (?,?,1,20,40,75)",
            (fight, a),
        )
        n = self.conn.execute("SELECT COUNT(*) FROM round_stats").fetchone()[0]
        self.assertEqual(n, 1)

    def test_round_stats_landed_more_than_attempted_rejected(self):
        fight, a = self._participant()
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO round_stats (fight_id, fighter_id, round_number, sig_str_landed, "
                "sig_str_att) VALUES (?,?,1,50,40)",
                (fight, a),
            )

    def test_round_stats_requires_participant(self):
        ev = add_event(self.conn)
        fight = add_fight(self.conn, ev)
        stranger = add_fighter(self.conn, "x")  # боец существует, но в этом бою не участвует
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO round_stats (fight_id, fighter_id, round_number) VALUES (?,?,1)",
                (fight, stranger),
            )

    def test_round_stats_duplicate_round_rejected(self):
        fight, a = self._participant()
        sql = "INSERT INTO round_stats (fight_id, fighter_id, round_number) VALUES (?,?,1)"
        self.conn.execute(sql, (fight, a))
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(sql, (fight, a))

    def test_control_time_over_300_rejected(self):
        fight, a = self._participant()
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO round_stats (fight_id, fighter_id, round_number, control_seconds) "
                "VALUES (?,?,1,301)",
                (fight, a),
            )

    def test_invalid_metric_kind_rejected(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self.conn.execute(
                "INSERT INTO metric_observations (subject_type, subject_id, metric, kind) "
                "VALUES ('fighter', 1, 'x', 'guess')"
            )

    def test_null_stats_allowed_distinct_from_zero(self):
        fight, a = self._participant()
        self.conn.execute(
            "INSERT INTO round_stats (fight_id, fighter_id, round_number) VALUES (?,?,1)",
            (fight, a),
        )
        val = self.conn.execute("SELECT sig_str_landed FROM round_stats").fetchone()[0]
        self.assertIsNone(val)


if __name__ == "__main__":
    unittest.main()
