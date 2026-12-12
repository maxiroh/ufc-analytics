"""Тесты парсеров на реальных страницах UFCStats из tests/fixtures/.

Тесты с пометкой SYNTHETIC используют реальную страницу, в которой я вручную изменил отметку
результата или тип боя: в вашем образце есть только победы и обычные бои, поэтому остальные
варианты разметки проверены на предположении о том, как они выглядят, а не на реальных данных.
"""

import unittest
from pathlib import Path

from ufc.ingest.parsers import (
    ParseError,
    detect_page_type,
    parse_clock,
    parse_date,
    parse_event_detail,
    parse_events_list,
)

FIXTURES = Path(__file__).parent / "fixtures"


def read_fixture(name: str) -> str:
    path = FIXTURES / name
    if not path.exists():
        raise unittest.SkipTest(f"Нет файла {path}. Сохраните страницу UFCStats в tests/fixtures/")
    return path.read_text(encoding="utf-8")


class HelperTests(unittest.TestCase):
    def test_parse_date(self):
        self.assertEqual(parse_date("December 05, 2026"), "2026-12-05")
        self.assertEqual(parse_date("  March 3,  1994 "), "1994-03-03")
        self.assertIsNone(parse_date("Smarch 05, 2026"))
        self.assertIsNone(parse_date("05.12.2026"))
        self.assertIsNone(parse_date(None))

    def test_parse_clock(self):
        self.assertEqual(parse_clock("3:48"), 228)
        self.assertEqual(parse_clock("5:00"), 300)
        self.assertIsNone(parse_clock("--"))
        self.assertIsNone(parse_clock("3:75"))


class EventsListTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = read_fixture("events_completed.html")
        cls.parsed = parse_events_list(cls.html)

    def test_type_detected(self):
        self.assertEqual(detect_page_type(self.html), "events_list")

    def test_count_and_no_warnings(self):
        self.assertEqual(len(self.parsed.events), 25)
        self.assertEqual(self.parsed.warnings, [])

    def test_ids_unique_and_valid(self):
        ids = [e.source_event_id for e in self.parsed.events]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue(all(len(i) == 16 for i in ids))

    def test_first_event_is_upcoming(self):
        first = self.parsed.events[0]
        self.assertEqual(first.source_event_id, "fa2fca260beeb9c0")
        self.assertEqual(first.name, "UFC 335: Oliveira vs. Lopes")
        self.assertEqual(first.event_date, "2026-12-12")
        self.assertEqual(first.location, "Las Vegas, Nevada, USA")
        self.assertEqual(first.status, "upcoming")
        self.assertEqual(first.url, "https://www.ufcstats.com/event-details/fa2fca260beeb9c0")

    def test_completed_events(self):
        second = self.parsed.events[1]
        self.assertEqual(second.source_event_id, "a1bf037613180253")
        self.assertEqual(second.status, "completed")
        self.assertEqual(second.event_date, "2026-12-05")
        self.assertTrue(all(e.status == "completed" for e in self.parsed.events[1:]))
        self.assertTrue(all(e.event_date for e in self.parsed.events))

    def test_last_event(self):
        last = self.parsed.events[-1]
        self.assertEqual(last.source_event_id, "48544433372ecfa6")
        self.assertEqual(last.name, "UFC Freedom 250")
        self.assertEqual(last.event_date, "2026-06-14")

    def test_default_status_for_upcoming_list(self):
        parsed = parse_events_list(self.html, default_status="upcoming")
        self.assertTrue(all(e.status == "upcoming" for e in parsed.events))

    def test_wrong_page_rejected(self):
        with self.assertRaises(ParseError):
            parse_events_list(read_fixture("event_detail.html"))
        with self.assertRaises(ParseError):
            parse_events_list("<html><body>hello</body></html>")


class EventDetailTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = read_fixture("event_detail.html")
        cls.parsed = parse_event_detail(cls.html)

    def test_type_detected(self):
        self.assertEqual(detect_page_type(self.html), "event_detail")

    def test_header(self):
        self.assertEqual(self.parsed.name, "UFC Fight Night: Adesanya vs. Kopylov")
        self.assertEqual(self.parsed.event_date, "2026-12-05")
        self.assertEqual(self.parsed.location, "Riyadh, Riyadh, Saudi Arabia")

    def test_fights_count_and_order(self):
        self.assertEqual(len(self.parsed.fights), 14)
        self.assertEqual(self.parsed.warnings, [])
        self.assertEqual([f.bout_order for f in self.parsed.fights], list(range(1, 15)))
        ids = [f.source_fight_id for f in self.parsed.fights]
        self.assertEqual(len(ids), len(set(ids)))

    def test_main_event(self):
        f = self.parsed.fights[0]
        self.assertEqual(f.source_fight_id, "87d213d3fe0bfe05")
        self.assertEqual(f.fighters[0].full_name, "Roman Kopylov")
        self.assertEqual(f.fighters[0].source_fighter_id, "9d83f6da776ff7d6")
        self.assertEqual(f.fighters[1].full_name, "Israel Adesanya")
        self.assertEqual(f.outcomes, ("win", "loss"))
        self.assertEqual(f.weight_class, "Middleweight")
        self.assertFalse(f.is_title_bout)
        self.assertEqual(f.method, "U-DEC")
        self.assertIsNone(f.method_detail)
        self.assertEqual((f.end_round, f.end_time_seconds), (5, 300))
        self.assertEqual(f.bonuses, ("PERF",))
        self.assertEqual(f.event_totals["sig_str"], (76, 114))
        self.assertEqual(f.event_totals["td"], (5, 0))

    def test_ko_and_submission_details(self):
        ko = self.parsed.fights[1]
        self.assertEqual((ko.method, ko.method_detail), ("KO/TKO", "Punches"))
        self.assertEqual((ko.end_round, ko.end_time_seconds), (4, 228))
        sub = self.parsed.fights[10]
        self.assertEqual((sub.method, sub.method_detail), ("SUB", "Triangle Choke"))
        self.assertEqual((sub.end_round, sub.end_time_seconds), (1, 203))
        self.assertEqual(sub.event_totals["sub_att"], (2, 0))

    def test_all_rows_consistent(self):
        for f in self.parsed.fights:
            self.assertNotEqual(f.fighters[0].source_fighter_id, f.fighters[1].source_fighter_id)
            self.assertEqual(f.outcomes, ("win", "loss"))
            self.assertIsNotNone(f.weight_class)
            self.assertIn(f.end_round, (1, 2, 3, 4, 5))
            self.assertEqual(f.status, "completed")

    def test_fighters_unique_across_card(self):
        ids = [r.source_fighter_id for f in self.parsed.fights for r in f.fighters]
        self.assertEqual(len(ids), 28)
        self.assertEqual(len(ids), len(set(ids)))

    def test_wrong_page_rejected(self):
        with self.assertRaises(ParseError):
            parse_event_detail(read_fixture("events_completed.html"))

    # ---- SYNTHETIC: вариации разметки, которых нет в образце ----
    def _first_row_flag_replaced(self, new_flag: str) -> str:
        return self.html.replace('b-flag__text">Win<', f'b-flag__text">{new_flag}<', 1)

    def test_synthetic_draw(self):
        f = parse_event_detail(self._first_row_flag_replaced("Draw")).fights[0]
        self.assertEqual(f.outcomes, ("draw", "draw"))

    def test_synthetic_no_contest(self):
        f = parse_event_detail(self._first_row_flag_replaced("NC")).fights[0]
        self.assertEqual(f.outcomes, ("no_contest", "no_contest"))

    def test_synthetic_next_is_scheduled(self):
        f = parse_event_detail(self._first_row_flag_replaced("Next")).fights[0]
        self.assertEqual(f.outcomes, (None, None))
        self.assertEqual(f.status, "scheduled")

    def test_synthetic_unknown_flag_warns(self):
        parsed = parse_event_detail(self._first_row_flag_replaced("Whatever"))
        self.assertEqual(parsed.fights[0].outcomes, (None, None))
        self.assertTrue(any("Whatever".lower() in w.lower() for w in parsed.warnings))

    def test_synthetic_title_bout(self):
        html = self.html.replace("Middleweight<br>", "UFC Middleweight Title Bout<br>", 1)
        f = parse_event_detail(html).fights[0]
        self.assertTrue(f.is_title_bout)
        self.assertEqual(f.weight_class, "Middleweight")

    def test_synthetic_broken_row_skipped_not_fatal(self):
        # Ссылка на второго бойца испорчена: бой пропускается, остальные разбираются.
        html = self.html.replace("/fighter-details/1338e2c7480bdf9e", "/fighter-details/zzz", 1)
        parsed = parse_event_detail(html)
        self.assertEqual(len(parsed.fights), 13)
        self.assertEqual(len(parsed.warnings), 1)


class PageTypeTests(unittest.TestCase):
    def test_challenge_page(self):
        html = "<html><head><title>Just a moment...</title></head><body>Checking your browser</body></html>"
        self.assertEqual(detect_page_type(html), "challenge")

    def test_unknown_page(self):
        self.assertEqual(detect_page_type("<html><body>hi</body></html>"), "unknown")


if __name__ == "__main__":
    unittest.main()
