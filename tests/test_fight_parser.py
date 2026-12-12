"""Тесты разбора страницы боя и страницы бойца на реальных образцах UFCStats."""

import unittest
from pathlib import Path

from ufc.ingest.fight_parser import check_consistency, parse_fight_page
from ufc.ingest.fighter_parser import parse_fighter_page
from ufc.ingest.parsers import ParseError, parse_event_detail

FIXTURES = Path(__file__).parent / "fixtures"
FIGHT_FILES = ("fight_5round_dec", "fight_ko", "fight_sub")


def read_fixture(name: str) -> str:
    path = FIXTURES / f"{name}.html"
    if not path.exists():
        raise unittest.SkipTest(f"Нет файла {path}")
    return path.read_text(encoding="utf-8")


def line(page, fighter_id, rnd):
    return next(l for l in page.rounds if l.source_fighter_id == fighter_id and l.round_number == rnd)


class FightPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = {n: parse_fight_page(read_fixture(n)) for n in FIGHT_FILES}

    def test_no_warnings_and_consistent(self):
        for name, page in self.pages.items():
            with self.subTest(name):
                self.assertEqual(page.warnings, [])
                self.assertEqual(check_consistency(page), [])

    def test_five_round_decision(self):
        p = self.pages["fight_5round_dec"]
        self.assertEqual(p.source_event_id, "a1bf037613180253")
        # на странице боя первым стоит проигравший: порядок отличается от страницы турнира
        self.assertEqual([f.full_name for f in p.fighters], ["Israel Adesanya", "Roman Kopylov"])
        self.assertEqual([f.outcome for f in p.fighters], ["loss", "win"])
        self.assertEqual(p.fighters[0].nickname, "The Last Stylebender")
        self.assertIsNone(p.fighters[1].nickname)
        self.assertEqual(p.title, "Middleweight Bout")
        self.assertFalse(p.is_title_bout)
        self.assertEqual(p.bonuses, ("PERF",))
        self.assertEqual(p.method_text, "Decision - Unanimous")
        self.assertEqual((p.end_round, p.end_time_seconds), (5, 300))
        self.assertEqual(p.scheduled_rounds, 5)
        self.assertEqual(p.round_minutes, (5, 5, 5, 5, 5))
        self.assertEqual(p.referee, "Marc Goddard")
        self.assertIsNone(p.details)
        self.assertEqual(len(p.rounds), 10)

    def test_round_values_decision(self):
        p = self.pages["fight_5round_dec"]
        adesanya, kopylov = "1338e2c7480bdf9e", "9d83f6da776ff7d6"
        v = line(p, adesanya, 1).values
        self.assertEqual((v["sig_str_landed"], v["sig_str_att"]), (19, 28))
        self.assertEqual((v["head_landed"], v["head_att"]), (2, 10))
        self.assertEqual((v["body_landed"], v["body_att"]), (8, 8))
        self.assertEqual((v["leg_landed"], v["leg_att"]), (9, 10))
        self.assertEqual((v["distance_landed"], v["clinch_landed"], v["ground_landed"]), (19, 0, 0))
        self.assertEqual(v["control_seconds"], 0)
        k5 = line(p, kopylov, 5).values
        self.assertEqual((k5["td_landed"], k5["td_att"]), (3, 3))
        self.assertEqual(k5["control_seconds"], 67)  # 1:07
        self.assertEqual(p.totals[kopylov]["control_seconds"], 112)

    def test_knockout_fight(self):
        p = self.pages["fight_ko"]
        garry, amosov = "442c9011034ae1fd", "f139d6836efd43dd"
        self.assertEqual([f.outcome for f in p.fighters], ["win", "loss"])
        self.assertEqual(p.method_text, "KO/TKO")
        self.assertEqual((p.end_round, p.end_time_seconds), (4, 228))
        self.assertEqual(p.details, "Punches to Head On Ground")
        self.assertEqual(len(p.rounds), 8)
        v = line(p, garry, 4).values
        self.assertEqual((v["head_landed"], v["head_att"]), (21, 35))
        self.assertEqual((v["ground_landed"], v["ground_att"]), (9, 9))
        self.assertEqual(p.totals[amosov]["control_seconds"], 7 * 60 + 21)
        self.assertEqual(p.totals[garry]["control_seconds"], 20)

    def test_submission_fight(self):
        p = self.pages["fight_sub"]
        self.assertEqual([f.full_name for f in p.fighters], ["Bruno Silva", "Jafel Filho"])
        self.assertEqual(p.method_text, "Submission")
        self.assertEqual(p.details, "Triangle Choke From Bottom Guard")
        self.assertEqual((p.end_round, p.end_time_seconds), (1, 203))
        self.assertEqual(p.scheduled_rounds, 3)
        self.assertEqual(len(p.rounds), 2)
        filho = "65adf3856c4d9256"
        v = line(p, filho, 1).values
        self.assertEqual(v["sub_att"], 2)
        self.assertEqual((v["td_landed"], v["td_att"]), (0, 1))

    def test_sums_match_event_page_totals(self):
        """Сумма раундов совпадает с итогами боя на странице турнира (независимый источник)."""
        event = parse_event_detail(read_fixture("event_detail"))
        by_pair = {frozenset(r.source_fighter_id for r in f.fighters): f for f in event.fights}
        for name, page in self.pages.items():
            fight = by_pair[frozenset(f.source_fighter_id for f in page.fighters)]
            for side, ref in enumerate(fight.fighters):
                fid = ref.source_fighter_id
                rounds = [l.values for l in page.rounds if l.source_fighter_id == fid]
                with self.subTest(name=name, fighter=ref.full_name):
                    self.assertEqual(sum(r["knockdowns"] for r in rounds), fight.event_totals["kd"][side])
                    self.assertEqual(sum(r["sig_str_landed"] for r in rounds), fight.event_totals["sig_str"][side])
                    self.assertEqual(sum(r["td_landed"] for r in rounds), fight.event_totals["td"][side])
                    self.assertEqual(sum(r["sub_att"] for r in rounds), fight.event_totals["sub_att"][side])

    def test_event_page_results_match_fight_page(self):
        event = parse_event_detail(read_fixture("event_detail"))
        by_pair = {frozenset(r.source_fighter_id for r in f.fighters): f for f in event.fights}
        for page in self.pages.values():
            fight = by_pair[frozenset(f.source_fighter_id for f in page.fighters)]
            expected = {r.source_fighter_id: o for r, o in zip(fight.fighters, fight.outcomes)}
            for pf in page.fighters:
                self.assertEqual(pf.outcome, expected[pf.source_fighter_id])

    def test_wrong_page_rejected(self):
        with self.assertRaises(ParseError):
            parse_fight_page(read_fixture("event_detail"))

    # ---- SYNTHETIC: изменённые копии реальной страницы ----
    def test_synthetic_inconsistent_totals_detected(self):
        html = read_fixture("fight_ko")
        # меняем итог значимых ударов у Гарри: 50 -> 51. Сумма раундов (50) перестаёт совпадать с итогом.
        self.assertIn("50 of 91", html)
        bad = parse_fight_page(html.replace("50 of 91", "51 of 91", 1))
        problems = check_consistency(bad)
        self.assertTrue(any("sig_str_landed" in p and "51" in p for p in problems), problems)

    def test_synthetic_disagreeing_tables_warn(self):
        html = read_fixture("fight_ko")
        # первое вхождение '7 of 20' находится в таблице «итоги по раундам»; таблица зон остаётся прежней
        bad = parse_fight_page(html.replace(">7 of 20<", ">8 of 20<", 1))
        self.assertTrue(any("не совпадает" in w for w in bad.warnings), bad.warnings)

    def test_synthetic_missing_zone_table_gives_none_not_zero(self):
        html = read_fixture("fight_sub")
        head = html.index("<th class=\"b-fight-details__table-col\">Head</th>")
        # отрезаем всё начиная с таблицы зон: остаются только итоги по раундам
        section_start = html.rfind("<section", 0, head)
        trimmed = html[:section_start] + "</div></section></body></html>"
        page = parse_fight_page(trimmed)
        v = page.rounds[0].values
        self.assertIsNone(v["head_landed"])
        self.assertIsNotNone(v["sig_str_landed"])


class FighterPageTests(unittest.TestCase):
    def test_profile(self):
        p = parse_fighter_page(read_fixture("fighter"))
        self.assertEqual(p.full_name, "Roman Kopylov")
        self.assertEqual(p.candidate_ids, {"9d83f6da776ff7d6"})
        self.assertEqual(p.height_cm, 182.9)  # 6' 0"
        self.assertEqual(p.reach_cm, 190.5)  # 75"
        self.assertEqual(p.weight_lbs, 185.0)
        self.assertEqual(p.stance, "Southpaw")
        self.assertEqual(p.date_of_birth, "1992-05-04")
        self.assertEqual(p.warnings, [])

    def test_missing_values_are_none(self):
        html = read_fixture("fighter")
        html = html.replace("75&quot;", "--").replace("Southpaw", "--")
        p = parse_fighter_page(html)
        self.assertIsNone(p.reach_cm)
        self.assertIsNone(p.stance)
        self.assertEqual(p.warnings, [])

    def test_unparseable_value_warns(self):
        html = read_fixture("fighter").replace("185 lbs.", "heavy")
        p = parse_fighter_page(html)
        self.assertIsNone(p.weight_lbs)
        self.assertTrue(any("вес" in w for w in p.warnings))

    def test_wrong_page_rejected(self):
        with self.assertRaises(ParseError):
            parse_fighter_page(read_fixture("event_detail"))


if __name__ == "__main__":
    unittest.main()
