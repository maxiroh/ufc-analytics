"""Тесты пошаговой загрузки. «Сайт» подставной: отдаёт сохранённые страницы из tests/fixtures/."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from ufc.cli import main
from ufc.db import apply_migrations, connect
from ufc.ingest.fetcher import PoliteFetcher
from ufc.ingest.sync import EVENTS_LIST_URL, SITE, plan_tasks, run_sync

FIXTURES = Path(__file__).parent / "fixtures"
HTML_HEADERS = {"content-type": "text/html; charset=utf-8"}
ROBOTS = (200, {"content-type": "text/plain"}, b"User-agent: *\nAllow: /\n")

PAGES = {
    EVENTS_LIST_URL: "events_completed",
    f"{SITE}/event-details/a1bf037613180253": "event_detail",
    f"{SITE}/fight-details/87d213d3fe0bfe05": "fight_5round_dec",
    f"{SITE}/fight-details/31241b65fa0fe5a4": "fight_ko",
    f"{SITE}/fight-details/c9ebf0a49e7c2d75": "fight_sub",
    f"{SITE}/fighter-details/9d83f6da776ff7d6": "fighter",
}


class FakeSite:
    def __init__(self, overrides=None, block_after=None):
        self.requests = []
        self.overrides = overrides or {}
        self.block_after = block_after  # после скольких запросов отвечать 403
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds

    def transport(self, url, headers, timeout):
        self.requests.append(url)
        self.now += 0.1
        if url.endswith("/robots.txt"):
            return ROBOTS
        if self.block_after is not None and len(self.requests) > self.block_after:
            return 403, {}, b"forbidden"
        name = self.overrides.get(url, PAGES.get(url))
        if name is None:
            return 404, HTML_HEADERS, b"not found"
        return 200, HTML_HEADERS, (FIXTURES / f"{name}.html").read_bytes()

    def fetcher(self):
        return PoliteFetcher(transport=self.transport, sleep=self.sleep, clock=self.clock)


class SyncTests(unittest.TestCase):
    def setUp(self):
        for name in set(PAGES.values()):
            if not (FIXTURES / f"{name}.html").exists():
                raise unittest.SkipTest(f"Нет файла {name}.html в tests/fixtures/")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.raw = Path(self.tmp.name) / "raw"
        self.conn = connect(":memory:")
        self.addCleanup(self.conn.close)
        apply_migrations(self.conn)
        self.log_lines = []

    def run_target(self, target, site, **kw):
        return run_sync(self.conn, target, site.fetcher(), raw_dir=self.raw, log=self.log_lines.append, **kw)

    def count(self, table):
        return self.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    def full_chain(self, site):
        self.run_target("events", site)
        self.run_target("event-pages", site, limit=30)
        self.run_target("fights", site, limit=30)
        self.run_target("fighters", site, limit=30)

    def test_events_list(self):
        site = FakeSite()
        report = self.run_target("events", site)
        self.assertEqual((report.imported, report.failed, report.stopped_reason), (1, 0, None))
        self.assertEqual(self.count("events"), 25)
        self.assertEqual(site.requests, [f"{SITE}/robots.txt", EVENTS_LIST_URL])
        row = self.conn.execute("SELECT http_status FROM raw_pages WHERE url = ?", (EVENTS_LIST_URL,)).fetchone()
        self.assertEqual(row[0], 200)  # у скачанной страницы записан настоящий адрес

    def test_events_list_not_refetched_when_fresh(self):
        site = FakeSite()
        self.run_target("events", site)
        again = FakeSite()
        report = self.run_target("events", again)
        self.assertEqual(again.requests, [])
        self.assertEqual(report.imported, 0)
        forced = self.run_target("events", again, force=True)
        self.assertEqual(forced.imported, 1)

    def test_event_pages_newest_first_and_404_remembered(self):
        site = FakeSite()
        self.run_target("events", site)
        site2 = FakeSite()
        report = self.run_target("event-pages", site2, limit=3)
        # самый свежий завершённый турнир существует на «сайте», два следующих нет
        self.assertEqual(report.planned, 3)
        self.assertEqual((report.imported, report.missing), (1, 2))
        self.assertEqual(self.count("fights"), 14)
        self.assertEqual(site2.requests[1], f"{SITE}/event-details/a1bf037613180253")
        # повторный запуск не трогает уже известные и «не найденные» адреса
        site3 = FakeSite()
        report3 = self.run_target("event-pages", site3, limit=3)
        self.assertEqual(report3.missing + report3.imported, 3)
        self.assertNotIn(f"{SITE}/event-details/a1bf037613180253", site3.requests)
        known_missing = {u for u in site2.requests if "event-details" in u and u.endswith("a1bf037613180253") is False}
        self.assertFalse(known_missing & set(site3.requests))

    def test_upcoming_event_is_not_requested(self):
        self.run_target("events", FakeSite())
        tasks = plan_tasks(self.conn, "event-pages", 100)
        self.assertNotIn("fa2fca260beeb9c0", [t.event_id for t in tasks])

    def test_full_chain_and_resume(self):
        site = FakeSite()
        self.full_chain(site)
        self.assertEqual(self.count("round_stats"), 20)
        self.assertEqual(self.count("metric_observations"), 3)
        profile = self.conn.execute(
            "SELECT reach_cm FROM fighters WHERE source_fighter_id = '9d83f6da776ff7d6'"
        ).fetchone()[0]
        self.assertEqual(profile, 190.5)
        # всё, что можно было загрузить, загружено: повторный запуск ничего не запрашивает
        again = FakeSite()
        for target in ("event-pages", "fights", "fighters"):
            report = self.run_target(target, again, limit=100)
            self.assertEqual(report.imported, 0)
        self.assertEqual([u for u in again.requests if "ufcstats.com/fight" in u], [])

    def test_fights_without_page_marked_missing_not_retried(self):
        site = FakeSite()
        self.run_target("events", site)
        self.run_target("event-pages", site, limit=1)
        report = self.run_target("fights", FakeSite(), limit=30)
        self.assertEqual((report.imported, report.missing), (3, 11))
        second = FakeSite()
        report2 = self.run_target("fights", second, limit=30)
        self.assertEqual(report2.planned, 0)
        self.assertEqual(second.requests, [])

    def test_stops_completely_on_block_and_keeps_earlier_work(self):
        site = FakeSite()
        self.run_target("events", site)
        self.run_target("event-pages", site, limit=1)
        # robots.txt + первая страница боя проходят, на втором запросе страницы приходит 403
        blocking = FakeSite(block_after=2)
        report = self.run_target("fights", blocking, limit=30)
        self.assertIn("ДОСТУП ОГРАНИЧЕН", report.stopped_reason or "")
        self.assertEqual(report.imported, 1)
        self.assertEqual(len(blocking.requests), 3)  # после блокировки новых запросов нет
        self.assertEqual(self.count("round_stats"), 10)

    def test_wrong_page_served_for_fight_address_is_rejected(self):
        self.run_target("events", FakeSite())
        self.run_target("event-pages", FakeSite(), limit=1)
        # по адресу боя 31241b65fa0fe5a4 (KO) «сайт» отдаёт страницу другого боя
        site = FakeSite(overrides={f"{SITE}/fight-details/31241b65fa0fe5a4": "fight_sub"})
        report = self.run_target("fights", site, limit=30)
        self.assertGreaterEqual(report.failed, 1)
        ko_rows = self.conn.execute(
            "SELECT COUNT(*) FROM round_stats r JOIN fights f ON f.id = r.fight_id "
            "WHERE f.source_fight_id = '31241b65fa0fe5a4'"
        ).fetchone()[0]
        self.assertEqual(ko_rows, 0)
        self.assertTrue((self.raw / "_failed").exists())

    def test_three_import_failures_in_a_row_stop_the_run(self):
        self.run_target("events", FakeSite())
        self.run_target("event-pages", FakeSite(), limit=1)
        ids = [r[0] for r in self.conn.execute("SELECT source_fight_id FROM fights")]
        garbage = {f"{SITE}/fight-details/{i}": "events_completed" for i in ids}  # всюду страница другого типа
        report = self.run_target("fights", FakeSite(overrides=garbage), limit=30)
        self.assertEqual(report.failed, 3)
        self.assertIn("ошибки импорта подряд", report.stopped_reason)

    def test_oldest_first_order(self):
        self.run_target("events", FakeSite())
        newest = plan_tasks(self.conn, "event-pages", 2)
        oldest = plan_tasks(self.conn, "event-pages", 2, oldest_first=True)
        self.assertNotEqual([t.event_id for t in newest], [t.event_id for t in oldest])


class CliSyncTests(unittest.TestCase):
    def test_dry_run_makes_no_requests_and_delay_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "t.db")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["init-db", "--db", db]), 0)
                code = main(["sync", "events", "--dry-run", "--db", db])
                low = main(["sync", "events", "--delay", "1", "--db", db])
            text = out.getvalue()
            self.assertEqual(code, 0)
            self.assertIn("Пробный запуск", text)
            self.assertIn("Ничего не загружено", text)
            self.assertEqual(low, 1)
            self.assertIn("не может быть меньше", text)


if __name__ == "__main__":
    unittest.main()
