"""Тесты загрузчика. Сеть не используется: вместо неё подставной транспорт, часы и «сон»."""

import unittest

from ufc import config
from ufc.ingest.fetcher import (
    AccessBlocked,
    FetchError,
    PoliteFetcher,
    RobotsDisallowed,
    _RestrictedRedirect,
)

HTML = b"<html><body><table class='b-statistics__table-events'></table></body></html>"
ROBOTS_ALLOW = (200, {"content-type": "text/plain"}, b"User-agent: *\nAllow: /\n")
OK = (200, {"content-type": "text/html; charset=utf-8"}, HTML)
BASE = "https://www.ufcstats.com"


class FakeWorld:
    """Подставные часы, «сон» и транспорт с заранее заданными ответами."""

    def __init__(self, responses):
        self.now = 1000.0
        self.sleeps = []
        self.calls = []  # (время, адрес)
        self.responses = list(responses)

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def transport(self, url, headers, timeout):
        self.calls.append((self.now, url, headers))
        self.now += 0.2  # сам запрос занимает немного времени
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def fetcher(self, **kw):
        return PoliteFetcher(
            transport=self.transport, sleep=self.sleep, clock=self.clock, retry_pauses=(10.0, 30.0), **kw
        )


class FetcherTests(unittest.TestCase):
    def test_delay_floor_enforced(self):
        with self.assertRaises(ValueError):
            PoliteFetcher(delay=1.0)

    def test_honest_user_agent_and_gaps_between_requests(self):
        w = FakeWorld([ROBOTS_ALLOW, OK, OK, OK])
        f = w.fetcher()
        for i in range(3):
            self.assertEqual(f.get(f"{BASE}/page/{i}").status, 200)
        times = [t for t, _, _ in w.calls]
        gaps = [b - a for a, b in zip(times, times[1:])]
        self.assertTrue(all(g >= config.MIN_DELAY_SECONDS - 1e-9 for g in gaps), gaps)
        self.assertEqual(len(w.calls), 4)  # robots.txt + 3 страницы
        self.assertEqual(w.calls[0][1], f"{BASE}/robots.txt")
        agent = w.calls[1][2]["User-Agent"]
        self.assertIn("personal-research", agent)
        self.assertNotIn("Mozilla", agent)

    def test_robots_read_once(self):
        w = FakeWorld([ROBOTS_ALLOW, OK, OK])
        f = w.fetcher()
        f.get(f"{BASE}/a")
        f.get(f"{BASE}/b")
        self.assertEqual(sum(1 for _, u, _ in w.calls if u.endswith("robots.txt")), 1)

    def test_larger_delay_is_respected(self):
        w = FakeWorld([ROBOTS_ALLOW, OK, OK])
        f = w.fetcher(delay=9.0)
        f.get(f"{BASE}/a")
        f.get(f"{BASE}/b")
        gap = w.calls[2][0] - w.calls[1][0]
        self.assertGreaterEqual(gap, 9.0)

    def test_robots_disallow_blocks_that_path_only(self):
        robots = (200, {"content-type": "text/plain"}, b"User-agent: *\nDisallow: /fight-details\n")
        w = FakeWorld([robots, OK])
        f = w.fetcher()
        with self.assertRaises(RobotsDisallowed):
            f.get(f"{BASE}/fight-details/abc")
        self.assertEqual(f.get(f"{BASE}/event-details/abc").status, 200)
        self.assertEqual(len(w.calls), 2)  # запрещённый адрес не запрашивался

    def test_robots_crawl_delay_increases_pause(self):
        robots = (200, {"content-type": "text/plain"}, b"User-agent: *\nCrawl-delay: 12\nAllow: /\n")
        w = FakeWorld([robots, OK, OK])
        f = w.fetcher()
        f.get(f"{BASE}/a")
        f.get(f"{BASE}/b")
        self.assertEqual(f.delay, 12.0)
        self.assertGreaterEqual(w.calls[2][0] - w.calls[1][0], 12.0)

    def test_missing_robots_means_no_restrictions(self):
        w = FakeWorld([(404, {}, b""), OK])
        self.assertEqual(w.fetcher().get(f"{BASE}/a").status, 200)

    def test_unreadable_robots_stops(self):
        w = FakeWorld([(403, {}, b"")])
        with self.assertRaises(AccessBlocked):
            w.fetcher().get(f"{BASE}/a")

    def test_blocking_statuses_stop_immediately_without_retry(self):
        for status in (401, 403, 429, 451, 503):
            with self.subTest(status=status):
                w = FakeWorld([ROBOTS_ALLOW, (status, {"retry-after": "120"}, b"no")])
                with self.assertRaises(AccessBlocked) as ctx:
                    w.fetcher().get(f"{BASE}/a")
                self.assertEqual(len(w.calls), 2)  # robots.txt + один запрос, повторов нет
                self.assertNotIn(10.0, w.sleeps)  # паузы повторов не использовались
                self.assertIn(str(status), str(ctx.exception))

    def test_challenge_page_with_200_stops(self):
        page = b"<html><title>Just a moment...</title><body>Checking your browser</body></html>"
        w = FakeWorld([ROBOTS_ALLOW, (200, {"content-type": "text/html"}, page)])
        with self.assertRaises(AccessBlocked):
            w.fetcher().get(f"{BASE}/a")

    def test_challenge_header_stops(self):
        w = FakeWorld([ROBOTS_ALLOW, (200, {"content-type": "text/html", "cf-mitigated": "challenge"}, HTML)])
        with self.assertRaises(AccessBlocked):
            w.fetcher().get(f"{BASE}/a")

    def test_404_is_a_result_not_an_error(self):
        w = FakeWorld([ROBOTS_ALLOW, (404, {"content-type": "text/html"}, b"nope")])
        result = w.fetcher().get(f"{BASE}/a")
        self.assertEqual((result.status, result.body), (404, None))

    def test_transient_errors_retried_with_pause(self):
        w = FakeWorld([ROBOTS_ALLOW, (500, {}, b""), (502, {}, b""), OK])
        result = w.fetcher().get(f"{BASE}/a")
        self.assertEqual(result.status, 200)
        self.assertEqual(len(w.calls), 4)
        self.assertIn(10.0, w.sleeps)
        self.assertIn(30.0, w.sleeps)
        times = [t for t, _, _ in w.calls]
        self.assertTrue(all(b - a >= config.MIN_DELAY_SECONDS - 1e-9 for a, b in zip(times, times[1:])))

    def test_transient_errors_give_up_after_two_retries(self):
        w = FakeWorld([ROBOTS_ALLOW, (500, {}, b""), (500, {}, b""), (500, {}, b"")])
        with self.assertRaises(FetchError):
            w.fetcher().get(f"{BASE}/a")
        self.assertEqual(len(w.calls), 4)

    def test_network_error_retried(self):
        w = FakeWorld([ROBOTS_ALLOW, FetchError("timeout"), OK])
        self.assertEqual(w.fetcher().get(f"{BASE}/a").status, 200)

    def test_foreign_host_refused_before_any_request(self):
        w = FakeWorld([])
        with self.assertRaises(FetchError):
            w.fetcher().get("https://example.com/page")
        self.assertEqual(w.calls, [])

    def test_non_html_content_rejected(self):
        w = FakeWorld([ROBOTS_ALLOW, (200, {"content-type": "application/json"}, b"{}")])
        with self.assertRaises(FetchError):
            w.fetcher().get(f"{BASE}/a")

    def test_redirect_to_foreign_host_stops(self):
        handler = _RestrictedRedirect()
        with self.assertRaises(AccessBlocked):
            handler.redirect_request(None, None, 301, "Moved", {}, "https://evil.example.org/x")


if __name__ == "__main__":
    unittest.main()
