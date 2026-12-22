"""Проверка настоящего сетевого транспорта на локальном тестовом сервере (интернет не нужен)."""

import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from ufc.ingest.fetcher import AccessBlocked, FetchError, urllib_transport


class Handler(BaseHTTPRequestHandler):
    seen_agents = []

    def do_GET(self):
        Handler.seen_agents.append(self.headers.get("User-Agent"))
        if self.path == "/ok":
            body = b"<html><body>hello</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/missing":
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/forbidden":
            self.send_response(403)
            self.send_header("Retry-After", "60")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif self.path == "/redirect":
            self.send_response(301)
            self.send_header("Location", "http://other.example.org/x")
            self.send_header("Content-Length", "0")
            self.end_headers()

    def log_message(self, *args):
        pass


class TransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def url(self, path):
        return f"http://127.0.0.1:{self.port}{path}"

    def test_ok_and_headers(self):
        status, headers, body = urllib_transport(self.url("/ok"), {"User-Agent": "ufc-test-agent"}, 5)
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertEqual(body, b"<html><body>hello</body></html>")
        self.assertIn("ufc-test-agent", Handler.seen_agents)

    def test_error_statuses_returned_not_raised(self):
        self.assertEqual(urllib_transport(self.url("/missing"), {}, 5)[0], 404)
        status, headers, _ = urllib_transport(self.url("/forbidden"), {}, 5)
        self.assertEqual((status, headers["retry-after"]), (403, "60"))

    def test_redirect_to_other_host_blocked(self):
        with self.assertRaises(AccessBlocked):
            urllib_transport(self.url("/redirect"), {}, 5)

    def test_connection_refused_is_fetch_error(self):
        with self.assertRaises(FetchError):
            urllib_transport("http://127.0.0.1:9/none", {}, 2)


if __name__ == "__main__":
    unittest.main()
