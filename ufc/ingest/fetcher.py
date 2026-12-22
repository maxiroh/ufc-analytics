"""Аккуратный загрузчик страниц UFCStats.

Правила (все проверяются тестами без обращения к сети):
  * честный User-Agent, никакой маскировки под браузер;
  * пауза между запросами не меньше MIN_DELAY_SECONDS (по умолчанию 5 секунд);
  * перед работой читается robots.txt: запрещённые адреса не загружаются, Crawl-delay учитывается;
  * разрешены только адреса ufcstats.com; перенаправления на другие сайты блокируются;
  * ответы 401/403/429/451/503 и страницы проверки браузера = немедленная остановка всей работы,
    без повторов и без попыток обхода (AccessBlocked);
  * временные сбои (таймаут, 500/502/504) повторяются не более двух раз с нарастающей паузой.
"""

from __future__ import annotations

import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

from ufc import config
from ufc.ingest.parsers import detect_page_type

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 8_000_000
BLOCKING_STATUSES = {401, 403, 429, 451, 503}
RETRYABLE_STATUSES = {500, 502, 504}
RETRY_PAUSES = (10.0, 30.0)  # секунды перед 1-м и 2-м повтором
ROBOTS_URL = "https://www.ufcstats.com/robots.txt"


class AccessBlocked(Exception):
    """Сайт сообщил, что доступ ограничен. Работу нужно остановить полностью."""


class FetchError(Exception):
    """Не удалось загрузить конкретную страницу (временный сбой). Остальные можно пробовать."""


class RobotsDisallowed(Exception):
    """robots.txt запрещает загрузку этого адреса."""


@dataclass
class FetchResult:
    url: str
    status: int  # 200 или 404/410
    body: bytes | None


# ---------------------------------------------------------------------------
# Транспорт: единственное место, где используется сеть
# ---------------------------------------------------------------------------


class _RestrictedRedirect(urllib.request.HTTPRedirectHandler):
    """Следует только за перенаправлениями внутри разрешённых адресов (например, http -> https)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        host = (urlparse(newurl).hostname or "").lower()
        if host not in config.ALLOWED_HOSTS:
            raise AccessBlocked(f"Перенаправление на посторонний адрес запрещено: {host}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urllib_transport(url: str, headers: dict, timeout: float) -> tuple[int, dict, bytes]:
    """Выполняет один GET-запрос. Возвращает (статус, заголовки, тело)."""
    request = urllib.request.Request(url, headers=headers, method="GET")
    opener = urllib.request.build_opener(_RestrictedRedirect)
    try:
        with opener.open(request, timeout=timeout) as response:
            body = response.read(MAX_BODY_BYTES + 1)
            return response.status, {k.lower(): v for k, v in response.headers.items()}, body
    except urllib.error.HTTPError as exc:
        body = exc.read(MAX_BODY_BYTES + 1) if exc.fp else b""
        return exc.code, {k.lower(): v for k, v in exc.headers.items()}, body
    except (FetchError, AccessBlocked):
        raise
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise FetchError(f"Сетевая ошибка: {exc}") from exc


# ---------------------------------------------------------------------------
# Загрузчик
# ---------------------------------------------------------------------------


class PoliteFetcher:
    def __init__(
        self,
        delay: float = config.MIN_DELAY_SECONDS,
        timeout: float = 30.0,
        transport=urllib_transport,
        sleep=time.sleep,
        clock=time.monotonic,
        user_agent: str = config.USER_AGENT,
        retry_pauses: tuple[float, ...] = RETRY_PAUSES,
    ):
        if delay < config.MIN_DELAY_SECONDS:
            raise ValueError(f"Пауза между запросами не может быть меньше {config.MIN_DELAY_SECONDS} с")
        self.delay = delay
        self.timeout = timeout
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self.user_agent = user_agent
        self.retry_pauses = retry_pauses
        self.requests_made = 0
        self._last_request_at: float | None = None
        self._robots: RobotFileParser | None = None

    # -- служебное ---------------------------------------------------------
    def _headers(self) -> dict:
        return {"User-Agent": self.user_agent, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1"}

    def _check_url(self, url: str) -> None:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or (parsed.hostname or "").lower() not in config.ALLOWED_HOSTS:
            raise FetchError(f"Адрес вне разрешённого списка: {url}")

    def _throttle(self) -> None:
        if self._last_request_at is not None:
            wait = self.delay - (self._clock() - self._last_request_at)
            if wait > 0:
                self._sleep(wait)

    def _request(self, url: str) -> tuple[int, dict, bytes]:
        """Один сетевой запрос с соблюдением паузы."""
        self._throttle()
        try:
            result = self._transport(url, self._headers(), self.timeout)
        finally:
            self._last_request_at = self._clock()
            self.requests_made += 1
        status, headers, body = result
        if len(body) > MAX_BODY_BYTES:
            raise FetchError("Ответ слишком большой, загрузка отменена")
        return status, headers, body

    # -- robots.txt --------------------------------------------------------
    def _load_robots(self) -> RobotFileParser:
        if self._robots is not None:
            return self._robots
        status, headers, body = self._request(ROBOTS_URL)
        parser = RobotFileParser()
        if status == 200:
            parser.parse(body.decode("utf-8", errors="replace").splitlines())
        elif status in (404, 410):
            parser.parse([])  # robots.txt нет: ограничений нет
        else:
            raise AccessBlocked(
                f"Не удалось прочитать robots.txt (HTTP {status}). Работа остановлена из осторожности."
            )
        crawl_delay = parser.crawl_delay(self.user_agent) or parser.crawl_delay("*")
        if crawl_delay and float(crawl_delay) > self.delay:
            logger.info("robots.txt просит паузу %s с: используем её", crawl_delay)
            self.delay = float(crawl_delay)
        self._robots = parser
        return parser

    # -- основной метод ----------------------------------------------------
    def get(self, url: str) -> FetchResult:
        self._check_url(url)
        robots = self._load_robots()
        if not robots.can_fetch(self.user_agent, url):
            raise RobotsDisallowed(f"robots.txt запрещает загрузку: {url}")

        attempt = 0
        while True:
            try:
                status, headers, body = self._request(url)
            except FetchError:
                if attempt >= len(self.retry_pauses):
                    raise
                self._sleep(self.retry_pauses[attempt])
                attempt += 1
                continue

            if status in BLOCKING_STATUSES:
                hint = f", Retry-After: {headers['retry-after']}" if "retry-after" in headers else ""
                raise AccessBlocked(f"Сайт ответил HTTP {status}{hint}. Работа остановлена, повторов не будет.")
            if "cf-mitigated" in headers:
                raise AccessBlocked("Сайт показывает проверку браузера. Работа остановлена, обход не выполняется.")
            if status in (404, 410):
                return FetchResult(url, status, None)
            if status in RETRYABLE_STATUSES:
                if attempt >= len(self.retry_pauses):
                    raise FetchError(f"HTTP {status} после {attempt} повторов: {url}")
                self._sleep(self.retry_pauses[attempt])
                attempt += 1
                continue
            if status != 200:
                raise FetchError(f"Неожиданный ответ HTTP {status}: {url}")

            content_type = headers.get("content-type", "")
            if "html" not in content_type.lower():
                raise FetchError(f"Неожиданный тип содержимого {content_type!r}: {url}")
            if headers.get("content-encoding", "identity").lower() not in ("", "identity"):
                raise FetchError(f"Неожиданное сжатие ответа: {headers.get('content-encoding')}")
            text = body.decode("utf-8", errors="replace")
            if detect_page_type(text) == "challenge":
                raise AccessBlocked("Вместо страницы получена проверка браузера. Работа остановлена, обход не выполняется.")
            return FetchResult(url, 200, body)
