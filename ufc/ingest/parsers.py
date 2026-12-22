"""Чистые функции разбора HTML страниц UFCStats.

Парсеры ничего не скачивают и не пишут в базу: на вход HTML-текст, на выход структуры
из ufc/ingest/models.py. Поэтому их легко проверять тестами на сохранённых страницах.
Проблемы отдельных строк не останавливают разбор всей страницы: они попадают в warnings.
"""

from __future__ import annotations

import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from ufc.ingest.models import (
    EventSummary,
    FighterRef,
    FightRow,
    ParsedEventDetail,
    ParsedEventsList,
)

BASE_URL = "https://www.ufcstats.com"  # сайт перенаправляет сюда с http://ufcstats.com

_HEX_ID = r"[0-9a-f]{16}"
_EVENT_HREF = re.compile(rf"/event-details/({_HEX_ID})/?$")
_FIGHT_HREF = re.compile(rf"/fight-details/({_HEX_ID})/?$")
_FIGHTER_HREF = re.compile(rf"/fighter-details/({_HEX_ID})/?$")

_MONTHS = {
    name: i
    for i, name in enumerate(
        [
            "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december",
        ],
        start=1,
    )
}

_SHORT_MONTHS = {name[:3]: number for name, number in _MONTHS.items()} | {"sept": 9}

_OUTCOME_BY_FLAG = {
    "win": ("win", "loss"),
    "loss": ("loss", "win"),
    "draw": ("draw", "draw"),
    "nc": ("no_contest", "no_contest"),
}

_CHALLENGE_MARKERS = (
    "just a moment",
    "checking your browser",
    "cf-browser-verification",
    "challenge-platform",
    "attention required",
    "enable javascript and cookies",
)


class ParseError(ValueError):
    """Страница не похожа на ожидаемую: дальше разбирать нельзя."""


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def parse_date(text: str | None) -> str | None:
    """'December 05, 2026' -> '2026-12-05'. Не зависит от языковых настроек системы."""
    match = re.match(r"^([A-Za-z]+)\s+(\d{1,2}),\s*(\d{4})$", _clean(text))
    if not match:
        return None
    word = match.group(1).lower()
    # Сайт пишет даты рождения сокращённо ('Jul 13, 1978'), даты турниров полностью.
    month = _MONTHS.get(word) or _SHORT_MONTHS.get(word)
    if month is None:
        return None
    day, year = int(match.group(2)), int(match.group(3))
    if not 1 <= day <= 31:
        return None
    return f"{year:04d}-{month:02d}-{day:02d}"


def parse_clock(text: str | None) -> int | None:
    """'3:48' -> 228 секунд."""
    match = re.match(r"^(\d{1,2}):(\d{2})$", _clean(text))
    if not match:
        return None
    minutes, seconds = int(match.group(1)), int(match.group(2))
    if seconds > 59:
        return None
    return minutes * 60 + seconds


def _to_int(text: str | None) -> int | None:
    value = _clean(text)
    return int(value) if value.isdigit() else None


def detect_page_type(html: str) -> str:
    """Определяет тип страницы: events_list, event_detail, fight_detail, fighter_detail, challenge или unknown."""
    # Порядок важен: страница бойца тоже содержит таблицу боёв «как у турнира».
    if "b-content__title-record" in html:
        return "fighter_detail"
    if "b-fight-details__persons" in html:
        return "fight_detail"
    if "b-statistics__table-events" in html:
        return "events_list"
    if "b-fight-details__table_type_event-details" in html:
        return "event_detail"
    lowered = html.lower()
    if any(marker in lowered for marker in _CHALLENGE_MARKERS):
        return "challenge"
    return "unknown"


def parse_events_list(html: str, default_status: str = "completed") -> ParsedEventsList:
    """Разбирает страницу списка турниров (завершённые или предстоящие)."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.select_one("table.b-statistics__table-events")
    if table is None:
        raise ParseError("Не найдена таблица турниров: это не страница списка UFCStats.")

    events: list[EventSummary] = []
    warnings: list[str] = []
    seen: set[str] = set()

    for tr in table.select("tbody tr"):
        link = tr.select_one('a[href*="/event-details/"]')
        if link is None:
            continue  # пустая строка-разделитель
        href = link.get("href", "")
        match = _EVENT_HREF.search(href)
        if not match:
            warnings.append(f"Пропущена строка с неожиданной ссылкой: {href!r}")
            continue
        event_id = match.group(1)
        if event_id in seen:
            warnings.append(f"Повторный турнир на странице пропущен: {event_id}")
            continue

        name = _clean(link.get_text())
        if not name:
            warnings.append(f"Пропущен турнир без названия: {event_id}")
            continue

        date_tag = tr.select_one(".b-statistics__date")
        raw_date = _clean(date_tag.get_text()) if date_tag else ""
        event_date = parse_date(raw_date)
        if raw_date and event_date is None:
            warnings.append(f"Не удалось разобрать дату {raw_date!r} у турнира {name!r}")

        cells = tr.find_all("td", recursive=False)
        location = _clean(cells[1].get_text()) if len(cells) > 1 else ""

        is_next = any(
            (img.get("alt") or "").strip().lower() == "next" for img in tr.select("img")
        )
        seen.add(event_id)
        events.append(
            EventSummary(
                source_event_id=event_id,
                name=name,
                event_date=event_date,
                location=location or None,
                status="upcoming" if is_next else default_status,
                url=urljoin(BASE_URL, href),
            )
        )

    if not events:
        raise ParseError("В таблице нет ни одного турнира.")
    return ParsedEventsList(events=events, warnings=warnings)


def _split_weight_class(raw: str) -> tuple[str | None, bool]:
    """'UFC Lightweight Title Bout' -> ('Lightweight', True). Обычный класс остаётся как есть."""
    text = _clean(raw)
    if not text:
        return None, False
    is_title = "title" in text.lower()
    if is_title:
        text = re.sub(r"\b(UFC|Interim|Title Bout|Title)\b", "", text, flags=re.IGNORECASE)
        text = _clean(text)
    return (text or None), is_title


def _cell_paragraphs(td) -> list[str]:
    return [_clean(p.get_text(" ")) for p in td.select("p")]


def parse_event_detail(html: str) -> ParsedEventDetail:
    """Разбирает страницу одного турнира: шапка и список боёв."""
    soup = BeautifulSoup(html, "html.parser")

    title = soup.select_one(".b-content__title-highlight")
    if title is None:
        raise ParseError("Не найдено название турнира: это не страница турнира UFCStats.")
    name = _clean(title.get_text())

    event_date = None
    location = None
    for li in soup.select("li.b-list__box-list-item"):
        label_tag = li.select_one(".b-list__box-item-title")
        if label_tag is None:
            continue
        label_text = _clean(label_tag.get_text())
        full = _clean(li.get_text(" "))
        value = _clean(full[len(label_text):]) if full.startswith(label_text) else full
        label = label_text.rstrip(":").lower()
        if label == "date":
            event_date = parse_date(value)
        elif label == "location":
            location = value or None

    table = soup.select_one("table.b-fight-details__table_type_event-details")
    if table is None:
        raise ParseError("Не найдена таблица боёв турнира.")

    headers = [_clean(th.get_text()).lower() for th in table.select("thead th")]
    required = ["w/l", "fighter", "weight class", "method", "round", "time"]
    missing = [h for h in required if h not in headers]
    if missing:
        raise ParseError(f"В таблице боёв нет ожидаемых колонок: {', '.join(missing)}")
    col = {h: i for i, h in enumerate(headers)}

    fights: list[FightRow] = []
    warnings: list[str] = []
    seen_fights: set[str] = set()
    position = 0

    for tr in table.select("tbody tr"):
        href = tr.get("data-href") or ""
        if not _FIGHT_HREF.search(href):
            link = tr.select_one('a[href*="/fight-details/"]')
            href = link.get("href", "") if link else ""
        fight_match = _FIGHT_HREF.search(href)
        if not fight_match:
            continue  # не строка боя
        position += 1
        fight_id = fight_match.group(1)

        cells = tr.find_all("td", recursive=False)
        if len(cells) != len(headers):
            warnings.append(f"Бой {fight_id}: число колонок {len(cells)} не совпадает с заголовком")
            continue
        if fight_id in seen_fights:
            warnings.append(f"Бой {fight_id}: повтор на странице пропущен")
            continue

        fighter_links = cells[col["fighter"]].select('a[href*="/fighter-details/"]')
        refs: list[FighterRef] = []
        for a in fighter_links:
            m = _FIGHTER_HREF.search(a.get("href", ""))
            fighter_name = _clean(a.get_text())
            if m and fighter_name:
                refs.append(
                    FighterRef(m.group(1), fighter_name, urljoin(BASE_URL, a.get("href", "")))
                )
        if len(refs) != 2 or refs[0].source_fighter_id == refs[1].source_fighter_id:
            warnings.append(f"Бой {fight_id}: не удалось определить двух разных бойцов, пропущен")
            continue

        flag_tag = cells[col["w/l"]].select_one(".b-flag__text")
        flag = _clean(flag_tag.get_text()).lower() if flag_tag else ""
        if flag in _OUTCOME_BY_FLAG:
            outcomes = _OUTCOME_BY_FLAG[flag]
        else:
            outcomes = (None, None)
            if flag and flag != "next":
                warnings.append(f"Бой {fight_id}: неизвестная отметка результата {flag!r}")

        weight_cell = cells[col["weight class"]]
        weight_paragraphs = _cell_paragraphs(weight_cell)
        weight_class, is_title = _split_weight_class(weight_paragraphs[0] if weight_paragraphs else "")
        bonuses = tuple(
            (img.get("alt") or "").strip().upper()
            for img in weight_cell.select("img")
            if (img.get("alt") or "").strip()
        )

        method_paragraphs = _cell_paragraphs(cells[col["method"]])
        method = method_paragraphs[0] if method_paragraphs and method_paragraphs[0] else None
        method_detail = method_paragraphs[1] if len(method_paragraphs) > 1 and method_paragraphs[1] else None

        round_paragraphs = _cell_paragraphs(cells[col["round"]])
        end_round = _to_int(round_paragraphs[0]) if round_paragraphs else None
        if end_round is not None and not 1 <= end_round <= 5:
            warnings.append(f"Бой {fight_id}: раунд {end_round} вне диапазона 1-5, значение отброшено")
            end_round = None

        time_paragraphs = _cell_paragraphs(cells[col["time"]])
        end_time = parse_clock(time_paragraphs[0]) if time_paragraphs else None
        if end_time is not None and end_time > 300:
            warnings.append(f"Бой {fight_id}: время {end_time} с больше 300, значение отброшено")
            end_time = None

        totals: dict[str, tuple[int | None, int | None]] = {}
        for header, key in (("kd", "kd"), ("str", "sig_str"), ("td", "td"), ("sub", "sub_att")):
            if header in col:
                values = _cell_paragraphs(cells[col[header]])
                if len(values) == 2:
                    totals[key] = (_to_int(values[0]), _to_int(values[1]))

        seen_fights.add(fight_id)
        fights.append(
            FightRow(
                source_fight_id=fight_id,
                url=urljoin(BASE_URL, href),
                bout_order=position,
                fighters=(refs[0], refs[1]),
                outcomes=outcomes,
                weight_class=weight_class,
                is_title_bout=is_title,
                method=method,
                method_detail=method_detail,
                end_round=end_round,
                end_time_seconds=end_time,
                bonuses=bonuses,
                event_totals=totals,
            )
        )

    return ParsedEventDetail(
        name=name, event_date=event_date, location=location, fights=fights, warnings=warnings
    )
