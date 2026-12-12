"""Разбор страницы бойца (fighter-details): рост, размах, стойка, дата рождения.

Намеренно НЕ читаем «карьерную статистику» со страницы (SLpM, Str. Acc. и т.д.):
эти числа актуальны на сегодня и для исторических боёв дали бы утечку данных из будущего.
Мы пересчитываем такие показатели сами из боёв до нужной даты.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from ufc.ingest.models import ParsedFighterPage
from ufc.ingest.parsers import ParseError, _clean, parse_date

_FIGHTER_HREF = re.compile(r"/fighter-details/([0-9a-f]{16})/?$")
_MISSING = {"", "--", "---"}


def _height_cm(text: str) -> float | None:
    m = re.match(r"^(\d+)'\s*(\d+)\"?$", text)
    if not m:
        return None
    inches = int(m.group(1)) * 12 + int(m.group(2))
    return round(inches * 2.54, 1)


def _reach_cm(text: str) -> float | None:
    m = re.match(r"^(\d+(?:\.\d+)?)\"?$", text)
    return round(float(m.group(1)) * 2.54, 1) if m else None


def _weight_lbs(text: str) -> float | None:
    m = re.match(r"^(\d+(?:\.\d+)?)\s*lbs?\.?$", text, re.IGNORECASE)
    return float(m.group(1)) if m else None


def parse_fighter_page(html: str) -> ParsedFighterPage:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.select_one(".b-content__title-highlight")
    if title is None or soup.select_one(".b-content__title-record") is None:
        raise ParseError("Не найдено имя бойца: это не страница бойца UFCStats.")
    name = _clean(title.get_text())
    warnings: list[str] = []

    nick_tag = soup.select_one(".b-content__Nickname")
    nickname = _clean(nick_tag.get_text()).strip('"“” ') if nick_tag else ""

    raw: dict[str, str] = {}
    for li in soup.select("li.b-list__box-list-item"):
        label_tag = li.select_one(".b-list__box-item-title")
        if label_tag is None:
            continue
        label_text = _clean(label_tag.get_text())
        full = _clean(li.get_text(" "))
        value = _clean(full[len(label_text):]) if full.startswith(label_text) else full
        raw[label_text.rstrip(":").lower()] = value

    def pick(key: str, convert, human: str):
        value = raw.get(key)
        if value is None or value in _MISSING:
            return None
        result = convert(value)
        if result is None:
            warnings.append(f"Не удалось разобрать {human}: {value!r}")
        return result

    height = pick("height", _height_cm, "рост")
    reach = pick("reach", _reach_cm, "размах рук")
    weight = pick("weight", _weight_lbs, "вес")
    dob = pick("dob", parse_date, "дату рождения")
    stance_raw = raw.get("stance", "")
    stance = stance_raw if stance_raw not in _MISSING else None

    # Идентификатор самого бойца в странице не указан: он есть в каждой строке истории боёв.
    candidate_ids: set[str] | None = None
    for tr in soup.select("table.b-fight-details__table tbody tr"):
        ids = {
            m.group(1)
            for a in tr.select('td a[href*="/fighter-details/"]')
            if (m := _FIGHTER_HREF.search(a.get("href", "")))
        }
        if not ids:
            continue
        candidate_ids = ids if candidate_ids is None else candidate_ids & ids
    return ParsedFighterPage(
        full_name=name,
        nickname=nickname or None,
        height_cm=height,
        weight_lbs=weight,
        reach_cm=reach,
        stance=stance,
        date_of_birth=dob,
        candidate_ids=candidate_ids or set(),
        warnings=warnings,
    )
