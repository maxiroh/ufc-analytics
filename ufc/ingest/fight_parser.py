"""Разбор страницы одного боя (fight-details): раунды, удары по зонам и позициям, контроль.

Важные особенности реальной разметки (проверены на сохранённых страницах):
  * Порядок бойцов на странице боя может отличаться от страницы турнира,
    поэтому бойцов всегда сопоставляем по идентификатору из ссылки, а не по позиции.
  * В таблице «по раундам» заголовки колонок содержат опечатку (две колонки «Td %»),
    поэтому колонки читаем по позиции и проверяем формат значений.
  * В странице нет собственного идентификатора боя: бой ищется по турниру и паре бойцов.
"""

from __future__ import annotations

import re

from bs4 import BeautifulSoup

from ufc.ingest.models import (
    PageFighter,
    ParsedFightPage,
    RoundLine,
    STAT_FIELDS,
)
from ufc.ingest.parsers import ParseError, _clean, parse_clock

_HEX_ID = r"[0-9a-f]{16}"
_EVENT_HREF = re.compile(rf"/event-details/({_HEX_ID})/?$")
_FIGHTER_HREF = re.compile(rf"/fighter-details/({_HEX_ID})/?$")
_OF = re.compile(r"^(\d+)\s+of\s+(\d+)$")
_ROUND_HEADER = re.compile(r"^Round\s+(\d+)$", re.IGNORECASE)

_RESULT_BY_STATUS = {"w": "win", "l": "loss", "d": "draw", "nc": "no_contest"}

# Позиции колонок: (индекс, поля). 'of' = "N of M" -> (landed, att).
_TOTALS_COLUMNS = [
    (1, "int", "knockdowns"),
    (2, "of", "sig_str"),
    (4, "of", "total_str"),
    (5, "of", "td"),
    (7, "int", "sub_att"),
    (8, "int", "reversals"),
    (9, "clock", "control_seconds"),
]
_SIGSTR_COLUMNS = [
    (1, "of", "sig_str"),
    (3, "of", "head"),
    (4, "of", "body"),
    (5, "of", "leg"),
    (6, "of", "distance"),
    (7, "of", "clinch"),
    (8, "of", "ground"),
]


def _to_of(text: str) -> tuple[int | None, int | None]:
    m = _OF.match(_clean(text))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def _to_int(text: str) -> int | None:
    t = _clean(text)
    return int(t) if t.isdigit() else None


def _convert(kind: str, key: str, text: str) -> dict:
    if kind == "of":
        landed, att = _to_of(text)
        return {f"{key}_landed": landed, f"{key}_att": att}
    if kind == "int":
        return {key: _to_int(text)}
    return {key: parse_clock(text)}  # 'clock'


def _classify_table(table) -> str | None:
    headers = [_clean(th.get_text()).lower() for th in table.select("thead th")]
    if "kd" in headers:
        return "totals"
    if "head" in headers and "ground" in headers:
        return "sigstr"
    return None


def _iter_rows(table):
    """Выдаёт (номер_раунда | None, строка_с_данными), отслеживая заголовки 'Round N'."""
    current: int | None = None
    for tbody in table.select("tbody"):
        th = tbody.select_one("th")
        if th is not None:
            m = _ROUND_HEADER.match(_clean(th.get_text()))
            if m:
                current = int(m.group(1))
                continue
        for tr in tbody.find_all("tr"):
            if tr.find_all("td", recursive=False):
                yield current, tr


def parse_fight_page(html: str) -> ParsedFightPage:
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[str] = []

    persons = soup.select(".b-fight-details__person")
    if len(persons) != 2:
        raise ParseError("Не найдены два бойца: это не страница боя UFCStats.")

    fighters: list[PageFighter] = []
    for div in persons:
        link = div.select_one('a[href*="/fighter-details/"]')
        m = _FIGHTER_HREF.search(link.get("href", "")) if link else None
        if not m:
            raise ParseError("У одного из бойцов нет корректной ссылки.")
        status = div.select_one(".b-fight-details__person-status")
        nick = div.select_one(".b-fight-details__person-title")
        nickname = _clean(nick.get_text()).strip('"“” ') if nick else ""
        fighters.append(
            PageFighter(
                source_fighter_id=m.group(1),
                full_name=_clean(link.get_text()),
                nickname=nickname or None,
                outcome=_RESULT_BY_STATUS.get(_clean(status.get_text()).lower()) if status else None,
            )
        )
    if fighters[0].source_fighter_id == fighters[1].source_fighter_id:
        raise ParseError("Оба бойца имеют одинаковый идентификатор.")

    event_link = soup.select_one('h2.b-content__title a[href*="/event-details/"]')
    em = _EVENT_HREF.search(event_link.get("href", "")) if event_link else None
    event_id = em.group(1) if em else None
    if event_id is None:
        warnings.append("Не найдена ссылка на турнир в заголовке страницы.")

    title_tag = soup.select_one(".b-fight-details__fight-title")
    title = _clean(title_tag.get_text()) if title_tag else None
    bonuses = tuple(
        (img.get("alt") or "").strip().upper()
        for img in (title_tag.select("img") if title_tag else [])
        if (img.get("alt") or "").strip()
    )
    is_title = bool(title and "title" in title.lower())

    # Блок «Method / Round / Time / Time format / Referee» и строка «Details».
    fields: dict[str, str] = {}
    details: str | None = None
    paragraphs = soup.select(".b-fight-details__content p.b-fight-details__text")
    for p in paragraphs:
        first_label = p.select_one(".b-fight-details__label")
        label_text = _clean(first_label.get_text()).rstrip(":").lower() if first_label else ""
        if label_text == "details":
            if p.select("span"):
                continue  # судейские записки (решение): пока не используем
            text = _clean(p.get_text(" "))
            text = re.sub(r"^Details:\s*", "", text)
            details = text or None
            continue
        for item in p.select(".b-fight-details__text-item_first, .b-fight-details__text-item"):
            label = item.select_one(".b-fight-details__label")
            if label is None:
                continue
            key = _clean(label.get_text()).rstrip(":").lower()
            value = _clean(item.get_text(" "))
            value = _clean(value[len(_clean(label.get_text())):])
            fields[key] = value

    end_round = _to_int(fields.get("round", ""))
    if end_round is not None and not 1 <= end_round <= 5:
        warnings.append(f"Раунд окончания {end_round} вне диапазона 1-5.")
        end_round = None
    end_time = parse_clock(fields.get("time"))

    time_format = fields.get("time format") or None
    scheduled_rounds = None
    round_minutes: tuple[int, ...] = ()
    if time_format:
        m = re.match(r"^(\d+)\s*Rnd", time_format)
        if m:
            scheduled_rounds = int(m.group(1))
        m2 = re.search(r"\(([\d\-]+)\)", time_format)
        if m2:
            round_minutes = tuple(int(x) for x in m2.group(1).split("-") if x.isdigit())
        if scheduled_rounds is not None and not 1 <= scheduled_rounds <= 5:
            warnings.append(f"Нестандартный формат боя: {time_format}")
            scheduled_rounds = None
        if scheduled_rounds is None:
            warnings.append(f"Не удалось определить число раундов из формата {time_format!r}")

    # Таблицы статистики.
    lines: dict[tuple[str, int], RoundLine] = {}
    totals: dict[str, dict] = {}

    for table in soup.select("section.b-fight-details__section table"):
        kind = _classify_table(table)
        if kind is None:
            continue
        columns = _TOTALS_COLUMNS if kind == "totals" else _SIGSTR_COLUMNS
        expected_cols = 10 if kind == "totals" else 9
        for rnd, tr in _iter_rows(table):
            cells = tr.find_all("td", recursive=False)
            if len(cells) != expected_cols:
                warnings.append(f"Таблица {kind}: ожидалось {expected_cols} колонок, найдено {len(cells)}")
                continue
            ids = []
            for a in cells[0].select('a[href*="/fighter-details/"]'):
                fm = _FIGHTER_HREF.search(a.get("href", ""))
                if fm:
                    ids.append(fm.group(1))
            if len(ids) != 2 or ids[0] == ids[1]:
                warnings.append(f"Таблица {kind}: не удалось определить бойцов в строке")
                continue
            known = {f.source_fighter_id for f in fighters}
            if set(ids) != known:
                warnings.append(f"Таблица {kind}: бойцы в строке не совпадают с бойцами боя")
                continue

            per_fighter: list[dict] = [{}, {}]
            bad = False
            for idx, ckind, key in columns:
                values = [_clean(p.get_text(" ")) for p in cells[idx].select("p")]
                if len(values) != 2:
                    warnings.append(f"Таблица {kind}: в колонке {idx} не два значения")
                    bad = True
                    break
                for side in (0, 1):
                    per_fighter[side].update(_convert(ckind, key, values[side]))
            if bad:
                continue

            for side in (0, 1):
                fid = ids[side]
                if rnd is None:
                    target = totals.setdefault(fid, {})
                    label = f"Totals, {fid}"
                else:
                    line = lines.setdefault((fid, rnd), RoundLine(fid, rnd))
                    target = line.values
                    label = f"раунд {rnd}, {fid}"
                for key, value in per_fighter[side].items():
                    if key in target and target[key] is not None and value is not None and target[key] != value:
                        warnings.append(
                            f"{label}: показатель {key} в разных таблицах не совпадает ({target[key]} и {value})"
                        )
                    if value is not None or key not in target:
                        target[key] = value

    rounds = [lines[k] for k in sorted(lines, key=lambda k: (k[1], k[0]))]
    for line in rounds:
        for f in STAT_FIELDS:
            line.values.setdefault(f, None)

    return ParsedFightPage(
        source_event_id=event_id,
        fighters=(fighters[0], fighters[1]),
        title=title,
        is_title_bout=is_title,
        bonuses=bonuses,
        method_text=fields.get("method") or None,
        end_round=end_round,
        end_time_seconds=end_time,
        time_format=time_format,
        scheduled_rounds=scheduled_rounds,
        round_minutes=round_minutes,
        referee=fields.get("referee") or None,
        details=details,
        rounds=rounds,
        totals=totals,
        warnings=warnings,
    )


def check_consistency(page: ParsedFightPage) -> list[str]:
    """Проверки внутренней согласованности статистики. Пустой список = всё сходится.

    1. Сумма раундов равна итогам боя (Totals) по каждому показателю.
    2. голова + корпус + ноги = значимые удары; дистанция + клинч + партер = значимые удары.
    3. Значимые удары не больше всех ударов.
    4. Число строк раундов совпадает с раундом окончания боя.
    """
    problems: list[str] = []
    fighter_ids = [f.source_fighter_id for f in page.fighters]

    by_fighter: dict[str, list[RoundLine]] = {fid: [] for fid in fighter_ids}
    for line in page.rounds:
        by_fighter[line.source_fighter_id].append(line)

    if not page.rounds:
        return ["нет статистики по раундам"]

    for fid, lines in by_fighter.items():
        numbers = sorted(l.round_number for l in lines)
        if page.end_round is not None and numbers != list(range(1, page.end_round + 1)):
            problems.append(f"{fid}: раунды {numbers} не соответствуют раунду окончания {page.end_round}")

        for l in lines:
            v = l.values
            for suffix in ("landed", "att"):
                parts = [v.get(f"{z}_{suffix}") for z in ("head", "body", "leg")]
                sig = v.get(f"sig_str_{suffix}")
                if None not in parts and sig is not None and sum(parts) != sig:
                    problems.append(f"{fid} р.{l.round_number}: голова+корпус+ноги ({suffix}) {sum(parts)} != {sig}")
                parts = [v.get(f"{z}_{suffix}") for z in ("distance", "clinch", "ground")]
                if None not in parts and sig is not None and sum(parts) != sig:
                    problems.append(f"{fid} р.{l.round_number}: дистанция+клинч+партер ({suffix}) {sum(parts)} != {sig}")
            s, t = v.get("sig_str_landed"), v.get("total_str_landed")
            if s is not None and t is not None and s > t:
                problems.append(f"{fid} р.{l.round_number}: значимых ударов больше, чем всех")

        total = page.totals.get(fid)
        if total is None:
            problems.append(f"{fid}: нет таблицы Totals для сверки")
            continue
        for field_name in STAT_FIELDS:
            tv = total.get(field_name)
            if tv is None:
                continue
            vals = [l.values.get(field_name) for l in lines]
            if any(x is None for x in vals):
                continue
            if sum(vals) != tv:
                problems.append(f"{fid}: {field_name}: сумма раундов {sum(vals)} != итог {tv}")

    return problems
