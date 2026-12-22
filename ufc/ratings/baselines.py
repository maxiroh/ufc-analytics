"""Простые базовые модели, с которыми сравнивается всё остальное."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby

from ufc.features.records import FightRecord


def win_rate_baseline(records: list[FightRecord]) -> dict[int, float]:
    """Прогноз по сглаженной доле побед до боя. Возвращает {fight_id: p_a}.

    Доля побед сглаживается как (победы + 1) / (бои + 2). p_a = ra / (ra + rb).
    Как и Elo, смотрит только в прошлое (бои одной даты видят состояние на начало дня).
    """
    ordered = sorted((r for r in records if r.result != "nc"), key=lambda r: (r.date, r.fight_id))
    wins: dict[int, float] = defaultdict(float)
    games: dict[int, int] = defaultdict(int)
    out: dict[int, float] = {}
    for _, day in groupby(ordered, key=lambda r: r.date):
        day_records = list(day)
        for r in day_records:
            ra = (wins[r.a_id] + 1) / (games[r.a_id] + 2)
            rb = (wins[r.b_id] + 1) / (games[r.b_id] + 2)
            out[r.fight_id] = ra / (ra + rb)
        for r in day_records:
            score_a = {"a": 1.0, "b": 0.0, "draw": 0.5}[r.result]
            wins[r.a_id] += score_a
            wins[r.b_id] += 1.0 - score_a
            games[r.a_id] += 1
            games[r.b_id] += 1
    return out
