"""Рейтинг Elo, который смотрит только в прошлое.

Для каждого боя рейтинги берутся ДО его даты. Все бои одной даты получают прогноз по состоянию
на начало дня, и только потом рейтинги обновляются. Поэтому результат боя не может повлиять
на прогноз ни самого себя, ни боя того же дня.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

from ufc.features.records import FightRecord


def expected_score(rating_a: float, rating_b: float) -> float:
    """Вероятность победы A по формуле Elo."""
    return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))


@dataclass(frozen=True)
class EloPrediction:
    record: FightRecord
    p_a: float
    rating_a: float
    rating_b: float
    n_prior_a: int  # сколько боёв у A было до этого
    n_prior_b: int


def run_elo(
    records: list[FightRecord], k: float = 32.0, initial: float = 1500.0
) -> tuple[list[EloPrediction], dict[int, float]]:
    """Проходит бои по времени. Возвращает прогнозы «до боя» и итоговые рейтинги.

    Бои «не состоялся» (nc) пропускаются полностью. Ничья засчитывается как 0.5.
    """
    ordered = sorted((r for r in records if r.result != "nc"), key=lambda r: (r.date, r.fight_id))
    ratings: dict[int, float] = defaultdict(lambda: initial)
    counts: dict[int, int] = defaultdict(int)
    predictions: list[EloPrediction] = []

    for _, day in groupby(ordered, key=lambda r: r.date):
        day_records = list(day)
        day_preds = []
        for r in day_records:
            ra, rb = ratings[r.a_id], ratings[r.b_id]
            day_preds.append(
                EloPrediction(r, expected_score(ra, rb), ra, rb, counts[r.a_id], counts[r.b_id])
            )
        predictions.extend(day_preds)

        deltas: dict[int, float] = defaultdict(float)
        fought: dict[int, int] = defaultdict(int)
        for p in day_preds:
            score_a = {"a": 1.0, "b": 0.0, "draw": 0.5}[p.record.result]
            change = k * (score_a - p.p_a)
            deltas[p.record.a_id] += change
            deltas[p.record.b_id] -= change
            fought[p.record.a_id] += 1
            fought[p.record.b_id] += 1
        for fighter, delta in deltas.items():
            ratings[fighter] += delta
        for fighter, n in fought.items():
            counts[fighter] += n

    return predictions, dict(ratings)
