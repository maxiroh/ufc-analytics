"""Метрики качества вероятностных прогнозов (без внешних библиотек).

p - вероятность события, y - 1 если событие произошло, иначе 0.
"""

from __future__ import annotations

import math

_EPS = 1e-15


def log_loss(p: list[float], y: list[int]) -> float:
    """Средний логарифмический проигрыш. Меньше = лучше. Случайное угадывание 50/50 даёт ln 2 = 0.6931."""
    if not p or len(p) != len(y):
        raise ValueError("Нужны два непустых списка одинаковой длины")
    total = 0.0
    for pi, yi in zip(p, y):
        pi = min(max(pi, _EPS), 1 - _EPS)
        total += -(yi * math.log(pi) + (1 - yi) * math.log(1 - pi))
    return total / len(p)


def brier_score(p: list[float], y: list[int]) -> float:
    """Средний квадрат ошибки вероятности. Меньше = лучше. Угадывание 50/50 даёт 0.25."""
    if not p or len(p) != len(y):
        raise ValueError("Нужны два непустых списка одинаковой длины")
    return sum((pi - yi) ** 2 for pi, yi in zip(p, y)) / len(p)


def accuracy(p: list[float], y: list[int]) -> float:
    """Доля верно угаданных победителей. Прогноз ровно 0.5 (нет выбора) засчитывается за половину."""
    if not p or len(p) != len(y):
        raise ValueError("Нужны два непустых списка одинаковой длины")
    total = 0.0
    for pi, yi in zip(p, y):
        if pi == 0.5:
            total += 0.5
        elif (pi > 0.5) == bool(yi):
            total += 1.0
    return total / len(p)


def calibration_bins(p: list[float], y: list[int], edges: tuple[float, ...] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0001)):
    """Калибровка для «фаворита»: p - вероятность победы фаворита, y - победил ли он.

    Возвращает [(нижняя граница, верхняя граница, число боёв, средний прогноз, фактическая доля)].
    У хорошо откалиброванной модели средний прогноз и фактическая доля близки.
    """
    rows = []
    for lo, hi in zip(edges, edges[1:]):
        idx = [i for i, pi in enumerate(p) if lo <= pi < hi]
        if not idx:
            rows.append((lo, min(hi, 1.0), 0, None, None))
            continue
        mean_p = sum(p[i] for i in idx) / len(idx)
        freq = sum(y[i] for i in idx) / len(idx)
        rows.append((lo, min(hi, 1.0), len(idx), mean_p, freq))
    return rows
