"""Честная проверка по времени: обучение на прошлом, проверка на будущем.

Хронология делится на три части:
    разгон      первые ~40% боёв: рейтинги «прогреваются», в оценку не входят
    валидация   следующие ~30%: здесь выбирается параметр K рейтинга Elo
    тест        последние ~30%: итоговая оценка. Тестовые бои не участвуют в выборе параметров.
Границы сдвигаются на ближайшую смену даты, чтобы не делить один день пополам.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ufc.evaluation.metrics import accuracy, brier_score, calibration_bins, log_loss
from ufc.features.records import FightRecord
from ufc.ratings.baselines import win_rate_baseline
from ufc.ratings.elo import EloPrediction, run_elo

K_GRID = (10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0)
MIN_SCORABLE_FIGHTS = 200
BURN_IN_SHARE = 0.4
VALIDATION_SHARE = 0.3


class NotEnoughData(Exception):
    pass


@dataclass
class Scores:
    n: int
    log_loss: float
    brier: float
    accuracy: float


@dataclass
class EvalReport:
    n_scorable: int
    n_excluded: int  # ничьи (в оценку не входят)
    burn_in_end: str
    validation_end: str
    first_date: str
    last_date: str
    k_scores: dict  # K -> логлосс на валидации
    chosen_k: float
    test: dict = field(default_factory=dict)  # имя модели -> Scores
    by_experience: dict = field(default_factory=dict)  # группа -> {модель: Scores}
    calibration: list = field(default_factory=list)
    oracle: Scores | None = None


def _scores(p: list[float], y: list[int]) -> Scores:
    return Scores(len(p), log_loss(p, y), brier_score(p, y), accuracy(p, y))


def _boundary(dates: list[str], index: int) -> int:
    """Сдвигает границу вперёд до ближайшей смены даты."""
    index = max(1, min(index, len(dates) - 1))
    while index < len(dates) and dates[index] == dates[index - 1]:
        index += 1
    return index


def split_points(dates: list[str]) -> tuple[int, int]:
    n = len(dates)
    first = _boundary(dates, int(n * BURN_IN_SHARE))
    second = _boundary(dates, int(n * (BURN_IN_SHARE + VALIDATION_SHARE)))
    return first, max(second, first + 1)


def _scorable(preds: list[EloPrediction]) -> list[EloPrediction]:
    return [p for p in preds if p.record.result in ("a", "b")]


def evaluate(records: list[FightRecord], oracle: dict[str, float] | None = None) -> EvalReport:
    """Полная оценка. oracle (только для искусственных данных): {source_fight_id: истинная P(победил A)}."""
    runs = {k: run_elo(records, k=k)[0] for k in K_GRID}
    scorable_by_k = {k: _scorable(preds) for k, preds in runs.items()}
    base = scorable_by_k[K_GRID[0]]
    if len(base) < MIN_SCORABLE_FIGHTS:
        raise NotEnoughData(
            f"Для честной оценки нужно не менее {MIN_SCORABLE_FIGHTS} завершённых боёв с результатом, "
            f"сейчас {len(base)}."
        )

    dates = [p.record.date for p in base]
    i1, i2 = split_points(dates)
    n_excluded = sum(1 for p in runs[K_GRID[0]] if p.record.result == "draw")

    def y_of(preds):
        return [1 if p.record.result == "a" else 0 for p in preds]

    k_scores = {}
    for k, scorable in scorable_by_k.items():
        val = scorable[i1:i2]
        k_scores[k] = log_loss([p.p_a for p in val], y_of(val))
    chosen_k = min(k_scores, key=k_scores.get)

    elo_test = scorable_by_k[chosen_k][i2:]
    y_test = y_of(elo_test)
    winrate = win_rate_baseline(records)

    report = EvalReport(
        n_scorable=len(base),
        n_excluded=n_excluded,
        burn_in_end=dates[i1 - 1],
        validation_end=dates[i2 - 1],
        first_date=dates[0],
        last_date=dates[-1],
        k_scores=k_scores,
        chosen_k=chosen_k,
    )

    models = {
        "Случайное угадывание 50/50": [0.5] * len(elo_test),
        "Доля побед (простое правило)": [winrate[p.record.fight_id] for p in elo_test],
        f"Elo (K={chosen_k:g})": [p.p_a for p in elo_test],
    }
    for name, probs in models.items():
        report.test[name] = _scores(probs, y_test)

    # По опыту бойцов: у новичков прогноз заведомо менее надёжен.
    groups = {
        "оба бойца с 5+ боями до этого": lambda p: min(p.n_prior_a, p.n_prior_b) >= 5,
        "хотя бы у одного меньше 5 боёв": lambda p: min(p.n_prior_a, p.n_prior_b) < 5,
    }
    for gname, cond in groups.items():
        idx = [i for i, p in enumerate(elo_test) if cond(p)]
        if len(idx) >= 20:
            report.by_experience[gname] = {
                name: _scores([probs[i] for i in idx], [y_test[i] for i in idx]) for name, probs in models.items()
            }

    # Калибровка по «фавориту»: не зависит от того, кто назван A.
    fav_p, fav_y = [], []
    for p, y in zip(elo_test, y_test):
        if p.p_a >= 0.5:
            fav_p.append(p.p_a)
            fav_y.append(y)
        else:
            fav_p.append(1 - p.p_a)
            fav_y.append(1 - y)
    report.calibration = calibration_bins(fav_p, fav_y)

    if oracle is not None:
        truth = [oracle[p.record.source_fight_id] for p in elo_test]
        report.oracle = _scores(truth, y_test)
    return report


def format_report(report: EvalReport, title: str, synthetic: bool = False) -> str:
    lines = [f"=== {title} ==="]
    lines.append(
        f"Боёв с результатом: {report.n_scorable} (ничьих исключено: {report.n_excluded}), "
        f"период {report.first_date} .. {report.last_date}"
    )
    lines.append(
        f"Разгон до {report.burn_in_end}, валидация до {report.validation_end}, "
        f"тест после {report.validation_end}"
    )
    lines.append("Выбор параметра K на валидации (логлосс, меньше = лучше):")
    for k, value in report.k_scores.items():
        mark = "  <- выбран" if k == report.chosen_k else ""
        lines.append(f"  K={k:>4g}: {value:.4f}{mark}")

    lines.append("\nИтог на тестовых боях (модель не видела их результатов):")
    lines.append(f"  {'модель':<34}{'боёв':>6}{'LogLoss':>10}{'Brier':>9}{'точность':>10}")
    rows = list(report.test.items())
    if report.oracle is not None:
        rows.append(("Эталон: истинные вероятности", report.oracle))
    for name, s in rows:
        lines.append(f"  {name:<34}{s.n:>6}{s.log_loss:>10.4f}{s.brier:>9.4f}{s.accuracy:>10.3f}")
    lines.append("  (случайное угадывание: LogLoss 0.6931, Brier 0.2500, точность 0.5)")

    if report.by_experience:
        lines.append("\nПо опыту бойцов (тест, Elo):")
        elo_name = next(n for n in report.test if n.startswith("Elo"))
        for group, models in report.by_experience.items():
            s = models[elo_name]
            lines.append(f"  {group:<34}{s.n:>6} боёв, LogLoss {s.log_loss:.4f}, точность {s.accuracy:.3f}")

    lines.append("\nКалибровка Elo для «фаворита» (тест): прогноз vs фактическая доля побед")
    for lo, hi, n, mean_p, freq in report.calibration:
        if n:
            lines.append(f"  {lo:.2f}-{hi:.2f}: боёв {n:>4}, прогноз {mean_p:.3f}, факт {freq:.3f}")
        else:
            lines.append(f"  {lo:.2f}-{hi:.2f}: нет боёв")
    if synthetic:
        lines.append(
            "\nВнимание: это проверка работы механизмов на искусственных данных. "
            "Она не показывает качество на настоящих боях UFC."
        )
    return "\n".join(lines)
