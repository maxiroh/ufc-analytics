"""Способ победы: нокаут, сабмишен или решение.

Модель отвечает на вопрос «ЕСЛИ победит боец X, то каким способом?», по показателям победителя
(чем он заканчивает бои) и проигравшего (от чего он проигрывает), плюс категория и число раундов.
Итоговая вероятность = P(победит X) x P(способ | победил X), поэтому цифры согласованы с прогнозом.

Базовое сравнение: частоты способов в прошлых боях той же категории и той же длины.
Если модель на валидации не лучше этих частот, прогноз показывает частоты.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ufc.evaluation.walkforward import MIN_SCORABLE_FIGHTS, NotEnoughData, split_points
from ufc.features.pit import build_vectors
from ufc.features.records import FightRecord, load_fight_records
from ufc.models.train import make_logistic, paired_interval, year_blocks

CLASSES = ("Нокаут (KO/TKO)", "Сабмишен", "Решение судей")
_WINNER = ("ko_win_rate", "sub_win_rate", "kd_per_15", "sig_per_min", "sub_att_per_15", "td_per_15",
           "control_share")
_LOSER = ("ko_loss_rate", "sub_loss_rate", "kd_absorbed_per_15", "sig_absorbed_per_min", "str_defense",
          "td_defense", "controlled_share")
_LIMITS = {"Strawweight": 115, "Flyweight": 125, "Bantamweight": 135, "Featherweight": 145, "Lightweight": 155,
           "Welterweight": 170, "Middleweight": 185, "Light Heavyweight": 205, "Heavyweight": 265}
_DEFAULT_AGE = 30.0


def method_class(method: str | None) -> int | None:
    if method == "KO/TKO":
        return 0
    if method == "SUB":
        return 1
    if method and method.endswith("DEC"):
        return 2
    return None  # дисквалификация, отмена и т.п. в обучение не входят


def weight_limit(weight_class: str | None) -> float:
    name = (weight_class or "").replace("Women's ", "")
    return float(_LIMITS.get(name, 170))


def method_row(winner: dict, loser: dict, weight_class: str | None, rounds: int | None) -> list[float]:
    row = [float(winner[k]) for k in _WINNER] + [float(loser[k]) for k in _LOSER]
    for fighter in (winner, loser):
        row.append(float(fighter["age"]) if fighter["age"] is not None else _DEFAULT_AGE)
    row.append(weight_limit(weight_class))
    row.append(1.0 if (weight_class or "").startswith("Women") else 0.0)
    row.append(1.0 if rounds == 5 else 0.0)
    return row


def method_dataset(records: list[FightRecord], vectors: dict):
    """Строки «победитель против проигравшего» для боёв с понятным способом победы."""
    x, y, dates, keys = [], [], [], []
    for r in sorted(records, key=lambda r: (r.date, r.fight_id)):
        label = method_class(r.method)
        if r.result not in ("a", "b") or label is None or r.fight_id not in vectors:
            continue
        a, b = vectors[r.fight_id]
        winner, loser = (a, b) if r.result == "a" else (b, a)
        x.append(method_row(winner, loser, r.weight_class, r.scheduled_rounds))
        y.append(label)
        dates.append(r.date)
        keys.append((r.weight_class, r.scheduled_rounds == 5))
    return np.array(x, dtype=float), np.array(y, dtype=int), dates, keys


def base_rates(y_past: np.ndarray, keys_past: list, key, strength: float = 50.0) -> np.ndarray:
    """Доли способов в прошлых боях такой же категории и длины, сглаженные к общим долям."""
    overall = (np.bincount(y_past, minlength=3) + 1.0) / (len(y_past) + 3.0)
    mask = np.array([k == key for k in keys_past], dtype=bool)
    counts = np.bincount(y_past[mask], minlength=3)
    return (counts + strength * overall) / (counts.sum() + strength)


def _proba(model, x: np.ndarray) -> np.ndarray:
    """predict_proba всегда по трём классам, даже если какого-то не было в обучении."""
    raw = model.predict_proba(x)
    out = np.full((len(x), 3), 1e-6)
    out[:, model.classes_] = raw
    return out / out.sum(axis=1, keepdims=True)


def candidates() -> dict:
    out = {
        f"логрегрессия C={c}": (lambda c=c: make_pipeline(StandardScaler(), make_logistic(c)))
        for c in (0.03, 0.1, 1.0)
    }
    out["случайный лес"] = lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=50, max_features="sqrt", n_jobs=-1, random_state=0)
    return out


def walk_forward_method(make_model, x, y, dates, start, end) -> np.ndarray:
    out = np.empty((end - start, 3))
    for first, last in year_blocks(dates, start, end):
        model = make_model()
        model.fit(x[:first], y[:first])
        out[first - start:last - start] = _proba(model, x[first:last])
    return out


def walk_forward_base(y, dates, keys, start, end) -> np.ndarray:
    out = np.empty((end - start, 3))
    for first, last in year_blocks(dates, start, end):
        cache: dict = {}
        for i in range(first, last):
            if keys[i] not in cache:
                cache[keys[i]] = base_rates(y[:first], keys[:first], keys[i])
            out[i - start] = cache[keys[i]]
    return out


def losses(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1.0))


@dataclass
class MethodReport:
    n: int
    validation_start: str
    test_start: str
    validation: dict = field(default_factory=dict)  # имя -> (логлосс, точность)
    chosen: str = ""
    shares: list = field(default_factory=list)  # (класс, средний прогноз, факт) на валидации
    test: dict = field(default_factory=dict)
    difference: tuple | None = None
    n_five: int = 0
    shares_five: list = field(default_factory=list)  # то же для пятираундовых боёв на валидации


def _summary(proba, y):
    return float(losses(proba, y).mean()), float((proba.argmax(axis=1) == y).mean())


def select_model(x, y, dates, keys, grid: dict):
    """Выбор настроек только по валидации. Возвращает (имя, создатель, прогнозы, базовые, i1, i2)."""
    if len(y) < MIN_SCORABLE_FIGHTS:
        raise NotEnoughData(f"Для модели способа победы нужно не менее {MIN_SCORABLE_FIGHTS} боёв, есть {len(y)}.")
    i1, i2 = split_points(dates)
    runs = {name: walk_forward_method(make, x, y, dates, i1, i2) for name, make in grid.items()}
    best = min(runs, key=lambda name: losses(runs[name], y[i1:i2]).mean())
    return best, grid[best], runs, walk_forward_base(y, dates, keys, i1, i2), i1, i2


def evaluate_method(conn: sqlite3.Connection, source: str = "ufcstats", final: bool = False,
                    grid: dict | None = None) -> MethodReport:
    records, _ = load_fight_records(conn, source)
    x, y, dates, keys = method_dataset(records, build_vectors(conn, records))
    best, make_model, runs, base, i1, i2 = select_model(x, y, dates, keys, grid or candidates())
    report = MethodReport(len(y), dates[i1], dates[i2], chosen=best)
    report.validation["частоты по категории"] = _summary(base, y[i1:i2])
    for name, proba in runs.items():
        report.validation[name] = _summary(proba, y[i1:i2])
    report.shares = [
        (label, float(runs[best][:, k].mean()), float((y[i1:i2] == k).mean())) for k, label in enumerate(CLASSES)
    ]
    five = np.array([k[1] for k in keys[i1:i2]], dtype=bool)
    report.n_five = int(five.sum())
    if report.n_five:
        report.shares_five = [
            (label, float(runs[best][five, k].mean()), float((y[i1:i2][five] == k).mean()))
            for k, label in enumerate(CLASSES)
        ]
    if final:
        n = len(y)
        model_test = walk_forward_method(make_model, x, y, dates, i2, n)
        base_test = walk_forward_base(y, dates, keys, i2, n)
        report.test = {"частоты по категории": _summary(base_test, y[i2:]), best: _summary(model_test, y[i2:])}
        report.difference = paired_interval(losses(model_test, y[i2:]) - losses(base_test, y[i2:]), dates[i2:])
    return report


def format_method_report(r: MethodReport) -> str:
    def table(title, rows):
        out = [title, f"  {'модель':<28}{'LogLoss':>10}{'точность':>10}"]
        out += [f"  {name:<28}{ll:>10.4f}{acc:>10.3f}{'  <- выбрана' if name == r.chosen else ''}"
                for name, (ll, acc) in rows.items()]
        return out

    lines = [f"=== Способ победы ({r.n} боёв) ==="]
    lines += table(f"Валидация (с {r.validation_start}):", r.validation)
    lines.append("\nСредний прогноз и фактическая доля на валидации:")
    for label, predicted, actual in r.shares:
        lines.append(f"  {label:<28}прогноз {predicted:.1%}, факт {actual:.1%}")
    if r.shares_five:
        lines.append(f"Отдельно пятираундовые бои ({r.n_five}):")
        for label, predicted, actual in r.shares_five:
            lines.append(f"  {label:<28}прогноз {predicted:.1%}, факт {actual:.1%}")
    if r.test:
        lines.append("")
        lines += table(f"ТЕСТ (с {r.test_start}):", r.test)
        d, low, high = r.difference
        verdict = "лучше частот" if high < 0 else "хуже частот" if low > 0 else "разница не доказана"
        lines.append(f"Разница LogLoss с частотами: {d:+.4f} [{low:+.4f}; {high:+.4f}] -> {verdict}")
    else:
        lines.append("\nТест: python -m ufc train-method --final")
    return "\n".join(lines)


def predict_method(x, y, dates, keys, winner: dict, loser: dict, weight_class: str | None, rounds: int,
                   model_info=None):
    """P(способ | победил winner). model_info: заранее выбранная модель (см. fit_method)."""
    model, key, past = model_info
    if model is None:
        return base_rates(*past, key)
    return _proba(model, np.array([method_row(winner, loser, weight_class, rounds)]))[0]


def fit_method(x, y, dates, keys, weight_class: str | None, rounds: int, grid: dict | None = None):
    """Выбирает и обучает модель. Возвращает (сведения для predict_method, использовать ли модель).

    Модель используется, только если на валидации она надёжно лучше частот: весь 95% интервал
    разницы LogLoss ниже нуля. Крошечное преимущество, объяснимое случайностью, не считается.
    """
    best, make_model, runs, base, i1, i2 = select_model(x, y, dates, keys, grid or candidates())
    difference = losses(runs[best], y[i1:i2]) - losses(base, y[i1:i2])
    _, _, high = paired_interval(difference, dates[i1:i2])
    useful = bool(high < 0)
    model = None
    if useful:
        model = make_model()
        model.fit(x, y)
    return (model, (weight_class, rounds == 5), (y, keys)), useful
