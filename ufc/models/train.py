"""Обучение и честное сравнение моделей по времени.

Протокол:
  * те же границы, что в evaluate: разгон (40%), валидация (30%), тест (30%);
  * внутри валидации и теста модель переобучается раз в календарный год только на прошлых боях;
  * настройки выбираются ТОЛЬКО по валидации. Тест показывается отдельно (--final), и по нему
    ничего не выбирают: чем чаще на него смотреть и менять модель, тем меньше ему можно верить;
  * каждый бой подаётся в обучение в двух порядках (A,B) и (B,A), а прогноз усредняется,
    поэтому вероятности не зависят от того, кто назван первым.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ufc.evaluation.metrics import accuracy, brier_score, log_loss
from ufc.evaluation.walkforward import (
    K_GRID,
    MIN_SCORABLE_FIGHTS,
    NotEnoughData,
    Scores,
    split_points,
)
from ufc.features.pit import FEATURE_NAMES, build_vectors, difference_features, matchup_features
from ufc.features.records import load_fight_records
from ufc.ratings.baselines import win_rate_baseline
from ufc.ratings.elo import run_elo


def _xgboost_class():
    try:
        from xgboost import XGBClassifier
    except Exception as exc:  # не установлена или не находит libomp
        return None, f"XGBoost пропущен ({type(exc).__name__}). Вместо него считается HistGB из scikit-learn."
    return XGBClassifier, None


def make_logistic(c: float) -> LogisticRegression:
    """Логистическая регрессия без предупреждений в разных версиях scikit-learn.

    С версии 1.10 параметр C заменяется на alpha = 1 / C (результат тот же).
    """
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, max_iter=5000)
    return LogisticRegression(C=c, max_iter=5000)


def candidates(xgb_class=None) -> dict:
    """{семейство: {описание настроек: функция, создающая модель}}."""
    out = {
        "Логистическая регрессия": {
            f"C={c}": (lambda c=c: make_pipeline(StandardScaler(), make_logistic(c)))
            for c in (0.01, 0.1, 1.0)
        },
        "Случайный лес": {
            f"leaf={leaf}": (lambda leaf=leaf: RandomForestClassifier(
                n_estimators=300, min_samples_leaf=leaf, max_features="sqrt", n_jobs=-1, random_state=0))
            for leaf in (20, 50)
        },
        "HistGB (scikit-learn)": {
            f"iter={n}": (lambda n=n: HistGradientBoostingClassifier(
                max_iter=n, learning_rate=0.02, max_leaf_nodes=7, min_samples_leaf=100,
                early_stopping=False, random_state=0))
            for n in (100, 300)
        },
    }
    if xgb_class is not None:
        out["XGBoost"] = {
            f"trees={n}": (lambda n=n: xgb_class(
                n_estimators=n, max_depth=2, learning_rate=0.02, subsample=0.8, min_child_weight=10,
                reg_lambda=5.0, random_state=0))
            for n in (200, 400)
        }
    return out


def symmetric_predict(model, x: np.ndarray) -> np.ndarray:
    forward = model.predict_proba(x)[:, 1]
    backward = model.predict_proba(-x)[:, 1]
    return (forward + 1.0 - backward) / 2.0


def year_blocks(dates: list[str], start: int, end: int) -> list[tuple[int, int]]:
    blocks, first = [], start
    for i in range(start + 1, end):
        if dates[i][:4] != dates[i - 1][:4]:
            blocks.append((first, i))
            first = i
    blocks.append((first, end))
    return blocks


def walk_forward(make_model, x: np.ndarray, y: np.ndarray, dates: list[str], start: int, end: int) -> np.ndarray:
    """Прогнозы для боёв [start:end]; каждая годовая порция обучается только на предыдущих боях."""
    out = np.empty(end - start)
    for first, last in year_blocks(dates, start, end):
        x_train = np.vstack([x[:first], -x[:first]])
        y_train = np.concatenate([y[:first], 1 - y[:first]])
        model = make_model()
        model.fit(x_train, y_train)
        out[first - start:last - start] = symmetric_predict(model, x[first:last])
    return out


@dataclass
class TrainReport:
    n: int
    validation_start: str
    test_start: str
    last_date: str
    n_validation: int = 0
    n_test: int = 0
    validation: dict = field(default_factory=dict)  # имя -> Scores
    test: dict = field(default_factory=dict)
    chosen: dict = field(default_factory=dict)  # семейство -> настройки
    champion: str = ""
    differences: list = field(default_factory=list)  # (с чем сравниваем, разница LogLoss, низ, верх)
    coefficients: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def bootstrap_difference(p_new, p_old, y, dates, rounds: int = 2000, seed: int = 0):
    """Разница LogLoss (новая - старая) и 95% интервал. Выборка целыми датами турниров.

    Отрицательная разница = новая модель лучше. Если интервал включает 0, улучшение не доказано.
    """
    eps = 1e-12

    def losses(p):
        p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
        t = np.asarray(y, dtype=float)
        return -(t * np.log(p) + (1 - t) * np.log(1 - p))

    return paired_interval(losses(p_new) - losses(p_old), dates, rounds, seed)


def paired_interval(diff, dates, rounds: int = 2000, seed: int = 0):
    """Средняя разница потерь по боям и 95% интервал (выборка целыми датами)."""
    diff = np.asarray(diff, dtype=float)
    _, group = np.unique(np.asarray(dates), return_inverse=True)
    sums = np.bincount(group, weights=diff)
    sizes = np.bincount(group)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(rounds, len(sums)))
    boot = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def _scores(p, y) -> Scores:
    p, y = [float(v) for v in p], [int(v) for v in y]
    return Scores(len(p), log_loss(p, y), brier_score(p, y), accuracy(p, y))


def prepare(conn: sqlite3.Connection, source: str = "ufcstats", with_matchup: bool = False):
    """Данные для моделей: только бои с победителем, по порядку дат."""
    records, _ = load_fight_records(conn, source)
    decisive = sum(1 for r in records if r.result in ("a", "b"))
    if decisive < MIN_SCORABLE_FIGHTS:
        raise NotEnoughData(f"Нужно не менее {MIN_SCORABLE_FIGHTS} боёв с победителем, сейчас {decisive}.")

    # K рейтинга Elo выбирается по валидации.
    runs = {}
    for k in K_GRID:
        preds = [p for p in run_elo(records, k=k)[0]]
        scorable = [p for p in preds if p.record.result in ("a", "b")]
        dates = [p.record.date for p in scorable]
        i1, i2 = split_points(dates)
        val = scorable[i1:i2]
        loss = log_loss([p.p_a for p in val], [int(p.record.result == "a") for p in val])
        runs[k] = (loss, preds, scorable)
    best_k = min(runs, key=lambda k: runs[k][0])
    _, preds, scorable = runs[best_k]

    ratings = {p.record.fight_id: (p.rating_a, p.rating_b) for p in preds}
    vectors = build_vectors(conn, records)
    features = difference_features(vectors, ratings)
    if with_matchup:
        features = {fid: row + matchup_features(vectors, fid) for fid, row in features.items()}
    x = np.array([features[p.record.fight_id] for p in scorable], dtype=float)
    y = np.array([int(p.record.result == "a") for p in scorable])
    dates = [p.record.date for p in scorable]
    winrate = win_rate_baseline(records)
    baselines = {
        "Случайное угадывание 50/50": np.full(len(y), 0.5),
        "Доля побед (простое правило)": np.array([winrate[p.record.fight_id] for p in scorable]),
        f"Elo (K={best_k:g})": np.array([p.p_a for p in scorable]),
    }
    return x, y, dates, baselines


def train_and_compare(
    conn: sqlite3.Connection, source: str = "ufcstats", final: bool = False, grid: dict | None = None,
    log=lambda text: None,
) -> TrainReport:
    x, y, dates, baselines = prepare(conn, source)
    i1, i2 = split_points(dates)
    n = len(y)
    report = TrainReport(n, dates[i1], dates[i2], dates[-1], i2 - i1, n - i2)

    if grid is None:
        xgb_class, note = _xgboost_class()
        if note:
            report.notes.append(note)
        grid = candidates(xgb_class)

    for name, probs in baselines.items():
        report.validation[name] = _scores(probs[i1:i2], y[i1:i2])

    best: dict = {}
    for family, settings in grid.items():
        log(f"Обучаю: {family} ...")
        results = []
        for label, make_model in settings.items():
            probs = walk_forward(make_model, x, y, dates, i1, i2)
            results.append((_scores(probs, y[i1:i2]), label, make_model))
        score, label, make_model = min(results, key=lambda r: r[0].log_loss)
        report.validation[family] = score
        report.chosen[family] = label
        best[family] = make_model
    report.champion = min(best, key=lambda f: report.validation[f].log_loss)

    # Что влияет на прогноз: коэффициенты логистической регрессии на данных до теста.
    linear = make_pipeline(StandardScaler(), make_logistic(0.1))
    linear.fit(np.vstack([x[:i2], -x[:i2]]), np.concatenate([y[:i2], 1 - y[:i2]]))
    weights = linear[-1].coef_[0]
    order = np.argsort(-np.abs(weights))[:8]
    report.coefficients = [(FEATURE_NAMES[i], float(weights[i])) for i in order]

    if final:
        for name, probs in baselines.items():
            report.test[name] = _scores(probs[i2:], y[i2:])
        test_probs = {}
        for family, make_model in best.items():
            log(f"Тест: {family} ...")
            test_probs[family] = walk_forward(make_model, x, y, dates, i2, n)
            report.test[family] = _scores(test_probs[family], y[i2:])
        champion = test_probs[report.champion]
        for name, probs in baselines.items():
            if name.startswith("Случайное"):
                continue
            report.differences.append(
                (name, *bootstrap_difference(champion, probs[i2:], y[i2:], dates[i2:]))
            )
    return report


def format_train_report(r: TrainReport) -> str:
    def table(title, rows):
        lines = [title, f"  {'модель':<34}{'боёв':>6}{'LogLoss':>10}{'Brier':>9}{'точность':>10}"]
        for name, s in rows.items():
            mark = "  <- выбрана" if name == r.champion else ""
            lines.append(f"  {name:<34}{s.n:>6}{s.log_loss:>10.4f}{s.brier:>9.4f}{s.accuracy:>10.3f}{mark}")
        return lines

    lines = [f"=== Сравнение моделей ({r.n} боёв с победителем, до {r.last_date}) ==="]
    lines += r.notes
    lines += table(f"Валидация (с {r.validation_start}); по ней выбираются настройки и модель:", r.validation)
    lines.append("  Настройки: " + ", ".join(f"{k}: {v}" for k, v in r.chosen.items()))
    lines.append("\nЧто сильнее всего влияет (логистическая регрессия, разность A минус B; плюс помогает A):")
    for name, w in r.coefficients:
        lines.append(f"  {name:<24}{w:+.3f}")
    if r.test:
        lines.append("")
        lines += table(f"ТЕСТ (с {r.test_start}), модель этих боёв не видела:", r.test)
        lines.append("\nДоказано ли улучшение выбранной модели (разница LogLoss, 95% интервал):")
        for name, d, low, high in r.differences:
            verdict = "лучше" if high < 0 else "хуже" if low > 0 else "разница не доказана"
            lines.append(f"  против «{name}»: {d:+.4f} [{low:+.4f}; {high:+.4f}] -> {verdict}")
    else:
        lines.append("\nТест не показан. Когда настройки устраивают, запустите: python -m ufc train --final")
    return "\n".join(lines)


@dataclass
class MatchupReport:
    validation_start: str
    n: int
    base: Scores
    extended: Scores
    difference: tuple


def test_matchup(conn: sqlite3.Connection, source: str = "ufcstats", settings=(0.01, 0.03, 0.1)) -> MatchupReport:
    """Помогают ли стилистические взаимодействия прогнозу? Проверка только на валидации."""
    results = []
    for with_matchup in (False, True):
        x, y, dates, _ = prepare(conn, source, with_matchup=with_matchup)
        i1, i2 = split_points(dates)
        runs = [walk_forward(lambda c=c: make_pipeline(StandardScaler(), make_logistic(c)), x, y, dates, i1, i2)
                for c in settings]
        results.append(min(runs, key=lambda p: _scores(p, y[i1:i2]).log_loss))
    base, extended = results
    return MatchupReport(
        dates[i1], i2 - i1, _scores(base, y[i1:i2]), _scores(extended, y[i1:i2]),
        bootstrap_difference(extended, base, y[i1:i2], dates[i1:i2]),
    )


def format_matchup_report(r: MatchupReport) -> str:
    d, low, high = r.difference
    verdict = ("признаки помогают: их стоит добавить в predict" if high < 0
               else "признаки вредят" if low > 0 else "улучшение не доказано, в predict не добавляем")
    return "\n".join([
        f"=== Стилистические признаки (валидация с {r.validation_start}, {r.n} боёв) ===",
        f"  без них  LogLoss {r.base.log_loss:.4f}, точность {r.base.accuracy:.3f}",
        f"  с ними   LogLoss {r.extended.log_loss:.4f}, точность {r.extended.accuracy:.3f}",
        f"  разница {d:+.4f} [{low:+.4f}; {high:+.4f}] -> {verdict}",
    ])
