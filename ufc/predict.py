"""Прогноз боя двух бойцов и журнал прогнозов.

Признаки считаются тем же кодом, что и при обучении и проверке (ufc/features/pit.py),
и только по боям до даты прогноза.
"""

from __future__ import annotations

import difflib
import math
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ufc.features.pit import FEATURE_NAMES, build_vectors, difference_features
from ufc.features.records import FightRecord, load_fight_records
from ufc.models.method import CLASSES, fit_method, method_dataset, predict_method, weight_limit
from ufc.models.train import make_logistic, symmetric_predict
from ufc.ratings.elo import run_elo

# Настройки выбраны по валидации (команда train). Меняйте только после новой проверки на валидации.
ELO_K = 60.0
LOGREG_C = 0.01
MODEL_NAME = f"logreg C={LOGREG_C:g}, Elo K={ELO_K:g}"
MIN_TRAIN_FIGHTS = 200

GROUPS = {
    "Рейтинг, опыт и результаты": ("elo", "fights", "win_rate", "streak", "debut",
                                   "ko_win_rate", "sub_win_rate", "ko_loss_rate"),
    "Возраст и перерыв": ("age", "over_35", "layoff"),
    "Рост, размах, стойка": ("height", "reach", "southpaw"),
    "Ударная техника": ("sig_per_min", "sig_absorbed_per_min", "str_accuracy", "str_defense",
                        "kd_per_15", "kd_absorbed_per_15"),
    "Борьба и партер": ("td_per_15", "td_accuracy", "td_defense", "sub_att_per_15",
                        "control_share", "controlled_share"),
}


class PredictError(Exception):
    """Прогноз сделать нельзя. Сообщение понятно пользователю."""


# ---------------------------------------------------------------------------
# Поиск бойцов
# ---------------------------------------------------------------------------


def split_matchup(words: list[str]) -> tuple[str, str]:
    """['Islam', 'Makhachev', 'vs', 'Ilia', 'Topuria'] -> ('Islam Makhachev', 'Ilia Topuria')."""
    text = " ".join(words)
    parts = re.split(r"\s+(?:vs\.?|против)\s+", text, flags=re.IGNORECASE)
    if len(parts) != 2 or not all(p.strip() for p in parts):
        raise PredictError('Формат: predict Имя Фамилия vs Имя Фамилия')
    return parts[0].strip(), parts[1].strip()


_FIGHTERS_SQL = """
SELECT f.id, f.source_fighter_id, f.full_name, f.date_of_birth, f.weight_lbs,
       COUNT(p.fight_id) AS fights, MAX(e.event_date) AS last_date
FROM fighters f
LEFT JOIN fight_participants p ON p.fighter_id = f.id
LEFT JOIN fights fi ON fi.id = p.fight_id
LEFT JOIN events e ON e.id = fi.event_id
WHERE f.source_id = (SELECT id FROM sources WHERE name = ?)
GROUP BY f.id
"""


def _describe(row) -> str:
    weight = f"{row['weight_lbs']:g} lbs" if row["weight_lbs"] else "вес неизвестен"
    return (f"{row['full_name']} (боёв {row['fights']}, последний {row['last_date'] or 'нет'}, {weight}, "
            f"id {row['source_fighter_id']})")


def find_fighter(conn: sqlite3.Connection, query: str, source: str = "ufcstats") -> sqlite3.Row:
    rows = conn.execute(_FIGHTERS_SQL, (source,)).fetchall()
    needle = " ".join(query.split()).casefold()
    matches = [r for r in rows if r["source_fighter_id"] == needle]
    if not matches:
        matches = [r for r in rows if r["full_name"].casefold() == needle]
    if not matches:
        tokens = needle.split()
        matches = [r for r in rows if all(t in r["full_name"].casefold().split() for t in tokens)]
    if len(matches) == 1:
        return matches[0]
    if matches:
        listing = "\n".join("  " + _describe(r) for r in matches[:10])
        raise PredictError(
            f"Имя {query!r} подходит нескольким бойцам. Напишите имя полностью или вместо него id:\n{listing}"
        )
    close = difflib.get_close_matches(needle, [r["full_name"].casefold() for r in rows], n=5, cutoff=0.6)
    names = [r["full_name"] for r in rows if r["full_name"].casefold() in close]
    hint = f" Возможно: {', '.join(names)}." if names else ""
    raise PredictError(f"Боец {query!r} не найден в базе.{hint}")


# ---------------------------------------------------------------------------
# Сводка по бойцу
# ---------------------------------------------------------------------------


def fighter_summary(conn: sqlite3.Connection, fighter_id: int, as_of: str) -> dict:
    profile = conn.execute("SELECT * FROM fighters WHERE id = ?", (fighter_id,)).fetchone()
    history = conn.execute(
        "SELECT e.event_date, fi.method, fi.end_round, fi.weight_class, p.outcome, o.full_name AS opponent "
        "FROM fight_participants p JOIN fights fi ON fi.id = p.fight_id JOIN events e ON e.id = fi.event_id "
        "JOIN fight_participants q ON q.fight_id = p.fight_id AND q.fighter_id <> p.fighter_id "
        "JOIN fighters o ON o.id = q.fighter_id "
        "WHERE p.fighter_id = ? AND e.event_date < ? AND fi.status = 'completed' "
        "ORDER BY e.event_date DESC, fi.bout_order",
        (fighter_id, as_of),
    ).fetchall()

    keys = ("sig_str_landed", "sig_str_att", "td_landed", "td_att", "sub_att", "control_seconds")
    sums = ", ".join(f"SUM(r.{k}) AS {k}" for k in keys)
    rows = conn.execute(
        f"SELECT r.fight_id, r.fighter_id, fi.end_round, fi.end_time_seconds, {sums} FROM round_stats r "
        "JOIN fights fi ON fi.id = r.fight_id JOIN events e ON e.id = fi.event_id "
        "WHERE e.event_date < ? AND r.fight_id IN (SELECT fight_id FROM fight_participants WHERE fighter_id = ?) "
        "GROUP BY r.fight_id, r.fighter_id",
        (as_of, fighter_id),
    ).fetchall()
    by_fight: dict = {}
    for r in rows:
        by_fight.setdefault(r["fight_id"], {})[r["fighter_id"] == fighter_id] = r

    total = {k: 0 for k in keys}
    opp = {k: 0 for k in keys}
    seconds = 0
    for pair in by_fight.values():
        own, other = pair.get(True), pair.get(False)
        if own is None or other is None or not own["end_round"] or own["end_time_seconds"] is None:
            continue
        seconds += (own["end_round"] - 1) * 300 + own["end_time_seconds"]
        for k in keys:
            total[k] += own[k] or 0
            opp[k] += other[k] or 0

    def div(a, b, scale=1.0):
        return a / b * scale if b else None

    wins = [h for h in history if h["outcome"] == "win"]
    losses = [h for h in history if h["outcome"] == "loss"]
    age = None
    if profile["date_of_birth"]:
        age = (date.fromisoformat(as_of) - date.fromisoformat(profile["date_of_birth"])).days / 365.25
    return {
        "name": profile["full_name"],
        "url": profile["source_url"],
        "age": age,
        "height_cm": profile["height_cm"],
        "reach_cm": profile["reach_cm"],
        "stance": profile["stance"],
        "fights": len(history),
        "record": (len(wins), len(losses), sum(h["outcome"] == "draw" for h in history)),
        "wins_by": (sum(h["method"] == "KO/TKO" for h in wins), sum(h["method"] == "SUB" for h in wins),
                    sum((h["method"] or "").endswith("DEC") for h in wins)),
        "ko_losses": sum(h["method"] == "KO/TKO" for h in losses),
        "history": history[:5],
        "weight_class": next((h["weight_class"] for h in history if h["weight_class"]), None),
        "last_date": history[0]["event_date"] if history else None,
        "minutes": seconds / 60,
        "slpm": div(total["sig_str_landed"], seconds, 60),
        "sapm": div(opp["sig_str_landed"], seconds, 60),
        "str_acc": div(total["sig_str_landed"], total["sig_str_att"], 100),
        "str_def": None if not opp["sig_str_att"] else 100 - opp["sig_str_landed"] / opp["sig_str_att"] * 100,
        "td_counts": (total["td_landed"], total["td_att"]),
        "td15": div(total["td_landed"], seconds, 900),
        "td_acc": div(total["td_landed"], total["td_att"], 100),
        "td_def": None if not opp["td_att"] else 100 - opp["td_landed"] / opp["td_att"] * 100,
        "sub15": div(total["sub_att"], seconds, 900),
        "control": div(total["control_seconds"], seconds, 100),
    }


# ---------------------------------------------------------------------------
# Прогноз
# ---------------------------------------------------------------------------


@dataclass
class Prediction:
    a: dict
    b: dict
    a_id: int
    b_id: int
    p_a: float
    as_of: str
    data_last_date: str
    n_train: int
    group_effects: list = field(default_factory=list)  # (группа, изменение P(A) в долях)
    confidence: str = ""
    warnings: list = field(default_factory=list)
    saved: bool = False
    retrospective: bool = False
    methods: list = field(default_factory=list)  # (способ, P(A этим способом), P(B этим способом))
    methods_useful: bool = False
    weight_class: str | None = None
    rounds: int = 3


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def predict(
    conn: sqlite3.Connection, query_a: str, query_b: str, as_of: str, today: str, source: str = "ufcstats",
    rounds: int = 3, weight_class: str | None = None,
) -> Prediction:
    a = find_fighter(conn, query_a, source)
    b = find_fighter(conn, query_b, source)
    if a["id"] == b["id"]:
        raise PredictError("Это один и тот же боец.")

    records = [r for r in load_fight_records(conn, source)[0] if r.date < as_of]
    decisive = [r for r in records if r.result in ("a", "b")]
    if len(decisive) < MIN_TRAIN_FIGHTS:
        raise PredictError(f"До {as_of} в базе только {len(decisive)} боёв, нужно не менее {MIN_TRAIN_FIGHTS}.")

    preds, final = run_elo(records, k=ELO_K)
    ratings = {p.record.fight_id: (p.rating_a, p.rating_b) for p in preds}
    target = FightRecord(-1, "hypothetical", as_of, a["id"], b["id"],
                         a["source_fighter_id"], b["source_fighter_id"], "nc")
    ratings[-1] = (final.get(a["id"], 1500.0), final.get(b["id"], 1500.0))
    vectors = build_vectors(conn, records + [target])
    features = difference_features(vectors, ratings)

    x = np.array([features[r.fight_id] for r in decisive], dtype=float)
    y = np.array([int(r.result == "a") for r in decisive])
    model = make_pipeline(StandardScaler(), make_logistic(LOGREG_C))
    model.fit(np.vstack([x, -x]), np.concatenate([y, 1 - y]))
    row = np.array([features[-1]], dtype=float)
    p_a = float(symmetric_predict(model, row)[0])

    scaler, logistic = model[0], model[-1]
    contributions = logistic.coef_[0] * (row[0] / scaler.scale_)
    logit = math.log(p_a / (1 - p_a))
    effects = []
    for group, names in GROUPS.items():
        part = float(sum(contributions[FEATURE_NAMES.index(n)] for n in names))
        effects.append((group, p_a - _sigmoid(logit - part)))
    effects.sort(key=lambda e: -abs(e[1]))

    summary_a = fighter_summary(conn, a["id"], as_of)
    summary_b = fighter_summary(conn, b["id"], as_of)
    result = Prediction(summary_a, summary_b, a["id"], b["id"], p_a, as_of,
                        max(r.date for r in records), len(decisive), effects)
    result.retrospective = as_of < today
    _assess(result, today)

    # Способ победы. Категорию берём из параметра, иначе из последних боёв бойцов (более тяжёлую).
    known = [w for w in (summary_a["weight_class"], summary_b["weight_class"]) if w]
    result.weight_class = weight_class or (max(known, key=weight_limit) if known else None)
    result.rounds = rounds
    mx, my, mdates, mkeys = method_dataset(records, vectors)
    info, result.methods_useful = fit_method(mx, my, mdates, mkeys, result.weight_class, rounds)
    vec_a, vec_b = vectors[-1]
    given_a = predict_method(mx, my, mdates, mkeys, vec_a, vec_b, result.weight_class, rounds, info)
    given_b = predict_method(mx, my, mdates, mkeys, vec_b, vec_a, result.weight_class, rounds, info)
    result.methods = [
        (label, p_a * float(given_a[k]), (1 - p_a) * float(given_b[k])) for k, label in enumerate(CLASSES)
    ]
    return result


def _assess(p: Prediction, today: str) -> None:
    fewest = min(p.a["fights"], p.b["fights"])
    p.confidence = "низкая" if fewest < 3 else "средняя" if fewest < 8 else "обычная для этой модели"
    for f in (p.a, p.b):
        if f["fights"] < 3:
            p.warnings.append(f"{f['name']}: всего {f['fights']} боёв в UFC, оценка очень неопределённа.")
        if f["minutes"] == 0:
            p.warnings.append(f"{f['name']}: нет статистики раундов, использованы средние значения.")
        if f["last_date"] and (date.fromisoformat(p.as_of) - date.fromisoformat(f["last_date"])).days > 730:
            p.warnings.append(f"{f['name']}: не выступал больше двух лет.")
        if f["age"] is None:
            p.warnings.append(f"{f['name']}: возраст неизвестен и в прогнозе не учтён.")
    wa, wb = p.a["weight_class"], p.b["weight_class"]
    if wa and wb and wa != wb:
        if wa.startswith("Women") != wb.startswith("Women"):
            p.warnings.append("Один боец выступает в женском дивизионе, другой в мужском: прогноз не имеет смысла.")
        p.warnings.append(f"Разные весовые категории ({wa} и {wb}). Модель НЕ учитывает переход между категориями.")
    if (date.fromisoformat(today) - date.fromisoformat(p.data_last_date)).days > 14 and p.as_of >= today:
        p.warnings.append(f"Данные только по {p.data_last_date}. Обновите набор и повторите import-dataset.")


# ---------------------------------------------------------------------------
# Журнал прогнозов
# ---------------------------------------------------------------------------


def save_prediction(conn: sqlite3.Connection, p: Prediction, today: str) -> None:
    low, high = sorted((p.a_id, p.b_id))
    p_low = p.p_a if low == p.a_id else 1.0 - p.p_a
    with conn:
        conn.execute(
            "INSERT OR REPLACE INTO predictions (created_date, as_of_date, fighter_low_id, fighter_high_id, p_low,"
            " model, data_last_date, n_train) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (today, p.as_of, low, high, p_low, MODEL_NAME, p.data_last_date, p.n_train),
        )
    p.saved = True


def history(conn: sqlite3.Connection) -> list[dict]:
    """Сохранённые прогнозы и фактический исход, если бой уже есть в базе."""
    out = []
    rows = conn.execute(
        "SELECT pr.*, a.full_name AS low_name, b.full_name AS high_name FROM predictions pr "
        "JOIN fighters a ON a.id = pr.fighter_low_id JOIN fighters b ON b.id = pr.fighter_high_id "
        "ORDER BY pr.created_date, pr.id"
    ).fetchall()
    for r in rows:
        fight = conn.execute(
            "SELECT e.event_date, p.outcome FROM fight_participants p "
            "JOIN fight_participants q ON q.fight_id = p.fight_id AND q.fighter_id = ? "
            "JOIN fights fi ON fi.id = p.fight_id JOIN events e ON e.id = fi.event_id "
            "WHERE p.fighter_id = ? AND e.event_date >= ? AND p.outcome IS NOT NULL ORDER BY e.event_date LIMIT 1",
            (r["fighter_high_id"], r["fighter_low_id"], r["created_date"]),
        ).fetchone()
        out.append({
            "created": r["created_date"], "low": r["low_name"], "high": r["high_name"], "p_low": r["p_low"],
            "fight_date": fight["event_date"] if fight else None,
            "outcome": fight["outcome"] if fight else None,  # исход для бойца low
        })
    return out


def format_history(items: list[dict]) -> str:
    if not items:
        return "Журнал пуст. Прогнозы на будущие бои сохраняются командой predict."
    lines = ["=== Журнал прогнозов ==="]
    losses, hits = [], []
    for it in items:
        favorite, p = (it["low"], it["p_low"]) if it["p_low"] >= 0.5 else (it["high"], 1 - it["p_low"])
        status = "ещё не было боя в базе"
        if it["outcome"] in ("win", "loss"):
            y = 1 if it["outcome"] == "win" else 0
            prob = min(max(it["p_low"], 1e-12), 1 - 1e-12)
            losses.append(-(y * math.log(prob) + (1 - y) * math.log(1 - prob)))
            hits.append((it["p_low"] > 0.5) == bool(y))
            status = f"победил {it['low'] if y else it['high']} ({it['fight_date']})"
        elif it["outcome"]:
            status = f"без победителя ({it['fight_date']})"
        lines.append(f"  {it['created']}  {it['low']} vs {it['high']}: фаворит {favorite} {p:.0%} -> {status}")
    if losses:
        lines.append(f"\nПроверено боёв: {len(losses)}, угадано {sum(hits)}, LogLoss {sum(losses) / len(losses):.4f} "
                     "(угадывание даёт 0.6931). Выводы стоит делать не раньше нескольких десятков боёв.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Отчёт
# ---------------------------------------------------------------------------


def format_prediction(p: Prediction) -> str:
    a, b = p.a, p.b

    def num(v, fmt="{:.2f}"):
        return "—" if v is None else fmt.format(v)

    def row(label, va, vb):
        return f"  {label:<34}{va:>23}{vb:>23}"

    lines = [f"=== {a['name']}  vs  {b['name']} ===",
             f"Прогноз на {p.as_of}. Данные до {p.data_last_date}, обучение на {p.n_train} боях.", ""]
    lines.append(f"Вероятность победы: {a['name']} {p.p_a:.0%}  |  {b['name']} {1 - p.p_a:.0%}")
    lines.append(f"Надёжность оценки: {p.confidence}")
    for w in p.warnings:
        lines.append(f"  ! {w}")

    if p.methods:
        lines.append(f"\nСпособ победы ({p.weight_class or 'категория неизвестна'}, {p.rounds} раунда(ов)):")
        lines.append(f"  {'':<20}{a['name'][:22]:>23}{b['name'][:22]:>23}{'всего':>9}")
        for label, pa, pb in p.methods:
            lines.append(f"  {label:<20}{pa:>23.0%}{pb:>23.0%}{pa + pb:>9.0%}")
        distance = p.methods[2][1] + p.methods[2][2]
        lines.append(f"  Досрочное завершение: {1 - distance:.0%}. Бой пройдёт все раунды: {distance:.0%}.")
        if not p.methods_useful:
            lines.append("  Модель способа не лучше средних частот, поэтому показаны частоты для такой категории.")

    lines.append("\nЧто повлияло (на сколько пунктов эта группа сдвинула прогноз):")
    for group, effect in p.group_effects:
        if abs(effect) < 0.005:
            continue
        name = a["name"] if effect > 0 else b["name"]
        lines.append(f"  {group:<30} {abs(effect) * 100:>4.0f} п.п. в пользу: {name}")

    lines.append("\n" + row("Показатель (только UFC)", a["name"][:22], b["name"][:22]))
    record = lambda f: "-".join(str(v) for v in f["record"])
    lines += [
        row("Рекорд (победы-поражения-ничьи)", record(a), record(b)),
        row("Победы: KO / сабмишен / решение", "/".join(map(str, a["wins_by"])), "/".join(map(str, b["wins_by"]))),
        row("Поражения нокаутом", str(a["ko_losses"]), str(b["ko_losses"])),
        row("Возраст", num(a["age"], "{:.1f}"), num(b["age"], "{:.1f}")),
        row("Рост / размах, см", f"{num(a['height_cm'], '{:.0f}')} / {num(a['reach_cm'], '{:.0f}')}",
            f"{num(b['height_cm'], '{:.0f}')} / {num(b['reach_cm'], '{:.0f}')}"),
        row("Стойка", a["stance"] or "—", b["stance"] or "—"),
        row("Значимых ударов в минуту", num(a["slpm"]), num(b["slpm"])),
        row("Пропущено в минуту", num(a["sapm"]), num(b["sapm"])),
        row("Точность / защита ударов, %", f"{num(a['str_acc'], '{:.0f}')} / {num(a['str_def'], '{:.0f}')}",
            f"{num(b['str_acc'], '{:.0f}')} / {num(b['str_def'], '{:.0f}')}"),
        row("Тейкдаунов за 15 минут", num(a["td15"]), num(b["td15"])),
        row("Тейкдауны: успешно из попыток", f"{a['td_counts'][0]} из {a['td_counts'][1]}",
            f"{b['td_counts'][0]} из {b['td_counts'][1]}"),
        row("Точность / защита тейкдаунов, %", f"{num(a['td_acc'], '{:.0f}')} / {num(a['td_def'], '{:.0f}')}",
            f"{num(b['td_acc'], '{:.0f}')} / {num(b['td_def'], '{:.0f}')}"),
        row("Попыток сабмишена за 15 минут", num(a["sub15"]), num(b["sub15"])),
        row("Доля времени в контроле, %", num(a["control"], "{:.0f}"), num(b["control"], "{:.0f}")),
    ]

    outcome = {"win": "победа", "loss": "поражение", "draw": "ничья", "no_contest": "не состоялся"}
    for f in (a, b):
        lines.append(f"\nПоследние бои: {f['name']}")
        for h in f["history"]:
            lines.append(f"  {h['event_date']}  {outcome.get(h['outcome'], '?'):<12}{h['method'] or '—':<8} "
                         f"против {h['opponent']}")
        if not f["history"]:
            lines.append("  нет боёв в UFC")

    lines.append("\nЧего эта версия не делает: не оценивает ход по раундам, не знает о травмах, весогонке")
    lines.append("и коротком уведомлении. Это оценка модели, а не гарантия результата.")
    lines.append("Источники: набор Greco1899/scrape_ufc_stats (данные UFCStats).")
    for f in (a, b):
        if f["url"]:
            lines.append(f"  {f['name']}: {f['url']}")
    if p.saved:
        lines.append("Прогноз сохранён в журнал (python -m ufc history).")
    elif p.retrospective:
        lines.append("Это прогноз задним числом: в журнал он не сохраняется.")
    return "\n".join(lines)
