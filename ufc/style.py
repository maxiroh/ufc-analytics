"""Профиль стиля бойца по статистике UFC.

Это описание того, что боец делает в клетке, а не его базовая дисциплина: по данным UFCStats
нельзя отличить бокс от кикбоксинга или самбо от вольной борьбы. Всё считается только по боям
до указанной даты. Значения - перцентили: 70 значит «выше, чем у 70% бойцов с достаточной статистикой».
"""

from __future__ import annotations

import sqlite3
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field

MIN_FIGHTER_MINUTES = 15.0  # меньше - профиль не строится
MIN_POPULATION_MINUTES = 30.0  # кто входит в группу сравнения
RECENT_FIGHTS = 5
WRESTLER_AT, STRIKER_AT = 65.0, 35.0  # по шкале «борьба»

_COLUMNS = ("sig_str_landed", "sig_str_att", "td_att", "sub_att", "knockdowns", "control_seconds",
            "head_att", "leg_att", "distance_att", "clinch_att", "ground_att")

DIMENSIONS = (
    ("wrestling", "Борьба (тейкдауны и контроль)"),
    ("submissions", "Попытки сабмишенов"),
    ("ground", "Удары в партере"),
    ("volume", "Темп ударов"),
    ("distance", "Работа на дистанции"),
    ("clinch", "Работа в клинче"),
    ("kicks", "Удары по ногам"),
    ("power", "Нокдауны"),
    ("accuracy", "Точность ударов"),
    ("defense", "Защита от ударов"),
)


@dataclass
class _Line:
    """Один бой одного бойца: собственные показатели, удары соперника и длительность."""

    date: str
    fight_id: int
    own: dict
    opp_landed: int
    opp_att: int
    seconds: int


def load_lines(conn: sqlite3.Connection, as_of: str) -> dict[int, list[_Line]]:
    """{боец: [бои со статистикой до as_of, по порядку дат]}."""
    sums = ", ".join(f"SUM(r.{c}) AS {c}" for c in _COLUMNS)
    rows = conn.execute(
        f"SELECT e.event_date, r.fight_id, r.fighter_id, f.end_round, f.end_time_seconds, {sums} "
        "FROM round_stats r JOIN fights f ON f.id = r.fight_id JOIN events e ON e.id = f.event_id "
        "WHERE e.event_date < ? AND f.end_round IS NOT NULL AND f.end_time_seconds IS NOT NULL "
        "GROUP BY r.fight_id, r.fighter_id ORDER BY e.event_date, r.fight_id",
        (as_of,),
    ).fetchall()
    by_fight: dict = {}
    for r in rows:
        by_fight.setdefault(r["fight_id"], []).append(r)
    out: dict[int, list[_Line]] = {}
    for pair in by_fight.values():
        if len(pair) != 2:
            continue
        for own, other in (pair, pair[::-1]):
            seconds = (own["end_round"] - 1) * 300 + own["end_time_seconds"]
            if seconds <= 0:
                continue
            out.setdefault(own["fighter_id"], []).append(
                _Line(own["event_date"], own["fight_id"], {c: own[c] or 0 for c in _COLUMNS},
                      other["sig_str_landed"] or 0, other["sig_str_att"] or 0, seconds))
    for lines in out.values():
        lines.sort(key=lambda l: (l.date, l.fight_id))
    return out


def raw_metrics(lines: list[_Line]) -> tuple[dict, float]:
    """(показатели, минуты). Показатель None, если его не из чего посчитать."""
    total = {c: sum(l.own[c] for l in lines) for c in _COLUMNS}
    seconds = sum(l.seconds for l in lines)
    opp_landed = sum(l.opp_landed for l in lines)
    opp_att = sum(l.opp_att for l in lines)

    def div(a, b, scale=1.0):
        return a / b * scale if b else None

    sig = total["sig_str_att"]
    return {
        "td15": div(total["td_att"], seconds, 900),
        "control": div(total["control_seconds"], seconds),
        "submissions": div(total["sub_att"], seconds, 900),
        "ground": div(total["ground_att"], sig),
        "volume": div(sig, seconds, 60),
        "distance": div(total["distance_att"], sig),
        "clinch": div(total["clinch_att"], sig),
        "kicks": div(total["leg_att"], sig),
        "power": div(total["knockdowns"], seconds, 900),
        "accuracy": div(total["sig_str_landed"], sig),
        "defense": None if not opp_att else 1 - opp_landed / opp_att,
    }, seconds / 60


class Ruler:
    """Переводит показатели в перцентили относительно группы бойцов."""

    def __init__(self, population: list[dict]):
        keys = population[0].keys() if population else ()
        self.values = {k: sorted(p[k] for p in population if p[k] is not None) for k in keys}
        self.size = len(population)

    def percentile(self, key: str, value: float | None) -> float | None:
        ordered = self.values.get(key)
        if value is None or not ordered:
            return None
        return (bisect_left(ordered, value) + bisect_right(ordered, value)) / 2 / len(ordered) * 100

    def scores(self, metrics: dict) -> dict:
        out = {key: self.percentile(key, metrics.get(key)) for key, _ in DIMENSIONS if key != "wrestling"}
        parts = [p for p in (self.percentile("td15", metrics.get("td15")),
                             self.percentile("control", metrics.get("control"))) if p is not None]
        out["wrestling"] = sum(parts) / len(parts) if parts else None
        return out


def labels(s: dict) -> list[str]:
    """Правила поверх перцентилей. Бойцу может подходить несколько описаний."""
    def at_least(key, limit):
        return s.get(key) is not None and s[key] >= limit

    out = []
    if at_least("wrestling", 75):
        out.append("Борец: часто переводит и долго контролирует")
    if at_least("submissions", 80):
        out.append("Грэпплер: активно ищет сабмишены")
    if at_least("ground", 80):
        out.append("Много бьёт в партере")
    if at_least("distance", 65) and (s.get("wrestling") or 0) < 45:
        out.append("Ударник, предпочитающий дистанцию")
    if at_least("kicks", 75):
        out.append("Кикбоксёрские черты: много ударов по ногам")
    if at_least("clinch", 80):
        out.append("Часто работает в клинче")
    if at_least("volume", 75):
        out.append("Высокий темп")
    if at_least("power", 80):
        out.append("Часто отправляет в нокдаун")
    if at_least("accuracy", 70) and at_least("defense", 70) and (s.get("volume") or 100) < 40:
        out.append("Возможно, контрпанчер (косвенный признак: мало, но точно, и хорошо защищается)")
    if 45 <= (s.get("wrestling") or -1) < 75 and at_least("volume", 50):
        out.append("Универсал: сочетает борьбу и темп в стойке")
    return out or ["Без ярко выраженных акцентов"]


def opponent_type(score: float | None) -> str:
    if score is None:
        return "мало данных о сопернике"
    if score >= WRESTLER_AT:
        return "против борцов"
    if score <= STRIKER_AT:
        return "против ударников"
    return "против смешанных"


@dataclass
class StyleProfile:
    minutes: float
    fights_with_stats: int
    population: int
    scores: dict
    labels: list
    changes: list = field(default_factory=list)  # (название, за карьеру, за последние бои)
    versus: dict = field(default_factory=dict)  # тип соперника -> [победы, поражения]


class NotEnoughStats(Exception):
    pass


def style_profile(conn: sqlite3.Connection, fighter_id: int, as_of: str) -> StyleProfile:
    lines = load_lines(conn, as_of)
    population = []
    for fighter_lines in lines.values():
        metrics, minutes = raw_metrics(fighter_lines)
        if minutes >= MIN_POPULATION_MINUTES:
            population.append(metrics)
    own = lines.get(fighter_id, [])
    metrics, minutes = raw_metrics(own) if own else ({}, 0.0)
    if minutes < MIN_FIGHTER_MINUTES or not population:
        raise NotEnoughStats(
            f"Для профиля нужно не менее {MIN_FIGHTER_MINUTES:g} минут боёв со статистикой, есть {minutes:.0f}.")
    ruler = Ruler(population)
    scores = ruler.scores(metrics)
    profile = StyleProfile(minutes, len(own), ruler.size, scores, labels(scores))

    if len(own) > RECENT_FIGHTS:
        recent = ruler.scores(raw_metrics(own[-RECENT_FIGHTS:])[0])
        for key, title in DIMENSIONS:
            if scores[key] is not None and recent[key] is not None and abs(recent[key] - scores[key]) >= 20:
                profile.changes.append((title, scores[key], recent[key]))

    results = conn.execute(
        "SELECT e.event_date, p.outcome, q.fighter_id AS opponent FROM fight_participants p "
        "JOIN fights f ON f.id = p.fight_id JOIN events e ON e.id = f.event_id "
        "JOIN fight_participants q ON q.fight_id = p.fight_id AND q.fighter_id <> p.fighter_id "
        "WHERE p.fighter_id = ? AND e.event_date < ? AND p.outcome IN ('win', 'loss')",
        (fighter_id, as_of),
    ).fetchall()
    for r in results:
        # тип соперника определяется только по тому, что он показал ДО этого боя
        before = [l for l in lines.get(r["opponent"], []) if l.date < r["event_date"]]
        score = None
        if before:
            m, mins = raw_metrics(before)
            if mins >= MIN_FIGHTER_MINUTES:
                score = ruler.scores(m)["wrestling"]
        bucket = profile.versus.setdefault(opponent_type(score), [0, 0])
        bucket[0 if r["outcome"] == "win" else 1] += 1
    return profile


def format_style(name: str, as_of: str, p: StyleProfile) -> str:
    lines = [f"=== Стиль: {name} (на {as_of}) ===",
             f"Боёв со статистикой: {p.fights_with_stats}, минут: {p.minutes:.0f}. Группа сравнения: {p.population} бойцов.",
             "", "Перцентили среди всех весовых категорий и эпох (50 = середина):"]
    for key, title in DIMENSIONS:
        value = p.scores[key]
        if value is None:
            lines.append(f"  {title:<32} нет данных")
        else:
            filled = int(round(value / 10))
            lines.append(f"  {title:<32}{'#' * filled}{'.' * (10 - filled)} {value:>3.0f}")
    lines.append("\nОписание: " + "; ".join(p.labels))
    if p.changes:
        lines.append(f"\nЗаметные изменения за последние {RECENT_FIGHTS} боёв (за карьеру -> сейчас):")
        lines += [f"  {title:<32}{career:>3.0f} -> {recent:.0f}" for title, career, recent in p.changes]
    if p.versus:
        lines.append("\nРезультаты по типу соперника (тип - по статистике соперника до боя):")
        for bucket, (wins, losses) in sorted(p.versus.items()):
            lines.append(f"  {bucket:<28}{wins}-{losses}")
        lines.append("  Выборки по одному бойцу малы: это описание прошлого, а не доказанная закономерность.")
    lines.append("\nПо этим данным нельзя определить базовую дисциплину (бокс, муай-тай, самбо и т.п.).")
    return "\n".join(lines)
