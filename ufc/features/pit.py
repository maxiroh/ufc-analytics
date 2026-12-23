"""Признаки бойцов «на дату перед боем» (point-in-time).

Для каждого боя признаки считаются только по боям с более ранней датой. Бои одной даты
видят одно и то же состояние. Признаки боя = разность «боец A минус боец B».

Две намеренные осторожности:
  * вес из профиля не используется: это сегодняшнее значение;
  * «нет данных о росте/размахе/возрасте» не подаётся модели как признак. Профили заполнены лучше
    у тех, кто долго оставался в UFC, поэтому сам пропуск подсказывал бы будущее.
    Если значения нет хотя бы у одного бойца, разность равна 0.
"""

from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby

from ufc.features.records import FightRecord

FEATURE_NAMES = (
    "elo", "fights", "win_rate", "streak", "ko_win_rate", "sub_win_rate", "ko_loss_rate",
    "layoff", "debut", "age", "over_35", "height", "reach", "southpaw",
    "sig_per_min", "sig_absorbed_per_min", "str_accuracy", "str_defense",
    "td_per_15", "td_accuracy", "td_defense", "sub_att_per_15",
    "kd_per_15", "kd_absorbed_per_15", "control_share", "controlled_share",
)

# Значения по умолчанию, пока в прошлом нет ни одного боя со статистикой.
_DEFAULT_RATES = {
    "sig_per_min": 3.5, "str_accuracy": 0.45, "td_per_15": 1.5, "td_accuracy": 0.4,
    "sub_att_per_15": 0.5, "kd_per_15": 0.3, "control_share": 0.2,
}
_PRIOR_SECONDS = 600.0  # «псевдо-время» сглаживания: два раунда среднего бойца
_PRIOR_STRIKES = 40.0
_PRIOR_TAKEDOWNS = 4.0


@dataclass
class _Totals:
    seconds: float = 0.0
    sig_l: float = 0.0
    sig_a: float = 0.0
    opp_sig_l: float = 0.0
    opp_sig_a: float = 0.0
    td_l: float = 0.0
    td_a: float = 0.0
    opp_td_l: float = 0.0
    opp_td_a: float = 0.0
    sub_att: float = 0.0
    kd: float = 0.0
    opp_kd: float = 0.0
    ctrl: float = 0.0
    opp_ctrl: float = 0.0

    def add(self, own: dict, opp: dict, seconds: float) -> None:
        self.seconds += seconds
        self.sig_l += own["sig_str_landed"]
        self.sig_a += own["sig_str_att"]
        self.opp_sig_l += opp["sig_str_landed"]
        self.opp_sig_a += opp["sig_str_att"]
        self.td_l += own["td_landed"]
        self.td_a += own["td_att"]
        self.opp_td_l += opp["td_landed"]
        self.opp_td_a += opp["td_att"]
        self.sub_att += own["sub_att"]
        self.kd += own["knockdowns"]
        self.opp_kd += opp["knockdowns"]
        self.ctrl += own["control_seconds"]
        self.opp_ctrl += opp["control_seconds"]


class _Career:
    def __init__(self):
        self.n = 0
        self.wins = 0.0
        self.ko_wins = 0
        self.sub_wins = 0
        self.ko_losses = 0
        self.sub_losses = 0
        self.streak = 0
        self.last_date: str | None = None
        self.stats = _Totals()


def _ratio(num: float, den: float, prior: float, weight: float) -> float:
    return (num + prior * weight) / (den + weight)


def _priors(glob: _Totals) -> dict:
    """Средние по всем прошлым боям (только прошлым)."""
    if glob.seconds <= 0:
        return dict(_DEFAULT_RATES)
    d = _DEFAULT_RATES
    return {
        "sig_per_min": glob.sig_l / glob.seconds * 60,
        "str_accuracy": glob.sig_l / glob.sig_a if glob.sig_a else d["str_accuracy"],
        "td_per_15": glob.td_l / glob.seconds * 900,
        "td_accuracy": glob.td_l / glob.td_a if glob.td_a else d["td_accuracy"],
        "sub_att_per_15": glob.sub_att / glob.seconds * 900,
        "kd_per_15": glob.kd / glob.seconds * 900,
        "control_share": glob.ctrl / glob.seconds,
    }


def _vector(c: _Career, profile: dict, day: str, prior: dict) -> dict:
    s = c.stats
    per_sec = lambda num, rate, unit: (num + rate / unit * _PRIOR_SECONDS) / (s.seconds + _PRIOR_SECONDS) * unit
    age = None
    if profile.get("date_of_birth"):
        age = (date.fromisoformat(day) - date.fromisoformat(profile["date_of_birth"])).days / 365.25
    layoff = 0.0
    if c.last_date:
        layoff = math.log1p((date.fromisoformat(day) - date.fromisoformat(c.last_date)).days)
    stance = (profile.get("stance") or "").lower()
    return {
        "fights": math.log1p(c.n),
        "win_rate": (c.wins + 1) / (c.n + 2),
        "streak": float(max(-5, min(5, c.streak))),
        "ko_win_rate": c.ko_wins / (c.n + 2),
        "sub_win_rate": c.sub_wins / (c.n + 2),
        "ko_loss_rate": c.ko_losses / (c.n + 2),
        "sub_loss_rate": c.sub_losses / (c.n + 2),
        "layoff": layoff,
        "debut": 1.0 if c.n == 0 else 0.0,
        "age": age,
        "over_35": None if age is None else float(age > 35),
        "height": profile.get("height_cm"),
        "reach": profile.get("reach_cm"),
        "southpaw": None if not stance else float(stance in ("southpaw", "switch")),
        "sig_per_min": per_sec(s.sig_l, prior["sig_per_min"], 60),
        "sig_absorbed_per_min": per_sec(s.opp_sig_l, prior["sig_per_min"], 60),
        "str_accuracy": _ratio(s.sig_l, s.sig_a, prior["str_accuracy"], _PRIOR_STRIKES),
        "str_defense": 1 - _ratio(s.opp_sig_l, s.opp_sig_a, prior["str_accuracy"], _PRIOR_STRIKES),
        "td_per_15": per_sec(s.td_l, prior["td_per_15"], 900),
        "td_accuracy": _ratio(s.td_l, s.td_a, prior["td_accuracy"], _PRIOR_TAKEDOWNS),
        "td_defense": 1 - _ratio(s.opp_td_l, s.opp_td_a, prior["td_accuracy"], _PRIOR_TAKEDOWNS),
        "sub_att_per_15": per_sec(s.sub_att, prior["sub_att_per_15"], 900),
        "kd_per_15": per_sec(s.kd, prior["kd_per_15"], 900),
        "kd_absorbed_per_15": per_sec(s.opp_kd, prior["kd_per_15"], 900),
        "control_share": per_sec(s.ctrl, prior["control_share"], 1),
        "controlled_share": per_sec(s.opp_ctrl, prior["control_share"], 1),
    }


def _load_fight_info(conn: sqlite3.Connection) -> tuple[dict, dict, dict]:
    info = {
        r["id"]: (r["method"], r["end_round"], r["end_time_seconds"])
        for r in conn.execute("SELECT id, method, end_round, end_time_seconds FROM fights")
    }
    keys = ("sig_str_landed", "sig_str_att", "td_landed", "td_att", "sub_att", "knockdowns", "control_seconds")
    sums = ", ".join(f"SUM({k}) AS {k}" for k in keys)
    stats: dict = defaultdict(dict)
    for r in conn.execute(f"SELECT fight_id, fighter_id, {sums} FROM round_stats GROUP BY fight_id, fighter_id"):
        stats[r["fight_id"]][r["fighter_id"]] = {k: r[k] or 0 for k in keys}
    profiles = {
        r["id"]: {k: r[k] for k in ("date_of_birth", "height_cm", "reach_cm", "stance")}
        for r in conn.execute("SELECT id, date_of_birth, height_cm, reach_cm, stance FROM fighters")
    }
    return info, stats, profiles


def build_vectors(conn: sqlite3.Connection, records: list[FightRecord]) -> dict[int, tuple[dict, dict]]:
    """Показатели каждого бойца перед боем: {fight_id: (показатели A, показатели B)}."""
    info, stats, profiles = _load_fight_info(conn)
    careers: dict[int, _Career] = defaultdict(_Career)
    glob = _Totals()
    out: dict[int, tuple[dict, dict]] = {}

    ordered = sorted(records, key=lambda r: (r.date, r.fight_id))
    for day, group in groupby(ordered, key=lambda r: r.date):
        today = list(group)
        prior = _priors(glob)
        for r in today:
            out[r.fight_id] = (
                _vector(careers[r.a_id], profiles.get(r.a_id, {}), day, prior),
                _vector(careers[r.b_id], profiles.get(r.b_id, {}), day, prior),
            )

        # Только теперь обновляем состояние результатами этого дня.
        for r in today:
            method, end_round, end_time = info.get(r.fight_id, (None, None, None))
            own_stats = stats.get(r.fight_id, {})
            if end_round and end_time is not None and r.a_id in own_stats and r.b_id in own_stats:
                seconds = (end_round - 1) * 300 + end_time
                if seconds > 0:
                    for me, other in ((r.a_id, r.b_id), (r.b_id, r.a_id)):
                        careers[me].stats.add(own_stats[me], own_stats[other], seconds)
                        glob.add(own_stats[me], own_stats[other], seconds)
            if r.result == "nc":
                continue
            for fighter, side in ((r.a_id, "a"), (r.b_id, "b")):
                c = careers[fighter]
                c.n += 1
                c.last_date = day
                if r.result == "draw":
                    c.wins += 0.5
                    c.streak = 0
                elif r.result == side:
                    c.wins += 1
                    c.streak = c.streak + 1 if c.streak > 0 else 1
                    c.ko_wins += method == "KO/TKO"
                    c.sub_wins += method == "SUB"
                else:
                    c.streak = c.streak - 1 if c.streak < 0 else -1
                    c.ko_losses += method == "KO/TKO"
                    c.sub_losses += method == "SUB"
    return out


def difference_features(
    vectors: dict[int, tuple[dict, dict]], elo_ratings: dict[int, tuple[float, float]]
) -> dict[int, list[float]]:
    """{fight_id: [признаки A - B в порядке FEATURE_NAMES]} для боёв, у которых есть рейтинг."""
    out: dict[int, list[float]] = {}
    for fight_id, (ra, rb) in elo_ratings.items():
        if fight_id not in vectors:
            continue
        a, b = vectors[fight_id]
        row = [(ra - rb) / 400.0]
        for name in FEATURE_NAMES[1:]:
            x, y = a[name], b[name]
            row.append(0.0 if x is None or y is None else float(x - y))
        out[fight_id] = row
    return out


def build_features(
    conn: sqlite3.Connection, records: list[FightRecord], elo_ratings: dict[int, tuple[float, float]]
) -> dict[int, list[float]]:
    """Разности показателей для модели победителя. elo_ratings: {fight_id: (рейтинг A, рейтинг B)}."""
    return difference_features(build_vectors(conn, records), elo_ratings)


MATCHUP_NAMES = ("m_takedowns", "m_striking", "m_submissions", "m_knockout", "m_control")


def matchup_features(vectors: dict[int, tuple[dict, dict]], fight_id: int) -> list[float]:
    """Взаимодействие сильных сторон одного со слабыми другого (A против B минус B против A)."""
    a, b = vectors[fight_id]

    def attack(x, y):
        return (
            x["td_per_15"] * (1 - y["td_defense"]),
            x["sig_per_min"] * (1 - y["str_defense"]),
            x["sub_att_per_15"] * y["sub_loss_rate"],
            x["kd_per_15"] * y["ko_loss_rate"],
            x["control_share"] * y["controlled_share"],
        )

    return [p - q for p, q in zip(attack(a, b), attack(b, a))]
