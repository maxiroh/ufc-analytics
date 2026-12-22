"""Искусственная история боёв с известной «настоящей» силой бойцов.

Нужна, чтобы проверить механику (защиту от утечки данных из будущего, Elo, оценку качества),
когда настоящих данных мало. Записывается в ОТДЕЛЬНУЮ базу и отдельный источник 'synthetic',
поэтому с настоящими данными не смешивается.

Как устроено: у каждого бойца есть скрытая сила (в единицах рейтинга Elo), которая медленно
меняется со временем. Соперников подбирают похожей силы. Исход разыгрывается по формуле Elo
от истинной разницы сил. Лучшее, чего может достичь любая модель, это угадывать эти истинные вероятности.
"""

from __future__ import annotations

import math
import random
import sqlite3
from dataclasses import dataclass
from datetime import date, timedelta

from ufc.ratings.elo import expected_score

SOURCE = "synthetic"
WEIGHT_CLASSES = ("Lightweight", "Welterweight", "Middleweight", "Featherweight", "Heavyweight")


@dataclass
class SyntheticConfig:
    events: int = 260
    fights_per_event: int = 12
    fighters: int = 350
    start: date = date(2010, 1, 2)
    days_between_events: int = 14
    skill_sd: float = 250.0
    drift_sd_per_year: float = 25.0
    matchmaking_noise: float = 300.0
    min_rest_days: int = 60
    draw_rate: float = 0.01
    no_contest_rate: float = 0.02


def generate(conn: sqlite3.Connection, config: SyntheticConfig | None = None, seed: int = 1) -> dict[str, float]:
    """Заполняет базу. Возвращает {source_fight_id: истинная вероятность победы бойца A_true}.

    Ключ «A_true» здесь означает первого участника пары в порядке записи (не победителя).
    Для сопоставления с ориентацией A/B из ufc.features.records используйте oracle_for().
    """
    cfg = config or SyntheticConfig()
    rng = random.Random(seed)

    conn.execute("INSERT OR IGNORE INTO sources (name, base_url, notes) VALUES (?, NULL, 'Искусственные данные')", (SOURCE,))
    source_id = conn.execute("SELECT id FROM sources WHERE name = ?", (SOURCE,)).fetchone()[0]

    total_days = cfg.events * cfg.days_between_events
    fighters = []
    for i in range(cfg.fighters):
        debut = rng.randint(0, int(total_days * 0.8))
        career = rng.randint(3 * 365, 10 * 365)
        fighters.append(
            {
                "idx": i,
                "skill": rng.gauss(0.0, cfg.skill_sd),
                "debut": debut,
                "retire": debut + career,
                "last_fight_day": -10_000,
                "last_skill_day": debut,
                "db_id": None,
                "source_id": f"syn-f{i:04d}",
            }
        )

    truth: dict[str, float] = {}
    with conn:
        for f in fighters:
            f["db_id"] = conn.execute(
                "INSERT INTO fighters (source_id, source_fighter_id, full_name) VALUES (?, ?, ?)",
                (source_id, f["source_id"], f"Synthetic Fighter {f['idx']:04d}"),
            ).lastrowid

        for e in range(cfg.events):
            day = e * cfg.days_between_events
            event_date = (cfg.start + timedelta(days=day)).isoformat()
            event_db = conn.execute(
                "INSERT INTO events (source_id, source_event_id, name, event_date, status) VALUES (?, ?, ?, ?, 'completed')",
                (source_id, f"syn-e{e:04d}", f"Synthetic Event {e:04d}", event_date),
            ).lastrowid

            active = [
                f for f in fighters
                if f["debut"] <= day <= f["retire"] and day - f["last_fight_day"] >= cfg.min_rest_days
            ]
            # Скрытая сила меняется со временем (случайное блуждание), обновляем лениво перед боем.
            for f in active:
                years = (day - f["last_skill_day"]) / 365.0
                if years > 0:
                    f["skill"] += rng.gauss(0.0, cfg.drift_sd_per_year * math.sqrt(years))
                    f["last_skill_day"] = day
            # Подбор соперников похожей силы.
            ranked = sorted(active, key=lambda f: f["skill"] + rng.gauss(0.0, cfg.matchmaking_noise))
            pairs = [(ranked[i], ranked[i + 1]) for i in range(0, len(ranked) - 1, 2)]
            rng.shuffle(pairs)
            for j, (x, y) in enumerate(pairs[: cfg.fights_per_event]):
                p_x = expected_score(x["skill"], y["skill"])
                roll = rng.random()
                if roll < cfg.no_contest_rate:
                    outcomes = ("no_contest", "no_contest")
                    first, second = (x, y) if rng.random() < 0.5 else (y, x)
                elif roll < cfg.no_contest_rate + cfg.draw_rate:
                    outcomes = ("draw", "draw")
                    first, second = (x, y) if rng.random() < 0.5 else (y, x)
                else:
                    x_wins = rng.random() < p_x
                    # Как на UFCStats: победитель записан первым (slot 1).
                    first, second = (x, y) if x_wins else (y, x)
                    outcomes = ("win", "loss")
                sfid = f"syn-e{e:04d}-b{j:02d}"
                truth[sfid] = p_x  # вероятность победы x; кто такой x, хранится ниже
                truth[sfid + ":x"] = x["source_id"]
                fight_db = conn.execute(
                    "INSERT INTO fights (source_id, source_fight_id, event_id, bout_order, weight_class, status,"
                    " method, scheduled_rounds) VALUES (?, ?, ?, ?, ?, 'completed', ?, ?)",
                    (
                        source_id,
                        sfid,
                        event_db,
                        j + 1,
                        rng.choice(WEIGHT_CLASSES),
                        rng.choice(("KO/TKO", "SUB", "U-DEC", "S-DEC")),
                        rng.choice((3, 3, 3, 5)),
                    ),
                ).lastrowid
                for slot, (fighter, outcome) in enumerate(zip((first, second), outcomes), start=1):
                    conn.execute(
                        "INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) VALUES (?, ?, ?, ?)",
                        (fight_db, fighter["db_id"], slot, outcome),
                    )
                x["last_fight_day"] = day
                y["last_fight_day"] = day
    return truth  # type: ignore[return-value]


def oracle_for(records, truth: dict) -> dict[str, float]:
    """Истинная вероятность победы A для каждого боя (с учётом случайной ориентации A/B)."""
    out = {}
    for r in records:
        p_x = truth[r.source_fight_id]
        x_source = truth[r.source_fight_id + ":x"]
        out[r.source_fight_id] = p_x if r.a_source_id == x_source else 1.0 - p_x
    return out
