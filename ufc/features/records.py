"""Список боёв в виде, удобном для рейтингов и оценки качества прогнозов.

ВАЖНО про ориентацию. На UFCStats победитель почти всегда указан первым (slot 1). Если назначить
«бойца A» = slot 1, то ответ «A победил» окажется почти всегда верным, это утечка ответа в признак.
Поэтому A и B назначаются псевдослучайно, но детерминированно, по хэшу идентификатора боя.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass


@dataclass(frozen=True)
class FightRecord:
    fight_id: int
    source_fight_id: str
    date: str  # ГГГГ-ММ-ДД
    a_id: int
    b_id: int
    a_source_id: str
    b_source_id: str
    result: str  # 'a' (победил A), 'b', 'draw', 'nc'
    weight_class: str | None = None
    method: str | None = None
    scheduled_rounds: int | None = None


def orientation_swap(source_fight_id: str) -> bool:
    """True: A = участник slot 2, B = участник slot 1. Не зависит от результата боя."""
    return bool(hashlib.sha256(source_fight_id.encode("utf-8")).digest()[0] & 1)


_SQL = """
SELECT f.id, f.source_fight_id, e.event_date, f.weight_class, f.method, f.scheduled_rounds,
       p1.fighter_id, p1.outcome, fi1.source_fighter_id,
       p2.fighter_id, p2.outcome, fi2.source_fighter_id
FROM fights f
JOIN events e ON e.id = f.event_id
JOIN fight_participants p1 ON p1.fight_id = f.id AND p1.slot = 1
JOIN fight_participants p2 ON p2.fight_id = f.id AND p2.slot = 2
JOIN fighters fi1 ON fi1.id = p1.fighter_id
JOIN fighters fi2 ON fi2.id = p2.fighter_id
WHERE f.status = 'completed' AND e.source_id = (SELECT id FROM sources WHERE name = ?)
ORDER BY e.event_date, f.id
"""


def load_fight_records(conn: sqlite3.Connection, source_name: str = "ufcstats") -> tuple[list[FightRecord], dict]:
    """Загружает завершённые бои источника. Возвращает (бои, сколько пропущено и почему)."""
    skipped = {"no_date": 0, "no_outcome": 0}
    records: list[FightRecord] = []
    for row in conn.execute(_SQL, (source_name,)):
        (fid, sfid, date, wclass, method, rounds, f1, o1, s1, f2, o2, s2) = tuple(row)
        if not date:
            skipped["no_date"] += 1
            continue
        if (o1, o2) == ("win", "loss"):
            winner = 1
        elif (o1, o2) == ("loss", "win"):
            winner = 2
        elif (o1, o2) == ("draw", "draw"):
            winner = 0
        elif (o1, o2) == ("no_contest", "no_contest"):
            winner = -1
        else:
            skipped["no_outcome"] += 1
            continue

        swap = orientation_swap(sfid)
        a, b = (f2, f1) if swap else (f1, f2)
        sa, sb = (s2, s1) if swap else (s1, s2)
        if winner == 0:
            result = "draw"
        elif winner == -1:
            result = "nc"
        else:
            winner_is_a = (winner == 1) != swap
            result = "a" if winner_is_a else "b"
        records.append(
            FightRecord(fid, sfid, date, a, b, sa, sb, result, wclass, method, rounds)
        )
    return records, skipped
