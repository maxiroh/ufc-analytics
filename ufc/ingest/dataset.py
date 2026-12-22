"""Импорт CSV-файлов набора Greco1899/scrape_ufc_stats (скачивается пользователем вручную).

Правила:
  * Идентификаторы турниров, боёв и бойцов берутся из ссылок ufcstats.com, поэтому
    данные не дублируют уже импортированные страницы.
  * Уже известные значения НИКОГДА не перезаписываются: заполняются только пустые поля,
    расхождения попадают в отчёт.
  * Бойцы в файлах боёв названы только по имени. Если имя неоднозначно, программа не угадывает:
    бой пропускается, а варианты записываются в unresolved_names.csv.
  * Всё выполняется одной транзакцией; режим dry_run в конце отменяет изменения.
"""

from __future__ import annotations

import csv
import hashlib
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from ufc.ingest import repository as repo
from ufc.ingest.fighter_parser import _height_cm, _reach_cm, _weight_lbs
from ufc.ingest.models import STAT_FIELDS
from ufc.ingest.parsers import BASE_URL, parse_clock, parse_date

DATASET_SOURCE = "greco1899"
DATASET_URL = "https://github.com/Greco1899/scrape_ufc_stats"
FILES = {
    "events": "ufc_event_details.csv",
    "results": "ufc_fight_results.csv",
    "stats": "ufc_fight_stats.csv",
    "tott": "ufc_fighter_tott.csv",
    "names": "ufc_fighter_details.csv",
}
REQUIRED_COLUMNS = {
    "events": {"EVENT", "URL", "DATE", "LOCATION"},
    "results": {"EVENT", "BOUT", "OUTCOME", "WEIGHTCLASS", "METHOD", "ROUND", "TIME", "TIME FORMAT", "REFEREE", "URL"},
    "stats": {"EVENT", "BOUT", "ROUND", "FIGHTER", "KD", "SIG.STR.", "TOTAL STR.", "TD", "SUB.ATT", "REV.",
              "CTRL", "HEAD", "BODY", "LEG", "DISTANCE", "CLINCH", "GROUND"},
    "tott": {"FIGHTER", "HEIGHT", "WEIGHT", "REACH", "STANCE", "DOB", "URL"},
    "names": {"FIRST", "LAST", "NICKNAME", "URL"},
}

_ID = re.compile(r"/(?:event|fight|fighter)-details/([0-9a-f]{16})/?$")
_OUTCOMES = {
    "W/L": ("win", "loss"), "L/W": ("loss", "win"),
    "D/D": ("draw", "draw"), "NC/NC": ("no_contest", "no_contest"),
}
_METHODS = {
    "decision - unanimous": "U-DEC", "decision - split": "S-DEC", "decision - majority": "M-DEC",
    "submission": "SUB", "ko/tko": "KO/TKO", "tko - doctor's stoppage": "KO/TKO",
    "could not continue": "CNC", "dq": "DQ", "overturned": "Overturned", "other": "Other",
}
_WEIGHT_CLASSES = (
    "Women's Strawweight", "Women's Flyweight", "Women's Bantamweight", "Women's Featherweight",
    "Light Heavyweight", "Super Heavyweight", "Strawweight", "Flyweight", "Bantamweight", "Featherweight",
    "Lightweight", "Welterweight", "Middleweight", "Heavyweight", "Catch Weight", "Open Weight",
)


class DatasetError(Exception):
    """Набор нельзя импортировать (нет файлов или колонок)."""


@dataclass
class DatasetReport:
    counts: Counter = field(default_factory=Counter)
    conflicts: list = field(default_factory=list)  # расхождения с уже сохранённым
    unresolved: dict = field(default_factory=dict)  # (имя, весовая категория) -> [ссылки боёв]
    dry_run: bool = False
    bad_rows: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Чтение и разбор значений
# ---------------------------------------------------------------------------


def _clean(text: str | None) -> str:
    return " ".join((text or "").split())


def _norm(name: str) -> str:
    return _clean(name).casefold()


def _source_id(url: str) -> str | None:
    m = _ID.search(_clean(url))
    return m.group(1) if m else None


def _number(text: str) -> int | None:
    """'0.0' -> 0, '3' -> 3, '--' -> None."""
    t = _clean(text)
    return int(float(t)) if re.match(r"^\d+(\.0+)?$", t) else None


def _of(text: str) -> tuple[int | None, int | None]:
    m = re.match(r"^(\d+) of (\d+)$", _clean(text))
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def weight_class_of(raw: str) -> tuple[str | None, bool]:
    text = _clean(raw)
    is_title = "title" in text.lower()
    for name in _WEIGHT_CLASSES:  # длинные названия стоят раньше коротких
        if name.lower() in text.lower():
            return name, is_title
    return None, is_title


def method_of(raw: str) -> str | None:
    text = _clean(raw)
    return _METHODS.get(text.lower(), text) if text else None


def _time_format(raw: str) -> tuple[int | None, bool]:
    """Возвращает (запланированные раунды, подходит ли формат под раунды не длиннее 5 минут)."""
    text = _clean(raw)
    m = re.match(r"^(\d+) Rnd", text)
    rounds = int(m.group(1)) if m and 1 <= int(m.group(1)) <= 5 else None
    lengths = re.search(r"\(([\d\-]+)\)", text)
    standard = bool(lengths) and all(int(x) <= 5 for x in lengths.group(1).split("-") if x)
    return rounds, standard


def _read(folder: Path, key: str) -> list[dict]:
    path = folder / FILES[key]
    if not path.is_file():
        raise DatasetError(f"Нет файла {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS[key] - set(reader.fieldnames or [])
        if missing:
            raise DatasetError(f"{path.name}: нет колонок {', '.join(sorted(missing))}. Формат набора изменился.")
        return list(reader)


def _load_overrides(path: Path | None) -> dict:
    """name_overrides.csv: NAME,WEIGHTCLASS,URL - ручное решение для тёзок."""
    if path is None or not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        out = {}
        for row in csv.DictReader(handle):
            fid = _source_id(row.get("URL", ""))
            if fid:
                out[(_norm(row.get("NAME", "")), weight_class_of(row.get("WEIGHTCLASS", ""))[0])] = fid
    return out


# ---------------------------------------------------------------------------
# Импорт
# ---------------------------------------------------------------------------


class _Importer:
    def __init__(self, conn: sqlite3.Connection, folder: Path, overrides: dict, today: date):
        self.conn = conn
        self.folder = folder
        self.overrides = overrides
        self.today = today.isoformat()
        self.report = DatasetReport()
        self._fighter_cache: dict = {}

    def run(self) -> DatasetReport:
        data = {key: _read(self.folder, key) for key in FILES}
        self.source_id = repo.get_source_id(self.conn)
        self.conn.execute(
            "INSERT OR IGNORE INTO sources (name, base_url, notes) VALUES (?, ?, ?)",
            (DATASET_SOURCE, DATASET_URL, "CSV-копия данных UFCStats, скачанная вручную"),
        )
        self.dataset_id = repo.get_source_id(self.conn, DATASET_SOURCE)
        self.raw_ids = {key: self._log_file(FILES[key]) for key in ("events", "results", "stats", "tott")}

        self._index_fighters(data["tott"], data["names"])
        events = self._events(data["events"], data["results"])
        fights = self._fights(data["results"], events)
        self._stats(data["stats"], fights)
        return self.report

    def _log_file(self, name: str) -> int:
        path = self.folder / name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        url = f"dataset:Greco1899/scrape_ufc_stats/{name}"
        self.conn.execute(
            "INSERT OR IGNORE INTO raw_pages (source_id, url, fetched_at, content_sha256, file_path)"
            " VALUES (?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'), ?, ?)",
            (self.dataset_id, url, sha, str(path)),
        )
        return self.conn.execute(
            "SELECT id FROM raw_pages WHERE url = ? AND content_sha256 = ?", (url, sha)
        ).fetchone()[0]

    # -- бойцы --------------------------------------------------------------
    def _index_fighters(self, tott: list[dict], names: list[dict]) -> None:
        self.profiles: dict[str, dict] = {}
        self.by_name: dict[str, set] = defaultdict(set)
        for row in tott:
            fid = _source_id(row["URL"])
            name = _clean(row["FIGHTER"])
            if not fid or not name:
                continue
            self.by_name[_norm(name)].add(fid)
            self.profiles[fid] = {
                "full_name": name,
                "height_cm": _height_cm(_clean(row["HEIGHT"])),
                "weight_lbs": _weight_lbs(_clean(row["WEIGHT"])),
                "reach_cm": _reach_cm(_clean(row["REACH"])),
                "stance": _clean(row["STANCE"]) if _clean(row["STANCE"]) not in ("", "--") else None,
                "date_of_birth": parse_date(row["DOB"]),
            }
        for row in names:
            fid = _source_id(row["URL"])
            name = _clean(f"{row['FIRST']} {row['LAST']}")
            if not fid or not name:
                continue
            self.by_name[_norm(name)].add(fid)
            profile = self.profiles.setdefault(fid, {"full_name": name})
            profile["nickname"] = _clean(row["NICKNAME"]) or None

    def _fighter_db_id(self, fid: str, fallback_name: str) -> int:
        """Находит или создаёт бойца; пустые поля профиля заполняет (один раз за импорт)."""
        if fid in self._fighter_cache:
            return self._fighter_cache[fid]
        profile = self.profiles.get(fid, {})
        row = self.conn.execute(
            "SELECT * FROM fighters WHERE source_id = ? AND source_fighter_id = ?", (self.source_id, fid)
        ).fetchone()
        if row is None:
            db_id = self.conn.execute(
                "INSERT INTO fighters (source_id, source_fighter_id, full_name, source_url) VALUES (?, ?, ?, ?)",
                (self.source_id, fid, profile.get("full_name") or fallback_name,
                 f"{BASE_URL}/fighter-details/{fid}"),
            ).lastrowid
            self.report.counts["fighters_new"] += 1
            row = self.conn.execute("SELECT * FROM fighters WHERE id = ?", (db_id,)).fetchone()
        self._fill("fighters", row, {k: v for k, v in profile.items() if k != "full_name"}, f"боец {fid}")
        self._fighter_cache[fid] = row["id"]
        return row["id"]

    def _fill(self, table: str, row: sqlite3.Row, new: dict, label: str) -> None:
        """Заполняет только пустые поля; отличающиеся значения записывает в расхождения."""
        empty = {}
        for key, value in new.items():
            if value is None:
                continue
            if row[key] is None:
                empty[key] = value
            elif row[key] != value and key in ("date_of_birth", "height_cm", "end_round", "end_time_seconds", "method"):
                self.report.conflicts.append(f"{label}: {key} в базе {row[key]!r}, в наборе {value!r}")
        if empty:
            repo._merge_update(self.conn, table, row["id"], row, empty)

    # -- турниры ------------------------------------------------------------
    def _events(self, rows: list[dict], results: list[dict]) -> dict:
        with_results = {_clean(r["EVENT"]) for r in results}
        events: dict[str, int] = {}
        for row in rows:
            eid, name = _source_id(row["URL"]), _clean(row["EVENT"])
            if not eid or not name:
                self.report.counts["events_skipped"] += 1
                continue
            event_date = parse_date(row["DATE"])
            completed = name in with_results or bool(event_date and event_date < self.today)
            status = "completed" if completed else "upcoming"
            old = self.conn.execute(
                "SELECT * FROM events WHERE source_id = ? AND source_event_id = ?", (self.source_id, eid)
            ).fetchone()
            if old is None:
                db_id = self.conn.execute(
                    "INSERT INTO events (source_id, source_event_id, name, event_date, location, status, source_url)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (self.source_id, eid, name, event_date, _clean(row["LOCATION"]) or None, status,
                     f"{BASE_URL}/event-details/{eid}"),
                ).lastrowid
                self.report.counts["events_new"] += 1
            else:
                db_id = old["id"]
                self._fill("events", old, {"event_date": event_date, "location": _clean(row["LOCATION"]) or None},
                           f"турнир {name}")
                if old["status"] == "upcoming" and completed:
                    self.conn.execute("UPDATE events SET status = 'completed' WHERE id = ?", (db_id,))
            events[name] = db_id
        return events

    # -- бои ----------------------------------------------------------------
    def _resolve(self, name: str, weight_class: str | None) -> str | None:
        override = self.overrides.get((_norm(name), weight_class))
        if override:
            return override
        candidates = self.by_name.get(_norm(name), set())
        return next(iter(candidates)) if len(candidates) == 1 else None

    def _fights(self, rows: list[dict], events: dict) -> dict:
        """Возвращает {(турнир, бой): сведения} для привязки статистики."""
        out: dict = {}
        seen: set[str] = set()
        order: Counter = Counter()
        for row in rows:
            event_name, bout = _clean(row["EVENT"]), _clean(row["BOUT"])
            fight_sid = _source_id(row["URL"])
            names = [_clean(x) for x in bout.split(" vs. ")]
            outcomes = _OUTCOMES.get(_clean(row["OUTCOME"]).upper())
            order[event_name] += 1
            if not fight_sid or fight_sid in seen or len(names) != 2 or outcomes is None:
                self.report.counts["fights_skipped_bad_row"] += 1
                self.report.bad_rows.append(f"{event_name} | {bout} | OUTCOME={row['OUTCOME']!r}")
                continue
            if event_name not in events:
                self.report.counts["fights_skipped_no_event"] += 1
                continue
            seen.add(fight_sid)

            weight_class, is_title = weight_class_of(row["WEIGHTCLASS"])
            rounds, standard = _time_format(row["TIME FORMAT"])
            end_round = _number(row["ROUND"])
            end_round = end_round if end_round and 1 <= end_round <= 5 else None
            end_time = parse_clock(row["TIME"])
            end_time = end_time if end_time is not None and end_time <= 300 else None
            values = {
                "weight_class": weight_class,
                "scheduled_rounds": rounds,
                "method": method_of(row["METHOD"]),
                "end_round": end_round,
                "end_time_seconds": end_time,
                "referee": _clean(row["REFEREE"]) or None,
            }

            old = self.conn.execute(
                "SELECT * FROM fights WHERE source_id = ? AND source_fight_id = ?", (self.source_id, fight_sid)
            ).fetchone()
            if old is not None:
                # Участники уже известны из страниц: тёзок разрешать не нужно.
                known = {
                    _norm(r["full_name"]): (r["fighter_id"], r["outcome"])
                    for r in self.conn.execute(
                        "SELECT p.fighter_id, p.outcome, f.full_name FROM fight_participants p "
                        "JOIN fighters f ON f.id = p.fighter_id WHERE p.fight_id = ?", (old["id"],)
                    )
                }
                if set(known) != {_norm(n) for n in names}:
                    self.report.conflicts.append(f"бой {fight_sid} ({bout}): в базе другие участники, не изменён")
                    continue
                fighter_ids = [known[_norm(n)][0] for n in names]
                for n, outcome in zip(names, outcomes):
                    stored = known[_norm(n)][1]
                    if stored is None:
                        self.conn.execute(
                            "UPDATE fight_participants SET outcome = ? WHERE fight_id = ? AND fighter_id = ?",
                            (outcome, old["id"], known[_norm(n)][0]),
                        )
                    elif stored != outcome:
                        self.report.conflicts.append(
                            f"бой {fight_sid}: результат {n} в базе {stored}, в наборе {outcome}"
                        )
                self._fill("fights", old, values, f"бой {fight_sid}")
                fight_db = old["id"]
                self.report.counts["fights_existing"] += 1
            else:
                resolved = [self._resolve(n, weight_class) for n in names]
                if None in resolved or resolved[0] == resolved[1]:
                    for n, fid in zip(names, resolved):
                        if fid is None:
                            self.report.unresolved.setdefault((n, weight_class), []).append(row["URL"])
                    self.report.counts["fights_skipped_names"] += 1
                    continue
                fighter_ids = [self._fighter_db_id(fid, n) for fid, n in zip(resolved, names)]
                fight_db = self.conn.execute(
                    "INSERT INTO fights (source_id, source_fight_id, event_id, bout_order, weight_class,"
                    " is_title_bout, status, method, end_round, end_time_seconds, referee, scheduled_rounds,"
                    " source_url) VALUES (?, ?, ?, ?, ?, ?, 'completed', ?, ?, ?, ?, ?, ?)",
                    (self.source_id, fight_sid, events[event_name], order[event_name], weight_class,
                     int(is_title), values["method"], end_round, end_time, values["referee"], rounds,
                     f"{BASE_URL}/fight-details/{fight_sid}"),
                ).lastrowid
                for slot, (fighter_id, outcome) in enumerate(zip(fighter_ids, outcomes), start=1):
                    self.conn.execute(
                        "INSERT INTO fight_participants (fight_id, fighter_id, slot, outcome) VALUES (?, ?, ?, ?)",
                        (fight_db, fighter_id, slot, outcome),
                    )
                self._observe(fight_db, "origin", None, "Greco1899/scrape_ufc_stats", "measured",
                              self.raw_ids["results"], None)
                self.report.counts["fights_new"] += 1

            out[(event_name, bout)] = {
                "fight_id": fight_db,
                "fighters": {_norm(n): fid for n, fid in zip(names, fighter_ids)},
                "standard": standard,
                "end_round": end_round,
            }
        return out

    def _observe(self, fight_id, metric, value_num, value_text, kind, raw_page_id, n_obs) -> None:
        self.conn.execute(
            "DELETE FROM metric_observations WHERE subject_type = 'fight' AND subject_id = ? AND metric = ?",
            (fight_id, metric),
        )
        self.conn.execute(
            "INSERT INTO metric_observations (subject_type, subject_id, metric, value_num, value_text, kind,"
            " source_id, raw_page_id, n_obs) VALUES ('fight', ?, ?, ?, ?, ?, ?, ?, ?)",
            (fight_id, metric, value_num, value_text, kind, self.dataset_id, raw_page_id, n_obs),
        )

    # -- статистика раундов ---------------------------------------------------
    def _stat_values(self, row: dict) -> dict:
        values = {
            "knockdowns": _number(row["KD"]),
            "sub_att": _number(row["SUB.ATT"]),
            "reversals": _number(row["REV."]),
            "control_seconds": parse_clock(row["CTRL"]),
        }
        for column, key in (("SIG.STR.", "sig_str"), ("TOTAL STR.", "total_str"), ("TD", "td"), ("HEAD", "head"),
                            ("BODY", "body"), ("LEG", "leg"), ("DISTANCE", "distance"), ("CLINCH", "clinch"),
                            ("GROUND", "ground")):
            values[f"{key}_landed"], values[f"{key}_att"] = _of(row[column])
        return values

    def _stats(self, rows: list[dict], fights: dict) -> None:
        grouped: dict = defaultdict(dict)
        for row in rows:
            key = (_clean(row["EVENT"]), _clean(row["BOUT"]))
            info = fights.get(key)
            m = re.match(r"^Round (\d+)$", _clean(row["ROUND"]))
            if info is None or not m:
                if _clean(row["FIGHTER"]):
                    self.report.counts["stat_rows_unmatched"] += 1
                continue
            fighter_id = info["fighters"].get(_norm(row["FIGHTER"]))
            if fighter_id is None:
                self.report.counts["stat_rows_unmatched"] += 1
                continue
            grouped[key].setdefault((fighter_id, int(m.group(1))), self._stat_values(row))

        columns = ("fight_id", "fighter_id", "round_number") + STAT_FIELDS
        for key, lines in grouped.items():
            info = fights[key]
            fight_id = info["fight_id"]
            invalid = not info["standard"] or any(
                rnd > 5
                or (v["control_seconds"] or 0) > 300
                or any(
                    v[f"{k}_landed"] is not None and v[f"{k}_att"] is not None and v[f"{k}_landed"] > v[f"{k}_att"]
                    for k in ("sig_str", "total_str", "td", "head", "body", "leg", "distance", "clinch", "ground")
                )
                for (_, rnd), v in lines.items()
            )
            if invalid:
                self.report.counts["fights_stats_nonstandard"] += 1
                continue

            existing = {
                (r["fighter_id"], r["round_number"]): r
                for r in self.conn.execute("SELECT * FROM round_stats WHERE fight_id = ?", (fight_id,))
            }
            if existing:
                # Статистика со страниц главнее. Набор используется только для сверки.
                for line_key, v in lines.items():
                    old = existing.get(line_key)
                    if old is not None and all(old[f] == v[f] for f in STAT_FIELDS):
                        self.report.counts["rounds_match"] += 1
                    else:
                        self.report.counts["rounds_differ"] += 1
                        self.report.conflicts.append(f"бой {fight_id}, раунд {line_key[1]}: статистика отличается")
                continue

            problems = self._check(lines, info["end_round"])
            self.conn.executemany(
                f"INSERT INTO round_stats ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                [(fight_id, fid, rnd, *[v[f] for f in STAT_FIELDS]) for (fid, rnd), v in lines.items()],
            )
            self.report.counts["rounds_new"] += len(lines)
            if problems:
                self.report.counts["fights_stats_flagged"] += 1
            self._observe(fight_id, "stats_consistency", 0.0 if problems else 1.0,
                          "; ".join(problems) if problems else "ok", "derived", self.raw_ids["stats"], len(lines))

    @staticmethod
    def _check(lines: dict, end_round: int | None) -> list[str]:
        problems = []
        numbers = defaultdict(list)
        for (fid, rnd), v in lines.items():
            numbers[fid].append(rnd)
            for suffix in ("landed", "att"):
                sig = v[f"sig_str_{suffix}"]
                for zones in (("head", "body", "leg"), ("distance", "clinch", "ground")):
                    parts = [v[f"{z}_{suffix}"] for z in zones]
                    if sig is not None and None not in parts and sum(parts) != sig:
                        problems.append(f"р.{rnd}: {'+'.join(zones)} ({suffix}) != значимые удары")
        if len(numbers) != 2:
            problems.append("статистика есть не для обоих бойцов")
        if end_round and any(sorted(n) != list(range(1, end_round + 1)) for n in numbers.values()):
            problems.append("число раундов не совпадает с раундом окончания")
        return problems


def import_dataset(
    conn: sqlite3.Connection,
    folder: Path,
    overrides_path: Path | None = None,
    dry_run: bool = False,
    today: date | None = None,
) -> DatasetReport:
    importer = _Importer(conn, folder, _load_overrides(overrides_path), today or date.today())
    try:
        report = importer.run()
    except BaseException:
        conn.rollback()
        raise
    if dry_run:
        conn.rollback()
    else:
        conn.commit()
    report.dry_run = dry_run
    return report


def write_unresolved(report: DatasetReport, folder: Path, target: Path) -> None:
    """Записывает неоднозначные имена с вариантами, чтобы пользователь мог выбрать вручную."""
    tott = {_source_id(r["URL"]): r for r in _read(folder, "tott")}
    index: dict = defaultdict(set)
    for fid, r in tott.items():
        index[_norm(r["FIGHTER"])].add(fid)
    for r in _read(folder, "names"):
        index[_norm(f"{r['FIRST']} {r['LAST']}")].add(_source_id(r["URL"]))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        out = csv.writer(handle)
        out.writerow(["NAME", "WEIGHTCLASS", "URL", "LISTED_WEIGHT", "DOB", "FIGHTS_SKIPPED"])
        for (name, weight_class), fights in sorted(report.unresolved.items(), key=lambda x: -len(x[1])):
            for fid in sorted(i for i in index.get(_norm(name), set()) if i) or [None]:
                row = tott.get(fid, {})
                out.writerow([name, weight_class or "", f"{BASE_URL}/fighter-details/{fid}" if fid else "",
                              row.get("WEIGHT", ""), row.get("DOB", ""), len(fights)])
