"""Структуры данных, которые возвращают парсеры (без обращения к базе)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EventSummary:
    source_event_id: str
    name: str
    event_date: str | None  # ГГГГ-ММ-ДД
    location: str | None
    status: str  # 'upcoming' или 'completed'
    url: str


@dataclass(frozen=True)
class FighterRef:
    source_fighter_id: str
    full_name: str
    url: str


@dataclass(frozen=True)
class FightRow:
    """Строка боя со страницы турнира.

    fighters[0] / fighters[1] даны в порядке источника (slot 1 и slot 2).
    Это НЕ красный/синий угол. У завершённых боёв с победителем первым идёт победитель.
    outcomes: 'win' / 'loss' / 'draw' / 'no_contest' / None (результата ещё нет).
    event_totals: итоги боя с главной страницы турнира, например {'sig_str': (76, 114)}.
    В базу они НЕ записываются (статистика хранится по раундам), нужны для
    перекрёстной проверки на Этапе 3: сумма раундов должна совпасть с этими итогами.
    """

    source_fight_id: str
    url: str
    bout_order: int  # позиция на странице, 1 = самый верх (обычно главный бой)
    fighters: tuple[FighterRef, FighterRef]
    outcomes: tuple[str | None, str | None]
    weight_class: str | None
    is_title_bout: bool
    method: str | None
    method_detail: str | None
    end_round: int | None
    end_time_seconds: int | None
    bonuses: tuple[str, ...] = ()
    event_totals: dict = field(default_factory=dict)

    @property
    def status(self) -> str:
        return "completed" if self.outcomes[0] is not None else "scheduled"


@dataclass
class ParsedEventsList:
    events: list[EventSummary]
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedEventDetail:
    name: str
    event_date: str | None
    location: str | None
    fights: list[FightRow]
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Страница одного боя (fight-details)
# ---------------------------------------------------------------------------

# Названия полей совпадают с колонками таблицы round_stats.
STAT_FIELDS: tuple[str, ...] = (
    "knockdowns",
    "sig_str_landed", "sig_str_att",
    "total_str_landed", "total_str_att",
    "td_landed", "td_att",
    "sub_att", "reversals", "control_seconds",
    "head_landed", "head_att",
    "body_landed", "body_att",
    "leg_landed", "leg_att",
    "distance_landed", "distance_att",
    "clinch_landed", "clinch_att",
    "ground_landed", "ground_att",
)


@dataclass
class RoundLine:
    """Статистика одного бойца за один раунд. None = данных нет (это не ноль)."""

    source_fighter_id: str
    round_number: int
    values: dict = field(default_factory=dict)  # ключи из STAT_FIELDS


@dataclass(frozen=True)
class PageFighter:
    source_fighter_id: str
    full_name: str
    nickname: str | None
    outcome: str | None  # 'win' / 'loss' / 'draw' / 'no_contest' / None


@dataclass
class ParsedFightPage:
    source_event_id: str | None
    fighters: tuple[PageFighter, PageFighter]
    title: str | None
    is_title_bout: bool
    bonuses: tuple[str, ...]
    method_text: str | None  # например 'Decision - Unanimous'
    end_round: int | None
    end_time_seconds: int | None
    time_format: str | None  # например '5 Rnd (5-5-5-5-5)'
    scheduled_rounds: int | None
    round_minutes: tuple[int, ...]  # длина каждого раунда в минутах, если указана
    referee: str | None
    details: str | None  # для досрочных побед; у решений судей пусто
    rounds: list[RoundLine]
    totals: dict  # {source_fighter_id: {поле: значение}} из таблицы Totals
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParsedFighterPage:
    full_name: str
    nickname: str | None
    height_cm: float | None
    weight_lbs: float | None
    reach_cm: float | None
    stance: str | None
    date_of_birth: str | None
    candidate_ids: set  # идентификаторы, общие для всех боёв в истории (должен остаться один)
    warnings: list[str] = field(default_factory=list)
