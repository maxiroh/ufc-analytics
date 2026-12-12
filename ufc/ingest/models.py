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
