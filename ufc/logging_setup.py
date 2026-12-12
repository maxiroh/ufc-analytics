"""Настройка логирования: вывод в консоль и в файл logs/ufc.log."""

import logging
from logging.handlers import RotatingFileHandler

from ufc import config


def setup_logging(level: int = logging.INFO) -> None:
    """Настраивает корневой логгер. Безопасно вызывать повторно."""
    root = logging.getLogger()
    if getattr(root, "_ufc_configured", False):
        root.setLevel(level)
        return

    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    try:
        config.LOG_DIR.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            config.LOG_DIR / "ufc.log",
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError as exc:  # например, нет прав на запись
        root.warning("Не удалось создать файл лога: %s", exc)

    root._ufc_configured = True  # type: ignore[attr-defined]
