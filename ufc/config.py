"""Пути и настройки проекта.

Все пути можно переопределить переменными окружения:
    UFC_DATA_DIR  - папка для данных (по умолчанию <проект>/data)
    UFC_DB_PATH   - файл базы данных (по умолчанию <UFC_DATA_DIR>/ufc.db)
"""

import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = Path(os.environ.get("UFC_DATA_DIR", PROJECT_ROOT / "data"))
DB_PATH: Path = Path(os.environ.get("UFC_DB_PATH", DATA_DIR / "ufc.db"))
RAW_HTML_DIR: Path = DATA_DIR / "raw_html"
LOG_DIR: Path = PROJECT_ROOT / "logs"

# Идентификатор источника по умолчанию (создаётся миграцией 0001).
SOURCE_UFCSTATS: str = "ufcstats"

# Папка, куда можно класть вручную сохранённые HTML-страницы UFCStats для импорта.
INBOX_DIR: Path = DATA_DIR / "inbox"

# --- Настройки загрузчика (Этап 3б) ---
# Честный идентификатор программы. Мы не маскируемся под браузер.
USER_AGENT: str = "ufc-analytics-personal-research/0.3 (personal non-commercial research)"
# Минимальная пауза между запросами к сайту, секунд. Ниже этого значения не опускаемся.
MIN_DELAY_SECONDS: float = 5.0
# Разрешённые адреса: запросы и перенаправления только на эти хосты.
ALLOWED_HOSTS: tuple[str, ...] = ("www.ufcstats.com", "ufcstats.com")
