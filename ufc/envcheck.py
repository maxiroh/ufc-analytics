"""Проверка окружения: Python, macOS, архитектура процессора, библиотеки.

Запуск:  python -m ufc check-env           (быстрая проверка)
         python -m ufc check-env --deep    (плюс мини-обучение моделей)
"""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys

MIN_PYTHON = (3, 11)

# (имя для импорта, имя для pip, нужна ли уже на Этапе 1)
LIBRARIES = [
    ("numpy", "numpy", False),
    ("pandas", "pandas", False),
    ("scipy", "scipy", False),
    ("sklearn", "scikit-learn", False),
    ("xgboost", "xgboost", False),
    ("matplotlib", "matplotlib", False),
    ("requests", "requests", False),
    ("bs4", "beautifulsoup4", False),
    ("lxml", "lxml", False),
]


def _running_under_rosetta() -> bool | None:
    """True, если Python на Apple Silicon запущен через Rosetta (медленнее, лишние проблемы)."""
    if sys.platform != "darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "sysctl.proc_translated"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip()
    if value == "1":
        return True
    if value == "0":
        return False
    return None  # Mac на Intel или не удалось определить


def _check_library(import_name: str) -> tuple[str, str | None]:
    """Возвращает (статус, версия|сообщение). Статус: ok / missing / broken."""
    try:
        module = importlib.import_module(import_name)
    except ModuleNotFoundError:
        return "missing", None
    except Exception as exc:  # библиотека есть, но не запускается
        return "broken", f"{type(exc).__name__}: {exc}"
    return "ok", getattr(module, "__version__", "версия неизвестна")


def _deep_checks() -> list[str]:
    """Мини-обучение моделей. Проверяет, что библиотеки реально работают, а не только импортируются."""
    problems: list[str] = []

    try:
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 4))
        y = (x[:, 0] + 0.5 * x[:, 1] + rng.normal(scale=0.5, size=200) > 0).astype(int)
    except Exception as exc:
        return [f"numpy: не удалось создать тестовые данные ({exc})"]

    try:
        from sklearn.linear_model import LogisticRegression

        LogisticRegression().fit(x, y)
        print("  [OK] scikit-learn: LogisticRegression обучилась")
    except ModuleNotFoundError:
        print("  [--] scikit-learn не установлена, проверка пропущена")
    except Exception as exc:
        problems.append(f"scikit-learn: {type(exc).__name__}: {exc}")

    try:
        from xgboost import XGBClassifier

        XGBClassifier(n_estimators=10, max_depth=2, n_jobs=os.cpu_count() or 1).fit(x, y)
        print("  [OK] xgboost: XGBClassifier обучилась")
    except ModuleNotFoundError:
        print("  [--] xgboost не установлена, проверка пропущена")
    except Exception as exc:
        text = f"xgboost: {type(exc).__name__}: {exc}"
        if "libomp" in str(exc).lower() or "openmp" in str(exc).lower():
            text += "\n      Подсказка: выполните в Терминале: brew install libomp"
        problems.append(text)

    return problems


def run_checks(deep: bool = False) -> int:
    """Печатает отчёт. Возвращает 0, если критичных проблем нет, иначе 1."""
    critical = 0

    print("=== Проверка окружения ===")
    print(f"Python:        {platform.python_version()}  ({sys.executable})")
    print(f"Система:       {platform.platform()}")
    print(f"Архитектура:   {platform.machine()}")
    print(f"Ядер CPU:      {os.cpu_count()}")

    if sys.version_info < MIN_PYTHON:
        print(f"[ОШИБКА] Нужен Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} или новее.")
        critical += 1

    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        print("Виртуальное окружение: активно [OK]")
    else:
        print("[ВНИМАНИЕ] Виртуальное окружение (.venv) не активно. См. инструкцию в README.")

    if sys.platform == "darwin":
        if platform.machine() != "arm64":
            rosetta = _running_under_rosetta()
            if rosetta:
                print(
                    "[ВНИМАНИЕ] Python работает через Rosetta (x86_64) на Apple Silicon. "
                    "Лучше установить родную arm64-версию Python."
                )
            else:
                print(f"[ВНИМАНИЕ] Архитектура {platform.machine()}, а не arm64.")
        else:
            print("Python родной для Apple Silicon (arm64) [OK]")

    import sqlite3

    print(f"SQLite:        {sqlite3.sqlite_version} [OK]")

    print("\n--- Библиотеки (на Этапе 1 все необязательны) ---")
    broken: list[str] = []
    for import_name, pip_name, _required in LIBRARIES:
        status, info = _check_library(import_name)
        if status == "ok":
            print(f"  [OK] {pip_name}: {info}")
        elif status == "missing":
            print(f"  [--] {pip_name}: не установлена")
        else:
            print(f"  [ОШИБКА] {pip_name}: установлена, но не работает: {info}")
            broken.append(pip_name)

    if broken:
        critical += 1

    if deep:
        print("\n--- Глубокая проверка (мини-обучение) ---")
        problems = _deep_checks()
        for text in problems:
            print(f"  [ОШИБКА] {text}")
        if problems:
            critical += 1

    print()
    if critical:
        print("Итог: есть проблемы, см. сообщения выше.")
        return 1
    print("Итог: критичных проблем не найдено.")
    return 0
