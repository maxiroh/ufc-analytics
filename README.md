# UFC Analytics

Этап 1: каркас проекта и база данных SQLite.
Этап 2: разбор сохранённых HTML-страниц UFCStats (список турниров, страница турнира) и импорт в базу.
Этап 3 (этот архив): страницы боёв (статистика по раундам, удары по зонам и позициям, тейкдауны,
контроль) и страницы бойцов (рост, размах, стойка, дата рождения).

## Структура

```
ufc_analytics/
├── README.md
├── requirements.txt          # beautifulsoup4 (Этап 2)
├── requirements-ml.txt       # ML-библиотеки (для Этапа 4, пока необязательно)
├── data/
│   ├── inbox/                # сюда кладите сохранённые страницы UFCStats
│   ├── raw_html/             # кэш: копии импортированных страниц (создаётся сам)
│   └── ufc.db                # база данных (создаётся командой init-db)
├── logs/                     # ufc.log
├── tests/
│   ├── fixtures/             # реальные образцы страниц UFCStats (ваши файлы)
│   └── test_*.py
└── ufc/
    ├── cli.py                # команды: init-db, db-info, import-html, check-env
    ├── config.py, envcheck.py, logging_setup.py
    ├── db/                   # подключение, миграции, схема
    └── ingest/
        ├── models.py         # структуры данных парсеров
        ├── parsers.py        # разбор списка турниров и страницы турнира
        ├── fight_parser.py   # страница боя: раунды, зоны, позиции, контроль, проверки
        ├── fighter_parser.py # страница бойца: рост, размах, стойка, дата рождения
        ├── repository.py     # запись в базу без дубликатов
        └── importer.py       # определение типа страницы, кэш, транзакция на страницу
```

## Пошаговый запуск (Терминал, папка ~/ufc_analytics, окружение активно)

1. `cd ~/ufc_analytics` и `source .venv/bin/activate`
2. Распакуйте архив поверх проекта:
   `unzip -o ~/Downloads/ufc_analytics_stage3.zip -d ~/`
3. Новых библиотек нет, но на всякий случай: `python -m pip install -r requirements.txt`
4. Тесты. Ожидаемый итог: `Ran 97 tests ... OK`
   `python -m unittest discover -s tests`
5. Импорт образцов в нужном порядке (список турниров, турнир, три боя, боец):
   `python -m ufc import-html tests/fixtures/events_completed.html tests/fixtures/event_detail.html tests/fixtures/fight_5round_dec.html tests/fixtures/fight_ko.html tests/fixtures/fight_sub.html tests/fixtures/fighter.html`
   Ожидаемо в конце: round_stats 10 + 8 + 2 новых строк, fighter_profiles 1 обновлено.
6. Повторите шаг 5 (или `python -m ufc import-html tests/fixtures`): везде «0 новых».
   Если вы импортировали данные на Этапе 2, при первом запуске Этапа 3 строки турниров и боёв покажут
   «обновлено»: адреса ссылок заменены с http://ufcstats.com на https://www.ufcstats.com. Это ожидаемо.
7. `python -m ufc db-info` -> round_stats: 20, metric_observations: 3.

## Как просмотреть статистику раундов

Установите бесплатную программу «DB Browser for SQLite» (sqlitebrowser.org) и откройте файл `data/ufc.db`,
либо выполните в Терминале (встроенная в macOS программа sqlite3):
`sqlite3 -header -column data/ufc.db "select r.round_number, f.full_name, r.sig_str_landed, r.sig_str_att, r.head_landed, r.ground_landed, r.control_seconds from round_stats r join fighters f on f.id=r.fighter_id order by r.fight_id, r.round_number;"`

## Порядок импорта страниц

Всегда: список турниров -> страница турнира -> страницы боёв и бойцов этого турнира.
Страница боя ищет свой бой в базе по турниру и паре бойцов (идентификатора боя в сохранённой странице нет).
Страница бойца определяет бойца по его истории боёв. Если не получилось, используйте
`--fighter-id <16 символов из ссылки .../fighter-details/...>`.

## Как проверяются данные

При импорте боя проверяется: сумма раундов = итоги боя; голова + корпус + ноги = значимые удары;
дистанция + клинч + партер = значимые удары; число раундов = раунду окончания.
Результат проверки сохраняется в таблице metric_observations (metric = stats_consistency):
1 = всё сошлось, 0 = есть расхождения (текст расхождений рядом). Данные при расхождении не выбрасываются,
но помечаются. Время контроля (control_seconds) НЕ равно времени в партере: это приблизительный показатель.

Свои страницы можно складывать в `data/inbox/` и импортировать всей папкой:
`python -m ufc import-html data/inbox` (тип страницы определяется автоматически,
порядок файлов внутри папки алфавитный, поэтому при ошибке «не найден в базе» повторите команду после
импорта турнира).

## Как сохранять страницы

Откройте страницу в обычном браузере, дождитесь полной загрузки, затем
«Файл -> Сохранить как...» (формат «Исходный код страницы» или «Веб-страница, только HTML»).
Если вместо данных сохранилась страница проверки браузера, программа это распознает и скажет.
