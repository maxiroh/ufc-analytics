-- Миграция 0001: начальная схема базы данных.
-- Принципы:
--   * Один боец / бой / турнир = одна строка (защита от дублей через UNIQUE).
--   * Статистика хранится ТОЛЬКО по раундам. Итоги боя считаются суммой раундов,
--     чтобы не было двойного счёта (раунды + итог).
--   * Каждая расчётная метрика получает запись о происхождении (metric_observations).

CREATE TABLE sources (
    id        INTEGER PRIMARY KEY,
    name      TEXT NOT NULL UNIQUE,
    base_url  TEXT,
    notes     TEXT
);

INSERT INTO sources (name, base_url, notes)
VALUES ('ufcstats', 'http://ufcstats.com', 'Основной источник статистики боёв и бойцов');

-- Журнал скачанных страниц: что, когда и какой версии мы получили.
CREATE TABLE raw_pages (
    id              INTEGER PRIMARY KEY,
    source_id       INTEGER NOT NULL REFERENCES sources (id),
    url             TEXT NOT NULL,
    fetched_at      TEXT NOT NULL,
    http_status     INTEGER,
    content_sha256  TEXT,
    file_path       TEXT,
    UNIQUE (url, content_sha256)
);

CREATE TABLE events (
    id               INTEGER PRIMARY KEY,
    source_id        INTEGER NOT NULL REFERENCES sources (id),
    source_event_id  TEXT NOT NULL,
    name             TEXT NOT NULL,
    event_date       TEXT,                      -- формат ГГГГ-ММ-ДД
    location         TEXT,
    status           TEXT NOT NULL DEFAULT 'completed'
                     CHECK (status IN ('upcoming', 'completed')),
    source_url       TEXT,
    created_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (source_id, source_event_id)
);

CREATE TABLE fighters (
    id                  INTEGER PRIMARY KEY,
    source_id           INTEGER NOT NULL REFERENCES sources (id),
    source_fighter_id   TEXT NOT NULL,
    full_name           TEXT NOT NULL,
    nickname            TEXT,
    height_cm           REAL CHECK (height_cm IS NULL OR height_cm > 0),
    weight_lbs          REAL CHECK (weight_lbs IS NULL OR weight_lbs > 0),
    reach_cm            REAL CHECK (reach_cm IS NULL OR reach_cm > 0),
    stance              TEXT,
    date_of_birth       TEXT,                   -- формат ГГГГ-ММ-ДД
    source_url          TEXT,
    created_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (source_id, source_fighter_id)
);

CREATE TABLE fights (
    id                INTEGER PRIMARY KEY,
    source_id         INTEGER NOT NULL REFERENCES sources (id),
    source_fight_id   TEXT NOT NULL,
    event_id          INTEGER NOT NULL REFERENCES events (id),
    bout_order        INTEGER,
    weight_class      TEXT,
    is_title_bout     INTEGER NOT NULL DEFAULT 0 CHECK (is_title_bout IN (0, 1)),
    scheduled_rounds  INTEGER CHECK (scheduled_rounds IS NULL OR scheduled_rounds BETWEEN 1 AND 5),
    status            TEXT NOT NULL DEFAULT 'completed'
                      CHECK (status IN ('scheduled', 'completed')),
    method            TEXT,                     -- KO/TKO, Submission, Decision ...
    method_detail     TEXT,
    end_round         INTEGER CHECK (end_round IS NULL OR end_round BETWEEN 1 AND 5),
    end_time_seconds  INTEGER CHECK (end_time_seconds IS NULL OR end_time_seconds BETWEEN 0 AND 300),
    referee           TEXT,
    source_url        TEXT,
    created_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (source_id, source_fight_id)
);

-- Участники боя. slot = порядок на странице источника (1 или 2).
-- ВАЖНО: slot НЕ означает красный/синий угол и НЕ означает победителя.
CREATE TABLE fight_participants (
    fight_id    INTEGER NOT NULL REFERENCES fights (id),
    fighter_id  INTEGER NOT NULL REFERENCES fighters (id),
    slot        INTEGER NOT NULL CHECK (slot IN (1, 2)),
    outcome     TEXT CHECK (outcome IS NULL OR outcome IN ('win', 'loss', 'draw', 'no_contest')),
    PRIMARY KEY (fight_id, fighter_id),
    UNIQUE (fight_id, slot)
);

-- Статистика бойца за ОДИН раунд одного боя.
-- Пустое значение (NULL) = данных нет. Это не то же самое, что 0.
CREATE TABLE round_stats (
    fight_id            INTEGER NOT NULL,
    fighter_id          INTEGER NOT NULL,
    round_number        INTEGER NOT NULL CHECK (round_number BETWEEN 1 AND 5),
    knockdowns          INTEGER CHECK (knockdowns IS NULL OR knockdowns >= 0),
    sig_str_landed      INTEGER CHECK (sig_str_landed IS NULL OR sig_str_landed >= 0),
    sig_str_att         INTEGER CHECK (sig_str_att IS NULL OR sig_str_att >= 0),
    total_str_landed    INTEGER CHECK (total_str_landed IS NULL OR total_str_landed >= 0),
    total_str_att       INTEGER CHECK (total_str_att IS NULL OR total_str_att >= 0),
    td_landed           INTEGER CHECK (td_landed IS NULL OR td_landed >= 0),
    td_att              INTEGER CHECK (td_att IS NULL OR td_att >= 0),
    sub_att             INTEGER CHECK (sub_att IS NULL OR sub_att >= 0),
    reversals           INTEGER CHECK (reversals IS NULL OR reversals >= 0),
    control_seconds     INTEGER CHECK (control_seconds IS NULL OR control_seconds BETWEEN 0 AND 300),
    head_landed         INTEGER CHECK (head_landed IS NULL OR head_landed >= 0),
    head_att            INTEGER CHECK (head_att IS NULL OR head_att >= 0),
    body_landed         INTEGER CHECK (body_landed IS NULL OR body_landed >= 0),
    body_att            INTEGER CHECK (body_att IS NULL OR body_att >= 0),
    leg_landed          INTEGER CHECK (leg_landed IS NULL OR leg_landed >= 0),
    leg_att             INTEGER CHECK (leg_att IS NULL OR leg_att >= 0),
    distance_landed     INTEGER CHECK (distance_landed IS NULL OR distance_landed >= 0),
    distance_att        INTEGER CHECK (distance_att IS NULL OR distance_att >= 0),
    clinch_landed       INTEGER CHECK (clinch_landed IS NULL OR clinch_landed >= 0),
    clinch_att          INTEGER CHECK (clinch_att IS NULL OR clinch_att >= 0),
    ground_landed       INTEGER CHECK (ground_landed IS NULL OR ground_landed >= 0),
    ground_att          INTEGER CHECK (ground_att IS NULL OR ground_att >= 0),
    PRIMARY KEY (fight_id, fighter_id, round_number),
    FOREIGN KEY (fight_id, fighter_id) REFERENCES fight_participants (fight_id, fighter_id),
    CHECK (sig_str_landed IS NULL OR sig_str_att IS NULL OR sig_str_landed <= sig_str_att),
    CHECK (total_str_landed IS NULL OR total_str_att IS NULL OR total_str_landed <= total_str_att),
    CHECK (td_landed IS NULL OR td_att IS NULL OR td_landed <= td_att),
    CHECK (head_landed IS NULL OR head_att IS NULL OR head_landed <= head_att),
    CHECK (body_landed IS NULL OR body_att IS NULL OR body_landed <= body_att),
    CHECK (leg_landed IS NULL OR leg_att IS NULL OR leg_landed <= leg_att),
    CHECK (distance_landed IS NULL OR distance_att IS NULL OR distance_landed <= distance_att),
    CHECK (clinch_landed IS NULL OR clinch_att IS NULL OR clinch_landed <= clinch_att),
    CHECK (ground_landed IS NULL OR ground_att IS NULL OR ground_landed <= ground_att)
);

-- Происхождение и достоверность метрик (особенно расчётных).
--   kind: measured = измерено источником, derived = рассчитано нами из измеренного,
--         estimate = приблизительная оценка, proxy = косвенный показатель
--         (например, время контроля вместо времени в партере).
--   as_of_date: на какую дату актуально значение (для защиты от утечки данных из будущего).
CREATE TABLE metric_observations (
    id            INTEGER PRIMARY KEY,
    subject_type  TEXT NOT NULL CHECK (subject_type IN ('fighter', 'fight', 'fight_participant')),
    subject_id    INTEGER NOT NULL,
    metric        TEXT NOT NULL,
    value_num     REAL,
    value_text    TEXT,
    kind          TEXT NOT NULL CHECK (kind IN ('measured', 'derived', 'estimate', 'proxy')),
    source_id     INTEGER REFERENCES sources (id),
    raw_page_id   INTEGER REFERENCES raw_pages (id),
    n_obs         INTEGER CHECK (n_obs IS NULL OR n_obs >= 0),
    confidence    REAL CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    as_of_date    TEXT,
    observed_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX idx_events_date ON events (event_date);
CREATE INDEX idx_fights_event ON fights (event_id);
CREATE INDEX idx_participants_fighter ON fight_participants (fighter_id);
CREATE INDEX idx_round_stats_fighter ON round_stats (fighter_id);
CREATE INDEX idx_observations_subject ON metric_observations (subject_type, subject_id, metric);
