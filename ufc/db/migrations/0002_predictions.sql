-- Журнал прогнозов: чтобы проверять модель на боях, которые ещё не состоялись.
-- Пара бойцов хранится в фиксированном порядке (меньший id первым).
CREATE TABLE predictions (
    id               INTEGER PRIMARY KEY,
    created_date     TEXT NOT NULL,
    as_of_date       TEXT NOT NULL,
    fighter_low_id   INTEGER NOT NULL REFERENCES fighters (id),
    fighter_high_id  INTEGER NOT NULL REFERENCES fighters (id),
    p_low            REAL NOT NULL CHECK (p_low BETWEEN 0 AND 1),
    model            TEXT NOT NULL,
    data_last_date   TEXT,
    n_train          INTEGER,
    CHECK (fighter_low_id < fighter_high_id),
    UNIQUE (fighter_low_id, fighter_high_id, as_of_date, model)
);
