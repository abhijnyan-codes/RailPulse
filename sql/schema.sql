-- RailPulse schema. Re-running this file drops and recreates everything.

DROP VIEW  IF EXISTS arrivals;
DROP TABLE IF EXISTS stops, journeys, trains CASCADE;

CREATE TABLE trains (
    train_number TEXT PRIMARY KEY,
    train_name   TEXT NOT NULL,
    category     TEXT NOT NULL            -- 'Unknown' where the source leaves it blank
);

CREATE TABLE journeys (
    journey_id          BIGINT PRIMARY KEY,
    train_number        TEXT NOT NULL REFERENCES trains (train_number),
    start_date          DATE NOT NULL,
    origin_station      TEXT NOT NULL,
    destination_station TEXT NOT NULL,
    n_stops             INTEGER NOT NULL,
    UNIQUE (train_number, start_date)
);

CREATE TABLE stops (
    journey_id          BIGINT  NOT NULL REFERENCES journeys (journey_id),
    seq                 INTEGER NOT NULL,
    station_code        TEXT    NOT NULL,
    scheduled_arrival   TIMESTAMPTZ,      -- NULL at the origin
    actual_arrival      TIMESTAMPTZ,
    scheduled_departure TIMESTAMPTZ,      -- NULL at the destination
    actual_departure    TIMESTAMPTZ,      -- NULL at many intermediate stops (source limitation)
    arrival_delay_min   INTEGER,
    departure_delay_min INTEGER,
    is_final_stop       BOOLEAN NOT NULL,
    PRIMARY KEY (journey_id, seq)
);

CREATE INDEX idx_stops_station   ON stops (station_code);
CREATE INDEX idx_stops_sched_arr ON stops (scheduled_arrival);
CREATE INDEX idx_journeys_train  ON journeys (train_number);
CREATE INDEX idx_journeys_date   ON journeys (start_date);

-- One row per eligible arrival (non-origin stop with an arrival time).
-- Punctual = delay <= 15 minutes, early arrivals included.
CREATE VIEW arrivals AS
SELECT j.train_number,
       j.start_date,
       s.journey_id,
       s.seq,
       s.station_code,
       s.scheduled_arrival,
       s.actual_arrival,
       s.arrival_delay_min,
       s.is_final_stop,
       (s.arrival_delay_min <= 15) AS is_punctual
FROM stops s
JOIN journeys j USING (journey_id)
WHERE s.seq > 1
  AND s.scheduled_arrival IS NOT NULL
  AND s.actual_arrival IS NOT NULL
  AND s.arrival_delay_min IS NOT NULL;