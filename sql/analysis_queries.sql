-- RailPulse analysis queries (PostgreSQL)
-- Punctual = arrival delay <= 15 min, early arrivals included.
-- Run each query separately.

-- =====================================================================
-- Q1. TRAIN RELIABILITY (only trains with at least 100 journeys)
-- Worst 20 trains by punctuality across all stops.
-- =====================================================================
SELECT t.train_number,
       t.train_name,
       t.category,
       count(DISTINCT a.journey_id)                                   AS journeys,
       count(*)                                                       AS arrivals,
       round(100.0 * avg(a.is_punctual::int), 1)                      AS punctuality_pct,
       round(100.0 * avg(a.is_punctual::int)
             FILTER (WHERE a.is_final_stop), 1)                       AS destination_punctuality_pct,
       round(avg(a.arrival_delay_min), 1)                             AS avg_delay_min,
       round((percentile_cont(0.5) WITHIN GROUP
             (ORDER BY a.arrival_delay_min))::numeric, 1)             AS median_delay_min
FROM arrivals a
JOIN trains t USING (train_number)
GROUP BY t.train_number, t.train_name, t.category
HAVING count(DISTINCT a.journey_id) >= 100
ORDER BY punctuality_pct ASC
LIMIT 20;


-- =====================================================================
-- Q2. MONTHLY RELIABILITY
-- Complete months only (Mar 2025 - Jan 2026); the data starts on
-- 8 Feb 2025 and ends on 7 Feb 2026, so both February months are partial.
-- =====================================================================
SELECT date_trunc('month', start_date)::date                          AS month,
       count(DISTINCT journey_id)                                     AS journeys,
       round(100.0 * avg(is_punctual::int), 1)                        AS punctuality_pct,
       round(100.0 * avg(is_punctual::int)
             FILTER (WHERE is_final_stop), 1)                         AS destination_punctuality_pct,
       round(avg(arrival_delay_min), 1)                               AS avg_delay_min
FROM arrivals
WHERE start_date >= DATE '2025-03-01'
  AND start_date <  DATE '2026-02-01'
GROUP BY 1
ORDER BY 1;


-- =====================================================================
-- Q3. STATION RELIABILITY (only stations with at least 500 arrivals)
-- Worst 20 stations by 90th-percentile delay.
-- =====================================================================
SELECT station_code,
       count(*)                                                       AS arrivals,
       count(DISTINCT train_number)                                   AS trains,
       round(100.0 * avg(is_punctual::int), 1)                        AS punctuality_pct,
       round(avg(arrival_delay_min), 1)                               AS avg_delay_min,
       round((percentile_cont(0.5) WITHIN GROUP
             (ORDER BY arrival_delay_min))::numeric, 1)               AS median_delay_min,
       round((percentile_cont(0.9) WITHIN GROUP
             (ORDER BY arrival_delay_min))::numeric, 1)               AS p90_delay_min
FROM arrivals
GROUP BY station_code
HAVING count(*) >= 500
ORDER BY p90_delay_min DESC
LIMIT 20;


-- =====================================================================
-- Q4. DELAY RECOVERY BETWEEN CONSECUTIVE STOPS (route bottlenecks)
-- recovery = previous-stop delay - current-stop delay
--   positive -> the train made up time on this section
--   negative -> the train lost time on this section
-- The delay at the origin is its departure delay; elsewhere it is the
-- arrival delay (this source has no departure times at intermediate stops).
-- Sections with at least 200 observations, worst 20 first.
-- =====================================================================
WITH delay_at_stop AS (
    SELECT journey_id, seq, station_code,
           COALESCE(arrival_delay_min, departure_delay_min) AS delay_min
    FROM stops
),
segments AS (
    SELECT journey_id,
           LAG(station_code) OVER w AS from_station,
           station_code             AS to_station,
           LAG(delay_min)    OVER w AS prev_delay,
           delay_min                AS curr_delay
    FROM delay_at_stop
    WINDOW w AS (PARTITION BY journey_id ORDER BY seq)
)
SELECT from_station,
       to_station,
       count(*)                                                       AS observations,
       round(avg(prev_delay - curr_delay), 2)                         AS avg_recovery_min,
       round(100.0 * avg((prev_delay - curr_delay > 0)::int), 1)      AS pct_recovered,
       round(100.0 * avg((prev_delay - curr_delay < 0)::int), 1)      AS pct_lost_time
FROM segments
WHERE prev_delay IS NOT NULL
  AND curr_delay IS NOT NULL
GROUP BY from_station, to_station
HAVING count(*) >= 200
ORDER BY avg_recovery_min ASC          -- most negative = biggest bottleneck
LIMIT 20;


-- =====================================================================
-- Q5. DO LATE STARTS STAY LATE?
-- Origin departure delay vs destination arrival delay, per journey.
-- =====================================================================
WITH j AS (
    SELECT journey_id,
           max(departure_delay_min) FILTER (WHERE seq = 1)            AS origin_delay,
           max(arrival_delay_min)   FILTER (WHERE is_final_stop)      AS destination_delay
    FROM stops
    GROUP BY journey_id
)
SELECT CASE WHEN origin_delay <= 0   THEN '1. on time or early'
            WHEN origin_delay <= 15  THEN '2. 1-15 min late'
            WHEN origin_delay <= 60  THEN '3. 16-60 min late'
            ELSE                          '4. over 60 min late' END   AS origin_delay_band,
       count(*)                                                       AS journeys,
       round(avg(origin_delay), 1)                                    AS avg_origin_delay,
       round(avg(destination_delay), 1)                               AS avg_destination_delay,
       round(100.0 * avg((destination_delay < origin_delay)::int), 1) AS pct_arrived_less_late,
       round(100.0 * avg((destination_delay <= 15)::int), 1)          AS pct_destination_punctual
FROM j
WHERE origin_delay IS NOT NULL
  AND destination_delay IS NOT NULL
GROUP BY 1
ORDER BY 1;