
-- ============================================================
-- RAILPULSE INDIA: DASHBOARD ANALYTICS
-- Uses the existing PostgreSQL schema and arrivals view.
--
-- Punctuality: arrival_delay_min <= 15
-- Monthly comparison: March 2025 - January 2026
--
-- Safe to rerun: only dashboard materialized views are dropped.
-- ============================================================


-- ============================================================
-- 1. TRAIN CATEGORY RELIABILITY
-- Compare punctuality across train categories.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_category_reliability;

CREATE MATERIALIZED VIEW mv_category_reliability AS
SELECT
    t.category,
    COUNT(DISTINCT t.train_number) AS trains,
    COUNT(DISTINCT a.journey_id) AS journeys,
    COUNT(*) AS arrivals,
    ROUND(100.0 * AVG(a.is_punctual::int), 2) AS punctuality_pct,
    ROUND(AVG(a.arrival_delay_min), 2) AS avg_delay_min,
    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY a.arrival_delay_min)::numeric, 2
    ) AS median_delay_min
FROM arrivals a
JOIN trains t USING (train_number)
GROUP BY t.category;


-- ============================================================
-- 2. TIME-OF-DAY RELIABILITY
-- Uses scheduled arrival hour, not actual arrival hour.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_hourly_reliability;

CREATE MATERIALIZED VIEW mv_hourly_reliability AS
SELECT
    EXTRACT(HOUR FROM scheduled_arrival)::int AS scheduled_hour,
    COUNT(*) AS arrivals,
    COUNT(DISTINCT train_number) AS trains,
    ROUND(100.0 * AVG(is_punctual::int), 2) AS punctuality_pct,
    ROUND(AVG(arrival_delay_min), 2) AS avg_delay_min,
    ROUND(
        PERCENTILE_CONT(0.9)
        WITHIN GROUP (ORDER BY arrival_delay_min)::numeric, 2
    ) AS p90_delay_min
FROM arrivals
GROUP BY 1;


-- ============================================================
-- 3. DAY-OF-WEEK RELIABILITY
-- Uses the scheduled arrival date.
-- ISO weekday: Monday = 1, Sunday = 7.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_weekday_reliability;

CREATE MATERIALIZED VIEW mv_weekday_reliability AS
SELECT
    EXTRACT(ISODOW FROM scheduled_arrival)::int AS weekday_number,
    TO_CHAR(scheduled_arrival, 'FMDay') AS weekday_name,
    COUNT(*) AS arrivals,
    COUNT(DISTINCT train_number) AS trains,
    ROUND(100.0 * AVG(is_punctual::int), 2) AS punctuality_pct,
    ROUND(AVG(arrival_delay_min), 2) AS avg_delay_min
FROM arrivals
GROUP BY 1, 2;


-- ============================================================
-- 4. MONTHLY RELIABILITY: ALL TRAINS
-- Complete months: March 2025 - January 2026.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_monthly_reliability;

CREATE MATERIALIZED VIEW mv_monthly_reliability AS
SELECT
    DATE_TRUNC('month', start_date)::date AS month,
    COUNT(DISTINCT journey_id) AS journeys,
    COUNT(*) AS arrivals,
    ROUND(100.0 * AVG(is_punctual::int), 2) AS punctuality_pct,
    ROUND(
        100.0 * AVG(is_punctual::int)
        FILTER (WHERE is_final_stop), 2
    ) AS destination_punctuality_pct,
    ROUND(AVG(arrival_delay_min), 2) AS avg_delay_min
FROM arrivals
WHERE start_date >= DATE '2025-03-01'
  AND start_date < DATE '2026-02-01'
GROUP BY 1;


-- ============================================================
-- 5. MONTHLY RELIABILITY: CONSISTENT TRAIN COHORT
-- Only trains with eligible arrivals in ALL 11 months.
-- This reduces the effect of changing train composition.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_monthly_balanced_reliability;

CREATE MATERIALIZED VIEW mv_monthly_balanced_reliability AS
WITH train_months AS (
    SELECT
        train_number,
        DATE_TRUNC('month', start_date)::date AS month
    FROM arrivals
    WHERE start_date >= DATE '2025-03-01'
      AND start_date < DATE '2026-02-01'
    GROUP BY 1, 2
),
consistent_trains AS (
    SELECT train_number
    FROM train_months
    GROUP BY train_number
    HAVING COUNT(DISTINCT month) = 11
)
SELECT
    DATE_TRUNC('month', a.start_date)::date AS month,
    COUNT(DISTINCT a.journey_id) AS journeys,
    COUNT(DISTINCT a.train_number) AS trains,
    COUNT(*) AS arrivals,
    ROUND(100.0 * AVG(a.is_punctual::int), 2) AS punctuality_pct,
    ROUND(
        100.0 * AVG(a.is_punctual::int)
        FILTER (WHERE a.is_final_stop), 2
    ) AS destination_punctuality_pct,
    ROUND(AVG(a.arrival_delay_min), 2) AS avg_delay_min
FROM arrivals a
JOIN consistent_trains c USING (train_number)
WHERE a.start_date >= DATE '2025-03-01'
  AND a.start_date < DATE '2026-02-01'
GROUP BY 1;


-- ============================================================
-- 6. TRAIN RELIABILITY SUMMARY
-- Reusable for train search and rankings.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_train_reliability;

CREATE MATERIALIZED VIEW mv_train_reliability AS
SELECT
    t.train_number,
    t.train_name,
    t.category,
    COUNT(DISTINCT a.journey_id) AS journeys,
    COUNT(*) AS arrivals,
    ROUND(100.0 * AVG(a.is_punctual::int), 2) AS punctuality_pct,
    ROUND(
        100.0 * AVG(a.is_punctual::int)
        FILTER (WHERE a.is_final_stop), 2
    ) AS destination_punctuality_pct,
    ROUND(AVG(a.arrival_delay_min), 2) AS avg_delay_min,
    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY a.arrival_delay_min)::numeric, 2
    ) AS median_delay_min
FROM arrivals a
JOIN trains t USING (train_number)
GROUP BY t.train_number, t.train_name, t.category;


-- ============================================================
-- 7. STATION RELIABILITY SUMMARY
-- Reusable for station comparisons and delay hotspots.
-- ============================================================

DROP MATERIALIZED VIEW IF EXISTS mv_station_reliability;

CREATE MATERIALIZED VIEW mv_station_reliability AS
SELECT
    station_code,
    COUNT(*) AS arrivals,
    COUNT(DISTINCT train_number) AS trains,
    ROUND(100.0 * AVG(is_punctual::int), 2) AS punctuality_pct,
    ROUND(AVG(arrival_delay_min), 2) AS avg_delay_min,
    ROUND(
        PERCENTILE_CONT(0.5)
        WITHIN GROUP (ORDER BY arrival_delay_min)::numeric, 2
    ) AS median_delay_min,
    ROUND(
        PERCENTILE_CONT(0.9)
        WITHIN GROUP (ORDER BY arrival_delay_min)::numeric, 2
    ) AS p90_delay_min
FROM arrivals
GROUP BY station_code;


-- ============================================================
-- 8. ANALYZE MATERIALIZED VIEWS
-- ============================================================

ANALYZE mv_category_reliability;
ANALYZE mv_hourly_reliability;
ANALYZE mv_weekday_reliability;
ANALYZE mv_monthly_reliability;
ANALYZE mv_monthly_balanced_reliability;
ANALYZE mv_train_reliability;
ANALYZE mv_station_reliability;


-- ============================================================
-- 9. DISPLAY CREATION SUMMARY
-- ============================================================

SELECT 'category' AS summary, COUNT(*) AS rows
FROM mv_category_reliability
UNION ALL
SELECT 'hourly', COUNT(*) FROM mv_hourly_reliability
UNION ALL
SELECT 'weekday', COUNT(*) FROM mv_weekday_reliability
UNION ALL
SELECT 'monthly', COUNT(*) FROM mv_monthly_reliability
UNION ALL
SELECT 'balanced_monthly', COUNT(*) FROM mv_monthly_balanced_reliability
UNION ALL
SELECT 'train', COUNT(*) FROM mv_train_reliability
UNION ALL
SELECT 'station', COUNT(*) FROM mv_station_reliability;
