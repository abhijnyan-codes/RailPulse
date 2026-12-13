-- RailPulse: checks on the delay-recovery results (Q4). Run each query separately.

-- =====================================================================
-- D1. Who drives each section?
-- For the worst sections: how many DIFFERENT trains, the median (not just
-- the mean), the scheduled running time, and the date range observed.
--   * trains = 1 or 2          -> a train effect, not a route effect
--   * avg_sched_run_min tiny   -> possible timetable/data artefact
--   * median far from the mean -> a few extreme journeys drive the average
-- =====================================================================
WITH base AS (
    SELECT s.journey_id, j.train_number, j.start_date, s.seq, s.station_code,
           COALESCE(s.arrival_delay_min, s.departure_delay_min) AS delay_min,
           s.scheduled_arrival,
           COALESCE(s.scheduled_departure, s.scheduled_arrival) AS sched_leave
    FROM stops s
    JOIN journeys j USING (journey_id)
),
seg AS (
    SELECT train_number, start_date,
           LAG(station_code) OVER w AS from_station,
           station_code             AS to_station,
           LAG(delay_min) OVER w - delay_min AS recovery,
           EXTRACT(EPOCH FROM (scheduled_arrival - LAG(sched_leave) OVER w)) / 60
                                    AS sched_run_min
    FROM base
    WINDOW w AS (PARTITION BY journey_id ORDER BY seq)
)
SELECT from_station,
       to_station,
       count(*)                                                        AS observations,
       count(DISTINCT train_number)                                    AS trains,
       round(avg(recovery), 1)                                         AS avg_recovery_min,
       round((percentile_cont(0.5) WITHIN GROUP (ORDER BY recovery))::numeric, 1)
                                                                       AS median_recovery_min,
       round(avg(sched_run_min)::numeric, 1)                           AS avg_sched_run_min,
       min(start_date)                                                 AS first_date,
       max(start_date)                                                 AS last_date
FROM seg
WHERE recovery IS NOT NULL
GROUP BY from_station, to_station
HAVING count(*) >= 200
ORDER BY avg_recovery_min ASC
LIMIT 20;


-- =====================================================================
-- D2. Month-by-month recovery for ONE section (edit the two station codes).
-- A sudden jump from one month to the next suggests a timetable change
-- in the source, not a real operational pattern.
-- =====================================================================
WITH base AS (
    SELECT s.journey_id, j.start_date, s.seq, s.station_code,
           COALESCE(s.arrival_delay_min, s.departure_delay_min) AS delay_min
    FROM stops s
    JOIN journeys j USING (journey_id)
),
seg AS (
    SELECT start_date,
           LAG(station_code) OVER w AS from_station,
           station_code             AS to_station,
           LAG(delay_min) OVER w - delay_min AS recovery
    FROM base
    WINDOW w AS (PARTITION BY journey_id ORDER BY seq)
)
SELECT date_trunc('month', start_date)::date AS month,
       count(*)                              AS observations,
       round(avg(recovery), 1)               AS avg_recovery_min
FROM seg
WHERE from_station = 'LTK'          -- <-- change
  AND to_station   = 'DMF'          -- <-- change
  AND recovery IS NOT NULL
GROUP BY 1
ORDER BY 1;


-- =====================================================================
-- D3. Are origin departure delays clipped at zero?
-- In your Q5 output the "on time or early" band averaged exactly 0.0 min.
-- If min_delay is 0, early departures are not recorded in the source.
-- =====================================================================
SELECT min(departure_delay_min)                                  AS min_origin_delay,
       count(*) FILTER (WHERE departure_delay_min < 0)           AS early_departures,
       count(*) FILTER (WHERE departure_delay_min = 0)           AS exactly_on_time,
       count(*)                                                  AS origins
FROM stops
WHERE seq = 1;