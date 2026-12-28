-- Use half-open minute intervals. A late alert must not shrink the coverage frontier.
WITH clipped AS (
    SELECT site, id, max(0, start_min) AS lo, min(:horizon, end_min) AS hi
    FROM alerts
    WHERE end_min > 0 AND start_min < :horizon AND end_min > start_min
), frontier AS (
    SELECT *,
           max(hi) OVER (
               PARTITION BY site ORDER BY lo, hi DESC, id
               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS prior_end
    FROM clipped
), grouped AS (
    SELECT *,
           sum(CASE WHEN prior_end IS NULL OR lo > prior_end THEN 1 ELSE 0 END)
           OVER (PARTITION BY site ORDER BY lo, hi DESC, id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS episode
    FROM frontier
)
SELECT site, episode, min(lo) AS start_min, max(hi) AS end_min, count(*) AS alerts
FROM grouped
GROUP BY site, episode
ORDER BY site, episode;
