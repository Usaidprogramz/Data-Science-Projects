-- Inputs are disjoint per site after merge.sql. Count each window once,
-- even when it intersects several distinct outages.
WITH observed AS (
    SELECT site, sum(hi - lo) AS minutes FROM windows GROUP BY site
), downtime AS (
    SELECT w.site, sum(min(w.hi, d.hi) - max(w.lo, d.lo)) AS minutes
    FROM windows w JOIN outages d
      ON w.site = d.site AND w.lo < d.hi AND d.lo < w.hi
    GROUP BY w.site
), totals AS (
    SELECT site, coalesce(o.minutes, 0) AS observed_minutes,
           coalesce(d.minutes, 0) AS down_minutes
    FROM sites LEFT JOIN observed o USING (site) LEFT JOIN downtime d USING (site)
)
SELECT site, observed_minutes, observed_minutes - down_minutes AS up_minutes,
       down_minutes, :horizon - observed_minutes AS unknown_minutes,
       round(100.0 * observed_minutes / :horizon, 6) AS monitoring_coverage_pct,
       round(100.0 * (observed_minutes - down_minutes) /
             nullif(observed_minutes, 0), 6) AS observed_availability_pct
FROM totals ORDER BY site;
