-- TowerOps AI - example KPI queries against warehouse/towerops.db
-- Run with:  sqlite3 warehouse/towerops.db < sql/reports.sql
-- (fact_invoice is populated by src/billing.py)

.headers on
.mode column

-- 1. Revenue (invoice total incl. VAT) by tenant per month
SELECT t.tenant_name,
       i.month,
       ROUND(SUM(i.total), 2)      AS revenue_bdt,
       ROUND(SUM(i.sla_credit), 2) AS sla_credits_bdt
FROM fact_invoice i
JOIN dim_tenant t ON t.tenant_id = i.tenant_id
GROUP BY t.tenant_name, i.month
ORDER BY i.month, t.tenant_name;

-- 2. Top 10 worst-uptime sites (average over the year)
SELECT o.site_id,
       s.division,
       s.power_source,
       ROUND(AVG(o.uptime_pct) * 100, 3) AS avg_uptime_pct,
       SUM(o.outage_minutes)             AS total_outage_minutes
FROM fact_outage o
JOIN dim_site s ON s.site_id = o.site_id
GROUP BY o.site_id, s.division, s.power_source
ORDER BY avg_uptime_pct ASC
LIMIT 10;

-- 3. Energy cost by power source
SELECT s.power_source,
       COUNT(DISTINCT s.site_id)                                   AS sites,
       ROUND(SUM(e.energy_cost_bdt), 0)                            AS total_energy_cost_bdt,
       ROUND(SUM(e.energy_cost_bdt) / COUNT(DISTINCT s.site_id), 0) AS cost_per_site_bdt,
       ROUND(SUM(e.diesel_litres), 0)                              AS diesel_litres
FROM fact_energy e
JOIN dim_site s ON s.site_id = e.site_id
GROUP BY s.power_source
ORDER BY cost_per_site_bdt DESC;

-- 4. SLA breach count (site-months below 99.5% uptime) by division
SELECT s.division,
       SUM(CASE WHEN o.uptime_pct < 0.995 THEN 1 ELSE 0 END) AS sla_breach_months,
       COUNT(*)                                              AS site_months,
       ROUND(100.0 * SUM(CASE WHEN o.uptime_pct < 0.995 THEN 1 ELSE 0 END) / COUNT(*), 1) AS breach_rate_pct
FROM fact_outage o
JOIN dim_site s ON s.site_id = o.site_id
GROUP BY s.division
ORDER BY breach_rate_pct DESC;

-- 5. Monthly portfolio summary: billed revenue vs energy cost
SELECT d.month,
       ROUND(inv.revenue, 0)     AS revenue_bdt,
       ROUND(en.energy_cost, 0)  AS energy_cost_bdt,
       ROUND(inv.credits, 0)     AS sla_credits_bdt
FROM dim_date d
JOIN (SELECT month, SUM(total) AS revenue, SUM(sla_credit) AS credits
      FROM fact_invoice GROUP BY month) inv ON inv.month = d.month
JOIN (SELECT month, SUM(energy_cost_bdt) AS energy_cost
      FROM fact_energy GROUP BY month) en ON en.month = d.month
ORDER BY d.month;
