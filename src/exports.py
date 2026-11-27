"""Power BI exports: one tidy row per site combining billing, uptime and ML output.

Writes outputs/site_kpis.csv (plus the monthly tenant revenue file the
dashboard line chart uses).
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SITE_KPI_SQL = """
    SELECT s.site_id, s.division, s.power_source, s.tower_type,
           s.latitude, s.longitude,
           t.tenant_count,
           inv.total_revenue, inv.sla_credits,
           o.avg_uptime, o.sla_breach_months, o.total_outage_minutes,
           e.total_energy_cost, e.total_diesel_litres
    FROM dim_site s
    JOIN (SELECT site_id, COUNT(*) AS tenant_count FROM fact_contract GROUP BY site_id) t
         ON t.site_id = s.site_id
    JOIN (SELECT site_id, ROUND(SUM(total), 2) AS total_revenue,
                 ROUND(SUM(sla_credit), 2) AS sla_credits
          FROM fact_invoice GROUP BY site_id) inv ON inv.site_id = s.site_id
    JOIN (SELECT site_id, ROUND(AVG(uptime_pct), 6) AS avg_uptime,
                 SUM(CASE WHEN uptime_pct < :target THEN 1 ELSE 0 END) AS sla_breach_months,
                 ROUND(SUM(outage_minutes), 1) AS total_outage_minutes
          FROM fact_outage GROUP BY site_id) o ON o.site_id = s.site_id
    JOIN (SELECT site_id, ROUND(SUM(energy_cost_bdt), 2) AS total_energy_cost,
                 ROUND(SUM(diesel_litres), 1) AS total_diesel_litres
          FROM fact_energy GROUP BY site_id) e ON e.site_id = s.site_id
    ORDER BY s.site_id
"""


def build_site_kpis(conn: sqlite3.Connection) -> pd.DataFrame:
    """Join warehouse aggregates with cluster labels and risk bands."""
    kpis = pd.read_sql_query(SITE_KPI_SQL, conn, params={"target": config.SLA_UPTIME_TARGET})
    clusters = pd.read_csv(config.OUTPUT_DIR / "site_clusters.csv")[["site_id", "cluster_label"]]
    risk = pd.read_csv(config.OUTPUT_DIR / "outage_risk.csv")
    return kpis.merge(clusters, on="site_id", how="left").merge(risk, on="site_id", how="left")


def main() -> int:
    """Write site_kpis.csv and return its row count."""
    with sqlite3.connect(config.DB_PATH) as conn:
        kpis = build_site_kpis(conn)
    kpis.to_csv(config.OUTPUT_DIR / "site_kpis.csv", index=False)
    print(f"[exports] site_kpis.csv rows={len(kpis)}, high-risk sites={int((kpis['risk_band'] == 'High').sum())}")
    return len(kpis)


if __name__ == "__main__":
    main()
