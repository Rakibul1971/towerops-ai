# TowerOps AI — Power BI dashboard guide

A one-page report built entirely from the CSVs in `outputs/` (run `python run_all.py` first).

![Dashboard screenshot](screenshot.png)
> _Placeholder: export the finished page (File → Export → PDF/PNG or a screenshot) and save it as `dashboard/screenshot.png`._

## 1. Load the data

**Home → Get data → Text/CSV**, and load these files from `outputs/`:

| Table | File | Grain |
|---|---|---|
| `site_kpis` | `site_kpis.csv` | one row per site |
| `invoices` | `invoices.csv` | one row per tenant × site × month |
| `outage_risk` | `outage_risk.csv` | one row per site (Jan-2026 forecast) |

In Power Query, make sure `month` in `invoices` is **Text** (or convert with `Date.FromText([month] & "-01")` into a new `month_date` column), `avg_uptime` and `risk_probability` are **Decimal Number**.

Add a small tenant lookup with **Enter data**: `tenant_id` = T1/T2/T3, `tenant_name` = Operator A/B/C.

## 2. Model relationships (Model view)

- `site_kpis[site_id]` 1 → * `invoices[site_id]`
- `tenants[tenant_id]` 1 → * `invoices[tenant_id]`
- `site_kpis[site_id]` 1 → 1 `outage_risk[site_id]` (optional; `risk_band` is already on `site_kpis`)

Single-direction filtering from `site_kpis` to `invoices` lets the division / power-source / cluster slicers filter every visual.

## 3. DAX measures

```DAX
Total Revenue = SUM ( invoices[total] )

SLA Credits Paid = SUM ( invoices[sla_credit] )

Avg Uptime % = AVERAGE ( site_kpis[avg_uptime] )          -- format as Percentage, 3 decimals

SLA Compliance % =
DIVIDE (
    COUNTROWS ( FILTER ( invoices, invoices[uptime_pct] >= 0.995 ) ),
    COUNTROWS ( invoices )
)

# High-Risk Sites =
CALCULATE ( COUNTROWS ( site_kpis ), site_kpis[risk_band] = "High" )

SLA Breach Months = SUM ( site_kpis[sla_breach_months] )
```

## 4. Page layout

| Area | Visual | Fields |
|---|---|---|
| Top row | 4 × **Card** | `Total Revenue`, `Avg Uptime %`, `SLA Credits Paid`, `# High-Risk Sites` |
| Middle left | **Line chart** — revenue by month by tenant | X: `invoices[month]`, Y: `Total Revenue`, Legend: `tenants[tenant_name]` |
| Middle right | **Clustered bar chart** — SLA breaches by division | Y: `site_kpis[division]`, X: `SLA Breach Months` (sort descending) |
| Bottom | **Table** — top 10 high-risk sites | `site_id`, `division`, `power_source`, `cluster_label`, `risk_probability`, `avg_uptime`; Filter pane → `site_id` → **Top N = 10 by** `risk_probability` |
| Left rail | 3 × **Slicer** | `site_kpis[division]`, `site_kpis[power_source]`, `site_kpis[cluster_label]` |

Formatting tips:
- Conditional formatting on `risk_probability` (background colour scale, white → red).
- Set the theme colours so High / Med / Low risk bands read red / amber / green.
- Title the page _"TowerOps AI — Billing, SLA & Outage Risk (2025)"_ and add a text box: _"All data is synthetic. Tenant names are fictional."_

## 5. Refreshing

Re-run `python run_all.py`, then **Home → Refresh** in Power BI Desktop. Because the pipeline uses a fixed seed (42), the numbers are identical on every run.
