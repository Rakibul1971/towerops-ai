# TowerOps AI

**End-to-end billing and analytics MVP for a telecom tower company: messy operational data in, SLA-aware invoices, outage-risk predictions and a Power BI dashboard out.**

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-star%20schema-003B57?logo=sqlite&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-dashboard-F2C811?logo=powerbi&logoColor=black)
![Tests](https://img.shields.io/badge/tests-18%20passing-brightgreen)

---

## Business problem

Tower companies own the steel and power systems, and lease space on each tower to several mobile operators, so every site generates one invoice per tenant every month. Contracts promise 99.5% uptime, and each breach turns into a rent credit that comes straight off revenue. Energy, especially diesel for generators at off-grid sites, is the single biggest operating cost, and it is passed through to tenants, so it has to be metered and split correctly. TowerOps AI automates that monthly billing cycle and uses ML to flag the sites most likely to breach SLA next month, so field teams can act before the credit is owed.

## Architecture

```mermaid
flowchart LR
    A[Raw CSV / JSON<br/>sites, tenants, contracts,<br/>energy logs, alarms] --> B[ETL<br/>clean, validate,<br/>data-quality report]
    B --> C[(SQLite star schema<br/>dim_site, dim_tenant, dim_date<br/>fact_contract, fact_energy,<br/>fact_outage, fact_invoice)]
    C --> D[Billing engine<br/>rent + energy pass-through<br/>- SLA credit + VAT]
    C --> E[ML models<br/>regression, classification,<br/>clustering]
    D --> F[CSV exports]
    E --> F
    F --> G[Power BI dashboard]
```

## Features

- **Synthetic data generator** (`src/generate_data.py`): 200 sites across 8 Bangladesh divisions, 3 fictional operators, 12 months of 2025. Behaviour is realistic: DG-only sites burn more diesel and fail more often, rural divisions see more power failures, and summer months use more energy. Messiness is injected on purpose (duplicates, missing values, mixed date formats, inconsistent casing, negative and absurd values).
- **ETL and warehouse** (`src/etl.py`, `sql/schema.sql`): standardises text, parses mixed date formats explicitly, fills or drops missing values by documented rules, rejects invalid alarm durations (< 0 or > 1440 min), aggregates alarms into monthly uptime, and loads a SQLite star schema. Every run writes a data-quality report.
- **Billing engine** (`src/billing.py`): one invoice per tenant × site × month. Energy cost is passed through and split across co-tenants, SLA credits are tiered (0 / 5 / 10 / 20% of rent), and 15% VAT is applied. A reconciliation pass recomputes every total. The maths lives in pure, unit-tested functions.
- **Machine learning** (`src/ml.py`): next-month energy-cost regression, next-month SLA-breach classification (3 models, class-balanced, GridSearchCV-tuned), and K-Means site segmentation with silhouette-based k. The split is time-based (train on Feb–Sep targets, test on Oct–Dec), and model selection uses TimeSeriesSplit CV inside the training window, so the test months stay unseen until the final evaluation.
- **Power BI exports** (`src/exports.py`, `dashboard/README.md`): a tidy `site_kpis.csv` plus invoice-level data, with a step-by-step guide covering the report page, relationships and DAX measures.
- **SQL reports** (`sql/reports.sql`): revenue by tenant and month, worst-uptime sites, energy cost by power source, SLA breaches by division, and a monthly P&L-style summary.

## Results

All numbers below come from `outputs/model_metrics.json` and the warehouse, produced by `python run_all.py` with seed 42. They are identical on every run.

### Billing (2025)

| Metric | Value |
|---|---|
| Invoices generated | 4,680 |
| Invoices with an SLA credit | 1,327 |
| Total billed (incl. VAT) | BDT 477,538,221.04 |
| SLA credits issued | BDT 3,788,422.50 |
| Reconciliation failures | 0 |
| Portfolio average uptime | 99.619% |

### Regression: next month's energy cost per site

Test set: 600 site-months (Oct–Dec 2025 targets). 35 features.

| Model | MAE (BDT) | RMSE (BDT) | R² |
|---|---|---|---|
| **Linear Regression** (baseline) | **15,973** | **26,338** | **0.844** |
| Random Forest Regressor | 17,125 | 28,929 | 0.812 |

The linear baseline wins. Next month's cost is dominated by this month's cost and a seasonal shift, which a linear model captures well, and the forest gains nothing on 1,400 training rows. Ensembles are not automatically better, and the evaluation shows it.

### Classification: will the site breach its 99.5% SLA next month?

Test positive rate: 24.8%. Threshold 0.5.

| Model | CV ROC-AUC (train) | Precision | Recall | F1 | ROC-AUC (test) |
|---|---|---|---|---|---|
| Logistic Regression | 0.790 | 0.411 | 0.839 | 0.552 | 0.834 |
| Random Forest | **0.801** | 0.507 | 0.745 | 0.603 | 0.829 |
| Gradient Boosting | 0.777 | 0.456 | 0.792 | 0.578 | 0.826 |
| **Random Forest, tuned** (selected) | — | 0.481 | 0.758 | 0.589 | 0.830 |

Random Forest was selected on training-window CV, then tuned with GridSearchCV (`n_estimators=400`, `max_depth=None`, `min_samples_leaf=10`). On the test months it catches about 76% of upcoming breaches. Here recall matters more than precision: a wasted site visit is cheaper than a 5–20% rent credit.

**Forecast for Jan 2026** (`outputs/outage_risk.csv`): 34 High, 54 Medium and 112 Low risk sites.

<p>
  <img src="outputs/figures/feature_importance.png" width="49%" alt="Feature importance">
  <img src="outputs/figures/confusion_matrix.png" width="40%" alt="Confusion matrix">
</p>

The top drivers are recent outage history (3-month rolling outage minutes, breaches to date, last month's alarm count). Chronically unhealthy sites stay unhealthy.

### Clustering: site segments

K-Means on scaled site profiles. Silhouette scores for k = 2–6 were 0.615, 0.465, 0.458, 0.487 and 0.510, so **k = 2** was chosen.

| Segment | Sites | Avg energy cost / month (BDT) | Avg diesel (L/month) | Avg outage (min/month) | Avg tenants |
|---|---|---|---|---|---|
| High-cost, outage-prone DG sites | 41 | 225,097 | 2,045 | 324 | 2.1 |
| Stable average sites | 159 | 47,543 | 209 | 126 | 1.9 |

<img src="outputs/figures/site_clusters.png" width="60%" alt="Site clusters">

The 41 diesel-dependent sites cost about 4.7× more to power and have about 2.6× the outage minutes. They are the obvious first candidates for grid connection or solar-hybrid upgrades.

## Data-quality summary

From `outputs/data_quality_report.json`:

| Table | Rows in | Duplicates dropped | Fixed / filled | Rejected | Rows loaded |
|---|---|---|---|---|---|
| sites | 204 | 4 | 9 lat/lon filled (division median), 7 tower types → "Unknown" | 0 | 200 |
| contracts | 398 | 8 | 9 missing rents filled (tower-type median) | 0 | 390 |
| energy_logs | 2,448 | 48 | 69 kWh + 59 diesel filled (site median), 84 missing + 11 negative costs recomputed from tariff | 0 | 2,400 |
| alarms | 10,992 | 216 | text casing/whitespace normalised | 326 missing duration, 129 invalid duration (< 0 or > 1440 min) | 10,321 |

Mixed date formats (`2025-03-01` and `01/03/2025`) are parsed with explicit formats, so `01/03/2025` is always 1 March and never 3 January.

## How to run

```bash
python -m venv venv
venv\Scripts\activate        # Windows  (source venv/bin/activate on Mac/Linux)
pip install -r requirements.txt
python run_all.py
pytest -v
```

`run_all.py` takes about 10 seconds and runs generate → ETL → billing → ML → exports, printing a status line for each step. Query the warehouse with:

```bash
sqlite3 warehouse/towerops.db < sql/reports.sql
```

To build the dashboard, see [`dashboard/README.md`](dashboard/README.md).

## Project structure

```
towerops-ai/
├── README.md
├── requirements.txt
├── run_all.py                 # runs the full pipeline in order
├── config.py                  # paths, seed, billing constants
├── src/
│   ├── generate_data.py       # synthetic messy data
│   ├── etl.py                 # clean, validate, load star schema
│   ├── billing.py             # invoices, SLA credits, reconciliation
│   ├── ml.py                  # regression, classification, clustering
│   └── exports.py             # Power BI site_kpis.csv
├── sql/
│   ├── schema.sql             # star schema DDL
│   └── reports.sql            # example KPI queries
├── tests/
│   ├── test_billing.py
│   └── test_etl.py
├── data/raw/                  # generated (git-ignored)
├── warehouse/                 # towerops.db (git-ignored)
├── outputs/                   # invoices, KPIs, predictions, metrics, figures
└── dashboard/
    └── README.md              # Power BI build guide
```

## Roadmap

- PostgreSQL warehouse instead of SQLite
- FastAPI endpoint serving outage-risk predictions
- Docker image for one-command runs
- Scheduled monthly runs with Prefect or Airflow
- PDF invoice generation per tenant
- XGBoost with SHAP explanations for per-site risk drivers

---

> **Note:** All data is synthetic. Tenant names are fictional.
