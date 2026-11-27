-- TowerOps AI star-schema warehouse (SQLite)
-- Dimensions: dim_site, dim_tenant, dim_date (month grain)
-- Facts:      fact_contract, fact_energy, fact_outage, fact_invoice

DROP TABLE IF EXISTS fact_invoice;
DROP TABLE IF EXISTS fact_outage;
DROP TABLE IF EXISTS fact_energy;
DROP TABLE IF EXISTS fact_contract;
DROP TABLE IF EXISTS dim_date;
DROP TABLE IF EXISTS dim_tenant;
DROP TABLE IF EXISTS dim_site;

CREATE TABLE dim_site (
    site_id            TEXT PRIMARY KEY,
    division           TEXT NOT NULL,
    latitude           REAL,
    longitude          REAL,
    tower_type         TEXT NOT NULL,
    power_source       TEXT NOT NULL,
    commissioned_date  TEXT NOT NULL        -- ISO YYYY-MM-DD
);

CREATE TABLE dim_tenant (
    tenant_id    TEXT PRIMARY KEY,
    tenant_name  TEXT NOT NULL
);

CREATE TABLE dim_date (
    month             TEXT PRIMARY KEY,     -- YYYY-MM
    year              INTEGER NOT NULL,
    month_num         INTEGER NOT NULL,
    quarter           INTEGER NOT NULL,
    minutes_in_month  INTEGER NOT NULL
);

CREATE TABLE fact_contract (
    contract_id        TEXT PRIMARY KEY,
    site_id            TEXT NOT NULL REFERENCES dim_site(site_id),
    tenant_id          TEXT NOT NULL REFERENCES dim_tenant(tenant_id),
    monthly_rent_bdt   REAL NOT NULL,
    start_date         TEXT NOT NULL,
    sla_uptime_target  REAL NOT NULL
);

CREATE TABLE fact_energy (
    site_id          TEXT NOT NULL REFERENCES dim_site(site_id),
    month            TEXT NOT NULL REFERENCES dim_date(month),
    grid_kwh         REAL NOT NULL,
    dg_run_hours     REAL NOT NULL,
    diesel_litres    REAL NOT NULL,
    energy_cost_bdt  REAL NOT NULL,
    PRIMARY KEY (site_id, month)
);

CREATE TABLE fact_outage (
    site_id         TEXT NOT NULL REFERENCES dim_site(site_id),
    month           TEXT NOT NULL REFERENCES dim_date(month),
    outage_minutes  REAL NOT NULL,
    alarm_count     INTEGER NOT NULL,
    uptime_pct      REAL NOT NULL,          -- fraction, e.g. 0.9962
    PRIMARY KEY (site_id, month)
);

CREATE TABLE fact_invoice (
    invoice_id     TEXT PRIMARY KEY,
    contract_id    TEXT NOT NULL REFERENCES fact_contract(contract_id),
    site_id        TEXT NOT NULL REFERENCES dim_site(site_id),
    tenant_id      TEXT NOT NULL REFERENCES dim_tenant(tenant_id),
    month          TEXT NOT NULL REFERENCES dim_date(month),
    uptime_pct     REAL NOT NULL,
    base_rent      REAL NOT NULL,
    energy_charge  REAL NOT NULL,
    sla_credit     REAL NOT NULL,
    vat            REAL NOT NULL,
    total          REAL NOT NULL,
    recon_ok       INTEGER NOT NULL         -- 1 = passed reconciliation
);

CREATE INDEX idx_energy_month  ON fact_energy(month);
CREATE INDEX idx_outage_month  ON fact_outage(month);
CREATE INDEX idx_invoice_month ON fact_invoice(month);
CREATE INDEX idx_contract_site ON fact_contract(site_id);
