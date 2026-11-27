"""Module 2 - ETL: raw CSV/JSON -> cleaned -> SQLite star schema.

Cleaning rules (each one is counted in the data-quality report):

* Text: strip whitespace; ``division`` -> Title Case; ``alarm_type`` -> UPPER.
* Dates: accept ISO ``YYYY-MM-DD`` and ``DD/MM/YYYY``; store ISO.
* Duplicates: exact duplicates dropped, then one row kept per business key
  (site_id / contract_id / site_id+month).
* Missing values:
    - site latitude/longitude -> median of the site's division
    - site tower_type -> "Unknown"
    - contract monthly_rent_bdt -> median rent of the same tower_type
    - energy grid_kwh / diesel_litres -> that site's median for the year
    - energy_cost_bdt missing or negative -> recomputed from kWh and diesel
      using the tariff constants (grid 9.5 BDT/kWh, diesel 110 BDT/L)
    - alarm duration_minutes missing -> row dropped (cannot be inferred)
* Invalid values: alarm duration < 0 or > 1440 minutes -> row dropped;
  unknown alarm types or unknown site ids -> row dropped.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from src.generate_data import ALARM_TYPES, DIESEL_PRICE_BDT, GRID_TARIFF_BDT  # noqa: E402

DATE_FORMATS: tuple = ("%Y-%m-%d", "%d/%m/%Y")


# --------------------------------------------------------------------------
# Small, testable cleaning helpers
# --------------------------------------------------------------------------
def drop_duplicates(df: pd.DataFrame, key: list | None = None) -> pd.DataFrame:
    """Drop exact duplicate rows, then (optionally) keep one row per business key."""
    out = df.drop_duplicates()
    if key:
        out = out.drop_duplicates(subset=key, keep="first")
    return out.reset_index(drop=True)


def parse_mixed_dates(s: pd.Series) -> pd.Series:
    """Parse a series containing ISO and DD/MM/YYYY dates into Timestamps.

    Each format is tried explicitly (no guessing), so '01/03/2025' is always
    1 March 2025 rather than 3 January.
    """
    s = s.astype("string").str.strip()
    result = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    for fmt in DATE_FORMATS:
        parsed = pd.to_datetime(s, format=fmt, errors="coerce")
        result = result.fillna(parsed)
    return result


def clean_text(s: pd.Series, case: str = "title") -> pd.Series:
    """Strip whitespace and normalise case ('title' or 'upper')."""
    s = s.astype("string").str.strip()
    return s.str.title() if case == "title" else s.str.upper()


def valid_duration_mask(durations: pd.Series, max_minutes: int = config.MAX_ALARM_MINUTES) -> pd.Series:
    """True where an alarm duration is present and within [0, max_minutes]."""
    d = pd.to_numeric(durations, errors="coerce")
    return d.notna() & (d >= 0) & (d <= max_minutes)


def minutes_in_month(month: str) -> int:
    """Number of minutes in a YYYY-MM month."""
    return int(pd.Period(month, freq="M").days_in_month * 24 * 60)


# --------------------------------------------------------------------------
# Extract
# --------------------------------------------------------------------------
def extract(raw_dir: Path = config.RAW_DIR) -> dict:
    """Read every raw file into a DataFrame."""
    return {
        "sites": pd.read_csv(raw_dir / "sites.csv"),
        "tenants": pd.read_csv(raw_dir / "tenants.csv"),
        "contracts": pd.read_csv(raw_dir / "contracts.csv"),
        "energy": pd.read_csv(raw_dir / "energy_logs.csv"),
        "alarms": pd.read_json(raw_dir / "alarms.json", lines=True),
    }


# --------------------------------------------------------------------------
# Transform
# --------------------------------------------------------------------------
def transform_sites(df: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """Clean the site master table."""
    r = {"rows_in": len(df)}
    df = df.copy()
    df["division"] = clean_text(df["division"], "title")
    df["tower_type"] = clean_text(df["tower_type"], "title")
    before = len(df)
    df = drop_duplicates(df, key=["site_id"])
    r["duplicates_dropped"] = before - len(df)

    df["commissioned_date"] = parse_mixed_dates(df["commissioned_date"]).dt.strftime("%Y-%m-%d")
    r["missing_lat_lon_filled"] = int(df[["latitude", "longitude"]].isna().any(axis=1).sum())
    for c in ("latitude", "longitude"):
        df[c] = df[c].fillna(df.groupby("division")[c].transform("median")).round(5)
    r["missing_tower_type_filled"] = int(df["tower_type"].isna().sum())
    df["tower_type"] = df["tower_type"].fillna("Unknown")

    r["rows_loaded"] = len(df)
    rep["sites"] = r
    return df


def transform_contracts(df: pd.DataFrame, sites: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """Clean contracts and fill missing rent with the tower-type median."""
    r = {"rows_in": len(df)}
    before = len(df)
    df = drop_duplicates(df, key=["contract_id"])
    r["duplicates_dropped"] = before - len(df)
    df["start_date"] = parse_mixed_dates(df["start_date"]).dt.strftime("%Y-%m-%d")

    r["missing_rent_filled"] = int(df["monthly_rent_bdt"].isna().sum())
    tt = df["site_id"].map(sites.set_index("site_id")["tower_type"])
    df["monthly_rent_bdt"] = df["monthly_rent_bdt"].fillna(
        df.groupby(tt)["monthly_rent_bdt"].transform("median"))
    df["monthly_rent_bdt"] = df["monthly_rent_bdt"].fillna(df["monthly_rent_bdt"].median()).round(2)

    before = len(df)
    df = df[df["site_id"].isin(sites["site_id"])]
    r["unknown_site_dropped"] = before - len(df)
    r["rows_loaded"] = len(df)
    rep["contracts"] = r
    return df.reset_index(drop=True)


def transform_energy(df: pd.DataFrame, sites: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """Clean energy logs: fill gaps with site medians, fix bad cost values."""
    r = {"rows_in": len(df)}
    df = df.copy()
    df["month"] = df["month"].astype(str).str.strip()
    before = len(df)
    df = drop_duplicates(df, key=["site_id", "month"])
    r["duplicates_dropped"] = before - len(df)

    for c in ("grid_kwh", "diesel_litres", "dg_run_hours"):
        r[f"missing_{c}_filled"] = int(df[c].isna().sum())
        df[c] = df[c].fillna(df.groupby("site_id")[c].transform("median")).fillna(0.0)

    bad_cost = df["energy_cost_bdt"].isna() | (df["energy_cost_bdt"] < 0)
    r["missing_cost_recomputed"] = int(df["energy_cost_bdt"].isna().sum())
    r["negative_cost_recomputed"] = int((df["energy_cost_bdt"] < 0).sum())
    df.loc[bad_cost, "energy_cost_bdt"] = (
        df.loc[bad_cost, "grid_kwh"] * GRID_TARIFF_BDT
        + df.loc[bad_cost, "diesel_litres"] * DIESEL_PRICE_BDT).round(2)

    before = len(df)
    df = df[df["site_id"].isin(sites["site_id"]) & df["month"].isin(config.MONTHS)]
    r["unknown_site_or_month_dropped"] = before - len(df)
    r["rows_loaded"] = len(df)
    rep["energy"] = r
    return df.reset_index(drop=True)


def transform_alarms(df: pd.DataFrame, sites: pd.DataFrame, rep: dict) -> pd.DataFrame:
    """Clean alarm events and drop invalid durations / types."""
    r = {"rows_in": len(df)}
    df = df.copy()
    df["alarm_type"] = clean_text(df["alarm_type"], "upper")
    df["site_id"] = df["site_id"].astype(str).str.strip()
    before = len(df)
    df = drop_duplicates(df)
    r["duplicates_dropped"] = before - len(df)

    missing = df["duration_minutes"].isna()
    r["missing_duration_dropped"] = int(missing.sum())
    valid = valid_duration_mask(df["duration_minutes"])
    r["invalid_duration_dropped"] = int((~valid & ~missing).sum())
    df = df[valid]

    before = len(df)
    df = df[df["alarm_type"].isin(ALARM_TYPES) & df["site_id"].isin(sites["site_id"])]
    r["unknown_type_or_site_dropped"] = before - len(df)

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["month"] = df["timestamp"].dt.strftime("%Y-%m")
    r["rows_loaded"] = len(df)
    rep["alarms"] = r
    return df.reset_index(drop=True)


def build_outage(alarms: pd.DataFrame, sites: pd.DataFrame) -> pd.DataFrame:
    """Aggregate alarms into monthly outage minutes per site.

    Every site-month appears, so a month with no alarms gets 0 minutes and
    100% uptime. Outage minutes are capped at the month length.
    """
    grid = pd.MultiIndex.from_product([sites["site_id"], config.MONTHS],
                                      names=["site_id", "month"]).to_frame(index=False)
    agg = (alarms.groupby(["site_id", "month"])
           .agg(outage_minutes=("duration_minutes", "sum"), alarm_count=("alarm_type", "size"))
           .reset_index())
    out = grid.merge(agg, on=["site_id", "month"], how="left")
    out["outage_minutes"] = out["outage_minutes"].fillna(0.0)
    out["alarm_count"] = out["alarm_count"].fillna(0).astype(int)
    mins = out["month"].map(minutes_in_month)
    out["outage_minutes"] = out[["outage_minutes"]].join(mins.rename("m")).min(axis=1).round(1)
    out["uptime_pct"] = (1 - out["outage_minutes"] / mins).round(6)
    return out


def build_dim_date() -> pd.DataFrame:
    """Month-grain date dimension."""
    rows = []
    for m in config.MONTHS:
        p = pd.Period(m, freq="M")
        rows.append({"month": m, "year": p.year, "month_num": p.month,
                     "quarter": p.quarter, "minutes_in_month": minutes_in_month(m)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Load
# --------------------------------------------------------------------------
def load(tables: dict, db_path: Path = config.DB_PATH) -> None:
    """Recreate the schema and insert every table."""
    with sqlite3.connect(db_path) as conn:
        conn.executescript(config.SCHEMA_PATH.read_text(encoding="utf-8"))
        for name, df in tables.items():
            df.to_sql(name, conn, if_exists="append", index=False)


def main() -> dict:
    """Run extract -> transform -> load and write the data-quality report."""
    config.ensure_dirs()
    raw = extract()
    rep: dict = {}
    sites = transform_sites(raw["sites"], rep)
    tenants = drop_duplicates(raw["tenants"], key=["tenant_id"])
    contracts = transform_contracts(raw["contracts"], sites, rep)
    energy = transform_energy(raw["energy"], sites, rep)
    alarms = transform_alarms(raw["alarms"], sites, rep)
    outage = build_outage(alarms, sites)

    cols_site = ["site_id", "division", "latitude", "longitude", "tower_type",
                 "power_source", "commissioned_date"]
    cols_energy = ["site_id", "month", "grid_kwh", "dg_run_hours", "diesel_litres", "energy_cost_bdt"]
    load({
        "dim_site": sites[cols_site],
        "dim_tenant": tenants,
        "dim_date": build_dim_date(),
        "fact_contract": contracts,
        "fact_energy": energy[cols_energy],
        "fact_outage": outage,
    })

    rep["fact_outage"] = {"rows_loaded": len(outage),
                          "site_months_below_sla": int((outage["uptime_pct"] < config.SLA_UPTIME_TARGET).sum())}
    with open(config.OUTPUT_DIR / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2)

    print("[etl] data-quality report")
    for table, r in rep.items():
        print(f"  {table:<12} " + ", ".join(f"{k}={v}" for k, v in r.items()))
    return rep


if __name__ == "__main__":
    main()
