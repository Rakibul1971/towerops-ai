"""Module 1 - synthetic, intentionally messy telecom-tower data.

Generates 200 sites, 3 fictional tenants and 12 months (Jan-Dec 2025) of
energy logs and alarm events, then injects realistic data-quality problems
(duplicates, missing values, mixed date formats, bad casing, absurd values)
so the ETL step has genuine cleaning work to do.

Outputs (in data/raw/):
    sites.csv, tenants.csv, contracts.csv, energy_logs.csv, alarms.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

# Division -> (site-id prefix, approx lat, approx lon, is_rural)
DIVISIONS: dict = {
    "Dhaka": ("DHK", 23.81, 90.41, False),
    "Chattogram": ("CTG", 22.36, 91.78, False),
    "Sylhet": ("SYL", 24.89, 91.87, True),
    "Khulna": ("KHL", 22.85, 89.54, False),
    "Rajshahi": ("RAJ", 24.37, 88.60, True),
    "Barishal": ("BAR", 22.70, 90.37, True),
    "Rangpur": ("RNG", 25.74, 89.28, True),
    "Mymensingh": ("MYM", 24.75, 90.41, True),
}
# Urban divisions get more sites, like a real network
DIVISION_WEIGHTS: list = [0.25, 0.16, 0.10, 0.12, 0.10, 0.08, 0.09, 0.10]

POWER_SOURCES: list = ["Grid", "Grid+DG", "DG-only", "Solar-Hybrid"]
ALARM_TYPES: list = ["POWER_FAIL", "DG_FAIL", "BATTERY_LOW", "LINK_DOWN"]

DIESEL_PRICE_BDT: float = 110.0   # per litre
GRID_TARIFF_BDT: float = 9.5      # per kWh
DIESEL_L_PER_HOUR: float = 3.0    # typical 15-20 kVA DG at tower load


def _season_factor(month: int) -> float:
    """Energy multiplier: summer (Apr-Sep) needs more cooling."""
    return 1.25 if 4 <= month <= 9 else (1.10 if month in (3, 10) else 1.0)


def make_sites(rng: np.random.Generator) -> pd.DataFrame:
    """Create the site master table."""
    names = list(DIVISIONS)
    divisions = rng.choice(names, size=config.N_SITES, p=DIVISION_WEIGHTS)
    counters = {d: 0 for d in names}
    rows = []
    for div in divisions:
        prefix, lat, lon, rural = DIVISIONS[div]
        counters[div] += 1
        # Rural sites rely more on diesel generators
        p_power = [0.25, 0.35, 0.25, 0.15] if rural else [0.50, 0.30, 0.08, 0.12]
        rows.append({
            "site_id": f"{prefix}-{counters[div]:04d}",
            "division": div,
            "latitude": round(lat + rng.normal(0, 0.25), 5),
            "longitude": round(lon + rng.normal(0, 0.25), 5),
            "tower_type": rng.choice(["Greenfield", "Rooftop"], p=[0.4, 0.6] if not rural else [0.8, 0.2]),
            "power_source": rng.choice(POWER_SOURCES, p=p_power),
            "commissioned_date": (pd.Timestamp("2012-01-01")
                                  + pd.Timedelta(days=int(rng.integers(0, 4400)))).strftime("%Y-%m-%d"),
        })
    return pd.DataFrame(rows)


def make_tenants() -> pd.DataFrame:
    """Three fictional mobile operators (no real brands)."""
    return pd.DataFrame({
        "tenant_id": ["T1", "T2", "T3"],
        "tenant_name": ["Operator A", "Operator B", "Operator C"],
    })


def make_contracts(rng: np.random.Generator, sites: pd.DataFrame) -> pd.DataFrame:
    """Each site hosts 1-3 tenants; rooftop/urban rent differs from greenfield."""
    rows, cid = [], 1
    for _, s in sites.iterrows():
        n_tenants = int(rng.choice([1, 2, 3], p=[0.35, 0.40, 0.25]))
        tenants = rng.choice(["T1", "T2", "T3"], size=n_tenants, replace=False)
        base = 45000 if s["tower_type"] == "Greenfield" else 38000
        if not DIVISIONS[s["division"]][3]:
            base *= 1.2  # urban premium
        for t in sorted(tenants):
            rows.append({
                "contract_id": f"C{cid:05d}",
                "site_id": s["site_id"],
                "tenant_id": t,
                "monthly_rent_bdt": round(base * rng.uniform(0.85, 1.15), -2),
                "start_date": (pd.Timestamp("2020-01-01")
                               + pd.Timedelta(days=int(rng.integers(0, 1800)))).strftime("%Y-%m-%d"),
                "sla_uptime_target": config.SLA_UPTIME_TARGET,
            })
            cid += 1
    return pd.DataFrame(rows)


def make_energy(rng: np.random.Generator, sites: pd.DataFrame,
                contracts: pd.DataFrame) -> pd.DataFrame:
    """Monthly energy usage; DG-heavy sites burn far more diesel."""
    tenant_count = contracts.groupby("site_id").size()
    dg_hours_mean = {"Grid": 15, "Grid+DG": 120, "DG-only": 600, "Solar-Hybrid": 60}
    grid_share = {"Grid": 1.0, "Grid+DG": 0.8, "DG-only": 0.0, "Solar-Hybrid": 0.55}
    rows = []
    for _, s in sites.iterrows():
        load_kw = 2.0 + 0.9 * tenant_count[s["site_id"]] + rng.normal(0, 0.3)
        site_bias = rng.normal(1.0, 0.08)  # persistent per-site efficiency
        for m_str in config.MONTHS:
            season = _season_factor(int(m_str[-2:]))
            kwh_total = load_kw * 24 * 30 * season * site_bias
            grid_kwh = kwh_total * grid_share[s["power_source"]] * rng.uniform(0.9, 1.1)
            dg_hours = max(0.0, rng.normal(dg_hours_mean[s["power_source"]] * season,
                                           dg_hours_mean[s["power_source"]] * 0.15))
            diesel = dg_hours * DIESEL_L_PER_HOUR * rng.uniform(0.9, 1.1)
            cost = grid_kwh * GRID_TARIFF_BDT + diesel * DIESEL_PRICE_BDT
            rows.append({
                "site_id": s["site_id"], "month": m_str,
                "grid_kwh": round(grid_kwh, 1), "dg_run_hours": round(dg_hours, 1),
                "diesel_litres": round(diesel, 1), "energy_cost_bdt": round(cost, 2),
            })
    return pd.DataFrame(rows)


def make_alarms(rng: np.random.Generator, sites: pd.DataFrame) -> pd.DataFrame:
    """Alarm events; DG-only and rural sites fail more often."""
    base_rate = {"Grid": 2.0, "Grid+DG": 2.5, "DG-only": 5.0, "Solar-Hybrid": 3.0}
    rows = []
    for _, s in sites.iterrows():
        rural = DIVISIONS[s["division"]][3]
        # Persistent site "health": some sites are chronically worse.
        health = rng.lognormal(0, 0.5)
        for m_str in config.MONTHS:
            month = int(m_str[-2:])
            monsoon = 1.4 if 6 <= month <= 9 else 1.0
            lam = base_rate[s["power_source"]] * (1.5 if rural else 1.0) * monsoon * health
            n = rng.poisson(lam)
            start = pd.Timestamp(f"{m_str}-01")
            for _ in range(n):
                p_types = [0.45, 0.2, 0.2, 0.15] if rural else [0.3, 0.2, 0.25, 0.25]
                if s["power_source"] == "Grid":
                    p_types = [p_types[0] + p_types[1], 0.0, p_types[2], p_types[3]]
                a_type = rng.choice(ALARM_TYPES, p=p_types)
                dur = float(rng.gamma(1.6, 28 if a_type != "BATTERY_LOW" else 12))
                ts = start + pd.Timedelta(minutes=int(rng.integers(0, 28 * 24 * 60)))
                rows.append({"site_id": s["site_id"], "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                             "alarm_type": a_type, "duration_minutes": round(dur, 1)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Mess injection
# --------------------------------------------------------------------------
def _add_duplicates(rng: np.random.Generator, df: pd.DataFrame, frac: float = 0.02) -> pd.DataFrame:
    """Append ~frac exact duplicate rows."""
    dup = df.sample(frac=frac, random_state=int(rng.integers(0, 1_000_000)))
    return pd.concat([df, dup], ignore_index=True).sample(frac=1.0, random_state=config.SEED)


def _add_missing(rng: np.random.Generator, df: pd.DataFrame, cols: list, frac: float = 0.03) -> pd.DataFrame:
    """Blank out ~frac of the values in the given columns."""
    df = df.copy()
    for c in cols:
        mask = rng.random(len(df)) < frac
        df.loc[mask, c] = np.nan
    return df


def _mix_dates(rng: np.random.Generator, s: pd.Series, frac: float = 0.3) -> pd.Series:
    """Rewrite ~frac of ISO dates as DD/MM/YYYY."""
    out = s.copy()
    mask = rng.random(len(s)) < frac
    out[mask] = pd.to_datetime(s[mask]).dt.strftime("%d/%m/%Y")
    return out


def _messy_text(rng: np.random.Generator, s: pd.Series, frac: float = 0.15) -> pd.Series:
    """Randomly lowercase/uppercase and pad ~frac of the values with spaces."""
    def mangle(v: str) -> str:
        v = [v.lower(), v.upper(), f"  {v} ", f"{v.lower()}  "][int(rng.integers(0, 4))]
        return v
    out = s.copy()
    mask = rng.random(len(s)) < frac
    out[mask] = out[mask].map(mangle)
    return out


def inject_mess(rng: np.random.Generator, tables: dict) -> dict:
    """Apply all data-quality problems to the clean tables."""
    sites = tables["sites"].copy()
    sites["division"] = _messy_text(rng, sites["division"])
    sites["commissioned_date"] = _mix_dates(rng, sites["commissioned_date"])
    sites = _add_missing(rng, sites, ["latitude", "longitude", "tower_type"])
    sites = _add_duplicates(rng, sites)

    contracts = tables["contracts"].copy()
    contracts["start_date"] = _mix_dates(rng, contracts["start_date"])
    contracts = _add_missing(rng, contracts, ["monthly_rent_bdt"])
    contracts = _add_duplicates(rng, contracts)

    energy = tables["energy"].copy()
    energy = _add_missing(rng, energy, ["grid_kwh", "diesel_litres", "energy_cost_bdt"])
    neg = rng.random(len(energy)) < 0.005
    energy.loc[neg, "energy_cost_bdt"] = -energy.loc[neg, "energy_cost_bdt"]
    energy = _add_duplicates(rng, energy)

    alarms = tables["alarms"].copy()
    alarms["alarm_type"] = _messy_text(rng, alarms["alarm_type"])
    alarms = _add_missing(rng, alarms, ["duration_minutes"])
    bad = rng.random(len(alarms))
    alarms.loc[bad < 0.005, "duration_minutes"] = -5
    alarms.loc[(bad >= 0.005) & (bad < 0.01), "duration_minutes"] = 99999
    alarms = _add_duplicates(rng, alarms)

    return {"sites": sites, "tenants": tables["tenants"], "contracts": contracts,
            "energy": energy, "alarms": alarms}


def main() -> dict:
    """Generate all raw files and return row counts."""
    config.ensure_dirs()
    rng = np.random.default_rng(config.SEED)
    sites = make_sites(rng)
    tenants = make_tenants()
    contracts = make_contracts(rng, sites)
    energy = make_energy(rng, sites, contracts)
    alarms = make_alarms(rng, sites)

    messy = inject_mess(rng, {"sites": sites, "tenants": tenants, "contracts": contracts,
                              "energy": energy, "alarms": alarms})

    messy["sites"].to_csv(config.RAW_DIR / "sites.csv", index=False)
    messy["tenants"].to_csv(config.RAW_DIR / "tenants.csv", index=False)
    messy["contracts"].to_csv(config.RAW_DIR / "contracts.csv", index=False)
    messy["energy"].to_csv(config.RAW_DIR / "energy_logs.csv", index=False)
    with open(config.RAW_DIR / "alarms.json", "w", encoding="utf-8") as f:
        for rec in messy["alarms"].to_dict(orient="records"):
            rec = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}
            f.write(json.dumps(rec) + "\n")

    counts = {k: len(v) for k, v in messy.items()}
    print(f"[generate] raw rows written: {counts}")
    return counts


if __name__ == "__main__":
    main()
