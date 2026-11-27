"""Module 3 - billing engine.

One invoice per tenant x site x month:

    base_rent     = contract monthly_rent_bdt
    energy_charge = site energy_cost_bdt / tenants on that site (pass-through)
    sla_credit    = tiered % of base_rent by uptime (see config.SLA_CREDIT_TIERS)
    vat           = 15% of (base_rent + energy_charge - sla_credit)
    total         = base_rent + energy_charge - sla_credit + vat

The maths lives in small pure functions so it can be unit-tested without a
database. A reconciliation pass recomputes every total and flags mismatches.
"""
from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

RECON_TOLERANCE: float = 0.01  # one paisa of rounding slack


# --------------------------------------------------------------------------
# Pure billing maths
# --------------------------------------------------------------------------
def sla_credit_rate(uptime: float) -> float:
    """Return the SLA credit rate (0.00-0.20) for an uptime fraction."""
    for lower_bound, rate in config.SLA_CREDIT_TIERS:
        if uptime >= lower_bound:
            return rate
    return config.MAX_SLA_CREDIT_RATE


def calc_sla_credit(uptime: float, rent: float) -> float:
    """SLA credit in BDT for a given uptime fraction and base rent."""
    return round(rent * sla_credit_rate(uptime), 2)


def calc_energy_charge(site_energy_cost: float, n_tenants: int) -> float:
    """Split a site's energy cost evenly across its tenants."""
    if n_tenants <= 0:
        raise ValueError("a site must have at least one tenant")
    return round(site_energy_cost / n_tenants, 2)


def calc_invoice(base_rent: float, site_energy_cost: float, n_tenants: int,
                 uptime: float, vat_rate: float = config.VAT_RATE) -> dict:
    """Compute every invoice component and the total, rounded to 2 decimals."""
    base_rent = round(base_rent, 2)
    energy_charge = calc_energy_charge(site_energy_cost, n_tenants)
    sla_credit = calc_sla_credit(uptime, base_rent)
    net = base_rent + energy_charge - sla_credit
    vat = round(net * vat_rate, 2)
    total = round(net + vat, 2)
    return {"base_rent": base_rent, "energy_charge": energy_charge,
            "sla_credit": sla_credit, "vat": vat, "total": total}


def reconcile(inv: pd.DataFrame, tol: float = RECON_TOLERANCE) -> pd.Series:
    """True where components sum to the total (within tol) and total > 0."""
    recomputed = inv["base_rent"] + inv["energy_charge"] - inv["sla_credit"] + inv["vat"]
    return ((recomputed - inv["total"]).abs() <= tol) & (inv["total"] > 0)


# --------------------------------------------------------------------------
# Pipeline
# --------------------------------------------------------------------------
def build_invoices(conn: sqlite3.Connection) -> pd.DataFrame:
    """Join contracts with monthly energy and outage facts and price each line."""
    query = """
        SELECT c.contract_id, c.site_id, c.tenant_id, c.monthly_rent_bdt,
               e.month, e.energy_cost_bdt, o.uptime_pct, n.n_tenants
        FROM fact_contract c
        JOIN fact_energy e ON e.site_id = c.site_id
        JOIN fact_outage o ON o.site_id = c.site_id AND o.month = e.month
        JOIN (SELECT site_id, COUNT(*) AS n_tenants
              FROM fact_contract GROUP BY site_id) n ON n.site_id = c.site_id
        ORDER BY e.month, c.site_id, c.tenant_id
    """
    df = pd.read_sql_query(query, conn)
    priced = [calc_invoice(r.monthly_rent_bdt, r.energy_cost_bdt, r.n_tenants, r.uptime_pct)
              for r in df.itertuples()]
    inv = pd.concat([df[["contract_id", "site_id", "tenant_id", "month", "uptime_pct"]],
                     pd.DataFrame(priced)], axis=1)
    inv.insert(0, "invoice_id",
               "INV-" + inv["month"].str.replace("-", "") + "-" + inv["contract_id"])
    inv["recon_ok"] = reconcile(inv).astype(int)
    return inv


def tenant_summary(inv: pd.DataFrame) -> pd.DataFrame:
    """Per-tenant per-month roll-up of the invoice lines."""
    return (inv.groupby(["tenant_id", "month"])
            .agg(sites=("site_id", "nunique"), base_rent=("base_rent", "sum"),
                 energy_charge=("energy_charge", "sum"), sla_credit=("sla_credit", "sum"),
                 vat=("vat", "sum"), total=("total", "sum"))
            .round(2).reset_index())


def main() -> dict:
    """Generate invoices, reconcile, write CSVs and fact_invoice."""
    config.ensure_dirs()
    with sqlite3.connect(config.DB_PATH) as conn:
        inv = build_invoices(conn)
        conn.execute("DELETE FROM fact_invoice")
        inv.to_sql("fact_invoice", conn, if_exists="append", index=False)

    inv.to_csv(config.OUTPUT_DIR / "invoices.csv", index=False)
    summary = tenant_summary(inv)
    summary.to_csv(config.OUTPUT_DIR / "tenant_monthly_summary.csv", index=False)

    failed = int((inv["recon_ok"] == 0).sum())
    stats = {
        "invoices": len(inv),
        "with_sla_credit": int((inv["sla_credit"] > 0).sum()),
        "total_billed_bdt": round(float(inv["total"].sum()), 2),
        "sla_credits_bdt": round(float(inv["sla_credit"].sum()), 2),
        "recon_failures": failed,
    }
    print(f"[billing] {stats}")
    if failed:
        print(f"[billing] WARNING: {failed} invoices failed reconciliation")
    return stats


if __name__ == "__main__":
    main()
