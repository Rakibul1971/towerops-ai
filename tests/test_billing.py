"""Unit tests for the billing maths in src/billing.py."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.billing import (calc_energy_charge, calc_invoice, calc_sla_credit,  # noqa: E402
                         reconcile, sla_credit_rate)

RENT = 50_000.0


def test_uptime_exactly_target_gives_no_credit():
    """99.5% is the boundary and must earn no credit."""
    assert calc_sla_credit(0.995, RENT) == 0.0


def test_uptime_99_2_gives_5_percent():
    assert calc_sla_credit(0.992, RENT) == pytest.approx(2_500.0)


def test_uptime_98_5_gives_10_percent():
    assert calc_sla_credit(0.985, RENT) == pytest.approx(5_000.0)


def test_uptime_95_gives_20_percent_cap():
    assert calc_sla_credit(0.95, RENT) == pytest.approx(10_000.0)
    assert sla_credit_rate(0.0) == 0.20  # never more than the cap


@pytest.mark.parametrize("uptime, rate", [(0.990, 0.05), (0.980, 0.10), (0.9799, 0.20), (1.0, 0.0)])
def test_tier_lower_bounds_are_inclusive(uptime, rate):
    assert sla_credit_rate(uptime) == rate


def test_vat_and_total_hand_calculated():
    """rent 40,000, energy 30,000 over 3 tenants, uptime 99.2%.

    energy_charge = 10,000.00
    sla_credit    = 5% * 40,000 = 2,000.00
    net           = 40,000 + 10,000 - 2,000 = 48,000.00
    vat           = 15% * 48,000 = 7,200.00
    total         = 55,200.00
    """
    inv = calc_invoice(base_rent=40_000, site_energy_cost=30_000, n_tenants=3, uptime=0.992)
    assert inv == {"base_rent": 40_000.0, "energy_charge": 10_000.0,
                   "sla_credit": 2_000.0, "vat": 7_200.0, "total": 55_200.0}


def test_energy_charge_splits_evenly_across_tenants():
    shares = [calc_energy_charge(90_000, 3) for _ in range(3)]
    assert shares == [30_000.0] * 3
    assert sum(shares) == 90_000
    assert calc_energy_charge(90_000, 1) == 90_000


def test_energy_charge_rejects_zero_tenants():
    with pytest.raises(ValueError):
        calc_energy_charge(1_000, 0)


def test_reconciliation_flags_bad_invoices():
    good = calc_invoice(40_000, 30_000, 3, 0.999)
    bad_sum = {**good, "total": good["total"] + 100}
    non_positive = {"base_rent": 0.0, "energy_charge": 0.0, "sla_credit": 0.0, "vat": 0.0, "total": 0.0}
    result = reconcile(pd.DataFrame([good, bad_sum, non_positive]))
    assert result.tolist() == [True, False, False]
