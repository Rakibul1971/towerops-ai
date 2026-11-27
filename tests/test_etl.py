"""Unit tests for the cleaning helpers in src/etl.py."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.etl import (build_outage, clean_text, drop_duplicates,  # noqa: E402
                     minutes_in_month, parse_mixed_dates, valid_duration_mask)


def test_duplicates_are_removed():
    df = pd.DataFrame({"site_id": ["A", "A", "B"], "kwh": [1.0, 1.0, 2.0]})
    out = drop_duplicates(df)
    assert len(out) == 2
    assert sorted(out["site_id"]) == ["A", "B"]


def test_duplicates_removed_by_business_key():
    df = pd.DataFrame({"site_id": ["A", "A"], "division": ["Dhaka", "Sylhet"]})
    assert len(drop_duplicates(df, key=["site_id"])) == 1


def test_mixed_date_formats_parse_to_same_date():
    parsed = parse_mixed_dates(pd.Series(["2025-03-01", "01/03/2025", " 2025-03-01 "]))
    assert parsed.nunique() == 1
    assert parsed.iloc[0] == pd.Timestamp("2025-03-01")  # 1 March, not 3 January


def test_invalid_durations_are_rejected():
    mask = valid_duration_mask(pd.Series([-5, 0, 30.5, 1440, 1441, 99999, None]))
    assert mask.tolist() == [False, True, True, True, False, False, False]


def test_text_is_standardised():
    assert clean_text(pd.Series(["  dhaka ", "SYLHET"]), "title").tolist() == ["Dhaka", "Sylhet"]
    assert clean_text(pd.Series([" power_fail"]), "upper").tolist() == ["POWER_FAIL"]


def test_outage_aggregation_and_uptime():
    sites = pd.DataFrame({"site_id": ["S1"]})
    alarms = pd.DataFrame({"site_id": ["S1", "S1"], "month": ["2025-01", "2025-01"],
                           "duration_minutes": [100.0, 46.4], "alarm_type": ["POWER_FAIL", "DG_FAIL"]})
    out = build_outage(alarms, sites).set_index("month")
    jan = out.loc["2025-01"]
    assert jan["alarm_count"] == 2
    assert jan["outage_minutes"] == 146.4
    assert jan["uptime_pct"] == round(1 - 146.4 / minutes_in_month("2025-01"), 6)
    assert out.loc["2025-02", "uptime_pct"] == 1.0  # month with no alarms
