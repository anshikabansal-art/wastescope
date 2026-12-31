"""Tests for ward profile (chronic class & problem type) and city-wide short alerts."""
import copy
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import Settings
from app.services.alert_dispatcher import AlertDispatcher, AllowlistViolationError, DispatchDisabledError
from app.services.alert_service import (
    MAX_SHORT_EMAIL_CHARS,
    MAX_SHORT_EMAIL_LINES,
    SHORT_ALERT_ADVISORY_LINE,
    TEST_ONLY_NOTICE_LINE,
    AlertContentBuilder,
    format_short_alert_email,
)
from app.services.profile_service import (
    PROFILE_NOTICE,
    classify_chronic_from_counts,
    compute_ward_profiles,
)

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")


def test_chronic_class_thresholds():
    """(a) Class thresholds at 8, 9, 4, 5, 0 top months."""
    counts_12 = [10] * 12
    assert classify_chronic_from_counts(counts_12, top_months=9)["chronic_class"] == "chronic"
    assert classify_chronic_from_counts(counts_12, top_months=8)["chronic_class"] == "recurring"
    assert classify_chronic_from_counts(counts_12, top_months=5)["chronic_class"] == "recurring"
    assert classify_chronic_from_counts(counts_12, top_months=4)["chronic_class"] == "occasional"
    assert classify_chronic_from_counts(counts_12, top_months=1)["chronic_class"] == "occasional"
    assert classify_chronic_from_counts(counts_12, top_months=0)["chronic_class"] == "none"


def test_spike_only_tag_for_occasional():
    """(b) spike_only applies when occasional and max >= 3 * max(median, 1)."""
    # median = 2, max = 6 -> 6 >= 3*2 -> spike_only
    res_spike = classify_chronic_from_counts([2] * 11 + [6], top_months=2)
    assert res_spike["chronic_class"] == "occasional"
    assert res_spike["is_spike_only"] is True
    assert "spike_only" in res_spike["tags"]

    # median = 10, max = 25 -> 25 < 30 -> NOT spike_only
    res_no_spike = classify_chronic_from_counts([10] * 11 + [25], top_months=2)
    assert res_no_spike["chronic_class"] == "occasional"
    assert res_no_spike["is_spike_only"] is False
    assert res_no_spike["tags"] == []

    # median = 0 -> clamped to 1, max = 3 -> 3 >= 3*1 -> spike_only
    res_zero_med = classify_chronic_from_counts([0] * 11 + [3], top_months=1)
    assert res_zero_med["is_spike_only"] is True


def test_fewer_than_12_months_insufficient_history():
    """(c) Fewer than 12 months gives 'insufficient history' and no chronic class."""
    res = classify_chronic_from_counts([50] * 11, top_months=11)
    assert res["chronic_class"] is None
    assert res["chronic_status"] == "insufficient history"
    assert res["top_months"] is None


def _make_hand_made_profile_dfs():
    # 4 wards x 12 months
    rows_m = []
    for mo in range(1, 13):
        rows_m.extend([
            {"ward_id": 1, "ward_name": "Ward A", "year": 2025, "month": mo, "garbage_complaints": 100},
            {"ward_id": 2, "ward_name": "Ward B", "year": 2025, "month": mo, "garbage_complaints": 40},
            {"ward_id": 3, "ward_name": "Ward C", "year": 2025, "month": mo, "garbage_complaints": 30},
            {"ward_id": 4, "ward_name": "Ward D", "year": 2025, "month": mo, "garbage_complaints": 1},
        ])
    # Subcategories over month 1..12:
    # City baseline: ~50% missed pickup, ~50% dumping (or ~0.4 / 0.4 / 0.2)
    # Ward 1: 90 missed, 10 dumping, 0 sweeping -> missed share 0.90 vs city -> excess >= 0.08 -> 'missed pickup'
    # Ward 2: 45 missed, 45 dumping, 10 sweeping -> typical mix if city ~ (0.52, 0.38, 0.10)? Let's set city clearly!
    rows_s = [
        # Ward 1 (100): mostly missed pickup (90 missed, 5 dump, 5 sweep)
        {"ward_id": 1, "year": 2025, "month": 1, "sub_category": "Garbage vehicle not arrived", "complaints": 90},
        {"ward_id": 1, "year": 2025, "month": 1, "sub_category": "Garbage dump", "complaints": 5},
        {"ward_id": 1, "year": 2025, "month": 1, "sub_category": "Sweeping not done", "complaints": 5},
        # Ward 2 (100): matches city mix (~50 missed, ~35 dump, ~15 sweep)
        {"ward_id": 2, "year": 2025, "month": 1, "sub_category": "Garbage vehicle not arrived", "complaints": 50},
        {"ward_id": 2, "year": 2025, "month": 1, "sub_category": "Garbage dump", "complaints": 30},
        {"ward_id": 2, "year": 2025, "month": 1, "sub_category": "Garbage dumping in vacant sites", "complaints": 5},
        {"ward_id": 2, "year": 2025, "month": 1, "sub_category": "Sweeping not done", "complaints": 15},
        # Ward 3 (100): high dumping (20 missed, 70 dump, 10 sweep)
        {"ward_id": 3, "year": 2025, "month": 1, "sub_category": "Garbage vehicle not arrived", "complaints": 20},
        {"ward_id": 3, "year": 2025, "month": 1, "sub_category": "Garbage dump", "complaints": 70},
        {"ward_id": 3, "year": 2025, "month": 1, "sub_category": "Sweeping not done", "complaints": 10},
        # Ward 4 (10): fewer than 30 -> 'too few complaints'
        {"ward_id": 4, "year": 2025, "month": 1, "sub_category": "Garbage dump", "complaints": 10},
    ]
    return pd.DataFrame(rows_m), pd.DataFrame(rows_s)


def test_problem_type_labels_and_shares_sum_to_one():
    """(d) Problem-type label, 'typical mix', 'too few complaints'; (e) shares sum to 1."""
    df_m, df_s = _make_hand_made_profile_dfs()
    prof = compute_ward_profiles(df_m, df_s, target_year=2025, target_month=12)
    by_id = {w["ward_id"]: w for w in prof["wards"]}

    # City totals (310): missed=160 (0.516), dumping=120 (0.387), sweeping=30 (0.097)
    assert by_id[1]["problem_type"] == "missed pickup"
    assert by_id[2]["problem_type"] == "typical mix"
    assert by_id[3]["problem_type"] == "dumping"
    assert by_id[4]["problem_type"] == "too few complaints"
    assert prof["notice"] == PROFILE_NOTICE

    # (e) Shares sum to 1 for every ward with complaints
    for wid in (1, 2, 3, 4):
        sh = by_id[wid]["shares"]
        assert abs(sum(sh.values()) - 1.0) < 1e-5


def test_profile_endpoint_returns_198_wards():
    """(f) Profile endpoint on real data returns 198 wards for latest month with reporting notice."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        r = client.get("/api/wards/profile")
        assert r.status_code == 200
        data = r.json()
        assert data["total_wards"] == 198
        assert len(data["wards"]) == 198
        assert data["notice"] == PROFILE_NOTICE
        for w in data["wards"]:
            if w["waste_complaints_12mo"] > 0:
                assert abs(sum(w["shares"].values()) - 1.0) < 1e-4


def test_city_wide_vs_normal_threshold_40_vs_39():
    """(g) >= 40 qualifying wards triggers city-wide one-line message; 39 gives normal list."""
    sample_wards = [
        {"ward_id": i, "ward_name": f"Ward{i}", "jump_rounded": 100 - i, "is_chronic": (i == 1), "breakdown": []}
        for i in range(1, 6)
    ]
    _, body_40, shown_40, _ = format_short_alert_email(
        year=2026, month=3, listed_wards=sample_wards, total_qualifying=40, test_mode=True, total_wards=198
    )
    assert "(city-wide rise)" in body_40
    assert "40 of 198 wards" in body_40
    assert len(shown_40) == 3

    _, body_39, shown_39, _ = format_short_alert_email(
        year=2026, month=3, listed_wards=sample_wards, total_qualifying=39, test_mode=True, total_wards=198
    )
    assert "(city-wide rise)" not in body_39
    assert "Complaints jumped this month:" in body_39
    assert "(+34 more on the dashboard)" in body_39
    assert len(shown_39) == 5


def test_city_wide_2026_03_and_2025_06_limits():
    """(h) 2026-03 and 2025-06 city-wide messages stay <= 5 lines and <= 400 chars with fixed lines intact."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        for yr, mo in [(2026, 3), (2025, 6)]:
            r = client.get("/api/alerts/preview", params={"year": yr, "month": mo})
            assert r.status_code == 200
            sa = r.json()["short_alert"]
            assert sa["city_wide_rise"] is True
            assert sa["total_qualifying"] >= 40
            assert "(city-wide rise)" in sa["body"]
            lines = sa["body"].splitlines()
            assert len(lines) <= MAX_SHORT_EMAIL_LINES
            assert len(sa["body"]) <= MAX_SHORT_EMAIL_CHARS
            assert lines[0] == TEST_ONLY_NOTICE_LINE
            assert lines[-1] == SHORT_ALERT_ADVISORY_LINE
            assert len(sa["listed_wards"]) <= 3
            combined = f"{sa['subject']}\n{sa['body']}".lower()
            for forbidden in ["score", "shap", "driver", "resident", "phone"]:
                assert forbidden not in combined


def test_sending_still_off_by_default_and_allowlist_guard():
    """(i) Sending stays off by default and allowlist + .gov.in guard holds."""
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False

    dispatcher = AlertDispatcher()
    digest = {
        "alert_reference": "WS-ADV-202603-TEST",
        "reporting_period": "2026-03",
        "recipient": "officer@bbmp.gov.in",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": {"alert_summary": {"has_alert": True, "total_qualifying": 61, "listed_wards": [{"ward_id": 149, "ward_name": "Varthuru", "jump_rounded": 364}]}},
    }
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(DispatchDisabledError):
            dispatcher.dispatch(digest, override_enabled=False)
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(digest, override_enabled=True, override_allowlist="officer@bbmp.gov.in")
        mock_smtp.assert_not_called()
