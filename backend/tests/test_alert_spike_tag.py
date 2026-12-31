"""Tests for unusually_large alert spike tag (boundaries, history, email limits, compatibility, guards)."""
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd

from app.core.config import Settings
from app.services.alert_dispatcher import AllowlistViolationError, AlertDispatcher, DispatchDisabledError
from app.services.alert_service import (
    MAX_SHORT_EMAIL_CHARS,
    MAX_SHORT_EMAIL_LINES,
    SHORT_ALERT_ADVISORY_LINE,
    UNUSUALLY_LARGE_NOTE_LINE,
    AlertContentBuilder,
    compute_ward_spike_tag_from_prior,
    format_short_alert_email,
)

BASE_DIR = Path(__file__).resolve().parents[1]
FIXTURES_DIR = BASE_DIR / "tests" / "fixtures"
LIVE_API_BASE = "http://localhost:8000"


def _make_monthly_df(ward_specs, months):
    """Build minimal DataFrame of monthly ward counts for compute_jump_alert tests."""
    rows = []
    for wid, wname, counts_by_ym in ward_specs:
        for yr, mo in months:
            if (yr, mo) not in counts_by_ym:
                continue
            val = counts_by_ym[(yr, mo)]
            # Compute simple 3-mo avg from prior 3 months in counts_by_ym if available
            py, pm = yr, mo
            prior3 = []
            for _ in range(3):
                pm -= 1
                if pm < 1:
                    pm = 12
                    py -= 1
                if (py, pm) in counts_by_ym:
                    prior3.append(counts_by_ym[(py, pm)])
            avg_3 = (sum(prior3) / len(prior3)) if prior3 else 10.0
            rows.append({
                "ward_id": wid,
                "ward_name": wname,
                "year": yr,
                "month": mo,
                "garbage_complaints": val,
                "garbage_complaints_3mo_avg": avg_3,
                "data_quality_flag": False,
                "has_grievance_data": True,
            })
    return pd.DataFrame(rows)


def test_spike_tag_boundaries_and_floor():
    """(a) Boundaries: c=99 no; c=100,m=20 no; c=101,m=20 yes; m=0 uses floor of 1."""
    r_99 = compute_ward_spike_tag_from_prior(99, [5] * 11)
    assert r_99["unusually_large"] is False
    assert r_99["tag"] is None

    r_100_eq = compute_ward_spike_tag_from_prior(100, [20] * 11)
    assert r_100_eq["unusually_large"] is False
    assert r_100_eq["tag"] is None
    assert r_100_eq["m"] == 20.0

    r_101_gt = compute_ward_spike_tag_from_prior(101, [20] * 11)
    assert r_101_gt["unusually_large"] is True
    assert r_101_gt["tag"] == "unusually_large"

    r_m0_below = compute_ward_spike_tag_from_prior(5, [0] * 11)
    assert r_m0_below["m"] == 0.0
    assert r_m0_below["unusually_large"] is False

    r_m0_floor = compute_ward_spike_tag_from_prior(100, [0] * 11)
    assert r_m0_floor["m"] == 0.0
    assert r_m0_floor["unusually_large"] is True


def test_spike_tag_requires_at_least_six_prior_months():
    """(b) Fewer than 6 history months gives no tag even with huge jump."""
    r_five = compute_ward_spike_tag_from_prior(500, [1, 1, 1, 1, 1])
    assert r_five["prior_months_count"] == 5
    assert r_five["unusually_large"] is False
    assert r_five["tag"] is None

    r_six = compute_ward_spike_tag_from_prior(500, [1, 1, 1, 1, 1, 1])
    assert r_six["prior_months_count"] == 6
    assert r_six["unusually_large"] is True


def test_alerting_wards_match_pre_change_fixtures_for_2026_07_and_2025_08():
    """(c) Alerting ward sets/counts/jumps for 2026-07 and 2025-08 match pre-change fixtures."""
    exp_07 = json.loads((FIXTURES_DIR / "baseline_alerts_2026_07.json").read_text(encoding="utf-8-sig"))["short_alert"]
    act_07_resp = httpx.get(f"{LIVE_API_BASE}/api/alerts/preview?year=2026&month=7", timeout=30.0)
    assert act_07_resp.status_code == 200
    act_07 = act_07_resp.json()["short_alert"]
    assert act_07["total_qualifying"] == exp_07["total_qualifying"]
    assert [w["ward_id"] for w in act_07["qualifying_wards"]] == [w["ward_id"] for w in exp_07["listed_wards"]]
    assert [w["ward_id"] for w in act_07["listed_wards"]] == [w["ward_id"] for w in exp_07["listed_wards"]]
    assert act_07["listed_wards"][0]["unusually_large"] is True
    assert act_07["would_send"] is False
    assert act_07["body"] == ""
    assert act_07["email_preview_text"] == "No email: 1 ward(s) jumped, below the minimum of 3."

    exp_08 = json.loads((FIXTURES_DIR / "baseline_alerts_2025_08.json").read_text(encoding="utf-8-sig"))["short_alert"]
    act_08_resp = httpx.get(f"{LIVE_API_BASE}/api/alerts/preview?year=2025&month=8", timeout=30.0)
    assert act_08_resp.status_code == 200
    act_08 = act_08_resp.json()["short_alert"]
    assert act_08["total_qualifying"] == exp_08["total_qualifying"] == 34
    exp_08_ids = [w["ward_id"] for w in exp_08["listed_wards"]]
    act_08_top_q_ids = [w["ward_id"] for w in act_08["qualifying_wards"][:len(exp_08_ids)]]
    assert act_08_top_q_ids == exp_08_ids
    act_08_listed_ids = [w["ward_id"] for w in act_08["listed_wards"]]
    assert act_08_listed_ids == exp_08_ids[:len(act_08_listed_ids)]
    assert len(act_08["body"]) <= MAX_SHORT_EMAIL_CHARS
    assert len(act_08["body"].splitlines()) <= MAX_SHORT_EMAIL_LINES
    assert UNUSUALLY_LARGE_NOTE_LINE in act_08["body"]


def test_five_tagged_wards_stay_within_limits_and_keep_note():
    """(d) Hand-made case with 5 tagged wards stays <=5 lines and <=400 chars and keeps the note."""
    listed = [
        {
            "ward_id": 10 + i,
            "ward_name": f"Very Long Example Bengaluru Ward {i}",
            "jump_rounded": 200 - i * 10,
            "is_chronic": True,
            "unusually_large": True,
            "breakdown": [
                {"short_name": "vehicle not arrived", "diff_rounded": 120},
                {"short_name": "dump", "diff_rounded": 50},
            ],
        }
        for i in range(5)
    ]
    subj, body, shown, more_count = format_short_alert_email(
        year=2026,
        month=7,
        listed_wards=listed,
        total_qualifying=5,
        test_mode=True,
    )
    assert len(body) <= MAX_SHORT_EMAIL_CHARS
    lines = body.splitlines()
    assert len(lines) <= MAX_SHORT_EMAIL_LINES
    assert lines[-1] == UNUSUALLY_LARGE_NOTE_LINE
    assert "*" in body
    assert len(shown) + more_count == 5


def test_no_tagged_ward_gives_identical_old_email_text():
    """(e) When no ward is tagged, email text matches pre-spike format without * or note line."""
    listed = [
        {
            "ward_id": 12,
            "ward_name": "Hebbal",
            "jump_rounded": 34,
            "is_chronic": False,
            "unusually_large": False,
            "breakdown": [
                {"short_name": "vehicle not arrived", "diff_rounded": 26},
                {"short_name": "dump", "diff_rounded": 8},
            ],
        },
        {
            "ward_id": 40,
            "ward_name": "Xxxx",
            "jump_rounded": 22,
            "is_chronic": False,
            "unusually_large": False,
            "breakdown": [],
        },
    ]
    subj, body, _, _ = format_short_alert_email(
        year=2026,
        month=7,
        listed_wards=listed,
        total_qualifying=2,
        test_mode=True,
    )
    expected_body = (
        "TEST ONLY, not an official notice.\n"
        "Complaints jumped this month: Ward 12 Hebbal (+34: vehicle not arrived +26, dump +8), Ward 40 Xxxx (+22).\n"
        f"{SHORT_ALERT_ADVISORY_LINE}"
    )
    assert subj == "[TEST] WasteScope alert: 2 wards, Jul 2026"
    assert body == expected_body
    assert UNUSUALLY_LARGE_NOTE_LINE not in body
    assert "*" not in body


def test_city_wide_message_unchanged_even_when_tagged():
    """(f) City-wide (>=40) message keeps its exact format without * or spike note."""
    months = [(2025, m) for m in range(1, 13)] + [(2026, 1)]
    specs = []
    for wid in range(101, 146):
        counts = {ym: 10 for ym in months[:-1]}
        counts[(2026, 1)] = 150 + wid  # c >= 100 and > 5*10 -> unusually_large=True, jump > 140 >= 20
        specs.append((wid, f"Ward {wid}", counts))
    df_all = _make_monthly_df(specs, months)
    builder = AlertContentBuilder()
    res = builder.compute_jump_alert(
        year=2026,
        month=1,
        df_all=df_all,
        jump_ratio=2.0,
        min_jump=20.0,
        max_wards_listed=5,
        test_mode=True,
        chronic_ward_ids=set(),
    )
    assert res["total_qualifying"] == 45
    assert res["city_wide_rise"] is True
    assert res["tagged_qualifying_count"] == 45
    assert UNUSUALLY_LARGE_NOTE_LINE not in res["body"]
    assert "*" not in res["body"]
    assert "(city-wide rise)" in res["body"]
    assert len(res["body"]) <= MAX_SHORT_EMAIL_CHARS
    assert len(res["body"].splitlines()) <= MAX_SHORT_EMAIL_LINES


def test_sending_off_and_allowlist_guard_spike_tag():
    """(g) Sending remains OFF by default and allowlist + gov.in/nic.in guards reject dispatch."""
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False

    dispatcher = AlertDispatcher()
    digest = {
        "alert_reference": "WS-ADV-202607-SPIKE-GUARD",
        "reporting_period": "2026-07",
        "recipient": "not-allowlisted@example.org",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": {
            "alert_summary": {
                "has_alert": True,
                "total_qualifying": 1,
                "listed_wards": [{"ward_id": 50, "ward_name": "Benniganahalli", "jump_rounded": 938, "unusually_large": True}],
            }
        },
    }
    import pytest
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(DispatchDisabledError):
            dispatcher.dispatch(dict(digest), override_enabled=False)
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(dict(digest, recipient="official@bbmp.gov.in"), override_enabled=True, override_allowlist="official@bbmp.gov.in")
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(dict(digest), override_enabled=True, override_allowlist="other@example.org")
        mock_smtp.assert_not_called()
