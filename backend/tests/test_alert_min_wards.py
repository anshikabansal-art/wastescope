"""Tests for ALERT_MIN_WARDS_FOR_EMAIL threshold, silent-month non-exclusion, audit entry, and guards."""
import json
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
import pytest

from app.core.config import settings
from app.services.alert_dispatcher import AllowlistViolationError, AlertDispatcher, DispatchDisabledError, NoAlertError
from app.services.alert_service import (
    AlertContentBuilder,
    MAX_SHORT_EMAIL_CHARS,
    MAX_SHORT_EMAIL_LINES,
    SHORT_ALERT_ADVISORY_LINE,
    TEST_ONLY_NOTICE_LINE,
    format_short_alert_email,
)

BASE_DIR = Path(__file__).resolve().parents[1]
FIXTURES_DIR = BASE_DIR / "tests" / "fixtures"
LIVE_API_BASE = "http://localhost:8000"


def _make_df(rows):
    """Build DataFrame with default non-flagged fields."""
    out = []
    for wid, wname, yr, mo, c, b in rows:
        out.append({
            "ward_id": wid,
            "ward_name": wname,
            "year": yr,
            "month": mo,
            "garbage_complaints": c,
            "garbage_complaints_3mo_avg": b,
            "total_complaints": c + 10,
            "data_quality_flag": False,
        })
    return pd.DataFrame(out)


def test_two_qualifying_wards_would_send_false_and_skipped_audit_entry():
    """(a) 2 qualifying wards gives would_send=False, no email text, and 'skipped: below minimum wards' audit entry."""
    df_two = _make_df([
        (10, "Alpha", 2026, 7, 60, 20.0),
        (11, "Beta", 2026, 7, 50, 20.0),
        (12, "Gamma", 2026, 7, 25, 20.0),
    ])
    builder = AlertContentBuilder()
    res = builder.compute_jump_alert(year=2026, month=7, df_all=df_two, min_wards_for_email=3, test_mode=True)
    assert res["total_qualifying"] == 2
    assert res["has_alert"] is True
    assert res["would_send"] is False
    assert res["min_wards_for_email"] == 3
    assert res["subject"] == ""
    assert res["body"] == ""
    assert res["email_preview_text"] == "No email: 2 ward(s) jumped, below the minimum of 3."
    assert len(res["listed_wards"]) == 2

    # Live API: /api/alerts/generate on 2-ward month (2025-10) creates no digest and records skipped audit entry
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20.0) as client:
        r_prev = client.get("/api/alerts/preview", params={"year": 2025, "month": 10})
        assert r_prev.status_code == 200
        prev_data = r_prev.json()
        assert prev_data["would_send"] is False
        assert prev_data["min_wards_for_email"] == 3
        assert prev_data["short_preview_text"] == "No email: 2 ward(s) jumped, below the minimum of 3."
        assert prev_data["short_alert"]["body"] == ""
        assert prev_data["short_alert"]["subject"] == ""

        r_gen = client.post(
            "/api/alerts/generate",
            json={"year": 2025, "month": 10, "recipient": "silent-check@wastescope.test"},
        )
        assert r_gen.status_code == 200
        gen_data = r_gen.json()
        assert gen_data["status"] == "skipped: below minimum wards"
        assert gen_data["would_send"] is False
        assert gen_data["total_qualifying"] == 2
        assert gen_data["digest_id"] is None
        assert gen_data["recipients"] == []
        assert gen_data["content"] is None
        assert gen_data["audit_entry"]["status"] == "skipped: below minimum wards"
        assert gen_data["audit_entry"]["qualifying_wards_count"] == 2
        assert gen_data["audit_entry"]["recipients"] == []
        assert gen_data["audit_entry"]["content"] is None


def test_three_qualifying_wards_would_send_true_and_exact_email():
    """(b) 3 qualifying wards gives would_send=True and the exact email text as before."""
    df_three = _make_df([
        (10, "Alpha", 2026, 7, 60, 20.0),
        (11, "Beta", 2026, 7, 50, 20.0),
        (12, "Gamma", 2026, 7, 45, 20.0),
    ])
    builder = AlertContentBuilder()
    res = builder.compute_jump_alert(year=2026, month=7, df_all=df_three, min_wards_for_email=3, test_mode=True)
    assert res["total_qualifying"] == 3
    assert res["would_send"] is True
    exp_subj, exp_body, _, _ = format_short_alert_email(
        year=2026,
        month=7,
        listed_wards=res["listed_wards"],
        total_qualifying=3,
        test_mode=True,
        total_wards=3,
    )
    assert res["subject"] == exp_subj
    assert res["body"] == exp_body
    assert res["body"].startswith(TEST_ONLY_NOTICE_LINE)
    assert SHORT_ALERT_ADVISORY_LINE in res["body"]


def test_city_wide_message_unchanged_with_min_wards():
    """(c) City-wide (>=40) message keeps exact format and still sends under min_wards=3."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20.0) as client:
        r = client.get("/api/alerts/preview", params={"year": 2026, "month": 3})
        assert r.status_code == 200
        data = r.json()
        assert data["would_send"] is True
        assert data["min_wards_for_email"] == 3
        sa = data["short_alert"]
        assert sa["city_wide_rise"] is True
        assert sa["total_qualifying"] == 61
        assert "(city-wide rise)" in sa["body"]
        assert len(sa["body"]) <= MAX_SHORT_EMAIL_CHARS
        assert len(sa["body"].splitlines()) <= MAX_SHORT_EMAIL_LINES


def test_silent_month_ward_allowed_next_month_while_emailed_month_excluded():
    """(d) A ward qualifying in a silent month (<3) can be listed next month; a ward from an emailed month is excluded."""
    rows = [
        # Month 1 (silent: Q=2 < 3): Ward 10 (+40) and Ward 11 (+25) qualify -> no email sent
        (10, "Alpha", 2026, 1, 60, 20.0),
        (11, "Beta", 2026, 1, 40, 15.0),
        # Month 2 (emailed: Q=3 >= 3): Ward 10 (+50), Ward 12 (+35), Ward 13 (+30) all qualify because M1 was silent!
        (10, "Alpha", 2026, 2, 80, 30.0),
        (12, "Gamma", 2026, 2, 55, 20.0),
        (13, "Delta", 2026, 2, 50, 20.0),
        # Month 3: Ward 10 (+60) and Ward 14 (+25) qualify -> Ward 10 WAS emailed in M2, so must be excluded in M3!
        (10, "Alpha", 2026, 3, 90, 30.0),
        (14, "Epsilon", 2026, 3, 45, 20.0),
    ]
    df = _make_df(rows)
    builder = AlertContentBuilder()

    m1 = builder.compute_jump_alert(year=2026, month=1, df_all=df, min_wards_for_email=3)
    assert m1["would_send"] is False
    assert [w["ward_id"] for w in m1["listed_wards"]] == [10, 11]

    m2 = builder.compute_jump_alert(year=2026, month=2, df_all=df, min_wards_for_email=3)
    assert m2["would_send"] is True
    assert [w["ward_id"] for w in m2["listed_wards"]] == [10, 12, 13]

    m3 = builder.compute_jump_alert(year=2026, month=3, df_all=df, min_wards_for_email=3)
    assert [w["ward_id"] for w in m3["listed_wards"]] == [14]
    assert 10 not in [w["ward_id"] for w in m3["listed_wards"]]

    # Also verify sent_email_ward_ids_by_period override forces exclusion even when Q < min_wards in M1
    m2_if_sent = builder.compute_jump_alert(
        year=2026,
        month=2,
        df_all=df,
        min_wards_for_email=3,
        sent_email_ward_ids_by_period={(2026, 1): {10, 11}},
    )
    assert 10 not in [w["ward_id"] for w in m2_if_sent["listed_wards"]]


def test_min_wards_setting_override_to_one(monkeypatch):
    """(e) Changing ALERT_MIN_WARDS_FOR_EMAIL to 1 restores prior sending behavior on a 2-ward month."""
    monkeypatch.setattr(settings, "ALERT_MIN_WARDS_FOR_EMAIL", 1)
    df_two = _make_df([
        (10, "Alpha", 2026, 7, 60, 20.0),
        (11, "Beta", 2026, 7, 50, 20.0),
    ])
    builder = AlertContentBuilder()
    res = builder.compute_jump_alert(year=2026, month=7, df_all=df_two, test_mode=True)
    assert res["min_wards_for_email"] == 1
    assert res["would_send"] is True
    assert res["subject"] == "[TEST] WasteScope alert: 2 wards, Jul 2026"
    assert "Complaints jumped this month:" in res["body"]


def test_sending_off_and_allowlist_guard_no_network():
    """(f) Sending stays OFF by default and allowlist + gov.in/nic.in + below-min guards never call SMTP."""
    from app.core.config import Settings
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False
    assert default_settings.ALERT_MIN_WARDS_FOR_EMAIL == 3

    dispatcher = AlertDispatcher()
    below_min_digest = {
        "alert_reference": "WS-ADV-202607-MIN-TEST",
        "reporting_period": "2026-07",
        "recipient": "team@wastescope.test",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": {
            "alert_summary": {
                "has_alert": True,
                "would_send": False,
                "min_wards_for_email": 3,
                "total_qualifying": 1,
                "listed_wards": [{"ward_id": 50, "ward_name": "Benniganahalli", "jump_rounded": 938}],
            }
        },
    }
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(DispatchDisabledError):
            dispatcher.dispatch(dict(below_min_digest), override_enabled=False)
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(
                dict(below_min_digest, recipient="official@bbmp.gov.in"),
                override_enabled=True,
                override_allowlist="official@bbmp.gov.in",
            )
        with pytest.raises(NoAlertError):
            dispatcher.dispatch(
                dict(below_min_digest),
                override_enabled=True,
                override_allowlist="team@wastescope.test",
            )
        mock_smtp.assert_not_called()


def test_2026_07_and_2025_08_fixtures_still_match_except_new_fields():
    """(g) Saved 2026-07 and 2025-08 fixtures still match watch-list, qualifying count, and ward IDs."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20.0) as client:
        # 2026-07: below threshold (Q=1 < 3)
        exp_07 = json.loads((FIXTURES_DIR / "baseline_alerts_2026_07.json").read_text(encoding="utf-8-sig"))
        act_07 = client.get("/api/alerts/preview", params={"year": 2026, "month": 7}).json()
        assert act_07["would_send"] is False
        assert act_07["min_wards_for_email"] == 3
        assert act_07["short_preview_text"] == "No email: 1 ward(s) jumped, below the minimum of 3."
        assert [w["legacy_ward_id"] for w in act_07["full_digest"]["flagged_wards"]] == [
            w["legacy_ward_id"] for w in exp_07["full_digest"]["flagged_wards"]
        ]
        assert act_07["short_alert"]["total_qualifying"] == exp_07["short_alert"]["total_qualifying"] == 1
        assert [w["ward_id"] for w in act_07["short_alert"]["listed_wards"]] == [
            w["ward_id"] for w in exp_07["short_alert"]["listed_wards"]
        ]

        # 2025-08: meets threshold (Q=34 >= 3), still sends
        exp_08 = json.loads((FIXTURES_DIR / "baseline_alerts_2025_08.json").read_text(encoding="utf-8-sig"))
        act_08 = client.get("/api/alerts/preview", params={"year": 2025, "month": 8}).json()
        assert act_08["would_send"] is True
        assert act_08["min_wards_for_email"] == 3
        assert [w["legacy_ward_id"] for w in act_08["full_digest"]["flagged_wards"]] == [
            w["legacy_ward_id"] for w in exp_08["full_digest"]["flagged_wards"]
        ]
        assert act_08["short_alert"]["total_qualifying"] == exp_08["short_alert"]["total_qualifying"] == 34
        exp_08_ids = [w["ward_id"] for w in exp_08["short_alert"]["listed_wards"]]
        act_08_listed = [w["ward_id"] for w in act_08["short_alert"]["listed_wards"]]
        assert act_08_listed == exp_08_ids[:len(act_08_listed)]
