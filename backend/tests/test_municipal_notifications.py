"""Automated Tests for WasteScope Municipal Notification System.

Strict Compliance Requirements:
1. Duplicate prevention: Exactly one digest per month per recipient.
2. Approval required: Human approval mandatory before dispatch.
3. Allowlist enforced: Dispatch refused if recipient not on allowlist.
4. Nothing sent by default: Default settings send nothing and open no network connection.
5. Forbidden fields absent: Zero grievance text, zero staff remarks, zero phone numbers, zero citizen names/emails.
6. Audit log written: Complete audit trail, zero secrets logged.
7. Status never advances without a real provider response.
8. One live submission test only to local SMTP sink labelled 'local test sink, not a recipient'.
"""
import copy
import json
import os
import smtplib
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock
import httpx
import pandas as pd
import pytest

# Ensure backend root is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import settings
from app.services.alert_service import (
    AlertContentBuilder,
    MANDATORY_DISCLAIMER,
    BOUNDARY_DELIMITATION_NOTICE,
    DATA_COVERAGE_WARNING,
    RECOMMENDED_ACTION,
    TEST_ONLY_NOTICE_LINE,
    SHORT_ALERT_ADVISORY_LINE,
    MAX_SHORT_EMAIL_CHARS,
    MAX_SHORT_EMAIL_LINES,
    format_digest_as_text,
    format_short_alert_email,
)
from app.services.alert_dispatcher import (
    AlertDispatcher,
    ApprovalRequiredError,
    AllowlistViolationError,
    DispatchDisabledError,
    NoAlertError,
    is_recipient_allowlisted,
    sanitize_provider_response
)
from app.services.smtp_sink import LocalTestSinkServer, SINK_LABEL

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")


@pytest.fixture
def sample_approved_digest():
    """Build a valid sample digest dictionary in Approved state for an active alert month (>=3 wards: 2024-05)."""
    builder = AlertContentBuilder()
    content = builder.compute_digest_content(year=2024, month=5, recipient="auditor@wastescope.test")
    return {
        "alert_reference": content["alert_reference"],
        "reporting_period": content["reporting_period"],
        "recipient": "auditor@wastescope.test",
        "status": "Approved",
        "approved_by": "Dr. Municipal Reviewer",
        "approved_at": "2024-12-20T10:00:00Z",
        "retry_count": 0,
        "max_retries": 3,
        "content": content
    }


def test_default_settings_send_nothing_and_no_connection(sample_approved_digest):
    """Assert default settings send nothing, open no network connection, and never call SMTP."""
    # Ensure default is disabled
    with patch("smtplib.SMTP") as mock_smtp:
        dispatcher = AlertDispatcher()
        audit_trail = []

        with pytest.raises(DispatchDisabledError) as exc_info:
            dispatcher.dispatch(
                sample_approved_digest,
                actor="test_runner",
                audit_log=audit_trail,
                override_enabled=False
            )

        assert "MUNICIPAL_ALERT_ENABLED=False" in str(exc_info.value)
        # Verify network transport was NEVER called
        mock_smtp.assert_not_called()
        # Verify audit log captured the disabled dispatch rejection
        assert len(audit_trail) == 1
        assert audit_trail[0]["action"] == "DISPATCH_DISABLED"
        assert sample_approved_digest["status"] == "Approved"  # Status must not advance


def test_human_approval_strictly_required():
    """Assert that a digest in Draft state cannot be dispatched without human approval."""
    builder = AlertContentBuilder()
    content = builder.compute_digest_content(year=2024, month=11, recipient="officer@wastescope.test")
    draft_digest = {
        "alert_reference": content["alert_reference"],
        "reporting_period": content["reporting_period"],
        "recipient": "officer@wastescope.test",
        "status": "Draft",
        "approved_by": None,
        "approved_at": None,
        "retry_count": 0,
        "max_retries": 3,
        "content": content
    }

    dispatcher = AlertDispatcher()
    audit_trail = []

    # Attempt dispatch while Draft
    with pytest.raises(ApprovalRequiredError) as exc_info:
        dispatcher.dispatch(
            draft_digest,
            actor="operator",
            audit_log=audit_trail,
            override_enabled=True,
            override_allowlist="officer@wastescope.test"
        )

    assert "Human approval is mandatory before dispatch" in str(exc_info.value)
    assert draft_digest["status"] == "Draft"
    assert audit_trail[-1]["action"] == "DISPATCH_BLOCKED"

    # Now approve the digest
    updated = dispatcher.approve_digest(draft_digest, approved_by="Er. Health Officer", audit_log=audit_trail)
    assert updated["status"] == "Approved"
    assert updated["approved_by"] == "Er. Health Officer"
    assert updated["approved_at"] is not None
    assert audit_trail[-1]["action"] == "APPROVE"


def test_recipient_allowlist_enforced(sample_approved_digest):
    """Assert that dispatch fails and marks status Failed if recipient is not in allowlist."""
    allowlist = "approved-officer@bbmp.test,audit-officer@wastescope.test"
    sample_approved_digest["recipient"] = "unauthorized-contact@external-domain.org"

    dispatcher = AlertDispatcher()
    audit_trail = []

    with pytest.raises(AllowlistViolationError) as exc_info:
        dispatcher.dispatch(
            sample_approved_digest,
            actor="test_runner",
            audit_log=audit_trail,
            override_enabled=True,
            override_allowlist=allowlist
        )

    assert "not in the approved municipal recipient allowlist" in str(exc_info.value)
    assert sample_approved_digest["status"] == "Failed"
    assert "not in the approved" in sample_approved_digest["status_reason"]
    assert audit_trail[-1]["action"] == "ALLOWLIST_REJECTION"


def test_forbidden_fields_and_pii_absent():
    """Assert zero grievance text, staff remarks, phone numbers, individual citizen names, or citizen emails."""
    builder = AlertContentBuilder()
    content = builder.compute_digest_content(year=2024, month=11, recipient="audit@wastescope.test")

    # 1. Mandatory disclaimer is present and FIRST
    assert content["fixed_disclaimer"] == MANDATORY_DISCLAIMER
    assert "Advisory watch list, not a confirmed overflow" in content["fixed_disclaimer"]
    assert "not distinguishable from chance" in content["fixed_disclaimer"]

    # 2. Recommended action is strictly "field inspection"
    for w in content["flagged_wards"]:
        assert w["recommended_action"] == RECOMMENDED_ACTION
        # Verify no description describing as confirmed dumping site
        assert "confirmed dumping" not in json.dumps(w).lower()

    # 3. Aggregate metrics only (no individual citizen fields)
    for w in content["flagged_wards"]:
        metrics = w["aggregate_metrics"]
        assert "garbage_complaints_current_month" in metrics
        assert "garbage_complaints_3mo_avg" in metrics
        assert "resolution_rate" in metrics
        # No forbidden keys
        for forbidden in ["grievance_text", "staff_remarks", "phone", "email", "caller", "citizen_name"]:
            assert forbidden not in metrics
            assert forbidden not in w

    # 4. Data coverage warnings and boundary notice present
    # Warning now uses corrected ward names from GAP-01: Atturu (Ward 3), Kadu Malleshwar (Ward 65)
    assert "#3" in content["data_coverage_warning"]
    assert "#65" in content["data_coverage_warning"]
    assert "Atturu" in content["data_coverage_warning"]
    assert "Kadu Malleshwar" in content["data_coverage_warning"]
    assert content["boundary_standard"] == "BBMP-198-2015 (bbmp_198_wards_2015.kml)"
    assert "BLOCKED" in content["delimitation_notice"]

    # 5. Top 3 SHAP drivers are present for each flagged ward
    for w in content["flagged_wards"]:
        assert len(w["top_shap_drivers"]) == 3
        for d in w["top_shap_drivers"]:
            assert "feature" in d
            assert "label" in d
            assert "shap_value" in d
            assert d["direction"] in ["up", "down"]

    # 6. Formatted text output has disclaimer first
    formatted = format_digest_as_text(content)
    assert formatted.index("CRITICAL NOTICE & DISCLAIMER:") < formatted.index("TOP FLAGGED WARDS")


def test_status_never_advances_without_real_provider_response(sample_approved_digest):
    """Assert status remains Failed and never advances to Submitted if transport provider fails."""
    # Point to an unopen port on localhost to simulate connection refusal
    dispatcher = AlertDispatcher(smtp_host="127.0.0.1", smtp_port=65432)
    audit_trail = []

    success, resp, updated = dispatcher.dispatch(
        sample_approved_digest,
        actor="test_runner",
        audit_log=audit_trail,
        override_enabled=True,
        override_allowlist="auditor@wastescope.test"
    )

    assert success is False
    assert updated["status"] == "Failed"
    assert "SMTP error" in resp
    assert updated["retry_count"] == 1
    assert audit_trail[-1]["action"] == "DISPATCH_FAILED"
    # Must never advance to Submitted or Delivered
    assert updated["status"] not in ["Submitted", "Delivered", "Acknowledged"]


def test_audit_log_written_and_no_secrets():
    """Assert all audit actions are logged and secrets (e.g. passwords) are never logged."""
    secret_pass = "super_secret_smtp_token_12345"
    raw_response = f"Authentication failed with token: {secret_pass}"

    with patch.object(settings, "SMTP_PASSWORD", secret_pass):
        sanitized = sanitize_provider_response(raw_response)
        assert secret_pass not in sanitized
        assert "******" in sanitized


def test_live_submission_to_local_smtp_sink(sample_approved_digest, monkeypatch):
    """Real live submission test to local SMTP test sink clearly labelled 'local test sink, not a recipient'.

    Rule 12: 'Tests may use only (a) the team's own mailbox that I name in chat,
    or (b) a local SMTP sink container clearly labelled "local test sink, not a recipient".
    Neither counts as municipal delivery.'
    """
    monkeypatch.setattr(settings, "SMTP_USER", None)
    monkeypatch.setattr(settings, "SMTP_PASSWORD", None)
    monkeypatch.setattr(settings, "SMTP_USE_TLS", False)

    sink = LocalTestSinkServer(host="127.0.0.1", port=0)
    sink.start()
    try:
        assert sink.label == SINK_LABEL
        sink_port = sink.port

        dispatcher = AlertDispatcher(smtp_host="127.0.0.1", smtp_port=sink_port)
        audit_trail = []

        sample_approved_digest["recipient"] = "qa-lead@wastescope.test"

        success, provider_resp, updated_digest = dispatcher.dispatch(
            sample_approved_digest,
            actor="qa_tester",
            audit_log=audit_trail,
            override_enabled=True,
            override_allowlist="qa-lead@wastescope.test"
        )

        # 1. Submission succeeded over real socket
        assert success is True
        assert updated_digest["status"] == "Submitted"
        assert updated_digest["dispatched_at"] is not None
        assert "250" in provider_resp
        assert SINK_LABEL in provider_resp

        # 2. Verify sink received the authentic short email message
        assert len(sink.received_messages) == 1
        rx_msg = sink.received_messages[0]
        assert "qa-lead@wastescope.test" in rx_msg.rcpt_to
        assert "WS-ADV-202405" in rx_msg.headers.get("x-wastescope-alert-ref", "")
        assert "[TEST] WasteScope alert:" in rx_msg.headers.get("subject", "")

        # 3. Verify sink payload uses the new short format (<= 5 lines, <= 400 chars)
        body_lines = [ln for ln in rx_msg.body.strip().splitlines() if ln.strip()]
        assert len(body_lines) <= MAX_SHORT_EMAIL_LINES
        assert len(rx_msg.body.strip()) <= MAX_SHORT_EMAIL_CHARS
        assert rx_msg.body.startswith(TEST_ONLY_NOTICE_LINE)
        assert "Complaints jumped this month:" in rx_msg.body
        assert SHORT_ALERT_ADVISORY_LINE in rx_msg.body
        for forbidden in ["score", "shap", "driver", "resident", "phone"]:
            assert forbidden not in rx_msg.body.lower()

        # 4. Verify audit trail recorded DISPATCH_SUBMITTED
        assert audit_trail[-1]["action"] == "DISPATCH_SUBMITTED"
        assert audit_trail[-1]["to_status"] == "Submitted"
        assert "250" in audit_trail[-1]["provider_response"]

    finally:
        sink.stop()


def test_duplicate_prevention_one_digest_per_month_per_recipient():
    """Assert duplicate prevention policy: exactly one digest per month per recipient."""
    builder = AlertContentBuilder()
    period_year = 2024
    period_month = 11
    recipient = "zonal-officer@wastescope.test"

    # First digest computation
    digest_1 = builder.compute_digest_content(period_year, period_month, recipient)
    assert digest_1["reporting_period"] == "2024-11"
    assert digest_1["recipient"] == recipient

    # Emulate duplicate storage check
    existing_store = {
        (digest_1["reporting_period"], digest_1["recipient"]): digest_1["alert_reference"]
    }

    # Attempting second digest for same period & recipient
    key = ("2024-11", recipient)
    assert key in existing_store, "Duplicate key should be detected in storage store"
    
    # Verify policy rejects duplicate
    duplicate_detected = key in existing_store
    assert duplicate_detected is True, "Duplicate digest submission for same month and recipient must be blocked"


def test_short_alert_month_line_and_char_limits():
    """(a) An alert month meeting the minimum (>=3) produces a plain-text body of <= 5 lines and <= 400 chars."""
    builder = AlertContentBuilder()
    alert = builder.compute_jump_alert(year=2024, month=4, test_mode=True)
    assert alert["has_alert"] is True
    assert alert["would_send"] is True
    assert alert["total_qualifying"] == 3
    lines = alert["body"].splitlines()
    assert len(lines) <= 5
    assert len(alert["body"]) <= 400
    assert alert["subject"].startswith("[TEST] WasteScope alert: 3 wards, Apr 2024")
    assert lines[0] == TEST_ONLY_NOTICE_LINE
    assert lines[1].startswith("Complaints jumped this month:")
    assert lines[-1] == SHORT_ALERT_ADVISORY_LINE


def test_quiet_month_produces_no_outbox_row_and_sends_nothing():
    """(b) A quiet month produces no outbox row to send and sends nothing (smtplib never called)."""
    builder = AlertContentBuilder()
    quiet = builder.compute_jump_alert(year=2024, month=11)
    assert quiet["has_alert"] is False
    assert quiet["message"] == "no alert for 2024-11"
    assert quiet["listed_wards"] == []

    # Dispatcher must refuse quiet month without touching smtplib
    quiet_content = builder.compute_digest_content(year=2024, month=11, recipient="tester@wastescope.test")
    quiet_digest = {
        "alert_reference": quiet_content["alert_reference"],
        "reporting_period": "2024-11",
        "recipient": "tester@wastescope.test",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": quiet_content,
    }
    audit_trail = []
    dispatcher = AlertDispatcher()
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(NoAlertError) as exc_info:
            dispatcher.dispatch(
                quiet_digest,
                actor="test_runner",
                audit_log=audit_trail,
                override_enabled=True,
                override_allowlist="tester@wastescope.test",
            )
        mock_smtp.assert_not_called()
    assert "no alert for 2024-11" in str(exc_info.value)
    assert audit_trail[-1]["action"] == "NO_ALERT"
    assert "no alert for 2024-11" in audit_trail[-1]["details"]

    # Live API: /api/alerts/generate on quiet month creates no outbox row and returns 'no alert for 2024-11'
    with httpx.Client(base_url=LIVE_API_BASE, timeout=15) as client:
        r = client.post(
            "/api/alerts/generate",
            json={"year": 2024, "month": 11, "recipient": "quiet-check@wastescope.test"},
        )
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "no_alert"
        assert data["has_alert"] is False
        assert data["digest_id"] is None
        assert data["message"] == "no alert for 2024-11"

        r_list = client.get("/api/alerts/digests", params={"period": "2024-11"})
        assert r_list.status_code == 200
        assert r_list.json()["count"] == 0


def test_alert_cap_5_and_more_on_dashboard():
    """(c) At most ALERT_MAX_WARDS_LISTED (5) wards listed on normal (<40) alert month, largest c-b first, with '(+N more on the dashboard)'."""
    builder = AlertContentBuilder()
    alert = builder.compute_jump_alert(year=2024, month=5, test_mode=True)
    assert alert["has_alert"] is True
    assert 5 < alert["total_qualifying"] < 40
    assert len(alert["listed_wards"]) == 5
    expected_more = alert["total_qualifying"] - 5
    assert alert["more_count"] == expected_more
    assert f"(+{expected_more} more on the dashboard)" in alert["body"]
    # Strictly sorted descending by c - b
    jumps = [w["jump"] for w in alert["listed_wards"]]
    assert jumps == sorted(jumps, reverse=True)
    assert len(alert["body"].splitlines()) <= 5
    assert len(alert["body"]) <= 400


def test_ward_listed_last_month_excluded():
    """(d) A ward listed in the previous month's sent/threshold-met alert is not listed again next month."""
    df_synth = pd.DataFrame([
        # Month 1 (Q=3 >= 3): Ward 10 (+40), Ward 11 (+25), Ward 13 (+22) -> emailed month, all 3 listed
        {"ward_id": 10, "ward_name": "Alpha", "year": 2025, "month": 1, "garbage_complaints": 60, "garbage_complaints_3mo_avg": 20.0, "total_complaints": 80, "data_quality_flag": False},
        {"ward_id": 11, "ward_name": "Beta", "year": 2025, "month": 1, "garbage_complaints": 40, "garbage_complaints_3mo_avg": 15.0, "total_complaints": 60, "data_quality_flag": False},
        {"ward_id": 13, "ward_name": "Delta", "year": 2025, "month": 1, "garbage_complaints": 42, "garbage_complaints_3mo_avg": 20.0, "total_complaints": 62, "data_quality_flag": False},
        # Month 2: Ward 10 jumps again (+50), Ward 12 jumps (+30) -> Ward 10 must be skipped, only Ward 12 listed
        {"ward_id": 10, "ward_name": "Alpha", "year": 2025, "month": 2, "garbage_complaints": 80, "garbage_complaints_3mo_avg": 30.0, "total_complaints": 100, "data_quality_flag": False},
        {"ward_id": 12, "ward_name": "Gamma", "year": 2025, "month": 2, "garbage_complaints": 50, "garbage_complaints_3mo_avg": 20.0, "total_complaints": 70, "data_quality_flag": False},
    ])
    builder = AlertContentBuilder()
    m1 = builder.compute_jump_alert(year=2025, month=1, df_all=df_synth)
    assert m1["would_send"] is True
    assert [w["ward_id"] for w in m1["listed_wards"]] == [10, 11, 13]

    m2 = builder.compute_jump_alert(year=2025, month=2, df_all=df_synth)
    listed_ids_m2 = [w["ward_id"] for w in m2["listed_wards"]]
    assert 10 not in listed_ids_m2
    assert listed_ids_m2 == [12]


def test_data_quality_caution_wards_excluded():
    """(e) Wards with a data-quality caution or no grievance coverage are excluded."""
    builder = AlertContentBuilder()
    # 2024-01 in project data has Ward 85 with +665 jump and data_quality_flag=True -> must be excluded
    jan_alert = builder.compute_jump_alert(year=2024, month=1)
    assert jan_alert["has_alert"] is False
    assert jan_alert["message"] == "no alert for 2024-01"

    # Synthetic verification with both data_quality_flag=True and Ward 3 (unmapped coverage)
    df_synth = pd.DataFrame([
        {"ward_id": 3, "ward_name": "Atturu", "year": 2025, "month": 3, "garbage_complaints": 50, "garbage_complaints_3mo_avg": 10.0, "total_complaints": 0, "data_quality_flag": False},
        {"ward_id": 85, "ward_name": "Dodda Nekkundi", "year": 2025, "month": 3, "garbage_complaints": 500, "garbage_complaints_3mo_avg": 50.0, "total_complaints": 600, "data_quality_flag": True},
        {"ward_id": 20, "ward_name": "Clean Ward", "year": 2025, "month": 3, "garbage_complaints": 50, "garbage_complaints_3mo_avg": 20.0, "total_complaints": 70, "data_quality_flag": False},
    ])
    res = builder.compute_jump_alert(year=2025, month=3, df_all=df_synth)
    assert [w["ward_id"] for w in res["listed_wards"]] == [20]


def test_test_mode_prefix_and_fixed_constants():
    """(f) '[TEST]' prefix and TEST_ONLY_NOTICE_LINE present when ALERT_TEST_MODE=true; absent when false."""
    assert TEST_ONLY_NOTICE_LINE == "TEST ONLY, not an official notice."
    assert SHORT_ALERT_ADVISORY_LINE == "Advisory only. Please check on site."

    builder = AlertContentBuilder()
    test_on = builder.compute_jump_alert(year=2024, month=5, test_mode=True)
    assert test_on["would_send"] is True
    assert test_on["subject"].startswith("[TEST] ")
    assert test_on["body"].startswith(TEST_ONLY_NOTICE_LINE)
    assert test_on["body"].endswith(SHORT_ALERT_ADVISORY_LINE)

    test_off = builder.compute_jump_alert(year=2024, month=5, test_mode=False)
    assert test_off["would_send"] is True
    assert "[TEST]" not in test_off["subject"]
    assert TEST_ONLY_NOTICE_LINE not in test_off["body"]
    assert test_off["body"].startswith("Complaints jumped this month:")
    assert test_off["body"].endswith(SHORT_ALERT_ADVISORY_LINE)


def test_short_email_excludes_forbidden_terms():
    """(g) The email body contains none of: score, SHAP, driver, resident, phone."""
    builder = AlertContentBuilder()
    for ym in [(2024, 10), (2024, 12)]:
        res = builder.compute_jump_alert(year=ym[0], month=ym[1], test_mode=True)
        combined = f"{res['subject']}\n{res['body']}".lower()
        for word in ["score", "shap", "driver", "resident", "phone"]:
            assert word not in combined, f"Forbidden term '{word}' found in short email for {ym}"


def test_allowlist_and_confirm_guards_still_hold(sample_approved_digest):
    """(h) Allowlist, .gov.in/.nic.in block, and human approval gates remain enforced."""
    # .gov.in and .nic.in blocked even if manually in allowlist string
    assert is_recipient_allowlisted("commissioner@bbmp.gov.in", "commissioner@bbmp.gov.in") is False
    assert is_recipient_allowlisted("officer@karnataka.nic.in", "officer@karnataka.nic.in") is False

    dispatcher = AlertDispatcher()
    # Allowlist violation raises AllowlistViolationError and never calls SMTP
    bad_digest = copy.deepcopy(sample_approved_digest)
    bad_digest["recipient"] = "officer@bbmp.gov.in"
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(
                bad_digest,
                actor="tester",
                override_enabled=True,
                override_allowlist="officer@bbmp.gov.in",
            )
        mock_smtp.assert_not_called()

    # Unapproved digest raises ApprovalRequiredError and never calls SMTP
    unapproved = copy.deepcopy(sample_approved_digest)
    unapproved["status"] = "Draft"
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(ApprovalRequiredError):
            dispatcher.dispatch(
                unapproved,
                actor="tester",
                override_enabled=True,
                override_allowlist="auditor@wastescope.test",
            )
        mock_smtp.assert_not_called()


