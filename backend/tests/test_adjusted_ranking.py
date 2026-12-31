"""Tests for 2011-census-adjusted complaint ranking, census loader, and stability."""
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

from app.core.config import Settings
from app.scripts.load_census_2011 import (
    load_census_2011_from_text_async,
    parse_census_csv_text,
)
from app.services.adjusted_ranking_service import (
    ADJUSTED_RANKING_NOTE,
    compute_adjusted_ranking,
)
from app.services.alert_dispatcher import AlertDispatcher, AllowlistViolationError, DispatchDisabledError

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")
TEST_DB_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://wastescope:wastescope@db:5432/wastescope")


def _df_from_totals(totals: dict, flagged_ids: set = None) -> pd.DataFrame:
    flagged_ids = flagged_ids or set()
    rows = []
    for wid, total in totals.items():
        rows.append({
            "ward_id": wid,
            "year": 2026,
            "month": 7,
            "garbage_complaints": total,
            "data_quality_flag": wid in flagged_ids,
        })
    return pd.DataFrame(rows)


def test_rate_calculation_with_census_population():
    """(a) Rate = 1000 * raw / population_2011 on hand-made wards with known census population."""
    wards = [
        {"ward_id": 1, "ward_name": "W1", "population_2011": 10000},  # raw 100 -> 10.0
        {"ward_id": 2, "ward_name": "W2", "population_2011": 20000},  # raw 400 -> 20.0
        {"ward_id": 3, "ward_name": "W3", "population_2011": 5000},   # raw 200 -> 40.0
        {"ward_id": 4, "ward_name": "W4", "population_2011": 8000},   # raw 40 -> 5.0
    ]
    df = _df_from_totals({1: 100, 2: 400, 3: 200, 4: 40})
    res = compute_adjusted_ranking(wards, df, target_month_str="2026-07")

    assert res["eligible_count"] == 4
    by_id = {w["ward_id"]: w for w in res["wards"]}
    assert by_id[1]["population_2011"] == 10000
    assert by_id[1]["rate_per_1000"] == pytest.approx(10.0)
    assert by_id[2]["rate_per_1000"] == pytest.approx(20.0)
    assert by_id[3]["rate_per_1000"] == pytest.approx(40.0)
    assert by_id[4]["rate_per_1000"] == pytest.approx(5.0)
    assert by_id[3]["adjusted_rank"] == 1
    assert by_id[2]["adjusted_rank"] == 2
    assert by_id[1]["adjusted_rank"] == 3
    assert by_id[4]["adjusted_rank"] == 4


def test_exclusions_and_reasons():
    """Exclusions for population < 5000, raw < 30, data_quality_flag, and missing population."""
    wards = [
        {"ward_id": 1, "ward_name": "Elig", "population_2011": 10000},
        {"ward_id": 2, "ward_name": "SmallPop", "population_2011": 4999},
        {"ward_id": 3, "ward_name": "LowRaw", "population_2011": 10000},
        {"ward_id": 4, "ward_name": "Flagged", "population_2011": 10000},
        {"ward_id": 5, "ward_name": "NoPop", "population_2011": None},
    ]
    df = _df_from_totals({1: 100, 2: 100, 3: 29, 4: 100, 5: 100}, flagged_ids={4})
    res = compute_adjusted_ranking(wards, df, target_month_str="2026-07")

    assert res["eligible_count"] == 1
    assert res["excluded_count"] == 4
    assert res["excluded_by_reason"] == {
        "population too small": 1,
        "too few complaints": 1,
        "flagged": 1,
        "missing population": 1,
    }
    by_id = {w["ward_id"]: w for w in res["wards"]}
    assert by_id[1]["eligible"] is True and by_id[1]["adjusted_rank"] == 1
    assert by_id[2]["exclusion_reason"] == "population too small" and by_id[2]["adjusted_rank"] is None
    assert by_id[3]["exclusion_reason"] == "too few complaints" and by_id[3]["adjusted_rank"] is None
    assert by_id[4]["exclusion_reason"] == "flagged" and by_id[4]["adjusted_rank"] is None
    assert by_id[5]["exclusion_reason"] == "missing population" and by_id[5]["adjusted_rank"] is None


def test_ties_get_average_ranks():
    """Ties in raw counts or census rates receive average ranks."""
    wards = [
        {"ward_id": 1, "ward_name": "A", "population_2011": 10000},
        {"ward_id": 2, "ward_name": "B", "population_2011": 10000},
        {"ward_id": 3, "ward_name": "C", "population_2011": 5000},
        {"ward_id": 4, "ward_name": "D", "population_2011": 20000},
    ]
    df = _df_from_totals({1: 100, 2: 100, 3: 100, 4: 100})
    res = compute_adjusted_ranking(wards, df)
    by_id = {w["ward_id"]: w for w in res["wards"]}

    for wid in (1, 2, 3, 4):
        assert by_id[wid]["raw_rank"] == pytest.approx(2.5)
    assert by_id[3]["adjusted_rank"] == 1
    assert by_id[1]["adjusted_rank"] == pytest.approx(2.5)
    assert by_id[2]["adjusted_rank"] == pytest.approx(2.5)
    assert by_id[4]["adjusted_rank"] == 4


def test_census_parser_ignores_total_row():
    """(c) CSV parser ignores the blank/Total summary row."""
    sample_csv = (
        'Ward_No,Ward Name,Population (2011),Area (sq km)\n'
        '1,Kempegowda Ward,34783,10.9\n'
        '2,Chowdeswari Ward,36602,6.5\n'
        ',Total,"84,43,675",709.49\n'
    )
    recs = parse_census_csv_text(sample_csv)
    assert len(recs) == 2
    assert [r["ward_no"] for r in recs] == [1, 2]
    assert sum(r["population_2011"] for r in recs) == 34783 + 36602


@pytest.mark.asyncio
async def test_census_loader_idempotent_two_runs():
    """(b) Running the census loader twice still yields 198 rows and 8,443,675 population sum."""
    eng = create_async_engine(TEST_DB_URL, echo=False)
    try:
        async with eng.connect() as conn:
            rows = (await conn.execute(text(
                "SELECT ward_no, population_2011, area_sqkm FROM ward_census_2011 ORDER BY ward_no ASC"
            ))).fetchall()
    finally:
        await eng.dispose()

    assert len(rows) == 198
    csv_lines = ["Ward_No,Ward Name,Population (2011),Area (sq km)"]
    for wno, pop, area in rows:
        csv_lines.append(f"{wno},Ward {wno},{pop},{area if area is not None else ''}")
    csv_lines.append(',Total,"84,43,675",709.49')
    csv_text = "\n".join(csv_lines) + "\n"

    r1 = await load_census_2011_from_text_async(csv_text, database_url=TEST_DB_URL)
    r2 = await load_census_2011_from_text_async(csv_text, database_url=TEST_DB_URL)
    assert r1["row_count"] == 198 and r2["row_count"] == 198
    assert r1["population_sum"] == 8443675 and r2["population_sum"] == 8443675


def test_real_data_eligible_plus_excluded_equals_198():
    """(d) On real 2026-07 data with census denominator, eligible + excluded = 198."""
    r = httpx.get(f"{LIVE_API_BASE}/api/wards/adjusted-ranking?month=2026-07", timeout=30.0)
    assert r.status_code == 200
    data = r.json()

    assert data["total_wards"] == 198
    assert len(data["wards"]) == 198
    assert data["eligible_count"] + data["excluded_count"] == 198
    assert data["eligible_count"] == 196
    assert data["excluded_by_reason"]["population too small"] == 0
    assert data["excluded_by_reason"]["too few complaints"] == 2
    assert sum(data["excluded_by_reason"].values()) == data["excluded_count"]
    assert data["note"] == ADJUSTED_RANKING_NOTE
    assert "population_2011" in data["wards"][0]


def test_rank_changes_sum_to_zero():
    """Rank changes across eligible wards sum to zero (hand-made and live 2026-07)."""
    wards = [
        {"ward_id": i, "ward_name": f"W{i}", "population_2011": 5000 * i}
        for i in range(1, 7)
    ]
    df = _df_from_totals({1: 50, 2: 50, 3: 120, 4: 80, 5: 300, 6: 90})
    res = compute_adjusted_ranking(wards, df)
    changes = [w["rank_change"] for w in res["wards"] if w["eligible"]]
    assert sum(changes) == pytest.approx(0.0, abs=1e-6)

    r = httpx.get(f"{LIVE_API_BASE}/api/wards/adjusted-ranking?month=2026-07", timeout=30.0)
    assert r.status_code == 200
    live_changes = [w["rank_change"] for w in r.json()["wards"] if w["eligible"]]
    assert sum(live_changes) == pytest.approx(0.0, abs=1e-5)


def test_deterministic_output():
    """Identical inputs produce identical outputs twice."""
    wards = [
        {"ward_id": i, "ward_name": f"W{i}", "population_2011": 7000 * i}
        for i in range(1, 5)
    ]
    df = _df_from_totals({1: 45, 2: 90, 3: 20, 4: 150})
    r1 = compute_adjusted_ranking(wards, df, target_month_str="2026-07")
    r2 = compute_adjusted_ranking(wards, df, target_month_str="2026-07")
    assert r1 == r2


def _normalize_dynamic_alert_fields(payload: dict) -> dict:
    """Normalize per-request random alert_reference and generated_at timestamp."""
    out = json.loads(json.dumps(payload))
    if "full_digest" in out and isinstance(out["full_digest"], dict):
        fd = out["full_digest"]
        ref = fd.get("alert_reference")
        ts = fd.get("generated_at")
        if ref:
            assert ref.startswith("WS-ADV-202607-")
            fd["alert_reference"] = "<ALERT_REF>"
            if isinstance(out.get("preview_text"), str):
                out["preview_text"] = out["preview_text"].replace(ref, "<ALERT_REF>")
        if ts:
            fd["generated_at"] = "<GENERATED_AT>"
            if isinstance(out.get("preview_text"), str):
                out["preview_text"] = out["preview_text"].replace(ts, "<GENERATED_AT>")
    return out


def test_existing_endpoints_unchanged_for_2026_07():
    """(e) Profile and cluster JSON, plus alert watch-list/listed ward IDs, remain unchanged for 2026-07."""
    cases = [
        (f"{LIVE_API_BASE}/api/alerts/preview?year=2026&month=7", FIXTURES_DIR / "baseline_alerts_2026_07.json", True),
        (f"{LIVE_API_BASE}/api/wards/profile?month=2026-07", FIXTURES_DIR / "baseline_profile_2026_07.json", False),
        (f"{LIVE_API_BASE}/api/wards/clusters?month=2026-07", FIXTURES_DIR / "baseline_clusters_2026_07.json", False),
    ]
    for url, fixture_path, is_alert in cases:
        expected = json.loads(fixture_path.read_text(encoding="utf-8-sig"))
        resp = httpx.get(url, timeout=30.0)
        assert resp.status_code == 200
        actual = resp.json()
        if is_alert:
            norm_act = _normalize_dynamic_alert_fields(actual)
            norm_exp = _normalize_dynamic_alert_fields(expected)
            assert norm_act["preview_text"] == norm_exp["preview_text"]
            assert [
                w["legacy_ward_id"] for w in norm_act["full_digest"]["flagged_wards"]
            ] == [
                w["legacy_ward_id"] for w in norm_exp["full_digest"]["flagged_wards"]
            ]
            assert norm_act["short_alert"]["total_qualifying"] == norm_exp["short_alert"]["total_qualifying"]
            assert [
                w["ward_id"] for w in norm_act["short_alert"]["listed_wards"]
            ] == [
                w["ward_id"] for w in norm_exp["short_alert"]["listed_wards"]
            ]
        else:
            assert actual == expected


def test_sending_off_by_default_and_allowlist_guard_adjusted_suite():
    """Sending stays OFF by default and allowlist + .gov.in guard holds."""
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False

    dispatcher = AlertDispatcher()
    digest = {
        "alert_reference": "WS-ADV-202607-ADJ-TEST",
        "reporting_period": "2026-07",
        "recipient": "team-test@example.org",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": {
            "alert_summary": {
                "has_alert": True,
                "total_qualifying": 1,
                "listed_wards": [{"ward_id": 1, "ward_name": "Kempegowda Ward", "jump_rounded": 25}],
            }
        },
    }
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(DispatchDisabledError):
            dispatcher.dispatch(dict(digest), override_enabled=False)
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(dict(digest, recipient="official@bbmp.gov.in"), override_enabled=True, override_allowlist="official@bbmp.gov.in")
        mock_smtp.assert_not_called()
