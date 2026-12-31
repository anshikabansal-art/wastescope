"""Tests for extension months (2025-01..2026-07), NULL weather guards, and sub-category alert breakdowns."""
import asyncio
import csv
import os
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import Settings
from app.scripts.load_ward_months import load_ward_months_async
from app.services.alert_dispatcher import AlertDispatcher, AllowlistViolationError, DispatchDisabledError
from app.services.alert_service import MAX_SHORT_EMAIL_CHARS, MAX_SHORT_EMAIL_LINES

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")
DB_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://wastescope:wastescope@db:5432/wastescope")


def _query_db(sql: str):
    async def _run():
        eng = create_async_engine(DB_URL, echo=False)
        try:
            async with eng.connect() as conn:
                res = await conn.execute(text(sql))
                return res.fetchall()
        finally:
            await eng.dispose()

    return asyncio.run(_run())


def test_loader_idempotent_and_refuses_2023_2024_changes(tmp_path):
    """(a) Loader is idempotent on 2025+ rows and refuses to modify 2023 or 2024 rows."""
    before_2024 = _query_db(
        "SELECT total_complaints, garbage_complaints FROM ward_monthly_features WHERE ward_id=1 AND year=2024 AND month=12"
    )
    assert len(before_2024) == 1
    orig_tot_24, orig_garb_24 = before_2024[0]

    before_2025 = _query_db(
        "SELECT total_complaints, garbage_complaints, resolution_rate, garbage_complaints_prev_month, "
        "garbage_complaints_3mo_avg, population_density, road_density_km_per_km2, "
        "commercial_poi_density_per_km2, waste_facility_density_per_km2, ndvi_mean, ndbi_mean, "
        "garbage_complaints_next_month, is_blackspot_next_month_v2 "
        "FROM ward_monthly_features WHERE ward_id=1 AND year=2025 AND month=1"
    )
    assert len(before_2025) == 1
    row25 = before_2025[0]

    csv_file = tmp_path / "test_loader.csv"
    headers = [
        "ward_id", "ward_name", "year", "month", "total_complaints", "garbage_complaints",
        "resolution_rate", "garbage_complaints_prev_month", "garbage_complaints_3mo_avg",
        "monthly_rainfall_mm", "monthly_avg_temp_c", "population_density",
        "road_density_km_per_km2", "commercial_poi_density_per_km2", "waste_facility_density_per_km2",
        "ndvi_mean", "ndbi_mean", "garbage_complaints_next_month", "is_blackspot_next_month",
        "is_blackspot_next_month_v2", "momentum_pct", "backlog_trend",
        "data_quality_flag", "data_quality_note",
    ]
    with open(csv_file, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        # Attempt to overwrite a 2024 row -> must be rejected
        w.writerow([
            1, "Kempegowda Ward", 2024, 12, 9999, 9999,
            1.0, 10, 10.0, "", "", row25[5], row25[6], row25[7], row25[8], row25[9], row25[10],
            "", "", "", "", "", "", ""
        ])
        # Valid existing 2025-01 row -> idempotent upsert (updated=1, no duplicate)
        w.writerow([
            1, "Kempegowda Ward", 2025, 1, row25[0], row25[1],
            row25[2], row25[3], row25[4], "", "", row25[5], row25[6], row25[7], row25[8], row25[9], row25[10],
            row25[11], "", row25[12], "", "", "", ""
        ])

    summary = asyncio.run(load_ward_months_async(str(csv_file), database_url=DB_URL))
    assert summary["rejected"] == 1
    assert summary["inserted"] == 0
    assert summary["updated"] == 1

    after_2024 = _query_db(
        "SELECT total_complaints, garbage_complaints FROM ward_monthly_features WHERE ward_id=1 AND year=2024 AND month=12"
    )
    assert after_2024[0] == (orig_tot_24, orig_garb_24)

    count_2025_01 = _query_db("SELECT COUNT(*) FROM ward_monthly_features WHERE year=2025 AND month=1")[0][0]
    assert count_2025_01 == 198


def test_null_weather_months_return_not_available():
    """(b) Months with NULL weather return 'not available' instead of inventing a score."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        r_risk = client.get("/api/wards/risk", params={"year": 2025, "month": 1})
        assert r_risk.status_code == 200
        d_risk = r_risk.json()
        assert d_risk["score_available"] is False
        assert d_risk["status"] == "not available"
        assert d_risk["reason"] == "weather not available for this month"
        assert len(d_risk["wards"]) == 198
        assert all(w["predicted_probability"] is None for w in d_risk["wards"])
        assert all(w["is_flagged"] is False for w in d_risk["wards"])

        r_exp = client.get("/api/wards/1/explain", params={"year": 2026, "month": 7})
        assert r_exp.status_code == 200
        d_exp = r_exp.json()
        assert d_exp["score_available"] is False
        assert d_exp["status"] == "not available"
        assert d_exp["reason"] == "weather not available for this month"
        assert d_exp["predicted_probability"] is None
        assert d_exp["top_features"] == []


def test_jan_2025_three_month_average_spot_check():
    """(c) Jan 2025 3-month average matches Oct-Dec 2024 mean across spot-checked wards."""
    rows = _query_db("""
        SELECT w.id,
               AVG(CASE WHEN wmf.year = 2024 AND wmf.month IN (10,11,12) THEN wmf.garbage_complaints END) AS mean_24,
               MAX(CASE WHEN wmf.year = 2025 AND wmf.month = 1 THEN wmf.garbage_complaints_3mo_avg END) AS avg_25
        FROM ward w
        JOIN ward_monthly_features wmf ON w.id = wmf.ward_id
        WHERE w.id IN (1, 2, 5, 9, 10, 50, 85, 136, 163, 198)
        GROUP BY w.id
        ORDER BY w.id
    """)
    assert len(rows) == 10
    for wid, mean_24, avg_25 in rows:
        assert abs(float(mean_24) - float(avg_25)) < 1e-3, f"Ward {wid}: {mean_24} vs {avg_25}"


def test_subcategory_sums_equal_garbage_complaints():
    """(d) Sub-category sums equal garbage_complaints for all 3,762 extension cells (and 0 unexpected diffs)."""
    rows = _query_db("""
        WITH sub_agg AS (
            SELECT ward_id, year, month, SUM(complaints) AS sub_sum
            FROM ward_month_subcategory
            GROUP BY ward_id, year, month
        )
        SELECT
            COUNT(*) AS total_cells,
            COUNT(*) FILTER (WHERE wmf.year >= 2025 AND COALESCE(s.sub_sum, 0) <> COALESCE(wmf.garbage_complaints, 0)) AS ext_mismatches
        FROM ward_monthly_features wmf
        LEFT JOIN sub_agg s
          ON s.ward_id = wmf.ward_id AND s.year = wmf.year AND s.month = wmf.month
    """)
    total_cells, ext_mismatches = rows[0]
    assert total_cells == 8514
    assert ext_mismatches == 0


def test_busiest_month_2026_03_breakdown_limits():
    """(e) Busiest month (2026-03) breakdown email stays <= 5 lines and <= 400 chars with short names."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        r = client.get("/api/alerts/preview", params={"year": 2026, "month": 3})
        assert r.status_code == 200
        sa = r.json()["short_alert"]
        assert sa["has_alert"] is True
        lines = sa["body"].splitlines()
        assert len(lines) <= MAX_SHORT_EMAIL_LINES
        assert len(sa["body"]) <= MAX_SHORT_EMAIL_CHARS
        assert "(city-wide rise)" in sa["body"]
        assert "61 of 198 wards" in sa["body"]
        combined = f"{sa['subject']}\n{sa['body']}".lower()
        for forbidden in ["score", "shap", "driver", "resident", "phone"]:
            assert forbidden not in combined


def test_alert_and_quiet_month_behavior():
    """(f) Alert month (2025-10) and quiet month (2025-01) behave as expected."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        r_alert = client.get("/api/alerts/preview", params={"year": 2025, "month": 10})
        assert r_alert.status_code == 200
        sa_alert = r_alert.json()["short_alert"]
        assert sa_alert["has_alert"] is True
        assert sa_alert["total_qualifying"] == 2
        assert len(sa_alert["listed_wards"]) == 2
        assert len(sa_alert["body"].splitlines()) <= 5
        assert len(sa_alert["body"]) <= 400

        r_quiet = client.get("/api/alerts/preview", params={"year": 2025, "month": 1})
        assert r_quiet.status_code == 200
        sa_quiet = r_quiet.json()["short_alert"]
        assert sa_quiet["has_alert"] is False
        assert sa_quiet["message"] == "no alert for 2025-01"


def test_default_sending_off_and_allowlist_guard():
    """(g) Sending is OFF by default and allowlist + .gov.in/.nic.in guard hold."""
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False

    dispatcher = AlertDispatcher()
    sample = {
        "alert_reference": "WS-ADV-202603-GUARD",
        "reporting_period": "2026-03",
        "recipient": "officer@bbmp.gov.in",
        "status": "Approved",
        "approved_by": "Reviewer",
        "retry_count": 0,
        "max_retries": 3,
        "content": {"alert_summary": {"has_alert": True, "total_qualifying": 1, "listed_wards": [{"ward_id": 149, "ward_name": "Varthuru", "jump_rounded": 364}]}},
    }
    with patch("smtplib.SMTP") as mock_smtp:
        with pytest.raises(DispatchDisabledError):
            dispatcher.dispatch(sample, override_enabled=False)
        with pytest.raises(AllowlistViolationError):
            dispatcher.dispatch(sample, override_enabled=True, override_allowlist="officer@bbmp.gov.in")
        mock_smtp.assert_not_called()
