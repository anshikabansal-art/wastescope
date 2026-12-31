"""Tests for ward spatial contiguity, Moran's I spatial clusters, and notification guards."""
import os
import sys
from pathlib import Path

from unittest.mock import patch

import httpx
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.core.config import Settings
from app.services.alert_dispatcher import AlertDispatcher, AllowlistViolationError, DispatchDisabledError
from app.services.cluster_service import (
    CLUSTER_NOTICE,
    build_queen_adjacency_from_polygons,
    compute_spatial_clusters,
    summarize_adjacency,
)

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")


def _make_grid_polygons(rows: int = 4, cols: int = 4):
    """Build unit-square polygons numbered 1..rows*cols row-major."""
    polys = {}
    ward_rows = []
    wid = 1
    for r in range(rows):
        for c in range(cols):
            polys[wid] = box(float(c), float(r), float(c + 1), float(r + 1))
            ward_rows.append((wid, f"Grid-{r}-{c}"))
            wid += 1
    return polys, ward_rows


def _grid_df(rows: int, cols: int, values: list):
    records = []
    for idx, val in enumerate(values, start=1):
        for mo in (5, 6, 7):
            records.append({
                "ward_id": idx,
                "year": 2026,
                "month": mo,
                "garbage_complaints": float(val),
            })
    return pd.DataFrame(records)


def test_grid_queen_contiguity_corner_edge_middle():
    """(a) 4x4 grid queen contiguity yields 3 for corner, 5 for edge, 8 for middle."""
    polys, ward_rows = _make_grid_polygons(4, 4)
    adj = build_queen_adjacency_from_polygons(polys)

    # Corner square (row=0, col=0 -> wid=1): neighbours are (0,1)=2, (1,0)=5, (1,1)=6
    assert adj[1] == [2, 5, 6]
    assert len(adj[1]) == 3

    # Edge square (row=0, col=1 -> wid=2): 5 neighbours
    assert len(adj[2]) == 5

    # Middle square (row=1, col=1 -> wid=6): 8 neighbours
    assert len(adj[6]) == 8

    summary = summarize_adjacency(ward_rows, adj)
    assert summary["total_wards"] == 16
    assert summary["islands_count"] == 0
    assert summary["min_neighbours"] == 3
    assert summary["max_neighbours"] == 8


def test_grid_adjacency_symmetric_and_no_self_pairs():
    """(b) Neighbour relation is symmetric and has no self-pairs."""
    polys, _ = _make_grid_polygons(4, 4)
    adj = build_queen_adjacency_from_polygons(polys)

    for wid, nbrs in adj.items():
        assert wid not in nbrs
        for nb in nbrs:
            assert wid in adj[nb]


def test_grid_high_low_sides_positive_morans_i_and_clusters():
    """(c) High on left two columns and low on right two columns gives positive I, HH and LL."""
    polys, ward_rows = _make_grid_polygons(4, 4)
    adj = build_queen_adjacency_from_polygons(polys)

    vals = []
    for r in range(4):
        for c in range(4):
            vals.append(200 if c < 2 else 5)
    df = _grid_df(4, 4, vals)

    res = compute_spatial_clusters(
        ward_rows=ward_rows,
        adj_map=adj,
        df_monthly_3mo=df,
        target_month_str="2026-07",
        window_months=["2026-05", "2026-06", "2026-07"],
        n_permutations=999,
        seed=42,
    )
    assert res["global_morans_i"] > 0.4
    assert res["global_p_value"] < 0.05
    assert res["type_counts"]["high-high"] > 0
    assert res["type_counts"]["low-low"] > 0


def test_shuffled_values_morans_i_near_zero_across_20_seeds():
    """(d) Shuffled values give Global Moran's I close to zero (within 0.3) across 20 seeds."""
    polys, ward_rows = _make_grid_polygons(6, 6)
    adj = build_queen_adjacency_from_polygons(polys)
    base_vals = np.array([200 if (i % 6) < 3 else 5 for i in range(36)], dtype=float)

    morans = []
    for s in range(1, 21):
        rng = np.random.default_rng(1000 + s)
        shuffled = rng.permutation(base_vals).tolist()
        df = _grid_df(6, 6, shuffled)
        res = compute_spatial_clusters(
            ward_rows=ward_rows,
            adj_map=adj,
            df_monthly_3mo=df,
            n_permutations=99,
            seed=42,
        )
        morans.append(res["global_morans_i"])
        assert abs(res["global_morans_i"]) < 0.3

    assert abs(float(np.mean(morans))) < 0.15


def test_fixed_seed_reproducibility():
    """(e) Running with the same seed gives identical results twice."""
    polys, ward_rows = _make_grid_polygons(4, 4)
    adj = build_queen_adjacency_from_polygons(polys)
    vals = [10, 20, 80, 90, 15, 25, 85, 95, 12, 22, 70, 88, 5, 15, 75, 100]
    df = _grid_df(4, 4, vals)

    r1 = compute_spatial_clusters(ward_rows=ward_rows, adj_map=adj, df_monthly_3mo=df, seed=42)
    r2 = compute_spatial_clusters(ward_rows=ward_rows, adj_map=adj, df_monthly_3mo=df, seed=42)
    assert r1 == r2


def test_islands_are_excluded_and_reported():
    """(f) Wards with no neighbours are left out of the cluster test and reported."""
    polys, ward_rows = _make_grid_polygons(4, 4)
    # Add an island square far away (wid=17)
    polys[17] = box(100.0, 100.0, 101.0, 101.0)
    ward_rows.append((17, "Island-Ward"))

    adj = build_queen_adjacency_from_polygons(polys)
    assert adj[17] == []

    vals = [200 if (i % 4) < 2 else 5 for i in range(16)] + [500]
    df = _grid_df(4, 4, vals[:16])
    df_island = pd.DataFrame([
        {"ward_id": 17, "year": 2026, "month": m, "garbage_complaints": 500.0}
        for m in (5, 6, 7)
    ])
    df_all = pd.concat([df, df_island], ignore_index=True)

    res = compute_spatial_clusters(ward_rows=ward_rows, adj_map=adj, df_monthly_3mo=df_all, seed=42)
    assert res["wards_tested"] == 16
    assert len(res["wards"]) == 16
    assert res["islands_excluded"] == [{"ward_id": 17, "ward_name": "Island-Ward"}]
    assert all(w["ward_id"] != 17 for w in res["wards"])


def test_live_clusters_endpoint_and_multiple_testing_note():
    """(g) /api/wards/clusters on real data returns one row per tested ward and the note text."""
    r = httpx.get(f"{LIVE_API_BASE}/api/wards/clusters", timeout=30.0)
    assert r.status_code == 200
    data = r.json()

    assert data["wards_tested"] == 198
    assert len(data["wards"]) == data["wards_tested"]
    assert data["expected_false_positives"] == pytest.approx(0.05 * data["wards_tested"], abs=0.05)
    assert "not corrected" in data["note"].lower()
    assert "by chance" in data["note"].lower()
    assert str(round(0.05 * data["wards_tested"], 1)) in data["note"]
    assert data["notice"] == CLUSTER_NOTICE

    sample = data["wards"][0]
    assert "cluster_type" in sample
    assert "pseudo_p" in sample
    assert "neighbour_count" in sample
    assert "same_chronic_class_neighbours" in sample
    assert "same_problem_type_neighbours" in sample
    assert "rank" not in sample


def test_sending_off_by_default_and_allowlist_guard_intact():
    """(h) Sending stays OFF by default and the allowlist + .gov.in/.nic.in guard holds."""
    default_settings = Settings(_env_file=None)
    assert default_settings.MUNICIPAL_ALERT_ENABLED is False

    dispatcher = AlertDispatcher()
    digest_base = {
        "alert_reference": "WS-ADV-202607-CLUSTER-TEST",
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
            dispatcher.dispatch(dict(digest_base), override_enabled=False)

        with pytest.raises(AllowlistViolationError):
            d_unlisted = dict(digest_base, recipient="not-allowed@example.org")
            dispatcher.dispatch(d_unlisted, override_enabled=True, override_allowlist="team-test@example.org")

        with pytest.raises(AllowlistViolationError):
            d_gov = dict(digest_base, recipient="official@bbmp.gov.in")
            dispatcher.dispatch(d_gov, override_enabled=True, override_allowlist="official@bbmp.gov.in")

        mock_smtp.assert_not_called()
