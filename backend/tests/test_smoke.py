import os
import sys
from pathlib import Path
import pytest
import httpx
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix, roc_auc_score
from fastapi.testclient import TestClient

# Ensure backend root is on sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from app.main import app
from app.api import routes

LIVE_API_BASE = os.getenv("TEST_API_URL", "http://127.0.0.1:8000")
TRUCK_IMAGE_PATH = BASE_DIR / "validation" / "truck_fp.png"
PERSON_IMAGE_PATH = BASE_DIR / "data" / "coco_lookalikes" / "000000446651.jpg"
MODEL_PATH = BASE_DIR / "models" / "tabular_baseline_xgb.joblib"


def test_health_200():
    """Verify GET /api/health returns 200 and {'status': 'ok'}."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=10) as client:
        r = client.get("/api/health")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    assert r.json() == {"status": "ok"}


def test_wards_risk_counts_and_exclusions():
    """Verify /api/wards/risk returns 198 wards, 196 eligible, 49 flagged, null prob for wards 3 and 65."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=15) as client:
        r = client.get("/api/wards/risk")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    data = r.json()
    wards = data.get("wards", data if isinstance(data, list) else [])

    assert len(wards) == 198, f"Expected 198 wards, got {len(wards)}"

    eligible_wards = [w for w in wards if w.get("has_grievance_data") is not False]
    assert len(eligible_wards) == 196, f"Expected 196 eligible wards with grievance data, got {len(eligible_wards)}"

    flagged_wards = [w for w in wards if w.get("is_flagged") is True]
    assert len(flagged_wards) == 49, f"Expected 49 flagged wards (top 25% of 196), got {len(flagged_wards)}"

    # Check Ward 3 and Ward 65 exclusions
    w3 = next((w for w in wards if w.get("ward_id") == 3), None)
    assert w3 is not None, "Ward 3 not found in risk response"
    assert w3.get("has_grievance_data") is False, "Ward 3 should have has_grievance_data=False"
    assert w3.get("predicted_probability") is None, "Ward 3 should have null predicted_probability"
    assert w3.get("is_flagged") is False, "Ward 3 should not be flagged"

    w65 = next((w for w in wards if w.get("ward_id") == 65), None)
    assert w65 is not None, "Ward 65 not found in risk response"
    assert w65.get("has_grievance_data") is False, "Ward 65 should have has_grievance_data=False"
    assert w65.get("predicted_probability") is None, "Ward 65 should have null predicted_probability"
    assert w65.get("is_flagged") is False, "Ward 65 should not be flagged"


def test_ward_85_history_momentum_blanking():
    """Verify /api/wards/85/history returns null momentum_pct for artifact months 2023-12 and 2024-01."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=15) as client:
        r = client.get("/api/wards/85/history")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    data = r.json()
    history = data.get("history", [])

    row_2023_12 = next((h for h in history if h.get("period") == "2023-12"), None)
    row_2024_01 = next((h for h in history if h.get("period") == "2024-01"), None)

    assert row_2023_12 is not None, "Period 2023-12 not found in ward 85 history"
    assert row_2023_12.get("data_quality_flag") is True, "2023-12 should have data_quality_flag=True"
    assert row_2023_12.get("momentum_pct") is None, f"Expected null momentum_pct for 2023-12, got {row_2023_12.get('momentum_pct')}"

    assert row_2024_01 is not None, "Period 2024-01 not found in ward 85 history"
    assert row_2024_01.get("data_quality_flag") is True, "2024-01 should have data_quality_flag=True"
    assert row_2024_01.get("momentum_pct") is None, f"Expected null momentum_pct for 2024-01, got {row_2024_01.get('momentum_pct')}"


def test_ward_explain_shap():
    """Verify /api/wards/{id}/explain returns valid SHAP explanations."""
    with httpx.Client(base_url=LIVE_API_BASE, timeout=20) as client:
        r = client.get("/api/wards/1/explain")
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    data = r.json()

    assert "ward_id" in data
    assert data["ward_id"] == 1
    assert "top_features" in data
    assert len(data["top_features"]) > 0, "Expected non-empty top_features list"
    assert "predicted_probability" in data
    assert "scale" in data and data["scale"] == "log-odds"

    # Verify structure of top feature item
    first_feat = data["top_features"][0]
    assert "feature" in first_feat
    assert "label" in first_feat
    assert "shap_value" in first_feat
    assert "direction" in first_feat


def test_detect_invalid_ward_id():
    """Verify /api/detect with an invalid ward_id returns a clean 4xx HTTP response."""
    # Create minimal 1x1 dummy PNG in memory
    dummy_png = (
        b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01'
        b'\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\rIDATx\x9cc`\x00\x00\x00'
        b'\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82'
    )
    with httpx.Client(base_url=LIVE_API_BASE, timeout=15) as client:
        files = {"file": ("test.png", dummy_png, "image/png")}
        data = {"ward_id": "999999"}
        r = client.post("/api/detect", files=files, data=data)
    assert 400 <= r.status_code < 500, f"Expected 4xx status for invalid ward_id, got {r.status_code}"
    assert r.status_code == 404, f"Expected 404 Not Found for non-existent ward_id 999999, got {r.status_code}"


@pytest.mark.skipif(not TRUCK_IMAGE_PATH.exists(), reason=f"Image file missing: {TRUCK_IMAGE_PATH}")
def test_detect_truck_false_positive_rejection():
    """Verify truck_fp.png at conf 0.05 yields rejected_count=4 and final_detection_count=0."""
    with open(TRUCK_IMAGE_PATH, "rb") as f:
        files = {"file": ("truck_fp.png", f, "image/png")}
        data = {"conf_threshold": "0.05"}
        with httpx.Client(base_url=LIVE_API_BASE, timeout=30) as client:
            r = client.post("/api/detect", files=files, data=data)

    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    res = r.json()
    assert res.get("final_detection_count") == 0, f"Expected 0 final detections, got {res.get('final_detection_count')}"
    assert res.get("rejected_count") == 4, f"Expected 4 rejected detections, got {res.get('rejected_count')}"
    assert len(res.get("detections", [])) == 0, "No detections should be returned in detections array"


@pytest.mark.skipif(not PERSON_IMAGE_PATH.exists(), reason=f"Image file missing: {PERSON_IMAGE_PATH}")
def test_detect_person_overlap_downgrade():
    """Verify 000000446651.jpg triggers person_overlap and sets review_status='needs_review'."""
    with open(PERSON_IMAGE_PATH, "rb") as f:
        files = {"file": ("000000446651.jpg", f, "image/jpeg")}
        with httpx.Client(base_url=LIVE_API_BASE, timeout=30) as client:
            r = client.post("/api/detect", files=files)

    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    res = r.json()
    detections = res.get("detections", [])
    assert len(detections) > 0, "Expected at least 1 detection"

    # Find the person_overlap detection
    overlap_dets = [d for d in detections if d.get("review_reason") == "person_overlap"]
    assert len(overlap_dets) >= 1, f"Expected >=1 detection with review_reason='person_overlap', found {len(overlap_dets)}"
    assert overlap_dets[0].get("review_status") == "needs_review", "Person overlap detection must be marked needs_review"


def test_detect_fail_open_monkeypatch(monkeypatch):
    """Verify /api/detect fails open safely when veto model fails, using pytest monkeypatch."""
    import io
    from PIL import Image

    # Monkeypatch get_veto_model to simulate unexpected crash
    def broken_veto():
        raise RuntimeError("Simulated secondary veto engine catastrophic failure")

    monkeypatch.setattr(routes, "get_veto_model", broken_veto)

    # Use in-process TestClient to evaluate monkeypatched routes
    client = TestClient(app)
    buf = io.BytesIO()
    img = Image.new("RGB", (64, 64), color=(100, 100, 100))
    img.save(buf, format="PNG")
    buf.seek(0)

    files = {"file": ("test.png", buf.getvalue(), "image/png")}
    r = client.post("/api/detect", files=files)

    assert r.status_code == 200, f"Endpoint should fail open with 200, got {r.status_code}"
    data = r.json()
    assert "detections" in data, "Response should contain detections list"
    assert "rejected_count" in data, "Response should contain rejected_count"


def test_xgb_locked_scores_regression():
    """Assert locked Oct-Nov 2024 test metrics on tabular_baseline_xgb.joblib within 1e-4."""
    assert MODEL_PATH.exists(), f"Model file missing: {MODEL_PATH}"
    model = joblib.load(MODEL_PATH)

    # Load Oct-Nov 2024 test features exactly as training pipeline did
    csv_path = BASE_DIR / "data" / "ward_monthly_features.csv"
    assert csv_path.exists(), f"Feature dataset missing: {csv_path}"
    df_raw = pd.read_csv(csv_path)

    df_valid = df_raw[
        df_raw["is_blackspot_next_month_v2"].notna() &
        (df_raw["data_quality_flag"].astype(str) != "True") &
        (df_raw["data_quality_flag"].astype(str) != "true") &
        (df_raw["data_quality_flag"] != True)
    ].copy()
    df_valid["is_blackspot_next_month_v2"] = df_valid["is_blackspot_next_month_v2"].astype(int)

    test_mask = (df_valid["year"] == 2024) & (df_valid["month"].isin([10, 11]))
    df_test = df_valid[test_mask].copy()

    feature_cols = [
        "population_density", "road_density_km_per_km2", "commercial_poi_density_per_km2",
        "waste_facility_density_per_km2", "ndvi_mean", "ndbi_mean", "garbage_complaints",
        "garbage_complaints_prev_month", "garbage_complaints_3mo_avg", "total_complaints",
        "resolution_rate", "monthly_rainfall_mm", "monthly_avg_temp_c"
    ]

    assert len(df_test) == 396, f"Expected 396 test rows, got {len(df_test)}"
    y_test = df_test["is_blackspot_next_month_v2"].values
    assert int(y_test.sum()) == 42, f"Expected 42 positives in test set, got {int(y_test.sum())}"

    # Extract raw probabilities
    X_test = df_test[feature_cols].fillna(0.0)
    raw_probs = model.predict_proba(X_test)[:, 1]
    df_test["pred_prob"] = raw_probs

    # 1. Continuous ranking metrics
    from sklearn.metrics import average_precision_score
    reproduced_pr_auc = float(average_precision_score(y_test, raw_probs))
    reproduced_roc_auc = float(roc_auc_score(y_test, raw_probs))

    # 2. Period-relative top-25%-per-month rule (top 50 per month)
    df_test["pred_top25"] = 0
    for m in [10, 11]:
        m_idx = df_test.index[df_test["month"] == m]
        m_probs = df_test.loc[m_idx, "pred_prob"].values
        k = max(1, int(np.ceil(0.25 * len(m_probs))))
        top_k_local = np.argsort(m_probs)[::-1][:k]
        top_k_indices = m_idx[top_k_local]
        df_test.loc[top_k_indices, "pred_top25"] = 1

    y_pred = df_test["pred_top25"].values
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()

    # Assert locked values within 1e-4 tolerance
    assert abs(reproduced_pr_auc - 0.1195) < 1e-3, f"PR-AUC mismatch: got {reproduced_pr_auc:.6f}, expected 0.1195"
    assert abs(reproduced_pr_auc - 0.119457) < 1e-4, f"PR-AUC precision mismatch: got {reproduced_pr_auc:.6f}"
    assert tp == 13, f"Expected TP=13, got {tp}"
    assert fp == 87, f"Expected FP=87, got {fp}"
    assert fn == 29, f"Expected FN=29, got {fn}"
    assert tn == 267, f"Expected TN=267, got {tn}"
    assert cm.tolist() == [[267, 87], [29, 13]], f"Confusion matrix mismatch: {cm.tolist()}"
    assert abs(reproduced_roc_auc - 0.540) < 1e-3, f"ROC-AUC mismatch: got {reproduced_roc_auc:.6f}, expected 0.540"
    assert abs(reproduced_roc_auc - 0.539952) < 1e-4, f"ROC-AUC precision mismatch: got {reproduced_roc_auc:.6f}"

