import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import shap
from PIL import Image, ImageOps
from ultralytics import YOLO
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.db.models import DetectionLog
from app.services.profile_service import compute_ward_profiles, window_months_ending
from app.services.cluster_service import compute_spatial_clusters
from app.services.adjusted_ranking_service import compute_adjusted_ranking
from app.api.rejection_layer import (
    classify_detection,
    compute_containment,
    center_in_box,
    VEHICLE_CLASSES,
    PERSON_CLASSES
)

logger = logging.getLogger(__name__)
router = APIRouter()

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "tabular_baseline_xgb.joblib"
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolo_taco_final_map50_0.178_inference.pt"
VETO_MODEL_PATH = BASE_DIR / "yolov8n.pt"

_xgb_model = None
_explainer = None
_yolo_model = None
_veto_model = None

def get_yolo_model():
    global _yolo_model
    if _yolo_model is None:
        if not YOLO_MODEL_PATH.exists():
            raise RuntimeError(f"YOLO model not found at {YOLO_MODEL_PATH}")
        logger.info(f"Loading YOLO model from {YOLO_MODEL_PATH}")
        _yolo_model = YOLO(str(YOLO_MODEL_PATH))
    return _yolo_model

def get_veto_model():
    global _veto_model
    if _veto_model is None:
        if not VETO_MODEL_PATH.exists():
            logger.warning(f"Veto YOLOv8n model not found at {VETO_MODEL_PATH}")
            return None
        logger.info(f"Loading veto YOLOv8n model from {VETO_MODEL_PATH}")
        try:
            _veto_model = YOLO(str(VETO_MODEL_PATH))
        except Exception as e:
            logger.warning(f"Failed to load veto YOLOv8n model: {e}")
            return None
    return _veto_model

def get_model():
    global _xgb_model
    if _xgb_model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(f"Locked XGBoost model not found at {MODEL_PATH}")
        logger.info(f"Loading locked XGBoost model from {MODEL_PATH}")
        _xgb_model = joblib.load(MODEL_PATH)
    return _xgb_model

def get_explainer():
    global _explainer
    if _explainer is None:
        model = get_model()
        xgb = model
        if hasattr(model, "named_steps"):
            xgb = model.named_steps.get("classifier", model)
        _explainer = shap.TreeExplainer(xgb)
    return _explainer

FEATURE_COLS = [
    "population_density", "road_density_km_per_km2", "commercial_poi_density_per_km2",
    "waste_facility_density_per_km2", "ndvi_mean", "ndbi_mean", "garbage_complaints",
    "garbage_complaints_prev_month", "garbage_complaints_3mo_avg", "total_complaints",
    "resolution_rate", "monthly_rainfall_mm", "monthly_avg_temp_c"
]

FEATURE_LABELS = {
    "population_density": "Population density",
    "road_density_km_per_km2": "Road density",
    "commercial_poi_density_per_km2": "Commercial POIs",
    "waste_facility_density_per_km2": "Waste facilities",
    "ndvi_mean": "Green cover (NDVI)",
    "ndbi_mean": "Built-up index (NDBI)",
    "garbage_complaints": "Complaints this month",
    "garbage_complaints_prev_month": "Complaints last month",
    "garbage_complaints_3mo_avg": "3-month avg complaints",
    "total_complaints": "Total civic complaints",
    "resolution_rate": "Complaint resolution rate",
    "monthly_rainfall_mm": "Monthly rainfall",
    "monthly_avg_temp_c": "Monthly avg temperature",
}

@router.get("/health")
async def health_check():
    return {"status": "ok"}

@router.get("/wards/risk")
async def get_ward_risk_predictions(
    res: Response,
    year: Optional[int] = Query(None, description="Optional target year"),
    month: Optional[int] = Query(None, description="Optional target month"),
    db: AsyncSession = Depends(get_db)
):
    model = get_model()

    if year is None or month is None:
        latest_res = await db.execute(text("""
            SELECT year, month
            FROM ward_monthly_features
            WHERE monthly_rainfall_mm IS NOT NULL
              AND monthly_avg_temp_c IS NOT NULL
            GROUP BY year, month
            HAVING COUNT(*) >= 198
            ORDER BY year DESC, month DESC
            LIMIT 1
        """))
        latest_row = latest_res.fetchone()
        if not latest_row:
            raise HTTPException(status_code=404, detail="No monthly ward features with weather data found in database")
        year, month = latest_row[0], latest_row[1]

    feature_period_str = f"{year}-{month:02d}"
    next_year = year + 1 if month == 12 else year
    next_month = 1 if month == 12 else month + 1
    forecast_period_str = f"{next_year}-{next_month:02d}"

    res.headers["X-Feature-Period"] = feature_period_str
    res.headers["X-Forecast-Period"] = forecast_period_str
    res.headers["X-Boundary-Source"] = "bbmp_198_wards_2015.kml"
    res.headers["X-Boundary-Version"] = "BBMP-198-2015"

    query = text("""
        SELECT 
            w.id AS ward_id,
            w.ward_name,
            ST_AsGeoJSON(w.boundary) AS geometry_json,
            mf.population_density,
            mf.road_density_km_per_km2,
            mf.commercial_poi_density_per_km2,
            mf.waste_facility_density_per_km2,
            mf.ndvi_mean,
            mf.ndbi_mean,
            mf.garbage_complaints,
            mf.garbage_complaints_prev_month,
            mf.garbage_complaints_3mo_avg,
            mf.total_complaints,
            mf.resolution_rate,
            mf.monthly_rainfall_mm,
            mf.monthly_avg_temp_c,
            mf.momentum_pct,
            mf.backlog_trend
        FROM ward w
        JOIN ward_monthly_features mf ON w.id = mf.ward_id
        WHERE mf.year = :year AND mf.month = :month
        ORDER BY w.id ASC
    """)

    db_res = await db.execute(query, {"year": year, "month": month})
    rows = db_res.fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No feature records found for period {year}-{month:02d}")

    # Compute smoothed backlog indicator for latest month (Dec 2024):
    # Mean of the last 3 valid monthly backlog_trend values, requiring at least 2 valid values, otherwise NULL.
    smoothed_query = text("""
        WITH recent_trends AS (
            SELECT 
                ward_id,
                backlog_trend,
                ROW_NUMBER() OVER (PARTITION BY ward_id ORDER BY year DESC, month DESC) AS rn
            FROM ward_monthly_features
            WHERE (year < :year) OR (year = :year AND month <= :month)
        )
        SELECT 
            ward_id,
            AVG(backlog_trend) AS smoothed_backlog,
            COUNT(backlog_trend) AS valid_count
        FROM recent_trends
        WHERE rn <= 3 AND backlog_trend IS NOT NULL
        GROUP BY ward_id
    """)
    smoothed_res = await db.execute(smoothed_query, {"year": year, "month": month})
    smoothed_map = {}
    for sr in smoothed_res.fetchall():
        if sr.valid_count >= 2 and sr.smoothed_backlog is not None:
            smoothed_map[sr.ward_id] = float(sr.smoothed_backlog)

    # Determine has_grievance_data (false when SUM(total_complaints) over all months is 0 for that ward)
    grievance_sum_query = text("""
        SELECT 
            ward_id,
            COALESCE(SUM(total_complaints), 0) AS total_complaints_all_months
        FROM ward_monthly_features
        GROUP BY ward_id
    """)
    g_res = await db.execute(grievance_sum_query)
    has_data_map = {row.ward_id: bool(row.total_complaints_all_months > 0) for row in g_res.fetchall()}

    weather_missing = any(
        r.monthly_rainfall_mm is None or r.monthly_avg_temp_c is None
        for r in rows
    )

    if weather_missing:
        results = []
        for r in rows:
            geometry_dict = json.loads(r.geometry_json) if r.geometry_json else None
            has_g_data = has_data_map.get(r.ward_id, False)
            low_bl = bool(r.garbage_complaints_3mo_avg is not None and r.garbage_complaints_3mo_avg <= 15.0) if has_g_data else False
            smoothed_val = smoothed_map.get(r.ward_id, None)
            momentum_val = float(r.momentum_pct) if (has_g_data and r.momentum_pct is not None) else None
            backlog_val = float(smoothed_val) if (has_g_data and smoothed_val is not None) else None
            results.append({
                "ward_id": int(r.ward_id),
                "ward_name": str(r.ward_name),
                "geometry": geometry_dict,
                "has_grievance_data": has_g_data,
                "predicted_probability": None,
                "is_flagged": False,
                "score_status": "not available",
                "reason": "weather not available for this month",
                "momentum_pct": round(momentum_val, 4) if momentum_val is not None else None,
                "low_baseline": low_bl,
                "backlog_trend": round(backlog_val, 4) if backlog_val is not None else None,
                "backlog_trend_smoothed": round(backlog_val, 4) if backlog_val is not None else None,
            })

        return {
            "feature_period": feature_period_str,
            "forecast_period": forecast_period_str,
            "score_available": False,
            "status": "not available",
            "reason": "weather not available for this month",
            "total_wards": len(results),
            "wards": results
        }

    records = []
    for r in rows:
        smoothed_val = smoothed_map.get(r.ward_id, None)
        has_g_data = has_data_map.get(r.ward_id, False)
        low_bl = bool(r.garbage_complaints_3mo_avg is not None and r.garbage_complaints_3mo_avg <= 15.0) if has_g_data else False
        rec = {
            "ward_id": r.ward_id,
            "ward_name": r.ward_name,
            "geometry_json": r.geometry_json,
            "has_grievance_data": has_g_data,
            "momentum_pct": r.momentum_pct if has_g_data else None,
            "low_baseline": low_bl,
            "backlog_trend": smoothed_val if has_g_data else None,
            "backlog_trend_smoothed": smoothed_val if has_g_data else None,
        }
        for col in FEATURE_COLS:
            rec[col] = getattr(r, col)
        records.append(rec)

    df = pd.DataFrame(records)
    X = df[FEATURE_COLS].fillna(0.0)

    probs = model.predict_proba(X)[:, 1]
    df["predicted_probability"] = [float(p) for p in probs]

    # Exclude wards with has_grievance_data=false from the top-risk list
    valid_mask = df["has_grievance_data"] == True
    top_k = max(1, int(np.ceil(0.25 * valid_mask.sum())))
    top_indices = set(df[valid_mask]["predicted_probability"].nlargest(top_k).index)
    df["is_flagged"] = df.index.isin(top_indices) & df["has_grievance_data"]

    results = []
    for _, row in df.iterrows():
        geometry_dict = json.loads(row["geometry_json"]) if row["geometry_json"] else None
        has_g_data = bool(row["has_grievance_data"])
        momentum_val = float(row["momentum_pct"]) if (has_g_data and pd.notnull(row["momentum_pct"])) else None
        backlog_val = float(row["backlog_trend"]) if (has_g_data and pd.notnull(row["backlog_trend"])) else None
        pred_prob = round(float(row["predicted_probability"]), 6) if has_g_data else None
        results.append({
            "ward_id": int(row["ward_id"]),
            "ward_name": str(row["ward_name"]),
            "geometry": geometry_dict,
            "has_grievance_data": has_g_data,
            "predicted_probability": pred_prob,
            "is_flagged": bool(row["is_flagged"]),
            "momentum_pct": round(momentum_val, 4) if momentum_val is not None else None,
            "low_baseline": bool(row["low_baseline"]),
            "backlog_trend": round(backlog_val, 4) if backlog_val is not None else None,
            "backlog_trend_smoothed": round(backlog_val, 4) if backlog_val is not None else None,
        })


    return {
        "feature_period": feature_period_str,
        "forecast_period": forecast_period_str,
        "total_wards": len(results),
        "wards": results
    }

async def _resolve_target_month(db: AsyncSession, month: Optional[str]) -> tuple[int, int]:
    """Parse optional YYYY-MM query string or pick the latest full month (>=198 wards)."""
    if month:
        try:
            parts = month.strip().split("-")
            target_year, target_month = int(parts[0]), int(parts[1])
            if not (1 <= target_month <= 12):
                raise ValueError("month out of range")
            return target_year, target_month
        except Exception:
            raise HTTPException(status_code=400, detail="month must be in YYYY-MM format")

    latest_res = await db.execute(text("""
        SELECT year, month
        FROM ward_monthly_features
        GROUP BY year, month
        HAVING COUNT(*) >= 198
        ORDER BY year DESC, month DESC
        LIMIT 1
    """))
    latest_row = latest_res.fetchone()
    if not latest_row:
        raise HTTPException(status_code=404, detail="No monthly ward features found in database")
    return int(latest_row[0]), int(latest_row[1])


async def _load_profiles_for_period(db: AsyncSession, target_year: int, target_month: int):
    """Compute 12-month ward profiles ending at (target_year, target_month)."""
    m_res = await db.execute(text("""
        SELECT w.id AS ward_id, w.ward_name, mf.year, mf.month, mf.garbage_complaints
        FROM ward w
        JOIN ward_monthly_features mf ON w.id = mf.ward_id
        WHERE (mf.year < :yr) OR (mf.year = :yr AND mf.month <= :mo)
        ORDER BY mf.year ASC, mf.month ASC, w.id ASC
    """), {"yr": target_year, "mo": target_month})
    m_rows = m_res.mappings().fetchall()
    df_monthly = pd.DataFrame([dict(r) for r in m_rows]) if m_rows else pd.DataFrame()

    s_res = await db.execute(text("""
        SELECT ward_id, year, month, sub_category, complaints
        FROM ward_month_subcategory
        WHERE (year < :yr) OR (year = :yr AND month <= :mo)
    """), {"yr": target_year, "mo": target_month})
    s_rows = s_res.mappings().fetchall()
    df_subcat = pd.DataFrame([dict(r) for r in s_rows]) if s_rows else pd.DataFrame()

    return compute_ward_profiles(
        df_monthly=df_monthly,
        df_subcat=df_subcat,
        target_year=target_year,
        target_month=target_month,
    )


@router.get("/wards/profile")
async def get_wards_profile(
    month: Optional[str] = Query(None, description="Target ending month in YYYY-MM format (default: latest month with data)"),
    db: AsyncSession = Depends(get_db)
):
    """Return 12-month chronic class and complaint problem-type profile for all 198 wards."""
    target_year, target_month = await _resolve_target_month(db, month)
    return await _load_profiles_for_period(db, target_year, target_month)


@router.get("/wards/clusters")
async def get_wards_clusters(
    month: Optional[str] = Query(None, description="Target ending month in YYYY-MM format (default: latest month with data)"),
    db: AsyncSession = Depends(get_db)
):
    """Return Global/Local Moran's I spatial clusters and neighbour similarity for the 3-month window ending at month."""
    target_year, target_month = await _resolve_target_month(db, month)
    win3 = window_months_ending(target_year, target_month, length=3)
    win3_strs = [f"{y}-{m:02d}" for y, m in win3]

    w_res = await db.execute(text("SELECT id, ward_name FROM ward ORDER BY id ASC"))
    ward_rows = [(int(r[0]), str(r[1])) for r in w_res.fetchall()]

    adj_res = await db.execute(text("SELECT ward_id, neighbor_id FROM ward_adjacency ORDER BY ward_id ASC, neighbor_id ASC"))
    adj_rows = adj_res.fetchall()
    adj_map = {wid: [] for wid, _ in ward_rows}
    if adj_rows:
        for w1, w2 in adj_rows:
            adj_map.setdefault(int(w1), []).append(int(w2))
    else:
        poly_res = await db.execute(text("""
            SELECT a.id AS ward_id, b.id AS neighbor_id
            FROM ward a
            JOIN ward b ON a.id <> b.id AND ST_Intersects(a.boundary, b.boundary)
            ORDER BY a.id ASC, b.id ASC
        """))
        for w1, w2 in poly_res.fetchall():
            adj_map.setdefault(int(w1), []).append(int(w2))

    # Build explicit (year, month) filter for the 3-month window
    clauses = " OR ".join(f"(year = :y{i} AND month = :m{i})" for i in range(len(win3)))
    params = {}
    for i, (y, m) in enumerate(win3):
        params[f"y{i}"] = y
        params[f"m{i}"] = m

    m3_res = await db.execute(text(f"""
        SELECT ward_id, year, month, garbage_complaints
        FROM ward_monthly_features
        WHERE {clauses}
        ORDER BY year ASC, month ASC, ward_id ASC
    """), params)
    m3_rows = m3_res.mappings().fetchall()
    df_3mo = pd.DataFrame([dict(r) for r in m3_rows]) if m3_rows else pd.DataFrame()
    if df_3mo.empty:
        raise HTTPException(status_code=404, detail=f"No monthly feature data found for window ending {target_year}-{target_month:02d}")

    profile_res = await _load_profiles_for_period(db, target_year, target_month)
    profile_wards = {int(w["ward_id"]): w for w in profile_res.get("wards", [])}

    return compute_spatial_clusters(
        ward_rows=ward_rows,
        adj_map=adj_map,
        df_monthly_3mo=df_3mo,
        profile_wards=profile_wards,
        target_month_str=f"{target_year}-{target_month:02d}",
        window_months=win3_strs,
    )


@router.get("/wards/adjusted-ranking")
async def get_wards_adjusted_ranking(
    month: Optional[str] = Query(None, description="Target ending month in YYYY-MM format (default: latest month with data)"),
    db: AsyncSession = Depends(get_db)
):
    """Return 12-month raw and 2011-census population-adjusted complaint rankings for all wards."""
    target_year, target_month = await _resolve_target_month(db, month)
    win12 = window_months_ending(target_year, target_month, length=12)
    win12_strs = [f"{y}-{m:02d}" for y, m in win12]

    w_res = await db.execute(text("""
        SELECT
            w.id AS ward_id,
            w.ward_name,
            wc.population_2011
        FROM ward w
        LEFT JOIN ward_census_2011 wc ON w.id = wc.ward_id
        ORDER BY w.id ASC
    """))
    ward_rows = [
        {
            "ward_id": int(r[0]),
            "ward_name": str(r[1]),
            "population_2011": int(r[2]) if r[2] is not None else None,
        }
        for r in w_res.fetchall()
    ]

    clauses = " OR ".join(f"(year = :y{i} AND month = :m{i})" for i in range(len(win12)))
    params = {}
    for i, (y, m) in enumerate(win12):
        params[f"y{i}"] = y
        params[f"m{i}"] = m

    m_res = await db.execute(text(f"""
        SELECT ward_id, year, month, garbage_complaints, data_quality_flag
        FROM ward_monthly_features
        WHERE {clauses}
        ORDER BY year ASC, month ASC, ward_id ASC
    """), params)
    m_rows = m_res.mappings().fetchall()
    df_12mo = pd.DataFrame([dict(r) for r in m_rows]) if m_rows else pd.DataFrame()
    if df_12mo.empty:
        raise HTTPException(status_code=404, detail=f"No monthly feature data found for window ending {target_year}-{target_month:02d}")

    return compute_adjusted_ranking(
        ward_rows=ward_rows,
        df_monthly_window=df_12mo,
        target_month_str=f"{target_year}-{target_month:02d}",
        window_months=win12_strs,
    )


@router.get("/wards/{ward_id}/history")
async def get_ward_history(
    ward_id: int,
    db: AsyncSession = Depends(get_db)
):
    ward_res = await db.execute(text("SELECT id, ward_name, ward_no FROM ward WHERE id = :w_id"), {"w_id": ward_id})
    ward_row = ward_res.fetchone()
    if not ward_row:
        raise HTTPException(status_code=404, detail=f"Ward with id {ward_id} not found")

    query = text("""
        SELECT 
            year,
            month,
            garbage_complaints,
            garbage_complaints_3mo_avg,
            total_complaints,
            resolution_rate,
            data_quality_flag,
            data_quality_note,
            is_blackspot_next_month_v2,
            momentum_pct,
            backlog_trend
        FROM ward_monthly_features
        WHERE ward_id = :w_id
        ORDER BY year ASC, month ASC
    """)

    res = await db.execute(query, {"w_id": ward_id})
    rows = res.fetchall()

    history = []
    for r in rows:
        dq_flag = bool(r.data_quality_flag) if r.data_quality_flag is not None else False
        is_low_bl = bool(r.garbage_complaints_3mo_avg is not None and r.garbage_complaints_3mo_avg <= 15.0)
        momentum_val = None if dq_flag else (round(r.momentum_pct, 4) if r.momentum_pct is not None else None)
        history.append({
            "year": r.year,
            "month": r.month,
            "period": f"{r.year}-{r.month:02d}",
            "garbage_complaints": r.garbage_complaints,
            "total_complaints": r.total_complaints,
            "resolution_rate": round(r.resolution_rate, 4) if r.resolution_rate is not None else None,
            "data_quality_flag": dq_flag,
            "data_quality_note": r.data_quality_note,
            "is_blackspot_next_month_v2": r.is_blackspot_next_month_v2,
            "momentum_pct": momentum_val,
            "low_baseline": is_low_bl,
            "backlog_trend": round(r.backlog_trend, 4) if r.backlog_trend is not None else None,
        })

    return {
        "ward_id": ward_row.id,
        "ward_name": ward_row.ward_name,
        "ward_no": ward_row.ward_no,
        "total_months": len(history),
        "history": history
    }

@router.get("/wards/{ward_id}/explain")
async def explain_ward_prediction(
    ward_id: int,
    year: Optional[int] = Query(None, description="Optional target year"),
    month: Optional[int] = Query(None, description="Optional target month"),
    db: AsyncSession = Depends(get_db)
):
    model = get_model()
    explainer = get_explainer()

    if year is None or month is None:
        latest_res = await db.execute(text("""
            SELECT year, month
            FROM ward_monthly_features
            WHERE monthly_rainfall_mm IS NOT NULL
              AND monthly_avg_temp_c IS NOT NULL
            GROUP BY year, month
            HAVING COUNT(*) >= 198
            ORDER BY year DESC, month DESC
            LIMIT 1
        """))
        latest_row = latest_res.fetchone()
        if not latest_row:
            raise HTTPException(status_code=404, detail="No monthly ward features with weather data found in database")
        year, month = latest_row[0], latest_row[1]
    feature_period_str = f"{year}-{month:02d}"

    query_all = text("""
        SELECT 
            w.id AS ward_id,
            w.ward_name,
            mf.population_density,
            mf.road_density_km_per_km2,
            mf.commercial_poi_density_per_km2,
            mf.waste_facility_density_per_km2,
            mf.ndvi_mean,
            mf.ndbi_mean,
            mf.garbage_complaints,
            mf.garbage_complaints_prev_month,
            mf.garbage_complaints_3mo_avg,
            mf.total_complaints,
            mf.resolution_rate,
            mf.monthly_rainfall_mm,
            mf.monthly_avg_temp_c
        FROM ward w
        JOIN ward_monthly_features mf ON w.id = mf.ward_id
        WHERE mf.year = :year AND mf.month = :month
        ORDER BY w.id ASC
    """)

    db_res = await db.execute(query_all, {"year": year, "month": month})
    rows = db_res.fetchall()

    if not rows:
        raise HTTPException(status_code=404, detail=f"No feature records found for period {year}-{month:02d}")

    records = []
    target_row = None
    for r in rows:
        rec = {"ward_id": r.ward_id, "ward_name": r.ward_name}
        for col in FEATURE_COLS:
            rec[col] = getattr(r, col)
        records.append(rec)
        if r.ward_id == ward_id:
            target_row = rec

    if not target_row:
        raise HTTPException(status_code=404, detail=f"Ward with id {ward_id} not found for period {year}-{month:02d}")

    if target_row["monthly_rainfall_mm"] is None or target_row["monthly_avg_temp_c"] is None:
        return {
            "ward_id": ward_id,
            "ward_name": target_row["ward_name"],
            "feature_period": feature_period_str,
            "score_available": False,
            "status": "not available",
            "reason": "weather not available for this month",
            "predicted_probability": None,
            "is_flagged": False,
            "scale": "log-odds",
            "scale_note": "weather not available for this month",
            "is_low_baseline_sensitive": False,
            "baseline_caveat": None,
            "top_features": []
        }

    df_all = pd.DataFrame(records)
    X_all = df_all[FEATURE_COLS].fillna(0.0)
    probs_all = model.predict_proba(X_all)[:, 1]
    df_all["predicted_probability"] = probs_all

    top_k = max(1, int(np.ceil(0.25 * len(df_all))))
    top_indices = set(df_all["predicted_probability"].nlargest(top_k).index)
    df_all["is_flagged"] = df_all.index.isin(top_indices)

    target_df_row = df_all[df_all["ward_id"] == ward_id].iloc[0]
    pred_prob = float(target_df_row["predicted_probability"])
    is_flagged = bool(target_df_row["is_flagged"])

    X_target = pd.DataFrame([[target_row[col] for col in FEATURE_COLS]], columns=FEATURE_COLS).fillna(0.0)
    shap_res = explainer(X_target)

    sv = shap_res.values
    if sv.ndim == 3:
        sv = sv[0, :, 1]
    elif sv.ndim == 2:
        sv = sv[0]

    contributions = []
    for col, val, s_val in zip(FEATURE_COLS, X_target.iloc[0], sv):
        shap_v = round(float(s_val), 4)
        contributions.append({
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "value": round(float(val), 4) if pd.notnull(val) else 0.0,
            "shap_value": shap_v,
            "abs_shap": abs(shap_v),
            "direction": "up" if shap_v > 0 else "down"
        })

    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
    top_features = contributions[:5]

    for item in top_features:
        item.pop("abs_shap", None)

    # Check if ward has a low 3-month baseline that acts as a positive risk driver (target-definition sensitivity)
    avg_3mo_val = float(target_row.get("garbage_complaints_3mo_avg", 0.0))
    avg_3mo_item = next((f for f in contributions if f["feature"] == "garbage_complaints_3mo_avg"), None)
    is_low_baseline_sensitive = bool(avg_3mo_val <= 15.0 and avg_3mo_item and avg_3mo_item["direction"] == "up")

    baseline_caveat = (
        "This ward's baseline complaint volume is low (<= 15/mo), which makes the relative-surge threshold easier to trigger - treat with appropriate caution."
        if is_low_baseline_sensitive else None
    )

    return {
        "ward_id": ward_id,
        "ward_name": target_row["ward_name"],
        "feature_period": feature_period_str,
        "predicted_probability": round(pred_prob, 6),
        "is_flagged": is_flagged,
        "scale": "log-odds",
        "scale_note": "Impact score in log-odds margin space",
        "is_low_baseline_sensitive": is_low_baseline_sensitive,
        "baseline_caveat": baseline_caveat,
        "top_features": top_features
    }

@router.post("/detect")
async def detect_objects(
    file: UploadFile = File(...),
    ward_id: Optional[int] = Form(None),
    conf_threshold: Optional[float] = Form(None),
    db: AsyncSession = Depends(get_db)
):
    t_total_start = time.perf_counter()
    effective_conf = conf_threshold if conf_threshold is not None else 0.30

    if ward_id is not None:
        ward_res = await db.execute(text("SELECT id FROM ward WHERE id = :w_id"), {"w_id": ward_id})
        if not ward_res.fetchone():
            raise HTTPException(status_code=404, detail=f"ward_id {ward_id} not found")

    try:
        contents = await file.read()
        raw_img = Image.open(io.BytesIO(contents))
        image = ImageOps.exif_transpose(raw_img).convert("RGB")  # Phase A3/H7 evidence: orient sideways phone uploads upright before inference
    except Exception as e:
        logger.error(f"Failed to decode uploaded image: {e}")
        raise HTTPException(status_code=400, detail="Invalid image file format")

    model = get_yolo_model()

    # Time waste model inference
    t_waste_start = time.perf_counter()
    # Raw pre-filtering detection count (at conf=0.01) to log flood metrics
    raw_results = model.predict(image, conf=0.01, verbose=False)[0]
    raw_detection_count = len(raw_results.boxes)

    # Post-filtering detections using effective threshold (conf=effective_conf)
    filtered_results = model.predict(image, conf=effective_conf, verbose=False)[0]
    t_waste_ms = (time.perf_counter() - t_waste_start) * 1000.0
    img_w, img_h = image.size

    # Stock YOLOv8n Veto Inference (fail open on error)
    veto_boxes = []
    t_veto_start = time.perf_counter()
    try:
        veto_model = get_veto_model()
        if veto_model is not None:
            v_res = veto_model.predict(image, conf=0.25, verbose=False)[0]
            for vb in v_res.boxes:
                cid = int(vb.cls[0].item())
                if cid in VEHICLE_CLASSES or cid in PERSON_CLASSES:
                    cname = veto_model.names.get(cid, str(cid))
                    cconf = round(float(vb.conf[0].item()), 4)
                    cxy = [round(x, 2) for x in vb.xyxy[0].tolist()]
                    veto_boxes.append({
                        "cls_id": cid,
                        "cls_name": cname,
                        "conf": cconf,
                        "xyxy": cxy
                    })
    except Exception as e:
        logger.warning(f"Veto model prediction failed, failing open: {e}")
        veto_boxes = []
    t_veto_ms = (time.perf_counter() - t_veto_start) * 1000.0

    detections = []
    for box in filtered_results.boxes:
        cls_id = int(box.cls[0].item())
        conf_score = round(float(box.conf[0].item()), 4)
        xyxy = [round(x, 2) for x in box.xyxy[0].tolist()]
        cls_name = model.names.get(cls_id, str(cls_id))
        review_status, metrics = classify_detection(cls_name, conf_score, xyxy, img_w, img_h)
        review_reason = metrics.get("review_reason")
        veto_class = None
        veto_conf = None

        # 1. Vehicle containment veto: vehicle conf >= 0.40, containment fraction >= 0.80
        # Veto -> "rejected", reason "vehicle_overlap"
        for vb in veto_boxes:
            if vb["cls_id"] in VEHICLE_CLASSES and vb["conf"] >= 0.40:
                if compute_containment(xyxy, vb["xyxy"]) >= 0.80:
                    review_status = "rejected"
                    review_reason = "vehicle_overlap"
                    veto_class = vb["cls_name"]
                    veto_conf = vb["conf"]
                    break

        # 2. Person overlap: person conf >= 0.25, center in box or containment >= 0.50
        # Detection cannot be "accepted"; downgrade to "needs_review", reason "person_overlap". Never delete.
        if review_status == "accepted":
            for vb in veto_boxes:
                if vb["cls_id"] in PERSON_CLASSES and vb["conf"] >= 0.25:
                    if center_in_box(xyxy, vb["xyxy"]) or compute_containment(xyxy, vb["xyxy"]) >= 0.50:
                        review_status = "needs_review"
                        review_reason = "person_overlap"
                        veto_class = vb["cls_name"]
                        veto_conf = vb["conf"]
                        break

        det_dict = {
            "class_id": cls_id,
            "class_name": cls_name,
            "confidence": conf_score,
            "bbox": xyxy,
            "review_status": review_status,
            "review_reason": review_reason
        }
        if veto_class is not None:
            det_dict["veto_class"] = veto_class
            det_dict["veto_conf"] = veto_conf

        detections.append(det_dict)

    # Sort descending by confidence score
    detections.sort(key=lambda x: x["confidence"], reverse=True)

    # Hard cap at top 10 candidates
    all_top_detections = detections[:10]

    # Exclude rejected detections from the main response list returned to frontend
    surviving_detections = [d for d in all_top_detections if d["review_status"] != "rejected"]
    rejected_count = sum(1 for d in all_top_detections if d["review_status"] == "rejected")

    top_detection_class = surviving_detections[0]["class_name"] if surviving_detections else (
        all_top_detections[0]["class_name"] if all_top_detections else None
    )
    max_confidence = surviving_detections[0]["confidence"] if surviving_detections else (
        all_top_detections[0]["confidence"] if all_top_detections else None
    )

    # Log to detection_log table (all top detections logged for audit/transparency)
    log_entry = DetectionLog(
        ward_id=ward_id,
        filename=file.filename,
        conf_threshold=effective_conf,
        raw_detection_count=raw_detection_count,
        final_detection_count=len(surviving_detections),
        top_detection_class=top_detection_class,
        max_confidence=max_confidence,
        detections_json=json.dumps(all_top_detections)
    )
    db.add(log_entry)
    await db.commit()
    await db.refresh(log_entry)

    t_total_ms = (time.perf_counter() - t_total_start) * 1000.0
    logger.info(
        f"/api/detect timings for {file.filename}: waste={t_waste_ms:.2f}ms, veto={t_veto_ms:.2f}ms, total={t_total_ms:.2f}ms"
    )

    return {
        "status": "success",
        "log_id": log_entry.id,
        "filename": file.filename,
        "ward_id": ward_id,
        "conf_threshold": effective_conf,
        "raw_detection_count": raw_detection_count,
        "final_detection_count": len(surviving_detections),
        "rejected_count": rejected_count,
        "detections": surviving_detections,
        "timing_ms": {
            "waste_ms": round(t_waste_ms, 2),
            "veto_ms": round(t_veto_ms, 2),
            "total_ms": round(t_total_ms, 2)
        }
    }

@router.get("/metadata/boundary")
async def get_boundary_metadata(db: AsyncSession = Depends(get_db)):
    res = await db.execute(text("SELECT dataset_name, delimitation_year, total_wards, source_file, version_tag, description FROM boundary_metadata WHERE dataset_name = 'bbmp_wards'"))
    row = res.mappings().fetchone()
    if not row:
        return {
            "dataset_name": "bbmp_wards",
            "delimitation_year": 2015,
            "total_wards": 198,
            "source_file": "bbmp_198_wards_2015.kml",
            "version_tag": "BBMP-198-2015",
            "description": "Official 198-ward boundary delimitation for Bruhat Bengaluru Mahanagara Palike (2015 notification)."
        }
    return dict(row)

@router.get("/validation/label-precision")
async def get_label_precision():
    json_path = BASE_DIR / "validation" / "label_precision.json"
    if json_path.exists():
        try:
            return json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.error(f"Error reading label_precision.json: {e}")
    return {
        "status": "pending",
        "labeled_count": 0,
        "total_sample": 200,
        "precision": None,
        "ci_lower": None,
        "ci_upper": None,
        "message": "Annotation pending: 0 of 200 sample grievances labeled."
    }

@router.get("/metadata/known-gaps")
async def get_known_gaps():
    gaps_path = BASE_DIR / "validation" / "known_gaps.json"
    if gaps_path.exists():
        try:
            return json.loads(gaps_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.error(f"Error reading known_gaps.json: {e}")
    return {
        "boundary_specification": {
            "delimitation": "BBMP 198-Ward Delimitation (2015)",
            "source_file": "bbmp_198_wards_2015.kml",
            "total_wards": 198
        },
        "gaps": []
    }



