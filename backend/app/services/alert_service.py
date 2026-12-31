"""WasteScope Municipal Advisory Alert Service.

Generates monthly municipal advisory digests for Bengaluru civic authorities based on
existing XGBoost risk forecasting, top-25% flagging, and SHAP feature attributions.

Strict Compliance Rules:
1. One digest per month, built from existing risk, flagging, and SHAP logic (do not re-score).
2. First and mandatory disclaimer:
   "Advisory watch list, not a confirmed overflow. Scores rank wards by expected complaint surge next month
    and are not calibrated probabilities. On the project's locked test the model was not distinguishable from chance,
    so each ward needs a human check before action."
3. Never describe a flagged ward as a confirmed dumping site.
4. Aggregate complaint counts only (no grievance text, staff remarks, phone numbers, names, or emails).
5. Ward routing to 369 wards is BLOCKED. Delimitation is 198 legacy wards (2015 standard).
6. Recommended action is strictly "field inspection".
"""
import hashlib
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Set

import joblib
import numpy as np
import pandas as pd

try:
    import shap
except ImportError:
    shap = None

from app.core.config import settings
from app.services.profile_service import PROFILE_NOTICE, compute_ward_profiles, window_months_ending

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "tabular_baseline_xgb.joblib"
CSV_PATH = BASE_DIR / "data" / "ward_monthly_features.csv"

TEST_ONLY_NOTICE_LINE = "TEST ONLY, not an official notice."
SHORT_ALERT_ADVISORY_LINE = "Advisory only. Please check on site."
UNUSUALLY_LARGE_NOTE_LINE = "* Unusually large (over 5x its usual level): check the source data."
MAX_SHORT_EMAIL_CHARS = 400
MAX_SHORT_EMAIL_LINES = 5


def compute_ward_spike_tag_from_prior(c_val: float, prior_counts: List[float]) -> Dict[str, Any]:
    """Compute unusually_large spike tag from M-11..M-1 garbage complaint counts."""
    valid = [float(v) for v in prior_counts if v is not None and not pd.isna(v)]
    prior_n = len(valid)
    m_val = float(np.median(valid)) if prior_n > 0 else None
    is_spike = False
    if prior_n >= 6 and m_val is not None:
        floor_m = max(m_val, 1.0)
        is_spike = bool(float(c_val) >= 100.0 and float(c_val) > 5.0 * floor_m)
    return {
        "unusually_large": is_spike,
        "tag": "unusually_large" if is_spike else None,
        "c": int(round(float(c_val))),
        "m": round(m_val, 2) if m_val is not None else None,
        "prior_months_count": prior_n,
    }

SUBCATEGORY_SHORT_NAMES = {
    "Garbage vehicle not arrived": "vehicle not arrived",
    "Garbage dump": "dump",
    "Sweeping not done": "sweeping",
    "Garbage dumping in vacant sites": "vacant site",
    "Dead animal(s)": "dead animal",
    "Burning of Garbage in Open Space": "burning",
    "Public dustbins not cleaned": "dustbin",
    "Garbage nuisance while transporting": "transport nuisance",
    "Garbage transfer not as per norms & area not kept clean": "transfer norms",
    "Garbage Near Railway Tracks": "railway tracks",
    "Segregation of waste is not done": "segregation",
    "Complaint against SW collector/ SWM official for violation of SWM Rules": "SWM rule violation",
    "Others": "others",
}

MANDATORY_DISCLAIMER = (
    "Advisory watch list, not a confirmed overflow. Scores rank wards by expected complaint surge next month "
    "and are not calibrated probabilities. On the project's locked test the model was not distinguishable from chance, "
    "so each ward needs a human check before action."
)

BOUNDARY_DELIMITATION_NOTICE = (
    "Delimitation Notice: Alerts are scored and reported against the 198 legacy BBMP ward boundaries "
    "(2015 standard, bbmp_198_wards_2015.kml). The Greater Bengaluru Authority (GBA) delimitation "
    "encompasses 369 wards across 5 corporations. Ward-level routing to current 369 wards is BLOCKED "
    "because no official government crosswalk standard is available in the project."
)

DATA_COVERAGE_WARNING = (
    "Data Coverage Warning: Wards #3 (Atturu) and #65 (Kadu Malleshwar) have zero linked grievances in all 24 months. "
    "Source grievance locality names 'Someshwara' (4,718 records) and 'Subedarapalya' (767 records) are not present "
    "in the 198-ward (2015) delimitation; grievance records lack coordinates or sub-division fields and are stored "
    "with ward_name_canonical = NULL to prevent arbitrary spatial attribution (see GAP-01 in known_gaps.json). "
    "These wards are excluded from ranking and alerts."
)

RECOMMENDED_ACTION = "field inspection"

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

# Regex patterns for forbidden PII / unstructured text verification
PHONE_REGEX = re.compile(r'(?:\+91|91|0)?[6-9]\d{9}')
EMAIL_REGEX = re.compile(r'[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+')


def generate_alert_reference(period: str, recipient: str) -> str:
    """Generate a unique reference string for the alert digest."""
    clean_period = period.replace("-", "")
    h = hashlib.sha256(f"{period}:{recipient}:{uuid.uuid4()}".encode("utf-8")).hexdigest()[:6].upper()
    return f"WS-ADV-{clean_period}-{h}"


class AlertContentBuilder:
    """Builds and validates the structured monthly advisory digest."""

    def __init__(self, model=None, explainer=None):
        self._model = model
        self._explainer = explainer

    def get_model(self):
        if self._model is None:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
            self._model = joblib.load(MODEL_PATH)
        return self._model

    def get_explainer(self):
        if self._explainer is None:
            model = self.get_model()
            xgb = model
            if hasattr(model, "named_steps"):
                xgb = model.named_steps.get("classifier", model)
            if shap is None:
                raise RuntimeError("SHAP library is not available")
            self._explainer = shap.TreeExplainer(xgb)
        return self._explainer

    def load_all_feature_data(self) -> pd.DataFrame:
        """Load full multi-month feature dataset from CSV source."""
        if not CSV_PATH.exists():
            raise FileNotFoundError(f"Features dataset missing at {CSV_PATH}")
        return pd.read_csv(CSV_PATH)

    def load_feature_data(self, year: int, month: int) -> pd.DataFrame:
        """Load feature data from CSV source or DB records."""
        df = self.load_all_feature_data()
        period_df = df[(df["year"] == year) & (df["month"] == month)].copy()
        if period_df.empty:
            raise ValueError(f"No records found for period {year}-{month:02d}")
        return period_df

    @staticmethod
    def _is_dq_true(val: Any) -> bool:
        if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
            return False
        if isinstance(val, str):
            return val.strip().lower() == "true"
        return bool(val)

    @staticmethod
    def _compute_ward_subcat_breakdown(
        ward_id: int,
        year: int,
        month: int,
        df_subcat: Optional[pd.DataFrame],
    ) -> List[Dict[str, Any]]:
        """Compute top-2 positive sub-category jumps vs prior 3-month average (no invented remainder)."""
        if df_subcat is None or df_subcat.empty:
            return []

        w_df = df_subcat[df_subcat["ward_id"] == ward_id]
        if w_df.empty:
            return []

        cur_rows = w_df[(w_df["year"] == year) & (w_df["month"] == month)]
        cur_map = {str(r["sub_category"]): int(r["complaints"]) for _, r in cur_rows.iterrows()}

        prev_periods = []
        py, pm = year, month
        for _ in range(3):
            pm -= 1
            if pm == 0:
                py -= 1
                pm = 12
            prev_periods.append((py, pm))

        prev_mask = pd.Series(False, index=w_df.index)
        for py_i, pm_i in prev_periods:
            prev_mask = prev_mask | ((w_df["year"] == py_i) & (w_df["month"] == pm_i))
        prev_rows = w_df[prev_mask]
        prev_sum_map: Dict[str, int] = {}
        for _, r in prev_rows.iterrows():
            cat = str(r["sub_category"])
            prev_sum_map[cat] = prev_sum_map.get(cat, 0) + int(r["complaints"])

        all_cats = set(cur_map.keys()) | set(prev_sum_map.keys())
        diffs: List[Dict[str, Any]] = []
        for cat in all_cats:
            cur_val = cur_map.get(cat, 0)
            prev_avg = prev_sum_map.get(cat, 0) / 3.0
            diff = cur_val - prev_avg
            diff_rounded = int(round(diff))
            if diff > 0 and diff_rounded > 0:
                diffs.append({
                    "sub_category": cat,
                    "short_name": SUBCATEGORY_SHORT_NAMES.get(cat, cat.lower()),
                    "diff": round(diff, 2),
                    "diff_rounded": diff_rounded,
                })

        diffs.sort(key=lambda x: (-x["diff"], x["short_name"]))
        return diffs[:2]

    def compute_jump_alert(
        self,
        year: int,
        month: int,
        df_all: Optional[pd.DataFrame] = None,
        jump_ratio: Optional[float] = None,
        min_jump: Optional[float] = None,
        max_wards_listed: Optional[int] = None,
        min_wards_for_email: Optional[int] = None,
        prev_alert_ward_ids: Optional[Set[int]] = None,
        sent_email_ward_ids_by_period: Optional[Dict[Tuple[int, int], Set[int]]] = None,
        test_mode: Optional[bool] = None,
        df_subcat: Optional[pd.DataFrame] = None,
        chronic_ward_ids: Optional[Set[int]] = None,
    ) -> Dict[str, Any]:
        """Compute monthly jump-based email alert criteria without modifying model scoring.

        A ward qualifies when:
        - c >= ALERT_JUMP_RATIO * b
        - c - b >= ALERT_MIN_JUMP
        - ward has no data-quality caution (data_quality_flag false, has_grievance_data true, b not null)
        - ward was not listed in an actually sent previous month's email (or, in replay/dry-run,
          in a previous month that met ALERT_MIN_WARDS_FOR_EMAIL)
        """
        ratio = float(settings.ALERT_JUMP_RATIO if jump_ratio is None else jump_ratio)
        min_j = float(settings.ALERT_MIN_JUMP if min_jump is None else min_jump)
        max_w = int(settings.ALERT_MAX_WARDS_LISTED if max_wards_listed is None else max_wards_listed)
        min_wards = int(settings.ALERT_MIN_WARDS_FOR_EMAIL if min_wards_for_email is None else min_wards_for_email)
        is_test = bool(settings.ALERT_TEST_MODE if test_mode is None else test_mode)

        if df_all is None:
            df_all = self.load_all_feature_data()
        else:
            df_all = df_all.copy()

        period_str = f"{year}-{month:02d}"
        if df_all.empty or df_all[(df_all["year"] == year) & (df_all["month"] == month)].empty:
            raise ValueError(f"No records found for period {period_str}")

        # Wards with 0 total complaints across all available rows (e.g. wards 3 and 65) lack grievance coverage
        if "total_complaints" in df_all.columns:
            ward_totals = df_all.groupby("ward_id")["total_complaints"].sum()
            no_data_wards = set(ward_totals[ward_totals <= 0].index.astype(int)) | {3, 65}
        else:
            no_data_wards = {3, 65}

        def _eval_month(yr: int, mo: int, suppressed_ids: Set[int]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
            mdf = df_all[(df_all["year"] == yr) & (df_all["month"] == mo)]
            qualifying: List[Dict[str, Any]] = []
            for _, row in mdf.iterrows():
                wid = int(row["ward_id"])
                if wid in no_data_wards or wid in suppressed_ids:
                    continue
                if "has_grievance_data" in row and not bool(row["has_grievance_data"]):
                    continue
                if self._is_dq_true(row.get("data_quality_flag", False)):
                    continue
                c_val = row.get("garbage_complaints")
                b_val = row.get("garbage_complaints_3mo_avg")
                if pd.isna(c_val) or pd.isna(b_val):
                    continue
                c_num = float(c_val)
                b_num = float(b_val)
                jump = c_num - b_num
                if c_num >= ratio * b_num and jump >= min_j:
                    qualifying.append({
                        "ward_id": wid,
                        "ward_name": str(row["ward_name"]),
                        "garbage_complaints": int(round(c_num)),
                        "garbage_complaints_3mo_avg": round(b_num, 2),
                        "jump": round(jump, 2),
                        "jump_rounded": int(round(jump)),
                    })
            qualifying.sort(key=lambda x: (-x["jump"], x["ward_id"]))
            listed = qualifying[:max_w]
            return qualifying, listed

        if prev_alert_ward_ids is not None:
            qualifying, listed = _eval_month(year, month, set(prev_alert_ward_ids))
        else:
            # Walk chronologically up to (year, month) to determine previous month's listed wards
            periods = sorted(
                {(int(r.year), int(r.month)) for r in df_all[["year", "month"]].drop_duplicates().itertuples(index=False)}
            )
            prev_listed: Set[int] = set()
            prev_ym: Optional[Tuple[int, int]] = None
            qualifying, listed = [], []
            for yr, mo in periods:
                if (yr, mo) > (year, month):
                    break
                expected_prev = (yr - 1, 12) if mo == 1 else (yr, mo - 1)
                suppressed = prev_listed if prev_ym == expected_prev else set()
                cur_qual, cur_listed = _eval_month(yr, mo, suppressed)
                if (yr, mo) == (year, month):
                    qualifying, listed = cur_qual, cur_listed
                    break
                if sent_email_ward_ids_by_period is not None and (yr, mo) in sent_email_ward_ids_by_period:
                    prev_listed = set(sent_email_ward_ids_by_period[(yr, mo)])
                elif len(cur_qual) >= min_wards:
                    prev_listed = {w["ward_id"] for w in cur_listed}
                else:
                    prev_listed = set()
                prev_ym = (yr, mo)

        total_qualifying = len(qualifying)
        has_alert = total_qualifying > 0
        would_send = total_qualifying >= min_wards
        total_wards_in_month = int(
            df_all[(df_all["year"] == year) & (df_all["month"] == month)]["ward_id"].nunique()
        ) or 198
        city_wide_rise = total_qualifying >= 40

        if chronic_ward_ids is None:
            try:
                prof = compute_ward_profiles(
                    df_monthly=df_all,
                    df_subcat=df_subcat if df_subcat is not None else pd.DataFrame(),
                    target_year=year,
                    target_month=month,
                )
                chronic_ids = {
                    int(w["ward_id"])
                    for w in prof.get("wards", [])
                    if w.get("chronic_class") == "chronic"
                }
            except Exception:
                chronic_ids = set()
        else:
            chronic_ids = set(chronic_ward_ids)

        if has_alert:
            prior_11 = window_months_ending(year, month, 12)[:11]
            prior_lookup: Dict[Tuple[int, int, int], float] = {}
            if not df_all.empty:
                prior_set = set(prior_11)
                for row in df_all[["ward_id", "year", "month", "garbage_complaints"]].itertuples(index=False):
                    ym = (int(row.year), int(row.month))
                    if ym in prior_set and not pd.isna(row.garbage_complaints):
                        prior_lookup[(int(row.ward_id), ym[0], ym[1])] = float(row.garbage_complaints)

            for w in qualifying:
                wid = int(w["ward_id"])
                p_vals = [
                    prior_lookup[(wid, py, pm)]
                    for (py, pm) in prior_11
                    if (wid, py, pm) in prior_lookup
                ]
                spike_info = compute_ward_spike_tag_from_prior(float(w["garbage_complaints"]), p_vals)
                w["c"] = spike_info["c"]
                w["m"] = spike_info["m"]
                w["unusually_large"] = spike_info["unusually_large"]
                w["tag"] = spike_info["tag"]
                w["prior_months_count"] = spike_info["prior_months_count"]

            for w in listed:
                w["is_chronic"] = w["ward_id"] in chronic_ids
                w["breakdown"] = self._compute_ward_subcat_breakdown(
                    ward_id=w["ward_id"],
                    year=year,
                    month=month,
                    df_subcat=df_subcat,
                )
            if would_send:
                subject, body, final_listed, more_count = format_short_alert_email(
                    year=year,
                    month=month,
                    listed_wards=listed,
                    total_qualifying=total_qualifying,
                    test_mode=is_test,
                    total_wards=total_wards_in_month,
                )
                msg_text = None
                email_preview_text = f"Subject: {subject}\n{body}"
            else:
                subject = ""
                body = ""
                final_listed = list(listed)
                more_count = max(0, total_qualifying - len(final_listed))
                msg_text = f"No email: {total_qualifying} ward(s) jumped, below the minimum of {min_wards}."
                email_preview_text = msg_text
        else:
            subject = ""
            body = ""
            final_listed = []
            more_count = 0
            msg_text = f"no alert for {period_str}"
            email_preview_text = f"No email: 0 ward(s) jumped, below the minimum of {min_wards}."

        return {
            "reporting_period": period_str,
            "has_alert": has_alert,
            "would_send": would_send,
            "min_wards_for_email": min_wards,
            "city_wide_rise": city_wide_rise,
            "total_wards": total_wards_in_month,
            "message": msg_text,
            "email_preview_text": email_preview_text,
            "total_qualifying": total_qualifying,
            "tagged_qualifying_count": sum(1 for w in qualifying if w.get("unusually_large")),
            "qualifying_wards": qualifying,
            "listed_wards": final_listed,
            "more_count": more_count,
            "subject": subject,
            "body": body,
            "test_mode": is_test,
            "notice": PROFILE_NOTICE,
            "thresholds": {
                "jump_ratio": ratio,
                "min_jump": min_j,
                "max_wards_listed": max_w,
                "min_wards_for_email": min_wards,
            },
        }

    def compute_digest_content(
        self,
        year: int,
        month: int,
        recipient: str,
        df_period: Optional[pd.DataFrame] = None,
        df_all: Optional[pd.DataFrame] = None,
        df_subcat: Optional[pd.DataFrame] = None,
        min_wards_for_email: Optional[int] = None,
        sent_email_ward_ids_by_period: Optional[Dict[Tuple[int, int], Set[int]]] = None,
    ) -> Dict[str, Any]:
        """Compute the full compliant monthly digest payload."""
        if df_all is None and df_period is None:
            df_all = self.load_all_feature_data()
        if df_period is None:
            df_period = df_all[(df_all["year"] == year) & (df_all["month"] == month)].copy()
            if df_period.empty:
                raise ValueError(f"No records found for period {year}-{month:02d}")

        reporting_period = f"{year}-{month:02d}"
        next_year = year + 1 if month == 12 else year
        next_month = 1 if month == 12 else month + 1
        forecast_period = f"{next_year}-{next_month:02d}"

        df_period = df_period.copy()
        df_period["has_grievance_data"] = ~df_period["ward_id"].isin([3, 65])
        valid_mask = df_period["has_grievance_data"] == True

        weather_missing = (
            df_period["monthly_rainfall_mm"].isna().any()
            or df_period["monthly_avg_temp_c"].isna().any()
        )

        flagged_wards_list: List[Dict[str, Any]] = []
        if not weather_missing:
            model = self.get_model()
            explainer = self.get_explainer()

            X_all = df_period[FEATURE_COLS].fillna(0.0)
            raw_probs = model.predict_proba(X_all)[:, 1]
            df_period["predicted_probability"] = raw_probs

            # Flag top 25% of eligible wards (49 wards out of 196)
            valid_indices = df_period[valid_mask].index
            top_k = max(1, int(np.ceil(0.25 * len(valid_indices))))
            top_indices = set(df_period.loc[valid_indices, "predicted_probability"].nlargest(top_k).index)
            df_period["is_flagged"] = df_period.index.isin(top_indices) & df_period["has_grievance_data"]

            # Sort flagged wards by descending score
            flagged_df = df_period[df_period["is_flagged"]].sort_values("predicted_probability", ascending=False).copy()

            # Compute SHAP explanations for flagged wards
            X_flagged = flagged_df[FEATURE_COLS].fillna(0.0)
            shap_res = explainer(X_flagged)
            shap_values = shap_res.values
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]

            for idx, (original_idx, row) in enumerate(flagged_df.iterrows(), start=1):
                row_shap = shap_values[idx - 1]
                feature_contributions = []
                for col, val, s_val in zip(FEATURE_COLS, X_flagged.loc[original_idx], row_shap):
                    s_float = round(float(s_val), 4)
                    feature_contributions.append({
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "value": round(float(val), 2),
                        "shap_value": s_float,
                        "abs_shap": abs(s_float),
                        "direction": "up" if s_float > 0 else "down"
                    })

                feature_contributions.sort(key=lambda x: x["abs_shap"], reverse=True)
                top_3_drivers = feature_contributions[:3]
                for d in top_3_drivers:
                    d.pop("abs_shap", None)

                # Caution notices
                cautions = []
                avg_3mo = float(row.get("garbage_complaints_3mo_avg", 0.0) or 0.0)
                if avg_3mo <= 15.0:
                    cautions.append("low_baseline_volume")

                dq_flag = self._is_dq_true(row.get("data_quality_flag", False))
                if dq_flag:
                    cautions.append("data_quality_anomaly")

                garbage_now = int(row.get("garbage_complaints", 0) or 0)
                garbage_prev = int(row.get("garbage_complaints_prev_month", 0) or 0)
                total_comp = int(row.get("total_complaints", 0) or 0)
                res_rate = float(row.get("resolution_rate", 0.0) or 0.0)

                score_val = round(float(row["predicted_probability"]), 4)

                flagged_wards_list.append({
                    "rank": idx,
                    "legacy_ward_id": int(row["ward_id"]),
                    "legacy_ward_name": str(row["ward_name"]),
                    "surge_score_uncalibrated": score_val,
                    "top_shap_drivers": top_3_drivers,
                    "cautions": cautions,
                    "aggregate_metrics": {
                        "garbage_complaints_current_month": garbage_now,
                        "garbage_complaints_prev_month": garbage_prev,
                        "garbage_complaints_3mo_avg": round(avg_3mo, 2),
                        "total_civic_complaints": total_comp,
                        "resolution_rate": round(res_rate, 4)
                    },
                    "recommended_action": RECOMMENDED_ACTION
                })

        alert_ref = generate_alert_reference(reporting_period, recipient)

        alert_summary = self.compute_jump_alert(
            year=year,
            month=month,
            df_all=df_all if df_all is not None else df_period,
            df_subcat=df_subcat,
            min_wards_for_email=min_wards_for_email,
            sent_email_ward_ids_by_period=sent_email_ward_ids_by_period,
        )

        content = {
            "fixed_disclaimer": MANDATORY_DISCLAIMER,
            "alert_reference": alert_ref,
            "reporting_period": reporting_period,
            "forecast_period": forecast_period,
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "recipient": recipient,
            "boundary_standard": "BBMP-198-2015 (bbmp_198_wards_2015.kml)",
            "delimitation_notice": BOUNDARY_DELIMITATION_NOTICE,
            "data_coverage_warning": DATA_COVERAGE_WARNING,
            "score_available": not weather_missing,
            "score_status": "available" if not weather_missing else "not available",
            "reason": None if not weather_missing else "weather not available for this month",
            "total_legacy_wards": len(df_period),
            "eligible_wards_count": int(valid_mask.sum()),
            "flagged_wards_count": len(flagged_wards_list),
            "flagged_wards": flagged_wards_list,
            "alert_summary": alert_summary,
        }

        # Strict security and privacy verification: ensure no forbidden fields or PII exist
        self.assert_no_forbidden_fields(content)

        return content

    @staticmethod
    def assert_no_forbidden_fields(data: Any, path: str = "root"):
        """Verify that the digest payload strictly contains no PII, no grievance text, and no staff remarks."""
        forbidden_key_names = {
            "grievance_text", "complaint_text", "description", "staff_remarks",
            "citizen_name", "phone_number", "caller_id", "email_address",
            "resident_name", "officer_name", "personal_info"
        }

        if isinstance(data, dict):
            for k, v in data.items():
                if k.lower() in forbidden_key_names:
                    raise ValueError(f"Forbidden field '{k}' detected at path '{path}.{k}'")
                AlertContentBuilder.assert_no_forbidden_fields(v, f"{path}.{k}")
        elif isinstance(data, list):
            for i, item in enumerate(data):
                AlertContentBuilder.assert_no_forbidden_fields(item, f"{path}[{i}]")
        elif isinstance(data, str):
            # Check for phone numbers
            if PHONE_REGEX.search(data):
                raise ValueError(f"Possible phone number detected in string at path '{path}': {data}")


def _format_ward_entry(
    w: Dict[str, Any],
    include_chronic: bool,
    include_breakdown: bool,
    include_spike_star: bool = False,
) -> str:
    chronic_tag = " (chronic)" if (include_chronic and w.get("is_chronic")) else ""
    star = "*" if (include_spike_star and w.get("unusually_large")) else ""
    bd = (w.get("breakdown") or []) if include_breakdown else []
    if bd:
        bd_txt = ", ".join(f"{b['short_name']} +{b['diff_rounded']}" for b in bd)
        return f"Ward {w['ward_id']} {w['ward_name']}{chronic_tag} (+{w['jump_rounded']}: {bd_txt}){star}"
    return f"Ward {w['ward_id']} {w['ward_name']}{chronic_tag} (+{w['jump_rounded']}){star}"


def _wrap_short_body(list_line: str, is_test: bool, include_spike_note: bool = False) -> str:
    lines: List[str] = []
    if is_test:
        lines.append(TEST_ONLY_NOTICE_LINE)
    lines.append(list_line)
    lines.append(SHORT_ALERT_ADVISORY_LINE)
    if include_spike_note:
        lines.append(UNUSUALLY_LARGE_NOTE_LINE)
    return "\n".join(lines)


def format_short_alert_email(
    year: int,
    month: int,
    listed_wards: List[Dict[str, Any]],
    total_qualifying: int,
    test_mode: Optional[bool] = None,
    total_wards: int = 198,
    city_wide_threshold: int = 40,
) -> Tuple[str, str, List[Dict[str, Any]], int]:
    """Format short plain-text email subject and body (<= 5 lines, <= 400 chars)."""
    is_test = bool(settings.ALERT_TEST_MODE if test_mode is None else test_mode)
    period_label = datetime(year, month, 1).strftime("%b %Y")
    ward_word = "ward" if total_qualifying == 1 else "wards"
    subject_core = f"WasteScope alert: {total_qualifying} {ward_word}, {period_label}"
    subject = f"[TEST] {subject_core}" if is_test else subject_core

    if total_qualifying >= city_wide_threshold:
        # City-wide rise: unchanged format
        base_shown = list(listed_wards[:3])
        for k in range(len(base_shown), 0, -1):
            sub_shown = base_shown[:k]
            combos = [
                (True, True),
                (False, True),
                (True, False),
                (False, False),
            ]
            for inc_chr, inc_bd in combos:
                items = ", ".join(_format_ward_entry(w, inc_chr, inc_bd, False) for w in sub_shown)
                list_line = (
                    f"Complaints rose in {total_qualifying} of {total_wards} wards this month (city-wide rise). "
                    f"Largest: {items}."
                )
                body = _wrap_short_body(list_line, is_test, False)
                if len(body) <= MAX_SHORT_EMAIL_CHARS:
                    return subject, body, sub_shown, max(0, total_qualifying - len(sub_shown))
        sub_shown = base_shown[:1]
        items = ", ".join(_format_ward_entry(w, False, False, False) for w in sub_shown)
        list_line = f"Complaints rose in {total_qualifying} of {total_wards} wards this month (city-wide rise). Largest: {items}."
        return subject, _wrap_short_body(list_line, is_test, False), sub_shown, max(0, total_qualifying - len(sub_shown))

    shown = list(listed_wards)
    while True:
        more_count = max(0, total_qualifying - len(shown))
        more_suffix = f" (+{more_count} more on the dashboard)" if more_count > 0 else ""
        has_tagged = any(bool(w.get("unusually_large")) for w in shown)

        if not has_tagged:
            items_chr = ", ".join(_format_ward_entry(w, True, True, False) for w in shown)
            body_chr = _wrap_short_body(f"Complaints jumped this month: {items_chr}{more_suffix}.", is_test, False)
            if len(body_chr) <= MAX_SHORT_EMAIL_CHARS:
                return subject, body_chr, shown, more_count

            items_plain = ", ".join(_format_ward_entry(w, False, True, False) for w in shown)
            body_plain = _wrap_short_body(f"Complaints jumped this month: {items_plain}{more_suffix}.", is_test, False)
            if len(body_plain) <= MAX_SHORT_EMAIL_CHARS or len(shown) <= 1:
                return subject, body_plain, shown, more_count

            shown = shown[:-1]
            continue

        # At least one shown ward is tagged unusually_large: drop last listed ward before dropping the note
        for inc_chr, inc_bd in ((True, True), (False, True)):
            items = ", ".join(_format_ward_entry(w, inc_chr, inc_bd, True) for w in shown)
            body = _wrap_short_body(f"Complaints jumped this month: {items}{more_suffix}.", is_test, True)
            if len(body) <= MAX_SHORT_EMAIL_CHARS and len(body.splitlines()) <= MAX_SHORT_EMAIL_LINES:
                return subject, body, shown, more_count

        if len(shown) > 1:
            shown = shown[:-1]
            continue

        # Single ward still > 400 chars with breakdown: drop breakdown while keeping the note
        items_nb = ", ".join(_format_ward_entry(w, False, False, True) for w in shown)
        body_nb = _wrap_short_body(f"Complaints jumped this month: {items_nb}{more_suffix}.", is_test, True)
        if len(body_nb) <= MAX_SHORT_EMAIL_CHARS and len(body_nb.splitlines()) <= MAX_SHORT_EMAIL_LINES:
            return subject, body_nb, shown, more_count

        # Ultimate fallback if even 1 ward plain + note exceeds 400 chars
        return subject, _wrap_short_body(f"Complaints jumped this month: {items_nb}{more_suffix}.", is_test, False), shown, more_count


def format_digest_as_text(digest_data: Dict[str, Any]) -> str:
    """Format structured digest content as clean plain text suitable for email transmission."""
    lines = []
    lines.append("=" * 80)
    lines.append("WASTESCOPE MUNICIPAL ADVISORY ALERT DIGEST")
    lines.append("=" * 80)
    lines.append("")
    lines.append("CRITICAL NOTICE & DISCLAIMER:")
    lines.append(digest_data["fixed_disclaimer"])
    lines.append("")
    lines.append("-" * 80)
    lines.append(f"Alert Reference : {digest_data['alert_reference']}")
    lines.append(f"Reporting Period: {digest_data['reporting_period']}")
    lines.append(f"Forecast Period : {digest_data['forecast_period']}")
    lines.append(f"Boundary Basis  : {digest_data['boundary_standard']}")
    if digest_data.get("score_available") is False:
        lines.append(f"Score Status    : not available ({digest_data.get('reason') or 'weather not available for this month'})")
    lines.append(f"Flagged Wards   : {digest_data['flagged_wards_count']} (Top 25% of {digest_data['eligible_wards_count']} eligible wards)")
    lines.append("-" * 80)
    lines.append("")
    lines.append("DELIMITATION & ROUTING STATUS:")
    lines.append(digest_data["delimitation_notice"])
    lines.append("")
    lines.append("DATA COVERAGE WARNING:")
    lines.append(digest_data["data_coverage_warning"])
    lines.append("")
    lines.append("=" * 80)
    lines.append("TOP FLAGGED WARDS - ADVISORY WATCH LIST")
    lines.append("=" * 80)
    lines.append(f"{'Rank':<5} {'Ward ID':<8} {'Ward Name':<28} {'Surge Score':<12} {'Recommended Action'}")
    lines.append("-" * 80)

    for w in digest_data.get("flagged_wards", []):
        r = w["rank"]
        wid = w["legacy_ward_id"]
        wname = w["legacy_ward_name"][:26]
        score = f"{w['surge_score_uncalibrated']:.4f}"
        action = w["recommended_action"]
        lines.append(f"{r:<5} #{wid:<7} {wname:<28} {score:<12} {action}")

        # Top 3 drivers
        drivers_str = ", ".join([f"{d['label']} ({d['direction']})" for d in w.get("top_shap_drivers", [])])
        lines.append(f"      Top Drivers: {drivers_str}")

        # Cautions if any
        cautions = w.get("cautions", [])
        if cautions:
            lines.append(f"      Cautions   : {', '.join(cautions)}")

        # Aggregate metrics
        m = w.get("aggregate_metrics", {})
        lines.append(
            f"      Aggregates : Garbage Complaints={m.get('garbage_complaints_current_month')}, "
            f"Prev Month={m.get('garbage_complaints_prev_month')}, 3-Mo Avg={m.get('garbage_complaints_3mo_avg')}, "
            f"Total Civic Complaints={m.get('total_civic_complaints')}, Resolution Rate={m.get('resolution_rate')}"
        )
        lines.append("")

    lines.append("=" * 80)
    lines.append("END OF ADVISORY DIGEST")
    lines.append("=" * 80)
    return "\n".join(lines)
