"""FastAPI Routes for WasteScope Municipal Advisory Alerts.

Enforces human-approval gating, duplicate prevention, allowlisting,
and auditable municipal advisory communication.
"""
import json
import logging
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple, Set
from datetime import datetime, timezone

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Body, Response
from pydantic import BaseModel, Field
from sqlalchemy import select, and_, desc, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import get_db
from app.db.models import MunicipalAlertDigest, MunicipalAlertAuditLog
from app.services.alert_service import (
    AlertContentBuilder,
    MANDATORY_DISCLAIMER,
    BOUNDARY_DELIMITATION_NOTICE,
    DATA_COVERAGE_WARNING,
    format_digest_as_text,
    format_short_alert_email,
    generate_alert_reference
)
from app.services.alert_dispatcher import (
    AlertDispatcher,
    ApprovalRequiredError,
    AllowlistViolationError,
    DuplicateDigestError,
    DispatchDisabledError,
    NoAlertError,
    is_recipient_allowlisted,
    sanitize_provider_response
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/alerts", tags=["alerts"])
BASE_DIR = Path(__file__).resolve().parents[2]
AUDIT_LOG_FILE = BASE_DIR / "logs" / "alert_audit.log"


def _write_no_alert_audit_line(period_str: str) -> str:
    """Write one audit-log line 'no alert for YYYY-MM' without inserting any outbox row."""
    line = f"no alert for {period_str}"
    logger.info(f"AUDIT: {line}")
    try:
        AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{ts} | NO_ALERT | {line}\n")
    except Exception as e:
        logger.warning(f"Failed to append audit file line: {e}")
    return line


def _write_skipped_below_min_audit_entry(period_str: str, q_count: int, min_wards: int) -> Dict[str, Any]:
    """Record an audit entry with status 'skipped: below minimum wards', Q count, no recipients, no content."""
    status_str = "skipped: below minimum wards"
    line = (
        f"{status_str} | period={period_str} | qualifying_wards={q_count} "
        f"| min_wards={min_wards} | recipients=0 | content=none"
    )
    logger.info(f"AUDIT: {line}")
    try:
        AUDIT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).isoformat()
        with open(AUDIT_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"{ts} | SKIPPED_BELOW_MIN | {line}\n")
    except Exception as e:
        logger.warning(f"Failed to append skipped audit file line: {e}")
    return {
        "status": status_str,
        "reporting_period": period_str,
        "qualifying_wards_count": q_count,
        "min_wards_for_email": min_wards,
        "recipients": [],
        "content": None,
        "line": line,
    }


async def _load_sent_email_wards_by_period(db: AsyncSession) -> Dict[Tuple[int, int], Set[int]]:
    """Return ward IDs actually listed in previously sent emails (Submitted/Delivered/Acknowledged)."""
    res = await db.execute(
        select(MunicipalAlertDigest).where(
            MunicipalAlertDigest.status.in_(["Submitted", "Delivered", "Acknowledged"])
        )
    )
    out: Dict[Tuple[int, int], Set[int]] = {}
    for digest in res.scalars().all():
        try:
            yr_s, mo_s = digest.reporting_period.split("-")
            ym = (int(yr_s), int(mo_s))
            content_obj = json.loads(digest.content_json) if digest.content_json else {}
            listed = ((content_obj.get("alert_summary") or {}).get("listed_wards") or [])
            ids = {int(w["ward_id"]) for w in listed if "ward_id" in w}
            if ids:
                out.setdefault(ym, set()).update(ids)
        except Exception:
            continue
    return out


async def _load_monthly_features_df(db: AsyncSession) -> pd.DataFrame:
    """Load ward monthly features joined with ward names directly from PostgreSQL."""
    q = text("""
        SELECT
            w.id AS ward_id,
            w.ward_name,
            wmf.year,
            wmf.month,
            wmf.population_density,
            wmf.road_density_km_per_km2,
            wmf.commercial_poi_density_per_km2,
            wmf.waste_facility_density_per_km2,
            wmf.ndvi_mean,
            wmf.ndbi_mean,
            wmf.garbage_complaints,
            wmf.garbage_complaints_prev_month,
            wmf.garbage_complaints_3mo_avg,
            wmf.total_complaints,
            wmf.resolution_rate,
            wmf.monthly_rainfall_mm,
            wmf.monthly_avg_temp_c,
            wmf.data_quality_flag
        FROM ward_monthly_features wmf
        JOIN ward w ON w.id = wmf.ward_id
        ORDER BY wmf.year ASC, wmf.month ASC, w.id ASC
    """)
    res = await db.execute(q)
    rows = res.mappings().fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


async def _load_subcategory_df(db: AsyncSession) -> pd.DataFrame:
    """Load ward_month_subcategory rows from PostgreSQL."""
    q = text("""
        SELECT ward_id, year, month, sub_category, complaints
        FROM ward_month_subcategory
        ORDER BY year ASC, month ASC, ward_id ASC
    """)
    res = await db.execute(q)
    rows = res.mappings().fetchall()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame([dict(r) for r in rows])


class GenerateDigestRequest(BaseModel):
    year: int = Field(..., description="Target year, e.g. 2024")
    month: int = Field(..., ge=1, le=12, description="Target month, 1-12")
    recipient: str = Field(..., description="Target recipient email address")


class ApproveDigestRequest(BaseModel):
    approved_by: str = Field(..., min_length=2, description="Name or identifier of the authorized human reviewer")
    notes: Optional[str] = Field(None, description="Optional reviewer notes")


class DispatchDigestRequest(BaseModel):
    actor: Optional[str] = Field("dashboard_operator", description="Actor initiating the transmission request")


@router.get("/config")
async def get_alerts_configuration():
    """Return the current configuration and operational status of the municipal notification channel."""
    is_configured = (
        bool(settings.MUNICIPAL_ALERT_ENABLED) and
        bool(settings.SMTP_HOST) and
        bool(settings.MUNICIPAL_ALERT_ALLOWLIST)
    )

    allowlist_recipients = [
        addr.strip() for addr in settings.MUNICIPAL_ALERT_ALLOWLIST.split(",") if addr.strip()
    ]

    status_message = (
        "Municipal advisory transmission channel active"
        if is_configured
        else "External communication is not configured"
    )

    return {
        "is_configured": is_configured,
        "status_message": status_message,
        "channel_type": settings.MUNICIPAL_CHANNEL_TYPE,
        "integration_status": settings.MUNICIPAL_INTEGRATION_STATUS,
        "alert_enabled": settings.MUNICIPAL_ALERT_ENABLED,
        "allowlist_count": len(allowlist_recipients),
        "allowlist_configured": len(allowlist_recipients) > 0,
        "alert_jump_ratio": settings.ALERT_JUMP_RATIO,
        "alert_min_jump": settings.ALERT_MIN_JUMP,
        "alert_max_wards_listed": settings.ALERT_MAX_WARDS_LISTED,
        "alert_min_wards_for_email": settings.ALERT_MIN_WARDS_FOR_EMAIL,
        "alert_test_mode": settings.ALERT_TEST_MODE,
        "mandatory_disclaimer": MANDATORY_DISCLAIMER,
        "delimitation_status": "BLOCKED",
        "delimitation_notice": BOUNDARY_DELIMITATION_NOTICE,
        "boundary_standard": "BBMP-198-2015",
        "data_coverage_warning": DATA_COVERAGE_WARNING,
        "note": "A local preview is not a municipal integration and must never be presented as one."
    }


@router.get("/preview")
async def get_alert_preview(
    year: Optional[int] = Query(None, description="Target year, e.g. 2024"),
    month: Optional[int] = Query(None, ge=1, le=12, description="Target month, 1-12"),
    db: AsyncSession = Depends(get_db)
):
    """Return both the short jump-based email preview and the full watch-list digest for the dashboard."""
    df_all = await _load_monthly_features_df(db)
    if df_all.empty:
        raise HTTPException(status_code=404, detail="No monthly ward feature records found in database")
    df_subcat = await _load_subcategory_df(db)
    sent_map = await _load_sent_email_wards_by_period(db)

    if year is None or month is None:
        latest = df_all[["year", "month"]].drop_duplicates().sort_values(["year", "month"]).iloc[-1]
        year, month = int(latest["year"]), int(latest["month"])

    period_df = df_all[(df_all["year"] == year) & (df_all["month"] == month)].copy()
    if period_df.empty:
        raise HTTPException(status_code=404, detail=f"No records found for period {year}-{month:02d}")

    builder = AlertContentBuilder()
    short_alert = builder.compute_jump_alert(
        year=year,
        month=month,
        df_all=df_all,
        df_subcat=df_subcat,
        sent_email_ward_ids_by_period=sent_map,
    )
    full_digest = builder.compute_digest_content(
        year=year,
        month=month,
        recipient="dashboard-preview@wastescope.local",
        df_period=period_df,
        df_all=df_all,
        df_subcat=df_subcat,
        sent_email_ward_ids_by_period=sent_map,
    )
    preview_text = format_digest_as_text(full_digest)

    return {
        "year": year,
        "month": month,
        "reporting_period": f"{year}-{month:02d}",
        "would_send": bool(short_alert.get("would_send", False)),
        "min_wards_for_email": int(short_alert.get("min_wards_for_email", settings.ALERT_MIN_WARDS_FOR_EMAIL)),
        "short_preview_text": short_alert.get("email_preview_text", ""),
        "short_alert": short_alert,
        "full_digest": full_digest,
        "preview_text": preview_text,
    }


@router.get("/digests")
async def list_alert_digests(
    period: Optional[str] = Query(None, description="Filter by reporting period, e.g. 2024-11"),
    db: AsyncSession = Depends(get_db)
):
    """List generated alert digests."""
    query = select(MunicipalAlertDigest).order_by(desc(MunicipalAlertDigest.created_at))
    if period:
        query = query.where(MunicipalAlertDigest.reporting_period == period)

    res = await db.execute(query)
    digests = res.scalars().all()

    items = []
    for d in digests:
        items.append({
            "id": d.id,
            "alert_reference": d.alert_reference,
            "reporting_period": d.reporting_period,
            "recipient": d.recipient,
            "channel_type": d.channel_type,
            "status": d.status,
            "status_reason": d.status_reason,
            "approved_by": d.approved_by,
            "approved_at": d.approved_at.isoformat() if d.approved_at else None,
            "dispatched_at": d.dispatched_at.isoformat() if d.dispatched_at else None,
            "retry_count": d.retry_count,
            "max_retries": d.max_retries,
            "created_at": d.created_at.isoformat() if d.created_at else None
        })

    return {"count": len(items), "digests": items}


@router.get("/digests/{digest_id}")
async def get_alert_digest_detail(
    digest_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Retrieve full detail, preview text, and audit log history for a specific digest."""
    res = await db.execute(select(MunicipalAlertDigest).where(MunicipalAlertDigest.id == digest_id))
    digest = res.scalar_one_or_none()
    if not digest:
        raise HTTPException(status_code=404, detail=f"Digest with id {digest_id} not found")

    # Load audit logs
    audit_res = await db.execute(
        select(MunicipalAlertAuditLog)
        .where(MunicipalAlertAuditLog.digest_id == digest_id)
        .order_by(MunicipalAlertAuditLog.created_at.asc())
    )
    logs = audit_res.scalars().all()

    try:
        content_obj = json.loads(digest.content_json)
    except Exception:
        content_obj = {}

    preview_text = format_digest_as_text(content_obj) if content_obj else ""

    alert_summary = content_obj.get("alert_summary") if isinstance(content_obj, dict) else None
    if not alert_summary:
        # Backfill short alert evaluation from DB for older digests generated before this change
        try:
            yr_s, mo_s = digest.reporting_period.split("-")
            df_all = await _load_monthly_features_df(db)
            if not df_all.empty:
                alert_summary = AlertContentBuilder().compute_jump_alert(int(yr_s), int(mo_s), df_all=df_all)
        except Exception:
            alert_summary = None

    has_alert = bool(alert_summary and alert_summary.get("has_alert") and alert_summary.get("listed_wards"))
    would_send = bool(alert_summary and alert_summary.get("would_send", has_alert))
    short_subject = ""
    short_body = ""
    if has_alert and would_send:
        yr_s, mo_s = digest.reporting_period.split("-")
        short_subject, short_body, _, _ = format_short_alert_email(
            year=int(yr_s),
            month=int(mo_s),
            listed_wards=alert_summary["listed_wards"],
            total_qualifying=int(alert_summary["total_qualifying"]),
            test_mode=settings.ALERT_TEST_MODE,
        )

    return {
        "id": digest.id,
        "alert_reference": digest.alert_reference,
        "reporting_period": digest.reporting_period,
        "recipient": digest.recipient,
        "channel_type": digest.channel_type,
        "status": digest.status,
        "status_reason": digest.status_reason,
        "approved_by": digest.approved_by,
        "approved_at": digest.approved_at.isoformat() if digest.approved_at else None,
        "dispatched_at": digest.dispatched_at.isoformat() if digest.dispatched_at else None,
        "retry_count": digest.retry_count,
        "max_retries": digest.max_retries,
        "created_at": digest.created_at.isoformat() if digest.created_at else None,
        "updated_at": digest.updated_at.isoformat() if digest.updated_at else None,
        "has_alert": has_alert,
        "short_subject": short_subject,
        "short_body": short_body,
        "content": content_obj,
        "preview_text": preview_text,
        "audit_logs": [
            {
                "id": log.id,
                "action": log.action,
                "actor": log.actor,
                "from_status": log.from_status,
                "to_status": log.to_status,
                "provider_response": log.provider_response,
                "details": log.details,
                "created_at": log.created_at.isoformat() if log.created_at else None
            }
            for log in logs
        ]
    }


@router.post("/generate")
async def generate_monthly_digest(
    payload: GenerateDigestRequest,
    db: AsyncSession = Depends(get_db)
):
    """Generate a compliant monthly municipal advisory digest in 'Draft' state."""
    period_str = f"{payload.year}-{payload.month:02d}"
    recipient_clean = payload.recipient.strip()

    builder = AlertContentBuilder()
    sent_map = await _load_sent_email_wards_by_period(db)
    try:
        df_all = await _load_monthly_features_df(db)
        df_subcat = await _load_subcategory_df(db)
        if not df_all.empty:
            short_alert = builder.compute_jump_alert(
                year=payload.year,
                month=payload.month,
                df_all=df_all,
                df_subcat=df_subcat,
                sent_email_ward_ids_by_period=sent_map,
            )
            period_df = df_all[(df_all["year"] == payload.year) & (df_all["month"] == payload.month)].copy()
        else:
            short_alert = builder.compute_jump_alert(
                year=payload.year,
                month=payload.month,
                df_subcat=df_subcat,
                sent_email_ward_ids_by_period=sent_map,
            )
            period_df = None
            df_all = None
    except Exception as e:
        logger.error(f"Error evaluating alert rule for {period_str}: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to evaluate alert rule: {str(e)}")

    # Task 2 (previous): If no ward qualifies for the month, create nothing to send and write audit-log line
    if not short_alert.get("has_alert"):
        audit_line = _write_no_alert_audit_line(period_str)
        return {
            "status": "no_alert",
            "has_alert": False,
            "would_send": False,
            "min_wards_for_email": int(short_alert.get("min_wards_for_email", settings.ALERT_MIN_WARDS_FOR_EMAIL)),
            "total_qualifying": 0,
            "message": audit_line,
            "audit_log_line": audit_line,
            "digest_id": None,
            "reporting_period": period_str,
            "recipients": [],
            "content": None,
        }

    # Task 1.3: If qualifying count Q is below ALERT_MIN_WARDS_FOR_EMAIL, skip draft & record audit entry
    if not short_alert.get("would_send"):
        q_count = int(short_alert.get("total_qualifying", 0))
        min_w = int(short_alert.get("min_wards_for_email", settings.ALERT_MIN_WARDS_FOR_EMAIL))
        audit_entry = _write_skipped_below_min_audit_entry(period_str, q_count, min_w)
        return {
            "status": "skipped: below minimum wards",
            "has_alert": True,
            "would_send": False,
            "total_qualifying": q_count,
            "min_wards_for_email": min_w,
            "message": short_alert.get("message"),
            "digest_id": None,
            "reporting_period": period_str,
            "recipients": [],
            "content": None,
            "audit_entry": audit_entry,
        }

    # Duplicate Prevention Check: one digest per month per recipient
    existing_res = await db.execute(
        select(MunicipalAlertDigest).where(
            and_(
                MunicipalAlertDigest.reporting_period == period_str,
                MunicipalAlertDigest.recipient == recipient_clean
            )
        )
    )
    existing = existing_res.scalar_one_or_none()
    if existing:
        raise HTTPException(
            status_code=409,
            detail=(
                f"A digest for period {period_str} and recipient '{recipient_clean}' already exists "
                f"(ID: {existing.id}, Status: '{existing.status}'). Duplicate prevention policy enforces "
                "strictly one digest per month per recipient."
            )
        )

    try:
        content_dict = builder.compute_digest_content(
            year=payload.year,
            month=payload.month,
            recipient=recipient_clean,
            df_period=period_df,
            df_all=df_all,
            df_subcat=df_subcat,
            sent_email_ward_ids_by_period=sent_map,
        )
    except Exception as e:
        logger.error(f"Error computing alert digest content: {e}")
        raise HTTPException(status_code=400, detail=f"Failed to generate alert content: {str(e)}")

    alert_ref = content_dict["alert_reference"]

    digest = MunicipalAlertDigest(
        alert_reference=alert_ref,
        reporting_period=period_str,
        recipient=recipient_clean,
        channel_type=settings.MUNICIPAL_CHANNEL_TYPE or "EMAIL",
        status="Draft",
        status_reason="Draft generated; awaiting authorized human review",
        content_json=json.dumps(content_dict, indent=2),
        retry_count=0,
        max_retries=3
    )
    db.add(digest)
    await db.flush()

    audit_entry = MunicipalAlertAuditLog(
        digest_id=digest.id,
        action="CREATE_DRAFT",
        actor="system",
        from_status=None,
        to_status="Draft",
        provider_response=None,
        details=f"Draft generated for period {period_str} with {content_dict['flagged_wards_count']} flagged wards"
    )
    db.add(audit_entry)
    await db.commit()
    await db.refresh(digest)

    return {
        "status": "success",
        "message": "Monthly digest draft generated successfully",
        "digest_id": digest.id,
        "alert_reference": digest.alert_reference,
        "reporting_period": digest.reporting_period,
        "recipient": digest.recipient,
        "status_code": digest.status
    }


@router.post("/digests/{digest_id}/approve")
async def approve_alert_digest(
    digest_id: int,
    payload: ApproveDigestRequest,
    db: AsyncSession = Depends(get_db)
):
    """Enforce human approval requirement before municipal dispatch."""
    res = await db.execute(select(MunicipalAlertDigest).where(MunicipalAlertDigest.id == digest_id))
    digest = res.scalar_one_or_none()
    if not digest:
        raise HTTPException(status_code=404, detail=f"Digest with id {digest_id} not found")

    if digest.status in ["Submitted", "Delivered", "Acknowledged"]:
        raise HTTPException(
            status_code=400,
            detail=f"Digest is already in '{digest.status}' state and cannot be modified."
        )

    now_utc = datetime.now(timezone.utc)
    old_status = digest.status
    digest.status = "Approved"
    digest.approved_by = payload.approved_by.strip()
    digest.approved_at = now_utc
    digest.status_reason = f"Approved for dispatch by {payload.approved_by.strip()}"

    audit_entry = MunicipalAlertAuditLog(
        digest_id=digest.id,
        action="APPROVE",
        actor=payload.approved_by.strip(),
        from_status=old_status,
        to_status="Approved",
        provider_response=None,
        details=f"Human approval granted by {payload.approved_by.strip()}. Notes: {payload.notes or 'None'}"
    )
    db.add(audit_entry)
    await db.commit()
    await db.refresh(digest)

    return {
        "status": "success",
        "digest_id": digest.id,
        "current_status": digest.status,
        "approved_by": digest.approved_by,
        "approved_at": digest.approved_at.isoformat()
    }


@router.post("/digests/{digest_id}/dispatch")
async def dispatch_alert_digest(
    digest_id: int,
    payload: DispatchDigestRequest = Body(default_factory=DispatchDigestRequest),
    db: AsyncSession = Depends(get_db)
):
    """Dispatch an approved alert digest through the configured transport provider."""
    res = await db.execute(select(MunicipalAlertDigest).where(MunicipalAlertDigest.id == digest_id))
    digest = res.scalar_one_or_none()
    if not digest:
        raise HTTPException(status_code=404, detail=f"Digest with id {digest_id} not found")

    # Gate 1: Human Approval Check
    if digest.status != "Approved":
        raise HTTPException(
            status_code=403,
            detail=(
                f"Digest {digest.alert_reference} is in '{digest.status}' state. "
                "Human approval is strictly mandatory before municipal dispatch."
            )
        )

    # Gate 2: System Enabled Check
    if not settings.MUNICIPAL_ALERT_ENABLED:
        raise HTTPException(
            status_code=403,
            detail=(
                "Municipal advisory alert dispatch is disabled by configuration (MUNICIPAL_ALERT_ENABLED=False). "
                "Default settings send nothing and open no network connection."
            )
        )

    # Gate 3: Allowlist Check
    if not is_recipient_allowlisted(digest.recipient):
        err_msg = f"Recipient '{digest.recipient}' is not in the approved municipal recipient allowlist."
        digest.status = "Failed"
        digest.status_reason = err_msg
        audit_entry = MunicipalAlertAuditLog(
            digest_id=digest.id,
            action="ALLOWLIST_REJECTION",
            actor=payload.actor,
            from_status="Approved",
            to_status="Failed",
            provider_response=None,
            details=err_msg
        )
        db.add(audit_entry)
        await db.commit()
        raise HTTPException(status_code=403, detail=err_msg)

    # Gate 4: No-Alert Check (refuse send when there is no qualifying jump alert)
    try:
        content_obj = json.loads(digest.content_json) if digest.content_json else {}
    except Exception:
        content_obj = {}

    alert_summary = content_obj.get("alert_summary") if isinstance(content_obj, dict) else None
    if not alert_summary:
        try:
            yr_s, mo_s = digest.reporting_period.split("-")
            df_all = await _load_monthly_features_df(db)
            if not df_all.empty:
                alert_summary = AlertContentBuilder().compute_jump_alert(int(yr_s), int(mo_s), df_all=df_all)
                content_obj["alert_summary"] = alert_summary
        except Exception:
            alert_summary = None

    if not alert_summary or not alert_summary.get("has_alert") or not alert_summary.get("listed_wards"):
        no_alert_msg = f"no alert for {digest.reporting_period}"
        audit_entry = MunicipalAlertAuditLog(
            digest_id=digest.id,
            action="DISPATCH_REFUSED_NO_ALERT",
            actor=payload.actor,
            from_status=digest.status,
            to_status=digest.status,
            provider_response=None,
            details=no_alert_msg
        )
        db.add(audit_entry)
        await db.commit()
        raise HTTPException(status_code=400, detail=no_alert_msg)

    min_wards_req = int(alert_summary.get("min_wards_for_email", settings.ALERT_MIN_WARDS_FOR_EMAIL))
    total_q = int(alert_summary.get("total_qualifying", len(alert_summary.get("listed_wards", []))))
    if alert_summary.get("would_send") is False or total_q < min_wards_req:
        skip_msg = f"skipped: below minimum wards ({total_q} < {min_wards_req}) for {digest.reporting_period}"
        audit_entry = MunicipalAlertAuditLog(
            digest_id=digest.id,
            action="SKIPPED_BELOW_MIN",
            actor=payload.actor,
            from_status=digest.status,
            to_status=digest.status,
            provider_response=None,
            details=skip_msg
        )
        db.add(audit_entry)
        await db.commit()
        raise HTTPException(status_code=400, detail=skip_msg)

    # Prepare for dispatch
    audit_logs_temp = []
    digest_dict = {
        "alert_reference": digest.alert_reference,
        "reporting_period": digest.reporting_period,
        "recipient": digest.recipient,
        "status": digest.status,
        "retry_count": digest.retry_count,
        "max_retries": digest.max_retries,
        "content": content_obj
    }

    dispatcher = AlertDispatcher()
    try:
        success, provider_resp, updated_dict = dispatcher.dispatch(
            digest_dict=digest_dict,
            actor=payload.actor,
            audit_log=audit_logs_temp
        )
    except NoAlertError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Update database record
    old_status = digest.status
    digest.status = updated_dict.get("status", "Failed")
    digest.status_reason = updated_dict.get("status_reason", "")
    digest.retry_count = updated_dict.get("retry_count", digest.retry_count + 1)
    if success:
        digest.dispatched_at = datetime.now(timezone.utc)

    # Persist audit entries
    for a in audit_logs_temp:
        db.add(MunicipalAlertAuditLog(
            digest_id=digest.id,
            action=a["action"],
            actor=a["actor"],
            from_status=a.get("from_status"),
            to_status=a.get("to_status"),
            provider_response=sanitize_provider_response(a.get("provider_response")),
            details=a.get("details")
        ))

    await db.commit()
    await db.refresh(digest)

    return {
        "status": "success" if success else "failed",
        "digest_id": digest.id,
        "alert_reference": digest.alert_reference,
        "current_status": digest.status,
        "provider_response": provider_resp,
        "dispatched_at": digest.dispatched_at.isoformat() if digest.dispatched_at else None
    }
