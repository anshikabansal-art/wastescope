from sqlalchemy import CheckConstraint, Column, Integer, String, Date, Text, Float, ForeignKey, Boolean, DateTime, UniqueConstraint
from sqlalchemy.sql import func
from geoalchemy2 import Geometry
from app.db.base import Base

class Grievance(Base):
    __tablename__ = "grievance"

    id = Column(Integer, primary_key=True, autoincrement=True)
    complaint_id = Column(String(100), unique=True, nullable=False, index=True)
    category = Column(String(255), nullable=False)
    sub_category = Column(String(255), nullable=True)
    grievance_date = Column(Date, nullable=True)
    ward_name = Column(String(255), nullable=False)
    ward_name_canonical = Column(String(255), nullable=True, index=True)
    status = Column(String(100), nullable=False)
    staff_remarks = Column(Text, nullable=True)

class Ward(Base):
    __tablename__ = "ward"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ward_no = Column(Integer, nullable=True, index=True)
    ward_name = Column(String(255), nullable=False, index=True, unique=True)
    zone = Column(String(255), nullable=True)
    assembly_constituency = Column(String(255), nullable=True)
    parliament_constituency = Column(String(255), nullable=True)
    area_sq_km = Column(Float, nullable=True)
    population = Column(Integer, nullable=True)
    population_year = Column(Integer, nullable=True)
    households = Column(Integer, nullable=True)
    ndvi_mean = Column(Float, nullable=True)
    ndbi_mean = Column(Float, nullable=True)
    boundary = Column(Geometry("MULTIPOLYGON", srid=4326), nullable=True)


class RoadSegment(Base):
    __tablename__ = "road_segment"

    id = Column(Integer, primary_key=True, autoincrement=True)
    osm_id = Column(String(100), nullable=True)
    name = Column(String(255), nullable=True)
    highway_type = Column(String(100), nullable=True)
    road_type = Column(String(100), nullable=True)
    length_m = Column(Float, nullable=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="SET NULL"), nullable=True)
    geometry = Column(Geometry("LINESTRING", srid=4326), nullable=True)

class CommercialPOI(Base):
    __tablename__ = "commercial_poi"

    id = Column(Integer, primary_key=True, autoincrement=True)
    osm_id = Column(String(100), nullable=True)
    name = Column(String(255), nullable=True)
    poi_type = Column(String(100), nullable=True)
    category = Column(String(100), nullable=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="SET NULL"), nullable=True)
    location = Column(Geometry("POINT", srid=4326), nullable=True)

class WasteFacility(Base):
    __tablename__ = "waste_facility"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    facility_type = Column(String(100), nullable=False)
    capacity_tpd = Column(Float, nullable=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="SET NULL"), nullable=True)
    status = Column(String(100), nullable=True)
    location = Column(Geometry("POINT", srid=4326), nullable=True)

class WeatherDaily(Base):
    __tablename__ = "weather_daily"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date = Column(Date, unique=True, nullable=False, index=True)
    temp_max_c = Column(Float, nullable=True)
    temp_min_c = Column(Float, nullable=True)
    temp_avg_c = Column(Float, nullable=True)
    precipitation_mm = Column(Float, nullable=True)
    rainfall_mm = Column(Float, nullable=True)
    humidity_pct = Column(Float, nullable=True)
    wind_speed_kmh = Column(Float, nullable=True)

class WardFeatures(Base):
    __tablename__ = "ward_features"

    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), primary_key=True)
    ward_name = Column(String(255), nullable=False)
    area_km2 = Column(Float, nullable=True)
    population = Column(Integer, nullable=True)
    population_density = Column(Float, nullable=True)
    total_road_length_km = Column(Float, nullable=True)
    road_density_km_per_km2 = Column(Float, nullable=True)
    commercial_poi_count = Column(Integer, nullable=True)
    commercial_poi_density_per_km2 = Column(Float, nullable=True)
    waste_facility_count = Column(Integer, nullable=True)
    waste_facility_density_per_km2 = Column(Float, nullable=True)
    ndvi_mean = Column(Float, nullable=True)
    ndbi_mean = Column(Float, nullable=True)
    total_complaints_2023 = Column(Integer, nullable=True)
    total_complaints_2024 = Column(Integer, nullable=True)
    garbage_complaints_2023 = Column(Integer, nullable=True)
    garbage_complaints_2024 = Column(Integer, nullable=True)
    resolution_rate_2023 = Column(Float, nullable=True)
    resolution_rate_2024 = Column(Float, nullable=True)

class WardMonthlyFeatures(Base):
    __tablename__ = "ward_monthly_features"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), nullable=False, index=True)
    year = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    total_complaints = Column(Integer, nullable=True)
    garbage_complaints = Column(Integer, nullable=True)
    resolution_rate = Column(Float, nullable=True)
    garbage_complaints_prev_month = Column(Integer, nullable=True)
    garbage_complaints_3mo_avg = Column(Float, nullable=True)
    monthly_rainfall_mm = Column(Float, nullable=True)
    monthly_avg_temp_c = Column(Float, nullable=True)
    population_density = Column(Float, nullable=True)
    road_density_km_per_km2 = Column(Float, nullable=True)
    commercial_poi_density_per_km2 = Column(Float, nullable=True)
    waste_facility_density_per_km2 = Column(Float, nullable=True)
    ndvi_mean = Column(Float, nullable=True)
    ndbi_mean = Column(Float, nullable=True)
    garbage_complaints_next_month = Column(Integer, nullable=True)
    is_blackspot_next_month = Column(Integer, nullable=True)
    is_blackspot_next_month_v2 = Column(Integer, nullable=True)
    momentum_pct = Column(Float, nullable=True)
    backlog_trend = Column(Float, nullable=True)
    data_quality_flag = Column(Boolean, nullable=True)
    data_quality_note = Column(Text, nullable=True)

class DetectionLog(Base):
    __tablename__ = "detection_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    timestamp = Column(DateTime(timezone=True), server_default=func.now(), nullable=False, index=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="SET NULL"), nullable=True)
    filename = Column(String(255), nullable=True)
    conf_threshold = Column(Float, nullable=False, default=0.30)
    raw_detection_count = Column(Integer, nullable=False)
    final_detection_count = Column(Integer, nullable=False)
    top_detection_class = Column(String(100), nullable=True)
    max_confidence = Column(Float, nullable=True)
    detections_json = Column(Text, nullable=True)

class GrievanceCategoryPolicy(Base):
    __tablename__ = "grievance_category_policy"

    id = Column(Integer, primary_key=True, autoincrement=True)
    category_name = Column(String(255), unique=True, nullable=False)
    is_waste_signal = Column(Boolean, nullable=False, default=False)
    policy_action = Column(String(50), nullable=False)
    rationale = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

class BoundaryMetadata(Base):
    __tablename__ = "boundary_metadata"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_name = Column(String(100), unique=True, nullable=False)
    delimitation_year = Column(Integer, nullable=False)
    total_wards = Column(Integer, nullable=False)
    source_file = Column(String(255), nullable=False)
    version_tag = Column(String(50), nullable=False)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)


class WardMonthSubcategory(Base):
    __tablename__ = "ward_month_subcategory"
    __table_args__ = (
        UniqueConstraint("ward_id", "year", "month", "sub_category", name="uq_ward_month_subcategory"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), nullable=False, index=True)
    year = Column(Integer, nullable=False)
    month = Column(Integer, nullable=False)
    sub_category = Column(String(255), nullable=False)
    complaints = Column(Integer, nullable=False)


class WardAdjacency(Base):
    __tablename__ = "ward_adjacency"
    __table_args__ = (
        UniqueConstraint("ward_id", "neighbor_id", name="uq_ward_adjacency_pair"),
        CheckConstraint("ward_id <> neighbor_id", name="ck_ward_adjacency_no_self"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), nullable=False, index=True)
    neighbor_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), nullable=False, index=True)


class WardCensus2011(Base):
    __tablename__ = "ward_census_2011"

    id = Column(Integer, primary_key=True, autoincrement=True)
    ward_id = Column(Integer, ForeignKey("ward.id", ondelete="CASCADE"), nullable=False, unique=True, index=True)
    ward_no = Column(Integer, nullable=False, unique=True, index=True)
    population_2011 = Column(Integer, nullable=False)
    area_sqkm = Column(Float, nullable=True)
    source = Column(String(255), nullable=False)


class MunicipalAlertDigest(Base):
    __tablename__ = "municipal_alert_digest"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_reference = Column(String(100), unique=True, nullable=False, index=True)
    reporting_period = Column(String(7), nullable=False, index=True)
    recipient = Column(String(255), nullable=False)
    channel_type = Column(String(50), nullable=False, default="EMAIL")
    status = Column(String(50), nullable=False, default="Draft", index=True)
    status_reason = Column(Text, nullable=True)
    content_json = Column(Text, nullable=False)
    approved_by = Column(String(100), nullable=True)
    approved_at = Column(DateTime(timezone=True), nullable=True)
    dispatched_at = Column(DateTime(timezone=True), nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    max_retries = Column(Integer, nullable=False, default=3)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)


class MunicipalAlertAuditLog(Base):
    __tablename__ = "municipal_alert_audit_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    digest_id = Column(Integer, ForeignKey("municipal_alert_digest.id", ondelete="CASCADE"), nullable=False, index=True)
    action = Column(String(50), nullable=False)
    actor = Column(String(100), nullable=False)
    from_status = Column(String(50), nullable=True)
    to_status = Column(String(50), nullable=True)
    provider_response = Column(Text, nullable=True)
    details = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

