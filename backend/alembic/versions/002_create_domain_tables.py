"""create domain tables (ward, road_segment, commercial_poi, waste_facility, weather_daily)

Revision ID: 002_create_domain_tables
Revises: 001_create_grievance_table
Create Date: 2026-07-30

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa
from geoalchemy2 import Geometry

revision: str = '002_create_domain_tables'
down_revision: Union[str, None] = '001_create_grievance_table'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    # 1. ward
    op.create_table(
        'ward',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('ward_no', sa.Integer(), nullable=True),
        sa.Column('ward_name', sa.String(length=255), nullable=False),
        sa.Column('zone', sa.String(length=255), nullable=True),
        sa.Column('assembly_constituency', sa.String(length=255), nullable=True),
        sa.Column('parliament_constituency', sa.String(length=255), nullable=True),
        sa.Column('area_sq_km', sa.Float(), nullable=True),
        sa.Column('population', sa.Integer(), nullable=True),
        sa.Column('households', sa.Integer(), nullable=True),
        sa.Column('boundary', Geometry('MULTIPOLYGON', srid=4326), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_ward_ward_name'), 'ward', ['ward_name'], unique=False)
    op.create_index(op.f('ix_ward_ward_no'), 'ward', ['ward_no'], unique=False)

    # 2. road_segment
    op.create_table(
        'road_segment',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('osm_id', sa.String(length=100), nullable=True),
        sa.Column('name', sa.String(length=255), nullable=True),
        sa.Column('highway_type', sa.String(length=100), nullable=True),
        sa.Column('length_m', sa.Float(), nullable=True),
        sa.Column('ward_id', sa.Integer(), sa.ForeignKey('ward.id', ondelete='SET NULL'), nullable=True),
        sa.Column('geometry', Geometry('LINESTRING', srid=4326), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )

    # 3. commercial_poi
    op.create_table(
        'commercial_poi',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('name', sa.String(length=255), nullable=True),
        sa.Column('poi_type', sa.String(length=100), nullable=True),
        sa.Column('ward_id', sa.Integer(), sa.ForeignKey('ward.id', ondelete='SET NULL'), nullable=True),
        sa.Column('location', Geometry('POINT', srid=4326), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )

    # 4. waste_facility
    op.create_table(
        'waste_facility',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('name', sa.String(length=255), nullable=False),
        sa.Column('facility_type', sa.String(length=100), nullable=False),
        sa.Column('capacity_tpd', sa.Float(), nullable=True),
        sa.Column('ward_id', sa.Integer(), sa.ForeignKey('ward.id', ondelete='SET NULL'), nullable=True),
        sa.Column('status', sa.String(length=100), nullable=True),
        sa.Column('location', Geometry('POINT', srid=4326), nullable=True),
        sa.PrimaryKeyConstraint('id')
    )

    # 5. weather_daily
    op.create_table(
        'weather_daily',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('date', sa.Date(), nullable=False),
        sa.Column('temp_max_c', sa.Float(), nullable=True),
        sa.Column('temp_min_c', sa.Float(), nullable=True),
        sa.Column('precipitation_mm', sa.Float(), nullable=True),
        sa.Column('humidity_pct', sa.Float(), nullable=True),
        sa.Column('wind_speed_kmh', sa.Float(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('date')
    )
    op.create_index(op.f('ix_weather_daily_date'), 'weather_daily', ['date'], unique=True)

def downgrade() -> None:
    op.drop_index(op.f('ix_weather_daily_date'), table_name='weather_daily')
    op.drop_table('weather_daily')
    op.drop_table('waste_facility')
    op.drop_table('commercial_poi')
    op.drop_table('road_segment')
    op.drop_index(op.f('ix_ward_ward_no'), table_name='ward')
    op.drop_index(op.f('ix_ward_ward_name'), table_name='ward')
    op.drop_table('ward')
