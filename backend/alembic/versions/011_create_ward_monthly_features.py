"""create ward_monthly_features table

Revision ID: 011_create_ward_monthly_features
Revises: 010_create_ward_features
Create Date: 2026-08-06

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '011_create_ward_monthly_features'
down_revision: Union[str, None] = '010_create_ward_features'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.create_table(
        'ward_monthly_features',
        sa.Column('id', sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column('ward_id', sa.Integer(), sa.ForeignKey('ward.id', ondelete='CASCADE'), nullable=False, index=True),
        sa.Column('year', sa.Integer(), nullable=False),
        sa.Column('month', sa.Integer(), nullable=False),
        sa.Column('total_complaints', sa.Integer(), nullable=True),
        sa.Column('garbage_complaints', sa.Integer(), nullable=True),
        sa.Column('resolution_rate', sa.Float(), nullable=True),
        sa.Column('garbage_complaints_prev_month', sa.Integer(), nullable=True),
        sa.Column('garbage_complaints_3mo_avg', sa.Float(), nullable=True),
        sa.Column('monthly_rainfall_mm', sa.Float(), nullable=True),
        sa.Column('monthly_avg_temp_c', sa.Float(), nullable=True),
        sa.Column('population_density', sa.Float(), nullable=True),
        sa.Column('road_density_km_per_km2', sa.Float(), nullable=True),
        sa.Column('commercial_poi_density_per_km2', sa.Float(), nullable=True),
        sa.Column('waste_facility_density_per_km2', sa.Float(), nullable=True),
        sa.Column('ndvi_mean', sa.Float(), nullable=True),
        sa.Column('ndbi_mean', sa.Float(), nullable=True),
        sa.Column('garbage_complaints_next_month', sa.Integer(), nullable=True),
        sa.Column('is_blackspot_next_month', sa.Integer(), nullable=True),
        sa.UniqueConstraint('ward_id', 'year', 'month', name='uq_ward_monthly_features_ward_year_month')
    )

def downgrade() -> None:
    op.drop_table('ward_monthly_features')
