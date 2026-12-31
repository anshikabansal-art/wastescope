"""create ward_features table

Revision ID: 010_create_ward_features
Revises: 009_add_ndvi_ndbi_mean
Create Date: 2026-08-06

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '010_create_ward_features'
down_revision: Union[str, None] = '009_add_ndvi_ndbi_mean'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.create_table(
        'ward_features',
        sa.Column('ward_id', sa.Integer(), sa.ForeignKey('ward.id', ondelete='CASCADE'), primary_key=True),
        sa.Column('ward_name', sa.String(length=255), nullable=False),
        sa.Column('area_km2', sa.Float(), nullable=True),
        sa.Column('population', sa.Integer(), nullable=True),
        sa.Column('population_density', sa.Float(), nullable=True),
        sa.Column('total_road_length_km', sa.Float(), nullable=True),
        sa.Column('road_density_km_per_km2', sa.Float(), nullable=True),
        sa.Column('commercial_poi_count', sa.Integer(), nullable=True),
        sa.Column('commercial_poi_density_per_km2', sa.Float(), nullable=True),
        sa.Column('waste_facility_count', sa.Integer(), nullable=True),
        sa.Column('waste_facility_density_per_km2', sa.Float(), nullable=True),
        sa.Column('ndvi_mean', sa.Float(), nullable=True),
        sa.Column('ndbi_mean', sa.Float(), nullable=True),
        sa.Column('total_complaints_2023', sa.Integer(), nullable=True),
        sa.Column('total_complaints_2024', sa.Integer(), nullable=True),
        sa.Column('garbage_complaints_2023', sa.Integer(), nullable=True),
        sa.Column('garbage_complaints_2024', sa.Integer(), nullable=True),
        sa.Column('resolution_rate_2023', sa.Float(), nullable=True),
        sa.Column('resolution_rate_2024', sa.Float(), nullable=True),
    )

def downgrade() -> None:
    op.drop_table('ward_features')
