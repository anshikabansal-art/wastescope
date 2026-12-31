"""add road_type column to road_segment table

Revision ID: 006_add_road_type
Revises: 005_add_weather_avg_and_rainfall
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '006_add_road_type'
down_revision: Union[str, None] = '005_add_weather_avg_and_rainfall'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('road_segment', sa.Column('road_type', sa.String(length=100), nullable=True))

def downgrade() -> None:
    op.drop_column('road_segment', 'road_type')
