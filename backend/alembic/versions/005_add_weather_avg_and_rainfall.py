"""add temp_avg_c and rainfall_mm columns to weather_daily

Revision ID: 005_add_weather_avg_and_rainfall
Revises: 004_add_ward_name_canonical
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '005_add_weather_avg_and_rainfall'
down_revision: Union[str, None] = '004_add_ward_name_canonical'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('weather_daily', sa.Column('temp_avg_c', sa.Float(), nullable=True))
    op.add_column('weather_daily', sa.Column('rainfall_mm', sa.Float(), nullable=True))

def downgrade() -> None:
    op.drop_column('weather_daily', 'rainfall_mm')
    op.drop_column('weather_daily', 'temp_avg_c')
