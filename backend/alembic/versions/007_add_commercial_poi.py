"""add osm_id and category columns to commercial_poi table

Revision ID: 007_add_commercial_poi
Revises: 006_add_road_type
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '007_add_commercial_poi'
down_revision: Union[str, None] = '006_add_road_type'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('commercial_poi', sa.Column('osm_id', sa.String(length=100), nullable=True))
    op.add_column('commercial_poi', sa.Column('category', sa.String(length=100), nullable=True))

def downgrade() -> None:
    op.drop_column('commercial_poi', 'category')
    op.drop_column('commercial_poi', 'osm_id')
