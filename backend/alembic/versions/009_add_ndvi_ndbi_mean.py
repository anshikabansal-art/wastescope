"""add ndvi_mean and ndbi_mean columns to ward table

Revision ID: 009_add_ndvi_ndbi_mean
Revises: 008_add_population_year
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '009_add_ndvi_ndbi_mean'
down_revision: Union[str, None] = '008_add_population_year'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('ward', sa.Column('ndvi_mean', sa.Float(), nullable=True))
    op.add_column('ward', sa.Column('ndbi_mean', sa.Float(), nullable=True))

def downgrade() -> None:
    op.drop_column('ward', 'ndbi_mean')
    op.drop_column('ward', 'ndvi_mean')
