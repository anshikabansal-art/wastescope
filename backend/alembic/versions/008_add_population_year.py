"""add population_year column to ward table

Revision ID: 008_add_population_year
Revises: 007_add_commercial_poi
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '008_add_population_year'
down_revision: Union[str, None] = '007_add_commercial_poi'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('ward', sa.Column('population_year', sa.Integer(), nullable=True))

def downgrade() -> None:
    op.drop_column('ward', 'population_year')
