"""add data_quality_flag and data_quality_note to ward_monthly_features

Revision ID: 012_add_data_quality_flag
Revises: 011_create_ward_monthly_features
Create Date: 2026-08-07

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '012_add_data_quality_flag'
down_revision: Union[str, None] = '011_create_ward_monthly_features'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('ward_monthly_features', sa.Column('data_quality_flag', sa.Boolean(), nullable=True, server_default=None))
    op.add_column('ward_monthly_features', sa.Column('data_quality_note', sa.Text(), nullable=True))

def downgrade() -> None:
    op.drop_column('ward_monthly_features', 'data_quality_note')
    op.drop_column('ward_monthly_features', 'data_quality_flag')
