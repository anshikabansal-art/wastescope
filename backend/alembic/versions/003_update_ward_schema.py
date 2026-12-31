"""update ward schema for unique ward_name and multipolygon boundary

Revision ID: 003_update_ward_schema
Revises: 002_create_domain_tables
Create Date: 2026-07-30

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '003_update_ward_schema'
down_revision: Union[str, None] = '002_create_domain_tables'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.drop_index('ix_ward_ward_name', table_name='ward')
    op.create_index(op.f('ix_ward_ward_name'), 'ward', ['ward_name'], unique=True)
    op.create_unique_constraint('uq_ward_ward_name', 'ward', ['ward_name'])

def downgrade() -> None:
    op.drop_constraint('uq_ward_ward_name', 'ward', type_='unique')
    op.drop_index('ix_ward_ward_name', table_name='ward')
    op.create_index('ix_ward_ward_name', 'ward', ['ward_name'], unique=False)
