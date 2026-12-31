"""add ward_name_canonical column to grievance table

Revision ID: 004_add_ward_name_canonical
Revises: 003_update_ward_schema
Create Date: 2026-08-01

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '004_add_ward_name_canonical'
down_revision: Union[str, None] = '003_update_ward_schema'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('grievance', sa.Column('ward_name_canonical', sa.String(length=255), nullable=True))
    op.create_index(op.f('ix_grievance_ward_name_canonical'), 'grievance', ['ward_name_canonical'], unique=False)

def downgrade() -> None:
    op.drop_index(op.f('ix_grievance_ward_name_canonical'), table_name='grievance')
    op.drop_column('grievance', 'ward_name_canonical')
