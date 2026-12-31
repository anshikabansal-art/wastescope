"""create grievance table

Revision ID: 001_create_grievance_table
Revises: 
Create Date: 2026-07-29

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '001_create_grievance_table'
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.create_table(
        'grievance',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('complaint_id', sa.String(length=100), nullable=False),
        sa.Column('category', sa.String(length=255), nullable=False),
        sa.Column('sub_category', sa.String(length=255), nullable=True),
        sa.Column('grievance_date', sa.Date(), nullable=True),
        sa.Column('ward_name', sa.String(length=255), nullable=False),
        sa.Column('status', sa.String(length=100), nullable=False),
        sa.Column('staff_remarks', sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('complaint_id')
    )
    op.create_index(op.f('ix_grievance_complaint_id'), 'grievance', ['complaint_id'], unique=True)

def downgrade() -> None:
    op.drop_index(op.f('ix_grievance_complaint_id'), table_name='grievance')
    op.drop_table('grievance')
