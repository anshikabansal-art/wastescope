"""create ward_month_subcategory table

Revision ID: 020_ward_month_subcategory
Revises: 019_municipal_alert_tables
Create Date: 2026-12-10

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '020_ward_month_subcategory'
down_revision: Union[str, None] = '019_municipal_alert_tables'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'ward_month_subcategory',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('ward_id', sa.Integer(), nullable=False),
        sa.Column('year', sa.Integer(), nullable=False),
        sa.Column('month', sa.Integer(), nullable=False),
        sa.Column('sub_category', sa.String(length=255), nullable=False),
        sa.Column('complaints', sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(['ward_id'], ['ward.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('ward_id', 'year', 'month', 'sub_category', name='uq_ward_month_subcategory')
    )
    op.create_index(op.f('ix_ward_month_subcategory_ward_id'), 'ward_month_subcategory', ['ward_id'], unique=False)
    op.create_index('ix_ward_month_subcategory_year_month', 'ward_month_subcategory', ['year', 'month'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_ward_month_subcategory_year_month', table_name='ward_month_subcategory')
    op.drop_index(op.f('ix_ward_month_subcategory_ward_id'), table_name='ward_month_subcategory')
    op.drop_table('ward_month_subcategory')
