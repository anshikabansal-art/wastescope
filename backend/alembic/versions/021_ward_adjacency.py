"""create ward_adjacency table

Revision ID: 021_ward_adjacency
Revises: 020_ward_month_subcategory
Create Date: 2026-12-10

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '021_ward_adjacency'
down_revision: Union[str, None] = '020_ward_month_subcategory'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'ward_adjacency',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('ward_id', sa.Integer(), nullable=False),
        sa.Column('neighbor_id', sa.Integer(), nullable=False),
        sa.CheckConstraint('ward_id <> neighbor_id', name='ck_ward_adjacency_no_self'),
        sa.ForeignKeyConstraint(['ward_id'], ['ward.id'], ondelete='CASCADE'),
        sa.ForeignKeyConstraint(['neighbor_id'], ['ward.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('ward_id', 'neighbor_id', name='uq_ward_adjacency_pair')
    )
    op.create_index(op.f('ix_ward_adjacency_ward_id'), 'ward_adjacency', ['ward_id'], unique=False)
    op.create_index(op.f('ix_ward_adjacency_neighbor_id'), 'ward_adjacency', ['neighbor_id'], unique=False)


def downgrade() -> None:
    op.drop_index(op.f('ix_ward_adjacency_neighbor_id'), table_name='ward_adjacency')
    op.drop_index(op.f('ix_ward_adjacency_ward_id'), table_name='ward_adjacency')
    op.drop_table('ward_adjacency')
