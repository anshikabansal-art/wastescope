"""create ward_census_2011 table

Revision ID: 022_ward_census_2011
Revises: 021_ward_adjacency
Create Date: 2026-12-18

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '022_ward_census_2011'
down_revision: Union[str, None] = '021_ward_adjacency'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

SOURCE_TEXT = "OpenCity BBMP Ward-wise Public Goods (Census 2011); licence not verified"


def upgrade() -> None:
    op.create_table(
        'ward_census_2011',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('ward_id', sa.Integer(), nullable=False),
        sa.Column('ward_no', sa.Integer(), nullable=False),
        sa.Column('population_2011', sa.Integer(), nullable=False),
        sa.Column('area_sqkm', sa.Float(), nullable=True),
        sa.Column('source', sa.String(length=255), nullable=False, server_default=SOURCE_TEXT),
        sa.ForeignKeyConstraint(['ward_id'], ['ward.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
        sa.UniqueConstraint('ward_id', name='uq_ward_census_2011_ward_id'),
        sa.UniqueConstraint('ward_no', name='uq_ward_census_2011_ward_no'),
    )
    op.create_index(op.f('ix_ward_census_2011_ward_id'), 'ward_census_2011', ['ward_id'], unique=True)
    op.create_index(op.f('ix_ward_census_2011_ward_no'), 'ward_census_2011', ['ward_no'], unique=True)


def downgrade() -> None:
    op.drop_index(op.f('ix_ward_census_2011_ward_no'), table_name='ward_census_2011')
    op.drop_index(op.f('ix_ward_census_2011_ward_id'), table_name='ward_census_2011')
    op.drop_table('ward_census_2011')
