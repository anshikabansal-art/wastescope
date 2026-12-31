"""create detection_log table

Revision ID: 013_create_detection_log
Revises: 012_add_data_quality_flag
Create Date: 2026-09-02

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '013_create_detection_log'
down_revision: Union[str, None] = '012_add_data_quality_flag'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.create_table(
        'detection_log',
        sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
        sa.Column('timestamp', sa.DateTime(timezone=True), server_default=sa.text('NOW()'), nullable=False),
        sa.Column('ward_id', sa.Integer(), nullable=True),
        sa.Column('filename', sa.String(length=255), nullable=True),
        sa.Column('conf_threshold', sa.Float(), nullable=False, server_default='0.30'),
        sa.Column('raw_detection_count', sa.Integer(), nullable=False),
        sa.Column('final_detection_count', sa.Integer(), nullable=False),
        sa.Column('top_detection_class', sa.String(length=100), nullable=True),
        sa.Column('max_confidence', sa.Float(), nullable=True),
        sa.Column('detections_json', sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(['ward_id'], ['ward.id'], ondelete='SET NULL'),
        sa.PrimaryKeyConstraint('id')
    )
    op.create_index('ix_detection_log_timestamp', 'detection_log', ['timestamp'])

def downgrade() -> None:
    op.drop_index('ix_detection_log_timestamp', table_name='detection_log')
    op.drop_table('detection_log')
