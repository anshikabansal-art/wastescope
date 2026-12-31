"""add momentum_pct and backlog_trend to ward_monthly_features

Revision ID: 014_add_trend_backlog
Revises: 013_create_detection_log
Create Date: 2026-09-27

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '014_add_trend_backlog'
down_revision: Union[str, None] = '013_create_detection_log'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    op.add_column('ward_monthly_features', sa.Column('momentum_pct', sa.Float(), nullable=True))
    op.add_column('ward_monthly_features', sa.Column('backlog_trend', sa.Float(), nullable=True))

    # Compute momentum_pct: (garbage_complaints - garbage_complaints_3mo_avg) / NULLIF(garbage_complaints_3mo_avg, 0)
    op.execute("""
        UPDATE ward_monthly_features
        SET momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg) / NULLIF(garbage_complaints_3mo_avg, 0);
    """)

    # Compute backlog_trend: resolution_rate - LAG(resolution_rate, 1) OVER (PARTITION BY ward_id ORDER BY year, month)
    op.execute("""
        WITH lagged AS (
            SELECT 
                id,
                resolution_rate - LAG(resolution_rate, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS b_trend
            FROM ward_monthly_features
        )
        UPDATE ward_monthly_features wmf
        SET backlog_trend = lagged.b_trend
        FROM lagged
        WHERE wmf.id = lagged.id;
    """)

def downgrade() -> None:
    op.drop_column('ward_monthly_features', 'backlog_trend')
    op.drop_column('ward_monthly_features', 'momentum_pct')
