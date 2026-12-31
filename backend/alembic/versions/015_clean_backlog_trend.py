"""clean backlog_trend reliability and null low volume months

Revision ID: 015_clean_backlog_trend
Revises: 014_add_trend_backlog
Create Date: 2026-09-29

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '015_clean_backlog_trend'
down_revision: Union[str, None] = '014_add_trend_backlog'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    # Recompute backlog_trend as NULL whenever total_complaints < 10 in either current or previous month
    # Covers zero-denominator case and low-volume volatility
    op.execute("""
        WITH lagged AS (
            SELECT 
                id,
                ward_id,
                year,
                month,
                total_complaints,
                LAG(total_complaints, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS prev_total,
                resolution_rate - LAG(resolution_rate, 1) OVER (PARTITION BY ward_id ORDER BY year, month) AS b_trend
            FROM ward_monthly_features
        )
        UPDATE ward_monthly_features wmf
        SET backlog_trend = CASE
            WHEN lagged.prev_total IS NULL THEN NULL
            WHEN lagged.total_complaints < 10 THEN NULL
            WHEN lagged.prev_total < 10 THEN NULL
            ELSE lagged.b_trend
        END
        FROM lagged
        WHERE wmf.id = lagged.id;
    """)

def downgrade() -> None:
    # Revert to unconstrained backlog_trend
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
