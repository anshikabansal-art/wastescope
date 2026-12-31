"""recompute momentum_pct with baseline volume floor of 5

Revision ID: 018_recompute_momentum_pct
Revises: 017_standardize_ward_names
Create Date: 2026-10-26

"""
from typing import Sequence, Union
from alembic import op
import sqlalchemy as sa

revision: str = '018_recompute_momentum_pct'
down_revision: Union[str, None] = '017_standardize_ward_names'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

def upgrade() -> None:
    # Recompute momentum_pct with floor of 5 complaints/month on denominator:
    # momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg) / GREATEST(garbage_complaints_3mo_avg, 5)
    op.execute("""
        UPDATE ward_monthly_features
        SET momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg) / GREATEST(garbage_complaints_3mo_avg, 5.0)
        WHERE garbage_complaints_3mo_avg IS NOT NULL;
    """)

def downgrade() -> None:
    # Revert to unfloored formula from migration 014
    op.execute("""
        UPDATE ward_monthly_features
        SET momentum_pct = (garbage_complaints - garbage_complaints_3mo_avg) / NULLIF(garbage_complaints_3mo_avg, 0)
        WHERE garbage_complaints_3mo_avg IS NOT NULL;
    """)
