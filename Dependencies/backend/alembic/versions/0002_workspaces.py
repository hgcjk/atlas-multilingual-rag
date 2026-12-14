"""workspaces + workspace_id on documents and chunks

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "workspaces",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), sa.ForeignKey("users.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False,
                  server_default=sa.func.now()),
    )
    op.create_index("ix_workspaces_owner_id", "workspaces", ["owner_id"])

    # Tables are still empty at this revision, so NOT NULL columns can be added directly.
    op.add_column("documents", sa.Column(
        "workspace_id", sa.Uuid(), sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False))
    op.create_index("ix_documents_workspace_id", "documents", ["workspace_id"])
    op.drop_constraint("uq_documents_owner_hash", "documents", type_="unique")
    op.create_unique_constraint(
        "uq_documents_workspace_hash", "documents", ["workspace_id", "file_hash"])

    op.add_column("chunks", sa.Column(
        "workspace_id", sa.Uuid(), sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
        nullable=False))
    op.create_index("ix_chunks_workspace_id", "chunks", ["workspace_id"])


def downgrade() -> None:
    op.drop_index("ix_chunks_workspace_id", table_name="chunks")
    op.drop_column("chunks", "workspace_id")
    op.drop_constraint("uq_documents_workspace_hash", "documents", type_="unique")
    op.create_unique_constraint("uq_documents_owner_hash", "documents", ["owner_id", "file_hash"])
    op.drop_index("ix_documents_workspace_id", table_name="documents")
    op.drop_column("documents", "workspace_id")
    op.drop_index("ix_workspaces_owner_id", table_name="workspaces")
    op.drop_table("workspaces")
