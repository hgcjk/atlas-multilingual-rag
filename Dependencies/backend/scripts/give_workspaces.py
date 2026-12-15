"""Hand the knowledge bases built by local scripts (owned by dev@local) to a registered account.

Usage: python -m scripts.give_workspaces --to you@example.com [--workspace atlas-corpus-ctx]

Scripts such as ingest_corpus run as the development user. With AUTH_MODE=jwt that user cannot
sign in, so its knowledge bases are invisible in the web UI until they are given to a real account.
The owner is updated on the workspace, its documents and its Qdrant points.
"""

from __future__ import annotations

import argparse
import sys

from qdrant_client import models
from sqlalchemy import select, update

from app.api.deps import DEV_USER_EMAIL
from app.core.config import get_settings
from app.db.session import get_sessionmaker
from app.models.tables import Document, User, Workspace
from app.vectorstore.qdrant_store import get_qdrant


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--to", required=True, help="email of a registered account")
    parser.add_argument(
        "--workspace", action="append", help="name to move (repeatable; default all)"
    )
    args = parser.parse_args()

    with get_sessionmaker()() as session:
        target = session.scalars(select(User).where(User.email == args.to.strip())).first()
        if target is None:
            print(f"No account with email {args.to}. Register it in the web UI first.")
            return 1
        dev = session.scalars(select(User).where(User.email == DEV_USER_EMAIL)).first()
        if dev is None:
            print("No dev@local user: nothing to give.")
            return 0
        query = select(Workspace).where(Workspace.owner_id == dev.id)
        if args.workspace:
            query = query.where(Workspace.name.in_(args.workspace))
        workspaces = list(session.scalars(query))
        qdrant = get_qdrant()
        collection = get_settings().qdrant_collection
        for ws in workspaces:
            same_workspace = models.FieldCondition(
                key="workspace_id", match=models.MatchValue(value=str(ws.id))
            )
            ws.owner_id = target.id
            session.execute(
                update(Document).where(Document.workspace_id == ws.id).values(owner_id=target.id)
            )
            qdrant.set_payload(
                collection_name=collection,
                payload={"owner_id": str(target.id)},
                points=models.Filter(must=[same_workspace]),
            )
            print(f"  {ws.name}  ->  {target.email}")
        session.commit()
        print(f"Moved {len(workspaces)} knowledge base(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
