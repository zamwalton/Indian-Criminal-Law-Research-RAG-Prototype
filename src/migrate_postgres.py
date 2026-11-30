"""Apply pending local PostgreSQL schema migrations."""

from __future__ import annotations

import json

from .postgres_store import PostgresStore


def main() -> None:
    """Apply SQL migrations and report whether the schema changed."""
    store = PostgresStore()
    applied = store.migrate()
    print(json.dumps({"status": "migrated" if applied else "up_to_date", "applied": applied}, indent=2))


if __name__ == "__main__":
    main()
