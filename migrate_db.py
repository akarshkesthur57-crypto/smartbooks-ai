"""One-time migration from the existing SmartBooks SQLite database to Supabase PostgreSQL."""
import os
import sqlite3

SOURCE_DB = os.environ.get("SQLITE_DB_PATH", "/content/smartbooks.db")
if not os.environ.get("DATABASE_URL"):
    raise SystemExit("Set DATABASE_URL before running this migration.")
if not os.path.exists(SOURCE_DB):
    raise SystemExit(f"SQLite database not found: {SOURCE_DB}")

from app import init_db, db

TABLES = [
    "businesses", "transactions", "documents", "approvals",
    "ca_reports", "ca_feedback", "agent_logs", "app_settings"
]

source = sqlite3.connect(SOURCE_DB)
source.row_factory = sqlite3.Row
init_db()

with db() as target:
    for table in TABLES:
        rows = source.execute(f'SELECT * FROM "{table}"').fetchall()
        if not rows:
            print(f"{table}: 0 rows")
            continue
        columns = rows[0].keys()
        col_sql = ",".join(f'"{c}"' for c in columns)
        placeholders = ",".join(["%s"] * len(columns))
        query = f'INSERT INTO "{table}" ({col_sql}) VALUES ({placeholders}) ON CONFLICT DO NOTHING'
        for row in rows:
            target.conn.execute(query, tuple(row[c] for c in columns))
        print(f"{table}: {len(rows)} rows copied (existing IDs retained)")

    for table in ["businesses", "transactions", "documents", "approvals", "ca_reports", "ca_feedback", "agent_logs"]:
        target.conn.execute(
            "SELECT setval(pg_get_serial_sequence(%s, 'id'), GREATEST(COALESCE((SELECT MAX(id) FROM " + table + "), 1), 1), true)",
            (table,)
        )

source.close()
print("Migration complete. The original SQLite database was not modified.")
