"""SQLite connection and schema setup."""

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SCHEMA_PATH = Path(__file__).parent / "schema.sql"
DEFAULT_DB_PATH = ROOT / "data" / "evergreen.db"


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: Streamlit's @st.cache_resource can hand a cached connection
    # to a callback running on a different thread than the one that created it. We're not
    # doing concurrent writes from multiple threads (each request is handled sequentially),
    # so this is safe here — it is NOT a general-purpose fix for concurrent SQLite access.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA_PATH.read_text())
    conn.commit()
