"""
db.py
Lightweight SQLite persistence layer for Container Guardian Platform.

Stores job results as JSON blobs so they survive server restarts.
No external dependencies — uses Python's built-in sqlite3 module.
"""

import json
import logging
import sqlite3
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Database file sits next to app.py
DB_PATH = Path(__file__).parent / "jobs.db"


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------

def init_db() -> None:
    """
    Create the jobs table if it does not already exist.
    Safe to call on every application start.
    """
    with _connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                job_id   TEXT PRIMARY KEY,
                data     TEXT NOT NULL,
                created  TEXT NOT NULL DEFAULT (datetime('now'))
            )
            """
        )
    logger.info("[DB] SQLite database ready at %s", DB_PATH)


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def save_job(job_id: str, data: dict) -> None:
    """
    Persist (insert or replace) a job result dict as a JSON blob.
    Thread-safe: SQLite WAL mode is enabled per connection.
    """
    payload = json.dumps(data, ensure_ascii=False)
    with _connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO jobs (job_id, data) VALUES (?, ?)",
            (job_id, payload),
        )
    logger.debug("[DB] Saved job %s (%d bytes)", job_id, len(payload))


def get_job(job_id: str) -> Optional[dict]:
    """
    Fetch a job result by ID. Returns None if not found.
    """
    with _connect() as conn:
        row = conn.execute(
            "SELECT data FROM jobs WHERE job_id = ?", (job_id,)
        ).fetchone()
    if row is None:
        return None
    return json.loads(row[0])


def delete_job(job_id: str) -> bool:
    """
    Delete a job record by ID. Returns True if a row was deleted, False if not found.
    """
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
        rowcount = cursor.rowcount
    deleted = rowcount > 0
    if deleted:
        logger.debug("[DB] Deleted job %s", job_id)
    else:
        logger.warning("[DB] delete_job: job %s not found", job_id)
    return deleted


def count_jobs() -> int:
    """Return the total number of jobs in the database."""
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()
        return row[0] if row else 0

def clear_all_jobs() -> int:
    """Delete all jobs from the database. Returns the number of rows deleted."""
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM jobs")
        rowcount = cursor.rowcount
        conn.commit()
    return rowcount

def delete_jobs_bulk(job_ids: list[str]) -> int:
    """Delete multiple jobs by their IDs. Returns the number of rows deleted."""
    if not job_ids:
        return 0
    with _connect() as conn:
        placeholders = ",".join(["?"] * len(job_ids))
        cursor = conn.execute(f"DELETE FROM jobs WHERE job_id IN ({placeholders})", job_ids)
        rowcount = cursor.rowcount
        conn.commit()
    return rowcount


def list_jobs(limit: int = 100, offset: int = 0) -> list[dict]:
    """
    Return the most recent *limit* jobs starting from *offset*.
    Useful for the Scan History page.
    """
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT job_id, created,
                   json_extract(data, '$.mode')                               AS mode,
                   json_extract(data, '$.base_image')                         AS base_image,
                   json_extract(data, '$.image_name')                         AS image_name,
                   json_extract(data, '$.verified')                           AS verified,
                   json_extract(data, '$.verified_compat')                    AS verified_compat,
                   json_extract(data, '$.verified_strict')                    AS verified_strict,
                   json_extract(data, '$.vulnerability_summary.by_severity.CRITICAL') AS crit,
                   json_extract(data, '$.vulnerability_summary.by_severity.HIGH')     AS high,
                   json_extract(data, '$.vulnerability_summary.total')        AS total
            FROM jobs
            ORDER BY created DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        ).fetchall()
    
    result = []
    for r in rows:
        # Convert created timestamp to ISO 8601 UTC format with Z suffix
        created_str = r[1]
        if created_str:
            try:
                # Parse the local datetime and format as ISO 8601 UTC
                created_iso = created_str.replace(' ', 'T') + 'Z'
            except Exception as e:
                logger.warning("Failed to format timestamp %s: %s", created_str, e)
                created_iso = created_str
        else:
            created_iso = created_str
        
        result.append({
            "job_id":   r[0],
            "created":  created_iso,
            "mode":     r[2],
            "image":    r[3] or r[4] or "—",
            "verified": bool(r[5]),
            
            "verified_compat": bool(r[6]) if r[6] is not None else None,
            "verified_strict": bool(r[7]) if r[7] is not None else None,
            
            "critical": r[8] or 0,
            "high":     r[9] or 0,
            "total":    r[10] or 0,
        })
    
    return result


# ---------------------------------------------------------------------------
# Internal
# ---------------------------------------------------------------------------

def _connect() -> sqlite3.Connection:
    """
    Open (or create) the SQLite database with WAL journal mode for
    better concurrent read performance.
    """
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.row_factory = sqlite3.Row
    return conn
