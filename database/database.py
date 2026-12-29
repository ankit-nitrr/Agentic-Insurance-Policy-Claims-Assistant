"""
SQLite persistence for dummy insurance policies and human-in-the-loop claim reviews.
"""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import DB_PATH, REVIEW_STATUSES
from database.sample_data import SAMPLE_POLICIES


def get_connection(db_path: str = DB_PATH) -> sqlite3.Connection:
    """Returns a SQLite connection with row_factory enabled."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: str = DB_PATH) -> None:
    """Creates tables if they do not exist and seeds dummy policy data."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS policies (
                policy_id TEXT PRIMARY KEY,
                customer_id TEXT NOT NULL,
                policy_type TEXT NOT NULL,
                policy_status TEXT NOT NULL,
                coverage_period TEXT NOT NULL,
                policy_category TEXT NOT NULL,
                coverage_limit TEXT NOT NULL,
                notes TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS claim_reviews (
                case_id TEXT PRIMARY KEY,
                policy_id TEXT NOT NULL,
                claim_type TEXT NOT NULL,
                incident_description TEXT NOT NULL,
                submitted_docs_json TEXT NOT NULL,
                missing_docs_json TEXT NOT NULL,
                policy_clauses TEXT NOT NULL,
                claim_summary TEXT NOT NULL,
                system_observations TEXT NOT NULL,
                review_status TEXT NOT NULL,
                reviewer_notes TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        # Seed sample policies idempotently
        for policy in SAMPLE_POLICIES:
            conn.execute(
                """
                INSERT OR IGNORE INTO policies (
                    policy_id, customer_id, policy_type, policy_status,
                    coverage_period, policy_category, coverage_limit, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    policy["policy_id"],
                    policy["customer_id"],
                    policy["policy_type"],
                    policy["policy_status"],
                    policy["coverage_period"],
                    policy["policy_category"],
                    policy["coverage_limit"],
                    policy["notes"],
                ),
            )
        conn.commit()


def get_policy_by_id(policy_id: str, db_path: str = DB_PATH) -> Optional[Dict[str, Any]]:
    """Fetches a single dummy policy record by policy_id."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM policies WHERE policy_id = ?",
            (policy_id.strip().upper(),),
        ).fetchone()
        return dict(row) if row else None


def list_all_policies(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Lists all dummy policies (used for demo reference in the UI)."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT policy_id, policy_type, policy_status, policy_category FROM policies ORDER BY policy_id"
        ).fetchall()
        return [dict(r) for r in rows]


def save_claim_review(
    case_id: str,
    policy_id: str,
    claim_type: str,
    incident_description: str,
    submitted_docs: List[str],
    missing_docs: List[str],
    policy_clauses: str,
    claim_summary: str,
    system_observations: str,
    review_status: str = "Pending Review",
    db_path: str = DB_PATH,
) -> None:
    """Saves or updates a claim assessment case for human review."""
    init_db(db_path)
    if review_status not in REVIEW_STATUSES:
        review_status = "Pending Review"
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO claim_reviews (
                case_id, policy_id, claim_type, incident_description,
                submitted_docs_json, missing_docs_json, policy_clauses,
                claim_summary, system_observations, review_status,
                reviewer_notes, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?, ?)
            """,
            (
                case_id,
                policy_id,
                claim_type,
                incident_description,
                json.dumps(submitted_docs),
                json.dumps(missing_docs),
                policy_clauses,
                claim_summary,
                system_observations,
                review_status,
                now,
                now,
            ),
        )
        conn.commit()


def list_claim_reviews(db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    """Returns all saved claim review cases ordered by most recently updated."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM claim_reviews ORDER BY updated_at DESC"
        ).fetchall()
        results = []
        for row in rows:
            item = dict(row)
            item["submitted_docs"] = json.loads(item.pop("submitted_docs_json", "[]"))
            item["missing_docs"] = json.loads(item.pop("missing_docs_json", "[]"))
            results.append(item)
        return results


def update_claim_review_status(
    case_id: str,
    new_status: str,
    reviewer_notes: str = "",
    db_path: str = DB_PATH,
) -> bool:
    """Updates the human review status and optional notes for a claim case."""
    if new_status not in REVIEW_STATUSES:
        raise ValueError(f"Invalid status '{new_status}'. Must be one of {REVIEW_STATUSES}.")

    init_db(db_path)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE claim_reviews
            SET review_status = ?, reviewer_notes = ?, updated_at = ?
            WHERE case_id = ?
            """,
            (new_status, reviewer_notes.strip(), now, case_id),
        )
        conn.commit()
        return cur.rowcount > 0
