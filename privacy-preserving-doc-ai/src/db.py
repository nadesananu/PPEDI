"""
SQLite Database Layer (`ppedi.db`) for Privacy-Preserving Enterprise Document Intelligence.
Stores structured RBAC user roles, document registry metadata, and SHA-256 audit logs
using Python's built-in sqlite3 module (zero external dependencies).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


SEED_USERS = [
    ("admin_01", "System Administrator", "Admin", "IT Security"),
    ("hr_lead", "Ananya Verma", "HR_Manager", "Human Resources"),
    ("sales_01", "Rohan Mehta", "Sales_Ops", "Sales & Operations"),
    ("fin_01", "Kavita Rao", "Finance_Manager", "Finance & Accounts"),
    ("comp_01", "Daniel Brooks", "Compliance_Officer", "Risk & Compliance"),
    ("doc_01", "Dr. Maya Lin", "Clinician", "Clinical Operations"),
    ("staff_01", "Alex Rivera", "Regular_Staff", "General Operations"),
]


class PPEDIDatabase:
    """Thread-safe SQLite store for users/RBAC roles, document metadata, and audit logs."""

    def __init__(self, db_path: str | Path = "./ppedi.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_users()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    full_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    department TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    category TEXT NOT NULL,
                    allowed_roles TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_by TEXT NOT NULL,
                    uploaded_at_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_logs (
                    seq INTEGER PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    user_id TEXT NOT NULL DEFAULT 'system',
                    user_role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'Logged',
                    decision TEXT NOT NULL,
                    doc_ids TEXT NOT NULL,
                    masked_entity_counts TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    citations TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    entry_hash TEXT NOT NULL
                );
                """
            )
            # Safe schema migration if an existing db lacks user_id / status columns
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(audit_logs)").fetchall()}
            if "user_id" not in cols:
                conn.execute("ALTER TABLE audit_logs ADD COLUMN user_id TEXT NOT NULL DEFAULT 'system'")
            if "status" not in cols:
                conn.execute("ALTER TABLE audit_logs ADD COLUMN status TEXT NOT NULL DEFAULT 'Logged'")

    def _seed_users(self) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            for username, full_name, role, dept in SEED_USERS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO users (username, full_name, role, department, created_at_utc)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (username, full_name, role, dept, now),
                )

    def register_document(
        self,
        filename: str,
        category: str,
        allowed_roles: List[str],
        chunk_count: int,
        uploaded_by: str = "system_seed",
    ) -> None:
        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        with self._connect() as conn:
            exists = conn.execute(
                "SELECT id FROM documents WHERE filename = ? AND category = ?",
                (filename, category),
            ).fetchone()
            if exists:
                conn.execute(
                    """
                    UPDATE documents
                    SET allowed_roles = ?, chunk_count = ?, uploaded_by = ?, uploaded_at_utc = ?
                    WHERE id = ?
                    """,
                    (", ".join(allowed_roles), chunk_count, uploaded_by, now, exists["id"]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO documents (filename, category, allowed_roles, chunk_count, uploaded_by, uploaded_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (filename, category, ", ".join(allowed_roles), chunk_count, uploaded_by, now),
                )

    def record_audit_entry(self, entry: Dict[str, Any]) -> None:
        if not entry:
            return
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO audit_logs (
                    seq, timestamp_utc, user_id, user_role, action, status, decision,
                    doc_ids, masked_entity_counts, model_name, citations,
                    notes, prev_hash, entry_hash
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(entry["seq"]),
                    str(entry["timestamp_utc"]),
                    str(entry.get("user_id", "system")),
                    str(entry["user_role"]),
                    str(entry["action"]),
                    str(entry.get("status", "Logged")),
                    str(entry["decision"]),
                    json.dumps(entry.get("doc_ids", [])),
                    json.dumps(entry.get("masked_entity_counts", {})),
                    str(entry.get("model_name", "none")),
                    json.dumps(entry.get("citations", [])),
                    str(entry.get("notes", "")),
                    str(entry["prev_hash"]),
                    str(entry["entry_hash"]),
                ),
            )

    def list_users(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT id, username, full_name, role, department FROM users ORDER BY id").fetchall()
            return [dict(r) for r in rows]

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, filename, category, allowed_roles, chunk_count, uploaded_by, uploaded_at_utc FROM documents ORDER BY id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_audit_logs(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT seq, timestamp_utc, user_id, user_role, action, status,
                       doc_ids, masked_entity_counts, model_name, entry_hash
                FROM audit_logs ORDER BY seq DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]
