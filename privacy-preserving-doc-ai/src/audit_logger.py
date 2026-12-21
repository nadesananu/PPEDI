"""
Tamper-Evident SHA-256 Hash-Chained Audit Logger.
Logs access events, masked entity counts, and verifiable citations WITHOUT storing raw PII.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TamperEvidentAuditLogger:
    """Append-only JSONL audit trail where each entry hashes the previous entry."""

    def __init__(self, log_path: str | Path = "audit_trail.jsonl") -> None:
        self.log_path = Path(log_path)
        self.entries: List[Dict[str, Any]] = []
        if self.log_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        self.entries = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                self.entries.append(json.loads(line))

    def _compute_hash(self, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def log_event(
        self,
        user_role: str,
        action: str,
        decision: str,
        doc_ids: List[str],
        masked_entity_counts: Dict[str, int],
        model_name: str = "none",
        citations: Optional[List[str]] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        prev_hash = self.entries[-1]["entry_hash"] if self.entries else "GENESIS"
        payload = {
            "seq": len(self.entries) + 1,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "user_role": user_role,
            "action": action,
            "decision": decision,
            "doc_ids": doc_ids,
            "masked_entity_counts": masked_entity_counts,
            "model_name": model_name,
            "citations": citations or [],
            "notes": notes,
            "prev_hash": prev_hash,
        }
        entry_hash = self._compute_hash(payload)
        record = {**payload, "entry_hash": entry_hash}
        self.entries.append(record)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=True) + "\n")
        return record

    def verify_integrity(self) -> bool:
        """Verify that no audit log entry has been altered or deleted."""
        expected_prev = "GENESIS"
        for entry in self.entries:
            if entry["prev_hash"] != expected_prev:
                return False
            payload = {k: v for k, v in entry.items() if k != "entry_hash"}
            if self._compute_hash(payload) != entry["entry_hash"]:
                return False
            expected_prev = entry["entry_hash"]
        return True

    def contains_raw_pii(self, forbidden_strings: List[str]) -> List[str]:
        """Privacy check: confirm none of the raw secret strings appear anywhere in the audit log."""
        if not self.log_path.exists():
            return []
        raw_log = self.log_path.read_text(encoding="utf-8")
        return [s for s in forbidden_strings if s and s in raw_log]
