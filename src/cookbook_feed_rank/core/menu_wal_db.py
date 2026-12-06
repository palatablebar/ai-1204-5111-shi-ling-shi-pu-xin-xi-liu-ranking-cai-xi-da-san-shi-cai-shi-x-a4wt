"""SQLite WAL persistence engine and atomic JSON writer for seasonal menu policies and audit ledgers."""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


class OptimisticLockError(RuntimeError):
    """Raised when an optimistic CAS update encounters a stale policy version."""

    def __init__(self, edition_key: str, expected_version: int, actual_version: int) -> None:
        self.edition_key = edition_key
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Optimistic lock conflict on '{edition_key}': "
            f"expected version {expected_version}, found version {actual_version}"
        )


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_json_atomic(target_path: str | Path, payload: dict[str, Any]) -> Path:
    """Write a JSON document atomically via temp file + fsync + os.replace."""
    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return destination


class MenuWalStore:
    """Thread-safe SQLite WAL store managing seasonal policy editions and audit ledgers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seasonal_policy_state (
                    policy_key TEXT PRIMARY KEY,
                    edition_id TEXT NOT NULL,
                    solar_term TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    policy_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seasonal_policy_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    policy_key TEXT NOT NULL,
                    edition_id TEXT NOT NULL,
                    solar_term TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    policy_json TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    change_note TEXT NOT NULL,
                    committed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kitchen_audit_ledger (
                    audit_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    household_id TEXT NOT NULL,
                    edition_id TEXT NOT NULL,
                    policy_version INTEGER NOT NULL,
                    passed INTEGER NOT NULL,
                    served_count INTEGER NOT NULL,
                    gap_violations INTEGER NOT NULL,
                    quota_drift INTEGER NOT NULL,
                    dish_seat_merges INTEGER NOT NULL DEFAULT 0,
                    report_path TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                )
                """
            )
            columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(kitchen_audit_ledger);").fetchall()
            }
            if "dish_seat_merges" not in columns:
                # Lightweight forward migration for ledgers created before same-dish seats.
                conn.execute(
                    "ALTER TABLE kitchen_audit_ledger "
                    "ADD COLUMN dish_seat_merges INTEGER NOT NULL DEFAULT 0"
                )

    def fetch_journal_mode(self) -> str:
        conn = self._connect()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else "unknown"
        finally:
            conn.close()

    def get_active_policy(self, policy_key: str = "default") -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT policy_key, edition_id, solar_term, version, policy_json, updated_at
                FROM seasonal_policy_state
                WHERE policy_key = ?
                """,
                (policy_key,),
            ).fetchone()
            if row is None:
                return None
            payload = json.loads(row["policy_json"])
            payload["edition_id"] = row["edition_id"]
            payload["solar_term"] = row["solar_term"]
            payload["version"] = int(row["version"])
            payload["updated_at"] = row["updated_at"]
            return payload
        finally:
            conn.close()

    def seed_policy_if_absent(
        self,
        policy_data: dict[str, Any],
        policy_key: str = "default",
        actor: str = "bootstrap",
    ) -> dict[str, Any]:
        with self.transaction() as conn:
            existing = conn.execute(
                "SELECT version, edition_id, solar_term, policy_json, updated_at "
                "FROM seasonal_policy_state WHERE policy_key = ?",
                (policy_key,),
            ).fetchone()
            if existing is not None:
                parsed = json.loads(existing["policy_json"])
                parsed["version"] = int(existing["version"])
                parsed["edition_id"] = existing["edition_id"]
                parsed["solar_term"] = existing["solar_term"]
                parsed["updated_at"] = existing["updated_at"]
                return parsed

            now = utc_now_iso()
            version = max(1, int(policy_data.get("version", 1)))
            edition_id = str(policy_data.get("edition_id") or f"solar-v{version}")
            solar_term = str(policy_data.get("solar_term") or "谷雨")
            stored = dict(policy_data)
            stored["version"] = version
            stored["edition_id"] = edition_id
            stored["solar_term"] = solar_term
            stored["updated_at"] = now
            serialized = json.dumps(stored, ensure_ascii=False, sort_keys=True)

            conn.execute(
                """
                INSERT INTO seasonal_policy_state (
                    policy_key, edition_id, solar_term, version, policy_json, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (policy_key, edition_id, solar_term, version, serialized, now),
            )
            conn.execute(
                """
                INSERT INTO seasonal_policy_history (
                    policy_key, edition_id, solar_term, version, policy_json,
                    changed_by, change_note, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (policy_key, edition_id, solar_term, version, serialized, actor, "initial seed", now),
            )
            return stored

    def compare_and_swap_policy(
        self,
        expected_version: int,
        updated_policy: dict[str, Any],
        policy_key: str = "default",
        actor: str = "operator",
        change_note: str = "policy update",
    ) -> dict[str, Any]:
        """Optimistic locking update (CAS) in SQLite WAL transaction."""
        with self.transaction() as conn:
            current = conn.execute(
                "SELECT version FROM seasonal_policy_state WHERE policy_key = ?",
                (policy_key,),
            ).fetchone()
            if current is None:
                raise OptimisticLockError(policy_key, expected_version, 0)
            actual_version = int(current["version"])
            if actual_version != expected_version:
                raise OptimisticLockError(policy_key, expected_version, actual_version)

            next_version = actual_version + 1
            now = utc_now_iso()
            solar_term = str(updated_policy.get("solar_term") or "谷雨")
            edition_id = str(
                updated_policy.get("edition_id") or f"solar-{solar_term}-v{next_version}"
            )
            stored = dict(updated_policy)
            stored["version"] = next_version
            stored["edition_id"] = edition_id
            stored["solar_term"] = solar_term
            stored["updated_at"] = now
            serialized = json.dumps(stored, ensure_ascii=False, sort_keys=True)

            cursor = conn.execute(
                """
                UPDATE seasonal_policy_state
                SET edition_id = ?, solar_term = ?, version = ?, policy_json = ?, updated_at = ?
                WHERE policy_key = ? AND version = ?
                """,
                (edition_id, solar_term, next_version, serialized, now, policy_key, expected_version),
            )
            if cursor.rowcount != 1:
                raise OptimisticLockError(policy_key, expected_version, actual_version)

            conn.execute(
                """
                INSERT INTO seasonal_policy_history (
                    policy_key, edition_id, solar_term, version, policy_json,
                    changed_by, change_note, committed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    policy_key,
                    edition_id,
                    solar_term,
                    next_version,
                    serialized,
                    actor,
                    change_note,
                    now,
                ),
            )
            return stored

    def list_policy_history(
        self,
        policy_key: str = "default",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT history_id, edition_id, solar_term, version, changed_by, change_note, committed_at
                FROM seasonal_policy_history
                WHERE policy_key = ?
                ORDER BY version DESC, history_id DESC
                LIMIT ?
                """,
                (policy_key, max(1, int(limit))),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def record_audit_entry(self, entry: dict[str, Any]) -> None:
        with self.transaction() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO kitchen_audit_ledger (
                    audit_id, request_id, household_id, edition_id, policy_version,
                    passed, served_count, gap_violations, quota_drift, dish_seat_merges,
                    report_path, payload_json, recorded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(entry["audit_id"]),
                    str(entry["request_id"]),
                    str(entry["household_id"]),
                    str(entry["edition_id"]),
                    int(entry["policy_version"]),
                    1 if entry["passed"] else 0,
                    int(entry["served_count"]),
                    int(entry["gap_violations"]),
                    int(entry["quota_drift"]),
                    int(entry.get("dish_seat_merges", 0)),
                    str(entry.get("report_path", "")),
                    json.dumps(entry, ensure_ascii=False, sort_keys=True),
                    str(entry.get("recorded_at") or utc_now_iso()),
                ),
            )

    def list_audit_entries(self, limit: int = 20) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT audit_id, request_id, household_id, edition_id, policy_version,
                       passed, served_count, gap_violations, quota_drift, dish_seat_merges,
                       report_path, recorded_at
                FROM kitchen_audit_ledger
                ORDER BY recorded_at DESC, audit_id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
            result: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["passed"] = bool(item["passed"])
                result.append(item)
            return result
        finally:
            conn.close()
