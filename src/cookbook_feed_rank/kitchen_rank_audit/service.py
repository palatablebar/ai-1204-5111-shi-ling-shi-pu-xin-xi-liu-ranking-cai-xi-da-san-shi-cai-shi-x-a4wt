"""Service facade for M7 menu audit verification, SQLite WAL ledgering, and atomic JSON export."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from cookbook_feed_rank.core.menu_wal_db import MenuWalStore, write_json_atomic

from .contracts import MenuAuditRecord, PipelineAuditInputs
from .ledger_verifier import verify_pipeline_invariants


class KitchenRankAuditService:
    """Reconciles ranked menu invariants, writes SQLite WAL ledger, and exports atomic JSON report."""

    def __init__(self, store: MenuWalStore, report_dir: str | Path) -> None:
        self.store = store
        self.report_dir = Path(report_dir)

    def audit_and_persist(
        self,
        inputs: PipelineAuditInputs,
        export_filename: str | None = None,
    ) -> MenuAuditRecord:
        record = verify_pipeline_invariants(inputs)
        safe_name = export_filename or f"{record.audit_id}.json"
        target_path = self.report_dir / safe_name

        report_payload = {
            "audit": record.to_dict(),
            "edition": inputs.edition.to_dict(),
            "quota_plan": inputs.quota_plan.to_dict(),
            "calibration_metrics": inputs.intent_batch.metrics.to_dict(),
            "signal_summary": (
                {
                    "candidate_count": len(inputs.signal_batch.signals),
                    "distinct_dish_count": inputs.signal_batch.dish_identity.dish_count,
                    "duplicate_ids_dropped": list(inputs.signal_batch.duplicate_ids_dropped),
                    "allowed_same_dish_sources": list(inputs.signal_batch.merged_recipe_ids),
                }
                if inputs.signal_batch is not None
                else {}
            ),
            "dish_identity": (
                inputs.signal_batch.dish_identity.to_dict()
                if inputs.signal_batch is not None
                else {}
            ),
            "ranked_menu": inputs.ranked_menu.to_dict(),
            "fatigue_summary": {
                "suppressed_count": inputs.fatigue_batch.suppressed_count,
                "conflict_count": inputs.fatigue_batch.conflict_count,
            },
        }
        written_path = write_json_atomic(target_path, report_payload)
        final_record = replace(record, report_path=str(written_path))

        ledger_entry = final_record.to_dict()
        self.store.record_audit_entry(ledger_entry)
        return final_record

    def list_recent_audits(self, limit: int = 20) -> list[dict[str, Any]]:
        return self.store.list_audit_entries(limit=limit)

    def verify_only(self, inputs: PipelineAuditInputs) -> MenuAuditRecord:
        """Run invariant checks in memory without writing files or database records."""
        return verify_pipeline_invariants(inputs)
