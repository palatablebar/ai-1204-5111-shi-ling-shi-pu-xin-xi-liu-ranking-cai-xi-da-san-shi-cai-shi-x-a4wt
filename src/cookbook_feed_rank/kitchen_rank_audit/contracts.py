"""Data contracts for final menu audit ledgers and multi-module invariant verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cookbook_feed_rank.cook_intent_model.contracts import CookIntentBatchResult
from cookbook_feed_rank.cuisine_gap_reranker.contracts import RankedMenuResult
from cookbook_feed_rank.menu_quota_planner.contracts import QuotaAllocationPlan, SeasonalEdition
from cookbook_feed_rank.pantry_fatigue_cap.contracts import FatigueBatchResult
from cookbook_feed_rank.recipe_signal_prep.contracts import SignalBatch
from cookbook_feed_rank.season_fresh_decay.contracts import SeasonalDecayBatchResult


@dataclass(frozen=True)
class PipelineAuditInputs:
    """Bundled outputs from M2..M6 submitted to M7 for cross-module reconciliation."""

    household_id: str
    edition: SeasonalEdition
    quota_plan: QuotaAllocationPlan
    intent_batch: CookIntentBatchResult
    seasonal_batch: SeasonalDecayBatchResult
    fatigue_batch: FatigueBatchResult
    ranked_menu: RankedMenuResult
    signal_batch: SignalBatch | None = None


@dataclass(frozen=True)
class InvariantCheckOutcome:
    """Result of one invariant check executed against the ranked menu."""

    code: str
    passed: bool
    detail: str
    observed_value: Any = None
    expected_value: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "passed": self.passed,
            "detail": self.detail,
            "observed_value": self.observed_value,
            "expected_value": self.expected_value,
        }


@dataclass(frozen=True)
class MenuAuditRecord:
    """Persisted audit ledger record and atomic JSON report summary."""

    audit_id: str
    request_id: str
    household_id: str
    edition_id: str
    policy_version: int
    solar_term: str
    passed: bool
    served_count: int
    gap_violations: int
    documented_relaxations: int
    quota_drift: int
    hard_block_leaks: int
    duplicate_recipe_leaks: int
    non_finite_scores: int
    checks: tuple[InvariantCheckOutcome, ...] = field(default_factory=tuple)
    report_path: str = ""
    recorded_at: str = ""
    # Same-dish seat reconciliation
    distinct_dishes_served: int = 0
    dish_seat_merges: int = 0
    merged_source_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "audit_id": self.audit_id,
            "request_id": self.request_id,
            "household_id": self.household_id,
            "edition_id": self.edition_id,
            "policy_version": self.policy_version,
            "solar_term": self.solar_term,
            "passed": self.passed,
            "served_count": self.served_count,
            "gap_violations": self.gap_violations,
            "documented_relaxations": self.documented_relaxations,
            "quota_drift": self.quota_drift,
            "hard_block_leaks": self.hard_block_leaks,
            "duplicate_recipe_leaks": self.duplicate_recipe_leaks,
            "non_finite_scores": self.non_finite_scores,
            "distinct_dishes_served": self.distinct_dishes_served,
            "dish_seat_merges": self.dish_seat_merges,
            "merged_source_ids": list(self.merged_source_ids),
            "checks": [c.to_dict() for c in self.checks],
            "report_path": self.report_path,
            "recorded_at": self.recorded_at,
        }
