"""Seasonal household cookbook feed ranking, freshness decay, fatigue capping, and cuisine gap reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from cookbook_feed_rank.cook_intent_model.service import CookIntentModelService
from cookbook_feed_rank.core.menu_wal_db import MenuWalStore
from cookbook_feed_rank.cuisine_gap_reranker.service import CuisineGapRerankerService
from cookbook_feed_rank.kitchen_rank_audit.contracts import PipelineAuditInputs
from cookbook_feed_rank.kitchen_rank_audit.service import KitchenRankAuditService
from cookbook_feed_rank.menu_quota_planner.contracts import PolicyUpdateRequest
from cookbook_feed_rank.menu_quota_planner.service import QuotaPlannerService
from cookbook_feed_rank.pantry_fatigue_cap.service import PantryFatigueCapService
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService
from cookbook_feed_rank.season_fresh_decay.service import SeasonFreshDecayService


class CookbookRankRuntime:
    """End-to-end orchestrator wiring M1..M7 over a shared SQLite WAL policy & audit store."""

    def __init__(
        self,
        db_path: str | Path,
        config_path: str | Path | None = None,
        report_dir: str | Path = "data/reports",
    ) -> None:
        self.store = MenuWalStore(db_path)
        self.quota_planner = QuotaPlannerService(self.store, config_path=config_path)
        self.signal_prep = RecipeSignalPrepService()
        self.intent_model = CookIntentModelService()
        self.season_decay = SeasonFreshDecayService()
        self.fatigue_cap = PantryFatigueCapService()
        self.gap_reranker = CuisineGapRerankerService()
        self.audit_service = KitchenRankAuditService(self.store, report_dir=report_dir)

    def rank_feed_payload(
        self,
        payload: dict[str, Any],
        menu_size_override: int | None = None,
        persist_audit: bool = True,
    ) -> dict[str, Any]:
        """Execute M6 -> M1 -> M2 -> M3 -> M5 -> M4 -> M7 pipeline on a household feed payload."""
        request_id = str(payload.get("request_id") or "req-anonymous")
        household_id = str(payload.get("household_id") or "hh-default")
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raw_candidates = []
        raw_exposures = payload.get("recent_exposures")
        if not isinstance(raw_exposures, list):
            raw_exposures = []
        raw_allergens = payload.get("allergens")
        allergens = [str(a) for a in raw_allergens] if isinstance(raw_allergens, list) else []

        # M6: Read committed seasonal policy edition and compute conserved cuisine quotas
        edition = self.quota_planner.get_active_edition()

        # M1: Sanitize & pack variable-length recipe ingredient sequences
        signal_batch = self.signal_prep.prepare_from_dicts(
            request_id=request_id,
            raw_candidates=raw_candidates,
        )

        # M2: Score save/cook/skip intent with stable softmax and temperature calibration
        intent_batch = self.intent_model.score_batch(signal_batch, edition=edition)

        # M3: Evaluate solar-term half-life ingredient freshness decay & off-season demotion
        seasonal_batch = self.season_decay.evaluate_batch(signal_batch, edition=edition)

        # M5: Evaluate recent pantry exposure fatigue and arbitrate safety vs editorial rules
        exposures = self.fatigue_cap.parse_exposures(raw_exposures)
        fatigue_batch = self.fatigue_cap.evaluate_batch(
            batch=signal_batch,
            edition=edition,
            exposures=exposures,
            allergens=allergens,
            seasonal_batch=seasonal_batch,
        )

        # M6 quota plan restricted to cuisines present among non-suppressed candidates when available
        eligible_cuisines = {
            sig.cuisine
            for sig in signal_batch.signals
            if not fatigue_batch.decision_by_id[sig.recipe_id].hard_blocked
            and fatigue_batch.decision_by_id[sig.recipe_id].final_action != "SUPPRESS"
        }
        quota_plan = self.quota_planner.build_quota_plan(
            total_slots=menu_size_override,
            available_cuisines=eligible_cuisines or None,
            edition=edition,
        )

        # M4: Calibrate heterogeneous recall channels, fuse scores, and enforce cuisine min-gap
        ranked_menu = self.gap_reranker.rerank(
            batch=signal_batch,
            intent_batch=intent_batch,
            seasonal_batch=seasonal_batch,
            fatigue_batch=fatigue_batch,
            edition=edition,
            quota_plan=quota_plan,
        )

        # M7: Verify cross-module invariants, persist WAL audit ledger, and export atomic JSON
        audit_inputs = PipelineAuditInputs(
            household_id=household_id,
            edition=edition,
            quota_plan=quota_plan,
            intent_batch=intent_batch,
            seasonal_batch=seasonal_batch,
            fatigue_batch=fatigue_batch,
            ranked_menu=ranked_menu,
            signal_batch=signal_batch,
        )
        audit_record = (
            self.audit_service.audit_and_persist(audit_inputs)
            if persist_audit
            else self.audit_service.verify_only(audit_inputs)
        )

        return {
            "request_id": request_id,
            "household_id": household_id,
            "edition": edition.to_dict(),
            "signal_summary": {
                "candidate_count": len(signal_batch.signals),
                "max_ingredient_len": signal_batch.max_ingredient_len,
                "duplicate_ids_dropped": list(signal_batch.duplicate_ids_dropped),
                "empty_fallback_used": signal_batch.empty_fallback_used,
                "degraded_count": signal_batch.degraded_count,
                "distinct_dish_count": signal_batch.dish_identity.dish_count,
            },
            "dish_identity": signal_batch.dish_identity.to_dict(),
            "calibration_metrics": intent_batch.metrics.to_dict(),
            "quota_plan": quota_plan.to_dict(),
            "fatigue_summary": {
                "suppressed_count": fatigue_batch.suppressed_count,
                "conflict_count": fatigue_batch.conflict_count,
            },
            "ranked_menu": ranked_menu.to_dict(),
            "audit": audit_record.to_dict(),
        }

    def update_seasonal_policy(self, request: PolicyUpdateRequest) -> dict[str, Any]:
        updated = self.quota_planner.update_edition(request)
        return updated.to_dict()


__all__ = ["CookbookRankRuntime"]
