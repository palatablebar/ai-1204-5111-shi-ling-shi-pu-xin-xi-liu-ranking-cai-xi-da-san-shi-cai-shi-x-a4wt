"""Service facade for M1 recipe signal preprocessing and batch packing."""

from __future__ import annotations

from typing import Any, Sequence

from .contracts import PreparedRecipeSignal, RawRecipeInput, SignalBatch
from .signal_packer import pack_recipe_signals


class RecipeSignalPrepService:
    """Prepares single or batched recipe candidates with invariance and safe degradation."""

    def prepare_from_dicts(
        self,
        request_id: str,
        raw_candidates: Sequence[dict[str, Any]] | None,
    ) -> SignalBatch:
        if not raw_candidates:
            return pack_recipe_signals(request_id=request_id, raw_candidates=())
        parsed = [
            RawRecipeInput.from_dict(item)
            for item in raw_candidates
            if isinstance(item, dict)
        ]
        return pack_recipe_signals(request_id=request_id, raw_candidates=parsed)

    def prepare_single(
        self,
        request_id: str,
        raw_candidate: dict[str, Any],
    ) -> PreparedRecipeSignal:
        batch = self.prepare_from_dicts(request_id=request_id, raw_candidates=[raw_candidate])
        if not batch.signals:
            raise ValueError("Unable to prepare single recipe signal from empty input")
        return batch.signals[0]

    def verify_batch_invariance(
        self,
        request_id: str,
        raw_candidates: Sequence[dict[str, Any]],
        tolerance: float = 1e-12,
    ) -> dict[str, Any]:
        """Verify that every candidate's feature vector matches solo inference within tolerance."""
        batched = self.prepare_from_dicts(request_id=request_id, raw_candidates=raw_candidates)
        by_id_raw: dict[str, dict[str, Any]] = {}
        for item in raw_candidates:
            if isinstance(item, dict):
                rid = str(item.get("recipe_id") or "").strip()
                if rid and rid not in by_id_raw:
                    by_id_raw[rid] = item

        max_abs_diff = 0.0
        mismatches: list[str] = []
        for sig in batched.signals:
            raw_item = by_id_raw.get(sig.recipe_id)
            if raw_item is None:
                continue
            solo = self.prepare_single(request_id=f"{request_id}-solo", raw_candidate=raw_item)
            for a, b in zip(sig.feature_vector, solo.feature_vector):
                diff = abs(a - b)
                if diff > max_abs_diff:
                    max_abs_diff = diff
                if diff > tolerance:
                    mismatches.append(sig.recipe_id)
                    break

        return {
            "request_id": request_id,
            "checked_items": len(batched.signals),
            "max_abs_diff": max_abs_diff,
            "invariant": len(mismatches) == 0,
            "mismatched_ids": mismatches,
        }
