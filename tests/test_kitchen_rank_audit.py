"""Unit tests for M7 kitchen_rank_audit."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from cookbook_feed_rank import CookbookRankRuntime
from cookbook_feed_rank.kitchen_rank_audit.contracts import PipelineAuditInputs
from cookbook_feed_rank.kitchen_rank_audit.ledger_verifier import verify_pipeline_invariants


def _sample_payload() -> dict:
    root = Path(__file__).resolve().parents[1]
    return json.loads((root / "sample_data" / "spring_home_recipes.json").read_text(encoding="utf-8"))


class TestKitchenRankAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_m7_")
        tmp_root = Path(self.tmp.name)
        cfg = Path(__file__).resolve().parents[1] / "configs" / "seasonal_menu_policy.json"
        self.runtime = CookbookRankRuntime(
            db_path=tmp_root / "audit.db",
            config_path=cfg,
            report_dir=tmp_root / "reports",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build_valid_inputs(self) -> PipelineAuditInputs:
        payload = _sample_payload()
        edition = self.runtime.quota_planner.get_active_edition()
        sig_batch = self.runtime.signal_prep.prepare_from_dicts(payload["request_id"], payload["candidates"])
        intent = self.runtime.intent_model.score_batch(sig_batch, edition=edition)
        seasonal = self.runtime.season_decay.evaluate_batch(sig_batch, edition=edition)
        exposures = self.runtime.fatigue_cap.parse_exposures(payload["recent_exposures"])
        fatigue = self.runtime.fatigue_cap.evaluate_batch(
            batch=sig_batch,
            edition=edition,
            exposures=exposures,
            allergens=payload["allergens"],
            seasonal_batch=seasonal,
        )
        quota_plan = self.runtime.quota_planner.build_quota_plan(edition=edition)
        ranked = self.runtime.gap_reranker.rerank(
            sig_batch, intent, seasonal, fatigue, edition, quota_plan
        )
        return PipelineAuditInputs(
            household_id=payload["household_id"],
            edition=edition,
            quota_plan=quota_plan,
            intent_batch=intent,
            seasonal_batch=seasonal,
            fatigue_batch=fatigue,
            ranked_menu=ranked,
        )

    def test_valid_pipeline_passes_all_invariants_and_exports_atomic_json(self) -> None:
        inputs = self._build_valid_inputs()
        record = self.runtime.audit_service.audit_and_persist(inputs)
        self.assertTrue(record.passed)
        self.assertEqual(record.gap_violations, 0)
        self.assertEqual(record.quota_drift, 0)
        self.assertEqual(record.hard_block_leaks, 0)
        self.assertEqual(record.duplicate_recipe_leaks, 0)
        self.assertEqual(record.non_finite_scores, 0)

        report_file = Path(record.report_path)
        self.assertTrue(report_file.is_file())
        parsed = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["audit"]["audit_id"], record.audit_id)

        recent = self.runtime.audit_service.list_recent_audits(limit=5)
        self.assertEqual(len(recent), 1)
        self.assertEqual(recent[0]["audit_id"], record.audit_id)

    def test_detects_cross_module_edition_version_mismatch(self) -> None:
        inputs = self._build_valid_inputs()
        stale_seasonal = replace(inputs.seasonal_batch, policy_version=inputs.edition.version + 99)
        tampered = replace(inputs, seasonal_batch=stale_seasonal)
        rec = verify_pipeline_invariants(tampered)
        self.assertFalse(rec.passed)
        check = next(c for c in rec.checks if c.code == "edition_propagation")
        self.assertFalse(check.passed)

    def test_detects_unexplained_cuisine_min_gap_violation(self) -> None:
        inputs = self._build_valid_inputs()
        first = inputs.ranked_menu.items[0]
        forced_repeat = replace(inputs.ranked_menu.items[1], cuisine=first.cuisine, gap_relaxed=False)
        bad_menu = replace(
            inputs.ranked_menu,
            items=(first, forced_repeat) + inputs.ranked_menu.items[2:],
            relaxations=(),
        )
        rec = verify_pipeline_invariants(replace(inputs, ranked_menu=bad_menu))
        self.assertFalse(rec.passed)
        self.assertGreaterEqual(rec.gap_violations, 1)

    def test_detects_quota_conservation_drift(self) -> None:
        inputs = self._build_valid_inputs()
        drifted_quota = replace(inputs.quota_plan, total_slots=inputs.quota_plan.total_slots + 2)
        rec = verify_pipeline_invariants(replace(inputs, quota_plan=drifted_quota))
        self.assertFalse(rec.passed)
        self.assertEqual(rec.quota_drift, 2)

    def test_detects_hard_block_recipe_leak(self) -> None:
        inputs = self._build_valid_inputs()
        suppressed_id = inputs.ranked_menu.dropped_suppressed_ids[0]
        leaked_item = replace(inputs.ranked_menu.items[0], recipe_id=suppressed_id)
        bad_menu = replace(inputs.ranked_menu, items=(leaked_item,) + inputs.ranked_menu.items[1:])
        rec = verify_pipeline_invariants(replace(inputs, ranked_menu=bad_menu))
        self.assertFalse(rec.passed)
        self.assertEqual(rec.hard_block_leaks, 1)

    def test_detects_duplicate_recipe_and_non_finite_score(self) -> None:
        inputs = self._build_valid_inputs()
        item0 = inputs.ranked_menu.items[0]
        dup_nan = replace(inputs.ranked_menu.items[1], recipe_id=item0.recipe_id, fused_score=float("nan"))
        bad_menu = replace(inputs.ranked_menu, items=(item0, dup_nan) + inputs.ranked_menu.items[2:])
        rec = verify_pipeline_invariants(replace(inputs, ranked_menu=bad_menu))
        self.assertFalse(rec.passed)
        self.assertEqual(rec.duplicate_recipe_leaks, 1)
        self.assertEqual(rec.non_finite_scores, 1)


if __name__ == "__main__":
    unittest.main()
