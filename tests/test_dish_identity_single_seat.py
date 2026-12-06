"""Regression tests for same-dish identity resolution and single-seat reranking."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from cookbook_feed_rank import CookbookRankRuntime
from cookbook_feed_rank.cli import main as cli_main
from cookbook_feed_rank.cuisine_gap_reranker.gap_scheduler import calibrate_channel_scores
from cookbook_feed_rank.recipe_signal_prep.dish_identity import (
    DishSignature,
    assign_dish_clusters,
    match_dish_signatures,
)
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _scenario_path() -> Path:
    return _project_root() / "sample_data" / "same_dish_multi_recall.json"


def _sig(title: str, ingredients: list[str], primary: str) -> DishSignature:
    return DishSignature.from_parts(title, ingredients, primary)


class TestDishIdentity(unittest.TestCase):
    def test_same_dish_across_renumbered_receipts_merges(self) -> None:
        """One dish recalled under a new recipe id keeps its identity via title+ingredients."""
        anchor = _sig("油焖春笋", ["春笋", "生抽"], "春笋")
        variant = _sig("油焖春笋", ["春笋", "生抽", "冰糖"], "春笋")
        self.assertTrue(match_dish_signatures(anchor, variant).same_dish)

    def test_missing_single_character_title_still_matches(self) -> None:
        """Title-only matching would miss 油焖春笋 vs 油焖笋; combined evidence catches it."""
        anchor = _sig("油焖春笋", ["春笋", "生抽"], "春笋")
        dropped = _sig("油焖笋", ["春笋", "生抽"], "春笋")
        match = match_dish_signatures(anchor, dropped)
        self.assertTrue(match.same_dish)
        self.assertEqual(match.reason, "one_char_title_delta_with_ingredient_overlap")

    def test_distinct_preparations_sharing_primary_ingredient_do_not_merge(self) -> None:
        """Primary-ingredient-only matching would over-merge 春笋炖鸡 and 油焖春笋."""
        chicken = _sig("春笋炖鸡", ["春笋", "鸡腿肉"], "春笋")
        braised = _sig("油焖春笋", ["春笋", "生抽"], "春笋")
        waxed = _sig("春笋炒腊肉", ["春笋", "腊肉"], "春笋")
        self.assertFalse(match_dish_signatures(chicken, braised).same_dish)
        self.assertFalse(match_dish_signatures(chicken, waxed).same_dish)
        self.assertFalse(match_dish_signatures(braised, waxed).same_dish)

    def test_numbered_titles_are_distinct_without_strong_ingredient_evidence(self) -> None:
        anchor = _sig("菜单1", ["春笋"], "春笋")
        other = _sig("菜单2", ["豆腐"], "豆腐")
        self.assertFalse(match_dish_signatures(anchor, other).same_dish)

    def test_cluster_assignment_is_order_independent(self) -> None:
        entries = [
            ("r-1", "油焖春笋", _sig("油焖春笋", ["春笋", "生抽"], "春笋")),
            ("r-2", "油焖笋", _sig("油焖笋", ["春笋", "生抽"], "春笋")),
            ("r-3", "春笋炖鸡", _sig("春笋炖鸡", ["春笋", "鸡腿肉"], "春笋")),
        ]
        keys_a, clusters_a = assign_dish_clusters(entries)
        keys_b, clusters_b = assign_dish_clusters(list(reversed(entries)))
        self.assertEqual(len(clusters_a), 2)
        self.assertEqual(
            {cluster.dish_key for cluster in clusters_a},
            {cluster.dish_key for cluster in clusters_b},
        )
        self.assertEqual(keys_a["r-2"], keys_a["r-1"])
        self.assertNotEqual(keys_a["r-3"], keys_a["r-1"])


class TestSameDishSingleSeat(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_same_dish_")
        self.tmp_root = Path(self.tmp.name)
        self.runtime = CookbookRankRuntime(
            db_path=self.tmp_root / "dish.db",
            config_path=_project_root() / "configs" / "seasonal_menu_policy.json",
            report_dir=self.tmp_root / "reports",
        )
        self.payload = json.loads(_scenario_path().read_text(encoding="utf-8"))

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_one_dish_occupies_exactly_one_menu_slot(self) -> None:
        result = self.runtime.rank_feed_payload(self.payload, menu_size_override=5, persist_audit=False)
        items = result["ranked_menu"]["items"]
        dish_keys = [item["dish_key"] for item in items]
        self.assertEqual(len(dish_keys), len(set(dish_keys)))
        self.assertEqual(result["ranked_menu"]["dish_seat_counts"]["distinct_dishes"], len(items))
        # Both duplicated dishes appear as one seat each.
        titles = [item["title"] for item in items]
        self.assertEqual(sum(1 for t in titles if t.startswith("油焖春笋")), 1)
        self.assertEqual(sum(1 for t in titles if "花蛤" in t), 1)
        # Distinct dishes sharing 春笋 must still be kept apart.
        self.assertIn("春笋炖鸡", titles)
        self.assertIn("春笋炒腊肉", titles)
        self.assertIn("油焖春笋河虾仁", titles)

    def test_kept_copy_chosen_by_fusion_quality_not_numbering(self) -> None:
        self.runtime.rank_feed_payload(self.payload, menu_size_override=5, persist_audit=False)
        result = self.runtime.rank_feed_payload(self.payload, menu_size_override=5, persist_audit=False)
        merges = {m["dish_key"]: m for m in result["ranked_menu"]["dish_merges"]}
        # 花蛤 copy rcp-f-606 (higher fused quality) is kept over rcp-g-707 (№2).
        clams = next(m for key, m in merges.items() if "花蛤" in key)
        self.assertEqual(clams["keep_recipe_id"], "rcp-f-606")
        self.assertIn("rcp-g-707", clams["merged_source_ids"])
        self.assertEqual(clams["keep_reason"], "highest_fused_score")
        for merge in merges.values():
            self.assertTrue(merge["keep_recipe_id"])
            self.assertTrue(merge["merged_source_ids"])
            self.assertTrue(merge["representative_placed"])

    def test_merged_sources_are_reconciled_in_audit(self) -> None:
        result = self.runtime.rank_feed_payload(self.payload, menu_size_override=5)
        self.assertTrue(result["audit"]["passed"])
        check = next(c for c in result["audit"]["checks"] if c["code"] == "dish_merge_reconciliation")
        self.assertTrue(check["passed"])
        check_seat = next(c for c in result["audit"]["checks"] if c["code"] == "dish_single_seat")
        self.assertTrue(check_seat["passed"])
        self.assertGreaterEqual(result["audit"]["dish_seat_merges"], 2)
        self.assertIn("rcp-g-707", result["audit"]["merged_source_ids"])
        report = json.loads(Path(result["audit"]["report_path"]).read_text(encoding="utf-8"))
        self.assertIn("dish_merges", report["ranked_menu"])
        self.assertIn("dish_identity", report)

    def test_duplicate_same_channel_hit_does_not_shift_sibling_scores(self) -> None:
        """A renumbered repeat in one channel must not move any other dish's calibrated score."""
        edition = self.runtime.quota_planner.get_active_edition()
        prep = RecipeSignalPrepService()

        def cand(rid: str, title: str, raw: float) -> dict:
            return {
                "recipe_id": rid,
                "title": title,
                "cuisine": "川菜",
                "recall_channel": "trending_home",
                "channel_raw_score": raw,
                "prep_minutes": 18,
                "difficulty": 2,
                "hist_save_rate": 0.42,
                "hist_cook_rate": 0.36,
                "hist_finish_rate": 0.88,
                "pantry_overlap": 0.8,
                "editorial_seasonal_pin": False,
                "primary_ingredient": "蒜薹",
                "ingredients": [
                    {"name": "蒜薹", "category": "leafy_green", "age_hours": 8.0, "shelf_life_hours": 60.0, "grams": 200.0, "weight": 1.0}
                ],
                "step_tokens": ["备料", "快炒"],
            }

        base = [
            cand("hi", "回锅蒜薹", 90000.0),
            cand("mid", "蒜薹炒肉", 50000.0),
            cand("lo", "蒜薹炒蛋", 1000.0),
            cand("other2", "蒜薹烧肉", 20000.0),
        ]
        duplicate = cand("mid-dup", "蒜薹炒肉", 50000.0)  # renumbered repeat of "mid"

        base_batch = prep.prepare_from_dicts("req-base", base)
        dup_batch = prep.prepare_from_dicts("req-dup", base + [duplicate])
        self.assertEqual(base_batch.dish_identity.dish_count, 4)
        self.assertEqual(dup_batch.dish_identity.dish_count, 4)
        self.assertIn("mid-dup", dup_batch.merged_recipe_ids)

        cal_base, _ = calibrate_channel_scores(base_batch.signals, edition.channel_fusion_weights)
        cal_dup, _ = calibrate_channel_scores(dup_batch.signals, edition.channel_fusion_weights)
        for rid in ("hi", "mid", "lo", "other2"):
            self.assertAlmostEqual(cal_base[rid], cal_dup[rid], places=12)

    def test_menu_entry_exposes_dish_identity_via_cli(self) -> None:
        import contextlib
        import io

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(
                ["rank-menu", "--input", str(_scenario_path()), "--menu-size", "5", "--no-persist"]
            )
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertIn("dish_identity", parsed)
        self.assertEqual(parsed["dish_identity"]["dish_count"], 7)
        self.assertEqual(parsed["dish_identity"]["merged_cluster_count"], 2)


class TestDishClusterSafetyPropagation(unittest.TestCase):
    """A hard block on any recall copy must suppress the whole dish, not just one copy."""

    def _edition(self):
        from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition

        return SeasonalEdition.from_dict(
            {
                "edition_id": "safety-test",
                "solar_term": "谷雨",
                "version": 1,
                "menu_size": 3,
                "cuisine_min_gap": 1,
                "cuisine_weights": {"家常菜": 1.0},
                "channel_fusion_weights": {"pantry_match": 1.0, "editorial_solar": 0.3},
            }
        )

    @staticmethod
    def _cand(rid: str, channel: str, title: str, ingredients: list[str], score: float) -> dict:
        return {
            "recipe_id": rid,
            "title": title,
            "cuisine": "家常菜",
            "recall_channel": channel,
            "channel_raw_score": score,
            "prep_minutes": 10,
            "difficulty": 1,
            "hist_save_rate": 0.4,
            "hist_cook_rate": 0.4,
            "hist_finish_rate": 0.9,
            "pantry_overlap": 0.8,
            "primary_ingredient": ingredients[0],
            "ingredients": [{"name": name} for name in ingredients],
            "step_tokens": ["备料"],
        }

    def test_any_blocked_copy_suppresses_whole_dish_and_audit_reconciles(self) -> None:
        from cookbook_feed_rank.cook_intent_model.service import CookIntentModelService
        from cookbook_feed_rank.cuisine_gap_reranker.service import CuisineGapRerankerService
        from cookbook_feed_rank.kitchen_rank_audit.contracts import PipelineAuditInputs
        from cookbook_feed_rank.kitchen_rank_audit.ledger_verifier import verify_pipeline_invariants
        from cookbook_feed_rank.menu_quota_planner.quota_allocator import allocate_largest_remainder
        from cookbook_feed_rank.pantry_fatigue_cap.service import PantryFatigueCapService
        from cookbook_feed_rank.season_fresh_decay.service import SeasonFreshDecayService

        edition = self._edition()
        candidates = [
            self._cand("a-allergen", "editorial_solar", "油焖春笋", ["春笋", "花生"], 90.0),
            self._cand("a-clean-dup", "pantry_match", "油焖春笋", ["春笋", "生抽"], 8.0),
            self._cand("b-safe", "pantry_match", "清炒芦笋", ["芦笋"], 9.0),
        ]
        prep = RecipeSignalPrepService()
        batch = prep.prepare_from_dicts("r", candidates)
        intent = CookIntentModelService().score_batch(batch, edition=edition)
        seasonal = SeasonFreshDecayService().evaluate_batch(batch, edition=edition)
        fatigue = PantryFatigueCapService().evaluate_batch(
            batch=batch, edition=edition, allergens=["花生"], seasonal_batch=seasonal
        )
        quota = allocate_largest_remainder(edition, total_slots=3)
        menu = CuisineGapRerankerService().rerank(batch, intent, seasonal, fatigue, edition, quota)

        served = {item.recipe_id for item in menu.items}
        self.assertNotIn("a-allergen", served)
        # The cleanly-scored duplicate must not bypass the dish-level allergen block.
        self.assertNotIn("a-clean-dup", served)
        record = verify_pipeline_invariants(
            PipelineAuditInputs(
                household_id="hh",
                edition=edition,
                quota_plan=quota,
                intent_batch=intent,
                seasonal_batch=seasonal,
                fatigue_batch=fatigue,
                ranked_menu=menu,
                signal_batch=batch,
            )
        )
        self.assertTrue(record.passed)


if __name__ == "__main__":
    unittest.main()
