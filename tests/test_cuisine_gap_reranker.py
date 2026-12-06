"""Unit tests for M4 cuisine_gap_reranker."""

from __future__ import annotations

import unittest

from cookbook_feed_rank.cook_intent_model.service import CookIntentModelService
from cookbook_feed_rank.cuisine_gap_reranker.service import CuisineGapRerankerService
from cookbook_feed_rank.menu_quota_planner.contracts import SeasonalEdition
from cookbook_feed_rank.menu_quota_planner.quota_allocator import allocate_largest_remainder
from cookbook_feed_rank.pantry_fatigue_cap.service import PantryFatigueCapService
from cookbook_feed_rank.recipe_signal_prep.service import RecipeSignalPrepService
from cookbook_feed_rank.season_fresh_decay.service import SeasonFreshDecayService


def _build_edition(min_gap: int = 2, menu_size: int = 6) -> SeasonalEdition:
    return SeasonalEdition(
        edition_id="solar-guyu-test-v1",
        solar_term="谷雨",
        version=1,
        menu_size=menu_size,
        cuisine_min_gap=min_gap,
        off_season_floor=0.42,
        decay_multiplier=1.0,
        pantry_exposure_limit=2,
        pantry_window_hours=48.0,
        temperature=1.1,
        abstention_min_prob=0.28,
        abstention_min_margin=0.08,
        in_season_ingredients=("春笋", "芦笋", "河虾", "香椿", "蒜薹", "荠菜"),
        cuisine_weights={"川菜": 0.34, "粤菜": 0.33, "淮扬菜": 0.33},
        channel_fusion_weights={
            "editorial_solar": 0.35,
            "collaborative_cook": 0.35,
            "trending_home": 0.15,
            "pantry_match": 0.15,
        },
        ingredient_half_life_hours={"seafood": 12.0, "leafy_green": 18.0, "spring_shoot": 28.0},
    )


def _cand(
    rid: str,
    cuisine: str,
    channel: str,
    raw_score: float,
    ing_name: str = "春笋",
    save_rate: float = 0.45,
    cook_rate: float = 0.42,
    finish_rate: float = 0.90,
    pantry_overlap: float = 0.85,
    prep_minutes: int = 18,
    difficulty: int = 1,
) -> dict:
    return {
        "recipe_id": rid,
        "title": f"{cuisine}-{rid}",
        "cuisine": cuisine,
        "recall_channel": channel,
        "channel_raw_score": raw_score,
        "prep_minutes": prep_minutes,
        "difficulty": difficulty,
        "hist_save_rate": save_rate,
        "hist_cook_rate": cook_rate,
        "hist_finish_rate": finish_rate,
        "pantry_overlap": pantry_overlap,
        "editorial_seasonal_pin": False,
        "primary_ingredient": ing_name,
        "ingredients": [
            {"name": ing_name, "category": "spring_shoot", "age_hours": 6.0, "shelf_life_hours": 72.0, "grams": 220.0, "weight": 1.0}
        ],
        "step_tokens": ["备料", "翻炒"],
    }


class TestCuisineGapReranker(unittest.TestCase):
    def setUp(self) -> None:
        self.prep = RecipeSignalPrepService()
        self.intent = CookIntentModelService()
        self.season = SeasonFreshDecayService()
        self.fatigue = PantryFatigueCapService()
        self.reranker = CuisineGapRerankerService()

    def _run_pipeline(self, candidates: list[dict], edition: SeasonalEdition, allergens: list[str] | None = None):
        batch = self.prep.prepare_from_dicts("req-rerank", candidates)
        intent_res = self.intent.score_batch(batch, edition=edition)
        season_res = self.season.evaluate_batch(batch, edition=edition)
        fatigue_res = self.fatigue.evaluate_batch(
            batch=batch,
            edition=edition,
            allergens=allergens or [],
            seasonal_batch=season_res,
        )
        quota_plan = allocate_largest_remainder(edition, total_slots=edition.menu_size)
        return self.reranker.rerank(batch, intent_res, season_res, fatigue_res, edition, quota_plan)

    def test_channel_scale_calibration_prevents_magnitude_domination(self) -> None:
        """High-magnitude channel scores (e.g. 50000) cannot drown out [0, 1] channel scores."""
        ed = _build_edition(min_gap=1, menu_size=4)
        cands = [
            _cand("rcp-trend-hi", "川菜", "trending_home", 50000.0, "蒜薹", save_rate=0.32, cook_rate=0.28),
            _cand("rcp-trend-lo", "川菜", "trending_home", 12000.0, "蒜薹", save_rate=0.30, cook_rate=0.26),
            _cand("rcp-collab-hi", "粤菜", "collaborative_cook", 0.94, "芦笋", save_rate=0.52, cook_rate=0.50),
            _cand("rcp-collab-lo", "淮扬菜", "collaborative_cook", 0.55, "春笋", save_rate=0.40, cook_rate=0.38),
        ]
        # Anti-naive baseline: raw channel score sort puts both trending_home recipes at ranks 1 & 2
        naive_top = sorted(cands, key=lambda c: -c["channel_raw_score"])[0]["recipe_id"]
        self.assertEqual(naive_top, "rcp-trend-hi")

        result = self._run_pipeline(cands, ed)
        # Calibrated multi-channel fusion promotes the superior collaborative_cook recipe to rank 1
        self.assertEqual(result.items[0].recipe_id, "rcp-collab-hi")
        for item in result.items:
            self.assertGreaterEqual(item.calibrated_channel_score, 0.0)
            self.assertLessEqual(item.calibrated_channel_score, 1.0)

    def test_sliding_window_enforces_cuisine_min_gap(self) -> None:
        """Sliding-window scheduler prevents clustered cuisines from repeating within min_gap."""
        ed = _build_edition(min_gap=2, menu_size=6)
        cands = [
            _cand("sc-1", "川菜", "editorial_solar", 99.0, "春笋", 0.55, 0.55),
            _cand("sc-2", "川菜", "editorial_solar", 98.0, "蒜薹", 0.54, 0.54),
            _cand("sc-3", "川菜", "editorial_solar", 97.0, "芦笋", 0.53, 0.53),
            _cand("gd-1", "粤菜", "editorial_solar", 85.0, "芦笋", 0.45, 0.42),
            _cand("gd-2", "粤菜", "editorial_solar", 83.0, "河虾", 0.44, 0.41),
            _cand("hy-1", "淮扬菜", "editorial_solar", 82.0, "春笋", 0.43, 0.40),
            _cand("hy-2", "淮扬菜", "editorial_solar", 80.0, "荠菜", 0.42, 0.39),
        ]
        res = self._run_pipeline(cands, ed)
        self.assertEqual(len(res.items), 6)
        self.assertEqual(len(res.relaxations), 0)
        cuisines = [item.cuisine for item in res.items]
        for idx in range(len(cuisines)):
            window = cuisines[max(0, idx - ed.cuisine_min_gap) : idx]
            self.assertNotIn(cuisines[idx], window)

    def test_pool_scarcity_records_explicit_gap_relaxation_event(self) -> None:
        ed = _build_edition(min_gap=2, menu_size=3)
        cands = [
            _cand("sc-only-1", "川菜", "editorial_solar", 92.0),
            _cand("sc-only-2", "川菜", "editorial_solar", 88.0),
            _cand("sc-only-3", "川菜", "editorial_solar", 84.0),
        ]
        res = self._run_pipeline(cands, ed)
        self.assertEqual(len(res.items), 3)
        self.assertEqual(len(res.relaxations), 2)
        self.assertTrue(res.items[1].gap_relaxed)
        self.assertEqual(res.relaxations[0].reason, "candidate_pool_cuisine_scarcity")

    def test_hard_blocked_candidates_never_enter_ranked_menu(self) -> None:
        ed = _build_edition(min_gap=1, menu_size=3)
        cands = [
            _cand("rcp-peanut", "川菜", "editorial_solar", 99.0, "花生"),
            _cand("rcp-safe-1", "粤菜", "editorial_solar", 85.0, "芦笋"),
            _cand("rcp-safe-2", "淮扬菜", "editorial_solar", 80.0, "春笋"),
        ]
        res = self._run_pipeline(cands, ed, allergens=["花生"])
        ids = [item.recipe_id for item in res.items]
        self.assertNotIn("rcp-peanut", ids)
        self.assertIn("rcp-peanut", res.dropped_suppressed_ids)

    def test_abstained_candidates_are_placed_strictly_after_confident_items(self) -> None:
        ed = _build_edition(min_gap=1, menu_size=3)
        cands = [
            _cand("rcp-good-1", "粤菜", "editorial_solar", 88.0, "芦笋", 0.48, 0.46),
            _cand("rcp-good-2", "淮扬菜", "editorial_solar", 85.0, "春笋", 0.46, 0.44),
            _cand(
                "rcp-abstain",
                "川菜",
                "editorial_solar",
                95.0,
                "蒜薹",
                save_rate=0.02,
                cook_rate=0.01,
                finish_rate=0.20,
                pantry_overlap=0.10,
                prep_minutes=90,
                difficulty=5,
            ),
        ]
        res = self._run_pipeline(cands, ed)
        self.assertEqual(res.items[-1].recipe_id, "rcp-abstain")
        self.assertTrue(res.items[-1].abstained_backup)

    def test_inspect_channel_calibration_reports_all_channels(self) -> None:
        ed = _build_edition()
        batch = self.prep.prepare_from_dicts(
            "req-inspect",
            [
                _cand("a", "川菜", "trending_home", 500.0),
                _cand("b", "粤菜", "collaborative_cook", 0.80),
            ],
        )
        report = self.reranker.inspect_channel_calibration(batch, ed)
        self.assertEqual(len(report["channel_stats"]), 2)
        self.assertIn("a", report["calibrated_scores"])
        self.assertIn("b", report["calibrated_scores"])


if __name__ == "__main__":
    unittest.main()
