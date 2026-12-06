"""Unit tests for M6 menu_quota_planner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from cookbook_feed_rank.core.menu_wal_db import MenuWalStore, OptimisticLockError
from cookbook_feed_rank.menu_quota_planner.contracts import PolicyUpdateRequest
from cookbook_feed_rank.menu_quota_planner.service import QuotaPlannerService


class TestMenuQuotaPlanner(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_m6_")
        self.db_path = Path(self.tmp.name) / "quota.db"
        self.store = MenuWalStore(self.db_path)
        self.planner = QuotaPlannerService(self.store)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_sqlite_wal_mode_and_optimistic_lock_conflict(self) -> None:
        """SQLite runs in WAL mode and rejects stale expected_version updates."""
        self.assertEqual(self.store.fetch_journal_mode(), "wal")
        v1 = self.planner.get_active_edition()
        self.assertEqual(v1.version, 1)

        v2 = self.planner.update_edition(
            PolicyUpdateRequest(
                expected_version=1,
                solar_term="立夏",
                cuisine_min_gap=3,
                actor="chef-a",
                change_note="advance to lixia",
            )
        )
        self.assertEqual(v2.version, 2)
        self.assertEqual(v2.solar_term, "立夏")
        self.assertEqual(v2.cuisine_min_gap, 3)

        # Concurrent writer holding stale expected_version=1 must fail with OptimisticLockError
        with self.assertRaises(OptimisticLockError) as ctx:
            self.planner.update_edition(
                PolicyUpdateRequest(
                    expected_version=1,
                    solar_term="小满",
                    actor="chef-b",
                    change_note="stale overwrite attempt",
                )
            )
        self.assertEqual(ctx.exception.expected_version, 1)
        self.assertEqual(ctx.exception.actual_version, 2)
        self.assertEqual(self.planner.get_active_edition().solar_term, "立夏")

    def test_largest_remainder_conserves_exact_integer_slot_sum(self) -> None:
        """Largest Remainder Method conserves total slots even under repeating 1/3 weights."""
        self.planner.update_edition(
            PolicyUpdateRequest(
                expected_version=1,
                menu_size=10,
                cuisine_weights={"川菜": 1.0, "粤菜": 1.0, "淮扬菜": 1.0},
            )
        )
        plan = self.planner.build_quota_plan(total_slots=10)
        self.assertEqual(sum(plan.allocations.values()), 10)
        self.assertEqual(plan.conservation_delta, 0)
        self.assertEqual(sorted(plan.allocations.values()), [3, 3, 4])

    def test_largest_remainder_deterministic_tie_breaking_and_odd_totals(self) -> None:
        """Quota conservation holds across varied menu sizes with deterministic tie-breaking."""
        self.planner.update_edition(
            PolicyUpdateRequest(
                expected_version=1,
                cuisine_weights={
                    "川菜": 0.17,
                    "粤菜": 0.19,
                    "鲁菜": 0.13,
                    "淮扬菜": 0.21,
                    "湘菜": 0.11,
                    "家常菜": 0.19,
                },
            )
        )
        for slots in (1, 5, 7, 11, 13, 17, 23):
            plan_a = self.planner.build_quota_plan(total_slots=slots)
            plan_b = self.planner.build_quota_plan(total_slots=slots)
            self.assertEqual(sum(plan_a.allocations.values()), slots)
            self.assertEqual(plan_a.conservation_delta, 0)
            self.assertEqual(plan_a.allocations, plan_b.allocations)

    def test_available_cuisines_filter_rebalances_conserved_slots(self) -> None:
        plan = self.planner.build_quota_plan(
            total_slots=9,
            available_cuisines={"川菜", "粤菜"},
        )
        self.assertEqual(set(plan.allocations.keys()), {"川菜", "粤菜"})
        self.assertEqual(sum(plan.allocations.values()), 9)
        self.assertEqual(plan.conservation_delta, 0)

    def test_policy_history_records_committed_editions(self) -> None:
        self.planner.update_edition(
            PolicyUpdateRequest(expected_version=1, solar_term="立夏", actor="ops-1", change_note="n1")
        )
        self.planner.update_edition(
            PolicyUpdateRequest(expected_version=2, solar_term="小满", actor="ops-2", change_note="n2")
        )
        history = self.planner.get_history(limit=10)
        self.assertEqual(len(history), 3)
        self.assertEqual([h["version"] for h in history], [3, 2, 1])

    def test_invalid_policy_parameters_rejected_without_advancing_version(self) -> None:
        with self.assertRaises(ValueError):
            self.planner.update_edition(
                PolicyUpdateRequest(expected_version=1, cuisine_weights={})
            )
        self.assertEqual(self.planner.get_active_edition().version, 1)


if __name__ == "__main__":
    unittest.main()
