"""End-to-end integration tests covering CLI, HTTP server on port 0, WAL edition propagation, and anti-naive proofs."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from cookbook_feed_rank import CookbookRankRuntime
from cookbook_feed_rank.cli import main as cli_main
from cookbook_feed_rank.menu_quota_planner.contracts import PolicyUpdateRequest
from cookbook_feed_rank.server import create_server


def _project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _http_json(url: str, method: str = "GET", payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="test_e2e_")
        self.tmp_root = Path(self.tmp.name)
        self.cfg_path = _project_root() / "configs" / "seasonal_menu_policy.json"

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_cli_demo_returns_valid_json_and_passes_audit(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["audit"]["passed"])
        self.assertEqual(parsed["audit"]["gap_violations"], 0)
        self.assertEqual(parsed["audit"]["quota_drift"], 0)
        self.assertGreaterEqual(len(parsed["ranked_menu"]["items"]), 8)

    def test_cli_degraded_handles_dirty_inputs_and_conflicts_safely(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(["degraded"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["audit"]["passed"])
        self.assertEqual(parsed["audit"]["hard_block_leaks"], 0)
        self.assertEqual(parsed["audit"]["non_finite_scores"], 0)
        served_ids = {item["recipe_id"] for item in parsed["ranked_menu"]["items"]}
        self.assertNotIn("rcp-bad-allergen-pin", served_ids)
        self.assertNotIn("rcp-bad-expired", served_ids)
        self.assertIn("rcp-ok-extreme-scale-a", parsed["signal_summary"]["duplicate_ids_dropped"])

    def test_cli_set_season_policy_optimistic_lock_and_conflict_code(self) -> None:
        db_file = self.tmp_root / "cli_policy.db"
        out_ok = io.StringIO()
        with contextlib.redirect_stdout(out_ok):
            rc_ok = cli_main(
                [
                    "--db",
                    str(db_file),
                    "--config",
                    str(self.cfg_path),
                    "set-season-policy",
                    "--expected-version",
                    "1",
                    "--solar-term",
                    "立夏",
                    "--cuisine-min-gap",
                    "3",
                ]
            )
        self.assertEqual(rc_ok, 0)
        ok_data = json.loads(out_ok.getvalue())
        self.assertEqual(ok_data["edition"]["version"], 2)
        self.assertEqual(ok_data["edition"]["solar_term"], "立夏")

        err_buf = io.StringIO()
        with contextlib.redirect_stderr(err_buf):
            rc_conflict = cli_main(
                [
                    "--db",
                    str(db_file),
                    "--config",
                    str(self.cfg_path),
                    "set-season-policy",
                    "--expected-version",
                    "1",
                    "--solar-term",
                    "芒种",
                ]
            )
        self.assertEqual(rc_conflict, 2)
        conflict_data = json.loads(err_buf.getvalue())
        self.assertEqual(conflict_data["status"], "conflict")
        self.assertEqual(conflict_data["actual_version"], 2)

    def test_wal_policy_update_propagates_across_m6_m3_m5_m4_m7(self) -> None:
        runtime = CookbookRankRuntime(
            db_path=self.tmp_root / "prop.db",
            config_path=self.cfg_path,
            report_dir=self.tmp_root / "reports",
        )
        sample = json.loads(
            (_project_root() / "sample_data" / "spring_home_recipes.json").read_text(encoding="utf-8")
        )
        res_v1 = runtime.rank_feed_payload(sample)
        self.assertEqual(res_v1["edition"]["version"], 1)
        self.assertEqual(res_v1["ranked_menu"]["policy_version"], 1)
        self.assertEqual(res_v1["audit"]["policy_version"], 1)

        # Commit v2 in M6 SQLite WAL shifting seasonal term, gap, and exposure cap
        runtime.update_seasonal_policy(
            PolicyUpdateRequest(
                expected_version=1,
                solar_term="立夏",
                cuisine_min_gap=3,
                pantry_exposure_limit=1,
                in_season_ingredients=("冬瓜", "花蛤", "芦笋", "蒜薹"),
                actor="e2e-test",
                change_note="shift to early summer",
            )
        )
        res_v2 = runtime.rank_feed_payload(sample)
        self.assertEqual(res_v2["edition"]["version"], 2)
        self.assertEqual(res_v2["quota_plan"]["policy_version"], 2)
        self.assertEqual(res_v2["ranked_menu"]["policy_version"], 2)
        self.assertEqual(res_v2["ranked_menu"]["cuisine_min_gap"], 3)
        self.assertEqual(res_v2["audit"]["policy_version"], 2)
        self.assertTrue(res_v2["audit"]["passed"])
        self.assertTrue(Path(res_v2["audit"]["report_path"]).is_file())

    def test_http_server_on_ephemeral_port_end_to_end(self) -> None:
        httpd = create_server(
            host="127.0.0.1",
            port=0,
            db_path=self.tmp_root / "http.db",
            config_path=self.cfg_path,
            report_dir=self.tmp_root / "http_reports",
        )
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{port}"
        try:
            st_h, health = _http_json(f"{base}/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["journal_mode"], "wal")

            st_r, routes = _http_json(f"{base}/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 9)

            sample = json.loads(
                (_project_root() / "sample_data" / "spring_home_recipes.json").read_text(encoding="utf-8")
            )
            st_m, ranked = _http_json(f"{base}/api/menu/rank", method="POST", payload=sample)
            self.assertEqual(st_m, 200)
            self.assertTrue(ranked["audit"]["passed"])

            st_p, updated = _http_json(
                f"{base}/api/policy",
                method="POST",
                payload={"expected_version": 1, "solar_term": "立夏", "cuisine_min_gap": 2},
            )
            self.assertEqual(st_p, 200)
            self.assertEqual(updated["edition"]["version"], 2)

            st_conflict, err_body = _http_json(
                f"{base}/api/policy",
                method="POST",
                payload={"expected_version": 1, "solar_term": "大暑"},
            )
            self.assertEqual(st_conflict, 409)
            self.assertEqual(err_body["actual_version"], 2)

            st_a, audits = _http_json(f"{base}/api/audits")
            self.assertEqual(st_a, 200)
            self.assertEqual(audits["count"], 1)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)

    def test_anti_naive_counterexample_beats_uncalibrated_raw_greedy_ranking(self) -> None:
        """Counterexample: naive raw-score sort picks allergen/clustered/uncalibrated recipes; full pipeline fixes all three."""
        sample = json.loads(
            (_project_root() / "sample_data" / "spring_home_recipes.json").read_text(encoding="utf-8")
        )
        # Naive baseline sorts purely by channel_raw_score descending
        naive_top10 = sorted(sample["candidates"], key=lambda c: -float(c["channel_raw_score"]))[:10]
        naive_ids = [c["recipe_id"] for c in naive_top10]
        self.assertIn("rcp-sc-04", naive_ids)  # Peanut allergen leaked in naive baseline!
        naive_cuisines = [c["cuisine"] for c in naive_top10]
        naive_gap_violations = sum(
            1
            for i in range(len(naive_cuisines))
            if naive_cuisines[i] in naive_cuisines[max(0, i - 2) : i]
        )
        self.assertGreater(naive_gap_violations, 0)

        runtime = CookbookRankRuntime(
            db_path=self.tmp_root / "anti_naive.db",
            config_path=self.cfg_path,
            report_dir=self.tmp_root / "anti_naive_reports",
        )
        result = runtime.rank_feed_payload(sample)
        ranked_ids = [item["recipe_id"] for item in result["ranked_menu"]["items"]]
        self.assertNotIn("rcp-sc-04", ranked_ids)
        self.assertEqual(result["audit"]["gap_violations"], 0)
        self.assertEqual(result["audit"]["hard_block_leaks"], 0)
        self.assertTrue(result["audit"]["passed"])


if __name__ == "__main__":
    unittest.main()
