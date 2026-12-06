"""Stdlib ThreadingHTTPServer exposing health, routing metadata, and M1..M7 REST endpoints."""

from __future__ import annotations

import argparse
import json
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from cookbook_feed_rank import CookbookRankRuntime
from cookbook_feed_rank.core.menu_wal_db import OptimisticLockError
from cookbook_feed_rank.menu_quota_planner.contracts import PolicyUpdateRequest


ROUTE_CATALOG: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "module": "system", "summary": "Service and SQLite WAL liveness check"},
    {"method": "GET", "path": "/routes", "module": "system", "summary": "List available API routes"},
    {"method": "GET", "path": "/api/policy", "module": "menu_quota_planner", "summary": "Read active seasonal policy edition and history"},
    {"method": "POST", "path": "/api/policy", "module": "menu_quota_planner", "summary": "Optimistic-locked update of seasonal policy edition"},
    {"method": "POST", "path": "/api/quotas/plan", "module": "menu_quota_planner", "summary": "Compute Largest Remainder conserved cuisine quota plan"},
    {"method": "POST", "path": "/api/signals/prepare", "module": "recipe_signal_prep", "summary": "Sanitize and pack recipe ingredient signals with invariance check"},
    {"method": "POST", "path": "/api/intent/score", "module": "cook_intent_model", "summary": "Score save/cook/skip intent with temperature calibration"},
    {"method": "POST", "path": "/api/season/decay", "module": "season_fresh_decay", "summary": "Evaluate solar-term half-life ingredient freshness decay"},
    {"method": "POST", "path": "/api/fatigue/evaluate", "module": "pantry_fatigue_cap", "summary": "Evaluate pantry exposure window and resolve rule conflicts"},
    {"method": "POST", "path": "/api/menu/rank", "module": "cuisine_gap_reranker", "summary": "Run full end-to-end seasonal ranking, cuisine gap rerank, and M7 audit"},
    {"method": "GET", "path": "/api/audits", "module": "kitchen_rank_audit", "summary": "List recent menu audit ledger records from SQLite WAL"},
]


class CookbookHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared CookbookRankRuntime instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: CookbookRankRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, CookbookRequestHandler)


class CookbookRequestHandler(BaseHTTPRequestHandler):
    """JSON HTTP handler routing requests to M1..M7 services."""

    server: CookbookHTTPServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("Request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        runtime = self.server.runtime

        if path == "/healthz":
            edition = runtime.quota_planner.get_active_edition()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "journal_mode": runtime.store.fetch_journal_mode(),
                    "active_edition_id": edition.edition_id,
                    "active_version": edition.version,
                    "solar_term": edition.solar_term,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTE_CATALOG})
            return

        if path == "/api/policy":
            edition = runtime.quota_planner.get_active_edition()
            history = runtime.quota_planner.get_history(limit=10)
            self._send_json(
                HTTPStatus.OK,
                {"edition": edition.to_dict(), "history": history},
            )
            return

        if path == "/api/audits":
            entries = runtime.audit_service.list_recent_audits(limit=25)
            self._send_json(HTTPStatus.OK, {"audits": entries, "count": len(entries)})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        runtime = self.server.runtime

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
            return

        try:
            if path == "/api/policy":
                if "expected_version" not in body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "expected_version is required for optimistic locking"},
                    )
                    return
                in_season_raw = body.get("in_season_ingredients")
                in_season = (
                    tuple(str(x) for x in in_season_raw)
                    if isinstance(in_season_raw, list)
                    else None
                )
                weights_raw = body.get("cuisine_weights")
                weights = (
                    {str(k): float(v) for k, v in weights_raw.items()}
                    if isinstance(weights_raw, dict)
                    else None
                )
                req = PolicyUpdateRequest(
                    expected_version=int(body["expected_version"]),
                    solar_term=body.get("solar_term"),
                    edition_id=body.get("edition_id"),
                    menu_size=int(body["menu_size"]) if body.get("menu_size") is not None else None,
                    cuisine_min_gap=(
                        int(body["cuisine_min_gap"])
                        if body.get("cuisine_min_gap") is not None
                        else None
                    ),
                    off_season_floor=(
                        float(body["off_season_floor"])
                        if body.get("off_season_floor") is not None
                        else None
                    ),
                    decay_multiplier=(
                        float(body["decay_multiplier"])
                        if body.get("decay_multiplier") is not None
                        else None
                    ),
                    pantry_exposure_limit=(
                        int(body["pantry_exposure_limit"])
                        if body.get("pantry_exposure_limit") is not None
                        else None
                    ),
                    pantry_window_hours=(
                        float(body["pantry_window_hours"])
                        if body.get("pantry_window_hours") is not None
                        else None
                    ),
                    temperature=(
                        float(body["temperature"])
                        if body.get("temperature") is not None
                        else None
                    ),
                    in_season_ingredients=in_season,
                    cuisine_weights=weights,
                    actor=str(body.get("actor") or "http-client"),
                    change_note=str(body.get("change_note") or "http seasonal update"),
                )
                updated = runtime.update_seasonal_policy(req)
                self._send_json(HTTPStatus.OK, {"edition": updated})
                return

            if path == "/api/quotas/plan":
                total_slots = body.get("total_slots")
                cuisines_raw = body.get("available_cuisines")
                cuisines = (
                    {str(c) for c in cuisines_raw} if isinstance(cuisines_raw, list) else None
                )
                plan = runtime.quota_planner.build_quota_plan(
                    total_slots=int(total_slots) if total_slots is not None else None,
                    available_cuisines=cuisines,
                )
                self._send_json(HTTPStatus.OK, {"quota_plan": plan.to_dict()})
                return

            if path == "/api/signals/prepare":
                req_id = str(body.get("request_id") or "api-prep")
                candidates = body.get("candidates") if isinstance(body.get("candidates"), list) else []
                batch = runtime.signal_prep.prepare_from_dicts(req_id, candidates)
                invariance = runtime.signal_prep.verify_batch_invariance(req_id, candidates)
                self._send_json(
                    HTTPStatus.OK,
                    {"signal_batch": batch.to_dict(), "invariance": invariance},
                )
                return

            if path == "/api/intent/score":
                req_id = str(body.get("request_id") or "api-intent")
                candidates = body.get("candidates") if isinstance(body.get("candidates"), list) else []
                edition = runtime.quota_planner.get_active_edition()
                batch = runtime.signal_prep.prepare_from_dicts(req_id, candidates)
                scored = runtime.intent_model.score_batch(batch, edition=edition)
                self._send_json(HTTPStatus.OK, scored.to_dict())
                return

            if path == "/api/season/decay":
                req_id = str(body.get("request_id") or "api-season")
                candidates = body.get("candidates") if isinstance(body.get("candidates"), list) else []
                edition = runtime.quota_planner.get_active_edition()
                batch = runtime.signal_prep.prepare_from_dicts(req_id, candidates)
                decayed = runtime.season_decay.evaluate_batch(batch, edition=edition)
                self._send_json(HTTPStatus.OK, decayed.to_dict())
                return

            if path == "/api/fatigue/evaluate":
                req_id = str(body.get("request_id") or "api-fatigue")
                candidates = body.get("candidates") if isinstance(body.get("candidates"), list) else []
                exposures = runtime.fatigue_cap.parse_exposures(body.get("recent_exposures"))
                allergens = body.get("allergens") if isinstance(body.get("allergens"), list) else []
                edition = runtime.quota_planner.get_active_edition()
                batch = runtime.signal_prep.prepare_from_dicts(req_id, candidates)
                seasonal = runtime.season_decay.evaluate_batch(batch, edition=edition)
                fatigue = runtime.fatigue_cap.evaluate_batch(
                    batch=batch,
                    edition=edition,
                    exposures=exposures,
                    allergens=allergens,
                    seasonal_batch=seasonal,
                )
                self._send_json(HTTPStatus.OK, fatigue.to_dict())
                return

            if path == "/api/menu/rank":
                menu_size_raw = body.get("menu_size")
                menu_size = int(menu_size_raw) if menu_size_raw is not None else None
                persist = bool(body.get("persist_audit", True))
                result = runtime.rank_feed_payload(
                    body,
                    menu_size_override=menu_size,
                    persist_audit=persist,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except OptimisticLockError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": str(exc),
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                },
            )
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
    report_dir: str | Path | None = None,
) -> CookbookHTTPServer:
    root = Path(__file__).resolve().parents[2]
    resolved_db = Path(db_path or os.environ.get("COOKBOOK_DB_PATH") or "data/cookbook_menu.db")
    resolved_cfg = Path(
        config_path
        or os.environ.get("COOKBOOK_POLICY_CONFIG")
        or (root / "configs" / "seasonal_menu_policy.json")
    )
    resolved_reports = Path(
        report_dir or os.environ.get("COOKBOOK_REPORT_DIR") or "data/reports"
    )
    runtime = CookbookRankRuntime(
        db_path=resolved_db,
        config_path=resolved_cfg,
        report_dir=resolved_reports,
    )
    return CookbookHTTPServer((host, port), runtime)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run cookbook_feed_rank HTTP server")
    parser.add_argument("--host", default=os.environ.get("COOKBOOK_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("COOKBOOK_PORT", "8000")))
    parser.add_argument("--db", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--report-dir", default=None)
    args = parser.parse_args()

    httpd = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        config_path=args.config,
        report_dir=args.report_dir,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
