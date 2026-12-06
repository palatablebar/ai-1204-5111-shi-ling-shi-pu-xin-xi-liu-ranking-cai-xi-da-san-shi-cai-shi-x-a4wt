"""Command-line interface for cookbook_feed_rank (demo, degraded, rank-menu, set-season-policy)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from cookbook_feed_rank import CookbookRankRuntime
from cookbook_feed_rank.core.menu_wal_db import OptimisticLockError
from cookbook_feed_rank.menu_quota_planner.contracts import PolicyUpdateRequest


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_config_path() -> Path:
    env_cfg = os.environ.get("COOKBOOK_POLICY_CONFIG")
    if env_cfg:
        return Path(env_cfg)
    return _project_root() / "configs" / "seasonal_menu_policy.json"


def _load_json_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Input JSON file not found: {path}")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return loaded


def _build_runtime(
    db_path: str | None,
    report_dir: str | None,
    config_path: str | None,
    ephemeral: bool = False,
) -> tuple[CookbookRankRuntime, tempfile.TemporaryDirectory[str] | None]:
    cfg = Path(config_path) if config_path else _default_config_path()
    if ephemeral and db_path is None and report_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="cookbook_cli_")
        tmp_root = Path(tmp.name)
        runtime = CookbookRankRuntime(
            db_path=tmp_root / "cookbook_menu.db",
            config_path=cfg,
            report_dir=tmp_root / "reports",
        )
        return runtime, tmp

    resolved_db = Path(db_path or os.environ.get("COOKBOOK_DB_PATH") or "data/cookbook_menu.db")
    resolved_reports = Path(
        report_dir or os.environ.get("COOKBOOK_REPORT_DIR") or "data/reports"
    )
    runtime = CookbookRankRuntime(
        db_path=resolved_db,
        config_path=cfg,
        report_dir=resolved_reports,
    )
    return runtime, None


def _cmd_demo(args: argparse.Namespace) -> int:
    sample_path = _project_root() / "sample_data" / "spring_home_recipes.json"
    payload = _load_json_file(sample_path)
    runtime, tmp_ctx = _build_runtime(
        db_path=args.db,
        report_dir=args.report_dir,
        config_path=args.config,
        ephemeral=True,
    )
    try:
        result = runtime.rank_feed_payload(
            payload,
            menu_size_override=args.menu_size,
            persist_audit=True,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _cmd_degraded(args: argparse.Namespace) -> int:
    sample_path = _project_root() / "sample_data" / "degraded_kitchen_feed.json"
    payload = _load_json_file(sample_path)
    runtime, tmp_ctx = _build_runtime(
        db_path=args.db,
        report_dir=args.report_dir,
        config_path=args.config,
        ephemeral=True,
    )
    try:
        result = runtime.rank_feed_payload(
            payload,
            menu_size_override=args.menu_size,
            persist_audit=True,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _cmd_rank_menu(args: argparse.Namespace) -> int:
    payload = _load_json_file(Path(args.input))
    runtime, tmp_ctx = _build_runtime(
        db_path=args.db,
        report_dir=args.report_dir,
        config_path=args.config,
        ephemeral=args.db is None and args.report_dir is None,
    )
    try:
        result = runtime.rank_feed_payload(
            payload,
            menu_size_override=args.menu_size,
            persist_audit=not args.no_persist,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _cmd_set_season_policy(args: argparse.Namespace) -> int:
    runtime, tmp_ctx = _build_runtime(
        db_path=args.db,
        report_dir=args.report_dir,
        config_path=args.config,
        ephemeral=False,
    )
    try:
        in_season = (
            tuple(x.strip() for x in args.in_season.split(",") if x.strip())
            if args.in_season
            else None
        )
        cuisine_weights = (
            json.loads(args.cuisine_weights) if args.cuisine_weights else None
        )
        req = PolicyUpdateRequest(
            expected_version=args.expected_version,
            solar_term=args.solar_term,
            edition_id=args.edition_id,
            menu_size=args.menu_size,
            cuisine_min_gap=args.cuisine_min_gap,
            off_season_floor=args.off_season_floor,
            decay_multiplier=args.decay_multiplier,
            pantry_exposure_limit=args.pantry_exposure_limit,
            pantry_window_hours=args.pantry_window_hours,
            temperature=args.temperature,
            in_season_ingredients=in_season,
            cuisine_weights=cuisine_weights,
            actor=args.actor,
            change_note=args.note,
        )
        updated = runtime.update_seasonal_policy(req)
        print(json.dumps({"status": "updated", "edition": updated}, ensure_ascii=False, indent=2))
        return 0
    except OptimisticLockError as exc:
        err_payload = {
            "status": "conflict",
            "error": str(exc),
            "expected_version": exc.expected_version,
            "actual_version": exc.actual_version,
        }
        print(json.dumps(err_payload, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cookbook-feed-rank",
        description="时令食谱信息流精排与菜系打散食材时效重排命令行工具",
    )
    parser.add_argument("--db", default=None, help="SQLite WAL 数据库路径")
    parser.add_argument("--config", default=None, help="节气策略 JSON 配置路径")
    parser.add_argument("--report-dir", default=None, help="审计报告导出目录")

    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="运行正常春季时令食谱样例并输出终排菜单与审计结果")
    p_demo.add_argument("--menu-size", type=int, default=None, help="覆盖菜单槽位数")
    p_demo.set_defaults(func=_cmd_demo)

    p_deg = sub.add_parser("degraded", help="运行脏数据/冲突规则降级样例验证鲁棒性")
    p_deg.add_argument("--menu-size", type=int, default=None, help="覆盖菜单槽位数")
    p_deg.set_defaults(func=_cmd_degraded)

    p_rank = sub.add_parser("rank-menu", help="对指定候选食谱 JSON 执行端到端精排重排")
    p_rank.add_argument("--input", required=True, help="候选食谱与曝光窗 JSON 文件路径")
    p_rank.add_argument("--menu-size", type=int, default=None, help="覆盖菜单槽位数")
    p_rank.add_argument("--no-persist", action="store_true", help="仅内存核验不落盘审计报告")
    p_rank.set_defaults(func=_cmd_rank_menu)

    p_pol = sub.add_parser("set-season-policy", help="以乐观锁更新 SQLite WAL 节气与配额策略")
    p_pol.add_argument("--expected-version", type=int, required=True, help="乐观锁期望版本号")
    p_pol.add_argument("--solar-term", default=None, help="目标节气（如 立夏、霜降）")
    p_pol.add_argument("--edition-id", default=None, help="自定义策略版本标识")
    p_pol.add_argument("--menu-size", type=int, default=None, help="菜单总槽位数")
    p_pol.add_argument("--cuisine-min-gap", type=int, default=None, help="菜系最小间隔槽数")
    p_pol.add_argument("--off-season-floor", type=float, default=None, help="过季食材降权底线")
    p_pol.add_argument("--decay-multiplier", type=float, default=None, help="鲜度衰减倍率")
    p_pol.add_argument("--pantry-exposure-limit", type=int, default=None, help="主食材频控上限")
    p_pol.add_argument("--pantry-window-hours", type=float, default=None, help="主食材频控窗口小时数")
    p_pol.add_argument("--temperature", type=float, default=None, help="温度缩放校准系数")
    p_pol.add_argument("--in-season", default=None, help="逗号分隔的应季食材列表")
    p_pol.add_argument("--cuisine-weights", default=None, help="JSON 格式菜系权重映射")
    p_pol.add_argument("--actor", default="cli-operator", help="操作者标识")
    p_pol.add_argument("--note", default="cli seasonal update", help="变更备注")
    p_pol.set_defaults(func=_cmd_set_season_policy)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
