# 契约与架构规范 (`cookbook_feed_rank`)

## 1. 模块边界与依赖拓扑（严格 DAG）

本系统拆分为 7 个物理独立的领域子包，跨模块依赖仅通过公开契约文件（`contracts.py`）、服务门面（`service.py`）或子包入口（`__init__.py`）衔接，严禁直接导入兄弟模块内部引擎文件。

```text
core/menu_wal_db.py (SQLite WAL 存储 + 原子 JSON 落盘)
   ▲                    ▲
   │                    │
M6 menu_quota_planner   │
   ▲        ▲       ▲   │
   │        │       │   │
M1 recipe_signal_prep   │
   ▲   ▲    ▲       │   │
   │   │    │       │   │
M2 cook_intent_model│   │
   ▲   │    │       │   │
   │ M3 season_fresh_decay
   │   ▲    ▲       │   │
   │   │  M5 pantry_fatigue_cap
   │   │    ▲       │   │
   └───┴── M4 cuisine_gap_reranker
            ▲       │   │
            └──── M7 kitchen_rank_audit
```

## 2. 核心数据契约

### 2.1 输入请求（家庭食谱候选与曝光窗）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `request_id` | `string` | 本次推荐请求标识 |
| `household_id` | `string` | 家庭账户标识 |
| `allergens` | `list[string]` | 家庭忌口与过敏原食材列表（触发优先级 100 硬阻断） |
| `recent_exposures` | `list[object]` | 近期曝光记录：`ingredient`, `hours_ago`, `recipe_id`, `impression_count` |
| `candidates` | `list[object]` | 候选食谱列表，含 `recipe_id`, `title`, `cuisine`, `recall_channel`, `channel_raw_score`, `prep_minutes`, `difficulty`, `hist_save_rate`, `hist_cook_rate`, `hist_finish_rate`, `pantry_overlap`, `editorial_seasonal_pin`, `primary_ingredient`, `ingredients`, `step_tokens` |

### 2.2 节气策略版本 (`SeasonalEdition`, M6)

持久化于 SQLite WAL 表 `seasonal_policy_state` 与 `seasonal_policy_history`：

- `edition_id`: 策略版本标识（如 `solar-guyu-2026-v1`）
- `solar_term`: 节气名称（如 `谷雨`、`立夏`）
- `version`: 单调递增整型版本号，用于 CAS 乐观锁校验
- `menu_size`: 默认终排菜单槽位数
- `cuisine_min_gap`: 同菜系在滑动窗内允许再次出现的最小间隔槽数
- `off_season_floor`: 过季食材降权底线（`[0.05, 1.0]`）
- `decay_multiplier`: 鲜度半衰期衰减倍率
- `pantry_exposure_limit` / `pantry_window_hours`: 主食材近期曝光频控上限与统计窗口
- `temperature` / `abstention_min_prob` / `abstention_min_margin`: 精排温度缩放与拒识门限
- `in_season_ingredients`: 当前节气应季食材表
- `cuisine_weights`: 菜系目标配额权重映射
- `channel_fusion_weights`: 多召回通道融合权重映射

### 2.3 精排与重排不变量（由 M7 逐单核验）

1. `edition_propagation`: M6 活跃策略版本、配额计划、M3 鲜度评估、M5 频控裁决与 M4 终排菜单的 `(edition_id, policy_version)` 完全一致。
2. `quota_conservation`: M6 最大余额法分配的各菜系整数槽位之和严格等于目标槽位数（`conservation_delta == 0`）。
3. `cuisine_min_gap`: 终排菜单不存在未经 `GapRelaxationEvent` 登记的菜系最小间隔违规。
4. `hard_block_isolation`: 任何触发 `ALLERGEN_HARD_BLOCK` 或 `EXPIRED_INGREDIENT_BLOCK` 的食谱严禁出现在终排菜单中。
5. `recipe_deduplication`: 终排菜单内 `recipe_id` 唯一无重复。
6. `numeric_finiteness`: 终排菜单所有分值与乘子均为有限实数，无 `NaN` / `Infinity`。
7. `dish_single_seat`: 终排菜单内同一 `dish_key` 只占一席；同菜多路召回副本不得各自占位。
8. `dish_merge_reconciliation`: M1 折叠的同菜来源副本与 M4 `dish_merges` 台账一一对账，既不漏登也不作为独立席位复活。

### 2.4 同菜识别规则（M1 `dish_identity`）

- 判定证据为**标题 + 食材集合的联合证据**：主料相同不足以并菜；标题差一字（`油焖春笋` vs `油焖笋`）需食材重合度达标才并。
- 阈值偏保守，取“宁漏并、不误并”：仅编号差异（`菜单1` vs `菜单2`）直接判为不同菜；无法给出联合证据时保留为不同菜。
- 阈值映射随请求以 `dish_identity.policy` 输出，便于审计对账。

## 3. CLI 与 HTTP 接口清单

### 3.1 CLI 子命令 (`python3 -m cookbook_feed_rank.cli`)

- `demo [--menu-size N]`: 运行春季时令食谱正常样例并输出完整 JSON。
- `degraded [--menu-size N]`: 运行含过敏冲突、过期海鲜、`NaN` 脏字段与重复 ID 的降级样例。
- `rank-menu --input <file.json> [--menu-size N] [--no-persist]`: 对指定候选文件执行完整编排。
- `set-season-policy --expected-version V [--solar-term ...] [--cuisine-min-gap ...]`: 以乐观锁更新 SQLite WAL 节气策略；版本冲突时向 `stderr` 输出 JSON 并以退出码 `2` 终止。

### 3.2 HTTP REST API (`python3 -m cookbook_feed_rank.server`)

| 方法 | 路径 | 所属模块 | 说明 |
| --- | --- | --- | --- |
| `GET` | `/healthz` | 系统 | 返回服务状态、SQLite `journal_mode`（`wal`）及活跃策略版本 |
| `GET` | `/routes` | 系统 | 返回全量路由目录 |
| `GET` | `/api/policy` | M6 | 查询当前节气策略版本与变更历史 |
| `POST` | `/api/policy` | M6 | 提交乐观锁策略更新，版本冲突返回 `409 Conflict` |
| `POST` | `/api/quotas/plan` | M6 | 按最大余额法计算菜系整数配额计划 |
| `POST` | `/api/signals/prepare` | M1 | 清洗打包食谱特征并返回单条/拼批不变性核验结果 |
| `POST` | `/api/intent/score` | M2 | 输出三分类校准概率、拒识标记与校准诊断指标 |
| `POST` | `/api/season/decay` | M3 | 计算节气食材半衰期衰减与过季降权乘子 |
| `POST` | `/api/fatigue/evaluate` | M5 | 执行主食材曝光窗频控与规则冲突裁决 |
| `POST` | `/api/menu/rank` | M4 + 全链路 | 执行 M6→M1→M2→M3→M5→M4→M7 完整重排并返回终排菜单与审计记录 |
| `GET` | `/api/audits` | M7 | 查询 SQLite WAL 中最近落盘的终排审计台账 |
