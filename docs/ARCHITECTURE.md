# 架构与核心设计 · 时令食谱信息流精排与菜系打散食材时效重排 (`cookbook_feed_rank`)

- **运行栈**：Python 3.11 标准库（CLI + HTTP JSON API + SQLite WAL）

## 子系统与模块边界

| 子系统 | 核心职责 | 核心源码 | 单元测试 |
| --- | --- | --- | --- |
| 食谱信号打包 (`recipe_signal_prep`) | 候选食谱去重、脏字段清洗、变长食材序列掩码打包与单条/混长拼批推理不变性保障 | `src/cookbook_feed_rank/recipe_signal_prep/contracts.py` `src/cookbook_feed_rank/recipe_signal_prep/signal_packer.py` `src/cookbook_feed_rank/recipe_signal_prep/service.py` | `tests/test_recipe_signal_prep.py` |
| 做饭意图精排 (`cook_intent_model`) | 收藏/跟做/跳过三分类精排打分、数值稳定 Softmax/LogSumExp、温度缩放校准与低置信拒识 | `src/cookbook_feed_rank/cook_intent_model/contracts.py` `src/cookbook_feed_rank/cook_intent_model/intent_scorer.py` `src/cookbook_feed_rank/cook_intent_model/service.py` | `tests/test_cook_intent_model.py` |
| 节气鲜度衰减 (`season_fresh_decay`) | 食材品类半衰期指数衰减、应季食材加权、过期食材强降权与过季底线曲线 | `src/cookbook_feed_rank/season_fresh_decay/contracts.py` `src/cookbook_feed_rank/season_fresh_decay/freshness_curve.py` `src/cookbook_feed_rank/season_fresh_decay/service.py` | `tests/test_season_fresh_decay.py` |
| 菜系打散重排 (`cuisine_gap_reranker`) | 多召回通道分值尺度校准融合、菜系最小间隔滑动窗调度与稀缺池松弛事件登记 | `src/cookbook_feed_rank/cuisine_gap_reranker/contracts.py` `src/cookbook_feed_rank/cuisine_gap_reranker/gap_scheduler.py` `src/cookbook_feed_rank/cuisine_gap_reranker/service.py` | `tests/test_cuisine_gap_reranker.py` |
| 食材疲劳频控 (`pantry_fatigue_cap`) | 近期主食材曝光窗计数、冷却衰减与安全阻断/节气豁免/频控规则优先级冲突裁决 | `src/cookbook_feed_rank/pantry_fatigue_cap/contracts.py` `src/cookbook_feed_rank/pantry_fatigue_cap/fatigue_arbiter.py` `src/cookbook_feed_rank/pantry_fatigue_cap/service.py` | `tests/test_pantry_fatigue_cap.py` |
| 餐单配额规划 (`menu_quota_planner`) | SQLite WAL 节气版本乐观锁更新、策略历史留痕与最大余额法菜系配额守恒分摊 | `src/cookbook_feed_rank/menu_quota_planner/contracts.py` `src/cookbook_feed_rank/menu_quota_planner/quota_allocator.py` `src/cookbook_feed_rank/menu_quota_planner/service.py` | `tests/test_menu_quota_planner.py` |
| 终排审计台账 (`kitchen_rank_audit`) | 跨模块版本一致性、菜系间隔、配额守恒与硬阻断核验，写入 SQLite WAL 台账并原子导出 JSON | `src/cookbook_feed_rank/kitchen_rank_audit/contracts.py` `src/cookbook_feed_rank/kitchen_rank_audit/ledger_verifier.py` `src/cookbook_feed_rank/kitchen_rank_audit/service.py` | `tests/test_kitchen_rank_audit.py` |

## 关键工程约束与不变量

| 约束编号 | 边界场景与工程实现 | 实现位置 | 回归测试 |
| --- | --- | --- | --- |
| INV-01 | 过敏原硬阻断、过期食材阻断、节气推荐豁免与主食材频控多规则并存时，若按触发顺序覆盖会导致过敏菜被节气标签放行：建立严格降序优先级裁决表（过敏原100 > 过期90 > 节气豁免70 > 频控50 > 冷却30），输入顺序无关并输出完整覆盖轨迹 | `src/cookbook_feed_rank/pantry_fatigue_cap/fatigue_arbiter.py:66` | `tests/test_pantry_fatigue_cap.py::TestPantryFatigueCap::test_allergen_hard_block_overrides_seasonal_editorial_pin` `tests/test_pantry_fatigue_cap.py::TestPantryFatigueCap::test_arbitration_is_independent_of_input_rule_ordering` |
| INV-02 | 多并发运营端同时修改节气策略和菜系配额权重时，无版本校验的覆盖写会静默丢失前序提交：SQLite 开启 WAL 模式，采用 `BEGIN IMMEDIATE` + `WHERE version = expected_version` 乐观锁更新，旧版本写入抛出 `OptimisticLockError` 并返回 HTTP 409 / CLI 退出码 2 | `src/cookbook_feed_rank/menu_quota_planner/service.py:100` `src/cookbook_feed_rank/core/menu_wal_db.py:216` | `tests/test_menu_quota_planner.py::TestMenuQuotaPlanner::test_sqlite_wal_mode_and_optimistic_lock_conflict` |
| INV-03 | 浮点权重直接四舍五入分配整数菜单槽位会产生总和漂移（如三等分 10 槽得到 9 或 11）：使用高精度 `Decimal` 实现最大余额法（Hamilton 方法）与确定性平票规则，保证 `sum(allocations) == total_slots` 且 `conservation_delta == 0` | `src/cookbook_feed_rank/menu_quota_planner/quota_allocator.py:33` | `tests/test_menu_quota_planner.py::TestMenuQuotaPlanner::test_largest_remainder_conserves_exact_integer_slot_sum` |
| INV-04 | 精排三分类原始 logit 出现极大正数或极小负数（如 ±900）时直接 `math.exp` 触发上溢或 `0/0` NaN：采用减最大值平移技巧实现 `stable_log_sum_exp` 与 `stable_softmax`，全区间保持有限数值且概率和严格为 1 | `src/cookbook_feed_rank/cook_intent_model/intent_scorer.py:13` | `tests/test_cook_intent_model.py::TestCookIntentModel::test_extreme_positive_and_negative_logits_do_not_overflow` |
| INV-05 | 不同食谱食材数量不等，混长拼批若将零填充行混入均值或批内统计，会导致同条食谱单条与拼批推理结果不一致：特征提取严格逐条独立计算，食材序列池化使用显式 `ing_valid_mask` 过滤填充位，确保单条与混长拼批特征误差 ≤ `1e-12` | `src/cookbook_feed_rank/recipe_signal_prep/signal_packer.py:58` | `tests/test_recipe_signal_prep.py::TestRecipeSignalPrep::test_single_vs_mixed_length_batch_invariance` |
| INV-06 | 未校准精排模型过度自信且对低概率/弱边际/残缺食材样本仍强推，拉低家庭跟做体验：引入温度缩放校准（`logit / T`）、ECE 评估与多条件拒识门控（低有效概率、跳过主导、边界模糊或空食材降级均置 `abstained=True` 降入兜底层） | `src/cookbook_feed_rank/cook_intent_model/intent_scorer.py:82` | `tests/test_cook_intent_model.py::TestCookIntentModel::test_temperature_scaling_flattens_overconfident_probabilities` `tests/test_cook_intent_model.py::TestCookIntentModel::test_low_confidence_or_skip_dominant_triggers_abstention` |
| INV-07 | 多召回通道原始分值量纲悬殊（热门榜 `0..98000` vs 协同过滤 `0..1`）直接融合会令单一通道垄断榜单，且局部高分扎堆破坏菜系多样性：先按通道执行秩混合最小最大校准归入 `[0, 1]` 再加权融合，随后以菜系最小间隔滑动窗与配额优先级调度终排，不足时显式记录松弛事件 | `src/cookbook_feed_rank/cuisine_gap_reranker/gap_scheduler.py:40` `src/cookbook_feed_rank/cuisine_gap_reranker/gap_scheduler.py:170` | `tests/test_cuisine_gap_reranker.py::TestCuisineGapReranker::test_channel_scale_calibration_prevents_magnitude_domination` `tests/test_cuisine_gap_reranker.py::TestCuisineGapReranker::test_sliding_window_enforces_cuisine_min_gap` |
| INV-08 | 空候选集、`NaN`/`Infinity`/负工时/空食材列表及重复 `recipe_id` 直接送入打分器会导致除零或崩溃：入口逐字段有限性校验与边界裁剪、重复 ID 保留首条、空候选返回确定性降级批次、全零掩码安全回退并标注 `sanitized_flags` | `src/cookbook_feed_rank/recipe_signal_prep/signal_packer.py:175` | `tests/test_recipe_signal_prep.py::TestRecipeSignalPrep::test_empty_candidates_safe_fallback` `tests/test_recipe_signal_prep.py::TestRecipeSignalPrep::test_dirty_nan_inf_and_empty_ingredients_sanitized` |
