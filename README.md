> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 时令食谱信息流精排与菜系打散食材时效重排 (`cookbook_feed_rank`)

面向家庭日常做饭推荐场景的纯 Python 3.11 标准库精排与重排后端服务。系统将上游多路召回的家庭食谱候选、食材采摘/存放鲜度与近期家庭主食材曝光窗作为输入，经过信号打包、做饭意图精排、节气食材半衰期衰减、主食材疲劳与安全规则裁决、多路分值校准融合、菜系最小间隔滑动窗重排及终排审计落盘，输出稳定、可验证的家庭推荐菜单。

## 核心特性

- **零第三方依赖**：仅依赖 Python 3.11 标准库（`sqlite3`、`http.server`、`decimal`、`math`、`json`、`argparse`、`unittest`），容器镜像基于 `python:3.11-slim`，构建与启动无需联网装包，兼容 Apple Silicon (`arm64`) 与 `x86_64`。
- **7 个物理隔离领域模块（严格 DAG）**：
  - `recipe_signal_prep` (M1)：变长食材掩码打包、单条与混长拼批推理不变性（≤ `1e-12`）、空候选与脏字段降级、跨通道同菜识别（标题+食材双重证据）。
  - `cook_intent_model` (M2)：收藏/跟做/跳过三分类精排、平移防溢出 Softmax/LogSumExp、温度缩放校准与低置信拒识。
  - `season_fresh_decay` (M3)：品类半衰期指数衰减、节气应季加权与过季底线降权曲线。
  - `cuisine_gap_reranker` (M4)：多召回通道量纲校准融合（同通道同菜合并后再校准）、菜系最小间隔滑动窗打散、一菜一席代表保留与配额调度。
  - `pantry_fatigue_cap` (M5)：主食材曝光窗频控与优先级冲突裁决（过敏原/过期硬阻断严格高于节气推荐豁免）。
  - `menu_quota_planner` (M6)：SQLite WAL 节气策略版本乐观锁（CAS）与最大余额法整数配额守恒分摊。
  - `kitchen_rank_audit` (M7)：跨模块版本一致性、菜系间隔、配额守恒、硬阻断、一菜一席与同菜合并对账核验，写入 SQLite WAL 台账并原子导出 JSON 报告。

## 同菜认定与一菜一席

现菜单入口会并排多路召回，同一道菜可能以不同 `recipe_id` 重复命中。系统在 M1 生成**同菜指纹**（`dish_key`），在 M4 按“一菜一席”终排，并由 M7 对账：

- **同时要求标题与主料证据**：只按菜名会漏掉少一字的同菜（`油焖春笋` vs `油焖笋`），只按主料又会把`春笋炖鸡`与`油焖春笋`并成一道。因此标题编辑容差与食材集合重合度必须同时达标才判同菜；主料单独不足以并菜。
- **漏并与误并的显式取舍**：阈值偏保守，宁可漏并（保留两道近似菜）也不误并（把不同做法合成一道）。仅编号差异（`菜单1` vs `菜单2`）直接判为不同，不做同菜认定。阈值随 `dish_identity.policy` 一并输出，便于运营审计。
- **终排一席**：同一 `dish_key` 只保留一条代表，保留依据是融合表现（`fused_score`）与可做性（`cookability`），不按先到顺序或编号；其余副本进入 `dish_merges` 审计对账。
- **同通道排序不失真**：校准按“每通道去重后的菜集合”计算（同菜取该通道内最高原始分），重复命中不会新增排名位，也不会改变同通道其他菜的分值。
- 回归样例：`sample_data/same_dish_multi_recall.json`，可经 `rank-menu` / `/api/menu/rank` 直接验证。

## 快速开始

### 1. 运行命令行样例

```bash
# 正常谷雨时令食谱样例
PYTHONPATH=src python3 -m cookbook_feed_rank.cli demo

# 脏数据/过敏原冲突/过期食材降级样例
PYTHONPATH=src python3 -m cookbook_feed_rank.cli degraded

# 自定义输入文件重排
PYTHONPATH=src python3 -m cookbook_feed_rank.cli rank-menu --input sample_data/spring_home_recipes.json --menu-size 8

# 同菜多路召回：同一道菜换编号重复命中，验证一菜一席与合并对账
PYTHONPATH=src python3 -m cookbook_feed_rank.cli rank-menu --input sample_data/same_dish_multi_recall.json --menu-size 5

# 以乐观锁更新 SQLite WAL 中的节气与菜系打散策略
PYTHONPATH=src python3 -m cookbook_feed_rank.cli --db data/cookbook_menu.db set-season-policy \
  --expected-version 1 --solar-term 立夏 --cuisine-min-gap 3
```

### 2. 启动 HTTP 服务

```bash
PYTHONPATH=src python3 -m cookbook_feed_rank.server --host 127.0.0.1 --port 8000
```

关键接口：

- `GET /healthz`：检查服务状态、SQLite WAL 模式与当前生效节气版本
- `GET /routes`：查看全部路由定义
- `GET /api/policy` / `POST /api/policy`：读取或乐观锁更新节气策略
- `POST /api/menu/rank`：执行全链路精排重排并落盘审计报告
- `GET /api/audits`：查询审计台账记录

### 3. Docker Compose 启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18311/healthz
```

容器内部监听 `8000` 端口，宿主机映射端口为 `18311`。

### 4. 运行测试套件

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

## 目录结构

```text
.
├── configs/seasonal_menu_policy.json   # 默认节气与配额策略配置
├── docs/
│   └── SPEC.md                         # 架构拓扑、数据契约与接口规范
├── sample_data/
│   ├── spring_home_recipes.json        # 正常春季家庭食谱样例
│   └── degraded_kitchen_feed.json      # 脏数据与冲突规则降级样例
├── src/cookbook_feed_rank/
│   ├── core/menu_wal_db.py             # SQLite WAL 持久化与原子 JSON 写入
│   ├── recipe_signal_prep/             # M1 食谱信号打包
│   ├── cook_intent_model/              # M2 做饭意图精排
│   ├── season_fresh_decay/             # M3 节气鲜度衰减
│   ├── cuisine_gap_reranker/           # M4 菜系打散重排
│   ├── pantry_fatigue_cap/             # M5 食材疲劳频控
│   ├── menu_quota_planner/             # M6 餐单配额规划
│   ├── kitchen_rank_audit/             # M7 终排审计台账
│   ├── cli.py                          # CLI 入口
│   └── server.py                       # 标准库 HTTP 服务
└── tests/                              # 7 个模块单测 + 端到端集成测试
```
