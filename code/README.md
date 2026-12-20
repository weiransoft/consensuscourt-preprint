# ConsensusCourt 论文复现代码包

本目录是 ConsensusCourt 论文的**深度独立复现代码包**：只保留论文规则核、实验管线、测试、冻结数据和复现脚本，不复制完整智能体平台中的 FastAPI、Celery、Docker、认证、工具注册、OmniPath、RDKit 等外围系统。

代码均来自论文工作所使用的当前真实实现，经机械导入迁移和真实依赖闭包验证；没有 mock、占位业务逻辑或简化实验协议。测试中的 `httpx.MockTransport` 只用于在传输层确定性模拟 HTTP 响应，被测解析、统计、红线和持久化到 SQLite 的逻辑均为真实实现。

## 1. 目录布局

```text
code/
├── court/                         # 论文法庭核与 ORM 闭包（10 个 Python 模块）
│   ├── consensus_court.py         # 法庭编排、PI/怀疑者/仲裁者/升级流程
│   ├── rubric_engine.py           # 非对称举证责任、 rubric v03、强度与约束扫描
│   ├── auto_validator.py          # 自动证据校验
│   ├── baseline_arbiter.py        # 三基线仲裁器
│   ├── deterministic_hub.py       # 确定性枢纽/缓存实现
│   ├── models.py                  # 论文链使用的真实 SQLAlchemy ORM 模型
│   ├── db.py                      # 声明基类与 users 外键关系的最小真实 ORM 闭包
│   ├── profile_loader.py          # 十三角色画像加载器
│   ├── services_base.py           # SQLAlchemy Session 基类
│   └── profiles/                  # 21 个角色 YAML + INDEX.md（共 22 个资产）
├── tests/
│   ├── conftest.py                # SQLite 内存引擎、MySQL 类型兼容、Session 工厂
│   ├── test_*.py                  # 18 个保留的顶层测试模块
│   ├── ddb/                       # 6 个 ddb 测试、4 个生成/加载器与核心冻结数据
│   └── scripts/                   # 15 个 Python 入口/共享库 + 3 个 shell 编排脚本
├── pytest.ini
├── requirements-release.txt       # Python 3.11 完整锁定依赖
└── README.md
```

本包共收集 **553** 个 pytest 用例。原完整 backend 收集 558 个；差额恰好是被排除的 `test_court_verdict_persistence.py` 中的 5 个完整平台持久化集成用例。

## 2. 安装

前置：Python 3.11（验证使用 3.11.15）。在 `code/` 目录执行：

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-release.txt
```

也可以使用标准库 venv 与 pip：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-release.txt
```

依赖只包含论文离线链实际需要的 SQLAlchemy、PyYAML、httpx、openai、python-dotenv、numpy、pytest 和 pytest-asyncio 及其传递依赖；不需要 MySQL、Redis、Docker 或外网即可运行零 LLM 回归。

## 3. 一键离线回归

在 `code/` 目录执行：

```bash
CC_PYTHON="$PWD/.venv/bin/python" bash tests/scripts/run_v03_regression.sh
```

该脚本会：

1. 运行 14 个 v0.3 专项测试模块（验证记录为 **299 passed**）；
2. 运行 5 个保留的既有回归模块（验证记录为 **114 passed**）；
3. 依次运行消融、主对照、阈值敏感性、鲁棒性、优势分解、角色权重、网络失败和案例研究 8 个确定性实验管线。

全部成功时脚本以 0 退出并打印 `v0.3 回归套件全部通过！`。若使用已激活的 `.venv`，也可不显式设置 `CC_PYTHON`；脚本会按 `VIRTUAL_ENV`、项目本地虚拟环境和 PATH 顺序选择解释器。

## 4. 完整测试与 LLM 离线测试

收集检查：

```bash
.venv/bin/python -m pytest --collect-only -q
# 预期末行：553 tests collected
```

完整测试树：

```bash
.venv/bin/python -m pytest tests -q
# 正式落地树复跑：553 passed in 87.10s
# 归档零引用报告后再次复跑：553 passed in 82.54s
```

五个 LLM 模块包含真实协议解析、多后端映射、脱敏、汇总和传输层反测，不需要 API Key 或真实网络：

```bash
.venv/bin/python -m pytest \
  tests/test_llm_multibackend_support.py \
  tests/test_llm_arbiter_experiment.py \
  tests/test_llm_debate_experiment.py \
  tests/test_llm_multiround_debate_experiment.py \
  tests/test_llm_crossmodel_summary.py -q
# 正式落地树复跑：140 passed in 70.20s
```

## 5. 单独运行确定性实验

所有 Python 入口通过 `Path(__file__).resolve().parents[2]` 定位 `code/` 根，可在任意当前目录执行，例如：

```bash
.venv/bin/python tests/scripts/run_ablation_v03.py
.venv/bin/python tests/scripts/run_baseline_comparison.py --cases 60
.venv/bin/python tests/scripts/run_network_failure_experiment.py
.venv/bin/python -m pytest tests/test_network_failure_experiment.py -q
```

确定性报告 JSON 可由上述脚本以 seed=42 重写。除 `generated_at`、`timestamp` 等运行时间字段外，指标、样本、结论和红线结果应与 `tests/ddb/` 中冻结版本逐字段一致。核心案例 JSON 与权威 LLM 响应/报告文件受哈希锁保护，回归不得改写。

## 6. 可选真实 LLM 实验

论文的 A（`llm_arbiter`）、B0（`llm_debate`）和 B2（`llm_multiround_debate`）真实调用实验需要 OpenAI 兼容端点。可通过以下任一方式配置：

- 设置 `LMT_GLM_ENV_FILE=/absolute/path/to/your/external/backend/.env`，脚本会只读解析其中的 `LMT_GLM_BASE_URL`、`LMT_GLM_API_KEY`、`LMT_GLM_MODEL`，并映射到缺失的 `LLM_EXPERIMENT_*` 变量；
- 或直接设置 `LLM_EXPERIMENT_BASE_URL`、`LLM_EXPERIMENT_API_KEY`、`LLM_EXPERIMENT_MODEL`；
- 也可自行创建 `code/.env`，但该文件不得提交或打入发布包；`python-dotenv` 不会覆盖进程中已有的环境变量。

本包不包含任何真实 API Key、数据库口令、`.env` 或内网凭据。未配置真实 LLM 端点不影响离线测试、确定性实验和冻结数据复核。

## 7. 未纳入本包的完整平台持久化测试

`test_court_verdict_persistence.py` 验证完整平台的 ProjectManager、平台 User 聚合、FastAPI/数据库会话和判决事件持久化链，依赖论文离线核之外的平台应用装配。为避免把完整平台核心代码复制进论文包，该模块不纳入本独立发布树；其 5 个用例仍保留在完整研究仓库的 `backend/tests/test_court_verdict_persistence.py`。

论文包的 `court/db.py` 不是该完整 User 聚合的替代品；它只提供 `court.models` 真实外键和字符串关系在 SQLite 离线建表时所需的最小 ORM 闭包。

## 8. 数据与论文报告

- `tests/ddb/`：核心 L1/L1.5/L2/L4 案例、H2a/H3 试点、冻结 LLM 响应与权威报告、确定性实验输出。
- `../paper/DATA_PROVENANCE.md`：论文数字到 JSON 字段的溯源清单。

多后端冒烟子集、临时遥测和汇总草稿属于可选实验过程产物，不是离线主回归或论文冻结结论的必需输入，因此不纳入本公开代码树；正式冻结的 LLM 响应与报告仍保留在 `tests/ddb/`。
