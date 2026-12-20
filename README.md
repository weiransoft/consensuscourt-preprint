# ConsensusCourt: Procedural Evidence Arbitration for Scientific Claims in Multi-Agent Research Pipelines

**Preprint companion repository** · Wei Wang · Shanghai Zhaowei Technology Development Co., Ltd.

本仓库是 ConsensusCourt 论文的公开复现包，包含论文 LaTeX/PDF、论文法庭核与实验基线、确定性实验管线、pytest 测试，以及论文表格引用的冻结 JSON/JSONL 数据。

## 论文方法简介

多智能体研究流水线会持续产生检索文献、计算结果和智能体意见等相互冲突的证据。ConsensusCourt 从法庭程序保障而非简单投票理论出发，提供：

- **非对称举证责任（Asymmetric Burden of Proof, ABP）**：科学主张在检测到通过门禁的矛盾对之前被推定为成立；
- **来源谱系证据评分**：分离来源、时效性与相关性，且置信度通道与定罪通道结构解耦；
- **三态引用核验（pass / fail / unknown）**：在核验失败率最高达到 100% 时仍保持干净主张的假阳性率为 0，而常见二态策略可能将全部无辜主张错误定罪；
- **升级裁决层**：不确定或不可裁决的案件进入人工复核，而不是强制猜测。

确定性主实验使用固定 seed=42，核心结果不依赖 LLM 或外网。

## 仓库结构

```text
consensuscourt-preprint/
├── code/
│   ├── court/                  # 论文法庭核、评分器、基线、画像加载与最小 ORM 闭包
│   ├── tests/
│   │   ├── conftest.py         # 内存 SQLite、MySQL 类型兼容与 Session 工厂
│   │   ├── test_*.py           # 顶层 pytest 测试模块
│   │   ├── ddb/                # 案例生成器、锁测试、冻结案例/响应/报告
│   │   └── scripts/            # 实验入口、共享库和一键回归 shell
│   ├── pytest.ini
│   ├── requirements-release.txt
│   └── README.md
├── paper/                      # 论文 LaTeX、参考文献、PDF 与数据溯源清单
├── LICENSE                     # 代码、测试与数据的 MIT 许可证
└── .zenodo.json                # Zenodo/软件归档元数据
```

公开代码树不包含完整智能体平台的 FastAPI、Celery、MySQL/Redis 服务编排、认证、Docker、OmniPath、RDKit 等外围系统，也不包含内部设计文档、评审记录、投稿邮件、证据日志或重复投稿打包目录。

## 快速开始

前置要求：Python 3.11（发布验证使用 Python 3.11.15）。

```bash
cd code
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-release.txt

bash tests/scripts/run_v03_regression.sh
```

也可以使用 `uv`：

```bash
cd code
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements-release.txt
CC_PYTHON="$PWD/.venv/bin/python" bash tests/scripts/run_v03_regression.sh
```

一键回归依次执行：

1. **14 个 v0.3 专项测试模块**：发布树验证记录为 **299 passed**；
2. **5 个保留的既有零回归模块**：发布树验证记录为 **114 passed**；
3. **8 个确定性零 LLM 实验管线**：消融、主对照、阈值敏感性、鲁棒性、优势分解、角色权重、网络失败和案例研究。

全部通过时脚本以退出码 0 结束并打印成功信息；任一预注册红线失败都会返回非零退出码。

## 完整测试与 LLM 离线测试

在 `code/` 目录执行：

```bash
# 收集检查：553 tests collected
python -m pytest --collect-only -q

# 完整测试树：553 passed
python -m pytest tests -q

# 五个 LLM 协议/汇总模块的离线测试：140 passed
python -m pytest \
  tests/test_llm_multibackend_support.py \
  tests/test_llm_arbiter_experiment.py \
  tests/test_llm_debate_experiment.py \
  tests/test_llm_multiround_debate_experiment.py \
  tests/test_llm_crossmodel_summary.py -q
```

这些 LLM 模块的测试使用传输层确定性夹具验证协议解析、多后端映射、脱敏、损坏行处理和跨模型汇总，不需要真实 API Key 或网络访问。

## 单独运行确定性实验

实验脚本通过自身位置定位 `code/` 根目录和 `tests/ddb/` 数据目录，例如：

```bash
python tests/scripts/run_ablation_v03.py
python tests/scripts/run_baseline_comparison.py --cases 60
python tests/scripts/run_network_failure_experiment.py
python -m pytest tests/test_network_failure_experiment.py -q
```

确定性报告可由上述脚本以固定 seed 重写。除 `generated_at`、`timestamp`、`run_at` 等运行时间字段外，指标、样本、结论和红线结果应与 `tests/ddb/` 中的冻结版本语义一致。核心案例 JSON 与权威 LLM 响应/报告受哈希锁保护，回归不得改写。

## 可选真实 LLM 实验

A（`llm_arbiter`）、B0（`llm_debate`）和 B2（`llm_multiround_debate`）真实计费实验需要 OpenAI 兼容端点。可通过以下方式配置：

- 设置 `LLM_EXPERIMENT_BASE_URL`、`LLM_EXPERIMENT_API_KEY`、`LLM_EXPERIMENT_MODEL`；
- 或设置 `LMT_GLM_ENV_FILE=/absolute/path/to/external.env`，由实验库只读解析其中的 `LMT_GLM_BASE_URL`、`LMT_GLM_API_KEY`、`LMT_GLM_MODEL`；
- 也可以在 `code/.env` 中配置，但 `.env` 已被 `.gitignore` 排除，不得提交或打入发布包。

多后端编排脚本 `tests/scripts/run_multibackend_comparison.sh` 不会内置任何开发者机器路径；运行 GLM 后端时必须显式提供 `LMT_GLM_ENV_FILE`。本仓库不包含真实 API Key、数据库口令、`.env` 或内网凭据。

## 数据溯源

论文定量主张到机器可读报告、生成脚本和关键字段的映射见 [paper/DATA_PROVENANCE.md](paper/DATA_PROVENANCE.md)。权威冻结数据位于：

- `code/tests/ddb/l1_cases.json`
- `code/tests/ddb/l15_cases.json`
- `code/tests/ddb/l2_cases.json`
- `code/tests/ddb/l4_cases.json`
- `code/tests/ddb/baseline_comparison_report.json`
- `code/tests/ddb/baseline_sensitivity_report.json`
- `code/tests/ddb/ablation_v03_report.json`
- `code/tests/ddb/network_failure_report.json`
- `code/tests/ddb/advantage_decomposition_report.json`
- `code/tests/ddb/role_weight_calibration.json`
- `code/tests/ddb/case_study_report.json`
- `code/tests/ddb/llm_arbiter_report.json`
- `code/tests/ddb/llm_debate_report.json`

## 编译论文 PDF

```bash
cd paper
tectonic main.tex
# 或：pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## 许可证

- 代码、测试和数据：MIT，见 [LICENSE](LICENSE)。
- 论文 `paper/` 中的手稿与 PDF：© 2026 Wei Wang，All Rights Reserved；arXiv 提交所选择的永久、非独占许可及 arXiv 自身存档传播不受影响。

## 引用

```bibtex
@article{wang2026consensuscourt,
  title={ConsensusCourt: Procedural Evidence Arbitration for Scientific Claims in Multi-Agent Research Pipelines},
  author={Wang, Wei},
  year={2026},
  note={Preprint, 2026}
}
```

## 联系方式

- 通讯作者：Wei Wang（上海兆维科技发展有限公司 AI 资深工程师）
- 邮箱：wangwei8@hongene.com
