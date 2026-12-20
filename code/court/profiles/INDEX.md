# 一人实验室 - 角色文档总索引 (INDEX)

> **文档版本**: v3.2 | **日期**: 2026-09-21
>
> **定位**: "一人实验室"(One Person Lab)平台所有角色YAML配置的总索引与导航
>
> **对应代码**: `app/core/agents/profiles/*.yaml` + `app/core/agents/profile_loader.py`

---

## 1. 角色矩阵 (Role Matrix)

| Tier | 类别 | 角色标识 (role_key) | 显示名称 | 图标 | 颜色 | 协作模式 | 状态 |
|:----:|:----:|:-------------------|:---------|:----:|:----:|:---------|:----:|
| **1** | 核心研究 | `drug-researcher` | 药物研究员 | 💊 | `#9B59B6` | leader | active |
| **1** | 核心研究 | `structural-biologist` | 结构生物学家 | 🔬 | `#1ABC9C` | expert | active |
| **1** | 核心研究 | `computational-chemist` | 计算化学家 | ⚗️ | `#E67E22` | executor | active |
| **2** | 专业支撑 | `data-analyst` | 数据分析师 | 📊 | `#3498DB` | analyst | active |
| **2** | 专业支撑 | `knowledge-engineer` | 知识工程师 | 📚 | `#2ECC71` | supporter | active |
| **2** | 专业支撑 | `synthetic-chemist` | 合成化学家 | 🧪 | `#16A085` | advisor | active |
| **3** | 协调管理 | `project-coordinator` | 项目协调员 | 🎯 | `#E74C3C` | coordinator | active |
| **3** | 专家 | `biologics-designer` | 生物制剂设计师 | 🧬 | `#8E44AD` | specialist | active |
| **3** | 质量门槛 | `qc-inspector` | 质检员 | 🔍 | `#E74C3C` | quality_gate | active | (v3.2 新增)
| **1** | 最终裁决 | `pi-agent` | PI 代理人 | ⚖️ | `#C0392B` | arbitration | active | (v3.2 新增)
| **3** | 平台辅助 | `onboarding-guide` | 平台引导助手 | 🧭 | `#F39C12` | guide | active |

**说明**:
- **Tier 1** (核心研究)：始终参与，是项目的主力研究角色
- **Tier 2** (专业支撑)：按需参与，提供特定领域深度支持
- **Tier 3** (协调管理)：负责协调或大分子领域专项
- **Tier 3** (平台辅助)：`onboarding-guide` 为新用户引导角色，不参与共识投票(vote_weight=0)，不调用 LLM，仅基于 RoleProfile 元数据返回平台总览/角色推荐/快速上手指南

---

## 2. 关键能力摘要 (Capabilities Summary)

### Tier 1 - 核心研究角色

#### 💊 药物研究员 (drug-researcher)
- **核心能力**: 靶点发现、通路分析、文献调研、先导化合物筛选
- **主要工具**: OmniPath、ChEMBL、PubMed、UniProt、Reactome
- **关键意图**: 靶点分析、药物筛选、通路分析、Hit-to-Lead、成药性评估
- **下游协作**: 结构生物学家、计算化学家、数据分析师、知识工程师

#### 🔬 结构生物学家 (structural-biologist)
- **核心能力**: 蛋白质结构预测、结合位点分析、分子对接
- **主要工具**: Boltz-2、Chai-1、AlphaFold3、ESMFold、SimpleFold、P2Rank、Vina
- **关键意图**: 结构分析、分子对接、靶点分析、结合位点、突变影响
- **下游协作**: 计算化学家、生物制剂设计师、数据分析师

#### ⚗️ 计算化学家 (computational-chemist)
- **核心能力**: 分子生成、ADMET预测、QSAR建模、虚拟筛选
- **主要工具**: RDKit、REINVENT4、Transformer-CP、pkCSM、xTB、Vina
- **关键意图**: 分子对接、药物筛选、ADMET评估、分子生成、先导优化
- **下游协作**: 合成化学家、结构生物学家、数据分析师

### Tier 2 - 专业支撑角色

#### 📊 数据分析师 (data-analyst)
- **核心能力**: 统计分析、机器学习建模、数据可视化、SAR分析
- **主要工具**: scipy、scikit-learn、pandas、matplotlib、plotly、RDKit
- **关键意图**: ADMET评估、数据可视化、SAR分析、统计分析、机器学习
- **下游协作**: 药物研究员、计算化学家、知识工程师

#### 📚 知识工程师 (knowledge-engineer)
- **核心能力**: 知识抽取、本体构建、RAG知识库管理、领域知识编码
- **主要工具**: PubMed、Crossref、Semantic Scholar、UMLS、Neo4j、Milvus
- **关键意图**: 文献检索、靶点分析、通路分析、知识图谱
- **下游协作**: 药物研究员、数据分析师、项目协调员

#### 🧪 合成化学家 (synthetic-chemist)
- **核心能力**: 逆合成分析、反应可行性评估、合成步骤生成
- **主要工具**: AiZynthFinder、ASKCOS、IBM RXN、Reaxys、RDKit
- **关键意图**: 合成路线、逆合成、药物筛选、先导优化
- **下游协作**: 计算化学家、药物研究员、项目协调员

### Tier 3 - 协调管理与专家角色

#### 🎯 项目协调员 (project-coordinator)
- **核心能力**: 任务分解、多角色调度、结果综合、质量控制
- **主要工具**: LangGraph Orchestrator、ConsensusEngine、CheckpointManager
- **关键意图**: 方案评审、项目规划、报告生成
- **下游协作**: 所有专业角色(可派发给7个角色)

#### 🧬 生物制剂设计师 (biologics-designer)
- **核心能力**: 抗体/肽/核酸设计、序列优化、免疫原性预测
- **主要工具**: RFdiffusion、ProteinMPNN、AbMPNN、AbBind、NetMHCpan
- **关键意图**: 抗体设计、肽设计、蛋白设计、序列分析
- **下游协作**: 结构生物学家、计算化学家、数据分析师、合成化学家

#### 🔍 质检员 (qc-inspector) — v3.2 新增
- **核心能力**: 数据完整性核查（ALCOA+）、放行/拦截判定（block_decision）、偏差与 CAPA
- **主要工具**: pandas、scipy（质量筛查）
- **关键意图**: 质量核查、数据完整性、放行检查、拦截判定、偏差调查
- **下游协作**: PI 代理人（CRITICAL 上报）、数据分析师（统计筛查支持）
- **对齐代码**: `app/core/collaboration/agent_guard.py`（quality_check / block_decision 规则）、`app/core/collaboration/vote.py`（投票权重 0.12）

#### ⚖️ PI 代理人 (pi-agent) — v3.2 新增
- **核心能力**: 共识法庭最终裁决、双轨仲裁分歧升级判官、裁决理由链（pi_rationale）输出、人类确认清单编制
- **主要工具**: pandas、numpy（案卷抽查）
- **关键意图**: 裁决、仲裁、分歧处理、升级判官、共识法庭
- **下游协作**: 质检员（质量核查）、数据分析师（统计复核）
- **对齐代码**: `app/core/virtual_lab/consensus_court.py`（PIAgentArbiter，权重 1.0）

### Tier 3 - 平台辅助角色

#### 🧭 平台引导助手 (onboarding-guide)
- **核心能力**: 平台总览介绍、角色推荐、快速上手指南、工作流模板查询
- **主要工具**: RoleProfileLoader（元数据查询）、关键词匹配（角色推荐）
- **关键意图**: 新手引导、平台介绍、角色选择、功能咨询、快速上手、onboarding、帮助
- **下游协作**: 可向 drug-researcher / data-analyst / project-coordinator / report-expert 引导新用户
- **特别约束**:
  - `vote_weight=0`，不参与共识投票
  - `enable_thinking=false`，不调用 LLM
  - 所有角色信息必须来自 `RoleProfileLoader`，不允许编造
  - 不进行专业分析、不替代专业角色

---

## 3. 角色协作关系图 (Collaboration Graph)

```mermaid
graph TB
    %% Tier 1 核心研究
    DR[💊 药物研究员<br/>drug-researcher<br/>leader]
    SB[🔬 结构生物学家<br/>structural-biologist<br/>expert]
    CC[⚗️ 计算化学家<br/>computational-chemist<br/>executor]

    %% Tier 2 专业支撑
    DA[📊 数据分析师<br/>data-analyst<br/>analyst]
    KE[📚 知识工程师<br/>knowledge-engineer<br/>supporter]
    SC[🧪 合成化学家<br/>synthetic-chemist<br/>advisor]

    %% Tier 3 协调管理
    PC[🎯 项目协调员<br/>project-coordinator<br/>coordinator]
    BD[🧬 生物制剂设计师<br/>biologics-designer<br/>specialist]

    %% Tier 3 平台辅助（独立于研究流）
    OG[🧭 平台引导助手<br/>onboarding-guide<br/>guide]

    %% 项目协调员调度所有角色
    PC ==> DR
    PC ==> SB
    PC ==> CC
    PC ==> DA
    PC ==> KE
    PC ==> SC
    PC ==> BD

    %% 药物研究员主导
    DR -->|结构请求| SB
    DR -->|分子设计| CC
    DR -->|SAR分析| DA
    DR -->|文献支持| KE
    DR -->|合成评估| SC

    %% 结构生物学家协作
    SB -->|对接约束| CC
    SB -->|蛋白设计| BD
    SB -->|结构评估| DR

    %% 计算化学家协作
    CC -->|合成请求| SC
    CC -->|对接验证| SB
    CC -->|性质分析| DA
    CC -->|交付结果| DR

    %% 数据分析师支持
    DA -->|新特征| CC
    DA -->|知识验证| KE
    DA -->|SAR反馈| DR

    %% 知识工程师支持
    KE -->|文献| DR
    KE -->|知识图谱| DA
    KE -->|知识审计| PC

    %% 合成化学家支持
    SC -->|合成障碍| CC
    SC -->|交付合成| DR

    %% 生物制剂设计师协作
    BD -->|结构验证| SB
    BD -->|小分子偶联| CC
    BD -->|序列合成| SC

    %% 平台引导助手（虚线，引导新用户进入研究流，不参与任务执行）
    OG -.->|引导新用户| DR
    OG -.->|引导新用户| DA
    OG -.->|引导新用户| PC

    %% 样式
    classDef tier1 fill:#FFE4E1,stroke:#C71585,stroke-width:2px
    classDef tier2 fill:#E0F2F1,stroke:#00897B,stroke-width:2px
    classDef tier3 fill:#FFF9C4,stroke:#F57C00,stroke-width:2px

    class DR,SB,CC tier1
    class DA,KE,SC tier2
    class PC,BD,OG tier3
```

**图例说明**:
- 实线箭头 `-->`: 协作关系(可发起工作交接)
- 粗线箭头 `==>`: 调度关系(项目协调员派发)
- 虚线箭头 `-.->`: 引导关系(平台引导助手向新用户推荐角色，不参与任务执行)
- 颜色区分: 粉红=Tier1, 青色=Tier2, 黄色=Tier3

---

## 4. 角色选择决策树 (Decision Tree)

```
用户进入平台
        │
        ▼
   ┌─────────────┐
   │ 是否新用户/  │
   │ 需要平台介绍？│── 是 ──▶ 🧭 onboarding-guide
   └─────────────┘                (平台总览/角色推荐/快速上手)
        │ 否（已有明确研究问题）
        ▼
   ┌─────────────┐
   │ 是否需要整体  │
   │ 项目规划？   │── 是 ──▶ 🎯 project-coordinator
   └─────────────┘                (调度所有角色)
        │ 否
        ▼
   ┌─────────────┐
   │ 涉及大分子？ │
   │ (抗体/肽/    │── 是 ──▶ 🧬 biologics-designer
   │ 蛋白)        │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 关注结构/   │── 是 ──▶ 🔬 structural-biologist
   │ 结合位点/   │
   │ 对接？       │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 需要设计/   │── 是 ──▶ ⚗️ computational-chemist
   │ 生成/筛选   │
   │ 分子？       │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 关注靶点/   │── 是 ──▶ 💊 drug-researcher
   │ 通路/文献/  │
   │ 先导？       │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 需要合成    │── 是 ──▶ 🧪 synthetic-chemist
   │ 路线/反应？ │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 需要数据    │── 是 ──▶ 📊 data-analyst
   │ 统计/建模？ │
   └─────────────┘
        │ 否
        ▼
   ┌─────────────┐
   │ 需要文献/   │── 是 ──▶ 📚 knowledge-engineer
   │ 知识图谱？  │
   └─────────────┘
        │ 否
        ▼
   默认入口 ──▶ 💊 drug-researcher (作为leader)
```

---

## 5. 加载顺序与依赖 (Loading Order & Dependencies)

### 5.1 加载策略

`profile_loader.py` 的 `load_all()` 方法按以下顺序处理:

1. **扫描**: 遍历 `profiles/*.yaml` 文件
2. **解析**: 使用 PyYAML 安全加载(支持中文)
3. **校验**: 检查必填字段(共10个)
4. **构建**: 生成 `RoleProfile` dataclass
5. **缓存**: 写入 `_profiles` 字典
6. **暴露**: 通过单例的 `get()` / `get_by_intent()` / `get_collaboration_partners()` 访问

### 5.2 加载依赖图

```mermaid
graph LR
    YAML[profiles/*.yaml] --> Loader[RoleProfileLoader]
    Loader --> Singleton[单例缓存]
    Singleton --> API1[get_profile]
    Singleton --> API2[get_by_intent]
    Singleton --> API3[get_collaboration_partners]
    Singleton --> API4[reload]
    YAML -.->|热重载| Loader
```

### 5.3 角色间运行时依赖

| 角色 | 运行时依赖 | 说明 |
|-----|-----------|------|
| project-coordinator | **所有7个研究角色** | 必须全部加载后才能派发任务 |
| drug-researcher | knowledge-engineer, structural-biologist, computational-chemist | 文献/结构/分子设计支持 |
| structural-biologist | knowledge-engineer | 需要靶点注释 |
| computational-chemist | structural-biologist | 需要对接约束 |
| biologics-designer | structural-biologist, synthetic-chemist | 序列→结构→合成 |
| data-analyst | drug-researcher, computational-chemist | 数据源 |
| knowledge-engineer | (无) | 可独立启动 |
| synthetic-chemist | computational-chemist | 接收分子输入 |
| onboarding-guide | (无运行时依赖) | 仅依赖 RoleProfileLoader 元数据，可独立启动，不调用 LLM |

**加载顺序建议**: `knowledge-engineer` → `drug-researcher` → `structural-biologist` → `computational-chemist` → `data-analyst` → `synthetic-chemist` → `biologics-designer` → `project-coordinator` → `onboarding-guide`（onboarding-guide 独立于研究流，可任意时机加载）

---

## 6. 快速访问 (Quick Access)

### 6.1 编程访问

```python
# 导入
from backend.app.core.agents.profile_loader import (
    RoleProfileLoader, get_profile, list_profiles
)

# 加载所有
loader = RoleProfileLoader()
profiles = loader.load_all()

# 获取指定角色
dr = get_profile("drug-researcher")
print(dr.display_name, dr.system_prompt[:100])

# 意图推荐
recommended = loader.get_by_intent("EGFR抑制剂设计", top_k=3)

# 协作者查询
partners = loader.get_collaboration_partners("drug-researcher")

# 热重载(开发模式)
loader.reload()  # 全部重载
loader.reload("drug-researcher")  # 单个重载
```

### 6.2 文件清单

```
backend/app/core/agents/profiles/
├── INDEX.md                      # 本文件
├── drug-researcher.yaml          # 💊 药物研究员
├── structural-biologist.yaml     # 🔬 结构生物学家
├── computational-chemist.yaml    # ⚗️ 计算化学家
├── data-analyst.yaml             # 📊 数据分析师
├── knowledge-engineer.yaml       # 📚 知识工程师
├── synthetic-chemist.yaml        # 🧪 合成化学家
├── project-coordinator.yaml      # 🎯 项目协调员
├── biologics-designer.yaml       # 🧬 生物制剂设计师
└── onboarding-guide.yaml         # 🧭 平台引导助手 (P1-3 新增)
```

### 6.3 角色YAML公共字段

每个角色YAML文档都包含以下标准字段：

| 字段 | 类型 | 必填 | 说明 |
|------|------|:----:|------|
| `meta` | dict | ✓ | 元信息(role_key/version/author/updated_at) |
| `identity` | dict | ✓ | 身份(display_name/icon/color/tier) |
| `responsibilities` | dict | ✓ | 职责(primary/secondary/boundaries) |
| `system_prompt` | str | ✓ | 系统提示词(支持多行) |
| `skills` | dict | ✓ | 技能(primary_skills/secondary_skills) |
| `tools` | dict | ✓ | 工具(primary_tools/docker_tools/python_libraries) |
| `llm_strategy` | dict | ✓ | LLM调用策略(model/temperature/max_tokens) |
| `contracts` | dict | ✓ | 输入输出契约(inputs/outputs/schemas) |
| `collaboration` | dict | ✓ | 协作(can_initiate/can_receive_from) |
| `trigger_intents` | list | ✓ | 触发意图列表 |
| `applicable_validations` | list | - | 适用校验器 |
| `performance_metrics` | dict | - | 性能指标 |
| `examples` | list | - | 使用示例 |
| `hooks` | dict | - | 生命周期钩子 |

---

## 7. 版本与变更 (Versions & Changes)

| 版本 | 日期 | 变更 |
|:----:|:----:|------|
| v1.0 | 2026-05 | 初版：11个角色(来自skill_registry) |
| v2.0 | 2026-05 | 重构：按行业(生物/冶金/通用)分类 |
| v3.0 | 2026-06-02 | 一人实验室版本：8个核心角色，YAML化配置，引入Tier分层 |
| v3.1 | 2026-07-07 | 新增 `onboarding-guide` 平台引导助手（P1-3），9 个角色 |
| v3.2 | 2026-09-21 | 新增 `qc-inspector`（质检员，对齐 agent_guard/vote）与 `pi-agent`（PI 代理人，对齐 PIAgentArbiter），补齐论文 13 角色画像缺口（v0.4.13）；注：`reflexion-agent` / `report-expert` / `molecular-detectologist` / `antibody-engineer` / `peptide-designer` 等 YAML 此前已存在但本索引未列出，v3.2 起以 profiles/ 目录实际 YAML 为准 |

**v3.0 主要变更**:
- 合并 `antibody-engineer` + `peptide-designer` → `biologics-designer`
- 移除冶金领域角色(非当前业务范围)
- 新增 `data-analyst` / `knowledge-engineer` / `synthetic-chemist`
- 引入 `tier` 分层(Tier1核心 / Tier2支撑 / Tier3协调)
- YAML化所有配置，支持热重载

**v3.1 主要变更**:
- 新增 `onboarding-guide` 角色（P1-3 平台引导助手）
- 角色定位：新用户引导，不参与共识投票（`vote_weight=0`），不调用 LLM（`enable_thinking=false`）
- 关联 API：`/api/v1/onboarding`（overview/roles/recommend-role/quickstart/workflow-templates）
- 关联服务：`app/services/onboarding_service.py`（OnboardingService）
- 决策树新增"新用户/平台介绍"入口，引导至 onboarding-guide

---

## 8. 联系与维护

- **架构组**: 一人实验室架构组
- **文档位置**: `backend/app/core/agents/profiles/INDEX.md`
- **加载器**: `backend/app/core/agents/profile_loader.py`
- **更新流程**: 修改YAML → 调用 `loader.reload()` → 运行单元测试
