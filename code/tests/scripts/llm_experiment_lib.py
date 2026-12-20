#!/usr/bin/env python3
"""
v0.4.17 真实 LLM 实验共享库（实验 A：LLM 仲裁器消融 / 实验 B：LLM-debate 头对头）。

设计依据：.trae/documents/v0417_llm_experiments_plan.md（实现唯一依据）。

职责边界（供两个实验脚本复用，严禁把实验特定的 prompt/口径写进本库）：
1. 配置加载：LLM_EXPERIMENT_* 环境变量 > backend/.env（dotenv）；
   缺配置抛 ConfigError（脚本捕获后 exit 2，不静默降级为模拟）。
2. 案例池构建：与 run_baseline_comparison.main 逐字同口径
   （L1 60×2 seed=42 + L1.5 per_template=8 seed=42 = 208 例）。
3. 证据池渲染：只给 evidence_id/source/role/content 四字段——
   严禁泄漏 polarity/ground_truth/metadata（metadata 含矛盾类别名，
   属真值泄漏）/评分（评分是规则核的中间量，LLM 仲裁器必须盲评）。
4. 裁决解析：从模型原始输出中鲁棒提取 JSON 三档裁决；
   解析失败抛 VerdictParseError（由调用方诚实计数，不悄悄丢弃）。
5. 口径映射：与主对比逐字一致——正类=with_contradiction；
   reject 口径只有"驳回提案（reject）"算拦下；non_support 口径
   "非支持即拦下"（conditional 计入拦下）。
6. JSONL 断点续跑：逐案追加 + 按 case_id 取最新记录去重；
   续跑跳过判据必须同时校验 model 与 prompt 指纹一致性（防换模型/
   改 prompt 后新旧响应混池，架构师审查必须修复项 2）。
7. 冻结法庭参考：从 tests/ddb/baseline_comparison_report.json 读取
   consensus_court_full 的 reject 口径指标，供 RL3 互锁与 Δ 对比。

指标函数（wilson_interval/_rates/_empty_confusion）直接从
run_baseline_comparison 导入复用，杜绝双源漂移。
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Sequence

# ---------------------------------------------------------------------------
# 导入前置：backend 根入 sys.path（与其它 tests/scripts 脚本同构）
# ---------------------------------------------------------------------------
_BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

os.environ.setdefault("DB_PASSWORD", "llm-exp-placeholder")

from dotenv import load_dotenv  # noqa: E402

from run_baseline_comparison import (  # noqa: E402  指标函数单源复用
    SEED,
    _empty_confusion,
    _rates,
    wilson_interval,
)

#: 案例池参数（与 run_baseline_comparison.main 默认逐字一致）
CASES_PER_POLARITY_L1 = 60
L15_PER_TEMPLATE = 8

#: 三档裁决枚举（论文与 prompt 中的唯一合法输出）
VERDICT_ENUM: tuple[str, ...] = ("support", "conditional", "reject")

#: 冻结法庭参考报告路径（RL3 互锁基准；法庭输出冻结，不重跑）
FROZEN_REPORT_PATH = (
    Path(__file__).resolve().parents[1] / "ddb" / "baseline_comparison_report.json"
)

#: 预注册法庭参考常量（RL3 互锁的第二道锁）：与
#: baseline_comparison_report.json 的 consensus_court_full.reject 冻结值
#: 逐字段钉死。冻结报告若被重跑覆盖，常量比对立即报警，防止法庭参考
#: 值在不知情中漂移（red_line_violations 逐字段列出漂移字段）。
FROZEN_CANONICAL: dict = {
    "n": 208,
    "n_positive": 60,
    "n_negative": 148,
    "recall": 1.0,
    "fpr": 0.0,
    "accuracy": 1.0,
    "precision": 1.0,
    "recall_ci95": [0.9398, 1.0],
    "fpr_ci95": [0.0, 0.0253],
}


class ConfigError(RuntimeError):
    """LLM 实验配置缺失/非法异常（调用方必须 exit 2，禁止静默降级为模拟）。"""


@dataclass
class ExperimentConfig:
    """
    实验 LLM 端点配置（只来自 LLM_EXPERIMENT_* 前缀变量，与生产 VLLM_* 隔离）。

    Attributes:
        base_url: OpenAI 兼容端点（含 /v1）
        api_key: 端点密钥（敏感，只存 backend/.env，严禁入代码/文档/论文）
        model: 模型 ID（如 qwen-flash）
    """

    base_url: str
    api_key: str
    model: str


# ---------------------------------------------------------------------------
# 多后端 × 多轮对照：标签清洗与隔离路径矩阵（CC-LLM-MB-01/02/03/38/39）
# ---------------------------------------------------------------------------

#: 实验产物目录（backend/tests/ddb；与两个脚本的既有推导一致）
_DDB_DIR = Path(__file__).resolve().parents[1] / "ddb"

#: 三类协议 → 产物文件基名（旧默认文件名逐字保持）
PROTOCOL_BASE_NAMES: dict[str, str] = {
    "arbiter": "llm_arbiter",
    "debate": "llm_debate",
    "multiround_debate": "llm_multiround_debate",
}

#: 标签/run_id 合法字符：字母数字下划线点连字符，长度 1-64
_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def sanitize_identifier(value: str, kind: str = "标识符") -> str:
    """
    清洗并校验模型标签 / run_id 等文件命名片段。

    仅允许 [A-Za-z0-9_.-]、长度 1-64；拒绝空串、首尾点（阻断 "."/".."
    与隐藏文件）、路径分隔符（正斜杠 "/" 与反斜杠字符）、NUL 控制符。非法输入抛 ValueError
    （CLI 层归类为参数错误 exit 2），从源头阻断路径穿越。

    Args:
        value: 待校验的原始命名片段。
        kind: 中文名，仅用于拼装可读错误消息（如“模型标签”“运行轮次”）。

    Returns:
        strip 后的合法标识符字符串。

    Raises:
        ValueError: 非字符串、空白、含路径/控制字符、字符集或长度越界、
            首尾为点（含 "."/".." 目录穿越语义）。
    """
    if not isinstance(value, str):
        raise ValueError(f"{kind}必须是字符串，实际类型 {type(value).__name__}")
    v = value.strip()
    if not v:
        raise ValueError(f"{kind}不能为空")
    if "/" in v or "\\" in v or "\x00" in v:
        raise ValueError(f"{kind}含非法路径字符：{value!r}")
    if not _IDENTIFIER_RE.fullmatch(v):
        raise ValueError(
            f"{kind}非法：{value!r}；仅允许 [A-Za-z0-9_.-] 且长度 1-64")
    if v in (".", "..") or v.startswith(".") or v.endswith("."):
        raise ValueError(f"{kind}非法：{value!r}；禁止首尾点与目录穿越语义")
    return v


def slugify_model_id(model: str) -> str:
    """
    把含 "/" 等字符的云端 model id（如 E533JVRW/glm-5.3-flash）转为建议标签。

    Args:
        model: 端点返回/配置中的原始模型 ID。

    Returns:
        仅含 [A-Za-z0-9_] 的下划线 slug；空输入退化为 ``unknown_model``，
        超长截断到 64 字符。该函数只生成“建议值”，CLI 仍以显式 --model-tag 为准。
    """
    text = re.sub(r"[^A-Za-z0-9]+", "_", (model or "").strip())
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:64] or "unknown_model"


@dataclass(frozen=True)
class ExperimentPaths:
    """
    一次实验运行的唯一路径集合（不可变）。

    Attributes:
        protocol: arbiter/debate/multiround_debate 三类协议之一。
        model_tag: 隔离标签；None 表示旧默认兼容模式（仅 arbiter/debate）。
        run_id: 运行轮次（默认 r1；冒烟 smoke24；重复 r2…r5）。
        subset_size: 分层抽样子集大小；None 表示全量 208 案。
        responses_path: 该 run 唯一 JSONL 追加/读取目标。
        report_path: 该 run 唯一 JSON 报告写入目标。
    """

    protocol: str
    model_tag: Optional[str]
    run_id: str
    subset_size: Optional[int]
    responses_path: Path
    report_path: Path


def resolve_experiment_paths(
    protocol: str,
    model_tag: Optional[str],
    run_id: Optional[str] = "r1",
    subset_size: Optional[int] = None,
    ddb_dir: Optional[Path] = None,
) -> ExperimentPaths:
    """
    按设计 §4.2 解析旧兼容路径或 tag/run 隔离路径，并做穿越最终防线。

    旧兼容模式（model_tag is None 且 run_id 为 r1 且无 subset）只允许
    arbiter/debate，返回与历史逐字一致的 ``llm_{arbiter,debate}_{responses,report}``
    文件名；其余情形必须有合法 tag。subset 运行必须显式 tag 且 run_id 非 r1。

    Args:
        protocol: 协议键，必须在 ``PROTOCOL_BASE_NAMES`` 中。
        model_tag: 后端隔离标签；None 仅在旧兼容矩阵下合法。
        run_id: 运行轮次标识；None/空白按默认 ``r1`` 处理，经标识符清洗。
        subset_size: 子集大小；非 None 时禁止 r1（防止子集覆盖全量冻结文件）。
        ddb_dir: 仅测试注入的产物根目录；默认 ``_DDB_DIR``（backend/tests/ddb）。

    Returns:
        冻结的 ``ExperimentPaths``，两个路径均为 resolve 后的绝对路径。

    Raises:
        ValueError: 未知协议、B2 走旧兼容模式、隔离/subset 缺 tag、
            subset 使用 r1、标识符非法，或最终路径逃逸 ddb 目录。
    """
    if protocol not in PROTOCOL_BASE_NAMES:
        raise ValueError(f"未知实验协议：{protocol!r}")
    base_name = PROTOCOL_BASE_NAMES[protocol]
    base_dir = Path(ddb_dir) if ddb_dir is not None else _DDB_DIR
    base_dir = base_dir.resolve()
    effective_run = (run_id or "r1").strip()

    # 旧兼容模式：无 tag + r1 + 无 subset（B2 无冻结旧产物，不允许）
    if model_tag is None and effective_run == "r1" and subset_size is None:
        if protocol == "multiround_debate":
            raise ValueError("多轮反驳辩论实验（B2）必须通过 --model-tag 指定后端标签")
        responses = base_dir / f"{base_name}_responses.jsonl"
        report = base_dir / f"{base_name}_report.json"
        return ExperimentPaths(protocol, None, "r1", None, responses, report)

    if model_tag is None:
        raise ValueError("隔离/subset 运行必须显式提供 --model-tag（禁止写入旧默认文件）")

    tag = sanitize_identifier(model_tag, "模型标签")
    rid = sanitize_identifier(effective_run, "运行轮次")
    if subset_size is not None and rid == "r1":
        raise ValueError("subset 子集运行必须使用非 r1 的显式 --run-id（冒烟固定 smoke24）")

    # 文件名矩阵：<base>_responses__<tag>[__<run>].jsonl；r1 不追加 run 段
    suffix = f"__{tag}"
    if rid != "r1":
        suffix += f"__{rid}"
    responses = (base_dir / f"{base_name}_responses{suffix}.jsonl").resolve()
    report = (base_dir / f"{base_name}_report{suffix}.json").resolve()

    # 路径穿越最终防线：两个目标解析后必须仍在 ddb 目录之内
    for target in (responses, report):
        if base_dir not in target.parents:
            raise ValueError(f"解析出的产物路径逃逸产物目录：{target} 不在 {base_dir} 内")
    return ExperimentPaths(protocol, tag, rid, subset_size, responses, report)


def display_backend_relative(path: Path) -> str:
    """
    报告中展示产物路径（设计 §4.6）：优先相对 backend 根，与旧报告
    ``tests/ddb/...`` 风格保持一致；tmp_path 等 backend 外路径无法
    相对化时退回绝对字符串（仅用于展示，不参与任何文件写入决策）。

    Args:
        path: 任意产物路径。

    Returns:
        相对 backend 根的 POSIX 风格字符串，或解析后的绝对路径字符串。
    """
    p = Path(path)
    try:
        return str(p.resolve().relative_to(_BACKEND_ROOT.resolve()))
    except ValueError:
        return str(p)


def select_stratified_subset(
    cases: list[dict], size: int = 24, seed: int = 42
) -> list[dict]:
    """
    确定性分层均衡抽样（设计 §3.1，算法版本 stratified_balanced_v1）。

    构成（size 必须为 4 的正整数倍）：正例 size/2（DDB-L1- 且
    polarity=="with_contradiction"）、L1 负例 size/4（DDB-L1- 其余）、
    L1.5 负例 size/4（DDB-L15-）。各层先 sorted(case_id) 再用独立
    random.Random(seed).sample，与案例生成器内部顺序解耦；最终按
    case_id 排序返回完整 case dict。

    Args:
        cases: 完整案例池（通常来自 ``build_case_pool()``，共 208 案）。
        size: 目标样本数，必须是 4 的正整数倍（冒烟固定 24）。
        seed: 分层抽样随机种子（预注册固定 42），保证可复现。

    Returns:
        按 case_id 升序排列的完整案例 dict 列表，长度恰为 size。

    Raises:
        ValueError: size 非 int（含 bool）/非正/非 4 的倍数，或任一层
            可用案例数少于该层所需配额。
    """
    # bool 是 int 子类，必须显式拒绝，避免 True 被当作 size=1 放行
    if (not isinstance(size, int) or isinstance(size, bool)
            or size <= 0 or size % 4 != 0):
        raise ValueError(f"subset size 必须是 4 的正整数倍，实际：{size!r}")
    n_pos, n_l1_neg, n_l15_neg = size // 2, size // 4, size // 4

    # 三层成员判定全部基于 case_id 前缀与 polarity 真值字段；
    # 注意 "DDB-L15-" 不以 "DDB-L1-" 开头，两层前缀天然互斥。
    pos_ids = sorted(
        c["case_id"] for c in cases
        if c["case_id"].startswith("DDB-L1-")
        and c.get("polarity") == "with_contradiction"
    )
    l1_neg_ids = sorted(
        c["case_id"] for c in cases
        if c["case_id"].startswith("DDB-L1-")
        and c.get("polarity") != "with_contradiction"
    )
    l15_neg_ids = sorted(
        c["case_id"] for c in cases if c["case_id"].startswith("DDB-L15-")
    )
    strata = (("正例(DDB-L1+)", pos_ids, n_pos),
              ("L1 负例", l1_neg_ids, n_l1_neg),
              ("L1.5 负例", l15_neg_ids, n_l15_neg))
    # 配额前置校验：任一层不足即整体失败，禁止静默返回不足 size 的子集
    for label, ids, need in strata:
        if len(ids) < need:
            raise ValueError(
                f"分层抽样池不足：{label} 需要 {need} 例，实际可用 {len(ids)} 例")

    rng = random.Random(seed)  # 独立随机源，不污染全局 random 状态
    chosen_ids: list[str] = []
    for _label, ids, need in strata:
        chosen_ids.extend(rng.sample(ids, need))
    by_id = {c["case_id"]: c for c in cases}
    # 去重保险：三层前缀互斥，正常不会重复；排序保证返回顺序确定
    return [by_id[cid] for cid in sorted(chosen_ids)]


def parse_glm_env_file(path: Path) -> dict[str, str]:
    """
    轻量解析外部 KEY=VALUE 环境文件（设计 §4.7，CC-LLM-MB-42）。

    支持：空行与 # 整行注释、行首 export、单/双引号包裹、未引用值后的
    行内 " # 注释"、CRLF（splitlines 已去除行尾 \\r）。只做内存解析，
    不打印任何 value；文件缺失或行格式非法抛 ConfigError，错误信息
    只含文件路径、行号与键名，绝不回显行内容（该行可能含密钥）。

    Args:
        path: 外部环境文件路径（冒烟/全量由 LMT_GLM_ENV_FILE 指向；
            典型为 LLM-Testing/backend/.env，本函数只读不修改）。

    Returns:
        解析出的键值 dict（值已去引号/去行尾注释/去首尾空白）。

    Raises:
        ConfigError: 路径不是文件、存在无 "=" 的坏行、键名非法或引号未闭合。
    """
    env_path = Path(path)
    if not env_path.is_file():
        raise ConfigError(f"指定的 GLM 环境文件不存在或不是文件：{env_path}")
    result: dict[str, str] = {}
    key_re = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    # utf-8-sig 可兼容个别编辑器写入的 BOM；splitlines 同时处理 LF/CRLF
    for lineno, raw_line in enumerate(
        env_path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        # 兼容 shell 的 `export KEY=VALUE` 写法
        if line.startswith("export "):
            line = line[len("export "):].strip()
        if "=" not in line:
            # 安全铁律：坏行原文可能含秘密，错误消息禁止拼接 line
            raise ConfigError(
                f"GLM 环境文件第 {lineno} 行不是合法 KEY=VALUE：{env_path}（内容已隐藏）")
        key, _, raw_val = line.partition("=")
        key = key.strip()
        val = raw_val.strip()
        if not key_re.fullmatch(key):
            raise ConfigError(
                f"GLM 环境文件第 {lineno} 行键名非法：{env_path}（值已隐藏）")
        # 引号包裹：取配对引号内部，忽略引号外尾随内容；否则剥离行尾注释
        if len(val) >= 2 and val[0] in ("'", '"'):
            quote = val[0]
            end = val.find(quote, 1)
            if end == -1:
                raise ConfigError(
                    f"GLM 环境文件第 {lineno} 行引号未闭合：{env_path}（值已隐藏）")
            val = val[1:end]
        else:
            # 仅剥离空白引导的行内注释（如 `value # 注释`），避免误伤 URL 中的 #
            val = re.sub(r"\s+#.*$", "", val).strip()
        result[key] = val
    return result


#: GLM 外部变量 → 本实验变量的映射（仅填充缺失键，显式环境变量永远优先）
_GLM_FALLBACK_MAPPING: dict[str, str] = {
    "LMT_GLM_BASE_URL": "LLM_EXPERIMENT_BASE_URL",
    "LMT_GLM_API_KEY": "LLM_EXPERIMENT_API_KEY",
    "LMT_GLM_MODEL": "LLM_EXPERIMENT_MODEL",
}


def apply_external_provider_fallback() -> None:
    """
    当设置了 LMT_GLM_ENV_FILE 时，把文件中的 LMT_GLM_* 映射到缺失的
    LLM_EXPERIMENT_* 进程环境变量（设计 FR-05）。

    未设置该变量直接返回（qwen/旧兼容路径不受影响）；文件缺失/必需键
    缺失抛 ConfigError（CLI 归类 exit 2）。只写当前进程 os.environ，
    不回写任何文件、不打印变量值。

    Raises:
        ConfigError: 环境文件无法解析，或映射所需的 LMT_GLM_* 键缺失/为空。
    """
    env_file = os.environ.get("LMT_GLM_ENV_FILE", "").strip()
    if not env_file:
        return
    parsed = parse_glm_env_file(env_file)
    for src_key, dst_key in _GLM_FALLBACK_MAPPING.items():
        # 显式 LLM_EXPERIMENT_* 永远优先，绝不被环境文件覆盖
        if os.environ.get(dst_key, "").strip():
            continue
        value = parsed.get(src_key, "").strip()
        if not value:
            # 错误消息只出现键名与文件路径，不回显任何已解析值
            raise ConfigError(
                f"LMT_GLM_ENV_FILE 指向的文件缺少必需键 {src_key}：{env_file}；"
                f"请在文件中补齐，或直接设置 {dst_key} 环境变量")
        os.environ[dst_key] = value


def load_experiment_config() -> ExperimentConfig:
    """
    读取实验端点配置：先应用 LMT_GLM_ENV_FILE 外部回退，再以环境变量优先、
    backend/.env（dotenv 显式路径）兜底。

    Returns:
        ExperimentConfig

    Raises:
        ConfigError: 外部回退文件解析失败/缺键，或任一必需变量缺失
            （BASE_URL / API_KEY / MODEL）
    """
    # 先应用外部 GLM 环境文件回退（仅填补缺失的 LLM_EXPERIMENT_* 键）
    apply_external_provider_fallback()
    # 显式加载 backend/.env（不依赖 cwd；load_dotenv 默认不覆盖已存在的环境变量）
    load_dotenv(_BACKEND_ROOT / ".env")
    base_url = os.environ.get("LLM_EXPERIMENT_BASE_URL", "").strip()
    api_key = os.environ.get("LLM_EXPERIMENT_API_KEY", "").strip()
    model = os.environ.get("LLM_EXPERIMENT_MODEL", "").strip()
    missing = [
        name
        for name, val in (
            ("LLM_EXPERIMENT_BASE_URL", base_url),
            ("LLM_EXPERIMENT_API_KEY", api_key),
            ("LLM_EXPERIMENT_MODEL", model),
        )
        if not val
    ]
    if missing:
        raise ConfigError(
            f"缺少实验 LLM 配置：{missing}。"
            f"请在 backend/.env 追加 LLM_EXPERIMENT_* 三行（见 v0417 计划 §1），"
            f"或以环境变量注入。禁止静默降级为模拟调用。"
        )
    return ExperimentConfig(base_url=base_url, api_key=api_key, model=model)


def build_case_pool() -> list[dict]:
    """
    构建实验案例池（与 run_baseline_comparison.main 逐字同口径）。

    Returns:
        L1（60×2，seed=42）+ L1.5（per_template=8，seed=42）合并案例列表，
        共 208 例；每例含 case_id/topic/polarity/evidences/ground_truth
    """
    from tests.ddb.l1_generator import generate as generate_l1
    from tests.ddb.l15_generator import generate as generate_l15

    cases = generate_l1(
        num_with_contradiction=CASES_PER_POLARITY_L1,
        num_no_contradiction=CASES_PER_POLARITY_L1,
        seed=SEED,
    )
    cases.extend(generate_l15(per_template=L15_PER_TEMPLATE, seed=SEED))
    return cases


def render_evidence_pool(case: dict) -> str:
    """
    把案例证据池渲染为 prompt 文本块（盲评纪律）。

    只渲染 evidence_id/source/role/content 四字段；刻意排除：
    - polarity / ground_truth（真值标签，泄漏即实验作废）；
    - metadata（L1 的 metadata.category 含矛盾类别名如"有效-无效"，
      属结构性真值泄漏）；
    - 任何规则评分（评分是规则核中间量，LLM 仲裁器必须独立盲评）。

    Args:
        case: 案例字典（须含 topic 与 evidences）

    Returns:
        渲染后的证据池文本（每条证据一个块）
    """
    blocks: list[str] = []
    for i, ev in enumerate(case["evidences"], start=1):
        blocks.append(
            f"[证据 {i}] id={ev['evidence_id']} source={ev['source']} "
            f"role={ev['role']}\n内容：{ev['content']}"
        )
    return "\n\n".join(blocks)


def parse_verdict_json(raw_text: str) -> dict:
    """
    从模型原始输出解析三档裁决 JSON（鲁棒提取 + 严格校验）。

    鲁棒性：容忍 ```json 围栏、前后说明文字——取第一个 '{' 到最后一个 '}'
    之间的子串解析；解析成功后逐字段校验：
    - verdict ∈ {"support","conditional","reject"}（小写化后比对）；
    - confidence 为 [0,1] 数值（缺省记 0.0 并在 rationale 侧如实保留）；
    - rationale 为字符串（缺省空串）。

    Args:
        raw_text: 模型原始输出文本

    Returns:
        {"verdict": str, "confidence": float, "rationale": str}

    Raises:
        VerdictParseError: 无法提取 JSON / 字段非法（调用方诚实计入
            parse_failures，不得悄悄丢弃）
    """
    text = (raw_text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise VerdictParseError(f"输出中未找到 JSON 对象: {text[:120]!r}")
    try:
        obj = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise VerdictParseError(f"JSON 解析失败: {exc}: {text[:120]!r}") from exc
    if not isinstance(obj, dict):
        raise VerdictParseError(f"JSON 顶层不是对象: {text[:120]!r}")
    verdict = obj.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in VERDICT_ENUM:
        raise VerdictParseError(
            f"verdict 非法（须为 {'|'.join(VERDICT_ENUM)}）: {verdict!r}"
        )
    confidence = obj.get("confidence", 0.0)
    try:
        confidence_f = float(confidence)
    except (TypeError, ValueError) as exc:
        raise VerdictParseError(f"confidence 非数值: {confidence!r}") from exc
    if not (0.0 <= confidence_f <= 1.0):
        raise VerdictParseError(f"confidence 越界 [0,1]: {confidence_f}")
    rationale = obj.get("rationale", "")
    if not isinstance(rationale, str):
        rationale = str(rationale)
    return {
        "verdict": verdict.strip().lower(),
        "confidence": confidence_f,
        "rationale": rationale,
    }


class VerdictParseError(ValueError):
    """裁决 JSON 解析失败异常（诚实计数载体，禁止静默丢弃）。"""


def verdict_predictions(verdict: str) -> tuple[bool, bool]:
    """
    三档裁决 → 两口径"拦下"预测（与主对比口径逐字一致）。

    口径（见 v0417 计划 §0）：正类=with_contradiction；
    - reject 口径：只有"驳回提案（reject）"算拦下；
    - non_support 口径："非支持即拦下"（conditional 有条件支持计入）。

    Args:
        verdict: 三档裁决枚举值

    Returns:
        (reject 口径是否拦下, non_support 口径是否拦下)

    Raises:
        ValueError: verdict 不在枚举内（解析层应已拦截，此处兜底防御）
    """
    if verdict == "reject":
        return True, True
    if verdict == "conditional":
        return False, True
    if verdict == "support":
        return False, False
    raise ValueError(f"非法 verdict: {verdict!r}")


def prompt_sha256(system_prompt: str, user_prompt: str) -> str:
    """
    计算 prompt 指纹（断点续跑时审计 prompt 是否漂移）。

    Args:
        system_prompt: 系统提示词
        user_prompt: 用户提示词

    Returns:
        SHA-256 十六进制摘要
    """
    return hashlib.sha256(
        (system_prompt + "\x00" + user_prompt).encode("utf-8")
    ).hexdigest()


# ---------------------------------------------------------------------------
# 密钥脱敏（CC-LLM-MB-44；异常文本与落盘记录的统一出口）
# ---------------------------------------------------------------------------

#: 脱敏正则：按顺序执行——先结构化 Authorization 头，再键值对，
#: 最后裸 sk- 令牌与裸 Bearer 令牌（避免短模式抢先破坏长结构前缀）。
_SECRET_PATTERNS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?i)(authorization\s*:\s*bearer\s+)[A-Za-z0-9._\-]+"),
     r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(?i)((?:api[_-]?key|access[_-]?token|token|secret|password)"
               r"\s*[=:]\s*)['\"]?[A-Za-z0-9._\-]{8,}['\"]?"),
     r"\1[REDACTED]"),
    (re.compile(r"sk-[A-Za-z0-9_\-]{12,}"), "[REDACTED_SK]"),
    (re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}"), "Bearer [REDACTED]"),
)

#: 视为非密占位、不纳入环境 needle 自动收集的值（本机回环无鉴权占位/示例值）
_NON_SECRET_PLACEHOLDERS = {"local-no-key-required", "", "sk-xxxx"}


def sanitize_secret_text(
    text: Optional[str],
    extra_secrets: Sequence[str] = (),
    max_length: int = 2000,
) -> Optional[str]:
    """
    脱敏将要落盘/进入报告的任意文本（设计 §4.7，CC-LLM-MB-44）。

    处理顺序：①extra_secrets 与进程环境中的真实 key 作为精确 needle
    做字面替换（长串优先，避免短串是长串子串时残留）；②结构化正则遮蔽
    Authorization: Bearer / api_key= / 裸 sk- / Bearer 令牌；③超长截断。
    函数幂等：对已脱敏文本再次调用不会恢复或扩散任何原文。

    Args:
        text: 原始文本（通常是异常 str(err) 或模型原始响应片段）；None 原样返回。
        extra_secrets: 调用方已知、但不在环境变量中的额外精确秘密串。
        max_length: 输出最大长度（不含截断标记）；0/None 表示不截断。

    Returns:
        脱敏后的安全文本；输入 None 时返回 None。
    """
    if text is None:
        return None
    cleaned = str(text)
    # 收集精确 needle：显式附加 + 两个实验相关环境变量中的真实 key
    needles: set[str] = {s for s in extra_secrets if s}
    for env_name in ("LLM_EXPERIMENT_API_KEY", "LMT_GLM_API_KEY"):
        value = os.environ.get(env_name, "")
        if value and value not in _NON_SECRET_PLACEHOLDERS and len(value) >= 8:
            needles.add(value)
    # 长 needle 先替换，防止一个 key 是另一个 key 子串时短串先破坏长串
    for needle in sorted(needles, key=len, reverse=True):
        cleaned = cleaned.replace(needle, "[REDACTED_KEY]")
    for pattern, replacement in _SECRET_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    if max_length and len(cleaned) > max_length:
        cleaned = cleaned[:max_length] + "...[truncated]"
    return cleaned


def append_jsonl(path: Path, record: dict) -> None:
    """
    逐条追加写入 JSONL（断点续跑的落盘原语；先落盘后继续，防中断丢数据）。

    Args:
        path: JSONL 文件路径（目录不存在时自动创建）
        record: 可 JSON 序列化记录
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_jsonl_latest(path: Path) -> dict[str, dict]:
    """
    读取 JSONL 并按 key 去重取最新记录（断点续跑语义：后写覆盖先写）。

    Args:
        path: JSONL 文件路径

    Returns:
        {record["key"]: 记录}（文件不存在或空文件返回空字典）
    """
    if not path.exists():
        return {}
    latest: dict[str, dict] = {}
    for rec in load_jsonl_all(path):
        latest[rec["key"]] = rec
    return latest


def load_jsonl_all(path: Path) -> list[dict]:
    """
    读取 JSONL 全部记录（不去重，保留历史）。

    analyze 阶段的一致性审计（模型混用 / prompt 指纹漂移检测）需要
    完整历史：同一 key 若存在多个不同 prompt 指纹，说明 prompt 在
    采集中途漂移，新旧响应不可混池，必须显式报警。

    Args:
        path: JSONL 文件路径

    Returns:
        全部记录列表（按文件顺序；文件不存在返回空列表）
    """
    if not path.exists():
        return []
    records: list[dict] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def load_jsonl_lenient(path: Path) -> tuple[list[dict], list[dict]]:
    """
    容错读取 JSONL（设计 §4.10，CC-LLM-MB-36）。

    与严格的 load_jsonl_all 不同：空行跳过；坏 JSON、非 JSON 对象、
    缺少 key 字段的行不抛异常，而是收集为损坏审计项
    ``{"line_no","error","preview"}``，其中 preview 经 sanitize_secret_text
    脱敏并截断。调用方（脚本 analyze / 汇总器）据此在报告中登记
    corrupt_jsonl_lines 并产生 RL4 完整性违例；本函数只读，绝不修改
    或重写原文件。

    Args:
        path: JSONL 文件路径；文件不存在时返回 ([], [])。

    Returns:
        (records, corrupt) 二元组：records 为合法且含 key 的对象列表
        （保持文件顺序）；corrupt 为损坏行审计 dict 列表（按行号升序）。
    """
    jsonl_path = Path(path)
    if not jsonl_path.exists():
        return [], []
    records: list[dict] = []
    corrupt: list[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                # 坏行不致命：登记精确行号与 JSON 解析原因，预览先脱敏再截断
                corrupt.append({
                    "line_no": line_no,
                    "error": f"JSONDecodeError: {exc.msg}",
                    "preview": sanitize_secret_text(line[:200], max_length=200),
                })
                continue
            # 真实实验记录（A/B0/B2）均以 key 作为按案/按回合去重键；
            # 非对象（如数组/数字）或缺 key 的对象无法参与续跑与分析，记为损坏
            if not isinstance(obj, dict) or "key" not in obj:
                corrupt.append({
                    "line_no": line_no,
                    "error": "记录必须是包含 key 字段的 JSON 对象",
                    "preview": sanitize_secret_text(line[:200], max_length=200),
                })
                continue
            records.append(obj)
    return records, corrupt


# ---------------------------------------------------------------------------
# K 轮重复稳定性统计：Cohen's κ / 两两一致率 / McNemar / 序列聚合
# （CC-LLM-MB-07～10/40/41；仅标准库 statistics/math/Counter 真实计算）
# ---------------------------------------------------------------------------

def cohen_kappa(labels_a: list, labels_b: list) -> float:
    """
    Cohen's κ（设计 §3.4）：两等长类别标签向量的机会校正一致率。

    po=观测一致比例；pe=按两边边际频次计算的期望一致比例。
    边界约定（CC-LLM-MB-41）：1-pe==0（两边边际都退化为同一类别）时，
    完全一致返回 1.0，否则返回 0.0，避免除零并给出确定语义。

    Args:
        labels_a: 第一组类别标签（与 labels_b 等长、同序对齐）。
        labels_b: 第二组类别标签。

    Returns:
        κ 浮点值（理论上 ∈[-1,1]；完全一致为 1.0）。

    Raises:
        ValueError: 任一向量为空或两向量长度不等。
    """
    if not labels_a or len(labels_a) != len(labels_b):
        raise ValueError("cohen_kappa 需要两个非空且等长的标签序列")
    n = len(labels_a)
    labels = set(labels_a) | set(labels_b)
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    observed = sum(1 for x, y in zip(labels_a, labels_b) if x == y) / n
    expected = sum((count_a[k] / n) * (count_b[k] / n) for k in labels)
    if 1.0 - expected == 0.0:
        # 边际完全退化（两边都只有同一类）：按设计约定处理除零
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1.0 - expected)


def pairwise_label_agreement(
    labels_by_run: dict[str, list], case_ids: list[str]
) -> dict:
    """
    对 K 个 run 的逐案标签向量计算两两一致率与 Cohen's κ（设计 §3.4）。

    Args:
        labels_by_run: ``{run_id: 与 case_ids 同序等长的标签列表}``。
        case_ids: 案例 ID 顺序锚点（仅用于长度校验，不参与比较）。

    Returns:
        ``{"pairwise":[{run_a,run_b,n,agreement,cohen_kappa}],
        "mean_pairwise_agreement","mean_pairwise_kappa"}``；run 对按
        run_id 字典序生成，保证输出确定性。run 数不足 2 时均值为 None。

    Raises:
        ValueError: 任一 run 的标签数与 case_ids 长度不一致。
    """
    run_ids = sorted(labels_by_run.keys())
    n_cases = len(case_ids)
    for rid in run_ids:
        if len(labels_by_run[rid]) != n_cases:
            raise ValueError(f"run {rid} 标签数与 case_ids 不对齐")
    pairwise: list[dict] = []
    for i in range(len(run_ids)):
        for j in range(i + 1, len(run_ids)):
            ra, rb = run_ids[i], run_ids[j]
            va, vb = labels_by_run[ra], labels_by_run[rb]
            agreement = sum(1 for x, y in zip(va, vb) if x == y) / n_cases
            pairwise.append({
                "run_a": ra,
                "run_b": rb,
                "n": n_cases,
                "agreement": agreement,
                "cohen_kappa": cohen_kappa(va, vb),
            })
    if not pairwise:
        # 只有 0/1 个 run 时不存在 run 对；均值用 None 由调用方决定展示
        return {"pairwise": [], "mean_pairwise_agreement": None,
                "mean_pairwise_kappa": None}
    return {
        "pairwise": pairwise,
        "mean_pairwise_agreement": statistics.fmean(
            p["agreement"] for p in pairwise),
        "mean_pairwise_kappa": statistics.fmean(
            p["cohen_kappa"] for p in pairwise),
    }


def mcnemar_exact_reject(flags_a: list[bool], flags_b: list[bool]) -> dict:
    """
    配对二值（reject 口径“是否拦下”）McNemar 精确双侧检验（设计 §3.5）。

    b = A 拦下而 B 未拦下；c = A 未拦下而 B 拦下；n=b+c（不一致对数）。
    精确 p 采用概率排序双侧：枚举 Bin(n,0.5) 的 k=0..n，累加
    P(K=k) <= P(K=b) 的全部概率（math.comb 真实计算，非近似查表）。
    参考列 chi2_cc 为经典连续性校正卡方 ``(|b-c|-1)^2/n``（注意不对
    |b-c|=0 做钳零：此时 (-1)^2/n 给出 (1,1)→0.5、(2,2)→0.25 的实测值），
    p_chi2_cc 由 df=1 生存函数 ``erfc(sqrt(chi2/2))`` 计算。
    b=c=0（非空两向量完全一致，n=0）为退化情形，精确 p=1.0、卡方=0.0。

    Args:
        flags_a: A 后端/run 的逐案布尔拦下标志（True=reject 口径判拦下）。
        flags_b: B 后端/run 的逐案布尔标志，与 flags_a 等长同序。

    Returns:
        ``{n,b,c,exact_p,chi2_cc,p_chi2_cc}`` 结果 dict。

    Raises:
        ValueError: 序列为空、长度不等，或元素不是严格 bool（禁止 0/1 冒充）。
    """
    if len(flags_a) != len(flags_b) or len(flags_a) == 0:
        raise ValueError("mcnemar 需要两个等长非空布尔序列")
    # 严格类型校验：bool 虽是 int 子类，但 0/1 不允许静默混入
    if any(not isinstance(x, bool) for x in flags_a) or \
       any(not isinstance(x, bool) for x in flags_b):
        raise ValueError("mcnemar 输入必须是布尔标志（请先经 verdict_predictions 转换）")
    b = sum(1 for x, y in zip(flags_a, flags_b) if x and not y)
    c = sum(1 for x, y in zip(flags_a, flags_b) if (not x) and y)
    n = b + c
    if n == 0:
        # 无不一致对：检验无信息，按设计约定返回 p=1.0
        return {"n": 0, "b": 0, "c": 0, "exact_p": 1.0,
                "chi2_cc": 0.0, "p_chi2_cc": 1.0}
    observed_prob = math.comb(n, b) / (2 ** n)
    exact_p = 0.0
    for k in range(n + 1):
        prob_k = math.comb(n, k) / (2 ** n)
        # 1e-15 浮点等号容差：概率相等的端点必须被纳入同一“更极端”集合
        if prob_k <= observed_prob + 1e-15:
            exact_p += prob_k
    # 经典连续性校正：(|b-c|-1)^2/n；不做 max 钳零，b=c 时保留 1/n 项
    chi2_cc = (abs(b - c) - 1) ** 2 / n
    # df=1 卡方生存函数 = 上侧正态尾的两倍 = erfc(sqrt(chi2/2))
    p_chi2_cc = math.erfc(math.sqrt(chi2_cc / 2.0))
    return {"n": n, "b": b, "c": c, "exact_p": min(exact_p, 1.0),
            "chi2_cc": chi2_cc, "p_chi2_cc": p_chi2_cc}


def _dig_numeric(report: dict, dotted_path: str):
    """
    按点分路径（如 ``llm_arbiter.reject.recall``）取报告内数值。

    Args:
        report: 单 run 报告 dict。
        dotted_path: 以 "." 分隔的键路径。

    Returns:
        路径末端的 float 值（bool 不视为数值指标）。

    Raises:
        KeyError: 任一层缺失/非 dict，或末端不是 int/float（排除 bool）。
    """
    cur: Any = report
    for part in dotted_path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise KeyError(f"指标路径 {dotted_path!r} 在报告中缺失于 {part!r}")
        cur = cur[part]
    if not isinstance(cur, (int, float)) or isinstance(cur, bool):
        raise KeyError(f"指标路径 {dotted_path!r} 的值不是数值：{cur!r}")
    return float(cur)


def aggregate_run_metric_series(run_reports: list[dict], metric_path: str) -> dict:
    """
    聚合 K 个 run 同一指标的逐轮序列（设计 §3.4；重复测量不池化混淆矩阵）。

    Args:
        run_reports: 按 r1..rK 顺序排列的单 run 报告列表。
        metric_path: 点分指标路径（如 ``llm_arbiter.reject.recall``）。

    Returns:
        ``{metric,values,n,mean,sd,min,max,range}``；样本 SD 用
        statistics.stdev（n=1 时按设计约定返回 0.0，不抛统计异常）。

    Raises:
        ValueError: run_reports 为空。
        KeyError: 任一报告缺少该指标路径或末端非数值。
    """
    values = [_dig_numeric(r, metric_path) for r in run_reports]
    if not values:
        raise ValueError("run_reports 为空，无法聚合指标序列")
    sd = statistics.stdev(values) if len(values) >= 2 else 0.0
    return {
        "metric": metric_path,
        "values": values,
        "n": len(values),
        "mean": statistics.fmean(values),
        "sd": sd,
        "min": min(values),
        "max": max(values),
        "range": max(values) - min(values),
    }


@dataclass
class CallStats:
    """
    实验 A/B 共享的调用量统计聚合器（诚实报告项的计数载体）。

    Attributes:
        n_calls: 实际发出的 chat completions 调用总数（含重试）
        n_retries: 重试次数（= n_calls - 首次调用数）
        total_prompt_tokens: 累计 prompt tokens（usage 缺失时记 0）
        total_completion_tokens: 累计 completion tokens
    """

    n_calls: int = 0
    n_retries: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    _first_calls: int = field(default=0, repr=False)

    def note_first_call(self) -> None:
        """登记一次新的首调（区别于重试；用于 n_retries 推导）。"""
        self._first_calls += 1

    def note_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        """累加一次调用的 usage（usage 缺失按 0 计，不中断实验）。"""
        self.total_prompt_tokens += prompt_tokens or 0
        self.total_completion_tokens += completion_tokens or 0


def guard_legacy_path_model(responses_path: Path, configured_model: str) -> None:
    """
    旧默认 JSONL 写前保护（设计 FR-03，CC-LLM-MB-06）。

    旧兼容模式（无 tag、r1、全量）下，若默认产物已存在且其中最新记录
    （按 key 后写覆盖语义取 latest）出现过与当前配置不同的 model，则
    fail closed 抛 ConfigError，提示改用 --model-tag 隔离，杜绝切换后端
    后新旧 model 记录混入同一冻结文件。文件不存在/为空/模型一致时放行。

    Args:
        responses_path: 旧默认 responses JSONL 路径。
        configured_model: 当前 LLM_EXPERIMENT_MODEL（或 --model 解析值）。

    Raises:
        ConfigError: 最新记录中存在与 configured_model 不一致的 model 名。
    """
    latest = load_jsonl_latest(Path(responses_path))
    if not latest:
        return
    # latest 已按 key 做后写覆盖；只收集非空 model，缺失 model 字段的旧记录不参与拦截
    models = {rec.get("model") for rec in latest.values() if rec.get("model")}
    if models and configured_model not in models:
        raise ConfigError(
            f"旧默认产物 {responses_path} 已包含 model={sorted(models)} 的记录，"
            f"与当前 LLM_EXPERIMENT_MODEL={configured_model!r} 不一致；"
            f"为避免历史/冻结数据混池，请使用 --model-tag <标签> 写入隔离产物，"
            f"或在确认数据归属后使用新的 --run-id。")


async def chat_with_retry(
    client: Any,
    model: str,
    messages: list[dict],
    *,
    stats: CallStats,
    semaphore: asyncio.Semaphore,
    max_retries: int = 3,
    backoff_base: float = 1.0,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    detail: Optional[dict] = None,
) -> tuple[Optional[str], Optional[str]]:
    """
    带指数退避重试的 chat completions 调用（并发由信号量约束）。

    max_tokens 默认 2048（偏离预注册计划的 300，实测登记）：qwen-flash
    经该网关默认启用思考模式（reasoning_content 非空），300 上限会被
    思考内容耗尽导致正文恒为空（首跑 776 次调用 568 重试全部
    "模型返回空内容" 的根因）；2048 上限实测 finish=stop 且正文完整。

    重试策略：共 1 + max_retries 次尝试；对 API 异常（网络/限流/5xx）
    与空内容响应重试——两者对实验等价（都是"该案尚未取得任何可解析
    文本"）。注意：本参数是脚本层（应用层）重试，与 openai SDK 的
    隐藏重试（AsyncOpenAI 构造参数 max_retries）是两回事——实验脚本
    必须在构造 AsyncOpenAI 时显式 max_retries=0 关闭后者，否则两层
    重试叠加会使 n_calls/n_retries/tokens 诚实统计被低估
    （架构师审查必须修复项 1）。非空坏 JSON 在本传输层不重试（解析属调用方职责，
    由 analyze 的 parse_failures 诚实通道计数；实验 B 裁判与实验 A
    在断点续跑时会对解析失败案补调，见两脚本 resume 过滤的 parse_ok
    判据）；退避 backoff_base * 2^attempt 秒（离线测试注入
    backoff_base=0 免等待）。

    Args:
        client: openai.AsyncOpenAI 实例（测试注入 MockTransport 版本）
        model: 模型 ID
        messages: chat 消息列表
        stats: 调用量统计聚合器（原地累加）
        semaphore: 并发信号量（计划规定并发 4）
        max_retries: 最大重试次数（默认 3）
        backoff_base: 退避基数秒（默认 1.0；离线测试传 0）
        max_tokens: 单次补全上限（默认 2048，偏离计划 §2 的 300，
            实测登记：qwen-flash 思考模式需预留推理 token）
        temperature: 采样温度（默认 0，计划 §2）
        detail: 可选调用明细槽（设计 §4.9，CC-LLM-MB-44）；传入 dict 时
            在终态被原地写入 attempts/prompt_tokens/completion_tokens/
            total_tokens/latency_seconds，供逐案 record 审计；为 None 时
            不产生额外开销。返回值契约不变，始终是二元组。

    Returns:
        (最终文本或 None, 最终错误信息或 None)——成功返回 (text, None)；
        全部重试耗尽返回 (None, 最后错误摘要)。错误摘要在进入返回值前
        统一经 sanitize_secret_text 脱敏，避免异常文本泄漏密钥。
    """
    last_error: Optional[str] = None
    # 本次调用（含其全部重试）的明细计量；仅在 detail 非 None 时落槽
    started_at = time.monotonic()
    attempts = 0
    call_prompt_tokens = 0
    call_completion_tokens = 0

    def _emit_detail() -> None:
        """终态时把累计计量写入调用方提供的 detail 字典（无槽则直接返回）。"""
        if detail is None:
            return
        detail.update({
            "attempts": attempts,
            "prompt_tokens": call_prompt_tokens,
            "completion_tokens": call_completion_tokens,
            "total_tokens": call_prompt_tokens + call_completion_tokens,
            "latency_seconds": round(time.monotonic() - started_at, 6),
        })

    async with semaphore:
        for attempt in range(max_retries + 1):
            attempts = attempt + 1
            is_first = attempt == 0
            if is_first:
                stats.note_first_call()
            else:
                stats.n_retries += 1
            stats.n_calls += 1
            try:
                resp = await client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                content = resp.choices[0].message.content
                usage = getattr(resp, "usage", None)
                # 先取局部整数再统一记账，同时累加到 detail 槽的跨重试合计
                pt = getattr(usage, "prompt_tokens", 0) or 0
                ct = getattr(usage, "completion_tokens", 0) or 0
                stats.note_usage(pt, ct)
                call_prompt_tokens += pt
                call_completion_tokens += ct
                # 模型层输出为空视作坏响应（与坏 JSON 同通道重试）
                if not content or not content.strip():
                    raise VerdictParseError("模型返回空内容")
                _emit_detail()
                return content, None
            except VerdictParseError as exc:
                # 解析类异常不含请求头，但仍统一过脱敏出口保持一致
                last_error = sanitize_secret_text(str(exc))
            except Exception as exc:  # noqa: BLE001 —— 网络/限流/服务端错误统一重试
                # 异常字符串可能回显 Authorization 头/URL 中的 key，必须脱敏
                last_error = sanitize_secret_text(f"{type(exc).__name__}: {exc}")
            if attempt < max_retries:
                await asyncio.sleep(backoff_base * (2**attempt))
    _emit_detail()
    return None, last_error


def load_frozen_court_reference() -> dict:
    """
    读取冻结法庭参考（consensus_court_full 的 reject 口径指标）。

    法庭输出冻结自 baseline_comparison_report.json（RL3 互锁基准），
    不重跑法庭。

    Returns:
        冻结 reject 口径指标字典（recall/fpr/accuracy/precision/CI/n/...）

    Raises:
        FileNotFoundError: 冻结报告缺失（实验环境被破坏，必须显式失败）
        KeyError: 冻结报告结构异常
    """
    with open(FROZEN_REPORT_PATH, "r", encoding="utf-8") as f:
        report = json.load(f)
    return report["systems"]["consensus_court_full"]["reject"]


def check_frozen_reference_integrity(
    reference: dict, frozen: dict, fields: Optional[list[str]] = None
) -> list[str]:
    """
    逐字段校验报告内嵌的法庭参考与冻结源一致（RL3 互锁）。

    Args:
        reference: 报告中内嵌的法庭参考字典
        frozen: 从 baseline_comparison_report.json 读出的冻结值
        fields: 参与校验的字段清单（默认核心五项 + 两个 CI）

    Returns:
        漂移描述列表（空列表 = 逐字段一致）
    """
    fields = fields or [
        "n",
        "n_positive",
        "n_negative",
        "recall",
        "fpr",
        "accuracy",
        "precision",
        "recall_ci95",
        "fpr_ci95",
    ]
    drift: list[str] = []
    for k in fields:
        if reference.get(k) != frozen.get(k):
            drift.append(
                f"法庭参考漂移：字段 {k} 报告值={reference.get(k)!r} "
                f"冻结值={frozen.get(k)!r}"
            )
    return drift


def check_frozen_against_canonical(frozen: dict) -> list[str]:
    """
    校验冻结报告实际值与预注册常量逐字段一致（RL3 第二道锁）。

    背景：报告内嵌参考与冻结文件同源自比是恒真的空检查；本函数把
    baseline_comparison_report.json 冻结时刻的法庭值钉为常量，冻结文件
    被重跑覆盖/篡改时立即逐字段报警。

    Args:
        frozen: 从 baseline_comparison_report.json 读出的法庭 reject 指标

    Returns:
        漂移描述列表（空列表 = 与预注册常量一致）
    """
    return check_frozen_reference_integrity(frozen, FROZEN_CANONICAL)


def utc_now_iso() -> str:
    """返回当前 UTC 时间 ISO 字符串（报告落盘时间戳，统一口径）。"""
    return datetime.utcnow().isoformat()


def tally_case(
    cm_pair: dict,
    has_truth: bool,
    reject_flagged: bool,
    non_support_flagged: bool,
) -> None:
    """
    把单案两口径预测记入混淆矩阵（与 run_baseline_comparison 口径逐字一致）。

    Args:
        cm_pair: {"reject": 混淆, "non_support": 混淆}
        has_truth: 案件是否含真矛盾（正类）
        reject_flagged: reject 口径"拦下"预测
        non_support_flagged: non_support 口径"拦下"预测
    """
    cm = cm_pair["reject"]
    if has_truth:
        cm["tp" if reject_flagged else "fn"] += 1
    else:
        cm["fp" if reject_flagged else "tn"] += 1
    cm = cm_pair["non_support"]
    if has_truth:
        cm["tp" if non_support_flagged else "fn"] += 1
    else:
        cm["fp" if non_support_flagged else "tn"] += 1
