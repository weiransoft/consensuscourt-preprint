#!/usr/bin/env python3
"""跨后端 × 多轮对照实验汇总器（设计 v1.1 §4.6）。

职责（只读）：
1. 发现 tests/ddb 下冻结的 qwen-flash 报告与所有带 model_tag/run_id 的
   新报告，并按 (protocol, tag, run_id) 严格配对同 run 的 JSONL；
2. 从每个“本 run 专属”JSONL 复算与 phase_analyze 同口径的逐案 reject
   二值向量（失败/非法裁决保守计 False），严禁跨 run 合并去重；
3. 聚合 K 轮指标序列（均值/样本 SD/极差）、两两一致率与 Cohen's κ；
4. 对相同案例集的 r1 后端两两做 McNemar 精确双侧配对检验；
5. 产出机器可读总 JSON 与论文可用 Markdown 片段；
6. --expected-runs N 覆盖门禁：缺轮或存在配对/schema 错误时退出码 1。

安全：本模块只读实验产物，不发起任何网络请求，不打印任何密钥；
所有错误文本经 lib.sanitize_secret_text 脱敏后再输出到 stderr。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# ---- sys.path 注入：保证以脚本路径直接运行时也能导入同目录 lib ----
_SCRIPTS_DIR = Path(__file__).resolve().parent
_BACKEND_ROOT = _SCRIPTS_DIR.parents[1]  # tests/scripts -> tests -> backend
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import llm_experiment_lib as lib  # noqa: E402

# 默认产物路径（仅当未显式传 --output/--markdown 且使用默认 --ddb-dir 时落真实 ddb）
DEFAULT_DDB_DIR = _BACKEND_ROOT / "tests" / "ddb"
SUMMARY_JSON_NAME = "llm_multibackend_comparison_report.json"
SUMMARY_MD_NAME = "llm_multibackend_table.md"

# 冻结旧文件的逻辑后端标签（不重命名冻结文件）
FROZEN_BACKEND_TAG = "qwen_flash"
FROZEN_REPORT_FILES = {
    "arbiter": "llm_arbiter_report.json",
    "debate": "llm_debate_report.json",
}
FROZEN_RESPONSES_FILES = {
    "arbiter": "llm_arbiter_responses.jsonl",
    "debate": "llm_debate_responses.jsonl",
}

# 协议 -> 报告内指标节点名
PROTOCOL_NODE_KEY = {
    "arbiter": "llm_arbiter",
    "debate": "llm_debate",
    "multiround_debate": "llm_multiround_debate",
}
# 逐案向量读取的记录 key 形态：A 为 case_id；B0/B2 为 case_id#judge
JUDGE_KEY_PROTOCOLS = {"debate", "multiround_debate"}
# 主对照表后端展示顺序（未列出的标签按字典序排后）
BACKEND_ORDER = {"qwen_flash": 0, "qwen4_loop": 1, "glm_5_3_flash": 2}

# 带标签报告/响应文件名正则（tag 非贪婪 + 可选 __run；无 run 组视为 r1）
_REPORT_TAGGED_RE = re.compile(
    r"^llm_(?P<protocol>arbiter|debate|multiround_debate)_report"
    r"__(?P<tag>[A-Za-z0-9_.-]+?)"
    r"(?:__(?P<run>[A-Za-z0-9_.-]+))?\.json$"
)
_RESPONSES_TAGGED_RE = re.compile(
    r"^llm_(?P<protocol>arbiter|debate|multiround_debate)_responses"
    r"__(?P<tag>[A-Za-z0-9_.-]+?)"
    r"(?:__(?P<run>[A-Za-z0-9_.-]+))?\.jsonl$"
)


def parse_report_filename(name: str):
    """解析报告文件名 → (protocol, tag, run_id, frozen)；不识别返回 None。"""
    for protocol, frozen_name in FROZEN_REPORT_FILES.items():
        if name == frozen_name:
            return protocol, FROZEN_BACKEND_TAG, "r1", True
    match = _REPORT_TAGGED_RE.match(name)
    if not match:
        return None
    return (match.group("protocol"), match.group("tag"),
            match.group("run") or "r1", False)


def parse_responses_filename(name: str):
    """解析 JSONL 文件名 → (protocol, tag, run_id, frozen)；不识别返回 None。"""
    for protocol, frozen_name in FROZEN_RESPONSES_FILES.items():
        if name == frozen_name:
            return protocol, FROZEN_BACKEND_TAG, "r1", True
    match = _RESPONSES_TAGGED_RE.match(name)
    if not match:
        return None
    return (match.group("protocol"), match.group("tag"),
            match.group("run") or "r1", False)


@dataclass
class DiscoveredEntry:
    """一个被发现的实验 run（一份报告 + 严格配对出的 0/1/多个 JSONL）。"""

    protocol: str
    tag: str
    run_id: str
    frozen: bool
    report_path: Path
    responses_paths: list[Path]
    is_smoke: bool
    report: dict | None = None
    load_error: str | None = None

    @property
    def key(self) -> tuple[str, str, str]:
        """返回 (protocol, tag, run_id) 三元组键。"""
        return self.protocol, self.tag, self.run_id


@dataclass
class DiscoveryResult:
    """discover_entries 的完整结果：条目、错误、目录清单。"""

    entries: list[DiscoveredEntry] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    inventory: dict = field(default_factory=dict)


def discover_entries(ddb_dir: Path) -> DiscoveryResult:
    """
    只读扫描目录，发现全部冻结/带标签报告并按三元组配对 JSONL。

    配对规则（设计 §4.6/CC-37）：JSONL 文件名解析出的
    (protocol, tag, run_id) 必须与报告完全一致；同一三元组出现 0 个
    或多个 JSONL 时为 discovery error，调用方不得猜测合并。

    Args:
        ddb_dir: 产物目录（通常为 backend/tests/ddb）。

    Returns:
        DiscoveryResult；目录不存在时抛 FileNotFoundError（由 CLI 归为 exit 2）。
    """
    ddb_dir = Path(ddb_dir)
    if not ddb_dir.is_dir():
        raise FileNotFoundError(f"汇总目录不存在或不是目录：{ddb_dir}")

    all_names = sorted(p.name for p in ddb_dir.iterdir() if p.is_file())
    # 先索引全部可识别 JSONL，按三元组分组（允许发现“多个配对”异常）
    jsonl_groups: dict[tuple[str, str, str], list[Path]] = {}
    recognized_responses: list[str] = []
    ignored_llm_files: list[str] = []
    for name in all_names:
        if not name.endswith(".jsonl"):
            continue
        parsed = parse_responses_filename(name)
        if parsed is None:
            if name.startswith("llm_"):
                ignored_llm_files.append(name)
            continue
        protocol, tag, run_id, _frozen = parsed
        recognized_responses.append(name)
        jsonl_groups.setdefault((protocol, tag, run_id), []).append(ddb_dir / name)

    entries: list[DiscoveredEntry] = []
    errors: list[str] = []
    recognized_reports: list[str] = []
    for name in all_names:
        # JSONL 已在上面处理；非 JSON 文件仅登记 llm_ 前缀杂项
        if name.endswith(".jsonl"):
            continue
        if not name.endswith(".json"):
            if name.startswith("llm_"):
                ignored_llm_files.append(name)
            continue
        # 汇总器自身产物不是实验报告，静默跳过（不进 ignored 噪声清单）
        if name == SUMMARY_JSON_NAME:
            continue
        parsed = parse_report_filename(name)
        if parsed is None:
            if name.startswith("llm_"):
                ignored_llm_files.append(name)
            continue

        protocol, tag, run_id, frozen = parsed
        recognized_reports.append(name)
        report_path = ddb_dir / name
        report: dict | None = None
        load_error: str | None = None
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("报告顶层不是 JSON 对象")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            # schema/损坏错误必须显式暴露为 discovery error（exit 1）
            load_error = f"报告 {name} 读取/解析失败：{type(exc).__name__}: {exc}"
            errors.append(load_error)

        subset = (report or {}).get("subset")
        is_smoke = (
            run_id == "smoke24"
            or (isinstance(subset, dict) and bool(subset.get("case_ids")))
        )
        candidates = sorted(jsonl_groups.get((protocol, tag, run_id), []))
        if report is not None and len(candidates) == 0:
            errors.append(
                f"discovery_errors：报告 {name} 找不到同 (protocol,tag,run) "
                f"配对的 JSONL（键={(protocol, tag, run_id)}）"
            )
        elif len(candidates) > 1:
            errors.append(
                f"discovery_errors：报告 {name} 配对到多个 JSONL "
                f"{[p.name for p in candidates]}；按多 run 隔离铁律禁止猜测合并"
            )
        entries.append(DiscoveredEntry(
            protocol=protocol, tag=tag, run_id=run_id, frozen=frozen,
            report_path=report_path, responses_paths=candidates,
            is_smoke=is_smoke, report=report, load_error=load_error,
        ))

    inventory = {
        "ddb_dir": str(ddb_dir),
        "all_file_count": len(all_names),
        "recognized_reports": recognized_reports,
        "recognized_responses": recognized_responses,
        "ignored_llm_files": ignored_llm_files,
    }
    return DiscoveryResult(entries=entries, errors=errors, inventory=inventory)


def response_key_for_case(protocol: str, case_id: str) -> str:
    """返回某协议下该案例在 JSONL 中承载裁决的记录 key。"""
    if protocol in JUDGE_KEY_PROTOCOLS:
        return f"{case_id}#judge"
    return case_id


def _valid_verdict_or_none(rec: dict | None) -> str | None:
    """
    与两个 phase_analyze 完全同款的裁决有效性校验（含防篡改重解析）。

    Returns:
        合法三档裁决字符串；记录缺失/调用失败/解析失败/重解析不一致均返回 None。
    """
    if not isinstance(rec, dict):
        return None
    if not rec.get("call_ok") or not rec.get("parse_ok"):
        return None
    verdict = rec.get("parsed_verdict")
    if verdict not in lib.VERDICT_ENUM:
        return None
    try:
        reparsed = lib.parse_verdict_json(rec.get("raw_response") or "")
    except lib.VerdictParseError:
        return None
    if not isinstance(reparsed, dict) or reparsed.get("verdict") != verdict:
        return None
    return verdict


def conservative_reject_flag(rec: dict | None) -> bool:
    """
    把一条最新记录转换为 reject 口径“是否拦下”布尔值（与 analyze 同口径）。

    失败/解析失败/非法裁决按保守口径计“未拦下”（False），
    不提供 fail-open 通道；合法记录仅 verdict == 'reject' 为 True。
    """
    verdict = _valid_verdict_or_none(rec)
    return verdict == "reject"


def resolve_case_ids(report: dict, fallback_case_ids: list[str]) -> list[str]:
    """
    确定一个 run 的对齐案例序列：报告顶层 case_ids → subset.case_ids → 标准池。

    新全量报告若未显式落顶层 case_ids，则回退由 build_case_pool() 生成的
    确定性 208 案；smoke 子集报告使用 subset.case_ids（仅 24 案）。
    """
    ids = report.get("case_ids")
    if isinstance(ids, list) and ids and all(isinstance(x, str) for x in ids):
        return list(ids)
    subset = report.get("subset")
    if isinstance(subset, dict):
        sub_ids = subset.get("case_ids")
        if isinstance(sub_ids, list) and sub_ids:
            return [str(x) for x in sub_ids]
    return list(fallback_case_ids)


def build_run_vectors(entry: DiscoveredEntry,
                      fallback_case_ids: list[str]) -> dict:
    """
    从条目唯一配对的本 run JSONL 复算逐案向量（严禁读其他 run 文件）。

    Returns:
        ``{"case_ids", "reject_flags", "binary_labels", "clean_verdicts"}``；
        配对不唯一（0/多个）时返回空向量，由调用方按 discovery error 处理。
        binary_labels 为 reject 口径二分类标签（reject/non_reject），
        clean_verdicts 保留三档原始裁决（失败案为 None）供干净子集敏感性分析。
    """
    if len(entry.responses_paths) != 1:
        return {"case_ids": [], "reject_flags": [],
                "binary_labels": [], "clean_verdicts": []}
    # 仅在这一个文件内按 key 后写覆盖取最新记录（单文件语义，安全）
    latest = lib.load_jsonl_latest(entry.responses_paths[0])
    case_ids = resolve_case_ids(entry.report or {}, fallback_case_ids)
    reject_flags: list[bool] = []
    binary_labels: list[str] = []
    clean_verdicts: list[str | None] = []
    for case_id in case_ids:
        rec = latest.get(response_key_for_case(entry.protocol, case_id))
        verdict = _valid_verdict_or_none(rec)
        blocked = verdict == "reject"
        reject_flags.append(blocked)
        binary_labels.append("reject" if blocked else "non_reject")
        clean_verdicts.append(verdict)
    return {
        "case_ids": case_ids,
        "reject_flags": reject_flags,
        "binary_labels": binary_labels,
        "clean_verdicts": clean_verdicts,
    }


def _primary_row(entry: DiscoveredEntry, vectors: dict) -> dict:
    """从 r1 报告抽取主对照表一行（指标直接取报告，不二次计算 Wilson）。"""
    report = entry.report or {}
    rates = ((report.get(PROTOCOL_NODE_KEY[entry.protocol]) or {})
             .get("reject") or {})
    return {
        "backend": entry.tag,
        "protocol": entry.protocol,
        "run_id": entry.run_id,
        "frozen": entry.frozen,
        "model": report.get("model"),
        "models_present": report.get("models_present", []),
        "n": rates.get("n"),
        "recall": rates.get("recall"),
        "recall_ci95": rates.get("recall_ci95"),
        "fpr": rates.get("fpr"),
        "fpr_ci95": rates.get("fpr_ci95"),
        "accuracy": rates.get("accuracy"),
        "precision": rates.get("precision"),
        "parse_failures": report.get("parse_failures"),
        "call_failures": report.get("call_failures"),
        "red_line_count": len(report.get("red_line_violations") or []),
        "aligned_vector_cases": len(vectors.get("case_ids", [])),
        "responses_file": (entry.responses_paths[0].name
                           if len(entry.responses_paths) == 1 else None),
    }


def build_summary(ddb_dir, *, expected_runs: int | None = None,
                  include_smoke: bool = False,
                  fallback_case_ids: list[str] | None = None
                  ) -> tuple[dict, list[str]]:
    """
    发现 + 聚合 + 检验 + 门禁，构造完整汇总字典（不写文件）。

    Args:
        ddb_dir: 产物目录。
        expected_runs: 若给定（如 5），对非冻结新标签的 arbiter/debate
            分组校验 r1..rN 齐全；B2 与冻结 qwen_flash 不纳入该门禁。
        include_smoke: 是否把 smoke24 子集纳入主聚合（默认排除）。
        fallback_case_ids: 可注入的标准案例序列（测试用小集合）；
            默认调 lib.build_case_pool() 取确定性 208 案。

    Returns:
        (summary_dict, errors)；errors 同时写入 summary["discovery_errors"]，
        CLI 据此决定退出码 1。
    """
    ddb_dir = Path(ddb_dir)
    discovery = discover_entries(ddb_dir)
    errors: list[str] = list(discovery.errors)

    if fallback_case_ids is None:
        # 标准案例池是跨 run/跨后端对齐基准；构造失败属于环境错误，向上传播
        fallback_case_ids = [c["case_id"] for c in lib.build_case_pool()]

    smoke_entries = [e for e in discovery.entries if e.is_smoke]
    full_entries = [e for e in discovery.entries if not e.is_smoke]
    active_entries = discovery.entries if include_smoke else full_entries

    # ---- 1) 主对照：每 (protocol, tag) 的 r1 ----
    primary: list[dict] = []
    for protocol in PROTOCOL_NODE_KEY:
        r1_entries = [
            e for e in active_entries
            if e.protocol == protocol and e.run_id == "r1" and e.report is not None
        ]
        r1_entries.sort(key=lambda e: (BACKEND_ORDER.get(e.tag, 9), e.tag))
        for entry in r1_entries:
            vectors = build_run_vectors(entry, fallback_case_ids)
            primary.append(_primary_row(entry, vectors))

    # ---- 2) K 轮稳定性：按 (tag, protocol) 分组（重复测量不池化）----
    groups: dict[tuple[str, str], list[DiscoveredEntry]] = {}
    for entry in active_entries:
        if entry.frozen or entry.report is None:
            continue  # 冻结 qwen_flash 只有一轮，作为 r1 等价物进主对照即可
        groups.setdefault((entry.tag, entry.protocol), []).append(entry)

    stability: dict[str, dict] = {}
    for (tag, protocol), grouped in sorted(groups.items()):
        grouped.sort(key=lambda e: e.run_id)
        reports = [e.report for e in grouped]
        node = PROTOCOL_NODE_KEY[protocol]
        metric_series: dict[str, dict] = {}
        for metric in ("recall", "fpr", "accuracy", "precision"):
            try:
                metric_series[metric] = lib.aggregate_run_metric_series(
                    reports, f"{node}.reject.{metric}"
                )
            except KeyError as exc:
                # 单轮报告缺指标不应拖垮整个汇总；登记错误并继续其他指标
                errors.append(f"stability {tag}/{protocol} 指标序列缺失：{exc}")

        agreement = None
        clean_agreement = None
        if all(len(e.responses_paths) == 1 for e in grouped):
            universe = resolve_case_ids(grouped[0].report or {}, fallback_case_ids)
            labels_by_run: dict[str, list[str]] = {}
            clean_by_run: dict[str, list[str | None]] = {}
            for entry in grouped:
                vec = build_run_vectors(entry, universe)
                labels_by_run[entry.run_id] = vec["binary_labels"]
                clean_by_run[entry.run_id] = vec["clean_verdicts"]
            try:
                agreement = lib.pairwise_label_agreement(labels_by_run, universe)
                # 干净子集：仅保留所有 run 都有合法三档裁决的案例
                common_index = [
                    i for i in range(len(universe))
                    if all(clean_by_run[r][i] is not None for r in clean_by_run)
                ]
                if len(grouped) >= 2 and common_index:
                    clean_labels = {
                        r: [clean_by_run[r][i] for i in common_index]
                        for r in clean_by_run
                    }
                    clean_ids = [universe[i] for i in common_index]
                    clean_agreement = lib.pairwise_label_agreement(
                        clean_labels, clean_ids
                    )
            except ValueError as exc:
                errors.append(f"stability {tag}/{protocol} 一致性计算失败：{exc}")
        stability[f"{tag}|{protocol}"] = {
            "tag": tag,
            "protocol": protocol,
            "runs": [e.run_id for e in grouped],
            "case_count": len(resolve_case_ids(
                grouped[0].report or {}, fallback_case_ids)),
            "metric_series": metric_series,
            "agreement": agreement,
            "clean_agreement": clean_agreement,
        }

    # ---- 3) 跨后端 r1 配对 McNemar（每协议内后端两两组合）----
    paired_mcnemar: dict[str, list[dict]] = {}
    for protocol in PROTOCOL_NODE_KEY:
        r1_by_tag: dict[str, DiscoveredEntry] = {}
        for entry in active_entries:
            if (entry.protocol == protocol and entry.run_id == "r1"
                    and entry.report is not None
                    and len(entry.responses_paths) == 1):
                r1_by_tag[entry.tag] = entry
        pair_rows: list[dict] = []
        tags_ordered = sorted(r1_by_tag.keys(),
                              key=lambda t: (BACKEND_ORDER.get(t, 9), t))
        for i in range(len(tags_ordered)):
            for j in range(i + 1, len(tags_ordered)):
                tag_x, tag_y = tags_ordered[i], tags_ordered[j]
                vec_x = build_run_vectors(r1_by_tag[tag_x], fallback_case_ids)
                vec_y = build_run_vectors(r1_by_tag[tag_y], fallback_case_ids)
                map_x = dict(zip(vec_x["case_ids"], vec_x["reject_flags"]))
                map_y = dict(zip(vec_y["case_ids"], vec_y["reject_flags"]))
                # 以 x 的案例顺序为基准，只保留两边都有的共同案例
                common = [cid for cid in vec_x["case_ids"] if cid in map_y]
                if not common:
                    errors.append(
                        f"paired_mcnemar {protocol} {tag_x} vs {tag_y} "
                        f"无共同 case_id，无法配对"
                    )
                    continue
                flags_x = [map_x[cid] for cid in common]
                flags_y = [map_y[cid] for cid in common]
                stats = lib.mcnemar_exact_reject(flags_x, flags_y)
                pair_rows.append({
                    "pair_id": f"{tag_x}__vs__{tag_y}",
                    "backend_x": tag_x,
                    "backend_y": tag_y,
                    "aligned_cases": len(common),
                    **stats,
                })
        if pair_rows:
            paired_mcnemar[protocol] = pair_rows

    # ---- 4) K 轮覆盖门禁（仅新标签 arbiter/debate；冻结与 B2 不要求 5）----
    coverage: dict[str, dict] = {}
    if expected_runs is not None:
        expected_set = {f"r{i}" for i in range(1, expected_runs + 1)}
        gate_groups: dict[tuple[str, str], set[str]] = {}
        for entry in full_entries:
            if entry.frozen or entry.protocol not in ("arbiter", "debate"):
                continue
            gate_groups.setdefault((entry.tag, entry.protocol), set()).add(
                entry.run_id)
        for (tag, protocol), runs in sorted(gate_groups.items()):
            missing = sorted(expected_set - runs)
            key = f"{tag}|{protocol}"
            coverage[key] = {
                "expected_runs": expected_runs,
                "actual_runs": len(runs & expected_set),
                "runs": sorted(runs),
                "missing": missing,
                "complete": not missing,
            }
            if missing:
                errors.append(
                    f"覆盖门禁：{key} 期望 r1..r{expected_runs}，缺少 {missing}"
                )

    # ---- 5) 源红线透传（汇总器不替实验粉饰，也不因此改退出码）----
    source_red_lines: list[dict] = []
    for entry in discovery.entries:
        violations = (entry.report or {}).get("red_line_violations") or []
        if violations:
            source_red_lines.append({
                "backend": entry.tag,
                "protocol": entry.protocol,
                "run_id": entry.run_id,
                "report_file": entry.report_path.name,
                "violations": violations,
            })

    # ---- 6) backends 概览与 qwen adaptive 遥测文件引用 ----
    backends: dict[str, dict] = {}
    for tag in sorted({e.tag for e in discovery.entries}):
        tag_entries = [e for e in discovery.entries if e.tag == tag]
        backends[tag] = {
            "model_ids": sorted({
                m for e in tag_entries
                for m in ((e.report or {}).get("models_present") or [])
                if isinstance(m, str)
            }),
            "full_runs": sorted({e.run_id for e in tag_entries if not e.is_smoke}),
            "smoke_runs": sorted({e.run_id for e in tag_entries if e.is_smoke}),
        }
    qwen_telemetry = sorted(
        p.name for p in ddb_dir.glob("qwen4_adaptive_telemetry_*.json")
    )

    smoke_summary = [{
        "backend": e.tag,
        "protocol": e.protocol,
        "run_id": e.run_id,
        "subset": (e.report or {}).get("subset"),
        "report_file": e.report_path.name,
    } for e in smoke_entries]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": (
            "DDB-L1（合成争议 60 正+60 负）+ DDB-L1.5（88 负），seed=42；"
            "多后端 × K=5 重复 × B2(R=2) 对照汇总；数字以各源报告为准"
        ),
        "discovery": {
            **discovery.inventory,
            "include_smoke": include_smoke,
            "qwen_telemetry_files": qwen_telemetry,
        },
        "backends": backends,
        "primary_comparison": primary,
        "stability": stability,
        "paired_mcnemar": paired_mcnemar,
        "smoke_runs": smoke_summary,
        "source_red_line_violations": source_red_lines,
        "coverage": coverage,
        "discovery_errors": errors,
    }
    return summary, errors


def _fmt_num(value, digits: int = 4) -> str:
    """统一数字格式；None 显示为破折号。"""
    if value is None:
        return "—"
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return f"{float(value):.{digits}f}"


def _fmt_ci(ci) -> str:
    """把 [lo, hi] CI 渲染为 [0.xxxx, 0.xxxx]。"""
    if not ci or len(ci) != 2:
        return "—"
    return f"[{_fmt_num(ci[0])}, {_fmt_num(ci[1])}]"


def render_markdown(summary: dict) -> str:
    """
    渲染可直接粘贴进论文的 Markdown 表片段（设计 §4.6 列要求）。

    数字全部来自 summary（最终来自源 JSON 报告），本函数不做任何统计计算。
    """
    lines: list[str] = []
    lines.append("# 多后端 × 多轮对照自动汇总表")
    lines.append("")
    lines.append(
        "> 自动生成：`run_llm_crossmodel_summary.py`。"
        "数字以同目录 `llm_multibackend_comparison_report.json` 为准，"
        "禁止手工改表；重跑汇总器即可再生成。"
    )
    lines.append("")
    # ---- 主对照表 ----
    lines.append("## 1. 主对照（各后端 r1；reject 主口径）")
    lines.append("")
    lines.append(
        "| Backend | Protocol | Runs | n | Recall [95% CI] | "
        "FPR [95% CI] | Accuracy | Parse/Call failures | "
        "Recall mean±SD(K) | Mean κ |"
    )
    lines.append(
        "|---|---|---|---:|---|---|---:|---|---|---:|"
    )
    stability = summary.get("stability", {})
    for row in summary.get("primary_comparison", []):
        stab = stability.get(f"{row['backend']}|{row['protocol']}")
        recall_series = ((stab or {}).get("metric_series") or {}).get("recall")
        if recall_series:
            recall_sd = (
                f"{recall_series['mean']:.4f}±{recall_series['sd']:.4f}"
                f"(K={recall_series['n']})"
            )
        else:
            recall_sd = "—"
        agreement = (stab or {}).get("agreement") or {}
        mean_kappa = agreement.get("mean_pairwise_kappa")
        kappa_text = f"{mean_kappa:.4f}" if mean_kappa is not None else "—"
        runs_text = "1"
        if stab:
            runs_text = f"1 / K={len(stab.get('runs', []))}"
        lines.append(
            "| {backend} | {protocol} | {runs} | {n} | "
            "{recall} {rci} | {fpr} {fci} | {acc} | {pf}/{cf} | "
            "{rsd} | {kappa} |".format(
                backend=row["backend"],
                protocol=row["protocol"],
                runs=runs_text,
                n=_fmt_num(row.get("n")),
                recall=_fmt_num(row.get("recall")),
                rci=_fmt_ci(row.get("recall_ci95")),
                fpr=_fmt_num(row.get("fpr")),
                fci=_fmt_ci(row.get("fpr_ci95")),
                acc=_fmt_num(row.get("accuracy")),
                pf=_fmt_num(row.get("parse_failures")),
                cf=_fmt_num(row.get("call_failures")),
                rsd=recall_sd,
                kappa=kappa_text,
            )
        )
    lines.append("")

    # ---- McNemar 配对表 ----
    lines.append("## 2. 跨后端 r1 配对 McNemar 精确检验（reject 二值向量）")
    lines.append("")
    mcnemar = summary.get("paired_mcnemar", {})
    if not mcnemar:
        lines.append("（暂无可配对的跨后端 r1 数据）")
        lines.append("")
    for protocol, pairs in mcnemar.items():
        lines.append(f"### {protocol}")
        lines.append("")
        lines.append(
            "| Backend X | Backend Y | n(共同案例) | b(X拦Y未拦) | "
            "c(X未拦Y拦) | exact p(双侧) | χ²_cc | p(χ²_cc) |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for p in pairs:
            lines.append(
                f"| {p['backend_x']} | {p['backend_y']} | "
                f"{p['aligned_cases']} | {p['b']} | {p['c']} | "
                f"{p['exact_p']:.6f} | {p['chi2_cc']:.4f} | "
                f"{p['p_chi2_cc']:.6f} |"
            )
        lines.append("")

    # ---- 覆盖门禁 ----
    lines.append("## 3. K 轮覆盖门禁")
    lines.append("")
    coverage = summary.get("coverage", {})
    if not coverage:
        lines.append("（未指定 --expected-runs 或无受门禁分组）")
    else:
        lines.append("| Group | Expected | Actual | Missing | Complete |")
        lines.append("|---|---:|---:|---|---|")
        for key, cov in coverage.items():
            lines.append(
                f"| {key} | {cov['expected_runs']} | {cov['actual_runs']} | "
                f"{','.join(cov['missing']) or '—'} | "
                f"{'yes' if cov['complete'] else 'NO'} |"
            )
    lines.append("")

    # ---- smoke 与源红线/错误（透明附录）----
    lines.append("## 4. Smoke 子集、源红线与发现错误（透明记录）")
    lines.append("")
    smoke_runs = summary.get("smoke_runs", [])
    lines.append(f"- smoke 条目数（默认不进主聚合）：{len(smoke_runs)}")
    source_rl = summary.get("source_red_line_violations", [])
    lines.append(f"- 源报告红线条目组数：{len(source_rl)}")
    for item in source_rl:
        lines.append(
            f"  - {item['backend']}/{item['protocol']}/{item['run_id']} "
            f"({item['report_file']})：{len(item['violations'])} 条"
        )
    errors = summary.get("discovery_errors", [])
    lines.append(f"- discovery/coverage 错误数：{len(errors)}")
    for err in errors:
        lines.append(f"  - {err}")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """
    CLI 入口：解析参数 → 构建汇总 → 写 JSON/Markdown → 按错误决定退出码。

    Returns:
        0 聚合成功且无 discovery/门禁错误；1 存在这些错误（产物仍写出）；
        2 参数/IO/目录等运行错误。
    """
    parser = argparse.ArgumentParser(
        description="多后端 × 多轮对照实验只读汇总器（设计 v1.1 §4.6）"
    )
    parser.add_argument("--ddb-dir", default=str(DEFAULT_DDB_DIR),
                        help="实验产物目录（默认 backend/tests/ddb）")
    parser.add_argument("--output", default=None,
                        help="汇总 JSON 输出路径（默认 <ddb-dir>/llm_multibackend_comparison_report.json）")
    parser.add_argument("--markdown", default=None,
                        help="Markdown 表输出路径（默认 <ddb-dir>/llm_multibackend_table.md）")
    parser.add_argument("--expected-runs", type=int, default=None,
                        help="K 轮覆盖门禁（S2 全量验收传 5；smoke 不传）")
    parser.add_argument("--include-smoke", action="store_true",
                        help="把 run_id=smoke24/带 subset 的条目也纳入主聚合（默认排除）")
    args = parser.parse_args(argv)

    ddb_dir = Path(args.ddb_dir)
    # 输出默认跟随 --ddb-dir，避免测试/隔离目录误写真实 ddb
    output_json = Path(args.output) if args.output else ddb_dir / SUMMARY_JSON_NAME
    output_md = Path(args.markdown) if args.markdown else ddb_dir / SUMMARY_MD_NAME

    try:
        summary, errors = build_summary(
            ddb_dir,
            expected_runs=args.expected_runs,
            include_smoke=args.include_smoke,
        )
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_markdown(summary), encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as exc:
        # 脱敏后输出（防御异常文本中可能携带的任何敏感片段），exit 2
        safe_msg = lib.sanitize_secret_text(f"{type(exc).__name__}: {exc}")
        print(f"汇总器运行失败（exit 2）：{safe_msg}", file=sys.stderr)
        return 2

    print(f"汇总 JSON：{output_json}")
    print(f"Markdown 表：{output_md}")
    if errors:
        for err in errors:
            print(f"[discovery/coverage] {err}", file=sys.stderr)
        print(f"汇总完成但存在 {len(errors)} 个 discovery/覆盖错误（exit 1）",
              file=sys.stderr)
        return 1
    print("汇总完成，无 discovery/覆盖错误（exit 0）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
