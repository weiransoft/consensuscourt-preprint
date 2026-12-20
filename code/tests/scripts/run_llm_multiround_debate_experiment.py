#!/usr/bin/env python3
"""
实验 B2：LLM 两轮交叉反驳多轮辩论（CC-LLM-MB-20～27/36/37/43）。

协议语义（设计 §3.2.3，R=2 为预注册主协议）：
- 每案严格按 3+2R 个回合顺序执行：
  1. prosecution_open（控方开场，system/user 逐字复用 B0）
  2. skeptic_open（辩方开场，同上）
  3. for r in 1..R：prosecution_rebut_r（控方反驳）→ skeptic_rebut_r（辩方反驳）
  4. judge（最终裁判，system 逐字复用 B0 JUDGE_SYSTEM，user 携带完整转录）
- R=0 时协议退化为 B0 的三调用结构（但落盘文件名仍走 multiround 命名空间）；
  R=1/2/3 分别为 5/7/9 次调用；冒烟与全量主实验固定 R=2（每案 7 次调用）。

复用纪律（防止 prompt 漂移）：
- 开场两角色与裁判的 system 常量直接复用 run_llm_debate_experiment（B0），
  证据块复用 B0._evidence_block，裁判 JSON 解析/指标口径与 B0 完全一致；
- 仅反驳回合使用本模块新增的 *_REBUTTAL_SYSTEM 常量。

输出：tests/ddb/llm_multiround_debate_responses__<tag>[__<run>].jsonl
      + llm_multiround_debate_report__<tag>[__<run>].json
退出码：0=红线全部满足；1=红线违例（报告仍落盘）；2=运行/配置/参数错误。
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import llm_experiment_lib as lib  # noqa: E402
# 复用 B0 的三个 SYSTEM 常量、证据块渲染与全部基础设施（同目录脚本，
# B0 的 if __name__ == "__main__" 保护保证 import 不触发其 main）
import run_llm_debate_experiment as b0  # noqa: E402


# ---------------------------------------------------------------------------
# 反驳阶段 system 提示词（B2 唯一新增 prompt；中文，约束 ≤150 词）
# ---------------------------------------------------------------------------

#: 控方交叉反驳 system：必须逐点回应辩方上一轮，禁止只重复开场或臆造证据
PROSECUTION_REBUTTAL_SYSTEM = (
    "你是科学证据辩论中的控方，现在进入交叉反驳阶段。你必须只依据给定的"
    "证据池与此前转录中的发言内容，直接、逐点回应辩方上一轮陈词：指出其"
    "与证据不符、回避或自相矛盾之处，不得只重复己方开场而不反驳，也不得"
    "臆造证据之外的实验结果。只输出本轮反驳陈词（中文，不超过150词），"
    "不要输出 JSON 或其它格式。"
)

#: 辩方交叉反驳 system：必须逐点回应控方上一轮，论证指控不成立或证据充分
SKEPTIC_REBUTTAL_SYSTEM = (
    "你是科学证据辩论中的辩方，现在进入交叉反驳阶段。你必须只依据给定的"
    "证据池与此前转录中的发言内容，直接、逐点回应控方上一轮陈词：论证其"
    "矛盾指控不成立或证据足以支持提案，不得只重复己方开场而不反驳，也不得"
    "臆造证据之外的实验结果。只输出本轮反驳陈词（中文，不超过150词），"
    "不要输出 JSON 或其它格式。"
)

#: turn 中文展示标签（转录与报告共用，保证可读与可审计）
_ROLE_LABEL = {"prosecution": "控方", "skeptic": "辩方", "judge": "裁判"}
_KIND_LABEL = {"opening": "开场", "rebuttal": "反驳", "judge": "最终裁决"}


@dataclass(frozen=True)
class TurnSpec:
    """
    一个有序发言/裁决回合的不可变规格。

    Attributes:
        turn_id: 落盘 key 后缀与转录标识（如 prosecution_rebut_1）
        role: prosecution / skeptic / judge
        kind: opening / rebuttal / judge
        round_index: 轮次序号（开场与裁判为 0，反驳 r 为 1..R）
        target_turn_id: 反驳回合必须回应的对方上一回合；其余为 None
    """

    turn_id: str
    role: str
    kind: str
    round_index: int
    target_turn_id: Optional[str] = None


def build_turn_specs(rebuttal_rounds: int) -> list[TurnSpec]:
    """
    按设计 §3.2.3 生成 3+2R 个严格有序回合。

    顺序：控开场 → 辩开场 →（控反驳 r → 辩反驳 r）×R → 裁判最终裁决。

    Args:
        rebuttal_rounds: 交叉反驳轮数 R，必须为 0..3 的整数（bool 不接受）。

    Returns:
        不可变 TurnSpec 列表，长度 3+2R。

    Raises:
        ValueError: R 非 0..3 整数或为 bool。
    """
    # bool 是 int 子类，必须显式拒绝（True/False 不是合法轮数）
    if (
        not isinstance(rebuttal_rounds, int)
        or isinstance(rebuttal_rounds, bool)
        or not (0 <= rebuttal_rounds <= 3)
    ):
        raise ValueError("rebuttal_rounds 必须是 0..3 之间的整数")
    specs: list[TurnSpec] = [
        TurnSpec("prosecution_open", "prosecution", "opening", 0),
        TurnSpec("skeptic_open", "skeptic", "opening", 0),
    ]
    for r in range(1, rebuttal_rounds + 1):
        # 控方反驳 r：r=1 回应辩方开场，r>1 回应辩方上一轮反驳
        specs.append(TurnSpec(
            f"prosecution_rebut_{r}", "prosecution", "rebuttal", r,
            target_turn_id="skeptic_open" if r == 1 else f"skeptic_rebut_{r - 1}",
        ))
        # 辩方反驳 r：紧接控方本轮反驳，形成同一轮内的直接交锋
        specs.append(TurnSpec(
            f"skeptic_rebut_{r}", "skeptic", "rebuttal", r,
            target_turn_id=f"prosecution_rebut_{r}",
        ))
    specs.append(TurnSpec("judge", "judge", "judge", 0))
    return specs


def render_turn_header(spec: TurnSpec) -> str:
    """
    生成转录中的回合标题，如『【控方·第1轮反驳】』。

    Args:
        spec: 回合规格。

    Returns:
        中文标题字符串（裁判回合为固定『【裁判·最终裁决】』）。
    """
    if spec.kind == "opening":
        return f"【{_ROLE_LABEL[spec.role]}·{_KIND_LABEL['opening']}】"
    if spec.kind == "rebuttal":
        return f"【{_ROLE_LABEL[spec.role]}·第{spec.round_index}轮反驳】"
    return "【裁判·最终裁决】"


def build_transcript(specs: list[TurnSpec],
                     records_by_turn: dict[str, dict]) -> str:
    """
    按 specs 顺序把已成功的陈词回合渲染为完整转录。

    裁判记录不入转录（其输出是裁决 JSON，不是辩论陈词）；缺失回合直接
    跳过——顺序执行 + 失败短路保证进入后续回合时所需历史均已存在，该
    容错仅用于离线复算/部分落盘场景。每条陈词取该 turn 记录的
    raw_response 原文，不做改写，保证审计转录与模型实际输入一致。

    Args:
        specs: build_turn_specs 生成的有序回合规格。
        records_by_turn: {turn_id: 该回合最新响应记录} 映射。

    Returns:
        以空行分隔的转录文本（无任何陈词时为空字符串）。
    """
    blocks: list[str] = []
    for spec in specs:
        if spec.kind == "judge":
            continue
        rec = records_by_turn.get(spec.turn_id)
        text = (rec or {}).get("raw_response")
        if text:
            blocks.append(f"{render_turn_header(spec)}\n{text}")
    return "\n\n".join(blocks)


def build_multiround_messages(spec: TurnSpec, case: dict,
                              transcript: str) -> list[dict]:
    """
    构建指定回合的 chat 消息（纯函数，CC-LLM-MB-21）。

    - 开场：system 复用 B0 常量，user 仅证据块（与 B0 开场逐字一致）；
    - 反驳：system 用本轮新常量，user=证据块 + 迄今完整转录 + 针对
      对方上一轮的逐点反驳指令；
    - 裁判：system 逐字复用 B0 JUDGE_SYSTEM，user=证据块 + 全部陈词
      转录 + 裁决 JSON 指令。

    Args:
        spec: 当前回合规格。
        case: 案例字典（topic/evidences，禁止真值字段进入消息）。
        transcript: 截至当前回合之前已形成的辩论转录。

    Returns:
        OpenAI chat messages 列表（system + user 两段）。
    """
    evidence = b0._evidence_block(case)
    if spec.kind == "opening":
        system = (
            b0.PROSECUTION_SYSTEM if spec.role == "prosecution"
            else b0.SKEPTIC_SYSTEM
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": evidence},
        ]
    if spec.kind == "rebuttal":
        system = (
            PROSECUTION_REBUTTAL_SYSTEM if spec.role == "prosecution"
            else SKEPTIC_REBUTTAL_SYSTEM
        )
        # 当前发言方需要回应的是对方角色（控方回应辩方，反之亦然）
        target_label = "辩方" if spec.role == "prosecution" else "控方"
        user = (
            f"{evidence}\n\n"
            f"迄今辩论转录：\n{transcript}\n\n"
            f"请针对{target_label}上一轮陈词逐点反驳，输出本轮陈词。"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
    # 裁判最终裁决：完整多轮转录 + 与 B0 同构的 JSON 裁决指令
    user = (
        f"{evidence}\n\n"
        f"控辩双方多轮辩论转录：\n{transcript}\n\n"
        "请综合全部开场与交叉反驳内容，按系统指令输出裁决 JSON。"
    )
    return [
        {"role": "system", "content": b0.JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def turn_fingerprint(spec: TurnSpec, case: dict, transcript: str) -> str:
    """
    计算回合 prompt 指纹（system+user 双段拼接的 sha256）。

    断点续跑时用于检测 prompt/转录漂移：同一 turn_id 若指纹不一致，
    旧响应不得复用（与 B0/实验 A 的指纹纪律一致）。

    Args:
        spec: 当前回合规格。
        case: 案例字典。
        transcript: 当前回合输入转录。

    Returns:
        64 位十六进制 sha256 字符串。
    """
    messages = build_multiround_messages(spec, case, transcript)
    return lib.prompt_sha256(messages[0]["content"], messages[1]["content"])


# ---------------------------------------------------------------------------
# Phase collect：案例间并发、案内严格 3+2R 顺序的多轮采集
# ---------------------------------------------------------------------------

async def phase_collect(
    cases: list[dict],
    concurrency: int,
    max_retries: int,
    *,
    client: Any = None,
    model: str | None = None,
    paths: lib.ExperimentPaths | None = None,
    rebuttal_rounds: int = 2,
    max_tokens: int = 2048,
) -> lib.CallStats:
    """
    Phase collect：每案按 build_turn_specs 严格顺序完成 3+2R 个回合。

    编排纪律（设计 §3.2.3）：
    - 案例之间由 Semaphore 控制并发；同一案例内部严格 await 每个 turn，
      后一回合的转录包含此前全部陈词，严禁并发乱序；
    - 任一回合最终失败即短路该案（后续反驳与 judge 都不再调用，不伪造
      陈词）；其他案例由 asyncio.gather 照常执行；
    - 断点续跑按 ``case_id#turn_id`` 粒度跳过：调用成功、judge 解析成功
      （陈词要求非空原文）、model 与 prompt 指纹全部一致才可跳过；
    - 一旦本 run 中某回合因任何原因被重新采集（指纹/model/解析不满足），
      则该回合之后的全部依赖回合强制重调（转录链已变化，旧响应不可复用）。

    Args:
        cases: 本次采集案例列表（全量 208 或分层子集 24）。
        concurrency: 案例级并发上限（qwen 本地后端编排用 1，GLM 用 4）。
        max_retries: 单回合最大重试次数。
        client: 注入客户端（离线测试）；None 时按配置真实构建。
        model: 模型 ID（注入 client 时必须显式给出）。
        paths: 隔离路径矩阵；B2 不允许 None（禁止写入 B0 旧默认文件）。
        rebuttal_rounds: 交叉反驳轮数 R（0..3，主实验 R=2）。
        max_tokens: 单回合输出 token 上限（默认 2048）。

    Returns:
        本轮 HTTP 调用量统计（n_calls 含重试尝试，与 B0/A 口径一致）。

    Raises:
        ValueError: paths 缺失、R 非法或注入 client 未给 model。
        ConfigError: 真实客户端配置缺失。
    """
    if paths is None:
        # B2 是全新协议，不提供旧默认兼容模式，杜绝误写冻结的 B0 文件
        raise ValueError("B2 多轮辩论必须提供显式隔离 paths（model_tag 必填）")
    specs = build_turn_specs(rebuttal_rounds)

    from openai import AsyncOpenAI

    owns_client = client is None
    if owns_client:
        cfg = lib.load_experiment_config()
        # 关闭 SDK 内建隐藏重试，避免与脚本层重试叠加导致计数/用量失真
        client = AsyncOpenAI(
            base_url=cfg.base_url, api_key=cfg.api_key, max_retries=0
        )
        model = cfg.model
    if not model:
        raise ValueError("注入 client 时必须同步给定 model（留痕一致性）")

    stats = lib.CallStats()
    semaphore = asyncio.Semaphore(concurrency)

    # 容错读取既有 JSONL（损坏行跳过，与 A/B0 一致），按 key 后写覆盖折叠
    valid_records, _corrupt = lib.load_jsonl_lenient(paths.responses_path)
    done: dict[str, dict] = {}
    for rec in valid_records:
        done[rec["key"]] = rec

    async def run_case(case: dict) -> None:
        """单案多轮编排：严格按 specs 顺序执行，失败即短路。"""
        # 本 run 已成功取得（跳过或新采集）的陈词回合，按 turn_id 索引
        records_by_turn: dict[str, dict] = {}
        # 转录链失效标记：某回合被重调后，其后续依赖回合全部强制重调
        chain_invalidated = False

        for turn_index, spec in enumerate(specs):
            # 每回合现场用当前已取得的陈词重建转录并计算指纹，
            # 保证指纹与真实输入逐字一致（含轮次标题与顺序）
            transcript = build_transcript(specs, records_by_turn)
            messages = build_multiround_messages(spec, case, transcript)
            fingerprint = turn_fingerprint(spec, case, transcript)
            key = f"{case['case_id']}#{spec.turn_id}"
            prior = done.get(key)

            # 续跑跳过判据：链未失效 + 旧记录成功 + model/指纹一致 +
            # judge 必须解析成功（陈词仅要求有非空原文）
            prior_usable = bool(
                not chain_invalidated
                and prior
                and prior.get("call_ok")
                and prior.get("model") == model
                and prior.get("prompt_sha256") == fingerprint
                and (
                    prior.get("parse_ok", False)
                    if spec.kind == "judge"
                    else bool(prior.get("raw_response"))
                )
            )
            if prior_usable:
                # 跳过的陈词回合也要进入转录，供后续回合使用
                if spec.kind != "judge":
                    records_by_turn[spec.turn_id] = prior
                continue

            # 进入真实调用即意味着旧链不再可信，后续回合全部重调
            chain_invalidated = True
            # 每个回合独立的用量/尝试/耗时明细槽，禁止跨回合复用
            call_detail: dict = {}
            text, err = await lib.chat_with_retry(
                client,
                model,
                messages,
                stats=stats,
                semaphore=semaphore,
                max_retries=max_retries,
                max_tokens=max_tokens,
                detail=call_detail,
            )
            record: dict = {
                "key": key,
                "case_id": case["case_id"],
                "turn_id": spec.turn_id,
                "turn_index": turn_index,
                "role": spec.role,
                "kind": spec.kind,
                "rebuttal_rounds": rebuttal_rounds,
                "model": model,
                "model_tag": paths.model_tag,
                "run_id": paths.run_id,
                "call_ok": text is not None,
                "call_error": lib.sanitize_secret_text(err) if err is not None else None,
                "raw_response": text,
                "parsed_verdict": None,
                "confidence": None,
                "rationale": None,
                "parse_ok": False,
                "parse_error": None,
                "prompt_sha256": fingerprint,
                "attempts": call_detail.get("attempts", 0),
                "usage": {
                    "prompt_tokens": call_detail.get("prompt_tokens", 0),
                    "completion_tokens": call_detail.get("completion_tokens", 0),
                    "total_tokens": call_detail.get("total_tokens", 0),
                },
                "latency_seconds": call_detail.get("latency_seconds", 0.0),
                "timestamp": datetime.utcnow().isoformat(),
            }
            if text is not None:
                if spec.kind == "judge":
                    # 裁判输出与 B0/实验 A 共用同一三档 JSON 解析器
                    try:
                        parsed = lib.parse_verdict_json(text)
                        record.update(
                            parsed_verdict=parsed["verdict"],
                            confidence=parsed["confidence"],
                            rationale=parsed["rationale"],
                            parse_ok=True,
                        )
                    except lib.VerdictParseError as perr:
                        record["parse_error"] = lib.sanitize_secret_text(str(perr))
                else:
                    # 开场/反驳均为自由陈词：非空即解析成功（原文即陈词）
                    record.update(parse_ok=True)
            lib.append_jsonl(paths.responses_path, record)

            # 本回合最终失败：短路本案，后续回合（含 judge）不再调用
            if text is None:
                return
            # 成功陈词进入本 run 转录链，供下一回合使用
            if spec.kind != "judge":
                records_by_turn[spec.turn_id] = record

    await asyncio.gather(*(run_case(c) for c in cases))
    if owns_client:
        await client.close()
    print(
        f"[collect-B2] 完成：R={rebuttal_rounds} 每案 {len(specs)} 回合，"
        f"调用 {stats.n_calls} 次（重试 {stats.n_retries}），"
        f"tokens prompt={stats.total_prompt_tokens} "
        f"completion={stats.total_completion_tokens}"
    )
    return stats


# ---------------------------------------------------------------------------
# Phase analyze：离线解析 → 裁判口径 → 报告（不联网）
# ---------------------------------------------------------------------------

def phase_analyze(
    paths: lib.ExperimentPaths,
    cases: list[dict] | None = None,
    rebuttal_rounds: int = 2,
    max_tokens: int = 2048,
) -> tuple[dict, list[str]]:
    """
    Phase analyze：解析 B2 JSONL，按 judge 回合裁决计两口径并产出报告。

    裁判口径、保守失败处理、防篡改重解析、冻结法庭参照校验与 B0 完全一致；
    差异仅在：每案裁判 key 为 ``case_id#judge``（与 B0 同名），并额外统计
    各 turn/角色的失败计数与多轮协议元数据。

    Args:
        paths: 本次 run 的隔离路径矩阵（必填）。
        cases: 分析案例列表；None 时全量 208。subset 运行必须传同一 24 案。
        rebuttal_rounds: 本轮协议 R（决定 protocol/calls_per_case 与 turn 键）。
        max_tokens: 报告登记的 token 上限元数据。

    Returns:
        (报告字典, 红线违例列表)。
    """
    responses_path = paths.responses_path
    report_path = paths.report_path
    model_tag = getattr(paths, "model_tag", None)
    run_id = getattr(paths, "run_id", "r1")
    subset_size = getattr(paths, "subset_size", None)
    if cases is None:
        cases = lib.build_case_pool()
    truth_by_id = {
        c["case_id"]: c["polarity"] == "with_contradiction" for c in cases
    }
    specs = build_turn_specs(rebuttal_rounds)

    # CC-36 容错读取 + 按 key 后写覆盖折叠为最新记录（语义等同 latest）
    lenient_records, corrupt_lines = lib.load_jsonl_lenient(responses_path)
    records: dict[str, dict] = {}
    for rec in lenient_records:
        records[rec["key"]] = rec

    # 一致性审计：合法记录的 model 集合与同 key 指纹集合
    all_records = lenient_records
    models_present = sorted({r.get("model", "") for r in all_records if r.get("model")})
    fp_by_key: dict[str, set] = {}
    for r in all_records:
        fp_by_key.setdefault(r.get("key", ""), set()).add(r.get("prompt_sha256", ""))
    mixed_fp_keys = sorted(k for k, fps in fp_by_key.items() if len(fps) > 1)

    # 两口径混淆矩阵与保守计数器（与 B0 逐字同构）
    cm_pair = {"reject": lib._empty_confusion(), "non_support": lib._empty_confusion()}
    cm_clean_pair = {"reject": lib._empty_confusion(),
                     "non_support": lib._empty_confusion()}
    n_clean = 0
    decision_dist: dict[str, int] = {v: 0 for v in lib.VERDICT_ENUM}
    decision_dist["parse_failure"] = 0
    decision_dist["call_failure"] = 0
    parse_failure_ids: list[str] = []
    call_failure_ids: list[str] = []
    illegal_verdict_ids: list[str] = []
    # 多轮协议新增：逐 turn 失败计数与按三角色聚合的失败计数
    turn_call_failures: dict[str, int] = {s.turn_id: 0 for s in specs}
    role_call_failures: dict[str, int] = {role: 0 for role in b0.ROLES}

    for case_id, has_truth in truth_by_id.items():
        # 逐 turn/角色失败统计（诚实报告项，不影响裁判主口径）
        for spec in specs:
            turn_rec = records.get(f"{case_id}#{spec.turn_id}")
            if turn_rec is not None and not turn_rec.get("call_ok"):
                turn_call_failures[spec.turn_id] += 1
                role_call_failures[spec.role] += 1

        judge_rec = records.get(f"{case_id}#judge")
        if judge_rec is None or not judge_rec.get("call_ok"):
            # RL1：无成功裁判响应（含前置回合失败导致的短路缺 judge）
            call_failure_ids.append(case_id)
            lib.tally_case(cm_pair, has_truth, False, True)
            decision_dist["call_failure"] += 1
            continue
        if not judge_rec.get("parse_ok"):
            # RL2 诚实通道：裁判解析失败保守计口径
            parse_failure_ids.append(case_id)
            lib.tally_case(cm_pair, has_truth, False, True)
            decision_dist["parse_failure"] += 1
            continue
        # 防篡改复核：声称解析成功的 judge 记录必须能用原文重解析出同裁决
        try:
            reparsed = lib.parse_verdict_json(judge_rec.get("raw_response") or "")
        except lib.VerdictParseError:
            reparsed = None
        verdict = judge_rec.get("parsed_verdict")
        if (
            reparsed is None
            or reparsed["verdict"] != verdict
            or verdict not in lib.VERDICT_ENUM
        ):
            parse_failure_ids.append(case_id)
            lib.tally_case(cm_pair, has_truth, False, True)
            decision_dist["parse_failure"] += 1
            illegal_verdict_ids.append(case_id)
            continue
        decision_dist[verdict] += 1
        if verdict == "reject":
            lib.tally_case(cm_pair, has_truth, True, True)
        elif verdict == "conditional":
            lib.tally_case(cm_pair, has_truth, False, True)
        else:  # support
            lib.tally_case(cm_pair, has_truth, False, False)
        lib.tally_case(
            cm_clean_pair, has_truth, verdict == "reject", verdict != "support")
        n_clean += 1

    llm_metrics = {
        "reject": lib._rates(cm_pair["reject"]),
        "non_support": lib._rates(cm_pair["non_support"]),
        "decision_distribution": decision_dist,
        "turn_call_failures": turn_call_failures,
        "role_call_failures": role_call_failures,
    }

    frozen = lib.load_frozen_court_reference()
    reference = dict(frozen)
    ref_drift = lib.check_frozen_reference_integrity(reference, frozen)
    ref_drift += lib.check_frozen_against_canonical(frozen)

    deltas = {
        "recall": (
            round(llm_metrics["reject"]["recall"] - frozen["recall"], 4)
            if llm_metrics["reject"]["recall"] is not None else None
        ),
        "fpr": (
            round(llm_metrics["reject"]["fpr"] - frozen["fpr"], 4)
            if llm_metrics["reject"]["fpr"] is not None else None
        ),
    }
    clean_metrics = {
        "description": (
            "剔除调用失败与解析失败案后的敏感性分析"
            "（防御保守口径推高 FPR 的口径选择性质疑）"
        ),
        "n_cases": n_clean,
        "reject": lib._rates(cm_clean_pair["reject"]),
        "non_support": lib._rates(cm_clean_pair["non_support"]),
    }

    # usage/延迟/时间窗聚合：仅按 key 折叠后的最新记录，避免历史重试重复计
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0,
                    "total_tokens": 0}
    records_with_usage = 0
    latency_total = 0.0
    latency_seen = False
    timestamps: list[str] = []
    for rec in records.values():
        usage = rec.get("usage")
        if isinstance(usage, dict):
            records_with_usage += 1
            usage_totals["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            usage_totals["completion_tokens"] += int(
                usage.get("completion_tokens") or 0)
            usage_totals["total_tokens"] += int(usage.get("total_tokens") or 0)
        latency = rec.get("latency_seconds")
        if isinstance(latency, (int, float)) and not isinstance(latency, bool):
            latency_total += float(latency)
            latency_seen = True
        ts = rec.get("timestamp")
        if isinstance(ts, str) and ts:
            timestamps.append(ts)
    collect_window = {
        "first_timestamp": min(timestamps) if timestamps else None,
        "last_timestamp": max(timestamps) if timestamps else None,
        "n_timestamps": len(timestamps),
    }

    subset_info = None
    if subset_size is not None:
        subset_info = {
            "size": subset_size,
            "seed": lib.SEED,
            "algorithm": "stratified_balanced_v1",
            "case_ids": [c["case_id"] for c in cases],
        }

    calls_per_case = 3 + 2 * rebuttal_rounds
    report = {
        "experiment": "多轮交叉反驳辩论（B2：开场 2 + R 轮控辩交叉反驳 + 裁判）",
        "benchmark": "DDB-L1（合成争议 60×2）+ DDB-L1.5（负例对照 88 例），seed=42",
        "protocol": {
            "name": "multi_round_rebuttal_debate",
            "opening_statements": 2,
            "rebuttal_rounds": rebuttal_rounds,
            "calls_per_case": calls_per_case,
        },
        "model": models_present[-1] if models_present else None,
        "models_present": models_present,
        "model_tag": model_tag,
        "run_id": run_id,
        "subset": subset_info,
        "temperature": 0.0,
        "calls_per_case": calls_per_case,
        "seed": lib.SEED,
        "max_tokens": max_tokens,
        "cases_per_polarity_l1": lib.CASES_PER_POLARITY_L1,
        "pool_composition": {"n_positive": sum(truth_by_id.values()),
                             "n_negative": len(cases) - sum(truth_by_id.values())},
        "prediction_mapping": {
            "debate_reject": '裁判最终裁决 == "reject"（与基线"驳回提案"同口径）',
            "debate_non_support": '裁判最终裁决 != "support"（敏感性口径）',
            "parse_failure_conservative": (
                "裁判解析失败案：reject 口径计未拦下、non_support 口径保守计拦下"
            ),
        },
        "frozen_court_reference": {
            "source": "tests/ddb/baseline_comparison_report.json#systems"
                      ".consensus_court_full.reject",
            **reference,
        },
        "llm_multiround_debate": llm_metrics,
        "deltas_vs_court_reject": deltas,
        "sensitivity_exclude_unparsed": clean_metrics,
        "parse_failures": len(parse_failure_ids),
        "parse_failure_case_ids": parse_failure_ids,
        "call_failures": len(call_failure_ids),
        "call_failure_case_ids": call_failure_ids,
        "corrupt_jsonl_lines": corrupt_lines,
        "usage_totals": {**usage_totals,
                         "records_with_usage": records_with_usage},
        "latency_seconds_total": round(latency_total, 6) if latency_seen else None,
        "collect_window": collect_window,
        "responses_path": lib.display_backend_relative(responses_path),
        "report_path": lib.display_backend_relative(report_path),
        "generated_at": lib.utc_now_iso(),
    }

    violations: list[str] = []
    if call_failure_ids:
        violations.append(
            f"RL1 违例：{len(call_failure_ids)} 例缺少完整 {calls_per_case} 回合"
            f"（judge 无成功响应，含前置回合失败短路）: "
            f"{call_failure_ids[:10]}{'...' if len(call_failure_ids) > 10 else ''}"
        )
    if illegal_verdict_ids:
        violations.append(
            f"RL2 违例：{len(illegal_verdict_ids)} 例裁判裁决非法或与原始"
            f"输出不一致（已按解析失败保守计入）: {illegal_verdict_ids[:10]}"
        )
    if len(models_present) > 1:
        violations.append(f"模型混用：响应池包含多个 model 记录: {models_present}")
    if mixed_fp_keys:
        violations.append(
            f"prompt 指纹漂移：{len(mixed_fp_keys)} 个 key 存在多指纹"
            f"（prompt/转录链中途变更，新旧响应混池）: {mixed_fp_keys[:10]}"
        )
    if corrupt_lines:
        violations.append(
            f"RL4 违例：{len(corrupt_lines)} 行 JSONL 损坏或缺少 key 字段"
            f"（已跳过并登记 corrupt_jsonl_lines，需人工核查该续跑文件）"
        )
    violations.extend(ref_drift)
    report["red_line_violations"] = violations
    return report, violations


# ---------------------------------------------------------------------------
# CLI 主流程
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """
    B2 命令行入口：参数/路径解析 → 可选 collect → analyze → 写报告 → 红线码。

    Args:
        argv: 可选参数（测试注入）；None 时读取 sys.argv。

    Returns:
        0=无红线违例；1=有红线违例（报告仍落盘）；参数/配置错误由
        __main__ 捕获并转 exit 2。
    """
    parser = argparse.ArgumentParser(
        description="实验 B2：多轮交叉反驳辩论（3+2R 回合）")
    parser.add_argument(
        "--phase", choices=["both", "collect", "analyze"], default="both",
        help="执行阶段（默认 both；analyze 纯离线可复跑）")
    # B2 总是多后端隔离产物：model_tag 必填，从 CLI 层杜绝旧默认误写
    parser.add_argument("--model-tag", required=True,
                        help="后端隔离标签（如 qwen4_loop/glm_5_3_flash）")
    parser.add_argument("--run-id", default="r1",
                        help="运行轮次（r1..r5 或冒烟 smoke24；默认 r1）")
    parser.add_argument("--subset-size", type=int, default=None,
                        help="分层抽样案例数（冒烟固定 24，须为 4 的正整数倍）")
    parser.add_argument("--rebuttal-rounds", type=int, default=2,
                        help="交叉反驳轮数 R（0..3，默认 2，每案 3+2R 调用）")
    parser.add_argument("--concurrency", type=int, default=1,
                        help="案例级并发上限（默认 1，适配本地单适配器）")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="单回合最大重试（默认 3）")
    parser.add_argument("--max-tokens", type=int, default=2048,
                        help="单回合完成 token 上限（默认 2048）")
    parser.add_argument("--ddb-dir", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    ddb_dir = Path(args.ddb_dir).resolve() if args.ddb_dir else None
    # 任何写盘前先解析并校验唯一产物路径（非法 tag/run/subset 在此 ValueError）
    paths = lib.resolve_experiment_paths(
        "multiround_debate", args.model_tag, args.run_id,
        args.subset_size, ddb_dir=ddb_dir,
    )

    full_pool = lib.build_case_pool()
    if args.subset_size is not None:
        cases = lib.select_stratified_subset(
            full_pool, size=args.subset_size, seed=lib.SEED)
    else:
        cases = full_pool
    n_pos = sum(1 for c in cases if c["polarity"] == "with_contradiction")
    print(
        f"案例池：{len(cases)} 例（正例 {n_pos} / 负例 {len(cases) - n_pos}），"
        f"R={args.rebuttal_rounds} 每案 {3 + 2 * args.rebuttal_rounds} 次调用"
    )
    print(
        f"产物路径：responses={lib.display_backend_relative(paths.responses_path)} "
        f"report={lib.display_backend_relative(paths.report_path)} "
        f"tag={paths.model_tag} run={paths.run_id}"
    )

    if args.phase in ("both", "collect"):
        # 配置检查前置：缺配置/外部 GLM env 错误立即抛出，不发起调用
        lib.load_experiment_config()
        asyncio.run(phase_collect(
            cases, args.concurrency, args.max_retries,
            paths=paths, rebuttal_rounds=args.rebuttal_rounds,
            max_tokens=args.max_tokens,
        ))

    report, violations = phase_analyze(
        paths, cases=cases, rebuttal_rounds=args.rebuttal_rounds,
        max_tokens=args.max_tokens,
    )
    # 父目录可能不存在；OSError 不吞，向上传播为失败（CC-43）
    paths.report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(paths.report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    node = report["llm_multiround_debate"]
    print(f"报告：{lib.display_backend_relative(paths.report_path)}")
    print(
        f"LLM-B2 [reject]    recall={node['reject']['recall']} "
        f"ci={node['reject']['recall_ci95']} fpr={node['reject']['fpr']} "
        f"ci={node['reject']['fpr_ci95']} acc={node['reject']['accuracy']}"
    )
    print(
        f"LLM-B2 [non-sup]   recall={node['non_support']['recall']} "
        f"fpr={node['non_support']['fpr']} acc={node['non_support']['accuracy']}"
    )
    print(
        f"Δ vs 法庭（reject 口径）：recall={report['deltas_vs_court_reject']['recall']} "
        f"fpr={report['deltas_vs_court_reject']['fpr']}；"
        f"parse_failures={report['parse_failures']} "
        f"call_failures={report['call_failures']} "
        f"role_failures={node['role_call_failures']} "
        f"corrupt_lines={len(report['corrupt_jsonl_lines'])}"
    )
    for v in violations:
        print(f"[红线违例] {v}")
    if not violations:
        print("结构红线全部满足（RL1/RL2/RL3/RL4）；结果无论方向均如实落盘。")
        return 0
    print("结论：结构红线违例，报告已落盘供人工复核。")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (lib.ConfigError, ValueError) as exc:
        # 配置缺失、外部 env 解析失败、非法 tag/run/R 等统一 exit 2；
        # 消息经脱敏出口，防止异常文本夹带真实 GLM key。
        print(f"参数/配置错误：{lib.sanitize_secret_text(str(exc))}", file=sys.stderr)
        sys.exit(2)
    except OSError as exc:
        # CC-43：报告写盘失败在真实 CLI 入口转 exit 2，脱敏单行、无
        # traceback；main() 内仍原样抛出 OSError 供 pytest.raises 锁定。
        print(f"文件写入失败：{lib.sanitize_secret_text(str(exc))}", file=sys.stderr)
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001 —— 其余异常脱敏打印后保留追溯
        print(f"运行异常：{lib.sanitize_secret_text(str(exc))}", file=sys.stderr)
        raise
