#!/usr/bin/env python3
"""
实验 B2（LLM 两轮交叉反驳多轮辩论）离线单测（CC-LLM-MB-20～27/36/37/43）。

测试纪律与实验 A/B0 同构（httpx.MockTransport 传输层 fake，禁 mock 业务逻辑）：
- CC-20：3+2R 回合规格序列、ID/角色/轮次顺序与非法 R 拒绝；
- CC-21：开场/反驳/裁判三类消息的盲评纪律、转录注入与 B0 prompt 复用；
- CC-22：回合 prompt 指纹稳定且随转录变化；
- CC-23～27：collect 顺序编排、调用计数、断点续跑与短路；
- CC-36/37/43：lenient 容错、汇总字段与写盘失败反测（Task 11 追加）。

运行：
    code$ python -m pytest \
        tests/test_llm_multiround_debate_experiment.py -q
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

_BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))
_SCRIPTS_DIR = _BACKEND_ROOT / "tests" / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import httpx  # noqa: E402
import pytest  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

import llm_experiment_lib as lib  # noqa: E402
import run_llm_debate_experiment as rld  # noqa: E402
import run_llm_multiround_debate_experiment as rmb  # noqa: E402


# ---------------------------------------------------------------------------
# 离线 HTTP 测试原语（与 B0 测试同构：仅替换传输层，不 mock 编排逻辑）
# ---------------------------------------------------------------------------

def _make_client(handler) -> AsyncOpenAI:
    """构建注入 MockTransport 的离线客户端（关闭 SDK 内建重试以便精确计数）。"""
    return AsyncOpenAI(
        base_url="http://mock.local/v1",
        api_key="mock-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _turn_router(judge_verdict: str = "support"):
    """
    按 system 提示词把请求路由到 B2 各回合固定回复的 Mock handler。

    Returns:
        (handler, seen)：seen 逐项记录 {system, user}，供转录顺序断言。
    """
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """按 system 常量识别回合角色，裁判返回合法裁决 JSON。"""
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        user = body["messages"][1]["content"]
        seen.append({"system": system, "user": user})
        if system == rld.JUDGE_SYSTEM:
            content = json.dumps(
                {"verdict": judge_verdict, "confidence": 0.8, "rationale": "m"},
                ensure_ascii=False,
            )
        elif system == rld.PROSECUTION_SYSTEM:
            content = "控方开场：证据存在疑点。"
        elif system == rld.SKEPTIC_SYSTEM:
            content = "辩方开场：证据整体一致。"
        elif system == rmb.PROSECUTION_REBUTTAL_SYSTEM:
            content = "控方反驳：针对辩方上一轮逐点指出矛盾。"
        else:
            content = "辩方反驳：针对控方上一轮逐点回应指控。"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-b2-mock",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen4-loop",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    return handler, seen


def _write_jsonl(path: Path, records: list[dict]) -> None:
    """把记录列表逐行写入 JSONL（测试构造续跑/审计场景用）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _fabricate_b2_records(verdict_for: dict[str, str],
                          rounds: int = 2,
                          model_tag: str = "glm_5_3_flash",
                          run_id: str = "r1") -> list[dict]:
    """
    构造全量案例的 B2 合法记录（每案 3+2R 条）。

    裁判按 verdict_for 给合法三档裁决；六个陈词回合给非空文本。
    指纹统一占位（analyze 只审计同 key 多指纹，不重算 prompt）。
    """
    specs = rmb.build_turn_specs(rounds)
    records: list[dict] = []
    for case in lib.build_case_pool():
        verdict = verdict_for[case["case_id"]]
        for index, spec in enumerate(specs):
            if spec.kind == "judge":
                raw = json.dumps(
                    {"verdict": verdict, "confidence": 0.9, "rationale": "r"},
                    ensure_ascii=False,
                )
                parse_ok = verdict in lib.VERDICT_ENUM
                parsed = verdict if parse_ok else None
                confidence = 0.9
                rationale = "r"
            else:
                raw = f"{spec.turn_id} 陈词文本"
                parse_ok = True
                parsed = None
                confidence = None
                rationale = None
            records.append({
                "key": f"{case['case_id']}#{spec.turn_id}",
                "case_id": case["case_id"],
                "turn_id": spec.turn_id,
                "turn_index": index,
                "role": spec.role,
                "kind": spec.kind,
                "rebuttal_rounds": rounds,
                "model": "qwen4-loop",
                "model_tag": model_tag,
                "run_id": run_id,
                "call_ok": True,
                "call_error": None,
                "raw_response": raw,
                "parsed_verdict": parsed,
                "confidence": confidence,
                "rationale": rationale,
                "parse_ok": parse_ok,
                "parse_error": None,
                "prompt_sha256": "0" * 64,
                "attempts": 1,
                "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                          "total_tokens": 18},
                "latency_seconds": 0.01,
                "timestamp": "2026-12-20T00:00:00",
            })
    return records



# ---------------------------------------------------------------------------
# CC-LLM-MB-20：turn 计数 / ID / 角色 / 轮次顺序
# ---------------------------------------------------------------------------

class TestB2TurnSpecs:
    """CC-LLM-MB-20：turn 计数/ID/角色/轮次顺序。"""

    @pytest.mark.parametrize("R,expected_n", [(0, 3), (1, 5), (2, 7), (3, 9)])
    def test_cc_mb_20_spec_sequence(self, R, expected_n):
        """R=0/1/2/3 分别对应 3/5/7/9 个严格有序回合，ID 与角色合法。"""
        specs = rmb.build_turn_specs(R)
        assert len(specs) == expected_n
        ids = [s.turn_id for s in specs]
        assert ids[0] == "prosecution_open" and ids[1] == "skeptic_open"
        assert ids[-1] == "judge"
        for r in range(1, R + 1):
            assert f"prosecution_rebut_{r}" in ids
            assert f"skeptic_rebut_{r}" in ids
        # 每个 spec 字段完整且不可变
        for s in specs:
            assert s.role in ("prosecution", "skeptic", "judge")
            assert s.kind in ("opening", "rebuttal", "judge")
            assert isinstance(s.round_index, int)

    def test_cc_mb_20_invalid_rounds(self):
        """非法 R（负数/超上限/字符串/None/布尔）必须被拒绝，禁止静默截断。"""
        for bad in (-1, 4, "2", None, True, False):
            with pytest.raises((ValueError, TypeError)):
                rmb.build_turn_specs(bad)

    def test_cc_mb_20_rebuttal_target_chain(self):
        """反驳回合的 target_turn_id 必须指向上一轮对方发言（转录依赖链）。"""
        specs = {s.turn_id: s for s in rmb.build_turn_specs(2)}
        assert specs["prosecution_rebut_1"].target_turn_id == "skeptic_open"
        assert specs["skeptic_rebut_1"].target_turn_id == "prosecution_rebut_1"
        assert specs["prosecution_rebut_2"].target_turn_id == "skeptic_rebut_1"
        assert specs["skeptic_rebut_2"].target_turn_id == "prosecution_rebut_2"
        assert specs["judge"].target_turn_id is None


# ---------------------------------------------------------------------------
# CC-LLM-MB-21/22：转录渲染、消息内容与指纹稳定性
# ---------------------------------------------------------------------------

class TestB2Messages:
    """CC-LLM-MB-21/22：转录渲染、消息内容与指纹稳定性。"""

    def _case(self):
        """取案例池首个真实案例（DDB-L1 正例）作为纯函数输入。"""
        return lib.build_case_pool()[0]

    def test_cc_mb_21_open_messages_have_no_transcript(self):
        """开场消息复用 B0 system，user 仅证据块且不含转录段。"""
        spec_p, spec_s = rmb.build_turn_specs(2)[0], rmb.build_turn_specs(2)[1]
        mp = rmb.build_multiround_messages(spec_p, self._case(), "")
        assert mp[0]["content"] == rld.PROSECUTION_SYSTEM
        assert "证据池" in mp[1]["content"] and "转录" not in mp[1]["content"]
        ms = rmb.build_multiround_messages(spec_s, self._case(), "")
        assert ms[0]["content"] == rld.SKEPTIC_SYSTEM

    def test_cc_mb_21_rebuttal_contains_opponent_last_text(self):
        """控方反驳消息必须携带完整转录（含辩方开场原文）与逐点反驳指令。"""
        specs = rmb.build_turn_specs(2)
        transcript = "【控方·开场】\n控方开场论点-A\n\n【辩方·开场】\n辩方开场论点-B"
        msg = rmb.build_multiround_messages(specs[2], self._case(), transcript)
        assert msg[0]["content"] == rmb.PROSECUTION_REBUTTAL_SYSTEM
        assert "辩方开场论点-B" in msg[1]["content"]
        assert "逐点反驳" in msg[1]["content"]

    def test_cc_mb_21_judge_uses_b0_system_and_full_transcript(self):
        """裁判消息 system 与 B0 JUDGE_SYSTEM 逐字一致，user 含全部转录与 JSON 指令。"""
        specs = rmb.build_turn_specs(2)
        full = "\n\n".join(f"陈词-{i}" for i in range(6))
        msg = rmb.build_multiround_messages(specs[-1], self._case(), full)
        assert msg[0]["content"] == rld.JUDGE_SYSTEM  # 裁判 prompt 逐字不变
        for i in range(6):
            assert f"陈词-{i}" in msg[1]["content"]
        assert "裁决 JSON" in msg[1]["content"]

    def test_cc_mb_22_fingerprint_stable_and_grows(self):
        """同输入指纹稳定（64 位 sha256）；转录变化后指纹必须变化（防混池）。"""
        case = self._case()
        specs = rmb.build_turn_specs(2)
        fp1 = rmb.turn_fingerprint(specs[2], case, "转录X")
        fp2 = rmb.turn_fingerprint(specs[2], case, "转录X")
        assert fp1 == fp2 and len(fp1) == 64
        fp3 = rmb.turn_fingerprint(specs[2], case, "转录Y-更多内容")
        assert fp3 != fp1

    def test_transcript_render_order_and_skip_missing_judge(self):
        """build_transcript 按 spec 顺序渲染陈词，裁判不入转录，缺失回合跳过。"""
        specs = rmb.build_turn_specs(1)
        records_by_turn = {
            "prosecution_open": {"raw_response": "控开"},
            # skeptic_open 缺失 → 跳过
            "prosecution_rebut_1": {"raw_response": "控反1"},
            "skeptic_rebut_1": {"raw_response": "辩反1"},
            "judge": {"raw_response": '{"verdict":"support"}'},
        }
        text = rmb.build_transcript(specs, records_by_turn)
        assert text.index("控开") < text.index("控反1") < text.index("辩反1")
        assert "裁判" not in text
        assert "skeptic" not in text


# ---------------------------------------------------------------------------
# CC-LLM-MB-23/24/25：phase_collect 顺序编排、计量、续跑与失败短路
# ---------------------------------------------------------------------------

class TestB2Collect:
    """B2 采集编排离线端到端（MockTransport，真实编排代码）。"""

    def _paths(self, tmp_path: Path, run_id: str = "r1", subset=None):
        """构造 tmp 隔离的 B2 路径矩阵（B2 不允许无 tag 旧默认模式）。"""
        return lib.resolve_experiment_paths(
            "multiround_debate", "qwen4_loop", run_id=run_id,
            subset_size=subset, ddb_dir=tmp_path,
        )

    def test_cc_mb_23_seven_calls_schema_and_order(self, tmp_path):
        """CC-23：R=2 每案严格 7 次调用；key/turn/计量字段齐备；
        裁判收到按序累积的六段转录。"""
        cases = lib.build_case_pool()[:2]
        paths = self._paths(tmp_path)
        handler, seen = _turn_router("support")
        client = _make_client(handler)
        stats = asyncio.run(
            rmb.phase_collect(
                cases, 1, 3, client=client, model="qwen4-loop",
                paths=paths, rebuttal_rounds=2,
            )
        )
        asyncio.run(client.close())
        # 2 案 × (3+2×2)=7 调用
        assert stats.n_calls == 14
        records = [json.loads(line)
                    for line in paths.responses_path.read_text(encoding="utf-8").splitlines()]
        assert len(records) == 14
        expected_ids = [s.turn_id for s in rmb.build_turn_specs(2)]
        for case in cases:
            case_recs = [r for r in records if r["case_id"] == case["case_id"]]
            assert [r["turn_id"] for r in case_recs] == expected_ids
            assert [r["turn_index"] for r in case_recs] == list(range(7))
            for r in case_recs:
                assert r["key"] == f"{case['case_id']}#{r['turn_id']}"
                assert r["rebuttal_rounds"] == 2
                assert r["model_tag"] == "qwen4_loop"
                assert r["run_id"] == "r1"
                assert r["attempts"] >= 1
                assert isinstance(r["latency_seconds"], float)
                assert r["usage"]["total_tokens"] == 18
                assert r["call_ok"] is True
            judge_rec = case_recs[-1]
            assert judge_rec["role"] == "judge" and judge_rec["kind"] == "judge"
            assert judge_rec["parsed_verdict"] == "support"
            assert judge_rec["parse_ok"] is True
        # 裁判请求的 user 内容必须按回合顺序包含六个转录标题
        judge_users = [m["user"] for m in seen if m["system"] == rld.JUDGE_SYSTEM]
        assert len(judge_users) == 2
        headers = [
            "【控方·开场】", "【辩方·开场】",
            "【控方·第1轮反驳】", "【辩方·第1轮反驳】",
            "【控方·第2轮反驳】", "【辩方·第2轮反驳】",
        ]
        for user in judge_users:
            positions = [user.index(h) for h in headers]
            assert positions == sorted(positions)

    def test_cc_mb_24_resume_skips_completed_run(self, tmp_path):
        """CC-24a：完整 R=2 run 后再跑，全部 7 回合按 key+指纹跳过，零调用。"""
        cases = lib.build_case_pool()[:1]
        paths = self._paths(tmp_path)
        handler, _ = _turn_router()
        client = _make_client(handler)
        stats1 = asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        assert stats1.n_calls == 7
        stats2 = asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        asyncio.run(client.close())
        assert stats2.n_calls == 0

    def test_cc_mb_24_tampered_turn_cascades_to_dependents(self, tmp_path):
        """CC-24b：篡改辩方开场指纹 → 该回合及其后全部依赖回合（5 个后续
        回合 + 自身共 6 次调用）重调；控方开场指纹未变仍跳过。"""
        cases = lib.build_case_pool()[:1]
        paths = self._paths(tmp_path)
        handler, _ = _turn_router()
        client = _make_client(handler)
        asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        records = [json.loads(line)
                   for line in paths.responses_path.read_text(encoding="utf-8").splitlines()]
        target_key = f"{cases[0]['case_id']}#skeptic_open"
        for r in records:
            if r["key"] == target_key:
                r["prompt_sha256"] = "f" * 64
        _write_jsonl(paths.responses_path, records)
        stats = asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        asyncio.run(client.close())
        # skeptic_open + 控反1/辩反1/控反2/辩反2 + judge = 6；prosecution_open 跳过
        assert stats.n_calls == 6

    def test_cc_mb_24_judge_parse_failure_recollects_only_judge(self, tmp_path):
        """CC-24c：裁判 parse_ok=False 续跑仅补 judge（六个陈词指纹均仍匹配）。"""
        cases = lib.build_case_pool()[:1]
        paths = self._paths(tmp_path)
        handler, _ = _turn_router()
        client = _make_client(handler)
        asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        records = [json.loads(line)
                   for line in paths.responses_path.read_text(encoding="utf-8").splitlines()]
        for r in records:
            if r["turn_id"] == "judge":
                r.update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        _write_jsonl(paths.responses_path, records)
        stats = asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=2))
        asyncio.run(client.close())
        assert stats.n_calls == 1

    def test_cc_mb_25_statement_failure_short_circuits(self, tmp_path):
        """CC-25：控方第 2 轮反驳持续 500（1 首调+1 重试）→ 短路，
        辩方第 2 轮与 judge 均不调用；落盘止于失败回合，analyze 记 RL1。"""
        cases = lib.build_case_pool()[:1]
        paths = self._paths(tmp_path)

        def handler(request: httpx.Request) -> httpx.Response:
            """识别控方第 2 轮反驳（其 user 转录已含第 1 轮反驳标题）并恒 500。"""
            body = json.loads(request.content)
            system = body["messages"][0]["content"]
            user = body["messages"][1]["content"]
            if (system == rmb.PROSECUTION_REBUTTAL_SYSTEM
                    and "【控方·第1轮反驳】" in user):
                return httpx.Response(500, json={"error": "simulated-down"})
            return _turn_router()[0](request)

        client = _make_client(handler)
        stats = asyncio.run(
            rmb.phase_collect(
                cases, 1, 1, client=client, model="qwen4-loop",
                paths=paths, rebuttal_rounds=2,
            )
        )
        asyncio.run(client.close())
        # 成功 4 回合（两开场+第1轮两反驳）+ 失败回合 2 次 HTTP 尝试
        assert stats.n_calls == 6
        records = [json.loads(line)
                   for line in paths.responses_path.read_text(encoding="utf-8").splitlines()]
        turn_ids = [r["turn_id"] for r in records]
        assert "skeptic_rebut_2" not in turn_ids
        assert "judge" not in turn_ids
        failed = next(r for r in records if r["turn_id"] == "prosecution_rebut_2")
        assert failed["call_ok"] is False
        # analyze：缺 judge → 1 例 call_failure + RL1
        report, violations = rmb.phase_analyze(paths, cases=cases, rebuttal_rounds=2)
        assert report["call_failures"] == 1
        assert any(v.startswith("RL1 违例") for v in violations)

    def test_cc_mb_23b_r0_three_calls(self, tmp_path):
        """R=0 退化为 3 回合（两开场+裁判），但仍走 B2 隔离文件命名空间。"""
        cases = lib.build_case_pool()[:1]
        paths = self._paths(tmp_path, run_id="r0check")
        handler, _ = _turn_router()
        client = _make_client(handler)
        stats = asyncio.run(
            rmb.phase_collect(cases, 1, 3, client=client, model="qwen4-loop",
                              paths=paths, rebuttal_rounds=0))
        asyncio.run(client.close())
        assert stats.n_calls == 3
        records = [json.loads(line)
                   for line in paths.responses_path.read_text(encoding="utf-8").splitlines()]
        assert [r["turn_id"] for r in records] == [
            "prosecution_open", "skeptic_open", "judge"]


# ---------------------------------------------------------------------------
# CC-LLM-MB-26/27/37/43：phase_analyze 报告 schema、红线、隔离与写盘失败
# ---------------------------------------------------------------------------

class TestB2Analyze:
    """B2 离线分析口径、红线反测、文件隔离与异常传播。"""

    def _paths(self, tmp_path: Path, run_id: str = "r1", subset_size=None):
        """构造 tmp 隔离 B2 路径。"""
        return lib.resolve_experiment_paths(
            "multiround_debate", "glm_5_3_flash", run_id=run_id,
            subset_size=subset_size, ddb_dir=tmp_path,
        )

    def _perfect_verdict_for(self) -> dict[str, str]:
        """完美裁决映射：正例 reject、负例 support（两口径全对）。"""
        return {
            c["case_id"]: "reject" if c["polarity"] == "with_contradiction" else "support"
            for c in lib.build_case_pool()
        }

    def test_cc_mb_26_perfect_report_schema_and_metrics(self, tmp_path):
        """CC-26：完美裁决下指标全对、零违例；protocol.calls_per_case=7；
        主节点 llm_multiround_debate 含 turn/role 失败计数与全部审计字段。"""
        paths = self._paths(tmp_path)
        records = _fabricate_b2_records(self._perfect_verdict_for())
        _write_jsonl(paths.responses_path, records)
        report, violations = rmb.phase_analyze(paths)
        assert violations == []
        assert report["calls_per_case"] == 7
        assert report["protocol"] == {
            "name": "multi_round_rebuttal_debate",
            "opening_statements": 2,
            "rebuttal_rounds": 2,
            "calls_per_case": 7,
        }
        assert report["pool_composition"] == {"n_positive": 60, "n_negative": 148}
        node = report["llm_multiround_debate"]
        assert node["reject"]["recall"] == 1.0 and node["reject"]["fpr"] == 0.0
        assert node["non_support"]["recall"] == 1.0
        assert set(node["turn_call_failures"].keys()) == {
            s.turn_id for s in rmb.build_turn_specs(2)}
        assert set(node["role_call_failures"].keys()) == {
            "prosecution", "skeptic", "judge"}
        # 多后端留痕与调用审计字段
        assert report["model_tag"] == "glm_5_3_flash"
        assert report["run_id"] == "r1"
        assert report["subset"] is None
        assert report["corrupt_jsonl_lines"] == []
        assert report["usage_totals"]["total_tokens"] == 208 * 7 * 18
        assert report["latency_seconds_total"] > 0
        assert report["collect_window"]["n_timestamps"] == 208 * 7
        assert report["report_path"].endswith(paths.report_path.name)
        for key in (
            "experiment", "model", "models_present", "temperature", "seed",
            "max_tokens", "prediction_mapping", "frozen_court_reference",
            "deltas_vs_court_reject", "sensitivity_exclude_unparsed",
            "parse_failures", "call_failures", "red_line_violations",
            "generated_at", "responses_path",
        ):
            assert key in report

    def test_cc_mb_27_missing_judge_rl1(self, tmp_path):
        """CC-27a：删除一案 judge 记录 → RL1 且 call_failures=1。"""
        paths = self._paths(tmp_path)
        records = _fabricate_b2_records(self._perfect_verdict_for())
        first_case = lib.build_case_pool()[0]["case_id"]
        records = [r for r in records if r["key"] != f"{first_case}#judge"]
        _write_jsonl(paths.responses_path, records)
        report, violations = rmb.phase_analyze(paths)
        assert report["call_failures"] == 1
        assert any(v.startswith("RL1 违例") for v in violations)

    def test_cc_mb_27_illegal_verdict_rl2(self, tmp_path):
        """CC-27b：judge 的 parsed_verdict 与 raw 重解析不一致 → RL2。"""
        paths = self._paths(tmp_path)
        records = _fabricate_b2_records(self._perfect_verdict_for())
        # 选一个负例 judge（raw 合法为 support），把解析值篡改为非法枚举
        target = next(
            r for r in records
            if r["turn_id"] == "judge" and r["parsed_verdict"] == "support"
        )
        target["parsed_verdict"] = "banana"
        _write_jsonl(paths.responses_path, records)
        report, violations = rmb.phase_analyze(paths)
        assert report["parse_failures"] == 1
        assert any(v.startswith("RL2 违例") for v in violations)

    def test_cc_mb_27_mixed_model_and_fingerprint_drift(self, tmp_path):
        """CC-27c：模型混用与同 key 多指纹必须分别产生违例。"""
        paths = self._paths(tmp_path)
        records = _fabricate_b2_records(self._perfect_verdict_for())
        records[10]["model"] = "other-model"
        # 复制一条 judge 记录并给不同指纹，制造同 key 多指纹
        dup = dict(records[-1])
        dup["prompt_sha256"] = "d" * 64
        records.append(dup)
        _write_jsonl(paths.responses_path, records)
        _, violations = rmb.phase_analyze(paths)
        assert any("模型混用" in v for v in violations)
        assert any("prompt 指纹漂移" in v for v in violations)

    def test_cc_mb_27_r0_report_three_calls(self, tmp_path):
        """CC-27d：R=0 分析报告 calls_per_case=3，turn 失败计数仅三键。"""
        paths = self._paths(tmp_path, run_id="r0ana")
        records = _fabricate_b2_records(
            self._perfect_verdict_for(), rounds=0, run_id="r0ana")
        _write_jsonl(paths.responses_path, records)
        report, violations = rmb.phase_analyze(paths, rebuttal_rounds=0)
        assert report["calls_per_case"] == 3
        assert report["protocol"]["calls_per_case"] == 3
        assert report["protocol"]["rebuttal_rounds"] == 0
        assert set(report["llm_multiround_debate"]["turn_call_failures"].keys()) == {
            "prosecution_open", "skeptic_open", "judge"}
        assert violations == []

    def test_cc_mb_36_corrupt_line_rl4(self, tmp_path):
        """CC-36（B2）：坏 JSONL 行被跳过、登记审计并触发 RL4。"""
        paths = self._paths(tmp_path)
        records = _fabricate_b2_records(self._perfect_verdict_for())
        _write_jsonl(paths.responses_path, records)
        with open(paths.responses_path, "a", encoding="utf-8") as f:
            f.write("{broken-b2-line\n")
        report, violations = rmb.phase_analyze(paths)
        assert len(report["corrupt_jsonl_lines"]) == 1
        assert any(v.startswith("RL4 违例") for v in violations)

    def test_cc_mb_37_run_file_isolation(self, tmp_path):
        """CC-37：同 tag 的全量 r1 文件与 subset smoke24 文件物理独立；
        analyze 只读显式 paths 指向文件，不跨 run 串读。"""
        paths_r1 = self._paths(tmp_path, run_id="r1")
        paths_smoke = self._paths(tmp_path, run_id="smoke24", subset_size=24)
        # r1 写入 2 个真实案例的完整记录（文件本身是全量命名，内容可只含 2 案）
        two_cases = lib.build_case_pool()[:2]
        two_ids = {c["case_id"] for c in two_cases}
        all_support = {c["case_id"]: "support" for c in lib.build_case_pool()}
        records = _fabricate_b2_records(all_support)
        records = [r for r in records if r["case_id"] in two_ids]
        _write_jsonl(paths_r1.responses_path, records)
        # r1 分析显式限定这 2 案：零失败，证明读的是 r1 文件
        report_r1, _ = rmb.phase_analyze(paths_r1, cases=two_cases)
        assert report_r1["call_failures"] == 0
        # smoke24 文件不存在：分析 24 案全部缺 judge → 24 个调用失败，
        # 证明不会回退去读 r1 文件
        subset = lib.select_stratified_subset(lib.build_case_pool(), 24, 42)
        report_smoke, _ = rmb.phase_analyze(paths_smoke, cases=subset)
        assert report_smoke["call_failures"] == 24
        assert paths_r1.responses_path != paths_smoke.responses_path

    def test_cc_mb_43_write_failure_propagates(self, tmp_path):
        """CC-43（B2）：报告路径被目录占位导致 OSError 时 main 必须穿透。"""
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        paths = lib.resolve_experiment_paths(
            "multiround_debate", "glm_5_3_flash", run_id="smoke24",
            subset_size=24, ddb_dir=ddb,
        )
        paths.report_path.mkdir()  # 预建同名目录，open(...,"w") 必失败
        with pytest.raises(OSError):
            rmb.main([
                "--phase", "analyze", "--model-tag", "glm_5_3_flash",
                "--run-id", "smoke24", "--subset-size", "24",
                "--ddb-dir", str(ddb),
            ])

    def test_cc_mb_27_cli_analyze_empty_subset_exit1_writes_report(self, tmp_path):
        """CC-27（设计 §6.2 原始要求）：经 main(argv) 跑 analyze 空 subset：
        不触网，24 案全部缺 judge → RL1 → 退出码 1，报告仍写到隔离路径。"""
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        rc = rmb.main([
            "--phase", "analyze",
            "--model-tag", "t",
            "--run-id", "smoke24",
            "--subset-size", "24",
            "--ddb-dir", str(ddb),
        ])
        assert rc == 1
        report_path = (
            ddb / "llm_multiround_debate_report__t__smoke24.json")
        assert report_path.exists()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["subset"]["size"] == 24
        assert report["calls_per_case"] == 7
        assert report["call_failures"] == 24
        assert any(v.startswith("RL1 违例")
                   for v in report["red_line_violations"])

    def test_cli_requires_model_tag(self, tmp_path):
        """B2 不允许旧默认模式：缺 --model-tag 时 argparse 以 exit 2 拒绝。"""
        with pytest.raises(SystemExit) as exc:
            rmb.main(["--phase", "analyze", "--ddb-dir", str(tmp_path)])
        assert exc.value.code == 2
