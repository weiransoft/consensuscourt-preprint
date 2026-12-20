#!/usr/bin/env python3
"""
实验 B（LLM-debate 头对头）离线单测（v0.4.17）。

测试纪律与实验 A 同构（httpx.MockTransport 传输层 fake，禁 mock 业务逻辑）：
- prompt 构建锁：三角色消息不含真值/评分/metadata 泄漏，judge 必含双方陈词；
- 三次调用编排顺序锁：控 → 辩 → 裁；控辩失败时跳过裁判（不伪造陈词）；
- 口径锁：裁判裁决 → 两口径映射与主对比逐字一致；
- 红线反测：缺案/非法裁决/法庭漂移必被抓；
- 断点续跑：按调用粒度（case_id#role）去重。

运行：
    backend$ ../.venv-bio/bin/python -m pytest tests/test_llm_debate_experiment.py -q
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
import run_llm_arbiter_experiment as rla  # noqa: E402


# ---------------------------------------------------------------------------
# 公共工具
# ---------------------------------------------------------------------------

def _make_client(handler) -> AsyncOpenAI:
    """构建注入 MockTransport 的离线客户端（禁 SDK 内建重试以便精确计数）。"""
    return AsyncOpenAI(
        base_url="http://mock.local/v1",
        api_key="mock-key",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _role_router(replies: dict[str, str]):
    """
    构造按 system 提示词路由的 MockTransport handler（离线端到端原语）。

    Args:
        replies: {"prosecution": 文本, "skeptic": 文本, "judge": 文本}

    Returns:
        (handler 函数, 调用内容记录列表)
    """
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """按请求 system 内容路由到对应角色的固定回复。"""
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        seen.append({"system_head": system[:20], "user_head": body["messages"][1]["content"][:20]})
        if system == rld.PROSECUTION_SYSTEM:
            content = replies["prosecution"]
        elif system == rld.SKEPTIC_SYSTEM:
            content = replies["skeptic"]
        else:
            content = replies["judge"]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": "qwen-flash",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content},
                     "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    return handler, seen


def _write_records(path: Path, records: list[dict]) -> None:
    """按 JSONL 逐行写入记录列表。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _fabricate_records(verdict_for: dict[str, str]) -> list[dict]:
    """伪造全量三角色响应记录（裁判裁决按案例映射，控辩陈词为占位文本）。"""
    records = []
    for case in rld.build_case_pool():
        verdict = verdict_for[case["case_id"]]
        for role in rld.ROLES:
            if role == "judge":
                raw = json.dumps(
                    {"verdict": verdict, "confidence": 0.9, "rationale": "r"},
                    ensure_ascii=False,
                )
                parse_ok = verdict in lib.VERDICT_ENUM
                parsed = verdict if parse_ok else None
            else:
                raw = f"{role} 陈词文本"
                parse_ok = True
                parsed = None
            records.append(
                {
                    "key": f"{case['case_id']}#{role}",
                    "case_id": case["case_id"],
                    "role": role,
                    "model": "qwen-flash",
                    "call_ok": True,
                    "call_error": None,
                    "raw_response": raw,
                    "parsed_verdict": parsed,
                    "confidence": 0.9 if role == "judge" else None,
                    "rationale": "r" if role == "judge" else None,
                    "parse_ok": parse_ok,
                    "parse_error": None,
                    "prompt_sha256": "0" * 64,
                    "timestamp": "2026-09-21T00:00:00",
                }
            )
    return records


# ---------------------------------------------------------------------------
# 1. prompt 构建锁
# ---------------------------------------------------------------------------

class TestPromptLock:
    """三角色消息的盲评纪律与编排锁。"""

    def test_debater_messages_no_truth_leak(self):
        """控辩消息必含议题+证据池，严禁真值/评分/metadata 泄漏。"""
        case = rld.build_case_pool()[0]
        for role in ("prosecution", "skeptic"):
            msgs = rld.build_messages(role, case, {})
            assert len(msgs) == 2
            joined = msgs[0]["content"] + msgs[1]["content"]
            assert case["topic"] in joined
            for forbidden in (
                "with_contradiction", "no_contradiction", "ground_truth",
                "overall_score", "metadata", "timestamp", "reference_ids",
            ):
                assert forbidden not in joined, f"{role} 泄漏: {forbidden}"

    def test_judge_message_contains_both_statements(self):
        """裁判消息必须包含证据池与控辩双方陈词，输出 schema 与实验 A 一致。"""
        case = rld.build_case_pool()[0]
        msgs = rld.build_messages(
            "judge", case,
            {"prosecution": "控方陈词XYZ", "skeptic": "辩方陈词ABC"},
        )
        joined = msgs[0]["content"] + msgs[1]["content"]
        assert case["topic"] in joined
        assert "控方陈词XYZ" in joined
        assert "辩方陈词ABC" in joined
        # 裁决枚举与实验 A 的 prompt schema 逐字一致（头对头公平性）
        assert "support|conditional|reject" in msgs[0]["content"]
        assert "support|conditional|reject" in rla.SYSTEM_PROMPT

    def test_role_order_locked(self):
        """每案角色编排恒为 控 → 辩 → 裁。"""
        assert rld.ROLES == ("prosecution", "skeptic", "judge")


# ---------------------------------------------------------------------------
# 2. collect 离线端到端（MockTransport）
# ---------------------------------------------------------------------------

class TestCollectOffline:
    """phase_collect 离线端到端与断点续跑。"""

    def test_three_calls_per_case_and_record_shape(self, tmp_path, monkeypatch):
        """全量首跑：每案恰 3 次调用、每调用一条记录、裁决记录正确。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        handler, seen = _role_router(
            {
                "prosecution": "存在矛盾，提案不成立。",
                "skeptic": "证据一致，提案成立。",
                "judge": '{"verdict":"reject","confidence":0.8,"rationale":"m"}',
            }
        )
        client = _make_client(handler)
        cases = rld.build_case_pool()
        stats = asyncio.run(
            rld.phase_collect(cases, concurrency=4, max_retries=3,
                              client=client, model="qwen-flash")
        )
        assert stats.n_calls == 3 * len(cases)
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        assert len(records) == 3 * len(cases)
        # 每案三角色记录齐全，裁判裁决已解析
        by_key = {r["key"]: r for r in records}
        first = cases[0]["case_id"]
        for role in rld.ROLES:
            assert f"{first}#{role}" in by_key
        assert by_key[f"{first}#judge"]["parsed_verdict"] == "reject"
        assert by_key[f"{first}#prosecution"]["parse_ok"] is True

    def test_resume_skips_completed_calls(self, tmp_path, monkeypatch):
        """断点续跑：已有成功响应的调用跳过，仅补缺失调用。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        handler, _ = _role_router(
            {
                "prosecution": "p", "skeptic": "s",
                "judge": '{"verdict":"support","confidence":0.5,"rationale":"m"}',
            }
        )
        client = _make_client(handler)
        cases = rld.build_case_pool()
        asyncio.run(rld.phase_collect(cases, 4, 3, client=client, model="qwen-flash"))
        # 删除最后一个案的 judge 记录后重跑：只补 1 次调用
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        last_judge = f"{cases[-1]['case_id']}#judge"
        kept = [r for r in records if r["key"] != last_judge]
        _write_records(resp_path, kept)
        stats2 = asyncio.run(
            rld.phase_collect(cases, 4, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def test_debater_failure_skips_judge(self, tmp_path, monkeypatch):
        """控方持续失败 → 短路返回、不调用裁判（不伪造陈词）；
        analyze 侧把缺失的裁判响应按案级 call_failure 诚实计数（RL1）。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        case = rld.build_case_pool()[:1]

        def failing_handler(request: httpx.Request) -> httpx.Response:
            """控方请求恒 500，其余角色正常（验证短路逻辑）。"""
            body = json.loads(request.content)
            if body["messages"][0]["content"] == rld.PROSECUTION_SYSTEM:
                return httpx.Response(500, json={"error": "down"})
            return httpx.Response(
                200,
                json={
                    "id": "x", "object": "chat.completion", "created": 0,
                    "model": "qwen-flash",
                    "choices": [{"index": 0, "message": {"role": "assistant",
                                 "content": '{"verdict":"support","confidence":0.5,"rationale":"m"}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                },
            )

        client = _make_client(failing_handler)
        stats = asyncio.run(
            rld.phase_collect(case, 1, 1, client=client, model="qwen-flash")
        )
        # 控方 1 首调 + 1 重试 = 2 次 HTTP 调用；短路后辩方与裁判均未被调用；
        # 落盘记录按 run_role 粒度（重试共享一条最终失败记录）
        assert stats.n_calls == 2
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        assert [r["role"] for r in records] == ["prosecution"]
        assert records[0]["call_ok"] is False
        # analyze：全部 208 案缺失裁判 → 案级 call_failure（RL1 违例载体）
        report, violations = rld.phase_analyze()
        assert report["call_failures"] == 208
        assert any(v.startswith("RL1 违例") for v in violations)

    def test_no_client_model_pair_required(self, tmp_path):
        """注入 client 而缺 model 必须显式失败（留痕一致性）。"""
        client = _make_client(lambda request: httpx.Response(200, json={}))
        with pytest.raises(ValueError):
            asyncio.run(rld.phase_collect([], 1, 1, client=client, model=None))


# ---------------------------------------------------------------------------
# 2b. 断点续跑一致性判据 + analyze 一致性审计（架构师审查修复项回归锁）
# ---------------------------------------------------------------------------

class TestResumeAndAuditConsistency:
    """续跑跳过判据（model/指纹/parse_ok）与 analyze 一致性审计。"""

    def test_resume_rejects_model_mismatch(self, tmp_path, monkeypatch):
        """已有响应但 model 不一致 → 该调用必须重调（严禁新旧模型混池）。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        handler, _ = _role_router(
            {
                "prosecution": "存在矛盾，提案不成立。",
                "skeptic": "证据一致，提案成立。",
                "judge": '{"verdict":"support","confidence":0.5,"rationale":"m"}',
            }
        )
        client = _make_client(handler)
        case = rld.build_case_pool()[:1]
        asyncio.run(rld.phase_collect(case, 1, 3, client=client, model="qwen-flash"))
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        # 仅篡改控方记录的 model：控方重调；辩方指纹仍匹配跳过；
        # 裁判指纹依赖控辩陈词（陈词内容未变）仍匹配跳过 → 恰 1 次重调
        records[0]["model"] = "other-model"
        _write_records(resp_path, records)
        stats2 = asyncio.run(
            rld.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def test_resume_recollects_judge_parse_failure(self, tmp_path, monkeypatch):
        """裁判解析失败案在续跑时补调（parse_ok 判据）。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        handler, _ = _role_router(
            {
                "prosecution": "p", "skeptic": "s",
                "judge": '{"verdict":"support","confidence":0.5,"rationale":"m"}',
            }
        )
        client = _make_client(handler)
        case = rld.build_case_pool()[:1]
        asyncio.run(rld.phase_collect(case, 1, 3, client=client, model="qwen-flash"))
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        for r in records:
            if r["role"] == "judge":
                r.update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        _write_records(resp_path, records)
        stats2 = asyncio.run(
            rld.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def _full_records(self) -> list[dict]:
        """构造全量三角色记录（正类 judge reject / 负类 judge support）。"""
        verdict_for = {
            c["case_id"]: "reject" if c["polarity"] == "with_contradiction" else "support"
            for c in rld.build_case_pool()
        }
        return _fabricate_records(verdict_for)

    def test_mixed_model_violation(self, tmp_path, monkeypatch):
        """反测：响应池混入其它 model 记录必须触发一致性违例。"""
        records = self._full_records()
        records[5]["model"] = "other-model"
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        report, violations = rld.phase_analyze()
        assert any("模型混用" in v for v in violations)
        assert report["models_present"] == ["other-model", "qwen-flash"]

    def test_fingerprint_drift_violation(self, tmp_path, monkeypatch):
        """反测：同 key 存在多指纹（prompt 中途变更）必须触发违例。"""
        records = self._full_records()
        dup = dict(records[0])
        dup["prompt_sha256"] = "d" * 64
        records.append(dup)
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        _, violations = rld.phase_analyze()
        assert any("prompt 指纹漂移" in v for v in violations)

    def test_tampered_verdict_vs_raw_caught(self, tmp_path, monkeypatch):
        """反测：裁判 parsed_verdict 与 raw_response 重解析不一致必被 RL2 抓住。"""
        records = self._full_records()
        target = next(r for r in records if r["role"] == "judge")
        assert json.loads(target["raw_response"])["verdict"] == "reject"
        target["parsed_verdict"] = "support"
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        report, violations = rld.phase_analyze()
        assert any(v.startswith("RL2 违例") for v in violations)
        assert report["parse_failures"] == 1

    def test_sensitivity_exclude_unparsed_field(self, tmp_path, monkeypatch):
        """敏感性分析字段：剔除解析失败案后的干净子集指标必须存在。"""
        records = self._full_records()
        for r in records:
            if r["role"] == "judge" and r["case_id"] == rld.build_case_pool()[0]["case_id"]:
                r.update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        report, _ = rld.phase_analyze()
        sens = report["sensitivity_exclude_unparsed"]
        assert sens["n_cases"] == 207
        for rate_key in ("reject", "non_support"):
            assert {"recall", "fpr", "accuracy", "precision"} <= set(sens[rate_key])


# ---------------------------------------------------------------------------
# 3. analyze 口径与红线反测
# ---------------------------------------------------------------------------

class TestAnalyze:
    """phase_analyze 已知矩阵与红线行为。"""

    def _run(self, tmp_path, records, monkeypatch):
        """注入伪造响应并运行 analyze。"""
        resp_path = tmp_path / "llm_debate_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rld, "_RESPONSES_PATH", resp_path)
        return rld.phase_analyze()

    def test_perfect_verdicts(self, tmp_path, monkeypatch):
        """正类全 reject / 负类全 support → 两口径 recall=1.0/fpr=0.0，零违例。"""
        verdict_for = {
            c["case_id"]: "reject" if c["polarity"] == "with_contradiction" else "support"
            for c in rld.build_case_pool()
        }
        report, violations = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        assert violations == []
        m = report["llm_debate"]
        assert m["reject"]["recall"] == 1.0 and m["reject"]["fpr"] == 0.0
        assert m["non_support"]["recall"] == 1.0 and m["non_support"]["fpr"] == 0.0
        assert report["pool_composition"] == {"n_positive": 60, "n_negative": 148}
        assert report["calls_per_case"] == 3

    def test_rl1_missing_judge_caught(self, tmp_path, monkeypatch):
        """反测：删除一案的裁判记录必须被 RL1 抓住。"""
        verdict_for = {c["case_id"]: "support" for c in rld.build_case_pool()}
        records = [
            r for r in _fabricate_records(verdict_for)
            if r["key"] != f"{rld.build_case_pool()[0]['case_id']}#judge"
        ]
        report, violations = self._run(tmp_path, records, monkeypatch)
        assert any(v.startswith("RL1 违例") for v in violations)
        assert report["call_failures"] == 1

    def test_rl2_illegal_verdict_caught(self, tmp_path, monkeypatch):
        """反测：裁判裁决"banana"必须被 RL2 抓住并保守计入。"""
        verdict_for = {c["case_id"]: "support" for c in rld.build_case_pool()}
        records = _fabricate_records(verdict_for)
        for r in records:
            if r["role"] == "judge" and r["case_id"] == rld.build_case_pool()[0]["case_id"]:
                r["parsed_verdict"] = "banana"
        report, violations = self._run(tmp_path, records, monkeypatch)
        assert any(v.startswith("RL2 违例") for v in violations)
        assert report["parse_failures"] == 1

    def test_rl3_court_drift_caught(self, tmp_path, monkeypatch):
        """反测：冻结法庭参考漂移必须被 RL3 抓住。"""
        with open(lib.FROZEN_REPORT_PATH, "r", encoding="utf-8") as f:
            mutated = json.load(f)
        mutated["systems"]["consensus_court_full"]["reject"]["fpr"] = 0.5
        fake = tmp_path / "frozen_mutated.json"
        with open(fake, "w", encoding="utf-8") as f:
            json.dump(mutated, f)
        monkeypatch.setattr(lib, "FROZEN_REPORT_PATH", fake)
        verdict_for = {c["case_id"]: "support" for c in rld.build_case_pool()}
        report, violations = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        assert any("法庭参考漂移" in v for v in violations)

    def test_role_failure_counts_reported(self, tmp_path, monkeypatch):
        """角色级失败计数（控/辩/裁）出现在报告中（诚实报告项）。"""
        verdict_for = {c["case_id"]: "support" for c in rld.build_case_pool()}
        records = _fabricate_records(verdict_for)
        # 把一个案的控方置为失败（裁判仍存在则案级不被判失败，
        # 但 role_call_failures 应如实 +1）
        target = rld.build_case_pool()[0]["case_id"]
        for r in records:
            if r["case_id"] == target and r["role"] == "prosecution":
                r.update(call_ok=False, call_error="x", parse_ok=False)
        report, _ = self._run(tmp_path, records, monkeypatch)
        assert report["llm_debate"]["role_call_failures"]["prosecution"] == 1

    def test_report_schema_keys(self, tmp_path, monkeypatch):
        """报告 schema 完整性：论文取数全部键存在。"""
        verdict_for = {c["case_id"]: "support" for c in rld.build_case_pool()}
        report, _ = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        for key in (
            "experiment", "model", "calls_per_case", "pool_composition",
            "prediction_mapping", "frozen_court_reference", "llm_debate",
            "deltas_vs_court_reject", "parse_failures", "call_failures",
            "red_line_violations", "generated_at",
        ):
            assert key in report
        m = report["llm_debate"]["reject"]
        assert {"recall", "fpr", "accuracy", "precision", "recall_ci95", "fpr_ci95"} <= set(m)


# ---------------------------------------------------------------------------
# 4. CC-LLM-MB-11/12/13/36/43 + 隔离续跑：多后端/多轮路径矩阵与容错
#    （Task 9：与实验 A 同构；B0 每案 3 调用契约必须保持不变）
# ---------------------------------------------------------------------------

class TestCCMB09DebateIsolation:
    """debate 脚本 tag/run/subset 隔离、lenient 容错与写盘失败反测。"""

    def _perfect_router(self):
        """构造三角色均合法的离线 router（裁判固定 support）。"""
        return _role_router(
            {
                "prosecution": "控方陈词：存在若干疑点。",
                "skeptic": "辩方陈词：证据整体一致。",
                "judge": '{"verdict":"support","confidence":0.8,"rationale":"ok"}',
            }
        )

    def test_cc_mb_11_collect_writes_isolated_tag_path(self, tmp_path):
        """CC-MB-11（B0）：24 案 subset 采集写唯一 tag 路径，每案 3 key，
        每条记录携带 usage/attempts/model_tag/run_id 留痕槽。"""
        subset = lib.select_stratified_subset(rld.build_case_pool(), 24, 42)
        paths = lib.resolve_experiment_paths(
            "debate", "glm_5_3_flash", run_id="smoke24",
            subset_size=24, ddb_dir=tmp_path,
        )
        handler, _ = self._perfect_router()
        client = _make_client(handler)
        stats = asyncio.run(
            rld.phase_collect(
                subset, concurrency=4, max_retries=3, client=client,
                model="glm-5.3-flash", paths=paths,
            )
        )
        asyncio.run(client.close())
        # B0 协议不变：24 案 × 3 角色 = 72 次调用
        assert stats.n_calls == 24 * 3
        assert paths.responses_path.exists()
        records = [json.loads(line) for line in paths.responses_path.read_text(
            encoding="utf-8").splitlines()]
        assert len(records) == 24 * 3
        # 每案恰好控/辩/裁三个 key
        for case in subset:
            for role in rld.ROLES:
                key = f"{case['case_id']}#{role}"
                rec = next(r for r in records if r["key"] == key)
                assert rec["model_tag"] == "glm_5_3_flash"
                assert rec["run_id"] == "smoke24"
                assert rec["attempts"] >= 1
                assert isinstance(rec["latency_seconds"], float)
                assert rec["usage"]["total_tokens"] == 15
                assert rec["usage"]["prompt_tokens"] == 10

    def test_cc_mb_12_analyze_isolated_subset_report(self, tmp_path):
        """CC-MB-12（B0）：subset 隔离报告含 12/12 构成、calls_per_case
        精确为 3、八个新字段齐备且角色失败统计仍为三角色键。"""
        subset = lib.select_stratified_subset(rld.build_case_pool(), 24, 42)
        paths = lib.resolve_experiment_paths(
            "debate", "qwen4_loop", run_id="smoke24",
            subset_size=24, ddb_dir=tmp_path,
        )
        handler, _ = self._perfect_router()
        client = _make_client(handler)
        asyncio.run(
            rld.phase_collect(
                subset, 4, 3, client=client, model="qwen4-loop", paths=paths
            )
        )
        asyncio.run(client.close())
        report, violations = rld.phase_analyze(paths=paths, cases=subset)
        assert report["pool_composition"] == {"n_positive": 12, "n_negative": 12}
        # 精确不可变契约：B0 每案 3 次调用
        assert report["calls_per_case"] == 3
        assert report["model_tag"] == "qwen4_loop"
        assert report["run_id"] == "smoke24"
        assert report["subset"] == {
            "size": 24, "seed": 42,
            "algorithm": "stratified_balanced_v1",
            "case_ids": [c["case_id"] for c in subset],
        }
        assert report["corrupt_jsonl_lines"] == []
        # 72 次调用 × Mock usage(10/5/15)
        assert report["usage_totals"]["prompt_tokens"] == 720
        assert report["usage_totals"]["completion_tokens"] == 360
        assert report["usage_totals"]["total_tokens"] == 1080
        assert report["latency_seconds_total"] >= 0.0
        assert report["collect_window"]["first_timestamp"] is not None
        assert report["collect_window"]["last_timestamp"] is not None
        assert report["report_path"].endswith(paths.report_path.name)
        # 既有角色失败统计结构不得被改造破坏
        assert set(report["llm_debate"]["role_call_failures"].keys()) == set(rld.ROLES)
        assert violations == []

    def test_cc_mb_13_legacy_default_paths_and_signature(self):
        """CC-MB-13：无 tag 时模块级冻结默认路径保持 llm_debate_*；
        phase_collect/analyze 的 paths 形参默认 None（走旧全局契约）。"""
        assert rld._RESPONSES_PATH.name == "llm_debate_responses.jsonl"
        assert rld._REPORT_PATH.name == "llm_debate_report.json"
        import inspect

        assert inspect.signature(rld.phase_collect).parameters["paths"].default is None
        assert inspect.signature(rld.phase_analyze).parameters["paths"].default is None

    def test_cc_mb_36_corrupt_line_yields_rl4_and_lenient(self, tmp_path):
        """CC-MB-36（B0）：隔离 JSONL 中插入坏行不崩溃，报告记录坏行
        审计并追加 RL4 违例，合法记录裁决仍正常计入。"""
        subset = lib.select_stratified_subset(rld.build_case_pool(), 24, 42)
        paths = lib.resolve_experiment_paths(
            "debate", "glm_5_3_flash", run_id="smoke24",
            subset_size=24, ddb_dir=tmp_path,
        )
        handler, _ = self._perfect_router()
        client = _make_client(handler)
        asyncio.run(
            rld.phase_collect(
                subset, 4, 3, client=client,
                model="glm-5.3-flash", paths=paths,
            )
        )
        asyncio.run(client.close())
        with open(paths.responses_path, "a", encoding="utf-8") as f:
            f.write("{broken json line\n")
        report, violations = rld.phase_analyze(paths=paths, cases=subset)
        assert len(report["corrupt_jsonl_lines"]) == 1
        bad = report["corrupt_jsonl_lines"][0]
        assert bad["line_no"] >= 1 and bad["error"] and "preview" in bad
        assert any(v.startswith("RL4 违例") for v in violations)

    def test_cc_mb_43_report_write_failure_propagates(self, tmp_path):
        """CC-MB-43（B0）：报告目标路径不可写时 OSError 必须穿透 main，
        不得被吞成 exit 0/1 或伪造成功。"""
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # 把报告目标预先建成目录，open(...,"w") 必然 IsADirectoryError
        blocker = ddb / "llm_debate_report__glm_5_3_flash__smoke24.json"
        blocker.mkdir()
        with pytest.raises(OSError):
            rld.main([
                "--phase", "analyze", "--model-tag", "glm_5_3_flash",
                "--run-id", "smoke24", "--subset-size", "24",
                "--ddb-dir", str(ddb),
            ])

    def test_isolated_r1_records_do_not_leak_into_r2(self, tmp_path):
        """隔离续跑反测：r1 路径的完成记录不得让 r2 路径跳过调用；
        两个 run 文件物理独立，r2 首跑仍为 24×3=72 次调用。"""
        subset = lib.select_stratified_subset(rld.build_case_pool(), 24, 42)
        paths_r1 = lib.resolve_experiment_paths(
            "debate", "glm_5_3_flash", run_id="smoke24",
            subset_size=24, ddb_dir=tmp_path,
        )
        paths_r2 = lib.resolve_experiment_paths(
            "debate", "glm_5_3_flash", run_id="r2",
            subset_size=24, ddb_dir=tmp_path,
        )
        handler, _ = self._perfect_router()
        client = _make_client(handler)
        stats_r1 = asyncio.run(
            rld.phase_collect(
                subset, 4, 3, client=client,
                model="glm-5.3-flash", paths=paths_r1,
            )
        )
        assert stats_r1.n_calls == 72
        # smoke24 再跑一次：全部按 key 跳过，零新增调用
        stats_r1_again = asyncio.run(
            rld.phase_collect(
                subset, 4, 3, client=client,
                model="glm-5.3-flash", paths=paths_r1,
            )
        )
        assert stats_r1_again.n_calls == 0
        # r2 是全新文件：不得读到 r1 的 done，首跑仍 72 次
        stats_r2 = asyncio.run(
            rld.phase_collect(
                subset, 4, 3, client=client,
                model="glm-5.3-flash", paths=paths_r2,
            )
        )
        asyncio.run(client.close())
        assert stats_r2.n_calls == 72
        assert paths_r1.responses_path != paths_r2.responses_path
        r2_records = paths_r2.responses_path.read_text(encoding="utf-8").splitlines()
        assert len(r2_records) == 72
