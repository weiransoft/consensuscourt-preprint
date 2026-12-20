#!/usr/bin/env python3
"""
实验 A（LLM 仲裁器消融）离线单测（v0.4.17）。

测试纪律（遵循项目先例 run_network_failure_experiment 的 MockTransport 模式）：
- 全部离线：不依赖网络/真实密钥；传输层用 httpx.MockTransport 注入 fake，
  严禁 mock 业务逻辑（解析/口径/红线检查全部走真实实现）；
- 口径锁：两口径 tally 必须与 run_baseline_comparison 逐字同口径
  （正类=with_contradiction；reject 口径仅"驳回"算拦下；non_support
  口径"非支持即拦下"）；
- 红线反测：伪造缺案/非法 verdict/法庭漂移必须被红线检查器抓住。

运行：
    backend$ ../.venv-bio/bin/python -m pytest tests/test_llm_arbiter_experiment.py -q
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 导入前置：backend 根 + tests/scripts 目录入 sys.path（与既有测试同构）
# ---------------------------------------------------------------------------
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
import run_llm_arbiter_experiment as rla  # noqa: E402
from tests.ddb.l1_generator import generate as generate_l1  # noqa: E402


# ---------------------------------------------------------------------------
# 公共工具
# ---------------------------------------------------------------------------

def _make_openai_client(handler) -> AsyncOpenAI:
    """
    构建注入 MockTransport 的离线 AsyncOpenAI 客户端。

    Args:
        handler: httpx.MockTransport 处理函数（同步，返回 httpx.Response）

    Returns:
        可注入 phase_collect 的客户端实例
    """
    return AsyncOpenAI(
        base_url="http://mock.local/v1",
        api_key="mock-key",
        max_retries=0,  # 禁用 SDK 内建重试，让脚本层重试逻辑可被精确计数
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _ok_response(content: str) -> dict:
    """
    构造 OpenAI chat.completions 成功响应 JSON（usage 全量留痕）。

    Args:
        content: 助手消息文本

    Returns:
        OpenAI 响应 schema 字典
    """
    return {
        "id": "chatcmpl-mock",
        "object": "chat.completion",
        "created": 0,
        "model": "qwen-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _write_records(path: Path, records: list[dict]) -> None:
    """把记录列表按 JSONL 逐行写入（伪造响应文件的辅助原语）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _fabricate_records(verdict_for: dict[str, str]) -> list[dict]:
    """
    按案例级裁决映射伪造全量响应记录（analyze 测试的输入原语）。

    Args:
        verdict_for: {case_id: 裁决}（只覆盖出现的案例）

    Returns:
        与案例池对齐的记录列表（call_ok=True + parse_ok=True 结构）
    """
    records = []
    for case in rla.build_case_pool():
        verdict = verdict_for[case["case_id"]]
        records.append(
            {
                "key": case["case_id"],
                "case_id": case["case_id"],
                "model": "qwen-flash",
                "call_ok": True,
                "call_error": None,
                "raw_response": json.dumps(
                    {"verdict": verdict, "confidence": 0.9, "rationale": "r"},
                    ensure_ascii=False,
                ),
                "parsed_verdict": verdict,
                "confidence": 0.9,
                "rationale": "r",
                "parse_ok": verdict in lib.VERDICT_ENUM,
                "parse_error": None,
                "prompt_sha256": "0" * 64,
                "timestamp": "2026-09-21T00:00:00",
            }
        )
    return records


# ---------------------------------------------------------------------------
# 1. prompt 构建锁（盲评纪律：真值/评分/metadata 泄漏必被抓）
# ---------------------------------------------------------------------------

class TestPromptLock:
    """build_user_prompt 盲评纪律锁。"""

    def test_contains_topic_and_evidence_fields(self):
        """prompt 必含议题与四字段证据描述。"""
        case = generate_l1(num_with_contradiction=1, num_no_contradiction=0, seed=42)[0]
        prompt = rla.build_user_prompt(case)
        assert case["topic"] in prompt
        ev = case["evidences"][0]
        assert ev["evidence_id"] in prompt
        assert f"source={ev['source']}" in prompt
        assert f"role={ev['role']}" in prompt
        assert ev["content"] in prompt

    def test_no_truth_or_metadata_leak(self):
        """prompt 严禁泄漏 polarity/ground_truth/metadata 类别（真值泄漏）。"""
        case = generate_l1(num_with_contradiction=1, num_no_contradiction=0, seed=42)[0]
        prompt = rla.build_user_prompt(case)
        # polarity 真值字符串与 ground_truth 结构键全部不得出现
        for forbidden in (
            "with_contradiction",
            "no_contradiction",
            "ground_truth",
            "has_true_contradiction",
            "defect_only",
        ):
            assert forbidden not in prompt, f"真值泄漏: {forbidden}"
        # metadata.category 含矛盾类别名（如"有效-无效"），严禁整段注入
        for ev in case["evidences"]:
            cat = (ev.get("metadata") or {}).get("category")
            if cat:
                assert f"category" not in prompt and cat not in prompt

    def test_no_score_leak(self):
        """prompt 严禁出现规则评分键（LLM 仲裁器必须独立盲评）。"""
        case = rla.build_case_pool()[0]
        prompt = rla.build_user_prompt(case)
        for forbidden in ("overall_score", "score", "EvidenceScore", "rubric"):
            assert forbidden not in prompt


# ---------------------------------------------------------------------------
# 2. 响应解析（合法 / 围栏 / 非法 / 截断）
# ---------------------------------------------------------------------------

class TestParseVerdict:
    """parse_verdict_json 鲁棒提取与严格校验。"""

    def test_plain_and_fenced_json(self):
        """裸 JSON / ```json 围栏 / 前后缀文字均能提取。"""
        good = '{"verdict":"reject","confidence":0.8,"rationale":"存在矛盾"}'
        for raw in (
            good,
            f"```json\n{good}\n```",
            f"裁决如下：{good} 以上。",
        ):
            parsed = lib.parse_verdict_json(raw)
            assert parsed == {
                "verdict": "reject",
                "confidence": 0.8,
                "rationale": "存在矛盾",
            }

    def test_verdict_case_insensitive(self):
        """verdict 大小写不敏感（归一化为小写枚举）。"""
        assert lib.parse_verdict_json('{"verdict":"Reject","confidence":1}')[  # noqa: E501
            "verdict"
        ] == "reject"

    @pytest.mark.parametrize(
        "raw",
        [
            '{"verdict":"banana","confidence":0.5}',  # 非法枚举
            '{"confidence":0.5}',  # 缺 verdict
            '{"verdict":"reject","confidence":1.5}',  # confidence 越界
            '{"verdict":"reject","confidence":"high"}',  # confidence 非数值
            '{"verdict":"reject"',  # 截断 JSON
            "模型拒答",  # 无 JSON
            '["support"]',  # 顶层非对象
        ],
    )
    def test_invalid_inputs_raise(self, raw):
        """非法/截断输入必须抛 VerdictParseError（诚实计数前提）。"""
        with pytest.raises(lib.VerdictParseError):
            lib.parse_verdict_json(raw)


# ---------------------------------------------------------------------------
# 3. 口径映射与 tally（与主对比逐字同口径锁）
# ---------------------------------------------------------------------------

class TestVerdictPredications:
    """verdict_predictions 三档 → 两口径映射锁。"""

    def test_mapping(self):
        """reject=拦下/拦下；conditional=不拦下/拦下；support=不拦下/不拦下。"""
        assert lib.verdict_predictions("reject") == (True, True)
        assert lib.verdict_predictions("conditional") == (False, True)
        assert lib.verdict_predictions("support") == (False, False)
        with pytest.raises(ValueError):
            lib.verdict_predictions("banana")


# ---------------------------------------------------------------------------
# 4. analyze 已知矩阵（离线全量案例 + 手工可算的混淆期望）
# ---------------------------------------------------------------------------

class TestAnalyzeKnownMatrix:
    """phase_analyze 在伪造响应上的混淆矩阵与红线行为。"""

    def _run(self, tmp_path, records, monkeypatch):
        """把伪造响应注入临时路径并运行 analyze（返回报告与违例）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        return rla.phase_analyze()

    def test_perfect_verdicts(self, tmp_path, monkeypatch):
        """正类全 reject / 负类全 support → 两口径 recall=1.0/fpr=0.0，零违例。"""
        verdict_for = {
            c["case_id"]: "reject"
            if c["polarity"] == "with_contradiction"
            else "support"
            for c in rla.build_case_pool()
        }
        report, violations = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        assert violations == []
        m = report["llm_arbiter"]
        assert m["reject"]["recall"] == 1.0
        assert m["reject"]["fpr"] == 0.0
        assert m["reject"]["accuracy"] == 1.0
        assert m["reject"]["precision"] == 1.0
        assert m["non_support"]["recall"] == 1.0
        assert m["non_support"]["fpr"] == 0.0
        assert report["parse_failures"] == 0
        assert report["call_failures"] == 0

    def test_all_conditional_mapping(self, tmp_path, monkeypatch):
        """全 conditional → reject 口径 recall=0/fpr=0；non_support"非支持即
        拦下"→ recall=1.0/fpr=1.0（有条件支持计入拦下，负例全误伤，口径敏感性
        的预期行为，与主对比 elo 全 conditional 时 fpr=1.0 同构）。"""
        verdict_for = {c["case_id"]: "conditional" for c in rla.build_case_pool()}
        report, _ = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        m = report["llm_arbiter"]
        assert m["reject"]["recall"] == 0.0
        assert m["reject"]["fpr"] == 0.0
        assert m["non_support"]["recall"] == 1.0
        assert m["non_support"]["fpr"] == 1.0
        assert m["decision_distribution"]["conditional"] == 208

    def test_conservative_parse_failure_on_negative(self, tmp_path, monkeypatch):
        """负例解析失败 → reject 口径计 tn（不拦下）、non_support 保守计 fp。"""
        verdict_for = {c["case_id"]: "support" for c in rla.build_case_pool()}
        records = _fabricate_records(verdict_for)
        # 挑一个负例案例置为解析失败（parse_ok=False 诚实落盘结构）
        neg = next(
            r for r in records
            if r["case_id"].startswith(("DDB-L1", "DDB-L15"))
            and not any(
                c["case_id"] == r["case_id"] and c["polarity"] == "with_contradiction"
                for c in rla.build_case_pool()
            )
        )
        neg.update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        report, violations = self._run(tmp_path, records, monkeypatch)
        m = report["llm_arbiter"]
        n_neg = 148
        # reject 口径：解析失败按未拦下 → 仍 fpr=0（tn 计入）
        assert m["reject"]["fpr"] == 0.0
        assert m["reject"]["n_negative"] == n_neg
        # non_support 口径：解析失败保守计拦下 → fpr = 1/148
        assert m["non_support"]["fpr"] == round(1 / n_neg, 4)
        assert report["parse_failures"] == 1
        assert report["parse_failure_case_ids"] == [neg["case_id"]]
        # 解析失败是诚实报告通道，不构成结构红线违例
        assert violations == []

    def test_rl1_missing_case_caught(self, tmp_path, monkeypatch):
        """反测：伪造缺案（响应缺失）必须被 RL1 抓住。"""
        verdict_for = {c["case_id"]: "support" for c in rla.build_case_pool()}
        records = _fabricate_records(verdict_for)
        records = records[1:]  # 丢弃首案记录
        report, violations = self._run(tmp_path, records, monkeypatch)
        assert any(v.startswith("RL1 违例") for v in violations)
        assert report["call_failures"] == 1

    def test_rl2_illegal_verdict_caught(self, tmp_path, monkeypatch):
        """反测：伪造"解析成功但裁决非法"必须被 RL2 抓住并保守计口径。"""
        verdict_for = {c["case_id"]: "support" for c in rla.build_case_pool()}
        records = _fabricate_records(verdict_for)
        records[0]["parsed_verdict"] = "banana"
        report, violations = self._run(tmp_path, records, monkeypatch)
        assert any(v.startswith("RL2 违例") for v in violations)
        assert report["parse_failures"] == 1  # 保守计入解析失败通道
        assert report["llm_arbiter"]["decision_distribution"]["parse_failure"] == 1

    def test_rl3_court_drift_caught(self, tmp_path, monkeypatch):
        """反测：冻结法庭参考漂移必须被 RL3 抓住。"""
        # 构造一个被篡改的冻结报告副本（recall 1.0 → 0.9）
        with open(lib.FROZEN_REPORT_PATH, "r", encoding="utf-8") as f:
            mutated = json.load(f)
        mutated["systems"]["consensus_court_full"]["reject"]["recall"] = 0.9
        fake_frozen = tmp_path / "frozen_mutated.json"
        with open(fake_frozen, "w", encoding="utf-8") as f:
            json.dump(mutated, f)
        # 指向被篡改副本后，"报告内嵌参考（读真实冻结）" 与之不一致 → 漂移
        monkeypatch.setattr(lib, "FROZEN_REPORT_PATH", fake_frozen)
        verdict_for = {
            c["case_id"]: "reject"
            if c["polarity"] == "with_contradiction"
            else "support"
            for c in rla.build_case_pool()
        }
        report, violations = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        assert any("法庭参考漂移" in v for v in violations)

    def test_report_schema_keys(self, tmp_path, monkeypatch):
        """报告 schema 完整性：论文取数的全部键必须存在。"""
        verdict_for = {c["case_id"]: "support" for c in rla.build_case_pool()}
        report, _ = self._run(tmp_path, _fabricate_records(verdict_for), monkeypatch)
        for key in (
            "experiment",
            "model",
            "pool_composition",
            "prediction_mapping",
            "frozen_court_reference",
            "llm_arbiter",
            "deltas_vs_court_reject",
            "parse_failures",
            "call_failures",
            "red_line_violations",
            "generated_at",
        ):
            assert key in report
        m = report["llm_arbiter"]["reject"]
        assert {"recall", "fpr", "accuracy", "precision", "recall_ci95", "fpr_ci95"} <= set(m)
        assert report["pool_composition"] == {"n_positive": 60, "n_negative": 148}


# ---------------------------------------------------------------------------
# 5. collect 断点续跑 + MockTransport 离线端到端
# ---------------------------------------------------------------------------

class TestCollectOffline:
    """phase_collect 离线端到端（MockTransport）与断点续跑。"""

    def test_collect_and_resume(self, tmp_path, monkeypatch):
        """首跑全量落盘；二跑零调用（断点续跑烧钱保护）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        client = _make_openai_client(
            lambda request: httpx.Response(
                200,
                json=_ok_response(
                    '{"verdict":"support","confidence":0.7,"rationale":"一致"}'
                ),
            )
        )
        cases = rla.build_case_pool()
        stats1 = asyncio.run(
            rla.phase_collect(cases, concurrency=4, max_retries=3,
                              client=client, model="qwen-flash")
        )
        assert stats1.n_calls == len(cases)  # 每案恰一次成功调用
        assert stats1.total_prompt_tokens == 10 * len(cases)
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        assert len(records) == len(cases)
        assert all(r["call_ok"] and r["parsed_verdict"] == "support" for r in records)

        # 二跑：全部命中断点缓存，零调用
        stats2 = asyncio.run(
            rla.phase_collect(cases, concurrency=4, max_retries=3,
                              client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 0
        asyncio.run(client.close())

    def test_collect_retry_then_success(self, tmp_path, monkeypatch):
        """前两次调用 500、第三次成功 → 重试计数与最终落盘正确。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        calls = {"n": 0}

        def flaky_handler(request):
            """前两次 500，其后返回合法裁决（验证指数退避重试通道）。"""
            calls["n"] += 1
            if calls["n"] <= 2:
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(
                200,
                json=_ok_response('{"verdict":"reject","confidence":0.9,"rationale":"m"}'),
            )

        client = _make_openai_client(flaky_handler)
        case = rla.build_case_pool()[:1]
        stats = asyncio.run(
            rla.phase_collect(case, concurrency=1, max_retries=3,
                              client=client, model="qwen-flash")
        )
        assert stats.n_calls == 3
        assert stats.n_retries == 2
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        assert len(records) == 1 and records[0]["parsed_verdict"] == "reject"

    def test_collect_exhausted_retry_records_call_failure(self, tmp_path, monkeypatch):
        """重试耗尽仍失败 → call_ok=False 诚实落盘（不伪造响应）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        client = _make_openai_client(
            lambda request: httpx.Response(500, json={"error": "down"})
        )
        case = rla.build_case_pool()[:1]
        stats = asyncio.run(
            rla.phase_collect(case, concurrency=1, max_retries=1,
                              client=client, model="qwen-flash")
        )
        assert stats.n_calls == 2  # 1 次首调 + 1 次重试
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        assert records[0]["call_ok"] is False
        assert records[0]["call_error"]


# ---------------------------------------------------------------------------
# 5b. 断点续跑一致性判据 + analyze 一致性审计（架构师审查修复项回归锁）
# ---------------------------------------------------------------------------

class TestResumeAndAuditConsistency:
    """续跑跳过判据（model/指纹/parse_ok）与 analyze 一致性审计。"""

    def test_resume_rejects_model_mismatch(self, tmp_path, monkeypatch):
        """已有响应但 model 不一致 → 必须重调（严禁新旧模型混池）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        client = _make_openai_client(
            lambda request: httpx.Response(
                200,
                json=_ok_response(
                    '{"verdict":"support","confidence":0.7,"rationale":"m"}'
                ),
            )
        )
        case = rla.build_case_pool()[:1]
        asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        records[0]["model"] = "other-model"
        _write_records(resp_path, records)
        stats2 = asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def test_resume_rejects_prompt_fingerprint_mismatch(self, tmp_path, monkeypatch):
        """已有响应但 prompt 指纹不一致 → 必须重调（防 prompt 漂移混池）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        client = _make_openai_client(
            lambda request: httpx.Response(
                200,
                json=_ok_response(
                    '{"verdict":"support","confidence":0.7,"rationale":"m"}'
                ),
            )
        )
        case = rla.build_case_pool()[:1]
        asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        records[0]["prompt_sha256"] = "f" * 64
        _write_records(resp_path, records)
        stats2 = asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def test_resume_recollects_parse_failure(self, tmp_path, monkeypatch):
        """parse_ok=False 的案在续跑时补调（与实验 B 裁判语义对齐）。"""
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        client = _make_openai_client(
            lambda request: httpx.Response(
                200,
                json=_ok_response(
                    '{"verdict":"support","confidence":0.7,"rationale":"m"}'
                ),
            )
        )
        case = rla.build_case_pool()[:1]
        asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        records = [json.loads(line) for line in open(resp_path, encoding="utf-8")]
        records[0].update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        _write_records(resp_path, records)
        stats2 = asyncio.run(
            rla.phase_collect(case, 1, 3, client=client, model="qwen-flash")
        )
        assert stats2.n_calls == 1
        asyncio.run(client.close())

    def _full_records(self) -> list[dict]:
        """构造全量合法裁决记录（正类 reject / 负类 support）。"""
        verdict_for = {
            c["case_id"]: "reject"
            if c["polarity"] == "with_contradiction"
            else "support"
            for c in rla.build_case_pool()
        }
        return _fabricate_records(verdict_for)

    def test_mixed_model_violation(self, tmp_path, monkeypatch):
        """反测：响应池混入其它 model 记录必须触发一致性违例。"""
        records = self._full_records()
        records[5]["model"] = "other-model"
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        report, violations = rla.phase_analyze()
        assert any("模型混用" in v for v in violations)
        assert report["models_present"] == ["other-model", "qwen-flash"]

    def test_fingerprint_drift_violation(self, tmp_path, monkeypatch):
        """反测：同 key 存在多指纹（prompt 中途变更）必须触发违例。"""
        records = self._full_records()
        dup = dict(records[0])
        dup["prompt_sha256"] = "e" * 64
        records.append(dup)
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        _, violations = rla.phase_analyze()
        assert any("prompt 指纹漂移" in v for v in violations)

    def test_tampered_verdict_vs_raw_caught(self, tmp_path, monkeypatch):
        """反测：parsed_verdict 与 raw_response 重解析不一致必被 RL2 抓住。"""
        records = self._full_records()
        # 首案 raw_response 为 reject，篡改 parsed_verdict 为合法值 support
        # —— 与重解析结果不一致，必须被抓（防"合法值静默篡改"）
        assert json.loads(records[0]["raw_response"])["verdict"] == "reject"
        records[0]["parsed_verdict"] = "support"
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        report, violations = rla.phase_analyze()
        assert any(v.startswith("RL2 违例") for v in violations)
        assert report["parse_failures"] == 1

    def test_sensitivity_exclude_unparsed_field(self, tmp_path, monkeypatch):
        """敏感性分析字段：剔除解析失败案后的干净子集指标必须存在。"""
        records = self._full_records()
        records[0].update(parse_ok=False, parsed_verdict=None, parse_error="boom")
        resp_path = tmp_path / "llm_arbiter_responses.jsonl"
        _write_records(resp_path, records)
        monkeypatch.setattr(rla, "_RESPONSES_PATH", resp_path)
        report, _ = rla.phase_analyze()
        sens = report["sensitivity_exclude_unparsed"]
        assert sens["n_cases"] == 207
        for rate_key in ("reject", "non_support"):
            assert {"recall", "fpr", "accuracy", "precision"} <= set(sens[rate_key])


# ---------------------------------------------------------------------------
# 6. 冻结参考与工具函数
# ---------------------------------------------------------------------------

class TestFrozenReferenceAndUtils:
    """冻结法庭参考互锁与共享工具。"""

    def test_load_frozen_reference_values(self):
        """冻结参考必须与主对比报告的法庭 reject 指标一致（recall=1/fpr=0）。"""
        frozen = lib.load_frozen_court_reference()
        assert frozen["recall"] == 1.0
        assert frozen["fpr"] == 0.0
        assert frozen["n"] == 208

    def test_integrity_checker(self):
        """逐字段校验：一致返回空，篡改必报漂移。"""
        frozen = lib.load_frozen_court_reference()
        assert lib.check_frozen_reference_integrity(dict(frozen), frozen) == []
        mutated = dict(frozen)
        mutated["recall"] = 0.99
        drift = lib.check_frozen_reference_integrity(mutated, frozen)
        assert len(drift) == 1 and "recall" in drift[0]

    def test_case_pool_size(self):
        """案例池规模锁：L1 60×2 + L1.5 88 = 208，正负分布 60/148。"""
        cases = rla.build_case_pool()
        assert len(cases) == 208
        n_pos = sum(1 for c in cases if c["polarity"] == "with_contradiction")
        assert (n_pos, len(cases) - n_pos) == (60, 148)

    def test_prompt_fingerprint_stable(self):
        """prompt 指纹：同输入稳定、异输入可区分（断点续跑审计前提）。"""
        a = lib.prompt_sha256("s", "u1")
        a2 = lib.prompt_sha256("s", "u1")
        b = lib.prompt_sha256("s", "u2")
        assert a == a2 and a != b

    def test_jsonl_latest_dedup(self, tmp_path):
        """load_jsonl_latest：同 key 后写覆盖先写（断点续跑语义）。"""
        path = tmp_path / "resp.jsonl"
        append_jsonl = lib.append_jsonl
        append_jsonl(path, {"key": "c1", "v": 1})
        append_jsonl(path, {"key": "c1", "v": 2})
        append_jsonl(path, {"key": "c2", "v": 3})
        latest = lib.load_jsonl_latest(path)
        assert latest["c1"]["v"] == 2
        assert latest["c2"]["v"] == 3

    def test_render_evidence_pool_excludes_metadata(self):
        """证据池渲染：仅四字段，metadata/引用/时间戳不进 prompt。"""
        case = rla.build_case_pool()[0]
        pool = lib.render_evidence_pool(case)
        for ev in case["evidences"]:
            assert ev["evidence_id"] in pool
            assert ev["content"] in pool
        # timestamp/reference_ids/metadata 键名不得出现在渲染文本
        for forbidden in ("timestamp", "reference_ids", "metadata"):
            assert forbidden not in pool

    def test_config_missing_exits(self, monkeypatch):
        """缺配置必须抛 ConfigError（严禁静默降级为模拟）。"""
        for var in (
            "LLM_EXPERIMENT_BASE_URL",
            "LLM_EXPERIMENT_API_KEY",
            "LLM_EXPERIMENT_MODEL",
        ):
            monkeypatch.delenv(var, raising=False)
        # 指向不存在的 .env，避免本机真实 .env 干扰本用例
        monkeypatch.setattr(lib, "_BACKEND_ROOT", Path("/nonexistent"))
        with pytest.raises(lib.ConfigError):
            lib.load_experiment_config()


# ===========================================================================
# CC-LLM-MB-11/12/13/36/43：多后端隔离改造（v1.1 追加，不改动上方旧用例）
# 全部离线：仅复用文件内既有 MockTransport fake 基建与 fixture 记录。
# ===========================================================================

def _write_fake_success_jsonl(path: Path, cases: list[dict], *,
                             model: str = "unit-model",
                             verdict: str = "support") -> None:
    """
    为给定案例逐个写一条 call_ok+parse_ok 且可被原始输出重解析复核的成功记录。

    仅用作 analyze 测试的确定性 fixture（测试数据允许伪造；业务解析/口径/
    红线逻辑仍全部走真实实现）。记录同时带新版 usage/attempts/latency 字段，
    供 CC-12 用量聚合断言。

    Args:
        path: 目标 JSONL 路径（父目录自动创建）。
        cases: 需要落记录的案例 dict 列表（subset 或全量）。
        model: 写入记录的 model 名（用于模型混用审计）。
        verdict: 固定伪造裁决（默认 support）。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_response = json.dumps(
        {"verdict": verdict, "confidence": 0.9, "rationale": "fixture-ok"},
        ensure_ascii=False)
    records: list[dict] = []
    for case in cases:
        records.append({
            "key": case["case_id"],
            "case_id": case["case_id"],
            "model": model,
            "call_ok": True,
            "call_error": None,
            "raw_response": raw_response,
            "parsed_verdict": verdict,
            "confidence": 0.9,
            "rationale": "fixture-ok",
            "parse_ok": True,
            "parse_error": None,
            "prompt_sha256": "f" * 64,
            "timestamp": "2026-12-20T00:00:00.000000",
            # 新版逐案调用明细（CC-12 聚合读取）
            "attempts": 1,
            "usage": {"prompt_tokens": 10, "completion_tokens": 5,
                      "total_tokens": 15},
            "latency_seconds": 0.01,
        })
    _write_records(path, records)


def test_cc_mb_11_collect_writes_isolated_tag_path(tmp_path):
    """注入 paths 后记录写入隔离 JSONL，且每条含 run_id/model_tag/usage/attempts。"""
    ddb = tmp_path / "ddb"
    paths = lib.resolve_experiment_paths(
        "arbiter", "unit_tag", "smoke24", 24, ddb_dir=ddb)
    cases = lib.select_stratified_subset(lib.build_case_pool(), 24, 42)
    # 注意：_make_openai_client 的 handler 必须返回 httpx.Response（计划片段勘误）
    client = _make_openai_client(lambda req: httpx.Response(
        200, json=_ok_response(
            '{"verdict":"support","confidence":0.9,"rationale":"ok"}')))
    stats = asyncio.run(rla.phase_collect(
        cases, concurrency=2, max_retries=0, client=client, model="unit-model",
        paths=paths, max_tokens=2048))
    assert paths.responses_path.exists()
    latest = lib.load_jsonl_latest(paths.responses_path)
    assert len(latest) == 24
    for rec in latest.values():
        assert rec["model_tag"] == "unit_tag" and rec["run_id"] == "smoke24"
        assert rec["attempts"] >= 1
        assert set(rec["usage"]) == {
            "prompt_tokens", "completion_tokens", "total_tokens"}
        assert isinstance(rec["latency_seconds"], float)
    assert stats.n_calls == 24


def test_cc_mb_12_analyze_isolated_subset_report(tmp_path):
    """隔离 subset analyze：n=24、报告追加字段齐备、不把 subset 外案例计失败。"""
    ddb = tmp_path / "ddb"
    paths = lib.resolve_experiment_paths(
        "arbiter", "unit_tag", "smoke24", 24, ddb_dir=ddb)
    cases = lib.select_stratified_subset(lib.build_case_pool(), 24, 42)
    _write_fake_success_jsonl(paths.responses_path, cases, model="unit-model")
    report, violations = rla.phase_analyze(
        paths=paths, cases=cases, max_tokens=2048)
    assert report["pool_composition"] == {"n_positive": 12, "n_negative": 12}
    assert report["model_tag"] == "unit_tag" and report["run_id"] == "smoke24"
    assert report["subset"]["size"] == 24 and report["subset"]["seed"] == 42
    assert len(report["subset"]["case_ids"]) == 24
    assert report["call_failures"] == 0 and report["parse_failures"] == 0
    assert report["corrupt_jsonl_lines"] == []
    assert report["usage_totals"]["records_with_usage"] == 24
    assert "latency_seconds_total" in report and "collect_window" in report
    assert violations == []


def test_cc_mb_13_legacy_default_paths_still_module_globals(monkeypatch, tmp_path):
    """paths=None 时仍读写被 monkeypatch 的模块全局（旧测试契约）。"""
    fake = tmp_path / "legacy.jsonl"
    monkeypatch.setattr(rla, "_RESPONSES_PATH", fake)
    monkeypatch.setattr(rla, "_REPORT_PATH", tmp_path / "legacy_report.json")
    _write_fake_success_jsonl(fake, lib.build_case_pool(), model="qwen-flash")
    report, _ = rla.phase_analyze()  # 无参，走模块全局
    assert report["pool_composition"] == {"n_positive": 60, "n_negative": 148}
    assert report["model_tag"] is None and report["run_id"] == "r1"


def test_cc_mb_36_corrupt_line_yields_rl4_and_lenient(tmp_path):
    """损坏行进 corrupt_jsonl_lines 并产生 RL4 违例，有效行仍计指标。"""
    paths = lib.resolve_experiment_paths(
        "arbiter", "t", "r2", ddb_dir=tmp_path / "ddb")
    cases = lib.build_case_pool()
    _write_fake_success_jsonl(paths.responses_path, cases, model="m")
    with open(paths.responses_path, "a", encoding="utf-8") as f:
        f.write("{broken\n")
    report, violations = rla.phase_analyze(
        paths=paths, cases=cases, max_tokens=2048)
    assert len(report["corrupt_jsonl_lines"]) == 1
    assert any("RL4" in v for v in violations)
    assert report["call_failures"] == 0  # 208 条有效记录仍全部参与


def test_cc_mb_43_report_write_failure_propagates(tmp_path, monkeypatch):
    """报告路径父级是普通文件时 main 不吞异常（exit 2 路径由 __main__ 归口）。"""
    blocker = tmp_path / "afile"
    blocker.write_text("x", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [
        "rla", "--phase", "analyze", "--model-tag", "t",
        "--run-id", "r2", "--ddb-dir", str(blocker / "ddb")])
    with pytest.raises((OSError, SystemExit)):
        rla.main()
