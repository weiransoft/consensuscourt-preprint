#!/usr/bin/env python3
"""
CC-LLM-MB-01～10/36/38～42/44：多后端 × 多轮对照实验共享库离线测试。

覆盖多后端 × 多轮对照设计（v1.1）落到
llm_experiment_lib.py 的新增能力：
- 标识符清洗与 tag/run 隔离路径矩阵（CC-01/02/03/38/39）；
- 确定性分层抽样（CC-04/39）；
- GLM 外部 env 解析与配置回退（CC-05/42）；
- 密钥脱敏（CC-44 单元部分）；
- 容错 JSONL 读取（CC-36）；
- Cohen's κ / 两两一致率 / McNemar 精确检验 / 指标序列聚合（CC-07～10/40/41）。

测试纪律：全部离线，仅允许传输层 fake；禁止 mock 被测的清洗/统计/解析/
路径编排逻辑。运行：
    cd code && python -m pytest \
        tests/test_llm_multibackend_support.py -q
"""
from __future__ import annotations

import asyncio
import os
import statistics
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 导入前置：backend 根 + tests/scripts 目录入 sys.path（与既有 LLM 测试同构）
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


class TestIdentifiersAndPaths:
    """CC-LLM-MB-01/02/03/38/39：标签清洗与隔离路径矩阵。"""

    def test_cc_mb_01_sanitize_identifier_accepts_and_rejects(self):
        """合法 . _ - 通过；路径穿越/空/超长/首尾点/反斜杠/NUL 拒绝。"""
        assert lib.sanitize_identifier("glm_5-3.flash", "模型标签") == "glm_5-3.flash"
        assert lib.sanitize_identifier("r1", "运行轮次") == "r1"
        for bad in ["", "   ", "../x", "a/b", "a\\b", "a" * 65, ".hidden",
                    "trailing.", "..", "a\x00b"]:
            with pytest.raises(ValueError):
                lib.sanitize_identifier(bad, "模型标签")

    def test_cc_mb_02_legacy_paths_unchanged(self):
        """无 tag+r1+无 subset：arbiter/debate 逐字回到旧默认文件名。"""
        a = lib.resolve_experiment_paths("arbiter", None)
        d = lib.resolve_experiment_paths("debate", None, run_id="r1", subset_size=None)
        assert a.responses_path.name == "llm_arbiter_responses.jsonl"
        assert a.report_path.name == "llm_arbiter_report.json"
        assert d.responses_path.name == "llm_debate_responses.jsonl"
        assert a.model_tag is None and a.run_id == "r1" and a.subset_size is None

    def test_cc_mb_03_isolated_path_matrix(self):
        """tag/r2/smoke24 的文件名后缀矩阵；B2 无 tag 报错。"""
        r1 = lib.resolve_experiment_paths("arbiter", "qwen4_loop", "r1")
        r2 = lib.resolve_experiment_paths("arbiter", "qwen4_loop", "r2")
        smoke = lib.resolve_experiment_paths("debate", "glm_5_3_flash", "smoke24", 24)
        assert r1.responses_path.name == "llm_arbiter_responses__qwen4_loop.jsonl"
        assert r1.report_path.name == "llm_arbiter_report__qwen4_loop.json"
        assert r2.responses_path.name == "llm_arbiter_responses__qwen4_loop__r2.jsonl"
        assert smoke.responses_path.name == \
            "llm_debate_responses__glm_5_3_flash__smoke24.jsonl"
        assert smoke.subset_size == 24
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("multiround_debate", None)

    def test_cc_mb_38_path_traversal_and_ddb_confinement(self, tmp_path):
        """非法 tag/run 全部拒绝；合法显式 ddb_dir 下路径落在该目录内。"""
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("arbiter", "../evil")
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("arbiter", "ok", "../../etc")
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("arbiter", "", "r1")
        p = lib.resolve_experiment_paths(
            "arbiter", "glm_5_3_flash", "r1", ddb_dir=tmp_path / "ddb")
        assert p.responses_path.parent == (tmp_path / "ddb").resolve()
        assert p.report_path.parent == (tmp_path / "ddb").resolve()

    def test_cc_mb_39_subset_requires_tag_and_non_r1(self):
        """subset 路径必须显式 tag 且 run_id 非 r1（size 校验在 Task 2）。"""
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("arbiter", None, "smoke24", 24)
        with pytest.raises(ValueError):
            lib.resolve_experiment_paths("arbiter", "t", "r1", 24)
        # 合法冒烟组合不抛
        ok = lib.resolve_experiment_paths("arbiter", "t", "smoke24", 24)
        assert ok.run_id == "smoke24"
        assert ok.subset_size == 24


class TestStratifiedSubset:
    """CC-LLM-MB-04/39：24 案分层构成、确定性与非法参数。"""

    def test_cc_mb_04_composition_determinism_and_seed(self):
        """12 正 + 6 L1 负 + 6 L1.5 负；seed 锁定可复现；按 case_id 排序。"""
        pool = lib.build_case_pool()
        picked = lib.select_stratified_subset(pool, size=24, seed=42)
        ids = [c["case_id"] for c in picked]
        assert len(picked) == 24 and len(set(ids)) == 24
        # DDB-L1- 前缀同时覆盖正例与 L1 负例：其中 polarity 为正的恰为 12
        assert sum(i.startswith("DDB-L1-") and
                   next(c for c in picked if c["case_id"] == i)["polarity"]
                   == "with_contradiction" for i in ids) == 12
        assert sum(i.startswith("DDB-L1-") for i in ids) == 18   # 12 正 + 6 L1 负
        assert sum(i.startswith("DDB-L15-") for i in ids) == 6
        # 同参数两次完全一致（算法仅依赖 random.Random(seed)）
        again = [c["case_id"] for c in lib.select_stratified_subset(pool, 24, 42)]
        assert again == ids
        # 全部来自给定池且按 case_id 排序返回
        pool_ids = {c["case_id"] for c in pool}
        assert set(ids) <= pool_ids and ids == sorted(ids)
        # 换 seed 仍满足构成（不强制结果不同，但构成必须稳定）
        other = lib.select_stratified_subset(pool, 24, 7)
        assert sum(c["case_id"].startswith("DDB-L15-") for c in other) == 6

    def test_cc_mb_39_invalid_size_and_pool_shortage(self):
        """非 4 正整数倍/非法类型拒绝；池不足必须显式失败而非静默短样。"""
        pool = lib.build_case_pool()
        for bad in (0, -4, 23, 25, "24", None):
            with pytest.raises((ValueError, TypeError)):
                lib.select_stratified_subset(pool, bad)
        # 布尔值不得被当作合法 int（True 会等于 size=1）
        with pytest.raises(ValueError):
            lib.select_stratified_subset(pool, True)
        # 池不足（只给 10 案）必须失败，不得静默返回不足 24 案
        with pytest.raises(ValueError):
            lib.select_stratified_subset(pool[:10], 24)


class TestGlmEnvFallback:
    """CC-LLM-MB-05/42：外部 GLM .env 解析、优先级与错误安全。"""

    def test_cc_mb_42_parse_quotes_comments_export_crlf(self, tmp_path):
        """兼容 export 前缀/单双引号/整行与行尾注释/CRLF。"""
        env_text = (
            "# 顶部注释\r\n"
            "export LMT_GLM_BASE_URL='https://example.test/v1'\r\n"
            'LMT_GLM_API_KEY = "sk-fake-UNIT-SECRET-abcdef123456" # 行尾注释\r\n'
            "LMT_GLM_MODEL=E533JVRW/glm-5.3-flash\r\n"
            "\r\n"
        )
        f = tmp_path / "glm.env"
        f.write_bytes(env_text.encode("utf-8"))
        parsed = lib.parse_glm_env_file(f)
        assert parsed["LMT_GLM_BASE_URL"] == "https://example.test/v1"
        assert parsed["LMT_GLM_API_KEY"] == "sk-fake-UNIT-SECRET-abcdef123456"
        assert parsed["LMT_GLM_MODEL"] == "E533JVRW/glm-5.3-flash"

    def test_cc_mb_42_missing_file_and_bad_line_safe_error(self, tmp_path):
        """文件缺失/坏行/缺键错误信息只含路径与键名，不含值。"""
        with pytest.raises(lib.ConfigError):
            lib.parse_glm_env_file(tmp_path / "nope.env")
        bad = tmp_path / "bad.env"
        bad.write_text("NOT_A_VALID_LINE\n", encoding="utf-8")
        with pytest.raises(lib.ConfigError) as ei:
            lib.parse_glm_env_file(bad)
        # 坏行原文可能含秘密，错误消息只允许出现“内容已隐藏”，不得回显
        assert "NOT_A_VALID_LINE" not in str(ei.value)

    def test_cc_mb_05_fallback_mapping_and_explicit_priority(self, tmp_path, monkeypatch):
        """LMT_GLM_* 映射到缺失的 LLM_EXPERIMENT_*；显式变量优先。"""
        secret = "sk-fake-FALLBACK-SECRET-zzzz9999"
        f = tmp_path / "glm.env"
        f.write_text(
            "LMT_GLM_BASE_URL=https://glm.example/v1\n"
            f"LMT_GLM_API_KEY={secret}\n"
            "LMT_GLM_MODEL=glm-x\n", encoding="utf-8")
        for k in ("LLM_EXPERIMENT_BASE_URL", "LLM_EXPERIMENT_API_KEY",
                  "LLM_EXPERIMENT_MODEL", "LMT_GLM_ENV_FILE"):
            monkeypatch.delenv(k, raising=False)
        monkeypatch.setenv("LMT_GLM_ENV_FILE", str(f))
        lib.apply_external_provider_fallback()
        assert os.environ["LLM_EXPERIMENT_API_KEY"] == secret
        assert os.environ["LLM_EXPERIMENT_MODEL"] == "glm-x"
        # 显式 LLM_EXPERIMENT_API_KEY 不被文件覆盖
        monkeypatch.setenv("LLM_EXPERIMENT_API_KEY", "explicit-key-wins")
        monkeypatch.delenv("LLM_EXPERIMENT_MODEL", raising=False)
        lib.apply_external_provider_fallback()
        assert os.environ["LLM_EXPERIMENT_API_KEY"] == "explicit-key-wins"
        assert os.environ["LLM_EXPERIMENT_MODEL"] == "glm-x"

    def test_cc_mb_05_missing_required_key_error_has_no_value(self, tmp_path, monkeypatch):
        """文件缺 LMT_GLM_API_KEY：ConfigError 提键名/路径，不提任何值。"""
        f = tmp_path / "glm.env"
        f.write_text("LMT_GLM_BASE_URL=https://x/v1\nLMT_GLM_MODEL=m\n", encoding="utf-8")
        monkeypatch.setenv("LMT_GLM_ENV_FILE", str(f))
        monkeypatch.delenv("LLM_EXPERIMENT_API_KEY", raising=False)
        with pytest.raises(lib.ConfigError) as ei:
            lib.apply_external_provider_fallback()
        assert "LMT_GLM_API_KEY" in str(ei.value)


class TestSecretSanitizer:
    """CC-LLM-MB-44：异常/落盘文本脱敏、幂等与截断。"""

    def test_cc_mb_44_patterns_and_needles_redacted(self, monkeypatch):
        """Bear 头/键值/裸 sk-/环境 needle 全部消失，语义前缀保留。"""
        monkeypatch.setenv("LLM_EXPERIMENT_API_KEY", "sk-real-NEEDLE-1234567890")
        text = (
            "Error: BadRequest 'Authorization: Bearer sk-fake-abcdef1234567890' "
            "api_key=sk-fake-zzzz99998888 invalid; raw sk-ABCDEFGHIJKLMNOP1234 "
            "and needle sk-real-NEEDLE-1234567890 end."
        )
        out = lib.sanitize_secret_text(text)
        assert "sk-fake-abcdef1234567890" not in out
        assert "sk-fake-zzzz99998888" not in out
        assert "sk-ABCDEFGHIJKLMNOP1234" not in out
        assert "sk-real-NEEDLE-1234567890" not in out
        assert "[REDACTED" in out
        # Bearer 前缀语义保留，令牌消失
        assert "Bearer [REDACTED]" in out or "Bearer [REDACTED_TOKEN]" in out

    def test_cc_mb_44_extra_secret_idempotent_and_truncate(self):
        """extra needle 精确遮蔽；二次脱敏幂等；超长截断带标记；None 原样。"""
        out1 = lib.sanitize_secret_text("token=abcdef1234567890",
                                        extra_secrets=["abcdef1234567890"])
        assert "abcdef1234567890" not in out1
        out2 = lib.sanitize_secret_text(out1, extra_secrets=["abcdef1234567890"])
        assert out1 == out2  # 幂等：二次脱敏不产生差异/新泄漏
        long_text = "x" * 5000
        out3 = lib.sanitize_secret_text(long_text, max_length=100)
        assert len(out3) <= 100 + len("...[truncated]")
        assert out3.endswith("...[truncated]")
        assert lib.sanitize_secret_text(None) is None


class TestLenientJsonl:
    """CC-LLM-MB-36：损坏行容错、审计内容安全、原文件只读。"""

    def test_cc_mb_36_lenient_read_and_audit(self, tmp_path):
        """好行按序返回；坏 JSON/非对象/缺 key 行登记行号与脱敏预览。"""
        p = tmp_path / "r.jsonl"
        good1 = '{"key": "DDB-L1-0001", "call_ok": true}\n'
        good2 = '{"key": "DDB-L1-0002"}\n'
        p.write_text(
            good1 + "{broken json\n" + "[1, 2, 3]\n" + '{"no_key": true}\n'
            + "\n" + good2, encoding="utf-8")
        records, corrupt = lib.load_jsonl_lenient(p)
        assert [r["key"] for r in records] == ["DDB-L1-0001", "DDB-L1-0002"]
        assert [c["line_no"] for c in corrupt] == [2, 3, 4]
        assert all("preview" in c and "error" in c for c in corrupt)
        # 原文件字节不被读取操作修改
        before = p.read_bytes()
        lib.load_jsonl_lenient(p)
        assert p.read_bytes() == before

    def test_cc_mb_36_empty_and_missing_file(self, tmp_path):
        """缺失文件与纯空白文件均返回 ([], [])，不抛异常。"""
        assert lib.load_jsonl_lenient(tmp_path / "missing.jsonl") == ([], [])
        empty = tmp_path / "empty.jsonl"
        empty.write_text("\n  \n", encoding="utf-8")
        assert lib.load_jsonl_lenient(empty) == ([], [])

    def test_cc_mb_36_corrupt_preview_sanitized(self, tmp_path):
        """损坏行里若夹带假密钥，审计 preview 必须脱敏。"""
        p = tmp_path / "secret.jsonl"
        p.write_text('{"key": "x", "e": "Bearer sk-fake-abcdef1234567890" broken\n',
                     encoding="utf-8")
        records, corrupt = lib.load_jsonl_lenient(p)
        assert records == [] and len(corrupt) == 1
        assert "sk-fake-abcdef1234567890" not in corrupt[0]["preview"]


class TestAgreementStats:
    """CC-LLM-MB-07/08/41：Cohen's κ 与两两一致率。"""

    def test_cc_mb_07_perfect_and_known_table(self):
        """完全一致 κ=1；手算 2x2 表 κ=0.6。"""
        assert lib.cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
        # 手算 2x2：同序对齐下 labels_a=[R]*5+[S]*5，labels_b 制造已知矩阵
        a = ["reject"] * 5 + ["support"] * 5
        b = ["reject"] * 4 + ["support"] + ["reject"] + ["support"] * 4
        # 混淆：both reject=4, aR/bS=1, aS/bR=1, both support=4
        # po=0.8；pe=0.5*0.5+0.5*0.5=0.5；κ=(0.8-0.5)/0.5=0.6
        assert abs(lib.cohen_kappa(a, b) - 0.6) < 1e-12

    def test_cc_mb_41_single_class_pe_one_and_validation(self):
        """两向量都只有同一标签：po=1, pe=1 → 约定 κ=1.0（不除零）。"""
        assert lib.cohen_kappa(["x", "x"], ["x", "x"]) == 1.0
        # 长度不一致 / 空序列必须 ValueError
        with pytest.raises(ValueError):
            lib.cohen_kappa(["a"], ["a", "b"])
        with pytest.raises(ValueError):
            lib.cohen_kappa([], [])

    def test_cc_mb_08_pairwise_structure_and_means(self):
        """3 run 产生 3 个有序 run 对，一致率/均值与手算一致并做长度校验。"""
        case_ids = ["c1", "c2", "c3", "c4"]
        runs = {
            "r1": ["R", "R", "S", "S"],
            "r2": ["R", "R", "S", "R"],
            "r3": ["R", "S", "S", "S"],
        }
        out = lib.pairwise_label_agreement(runs, case_ids)
        assert len(out["pairwise"]) == 3
        for pair in out["pairwise"]:
            assert set(pair) == {"run_a", "run_b", "n", "agreement", "cohen_kappa"}
            assert pair["n"] == 4
        # r1-r2 一致 3/4=0.75；r1-r3 3/4；r2-r3 2/4=0.5
        agrs = sorted(p["agreement"] for p in out["pairwise"])
        assert agrs == [0.5, 0.75, 0.75]
        assert abs(out["mean_pairwise_agreement"] - 2.0 / 3.0) < 1e-12
        assert 0.0 <= out["mean_pairwise_kappa"] <= 1.0
        with pytest.raises(ValueError):
            lib.pairwise_label_agreement({"r1": ["R"]}, ["c1", "c2"])


class TestMcNemar:
    """CC-LLM-MB-09/40：概率排序双侧精确检验实测向量。"""

    @pytest.mark.parametrize("b,c,p_exact,chi2", [
        (0, 4, 0.125, 2.25), (1, 3, 0.625, 0.25), (2, 2, 1.0, 0.25),
        (0, 5, 0.0625, 3.2), (1, 4, 0.375, 0.8), (2, 3, 1.0, 0.0),
        (0, 1, 1.0, 0.0), (1, 1, 1.0, 0.5), (0, 0, 1.0, 0.0),
    ])
    def test_cc_mb_09_40_known_vectors(self, b, c, p_exact, chi2):
        """9 个设计实测向量：b/c/n、精确 p 与连续性校正卡方全部对齐。"""
        if b == 0 and c == 0:
            # (0,0) 的语义是“非空但逐案完全一致”（0 个不一致对），
            # 不能用空序列构造——空序列按 CC-40 校验应抛 ValueError。
            flags_a = [True, False, True, False]
            flags_b = [True, False, True, False]
        else:
            # 用布尔向量构造恰好 b 个 (True,False) 与 c 个 (False,True)
            flags_a = [True] * b + [False] * c
            flags_b = [False] * b + [True] * c
        r = lib.mcnemar_exact_reject(flags_a, flags_b)
        assert r["b"] == b and r["c"] == c and r["n"] == b + c
        assert abs(r["exact_p"] - p_exact) < 1e-9
        assert abs(r["chi2_cc"] - chi2) < 1e-9
        assert 0.0 <= r["p_chi2_cc"] <= 1.0

    def test_cc_mb_40_validation(self):
        """长度不一致/空/非布尔标志必须 ValueError。"""
        with pytest.raises(ValueError):
            lib.mcnemar_exact_reject([True], [True, False])
        with pytest.raises(ValueError):
            lib.mcnemar_exact_reject([], [])
        with pytest.raises(ValueError):
            lib.mcnemar_exact_reject([1], [0])  # 必须是布尔标志


class TestMetricSeries:
    """CC-LLM-MB-10：逐轮指标序列均值/样本 SD/极差。"""

    def test_cc_mb_10_aggregate(self):
        """5 轮 recall 序列：mean/样本 SD/min/max/range 与 statistics 对齐。"""
        reports = [
            {"llm_arbiter": {"reject": {"recall": v}}}
            for v in (0.70, 0.72, 0.74, 0.76, 0.78)
        ]
        s = lib.aggregate_run_metric_series(reports, "llm_arbiter.reject.recall")
        expected_sd = statistics.stdev([0.70, 0.72, 0.74, 0.76, 0.78])
        assert s["n"] == 5 and abs(s["mean"] - 0.74) < 1e-12
        assert abs(s["sd"] - expected_sd) < 1e-12
        assert s["min"] == 0.70 and s["max"] == 0.78
        assert abs(s["range"] - 0.08) < 1e-12

    def test_cc_mb_10_single_run_sd_zero_and_missing(self):
        """单 run SD 约定 0.0；点分路径缺失抛 KeyError。"""
        s = lib.aggregate_run_metric_series(
            [{"a": {"b": 0.5}}], "a.b")
        assert s["sd"] == 0.0 and s["mean"] == 0.5
        with pytest.raises(KeyError):
            lib.aggregate_run_metric_series([{"a": {}}], "a.b.c")


class TestLegacyGuardAndDetailSink:
    """CC-LLM-MB-06：旧默认文件 model 不一致 fail closed；detail 槽计量。"""

    def test_cc_mb_06_guard_legacy_model(self, tmp_path):
        """已存在旧默认 JSONL 的最新 model 与配置不一致→ConfigError。"""
        p = tmp_path / "llm_arbiter_responses.jsonl"
        lib.append_jsonl(p, {"key": "DDB-L1-0001", "model": "other-model",
                             "call_ok": True})
        with pytest.raises(lib.ConfigError):
            lib.guard_legacy_path_model(p, "qwen-flash")
        # 一致放行
        lib.guard_legacy_path_model(p, "other-model")
        # 文件不存在/空文件放行
        lib.guard_legacy_path_model(tmp_path / "none.jsonl", "qwen-flash")
        empty = tmp_path / "empty.jsonl"
        empty.write_text("", encoding="utf-8")
        lib.guard_legacy_path_model(empty, "qwen-flash")

    def _mock_client(self, handler):
        """构造 MockTransport 注入的 AsyncOpenAI（仅传输层 fake，被测逻辑真实）。"""
        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        # 显式关闭 openai SDK 隐藏重试，避免与 chat_with_retry 应用层重试叠加
        return AsyncOpenAI(base_url="http://test.local/v1", api_key="test",
                           max_retries=0, http_client=http_client)

    def test_cc_mb_44_detail_sink_and_sanitized_error(self):
        """重试耗尽：二元组仍是 (None, err)，detail 写 attempts/usage/耗时，
        且异常文本中的假 key 被脱敏（MockTransport 注入，无真实网络）。"""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                "boom Authorization: Bearer sk-fake-DETAIL-1234567890",
                request=request)

        client = self._mock_client(handler)
        detail: dict = {}
        text, err = asyncio.run(lib.chat_with_retry(
            client, "m", [{"role": "user", "content": "hi"}],
            stats=lib.CallStats(), semaphore=asyncio.Semaphore(1),
            max_retries=0, backoff_base=0, detail=detail))
        assert text is None
        assert err is not None
        assert "sk-fake-DETAIL-1234567890" not in err
        assert detail["attempts"] == 1
        assert detail["prompt_tokens"] == 0 and detail["completion_tokens"] == 0
        assert detail["total_tokens"] == 0
        assert isinstance(detail["latency_seconds"], float)
        assert detail["latency_seconds"] >= 0.0

    def test_detail_sink_success_usage_accumulates(self):
        """成功路径 detail 记录真实 usage 与 attempt=1（用 MockTransport 响应）。"""

        def handler(request: httpx.Request) -> httpx.Response:
            body = {"id": "x", "object": "chat.completion", "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop",
                                 "message": {"role": "assistant", "content": "OK"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7,
                              "total_tokens": 18}}
            return httpx.Response(200, json=body)

        client = self._mock_client(handler)
        detail: dict = {}
        text, err = asyncio.run(lib.chat_with_retry(
            client, "m", [{"role": "user", "content": "hi"}],
            stats=lib.CallStats(), semaphore=asyncio.Semaphore(1),
            max_retries=0, detail=detail))
        assert err is None and text == "OK"
        assert detail["attempts"] == 1
        assert detail["prompt_tokens"] == 11
        assert detail["completion_tokens"] == 7
        assert detail["total_tokens"] == 18
        assert isinstance(detail["latency_seconds"], float)


class TestCCMB43WriteFailureAndCliExit:
    """CC-43：写盘失败不静默——库函数穿透 + 真实 CLI 入口 exit 2 且无 traceback。"""

    def test_append_jsonl_propagates_oserror(self, tmp_path):
        """append_jsonl 目标父级是普通文件时 OSError 必须原样抛出，禁止吞异常。"""
        blocker_file = tmp_path / "not_a_directory"
        blocker_file.write_text("x", encoding="utf-8")
        with pytest.raises(OSError):
            lib.append_jsonl(blocker_file / "responses.jsonl", {"k": "v"})

    @pytest.mark.parametrize(
        "script_name,report_name",
        [
            ("run_llm_arbiter_experiment.py",
             "llm_arbiter_report__cc43__smoke24.json"),
            ("run_llm_debate_experiment.py",
             "llm_debate_report__cc43__smoke24.json"),
            ("run_llm_multiround_debate_experiment.py",
             "llm_multiround_debate_report__cc43__smoke24.json"),
        ],
    )
    def test_cli_report_write_failure_exit2_without_traceback(
        self, tmp_path, script_name, report_name
    ):
        """真实子进程跑 --phase analyze：报告路径被目录占位 → exit 2，
        stderr 只有脱敏单行，不得出现 Traceback，也不得触网（analyze 离线）。"""
        import subprocess

        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # 预建与报告同名的目录，使 open(report, "w") 抛 IsADirectoryError
        (ddb / report_name).mkdir()
        script_path = _SCRIPTS_DIR / script_name
        proc = subprocess.run(
            [
                sys.executable, str(script_path),
                "--phase", "analyze",
                "--model-tag", "cc43",
                "--run-id", "smoke24",
                "--subset-size", "24",
                "--ddb-dir", str(ddb),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 2, proc.stderr + proc.stdout
        # 判定经 __main__ 的 OSError 处理器终止（而非未捕获异常 exit 1）：
        # stderr 最后一个非空行必须是脱敏后的单行“文件写入失败：…”。
        # 注意：导入链上既有 run_baseline_comparison 可能触发 OmniPath 的
        # 网络超时 WARNING（环境噪声，内含 Traceback 字样但与本路径无关），
        # 因此不能全局禁止 "Traceback" 字符串，只锁定写盘错误被收口为末行。
        stderr_lines = [ln for ln in proc.stderr.splitlines() if ln.strip()]
        assert stderr_lines, proc.stderr
        last_line = stderr_lines[-1]
        assert last_line.startswith("文件写入失败：")
        assert "Is a directory" in last_line or "Errno 21" in last_line
        # 写盘错误不得附带 Python 堆栈帧（末行即完整脱敏消息）
        assert "line " not in last_line and "Traceback" not in last_line
