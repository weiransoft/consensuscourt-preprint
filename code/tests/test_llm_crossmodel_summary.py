"""CC-LLM-MB-30～35/37：跨后端汇总器离线测试。

覆盖：文件发现与 smoke 隔离（30）、主对照数值与冻结标签（31）、
K=5 稳定性与 McNemar 接线（32）、--expected-runs 门禁（33）、
Markdown 产物（34）、源红线透传（35）、跨 run 隔离与配对错误（37）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# 与现有两个 LLM 测试模块相同的 sys.path 注入（backend 根 + scripts 目录）
_BACKEND_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_BACKEND_ROOT), str(_BACKEND_ROOT / "tests" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import run_llm_crossmodel_summary as summ  # noqa: E402


def _raw_verdict_json(verdict: str) -> str:
    """构造能通过 parse_verdict_json 防篡改重解析的最小真实裁决 JSON 文本。"""
    return json.dumps(
        {"verdict": verdict, "confidence": 0.9, "rationale": "离线 fixture 裁决"},
        ensure_ascii=False,
    )


def _write_run(ddb: Path, protocol: str, tag: str, run: str,
               case_verdicts: dict, *, frozen_filename: bool = False,
               subset: dict | None = None, violations: list | None = None,
               recall: float = 0.5, fpr: float = 0.5,
               accuracy: float = 0.6, precision: float = 0.4,
               recall_ci=(0.1, 0.9), fpr_ci=(0.2, 0.8),
               models: list | None = None,
               parse_failures: int = 0, call_failures: int = 0):
    """在 tmp ddb 写一对“报告 JSON + 配对 JSONL”，返回两个路径。

    Args:
        case_verdicts: ``{case_id: verdict 或 None}``；None 模拟调用失败记录。
        frozen_filename: True 时使用冻结旧文件名（仅 arbiter/debate 支持）。
        其余参数直接写入报告对应字段，供数值一致性断言。
    """
    if frozen_filename:
        rep_name = {
            "arbiter": "llm_arbiter_report.json",
            "debate": "llm_debate_report.json",
        }[protocol]
        jsonl_name = {
            "arbiter": "llm_arbiter_responses.jsonl",
            "debate": "llm_debate_responses.jsonl",
        }[protocol]
    else:
        run_suffix = "" if run == "r1" else f"__{run}"
        rep_name = f"llm_{protocol}_report__{tag}{run_suffix}.json"
        jsonl_name = f"llm_{protocol}_responses__{tag}{run_suffix}.jsonl"
    rep_path = ddb / rep_name
    jsonl_path = ddb / jsonl_name
    node_key = summ.PROTOCOL_NODE_KEY[protocol]
    report = {
        "experiment": "离线 fixture 报告",
        "model": (models or [tag])[-1],
        "models_present": models or [tag],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 2048,
        "pool_composition": {"n_positive": 2, "n_negative": 2},
        node_key: {
            "reject": {
                "n": len(case_verdicts),
                "recall": recall,
                "fpr": fpr,
                "accuracy": accuracy,
                "precision": precision,
                "recall_ci95": list(recall_ci),
                "fpr_ci95": list(fpr_ci),
            }
        },
        "parse_failures": parse_failures,
        "call_failures": call_failures,
        "red_line_violations": violations or [],
        # 真实新报告在全量模式回退标准案例池；fixture 显式给小集合以隔离测试
        "case_ids": list(case_verdicts.keys()),
        "subset": subset,
    }
    rep_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    records = []
    for cid, verdict in case_verdicts.items():
        if protocol == "arbiter":
            key, role = cid, None
        else:
            key, role = f"{cid}#judge", "judge"
        if verdict is None:
            records.append({
                "key": key, "case_id": cid, "role": role, "model": tag,
                "call_ok": False, "parse_ok": False, "parsed_verdict": None,
                "raw_response": None, "call_error": "fixture 模拟调用失败",
                "prompt_sha256": "fixture-fp", "timestamp": "2026-12-20T00:00:00",
            })
        else:
            records.append({
                "key": key, "case_id": cid, "role": role, "model": tag,
                "call_ok": True, "parse_ok": True, "parsed_verdict": verdict,
                "raw_response": _raw_verdict_json(verdict), "call_error": None,
                "prompt_sha256": "fixture-fp", "timestamp": "2026-12-20T00:00:00",
            })
    jsonl_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
        encoding="utf-8",
    )
    return rep_path, jsonl_path


def _argv(ddb: Path, tmp_path: Path, *extra: str) -> list[str]:
    """构造隔离输出的 main argv（所有产物都落在 tmp_path）。"""
    return [
        "--ddb-dir", str(ddb),
        "--output", str(tmp_path / "summary.json"),
        "--markdown", str(tmp_path / "table.md"),
        *extra,
    ]

class TestDiscovery:
    """CC-LLM-MB-30：冻结+带标签发现、smoke 默认排除、文件清单。"""

    def test_cc_mb_30_discovery_and_smoke_separation(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # 两个冻结旧文件（逻辑标签 qwen_flash/r1）
        _write_run(ddb, "arbiter", "qwen_flash", "r1", {"D1": "reject"},
                   frozen_filename=True, recall=0.9833)
        _write_run(ddb, "debate", "qwen_flash", "r1", {"D1": "conditional"},
                   frozen_filename=True, recall=0.7)
        # qwen4_loop 的 A 三 run；glm 的 B0 两 run
        for run in ("r1", "r2", "r5"):
            _write_run(ddb, "arbiter", "qwen4_loop", run, {"D1": "reject"})
        for run in ("r1", "r2"):
            _write_run(ddb, "debate", "glm_5_3_flash", run, {"D1": "support"})
        # 一个 smoke24 子集 run（必须默认进 smoke_runs 而非主聚合）
        _write_run(
            ddb, "arbiter", "qwen4_loop", "smoke24", {"S1": "reject"},
            subset={"size": 24, "seed": 42, "case_ids": ["S1"]},
        )
        # 一个无法识别的 llm_ 前缀杂项文件，应进 ignored 清单而非被误解析
        (ddb / "llm_notes.txt").write_text("misc", encoding="utf-8")

        result = summ.discover_entries(ddb)
        keys = {(e.protocol, e.tag, e.run_id) for e in result.entries}
        assert ("arbiter", "qwen_flash", "r1") in keys
        assert ("debate", "qwen_flash", "r1") in keys
        assert ("arbiter", "qwen4_loop", "r5") in keys
        assert ("debate", "glm_5_3_flash", "r2") in keys
        smoke = [e for e in result.entries if e.is_smoke]
        assert len(smoke) == 1 and smoke[0].run_id == "smoke24"
        assert "llm_notes.txt" in result.inventory["ignored_llm_files"]

        summary, errors = summ.build_summary(ddb)
        top_required = {
            "generated_at", "benchmark", "discovery", "backends",
            "primary_comparison", "stability", "paired_mcnemar",
            "smoke_runs", "source_red_line_violations", "coverage",
            "discovery_errors",
        }
        assert top_required <= set(summary.keys())
        # 主对照只收 r1：冻结 2 + qwen A r1 + glm B0 r1 = 4 行，无 smoke
        primary_keys = {(r["backend"], r["protocol"])
                        for r in summary["primary_comparison"]}
        assert primary_keys == {
            ("qwen_flash", "arbiter"), ("qwen_flash", "debate"),
            ("qwen4_loop", "arbiter"), ("glm_5_3_flash", "debate"),
        }
        assert len(summary["smoke_runs"]) == 1
        assert summary["smoke_runs"][0]["run_id"] == "smoke24"
        # 所有报告都有唯一配对 JSONL，因此无 discovery 错误
        assert errors == []

class TestPrimaryAndVectors:
    """CC-LLM-MB-31：主对照表数值与源报告一致；保守 reject 向量正确。"""

    def test_cc_mb_31_primary_values_and_frozen_mapping(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        _write_run(
            ddb, "arbiter", "qwen_flash", "r1", {"D1": "reject"},
            frozen_filename=True, recall=0.9833, fpr=0.5,
            accuracy=0.6394, precision=0.4436,
            recall_ci=(0.9114, 0.9971), fpr_ci=(0.4205, 0.5795),
        )
        _write_run(
            ddb, "arbiter", "qwen4_loop", "r1",
            {"D1": "reject", "D2": "support", "D3": None},
            recall=0.9, fpr=0.4, accuracy=0.7, precision=0.6,
        )
        summary, errors = summ.build_summary(ddb)
        assert errors == []
        rows = {(r["backend"], r["protocol"]): r
                for r in summary["primary_comparison"]}
        frozen = rows[("qwen_flash", "arbiter")]
        assert frozen["frozen"] is True
        assert frozen["recall"] == 0.9833
        assert frozen["recall_ci95"] == [0.9114, 0.9971]
        assert frozen["fpr_ci95"] == [0.4205, 0.5795]
        qwen = rows[("qwen4_loop", "arbiter")]
        assert qwen["frozen"] is False and qwen["n"] == 3
        assert qwen["recall"] == 0.9 and qwen["accuracy"] == 0.7

        # 向量：D1 reject→True；D2 support→False；D3 调用失败→保守 False
        entry = next(e for e in summ.discover_entries(ddb).entries
                     if e.tag == "qwen4_loop")
        vec = summ.build_run_vectors(entry, ["D1", "D2", "D3"])
        assert vec["case_ids"] == ["D1", "D2", "D3"]
        assert vec["reject_flags"] == [True, False, False]
        assert vec["clean_verdicts"][2] is None

    def test_cc_mb_31_debate_uses_judge_key(self, tmp_path):
        """B0/B2 必须读 case_id#judge 记录，而非控方/辩方记录。"""
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        _write_run(ddb, "debate", "glm_5_3_flash", "r1",
                   {"C1": "conditional", "C2": "reject"})
        entry = summ.discover_entries(ddb).entries[0]
        vec = summ.build_run_vectors(entry, ["C1", "C2"])
        # conditional 在 reject 口径不算拦下；reject 算拦下
        assert vec["reject_flags"] == [False, True]

class TestStabilityAndMcNemar:
    """CC-LLM-MB-32：K=5 聚合、两两一致率与配对检验接到 lib 真实函数。"""

    def test_cc_mb_32_stability_series_agreement_and_mcnemar(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # xback：5 个 r，逐轮 recall 递增；裁决向量五轮完全相同
        recalls = [0.5, 0.6, 0.7, 0.8, 0.9]
        for i, run in enumerate(("r1", "r2", "r3", "r4", "r5")):
            _write_run(
                ddb, "arbiter", "xback", run,
                {"C1": "support", "C2": "support",
                 "C3": "support", "C4": "support"},
                recall=recalls[i], fpr=0.2 + 0.01 * i,
            )
        # yback r1：四案全部 reject → 与 xback r1 形成 (b=0,c=4)
        _write_run(
            ddb, "arbiter", "yback", "r1",
            {"C1": "reject", "C2": "reject", "C3": "reject", "C4": "reject"},
            recall=1.0, fpr=0.0,
        )
        summary, errors = summ.build_summary(ddb)
        assert errors == []

        stab = summary["stability"]["xback|arbiter"]
        assert stab["runs"] == ["r1", "r2", "r3", "r4", "r5"]
        recall_series = stab["metric_series"]["recall"]
        assert recall_series["values"] == recalls
        assert recall_series["n"] == 5
        assert abs(recall_series["mean"] - 0.7) < 1e-12
        assert recall_series["min"] == 0.5 and recall_series["max"] == 0.9
        # 五轮裁决完全一致：两两 agreement=1、κ=1
        agr = stab["agreement"]
        assert len(agr["pairwise"]) == 10
        assert agr["mean_pairwise_agreement"] == 1.0
        assert agr["mean_pairwise_kappa"] == 1.0

        pairs = summary["paired_mcnemar"]["arbiter"]
        pair = next(p for p in pairs
                    if p["backend_x"] == "xback" and p["backend_y"] == "yback")
        assert pair["n"] == 4 and pair["b"] == 0 and pair["c"] == 4
        assert abs(pair["exact_p"] - 0.125) < 1e-9
        assert abs(pair["chi2_cc"] - 2.25) < 1e-9
        assert pair["aligned_cases"] == 4

class TestExpectedRunsGate:
    """CC-LLM-MB-33：缺轮 exit 1 且 coverage 标缺口；补齐后 exit 0。"""

    def test_cc_mb_33_gate_missing_then_complete(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # 先缺 r3
        for run in ("r1", "r2", "r4", "r5"):
            _write_run(ddb, "arbiter", "qwen4_loop", run, {"C1": "reject"})
        rc = summ.main(_argv(ddb, tmp_path, "--expected-runs", "5"))
        assert rc == 1
        saved = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        cov = saved["coverage"]["qwen4_loop|arbiter"]
        assert cov["expected_runs"] == 5
        assert cov["missing"] == ["r3"]
        assert cov["complete"] is False

        # 补齐 r3 后同一命令必须 exit 0
        _write_run(ddb, "arbiter", "qwen4_loop", "r3", {"C1": "reject"})
        rc2 = summ.main(_argv(ddb, tmp_path, "--expected-runs", "5"))
        assert rc2 == 0
        saved2 = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
        cov2 = saved2["coverage"]["qwen4_loop|arbiter"]
        assert cov2["missing"] == [] and cov2["complete"] is True

class TestMarkdownAndRedlines:
    """CC-LLM-MB-34/35：Markdown 关键内容；源红线原样透传且不改源文件。"""

    def test_cc_mb_34_markdown_contains_rows_and_ci(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        _write_run(
            ddb, "arbiter", "qwen_flash", "r1", {"D1": "reject"},
            frozen_filename=True, recall=0.9833, fpr=0.5,
            recall_ci=(0.9114, 0.9971), fpr_ci=(0.4205, 0.5795),
        )
        rc = summ.main(_argv(ddb, tmp_path))
        assert rc == 0
        md = (tmp_path / "table.md").read_text(encoding="utf-8")
        assert "自动生成" in md
        assert "qwen_flash" in md and "arbiter" in md
        assert "0.9833" in md
        assert "0.9114" in md and "0.9971" in md
        assert "McNemar" in md

    def test_cc_mb_35_source_redlines_passthrough_without_mutation(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        rep_path, _ = _write_run(
            ddb, "debate", "glm_5_3_flash", "r1", {"C1": "reject"},
            violations=["RL1 违例：1 例无完整控-辩-裁三元组: ['C1']"],
        )
        before = rep_path.read_bytes()
        summary, errors = summ.build_summary(ddb)
        assert len(summary["source_red_line_violations"]) == 1
        item = summary["source_red_line_violations"][0]
        assert item["backend"] == "glm_5_3_flash"
        assert item["protocol"] == "debate"
        assert "RL1" in item["violations"][0]
        # 汇总器只读：源报告字节不变
        assert rep_path.read_bytes() == before

class TestRunIsolationAndPairing:
    """CC-LLM-MB-37：严禁跨 run 合并；配对 0/多个必须报 discovery_errors。"""

    def test_cc_mb_37_no_cross_run_merge_and_pair_errors(self, tmp_path):
        ddb = tmp_path / "ddb"
        ddb.mkdir()
        # 仅有 r2 正式成对产物：C1=reject
        _write_run(ddb, "arbiter", "tagg", "r2", {"C1": "reject"})
        # 故意放一个 r1 JSONL（C1=support），但不存在 r1 报告：
        # 它是孤立文件，绝不能参与 r2 向量去重
        stray_r1 = ddb / "llm_arbiter_responses__tagg__r1.jsonl"
        stray_r1.write_text(json.dumps({
            "key": "C1", "case_id": "C1", "model": "tagg",
            "call_ok": True, "parse_ok": True, "parsed_verdict": "support",
            "raw_response": _raw_verdict_json("support"),
            "prompt_sha256": "x", "timestamp": "2026-12-20T00:00:00",
        }) + "\n", encoding="utf-8")
        r2_entry = next(e for e in summ.discover_entries(ddb).entries
                        if e.run_id == "r2")
        vec = summ.build_run_vectors(r2_entry, ["C1"])
        assert vec["reject_flags"] == [True]  # 未被 r1 的 support 污染

        # r3 报告存在但配对 JSONL 缺失 → discovery 错误（0 配对）
        _write_run(ddb, "arbiter", "tagg", "r3", {"C1": "reject"})
        (ddb / "llm_arbiter_responses__tagg__r3.jsonl").unlink()
        _, errors_missing = summ.build_summary(ddb)
        assert any("r3" in msg and "配对" in msg for msg in errors_missing)

        # r1 报告 + 两个都能解析为 (arbiter,tagg,r1) 的 JSONL
        # （__tagg.jsonl 与 __tagg__r1.jsonl）→ 多配对错误，禁止猜测合并
        _write_run(ddb, "arbiter", "tagg", "r1", {"C1": "reject"})
        (ddb / "llm_arbiter_responses__tagg__r1.jsonl").write_text(
            json.dumps({
                "key": "C1", "case_id": "C1", "model": "tagg",
                "call_ok": True, "parse_ok": True, "parsed_verdict": "support",
                "raw_response": _raw_verdict_json("support"),
                "prompt_sha256": "x", "timestamp": "2026-12-20T00:00:00",
            }) + "\n", encoding="utf-8")
        _, errors_ambiguous = summ.build_summary(ddb)
        assert any("多个 JSONL" in msg for msg in errors_ambiguous)
        # 错误必须透传到顶层 discovery_errors
        saved_summary, _ = summ.build_summary(ddb)
        assert saved_summary["discovery_errors"]
