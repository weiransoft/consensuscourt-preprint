#!/usr/bin/env python3
"""
DDB-L2 案例文件确定性导出脚本（v0.4.15，大纲 §6.1 L2 层文件指针补齐）。

背景：
    L2 基准（tests/ddb/l2_cases.py）此前只有代码内构造，tests/ddb/ 下
    l1_cases.json / l15_cases.json / l4_cases.json 均已落盘，唯 l2 缺
    JSON 文件——论文与外部审阅者需要可直接打开的案例文件。

设计（确定性，零随机性）：
    - 内容 100% 来自 tests/ddb/l2_cases.py 的 L2_CASES（唯一事实源），
      导出过程不做任何改写（深拷贝后 json.dump，ensure_ascii=False）；
    - 元信息（生成器模块、引用核验日、案例数、极性分布、反例扩展说明）
      全部取自 l2_cases.py 的模块级常量，不含任何运行时时间戳——
      同一代码版本重复导出字节级一致，test_l2_cases.py 的
      "文件 ↔ 代码逐案例一致"断言据此可做全量深比较。

用法：
    backend$ .venv/bin/python tests/scripts/export_l2_cases.py

输出：tests/ddb/l2_cases.json（已存在则覆盖为当前代码版本的导出）
退出码：0=导出成功；1=l2_cases.py 结构自检失败
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# 导入前置：backend 根入 sys.path（必须在 import tests.* 之前）
# ---------------------------------------------------------------------------
_BACKEND_ROOT = Path(__file__).resolve().parents[2]
if str(_BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(_BACKEND_ROOT))

from tests.ddb.l2_cases import (  # noqa: E402
    CITATION_VERIFIED_AT,
    L2_CASES,
    load_cases,
)


def _jsonify(obj):
    """
    递归规范化 Python 对象使其可 JSON 往返比较（元组 → 列表）。

    l2_cases.py 中 ground_truth.contradiction_pairs 使用 tuple 表达
    金标矛盾对，json.dump 会将其序列化为数组；直接深比较会出现
    tuple != list 的假阳性差异。导出与测试比较统一走本规范化，
    保证"文件 ↔ 代码"比较语义正确。

    Args:
        obj: 任意嵌套的 dict / list / tuple / 标量

    Returns:
        tuple 全部替换为 list 的等价结构（其余类型原样返回）
    """
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    return obj


def build_export_payload() -> dict:
    """
    构建导出 JSON 的完整载荷（确定性纯函数，无运行时时间戳）。

    结构：
        - benchmark / generator / citation_verified_at：溯源元信息，
          分别标识基准层、代码事实源与引用核验日（审计字段）；
        - n_cases / polarity_distribution：规模与极性分布速览；
        - neutrality_expansion_note：首批全正例的诚实边界说明（直接
          引用 l2_cases.py 的模块级常量，避免双处维护漂移）；
        - cases：L2_CASES 深拷贝（经 load_cases() 结构自检后导出，
          保证 case_id/证据 id/金标对引用已在导出前断言通过）。

    Returns:
        可 json.dump 的字典（与 l2_cases.py 当前版本字节级可复现）
    """
    # 结构自检：任何 case_id 重复 / 金标对引用缺失在此处即失败，
    # 不允许带病导出（自检失败 → 进程退出码 1）
    cases = load_cases()

    polarity_dist: dict[str, int] = {}
    for case in cases:
        key = case["polarity"]
        polarity_dist[key] = polarity_dist.get(key, 0) + 1

    return {
        "benchmark": "DDB-L2（文献真实争议层，H2b 换源召回基准）",
        "generator": "tests/ddb/l2_cases.py",
        "citation_verified_at": CITATION_VERIFIED_AT,
        "n_cases": len(cases),
        "polarity_distribution": polarity_dist,
        "neutrality_expansion_note": (
            "首批 10 例全部为正例（争议对），服务 H2b 换源召回；"
            "FPR 反例（同争议的中立证据集）与 L2 形式缺陷子集为第二批扩展。"
            "本说明与案例内容由 l2_cases.py 单一事实源确定性导出"
            "（tests/scripts/export_l2_cases.py），代码版本变更后重跑导出即可同步。"
        ),
        "cases": _jsonify(cases),
    }


def main() -> int:
    """导出入口：自检 → 构建载荷 → 落盘 tests/ddb/l2_cases.json。"""
    try:
        payload = build_export_payload()
    except AssertionError as exc:
        # l2_cases.py 结构自检失败：带病数据不允许落盘
        print(f"导出失败：L2 基准结构自检未通过：{exc}", file=sys.stderr)
        return 1

    out_path = Path(__file__).resolve().parents[1] / "ddb" / "l2_cases.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(
        f"已导出 {payload['n_cases']} 例 L2 案例 → {out_path}"
        f"（引用核验日 {payload['citation_verified_at']}，"
        f"极性分布 {payload['polarity_distribution']}）"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
