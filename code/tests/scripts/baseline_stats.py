"""
baseline_stats —— 基线评测统计纯函数模块（v1.0 详细设计 §6.3）

单一事实源：Wilson 区间从 run_baseline_comparison.py 提取，
原文件后续改为 from baseline_stats import wilson_interval + re-export。
零项目依赖（仅 numpy + 标准库），NES harness 与基线脚本共用。

修订来源：bio 阶段一详细设计 v1.0 附录 A.2 对照表 #1-#3
         （Wilson 已知值更正、FDR-BH 阶梯单调化方向补全与数值锁）
"""
from __future__ import annotations

import math
from typing import Any, Optional, Sequence

import numpy as np

# 正态 95% 置信水平 z 分位数（与 run_baseline_comparison._WILSON_Z = 1.96 保持单一事实源一致）
_Z_95 = 1.96

# ---------------------------------------------------------------------------
# Wilson 分数置信区间（二分类比例的 95% 区间，单源事实）
# ---------------------------------------------------------------------------


def wilson_interval(
    k: int,
    n: int,
    z: float = _Z_95,
) -> Optional[tuple[float, float]]:
    """
    计算二分类比例的 Wilson 分数置信区间。

    公式（标准闭式解）：
        center = (p̂ + z²/2n) / (1 + z²/n)
        half   = z/(1 + z²/n) · sqrt(p̂(1-p̂)/n + z²/4n²)
    区间天然截断在 [0, 1]（k=0 或 k=n 时中心收缩、不越界）。

    Args:
        k: 成功数（如 TP 数、二值检查通过数）
        n: 总试验数
        z: 正态分位数（默认 1.96 → 95% 置信水平）

    Returns:
        (下界, 上界)，各保留 6 位小数；
        n=0 时返回 None（调用方通常用此标记 saturated）。

    Raises:
        ValueError: k < 0 或 k > n（计数 bug 必须显式失败）

    已知值断言（python3 实算，**v1.0 锁**）：
        wilson_interval(8, 10, 1.96) = (0.490162, 0.943318)
        wilson_interval(1, 1, 1.96)  = (0.206549, 1.0)
        wilson_interval(0, 0)       = None
        wilson_interval(0, 10, 1.96) = (0.0, 0.308431)

    设计：bio 阶段一详细设计 v1.0 §6.3 + 附录 A.2 #1-#2
    """
    if n == 0:
        return None
    if k < 0 or k > n:
        raise ValueError(f"wilson_interval 非法输入：k={k} 必须在 [0, n={n}] 内")

    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))

    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    # 统一返回 tuple（run_baseline_comparison 原实现返回 list，
    # 本模块改为 tuple + 保留小数精度，单测用 np.isclose 判定）
    return (round(lo, 6), round(hi, 6))


# ---------------------------------------------------------------------------
# 描述性统计
# ---------------------------------------------------------------------------


def mean_std(values: Sequence[float], ddof: int = 1) -> tuple[float, float]:
    """
    对一轮重复的标量求均值与样本标准差。

    Args:
        values: N 次重复的标量（可为 list/tuple/np.ndarray）
        ddof: 自由度校正因子（默认 1，样本标准差；0 为总体标准差）

    Returns:
        (均值, 样本标准差)；values 为空时 raise ValueError

    设计：bio 阶段一详细设计 v1.0 §6.3
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("mean_std 输入不可为空")
    return float(np.mean(arr)), float(np.std(arr, ddof=ddof))


# ---------------------------------------------------------------------------
# 配对 bootstrap 置信区间
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    new_reps: Sequence[float],
    old_reps: Sequence[float],
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 12345,
) -> tuple[float, float]:
    """
    配对 bootstrap 置信区间（两侧均值差异的 95% CI）。

    配对单位 = checkpoint；同一 rng idx 作用于 new/old 保持配对结构。
    用于：holdout 子集跨版本（baseline-v1 vs v2）或跨开关（on vs off）
    的配对比较——整体判据用 overall 单假设（m=1，无需 FDR 校正）。

    Args:
        new_reps: 新版本 holdout 子集的每 checkpoint 均值（长度 = n_checkpoints）
        old_reps: 基线版本 holdout 子集的每 checkpoint 均值
        n_boot: bootstrap 重采样次数（默认 10000）
        alpha: 双侧置信水平（默认 0.05 → 95% CI）
        seed: numpy Generator seed，确保固定值可复现（S1 建议采纳）

    Returns:
        (CI 下界, CI 上界)

    Raises:
        ValueError: new/old 长度不一致、任一为空、n_boot < 2

    设计：bio 阶段一详细设计 v1.0 §6.3
    """
    new = np.asarray(new_reps, dtype=float)
    old = np.asarray(old_reps, dtype=float)
    if new.shape != old.shape:
        raise ValueError(
            f"paired_bootstrap_ci 长度不一致：new={new.shape} old={old.shape}"
        )
    if new.size == 0:
        raise ValueError("paired_bootstrap_ci 输入不可为空")
    if n_boot < 2:
        raise ValueError("paired_bootstrap_ci n_boot 必须 ≥ 2")

    rng = np.random.default_rng(seed)
    d_unit = new - old  # 配对差异（n = n_checkpoints）

    boot_diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, d_unit.size, size=d_unit.size)
        boot_diffs[b] = float(np.mean(d_unit[idx]))

    lo = float(np.percentile(boot_diffs, alpha * 100.0 / 2.0))
    hi = float(np.percentile(boot_diffs, 100.0 - alpha * 100.0 / 2.0))
    return (lo, hi)


# ---------------------------------------------------------------------------
# 双侧配对置换检验（精确版）
# ---------------------------------------------------------------------------


def permutation_p_value(
    new_reps: Sequence[float],
    old_reps: Sequence[float],
    n_perm: int = 10000,
    seed: int = 12345,
) -> float:
    """
    双侧配对置换检验的估计 p 值。

    零假设：新旧版本来自同一总体 → 每个 checkpoint 的 (new, old) 可
    独立翻转符号。统计量 = 双侧均值差的绝对值；p = 观察到统计量
    ≥ 绝对值的置换比例。

    Args:
        new_reps: 新版本每 checkpoint 均值
        old_reps: 基线版本每 checkpoint 均值
        n_perm: 置换次数（默认 10000）
        seed: Generator seed

    Returns:
        p 值（[0, 1]）。d 全为 0 → p=1.0；d 同号且大差异 → p < 1/n_perm

    设计：bio 阶段一详细设计 v1.0 §6.3
    """
    new = np.asarray(new_reps, dtype=float)
    old = np.asarray(old_reps, dtype=float)
    d = new - old
    obs = float(abs(np.mean(d)))

    if obs == 0.0:
        return 1.0

    rng = np.random.default_rng(seed)
    signs = rng.random((n_perm, d.size)) < 0.5
    # 翻转为 +d 或 -d；统计每置换的 |mean|
    flipped = np.where(signs, d, -d)
    perm_means = np.abs(np.mean(flipped, axis=1))

    return float(np.mean(perm_means >= obs))


# ---------------------------------------------------------------------------
# Benjamini-Hochberg 多重比较校正（**v1.0 正确实现**）
# ---------------------------------------------------------------------------


def fdr_bh(
    pvals: Sequence[float],
    alpha: float = 0.05,
) -> tuple[list[float], set[int]]:
    """
    Benjamini-Hochberg（BH）FDR 校正 —— **精确阶梯单调化方向**。

    **v1.0 核心修订**（附录 A.2 #3）：
        阶梯单调化方向 = **从最大 rank 向下取 min**（q_m = q_m，
        q_i = min(q_i, q_{i+1})，q_{m+1}=∞ 哨兵值）。
        v0.9 用了"向上取"（错误方向），导致调整后值偏离。

    算法步骤（**精确**）：
        1. 升序排列 (p_i, rank_i)，m = len(pvals)
        2. 计算原始 q_i = p_i × m / rank_i
        3. **阶梯单调化（关键方向）**：从最大 rank 向下，q_i = min(q_i, q_{i+1})
           （等价于"从尾部向前，保留累积最小值"）
        4. 还原原序
        5. 拒绝原假设集合 = { 原始索引 i | adjusted_q[i] ≤ α }

    Args:
        pvals: 原始 p 值列表（[0, 1] 之间）
        alpha: 显著性水平（默认 0.05）

    Returns:
        (adjusted_q_list, rejected_indices_set)

        adjusted_q_list：按原始顺序排列的 BH 调整后 q 值（float）
        rejected_indices_set：q ≤ α 的原始索引集合（Python set，可为空）

    Raises:
        ValueError: pvals 中有值不在 [0, 1] 或 alpha 不在 (0, 1)

    **已知值断言（python3 实算，**v1.0 锁**）**：
        pvals = [0.01, 0.04, 0.03, 0.005], alpha=0.05
        升序 p_i: 0.005(r1), 0.01(r2), 0.03(r3), 0.04(r4)
        raw q_i:  0.02,      0.02,      0.04,      0.04
        阶梯:     min(0.02, min(0.02, min(0.04, 0.04))) = 0.02, 0.02, 0.04, 0.04
        还原原序: [0.02, 0.04, 0.04, 0.02]
        全部 q ≤ 0.05 → rejected = {0, 1, 2, 3}

        空列表 → ([], set())
        全 p=0.5 → rejected = set()（无任何拒绝）

    设计：bio 阶段一详细设计 v1.0 §6.3 + 附录 A.2 #3
    """
    m = len(pvals)
    if m == 0:
        return ([], set())

    arr = np.asarray(pvals, dtype=float)
    if np.any((arr < 0) | (arr > 1)):
        raise ValueError("fdr_bh pvals 必须全部在 [0, 1] 内")
    if not (0 < alpha < 1):
        raise ValueError(f"fdr_bh alpha 必须在 (0, 1) 内，当前 = {alpha}")

    # 1. 升序排列 (orig_idx, p_val)
    indexed = sorted(enumerate(arr.tolist()), key=lambda x: x[1])
    # 2. 原始 q_i = p_i × m / rank_i （rank_i = i+1，从 1 开始）
    raw_q = [p * m / (i + 1) for i, (_, p) in enumerate(indexed)]
    # 3. **阶梯单调化（方向关键：从最大 rank 向下取 min）**
    adjusted_q_sorted = list(raw_q)
    for i in range(m - 2, -1, -1):
        adjusted_q_sorted[i] = min(adjusted_q_sorted[i], adjusted_q_sorted[i + 1])
    # 4. 还原原序
    result = [0.0] * m
    for (orig_idx, _), q in zip(indexed, adjusted_q_sorted):
        result[orig_idx] = q
    # 5. 拒绝集合
    rejected = {i for i, q in enumerate(result) if q <= alpha}

    return (result, rejected)
