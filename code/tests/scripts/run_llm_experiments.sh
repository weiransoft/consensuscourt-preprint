#!/usr/bin/env bash
# =============================================================================
# v0.4.17 真实 LLM 实验串跑脚本（实验 A → 实验 B，退出码汇总）
#
# 用途：
#   一键复跑两项真实 LLM 实验（论文 §8 登记项 1/2）：
#     A. LLM 仲裁器消融（qwen-flash 替代规则 PI 仲裁器，208 案，208 次调用）
#     B. LLM-debate 头对头（PROClaim/DebateCV 式控辩裁，208 案，624 次调用）
#   两实验均有断点续跑与调用粒度缓存（重复运行只补缺失调用，防重复烧钱）。
#
# 纪律：
#   - 本脚本【不属于】主回归 run_v03_regression.sh——主回归必须保持
#     零网络零 LLM（论文附录 "no network or LLM calls" 声明）；
#   - 需要配置 backend/.env 的 LLM_EXPERIMENT_* 三行（缺配置 exit 2）；
#   - 结果无论方向均如实落盘（预注册无结果红线，仅结构红线）。
#
# 用法：
#   backend$ bash tests/scripts/run_llm_experiments.sh
#
# 退出码：0=两实验全部通过；1=任一实验红线违例；2=配置缺失/运行异常
# =============================================================================
set -u

cd "$(dirname "$0")/../.." || exit 2
PYTHON="${PYTHON:-../.venv-bio/bin/python}"

overall=0

echo "===== 实验A：LLM 仲裁器消融（208 案）====="
"$PYTHON" tests/scripts/run_llm_arbiter_experiment.py
rc_a=$?
echo "----- 实验A 退出码: $rc_a -----"

echo "===== 实验B：LLM-debate 头对头（208 案 × 3 调用）====="
"$PYTHON" tests/scripts/run_llm_debate_experiment.py
rc_b=$?
echo "----- 实验B 退出码: $rc_b -----"

# 退出码汇总：任一实验 2（配置/异常）优先透传 2；否则任一 1 透传 1
if [ "$rc_a" -eq 2 ] || [ "$rc_b" -eq 2 ]; then
  overall=2
elif [ "$rc_a" -ne 0 ] || [ "$rc_b" -ne 0 ]; then
  overall=1
fi

echo "===== 汇总：A=$rc_a B=$rc_b overall=$overall ====="
exit "$overall"
