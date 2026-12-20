#!/usr/bin/env bash
# =============================================================================
# ConsensusCourt 多后端 × 多轮对照实验编排（设计 v1.1 §4.8）
#
# 两维选择：
#   BACKEND=qwen | glm   选择本地 qwen4-loop(adaptive) 或云端 GLM
#   STAGE=smoke | full   smoke=24 案单遍(冒烟，run_id=smoke24)；
#                        full = r1(A/B0/B2) + r2..r5(仅 A/B0) + 汇总门禁
#
# 安全：
#   - qwen 使用本机回环占位 key（非密）；
#   - glm 只通过 LMT_GLM_ENV_FILE 传递“文件路径”，由 Python 进程内
#     apply_external_provider_fallback() 解析 LMT_GLM_* 并映射，
#     本脚本绝不 source/cat/echo 该 env 文件，也不在命令行传 key；
#   - 所有 echo 只打印非密配置，api_key 一律显示 <redacted>。
#
# 退出码：透传每一步 Python 退出码（2=配置/参数/IO，优先于 1=红线违例）；
#         shell 自身参数错误 exit 2。
# =============================================================================

set -euo pipefail

# ---- 定位并进入论文独立代码包根（脚本位于 code/tests/scripts/）----
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${CODE_ROOT}"

# ---- 选择 Python 解释器：显式 PYTHON/CC_PYTHON 优先，否则取 PATH 中的 python3 ----
if [[ -n "${PYTHON:-}" ]]; then
  PYTHON_BIN="${PYTHON}"
elif [[ -n "${CC_PYTHON:-}" ]]; then
  PYTHON_BIN="${CC_PYTHON}"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi
BACKEND="${BACKEND:-}"
STAGE="${STAGE:-smoke}"
SUBSET_SIZE="${SUBSET_SIZE:-24}"
MAX_RETRIES="${MAX_RETRIES:-3}"
QWEN_TAG="${QWEN_TAG:-qwen4_loop}"
GLM_TAG="${GLM_TAG:-glm_5_3_flash}"
QWEN_CONCURRENCY="${QWEN_CONCURRENCY:-1}"
GLM_CONCURRENCY="${GLM_CONCURRENCY:-4}"
# GLM 外部 env 文件必须由调用方显式提供；脚本不得内置开发者机器上的绝对路径。
# 文件内真实密钥只由 Python 进程读取，永不进入本脚本变量或标准输出。
LMT_GLM_ENV_FILE="${LMT_GLM_ENV_FILE:-}"

# ---- 参数校验（在任何网络/计费动作之前）----
if [[ -z "${BACKEND}" ]]; then
  echo "用法：BACKEND=qwen|glm STAGE=smoke|full bash $0" >&2
  echo "错误：必须显式指定 BACKEND" >&2
  exit 2
fi
case "${BACKEND}" in
  qwen|glm) ;;
  *) echo "错误：非法 BACKEND='${BACKEND}'（仅支持 qwen|glm）" >&2; exit 2 ;;
esac
case "${STAGE}" in
  smoke|full) ;;
  *) echo "错误：非法 STAGE='${STAGE}'（仅支持 smoke|full）" >&2; exit 2 ;;
esac
if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
  echo "错误：未找到可执行的 Python 解释器（当前值：${PYTHON_BIN:-<empty>}）" >&2
  echo "请先激活 code/.venv，或用 PYTHON=/path/to/python 显式覆盖" >&2
  exit 2
fi

# ---- 后端差异化配置（只导出非密变量；GLM 密钥留给 Python 进程内解析）----
if [[ "${BACKEND}" == "qwen" ]]; then
  export LLM_EXPERIMENT_BASE_URL="${QWEN_BASE_URL:-http://127.0.0.1:8807/v1}"
  export LLM_EXPERIMENT_API_KEY="${QWEN_API_KEY:-local-no-key-required}"
  export LLM_EXPERIMENT_MODEL="${QWEN_MODEL:-qwen4-loop}"
  TAG="${QWEN_TAG}"
  CONCURRENCY="${CONCURRENCY:-${QWEN_CONCURRENCY}}"
  KEY_SOURCE="local-loopback-placeholder"
else
  # 仅传递文件路径；lib.load_experiment_config 开头的回退逻辑会读取它
  export LMT_GLM_ENV_FILE
  TAG="${GLM_TAG}"
  CONCURRENCY="${CONCURRENCY:-${GLM_CONCURRENCY}}"
  KEY_SOURCE="glm-env-file(in-process parse; value never printed)"
  if [[ -z "${LMT_GLM_ENV_FILE}" || ! -f "${LMT_GLM_ENV_FILE}" ]]; then
    echo "错误：GLM env 文件未配置或不存在：${LMT_GLM_ENV_FILE:-<empty>}" >&2
    echo "请在运行前设置 LMT_GLM_ENV_FILE=/实际/外部/env 文件路径" >&2
    exit 2
  fi
fi
export LLM_EXPERIMENT_BACKEND="${BACKEND}"

echo "==================================================================="
echo " ConsensusCourt 多后端对照编排"
echo " BACKEND=${BACKEND}  STAGE=${STAGE}  TAG=${TAG}"
echo " base_url=${LLM_EXPERIMENT_BASE_URL:-<由 GLM env 文件注入>}"
echo " model=${LLM_EXPERIMENT_MODEL:-<由 GLM env 文件注入>}"
echo " api_key=<redacted>  来源=${KEY_SOURCE}"
echo " concurrency=${CONCURRENCY}  max_retries=${MAX_RETRIES}"
echo " python=${PYTHON_BIN}  cwd=${CODE_ROOT}"
echo "==================================================================="

# -----------------------------------------------------------------------------
# run_step：执行一个 Python 步骤并如实透传退出码。
# set -e 下临时关闭 errexit 捕获真实 rc，再以同一 rc 退出，
# 保证 2（配置/参数/IO）优先于 1（红线）被调用方/后台日志看到。
# -----------------------------------------------------------------------------
run_step() {
  local label="$1"
  shift
  echo ">>> [${STAGE}/${BACKEND}] ${label}"
  echo "    $*"
  set +e
  "$@"
  local rc=$?
  set -e
  if [[ ${rc} -ne 0 ]]; then
    echo "!!! 步骤失败[${label}] exit=${rc}；编排立即终止（不继续烧调用）" >&2
    echo "!!! 退出码含义：2=配置/参数/IO 异常；1=实验红线违例（详见该 run 报告）" >&2
    exit "${rc}"
  fi
}

# 三个实验脚本的公共参数（数组安全展开）
COMMON_ARGS=(--phase both --concurrency "${CONCURRENCY}" --max-retries "${MAX_RETRIES}" --model-tag "${TAG}")

if [[ "${STAGE}" == "smoke" ]]; then
  # ---------------- S1：24 案分层冒烟（run_id=smoke24）----------------
  run_step "实验A 仲裁器消融 smoke24" \
    "${PYTHON_BIN}" tests/scripts/run_llm_arbiter_experiment.py \
    "${COMMON_ARGS[@]}" --run-id smoke24 --subset-size "${SUBSET_SIZE}"

  run_step "实验B0 单轮控辩裁 smoke24" \
    "${PYTHON_BIN}" tests/scripts/run_llm_debate_experiment.py \
    "${COMMON_ARGS[@]}" --run-id smoke24 --subset-size "${SUBSET_SIZE}"

  run_step "实验B2 两轮交叉反驳(R=2, 7调用/案) smoke24" \
    "${PYTHON_BIN}" tests/scripts/run_llm_multiround_debate_experiment.py \
    "${COMMON_ARGS[@]}" --run-id smoke24 --subset-size "${SUBSET_SIZE}" \
    --rebuttal-rounds 2

  # smoke 不强制 --expected-runs；汇总器默认排除 smoke24 主聚合，
  # 但会在 smoke_runs 与发现清单中完整呈现。
  run_step "汇总器（smoke 模式，无 K 轮门禁）" \
    "${PYTHON_BIN}" tests/scripts/run_llm_crossmodel_summary.py

  echo "==================================================================="
  echo " SMOKE 完成：${BACKEND}/${TAG} 24 案 A+B0+B2。"
  echo " 请检查 ddb 下 *__${TAG}__smoke24.* 产物与汇总 JSON/MD，"
  echo " 并按设计 §7 S1 暂停，等待用户全量授权后再执行 STAGE=full。"
  echo "==================================================================="
else
  # ---------------- S2：全量矩阵（设计 §3.3）----------------
  # r1：A、B0、B2(R=2)，无 subset（完整 208 案）
  run_step "实验A 仲裁器 r1" \
    "${PYTHON_BIN}" tests/scripts/run_llm_arbiter_experiment.py \
    "${COMMON_ARGS[@]}" --run-id r1

  run_step "实验B0 单轮控辩裁 r1" \
    "${PYTHON_BIN}" tests/scripts/run_llm_debate_experiment.py \
    "${COMMON_ARGS[@]}" --run-id r1

  run_step "实验B2 两轮交叉反驳(R=2) r1" \
    "${PYTHON_BIN}" tests/scripts/run_llm_multiround_debate_experiment.py \
    "${COMMON_ARGS[@]}" --run-id r1 --rebuttal-rounds 2

  # r2..r5：仅 A/B0 重复（K=5 稳定性；每轮独立文件，禁止复用 r1）
  for RUN_ID in r2 r3 r4 r5; do
    run_step "实验A 仲裁器 ${RUN_ID}" \
      "${PYTHON_BIN}" tests/scripts/run_llm_arbiter_experiment.py \
      "${COMMON_ARGS[@]}" --run-id "${RUN_ID}"

    run_step "实验B0 单轮控辩裁 ${RUN_ID}" \
      "${PYTHON_BIN}" tests/scripts/run_llm_debate_experiment.py \
      "${COMMON_ARGS[@]}" --run-id "${RUN_ID}"
  done

  # K=5 覆盖门禁：arbiter/debate 每后端必须齐 r1..r5，否则 exit 1
  run_step "汇总器（full 模式，--expected-runs 5 门禁）" \
    "${PYTHON_BIN}" tests/scripts/run_llm_crossmodel_summary.py \
    --expected-runs 5

  echo "==================================================================="
  echo " FULL 完成：${BACKEND}/${TAG} A/B0×5 + B2(R=2)×1，汇总门禁通过。"
  echo "==================================================================="
fi
