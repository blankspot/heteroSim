#!/usr/bin/env bash
# Reproduce SemiAnalysis InferenceX Single-Node MI300X (8x MI300X, EP8, DeepSeek-R1 671B FP8, 8k/1k)
# Exact Framework/Version: SGLang v0.5.19-rocm700-mi30x + AITER + MoRI-EP
# Pipeline:
#   Step 1: Compile heterosim_cpu (if needed)
#   Step 2: Generate execution_graph.json via framework_dryrun_tracer.py (or reuse SGLang container dry-run JSON)
#   Step 3: Run serving_des.py --graph-json on exact InferenceX workload (C=4,8,16,32,64; warmups=2*C, prompts=10*C)
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_DIR"

THREADS="${THREADS:-$(nproc 2>/dev/null || echo 8)}"
CACHE_JSON="${CACHE_JSON:-/tmp/hsim_inferencex_mi300x_cache.json}"
GRAPH_JSON="${GRAPH_JSON:-tools/execution_graph.json}"

if [[ ! -x ./heterosim_cpu ]]; then
  echo "[1/3] Building heterosim_cpu..."
  make -j"${THREADS}" heterosim_cpu
fi

if [[ ! -f "${GRAPH_JSON}" ]]; then
  echo "[2/3] Generating operator DAG (${GRAPH_JSON}) via framework_dryrun_tracer.py..."
  # Note: inside a SGLang Docker container (CPU-only, no AMD GPU needed), run with --mode sglang-dryrun
  python3 tools/framework_dryrun_tracer.py \
    --mode hf-config \
    --framework sglang \
    --framework-profile tools/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
    --model deepseek-r1-671b \
    --parallel ep8 \
    --arch gfx942 \
    --manifest tools/kernel_manifest.json \
    --out "${GRAPH_JSON}"
else
  echo "[2/3] Using existing traced computation graph: ${GRAPH_JSON}"
fi

echo "[3/3] Running exact InferenceX MI300X SGLang v0.5.19 workload driven by ${GRAPH_JSON}..."
python3 tools/serving_des.py \
  --repo "${REPO_DIR}" \
  --framework tools/profiles/inferencex_dsr1_mi300x_sglang_v0519.json \
  --graph-json "${GRAPH_JSON}" \
  --model deepseek-r1-671b \
  --precision fp8 \
  --gpu mi300x \
  --parallel ep8 \
  --mode closed-loop \
  --workload-dist inferencex \
  --concurrencies 4 8 16 32 64 \
  --num-requests 0 \
  --isl 8192 \
  --osl 1024 \
  --prefix-hit-rate 0.0 \
  --mtp-k 1 \
  --mtp-alpha 0.80 \
  --threads "${THREADS}" \
  --cache-json "${CACHE_JSON}" \
  --out-json tools/inferencex_mi300x_exact_results.json \
  "$@"
