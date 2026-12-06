#!/usr/bin/env bash
set -euo pipefail

# End-to-End J-Decision BYO Workflow: probe -> calibrate -> serve
# Zero WAN egress (0.0 B) over local llama.cpp, vLLM, or Ollama.

BACKEND="${J_DECISION_BACKEND:-vllm}"
BACKEND_URL="${J_DECISION_BACKEND_URL:-http://127.0.0.1:8000}"
MODEL_ID="${J_DECISION_MODEL_ID:-google/gemma-4-12b-it}"
EMBEDDER_URL="${J_DECISION_EMBEDDER_URL:-}"
EMBEDDER_MODEL_ID="${J_DECISION_EMBEDDER_MODEL_ID:-google/embeddinggemma-2}"
CAL_INPUT="${J_DECISION_CAL_INPUT:-./examples/sample-cal.jsonl}"
OUT_DIR="${J_DECISION_OUT_DIR:-./artifacts}"
LISTEN_PORT="${J_DECISION_LISTEN_PORT:-4460}"
COT_MODE="${J_DECISION_COT_MODE:-off}"
COT_LATENCY_BUDGET_MS="${J_DECISION_COT_LATENCY_BUDGET_MS:-45000}"
SHADOW_LOG="${J_DECISION_SHADOW_LOG:-}"

mkdir -p "${OUT_DIR}"

PROBE_ARGS=(
  node packages/cli/dist/bin.js probe
  --backend "${BACKEND}"
  --url "${BACKEND_URL}"
  --model-id "${MODEL_ID}"
  --json
)
if [[ -n "${EMBEDDER_URL}" ]]; then
  PROBE_ARGS+=(--embedder-url "${EMBEDDER_URL}" --embedder-model-id "${EMBEDDER_MODEL_ID}")
fi

echo "==> Step 1/3: Probing ${BACKEND} (${MODEL_ID})..."
"${PROBE_ARGS[@]}"

CAL_ALPHA="${J_DECISION_CAL_ALPHA:-0.10}"
CAL_ARGS=(
  node packages/cli/dist/bin.js calibrate
  --backend "${BACKEND}"
  --url "${BACKEND_URL}"
  --model-id "${MODEL_ID}"
  --input "${CAL_INPUT}"
  --alpha "${CAL_ALPHA}"
  --out-calibrator "${OUT_DIR}/calibrator.json"
  --out-conformal "${OUT_DIR}/conformal.json"
  --out-ood "${OUT_DIR}/ood-index.json"
  --json
)
if [[ -n "${EMBEDDER_URL}" ]]; then
  CAL_ARGS+=(--embedder-url "${EMBEDDER_URL}" --embedder-model-id "${EMBEDDER_MODEL_ID}")
fi

echo "==> Step 2/3: Calibrating (12-cand OOF + LAC cardinality conformal + OOD)..."
CAL_SUMMARY_PATH="${OUT_DIR}/calibrate-summary.json"
"${CAL_ARGS[@]}" | tee "${CAL_SUMMARY_PATH}"

node --input-type=module -e '
  import fs from "node:fs";
  const conf = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
  const ood = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
  if (conf.singletonConfidenceThreshold === null) {
    const alphaVal = Number.isFinite(conf.alpha) ? conf.alpha : 0.10;
    const alphaPct = Math.round(alphaVal * 100);
    const minRows = alphaVal <= 0.05 ? "104-150" : "51-75";
    console.error(`\n[ACTIONABLE NOTICE] conformal.singletonConfidenceThreshold is null (insufficient zero-error samples for SAC@${alphaPct}% Bonferroni LTT at alpha=${alphaVal.toFixed(2)}, delta=0.10; supply >= ${minRows} high-accuracy domain rows to enable automated allow gating without stepUp).\n`);
  }
  if (ood.featureSource === "signed_ngram_jl_128d") {
    console.error("\n[ACTIONABLE NOTICE] OOD index fell back to lexical signed_ngram_jl_128d (supply --embedder-url / --embedder-model-id or run patched llama-server-decisions with hidden-state support for neural OOD protection).\n");
  }
' "${OUT_DIR}/conformal.json" "${OUT_DIR}/ood-index.json"

SERVE_ARGS=(
  node packages/cli/dist/bin.js serve
  --backend "${BACKEND}"
  --backend-url "${BACKEND_URL}"
  --model-id "${MODEL_ID}"
  --calibrator "${OUT_DIR}/calibrator.json"
  --conformal "${OUT_DIR}/conformal.json"
  --ood-index "${OUT_DIR}/ood-index.json"
  --risk-gate
  --taac-rules gcc_and_global
  --cot-mode "${COT_MODE}"
  --listen-host 127.0.0.1
  --listen-port "${LISTEN_PORT}"
)
if [[ "${COT_MODE}" != "off" ]]; then
  SERVE_ARGS+=(--cot-max-tokens 512 --cot-latency-budget-ms "${COT_LATENCY_BUDGET_MS}")
fi
if [[ -n "${EMBEDDER_URL}" ]]; then
  SERVE_ARGS+=(--ood-embedder-url "${EMBEDDER_URL}" --ood-embedder-model-id "${EMBEDDER_MODEL_ID}")
fi
if [[ -n "${SHADOW_LOG}" ]]; then
  if [[ -z "${J_DECISION_SHADOW_HASH_SALT:-}" ]]; then
    echo "Error: J_DECISION_SHADOW_HASH_SALT must be set when J_DECISION_SHADOW_LOG is provided." >&2
    exit 1
  fi
  SERVE_ARGS+=(--shadow-log "${SHADOW_LOG}" --shadow-hash-salt-env J_DECISION_SHADOW_HASH_SALT)
fi

echo "==> Step 3/3: Starting /v1/systemone on http://127.0.0.1:${LISTEN_PORT}..."
exec "${SERVE_ARGS[@]}"
