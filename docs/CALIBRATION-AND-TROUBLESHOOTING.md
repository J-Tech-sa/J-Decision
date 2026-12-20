# J-Decision Calibration & Troubleshooting Guide

Practical engineering reference for sizing Bring-Your-Own (`BYO`) calibration splits, recalibrating cross-domain `OOD` manifolds, selecting matched quantization artifacts, isolating GPU pools, and resolving common runtime error codes.

---

## Contents

- [1. BYO Calibration Sizing (|Lambda| = 20 Bonferroni LTT)](#1-byo-calibration-sizing-lambda--20-bonferroni-ltt)
  - [Why "singletonConfidenceThreshold": null Appears](#why-singletonconfidencethreshold-null-appears)
- [2. Cross-Domain OOD Recalibration (j-decision calibrate)](#2-cross-domain-ood-recalibration-j-decision-calibrate)
- [3. Quantization-Matched Artifacts & GPU / CoT Pool Hygiene](#3-quantization-matched-artifacts--gpu--cot-pool-hygiene)
- [4. Error & Reason Code Troubleshooting Matrix](#4-error--reason-code-troubleshooting-matrix)
- [5. Related Guides](#5-related-guides)

---

## 1. BYO Calibration Sizing (`|Lambda| = 20` Bonferroni LTT)

`j-decision calibrate` fits stratified 5-fold out-of-fold temperatures (`calibrator.json`), LAC/RAPS split-conformal quantiles plus Bonferroni Learn-then-Test (`LTT`) acceptance thresholds (`conformal.json`), and a whitened Mahalanobis ball tree (`ood-index.json`).

At multiplicity grid size `|Lambda| = 20` (`delta = 0.10`, effective per-hypothesis level `alpha_eff = 0.10 / 20 = 0.005`), the minimum zero-error sample size `n_min = ceil(ln(alpha) / ln(1 - maxError))` increases strictly over unadjusted single-threshold Clopper-Pearson (`alpha = delta = 0.10`):

| Target Selective Risk (`maxError`) | Unadjusted Single-Threshold `minN` (`alpha = 0.10`) | Bonferroni `\|Lambda\| = 20` `minN` (`alpha_eff = 0.005`) | Practical Guidance (`delta = 0.10`) |
| :--- | :---: | :---: | :--- |
| **`SAC@10%`** (`maxError = 0.10`) | `22` | **`51`** | Minimum viable pilot split if calibration accuracy is `100%` |
| **`SAC@5%`** (`maxError = 0.05`) | `45` | **`104`** | Minimum zero-error floor (`examples/sample-cal.jsonl` provides `104` EN/AR rows); supply **`>= 150–300`** domain rows when calibration errors exist |
| **`SAC@1%`** (`maxError = 0.01`) | `230` | **`528`** | Requires large `>= 528` high-accuracy calibration split; smaller `N` fails closed |

### Why `"singletonConfidenceThreshold": null` Appears

When calibration sample count is below `minN` or observed errors push the multiplicity-adjusted Clopper-Pearson upper bound above `maxError` across every point on the `20`-point confidence grid, `J-Decision` **fails closed** by writing `"singletonConfidenceThreshold": null` (`Infinity` in memory).

- Both TypeScript (`createSystemOneClient`) and Python (`JDecisionClient` / `AsyncJDecisionClient`) automatically restore `null -> Infinity` so `DecisionRiskGate` routes uncertain automated allows safely to `stepUp` (`LOW_ALLOW_CONFIDENCE`) instead of guessing.
- **Resolution:** Expand your calibration JSONL to `>= 150–300` clean representative rows (`>= 528` for `SAC@1%`), verify label consistency, and re-run `j-decision calibrate`.

---

## 2. Cross-Domain `OOD` Recalibration (`j-decision calibrate`)

Bundled `ood-index.json` covariances and `thresholdTau` boundaries (`8.316` global / `7.744 EN` / `7.815 AR` on `Q4_0` `64D` `pca_residual`) are calibrated on the enterprise decision manifold (`85.00%` pure / `93.50%` combined OOD abstention at `AUROC 0.9754` on `J-Decision-Bench-AR-EN`, and `100.0%` at `AUROC 1.0000` on `Proof C` when enterprise-calibrated). Moving to a new domain (for example, clinical triage or maritime logistics) without recalibration causes elevated in-domain false abstentions (`OOD_MANIFOLD_SHIFT`).

Recalibrate matched artifacts on your domain split (`0.0 B` WAN egress):

```bash
node packages/cli/dist/bin.js calibrate \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --input ./domain-calibration.jsonl \
  --out-calibrator ./artifacts/calibrator.json \
  --out-conformal ./artifacts/conformal.json \
  --out-ood ./artifacts/ood-index.json \
  --json
```

If serving stock `vLLM` or `Ollama` without native Layer-23 extraction, pass `--embedder-url http://127.0.0.1:8081 --embedder-model-id google/embeddinggemma-2` during `calibrate` and `--ood-embedder-url http://127.0.0.1:8081 --ood-embedder-model-id google/embeddinggemma-2` during `serve`. For lexical `signed_ngram_jl_128d` OOD artifacts with dimensionality reduction (`--ood-projection-dim`), keep the projected dimension within `[1, 128]` (`j-decision calibrate` fails closed on `> 128`, and `j-decision verify` validates `inputDimension === 128` with `dimension` in `[1, 128]`). In production drift monitoring, `createOodDriftMonitor()` defaults `warnP95DistanceRatio` to `1.05` and `criticalP95DistanceRatio` to `1.15`.

---

## 3. Quantization-Matched Artifacts & GPU / CoT Pool Hygiene

- **Match Artifacts 1:1 to Served Weights:** Never mix `F16` calibrators or OOD indices with `Q4_0` or `Q8_0` weights. Always mount the matching subdirectory under `benchmarks/market-eval/results/v1.0.0-final/`:
  - `artifacts-v1/q4_0/` for standalone `j-decision-4b-q4_0.gguf` (`3,123 MiB` `Vulkan1` / `3,446 MiB` CUDA proc VRAM, edge default)
  - `artifacts-v1/q8_0/` for standalone `j-decision-4b-q8_0.gguf` (`5,476 MiB` CUDA proc VRAM; `0.0444` aggregate / `0.0884 AR` complement incoherence on `J-Decision-Bench-AR-EN`, `0.0006 AR` on extended `v2`)
  - `artifacts-v1/f16/` for standalone `j-decision-4b-f16.gguf` (`9,602 MiB` CUDA proc VRAM) or unmerged `j-decision-e4b-rlcd-f16.gguf` loaded via `--lora` over base `google/gemma-4-E4B-it`
  - *(Runtime vs. Benchmark Threshold Note: Shipped `artifacts-v1/*/conformal.json` files use `alpha = 0.10` [`singletonConfidenceThreshold = 0.80` on `Q4_0`, `0.70` on `Q8_0`/`F16`] alongside `DecisionRiskGate` default `minAllowConfidence = 0.85`. Sealed `J-Decision-Bench-AR-EN` `SAC@5%` metrics [`0.98` on `Q4_0`, `0.90` on `Q8_0`/`F16`] reflect strict `maxError = 0.05`; pass `--min-allow-confidence 0.98` [`0.90` on `Q8_0`/`F16`] on `j-decision serve` when enforcing sealed `SAC@5%` at runtime.)*
- **Discrete `Vulkan1` vs Integrated `Vulkan0`:** On hybrid Intel/NVIDIA laptops or workstations running Vulkan builds of `llama-server-decisions`, `Vulkan0` often enumerates shared integrated graphics (`iGPU`). Always launch with `--device Vulkan1` (or native CUDA with `GGML_CUDA_DISABLE_GRAPHS=1` if CUDA graph capture fails) plus `--swa-full` for Gemma 4.
- **Isolate `--parallel 1` CoT Pools:** Keep fast zero-token System-1 inference (`--cot-mode off`) isolated from opt-in System-2 CoT servers (`--cot-mode selective` / `always`). Batched CoT slots (`parallel >= 4`) exhibit up to `0.9963` drift, whereas dedicated `--parallel 1` instances match reference probabilities (`<= 1e-3` delta). Always fit `--out-cot-calibrator` and `--out-cot-conformal` exclusively on completed (`!cotHitCap`) traces.

---

## 4. Error & Reason Code Troubleshooting Matrix

| Code / Status | Layer / Component | Root Cause | Immediate Resolution |
| :--- | :--- | :--- | :--- |
| **`ERR_PROVENANCE_REJECTED`** | Core / Backend / `probe` | Missing/unknown model license, copyleft SPDX expression (`GPL`/`AGPL`/`SSPL`), pickle header, malformed/oversized GGUF (`> 256` array elements), or runtime `resp.model` mismatch (`vLLM` / `Ollama`). | Serve a permissive non-copyleft model (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`), verify `--model-id` matches the loaded server model, or supply explicit `--model-license Apache-2.0` on attested permissive weights. |
| **`OOD_MANIFOLD_SHIFT`** (`ABSTAIN` / `stepUp`) | Layer-23 OOD Ball Tree / `RiskGate` | Input embedding distance exceeded `thresholdTau` (`ood.distance > ood.thresholdTau`), or new industry vocabulary diverged from calibration distribution. | Expected safe abstention for out-of-distribution inputs: escalate to Tier 2 (`12B`/`32B`) or human review. If occurring on valid in-domain inputs, run `j-decision calibrate` on `>= 104–300` domain samples to update `ood-index.json`. |
| **`LOW_ALLOW_CONFIDENCE`** (`stepUp`) | `DecisionRiskGate` / Conformal | Top calibrated probability fell below `minAllowConfidence` (`0.85` default) or `singletonConfidenceThreshold` (including fail-closed `null` / `Infinity` thresholds). | Route to `system2_cot` or `human_in_the_loop`. To enable local automated `allow`, calibrate on `>= 104` (for `SAC@5%`) or `>= 150–300` clean domain rows so `singletonConfidenceThreshold` becomes finite. |
| **`CONFORMAL_AMBIGUITY`** (`stepUp`) | Split Conformal / `RiskGate` | Prediction set `conformalSet.length !== 1` (ambiguous top options or empty conformal set). | Escalate to System-2 CoT (`--cot-mode selective`) or Tier 2. Ensure `artifacts-v1/{q4_0,q8_0,f16}/conformal.json` matches your active GGUF quantization. |
| **`HTTP 503`** (`ERR_SERVER_OVERLOADED`, `ERR_SYSTEMONE_EXECUTION`) | `/ready` · `/v1/systemone` · Upstream Backend | Upstream `llama-server` still warming up, backend unreachable, or server concurrency limit exceeded (`Retry-After: 1`). Notice `ready()` performs **0 retries on `503`**. | Poll `/ready` in orchestrators until HTTP `200`, inspect `llama-server` health/VRAM, or scale read-only System-1 replicas. Client `evaluate()` / `health()` calls automatically back off on `503`. |
| **`ERR_PDPL_UNMASKED_PII`** | `ShadowOverrideLogger` (`mode: 'reject'`) | Unmasked Saudi National ID, Iqama, IBAN, phone, email, Luhn card, or ZATCA TIN (`3...3`) passed to strict logger without masking or salt. | Pass `pii_ref:<16hex>` tokens or configure `--shadow-hash-salt-env` (`>= 32` characters) with default redaction (`mode: 'redact'`). |
| **`ERR_WAN_EGRESS_FORBIDDEN`** | Transport Security Guard (TS & Python) | Non-loopback host configured without `allowLan` / `--allow-lan`, DNS rebinding to WAN IP, URL credentials (`@`), IPv6 `%zone`, or cloud metadata IMDS (`169.254.0.0/16`, `fd00:ec2::/32`). | Bind Mode `0660` POSIX UDS (`--listen-socket` / `socket_path`) or loopback `127.0.0.1` / `::1`; enable `--allow-lan` strictly for vetted RFC1918 / IPv6 ULA / Docker Compose networks. |
| **`ERR_REQUEST_ABORTED`** (`AbortError`) | Mid-flight `AbortSignal` / Client Disconnect | Caller triggered `AbortController.abort()` or closed the HTTP/UDS stream mid-flight; active sockets were destroyed immediately. | Treat as expected cancellation on caller timeouts/disconnects; retry idempotently only if caller still requires a decision. |
| **`ERR_HARDWARE_VRAM_CEILING_EXCEEDED`** (`CascadeHardwareCeilingError`) | `createTieredDecisionCascade()` (`hardwareCeilingGuard`) | Local Tier 1 + Tier 2 estimated VRAM (or standalone local Tier 2 VRAM) exceeded `maxLocalVramMib` (default `23,983 MiB` for single `24 GB` hosts), e.g. local `4B + 32B`. | Set `tier2.isRemote: true` for pooled/remote `32B` RPC nodes, or pair local `4B` with a `12B` Tier 2 model that fits within `maxLocalVramMib`. |

---

## 5. Related Guides

- **System Architecture & Data Flow:** [`docs/ARCHITECTURE.md`](ARCHITECTURE.md)
- **Production Deployment & Bank MRM Lifecycle:** [`docs/DEPLOYMENT.md`](DEPLOYMENT.md)
- **BYO Models & Sample Format:** [`docs/BYO-MODELS.md`](BYO-MODELS.md)
