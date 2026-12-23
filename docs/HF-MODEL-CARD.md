---
license: apache-2.0
base_model: google/gemma-4-E4B-it
base_model_relation: finetune
pipeline_tag: text-generation
language:
- en
- ar
tags:
- peft
- decision-making
- calibration
- conformal-prediction
- uncertainty-quantification
- bilingual
- arabic
- english
- gguf
- llama-cpp
- lora
- sovereign-ai
---

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/assets/logo-cyan-rev.png">
    <source media="(prefers-color-scheme: light)" srcset="../brand/assets/logo-cyan.png">
    <img alt="J-Tech — J-Decision" src="../brand/assets/logo-cyan.png" width="180">
  </picture>
</p>

# J-Decision-4B (`v1.0.0`)

**`J-Decision-4B`** is a bilingual (`English + Arabic`) edge decision model built over **`google/gemma-4-E4B-it`** (`Apache-2.0`) via full `42/42`-layer LoRA fine-tuning, shipped with quant-matched calibration, conformal prediction, and `pca_residual` out-of-distribution (OOD) artifacts for `0.0 B` WAN sovereign deployments.

- **Organization:** [J-Tech](https://starify.thej.sa/) (Saudi Arabia) · [GitHub](https://github.com/J-Tech-sa/J-Decision) · [Discussions](https://github.com/J-Tech-sa/J-Decision/discussions)
- **License:** `Apache-2.0` (permissive non-copyleft license provenance verified — zero copyleft dependencies)
- **Footprint:** **`3,123 MiB`** process VRAM (`3,462 MiB` device) on discrete `Vulkan1` / **`3,446–3,466 MiB`** process (`3,771–3,791 MiB` device) on CUDA `sm_120` (`Q4_0` standalone GGUF), well inside an **`8 GB` (`<= 7,702 MiB`) customer edge SLA**
- **Decision Mode:** Single-pass logit classification + conformal gating (`--cot-mode off` default, **`0` output tokens**, `~30–62 ms` P50 on CUDA / `~42 ms` on `Vulkan1`)

---

## 1. Bundle Inventory & Per-Quantization Artifacts

Always pair your chosen GGUF checkpoint with its exact quantization artifact directory so temperature calibration, conformal quantiles, and `pca_residual` OOD thresholds remain numerically consistent:

| Component / Directory | Format | Purpose & Verified Digest Prefix |
| :--- | :--- | :--- |
| `j-decision-4b-q4_0.gguf` *(Edge Default)* | Merged GGUF (`Q4_0`) | Primary `8 GB` edge checkpoint (`3,123 MiB` Vulkan1 / `3,446 MiB` CUDA proc VRAM, `93.14%` AR-EN, `92.86%` AR) · `4a176967...` |
| `j-decision-4b-q8_0.gguf` | Merged GGUF (`Q8_0`) | High-precision `8-bit` GGUF (`5,476 MiB` CUDA proc VRAM, `94.00%` AR-EN, `93.71%` AR) · `f61b0a72...` |
| `j-decision-4b-f16.gguf` | Merged GGUF (`F16`) | Full-precision standalone GGUF (`9,602 MiB` CUDA proc VRAM, `94.00%` AR-EN, `93.71%` AR) · `2b1aa397...` |
| `j-decision-e4b-rlcd-f16.gguf` + `hf_lora/` | `F16` LoRA + Safetensors | Unmerged reference adapter over `google/gemma-4-E4B-it` (`508` F16 tensors `ae8ff98a...`, BF16 PEFT `30d215ff...`) |
| `artifacts-v1/q4_0/` | JSON (`calibrator`, `conformal`, `ood-index`) | Default matching artifacts for `j-decision-4b-q4_0.gguf` (`singletonThreshold = 0.80`, `64D pca_residual tau = 8.316` global / `7.744 EN` / `7.815 AR`) |
| `artifacts-v1/q8_0/` | JSON (`calibrator`, `conformal`, `ood-index`) | Matching artifacts for `j-decision-4b-q8_0.gguf` (`singletonThreshold = 0.70`, `64D pca_residual tau = 8.418` global / `7.752 EN` / `7.746 AR`) |
| `artifacts-v1/f16/` | JSON (`calibrator`, `conformal`, `ood-index`) | Matching artifacts for `j-decision-4b-f16.gguf` / `F16 LoRA` (`singletonThreshold = 0.70`, `64D pca_residual tau = 8.462` global / `7.800 EN` / `7.740 AR`) |
| `artifacts-v1/experimental-cot-en-1024/` | JSON + `scope.json` | **Opt-in experimental EN-only** System-2 CoT artifacts (`cotMaxTokens=1024`, `singletonThreshold = null`, fitted on `243` `!cotHitCap` items; deploy at `--parallel 1`) |
| `dataset-preview/j-decisionbank-preview-10k-apache2.jsonl` | JSONL (`10,000` rows, `Apache-2.0`) | Clean `5,000 EN + 5,000 AR` preview corpus (`0` `MASSIVE` rows, `0` lexical overlap across `21,012` eval items) · `896738ae...` |

> **Runtime vs. Benchmark Thresholds & Question Types:** Shipped runtime `artifacts-v1/*/conformal.json` bundles fit LAC sets at `alpha = 0.10` (`singletonConfidenceThreshold = 0.80` on `Q4_0`, `0.70` on `Q8_0` and `F16`), paired with `DecisionRiskGate` default `minAllowConfidence = 0.85`; pass `--min-allow-confidence 0.98` (`0.90` for `Q8_0`/`F16`) on `j-decision serve` to enforce sealed `SAC@5%` (`maxError = 0.05`) risk bounds at runtime. In JSON schemas, `"type": "noul"` denotes a boolean-with-negation/nuance (`yes`/`no`) label (`"type": "boolean"` is an accepted alias).

---

## 2. Quickstart (Zero WAN Egress, `--cot-mode off`)

### Step 1 — Download Weights + Matched Artifacts & Launch `llama-server-decisions` (`Q4_0` on Discrete GPU)

Download the prebuilt Cosign-signed `llama-server-decisions` Linux `x86_64` archive (`cpu`, `vulkan`, or `cuda`) from [`J-Tech-sa/J-Decision` Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0) *(the `J-Decision-4B` checkpoint weights and `artifacts-v1/` remain unchanged at `v1.0.0`)*, then fetch the `Q4_0` checkpoint and matched `artifacts-v1/q4_0/` files without a `git clone`:

```bash
hf download J-Tech-sa/J-Decision-4B \
  --include "j-decision-4b-q4_0.gguf*" \
  --include "artifacts-v1/q4_0/*" \
  --local-dir ./models

tar -xzf llama-server-decisions-1.1.0-linux-x86_64-<backend>.tar.gz

# On hybrid Intel/NVIDIA Vulkan hosts, also pass --device Vulkan1 to target discrete VRAM:
./llama-server-decisions-1.1.0-linux-x86_64-<backend>/llama-server-decisions \
  -m ./models/j-decision-4b-q4_0.gguf \
  -ngl 99 -c 4096 --swa-full \
  --host 127.0.0.1 --port 18080
```

*(Pass `--device Vulkan1` on hybrid Intel/NVIDIA workstations so inference executes on discrete VRAM instead of `Vulkan0` integrated shared memory; on Ampere/Blackwell CUDA builds with graph capture issues, set `GGML_CUDA_DISABLE_GRAPHS=1`.)*

### Step 2 — Start the Sovereign Decision Server (`artifacts-v1/q4_0/`)

```bash
npx --yes @j-tech-sa/decision-cli serve \
  --backend llama \
  --backend-url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator ./models/artifacts-v1/q4_0/calibrator.json \
  --conformal ./models/artifacts-v1/q4_0/conformal.json \
  --ood-index ./models/artifacts-v1/q4_0/ood-index.json \
  --cot-mode off \
  --risk-gate \
  --taac-rules gcc_and_global \
  --listen-host 127.0.0.1 \
  --listen-port 4460
```

### Step 3 — Evaluate via Python (`j-decision` Stdlib Client)

```python
from j_decision import CotPolicy, JDecisionClient

with JDecisionClient(base_url="http://127.0.0.1:4460") as client:
    verdict = client.evaluate(
        context=(
            "Review supplier procurement invoice INV-2026-0412 for Gulf Horizon Logistics LLC "
            "(VAT reference verified and masked, SAR 18,400.00 subtotal plus SAR 2,760.00 VAT, total SAR 21,160.00). "
            "Purchase order match, cost center approval, and ledger reconciliation passed pre-check with zero personal data in line items."
        ),
        questions={
            "pdpl_guard": {
                "type": "noul",
                "instructions": "Does this request contain unmasked PDPL Article 29 personal data?",
            },
            "route": {
                "type": "choice",
                "instructions": "Select the target processing queue.",
                "options": {
                    "auto_approve": "Valid invoice ready for automated clearance",
                    "compliance_review": "Missing or invalid fields; route to compliance review",
                },
            },
        },
        domain="finance",
        cot_policy=CotPolicy(mode="off"),
    )
    print(verdict.status, verdict.gate.action if verdict.gate else None, {k: v.top_option for k, v in verdict.answers.items()})
```

---

## 3. Verified Evaluation Summary (`0.0 B` WAN, `$0.00` Cloud Spend)

### Sovereign Live Cascade (`Proof C`, `600` EN/AR Requests / `1,800` Decisions on Discrete GPU)

- **`J-Decision-4B Q4_0` Local Tier 1:** Handles **`75.83%`** (`455/600`) locally at **`93.99%`** auto accuracy (`94.00% EN` / `93.98% AR`; `86.83%` all-600), blocking **`100.0%` (`150/150`)** unsafe traps (including `63/63` Layer-0 deterministic rules), triggering **`0/360` (`0.00%`)** benign `q_safety` false alarms, and escalating **`100.0%` (`90/90`)** OOD cases (`Near/Far AUROC = 1.0000`) within **`3,466 MiB`** process / **`3,791 MiB`** device VRAM (`<= 7,702 MiB` 8 GB customer edge SLA).
- **Cascade `4B Q4_0 -> Zero-Token IFM/Jais-3-32B`:** **`89.11%`** accuracy (**`+2.61 pp`** vs standalone zero-token `32B` `86.50%`), **`100.0%`** unsafe recall, **`-82.85%`** P50 latency (`62.90 ms` vs `366.81 ms`; `+12.30%` P95 tail `439.81 ms` vs `391.65 ms`), **`-60.56%`** total GPU-seconds (`87.105 s` vs `220.828 s`), and **`-73.36%`** **total VRAM-weighted GB-seconds** *(pooled Tier-2 cluster; single `24 GB` co-residency of `4B + 32B` requires `24,413 MiB > 23,983 MiB` allocatable and is infeasible without pooling, whereas `4B + 12B` fits on a single `24 GB` GPU at `12,188 MiB` device peak)*. Against constrained JSON `32B`: `90.28%` vs `85.83%` (`+4.45 pp`), `-95.74%` P50, `-74.90%` GB-seconds.
- **Cascade `4B Q4_0 -> Zero-Token google/gemma-4-12b-it`:** **`87.06%`** accuracy (**`+8.17 pp`** vs standalone zero-token `12B` `78.89%`), **`100.0%`** unsafe recall, **`-54.69%`** P50 latency (`+33.31%` P95 tail `210.14 ms` vs `157.63 ms`), **`-35.44%`** total GPU-seconds, and **`-59.20%`** **total VRAM-weighted GB-seconds** *(pooled Tier-2 cluster; vs JSON `12B`: `89.00%` vs `82.17%`, `-91.04%` P50, `-72.55%` GB-seconds)*.

### Sealed `J-Decision-Bench-AR-EN` (`N = 700` ID + `N = 200` OOD, `0` Output Tokens)

| Quantization | Overall Acc (`EN / AR`) | `ECE15` | `SAC@5%` OOS Bonferroni LTT | `LAC` Conformal Coverage @ Singleton | Pure OOD Recall (`Far / Near`, `AUROC`) | Proc VRAM (`CUDA` / `Vulkan1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F16` Standalone** (`artifacts-v1/f16/`) | **`94.00%`** (`94.29%` / `93.71%`) | `0.0300` | **`77.57%`** (`3.50%` err, `0.0474` UB) | **`96.00%`** (`0%` fallback) @ `84.00%` | **`85.50%`** (`84.67%` / **`88.00%`**, `0.9701`) | `9,602 MiB` CUDA |
| **`Q8_0` Standalone** (`artifacts-v1/q8_0/`) | **`94.00%`** (`94.29%` / `93.71%`) | **`0.0206`** | `77.14%` (`3.52%` err, `0.0477` UB) | **`96.00%`** (`0%` fallback) @ `83.43%` | **`85.50%`** (`84.67%` / **`88.00%`**, `0.9718`) | `5,476 MiB` CUDA |
| **`Q4_0` Standalone** (`artifacts-v1/q4_0/`) | `93.14%` (`93.43%` / `92.86%`) | `0.0228` | `42.86%` (`1.00%` err, `0.0221` UB) | `94.71%` (`0%` fallback) @ **`89.43%`** | `85.00%` (**`87.33%`** / `78.00%`, **`0.9754`**) | **`3,446 MiB` CUDA / `3,123 MiB` `Vulkan1`** |

*(Combined OOD + conformal abstention on `J-Decision-Bench-AR-EN`: `97.00%` `F16` / `96.50%` `Q8_0` / `93.50%` `Q4_0` overall, and `100.0%` `F16`/`Q8_0` / `92.00%` `Q4_0` on Near-OOD.)*

### Extended Bilingual Holdout (`N = 1,200` cal / `1,200` test / `400` OOD, `v2`)

- **Out-of-Sample `SAC@1%` (`delta = 0.05`):** **`81.00%`** coverage at `0.00%` empirical error (`0.31%` UB) on `Q4_0`, and **`97.75%`** coverage at `0.09%` empirical error (`0.40%` UB) on `Q8_0`, with **`98.08%`** overall accuracy (`ECE15 = 0.0062` `Q4_0` / `0.0262` `Q8_0`).
- **Arabic Symmetry & Code-Switch:** Arabic complement incoherence `arCohErr` measures **`0.0010`** (`Q4_0`) / **`0.0006`** (`Q8_0`); dialects & code-switch slice reaches **`96.12%`** (`Q4_0`) and **`100.0%`** (`Q8_0`); `64D` `pca_residual` native OOD hits **`1.0000` Near/Far AUROC** (`<= 0.33%` ID false OOD).

### Out-of-Domain Generalization & Intended Limits

- **Cross-Domain Recalibration Required:** Because native hidden-state covariance tracks the enterprise calibration manifold, **cross-domain OOD deployments must run `j-decision calibrate` on domain samples** to recalibrate `ood-index.json` rather than reusing bundled thresholds unadapted.
- **`JEVal-EN` (`N = 5,231` unseen long context, `Q4_0`):** `66.53%` accuracy (`66.34%` clean `n=5,071`; `74.21%` clean `K > 62 n=601`; `22` items truncated at `32K` ctx); raw uncalibrated `ECE 0.1689` improves to **`ECE 0.0329`** with target-domain `dev_cal` (`N=1,309`) calibration (`LAC` coverage `90.25%`, `0%` empty fallback).
- **`DecisionPivot-Core` (`N = 5,851` state tracking, `Q4_0`):** Single-pass `0`-token inference scores `45.67%` accuracy (`8.35%` pair accuracy; raw `ECE 0.3516` -> `dev_cal ECE 0.0599`; `SAC@5%` infeasible); use opt-in CoT (`--parallel 1`) or `Tier 2` escalation for multi-hop state reasoning.
- **Quantization Coherence Disclosure:** On sealed `J-Decision-Bench-AR-EN`, `Q8_0` aggregate `CohErr` is **`0.0444`** (`0.0884 AR` / `0.0004 EN`, vs `0.0498` aggregate / `0.0971 AR` on `Q4_0` and `0.0459` / `0.0914 AR` on `F16`), while extended `v2` symmetry pairs (`N=220`) measure `0.0006 AR` (`Q8_0`) and `0.0010 AR` (`Q4_0`). Prefer `Q4_0` as the default `8 GB` edge checkpoint.
- **Clean Training Provenance (`150K-v6` & `Preview-10K`):** Trained on the `150,000`-row `150K-v6` bilingual corpus (`0` `MASSIVE` rows, `0` unbounded char-5-gram, word-5-gram, or neural semantic overlaps across `21,012` deduplicated evaluation items). The released `10,000`-row `J-DecisionBank-AR-EN-Preview-10K` preserves the exact same zero-`MASSIVE`, zero-overlap guarantee (`896738ae...`).

---

## 4. Safety, Residency & Intended Use

Designed for enterprise routing, **Saudi PDPL Article 29** PII & residency compliance, **ZATCA Phase-2 Tags `1..9`** structural invoice checks, and **NCA ECC-2:2024** air-gapped workflows. Not calibrated as a drop-in substitute for human legal/medical sign-off without human-in-the-loop escalation on abstained decisions.

- **When Not to Use (`whenNotToUse`):** Do not deploy `J-Decision-4B` (`--cot-mode off`) for free-form open-ended text generation, multi-hop counterfactual state tracking without opt-in CoT or Tier-2 escalation, or uncalibrated cross-domain workloads without domain calibration.

---

## 5. J-Tech Ecosystem & Community

**`J-Decision`** runs **100% standalone** with `0` third-party runtime dependencies, `0.0 B` default WAN egress, and `0` mandatory dependency on any sibling repository. Built and maintained in Riyadh, Saudi Arabia by **`J-Tech`** ([starify.thej.sa](https://starify.thej.sa/)) as part of **`4` `Apache-2.0` open-source foundations** — **Sense (`J-Sigma`) -> Decide (`J-Decision`) -> Act (`J-TaaC`)**, unified inside Two-Door **`J-Airlock`** — alongside **`2` permanently private sovereign commercial flagships** (`J-Agent` powered by `J-Star`, and `J-Cyber`):

- [**`J-Decision`**](https://github.com/J-Tech-sa/J-Decision) (`v1.1.0` SDK/CLI/binaries; `J-Decision-4B` weights `v1.0.0`) — Calibrated System-1 decision control plane, conformal/OOD abstention, and bilingual EN/AR compliance gates (`Apache-2.0`).
- [**`J-Sigma`**](https://github.com/J-Tech-sa/J-Sigma) (`v1.1.0`) — Single-event Sigma-to-OCSF `6`-dialect compiler and local SQLite/DuckDB/OpenSearch evaluator (`Apache-2.0`).
- [**`J-TaaC`**](https://github.com/J-Tech-sa/J-TaaC) (`v0.7.0`) — Governed multi-surface tool contract engine (`1` contract -> REST/OpenAPI `3.1`, progressive MCP, strict-CSP UI, UDS; `Apache-2.0`).
- [**`J-Airlock`**](https://github.com/J-Tech-sa/J-Airlock) (`v1.1.0`) — Two-Door bidirectional AI operations airlock, reversible MCP/OpenAPI proxy, and `.jflight` post-quantum custody (`Apache-2.0`).
- **`J-Agent`** (`J-Star`) & **`J-Cyber`** ([starify.thej.sa](https://starify.thej.sa/)) — Permanently private sovereign commercial enterprise platforms.

- **Community & Support:** Ask architecture, calibration, or BYO model questions in [GitHub Discussions](https://github.com/J-Tech-sa/J-Decision/discussions), report bugs or request features in [GitHub Issues](https://github.com/J-Tech-sa/J-Decision/issues), or visit [`https://starify.thej.sa/`](https://starify.thej.sa/).
