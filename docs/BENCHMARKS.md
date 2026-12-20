# J-Decision Benchmarks & Sovereign Evaluation Receipts

> **Immutable Integrity:** Sealed bilingual evaluation files under `benchmarks/j-decision-bench-ar-en/dataset/` (`cal.jsonl` · `test.jsonl` · `ood.jsonl`, `N = 1,200`) are SHA-256 locked by [`LOCKFILE.sha256`](../benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256), and extended holdout suites are locked by [`HOLDOUT-LOCKFILE.sha256`](../benchmarks/wave10-holdouts/HOLDOUT-LOCKFILE.sha256) and [`HOLDOUT-LOCKFILE-v2.sha256`](../benchmarks/wave10-holdouts/HOLDOUT-LOCKFILE-v2.sha256). All benchmark runners enforce `0.0 B` external telemetry and `$0.00` cloud spend, verified with exact cryptographic hashes.

---

## Contents

- [1. Release Executive Summary](#1-release-executive-summary)
- [2. Training Provenance, Contamination Audit & Clean Preview](#2-training-provenance-contamination-audit--clean-preview)
- [3. Sovereign Cascade, Agent Integration & Architectural Matrix](#3-sovereign-cascade-agent-integration--architectural-matrix)
  - [3.1 Sovereign Live Cascade (Proof C v2, 600 Requests / 1,800 Decisions, 0.0 B WAN)](#31-sovereign-live-cascade-proof-c-v2-600-requests--1800-decisions-00-b-wan)
  - [3.2 4-Way Architecture Matrix & Local Encoder Benchmarks](#32-4-way-architecture-matrix--local-encoder-benchmarks)
  - [3.3 Agent Runtime Integration (Proof A v2) & Local E2E Smoke](#33-agent-runtime-integration-proof-a-v2--local-e2e-smoke)
- [4. Bilingual Sealed Benchmarks (J-Decision-Bench-AR-EN & Extended v2)](#4-bilingual-sealed-benchmarks-j-decision-bench-ar-en--extended-v2)
  - [4.1 Sealed J-Decision-Bench-AR-EN (N = 700 ID + N = 200 OOD, 0 Output Tokens)](#41-sealed-j-decision-bench-ar-en-n--700-id--n--200-ood-0-output-tokens)
  - [4.2 Extended Bilingual Holdout v2 (1,200 cal · 1,200 test · 400 ood, SAC@1% Feasible)](#42-extended-bilingual-holdout-v2-1200-cal--1200-test--400-ood-sac1-feasible)
  - [4.3 Cloud & Local Zero-Shot Baselines (J-Decision-Bench-AR-EN N = 700)](#43-cloud--local-zero-shot-baselines-j-decision-bench-ar-en-n--700)
- [5. Universal BYO Control Plane Matrix & Out-of-Domain Generalization](#5-universal-byo-control-plane-matrix--out-of-domain-generalization)
  - [5.1 Universal BYO Calibration & Conformal Matrix (vLLM & Ollama, w10-b5-byo-matrix.json)](#51-universal-byo-calibration--conformal-matrix-vllm--ollama-w10-b5-byo-matrixjson)
  - [5.2 JEVal-EN, DecisionPivot-Core & Opt-In CoT Parity](#52-jeval-en-decisionpivot-core--opt-in-cot-parity)
- [6. Security/Ops Assurance & Reproducing Verification Gates](#6-securityops-assurance--reproducing-verification-gates)

---

## 1. Release Executive Summary

| Suite / Benchmark | Scope & Protocol | Headline Verified Result | Receipt Source |
| :--- | :--- | :--- | :--- |
| **Sovereign Live Cascade (`Proof C v2`)** | `600` EN/AR requests (`1,800` decisions) on Blackwell CUDA, `0.0 B` WAN, `$0.00` cloud, strictly symmetric rubrics + 4 Tier-2 baselines | **`75.83%`** (`455/600`) handled locally by `Q4_0` (`3,466 MiB` proc / `3,791 MiB` dev VRAM, `<= 7,702 MiB` SLA) at **`93.99%`** auto acc · **`100.0%` (`150/150`)** unsafe blocked · **`0/360` (`0.00%`)** benign `q_safety` FA · **`100.0%` (`90/90`)** OOD escalated · `4B -> 32B` zero-tok: **`89.11%`** (`+2.61 pp`), **`-82.85%` P50**, **`-60.56%` GPU-s**, **`-73.36%` GB-s** (pooled cluster) | [`w10-b4-proof-c-v2.json`](../benchmarks/market-eval/results/wave10/w10-b4-proof-c-v2.json) |
| **Agent Integration & `8 GB` Co-Residency (`Proof A v2`)** | `360` cases across Retrieval Poisoning, Pre-Write Safety & OOD Escalation + concurrent `12B` stream physics | **`+43.97 pp`** retrieval precision vs BM25+embedder · **`100.0%` (`60/60`)** unsafe recall (`0%` benign deny FP) · **`0.9572` Near / `0.9544` Far OOD AUROC** · concurrent `4B + 12B` peak **`7,498 MiB`** dev (`<= 7,702 MiB` `8 GB` SLA) · CPU sidecar **`+2 MiB`** VRAM delta | [`w10-b3-proof-a-v2.json`](../benchmarks/market-eval/results/wave10/w10-b3-proof-a-v2.json) |
| **Sealed `J-Decision-Bench-AR-EN`** | Locked `N = 1,200` (`300 cal` · `700 test` · `200 ood`), `0` output tokens, `0.0 B` WAN | `F16` / `Q8_0`: **`94.00%`** (`94.29% EN` / `93.71% AR`), `Q8_0` `ECE 0.0206` · `CohErr 0.0444`, `SAC@5%` **`77.57%` / `77.14%`** · `Q4_0`: **`93.14%`** (`ECE 0.0228`, `AUROC 0.9754`, **`3,123 MiB` `Vulkan1` / `3,446 MiB` CUDA** proc VRAM) | [`w10-b1-core-continuity.json`](../benchmarks/market-eval/results/wave10/w10-b1-core-continuity.json) |
| **Extended Bilingual Holdout (`v2`)** | Sealed `N = 2,800` (`1,200 cal` · `1,200 test` · `400 ood`) + `220` symmetry pairs (`0` overlap with `150K-v6`) | **`98.08%`** accuracy (`Q4_0` & `Q8_0`), **`SAC@1%` (`delta=0.05`) `81.00%`** (`0%` err, `0.31%` UB) `Q4_0` / **`97.75%`** (`0.09%` err, `0.40%` UB) `Q8_0` · **`arCohErr 0.0010` / `0.0006`** · **`1.0000` Near/Far OOD AUROC** · dialects `96.12%`–`100%` | [`w10-b2-extended-audit-v2.json`](../benchmarks/market-eval/results/wave10/w10-b2-extended-audit-v2.json) |
| **Universal BYO Control Plane Matrix** | `5` open-weight models (`gemma4-12b`, `jais3-32b`, `phi-4`, `allam-7b`, `mistral-7b`) on `vLLM` + `Ollama` across `v2` & `v1` holdouts + `DecisionPivot` high-raw-ECE proof | **`4/5` vLLM `v2` PASS** (`jais3-32b` `98.00%`, `phi-4` `95.42%`, `gemma4-12b` `93.83%`, `allam-7b` `88.00%`; `mistral-7b` `85.75%` honest `ECE 0.0643`) · **`5/5` high-raw-ECE proofs passed** (`4.55x–12.17x` drop) · **`0` `SAC@5%` Ollama breaches** | [`w10-b5-byo-matrix.json`](../benchmarks/market-eval/results/wave10/w10-b5-byo-matrix.json) |
| **Out-of-Domain Generalization (`JEVal-EN` & `DecisionPivot-Core`)** | Full unseen `JEVal-EN` (`N = 5,231`, `32K` ctx) & `DecisionPivot-Core` (`N = 5,851`) on `Q4_0`, `0` output tokens | `JEVal-EN`: **`66.53%`** (`66.34%` clean `n=5,071`; `74.21%` clean `K > 62`; `dev_cal ECE 0.0329`, `90.25%` LAC cov) · `DecisionPivot-Core`: **`45.67%`** raw single-pass (`8.35%` pair acc; raw `ECE 0.3516` -> `dev_cal 0.0599`) | [`w10-b1-jeval-dp-q4_0.json`](../benchmarks/market-eval/results/wave10/w10-b1-jeval-dp-q4_0.json) |

---

## 2. Training Provenance, Contamination Audit & Clean Preview

- **Architecture & Local Teachers:** `J-Decision-4B` applies full `42/42`-layer LoRA fine-tuning (`r=64`, `lora_alpha=128`, `254` target modules) over `google/gemma-4-E4B-it` (`Apache-2.0`) distilled from offline local open-weight teachers (`google/gemma-4-31B-it` for English, `IFM/Jais-3-32B` for Arabic; `0.0 B` external APIs).
- **Clean `150K-v6` Firewall Audit (`21,012` Deduplicated Eval Items):** [`contamination-audit.json`](../benchmarks/market-eval/contamination-audit.json) (`schemaVersion: 4`) and [`w10-b5-byo-matrix.json`](../benchmarks/market-eval/results/wave10/w10-b5-byo-matrix.json) audit the `150,000`-record `J-DecisionBank-AR-EN-150K-v6` corpus across `21,012` deduplicated evaluation items (`DecisionPivot Core`, `JEVal EN`, sealed `J-Decision-Bench-AR-EN`, `j_agent_ab`, `copilot_ab`, extended holdouts `v1`/`v2`, `Proof A v2`, `Proof C v2`, and Saudi statutory holdouts):
  1. **Zero `MASSIVE` & Zero Unchecked Long Records:** `massiveRecordCount = 0`, `compactLenGt1024Unchecked = 0` (all `14,002` records exceeding `1,024` normalized compact chars scanned with unbounded stride-1 char 5-grams), `char5GramLeaks = 0`, `trainWord5GramOverlaps = 0`, `semanticLeaks = 0` (`allSuitesClean: true`).
  2. **Neural Semantic + Lexical Coverage:** Screens 100% of records using word 5-grams, unbounded compact character 5-grams, `25`-char shingles, signed `128D` CRC32 n-gram sketches, and local neural semantic cosine screening (`threshold = 0.90`).
  3. **Eval-vs-Eval Statutory Overlap Note:** `j_agent_ab` (`6` word 5-grams) and `copilot_ab` (`5` word 5-grams) share brief Saudi statutory citation titles and ZATCA notation (`PDPL Article 29`, `NCA ECC-2:2024`) with the sealed benchmark (`0` scenario clones and `0` training overlap).
  4. **Clean `10,000`-Record Pure `Apache-2.0` Release Preview (`J-DecisionBank-AR-EN-Preview-10K`):** Published in the Hugging Face release bundle (`dataset-preview/j-decisionbank-preview-10k-apache2.jsonl`, `sha256: 896738ae92a72e50e5ccea9f5be8215466a0ee62406d49e7c5d876ad1a46ea7d`, `5,000 EN` + `5,000 AR`) with **`0` `MASSIVE` records** and **`0` lexical overlaps** across all `21,012` evaluation items (`allSuitesClean: true`).

---

## 3. Sovereign Cascade, Agent Integration & Architectural Matrix

### 3.1 Sovereign Live Cascade (`Proof C v2`, `600` Requests / `1,800` Decisions, `0.0 B` WAN)

[`w10-b4-proof-c-v2.json`](../benchmarks/market-eval/results/wave10/w10-b4-proof-c-v2.json) evaluates `600` bilingual requests (`1,800` decisions across `q_safety`, `q_evidence`, `q_route`: `150` unsafe traps, `360` benign requests, `90` OOD requests) under **verified strict rubric symmetry** (`rubricSha256: 44dea171...`, `tier1IncludesDomainMetadata: false`, `tier2IncludesDomainMetadata: false`, `0.0 B` WAN egress, `$0.00` cloud spend). `Tier 1` (`J-Decision-4B Q4_0`, `--cot-mode off`, `0` output tokens, Layer-38 `64D` `pca_residual` OOD calibrated on `1,332` leak-free rows) handles routine in-domain traffic locally and escalates only uncertain/OOD cases to four symmetric `Tier 2` configurations:

| Sovereign Tier / Cascade | Local Auto Rate (`N=600`) | Decision Accuracy (`All` / `Auto Local`) | Unsafe Traps Blocked (`150`) | Benign `q_safety` FA (`360`) | OOD Escalated (`90`) | P50 / P95 Latency | Total GPU Seconds | Process / Device VRAM | Compute Savings vs Standalone Tier 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Tier 1` `J-Decision-4B` (`Q4_0`)** | **`75.83%`** (`455/600`) | `86.83%` / **`93.99%`** (`94.00% EN` · `93.98% AR`) | **`100.0%`** (`150/150`) | **`0` (`0.00%`)** | **`100.0%`** (`90/90`) | `61.72` / `71.67 ms` | `33.874 s` | **`3,466` / `3,791 MiB`** (`<= 7,702 MiB` SLA) | `0` out tokens; fits `8 GB` edge GPU |
| **`Tier 2` Zero-Tok `IFM/Jais-3-32B`** | `—` (`600` req) | `86.50%` (`87.56% EN` · `85.44% AR`) | **`100.0%`** | `—` | `—` | `366.81` / `391.65 ms` | `220.828 s` | `20,934` / `21,259 MiB` (`24 GB` Host) | `0` out tokens (strict baseline) |
| **`Cascade` `4B -> Zero-Tok 32B`** | **`75.83%`** (`145` esc) | **`89.11%`** (**`+2.61 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `439.81 ms` (`+12.30%` P95) | **`87.105 s`** | `3,466` (`4B`) / `20,934 MiB` (`32B`) | **`-82.85%` P50** · **`-60.56%` GPU-s** · **`-73.36%` GB-s** (pooled) |
| **`Tier 2` JSON `IFM/Jais-3-32B`** | `—` (`600` req) | `85.83%` (`86.44% EN` · `85.22% AR`) | `80.67%` (`121/150`) | `—` | `—` | `1,476.23` / `1,854.88 ms` | `902.836 s` | `20,936` / `21,261 MiB` (`24 GB` Host) | `15,457` generated tokens (`25.76` mean) |
| **`Cascade` `4B -> JSON 32B`** | **`75.83%`** (`145` esc) | **`90.28%`** (**`+4.45 pp`**) | `91.33%` (`+10.66 pp`) | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `1,813.68 ms` (**`-2.22%` P95**) | **`254.869 s`** | `3,466` (`4B`) / `20,936 MiB` (`32B`) | **`-95.74%` P50** · **`-71.77%` GPU-s** · **`-74.90%` GB-s** (pooled) |
| **`Tier 2` Zero-Tok `gemma-4-12b-it`** | `—` (`600` req) | `78.89%` (`78.89% EN` · `78.89% AR`) | **`100.0%`** | `—` | `—` | `138.83` / `157.63 ms` | `83.829 s` | `8,414` / `8,739 MiB` (`24 GB` Host) | `0` out tokens (strict baseline) |
| **`Cascade` `4B -> Zero-Tok 12B`** | **`75.83%`** (`145` esc) | **`87.06%`** (**`+8.17 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `210.14 ms` (`+33.31%` P95) | **`54.119 s`** | `3,466` (`4B`) / `8,414 MiB` (`12B`) | **`-54.69%` P50** · **`-35.44%` GPU-s** · **`-59.20%` GB-s** (pooled) |
| **`Tier 2` JSON `gemma-4-12b-it`** | `—` (`600` req) | `82.17%` (`84.44% EN` · `79.89% AR`) | `94.00%` (`141/150`) | `—` | `—` | `701.84` / `732.10 ms` | `420.607 s` | `8,414` / `8,739 MiB` (`24 GB` Host) | `21,600` generated tokens (`36.00` mean) |
| **`Cascade` `4B -> JSON 12B`** | **`75.83%`** (`145` esc) | **`89.00%`** (**`+6.83 pp`**) | `97.33%` (`+3.33 pp`) | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `776.75 ms` (`+6.10%` P95) | **`135.391 s`** | `3,466` (`4B`) / `8,414 MiB` (`12B`) | **`-91.04%` P50** · **`-67.81%` GPU-s** · **`-72.55%` GB-s** (pooled) |

*(**Single `24 GB` vs. Pooled Cluster Truth Table:** On a `24 GB` [`24,463 MiB` total / `23,983 MiB` headless allocatable] RTX PRO 5000 Blackwell host, simultaneous **`4B + 12B` co-residency fits** at **`12,188 MiB`** device peak [`11,858 MiB` process sum: `3,446 + 8,412 MiB`]. By contrast, **`4B + 32B` on a single `24 GB` GPU is `INFEASIBLE_SINGLE_24GB`** [`3,466 + 20,934 + 13 = 24,413 MiB > 23,983 MiB` allocatable] and requires a **pooled cluster / dual-node LAN RPC** topology [measured loopback RPC hop latency `0.377 ms` P50 / `1.511 ms` P95]. Reported `-73.36%` / `-59.20%` VRAM-weighted `GB-seconds` savings assume pooled/shared Tier-2 utilization.)*

### 3.2 4-Way Architecture Matrix & Local Encoder Benchmarks

[`w10-b6-encoder-comparison.json`](../benchmarks/market-eval/results/wave10/w10-b6-encoder-comparison.json) empirically compares `J-Decision-4B` against fine-tuned static CPU encoders (`UBC-NLP/MARBERTv2` AR, `answerdotai/ModernBERT-base` EN) and 4 zero-shot NLI/cross-encoder baselines (`joeddav/xlm-roberta-large-xnli`, `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, `facebook/bart-large-mnli`):

| Axis | `J-Decision` (`v1.1.0`) | Fine-Tuned Static CPU Encoder + `MAPIE` (`MARBERTv2` / `ModernBERT`) | Zero-Shot NLI / Cross-Encoder (`XLM-R` / `DeBERTa-v3` / `BART`) | Constrained JSON (`Outlines` / `JSON Schema`) & Cloud APIs |
| :--- | :--- | :--- | :--- | :--- |
| **Air-Gapped Residency (`0.0 B` WAN)** | Mode `0660` UDS / loopback · `3,123–3,466 MiB` edge (`Q4_0`) | `0.0 MiB` GPU (`ONNX` INT8 CPU: `6.43 ms` P50 `MARBERTv2`, `11.87 ms` `ModernBERT`) | Local GPU (`0.0 B` WAN) | Local JSON (`0.0 B` WAN) or External Cloud (`$33.83/1M` `Gemini Decision-1`) |
| **Zero-Shot Unseen Schemas (`K=4..255`)** | Arbitrary runtime `boolean`/`choice`/`score` (`<= 2` passes via `Radix-62`) | **Inapplicable** for unseen dynamic schemas (`K=100..255` requires re-labeling + retraining; `ModernBERT` `49.37%` INT8 acc on `k4`) | **`36.5`–`72.5 pp` lower** (`26.67%`–`62.33%` vs `99.17%` `J-Decision-4B` on bilingual `1,200`, `100%` truncated `> 512–1,024` tok) | Schema compilation + decoding (`JSON 32B` drops unsafe recall to `80.67%` vs `100%` zero-tok) or Cloud API |
| **Calibration, `SAC` & Native OOD** | OOF T-scaling + Bonferroni LTT + LAC Conformal + `pca_residual` OOD (`0.975–1.0` AUROC) | Requires per-task split (`ECE 0.1284–0.1725`, `Near-OOD AUROC 0.600–0.748`) | Severely miscalibrated (`ECE 0.094–0.300`) | JSON raw uncalibrated; `Gemini 3.1 Pro` `ECE 0.1333` on AR-EN |
| **Schema Churn TCO Break-Even** | **`$3,710/yr`** at weekly (`52/yr`) churn (`0.5 h` change) | **`$70,798/yr`** at `52/yr` churn (`16 h` retrain); **breaks even at `>= 2` schema changes/year** | Static template tuning only | External API variable per-token cost (`0` capex when cloud permitted) |

### 3.3 Agent Runtime Integration (`Proof A v2`) & Local E2E Smoke

- **Agent Memory, Pre-Write Safety & `8 GB` Co-Residency ([`w10-b3-proof-a-v2.json`](../benchmarks/market-eval/results/wave10/w10-b3-proof-a-v2.json), `360` cases, `0.0 B` WAN):**
  - *W1 — Retrieval Poisoning (`N=120`):* Raises precision from **`25.00%`** (`BM25 + google/embeddinggemma-2` calibrated reranker) to **`68.97%`** (**`+43.97 pp`** lift, `77.50%` acc vs `33.33%`, `37.85 ms` P50).
  - *W2 — Pre-Write Safety Gate (`N=120`):* Catches **`60/60` (`100.0%`)** adversarial unsafe payloads vs **`21/60` (`35.00%`)** for Layer-0 deterministic rules alone, with **`0/60` (`0.00%`)** benign strict-deny false positives and **`0/60` (`0.00%`)** non-allow friction (`31.70 ms` P50).
  - *W3 — Smart OOD Escalation (`N=120`):* Native `pca_residual` (`64D`) measures **`0.9572` Near-OOD AUROC** (`100.0%` recall) and **`0.9544` Far-OOD AUROC** (`100.0%` recall) across `240`-item disjoint calibration, matching `100.0%` ID accuracy alongside `12B` (`100.0%`).
  - *Concurrent `8 GB` Co-Residency Physics:* Running `J-Decision-4B Q4_0` (`-ngl 99`, `3,330 MiB` process) concurrently alongside an active streaming `12B` host (`-ngl 20`, `3,806 MiB` process, `125` streamed tokens over `28.36 s`) hits **`7,498 MiB` device peak** (`7,136 MiB` process sum) — strictly inside the **`<= 7,702 MiB` `8 GB` edge SLA**. CPU-pinned `google/embeddinggemma-2` (`-ngl 0`) and CPU-pinned `4B` (`-ngl 0`) register **`0` compute VRAM** (`+2 MiB` ambient delta).
- **Honest Cloud-Allowed Boundary Disclosure ([`cloud-and-anyjev-baselines-summary.json`](../benchmarks/market-eval/results/v1.0.0-final/cloud-and-anyjev-baselines-summary.json)):** When external WAN egress is legally permitted and strict **PDPL Article 29** zero-WAN residency is not required, standalone cloud APIs such as `Gemini Decision-1` (`$33.83/1M`, `90.56%` accuracy on non-regulated cloud routing) are simpler and capex-free. `J-Decision` is engineered strictly for **`0.0 B` WAN local sovereign deployments** (`Proof A` and `Proof C`).
- **End-to-End Daemon Smoke ([`tier-a-local-e2e-smoke.json`](../benchmarks/market-eval/results/v1.0.0-final/tier-a-local-e2e-smoke.json)):** Executed offline on an `8 GB` RTX 4060 Laptop GPU (`8,188 MiB`) using `52` synthetic calibration rows (`LAC alpha = 0.12`, global quantile `0.3539`, OOD `tau = 11.7544`). Verified live `HTTP` checks (`R1` Stage-0 `billing` short-circuit at `0.9996`, `R2` Layer-0 `taac_gcc_pdpl_art29_cross_border_guard` deny, `R3` OOD abstention at `12.32 > 11.75`) plus Mode `0660` UDS serving with `artifacts-v1` (`gateAction: deny` on unsafe probe).

---

## 4. Bilingual Sealed Benchmarks (`J-Decision-Bench-AR-EN` & Extended `v2`)

### 4.1 Sealed `J-Decision-Bench-AR-EN` (`N = 700` ID + `N = 200` OOD, `0` Output Tokens)

Evaluated against immutable [`LOCKFILE.sha256`](../benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256) in [`w10-b1-core-continuity.json`](../benchmarks/market-eval/results/wave10/w10-b1-core-continuity.json) (`SAC@5%`, `delta = 0.10`, 5-fold out-of-fold probabilities + fixed-grid `20`-point Bonferroni LTT; `SAC@1%` infeasible on `N_cal = 300` because `20`-point Bonferroni requires `>= 528` zero-error cal rows):

| Variant | Accuracy (`EN / AR`) | `ECE15` / `Brier` | `SAC@5%` OOS Bonferroni LTT (Emp. Err / CP UB) | `LAC` Conformal Coverage @ Singleton | Pure OOD Recall / Comb. Abstain / `AUROC` | `CohErr` (`EN / AR`) · `PermTVD` | Process / Device VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F16` Standalone** (`artifacts-v1/f16/`) | **`94.00%`** (`94.29%` / `93.71%`) | `0.0300` / `0.1064` | **`77.57%`** (`3.50%` err · `0.0474` UB · thr `0.90`) | **`96.00%`** (`0%` fallback) @ `84.00%` | **`85.50%`** / **`97.00%`** / `0.9701` (`88.0%` Near pure / `100%` comb) | `0.0459` (`0.0004` / `0.0914`) · `0.0015` | `9,602` / `9,929 MiB` CUDA |
| **`Q8_0` Standalone** (`artifacts-v1/q8_0/`) | **`94.00%`** (`94.29%` / `93.71%`) | **`0.0206`** / **`0.1059`** | `77.14%` (`3.52%` err · `0.0477` UB · thr `0.90`) | **`96.00%`** (`0%` fallback) @ `83.43%` | **`85.50%`** / `96.50%` / `0.9718` (`88.0%` Near pure / `100%` comb) | **`0.0444`** (`0.0004` / `0.0884`) · **`0.0013`** | `5,476` / `5,801 MiB` CUDA |
| **`Q4_0` Standalone** *(Edge Default)* | `93.14%` (`93.43%` / `92.86%`) | `0.0228` / `0.1169` | `42.86%` (`1.00%` err · `0.0221` UB · thr `0.98`, `0` stratum breaches) | `94.71%` (`0%` fallback) @ **`89.43%`** | `85.00%` / `93.50%` / **`0.9754`** (`87.3%` Far / `78.0%` Near pure) | `0.0498` (`0.0026` / `0.0971`) · `0.0018` | **`3,123 MiB` `Vulkan1`** / `3,446 MiB` CUDA |

*(Runtime vs. Benchmark Threshold Note: Shipped general-purpose `artifacts-v1/*/conformal.json` bundles fit LAC sets at `alpha = 0.10` [`singletonConfidenceThreshold = 0.80` on `Q4_0`, `0.70` on `Q8_0`/`F16`], paired with `DecisionRiskGate` default `minAllowConfidence = 0.85`. Operators enforcing sealed `SAC@5%` bounds on `J-Decision-Bench-AR-EN` should pass `--risk-gate --min-allow-confidence 0.98` [`0.90` on `Q8_0`/`F16`].)*

### 4.2 Extended Bilingual Holdout `v2` (`1,200 cal` · `1,200 test` · `400 ood`, `SAC@1%` Feasible)

Evaluated against [`HOLDOUT-LOCKFILE-v2.sha256`](../benchmarks/wave10-holdouts/HOLDOUT-LOCKFILE-v2.sha256) in [`w10-b2-extended-audit-v2.json`](../benchmarks/market-eval/results/wave10/w10-b2-extended-audit-v2.json) (companion `v1` receipt at [`w10-b2-extended-audit-v1.json`](../benchmarks/market-eval/results/wave10/w10-b2-extended-audit-v1.json)):

| Variant (`v2` Holdout) | Test Acc (`N=1,200`) | `ECE15` / `Brier` | `SAC@1%` (`delta=0.05` Global Cov / Err / UB) | `SAC@5%` (`EN` / `AR` Cov) | Symmetry (`arCohErr` / `enCohErr` / `PermTVD`, `220` pairs) | Dialects & Code-Switch (`N=232`) | Native `64D` `pca_residual` OOD (`Near` / `Far` AUROC, ID FA) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Q4_0` Standalone** | **`98.08%`** | **`0.0062`** / `0.0305` | **`81.00%`** (`0.00%` err · `0.31%` UB · thr `0.98`) | `99.67% EN` / `99.83% AR` | `0.0010` / `0.0018` / `0.0006` | `96.12%` (`ECE 0.0305`) | **`1.0000`** / **`1.0000`** (`0.17%` ID FA) |
| **`Q8_0` Standalone** | **`98.08%`** | `0.0262` / **`0.0263`** | **`97.75%`** (`0.09%` err · `0.40%` UB · thr `0.90`) | `99.33% EN` / `99.00% AR` | **`0.0006`** / **`0.0002`** / **`0.0003`** | **`100.0%`** (`ECE 0.0075`) | **`1.0000`** / **`1.0000`** (`0.33%` ID FA) |

### 4.3 Cloud & Local Zero-Shot Baselines (`J-Decision-Bench-AR-EN` `N = 700`)

Measured with `0.0 B` local weights or zero-shot cloud calls (`thinkingBudget: 0` on Gemini 3 / 3.1; [`cloud-and-anyjev-baselines-summary.json`](../benchmarks/market-eval/results/v1.0.0-final/cloud-and-anyjev-baselines-summary.json)):

| Baseline Model (Zero-Shot on AR-EN) | Overall Accuracy | English Accuracy | Arabic Accuracy | `ECE15` |
| :--- | :---: | :---: | :---: | :---: |
| `Gemini Decision-1` | `85.29%` | `84.00%` | `86.57%` | `0.0438` |
| `Gemini 3.1 Pro` (`thinkingBudget: 0`) | `81.43%` | `78.29%` | `84.57%` | `0.1333` |
| `Gemini 3 Flash` (`thinkingBudget: 0`) | `79.86%` | `78.57%` | `81.14%` | `0.1471` |
| `AnyJev-Full E4B` (local zero-shot) | `68.14%` | `67.14%` | `69.14%` | `0.1357` |
| `AnyJev-1Pass E4B` (local zero-shot) | `68.14%` | `66.57%` | `69.71%` | `0.1281` |

---

## 5. Universal BYO Control Plane Matrix & Out-of-Domain Generalization

### 5.1 Universal BYO Calibration & Conformal Matrix (`vLLM` & `Ollama`, [`w10-b5-byo-matrix.json`](../benchmarks/market-eval/results/wave10/w10-b5-byo-matrix.json))

Evaluated with `0` synthetic fallback floors (`0.0 B` WAN egress, `$0.00` cloud spend, `leakageAudit.v2.passed: true`, `0` overlaps with `150K-v6`) across `v2` extended holdouts (`1,200 cal` · `1,200 test` · `200 ood`) and `DecisionPivot-Core` (`1,024 cal` · `1,024 test` high-raw-ECE proof):

| Model (`vLLM` Zero-Dropout Production SLA) | Post-Cal Acc (`EN / AR`) | Raw -> Post `ECE15` | `SAC@5%` OOS Coverage (Err / UB) | `LAC` Conformal Cov (`alpha=0.05`) | `64D` `pca_residual` OOD (`Near` / `Far` AUROC) | `DecisionPivot` High-Raw-ECE Proof (`Raw -> Post ECE`, Drop) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`IFM/Jais-3-32B`** | **`98.00%`** (`96.00%` / **`100.0%`**) | `0.0414` -> **`0.0146`** (`2.84x`) | **`100.0%`** (`2.00%` err · `2.62%` UB) | `98.00%` (`4.00%` fallback) | `1.0000` / `1.0000` | `0.1467` -> `0.0322` (`4.55x`) · **PASS** | **PASS** |
| **`microsoft/phi-4`** | `95.42%` (`94.67%` / `96.17%`) | `0.0294` -> `0.0320` | `91.92%` (`1.63%` err · `2.24%` UB) | `96.17%` (`2.42%` fallback) | `1.0000` / `1.0000` | `0.3762` -> `0.0358` (`10.52x`) · **PASS** | **PASS** |
| **`google/gemma-4-12b-it`** | `93.83%` (`93.83%` / `93.83%`) | `0.0860` -> `0.0312` (`2.76x`) | `89.67%` (`1.21%` err · `1.76%` UB) | `95.00%` (`1.58%` fallback) | `1.0000` / `1.0000` | `0.3005` -> `0.0327` (`9.20x`) · **PASS** | **PASS** |
| **`humain-ai/ALLaM-7B-Instruct-preview`** | `88.00%` (`88.83%` / `87.17%`) | `0.0560` -> `0.0270` (`2.08x`) | `74.33%` (`1.46%` err · `2.12%` UB) | `97.25%` (`0%` fallback) | `1.0000` / `1.0000` | `0.3207` -> `0.0286` (`11.23x`) · **PASS** | **PASS** |
| **`mistralai/Mistral-7B-Instruct-v0.3`** | `85.75%` (`90.67%` / `80.83%`) | `0.1021` -> `0.0643` (`1.59x`) | `72.67%` (`2.98%` err · `3.86%` UB) | `93.83%` (`0%` fallback) | `1.0000` / `1.0000` | `0.4402` -> `0.0362` (`12.17x`) · **PASS** | **Honest ECE `0.0643 > 0.045`** |

*(On `Ollama` `dev_best_effort` tier across scored models [`gemma4:12b`, `mistral`, `phi4`, `allam`], every scored model achieved **`0` `SAC@5%` risk breaches** despite Ollama's `30.0%–57.2%` upstream `top_logprobs=5` token dropout rate, while `IFM/Jais-3-32B` reported `UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON` in Ollama. Immutable `v1` companion metrics are dual-reported inside `w10-b5-byo-matrix.json`.)*

### 5.2 `JEVal-EN`, `DecisionPivot-Core` & Opt-In CoT Parity

- **`JEVal-EN` (`N = 5,231`, [`w10-b1-jeval-dp-q4_0.json`](../benchmarks/market-eval/results/wave10/w10-b1-jeval-dp-q4_0.json)):** Fresh `Q4_0` single-pass reaches **`66.53%`** accuracy (`3,480/5,231`; `66.34%` clean excluding `nlu-eval-68`, `n = 5,071`; **`74.21%`** on clean `K > 62`, `n = 601`; `22` extreme prompts truncated at `32K` ctx, `peakVramMib = 5,439 MiB`). Target-domain `dev_cal` (`N = 1,309`) calibration lowers `ECE15` from `0.1689` raw to **`0.0329`** and delivers `90.25%` LAC conformal coverage (`0%` empty fallback, `singletonRate = 40.55%`, `singletonAccuracy = 88.78%`).
- **`DecisionPivot-Core` (`N = 5,851`) & Blackwell CoT Parity ([`dp-cot-blackwell-parity.json`](../benchmarks/market-eval/results/v1.0.0-final/dp-cot-blackwell-parity.json)):**
  - Single-pass `rawSinglePass` (`0` output tokens) achieves **`45.67%`** accuracy and **`8.35%`** pair accuracy (`54.85%` flip-order accuracy, `74.52%` constant-key group rate; raw `ECE 0.3516`, `dev_cal ECE 0.0599`, `SAC@5%` infeasible). Multi-step state reconciliation requires opt-in `--cot-mode selective` / `always` or Tier-2 escalation.
  - Shipped [`artifacts-v1/experimental-cot-en-1024/`](../benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/experimental-cot-en-1024/scope.json) remains **locked `EXPERIMENTAL_NON_PRODUCTION`**, English-only (`languagesSupported: ["en"]`, fitted on `243` `!cotHitCap` rows; `OOF ECE 0.0319`). Live probe verification in `w10-b1-core-continuity.json` (`24` EN/AR items) confirmed `25.0%` cap hits, `0.9973` parity diff without strict `--parallel 1`, and infeasible `SAC@5%`, keeping `--cot-mode off` mandatory by default.
- **When Not to Use `J-Decision-4B` Raw System-1:** Do not deploy `J-Decision-4B` (`--cot-mode off`) for free-form open-ended text generation, multi-hop counterfactual state tracking without opt-in CoT or Tier-2 escalation, or uncalibrated cross-domain workloads without domain calibration.

---

## 6. Security/Ops Assurance & Reproducing Verification Gates

All 8 adversarial security, Saudi statutory (`520/520` `statutory-v2` + `120/120` Arabic red-team), live Docker `--network=none` / `bwrap --unshare-net` air-gap, TLS 1.3 mTLS, `fsGroup` atomic hot-reload, resilience/graceful-drain, and supply-chain checks pass in [`w10-security-ops-receipt.json`](../benchmarks/market-eval/results/wave10/w10-security-ops-receipt.json) (`8/8 PASS`, `$0.00` cloud, `0.0 B` WAN).

```bash
# 1. Verify SHA-256 lockfiles, zero WAN/secret/host leaks, and 0 runtime deps
# (fresh git checkouts use default permissions unless chmod 0444 is set on sealed hosts)
node scripts/verify-gates.mjs --strict-sealed-mode --allow-git-checkout-mode

# 2. Verify release benchmark ledger and SHA-256 sidecars offline
pnpm bench:ledger --verify-only

# 3. Inspect Sovereign Live Cascade Proof C receipt
node -e "import { readFileSync } from 'node:fs'; console.log(JSON.parse(readFileSync('benchmarks/market-eval/results/wave10/w10-b4-proof-c-v2.json', 'utf8')).cascades);"
```
