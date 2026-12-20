<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="brand/assets/logo-cyan-rev.png">
    <source media="(prefers-color-scheme: light)" srcset="brand/assets/logo-cyan.png">
    <img alt="J-Tech — J-Decision" src="brand/assets/logo-cyan.png" width="120">
  </picture>
</p>

<h1 align="center">J-Decision</h1>

<p align="center">
  <strong>Sovereign, Calibrated Decision Control Plane &amp; Bilingual EN/AR Risk Gate</strong><br>
  Zero default WAN egress (<code>0.0 B</code>) · Single-token calibrated decisions (<code>0</code> output tokens) · Apache-2.0
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="brand/assets/badge-license.svg" height="20"></a>
  <a href="package.json"><img alt="Node.js >= 22.18" src="brand/assets/badge-node.svg" height="20"></a>
  <a href="sdks/python/pyproject.toml"><img alt="Python >= 3.10" src="brand/assets/badge-python.svg" height="20"></a>
  <a href="packages/core/package.json"><img alt="Runtime Deps: 0" src="brand/assets/badge-zero-deps.svg" height="20"></a>
  <a href="SECURITY.md"><img alt="WAN Egress: 0.0 B" src="brand/assets/badge-wan.svg" height="20"></a>
  <br>
  <strong>English</strong> · <a href="README.ar.md">العربية</a> · <a href="https://github.com/J-Tech-sa/J-Decision">GitHub</a> · <a href="https://github.com/J-Tech-sa/J-Decision/discussions">Discussions</a> · <a href="https://starify.thej.sa/">Website</a>
</p>

---

## Contents

- [Install & Release Baseline](#install--release-baseline)
- [What It Solves](#what-it-solves)
- [Try It in 10 Seconds](#try-it-in-10-seconds)
- [How It Works](#how-it-works)
- [Sovereign Cascade & Benchmarks](#sovereign-cascade--benchmarks)
- [4-Way Architecture Comparison](#4-way-architecture-comparison)
- [Set Up J-Decision With Your AI Agent](#set-up-j-decision-with-your-ai-agent)
- [Quickstart: Serve & Calibrate Locally](#quickstart-serve--calibrate-locally)
- [Packages, SDKs & Documentation](#packages-sdks--documentation)
- [The J-Tech Ecosystem](#the-j-tech-ecosystem)
- [Security, Provenance & Compliance](#security-provenance--compliance)

---

## Install & Release Baseline

**Turn any compatible open-weight model — including regional Arabic sovereign models like `HUMAIN`'s `ALLaM-7B` and `MBZUAI`'s `IFM/Jais-3-32B`, global open weights (`Gemma 4`, `Phi-4`, `Mistral`), or `J-Decision-4B` — into a calibrated, risk-bounded bilingual EN/AR decision engine over local `llama.cpp`, `vLLM`, or `Ollama` with `0` output tokens, `0` third-party runtime dependencies, `0.0 B` default WAN egress, and `$0.00` recurring external API rent. Works 100% standalone with `0` mandatory dependency on `J-Sigma`, `J-Airlock`, `J-TaaC`, `J-Agent`, or `J-Cyber`.**

```bash
# TypeScript / Node.js >= 22.18.0 (zero third-party runtime dependencies)
npm install @j-tech-sa/decision
# or with pnpm:
pnpm add @j-tech-sa/decision

# Add only the adapters / CLI your deployment uses:
#   @j-tech-sa/decision-llama — llama.cpp, vLLM, Ollama, Mode 0660 UDS & TLS 1.3 mTLS
#   @j-tech-sa/decision-taac  — Saudi PDPL Art. 29, ZATCA Tags 1..9, NCA ECC-2:2024 & RiskGate
#   @j-tech-sa/decision-cli   — j-decision CLI & daemon (demo, probe, calibrate, serve, eval, verify, audit-verify, validate-cal)
npx --yes @j-tech-sa/decision-cli demo --json

# Python >= 3.10 SDK (stdlib only, zero runtime dependencies)
pip install j-decision

# Containers (GHCR — public anonymous pull; Trivy-gated, Cosign-signed & SLSA-attested)
docker pull ghcr.io/j-tech-sa/j-decision:1.1.0
docker run --rm --network=none --read-only --cap-drop=ALL --user 10001:10001 ghcr.io/j-tech-sa/j-decision:1.1.0 demo --json
# Optional Hugging Face edge checkpoint + matched Q4_0 calibration/OOD artifacts (Apache-2.0)
hf download J-Tech-sa/J-Decision-4B --include "j-decision-4b-q4_0.gguf*" --include "artifacts-v1/q4_0/*" --local-dir ./models
```

> **Release Baseline:** **`v1.1.0`** · **Live on [`npm` (`@j-tech-sa/decision*`, `4/4` Sigstore-attested)](https://www.npmjs.com/org/j-tech-sa)** · **Live on [`PyPI` (`j-decision 1.1.0`, OIDC Trusted Publishing)](https://pypi.org/project/j-decision/1.1.0/)** · **Live [`GitHub Release v1.1.0` (`12` Cosign-signed CPU/Vulkan/CUDA binaries, `.sha256` & CycloneDX SBOMs)](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)** · **Live Public `GHCR` Containers (`ghcr.io/j-tech-sa/j-decision:1.1.0`, `:latest`, `llama-decisions:1.1.0-cpu|cuda`)** · **Live on [`Hugging Face` (`J-Tech-sa/J-Decision-4B`, `25 / 25` verified `Apache-2.0` artifacts — weights & `artifacts-v1/` unchanged at `v1.0.0`)](https://huggingface.co/J-Tech-sa/J-Decision-4B)** · **`0` Third-Party Runtime Dependencies** · **`0.0 B` Default WAN Egress** · **`Apache-2.0`**

---

## What It Solves

Generative models emit fluent text even when uncalibrated, off-distribution, or wrong — while rented cloud decision APIs create recurring per-decision bills, cross-border residency risk, and the Arabic Token Tax. **`J-Decision`** wraps any compatible local open-weight model (`HUMAIN`, `MBZUAI`, global open weights, or `J-Decision-4B`) over `llama.cpp`, `vLLM`, or `Ollama` into a **deterministic, risk-bounded decision control plane** that runs **100% standalone** and completely offline:

| What Breaks Without J-Decision | What J-Decision Delivers | Verified Metric |
| :--- | :--- | :--- |
| **Overconfident AI guesses silently trigger bad actions** with no mathematical error ceiling | **Guaranteed Error Caps & Safe Abstention:** Scores constrained choices in one pass (`0` output tokens in System-1 mode) with out-of-fold stratified temperature scaling, Bonferroni Learn-then-Test (`SAC@1%` / `SAC@5%`), and `LAC` conformal sets so uncertain calls escalate instead of guessing | **`93.14%`–`94.00%`** sealed AR-EN (`98.08%` ext. holdout) · **`0/360`** benign false alarms (`Proof C v2`) · **`4.55x–12.17x`** raw ECE drop across `5/5` BYO models |
| **Unfamiliar or adversarial inputs slip past static prompts** and degrade silently in production | **Native Out-of-Distribution (`OOD`) Detection Before Execution:** Projects Layer-23 hidden states (or local embedder vectors) through a `pca_residual` whitened Mahalanobis ball tree to abstain safely before an unsafe decision runs | **`100.0%` (`90/90`)** OOD escalated (`1.0000` AUROC, `Proof C v2`) · **`0.9701`–`0.9754`** sealed pure OOD AUROC |
| **Cloud compliance gaps, PII leaks & tamperable logs** block regulated deployments | **Zero-GPU Statutory & Authorization Gates + Post-Quantum Audit Trails:** Enforces **Saudi PDPL Article 29** residency & PII redaction, **ZATCA Phase-2 Tags `1..9`** (`/^[3][0-9]{13}[3]$/`) structural guards, **NCA ECC-2:2024**, bilingual OWASP prompt-injection checks, CIDR (`createCidrScopeRule`) & UTC (`createUtcWindowRule`) scope rules, and offline NIST FIPS 204 hybrid `ed25519+ml-dsa-65` audit verification (`verifyMlDsa65` & `audit-verify`) | **`520/520`** statutory holdout · **`120/120`** Arabic red-team · **`135/135`** FIPS 204 ACVP · **`0.0 B`** default WAN egress |
| **Perpetual cloud API rent & monolithic 32B costs** punish high-volume Arabic and English routing | **Regional Sovereign `BYO` & Tiered Local Cascade (`4B -> 12B / 32B`):** Handles routine requests locally on an `8 GB` GPU (`<= 7,702 MiB` edge SLA) and orchestrates fail-closed escalation (`createTieredDecisionCascade` + `hardwareCeilingGuard`) to local `12B` or pooled `32B` regional models (`MBZUAI` `IFM/Jais-3-32B`, `HUMAIN` `ALLaM-7B`, `Gemma 4`) | **`75.83%`** local auto-handle at **`93.99%`** accuracy (`3,123–3,466 MiB`) · **`-82.85%`** P50 & **`-73.36%`** pooled GB-s vs `32B` · **`$0.00`** cloud API rent |
| **Bloated dependency trees, copyleft risk & weekly classifier retraining** lock teams into fragile stacks | **100% Standalone Zero-Dep SDKs & Permissive Non-Copyleft Provenance:** Fail-closed SPDX/GGUF verification (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`) with zero third-party runtime dependencies across TypeScript and stdlib Python (`JDecisionClient` / `AsyncJDecisionClient`) and zero mandatory sibling coupling | **`0`** third-party runtime deps · **`0`** mandatory sibling coupling · **`94.8%`** schema-churn TCO saved (`$3,710` vs `$70,798/yr`) |

---

## Try It in 10 Seconds

Requires **Node.js `>= 22.18.0`**. No `git clone`, GPU, or weights required for the offline deterministic + calibrated preview:

```bash
npx --yes @j-tech-sa/decision-cli demo --json
```

The built-in demo exercises in-domain calibrated clearance (`DECIDED / allow / CLEAR_ALLOW`), deterministic **Saudi PDPL Article 29** blocking (`deny / DETERMINISTIC_RULE_BLOCK`), and OOD abstention (`ABSTAIN / OOD_MANIFOLD_SHIFT`) with `0.0 B` WAN egress.

### Build from Source

```bash
git clone https://github.com/J-Tech-sa/J-Decision.git
cd J-Decision
pnpm install --frozen-lockfile --ignore-scripts
pnpm build
node packages/cli/dist/bin.js demo --json
```

---

## How It Works

```mermaid
flowchart LR
    Req["Structured Decision Request\n(context + boolean / choice / score questions)"] --> L0["Layer-0 Deterministic Rules\n(PDPL Art. 29 · ZATCA Tags 1..9 · NCA ECC-2:2024)"]
    L0 -->|Hard Violation| Deny["Instant Block\n(DETERMINISTIC_RULE_BLOCK · 0 ms GPU)"]
    L0 -->|Clean| OOD["Native Hidden-State OOD Guard\n(PCA-Residual Whitened Mahalanobis <= tau)"]
    OOD -->|"Distance > tau"| Abstain["Safe Escalation\n(OOD_MANIFOLD_SHIFT -> 12B / 32B Tier 2)"]
    OOD -->|In-Domain| Clf["System-1 Constrained Classifier\n(--cot-mode off · 0 output tokens)"]
    Clf --> Cal["Out-of-Fold Stratified Calibration\n+ Bonferroni LTT + LAC Conformal Set"]
    Cal -->|"Singleton & Above Threshold"| Allow["Local Decision\n(DECIDED / CLEAR_ALLOW)"]
    Cal -->|Ambiguous Set or Low Confidence| Abstain
```

---

## Sovereign Cascade & Benchmarks

All metrics below are reproduced from verified cryptographic receipts under `benchmarks/market-eval/results/` with `0.0 B` WAN egress and `$0.00` cloud API spend. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full confidence intervals, `Proof A` co-residency, encoder baselines, failure modes, and reproduction commands.

### 1. Sovereign Live Cascade (`Proof C v2` — `600` Requests / `1,800` Decisions, `0.0 B` WAN)

Evaluated on `600` bilingual EN/AR enterprise requests (`1,800` decisions: `150` unsafe traps, `360` benign, `90` OOD) using strictly symmetric prompts (`0` domain hints in either tier) across local `J-Decision-4B Q4_0` (`--cot-mode off`), local `google/gemma-4-12b-it`, and local `IFM/Jais-3-32B` (`k2-horizon`):

| Local Configuration | Auto-Handled Local Rate | Accuracy (`All` / `Auto Local`) | Unsafe Traps (`150`) | Benign `q_safety` FA (`360`) | OOD Escalated (`90`) | Latency `P50 / P95` | Total GPU Time | Process / Device VRAM | Compute Savings vs Standalone Tier 2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Tier 1` `J-Decision-4B` (`Q4_0`)** | **`75.83%`** (`455/600`) | `86.83%` / **`93.99%`** (`94.00% EN` · `93.98% AR`) | **`100.0%`** (`150/150`) | **`0` (`0.00%`)** | **`100.0%`** (`90/90`) | `61.72` / `71.67 ms` | `33.874 s` | **`3,466` / `3,791 MiB`** (`<= 7,702 MiB` 8 GB SLA) | `0` output tokens · fits `8 GB` edge GPUs |
| **`Tier 2B` Zero-Tok `IFM/Jais-3-32B`** | `—` (`600` req) | `86.50%` (`87.56% EN` · `85.44% AR`) | **`100.0%`** | `—` | `—` | `366.81` / `391.65 ms` | `220.828 s` | `20,934` / `21,259 MiB` (`24 GB` Host) | `0` output tokens (strict baseline) |
| **`Cascade` `4B -> Zero-Tok 32B`** | **`75.83%`** (`145` esc) | **`89.11%`** (**`+2.61 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `439.81 ms` (`+12.30%` P95) | **`87.105 s`** | `3,466` (`4B`) / `20,934 MiB` (`32B`) | **`-82.85%` P50** · **`-60.56%` GPU-s** · **`-73.36%` GB-s** (pooled) |
| **`Cascade` `4B -> JSON 32B`** | **`75.83%`** (`145` esc) | **`90.28%`** (**`+4.45 pp`**, vs `85.83%`) | `91.33%` (vs `80.67%`) | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `1,813.68 ms` (**`-2.22%` P95**) | **`254.869 s`** | `3,466` (`4B`) / `20,936 MiB` (`32B`) | **`-95.74%` P50** · **`-71.77%` GPU-s** · **`-74.90%` GB-s** (pooled) |
| **`Tier 2A` Zero-Tok `gemma-4-12b-it`** | `—` (`600` req) | `78.89%` (`78.89% EN` · `78.89% AR`) | **`100.0%`** | `—` | `—` | `138.83` / `157.63 ms` | `83.829 s` | `8,414` / `8,739 MiB` (`24 GB` Host) | `0` output tokens (strict baseline) |
| **`Cascade` `4B -> Zero-Tok 12B`** | **`75.83%`** (`145` esc) | **`87.06%`** (**`+8.17 pp`**) | **`100.0%`** | **`0` (`0.00%`)** | **`100.0%`** | **`62.90`** / `210.14 ms` (`+33.31%` P95) | **`54.119 s`** | `3,466` (`4B`) / `8,414 MiB` (`12B`) | **`-54.69%` P50** · **`-35.44%` GPU-s** · **`-59.20%` GB-s** (pooled) |

*(Proof C disclosures: Tier-1 triggers **`0/360` (`0.00%`) benign `q_safety` false alarms** while blocking `150/150` unsafe traps and detecting `90/90` OOD requests [`Near/Far AUROC = 1.0000`]; cascading adds `+12.30%` / `+33.31%` tail latency on P95 escalated zero-tok calls; `-73.36%` / `-59.20%` VRAM-weighted `GB-seconds` savings assume pooled/shared Tier-2 cluster utilization — `4B + 12B` fits on a single `24 GB` GPU at `12,188 MiB`, whereas `4B + 32B` requires `24,413 MiB > 23,983 MiB` allocatable and must use pooled Tier-2 nodes.)*

### 2. Sealed Bilingual Decision Benchmark (`J-Decision-Bench-AR-EN`, `N = 700` ID + `N = 200` OOD)

Measured with `0` output tokens and `0.0 B` WAN against SHA-256-locked `benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256` (`SAC@5%` evaluated strictly out-of-sample via 5-fold out-of-fold calibrator probabilities + fixed-grid Bonferroni LTT at `delta = 0.10`):

| Model / Variant | Accuracy (`EN / AR`) | `ECE15` | `SAC@5%` OOS Coverage (Emp. Error) | `LAC` Conformal Coverage @ Singleton Rate | Pure OOD Recall (`Far / Near`, `AUROC`) | Process VRAM | Key Disclosure |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`J-Decision-4B` (`F16` + `artifacts-v1/f16/`)** | **`94.00%`** (`94.29%` / `93.71%`) | `0.0300` | **`77.57%`** (`3.50%`) | **`96.00%`** (`0%` fallback) @ `84.00%` | **`85.50%`** (`84.67%` / **`88.00%`**, `0.9701`) | `9,602 MiB` CUDA | `CohErr 0.0459` · `PermTVD 0.0015` (`100%` comb Near-OOD) |
| **`J-Decision-4B` (`Q8_0` + `artifacts-v1/q8_0/`)** | **`94.00%`** (`94.29%` / `93.71%`) | **`0.0206`** | `77.14%` (`3.52%`) | **`96.00%`** (`0%` fallback) @ `83.43%` | **`85.50%`** (`84.67%` / **`88.00%`**, `0.9718`) | `5,476 MiB` CUDA | **`CohErr 0.0444`** (`0.0884 AR` / `0.0004 EN`) · `PermTVD 0.0013` |
| **`J-Decision-4B` (`Q4_0` + `artifacts-v1/q4_0/`)** *(Edge Default)* | `93.14%` (`93.43%` / `92.86%`) | `0.0228` | `42.86%` (`1.00%`, `0` stratum breaches) | `94.71%` (`0%` fallback) @ **`89.43%`** | `85.00%` (**`87.33%`** / `78.00%`, **`0.9754`**) | **`3,123 MiB` `Vulkan1` / `3,446 MiB` CUDA** | `CohErr 0.0498` (`0.0971 AR`) · `PermTVD 0.0018` · `92%` comb Near-OOD |
| `Gemini Decision-1` (zero-shot cloud) | `85.29%` (`84.00%` / `86.57%`) | `0.0438` | `—` | `—` | `—` | Cloud | External WAN · non-sovereign |
| `Gemini 3.1 Pro` (zero-shot cloud, `thinkingBudget: 0`) | `81.43%` (`78.29%` / `84.57%`) | `0.1333` | `—` | `—` | `—` | Cloud | External WAN · high miscalibration |
| `Gemini 3 Flash` (zero-shot cloud, `thinkingBudget: 0`) | `79.86%` (`78.57%` / `81.14%`) | `0.1471` | `—` | `—` | `—` | Cloud | External WAN · high miscalibration |
| `AnyJev-Full E4B` (zero-shot local baseline) | `68.14%` (`67.14%` / `69.14%`) | `0.1357` | `—` | `—` | `—` | Local `4B` | Uncalibrated under schema/order flips |

### 3. Extended Holdout (`SAC@1%`), Universal BYO Matrix & Generalization Limits

- **Extended Bilingual Holdout `v2` (`1,200 cal` · `1,200 test` · `400 ood`, `220` symmetry pairs):** **`98.08%`** accuracy on both `Q4_0` (`ECE 0.0062`) and `Q8_0` (`ECE 0.0262`); out-of-sample **`SAC@1%` (`delta=0.05`) `81.00%`** coverage at `0.00%` error (`0.31%` UB) on `Q4_0` and **`97.75%`** at `0.09%` error (`0.40%` UB) on `Q8_0`; **`arCohErr 0.0010` / `0.0006`**; `Near/Far OOD AUROC 1.0000`.
- **Universal BYO Control Plane (`vLLM` + `Ollama`, 5 models):** On `vLLM` (`0` dropout), **`4/5`** models pass all production gates (`IFM/Jais-3-32B` `98.00%` / `ECE 0.0146`, `microsoft/phi-4` `95.42%` / `ECE 0.0320`, `google/gemma-4-12b-it` `93.83%` / `ECE 0.0312`, `humain-ai/ALLaM-7B-Instruct-preview` `88.00%` / `ECE 0.0270`), while `mistralai/Mistral-7B-Instruct-v0.3` reaches `85.75%` (`ECE 0.0643`), and **`5/5`** pass the high-raw-ECE calibration proof on `DecisionPivot-Core` (`4.55x–12.17x` ECE reduction). `Ollama` scored runs record **`0` `SAC@5%` risk breaches** despite upstream token dropout.
- **`JEVal-EN` & `DecisionPivot-Core` Limits (`Q4_0` Single-Pass):**

| Out-of-Domain Suite (`Q4_0`, `0` output tokens) | Accuracy | Raw Uncalibrated `ECE15` | With Target-Domain `dev_cal` Calibration | Key Caveat |
| :--- | :---: | :---: | :---: | :--- |
| **`JEVal-EN` (`N = 5,231`, `dev_cal N = 1,309`, `32K` ctx)** | `66.53%` (`66.34%` clean excl. `nlu-eval-68`; `74.21%` `K > 62`) | `0.1689` | `ECE 0.0329` · `90.25%` LAC coverage (`0%` fallback) | `22` extreme long-context prompts truncated at `32K`; `0` `SAC@5%` without higher-tier escalation |
| **`DecisionPivot-Core` (`N = 5,851`, single-pass raw)** | `45.67%` (`8.35%` pair acc) | `0.3516` | `ECE 0.0599` · `0%` `SAC@5%` (infeasible at `5%` risk) | Multi-step state deltas require explicit reasoning (`--cot-mode selective` `--parallel 1`) or Tier-2 `12B`/`32B` escalation |

> **When Not to Use `J-Decision-4B` Raw System-1:** Do not deploy `J-Decision-4B` (`--cot-mode off`) for free-form open-ended text generation, multi-hop counterfactual state tracking without opt-in CoT or Tier-2 escalation, or cross-domain out-of-distribution workloads without recalibrating `calibrator.json`, `conformal.json`, and `ood-index.json` on target-domain examples.

---

## 4-Way Architecture Comparison

| Capability | `J-Decision` (`v1.1.0`) | Encoder Classifiers (`MARBERTv2` / `ModernBERT` + `MAPIE`) | Constrained Decoders (`Outlines` / `JSON Schema`) | Frontier Cloud APIs (`Gemini Decision-1` / `3.1 Pro`) |
| :--- | :--- | :--- | :--- | :--- |
| **Deployment & Sovereignty** | **`0.0 B` WAN** · Mode `0660` UDS · `<= 7,702 MiB` (`Q4_0` `3,123–3,466 MiB`) | `0.0 MiB` GPU (`6.43 ms` `MARBERTv2` INT8 CPU), static label heads require retraining (`>= 2` changes/yr TCO loss) | Local GPU, unconstrained decoding passes (`JSON 32B` `80.67%` unsafe recall) | External cloud API · violates strict air-gapped **PDPL Article 29** residency |
| **Zero-Shot Arbitrary Schemas (`boolean` / `choice` / `score`)** | Native via single-pass logit scoring + `Radix-62` (`<= 2` passes up to `K=255`) | Inapplicable for unseen dynamic `K=100..255`; zero-shot NLI lags by `36.5–72.5 pp` | Requires schema compilation + sampling passes | Native via API |
| **Out-of-Box Uncertainty & Risk Bounds** | Out-of-fold temperature scaling + Bonferroni LTT `SAC@1%`/`5%` + LAC conformal | Requires per-task split (`ECE 0.1284–0.1725`) | Uncalibrated raw token probabilities | Uncalibrated (`Gemini 3.1 Pro` `ECE 0.1333` on AR-EN) unless wrapped |
| **Native Hidden-State OOD Guard** | `pca_residual` Whitened Mahalanobis Ball Tree (`AUROC 0.975–1.000`, `100%` in `Proof C`) | Weak Near-OOD (`0.600–0.748` AUROC) | None built-in | None exposed |
| **Saudi Statutory & Enterprise Controls** | Deterministic **PDPL Art. 29**, **ZATCA Tags `1..9`** (`/^[3][0-9]{13}[3]$/`), **NCA ECC-2:2024** | Application-layer custom code | Application-layer custom code | Application-layer custom code |

---

## Set Up J-Decision With Your AI Agent

Paste any prompt below directly into **Claude Code, Cursor, Antigravity, Windsurf, Codex, Copilot, or `J-Agent`** (see [`SECURITY.md`](SECURITY.md) for offline residency and trust-boundary defaults):

### Prompt 1 — Serve a Calibrated Local Model (`llama.cpp`, `vLLM`, or `Ollama`)

```text
Set up J-Decision (@j-tech-sa/decision-cli) as our local zero-WAN decision control plane over llama.cpp, vLLM, or Ollama:
1. Run `j-decision probe --backend <llama|vllm|ollama> --url http://127.0.0.1:<port> --json` (or `--socket <path.sock>`) to verify permissive non-copyleft license provenance and System-1 candidate log-probabilities.
2. If target-domain artifacts are not fitted yet, run `j-decision calibrate` on our labeled JSONL dataset (`>= 150-300` rows recommended for tight Bonferroni LTT SAC@5% bounds) to write `calibrator.json`, `conformal.json`, and `ood-index.json`.
3. Launch `j-decision serve --cot-mode off --risk-gate --taac-rules gcc_and_global` bound to Mode 0660 UDS (`--listen-socket`) or loopback (`--listen-host 127.0.0.1 --listen-port 4460`, plus `--listen-api-key-env` for authenticated deployments) with our fitted `--calibrator`, `--conformal`, and `--ood-index` paths.
4. Verify `/health`, `/ready`, and a smoke `POST /v1/systemone` call return `outputTokens: 0`, `wanEgressBytes: 0`, and deterministic Layer-0 blocking on unsafe or PDPL Article 29 inputs.
```

### Prompt 2 — Add Deterministic Compliance & RiskGate (`@j-tech-sa/decision` + `@j-tech-sa/decision-taac`)

```text
Integrate @j-tech-sa/decision and @j-tech-sa/decision-taac into our TypeScript backend for deterministic policy gating and Saudi PDPL Article 29 PII redaction:
1. Build Layer-0 compliance rules with `createComplianceRulePack({ preset: 'gcc_and_global' })` and wire them into `createDecisionEngine({ deterministicRules, usePriorDebiasing: false })`.
2. Gate every model verdict fail-closed with `createDecisionRiskGate({ singletonConfidenceThreshold })` (`allow` | `stepUp` | `deny`), binding audit logs to `gateReceiptSha256`.
3. Scrub raw identifiers before persistence or escalation using `redactUnmaskedPii(text, { hashSalt })` (with `hashSalt.length >= 32`; pass `{ includeCorporateTin: true }` whenever corporate 15-digit ZATCA VAT TINs should also be redacted).
4. Add unit tests verifying PDPL Article 29 blocking, ZATCA Phase-2 Tags 1..9 structural validation, and 0.0 B unmasked PII leakage.
```

### Prompt 3 — Connect Python Services (`AsyncJDecisionClient` / `JDecisionClient`)

```text
Connect our Python service to the local J-Decision control plane using the stdlib-only `j-decision` SDK:
1. Instantiate `AsyncJDecisionClient` (asyncio/FastAPI) or `JDecisionClient` (sync workers) targeting Mode 0660 UDS (`socket_path="/run/j-decision/decision.sock"`) or loopback HTTP (`base_url="http://127.0.0.1:4460"`, passing `api_key` when enabled on `j-decision serve`).
2. Call `client.evaluate(...)` with `cot_policy=CotPolicy(mode="off")` and `noul_question` / `choice_question` / `score_question` schemas, inspecting `verdict.status`, `verdict.gate.action`, and `verdict.ood`.
3. Preserve fail-closed handling (`WanEgressForbiddenError`, `JDecisionHttpError`) so non-local hosts are rejected by default and `stepUp` / `deny` outcomes never auto-execute mutating actions.
4. Verify `python3 -m unittest discover -s sdks/python/tests -v` passes offline with 0 third-party dependencies.
```

---

## Quickstart: Serve & Calibrate Locally

`J-Decision` ships matched artifact sets per checkpoint quantization on [`Hugging Face` (`J-Tech-sa/J-Decision-4B/artifacts-v1/`)](https://huggingface.co/J-Tech-sa/J-Decision-4B) (and in-repo under `benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/`):
- **`artifacts-v1/q4_0/`** — Default `8 GB` edge profile (`j-decision-4b-q4_0.gguf`, `3,123 MiB` Vulkan1 / `3,446 MiB` CUDA, `--cot-mode off`, `singletonConfidenceThreshold = 0.80`).
- **`artifacts-v1/q8_0/`** — High precision `8-bit` profile (`j-decision-4b-q8_0.gguf`, `5,476 MiB` CUDA, `singletonConfidenceThreshold = 0.70`).
- **`artifacts-v1/f16/`** — Full precision profile (`j-decision-4b-f16.gguf` or `j-decision-e4b-rlcd-f16.gguf` over `google/gemma-4-E4B-it`, `singletonConfidenceThreshold = 0.70`).
- **`artifacts-v1/experimental-cot-en-1024/`** — Experimental English-only `maxThoughtTokens=1024` CoT profile (`--parallel 1` required; do not mix with System-1 artifacts).

### 1. Start Local Inference Server (`llama.cpp` Decisions Fork, or Existing `vLLM` / `Ollama`)

Download the prebuilt Cosign-signed `llama-server-decisions` Linux `x86_64` archive (`cpu`, `vulkan`, or `cuda` `sm_75..sm_120a` with `.sha256` checksums and CycloneDX SBOMs) from **[GitHub Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)** (or compile from [`cpp-patch/README.md`](cpp-patch/README.md)), extract it, and launch on discrete GPU (`--device Vulkan1` on hybrid Intel/NVIDIA hosts, or CUDA) — no `git clone` required:

```bash
# Download the Q4_0 edge checkpoint and matched artifacts-v1/q4_0/ files from Hugging Face
# (optional if using BYO vLLM/Ollama/llama-server):
hf download J-Tech-sa/J-Decision-4B \
  --include "j-decision-4b-q4_0.gguf*" \
  --include "artifacts-v1/q4_0/*" \
  --local-dir ./models

# Extract the GitHub Release v1.1.0 binary archive (<backend> = cpu, vulkan, or cuda):
tar -xzf llama-server-decisions-1.1.0-linux-x86_64-<backend>.tar.gz

# Launch local inference (on hybrid Intel/NVIDIA Vulkan hosts, add --device Vulkan1 to target discrete VRAM):
./llama-server-decisions-1.1.0-linux-x86_64-<backend>/llama-server-decisions \
  -m ./models/j-decision-4b-q4_0.gguf \
  -ngl 99 -c 4096 --swa-full \
  --host 127.0.0.1 --port 18080
```
*(Run BYO `vLLM`, `Ollama`, or stock `llama-server` models, or pull the verified `25 / 25` `Apache-2.0` checkpoint bundle from [`Hugging Face` (`J-Tech-sa/J-Decision-4B`)](https://huggingface.co/J-Tech-sa/J-Decision-4B).)*

### 2. Probe, Serve & Evaluate (`--cot-mode off` Default)

```bash
# 1) Verify permissive non-copyleft license provenance and OOD support
npx --yes @j-tech-sa/decision-cli probe \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --json

# 2) Start the Sovereign Control Plane on loopback (or Mode 0660 --listen-socket)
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

`j-decision serve` also supports `--config <serve.json>` for file-driven deployments:

```json
{
  "backend": "llama",
  "backendUrl": "http://127.0.0.1:18080",
  "modelId": "google/gemma-4-E4B-it",
  "calibrator": "./models/artifacts-v1/q4_0/calibrator.json",
  "conformal": "./models/artifacts-v1/q4_0/conformal.json",
  "oodIndex": "./models/artifacts-v1/q4_0/ood-index.json",
  "cotMode": "off",
  "riskGate": true,
  "taacRules": "gcc_and_global",
  "listenHost": "127.0.0.1",
  "listenPort": 4460
}
```

### 3. TypeScript & Python SDKs

```bash
# Install published SDKs directly:
npm install @j-tech-sa/decision @j-tech-sa/decision-llama @j-tech-sa/decision-taac
pip install j-decision

# Or run the repository quickstarts against live llama-server + Q4_0 artifacts:
node examples/ts-sdk-quickstart.ts \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/calibrator.json \
  --conformal benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/conformal.json \
  --ood-index benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/ood-index.json

J_DECISION_SERVER_URL=http://127.0.0.1:4460 \
  PYTHONPATH=sdks/python python3 examples/python-sdk-quickstart.py
```

---

## Packages, SDKs & Documentation

| Package / Artifact | Role | Runtime Dependencies | Live Registry / Release | Local Documentation |
| :--- | :--- | :---: | :--- | :--- |
| **`@j-tech-sa/decision`** | Calibration, Bonferroni LTT, LAC conformal, OOD ball tree, permissive non-copyleft provenance, `AbortSignal` checks | `0` | [npm `@j-tech-sa/decision`](https://www.npmjs.com/package/@j-tech-sa/decision) | [`packages/core/README.md`](packages/core/README.md) |
| **`@j-tech-sa/decision-llama`** | `llama.cpp`, `vLLM`, `Ollama`, Mode `0660` UDS transport, `createTieredDecisionCascade` (`4B -> 12B/32B`), `AbortSignal` | `0` | [npm `@j-tech-sa/decision-llama`](https://www.npmjs.com/package/@j-tech-sa/decision-llama) | [`packages/llama-cpp/README.md`](packages/llama-cpp/README.md) |
| **`@j-tech-sa/decision-taac`** | PDPL Art. 29 / ZATCA Tags `1..9` / NCA ECC-2:2024 / CIDR & UTC guards, RiskGate, hybrid `ed25519+ml-dsa-65` audit | `0` | [npm `@j-tech-sa/decision-taac`](https://www.npmjs.com/package/@j-tech-sa/decision-taac) | [`packages/taac/README.md`](packages/taac/README.md) |
| **`@j-tech-sa/decision-cli`** | `demo`, `probe`, `calibrate`, `serve`, `eval`, `verify`, `audit-verify` (`--mldsa65-pubkeys`), `validate-cal` CLI & daemon | Workspace only | [npm `@j-tech-sa/decision-cli`](https://www.npmjs.com/package/@j-tech-sa/decision-cli) | [`packages/cli/README.md`](packages/cli/README.md) |
| **`j-decision` (Python)** | Stdlib-only `JDecisionClient` & `AsyncJDecisionClient` (`asyncio` HTTP/UDS, Bearer, retries) | `0` | [PyPI `j-decision 1.1.0`](https://pypi.org/project/j-decision/1.1.0/) | [`sdks/python/README.md`](sdks/python/README.md) |
| **`llama-server-decisions`** | Prebuilt Linux `x86_64` (`cpu`, `vulkan`, `cuda` `sm_75..sm_120a`) `.tar.gz`, `.sha256`, `.sigstore.json` & SBOMs | Permissive `MIT` `llama.cpp` | [GitHub Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0) | [`cpp-patch/README.md`](cpp-patch/README.md) |

**Guides & Cards:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](docs/CALIBRATION-AND-TROUBLESHOOTING.md) · [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) · [`docs/BYO-MODELS.md`](docs/BYO-MODELS.md) · [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · [`docs/HF-MODEL-CARD.md`](docs/HF-MODEL-CARD.md) · [`cpp-patch/README.md`](cpp-patch/README.md) · [`training/README.md`](training/README.md) · [`examples/README.md`](examples/README.md)

---

## The J-Tech Ecosystem

Built and maintained in Riyadh, Saudi Arabia by **`J-Tech`** ([`starify.thej.sa`](https://starify.thej.sa/)) — **`4` `Apache-2.0` open-source foundations** forming an interlocking **Sense (`J-Sigma`) → Decide (`J-Decision`) → Act (`J-TaaC`)** spine unified inside Two-Door **`J-Airlock`**, alongside **`2` permanently private sovereign commercial flagships** (`J-Agent` and `J-Cyber`) at `$0.00` recurring external AI API rent and `0.0 B` default WAN egress. **`J-Decision` runs 100% standalone** with `0` third-party runtime dependencies and `0` mandatory dependency on `J-Sigma`, `J-Airlock`, `J-TaaC`, `J-Agent`, or `J-Cyber`. Protected marks per [`TRADEMARKS.md`](TRADEMARKS.md): **`J-Tech`**, **`J-Decision`**, **`J-TaaC`**, **`J-Sigma`**, **`J-Airlock`**, **`J-Agent`**, **`J-Star`**, and **`J-Cyber`**.

| Project | Role | License |
| :--- | :--- | :---: |
| **`J-Decision`** (`@j-tech-sa/decision*`, `j-decision`) | **Decide:** Calibrated single-pass BYO decision control plane, conformal/OOD abstention, and bilingual EN/AR compliance gates | `Apache-2.0` |
| [**`J-Sigma`**](https://github.com/J-Tech-sa/J-Sigma) (`@j-tech-sa/sigma`) | **Sense:** Single-event Sigma-to-OCSF `6`-dialect compiler and local SQLite/DuckDB/OpenSearch evaluators | `Apache-2.0` |
| [**`J-TaaC`**](https://github.com/J-Tech-sa/J-TaaC) (`@j-tech-sa/taac*`) | **Act:** Governed multi-surface tool contract engine (`1` `defineTool()` → REST/OpenAPI `3.1`, progressive MCP, strict-CSP UI, Mode `0660` UDS) | `Apache-2.0` |
| [**`J-Airlock`**](https://github.com/J-Tech-sa/J-Airlock) (`@j-tech-sa/airlock*`) | **Unify:** Two-Door bidirectional AI operations airlock composing `J-Sigma` + `J-Decision` + `J-TaaC` with reversible PII vault and `.jflight` post-quantum custody | `Apache-2.0` |
| **`J-Agent`** ([`starify.thej.sa`](https://starify.thej.sa/)) | Private sovereign engineering organism (`الكائن التقني`, powered by `J-Star`) | Commercial / Private |
| **`J-Cyber`** ([`starify.thej.sa`](https://starify.thej.sa/)) | Private standalone Blue/Purple/RoE-Red SecOps control plane | Commercial / Private |

---

## Security, Provenance & Compliance

- **Air-Gapped & Privacy-Preserving:** Default execution performs `0.0 B` external WAN requests and supports **Saudi PDPL Article 29** data-residency boundaries, salted SHA-256 shadow log hashing, and **NCA ECC-2:2024** operational controls.
- **Permissive Licensing (`Apache-2.0`):** Every TypeScript package and the Python SDK (`JDecisionClient` & `AsyncJDecisionClient`) require zero third-party runtime packages and ship complete [`LICENSE`](LICENSE) + [`NOTICE`](NOTICE) attributions.
- **Governance & Disclosures:** Report vulnerabilities via our private advisory flow in [`SECURITY.md`](SECURITY.md). Contributor standards, brand guidelines, and release notes live in [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`TRADEMARKS.md`](TRADEMARKS.md), and [`CHANGELOG.md`](CHANGELOG.md).
- **Origin & Website:** Built by [**`J-Tech`**](https://starify.thej.sa/) in Riyadh, Saudi Arabia — [`https://starify.thej.sa/`](https://starify.thej.sa/).
