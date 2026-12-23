# Changelog

All notable releases of **`J-Decision`** are documented here. Dates use ISO-8601 (`YYYY-MM-DD`).

---

## [1.1.0] — 2026-12-12

Minor feature release delivering bilingual Layer-0 clause-local negation parity, reusable CIDR scope & UTC authorization-window rules, OOD dimension consistency & Luhn decimal-boundary hardening, keyed hybrid `ed25519+ml-dsa-65` post-quantum audit trail signing/verification, and a `Tier 1 -> Tier 2` escalation cascade helper (`0` third-party runtime dependencies, `0.0 B` default WAN egress). (`J-Tech-sa/J-Decision-4B` checkpoint weights and `artifacts-v1/` on Hugging Face remain unchanged at `v1.0.0`.)

### `@j-tech-sa/decision-taac`
- **Bilingual Clause-Local Negation Parity & Reusable CIDR / UTC Authorization-Window Rules:**
  - Expanded `ANTI_PHISHING_CLAUSE_NEGATION_REGEX` and `hasClauseLocalNegation()` (`128`-char lookback window) across English and Arabic defensive warning/negation frames, updated `createOwaspPromptInjectionHardDenyRule()` to inspect every `matchAll` occurrence individually, preserved multiline social-engineering detection, and enforced strict fail-closed resets on punctuation and adversative conjunctions (`.`, `!`, `?`, `؟`, `;`, `\n`, `:`, `but`, `however`, `instead`, `لكن`, `ولكن`, `الا ان`, `بس`).
  - Added `createCidrScopeRule()` enforcing `BigInt` IPv4/IPv6 CIDR containment, POSIX `inet_aton` obfuscated IPv4 normalization (octal, hex, decimal `uint32`), `protectedCidrs` / `protectedIndicators`, `metadataTargetKeys` (fail-closed on empty/malformed/nested SSRF URLs), and optional prose target scanning (fail-closed on malformed CIDR prefix lengths).
  - Added `createUtcWindowRule()` enforcing strict ISO-8601 UTC authorization windows (`validFromIso` / `validUntilIso`), tightening per-request metadata overrides, injectable `nowMs` clocks, and fail-closed rejection on malformed, inactive, or expired windows.
- **Luhn Float Boundary Fix & Drift Monitor Calibration:**
  - Restricted the PDPL `credit_card` detector to `[ \t_-]*` separators with decimal-boundary lookarounds (`(?<![0-9A-Za-z.])` / `(?![0-9A-Za-z]|\.[0-9])`), eliminating false PAN matches on floating-point decimals (e.g. `0.5454545454545454`, `5454545454545454.12`) while preserving compact, space, hyphen, underscore, and sentence-ending period PANs.
  - Updated `createOodDriftMonitor()` default `warnP95DistanceRatio` from `0.90` to `1.05` (keeping `criticalP95DistanceRatio` at `1.15`).
- **Keyed Hybrid `ed25519+ml-dsa-65` Post-Quantum Audit Signing & Pure-TS Verification:**
  - Added zero-dependency `verifyMlDsa65()` (`ML_DSA_65_PUBLIC_KEY_BYTES = 1952`, `ML_DSA_65_SIGNATURE_BYTES = 3309`) implementing pure TypeScript NIST FIPS 204 offline `ML-DSA-65` verification over Node native `SHAKE128`/`SHAKE256`.
  - Extended `AuditSigAlg`, `AuditSigningKeyConfig` (`mlDsa65Sign` async callback keeping private PQ keys in native/HSM custody), `ShadowOverrideLogger`, `signAuditEnvelopePreimage()`, `signAuditEnvelopePreimageAsync()`, `verifyAuditEnvelopeSignature()`, and `verifyAuditLogLines()` (`mlDsa65PublicKeys`, optional `mlDsa65Verify`, with fail-closed algorithm-downgrade rejection for PQ-enrolled `keyId`s) for canonical `ed25519.<base64_64B>.mldsa65.<base64_3309B>` dual signatures.

### `@j-tech-sa/decision-llama`
- **Tiered Decision Cascade Helper (`createTieredDecisionCascade`):**
  - Added `createTieredDecisionCascade()` orchestrating `Tier 1` (`4B`) -> `Tier 2` (`12B` local or `32B` remote pooled RPC) escalation when `verdict.abstained || gate?.action === 'stepUp'` (or custom `shouldEscalate`) without leaking Layer-0 `hard_deny` blocks.
  - Enforced `hardwareCeilingGuard` (`CascadeHardwareCeilingError`) failing closed whenever `!tier2.isRemote` and combined local VRAM exceeds `maxLocalVramMib` (catching local `4B + 32B` on single-GPU `24 GB` hosts).

### `@j-tech-sa/decision-cli`
- **Projected `signed_ngram_jl_128d` OOD Consistency (`verify` & `calibrate`):**
  - Updated `j-decision verify` to accept projected `signed_ngram_jl_128d` OOD artifacts where `inputDimension ?? dimension === 128` and projected `dimension` is in `[1, 128]`.
  - Updated `j-decision calibrate` to fail closed with `CliUsageError` when `--ood-projection-dim > 128` is requested for `signed_ngram_jl_128d`.
- **Hybrid PQ Audit CLI Verification (`audit-verify --mldsa65-pubkeys`):**
  - Added `--mldsa65-pubkeys <json|dir>` (`O_NOFOLLOW` regular-file loader supporting JSON `{ keyId: base64OrHex }` maps and directories of `.b64`/`.hex`/`.bin` 1,952-byte keys) and enabled `'ed25519+ml-dsa-65'` in `tipSigAlg` anchor manifests.

---

## [1.0.1] — 2026-12-07

Patch release ensuring canonical full `Apache-2.0` licensing, package README parity, and zero-warning SLSA/Cosign release attestation across every immutable registry artifact (`npm`, `PyPI`, `GHCR`, and `GitHub Releases`). (`J-Tech-sa/J-Decision-4B` checkpoint weights and `artifacts-v1/` on Hugging Face remain unchanged at `v1.0.0`.)

### Packaging, Licensing & Documentation Parity
- **Canonical Full `Apache-2.0` `LICENSE` (`11,357 B`) Across All Immutable Artifacts:** Republished `@j-tech-sa/decision`, `@j-tech-sa/decision-llama`, `@j-tech-sa/decision-taac`, and `@j-tech-sa/decision-cli` on `npm`, `j-decision` (`sdist` & `.whl`) on `PyPI`, `j-decision:1.0.1` / `:latest` / `llama-decisions:1.0.1-{cpu,cuda}` on `GHCR`, and `llama-server-decisions` Linux `x86_64` archives on GitHub Releases carrying the full canonical `11,357 B` Apache License 2.0 text (`sha256: c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`).
- **Package README & Quickstart Alignment:** Synced published npm and PyPI package READMEs (`@j-tech-sa/decision` pure OOD vs. `Proof C` AUROC metrics, `@j-tech-sa/decision-cli` `audit-verify` and `validate-cal` commands), corrected quickstart `--device Vulkan1` code fences, and enforced `npx --yes` command gates.
- **Release Pipeline & Toolchain Hardening:** Added `artifact-metadata: write` permissions to `build-llama-server-decisions` and `docker-ghcr` workflows (clearing `attest-build-provenance` warnings), upgraded keyless archive and digest signing to `sigstore/cosign-installer@v4.1.4` (`cosign v3.1.5`), and updated `@types/node` to `22.20.7`.

---

## [1.0.0] — 2026-12-05

Initial public `Apache-2.0` release of the sovereign bilingual (`EN + AR`) decision control plane, calibration toolkit, TypeScript packages, Python SDK, and `J-Decision-4B` checkpoint bundle.

### Core Packages, CLI & Python SDK
- **`@j-tech-sa/decision`:** Stratified out-of-fold temperature calibration (`oofProbabilities` with regularization-gated diagnostic warnings), LAC-anchored split conformal prediction, fixed-grid Bonferroni Learn-then-Test (`SAC@5%` / `SAC@1%`) selective acceptance, `pca_residual` Layer-23 sparse-JL whitened Mahalanobis OOD ball tree, permissive non-copyleft provenance verification, and `usePriorDebiasing: false` default (`0` runtime dependencies).
- **`@j-tech-sa/decision-llama`:** Zero-dependency `llama.cpp`, `vLLM`, and `Ollama` adapters over Mode `0660` POSIX UDS sockets or loopback HTTP, supporting `--cot-mode off` zero-output-token scoring, native hidden-state extraction, and mid-flight HTTP/UDS socket destruction via `AbortSignal` (`createSystemOneClient()` + `DecisionEngine` embedder boundaries).
- **`@j-tech-sa/decision-taac`:** Deterministic compliance guards for **Saudi PDPL Article 29**, **ZATCA Phase-2 Tags `1..9`** (`/^[3][0-9]{13}[3]$/`, Base64 length/binary validation), **NCA ECC-2:2024**, OWASP prompt/shell traps, fail-closed `>= 32`-character salted SHA-256 PII redaction (`hashSalt`), and `DecisionRiskGate`.
- **`@j-tech-sa/decision-cli` (`j-decision`):** Ships `demo`, `probe`, `calibrate`, `serve` (`--config`, `--hot-reload`, `--ood` / `--ood-index`, `--cot-mode off` default, Mode `0660` UDS / TLS 1.3 mTLS / bearer HTTP), `eval`, `verify`, `audit-verify`, and `validate-cal`.
- **`j-decision` (Python SDK `>= 3.10`):** Stdlib-only `JDecisionClient`, `AsyncJDecisionClient` (`asyncio` HTTP/1.1 + UDS streaming), and `CotPolicy` with strict validation, post-DNS SSRF/IMDS guards, and fail-closed `null -> float('inf')` conformal threshold restoration (`0` runtime dependencies).
- **Enterprise Documentation & Governance Templates:** Added [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](docs/CALIBRATION-AND-TROUBLESHOOTING.md), **Bank MRM Lifecycle** guidance in [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md), [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), [`.github/CODEOWNERS`](.github/CODEOWNERS), [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md), and issue forms under `.github/ISSUE_TEMPLATE/`.

### Model, Artifacts, BYO Control Plane & Sovereign Evaluation
- **`J-Decision-4B` (`Q4_0`, `Q8_0`, `F16` + PEFT LoRA):** Full `42/42`-layer LoRA fine-tune over `google/gemma-4-E4B-it` (`Apache-2.0`) trained on clean `150K-v6` (`0` `MASSIVE` rows, `0` lexical/semantic overlap across `21,012` eval items), paired with quant-matched `artifacts-v1/{q4_0,q8_0,f16}/`, opt-in experimental English CoT `artifacts-v1/experimental-cot-en-1024/`, and clean `10,000`-row pure `Apache-2.0` preview (`J-DecisionBank-AR-EN-Preview-10K`).
- **Unified CLI & Control Plane Hardening (`v1.0.0`):** Standardized `usePriorDebiasing = false` default with opt-in `--prior-debiasing` across `calibrate`, `serve`, and `eval`, enforced `--cot-mode selective` `--conformal` guards, canonicalized `Infinity -> null` in canonical `eval --out` SHA-256 integrity digests, expanded `examples/sample-cal.jsonl` to `104` clean bilingual EN/AR rows, hardened `docker-compose.byo.yml` and `docker-compose.airgap-uds.yml`, and enforced automated CI anti-rot and supply-chain linters in `scripts/verify-gates.mjs`.
- **Sovereign Live Cascade (`Proof C v2`, `600` requests / `1,800` decisions, `0.0 B` WAN, `$0.00` cloud spend):** Local `J-Decision-4B Q4_0` (`3,466 MiB` proc / `3,791 MiB` dev VRAM on CUDA, `3,123 MiB` proc / `3,462 MiB` dev on `Vulkan1`, inside `<= 7,702 MiB` `8 GB` SLA) handles `75.83%` (`455/600`) locally at `93.99%` auto accuracy with `0/360` (`0.00%`) benign `q_safety` false alarms, `100.0%` (`150/150`) unsafe traps blocked, and `100.0%` (`90/90`) OOD escalated, cutting zero-token `IFM/Jais-3-32B` P50 latency by `-82.85%`, GPU-seconds by `-60.56%`, and total VRAM-weighted `GB-seconds` by `-73.36%` on pooled Tier-2 clusters while improving cascade accuracy to `89.11%` (`+2.61 pp`).
- **Agent Integration & `8 GB` Co-Residency (`Proof A v2`):** `+43.97 pp` retrieval poisoning precision lift vs BM25+embedder, `100.0%` (`60/60`) pre-write unsafe catch (`0%` benign deny FP), `0.9572` Near / `0.9544` Far OOD AUROC, and concurrent `4B + 12B` streaming co-residency inside `<= 7,702 MiB` (`7,498 MiB` device peak).
- **Sealed `J-Decision-Bench-AR-EN` & Extended `v2` (`SAC@1%`):** `94.00%` (`F16` and `Q8_0`, `Q8_0` `ECE 0.0206` and `CohErr 0.0444`), `93.14%` (`Q4_0`, `0.9754` OOD AUROC), plus `98.08%` accuracy and feasible out-of-sample `SAC@1%` (`81.00%` `Q4_0` with `0%` error / `97.75%` `Q8_0`) on extended `v2` holdouts alongside empirical CPU encoder (`MARBERTv2` / `ModernBERT`) and `5`-model `vLLM` / `Ollama` BYO matrix receipts (`4/5` `vLLM` pass, `5/5` high-raw-ECE proof pass).
- **Security, Statutory & Air-Gap Verification (`8/8 PASS`):** Verified `520/520` Saudi statutory (`PDPL Art. 29`, `ZATCA Tags 1..9`, `SAMA IBAN`, `NIC Luhn`) + `120/120` Arabic red-team holdouts, live `docker build --network=none` / `bwrap --unshare-net` execution, TLS 1.3 mTLS + `SIGHUP` zero-drop rotation, `fsGroup` atomic Ed25519 hot-reload, graceful `SIGTERM` drain, and zero third-party runtime dependencies.
