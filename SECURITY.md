# Security Policy

> **Authority:** `J-Tech` Systems Architecture Board (Saudi Arabia)

`J-Decision` treats local data residency, model provenance, cryptographic receipt integrity, and fail-closed uncertainty abstention as strict runtime invariants.

---

## Supported Versions

| Version | Security Support | Release State |
| :--- | :--- | :--- |
| **`1.1.x`** (`1.1.0` current) | Active security maintenance | Current release (`J-Decision-4B` default + Universal BYO Control Plane) |
| **`1.0.x`** (`1.0.1`) | Upgrade recommended | Maintenance; upgrade to `1.1.0` for hybrid PQ audit verification & CIDR/UTC guards |

---

## Private Vulnerability Reporting (`0` Pre-Patch Public Disclosure)

**Do NOT open public GitHub issues, pull requests, or forum posts for suspected security vulnerabilities before a coordinated patch is released.**

Report suspected vulnerabilities privately using one of the following channels:
1. **GitHub Security Advisories:** Submit a private report at `https://github.com/J-Tech-sa/J-Decision/security/advisories/new`.
2. **Direct Security Contact:** Email `security@j-tech.sa` with subject prefix `[SECURITY][J-Decision]`.

**Response SLA:** We acknowledge private vulnerability reports within **48 hours** and provide initial triage and severity assessment within **5 business days**.

### What to Include (Synthetic Data Only)
- Affected package(s) (`@j-tech-sa/decision`, `@j-tech-sa/decision-llama`, `@j-tech-sa/decision-taac`, `@j-tech-sa/decision-cli`, `sdks/python/j_decision/`) and version.
- Minimal deterministic reproduction steps or test case using **100% synthetic data (`0` real citizen National IDs, Iqamas, IBANs, ZATCA TINs, phone numbers, card numbers, or production credentials)**.
- Expected fail-closed behavior vs. observed behavior, plus impact assessment (provenance bypass, probability fabrication, WAN egress/SSRF bypass, OOD bypass, or PDPL residency exposure).

---

## Core Security & Sovereignty Invariants

1. **Saudi PDPL Article 29 Data Residency (`0.0 B` Default WAN Egress & Post-DNS SSRF Defense):**
   - `J-Decision` enforces cross-border transfer restriction and local PII residency on owner-controlled CPU/GPU infrastructure (`PDPL Article 29`). Deterministic `@j-tech-sa/decision-taac` rule packs and logging primitives are technical guardrails supporting compliance programs and do **not** constitute legal certification; ZATCA Phase-2 checks validate structural Tags `1..9` and formats rather than cryptographic ECDSA signatures.
   - `@j-tech-sa/decision-llama` separates outbound egress validation (`validateLocalHost` — permitting Mode `0660` UDS or loopback by default, or RFC1918 / IPv6 ULA `fc00::/7` / `.local` mDNS / `host.docker.internal` / Docker Compose hostnames only when `--allow-lan` is explicitly passed, re-validating every DNS-resolved IP post-lookup to block DNS rebinding, and unconditionally rejecting AWS EC2 IPv6 IMDS `fd00:ec2::/32`, unspecified addresses, and IPv4 link-local cloud metadata `169.254.0.0/16`) from inbound bind validation (`validateBindHost`, permitting `0.0.0.0` / `::` only behind `--allow-container-bind` or `--allow-lan`). Public WAN targets fail closed with `ERR_WAN_EGRESS_FORBIDDEN`.
   - `sdks/python/j_decision/` `validate_local_host` restricts optional `allow_lan=True` strictly to RFC1918 IPv4, non-IMDS IPv6 ULA, `.local` mDNS, `host.docker.internal`, and Compose service hostnames pinned post-DNS via `getaddrinfo`, explicitly rejecting unspecified (`0.0.0.0`, `::`), IPv6 IMDS (`fd00:ec2::/32`), and link-local cloud metadata (`169.254.169.254`).
   - Inbound and upstream Bearer API keys are supplied strictly via environment variable references (`--listen-api-key-env`, `--api-key-env`, `--embedder-api-key-env`, verified via constant-time `timingSafeEqual`), hop-by-hop/framing header smuggling and C0/DEL control chars are rejected in both TS and Python, and `LlamaDecisionSupervisor` spawns child `llama-server` processes with `--offline`, `LLAMA_ARG_OFFLINE=1`, and a strict environment variable allowlist (`PATH`, `HOME`, `TMPDIR`, `LANG`, `TZ`, `XDG_RUNTIME_DIR`, `LC_*`, safe `GGML_*` excluding `*PATH|DIR|LIB|PRELOAD|PLUGIN|BACKEND`, `CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, `CUDA_CACHE_DISABLE`, `CUDA_CACHE_PATH`, `CUDA_CACHE_MAXSIZE`, `CUDA_LAUNCH_BLOCKING`, `CUDA_MODULE_LOADING`, `VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE`, `ROCR_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, `HSA_OVERRIDE_GFX_VERSION`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, with `LD_LIBRARY_PATH` derived strictly from validated non-symlink, non-world-writable binary/sibling `lib/` directories).
   - `@j-tech-sa/decision-taac`'s `ShadowOverrideLogger` masks or rejects all `9` natural-person Saudi PDPL Article 29 PII categories (`NATURAL_PERSON_PDPL_CATEGORIES`) over the full pre-truncated context before storing bounded snippets — in exact precedence order: SAMA ISO-13616 Mod-97-10 `saudi_iban` (`^SA\d{4}[0-9A-Z]{18}$`, supporting Arabic `س أ` & `٠-٩`), `email`, decimal-boundary-safe Luhn `credit_card` (excluding floating-point decimals while preserving sentence-ending periods), `phone`, Saudi NIC 10-digit Luhn `national_id` (with Hijri `13xx`/`14xx`/`15xx` & Commercial Registration/epoch exclusions), Saudi NIC 10-digit Luhn `iqama`, and the context-anchored categories `border_number`, `passport`, and `short_national_address` — while keeping corporate `zatca_tin` (`/^[3][0-9]{13}[3]$/`) as an opt-in non-PII masking category (`includeCorporateTin: true`) and ZATCA Phase-2 TLV Tag 2 structural pre-check validator (B2B Tags `1..8` / B2C Tags `1..9`, non-ECDSA, non-Fatoora certification). It requires a keyed HMAC-SHA256 `hashSalt` (`--shadow-hash-salt-env` or explicit non-prod `--allow-unsalted-shadow-log`) in `'redact'` mode, opens log files fail-closed with `O_NOFOLLOW` and `0o600` permission checks (`fh.datasync()`), supports keyed `hmac-sha256`, `ed25519`, and hybrid `ed25519+ml-dsa-65` (pure-TS NIST FIPS 204 offline verification with fail-closed downgrade rejection via `verifyAuditLogLines()` and `j-decision audit-verify --mldsa65-pubkeys`), and preserves `pii_ref:<16hex>` / `pii_hash:<16hex>` tokens.
   - Reusable Layer-0 authorization guards `createCidrScopeRule()` (`BigInt` IPv4/IPv6 CIDR containment, POSIX `inet_aton` octal/hex/uint32 IPv4 normalization, protected CIDR/indicator blocks, and fail-closed metadata/nested-URL inspection) and `createUtcWindowRule()` (strict ISO-8601 UTC window enforcement with tightening-only metadata overrides) fail closed before model execution.
2. **Zero Synthetic Probability Fabrication (`ERR_MISSING_TOKEN_PROBS`):**
   - Never fabricates fallback probabilities or dummy logprob floors when server probability metadata is missing or truncated; fails closed instead across `llama.cpp`, `vLLM`, and `Ollama`.
3. **Fail-Closed Model Provenance & Permissive Non-Copyleft License Gate:**
   - `inspectGgufHeaderBuffer` and `verifyModelProvenance` reject pickle payloads (`ERR_PICKLE_FORBIDDEN`), truncated/duplicate-KV/invalid GGUF headers, copyleft or compound non-permissive SPDX expressions (`ERR_LICENSE_FORBIDDEN`), legacy `Gemma 1/2/3` / `Ministral-2410` / `Codestral` (`ERR_LEGACY_NON_APACHE_GEMMA`, `ERR_LEGACY_NON_APACHE_MISTRAL`), and restricted-origin / PRC-lineage architectures (`ERR_PRC_ARCHITECTURE_BLOCKED`, `ERR_PRC_LINEAGE_BLOCKED`) with NFKC/confusable normalization — throwing `DecisionValidationError` (`ERR_PROVENANCE_REJECTED`) with `{ throwOnReject: true }` across GGUF inspection, Stage-0/OOD embedders, `llama.cpp`, `vLLM`, and `Ollama`.
   - `--allow-unverified-local` is strictly restricted to `ERR_UNKNOWN_UNLICENSED_MODEL` on non-PRC, non-forbidden models (`isAllowUnverifiedLocalEligible`), and stamps exact `provenanceAttestation` (`verified_gate_j | string_only_allowlist | self_attested_spdx | unverified_local_override`) + `resolvedLicense` into every `TurnDecisionReceipt`.
4. **OOD Feature-Source Binding, Server CoT Ceilings & Fail-Closed Abstention:**
   - Serialized Mahalanobis OOD indices stamp exact `featureSource` and `dimension`, fail closed (`ERR_OOD_FEATURE_SOURCE_MISMATCH`) on mismatch, and run on Stage-0 pre-router hits whenever an embedding is present.
   - Server `cotPolicy` ceilings fail closed (`allowClientCotOverride !== true`), locking `cotTrigger` and `brevityProfile` against client loosening.
   - High-risk gating in `@j-tech-sa/decision-taac` refuses `'allow'` whenever `ood.abstained` is `true`, the conformal prediction set is non-singleton, confidence falls below `minAllowConfidence` (`0.85` default, configurable via `--min-allow-confidence`) or Clopper-Pearson `singletonConfidenceThreshold`, `COHERENCE_CONFLICT` occurs on guards/risk questions, `COT_HIT_CAP` (`cotHitCap === true`) occurs, or `COT_LATENCY_BUDGET_EXCEEDED` trips — routing `CONFORMAL_AMBIGUITY` and `LOW_ALLOW_CONFIDENCE` to `recommendedEscalation: 'system2_cot'` pre-CoT (`outputTokens === 0`) and fail-closed `'human_in_the_loop'` post-CoT (as well as on OOD, trap, and guard escalations).
5. **Permissive Supply-Chain Hygiene:**
   - Enforces `nodeLinker: isolated`, `blockExoticSubdeps: true`, zero external runtime dependencies (`[ZERO-RUNTIME-DEPS]`) across all `4` publishable `@j-tech-sa/decision*` TS packages and `sdks/python/pyproject.toml` (`dependencies = []`), and `sha512-` lockfile verification via `pnpm verify:gates`.
