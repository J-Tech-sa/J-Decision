# J-Decision Architecture (`v1.1.0`)

**`J-Decision`** is a zero-runtime-dependency **Sovereign Decision Control Plane** (`Apache-2.0`) that wraps local `llama.cpp` (`llama-server-decisions`), `vLLM`, or `Ollama` backends into a mathematically calibrated, out-of-distribution-guarded, bilingual (`English + Arabic`) decision service with `0.0 B` default WAN egress.

---

## Contents

- [1. 4-Layer Decision Control Plane](#1-4-layer-decision-control-plane)
  - [Layer Breakdown](#layer-breakdown)
- [2. Sovereign IPC, Security & Zero-Dependency Invariants](#2-sovereign-ipc-security--zero-dependency-invariants)
- [3. Standalone Posture & J-Tech 4+2 Ecosystem](#3-standalone-posture--j-tech-42-ecosystem)
- [4. Related Documentation](#4-related-documentation)

---

## 1. 4-Layer Decision Control Plane

```mermaid
flowchart TD
    Req["Client Request (JDecisionClient / AsyncJDecisionClient / createSystemOneClient)"] --> IPC["Sovereign IPC Boundary (Mode 0660 UDS or Loopback HTTP + Bearer Auth)"]
    IPC --> L0["Layer 0: Deterministic Compliance & Injection Rules (PDPL Art. 29 / ZATCA Tags 1..9 / NCA ECC-2:2024)"]
    L0 -->|"Hard Violation (0 ms GPU)"| Deny["Fail-Closed Deny (DETERMINISTIC_RULE_BLOCK)"]
    L0 -->|Clean| S0{"Opt-In Stage-0 128D Pre-Router"}
    S0 -->|"Non-Guard Choice >= minConfidence"| PostOod["OOD Check (when embedding present)"]
    S0 -->|"Disabled / Guard Question / Low Confidence"| S1["Layer 1: System-1 Single-Pass Constrained Scoring (0 Output Tokens, GBNF / Radix-62)"]
    S1 --> L23["Layer 23 Hidden-State / Embedder OOD Ball Tree (Sparse JL + Whitened Mahalanobis)"]
    PostOod --> L23
    L23 -->|"distance > thresholdTau or Trap Sphere"| Abstain["Fail-Closed Step-Up (OOD_MANIFOLD_SHIFT / OOD_TRAP_SPHERE)"]
    L23 -->|"In-Domain (distance <= tau)"| Cal["Stratified 5-Fold OOF Temperature Calibration + LAC/RAPS Conformal + Bonferroni LTT"]
    Cal -->|"Singleton & >= singletonConfidenceThreshold"| Gate["DecisionRiskGate Policy Evaluation"]
    Cal -->|"Non-Singleton or Low Confidence"| CotCheck{"Opt-In System-2 CoT (--parallel 1 Pool)"}
    CotCheck -->|off| StepUp["Step-Up Escalation (CONFORMAL_AMBIGUITY / LOW_ALLOW_CONFIDENCE)"]
    CotCheck -->|"selective / always"| S2["System-2 Thought Trace + Re-Scored Conformal Gate"]
    S2 --> Gate
    Gate -->|"allow / stepUp / deny"| Out["Canonical SHA-256 Integrity-Verified TurnDecisionReceipt + Optional 0600 Salted Shadow Log"]
```

### Layer Breakdown

1. **Layer 0 — Deterministic Compliance & Authorization Rules (`@j-tech-sa/decision-taac`):**
   - Evaluates **Saudi PDPL Article 29** unmasked PII & cross-border transfer blocks, **ZATCA Phase-2 Tags `1..9`** (`/^[3][0-9]{13}[3]$/`) structural checks, **NCA ECC-2:2024** controls, OWASP prompt-injection / exfiltration signatures (with bilingual EN/AR clause-local negation parity and fail-closed clause resets), and reusable IPv4/IPv6 CIDR scope (`createCidrScopeRule`) & ISO-8601 UTC authorization-window (`createUtcWindowRule`) rules in `0 ms` GPU time before any model pass runs.
2. **Opt-In Stage-0 128D Pre-Router (`@j-tech-sa/decision`):**
   - Calibrated L2-regularized multinomial logistic classifier over `128D` local embeddings (`google/embeddinggemma-2` or caller-provided vectors).
   - Structurally blocked on `noul`/`boolean` safety questions, `*risk*` questions, and guard questions; whenever an OOD index and embedding are present, the OOD check still runs on Stage-0 hits.
3. **System-1 Single-Pass Classifier & Layer-23 OOD Manifold Guard (`@j-tech-sa/decision` + `@j-tech-sa/decision-llama`):**
   - Default `--cot-mode off` produces **`0` output tokens** by evaluating exact single-token candidate log-probabilities over constrained GBNF schemas (`K <= 62` single pass, `K = 63..255` two-pass `Radix-62` / generalized `radixBase`), optionally stabilized with cyclic permutation averaging and shared `contextPrefix` KV reuse via `POST /v1/decisions`.
   - Extracts penultimate Layer-23 hidden states (or sidecar embeddings on stock `vLLM` / `Ollama`), applies deterministic Kane-Nelson sparse JL / `pca_residual` projection + Ledoit-Wolf shrinkage whitening, and queries a `WhitenedMahalanobisBallTree` (`0.9701–0.9754` pure OOD AUROC on sealed `J-Decision-Bench-AR-EN`; `1.0000` on `Proof C` and extended holdout `v2`).
4. **Calibration, Split/Mondrian Conformal, Bonferroni LTT & Risk Gate:**
   - **Stratified Out-of-Fold Calibration:** Hierarchical `(global + language + question_type)` temperature scaling fitted on 5-fold out-of-fold probabilities (`usePriorDebiasing` defaults to `false`).
   - **Split / Mondrian Conformal Prediction:** Least Ambiguous Set-Valued Classifier (`LAC` default, or `RAPS`) plus Mondrian per-class coverage and ordinal score intervals.
   - **Bonferroni Learn-Then-Test (LTT):** Fixed `20`-point confidence grid (`|Lambda| = 20`) with Clopper-Pearson multiplicity correction (`delta / 20`), failing closed to `singletonConfidenceThreshold: null` (`Infinity` in memory) when sample size or accuracy cannot certify the target risk level.
   - **Opt-In System-2 CoT & Tiered Cascade (`createTieredDecisionCascade`):** Triggered via `--cot-mode selective` or `always` (`--cot-trigger conformal | confidence_threshold`); isolates thought reasoning onto dedicated `--parallel 1` backend pools and fails closed on `COT_HIT_CAP` (`cotHitCap === true`) or `COT_LATENCY_BUDGET_EXCEEDED`. For multi-tier `4B -> 12B/32B` escalation, `@j-tech-sa/decision-llama` provides `createTieredDecisionCascade()` escalating abstained or `stepUp` verdicts while never leaking Layer-0 `hard_deny` blocks into Tier 2 and enforcing `hardwareCeilingGuard` (`CascadeHardwareCeilingError`) against single-GPU VRAM over-allocation.
   - **Keyed Hybrid Post-Quantum Audit Trails (`ed25519+ml-dsa-65`):** `ShadowOverrideLogger` and `verifyAuditLogLines()` support HMAC-SHA256, Ed25519, and hybrid `ed25519+ml-dsa-65` envelopes verified offline via zero-dependency pure-TS NIST FIPS 204 `verifyMlDsa65()` (`j-decision audit-verify --mldsa65-pubkeys`) with fail-closed downgrade protection.

---

## 2. Sovereign IPC, Security & Zero-Dependency Invariants

- **Mode `0660` POSIX UDS & Loopback Isolation:** `j-decision serve` binds either `--listen-socket` (`0660` UDS) or `--listen-host 127.0.0.1` by default. Outbound adapters (`LlamaUdsHttpClient`, `createSystemOneClient`, Python `JDecisionClient`, and Python `AsyncJDecisionClient`) reject WAN targets, wildcard `0.0.0.0`/`::`, link-local metadata (`169.254.0.0/16`, `fe80::/10`), AWS IPv6 IMDS (`fd00:ec2::/32`), IPv6 `%zone` identifiers, and URL credentials (`@`), re-validating every resolved address post-DNS to prevent rebinding.
- **Mid-Flight `AbortSignal` Socket Destruction:** TypeScript callers (`createSystemOneClient({ baseUrl, signal })`, `client.evaluate(req, { signal })`, `engine.evaluate(req, { signal })`, and `Stage0Embedder.embed(text, { signal })`) wire `AbortSignal` listeners directly to `req.destroy(abortError)` and `res.destroy(abortError)` on active HTTP/UDS sockets, check `signal?.aborted` immediately around async embedder boundaries, and remove abort listeners in `finally` paths with zero listener leaks.
- **Zero Third-Party Runtime Dependencies:** All four npm packages (`@j-tech-sa/decision`, `@j-tech-sa/decision-llama`, `@j-tech-sa/decision-taac`, `@j-tech-sa/decision-cli` workspace-only) and Python `j-decision` (`JDecisionClient` + `AsyncJDecisionClient` built strictly on stdlib `asyncio`, `http.client`, `socket`, `ssl`, `json`) declare `0` third-party runtime dependencies, verified in CI by [`scripts/verify-gates.mjs`](../scripts/verify-gates.mjs).
- **Permissive Non-Copyleft License Provenance:** Fails closed (`ERR_PROVENANCE_REJECTED`) on pickle payloads, malformed/oversized GGUF headers, copyleft licenses, and restricted architectures before loading local weights.

---

## 3. Standalone Posture & J-Tech 4+2 Ecosystem

**`J-Decision` runs 100% standalone** with `0` third-party runtime dependencies and `0` mandatory dependency on `J-Sigma`, `J-Airlock`, `J-TaaC`, `J-Agent`, or `J-Cyber`. `@j-tech-sa/decision-taac` is an independent zero-dependency compliance and `RiskGate` package whose name reflects optional compatibility with `J-TaaC`, not a runtime requirement on `@j-tech-sa/taac`.

Within the **`J-Tech`** portfolio ([`starify.thej.sa`](https://starify.thej.sa/)), `J-Decision` serves as the **Decide** foundation across **`4` `Apache-2.0` open-source foundations** — **Sense ([`J-Sigma`](https://github.com/J-Tech-sa/J-Sigma)) → Decide (`J-Decision`) → Act ([`J-TaaC`](https://github.com/J-Tech-sa/J-TaaC))**, unified inside Two-Door **[`J-Airlock`](https://github.com/J-Tech-sa/J-Airlock)** — alongside **`2` permanently private sovereign commercial flagships** (`J-Agent`, powered by `J-Star`, and `J-Cyber`).

---

## 4. Related Documentation

- **Production Deployment & Bank MRM Lifecycle:** [`docs/DEPLOYMENT.md`](DEPLOYMENT.md)
- **Calibration Math & Troubleshooting:** [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](CALIBRATION-AND-TROUBLESHOOTING.md)
- **Bring-Your-Own Model Integration (`vLLM` / `Ollama` / `llama.cpp`):** [`docs/BYO-MODELS.md`](BYO-MODELS.md)
- **Benchmarks & Contamination Disclosures:** [`docs/BENCHMARKS.md`](BENCHMARKS.md)
- **Security Policy & Invariants:** [`SECURITY.md`](../SECURITY.md)
