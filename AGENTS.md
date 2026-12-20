# AGENTS.md — Engineering Standards & AI Agent Guide for `J-Decision`

> **Maintainer:** `J-Tech` Systems Architecture Board (Saudi Arabia)  
> **Project:** **`J-Decision`** (*Sovereign Calibrated Decision Control Plane & Bilingual EN/AR Risk Gate*)  
> **Primary Documentation:** [`README.md`](./README.md) · [`CONTRIBUTING.md`](./CONTRIBUTING.md) · [`SECURITY.md`](./SECURITY.md) · [`TRADEMARKS.md`](./TRADEMARKS.md) · [`CHANGELOG.md`](./CHANGELOG.md)

Every external developer and AI coding agent (including **Gemini / Antigravity, Claude Code, Cursor, Codex, Windsurf, Copilot, and `J-Agent`**) working in this repository MUST read [`README.md`](./README.md), [`CONTRIBUTING.md`](./CONTRIBUTING.md), [`SECURITY.md`](./SECURITY.md), and [`TRADEMARKS.md`](./TRADEMARKS.md) before proposing changes or writing code, and MUST follow the **Quick Reference**, **Quickstart Flows**, **Sequential Verification Commands**, and **Engineering Rules** below.

---

## 1. Quick Reference & Package / Directory Map

| Component / Path | Package / Artifact | Runtime Deps | Purpose & Scope |
| :--- | :--- | :---: | :--- |
| [`packages/core`](./packages/core) | **`@j-tech-sa/decision`** | `0` | Core engine ([`README`](./packages/core/README.md)): single-pass System-1 constrained scoring (`0` output tokens by default), 5-fold out-of-fold stratified temperature calibration (`fitStratifiedTemperatureCalibrator`), Split/Mondrian Conformal prediction (`LAC`/`RAPS` via `fitSplitConformalQuantiles`), fixed-grid Bonferroni Learn-then-Test (`fitSelectiveThresholdForMaxError`), Layer-23 `pca_residual` Whitened Mahalanobis OOD ball tree (`WhitenedMahalanobisBallTree`, `fitWhitenedOodIndex`), opt-in System-2 CoT, and offline GGUF header & permissive non-PRC license provenance verification (`inspectGgufHeaderBuffer`, `verifyModelProvenance`). |
| [`packages/llama-cpp`](./packages/llama-cpp) | **`@j-tech-sa/decision-llama`** | `0` third-party | Local runtime adapters ([`README`](./packages/llama-cpp/README.md)): `llama.cpp` (`createLlamaServerBackend`), `vLLM` (`createVllmBackend`), and `Ollama` (`createOllamaBackend`), Mode `0660` POSIX UDS / loopback HTTP `/v1/systemone` server (`createSystemOneServer`, `createSystemOneClient`), `/v1/decisions` native batching (`NativeDecisionsClient`), tiered escalation (`createTieredDecisionCascade` with fail-closed `hardwareCeilingGuard`), and mid-flight `AbortSignal` socket teardown. |
| [`packages/taac`](./packages/taac) | **`@j-tech-sa/decision-taac`** | `0` third-party | Fail-closed policy & compliance primitives ([`README`](./packages/taac/README.md)): `createDecisionRiskGate`, deterministic Layer-0 compliance rule packs (`createComplianceRulePack` covering Saudi PDPL Article 29, structural ZATCA Phase-2 Tags `1..9` `/^[3][0-9]{13}[3]$/`, NCA ECC-2:2024, and OWASP guards), reusable CIDR scope & UTC window rules (`createCidrScopeRule`, `createUtcWindowRule`), salted/keyed `ShadowOverrideLogger`, and offline pure-TypeScript NIST FIPS 204 post-quantum verification (`verifyMlDsa65`). |
| [`packages/cli`](./packages/cli) | **`@j-tech-sa/decision-cli`** | Workspace-only | Ships the `j-decision` CLI binary ([`README`](./packages/cli/README.md)) supporting `demo`, `probe`, `calibrate`, `serve`, `eval`, `verify`, `audit-verify`, and `validate-cal`. |
| [`sdks/python/`](./sdks/python) | **`j-decision`** | `0` (stdlib) | Zero-dependency Python `>= 3.10` SDK ([`README`](./sdks/python/README.md), [`pyproject.toml`](./sdks/python/pyproject.toml)) providing sync `JDecisionClient` and `asyncio` `AsyncJDecisionClient` over Mode `0660` UDS or loopback HTTP with post-DNS SSRF protection and `null -> float('inf')` conformal threshold restoration. |
| [`cpp-patch/`](./cpp-patch) | `llama-server-decisions` patch | — | [`0001-server-add-v1-decisions-tree-batch.patch`](./cpp-patch/0001-server-add-v1-decisions-tree-batch.patch) and [`v1-decisions-openapi.json`](./cpp-patch/v1-decisions-openapi.json) targeting pinned permissive upstream `llama.cpp` commit `08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d` (`b12921`) for single-pass tree-attention `POST /v1/decisions` scoring and Layer-23 hidden-state extraction ([`cpp-patch/README.md`](./cpp-patch/README.md)). |
| [`examples/`](./examples) | Quickstart & policy samples | — | Runnable offline/local examples ([`README`](./examples/README.md)): [`ts-sdk-quickstart.ts`](./examples/ts-sdk-quickstart.ts), [`python-sdk-quickstart.py`](./examples/python-sdk-quickstart.py), [`saudi-pdpl-zatca-riskgate.ts`](./examples/saudi-pdpl-zatca-riskgate.ts), [`cli-byo-workflow.sh`](./examples/cli-byo-workflow.sh), and synthetic bilingual [`sample-cal.jsonl`](./examples/sample-cal.jsonl) (`104` rows). |
| [`training/`](./training) | Offline RLCD & calibration | — | Offline open-weight RLCD/LoRA training pipeline, permissive corpus ingestion, lexical/semantic contamination firewall (`decisionbank_firewall.py`), OOD index & calibrator fitting, and Python suite under [`training/tests/`](./training/tests) ([`training/README.md`](./training/README.md)). |
| [`benchmarks/`](./benchmarks) | Immutable evaluation suites | — | SHA-256-locked bilingual decision and holdout benchmarks (`LOCKFILE.sha256` and `HOLDOUT-LOCKFILE*.sha256`), sovereign cascade/co-residency evaluations, and canonical SHA-256 integrity-verified result receipts ([`j-decision-bench-ar-en`](./benchmarks/j-decision-bench-ar-en/README.md) · [`market-eval`](./benchmarks/market-eval/README.md)). |

**Architecture, Deployment & Model Guides:** [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) · [`docs/BYO-MODELS.md`](./docs/BYO-MODELS.md) · [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](./docs/CALIBRATION-AND-TROUBLESHOOTING.md) · [`docs/DEPLOYMENT.md`](./docs/DEPLOYMENT.md) · [`docs/BENCHMARKS.md`](./docs/BENCHMARKS.md) · [`docs/HF-MODEL-CARD.md`](./docs/HF-MODEL-CARD.md) · [`docker-compose.byo.yml`](./docker-compose.byo.yml) · [`docker-compose.airgap-uds.yml`](./docker-compose.airgap-uds.yml)

---

## 2. Quickstart & Offline Demo Flows

Requires **Node.js `>= 22.18.0`** (`pnpm >= 9.0.0`) and **Python `>= 3.10`** for the Python SDK and training tests. No GPU, model weights, or network egress are needed for the built-in offline previews:

```bash
# 1. Instant zero-GPU CLI preview (calibrated decisions, PDPL Art. 29 / ZATCA Tags 1..9, OOD guard)
npx --yes @j-tech-sa/decision-cli demo --json

# 2. Run the same CLI demo from a local workspace build
pnpm build
node packages/cli/dist/bin.js demo --json

# 3. Run the TypeScript SDK offline mock and Saudi PDPL / ZATCA RiskGate examples
node examples/ts-sdk-quickstart.ts --mock
node examples/saudi-pdpl-zatca-riskgate.ts
```

- **Local BYO & Audit Workflows:** See [`examples/cli-byo-workflow.sh`](./examples/cli-byo-workflow.sh) and [`docs/BYO-MODELS.md`](./docs/BYO-MODELS.md) for `probe -> calibrate -> serve` flows, [`docs/CALIBRATION-AND-TROUBLESHOOTING.md`](./docs/CALIBRATION-AND-TROUBLESHOOTING.md) for Bonferroni LTT sample sizing and `--device Vulkan1` / `--parallel 1` CoT pool isolation, and [`packages/cli/README.md`](./packages/cli/README.md) for offline `validate-cal`, `verify`, and `audit-verify` (`--mldsa65-pubkeys`) invocations.
- **Python Client Quickstart:** Run [`examples/python-sdk-quickstart.py`](./examples/python-sdk-quickstart.py) against a local `j-decision serve` endpoint (Mode `0660` UDS or `http://127.0.0.1:4460`); see [`sdks/python/README.md`](./sdks/python/README.md).

---

## 3. Sequential Verification Commands

Run the workspace verification sequence from the repository root in the order listed below (no parallel workspace builds that race `dist/`):

| Order | Command | Scope | Pass Requirement |
| :---: | :--- | :--- | :--- |
| `1` | `pnpm install --frozen-lockfile --ignore-scripts` | Deterministic isolated workspace dependency install (`sha512-` lockfile check) | `exit 0` |
| `2` | `pnpm build` | Build all `4` TypeScript packages (`@j-tech-sa/decision*`, `dist/`, `0` `.map` files) | `exit 0` |
| `3` | `pnpm typecheck` | Build and run strict TypeScript typechecking across all workspaces | `exit 0` |
| `4` | `J_DECISION_SKIP_LIVE_SMOKE=1 pnpm test` | Build + all Node unit/integration tests (`packages/*`, `benchmarks/`, `scripts/`) | `exit 0` (`0` failures) |
| `5` | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s sdks/python/tests -v` | Stdlib-only Python `JDecisionClient` & `AsyncJDecisionClient` test suites | `exit 0` (`0` failures) |
| `6` | `PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s training/tests -v` | Offline RLCD training, calibration, OOD & firewall Python unit tests | `exit 0` (`0` failures) |
| `7` | `pnpm verify:gates` | Permissive licensing, supply-chain lockfile, non-PRC origin, CLI flags, Markdown/JSON & sealed integrity checks | `exit 0` (`PASS`, `0` violations) |
| `8` | `pnpm pack:release` | Deterministically emit & audit `dist/`-only `.tgz` archives into `.tarballs/` | `4 / 4` clean `.tgz` (`0` `.map`, `0` leaks) |
| `9` | `pnpm bench:ledger --verify-only` | Verify sealed `LOCKFILE.sha256` & canonical SHA-256 benchmark ledger integrity | `exit 0` (`PASS`) |

---

## 4. Public Engineering Rules

1. **Fail-Closed Probability Extraction (Zero Fabrication):**
   - Never fabricate, estimate, or substitute fallback probability floors when an inference backend (`llama.cpp`, `vLLM`, or `Ollama`) omits or truncates token probabilities; fail closed with `ERR_MISSING_TOKEN_PROBS` (`MissingTokenProbsError`).
   - Fail closed to `"singletonConfidenceThreshold": null` (`Infinity` in memory) whenever calibration splits fall below Bonferroni LTT zero-error sample requirements or exceed risk bounds.
   - Keep `usePriorDebiasing` disabled (`false`) by default unless explicitly opted in; default inference to `--cot-mode off` (`0` output tokens); isolate opt-in System-2 CoT backends at `--parallel 1`; and fit CoT calibration/conformal artifacts exclusively on completed (`!cotHitCap`) traces.

2. **Zero External Runtime Dependencies & Permissive Non-PRC Supply Chain:**
   - [`packages/core/package.json`](./packages/core/package.json) MUST keep `0` runtime dependencies; [`packages/llama-cpp/package.json`](./packages/llama-cpp/package.json), [`packages/taac/package.json`](./packages/taac/package.json), and [`packages/cli/package.json`](./packages/cli/package.json) MUST keep `0` third-party runtime dependencies (workspace `@j-tech-sa/decision*` only); and [`sdks/python/pyproject.toml`](./sdks/python/pyproject.toml) MUST keep `dependencies = []` (Python `>= 3.10` stdlib only).
   - Every publishable `@j-tech-sa/*` package MUST declare `"license": "Apache-2.0"`, and all workspace build/dev dependencies in `package.json` and [`pnpm-lock.yaml`](./pnpm-lock.yaml) MUST resolve from `https://registry.npmjs.org/` with `sha512-` digests and carry an approved permissive license (`MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `0BSD`, `BlueOak-1.0.0`, `CC0-1.0`, or `Unlicense`). Copyleft licenses (`GPL`, `AGPL`, `LGPL`, `SSPL`, `MPL`, `BUSL`, etc.), PRC-origin packages/registries/models, and external telemetry SDKs are strictly forbidden.
   - Preserve `nodeLinker: isolated` and `blockExoticSubdeps: true` in [`pnpm-workspace.yaml`](./pnpm-workspace.yaml), and preserve fail-closed offline GGUF header and permissive non-PRC license provenance verification (`inspectGgufHeaderBuffer`, `verifyModelProvenance`, `verifyModelFileProvenance`).

3. **Offline Residency (`0.0 B` Default WAN Egress) & Synthetic Compliance Fixtures:**
   - Keep `0.0 B` external WAN egress by default across TypeScript and Python clients and daemons: bind `j-decision serve` via Mode `0660` POSIX UDS (`--listen-socket`) or loopback HTTP (`--listen-host 127.0.0.1`), enforce post-DNS SSRF/IMDS guards (`validateLocalHost`, `validate_local_host`, `ERR_WAN_EGRESS_FORBIDDEN`), and preserve `AbortSignal` mid-flight socket teardown.
   - Keep `100%` synthetic fixtures across all tests and examples aligned with **Saudi PDPL Article 29**, **ZATCA Phase-2 Tags `1..9`** (`/^[3][0-9]{13}[3]$/`), and **NCA ECC-2:2024** (`0` `.env` files, private keys, credentials, or real personal identifiers committed).
   - Use **"canonical SHA-256 integrity verification"** wording strictly for unkeyed SHA-256 digests (`artifactSha256`, `reportSha256`, `receiptSha256`, `LOCKFILE.sha256`); reserve **"signed"** exclusively for keyed `Ed25519`, `HMAC-SHA256`, hybrid `ed25519+ml-dsa-65` (`verifyMlDsa65`), or `Cosign` signatures.

4. **Immutable Sealed Benchmark Datasets:**
   - Never modify, overwrite, or train on sealed evaluation datasets protected by [`benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256`](./benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256) or `HOLDOUT-LOCKFILE.sha256` / `HOLDOUT-LOCKFILE-v2.sha256` under [`benchmarks/`](./benchmarks).
   - Keep benchmark suites isolated (never reach into `packages/*/node_modules/`) and verify every train/eval boundary against `training/decisionbank_firewall.py`.

5. **Latin 8-Mark Brand Naming, Clean Packaging & Documentation / UI Hygiene:**
   - Per [`TRADEMARKS.md`](./TRADEMARKS.md) and [`NOTICE`](./NOTICE), always write **`J-Tech`**, **`J-Decision`**, **`J-TaaC`**, **`J-Sigma`**, **`J-Airlock`**, **`J-Agent`**, **`J-Star`**, and **`J-Cyber`** in **English Latin letters** across code, package metadata, documentation, receipts, and logs (`0` Arabic phonetic brand spellings, `0` unapproved `@j-tech-sa/*` derivative branding).
   - Preserve exact `"files"` allowlists (`["dist", "README.md", "LICENSE", "NOTICE"]`) across all `4` publishable TypeScript packages; keep `0` `.map` sourcemaps, `0` `src/` or `test/` directories, `0` `.env` files, and `0` `AGENTS.md` files inside packed `.tgz` release tarballs.
   - Keep documentation and any UI artifacts free of external badge/font CDNs (use local [`brand/assets/`](./brand/assets) assets), keyboard-shortcut HTML tags, global key listeners, machine-local paths, and broken relative links, and keep every fenced `json` code block strictly valid `JSON.parse`-clean JSON (use `jsonl` fences for JSONL lines).
