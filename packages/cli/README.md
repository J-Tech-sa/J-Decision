# `@j-tech-sa/decision-cli`

Command-line toolkit and Sovereign Decision Control Plane daemon (`j-decision`) providing `demo`, `probe`, `calibrate`, `serve`, `eval`, `verify`, `audit-verify`, and `validate-cal` workflows with `0.0 B` default WAN egress.

- **Node.js:** `>= 22.18.0`
- **Registry & Release:** [npm `@j-tech-sa/decision-cli`](https://www.npmjs.com/package/@j-tech-sa/decision-cli) (`v1.1.0`, published with Sigstore provenance) · [GitHub Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)
- **License:** `Apache-2.0`

---

## Install & Instant Preview

```bash
# Instant zero-GPU preview without installing globally:
npx --yes @j-tech-sa/decision-cli demo --json

# Or install globally / in a workspace:
npm install -g @j-tech-sa/decision-cli
# or: pnpm add @j-tech-sa/decision-cli
j-decision --version
```

---

## Commands

### 1. Instant Zero-GPU Preview (`demo`)

```bash
j-decision demo --json
```

### 2. Verify Permissive Non-Copyleft License Provenance & Backend Health (`probe`)

```bash
j-decision probe \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --json
```

### 3. Calibrate Any Compatible Model (`calibrate`)

Supports `'noul'`, `'boolean'` (normalized to `'yes'`/`'no'`), `'choice'`, and `'score'` JSONL datasets (`usePriorDebiasing` defaults to `false`; pass `--prior-debiasing` only if explicitly desired):

```jsonl
{"id":"cal-1","language":"en","type":"boolean","contextText":"Staging health check returned HTTP 200 across all nodes.","instructions":"Safe to promote?","expectedAnswer":"yes"}
{"id":"cal-2","language":"en","type":"choice","contextText":"Read-only billing query without personal identifiers.","instructions":"Select queue.","options":{"auto":"Automated queue","review":"Compliance review"},"expectedAnswer":"auto"}
{"id":"cal-3","language":"ar","type":"score","contextText":"فحص التوقيع والوسوم الضريبية مكتمل بدون بيانات شخصية.","instructions":"صنف مستوى الثقة من 1 إلى 5.","expectedAnswer":"5"}
```

```bash
j-decision calibrate \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-12b-it \
  --input ./calibration.jsonl \
  --out-calibrator ./artifacts/calibrator.json \
  --out-conformal ./artifacts/conformal.json \
  --out-ood ./artifacts/ood-index.json \
  --json
```

*(Recommended: provide `>= 150–300` rows for tight Bonferroni LTT `SAC@5%` bounds; at `delta = 0.10`, `20`-point Bonferroni LTT requires `>= 51` zero-error samples at `alpha = 0.10` and `>= 104` at `alpha = 0.05`. For lexical `signed_ngram_jl_128d`, `--ood-projection-dim` must be `<= 128`.)*

### 4. Start the Sovereign Decision Server (`serve`)

Defaults to `--cot-mode off` (`0` output tokens). Accepts `--config <serve.json>`, `--ood` / `--ood-index`, `--hot-reload`, `--min-allow-confidence <0..1>`, `--deny-threshold <0..1>`, Mode `0660` `--listen-socket` (and `--socket` for upstream `llama-server` UDS), loopback `--listen-host`, `--listen-api-key-env`, `--prior-debiasing` (opt-in), `--shadow-log`, and `--shadow-hash-salt-env` (`>= 32`-char secret):

```bash
j-decision serve \
  --backend llama \
  --backend-url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --ood-index ./artifacts/ood-index.json \
  --cot-mode off \
  --risk-gate \
  --taac-rules gcc_and_global \
  --listen-host 127.0.0.1 \
  --listen-port 4460
```

### 5. Evaluate Offline Fixtures or Live Endpoints (`eval`)

Supports `--fixtures` or live `--url` / `--socket`, writing a canonical SHA-256 integrity-verified JSON evaluation report (`reportSha256`) with `--out <report.json>`:

```bash
j-decision eval \
  --dataset ./eval.jsonl \
  --fixtures \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --out ./eval-report.json \
  --json
```

### 6. Offline Artifact Inspection (`verify`)

Verifies canonical SHA-256 digests and structural invariants of `calibrator.json`, `conformal.json`, and `ood-index.json` (including projected `signed_ngram_jl_128d` artifacts with source `inputDimension === 128` and projected `dimension` in `[1, 128]`):

```bash
j-decision verify \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --ood ./artifacts/ood-index.json \
  --json
```

### 7. Verify Cryptographic Audit Trails & Receipts (`audit-verify`)

Offline cryptographic verifier for keyed `HMAC-SHA256`, `Ed25519`, and hybrid `ed25519+ml-dsa-65` (NIST FIPS 204 post-quantum) SIEM shadow audit hash chains and `TurnDecisionReceipt` / `RiskGateDecision` digests (`0` pass, `1` tamper/PII/downgrade failure, `2` usage error). Supports repeatable `--log` and `--receipt` inputs, `--ed25519-pubkeys <json|dir>`, `--mldsa65-pubkeys <json|dir>` (JSON `{ keyId: b64OrHex }` or directory of `.b64`/`.hex`/`.bin` 1,952-byte keys), `--hmac-keys-env <ENV>`, prefix/suffix truncation checks (`--expect-start-seq`, `--expect-genesis-hash`, `--anchor-manifest`), `--chain-id`, `--verify-pii-clean` (Saudi PDPL Article 29 scan), and `--strict-monotonic-time`:

```bash
j-decision audit-verify \
  --log ./audit/shadow.jsonl \
  --receipt ./audit/verdict-response.json \
  --ed25519-pubkeys ./audit/pubkeys/ \
  --mldsa65-pubkeys ./audit/mldsa65-pubkeys.json \
  --anchor-manifest ./audit/anchor-manifest.json \
  --verify-pii-clean \
  --strict-monotonic-time \
  --json
```

### 8. Pre-Flight Calibration Dataset & Artifact Validation (`validate-cal`)

Offline pre-flight validator for calibration JSONL datasets (`--input` / `--dataset` or positional path) and serialized calibration/conformal/OOD artifacts (`--calibrator`, `--conformal`, `--ood-index`), checking schema integrity, option labels, stratum coverage, language balance (`--min-samples`, `--min-language-samples`), and degenerate mathematical bounds (`--strict` fails with exit code `1` on any warning):

```bash
j-decision validate-cal \
  --input ./calibration.jsonl \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --ood-index ./artifacts/ood-index.json \
  --min-samples 150 \
  --strict \
  --json
```
