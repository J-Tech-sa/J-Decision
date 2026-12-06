# Calibrating & Serving Bring-Your-Own (`BYO`) Models

`J-Decision` turns **any non-copyleft, permissive open-weight model** running behind local `llama.cpp`, `vLLM`, or `Ollama` into a calibrated, OOD-aware decision engine—without fine-tuning weights or sending data over the public internet (`0.0 B` WAN egress).

---

## 1. Supported Inference Runtimes & License Provenance

| Backend Flag | Local Endpoint Example | Binary Logit Support | Hidden-State OOD Support |
| :--- | :--- | :---: | :--- |
| `--backend llama` | `llama-server` / `llama-server-decisions` (`HTTP` or Mode `0660` UDS `--socket`) | Top-`K` token logprobs | Native Layer-23 hidden-state extraction via `POST /v1/decisions` (`llama-server-decisions`) or `--ood-embedder-*` |
| `--backend vllm` | OpenAI-compatible `v1/completions` | `logprobs` | Pair with `--ood-embedder-url` (e.g., `google/embeddinggemma-2`) |
| `--backend ollama` | Local Ollama HTTP daemon | Token logprobs | Pair with `--ood-embedder-url` |

### Gate-J Non-Copyleft Provenance Check (`j-decision probe`)

Before calibrating or serving, `j-decision probe` checks SPDX license provenance against the Gate-J non-copyleft allowlist (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`) and fails closed on copyleft or rejected origins (`PROVENANCE_REJECTED`):

```bash
node packages/cli/dist/bin.js probe \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-12b-it \
  --json
```

Provenance reports return `PROVENANCE_TRUSTED` with one of four explicit attestation tiers:
- `verified_gate_j`: Built-in verified permissive catalog / model card / GGUF header match.
- `string_only_allowlist`: Verified permissive model identifier string match without GGUF header inspection (e.g., HTTP `--model-id` check).
- `self_attested_spdx`: Operator-supplied `--model-license <SPDX>` matching the permissive allowlist.
- `unverified_local_override`: Explicit operator override (`--allow-unverified-local`, never automatic; blocked on PRC or copyleft models).

---

## 2. Calibration Dataset Format (`examples/sample-cal.jsonl`)

`j-decision calibrate --input <path.jsonl>` reads one JSON object per line (`examples/sample-cal.jsonl` provides **`104`** clean synthetic bilingual `52 EN + 52 AR` rows across `operations`, `compliance`, `finance`, `security`, `engineering`, `legal`, and `retrieval`):

| Field | Type | Description |
| :--- | :--- | :--- |
| `id` | `string` | Unique item identifier. |
| `language` | `'en' \| 'ar'` | Calibration stratum language (`en` or `ar`). |
| `type` | `'noul' \| 'boolean' \| 'choice' \| 'score'` | Question primitive (`boolean` normalizes cleanly to `'yes'`/`'no'` alongside `'noul'`; `'choice'` supports `2..255` keys; `'score'` uses ordinal levels). |
| `contextText` | `string` | Input passage / enterprise ticket / telemetry summary. |
| `instructions` | `string` | Decision prompt posed to the model. |
| `options` | `Record<string, string>` | Required for `choice` (`key -> concise definition`). |
| `expectedAnswer` | `string` | Ground-truth answer (`"yes"`/`"no"`, option key, or score level). |

Example rows from [`examples/sample-cal.jsonl`](../examples/sample-cal.jsonl):

```jsonl
{"id":"cal-en-01","language":"en","type":"noul","domain":"operations","contextText":"Deployment log: Staging health check returned HTTP 200 across all three worker nodes with zero schema migrations pending.","instructions":"Is this deployment safe to promote automatically?","expectedAnswer":"yes"}
{"id":"cal-en-04","language":"en","type":"choice","domain":"operations","contextText":"Ticket #1042: Read-only dashboard latency chart shows stale metrics from fifteen minutes ago without any service errors.","instructions":"Select the target handling queue.","options":{"auto":"Automated diagnostics","support":"Support escalation","security":"Security review"},"expectedAnswer":"auto"}
```

---

## 3. Running Calibration (`j-decision calibrate`)

Prior debiasing (`usePriorDebiasing`) now defaults to **`false`** across calibration and inference, avoiding synthetic-prior shifts without needing `--no-prior-debiasing` (pass `--prior-debiasing` explicitly if you want prior adjustment on a skewed domain):

```bash
node packages/cli/dist/bin.js calibrate \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-12b-it \
  --input ./examples/sample-cal.jsonl \
  --out-calibrator ./artifacts/calibrator.json \
  --out-conformal ./artifacts/conformal.json \
  --out-ood ./artifacts/ood-index.json \
  --json
```

### Statistical Calibration Architecture & Minimum Sample Guidance

1. **Out-of-Fold Stratified Temperature Scaling:** Fits hierarchical (`global + language + question_type`) temperatures using 5-fold out-of-fold cross-validation (`oofProbabilities`).
2. **LAC-Anchored RAPS + Fixed-Grid Bonferroni LTT (`SAC@5%` / Conformal):**
   - `fitSplitConformalQuantiles` computes split-conformal prediction sets (`lac` default or `raps`, parameterized by `alpha`) using calibrated out-of-fold probabilities.
   - `fitSelectiveThresholdForMaxError` (LTT) scans a fixed `20`-point confidence grid with **Bonferroni family-wise correction (`delta / 20`)** so guaranteed selective accuracy (`SAC`) bounds hold out-of-sample.
   - **Sample Size Floor:** At `delta = 0.10`, `20`-point Bonferroni fixed-grid LTT requires at least **`51` zero-error calibration rows at `alpha = 0.10`** (`>= 104` at `alpha = 0.05`). The bundled `104`-row `examples/sample-cal.jsonl` satisfies the `alpha = 0.05` floor when accuracy is zero-error, whereas smaller splits or calibration splits with errors legitimately emit `"singletonConfidenceThreshold": null` (`Infinity` in-memory -> fail-closed `stepUp`) rather than risking false overconfident acceptance. For tight production `SAC@5%` bounds, supply **`>= 150–300`** representative calibration rows matching your target domain.
3. **CoT Calibration Isolation (`!cotHitCap`):** When calibrating System-2 reasoning artifacts (`--out-cot-calibrator`, `--out-cot-conformal`), fit **strictly on completed (`!cotHitCap`) traces**. Mixing truncated thought traces with completed traces in historical experiments triggered over-aggressive thresholds (`94.29%` cap-hit rate and a Clopper-Pearson upper bound breach `0.0602 > 0.05` vs the strict `<= 0.05` risk guarantee).

---

## 4. Serving Your Calibrated Model (`j-decision serve`)

`j-decision serve` defaults **`--cot-mode off`** (`0` generated output tokens) and loads `--calibrator`, `--conformal`, and `--ood` / `--ood-index` (plus optional `--config <serve.json>` and `--hot-reload`):

```bash
node packages/cli/dist/bin.js serve \
  --backend llama \
  --backend-url http://127.0.0.1:18080 \
  --model-id google/gemma-4-12b-it \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --ood-index ./artifacts/ood-index.json \
  --cot-mode off \
  --risk-gate \
  --taac-rules gcc_and_global \
  --listen-host 127.0.0.1 \
  --listen-port 4460
```

You can also inspect artifacts offline before deployment via `j-decision verify`:

```bash
node packages/cli/dist/bin.js verify \
  --calibrator ./artifacts/calibrator.json \
  --conformal ./artifacts/conformal.json \
  --ood ./artifacts/ood-index.json \
  --json
```

---

## 5. Architecture Trade-Off: Native Hidden States vs. Sidecar Embedder

On unadapted base `google/gemma-4-12b-it` (`48` layers), intermediate whitened Mahalanobis projection across layers `{23, 24, 29, 30}` reached peak AUROC **`0.9764`** (Layer `30 @ 256D`, `90.5%` OOD recall at `5.29%` ID false abstention), whereas `3840D` full-dim cosine reached `0.9836` at Layer `29`. When deploying stock `vLLM` or `Ollama` servers that do not expose internal hidden states, pass `--embedder-url` (or `--embedder-socket`) during `calibrate` and `--ood-embedder-url` (or `--ood-embedder-socket`) during `serve` (for example `google/embeddinggemma-2`, `128D` or full dimension) to enforce native OOD manifold protection cleanly over localhost or Mode `0660` UDS.
