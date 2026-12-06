# `examples/` — Offline & Local Quickstarts

Executable TypeScript, Python, and shell workflows demonstrating `J-Decision` with `0.0 B` default WAN egress and `--cot-mode off` System-1 routing.

---

## Files

- **`sample-cal.jsonl`:** `104` clean synthetic bilingual (`52 EN + 52 AR`) calibration examples across `operations`, `compliance`, `finance`, `security`, `engineering`, `legal`, and `retrieval` (including procurement/invoice schemas aligned with the TypeScript and Python quickstarts; `type: "boolean"` denotes a binary `yes`/`no` question, with wire alias `"noul"`).
- **`ts-sdk-quickstart.ts`:** Runnable offline mock preview (`--mock`) or live server evaluation (`--backend llama --url ... --calibrator ... --conformal ... --ood-index ...`).
- **`python-sdk-quickstart.py`:** Stdlib-only `JDecisionClient` quickstart defaulting to `CotPolicy(mode="off")` against `j-decision serve` (`UDS` or loopback HTTP).
- **`cli-byo-workflow.sh`:** End-to-end `probe -> calibrate -> serve` bash pipeline (`usePriorDebiasing` defaults to `false`).
- **`saudi-pdpl-zatca-riskgate.ts`:** Deterministic **Saudi PDPL Article 29**, **ZATCA Phase-2 Tags `1..9`** (`/^[3][0-9]{13}[3]$/`), and **NCA ECC-2:2024** gating demonstration.

---

## Run Without Any GPU (`--mock`)

```bash
pnpm build
node examples/ts-sdk-quickstart.ts --mock
node examples/saudi-pdpl-zatca-riskgate.ts
```

## Run Against Local `Q4_0` + `artifacts-v1/q4_0/`

```bash
# TypeScript SDK directly against llama-server-decisions
node examples/ts-sdk-quickstart.ts \
  --backend llama \
  --url http://127.0.0.1:18080 \
  --model-id google/gemma-4-E4B-it \
  --calibrator benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/calibrator.json \
  --conformal benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/conformal.json \
  --ood-index benchmarks/market-eval/results/v1.0.0-final/artifacts-v1/q4_0/ood-index.json

# Python SDK against `j-decision serve` on :4460
J_DECISION_SERVER_URL=http://127.0.0.1:4460 \
  PYTHONPATH=sdks/python python3 examples/python-sdk-quickstart.py
```
