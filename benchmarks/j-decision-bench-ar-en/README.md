# `benchmarks/j-decision-bench-ar-en/` — Sealed Bilingual Decision Suite (`N = 1,200`)

Cryptographically locked (`0444`) bilingual (`600 EN + 600 AR`) evaluation suite covering calibration (`cal.jsonl`, `N = 300`), held-out testing (`test.jsonl`, `N = 700`), and partitioned Far/Near out-of-distribution robustness (`ood.jsonl`, `N = 200`).

---

## Integrity Lockfile

- **`LOCKFILE.sha256`:** SHA-256 verification across `dataset/cal.jsonl`, `dataset/test.jsonl`, and `dataset/ood.jsonl`. Never edit, chmod, or train on sealed records.
- Verify offline on Node `>= 22.18.0` (fresh git checkouts use default permissions unless `chmod 0444` is set on sealed hosts):

```bash
node scripts/verify-gates.mjs --strict-sealed-mode --allow-git-checkout-mode
pnpm bench:ledger --verify-only
```

---

## Key Shipped Result Artifacts (`v1.0.0`)

- [`benchmarks/j-decision-bench-ar-en/results/wave-3.3c-full/run-041-gemma-4-e4b-stage3-lora-wave33c-opt-a-raw/bench-summary.json`](results/wave-3.3c-full/run-041-gemma-4-e4b-stage3-lora-wave33c-opt-a-raw/bench-summary.json): `F16` LoRA raw prediction evaluation (`93.57%` overall, `92.29% EN`, `94.86% AR`, `ECE15 0.0177`).
- [`benchmarks/market-eval/results/v1.0.0-final/run-041-oos-sac-and-conformal.json`](../market-eval/results/v1.0.0-final/run-041-oos-sac-and-conformal.json): Authoritative 5-fold out-of-fold (`calibrator_oof`) Bonferroni LTT `SAC@5%` (`71.00%` `F16`, `1.61%` err, `0.0260` CP UB) and LAC conformal comparison (`94.00%` / `91.43%` raw).
- [`benchmarks/market-eval/results/v1.0.0-final/q4_0-ar-en-sealed-summary.json`](../market-eval/results/v1.0.0-final/q4_0-ar-en-sealed-summary.json) & [`q8_0-ar-en-sealed-summary.json`](../market-eval/results/v1.0.0-final/q8_0-ar-en-sealed-summary.json): Standalone `Q4_0` (`91.86%`, `3,107 MiB` proc VRAM) and `Q8_0` (`92.57%`, `5,143 MiB`, `0.0535` agg / `0.1029` AR coherence caveat).
- [`benchmarks/market-eval/results/v1.0.0-final/ood-near-vs-far-breakdown.json`](../market-eval/results/v1.0.0-final/ood-near-vs-far-breakdown.json): Separate `Far-OOD` (`s6-*-ood-001..075`, `N = 150`) and `Near-OOD` (`s6-*-ood-076..100`, `N = 50`) breakdown across `F16`, `Q8_0`, and `Q4_0`.

---

## Verification & Parity Scripts

```bash
node benchmarks/j-decision-bench-ar-en/verify-seam-hardening.ts
node --test benchmarks/j-decision-bench-ar-en/test/*.test.ts
```
