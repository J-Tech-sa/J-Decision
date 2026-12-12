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

- [`benchmarks/market-eval/results/wave10/w10-b1-core-continuity.json`](../market-eval/results/wave10/w10-b1-core-continuity.json): Authoritative promoted `v1.0.0` sealed `J-Decision-Bench-AR-EN` receipt (5-fold `calibrator_oof`, Bonferroni LTT `SAC@5%`, and LAC conformal evaluation across `0` output tokens):
  - **`F16` Standalone (`artifacts-v1/f16/`):** **`94.00%`** overall (`94.29% EN`, `93.71% AR`), `ECE15 0.0300`, `SAC@5%` **`77.57%`** (`3.50%` err · `0.0474` CP UB), `9,602 MiB` CUDA proc VRAM.
  - **`Q8_0` Standalone (`artifacts-v1/q8_0/`):** **`94.00%`** overall (`94.29% EN`, `93.71% AR`), `ECE15 0.0206`, `CohErr 0.0444`, `SAC@5%` **`77.14%`** (`3.52%` err · `0.0477` CP UB), `5,476 MiB` CUDA proc VRAM.
  - **`Q4_0` Standalone (`artifacts-v1/q4_0/`, Edge Default):** **`93.14%`** overall (`93.43% EN`, `92.86% AR`), `ECE15 0.0228`, `AUROC 0.9754`, `SAC@5%` **`42.86%`** (`1.00%` err · `0.0221` CP UB), **`3,123 MiB` `Vulkan1` / `3,446 MiB` CUDA** proc VRAM (`<= 7,702 MiB` `8 GB` edge SLA).
- [`benchmarks/market-eval/results/v1.0.0-final/ood-near-vs-far-breakdown.json`](../market-eval/results/v1.0.0-final/ood-near-vs-far-breakdown.json): Separate `Far-OOD` (`s6-*-ood-001..075`, `N = 150`) and `Near-OOD` (`s6-*-ood-076..100`, `N = 50`) breakdown across `F16`, `Q8_0`, and `Q4_0`.
- *Historical Pre-Polish Lineage (`run-041`):* [`results/wave-3.3c-full/run-041-gemma-4-e4b-stage3-lora-wave33c-opt-a-raw/bench-summary.json`](results/wave-3.3c-full/run-041-gemma-4-e4b-stage3-lora-wave33c-opt-a-raw/bench-summary.json) and [`../market-eval/results/v1.0.0-final/`](../market-eval/results/v1.0.0-final/) (`run-041-oos-sac-and-conformal.json`, `q4_0-ar-en-sealed-summary.json`, `q8_0-ar-en-sealed-summary.json`) are preserved strictly as historical pre-polish `run-041` lineage superseded by `w10-b1-core-continuity.json`.

---

## Verification & Parity Scripts

```bash
node benchmarks/j-decision-bench-ar-en/verify-seam-hardening.ts
node --test benchmarks/j-decision-bench-ar-en/test/*.test.ts
```
