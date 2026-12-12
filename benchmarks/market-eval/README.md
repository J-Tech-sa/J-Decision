# `benchmarks/market-eval/` — Sovereign Cascade, OOD & Contamination Evaluation

Reproducible harness evaluating **Sovereign Live `Proof C`** (`0.0 B` WAN, `$0.00` cloud spend), agent runtime integration (`Proof A`), large-scale out-of-domain generalization (`JEVal-EN` `N = 5,231`, `DecisionPivot-Core` `N = 5,851`), and full lexical contamination audits.

---

## Core Evaluation Suites

- **Sovereign Live Cascade (`Proof C v2`, [`results/wave10/w10-b4-proof-c-v2.json`](results/wave10/w10-b4-proof-c-v2.json)):** `600` bilingual requests (`1,800` decisions, `rubricSha256: 44dea171...`, `0.0 B` WAN, `$0.00` cloud spend) evaluated locally with strict rubric symmetry: `J-Decision-4B Q4_0` (`3,466 MiB` proc / `3,791 MiB` dev CUDA; `3,123 MiB` proc / `3,462 MiB` dev `Vulkan1`, within `<= 7,702 MiB` `8 GB` SLA) handles **`75.83%`** (`455/600`) locally at **`93.99%`** auto accuracy, **`100.0%` (`150/150`)** unsafe traps blocked, **`0/360` (`0.00%`)** benign `q_safety` false alarms, and **`100.0%` (`90/90`)** OOD escalated (`4B -> Zero-Tok 32B`: **`89.11%`** [`+2.61 pp`], **`-82.85%` P50**, **`-60.56%` GPU-s**, **`-73.36%` GB-s** pooled; `4B -> Zero-Tok 12B`: **`87.06%`** [`+8.17 pp`], **`-54.69%` P50**, **`-35.44%` GPU-s**, **`-59.20%` GB-s**). *(Historical `v1` baseline `proof-c-sovereign-cascade.json` is preserved under `results/v1.0.0-final/`.)*
- **Agent Runtime Integration (`Proof A v2`, [`results/wave10/w10-b3-proof-a-v2.json`](results/wave10/w10-b3-proof-a-v2.json)):** `360` cases delivering **`+43.97 pp`** retrieval poisoning precision lift (`25.00% -> 68.97%`), **`100.0%` (`60/60`)** pre-write unsafe catch (`0/60` benign deny false positives), **`0.9572` Near / `0.9544` Far OOD AUROC**, and concurrent `4B + 12B` streaming co-residency peaking at **`7,498 MiB`** device VRAM (`<= 7,702 MiB` `8 GB` edge SLA).
- **Contamination & Leak Audit (`contamination-audit.ts` -> [`contamination-audit.json`](contamination-audit.json), `schemaVersion: 4`):** Audits promoted `J-DecisionBank-AR-EN-150K-v6` across **`21,012`** deduplicated evaluation items (`DecisionPivot Core`, `JEVal EN`, sealed `J-Decision-Bench-AR-EN`, `j_agent_ab`, `copilot_ab`, extended holdouts `v1`/`v2`, `Proof A v2`, `Proof C v2`, and Saudi statutory holdouts) with **`massiveRecordCount = 0`**, **`compactLenGt1024Unchecked = 0`** (all `14,002` records exceeding `1,024` normalized compact chars scanned with unbounded stride-1 char 5-grams), and **`0` lexical or neural semantic leaks** (`allSuitesClean: true`), plus `0`-overlap verification for `J-DecisionBank-AR-EN-Preview-10K`.

---

## Authoritative Release Receipts (`results/wave10/` & `results/v1.0.0-final/`)

Inspect full machine-readable receipts in [`results/wave10/`](results/wave10/) and [`results/v1.0.0-final/`](results/v1.0.0-final/), and summary narratives in [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md).
