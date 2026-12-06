# `benchmarks/market-eval/` — Sovereign Cascade, OOD & Contamination Evaluation

Reproducible harness evaluating **Sovereign Live `Proof C`** (`0.0 B` WAN, `$0.00` cloud spend), agent runtime integration (`Proof A`), large-scale out-of-domain generalization (`JEVal-EN` `N = 5,231`, `DecisionPivot-Core` `N = 5,851`), and full lexical contamination audits.

---

## Core Evaluation Suites

- **Sovereign Live Cascade (`sovereign-cascade/run-proof-c.ts` -> `results/v1.0.0-final/proof-c-sovereign-cascade.json`):** `120` bilingual requests (`360` decisions) evaluated locally on discrete `Vulkan1` with verified symmetric rubrics (`rubricSha256: 1cc201db...`), full per-row JSONL receipts (`--out-rows`), and optional positive-hazard `--safety-polarity yes_unsafe` diagnostics across `J-Decision-4B Q4_0` (`3,101 MiB` proc VRAM, `60.83%` local auto, `100.0%` unsafe recall, `100.0%` OOD escalation), `IFM/Jais-3-32B` (`-87.39%` P50, `-49.74%` GPU-s, `-59.15%` total VRAM-weighted GB-s assuming pooled Tier-2 utilization, `+11.18%` P95 tail overhead, `22/96` benign `q_safety` false alarms), and `google/gemma-4-12b-it` (`-82.98%` P50, `-45.96%` GPU-s, `-55.32%` total VRAM-weighted GB-s, `+15.38%` P95 tail overhead).
- **Agent Runtime Integration (`j-agent-ab/run-proof-a.ts`):** `72` cases measuring memory dossier filtering (`50% -> 100%`), pre-write safety trapping (`100%` unsafe blocked, `0%` benign false denies), and smart System-2 escalation (`43.75%`–`50%` ID local with `0` prompt context tokens).
- **Contamination & Leak Audit (`contamination-audit.ts` -> `contamination-audit.json`):** Scans the historical `150K-v5` corpus across `15,732` deduplicated eval items (`DecisionPivot Core` `7,800`, `JEVal EN` `6,540`, `J-Decision-Bench-AR-EN` `1,200`, `j_agent_ab` `72`, `copilot_ab` `120` preserved in `copilot-ab/cases.jsonl` strictly for contamination firewall exclusion & Sovereign `Proof C`), reporting the `14,766` compact-length `> 1024` char-5-gram bound, the historical `6,500`-row `MASSIVE` overlap (`60/68` intents + `2` exact `<5`-word `nlu-eval-68` utterances), and the `0`-overlap verification for the clean `10,000`-row `Apache-2.0` preview.

---

## Authoritative Release Receipts (`results/v1.0.0-final/`)

Inspect full machine-readable receipts in [`results/v1.0.0-final/`](results/v1.0.0-final/) and summary narratives in [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md).
