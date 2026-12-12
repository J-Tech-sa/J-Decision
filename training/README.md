# `training/` — RLCD + Coherence LoRA, `J-DecisionBank` & Calibration Pipeline (`Apache-2.0`)

Offline open-weight data generation, firewall auditing, 42/42-layer LoRA RLCD training, OOD index construction, and post-hoc calibration tooling for **`J-Decision-4B`**.

---

## Corpus Lineage & Firewall Transparency

It is important to distinguish the three corpus generations referenced in this repository:

1. **`J-DecisionBank-AR-EN-150K-v6` (Promoted `150,000`-Row Training Corpus for `J-Decision-4B v1.0.0`):**
   - Generated via `build_decisionbank_150k.py` and protected by `decisionbank_firewall.py` from offline open-weight local teachers (`google/gemma-4-31B-it` for English, `IFM/Jais-3-32B` for Arabic; `0.0 B` external cloud APIs).
   - Verified in [`benchmarks/market-eval/contamination-audit.json`](../benchmarks/market-eval/contamination-audit.json) (`schemaVersion: 4`) against **`21,012`** deduplicated evaluation items with **`0` `MASSIVE` records** (`massiveRecordCount: 0`), **`0` unchecked long records** (`compactLenGt1024Unchecked: 0` across all `14,002` records exceeding `1,024` normalized compact chars), and **`0` lexical or neural semantic overlaps** (`allSuitesClean: true`).
2. **`J-DecisionBank-AR-EN-Preview-10K` (Released Clean `10,000`-Row `Apache-2.0` Preview):**
   - Generated via `build_hf_preview_10k.py` (`5,000 EN + 5,000 AR`), restricted strictly to pure `Apache-2.0` rows with **`0` `MASSIVE` records** (`massiveRecordCount: 0`) and **`0` lexical or semantic overlaps** across all `21,012` evaluation items.
3. **`J-DecisionBank-AR-EN-150K-v5` (Retired Pre-Release Historical Corpus):**
   - Superseded prior to `v1.0.0` promotion after firewall audit against `15,732` eval items flagged `14,766` unchecked records (`normalized compact len > 1024`) and `6,500` records derived from `AmazonScience/massive` (`oss_massive_bilingual_intent`, overlapping `60/68` intents and `2` `<5`-word utterances in `JEVal nlu-eval-68`). Blocked by `decisionbank_firewall.py` (`AmazonScience/massive`, `mteb/amazon_massive_intent`, and `NLU-Evaluation-Data`).

---

## Pipeline Modules

- `decisionbank_firewall.py`: Fail-closed origin license, `MASSIVE`-ban, exact/5-gram, and `128D` signed lexical n-gram deduplication guard against `benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256`.
- `distill_offline_teachers.py` & `fetch_permissive_oss_corpora.py`: Local open-weight teacher generation and permissive `Apache-2.0` / `MIT` / `BSD` corpus ingestion.
- `build_decisionbank_150k.py`, `build_compositional_counterfactuals.py`, `build_hf_preview_10k.py`: Corpus assembly, counterfactual flip/complement pairs, and clean `10K` preview export.
- `rlcd_lora_trainer.py`, `hf_rlcd_trainer.py`, `gguf_lora_io.py`, `verify_lora_parity.py`: 42/42-layer LoRA training, GGUF adapter conversion, and safetensors/GGUF numerical parity checks.
- `fit_calibrator.py`, `build_whitened_ood_index.py`, `local_diagnostics_d1_d5.py`: Stratified out-of-fold temperature fitting, Layer-23 sparse-JL whitened Mahalanobis ball tree construction, and offline diagnostics.

---

## Run Python Training & Firewall Tests

```bash
python3 -m unittest discover -s training/tests -v
```
