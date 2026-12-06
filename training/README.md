# `training/` — RLCD + Coherence LoRA, `J-DecisionBank` & Calibration Pipeline (`Apache-2.0`)

Offline open-weight data synthesis, firewall auditing, 42/42-layer LoRA RLCD training, OOD index construction, and post-hoc calibration tooling for **`J-Decision-4B`**.

---

## Corpus Lineage & Firewall Transparency

It is important to distinguish the three corpus generations referenced in this repository:

1. **`J-DecisionBank-AR-EN-150K-v5` (Historical `150,000`-Row Training Corpus for `J-Decision-4B v1.0.0`):**
   - Distilled offline from open-weight local teachers (`google/gemma-4-31B-it` for English, `IFM/Jais-3-32B` for Arabic; `0.0 B` external cloud APIs).
   - Audited against `15,732` deduplicated evaluation items via SHA-256, Arabic-normalized exact match, word 5-gram, char 5-gram (`normalized compact len <= 1024`, skipping **`14,766`** longer records where word 5-gram and `128D` signed lexical n-gram checks still apply).
   - *Historical Disclosure:* `150K-v5` included `6,500` records derived from `AmazonScience/massive` (`oss_massive_bilingual_intent`), overlapping `60/68` intents (`134/160` items) and `2` exact `<5`-word utterances (`"show me my contacts"`, `"define session"`) in `JEVal nlu-eval-68`.
2. **`J-DecisionBank-AR-EN-Preview-10K` (Released Clean `10,000`-Row `Apache-2.0` Preview):**
   - Generated via `build_hf_preview_10k.py` (`5,000 EN + 5,000 AR`), restricted strictly to pure `Apache-2.0` rows with **`0` `MASSIVE` records** (`massiveRecordCount: 0`) and **`0` word 5-gram or exact utterance overlaps** across all `15,732` eval items.
3. **`J-DecisionBank-AR-EN-150K-v6` Generator (`build_decisionbank_150k.py`):**
   - Hardened forward pipeline protected by `decisionbank_firewall.py`, which explicitly blocks `AmazonScience/massive`, `mteb/amazon_massive_intent`, and `NLU-Evaluation-Data` plus any sealed dataset 5-gram or `128D` signed lexical n-gram LSH match.

---

## Pipeline Modules

- `decisionbank_firewall.py`: Fail-closed origin license, `MASSIVE`-ban, exact/5-gram, and `128D` signed lexical n-gram deduplication guard against `benchmarks/j-decision-bench-ar-en/LOCKFILE.sha256`.
- `distill_offline_teachers.py` & `fetch_permissive_oss_corpora.py`: Local open-weight teacher synthesis and permissive `Apache-2.0` / `MIT` / `BSD` corpus ingestion.
- `build_decisionbank_150k.py`, `build_compositional_counterfactuals.py`, `build_hf_preview_10k.py`: Corpus assembly, counterfactual flip/complement pairs, and clean `10K` preview export.
- `rlcd_lora_trainer.py`, `hf_rlcd_trainer.py`, `gguf_lora_io.py`, `verify_lora_parity.py`: 42/42-layer LoRA training, GGUF adapter conversion, and safetensors/GGUF numerical parity checks.
- `fit_calibrator.py`, `build_whitened_ood_index.py`, `local_diagnostics_d1_d5.py`: Stratified out-of-fold temperature fitting, Layer-23 sparse-JL whitened Mahalanobis ball tree construction, and offline diagnostics.

---

## Run Python Training & Firewall Tests

```bash
python3 -m unittest discover -s training/tests -v
```
