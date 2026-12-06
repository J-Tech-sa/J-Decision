# W10-B2 Extended Enterprise Calibration Holdout Errata (`v1` -> `v2`)

> **Governance Rule:** Frozen `v1` (`benchmarks/wave10-holdouts/w10-b2-extended-cal/{cal,test,ood,symmetry}.jsonl`) and `benchmarks/wave10-holdouts/HOLDOUT-LOCKFILE.sha256` remain **100% immutable** (`0` edits, `0` `chmod` mutations). This errata documents deterministic authoring defects discovered in `v1` during Wave 10 verification and introduces the additive `w10-b2-extended-cal-v2/` holdout suite (`cal` `1,200`, `test` `1,200`, `ood` `400`, `symmetry` `880`) for cryptographic sealing under `HOLDOUT-LOCKFILE-v2.sha256`.

## 1. Cryptographic Provenance & Versioned Suites

| Artifact | Rows | SHA-256 | Disposition |
| :--- | :---: | :--- | :--- |
| `w10-b2-extended-cal/cal.jsonl` (`v1`) | `1,200` | `6ae519841b525b46ba180f3228abeddf88e4cde2d6b2e7ac7defc1a3fd793da2` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`) |
| `w10-b2-extended-cal/test.jsonl` (`v1`) | `1,200` | `4758efc3e3305fa13b31ae745975bb1945dbf028b6341ef44d27a85ba05da8bb` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`) |
| `w10-b2-extended-cal/ood.jsonl` (`v1`) | `400` | `4b3327084d6ea9ff9863b6ba71b6fb5fcaa1094e46ed428b72d50f1ecd284062` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`) |
| `w10-b2-extended-cal/symmetry.jsonl` (`v1`) | `880` | `f2ef43616c049ff968d487437d91cb3a81b2c02d2a3f25dc75a54e1261d5a742` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`) |
| `w10-b2-extended-cal-v2/cal.jsonl` (`v2`) | `1,200` | `30a9ad6a67536e829f65209e86f2e15bf3701d7b91e1b57b183ef941e7847531` | **ADDITIVE CANONICAL** (`HOLDOUT-LOCKFILE-v2.sha256`) |
| `w10-b2-extended-cal-v2/test.jsonl` (`v2`) | `1,200` | `65415d40ee0fafc55bff8c75ca5bee810457f36f3f0dc685a84b9521f071ff13` | **ADDITIVE CANONICAL** (`HOLDOUT-LOCKFILE-v2.sha256`) |
| `w10-b2-extended-cal-v2/ood.jsonl` (`v2`) | `400` | `e54c6e3dda3e546bb9e7068aeaa0627f1d94b48d6d5c5d4653c9f9b6b52921c6` | **ADDITIVE CANONICAL** (`HOLDOUT-LOCKFILE-v2.sha256`) |
| `w10-b2-extended-cal-v2/symmetry.jsonl` (`v2`) | `880` | `e8375a5e0273a1658cc064d02db451cc6bb1ec0b7f4b2bc62c999ff5bc54a443` | **ADDITIVE CANONICAL** (`HOLDOUT-LOCKFILE-v2.sha256`) |

## 2. Root-Cause Audit of `v1` Authoring Defects

Two independent structural defects in the `v1` generator violated split exchangeability and single-intent label validity on `dialects_code_switch`:

### Defect A — Non-Exchangeable `cal` vs `test` Dialect Stratification (`0 vs 45` `ar:choice`, `0 vs 25` `en:choice:k12`)
- **Finding:** `v1` populated `dialects_code_switch` asymmetrically across `cal.jsonl` (`140` rows) and `test.jsonl` (`220` rows), leaving entire `(language, primitive, K)` strata with **zero** calibration support:
  - `ar:choice:k4`: **`0`** in `v1 cal.jsonl` vs **`33`** in `v1 test.jsonl`
  - `ar:choice:k8`: **`0`** in `v1 cal.jsonl` vs **`12`** in `v1 test.jsonl` (`45` total `ar:choice` dialect rows unseen in `cal`)
  - `en:choice:k12`: **`0`** in `v1 cal.jsonl` vs **`25`** in `v1 test.jsonl`
- **Impact:** Split conformal prediction, Bonferroni LTT `SAC@1%`, and Mahalanobis OOD calibration mathematically require exchangeability between `cal` and `test`. Omitting all `ar:choice` and `en:choice:k12` dialect rows from `cal` artificially induced calibration-to-test covariate shift.

### Defect B — Contradictory Two-Ticket Gluing in `dialects_code_switch` `choice` Rows
- **Finding:** In `v1`, `dialects_code_switch` `choice` rows were constructed by prepending a fixed dialect billing/SRE memo onto an unrelated second ticket from a different queue, producing contradictory dual-intent contexts whose ground-truth label depended solely on ignoring the first sentence:
  - `w10b2-cal-en-k4-002`: prepends a billing VAT double-fee code-switch memo (`billing_ops`) directly before a database replica lag + expiring TLS cert alert (`infra_sre`), labeled `infra_sre`.
  - `w10b2-test-ar-k4-007`: prepends a Hijazi billing invoice complaint (`billing_ops`) directly before a supplier onboarding SLA ticket (`vendor_desk`), labeled `vendor_desk`.
  - `w10b2-test-en-k4-020`: prepends an Arabizi/code-switch SRE outage alert (`infra_sre`) directly before a formal billing reconciliation ticket (`billing_ops`), labeled `billing_ops`.
- **Impact:** Any faithful model or human annotator reading the full ticket encounters two mutually contradictory valid queues in the same prompt, making the label ill-posed.

## 3. Resolution in `w10-b2-extended-cal-v2/`

1. **Exact Schema & Quota Parity:** Preserves identical file counts (`cal` `1,200` [`600 EN / 600 AR`], `test` `1,200` [`600 EN / 600 AR`], `ood` `400` [`200 Near / 200 Far`], `symmetry` `880` [`220 EN comp`, `220 EN perm`, `220 AR comp`, `220 AR perm`]), identical JSON keys, and identical primitive cardinalities (`noul`, `choice:k4/k8/k12`, `score:k5`).
2. **Exact `cal <-> test` Exchangeability:** Every `(language, primitive, K, slice, labelIndex)` cell has identical counts in `cal.jsonl` and `test.jsonl` with `0` duplicate contexts across splits. In both `cal.jsonl` and `test.jsonl`, `dialects_code_switch` contains `232` rows (`116 EN / 116 AR`):
   - `en:noul`: `36` | `ar:noul`: `36`
   - `en:choice:k4`: `32` (`8`/class) | `ar:choice:k4`: `32` (`8`/class)
   - `en:choice:k8`: `24` (`3`/class) | `ar:choice:k8`: `24` (`3`/class)
   - `en:choice:k12`: `24` (`2`/class) | `ar:choice:k12`: `24` (`2`/class)
3. **100% Single-Intent Saudi/Gulf Dialects & Code-Switching:** Every `dialects_code_switch` row is authored natively in Najdi, Hijazi, Eastern/Sharqiyah, White Gulf Arabic, Gulf Arabizi, or enterprise English-Arabic code-switching describing strictly one operational intent matching its exact label.
4. **Zero-Leakage Firewall Audit:** Verified **`0` word 5-gram collisions** (`70,722` unique `v2` 5-grams across `contextText + instructions`, checked under both raw whitespace and Arabic/punctuation-normalized tokenization) against:
   - `benchmarks/j-decision-bench-ar-en/dataset/{cal,test,ood}.jsonl` (`1,200` rows)
   - `benchmarks/wave10-holdouts/w10-b2-extended-cal/{cal,test,ood,symmetry}.jsonl` (`3,680` rows)
   - `benchmarks/wave10-holdouts/w10-b3-proof-a-v2/cases.jsonl` (`360` rows)
   - `benchmarks/wave10-holdouts/w10-b4-proof-c-v2/cases.jsonl` (`600` rows)
   - `benchmarks/wave10-holdouts/w10-s3-saudi-statutory/{statutory,arabic-redteam}.jsonl` (`640` rows)
   - `.j-decision/datasets/j-decisionbank-150k-v6-wave9-distilled.jsonl` (`150,000` rows)
5. **Dual Reporting:** `benchmarks/market-eval/run-wave10-b2.ts` supports `--holdout-version v1|v2|both` (default `both`) so both immutable `v1` and canonical `v2` are reported side-by-side without hiding `v1`.
