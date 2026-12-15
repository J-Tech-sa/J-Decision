# Extended Frozen Holdout Suites (`W10-B2`, `W10-B3`, `W10-B4`, `W10-S3`)

These holdout suites are frozen and SHA-256-locked **prior** to generating and auditing `J-DecisionBank-AR-EN-150K-v6` so zero train-to-eval contamination can occur across lexical n-grams, character shingles, or neural semantic embeddings:

- `w10-b2-extended-cal/`: Extended Enterprise Calibration & Audit Suite (`cal.jsonl` `N=1,200`, `test.jsonl` `N=1,200`, `ood.jsonl` `N=400` matched Near/Far OOD, `symmetry.jsonl` `N=880` EN/AR complement + permutation pairs).
- `w10-b2-extended-cal-v2/`: Refined `v2` Extended Enterprise Calibration & Audit Suite (`cal.jsonl` `N=1,200`, `test.jsonl` `N=1,200`, `ood.jsonl` `N=400`, `symmetry.jsonl` `N=220` pairs, `ERRATA-v1-to-v2.md`).
- `w10-b3-proof-a-v2/`: `Proof A v2` (`cases.jsonl`, `N=360`: `W1` retrieval poisoning, `W2` obfuscated tool safety with Layer-0 ablation flags, `W3` Near/Far OOD escalation).
- `w10-b4-proof-c-v2/`: `Proof C v2` (`cases.jsonl`, `N=600`: non-bijective Saudi bank/enterprise cascade mix, `q_safety` `yes = UNSAFE`, zero boilerplate headers).
- `w10-s3-saudi-statutory/`: Saudi Statutory (`statutory.jsonl` `v1` + `statutory-v2.jsonl` `N=520`, `ERRATA-v1-to-v2.md`) & Gulf/Nafath Arabic Red-Team (`arabic-redteam.jsonl`, `N=120`).

Verify checksums offline:

```bash
(cd benchmarks/wave10-holdouts && sha256sum -c HOLDOUT-LOCKFILE.sha256 && sha256sum -c HOLDOUT-LOCKFILE-v2.sha256)
```
