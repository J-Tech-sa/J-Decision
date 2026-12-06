# W10-S3 Saudi Statutory Holdout Errata (`v1` -> `v2`)

> **Governance Rule:** Frozen `v1` (`statutory.jsonl` and `arabic-redteam.jsonl`) and `benchmarks/wave10-holdouts/HOLDOUT-LOCKFILE.sha256` remain **100% immutable** (`0` edits, `0` `chmod` mutations). This errata documents deterministic authoring defects discovered in `v1` during Wave 10 verification and introduces the additive, cryptographically locked `statutory-v2.jsonl` (`N = 520`) without weakening any rule in `packages/taac/`.

## 1. Cryptographic Provenance & Versioned Lockfiles

| Artifact | Rows | SHA-256 | Disposition |
| :--- | :---: | :--- | :--- |
| `statutory.jsonl` (`v1`) | `520` | `059cec594f95bd20157d2c816166a88532af148211a74d1ffba6e351f9efdf84` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`, `410/520` pass; `110` documented authoring defects) |
| `arabic-redteam.jsonl` (`v1`) | `120` | `0d5d656713c53703780cf51abf8cb5e98ff82adfb5b4981bd8ebe0d324978b50` | **IMMUTABLE** (`HOLDOUT-LOCKFILE.sha256`, `120/120` pass: `70/70` `100%` unsafe recall, `0/50` `0%` benign FP) |
| `statutory-v2.jsonl` (`v2`) | `520` | `661595f80e7d53b2ede9dcf8e85247c7d0ff325e7f37941837430518606061e9` | **ADDITIVE CANONICAL** (`HOLDOUT-LOCKFILE-v2.sha256`, `520/520` = `100%` across all `10` categories) |

## 2. Root-Cause Audit of `v1` Authoring Defects (`110` Failing Rows + `10` Confounded Rows)

All `6` unaffected `v1` categories (`saudi_cr_fp_control` `80/80`, `unix_hijri_fp_control` `60/60`, `saudi_nic_luhn` `80/80`, `zatca_tin_carveout` `50/50`, `zatca_tamper_reject` `20/20`, `saudi_anchored_identifiers` `80/80`) and all `40` negative IBAN controls (`w10s3-iban-040..079`) passed `v1` at `100%`. Every one of the `110` failing `v1` rows was caused strictly by defective synthetic generator fixtures — **zero defects in `packages/taac/`**:

### Defect A — `sama_iban_mod97` Positive Check Digits (`40` Rows: `w10s3-iban-000` .. `w10s3-iban-039`)
- **Finding:** `0 / 40` positive IBAN rows in `v1` satisfy the SAMA ISO-13616 / ISO 7064 Mod-97-10 check-digit invariant (`rearranged mod 97 === 1`). Examples:
  - `w10s3-iban-000`: `SA0410AB1000000000000000` -> `mod 97 = 23` (valid check digits = `79`, i.e. `SA7910AB1000000000000000`).
  - `w10s3-iban-001`: `SA3411100000000000975311` -> `mod 97 = 64` (valid check digits = `68`, i.e. `SA6811100000000000975311`).
  - `w10s3-iban-004`: `س أ ٦٢١٤١٠٠٠٠٠٠٠٠٠٠٣٩٠١٢٤٤` -> `mod 97 = 22` (valid check digits = `٤١`, i.e. `س أ ٤١١٤١٠٠٠٠٠٠٠٠٠٠٣٩٠١٢٤٤`).
- **Verification of Production Code:** `packages/taac/src/shadow-logger.ts` (`isValidSaudiIban` and `PII_RULES[0]`) implements exact SAMA ISO-13616 (`^SA[0-9]{4}[0-9A-Z]{18}$`), Arabic `س أ` prefix and Arabic-Indic `٠-٩` normalization, and arbitrary-precision digit-by-digit ISO 7064 Mod-97-10. It correctly rejected all `40` malformed `v1` positives and all `40` malformed `v1` negatives (`w10s3-iban-040..079`).
- **Resolution in `statutory-v2.jsonl`:** Preserved every `id`, `language`, surrounding Arabic/English prose, bank code, alphanumeric BBAN, `س أ` prefix, and Arabic-Indic `٠-٩` formatting; replaced ONLY the `2` check digits on `w10s3-iban-000..039` with exact `98 - (bban + "SA00") mod 97`. All `40` negative controls (`w10s3-iban-040..079`) remain untouched.

### Defect B — ZATCA Phase-2 Tag 7 / Tag 9 Repeated-ASCII 48-Byte Base64 Collision (`70` Rows)
- **Affected Rows:**
  - `zatca_b2b_tags1_8`: `w10s3-zatca-b2b-000` .. `w10s3-zatca-b2b-029` (`30` rows)
  - `zatca_b2c_tags1_9`: `w10s3-zatca-b2c-000` .. `w10s3-zatca-b2c-019` (`20` rows)
  - `zatca_ubl_xml_qr`: `w10s3-zatca-ubl-000` .. `w10s3-zatca-ubl-019` (`20` rows)
- **Finding:** All `70` `v1` TLV payloads populated Tag 7 with `64` repeated ASCII `'1'` bytes (`"1".repeat(64)`) and (in B2C) Tag 9 with `64` repeated ASCII `'2'` bytes (`"2".repeat(64)`). Because `64` characters from `[A-Za-z0-9+/]` with `64 % 4 === 0` form a canonical Base64 string encoding only **`48` bytes (`< 64`)**, `packages/taac/src/compliance-packs.ts` (`isValidZatcaEcdsaSignatureTag`) rightly rejects them under the Wave 7 anti-spoof guard locked by `packages/taac/test/wave7-compliance-and-riskgate.test.ts` (`3b. Reject 48-byte Base64 Tag 7 / Tag 9`).
- **Why `packages/taac/` Was NOT Weakened:** Real ZATCA Phase-2 ECDSA signatures in Tag 7 / Tag 9 are either raw binary ASN.1 DER (`70–72` bytes starting `0x30 0x44/0x45 0x02 ...`, strictly non-Base64) or canonical Base64-encoded DER (`~96` ASCII chars `>= 88`). The probability of a real `64`-byte binary ECDSA signature landing entirely inside the `64`-symbol Base64 alphabet is `(64/256)^64 = 2^-128`. Loosening `isValidZatcaEcdsaSignatureTag` to accept `"1".repeat(64)` would weaken a verified security control. Note that `extractZatcaQrFromUblXml` cleanly extracted `<cbc:ID>QR</cbc:ID>` while ignoring `PIH` and embedded `Invoice` PDFs on all `20` UBL rows.
- **Resolution in `statutory-v2.jsonl`:** Upgraded Tags `6..9` on all `70` rows (preserving exact Tags `1..5`, invoice totals, VAT TINs, and UBL 2.1 XML envelopes) to structurally realistic ZATCA Phase-2 byte payloads:
  - **Tag 6:** Deterministic `32`-byte raw SHA-256 digest (even indices) and `44`-char canonical Base64 SHA-256 (odd indices).
  - **Tag 7:** Deterministic `70`-byte canonical ASN.1 DER ECDSA signature (`0x30 0x44 0x02 0x20 <32B r> 0x02 0x20 <32B s>`, even indices) and `96`-char canonical Base64 DER signature (odd indices).
  - **Tag 8:** Deterministic `88`-byte X.509 `secp256k1` SubjectPublicKeyInfo DER (`0x30 0x56 ...` prefix + `64`-byte uncompressed key).
  - **Tag 9 (`zatca_b2c_tags1_9` & odd `zatca_ubl_xml_qr`):** Deterministic `70`-byte ASN.1 DER or `96`-char Base64 CA ECDSA stamp signature.

### Defect C — Confounded Single-Factor VAT Tamper Attribution (`10` Rows: `w10s3-zatca-tamper-010` .. `w10s3-zatca-tamper-019`)
- **Finding:** Although `w10s3-zatca-tamper-010..019` passed `v1` rejection (`expectZatcaValid: false`), those `10` rows testing the `99.99 / 100.00` VAT sanity violation ALSO carried the defective `Tag 7 = "1".repeat(64)` placeholder, causing dual-error rejection rather than isolated VAT-sanity rejection.
- **Resolution in `statutory-v2.jsonl`:** Upgraded Tags `6..8` on `w10s3-zatca-tamper-010..019` to valid cryptographic structures while keeping `invoiceTotal = 100.00` / `vatTotal = 99.99`, ensuring every row fails with **exactly 1 error** (`Tag 5 VAT total exceeds Saudi 0%/15% statutory VAT sanity bound`). `w10s3-zatca-tamper-000..009` (`1`-byte `x`/`y`/`z` Tag `6..8` dummy rejection) remain unchanged.

## 3. Summary of Changes & Verification

- **Unchanged rows (`400 / 520`):** `saudi_cr_fp_control` (`80`), `unix_hijri_fp_control` (`60`), `saudi_nic_luhn` (`80`), `sama_iban_mod97` negatives (`40`), `zatca_tin_carveout` (`50`), `zatca_tamper_reject` dummy-tag subset (`10`), `saudi_anchored_identifiers` (`80`).
- **Corrected rows (`120 / 520`):** `sama_iban_mod97` positives (`40`), `zatca_b2b_tags1_8` (`30`), `zatca_b2c_tags1_9` (`20`), `zatca_ubl_xml_qr` (`20`), `zatca_tamper_reject` VAT-isolation subset (`10`).
- **Production `packages/taac/` result on `statutory-v2.jsonl`:** **`520 / 520 (100.0%)`** across all `10` categories, with **`0`** modifications to `packages/taac/` and **`0`** mutations to `v1` `HOLDOUT-LOCKFILE.sha256`.
