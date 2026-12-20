# `@j-tech-sa/decision-taac`

Zero-dependency compliance, deterministic risk gating, Saudi PDPL Article 29 PII redaction, ZATCA Phase-2 Tags `1..9` structural validation, NCA ECC-2:2024 controls, OWASP prompt/shell guards, and salted shadow-override logging for **`J-Decision`**.

- **100% Standalone & Zero Third-Party Runtime Dependencies:** Independent compliance & RiskGate package with `0` mandatory dependency on `J-TaaC`, `J-Sigma`, `J-Airlock`, `J-Agent`, or `J-Cyber`
- **Fail-Closed Salted Hashing (`hashSalt.length >= 32`):** Protects raw PII across logs & audit streams
- **Registry:** [npm `@j-tech-sa/decision-taac`](https://www.npmjs.com/package/@j-tech-sa/decision-taac) (`v1.1.0`, published with Sigstore provenance)
- **License:** `Apache-2.0`

---

## Install

```bash
npm install @j-tech-sa/decision @j-tech-sa/decision-taac
# or
pnpm add @j-tech-sa/decision @j-tech-sa/decision-taac
```

---

## Built-In Compliance & Risk Primitives

- **`createComplianceRulePack` (`gcc_and_global` / `gcc` / `global`):**
  - **Saudi PDPL Article 29:** Blocks unmasked natural-person identifiers (`9` categories in `NATURAL_PERSON_PDPL_CATEGORIES`) and explicit unauthorized cross-border export directives (EN + AR).
  - **ZATCA Phase-2 Tags `1..9`:** Validates e-invoicing B2B (`Tags 1..8`) and B2C (`Tags 1..9`) structural TLV QR payloads (non-ECDSA structural pre-check, including Tag 2 `/^[3][0-9]{13}[3]$/`); bare corporate VAT TINs in prose can be hard-denied opt-in via `denyBareZatcaTin: true`.
  - **NCA ECC-2:2024 & OWASP Guards:** Intercepts credential leaks, audit tampering, prompt injection (with bilingual EN/AR clause-local negation parity and fail-closed punctuation/adversative resets), and shell/SSRF exfiltration payloads deterministically (`0 ms` GPU).
  - **Reusable Authorization-Scope Rules (`createCidrScopeRule` & `createUtcWindowRule`):** Enforces `BigInt` IPv4/IPv6 CIDR containment (with POSIX `inet_aton` octal/hex/uint32 IPv4 normalization, protected CIDR/indicator blocks, and fail-closed metadata/nested-URL inspection) and strict ISO-8601 UTC authorization windows with tightening-only metadata overrides.
- **`createDecisionRiskGate` & `createOodDriftMonitor`:** Combines deterministic hard-deny rules, OOD manifold abstention / trap spheres, conformal non-singleton checks, and confidence thresholds (`allow` / `stepUp` / `deny`), paired with `createOodDriftMonitor()` (default `warnP95DistanceRatio: 1.05`, `criticalP95DistanceRatio: 1.15`).
- **`redactUnmaskedPii`, `ShadowOverrideLogger`, & `verifyMlDsa65`:** Redacts natural-person PII (with decimal-boundary-safe Luhn card matching excluding floats while preserving sentence-ending periods; pass `{ includeCorporateTin: true }` for corporate ZATCA VAT TINs `/^[3][0-9]{13}[3]$/`); requires `hashSalt` of at least `MIN_SHADOW_HASH_SALT_LENGTH` (`32` characters) unless `allowUnsaltedHash: true` is passed for ephemeral tests; and supports keyed `hmac-sha256`, `ed25519`, and hybrid `ed25519+ml-dsa-65` post-quantum audit signing/verification via pure-TS NIST FIPS 204 `verifyMlDsa65()` (`ML_DSA_65_PUBLIC_KEY_BYTES = 1952`, `ML_DSA_65_SIGNATURE_BYTES = 3309`) with fail-closed downgrade rejection in `verifyAuditLogLines()`.

---

## Usage Example

```ts
import {
  createComplianceRulePack,
  createDecisionRiskGate,
  redactUnmaskedPii,
} from '@j-tech-sa/decision-taac';

const rules = createComplianceRulePack({ preset: 'gcc_and_global' });
const riskGate = createDecisionRiskGate({
  singletonConfidenceThreshold: 0.6,
});

// hashSalt MUST be >= 32 characters (e.g., sourced from a secret manager / env var)
const hashSalt =
  process.env.J_DECISION_SHADOW_HASH_SALT ?? '0123456789abcdef0123456789abcdef';

const redacted = redactUnmaskedPii('Review support case without leaking personal IDs.', {
  hashSalt,
  includeCorporateTin: true,
});

console.log(rules.length, typeof riskGate.evaluate, redacted.text);
```

---

## Ecosystem Integration (Optional `J-TaaC` & `J-Airlock` Pairing)

`@j-tech-sa/decision-taac` runs **100% standalone** with `0` third-party runtime dependencies and `0` mandatory dependency on `J-TaaC`, `J-Sigma`, `J-Airlock`, `J-Agent`, or `J-Cyber` (its name reflects optional compatibility with `J-TaaC`, not a dependency on `@j-tech-sa/taac`).

When you want to compose the wider **`J-Tech`** open-source spine — **Sense ([`J-Sigma`](https://github.com/J-Tech-sa/J-Sigma)) → Decide (`J-Decision`) → Act ([`J-TaaC`](https://github.com/J-Tech-sa/J-TaaC))**, unified in Two-Door **[`J-Airlock`](https://github.com/J-Tech-sa/J-Airlock)** — `@j-tech-sa/decision-taac` pairs cleanly with [`J-TaaC`](https://github.com/J-Tech-sa/J-TaaC) (`@j-tech-sa/taac`) for reversible mutating tool execution (`dryRun -> execute -> undo`), optimistic TOCTOU locks, REST/OpenAPI `3.1`, progressive MCP, and Auto-UI, and with [`J-Airlock`](https://github.com/J-Tech-sa/J-Airlock) (`@j-tech-sa/airlock`) for Two-Door egress/tool airlocking and `.jflight` post-quantum Proof Packs.
