# `@j-tech-sa/decision-taac`

Zero-dependency compliance, deterministic risk gating, Saudi PDPL Article 29 PII redaction, ZATCA Phase-2 Tags `1..9` structural validation, NCA ECC-2:2024 controls, OWASP prompt/shell guards, and salted shadow-override logging for **`J-Decision`**.

- **Zero Third-Party Runtime Dependencies**
- **Fail-Closed Salted Hashing (`hashSalt.length >= 32`):** Protects raw PII across logs & audit streams
- **Registry:** [npm `@j-tech-sa/decision-taac`](https://www.npmjs.com/package/@j-tech-sa/decision-taac) (`v1.0.0`, published with Sigstore provenance)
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
  - **NCA ECC-2:2024 & OWASP Guards:** Intercepts credential leaks, audit tampering, prompt injection, and shell/SSRF exfiltration payloads deterministically (`0 ms` GPU).
- **`createDecisionRiskGate`:** Combines deterministic hard-deny rules, OOD manifold abstention / trap spheres, conformal non-singleton checks, and confidence thresholds (`allow` / `stepUp` / `deny`).
- **`redactUnmaskedPii` & `ShadowOverrideLogger`:** Redacts natural-person PII before storage or downstream escalation (pass `{ includeCorporateTin: true }` to also redact 15-digit corporate ZATCA VAT TINs `/^[3][0-9]{13}[3]$/`); requires `hashSalt` of at least `MIN_SHADOW_HASH_SALT_LENGTH` (`32` characters), failing closed unless `allowUnsaltedHash: true` is explicitly passed for isolated ephemeral tests.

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

## Ecosystem Integration (Optional J-TaaC Pairing)

`@j-tech-sa/decision-taac` runs strictly standalone with `0` third-party runtime dependencies. When building full-stack applications that need reversible mutating tool execution (`dryRun -> execute -> undo`), optimistic TOCTOU locks, bidirectional `pii_ref` vaults, REST/OpenAPI 3.1, progressive MCP, and Auto-UI, pair **`@j-tech-sa/decision-taac`** with [**`J-TaaC`**](https://github.com/J-Tech-sa/J-TaaC) ([`@j-tech-sa/taac`](https://www.npmjs.com/package/@j-tech-sa/taac)).
