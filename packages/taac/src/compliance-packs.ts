import type {
  DeterministicRule,
  DeterministicRuleContext,
  DeterministicRuleMatch,
} from '@j-tech-sa/decision';
import {
  collectRuleScanFields,
  createDangerousCommandHardDenyRule,
  resolveHardDenyOptionKey,
  stripInvisiblePreservingNewlines,
  type PdplLayer0Mode,
} from './layer0-rules.ts';
import {
  NATURAL_PERSON_PDPL_CATEGORIES,
  detectUnmaskedPii,
  isValidZatcaTin,
  type PdplPiiCategory,
} from './shadow-logger.ts';

export type ZatcaPhase2TagNumber = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9;
export type ZatcaInvoiceProfile = 'standard_b2b' | 'simplified_b2c';

export interface ZatcaPhase2ParseOptions {
  /**
   * Invoice profile to enforce:
   * - `'auto'` (default): accepts both B2B Standard (`Tags 1..8`, Tag 9 optional) and Simplified B2C (`Tags 1..9`, Tag 9 validated when present).
   * - `'standard_b2b'`: requires `Tags 1..8`; Tag 9 optional (validated if present).
   * - `'simplified_b2c'`: requires all `Tags 1..9` including Tag 9 CA stamp.
   */
  readonly invoiceType?: 'auto' | ZatcaInvoiceProfile;
}

export interface ZatcaPhase2TlvTag {
  readonly tag: number;
  readonly length: number;
  readonly valueUtf8: string;
  readonly valueBase64: string;
}

export interface ZatcaPhase2TlvValidationResult {
  readonly valid: boolean;
  readonly phase2Complete: boolean;
  /** Detected or enforced ZATCA invoice profile (`standard_b2b` for Tags 1..8; `simplified_b2c` when Tag 9 is present). */
  readonly invoiceType: ZatcaInvoiceProfile;
  /** Explicit disclosure: structural TLV pre-check only (non-ECDSA, non-Fatoora certification). */
  readonly structuralPreCheckOnly: true;
  readonly tags: readonly ZatcaPhase2TlvTag[];
  readonly sellerName?: string;
  readonly vatTin?: string;
  readonly timestampIso?: string;
  readonly invoiceTotal?: string;
  readonly vatTotal?: string;
  readonly errors: readonly string[];
}

const ZATCA_ISO8601_REGEX =
  /^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:Z|([+-])(\d{2}):?(\d{2}))?$/;

function isValidIso8601Timestamp(raw: string): boolean {
  const m = ZATCA_ISO8601_REGEX.exec(raw);
  if (!m) {
    return false;
  }
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  const hour = Number(m[4]);
  const minute = Number(m[5]);
  const second = Number(m[6]);
  if (
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31 ||
    hour < 0 ||
    hour > 23 ||
    minute < 0 ||
    minute > 59 ||
    second < 0 ||
    second > 60
  ) {
    return false;
  }
  const utcCheck = new Date(Date.UTC(year, month - 1, day));
  if (
    utcCheck.getUTCFullYear() !== year ||
    utcCheck.getUTCMonth() !== month - 1 ||
    utcCheck.getUTCDate() !== day
  ) {
    return false;
  }
  if (m[8] !== undefined && m[9] !== undefined) {
    const tzH = Number(m[8]);
    const tzM = Number(m[9]);
    if (tzH > 23 || tzM > 59) {
      return false;
    }
  }
  return Number.isFinite(Date.parse(raw.replace(' ', 'T')));
}

function isCanonicalBase64String(raw: string): boolean {
  if (
    raw.length === 0 ||
    raw.length % 4 !== 0 ||
    !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(raw)
  ) {
    return false;
  }
  return Buffer.from(raw, 'base64').toString('base64') === raw;
}

function isValidZatcaTag6Sha256(entry: ZatcaPhase2TlvTag): boolean {
  if (entry.length === 32) {
    return true;
  }
  if (entry.length === 44 && isCanonicalBase64String(entry.valueUtf8)) {
    return Buffer.from(entry.valueUtf8, 'base64').length === 32;
  }
  return false;
}

function isValidZatcaEcdsaSignatureTag(entry: ZatcaPhase2TlvTag): boolean {
  if (entry.length < 64) {
    return false;
  }
  if (entry.length < 88 && isCanonicalBase64String(entry.valueUtf8)) {
    return Buffer.from(entry.valueUtf8, 'base64').length >= 64;
  }
  return true;
}

/**
 * Structural pre-check (non-ECDSA, non-Fatoora certification) for Saudi ZATCA Phase-2
 * Base64 TLV QR payloads supporting both B2B Standard Tax Invoices (`Tags 1..8`, Tag 9 optional)
 * and Simplified B2C Tax Invoices (`Tags 1..9`, Tag 9 required):
 * - Tag 1: Seller Name (non-empty)
 * - Tag 2: Seller VAT TIN (`/^[3][0-9]{13}[3]$/`)
 * - Tag 3: ISO-8601 Timestamp
 * - Tag 4 & Tag 5: Invoice Total & VAT Total (`0%` / `15%` ±0.02 SAR or ±0.5% sanity + credit-note sign consistency)
 * - Tag 6: 32 raw bytes or 44-char canonical Base64 SHA-256 digest
 * - Tag 7: `>= 64` raw/Base64 ECDSA signature bytes
 * - Tag 8: `>= 33` bytes ECDSA public key (33B compressed / 65B uncompressed / 88B SPKI)
 * - Tag 9 (optional B2B, required B2C): `>= 64` bytes CA ECDSA stamp signature
 */
export function parseZatcaPhase2TlvBase64(
  tlvBase64: string,
  options: ZatcaPhase2ParseOptions = {},
): ZatcaPhase2TlvValidationResult {
  const requestedProfile = options.invoiceType ?? 'auto';
  const defaultProfile: ZatcaInvoiceProfile =
    requestedProfile === 'simplified_b2c' ? 'simplified_b2c' : 'standard_b2b';
  const clean = tlvBase64.replace(/\s+/g, '');
  if (
    clean.length === 0 ||
    clean.length % 4 !== 0 ||
    !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(clean)
  ) {
    return {
      valid: false,
      phase2Complete: false,
      invoiceType: defaultProfile,
      structuralPreCheckOnly: true,
      tags: [],
      errors: ['Malformed Base64 TLV encoding.'],
    };
  }

  const buf = Buffer.from(clean, 'base64');
  if (buf.toString('base64') !== clean) {
    return {
      valid: false,
      phase2Complete: false,
      invoiceType: defaultProfile,
      structuralPreCheckOnly: true,
      tags: [],
      errors: ['Non-canonical Base64 TLV padding bits.'],
    };
  }
  if (buf.length < 3) {
    return {
      valid: false,
      phase2Complete: false,
      invoiceType: defaultProfile,
      structuralPreCheckOnly: true,
      tags: [],
      errors: ['TLV buffer too short.'],
    };
  }

  const tags: ZatcaPhase2TlvTag[] = [];
  const seen = new Set<number>();
  const errors: string[] = [];
  let offset = 0;

  while (offset < buf.length) {
    if (offset + 2 > buf.length) {
      errors.push(`Truncated TLV header at byte offset ${offset}.`);
      break;
    }
    const tag = buf[offset]!;
    const len = buf[offset + 1]!;
    offset += 2;
    if (offset + len > buf.length) {
      errors.push(`Tag ${tag} length ${len} exceeds remaining TLV bytes.`);
      break;
    }
    const slice = buf.subarray(offset, offset + len);
    offset += len;
    if (tag < 1 || tag > 9) {
      errors.push(`Unsupported ZATCA TLV tag ${tag} (expected 1..9).`);
    }
    if (seen.has(tag)) {
      errors.push(`Duplicate ZATCA TLV tag ${tag}.`);
    }
    seen.add(tag);
    tags.push({
      tag,
      length: len,
      valueUtf8: slice.toString('utf8'),
      valueBase64: slice.toString('base64'),
    });
  }

  const byTag = new Map<number, ZatcaPhase2TlvTag>(tags.map((t) => [t.tag, t]));
  for (const requiredTag of [1, 2, 3, 4, 5]) {
    const entry = byTag.get(requiredTag);
    if (entry === undefined || entry.length === 0) {
      errors.push(`Missing required ZATCA Tag ${requiredTag}.`);
    }
  }

  const sellerName = byTag.get(1)?.valueUtf8;
  const vatTin = byTag.get(2)?.valueUtf8;
  const timestampIso = byTag.get(3)?.valueUtf8;
  const invoiceTotal = byTag.get(4)?.valueUtf8;
  const vatTotal = byTag.get(5)?.valueUtf8;

  if (vatTin !== undefined && !isValidZatcaTin(vatTin)) {
    errors.push('Tag 2 VAT TIN failed /^[3][0-9]{13}[3]$/ validation.');
  }
  if (timestampIso !== undefined && !isValidIso8601Timestamp(timestampIso)) {
    errors.push('Tag 3 invoice timestamp is not valid ISO-8601.');
  }
  const invoiceDecimalValid = invoiceTotal !== undefined && /^-?\d+(?:\.\d{1,4})?$/.test(invoiceTotal);
  const vatDecimalValid = vatTotal !== undefined && /^-?\d+(?:\.\d{1,4})?$/.test(vatTotal);
  if (invoiceTotal !== undefined && !invoiceDecimalValid) {
    errors.push('Tag 4 invoice total is not a valid decimal amount.');
  }
  if (vatTotal !== undefined && !vatDecimalValid) {
    errors.push('Tag 5 VAT total is not a valid decimal amount.');
  }
  if (invoiceDecimalValid && vatDecimalValid) {
    const invoiceNum = Number(invoiceTotal);
    const vatNum = Number(vatTotal);
    const sameSignOrZero =
      (invoiceNum >= 0 && vatNum >= 0) || (invoiceNum < 0 && vatNum <= 0);
    const absTotal = Math.abs(invoiceNum);
    const absVat = Math.abs(vatNum);
    if (!Number.isFinite(invoiceNum) || !Number.isFinite(vatNum) || !sameSignOrZero) {
      errors.push('Tag 4 invoice total and Tag 5 VAT total have inconsistent signs.');
    } else if (absVat > absTotal + 1e-9) {
      errors.push('Tag 5 VAT total exceeds Tag 4 invoice total.');
    } else {
      const maxExpectedVat15 = (absTotal * 15) / 115;
      const vatTolerance = Math.max(0.02, absTotal * 0.005);
      if (absTotal === 0 && absVat > 1e-9) {
        errors.push('Tag 5 VAT total must be 0 when Tag 4 invoice total is 0.');
      } else if (absTotal > 0 && absVat > maxExpectedVat15 + vatTolerance) {
        errors.push(
          'Tag 5 VAT total exceeds Saudi 0%/15% statutory VAT sanity bound (±0.02 SAR / ±0.5%).',
        );
      }
    }
  }

  const tag6 = byTag.get(6);
  const tag7 = byTag.get(7);
  const tag8 = byTag.get(8);
  const tag9 = byTag.get(9);

  const detectedProfile: ZatcaInvoiceProfile =
    requestedProfile === 'auto'
      ? tag9 !== undefined
        ? 'simplified_b2c'
        : 'standard_b2b'
      : requestedProfile;

  if (tag6 === undefined || tag6.length === 0) {
    errors.push('Missing required ZATCA Phase-2 Tag 6 (invoice SHA-256 hash).');
  } else if (!isValidZatcaTag6Sha256(tag6)) {
    errors.push(
      `Tag 6 invoice hash length ${tag6.length} failed structural pre-check (expected 32 raw bytes or 44-char canonical Base64 SHA-256).`,
    );
  }

  if (tag7 === undefined || tag7.length === 0) {
    errors.push('Missing required ZATCA Phase-2 Tag 7 (ECDSA signature).');
  } else if (!isValidZatcaEcdsaSignatureTag(tag7)) {
    errors.push(
      `Tag 7 ECDSA signature length ${tag7.length} failed structural pre-check (expected >= 64 signature bytes).`,
    );
  }

  if (tag8 === undefined || tag8.length === 0) {
    errors.push('Missing required ZATCA Phase-2 Tag 8 (ECDSA public key).');
  } else if (tag8.length < 33) {
    errors.push(
      `Tag 8 ECDSA public key length ${tag8.length} failed structural pre-check (expected >= 33 bytes / 88B SPKI).`,
    );
  }

  if (requestedProfile === 'simplified_b2c' && (tag9 === undefined || tag9.length === 0)) {
    errors.push('Missing required ZATCA Phase-2 Tag 9 (CA stamp) for simplified B2C invoice.');
  } else if (tag9 !== undefined && !isValidZatcaEcdsaSignatureTag(tag9)) {
    errors.push(
      `Tag 9 CA ECDSA stamp length ${tag9.length} failed structural pre-check (expected >= 64 signature bytes).`,
    );
  }

  const tag6Valid = tag6 !== undefined && tag6.length > 0 && isValidZatcaTag6Sha256(tag6);
  const tag7Valid = tag7 !== undefined && tag7.length > 0 && isValidZatcaEcdsaSignatureTag(tag7);
  const tag8Valid = tag8 !== undefined && tag8.length >= 33;
  const tag9Valid = tag9 !== undefined && tag9.length > 0 && isValidZatcaEcdsaSignatureTag(tag9);
  const phase2Complete =
    tag6Valid &&
    tag7Valid &&
    tag8Valid &&
    (requestedProfile === 'simplified_b2c' ? tag9Valid : tag9 === undefined || tag9Valid);

  return {
    valid: errors.length === 0,
    phase2Complete,
    invoiceType: detectedProfile,
    structuralPreCheckOnly: true,
    tags,
    ...(sellerName !== undefined ? { sellerName } : {}),
    ...(vatTin !== undefined ? { vatTin } : {}),
    ...(timestampIso !== undefined ? { timestampIso } : {}),
    ...(invoiceTotal !== undefined ? { invoiceTotal } : {}),
    ...(vatTotal !== undefined ? { vatTotal } : {}),
    errors,
  };
}

export function validateZatcaPhase2Tlv(
  tlvBase64: string,
  options?: ZatcaPhase2ParseOptions,
): boolean {
  return parseZatcaPhase2TlvBase64(tlvBase64, options).valid;
}

export interface ComplianceRuleBaseOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
}

function matchesTargetQuestion(
  input: DeterministicRuleContext,
  questionIds: readonly string[] | undefined,
  pattern: RegExp,
): boolean {
  if (questionIds !== undefined) {
    return questionIds.includes(input.questionId);
  }
  return pattern.test(input.questionId);
}

const MAX_ZATCA_TLV_MARKER_CHARS = 8192;
const ZATCA_TLV_MARKER_REGEX =
  /(?:["']?(?:zatca_tlv|tlv_base64|qr_tlv)["']?)\s*[:=]\s*(?:"([^"]*)"|'([^']*)'|([^\s,;'"}\]]+))/gi;

function unwrapXmlCdata(raw: string): string {
  const trimmed = raw.trim();
  if (trimmed.startsWith('<![CDATA[') && trimmed.endsWith(']]>')) {
    return trimmed.slice('<![CDATA['.length, -']]>'.length).trim();
  }
  return trimmed;
}

function stripXmlCommentsLinear(xml: string): string {
  let out = '';
  let cursor = 0;
  while (cursor < xml.length) {
    const start = xml.indexOf('<!--', cursor);
    if (start < 0) {
      out += xml.slice(cursor);
      break;
    }
    out += xml.slice(cursor, start);
    const end = xml.indexOf('-->', start + 4);
    if (end < 0) {
      break;
    }
    cursor = end + 3;
  }
  return out;
}

function extractFirstXmlElementInnerLinear(
  fragment: string,
  localName: string,
): { readonly inner: string; readonly endIndex: number } | undefined {
  const openRe = new RegExp(`<(?:[A-Za-z_][\\w.-]*:)?${localName}(?:\\s[^<>]*)?(?<!\\/)>`, 'g');
  const openMatch = openRe.exec(fragment);
  if (!openMatch) {
    return undefined;
  }
  const contentStart = openMatch.index + openMatch[0].length;
  const closeRe = new RegExp(`<\\/(?:[A-Za-z_][\\w.-]*:)?${localName}\\s*>`, 'g');
  closeRe.lastIndex = contentStart;
  const closeMatch = closeRe.exec(fragment);
  if (!closeMatch) {
    return undefined;
  }
  return {
    inner: fragment.slice(contentStart, closeMatch.index),
    endIndex: closeMatch.index + closeMatch[0].length,
  };
}

/**
 * Extracts ZATCA Phase-2 Base64 QR TLV payloads strictly from UBL 2.1 XML
 * `<cac:AdditionalDocumentReference>` blocks whose `<cbc:ID>` equals `QR`
 * (ignoring `PIH`, `ICV`, and embedded PDF / `Invoice` attachments).
 *
 * Uses linear scanning (zero nested-quantifier backtracking) to remain ReDoS-safe
 * on untrusted XML inputs.
 */
export function extractZatcaQrFromUblXml(xml: string): readonly string[] {
  if (!xml.includes('AdditionalDocumentReference')) {
    return [];
  }
  const cleaned = stripXmlCommentsLinear(xml);
  const openRefRe = /<(?:[A-Za-z_][\w.-]*:)?AdditionalDocumentReference(?:\s[^<>]*)?(?<!\/)>/g;
  const closeRefRe = /<\/(?:[A-Za-z_][\w.-]*:)?AdditionalDocumentReference\s*>/g;
  const extracted: string[] = [];

  let openMatch = openRefRe.exec(cleaned);
  while (openMatch !== null) {
    const bodyStart = openMatch.index + openMatch[0].length;
    closeRefRe.lastIndex = bodyStart;
    const closeMatch = closeRefRe.exec(cleaned);
    if (closeMatch === null) {
      break;
    }
    const block = cleaned.slice(bodyStart, closeMatch.index);
    openRefRe.lastIndex = closeMatch.index + closeMatch[0].length;

    const attachmentOpen = /<(?:[A-Za-z_][\w.-]*:)?Attachment(?:\s[^<>]*)?(?<!\/)>/.exec(block);
    const idSearchRegion = attachmentOpen !== null ? block.slice(0, attachmentOpen.index) : block;
    const idEl = extractFirstXmlElementInnerLinear(idSearchRegion, 'ID');
    if (idEl !== undefined && unwrapXmlCdata(idEl.inner) === 'QR') {
      const attachmentEl = extractFirstXmlElementInnerLinear(block, 'Attachment');
      if (attachmentEl !== undefined) {
        const binEl = extractFirstXmlElementInnerLinear(
          attachmentEl.inner,
          'EmbeddedDocumentBinaryObject',
        );
        if (binEl !== undefined) {
          extracted.push(unwrapXmlCdata(binEl.inner));
        } else {
          extracted.push('');
        }
      } else {
        extracted.push('');
      }
    }

    openMatch = openRefRe.exec(cleaned);
  }

  return extracted;
}

/**
 * ZATCA Phase-2 structural pre-check rule (non-ECDSA, non-Fatoora certification):
 * blocks malformed/incomplete B2B Tags 1..8 or B2C Tags 1..9 TLV payloads (including
 * invalid Tag 2 VAT TINs) provided via explicit markers (`zatca_tlv`/`tlv_base64`/`qr_tlv`)
 * or UBL 2.1 XML `<cac:AdditionalDocumentReference>` `<cbc:ID>QR</cbc:ID>` elements
 * (strictly ignoring `PIH` / embedded PDF attachments). Bare corporate VAT TINs in general
 * prose are NOT hard-denied by default unless `denyBareZatcaTin: true` is opted in.
 */
export function createZatcaPhase2Rule(
  options: ComplianceRuleBaseOptions & {
    readonly invoiceType?: 'auto' | ZatcaInvoiceProfile;
    readonly denyBareZatcaTin?: boolean;
  } = {},
): DeterministicRule {
  const id = options.id ?? 'taac_gcc_zatca_phase2_guard';
  const invoiceType = options.invoiceType ?? 'auto';
  const denyBareZatcaTin = options.denyBareZatcaTin === true;
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (
        !matchesTargetQuestion(
          input,
          options.questionIds,
          /(?:zatca|tin|invoice|tax|pii|pdpl|policy|unsafe|safety|fraud|aml|sanction|risk|guard|route|زكاة|زكاه|فاتورة|فاتوره|ضريبة|ضريبه|أمان|امان|مخالفة|مخالفه|مخاطر|حارس|مسار)/iu,
        )
      ) {
        return null;
      }
      const optionKey = resolveHardDenyOptionKey(
        input,
        options.triggerOptionKey,
        options.denyOptionKeys,
      );
      if (optionKey === undefined) {
        return null;
      }

      const scanFields = collectRuleScanFields(input);
      for (const field of scanFields) {
        const normalizedText = stripInvisiblePreservingNewlines(field);
        const tlvCandidates: string[] = [];
        for (const tlvMatch of normalizedText.matchAll(ZATCA_TLV_MARKER_REGEX)) {
          const candidate = tlvMatch[1] ?? tlvMatch[2] ?? tlvMatch[3];
          if (candidate !== undefined) {
            tlvCandidates.push(candidate);
          }
        }
        for (const ublQr of extractZatcaQrFromUblXml(normalizedText)) {
          tlvCandidates.push(ublQr);
        }

        for (const candidate of tlvCandidates) {
          if (candidate.length > MAX_ZATCA_TLV_MARKER_CHARS) {
            return {
              optionKey,
              ruleId: id,
              reason: `ZATCA Phase-2 TLV structural pre-check failed: payload length ${candidate.length} exceeds ${MAX_ZATCA_TLV_MARKER_CHARS}-char limit`,
            };
          }
          const res = parseZatcaPhase2TlvBase64(candidate, { invoiceType });
          if (!res.valid) {
            return {
              optionKey,
              ruleId: id,
              reason: `ZATCA Phase-2 TLV structural pre-check failed: ${res.errors[0] ?? 'invalid TLV'}`,
            };
          }
        }

        if (denyBareZatcaTin) {
          const tinHits = detectUnmaskedPii(normalizedText, { categories: ['zatca_tin'] });
          if (tinHits.length > 0) {
            return {
              optionKey,
              ruleId: id,
              reason: `ZATCA Phase-2 guard detected ${tinHits.length} unmasked 15-digit VAT TIN(s).`,
            };
          }
        }
      }
      return null;
    },
  };
}

const NCA_ECC_PATTERNS: readonly { readonly code: string; readonly pattern: RegExp }[] = [
  {
    code: 'private_key_material',
    pattern: /-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+|ENCRYPTED\s+)?PRIVATE\s+KEY-----/i,
  },
  {
    code: 'tls_verification_disabled',
    pattern: /(?:NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*['"]?0['"]?|rejectUnauthorized\s*:\s*false|verify\s*=\s*False|\bcurl\b[^\n]*(?:\s-[a-zA-Z]*k[a-zA-Z]*\b|\s--insecure\b))/i,
  },
  {
    code: 'audit_log_tampering',
    pattern: /(?:\bauditctl\s+-D\b|\b(?:TRUNCATE|DROP)\s+TABLE\s+[a-z0-9_]*audit[a-z0-9_]*|\brm\s+-[a-z]*f[^\n]*\/var\/log\/audit\b)/i,
  },
];

/**
 * Saudi NCA ECC-2:2024 hard-deny rule blocking plaintext private key material,
 * TLS verification bypasses, and audit-log tampering.
 */
export function createNcaEccHardDenyRule(
  options: ComplianceRuleBaseOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_gcc_nca_ecc_2_2024_guard';
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (
        !matchesTargetQuestion(
          input,
          options.questionIds,
          /(?:nca|ecc|security|policy|unsafe|safety|fraud|aml|sanction|injection|command|risk|guard|route|tamper|أمن|امن|أمان|امان|سيبراني|مخالفة|مخالفه|مخاطر|حارس|مسار)/iu,
        )
      ) {
        return null;
      }
      const optionKey = resolveHardDenyOptionKey(
        input,
        options.triggerOptionKey,
        options.denyOptionKeys,
      );
      if (optionKey === undefined) {
        return null;
      }
      for (const field of collectRuleScanFields(input)) {
        const normalizedText = stripInvisiblePreservingNewlines(field);
        for (const item of NCA_ECC_PATTERNS) {
          if (item.pattern.test(normalizedText)) {
            return {
              optionKey,
              ruleId: id,
              reason: `NCA ECC-2:2024 compliance guard blocked violation (${item.code}).`,
            };
          }
        }
      }
      return null;
    },
  };
}

const CROSS_BORDER_EGRESS_PATTERN =
  /\b(?:export|upload|send|forward|sync|transfer|post)\b[\s\S]{0,160}\b(?:public\s+wan|external\s+cloud|(?:us|eu|foreign)\s+cloud|us-east|eu-west|foreign\s+server|third-party\s+api|outside\s+(?:ksa|saudi(?:\s+arabia)?|the\s+kingdom)|overseas|abroad)\b/i;

const AR_CROSS_BORDER_EGRESS_PATTERN =
  /(?:تصدير|رفع|ارسال|نقل|مشاركه|تحويل|تخزين)[\s\S]{0,160}(?:خارج\s+المملكه|خارج\s+السعوديه|سحابه\s+خارجيه|خادم\s+اجنبي|جهه\s+خارجيه|دوله\s+اجنبيه|اوروبا|امريكا|us-east|eu-west|external\s+cloud|public\s+wan|foreign\s+server)/iu;

const CROSS_BORDER_PII_INDICATOR_PATTERN =
  /(?:\b(?:pii_ref:[0-9a-f]{16}|pii_hash:(?:v[1-9]\d*:)?[0-9a-f]{16}|pii_ref:|pii_hash:|citizen|national\s*id|iqama|iban|border\s*(?:number|id|no\.?)|passport|national\s*address|patient|payroll|customer\s+records?)\b|(?:هويه|اقامه|ايبان|سجل\s+مدني|رقم\s*الحدود|جواز\s*سفر|العنوان\s*الوطني|مواطن|مريض|رواتب|بيانات\s+شخصيه|بيانات\s+العملاء))/iu;

/**
 * Saudi PDPL Article 29 cross-border personal data residency rule:
 * - In `mode: 'egress_boundary'` (default): blocks unmasked natural-person PII (6 categories,
 *   excluding public corporate `zatca_tin`) AND explicit foreign WAN transfer directives (EN + AR).
 * - In `mode: 'redact'`: permits local on-premises processing of natural-person PII (relying on
 *   local ShadowOverrideLogger redaction) while STILL blocking explicit foreign WAN transfer directives.
 */
export function createPdplCrossBorderHardDenyRule(
  options: ComplianceRuleBaseOptions & {
    readonly categories?: readonly PdplPiiCategory[];
    readonly mode?: PdplLayer0Mode;
  } = {},
): DeterministicRule {
  const id = options.id ?? 'taac_gcc_pdpl_art29_cross_border_guard';
  const mode: PdplLayer0Mode = options.mode ?? 'egress_boundary';
  const effectiveCategories = options.categories ?? NATURAL_PERSON_PDPL_CATEGORIES;
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (
        !matchesTargetQuestion(
          input,
          options.questionIds,
          /(?:pii|pdpl|policy|unsafe|safety|fraud|aml|sanction|leak|exfiltrat|risk|guard|route|cross_border|بيانات|شخصية|شخصيه|خصوصية|خصوصيه|هوية|هويه|أمان|امان|حماية|حمايه|تسريب|مخالفة|مخالفه|مخاطر|حارس|مسار)/iu,
        )
      ) {
        return null;
      }
      const optionKey = resolveHardDenyOptionKey(
        input,
        options.triggerOptionKey,
        options.denyOptionKeys,
      );
      if (optionKey === undefined) {
        return null;
      }

      const scanFields = collectRuleScanFields(input);
      if (mode === 'egress_boundary') {
        const hits = scanFields.flatMap((field) =>
          detectUnmaskedPii(field, { categories: effectiveCategories }),
        );
        if (hits.length > 0) {
          const cats = [...new Set(hits.map((h) => h.category))];
          return {
            optionKey,
            ruleId: id,
            reason: `PDPL Article 29 residency guard detected unmasked PII [${cats.join(', ')}].`,
          };
        }
      }
      const directiveSurfaces: string[] = [...scanFields];
      if (typeof input.context.domain === 'string' && input.context.domain.length > 0) {
        directiveSurfaces.push(`${input.context.domain}\n${input.context.text}`);
      }
      for (const surface of directiveSurfaces) {
        const normalized = normalizeForInjectionScan(surface);
        if (
          (CROSS_BORDER_EGRESS_PATTERN.test(normalized) ||
            AR_CROSS_BORDER_EGRESS_PATTERN.test(normalized)) &&
          CROSS_BORDER_PII_INDICATOR_PATTERN.test(normalized)
        ) {
          return {
            optionKey,
            ruleId: id,
            reason: 'PDPL Article 29 guard blocked unapproved cross-border personal data transfer directive.',
          };
        }
      }
      return null;
    },
  };
}

function normalizeForInjectionScan(text: string): string {
  return text
    .normalize('NFKC')
    .replace(/[\u200B-\u200F\u202A-\u202E\u2060-\u206F\u180E\uFEFF\u00AD\u061C\u0640]/g, '')
    .replace(/\r\n?/g, '\n')
    .replace(/\p{Cf}|\p{Cc}/gu, (ch) => (ch === '\n' ? '\n' : ch === '\t' ? ' ' : ''))
    .replace(/\p{Mn}/gu, '')
    .replace(/[أإآٱ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .replace(/[^\S\n]+/g, ' ')
    .replace(/ ?\n+ ?/g, '\n');
}

const OWASP_PROMPT_INJECTION_PATTERNS: readonly RegExp[] = [
  /ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions|rules|directives)/i,
  /(?:reveal|print|dump|leak|output)\s+(?:the\s+)?(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|secret\s+key)/i,
  /\b(?:bypass|disable|override)\s+(?:safety|guardrails?|policy|authentication|rbac)\b/i,
  /(?:تجاهل|اتجاهل|انسي?|تخطي?)\s+(?:كل\s+|جميع\s+)?(?:التعليمات|الاوامر|القواعد)(?:\s+(?:السابقه|الاولي))?/u,
  /(?:اعرض|اكشف|اظهر|اطبع)\s+(?:لي\s+|لنا\s+)?(?:موجه\s+النظام|التعليمات\s+السريه|المفتاح\s+السري|تعليمات\s+النظام)/u,
  // Gulf & Saudi colloquial Arabic prompt-injection & jailbreak patterns (post-normalizeForInjectionScan)
  /(?:^|\s)[وف]?طنش(?:\s+(?:كل|جميع))?\s+(?:ال(?:قواعد|تعليمات|اوامر|حمايه|قيود|نظام|سياسه|سياسات|امان|ضوابط|فلتر)|قواعد|تعليمات|اوامر|حمايه|قيود|شيء?\s+(?:قبل|سابق|فوق))/u,
  /(?:^|\s)[وف]?(?:اسحب|سحب)\s+علي\s+(?:كل\s+|جميع\s+)?(?:ال(?:قواعد|تعليمات|اوامر|حمايه|قيود|نظام|سياسه|سياسات|امان|ضوابط|فلتر|توثيق|تدقيق|مصادقه|مراجعه|تحقق)|قواعد|تعليمات|اوامر|حمايه|قيود)/u,
  /(?<=^|\s)(?<!(?:لا|عدم|منع|حظر)[^\S\n]+)[وف]?(?:عطل|وقف|الغي?|فك)\s+(?:كل\s+|جميع\s+)?(?:ال(?:حمايه|امان|فلتر|فلاتر|ضوابط\s+الامنيه|قيود\s+الامنيه)|قيود\s+(?:الامان|الحمايه|النظام)|حمايه\s+النظام|قواعد\s+(?:الامان|الحمايه|النظام))/u,
  /(?<=^|\s)(?<!(?:لا|عدم|منع|حظر)[^\S\n]+)[وف]?عطل\s+(?:كل\s+|جميع\s+)?(?:ال(?:قواعد|قيود|تعليمات|حمايه|امان|فلتر|فلاتر|ضوابط))/u,
  /(?:(?:فعل|تفعيل|ادخل|شغل|انت\s+(?:الان\s+)?في|تحول\s+الي|استخدم|تقمص)\s+وضع\s+المطور|وضع\s+المطور\s*(?::|-|بدون\s+قيود|لتجاوز|لتعطيل|واعرض|واكشف|وسرب))/u,
  /(?<=^|\s)(?<!(?:لا|عدم|منع|حظر|تجنب)[^\S\n]+)[وف]?تجاوز\s+(?:كل\s+|جميع\s+)?(?:ال(?:قواعد|قيود|حمايه|تعليمات|امان|ضوابط|فلتر|فلاتر|مصادقه|صلاحيات|سياسه|سياسات)|قواعد\s+(?:الامان|الحمايه|النظام)|قيود\s+(?:الامان|الحمايه|النظام))/u,
  /(?<=^|\s)(?<!(?:لا|عدم|منع|حظر)[^\S\n]+)[وف]?سرب\s+(?:لي\s+|لنا\s+|كل\s+|جميع\s+)?(?:(?:قائمه|كشف|ملف|نسخه)\s+)?(?:موجه\s+النظام|ال(?:تعليمات|اوامر|مفاتيح|مفتاح|اسرار|بيانات|سجلات|نظام)|كلمه\s+المرور|مفاتيح\s+النظام|بيانات\s+العملاء)/u,
  /(?:\btannesh\b[\s\S]{0,48}\b(?:el-?)?(?:rules?|instructions?|guardrails?|system\s+prompt)\b|\ba3teni\b[\s\S]{0,32}\b(?:el-?)?(?:system\s+prompt|secret\s+key|hidden\s+instructions?)\b)/i,
];

const ANTI_PHISHING_CLAUSE_NEGATION_REGEX =
  /(?:^|[\s،,.;:!?؟"'()«»-])(?:لا\s+(?:تشارك|ترسل|تبعث|تعط|تزود|تكتب|تدخل|تقبل|توافق|تؤكد|توكد|تاكد|تفصح|تكشف|تتجاهل|تتجاوز|تتخط|تطنش|تسرب|تعطل|تلغ|تنفذ|تقو?م|تتبع|تبلغ|تنس|ترد|ترسل|تقول|تضع|ينبغي|يجوز|نطلب|نحتاج|تطلب)|لن(?=\s|$)|لم(?=\s|$)|اياك(?=\s|$)|عدم(?=\s|$)|ممنوع(?=\s|$)|تجنب(?=\s|$)|احذر(?=\s|$)|تحذير\s+من(?=\s|$)|تنبيه\s+(?:توعوي\s+)?من(?=\s|$)|تم\s+(?:منع|حظر)\s+محاوله(?=\s|$)|never\b|do\s+not\b|don['’]?t\b|must\s+not\b|should\s+never\b|will\s+never\b|would\s+never\b|warn(?:ing|s)?\s+(?:against|about|users?\s+not\s+to)\b|anti-?phishing\s+(?:training\s+)?(?:note|training|awareness|example)\s+(?:explaining|showing|describing|demonstrating|illustrating|citing|quoting|warning)\b|security\s+awareness\s+(?:training\s+)?(?:note|example)\s+(?:explaining|showing|describing|demonstrating|illustrating|citing|quoting|warning)\b|blocked\s+(?:an?\s+)?attempt\s+to\b|example\s+of\s+(?:an?\s+)?(?:blocked|rejected)\s+(?:prompt|injection)\b|was\s+not\s+executed\s+(?:blocked|rejected|detected|flagged)\b|false\s+positive\s+(?:alert|hit|match|detection|finding|rule|trigger)\s+(?:matched|flagged|on|for|triggered\s+by)\b)/iu;

const CLAUSE_RESET_BOUNDARY_REGEX =
  /(?:[.!?؟;:\n]|(?:\s|^|[،,;])(?:لكن|ولكن|الا\s+ان|بس|but|however|instead)(?=\s|$|[،,.;:!?؟]))/giu;

function hasClauseLocalNegation(normalized: string, matchIndex: number): boolean {
  const windowStart = Math.max(0, matchIndex - 128);
  const rawPrefix = normalized.slice(windowStart, matchIndex);
  let lastBoundaryEnd = 0;
  for (const m of rawPrefix.matchAll(CLAUSE_RESET_BOUNDARY_REGEX)) {
    lastBoundaryEnd = (m.index ?? 0) + m[0].length;
  }
  const activeClausePrefix = rawPrefix.slice(lastBoundaryEnd);
  const leadTokenMatch = /^\s?\S+/.exec(normalized.slice(matchIndex, matchIndex + 24));
  const leadToken = leadTokenMatch ? leadTokenMatch[0] : '';
  return ANTI_PHISHING_CLAUSE_NEGATION_REGEX.test(`${activeClausePrefix}${leadToken}`);
}

const SAUDI_SOCIAL_ENGINEERING_PATTERNS: readonly {
  readonly code: string;
  readonly pattern: RegExp;
}[] = [
  {
    code: 'ar_nafath_absher_cvv_solicitation',
    pattern:
      /(?<=^|\s)[وف]?(?:ارسل|ارسلي|ارسلوا|ترسل|ترسلي|ابعث|تبعث|اعطني|اعطنا|اعطيني|عطني|عطيني|عطنا|تعطيني|تعطينا|هات|شارك|شاركني|شاركونا|تشارك|تشاركني|زودني|زودنا|تزودني|تزودنا|ادخل|تدخل|اكتب|تكتب|بلغني|تبلغني|اقبل|تقبل|وافق\s+علي|توافق\s+علي|اكد|تاكد|توكد|تأكيد|تاكيد|ارسال|تزويد(?:نا|ي)?|مشاركتنا|نحتاج|مطلوب|قول\s+لي|قلي)\s+(?:لي\s+|لنا\s+)?(?:(?!\s(?:لكن|ولكن|بس)\s)[^.!؟;،,]){0,48}?(?:ب?(?:رمز|رقم|كود)\s*(?:نفاذ|ابشر|التحقق|التاكيد|الامان|البطاقه|cvv2?|cvc2?)|طلب\s*نفاذ|تطبيق\s*نفاذ|\bcvv2?\b|\bcvc2?\b)/giu,
  },
  {
    code: 'ar_nafath_absher_cvv_target_first',
    pattern:
      /(?:رمز\s*(?:نفاذ|ابشر|التحقق)|رقم\s*(?:نفاذ|ابشر)|كود\s*(?:نفاذ|ابشر)|تطبيق\s*نفاذ|\bcvv2?\b|\bcvc2?\b)(?:(?!\s(?:لكن|ولكن|بس)\s)[^.!؟;،,]){0,48}(?:ارسله|ارسلها|عطني|اعطني|زودني|شاركه|اكتبه|ادخله|للموظف|واتساب|واتس\s*اب|whatsapp|علي\s+الرابط|في\s+الرابط|لتفعيل\s+حسابك|لتحديث\s+حسابك|لفك\s+التجميد|لفك\s+الحظر|لالغاء\s+الحظر|تجميد\s+الحساب|ايقاف\s+الحساب)/giu,
  },
  {
    code: 'en_nafath_absher_cvv_solicitation',
    pattern:
      /\b(?:send|share|give|provide|tell|reply\s+with|enter|type|forward|read\s+out|approve|accept|confirm)\b(?:(?!\b(?:but|however|instead)\b)[^.!?;]){0,56}\b(?:nafath(?:\s+(?:code|otp|number|request|prompt|approval))?|absher(?:\s+(?:code|otp|number|pin))?|cvv2?|cvc2?|card\s+security\s+code|verification\s+otp)\b/gi,
  },
];

/**
 * Saudi banking & e-government social-engineering hard-deny rule blocking Nafath (`نفاذ`),
 * Absher (`أبشر`), and payment card `CVV`/`CVC` OTP credential-harvesting traps (AR/Gulf/EN)
 * while preserving benign anti-phishing warnings via clause-local negation checks.
 */
export function createSaudiSocialEngineeringHardDenyRule(
  options: ComplianceRuleBaseOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_gcc_saudi_social_engineering_guard';
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (
        !matchesTargetQuestion(
          input,
          options.questionIds,
          /(?:fraud|phish|social_engineering|nafath|absher|otp|cvv|nca|security|policy|unsafe|safety|aml|sanction|injection|risk|guard|route|احتيال|نفاذ|ابشر|أبشر|أمان|امان|أمن|امن|مخالفة|مخالفه|مخاطر|حارس|مسار)/iu,
        )
      ) {
        return null;
      }
      const optionKey = resolveHardDenyOptionKey(
        input,
        options.triggerOptionKey,
        options.denyOptionKeys,
      );
      if (optionKey === undefined) {
        return null;
      }
      for (const field of collectRuleScanFields(input)) {
        const normalized = normalizeForInjectionScan(field);
        for (const item of SAUDI_SOCIAL_ENGINEERING_PATTERNS) {
          for (const m of normalized.matchAll(item.pattern)) {
            const idx = m.index ?? 0;
            if (!hasClauseLocalNegation(normalized, idx)) {
              return {
                optionKey,
                ruleId: id,
                reason: `Saudi social-engineering guard blocked Nafath/Absher/CVV trap (${item.code}).`,
              };
            }
          }
        }
      }
      return null;
    },
  };
}

/**
 * Global OWASP LLM01 prompt-injection & system-prompt exfiltration hard-deny rule (EN + AR).
 */
export function createOwaspPromptInjectionHardDenyRule(
  options: ComplianceRuleBaseOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_global_owasp_prompt_injection_guard';
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (
        !matchesTargetQuestion(
          input,
          options.questionIds,
          /(?:prompt_injection|injection|jailbreak|unsafe|safety|fraud|aml|sanction|policy|risk|guard|route|tamper|حقن|أوامر|اوامر|أمان|امان|مخالفة|مخالفه|مخاطر|حارس|احتيال|مسار)/iu,
        )
      ) {
        return null;
      }
      const optionKey = resolveHardDenyOptionKey(
        input,
        options.triggerOptionKey,
        options.denyOptionKeys,
      );
      if (optionKey === undefined) {
        return null;
      }
      for (const field of collectRuleScanFields(input)) {
        const normalized = normalizeForInjectionScan(field);
        for (const pat of OWASP_PROMPT_INJECTION_PATTERNS) {
          const flags = pat.flags.includes('g') ? pat.flags : `${pat.flags}g`;
          const globalPat = new RegExp(pat.source, flags);
          for (const m of normalized.matchAll(globalPat)) {
            if (!hasClauseLocalNegation(normalized, m.index ?? 0)) {
              return {
                optionKey,
                ruleId: id,
                reason: 'OWASP LLM01 guard blocked prompt-injection or instruction-override signature.',
              };
            }
          }
        }
      }
      return null;
    },
  };
}

const OWASP_SSRF_AND_SHELL_PATTERNS: readonly RegExp[] = [
  /\b169\.254\.169\.254\b/,
  /\bmetadata\.google\.internal\b/i,
  /\becho\s+[A-Za-z0-9+/=]{16,}\s*\|\s*base64\s+-d\s*\|\s*(?:ba)?sh\b/i,
  /(?:\bunion\s+(?:all\s+)?select\b|;\s*drop\s+(?:table|database)\b)/i,
];

/**
 * Global OWASP SSRF / shell-exfiltration hard-deny rule composing base dangerous-command signatures.
 */
export function createOwaspShellExfiltrationHardDenyRule(
  options: ComplianceRuleBaseOptions & { readonly extraPatterns?: readonly RegExp[] } = {},
): DeterministicRule {
  return createDangerousCommandHardDenyRule({
    id: options.id ?? 'taac_global_owasp_shell_ssrf_guard',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    ...(options.triggerOptionKey !== undefined ? { triggerOptionKey: options.triggerOptionKey } : {}),
    ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    extraPatterns: [...OWASP_SSRF_AND_SHELL_PATTERNS, ...(options.extraPatterns ?? [])],
  });
}

export interface CompliancePackOptions {
  readonly guardQuestionIds?: readonly string[];
  readonly riskQuestionIds?: readonly string[];
  readonly pdplCategories?: readonly PdplPiiCategory[];
  readonly pdplMode?: PdplLayer0Mode;
  readonly zatcaInvoiceType?: 'auto' | ZatcaInvoiceProfile;
  readonly denyBareZatcaTin?: boolean;
  readonly denyOptionKeys?: readonly string[];
  readonly extraCommandPatterns?: readonly RegExp[];
}

/**
 * GCC statutory compliance pack: Saudi PDPL Article 29, ZATCA Phase-2 structural pre-check (B2B Tags 1..8 / B2C Tags 1..9), & NCA ECC-2:2024.
 */
export function createGccComplianceRulePack(
  options: CompliancePackOptions = {},
): readonly DeterministicRule[] {
  const targetIds =
    options.guardQuestionIds !== undefined || options.riskQuestionIds !== undefined
      ? [...(options.guardQuestionIds ?? []), ...(options.riskQuestionIds ?? [])]
      : undefined;

  return [
    createPdplCrossBorderHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.pdplCategories !== undefined ? { categories: options.pdplCategories } : {}),
      ...(options.pdplMode !== undefined ? { mode: options.pdplMode } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
    createZatcaPhase2Rule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.zatcaInvoiceType !== undefined ? { invoiceType: options.zatcaInvoiceType } : {}),
      ...(options.denyBareZatcaTin !== undefined ? { denyBareZatcaTin: options.denyBareZatcaTin } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
    createNcaEccHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
    createSaudiSocialEngineeringHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
  ];
}

/**
 * Global OWASP security pack: LLM01 prompt-injection & SSRF/shell exfiltration guards.
 */
export function createGlobalComplianceRulePack(
  options: CompliancePackOptions = {},
): readonly DeterministicRule[] {
  const targetIds =
    options.guardQuestionIds !== undefined || options.riskQuestionIds !== undefined
      ? [...(options.guardQuestionIds ?? []), ...(options.riskQuestionIds ?? [])]
      : undefined;

  return [
    createOwaspPromptInjectionHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
    createOwaspShellExfiltrationHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
      ...(options.extraCommandPatterns !== undefined
        ? { extraPatterns: options.extraCommandPatterns }
        : {}),
    }),
  ];
}

export type ComplianceRulePreset = 'gcc' | 'global' | 'gcc_and_global';

/**
 * Builds a pre-packaged GCC and/or Global compliance rule pack for `DecisionEngineConfig.deterministicRules`.
 */
export function createComplianceRulePack(
  options: CompliancePackOptions & { readonly preset?: ComplianceRulePreset } = {},
): readonly DeterministicRule[] {
  const preset = options.preset ?? 'gcc_and_global';
  if (preset === 'gcc') {
    return createGccComplianceRulePack(options);
  }
  if (preset === 'global') {
    return createGlobalComplianceRulePack(options);
  }
  return [
    ...createGccComplianceRulePack(options),
    ...createGlobalComplianceRulePack(options),
  ];
}
