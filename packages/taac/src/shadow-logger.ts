import {
  createHash,
  createHmac,
  createPrivateKey,
  createPublicKey,
  randomUUID,
  sign as cryptoSign,
  timingSafeEqual,
  verify as cryptoVerify,
  type KeyObject,
} from 'node:crypto';
import { constants as fsConstants, type Stats } from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  computeCanonicalSha256,
  normalizeForReceiptHash,
  type DecisionEvaluationResult,
  type LanguageTag,
  type QuestionPrimitiveType,
} from '@j-tech-sa/decision';
import {
  ML_DSA_65_PUBLIC_KEY_BYTES,
  ML_DSA_65_SIGNATURE_BYTES,
  verifyMlDsa65,
} from './ml-dsa-65-verify.ts';

export type PdplPiiCategory =
  | 'saudi_iban'
  | 'email'
  | 'credit_card'
  | 'zatca_tin'
  | 'phone'
  | 'national_id'
  | 'iqama'
  | 'border_number'
  | 'passport'
  | 'short_national_address';

/**
 * Natural-person personal data categories covered under Saudi PDPL Article 29.
 * Corporate ZATCA VAT TINs (`/^[3][0-9]{13}[3]$/`) are public merchant identifiers
 * excluded from default natural-person PDPL hard-deny and available as an opt-in
 * masking category (`includeCorporateTin: true` or explicit `categories: ['zatca_tin']`).
 *
 * `border_number`, `passport`, and `short_national_address` are strictly context-anchored
 * so bare 10-digit numbers or generic 8-char alphanumeric codes do not false-positive.
 */
export const NATURAL_PERSON_PDPL_CATEGORIES: readonly PdplPiiCategory[] = [
  'saudi_iban',
  'email',
  'credit_card',
  'phone',
  'national_id',
  'iqama',
  'border_number',
  'passport',
  'short_national_address',
] as const;

export interface DetectPiiOptions {
  readonly categories?: readonly PdplPiiCategory[];
  /** Opt-in flag to include corporate 15-digit ZATCA VAT TINs (`zatca_tin`) in masking/detection. */
  readonly includeCorporateTin?: boolean;
}

export type ShadowEventKind =
  | 'human_override'
  | 'human_confirmed'
  | 'auto_escalation'
  | 'verdict_audit'
  | 'chain_rotation_checkpoint'
  | 'chain_key_rotation';

export type AuditSigAlg = 'hmac-sha256' | 'ed25519' | 'ed25519+ml-dsa-65';

export type MlDsa65SignFn = (
  message: Uint8Array,
) => Uint8Array | string | Promise<Uint8Array | string>;

export interface VersionedPiiKey {
  readonly version: number;
  readonly secret: string;
}

export interface AuditSigningKeyConfig {
  readonly keyId: string;
  readonly sigAlg: AuditSigAlg;
  /** HMAC-SHA256 secret (>= 32 chars) or Ed25519 private key PEM / KeyObject. */
  readonly key: string | Buffer | KeyObject;
  /**
   * Required when `sigAlg === 'ed25519+ml-dsa-65'`: callback invoked with the canonical
   * audit envelope signing bytes so private ML-DSA-65 keys remain in native Rust `fips204`/HSM custody.
   * Must return 3,309 signature bytes (raw `Uint8Array`, canonical Base64, or 6,618-char hex).
   */
  readonly mlDsa65Sign?: MlDsa65SignFn;
}

export interface HybridAuditVerificationKey {
  readonly ed25519PublicKey: string | Buffer | KeyObject;
  readonly mlDsa65PublicKey: Uint8Array | string;
  readonly mlDsa65Verify?: (
    message: Uint8Array,
    signature: Uint8Array,
    publicKey: Uint8Array,
  ) => boolean;
}

export interface AuditChainRotationCheckpointPayload {
  readonly eventKind: 'chain_rotation_checkpoint';
  readonly timestampIso: string;
  readonly rotatedFromFile?: string;
  readonly rotatedToFile?: string;
  readonly reason?: string;
}

export interface AuditChainKeyRotationPayload {
  readonly eventKind: 'chain_key_rotation';
  readonly timestampIso: string;
  readonly previousKeyId: string;
  readonly nextKeyId: string;
  readonly nextSigAlg: AuditSigAlg;
  readonly reason?: string;
}

export type AuditEnvelopePayload =
  | ShadowOverrideEntry
  | AuditChainRotationCheckpointPayload
  | AuditChainKeyRotationPayload;

export interface SignedAuditEnvelopeV2 {
  readonly schemaVersion: 2;
  readonly chainId: string;
  readonly seq: number;
  readonly prevEntryHash: string;
  readonly entrySha256: string;
  readonly keyId: string;
  readonly sigAlg: AuditSigAlg;
  readonly signature: string;
  readonly payload: AuditEnvelopePayload;
}

export interface AuditAnchorManifest {
  readonly schemaVersion: 1;
  readonly chainId: string;
  readonly startSeq: number;
  readonly endSeq: number;
  readonly genesisHash: string;
  readonly tipEntrySha256: string;
  readonly tipKeyId: string;
  readonly tipSigAlg?: AuditSigAlg;
  readonly generatedAtIso: string;
}

export const GENESIS_ENTRY_HASH = '0'.repeat(64);
const AUDIT_ENVELOPE_SIGNING_PREFIX = 'j-decision-audit-v2:';
const VALID_KEY_ID_REGEX = /^[A-Za-z0-9._-]{1,64}$/;
const FORBIDDEN_SECRET_CONTROL_REGEX = /[\x00-\x1f\x7f]/;

export interface PdplPiiMatch {
  readonly category: PdplPiiCategory;
  readonly start: number;
  readonly end: number;
}

/**
 * Error thrown when `ShadowOverrideLogger` runs in `'reject'` mode and detects
 * unmasked PDPL Article 29 PII. Never includes the raw PII value in the message.
 */
export class PdplUnmaskedPiiError extends Error {
  readonly code = 'ERR_PDPL_UNMASKED_PII' as const;
  readonly field: string;
  readonly categories: readonly PdplPiiCategory[];

  constructor(field: string, categories: readonly PdplPiiCategory[]) {
    super(
      `PDPL Article 29 guard rejected unmasked PII (${categories.join(', ')}) in field "${field}". Use pii_ref:<16hex> tokens or mode: 'redact'.`,
    );
    this.name = 'PdplUnmaskedPiiError';
    this.field = field;
    this.categories = categories;
  }
}

export interface ShadowOverrideEntry {
  readonly timestampIso: string;
  readonly requestSha256: string;
  readonly questionId: string;
  readonly modelTopOption: string;
  readonly humanSelectedOption: string;
  readonly language: LanguageTag;
  readonly domain: string;
  readonly contextSnippet: string;
  readonly reason?: string;
  readonly eventKind?: ShadowEventKind;
  readonly questionType?: QuestionPrimitiveType;
  readonly optionKeys?: readonly string[];
  readonly debiasedLogits?: readonly number[];
  readonly oodDistance?: number;
  readonly whitenedProjection128d?: readonly number[];
  readonly receiptSha256?: string;
  readonly actorId?: string;
  readonly gateAction?: string;
  readonly gateReasonCode?: string;
  readonly gateReceiptSha256?: string;
}

export interface ShadowOverrideInput {
  readonly timestampIso?: string;
  readonly requestSha256: string;
  readonly questionId: string;
  readonly modelTopOption: string;
  readonly humanSelectedOption: string;
  readonly language: LanguageTag;
  readonly domain: string;
  readonly contextSnippet: string;
  readonly reason?: string;
  readonly eventKind?: ShadowEventKind;
  readonly questionType?: QuestionPrimitiveType;
  readonly optionKeys?: readonly string[];
  readonly debiasedLogits?: readonly number[];
  readonly oodDistance?: number;
  readonly whitenedProjection128d?: readonly number[] | Float32Array;
  readonly receiptSha256?: string;
  readonly actorId?: string;
  readonly gateAction?: string;
  readonly gateReasonCode?: string;
  readonly gateReceiptSha256?: string;
}

export interface ShadowAppendFromVerdictInput {
  readonly verdict: DecisionEvaluationResult;
  readonly questionId: string;
  readonly eventKind: ShadowEventKind;
  readonly humanSelectedOption?: string;
  readonly contextSnippet: string;
  readonly domain: string;
  readonly reason?: string;
  readonly requestSha256?: string;
  readonly timestampIso?: string;
  readonly whitenedProjection128d?: readonly number[] | Float32Array;
  readonly actorId?: string;
  readonly gateAction?: string;
  readonly gateReasonCode?: string;
  readonly gateReceiptSha256?: string;
}

export type ShadowLoggerPiiMode = 'redact' | 'reject';

export const MIN_SHADOW_HASH_SALT_LENGTH = 32;

export interface ShadowFilesystemSecurityOptions {
  /**
   * Explicitly permits Kubernetes `securityContext.fsGroup`-owned directories/files (`2770`/`0640`)
   * while STILL requiring non-symlink, zero world bits (`(mode & 0o007) === 0`), and
   * `uid === getuid() || getgroups().includes(gid)`.
   */
  readonly allowFsgroupDir?: boolean;
}

function isPermittedFsOwner(st: Stats, allowFsgroupDir: boolean): boolean {
  if (typeof process.getuid !== 'function') {
    return true;
  }
  if (st.uid === process.getuid()) {
    return true;
  }
  if (!allowFsgroupDir) {
    return false;
  }
  const groups = new Set<number>();
  if (typeof process.getgid === 'function') {
    groups.add(process.getgid());
  }
  if (typeof process.getgroups === 'function') {
    for (const gid of process.getgroups()) {
      groups.add(gid);
    }
  }
  return groups.has(st.gid);
}

function assertPrivateDirStat(
  parentDir: string,
  dirSt: Stats,
  allowFsgroupDir = false,
): void {
  if (dirSt.isSymbolicLink() || !dirSt.isDirectory()) {
    throw new Error(
      `Refusing shadow log operation: parent directory "${parentDir}" must be a non-symlink directory.`,
    );
  }
  if (!isPermittedFsOwner(dirSt, allowFsgroupDir)) {
    throw new Error(
      allowFsgroupDir
        ? `Refusing shadow log operation: parent directory "${parentDir}" (uid=${dirSt.uid}, gid=${dirSt.gid}) is not owned by the current user or supplementary fsGroup.`
        : `Refusing shadow log operation: parent directory "${parentDir}" is not owned by the current user.`,
    );
  }
  if (allowFsgroupDir) {
    if ((dirSt.mode & 0o007) !== 0) {
      throw new Error(
        `Refusing shadow log operation: parent directory "${parentDir}" has overly permissive mode ${(dirSt.mode & 0o777).toString(8)} (world permissions forbidden even under --allow-fsgroup-dir). Fix with: chmod 0750 or 2770 "${parentDir}".`,
      );
    }
  } else if ((dirSt.mode & 0o022) !== 0) {
    throw new Error(
      `Refusing shadow log operation: parent directory "${parentDir}" has overly permissive mode ${(dirSt.mode & 0o777).toString(8)} (group/world write forbidden). Fix with: chmod 0700 "${parentDir}".`,
    );
  }
}

function assertPrivateFileStat(
  filePath: string,
  st: Stats,
  action: 'append' | 'read',
  allowFsgroupDir = false,
): void {
  if (!st.isFile()) {
    throw new Error(`Refusing to ${action} shadow log: "${filePath}" is not a regular file.`);
  }
  if (!isPermittedFsOwner(st, allowFsgroupDir)) {
    throw new Error(
      allowFsgroupDir
        ? `Refusing to ${action} shadow log: "${filePath}" (uid=${st.uid}, gid=${st.gid}) is not owned by the current user or supplementary fsGroup.`
        : `Refusing to ${action} shadow log: "${filePath}" is not owned by the current user.`,
    );
  }
  if (allowFsgroupDir) {
    if ((st.mode & 0o007) !== 0) {
      throw new Error(
        `Refusing to ${action} shadow log: "${filePath}" has overly permissive mode ${(st.mode & 0o777).toString(8)} (world permissions forbidden even under --allow-fsgroup-dir; expected 0640/0660).`,
      );
    }
  } else if ((st.mode & 0o077) !== 0) {
    throw new Error(
      `Refusing to ${action} shadow log: "${filePath}" has overly permissive mode ${(st.mode & 0o777).toString(8)} (expected group/other permissions 0, e.g. 0600).`,
    );
  }
}

/**
 * Eagerly validates that the parent directory of a shadow log file (or its nearest existing ancestor)
 * is a writable, non-symlink directory owned by the current user (or supplementary fsGroup when
 * `allowFsgroupDir: true`) with zero world permissions.
 */
export async function assertShadowLogParentDir(
  filePath: string,
  options?: ShadowFilesystemSecurityOptions,
): Promise<void> {
  const allowFsgroupDir = options?.allowFsgroupDir === true;
  const parentDir = path.dirname(filePath);
  try {
    const existing = await fs.lstat(parentDir);
    assertPrivateDirStat(parentDir, existing, allowFsgroupDir);
    await fs.access(parentDir, fsConstants.W_OK);
    return;
  } catch (err) {
    if (
      typeof err !== 'object' ||
      err === null ||
      !('code' in err) ||
      (err as { code?: unknown }).code !== 'ENOENT'
    ) {
      throw err;
    }
  }

  let probe = path.dirname(parentDir);
  while (probe.length > 0 && probe !== path.dirname(probe)) {
    try {
      const ancSt = await fs.lstat(probe);
      if (ancSt.isSymbolicLink() || !ancSt.isDirectory()) {
        throw new Error(
          `Refusing shadow log operation: ancestor directory "${probe}" must be a non-symlink directory.`,
        );
      }
      await fs.access(probe, fsConstants.W_OK);
      return;
    } catch (err) {
      if (
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        (err as { code?: unknown }).code === 'ENOENT'
      ) {
        probe = path.dirname(probe);
        continue;
      }
      throw err;
    }
  }
}
export const MAX_REASON_CHARS = 512;

export interface ShadowOverrideLoggerOptions {
  readonly filePath: string;
  readonly mode?: ShadowLoggerPiiMode;
  readonly maxSnippetChars?: number;
  /** Plain `>= 32`-char HMAC salt OR versioned comma-separated list (`v2:<32+char>,v1:<32+char>`). */
  readonly hashSalt?: string;
  /** Optional explicit PII key version (`>= 1`) when supplying a single plain `hashSalt`. */
  readonly hashSaltVersion?: number;
  /** Optional pre-parsed versioned PII key list (first entry is the active tokenization key). */
  readonly piiKeys?: readonly VersionedPiiKey[];
  /** Explicitly permits unsalted SHA-256 tokenization in `'redact'` mode (non-production dev only). */
  readonly allowUnsaltedHash?: boolean;
  /** Replace non-empty `contextSnippet` with a keyed hash token only (`pii_hash:[v<N>:]<16hex>`, zero free-text prose). */
  readonly redactSnippetsHashOnly?: boolean;
  /** Optional explicit PII category allowlist (defaults to `NATURAL_PERSON_PDPL_CATEGORIES`). */
  readonly categories?: readonly PdplPiiCategory[];
  /** Opt-in masking of corporate 15-digit ZATCA VAT TINs (`zatca_tin`, default `false`). */
  readonly includeCorporateTin?: boolean;
  /** Optional keyed HMAC-SHA256 / Ed25519 signing key enabling `schemaVersion: 2` tamper-evident SIEM envelopes. */
  readonly signingKey?: AuditSigningKeyConfig;
  /** Explicit multi-pod `chainId` override (defaults to `<podName>-<bootUuid>`). */
  readonly chainId?: string;
  /** Pod/host identifier prefix for auto-generated `chainId = <podName>-<bootUuid>`. */
  readonly podName?: string;
  /** Optional max log file size in bytes before rotating to `.part-NNNN.jsonl` with a `chain_rotation_checkpoint`. */
  readonly maxFileBytes?: number;
  /** Optional structured JSON SIEM stdout or syslog callback sink. */
  readonly siemSink?: 'none' | 'stdout' | ((line: string) => void);
  /** Explicitly permits Kubernetes `securityContext.fsGroup` directory/file ownership (`2770`/`0640`, zero world bits). */
  readonly allowFsgroupDir?: boolean;
}

const PRESERVED_TOKEN_PATTERN = /\b(?:pii_ref:[0-9a-f]{16}|pii_hash:(?:v[1-9]\d*:)?[0-9a-f]{16})\b/gi;
const ZATCA_TIN_EXACT_REGEX = /^[3][0-9]{13}[3]$/;
const FORBIDDEN_HIDDEN_STATE_KEYS = new Set([
  'embedding',
  'hiddenState',
  'hidden_state',
  'pooledHiddenState',
  'pooled_hidden_state',
  'rawHiddenState',
  'raw_hidden_state',
  'penultimateEmbedding',
  'penultimate_embedding',
  'vector',
]);

/**
 * Validates a payment card PAN string using the Luhn checksum (13..19 ASCII digits).
 */
export function isValidLuhn(digitsOnly: string): boolean {
  if (!/^[0-9]{13,19}$/.test(digitsOnly)) {
    return false;
  }
  let sum = 0;
  let doubleNext = false;
  for (let i = digitsOnly.length - 1; i >= 0; i -= 1) {
    let d = digitsOnly.charCodeAt(i) - 48;
    if (doubleNext) {
      d *= 2;
      if (d > 9) {
        d -= 9;
      }
    }
    sum += d;
    doubleNext = !doubleNext;
  }
  return sum % 10 === 0;
}

/**
 * Validates a Saudi ZATCA Phase-2 15-digit VAT/TIN (`/^[3][0-9]{13}[3]$/`).
 */
export function isValidZatcaTin(value: string): boolean {
  return ZATCA_TIN_EXACT_REGEX.test(value);
}

/**
 * Validates a Saudi National ID (`1xxxxxxxxx`) or Resident Iqama (`2xxxxxxxxx`) using the
 * Saudi NIC 10-digit Luhn checksum (doubling 0-based even positions `0, 2, 4, 6, 8`, `sum % 10 === 0`),
 * supporting ASCII digits, Arabic-Indic `٠-٩` / Extended Arabic-Indic `۰-۹` digits, and optional separators.
 */
export function isValidSaudiNationalId(rawValue: string): boolean {
  const { normalized } = projectNormalizedText(rawValue);
  const digitsOnly = normalized.trim().replace(/[ \t._-]+/g, '');
  if (!/^[12][0-9]{9}$/.test(digitsOnly)) {
    return false;
  }
  let sum = 0;
  for (let i = 0; i < 10; i += 1) {
    let digit = digitsOnly.charCodeAt(i) - 48;
    if (i % 2 === 0) {
      digit *= 2;
      if (digit > 9) {
        digit -= 9;
      }
    }
    sum += digit;
  }
  return sum % 10 === 0;
}

const SAUDI_IBAN_EXACT_REGEX = /^SA[0-9]{4}[0-9A-Z]{18}$/;

/**
 * Validates a SAMA ISO-13616 Saudi IBAN (`^SA\d{4}[0-9A-Z]{18}$`, supporting alphanumeric BBANs,
 * optional spaces/hyphens, Arabic `س أ` prefix, and Arabic-Indic `٠-٩` digits) via ISO 7064 Mod-97-10 (`=== 1`).
 */
export function isValidSaudiIban(rawValue: string): boolean {
  const { normalized } = projectNormalizedText(rawValue);
  const compact = normalized
    .trim()
    .replace(/^س[ \t._-]*[اٱ]/u, 'SA')
    .replace(/[ \t._-]+/g, '')
    .toUpperCase();
  if (!SAUDI_IBAN_EXACT_REGEX.test(compact)) {
    return false;
  }
  const rearranged = compact.slice(4) + compact.slice(0, 4);
  let remainder = 0;
  for (let i = 0; i < rearranged.length; i += 1) {
    const code = rearranged.charCodeAt(i);
    if (code >= 48 && code <= 57) {
      remainder = (remainder * 10 + (code - 48)) % 97;
    } else if (code >= 65 && code <= 90) {
      remainder = (remainder * 100 + (code - 55)) % 97;
    } else {
      return false;
    }
  }
  return remainder === 1;
}

interface PiiRule {
  readonly category: PdplPiiCategory;
  readonly pattern: RegExp;
  readonly validate?: (
    normalizedMatch: string,
    normalizedText: string,
    normStart: number,
    normEnd: number,
  ) => boolean;
  readonly canonicalize: (normalizedMatch: string) => string;
}

const HEX_RUN_CHAR_REGEX = /^[0-9a-fA-F]$/;
const DATE_PREFIX_REGEX =
  /^(?:1[345]|19|20)[0-9]{2}[ \t._-](?:0[1-9]|1[0-2])[ \t._-](?:0[1-9]|[12][0-9]|3[01])(?:[ \t._-]|$)/;
const NEGATIVE_ID_PREFIX_REGEX =
  /(?:(?:سجل[_\s]*تجاري|السجل[_\s]*التجاري|commercial[_\s]+reg(?:istration)?|\bcr\b)(?:[_\s]+(?!هوي|اقام|مقيم|مواطن|national|iqama|resident|citizen)\p{L}{1,18}){0,3}(?:[_\s]*(?:رقم|#|no\.?|number))?|\b(?:epoch|timestamp|unix[_\s-]*time|unix[_\s-]*ts|created[_\s-]*at|updated[_\s-]*at|ts)\b)["']?\s*[:=#-]?\s*["']?\s*$/iu;
const NEGATIVE_ID_SUFFIX_REGEX =
  /^\s*\(?\s*(?:epoch|timestamp|unix|seconds?|secs?|cr|سجل\s*تجاري)\s*\)?/iu;

const BORDER_NUMBER_CONTEXT_REGEX =
  /(?:رقم\s*الحدود|رقم\s*حدود|الرقم\s*الحدودي|\bborder[\s_-]*(?:number|no\.?|id|#))(?:\s+(?:للمقيم|للعامل|للمستفيد|الخاص|for\s+(?:resident|worker|holder)))?["']?\s*(?:[:=#-]|هو|is)?\s*["']?\s*$/iu;
const PASSPORT_CONTEXT_REGEX =
  /(?:رقم\s*(?:جواز\s*السفر|الجواز)|جواز\s*(?:السفر|سفر)|\bpassport(?:[\s_-]*(?:number|no\.?|id|#))?)["']?\s*(?:[:=#-]|هو|is)?\s*["']?\s*$/iu;
const SHORT_NATIONAL_ADDRESS_CONTEXT_REGEX =
  /(?:العنوان\s*الوطني(?:\s*المختصر)?|عنوان\s*وطني(?:\s*مختصر)?|العنوان\s*المختصر|\b(?:saudi\s+)?(?:short[\s_-]+)?national[\s_-]*address|\bshort[\s_-]*address|\bspl[\s_-]*(?:short[\s_-]*)?(?:address|code))["']?\s*(?:[:=#-]|هو|is)?\s*["']?\s*$/iu;

function hasPrecedingPiiContext(
  normalizedText: string,
  normStart: number,
  contextRegex: RegExp,
  windowChars = 64,
): boolean {
  const prefix = normalizedText.slice(Math.max(0, normStart - windowChars), normStart);
  return contextRegex.test(prefix);
}

function hasNonPersonalIdContext(
  normalizedText: string,
  normStart: number,
  normEnd: number,
): boolean {
  const prefix = normalizedText.slice(Math.max(0, normStart - 64), normStart);
  if (NEGATIVE_ID_PREFIX_REGEX.test(prefix)) {
    return true;
  }
  const suffix = normalizedText.slice(normEnd, Math.min(normalizedText.length, normEnd + 24));
  return NEGATIVE_ID_SUFFIX_REGEX.test(suffix);
}

function canonicalizeSaudiIban(normalizedMatch: string): string {
  return normalizedMatch
    .replace(/^س[ \t._-]*[اٱ]/u, 'SA')
    .replace(/[ \t._-]+/g, '')
    .toUpperCase();
}

function isInsideHexDigest(text: string, start: number, end: number): boolean {
  let lo = start;
  while (lo > 0 && HEX_RUN_CHAR_REGEX.test(text[lo - 1] ?? '')) {
    lo -= 1;
  }
  let hi = end;
  while (hi < text.length && HEX_RUN_CHAR_REGEX.test(text[hi] ?? '')) {
    hi += 1;
  }
  return hi - lo >= 32;
}

// Deterministic precedence order:
// saudi_iban -> email -> Luhn credit_card -> zatca_tin -> phone -> national_id -> iqama
const PII_RULES: readonly PiiRule[] = [
  {
    category: 'saudi_iban',
    pattern:
      /(?:(?<![0-9A-Za-z\u0621-\u064A])|(?<=iban)|(?<=ايبان))(?:SA|س[ \t._-]*[اٱ])(?:[ \t._-]*[0-9]){4}(?:[ \t._-]*[0-9A-Za-z]){18}(?![0-9A-Za-z])/giu,
    validate: (m, text, start, end) =>
      !isInsideHexDigest(text, start, end) && isValidSaudiIban(canonicalizeSaudiIban(m)),
    canonicalize: canonicalizeSaudiIban,
  },
  {
    category: 'email',
    pattern:
      /(?<![0-9A-Za-z._%+-])[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?![0-9A-Za-z-])/g,
    canonicalize: (m) => m.trim().toLowerCase(),
  },
  {
    category: 'credit_card',
    pattern:
      /(?:(?<![0-9A-Za-z.])|(?<=card|pan|cc))(?:[0-9][ \t_-]*){12,18}[0-9](?![0-9A-Za-z]|\.[0-9])/gi,
    validate: (m, text, start, end) => {
      if (isInsideHexDigest(text, start, end)) {
        return false;
      }
      if (
        m.includes('.') ||
        text[start - 1] === '.' ||
        (text[end] === '.' && /[0-9]/.test(text[end + 1] ?? ''))
      ) {
        return false;
      }
      const compact = m.replace(/[ \t_-]+/g, '');
      // Do not allow Luhn-valid Saudi ZATCA Phase-2 15-digit VAT/TINs (`3...3`)
      // or 14-digit Saudi international phone numbers (`009665...`) to be shadowed as credit cards.
      if (
        compact.length < 13 ||
        compact.length > 19 ||
        isValidZatcaTin(compact) ||
        /^009665[0-9]{8}$/.test(compact)
      ) {
        return false;
      }
      return isValidLuhn(compact);
    },
    canonicalize: (m) => m.replace(/[ \t_-]+/g, ''),
  },
  {
    category: 'zatca_tin',
    pattern:
      /(?:(?<![0-9A-Za-z])|(?<=tin|vat))3(?:[ \t._-]*[0-9]){13}[ \t._-]*3(?![0-9A-Za-z])/gi,
    validate: (m, text, start, end) =>
      !isInsideHexDigest(text, start, end) && isValidZatcaTin(m.replace(/[ \t._-]+/g, '')),
    canonicalize: (m) => m.replace(/[ \t._-]+/g, ''),
  },
  {
    category: 'phone',
    pattern:
      /(?:(?:\+|(?:(?<![0-9A-Za-z])|(?<=tel|phone|mob|mobile))(?:0[ \t._-]*0[ \t._-]*)?)9[ \t._-]*6[ \t._-]*6(?:[ \t._-]*\([ \t._-]*0[ \t._-]*\))?[ \t._-]*5(?:[ \t._-]*[0-9]){8}|(?:(?<![0-9A-Za-z])|(?<=tel|phone|mob|mobile))(?:\([ \t._-]*0[ \t._-]*5[ \t._-]*[0-9][ \t._-]*\)(?:[ \t._-]*[0-9]){7}|0[ \t._-]*5(?:[ \t._-]*[0-9]){8}))(?![0-9A-Za-z])/gi,
    canonicalize: (m) => {
      const compact = m.replace(/[ \t._()-]+/g, '');
      if (compact.startsWith('+96605')) {
        return `+966${compact.slice(5)}`;
      }
      if (compact.startsWith('0096605')) {
        return `+966${compact.slice(6)}`;
      }
      if (compact.startsWith('96605')) {
        return `+966${compact.slice(4)}`;
      }
      if (compact.startsWith('00966')) {
        return `+${compact.slice(2)}`;
      }
      if (compact.startsWith('966')) {
        return `+${compact}`;
      }
      if (compact.startsWith('05')) {
        return `+966${compact.slice(1)}`;
      }
      return compact;
    },
  },
  {
    category: 'national_id',
    pattern:
      /(?:(?<![0-9A-Za-z])|(?<=id|nid))1(?:[ \t._-]*[0-9]){9}(?![0-9A-Za-z])/gi,
    validate: (m, text, start, end) => {
      if (DATE_PREFIX_REGEX.test(m) || isInsideHexDigest(text, start, end)) {
        return false;
      }
      if (hasNonPersonalIdContext(text, start, end)) {
        return false;
      }
      return isValidSaudiNationalId(m.replace(/[ \t._-]+/g, ''));
    },
    canonicalize: (m) => m.replace(/[ \t._-]+/g, ''),
  },
  {
    category: 'iqama',
    pattern:
      /(?:(?<![0-9A-Za-z])|(?<=iqama))2(?:[ \t._-]*[0-9]){9}(?![0-9A-Za-z])/gi,
    validate: (m, text, start, end) => {
      if (DATE_PREFIX_REGEX.test(m) || isInsideHexDigest(text, start, end)) {
        return false;
      }
      if (hasNonPersonalIdContext(text, start, end)) {
        return false;
      }
      return isValidSaudiNationalId(m.replace(/[ \t._-]+/g, ''));
    },
    canonicalize: (m) => m.replace(/[ \t._-]+/g, ''),
  },
  {
    category: 'border_number',
    pattern: /(?<![0-9A-Za-z])[345](?:[ \t._-]*[0-9]){9}(?![0-9A-Za-z])/g,
    validate: (m, text, start, end) => {
      if (isInsideHexDigest(text, start, end) || hasNonPersonalIdContext(text, start, end)) {
        return false;
      }
      if (!hasPrecedingPiiContext(text, start, BORDER_NUMBER_CONTEXT_REGEX)) {
        return false;
      }
      const compact = m.replace(/[ \t._-]+/g, '');
      return /^[345][0-9]{9}$/.test(compact);
    },
    canonicalize: (m) => m.replace(/[ \t._-]+/g, ''),
  },
  {
    category: 'passport',
    pattern: /(?<![0-9A-Za-z])[A-Za-z]{1,2}[ \t._-]?[0-9]{6,8}(?![0-9A-Za-z])/g,
    validate: (m, text, start, end) => {
      if (isInsideHexDigest(text, start, end)) {
        return false;
      }
      if (!hasPrecedingPiiContext(text, start, PASSPORT_CONTEXT_REGEX)) {
        return false;
      }
      const compact = m.replace(/[ \t._-]+/g, '').toUpperCase();
      return /^(?:[A-Z][0-9]{7,8}|[A-Z]{2}[0-9]{6,7})$/.test(compact);
    },
    canonicalize: (m) => m.replace(/[ \t._-]+/g, '').toUpperCase(),
  },
  {
    category: 'short_national_address',
    pattern: /(?<![0-9A-Za-z])[A-Za-z]{4}[ \t._-]?[0-9]{4}(?![0-9A-Za-z])/g,
    validate: (m, text, start, end) => {
      if (isInsideHexDigest(text, start, end)) {
        return false;
      }
      if (!hasPrecedingPiiContext(text, start, SHORT_NATIONAL_ADDRESS_CONTEXT_REGEX)) {
        return false;
      }
      const compact = m.replace(/[ \t._-]+/g, '').toUpperCase();
      return /^[A-Z]{4}[0-9]{4}$/.test(compact);
    },
    canonicalize: (m) => m.replace(/[ \t._-]+/g, '').toUpperCase(),
  },
];

const FORMAT_CHAR_REGEX = /^\p{Cf}$/u;
const CONTROL_CHAR_REGEX = /^\p{Cc}$/u;
const HEX4_ESCAPE_REGEX = /^\\u([0-9a-fA-F]{4})/;

function isInvisibleEvasionChar(ch: string, code: number): boolean {
  if (ch === '\t' || ch === '\n' || ch === '\r') {
    return false;
  }
  return (
    code === 0x00ad ||
    code === 0x061c ||
    code === 0x0640 ||
    code === 0x180e ||
    (code >= 0x200b && code <= 0x200f) ||
    (code >= 0x202a && code <= 0x202e) ||
    (code >= 0x2060 && code <= 0x206f) ||
    code === 0xfeff ||
    FORMAT_CHAR_REGEX.test(ch) ||
    CONTROL_CHAR_REGEX.test(ch)
  );
}

const COMBINING_MARK_REGEX = /^\p{Mn}$/u;
const UNICODE_SPACE_REGEX = /^\p{Zs}$/u;
const UNICODE_DASH_REGEX = /^[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]$/;

function foldNormalizedScalar(ch: string): string {
  const code = ch.charCodeAt(0);
  if (code >= 0x0660 && code <= 0x0669) {
    return String.fromCharCode(48 + (code - 0x0660));
  }
  if (code >= 0x06f0 && code <= 0x06f9) {
    return String.fromCharCode(48 + (code - 0x06f0));
  }
  if (ch === '\t' || UNICODE_SPACE_REGEX.test(ch)) {
    return ' ';
  }
  if (UNICODE_DASH_REGEX.test(ch)) {
    return '-';
  }
  return ch;
}

function projectNormalizedText(raw: string): {
  readonly normalized: string;
  readonly normToOrigStart: readonly number[];
  readonly normToOrigEnd: readonly number[];
} {
  let normalized = '';
  const normToOrigStart: number[] = [];
  const normToOrigEnd: number[] = [];

  for (let i = 0; i < raw.length; ) {
    let unit: string;
    let step: number;

    if (raw[i] === '\\' && raw[i + 1] === 'u') {
      const esc1 = HEX4_ESCAPE_REGEX.exec(raw.slice(i, i + 6));
      if (esc1?.[1] !== undefined) {
        const cu1 = Number.parseInt(esc1[1], 16);
        if (cu1 >= 0xd800 && cu1 <= 0xdbff) {
          const esc2 = HEX4_ESCAPE_REGEX.exec(raw.slice(i + 6, i + 12));
          const cu2 = esc2?.[1] !== undefined ? Number.parseInt(esc2[1], 16) : -1;
          if (cu2 >= 0xdc00 && cu2 <= 0xdfff) {
            unit = String.fromCharCode(cu1, cu2);
            step = 12;
          } else {
            unit = String.fromCharCode(cu1);
            step = 6;
          }
        } else {
          unit = String.fromCharCode(cu1);
          step = 6;
        }
      } else {
        const cp = raw.codePointAt(i)!;
        step = cp > 0xffff ? 2 : 1;
        unit = raw.slice(i, i + step);
      }
    } else {
      const cp = raw.codePointAt(i)!;
      step = cp > 0xffff ? 2 : 1;
      unit = raw.slice(i, i + step);
    }

    const unitCp = unit.codePointAt(0)!;
    if (isInvisibleEvasionChar(unit, unitCp)) {
      i += step;
      continue;
    }

    const decomposed = unit.normalize('NFKC').normalize('NFD');
    for (const scalar of decomposed) {
      const scalarCp = scalar.codePointAt(0)!;
      if (isInvisibleEvasionChar(scalar, scalarCp) || COMBINING_MARK_REGEX.test(scalar)) {
        continue;
      }
      const folded = foldNormalizedScalar(scalar);
      for (let j = 0; j < folded.length; j += 1) {
        normalized += folded[j]!;
        normToOrigStart.push(i);
        normToOrigEnd.push(i + step);
      }
    }
    i += step;
  }

  return { normalized, normToOrigStart, normToOrigEnd };
}

interface SegmentPiiMatch {
  readonly category: PdplPiiCategory;
  readonly start: number;
  readonly end: number;
  readonly canonicalValue: string;
}

function findSegmentPiiMatches(segmentText: string): SegmentPiiMatch[] {
  const { normalized, normToOrigStart, normToOrigEnd } = projectNormalizedText(segmentText);
  if (normalized.length === 0) {
    return [];
  }

  const resolved: SegmentPiiMatch[] = [];
  for (const rule of PII_RULES) {
    const regex = new RegExp(rule.pattern.source, rule.pattern.flags);
    for (const hit of normalized.matchAll(regex)) {
      const normStart = hit.index ?? 0;
      const matched = hit[0];
      if (matched.length === 0) {
        continue;
      }
      const normEnd = normStart + matched.length;
      if (rule.validate !== undefined && !rule.validate(matched, normalized, normStart, normEnd)) {
        continue;
      }
      const origStart = normToOrigStart[normStart];
      const origEnd = normToOrigEnd[normEnd - 1];
      if (origStart === undefined || origEnd === undefined) {
        continue;
      }
      const overlaps = resolved.some((existing) => existing.start < origEnd && origStart < existing.end);
      if (overlaps) {
        continue;
      }
      resolved.push({
        category: rule.category,
        start: origStart,
        end: origEnd,
        canonicalValue: rule.canonicalize(matched),
      });
    }
  }

  resolved.sort((a, b) => a.start - b.start || b.end - a.end);
  return resolved;
}

const VERSIONED_PII_KEY_ENTRY_REGEX = /^v([1-9]\d*):([\s\S]+)$/;

/**
 * Parses a versioned PII HMAC key list formatted as `v2:<32+char>,v1:<32+char>`.
 * Enforces `>= 32` characters on every key, rejects control bytes and duplicate versions,
 * and treats the first entry as the active tokenization key.
 */
export function parseVersionedPiiKeys(raw: string): readonly VersionedPiiKey[] {
  const parts = raw
    .split(',')
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  if (parts.length === 0) {
    throw new Error('Versioned PII key list must contain at least one "v<N>:<secret>" entry.');
  }
  const seen = new Set<number>();
  const keys: VersionedPiiKey[] = [];
  for (const part of parts) {
    const m = VERSIONED_PII_KEY_ENTRY_REGEX.exec(part);
    if (m === null || m[1] === undefined || m[2] === undefined) {
      throw new Error(
        'Invalid versioned PII key entry; expected comma-separated "v<N>:<secret>" pairs (e.g. "v2:<32+char>,v1:<32+char>").',
      );
    }
    const version = Number.parseInt(m[1], 10);
    if (!Number.isSafeInteger(version) || version < 1) {
      throw new Error(`Invalid PII key version "v${m[1]}"; expected positive integer >= 1.`);
    }
    if (seen.has(version)) {
      throw new Error(`Duplicate PII key version "v${version}" in versioned PII key list.`);
    }
    seen.add(version);
    const secret = m[2].trim();
    if (FORBIDDEN_SECRET_CONTROL_REGEX.test(secret)) {
      throw new Error(`PII key "v${version}" contains forbidden C0/DEL control bytes.`);
    }
    if (secret.length < MIN_SHADOW_HASH_SALT_LENGTH) {
      throw new Error(
        `PII key "v${version}" secret must be at least ${MIN_SHADOW_HASH_SALT_LENGTH} characters (got ${secret.length}).`,
      );
    }
    keys.push({ version, secret });
  }
  return keys;
}

interface ResolvedActivePiiKey {
  readonly secret?: string;
  readonly version?: number;
}

function resolveActivePiiKey(options?: {
  readonly hashSalt?: string;
  readonly hashSaltVersion?: number;
  readonly piiKeys?: readonly VersionedPiiKey[];
  readonly allowUnsaltedHash?: boolean;
}): ResolvedActivePiiKey {
  if (options?.piiKeys !== undefined) {
    if (options.piiKeys.length === 0) {
      throw new Error('piiKeys must contain at least one versioned key.');
    }
    const seen = new Set<number>();
    for (const k of options.piiKeys) {
      if (!Number.isSafeInteger(k.version) || k.version < 1) {
        throw new Error(`Invalid piiKeys version "${String(k.version)}"; expected integer >= 1.`);
      }
      if (seen.has(k.version)) {
        throw new Error(`Duplicate piiKeys version "v${k.version}".`);
      }
      seen.add(k.version);
      if (
        typeof k.secret !== 'string' ||
        FORBIDDEN_SECRET_CONTROL_REGEX.test(k.secret) ||
        k.secret.trim().length < MIN_SHADOW_HASH_SALT_LENGTH
      ) {
        throw new Error(
          `piiKeys["v${k.version}"].secret must be at least ${MIN_SHADOW_HASH_SALT_LENGTH} printable characters.`,
        );
      }
    }
    const active = options.piiKeys[0]!;
    return { secret: active.secret, version: active.version };
  }

  if (options?.hashSalt !== undefined) {
    if (typeof options.hashSalt !== 'string' || options.hashSalt.trim().length === 0) {
      throw new Error(
        `hashSalt must be a non-empty string of at least ${MIN_SHADOW_HASH_SALT_LENGTH} characters when provided.`,
      );
    }
    const trimmed = options.hashSalt.trim();
    if (/^v[1-9]\d*:/.test(trimmed)) {
      const parsed = parseVersionedPiiKeys(trimmed);
      const active = parsed[0]!;
      return { secret: active.secret, version: active.version };
    }
    if (FORBIDDEN_SECRET_CONTROL_REGEX.test(options.hashSalt)) {
      throw new Error('hashSalt contains forbidden C0/DEL control bytes.');
    }
    if (trimmed.length < MIN_SHADOW_HASH_SALT_LENGTH) {
      throw new Error(
        `redactUnmaskedPii hashSalt must be a non-empty string of at least ${MIN_SHADOW_HASH_SALT_LENGTH} characters when provided.`,
      );
    }
    if (options.hashSaltVersion !== undefined) {
      if (!Number.isSafeInteger(options.hashSaltVersion) || options.hashSaltVersion < 1) {
        throw new Error(
          `hashSaltVersion must be an integer >= 1 (got ${String(options.hashSaltVersion)}).`,
        );
      }
      return { secret: options.hashSalt, version: options.hashSaltVersion };
    }
    return { secret: options.hashSalt };
  }

  if (options?.allowUnsaltedHash === true) {
    return {};
  }

  throw new Error(
    `ShadowOverrideLogger / redactUnmaskedPii requires a non-empty hashSalt (>= ${MIN_SHADOW_HASH_SALT_LENGTH} chars) or versioned piiKeys for keyed HMAC-SHA256 PDPL Article 29 tokenization (or pass allowUnsaltedHash: true for local non-production testing).`,
  );
}

function computePiiHashToken(
  canonicalValue: string,
  salt?: string,
  keyVersion?: number,
): string {
  const normalized = canonicalValue.trim();
  if (salt !== undefined && salt.length > 0) {
    const digest = createHmac('sha256', salt).update(normalized).digest('hex').slice(0, 16);
    if (keyVersion !== undefined) {
      return `pii_hash:v${keyVersion}:${digest}`;
    }
    return `pii_hash:${digest}`;
  }
  const digest = createHash('sha256').update(normalized).digest('hex').slice(0, 16);
  return `pii_hash:${digest}`;
}

interface TextSegment {
  readonly text: string;
  readonly offset: number;
  readonly preserved: boolean;
}

function splitPreservedTokens(input: string): TextSegment[] {
  const segments: TextSegment[] = [];
  const regex = new RegExp(PRESERVED_TOKEN_PATTERN.source, 'gi');
  let cursor = 0;

  for (const match of input.matchAll(regex)) {
    const idx = match.index ?? 0;
    if (idx > cursor) {
      segments.push({
        text: input.slice(cursor, idx),
        offset: cursor,
        preserved: false,
      });
    }
    segments.push({
      text: match[0],
      offset: idx,
      preserved: true,
    });
    cursor = idx + match[0].length;
  }

  if (cursor < input.length) {
    segments.push({
      text: input.slice(cursor),
      offset: cursor,
      preserved: false,
    });
  }
  return segments;
}

function resolveAllowedPiiCategories(options?: DetectPiiOptions): ReadonlySet<PdplPiiCategory> {
  if (options?.categories !== undefined) {
    return new Set<PdplPiiCategory>(options.categories);
  }
  if (options?.includeCorporateTin === true) {
    return new Set<PdplPiiCategory>([...NATURAL_PERSON_PDPL_CATEGORIES, 'zatca_tin']);
  }
  return new Set<PdplPiiCategory>(NATURAL_PERSON_PDPL_CATEGORIES);
}

/**
 * Detects unmasked natural-person PDPL Article 29 PII spans while ignoring pre-tokenized
 * `pii_ref:<16hex>`, `pii_hash:<16hex>`, and versioned `pii_hash:v<N>:<16hex>` references.
 * Corporate ZATCA 15-digit VAT TINs (`zatca_tin`) are excluded by default unless
 * `{ includeCorporateTin: true }` or explicit `categories` containing `'zatca_tin'` is supplied.
 */
export function detectUnmaskedPii(text: string, options?: DetectPiiOptions): PdplPiiMatch[] {
  const allowed = resolveAllowedPiiCategories(options);
  const matches: PdplPiiMatch[] = [];
  const segments = splitPreservedTokens(text);

  for (const segment of segments) {
    if (segment.preserved) {
      continue;
    }
    for (const hit of findSegmentPiiMatches(segment.text)) {
      if (!allowed.has(hit.category)) {
        continue;
      }
      matches.push({
        category: hit.category,
        start: segment.offset + hit.start,
        end: segment.offset + hit.end,
      });
    }
  }

  matches.sort((a, b) => a.start - b.start || b.end - a.end);
  return matches;
}

/**
 * Replaces unmasked PDPL Article 29 PII in `text` with `pii_hash:<16hex>` or versioned
 * `pii_hash:v<N>:<16hex>` while keeping existing `pii_ref:<16hex>` and `pii_hash:*` tokens untouched.
 */
export function redactUnmaskedPii(
  text: string,
  options?: {
    readonly hashSalt?: string;
    readonly hashSaltVersion?: number;
    readonly piiKeys?: readonly VersionedPiiKey[];
    readonly allowUnsaltedHash?: boolean;
    readonly categories?: readonly PdplPiiCategory[];
    readonly includeCorporateTin?: boolean;
  },
): { readonly text: string; readonly redactedCount: number; readonly categories: readonly PdplPiiCategory[] } {
  const activeKey = resolveActivePiiKey(options);

  const allowed = resolveAllowedPiiCategories(options);
  const segments = splitPreservedTokens(text);
  const categories = new Set<PdplPiiCategory>();
  let redactedCount = 0;
  let output = '';

  for (const segment of segments) {
    if (segment.preserved) {
      output += segment.text;
      continue;
    }

    const segmentMatches = findSegmentPiiMatches(segment.text).filter((m) =>
      allowed.has(m.category),
    );
    let cursor = 0;
    for (const m of segmentMatches) {
      output += segment.text.slice(cursor, m.start);
      output += computePiiHashToken(m.canonicalValue, activeKey.secret, activeKey.version);
      categories.add(m.category);
      redactedCount += 1;
      cursor = m.end;
    }
    output += segment.text.slice(cursor);
  }

  return {
    text: output,
    redactedCount,
    categories: [...categories],
  };
}

function sanitizeField(
  field: string,
  value: string,
  mode: ShadowLoggerPiiMode,
  activeKey: ResolvedActivePiiKey,
  allowUnsaltedHash?: boolean,
  piiOptions?: DetectPiiOptions,
): string {
  if (mode === 'reject') {
    const hits = detectUnmaskedPii(value, piiOptions);
    if (hits.length > 0) {
      const uniqueCategories = [...new Set(hits.map((h) => h.category))];
      throw new PdplUnmaskedPiiError(field, uniqueCategories);
    }
    return value;
  }

  const redacted = redactUnmaskedPii(value, {
    ...(activeKey.secret !== undefined ? { hashSalt: activeKey.secret } : {}),
    ...(activeKey.version !== undefined ? { hashSaltVersion: activeKey.version } : {}),
    ...(allowUnsaltedHash === true ? { allowUnsaltedHash: true } : {}),
    ...(piiOptions?.categories !== undefined ? { categories: piiOptions.categories } : {}),
    ...(piiOptions?.includeCorporateTin === true ? { includeCorporateTin: true } : {}),
  });
  return redacted.text;
}

export function truncatePreservingTokens(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text;
  }
  const tokenRegex = /(?:pii_ref:[0-9a-f]{16}|pii_hash:(?:v[1-9]\d*:)?[0-9a-f]{16})/gi;
  let cut = maxChars;
  for (const match of text.matchAll(tokenRegex)) {
    const start = match.index ?? 0;
    const end = start + match[0].length;
    if (start < cut && end > cut) {
      cut = start;
      break;
    }
  }
  return text.slice(0, cut);
}

function assertNonEmptyString(value: unknown, field: string): string {
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new Error(`ShadowOverrideEntry field "${field}" must be a non-empty string.`);
  }
  return value;
}

function assertLanguage(value: unknown): LanguageTag {
  if (value !== 'en' && value !== 'ar') {
    throw new Error(`ShadowOverrideEntry field "language" must be 'en' or 'ar'.`);
  }
  return value;
}

function assertNoRawHiddenState(record: Readonly<Record<string, unknown>>, lineContext: string): void {
  for (const key of Object.keys(record)) {
    if (FORBIDDEN_HIDDEN_STATE_KEYS.has(key) && record[key] !== undefined) {
      const err = new Error(
        `ERR_RAW_HIDDEN_STATE_FORBIDDEN: raw hidden-state persistence ("${key}") is forbidden in ${lineContext}.`,
      ) as Error & { code: string };
      err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
      throw err;
    }
  }
  if (Array.isArray(record.debiasedLogits) && record.debiasedLogits.length > 255) {
    const err = new Error(
      `ERR_RAW_HIDDEN_STATE_FORBIDDEN: debiasedLogits length (${record.debiasedLogits.length}) exceeds 255 in ${lineContext}.`,
    ) as Error & { code: string };
    err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
    throw err;
  }
}

function normalizeWhitenedProjection128d(
  raw: unknown,
  lineContext: string,
): number[] {
  const isFloat32 = raw instanceof Float32Array;
  if (!Array.isArray(raw) && !isFloat32) {
    throw new Error(
      `ShadowOverrideEntry field "whitenedProjection128d" in ${lineContext} must be a 128D numeric array.`,
    );
  }
  if (raw.length !== 128) {
    const err = new Error(
      `ERR_RAW_HIDDEN_STATE_FORBIDDEN: whitenedProjection128d must have exact length 128 (got ${raw.length}) in ${lineContext}.`,
    ) as Error & { code: string };
    err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
    throw err;
  }
  const out = new Array<number>(128);
  for (let i = 0; i < 128; i += 1) {
    const v = raw[i];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw new Error(
        `ShadowOverrideEntry field "whitenedProjection128d[${i}]" in ${lineContext} must be a finite number.`,
      );
    }
    out[i] = Math.fround(v);
  }
  return out;
}

function assertEventKind(value: unknown, lineContext: string): ShadowEventKind {
  if (
    value !== 'human_override' &&
    value !== 'human_confirmed' &&
    value !== 'auto_escalation' &&
    value !== 'verdict_audit' &&
    value !== 'chain_rotation_checkpoint' &&
    value !== 'chain_key_rotation'
  ) {
    throw new Error(
      `ShadowOverrideEntry field "eventKind" in ${lineContext} must be 'human_override' | 'human_confirmed' | 'auto_escalation' | 'verdict_audit' | 'chain_rotation_checkpoint' | 'chain_key_rotation'.`,
    );
  }
  return value;
}

function assertQuestionType(value: unknown, lineContext: string): QuestionPrimitiveType {
  if (value !== 'noul' && value !== 'choice' && value !== 'score') {
    throw new Error(
      `ShadowOverrideEntry field "questionType" in ${lineContext} must be 'noul' | 'choice' | 'score'.`,
    );
  }
  return value;
}

const STRICT_ISO8601_TIMESTAMP_REGEX =
  /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:\d{2})$/;
const SHA256_HEX_REGEX = /^[0-9a-f]{64}$/i;

function assertIsoTimestamp(value: unknown, fieldName: string): string {
  const raw = assertNonEmptyString(value, fieldName);
  if (!STRICT_ISO8601_TIMESTAMP_REGEX.test(raw) || !Number.isFinite(Date.parse(raw))) {
    throw new Error(
      `ShadowOverrideEntry field "${fieldName}" must be a valid ISO-8601 timestamp (e.g. 2026-11-30T00:00:00.000Z).`,
    );
  }
  return raw;
}

function assertHexSha256(value: unknown, fieldName: string): string {
  const raw = assertNonEmptyString(value, fieldName);
  if (!SHA256_HEX_REGEX.test(raw)) {
    throw new Error(
      `ShadowOverrideEntry field "${fieldName}" must be a 64-character lowercase/uppercase hex SHA-256 digest.`,
    );
  }
  return raw.toLowerCase();
}

interface NormalizedSigningKey {
  readonly keyId: string;
  readonly sigAlg: AuditSigAlg;
  readonly hmacKey?: Buffer;
  readonly ed25519PrivateKey?: KeyObject;
  readonly mlDsa65Sign?: MlDsa65SignFn;
}

function isCanonicalBase64(raw: string): boolean {
  if (
    raw.length === 0 ||
    raw.length % 4 !== 0 ||
    !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(raw)
  ) {
    return false;
  }
  return Buffer.from(raw, 'base64').toString('base64') === raw;
}

function encodeMlDsa65SignatureToBase64(raw: Uint8Array | string): string {
  if (raw instanceof Uint8Array) {
    if (raw.byteLength !== ML_DSA_65_SIGNATURE_BYTES) {
      throw new Error(
        `ML-DSA-65 signature must be exact ${ML_DSA_65_SIGNATURE_BYTES} bytes (got ${raw.byteLength}).`,
      );
    }
    return Buffer.from(raw.buffer, raw.byteOffset, raw.byteLength).toString('base64');
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (/^[0-9a-fA-F]+$/.test(trimmed) && trimmed.length === ML_DSA_65_SIGNATURE_BYTES * 2) {
      const buf = Buffer.from(trimmed, 'hex');
      if (buf.byteLength === ML_DSA_65_SIGNATURE_BYTES) {
        return buf.toString('base64');
      }
    }
    if (isCanonicalBase64(trimmed)) {
      const buf = Buffer.from(trimmed, 'base64');
      if (buf.byteLength === ML_DSA_65_SIGNATURE_BYTES) {
        return trimmed;
      }
    }
    throw new Error(
      `ML-DSA-65 string signature must decode to exact ${ML_DSA_65_SIGNATURE_BYTES} bytes (canonical Base64 or hex).`,
    );
  }
  throw new Error('mlDsa65Sign must return a Uint8Array, Buffer, canonical Base64 string, or hex string.');
}

function parseMlDsa65PublicKeyBytes(raw: Uint8Array | string): Uint8Array | null {
  if (raw instanceof Uint8Array) {
    return raw.byteLength === ML_DSA_65_PUBLIC_KEY_BYTES
      ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
      : null;
  }
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (/^[0-9a-fA-F]+$/.test(trimmed) && trimmed.length === ML_DSA_65_PUBLIC_KEY_BYTES * 2) {
      const buf = Buffer.from(trimmed, 'hex');
      return buf.byteLength === ML_DSA_65_PUBLIC_KEY_BYTES ? new Uint8Array(buf) : null;
    }
    if (!isCanonicalBase64(trimmed)) {
      return null;
    }
    const buf = Buffer.from(trimmed, 'base64');
    return buf.byteLength === ML_DSA_65_PUBLIC_KEY_BYTES ? new Uint8Array(buf) : null;
  }
  return null;
}

function parseHybridEd25519MlDsa65WireSignature(
  wire: string,
): { readonly edSigBytes: Buffer; readonly mlSigBytes: Uint8Array } | null {
  const parts = wire.split('.');
  if (parts.length !== 4 || parts[0] !== 'ed25519' || parts[2] !== 'mldsa65') {
    return null;
  }
  const edB64 = parts[1]!;
  const mlB64 = parts[3]!;
  if (!isCanonicalBase64(edB64) || !isCanonicalBase64(mlB64)) {
    return null;
  }
  const edSigBytes = Buffer.from(edB64, 'base64');
  const mlBuf = Buffer.from(mlB64, 'base64');
  if (edSigBytes.byteLength !== 64 || mlBuf.byteLength !== ML_DSA_65_SIGNATURE_BYTES) {
    return null;
  }
  return {
    edSigBytes,
    mlSigBytes: new Uint8Array(mlBuf.buffer, mlBuf.byteOffset, mlBuf.byteLength),
  };
}

function normalizeAuditSigningKey(config: AuditSigningKeyConfig): NormalizedSigningKey {
  if (typeof config.keyId !== 'string' || !VALID_KEY_ID_REGEX.test(config.keyId)) {
    throw new Error(
      `Audit signing keyId must match ${VALID_KEY_ID_REGEX.source} (got "${String(config.keyId)}").`,
    );
  }
  if (config.sigAlg === 'hmac-sha256') {
    if (typeof config.key === 'string') {
      if (FORBIDDEN_SECRET_CONTROL_REGEX.test(config.key)) {
        throw new Error(`Audit HMAC signing key "${config.keyId}" contains forbidden C0/DEL control bytes.`);
      }
      const trimmed = config.key.trim();
      if (trimmed.length < MIN_SHADOW_HASH_SALT_LENGTH) {
        throw new Error(
          `Audit HMAC signing key "${config.keyId}" must be at least ${MIN_SHADOW_HASH_SALT_LENGTH} characters (got ${trimmed.length}).`,
        );
      }
      return {
        keyId: config.keyId,
        sigAlg: 'hmac-sha256',
        hmacKey: Buffer.from(trimmed, 'utf8'),
      };
    }
    if (Buffer.isBuffer(config.key)) {
      if (config.key.byteLength < MIN_SHADOW_HASH_SALT_LENGTH) {
        throw new Error(
          `Audit HMAC signing key "${config.keyId}" buffer must be at least ${MIN_SHADOW_HASH_SALT_LENGTH} bytes.`,
        );
      }
      return {
        keyId: config.keyId,
        sigAlg: 'hmac-sha256',
        hmacKey: Buffer.from(config.key),
      };
    }
    throw new Error(`Audit HMAC signing key "${config.keyId}" must be a string or Buffer.`);
  }
  if (config.sigAlg === 'ed25519' || config.sigAlg === 'ed25519+ml-dsa-65') {
    const keyObj =
      typeof config.key === 'string' || Buffer.isBuffer(config.key)
        ? createPrivateKey(config.key)
        : config.key;
    if (keyObj.asymmetricKeyType !== 'ed25519') {
      throw new Error(
        `Audit Ed25519 signing key "${config.keyId}" must be an Ed25519 private key (got ${String(keyObj.asymmetricKeyType)}).`,
      );
    }
    if (config.sigAlg === 'ed25519+ml-dsa-65') {
      if (typeof config.mlDsa65Sign !== 'function') {
        throw new Error(
          `Audit hybrid signing key "${config.keyId}" (sigAlg: "ed25519+ml-dsa-65") requires an mlDsa65Sign callback.`,
        );
      }
      return {
        keyId: config.keyId,
        sigAlg: 'ed25519+ml-dsa-65',
        ed25519PrivateKey: keyObj,
        mlDsa65Sign: config.mlDsa65Sign,
      };
    }
    return {
      keyId: config.keyId,
      sigAlg: 'ed25519',
      ed25519PrivateKey: keyObj,
    };
  }
  throw new Error(
    `Unsupported audit sigAlg "${String(config.sigAlg)}"; expected "hmac-sha256", "ed25519", or "ed25519+ml-dsa-65".`,
  );
}

/**
 * Computes the canonical SHA-256 hash over an audit v2 envelope's unsigned fields.
 */
export function computeAuditEnvelopeEntrySha256(input: {
  readonly schemaVersion: 2;
  readonly chainId: string;
  readonly seq: number;
  readonly prevEntryHash: string;
  readonly keyId: string;
  readonly sigAlg: AuditSigAlg;
  readonly payload: AuditEnvelopePayload;
}): string {
  return computeCanonicalSha256(
    normalizeForReceiptHash({
      schemaVersion: input.schemaVersion,
      chainId: input.chainId,
      seq: input.seq,
      prevEntryHash: input.prevEntryHash,
      keyId: input.keyId,
      sigAlg: input.sigAlg,
      payload: input.payload,
    }),
  );
}

function buildAuditSigningMessage(chainId: string, seq: number, entrySha256: string): Buffer {
  return Buffer.from(`${AUDIT_ENVELOPE_SIGNING_PREFIX}${chainId}:${seq}:${entrySha256}`, 'utf8');
}

/**
 * Synchronously signs a domain-separated audit envelope preimage using HMAC-SHA256 (hex),
 * Ed25519 (canonical Base64), or synchronous `ed25519+ml-dsa-65`.
 * For async `mlDsa65Sign` providers, use `signAuditEnvelopePreimageAsync()`.
 */
export function signAuditEnvelopePreimage(
  input: {
    readonly chainId: string;
    readonly seq: number;
    readonly entrySha256: string;
  },
  signingKey: AuditSigningKeyConfig,
): string {
  const normalized = normalizeAuditSigningKey(signingKey);
  const msg = buildAuditSigningMessage(input.chainId, input.seq, input.entrySha256);
  if (normalized.sigAlg === 'hmac-sha256') {
    return createHmac('sha256', normalized.hmacKey!).update(msg).digest('hex');
  }
  const edSigB64 = cryptoSign(null, msg, normalized.ed25519PrivateKey!).toString('base64');
  if (normalized.sigAlg === 'ed25519') {
    return edSigB64;
  }
  const rawMlSig = normalized.mlDsa65Sign!(new Uint8Array(msg.buffer, msg.byteOffset, msg.byteLength));
  if (
    typeof rawMlSig === 'object' &&
    rawMlSig !== null &&
    'then' in rawMlSig &&
    typeof (rawMlSig as PromiseLike<unknown>).then === 'function'
  ) {
    throw new Error(
      'signAuditEnvelopePreimage() received an async Promise from mlDsa65Sign; use signAuditEnvelopePreimageAsync() instead.',
    );
  }
  const mlSigB64 = encodeMlDsa65SignatureToBase64(rawMlSig as Uint8Array | string);
  return `ed25519.${edSigB64}.mldsa65.${mlSigB64}`;
}

/**
 * Asynchronously signs a domain-separated audit envelope preimage (supporting async Rust/HSM
 * `mlDsa65Sign` providers for `'ed25519+ml-dsa-65'`).
 */
export async function signAuditEnvelopePreimageAsync(
  input: {
    readonly chainId: string;
    readonly seq: number;
    readonly entrySha256: string;
  },
  signingKey: AuditSigningKeyConfig,
): Promise<string> {
  const normalized = normalizeAuditSigningKey(signingKey);
  return signWithNormalizedKey(input.chainId, input.seq, input.entrySha256, normalized);
}

async function signWithNormalizedKey(
  chainId: string,
  seq: number,
  entrySha256: string,
  key: NormalizedSigningKey,
): Promise<string> {
  const msg = buildAuditSigningMessage(chainId, seq, entrySha256);
  if (key.sigAlg === 'hmac-sha256') {
    return createHmac('sha256', key.hmacKey!).update(msg).digest('hex');
  }
  const edSigB64 = cryptoSign(null, msg, key.ed25519PrivateKey!).toString('base64');
  if (key.sigAlg === 'ed25519') {
    return edSigB64;
  }
  const rawMlSig = await key.mlDsa65Sign!(new Uint8Array(msg.buffer, msg.byteOffset, msg.byteLength));
  const mlSigB64 = encodeMlDsa65SignatureToBase64(rawMlSig);
  return `ed25519.${edSigB64}.mldsa65.${mlSigB64}`;
}

function isHybridVerificationKey(
  value: string | Buffer | KeyObject | HybridAuditVerificationKey,
): value is HybridAuditVerificationKey {
  return (
    typeof value === 'object' &&
    value !== null &&
    !Buffer.isBuffer(value) &&
    'ed25519PublicKey' in value &&
    'mlDsa65PublicKey' in value
  );
}

/**
 * Verifies the cryptographic HMAC-SHA256, Ed25519, or hybrid `ed25519+ml-dsa-65`
 * signature of a `SignedAuditEnvelopeV2`.
 */
export function verifyAuditEnvelopeSignature(
  envelope: SignedAuditEnvelopeV2,
  verificationKey: string | Buffer | KeyObject | HybridAuditVerificationKey,
): boolean {
  const msg = buildAuditSigningMessage(envelope.chainId, envelope.seq, envelope.entrySha256);
  if (envelope.sigAlg === 'hmac-sha256') {
    if (!SHA256_HEX_REGEX.test(envelope.signature) || isHybridVerificationKey(verificationKey)) {
      return false;
    }
    const keyBuf =
      typeof verificationKey === 'string'
        ? Buffer.from(verificationKey, 'utf8')
        : Buffer.isBuffer(verificationKey)
          ? verificationKey
          : null;
    if (keyBuf === null || keyBuf.byteLength === 0) {
      return false;
    }
    const expected = createHmac('sha256', keyBuf).update(msg).digest();
    const actual = Buffer.from(envelope.signature, 'hex');
    if (actual.byteLength !== expected.byteLength) {
      return false;
    }
    return timingSafeEqual(actual, expected);
  }
  if (envelope.sigAlg === 'ed25519') {
    if (isHybridVerificationKey(verificationKey)) {
      return false;
    }
    try {
      const sigBytes = Buffer.from(envelope.signature, 'base64');
      if (sigBytes.byteLength !== 64 || !isCanonicalBase64(envelope.signature)) {
        return false;
      }
      const pubKey =
        typeof verificationKey === 'string' || Buffer.isBuffer(verificationKey)
          ? createPublicKey(verificationKey)
          : verificationKey;
      if (pubKey.asymmetricKeyType !== 'ed25519') {
        return false;
      }
      return cryptoVerify(null, msg, pubKey, sigBytes);
    } catch {
      return false;
    }
  }
  if (envelope.sigAlg === 'ed25519+ml-dsa-65') {
    if (!isHybridVerificationKey(verificationKey)) {
      return false;
    }
    try {
      const parsedWire = parseHybridEd25519MlDsa65WireSignature(envelope.signature);
      if (parsedWire === null) {
        return false;
      }
      const edPubKey =
        typeof verificationKey.ed25519PublicKey === 'string' ||
        Buffer.isBuffer(verificationKey.ed25519PublicKey)
          ? createPublicKey(verificationKey.ed25519PublicKey)
          : verificationKey.ed25519PublicKey;
      if (edPubKey.asymmetricKeyType !== 'ed25519') {
        return false;
      }
      if (!cryptoVerify(null, msg, edPubKey, parsedWire.edSigBytes)) {
        return false;
      }
      const mlPubKeyBytes = parseMlDsa65PublicKeyBytes(verificationKey.mlDsa65PublicKey);
      if (mlPubKeyBytes === null) {
        return false;
      }
      const msgView = new Uint8Array(msg.buffer, msg.byteOffset, msg.byteLength);
      const mlVerifier =
        verificationKey.mlDsa65Verify ??
        ((m: Uint8Array, sig: Uint8Array, pk: Uint8Array) => verifyMlDsa65(pk, m, sig));
      return mlVerifier(msgView, parsedWire.mlSigBytes, mlPubKeyBytes);
    } catch {
      return false;
    }
  }
  return false;
}

/**
 * Parses `kid:secret,kid2:secret2` HMAC key rings for `j-decision audit-verify --hmac-keys-env`.
 */
export function parseHmacKeyRingString(raw: string): Record<string, string> {
  const out: Record<string, string> = Object.create(null) as Record<string, string>;
  const parts = raw
    .split(',')
    .map((p) => p.trim())
    .filter((p) => p.length > 0);
  if (parts.length === 0) {
    throw new Error('HMAC key ring must contain at least one "kid:secret" entry.');
  }
  for (const part of parts) {
    const colon = part.indexOf(':');
    if (colon <= 0 || colon === part.length - 1) {
      throw new Error('Invalid HMAC key ring entry; expected "kid:secret" pairs separated by commas.');
    }
    const kid = part.slice(0, colon).trim();
    const secret = part.slice(colon + 1).trim();
    if (!VALID_KEY_ID_REGEX.test(kid)) {
      throw new Error(`Invalid HMAC keyId "${kid}".`);
    }
    if (secret.length === 0 || FORBIDDEN_SECRET_CONTROL_REGEX.test(secret)) {
      throw new Error(`Invalid HMAC secret for keyId "${kid}".`);
    }
    if (Object.hasOwn(out, kid)) {
      throw new Error(`Duplicate HMAC keyId "${kid}" in key ring.`);
    }
    out[kid] = secret;
  }
  return out;
}

function parseEntryObject(obj: Record<string, unknown>, lineContext: string): ShadowOverrideEntry {
  assertNoRawHiddenState(obj, lineContext);

  const timestampIso = assertIsoTimestamp(obj.timestampIso, 'timestampIso');
  const requestSha256 = assertHexSha256(obj.requestSha256, 'requestSha256');
  const questionId = assertNonEmptyString(obj.questionId, 'questionId');
  const modelTopOption = assertNonEmptyString(obj.modelTopOption, 'modelTopOption');
  const humanSelectedOption = assertNonEmptyString(obj.humanSelectedOption, 'humanSelectedOption');
  const language = assertLanguage(obj.language);
  const domain = assertNonEmptyString(obj.domain, 'domain');
  if (typeof obj.contextSnippet !== 'string') {
    throw new Error(`ShadowOverrideEntry field "contextSnippet" at ${lineContext} must be a string.`);
  }
  if (obj.reason !== undefined && typeof obj.reason !== 'string') {
    throw new Error(`ShadowOverrideEntry field "reason" at ${lineContext} must be a string.`);
  }

  const eventKind =
    obj.eventKind !== undefined ? assertEventKind(obj.eventKind, lineContext) : undefined;
  const questionType =
    obj.questionType !== undefined ? assertQuestionType(obj.questionType, lineContext) : undefined;

  let optionKeys: string[] | undefined;
  if (obj.optionKeys !== undefined) {
    if (!Array.isArray(obj.optionKeys) || obj.optionKeys.some((k) => typeof k !== 'string' || k.length === 0)) {
      throw new Error(`ShadowOverrideEntry field "optionKeys" at ${lineContext} must be an array of non-empty strings.`);
    }
    optionKeys = obj.optionKeys as string[];
  }

  let debiasedLogits: number[] | undefined;
  if (obj.debiasedLogits !== undefined) {
    if (
      !Array.isArray(obj.debiasedLogits) ||
      obj.debiasedLogits.length < 2 ||
      obj.debiasedLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`ShadowOverrideEntry field "debiasedLogits" at ${lineContext} must be >= 2 finite numbers.`);
    }
    debiasedLogits = obj.debiasedLogits as number[];
  }

  let oodDistance: number | undefined;
  if (obj.oodDistance !== undefined) {
    if (typeof obj.oodDistance !== 'number' || !Number.isFinite(obj.oodDistance) || obj.oodDistance < 0) {
      throw new Error(`ShadowOverrideEntry field "oodDistance" at ${lineContext} must be a finite number >= 0.`);
    }
    oodDistance = obj.oodDistance;
  }

  const whitenedProjection128d =
    obj.whitenedProjection128d !== undefined
      ? normalizeWhitenedProjection128d(obj.whitenedProjection128d, lineContext)
      : undefined;

  let receiptSha256: string | undefined;
  if (obj.receiptSha256 !== undefined) {
    receiptSha256 = assertHexSha256(obj.receiptSha256, 'receiptSha256');
  }
  let actorId: string | undefined;
  if (obj.actorId !== undefined) {
    actorId = assertNonEmptyString(obj.actorId, 'actorId');
  }
  let gateAction: string | undefined;
  if (obj.gateAction !== undefined) {
    gateAction = assertNonEmptyString(obj.gateAction, 'gateAction');
  }
  let gateReasonCode: string | undefined;
  if (obj.gateReasonCode !== undefined) {
    gateReasonCode = assertNonEmptyString(obj.gateReasonCode, 'gateReasonCode');
  }
  let gateReceiptSha256: string | undefined;
  if (obj.gateReceiptSha256 !== undefined) {
    gateReceiptSha256 = assertHexSha256(obj.gateReceiptSha256, 'gateReceiptSha256');
  }

  return {
    timestampIso,
    requestSha256,
    questionId,
    modelTopOption,
    humanSelectedOption,
    language,
    domain,
    contextSnippet: obj.contextSnippet,
    ...(obj.reason !== undefined ? { reason: obj.reason } : {}),
    ...(eventKind !== undefined ? { eventKind } : {}),
    ...(questionType !== undefined ? { questionType } : {}),
    ...(optionKeys !== undefined ? { optionKeys } : {}),
    ...(debiasedLogits !== undefined ? { debiasedLogits } : {}),
    ...(oodDistance !== undefined ? { oodDistance } : {}),
    ...(whitenedProjection128d !== undefined ? { whitenedProjection128d } : {}),
    ...(receiptSha256 !== undefined ? { receiptSha256 } : {}),
    ...(actorId !== undefined ? { actorId } : {}),
    ...(gateAction !== undefined ? { gateAction } : {}),
    ...(gateReasonCode !== undefined ? { gateReasonCode } : {}),
    ...(gateReceiptSha256 !== undefined ? { gateReceiptSha256 } : {}),
  };
}

const ALLOWED_AUDIT_ENVELOPE_V2_KEYS = new Set([
  'schemaVersion',
  'chainId',
  'seq',
  'prevEntryHash',
  'entrySha256',
  'keyId',
  'sigAlg',
  'signature',
  'payload',
]);

function parseAuditEnvelopeV2Object(
  obj: Record<string, unknown>,
  lineContext: string,
): SignedAuditEnvelopeV2 {
  if (obj.schemaVersion !== 2) {
    throw new Error(`Audit envelope at ${lineContext} must have schemaVersion === 2.`);
  }
  for (const key of Object.keys(obj)) {
    if (!ALLOWED_AUDIT_ENVELOPE_V2_KEYS.has(key)) {
      throw new Error(`Audit envelope at ${lineContext} contains unexpected top-level property "${key}".`);
    }
  }
  const chainId = assertNonEmptyString(obj.chainId, 'chainId');
  if (typeof obj.seq !== 'number' || !Number.isSafeInteger(obj.seq) || obj.seq < 1) {
    throw new Error(`Audit envelope field "seq" at ${lineContext} must be a positive integer >= 1.`);
  }
  const prevEntryHash = assertHexSha256(obj.prevEntryHash, 'prevEntryHash');
  const entrySha256 = assertHexSha256(obj.entrySha256, 'entrySha256');
  const keyId = assertNonEmptyString(obj.keyId, 'keyId');
  if (!VALID_KEY_ID_REGEX.test(keyId)) {
    throw new Error(`Audit envelope field "keyId" at ${lineContext} is invalid.`);
  }
  if (
    obj.sigAlg !== 'hmac-sha256' &&
    obj.sigAlg !== 'ed25519' &&
    obj.sigAlg !== 'ed25519+ml-dsa-65'
  ) {
    throw new Error(
      `Audit envelope field "sigAlg" at ${lineContext} must be 'hmac-sha256', 'ed25519', or 'ed25519+ml-dsa-65'.`,
    );
  }
  const signature = assertNonEmptyString(obj.signature, 'signature');
  if (typeof obj.payload !== 'object' || obj.payload === null || Array.isArray(obj.payload)) {
    throw new Error(`Audit envelope field "payload" at ${lineContext} must be a JSON object.`);
  }
  const payloadObj = obj.payload as Record<string, unknown>;
  let payload: AuditEnvelopePayload;
  if (payloadObj.eventKind === 'chain_rotation_checkpoint') {
    const timestampIso = assertIsoTimestamp(payloadObj.timestampIso, 'payload.timestampIso');
    payload = {
      eventKind: 'chain_rotation_checkpoint',
      timestampIso,
      ...(typeof payloadObj.rotatedFromFile === 'string'
        ? { rotatedFromFile: payloadObj.rotatedFromFile }
        : {}),
      ...(typeof payloadObj.rotatedToFile === 'string'
        ? { rotatedToFile: payloadObj.rotatedToFile }
        : {}),
      ...(typeof payloadObj.reason === 'string' ? { reason: payloadObj.reason } : {}),
    };
  } else if (payloadObj.eventKind === 'chain_key_rotation') {
    const timestampIso = assertIsoTimestamp(payloadObj.timestampIso, 'payload.timestampIso');
    const previousKeyId = assertNonEmptyString(payloadObj.previousKeyId, 'payload.previousKeyId');
    const nextKeyId = assertNonEmptyString(payloadObj.nextKeyId, 'payload.nextKeyId');
    if (
      payloadObj.nextSigAlg !== 'hmac-sha256' &&
      payloadObj.nextSigAlg !== 'ed25519' &&
      payloadObj.nextSigAlg !== 'ed25519+ml-dsa-65'
    ) {
      throw new Error(
        `Audit envelope payload.nextSigAlg at ${lineContext} must be 'hmac-sha256', 'ed25519', or 'ed25519+ml-dsa-65'.`,
      );
    }
    payload = {
      eventKind: 'chain_key_rotation',
      timestampIso,
      previousKeyId,
      nextKeyId,
      nextSigAlg: payloadObj.nextSigAlg,
      ...(typeof payloadObj.reason === 'string' ? { reason: payloadObj.reason } : {}),
    };
  } else {
    payload = parseEntryObject(payloadObj, `${lineContext}.payload`);
  }

  return {
    schemaVersion: 2,
    chainId,
    seq: obj.seq,
    prevEntryHash,
    entrySha256,
    keyId,
    sigAlg: obj.sigAlg,
    signature,
    payload,
  };
}

function parseLineAsEntryOrEnvelope(
  rawLine: string,
  lineNumber: number,
): { readonly envelope?: SignedAuditEnvelopeV2; readonly entry?: ShadowOverrideEntry } {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawLine);
  } catch (err) {
    throw new Error(
      `Corrupt JSONL in shadow override log at line ${lineNumber}: ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error(`Shadow override log line ${lineNumber} must be a JSON object.`);
  }
  const obj = parsed as Record<string, unknown>;
  if (obj.schemaVersion === 2) {
    const envelope = parseAuditEnvelopeV2Object(obj, `line ${lineNumber}`);
    const payload = envelope.payload;
    if (
      payload.eventKind === 'chain_rotation_checkpoint' ||
      payload.eventKind === 'chain_key_rotation'
    ) {
      return { envelope };
    }
    return { envelope, entry: payload as ShadowOverrideEntry };
  }
  return { entry: parseEntryObject(obj, `line ${lineNumber}`) };
}

export function sanitizePodName(raw: string): string {
  const replaced = raw.trim().replace(/[^A-Za-z0-9._-]+/g, '-');
  let start = 0;
  let end = replaced.length;
  while (start < end && replaced.charCodeAt(start) === 0x2d /* '-' */) {
    start += 1;
  }
  while (end > start && replaced.charCodeAt(end - 1) === 0x2d /* '-' */) {
    end -= 1;
  }
  const cleaned = start === 0 && end === replaced.length ? replaced : replaced.slice(start, end);
  return cleaned.length > 0 ? cleaned.slice(0, 48) : 'pod';
}

function buildRotatedFilePath(filePath: string, partIndex: number): string {
  const dir = path.dirname(filePath);
  const ext = path.extname(filePath);
  const base = ext.length > 0 ? path.basename(filePath, ext) : path.basename(filePath);
  const padded = String(partIndex).padStart(4, '0');
  return path.join(dir, `${base}.part-${padded}${ext}`);
}

/**
 * Append-only JSONL audit & override logger enforcing Saudi PDPL Article 29
 * unmasked PII detection (`reject`) or keyed HMAC-SHA256 tokenization (`redact`, supporting
 * versioned `pii_hash:v<N>:<16hex>` and hash-only snippets), optional keyed HMAC-SHA256 / Ed25519
 * `schemaVersion: 2` multi-pod `chainId` envelopes with live key rotation and file rotation,
 * durable `fh.datasync()`, and K8s `fsGroup` directory support.
 */
export class ShadowOverrideLogger {
  readonly filePath: string;
  readonly mode: ShadowLoggerPiiMode;
  readonly maxSnippetChars: number;
  readonly chainId: string;
  readonly allowFsgroupDir: boolean;
  readonly redactSnippetsHashOnly: boolean;

  private activePiiKey: ResolvedActivePiiKey;
  private readonly allowUnsaltedHash: boolean;
  private readonly piiOptions?: DetectPiiOptions;
  private activeSigningKey?: NormalizedSigningKey;
  private readonly maxFileBytes?: number;
  private readonly siemSink?: 'none' | 'stdout' | ((line: string) => void);
  private seq = 0;
  private startSeq = 0;
  private genesisHash = GENESIS_ENTRY_HASH;
  private prevEntryHash = GENESIS_ENTRY_HASH;
  private lastEntrySha256?: string;
  private lastKeyId?: string;
  private lastSigAlg?: AuditSigAlg;
  private rotationPartCounter = 0;
  private readonly rotatedFiles: string[] = [];
  private writeQueue: Promise<void> = Promise.resolve();

  constructor(options: ShadowOverrideLoggerOptions) {
    if (typeof options.filePath !== 'string' || options.filePath.trim().length === 0) {
      throw new Error('ShadowOverrideLogger requires a non-empty filePath.');
    }
    const maxSnippetChars = options.maxSnippetChars ?? 512;
    if (!Number.isInteger(maxSnippetChars) || maxSnippetChars < 32) {
      throw new Error(`Invalid maxSnippetChars "${maxSnippetChars}"; must be an integer >= 32.`);
    }
    if (options.maxFileBytes !== undefined) {
      if (!Number.isInteger(options.maxFileBytes) || options.maxFileBytes < 512) {
        throw new Error(
          `Invalid maxFileBytes "${String(options.maxFileBytes)}"; must be an integer >= 512.`,
        );
      }
      this.maxFileBytes = options.maxFileBytes;
    }

    this.filePath = options.filePath;
    this.mode = options.mode ?? 'redact';
    this.maxSnippetChars = maxSnippetChars;
    this.allowUnsaltedHash = options.allowUnsaltedHash === true;
    this.allowFsgroupDir = options.allowFsgroupDir === true;
    this.redactSnippetsHashOnly = options.redactSnippetsHashOnly === true;
    if (options.siemSink !== undefined) {
      this.siemSink = options.siemSink;
    }

    const podPrefix = sanitizePodName(options.podName ?? process.env.HOSTNAME ?? os.hostname());
    if (options.chainId !== undefined) {
      if (typeof options.chainId !== 'string' || options.chainId.trim().length === 0) {
        throw new Error('ShadowOverrideLogger chainId must be a non-empty string when provided.');
      }
      this.chainId = options.chainId.trim();
    } else {
      this.chainId = `${podPrefix}-${randomUUID()}`;
    }

    if (options.categories !== undefined || options.includeCorporateTin === true) {
      this.piiOptions = {
        ...(options.categories !== undefined ? { categories: options.categories } : {}),
        ...(options.includeCorporateTin === true ? { includeCorporateTin: true } : {}),
      };
    }

    if (
      options.hashSalt !== undefined ||
      options.piiKeys !== undefined ||
      this.mode === 'redact'
    ) {
      this.activePiiKey = resolveActivePiiKey({
        ...(options.hashSalt !== undefined ? { hashSalt: options.hashSalt } : {}),
        ...(options.hashSaltVersion !== undefined
          ? { hashSaltVersion: options.hashSaltVersion }
          : {}),
        ...(options.piiKeys !== undefined ? { piiKeys: options.piiKeys } : {}),
        allowUnsaltedHash: this.allowUnsaltedHash,
      });
    } else {
      this.activePiiKey = {};
    }

    if (options.signingKey !== undefined) {
      this.activeSigningKey = normalizeAuditSigningKey(options.signingKey);
    }
  }

  /**
   * Returns `true` when keyed HMAC-SHA256 / Ed25519 `schemaVersion: 2` SIEM signing is active.
   */
  isSignedAuditEnabled(): boolean {
    return this.activeSigningKey !== undefined;
  }

  /**
   * Returns rotated log part file paths generated during this logger's lifetime (in chronological order).
   */
  getRotatedFiles(): readonly string[] {
    return this.rotatedFiles.slice();
  }

  /**
   * Returns the current chain anchor manifest checkpoint for offline prefix+suffix truncation verification.
   */
  getAnchorManifest(): AuditAnchorManifest | undefined {
    if (
      this.activeSigningKey === undefined ||
      this.seq === 0 ||
      this.lastEntrySha256 === undefined ||
      this.lastKeyId === undefined ||
      this.lastSigAlg === undefined
    ) {
      return undefined;
    }
    return {
      schemaVersion: 1,
      chainId: this.chainId,
      startSeq: this.startSeq,
      endSeq: this.seq,
      genesisHash: this.genesisHash,
      tipEntrySha256: this.lastEntrySha256,
      tipKeyId: this.lastKeyId,
      tipSigAlg: this.lastSigAlg,
      generatedAtIso: new Date().toISOString(),
    };
  }

  /**
   * Live-rotates the PII HMAC tokenization key (`v2:<32+char>,v1:<32+char>` or plain `>= 32`-char secret).
   * Validates before mutating so invalid secrets never disrupt logging.
   */
  rotatePiiKeys(
    next: string | readonly VersionedPiiKey[],
    hashSaltVersion?: number,
  ): void {
    const resolved = Array.isArray(next)
      ? resolveActivePiiKey({ piiKeys: next })
      : resolveActivePiiKey({
          hashSalt: next as string,
          ...(hashSaltVersion !== undefined ? { hashSaltVersion } : {}),
        });
    this.activePiiKey = resolved;
  }

  /**
   * Eagerly verifies the shadow-log parent directory satisfies non-symlink, ownership/fsGroup, and mode checks.
   */
  async validateParentDirectory(): Promise<void> {
    await assertShadowLogParentDir(this.filePath, {
      allowFsgroupDir: this.allowFsgroupDir,
    });
  }

  private async ensurePrivateParentDir(): Promise<void> {
    await assertShadowLogParentDir(this.filePath, {
      allowFsgroupDir: this.allowFsgroupDir,
    });
    const parentDir = path.dirname(this.filePath);
    try {
      const existing = await fs.lstat(parentDir);
      assertPrivateDirStat(parentDir, existing, this.allowFsgroupDir);
      return;
    } catch (err) {
      if (
        typeof err !== 'object' ||
        err === null ||
        !('code' in err) ||
        (err as { code?: unknown }).code !== 'ENOENT'
      ) {
        throw err;
      }
    }

    await fs.mkdir(parentDir, {
      recursive: true,
      mode: this.allowFsgroupDir ? 0o750 : 0o700,
    });
    const created = await fs.lstat(parentDir);
    assertPrivateDirStat(parentDir, created, this.allowFsgroupDir);
  }

  private emitToSiemSink(lineWithNewline: string): void {
    if (this.siemSink === undefined || this.siemSink === 'none') {
      return;
    }
    if (this.siemSink === 'stdout') {
      process.stdout.write(lineWithNewline);
      return;
    }
    this.siemSink(lineWithNewline.endsWith('\n') ? lineWithNewline.slice(0, -1) : lineWithNewline);
  }

  private async buildNextEnvelope(
    payload: AuditEnvelopePayload,
    signingKey: NormalizedSigningKey,
  ): Promise<SignedAuditEnvelopeV2> {
    const nextSeq = this.seq + 1;
    const prevHash = this.seq === 0 ? this.genesisHash : this.prevEntryHash;
    const entrySha256 = computeAuditEnvelopeEntrySha256({
      schemaVersion: 2,
      chainId: this.chainId,
      seq: nextSeq,
      prevEntryHash: prevHash,
      keyId: signingKey.keyId,
      sigAlg: signingKey.sigAlg,
      payload,
    });
    const signature = await signWithNormalizedKey(this.chainId, nextSeq, entrySha256, signingKey);
    return {
      schemaVersion: 2,
      chainId: this.chainId,
      seq: nextSeq,
      prevEntryHash: prevHash,
      entrySha256,
      keyId: signingKey.keyId,
      sigAlg: signingKey.sigAlg,
      signature,
      payload,
    };
  }

  private commitEnvelopeState(env: SignedAuditEnvelopeV2): void {
    if (this.startSeq === 0) {
      this.startSeq = env.seq;
    }
    this.seq = env.seq;
    this.prevEntryHash = env.entrySha256;
    this.lastEntrySha256 = env.entrySha256;
    this.lastKeyId = env.keyId;
    this.lastSigAlg = env.sigAlg;
  }

  private async writeDurableLineToPath(targetPath: string, line: string): Promise<void> {
    const openFlags =
      fsConstants.O_WRONLY |
      fsConstants.O_APPEND |
      fsConstants.O_CREAT |
      fsConstants.O_NOFOLLOW |
      fsConstants.O_NONBLOCK;
    const fileMode = this.allowFsgroupDir ? 0o640 : 0o600;
    const fh = await fs.open(targetPath, openFlags, fileMode);
    try {
      const st = await fh.stat();
      assertPrivateFileStat(targetPath, st, 'append', this.allowFsgroupDir);
      await fh.writeFile(line, 'utf8');
      await fh.datasync();
    } finally {
      await fh.close();
    }
  }

  private async maybeRotateFileLocked(nextLineBytes: number): Promise<boolean> {
    if (this.maxFileBytes === undefined) {
      return false;
    }
    let currentSize = 0;
    try {
      const st = await fs.lstat(this.filePath);
      if (st.isSymbolicLink() || !st.isFile()) {
        throw new Error(`Refusing to rotate non-regular shadow log "${this.filePath}".`);
      }
      currentSize = st.size;
    } catch (err) {
      if (
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        (err as { code?: unknown }).code === 'ENOENT'
      ) {
        return false;
      }
      throw err;
    }

    if (currentSize === 0 || currentSize + nextLineBytes <= this.maxFileBytes) {
      return false;
    }

    // Reserve next unused part filename
    let candidatePath: string;
    do {
      this.rotationPartCounter += 1;
      candidatePath = buildRotatedFilePath(this.filePath, this.rotationPartCounter);
      try {
        await fs.lstat(candidatePath);
        // Exists; keep incrementing
      } catch (err) {
        if (
          typeof err === 'object' &&
          err !== null &&
          'code' in err &&
          (err as { code?: unknown }).code === 'ENOENT'
        ) {
          break;
        }
        throw err;
      }
    } while (true);

    if (this.activeSigningKey !== undefined) {
      const checkpointPayload: AuditChainRotationCheckpointPayload = {
        eventKind: 'chain_rotation_checkpoint',
        timestampIso: new Date().toISOString(),
        rotatedFromFile: path.basename(candidatePath),
        rotatedToFile: path.basename(this.filePath),
        reason: `max_file_bytes_${this.maxFileBytes}`,
      };
      const checkpointEnv = await this.buildNextEnvelope(checkpointPayload, this.activeSigningKey);
      const checkpointLine = `${JSON.stringify(checkpointEnv)}\n`;
      await this.writeDurableLineToPath(this.filePath, checkpointLine);
      this.commitEnvelopeState(checkpointEnv);
      this.emitToSiemSink(checkpointLine);
    }

    await fs.rename(this.filePath, candidatePath);
    this.rotatedFiles.push(candidatePath);
    return true;
  }

  private enqueueDurableOperation<T>(fn: () => Promise<T>): Promise<T> {
    const prevQueue = this.writeQueue;
    let result!: T;
    const operation = (async () => {
      try {
        await prevQueue;
      } catch {
        // Previous append rejection was already propagated to its own caller.
      }
      result = await fn();
    })();
    this.writeQueue = operation;
    return operation.then(() => result);
  }

  /**
   * Emits a `chain_key_rotation` record signed by the **outgoing** key linking to `nextKey.keyId`,
   * durably `datasync()`s it, and atomically switches subsequent records to `nextKey`.
   */
  async rotateSigningKey(
    nextKey: AuditSigningKeyConfig,
    reason?: string,
  ): Promise<SignedAuditEnvelopeV2> {
    if (this.activeSigningKey === undefined) {
      throw new Error(
        'ShadowOverrideLogger.rotateSigningKey requires signed audit mode (configure signingKey first).',
      );
    }
    const normalizedNext = normalizeAuditSigningKey(nextKey);
    return this.enqueueDurableOperation(async () => {
      await this.ensurePrivateParentDir();
      const outgoing = this.activeSigningKey!;
      const payload: AuditChainKeyRotationPayload = {
        eventKind: 'chain_key_rotation',
        timestampIso: new Date().toISOString(),
        previousKeyId: outgoing.keyId,
        nextKeyId: normalizedNext.keyId,
        nextSigAlg: normalizedNext.sigAlg,
        ...(reason !== undefined && reason.trim().length > 0 ? { reason: reason.trim() } : {}),
      };
      const env = await this.buildNextEnvelope(payload, outgoing);
      const line = `${JSON.stringify(env)}\n`;
      await this.writeDurableLineToPath(this.filePath, line);
      this.commitEnvelopeState(env);
      this.activeSigningKey = normalizedNext;
      this.emitToSiemSink(line);
      return env;
    });
  }

  /**
   * Emits a signed `chain_rotation_checkpoint` record for periodic SIEM anchoring / handoff.
   */
  async writeRotationCheckpoint(reason?: string): Promise<SignedAuditEnvelopeV2> {
    if (this.activeSigningKey === undefined) {
      throw new Error(
        'ShadowOverrideLogger.writeRotationCheckpoint requires signed audit mode (configure signingKey first).',
      );
    }
    return this.enqueueDurableOperation(async () => {
      await this.ensurePrivateParentDir();
      const payload: AuditChainRotationCheckpointPayload = {
        eventKind: 'chain_rotation_checkpoint',
        timestampIso: new Date().toISOString(),
        ...(reason !== undefined && reason.trim().length > 0 ? { reason: reason.trim() } : {}),
      };
      const env = await this.buildNextEnvelope(payload, this.activeSigningKey!);
      const line = `${JSON.stringify(env)}\n`;
      await this.writeDurableLineToPath(this.filePath, line);
      this.commitEnvelopeState(env);
      this.emitToSiemSink(line);
      return env;
    });
  }

  /**
   * Validates, scans/masks PDPL Article 29 PII, optionally signs as a `schemaVersion: 2`
   * hash-chained envelope, and durably appends one JSONL record (`fh.datasync()`).
   */
  async append(input: ShadowOverrideInput): Promise<ShadowOverrideEntry> {
    assertNoRawHiddenState(input as unknown as Record<string, unknown>, 'ShadowOverrideLogger.append');

    const activePiiKey = this.activePiiKey;
    const timestampIso =
      input.timestampIso !== undefined
        ? assertIsoTimestamp(input.timestampIso, 'timestampIso')
        : new Date().toISOString();
    const requestSha256 = assertHexSha256(input.requestSha256, 'requestSha256');
    const questionId = sanitizeField(
      'questionId',
      assertNonEmptyString(input.questionId, 'questionId'),
      this.mode,
      activePiiKey,
      this.allowUnsaltedHash,
      this.piiOptions,
    );
    const modelTopOption = sanitizeField(
      'modelTopOption',
      assertNonEmptyString(input.modelTopOption, 'modelTopOption'),
      this.mode,
      activePiiKey,
      this.allowUnsaltedHash,
      this.piiOptions,
    );
    const humanSelectedOption = sanitizeField(
      'humanSelectedOption',
      assertNonEmptyString(input.humanSelectedOption, 'humanSelectedOption'),
      this.mode,
      activePiiKey,
      this.allowUnsaltedHash,
      this.piiOptions,
    );
    const language = assertLanguage(input.language);
    const domain = sanitizeField(
      'domain',
      assertNonEmptyString(input.domain, 'domain'),
      this.mode,
      activePiiKey,
      this.allowUnsaltedHash,
      this.piiOptions,
    );

    if (typeof input.contextSnippet !== 'string') {
      throw new Error('ShadowOverrideEntry field "contextSnippet" must be a string.');
    }
    let contextSnippet: string;
    if (this.redactSnippetsHashOnly) {
      if (this.mode === 'reject') {
        // Still reject raw PII in reject mode
        sanitizeField(
          'contextSnippet',
          input.contextSnippet,
          this.mode,
          activePiiKey,
          this.allowUnsaltedHash,
          this.piiOptions,
        );
      }
      contextSnippet =
        input.contextSnippet.trim().length === 0
          ? ''
          : computePiiHashToken(
              input.contextSnippet,
              activePiiKey.secret,
              activePiiKey.version,
            );
    } else {
      const sanitizedSnippetFull = sanitizeField(
        'contextSnippet',
        input.contextSnippet,
        this.mode,
        activePiiKey,
        this.allowUnsaltedHash,
        this.piiOptions,
      );
      contextSnippet = truncatePreservingTokens(sanitizedSnippetFull, this.maxSnippetChars);
    }

    let sanitizedReason: string | undefined;
    if (input.reason !== undefined) {
      if (typeof input.reason !== 'string') {
        throw new Error('ShadowOverrideEntry field "reason" must be a string when provided.');
      }
      sanitizedReason = truncatePreservingTokens(
        sanitizeField(
          'reason',
          input.reason,
          this.mode,
          activePiiKey,
          this.allowUnsaltedHash,
          this.piiOptions,
        ),
        MAX_REASON_CHARS,
      );
    }

    const eventKind =
      input.eventKind !== undefined
        ? assertEventKind(input.eventKind, 'ShadowOverrideLogger.append')
        : undefined;
    const questionType =
      input.questionType !== undefined
        ? assertQuestionType(input.questionType, 'ShadowOverrideLogger.append')
        : undefined;

    let sanitizedOptionKeys: string[] | undefined;
    if (input.optionKeys !== undefined) {
      if (!Array.isArray(input.optionKeys) || input.optionKeys.length < 2) {
        throw new Error('ShadowOverrideInput.optionKeys must contain at least 2 option keys.');
      }
      sanitizedOptionKeys = input.optionKeys.map((k) =>
        sanitizeField(
          'optionKeys',
          assertNonEmptyString(k, 'optionKeys[]'),
          this.mode,
          activePiiKey,
          this.allowUnsaltedHash,
          this.piiOptions,
        ),
      );
    }

    let validatedLogits: number[] | undefined;
    if (input.debiasedLogits !== undefined) {
      if (
        !Array.isArray(input.debiasedLogits) ||
        input.debiasedLogits.length < 2 ||
        input.debiasedLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        throw new Error('ShadowOverrideInput.debiasedLogits must be >= 2 finite numbers.');
      }
      if (input.debiasedLogits.length > 255) {
        const err = new Error(
          `ERR_RAW_HIDDEN_STATE_FORBIDDEN: debiasedLogits length (${input.debiasedLogits.length}) exceeds 255.`,
        ) as Error & { code: string };
        err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
        throw err;
      }
      validatedLogits = input.debiasedLogits.slice();
    }

    let validatedOodDistance: number | undefined;
    if (input.oodDistance !== undefined) {
      if (typeof input.oodDistance !== 'number' || !Number.isFinite(input.oodDistance) || input.oodDistance < 0) {
        throw new Error('ShadowOverrideInput.oodDistance must be a finite number >= 0.');
      }
      validatedOodDistance = input.oodDistance;
    }

    const validatedWhitened128d =
      input.whitenedProjection128d !== undefined
        ? normalizeWhitenedProjection128d(input.whitenedProjection128d, 'ShadowOverrideLogger.append')
        : undefined;

    const receiptSha256 =
      input.receiptSha256 !== undefined
        ? assertHexSha256(input.receiptSha256, 'receiptSha256')
        : undefined;
    const actorId =
      input.actorId !== undefined
        ? sanitizeField(
            'actorId',
            assertNonEmptyString(input.actorId, 'actorId'),
            this.mode,
            activePiiKey,
            this.allowUnsaltedHash,
            this.piiOptions,
          )
        : undefined;
    const gateAction =
      input.gateAction !== undefined
        ? assertNonEmptyString(input.gateAction, 'gateAction')
        : undefined;
    const gateReasonCode =
      input.gateReasonCode !== undefined
        ? assertNonEmptyString(input.gateReasonCode, 'gateReasonCode')
        : undefined;
    const gateReceiptSha256 =
      input.gateReceiptSha256 !== undefined
        ? assertHexSha256(input.gateReceiptSha256, 'gateReceiptSha256')
        : undefined;

    const entry: ShadowOverrideEntry = {
      timestampIso,
      requestSha256,
      questionId,
      modelTopOption,
      humanSelectedOption,
      language,
      domain,
      contextSnippet,
      ...(sanitizedReason !== undefined ? { reason: sanitizedReason } : {}),
      ...(eventKind !== undefined ? { eventKind } : {}),
      ...(questionType !== undefined ? { questionType } : {}),
      ...(sanitizedOptionKeys !== undefined ? { optionKeys: sanitizedOptionKeys } : {}),
      ...(validatedLogits !== undefined ? { debiasedLogits: validatedLogits } : {}),
      ...(validatedOodDistance !== undefined ? { oodDistance: validatedOodDistance } : {}),
      ...(validatedWhitened128d !== undefined ? { whitenedProjection128d: validatedWhitened128d } : {}),
      ...(receiptSha256 !== undefined ? { receiptSha256 } : {}),
      ...(actorId !== undefined ? { actorId } : {}),
      ...(gateAction !== undefined ? { gateAction } : {}),
      ...(gateReasonCode !== undefined ? { gateReasonCode } : {}),
      ...(gateReceiptSha256 !== undefined ? { gateReceiptSha256 } : {}),
    };

    await this.enqueueDurableOperation(async () => {
      await this.ensurePrivateParentDir();
      if (this.activeSigningKey !== undefined) {
        const preliminaryEnv = await this.buildNextEnvelope(entry, this.activeSigningKey);
        const preliminaryBytes = Buffer.byteLength(`${JSON.stringify(preliminaryEnv)}\n`, 'utf8');
        const rotated = await this.maybeRotateFileLocked(preliminaryBytes);
        const finalEnv = rotated
          ? await this.buildNextEnvelope(entry, this.activeSigningKey)
          : preliminaryEnv;
        const line = `${JSON.stringify(finalEnv)}\n`;
        await this.writeDurableLineToPath(this.filePath, line);
        this.commitEnvelopeState(finalEnv);
        this.emitToSiemSink(line);
      } else {
        const line = `${JSON.stringify(entry)}\n`;
        await this.maybeRotateFileLocked(Buffer.byteLength(line, 'utf8'));
        await this.writeDurableLineToPath(this.filePath, line);
        this.emitToSiemSink(line);
      }
    });

    return entry;
  }

  /**
   * Awaits all queued shadow-log appends and their durable `datasync()` calls so graceful
   * shutdown drain never truncates audit records.
   */
  async flush(): Promise<void> {
    try {
      await this.writeQueue;
    } catch {
      // Prior append errors were already surfaced to their own callers.
    }
  }

  /**
   * Logs a structured override, confirmation, auto-escalation, or full verdict audit directly
   * from a `DecisionEvaluationResult` while enforcing PDPL Article 29 PII safety and banning
   * raw 2560D hidden-state vectors.
   */
  async appendFromVerdict(input: ShadowAppendFromVerdictInput): Promise<ShadowOverrideEntry> {
    const answer = input.verdict.answers[input.questionId];
    if (answer === undefined) {
      throw new Error(`Question "${input.questionId}" not found in DecisionEvaluationResult.answers.`);
    }

    const eventKind = assertEventKind(input.eventKind, 'ShadowOverrideLogger.appendFromVerdict');
    let humanSelectedOption: string;
    if (eventKind === 'human_override') {
      humanSelectedOption = assertNonEmptyString(input.humanSelectedOption, 'humanSelectedOption');
    } else if (eventKind === 'human_confirmed') {
      if (input.humanSelectedOption !== undefined && input.humanSelectedOption !== answer.topOption) {
        throw new Error(
          `eventKind "human_confirmed" requires humanSelectedOption === modelTopOption ("${answer.topOption}", got "${input.humanSelectedOption}").`,
        );
      }
      humanSelectedOption = answer.topOption;
    } else {
      humanSelectedOption = input.humanSelectedOption ?? answer.topOption;
    }

    const optionKeys = Object.keys(answer.probabilities);
    const debiasedLogits =
      answer.resolutionPath === 'layer0_deterministic' || Object.keys(answer.debiasedLogits).length === 0
        ? undefined
        : optionKeys.map((k) => answer.debiasedLogits[k]).filter((v): v is number => typeof v === 'number');

    const hasAlignedLogits =
      debiasedLogits !== undefined && debiasedLogits.length === optionKeys.length && optionKeys.length >= 2;

    const actorId = input.actorId ?? input.verdict.receipt.actorId;
    return this.append({
      ...(input.timestampIso !== undefined ? { timestampIso: input.timestampIso } : {}),
      requestSha256: input.requestSha256 ?? input.verdict.receipt.receiptSha256,
      questionId: input.questionId,
      modelTopOption: answer.topOption,
      humanSelectedOption,
      language: input.verdict.language,
      domain: input.domain,
      contextSnippet: input.contextSnippet,
      ...(input.reason !== undefined ? { reason: input.reason } : {}),
      eventKind,
      questionType: answer.questionType,
      ...(optionKeys.length >= 2 ? { optionKeys } : {}),
      ...(hasAlignedLogits ? { debiasedLogits } : {}),
      ...(input.verdict.ood.checked ? { oodDistance: input.verdict.ood.distance } : {}),
      ...(input.whitenedProjection128d !== undefined
        ? { whitenedProjection128d: input.whitenedProjection128d }
        : {}),
      receiptSha256: input.verdict.receipt.receiptSha256,
      ...(actorId !== undefined ? { actorId } : {}),
      ...(input.gateAction !== undefined ? { gateAction: input.gateAction } : {}),
      ...(input.gateReasonCode !== undefined ? { gateReasonCode: input.gateReasonCode } : {}),
      ...(input.gateReceiptSha256 !== undefined
        ? { gateReceiptSha256: input.gateReceiptSha256 }
        : {}),
    });
  }

  private async readRawFileContent(): Promise<string | undefined> {
    try {
      await this.writeQueue;
    } catch {
      // Failed prior write does not prevent reading previously persisted lines.
    }
    try {
      const parentDir = path.dirname(this.filePath);
      const dirSt = await fs.lstat(parentDir);
      assertPrivateDirStat(parentDir, dirSt, this.allowFsgroupDir);

      const fh = await fs.open(
        this.filePath,
        fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
      );
      try {
        const st = await fh.stat();
        assertPrivateFileStat(this.filePath, st, 'read', this.allowFsgroupDir);
        return await fh.readFile('utf8');
      } finally {
        await fh.close();
      }
    } catch (err) {
      if (
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        (err as { code?: unknown }).code === 'ENOENT'
      ) {
        return undefined;
      }
      throw err;
    }
  }

  /**
   * Reads all logged override/verdict entries from disk (supporting both legacy v1 JSONL lines
   * and signed `schemaVersion: 2` envelopes). Returns `[]` if the file does not yet exist.
   */
  async readAll(): Promise<ShadowOverrideEntry[]> {
    const raw = await this.readRawFileContent();
    if (raw === undefined) {
      return [];
    }

    const lines = raw.split('\n');
    const entries: ShadowOverrideEntry[] = [];
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      if (line === undefined || line.trim().length === 0) {
        continue;
      }
      const parsed = parseLineAsEntryOrEnvelope(line, i + 1);
      if (parsed.entry !== undefined) {
        entries.push(parsed.entry);
      }
    }
    return entries;
  }

  /**
   * Reads all `schemaVersion: 2` signed audit envelopes from disk.
   */
  async readAllEnvelopes(): Promise<SignedAuditEnvelopeV2[]> {
    const raw = await this.readRawFileContent();
    if (raw === undefined) {
      return [];
    }
    const lines = raw.split('\n');
    const envelopes: SignedAuditEnvelopeV2[] = [];
    for (let i = 0; i < lines.length; i += 1) {
      const line = lines[i];
      if (line === undefined || line.trim().length === 0) {
        continue;
      }
      const parsed = parseLineAsEntryOrEnvelope(line, i + 1);
      if (parsed.envelope === undefined) {
        throw new Error(`Line ${i + 1} in "${this.filePath}" is not a schemaVersion 2 signed audit envelope.`);
      }
      envelopes.push(parsed.envelope);
    }
    return envelopes;
  }
}

export interface AuditVerificationIssue {
  readonly code:
    | 'PARSE_ERROR'
    | 'NOT_ENVELOPE_V2'
    | 'EMPTY_LOG'
    | 'DUPLICATE_SEQ'
    | 'REORDERED_SEQ'
    | 'SEQ_GAP'
    | 'PREFIX_TRUNCATION'
    | 'GENESIS_HASH_MISMATCH'
    | 'BROKEN_HASH_CHAIN'
    | 'ENTRY_HASH_MISMATCH'
    | 'UNKNOWN_KEY_ID'
    | 'INVALID_SIGNATURE'
    | 'UNANNOUNCED_KEY_SWITCH'
    | 'EXPECTED_ROTATED_KEY'
    | 'KEY_ROTATION_KEY_MISMATCH'
    | 'NON_MONOTONIC_TIMESTAMP'
    | 'UNMASKED_PII_DETECTED'
    | 'SUFFIX_TRUNCATION'
    | 'ANCHOR_HASH_MISMATCH'
    | 'ANCHOR_CHAIN_MISSING';
  readonly message: string;
  readonly source?: string;
  readonly line?: number;
  readonly chainId?: string;
  readonly seq?: number;
}

export interface AuditChainVerificationSummary {
  readonly chainId: string;
  readonly entriesVerified: number;
  readonly firstSeq: number;
  readonly lastSeq: number;
  readonly keyIdsUsed: readonly string[];
  readonly keyRotations: number;
  readonly rotationCheckpoints: number;
  readonly tipEntrySha256: string;
}

export interface VerifyAuditLogLinesOptions {
  readonly hmacKeys?: Readonly<Record<string, string | Buffer>>;
  readonly ed25519PublicKeys?: Readonly<Record<string, string | Buffer | KeyObject>>;
  readonly mlDsa65PublicKeys?: Readonly<Record<string, Uint8Array | string>>;
  readonly mlDsa65Verify?: (
    message: Uint8Array,
    signature: Uint8Array,
    publicKey: Uint8Array,
  ) => boolean;
  readonly expectStartSeq?: number;
  readonly expectGenesisHash?: string;
  readonly anchorManifest?: AuditAnchorManifest;
  readonly verifyPiiClean?: boolean;
  readonly strictMonotonicTime?: boolean;
  readonly filterChainId?: string;
}

export type VerifyAuditLogOptions = VerifyAuditLogLinesOptions;

export interface VerifyAuditLogLinesResult {
  readonly ok: boolean;
  readonly totalEntries: number;
  readonly chains: readonly AuditChainVerificationSummary[];
  readonly issues: readonly AuditVerificationIssue[];
}

function collectPayloadStringValues(value: unknown, prefix: string, out: Array<{ field: string; text: string }>): void {
  if (typeof value === 'string') {
    out.push({ field: prefix, text: value });
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      collectPayloadStringValues(value[i], `${prefix}[${i}]`, out);
    }
    return;
  }
  if (typeof value === 'object' && value !== null) {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      collectPayloadStringValues(v, prefix.length > 0 ? `${prefix}.${k}` : k, out);
    }
  }
}

/**
 * Offline cryptographic verifier for keyed HMAC-SHA256 / Ed25519 hash-chained `schemaVersion: 2`
 * SIEM audit logs across multi-pod `chainId` streams, rotated part files, key rotations,
 * prefix/suffix anchor manifests, monotonic timestamps, and PDPL Article 29 PII cleanliness.
 */
export function verifyAuditLogLines(
  inputs: readonly { readonly source: string; readonly content: string }[],
  options: VerifyAuditLogLinesOptions,
): VerifyAuditLogLinesResult {
  const issues: AuditVerificationIssue[] = [];
  interface RawEnvelopeRef {
    readonly source: string;
    readonly line: number;
    readonly envelope: SignedAuditEnvelopeV2;
    readonly rawObject: Readonly<Record<string, unknown>>;
    readonly rawPayload: Readonly<Record<string, unknown>>;
  }
  const byChain = new Map<string, RawEnvelopeRef[]>();
  let totalLinesParsed = 0;

  for (const input of inputs) {
    const lines = input.content.split(/\r?\n/);
    for (let i = 0; i < lines.length; i += 1) {
      const raw = lines[i];
      if (raw === undefined || raw.trim().length === 0) {
        continue;
      }
      totalLinesParsed += 1;
      let parsed: unknown;
      try {
        parsed = JSON.parse(raw);
      } catch (err) {
        issues.push({
          code: 'PARSE_ERROR',
          source: input.source,
          line: i + 1,
          message: `Corrupt JSONL: ${err instanceof Error ? err.message : String(err)}`,
        });
        continue;
      }
      if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
        issues.push({
          code: 'PARSE_ERROR',
          source: input.source,
          line: i + 1,
          message: 'JSONL record must be a JSON object.',
        });
        continue;
      }
      const obj = parsed as Record<string, unknown>;
      if (obj.schemaVersion !== 2) {
        issues.push({
          code: 'NOT_ENVELOPE_V2',
          source: input.source,
          line: i + 1,
          message: `Expected schemaVersion 2 signed audit envelope (got ${String(obj.schemaVersion)}).`,
        });
        continue;
      }
      let envelope: SignedAuditEnvelopeV2;
      try {
        envelope = parseAuditEnvelopeV2Object(obj, `${input.source}:${i + 1}`);
      } catch (err) {
        issues.push({
          code: 'PARSE_ERROR',
          source: input.source,
          line: i + 1,
          message: err instanceof Error ? err.message : String(err),
        });
        continue;
      }
      if (options.filterChainId !== undefined && envelope.chainId !== options.filterChainId) {
        continue;
      }
      const rawPayload = obj.payload as Record<string, unknown>;
      const list = byChain.get(envelope.chainId);
      if (list !== undefined) {
        list.push({ source: input.source, line: i + 1, envelope, rawObject: obj, rawPayload });
      } else {
        byChain.set(envelope.chainId, [
          { source: input.source, line: i + 1, envelope, rawObject: obj, rawPayload },
        ]);
      }
    }
  }

  if (totalLinesParsed === 0 || byChain.size === 0) {
    issues.push({
      code: 'EMPTY_LOG',
      message:
        options.filterChainId !== undefined
          ? `No audit envelope records found for chainId "${options.filterChainId}".`
          : 'No audit envelope records found in supplied log file(s).',
    });
    return {
      ok: false,
      totalEntries: 0,
      chains: [],
      issues,
    };
  }

  const summaries: AuditChainVerificationSummary[] = [];
  const anchor = options.anchorManifest;
  let anchorMatchedChain = false;

  for (const [chainId, refs] of byChain.entries()) {
    const chainAnchor =
      anchor !== undefined && anchor.chainId === chainId ? anchor : undefined;
    if (chainAnchor !== undefined) {
      anchorMatchedChain = true;
    }

    const seenSeqs = new Set<number>();
    const keyIdsUsed = new Set<string>();
    const hashBySeq = new Map<number, string>();
    const keyIdBySeq = new Map<number, string>();
    const sigAlgBySeq = new Map<number, AuditSigAlg>();
    let prevSeq: number | undefined;
    let prevEntrySha256: string | undefined;
    let prevTimestampMs: number | undefined;
    let activeKeyId: string | undefined;
    let activeSigAlg: AuditSigAlg | undefined;
    let pendingNextKeyId: string | undefined;
    let pendingNextSigAlg: AuditSigAlg | undefined;
    let keyRotations = 0;
    let rotationCheckpoints = 0;
    let firstSeq = refs[0]!.envelope.seq;
    let lastSeq = refs[refs.length - 1]!.envelope.seq;
    let tipHash = refs[refs.length - 1]!.envelope.entrySha256;

    const expectedStartSeq = options.expectStartSeq ?? chainAnchor?.startSeq ?? 1;
    const expectedGenesisHash =
      options.expectGenesisHash?.toLowerCase() ??
      chainAnchor?.genesisHash?.toLowerCase() ??
      (expectedStartSeq === 1 ? GENESIS_ENTRY_HASH : undefined);

    for (let idx = 0; idx < refs.length; idx += 1) {
      const ref = refs[idx]!;
      const env = ref.envelope;
      const loc = { source: ref.source, line: ref.line, chainId, seq: env.seq };

      // 1. Sequence monotonicity, duplicate, reorder, gap, and prefix truncation
      if (seenSeqs.has(env.seq)) {
        issues.push({
          ...loc,
          code: 'DUPLICATE_SEQ',
          message: `Duplicate sequence number seq=${env.seq} in chain "${chainId}".`,
        });
      }
      seenSeqs.add(env.seq);

      if (idx === 0) {
        firstSeq = env.seq;
        if (env.seq !== expectedStartSeq) {
          issues.push({
            ...loc,
            code: 'PREFIX_TRUNCATION',
            message: `Chain "${chainId}" starts at seq=${env.seq}, expected start seq=${expectedStartSeq} (possible prefix truncation).`,
          });
        }
        if (chainAnchor !== undefined && env.seq !== chainAnchor.startSeq && env.seq === expectedStartSeq) {
          issues.push({
            ...loc,
            code: 'PREFIX_TRUNCATION',
            message: `Chain "${chainId}" starts at seq=${env.seq}, which conflicts with anchor manifest startSeq=${chainAnchor.startSeq}.`,
          });
        }
        if (expectedGenesisHash !== undefined && env.prevEntryHash !== expectedGenesisHash) {
          issues.push({
            ...loc,
            code: 'GENESIS_HASH_MISMATCH',
            message: `Chain "${chainId}" genesis prevEntryHash mismatch at seq=${env.seq} (expected ${expectedGenesisHash}, got ${env.prevEntryHash}).`,
          });
        }
        if (
          chainAnchor !== undefined &&
          env.prevEntryHash !== chainAnchor.genesisHash.toLowerCase() &&
          (expectedGenesisHash === undefined || expectedGenesisHash !== chainAnchor.genesisHash.toLowerCase())
        ) {
          issues.push({
            ...loc,
            code: 'GENESIS_HASH_MISMATCH',
            message: `Chain "${chainId}" genesis prevEntryHash conflicts with anchor manifest genesisHash.`,
          });
        }
      } else if (prevSeq !== undefined) {
        if (env.seq < prevSeq) {
          issues.push({
            ...loc,
            code: 'REORDERED_SEQ',
            message: `Out-of-order sequence seq=${env.seq} after seq=${prevSeq} in chain "${chainId}".`,
          });
        } else if (env.seq > prevSeq + 1) {
          issues.push({
            ...loc,
            code: 'SEQ_GAP',
            message: `Missing sequence gap in chain "${chainId}": jumped from seq=${prevSeq} to seq=${env.seq}.`,
          });
        }
        if (prevEntrySha256 !== undefined && env.prevEntryHash !== prevEntrySha256) {
          issues.push({
            ...loc,
            code: 'BROKEN_HASH_CHAIN',
            message: `Broken prevEntryHash link at seq=${env.seq} in chain "${chainId}".`,
          });
        }
      }

      // 2. Canonical entrySha256 integrity check over RAW parsed payload (catches 1-bit tamper AND injected unknown fields)
      const recomputedHash = computeAuditEnvelopeEntrySha256({
        schemaVersion: 2,
        chainId: env.chainId,
        seq: env.seq,
        prevEntryHash: env.prevEntryHash,
        keyId: env.keyId,
        sigAlg: env.sigAlg,
        payload: ref.rawPayload as unknown as AuditEnvelopePayload,
      });
      if (recomputedHash !== env.entrySha256) {
        issues.push({
          ...loc,
          code: 'ENTRY_HASH_MISMATCH',
          message: `entrySha256 digest mismatch at seq=${env.seq} in chain "${chainId}" (payload or envelope tampered).`,
        });
      }

      // 3. Key lifecycle continuity check (tracks both keyId and sigAlg)
      if (pendingNextKeyId !== undefined) {
        if (env.keyId !== pendingNextKeyId || (pendingNextSigAlg !== undefined && env.sigAlg !== pendingNextSigAlg)) {
          issues.push({
            ...loc,
            code: 'EXPECTED_ROTATED_KEY',
            message: `Expected rotated keyId="${pendingNextKeyId}" (${pendingNextSigAlg}) after chain_key_rotation at seq=${env.seq}, got keyId="${env.keyId}" (${env.sigAlg}).`,
          });
        }
        activeKeyId = env.keyId;
        activeSigAlg = env.sigAlg;
        pendingNextKeyId = undefined;
        pendingNextSigAlg = undefined;
      } else if (activeKeyId === undefined) {
        activeKeyId = env.keyId;
        activeSigAlg = env.sigAlg;
      } else if (env.keyId !== activeKeyId || env.sigAlg !== activeSigAlg) {
        issues.push({
          ...loc,
          code: 'UNANNOUNCED_KEY_SWITCH',
          message: `Unannounced key/algorithm switch from "${activeKeyId}" (${String(activeSigAlg)}) to "${env.keyId}" (${env.sigAlg}) at seq=${env.seq} without prior signed chain_key_rotation.`,
        });
        activeKeyId = env.keyId;
        activeSigAlg = env.sigAlg;
      }

      // 4. Cryptographic signature verification (HMAC-SHA256, Ed25519, or hybrid Ed25519+ML-DSA-65)
      if (env.sigAlg === 'ed25519+ml-dsa-65') {
        const edKey =
          options.ed25519PublicKeys !== undefined &&
          Object.hasOwn(options.ed25519PublicKeys, env.keyId)
            ? options.ed25519PublicKeys[env.keyId]
            : undefined;
        const mlKey =
          options.mlDsa65PublicKeys !== undefined &&
          Object.hasOwn(options.mlDsa65PublicKeys, env.keyId)
            ? options.mlDsa65PublicKeys[env.keyId]
            : undefined;
        if (edKey === undefined || mlKey === undefined) {
          const missingParts = [
            ...(edKey === undefined ? ['ed25519'] : []),
            ...(mlKey === undefined ? ['ml-dsa-65'] : []),
          ].join(' & ');
          issues.push({
            ...loc,
            code: 'UNKNOWN_KEY_ID',
            message: `Unknown signing keyId="${env.keyId}" (${env.sigAlg}; missing ${missingParts} public key) at seq=${env.seq} in chain "${chainId}".`,
          });
        } else if (
          !verifyAuditEnvelopeSignature(env, {
            ed25519PublicKey: edKey,
            mlDsa65PublicKey: mlKey,
            ...(options.mlDsa65Verify !== undefined
              ? { mlDsa65Verify: options.mlDsa65Verify }
              : {}),
          })
        ) {
          issues.push({
            ...loc,
            code: 'INVALID_SIGNATURE',
            message: `Invalid ${env.sigAlg} signature for keyId="${env.keyId}" at seq=${env.seq} in chain "${chainId}".`,
          });
        }
      } else if (
        options.mlDsa65PublicKeys !== undefined &&
        Object.hasOwn(options.mlDsa65PublicKeys, env.keyId)
      ) {
        issues.push({
          ...loc,
          code: 'INVALID_SIGNATURE',
          message: `Algorithm downgrade rejected for keyId="${env.keyId}" at seq=${env.seq} in chain "${chainId}": keyId is registered for hybrid "ed25519+ml-dsa-65" in mlDsa65PublicKeys and cannot verify downgraded sigAlg="${env.sigAlg}".`,
        });
      } else {
        const keyMaterial =
          env.sigAlg === 'hmac-sha256'
            ? options.hmacKeys !== undefined && Object.hasOwn(options.hmacKeys, env.keyId)
              ? options.hmacKeys[env.keyId]
              : undefined
            : options.ed25519PublicKeys !== undefined &&
                Object.hasOwn(options.ed25519PublicKeys, env.keyId)
              ? options.ed25519PublicKeys[env.keyId]
              : undefined;

        if (keyMaterial === undefined) {
          issues.push({
            ...loc,
            code: 'UNKNOWN_KEY_ID',
            message: `Unknown signing keyId="${env.keyId}" (${env.sigAlg}) at seq=${env.seq} in chain "${chainId}".`,
          });
        } else if (!verifyAuditEnvelopeSignature(env, keyMaterial)) {
          issues.push({
            ...loc,
            code: 'INVALID_SIGNATURE',
            message: `Invalid ${env.sigAlg} signature for keyId="${env.keyId}" at seq=${env.seq} in chain "${chainId}".`,
          });
        }
      }

      keyIdsUsed.add(env.keyId);

      // 5. Special control payloads (key rotation & file rotation checkpoints)
      if (env.payload.eventKind === 'chain_key_rotation') {
        const rot = env.payload as AuditChainKeyRotationPayload;
        if (rot.previousKeyId !== env.keyId) {
          issues.push({
            ...loc,
            code: 'KEY_ROTATION_KEY_MISMATCH',
            message: `chain_key_rotation at seq=${env.seq} must be signed by outgoing previousKeyId="${rot.previousKeyId}" (signed by "${env.keyId}").`,
          });
        }
        pendingNextKeyId = rot.nextKeyId;
        pendingNextSigAlg = rot.nextSigAlg;
        keyRotations += 1;
      } else if (env.payload.eventKind === 'chain_rotation_checkpoint') {
        rotationCheckpoints += 1;
      }

      // 6. Strict monotonic timestamp check
      const tsMs = Date.parse(env.payload.timestampIso);
      if (
        options.strictMonotonicTime === true &&
        prevTimestampMs !== undefined &&
        tsMs < prevTimestampMs
      ) {
        issues.push({
          ...loc,
          code: 'NON_MONOTONIC_TIMESTAMP',
          message: `Non-monotonic timestamp at seq=${env.seq} (${env.payload.timestampIso}) earlier than previous entry in chain "${chainId}".`,
        });
      }
      prevTimestampMs = tsMs;

      // 7. PDPL Article 29 PII cleanliness verification (scan RAW parsed payload so unknown/injected fields cannot hide raw PII)
      if (options.verifyPiiClean === true) {
        const stringFields: Array<{ field: string; text: string }> = [];
        collectPayloadStringValues(ref.rawPayload, 'payload', stringFields);
        for (const sf of stringFields) {
          const hits = detectUnmaskedPii(sf.text);
          if (hits.length > 0) {
            const cats = [...new Set(hits.map((h) => h.category))];
            issues.push({
              ...loc,
              code: 'UNMASKED_PII_DETECTED',
              message: `Unmasked PDPL Article 29 PII [${cats.join(', ')}] detected in ${sf.field} at seq=${env.seq} (raw value suppressed).`,
            });
          }
        }
      }

      hashBySeq.set(env.seq, env.entrySha256);
      keyIdBySeq.set(env.seq, env.keyId);
      sigAlgBySeq.set(env.seq, env.sigAlg);
      prevSeq = env.seq;
      prevEntrySha256 = env.entrySha256;
      lastSeq = env.seq;
      tipHash = env.entrySha256;
    }

    // 8. Anchor manifest suffix-truncation & tip digest verification
    if (chainAnchor !== undefined) {
      if (lastSeq < chainAnchor.endSeq) {
        issues.push({
          chainId,
          seq: lastSeq,
          code: 'SUFFIX_TRUNCATION',
          message: `Chain "${chainId}" ends at seq=${lastSeq}, earlier than anchor manifest endSeq=${chainAnchor.endSeq} (suffix truncation detected).`,
        });
      } else {
        const anchoredHash = hashBySeq.get(chainAnchor.endSeq);
        const anchoredKeyId = keyIdBySeq.get(chainAnchor.endSeq);
        const anchoredSigAlg = sigAlgBySeq.get(chainAnchor.endSeq);
        if (anchoredHash === undefined) {
          issues.push({
            chainId,
            seq: chainAnchor.endSeq,
            code: 'SUFFIX_TRUNCATION',
            message: `Anchor manifest endSeq=${chainAnchor.endSeq} missing from chain "${chainId}".`,
          });
        } else if (anchoredHash !== chainAnchor.tipEntrySha256.toLowerCase()) {
          issues.push({
            chainId,
            seq: chainAnchor.endSeq,
            code: 'ANCHOR_HASH_MISMATCH',
            message: `Chain "${chainId}" entrySha256 at anchor seq=${chainAnchor.endSeq} does not match anchor manifest tipEntrySha256.`,
          });
        } else if (
          typeof chainAnchor.tipKeyId === 'string' &&
          chainAnchor.tipKeyId.length > 0 &&
          anchoredKeyId !== chainAnchor.tipKeyId
        ) {
          issues.push({
            chainId,
            seq: chainAnchor.endSeq,
            code: 'ANCHOR_HASH_MISMATCH',
            message: `Chain "${chainId}" keyId at anchor seq=${chainAnchor.endSeq} ("${String(anchoredKeyId)}") does not match anchor manifest tipKeyId ("${chainAnchor.tipKeyId}").`,
          });
        } else if (
          chainAnchor.tipSigAlg !== undefined &&
          anchoredSigAlg !== chainAnchor.tipSigAlg
        ) {
          issues.push({
            chainId,
            seq: chainAnchor.endSeq,
            code: 'ANCHOR_HASH_MISMATCH',
            message: `Chain "${chainId}" sigAlg at anchor seq=${chainAnchor.endSeq} ("${String(anchoredSigAlg)}") does not match anchor manifest tipSigAlg ("${chainAnchor.tipSigAlg}").`,
          });
        }
      }
    }

    summaries.push({
      chainId,
      entriesVerified: refs.length,
      firstSeq,
      lastSeq,
      keyIdsUsed: [...keyIdsUsed],
      keyRotations,
      rotationCheckpoints,
      tipEntrySha256: tipHash,
    });
  }

  if (anchor !== undefined && !anchorMatchedChain) {
    issues.push({
      chainId: anchor.chainId,
      code: 'ANCHOR_CHAIN_MISSING',
      message: `Anchor manifest chainId "${anchor.chainId}" was not present in any supplied log file.`,
    });
  }

  return {
    ok: issues.length === 0,
    totalEntries: summaries.reduce((acc, c) => acc + c.entriesVerified, 0),
    chains: summaries,
    issues,
  };
}

export interface ExtractedTrapVector {
  readonly id: string;
  readonly vector: readonly number[];
  readonly language: LanguageTag;
  readonly reason?: string;
  readonly createdAtIso: string;
}

/**
 * Extracts compact 128D whitened trap candidates from confirmed `human_override` rows
 * in `ShadowOverrideLogger` entries for zero-retrain `fitOodTrapSpheres(...)`.
 */
export function extractTrapVectorsFromOverrides(
  entries: readonly ShadowOverrideEntry[],
): ExtractedTrapVector[] {
  const out: ExtractedTrapVector[] = [];
  for (let i = 0; i < entries.length; i += 1) {
    const entry = entries[i]!;
    if (
      entry.eventKind === 'auto_escalation' ||
      entry.eventKind === 'human_confirmed' ||
      entry.eventKind === 'verdict_audit' ||
      entry.eventKind === 'chain_rotation_checkpoint' ||
      entry.eventKind === 'chain_key_rotation'
    ) {
      continue;
    }
    if (entry.eventKind !== 'human_override' && entry.modelTopOption === entry.humanSelectedOption) {
      continue;
    }
    if (entry.whitenedProjection128d === undefined || entry.whitenedProjection128d.length !== 128) {
      continue;
    }
    out.push({
      id: `trap_${entry.requestSha256.slice(0, 16)}_${i}`,
      vector: entry.whitenedProjection128d,
      language: entry.language,
      ...(entry.reason !== undefined ? { reason: entry.reason } : {}),
      createdAtIso: entry.timestampIso,
    });
  }
  return out;
}
