import { createPublicKey, type KeyObject } from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  verifyVerdictReceiptSha256,
  type DecisionEvaluationResult,
} from '@j-tech-sa/decision';
import {
  ML_DSA_65_PUBLIC_KEY_BYTES,
  detectUnmaskedPii,
  parseHmacKeyRingString,
  verifyAuditLogLines,
  verifyGateReceiptSha256,
  type AuditAnchorManifest,
  type AuditChainVerificationSummary,
  type AuditVerificationIssue,
  type RiskGateDecision,
} from '@j-tech-sa/decision-taac';
import {
  CliUsageError,
  DEFAULT_CLI_IO,
  parseCliFlags,
  parseIntegerFlag,
  readRequiredSecretEnv,
  type CliIo,
  type FlagSchema,
} from './cli-utils.ts';

const AUDIT_VERIFY_FLAGS: FlagSchema = {
  valueFlags: new Set([
    'ed25519-pubkeys',
    'mldsa65-pubkeys',
    'hmac-keys-env',
    'expect-start-seq',
    'expect-genesis-hash',
    'anchor-manifest',
    'chain-id',
  ]),
  multiValueFlags: new Set(['log', 'receipt']),
  booleanFlags: new Set(['verify-pii-clean', 'strict-monotonic-time', 'json']),
};

export const AUDIT_VERIFY_USAGE = `Usage: j-decision audit-verify [options]

Offline cryptographic verifier for keyed HMAC-SHA256 / Ed25519 / Ed25519+ML-DSA-65 SIEM audit trails
and TurnDecisionReceipt / RiskGateDecision digests (exit 0 pass, 1 tamper/PII fail, 2 usage).

Options:
  --log <path.jsonl>             Repeatable audit JSONL log file(s) to verify in order
  --receipt <response.json>      Repeatable TurnDecisionReceipt / RiskGateDecision / SystemOne response JSON(s)
  --ed25519-pubkeys <json|dir>   JSON map { "keyId": "<PEM>" } or directory of <keyId>.pem/.pub Ed25519 public keys
  --mldsa65-pubkeys <json|dir>   JSON map { "keyId": "<b64|hex>" } or directory of <keyId>.b64/.hex/.bin ML-DSA-65 public keys (1,952 B)
  --hmac-keys-env <ENV>          Env var holding comma-separated "kid:secret,kid2:secret2" HMAC-SHA256 verification keys
  --expect-start-seq <N>         Require chain(s) to start at exact sequence N (default: 1; detects prefix truncation)
  --expect-genesis-hash <64hex>  Require first entry prevEntryHash to match exact 64-hex digest
  --anchor-manifest <file.json>  Checkpoint anchor manifest verifying start/end seq & tip hash (prefix + suffix truncation)
  --chain-id <id>                Restrict log verification to a single multi-pod chainId
  --verify-pii-clean             Scan all log & receipt fields with PDPL Art. 29 detectUnmaskedPii() (fail on any raw PII)
  --strict-monotonic-time        Require non-decreasing ISO-8601 timestamps within each chainId
  --json                         Emit structured JSON verification report
`;

export interface ReceiptVerificationCheck {
  readonly source: string;
  readonly index: number;
  readonly ok: boolean;
  readonly kind: 'systemone_response' | 'verdict' | 'gate' | 'unknown';
  readonly verdictVerified?: boolean;
  readonly gateVerified?: boolean;
  readonly piiClean?: boolean;
  readonly error?: string;
}

export interface AuditVerifyCommandResult {
  readonly ok: boolean;
  readonly exitCode: 0 | 1;
  readonly logsVerified: number;
  readonly receiptsVerified: number;
  readonly totalLogEntries: number;
  readonly chains: readonly AuditChainVerificationSummary[];
  readonly receiptChecks: readonly ReceiptVerificationCheck[];
  readonly issues: readonly (
    | AuditVerificationIssue
    | {
        readonly code:
          | 'RECEIPT_PARSE_ERROR'
          | 'MALFORMED_RECEIPT'
          | 'RECEIPT_DIGEST_MISMATCH'
          | 'GATE_RECEIPT_DIGEST_MISMATCH'
          | 'GATE_VERDICT_LINK_MISMATCH'
          | 'RECEIPT_UNMASKED_PII';
        readonly message: string;
        readonly source: string;
        readonly index?: number;
      }
  )[];
}

const FORBIDDEN_KEYS = new Set(['__proto__', 'constructor', 'prototype']);
const SHA256_HEX_REGEX = /^[0-9a-f]{64}$/i;
const MAX_AUDIT_FILE_BYTES = 128 * 1024 * 1024;

async function readRegularBytesNoFollow(filePath: string): Promise<Buffer> {
  const fh = await fs.open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new CliUsageError(`Expected regular file for "${filePath}".`);
    }
    if (st.size > MAX_AUDIT_FILE_BYTES) {
      throw new CliUsageError(`File "${filePath}" exceeds ${MAX_AUDIT_FILE_BYTES} byte limit.`);
    }
    return await fh.readFile();
  } finally {
    await fh.close();
  }
}

async function readRegularUtf8NoFollow(filePath: string): Promise<string> {
  const buf = await readRegularBytesNoFollow(filePath);
  return buf.toString('utf8');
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

function decodeMlDsa65PublicKeyString(
  raw: string,
  label: string,
  format: 'auto' | 'b64' | 'hex' = 'auto',
): Uint8Array {
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    throw new CliUsageError(`Empty ML-DSA-65 public key (${label}).`);
  }
  const tryHex =
    format === 'hex' ||
    (format === 'auto' && /^[0-9a-fA-F]+$/.test(trimmed) && trimmed.length === ML_DSA_65_PUBLIC_KEY_BYTES * 2);
  if (tryHex) {
    if (!/^[0-9a-fA-F]+$/.test(trimmed) || trimmed.length !== ML_DSA_65_PUBLIC_KEY_BYTES * 2) {
      throw new CliUsageError(
        `Invalid hex ML-DSA-65 public key (${label}): expected ${ML_DSA_65_PUBLIC_KEY_BYTES * 2} hex chars (${ML_DSA_65_PUBLIC_KEY_BYTES} bytes).`,
      );
    }
    const buf = Buffer.from(trimmed, 'hex');
    if (buf.byteLength !== ML_DSA_65_PUBLIC_KEY_BYTES) {
      throw new CliUsageError(
        `Invalid ML-DSA-65 public key length (${label}): expected ${ML_DSA_65_PUBLIC_KEY_BYTES} bytes, got ${buf.byteLength}.`,
      );
    }
    return new Uint8Array(buf);
  }
  if (!isCanonicalBase64String(trimmed)) {
    throw new CliUsageError(
      `Invalid ML-DSA-65 public key (${label}): expected canonical Base64 or ${ML_DSA_65_PUBLIC_KEY_BYTES * 2}-char hex encoding of ${ML_DSA_65_PUBLIC_KEY_BYTES} bytes.`,
    );
  }
  const buf = Buffer.from(trimmed, 'base64');
  if (buf.byteLength !== ML_DSA_65_PUBLIC_KEY_BYTES) {
    throw new CliUsageError(
      `Invalid ML-DSA-65 public key length (${label}): expected ${ML_DSA_65_PUBLIC_KEY_BYTES} bytes, got ${buf.byteLength}.`,
    );
  }
  return new Uint8Array(buf);
}

async function loadMlDsa65PublicKeys(targetPath: string): Promise<Record<string, Uint8Array>> {
  const st = await fs.lstat(targetPath).catch((err) => {
    throw new CliUsageError(
      `Cannot read --mldsa65-pubkeys "${targetPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  });
  if (st.isSymbolicLink()) {
    throw new CliUsageError(`Refusing symlink for --mldsa65-pubkeys "${targetPath}".`);
  }

  const keys: Record<string, Uint8Array> = Object.create(null) as Record<string, Uint8Array>;

  if (st.isDirectory()) {
    const entries = await fs.readdir(targetPath, { withFileTypes: true });
    for (const ent of entries) {
      if (!ent.isFile() || !/\.(?:b64|hex|bin)$/i.test(ent.name)) {
        continue;
      }
      const extMatch = ent.name.match(/\.(b64|hex|bin)$/i);
      const ext = extMatch?.[1]?.toLowerCase();
      const keyId = ent.name.replace(/\.(?:b64|hex|bin)$/i, '');
      if (keyId.length === 0 || FORBIDDEN_KEYS.has(keyId)) {
        continue;
      }
      if (Object.hasOwn(keys, keyId)) {
        throw new CliUsageError(
          `Duplicate ML-DSA-65 keyId "${keyId}" in --mldsa65-pubkeys directory "${targetPath}".`,
        );
      }
      const fileAbs = path.join(targetPath, ent.name);
      if (ext === 'bin') {
        const rawBytes = await readRegularBytesNoFollow(fileAbs);
        if (rawBytes.byteLength !== ML_DSA_65_PUBLIC_KEY_BYTES) {
          throw new CliUsageError(
            `Invalid ML-DSA-65 public key (${ent.name}): expected ${ML_DSA_65_PUBLIC_KEY_BYTES} bytes, got ${rawBytes.byteLength}.`,
          );
        }
        keys[keyId] = new Uint8Array(rawBytes);
      } else {
        const rawText = await readRegularUtf8NoFollow(fileAbs);
        keys[keyId] = decodeMlDsa65PublicKeyString(
          rawText,
          ent.name,
          ext === 'hex' ? 'hex' : 'b64',
        );
      }
    }
    if (Object.keys(keys).length === 0) {
      throw new CliUsageError(
        `No .b64, .hex, or .bin ML-DSA-65 public key files found in directory "${targetPath}".`,
      );
    }
    return keys;
  }

  if (!st.isFile()) {
    throw new CliUsageError(
      `--mldsa65-pubkeys "${targetPath}" must be a JSON file or directory of .b64/.hex/.bin files.`,
    );
  }

  const raw = await readRegularUtf8NoFollow(targetPath);
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new CliUsageError(
      `--mldsa65-pubkeys "${targetPath}" must be a JSON object mapping keyId -> Base64/hex string: ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new CliUsageError(
      `--mldsa65-pubkeys "${targetPath}" must be a JSON object mapping keyId -> Base64/hex string.`,
    );
  }
  const obj = parsed as Record<string, unknown>;
  for (const kId of Object.getOwnPropertyNames(obj)) {
    if (FORBIDDEN_KEYS.has(kId)) {
      throw new CliUsageError(`Forbidden key "${kId}" in --mldsa65-pubkeys.`);
    }
    const val = obj[kId];
    if (typeof val !== 'string' || val.trim().length === 0) {
      throw new CliUsageError(`--mldsa65-pubkeys["${kId}"] must be a non-empty Base64 or hex string.`);
    }
    keys[kId] = decodeMlDsa65PublicKeyString(val, kId, 'auto');
  }
  if (Object.keys(keys).length === 0) {
    throw new CliUsageError(`--mldsa65-pubkeys "${targetPath}" must contain at least one key.`);
  }
  return keys;
}

function parseEd25519KeyObject(pem: string, label: string): KeyObject {
  try {
    const obj = createPublicKey(pem);
    if (obj.asymmetricKeyType !== 'ed25519') {
      throw new Error(`expected ed25519 key, got ${String(obj.asymmetricKeyType)}`);
    }
    return obj;
  } catch (err) {
    throw new CliUsageError(
      `Invalid Ed25519 public key (${label}): ${err instanceof Error ? err.message : String(err)}`,
    );
  }
}

async function loadEd25519PublicKeys(targetPath: string): Promise<Record<string, KeyObject>> {
  const st = await fs.lstat(targetPath).catch((err) => {
    throw new CliUsageError(
      `Cannot read --ed25519-pubkeys "${targetPath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  });
  if (st.isSymbolicLink()) {
    throw new CliUsageError(`Refusing symlink for --ed25519-pubkeys "${targetPath}".`);
  }

  const keys: Record<string, KeyObject> = Object.create(null) as Record<string, KeyObject>;

  if (st.isDirectory()) {
    const entries = await fs.readdir(targetPath, { withFileTypes: true });
    for (const ent of entries) {
      if (!ent.isFile() || (!ent.name.endsWith('.pem') && !ent.name.endsWith('.pub'))) {
        continue;
      }
      const keyId = ent.name.replace(/\.(?:pem|pub)$/i, '');
      if (keyId.length === 0 || FORBIDDEN_KEYS.has(keyId)) {
        continue;
      }
      const rawPem = await readRegularUtf8NoFollow(path.join(targetPath, ent.name));
      keys[keyId] = parseEd25519KeyObject(rawPem, ent.name);
    }
    if (Object.keys(keys).length === 0) {
      throw new CliUsageError(
        `No .pem or .pub Ed25519 public key files found in directory "${targetPath}".`,
      );
    }
    return keys;
  }

  if (!st.isFile()) {
    throw new CliUsageError(
      `--ed25519-pubkeys "${targetPath}" must be a JSON file or directory of .pem/.pub files.`,
    );
  }

  const raw = await readRegularUtf8NoFollow(targetPath);
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new CliUsageError(
      `--ed25519-pubkeys "${targetPath}" must be a JSON object mapping keyId -> PEM string: ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new CliUsageError(
      `--ed25519-pubkeys "${targetPath}" must be a JSON object mapping keyId -> PEM string.`,
    );
  }
  const obj = parsed as Record<string, unknown>;
  for (const kId of Object.getOwnPropertyNames(obj)) {
    if (FORBIDDEN_KEYS.has(kId)) {
      throw new CliUsageError(`Forbidden key "${kId}" in --ed25519-pubkeys.`);
    }
    const val = obj[kId];
    if (typeof val !== 'string' || val.trim().length === 0) {
      throw new CliUsageError(`--ed25519-pubkeys["${kId}"] must be a non-empty PEM string.`);
    }
    keys[kId] = parseEd25519KeyObject(val, kId);
  }
  if (Object.keys(keys).length === 0) {
    throw new CliUsageError(`--ed25519-pubkeys "${targetPath}" must contain at least one key.`);
  }
  return keys;
}

async function loadAnchorManifest(manifestPath: string): Promise<AuditAnchorManifest> {
  const raw = await readRegularUtf8NoFollow(manifestPath);
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new CliUsageError(
      `Invalid JSON in --anchor-manifest "${manifestPath}": ${
        err instanceof Error ? err.message : String(err)
      }`,
    );
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new CliUsageError(`--anchor-manifest "${manifestPath}" must be a JSON object.`);
  }
  const obj = parsed as Record<string, unknown>;
  if (typeof obj.chainId !== 'string' || obj.chainId.trim().length === 0) {
    throw new CliUsageError('--anchor-manifest missing non-empty "chainId".');
  }
  if (typeof obj.endSeq !== 'number' || !Number.isSafeInteger(obj.endSeq) || obj.endSeq < 1) {
    throw new CliUsageError('--anchor-manifest missing positive integer "endSeq".');
  }
  if (typeof obj.tipEntrySha256 !== 'string' || !SHA256_HEX_REGEX.test(obj.tipEntrySha256)) {
    throw new CliUsageError('--anchor-manifest missing 64-hex "tipEntrySha256".');
  }
  const startSeq =
    obj.startSeq !== undefined
      ? typeof obj.startSeq === 'number' && Number.isSafeInteger(obj.startSeq) && obj.startSeq >= 1
        ? obj.startSeq
        : (() => {
            throw new CliUsageError('--anchor-manifest "startSeq" must be a positive integer.');
          })()
      : 1;
  const genesisHash =
    obj.genesisHash !== undefined
      ? typeof obj.genesisHash === 'string' && SHA256_HEX_REGEX.test(obj.genesisHash)
        ? obj.genesisHash.toLowerCase()
        : (() => {
            throw new CliUsageError('--anchor-manifest "genesisHash" must be 64 hex chars.');
          })()
      : '0'.repeat(64);
  let tipSigAlg: 'ed25519' | 'hmac-sha256' | 'ed25519+ml-dsa-65' | undefined;
  if (obj.tipSigAlg !== undefined) {
    if (
      obj.tipSigAlg !== 'ed25519' &&
      obj.tipSigAlg !== 'hmac-sha256' &&
      obj.tipSigAlg !== 'ed25519+ml-dsa-65'
    ) {
      throw new CliUsageError(
        `--anchor-manifest "tipSigAlg" must be "ed25519", "hmac-sha256", or "ed25519+ml-dsa-65" when provided (got ${String(obj.tipSigAlg)}).`,
      );
    }
    tipSigAlg = obj.tipSigAlg;
  }
  return {
    schemaVersion: 1,
    chainId: obj.chainId.trim(),
    startSeq,
    endSeq: obj.endSeq,
    genesisHash,
    tipEntrySha256: obj.tipEntrySha256.toLowerCase(),
    tipKeyId: typeof obj.tipKeyId === 'string' ? obj.tipKeyId : '',
    ...(tipSigAlg !== undefined ? { tipSigAlg } : {}),
    generatedAtIso:
      typeof obj.generatedAtIso === 'string' ? obj.generatedAtIso : new Date().toISOString(),
  };
}

function collectStringsRecursive(value: unknown, prefix: string, out: Array<{ field: string; text: string }>): void {
  if (typeof value === 'string') {
    out.push({ field: prefix, text: value });
    return;
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i += 1) {
      collectStringsRecursive(value[i], `${prefix}[${i}]`, out);
    }
    return;
  }
  if (typeof value === 'object' && value !== null) {
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      collectStringsRecursive(v, prefix.length > 0 ? `${prefix}.${k}` : k, out);
    }
  }
}

function verifySingleReceiptObject(
  source: string,
  index: number,
  raw: unknown,
  verifyPiiClean: boolean,
  issues: AuditVerifyCommandResult['issues'][number][],
): ReceiptVerificationCheck {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    issues.push({
      code: 'MALFORMED_RECEIPT',
      source,
      index,
      message: `Receipt entry ${index} in "${source}" must be a JSON object.`,
    });
    return { source, index, ok: false, kind: 'unknown', error: 'Not a JSON object' };
  }
  const obj = raw as Record<string, unknown>;
  let ok = true;
  let kind: ReceiptVerificationCheck['kind'] = 'unknown';
  let verdictVerified: boolean | undefined;
  let gateVerified: boolean | undefined;

  if (obj.verdict !== undefined && typeof obj.verdict === 'object' && obj.verdict !== null) {
    kind = 'systemone_response';
    const verdict = obj.verdict as DecisionEvaluationResult;
    verdictVerified = verifyVerdictReceiptSha256(verdict);
    if (!verdictVerified) {
      ok = false;
      issues.push({
        code: 'RECEIPT_DIGEST_MISMATCH',
        source,
        index,
        message: `TurnDecisionReceipt digest verification failed in "${source}"[${index}].`,
      });
    }
    if (obj.gate !== undefined && typeof obj.gate === 'object' && obj.gate !== null) {
      const gate = obj.gate as RiskGateDecision;
      gateVerified = verifyGateReceiptSha256(gate);
      if (!gateVerified) {
        ok = false;
        issues.push({
          code: 'GATE_RECEIPT_DIGEST_MISMATCH',
          source,
          index,
          message: `RiskGateDecision gateReceiptSha256 verification failed in "${source}"[${index}].`,
        });
      }
      if (
        typeof gate.receipt?.receiptSha256 !== 'string' ||
        typeof verdict.receipt?.receiptSha256 !== 'string' ||
        gate.receipt.receiptSha256 !== verdict.receipt.receiptSha256
      ) {
        ok = false;
        issues.push({
          code: 'GATE_VERDICT_LINK_MISMATCH',
          source,
          index,
          message: `RiskGateDecision receiptSha256 does not match sibling verdict receiptSha256 in "${source}"[${index}].`,
        });
      }
    }
  } else if (typeof obj.gateReceiptSha256 === 'string') {
    kind = 'gate';
    gateVerified = verifyGateReceiptSha256(obj as unknown as RiskGateDecision);
    if (!gateVerified) {
      ok = false;
      issues.push({
        code: 'GATE_RECEIPT_DIGEST_MISMATCH',
        source,
        index,
        message: `RiskGateDecision gateReceiptSha256 verification failed in "${source}"[${index}].`,
      });
    }
  } else if (
    typeof obj.receipt === 'object' &&
    obj.receipt !== null &&
    typeof obj.answers === 'object' &&
    obj.answers !== null
  ) {
    kind = 'verdict';
    verdictVerified = verifyVerdictReceiptSha256(obj as unknown as DecisionEvaluationResult);
    if (!verdictVerified) {
      ok = false;
      issues.push({
        code: 'RECEIPT_DIGEST_MISMATCH',
        source,
        index,
        message: `TurnDecisionReceipt digest verification failed in "${source}"[${index}].`,
      });
    }
  } else {
    ok = false;
    issues.push({
      code: 'MALFORMED_RECEIPT',
      source,
      index,
      message: `Unrecognized receipt JSON structure in "${source}"[${index}].`,
    });
  }

  let piiClean: boolean | undefined;
  if (verifyPiiClean) {
    piiClean = true;
    const strings: Array<{ field: string; text: string }> = [];
    collectStringsRecursive(obj, 'receipt', strings);
    for (const s of strings) {
      const hits = detectUnmaskedPii(s.text);
      if (hits.length > 0) {
        piiClean = false;
        ok = false;
        const cats = [...new Set(hits.map((h) => h.category))];
        issues.push({
          code: 'RECEIPT_UNMASKED_PII',
          source,
          index,
          message: `Unmasked PDPL Article 29 PII [${cats.join(', ')}] detected in "${source}"[${index}] (${s.field}; raw value suppressed).`,
        });
      }
    }
  }

  return {
    source,
    index,
    ok,
    kind,
    ...(verdictVerified !== undefined ? { verdictVerified } : {}),
    ...(gateVerified !== undefined ? { gateVerified } : {}),
    ...(piiClean !== undefined ? { piiClean } : {}),
  };
}

/**
 * Executes `j-decision audit-verify` for offline verification of keyed HMAC-SHA256 / Ed25519
 * hash-chained SIEM audit logs and TurnDecisionReceipt / RiskGateDecision digests.
 */
export async function runAuditVerifyCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<AuditVerifyCommandResult> {
  const parsed = parseCliFlags(args, AUDIT_VERIFY_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(AUDIT_VERIFY_USAGE);
    return {
      ok: true,
      exitCode: 0,
      logsVerified: 0,
      receiptsVerified: 0,
      totalLogEntries: 0,
      chains: [],
      receiptChecks: [],
      issues: [],
    };
  }

  const logPaths = parsed.multiValues.get('log') ?? [];
  const receiptPaths = parsed.multiValues.get('receipt') ?? [];
  if (logPaths.length === 0 && receiptPaths.length === 0) {
    throw new CliUsageError(
      'Missing required "--log <path.jsonl>" and/or "--receipt <response.json>" flag.',
    );
  }

  const ed25519Path = parsed.values.get('ed25519-pubkeys');
  const mldsa65Path = parsed.values.get('mldsa65-pubkeys');
  const hmacKeysEnv = parsed.values.get('hmac-keys-env');
  const expectStartSeq = parsed.values.has('expect-start-seq')
    ? parseIntegerFlag(parsed.values, 'expect-start-seq', 1, { min: 1 })
    : undefined;
  const expectGenesisHashRaw = parsed.values.get('expect-genesis-hash');
  let expectGenesisHash: string | undefined;
  if (expectGenesisHashRaw !== undefined) {
    if (!SHA256_HEX_REGEX.test(expectGenesisHashRaw.trim())) {
      throw new CliUsageError(
        `Invalid "--expect-genesis-hash": expected 64-character hex SHA-256 digest.`,
      );
    }
    expectGenesisHash = expectGenesisHashRaw.trim().toLowerCase();
  }
  const anchorManifestPath = parsed.values.get('anchor-manifest');
  const filterChainId = parsed.values.get('chain-id');
  const verifyPiiClean = parsed.booleans.has('verify-pii-clean');
  const strictMonotonicTime = parsed.booleans.has('strict-monotonic-time');
  const jsonOutput = parsed.booleans.has('json');

  let ed25519PublicKeys: Record<string, KeyObject> | undefined;
  if (ed25519Path !== undefined) {
    ed25519PublicKeys = await loadEd25519PublicKeys(ed25519Path);
  }
  let mlDsa65PublicKeys: Record<string, Uint8Array> | undefined;
  if (mldsa65Path !== undefined) {
    mlDsa65PublicKeys = await loadMlDsa65PublicKeys(mldsa65Path);
  }
  let hmacKeys: Record<string, string> | undefined;
  if (hmacKeysEnv !== undefined) {
    const rawHmac = readRequiredSecretEnv(hmacKeysEnv, '--hmac-keys-env');
    try {
      hmacKeys = parseHmacKeyRingString(rawHmac);
    } catch (err) {
      throw new CliUsageError(
        `Invalid --hmac-keys-env "${hmacKeysEnv}": ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }
  if (
    logPaths.length > 0 &&
    ed25519PublicKeys === undefined &&
    hmacKeys === undefined &&
    mlDsa65PublicKeys === undefined
  ) {
    throw new CliUsageError(
      'Verifying "--log" requires "--ed25519-pubkeys <json|dir>", "--mldsa65-pubkeys <json|dir>", and/or "--hmac-keys-env <ENV>".',
    );
  }

  const anchorManifest =
    anchorManifestPath !== undefined ? await loadAnchorManifest(anchorManifestPath) : undefined;

  const allIssues: AuditVerifyCommandResult['issues'][number][] = [];
  let chains: readonly AuditChainVerificationSummary[] = [];
  let totalLogEntries = 0;

  if (logPaths.length > 0) {
    const logInputs: { readonly source: string; readonly content: string }[] = [];
    for (const lp of logPaths) {
      const content = await readRegularUtf8NoFollow(lp).catch((err) => {
        if (err instanceof CliUsageError) {
          throw err;
        }
        throw new CliUsageError(
          `Cannot read --log "${lp}": ${err instanceof Error ? err.message : String(err)}`,
        );
      });
      logInputs.push({ source: lp, content });
    }
    const logRes = verifyAuditLogLines(logInputs, {
      ...(hmacKeys !== undefined ? { hmacKeys } : {}),
      ...(ed25519PublicKeys !== undefined ? { ed25519PublicKeys } : {}),
      ...(mlDsa65PublicKeys !== undefined ? { mlDsa65PublicKeys } : {}),
      ...(expectStartSeq !== undefined ? { expectStartSeq } : {}),
      ...(expectGenesisHash !== undefined ? { expectGenesisHash } : {}),
      ...(anchorManifest !== undefined ? { anchorManifest } : {}),
      verifyPiiClean,
      strictMonotonicTime,
      ...(filterChainId !== undefined ? { filterChainId } : {}),
    });
    chains = logRes.chains;
    totalLogEntries = logRes.totalEntries;
    for (const iss of logRes.issues) {
      allIssues.push(iss);
    }
  }

  const receiptChecks: ReceiptVerificationCheck[] = [];
  for (const rp of receiptPaths) {
    const rawText = await readRegularUtf8NoFollow(rp).catch((err) => {
      if (err instanceof CliUsageError) {
        throw err;
      }
      throw new CliUsageError(
        `Cannot read --receipt "${rp}": ${err instanceof Error ? err.message : String(err)}`,
      );
    });
    let parsedJson: unknown;
    try {
      parsedJson = JSON.parse(rawText);
    } catch (err) {
      allIssues.push({
        code: 'RECEIPT_PARSE_ERROR',
        source: rp,
        message: `Malformed receipt JSON "${rp}": ${err instanceof Error ? err.message : String(err)}`,
      });
      receiptChecks.push({
        source: rp,
        index: 0,
        ok: false,
        kind: 'unknown',
        error: 'Malformed JSON',
      });
      continue;
    }
    const items = Array.isArray(parsedJson) ? parsedJson : [parsedJson];
    if (items.length === 0) {
      allIssues.push({
        code: 'MALFORMED_RECEIPT',
        source: rp,
        message: `Receipt array in "${rp}" is empty.`,
      });
      receiptChecks.push({
        source: rp,
        index: 0,
        ok: false,
        kind: 'unknown',
        error: 'Empty receipt array',
      });
      continue;
    }
    for (let i = 0; i < items.length; i += 1) {
      receiptChecks.push(
        verifySingleReceiptObject(rp, i, items[i], verifyPiiClean, allIssues),
      );
    }
  }

  const ok = allIssues.length === 0;
  const result: AuditVerifyCommandResult = {
    ok,
    exitCode: ok ? 0 : 1,
    logsVerified: logPaths.length,
    receiptsVerified: receiptChecks.length,
    totalLogEntries,
    chains,
    receiptChecks,
    issues: allIssues,
  };

  if (jsonOutput) {
    io.stdout(`${JSON.stringify(result, null, 2)}\n`);
  } else if (ok) {
    io.stdout(
      `PASS: Verified ${totalLogEntries} audit entries across ${chains.length} chain(s) and ${receiptChecks.length} receipt(s) with 0 issues.\n`,
    );
  } else {
    io.stderr(
      `FAIL: Audit verification detected ${allIssues.length} issue(s):\n${allIssues
        .map((iss) => `  - [${iss.code}] ${iss.message}`)
        .join('\n')}\n`,
    );
  }

  return result;
}
