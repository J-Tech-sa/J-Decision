import { constants as fsConstants } from 'node:fs';
import { open } from 'node:fs/promises';
import { DecisionValidationError } from './schema.ts';

export type ProvenanceStatus = 'PROVENANCE_TRUSTED' | 'PROVENANCE_REJECTED';

export type ProvenanceAttestation =
  | 'verified_gate_j'
  | 'string_only_allowlist'
  | 'self_attested_spdx'
  | 'non_osi_license_override'
  | 'unverified_local_override';

export type ProvenanceReasonCode =
  | 'OK_VERIFIED_APACHE_OR_PERMISSIVE'
  | 'OK_NON_OSI_LICENSE_OVERRIDE'
  | 'OK_UNVERIFIED_LOCAL_OVERRIDE'
  | 'ERR_PICKLE_FORBIDDEN'
  | 'ERR_INVALID_GGUF_HEADER'
  | 'ERR_PRC_ARCHITECTURE_BLOCKED'
  | 'ERR_PRC_LINEAGE_BLOCKED'
  | 'ERR_LICENSE_FORBIDDEN'
  | 'ERR_LEGACY_NON_APACHE_GEMMA'
  | 'ERR_LEGACY_NON_APACHE_MISTRAL'
  | 'ERR_UNKNOWN_UNLICENSED_MODEL';

export interface GgufHeaderInspection {
  readonly valid: boolean;
  readonly isPickle: boolean;
  readonly magic: string;
  readonly version: number;
  readonly tensorCount: number;
  readonly metadataKvCount: number;
  readonly parsedKvCount: number;
  readonly truncated: boolean;
  readonly errorCode?: string;
  readonly errorMessage?: string;
  readonly metadata: Readonly<Record<string, unknown>>;
  readonly architecture?: string;
  readonly name?: string;
  readonly author?: string;
  readonly organization?: string;
  readonly basename?: string;
  readonly finetune?: string;
  readonly license?: string;
  readonly licenseName?: string;
  readonly licenseLink?: string;
  readonly url?: string;
  readonly repoUrl?: string;
  readonly parameterCount?: number;
  readonly contextLength?: number;
}

export interface ModelProvenanceInput {
  readonly header?: GgufHeaderInspection;
  readonly rawHeaderBuffer?: Uint8Array;
  readonly fileName?: string;
  readonly modelId?: string;
  readonly architecture?: string;
  readonly name?: string;
  readonly author?: string;
  readonly organization?: string;
  readonly basename?: string;
  readonly finetune?: string;
  readonly license?: string;
  readonly licenseName?: string;
  readonly licenseLink?: string;
  readonly repoUrl?: string;
  readonly parameterCount?: number;
}

export interface VerifyProvenanceOptions {
  readonly requireApacheOrMitOnly?: boolean;
  readonly throwOnReject?: boolean;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
}

export interface ModelProvenanceReport {
  readonly trusted: boolean;
  readonly status: ProvenanceStatus;
  readonly reasonCode: ProvenanceReasonCode;
  readonly reason: string;
  readonly resolvedModelId?: string;
  readonly resolvedLicense?: string;
  readonly architecture?: string;
  readonly attestation?: ProvenanceAttestation;
  readonly gateJAllowlisted: boolean;
  readonly prcFlagged: boolean;
}

/**
 * Returns true strictly when a rejected provenance report failed only for missing
 * Gate J license metadata on a non-PRC, non-forbidden local model.
 */
export function isAllowUnverifiedLocalEligible(report: ModelProvenanceReport): boolean {
  return report.reasonCode === 'ERR_UNKNOWN_UNLICENSED_MODEL' && !report.prcFlagged;
}

const GGUF_TYPE_UINT8 = 0;
const GGUF_TYPE_INT8 = 1;
const GGUF_TYPE_UINT16 = 2;
const GGUF_TYPE_INT16 = 3;
const GGUF_TYPE_UINT32 = 4;
const GGUF_TYPE_INT32 = 5;
const GGUF_TYPE_FLOAT32 = 6;
const GGUF_TYPE_BOOL = 7;
const GGUF_TYPE_STRING = 8;
const GGUF_TYPE_ARRAY = 9;
const GGUF_TYPE_UINT64 = 10;
const GGUF_TYPE_INT64 = 11;
const GGUF_TYPE_FLOAT64 = 12;

const MAX_REASONABLE_STRING_BYTES = 8 * 1024 * 1024;
const MAX_ARRAY_MATERIALIZE = 256;
const textDecoder = new TextDecoder('utf-8', { fatal: true });

class BufferCursor {
  private readonly view: DataView;
  private readonly bytes: Uint8Array;
  offset = 0;

  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
    this.view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  remaining(): number {
    return this.bytes.byteLength - this.offset;
  }

  readUint8(): number {
    if (this.remaining() < 1) {
      throw new RangeError('EOF');
    }
    const v = this.view.getUint8(this.offset);
    this.offset += 1;
    return v;
  }

  readInt8(): number {
    if (this.remaining() < 1) {
      throw new RangeError('EOF');
    }
    const v = this.view.getInt8(this.offset);
    this.offset += 1;
    return v;
  }

  readUint16(): number {
    if (this.remaining() < 2) {
      throw new RangeError('EOF');
    }
    const v = this.view.getUint16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readInt16(): number {
    if (this.remaining() < 2) {
      throw new RangeError('EOF');
    }
    const v = this.view.getInt16(this.offset, true);
    this.offset += 2;
    return v;
  }

  readUint32(): number {
    if (this.remaining() < 4) {
      throw new RangeError('EOF');
    }
    const v = this.view.getUint32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readInt32(): number {
    if (this.remaining() < 4) {
      throw new RangeError('EOF');
    }
    const v = this.view.getInt32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readFloat32(): number {
    if (this.remaining() < 4) {
      throw new RangeError('EOF');
    }
    const v = this.view.getFloat32(this.offset, true);
    this.offset += 4;
    return v;
  }

  readUint64Number(): number {
    if (this.remaining() < 8) {
      throw new RangeError('EOF');
    }
    const big = this.view.getBigUint64(this.offset, true);
    this.offset += 8;
    return Number(big);
  }

  readInt64Number(): number {
    if (this.remaining() < 8) {
      throw new RangeError('EOF');
    }
    const big = this.view.getBigInt64(this.offset, true);
    this.offset += 8;
    return Number(big);
  }

  readFloat64(): number {
    if (this.remaining() < 8) {
      throw new RangeError('EOF');
    }
    const v = this.view.getFloat64(this.offset, true);
    this.offset += 8;
    return v;
  }

  readString(materialize = true): string | undefined {
    const len = this.readUint64Number();
    if (!Number.isFinite(len) || len < 0 || len > MAX_REASONABLE_STRING_BYTES) {
      throw new Error(`Invalid GGUF string byte length: ${len}`);
    }
    if (this.remaining() < len) {
      throw new RangeError('EOF');
    }
    if (!materialize) {
      this.offset += len;
      return undefined;
    }
    const slice = this.bytes.subarray(this.offset, this.offset + len);
    this.offset += len;
    return textDecoder.decode(slice);
  }

  readValue(
    typeId: number,
    materialize = true,
    depth = 0,
    failOnOversizedArray = false,
  ): unknown {
    if (depth > 4) {
      throw new Error('Excessive GGUF nested array depth.');
    }
    switch (typeId) {
      case GGUF_TYPE_UINT8:
        return this.readUint8();
      case GGUF_TYPE_INT8:
        return this.readInt8();
      case GGUF_TYPE_UINT16:
        return this.readUint16();
      case GGUF_TYPE_INT16:
        return this.readInt16();
      case GGUF_TYPE_UINT32:
        return this.readUint32();
      case GGUF_TYPE_INT32:
        return this.readInt32();
      case GGUF_TYPE_FLOAT32:
        return this.readFloat32();
      case GGUF_TYPE_BOOL:
        return this.readUint8() !== 0;
      case GGUF_TYPE_STRING:
        return this.readString(materialize);
      case GGUF_TYPE_UINT64:
        return this.readUint64Number();
      case GGUF_TYPE_INT64:
        return this.readInt64Number();
      case GGUF_TYPE_FLOAT64:
        return this.readFloat64();
      case GGUF_TYPE_ARRAY: {
        const elemType = this.readUint32();
        const count = this.readUint64Number();
        if (!Number.isFinite(count) || count < 0 || count > 2_000_000) {
          throw new Error(`Invalid GGUF array length: ${count}`);
        }
        if (failOnOversizedArray && count > MAX_ARRAY_MATERIALIZE) {
          throw new Error(
            `Security-sensitive GGUF lineage array exceeds max allowed elements (${count} > ${MAX_ARRAY_MATERIALIZE}).`,
          );
        }
        const shouldMaterialize =
          failOnOversizedArray || (materialize && count <= MAX_ARRAY_MATERIALIZE);
        const arr: unknown[] | undefined = shouldMaterialize ? [] : undefined;
        for (let i = 0; i < count; i++) {
          const item = this.readValue(elemType, shouldMaterialize, depth + 1, failOnOversizedArray);
          if (arr !== undefined) {
            arr.push(item);
          }
        }
        return arr ?? { arrayLength: count, elemType };
      }
      default:
        throw new Error(`Unknown GGUF metadata value type: ${typeId}`);
    }
  }
}

function buildGgufInspectionFromMetadata(
  version: number,
  tensorCount: number,
  metadataKvCount: number,
  parsedKvCount: number,
  truncated: boolean,
  metadata: Record<string, unknown>,
): GgufHeaderInspection {
  const hasOwn = (key: string): boolean => Object.prototype.hasOwnProperty.call(metadata, key);
  const str = (key: string): string | undefined => {
    if (!hasOwn(key)) {
      return undefined;
    }
    const val = metadata[key];
    return typeof val === 'string' && val.length > 0 ? val : undefined;
  };
  const num = (key: string): number | undefined => {
    if (!hasOwn(key)) {
      return undefined;
    }
    const val = metadata[key];
    return typeof val === 'number' && Number.isFinite(val) ? val : undefined;
  };

  const architecture = str('general.architecture');
  const name = str('general.name');
  const author = str('general.author');
  const organization = str('general.organization');
  const basename = str('general.basename');
  const finetune = str('general.finetune');
  const license = str('general.license');
  const licenseName = str('general.license.name');
  const licenseLink = str('general.license.link');
  const url = str('general.url');
  const repoUrl = str('general.repo_url') ?? url;
  const parameterCount =
    num('general.parameter_count') ??
    (architecture !== undefined ? num(`${architecture}.parameter_count`) : undefined);
  const contextLength =
    architecture !== undefined ? num(`${architecture}.context_length`) : undefined;

  return {
    valid: true,
    isPickle: false,
    magic: 'GGUF',
    version,
    tensorCount,
    metadataKvCount,
    parsedKvCount,
    truncated,
    metadata,
    ...(architecture !== undefined ? { architecture } : {}),
    ...(name !== undefined ? { name } : {}),
    ...(author !== undefined ? { author } : {}),
    ...(organization !== undefined ? { organization } : {}),
    ...(basename !== undefined ? { basename } : {}),
    ...(finetune !== undefined ? { finetune } : {}),
    ...(license !== undefined ? { license } : {}),
    ...(licenseName !== undefined ? { licenseName } : {}),
    ...(licenseLink !== undefined ? { licenseLink } : {}),
    ...(url !== undefined ? { url } : {}),
    ...(repoUrl !== undefined ? { repoUrl } : {}),
    ...(parameterCount !== undefined ? { parameterCount } : {}),
    ...(contextLength !== undefined ? { contextLength } : {}),
  };
}

const FORBIDDEN_GGUF_METADATA_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function isSecuritySensitiveGgufKey(key: string | undefined): boolean {
  if (key === undefined) {
    return false;
  }
  return (
    key === 'general.tags' ||
    key === 'general.url' ||
    key === 'general.repo_url' ||
    key === 'tokenizer.ggml.pre' ||
    key === 'tokenizer.chat_template' ||
    key === 'general.architecture' ||
    key === 'general.name' ||
    key === 'general.author' ||
    key === 'general.organization' ||
    key === 'general.basename' ||
    key === 'general.finetune' ||
    key.startsWith('general.base_model.') ||
    key.startsWith('general.source.') ||
    key.startsWith('general.license')
  );
}

/**
 * Pure-Buffer parser for GGUF v2/v3 headers and metadata KV entries.
 * Explicitly detects and rejects Python pickle headers (0x80) and unsupported magic/versions.
 */
export function inspectGgufHeaderBuffer(buffer: Uint8Array): GgufHeaderInspection {
  const emptyMeta = (): Record<string, unknown> => Object.create(null) as Record<string, unknown>;
  if (buffer.byteLength === 0) {
    return {
      valid: false,
      isPickle: false,
      magic: '',
      version: 0,
      tensorCount: 0,
      metadataKvCount: 0,
      parsedKvCount: 0,
      truncated: true,
      errorCode: 'ERR_INVALID_GGUF_HEADER',
      errorMessage: 'Empty GGUF header buffer.',
      metadata: emptyMeta(),
    };
  }

  if (buffer[0] === 0x80) {
    return {
      valid: false,
      isPickle: true,
      magic: 'PICKLE_0x80',
      version: 0,
      tensorCount: 0,
      metadataKvCount: 0,
      parsedKvCount: 0,
      truncated: false,
      errorCode: 'ERR_PICKLE_FORBIDDEN',
      errorMessage: 'Python pickle format (0x80) is strictly forbidden.',
      metadata: emptyMeta(),
    };
  }

  if (buffer.byteLength < 24) {
    const shortMagic = Array.from(
      buffer.subarray(0, Math.min(4, buffer.byteLength)),
      (byte) => String.fromCharCode(byte),
    ).join('');
    return {
      valid: false,
      isPickle: false,
      magic: shortMagic,
      version: 0,
      tensorCount: 0,
      metadataKvCount: 0,
      parsedKvCount: 0,
      truncated: true,
      errorCode: 'ERR_INVALID_GGUF_HEADER',
      errorMessage: `GGUF header too short (${buffer.byteLength} bytes < 24).`,
      metadata: emptyMeta(),
    };
  }

  const magic = String.fromCharCode(buffer[0]!, buffer[1]!, buffer[2]!, buffer[3]!);
  if (magic !== 'GGUF') {
    return {
      valid: false,
      isPickle: false,
      magic,
      version: 0,
      tensorCount: 0,
      metadataKvCount: 0,
      parsedKvCount: 0,
      truncated: false,
      errorCode: 'ERR_INVALID_GGUF_HEADER',
      errorMessage: `Invalid GGUF magic "${magic}".`,
      metadata: emptyMeta(),
    };
  }

  const cursor = new BufferCursor(buffer);
  cursor.offset = 4;
  const version = cursor.readUint32();
  if (version !== 2 && version !== 3) {
    return {
      valid: false,
      isPickle: false,
      magic,
      version,
      tensorCount: 0,
      metadataKvCount: 0,
      parsedKvCount: 0,
      truncated: false,
      errorCode: 'ERR_INVALID_GGUF_HEADER',
      errorMessage: `Unsupported GGUF version ${version} (expected 2 or 3).`,
      metadata: emptyMeta(),
    };
  }

  const tensorCount = cursor.readUint64Number();
  const metadataKvCount = cursor.readUint64Number();
  const metadata: Record<string, unknown> = emptyMeta();

  let parsedKvCount = 0;
  let truncated = false;
  const maxLoop = Math.min(metadataKvCount, 100_000);

  for (let i = 0; i < maxLoop; i++) {
    if (cursor.remaining() < 12) {
      truncated = true;
      break;
    }
    try {
      const key = cursor.readString(true);
      const valType = cursor.readUint32();
      const val = cursor.readValue(valType, true, 0, isSecuritySensitiveGgufKey(key));
      if (key !== undefined) {
        if (FORBIDDEN_GGUF_METADATA_KEYS.has(key)) {
          return {
            valid: false,
            isPickle: false,
            magic,
            version,
            tensorCount,
            metadataKvCount,
            parsedKvCount,
            truncated,
            errorCode: 'ERR_INVALID_GGUF_HEADER',
            errorMessage: `Forbidden prototype-polluting GGUF metadata key "${key}".`,
            metadata,
          };
        }
        if (Object.prototype.hasOwnProperty.call(metadata, key)) {
          return {
            valid: false,
            isPickle: false,
            magic,
            version,
            tensorCount,
            metadataKvCount,
            parsedKvCount,
            truncated,
            errorCode: 'ERR_INVALID_GGUF_HEADER',
            errorMessage: `Duplicate GGUF metadata key "${key}" is forbidden.`,
            metadata,
          };
        }
        metadata[key] = val;
      }
      parsedKvCount++;
    } catch (err) {
      if (err instanceof RangeError) {
        truncated = true;
        break;
      }
      return {
        valid: false,
        isPickle: false,
        magic,
        version,
        tensorCount,
        metadataKvCount,
        parsedKvCount,
        truncated,
        errorCode: 'ERR_INVALID_GGUF_HEADER',
        errorMessage: err instanceof Error ? err.message : 'Malformed GGUF metadata.',
        metadata,
      };
    }
  }

  if (metadataKvCount > maxLoop || parsedKvCount < metadataKvCount) {
    truncated = true;
  }

  return buildGgufInspectionFromMetadata(
    version,
    tensorCount,
    metadataKvCount,
    parsedKvCount,
    truncated,
    metadata,
  );
}

/**
 * Inspects a GGUF file on disk reading only header bytes (default up to 16 MiB) without loading model weights.
 */
export async function inspectGgufHeaderFile(
  filePath: string,
  maxHeaderBytes = 16 * 1024 * 1024,
): Promise<GgufHeaderInspection> {
  const handle = await open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const stat = await handle.stat();
    if (!stat.isFile()) {
      throw new Error(
        `ERR_INVALID_GGUF_HEADER: Refusing to inspect non-regular GGUF path "${filePath}" (expected regular file).`,
      );
    }
    const initialSize = Math.min(stat.size, Math.min(256 * 1024, maxHeaderBytes));
    let buf = Buffer.alloc(initialSize);
    const firstRead = await handle.read(buf, 0, initialSize, 0);
    let activeSlice = buf.subarray(0, firstRead.bytesRead);

    let inspection = inspectGgufHeaderBuffer(activeSlice);
    if (
      inspection.valid &&
      inspection.truncated &&
      stat.size > initialSize &&
      maxHeaderBytes > initialSize
    ) {
      const targetSize = Math.min(stat.size, maxHeaderBytes);
      buf = Buffer.alloc(targetSize);
      const fullHeaderRead = await handle.read(buf, 0, targetSize, 0);
      activeSlice = buf.subarray(0, fullHeaderRead.bytesRead);
      inspection = inspectGgufHeaderBuffer(activeSlice);
    }
    return inspection;
  } finally {
    await handle.close();
  }
}

const PRC_UNCONDITIONAL_ARCH_PREFIXES = [
  'qwen',
  'deepseek',
  'baichuan',
  'internlm',
  'chatglm',
  'minicpm',
  'aquila',
  'hunyuan',
  'ernie',
  'telechat',
  'skywork',
  'doubao',
  'moonshot',
  'kimi',
  'minimax',
  'abab',
  'paddle',
  'pangu',
] as const;

const PRC_BOUNDED_ARCH_REGEX = /^(yi|glm|bge|step|seed)($|[-_0-9.v])/i;

const CONFUSABLE_CHAR_MAP: Readonly<Record<string, string>> = {
  '\u0410': 'A', '\u0430': 'a', // Cyrillic A/a
  '\u0412': 'B', '\u0432': 'b', // Cyrillic Ve
  '\u0421': 'C', '\u0441': 'c', // Cyrillic Es
  '\u0415': 'E', '\u0435': 'e', // Cyrillic Ie
  '\u0401': 'E', '\u0451': 'e', // Cyrillic Io
  '\u041D': 'H', '\u043D': 'h', // Cyrillic En
  '\u0406': 'I', '\u0456': 'i', // Cyrillic Byelorussian-Ukrainian I
  '\u0407': 'I', '\u0457': 'i', // Cyrillic Yi
  '\u0408': 'J', '\u0458': 'j', // Cyrillic Je
  '\u041A': 'K', '\u043A': 'k', // Cyrillic Ka
  '\u041C': 'M', '\u043C': 'm', // Cyrillic Em
  '\u041E': 'O', '\u043E': 'o', // Cyrillic O
  '\u0420': 'P', '\u0440': 'p', // Cyrillic Er
  '\u0405': 'S', '\u0455': 's', // Cyrillic Dze
  '\u0422': 'T', '\u0442': 't', // Cyrillic Te
  '\u0423': 'Y', '\u0443': 'y', // Cyrillic U
  '\u0425': 'X', '\u0445': 'x', // Cyrillic Ha
  '\u051C': 'W', '\u051D': 'w', // Cyrillic We
  '\u051A': 'Q', '\u051B': 'q', // Cyrillic Qa
  '\u0391': 'A', '\u03B1': 'a', // Greek Alpha
  '\u0392': 'B', '\u03B2': 'b', // Greek Beta
  '\u0395': 'E', '\u03B5': 'e', // Greek Epsilon
  '\u0396': 'Z', '\u03B6': 'z', // Greek Zeta
  '\u0397': 'H', '\u03B7': 'h', // Greek Eta
  '\u0399': 'I', '\u03B9': 'i', // Greek Iota
  '\u039A': 'K', '\u03BA': 'k', // Greek Kappa
  '\u039C': 'M', '\u03BC': 'm', // Greek Mu
  '\u039D': 'N', '\u03BD': 'n', // Greek Nu
  '\u039F': 'O', '\u03BF': 'o', // Greek Omicron
  '\u03A1': 'P', '\u03C1': 'p', // Greek Rho
  '\u03A4': 'T', '\u03C4': 't', // Greek Tau
  '\u03A5': 'Y', '\u03C5': 'y', // Greek Upsilon
  '\u03A7': 'X', '\u03C7': 'x', // Greek Chi
  '\u0131': 'i', // Latin dotless i
  '\u017F': 's', // Latin long s
};

const INVISIBLE_AND_MARK_REGEX =
  /[\p{Cc}\p{Cf}\p{Mn}\u00AD\u034F\u061C\u0640\u115F\u1160\u17B4\u17B5\u180B-\u180E\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFE00-\uFE0F\uFEFF]/gu;
const UNICODE_DASH_REGEX = /[\u2010-\u2015\u2212\uFE58\uFE63\uFF0D]/gu;
const MAX_URL_DECODE_PASSES = 16;

class ExcessiveProvenanceEncodingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ExcessiveProvenanceEncodingError';
  }
}

function decodePercentSegmentPermissive(segment: string): string {
  try {
    return decodeURIComponent(segment);
  } catch {
    let out = '';
    let i = 0;
    while (i < segment.length) {
      let decoded = false;
      for (let bytes = 4; bytes >= 1; bytes -= 1) {
        const sliceLen = bytes * 3;
        if (i + sliceLen <= segment.length) {
          const sub = segment.slice(i, i + sliceLen);
          try {
            out += decodeURIComponent(sub);
            i += sliceLen;
            decoded = true;
            break;
          } catch {
            // Try shorter UTF-8 byte sequence
          }
        }
      }
      if (!decoded) {
        out += segment.slice(i, i + 3);
        i += 3;
      }
    }
    return out;
  }
}

function decodePercentAndNormalizePass(input: string): string {
  return input
    .replace(/(?:%[0-9a-fA-F]{2})+/g, (segment) => decodePercentSegmentPermissive(segment))
    .normalize('NFKC');
}

function normalizeProvenanceText(raw: string): string {
  // Normalize NFKC BEFORE percent-decoding so fullwidth percent signs (e.g. `％71wen`) decode cleanly
  let current = raw.normalize('NFKC');
  for (let pass = 0; pass < MAX_URL_DECODE_PASSES; pass++) {
    const decoded = decodePercentAndNormalizePass(current);
    if (decoded === current) {
      break;
    }
    current = decoded;
  }
  if (decodePercentAndNormalizePass(current) !== current) {
    throw new ExcessiveProvenanceEncodingError(
      `Excessive nested URL percent-encoding (>${MAX_URL_DECODE_PASSES} passes) detected in provenance metadata.`,
    );
  }

  const stripped = current
    .normalize('NFD')
    .replace(INVISIBLE_AND_MARK_REGEX, '')
    .replace(UNICODE_DASH_REGEX, '-')
    .normalize('NFC');

  let hasConfusable = false;
  for (const ch of stripped) {
    if (Object.prototype.hasOwnProperty.call(CONFUSABLE_CHAR_MAP, ch)) {
      hasConfusable = true;
      break;
    }
  }
  if (!hasConfusable) {
    return stripped;
  }

  const out: string[] = [];
  for (const ch of stripped) {
    out.push(CONFUSABLE_CHAR_MAP[ch] ?? ch);
  }
  return out.join('');
}

const PRC_LINEAGE_PATTERNS: readonly RegExp[] = [
  /alibaba/i,
  /tongyi/i,
  /qwen/i,
  /(?<![a-z])qwq(?=$|[^a-z])/i,
  /deepseek/i,
  /(?<![a-z])k2[-_\s]?think(?:ing)?(?=$|[^a-z])/i,
  /thudm/i,
  /(?<![a-z])zai[-_\s]?org(?=$|[^a-z])/i,
  /(?<![a-z])zhipu/i,
  /(?<![a-z])moonshot/i,
  /(?<![a-z])01[._-]?ai(?=$|[^a-z])/i,
  /baichuan/i,
  /(?<![a-z])baai(?=$|[^a-z])/i,
  /(?<![a-z])bytedance/i,
  /(?<![a-z])tencent/i,
  /(?<![a-z])baidu/i,
  /(?<![a-z])thenlper/i,
  /(?<![a-z])gte[-_\s]?(?:large|base|small|tiny|multilingual|qwen|modernbert)(?=$|[^a-z])/i,
  /(?<![a-z])bge[-_\s]?(?:m3|large|base|small|reranker|multilingual|en|zh)(?=$|[^a-z])/i,
  /(?<![a-z])yi[-_\s]?(?:1\.5|34b|9b|6b|vl|coder|large)(?=$|[^a-z])/i,
  /chatglm/i,
  /(?<![a-z])glm[-_\s]?[3-9]v?(?=$|[^a-z])/i,
  /minicpm/i,
  /intern(?:lm|vl)/i,
  /(?<![a-z])ernie(?=$|[^a-z])/i,
  /(?<![a-z])hunyuan/i,
  /(?<![a-z])doubao/i,
  /(?<![a-z])kimi(?=$|[^a-z])/i,
  /(?<![a-z])minimax/i,
  /(?<![a-z])pangu/i,
  /(?<![a-z])aquila(?=$|[^a-z])/i,
  /(?<![a-z])telechat/i,
  /(?<![a-z])skywork/i,
  /(?<![a-z])stepfun/i,
  /(?<![a-z])step[-_\s]?\d(?=$|[^a-z])/i,
  /(?<![a-z])seed[-_\s]?oss(?=$|[^a-z])/i,
  /(?<![a-z])openbmb/i,
  /(?<![a-z])shanghai[-_\s]?ai[-_\s]?lab(?=$|[^a-z])/i,
  /(?<![a-z])mxbai[-_\s]?rerank[-_\s]?v2(?=$|[^a-z])/i,
  /(?<![a-z])openjev/i,
  /(?<![a-z])sii[-_\s]?decision(?=$|[^a-z])/i,
];

const BANNED_COPYLEFT_OR_NC_LICENSE_PATTERNS: readonly RegExp[] = [
  /(?:^|[^a-z])(a?gpl|lgpl|sspl|eupl|osl|cpal|mpl|epl|cddl|gfdl|busl)(?:$|[^a-z])/i,
  /gnu\s+(?:affero\s+|lesser\s+)?general\s+public\s+license/i,
  /server\s+side\s+public\s+license/i,
  /cc-by-(?:sa|nc)/i,
  /non[-\s]?commercial/i,
  /\bmrl\b/i,
  /mistral\s+research\s+license/i,
  /\bmnpl\b/i,
  /mistral\s+non-production\s+license/i,
  /commons[-\s]?clause/i,
  /server-side/i,
  /ms-rl/i,
];

const NON_OSI_COMMUNITY_LICENSE_PATTERNS: readonly RegExp[] = [
  /\blfm(?:-?\d+(?:\.\d+)?)?\b/i,
  /\bliquid\s+(?:ai\s+)?foundation\s+license\b/i,
  /lfm\s+open\s+license/i,
  /\bllama[\s._-]*(?:(?:3(?:\.\d)?|[24])(?:[\s._-]*(?:community|license))*|(?:community|license)(?:[\s._-]*(?:community|license))*(?:[\s._-]*(?:3(?:\.\d)?|[24])(?:[\s._-]*(?:community|license))*)?)\b/i,
  /^llama$/i,
  /gemma[\s_-]*terms[\s_-]*of[\s_-]*use/i,
  /^gemma$/i,
];

const BANNED_LICENSE_PATTERNS: readonly RegExp[] = [
  ...BANNED_COPYLEFT_OR_NC_LICENSE_PATTERNS,
  ...NON_OSI_COMMUNITY_LICENSE_PATTERNS,
];

const ALLOWED_GATE_J_LICENSES_CANONICAL: ReadonlyMap<string, string> = new Map([
  ['apache-2.0', 'Apache-2.0'],
  ['mit', 'MIT'],
  ['bsd-2-clause', 'BSD-2-Clause'],
  ['bsd-3-clause', 'BSD-3-Clause'],
  ['isc', 'ISC'],
  ['0bsd', '0BSD'],
  ['blueoak-1.0.0', 'BlueOak-1.0.0'],
  ['cc0-1.0', 'CC0-1.0'],
  ['unlicense', 'Unlicense'],
]);

const ALLOWED_SPDX_EXCEPTIONS_CANONICAL: ReadonlyMap<string, string> = new Map([
  ['llvm-exception', 'LLVM-exception'],
  ['autoconf-exception-2.0', 'Autoconf-exception-2.0'],
  ['classpath-exception-2.0', 'Classpath-exception-2.0'],
  ['gcc-exception-3.1', 'GCC-exception-3.1'],
]);

const SINGLE_LICENSE_ALIASES: ReadonlyMap<string, string> = new Map([
  ['apache-2.0', 'Apache-2.0'],
  ['apache 2.0', 'Apache-2.0'],
  ['apache_2.0', 'Apache-2.0'],
  ['apache license 2.0', 'Apache-2.0'],
  ['apache license, version 2.0', 'Apache-2.0'],
  ['apache license version 2.0', 'Apache-2.0'],
  ['mit', 'MIT'],
  ['mit license', 'MIT'],
  ['bsd-3-clause', 'BSD-3-Clause'],
  ['bsd 3-clause', 'BSD-3-Clause'],
  ['bsd-2-clause', 'BSD-2-Clause'],
  ['bsd 2-clause', 'BSD-2-Clause'],
  ['0bsd', '0BSD'],
  ['isc', 'ISC'],
  ['unlicense', 'Unlicense'],
  ['the unlicense', 'Unlicense'],
  ['cc0-1.0', 'CC0-1.0'],
  ['cc0 1.0', 'CC0-1.0'],
  ['blueoak-1.0.0', 'BlueOak-1.0.0'],
]);

const ALLOWED_LICENSE_URLS: ReadonlyArray<readonly [RegExp, string]> = [
  [/^https?:\/\/(?:www\.)?apache\.org\/licenses\/LICENSE-2\.0(?:\.txt|\.html)?\/?$/i, 'Apache-2.0'],
  [/^https?:\/\/spdx\.org\/licenses\/Apache-2\.0(?:\.html|\.json)?\/?$/i, 'Apache-2.0'],
  [/^https?:\/\/opensource\.org\/licenses?\/Apache-2\.0\/?$/i, 'Apache-2.0'],
  [/^https?:\/\/ai\.google\.dev\/gemma\/docs\/gemma_4_license\/?$/i, 'Apache-2.0'],
  [/^https?:\/\/opensource\.org\/licenses?\/MIT\/?$/i, 'MIT'],
  [/^https?:\/\/spdx\.org\/licenses\/MIT(?:\.html|\.json)?\/?$/i, 'MIT'],
  [/^https?:\/\/opensource\.org\/licenses?\/BSD-3-Clause\/?$/i, 'BSD-3-Clause'],
  [/^https?:\/\/opensource\.org\/licenses?\/BSD-2-Clause\/?$/i, 'BSD-2-Clause'],
  [/^https?:\/\/opensource\.org\/licenses?\/ISC\/?$/i, 'ISC'],
  [/^https?:\/\/creativecommons\.org\/publicdomain\/zero\/1\.0\/?(?:legalcode)?\/?$/i, 'CC0-1.0'],
  [/^https?:\/\/unlicense\.org\/?$/i, 'Unlicense'],
];

interface SpdxAstNode {
  readonly type: 'OR' | 'AND' | 'IDENTIFIER';
  readonly hasCopyleft: boolean;
  readonly isPermissive: boolean;
  readonly isApacheOrMit: boolean;
  readonly ok: boolean;
  readonly canonical: string;
}

function isCopyleftSpdxId(id: string): boolean {
  const clean = id.trim();
  return BANNED_LICENSE_PATTERNS.some((pat) => pat.test(clean));
}

function evaluateSpdxLicenseExpression(expr: string): {
  readonly ok: boolean;
  readonly canonical?: string;
  readonly isApacheOrMit: boolean;
  readonly error?: string;
} {
  const trimmed = expr.trim();
  if (!trimmed) {
    return { ok: false, isApacheOrMit: false, error: 'Empty license expression' };
  }

  const singleAlias = SINGLE_LICENSE_ALIASES.get(trimmed.toLowerCase());
  if (singleAlias !== undefined) {
    return {
      ok: true,
      canonical: singleAlias,
      isApacheOrMit: singleAlias === 'Apache-2.0' || singleAlias === 'MIT',
    };
  }

  const tokens: string[] = [];
  const regex = /\s*(\(|\)|[^\s()]+)\s*/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(trimmed)) !== null) {
    tokens.push(match[1]!);
  }
  if (tokens.length === 0) {
    return { ok: false, isApacheOrMit: false, error: 'Empty license expression' };
  }

  let pos = 0;
  const peek = (): string | undefined => tokens[pos];
  const peekOp = (): 'AND' | 'OR' | 'WITH' | undefined => {
    const t = tokens[pos];
    if (t === undefined) {
      return undefined;
    }
    const upper = t.toUpperCase();
    return upper === 'AND' || upper === 'OR' || upper === 'WITH' ? upper : undefined;
  };
  const consume = (): string => tokens[pos++]!;

  const parseExpression = (): SpdxAstNode => parseOr();

  const parseOr = (): SpdxAstNode => {
    let node = parseAnd();
    while (peekOp() === 'OR') {
      consume();
      const right = parseAnd();
      const hasCopyleft = node.hasCopyleft || right.hasCopyleft;
      const isPermissive = (node.isPermissive || right.isPermissive) && !hasCopyleft;
      const isApacheOrMit = (node.isApacheOrMit || right.isApacheOrMit) && !hasCopyleft;
      node = {
        type: 'OR',
        hasCopyleft,
        isPermissive,
        isApacheOrMit,
        ok: isPermissive && !hasCopyleft,
        canonical: `${node.canonical} OR ${right.canonical}`,
      };
    }
    return node;
  };

  const parseAnd = (): SpdxAstNode => {
    let node = parsePrimary();
    while (peekOp() === 'AND') {
      consume();
      const right = parsePrimary();
      const hasCopyleft = node.hasCopyleft || right.hasCopyleft;
      const isPermissive = node.isPermissive && right.isPermissive && !hasCopyleft;
      const isApacheOrMit = node.isApacheOrMit && right.isApacheOrMit && !hasCopyleft;
      node = {
        type: 'AND',
        hasCopyleft,
        isPermissive,
        isApacheOrMit,
        ok: isPermissive && !hasCopyleft,
        canonical: `${node.canonical} AND ${right.canonical}`,
      };
    }
    return node;
  };

  const parsePrimary = (): SpdxAstNode => {
    const token = peek();
    if (!token) {
      throw new Error('Unexpected end of license expression');
    }
    if (token === '(') {
      consume();
      const inner = parseExpression();
      if (peek() !== ')') {
        throw new Error('Missing closing parenthesis in license expression');
      }
      consume();
      return {
        ...inner,
        canonical: `(${inner.canonical})`,
      };
    }
    const op = peekOp();
    if (op === 'OR' || op === 'AND' || op === 'WITH' || token === ')') {
      throw new Error(`Unexpected token "${token}" in license expression`);
    }
    consume();

    let canonicalBase = ALLOWED_GATE_J_LICENSES_CANONICAL.get(token.toLowerCase()) ?? token;
    let fullId = token;
    if (peekOp() === 'WITH') {
      consume();
      const exc = peek();
      const excOp = peekOp();
      if (!exc || exc === '(' || exc === ')' || excOp !== undefined) {
        throw new Error('Missing exception identifier after WITH');
      }
      const consumedExc = consume();
      fullId += ` WITH ${consumedExc}`;
      canonicalBase = `${canonicalBase} WITH ${consumedExc}`;
    }

    const cleanId = fullId.trim();
    const copyleft = isCopyleftSpdxId(cleanId);
    let permissive = false;
    let apacheOrMit = false;
    if (!copyleft) {
      const baseCanonical = ALLOWED_GATE_J_LICENSES_CANONICAL.get(cleanId.toLowerCase());
      if (baseCanonical !== undefined) {
        permissive = true;
        apacheOrMit = baseCanonical === 'Apache-2.0' || baseCanonical === 'MIT';
      } else if (/\s+WITH\s+/i.test(cleanId)) {
        const parts = cleanId.split(/\s+WITH\s+/i);
        const basePart = parts[0]?.trim() ?? '';
        const excPart = parts[1]?.trim() ?? '';
        const matchedBase = ALLOWED_GATE_J_LICENSES_CANONICAL.get(basePart.toLowerCase());
        const matchedExc = ALLOWED_SPDX_EXCEPTIONS_CANONICAL.get(excPart.toLowerCase());
        if (
          parts.length === 2 &&
          matchedBase !== undefined &&
          matchedExc !== undefined &&
          !isCopyleftSpdxId(excPart)
        ) {
          permissive = true;
          apacheOrMit = matchedBase === 'Apache-2.0' || matchedBase === 'MIT';
          canonicalBase = `${matchedBase} WITH ${matchedExc}`;
        }
      }
    }

    return {
      type: 'IDENTIFIER',
      hasCopyleft: copyleft,
      isPermissive: permissive,
      isApacheOrMit: apacheOrMit,
      ok: permissive && !copyleft,
      canonical: canonicalBase,
    };
  };

  try {
    const ast = parseExpression();
    if (pos < tokens.length) {
      return {
        ok: false,
        isApacheOrMit: false,
        error: `Trailing token "${tokens[pos]}" in license expression`,
      };
    }
    if (ast.hasCopyleft) {
      return {
        ok: false,
        isApacheOrMit: false,
        error: 'Forbidden viral copyleft license detected in expression',
      };
    }
    if (!ast.ok || !ast.isPermissive) {
      return {
        ok: false,
        isApacheOrMit: false,
        error: 'Unapproved or non-permissive license in expression',
      };
    }
    return {
      ok: true,
      canonical: ast.canonical,
      isApacheOrMit: ast.isApacheOrMit,
    };
  } catch (err) {
    return {
      ok: false,
      isApacheOrMit: false,
      error: `SPDX syntax error: ${err instanceof Error ? err.message : String(err)}`,
    };
  }
}

interface LicenseGroupEvaluation {
  readonly present: boolean;
  readonly ok: boolean;
  readonly resolvedLicense?: string;
  readonly isApacheOrMit: boolean;
  readonly isNonOsiCommunityOnly?: boolean;
  readonly rawNonOsiLicense?: string;
  readonly errorReason?: string;
}

function evaluateLicenseFieldGroup(fields: {
  readonly license?: string;
  readonly licenseName?: string;
  readonly licenseLink?: string;
}): LicenseGroupEvaluation {
  const rawLicense = fields.license?.trim();
  const rawName = fields.licenseName?.trim();
  const rawLink = fields.licenseLink?.trim();

  const nonEmpty = [rawLicense, rawName, rawLink].filter(
    (v): v is string => v !== undefined && v.length > 0,
  );
  if (nonEmpty.length === 0) {
    return { present: false, ok: true, isApacheOrMit: false };
  }

  for (const val of nonEmpty) {
    const normVal = normalizeProvenanceText(val);
    for (const banned of BANNED_COPYLEFT_OR_NC_LICENSE_PATTERNS) {
      if (banned.test(normVal)) {
        return {
          present: true,
          ok: false,
          isApacheOrMit: false,
          errorReason: `Model rejected: copyleft or non-commercial license "${val}" fails Gate J.`,
        };
      }
    }
  }

  for (const val of nonEmpty) {
    const normVal = normalizeProvenanceText(val);
    for (const nonOsi of NON_OSI_COMMUNITY_LICENSE_PATTERNS) {
      if (nonOsi.test(normVal)) {
        return {
          present: true,
          ok: false,
          isApacheOrMit: false,
          isNonOsiCommunityOnly: true,
          rawNonOsiLicense: val,
          errorReason: `Model rejected: non-OSI community/custom license "${val}" fails default Gate J (pass --allow-non-osi-license to opt in with non_osi_license_override attestation; PRC and copyleft/NC remain blocked).`,
        };
      }
    }
  }

  let resolvedLicense: string | undefined;
  let isApacheOrMit = false;

  for (const candidate of [rawLicense, rawName]) {
    if (candidate === undefined || candidate.length === 0) {
      continue;
    }
    const normCand = normalizeProvenanceText(candidate);
    const spdx = evaluateSpdxLicenseExpression(normCand);
    if (!spdx.ok || spdx.canonical === undefined) {
      return {
        present: true,
        ok: false,
        isApacheOrMit: false,
        errorReason: `Model rejected: license "${candidate}" is not on the Gate J permissive allowlist (${spdx.error ?? 'unapproved'}).`,
      };
    }
    if (resolvedLicense === undefined) {
      resolvedLicense = spdx.canonical;
      isApacheOrMit = spdx.isApacheOrMit;
    } else {
      isApacheOrMit = isApacheOrMit && spdx.isApacheOrMit;
    }
  }

  if (rawLink !== undefined && rawLink.length > 0) {
    const normLink = normalizeProvenanceText(rawLink);
    let linkMatched: string | undefined;
    for (const [pat, lic] of ALLOWED_LICENSE_URLS) {
      if (pat.test(normLink)) {
        linkMatched = lic;
        break;
      }
    }
    if (linkMatched === undefined) {
      return {
        present: true,
        ok: false,
        isApacheOrMit: false,
        errorReason: `Model rejected: license link "${rawLink}" is not an approved Gate J permissive license URL.`,
      };
    }
    const linkIsApacheOrMit = linkMatched === 'Apache-2.0' || linkMatched === 'MIT';
    if (resolvedLicense === undefined) {
      resolvedLicense = linkMatched;
      isApacheOrMit = linkIsApacheOrMit;
    } else {
      isApacheOrMit = isApacheOrMit && linkIsApacheOrMit;
    }
  }

  return {
    present: true,
    ok: resolvedLicense !== undefined,
    ...(resolvedLicense !== undefined ? { resolvedLicense } : {}),
    isApacheOrMit,
  };
}

function resolveJais3ModelId(paramCount: number | undefined, identityBlob: string, archLower: string): string {
  const normalizedParams =
    paramCount !== undefined && paramCount > 0 && paramCount < 1000
      ? paramCount * 1e9
      : paramCount;

  if (
    archLower === 'k2-horizon-moe' ||
    /(?<![\d.])375b(?=$|[^a-z0-9])|(?<![a-z0-9])a23b(?=$|[^a-z0-9])/i.test(identityBlob) ||
    (normalizedParams !== undefined && normalizedParams >= 200e9)
  ) {
    return 'IFM/Jais-3-375B-A23B';
  }
  if (
    /(?<![\d.])32b(?=$|[^a-z0-9])/i.test(identityBlob) ||
    (normalizedParams !== undefined && normalizedParams >= 25e9 && normalizedParams <= 45e9)
  ) {
    return 'IFM/Jais-3-32B';
  }
  if (
    /(?<![\d.])3\.?7b(?=$|[^a-z0-9])/i.test(identityBlob) ||
    (normalizedParams !== undefined && normalizedParams >= 3e9 && normalizedParams <= 4.5e9)
  ) {
    return 'IFM/Jais-3-3.7B';
  }
  if (
    /(?<![\d.])7(?:\.0)?b(?=$|[^a-z0-9])/i.test(identityBlob) ||
    (normalizedParams !== undefined && normalizedParams >= 6e9 && normalizedParams <= 9e9)
  ) {
    return 'IFM/Jais-3-7B';
  }
  if (
    /(?<![\d.])(?:0\.?9b|1\.?1b)(?=$|[^a-z0-9])/i.test(identityBlob) ||
    (normalizedParams !== undefined && normalizedParams >= 0.5e9 && normalizedParams <= 1.6e9)
  ) {
    return 'IFM/Jais-3-0.9B';
  }
  return 'IFM/Jais-3';
}

function isGgufHeaderInspection(obj: unknown): obj is GgufHeaderInspection {
  return (
    typeof obj === 'object' &&
    obj !== null &&
    'valid' in obj &&
    typeof (obj as GgufHeaderInspection).valid === 'boolean' &&
    'metadata' in obj
  );
}

interface ExtractedGgufLineage {
  readonly textFields: readonly string[];
  readonly baseModelLicenseGroups: ReadonlyArray<{
    readonly license?: string;
    readonly licenseName?: string;
    readonly licenseLink?: string;
  }>;
}

function collectMetadataStringValues(value: unknown, out: string[], depth = 0): void {
  if (typeof value === 'string') {
    if (value.trim().length > 0) {
      out.push(value);
    }
    return;
  }
  if (Array.isArray(value) && depth < 4) {
    for (const item of value) {
      collectMetadataStringValues(item, out, depth + 1);
    }
  }
}

function extractGgufLineageMetadata(
  metadata: Readonly<Record<string, unknown>> | undefined,
): ExtractedGgufLineage {
  if (metadata === undefined || typeof metadata !== 'object' || metadata === null) {
    return { textFields: [], baseModelLicenseGroups: [] };
  }
  const textFields: string[] = [];
  const baseLicMap = new Map<
    string,
    { license?: string; licenseName?: string; licenseLink?: string }
  >();

  for (const key of Object.keys(metadata)) {
    const val = metadata[key];
    if (
      key === 'general.url' ||
      key === 'general.repo_url' ||
      key === 'general.tags' ||
      key === 'tokenizer.ggml.pre' ||
      key === 'tokenizer.chat_template' ||
      key.startsWith('general.base_model.') ||
      key.startsWith('general.source.')
    ) {
      collectMetadataStringValues(val, textFields);
    }

    const baseLicMatch = /^general\.base_model\.([^.]+)\.(license(?:\.(?:name|link))?)$/.exec(key);
    if (baseLicMatch && typeof val === 'string' && val.trim().length > 0) {
      const idx = baseLicMatch[1]!;
      const field = baseLicMatch[2]!;
      const group = baseLicMap.get(idx) ?? {};
      if (field === 'license') {
        group.license = val;
      } else if (field === 'license.name') {
        group.licenseName = val;
      } else if (field === 'license.link') {
        group.licenseLink = val;
      }
      baseLicMap.set(idx, group);
    }
  }

  return {
    textFields,
    baseModelLicenseGroups: [...baseLicMap.values()],
  };
}

/**
 * Verifies model provenance against non-PRC origin and Gate J permissive license rules.
 */
export function verifyModelProvenance(
  input: ModelProvenanceInput | GgufHeaderInspection,
  options: VerifyProvenanceOptions = {},
): ModelProvenanceReport {
  const normalizedInput: ModelProvenanceInput = isGgufHeaderInspection(input)
    ? { header: input }
    : input;

  let header = normalizedInput.header;
  if (header === undefined && normalizedInput.rawHeaderBuffer !== undefined) {
    header = inspectGgufHeaderBuffer(normalizedInput.rawHeaderBuffer);
  }

  const reject = (
    reasonCode: ProvenanceReasonCode,
    reason: string,
    prcFlagged = false,
    architecture?: string,
  ): ModelProvenanceReport => {
    const report: ModelProvenanceReport = {
      trusted: false,
      status: 'PROVENANCE_REJECTED',
      reasonCode,
      reason,
      gateJAllowlisted: false,
      prcFlagged,
      ...(architecture !== undefined ? { architecture } : {}),
    };
    if (options.throwOnReject) {
      throw new DecisionValidationError('ERR_PROVENANCE_REJECTED', reason, { report });
    }
    return report;
  };

  if (header !== undefined) {
    if (header.isPickle) {
      return reject('ERR_PICKLE_FORBIDDEN', 'Model rejected: Python pickle (0x80) payload is forbidden.');
    }
    if (!header.valid) {
      return reject(
        'ERR_INVALID_GGUF_HEADER',
        header.errorMessage ?? 'Model rejected: invalid GGUF v2/v3 header.',
      );
    }
    if (header.truncated) {
      return reject(
        'ERR_INVALID_GGUF_HEADER',
        `Model rejected: GGUF header metadata is truncated (${header.parsedKvCount}/${header.metadataKvCount} KV entries parsed).`,
      );
    }
  }

  // Primary display/identity values never let caller overwrite binary header identity for trust decisions
  const displayArch = header?.architecture ?? normalizedInput.architecture;
  const displayName = header?.name ?? normalizedInput.name;
  const parameterCount = header?.parameterCount ?? normalizedInput.parameterCount;
  const preferredModelId = header !== undefined ? (header.name ?? normalizedInput.modelId) : (normalizedInput.modelId ?? displayName);

  try {
    const ggufLineage =
      header !== undefined
        ? extractGgufLineageMetadata(header.metadata)
        : { textFields: [], baseModelLicenseGroups: [] };

    // 1. PRC Architecture gate — inspect BOTH binary header architecture and caller-supplied architecture independently
    for (const rawArch of [header?.architecture, normalizedInput.architecture]) {
      if (typeof rawArch !== 'string' || rawArch.trim().length === 0) {
        continue;
      }
      const candidateLower = normalizeProvenanceText(rawArch).trim().toLowerCase();
      const matchesUnconditional = PRC_UNCONDITIONAL_ARCH_PREFIXES.some((prefix) =>
        candidateLower.startsWith(prefix),
      );
      if (matchesUnconditional || PRC_BOUNDED_ARCH_REGEX.test(candidateLower)) {
        return reject(
          'ERR_PRC_ARCHITECTURE_BLOCKED',
          `Model rejected: PRC architecture "${rawArch}" is blocked.`,
          true,
          rawArch,
        );
      }
    }

    // 2. PRC Lineage gate — inspect ALL fields from BOTH binary header (incl. lineage/tags/template/url) and caller inputs
    const allLineageFields = [
      header?.architecture,
      header?.name,
      header?.author,
      header?.organization,
      header?.basename,
      header?.finetune,
      header?.url,
      header?.repoUrl,
      header?.licenseLink,
      ...ggufLineage.textFields,
      normalizedInput.modelId,
      normalizedInput.architecture,
      normalizedInput.name,
      normalizedInput.author,
      normalizedInput.organization,
      normalizedInput.basename,
      normalizedInput.finetune,
      normalizedInput.repoUrl,
      normalizedInput.licenseLink,
      normalizedInput.fileName,
    ]
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .map((v) => normalizeProvenanceText(v))
      .join(' ');

    for (const pattern of PRC_LINEAGE_PATTERNS) {
      if (pattern.test(allLineageFields)) {
        return reject(
          'ERR_PRC_LINEAGE_BLOCKED',
          `Model rejected: PRC lineage pattern (${pattern.source}) detected.`,
          true,
          displayArch,
        );
      }
    }

    // 3. Evaluate BOTH binary header licenses (plus base_model licenses) and caller-supplied licenses independently via SPDX AST
    const headerLicEval =
      header !== undefined
        ? evaluateLicenseFieldGroup({
            ...(header.license !== undefined ? { license: header.license } : {}),
            ...(header.licenseName !== undefined ? { licenseName: header.licenseName } : {}),
            ...(header.licenseLink !== undefined ? { licenseLink: header.licenseLink } : {}),
          })
        : { present: false, ok: true, isApacheOrMit: false };

    const allowNonOsi = options.allowNonOsiLicense === true && !options.requireApacheOrMitOnly;
    let nonOsiDetectedLicense: string | undefined;

    if (headerLicEval.present && !headerLicEval.ok) {
      if (allowNonOsi && headerLicEval.isNonOsiCommunityOnly) {
        nonOsiDetectedLicense ??= headerLicEval.rawNonOsiLicense ?? 'NON_OSI_COMMUNITY_LICENSE';
      } else {
        return reject(
          'ERR_LICENSE_FORBIDDEN',
          headerLicEval.errorReason ?? 'Model rejected: GGUF header license fails Gate J.',
          false,
          displayArch,
        );
      }
    }

    for (const baseLicGroup of ggufLineage.baseModelLicenseGroups) {
      const baseLicEval = evaluateLicenseFieldGroup(baseLicGroup);
      if (baseLicEval.present && !baseLicEval.ok) {
        if (allowNonOsi && baseLicEval.isNonOsiCommunityOnly) {
          nonOsiDetectedLicense ??= baseLicEval.rawNonOsiLicense ?? 'NON_OSI_COMMUNITY_LICENSE';
        } else {
          return reject(
            'ERR_LICENSE_FORBIDDEN',
            baseLicEval.errorReason ?? 'Model rejected: GGUF base_model license fails Gate J.',
            false,
            displayArch,
          );
        }
      }
    }

    const callerLicEval = evaluateLicenseFieldGroup({
      ...(normalizedInput.license !== undefined ? { license: normalizedInput.license } : {}),
      ...(normalizedInput.licenseName !== undefined ? { licenseName: normalizedInput.licenseName } : {}),
      ...(normalizedInput.licenseLink !== undefined ? { licenseLink: normalizedInput.licenseLink } : {}),
    });

    if (callerLicEval.present && !callerLicEval.ok) {
      if (allowNonOsi && callerLicEval.isNonOsiCommunityOnly) {
        nonOsiDetectedLicense ??= callerLicEval.rawNonOsiLicense ?? 'NON_OSI_COMMUNITY_LICENSE';
      } else {
        return reject(
          'ERR_LICENSE_FORBIDDEN',
          callerLicEval.errorReason ?? 'Model rejected: caller license fails Gate J.',
          false,
          displayArch,
        );
      }
    }

    const hasHeaderPermissiveLicense = headerLicEval.present && headerLicEval.ok && headerLicEval.resolvedLicense !== undefined;
    const effectiveGateJ = headerLicEval.resolvedLicense ?? callerLicEval.resolvedLicense;
    const effectiveIsApacheOrMit = hasHeaderPermissiveLicense
      ? headerLicEval.isApacheOrMit
      : callerLicEval.isApacheOrMit;

    if (options.requireApacheOrMitOnly && effectiveGateJ !== undefined && !effectiveIsApacheOrMit) {
      return reject(
        'ERR_LICENSE_FORBIDDEN',
        `Model rejected: license "${effectiveGateJ}" is not Apache-2.0 or MIT.`,
        false,
        displayArch,
      );
    }

    // Negative combined identity blob (includes fileName, header lineage/url/tags/template & caller fields so legacy/banned families cannot hide)
    const negativeBlobLower = [
      header?.architecture,
      header?.name,
      header?.basename,
      header?.finetune,
      header?.url,
      header?.repoUrl,
      header?.organization,
      ...ggufLineage.textFields,
      normalizedInput.architecture,
      normalizedInput.modelId,
      normalizedInput.name,
      normalizedInput.basename,
      normalizedInput.finetune,
      normalizedInput.repoUrl,
      normalizedInput.fileName,
    ]
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .map((v) => normalizeProvenanceText(v))
      .join(' ')
      .toLowerCase();

    // Positive trust blob NEVER includes fileName; when a binary GGUF header is present, trust decisions use ONLY header identity fields
    const positiveFields =
      header !== undefined
        ? [
            header.architecture,
            header.name,
            header.basename,
            header.finetune,
            header.repoUrl,
            header.url,
            header.organization,
          ]
        : [
            normalizedInput.architecture,
            normalizedInput.modelId,
            normalizedInput.name,
            normalizedInput.basename,
            normalizedInput.finetune,
            normalizedInput.repoUrl,
          ];

    const positiveBlobLower = positiveFields
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .map((v) => normalizeProvenanceText(v))
      .join(' ')
      .toLowerCase();

    const positiveArchLower =
      header !== undefined
        ? normalizeProvenanceText(header.architecture ?? '').trim().toLowerCase()
        : normalizeProvenanceText(normalizedInput.architecture ?? '').trim().toLowerCase();

    const allArchLower = [header?.architecture, normalizedInput.architecture]
      .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
      .map((v) => normalizeProvenanceText(v).trim().toLowerCase());

    const isExplicitLegacyGemma =
      allArchLower.some(
        (a) => a === 'gemma' || a === 'gemma2' || a === 'gemma3' || a === 'gemma3n',
      ) ||
      /(?<![a-z0-9])gemma[-_\s]?(?:[123]n?|(?:1|2|4|7|9|12|27)b)(?=$|[^a-z0-9])/i.test(
        negativeBlobLower,
      ) ||
      /(?<![a-z0-9])embedding[-_\s]?gemma[-_\s]?300m(?=$|[^a-z0-9])/i.test(negativeBlobLower);

    const isJDecision4bName =
      /(?<![a-z0-9])j[-_\s]?decision[-_\s]?(?:4b|e4b)(?=$|[^a-z0-9])/i.test(positiveBlobLower) &&
      (header === undefined || positiveArchLower === 'gemma4');

    const isGemma4OrEmbed2 =
      !isExplicitLegacyGemma &&
      (positiveArchLower === 'gemma4' ||
        positiveArchLower === 'gemma-embedding2' ||
        positiveArchLower === 'embeddinggemma2' ||
        /(?<![a-z0-9])gemma[-_\s]?4(?=$|[^a-z0-9])|(?<![a-z0-9])embedding[-_\s]?gemma[-_\s]?2(?=$|[^a-z0-9])|(?<![a-z0-9])gemma[-_\s]?embedding[-_\s]?2(?=$|[^a-z0-9])/i.test(
          positiveBlobLower,
        ) ||
        isJDecision4bName);

    // 4. Gemma 1/2/3 (including v1 embeddinggemma-300m / gemma-embedding) must NOT receive Apache-2.0
    // unless the binary GGUF header itself explicitly carries Apache-2.0 or MIT metadata (caller override rejected)
    const mentionsGemmaFamily =
      /(?<![a-z0-9])gemma(?=$|[^a-z0-9])/i.test(negativeBlobLower) ||
      /embedding[-_\s]?gemma/i.test(negativeBlobLower) ||
      /gemma[-_\s]?embedding/i.test(negativeBlobLower);
    const isLegacyGemma = !isGemma4OrEmbed2 && (isExplicitLegacyGemma || mentionsGemmaFamily);

    if (isLegacyGemma) {
      if (
        header === undefined ||
        !hasHeaderPermissiveLicense ||
        !headerLicEval.isApacheOrMit ||
        headerLicEval.resolvedLicense === undefined
      ) {
        if (allowNonOsi) {
          return {
            trusted: true,
            status: 'PROVENANCE_TRUSTED',
            reasonCode: 'OK_NON_OSI_LICENSE_OVERRIDE',
            reason:
              'Allowed non-PRC Gemma 1/2/3 under explicit --allow-non-osi-license override (Gemma Terms of Use; non-OSI attestation recorded).',
            resolvedLicense: nonOsiDetectedLicense ?? 'NON_OSI_GEMMA_TERMS',
            attestation: 'non_osi_license_override',
            ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
            ...(displayArch !== undefined ? { architecture: displayArch } : {}),
            gateJAllowlisted: false,
            prcFlagged: false,
          };
        }
        return reject(
          'ERR_LEGACY_NON_APACHE_GEMMA',
          'Model rejected: Gemma 1/2/3 uses Gemma Terms of Use by default and requires explicit Apache-2.0 or MIT metadata inside the GGUF header (caller license override is not accepted; pass --allow-non-osi-license to opt in explicitly).',
          false,
          displayArch,
        );
      }
      return {
        trusted: true,
        status: 'PROVENANCE_TRUSTED',
        reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
        reason: `Verified explicit ${headerLicEval.resolvedLicense} GGUF header metadata on Gemma family.`,
        resolvedLicense: headerLicEval.resolvedLicense,
        attestation: 'verified_gate_j',
        ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
        ...(displayArch !== undefined ? { architecture: displayArch } : {}),
        gateJAllowlisted: true,
        prcFlagged: false,
      };
    }

    // 5. Legacy Ministral-*-2410 and Codestral must NOT receive Apache-2.0; check BEFORE Ministral 3 allowlist
    const isLegacyMistralNonApache =
      /(?<![a-z0-9])ministral[^\s]*2410(?=$|[^a-z0-9])/i.test(negativeBlobLower) ||
      /(?<![a-z0-9])codestral(?=$|[^a-z0-9])/i.test(negativeBlobLower);

    if (isLegacyMistralNonApache) {
      return reject(
        'ERR_LEGACY_NON_APACHE_MISTRAL',
        'Model rejected: legacy Ministral-2410 and Codestral releases are MRL/MNPL (non-commercial / non-production), failing Gate J.',
        false,
        displayArch,
      );
    }

    // Strictly require explicit ministral-3 / ministral3 identifier (unqualified ministral:8b/latest is ambiguous with MRL 2410)
    const isMinistral3 =
      positiveArchLower === 'ministral3' ||
      positiveArchLower === 'ministral-3' ||
      /(?<![a-z0-9])ministral[-_\s]?3(?=$|[^a-z0-9])/i.test(positiveBlobLower);

    // 5b. LiquidAI / LFM2 weights are restricted under custom LFM Open License v1.0
    if (/(?<![a-z0-9])lfm[-_\s]?2(?=$|[^a-z0-9])|(?<![a-z0-9])liquid[-_\s]?ai(?=$|[^a-z0-9])/i.test(`${negativeBlobLower} ${allLineageFields}`)) {
      if (allowNonOsi) {
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_NON_OSI_LICENSE_OVERRIDE',
          reason:
            'Allowed non-PRC LiquidAI/LFM2 under explicit --allow-non-osi-license override (LFM Open License v1.0; non-OSI attestation recorded).',
          resolvedLicense: nonOsiDetectedLicense ?? 'NON_OSI_LFM_OPEN_LICENSE',
          attestation: 'non_osi_license_override',
          ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: false,
          prcFlagged: false,
        };
      }
      return reject(
        'ERR_LICENSE_FORBIDDEN',
        'Model rejected: LiquidAI/LFM2 weights are governed by custom LFM Open License v1.0, failing Gate J.',
        false,
        displayArch,
      );
    }

    // 5c. mDeBERTa-v3 encoder-only weights are explicitly excluded from J-Decision provenance
    if (/(?<![a-z0-9])mdeberta[-_\s]?v?3(?=$|[^a-z0-9])/i.test(`${negativeBlobLower} ${allLineageFields}`)) {
      return reject(
        'ERR_LICENSE_FORBIDDEN',
        'Model rejected: mDeBERTa-v3 weights are excluded from J-Decision provenance.',
        false,
        displayArch,
      );
    }

    const familyAttestation: ProvenanceAttestation =
      header !== undefined ? 'verified_gate_j' : 'string_only_allowlist';

    // 6. Known OSI-permissive non-PRC families (only when no explicit non-OSI license metadata is present)
    if (nonOsiDetectedLicense === undefined) {
      if (
        positiveArchLower === 'k2-horizon' ||
        positiveArchLower === 'k2-horizon-moe' ||
        /(?<![a-z0-9])jais[-_\s]?3(?=$|[^a-z0-9])|(?<![a-z0-9])k2[-_\s]?horizon(?=$|[^a-z0-9])/i.test(positiveBlobLower)
      ) {
        const resolvedModelId = resolveJais3ModelId(parameterCount, positiveBlobLower, positiveArchLower);
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified IFM/Jais-3 (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      if (isGemma4OrEmbed2) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId =
          preferredModelId ??
          (positiveArchLower.includes('embedding') || positiveBlobLower.includes('embedding')
            ? 'google/embeddinggemma-2'
            : 'google/gemma-4');
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified ${resolvedModelId} under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      if (isMinistral3) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'mistralai/Ministral-3';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified ${resolvedModelId} under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      // Verified non-PRC OSI Mistral Apache-2.0 staples (Mistral-7B v0.1..v0.3, Mistral-Small-24B / 3.1 / 3.2, Mistral-Nemo)
      if (
        /(?<![a-z0-9])(?:mistralai\/)?mistral[-_\s:]?7b(?=$|[^a-z0-9])/i.test(positiveBlobLower) ||
        /(?<![a-z0-9])(?:mistralai\/)?mistral[-_\s]?small(?:[-_\s]?3(?:\.[12])?)?[-_\s:]?24b(?=$|[^a-z0-9])/i.test(
          positiveBlobLower,
        ) ||
        /(?<![a-z0-9])(?:mistralai\/)?mistral[-_\s]?nemo(?=$|[^a-z0-9])/i.test(positiveBlobLower)
      ) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'mistralai/Mistral-7B-Instruct-v0.3';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified Mistral OSI release (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      // Microsoft Phi-4 family (MIT)
      if (/(?<![a-z0-9])(?:microsoft\/)?phi[-_\s]?4(?=$|[^a-z0-9])/i.test(positiveBlobLower)) {
        const resolvedLicense = effectiveGateJ ?? 'MIT';
        const resolvedModelId = preferredModelId ?? 'microsoft/Phi-4';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified Microsoft Phi-4 (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      // AllenAI OLMo-2 family (Apache-2.0)
      if (/(?<![a-z0-9])(?:allenai\/)?olmo[-_\s]?2(?=$|[^a-z0-9])/i.test(positiveBlobLower)) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'allenai/OLMo-2';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified AllenAI OLMo-2 (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      // SDAIA / HUMAIN ALLaM family (Apache-2.0)
      if (
        /(?<![a-z0-9])(?:(?:allam-ai|humain-ai|sdaia)\/)?allam(?:[-_\s]?(?:7b|13b|34b|instruct|thinking|2))?(?=$|[^a-z0-9])/i.test(
          positiveBlobLower,
        )
      ) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'ALLaM-AI/ALLaM-7B-Instruct-preview';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified SDAIA/HUMAIN ALLaM (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      if (
        positiveArchLower === 'granite' ||
        positiveArchLower === 'granitehybrid' ||
        positiveArchLower === 'granite-4' ||
        /(?<![a-z0-9])(?:ibm[-_\s]?granite\/)?granite[-_\s]?embedding(?=$|[^a-z0-9])/i.test(positiveBlobLower) ||
        /(?<![a-z0-9])granite[-_\s]?4(?:\.\d)?(?=$|[^a-z0-9])|(?<![a-z0-9])ibm-granite(?=$|[^a-z0-9])/i.test(positiveBlobLower)
      ) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const isGraniteEmbedding = /(?<![a-z0-9])(?:ibm[-_\s]?granite\/)?granite[-_\s]?embedding(?=$|[^a-z0-9])/i.test(
          positiveBlobLower,
        );
        const resolvedModelId =
          preferredModelId ??
          (isGraniteEmbedding ? 'ibm-granite/granite-embedding' : 'ibm-granite/granite-4.0');
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: isGraniteEmbedding
            ? `Verified IBM Granite Embedding (${resolvedModelId}) under ${resolvedLicense}.`
            : `Verified IBM Granite 4.0 (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      if (
        /(?<![a-z0-9])(?:nomic-ai\/)?nomic[-_\s]?embed[-_\s]?text(?:[-_\s]?v(?:1(?:\.5)?|2(?:[-_\s]?moe)?))?(?=$|[^a-z0-9])/i.test(
          positiveBlobLower,
        )
      ) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'nomic-ai/nomic-embed-text-v1.5';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified Nomic Embed (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      if (/(?<![a-z0-9])(?:snowflake\/)?snowflake[-_\s]?arctic[-_\s]?embed/i.test(positiveBlobLower)) {
        const resolvedLicense = effectiveGateJ ?? 'Apache-2.0';
        const resolvedModelId = preferredModelId ?? 'Snowflake/snowflake-arctic-embed-m-v2.0';
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified Snowflake Arctic Embed (${resolvedModelId}) under ${resolvedLicense}.`,
          resolvedModelId,
          resolvedLicense,
          attestation: familyAttestation,
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }

      // 7. Unknown architecture with explicit Gate J license
      if (effectiveGateJ !== undefined) {
        return {
          trusted: true,
          status: 'PROVENANCE_TRUSTED',
          reasonCode: 'OK_VERIFIED_APACHE_OR_PERMISSIVE',
          reason: `Verified explicit Gate J permissive license "${effectiveGateJ}".`,
          resolvedLicense: effectiveGateJ,
          attestation: hasHeaderPermissiveLicense ? 'verified_gate_j' : 'self_attested_spdx',
          ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
          ...(displayArch !== undefined ? { architecture: displayArch } : {}),
          gateJAllowlisted: true,
          prcFlagged: false,
        };
      }
    }

    // 7b. Opt-in non-OSI community-licensed non-PRC models (e.g. Meta Llama-3.1/3.2/3.3/4)
    const isKnownNonOsiCommunityFamily =
      /(?<![a-z0-9])(?:meta[-_\s]?llama(?:\/|$|[^a-z0-9])|llama[-_\s]?(?:2|3(?:\.[123])?|4)(?=$|[^a-z0-9]))/i.test(
        positiveBlobLower,
      );
    if (allowNonOsi && (nonOsiDetectedLicense !== undefined || isKnownNonOsiCommunityFamily)) {
      const resolvedLicense = nonOsiDetectedLicense ?? 'NON_OSI_LLAMA_COMMUNITY_LICENSE';
      return {
        trusted: true,
        status: 'PROVENANCE_TRUSTED',
        reasonCode: 'OK_NON_OSI_LICENSE_OVERRIDE',
        reason: `Allowed non-PRC community-licensed model under explicit --allow-non-osi-license override (${resolvedLicense}; non_osi_license_override attestation recorded).`,
        resolvedLicense,
        attestation: 'non_osi_license_override',
        ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
        ...(displayArch !== undefined ? { architecture: displayArch } : {}),
        gateJAllowlisted: false,
        prcFlagged: false,
      };
    }

    // 8. Unlicensed non-PRC, non-forbidden local model (Wall #9 explicit override only)
    if (options.allowUnverifiedLocal === true) {
      return {
        trusted: true,
        status: 'PROVENANCE_TRUSTED',
        reasonCode: 'OK_UNVERIFIED_LOCAL_OVERRIDE',
        reason: 'Allowed unverified local model lacking Gate J license metadata (non-PRC, non-forbidden).',
        resolvedLicense: 'UNVERIFIED_LOCAL',
        attestation: 'unverified_local_override',
        ...(preferredModelId !== undefined ? { resolvedModelId: preferredModelId } : {}),
        ...(displayArch !== undefined ? { architecture: displayArch } : {}),
        gateJAllowlisted: false,
        prcFlagged: false,
      };
    }

    return reject(
      'ERR_UNKNOWN_UNLICENSED_MODEL',
      'Model rejected: missing verified Gate J permissive license metadata. Remediation: pass --model-license <SPDX> (e.g. Apache-2.0 or MIT) for OSI-permissive weights, --allow-non-osi-license for non-PRC community-licensed models (e.g. Meta Llama-3.1/3.3), or --allow-unverified-local for custom local weights lacking metadata.',
      false,
      displayArch,
    );
  } catch (err) {
    if (err instanceof ExcessiveProvenanceEncodingError) {
      return reject(
        'ERR_PRC_LINEAGE_BLOCKED',
        `Model rejected: ${err.message}`,
        true,
        displayArch,
      );
    }
    throw err;
  }
}

/**
 * Reads GGUF header bytes from disk and verifies Gate J & non-PRC provenance.
 */
export async function verifyModelFileProvenance(
  filePath: string,
  options: VerifyProvenanceOptions = {},
): Promise<ModelProvenanceReport> {
  const header = await inspectGgufHeaderFile(filePath);
  return verifyModelProvenance(
    {
      header,
      fileName: filePath.split(/[/\\]/).pop() ?? filePath,
    },
    options,
  );
}
