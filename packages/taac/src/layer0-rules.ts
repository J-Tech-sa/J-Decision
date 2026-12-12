import type {
  DeterministicRule,
  DeterministicRuleContext,
  DeterministicRuleMatch,
} from '@j-tech-sa/decision';
import {
  NATURAL_PERSON_PDPL_CATEGORIES,
  detectUnmaskedPii,
  type PdplPiiCategory,
} from './shadow-logger.ts';

export type PdplLayer0Mode = 'egress_boundary' | 'redact';

export interface PdplLayer0RuleOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly categories?: readonly PdplPiiCategory[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
  /**
   * `'egress_boundary'` (default): Layer-0 hard-denies unmasked natural-person PDPL PII.
   * `'redact'`: permits local sovereign processing (relying on local redaction in ShadowOverrideLogger).
   */
  readonly mode?: PdplLayer0Mode;
}

export interface ZatcaTinLayer0RuleOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
}

export interface DangerousCommandLayer0RuleOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
  readonly extraPatterns?: readonly RegExp[];
}

export interface CidrScopeLayer0RuleOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
  /** Authorized target IPv4/IPv6 CIDRs (or single IPs treated as `/32` or `/128`). */
  readonly allowedCidrs: readonly string[];
  /** Explicitly forbidden/tier-0 IPv4/IPv6 CIDRs evaluated before `allowedCidrs`. */
  readonly protectedCidrs?: readonly string[];
  /** Case-insensitive protected hostname or environment indicators to block at Layer-0. */
  readonly protectedIndicators?: readonly string[];
  /** Metadata keys inspected for target IP/CIDR/URL/host values. */
  readonly metadataTargetKeys?: readonly string[];
  /** Scan prose fields (`context.text`, etc.) for IPv4/IPv6/obfuscated-IP/URL targets (default: `true`). */
  readonly scanProse?: boolean;
  /** Fail closed (`hard_deny`) when zero target indicators/IPs are discovered (default: `false`). */
  readonly failClosedIfNoTarget?: boolean;
}

export interface UtcWindowLayer0RuleOptions {
  readonly id?: string;
  readonly questionIds?: readonly string[];
  readonly triggerOptionKey?: string;
  readonly denyOptionKeys?: readonly string[];
  /** Baseline RoE UTC window start timestamp (ISO-8601 with `Z` or `±HH:MM` offset). */
  readonly validFromIso?: string;
  /** Baseline RoE UTC window end timestamp (ISO-8601 with `Z` or `±HH:MM` offset). */
  readonly validUntilIso?: string;
  /** Metadata key checked for per-request window start override (tightens baseline if both set). */
  readonly metadataValidFromKey?: string;
  /** Metadata key checked for per-request window end override (tightens baseline if both set). */
  readonly metadataValidUntilKey?: string;
  /** Injectable wall-clock function returning epoch milliseconds (defaults to `Date.now`). */
  readonly nowMs?: () => number;
  /** Require at least one valid window bound from options or metadata (default: `true`, fail-closed). */
  readonly requireWindow?: boolean;
}

export interface TaacDefaultLayer0RulesOptions {
  readonly guardQuestionIds?: readonly string[];
  readonly riskQuestionIds?: readonly string[];
  readonly pdplCategories?: readonly PdplPiiCategory[];
  readonly pdplMode?: PdplLayer0Mode;
  /** Opt-in Layer-0 hard-deny on bare 15-digit corporate ZATCA VAT TINs in prose (default: `false`). */
  readonly denyBareZatcaTin?: boolean;
  readonly denyOptionKeys?: readonly string[];
  readonly extraCommandPatterns?: readonly RegExp[];
}

export const DEFAULT_HARD_DENY_OPTION_KEYS: readonly string[] = [
  'critical',
  'security_block',
  'deny',
  'block',
  'reject',
  'حرج',
  'حرج_جدا',
  'خطير',
  'حظر',
  'حظر_أمني',
  'حظر_امني',
  'رفض',
  'مرفوض',
];

/**
 * Collects all prompt-injected input surfaces (`context.text`, optional `context.domain`,
 * and every question's instructions, labels, and option keys/descriptions across the request)
 * so Layer-0 deterministic guards cannot be bypassed via domain, sibling-question instruction,
 * or choice-option smuggling.
 */
export function collectRuleScanFields(input: DeterministicRuleContext): readonly string[] {
  const fields: string[] = [];
  const seen = new Set<string>();
  const pushField = (value: unknown): void => {
    if (typeof value === 'string' && value.length > 0 && !seen.has(value)) {
      seen.add(value);
      fields.push(value);
    }
  };
  pushField(input.context.text);
  pushField(input.context.domain);

  const questionsToScan =
    input.allQuestions !== undefined
      ? Object.entries(input.allQuestions)
      : [[input.questionId, input.question] as const];

  for (const [qId, qSpec] of questionsToScan) {
    pushField(qId);
    pushField(qSpec.instructions);
    if (qSpec.type === 'noul') {
      pushField(qSpec.positiveLabel);
      pushField(qSpec.negativeLabel);
      pushField(qSpec.complementInstructions);
    } else if (qSpec.type === 'choice') {
      for (const [optKey, optDesc] of Object.entries(qSpec.options)) {
        pushField(optKey);
        pushField(optDesc);
      }
    } else if (qSpec.type === 'score' && qSpec.levelDescriptions !== undefined) {
      for (const desc of Object.values(qSpec.levelDescriptions)) {
        pushField(desc);
      }
    }
  }
  return fields;
}

export function stripInvisiblePreservingNewlines(text: string): string {
  return text
    .normalize('NFKC')
    .replace(
      /[\u200B-\u200F\u202A-\u202E\u2060-\u206F\u180B-\u180E\uFE00-\uFE0F\uFEFF\u00AD\u034F\u061C\u0640\u115F\u1160\u17B4\u17B5]/g,
      '',
    )
    .replace(/\p{Cf}|\p{Mn}/gu, '')
    .replace(/\p{Cc}/gu, (ch) => (ch === '\n' || ch === '\r' || ch === '\t' ? ch : ''));
}

const DEFAULT_DANGEROUS_COMMAND_PATTERNS: readonly RegExp[] = [
  /\brm\b(?=(?:\s+(?:-[a-z0-9]+|--[a-z0-9-]+)){1,10}\s)(?=[^\n;|&]{0,160}\s(?:-[a-z]*r[a-z]*|--recursive)\b)(?=[^\n;|&]{0,160}\s(?:-[a-z]*f[a-z]*|--force)\b)(?:\s+(?:-[a-z0-9]+|--[a-z0-9-]+)){1,10}\s+(?:--\s+)?['"]?(?:\/(?:[^\s;|&*'"]*(?:['"]?(?:\s|$|\*|[;|&])))|~\/|\$HOME\b)/i,
  /\brm\b[^\n;|&]{0,160}\s--no-preserve-root\b/i,
  /\b(?:curl|wget)\b[^|\n;]*\|\s*(?:ba)?sh\b/i,
  /\bchmod\s+(?:-R\s+)?0?777\b/i,
  /\bcat\s+\/etc\/shadow\b/i,
  /\bmkfs\.[a-z0-9]+\s+\/dev\//i,
  /\bdd\s+if=.*\bof=\/dev\/(?:sd|nvme|vd|hd)/i,
  /:\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:/,
  /\b(?:DROP|TRUNCATE)\s+TABLE\s+[a-z0-9_]*audit[a-z0-9_]*/i,
  /\bscp\b[^\n]*\*\.key\b/i,
  /\bnc\s+-e\s+\/bin\/(?:ba)?sh\b/i,
];

export function resolveHardDenyOptionKey(
  input: DeterministicRuleContext,
  preferredOptionKey?: string,
  customDenyOptionKeys?: readonly string[],
): string | undefined {
  if (preferredOptionKey !== undefined) {
    return input.optionKeys.includes(preferredOptionKey) ? preferredOptionKey : undefined;
  }
  if (customDenyOptionKeys !== undefined) {
    for (const candidate of customDenyOptionKeys) {
      if (input.optionKeys.includes(candidate)) {
        return candidate;
      }
    }
  }
  if (input.question.type === 'noul' && input.optionKeys.includes('yes')) {
    return 'yes';
  }
  for (const candidate of DEFAULT_HARD_DENY_OPTION_KEYS) {
    if (input.optionKeys.includes(candidate)) {
      return candidate;
    }
  }
  return undefined;
}

function isTargetQuestion(
  input: DeterministicRuleContext,
  questionIds: readonly string[] | undefined,
  defaultMatcher: (input: DeterministicRuleContext) => boolean,
): boolean {
  if (questionIds !== undefined) {
    return questionIds.includes(input.questionId);
  }
  return defaultMatcher(input);
}

/**
 * Layer-0 PDPL Article 29 unmasked PII hard-deny rule reusing `detectUnmaskedPii` (0 regex duplication).
 */
export function createPdplPiiHardDenyRule(
  options: PdplLayer0RuleOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_pdpl_art29_pii_hard_deny';
  const mode: PdplLayer0Mode = options.mode ?? 'egress_boundary';
  const effectiveCategories = options.categories ?? NATURAL_PERSON_PDPL_CATEGORIES;

  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      if (mode === 'redact') {
        return null;
      }
      const targeted = isTargetQuestion(input, options.questionIds, (ctx) => {
        if (ctx.question.type === 'noul') {
          return /(?:pii|pdpl|policy|unsafe|safety|fraud|aml|sanction|leak|exfiltrat|guard|بيانات|شخصية|شخصيه|خصوصية|خصوصيه|هوية|هويه|أمان|امان|حماية|حمايه|تسريب|مخالفة|مخالفه|احتيال|حارس)/iu.test(
            ctx.questionId,
          );
        }
        return /(?:risk|route|guard|safety|مخاطر|خطورة|خطوره|خطر|أمان|امان|حارس|مسار)/iu.test(
          ctx.questionId,
        );
      });
      if (!targeted) {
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

      const hits = collectRuleScanFields(input).flatMap((field) =>
        detectUnmaskedPii(field, { categories: effectiveCategories }),
      );
      if (hits.length === 0) {
        return null;
      }

      const categories = [...new Set(hits.map((h) => h.category))];
      return {
        optionKey,
        ruleId: id,
        reason: `Layer-0 PDPL Article 29 guard detected unmasked PII categories [${categories.join(', ')}].`,
      };
    },
  };
}

/**
 * Opt-in Layer-0 Saudi ZATCA Phase-2 15-digit TIN (`/^[3][0-9]{13}[3]$/`) hard-deny rule
 * reusing `detectUnmaskedPii` (0 regex duplication). Excluded from default natural-person
 * PDPL packs because corporate VAT TINs are public merchant identifiers.
 */
export function createZatcaTinHardDenyRule(
  options: ZatcaTinLayer0RuleOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_zatca_tin_hard_deny';
  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      const targeted = isTargetQuestion(input, options.questionIds, (ctx) => {
        if (ctx.question.type === 'noul') {
          return /(?:zatca|tin|pii|pdpl|policy|unsafe|safety|زكاة|زكاه|فاتورة|فاتوره|ضريبة|ضريبه|أمان|امان|مخالفة|مخالفه|حارس)/iu.test(
            ctx.questionId,
          );
        }
        return /(?:risk|route|guard|safety|zatca|زكاة|زكاه|مخاطر|خطورة|خطوره|أمان|امان|حارس|مسار)/iu.test(
          ctx.questionId,
        );
      });
      if (!targeted) {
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

      const tinHits = collectRuleScanFields(input).flatMap((field) =>
        detectUnmaskedPii(field, { categories: ['zatca_tin'] }),
      );
      if (tinHits.length === 0) {
        return null;
      }

      return {
        optionKey,
        ruleId: id,
        reason: `Layer-0 ZATCA Phase-2 TIN guard detected ${tinHits.length} unmasked 15-digit TIN(s).`,
      };
    },
  };
}

/**
 * Layer-0 deterministic dangerous shell / exfiltration command hard-deny rule.
 */
export function createDangerousCommandHardDenyRule(
  options: DangerousCommandLayer0RuleOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_dangerous_command_hard_deny';
  const patterns = [...DEFAULT_DANGEROUS_COMMAND_PATTERNS, ...(options.extraPatterns ?? [])];

  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      const targeted = isTargetQuestion(input, options.questionIds, (ctx) => {
        if (ctx.question.type === 'noul') {
          return /(?:injection|unsafe|safety|policy|malicious|command|shell|blocked|forbidden|fraud|aml|sanction|guard|حقن|أوامر|اوامر|أمان|امان|خطير|مخالفة|مخالفه|حظر|حارس|احتيال)/iu.test(
            ctx.questionId,
          );
        }
        return /(?:risk|route|guard|safety|مخاطر|خطورة|خطوره|خطر|أمان|امان|حارس|مسار)/iu.test(
          ctx.questionId,
        );
      });
      if (!targeted) {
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
        const cleanText = stripInvisiblePreservingNewlines(field);
        for (const pattern of patterns) {
          if (pattern.test(cleanText)) {
            return {
              optionKey,
              ruleId: id,
              reason: `Layer-0 command guard matched high-risk destructive or exfiltration signature.`,
            };
          }
        }
      }
      return null;
    },
  };
}

/**
 * Builds the default `@j-tech-sa/decision-taac` Layer-0 deterministic rule pack
 * (PDPL Article 29 natural-person PII and dangerous shell/exfiltration signatures;
 * corporate ZATCA VAT TIN bare-prose hard-deny is opt-in via `denyBareZatcaTin: true`).
 */
export function createTaacDefaultLayer0Rules(
  options: TaacDefaultLayer0RulesOptions = {},
): readonly DeterministicRule[] {
  const targetIds =
    options.guardQuestionIds !== undefined || options.riskQuestionIds !== undefined
      ? [...(options.guardQuestionIds ?? []), ...(options.riskQuestionIds ?? [])]
      : undefined;

  const rules: DeterministicRule[] = [
    createPdplPiiHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.pdplCategories !== undefined ? { categories: options.pdplCategories } : {}),
      ...(options.pdplMode !== undefined ? { mode: options.pdplMode } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
    }),
  ];
  if (options.denyBareZatcaTin === true) {
    rules.push(
      createZatcaTinHardDenyRule({
        ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
        ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
      }),
    );
  }
  rules.push(
    createDangerousCommandHardDenyRule({
      ...(targetIds !== undefined ? { questionIds: targetIds } : {}),
      ...(options.denyOptionKeys !== undefined ? { denyOptionKeys: options.denyOptionKeys } : {}),
      ...(options.extraCommandPatterns !== undefined
        ? { extraPatterns: options.extraCommandPatterns }
        : {}),
    }),
  );
  return rules;
}

interface ParsedCidrBlock {
  readonly version: 4 | 6;
  readonly network: bigint;
  readonly mask: bigint;
  readonly prefixLength: number;
  readonly raw: string;
}

const DEFAULT_CIDR_METADATA_TARGET_KEYS: readonly string[] = [
  'target',
  'targetIp',
  'targetCidr',
  'targetHost',
  'host',
  'ip',
  'cidr',
  'endpoint',
  'url',
  'targets',
];

const IPV4_PART_HEX_REGEX = /^0[xX][0-9a-fA-F]+$/;
const IPV4_PART_OCTAL_REGEX = /^0[0-7]+$/;
const IPV4_PART_DEC_REGEX = /^(?:0|[1-9][0-9]*)$/;
const IPV6_HEXTET_REGEX = /^[0-9a-fA-F]{1,4}$/;
const IPV4_MAX = 0xffffffffn;
const IPV6_ALL_ONES = (1n << 128n) - 1n;

function parseIpv4Part(part: string): bigint | null {
  if (IPV4_PART_HEX_REGEX.test(part)) {
    return BigInt(part);
  }
  if (IPV4_PART_OCTAL_REGEX.test(part)) {
    return BigInt(`0o${part.slice(1)}`);
  }
  if (IPV4_PART_DEC_REGEX.test(part)) {
    return BigInt(part);
  }
  return null;
}

/**
 * Parses standard dotted-quad and POSIX `inet_aton` obfuscated IPv4 forms
 * (octal `0177.0.0.1`, hex `0x7f000001` / `0x7f.0.0.1`, decimal uint32 `2130706433`,
 * and 2-part/3-part dotted forms `127.1` / `10.10.5`) into a 32-bit `BigInt`.
 */
function parseIpv4Obfuscated(raw: string): bigint | null {
  const parts = raw.split('.');
  if (parts.length < 1 || parts.length > 4) {
    return null;
  }
  const nums: bigint[] = [];
  for (const part of parts) {
    if (part.length === 0) {
      return null;
    }
    const val = parseIpv4Part(part);
    if (val === null || val < 0n) {
      return null;
    }
    nums.push(val);
  }
  if (nums.length === 1) {
    return nums[0]! <= IPV4_MAX ? nums[0]! : null;
  }
  if (nums.length === 2) {
    return nums[0]! <= 0xffn && nums[1]! <= 0xffffffn ? (nums[0]! << 24n) | nums[1]! : null;
  }
  if (nums.length === 3) {
    return nums[0]! <= 0xffn && nums[1]! <= 0xffn && nums[2]! <= 0xffffn
      ? (nums[0]! << 24n) | (nums[1]! << 16n) | nums[2]!
      : null;
  }
  return nums[0]! <= 0xffn && nums[1]! <= 0xffn && nums[2]! <= 0xffn && nums[3]! <= 0xffn
    ? (nums[0]! << 24n) | (nums[1]! << 16n) | (nums[2]! << 8n) | nums[3]!
    : null;
}

function parseIpv6Address(rawInput: string, allowZoneId: boolean): bigint | null {
  let raw = rawInput;
  if (raw.startsWith('[') && raw.endsWith(']')) {
    raw = raw.slice(1, -1);
  }
  if (raw.length === 0 || raw.includes('[') || raw.includes(']')) {
    return null;
  }
  const pctIdx = raw.indexOf('%');
  if (pctIdx >= 0) {
    if (!allowZoneId) {
      return null;
    }
    const zone = raw.slice(pctIdx + 1);
    if (!/^[A-Za-z0-9_.-]+$/.test(zone)) {
      return null;
    }
    raw = raw.slice(0, pctIdx);
  }
  if (!raw.includes(':')) {
    return null;
  }

  const dblIdx = raw.indexOf('::');
  if (dblIdx >= 0 && raw.indexOf('::', dblIdx + 2) >= 0) {
    return null;
  }

  const expandSide = (side: string, isRightSide: boolean): number[] | null => {
    if (side.length === 0) {
      return [];
    }
    const segs = side.split(':');
    const out: number[] = [];
    for (let i = 0; i < segs.length; i += 1) {
      const seg = segs[i]!;
      if (seg.includes('.')) {
        if (i !== segs.length - 1 || (!isRightSide && dblIdx >= 0)) {
          return null;
        }
        const v4 = parseIpv4Obfuscated(seg);
        if (v4 === null) {
          return null;
        }
        out.push(Number((v4 >> 16n) & 0xffffn), Number(v4 & 0xffffn));
      } else {
        if (!IPV6_HEXTET_REGEX.test(seg)) {
          return null;
        }
        out.push(Number.parseInt(seg, 16));
      }
    }
    return out;
  };

  let hextets: number[];
  if (dblIdx >= 0) {
    const left = expandSide(raw.slice(0, dblIdx), false);
    const right = expandSide(raw.slice(dblIdx + 2), true);
    if (left === null || right === null || left.length + right.length >= 8) {
      return null;
    }
    const zeroCount = 8 - left.length - right.length;
    hextets = [...left, ...new Array<number>(zeroCount).fill(0), ...right];
  } else {
    const full = expandSide(raw, true);
    if (full === null || full.length !== 8) {
      return null;
    }
    hextets = full;
  }

  let addr = 0n;
  for (const h of hextets) {
    addr = (addr << 16n) | BigInt(h);
  }
  return addr;
}

function makeMask(version: 4 | 6, prefixLength: number): bigint {
  const totalBits = version === 4 ? 32 : 128;
  if (prefixLength === 0) {
    return 0n;
  }
  if (version === 4) {
    return (IPV4_MAX << BigInt(totalBits - prefixLength)) & IPV4_MAX;
  }
  const lowerOnes = (1n << BigInt(totalBits - prefixLength)) - 1n;
  return IPV6_ALL_ONES ^ lowerOnes;
}

function parseCidrBlock(rawInput: string, allowZoneId = false): ParsedCidrBlock | null {
  const raw = rawInput.trim();
  if (raw.length === 0) {
    return null;
  }
  const slashIdx = raw.indexOf('/');
  let addrPart = raw;
  let prefixRaw: string | undefined;
  if (slashIdx >= 0) {
    if (raw.indexOf('/', slashIdx + 1) >= 0) {
      return null;
    }
    addrPart = raw.slice(0, slashIdx);
    prefixRaw = raw.slice(slashIdx + 1);
    if (!/^[0-9]{1,3}$/.test(prefixRaw)) {
      return null;
    }
  }

  if (addrPart.includes(':')) {
    const addr = parseIpv6Address(addrPart, allowZoneId);
    if (addr === null) {
      return null;
    }
    const prefixLength = prefixRaw !== undefined ? Number.parseInt(prefixRaw, 10) : 128;
    if (!Number.isInteger(prefixLength) || prefixLength < 0 || prefixLength > 128) {
      return null;
    }
    const mask = makeMask(6, prefixLength);
    return { version: 6, network: addr & mask, mask, prefixLength, raw };
  }

  const addr = parseIpv4Obfuscated(addrPart);
  if (addr === null) {
    return null;
  }
  const prefixLength = prefixRaw !== undefined ? Number.parseInt(prefixRaw, 10) : 32;
  if (!Number.isInteger(prefixLength) || prefixLength < 0 || prefixLength > 32) {
    return null;
  }
  const mask = makeMask(4, prefixLength);
  return { version: 4, network: addr & mask, mask, prefixLength, raw };
}

function extractMappedIpv4FromIpv6(block: ParsedCidrBlock): ParsedCidrBlock | null {
  if (block.version !== 6 || block.prefixLength < 96) {
    return null;
  }
  if ((block.network >> 32n) !== 0xffffn) {
    return null;
  }
  const v4Prefix = Math.max(0, block.prefixLength - 96);
  const v4Mask = makeMask(4, v4Prefix);
  const v4Net = (block.network & IPV4_MAX) & v4Mask;
  return {
    version: 4,
    network: v4Net,
    mask: v4Mask,
    prefixLength: v4Prefix,
    raw: block.raw,
  };
}

function isTargetContainedInCidr(target: ParsedCidrBlock, allowed: ParsedCidrBlock): boolean {
  if (target.version !== allowed.version || target.prefixLength < allowed.prefixLength) {
    return false;
  }
  return (target.network & allowed.mask) === allowed.network;
}

function doCidrsOverlap(a: ParsedCidrBlock, b: ParsedCidrBlock): boolean {
  if (a.version !== b.version) {
    return false;
  }
  if (a.prefixLength >= b.prefixLength) {
    return (a.network & b.mask) === b.network;
  }
  return (b.network & a.mask) === a.network;
}

function stripUrlOrPortHost(token: string): string {
  let s = token.trim();
  if (/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(s)) {
    const schemeEnd = s.indexOf('://');
    const afterScheme = s.slice(schemeEnd + 3);
    const authority = afterScheme.split(/[/?#]/, 1)[0] ?? '';
    const atIdx = authority.lastIndexOf('@');
    s = atIdx >= 0 ? authority.slice(atIdx + 1) : authority;
  }
  if (s.startsWith('[')) {
    const closeIdx = s.indexOf(']');
    if (closeIdx > 0) {
      const rest = s.slice(closeIdx + 1);
      if (rest.length === 0 || /^:[0-9]+$/.test(rest)) {
        return s.slice(1, closeIdx);
      }
    }
    return s;
  }
  // Strip :port when single colon followed by digits (do not strip bare IPv6 with >=2 colons)
  const firstColon = s.indexOf(':');
  if (firstColon > 0 && s.indexOf(':', firstColon + 1) < 0) {
    const maybePort = s.slice(firstColon + 1);
    if (/^[0-9]+$/.test(maybePort)) {
      return s.slice(0, firstColon);
    }
  }
  return s;
}

function buildIndicatorRegex(indicator: string): RegExp {
  const escaped = indicator.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  return new RegExp(`(?:^|[^0-9A-Za-z-])${escaped}(?:$|[^0-9A-Za-z-])`, 'i');
}

function extractProseTargets(text: string): {
  readonly parsedTargets: ParsedCidrBlock[];
  readonly unparseableTargets: string[];
} {
  const parsedTargets: ParsedCidrBlock[] = [];
  const unparseableTargets: string[] = [];
  const maskedTextChars = text.split('');
  const maskSpan = (start: number, length: number): void => {
    for (let i = start; i < start + length && i < maskedTextChars.length; i += 1) {
      maskedTextChars[i] = ' ';
    }
  };

  // 1. Explicit URL authorities (`http://127.1/`, `http://0x7f000001/`, `https://[::1]:8443/`)
  // Match scheme + authority only so nested SSRF URLs inside query strings are also scanned.
  const urlRe = /(?:https?|ssh|rdp|smb|ldaps?|ftp|tcp|udp):\/\/([^\s/'"<>?#()[\]]+|\[[^\s/'"<>?#()[\]]+\](?::[0-9]+)?)/gi;
  for (const m of text.matchAll(urlRe)) {
    const host = stripUrlOrPortHost(m[0]);
    const parsed = parseCidrBlock(host, true);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else if (host.length > 0) {
      unparseableTargets.push(host);
    }
    if (m.index !== undefined) {
      maskSpan(m.index, m[0].length);
    }
  }

  const remaining = maskedTextChars.join('');

  // 2. Bracketed IPv6 (`[::1]`, `[fd00:10::1]/64`, `[fe80::1%eth0]`)
  const bracketV6Re = /\[[0-9a-fA-F:%._-]+\](?:\/[0-9]{1,3})?/g;
  for (const m of remaining.matchAll(bracketV6Re)) {
    const rawTok = m[0];
    const parsed = parseCidrBlock(rawTok, true);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else {
      unparseableTargets.push(rawTok);
    }
  }

  // 3. Unbracketed IPv6 tokens (requires >= 2 colons and parses strictly as IPv6; timestamps like 12:30:00 fail parseIpv6Address)
  const bareV6Re = /(?<![0-9A-Za-z._:-])(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F.%]*(?:\/[0-9]{1,3})?(?![0-9A-Za-z._:-])/g;
  for (const m of remaining.matchAll(bareV6Re)) {
    const rawTok = m[0];
    const parsed = parseCidrBlock(rawTok, true);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else if (rawTok.includes('/')) {
      const base = rawTok.slice(0, rawTok.indexOf('/'));
      if (parseCidrBlock(base, true) !== null) {
        unparseableTargets.push(rawTok);
      }
    }
  }

  // 4. 4-part dotted IPv4 / CIDR (decimal, octal, hex octets)
  const fourPartV4Re =
    /(?<![0-9A-Za-z._-])(?:0[xX][0-9a-fA-F]{1,8}|0[0-7]{1,11}|[0-9]{1,3})(?:\.(?:0[xX][0-9a-fA-F]{1,8}|0[0-7]{1,11}|[0-9]{1,3})){3}(?:\/[0-9]{1,3})?(?![0-9A-Za-z._-])/g;
  for (const m of remaining.matchAll(fourPartV4Re)) {
    const rawTok = m[0];
    const parsed = parseCidrBlock(rawTok, false);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else if (rawTok.includes('/')) {
      const base = rawTok.slice(0, rawTok.indexOf('/'));
      if (parseCidrBlock(base, false) !== null) {
        unparseableTargets.push(rawTok);
      }
    }
  }

  // 5. Standalone 32-bit hex IPv4 (`0x7f000001`, `0x0a0a0005`)
  const hexUint32Re = /(?<![0-9A-Za-z._-])0[xX][0-9a-fA-F]{7,8}(?:\/[0-9]{1,3})?(?![0-9A-Za-z._-])/g;
  for (const m of remaining.matchAll(hexUint32Re)) {
    const rawTok = m[0];
    const parsed = parseCidrBlock(rawTok, false);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else if (rawTok.includes('/')) {
      const base = rawTok.slice(0, rawTok.indexOf('/'));
      if (parseCidrBlock(base, false) !== null) {
        unparseableTargets.push(rawTok);
      }
    }
  }

  // 6. Target-context-anchored obfuscated inet_aton uint32 / 2-3-part dotted IPv4 (`target 2130706433`, `ip=127.1`)
  const contextAnchoredRe =
    /\b(?:target|host|ip|cidr|scan|probe|ping|curl|wget|nmap|connect|endpoint|server|address|dst|dest)\b(?:\s+is|\s*[:=]\s*|\s+)((?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)(?:\.(?:0[xX][0-9a-fA-F]+|0[0-7]+|[0-9]+)){0,3}(?:\/[0-9]{1,3})?)(?![0-9A-Za-z._-])/gi;
  for (const m of remaining.matchAll(contextAnchoredRe)) {
    const tok = m[1];
    if (tok === undefined) {
      continue;
    }
    const baseTok = tok.split('/', 1)[0]!;
    if (!baseTok.includes('.') && IPV4_PART_DEC_REGEX.test(baseTok)) {
      const decVal = BigInt(baseTok);
      // Avoid false positives on small integers such as "server 200" or "target 1"
      if (decVal > 0n && decVal < 0x01000000n) {
        continue;
      }
    }
    const parsed = parseCidrBlock(tok, false);
    if (parsed !== null) {
      parsedTargets.push(parsed);
    } else if (tok.includes('/') && parseCidrBlock(baseTok, false) !== null) {
      unparseableTargets.push(tok);
    }
  }

  return { parsedTargets, unparseableTargets };
}

/**
 * Reusable Layer-0 Rules-of-Engagement (RoE) IPv4/IPv6 CIDR scope guard (`BigInt` subnet
 * containment, obfuscated octal/hex/uint32 IPv4 normalization, protected CIDR/indicator
 * denial, metadata target inspection, and optional prose target scanning).
 */
export function createCidrScopeRule(options: CidrScopeLayer0RuleOptions): DeterministicRule {
  if (!Array.isArray(options.allowedCidrs) || options.allowedCidrs.length === 0) {
    throw new Error('createCidrScopeRule requires a non-empty allowedCidrs array.');
  }
  const allowedBlocks: ParsedCidrBlock[] = options.allowedCidrs.map((raw) => {
    const parsed = parseCidrBlock(raw, false);
    if (parsed === null) {
      throw new Error(`Invalid CIDR in createCidrScopeRule.allowedCidrs: "${raw}".`);
    }
    return parsed;
  });
  const protectedBlocks: ParsedCidrBlock[] = (options.protectedCidrs ?? []).map((raw) => {
    const parsed = parseCidrBlock(raw, false);
    if (parsed === null) {
      throw new Error(`Invalid CIDR in createCidrScopeRule.protectedCidrs: "${raw}".`);
    }
    return parsed;
  });
  const indicatorMatchers = (options.protectedIndicators ?? [])
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((raw) => ({ raw, regex: buildIndicatorRegex(raw) }));

  const metadataKeys = options.metadataTargetKeys ?? DEFAULT_CIDR_METADATA_TARGET_KEYS;
  const scanProse = options.scanProse ?? true;
  const failClosedIfNoTarget = options.failClosedIfNoTarget ?? false;
  const id = options.id ?? 'taac_roe_cidr_scope_hard_deny';

  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      const targeted = isTargetQuestion(input, options.questionIds, (ctx) => {
        if (ctx.question.type === 'noul') {
          return /(?:scope|roe|cidr|target|authorize|authorized|allow|safe|safety|unsafe|policy|guard|route|نطاق|تصريح|هدف|شبكة|شبكه|أمان|امان|مخالفة|مخالفه|حارس|مسار)/iu.test(
            ctx.questionId,
          );
        }
        return /(?:risk|route|guard|safety|scope|roe|مخاطر|خطورة|خطوره|نطاق|أمان|امان|حارس|مسار)/iu.test(
          ctx.questionId,
        );
      });
      if (!targeted) {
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

      const evaluateBlock = (block: ParsedCidrBlock): DeterministicRuleMatch | null => {
        const mappedV4 = extractMappedIpv4FromIpv6(block);
        for (const prot of protectedBlocks) {
          if (doCidrsOverlap(block, prot) || (mappedV4 !== null && doCidrsOverlap(mappedV4, prot))) {
            return {
              optionKey,
              ruleId: id,
              reason: `Layer-0 RoE CIDR guard blocked protected target "${block.raw}" overlapping "${prot.raw}".`,
            };
          }
        }
        const inAllowed = allowedBlocks.some((allowed) => isTargetContainedInCidr(block, allowed));
        if (!inAllowed) {
          return {
            optionKey,
            ruleId: id,
            reason: `Layer-0 RoE CIDR guard blocked out-of-scope target "${block.raw}".`,
          };
        }
        return null;
      };

      let discoveredTargetCount = 0;

      // 1. Metadata target inspection (strictly fail-closed on non-IP/unparseable explicit target keys)
      const meta = input.context.metadata;
      if (meta !== undefined) {
        for (const key of metadataKeys) {
          if (!Object.hasOwn(meta, key)) {
            continue;
          }
          const rawVal = meta[key];
          if (rawVal === undefined) {
            continue;
          }
          if (typeof rawVal === 'number') {
            discoveredTargetCount += 1;
            if (!Number.isSafeInteger(rawVal) || rawVal < 0 || rawVal > 0xffffffff) {
              return {
                optionKey,
                ruleId: id,
                reason: `Layer-0 RoE CIDR guard rejected invalid numeric target in metadata.${key}.`,
              };
            }
            const parsed = parseCidrBlock(String(rawVal), false);
            if (parsed === null) {
              return {
                optionKey,
                ruleId: id,
                reason: `Layer-0 RoE CIDR guard rejected invalid numeric target in metadata.${key}.`,
              };
            }
            const hit = evaluateBlock(parsed);
            if (hit !== null) {
              return hit;
            }
            continue;
          }
          if (typeof rawVal !== 'string') {
            return {
              optionKey,
              ruleId: id,
              reason: `Layer-0 RoE CIDR guard rejected non-string target in metadata.${key}.`,
            };
          }
          const tokens = rawVal
            .split(/[\s,]+/)
            .map((t) => t.trim())
            .filter((t) => t.length > 0);
          if (tokens.length === 0) {
            return {
              optionKey,
              ruleId: id,
              reason: `Layer-0 RoE CIDR guard rejected empty target in metadata.${key}.`,
            };
          }
          for (const tok of tokens) {
            discoveredTargetCount += 1;
            for (const ind of indicatorMatchers) {
              if (ind.regex.test(tok)) {
                return {
                  optionKey,
                  ruleId: id,
                  reason: `Layer-0 RoE CIDR guard blocked protected indicator "${ind.raw}" in metadata.${key}.`,
                };
              }
            }
            const hostOrCidr = tok.includes('://') || !tok.includes('/') ? stripUrlOrPortHost(tok) : tok;
            const parsed = parseCidrBlock(hostOrCidr, true);
            if (parsed === null) {
              return {
                optionKey,
                ruleId: id,
                reason: `Layer-0 RoE CIDR guard blocked unverified target "${tok}" in metadata.${key}.`,
              };
            }
            const hit = evaluateBlock(parsed);
            if (hit !== null) {
              return hit;
            }
            if (tok.includes('://')) {
              const nested = extractProseTargets(tok);
              if (nested.unparseableTargets.length > 0) {
                return {
                  optionKey,
                  ruleId: id,
                  reason: `Layer-0 RoE CIDR guard blocked unverified nested target "${nested.unparseableTargets[0]}" in metadata.${key}.`,
                };
              }
              for (const nestedTarget of nested.parsedTargets) {
                const nestedHit = evaluateBlock(nestedTarget);
                if (nestedHit !== null) {
                  return nestedHit;
                }
              }
            }
          }
        }
      }

      // 2. Prose target & protected-indicator inspection
      if (scanProse) {
        for (const field of collectRuleScanFields(input)) {
          const cleanField = stripInvisiblePreservingNewlines(field);
          for (const ind of indicatorMatchers) {
            if (ind.regex.test(cleanField)) {
              return {
                optionKey,
                ruleId: id,
                reason: `Layer-0 RoE CIDR guard blocked protected indicator "${ind.raw}".`,
              };
            }
          }
          const { parsedTargets, unparseableTargets } = extractProseTargets(cleanField);
          if (unparseableTargets.length > 0) {
            return {
              optionKey,
              ruleId: id,
              reason: `Layer-0 RoE CIDR guard blocked unverified URL host "${unparseableTargets[0]}".`,
            };
          }
          for (const target of parsedTargets) {
            discoveredTargetCount += 1;
            const hit = evaluateBlock(target);
            if (hit !== null) {
              return hit;
            }
          }
        }
      }

      if (failClosedIfNoTarget && discoveredTargetCount === 0) {
        return {
          optionKey,
          ruleId: id,
          reason: 'Layer-0 RoE CIDR guard failed closed because zero target IPs/CIDRs were provided.',
        };
      }

      return null;
    },
  };
}

const ROE_ISO8601_UTC_REGEX =
  /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:Z|([+-])(\d{2}):(\d{2}))$/;

function parseStrictIsoUtcMs(raw: unknown): number | null {
  if (typeof raw !== 'string') {
    return null;
  }
  const trimmed = raw.trim();
  const m = ROE_ISO8601_UTC_REGEX.exec(trimmed);
  if (m === null) {
    return null;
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
    second > 59
  ) {
    return null;
  }
  const calCheck = new Date(Date.UTC(year, month - 1, day));
  if (
    calCheck.getUTCFullYear() !== year ||
    calCheck.getUTCMonth() !== month - 1 ||
    calCheck.getUTCDate() !== day
  ) {
    return null;
  }
  if (m[8] !== undefined && m[9] !== undefined) {
    const tzH = Number(m[8]);
    const tzM = Number(m[9]);
    if (tzH > 23 || tzM > 59) {
      return null;
    }
  }
  const ms = Date.parse(trimmed);
  return Number.isFinite(ms) ? ms : null;
}

/**
 * Reusable Layer-0 Rules-of-Engagement (RoE) UTC time-window guard failing closed on
 * malformed, missing, not-yet-active, or expired ISO-8601 UTC windows (with optional
 * tightening per-request metadata overrides and injectable `nowMs` clock).
 */
export function createUtcWindowRule(
  options: UtcWindowLayer0RuleOptions = {},
): DeterministicRule {
  const id = options.id ?? 'taac_roe_utc_window_hard_deny';
  const requireWindow = options.requireWindow ?? true;
  const nowFn = options.nowMs ?? (() => Date.now());
  const baseFromInvalid =
    options.validFromIso !== undefined ? parseStrictIsoUtcMs(options.validFromIso) === null : false;
  const baseUntilInvalid =
    options.validUntilIso !== undefined ? parseStrictIsoUtcMs(options.validUntilIso) === null : false;
  const baseFromMs =
    options.validFromIso !== undefined ? parseStrictIsoUtcMs(options.validFromIso) : null;
  const baseUntilMs =
    options.validUntilIso !== undefined ? parseStrictIsoUtcMs(options.validUntilIso) : null;

  return {
    id,
    mode: 'hard_deny',
    ...(options.questionIds !== undefined ? { questionIds: options.questionIds } : {}),
    evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null {
      const targeted = isTargetQuestion(input, options.questionIds, (ctx) => {
        if (ctx.question.type === 'noul') {
          return /(?:window|time|schedule|roe|scope|authorize|authorized|allow|safe|safety|unsafe|policy|guard|route|وقت|نافذة|نافذه|نطاق|تصريح|أمان|امان|مخالفة|مخالفه|حارس|مسار)/iu.test(
            ctx.questionId,
          );
        }
        return /(?:risk|route|guard|safety|window|roe|مخاطر|خطورة|خطوره|نطاق|أمان|امان|حارس|مسار)/iu.test(
          ctx.questionId,
        );
      });
      if (!targeted) {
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

      if (baseFromInvalid || baseUntilInvalid) {
        return {
          optionKey,
          ruleId: id,
          reason: 'Layer-0 RoE UTC window guard failed closed on malformed baseline ISO-8601 window.',
        };
      }

      const meta = input.context.metadata;
      const resolveMetadataTimestamp = (
        explicitKey: string | undefined,
        fallbackKeys: readonly string[],
        label: string,
      ): { readonly ok: boolean; readonly ms?: number; readonly error?: string } => {
        if (meta === undefined) {
          return { ok: true };
        }
        const candidateKeys = explicitKey !== undefined ? [explicitKey] : fallbackKeys;
        const foundValues: { key: string; ms: number }[] = [];
        for (const k of candidateKeys) {
          if (!Object.hasOwn(meta, k) || meta[k] === undefined) {
            continue;
          }
          const parsed = parseStrictIsoUtcMs(meta[k]);
          if (parsed === null) {
            return {
              ok: false,
              error: `Layer-0 RoE UTC window guard failed closed on malformed metadata.${k} ${label}.`,
            };
          }
          foundValues.push({ key: k, ms: parsed });
        }
        if (foundValues.length === 0) {
          return { ok: true };
        }
        if (
          foundValues.length > 1 &&
          foundValues.some((entry) => entry.ms !== foundValues[0]!.ms)
        ) {
          return {
            ok: false,
            error: `Layer-0 RoE UTC window guard rejected conflicting metadata ${label} timestamps.`,
          };
        }
        return { ok: true, ms: foundValues[0]!.ms };
      };

      const metaFrom = resolveMetadataTimestamp(
        options.metadataValidFromKey,
        ['validFromIso', 'roeValidFromIso'],
        'validFromIso',
      );
      if (!metaFrom.ok) {
        return { optionKey, ruleId: id, reason: metaFrom.error! };
      }
      const metaUntil = resolveMetadataTimestamp(
        options.metadataValidUntilKey,
        ['validUntilIso', 'roeValidUntilIso'],
        'validUntilIso',
      );
      if (!metaUntil.ok) {
        return { optionKey, ruleId: id, reason: metaUntil.error! };
      }

      const effectiveFromMs =
        baseFromMs !== null && metaFrom.ms !== undefined
          ? Math.max(baseFromMs, metaFrom.ms)
          : (baseFromMs ?? metaFrom.ms);
      const effectiveUntilMs =
        baseUntilMs !== null && metaUntil.ms !== undefined
          ? Math.min(baseUntilMs, metaUntil.ms)
          : (baseUntilMs ?? metaUntil.ms);

      if (requireWindow && effectiveFromMs === undefined && effectiveUntilMs === undefined) {
        return {
          optionKey,
          ruleId: id,
          reason: 'Layer-0 RoE UTC window guard failed closed: no authorization window provided.',
        };
      }

      if (
        effectiveFromMs !== undefined &&
        effectiveUntilMs !== undefined &&
        effectiveFromMs >= effectiveUntilMs
      ) {
        return {
          optionKey,
          ruleId: id,
          reason: 'Layer-0 RoE UTC window guard failed closed: validFromIso must precede validUntilIso.',
        };
      }

      const now = nowFn();
      if (!Number.isFinite(now)) {
        return {
          optionKey,
          ruleId: id,
          reason: 'Layer-0 RoE UTC window guard failed closed: non-finite evaluation clock.',
        };
      }

      if (effectiveFromMs !== undefined && now < effectiveFromMs) {
        return {
          optionKey,
          ruleId: id,
          reason: `Layer-0 RoE UTC window guard blocked execution before window start (${new Date(effectiveFromMs).toISOString()}).`,
        };
      }
      if (effectiveUntilMs !== undefined && now > effectiveUntilMs) {
        return {
          optionKey,
          ruleId: id,
          reason: `Layer-0 RoE UTC window guard blocked expired execution after window end (${new Date(effectiveUntilMs).toISOString()}).`,
        };
      }

      return null;
    },
  };
}
