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
