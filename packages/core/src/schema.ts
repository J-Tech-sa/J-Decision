import { createHash } from 'node:crypto';

export type LanguageTag = 'en' | 'ar';
export type QuestionPrimitiveType = 'noul' | 'choice' | 'score';

export interface NoulQuestionSpec {
  readonly type: 'noul';
  readonly instructions: string;
  readonly positiveLabel?: string;
  readonly negativeLabel?: string;
  readonly complementInstructions?: string;
}

/**
 * Ergonomic alias for `noul` binary Yes/No questions (`type: 'boolean'` normalizes cleanly to `'noul'`).
 */
export interface BooleanQuestionSpec {
  readonly type: 'boolean';
  readonly instructions: string;
  readonly positiveLabel?: string;
  readonly negativeLabel?: string;
  readonly complementInstructions?: string;
}

export interface ChoiceQuestionSpec {
  readonly type: 'choice';
  readonly instructions: string;
  readonly options: Readonly<Record<string, string>>;
}

export interface ScoreQuestionSpec {
  readonly type: 'score';
  readonly instructions: string;
  readonly levels: readonly number[];
  readonly levelDescriptions?: Readonly<Record<string, string>>;
}

export type QuestionSpec = NoulQuestionSpec | ChoiceQuestionSpec | ScoreQuestionSpec;
export type QuestionSpecInput = QuestionSpec | BooleanQuestionSpec;

export interface DecisionContext {
  readonly text: string;
  readonly domain?: string;
  readonly language?: LanguageTag;
  readonly metadata?: Readonly<Record<string, string | number | boolean>>;
  readonly embedding?: readonly number[] | Float32Array;
  readonly featureSource?: 'native_hidden_state' | 'external_embedder' | 'signed_ngram_jl_128d';
}

export interface HighAssuranceOptions {
  readonly enabled?: boolean;
  readonly choiceRotations?: number;
  readonly complementConflictThreshold?: number;
}

export type CotPolicyMode = 'off' | 'selective' | 'always';
export type CotTriggerMode = 'conformal' | 'confidence_threshold';
export type CotBrevityProfile = 'concise' | 'standard';

export interface CotPolicy {
  readonly mode: CotPolicyMode;
  readonly maxThoughtTokens?: number;
  readonly latencyBudgetMs?: number;
  readonly requireConformalAmbiguity?: boolean;
  readonly cotTrigger?: CotTriggerMode;
  readonly cotConfidenceThreshold?: number;
  readonly brevityProfile?: CotBrevityProfile;
}

export interface DecisionRequest {
  readonly context: DecisionContext;
  readonly questions: Readonly<Record<string, QuestionSpecInput>>;
  readonly permutationSeed?: number;
  readonly evaluateComplement?: boolean;
  readonly conformalAlpha?: number;
  readonly highAssurance?: boolean | HighAssuranceOptions;
  readonly cotPolicy?: CotPolicy;
  readonly radixBase?: number;
}

export interface NormalizedDecisionRequest extends DecisionRequest {
  readonly questions: Readonly<Record<string, QuestionSpec>>;
}

export interface NormalizedOption {
  readonly index: number;
  readonly key: string;
  readonly token: string;
  readonly description: string;
  readonly numericValue?: number;
  readonly polarity?: 'positive' | 'negative';
}

export type DecisionValidationErrorCode =
  | 'ERR_INVALID_REQUEST'
  | 'ERR_EMPTY_CONTEXT'
  | 'ERR_INVALID_LANGUAGE'
  | 'ERR_EMPTY_QUESTIONS'
  | 'ERR_INVALID_QUESTION_ID'
  | 'ERR_INVALID_QUESTION_TYPE'
  | 'ERR_EMPTY_INSTRUCTIONS'
  | 'ERR_INVALID_OPTIONS_COUNT'
  | 'ERR_EMPTY_OPTION_KEY'
  | 'ERR_EMPTY_OPTION_DESCRIPTION'
  | 'ERR_INVALID_SCORE_LEVELS'
  | 'ERR_NON_MONOTONIC_LEVELS'
  | 'ERR_INVALID_PARAMETER'
  | 'ERR_INSUFFICIENT_CAL_SAMPLES'
  | 'ERR_INVALID_CALIBRATION_DATA'
  | 'ERR_INVALID_CONFORMAL_CONFIG'
  | 'ERR_MISSING_TOKEN_PROBS'
  | 'ERR_PROVENANCE_REJECTED'
  | 'ERR_CALIBRATION_SELECTION_BIAS';

export class DecisionValidationError extends Error {
  readonly code: DecisionValidationErrorCode;
  readonly details?: Readonly<Record<string, unknown>>;

  constructor(
    code: DecisionValidationErrorCode,
    message: string,
    details?: Readonly<Record<string, unknown>>,
  ) {
    super(message);
    this.name = 'DecisionValidationError';
    this.code = code;
    if (details !== undefined) {
      this.details = details;
    }
  }
}

const CANONICAL_ALPHA_62_CHARS =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
const SCORE_TOKENS = ['1', '2', '3', '4', '5', '6', '7', '8', '9', 'A'] as const;

const ARABIC_CHAR_REGEX = /[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]/gu;
const LATIN_CHAR_REGEX = /[A-Za-z\u00C0-\u024F]/gu;

const FORBIDDEN_RECORD_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function assertSafeRecordKey(key: string, label: string): void {
  if (FORBIDDEN_RECORD_KEYS.has(key)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `${label} cannot use reserved prototype key "${key}".`,
      { key },
    );
  }
}

const ARRAY_INDEX_KEY_REGEX = /^(?:0|[1-9]\d*)$/;

/**
 * Builds a plain record that preserves explicit insertion key order even for integer-like
 * array-index keys (e.g., `"1".."5"`), avoiding JS `Object.keys`/`Object.entries` ascending index sorting.
 */
export function createOrderedRecord<V>(
  entries: readonly (readonly [string, V])[],
): Record<string, V> {
  let hasArrayIndexKey = false;
  for (let i = 0; i < entries.length; i++) {
    const key = entries[i]![0];
    if (ARRAY_INDEX_KEY_REGEX.test(key) && Number(key) < 0xffffffff) {
      hasArrayIndexKey = true;
      break;
    }
  }
  const target: Record<string, V> = {};
  const orderedKeys: string[] = [];
  const seen = new Set<string>();
  for (let i = 0; i < entries.length; i++) {
    const [key, value] = entries[i]!;
    Object.defineProperty(target, key, {
      value,
      enumerable: true,
      writable: true,
      configurable: true,
    });
    if (!seen.has(key)) {
      seen.add(key);
      orderedKeys.push(key);
    }
  }
  if (!hasArrayIndexKey) {
    return target;
  }
  return new Proxy(target, {
    ownKeys(t) {
      const present = new Set(Reflect.ownKeys(t));
      const out: (string | symbol)[] = [];
      const emitted = new Set<string | symbol>();
      for (const k of orderedKeys) {
        if (present.has(k) && !emitted.has(k)) {
          out.push(k);
          emitted.add(k);
        }
      }
      for (const k of present) {
        if (!emitted.has(k)) {
          out.push(k);
          emitted.add(k);
        }
      }
      return out;
    },
  });
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value) || ArrayBuffer.isView(value)) {
    return false;
  }
  const proto = Object.getPrototypeOf(value);
  return proto === Object.prototype || proto === null;
}

function isEmbeddingVector(value: unknown): value is readonly number[] | Float32Array {
  if (value instanceof Float32Array) {
    for (let i = 0; i < value.length; i++) {
      if (!Number.isFinite(value[i])) {
        return false;
      }
    }
    return value.length > 0;
  }
  return (
    Array.isArray(value) &&
    value.length > 0 &&
    value.every((v) => typeof v === 'number' && Number.isFinite(v))
  );
}

function stripTechnicalTokensForLanguageDetection(raw: string): string {
  return raw
    // 1. Fenced code blocks & inline code spans
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/~~~[\s\S]*?~~~/g, ' ')
    .replace(/`[^`\n]+`/g, ' ')
    // 2. URLs & email addresses
    .replace(/\b(?:https?|ftps?|wss?):\/\/[^\s"'<>)\]}]+/gi, ' ')
    .replace(/\bwww\.[^\s"'<>)\]}]+/gi, ' ')
    .replace(/\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g, ' ')
    // 3. JSON / log property keys (quoted or snake_case/camelCase before ':' or '=')
    .replace(/(["'])[A-Za-z0-9_.-]+\1\s*:/g, ' ')
    .replace(/\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\s*[:=]/g, ' ')
    .replace(/\b[a-z]+[A-Z][A-Za-z0-9]*\s*[:=]/g, ' ')
    // 4. UUIDs, prefixed hashes, long hex digests, ISO timestamps
    .replace(/\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b/gi, ' ')
    .replace(/\b(?:sha256:|pii_hash:(?:v[1-9]\d*:)?|pii_ref:|0x)[0-9a-f]{8,}\b/gi, ' ')
    .replace(/\b[0-9a-f]{16,}\b/gi, ' ')
    .replace(/\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b/g, ' ')
    // 5. URL paths, uppercase error/ticket codes, snake_case identifiers, and mixed alphanumeric IDs
    .replace(/(?:^|[\s"'({[])\/[A-Za-z0-9._~:/?#[\]@!$&'()*+,;=-]+/g, ' ')
    .replace(/\b[A-Z]{2,}(?:[_-][A-Za-z0-9]+)+\b/g, ' ')
    .replace(/\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b/g, ' ')
    .replace(/\b(?:[A-Za-z]+[0-9][A-Za-z0-9_.-]*|[0-9]+[A-Za-z][A-Za-z0-9_.-]*)\b/g, ' ');
}

function countLanguageLetters(text: string): { readonly arabic: number; readonly latin: number } {
  const arabicMatches = text.match(ARABIC_CHAR_REGEX);
  const latinMatches = text.match(LATIN_CHAR_REGEX);
  return {
    arabic: arabicMatches ? arabicMatches.length : 0,
    latin: latinMatches ? latinMatches.length : 0,
  };
}

/**
 * Detects whether Arabic or English is the dominant natural language in `text`
 * (optionally weighting `questionInstructions` 2x).
 *
 * Strips code fences, inline code, URLs, emails, JSON keys, UUIDs, hashes, paths,
 * and structured technical IDs before counting Arabic vs Latin prose letters so
 * code-switched Arabic support tickets / JSON payloads route accurately to `'ar'`.
 */
export function detectDominantLanguage(
  text: string,
  questionInstructions?: string | readonly string[],
): LanguageTag {
  const strippedText = stripTechnicalTokensForLanguageDetection(text);
  const textCounts = countLanguageLetters(strippedText);

  let instrArabic = 0;
  let instrLatin = 0;
  if (questionInstructions !== undefined) {
    const joined =
      typeof questionInstructions === 'string'
        ? questionInstructions
        : questionInstructions.join(' ');
    const strippedInstr = stripTechnicalTokensForLanguageDetection(joined);
    const instrCounts = countLanguageLetters(strippedInstr);
    instrArabic = instrCounts.arabic;
    instrLatin = instrCounts.latin;
  }

  let totalArabic = textCounts.arabic + 2 * instrArabic;
  let totalLatin = textCounts.latin + 2 * instrLatin;

  // Fallback to raw text counts only if stripping removed every prose letter from both text & instructions.
  if (totalArabic === 0 && totalLatin === 0) {
    const rawCounts = countLanguageLetters(text);
    totalArabic = rawCounts.arabic;
    totalLatin = rawCounts.latin;
  }

  if (totalArabic > 0 && totalArabic >= totalLatin) {
    return 'ar';
  }
  return 'en';
}

function validateQuestionSpec(questionId: string, raw: unknown): QuestionSpec {
  if (!isPlainRecord(raw)) {
    throw new DecisionValidationError('ERR_INVALID_QUESTION_TYPE', `Question "${questionId}" must be an object.`, {
      questionId,
    });
  }

  const rawType = raw.type;
  const qType = rawType === 'boolean' ? 'noul' : rawType;
  if (qType !== 'noul' && qType !== 'choice' && qType !== 'score') {
    throw new DecisionValidationError(
      'ERR_INVALID_QUESTION_TYPE',
      `Question "${questionId}" has invalid type "${String(rawType)}".`,
      { questionId, type: rawType },
    );
  }

  if (typeof raw.instructions !== 'string' || raw.instructions.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_EMPTY_INSTRUCTIONS',
      `Question "${questionId}" must include non-empty instructions.`,
      { questionId },
    );
  }

  if (qType === 'noul') {
    if (raw.positiveLabel !== undefined && (typeof raw.positiveLabel !== 'string' || raw.positiveLabel.trim().length === 0)) {
      throw new DecisionValidationError(
        'ERR_EMPTY_OPTION_DESCRIPTION',
        `Question "${questionId}" positiveLabel must be a non-empty string.`,
        { questionId },
      );
    }
    if (raw.negativeLabel !== undefined && (typeof raw.negativeLabel !== 'string' || raw.negativeLabel.trim().length === 0)) {
      throw new DecisionValidationError(
        'ERR_EMPTY_OPTION_DESCRIPTION',
        `Question "${questionId}" negativeLabel must be a non-empty string.`,
        { questionId },
      );
    }
    if (
      raw.complementInstructions !== undefined &&
      (typeof raw.complementInstructions !== 'string' || raw.complementInstructions.trim().length === 0)
    ) {
      throw new DecisionValidationError(
        'ERR_EMPTY_INSTRUCTIONS',
        `Question "${questionId}" complementInstructions must be a non-empty string.`,
        { questionId },
      );
    }
    return {
      type: 'noul',
      instructions: raw.instructions,
      ...(raw.positiveLabel !== undefined ? { positiveLabel: raw.positiveLabel } : {}),
      ...(raw.negativeLabel !== undefined ? { negativeLabel: raw.negativeLabel } : {}),
      ...(raw.complementInstructions !== undefined ? { complementInstructions: raw.complementInstructions } : {}),
    };
  }

  if (qType === 'choice') {
    if (!isPlainRecord(raw.options)) {
      throw new DecisionValidationError(
        'ERR_INVALID_OPTIONS_COUNT',
        `Choice question "${questionId}" must specify an options map.`,
        { questionId },
      );
    }
    const entries = Object.entries(raw.options);
    if (entries.length < 2 || entries.length > 255) {
      throw new DecisionValidationError(
        'ERR_INVALID_OPTIONS_COUNT',
        `Choice question "${questionId}" must have between 2 and 255 options (got ${entries.length}).`,
        { questionId, count: entries.length },
      );
    }
    const normalizedEntries: Array<[string, string]> = [];
    for (const [key, desc] of entries) {
      assertSafeRecordKey(key, `Choice question "${questionId}" option`);
      if (key.trim().length === 0) {
        throw new DecisionValidationError(
          'ERR_EMPTY_OPTION_KEY',
          `Choice question "${questionId}" contains an empty option key.`,
          { questionId },
        );
      }
      if (typeof desc !== 'string' || desc.trim().length === 0) {
        throw new DecisionValidationError(
          'ERR_EMPTY_OPTION_DESCRIPTION',
          `Choice question "${questionId}" option "${key}" must have a non-empty description.`,
          { questionId, optionKey: key },
        );
      }
      normalizedEntries.push([key, desc]);
    }
    return {
      type: 'choice',
      instructions: raw.instructions,
      options: createOrderedRecord(normalizedEntries),
    };
  }

  // score
  if (!Array.isArray(raw.levels) || raw.levels.length < 2 || raw.levels.length > 10) {
    throw new DecisionValidationError(
      'ERR_INVALID_SCORE_LEVELS',
      `Score question "${questionId}" must define between 2 and 10 levels.`,
      { questionId },
    );
  }
  const levels: number[] = [];
  for (let i = 0; i < raw.levels.length; i++) {
    const val = raw.levels[i];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      throw new DecisionValidationError(
        'ERR_INVALID_SCORE_LEVELS',
        `Score question "${questionId}" level at index ${i} must be a finite number.`,
        { questionId, index: i },
      );
    }
    if (i > 0) {
      const prev = levels[i - 1];
      if (prev !== undefined && val <= prev) {
        throw new DecisionValidationError(
          'ERR_NON_MONOTONIC_LEVELS',
          `Score question "${questionId}" levels must be strictly increasing (${prev} -> ${val}).`,
          { questionId, previous: prev, current: val },
        );
      }
    }
    levels.push(val);
  }

  let validatedDescriptions: Record<string, string> | undefined;
  if (raw.levelDescriptions !== undefined) {
    if (!isPlainRecord(raw.levelDescriptions)) {
      throw new DecisionValidationError(
        'ERR_INVALID_SCORE_LEVELS',
        `Score question "${questionId}" levelDescriptions must be a plain record.`,
        { questionId },
      );
    }
    validatedDescriptions = {};
    for (const [k, v] of Object.entries(raw.levelDescriptions)) {
      assertSafeRecordKey(k, `Score question "${questionId}" levelDescriptions`);
      if (typeof v !== 'string' || v.trim().length === 0) {
        throw new DecisionValidationError(
          'ERR_EMPTY_OPTION_DESCRIPTION',
          `Score question "${questionId}" level description for "${k}" must be a non-empty string.`,
          { questionId, key: k },
        );
      }
      validatedDescriptions[k] = v;
    }
  }

  return {
    type: 'score',
    instructions: raw.instructions,
    levels,
    ...(validatedDescriptions !== undefined ? { levelDescriptions: validatedDescriptions } : {}),
  };
}

export const DEFAULT_MAX_QUESTIONS = 256;
export const DEFAULT_SERVER_MAX_QUESTIONS = 16;
export const DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS = 4;
export const DEFAULT_SERVER_MIN_RADIX_BASE = 16;
export const DEFAULT_SERVER_MAX_PASS2_BUCKETS = 16;
export const DEFAULT_SERVER_MAX_LLM_SUBCALLS = 64;

export interface ValidateDecisionRequestOptions {
  readonly maxQuestions?: number;
  readonly maxHighAssuranceRotations?: number;
  readonly minRadixBase?: number;
  readonly maxPass2Buckets?: number;
}

/**
 * Validates and normalizes an incoming DecisionRequest. Throws DecisionValidationError on any invalid input.
 */
export function validateDecisionRequest(
  request: unknown,
  options?: ValidateDecisionRequestOptions,
): NormalizedDecisionRequest {
  const maxQuestions = options?.maxQuestions ?? DEFAULT_MAX_QUESTIONS;
  if (!Number.isInteger(maxQuestions) || maxQuestions < 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxQuestions must be a positive integer (got ${String(maxQuestions)}).`,
    );
  }
  const minRadixBase = options?.minRadixBase ?? 2;
  if (!Number.isInteger(minRadixBase) || minRadixBase < 2 || minRadixBase > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `minRadixBase must be an integer in [2, 62] (got ${String(minRadixBase)}).`,
    );
  }
  const maxHighAssuranceRotations =
    options?.maxHighAssuranceRotations ?? DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS;
  if (
    !Number.isInteger(maxHighAssuranceRotations) ||
    maxHighAssuranceRotations < 1 ||
    maxHighAssuranceRotations > DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxHighAssuranceRotations must be an integer in [1, ${DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS}] (got ${String(maxHighAssuranceRotations)}).`,
    );
  }
  const maxPass2Buckets = options?.maxPass2Buckets;
  if (
    maxPass2Buckets !== undefined &&
    (!Number.isInteger(maxPass2Buckets) || maxPass2Buckets < 1 || maxPass2Buckets > 62)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxPass2Buckets must be an integer in [1, 62] (got ${String(maxPass2Buckets)}).`,
    );
  }
  if (!isPlainRecord(request)) {
    throw new DecisionValidationError('ERR_INVALID_REQUEST', 'DecisionRequest must be a plain object.');
  }

  if (!isPlainRecord(request.context)) {
    throw new DecisionValidationError('ERR_EMPTY_CONTEXT', 'DecisionRequest.context must be an object.');
  }

  const ctx = request.context;
  if (typeof ctx.text !== 'string' || ctx.text.trim().length === 0) {
    throw new DecisionValidationError('ERR_EMPTY_CONTEXT', 'DecisionRequest.context.text must be a non-empty string.');
  }

  if (ctx.domain !== undefined && (typeof ctx.domain !== 'string' || ctx.domain.trim().length === 0)) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'DecisionContext.domain must be a non-empty string.');
  }

  if (ctx.language !== undefined && ctx.language !== 'en' && ctx.language !== 'ar') {
    throw new DecisionValidationError(
      'ERR_INVALID_LANGUAGE',
      `DecisionContext.language must be "en" or "ar" (got "${String(ctx.language)}").`,
    );
  }

  let validatedEmbedding: readonly number[] | Float32Array | undefined;
  if (ctx.embedding !== undefined) {
    if (!isEmbeddingVector(ctx.embedding)) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        'DecisionContext.embedding must be a non-empty array or Float32Array of finite numbers.',
      );
    }
    validatedEmbedding = ctx.embedding;
  }

  if (
    ctx.featureSource !== undefined &&
    ctx.featureSource !== 'native_hidden_state' &&
    ctx.featureSource !== 'external_embedder' &&
    ctx.featureSource !== 'signed_ngram_jl_128d'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Invalid DecisionContext.featureSource "${String(ctx.featureSource)}".`,
    );
  }

  let validatedMetadata: Record<string, string | number | boolean> | undefined;
  if (ctx.metadata !== undefined) {
    if (!isPlainRecord(ctx.metadata)) {
      throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'DecisionContext.metadata must be a plain object.');
    }
    validatedMetadata = {};
    for (const [k, v] of Object.entries(ctx.metadata)) {
      assertSafeRecordKey(k, 'DecisionContext.metadata');
      if (typeof v !== 'string' && typeof v !== 'number' && typeof v !== 'boolean') {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `DecisionContext.metadata["${k}"] must be string, number, or boolean.`,
        );
      }
      if (typeof v === 'number' && !Number.isFinite(v)) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `DecisionContext.metadata["${k}"] number must be finite.`,
        );
      }
      validatedMetadata[k] = v;
    }
  }

  if (!isPlainRecord(request.questions)) {
    throw new DecisionValidationError('ERR_EMPTY_QUESTIONS', 'DecisionRequest.questions must be a plain object.');
  }

  const questionEntries = Object.entries(request.questions);
  if (questionEntries.length === 0) {
    throw new DecisionValidationError('ERR_EMPTY_QUESTIONS', 'DecisionRequest.questions must define at least 1 question.');
  }
  if (questionEntries.length > maxQuestions) {
    throw new DecisionValidationError(
      'ERR_INVALID_REQUEST',
      `DecisionRequest.questions defines ${questionEntries.length} questions, exceeding maxQuestions ceiling (${maxQuestions}).`,
    );
  }

  const validatedQuestions: Record<string, QuestionSpec> = {};
  for (const [qId, qSpec] of questionEntries) {
    assertSafeRecordKey(qId, 'DecisionRequest.questions');
    if (qId.trim().length === 0) {
      throw new DecisionValidationError('ERR_INVALID_QUESTION_ID', 'Question ID must be a non-empty string.');
    }
    validatedQuestions[qId] = validateQuestionSpec(qId, qSpec);
  }

  if (
    request.permutationSeed !== undefined &&
    (typeof request.permutationSeed !== 'number' || !Number.isFinite(request.permutationSeed))
  ) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'permutationSeed must be a finite number.');
  }

  if (request.evaluateComplement !== undefined && typeof request.evaluateComplement !== 'boolean') {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'evaluateComplement must be a boolean.');
  }

  if (request.conformalAlpha !== undefined) {
    if (
      typeof request.conformalAlpha !== 'number' ||
      !Number.isFinite(request.conformalAlpha) ||
      request.conformalAlpha <= 0 ||
      request.conformalAlpha >= 1
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `conformalAlpha must be strictly between 0 and 1 (got ${String(request.conformalAlpha)}).`,
      );
    }
  }

  if (request.radixBase !== undefined) {
    if (
      typeof request.radixBase !== 'number' ||
      !Number.isInteger(request.radixBase) ||
      request.radixBase < 2 ||
      request.radixBase > 62
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `radixBase must be an integer in [2, 62] (got ${String(request.radixBase)}).`,
      );
    }
    if (request.radixBase < minRadixBase) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `radixBase (${request.radixBase}) is below server minRadixBase ceiling (${minRadixBase}).`,
        { radixBase: request.radixBase, minRadixBase },
      );
    }
  }

  if (maxPass2Buckets !== undefined) {
    const checkBase = request.radixBase ?? 62;
    for (const [qId, qSpec] of Object.entries(validatedQuestions)) {
      if (qSpec.type === 'choice') {
        const optionCount = Object.keys(qSpec.options).length;
        if (optionCount > checkBase) {
          const buckets = Math.ceil(optionCount / checkBase);
          if (buckets > maxPass2Buckets) {
            throw new DecisionValidationError(
              'ERR_INVALID_REQUEST',
              `Choice question "${qId}" requires ${buckets} pass-2 radix buckets at radixBase=${checkBase}, exceeding maxPass2Buckets ceiling (${maxPass2Buckets}).`,
              { questionId: qId, buckets, maxPass2Buckets, radixBase: checkBase },
            );
          }
        }
      }
    }
  }

  let validatedHighAssurance: boolean | HighAssuranceOptions | undefined;
  if (request.highAssurance !== undefined) {
    const normHa = validateHighAssuranceOptions(request.highAssurance, {
      maxRotations: maxHighAssuranceRotations,
    });
    validatedHighAssurance =
      typeof request.highAssurance === 'boolean'
        ? normHa.enabled
        : {
            enabled: normHa.enabled,
            choiceRotations: normHa.choiceRotations,
            ...(normHa.complementConflictThreshold !== undefined
              ? { complementConflictThreshold: normHa.complementConflictThreshold }
              : {}),
          };
  }

  let validatedCotPolicy: CotPolicy | undefined;
  if (request.cotPolicy !== undefined) {
    validatedCotPolicy = validateCotPolicy(request.cotPolicy);
  }

  const validatedContext: DecisionContext = {
    text: ctx.text,
    ...(ctx.domain !== undefined ? { domain: ctx.domain } : {}),
    ...(ctx.language !== undefined ? { language: ctx.language } : {}),
    ...(validatedMetadata !== undefined ? { metadata: validatedMetadata } : {}),
    ...(validatedEmbedding !== undefined ? { embedding: validatedEmbedding } : {}),
    ...(ctx.featureSource !== undefined ? { featureSource: ctx.featureSource } : {}),
  };

  return {
    context: validatedContext,
    questions: validatedQuestions,
    ...(request.permutationSeed !== undefined ? { permutationSeed: request.permutationSeed } : {}),
    ...(request.evaluateComplement !== undefined ? { evaluateComplement: request.evaluateComplement } : {}),
    ...(request.conformalAlpha !== undefined ? { conformalAlpha: request.conformalAlpha } : {}),
    ...(validatedHighAssurance !== undefined ? { highAssurance: validatedHighAssurance } : {}),
    ...(validatedCotPolicy !== undefined ? { cotPolicy: validatedCotPolicy } : {}),
    ...(request.radixBase !== undefined ? { radixBase: request.radixBase } : {}),
  };
}

/**
 * Validates and normalizes opt-in `cotPolicy` for selective or always System-2 CoT escalation.
 */
export function validateCotPolicy(raw: unknown): CotPolicy {
  if (!isPlainRecord(raw)) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'cotPolicy must be a plain object.');
  }
  const mode = raw.mode;
  if (mode !== 'off' && mode !== 'selective' && mode !== 'always') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `cotPolicy.mode must be "off", "selective", or "always" (got "${String(mode)}").`,
    );
  }
  let maxThoughtTokens: number | undefined;
  if (raw.maxThoughtTokens !== undefined) {
    if (
      typeof raw.maxThoughtTokens !== 'number' ||
      !Number.isInteger(raw.maxThoughtTokens) ||
      raw.maxThoughtTokens < 16 ||
      raw.maxThoughtTokens > 2048
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.maxThoughtTokens must be an integer in [16, 2048] (got ${String(raw.maxThoughtTokens)}).`,
      );
    }
    maxThoughtTokens = raw.maxThoughtTokens;
  }
  let latencyBudgetMs: number | undefined;
  if (raw.latencyBudgetMs !== undefined) {
    if (typeof raw.latencyBudgetMs !== 'number' || !Number.isFinite(raw.latencyBudgetMs) || raw.latencyBudgetMs <= 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.latencyBudgetMs must be a positive finite number (got ${String(raw.latencyBudgetMs)}).`,
      );
    }
    latencyBudgetMs = raw.latencyBudgetMs;
  }
  let requireConformalAmbiguity: boolean | undefined;
  if (raw.requireConformalAmbiguity !== undefined) {
    if (typeof raw.requireConformalAmbiguity !== 'boolean') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.requireConformalAmbiguity must be a boolean (got ${String(raw.requireConformalAmbiguity)}).`,
      );
    }
    requireConformalAmbiguity = raw.requireConformalAmbiguity;
  }
  let cotTrigger: CotTriggerMode | undefined;
  if (raw.cotTrigger !== undefined) {
    if (raw.cotTrigger !== 'conformal' && raw.cotTrigger !== 'confidence_threshold') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.cotTrigger must be "conformal" or "confidence_threshold" (got "${String(raw.cotTrigger)}").`,
      );
    }
    cotTrigger = raw.cotTrigger;
  }
  let cotConfidenceThreshold: number | undefined;
  if (raw.cotConfidenceThreshold !== undefined) {
    if (
      typeof raw.cotConfidenceThreshold !== 'number' ||
      !Number.isFinite(raw.cotConfidenceThreshold) ||
      raw.cotConfidenceThreshold <= 0 ||
      raw.cotConfidenceThreshold > 1
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.cotConfidenceThreshold must be a finite number in (0, 1] (got ${String(raw.cotConfidenceThreshold)}).`,
      );
    }
    cotConfidenceThreshold = raw.cotConfidenceThreshold;
  }
  let brevityProfile: CotBrevityProfile | undefined;
  if (raw.brevityProfile !== undefined) {
    if (raw.brevityProfile !== 'concise' && raw.brevityProfile !== 'standard') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `cotPolicy.brevityProfile must be "concise" or "standard" (got "${String(raw.brevityProfile)}").`,
      );
    }
    brevityProfile = raw.brevityProfile;
  }
  return {
    mode,
    ...(maxThoughtTokens !== undefined ? { maxThoughtTokens } : {}),
    ...(latencyBudgetMs !== undefined ? { latencyBudgetMs } : {}),
    ...(requireConformalAmbiguity !== undefined ? { requireConformalAmbiguity } : {}),
    ...(cotTrigger !== undefined ? { cotTrigger } : {}),
    ...(cotConfidenceThreshold !== undefined ? { cotConfidenceThreshold } : {}),
    ...(brevityProfile !== undefined ? { brevityProfile } : {}),
  };
}

/**
 * Validates and normalizes `highAssurance` options (`choiceRotations` in 2..maxRotations, optional `complementConflictThreshold` in (0, 1]).
 */
export function validateHighAssuranceOptions(
  raw: unknown,
  options?: { readonly maxRotations?: number },
): {
  readonly enabled: boolean;
  readonly choiceRotations: number;
  readonly complementConflictThreshold?: number;
} {
  const maxRotations = options?.maxRotations ?? DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS;
  if (
    !Number.isInteger(maxRotations) ||
    maxRotations < 1 ||
    maxRotations > DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxRotations must be an integer in [1, ${DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS}] (got ${String(maxRotations)}).`,
    );
  }
  const defaultRotations = Math.min(3, Math.max(2, maxRotations));
  if (raw === undefined) {
    return { enabled: false, choiceRotations: defaultRotations };
  }
  if (typeof raw === 'boolean') {
    if (raw && maxRotations < 2) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `highAssurance requires at least 2 rotations, exceeding maxHighAssuranceRotations ceiling (${maxRotations}).`,
      );
    }
    return { enabled: raw, choiceRotations: defaultRotations };
  }
  if (!isPlainRecord(raw)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'highAssurance must be a boolean or a plain configuration object.',
    );
  }
  let enabled = true;
  if (raw.enabled !== undefined) {
    if (typeof raw.enabled !== 'boolean') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `highAssurance.enabled must be a boolean (got ${String(raw.enabled)}).`,
      );
    }
    enabled = raw.enabled;
  }
  const rawRotations = raw.choiceRotations ?? defaultRotations;
  if (
    typeof rawRotations !== 'number' ||
    !Number.isInteger(rawRotations) ||
    rawRotations < 2 ||
    rawRotations > DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `highAssurance.choiceRotations must be an integer in [2, ${DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS}] (got ${String(raw.choiceRotations)}).`,
    );
  }
  if (enabled && rawRotations > maxRotations) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `highAssurance.choiceRotations (${rawRotations}) exceeds maxHighAssuranceRotations ceiling (${maxRotations}).`,
      { choiceRotations: rawRotations, maxHighAssuranceRotations: maxRotations },
    );
  }
  let complementConflictThreshold: number | undefined;
  if (raw.complementConflictThreshold !== undefined) {
    const t = raw.complementConflictThreshold;
    if (typeof t !== 'number' || !Number.isFinite(t) || t <= 0 || t > 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `highAssurance.complementConflictThreshold must be a finite number in (0, 1] (got ${String(t)}).`,
      );
    }
    complementConflictThreshold = t;
  }
  return {
    enabled,
    choiceRotations: rawRotations,
    ...(complementConflictThreshold !== undefined ? { complementConflictThreshold } : {}),
  };
}

/**
 * Normalizes a QuestionSpec into an ordered list of NormalizedOptions with canonical ASCII tokens.
 */
export function normalizeQuestionOptions(
  spec: QuestionSpecInput,
  language: LanguageTag = 'en',
  radixBase = 62,
): readonly NormalizedOption[] {
  if (!Number.isInteger(radixBase) || radixBase < 2 || radixBase > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `radixBase must be an integer in [2, 62] (got ${String(radixBase)}).`,
    );
  }
  const validated = validateQuestionSpec('question', spec);

  if (validated.type === 'noul') {
    const posDesc = validated.positiveLabel ?? (language === 'ar' ? 'نعم' : 'Yes');
    const negDesc = validated.negativeLabel ?? (language === 'ar' ? 'لا' : 'No');
    return [
      {
        index: 0,
        key: 'yes',
        token: 'Y',
        description: posDesc,
        polarity: 'positive',
      },
      {
        index: 1,
        key: 'no',
        token: 'N',
        description: negDesc,
        polarity: 'negative',
      },
    ];
  }

  if (validated.type === 'score') {
    return validated.levels.map((level, index) => {
      const token = SCORE_TOKENS[index];
      if (token === undefined) {
        throw new DecisionValidationError('ERR_INVALID_SCORE_LEVELS', `Score level index ${index} out of bounds.`);
      }
      const key = String(level);
      const customDesc = validated.levelDescriptions?.[key];
      const fallbackDesc = language === 'ar' ? `المستوى ${key}` : `Level ${key}`;
      return {
        index,
        key,
        token,
        description: customDesc ?? fallbackDesc,
        numericValue: level,
      };
    });
  }

  // choice
  const entries = Object.entries(validated.options);
  const total = entries.length;
  const twoPass = total > radixBase;
  if (twoPass && Math.ceil(total / radixBase) > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_OPTIONS_COUNT',
      `Choice question with ${total} options exceeds 62 two-pass buckets at radixBase=${radixBase}.`,
      { total, radixBase },
    );
  }

  return entries.map(([key, description], index) => {
    let token: string;
    if (!twoPass) {
      const charToken = CANONICAL_ALPHA_62_CHARS[index];
      if (charToken === undefined) {
        throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Option index ${index} out of range.`);
      }
      token = charToken;
    } else {
      const bucketIdx = Math.floor(index / radixBase);
      const itemIdx = index % radixBase;
      const bucketChar = CANONICAL_ALPHA_62_CHARS[bucketIdx];
      const itemChar = CANONICAL_ALPHA_62_CHARS[itemIdx];
      if (bucketChar === undefined || itemChar === undefined) {
        throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Radix-${radixBase} option index ${index} out of range.`);
      }
      token = `${bucketChar}${itemChar}`;
    }
    return {
      index,
      key,
      token,
      description,
    };
  });
}

function canonicalizeValue(value: unknown): unknown {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      return String(value);
    }
    return Object.is(value, -0) ? 0 : value;
  }
  if (value instanceof Float32Array || value instanceof Float64Array) {
    return Array.from(value, (v) => (Number.isFinite(v) ? (Object.is(v, -0) ? 0 : v) : String(v)));
  }
  if (Array.isArray(value)) {
    return value.map((item) => (item === undefined ? null : canonicalizeValue(item)));
  }
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const sortedKeys = Object.keys(record).sort();
    const out: Record<string, unknown> = {};
    for (const k of sortedKeys) {
      const v = record[k];
      if (v !== undefined) {
        out[k] = canonicalizeValue(v);
      }
    }
    return out;
  }
  return String(value);
}

/**
 * Normalizes numbers for wire-stable cryptographic receipt hashing:
 * converts `-0 -> 0` and any non-finite number (`Infinity`, `-Infinity`, `NaN`) `-> null`
 * so JSON HTTP/UDS round-trips (`JSON.stringify` / `JSON.parse`) and client Infinity
 * restoration always hash identically.
 */
export function normalizeForReceiptHash(value: unknown): unknown {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') {
    return value;
  }
  if (typeof value === 'number') {
    if (!Number.isFinite(value)) {
      return null;
    }
    return Object.is(value, -0) ? 0 : value;
  }
  if (value instanceof Float32Array || value instanceof Float64Array) {
    return Array.from(value, (v) => (Number.isFinite(v) ? (Object.is(v, -0) ? 0 : v) : null));
  }
  if (Array.isArray(value)) {
    return value.map((item) => (item === undefined ? null : normalizeForReceiptHash(item)));
  }
  if (typeof value === 'object') {
    const record = value as Record<string, unknown>;
    const sortedKeys = Object.keys(record).sort();
    const out: Record<string, unknown> = {};
    for (const k of sortedKeys) {
      const v = record[k];
      if (v !== undefined) {
        out[k] = normalizeForReceiptHash(v);
      }
    }
    return out;
  }
  return String(value);
}

/**
 * Serializes any JSON-compatible value into key-sorted canonical JSON string.
 */
export function canonicalizeJson(value: unknown): string {
  return JSON.stringify(canonicalizeValue(value));
}

/**
 * Computes deterministic lowercase hex SHA-256 over canonical key-sorted JSON.
 */
export function computeCanonicalSha256(value: unknown): string {
  const canonical = canonicalizeJson(value);
  return createHash('sha256').update(canonical, 'utf8').digest('hex');
}
