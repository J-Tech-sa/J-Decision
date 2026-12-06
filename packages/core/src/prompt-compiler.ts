import {
  computeCanonicalSha256,
  createOrderedRecord,
  DecisionValidationError,
  detectDominantLanguage,
  normalizeQuestionOptions,
  validateDecisionRequest,
  type CotBrevityProfile,
  type DecisionContext,
  type LanguageTag,
  type NormalizedOption,
  type QuestionPrimitiveType,
  type QuestionSpec,
  type QuestionSpecInput,
} from './schema.ts';

export const CANONICAL_ALPHA_62 =
  'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';

export const EN_ENDING_DELIMITER = 'Answer: [' as const;
export const AR_ENDING_DELIMITER = 'الإجابة: [' as const;
export const COT_BREVITY_INSTRUCTION_EN =
  'Think briefly (under 150 words) on key facts, then answer immediately.' as const;
export const COT_BREVITY_INSTRUCTION_AR =
  'فكّر بإيجاز (أقل من 150 كلمة) في الحقائق الأساسية ثم أجب فوراً.' as const;
const COT_ANSWER_STOP_SEQUENCES = [`\n${EN_ENDING_DELIMITER}`, `\n${AR_ENDING_DELIMITER}`] as const;

export const PROMPT_TEMPLATE_FORMATS = [
  'raw',
  'chatml',
  'phi4',
  'gemma_turn',
  'k2_horizon',
  'granite4',
  'ministral3',
  'mistral_v03',
  'llama3',
  'allam',
] as const;

export type PromptTemplateFormat = (typeof PROMPT_TEMPLATE_FORMATS)[number];

export function isPromptTemplateFormat(value: unknown): value is PromptTemplateFormat {
  return (
    value === 'raw' ||
    value === 'chatml' ||
    value === 'phi4' ||
    value === 'gemma_turn' ||
    value === 'k2_horizon' ||
    value === 'granite4' ||
    value === 'ministral3' ||
    value === 'mistral_v03' ||
    value === 'llama3' ||
    value === 'allam'
  );
}

export type CompilationStrategy = 'single_pass_gbnf' | 'radix62_two_pass';

export interface ThoughtPromptParts {
  readonly templateFormat: PromptTemplateFormat;
  readonly prefixBeforeThought: string;
  readonly suffixAfterThought: string;
  readonly thoughtStopSequences: readonly string[];
}

export interface BuildThoughtPromptOptions {
  readonly enableGemmaThink?: boolean;
  readonly brevityProfile?: CotBrevityProfile;
}

export interface RadixBucketOption {
  readonly optionIndex: number;
  readonly optionKey: string;
  readonly subToken: string;
  readonly fullToken: string;
  readonly description: string;
}

export interface RadixBucket {
  readonly bucketIndex: number;
  readonly bucketKey: string;
  readonly gbnfGrammar: string;
  readonly subTokens: readonly string[];
  readonly options: readonly RadixBucketOption[];
}

export interface CompileQuestionPromptInput {
  readonly questionId: string;
  readonly question: QuestionSpecInput;
  readonly context: DecisionContext;
  readonly permutationSeed?: number;
  readonly cyclicShift?: number;
  readonly templateFormat?: PromptTemplateFormat;
  readonly radixBase?: number;
}

export interface CompiledQuestionPrompt {
  readonly questionId: string;
  readonly questionType: QuestionPrimitiveType;
  readonly language: LanguageTag;
  readonly strategy: CompilationStrategy;
  readonly prompt: string;
  readonly priorPrompt: string;
  readonly contextPrefix: string;
  readonly contextPrefixLength: number;
  readonly endingDelimiter: typeof EN_ENDING_DELIMITER | typeof AR_ENDING_DELIMITER;
  readonly gbnfGrammar: string;
  readonly tokens: readonly string[];
  readonly options: readonly NormalizedOption[];
  readonly tokenToOptionKey: Readonly<Record<string, string>>;
  readonly optionKeyToToken: Readonly<Record<string, string>>;
  readonly radixBase?: number;
  readonly radixBuckets?: readonly RadixBucket[];
  readonly schemaHash: string;
  readonly permutationSeed?: number;
  readonly cyclicShift?: number;
  readonly templateFormat?: PromptTemplateFormat;
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffleEntries<T>(entries: readonly T[], seed: number): T[] {
  const arr = entries.slice();
  const rng = mulberry32(seed);
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = arr[i];
    const swap = arr[j];
    if (tmp !== undefined && swap !== undefined) {
      arr[i] = swap;
      arr[j] = tmp;
    }
  }
  return arr;
}

/**
 * Deterministically permutes object keys using Fisher-Yates driven by mulberry32(seed),
 * preserving the shuffled order even when keys are integer-like strings (e.g., `"1".."5"`).
 */
export function permuteRecordKeys<V>(obj: Readonly<Record<string, V>>, seed: number): Record<string, V> {
  if (!Number.isFinite(seed)) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'Permutation seed must be a finite number.');
  }
  const entries = Object.entries(obj);
  const shuffled = shuffleEntries(entries, seed);
  return createOrderedRecord(shuffled);
}

/**
 * Builds a paired content-free context (`[N/A]` / `[غير متوفر]`) for contextual prior debiasing.
 */
export function buildContentFreeContext(language: LanguageTag, domain?: string): DecisionContext {
  return {
    text: language === 'ar' ? '[غير متوفر]' : '[N/A]',
    language,
    ...(domain !== undefined ? { domain } : {}),
  };
}

function buildSingleByteGbnf(tokens: readonly string[]): string {
  if (tokens.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', 'GBNF grammar requires at least 1 token.');
  }
  const literals = tokens.map((token) => {
    if (token.length !== 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_OPTIONS_COUNT',
        `GBNF grammar only allows single-byte ASCII tokens (got "${token}").`,
      );
    }
    const code = token.charCodeAt(0);
    if (code < 0x20 || code > 0x7e || token === '"' || token === '\\') {
      throw new DecisionValidationError(
        'ERR_INVALID_OPTIONS_COUNT',
        `Invalid single-byte GBNF token "${token}".`,
      );
    }
    return `"${token}"`;
  });
  return `root ::= ${literals.join(' | ')}`;
}

function buildRadixBuckets(options: readonly NormalizedOption[], radixBase = 62): readonly RadixBucket[] {
  const numBuckets = Math.ceil(options.length / radixBase);
  if (numBuckets > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_OPTIONS_COUNT',
      `Radix-${radixBase} two-pass compiler supports up to 62 buckets, got ${numBuckets} for ${options.length} options.`,
    );
  }

  const buckets: RadixBucket[] = [];
  for (let b = 0; b < numBuckets; b++) {
    const bucketKey = CANONICAL_ALPHA_62[b];
    if (bucketKey === undefined) {
      throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Bucket index ${b} out of bounds.`);
    }
    const start = b * radixBase;
    const end = Math.min(options.length, start + radixBase);
    const subTokens: string[] = [];
    const bucketOptions: RadixBucketOption[] = [];

    for (let idx = start; idx < end; idx++) {
      const opt = options[idx];
      const subIdx = idx - start;
      const subToken = CANONICAL_ALPHA_62[subIdx];
      if (opt === undefined || subToken === undefined) {
        throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Bucket option index ${idx} out of bounds.`);
      }
      subTokens.push(subToken);
      bucketOptions.push({
        optionIndex: idx,
        optionKey: opt.key,
        subToken,
        fullToken: `${bucketKey}${subToken}`,
        description: opt.description,
      });
    }

    buckets.push({
      bucketIndex: b,
      bucketKey,
      gbnfGrammar: buildSingleByteGbnf(subTokens),
      subTokens,
      options: bucketOptions,
    });
  }

  return buckets;
}

function getTemplateStartMarker(templateFormat: PromptTemplateFormat): string {
  switch (templateFormat) {
    case 'raw':
      return '';
    case 'chatml':
      return '<|im_start|>user\n';
    case 'phi4':
      return '<|im_start|>user<|im_sep|>';
    case 'gemma_turn':
      return '<|turn>user\n';
    case 'k2_horizon':
      return '<|ifm|im_start|>user\n';
    case 'granite4':
      return '<|start_of_role|>user<|end_of_role|>';
    case 'ministral3':
      return '[INST]';
    case 'mistral_v03':
      return '[INST] ';
    case 'llama3':
      return '<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n';
    case 'allam':
      return '<s> [INST] ';
  }
}

function wrapPromptTemplate(
  body: string,
  endingDelimiter: string,
  templateFormat: PromptTemplateFormat,
): string {
  const start = getTemplateStartMarker(templateFormat);
  switch (templateFormat) {
    case 'raw':
      return `${start}${body}\n${endingDelimiter}`;
    case 'chatml':
      return `${start}${body}<|im_end|>\n<|im_start|>assistant\n${endingDelimiter}`;
    case 'phi4':
      return `${start}${body}<|im_end|><|im_start|>assistant<|im_sep|>${endingDelimiter}`;
    case 'gemma_turn':
      return `${start}${body}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>${endingDelimiter}`;
    case 'k2_horizon':
      return `${start}${body}<|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think_fast>\n</ifm|think_fast>${endingDelimiter}`;
    case 'granite4':
      return `${start}${body}<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>${endingDelimiter}`;
    case 'ministral3':
      return `${start}${body}[/INST]${endingDelimiter}`;
    case 'mistral_v03':
      return `${start}${body}[/INST] ${endingDelimiter}`;
    case 'llama3':
      return `${start}${body}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n${endingDelimiter}`;
    case 'allam':
      return `${start}${body} [/INST]${endingDelimiter}`;
  }
}

function validateTemplateFormat(format: PromptTemplateFormat | undefined): PromptTemplateFormat {
  if (format === undefined) {
    return 'raw';
  }
  if (!isPromptTemplateFormat(format)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Unsupported templateFormat "${String(format)}"; expected raw, chatml, phi4, gemma_turn, k2_horizon, granite4, ministral3, mistral_v03, llama3, or allam.`,
    );
  }
  return format;
}

/**
 * Infers the prompt template format from static model identifier metadata without touching weights.
 */
export function detectPromptTemplateFromModelId(
  modelId: string | undefined,
): PromptTemplateFormat | undefined {
  if (!modelId || !modelId.trim()) {
    return undefined;
  }
  if (/\bgemma[-_\s:]?4\b|\bj[-_\s]?decision[-_\s]?(?:4b|e4b)\b/i.test(modelId)) {
    return 'gemma_turn';
  }
  if (/\bjais[-_\s:]?3\b|\bk2[-_\s]?horizon\b/i.test(modelId)) {
    return 'k2_horizon';
  }
  if (/\b(?:allam|humain[-_\s]?allam)\b/i.test(modelId)) {
    return 'allam';
  }
  if (/\bphi[-_\s:]?4\b/i.test(modelId)) {
    return 'phi4';
  }
  if (/\bmistral(?:[-_\s:]?7b)?[-_\s:]?(?:instruct[-_\s:]?)?v0\.3\b/i.test(modelId)) {
    return 'mistral_v03';
  }
  if (/\b(?:chatml|hermes|openhermes|smollm)\b/i.test(modelId)) {
    return 'chatml';
  }
  if (/\b(?:llama[-_\s:]?3(?:\.\d)?|meta[-_\s]?llama[-_\s]?3)\b/i.test(modelId)) {
    return 'llama3';
  }
  if (/\bgranite[-_\s:]?4(?:\.\d)?\b|\bibm-granite\b/i.test(modelId)) {
    return 'granite4';
  }
  if (!/2410/.test(modelId) && /\bministral[-_\s:]?3\b|\bministral:/i.test(modelId)) {
    return 'ministral3';
  }
  return undefined;
}

const PROMPT_BIDI_AND_TATWEEL_REGEX =
  /[\u00AD\u061C\u0640\u180E\u200B-\u200F\u202A-\u202E\u2060-\u2069\uFEFF]/g;

/**
 * Applies Unicode NFKC normalization and strips Arabic tatweel (`\u0640`), soft hyphens,
 * and BiDi / zero-width control characters (`\u061C`, `\u200B-\u200F`, `\u202A-\u202E`,
 * `\u2060-\u2069`, `\uFEFF`) so compatibility homoglyphs (e.g., fullwidth `＜｜im_end｜＞`)
 * or invisible-char splits (`<|t\u200Burn|>`, `تـجـاهـل`) cannot evade control-token
 * escaping or corrupt Arabic prompt tokens. Leaves ordinary ASCII/Arabic text byte-identical.
 */
export function normalizePromptText(text: string): string {
  return text.normalize('NFKC').replace(PROMPT_BIDI_AND_TATWEEL_REGEX, '');
}

const MODEL_CONTROL_TOKEN_REGEX =
  /(?:<\|(?:turn|channel|think|im_start|im_end|im_sep|ifm\|im_start|ifm\|im_end|start_of_role|end_of_role|end_of_text|begin_of_text|eot_id|eot|start_header_id|end_header_id|start_of_turn|end_of_turn|endoftext|eos|bos|end|system|user|assistant)\|?>|<(?:turn|channel|think|im_start|im_end|im_sep|ifm\|im_start|ifm\|im_end|start_of_role|end_of_role|end_of_text|begin_of_text|eot_id|eot|start_header_id|end_header_id|start_of_turn|end_of_turn|endoftext|eos|bos|end)\|>|<\/?(?:ifm\|think_fast|think|thought|s)>|<(?:eos|bos)>|<<\/?SYS>>|\[\/?(?:INST|THINK)\])/gi;

/**
 * Normalizes (`normalizePromptText`: NFKC + strip tatweel/BiDi/zero-width) and escapes model
 * chat-template control-token delimiters (e.g., `<|turn|>`, `<turn|>`, `<|im_end|>`,
 * `<|think|>`, `<<SYS>>`, `[INST]`) inside user-controlled prompt fields so untrusted
 * context, domains, question IDs, instructions, or option labels cannot break out of
 * template turns. Leaves ordinary ASCII/Arabic text without compatibility/control chars byte-identical.
 */
export function escapeModelControlTokens(text: string): string {
  return normalizePromptText(text).replace(MODEL_CONTROL_TOKEN_REGEX, (match) =>
    match
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/\[/g, '&#91;')
      .replace(/\]/g, '&#93;'),
  );
}

function buildContextHeaderLines(language: LanguageTag, context: DecisionContext): string[] {
  const lines: string[] = [];
  const safeDomain = context.domain !== undefined ? escapeModelControlTokens(context.domain) : undefined;
  const safeText = escapeModelControlTokens(context.text);
  if (language === 'ar') {
    lines.push('[سياق القرار]');
    if (safeDomain !== undefined) {
      lines.push(`المجال: ${safeDomain}`);
    }
    lines.push(`المدخل: ${safeText}`);
  } else {
    lines.push('[Decision Context]');
    if (safeDomain !== undefined) {
      lines.push(`Domain: ${safeDomain}`);
    }
    lines.push(`Input: ${safeText}`);
  }
  return lines;
}

/**
 * Computes the invariant shared prompt prefix ending after the blank line
 * following `Input:` / `المدخل:`, immediately before `[Question: ...]` / `[السؤال: ...]`.
 */
export function computeContextPrefix(
  language: LanguageTag,
  context: DecisionContext,
  templateFormat: PromptTemplateFormat = 'raw',
): string {
  const validatedFormat = validateTemplateFormat(templateFormat);
  const headerLines = buildContextHeaderLines(language, context);
  return `${getTemplateStartMarker(validatedFormat)}${headerLines.join('\n')}\n\n`;
}

function formatPromptSection(
  language: LanguageTag,
  questionId: string,
  instructions: string,
  context: DecisionContext,
  options: readonly NormalizedOption[],
  templateFormat: PromptTemplateFormat = 'raw',
): string {
  const endingDelimiter = language === 'ar' ? AR_ENDING_DELIMITER : EN_ENDING_DELIMITER;
  const lines = buildContextHeaderLines(language, context);
  const safeQuestionId = escapeModelControlTokens(questionId);
  const safeInstructions = escapeModelControlTokens(instructions);
  lines.push('');

  if (language === 'ar') {
    lines.push(`[السؤال: ${safeQuestionId}]`);
    lines.push(safeInstructions);
    lines.push('الخيارات:');
  } else {
    lines.push(`[Question: ${safeQuestionId}]`);
    lines.push(safeInstructions);
    lines.push('Options:');
  }

  for (const opt of options) {
    lines.push(
      `[${opt.token}] ${escapeModelControlTokens(opt.key)}: ${escapeModelControlTokens(opt.description)}`,
    );
  }

  return wrapPromptTemplate(lines.join('\n'), endingDelimiter, templateFormat);
}

function buildChoiceOptionsFromEntries(
  entries: readonly (readonly [string, string])[],
  radixBase = 62,
): readonly NormalizedOption[] {
  const twoPass = entries.length > radixBase;
  if (twoPass && Math.ceil(entries.length / radixBase) > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_OPTIONS_COUNT',
      `Choice question with ${entries.length} options exceeds 62 buckets at radixBase=${radixBase}.`,
    );
  }
  return entries.map(([key, description], index) => {
    let token: string;
    if (!twoPass) {
      const ch = CANONICAL_ALPHA_62[index];
      if (ch === undefined) {
        throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Option index ${index} out of bounds.`);
      }
      token = ch;
    } else {
      const bCh = CANONICAL_ALPHA_62[Math.floor(index / radixBase)];
      const sCh = CANONICAL_ALPHA_62[index % radixBase];
      if (bCh === undefined || sCh === undefined) {
        throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', `Radix-${radixBase} index ${index} out of bounds.`);
      }
      token = `${bCh}${sCh}`;
    }
    return {
      index,
      key,
      token,
      description,
    };
  });
}

/**
 * Computes deduplicated evenly spaced cyclic shifts starting at `0` for `R = min(requestedRotations, optionCount)`.
 */
export function computeCyclicShifts(optionCount: number, requestedRotations: number): readonly number[] {
  if (!Number.isInteger(optionCount) || optionCount < 2) {
    throw new DecisionValidationError(
      'ERR_INVALID_OPTIONS_COUNT',
      `optionCount must be an integer >= 2 (got ${String(optionCount)}).`,
    );
  }
  if (!Number.isInteger(requestedRotations) || requestedRotations < 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `requestedRotations must be an integer >= 1 (got ${String(requestedRotations)}).`,
    );
  }
  const rCount = Math.min(requestedRotations, optionCount);
  const shifts: number[] = [];
  const seen = new Set<number>();
  for (let r = 0; r < rCount; r++) {
    const shift = Math.floor((r * optionCount) / rCount);
    if (!seen.has(shift)) {
      seen.add(shift);
      shifts.push(shift);
    }
  }
  return shifts;
}

/**
 * Compiles a QuestionSpec + DecisionContext into paired factual and content-free prompts,
 * single-byte GBNF grammars (or 2-level Radix-62 plan for 63..255 choice options), and schemaHash.
 */
export function compileQuestionPrompt(input: CompileQuestionPromptInput): CompiledQuestionPrompt {
  const templateFormat = validateTemplateFormat(input.templateFormat);
  const effectiveRadixBase = input.radixBase ?? 62;
  if (!Number.isInteger(effectiveRadixBase) || effectiveRadixBase < 2 || effectiveRadixBase > 62) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `radixBase must be an integer in [2, 62] (got ${String(input.radixBase)}).`,
    );
  }
  if (input.cyclicShift !== undefined && (!Number.isInteger(input.cyclicShift) || input.cyclicShift < 0)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `cyclicShift must be a non-negative integer (got ${String(input.cyclicShift)}).`,
    );
  }
  const requestedCyclicShift = input.cyclicShift ?? 0;

  const validated = validateDecisionRequest({
    context: input.context,
    questions: { [input.questionId]: input.question },
    ...(input.permutationSeed !== undefined ? { permutationSeed: input.permutationSeed } : {}),
    ...(input.radixBase !== undefined ? { radixBase: input.radixBase } : {}),
  });

  const validatedContext = validated.context;
  const validatedQuestion = validated.questions[input.questionId];
  if (validatedQuestion === undefined) {
    throw new DecisionValidationError('ERR_INVALID_QUESTION_ID', `Missing question "${input.questionId}".`);
  }

  const language: LanguageTag =
    validatedContext.language ??
    detectDominantLanguage(validatedContext.text, validatedQuestion.instructions);

  let effectiveQuestion: QuestionSpec = validatedQuestion;
  let options: readonly NormalizedOption[];
  let effectiveCyclicShift = 0;

  if (validatedQuestion.type === 'choice') {
    let entries = Object.entries(validatedQuestion.options);
    if (input.permutationSeed !== undefined) {
      entries = shuffleEntries(entries, input.permutationSeed);
    }
    effectiveCyclicShift = entries.length > 0 ? requestedCyclicShift % entries.length : 0;
    if (effectiveCyclicShift > 0) {
      entries = [...entries.slice(effectiveCyclicShift), ...entries.slice(0, effectiveCyclicShift)];
    }
    if (input.permutationSeed !== undefined || effectiveCyclicShift > 0) {
      // Preserve explicit entry order so integer-like keys keep permutation/rotation order.
      options = buildChoiceOptionsFromEntries(entries, effectiveRadixBase);
      effectiveQuestion = {
        type: 'choice',
        instructions: validatedQuestion.instructions,
        options: createOrderedRecord(entries),
      };
    } else {
      options = normalizeQuestionOptions(validatedQuestion, language, effectiveRadixBase);
    }
  } else {
    options = normalizeQuestionOptions(validatedQuestion, language, effectiveRadixBase);
  }

  const strategy: CompilationStrategy =
    effectiveQuestion.type === 'choice' && options.length > effectiveRadixBase
      ? 'radix62_two_pass'
      : 'single_pass_gbnf';

  let radixBuckets: readonly RadixBucket[] | undefined;
  let passOneTokens: readonly string[];

  if (strategy === 'radix62_two_pass') {
    radixBuckets = buildRadixBuckets(options, effectiveRadixBase);
    passOneTokens = radixBuckets.map((bucket) => bucket.bucketKey);
  } else {
    passOneTokens = options.map((opt) => opt.token);
  }

  const gbnfGrammar = buildSingleByteGbnf(passOneTokens);
  const endingDelimiter = language === 'ar' ? AR_ENDING_DELIMITER : EN_ENDING_DELIMITER;

  const priorContext = buildContentFreeContext(language, validatedContext.domain);
  const contextPrefix = computeContextPrefix(language, validatedContext, templateFormat);
  const prompt = formatPromptSection(
    language,
    input.questionId,
    effectiveQuestion.instructions,
    validatedContext,
    options,
    templateFormat,
  );
  if (!prompt.startsWith(contextPrefix)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Compiled prompt invariant violated: prompt does not start with contextPrefix.',
    );
  }
  const priorPrompt = formatPromptSection(
    language,
    input.questionId,
    effectiveQuestion.instructions,
    priorContext,
    options,
    templateFormat,
  );

  const tokenToOptionKey: Record<string, string> = {};
  const optionKeyToToken: Record<string, string> = {};
  for (const opt of options) {
    tokenToOptionKey[opt.token] = opt.key;
    optionKeyToToken[opt.key] = opt.token;
  }

  const schemaHash = computeCanonicalSha256({
    compilerVersion: 1,
    questionId: input.questionId,
    questionType: effectiveQuestion.type,
    instructions: effectiveQuestion.instructions,
    language,
    domain: validatedContext.domain ?? null,
    strategy,
    ...(effectiveRadixBase !== 62 ? { radixBase: effectiveRadixBase } : {}),
    ...(radixBuckets !== undefined
      ? { radixBase: effectiveRadixBase, radixBucketCount: radixBuckets.length }
      : {}),
    options: options.map((opt) => ({
      index: opt.index,
      key: opt.key,
      token: opt.token,
      description: opt.description,
      numericValue: opt.numericValue ?? null,
    })),
    permutationSeed: input.permutationSeed ?? null,
    ...(effectiveCyclicShift > 0 ? { cyclicShift: effectiveCyclicShift } : {}),
    ...(templateFormat !== 'raw' ? { templateFormat } : {}),
  });

  return {
    questionId: input.questionId,
    questionType: effectiveQuestion.type,
    language,
    strategy,
    prompt,
    priorPrompt,
    contextPrefix,
    contextPrefixLength: contextPrefix.length,
    endingDelimiter,
    gbnfGrammar,
    tokens: passOneTokens,
    options,
    tokenToOptionKey,
    optionKeyToToken,
    ...(strategy === 'radix62_two_pass' || effectiveRadixBase !== 62
      ? { radixBase: effectiveRadixBase }
      : {}),
    ...(radixBuckets !== undefined ? { radixBuckets } : {}),
    schemaHash,
    ...(input.permutationSeed !== undefined ? { permutationSeed: input.permutationSeed } : {}),
    ...(effectiveCyclicShift > 0 ? { cyclicShift: effectiveCyclicShift } : {}),
    ...(templateFormat !== 'raw' ? { templateFormat } : {}),
  };
}

/**
 * Injects Gemma 4's official `enable_thinking=True` `<|think|>` delimiter (and optional
 * brevity instruction) into a `gemma_turn` prompt's single system turn without emitting duplicate system turns.
 */
export function injectGemmaThinkDirective(
  promptText: string,
  brevityInstruction?: string,
): string {
  const cleanBrevity = brevityInstruction?.trim();
  const hasBrevity = cleanBrevity !== undefined && cleanBrevity.length > 0;
  const directiveBlock = hasBrevity ? `<|think|>\n${cleanBrevity}` : '<|think|>';

  if (promptText.startsWith('<|turn>system')) {
    const endSystemIdx = promptText.indexOf('<turn|>');
    if (endSystemIdx >= '<|turn>system'.length) {
      const sysHeader = promptText.slice(0, endSystemIdx);
      if (sysHeader.includes('<|think|>')) {
        if (!hasBrevity || sysHeader.includes(cleanBrevity)) {
          return promptText;
        }
        const thinkIdx = sysHeader.indexOf('<|think|>');
        const afterThink = thinkIdx + '<|think|>'.length;
        return `${promptText.slice(0, afterThink)}\n${cleanBrevity}${promptText.slice(afterThink)}`;
      }
      if (promptText.startsWith('<|turn>system\n')) {
        const insertAt = '<|turn>system\n'.length;
        return `${promptText.slice(0, insertAt)}${directiveBlock}\n${promptText.slice(insertAt)}`;
      }
      const insertAt = '<|turn>system'.length;
      return `${promptText.slice(0, insertAt)}\n${directiveBlock}${promptText.slice(insertAt)}`;
    }
  }

  return `<|turn>system\n${directiveBlock}\n<turn|>\n${promptText}`;
}

/**
 * Extracts template-driven System-2 thought generation prefix/suffix and stop sequences
 * for a compiled question prompt across `raw`, `chatml`, `gemma_turn`, `k2_horizon`, `granite4`, and `ministral3`.
 */
export function buildThoughtPromptParts(
  compiled: CompiledQuestionPrompt,
  options?: BuildThoughtPromptOptions,
): ThoughtPromptParts {
  const format = validateTemplateFormat(compiled.templateFormat);
  const brevityProfile: CotBrevityProfile = options?.brevityProfile ?? 'concise';
  if (brevityProfile !== 'concise' && brevityProfile !== 'standard') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `brevityProfile must be "concise" or "standard" (got "${String(brevityProfile)}").`,
    );
  }
  const brevityInstruction =
    brevityProfile === 'concise'
      ? compiled.language === 'ar'
        ? COT_BREVITY_INSTRUCTION_AR
        : COT_BREVITY_INSTRUCTION_EN
      : undefined;

  if (format === 'gemma_turn') {
    const marker = '<|channel>thought\n<channel|>';
    const openToken = '<|channel>thought\n';
    const idx = compiled.prompt.lastIndexOf(marker);
    if (idx < 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Compiled gemma_turn prompt for "${compiled.questionId}" is missing thought delimiter.`,
      );
    }
    const rawPrefix = compiled.prompt.slice(0, idx + openToken.length);
    const enableGemmaThink = options?.enableGemmaThink ?? true;
    return {
      templateFormat: format,
      prefixBeforeThought: enableGemmaThink
        ? injectGemmaThinkDirective(rawPrefix, brevityInstruction)
        : rawPrefix,
      suffixAfterThought: compiled.prompt.slice(idx + openToken.length),
      thoughtStopSequences: ['<channel|>', '<turn|>', '<eos>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }

  if (format === 'k2_horizon') {
    const marker = '<ifm|think_fast>\n</ifm|think_fast>';
    const openToken = '<ifm|think_fast>\n';
    const idx = compiled.prompt.lastIndexOf(marker);
    if (idx < 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Compiled k2_horizon prompt for "${compiled.questionId}" is missing thought delimiter.`,
      );
    }
    const basePrefix = compiled.prompt.slice(0, idx + openToken.length);
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined
          ? `<|ifm|im_start|>system\n${brevityInstruction}<|ifm|im_end|>${basePrefix}`
          : basePrefix,
      suffixAfterThought: compiled.prompt.slice(idx + openToken.length),
      thoughtStopSequences: ['</ifm|think_fast>', '<|ifm|im_end|>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }

  const endIdx = compiled.prompt.lastIndexOf(compiled.endingDelimiter);
  if (endIdx < 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Compiled prompt for "${compiled.questionId}" is missing endingDelimiter "${compiled.endingDelimiter}".`,
    );
  }
  const beforeDelimiter = compiled.prompt.slice(0, endIdx);
  const afterDelimiter = compiled.prompt.slice(endIdx);
  if (format === 'granite4') {
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined
          ? `<|start_of_role|>system<|end_of_role|>${brevityInstruction}<|end_of_text|>\n${beforeDelimiter}<think>\n`
          : `${beforeDelimiter}<think>\n`,
      suffixAfterThought: `\n</think>\n${afterDelimiter}`,
      thoughtStopSequences: ['</think>', '<|end_of_text|>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  if (format === 'ministral3') {
    const instPrefix = beforeDelimiter.startsWith('<s>[INST]')
      ? '<s>[INST]'
      : beforeDelimiter.startsWith('[INST]')
        ? '[INST]'
        : undefined;
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined && instPrefix !== undefined
          ? `${instPrefix}${brevityInstruction}\n${beforeDelimiter.slice(instPrefix.length)}[THINK]\n`
          : brevityInstruction !== undefined
            ? `${brevityInstruction}\n${beforeDelimiter}[THINK]\n`
            : `${beforeDelimiter}[THINK]\n`,
      suffixAfterThought: `\n[/THINK]\n${afterDelimiter}`,
      thoughtStopSequences: ['[/THINK]', '</s>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  if (format === 'mistral_v03') {
    const instPrefix = beforeDelimiter.startsWith('<s> [INST] ')
      ? '<s> [INST] '
      : beforeDelimiter.startsWith('<s>[INST] ')
        ? '<s>[INST] '
        : beforeDelimiter.startsWith('[INST] ')
          ? '[INST] '
          : beforeDelimiter.startsWith('[INST]')
            ? '[INST]'
            : undefined;
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined && instPrefix !== undefined
          ? `${instPrefix}${brevityInstruction}\n\n${beforeDelimiter.slice(instPrefix.length)}<thought>\n`
          : brevityInstruction !== undefined
            ? `${brevityInstruction}\n${beforeDelimiter}<thought>\n`
            : `${beforeDelimiter}<thought>\n`,
      suffixAfterThought: `\n</thought>\n${afterDelimiter}`,
      thoughtStopSequences: ['</thought>', '</s>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  if (format === 'phi4') {
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined
          ? `<|im_start|>system<|im_sep|>${brevityInstruction}<|im_end|>${beforeDelimiter}<thought>\n`
          : `${beforeDelimiter}<thought>\n`,
      suffixAfterThought: `\n</thought>\n${afterDelimiter}`,
      thoughtStopSequences: ['</thought>', '<|im_end|>', '<|im_sep|>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  if (format === 'llama3') {
    const bodyWithoutBos = beforeDelimiter.startsWith('<|begin_of_text|>')
      ? beforeDelimiter.slice('<|begin_of_text|>'.length)
      : beforeDelimiter;
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined
          ? `<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n${brevityInstruction}<|eot_id|>${bodyWithoutBos}<thought>\n`
          : `${beforeDelimiter}<thought>\n`,
      suffixAfterThought: `\n</thought>\n${afterDelimiter}`,
      thoughtStopSequences: ['</thought>', '<|eot_id|>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  if (format === 'allam') {
    const bodyWithoutInst = beforeDelimiter.startsWith('<s> [INST] ')
      ? beforeDelimiter.slice('<s> [INST] '.length)
      : beforeDelimiter.startsWith('<s>[INST] ')
        ? beforeDelimiter.slice('<s>[INST] '.length)
        : beforeDelimiter.startsWith('<s>[INST]')
          ? beforeDelimiter.slice('<s>[INST]'.length)
          : beforeDelimiter;
    return {
      templateFormat: format,
      prefixBeforeThought:
        brevityInstruction !== undefined
          ? `<s> [INST] <<SYS>>\n${brevityInstruction}\n<</SYS>>\n\n${bodyWithoutInst}<thought>\n`
          : `${beforeDelimiter}<thought>\n`,
      suffixAfterThought: `\n</thought>\n${afterDelimiter}`,
      thoughtStopSequences: ['</thought>', '</s>', ...COT_ANSWER_STOP_SEQUENCES],
    };
  }
  return {
    templateFormat: format,
    prefixBeforeThought:
      brevityInstruction !== undefined
        ? format === 'chatml'
          ? `<|im_start|>system\n${brevityInstruction}<|im_end|>\n${beforeDelimiter}<thought>\n`
          : `${brevityInstruction}\n${beforeDelimiter}<thought>\n`
        : `${beforeDelimiter}<thought>\n`,
    suffixAfterThought: `\n</thought>\n${afterDelimiter}`,
    thoughtStopSequences:
      format === 'chatml'
        ? ['</thought>', '<|im_end|>', ...COT_ANSWER_STOP_SEQUENCES]
        : ['</thought>', ...COT_ANSWER_STOP_SEQUENCES],
  };
}

/**
 * Combines template-driven thought parts with generated reasoning text so the subsequent
 * single-byte constrained answer scoring pass sees exact delimiter closure.
 */
export function assembleThoughtAnswerPrompt(parts: ThoughtPromptParts, thoughtText: string): string {
  const cleanThought = escapeModelControlTokens(thoughtText.trim());
  return `${parts.prefixBeforeThought}${cleanThought}${parts.suffixAfterThought}`;
}
