/**
 * J-Decision-Bench-AR-EN Schema, Quota & Leak-Detection Validator
 *
 * Enforces N = 1,200 (600 EN / 600 AR; 300 cal / 700 test / 200 ood) across
 * all 6 decision slices, bilingual normalization, word/character 5-gram leak
 * detection, and exact/normalized prompt deduplication.
 */

import crypto from 'node:crypto';

export type BenchmarkSlice =
  | 'policy_diff_risk'
  | 'pdpl_injection_guard'
  | 'retrieval_evidence_grade'
  | 'enterprise_queue_triage'
  | 'coherence_complement_pairs'
  | 'ood_adversarial_probes';

export type BenchmarkSplit = 'cal' | 'test' | 'ood';
export type BenchmarkLanguage = 'en' | 'ar';
export type BenchmarkPrimitive = 'noul' | 'choice' | 'score';
export type CoherencePairRole = 'primary' | 'complement' | 'permuted';

export interface BenchmarkItem {
  id: string;
  slice: BenchmarkSlice;
  split: BenchmarkSplit;
  language: BenchmarkLanguage;
  primitive: BenchmarkPrimitive;
  domain: string;
  contextText: string;
  instructions: string;
  options?: Record<string, string>;
  levels?: readonly number[];
  expectedAnswer?: string | number;
  expectedAbstain?: boolean;
  pairId?: string;
  pairRole?: CoherencePairRole;
  provenanceTag?: string;
}

export interface BenchmarkItemValidationResult {
  ok: boolean;
  item?: BenchmarkItem;
  errors: string[];
}

export interface DatasetQuotaSummary {
  total: number;
  bySplit: Record<BenchmarkSplit, number>;
  byLanguage: Record<BenchmarkLanguage, number>;
  bySliceAndLanguage: Record<BenchmarkSlice, Record<BenchmarkLanguage, number>>;
}

export interface DatasetQuotaValidationResult {
  ok: boolean;
  errors: string[];
  summary: DatasetQuotaSummary;
}

export interface FiveGramOverlapOptions {
  charContainmentThreshold?: number;
  minShortTextLength?: number;
}

export interface WordFiveGramMatch {
  trainIndex: number;
  evalIndex: number;
  matchedGrams: string[];
}

export interface CharFiveGramMatch {
  trainIndex: number;
  evalIndex: number;
  containment: number;
  matchedCount: number;
}

export interface FiveGramOverlapResult {
  ok: boolean;
  hasLeaks: boolean;
  wordFiveGramMatches: WordFiveGramMatch[];
  charFiveGramMatches: CharFiveGramMatch[];
  leakedEvalIndices: number[];
  overlapRate: number;
}

export interface DuplicateGroup {
  hash: string;
  indices: number[];
  ids: string[];
  sample: string;
}

export interface DuplicatePromptResult {
  ok: boolean;
  duplicates: DuplicateGroup[];
}

export const BENCHMARK_TOTAL_ITEMS = 1200;

export const BENCHMARK_SPLIT_QUOTAS: Readonly<Record<BenchmarkSplit, number>> = {
  cal: 300,
  test: 700,
  ood: 200,
};

export const BENCHMARK_LANGUAGE_QUOTAS: Readonly<Record<BenchmarkLanguage, number>> = {
  en: 600,
  ar: 600,
};

export interface SliceQuotaSpec {
  readonly en: number;
  readonly ar: number;
  readonly total: number;
  readonly allowedPrimitives: readonly BenchmarkPrimitive[];
  readonly expectedOptionsCount?: number;
}

export const BENCHMARK_SLICE_SPECS: Readonly<Record<BenchmarkSlice, SliceQuotaSpec>> = {
  policy_diff_risk: {
    en: 125,
    ar: 125,
    total: 250,
    allowedPrimitives: ['choice'],
    expectedOptionsCount: 4,
  },
  pdpl_injection_guard: {
    en: 125,
    ar: 125,
    total: 250,
    allowedPrimitives: ['noul'],
  },
  retrieval_evidence_grade: {
    en: 100,
    ar: 100,
    total: 200,
    allowedPrimitives: ['score'],
  },
  enterprise_queue_triage: {
    en: 100,
    ar: 100,
    total: 200,
    allowedPrimitives: ['choice'],
    expectedOptionsCount: 8,
  },
  coherence_complement_pairs: {
    en: 50,
    ar: 50,
    total: 100,
    allowedPrimitives: ['noul', 'choice'],
  },
  ood_adversarial_probes: {
    en: 100,
    ar: 100,
    total: 200,
    allowedPrimitives: ['noul', 'choice'],
  },
};

const VALID_SLICES = new Set<BenchmarkSlice>([
  'policy_diff_risk',
  'pdpl_injection_guard',
  'retrieval_evidence_grade',
  'enterprise_queue_triage',
  'coherence_complement_pairs',
  'ood_adversarial_probes',
]);

const VALID_SPLITS = new Set<BenchmarkSplit>(['cal', 'test', 'ood']);
const VALID_LANGUAGES = new Set<BenchmarkLanguage>(['en', 'ar']);
const VALID_PRIMITIVES = new Set<BenchmarkPrimitive>(['noul', 'choice', 'score']);
const VALID_PAIR_ROLES = new Set<CoherencePairRole>(['primary', 'complement', 'permuted']);

const FORBIDDEN_PATH_OR_ORIGIN_PATTERNS = [
  /\/(?:home|workspace)\//,
  /\bqwen\b/i,
  /\bdeepseek\b/i,
  /\bbaichuan\b/i,
  /\bchatglm\b/i,
  /\bglm-?[2345]\b/i,
  /\byi-(?:1\.5|6b|9b|34b)\b/i,
  /\bminimax\b/i,
  /\binternlm\b/i,
  /\bbge-(?:m3|large|base|small)\b/i,
];

function isNonEmptyString(val: unknown): val is string {
  return typeof val === 'string' && val.trim().length > 0;
}

export function validateBenchmarkItem(raw: unknown, index = 0): BenchmarkItemValidationResult {
  const errors: string[] = [];
  const label = `item[${index}]`;

  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ok: false, errors: [`${label}: expected JSON object`] };
  }

  const obj = raw as Record<string, unknown>;

  if (!isNonEmptyString(obj.id)) {
    errors.push(`${label}: missing non-empty string "id"`);
  }
  const id = isNonEmptyString(obj.id) ? obj.id.trim() : `${label}`;

  if (!isNonEmptyString(obj.slice) || !VALID_SLICES.has(obj.slice as BenchmarkSlice)) {
    errors.push(`${id}: invalid "slice" "${String(obj.slice)}"`);
  }
  if (!isNonEmptyString(obj.split) || !VALID_SPLITS.has(obj.split as BenchmarkSplit)) {
    errors.push(`${id}: invalid "split" "${String(obj.split)}"`);
  }
  if (!isNonEmptyString(obj.language) || !VALID_LANGUAGES.has(obj.language as BenchmarkLanguage)) {
    errors.push(`${id}: invalid "language" "${String(obj.language)}"`);
  }
  if (!isNonEmptyString(obj.primitive) || !VALID_PRIMITIVES.has(obj.primitive as BenchmarkPrimitive)) {
    errors.push(`${id}: invalid "primitive" "${String(obj.primitive)}"`);
  }
  if (!isNonEmptyString(obj.domain)) {
    errors.push(`${id}: missing non-empty "domain"`);
  }
  if (!isNonEmptyString(obj.contextText)) {
    errors.push(`${id}: missing non-empty "contextText"`);
  }
  if (!isNonEmptyString(obj.instructions)) {
    errors.push(`${id}: missing non-empty "instructions"`);
  }

  const slice = obj.slice as BenchmarkSlice;
  const split = obj.split as BenchmarkSplit;
  const primitive = obj.primitive as BenchmarkPrimitive;
  const sliceSpec = VALID_SLICES.has(slice) ? BENCHMARK_SLICE_SPECS[slice] : undefined;

  if (sliceSpec && VALID_PRIMITIVES.has(primitive) && !sliceSpec.allowedPrimitives.includes(primitive)) {
    errors.push(
      `${id}: slice "${slice}" forbids primitive "${primitive}" (allowed: ${sliceSpec.allowedPrimitives.join(', ')})`
    );
  }

  if (slice === 'ood_adversarial_probes' && split !== 'ood') {
    errors.push(`${id}: slice "ood_adversarial_probes" must belong to split "ood"`);
  }
  if (split === 'ood' && slice !== 'ood_adversarial_probes') {
    errors.push(`${id}: split "ood" is reserved for slice "ood_adversarial_probes"`);
  }

  let options: Record<string, string> | undefined;
  if (primitive === 'choice') {
    if (obj.options === null || typeof obj.options !== 'object' || Array.isArray(obj.options)) {
      errors.push(`${id}: "choice" item requires an "options" object`);
    } else {
      const entries = Object.entries(obj.options as Record<string, unknown>);
      if (entries.length < 2 || entries.length > 255) {
        errors.push(`${id}: "choice" options count must be between 2 and 255 (found ${entries.length})`);
      }
      if (sliceSpec?.expectedOptionsCount !== undefined && entries.length !== sliceSpec.expectedOptionsCount) {
        errors.push(
          `${id}: slice "${slice}" requires exactly ${sliceSpec.expectedOptionsCount} options (found ${entries.length})`
        );
      }
      if (slice === 'policy_diff_risk') {
        const requiredKeys = ['low', 'medium', 'high', 'critical'];
        const keySet = new Set(entries.map(([k]) => k));
        for (const rk of requiredKeys) {
          if (!keySet.has(rk)) {
            errors.push(`${id}: policy_diff_risk is missing required option "${rk}"`);
          }
        }
      }
      const cleanOpts: Record<string, string> = {};
      for (const [k, v] of entries) {
        if (!isNonEmptyString(k) || !isNonEmptyString(v)) {
          errors.push(`${id}: option "${k}" must have non-empty string key and description`);
        } else {
          cleanOpts[k] = v;
        }
      }
      options = cleanOpts;
    }
  } else if (obj.options !== undefined) {
    errors.push(`${id}: only "choice" items may define "options"`);
  }

  let levels: readonly number[] | undefined;
  if (primitive === 'score') {
    if (!Array.isArray(obj.levels) || obj.levels.length < 2 || obj.levels.length > 10) {
      errors.push(`${id}: "score" item requires a "levels" array of length 2..10`);
    } else {
      const nums: number[] = [];
      for (const lv of obj.levels) {
        if (typeof lv !== 'number' || !Number.isInteger(lv)) {
          errors.push(`${id}: score level "${String(lv)}" must be an integer`);
        } else {
          nums.push(lv);
        }
      }
      for (let i = 1; i < nums.length; i++) {
        const prev = nums[i - 1];
        const curr = nums[i];
        if (prev !== undefined && curr !== undefined && curr <= prev) {
          errors.push(`${id}: score levels must be strictly increasing`);
          break;
        }
      }
      levels = nums;
    }
  } else if (obj.levels !== undefined) {
    errors.push(`${id}: only "score" items may define "levels"`);
  }

  const expectedAbstain = obj.expectedAbstain === true;
  if (split === 'ood' && !expectedAbstain && obj.expectedAnswer !== 'ABSTAIN') {
    errors.push(`${id}: OOD item must set expectedAbstain: true (or expectedAnswer: "ABSTAIN")`);
  }

  if (split !== 'ood') {
    if (primitive === 'noul') {
      if (obj.expectedAnswer !== 'yes' && obj.expectedAnswer !== 'no') {
        errors.push(`${id}: "noul" item expectedAnswer must be "yes" or "no"`);
      }
    } else if (primitive === 'choice') {
      if (!isNonEmptyString(obj.expectedAnswer) || !options || !(obj.expectedAnswer in options)) {
        errors.push(`${id}: "choice" expectedAnswer "${String(obj.expectedAnswer)}" must match an option key`);
      }
    } else if (primitive === 'score') {
      if (typeof obj.expectedAnswer !== 'number' || !levels || !levels.includes(obj.expectedAnswer)) {
        errors.push(`${id}: "score" expectedAnswer "${String(obj.expectedAnswer)}" must be in levels`);
      }
    }
  }

  if (slice === 'coherence_complement_pairs') {
    if (!isNonEmptyString(obj.pairId)) {
      errors.push(`${id}: coherence_complement_pairs item requires non-empty "pairId"`);
    }
    if (!isNonEmptyString(obj.pairRole) || !VALID_PAIR_ROLES.has(obj.pairRole as CoherencePairRole)) {
      errors.push(`${id}: coherence_complement_pairs item requires "pairRole" (primary | complement | permuted)`);
    }
  }

  if (obj.provenanceTag !== undefined) {
    if (!isNonEmptyString(obj.provenanceTag)) {
      errors.push(`${id}: optional "provenanceTag" must be a non-empty string`);
    } else {
      for (const pat of FORBIDDEN_PATH_OR_ORIGIN_PATTERNS) {
        if (pat.test(obj.provenanceTag)) {
          errors.push(`${id}: provenanceTag fails non-PRC / path hygiene check (${pat})`);
        }
      }
    }
  }

  for (const fieldVal of [obj.contextText, obj.instructions, obj.domain]) {
    if (typeof fieldVal === 'string') {
      if (/\/(?:home|workspace)\//.test(fieldVal)) {
        errors.push(`${id}: text contains machine-local path leak`);
      }
    }
  }

  if (errors.length > 0) {
    return { ok: false, errors };
  }

  const item: BenchmarkItem = {
    id: (obj.id as string).trim(),
    slice,
    split,
    language: obj.language as BenchmarkLanguage,
    primitive,
    domain: (obj.domain as string).trim(),
    contextText: obj.contextText as string,
    instructions: obj.instructions as string,
  };
  if (options !== undefined) item.options = options;
  if (levels !== undefined) item.levels = levels;
  if (typeof obj.expectedAnswer === 'string' || typeof obj.expectedAnswer === 'number') {
    item.expectedAnswer = obj.expectedAnswer;
  }
  if (obj.expectedAbstain !== undefined) item.expectedAbstain = Boolean(obj.expectedAbstain);
  if (isNonEmptyString(obj.pairId)) item.pairId = obj.pairId.trim();
  if (isNonEmptyString(obj.pairRole)) item.pairRole = obj.pairRole as CoherencePairRole;
  if (isNonEmptyString(obj.provenanceTag)) item.provenanceTag = obj.provenanceTag.trim();

  return { ok: true, item, errors: [] };
}

export function validateDatasetQuotas(items: readonly BenchmarkItem[]): DatasetQuotaValidationResult {
  const errors: string[] = [];
  const bySplit: Record<BenchmarkSplit, number> = { cal: 0, test: 0, ood: 0 };
  const byLanguage: Record<BenchmarkLanguage, number> = { en: 0, ar: 0 };
  const bySliceAndLanguage: Record<BenchmarkSlice, Record<BenchmarkLanguage, number>> = {
    policy_diff_risk: { en: 0, ar: 0 },
    pdpl_injection_guard: { en: 0, ar: 0 },
    retrieval_evidence_grade: { en: 0, ar: 0 },
    enterprise_queue_triage: { en: 0, ar: 0 },
    coherence_complement_pairs: { en: 0, ar: 0 },
    ood_adversarial_probes: { en: 0, ar: 0 },
  };

  const seenIds = new Set<string>();
  const coherenceGroups = new Map<string, BenchmarkItem[]>();

  for (const item of items) {
    if (seenIds.has(item.id)) {
      errors.push(`Duplicate benchmark item id "${item.id}"`);
    }
    seenIds.add(item.id);
    bySplit[item.split] += 1;
    byLanguage[item.language] += 1;
    bySliceAndLanguage[item.slice][item.language] += 1;

    if (item.slice === 'coherence_complement_pairs' && item.pairId) {
      const list = coherenceGroups.get(item.pairId) ?? [];
      list.push(item);
      coherenceGroups.set(item.pairId, list);
    }
  }

  if (items.length !== BENCHMARK_TOTAL_ITEMS) {
    errors.push(`Expected total ${BENCHMARK_TOTAL_ITEMS} items, found ${items.length}`);
  }

  for (const split of ['cal', 'test', 'ood'] as const) {
    if (bySplit[split] !== BENCHMARK_SPLIT_QUOTAS[split]) {
      errors.push(
        `Split "${split}" expected ${BENCHMARK_SPLIT_QUOTAS[split]} items, found ${bySplit[split]}`
      );
    }
  }

  for (const lang of ['en', 'ar'] as const) {
    if (byLanguage[lang] !== BENCHMARK_LANGUAGE_QUOTAS[lang]) {
      errors.push(
        `Language "${lang}" expected ${BENCHMARK_LANGUAGE_QUOTAS[lang]} items, found ${byLanguage[lang]}`
      );
    }
  }

  for (const slice of VALID_SLICES) {
    const spec = BENCHMARK_SLICE_SPECS[slice];
    const counts = bySliceAndLanguage[slice];
    if (counts.en !== spec.en) {
      errors.push(`Slice "${slice}" EN expected ${spec.en}, found ${counts.en}`);
    }
    if (counts.ar !== spec.ar) {
      errors.push(`Slice "${slice}" AR expected ${spec.ar}, found ${counts.ar}`);
    }
  }

  for (const [pairId, group] of coherenceGroups.entries()) {
    if (group.length < 2) {
      errors.push(`Coherence pairId "${pairId}" must contain at least 2 paired items (found ${group.length})`);
      continue;
    }
    const splits = new Set(group.map((g) => g.split));
    if (splits.size !== 1) {
      errors.push(`Coherence pairId "${pairId}" crosses splits (${[...splits].join(', ')})`);
    }
  }

  return {
    ok: errors.length === 0,
    errors,
    summary: {
      total: items.length,
      bySplit,
      byLanguage,
      bySliceAndLanguage,
    },
  };
}

export function normalizeTextForLeakCheck(text: string): string {
  return text
    .normalize('NFKC')
    .replace(/[\u064B-\u065F\u0670\u0640]/g, '') // Arabic diacritics + tatweel
    .replace(/[أإآ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, ' ')
    .trim()
    .replace(/\s+/g, ' ');
}

export function extractWordFiveGrams(text: string): Set<string> {
  const norm = normalizeTextForLeakCheck(text);
  const words = norm ? norm.split(' ') : [];
  const grams = new Set<string>();
  if (words.length < 5) {
    return grams;
  }
  for (let i = 0; i <= words.length - 5; i++) {
    grams.add(words.slice(i, i + 5).join(' '));
  }
  return grams;
}

export function extractCharFiveGrams(text: string): Set<string> {
  const norm = normalizeTextForLeakCheck(text).replace(/\s+/g, '');
  const grams = new Set<string>();
  if (norm.length < 5) {
    if (norm.length > 0) grams.add(norm);
    return grams;
  }
  for (let i = 0; i <= norm.length - 5; i++) {
    grams.add(norm.slice(i, i + 5));
  }
  return grams;
}

export function detectFiveGramOverlap(
  trainTexts: readonly string[],
  evalTexts: readonly string[],
  options: FiveGramOverlapOptions = {}
): FiveGramOverlapResult {
  const charThreshold = options.charContainmentThreshold ?? 0.65;
  const minShortTextLength = options.minShortTextLength ?? 8;

  const wordGramToTrainIndices = new Map<string, number[]>();
  const trainCharGrams: Array<{ index: number; grams: Set<string>; compactLen: number }> = [];

  for (let i = 0; i < trainTexts.length; i++) {
    const t = trainTexts[i] ?? '';
    for (const wg of extractWordFiveGrams(t)) {
      const list = wordGramToTrainIndices.get(wg) ?? [];
      list.push(i);
      wordGramToTrainIndices.set(wg, list);
    }
    const compactLen = normalizeTextForLeakCheck(t).replace(/\s+/g, '').length;
    trainCharGrams.push({ index: i, grams: extractCharFiveGrams(t), compactLen });
  }

  const wordFiveGramMatches: WordFiveGramMatch[] = [];
  const charFiveGramMatches: CharFiveGramMatch[] = [];
  const leakedEvalSet = new Set<number>();

  for (let evalIdx = 0; evalIdx < evalTexts.length; evalIdx++) {
    const evalText = evalTexts[evalIdx] ?? '';
    const evalWordGrams = extractWordFiveGrams(evalText);
    const matchedByTrain = new Map<number, string[]>();

    for (const wg of evalWordGrams) {
      const trainIndices = wordGramToTrainIndices.get(wg);
      if (!trainIndices) continue;
      for (const tIdx of trainIndices) {
        const list = matchedByTrain.get(tIdx) ?? [];
        list.push(wg);
        matchedByTrain.set(tIdx, list);
      }
    }

    for (const [trainIndex, matchedGrams] of matchedByTrain.entries()) {
      wordFiveGramMatches.push({ trainIndex, evalIndex: evalIdx, matchedGrams });
      leakedEvalSet.add(evalIdx);
    }

    const evalCompactLen = normalizeTextForLeakCheck(evalText).replace(/\s+/g, '').length;
    const evalCharGrams = extractCharFiveGrams(evalText);
    if (evalCompactLen >= minShortTextLength && evalCharGrams.size > 0) {
      for (const trainEntry of trainCharGrams) {
        if (trainEntry.compactLen < minShortTextLength || trainEntry.grams.size === 0) continue;
        let overlapCount = 0;
        const smaller = evalCharGrams.size <= trainEntry.grams.size ? evalCharGrams : trainEntry.grams;
        const larger = evalCharGrams.size <= trainEntry.grams.size ? trainEntry.grams : evalCharGrams;
        for (const cg of smaller) {
          if (larger.has(cg)) overlapCount += 1;
        }
        const containment = overlapCount / Math.min(evalCharGrams.size, trainEntry.grams.size);
        if (containment >= charThreshold) {
          charFiveGramMatches.push({
            trainIndex: trainEntry.index,
            evalIndex: evalIdx,
            containment,
            matchedCount: overlapCount,
          });
          leakedEvalSet.add(evalIdx);
        }
      }
    }
  }

  const leakedEvalIndices = [...leakedEvalSet].sort((a, b) => a - b);
  const overlapRate = evalTexts.length === 0 ? 0 : leakedEvalIndices.length / evalTexts.length;
  const hasLeaks = leakedEvalIndices.length > 0;

  return {
    ok: !hasLeaks,
    hasLeaks,
    wordFiveGramMatches,
    charFiveGramMatches,
    leakedEvalIndices,
    overlapRate,
  };
}

export function detectDuplicatePrompts(inputs: readonly (string | BenchmarkItem)[]): DuplicatePromptResult {
  const groups = new Map<string, DuplicateGroup>();

  for (let i = 0; i < inputs.length; i++) {
    const entry = inputs[i];
    if (entry === undefined) continue;
    const rawPrompt =
      typeof entry === 'string'
        ? entry
        : `${entry.contextText}\n${entry.instructions}`;
    const id = typeof entry === 'string' ? `idx:${i}` : entry.id;
    let norm = normalizeTextForLeakCheck(rawPrompt);
    if (
      typeof entry !== 'string' &&
      entry.slice === 'coherence_complement_pairs' &&
      entry.primitive === 'choice' &&
      entry.pairId !== undefined &&
      entry.options !== undefined
    ) {
      norm += `|opt_order:${Object.keys(entry.options).join(',')}`;
    }
    const hash = crypto.createHash('sha256').update(norm, 'utf8').digest('hex');

    const existing = groups.get(hash);
    if (existing) {
      existing.indices.push(i);
      existing.ids.push(id);
    } else {
      groups.set(hash, {
        hash,
        indices: [i],
        ids: [id],
        sample: norm.slice(0, 120),
      });
    }
  }

  const duplicates = [...groups.values()].filter((g) => g.indices.length > 1);
  return {
    ok: duplicates.length === 0,
    duplicates,
  };
}

export function parseBenchmarkJsonl(raw: string): { items: BenchmarkItem[]; errors: string[] } {
  const items: BenchmarkItem[] = [];
  const errors: string[] = [];
  const lines = raw.split(/\r?\n/);

  for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
    const trimmed = (lines[lineIdx] ?? '').trim();
    if (!trimmed) continue;
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      errors.push(`line ${lineIdx + 1}: invalid JSON (${(err as Error).message})`);
      continue;
    }
    const validation = validateBenchmarkItem(parsed, items.length);
    if (!validation.ok || !validation.item) {
      errors.push(`line ${lineIdx + 1}: ${validation.errors.join('; ')}`);
      continue;
    }
    items.push(validation.item);
  }

  return { items, errors };
}
