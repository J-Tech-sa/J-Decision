import {
  computeEffectiveSampleSize,
  computeRecencyWeights,
} from './calibration.ts';
import {
  computeCanonicalSha256,
  DecisionValidationError,
  type LanguageTag,
  type QuestionPrimitiveType,
} from './schema.ts';

export type ConformalMethod = 'lac' | 'raps';

export type ConformalCardinalityBucket = 'k2' | 'k3_8' | 'score_k5' | 'k9_plus';

export function getConformalCardinalityBucket(
  numClasses: number,
  questionType?: QuestionPrimitiveType,
): ConformalCardinalityBucket {
  if (!Number.isInteger(numClasses) || numClasses < 2) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `Cardinality bucket requires integer numClasses >= 2 (got ${String(numClasses)}).`,
    );
  }
  if (questionType === 'score' && numClasses === 5) {
    return 'score_k5';
  }
  if (numClasses === 2) {
    return 'k2';
  }
  if (numClasses <= 8) {
    return 'k3_8';
  }
  return 'k9_plus';
}

const CONFORMAL_CARDINALITY_BUCKETS: readonly ConformalCardinalityBucket[] = [
  'k2',
  'k3_8',
  'score_k5',
  'k9_plus',
];

export interface ConformalCalibrationSample {
  readonly probabilities: readonly number[];
  readonly labelIndex: number;
  readonly language: LanguageTag;
  readonly questionType?: QuestionPrimitiveType;
  readonly classKey?: string;
  readonly timestampIso?: string;
  readonly weight?: number;
}

export interface AsymmetricRiskCalibrationSample {
  readonly allowConfidence: number;
  readonly isFalseAllow: boolean;
  readonly isOod?: boolean;
}

export interface AsymmetricRiskConfig {
  readonly maxFalseAllowRate: number;
  readonly delta?: number;
  readonly threshold?: number;
  readonly calibratedUpperBound?: number;
}

export interface AsymmetricRiskFitOptions {
  readonly maxFalseAllowRate: number;
  readonly delta?: number;
  readonly candidateGrid?: readonly number[];
}

export interface AsymmetricRiskFitResult {
  readonly maxFalseAllowRate: number;
  readonly delta: number;
  readonly threshold: number;
  readonly feasible: boolean;
  readonly minZeroErrorSamples: number;
  readonly allowedCount: number;
  readonly falseAllowCount: number;
  readonly totalCount: number;
  readonly allowCoverage: number;
  readonly empiricalFalseAllowRate: number | null;
  readonly upperFalseAllowBound: number;
}

export interface SplitConformalAsymmetricRiskOptions {
  readonly maxFalseAllowRate: number;
  readonly delta?: number;
  readonly allowClassKeys?: readonly string[];
  readonly allowClassIndices?: readonly number[];
}

export interface SplitConformalOptions {
  readonly alpha?: number;
  readonly method?: ConformalMethod;
  readonly rapsLambda?: number;
  readonly rapsKReg?: number;
  readonly minLanguageSamples?: number;
  readonly stratifyByCardinality?: boolean;
  readonly alphaByClass?: Readonly<Record<string, number>>;
  readonly asymmetricRisk?: SplitConformalAsymmetricRiskOptions;
  readonly singletonConfidenceDelta?: number;
  readonly halfLifeDays?: number;
  readonly referenceTimestampIso?: string;
}

export interface ArtifactDiagnostics {
  readonly warnings: readonly string[];
}

export interface SplitConformalArtifact {
  readonly schemaVersion: 1;
  readonly method: ConformalMethod;
  readonly alpha: number;
  readonly rapsLambda: number;
  readonly rapsKReg: number;
  readonly minLanguageSamples: number;
  readonly globalQuantile: number;
  readonly languageQuantiles: Partial<Record<LanguageTag, number>>;
  readonly languageCounts: Partial<Record<LanguageTag, number>>;
  readonly cardinalityQuantiles?: Partial<Record<ConformalCardinalityBucket, number>>;
  readonly cardinalityCounts?: Partial<Record<ConformalCardinalityBucket, number>>;
  readonly languageCardinalityQuantiles?: Partial<
    Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
  >;
  readonly languageCardinalityCounts?: Partial<
    Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
  >;
  readonly alphaByClass?: Readonly<Record<string, number>>;
  readonly classQuantiles?: Readonly<Record<string, number>>;
  readonly classCounts?: Readonly<Record<string, number>>;
  readonly languageClassQuantiles?: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
  readonly languageClassCounts?: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
  readonly asymmetricRisk?: AsymmetricRiskFitResult;
  readonly singletonConfidenceThreshold?: number;
  readonly halfLifeDays?: number;
  readonly referenceTimestampIso?: string;
  readonly effectiveSampleSize?: number;
  readonly languageEffectiveSampleSizes?: Partial<Record<LanguageTag, number>>;
  readonly totalSamples: number;
  readonly empiricalCoverageOob: number;
  readonly diagnostics?: ArtifactDiagnostics;
  readonly artifactSha256: string;
}

export interface BuildConformalSetInput {
  readonly probabilities: readonly number[];
  readonly optionKeys: readonly string[];
  readonly language: LanguageTag;
  readonly questionType: QuestionPrimitiveType;
  readonly quantiles: SplitConformalArtifact;
  readonly numericLevels?: readonly number[];
  /** Allows returning `[]` on extreme nonconformity when `alphaByClass` is absent (default `false`). */
  readonly allowEmptySet?: boolean;
}

export interface ConformalPredictionSetResult {
  readonly conformalSet: readonly string[];
  readonly includedIndices: readonly number[];
  readonly isSingleton: boolean;
  readonly emptyFallbackUsed?: boolean;
  readonly nonconformityCut: number;
  readonly classNonconformityCuts?: Readonly<Record<string, number>>;
  readonly method: ConformalMethod;
  readonly alpha: number;
  readonly ordinalInterval?: readonly [number, number];
}

export interface ClopperPearsonInterval {
  readonly lower: number;
  readonly upper: number;
  readonly confidence: number;
  readonly successes: number;
  readonly total: number;
  readonly pointEstimate: number;
}

export type SelectiveEvaluationTag = 'calibrated_oof' | 'empirical_sweep';

export interface SelectivePredictionSample {
  readonly confidence: number;
  readonly correct: boolean;
  readonly isOod?: boolean;
}

export const DEFAULT_LTT_CONFIDENCE_GRID: readonly number[] = [
  0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99,
  0.995, 0.998, 0.999,
];

export interface FitSelectiveThresholdOptions {
  readonly maxError: number;
  readonly delta?: number;
  readonly candidateGrid?: readonly number[];
}

export interface SelectiveThresholdFitResult {
  readonly threshold: number;
  readonly feasible: boolean;
  readonly maxError: number;
  readonly delta: number;
  readonly minZeroErrorSamples: number;
  readonly fitBonferroniMinZeroErrorSamples: number;
  readonly evalSingleHypothesisMinZeroErrorSamples: number;
  readonly acceptedCount: number;
  readonly acceptedErrors: number;
  readonly totalCount: number;
  readonly calibrationCoverage: number;
  readonly calibrationErrorRate: number | null;
  readonly upperErrorBound: number;
}

export interface EvaluateSafeAutomationOptions {
  readonly threshold: number;
  readonly maxError: number;
  readonly delta?: number;
  readonly evaluationTag: SelectiveEvaluationTag;
}

export interface SafeAutomationEvaluationResult {
  readonly evaluationTag: SelectiveEvaluationTag;
  readonly threshold: number;
  readonly maxError: number;
  readonly delta: number;
  readonly minZeroErrorSamples: number;
  readonly fitBonferroniMinZeroErrorSamples: number;
  readonly evalSingleHypothesisMinZeroErrorSamples: number;
  readonly totalCount: number;
  readonly acceptedCount: number;
  readonly acceptedErrors: number;
  readonly coverage: number;
  readonly empiricalErrorRate: number | null;
  readonly upperErrorBound: number;
  readonly riskGuaranteeSatisfied: boolean;
  readonly miscalibratedRiskBreach: boolean;
}

/**
 * Computes LAC or deterministic LAC-anchored RAPS nonconformity score for class `classIndex`
 * given calibrated probabilities.
 */
export function computeNonconformityScore(
  probabilities: readonly number[],
  classIndex: number,
  method: ConformalMethod = 'lac',
  rapsLambda = 0.01,
  rapsKReg = 1,
): number {
  if (!Array.isArray(probabilities) || probabilities.length < 2) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Probabilities must have length >= 2.');
  }
  if (!Number.isInteger(classIndex) || classIndex < 0 || classIndex >= probabilities.length) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `classIndex ${classIndex} out of bounds.`);
  }
  if (method !== 'lac' && method !== 'raps') {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid conformal method "${String(method)}".`);
  }
  for (let j = 0; j < probabilities.length; j++) {
    const pj = probabilities[j];
    if (typeof pj !== 'number' || !Number.isFinite(pj) || pj < 0 || pj > 1 + 1e-9) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid probability ${String(pj)} at index ${j}.`);
    }
  }
  const pTarget = probabilities[classIndex]!;

  if (method === 'lac') {
    return 1 - pTarget;
  }

  if (typeof rapsLambda !== 'number' || !Number.isFinite(rapsLambda) || rapsLambda < 0) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `rapsLambda must be finite and >= 0 (got ${String(rapsLambda)}).`);
  }
  if (!Number.isInteger(rapsKReg) || rapsKReg < 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `rapsKReg must be integer >= 1 (got ${String(rapsKReg)}).`);
  }

  // Deterministic LAC-anchored RAPS:
  // S(x, y) = (1 - p_y) + lambda * max(0, rank_tie_max(y) - k_reg)
  let rankTieMax = 0;
  for (let j = 0; j < probabilities.length; j++) {
    if (probabilities[j]! >= pTarget) {
      rankTieMax++;
    }
  }
  const penalty = rapsLambda * Math.max(0, rankTieMax - rapsKReg);
  return (1 - pTarget) + penalty;
}

/**
 * Computes the finite-sample Split Conformal quantile at level ceil((n + 1) * (1 - alpha)) / n.
 * Returns Infinity if ceil((n + 1) * (1 - alpha)) > n so coverage >= 1 - alpha always holds.
 */
export function computeFiniteSampleConformalQuantile(
  scores: readonly number[],
  alpha: number,
): number {
  if (scores.length === 0) {
    throw new DecisionValidationError('ERR_INSUFFICIENT_CAL_SAMPLES', 'Cannot compute conformal quantile on empty scores.');
  }
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `alpha must be in (0, 1), got ${alpha}.`);
  }
  for (let i = 0; i < scores.length; i++) {
    const s = scores[i];
    if (typeof s !== 'number' || !Number.isFinite(s)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Nonconformity score at index ${i} must be finite (got ${String(s)}).`,
      );
    }
  }
  const sorted = scores.slice().sort((a, b) => a - b);
  const n = sorted.length;
  const k = Math.ceil((n + 1) * (1 - alpha));
  if (k > n) {
    return Infinity;
  }
  const idx = Math.max(0, k - 1);
  return sorted[idx]!;
}

/**
 * Computes Barber et al. (2023) Non-exchangeable Split Conformal (NexCP) weighted quantile,
 * placing test weight `w_{n+1} = 1.0` at `+Infinity` and failing closed at `Infinity`
 * when finite weighted mass `< (1 - alpha) * (sumW + 1)`.
 */
export function computeWeightedConformalQuantile(
  scores: readonly number[],
  weights: readonly number[],
  alpha: number,
): number {
  if (scores.length === 0) {
    throw new DecisionValidationError('ERR_INSUFFICIENT_CAL_SAMPLES', 'Cannot compute weighted conformal quantile on empty scores.');
  }
  if (scores.length !== weights.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `scores (${scores.length}) and weights (${weights.length}) must have equal length.`,
    );
  }
  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `alpha must be in (0, 1), got ${alpha}.`);
  }
  let maxW = 0;
  const rawWeights: number[] = new Array(weights.length);
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i]!;
    if (!Number.isFinite(w) || w <= 0) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Weight at index ${i} must be finite and > 0.`);
    }
    rawWeights[i] = w;
    if (w > maxW) {
      maxW = w;
    }
  }
  const weightScale = maxW > 1 ? maxW : 1;

  let sumW = 0;
  const pairs: Array<{ readonly score: number; readonly weight: number }> = new Array(scores.length);
  for (let i = 0; i < scores.length; i++) {
    const s = scores[i]!;
    const w = rawWeights[i]! / weightScale;
    if (!Number.isFinite(s) && s !== Infinity) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid nonconformity score at index ${i}.`);
    }
    sumW += w;
    pairs[i] = { score: s, weight: w };
  }

  // Test-point weight w_{n+1} = 1.0 sits at +Infinity.
  const denom = sumW + 1.0;
  const targetMass = (1 - alpha) * denom;
  if (sumW + 1e-12 < targetMass) {
    return Infinity;
  }

  pairs.sort((a, b) => a.score - b.score);
  let cumW = 0;
  for (let i = 0; i < pairs.length; i++) {
    cumW += pairs[i]!.weight;
    if (cumW + 1e-12 >= targetMass) {
      return pairs[i]!.score;
    }
  }
  return Infinity;
}

/**
 * Fits global and language-stratified Split Conformal quantiles (LAC or RAPS).
 */
export function fitSplitConformalQuantiles(
  samples: readonly ConformalCalibrationSample[],
  options: SplitConformalOptions = {},
): SplitConformalArtifact {
  const alpha = options.alpha ?? 0.10;
  const method = options.method ?? 'lac';
  const rapsLambda = options.rapsLambda ?? 0.01;
  const rapsKReg = options.rapsKReg ?? 1;
  const minLanguageSamples = options.minLanguageSamples ?? 20;
  const stratifyByCardinality = options.stratifyByCardinality ?? true;
  const singletonConfidenceDelta = options.singletonConfidenceDelta ?? 0.10;
  const halfLifeDays = options.halfLifeDays;
  const referenceTimestampIso = options.referenceTimestampIso;

  if (halfLifeDays !== undefined && referenceTimestampIso === undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      'referenceTimestampIso is required when halfLifeDays is provided.',
    );
  }
  if (halfLifeDays === undefined && referenceTimestampIso !== undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      'halfLifeDays is required when referenceTimestampIso is provided.',
    );
  }

  if (!Number.isFinite(alpha) || alpha <= 0 || alpha >= 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `alpha must be strictly in (0, 1), got ${alpha}.`);
  }
  if (!Number.isFinite(singletonConfidenceDelta) || singletonConfidenceDelta <= 0 || singletonConfidenceDelta >= 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `singletonConfidenceDelta must be strictly in (0, 1), got ${singletonConfidenceDelta}.`,
    );
  }
  if (method !== 'lac' && method !== 'raps') {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid conformal method "${String(method)}".`);
  }
  if (!Number.isFinite(rapsLambda) || rapsLambda < 0) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `rapsLambda must be >= 0 (got ${rapsLambda}).`);
  }
  if (!Number.isInteger(rapsKReg) || rapsKReg < 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `rapsKReg must be integer >= 1 (got ${rapsKReg}).`);
  }
  if (!Number.isInteger(minLanguageSamples) || minLanguageSamples < 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `minLanguageSamples must be integer >= 1 (got ${minLanguageSamples}).`,
    );
  }
  if (samples.length === 0) {
    throw new DecisionValidationError('ERR_INSUFFICIENT_CAL_SAMPLES', 'At least 1 conformal calibration sample is required.');
  }

  let normalizedAlphaByClass: Record<string, number> | undefined;
  if (options.alphaByClass !== undefined) {
    const forbiddenAlphaKeys = new Set(['__proto__', 'constructor', 'prototype']);
    const keys = Object.getOwnPropertyNames(options.alphaByClass);
    if (keys.length > 0) {
      normalizedAlphaByClass = Object.create(null) as Record<string, number>;
      for (const clsKey of keys) {
        if (forbiddenAlphaKeys.has(clsKey) || clsKey.trim().length === 0) {
          throw new DecisionValidationError(
            'ERR_INVALID_CONFORMAL_CONFIG',
            `Invalid or forbidden alphaByClass key "${clsKey}".`,
          );
        }
        const clsAlpha = (options.alphaByClass as Record<string, unknown>)[clsKey];
        if (typeof clsAlpha !== 'number' || !Number.isFinite(clsAlpha) || clsAlpha <= 0 || clsAlpha >= 1) {
          throw new DecisionValidationError(
            'ERR_INVALID_CONFORMAL_CONFIG',
            `alphaByClass["${clsKey}"] must be strictly in (0, 1), got ${String(clsAlpha)}.`,
          );
        }
        normalizedAlphaByClass[clsKey] = clsAlpha;
      }
    }
  }

  let asymmetricRiskResult: AsymmetricRiskFitResult | undefined;
  if (options.asymmetricRisk !== undefined) {
    const arOpt = options.asymmetricRisk;
    const allowClassKeysSet = arOpt.allowClassKeys !== undefined ? new Set(arOpt.allowClassKeys) : undefined;
    if (arOpt.allowClassIndices !== undefined) {
      if (!Array.isArray(arOpt.allowClassIndices)) {
        throw new DecisionValidationError(
          'ERR_INVALID_CONFORMAL_CONFIG',
          'asymmetricRisk.allowClassIndices must be an array of non-negative integers.',
        );
      }
      for (let idxPos = 0; idxPos < arOpt.allowClassIndices.length; idxPos++) {
        const idxVal = arOpt.allowClassIndices[idxPos];
        if (typeof idxVal !== 'number' || !Number.isInteger(idxVal) || idxVal < 0) {
          throw new DecisionValidationError(
            'ERR_INVALID_CONFORMAL_CONFIG',
            `asymmetricRisk.allowClassIndices[${idxPos}] must be a non-negative integer (got ${String(idxVal)}).`,
          );
        }
      }
    }
    const allowClassIdxSet = arOpt.allowClassIndices !== undefined ? new Set(arOpt.allowClassIndices) : undefined;
    if (
      (allowClassKeysSet === undefined || allowClassKeysSet.size === 0) &&
      (allowClassIdxSet === undefined || allowClassIdxSet.size === 0)
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        'asymmetricRisk requires non-empty allowClassKeys or allowClassIndices.',
      );
    }
    if (allowClassKeysSet !== undefined && allowClassIdxSet === undefined) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        'asymmetricRisk requires allowClassIndices whenever allowClassKeys is provided so non-allow samples can evaluate allow confidence fail-closed.',
      );
    }
    const arSamples: AsymmetricRiskCalibrationSample[] = samples.map((sample, sampleIdx) => {
      if (!Array.isArray(sample.probabilities) || sample.probabilities.length < 2) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Sample ${sampleIdx} probabilities must have length >= 2.`,
        );
      }
      let allowConfidence = 0;
      let isAllowLabel = false;
      if (allowClassKeysSet !== undefined && sample.classKey !== undefined) {
        isAllowLabel = allowClassKeysSet.has(sample.classKey);
      } else if (allowClassIdxSet !== undefined) {
        isAllowLabel = allowClassIdxSet.has(sample.labelIndex);
      }
      if (allowClassIdxSet !== undefined) {
        for (const idx of allowClassIdxSet) {
          if (idx >= sample.probabilities.length) {
            throw new DecisionValidationError(
              'ERR_INVALID_CONFORMAL_CONFIG',
              `asymmetricRisk.allowClassIndices index ${idx} is out of bounds for sample ${sampleIdx} (length=${sample.probabilities.length}).`,
            );
          }
          const p = sample.probabilities[idx];
          if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1 + 1e-9) {
            throw new DecisionValidationError(
              'ERR_INVALID_CALIBRATION_DATA',
              `Invalid probability ${String(p)} at index ${idx} for sample ${sampleIdx}.`,
            );
          }
          allowConfidence += p;
        }
      }
      return {
        allowConfidence: Math.min(1, Math.max(0, allowConfidence)),
        isFalseAllow: !isAllowLabel,
      };
    });
    asymmetricRiskResult = fitAsymmetricFalseAllowThreshold(arSamples, {
      maxFalseAllowRate: arOpt.maxFalseAllowRate,
      ...(arOpt.delta !== undefined ? { delta: arOpt.delta } : {}),
    });
  }

  let hasExplicitWeights = false;
  for (let i = 0; i < samples.length; i++) {
    const w = samples[i]!.weight;
    if (w !== undefined) {
      if (typeof w !== 'number' || !Number.isFinite(w) || w <= 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CONFORMAL_CONFIG',
          `Sample weight at index ${i} must be finite and > 0 (got ${String(w)}).`,
        );
      }
      hasExplicitWeights = true;
    }
  }

  let sampleWeights: readonly number[] | undefined;
  let globalNeff: number | undefined;
  if (halfLifeDays !== undefined && referenceTimestampIso !== undefined) {
    const recency = computeRecencyWeights(
      samples.map((s) => s.timestampIso ?? ''),
      halfLifeDays,
      referenceTimestampIso,
    );
    if (hasExplicitWeights) {
      const combined = recency.weights.map((rw, idx) => rw * (samples[idx]!.weight ?? 1));
      sampleWeights = combined;
      globalNeff = computeEffectiveSampleSize(combined);
    } else {
      sampleWeights = recency.weights;
      globalNeff = recency.effectiveSampleSize;
    }
    if (globalNeff < 2) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        `NexCP conformal effective sample size N_eff (${globalNeff.toFixed(3)}) is below minimum 2.`,
      );
    }
  } else if (hasExplicitWeights) {
    const explicitWeights = samples.map((s) => s.weight ?? 1);
    sampleWeights = explicitWeights;
    globalNeff = computeEffectiveSampleSize(explicitWeights);
    if (globalNeff < 2) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        `Weighted conformal effective sample size N_eff (${globalNeff.toFixed(3)}) is below minimum 2.`,
      );
    }
  }

  const allScores: number[] = [];
  const allWeights: number[] = [];
  const allIndices: number[] = [];
  const scoresByLang = new Map<LanguageTag, number[]>();
  const weightsByLang = new Map<LanguageTag, number[]>();
  const indicesByLang = new Map<LanguageTag, number[]>();
  const scoresByCard = new Map<ConformalCardinalityBucket, number[]>();
  const weightsByCard = new Map<ConformalCardinalityBucket, number[]>();
  const indicesByCard = new Map<ConformalCardinalityBucket, number[]>();
  const scoresByLangCard = new Map<LanguageTag, Map<ConformalCardinalityBucket, number[]>>();
  const weightsByLangCard = new Map<LanguageTag, Map<ConformalCardinalityBucket, number[]>>();
  const indicesByLangCard = new Map<LanguageTag, Map<ConformalCardinalityBucket, number[]>>();
  const scoresByClass = new Map<string, number[]>();
  const weightsByClass = new Map<string, number[]>();
  const indicesByClass = new Map<string, number[]>();
  const scoresByLangClass = new Map<LanguageTag, Map<string, number[]>>();
  const weightsByLangClass = new Map<LanguageTag, Map<string, number[]>>();
  const indicesByLangClass = new Map<LanguageTag, Map<string, number[]>>();

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i]!;
    if (sample.language !== 'en' && sample.language !== 'ar') {
      throw new DecisionValidationError('ERR_INVALID_LANGUAGE', `Invalid language "${String(sample.language)}" at sample ${i}.`);
    }
    if (
      sample.questionType !== undefined &&
      sample.questionType !== 'noul' &&
      sample.questionType !== 'choice' &&
      sample.questionType !== 'score'
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Invalid questionType "${String(sample.questionType)}" at sample ${i}.`,
      );
    }
    const score = computeNonconformityScore(
      sample.probabilities,
      sample.labelIndex,
      method,
      rapsLambda,
      rapsKReg,
    );
    const w = sampleWeights !== undefined ? sampleWeights[i]! : 1;
    allScores.push(score);
    allWeights.push(w);
    allIndices.push(i);
    const list = scoresByLang.get(sample.language) ?? [];
    list.push(score);
    scoresByLang.set(sample.language, list);
    const wList = weightsByLang.get(sample.language) ?? [];
    wList.push(w);
    weightsByLang.set(sample.language, wList);
    const iList = indicesByLang.get(sample.language) ?? [];
    iList.push(i);
    indicesByLang.set(sample.language, iList);

    if (stratifyByCardinality) {
      const cardBucket = getConformalCardinalityBucket(sample.probabilities.length, sample.questionType);
      const cardList = scoresByCard.get(cardBucket) ?? [];
      cardList.push(score);
      scoresByCard.set(cardBucket, cardList);
      const cardWList = weightsByCard.get(cardBucket) ?? [];
      cardWList.push(w);
      weightsByCard.set(cardBucket, cardWList);
      const cardIList = indicesByCard.get(cardBucket) ?? [];
      cardIList.push(i);
      indicesByCard.set(cardBucket, cardIList);

      let langCardMap = scoresByLangCard.get(sample.language);
      if (langCardMap === undefined) {
        langCardMap = new Map<ConformalCardinalityBucket, number[]>();
        scoresByLangCard.set(sample.language, langCardMap);
      }
      const lcCardList = langCardMap.get(cardBucket) ?? [];
      lcCardList.push(score);
      langCardMap.set(cardBucket, lcCardList);

      let langCardWMap = weightsByLangCard.get(sample.language);
      if (langCardWMap === undefined) {
        langCardWMap = new Map<ConformalCardinalityBucket, number[]>();
        weightsByLangCard.set(sample.language, langCardWMap);
      }
      const lcCardWList = langCardWMap.get(cardBucket) ?? [];
      lcCardWList.push(w);
      langCardWMap.set(cardBucket, lcCardWList);

      let langCardIMap = indicesByLangCard.get(sample.language);
      if (langCardIMap === undefined) {
        langCardIMap = new Map<ConformalCardinalityBucket, number[]>();
        indicesByLangCard.set(sample.language, langCardIMap);
      }
      const lcCardIList = langCardIMap.get(cardBucket) ?? [];
      lcCardIList.push(i);
      langCardIMap.set(cardBucket, lcCardIList);
    }

    if (normalizedAlphaByClass !== undefined) {
      const clsKey = sample.classKey ?? String(sample.labelIndex);
      const clsList = scoresByClass.get(clsKey) ?? [];
      clsList.push(score);
      scoresByClass.set(clsKey, clsList);
      const clsWList = weightsByClass.get(clsKey) ?? [];
      clsWList.push(w);
      weightsByClass.set(clsKey, clsWList);
      const clsIList = indicesByClass.get(clsKey) ?? [];
      clsIList.push(i);
      indicesByClass.set(clsKey, clsIList);

      let langMap = scoresByLangClass.get(sample.language);
      if (langMap === undefined) {
        langMap = new Map<string, number[]>();
        scoresByLangClass.set(sample.language, langMap);
      }
      const lcList = langMap.get(clsKey) ?? [];
      lcList.push(score);
      langMap.set(clsKey, lcList);

      let langWMap = weightsByLangClass.get(sample.language);
      if (langWMap === undefined) {
        langWMap = new Map<string, number[]>();
        weightsByLangClass.set(sample.language, langWMap);
      }
      const lcWList = langWMap.get(clsKey) ?? [];
      lcWList.push(w);
      langWMap.set(clsKey, lcWList);

      let langIMap = indicesByLangClass.get(sample.language);
      if (langIMap === undefined) {
        langIMap = new Map<string, number[]>();
        indicesByLangClass.set(sample.language, langIMap);
      }
      const lcIList = langIMap.get(clsKey) ?? [];
      lcIList.push(i);
      langIMap.set(clsKey, lcIList);
    }
  }

  const globalQuantile =
    sampleWeights !== undefined
      ? computeWeightedConformalQuantile(allScores, allWeights, alpha)
      : computeFiniteSampleConformalQuantile(allScores, alpha);
  const languageQuantiles: Partial<Record<LanguageTag, number>> = {};
  const languageCounts: Partial<Record<LanguageTag, number>> = {};
  const languageEffectiveSampleSizes: Partial<Record<LanguageTag, number>> | undefined =
    sampleWeights !== undefined ? {} : undefined;

  for (const [lang, langScores] of scoresByLang.entries()) {
    languageCounts[lang] = langScores.length;
    const langWeights = weightsByLang.get(lang)!;
    const langNeff =
      sampleWeights !== undefined ? computeEffectiveSampleSize(langWeights) : langScores.length;
    if (languageEffectiveSampleSizes !== undefined) {
      languageEffectiveSampleSizes[lang] = langNeff;
    }
    if (langScores.length >= minLanguageSamples && langNeff >= minLanguageSamples) {
      languageQuantiles[lang] =
        sampleWeights !== undefined
          ? computeWeightedConformalQuantile(langScores, langWeights, alpha)
          : computeFiniteSampleConformalQuantile(langScores, alpha);
    }
  }

  let mondrianPayload:
    | {
        readonly alphaByClass: Readonly<Record<string, number>>;
        readonly classQuantiles: Readonly<Record<string, number>>;
        readonly classCounts: Readonly<Record<string, number>>;
        readonly languageClassQuantiles: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
        readonly languageClassCounts: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
      }
    | undefined;

  if (normalizedAlphaByClass !== undefined) {
    const builtClassQuantiles: Record<string, number> = {};
    const builtClassCounts: Record<string, number> = {};
    const builtLangClassQuantiles: Partial<Record<LanguageTag, Record<string, number>>> = {};
    const builtLangClassCounts: Partial<Record<LanguageTag, Record<string, number>>> = {};

    for (const [clsKey, clsAlpha] of Object.entries(normalizedAlphaByClass)) {
      const clsScores = scoresByClass.get(clsKey) ?? [];
      const clsWeights = weightsByClass.get(clsKey) ?? [];
      const minClassSamples = Math.ceil(1 / clsAlpha) - 1;
      const clsNeff =
        sampleWeights !== undefined && clsWeights.length > 0
          ? computeEffectiveSampleSize(clsWeights)
          : clsScores.length;
      builtClassCounts[clsKey] = clsScores.length;
      builtClassQuantiles[clsKey] =
        clsScores.length >= minClassSamples && clsNeff >= minClassSamples && clsScores.length > 0
          ? sampleWeights !== undefined
            ? computeWeightedConformalQuantile(clsScores, clsWeights, clsAlpha)
            : computeFiniteSampleConformalQuantile(clsScores, clsAlpha)
          : Infinity;

      for (const lang of ['en', 'ar'] as const) {
        const lcScores = scoresByLangClass.get(lang)?.get(clsKey) ?? [];
        const lcWeights = weightsByLangClass.get(lang)?.get(clsKey) ?? [];
        if (lcScores.length > 0) {
          builtLangClassCounts[lang] ??= {};
          builtLangClassCounts[lang]![clsKey] = lcScores.length;
          const lcNeff =
            sampleWeights !== undefined
              ? computeEffectiveSampleSize(lcWeights)
              : lcScores.length;
          const minLc = Math.max(minLanguageSamples, minClassSamples);
          if (lcScores.length >= minLc && lcNeff >= minLc) {
            builtLangClassQuantiles[lang] ??= {};
            builtLangClassQuantiles[lang]![clsKey] =
              sampleWeights !== undefined
                ? computeWeightedConformalQuantile(lcScores, lcWeights, clsAlpha)
                : computeFiniteSampleConformalQuantile(lcScores, clsAlpha);
          }
        }
      }
    }

    mondrianPayload = {
      alphaByClass: normalizedAlphaByClass,
      classQuantiles: builtClassQuantiles,
      classCounts: builtClassCounts,
      languageClassQuantiles: builtLangClassQuantiles,
      languageClassCounts: builtLangClassCounts,
    };
  }

  let cardinalityPayload:
    | {
        readonly cardinalityQuantiles: Partial<Record<ConformalCardinalityBucket, number>>;
        readonly cardinalityCounts: Partial<Record<ConformalCardinalityBucket, number>>;
        readonly languageCardinalityQuantiles: Partial<
          Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
        >;
        readonly languageCardinalityCounts: Partial<
          Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
        >;
      }
    | undefined;

  if (stratifyByCardinality) {
    const builtCardQuantiles: Partial<Record<ConformalCardinalityBucket, number>> = {};
    const builtCardCounts: Partial<Record<ConformalCardinalityBucket, number>> = {};
    const builtLangCardQuantiles: Partial<
      Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
    > = {};
    const builtLangCardCounts: Partial<
      Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
    > = {};

    for (const bucket of CONFORMAL_CARDINALITY_BUCKETS) {
      const bScores = scoresByCard.get(bucket) ?? [];
      if (bScores.length > 0) {
        builtCardCounts[bucket] = bScores.length;
        const bWeights = weightsByCard.get(bucket) ?? [];
        const bNeff =
          sampleWeights !== undefined && bWeights.length > 0
            ? computeEffectiveSampleSize(bWeights)
            : bScores.length;
        if (bScores.length >= minLanguageSamples && bNeff >= minLanguageSamples) {
          builtCardQuantiles[bucket] =
            sampleWeights !== undefined
              ? computeWeightedConformalQuantile(bScores, bWeights, alpha)
              : computeFiniteSampleConformalQuantile(bScores, alpha);
        }
      }

      for (const lang of ['en', 'ar'] as const) {
        const lbScores = scoresByLangCard.get(lang)?.get(bucket) ?? [];
        if (lbScores.length > 0) {
          builtLangCardCounts[lang] ??= {};
          builtLangCardCounts[lang]![bucket] = lbScores.length;
          const lbWeights = weightsByLangCard.get(lang)?.get(bucket) ?? [];
          const lbNeff =
            sampleWeights !== undefined && lbWeights.length > 0
              ? computeEffectiveSampleSize(lbWeights)
              : lbScores.length;
          if (lbScores.length >= minLanguageSamples && lbNeff >= minLanguageSamples) {
            builtLangCardQuantiles[lang] ??= {};
            builtLangCardQuantiles[lang]![bucket] =
              sampleWeights !== undefined
                ? computeWeightedConformalQuantile(lbScores, lbWeights, alpha)
                : computeFiniteSampleConformalQuantile(lbScores, alpha);
          }
        }
      }
    }

    cardinalityPayload = {
      cardinalityQuantiles: builtCardQuantiles,
      cardinalityCounts: builtCardCounts,
      languageCardinalityQuantiles: builtLangCardQuantiles,
      languageCardinalityCounts: builtLangCardCounts,
    };
  }

  // Genuine Leave-One-Out out-of-sample Split Conformal coverage (preserved under schemaVersion: 1 field `empiricalCoverageOob`).
  let covered = 0;
  if (samples.length === 1) {
    covered = 1;
  } else if (sampleWeights === undefined) {
    const sortAsc = (arr: readonly number[]): number[] => arr.slice().sort((a, b) => a - b);
    const sortedGlobal = sortAsc(allScores);
    const sortedByLang = new Map<LanguageTag, number[]>();
    for (const [lang, arr] of scoresByLang.entries()) {
      sortedByLang.set(lang, sortAsc(arr));
    }
    const sortedByCard = new Map<ConformalCardinalityBucket, number[]>();
    for (const [bucket, arr] of scoresByCard.entries()) {
      sortedByCard.set(bucket, sortAsc(arr));
    }
    const sortedByLangCard = new Map<LanguageTag, Map<ConformalCardinalityBucket, number[]>>();
    for (const [lang, bMap] of scoresByLangCard.entries()) {
      const m = new Map<ConformalCardinalityBucket, number[]>();
      for (const [bucket, arr] of bMap.entries()) {
        m.set(bucket, sortAsc(arr));
      }
      sortedByLangCard.set(lang, m);
    }
    const sortedByClass = new Map<string, number[]>();
    for (const [clsKey, arr] of scoresByClass.entries()) {
      sortedByClass.set(clsKey, sortAsc(arr));
    }
    const sortedByLangClass = new Map<LanguageTag, Map<string, number[]>>();
    for (const [lang, cMap] of scoresByLangClass.entries()) {
      const m = new Map<string, number[]>();
      for (const [clsKey, arr] of cMap.entries()) {
        m.set(clsKey, sortAsc(arr));
      }
      sortedByLangClass.set(lang, m);
    }

    const checkLooUnweighted = (
      score: number,
      sortedGroup: readonly number[] | undefined,
      stratumAlpha: number,
      minRequired: number,
    ): boolean | undefined => {
      if (sortedGroup === undefined) {
        return undefined;
      }
      const mPrime = sortedGroup.length - 1;
      if (mPrime < minRequired) {
        return undefined;
      }
      if (mPrime <= 0) {
        return true;
      }
      const k = Math.ceil((mPrime + 1) * (1 - stratumAlpha));
      if (k > mPrime) {
        return true;
      }
      return score <= sortedGroup[Math.max(0, k - 1)]!;
    };

    for (let i = 0; i < samples.length; i++) {
      const sample = samples[i]!;
      const score = allScores[i]!;
      let isCovered: boolean | undefined;

      if (mondrianPayload !== undefined) {
        const clsKey = sample.classKey ?? String(sample.labelIndex);
        if (Object.hasOwn(mondrianPayload.alphaByClass, clsKey)) {
          const clsAlpha = mondrianPayload.alphaByClass[clsKey]!;
          const minClassSamples = Math.ceil(1 / clsAlpha) - 1;
          isCovered =
            checkLooUnweighted(
              score,
              sortedByLangClass.get(sample.language)?.get(clsKey),
              clsAlpha,
              Math.max(minLanguageSamples, minClassSamples),
            ) ??
            checkLooUnweighted(
              score,
              sortedByClass.get(clsKey),
              clsAlpha,
              Math.max(1, minClassSamples),
            ) ??
            true;
        }
      }
      if (isCovered === undefined && cardinalityPayload !== undefined) {
        const cardBucket = getConformalCardinalityBucket(sample.probabilities.length, sample.questionType);
        isCovered =
          checkLooUnweighted(
            score,
            sortedByLangCard.get(sample.language)?.get(cardBucket),
            alpha,
            minLanguageSamples,
          ) ??
          checkLooUnweighted(score, sortedByCard.get(cardBucket), alpha, minLanguageSamples);
        if (isCovered === undefined && cardBucket === 'score_k5') {
          isCovered =
            checkLooUnweighted(
              score,
              sortedByLangCard.get(sample.language)?.get('k3_8'),
              alpha,
              minLanguageSamples,
            ) ??
            checkLooUnweighted(score, sortedByCard.get('k3_8'), alpha, minLanguageSamples);
        }
      }
      if (isCovered === undefined) {
        isCovered =
          checkLooUnweighted(score, sortedByLang.get(sample.language), alpha, minLanguageSamples) ??
          checkLooUnweighted(score, sortedGlobal, alpha, 1) ??
          true;
      }
      if (isCovered) {
        covered++;
      }
    }
  } else {
    const checkLooWeighted = (
      sampleIdx: number,
      score: number,
      groupIndices: readonly number[] | undefined,
      groupScores: readonly number[] | undefined,
      groupWeights: readonly number[] | undefined,
      stratumAlpha: number,
      minRequired: number,
    ): boolean | undefined => {
      if (
        groupIndices === undefined ||
        groupScores === undefined ||
        groupWeights === undefined ||
        groupIndices.length - 1 < minRequired
      ) {
        return undefined;
      }
      if (groupIndices.length - 1 <= 0) {
        return true;
      }
      const subScores: number[] = [];
      const subWeights: number[] = [];
      for (let idx = 0; idx < groupIndices.length; idx++) {
        if (groupIndices[idx] !== sampleIdx) {
          subScores.push(groupScores[idx]!);
          subWeights.push(groupWeights[idx]!);
        }
      }
      if (computeEffectiveSampleSize(subWeights) < minRequired) {
        return undefined;
      }
      return score <= computeWeightedConformalQuantile(subScores, subWeights, stratumAlpha);
    };

    for (let i = 0; i < samples.length; i++) {
      const sample = samples[i]!;
      const score = allScores[i]!;
      let isCovered: boolean | undefined;

      if (mondrianPayload !== undefined) {
        const clsKey = sample.classKey ?? String(sample.labelIndex);
        if (Object.hasOwn(mondrianPayload.alphaByClass, clsKey)) {
          const clsAlpha = mondrianPayload.alphaByClass[clsKey]!;
          const minClassSamples = Math.ceil(1 / clsAlpha) - 1;
          isCovered =
            checkLooWeighted(
              i,
              score,
              indicesByLangClass.get(sample.language)?.get(clsKey),
              scoresByLangClass.get(sample.language)?.get(clsKey),
              weightsByLangClass.get(sample.language)?.get(clsKey),
              clsAlpha,
              Math.max(minLanguageSamples, minClassSamples),
            ) ??
            checkLooWeighted(
              i,
              score,
              indicesByClass.get(clsKey),
              scoresByClass.get(clsKey),
              weightsByClass.get(clsKey),
              clsAlpha,
              Math.max(1, minClassSamples),
            ) ??
            true;
        }
      }
      if (isCovered === undefined && cardinalityPayload !== undefined) {
        const cardBucket = getConformalCardinalityBucket(sample.probabilities.length, sample.questionType);
        isCovered =
          checkLooWeighted(
            i,
            score,
            indicesByLangCard.get(sample.language)?.get(cardBucket),
            scoresByLangCard.get(sample.language)?.get(cardBucket),
            weightsByLangCard.get(sample.language)?.get(cardBucket),
            alpha,
            minLanguageSamples,
          ) ??
          checkLooWeighted(
            i,
            score,
            indicesByCard.get(cardBucket),
            scoresByCard.get(cardBucket),
            weightsByCard.get(cardBucket),
            alpha,
            minLanguageSamples,
          );
        if (isCovered === undefined && cardBucket === 'score_k5') {
          isCovered =
            checkLooWeighted(
              i,
              score,
              indicesByLangCard.get(sample.language)?.get('k3_8'),
              scoresByLangCard.get(sample.language)?.get('k3_8'),
              weightsByLangCard.get(sample.language)?.get('k3_8'),
              alpha,
              minLanguageSamples,
            ) ??
            checkLooWeighted(
              i,
              score,
              indicesByCard.get('k3_8'),
              scoresByCard.get('k3_8'),
              weightsByCard.get('k3_8'),
              alpha,
              minLanguageSamples,
            );
        }
      }
      if (isCovered === undefined) {
        isCovered =
          checkLooWeighted(
            i,
            score,
            indicesByLang.get(sample.language),
            scoresByLang.get(sample.language),
            weightsByLang.get(sample.language),
            alpha,
            minLanguageSamples,
          ) ??
          checkLooWeighted(i, score, allIndices, allScores, allWeights, alpha, 1) ??
          true;
      }
      if (isCovered) {
        covered++;
      }
    }
  }
  const empiricalCoverageOob = covered / samples.length;

  const selectiveSamples: SelectivePredictionSample[] = samples.map((sample) => {
    let bestIdx = 0;
    let bestP = sample.probabilities[0]!;
    for (let k = 1; k < sample.probabilities.length; k++) {
      const pk = sample.probabilities[k]!;
      if (pk > bestP) {
        bestP = pk;
        bestIdx = k;
      }
    }
    return {
      confidence: Math.min(1, Math.max(0, bestP)),
      correct: bestIdx === sample.labelIndex,
    };
  });
  const singletonSelectiveFit = fitSelectiveThresholdForMaxError(selectiveSamples, {
    maxError: alpha,
    delta: singletonConfidenceDelta,
  });
  const singletonConfidenceThreshold = singletonSelectiveFit.threshold;

  const diagnosticWarningsSet = new Set<string>();
  if (method === 'lac') {
    if (Number.isFinite(globalQuantile) && globalQuantile < 0.02) {
      diagnosticWarningsSet.add(`LAC_QUANTILE_BELOW_0_02:global=${globalQuantile.toFixed(6)}`);
    }
    for (const lang of ['en', 'ar'] as const) {
      const qVal = languageQuantiles[lang];
      if (qVal !== undefined && Number.isFinite(qVal) && qVal < 0.02) {
        diagnosticWarningsSet.add(`LAC_QUANTILE_BELOW_0_02:language:${lang}=${qVal.toFixed(6)}`);
      }
    }
    if (cardinalityPayload !== undefined) {
      for (const bucket of CONFORMAL_CARDINALITY_BUCKETS) {
        const cq = cardinalityPayload.cardinalityQuantiles[bucket];
        if (cq !== undefined && Number.isFinite(cq) && cq < 0.02) {
          diagnosticWarningsSet.add(`LAC_QUANTILE_BELOW_0_02:cardinality:${bucket}=${cq.toFixed(6)}`);
        }
        for (const lang of ['en', 'ar'] as const) {
          const lcq = cardinalityPayload.languageCardinalityQuantiles[lang]?.[bucket];
          if (lcq !== undefined && Number.isFinite(lcq) && lcq < 0.02) {
            diagnosticWarningsSet.add(
              `LAC_QUANTILE_BELOW_0_02:languageCardinality:${lang}:${bucket}=${lcq.toFixed(6)}`,
            );
          }
        }
      }
    }
    if (mondrianPayload !== undefined) {
      for (const clsKey of Object.keys(mondrianPayload.classQuantiles).sort()) {
        const cq = mondrianPayload.classQuantiles[clsKey]!;
        if (Number.isFinite(cq) && cq < 0.02) {
          diagnosticWarningsSet.add(`LAC_QUANTILE_BELOW_0_02:class:${clsKey}=${cq.toFixed(6)}`);
        }
      }
    }
  }
  if (singletonConfidenceThreshold === 0) {
    diagnosticWarningsSet.add('LTT_THRESHOLD_ZERO:singletonConfidenceThreshold=0');
  }
  const errorsByLang: Record<LanguageTag, number> = { en: 0, ar: 0 };
  let totalErrors = 0;
  for (let i = 0; i < samples.length; i++) {
    if (!selectiveSamples[i]!.correct) {
      totalErrors += 1;
      errorsByLang[samples[i]!.language] += 1;
    }
  }
  if (samples.length >= 2 && totalErrors === 0) {
    diagnosticWarningsSet.add(`ZERO_MISTAKE_STRATUM:global(n=${samples.length})`);
  }
  for (const lang of ['en', 'ar'] as const) {
    const langCnt = languageCounts[lang] ?? 0;
    if (langCnt >= 2 && errorsByLang[lang] === 0) {
      diagnosticWarningsSet.add(`ZERO_MISTAKE_STRATUM:language:${lang}(n=${langCnt})`);
    }
  }
  const diagnostics: ArtifactDiagnostics = {
    warnings: Array.from(diagnosticWarningsSet).sort(),
  };

  const payload = {
    schemaVersion: 1 as const,
    method,
    alpha,
    rapsLambda,
    rapsKReg,
    minLanguageSamples,
    globalQuantile,
    languageQuantiles,
    languageCounts,
    ...(cardinalityPayload !== undefined ? cardinalityPayload : {}),
    ...(mondrianPayload !== undefined ? mondrianPayload : {}),
    ...(asymmetricRiskResult !== undefined ? { asymmetricRisk: asymmetricRiskResult } : {}),
    singletonConfidenceThreshold,
    ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
    ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
    ...(globalNeff !== undefined ? { effectiveSampleSize: globalNeff } : {}),
    ...(languageEffectiveSampleSizes !== undefined ? { languageEffectiveSampleSizes } : {}),
    totalSamples: samples.length,
    empiricalCoverageOob,
    diagnostics,
  };

  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

const FORBIDDEN_CONFORMAL_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function assertSafeConformalObjectKeys(obj: Record<string, unknown>, label: string): void {
  for (const key of Object.getOwnPropertyNames(obj)) {
    if (FORBIDDEN_CONFORMAL_KEYS.has(key)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Forbidden key "${key}" in ${label} of SplitConformalArtifact.`,
      );
    }
  }
}

/**
 * Restores a SplitConformalArtifact from parsed JSON (restoring JSON `null` quantile values to `Infinity`).
 */
export function parseSplitConformalArtifact(raw: unknown): SplitConformalArtifact {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'SplitConformalArtifact must be an object.');
  }
  const rec = raw as Record<string, unknown>;
  if (rec.schemaVersion !== 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `SplitConformalArtifact schemaVersion must be 1 (got ${String(rec.schemaVersion)}).`,
    );
  }
  const normalizeQuantile = (v: unknown): number => {
    if (v === null || v === 'Infinity' || v === Infinity) {
      return Infinity;
    }
    if (typeof v === 'number' && Number.isFinite(v) && v >= 0) {
      return v;
    }
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid quantile value: ${String(v)}.`);
  };

  if (
    rec.languageQuantiles !== undefined &&
    (typeof rec.languageQuantiles !== 'object' || rec.languageQuantiles === null || Array.isArray(rec.languageQuantiles))
  ) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageQuantiles in SplitConformalArtifact.');
  }
  const rawLangQ = (rec.languageQuantiles ?? {}) as Record<string, unknown>;
  const languageQuantiles: Partial<Record<LanguageTag, number>> = {};
  if (rawLangQ.en !== undefined) {
    languageQuantiles.en = normalizeQuantile(rawLangQ.en);
  }
  if (rawLangQ.ar !== undefined) {
    languageQuantiles.ar = normalizeQuantile(rawLangQ.ar);
  }

  const rawMethod = rec.method;
  if (rawMethod !== 'lac' && rawMethod !== 'raps') {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid method "${String(rawMethod)}".`);
  }
  const method: ConformalMethod = rawMethod;

  if (typeof rec.alpha !== 'number' || !Number.isFinite(rec.alpha) || rec.alpha <= 0 || rec.alpha >= 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid conformal alpha ${String(rec.alpha)}.`);
  }
  const alpha = rec.alpha;

  const rapsLambda = rec.rapsLambda === undefined ? 0.01 : rec.rapsLambda;
  if (typeof rapsLambda !== 'number' || !Number.isFinite(rapsLambda) || rapsLambda < 0) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid rapsLambda ${String(rapsLambda)}.`);
  }

  const rapsKReg = rec.rapsKReg === undefined ? 1 : rec.rapsKReg;
  if (typeof rapsKReg !== 'number' || !Number.isInteger(rapsKReg) || rapsKReg < 1) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid rapsKReg ${String(rapsKReg)}.`);
  }

  const minLanguageSamples = rec.minLanguageSamples === undefined ? 20 : rec.minLanguageSamples;
  if (typeof minLanguageSamples !== 'number' || !Number.isInteger(minLanguageSamples) || minLanguageSamples < 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `Invalid minLanguageSamples ${String(minLanguageSamples)}.`,
    );
  }

  const totalSamples = rec.totalSamples === undefined ? 0 : rec.totalSamples;
  if (typeof totalSamples !== 'number' || !Number.isInteger(totalSamples) || totalSamples < 0) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid totalSamples ${String(totalSamples)}.`);
  }

  const empiricalCoverageOob = rec.empiricalCoverageOob === undefined ? 0 : rec.empiricalCoverageOob;
  if (
    typeof empiricalCoverageOob !== 'number' ||
    !Number.isFinite(empiricalCoverageOob) ||
    empiricalCoverageOob < 0 ||
    empiricalCoverageOob > 1
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `Invalid empiricalCoverageOob ${String(empiricalCoverageOob)}.`,
    );
  }

  const globalQuantile = normalizeQuantile(rec.globalQuantile);

  if (
    rec.languageCounts !== undefined &&
    (typeof rec.languageCounts !== 'object' || rec.languageCounts === null || Array.isArray(rec.languageCounts))
  ) {
    throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageCounts in SplitConformalArtifact.');
  }
  const rawLangCounts = (rec.languageCounts ?? {}) as Record<string, unknown>;
  const languageCounts: Partial<Record<LanguageTag, number>> = {};
  for (const lang of ['en', 'ar'] as const) {
    const cnt = rawLangCounts[lang];
    if (cnt !== undefined) {
      if (typeof cnt !== 'number' || !Number.isInteger(cnt) || cnt < 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CONFORMAL_CONFIG',
          `Invalid languageCounts.${lang} (${String(cnt)}).`,
        );
      }
      languageCounts[lang] = cnt;
    }
  }

  let parsedCardinality:
    | {
        readonly cardinalityQuantiles?: Partial<Record<ConformalCardinalityBucket, number>>;
        readonly cardinalityCounts?: Partial<Record<ConformalCardinalityBucket, number>>;
        readonly languageCardinalityQuantiles?: Partial<
          Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
        >;
        readonly languageCardinalityCounts?: Partial<
          Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
        >;
      }
    | undefined;

  const hasAnyCardField =
    rec.cardinalityQuantiles !== undefined ||
    rec.cardinalityCounts !== undefined ||
    rec.languageCardinalityQuantiles !== undefined ||
    rec.languageCardinalityCounts !== undefined;

  if (hasAnyCardField) {
    const parseCardQuantileMap = (rawMap: unknown, label: string): Partial<Record<ConformalCardinalityBucket, number>> => {
      if (typeof rawMap !== 'object' || rawMap === null || Array.isArray(rawMap)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid ${label} in SplitConformalArtifact.`);
      }
      const out: Partial<Record<ConformalCardinalityBucket, number>> = {};
      for (const bucket of CONFORMAL_CARDINALITY_BUCKETS) {
        const val = (rawMap as Record<string, unknown>)[bucket];
        if (val !== undefined) {
          out[bucket] = normalizeQuantile(val);
        }
      }
      return out;
    };
    const parseCardCountMap = (rawMap: unknown, label: string): Partial<Record<ConformalCardinalityBucket, number>> => {
      if (typeof rawMap !== 'object' || rawMap === null || Array.isArray(rawMap)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid ${label} in SplitConformalArtifact.`);
      }
      const out: Partial<Record<ConformalCardinalityBucket, number>> = {};
      for (const bucket of CONFORMAL_CARDINALITY_BUCKETS) {
        const val = (rawMap as Record<string, unknown>)[bucket];
        if (val !== undefined) {
          if (typeof val !== 'number' || !Number.isInteger(val) || val < 0) {
            throw new DecisionValidationError(
              'ERR_INVALID_CONFORMAL_CONFIG',
              `Invalid ${label}.${bucket} count (${String(val)}).`,
            );
          }
          out[bucket] = val;
        }
      }
      return out;
    };

    const nextParsed: {
      cardinalityQuantiles?: Partial<Record<ConformalCardinalityBucket, number>>;
      cardinalityCounts?: Partial<Record<ConformalCardinalityBucket, number>>;
      languageCardinalityQuantiles?: Partial<
        Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
      >;
      languageCardinalityCounts?: Partial<
        Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>
      >;
    } = {};

    if (rec.cardinalityQuantiles !== undefined) {
      nextParsed.cardinalityQuantiles = parseCardQuantileMap(rec.cardinalityQuantiles, 'cardinalityQuantiles');
    }
    if (rec.cardinalityCounts !== undefined) {
      nextParsed.cardinalityCounts = parseCardCountMap(rec.cardinalityCounts, 'cardinalityCounts');
    }
    if (rec.languageCardinalityQuantiles !== undefined) {
      if (
        typeof rec.languageCardinalityQuantiles !== 'object' ||
        rec.languageCardinalityQuantiles === null ||
        Array.isArray(rec.languageCardinalityQuantiles)
      ) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageCardinalityQuantiles.');
      }
      const lcq: Partial<Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>> = {};
      for (const lang of ['en', 'ar'] as const) {
        const sub = (rec.languageCardinalityQuantiles as Record<string, unknown>)[lang];
        if (sub !== undefined) {
          lcq[lang] = parseCardQuantileMap(sub, `languageCardinalityQuantiles.${lang}`);
        }
      }
      nextParsed.languageCardinalityQuantiles = lcq;
    }
    if (rec.languageCardinalityCounts !== undefined) {
      if (
        typeof rec.languageCardinalityCounts !== 'object' ||
        rec.languageCardinalityCounts === null ||
        Array.isArray(rec.languageCardinalityCounts)
      ) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageCardinalityCounts.');
      }
      const lcc: Partial<Record<LanguageTag, Partial<Record<ConformalCardinalityBucket, number>>>> = {};
      for (const lang of ['en', 'ar'] as const) {
        const sub = (rec.languageCardinalityCounts as Record<string, unknown>)[lang];
        if (sub !== undefined) {
          lcc[lang] = parseCardCountMap(sub, `languageCardinalityCounts.${lang}`);
        }
      }
      nextParsed.languageCardinalityCounts = lcc;
    }
    parsedCardinality = nextParsed;
  }

  let parsedMondrian:
    | {
        readonly alphaByClass: Readonly<Record<string, number>>;
        readonly classQuantiles: Readonly<Record<string, number>>;
        readonly classCounts: Readonly<Record<string, number>>;
        readonly languageClassQuantiles: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
        readonly languageClassCounts: Partial<Record<LanguageTag, Readonly<Record<string, number>>>>;
      }
    | undefined;

  if (rec.alphaByClass !== undefined) {
    if (typeof rec.alphaByClass !== 'object' || rec.alphaByClass === null || Array.isArray(rec.alphaByClass)) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid alphaByClass in SplitConformalArtifact.');
    }
    assertSafeConformalObjectKeys(rec.alphaByClass as Record<string, unknown>, 'alphaByClass');
    const alphaByClass: Record<string, number> = {};
    for (const [k, v] of Object.entries(rec.alphaByClass as Record<string, unknown>)) {
      if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0 || v >= 1) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid alphaByClass["${k}"] (${String(v)}).`);
      }
      alphaByClass[k] = v;
    }

    const classQuantiles: Record<string, number> = {};
    if (rec.classQuantiles !== undefined) {
      if (typeof rec.classQuantiles !== 'object' || rec.classQuantiles === null || Array.isArray(rec.classQuantiles)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid classQuantiles in SplitConformalArtifact.');
      }
      assertSafeConformalObjectKeys(rec.classQuantiles as Record<string, unknown>, 'classQuantiles');
      for (const [k, v] of Object.entries(rec.classQuantiles as Record<string, unknown>)) {
        classQuantiles[k] = normalizeQuantile(v);
      }
    }

    const classCounts: Record<string, number> = {};
    if (rec.classCounts !== undefined) {
      if (typeof rec.classCounts !== 'object' || rec.classCounts === null || Array.isArray(rec.classCounts)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid classCounts in SplitConformalArtifact.');
      }
      assertSafeConformalObjectKeys(rec.classCounts as Record<string, unknown>, 'classCounts');
      for (const [k, v] of Object.entries(rec.classCounts as Record<string, unknown>)) {
        if (typeof v !== 'number' || !Number.isInteger(v) || v < 0) {
          throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid classCounts["${k}"].`);
        }
        classCounts[k] = v;
      }
    }

    const languageClassQuantiles: Partial<Record<LanguageTag, Record<string, number>>> = {};
    if (rec.languageClassQuantiles !== undefined) {
      if (typeof rec.languageClassQuantiles !== 'object' || rec.languageClassQuantiles === null || Array.isArray(rec.languageClassQuantiles)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageClassQuantiles.');
      }
      for (const lang of ['en', 'ar'] as const) {
        const rawSub = (rec.languageClassQuantiles as Record<string, unknown>)[lang];
        if (rawSub !== undefined) {
          if (typeof rawSub !== 'object' || rawSub === null || Array.isArray(rawSub)) {
            throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid languageClassQuantiles.${lang}.`);
          }
          assertSafeConformalObjectKeys(rawSub as Record<string, unknown>, `languageClassQuantiles.${lang}`);
          const sub: Record<string, number> = {};
          for (const [k, v] of Object.entries(rawSub as Record<string, unknown>)) {
            sub[k] = normalizeQuantile(v);
          }
          languageClassQuantiles[lang] = sub;
        }
      }
    }

    const languageClassCounts: Partial<Record<LanguageTag, Record<string, number>>> = {};
    if (rec.languageClassCounts !== undefined) {
      if (typeof rec.languageClassCounts !== 'object' || rec.languageClassCounts === null || Array.isArray(rec.languageClassCounts)) {
        throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageClassCounts.');
      }
      for (const lang of ['en', 'ar'] as const) {
        const rawSub = (rec.languageClassCounts as Record<string, unknown>)[lang];
        if (rawSub !== undefined) {
          if (typeof rawSub !== 'object' || rawSub === null || Array.isArray(rawSub)) {
            throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid languageClassCounts.${lang}.`);
          }
          assertSafeConformalObjectKeys(rawSub as Record<string, unknown>, `languageClassCounts.${lang}`);
          const sub: Record<string, number> = {};
          for (const [k, v] of Object.entries(rawSub as Record<string, unknown>)) {
            if (typeof v !== 'number' || !Number.isInteger(v) || v < 0) {
              throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid languageClassCounts.${lang}["${k}"].`);
            }
            sub[k] = v;
          }
          languageClassCounts[lang] = sub;
        }
      }
    }

    parsedMondrian = {
      alphaByClass,
      classQuantiles,
      classCounts,
      languageClassQuantiles,
      languageClassCounts,
    };
  }

  let asymmetricRisk: AsymmetricRiskFitResult | undefined;
  if (rec.asymmetricRisk !== undefined) {
    if (typeof rec.asymmetricRisk !== 'object' || rec.asymmetricRisk === null || Array.isArray(rec.asymmetricRisk)) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid asymmetricRisk in SplitConformalArtifact.');
    }
    const rawAr = rec.asymmetricRisk as Record<string, unknown>;
    const arThreshold = normalizeQuantile(rawAr.threshold);
    const arEmpRate =
      rawAr.empiricalFalseAllowRate === null || rawAr.empiricalFalseAllowRate === undefined
        ? null
        : rawAr.empiricalFalseAllowRate;
    if (
      typeof rawAr.maxFalseAllowRate !== 'number' ||
      !Number.isFinite(rawAr.maxFalseAllowRate) ||
      rawAr.maxFalseAllowRate <= 0 ||
      rawAr.maxFalseAllowRate >= 1 ||
      typeof rawAr.delta !== 'number' ||
      !Number.isFinite(rawAr.delta) ||
      rawAr.delta <= 0 ||
      rawAr.delta >= 1 ||
      arThreshold < 0 ||
      (Number.isFinite(arThreshold) && arThreshold > 1) ||
      typeof rawAr.feasible !== 'boolean' ||
      typeof rawAr.minZeroErrorSamples !== 'number' ||
      !Number.isInteger(rawAr.minZeroErrorSamples) ||
      rawAr.minZeroErrorSamples < 1 ||
      typeof rawAr.allowedCount !== 'number' ||
      !Number.isInteger(rawAr.allowedCount) ||
      rawAr.allowedCount < 0 ||
      typeof rawAr.falseAllowCount !== 'number' ||
      !Number.isInteger(rawAr.falseAllowCount) ||
      rawAr.falseAllowCount < 0 ||
      typeof rawAr.totalCount !== 'number' ||
      !Number.isInteger(rawAr.totalCount) ||
      rawAr.totalCount < 0 ||
      typeof rawAr.allowCoverage !== 'number' ||
      !Number.isFinite(rawAr.allowCoverage) ||
      rawAr.allowCoverage < 0 ||
      rawAr.allowCoverage > 1 ||
      (arEmpRate !== null && (typeof arEmpRate !== 'number' || !Number.isFinite(arEmpRate) || arEmpRate < 0 || arEmpRate > 1)) ||
      typeof rawAr.upperFalseAllowBound !== 'number' ||
      !Number.isFinite(rawAr.upperFalseAllowBound) ||
      rawAr.upperFalseAllowBound < 0 ||
      rawAr.upperFalseAllowBound > 1
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        'Invalid asymmetricRisk numeric/boolean fields in SplitConformalArtifact.',
      );
    }
    asymmetricRisk = {
      maxFalseAllowRate: rawAr.maxFalseAllowRate,
      delta: rawAr.delta,
      threshold: arThreshold,
      feasible: rawAr.feasible,
      minZeroErrorSamples: rawAr.minZeroErrorSamples,
      allowedCount: rawAr.allowedCount,
      falseAllowCount: rawAr.falseAllowCount,
      totalCount: rawAr.totalCount,
      allowCoverage: rawAr.allowCoverage,
      empiricalFalseAllowRate: arEmpRate,
      upperFalseAllowBound: rawAr.upperFalseAllowBound,
    };
  }

  let singletonConfidenceThreshold: number | undefined;
  if (rec.singletonConfidenceThreshold !== undefined) {
    const parsedThreshold = normalizeQuantile(rec.singletonConfidenceThreshold);
    if (Number.isFinite(parsedThreshold) && (parsedThreshold < 0 || parsedThreshold > 1)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Invalid singletonConfidenceThreshold in SplitConformalArtifact (${parsedThreshold}).`,
      );
    }
    singletonConfidenceThreshold = parsedThreshold;
  }

  let halfLifeDays: number | undefined;
  if (rec.halfLifeDays !== undefined) {
    if (typeof rec.halfLifeDays !== 'number' || !Number.isFinite(rec.halfLifeDays) || rec.halfLifeDays <= 0) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid halfLifeDays in SplitConformalArtifact.');
    }
    halfLifeDays = rec.halfLifeDays;
  }
  let referenceTimestampIso: string | undefined;
  if (rec.referenceTimestampIso !== undefined) {
    if (typeof rec.referenceTimestampIso !== 'string' || !Number.isFinite(Date.parse(rec.referenceTimestampIso))) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid referenceTimestampIso in SplitConformalArtifact.');
    }
    referenceTimestampIso = rec.referenceTimestampIso;
  }
  let effectiveSampleSize: number | undefined;
  if (rec.effectiveSampleSize !== undefined) {
    if (typeof rec.effectiveSampleSize !== 'number' || !Number.isFinite(rec.effectiveSampleSize) || rec.effectiveSampleSize <= 0) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid effectiveSampleSize in SplitConformalArtifact.');
    }
    effectiveSampleSize = rec.effectiveSampleSize;
  }
  let languageEffectiveSampleSizes: Partial<Record<LanguageTag, number>> | undefined;
  if (rec.languageEffectiveSampleSizes !== undefined) {
    if (typeof rec.languageEffectiveSampleSizes !== 'object' || rec.languageEffectiveSampleSizes === null || Array.isArray(rec.languageEffectiveSampleSizes)) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid languageEffectiveSampleSizes in SplitConformalArtifact.');
    }
    const parsedLangNeff: Partial<Record<LanguageTag, number>> = {};
    for (const lang of ['en', 'ar'] as const) {
      const val = (rec.languageEffectiveSampleSizes as Record<string, unknown>)[lang];
      if (val !== undefined) {
        if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
          throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', `Invalid languageEffectiveSampleSizes.${lang}.`);
        }
        parsedLangNeff[lang] = val;
      }
    }
    languageEffectiveSampleSizes = parsedLangNeff;
  }

  let diagnostics: ArtifactDiagnostics | undefined;
  if (rec.diagnostics !== undefined) {
    if (typeof rec.diagnostics !== 'object' || rec.diagnostics === null || Array.isArray(rec.diagnostics)) {
      throw new DecisionValidationError('ERR_INVALID_CONFORMAL_CONFIG', 'Invalid diagnostics in SplitConformalArtifact.');
    }
    assertSafeConformalObjectKeys(rec.diagnostics as Record<string, unknown>, 'diagnostics');
    const rawWarn = (rec.diagnostics as Record<string, unknown>).warnings;
    if (!Array.isArray(rawWarn) || rawWarn.some((w) => typeof w !== 'string')) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        'Invalid diagnostics.warnings in SplitConformalArtifact.',
      );
    }
    diagnostics = { warnings: rawWarn as readonly string[] };
  }

  const payload = {
    schemaVersion: 1 as const,
    method,
    alpha,
    rapsLambda,
    rapsKReg,
    minLanguageSamples,
    globalQuantile,
    languageQuantiles,
    languageCounts,
    ...(parsedCardinality !== undefined ? parsedCardinality : {}),
    ...(parsedMondrian !== undefined ? parsedMondrian : {}),
    ...(asymmetricRisk !== undefined ? { asymmetricRisk } : {}),
    ...(singletonConfidenceThreshold !== undefined ? { singletonConfidenceThreshold } : {}),
    ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
    ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
    ...(effectiveSampleSize !== undefined ? { effectiveSampleSize } : {}),
    ...(languageEffectiveSampleSizes !== undefined ? { languageEffectiveSampleSizes } : {}),
    totalSamples,
    empiricalCoverageOob,
    ...(diagnostics !== undefined ? { diagnostics } : {}),
  };

  if (typeof rec.artifactSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(rec.artifactSha256)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      'SplitConformalArtifact requires a valid 64-character lowercase hex artifactSha256.',
    );
  }
  const expectedSha256 = computeCanonicalSha256(payload);
  if (rec.artifactSha256 !== expectedSha256) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      'SplitConformalArtifact SHA-256 verification failed.',
    );
  }

  return {
    ...payload,
    artifactSha256: expectedSha256,
  };
}

/**
 * Constructs a Split Conformal prediction set and optional contiguous ordinal interval for `score` questions.
 */
export function buildConformalPredictionSet(input: BuildConformalSetInput): ConformalPredictionSetResult {
  const { probabilities, optionKeys, language, questionType, quantiles, numericLevels } = input;

  if (probabilities.length < 2 || probabilities.length !== optionKeys.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `probabilities (${probabilities.length}) and optionKeys (${optionKeys.length}) must match and have length >= 2.`,
    );
  }
  if (questionType === 'score' && numericLevels !== undefined && numericLevels.length !== probabilities.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_SCORE_LEVELS',
      `numericLevels (${numericLevels.length}) must match probabilities (${probabilities.length}).`,
    );
  }

  const cardBucket = getConformalCardinalityBucket(probabilities.length, questionType);
  const langCardCount = quantiles.languageCardinalityCounts?.[language]?.[cardBucket] ?? 0;
  const langCardQuantile =
    langCardCount >= quantiles.minLanguageSamples
      ? quantiles.languageCardinalityQuantiles?.[language]?.[cardBucket]
      : undefined;
  const cardCount = quantiles.cardinalityCounts?.[cardBucket] ?? 0;
  const cardQuantile =
    cardCount >= quantiles.minLanguageSamples ? quantiles.cardinalityQuantiles?.[cardBucket] : undefined;

  let k38LangQuantile: number | undefined;
  let k38CardQuantile: number | undefined;
  if (cardBucket === 'score_k5') {
    const k38LangCnt = quantiles.languageCardinalityCounts?.[language]?.k3_8 ?? 0;
    if (k38LangCnt >= quantiles.minLanguageSamples) {
      k38LangQuantile = quantiles.languageCardinalityQuantiles?.[language]?.k3_8;
    }
    const k38CardCnt = quantiles.cardinalityCounts?.k3_8 ?? 0;
    if (k38CardCnt >= quantiles.minLanguageSamples) {
      k38CardQuantile = quantiles.cardinalityQuantiles?.k3_8;
    }
  }

  const langCount = quantiles.languageCounts[language] ?? 0;
  const langQuantile =
    langCount >= quantiles.minLanguageSamples ? quantiles.languageQuantiles[language] : undefined;
  const rawCut =
    langCardQuantile ??
    cardQuantile ??
    k38LangQuantile ??
    k38CardQuantile ??
    langQuantile ??
    quantiles.globalQuantile;
  const nonconformityCut = rawCut === null ? Infinity : rawCut;

  const conformalSet: string[] = [];
  const includedIndices: number[] = [];
  const classNonconformityCuts: Record<string, number> | undefined =
    quantiles.alphaByClass !== undefined ? {} : undefined;

  for (let k = 0; k < probabilities.length; k++) {
    const key = optionKeys[k]!;
    const score = computeNonconformityScore(
      probabilities,
      k,
      quantiles.method,
      quantiles.rapsLambda,
      quantiles.rapsKReg,
    );

    let effectiveCut = nonconformityCut;
    if (quantiles.alphaByClass !== undefined) {
      const kStr = String(k);
      const matchedClassKey = Object.hasOwn(quantiles.alphaByClass, key)
        ? key
        : Object.hasOwn(quantiles.alphaByClass, kStr)
          ? kStr
          : undefined;
      if (matchedClassKey !== undefined) {
        const clsAlpha = quantiles.alphaByClass[matchedClassKey]!;
        const minClassSamples = Math.ceil(1 / clsAlpha) - 1;
        const langClassCountsMap = quantiles.languageClassCounts?.[language];
        const langClassCount =
          langClassCountsMap !== undefined && Object.hasOwn(langClassCountsMap, matchedClassKey)
            ? langClassCountsMap[matchedClassKey]!
            : 0;
        const langClassQuantilesMap = quantiles.languageClassQuantiles?.[language];
        const langClassCut =
          langClassCount >= Math.max(quantiles.minLanguageSamples, minClassSamples) &&
          langClassQuantilesMap !== undefined &&
          Object.hasOwn(langClassQuantilesMap, matchedClassKey)
            ? langClassQuantilesMap[matchedClassKey]
            : undefined;
        const globalClassCount =
          quantiles.classCounts !== undefined && Object.hasOwn(quantiles.classCounts, matchedClassKey)
            ? quantiles.classCounts[matchedClassKey]!
            : 0;
        const globalClassCut =
          globalClassCount >= minClassSamples &&
          quantiles.classQuantiles !== undefined &&
          Object.hasOwn(quantiles.classQuantiles, matchedClassKey)
            ? quantiles.classQuantiles[matchedClassKey]
            : Infinity;
        const resolvedCut = langClassCut ?? globalClassCut ?? Infinity;
        effectiveCut = resolvedCut === null ? Infinity : resolvedCut;
        classNonconformityCuts![key] = effectiveCut;
      }
    }

    if (score <= effectiveCut) {
      includedIndices.push(k);
      conformalSet.push(key);
    }
  }

  let emptyFallbackUsed = false;
  if (conformalSet.length === 0 && quantiles.alphaByClass === undefined && input.allowEmptySet !== true) {
    let maxProb = -Infinity;
    for (let k = 0; k < probabilities.length; k++) {
      const pk = probabilities[k]!;
      if (pk > maxProb) {
        maxProb = pk;
      }
    }
    for (let k = 0; k < probabilities.length; k++) {
      if (probabilities[k] === maxProb) {
        includedIndices.push(k);
        conformalSet.push(optionKeys[k]!);
      }
    }
    emptyFallbackUsed = true;
  }

  let ordinalInterval: readonly [number, number] | undefined;
  if (questionType === 'score' && includedIndices.length > 0) {
    const minIdx = Math.min(...includedIndices);
    const maxIdx = Math.max(...includedIndices);
    if (maxIdx - minIdx + 1 > includedIndices.length) {
      includedIndices.length = 0;
      conformalSet.length = 0;
      for (let idx = minIdx; idx <= maxIdx; idx++) {
        includedIndices.push(idx);
        conformalSet.push(optionKeys[idx]!);
      }
    }
    if (numericLevels !== undefined) {
      const minVal = numericLevels[minIdx];
      const maxVal = numericLevels[maxIdx];
      if (minVal !== undefined && maxVal !== undefined) {
        ordinalInterval = [minVal, maxVal];
      }
    }
  }

  const isSingleton = conformalSet.length === 1 && !emptyFallbackUsed;

  return {
    conformalSet,
    includedIndices,
    isSingleton,
    ...(emptyFallbackUsed ? { emptyFallbackUsed: true } : {}),
    nonconformityCut,
    ...(classNonconformityCuts !== undefined ? { classNonconformityCuts } : {}),
    method: quantiles.method,
    alpha: quantiles.alpha,
    ...(ordinalInterval !== undefined ? { ordinalInterval } : {}),
  };
}

// Lanczos approximation for ln(Gamma(z)) with g = 7, n = 9
const LANCZOS_G = 7;
const LANCZOS_COEFFS = [
  0.99999999999980993,
  676.5203681218851,
  -1259.1392167224028,
  771.32342877765313,
  -176.61502916214059,
  12.507343278686905,
  -0.13857109526572012,
  9.9843695780195716e-6,
  1.5056327351493116e-7,
] as const;

function logGamma(z: number): number {
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  const shifted = z - 1;
  let x = LANCZOS_COEFFS[0]!;
  for (let i = 1; i < LANCZOS_COEFFS.length; i++) {
    x += LANCZOS_COEFFS[i]! / (shifted + i);
  }
  const t = shifted + LANCZOS_G + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (shifted + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a: number, b: number, x: number): number {
  const MAXIT = 200;
  const EPS = 3e-14;
  const FPMIN = 1e-300;

  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) {
    d = FPMIN;
  }
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) {
      d = FPMIN;
    }
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) {
      c = FPMIN;
    }
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) {
      d = FPMIN;
    }
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) {
      c = FPMIN;
    }
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) {
      break;
    }
  }
  return h;
}

function regularizedIncompleteBeta(x: number, a: number, b: number): number {
  if (x <= 0) {
    return 0;
  }
  if (x >= 1) {
    return 1;
  }
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x),
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

function invertRegularizedBeta(targetP: number, a: number, b: number): number {
  let lo = 0;
  let hi = 1;
  for (let iter = 0; iter < 80; iter++) {
    const mid = 0.5 * (lo + hi);
    const val = regularizedIncompleteBeta(mid, a, b);
    if (val < targetP) {
      lo = mid;
    } else {
      hi = mid;
    }
    if (hi - lo < 1e-14) {
      break;
    }
  }
  return 0.5 * (lo + hi);
}

/**
 * Computes exact Clopper-Pearson binomial confidence interval via incomplete beta quantile inversion.
 */
export function computeClopperPearsonInterval(
  successes: number,
  total: number,
  confidence = 0.95,
): ClopperPearsonInterval {
  if (!Number.isInteger(total) || total < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `total must be an integer >= 1 (got ${total}).`);
  }
  if (!Number.isInteger(successes) || successes < 0 || successes > total) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `successes must be an integer in [0, ${total}] (got ${successes}).`,
    );
  }
  if (!Number.isFinite(confidence) || confidence <= 0 || confidence >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `confidence must be in (0, 1), got ${confidence}.`);
  }

  const alpha = 1 - confidence;
  const lower =
    successes === 0
      ? 0
      : successes === total
        ? Math.pow(alpha / 2, 1 / total)
        : invertRegularizedBeta(alpha / 2, successes, total - successes + 1);

  const upper =
    successes === total
      ? 1
      : successes === 0
        ? 1 - Math.pow(alpha / 2, 1 / total)
        : invertRegularizedBeta(1 - alpha / 2, successes + 1, total - successes);

  return {
    lower,
    upper,
    confidence,
    successes,
    total,
    pointEstimate: successes / total,
  };
}

/**
 * Exact finite-sample minimum sample size n_min(0, maxError, delta) required so 0 observed errors
 * certify P(error > maxError) <= delta under Clopper-Pearson inversion.
 */
export function computeMinZeroErrorSampleSize(maxError: number, delta = 0.10): number {
  if (!Number.isFinite(maxError) || maxError <= 0 || maxError >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `maxError must be in (0, 1), got ${maxError}.`);
  }
  if (!Number.isFinite(delta) || delta <= 0 || delta >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `delta must be in (0, 1), got ${delta}.`);
  }
  return Math.ceil(Math.log(delta) / Math.log(1 - maxError));
}

/**
 * Minimum zero-error sample size required for Bonferroni LTT threshold fitting across `gridSize`
 * hypotheses at FWER `delta` (e.g., 104 for 5% error and 528 for 1% error at delta=0.10, grid=20).
 */
export function fitBonferroniMinZeroErrorSamples(
  maxError: number,
  delta = 0.10,
  gridSize: number = DEFAULT_LTT_CONFIDENCE_GRID.length,
): number {
  if (!Number.isInteger(gridSize) || gridSize < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `gridSize must be an integer >= 1, got ${gridSize}.`);
  }
  return computeMinZeroErrorSampleSize(maxError, delta / gridSize);
}

/**
 * Minimum zero-error sample size required for single-hypothesis test evaluation at a fixed
 * threshold with error `<= maxError` and confidence `1 - delta` (e.g., 45 for 5% and 230 for 1% at delta=0.10).
 */
export function evalSingleHypothesisMinZeroErrorSamples(maxError: number, delta = 0.10): number {
  return computeMinZeroErrorSampleSize(maxError, delta);
}

/**
 * Exact one-sided Clopper-Pearson (1 - delta) upper confidence bound on Bernoulli error rate
 * given `errors` observed errors out of `total` accepted predictions.
 */
export function computeClopperPearsonUpperErrorBound(
  errors: number,
  total: number,
  delta = 0.10,
): number {
  if (!Number.isInteger(total) || total < 0) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `total must be an integer >= 0 (got ${total}).`);
  }
  if (!Number.isInteger(errors) || errors < 0 || errors > total) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `errors must be an integer in [0, ${total}] (got ${errors}).`,
    );
  }
  if (!Number.isFinite(delta) || delta <= 0 || delta >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `delta must be in (0, 1), got ${delta}.`);
  }
  if (total === 0 || errors >= total) {
    return 1.0;
  }
  if (errors === 0) {
    return 1 - Math.pow(delta, 1 / total);
  }
  return invertRegularizedBeta(1 - delta, errors + 1, total - errors);
}

function validateSelectiveSamples(samples: readonly SelectivePredictionSample[]): void {
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    if (!Number.isFinite(s.confidence) || s.confidence < 0 || s.confidence > 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Selective sample ${i} confidence must be in [0, 1] (got ${s.confidence}).`,
      );
    }
    if (typeof s.correct !== 'boolean') {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Selective sample ${i} correct must be boolean.`,
      );
    }
    if (s.isOod !== undefined && typeof s.isOod !== 'boolean') {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Selective sample ${i} isOod must be boolean when present.`,
      );
    }
  }
}

function normalizeLttConfidenceGrid(rawGrid: readonly number[] | undefined): readonly number[] {
  if (rawGrid === undefined) {
    return DEFAULT_LTT_CONFIDENCE_GRID;
  }
  if (!Array.isArray(rawGrid) || rawGrid.length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'candidateGrid must be a non-empty array of confidence thresholds in [0, 1].',
    );
  }
  const unique = new Set<number>();
  for (let i = 0; i < rawGrid.length; i++) {
    const g = rawGrid[i];
    if (typeof g !== 'number' || !Number.isFinite(g) || g < 0 || g > 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `candidateGrid[${i}] must be a finite number in [0, 1] (got ${String(g)}).`,
      );
    }
    unique.add(g);
  }
  return Array.from(unique).sort((a, b) => a - b);
}

/**
 * Fits the lowest confidence threshold on a pre-committed confidence grid whose multiplicity-adjusted
 * Clopper-Pearson one-sided `(1 - delta / |Lambda|)` upper error bound on accepted samples
 * (`confidence >= tau`, treating accepted OOD items as errors) stays `<= maxError`.
 * Controls FWER `<= delta` via Fixed-Grid Bonferroni Learn-Then-Test across all hypotheses and
 * fails closed at `Infinity` when sample budget or accuracy is insufficient.
 */
export function fitSelectiveThresholdForMaxError(
  samples: readonly SelectivePredictionSample[],
  options: FitSelectiveThresholdOptions,
): SelectiveThresholdFitResult {
  const delta = options.delta ?? 0.10;
  const maxError = options.maxError;
  if (!Number.isFinite(maxError) || maxError <= 0 || maxError >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `maxError must be in (0, 1), got ${maxError}.`);
  }
  if (!Number.isFinite(delta) || delta <= 0 || delta >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `delta must be in (0, 1), got ${delta}.`);
  }
  const grid = normalizeLttConfidenceGrid(options.candidateGrid);
  const alphaEff = delta / grid.length;
  const minZeroErrorSamples = fitBonferroniMinZeroErrorSamples(maxError, delta, grid.length);
  const singleHypothesisMinZero = evalSingleHypothesisMinZeroErrorSamples(maxError, delta);
  validateSelectiveSamples(samples);

  const totalCount = samples.length;
  if (totalCount < minZeroErrorSamples) {
    return {
      threshold: Number.POSITIVE_INFINITY,
      feasible: false,
      maxError,
      delta,
      minZeroErrorSamples,
      fitBonferroniMinZeroErrorSamples: minZeroErrorSamples,
      evalSingleHypothesisMinZeroErrorSamples: singleHypothesisMinZero,
      acceptedCount: 0,
      acceptedErrors: 0,
      totalCount,
      calibrationCoverage: 0,
      calibrationErrorRate: null,
      upperErrorBound: 1.0,
    };
  }

  const bucketCounts = new Int32Array(grid.length);
  const bucketErrors = new Int32Array(grid.length);
  const gridMin = grid[0]!;

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    if (s.confidence < gridMin) {
      continue;
    }
    // Find largest grid index g with grid[g] <= s.confidence
    let lo = 0;
    let hi = grid.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (grid[mid]! <= s.confidence) {
        lo = mid;
      } else {
        hi = mid - 1;
      }
    }
    bucketCounts[lo] = bucketCounts[lo]! + 1;
    if (!(s.correct && s.isOod !== true)) {
      bucketErrors[lo] = bucketErrors[lo]! + 1;
    }
  }

  let cumAccepted = 0;
  let cumErrors = 0;
  let bestThreshold = Number.POSITIVE_INFINITY;
  let bestAccepted = 0;
  let bestErrors = 0;
  let bestUcb = 1.0;

  for (let g = grid.length - 1; g >= 0; g--) {
    cumAccepted += bucketCounts[g]!;
    cumErrors += bucketErrors[g]!;
    if (cumAccepted >= minZeroErrorSamples && (alphaEff > 0.5 || cumErrors / cumAccepted < maxError)) {
      const ucb = computeClopperPearsonUpperErrorBound(cumErrors, cumAccepted, alphaEff);
      if (ucb <= maxError && cumAccepted > bestAccepted) {
        bestThreshold = grid[g]!;
        bestAccepted = cumAccepted;
        bestErrors = cumErrors;
        bestUcb = ucb;
      }
    }
  }

  const feasible = Number.isFinite(bestThreshold) && bestAccepted > 0;
  return {
    threshold: bestThreshold,
    feasible,
    maxError,
    delta,
    minZeroErrorSamples,
    fitBonferroniMinZeroErrorSamples: minZeroErrorSamples,
    evalSingleHypothesisMinZeroErrorSamples: singleHypothesisMinZero,
    acceptedCount: bestAccepted,
    acceptedErrors: bestErrors,
    totalCount,
    calibrationCoverage: totalCount > 0 ? bestAccepted / totalCount : 0,
    calibrationErrorRate: bestAccepted > 0 ? bestErrors / bestAccepted : null,
    upperErrorBound: bestUcb,
  };
}

/**
 * Evaluates selective automation coverage & exact Clopper-Pearson upper error bound at `threshold`.
 * Explicitly tags `'calibrated_oof'` vs `'empirical_sweep'` and treats accepted OOD predictions as errors.
 */
export function evaluateSafeAutomationAtThreshold(
  samples: readonly SelectivePredictionSample[],
  options: EvaluateSafeAutomationOptions,
): SafeAutomationEvaluationResult {
  const delta = options.delta ?? 0.10;
  const maxError = options.maxError;
  const threshold = options.threshold;
  const evaluationTag = options.evaluationTag;

  if (evaluationTag !== 'calibrated_oof' && evaluationTag !== 'empirical_sweep') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `evaluationTag must be 'calibrated_oof' or 'empirical_sweep' (got ${String(evaluationTag)}).`,
    );
  }
  if (Number.isNaN(threshold) || threshold === -Infinity || threshold < 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `threshold must be >= 0 or +Infinity (got ${String(threshold)}).`,
    );
  }
  const minZeroErrorSamples = evalSingleHypothesisMinZeroErrorSamples(maxError, delta);
  const fitBonferroniMinZero = fitBonferroniMinZeroErrorSamples(maxError, delta);
  validateSelectiveSamples(samples);

  let acceptedCount = 0;
  let acceptedErrors = 0;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    if (s.confidence >= threshold) {
      acceptedCount += 1;
      if (!(s.correct && s.isOod !== true)) {
        acceptedErrors += 1;
      }
    }
  }

  const totalCount = samples.length;
  const coverage = totalCount > 0 ? acceptedCount / totalCount : 0;
  const empiricalErrorRate = acceptedCount > 0 ? acceptedErrors / acceptedCount : null;
  const upperErrorBound = computeClopperPearsonUpperErrorBound(acceptedErrors, acceptedCount, delta);
  const riskGuaranteeSatisfied = acceptedCount === 0 ? true : upperErrorBound <= maxError;
  const breachMargin = maxError + Math.max(0.005, 0.2 * maxError);
  const miscalibratedRiskBreach = empiricalErrorRate !== null && empiricalErrorRate > breachMargin;

  return {
    evaluationTag,
    threshold,
    maxError,
    delta,
    minZeroErrorSamples,
    fitBonferroniMinZeroErrorSamples: fitBonferroniMinZero,
    evalSingleHypothesisMinZeroErrorSamples: minZeroErrorSamples,
    totalCount,
    acceptedCount,
    acceptedErrors,
    coverage,
    empiricalErrorRate,
    upperErrorBound,
    riskGuaranteeSatisfied,
    miscalibratedRiskBreach,
  };
}

/**
 * Fits the lowest allow-confidence threshold satisfying Clopper-Pearson
 * P(falseAllowRate > maxFalseAllowRate) <= delta, failing closed at +Infinity
 * when the finite-sample floor n_min is unmet or empirical false-allows violate the bound.
 */
export function fitAsymmetricFalseAllowThreshold(
  samples: readonly AsymmetricRiskCalibrationSample[],
  options: AsymmetricRiskFitOptions,
): AsymmetricRiskFitResult {
  const maxFalseAllowRate = options.maxFalseAllowRate;
  const delta = options.delta ?? 0.10;
  const selectiveSamples: SelectivePredictionSample[] = samples.map((s) => ({
    confidence: s.allowConfidence,
    correct: !s.isFalseAllow,
    ...(s.isOod !== undefined ? { isOod: s.isOod } : {}),
  }));
  const fit = fitSelectiveThresholdForMaxError(selectiveSamples, {
    maxError: maxFalseAllowRate,
    delta,
    ...(options.candidateGrid !== undefined ? { candidateGrid: options.candidateGrid } : {}),
  });
  return {
    maxFalseAllowRate: fit.maxError,
    delta: fit.delta,
    threshold: fit.threshold,
    feasible: fit.feasible,
    minZeroErrorSamples: fit.minZeroErrorSamples,
    allowedCount: fit.acceptedCount,
    falseAllowCount: fit.acceptedErrors,
    totalCount: fit.totalCount,
    allowCoverage: fit.calibrationCoverage,
    empiricalFalseAllowRate: fit.calibrationErrorRate,
    upperFalseAllowBound: fit.upperErrorBound,
  };
}

export interface AsymmetricRiskEvaluationResult {
  readonly permitted: boolean;
  readonly effectiveThreshold: number;
  readonly maxFalseAllowRate: number;
  readonly reason: string;
}

/**
 * Evaluates a candidate allow confidence against an asymmetric false-allow risk budget.
 * Fails closed when threshold is non-finite (+Infinity) or calibratedUpperBound > maxFalseAllowRate.
 */
export function evaluateAsymmetricFalseAllowRisk(
  allowConfidence: number,
  config: AsymmetricRiskConfig,
): AsymmetricRiskEvaluationResult {
  const maxFalseAllowRate = config.maxFalseAllowRate;
  const delta = config.delta ?? 0.10;
  if (!Number.isFinite(maxFalseAllowRate) || maxFalseAllowRate <= 0 || maxFalseAllowRate >= 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `maxFalseAllowRate must be strictly in (0, 1), got ${String(maxFalseAllowRate)}.`,
    );
  }
  if (!Number.isFinite(delta) || delta <= 0 || delta >= 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `asymmetricRisk.delta must be strictly in (0, 1), got ${String(delta)}.`,
    );
  }
  if (!Number.isFinite(allowConfidence) || allowConfidence < 0 || allowConfidence > 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `allowConfidence must be in [0, 1], got ${String(allowConfidence)}.`,
    );
  }

  const effectiveThreshold = config.threshold ?? 1 - maxFalseAllowRate;
  if (
    Number.isNaN(effectiveThreshold) ||
    effectiveThreshold < 0 ||
    (Number.isFinite(effectiveThreshold) && effectiveThreshold > 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `asymmetricRisk.threshold must be in [0, 1] or +Infinity (got ${String(effectiveThreshold)}).`,
    );
  }

  if (config.calibratedUpperBound !== undefined && config.calibratedUpperBound > maxFalseAllowRate) {
    return {
      permitted: false,
      effectiveThreshold,
      maxFalseAllowRate,
      reason: `Asymmetric Clopper-Pearson upper false-allow bound (${config.calibratedUpperBound.toFixed(4)}) exceeds maxFalseAllowRate (${maxFalseAllowRate}).`,
    };
  }

  if (!Number.isFinite(effectiveThreshold)) {
    return {
      permitted: false,
      effectiveThreshold,
      maxFalseAllowRate,
      reason: `Asymmetric risk calibration failed closed (+Infinity threshold) for maxFalseAllowRate=${maxFalseAllowRate}.`,
    };
  }

  if (allowConfidence < effectiveThreshold) {
    return {
      permitted: false,
      effectiveThreshold,
      maxFalseAllowRate,
      reason: `Allow confidence ${allowConfidence.toFixed(4)} < asymmetric threshold ${effectiveThreshold.toFixed(4)} (maxFalseAllowRate=${maxFalseAllowRate}).`,
    };
  }

  return {
    permitted: true,
    effectiveThreshold,
    maxFalseAllowRate,
    reason: `Allow confidence ${allowConfidence.toFixed(4)} >= asymmetric threshold ${effectiveThreshold.toFixed(4)}.`,
  };
}

export interface LeaveOneOutConformalCoverageResult {
  readonly totalSamples: number;
  readonly coveredCount: number;
  readonly rawCoveredCount: number;
  readonly emptySetCount: number;
  readonly trueSingletonCount: number;
  readonly looCoverage: number;
  readonly rawCoverageNoFallback: number;
  readonly fallbackCoverage: number;
  readonly emptySetRate: number;
  readonly trueSingletonRate: number;
  readonly meanSetSize: number;
}

/**
 * Computes genuine out-of-sample Leave-One-Out Split Conformal coverage over calibration samples.
 */
export function computeLeaveOneOutConformalCoverage(
  samples: readonly ConformalCalibrationSample[],
  options: SplitConformalOptions & { readonly allowEmptySet?: boolean } = {},
): LeaveOneOutConformalCoverageResult {
  if (samples.length < 2) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Leave-one-out conformal evaluation requires at least 2 samples (got ${samples.length}).`,
    );
  }
  const allowEmptySet = options.allowEmptySet ?? false;
  let coveredCount = 0;
  let rawCoveredCount = 0;
  let emptySetCount = 0;
  let trueSingletonCount = 0;
  let sumSetSize = 0;

  for (let i = 0; i < samples.length; i++) {
    const train: ConformalCalibrationSample[] = [];
    for (let j = 0; j < samples.length; j++) {
      if (j !== i) {
        train.push(samples[j]!);
      }
    }
    const quantiles = fitSplitConformalQuantiles(train, options);
    const held = samples[i]!;
    const optionKeys = held.probabilities.map((_, idx) => String(idx));
    const res = buildConformalPredictionSet({
      probabilities: held.probabilities,
      optionKeys,
      language: held.language,
      questionType: held.questionType ?? 'choice',
      quantiles,
      allowEmptySet,
    });
    const wasEmptyBeforeFallback = res.emptyFallbackUsed === true || res.conformalSet.length === 0;
    if (wasEmptyBeforeFallback) {
      emptySetCount += 1;
    }
    if (res.isSingleton) {
      trueSingletonCount += 1;
    }
    sumSetSize += res.conformalSet.length;
    const hit = res.includedIndices.includes(held.labelIndex);
    if (hit) {
      coveredCount += 1;
      if (!wasEmptyBeforeFallback) {
        rawCoveredCount += 1;
      }
    }
  }

  return {
    totalSamples: samples.length,
    coveredCount,
    rawCoveredCount,
    emptySetCount,
    trueSingletonCount,
    looCoverage: coveredCount / samples.length,
    rawCoverageNoFallback: rawCoveredCount / samples.length,
    fallbackCoverage: coveredCount / samples.length,
    emptySetRate: emptySetCount / samples.length,
    trueSingletonRate: trueSingletonCount / samples.length,
    meanSetSize: sumSetSize / samples.length,
  };
}

export interface DisjointCalibrationConformalSplitOptions<T = unknown> {
  /** Fraction of samples assigned to the disjoint conformal quantile split (default `0.5`, strictly in `(0, 1)`). */
  readonly conformalFraction?: number;
  /** Deterministic PRNG seed for stratified splitting (default `42`). */
  readonly seed?: number;
  /**
   * Optional stratification key extractor. When omitted, stratifies by
   * `language`, `questionType`/`type`, and `labelIndex` if present on each item.
   */
  readonly getStratumKey?: (item: T, index: number) => string;
}

export interface DisjointCalibrationConformalSplitResult<T> {
  /** Disjoint split used exclusively for temperature scaling & CV hyperparameter selection. */
  readonly calibrationSplit: readonly T[];
  /** Disjoint held-out split used exclusively for split-conformal quantile & LTT estimation. */
  readonly conformalSplit: readonly T[];
  readonly calibrationIndices: readonly number[];
  readonly conformalIndices: readonly number[];
  readonly conformalFraction: number;
  readonly seed: number;
}

/**
 * Explicitly decouples the three orthogonal uncertainty & risk controls across J-Decision:
 * 1. **Split Conformal (`alpha`, e.g. `0.10`):** finite-sample marginal coverage guarantee
 *    (`P(Y ∈ C(X)) >= 1 - alpha`, e.g. 90% coverage over prediction sets) calibrated on a
 *    held-out/disjoint conformal split.
 * 2. **Operational Confidence Floor (`minAllowConfidence`, e.g. `0.85` standard / `0.94` strict):**
 *    RiskGate business-policy confidence bar controlling allow vs step-up friction.
 * 3. **Bonferroni Learn-Then-Test (`LTT`, `fitSelectiveThresholdForMaxError` / `fitAsymmetricFalseAllowThreshold`):**
 *    finite-sample Clopper-Pearson upper confidence bound guaranteeing selective error / false-allow
 *    rate `<= maxError` (with FWER `<= delta`, e.g. `SAC@5%` / `SAC@1%`).
 */
export interface DecisionLayerControlGuarantees {
  readonly conformalAlpha: number;
  readonly conformalNominalCoverage: number;
  readonly operationalMinAllowConfidence: {
    readonly standard: 0.85;
    readonly strict: 0.94;
  };
  readonly lttControlMode: 'bonferroni_clopper_pearson';
}

export function describeDecisionLayerControlGuarantees(
  conformalAlpha = 0.1,
): DecisionLayerControlGuarantees {
  if (!Number.isFinite(conformalAlpha) || conformalAlpha <= 0 || conformalAlpha >= 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `conformalAlpha must be finite and in (0, 1) (got ${String(conformalAlpha)}).`,
    );
  }
  return {
    conformalAlpha,
    conformalNominalCoverage: Number((1 - conformalAlpha).toFixed(6)),
    operationalMinAllowConfidence: {
      standard: 0.85,
      strict: 0.94,
    },
    lttControlMode: 'bonferroni_clopper_pearson',
  };
}

function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function defaultDisjointStratumKey(item: unknown): string {
  if (typeof item !== 'object' || item === null) {
    return 'global';
  }
  const rec = item as Record<string, unknown>;
  const lang = typeof rec.language === 'string' ? rec.language : 'any';
  const qType =
    typeof rec.questionType === 'string'
      ? rec.questionType
      : typeof rec.type === 'string'
        ? rec.type
        : 'any';
  const label = typeof rec.labelIndex === 'number' ? String(rec.labelIndex) : 'any';
  return `${lang}:${qType}:${label}`;
}

/**
 * Deterministically partitions a labeled calibration dataset into strictly disjoint
 * `calibrationSplit` (`D_temp` for temperature scaling / CV hyperparameter selection)
 * and `conformalSplit` (`D_conf` for split-conformal quantile estimation) while preserving
 * language / primitive / label stratification.
 *
 * Eliminates post-selection leakage between temperature fitting and conformal quantiles
 * so split-conformal finite-sample exchangeability holds cleanly.
 */
export function splitDisjointCalibrationConformal<T>(
  items: readonly T[],
  options: DisjointCalibrationConformalSplitOptions<T> = {},
): DisjointCalibrationConformalSplitResult<T> {
  if (items.length < 4) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Disjoint calibration/conformal split requires at least 4 samples (got ${items.length}).`,
    );
  }
  const conformalFraction = options.conformalFraction ?? 0.5;
  if (!Number.isFinite(conformalFraction) || conformalFraction <= 0 || conformalFraction >= 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `conformalFraction must be finite and strictly in (0, 1) (got ${String(conformalFraction)}).`,
    );
  }
  const seed = options.seed ?? 42;
  if (!Number.isInteger(seed)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `seed must be an integer (got ${String(seed)}).`,
    );
  }

  const getKey = options.getStratumKey ?? ((item: T) => defaultDisjointStratumKey(item));
  const strata = new Map<string, number[]>();
  for (let i = 0; i < items.length; i += 1) {
    const key = getKey(items[i]!, i);
    let bucket = strata.get(key);
    if (bucket === undefined) {
      bucket = [];
      strata.set(key, bucket);
    }
    bucket.push(i);
  }

  const rng = mulberry32(seed);
  const sortedKeys = [...strata.keys()].sort();
  const calIndices: number[] = [];
  const confIndices: number[] = [];
  const targetConfTotal = Math.max(2, Math.min(items.length - 2, Math.round(items.length * conformalFraction)));

  // Shuffle within each stratum deterministically and assign proportional counts
  const remainders: { readonly idx: number; readonly frac: number }[] = [];
  for (const key of sortedKeys) {
    const indices = strata.get(key)!;
    for (let i = indices.length - 1; i > 0; i -= 1) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = indices[i]!;
      indices[i] = indices[j]!;
      indices[j] = tmp;
    }
    const exactConf = indices.length * conformalFraction;
    const baseConf = Math.floor(exactConf);
    const frac = exactConf - baseConf;
    for (let k = 0; k < baseConf; k += 1) {
      confIndices.push(indices[k]!);
    }
    for (let k = baseConf; k < indices.length; k += 1) {
      if (k === baseConf && frac > 0) {
        remainders.push({ idx: indices[k]!, frac });
      } else {
        calIndices.push(indices[k]!);
      }
    }
  }

  // Distribute fractional remainders by largest remainder to hit targetConfTotal exactly
  remainders.sort((a, b) => b.frac - a.frac || a.idx - b.idx);
  for (const rem of remainders) {
    if (confIndices.length < targetConfTotal) {
      confIndices.push(rem.idx);
    } else {
      calIndices.push(rem.idx);
    }
  }

  // Guard minimum 2 samples in each split even under skewed tiny strata
  while (confIndices.length < 2 && calIndices.length > 2) {
    confIndices.push(calIndices.pop()!);
  }
  while (calIndices.length < 2 && confIndices.length > 2) {
    calIndices.push(confIndices.pop()!);
  }

  calIndices.sort((a, b) => a - b);
  confIndices.sort((a, b) => a - b);

  return {
    calibrationSplit: calIndices.map((idx) => items[idx]!),
    conformalSplit: confIndices.map((idx) => items[idx]!),
    calibrationIndices: calIndices,
    conformalIndices: confIndices,
    conformalFraction,
    seed,
  };
}
