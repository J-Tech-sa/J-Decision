import { isPromptTemplateFormat, type PromptTemplateFormat } from './prompt-compiler.ts';
import {
  computeCanonicalSha256,
  DecisionValidationError,
  type LanguageTag,
  type QuestionPrimitiveType,
} from './schema.ts';

export type HierarchicalParentMode = 'language' | 'primitive_cardinality';
export type CalibrationObjective = 'nll' | 'nll_brier';

export interface CalibrationSample {
  readonly logits: readonly number[];
  readonly labelIndex: number;
  readonly language: LanguageTag;
  readonly questionType: QuestionPrimitiveType;
  readonly timestampIso?: string;
  readonly weight?: number;
  readonly priorLogits?: readonly number[];
}

export type PriorDebiasingByPrimitive = Partial<Record<QuestionPrimitiveType, boolean>>;

export interface CalibratorDiagnostics {
  readonly warnings: readonly string[];
}

export interface StratifiedCalibratorOptions {
  readonly minStratumSamples?: number;
  readonly l2Lambda?: number;
  readonly numFolds?: number;
  readonly minTemperature?: number;
  readonly stratifyByCardinality?: boolean;
  readonly hierarchicalParent?: HierarchicalParentMode;
  readonly hierarchicalPriorStrength?: number;
  readonly recommendedUsePriorDebiasing?: boolean;
  readonly recommendedPriorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  readonly objective?: CalibrationObjective;
  readonly halfLifeDays?: number;
  readonly referenceTimestampIso?: string;
  readonly promptTemplateFormat?: PromptTemplateFormat;
  readonly modelId?: string;
}

export interface StratifiedTemperatureCalibrator {
  readonly schemaVersion: 1;
  readonly globalTemperature: number;
  readonly languageTemperatures: Partial<Record<LanguageTag, number>>;
  readonly stratumTemperatures: Readonly<Record<string, number>>;
  readonly stratumCounts: Readonly<Record<string, number>>;
  readonly languageCounts: Partial<Record<LanguageTag, number>>;
  readonly minStratumSamples: number;
  readonly l2Lambda: number;
  readonly objective?: CalibrationObjective;
  readonly stratifyByCardinality?: boolean;
  readonly hierarchicalParent?: HierarchicalParentMode;
  readonly primitiveCardinalityTemperatures?: Readonly<Record<string, number>>;
  readonly primitiveCardinalityCounts?: Readonly<Record<string, number>>;
  readonly hierarchicalPriorStrength?: number;
  readonly recommendedUsePriorDebiasing?: boolean;
  readonly recommendedPriorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  readonly halfLifeDays?: number;
  readonly referenceTimestampIso?: string;
  readonly effectiveSampleSize?: number;
  readonly stratumEffectiveSampleSizes?: Readonly<Record<string, number>>;
  readonly promptTemplateFormat?: PromptTemplateFormat;
  readonly modelId?: string;
  readonly totalSamples: number;
  readonly oofProbabilities: readonly (readonly number[])[];
  readonly oofTemperatures: readonly number[];
  readonly sampleEceBefore: number;
  readonly sampleEceAfterOof: number;
  readonly sampleEceAdaptiveOof?: number;
  readonly sampleBrierAfterOof?: number;
  readonly sampleNllAfterOof?: number;
  readonly selectedL2Lambda?: number;
  readonly selectedHierarchicalPriorStrength?: number;
  readonly selectionMode?: 'stratified_oof' | 'global_oof' | 'identity_fallback';
  readonly diagnostics?: CalibratorDiagnostics;
  readonly artifactSha256: string;
}

export interface StratifiedCalibrationResult {
  readonly probabilities: number[];
  readonly temperatureUsed: number;
}

export interface DirichletCalibratorOptions {
  readonly l2OffDiag?: number;
  readonly l2Diag?: number;
  readonly l2Bias?: number;
  readonly learningRate?: number;
  readonly maxEpochs?: number;
}

export interface DirichletCalibrator {
  readonly schemaVersion: 1;
  readonly numClasses: number;
  readonly weights: readonly (readonly number[])[];
  readonly bias: readonly number[];
  readonly sampleCount: number;
  readonly l2OffDiag: number;
  readonly l2Diag: number;
  readonly l2Bias: number;
  readonly nllBefore: number;
  readonly nllAfter: number;
  readonly artifactSha256: string;
}

export interface EmLabelShiftResult {
  readonly shiftedProbabilities: number[][];
  readonly estimatedTargetPriors: number[];
  readonly iterations: number;
  readonly converged: boolean;
}

/**
 * Numerically stable log-sum-exp over logits.
 */
export function logSumExp(logits: readonly number[]): number {
  if (logits.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'logSumExp requires at least one logit.');
  }
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]!;
    if (Number.isNaN(v) || v === Infinity) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid logit value (${v}) at index ${i}.`);
    }
    if (v > maxVal) {
      maxVal = v;
    }
  }
  if (maxVal === -Infinity) {
    return -Infinity;
  }
  let sumExp = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]!;
    if (v > -Infinity) {
      sumExp += Math.exp(v - maxVal);
    }
  }
  return maxVal + Math.log(sumExp);
}

/**
 * Numerically stable softmax normalizing logits to a probability simplex.
 */
export function softmax(logits: readonly number[]): number[] {
  const lse = logSumExp(logits);
  if (!Number.isFinite(lse)) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Cannot compute softmax when all logits are -Infinity.');
  }
  const out = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = logits[i]!;
    const p = v === -Infinity ? 0 : Math.exp(v - lse);
    out[i] = p;
    sum += p;
  }
  if (sum <= 0 || !Number.isFinite(sum)) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Softmax normalization failed.');
  }
  for (let i = 0; i < out.length; i++) {
    out[i] = out[i]! / sum;
  }
  return out;
}

/**
 * Subtracts zero-mean centered content-free prior logits so constant shifts in prior logits cancel out.
 */
export function applyPriorDebiasing(
  logits: readonly number[],
  priorLogits: readonly number[],
  alpha = 1.0,
): number[] {
  if (logits.length === 0 || logits.length !== priorLogits.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Logits (${logits.length}) and priorLogits (${priorLogits.length}) must be non-empty and equal length.`,
    );
  }
  if (!Number.isFinite(alpha)) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `alpha must be finite (got ${alpha}).`);
  }

  let priorSum = 0;
  for (let i = 0; i < priorLogits.length; i++) {
    const p = priorLogits[i]!;
    const z = logits[i]!;
    if (!Number.isFinite(p) || !Number.isFinite(z)) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Logits and priorLogits must be finite numbers.');
    }
    priorSum += p;
  }
  const meanPrior = priorSum / priorLogits.length;

  const out = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    out[i] = logits[i]! - alpha * (priorLogits[i]! - meanPrior);
  }
  return out;
}

function validateLogitsAndLabels(
  logitsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  requireSameDim: boolean,
): number {
  if (logitsList.length === 0 || logitsList.length !== labelIndices.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `logitsList (${logitsList.length}) and labelIndices (${labelIndices.length}) must be non-empty and equal length.`,
    );
  }
  const firstDim = logitsList[0]!.length;
  for (let i = 0; i < logitsList.length; i++) {
    const row = logitsList[i]!;
    const label = labelIndices[i]!;
    if (row.length < 2) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Sample ${i} must have at least 2 classes.`);
    }
    if (requireSameDim && row.length !== firstDim) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Expected dimension ${firstDim} at sample ${i}, got ${row.length}.`,
      );
    }
    if (!Number.isInteger(label) || label < 0 || label >= row.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Sample ${i} labelIndex (${label}) is out of range [0, ${row.length - 1}].`,
      );
    }
    for (let k = 0; k < row.length; k++) {
      if (!Number.isFinite(row[k]!)) {
        throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Non-finite logit at sample ${i}, class ${k}.`);
      }
    }
  }
  return firstDim;
}

export interface RecencyWeightsResult {
  readonly weights: readonly number[];
  readonly effectiveSampleSize: number;
}

/**
 * Computes Kish effective sample size `N_eff = (sum w_i)^2 / (sum w_i^2)` over positive weights.
 */
export function computeEffectiveSampleSize(weights: readonly number[]): number {
  if (weights.length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'computeEffectiveSampleSize requires at least one weight.',
    );
  }
  let sumW = 0;
  let sumW2 = 0;
  for (let i = 0; i < weights.length; i++) {
    const w = weights[i]!;
    if (!Number.isFinite(w) || w <= 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Weight at index ${i} must be finite and > 0 (got ${String(w)}).`,
      );
    }
    sumW += w;
    sumW2 += w * w;
  }
  if (sumW2 <= 0) {
    return 0;
  }
  return (sumW * sumW) / sumW2;
}

/**
 * Computes exponential half-life recency weights `2^(-(ref - ts) / halfLifeDays)`
 * against an explicit deterministic `referenceTimestampIso` (failing closed on future or invalid timestamps).
 */
export function computeRecencyWeights(
  timestampsIso: readonly string[],
  halfLifeDays: number,
  referenceTimestampIso: string,
): RecencyWeightsResult {
  if (timestampsIso.length === 0) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      'computeRecencyWeights requires at least one timestamp.',
    );
  }
  if (!Number.isFinite(halfLifeDays) || halfLifeDays <= 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `halfLifeDays must be finite and > 0 (got ${String(halfLifeDays)}).`,
    );
  }
  if (typeof referenceTimestampIso !== 'string' || referenceTimestampIso.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'referenceTimestampIso must be a non-empty ISO-8601 timestamp string.',
    );
  }
  const refMs = Date.parse(referenceTimestampIso);
  if (!Number.isFinite(refMs)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Invalid referenceTimestampIso "${referenceTimestampIso}".`,
    );
  }

  const weights = new Array<number>(timestampsIso.length);
  const MS_PER_DAY = 86_400_000;
  for (let i = 0; i < timestampsIso.length; i++) {
    const ts = timestampsIso[i];
    if (typeof ts !== 'string' || ts.trim().length === 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Sample ${i} is missing required timestampIso for recency weighting.`,
      );
    }
    const sampleMs = Date.parse(ts);
    if (!Number.isFinite(sampleMs)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Sample ${i} has invalid timestampIso "${ts}".`,
      );
    }
    if (sampleMs > refMs) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Sample ${i} timestampIso "${ts}" is newer than referenceTimestampIso "${referenceTimestampIso}".`,
      );
    }
    const ageDays = (refMs - sampleMs) / MS_PER_DAY;
    const w = Math.pow(2, -ageDays / halfLifeDays);
    weights[i] = Math.max(1e-12, w);
  }

  return {
    weights,
    effectiveSampleSize: computeEffectiveSampleSize(weights),
  };
}

/**
 * Fits a positive temperature scalar T via 1D golden-section search in ln(T) in [ln(minTemperature), 3.5]
 * minimizing mean NLL + l2Lambda * (ln T)^2 + (priorStrength / N_eff) * (ln T - ln T_parent)^2.
 */
export function fitTemperatureScalar(
  logitsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  l2Lambda = 1e-3,
  minTemperature?: number,
  priorLogTemperature?: number,
  priorStrength = 0,
  objectiveMode: CalibrationObjective = 'nll',
  sampleWeights?: readonly number[],
): number {
  validateLogitsAndLabels(logitsList, labelIndices, false);
  if (sampleWeights !== undefined) {
    if (sampleWeights.length !== logitsList.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `sampleWeights length (${sampleWeights.length}) must match logitsList (${logitsList.length}).`,
      );
    }
    for (let i = 0; i < sampleWeights.length; i++) {
      const w = sampleWeights[i]!;
      if (!Number.isFinite(w) || w <= 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `sampleWeights[${i}] must be finite and > 0 (got ${String(w)}).`,
        );
      }
    }
  }
  if (!Number.isFinite(l2Lambda) || l2Lambda < 0) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `l2Lambda must be non-negative and finite (got ${l2Lambda}).`);
  }
  if (!Number.isFinite(priorStrength) || priorStrength < 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `priorStrength must be non-negative and finite (got ${priorStrength}).`,
    );
  }
  if (priorLogTemperature !== undefined && !Number.isFinite(priorLogTemperature)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `priorLogTemperature must be finite when provided (got ${priorLogTemperature}).`,
    );
  }
  if (objectiveMode !== 'nll' && objectiveMode !== 'nll_brier') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `objective must be "nll" or "nll_brier" (got ${String(objectiveMode)}).`,
    );
  }
  const maxLogT = 3.5;
  if (
    minTemperature !== undefined &&
    (!Number.isFinite(minTemperature) ||
      minTemperature < MIN_ALLOWED_TEMPERATURE ||
      minTemperature >= Math.exp(maxLogT))
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `minTemperature must be finite in [${MIN_ALLOWED_TEMPERATURE}, exp(${maxLogT})) (got ${minTemperature}).`,
    );
  }

  const n = logitsList.length;
  let sumW = 0;
  let sumW2 = 0;
  if (sampleWeights !== undefined) {
    for (let i = 0; i < n; i++) {
      const w = sampleWeights[i]!;
      sumW += w;
      sumW2 += w * w;
    }
  } else {
    sumW = n;
    sumW2 = n;
  }
  const nEff = sumW2 > 0 ? (sumW * sumW) / sumW2 : n;
  const priorWeight = priorStrength > 0 && priorLogTemperature !== undefined ? priorStrength / Math.max(1e-9, nEff) : 0;
  const objective = (logT: number): number => {
    const invT = Math.exp(-logT);
    let nllSum = 0;
    let brierSum = 0;
    for (let i = 0; i < n; i++) {
      const row = logitsList[i]!;
      const label = labelIndices[i]!;
      const w = sampleWeights !== undefined ? sampleWeights[i]! : 1;
      let maxScaled = -Infinity;
      for (let k = 0; k < row.length; k++) {
        const s = row[k]! * invT;
        if (s > maxScaled) {
          maxScaled = s;
        }
      }
      let sumExp = 0;
      for (let k = 0; k < row.length; k++) {
        sumExp += Math.exp(row[k]! * invT - maxScaled);
      }
      const lse = maxScaled + Math.log(sumExp);
      nllSum += w * (lse - row[label]! * invT);
      if (objectiveMode === 'nll_brier') {
        for (let k = 0; k < row.length; k++) {
          const pK = Math.exp(row[k]! * invT - lse);
          const diff = pK - (k === label ? 1 : 0);
          brierSum += w * diff * diff;
        }
      }
    }
    const priorPenalty =
      priorWeight > 0 ? priorWeight * (logT - priorLogTemperature!) * (logT - priorLogTemperature!) : 0;
    const effectiveL2 = logT < 0 ? Math.max(l2Lambda, LOW_TEMP_MIN_L2_LAMBDA) : l2Lambda;
    return (nllSum + 0.5 * brierSum) / sumW + effectiveL2 * logT * logT + priorPenalty;
  };

  // Coarse grid search over [minLogT, 3.5] to bracket global minimum safely, then golden-section refine.
  const minLogT = Math.max(
    Math.log(MIN_ALLOWED_TEMPERATURE),
    minTemperature !== undefined ? Math.log(minTemperature) : Math.log(MIN_ALLOWED_TEMPERATURE),
  );
  const gridSteps = 28;
  const stepSize = (maxLogT - minLogT) / gridSteps;

  let bestIdx = 0;
  let bestVal = Infinity;
  for (let i = 0; i <= gridSteps; i++) {
    const u = minLogT + i * stepSize;
    const val = objective(u);
    if (val < bestVal) {
      bestVal = val;
      bestIdx = i;
    }
  }

  let a = minLogT + Math.max(0, bestIdx - 1) * stepSize;
  let b = minLogT + Math.min(gridSteps, bestIdx + 1) * stepSize;
  const invPhi = (Math.sqrt(5) - 1) / 2;
  const invPhi2 = 1 - invPhi;

  let c = a + invPhi2 * (b - a);
  let d = a + invPhi * (b - a);
  let fc = objective(c);
  let fd = objective(d);

  for (let iter = 0; iter < 80 && b - a > 1e-10; iter++) {
    if (fc < fd) {
      b = d;
      d = c;
      fd = fc;
      c = a + invPhi2 * (b - a);
      fc = objective(c);
    } else {
      a = c;
      c = d;
      fc = fd;
      d = a + invPhi * (b - a);
      fd = objective(d);
    }
  }

  const optimalLogT = fc < fd ? c : d;
  return Math.exp(optimalLogT);
}

interface InternalTempFit {
  readonly globalTemperature: number;
  readonly languageTemperatures: Partial<Record<LanguageTag, number>>;
  readonly stratumTemperatures: Record<string, number>;
  readonly languageCounts: Partial<Record<LanguageTag, number>>;
  readonly stratumCounts: Record<string, number>;
  readonly primitiveCardinalityTemperatures?: Record<string, number>;
  readonly primitiveCardinalityCounts?: Record<string, number>;
  readonly stratumEffectiveSampleSizes?: Record<string, number>;
}

interface WeightedSampleEntry {
  readonly sample: CalibrationSample;
  readonly weight: number;
}

function fitTemperaturesFromSubset(
  samples: readonly CalibrationSample[],
  minStratumSamples: number,
  l2Lambda: number,
  minTemperature: number | undefined,
  stratifyByCardinality: boolean,
  hierarchicalPriorStrength: number,
  hierarchicalParent: HierarchicalParentMode | undefined,
  objective: CalibrationObjective,
  sampleWeights?: readonly number[],
): InternalTempFit {
  const allLogits = samples.map((s) => s.logits);
  const allLabels = samples.map((s) => s.labelIndex);
  const globalTemperature = fitTemperatureScalar(
    allLogits,
    allLabels,
    l2Lambda,
    minTemperature,
    undefined,
    0,
    objective,
    sampleWeights,
  );
  const globalLogT = Math.log(globalTemperature);

  const byLang = new Map<LanguageTag, WeightedSampleEntry[]>();
  const byStratum = new Map<string, WeightedSampleEntry[]>();
  const byCardinality = new Map<string, WeightedSampleEntry[]>();
  const byPrimCard = new Map<string, WeightedSampleEntry[]>();
  const byRadixLang = new Map<LanguageTag, WeightedSampleEntry[]>();
  const byRadixGlobal: WeightedSampleEntry[] = [];

  for (let i = 0; i < samples.length; i++) {
    const sample = samples[i]!;
    const weight = sampleWeights !== undefined ? sampleWeights[i]! : 1;
    const entry: WeightedSampleEntry = { sample, weight };

    const langBucket = byLang.get(sample.language) ?? [];
    langBucket.push(entry);
    byLang.set(sample.language, langBucket);

    const key = `${sample.language}:${sample.questionType}`;
    const stratumBucket = byStratum.get(key) ?? [];
    stratumBucket.push(entry);
    byStratum.set(key, stratumBucket);

    if (stratifyByCardinality) {
      const cardKey = `${sample.language}:${sample.questionType}:k${sample.logits.length}`;
      const cardBucket = byCardinality.get(cardKey) ?? [];
      cardBucket.push(entry);
      byCardinality.set(cardKey, cardBucket);

      if (hierarchicalParent === 'primitive_cardinality') {
        const pkKey = `${sample.questionType}:k${sample.logits.length}`;
        const pkBucket = byPrimCard.get(pkKey) ?? [];
        pkBucket.push(entry);
        byPrimCard.set(pkKey, pkBucket);
      }

      if (sample.questionType === 'choice' && sample.logits.length > 62) {
        byRadixGlobal.push(entry);
        const rLangBucket = byRadixLang.get(sample.language) ?? [];
        rLangBucket.push(entry);
        byRadixLang.set(sample.language, rLangBucket);
      }
    }
  }

  const bucketNeff = (bucket: readonly WeightedSampleEntry[]): number =>
    sampleWeights !== undefined
      ? computeEffectiveSampleSize(bucket.map((e) => e.weight))
      : bucket.length;

  const stratumEffectiveSampleSizes: Record<string, number> | undefined =
    sampleWeights !== undefined ? {} : undefined;

  const languageTemperatures: Partial<Record<LanguageTag, number>> = {};
  const languageCounts: Partial<Record<LanguageTag, number>> = {};
  for (const [lang, bucket] of byLang.entries()) {
    languageCounts[lang] = bucket.length;
    const langNeff = bucketNeff(bucket);
    if (bucket.length >= minStratumSamples && langNeff >= minStratumSamples) {
      languageTemperatures[lang] = fitTemperatureScalar(
        bucket.map((e) => e.sample.logits),
        bucket.map((e) => e.sample.labelIndex),
        l2Lambda,
        minTemperature,
        globalLogT,
        hierarchicalPriorStrength,
        objective,
        sampleWeights !== undefined ? bucket.map((e) => e.weight) : undefined,
      );
    } else {
      languageTemperatures[lang] = globalTemperature;
    }
  }

  const stratumTemperatures: Record<string, number> = {};
  const stratumCounts: Record<string, number> = {};
  for (const [key, bucket] of byStratum.entries()) {
    stratumCounts[key] = bucket.length;
    const neff = bucketNeff(bucket);
    if (stratumEffectiveSampleSizes !== undefined) {
      stratumEffectiveSampleSizes[key] = neff;
    }
    const lang = bucket[0]!.sample.language;
    const langFallback = languageTemperatures[lang] ?? globalTemperature;
    if (bucket.length >= minStratumSamples && neff >= minStratumSamples) {
      stratumTemperatures[key] = fitTemperatureScalar(
        bucket.map((e) => e.sample.logits),
        bucket.map((e) => e.sample.labelIndex),
        l2Lambda,
        minTemperature,
        Math.log(langFallback),
        hierarchicalPriorStrength,
        objective,
        sampleWeights !== undefined ? bucket.map((e) => e.weight) : undefined,
      );
    } else {
      stratumTemperatures[key] = langFallback;
    }
  }

  let primitiveCardinalityTemperatures: Record<string, number> | undefined;
  let primitiveCardinalityCounts: Record<string, number> | undefined;
  if (stratifyByCardinality && hierarchicalParent === 'primitive_cardinality') {
    primitiveCardinalityTemperatures = {};
    primitiveCardinalityCounts = {};
    for (const pkKey of Array.from(byPrimCard.keys()).sort()) {
      const bucket = byPrimCard.get(pkKey)!;
      primitiveCardinalityCounts[pkKey] = bucket.length;
      const neff = bucketNeff(bucket);
      if (bucket.length >= minStratumSamples && neff >= minStratumSamples) {
        primitiveCardinalityTemperatures[pkKey] = fitTemperatureScalar(
          bucket.map((e) => e.sample.logits),
          bucket.map((e) => e.sample.labelIndex),
          l2Lambda,
          minTemperature,
          globalLogT,
          hierarchicalPriorStrength,
          objective,
          sampleWeights !== undefined ? bucket.map((e) => e.weight) : undefined,
        );
      }
    }
  }

  if (stratifyByCardinality && byRadixGlobal.length > 0) {
    primitiveCardinalityTemperatures ??= {};
    primitiveCardinalityCounts ??= {};
    primitiveCardinalityCounts['choice:k_gt_62'] = byRadixGlobal.length;
    const radixGlobalNeff = bucketNeff(byRadixGlobal);
    if (byRadixGlobal.length >= minStratumSamples && radixGlobalNeff >= minStratumSamples) {
      primitiveCardinalityTemperatures['choice:k_gt_62'] = fitTemperatureScalar(
        byRadixGlobal.map((e) => e.sample.logits),
        byRadixGlobal.map((e) => e.sample.labelIndex),
        l2Lambda,
        minTemperature,
        globalLogT,
        hierarchicalPriorStrength,
        objective,
        sampleWeights !== undefined ? byRadixGlobal.map((e) => e.weight) : undefined,
      );
    }
    for (const lang of Array.from(byRadixLang.keys()).sort()) {
      const rBucket = byRadixLang.get(lang)!;
      const rKey = `${lang}:choice:k_gt_62`;
      stratumCounts[rKey] = rBucket.length;
      const rNeff = bucketNeff(rBucket);
      if (stratumEffectiveSampleSizes !== undefined) {
        stratumEffectiveSampleSizes[rKey] = rNeff;
      }
      if (rBucket.length >= minStratumSamples && rNeff >= minStratumSamples) {
        const parentTemp =
          hierarchicalParent === 'primitive_cardinality'
            ? (primitiveCardinalityTemperatures['choice:k_gt_62'] ??
              languageTemperatures[lang] ??
              globalTemperature)
            : (languageTemperatures[lang] ?? globalTemperature);
        stratumTemperatures[rKey] = fitTemperatureScalar(
          rBucket.map((e) => e.sample.logits),
          rBucket.map((e) => e.sample.labelIndex),
          l2Lambda,
          minTemperature,
          Math.log(parentTemp),
          hierarchicalPriorStrength,
          objective,
          sampleWeights !== undefined ? rBucket.map((e) => e.weight) : undefined,
        );
      }
    }
  }

  if (stratifyByCardinality) {
    for (const cardKey of Array.from(byCardinality.keys()).sort()) {
      const bucket = byCardinality.get(cardKey)!;
      stratumCounts[cardKey] = bucket.length;
      const neff = bucketNeff(bucket);
      if (stratumEffectiveSampleSizes !== undefined) {
        stratumEffectiveSampleSizes[cardKey] = neff;
      }
      if (bucket.length >= minStratumSamples && neff >= minStratumSamples) {
        const sample0 = bucket[0]!.sample;
        const lang = sample0.language;
        const pkKey = `${sample0.questionType}:k${sample0.logits.length}`;
        const isRadixChoice = sample0.questionType === 'choice' && sample0.logits.length > 62;
        const parentTemp =
          hierarchicalParent === 'primitive_cardinality'
            ? (primitiveCardinalityTemperatures?.[pkKey] ??
              (isRadixChoice ? primitiveCardinalityTemperatures?.['choice:k_gt_62'] : undefined) ??
              languageTemperatures[lang] ??
              globalTemperature)
            : ((isRadixChoice ? stratumTemperatures[`${lang}:choice:k_gt_62`] : undefined) ??
              languageTemperatures[lang] ??
              globalTemperature);
        stratumTemperatures[cardKey] = fitTemperatureScalar(
          bucket.map((e) => e.sample.logits),
          bucket.map((e) => e.sample.labelIndex),
          l2Lambda,
          minTemperature,
          Math.log(parentTemp),
          hierarchicalPriorStrength,
          objective,
          sampleWeights !== undefined ? bucket.map((e) => e.weight) : undefined,
        );
      }
    }
  }

  return {
    globalTemperature,
    languageTemperatures,
    stratumTemperatures,
    languageCounts,
    stratumCounts,
    ...(primitiveCardinalityTemperatures !== undefined ? { primitiveCardinalityTemperatures } : {}),
    ...(primitiveCardinalityCounts !== undefined ? { primitiveCardinalityCounts } : {}),
    ...(stratumEffectiveSampleSizes !== undefined ? { stratumEffectiveSampleSizes } : {}),
  };
}

function assignCalibrationFolds(
  samples: readonly CalibrationSample[],
  numFolds: number,
  stratifyByCardinality: boolean,
): { readonly effectiveFolds: number; readonly foldOfSample: readonly number[] } {
  const effectiveFolds = Math.min(numFolds, samples.length);
  const groupedIndices = new Map<string, number[]>();
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    const key = stratifyByCardinality
      ? `${s.language}:${s.questionType}:k${s.logits.length}`
      : `${s.language}:${s.questionType}`;
    const list = groupedIndices.get(key) ?? [];
    list.push(i);
    groupedIndices.set(key, list);
  }

  const foldOfSample = new Array<number>(samples.length).fill(0);
  let assignCursor = 0;
  for (const key of Array.from(groupedIndices.keys()).sort()) {
    const indices = groupedIndices.get(key)!;
    indices.sort((a, b) => samples[a]!.labelIndex - samples[b]!.labelIndex || a - b);
    for (const idx of indices) {
      foldOfSample[idx] = assignCursor % effectiveFolds;
      assignCursor++;
    }
  }
  return { effectiveFolds, foldOfSample };
}

function computeCalibratorDiagnosticWarnings(params: {
  readonly samples: readonly CalibrationSample[];
  readonly globalTemperature: number;
  readonly languageTemperatures: Partial<Record<LanguageTag, number>>;
  readonly stratumTemperatures: Readonly<Record<string, number>>;
  readonly minTemperature: number | undefined;
  readonly l2Lambda?: number;
  readonly hierarchicalPriorStrength?: number;
  readonly isIdentityFallback?: boolean;
  readonly rawProbs: readonly (readonly number[])[];
  readonly oofProbabilities: readonly (readonly number[])[];
  readonly labels: readonly number[];
  readonly sampleEceBefore: number;
  readonly sampleEceAfterOof: number;
  readonly sampleEceAdaptiveOof: number;
  readonly extraWarnings?: readonly string[];
}): CalibratorDiagnostics {
  const {
    samples,
    globalTemperature,
    languageTemperatures,
    stratumTemperatures,
    minTemperature,
    l2Lambda = 0,
    hierarchicalPriorStrength = 0,
    isIdentityFallback = false,
    rawProbs,
    oofProbabilities,
    labels,
    sampleEceBefore,
    sampleEceAfterOof,
    sampleEceAdaptiveOof,
    extraWarnings,
  } = params;
  const warningSet = new Set<string>(extraWarnings ?? []);
  const minTempBound = Math.max(MIN_ALLOWED_TEMPERATURE, minTemperature ?? MIN_ALLOWED_TEMPERATURE);
  const maxTempBound = Math.exp(3.5);
  const checkClamp = (scope: string, tVal: number): void => {
    if (
      Math.abs(tVal - minTempBound) <= 1e-4 ||
      Math.abs(tVal - MIN_ALLOWED_TEMPERATURE) <= 1e-4 ||
      Math.abs(tVal - maxTempBound) <= 1e-3
    ) {
      warningSet.add(`TEMP_CLAMPED:${scope}=${tVal.toFixed(6)}`);
    }
  };
  checkClamp('global', globalTemperature);
  for (const lang of ['en', 'ar'] as const) {
    const lt = languageTemperatures[lang];
    if (lt !== undefined) checkClamp(`language:${lang}`, lt);
  }
  for (const sk of Object.keys(stratumTemperatures).sort()) {
    checkClamp(`stratum:${sk}`, stratumTemperatures[sk]!);
  }

  const rawEceAdaptive = computeAdaptiveECE(rawProbs, labels);
  if (sampleEceAfterOof > sampleEceBefore + 1e-4 || sampleEceAdaptiveOof > rawEceAdaptive + 1e-4) {
    warningSet.add(
      `OOF_ECE_DEGRADATION:oofEce=${sampleEceAfterOof.toFixed(6)},rawEce=${sampleEceBefore.toFixed(6)}`,
    );
  }
  void oofProbabilities;

  const isUnregularized = l2Lambda === 0 && hierarchicalPriorStrength === 0 && !isIdentityFallback;
  let totalErrors = 0;
  const langTotals: Record<LanguageTag, number> = { en: 0, ar: 0 };
  const langErrors: Record<LanguageTag, number> = { en: 0, ar: 0 };
  const stratumTotals = new Map<string, number>();
  const stratumErrors = new Map<string, number>();
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    const sk = `${s.language}:${s.questionType}:k${s.logits.length}`;
    langTotals[s.language] += 1;
    stratumTotals.set(sk, (stratumTotals.get(sk) ?? 0) + 1);
    let bestIdx = 0;
    let bestP = rawProbs[i]![0]!;
    for (let k = 1; k < rawProbs[i]!.length; k++) {
      if (rawProbs[i]![k]! > bestP) {
        bestP = rawProbs[i]![k]!;
        bestIdx = k;
      }
    }
    if (bestIdx !== s.labelIndex) {
      totalErrors += 1;
      langErrors[s.language] += 1;
      stratumErrors.set(sk, (stratumErrors.get(sk) ?? 0) + 1);
    }
  }
  if (samples.length >= 2 && totalErrors === 0) {
    warningSet.add(`ZERO_MISTAKE_STRATUM:global(n=${samples.length})`);
  }
  for (const lang of ['en', 'ar'] as const) {
    const langCnt = langTotals[lang];
    if (langCnt >= 2 && langErrors[lang] === 0) {
      warningSet.add(`ZERO_MISTAKE_STRATUM:language:${lang}(n=${langCnt})`);
    }
  }
  if (isUnregularized) {
    for (const sk of Array.from(stratumTotals.keys()).sort()) {
      const cnt = stratumTotals.get(sk)!;
      const errs = stratumErrors.get(sk) ?? 0;
      if (cnt >= 2 && errs === 0) {
        warningSet.add(`ZERO_MISTAKE_STRATUM:${sk}(n=${cnt})`);
      }
    }
  }

  return { warnings: Array.from(warningSet).sort() };
}

/**
 * Fits hierarchical stratified temperature scalars with 5-fold stratified OOF predictions.
 */
export function fitStratifiedTemperatureCalibrator(
  samples: readonly CalibrationSample[],
  options: StratifiedCalibratorOptions = {},
): StratifiedTemperatureCalibrator {
  const minStratumSamples = options.minStratumSamples ?? 20;
  const l2Lambda = options.l2Lambda ?? 1e-3;
  const numFolds = options.numFolds ?? 5;
  const minTemperature = options.minTemperature;
  const stratifyByCardinality = options.stratifyByCardinality ?? false;
  const hierarchicalPriorStrength = options.hierarchicalPriorStrength ?? 0;
  const recommendedUsePriorDebiasing = options.recommendedUsePriorDebiasing;
  const recommendedPriorDebiasingByPrimitive = options.recommendedPriorDebiasingByPrimitive;
  const objective = options.objective ?? 'nll';
  const halfLifeDays = options.halfLifeDays;
  const referenceTimestampIso = options.referenceTimestampIso;
  const promptTemplateFormat = options.promptTemplateFormat;
  const modelId = options.modelId;

  if (promptTemplateFormat !== undefined && !isPromptTemplateFormat(promptTemplateFormat)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Unsupported promptTemplateFormat "${String(promptTemplateFormat)}"; expected raw, chatml, phi4, gemma_turn, k2_horizon, granite4, ministral3, mistral_v03, llama3, or allam.`,
    );
  }
  if (modelId !== undefined && (typeof modelId !== 'string' || modelId.trim().length === 0)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'modelId must be a non-empty string when provided.',
    );
  }

  if (halfLifeDays !== undefined && referenceTimestampIso === undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'referenceTimestampIso is required when halfLifeDays is provided.',
    );
  }
  if (halfLifeDays === undefined && referenceTimestampIso !== undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'halfLifeDays is required when referenceTimestampIso is provided.',
    );
  }

  if (objective !== 'nll' && objective !== 'nll_brier') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `objective must be "nll" or "nll_brier" (got ${String(options.objective)}).`,
    );
  }
  if (
    options.hierarchicalParent !== undefined &&
    options.hierarchicalParent !== 'language' &&
    options.hierarchicalParent !== 'primitive_cardinality'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `hierarchicalParent must be "language" or "primitive_cardinality" (got ${String(options.hierarchicalParent)}).`,
    );
  }
  const resolvedHierarchicalParent: HierarchicalParentMode | undefined = stratifyByCardinality
    ? (options.hierarchicalParent ?? 'primitive_cardinality')
    : undefined;

  if (!Number.isInteger(minStratumSamples) || minStratumSamples < 2) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'minStratumSamples must be an integer >= 2.');
  }
  if (!Number.isInteger(numFolds) || numFolds < 2) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'numFolds must be an integer >= 2.');
  }
  if (!Number.isFinite(hierarchicalPriorStrength) || hierarchicalPriorStrength < 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `hierarchicalPriorStrength must be non-negative and finite (got ${hierarchicalPriorStrength}).`,
    );
  }
  if (recommendedUsePriorDebiasing !== undefined && typeof recommendedUsePriorDebiasing !== 'boolean') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `recommendedUsePriorDebiasing must be a boolean when provided (got ${String(recommendedUsePriorDebiasing)}).`,
    );
  }
  if (samples.length < 2) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Stratified calibration requires at least 2 samples (got ${samples.length}).`,
    );
  }

  validateLogitsAndLabels(
    samples.map((s) => s.logits),
    samples.map((s) => s.labelIndex),
    false,
  );
  let hasExplicitWeights = false;
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    if (s.language !== 'en' && s.language !== 'ar') {
      throw new DecisionValidationError('ERR_INVALID_LANGUAGE', `Invalid language "${String(s.language)}" at sample ${i}.`);
    }
    if (s.questionType !== 'noul' && s.questionType !== 'choice' && s.questionType !== 'score') {
      throw new DecisionValidationError(
        'ERR_INVALID_QUESTION_TYPE',
        `Invalid questionType "${String(s.questionType)}" at sample ${i}.`,
      );
    }
    if (s.weight !== undefined) {
      if (typeof s.weight !== 'number' || !Number.isFinite(s.weight) || s.weight <= 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid sample weight at index ${i}: expected finite number > 0 (got ${String(s.weight)}).`,
        );
      }
      hasExplicitWeights = true;
    }
  }

  let sampleWeights: readonly number[] | undefined;
  let effectiveSampleSize: number | undefined;
  if (halfLifeDays !== undefined && referenceTimestampIso !== undefined) {
    const recency = computeRecencyWeights(
      samples.map((s) => s.timestampIso ?? ''),
      halfLifeDays,
      referenceTimestampIso,
    );
    if (hasExplicitWeights) {
      const combined = recency.weights.map((rw, idx) => rw * (samples[idx]!.weight ?? 1));
      sampleWeights = combined;
      effectiveSampleSize = computeEffectiveSampleSize(combined);
    } else {
      sampleWeights = recency.weights;
      effectiveSampleSize = recency.effectiveSampleSize;
    }
    if (effectiveSampleSize < 2) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        `Time-weighted effective sample size N_eff (${effectiveSampleSize.toFixed(3)}) is below minimum 2.`,
      );
    }
  } else if (hasExplicitWeights) {
    const explicitWeights = samples.map((s) => s.weight ?? 1);
    sampleWeights = explicitWeights;
    effectiveSampleSize = computeEffectiveSampleSize(explicitWeights);
    if (effectiveSampleSize < 2) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        `Weighted calibration effective sample size N_eff (${effectiveSampleSize.toFixed(3)}) is below minimum 2.`,
      );
    }
  }

  const fullFit = fitTemperaturesFromSubset(
    samples,
    minStratumSamples,
    l2Lambda,
    minTemperature,
    stratifyByCardinality,
    hierarchicalPriorStrength,
    resolvedHierarchicalParent,
    objective,
    sampleWeights,
  );

  // Build deterministic stratified folds grouped by (language, questionType[, cardinality], labelIndex).
  const { effectiveFolds, foldOfSample } = assignCalibrationFolds(samples, numFolds, stratifyByCardinality);

  const oofProbabilities: number[][] = new Array<number[]>(samples.length);
  const oofTemperatures: number[] = new Array<number>(samples.length);

  for (let fold = 0; fold < effectiveFolds; fold++) {
    const trainSubset: CalibrationSample[] = [];
    const trainWeights: number[] = [];
    const valIndices: number[] = [];
    for (let i = 0; i < samples.length; i++) {
      if (foldOfSample[i] === fold) {
        valIndices.push(i);
      } else {
        trainSubset.push(samples[i]!);
        if (sampleWeights !== undefined) {
          trainWeights.push(sampleWeights[i]!);
        }
      }
    }
    const foldFit = fitTemperaturesFromSubset(
      trainSubset,
      minStratumSamples,
      l2Lambda,
      minTemperature,
      stratifyByCardinality,
      hierarchicalPriorStrength,
      resolvedHierarchicalParent,
      objective,
      sampleWeights !== undefined ? trainWeights : undefined,
    );
    for (const idx of valIndices) {
      const sample = samples[idx]!;
      const res = applyStratifiedCalibrationCore(sample.logits, sample.language, sample.questionType, foldFit);
      oofProbabilities[idx] = res.probabilities;
      oofTemperatures[idx] = res.temperatureUsed;
    }
  }

  const rawProbs = samples.map((s) => softmax(s.logits));
  const labels = samples.map((s) => s.labelIndex);
  const sampleEceBefore = computeECE(rawProbs, labels);
  const sampleEceAfterOof = computeECE(oofProbabilities, labels);
  const sampleEceAdaptiveOof = computeAdaptiveECE(oofProbabilities, labels);
  const sampleBrierAfterOof = computeBrierScore(oofProbabilities, labels);
  const sampleNllAfterOof = computeMeanNll(oofProbabilities, labels);
  const diagnostics = computeCalibratorDiagnosticWarnings({
    samples,
    globalTemperature: fullFit.globalTemperature,
    languageTemperatures: fullFit.languageTemperatures,
    stratumTemperatures: fullFit.stratumTemperatures,
    minTemperature,
    l2Lambda,
    hierarchicalPriorStrength,
    rawProbs,
    oofProbabilities,
    labels,
    sampleEceBefore,
    sampleEceAfterOof,
    sampleEceAdaptiveOof,
  });

  const payload = {
    schemaVersion: 1 as const,
    globalTemperature: fullFit.globalTemperature,
    languageTemperatures: fullFit.languageTemperatures,
    stratumTemperatures: fullFit.stratumTemperatures,
    stratumCounts: fullFit.stratumCounts,
    languageCounts: fullFit.languageCounts,
    minStratumSamples,
    l2Lambda,
    ...(objective !== 'nll' ? { objective } : {}),
    ...(stratifyByCardinality ? { stratifyByCardinality: true } : {}),
    ...(resolvedHierarchicalParent !== undefined ? { hierarchicalParent: resolvedHierarchicalParent } : {}),
    ...(fullFit.primitiveCardinalityTemperatures !== undefined
      ? { primitiveCardinalityTemperatures: fullFit.primitiveCardinalityTemperatures }
      : {}),
    ...(fullFit.primitiveCardinalityCounts !== undefined
      ? { primitiveCardinalityCounts: fullFit.primitiveCardinalityCounts }
      : {}),
    ...(hierarchicalPriorStrength > 0 ? { hierarchicalPriorStrength } : {}),
    ...(recommendedUsePriorDebiasing !== undefined ? { recommendedUsePriorDebiasing } : {}),
    ...(recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive }
      : {}),
    ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
    ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
    ...(effectiveSampleSize !== undefined ? { effectiveSampleSize } : {}),
    ...(fullFit.stratumEffectiveSampleSizes !== undefined
      ? { stratumEffectiveSampleSizes: fullFit.stratumEffectiveSampleSizes }
      : {}),
    ...(promptTemplateFormat !== undefined ? { promptTemplateFormat } : {}),
    ...(modelId !== undefined ? { modelId } : {}),
    totalSamples: samples.length,
    oofProbabilities,
    oofTemperatures,
    sampleEceBefore,
    sampleEceAfterOof,
    sampleEceAdaptiveOof,
    sampleBrierAfterOof,
    sampleNllAfterOof,
    diagnostics,
  };

  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

function applyStratifiedCalibrationCore(
  logits: readonly number[],
  language: LanguageTag,
  type: QuestionPrimitiveType,
  calibrator: {
    readonly globalTemperature: number;
    readonly languageTemperatures: Partial<Record<LanguageTag, number>>;
    readonly stratumTemperatures: Readonly<Record<string, number>>;
    readonly primitiveCardinalityTemperatures?: Readonly<Record<string, number>>;
  },
): StratifiedCalibrationResult {
  const cardStratumKey = `${language}:${type}:k${logits.length}`;
  const primCardKey = `${type}:k${logits.length}`;
  const isRadixChoice = type === 'choice' && logits.length > 62;
  const radixStratumKey = `${language}:choice:k_gt_62`;
  const stratumKey = `${language}:${type}`;
  const temperatureUsed =
    calibrator.stratumTemperatures[cardStratumKey] ??
    calibrator.primitiveCardinalityTemperatures?.[primCardKey] ??
    (isRadixChoice ? calibrator.stratumTemperatures[radixStratumKey] : undefined) ??
    (isRadixChoice ? calibrator.primitiveCardinalityTemperatures?.['choice:k_gt_62'] : undefined) ??
    calibrator.stratumTemperatures[stratumKey] ??
    calibrator.languageTemperatures[language] ??
    calibrator.globalTemperature;

  if (!Number.isFinite(temperatureUsed) || temperatureUsed <= 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Invalid temperature (${temperatureUsed}) for stratum "${stratumKey}".`,
    );
  }

  const scaled = new Array<number>(logits.length);
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = logits[i]! / temperatureUsed;
  }
  return {
    probabilities: softmax(scaled),
    temperatureUsed,
  };
}

/**
 * Applies hierarchical temperature calibration (`stratum -> language -> global`) to raw logits.
 */
export function applyStratifiedCalibration(
  logits: readonly number[],
  language: LanguageTag,
  type: QuestionPrimitiveType,
  calibrator: StratifiedTemperatureCalibrator,
): StratifiedCalibrationResult {
  if (logits.length < 2) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Logits must have length >= 2.');
  }
  return applyStratifiedCalibrationCore(logits, language, type, calibrator);
}

/**
 * Fits a gated Dirichlet calibrator (`W * ln(p) + b`) ONLY when N >= 25 * K^2;
 * refuses unconstrained K^2 matrix fitting on small calibration splits.
 */
export function fitGatedDirichletCalibrator(
  logitsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  options: DirichletCalibratorOptions = {},
): DirichletCalibrator {
  const k = validateLogitsAndLabels(logitsList, labelIndices, true);
  const n = logitsList.length;
  const requiredSamples = 25 * k * k;
  if (n < requiredSamples) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Dirichlet KxK calibration requires at least 25*K^2 = ${requiredSamples} samples for K=${k} (got ${n}).`,
      { requiredSamples, actualSamples: n, numClasses: k },
    );
  }

  const l2OffDiag = options.l2OffDiag ?? 1e-3;
  const l2Diag = options.l2Diag ?? 1e-3;
  const l2Bias = options.l2Bias ?? 1e-3;
  const lr = options.learningRate ?? 0.05;
  const maxEpochs = options.maxEpochs ?? 300;

  if (
    !Number.isFinite(l2OffDiag) ||
    l2OffDiag < 0 ||
    !Number.isFinite(l2Diag) ||
    l2Diag < 0 ||
    !Number.isFinite(l2Bias) ||
    l2Bias < 0 ||
    !Number.isFinite(lr) ||
    lr <= 0 ||
    !Number.isInteger(maxEpochs) ||
    maxEpochs < 1
  ) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'Invalid Dirichlet calibration hyperparameters.');
  }

  // Precompute log-probabilities s_i = ln(clamp(softmax(logits_i), 1e-12, 1))
  const features: number[][] = new Array<number[]>(n);
  let nllBeforeSum = 0;
  for (let i = 0; i < n; i++) {
    const p = softmax(logitsList[i]!);
    const row = new Array<number>(k);
    for (let c = 0; c < k; c++) {
      row[c] = Math.log(Math.max(1e-12, p[c]!));
    }
    features[i] = row;
    nllBeforeSum += -row[labelIndices[i]!]!;
  }
  const nllBefore = nllBeforeSum / n;

  // Initialize W = I_K, b = 0
  const weights: number[][] = Array.from({ length: k }, (_, r) =>
    Array.from({ length: k }, (__, c) => (r === c ? 1 : 0)),
  );
  const bias: number[] = new Array<number>(k).fill(0);

  // Adam state
  const mW: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const vW: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const mB = new Array<number>(k).fill(0);
  const vB = new Array<number>(k).fill(0);
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  const gradW: number[][] = Array.from({ length: k }, () => new Array<number>(k).fill(0));
  const gradB = new Array<number>(k).fill(0);
  const z = new Array<number>(k).fill(0);

  let nllAfter = nllBefore;
  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    for (let r = 0; r < k; r++) {
      gradB[r] = 0;
      for (let c = 0; c < k; c++) {
        gradW[r]![c] = 0;
      }
    }

    let epochNllSum = 0;
    for (let i = 0; i < n; i++) {
      const s = features[i]!;
      const y = labelIndices[i]!;
      for (let r = 0; r < k; r++) {
        let sum = bias[r]!;
        const wRow = weights[r]!;
        for (let c = 0; c < k; c++) {
          sum += wRow[c]! * s[c]!;
        }
        z[r] = sum;
      }
      const p = softmax(z);
      epochNllSum += -Math.log(Math.max(1e-12, p[y]!));

      for (let r = 0; r < k; r++) {
        const diff = p[r]! - (r === y ? 1 : 0);
        gradB[r] = gradB[r]! + diff;
        const gRow = gradW[r]!;
        for (let c = 0; c < k; c++) {
          gRow[c] = gRow[c]! + diff * s[c]!;
        }
      }
    }
    nllAfter = epochNllSum / n;

    const bc1 = 1 - beta1 ** epoch;
    const bc2 = 1 - beta2 ** epoch;
    for (let r = 0; r < k; r++) {
      const gb = gradB[r]! / n + 2 * l2Bias * bias[r]!;
      mB[r] = beta1 * mB[r]! + (1 - beta1) * gb;
      vB[r] = beta2 * vB[r]! + (1 - beta2) * gb * gb;
      bias[r] = bias[r]! - (lr * (mB[r]! / bc1)) / (Math.sqrt(vB[r]! / bc2) + eps);

      for (let c = 0; c < k; c++) {
        const reg =
          r === c
            ? 2 * l2Diag * (weights[r]![c]! - 1)
            : 2 * l2OffDiag * weights[r]![c]!;
        const gw = gradW[r]![c]! / n + reg;
        mW[r]![c] = beta1 * mW[r]![c]! + (1 - beta1) * gw;
        vW[r]![c] = beta2 * vW[r]![c]! + (1 - beta2) * gw * gw;
        weights[r]![c] =
          weights[r]![c]! -
          (lr * (mW[r]![c]! / bc1)) / (Math.sqrt(vW[r]![c]! / bc2) + eps);
      }
    }
  }

  const payload = {
    schemaVersion: 1 as const,
    numClasses: k,
    weights,
    bias,
    sampleCount: n,
    l2OffDiag,
    l2Diag,
    l2Bias,
    nllBefore,
    nllAfter,
  };

  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

/**
 * Applies a fitted DirichletCalibrator to raw logits.
 */
export function applyDirichletCalibration(
  logits: readonly number[],
  calibrator: DirichletCalibrator,
): number[] {
  if (logits.length !== calibrator.numClasses) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Expected ${calibrator.numClasses} logits, got ${logits.length}.`,
    );
  }
  const probs = softmax(logits);
  const logProbs = probs.map((p) => Math.log(Math.max(1e-12, p)));
  const outLogits = new Array<number>(calibrator.numClasses);
  for (let r = 0; r < calibrator.numClasses; r++) {
    const wRow = calibrator.weights[r]!;
    let sum = calibrator.bias[r]!;
    for (let c = 0; c < calibrator.numClasses; c++) {
      sum += wRow[c]! * logProbs[c]!;
    }
    outLogits[r] = sum;
  }
  return softmax(outLogits);
}

/**
 * Saerens-Latinne-Decaestecker (2002) EM prior correction for label shift.
 */
export function applyEmLabelShift(
  probs: readonly (readonly number[])[],
  trainPriors: readonly number[],
  maxIter = 50,
  tol = 1e-7,
): EmLabelShiftResult {
  if (probs.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'probs must be non-empty.');
  }
  const k = trainPriors.length;
  if (k < 2) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'trainPriors must have length >= 2.');
  }
  if (!Number.isInteger(maxIter) || maxIter < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'maxIter must be an integer >= 1.');
  }

  let priorSum = 0;
  for (let c = 0; c < k; c++) {
    const v = trainPriors[c]!;
    if (!Number.isFinite(v) || v <= 0) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `trainPriors[${c}] must be > 0 (got ${v}).`);
    }
    priorSum += v;
  }
  const sourcePriors = trainPriors.map((v) => v / priorSum);

  for (let i = 0; i < probs.length; i++) {
    const row = probs[i]!;
    if (row.length !== k) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Sample ${i} probability length != ${k}.`);
    }
    for (let c = 0; c < k; c++) {
      const v = row[c]!;
      if (!Number.isFinite(v) || v < 0) {
        throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid probability at [${i}][${c}].`);
      }
    }
  }

  const n = probs.length;
  let targetPriors = sourcePriors.slice();
  let shifted: number[][] = probs.map((row) => row.slice());
  let converged = false;
  let iterations = 0;

  for (let iter = 1; iter <= maxIter; iter++) {
    iterations = iter;
    const nextPriors = new Array<number>(k).fill(0);
    const nextShifted: number[][] = new Array<number[]>(n);

    for (let i = 0; i < n; i++) {
      const row = probs[i]!;
      const updated = new Array<number>(k);
      let rowSum = 0;
      for (let c = 0; c < k; c++) {
        const w = row[c]! * (targetPriors[c]! / sourcePriors[c]!);
        updated[c] = w;
        rowSum += w;
      }
      if (rowSum <= 0) {
        for (let c = 0; c < k; c++) {
          updated[c] = 1 / k;
        }
      } else {
        for (let c = 0; c < k; c++) {
          updated[c] = updated[c]! / rowSum;
        }
      }
      nextShifted[i] = updated;
      for (let c = 0; c < k; c++) {
        nextPriors[c] = nextPriors[c]! + updated[c]!;
      }
    }

    let maxDiff = 0;
    for (let c = 0; c < k; c++) {
      nextPriors[c] = nextPriors[c]! / n;
      const diff = Math.abs(nextPriors[c]! - targetPriors[c]!);
      if (diff > maxDiff) {
        maxDiff = diff;
      }
    }

    targetPriors = nextPriors;
    shifted = nextShifted;
    if (maxDiff < tol) {
      converged = true;
      break;
    }
  }

  return {
    shiftedProbabilities: shifted,
    estimatedTargetPriors: targetPriors,
    iterations,
    converged,
  };
}

function validateProbsAndLabels(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number {
  if (probsList.length === 0 || probsList.length !== labelIndices.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `probsList (${probsList.length}) and labelIndices (${labelIndices.length}) must be non-empty and equal length.`,
    );
  }
  const firstK = probsList[0]!.length;
  for (let i = 0; i < probsList.length; i++) {
    const row = probsList[i]!;
    const y = labelIndices[i]!;
    if (row.length < 2) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Sample ${i} must have >= 2 probabilities.`);
    }
    if (!Number.isInteger(y) || y < 0 || y >= row.length) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid labelIndex ${y} at sample ${i}.`);
    }
    for (let c = 0; c < row.length; c++) {
      const p = row[c]!;
      if (!Number.isFinite(p) || p < 0 || p > 1 + 1e-9) {
        throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid probability ${p} at [${i}][${c}].`);
      }
    }
  }
  return firstK;
}

/**
 * Computes top-label Expected Calibration Error (ECE) over `numBins` equal-width bins in [0, 1].
 */
export function computeECE(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  numBins = 15,
): number {
  validateProbsAndLabels(probsList, labelIndices);
  if (!Number.isInteger(numBins) || numBins < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'numBins must be an integer >= 1.');
  }

  const binCount = new Array<number>(numBins).fill(0);
  const binConf = new Array<number>(numBins).fill(0);
  const binAcc = new Array<number>(numBins).fill(0);

  for (let i = 0; i < probsList.length; i++) {
    const row = probsList[i]!;
    let bestIdx = 0;
    let maxP = row[0]!;
    for (let c = 1; c < row.length; c++) {
      if (row[c]! > maxP) {
        maxP = row[c]!;
        bestIdx = c;
      }
    }
    const clampedP = Math.max(0, Math.min(1, maxP));
    const binIdx = Math.min(numBins - 1, Math.floor(clampedP * numBins));
    binCount[binIdx] = binCount[binIdx]! + 1;
    binConf[binIdx] = binConf[binIdx]! + clampedP;
    binAcc[binIdx] = binAcc[binIdx]! + (bestIdx === labelIndices[i]! ? 1 : 0);
  }

  let ece = 0;
  const n = probsList.length;
  for (let b = 0; b < numBins; b++) {
    const count = binCount[b]!;
    if (count > 0) {
      const avgConf = binConf[b]! / count;
      const avgAcc = binAcc[b]! / count;
      ece += (count / n) * Math.abs(avgAcc - avgConf);
    }
  }
  return ece;
}

/**
 * Computes equal-mass Adaptive Expected Calibration Error (Adaptive ECE)
 * by partitioning sorted top-label confidences into `min(numBins, N)` quantile bins.
 */
export function computeAdaptiveECE(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  numBins = 15,
): number {
  validateProbsAndLabels(probsList, labelIndices);
  if (!Number.isInteger(numBins) || numBins < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'numBins must be an integer >= 1.');
  }

  const n = probsList.length;
  const rows: Array<{ readonly conf: number; readonly correct: number }> = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = probsList[i]!;
    let bestIdx = 0;
    let maxP = row[0]!;
    for (let c = 1; c < row.length; c++) {
      if (row[c]! > maxP) {
        maxP = row[c]!;
        bestIdx = c;
      }
    }
    rows[i] = {
      conf: Math.max(0, Math.min(1, maxP)),
      correct: bestIdx === labelIndices[i]! ? 1 : 0,
    };
  }
  rows.sort((a, b) => a.conf - b.conf);

  const effectiveBins = Math.min(numBins, n);
  let adaptiveEce = 0;
  for (let b = 0; b < effectiveBins; b++) {
    const start = Math.floor((b * n) / effectiveBins);
    const end = Math.floor(((b + 1) * n) / effectiveBins);
    const count = end - start;
    if (count <= 0) continue;
    let sumConf = 0;
    let sumAcc = 0;
    for (let i = start; i < end; i++) {
      sumConf += rows[i]!.conf;
      sumAcc += rows[i]!.correct;
    }
    adaptiveEce += (count / n) * Math.abs(sumAcc / count - sumConf / count);
  }
  return adaptiveEce;
}

/**
 * Computes mean negative log-likelihood (NLL) over probability rows and label indices.
 */
export function computeMeanNll(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number {
  validateProbsAndLabels(probsList, labelIndices);
  let total = 0;
  for (let i = 0; i < probsList.length; i++) {
    const y = labelIndices[i]!;
    const p = Math.max(1e-12, probsList[i]![y]!);
    total -= Math.log(p);
  }
  return total / probsList.length;
}

/**
 * Computes multi-class Brier score: (1/N) * sum_i sum_k (p_{i,k} - 1{y_i == k})^2.
 */
export function computeBrierScore(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number {
  validateProbsAndLabels(probsList, labelIndices);
  let total = 0;
  for (let i = 0; i < probsList.length; i++) {
    const row = probsList[i]!;
    const y = labelIndices[i]!;
    for (let k = 0; k < row.length; k++) {
      const diff = row[k]! - (k === y ? 1 : 0);
      total += diff * diff;
    }
  }
  return total / probsList.length;
}

/**
 * Computes normalized ordinal Ranked Probability Score (RPS) in [0, 1].
 */
export function computeRankedProbabilityScore(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number {
  validateProbsAndLabels(probsList, labelIndices);
  let total = 0;
  for (let i = 0; i < probsList.length; i++) {
    const row = probsList[i]!;
    const y = labelIndices[i]!;
    const k = row.length;
    let cdfP = 0;
    let sampleRps = 0;
    for (let m = 0; m < k - 1; m++) {
      cdfP += row[m]!;
      const cdfY = y <= m ? 1 : 0;
      const diff = cdfP - cdfY;
      sampleRps += diff * diff;
    }
    total += sampleRps / (k - 1);
  }
  return total / probsList.length;
}

/**
 * Computes exact binary AUROC via Mann-Whitney U with average rank tie handling.
 */
export function computeBinaryAUROC(
  positiveScores: readonly number[],
  labels: readonly (number | boolean)[],
): number {
  if (positiveScores.length === 0 || positiveScores.length !== labels.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'positiveScores and labels must be non-empty and equal length.',
    );
  }

  const pairs: Array<{ score: number; pos: boolean }> = [];
  let posCount = 0;
  let negCount = 0;

  for (let i = 0; i < positiveScores.length; i++) {
    const score = positiveScores[i]!;
    if (!Number.isFinite(score)) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Non-finite score at index ${i}.`);
    }
    const rawLabel = labels[i]!;
    const isPos = rawLabel === true || rawLabel === 1;
    const isNeg = rawLabel === false || rawLabel === 0;
    if (!isPos && !isNeg) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid binary label at index ${i}.`);
    }
    if (isPos) {
      posCount++;
    } else {
      negCount++;
    }
    pairs.push({ score, pos: isPos });
  }

  if (posCount === 0 || negCount === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Binary AUROC requires at least one positive and one negative sample.',
    );
  }

  pairs.sort((a, b) => a.score - b.score);

  let rankSumPos = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i + 1;
    while (j < pairs.length && pairs[j]!.score === pairs[i]!.score) {
      j++;
    }
    // Average 1-based rank for tied block [i, j - 1]
    const avgRank = (i + 1 + j) / 2;
    for (let t = i; t < j; t++) {
      if (pairs[t]!.pos) {
        rankSumPos += avgRank;
      }
    }
    i = j;
  }

  const uStat = rankSumPos - (posCount * (posCount + 1)) / 2;
  return uStat / (posCount * negCount);
}

/**
 * Computes unweighted macro-averaged F1 across classes appearing in ground truth or predictions.
 */
export function computeMacroF1(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number {
  const firstK = validateProbsAndLabels(probsList, labelIndices);
  let maxK = firstK;
  for (let i = 0; i < probsList.length; i++) {
    if (probsList[i]!.length !== firstK) {
      if (probsList[i]!.length > maxK) {
        maxK = probsList[i]!.length;
      }
    }
  }

  const tp = new Array<number>(maxK).fill(0);
  const fp = new Array<number>(maxK).fill(0);
  const fn = new Array<number>(maxK).fill(0);

  for (let i = 0; i < probsList.length; i++) {
    const row = probsList[i]!;
    let pred = 0;
    let bestP = row[0]!;
    for (let c = 1; c < row.length; c++) {
      if (row[c]! > bestP) {
        bestP = row[c]!;
        pred = c;
      }
    }
    const truth = labelIndices[i]!;
    if (pred === truth) {
      tp[truth] = tp[truth]! + 1;
    } else {
      fp[pred] = fp[pred]! + 1;
      fn[truth] = fn[truth]! + 1;
    }
  }

  let f1Sum = 0;
  let activeClasses = 0;
  for (let c = 0; c < maxK; c++) {
    const denom = 2 * tp[c]! + fp[c]! + fn[c]!;
    if (denom > 0) {
      f1Sum += (2 * tp[c]!) / denom;
      activeClasses++;
    }
  }
  return activeClasses > 0 ? f1Sum / activeClasses : 0;
}

function validatePositiveTemperatureMap(
  rawMap: unknown,
  fieldName: string,
): asserts rawMap is Record<string, number> {
  if (typeof rawMap !== 'object' || rawMap === null || Array.isArray(rawMap)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Invalid ${fieldName} in StratifiedTemperatureCalibrator payload.`,
    );
  }
  const proto = Object.getPrototypeOf(rawMap);
  if (proto !== Object.prototype && proto !== null) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Invalid ${fieldName} prototype in StratifiedTemperatureCalibrator payload.`,
    );
  }
  for (const key of Object.getOwnPropertyNames(rawMap)) {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Forbidden key "${key}" in ${fieldName}.`,
      );
    }
    const val = (rawMap as Record<string, unknown>)[key];
    if (typeof val !== 'number' || !Number.isFinite(val) || val <= 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Invalid temperature for "${key}" in ${fieldName}: ${String(val)}.`,
      );
    }
  }
}

function validateCountMap(
  rawMap: unknown,
  fieldName: string,
): asserts rawMap is Record<string, number> {
  if (typeof rawMap !== 'object' || rawMap === null || Array.isArray(rawMap)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Invalid ${fieldName} in StratifiedTemperatureCalibrator payload.`,
    );
  }
  const proto = Object.getPrototypeOf(rawMap);
  if (proto !== Object.prototype && proto !== null) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Invalid ${fieldName} prototype in StratifiedTemperatureCalibrator payload.`,
    );
  }
  for (const key of Object.getOwnPropertyNames(rawMap)) {
    if (key === '__proto__' || key === 'constructor' || key === 'prototype') {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Forbidden key "${key}" in ${fieldName}.`,
      );
    }
    const val = (rawMap as Record<string, unknown>)[key];
    if (typeof val !== 'number' || !Number.isInteger(val) || val < 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Invalid count for "${key}" in ${fieldName}: ${String(val)}.`,
      );
    }
  }
}

/**
 * Validates and verifies the SHA-256 integrity of a parsed StratifiedTemperatureCalibrator artifact.
 */
export function validateStratifiedCalibratorJson(raw: unknown): StratifiedTemperatureCalibrator {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Calibrator artifact must be a plain object.');
  }
  const rec = raw as Record<string, unknown>;
  if (
    rec.schemaVersion !== 1 ||
    typeof rec.globalTemperature !== 'number' ||
    !Number.isFinite(rec.globalTemperature) ||
    rec.globalTemperature <= 0
  ) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Invalid StratifiedTemperatureCalibrator payload.');
  }
  validatePositiveTemperatureMap(rec.languageTemperatures, 'languageTemperatures');
  validatePositiveTemperatureMap(rec.stratumTemperatures, 'stratumTemperatures');
  if (rec.stratumCounts !== undefined) {
    validateCountMap(rec.stratumCounts, 'stratumCounts');
  }
  if (rec.languageCounts !== undefined) {
    validateCountMap(rec.languageCounts, 'languageCounts');
  }
  if (rec.primitiveCardinalityCounts !== undefined) {
    validateCountMap(rec.primitiveCardinalityCounts, 'primitiveCardinalityCounts');
  }
  if (rec.stratumEffectiveSampleSizes !== undefined) {
    validatePositiveTemperatureMap(rec.stratumEffectiveSampleSizes, 'stratumEffectiveSampleSizes');
  }
  if (
    rec.minStratumSamples !== undefined &&
    (typeof rec.minStratumSamples !== 'number' || !Number.isInteger(rec.minStratumSamples) || rec.minStratumSamples < 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid minStratumSamples in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.l2Lambda !== undefined &&
    (typeof rec.l2Lambda !== 'number' || !Number.isFinite(rec.l2Lambda) || rec.l2Lambda < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid l2Lambda in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.totalSamples !== undefined &&
    (typeof rec.totalSamples !== 'number' || !Number.isInteger(rec.totalSamples) || rec.totalSamples < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid totalSamples in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.sampleEceBefore !== undefined &&
    (typeof rec.sampleEceBefore !== 'number' || !Number.isFinite(rec.sampleEceBefore) || rec.sampleEceBefore < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid sampleEceBefore in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.sampleEceAfterOof !== undefined &&
    (typeof rec.sampleEceAfterOof !== 'number' || !Number.isFinite(rec.sampleEceAfterOof) || rec.sampleEceAfterOof < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid sampleEceAfterOof in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (rec.oofTemperatures !== undefined) {
    if (!Array.isArray(rec.oofTemperatures)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        'Invalid oofTemperatures in StratifiedTemperatureCalibrator payload.',
      );
    }
    for (let i = 0; i < rec.oofTemperatures.length; i++) {
      const t = rec.oofTemperatures[i];
      if (typeof t !== 'number' || !Number.isFinite(t) || t <= 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid oofTemperatures[${i}] in StratifiedTemperatureCalibrator payload.`,
        );
      }
    }
  }
  if (rec.oofProbabilities !== undefined) {
    if (!Array.isArray(rec.oofProbabilities)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        'Invalid oofProbabilities in StratifiedTemperatureCalibrator payload.',
      );
    }
    for (let i = 0; i < rec.oofProbabilities.length; i++) {
      const row = rec.oofProbabilities[i];
      if (!Array.isArray(row) || row.length < 2) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid oofProbabilities[${i}] in StratifiedTemperatureCalibrator payload.`,
        );
      }
      for (let c = 0; c < row.length; c++) {
        const p = row[c];
        if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1 + 1e-9) {
          throw new DecisionValidationError(
            'ERR_INVALID_CALIBRATION_DATA',
            `Invalid oofProbabilities[${i}][${c}] in StratifiedTemperatureCalibrator payload.`,
          );
        }
      }
    }
  }
  if (rec.stratifyByCardinality !== undefined && typeof rec.stratifyByCardinality !== 'boolean') {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid stratifyByCardinality flag in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.hierarchicalParent !== undefined &&
    rec.hierarchicalParent !== 'language' &&
    rec.hierarchicalParent !== 'primitive_cardinality'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid hierarchicalParent mode in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (rec.primitiveCardinalityTemperatures !== undefined) {
    validatePositiveTemperatureMap(rec.primitiveCardinalityTemperatures, 'primitiveCardinalityTemperatures');
  }
  if (
    rec.hierarchicalPriorStrength !== undefined &&
    (typeof rec.hierarchicalPriorStrength !== 'number' ||
      !Number.isFinite(rec.hierarchicalPriorStrength) ||
      rec.hierarchicalPriorStrength < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid hierarchicalPriorStrength in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.recommendedUsePriorDebiasing !== undefined &&
    typeof rec.recommendedUsePriorDebiasing !== 'boolean'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid recommendedUsePriorDebiasing flag in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (rec.recommendedPriorDebiasingByPrimitive !== undefined) {
    if (
      typeof rec.recommendedPriorDebiasingByPrimitive !== 'object' ||
      rec.recommendedPriorDebiasingByPrimitive === null ||
      Array.isArray(rec.recommendedPriorDebiasingByPrimitive)
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        'Invalid recommendedPriorDebiasingByPrimitive in StratifiedTemperatureCalibrator payload.',
      );
    }
    const byPrim = rec.recommendedPriorDebiasingByPrimitive as Record<string, unknown>;
    for (const [k, v] of Object.entries(byPrim)) {
      if ((k !== 'noul' && k !== 'choice' && k !== 'score') || typeof v !== 'boolean') {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid recommendedPriorDebiasingByPrimitive entry "${k}" in StratifiedTemperatureCalibrator payload.`,
        );
      }
    }
  }
  if (rec.diagnostics !== undefined) {
    if (typeof rec.diagnostics !== 'object' || rec.diagnostics === null || Array.isArray(rec.diagnostics)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        'Invalid diagnostics in StratifiedTemperatureCalibrator payload.',
      );
    }
    const warnArr = (rec.diagnostics as Record<string, unknown>).warnings;
    if (!Array.isArray(warnArr) || warnArr.some((w) => typeof w !== 'string')) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        'Invalid diagnostics.warnings in StratifiedTemperatureCalibrator payload.',
      );
    }
  }
  if (
    rec.objective !== undefined &&
    rec.objective !== 'nll' &&
    rec.objective !== 'nll_brier'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid objective in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.halfLifeDays !== undefined &&
    (typeof rec.halfLifeDays !== 'number' || !Number.isFinite(rec.halfLifeDays) || rec.halfLifeDays <= 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid halfLifeDays in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.referenceTimestampIso !== undefined &&
    (typeof rec.referenceTimestampIso !== 'string' || !Number.isFinite(Date.parse(rec.referenceTimestampIso)))
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid referenceTimestampIso in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.effectiveSampleSize !== undefined &&
    (typeof rec.effectiveSampleSize !== 'number' ||
      !Number.isFinite(rec.effectiveSampleSize) ||
      rec.effectiveSampleSize <= 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid effectiveSampleSize in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (rec.promptTemplateFormat !== undefined && !isPromptTemplateFormat(rec.promptTemplateFormat)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid promptTemplateFormat in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (rec.modelId !== undefined && (typeof rec.modelId !== 'string' || rec.modelId.trim().length === 0)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid modelId in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.sampleEceAdaptiveOof !== undefined &&
    (typeof rec.sampleEceAdaptiveOof !== 'number' || !Number.isFinite(rec.sampleEceAdaptiveOof) || rec.sampleEceAdaptiveOof < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid sampleEceAdaptiveOof in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.sampleBrierAfterOof !== undefined &&
    (typeof rec.sampleBrierAfterOof !== 'number' || !Number.isFinite(rec.sampleBrierAfterOof) || rec.sampleBrierAfterOof < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid sampleBrierAfterOof in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.sampleNllAfterOof !== undefined &&
    (typeof rec.sampleNllAfterOof !== 'number' || !Number.isFinite(rec.sampleNllAfterOof) || rec.sampleNllAfterOof < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid sampleNllAfterOof in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.selectedL2Lambda !== undefined &&
    (typeof rec.selectedL2Lambda !== 'number' || !Number.isFinite(rec.selectedL2Lambda) || rec.selectedL2Lambda < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid selectedL2Lambda in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.selectedHierarchicalPriorStrength !== undefined &&
    (typeof rec.selectedHierarchicalPriorStrength !== 'number' ||
      !Number.isFinite(rec.selectedHierarchicalPriorStrength) ||
      rec.selectedHierarchicalPriorStrength < 0)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid selectedHierarchicalPriorStrength in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (
    rec.selectionMode !== undefined &&
    rec.selectionMode !== 'stratified_oof' &&
    rec.selectionMode !== 'global_oof' &&
    rec.selectionMode !== 'identity_fallback'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Invalid selectionMode in StratifiedTemperatureCalibrator payload.',
    );
  }
  if (typeof rec.artifactSha256 !== 'string' || !/^[0-9a-f]{64}$/.test(rec.artifactSha256)) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Calibrator artifact requires a valid 64-character lowercase hex artifactSha256.',
    );
  }
  const { artifactSha256, ...rest } = rec;
  const expected = computeCanonicalSha256(rest);
  if (expected !== artifactSha256) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      'Calibrator artifact SHA-256 verification failed.',
    );
  }
  return raw as StratifiedTemperatureCalibrator;
}

export const MIN_ALLOWED_TEMPERATURE = 0.15;
export const LOW_TEMP_MIN_L2_LAMBDA = 1e-2;
export const CALIBRATION_OOF_L2_GRID = [1e-4, 1e-3, 1e-2] as const;
export const CALIBRATION_OOF_LOW_TEMP_L2_GRID = [1e-2, 5e-2, 1e-1] as const;
export const CALIBRATION_OOF_HPS_GRID = [0, 4, 16, 48] as const;
export const CALIBRATION_OOF_MAX_AUROC_DROP = 0.005;

export type CalibrationSelectionMetric = 'nll' | 'brier' | 'nll_brier';

export type AurocGuardMode = 'fold_oof' | 'oof' | 'deployed';

export interface SelectCalibratorHyperparamsOofOptions {
  readonly minStratumSamples?: number;
  readonly numFolds?: number;
  readonly minTemperature?: number;
  readonly objective?: CalibrationObjective;
  /**
   * Strictly proper OOF scoring rule used to select hyperparameters (replaces discontinuous 15-bin ECE):
   * - `'nll'` (default when `objective === 'nll'`): minimize out-of-fold mean NLL (tie-break: Brier, adaptive ECE).
   * - `'nll_brier'` (default when `objective === 'nll_brier'`): minimize `oofNll + 0.5 * oofBrier`.
   * - `'brier'`: minimize out-of-fold multi-class Brier score (tie-break: NLL, adaptive ECE).
   */
  readonly selectionMetric?: CalibrationSelectionMetric;
  /**
   * Probability mapping used to check mistake-AUROC non-regression:
   * - `'fold_oof'` (default): weighted mean within-fold strictly out-of-fold mistake-AUROC
   *   (`pos_f * neg_f` weights across folds where each fold shares a single OOF temperature map,
   *   eliminating cross-fold temperature jitter without any in-sample leakage; falls back to `'oof'`
   *   if no single fold contains both mistakes and correct predictions).
   * - `'oof'`: pooled strictly out-of-fold probabilities across calibration folds.
   * - `'deployed'` (opt-in, in-sample): single deployed mapping evaluated in-sample on the
   *   calibration split (emits an explicit in-sample warning).
   */
  readonly aurocGuardMode?: AurocGuardMode;
  readonly scalarOnly?: boolean;
  readonly hierarchicalParent?: HierarchicalParentMode;
  readonly maxMistakeAurocDrop?: number;
  readonly recommendedUsePriorDebiasing?: boolean;
  readonly recommendedPriorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  /** Enables automatic OOF per-primitive prior-debiasing gate when samples include `priorLogits` (default: `true`). */
  readonly gatePriorDebiasingByPrimitive?: boolean;
  readonly halfLifeDays?: number;
  readonly referenceTimestampIso?: string;
  readonly promptTemplateFormat?: PromptTemplateFormat;
  readonly modelId?: string;
}

export interface CalibratorHyperparamSelectionResult {
  readonly calibrator: StratifiedTemperatureCalibrator;
  readonly l2Lambda: number;
  readonly hierarchicalPriorStrength: number;
  readonly oofEce: number;
  readonly oofEceAdaptive: number;
  readonly oofBrier: number;
  readonly oofNll: number;
  readonly selectionMetric: CalibrationSelectionMetric;
  readonly aurocGuardMode: AurocGuardMode;
  readonly aurocGuardInSample: boolean;
  readonly candidatesEvaluated: number;
  readonly stratified: boolean;
  readonly rawMistakeAuroc: number | null;
  readonly oofMistakeAuroc: number | null;
  readonly selectionMode: 'stratified_oof' | 'global_oof' | 'identity_fallback';
  readonly recommendedPriorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  readonly warnings: readonly string[];
}

function computeMistakeAurocFromProbs(
  probsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
): number | null {
  const mistakeLabels: number[] = [];
  const uncertaintyScores: number[] = [];
  for (let i = 0; i < probsList.length; i++) {
    const probs = probsList[i]!;
    const y = labelIndices[i]!;
    let bestIdx = 0;
    let bestP = probs[0] ?? 0;
    for (let c = 1; c < probs.length; c++) {
      const p = probs[c] ?? 0;
      if (p > bestP) {
        bestP = p;
        bestIdx = c;
      }
    }
    mistakeLabels.push(bestIdx === y ? 0 : 1);
    uncertaintyScores.push(Math.min(1, Math.max(0, 1 - bestP)));
  }
  const hasPosMistake = mistakeLabels.some((v) => v === 1);
  const hasNegCorrect = mistakeLabels.some((v) => v === 0);
  return hasPosMistake && hasNegCorrect ? computeBinaryAUROC(uncertaintyScores, mistakeLabels) : null;
}

function computeWithinFoldMistakeAurocComparison(
  rawProbsList: readonly (readonly number[])[],
  oofProbsList: readonly (readonly number[])[],
  labelIndices: readonly number[],
  foldOfSample: readonly number[],
  effectiveFolds: number,
): { readonly rawAuroc: number | null; readonly oofAuroc: number | null } {
  let totalPairWeight = 0;
  let weightedRawSum = 0;
  let weightedOofSum = 0;

  for (let fold = 0; fold < effectiveFolds; fold++) {
    const foldRawProbs: (readonly number[])[] = [];
    const foldOofProbs: (readonly number[])[] = [];
    const foldLabels: number[] = [];
    let rawPos = 0;
    let rawNeg = 0;

    for (let i = 0; i < labelIndices.length; i++) {
      if (foldOfSample[i] !== fold) {
        continue;
      }
      const rp = rawProbsList[i]!;
      const y = labelIndices[i]!;
      foldRawProbs.push(rp);
      foldOofProbs.push(oofProbsList[i]!);
      foldLabels.push(y);

      let bestIdx = 0;
      let bestP = rp[0] ?? 0;
      for (let c = 1; c < rp.length; c++) {
        const p = rp[c] ?? 0;
        if (p > bestP) {
          bestP = p;
          bestIdx = c;
        }
      }
      if (bestIdx === y) {
        rawNeg++;
      } else {
        rawPos++;
      }
    }

    if (rawPos === 0 || rawNeg === 0) {
      continue;
    }
    const rawFoldAuroc = computeMistakeAurocFromProbs(foldRawProbs, foldLabels);
    const oofFoldAuroc = computeMistakeAurocFromProbs(foldOofProbs, foldLabels);
    if (rawFoldAuroc === null || oofFoldAuroc === null) {
      continue;
    }
    const pairWeight = rawPos * rawNeg;
    totalPairWeight += pairWeight;
    weightedRawSum += pairWeight * rawFoldAuroc;
    weightedOofSum += pairWeight * oofFoldAuroc;
  }

  if (totalPairWeight === 0) {
    return {
      rawAuroc: computeMistakeAurocFromProbs(rawProbsList, labelIndices),
      oofAuroc: computeMistakeAurocFromProbs(oofProbsList, labelIndices),
    };
  }
  return {
    rawAuroc: weightedRawSum / totalPairWeight,
    oofAuroc: weightedOofSum / totalPairWeight,
  };
}

function stampCalibratorOofDiagnostics(
  base: StratifiedTemperatureCalibrator,
  diagnosticsInput: {
    readonly sampleEceAdaptiveOof: number;
    readonly sampleBrierAfterOof: number;
    readonly sampleNllAfterOof: number;
    readonly selectedL2Lambda: number;
    readonly selectedHierarchicalPriorStrength: number;
    readonly selectionMode: 'stratified_oof' | 'global_oof' | 'identity_fallback';
    readonly recommendedUsePriorDebiasing?: boolean;
    readonly recommendedPriorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
    readonly extraWarnings?: readonly string[];
  },
): StratifiedTemperatureCalibrator {
  const { artifactSha256: _oldSha, diagnostics: oldDiag, ...rest } = base;
  const mergedWarnSet = new Set<string>(oldDiag?.warnings ?? []);
  for (const w of diagnosticsInput.extraWarnings ?? []) {
    mergedWarnSet.add(w);
  }
  const payload = {
    ...rest,
    ...(diagnosticsInput.recommendedUsePriorDebiasing !== undefined
      ? { recommendedUsePriorDebiasing: diagnosticsInput.recommendedUsePriorDebiasing }
      : {}),
    ...(diagnosticsInput.recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive: diagnosticsInput.recommendedPriorDebiasingByPrimitive }
      : {}),
    sampleEceAdaptiveOof: diagnosticsInput.sampleEceAdaptiveOof,
    sampleBrierAfterOof: diagnosticsInput.sampleBrierAfterOof,
    sampleNllAfterOof: diagnosticsInput.sampleNllAfterOof,
    selectedL2Lambda: diagnosticsInput.selectedL2Lambda,
    selectedHierarchicalPriorStrength: diagnosticsInput.selectedHierarchicalPriorStrength,
    selectionMode: diagnosticsInput.selectionMode,
    diagnostics: { warnings: Array.from(mergedWarnSet).sort() },
  };
  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

function buildIdentityFallbackCalibrator(
  samples: readonly CalibrationSample[],
  options: SelectCalibratorHyperparamsOofOptions,
  extraWarnings: readonly string[] = [],
): StratifiedTemperatureCalibrator {
  const stratumCounts: Record<string, number> = {};
  const stratumTemperatures: Record<string, number> = {};
  const languageCounts: Partial<Record<LanguageTag, number>> = {};
  const languageTemperatures: Partial<Record<LanguageTag, number>> = {};
  const oofProbabilities: number[][] = [];
  const oofTemperatures: number[] = [];
  const labels: number[] = [];

  for (const s of samples) {
    const sk = `${s.language}:${s.questionType}`;
    stratumCounts[sk] = (stratumCounts[sk] ?? 0) + 1;
    stratumTemperatures[sk] = 1.0;
    languageCounts[s.language] = (languageCounts[s.language] ?? 0) + 1;
    languageTemperatures[s.language] = 1.0;
    oofProbabilities.push(softmax(s.logits));
    oofTemperatures.push(1.0);
    labels.push(s.labelIndex);
  }

  const rawEce = computeECE(oofProbabilities, labels);
  const rawAdaptiveEce = computeAdaptiveECE(oofProbabilities, labels);
  const rawBrier = computeBrierScore(oofProbabilities, labels);
  const rawNll = computeMeanNll(oofProbabilities, labels);
  const diagnostics = computeCalibratorDiagnosticWarnings({
    samples,
    globalTemperature: 1.0,
    languageTemperatures,
    stratumTemperatures,
    minTemperature: undefined,
    l2Lambda: 0,
    hierarchicalPriorStrength: 0,
    isIdentityFallback: true,
    rawProbs: oofProbabilities,
    oofProbabilities,
    labels,
    sampleEceBefore: rawEce,
    sampleEceAfterOof: rawEce,
    sampleEceAdaptiveOof: rawAdaptiveEce,
    extraWarnings,
  });
  const payload = {
    schemaVersion: 1 as const,
    globalTemperature: 1.0,
    languageTemperatures,
    stratumTemperatures,
    stratumCounts,
    languageCounts,
    minStratumSamples: samples.length + 1,
    l2Lambda: 0,
    ...(options.objective !== undefined && options.objective !== 'nll'
      ? { objective: options.objective }
      : {}),
    ...(options.recommendedUsePriorDebiasing !== undefined
      ? { recommendedUsePriorDebiasing: options.recommendedUsePriorDebiasing }
      : {}),
    ...(options.recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive: options.recommendedPriorDebiasingByPrimitive }
      : {}),
    ...(options.halfLifeDays !== undefined ? { halfLifeDays: options.halfLifeDays } : {}),
    ...(options.referenceTimestampIso !== undefined
      ? { referenceTimestampIso: options.referenceTimestampIso }
      : {}),
    ...(options.promptTemplateFormat !== undefined
      ? { promptTemplateFormat: options.promptTemplateFormat }
      : {}),
    ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
    totalSamples: samples.length,
    oofProbabilities,
    oofTemperatures,
    sampleEceBefore: rawEce,
    sampleEceAfterOof: rawEce,
    sampleEceAdaptiveOof: rawAdaptiveEce,
    sampleBrierAfterOof: rawBrier,
    sampleNllAfterOof: rawNll,
    selectedL2Lambda: 0,
    selectedHierarchicalPriorStrength: 0,
    selectionMode: 'identity_fallback' as const,
    diagnostics,
  };
  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

/**
 * Evaluates content-free prior debiasing strictly out-of-fold per question primitive (`noul`, `choice`, `score`)
 * so prior debiasing is enabled only for primitives where OOF proper loss strictly improves without hurting accuracy.
 */
export function selectPriorDebiasingByPrimitiveOof(
  samples: readonly CalibrationSample[],
  options: SelectCalibratorHyperparamsOofOptions = {},
): PriorDebiasingByPrimitive {
  const result: PriorDebiasingByPrimitive = {};
  const selectionMetric: CalibrationSelectionMetric =
    options.selectionMetric ?? (options.objective === 'nll_brier' ? 'nll_brier' : 'nll');
  const computeLoss = (sel: { readonly oofNll: number; readonly oofBrier: number }): number =>
    selectionMetric === 'brier'
      ? sel.oofBrier
      : selectionMetric === 'nll_brier'
        ? sel.oofNll + 0.5 * sel.oofBrier
        : sel.oofNll;
  const computeAcc = (probsList: readonly (readonly number[])[], labels: readonly number[]): number => {
    let ok = 0;
    for (let i = 0; i < probsList.length; i++) {
      const probs = probsList[i]!;
      let bestIdx = 0;
      let bestP = probs[0]!;
      for (let k = 1; k < probs.length; k++) {
        if (probs[k]! > bestP) {
          bestP = probs[k]!;
          bestIdx = k;
        }
      }
      if (bestIdx === labels[i]!) ok += 1;
    }
    return probsList.length > 0 ? ok / probsList.length : 0;
  };

  for (const prim of ['noul', 'choice', 'score'] as const) {
    const primSamples = samples.filter((s) => s.questionType === prim);
    if (primSamples.length < 2 || !primSamples.every((s) => s.priorLogits !== undefined)) {
      continue;
    }
    const subOpts: SelectCalibratorHyperparamsOofOptions = {
      ...options,
      gatePriorDebiasingByPrimitive: false,
      numFolds: Math.min(options.numFolds ?? 5, primSamples.length),
    };
    const rawSamples: CalibrationSample[] = primSamples.map((s) => ({
      logits: s.logits,
      labelIndex: s.labelIndex,
      language: s.language,
      questionType: s.questionType,
      ...(s.timestampIso !== undefined ? { timestampIso: s.timestampIso } : {}),
      ...(s.weight !== undefined ? { weight: s.weight } : {}),
    }));
    const debiasedSamples: CalibrationSample[] = primSamples.map((s) => ({
      logits: applyPriorDebiasing(s.logits, s.priorLogits!),
      labelIndex: s.labelIndex,
      language: s.language,
      questionType: s.questionType,
      ...(s.timestampIso !== undefined ? { timestampIso: s.timestampIso } : {}),
      ...(s.weight !== undefined ? { weight: s.weight } : {}),
    }));
    const rawSel = selectCalibratorHyperparamsOof(rawSamples, subOpts);
    const debSel = selectCalibratorHyperparamsOof(debiasedSamples, subOpts);
    const primLabels = primSamples.map((s) => s.labelIndex);
    const rawAcc = computeAcc(rawSel.calibrator.oofProbabilities, primLabels);
    const debAcc = computeAcc(debSel.calibrator.oofProbabilities, primLabels);
    result[prim] =
      debSel.selectionMode !== 'identity_fallback' &&
      computeLoss(debSel) < computeLoss(rawSel) - 1e-4 &&
      debAcc >= rawAcc - 0.005;
  }
  return result;
}

/**
 * Selects temperature calibration hyperparameters via OOF CV grid search over
 * `CALIBRATION_OOF_L2_GRID` / `CALIBRATION_OOF_LOW_TEMP_L2_GRID` x `CALIBRATION_OOF_HPS_GRID`
 * with mistake-AUROC & OOF NLL/Brier non-degradation guards and deterministic identity fallback.
 */
export function selectCalibratorHyperparamsOof(
  samples: readonly CalibrationSample[],
  options: SelectCalibratorHyperparamsOofOptions = {},
): CalibratorHyperparamSelectionResult {
  if (samples.length < 2) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `selectCalibratorHyperparamsOof requires at least 2 samples (got ${samples.length}).`,
    );
  }
  const minStratumSamples = options.minStratumSamples ?? 20;
  const numFolds = options.numFolds ?? 5;
  const minTemperature = options.minTemperature ?? 0.25;
  if (
    !Number.isFinite(minTemperature) ||
    minTemperature < MIN_ALLOWED_TEMPERATURE ||
    minTemperature >= Math.exp(3.5)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `minTemperature must be finite in [${MIN_ALLOWED_TEMPERATURE}, exp(3.5)) (got ${minTemperature}).`,
    );
  }
  const objective = options.objective ?? 'nll';
  const selectionMetric: CalibrationSelectionMetric =
    options.selectionMetric ?? (objective === 'nll_brier' ? 'nll_brier' : 'nll');
  const aurocGuardMode: AurocGuardMode = options.aurocGuardMode ?? 'fold_oof';
  if (aurocGuardMode !== 'fold_oof' && aurocGuardMode !== 'oof' && aurocGuardMode !== 'deployed') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `aurocGuardMode must be 'fold_oof', 'oof', or 'deployed' (got ${String(aurocGuardMode)}).`,
    );
  }
  const aurocGuardInSample = aurocGuardMode === 'deployed';
  const hierarchicalParent = options.hierarchicalParent ?? 'primitive_cardinality';
  const maxMistakeAurocDrop = options.maxMistakeAurocDrop ?? CALIBRATION_OOF_MAX_AUROC_DROP;
  if (!Number.isFinite(maxMistakeAurocDrop) || maxMistakeAurocDrop < 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxMistakeAurocDrop must be finite and >= 0 (got ${String(maxMistakeAurocDrop)}).`,
    );
  }

  let effectiveSamples: readonly CalibrationSample[] = samples;
  let recommendedPriorDebiasingByPrimitive = options.recommendedPriorDebiasingByPrimitive;
  let recommendedUsePriorDebiasing = options.recommendedUsePriorDebiasing;
  if (options.gatePriorDebiasingByPrimitive !== false && samples.some((s) => s.priorLogits !== undefined)) {
    const byPrim = selectPriorDebiasingByPrimitiveOof(samples, options);
    if (Object.keys(byPrim).length > 0) {
      recommendedPriorDebiasingByPrimitive = byPrim;
      recommendedUsePriorDebiasing = Object.values(byPrim).some(Boolean);
      effectiveSamples = samples.map((s) => ({
        logits:
          byPrim[s.questionType] === true && s.priorLogits !== undefined
            ? applyPriorDebiasing(s.logits, s.priorLogits)
            : s.logits,
        labelIndex: s.labelIndex,
        language: s.language,
        questionType: s.questionType,
        ...(s.timestampIso !== undefined ? { timestampIso: s.timestampIso } : {}),
        ...(s.weight !== undefined ? { weight: s.weight } : {}),
      }));
    }
  }

  const warnings: string[] = [];
  if (aurocGuardInSample) {
    warnings.push(
      'aurocGuardMode="deployed" evaluates mistake-AUROC in-sample on the full fitted calibrator; prefer "fold_oof" for strictly out-of-fold non-regression gating.',
    );
  }
  if (effectiveSamples.length < 50) {
    warnings.push(
      `Small calibration sample count (N=${effectiveSamples.length} < 50); OOF temperature estimates may have elevated variance.`,
    );
  }
  if (effectiveSamples.length < numFolds) {
    warnings.push(
      `Calibration sample count (N=${effectiveSamples.length}) < numFolds (${numFolds}); reduced OOF CV folds to ${effectiveSamples.length}.`,
    );
  }

  const labelIndices = effectiveSamples.map((s) => s.labelIndex);
  const rawProbsList = effectiveSamples.map((s) => softmax(s.logits));
  const rawOofBrier = computeBrierScore(rawProbsList, labelIndices);
  const rawOofNll = computeMeanNll(rawProbsList, labelIndices);
  const pooledRawMistakeAuroc = computeMistakeAurocFromProbs(rawProbsList, labelIndices);
  const stratifiedFolds = assignCalibrationFolds(effectiveSamples, numFolds, true);
  const globalFolds = assignCalibrationFolds(effectiveSamples, numFolds, false);
  const l2Grid = minTemperature < 1.0 ? CALIBRATION_OOF_LOW_TEMP_L2_GRID : CALIBRATION_OOF_L2_GRID;

  const sharedBaseOpts: Omit<
    StratifiedCalibratorOptions,
    'stratifyByCardinality' | 'hierarchicalParent' | 'minStratumSamples' | 'l2Lambda' | 'hierarchicalPriorStrength'
  > = {
    numFolds,
    minTemperature,
    objective,
    ...(recommendedUsePriorDebiasing !== undefined ? { recommendedUsePriorDebiasing } : {}),
    ...(recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive }
      : {}),
    ...(options.halfLifeDays !== undefined ? { halfLifeDays: options.halfLifeDays } : {}),
    ...(options.referenceTimestampIso !== undefined
      ? { referenceTimestampIso: options.referenceTimestampIso }
      : {}),
    ...(options.promptTemplateFormat !== undefined
      ? { promptTemplateFormat: options.promptTemplateFormat }
      : {}),
    ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
  };

  type CandidateEval = {
    readonly calibrator: StratifiedTemperatureCalibrator;
    readonly l2Lambda: number;
    readonly hierarchicalPriorStrength: number;
    readonly oofEce: number;
    readonly oofEceAdaptive: number;
    readonly oofBrier: number;
    readonly oofNll: number;
    readonly guardRawAuroc: number | null;
    readonly guardOofAuroc: number | null;
    readonly stratified: boolean;
  };
  const candidates: CandidateEval[] = [];

  const evaluateCandidate = (
    calibrator: StratifiedTemperatureCalibrator,
    l2Lambda: number,
    hierarchicalPriorStrength: number,
    stratified: boolean,
  ): void => {
    const oofProbs = calibrator.oofProbabilities;
    const oofEce = calibrator.sampleEceAfterOof;
    const oofEceAdaptive = calibrator.sampleEceAdaptiveOof ?? computeAdaptiveECE(oofProbs, labelIndices);
    const oofBrier = calibrator.sampleBrierAfterOof ?? computeBrierScore(oofProbs, labelIndices);
    const oofNll = calibrator.sampleNllAfterOof ?? computeMeanNll(oofProbs, labelIndices);

    let guardRawAuroc: number | null;
    let guardOofAuroc: number | null;
    if (aurocGuardMode === 'fold_oof') {
      const folds = stratified ? stratifiedFolds : globalFolds;
      const cmp = computeWithinFoldMistakeAurocComparison(
        rawProbsList,
        oofProbs,
        labelIndices,
        folds.foldOfSample,
        folds.effectiveFolds,
      );
      guardRawAuroc = cmp.rawAuroc;
      guardOofAuroc = cmp.oofAuroc;
    } else if (aurocGuardMode === 'deployed') {
      const deployedProbs = effectiveSamples.map(
        (s) => applyStratifiedCalibration(s.logits, s.language, s.questionType, calibrator).probabilities,
      );
      guardRawAuroc = pooledRawMistakeAuroc;
      guardOofAuroc = computeMistakeAurocFromProbs(deployedProbs, labelIndices);
    } else {
      guardRawAuroc = pooledRawMistakeAuroc;
      guardOofAuroc = computeMistakeAurocFromProbs(oofProbs, labelIndices);
    }

    candidates.push({
      calibrator,
      l2Lambda,
      hierarchicalPriorStrength,
      oofEce,
      oofEceAdaptive,
      oofBrier,
      oofNll,
      guardRawAuroc,
      guardOofAuroc,
      stratified,
    });
  };

  if (options.scalarOnly !== true) {
    for (const l2Lambda of l2Grid) {
      for (const hierarchicalPriorStrength of CALIBRATION_OOF_HPS_GRID) {
        const calibrator = fitStratifiedTemperatureCalibrator(effectiveSamples, {
          ...sharedBaseOpts,
          stratifyByCardinality: true,
          hierarchicalParent,
          minStratumSamples,
          l2Lambda,
          hierarchicalPriorStrength,
        });
        evaluateCandidate(calibrator, l2Lambda, hierarchicalPriorStrength, true);
      }
    }
  }

  // Global-only candidates avoid sparse-stratum variance collapse on small calibration splits.
  const globalMinStratum = Math.max(effectiveSamples.length + 1, minStratumSamples);
  for (const l2Lambda of l2Grid) {
    const calibrator = fitStratifiedTemperatureCalibrator(effectiveSamples, {
      ...sharedBaseOpts,
      stratifyByCardinality: false,
      minStratumSamples: globalMinStratum,
      l2Lambda,
      hierarchicalPriorStrength: 0,
    });
    evaluateCandidate(calibrator, l2Lambda, 0, false);
  }

  const computeSelectionLoss = (cand: {
    readonly oofNll: number;
    readonly oofBrier: number;
  }): number => {
    if (selectionMetric === 'brier') {
      return cand.oofBrier;
    }
    if (selectionMetric === 'nll_brier') {
      return cand.oofNll + 0.5 * cand.oofBrier;
    }
    return cand.oofNll;
  };
  const rawSelectionLoss = computeSelectionLoss({ oofNll: rawOofNll, oofBrier: rawOofBrier });

  const candidatesEvaluated = candidates.length;
  const aurocAdmissible = candidates.filter(
    (c) =>
      c.guardRawAuroc === null ||
      c.guardOofAuroc === null ||
      c.guardOofAuroc >= c.guardRawAuroc - maxMistakeAurocDrop,
  );
  const admissible = aurocAdmissible.filter(
    (c) =>
      computeSelectionLoss(c) <= rawSelectionLoss + 1e-6 &&
      !(c.oofNll > rawOofNll + 1e-6 && c.oofBrier > rawOofBrier + 1e-6),
  );

  if (admissible.length === 0) {
    const fallbackReason =
      aurocAdmissible.length === 0
        ? `All ${candidatesEvaluated} OOF calibration candidates degraded mistakeAUROC by > ${maxMistakeAurocDrop}; falling back to T=1.0 identity calibration.`
        : `All ${aurocAdmissible.length} AUROC-admissible OOF calibration candidates degraded OOF NLL/Brier relative to T=1.0 (${rawOofNll.toFixed(6)}/${rawOofBrier.toFixed(6)}); falling back to T=1.0 identity calibration.`;
    warnings.push(fallbackReason);
    const idCal = buildIdentityFallbackCalibrator(
      effectiveSamples,
      {
        ...options,
        ...(recommendedUsePriorDebiasing !== undefined ? { recommendedUsePriorDebiasing } : {}),
        ...(recommendedPriorDebiasingByPrimitive !== undefined
          ? { recommendedPriorDebiasingByPrimitive }
          : {}),
      },
      warnings,
    );
    const fallbackRawAuroc =
      aurocGuardMode === 'fold_oof'
        ? computeWithinFoldMistakeAurocComparison(
            rawProbsList,
            rawProbsList,
            labelIndices,
            globalFolds.foldOfSample,
            globalFolds.effectiveFolds,
          ).rawAuroc
        : pooledRawMistakeAuroc;
    return {
      calibrator: idCal,
      l2Lambda: 0,
      hierarchicalPriorStrength: 0,
      oofEce: idCal.sampleEceAfterOof,
      oofEceAdaptive: idCal.sampleEceAdaptiveOof!,
      oofBrier: idCal.sampleBrierAfterOof!,
      oofNll: idCal.sampleNllAfterOof!,
      selectionMetric,
      aurocGuardMode,
      aurocGuardInSample,
      candidatesEvaluated,
      stratified: false,
      rawMistakeAuroc: fallbackRawAuroc,
      oofMistakeAuroc: fallbackRawAuroc,
      selectionMode: 'identity_fallback',
      ...(recommendedPriorDebiasingByPrimitive !== undefined
        ? { recommendedPriorDebiasingByPrimitive }
        : {}),
      warnings,
    };
  }

  let best = admissible[0]!;
  let bestLoss = computeSelectionLoss(best);
  for (let i = 1; i < admissible.length; i++) {
    const cand = admissible[i]!;
    const candLoss = computeSelectionLoss(cand);
    const tieSecondaryBetter =
      selectionMetric === 'brier'
        ? cand.oofNll < best.oofNll - 1e-9 ||
          (Math.abs(cand.oofNll - best.oofNll) <= 1e-9 && cand.oofEceAdaptive < best.oofEceAdaptive)
        : cand.oofBrier < best.oofBrier - 1e-9 ||
          (Math.abs(cand.oofBrier - best.oofBrier) <= 1e-9 &&
            cand.oofEceAdaptive < best.oofEceAdaptive);
    if (candLoss < bestLoss - 1e-9 || (Math.abs(candLoss - bestLoss) <= 1e-9 && tieSecondaryBetter)) {
      best = cand;
      bestLoss = candLoss;
    }
  }

  const selectionMode = best.stratified ? ('stratified_oof' as const) : ('global_oof' as const);
  const sparseStrata = Object.entries(best.calibrator.stratumCounts)
    .filter(([, cnt]) => cnt < minStratumSamples)
    .map(([k]) => k);
  if (best.stratified && sparseStrata.length > 0 && sparseStrata.length === Object.keys(best.calibrator.stratumCounts).length) {
    warnings.push(
      `All strata had < minStratumSamples (${minStratumSamples}); stratum temperatures fell back to language/global priors.`,
    );
  }

  const stamped = stampCalibratorOofDiagnostics(best.calibrator, {
    sampleEceAdaptiveOof: best.oofEceAdaptive,
    sampleBrierAfterOof: best.oofBrier,
    sampleNllAfterOof: best.oofNll,
    selectedL2Lambda: best.l2Lambda,
    selectedHierarchicalPriorStrength: best.hierarchicalPriorStrength,
    selectionMode,
    ...(recommendedUsePriorDebiasing !== undefined ? { recommendedUsePriorDebiasing } : {}),
    ...(recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive }
      : {}),
    extraWarnings: warnings,
  });

  return {
    calibrator: stamped,
    l2Lambda: best.l2Lambda,
    hierarchicalPriorStrength: best.hierarchicalPriorStrength,
    oofEce: best.oofEce,
    oofEceAdaptive: best.oofEceAdaptive,
    oofBrier: best.oofBrier,
    oofNll: best.oofNll,
    selectionMetric,
    aurocGuardMode,
    aurocGuardInSample,
    candidatesEvaluated,
    stratified: best.stratified,
    rawMistakeAuroc: best.guardRawAuroc,
    oofMistakeAuroc: best.guardOofAuroc,
    selectionMode,
    ...(recommendedPriorDebiasingByPrimitive !== undefined
      ? { recommendedPriorDebiasingByPrimitive }
      : {}),
    warnings,
  };
}
