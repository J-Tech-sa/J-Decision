import { DecisionValidationError } from './schema.ts';

export interface ReconciledComplementResult {
  readonly pA: number;
  readonly pNotA: number;
  readonly coherenceError: number;
}

export interface AggregatedPermutedResult {
  readonly averaged: number[];
  readonly meanPairwiseTvd: number;
  readonly maxPairwiseTvd: number;
}

export interface PermutationAggregationResult {
  readonly probabilities: Record<string, number>;
  readonly meanPairwiseTvd: number;
  readonly maxPairwiseTvd: number;
  readonly permutationCount: number;
}

function assertProbability(value: number, name: string): void {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `${name} must be in [0, 1], got ${value}.`);
  }
}

function clampProb(value: number, eps = 1e-9): number {
  return Math.max(eps, Math.min(1 - eps, value));
}

function validateDistributionPair(p: readonly number[], q: readonly number[]): void {
  if (p.length === 0 || p.length !== q.length) {
    throw new DecisionValidationError(
      'ERR_INVALID_CALIBRATION_DATA',
      `Distributions p (${p.length}) and q (${q.length}) must be non-empty and equal length.`,
    );
  }
  for (let i = 0; i < p.length; i++) {
    const pi = p[i]!;
    const qi = q[i]!;
    if (!Number.isFinite(pi) || pi < 0 || !Number.isFinite(qi) || qi < 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Invalid probability values at index ${i} (${pi}, ${qi}).`,
      );
    }
  }
}

/**
 * Computes complement coherence error |P(A) + P(not A) - 1|.
 */
export function computeComplementCoherenceError(pA: number, pNotA: number): number {
  assertProbability(pA, 'pA');
  assertProbability(pNotA, 'pNotA');
  return Math.abs(pA + pNotA - 1);
}

/**
 * Symmetrically reconciles complement probabilities (P(A), P(not A)) in log-odds space.
 */
export function reconcileComplementProbabilities(
  pA: number,
  pNotA: number,
): ReconciledComplementResult {
  const coherenceError = computeComplementCoherenceError(pA, pNotA);
  const eps = 1e-9;
  const pAc = clampProb(pA, eps);
  const pNotAc = clampProb(pNotA, eps);

  const logitA = Math.log(pAc / (1 - pAc));
  const logitFromNotA = Math.log((1 - pNotAc) / pNotAc);
  const avgLogit = 0.5 * (logitA + logitFromNotA);

  const reconciledA = 1 / (1 + Math.exp(-avgLogit));
  const reconciledNotA = 1 - reconciledA;

  return {
    pA: reconciledA,
    pNotA: reconciledNotA,
    coherenceError,
  };
}

/**
 * Computes Total Variation Distance: 0.5 * sum_i |p_i - q_i|.
 */
export function computeTotalVariationDistance(p: readonly number[], q: readonly number[]): number {
  validateDistributionPair(p, q);
  let sumAbs = 0;
  for (let i = 0; i < p.length; i++) {
    sumAbs += Math.abs(p[i]! - q[i]!);
  }
  return 0.5 * sumAbs;
}

/**
 * Computes symmetric KL divergence 0.5 * (KL(P || Q) + KL(Q || P)) with epsilon clamping (1e-9).
 */
export function computeSymmetricKL(p: readonly number[], q: readonly number[], eps = 1e-9): number {
  validateDistributionPair(p, q);
  if (!Number.isFinite(eps) || eps <= 0 || eps >= 0.1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `eps must be in (0, 0.1), got ${eps}.`);
  }

  const k = p.length;
  const pNorm = new Array<number>(k);
  const qNorm = new Array<number>(k);
  let pSum = 0;
  let qSum = 0;
  for (let i = 0; i < k; i++) {
    const pv = Math.max(eps, p[i]!);
    const qv = Math.max(eps, q[i]!);
    pNorm[i] = pv;
    qNorm[i] = qv;
    pSum += pv;
    qSum += qv;
  }

  let klPQ = 0;
  let klQP = 0;
  for (let i = 0; i < k; i++) {
    const pi = pNorm[i]! / pSum;
    const qi = qNorm[i]! / qSum;
    klPQ += pi * Math.log(pi / qi);
    klQP += qi * Math.log(qi / pi);
  }

  return 0.5 * (klPQ + klQP);
}

/**
 * Aggregates probability distributions across option-order permutations and reports pairwise TVD stability.
 */
export function aggregatePermutedDistributions(
  distributions: readonly (readonly number[])[],
): AggregatedPermutedResult {
  if (distributions.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'distributions must be non-empty.');
  }
  const k = distributions[0]!.length;
  if (k === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Each distribution must have length >= 1.');
  }

  for (let m = 0; m < distributions.length; m++) {
    const dist = distributions[m]!;
    if (dist.length !== k) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Distribution ${m} has length ${dist.length}, expected ${k}.`,
      );
    }
    for (let i = 0; i < k; i++) {
      const v = dist[i]!;
      if (!Number.isFinite(v) || v < 0) {
        throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid probability ${v} at [${m}][${i}].`);
      }
    }
  }

  const averaged = new Array<number>(k).fill(0);
  for (const dist of distributions) {
    for (let i = 0; i < k; i++) {
      averaged[i] = averaged[i]! + dist[i]!;
    }
  }
  let avgSum = 0;
  for (let i = 0; i < k; i++) {
    averaged[i] = averaged[i]! / distributions.length;
    avgSum += averaged[i]!;
  }
  if (avgSum > 0) {
    for (let i = 0; i < k; i++) {
      averaged[i] = averaged[i]! / avgSum;
    }
  }

  if (distributions.length === 1) {
    return {
      averaged,
      meanPairwiseTvd: 0,
      maxPairwiseTvd: 0,
    };
  }

  const tvdStats = computePairwiseTvdStats(distributions);
  return {
    averaged,
    meanPairwiseTvd: tvdStats.meanPairwiseTvd,
    maxPairwiseTvd: tvdStats.maxPairwiseTvd,
  };
}

function computePairwiseTvdStats(
  distributions: readonly (readonly number[])[],
): { readonly meanPairwiseTvd: number; readonly maxPairwiseTvd: number } {
  if (distributions.length <= 1) {
    return { meanPairwiseTvd: 0, maxPairwiseTvd: 0 };
  }
  let pairCount = 0;
  let sumTvd = 0;
  let maxTvd = 0;
  for (let i = 0; i < distributions.length; i++) {
    for (let j = i + 1; j < distributions.length; j++) {
      const tvd = computeTotalVariationDistance(distributions[i]!, distributions[j]!);
      sumTvd += tvd;
      if (tvd > maxTvd) {
        maxTvd = tvd;
      }
      pairCount++;
    }
  }
  return {
    meanPairwiseTvd: sumTvd / pairCount,
    maxPairwiseTvd: maxTvd,
  };
}

/**
 * Reconciles permuted option-key probability maps via normalized log-space geometric mean,
 * preserving Bayes/KL centroid symmetry and reporting pairwise TVD spread.
 */
export function aggregatePermutedDistributionsLogSpace(
  distributions: readonly Readonly<Record<string, number>>[],
  eps = 1e-9,
): PermutationAggregationResult {
  if (distributions.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'distributions must be non-empty.');
  }
  if (!Number.isFinite(eps) || eps <= 0 || eps >= 0.1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `eps must be in (0, 0.1), got ${eps}.`);
  }

  const keys = Object.keys(distributions[0]!);
  if (keys.length === 0) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Each distribution must have at least 1 key.');
  }

  const vectors: number[][] = [];
  for (let m = 0; m < distributions.length; m++) {
    const dist = distributions[m]!;
    const distKeys = Object.keys(dist);
    if (distKeys.length !== keys.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Distribution ${m} has ${distKeys.length} keys, expected ${keys.length}.`,
      );
    }
    const vec = new Array<number>(keys.length);
    for (let i = 0; i < keys.length; i++) {
      const key = keys[i]!;
      if (!Object.hasOwn(dist, key)) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Distribution ${m} is missing option key "${key}".`,
        );
      }
      const v = dist[key]!;
      if (!Number.isFinite(v) || v < 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid probability ${v} for key "${key}" in distribution ${m}.`,
        );
      }
      vec[i] = v;
    }
    vectors.push(vec);
  }

  const rCount = vectors.length;
  const meanLog = new Array<number>(keys.length).fill(0);
  for (let m = 0; m < rCount; m++) {
    const vec = vectors[m]!;
    for (let i = 0; i < keys.length; i++) {
      meanLog[i] = meanLog[i]! + Math.log(Math.max(eps, vec[i]!));
    }
  }
  let maxLog = -Infinity;
  for (let i = 0; i < keys.length; i++) {
    meanLog[i] = meanLog[i]! / rCount;
    if (meanLog[i]! > maxLog) {
      maxLog = meanLog[i]!;
    }
  }

  const weights = new Array<number>(keys.length);
  let weightSum = 0;
  for (let i = 0; i < keys.length; i++) {
    const w = Math.exp(meanLog[i]! - maxLog);
    weights[i] = w;
    weightSum += w;
  }

  const probabilities: Record<string, number> = {};
  for (let i = 0; i < keys.length; i++) {
    probabilities[keys[i]!] = weights[i]! / weightSum;
  }

  const tvdStats = computePairwiseTvdStats(vectors);
  return {
    probabilities,
    meanPairwiseTvd: tvdStats.meanPairwiseTvd,
    maxPairwiseTvd: tvdStats.maxPairwiseTvd,
    permutationCount: rCount,
  };
}
