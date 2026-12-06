import { fitTemperatureScalar, softmax } from './calibration.ts';
import { verifyModelProvenance } from './provenance.ts';
import {
  computeCanonicalSha256,
  DecisionValidationError,
  type QuestionSpec,
} from './schema.ts';

const FORBIDDEN_STAGE0_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

export type Stage0EmbedderMode = 'in_process' | 'local_sidecar' | 'context_embedding';

export interface Stage0Embedder {
  readonly modelId?: string;
  readonly mode: Stage0EmbedderMode;
  embed(text: string, options?: { readonly signal?: AbortSignal }): Promise<readonly number[] | Float32Array>;
}

export interface Stage0TrainingSample {
  readonly vector: readonly number[] | Float32Array;
  readonly optionKey: string;
}

export interface FitStage0PreRouterOptions {
  readonly questionId: string;
  readonly optionKeys: readonly string[];
  readonly samples: readonly Stage0TrainingSample[];
  readonly embedderModelId?: string;
  readonly dimension?: number;
  readonly l2Lambda?: number;
  readonly learningRate?: number;
  readonly maxEpochs?: number;
  readonly minConfidence?: number;
}

export interface Stage0PreRouterArtifact {
  readonly schemaVersion: 1;
  readonly embedderModelId: string;
  readonly dimension: number;
  readonly questionId: string;
  readonly optionKeys: readonly string[];
  readonly weights: readonly (readonly number[])[];
  readonly bias: readonly number[];
  readonly temperature: number;
  readonly minConfidence: number;
  readonly sampleCount: number;
  readonly artifactSha256: string;
}

export interface Stage0PreRouterConfig {
  readonly artifact: Stage0PreRouterArtifact;
  readonly embedder?: Stage0Embedder;
  readonly enabledQuestionIds?: readonly string[];
  readonly blockedQuestionIds?: readonly string[];
  readonly minConfidence?: number;
}

export interface Stage0EvaluationResult {
  readonly probabilities: readonly number[];
  readonly probabilitiesByOption: Readonly<Record<string, number>>;
  readonly topOption: string;
  readonly confidence: number;
  readonly logits: readonly number[];
}

const GUARD_QUESTION_ID_PATTERN =
  /(?:prompt_injection|unmasked_pii|contains_pii|pii|policy_violation|unsafe|jailbreak|injection|exfiltration|malicious|forbidden|blocked|tamper)/i;
const STANDARD_RISK_TIERS = new Set(['low', 'medium', 'high', 'critical']);

/**
 * Enforces Stage-0 structural guardrails: `noul` binary safety questions and all
 * guard/risk questions are strictly blocked from Stage-0 short-circuiting.
 */
export function isStage0BlockedQuestion(
  questionId: string,
  spec: QuestionSpec,
  extraBlockedIds?: readonly string[],
): boolean {
  if (spec.type === 'noul') {
    return true;
  }
  if (extraBlockedIds !== undefined && extraBlockedIds.includes(questionId)) {
    return true;
  }
  if (GUARD_QUESTION_ID_PATTERN.test(questionId) || /risk/i.test(questionId)) {
    return true;
  }
  if (spec.type === 'choice') {
    const keys = Object.keys(spec.options);
    if (keys.length > 0 && keys.every((k) => STANDARD_RISK_TIERS.has(k))) {
      return true;
    }
  }
  return false;
}

function l2NormalizeVector(raw: readonly number[] | Float32Array, dim: number, label: string): Float64Array {
  if (raw.length !== dim) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `${label} vector dimension (${raw.length}) does not match Stage-0 dimension (${dim}).`,
    );
  }
  const out = new Float64Array(dim);
  let normSq = 0;
  for (let d = 0; d < dim; d++) {
    const v = raw[d]!;
    if (!Number.isFinite(v)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Non-finite entry in ${label} at index ${d}.`,
      );
    }
    normSq += v * v;
    out[d] = v;
  }
  if (normSq > 0) {
    const invNorm = 1 / Math.sqrt(normSq);
    for (let d = 0; d < dim; d++) {
      out[d] = out[d]! * invNorm;
    }
  }
  return out;
}

function trainLinearClassifier(
  trainXs: readonly Float64Array[],
  trainYs: readonly number[],
  k: number,
  dimension: number,
  l2Lambda: number,
  lr: number,
  maxEpochs: number,
): { readonly weights: number[][]; readonly bias: number[] } {
  const weights: number[][] = Array.from({ length: k }, () => new Array<number>(dimension).fill(0));
  const bias: number[] = new Array<number>(k).fill(0);
  const mW: number[][] = Array.from({ length: k }, () => new Array<number>(dimension).fill(0));
  const vW: number[][] = Array.from({ length: k }, () => new Array<number>(dimension).fill(0));
  const mB = new Array<number>(k).fill(0);
  const vB = new Array<number>(k).fill(0);
  const gradW: number[][] = Array.from({ length: k }, () => new Array<number>(dimension).fill(0));
  const gradB = new Array<number>(k).fill(0);
  const z = new Array<number>(k).fill(0);
  const n = trainXs.length;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;

  for (let epoch = 1; epoch <= maxEpochs; epoch++) {
    for (let c = 0; c < k; c++) {
      gradB[c] = 0;
      gradW[c]!.fill(0);
    }
    for (let i = 0; i < n; i++) {
      const x = trainXs[i]!;
      const y = trainYs[i]!;
      for (let c = 0; c < k; c++) {
        let dot = bias[c]!;
        const wRow = weights[c]!;
        for (let d = 0; d < dimension; d++) {
          dot += wRow[d]! * x[d]!;
        }
        z[c] = dot;
      }
      const p = softmax(z);
      for (let c = 0; c < k; c++) {
        const diff = p[c]! - (c === y ? 1 : 0);
        gradB[c] = gradB[c]! + diff;
        const gRow = gradW[c]!;
        for (let d = 0; d < dimension; d++) {
          gRow[d] = gRow[d]! + diff * x[d]!;
        }
      }
    }

    const bc1 = 1 - beta1 ** epoch;
    const bc2 = 1 - beta2 ** epoch;
    for (let c = 0; c < k; c++) {
      const gb = gradB[c]! / n;
      mB[c] = beta1 * mB[c]! + (1 - beta1) * gb;
      vB[c] = beta2 * vB[c]! + (1 - beta2) * gb * gb;
      bias[c] = bias[c]! - (lr * (mB[c]! / bc1)) / (Math.sqrt(vB[c]! / bc2) + eps);

      for (let d = 0; d < dimension; d++) {
        const gw = gradW[c]![d]! / n + 2 * l2Lambda * weights[c]![d]!;
        mW[c]![d] = beta1 * mW[c]![d]! + (1 - beta1) * gw;
        vW[c]![d] = beta2 * vW[c]![d]! + (1 - beta2) * gw * gw;
        weights[c]![d] =
          weights[c]![d]! -
          (lr * (mW[c]![d]! / bc1)) / (Math.sqrt(vW[c]![d]! / bc2) + eps);
      }
    }
  }

  return { weights, bias };
}

function scoreLinearLogits(
  x: Float64Array,
  weights: readonly (readonly number[])[],
  bias: readonly number[],
  k: number,
  dimension: number,
): number[] {
  const out = new Array<number>(k);
  for (let c = 0; c < k; c++) {
    let dot = bias[c]!;
    const wRow = weights[c]!;
    for (let d = 0; d < dimension; d++) {
      dot += wRow[d]! * x[d]!;
    }
    out[c] = dot;
  }
  return out;
}

/**
 * Fits a calibrated L2-regularized 128D multinomial logistic Stage-0 pre-router
 * (default `google/embeddinggemma-2`) with 5-fold stratified OOF scalar temperature
 * calibration (`minTemperature = 1.0`) so probabilities remain genuinely calibrated.
 */
export function fitStage0PreRouter(options: FitStage0PreRouterOptions): Stage0PreRouterArtifact {
  const dimension = options.dimension ?? 128;
  const embedderModelId = options.embedderModelId ?? 'google/embeddinggemma-2';
  const l2Lambda = options.l2Lambda ?? 1e-2;
  const lr = options.learningRate ?? 0.15;
  const maxEpochs = options.maxEpochs ?? 250;
  const minConfidence = options.minConfidence ?? 0.90;

  if (typeof options.questionId !== 'string' || options.questionId.trim().length === 0) {
    throw new DecisionValidationError('ERR_INVALID_QUESTION_ID', 'Stage-0 questionId must be non-empty.');
  }
  if (dimension !== 128) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Stage-0 pre-router dimension must be 128 (got ${String(dimension)}).`,
    );
  }
  if (!Number.isFinite(minConfidence) || minConfidence <= 0 || minConfidence > 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Stage-0 minConfidence must be in (0, 1] (got ${String(minConfidence)}).`,
    );
  }
  if (!Number.isFinite(l2Lambda) || l2Lambda < 0 || !Number.isFinite(lr) || lr <= 0 || !Number.isInteger(maxEpochs) || maxEpochs < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'Invalid Stage-0 training hyperparameters.');
  }

  // Enforce Gate J / non-PRC provenance on the Stage-0 embedder ID.
  verifyModelProvenance({ modelId: embedderModelId }, { throwOnReject: true });

  const optionKeys = options.optionKeys;
  const k = optionKeys.length;
  if (k < 2) {
    throw new DecisionValidationError('ERR_INVALID_OPTIONS_COUNT', 'Stage-0 pre-router requires >= 2 optionKeys.');
  }
  const keyToIdx = new Map<string, number>();
  for (let i = 0; i < k; i++) {
    const key = optionKeys[i]!;
    if (
      FORBIDDEN_STAGE0_KEYS.has(key) ||
      key.trim().length === 0 ||
      keyToIdx.has(key)
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Duplicate, empty, or forbidden Stage-0 optionKey "${key}".`,
      );
    }
    keyToIdx.set(key, i);
  }

  const samples = options.samples;
  if (samples.length < k * 4) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Stage-0 pre-router requires at least ${k * 4} samples (got ${samples.length}).`,
    );
  }

  const xs: Float64Array[] = new Array(samples.length);
  const ys: number[] = new Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const s = samples[i]!;
    const idx = keyToIdx.get(s.optionKey);
    if (idx === undefined) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Stage-0 sample ${i} optionKey "${s.optionKey}" not found in optionKeys.`,
      );
    }
    xs[i] = l2NormalizeVector(s.vector, dimension, `Stage-0 sample ${i}`);
    ys[i] = idx;
  }

  const n = xs.length;
  const numFolds = Math.min(5, n);
  const foldOf = new Array<number>(n).fill(0);
  const byClass = new Map<number, number[]>();
  for (let i = 0; i < n; i++) {
    const list = byClass.get(ys[i]!) ?? [];
    list.push(i);
    byClass.set(ys[i]!, list);
  }
  let assignCursor = 0;
  for (const cls of Array.from(byClass.keys()).sort((a, b) => a - b)) {
    for (const idx of byClass.get(cls)!) {
      foldOf[idx] = assignCursor % numFolds;
      assignCursor += 1;
    }
  }

  const oofLogits: number[][] = new Array(n);
  for (let fold = 0; fold < numFolds; fold++) {
    const trainXs: Float64Array[] = [];
    const trainYs: number[] = [];
    const valIndices: number[] = [];
    for (let i = 0; i < n; i++) {
      if (foldOf[i] === fold) {
        valIndices.push(i);
      } else {
        trainXs.push(xs[i]!);
        trainYs.push(ys[i]!);
      }
    }
    const foldModel = trainLinearClassifier(trainXs, trainYs, k, dimension, l2Lambda, lr, maxEpochs);
    for (const idx of valIndices) {
      oofLogits[idx] = scoreLinearLogits(xs[idx]!, foldModel.weights, foldModel.bias, k, dimension);
    }
  }

  const temperature = fitTemperatureScalar(oofLogits, ys, 1e-3, 1.0);
  const { weights, bias } = trainLinearClassifier(xs, ys, k, dimension, l2Lambda, lr, maxEpochs);

  const payload = {
    schemaVersion: 1 as const,
    embedderModelId,
    dimension,
    questionId: options.questionId,
    optionKeys: optionKeys.slice(),
    weights,
    bias,
    temperature,
    minConfidence,
    sampleCount: n,
  };

  return {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
}

/**
 * Parses and verifies SHA-256 integrity of a Stage0PreRouterArtifact.
 */
export function parseStage0PreRouterArtifact(raw: unknown): Stage0PreRouterArtifact {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Stage0PreRouterArtifact must be an object.');
  }
  const rec = raw as Record<string, unknown>;
  if (
    rec.schemaVersion !== 1 ||
    typeof rec.embedderModelId !== 'string' ||
    rec.dimension !== 128 ||
    typeof rec.questionId !== 'string' ||
    rec.questionId.trim().length === 0 ||
    !Array.isArray(rec.optionKeys) ||
    !Array.isArray(rec.weights) ||
    !Array.isArray(rec.bias) ||
    typeof rec.temperature !== 'number' ||
    !Number.isFinite(rec.temperature) ||
    rec.temperature <= 0 ||
    typeof rec.minConfidence !== 'number' ||
    !Number.isFinite(rec.minConfidence) ||
    rec.minConfidence <= 0 ||
    rec.minConfidence > 1 ||
    typeof rec.sampleCount !== 'number' ||
    !Number.isInteger(rec.sampleCount) ||
    rec.sampleCount < 1 ||
    typeof rec.artifactSha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(rec.artifactSha256)
  ) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Invalid Stage0PreRouterArtifact fields.');
  }
  verifyModelProvenance({ modelId: rec.embedderModelId }, { throwOnReject: true });
  const k = rec.optionKeys.length;
  if (k < 2 || rec.weights.length !== k || rec.bias.length !== k) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Stage0PreRouterArtifact weight/bias shape mismatch.');
  }
  const seenOptionKeys = new Set<string>();
  for (let c = 0; c < k; c++) {
    const key = rec.optionKeys[c];
    if (
      typeof key !== 'string' ||
      FORBIDDEN_STAGE0_KEYS.has(key) ||
      key.trim().length === 0 ||
      seenOptionKeys.has(key)
    ) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid Stage0PreRouterArtifact optionKeys[${c}].`);
    }
    seenOptionKeys.add(key);
    const b = rec.bias[c];
    if (typeof b !== 'number' || !Number.isFinite(b)) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid Stage0PreRouterArtifact bias[${c}].`);
    }
    const row = rec.weights[c];
    if (!Array.isArray(row) || row.length !== rec.dimension) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Stage0PreRouterArtifact weights[${c}] must be length ${rec.dimension}.`,
      );
    }
    for (let d = 0; d < rec.dimension; d++) {
      const w = row[d];
      if (typeof w !== 'number' || !Number.isFinite(w)) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid Stage0PreRouterArtifact weights[${c}][${d}].`,
        );
      }
    }
  }
  const { artifactSha256, ...rest } = rec;
  const expectedSha = computeCanonicalSha256(rest);
  if (expectedSha !== artifactSha256) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Stage0PreRouterArtifact SHA-256 verification failed.');
  }
  return raw as Stage0PreRouterArtifact;
}

/**
 * Evaluates a 128D embedding against a calibrated Stage0PreRouterArtifact.
 */
export function evaluateStage0PreRouter(
  artifact: Stage0PreRouterArtifact,
  vector: readonly number[] | Float32Array,
): Stage0EvaluationResult {
  const x = l2NormalizeVector(vector, artifact.dimension, 'Stage-0 query');
  const k = artifact.optionKeys.length;
  const logits = new Array<number>(k);
  const scaled = new Array<number>(k);
  for (let c = 0; c < k; c++) {
    const wRow = artifact.weights[c]!;
    let dot = artifact.bias[c]!;
    for (let d = 0; d < artifact.dimension; d++) {
      dot += wRow[d]! * x[d]!;
    }
    logits[c] = dot;
    scaled[c] = dot / artifact.temperature;
  }
  const probabilities = softmax(scaled);
  let topIdx = 0;
  let maxConf = probabilities[0]!;
  for (let c = 1; c < probabilities.length; c++) {
    if (probabilities[c]! > maxConf) {
      maxConf = probabilities[c]!;
      topIdx = c;
    }
  }
  const probabilitiesByOption = Object.create(null) as Record<string, number>;
  for (let c = 0; c < k; c++) {
    const optKey = artifact.optionKeys[c]!;
    if (FORBIDDEN_STAGE0_KEYS.has(optKey)) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Forbidden Stage-0 option key "${optKey}".`,
      );
    }
    probabilitiesByOption[optKey] = probabilities[c]!;
  }
  return {
    probabilities,
    probabilitiesByOption,
    topOption: artifact.optionKeys[topIdx]!,
    confidence: maxConf,
    logits,
  };
}
