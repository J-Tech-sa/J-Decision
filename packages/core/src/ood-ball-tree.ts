import { computeCanonicalSha256, DecisionValidationError, type LanguageTag } from './schema.ts';

export type OodFeatureSource =
  | 'native_hidden_state'
  | 'external_embedder'
  | 'signed_ngram_jl_128d';

export type OodProjectionMode = 'pca_residual' | 'sparse_jl' | 'leading_slice';

export type OodBallTreeErrorCode =
  | 'ERR_OOD_FEATURE_SOURCE_MISMATCH'
  | 'ERR_OOD_DIMENSION_MISMATCH'
  | 'ERR_INVALID_OOD_ARTIFACT';

export class OodBallTreeError extends Error {
  readonly code: OodBallTreeErrorCode;
  readonly details?: Readonly<Record<string, unknown>>;

  constructor(
    code: OodBallTreeErrorCode,
    message: string,
    details?: Readonly<Record<string, unknown>>,
  ) {
    super(message);
    this.name = 'OodBallTreeError';
    this.code = code;
    if (details !== undefined) {
      this.details = details;
    }
  }
}

export interface OodLanguageSubIndex {
  readonly prototypeCount: number;
  readonly shrinkageBeta: number;
  readonly thresholdTau: number;
  readonly thresholdTauPerp?: number;
  readonly mean: readonly number[];
  readonly whiteningMatrix: readonly number[]; // row-major D x D
  readonly prototypes: readonly (readonly number[])[]; // whitened Float32 prototypes
  readonly pcaBasisF32Base64?: string; // row-major D x inputDimension IEEE-754 little-endian Float32
  readonly rawMeanF32Base64?: string; // length inputDimension IEEE-754 little-endian Float32
  readonly residualSigma?: number; // regularized RMS orthogonal residual scale (> 0)
}

export const DEFAULT_SPARSE_JL_SEED = 0x4a444543;

function mixHashU32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x7feb352d) >>> 0;
  h ^= h >>> 15;
  h = Math.imul(h, 0x846ca68b) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/**
 * Deterministic Kane-Nelson sparse Johnson-Lindenstrauss projection (`s = min(4, targetDim)`
 * Rademacher-signed distinct entries per column, scaled by `1 / sqrt(s)`).
 * Produces IEEE-754 float64 values identical bit-for-bit to `project_vector_sparse_jl` in Python.
 */
export function projectVectorSparseJl(
  vector: readonly number[] | Float32Array,
  targetDim: number,
  seed = DEFAULT_SPARSE_JL_SEED,
): number[] {
  if (!Number.isInteger(targetDim) || targetDim < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `targetDim must be an integer >= 1, got ${targetDim}.`);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `projectionSeed must be a uint32 integer, got ${seed}.`);
  }
  const nIn = vector.length;
  if (nIn < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'Input vector for sparse JL projection must be non-empty.');
  }
  for (let j = 0; j < nIn; j++) {
    if (!Number.isFinite(vector[j]!)) {
      throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', `Non-finite feature value at index ${j}.`);
    }
  }

  const s = Math.min(4, targetDim);
  const invSqrtS = 1 / Math.sqrt(s);
  const seedU32 = seed >>> 0;
  const out = new Float64Array(targetDim);
  const chosenRows = new Int32Array(s);

  for (let j = 0; j < nIn; j++) {
    const val = vector[j]!;
    if (val === 0) {
      continue;
    }
    const scaled = val * invSqrtS;
    const jMix = Math.imul((j + 1) >>> 0, 0x9e3779b1) >>> 0;

    for (let k = 0; k < s; k++) {
      let attempt = 0;
      let row = 0;
      let h = 0;
      while (true) {
        const kMix = Math.imul((k + 1 + attempt * 17) >>> 0, 0x85ebca6b) >>> 0;
        h = mixHashU32((seedU32 ^ jMix ^ kMix) >>> 0);
        row = h % targetDim;
        let duplicate = false;
        for (let p = 0; p < k; p++) {
          if (chosenRows[p] === row) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) {
          break;
        }
        attempt += 1;
      }
      chosenRows[k] = row;
      const signBit = (mixHashU32((h ^ 0xc2b2ae35) >>> 0) >>> 31) & 1;
      out[row] = out[row]! + (signBit === 0 ? scaled : -scaled);
    }
  }

  return Array.from(out);
}

/**
 * Returns the L2-normalized copy of a finite vector (`v / max(||v||_2, 1e-12)`).
 */
export function l2NormalizeVector(vector: readonly number[] | Float32Array): number[] {
  const nIn = vector.length;
  if (nIn < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'Input vector for L2 normalization must be non-empty.');
  }
  let normSq = 0;
  for (let i = 0; i < nIn; i++) {
    const val = vector[i]!;
    if (!Number.isFinite(val)) {
      throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', `Non-finite feature value at index ${i}.`);
    }
    normSq += val * val;
  }
  const invNorm = 1 / Math.max(Math.sqrt(normSq), 1e-12);
  const out = new Array<number>(nIn);
  for (let i = 0; i < nIn; i++) {
    out[i] = vector[i]! * invNorm;
  }
  return out;
}

function projectOodInputVector(
  vector: readonly number[] | Float32Array,
  targetDim: number | undefined,
  projectionMode: OodProjectionMode,
  projectionSeed: number,
  l2NormalizeInput: boolean,
): readonly number[] | Float32Array {
  let working: readonly number[] | Float32Array = l2NormalizeInput ? l2NormalizeVector(vector) : vector;
  if (targetDim !== undefined) {
    if (projectionMode === 'leading_slice') {
      if (targetDim > working.length) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `projectionDim (${targetDim}) exceeds vector dimension (${working.length}) for leading_slice mode.`,
        );
      }
      const sliced = Array.from({ length: targetDim }, (_, i) => working[i]!);
      working = l2NormalizeInput ? l2NormalizeVector(sliced) : sliced;
    } else {
      working = projectVectorSparseJl(working, targetDim, projectionSeed);
    }
  }
  return working;
}

export interface FitWhitenedOodIndexInput {
  readonly vectors: readonly (readonly number[] | Float32Array)[];
  readonly featureSource: OodFeatureSource;
  readonly languages?: readonly LanguageTag[];
  readonly strataKeys?: readonly string[];
  readonly duplicateKeys?: readonly string[];
  readonly minLanguageSamples?: number;
  readonly thresholdCalibrationFolds?: number;
  readonly delta?: number;
  readonly softeningScaleS?: number;
  readonly minEigenRatio?: number;
  readonly projectionDim?: number;
  readonly projectionSeed?: number;
  readonly l2NormalizeInput?: boolean;
  readonly projectionMode?: OodProjectionMode;
  readonly cvGroupDuplicates?: boolean;
}

export interface OodTrapSphere {
  readonly id: string;
  readonly center: readonly number[];
  readonly radius: number;
  readonly language?: LanguageTag | 'global';
  readonly reason?: string;
  readonly createdAtIso?: string;
}

export interface TrapSphereCandidate {
  readonly id: string;
  readonly vector: readonly number[] | Float32Array;
  readonly language?: LanguageTag;
  readonly reason?: string;
  readonly createdAtIso?: string;
}

export interface FitOodTrapSpheresInput {
  readonly oodIndex: WhitenedMahalanobisBallTree | OodIndexArtifact;
  readonly errorVectorsWhitened: readonly TrapSphereCandidate[];
  readonly benignVectorsWhitened?: readonly (readonly number[] | Float32Array)[];
  readonly minBenignSamples?: number;
  readonly maxBenignRadiusFraction?: number;
  readonly maxTauFraction?: number;
  readonly minRadius?: number;
}

export interface FitOodTrapSpheresResult {
  readonly trapSpheres: readonly OodTrapSphere[];
  readonly skippedTrapIds: readonly string[];
  readonly benignCountUsed: number;
}

export interface OodDiagnostics {
  readonly warnings: readonly string[];
}

export interface OodIndexArtifact {
  readonly schemaVersion: 1;
  readonly featureSource: OodFeatureSource;
  readonly dimension: number;
  readonly inputDimension?: number;
  readonly projectionSeed?: number;
  readonly projectionMode?: OodProjectionMode;
  readonly l2NormalizeInput?: boolean;
  readonly prototypeCount: number;
  readonly delta: number;
  readonly softeningScaleS: number;
  readonly minEigenRatio: number;
  readonly shrinkageBeta: number;
  readonly thresholdTau: number;
  readonly thresholdTauPerp?: number;
  readonly mean: readonly number[];
  readonly whiteningMatrix: readonly number[]; // row-major D x D
  readonly prototypes: readonly (readonly number[])[]; // whitened Float32 prototypes
  readonly pcaBasisF32Base64?: string;
  readonly rawMeanF32Base64?: string;
  readonly residualSigma?: number;
  readonly minLanguageSamples?: number;
  readonly thresholdCalibrationFolds?: number;
  readonly languageSubIndices?: Readonly<Partial<Record<LanguageTag, OodLanguageSubIndex>>>;
  readonly trapSpheres?: readonly OodTrapSphere[];
  readonly diagnostics?: OodDiagnostics;
  readonly artifactSha256: string;
}

export interface OodQueryResult {
  readonly distance: number;
  readonly thresholdTau: number;
  readonly isOod: boolean;
  readonly gamma: number;
  readonly featureSource: OodFeatureSource;
  readonly nearestPrototypeIndex: number;
  readonly languageUsed?: LanguageTag | 'global';
  readonly trapSphereTriggered?: boolean;
  readonly trapSphereId?: string;
  readonly trapSphereDistance?: number;
  readonly trapSphereRadius?: number;
}

const ARABIC_DIACRITICS_AND_TATWEEL_REGEX = /[\u064B-\u065F\u0670\u0640]/g;

const OOD_HEADER_PREFIX_REGEX =
  /^(?:\s*(?:\[(?:CAL|TEST|OOD|DEV|EVAL|CASE|TICKET|DOC)[^\]]*\]|(?:Verified KB Context|Astrophysics Homework|System|Context|Document|Domain|Category|Ticket|Case|Tenant|Source|Channel|Header|سياق|المجال|النظام|تذكرة|مستند|الفئة|المصدر)\s*[:：]))+\s*/i;

/**
 * Strips repeated leading boilerplate/domain headers line-by-line (while preserving substantive content)
 * and collapses whitespace after Unicode NFC normalization for OOD feature invariance.
 */
export function normalizeTextForOod(text: string): string {
  const nfc = text.normalize('NFC');
  const lines = nfc.replace(/\r\n?/g, '\n').split('\n');
  const cleanedLines: string[] = [];
  for (let i = 0; i < lines.length; i++) {
    let line = lines[i]!;
    while (true) {
      const next = line.replace(OOD_HEADER_PREFIX_REGEX, '');
      if (next === line) {
        break;
      }
      line = next;
    }
    const trimmedLine = line.trim();
    if (trimmedLine.length > 0) {
      cleanedLines.push(trimmedLine);
    }
  }
  const normalized = cleanedLines.join(' ').replace(/\s+/g, ' ').trim();
  if (normalized.length === 0) {
    return nfc.replace(/\s+/g, ' ').trim();
  }
  return normalized;
}

/**
 * Normalizes Arabic and Latin text for deterministic n-gram JL sketching:
 * Unicode NFC, strips Arabic diacritics & tatweel, normalizes Alef/Ya/Ta Marbuta, lowercases Latin.
 */
export function normalizeArabicForSketch(text: string): string {
  return text
    .normalize('NFC')
    .replace(ARABIC_DIACRITICS_AND_TATWEEL_REGEX, '')
    .replace(/[أإآ]/g, 'ا')
    .replace(/ى/g, 'ي')
    .replace(/ة/g, 'ه')
    .toLowerCase();
}

function fnv1a32Mix(str: string, initialSeed: number): number {
  let hash = initialSeed >>> 0;
  for (let i = 0; i < str.length; i++) {
    const code = str.charCodeAt(i);
    hash ^= code & 0xff;
    hash = Math.imul(hash, 0x01000193);
    if (code > 0xff) {
      hash ^= (code >>> 8) & 0xff;
      hash = Math.imul(hash, 0x01000193);
    }
  }
  // Murmur3 fmix32 finalizer for full 32-bit avalanche across low bits
  hash ^= hash >>> 16;
  hash = Math.imul(hash, 0x85ebca6b);
  hash ^= hash >>> 13;
  hash = Math.imul(hash, 0xc2b2ae35);
  hash ^= hash >>> 16;
  return hash >>> 0;
}

/**
 * Computes an L2-normalized 128D signed FNV-1a feature-hashed sketch over char 3..5-grams and word unigrams.
 */
export function computeSignedNgramSketch128d(text: string): Float32Array {
  const vec = new Float32Array(128);
  const normalized = normalizeArabicForSketch(normalizeTextForOod(text)).replace(/\s+/g, ' ').trim();
  if (normalized.length === 0) {
    return vec;
  }

  const addFeature = (feature: string, weight: number): void => {
    const h1 = fnv1a32Mix(feature, 0x811c9dc5);
    const h2 = fnv1a32Mix(feature, 0x9e3779b9);
    const idx = h1 & 127;
    const sign = (h2 & 1) === 0 ? 1 : -1;
    vec[idx] = vec[idx]! + sign * weight;
  };

  // Word unigrams
  const words = normalized.split(/[^\p{L}\p{N}]+/u);
  for (const w of words) {
    if (w.length > 0) {
      addFeature(`w:${w}`, 1.0);
    }
  }

  // Character 3, 4, 5-grams over padded normalized string
  const padded = ` ${normalized} `;
  for (const n of [3, 4, 5] as const) {
    if (padded.length >= n) {
      const w = 1 / Math.sqrt(n);
      for (let i = 0; i <= padded.length - n; i++) {
        addFeature(`c${n}:${padded.slice(i, i + n)}`, w);
      }
    }
  }

  let normSq = 0;
  for (let i = 0; i < 128; i++) {
    const v = vec[i]!;
    normSq += v * v;
  }
  if (normSq > 0) {
    const invNorm = 1 / Math.sqrt(normSq);
    for (let i = 0; i < 128; i++) {
      vec[i] = vec[i]! * invNorm;
    }
  }

  return vec;
}

/**
 * 32-float unrolled squared Euclidean distance between equal-length Float32Arrays.
 */
export function euclideanDistanceSqUnrolled32(a: Float32Array, b: Float32Array): number {
  const len = a.length;
  let sum = 0;
  let i = 0;

  for (; i + 31 < len; i += 32) {
    const d0 = a[i]! - b[i]!;
    const d1 = a[i + 1]! - b[i + 1]!;
    const d2 = a[i + 2]! - b[i + 2]!;
    const d3 = a[i + 3]! - b[i + 3]!;
    const d4 = a[i + 4]! - b[i + 4]!;
    const d5 = a[i + 5]! - b[i + 5]!;
    const d6 = a[i + 6]! - b[i + 6]!;
    const d7 = a[i + 7]! - b[i + 7]!;
    const d8 = a[i + 8]! - b[i + 8]!;
    const d9 = a[i + 9]! - b[i + 9]!;
    const d10 = a[i + 10]! - b[i + 10]!;
    const d11 = a[i + 11]! - b[i + 11]!;
    const d12 = a[i + 12]! - b[i + 12]!;
    const d13 = a[i + 13]! - b[i + 13]!;
    const d14 = a[i + 14]! - b[i + 14]!;
    const d15 = a[i + 15]! - b[i + 15]!;
    const d16 = a[i + 16]! - b[i + 16]!;
    const d17 = a[i + 17]! - b[i + 17]!;
    const d18 = a[i + 18]! - b[i + 18]!;
    const d19 = a[i + 19]! - b[i + 19]!;
    const d20 = a[i + 20]! - b[i + 20]!;
    const d21 = a[i + 21]! - b[i + 21]!;
    const d22 = a[i + 22]! - b[i + 22]!;
    const d23 = a[i + 23]! - b[i + 23]!;
    const d24 = a[i + 24]! - b[i + 24]!;
    const d25 = a[i + 25]! - b[i + 25]!;
    const d26 = a[i + 26]! - b[i + 26]!;
    const d27 = a[i + 27]! - b[i + 27]!;
    const d28 = a[i + 28]! - b[i + 28]!;
    const d29 = a[i + 29]! - b[i + 29]!;
    const d30 = a[i + 30]! - b[i + 30]!;
    const d31 = a[i + 31]! - b[i + 31]!;

    sum +=
      d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 +
      d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7 +
      d8 * d8 + d9 * d9 + d10 * d10 + d11 * d11 +
      d12 * d12 + d13 * d13 + d14 * d14 + d15 * d15 +
      d16 * d16 + d17 * d17 + d18 * d18 + d19 * d19 +
      d20 * d20 + d21 * d21 + d22 * d22 + d23 * d23 +
      d24 * d24 + d25 * d25 + d26 * d26 + d27 * d27 +
      d28 * d28 + d29 * d29 + d30 * d30 + d31 * d31;
  }

  for (; i < len; i++) {
    const d = a[i]! - b[i]!;
    sum += d * d;
  }
  return sum;
}

function vectorNorm(v: Float32Array): number {
  let sum = 0;
  for (let i = 0; i < v.length; i++) {
    const x = v[i]!;
    sum += x * x;
  }
  return Math.sqrt(sum);
}

/**
 * Cyclic Jacobi eigendecomposition for D x D symmetric positive semi-definite matrix A.
 * Returns eigenvalues and column-major-by-eigenvector Q (Q[row * D + eigIdx]).
 */
function cyclicJacobiEigen(
  matrix: Float64Array,
  dim: number,
  maxSweeps = 100,
): { readonly eigenvalues: Float64Array; readonly eigenvectors: Float64Array } {
  const a = new Float64Array(matrix);
  const q = new Float64Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    q[i * dim + i] = 1;
  }

  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let maxOff = 0;
    let maxDiag = 0;
    for (let i = 0; i < dim; i++) {
      const diag = Math.abs(a[i * dim + i]!);
      if (diag > maxDiag) {
        maxDiag = diag;
      }
      for (let j = i + 1; j < dim; j++) {
        const off = Math.abs(a[i * dim + j]!);
        if (off > maxOff) {
          maxOff = off;
        }
      }
    }
    if (maxOff <= 1e-12 * Math.max(1, maxDiag)) {
      break;
    }

    const sweepThresh = sweep < 4 ? (0.2 * maxOff) / (dim * dim) : 0;

    for (let p = 0; p < dim - 1; p++) {
      for (let col = p + 1; col < dim; col++) {
        const apq = a[p * dim + col]!;
        if (Math.abs(apq) <= 1e-15 || Math.abs(apq) < sweepThresh) {
          continue;
        }
        const app = a[p * dim + p]!;
        const aqq = a[col * dim + col]!;
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        a[p * dim + p] = app - t * apq;
        a[col * dim + col] = aqq + t * apq;
        a[p * dim + col] = 0;
        a[col * dim + p] = 0;

        for (let r = 0; r < dim; r++) {
          if (r !== p && r !== col) {
            const arp = a[r * dim + p]!;
            const arq = a[r * dim + col]!;
            const newArp = c * arp - s * arq;
            const newArq = s * arp + c * arq;
            a[r * dim + p] = newArp;
            a[p * dim + r] = newArp;
            a[r * dim + col] = newArq;
            a[col * dim + r] = newArq;
          }
          const qrp = q[r * dim + p]!;
          const qrq = q[r * dim + col]!;
          q[r * dim + p] = c * qrp - s * qrq;
          q[r * dim + col] = s * qrp + c * qrq;
        }
      }
    }
  }

  const eigenvalues = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    eigenvalues[i] = a[i * dim + i]!;
  }
  return { eigenvalues, eigenvectors: q };
}

interface BallLeafNode {
  readonly kind: 'leaf';
  readonly centroid: Float32Array;
  readonly centroidNorm: number;
  readonly radius: number;
  readonly indices: readonly number[];
}

interface BallInternalNode {
  readonly kind: 'internal';
  readonly centroid: Float32Array;
  readonly centroidNorm: number;
  readonly radius: number;
  readonly left: BallTreeNode;
  readonly right: BallTreeNode;
}

type BallTreeNode = BallLeafNode | BallInternalNode;

function computeCentroidAndRadius(
  prototypes: readonly Float32Array[],
  indices: readonly number[],
  dim: number,
): { readonly centroid: Float32Array; readonly centroidNorm: number; readonly radius: number } {
  const centroid = new Float32Array(dim);
  for (const idx of indices) {
    const p = prototypes[idx]!;
    for (let d = 0; d < dim; d++) {
      centroid[d] = centroid[d]! + p[d]!;
    }
  }
  const invCount = 1 / indices.length;
  for (let d = 0; d < dim; d++) {
    centroid[d] = centroid[d]! * invCount;
  }

  let maxSq = 0;
  for (const idx of indices) {
    const sq = euclideanDistanceSqUnrolled32(prototypes[idx]!, centroid);
    if (sq > maxSq) {
      maxSq = sq;
    }
  }

  return {
    centroid,
    centroidNorm: vectorNorm(centroid),
    radius: Math.sqrt(maxSq),
  };
}

function buildBallTree(
  prototypes: readonly Float32Array[],
  indices: readonly number[],
  dim: number,
  leafSize = 16,
): BallTreeNode {
  const { centroid, centroidNorm, radius } = computeCentroidAndRadius(prototypes, indices, dim);
  if (indices.length <= leafSize) {
    return {
      kind: 'leaf',
      centroid,
      centroidNorm,
      radius,
      indices: indices.slice(),
    };
  }

  // Omohundro farthest-pair pivot split
  let p1 = indices[0]!;
  let maxDistSq1 = -1;
  for (const idx of indices) {
    const sq = euclideanDistanceSqUnrolled32(prototypes[idx]!, centroid);
    if (sq > maxDistSq1) {
      maxDistSq1 = sq;
      p1 = idx;
    }
  }

  let p2 = indices[0]!;
  let maxDistSq2 = -1;
  const v1 = prototypes[p1]!;
  for (const idx of indices) {
    const sq = euclideanDistanceSqUnrolled32(prototypes[idx]!, v1);
    if (sq > maxDistSq2) {
      maxDistSq2 = sq;
      p2 = idx;
    }
  }

  if (p1 === p2 || maxDistSq2 <= 1e-18) {
    return {
      kind: 'leaf',
      centroid,
      centroidNorm,
      radius,
      indices: indices.slice(),
    };
  }

  const v2 = prototypes[p2]!;
  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of indices) {
    const vec = prototypes[idx]!;
    const d1 = euclideanDistanceSqUnrolled32(vec, v1);
    const d2 = euclideanDistanceSqUnrolled32(vec, v2);
    if (d1 <= d2) {
      leftIndices.push(idx);
    } else {
      rightIndices.push(idx);
    }
  }

  if (leftIndices.length === 0 || rightIndices.length === 0) {
    const mid = Math.floor(indices.length / 2);
    return {
      kind: 'internal',
      centroid,
      centroidNorm,
      radius,
      left: buildBallTree(prototypes, indices.slice(0, mid), dim, leafSize),
      right: buildBallTree(prototypes, indices.slice(mid), dim, leafSize),
    };
  }

  return {
    kind: 'internal',
    centroid,
    centroidNorm,
    radius,
    left: buildBallTree(prototypes, leftIndices, dim, leafSize),
    right: buildBallTree(prototypes, rightIndices, dim, leafSize),
  };
}

function validateOodFeatureSource(source: unknown): OodFeatureSource {
  if (
    source !== 'native_hidden_state' &&
    source !== 'external_embedder' &&
    source !== 'signed_ngram_jl_128d'
  ) {
    throw new OodBallTreeError(
      'ERR_OOD_FEATURE_SOURCE_MISMATCH',
      `Invalid OOD featureSource "${String(source)}".`,
      { featureSource: source },
    );
  }
  return source;
}

function roundTo5Decimals(val: number): number {
  const rounded = Math.trunc(val * 1e5 + (val >= 0 ? 0.5 : -0.5)) / 1e5;
  return rounded === 0 ? 0 : rounded;
}

function encodeFloat32Base64(values: Float32Array): string {
  const buf = Buffer.allocUnsafe(values.length * 4);
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  for (let i = 0; i < values.length; i++) {
    const v = values[i]!;
    view.setFloat32(i * 4, v === 0 ? 0 : v, true);
  }
  return buf.toString('base64');
}

function decodeFloat32Base64(b64: string, expectedLength: number, label: string): Float32Array {
  if (typeof b64 !== 'string' || b64.length === 0) {
    throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', `${label} must be a non-empty base64 string.`);
  }
  const buf = Buffer.from(b64, 'base64');
  if (buf.byteLength !== expectedLength * 4) {
    throw new OodBallTreeError(
      'ERR_INVALID_OOD_ARTIFACT',
      `${label} decoded byte length ${buf.byteLength} does not match expected ${expectedLength * 4}.`,
    );
  }
  const view = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const out = new Float32Array(expectedLength);
  for (let i = 0; i < expectedLength; i++) {
    const v = view.getFloat32(i * 4, true);
    if (!Number.isFinite(v)) {
      throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', `${label}[${i}] is non-finite.`);
    }
    out[i] = v === 0 ? 0 : v;
  }
  return out;
}

function orthonormalizeColumnsMgs(mat: Float64Array, rows: number, cols: number): void {
  for (let k = 0; k < cols; k++) {
    // Two-pass Modified Gram-Schmidt for full double-precision orthogonality
    for (let pass = 0; pass < 2; pass++) {
      for (let p = 0; p < k; p++) {
        let dot = 0;
        for (let d = 0; d < rows; d++) {
          dot += mat[d * cols + p]! * mat[d * cols + k]!;
        }
        for (let d = 0; d < rows; d++) {
          mat[d * cols + k] = mat[d * cols + k]! - dot * mat[d * cols + p]!;
        }
      }
    }
    let normSq = 0;
    for (let d = 0; d < rows; d++) {
      const v = mat[d * cols + k]!;
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    if (norm > 1e-12) {
      const inv = 1 / norm;
      for (let d = 0; d < rows; d++) {
        mat[d * cols + k] = mat[d * cols + k]! * inv;
      }
    } else {
      for (let d = 0; d < rows; d++) {
        mat[d * cols + k] = 0;
      }
    }
  }
}

interface PcaResidualFit {
  readonly rawMeanF32: Float32Array;
  readonly pcaBasisF32: Float32Array; // row-major targetDim x rawDim
  readonly projectedCoords: readonly Float64Array[];
  readonly residualSqNorms: Float64Array;
}

/**
 * Deterministic top-r PCA basis via 4-sweep seeded block power iteration + two-pass MGS +
 * cyclic Jacobi eigendecomposition, matching `fit_pca_residual_basis` in Python bit-for-bit.
 */
function fitPcaResidualBasis(
  rawVectors: readonly (readonly number[] | Float32Array)[],
  rawDim: number,
  targetDim: number,
  seed: number,
): PcaResidualFit {
  const n = rawVectors.length;
  const rawMean64 = new Float64Array(rawDim);
  for (let i = 0; i < n; i++) {
    const v = rawVectors[i]!;
    for (let d = 0; d < rawDim; d++) {
      rawMean64[d] = rawMean64[d]! + v[d]!;
    }
  }
  const rawMeanF32 = new Float32Array(rawDim);
  for (let d = 0; d < rawDim; d++) {
    const m = Math.fround(rawMean64[d]! / n);
    rawMeanF32[d] = m === 0 ? 0 : m;
  }

  const yMat = new Float64Array(n * rawDim);
  for (let i = 0; i < n; i++) {
    const v = rawVectors[i]!;
    const off = i * rawDim;
    for (let d = 0; d < rawDim; d++) {
      yMat[off + d] = v[d]! - rawMeanF32[d]!;
    }
  }

  const effectiveRank = Math.min(targetDim, rawDim, n);
  const q = Math.min(rawDim, n, effectiveRank + 8);
  const seedU32 = seed >>> 0;
  const invSqrtQ = 1 / Math.sqrt(q);

  let qMat = new Float64Array(rawDim * q);
  for (let d = 0; d < rawDim; d++) {
    const jMix = Math.imul((d + 1) >>> 0, 0x9e3779b1) >>> 0;
    const rowOff = d * q;
    for (let k = 0; k < q; k++) {
      const kMix = Math.imul((k + 1) >>> 0, 0x85ebca6b) >>> 0;
      const h = mixHashU32((seedU32 ^ jMix ^ kMix) >>> 0);
      const signBit = (h >>> 31) & 1;
      qMat[rowOff + k] = signBit === 0 ? invSqrtQ : -invSqrtQ;
    }
  }

  const bMat = new Float64Array(n * q);
  const zMat = new Float64Array(rawDim * q);
  for (let sweep = 0; sweep < 4; sweep++) {
    // B = Y * Q  (n x q)
    for (let i = 0; i < n; i++) {
      const yOff = i * rawDim;
      const bOff = i * q;
      for (let k = 0; k < q; k++) {
        let sum = 0;
        for (let d = 0; d < rawDim; d++) {
          sum += yMat[yOff + d]! * qMat[d * q + k]!;
        }
        bMat[bOff + k] = sum;
      }
    }
    // Z = Y^T * B  (rawDim x q)
    for (let d = 0; d < rawDim; d++) {
      const zOff = d * q;
      for (let k = 0; k < q; k++) {
        let sum = 0;
        for (let i = 0; i < n; i++) {
          sum += yMat[i * rawDim + d]! * bMat[i * q + k]!;
        }
        zMat[zOff + k] = sum;
      }
    }
    orthonormalizeColumnsMgs(zMat, rawDim, q);
    qMat.set(zMat);
  }

  // YQ = Y * Q  (n x q)
  for (let i = 0; i < n; i++) {
    const yOff = i * rawDim;
    const bOff = i * q;
    for (let k = 0; k < q; k++) {
      let sum = 0;
      for (let d = 0; d < rawDim; d++) {
        sum += yMat[yOff + d]! * qMat[d * q + k]!;
      }
      bMat[bOff + k] = sum;
    }
  }

  // C = (1/n) * (YQ)^T * (YQ)  (q x q symmetric)
  const coreCov = new Float64Array(q * q);
  for (let a = 0; a < q; a++) {
    for (let b = a; b < q; b++) {
      let sum = 0;
      for (let i = 0; i < n; i++) {
        sum += bMat[i * q + a]! * bMat[i * q + b]!;
      }
      const val = sum / n;
      coreCov[a * q + b] = val;
      coreCov[b * q + a] = val;
    }
  }

  const { eigenvalues, eigenvectors } = cyclicJacobiEigen(coreCov, q, 100);
  const order = Array.from({ length: q }, (_, i) => i).sort((a, b) => {
    const diff = eigenvalues[b]! - eigenvalues[a]!;
    if (diff !== 0) {
      return diff;
    }
    return a - b;
  });

  const pcaBasisF32 = new Float32Array(targetDim * rawDim);
  const uVec = new Float64Array(rawDim);
  const numRows = Math.min(targetDim, q);
  for (let row = 0; row < numRows; row++) {
    const eigIdx = order[row]!;
    if (eigenvalues[eigIdx]! <= 1e-15) {
      continue;
    }
    let normSq = 0;
    for (let d = 0; d < rawDim; d++) {
      let sum = 0;
      const qOff = d * q;
      for (let c = 0; c < q; c++) {
        sum += qMat[qOff + c]! * eigenvectors[c * q + eigIdx]!;
      }
      uVec[d] = sum;
      normSq += sum * sum;
    }
    const norm = Math.sqrt(normSq);
    if (norm <= 1e-12) {
      continue;
    }
    const invNorm = 1 / norm;
    let maxAbs = -1;
    let maxIdx = 0;
    for (let d = 0; d < rawDim; d++) {
      const scaled = uVec[d]! * invNorm;
      uVec[d] = scaled;
      const aVal = Math.abs(scaled);
      if (aVal > maxAbs) {
        maxAbs = aVal;
        maxIdx = d;
      }
    }
    const sign = uVec[maxIdx]! < 0 ? -1 : 1;
    const outOff = row * rawDim;
    for (let d = 0; d < rawDim; d++) {
      const f = Math.fround(sign * uVec[d]!);
      pcaBasisF32[outOff + d] = f === 0 ? 0 : f;
    }
  }

  const projectedCoords: Float64Array[] = new Array<Float64Array>(n);
  const residualSqNorms = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const yOff = i * rawDim;
    let yNormSq = 0;
    for (let d = 0; d < rawDim; d++) {
      const yv = yMat[yOff + d]!;
      yNormSq += yv * yv;
    }
    const coords = new Float64Array(targetDim);
    let cNormSq = 0;
    for (let r = 0; r < targetDim; r++) {
      let sum = 0;
      const bOff = r * rawDim;
      for (let d = 0; d < rawDim; d++) {
        sum += pcaBasisF32[bOff + d]! * yMat[yOff + d]!;
      }
      coords[r] = sum;
      cNormSq += sum * sum;
    }
    projectedCoords[i] = coords;
    residualSqNorms[i] = Math.max(0, yNormSq - cNormSq);
  }

  return {
    rawMeanF32,
    pcaBasisF32,
    projectedCoords,
    residualSqNorms,
  };
}

interface SubIndexRuntime {
  readonly prototypeCount: number;
  readonly shrinkageBeta: number;
  readonly thresholdTau: number;
  readonly thresholdTauPerp?: number;
  readonly mean: Float64Array;
  readonly whiteningMatrix: Float64Array;
  readonly prototypes: readonly Float32Array[];
  readonly root: BallTreeNode;
  readonly pcaBasis?: Float32Array;
  readonly rawMean?: Float32Array;
  readonly residualSigma?: number;
}

function searchBallTreeNearest(
  root: BallTreeNode,
  prototypes: readonly Float32Array[],
  z: Float32Array,
  excludeIndex: number,
): { readonly distance: number; readonly nearestIndex: number } {
  const zNorm = vectorNorm(z);
  let bestDistSq = Infinity;
  let bestDist = Infinity;
  let bestIdx = -1;

  const visit = (node: BallTreeNode): void => {
    // Pruning Rule 1: Reverse triangle inequality on norms: | ||z|| - ||c|| | - R >= bestDist
    if (Math.abs(zNorm - node.centroidNorm) - node.radius >= bestDist) {
      return;
    }
    // Pruning Rule 2: Direct metric ball bound: ||z - c|| - R >= bestDist
    const centerDist = Math.sqrt(euclideanDistanceSqUnrolled32(z, node.centroid));
    if (centerDist - node.radius >= bestDist) {
      return;
    }

    if (node.kind === 'leaf') {
      for (const idx of node.indices) {
        if (idx === excludeIndex) {
          continue;
        }
        const dSq = euclideanDistanceSqUnrolled32(z, prototypes[idx]!);
        if (dSq < bestDistSq) {
          bestDistSq = dSq;
          bestDist = Math.sqrt(dSq);
          bestIdx = idx;
        }
      }
      return;
    }

    const dLeftSq = euclideanDistanceSqUnrolled32(z, node.left.centroid);
    const dRightSq = euclideanDistanceSqUnrolled32(z, node.right.centroid);
    if (dLeftSq <= dRightSq) {
      visit(node.left);
      visit(node.right);
    } else {
      visit(node.right);
      visit(node.left);
    }
  };

  visit(root);
  return {
    distance: bestDist,
    nearestIndex: bestIdx,
  };
}

function buildSubIndexRuntime(
  sub: OodLanguageSubIndex,
  dimension: number,
  label: string,
  pcaResidualInputDim?: number,
): SubIndexRuntime {
  if (
    !Number.isInteger(sub.prototypeCount) ||
    sub.prototypeCount < 1 ||
    !Number.isFinite(sub.shrinkageBeta) ||
    !Number.isFinite(sub.thresholdTau) ||
    sub.thresholdTau <= 0 ||
    !Array.isArray(sub.mean) ||
    !Array.isArray(sub.whiteningMatrix) ||
    !Array.isArray(sub.prototypes) ||
    sub.mean.length !== dimension ||
    sub.whiteningMatrix.length !== dimension * dimension ||
    sub.prototypes.length !== sub.prototypeCount
  ) {
    throw new OodBallTreeError(
      'ERR_INVALID_OOD_ARTIFACT',
      `${label} has inconsistent dimensions or parameters.`,
    );
  }

  for (let i = 0; i < sub.mean.length; i++) {
    if (typeof sub.mean[i] !== 'number' || !Number.isFinite(sub.mean[i])) {
      throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', `${label} mean[${i}] is non-finite.`);
    }
  }
  for (let i = 0; i < sub.whiteningMatrix.length; i++) {
    if (typeof sub.whiteningMatrix[i] !== 'number' || !Number.isFinite(sub.whiteningMatrix[i])) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `${label} whiteningMatrix[${i}] is non-finite.`,
      );
    }
  }

  let pcaBasis: Float32Array | undefined;
  let rawMean: Float32Array | undefined;
  let residualSigma: number | undefined;
  if (pcaResidualInputDim !== undefined) {
    if (
      typeof sub.pcaBasisF32Base64 !== 'string' ||
      typeof sub.rawMeanF32Base64 !== 'string' ||
      typeof sub.residualSigma !== 'number' ||
      !Number.isFinite(sub.residualSigma) ||
      sub.residualSigma <= 0
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `${label} is missing valid pcaBasisF32Base64, rawMeanF32Base64, or residualSigma for pca_residual mode.`,
      );
    }
    pcaBasis = decodeFloat32Base64(
      sub.pcaBasisF32Base64,
      dimension * pcaResidualInputDim,
      `${label}.pcaBasisF32Base64`,
    );
    rawMean = decodeFloat32Base64(
      sub.rawMeanF32Base64,
      pcaResidualInputDim,
      `${label}.rawMeanF32Base64`,
    );
    residualSigma = sub.residualSigma;
  }

  let thresholdTauPerp: number | undefined;
  if (sub.thresholdTauPerp !== undefined) {
    if (
      typeof sub.thresholdTauPerp !== 'number' ||
      !Number.isFinite(sub.thresholdTauPerp) ||
      sub.thresholdTauPerp <= 0
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `${label} thresholdTauPerp (${String(sub.thresholdTauPerp)}) must be a finite number > 0.`,
      );
    }
    thresholdTauPerp = sub.thresholdTauPerp;
  }

  const prototypes = sub.prototypes.map((row, idx) => {
    if (!Array.isArray(row) || row.length !== dimension) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `${label} prototype ${idx} has dimension ${Array.isArray(row) ? row.length : 'invalid'}, expected ${dimension}.`,
      );
    }
    for (let d = 0; d < row.length; d++) {
      if (typeof row[d] !== 'number' || !Number.isFinite(row[d])) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          `${label} prototype[${idx}][${d}] is non-finite.`,
        );
      }
    }
    return Float32Array.from(row);
  });

  const allIndices = Array.from({ length: sub.prototypeCount }, (_, i) => i);
  return {
    prototypeCount: sub.prototypeCount,
    shrinkageBeta: sub.shrinkageBeta,
    thresholdTau: sub.thresholdTau,
    ...(thresholdTauPerp !== undefined ? { thresholdTauPerp } : {}),
    mean: Float64Array.from(sub.mean),
    whiteningMatrix: Float64Array.from(sub.whiteningMatrix),
    prototypes,
    root: buildBallTree(prototypes, allIndices, dimension),
    ...(pcaBasis !== undefined ? { pcaBasis } : {}),
    ...(rawMean !== undefined ? { rawMean } : {}),
    ...(residualSigma !== undefined ? { residualSigma } : {}),
  };
}

interface TrapSphereRuntime {
  readonly id: string;
  readonly center: Float32Array;
  readonly centerNorm: number;
  readonly radius: number;
  readonly language?: LanguageTag | 'global';
}

/**
 * Whitened Mahalanobis Ball-Tree for O(log N) in-distribution distance screening and epistemic discounting.
 */
export class WhitenedMahalanobisBallTree {
  readonly featureSource: OodFeatureSource;
  readonly dimension: number;
  readonly inputDimension?: number;
  readonly projectionSeed?: number;
  readonly projectionMode: OodProjectionMode;
  readonly l2NormalizeInput: boolean;
  readonly prototypeCount: number;
  readonly delta: number;
  readonly softeningScaleS: number;
  readonly minEigenRatio: number;
  readonly shrinkageBeta: number;
  readonly thresholdTau: number;
  readonly minLanguageSamples?: number;
  readonly trapSpheres: readonly OodTrapSphere[];
  readonly artifactSha256: string;

  private readonly globalRuntime: SubIndexRuntime;
  private readonly languageRuntimes = new Map<LanguageTag, SubIndexRuntime>();
  private readonly trapRuntimes: readonly TrapSphereRuntime[];
  private readonly rawArtifact: OodIndexArtifact;

  constructor(artifact: OodIndexArtifact) {
    this.featureSource = validateOodFeatureSource(artifact.featureSource);
    this.dimension = artifact.dimension;
    if (artifact.inputDimension !== undefined) {
      if (!Number.isInteger(artifact.inputDimension) || artifact.inputDimension < 1) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          `Invalid inputDimension (${String(artifact.inputDimension)}) in OodIndexArtifact.`,
        );
      }
      this.inputDimension = artifact.inputDimension;
    }
    if (artifact.projectionSeed !== undefined) {
      if (
        !Number.isInteger(artifact.projectionSeed) ||
        artifact.projectionSeed < 0 ||
        artifact.projectionSeed > 0xffffffff
      ) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          `Invalid projectionSeed (${String(artifact.projectionSeed)}) in OodIndexArtifact.`,
        );
      }
      this.projectionSeed = artifact.projectionSeed;
    }
    if (
      artifact.projectionMode !== undefined &&
      artifact.projectionMode !== 'pca_residual' &&
      artifact.projectionMode !== 'sparse_jl' &&
      artifact.projectionMode !== 'leading_slice'
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `Invalid projectionMode (${String(artifact.projectionMode)}) in OodIndexArtifact.`,
      );
    }
    this.projectionMode = artifact.projectionMode ?? 'sparse_jl';
    if (artifact.l2NormalizeInput !== undefined && typeof artifact.l2NormalizeInput !== 'boolean') {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `Invalid l2NormalizeInput (${String(artifact.l2NormalizeInput)}) in OodIndexArtifact.`,
      );
    }
    this.l2NormalizeInput = artifact.l2NormalizeInput ?? false;
    if (
      this.inputDimension !== undefined &&
      (this.projectionMode === 'leading_slice' || this.projectionMode === 'pca_residual') &&
      this.dimension > this.inputDimension
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `OodIndexArtifact dimension (${this.dimension}) exceeds inputDimension (${this.inputDimension}) for ${this.projectionMode} mode.`,
      );
    }
    this.prototypeCount = artifact.prototypeCount;
    this.delta = artifact.delta;
    this.softeningScaleS = artifact.softeningScaleS;
    this.minEigenRatio = artifact.minEigenRatio;
    this.shrinkageBeta = artifact.shrinkageBeta;
    this.thresholdTau = artifact.thresholdTau;
    if (typeof this.delta !== 'number' || !Number.isFinite(this.delta) || this.delta <= 0 || this.delta >= 1) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `Invalid delta (${String(this.delta)}) in OodIndexArtifact; expected finite number in (0, 1).`,
      );
    }
    if (
      typeof this.softeningScaleS !== 'number' ||
      !Number.isFinite(this.softeningScaleS) ||
      this.softeningScaleS <= 0
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `Invalid softeningScaleS (${String(this.softeningScaleS)}) in OodIndexArtifact; expected finite number > 0.`,
      );
    }
    if (
      typeof this.minEigenRatio !== 'number' ||
      !Number.isFinite(this.minEigenRatio) ||
      this.minEigenRatio <= 0 ||
      this.minEigenRatio > 1
    ) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        `Invalid minEigenRatio (${String(this.minEigenRatio)}) in OodIndexArtifact; expected finite number in (0, 1].`,
      );
    }
    if (artifact.diagnostics !== undefined) {
      if (
        typeof artifact.diagnostics !== 'object' ||
        artifact.diagnostics === null ||
        Array.isArray(artifact.diagnostics) ||
        !Array.isArray(artifact.diagnostics.warnings) ||
        artifact.diagnostics.warnings.some((w) => typeof w !== 'string')
      ) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          'Invalid diagnostics.warnings in OodIndexArtifact.',
        );
      }
    }
    if (artifact.minLanguageSamples !== undefined) {
      if (!Number.isInteger(artifact.minLanguageSamples) || artifact.minLanguageSamples < 2) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          `Invalid minLanguageSamples (${String(artifact.minLanguageSamples)}) in OodIndexArtifact.`,
        );
      }
      this.minLanguageSamples = artifact.minLanguageSamples;
    }
    if (artifact.thresholdCalibrationFolds !== undefined) {
      if (
        !Number.isInteger(artifact.thresholdCalibrationFolds) ||
        artifact.thresholdCalibrationFolds < 1 ||
        artifact.thresholdCalibrationFolds > 20
      ) {
        throw new OodBallTreeError(
          'ERR_INVALID_OOD_ARTIFACT',
          `Invalid thresholdCalibrationFolds (${String(artifact.thresholdCalibrationFolds)}) in OodIndexArtifact.`,
        );
      }
    }
    this.artifactSha256 = artifact.artifactSha256;

    if (!Number.isInteger(this.dimension) || this.dimension < 1) {
      throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', 'OodIndexArtifact dimension must be >= 1.');
    }

    const pcaResidualInputDim =
      this.projectionMode === 'pca_residual' && this.inputDimension !== undefined
        ? this.inputDimension
        : undefined;

    this.globalRuntime = buildSubIndexRuntime(
      {
        prototypeCount: artifact.prototypeCount,
        shrinkageBeta: artifact.shrinkageBeta,
        thresholdTau: artifact.thresholdTau,
        ...(artifact.thresholdTauPerp !== undefined
          ? { thresholdTauPerp: artifact.thresholdTauPerp }
          : {}),
        mean: artifact.mean,
        whiteningMatrix: artifact.whiteningMatrix,
        prototypes: artifact.prototypes,
        ...(artifact.pcaBasisF32Base64 !== undefined ? { pcaBasisF32Base64: artifact.pcaBasisF32Base64 } : {}),
        ...(artifact.rawMeanF32Base64 !== undefined ? { rawMeanF32Base64: artifact.rawMeanF32Base64 } : {}),
        ...(artifact.residualSigma !== undefined ? { residualSigma: artifact.residualSigma } : {}),
      },
      this.dimension,
      'OodIndexArtifact(global)',
      pcaResidualInputDim,
    );

    if (artifact.languageSubIndices !== undefined) {
      if (typeof artifact.languageSubIndices !== 'object' || artifact.languageSubIndices === null || Array.isArray(artifact.languageSubIndices)) {
        throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', 'languageSubIndices must be a plain object.');
      }
      for (const [langKey, sub] of Object.entries(artifact.languageSubIndices)) {
        if (langKey !== 'en' && langKey !== 'ar') {
          throw new OodBallTreeError(
            'ERR_INVALID_OOD_ARTIFACT',
            `Unsupported language sub-index key "${langKey}".`,
          );
        }
        if (sub === undefined) {
          continue;
        }
        if (typeof sub !== 'object' || sub === null || Array.isArray(sub)) {
          throw new OodBallTreeError(
            'ERR_INVALID_OOD_ARTIFACT',
            `OodIndexArtifact(${langKey}) must be a plain object.`,
          );
        }
        this.languageRuntimes.set(
          langKey,
          buildSubIndexRuntime(sub, this.dimension, `OodIndexArtifact(${langKey})`, pcaResidualInputDim),
        );
      }
    }

    const parsedTrapRuntimes: TrapSphereRuntime[] = [];
    const validatedTrapSpheres: OodTrapSphere[] = [];
    if (artifact.trapSpheres !== undefined) {
      if (!Array.isArray(artifact.trapSpheres)) {
        throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', 'trapSpheres must be an array.');
      }
      for (let i = 0; i < artifact.trapSpheres.length; i++) {
        const ts = artifact.trapSpheres[i];
        if (
          ts === undefined ||
          ts === null ||
          typeof ts !== 'object' ||
          Array.isArray(ts) ||
          typeof ts.id !== 'string' ||
          ts.id.trim().length === 0 ||
          !Array.isArray(ts.center) ||
          ts.center.length !== this.dimension ||
          typeof ts.radius !== 'number' ||
          !Number.isFinite(ts.radius) ||
          ts.radius <= 0
        ) {
          throw new OodBallTreeError(
            'ERR_INVALID_OOD_ARTIFACT',
            `Invalid trapSphere entry at index ${i}.`,
          );
        }
        if (
          ts.language !== undefined &&
          ts.language !== 'en' &&
          ts.language !== 'ar' &&
          ts.language !== 'global'
        ) {
          throw new OodBallTreeError(
            'ERR_INVALID_OOD_ARTIFACT',
            `Invalid trapSphere language "${String(ts.language)}" at index ${i}.`,
          );
        }
        const activeTau =
          ts.language === 'en' || ts.language === 'ar'
            ? (this.languageRuntimes.get(ts.language)?.thresholdTau ?? this.thresholdTau)
            : this.thresholdTau;
        if (ts.radius > 0.5 * activeTau + 1e-6) {
          throw new OodBallTreeError(
            'ERR_INVALID_OOD_ARTIFACT',
            `trapSphere "${ts.id}" radius (${ts.radius}) exceeds 0.5 * tau_OOD (${0.5 * activeTau}).`,
          );
        }
        for (let d = 0; d < ts.center.length; d++) {
          if (typeof ts.center[d] !== 'number' || !Number.isFinite(ts.center[d])) {
            throw new OodBallTreeError(
              'ERR_INVALID_OOD_ARTIFACT',
              `trapSphere "${ts.id}" center[${d}] is non-finite.`,
            );
          }
        }
        const centerF32 = Float32Array.from(ts.center);
        parsedTrapRuntimes.push({
          id: ts.id,
          center: centerF32,
          centerNorm: vectorNorm(centerF32),
          radius: ts.radius,
          ...(ts.language !== undefined ? { language: ts.language } : {}),
        });
        validatedTrapSpheres.push(ts);
      }
    }
    this.trapRuntimes = parsedTrapRuntimes;
    this.trapSpheres = validatedTrapSpheres;
    this.rawArtifact = artifact;
  }

  hasLanguageSubIndex(language: LanguageTag): boolean {
    return this.languageRuntimes.has(language);
  }

  getLanguageThresholdTau(language: LanguageTag): number | undefined {
    return this.languageRuntimes.get(language)?.thresholdTau;
  }

  getWhitenedPrototypes(language?: LanguageTag): readonly Float32Array[] {
    const runtime = (language !== undefined ? this.languageRuntimes.get(language) : undefined) ?? this.globalRuntime;
    return runtime.prototypes;
  }

  private projectToWhitenedWithResidual(
    vector: readonly number[] | Float32Array,
    runtimeFeatureSource: OodFeatureSource,
    language?: LanguageTag,
  ): {
    readonly whitened: Float32Array;
    readonly zPerp: number;
    readonly runtime: SubIndexRuntime;
    readonly languageUsed: LanguageTag | 'global';
  } {
    if (runtimeFeatureSource !== this.featureSource) {
      throw new OodBallTreeError(
        'ERR_OOD_FEATURE_SOURCE_MISMATCH',
        `Runtime featureSource "${runtimeFeatureSource}" does not match calibrated OOD index "${this.featureSource}".`,
        { runtimeFeatureSource, expectedFeatureSource: this.featureSource },
      );
    }

    const langRuntime = language !== undefined ? this.languageRuntimes.get(language) : undefined;
    const runtime = langRuntime ?? this.globalRuntime;
    const languageUsed: LanguageTag | 'global' =
      langRuntime !== undefined && language !== undefined ? language : 'global';

    let queryVector: readonly number[] | Float32Array = vector;
    let zPerp = 0;

    if (this.inputDimension !== undefined) {
      if (vector.length !== this.inputDimension) {
        throw new OodBallTreeError(
          'ERR_OOD_DIMENSION_MISMATCH',
          `Runtime vector dimension ${vector.length} does not match expected raw OOD inputDimension ${this.inputDimension}.`,
          { runtimeDimension: vector.length, expectedDimension: this.inputDimension },
        );
      }
      if (
        this.projectionMode === 'pca_residual' &&
        runtime.pcaBasis !== undefined &&
        runtime.rawMean !== undefined &&
        runtime.residualSigma !== undefined
      ) {
        const normalizedRaw = this.l2NormalizeInput ? l2NormalizeVector(vector) : vector;
        const rawDim = this.inputDimension;
        const y = new Float64Array(rawDim);
        let yNormSq = 0;
        for (let d = 0; d < rawDim; d++) {
          const val = normalizedRaw[d]!;
          if (!Number.isFinite(val)) {
            throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', `Non-finite runtime feature at index ${d}.`);
          }
          const diff = val - runtime.rawMean[d]!;
          y[d] = diff;
          yNormSq += diff * diff;
        }
        const coords = new Array<number>(this.dimension);
        let cNormSq = 0;
        for (let r = 0; r < this.dimension; r++) {
          let sum = 0;
          const rowOff = r * rawDim;
          for (let d = 0; d < rawDim; d++) {
            sum += runtime.pcaBasis[rowOff + d]! * y[d]!;
          }
          coords[r] = sum;
          cNormSq += sum * sum;
        }
        const residualSq = Math.max(0, yNormSq - cNormSq);
        zPerp = Math.sqrt(residualSq) / Math.max(runtime.residualSigma, 1e-6);
        queryVector = coords;
      } else {
        queryVector = projectOodInputVector(
          vector,
          this.dimension,
          this.projectionMode,
          this.projectionSeed ?? DEFAULT_SPARSE_JL_SEED,
          this.l2NormalizeInput,
        );
      }
    } else if (vector.length !== this.dimension) {
      throw new OodBallTreeError(
        'ERR_OOD_DIMENSION_MISMATCH',
        `Runtime vector dimension ${vector.length} does not match OOD index dimension ${this.dimension}.`,
        { runtimeDimension: vector.length, expectedDimension: this.dimension },
      );
    } else if (this.l2NormalizeInput) {
      queryVector = l2NormalizeVector(vector);
    }

    const centered = new Float64Array(this.dimension);
    for (let j = 0; j < this.dimension; j++) {
      const v = queryVector[j]!;
      if (!Number.isFinite(v)) {
        throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', `Non-finite runtime feature at index ${j}.`);
      }
      centered[j] = v - runtime.mean[j]!;
    }

    const whitened = new Float32Array(this.dimension);
    for (let r = 0; r < this.dimension; r++) {
      let sum = 0;
      const rowOffset = r * this.dimension;
      for (let c = 0; c < this.dimension; c++) {
        sum += runtime.whiteningMatrix[rowOffset + c]! * centered[c]!;
      }
      whitened[r] = sum;
    }
    return { whitened, zPerp, runtime, languageUsed };
  }

  /**
   * Projects a raw or pre-projected vector into the whitened Mahalanobis coordinate space.
   */
  projectToWhitened(
    vector: readonly number[] | Float32Array,
    runtimeFeatureSource: OodFeatureSource,
    language?: LanguageTag,
  ): Float32Array {
    return this.projectToWhitenedWithResidual(vector, runtimeFeatureSource, language).whitened;
  }

  /**
   * Queries nearest whitened prototype using reverse-triangle norm pruning and metric ball bounds,
   * combines centroid-anchored orthogonal residual when `projectionMode === 'pca_residual'`,
   * and evaluates bounded whitened Trap Spheres with O(1) norm-corridor screening.
   */
  queryNearest(
    vector: readonly number[] | Float32Array,
    runtimeFeatureSource: OodFeatureSource,
    language?: LanguageTag,
  ): OodQueryResult {
    const { whitened, zPerp, runtime, languageUsed } = this.projectToWhitenedWithResidual(
      vector,
      runtimeFeatureSource,
      language,
    );

    const { distance: subspaceDistance, nearestIndex } = searchBallTreeNearest(
      runtime.root,
      runtime.prototypes,
      whitened,
      -1,
    );
    const distance =
      runtime.thresholdTauPerp !== undefined
        ? Math.max(
            subspaceDistance,
            zPerp * (runtime.thresholdTau / Math.max(runtime.thresholdTauPerp, 1e-6)),
          )
        : zPerp > 0
          ? Math.sqrt(subspaceDistance * subspaceDistance + zPerp * zPerp)
          : subspaceDistance;
    const excess = Math.max(0, distance - runtime.thresholdTau) / Math.max(runtime.thresholdTau, 1e-6);
    let gamma = distance <= runtime.thresholdTau ? 0 : 1 - Math.exp(-excess / this.softeningScaleS);
    let isOod = distance > runtime.thresholdTau;

    let hitTrap: { readonly id: string; readonly distance: number; readonly radius: number } | undefined;
    if (this.trapRuntimes.length > 0) {
      const zNorm = vectorNorm(whitened);
      for (let i = 0; i < this.trapRuntimes.length; i++) {
        const trap = this.trapRuntimes[i]!;
        const trapFrame: LanguageTag | 'global' = trap.language ?? 'global';
        if (trapFrame !== languageUsed) {
          continue;
        }
        if (Math.abs(zNorm - trap.centerNorm) > trap.radius) {
          continue;
        }
        const trapDist = Math.sqrt(euclideanDistanceSqUnrolled32(whitened, trap.center));
        if (trapDist <= trap.radius) {
          if (hitTrap === undefined || trapDist < hitTrap.distance) {
            hitTrap = { id: trap.id, distance: trapDist, radius: trap.radius };
          }
        }
      }
    }

    if (hitTrap !== undefined) {
      isOod = true;
      const trapGamma = 0.5 + 0.5 * (1 - hitTrap.distance / Math.max(hitTrap.radius, 1e-6));
      gamma = Math.max(gamma, Math.min(1, Math.max(0.5, trapGamma)));
    }

    return {
      distance,
      thresholdTau: runtime.thresholdTau,
      isOod,
      gamma,
      featureSource: this.featureSource,
      nearestPrototypeIndex: nearestIndex,
      languageUsed,
      ...(hitTrap !== undefined
        ? {
            trapSphereTriggered: true,
            trapSphereId: hitTrap.id,
            trapSphereDistance: hitTrap.distance,
            trapSphereRadius: hitTrap.radius,
          }
        : {}),
    };
  }

  /**
   * Queries nearest prototype directly in whitened space (used internally for LOO threshold calibration).
   */
  queryWhitenedNearest(
    whitened: Float32Array,
    excludeIndex = -1,
    language?: LanguageTag,
  ): { readonly distance: number; readonly nearestIndex: number } {
    const runtime = (language !== undefined ? this.languageRuntimes.get(language) : undefined) ?? this.globalRuntime;
    return searchBallTreeNearest(runtime.root, runtime.prototypes, whitened, excludeIndex);
  }

  toJSON(): OodIndexArtifact {
    return this.rawArtifact;
  }

  static fromJSON(obj: unknown): WhitenedMahalanobisBallTree {
    if (typeof obj !== 'object' || obj === null || Array.isArray(obj)) {
      throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', 'OOD artifact JSON must be a plain object.');
    }
    const rec = obj as Record<string, unknown>;
    if (rec.schemaVersion !== 1 || typeof rec.artifactSha256 !== 'string') {
      throw new OodBallTreeError('ERR_INVALID_OOD_ARTIFACT', 'Missing schemaVersion=1 or artifactSha256 in OOD artifact.');
    }
    const { artifactSha256, ...rest } = rec;
    const expectedSha = computeCanonicalSha256(rest);
    if (expectedSha !== artifactSha256) {
      throw new OodBallTreeError(
        'ERR_INVALID_OOD_ARTIFACT',
        'OOD artifact SHA-256 verification failed.',
        { expectedSha, actualSha: artifactSha256 },
      );
    }
    return new WhitenedMahalanobisBallTree(obj as OodIndexArtifact);
  }
}

function buildStratifiedFoldAssignments(
  n: number,
  folds: number,
  strataKeys?: readonly string[],
): Int32Array {
  const foldOf = new Int32Array(n);
  if (strataKeys === undefined) {
    for (let i = 0; i < n; i++) {
      foldOf[i] = i % folds;
    }
    return foldOf;
  }
  const groups = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const key = strataKeys[i]!;
    let list = groups.get(key);
    if (list === undefined) {
      list = [];
      groups.set(key, list);
    }
    list.push(i);
  }
  const sortedKeys = Array.from(groups.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  let cursor = 0;
  for (let kIdx = 0; kIdx < sortedKeys.length; kIdx++) {
    const indices = groups.get(sortedKeys[kIdx]!)!;
    for (let j = 0; j < indices.length; j++) {
      foldOf[indices[j]!] = cursor % folds;
      cursor += 1;
    }
  }
  return foldOf;
}

const MICRO_DUP_CENTERED_COSINE_THRESHOLD = 0.96;

/**
 * True micro-duplicate fold grouping: within each stratum, groups ONLY genuine near-duplicates
 * (matching `duplicateKeys` or mean-centered cosine >= 0.96, capped at `max(1, floor(m / (2 * folds)))`
 * so unrelated sub-domains are NEVER merged into 20% macro-clusters), then balances micro-clusters
 * across `folds` by size. Matches `build_cluster_grouped_fold_assignments` in Python bit-for-bit.
 */
function buildClusterGroupedFoldAssignments(
  vectors: readonly (readonly number[] | Float32Array)[],
  n: number,
  dim: number,
  folds: number,
  strataKeys?: readonly string[],
  duplicateKeys?: readonly string[],
): Int32Array {
  const foldOf = new Int32Array(n);
  const groups = new Map<string, number[]>();
  for (let i = 0; i < n; i++) {
    const key = strataKeys !== undefined ? strataKeys[i]! : '__all__';
    let list = groups.get(key);
    if (list === undefined) {
      list = [];
      groups.set(key, list);
    }
    list.push(i);
  }
  const sortedKeys = Array.from(groups.keys()).sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  let smallCursor = 0;
  for (let kIdx = 0; kIdx < sortedKeys.length; kIdx++) {
    const indices = groups.get(sortedKeys[kIdx]!)!;
    const m = indices.length;
    if (m < folds * 2) {
      for (let j = 0; j < m; j++) {
        foldOf[indices[j]!] = smallCursor % folds;
        smallCursor += 1;
      }
      continue;
    }

    const maxClusterSize = Math.max(1, Math.floor(m / (2 * folds)));

    // Compute stratum mean and mean-centered unit vectors (using 64D sparse JL sketch when dim > 128)
    const mean = new Float64Array(dim);
    for (let u = 0; u < m; u++) {
      const vec = vectors[indices[u]!]!;
      for (let d = 0; d < dim; d++) {
        mean[d] = mean[d]! + vec[d]!;
      }
    }
    for (let d = 0; d < dim; d++) {
      mean[d] = mean[d]! / m;
    }

    const unitDim = dim > 128 ? 64 : dim;
    const unitVecs: Float64Array[] = new Array<Float64Array>(m);
    const centeredBuf = new Float64Array(dim);
    for (let u = 0; u < m; u++) {
      const vec = vectors[indices[u]!]!;
      for (let d = 0; d < dim; d++) {
        centeredBuf[d] = vec[d]! - mean[d]!;
      }
      const rawRep =
        dim > 128
          ? projectVectorSparseJl(Array.from(centeredBuf), 64, DEFAULT_SPARSE_JL_SEED)
          : centeredBuf;
      let normSq = 0;
      for (let d = 0; d < unitDim; d++) {
        const val = rawRep[d]!;
        normSq += val * val;
      }
      const uv = new Float64Array(unitDim);
      if (normSq > 1e-24) {
        const inv = 1 / Math.sqrt(normSq);
        for (let d = 0; d < unitDim; d++) {
          uv[d] = rawRep[d]! * inv;
        }
      }
      unitVecs[u] = uv;
    }

    const clusters: Array<{
      members: number[];
      minMember: number;
      seedUnit: Float64Array;
      dupKey?: string;
    }> = [];
    const keyToClusters = new Map<string, number[]>();

    for (let u = 0; u < m; u++) {
      const pIdx = indices[u]!;
      const pUnit = unitVecs[u]!;
      const pDupKey = duplicateKeys !== undefined ? duplicateKeys[pIdx] : undefined;
      let assignedCluster = -1;

      if (pDupKey !== undefined && pDupKey.length > 0) {
        const candidates = keyToClusters.get(pDupKey);
        if (candidates !== undefined) {
          for (let ci = 0; ci < candidates.length; ci++) {
            const cIdx = candidates[ci]!;
            if (clusters[cIdx]!.members.length < maxClusterSize) {
              assignedCluster = cIdx;
              break;
            }
          }
        }
      }

      if (assignedCluster < 0) {
        let bestCos = MICRO_DUP_CENTERED_COSINE_THRESHOLD;
        for (let ci = 0; ci < clusters.length; ci++) {
          const cl = clusters[ci]!;
          if (cl.members.length >= maxClusterSize) {
            continue;
          }
          let dot = 0;
          const seedU = cl.seedUnit;
          for (let d = 0; d < unitDim; d++) {
            dot += pUnit[d]! * seedU[d]!;
          }
          if (dot >= bestCos) {
            bestCos = dot;
            assignedCluster = ci;
          }
        }
      }

      if (assignedCluster >= 0) {
        const cl = clusters[assignedCluster]!;
        cl.members.push(pIdx);
        if (pIdx < cl.minMember) {
          cl.minMember = pIdx;
        }
      } else {
        const newIdx = clusters.length;
        clusters.push({
          members: [pIdx],
          minMember: pIdx,
          seedUnit: pUnit,
          ...(pDupKey !== undefined && pDupKey.length > 0 ? { dupKey: pDupKey } : {}),
        });
        if (pDupKey !== undefined && pDupKey.length > 0) {
          let list = keyToClusters.get(pDupKey);
          if (list === undefined) {
            list = [];
            keyToClusters.set(pDupKey, list);
          }
          list.push(newIdx);
        }
      }
    }

    clusters.sort((a, b) => {
      if (b.members.length !== a.members.length) {
        return b.members.length - a.members.length;
      }
      return a.minMember - b.minMember;
    });

    const foldCounts = new Int32Array(folds);
    for (let ci = 0; ci < clusters.length; ci++) {
      const cl = clusters[ci]!;
      let bestFold = 0;
      for (let f = 1; f < folds; f++) {
        if (foldCounts[f]! < foldCounts[bestFold]!) {
          bestFold = f;
        }
      }
      for (let mi = 0; mi < cl.members.length; mi++) {
        foldOf[cl.members[mi]!] = bestFold;
      }
      foldCounts[bestFold] = foldCounts[bestFold]! + cl.members.length;
    }
  }
  return foldOf;
}

interface WhitenedSubspaceCore {
  readonly shrinkageBeta: number;
  readonly meanEigen: number;
  readonly mean: Float64Array;
  readonly whitening: Float64Array;
  readonly prototypes: number[][];
  readonly prototypesF32: Float32Array[];
}

function fitWhitenedSubspaceCore(
  vectors: readonly (readonly number[] | Float32Array | Float64Array)[],
  dim: number,
  minEigenRatio: number,
  compactPrototypes: boolean,
): WhitenedSubspaceCore {
  const n = vectors.length;
  const mean = new Float64Array(dim);
  for (let i = 0; i < n; i++) {
    const v = vectors[i]!;
    for (let d = 0; d < dim; d++) {
      mean[d] = mean[d]! + v[d]!;
    }
  }
  for (let d = 0; d < dim; d++) {
    mean[d] = mean[d]! / n;
  }

  const centered = new Float64Array(n * dim);
  let sumYNorm4 = 0;
  for (let i = 0; i < n; i++) {
    const v = vectors[i]!;
    const offset = i * dim;
    let normSq = 0;
    for (let d = 0; d < dim; d++) {
      const y = v[d]! - mean[d]!;
      centered[offset + d] = y;
      normSq += y * y;
    }
    sumYNorm4 += normSq * normSq;
  }

  // Sample covariance S = (1/N) Y^T Y (symmetric)
  const cov = new Float64Array(dim * dim);
  for (let i = 0; i < n; i++) {
    const offset = i * dim;
    for (let j = 0; j < dim; j++) {
      const yj = centered[offset + j]!;
      const rowOff = j * dim;
      for (let k = j; k < dim; k++) {
        cov[rowOff + k] = cov[rowOff + k]! + yj * centered[offset + k]!;
      }
    }
  }

  let traceS = 0;
  let normSFroSq = 0;
  for (let j = 0; j < dim; j++) {
    for (let k = j; k < dim; k++) {
      const val = cov[j * dim + k]! / n;
      cov[j * dim + k] = val;
      cov[k * dim + j] = val;
      if (j === k) {
        traceS += val;
        normSFroSq += val * val;
      } else {
        normSFroSq += 2 * val * val;
      }
    }
  }

  const muBar = traceS / dim;
  const d2 = Math.max(0, normSFroSq - dim * muBar * muBar);
  const b2Raw = Math.max(0, (sumYNorm4 - n * normSFroSq) / (n * n));
  const rawBeta = d2 > 1e-18 ? b2Raw / d2 : 1.0;
  const shrinkageBeta = Math.max(0.01, Math.min(1.0, rawBeta));

  // Sigma_LW = (1 - beta)*S + beta * muBar * I
  const sigmaLw = new Float64Array(dim * dim);
  const effectiveMuBar = muBar > 1e-12 ? muBar : 1e-6;
  for (let j = 0; j < dim; j++) {
    for (let k = 0; k < dim; k++) {
      const sVal = cov[j * dim + k]!;
      sigmaLw[j * dim + k] =
        (1 - shrinkageBeta) * sVal + (j === k ? shrinkageBeta * effectiveMuBar : 0);
    }
  }

  const { eigenvalues, eigenvectors } = cyclicJacobiEigen(sigmaLw, dim, 100);

  let posEigenSum = 0;
  for (let i = 0; i < dim; i++) {
    posEigenSum += Math.max(0, eigenvalues[i]!);
  }
  const meanEigen = Math.max(1e-12, posEigenSum / dim);
  const eigenFloor = minEigenRatio * meanEigen;

  const invSqrtEigen = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    invSqrtEigen[i] = 1 / Math.sqrt(Math.max(eigenvalues[i]!, eigenFloor));
  }

  // Symmetric whitening matrix W = Q * diag(invSqrtEigen) * Q^T
  const whitening = new Float64Array(dim * dim);
  for (let r = 0; r < dim; r++) {
    for (let c = r; c < dim; c++) {
      let sum = 0;
      for (let i = 0; i < dim; i++) {
        sum += eigenvectors[r * dim + i]! * invSqrtEigen[i]! * eigenvectors[c * dim + i]!;
      }
      whitening[r * dim + c] = sum;
      whitening[c * dim + r] = sum;
    }
  }

  const prototypes: number[][] = new Array<number[]>(n);
  const prototypesF32: Float32Array[] = new Array<Float32Array>(n);
  for (let i = 0; i < n; i++) {
    const offset = i * dim;
    const zF32 = new Float32Array(dim);
    const zJson = new Array<number>(dim);
    for (let r = 0; r < dim; r++) {
      let sum = 0;
      const wRow = r * dim;
      for (let c = 0; c < dim; c++) {
        sum += whitening[wRow + c]! * centered[offset + c]!;
      }
      if (compactPrototypes) {
        const rounded = roundTo5Decimals(Math.fround(sum));
        zJson[r] = rounded;
        zF32[r] = rounded;
      } else {
        zF32[r] = sum;
        zJson[r] = zF32[r]!;
      }
    }
    prototypesF32[i] = zF32;
    prototypes[i] = zJson;
  }

  return {
    shrinkageBeta,
    meanEigen,
    mean,
    whitening,
    prototypes,
    prototypesF32,
  };
}

function fitSingleWhitenedStats(
  vectors: readonly (readonly number[] | Float32Array)[],
  dim: number,
  delta: number,
  minEigenRatio: number,
  thresholdCalibrationFolds = 1,
  strataKeys?: readonly string[],
  cvGroupDuplicates = false,
  duplicateKeys?: readonly string[],
): OodLanguageSubIndex {
  const n = vectors.length;
  const core = fitWhitenedSubspaceCore(vectors, dim, minEigenRatio, false);

  let thresholdTau: number;
  if (thresholdCalibrationFolds > 1 && n >= thresholdCalibrationFolds * 2) {
    const foldOf = cvGroupDuplicates
      ? buildClusterGroupedFoldAssignments(vectors, n, dim, thresholdCalibrationFolds, strataKeys, duplicateKeys)
      : buildStratifiedFoldAssignments(n, thresholdCalibrationFolds, strataKeys);
    const cvDistances: number[] = [];
    for (let fold = 0; fold < thresholdCalibrationFolds; fold++) {
      const trainVecs: (readonly number[] | Float32Array)[] = [];
      const valVecs: (readonly number[] | Float32Array)[] = [];
      for (let i = 0; i < n; i++) {
        if (foldOf[i] === fold) {
          valVecs.push(vectors[i]!);
        } else {
          trainVecs.push(vectors[i]!);
        }
      }
      const foldCore = fitWhitenedSubspaceCore(trainVecs, dim, minEigenRatio, false);
      const foldIndices = Array.from({ length: trainVecs.length }, (_, idx) => idx);
      const foldRoot = buildBallTree(foldCore.prototypesF32, foldIndices, dim);
      const centeredVal = new Float64Array(dim);
      for (let vi = 0; vi < valVecs.length; vi++) {
        const vec = valVecs[vi]!;
        for (let c = 0; c < dim; c++) {
          centeredVal[c] = vec[c]! - foldCore.mean[c]!;
        }
        const zF32 = new Float32Array(dim);
        for (let r = 0; r < dim; r++) {
          let sum = 0;
          const wRow = r * dim;
          for (let c = 0; c < dim; c++) {
            sum += foldCore.whitening[wRow + c]! * centeredVal[c]!;
          }
          zF32[r] = sum;
        }
        const { distance } = searchBallTreeNearest(foldRoot, foldCore.prototypesF32, zF32, -1);
        cvDistances.push(Number.isFinite(distance) ? distance : 1e-6);
      }
    }
    cvDistances.sort((a, b) => a - b);
    const cvLen = cvDistances.length;
    const qIdx = Math.min(cvLen - 1, Math.max(0, Math.ceil((cvLen + 1) * (1 - delta)) - 1));
    thresholdTau = Math.max(1e-6, cvDistances[qIdx]!);
  } else {
    const allIndices = Array.from({ length: n }, (_, i) => i);
    const root = buildBallTree(core.prototypesF32, allIndices, dim);
    const looDistances = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const { distance } = searchBallTreeNearest(root, core.prototypesF32, core.prototypesF32[i]!, i);
      looDistances[i] = Number.isFinite(distance) ? distance : 1e-6;
    }
    looDistances.sort((a, b) => a - b);

    const qIdx = Math.min(n - 1, Math.max(0, Math.ceil((n + 1) * (1 - delta)) - 1));
    thresholdTau = Math.max(1e-6, looDistances[qIdx]!);
  }

  return {
    prototypeCount: n,
    shrinkageBeta: core.shrinkageBeta,
    thresholdTau,
    mean: Array.from(core.mean),
    whiteningMatrix: Array.from(core.whitening),
    prototypes: core.prototypes,
  };
}

function fitSinglePcaResidualStats(
  rawVectors: readonly (readonly number[] | Float32Array)[],
  rawDim: number,
  dim: number,
  delta: number,
  minEigenRatio: number,
  projectionSeed: number,
  thresholdCalibrationFolds = 1,
  strataKeys?: readonly string[],
  cvGroupDuplicates = false,
  duplicateKeys?: readonly string[],
): OodLanguageSubIndex {
  const n = rawVectors.length;
  const pca = fitPcaResidualBasis(rawVectors, rawDim, dim, projectionSeed);
  const core = fitWhitenedSubspaceCore(pca.projectedCoords, dim, minEigenRatio, true);

  let sumResSq = 0;
  for (let i = 0; i < n; i++) {
    sumResSq += pca.residualSqNorms[i]!;
  }
  const rmsResidual = Math.sqrt(sumResSq / n);
  const residualFloor = minEigenRatio * Math.sqrt(core.meanEigen);
  const residualSigma = Math.max(rmsResidual, residualFloor, 1e-6);

  const pcaBasisF32Base64 = encodeFloat32Base64(pca.pcaBasisF32);
  const rawMeanF32Base64 = encodeFloat32Base64(pca.rawMeanF32);

  const useDualThreshold = rawDim > dim;
  const effDelta = useDualThreshold ? delta / 2 : delta;
  const minTauFloor = Math.max(1e-6, 1e-5 * Math.sqrt(dim));

  let thresholdTau: number;
  let thresholdTauPerp: number | undefined;
  if (thresholdCalibrationFolds > 1 && n >= thresholdCalibrationFolds * 2) {
    const foldOf = cvGroupDuplicates
      ? buildClusterGroupedFoldAssignments(rawVectors, n, rawDim, thresholdCalibrationFolds, strataKeys, duplicateKeys)
      : buildStratifiedFoldAssignments(n, thresholdCalibrationFolds, strataKeys);
    const cvSubDistances: number[] = [];
    const cvPerpDistances: number[] = [];
    for (let fold = 0; fold < thresholdCalibrationFolds; fold++) {
      const trainVecs: (readonly number[] | Float32Array)[] = [];
      const valVecs: (readonly number[] | Float32Array)[] = [];
      for (let i = 0; i < n; i++) {
        if (foldOf[i] === fold) {
          valVecs.push(rawVectors[i]!);
        } else {
          trainVecs.push(rawVectors[i]!);
        }
      }
      if (trainVecs.length < 2 || valVecs.length === 0) {
        continue;
      }
      const foldPca = fitPcaResidualBasis(trainVecs, rawDim, dim, projectionSeed);
      const foldCore = fitWhitenedSubspaceCore(foldPca.projectedCoords, dim, minEigenRatio, true);
      let foldSumResSq = 0;
      for (let ti = 0; ti < trainVecs.length; ti++) {
        foldSumResSq += foldPca.residualSqNorms[ti]!;
      }
      const foldSigma = Math.max(
        Math.sqrt(foldSumResSq / trainVecs.length),
        minEigenRatio * Math.sqrt(foldCore.meanEigen),
        1e-6,
      );
      const foldIndices = Array.from({ length: trainVecs.length }, (_, idx) => idx);
      const foldRoot = buildBallTree(foldCore.prototypesF32, foldIndices, dim);
      const yBuf = new Float64Array(rawDim);
      const cBuf = new Float64Array(dim);
      const centeredVal = new Float64Array(dim);
      const foldBasis = foldPca.pcaBasisF32;
      const foldRawMean = foldPca.rawMeanF32;
      for (let vi = 0; vi < valVecs.length; vi++) {
        const vec = valVecs[vi]!;
        let yNormSq = 0;
        for (let d = 0; d < rawDim; d++) {
          const diff = vec[d]! - foldRawMean[d]!;
          yBuf[d] = diff;
          yNormSq += diff * diff;
        }
        let cNormSq = 0;
        for (let r = 0; r < dim; r++) {
          let sum = 0;
          const bOff = r * rawDim;
          for (let d = 0; d < rawDim; d++) {
            sum += foldBasis[bOff + d]! * yBuf[d]!;
          }
          cBuf[r] = sum;
          cNormSq += sum * sum;
        }
        const zPerp = Math.sqrt(Math.max(0, yNormSq - cNormSq)) / Math.max(foldSigma, 1e-6);
        for (let c = 0; c < dim; c++) {
          centeredVal[c] = cBuf[c]! - foldCore.mean[c]!;
        }
        const zF32 = new Float32Array(dim);
        for (let r = 0; r < dim; r++) {
          let sum = 0;
          const wRow = r * dim;
          for (let c = 0; c < dim; c++) {
            sum += foldCore.whitening[wRow + c]! * centeredVal[c]!;
          }
          zF32[r] = sum;
        }
        const { distance: dSub } = searchBallTreeNearest(foldRoot, foldCore.prototypesF32, zF32, -1);
        cvSubDistances.push(Number.isFinite(dSub) ? dSub : 1e-6);
        cvPerpDistances.push(Number.isFinite(zPerp) ? zPerp : 1e-6);
      }
    }
    cvSubDistances.sort((a, b) => a - b);
    cvPerpDistances.sort((a, b) => a - b);
    const cvLen = cvSubDistances.length;
    const qIdx = Math.min(cvLen - 1, Math.max(0, Math.ceil((cvLen + 1) * (1 - effDelta)) - 1));
    thresholdTau = Math.max(minTauFloor, cvSubDistances[qIdx]!);
    if (useDualThreshold) {
      thresholdTauPerp = Math.max(1e-6, cvPerpDistances[qIdx]!);
    }
  } else {
    const allIndices = Array.from({ length: n }, (_, i) => i);
    const root = buildBallTree(core.prototypesF32, allIndices, dim);
    const looSubDistances = new Array<number>(n);
    const looPerpDistances = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      const { distance: dSub } = searchBallTreeNearest(root, core.prototypesF32, core.prototypesF32[i]!, i);
      const zPerp = Math.sqrt(pca.residualSqNorms[i]!) / Math.max(residualSigma, 1e-6);
      looSubDistances[i] = Number.isFinite(dSub) ? dSub : 1e-6;
      looPerpDistances[i] = Number.isFinite(zPerp) ? zPerp : 1e-6;
    }
    looSubDistances.sort((a, b) => a - b);
    looPerpDistances.sort((a, b) => a - b);

    const qIdx = Math.min(n - 1, Math.max(0, Math.ceil((n + 1) * (1 - effDelta)) - 1));
    thresholdTau = Math.max(minTauFloor, looSubDistances[qIdx]!);
    if (useDualThreshold) {
      thresholdTauPerp = Math.max(1e-6, looPerpDistances[qIdx]!);
    }
  }

  return {
    prototypeCount: n,
    shrinkageBeta: core.shrinkageBeta,
    thresholdTau,
    ...(thresholdTauPerp !== undefined ? { thresholdTauPerp } : {}),
    mean: Array.from(core.mean),
    whiteningMatrix: Array.from(core.whitening),
    prototypes: core.prototypes,
    pcaBasisF32Base64,
    rawMeanF32Base64,
    residualSigma,
  };
}

/**
 * Fits an analytical Ledoit-Wolf shrunk covariance + Jacobi whitened Mahalanobis OOD index & Ball-Tree,
 * with deterministic `pca_residual` subspace + centroid-anchored orthogonal residual by default when
 * projecting high-dimensional vectors, and optional per-language (`en`, `ar`) sub-indices.
 */
export function fitWhitenedOodIndex(input: FitWhitenedOodIndexInput): OodIndexArtifact {
  const {
    vectors,
    featureSource,
    languages,
    strataKeys,
    duplicateKeys,
    minLanguageSamples = 20,
    thresholdCalibrationFolds = 1,
    delta = 0.05,
    softeningScaleS = 1.5,
    minEigenRatio: rawMinEigenRatio,
    projectionDim,
    projectionSeed = DEFAULT_SPARSE_JL_SEED,
    l2NormalizeInput = false,
    projectionMode: rawProjectionMode,
    cvGroupDuplicates = false,
  } = input;

  validateOodFeatureSource(featureSource);
  if (vectors.length < 2) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Fitting OOD Ball-Tree requires at least 2 vectors (got ${vectors.length}).`,
    );
  }
  if (projectionDim !== undefined && (!Number.isInteger(projectionDim) || projectionDim < 1)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `projectionDim must be an integer >= 1, got ${String(projectionDim)}.`,
    );
  }
  if (!Number.isInteger(projectionSeed) || projectionSeed < 0 || projectionSeed > 0xffffffff) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `projectionSeed must be a uint32 integer, got ${String(projectionSeed)}.`,
    );
  }
  if (
    rawProjectionMode !== undefined &&
    rawProjectionMode !== 'pca_residual' &&
    rawProjectionMode !== 'sparse_jl' &&
    rawProjectionMode !== 'leading_slice'
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `projectionMode must be "pca_residual", "sparse_jl", or "leading_slice", got ${String(rawProjectionMode)}.`,
    );
  }
  if (typeof l2NormalizeInput !== 'boolean') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `l2NormalizeInput must be a boolean, got ${String(l2NormalizeInput)}.`,
    );
  }
  if (typeof cvGroupDuplicates !== 'boolean') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `cvGroupDuplicates must be a boolean, got ${String(cvGroupDuplicates)}.`,
    );
  }
  if (!Number.isInteger(minLanguageSamples) || minLanguageSamples < 2) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `minLanguageSamples must be an integer >= 2, got ${String(minLanguageSamples)}.`,
    );
  }
  if (
    !Number.isInteger(thresholdCalibrationFolds) ||
    thresholdCalibrationFolds < 1 ||
    thresholdCalibrationFolds > 20
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `thresholdCalibrationFolds must be an integer in [1, 20], got ${String(thresholdCalibrationFolds)}.`,
    );
  }
  if (!Number.isFinite(delta) || delta <= 0 || delta >= 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `delta must be in (0, 1), got ${delta}.`);
  }
  if (!Number.isFinite(softeningScaleS) || softeningScaleS <= 0) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `softeningScaleS must be > 0, got ${softeningScaleS}.`);
  }
  if (languages !== undefined) {
    if (languages.length !== vectors.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `languages length (${languages.length}) must match vectors length (${vectors.length}).`,
      );
    }
    for (let i = 0; i < languages.length; i++) {
      if (languages[i] !== 'en' && languages[i] !== 'ar') {
        throw new DecisionValidationError(
          'ERR_INVALID_LANGUAGE',
          `Invalid language "${String(languages[i])}" at index ${i}.`,
        );
      }
    }
  }
  if (strataKeys !== undefined) {
    if (strataKeys.length !== vectors.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `strataKeys length (${strataKeys.length}) must match vectors length (${vectors.length}).`,
      );
    }
    for (let i = 0; i < strataKeys.length; i++) {
      if (typeof strataKeys[i] !== 'string' || strataKeys[i]!.length === 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid stratum key at index ${i}.`,
        );
      }
    }
  }
  if (duplicateKeys !== undefined) {
    if (duplicateKeys.length !== vectors.length) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `duplicateKeys length (${duplicateKeys.length}) must match vectors length (${vectors.length}).`,
      );
    }
    for (let i = 0; i < duplicateKeys.length; i++) {
      if (typeof duplicateKeys[i] !== 'string') {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Invalid duplicate key at index ${i}.`,
        );
      }
    }
  }

  const n = vectors.length;
  const rawDim = vectors[0]!.length;
  if (rawDim < 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'OOD feature vector dimension must be >= 1.');
  }

  for (let i = 0; i < n; i++) {
    const v = vectors[i]!;
    if (v.length !== rawDim) {
      throw new DecisionValidationError(
        'ERR_INVALID_CALIBRATION_DATA',
        `Vector ${i} has dimension ${v.length}, expected ${rawDim}.`,
      );
    }
    for (let d = 0; d < rawDim; d++) {
      const val = v[d]!;
      if (!Number.isFinite(val)) {
        throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Non-finite value in vector ${i} at dim ${d}.`);
      }
    }
  }

  const projectionMode: OodProjectionMode = rawProjectionMode ?? 'pca_residual';
  const effectiveProjectionDim: number | undefined =
    projectionDim !== undefined
      ? projectionMode === 'pca_residual'
        ? Math.min(projectionDim, rawDim)
        : projectionDim
      : projectionMode === 'pca_residual' &&
          rawDim > 64 &&
          (rawProjectionMode === 'pca_residual' || featureSource !== 'signed_ngram_jl_128d')
        ? (n >= 256 ? 64 : 32)
        : undefined;

  const usePcaResidual =
    effectiveProjectionDim !== undefined && projectionMode === 'pca_residual';

  const minEigenRatio =
    rawMinEigenRatio !== undefined
      ? rawMinEigenRatio
      : usePcaResidual
        ? 0.05
        : 1e-4;
  if (!Number.isFinite(minEigenRatio) || minEigenRatio <= 0 || minEigenRatio > 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `minEigenRatio must be in (0, 1], got ${minEigenRatio}.`);
  }

  if (
    effectiveProjectionDim !== undefined &&
    projectionMode === 'leading_slice' &&
    effectiveProjectionDim > rawDim
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `projectionDim (${effectiveProjectionDim}) exceeds vector dimension (${rawDim}) for leading_slice mode.`,
    );
  }

  const dim = effectiveProjectionDim ?? rawDim;
  const globalStrataKeys: readonly string[] | undefined =
    strataKeys ?? (languages !== undefined ? languages : undefined);

  let globalStats: OodLanguageSubIndex;
  const languageSubIndices: Partial<Record<LanguageTag, OodLanguageSubIndex>> = {};

  if (usePcaResidual) {
    const normalizedInputVectors: readonly (readonly number[] | Float32Array)[] =
      l2NormalizeInput ? vectors.map((v) => l2NormalizeVector(v)) : vectors;

    globalStats = fitSinglePcaResidualStats(
      normalizedInputVectors,
      rawDim,
      dim,
      delta,
      minEigenRatio,
      projectionSeed,
      thresholdCalibrationFolds,
      globalStrataKeys,
      cvGroupDuplicates,
      duplicateKeys,
    );

    if (languages !== undefined) {
      for (const lang of ['ar', 'en'] as const) {
        const langVectors: (readonly number[] | Float32Array)[] = [];
        const langStrata: string[] = [];
        const langDupKeys: string[] = [];
        for (let i = 0; i < n; i++) {
          if (languages[i] === lang) {
            langVectors.push(normalizedInputVectors[i]!);
            if (strataKeys !== undefined) {
              langStrata.push(strataKeys[i]!);
            }
            if (duplicateKeys !== undefined) {
              langDupKeys.push(duplicateKeys[i]!);
            }
          }
        }
        if (langVectors.length >= minLanguageSamples) {
          languageSubIndices[lang] = fitSinglePcaResidualStats(
            langVectors,
            rawDim,
            dim,
            delta,
            minEigenRatio,
            projectionSeed,
            thresholdCalibrationFolds,
            strataKeys !== undefined ? langStrata : undefined,
            cvGroupDuplicates,
            duplicateKeys !== undefined ? langDupKeys : undefined,
          );
        }
      }
    }
  } else {
    const workingVectors: readonly (readonly number[] | Float32Array)[] =
      effectiveProjectionDim !== undefined || l2NormalizeInput
        ? vectors.map((v) =>
            projectOodInputVector(v, effectiveProjectionDim, projectionMode, projectionSeed, l2NormalizeInput),
          )
        : vectors;

    globalStats = fitSingleWhitenedStats(
      workingVectors,
      dim,
      delta,
      minEigenRatio,
      thresholdCalibrationFolds,
      globalStrataKeys,
      cvGroupDuplicates,
      duplicateKeys,
    );

    if (languages !== undefined) {
      for (const lang of ['ar', 'en'] as const) {
        const langVectors: (readonly number[] | Float32Array)[] = [];
        const langStrata: string[] = [];
        const langDupKeys: string[] = [];
        for (let i = 0; i < n; i++) {
          if (languages[i] === lang) {
            langVectors.push(workingVectors[i]!);
            if (strataKeys !== undefined) {
              langStrata.push(strataKeys[i]!);
            }
            if (duplicateKeys !== undefined) {
              langDupKeys.push(duplicateKeys[i]!);
            }
          }
        }
        if (langVectors.length >= minLanguageSamples) {
          languageSubIndices[lang] = fitSingleWhitenedStats(
            langVectors,
            dim,
            delta,
            minEigenRatio,
            thresholdCalibrationFolds,
            strataKeys !== undefined ? langStrata : undefined,
            cvGroupDuplicates,
            duplicateKeys !== undefined ? langDupKeys : undefined,
          );
        }
      }
    }
  }

  const diagnosticWarningsSet = new Set<string>();
  if (minEigenRatio >= 0.95) {
    diagnosticWarningsSet.add(`MIN_EIGEN_RATIO_HIGH:minEigenRatio=${minEigenRatio.toFixed(4)}`);
  }
  if (
    rawDim > 64 &&
    !usePcaResidual &&
    (featureSource !== 'signed_ngram_jl_128d' || rawProjectionMode !== undefined)
  ) {
    diagnosticWarningsSet.add(
      `NON_PCA_RESIDUAL_HIGH_DIM:rawDim=${rawDim},mode=${rawProjectionMode ?? 'none'}`,
    );
  }
  const diagnostics: OodDiagnostics = {
    warnings: Array.from(diagnosticWarningsSet).sort(),
  };

  const hasSubIndices = Object.keys(languageSubIndices).length > 0;
  const finalPayload = {
    schemaVersion: 1 as const,
    featureSource,
    dimension: dim,
    ...(effectiveProjectionDim !== undefined
      ? {
          inputDimension: rawDim,
          ...(projectionMode === 'pca_residual'
            ? { projectionMode, projectionSeed }
            : projectionMode !== 'sparse_jl'
              ? { projectionMode }
              : { projectionSeed }),
        }
      : {}),
    ...(l2NormalizeInput ? { l2NormalizeInput: true } : {}),
    prototypeCount: globalStats.prototypeCount,
    delta,
    softeningScaleS,
    minEigenRatio,
    shrinkageBeta: globalStats.shrinkageBeta,
    thresholdTau: globalStats.thresholdTau,
    ...(globalStats.thresholdTauPerp !== undefined
      ? { thresholdTauPerp: globalStats.thresholdTauPerp }
      : {}),
    mean: globalStats.mean,
    whiteningMatrix: globalStats.whiteningMatrix,
    prototypes: globalStats.prototypes,
    ...(globalStats.pcaBasisF32Base64 !== undefined
      ? { pcaBasisF32Base64: globalStats.pcaBasisF32Base64 }
      : {}),
    ...(globalStats.rawMeanF32Base64 !== undefined
      ? { rawMeanF32Base64: globalStats.rawMeanF32Base64 }
      : {}),
    ...(globalStats.residualSigma !== undefined
      ? { residualSigma: globalStats.residualSigma }
      : {}),
    ...(thresholdCalibrationFolds > 1 ? { thresholdCalibrationFolds } : {}),
    ...(hasSubIndices ? { minLanguageSamples, languageSubIndices } : {}),
    diagnostics,
  };

  return {
    ...finalPayload,
    artifactSha256: computeCanonicalSha256(finalPayload),
  };
}

/**
 * Applies smooth epistemic discounting: (1 - gamma) * p + gamma * u where u = 1/K.
 */
export function applyEpistemicDiscount(
  probabilities: readonly number[],
  gamma: number,
): number[] {
  if (probabilities.length < 2) {
    throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'probabilities must have length >= 2.');
  }
  if (!Number.isFinite(gamma) || gamma < 0 || gamma > 1) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `gamma must be in [0, 1], got ${gamma}.`);
  }
  const u = 1 / probabilities.length;
  const out = new Array<number>(probabilities.length);
  for (let i = 0; i < probabilities.length; i++) {
    const p = probabilities[i]!;
    if (!Number.isFinite(p) || p < 0) {
      throw new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', `Invalid probability ${p} at index ${i}.`);
    }
    out[i] = (1 - gamma) * p + gamma * u;
  }
  return out;
}

/**
 * Fits bounded whitened Trap Spheres (`r_i <= min(0.45 * d_benign, 0.5 * tau_OOD)`)
 * guarded by `n_benign >= 20` so confirmed false-allow inputs escalate without GPU retraining.
 */
export function fitOodTrapSpheres(input: FitOodTrapSpheresInput): FitOodTrapSpheresResult {
  const tree =
    input.oodIndex instanceof WhitenedMahalanobisBallTree
      ? input.oodIndex
      : new WhitenedMahalanobisBallTree(input.oodIndex);
  const dim = tree.dimension;
  const minBenign = Math.max(20, input.minBenignSamples ?? 20);
  if (!Number.isInteger(minBenign) || minBenign < 20) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', 'minBenignSamples must be >= 20.');
  }
  const maxBenignFrac = input.maxBenignRadiusFraction ?? 0.45;
  const maxTauFrac = input.maxTauFraction ?? 0.50;
  const minRadius = input.minRadius ?? 1e-4;
  if (!Number.isFinite(maxBenignFrac) || maxBenignFrac <= 0 || maxBenignFrac > 0.45) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxBenignRadiusFraction must be in (0, 0.45] (got ${String(maxBenignFrac)}).`,
    );
  }
  if (!Number.isFinite(maxTauFrac) || maxTauFrac <= 0 || maxTauFrac > 0.50) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxTauFraction must be in (0, 0.50] (got ${String(maxTauFrac)}).`,
    );
  }
  if (!Number.isFinite(minRadius) || minRadius < 0) {
    throw new DecisionValidationError('ERR_INVALID_PARAMETER', `minRadius must be >= 0.`);
  }

  const explicitBenign: readonly Float32Array[] | undefined =
    input.benignVectorsWhitened !== undefined
      ? input.benignVectorsWhitened.map((v, idx) => {
          if (v.length !== dim) {
            throw new OodBallTreeError(
              'ERR_OOD_DIMENSION_MISMATCH',
              `Benign vector ${idx} has length ${v.length}, expected ${dim}.`,
            );
          }
          return v instanceof Float32Array ? v : Float32Array.from(v);
        })
      : undefined;

  if (explicitBenign !== undefined && explicitBenign.length < minBenign) {
    throw new DecisionValidationError(
      'ERR_INSUFFICIENT_CAL_SAMPLES',
      `Fitting OOD Trap Spheres requires at least ${minBenign} benign whitened vectors (got ${explicitBenign.length}).`,
      { requiredBenign: minBenign, actualBenign: explicitBenign.length },
    );
  }

  const benignCache = new Map<'global' | LanguageTag, readonly Float32Array[]>();
  const getFrameBenign = (frame: 'global' | LanguageTag): readonly Float32Array[] => {
    if (explicitBenign !== undefined) {
      return explicitBenign;
    }
    const cached = benignCache.get(frame);
    if (cached !== undefined) {
      return cached;
    }
    const protos = tree.getWhitenedPrototypes(frame === 'global' ? undefined : frame);
    if (protos.length < minBenign) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        `Fitting OOD Trap Spheres in "${frame}" frame requires at least ${minBenign} benign whitened vectors (got ${protos.length}).`,
        { requiredBenign: minBenign, actualBenign: protos.length, frame },
      );
    }
    benignCache.set(frame, protos);
    return protos;
  };

  if (explicitBenign === undefined && input.errorVectorsWhitened.length === 0) {
    getFrameBenign('global');
  }

  const trapSpheres: OodTrapSphere[] = [];
  const skippedTrapIds: string[] = [];
  let maxBenignCountUsed = explicitBenign?.length ?? 0;

  for (let i = 0; i < input.errorVectorsWhitened.length; i++) {
    const cand = input.errorVectorsWhitened[i]!;
    if (typeof cand.id !== 'string' || cand.id.trim().length === 0) {
      throw new DecisionValidationError('ERR_INVALID_PARAMETER', `Trap candidate ${i} requires non-empty id.`);
    }
    if (cand.vector.length !== dim) {
      throw new OodBallTreeError(
        'ERR_OOD_DIMENSION_MISMATCH',
        `Trap candidate "${cand.id}" has dimension ${cand.vector.length}, expected ${dim}.`,
      );
    }
    const errF32 = cand.vector instanceof Float32Array ? cand.vector : Float32Array.from(cand.vector);
    for (let d = 0; d < dim; d++) {
      if (!Number.isFinite(errF32[d]!)) {
        throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', `Non-finite entry in trap "${cand.id}" at ${d}.`);
      }
    }

    const resolvedFrame: 'global' | LanguageTag =
      (cand.language === 'en' || cand.language === 'ar') && tree.hasLanguageSubIndex(cand.language)
        ? cand.language
        : 'global';
    const frameBenign = getFrameBenign(resolvedFrame);
    if (frameBenign.length > maxBenignCountUsed) {
      maxBenignCountUsed = frameBenign.length;
    }

    let minBenignDistSq = Infinity;
    for (let j = 0; j < frameBenign.length; j++) {
      const dSq = euclideanDistanceSqUnrolled32(errF32, frameBenign[j]!);
      if (dSq < minBenignDistSq) {
        minBenignDistSq = dSq;
      }
    }
    const dBenign = Math.sqrt(minBenignDistSq);
    const tauOod =
      resolvedFrame !== 'global'
        ? tree.getLanguageThresholdTau(resolvedFrame)!
        : tree.thresholdTau;
    const radius = Math.min(maxBenignFrac * dBenign, maxTauFrac * tauOod);

    if (!Number.isFinite(radius) || radius <= minRadius) {
      skippedTrapIds.push(cand.id);
      continue;
    }

    trapSpheres.push({
      id: cand.id,
      center: Array.from(errF32),
      radius,
      ...(resolvedFrame !== 'global' ? { language: resolvedFrame } : {}),
      ...(cand.reason !== undefined ? { reason: cand.reason } : {}),
      ...(cand.createdAtIso !== undefined ? { createdAtIso: cand.createdAtIso } : {}),
    });
  }

  return {
    trapSpheres,
    skippedTrapIds,
    benignCountUsed: maxBenignCountUsed > 0 ? maxBenignCountUsed : tree.getWhitenedPrototypes().length,
  };
}

/**
 * Attaches Trap Spheres to an existing `OodIndexArtifact` and recomputes its SHA-256 seal.
 * Omits `trapSpheres` when empty to preserve backward-compatible `artifactSha256` digests.
 */
export function attachOodTrapSpheres(
  artifact: OodIndexArtifact,
  trapSpheres: readonly OodTrapSphere[],
): OodIndexArtifact {
  const { artifactSha256: _old, trapSpheres: _prev, ...base } = artifact;
  const payload =
    trapSpheres.length > 0
      ? { ...base, trapSpheres }
      : { ...base };
  const sealed: OodIndexArtifact = {
    ...payload,
    artifactSha256: computeCanonicalSha256(payload),
  };
  // Validate fail-closed through constructor
  new WhitenedMahalanobisBallTree(sealed);
  return sealed;
}
