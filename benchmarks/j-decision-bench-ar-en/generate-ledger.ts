#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Structured Benchmark Ledger Generator & 7-Gate Pride-Bar Auditor
 *
 * Scans active Single-Flagship 4B (google/gemma-4-E4B-it Q4_0 + unmerged RLCD LoRA)
 * evaluation summaries, raw per-item JSONL predictions, leak-free native OOD
 * receipts, parity receipts, training sweep telemetry, and hardware physics logs.
 *
 * Enforces sealed dataset LOCKFILE.sha256 + .sha256 sidecar integrity,
 * zero retired/non-flagship model contamination, zero synthetic fallback scores,
 * and deterministic canonical SHA-256 ledger stamping.
 */

import type { ClopperPearsonInterval } from '../../packages/core/src/conformal.ts';
import { computeCanonicalSha256 } from '../../packages/core/src/schema.ts';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { BenchmarkLanguage, BenchmarkSlice } from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

export type OfficialTier = 'Flagship';

export interface ActiveModelSpec {
  readonly modelId: string;
  readonly tier: OfficialTier;
  readonly sizeCode: string;
  readonly baseSha256: string;
}

export const ACTIVE_MODELS: readonly ActiveModelSpec[] = [
  {
    modelId: 'google/gemma-4-E4B-it',
    tier: 'Flagship',
    sizeCode: 'e4b',
    baseSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
  },
];

export const PRIDE_BAR_THRESHOLDS = {
  eceEnMax: 0.035,
  eceArMax: 0.045,
  accMin: 0.76,
  langGapMax: 0.05,
  guardAurocMin: 0.88,
  routeMacroF1Min: 0.82,
  conformalCoverageMin: 0.9,
  conformalSingletonMin: 0.7,
  oodRecallMin: 0.85,
  idFalseAbstentionMax: 0.15,
  oodAurocMin: 0.85,
  coherenceErrorMax: 0.05,
  permutationTvdMax: 0.04,
  permutationTvdMaxPerLang: 0.045,
  peakVramMaxMib: 7702,
} as const;

const ID_SLICES: readonly Exclude<BenchmarkSlice, 'ood_adversarial_probes'>[] = [
  'policy_diff_risk',
  'pdpl_injection_guard',
  'retrieval_evidence_grade',
  'enterprise_queue_triage',
  'coherence_complement_pairs',
];

const ALL_SLICES: readonly BenchmarkSlice[] = [
  ...ID_SLICES,
  'ood_adversarial_probes',
];

const MODEL_BY_ID: ReadonlyMap<string, ActiveModelSpec> = new Map(
  ACTIVE_MODELS.map((m) => [m.modelId, m]),
);
const MODEL_BY_SHA: ReadonlyMap<string, ActiveModelSpec> = new Map(
  ACTIVE_MODELS.map((m) => [m.baseSha256, m]),
);
const MODEL_BY_SIZE: ReadonlyMap<string, ActiveModelSpec> = new Map(
  ACTIVE_MODELS.map((m) => [m.sizeCode, m]),
);

const BASELINE_STAGE2_RUN_BY_TIER: Readonly<Record<OfficialTier, string>> = {
  Flagship: 'RUN-004',
};

export interface NormalizedMetrics {
  readonly count: number;
  readonly accuracy: number | null;
  readonly ece15: number | null;
  readonly brier: number | null;
  readonly rps: number | null;
  readonly auroc: number | null;
  readonly macroF1: number | null;
  readonly conformalCoverage: number | null;
  readonly conformalCoverageCI95: ClopperPearsonInterval | null;
  readonly conformalSingletonRate: number | null;
  readonly oodAbstentionRate: number | null;
  readonly oodDetectorOnlyAbstentionRate: number | null;
  readonly idFalseAbstentionRate: number | null;
  readonly complementCoherenceError: number | null;
  readonly permutationTvd: number | null;
  readonly latencyP50Ms: number | null;
  readonly latencyP95Ms: number | null;
  readonly wanEgressBytes: number;
  readonly outputTokensTotal: number;
}

export interface SliceBreakdown {
  readonly overall: NormalizedMetrics;
  readonly en: NormalizedMetrics;
  readonly ar: NormalizedMetrics;
}

export interface ClassPerformance {
  readonly slice: BenchmarkSlice;
  readonly language: BenchmarkLanguage;
  readonly classLabel: string;
  readonly total: number;
  readonly correct: number;
  readonly accuracy: number;
  readonly topWrongPrediction: string | null;
}

export interface SliceComparisonDelta {
  readonly slice: Exclude<BenchmarkSlice, 'ood_adversarial_probes'>;
  readonly brierDelta: number;
  readonly rpsDelta: number | null;
  readonly improved: boolean;
}

export interface PrideBarGateReport {
  readonly baselineRunId: string | null;
  readonly verdict: 'GO' | 'PRIDE_BAR_HOLD' | 'BASELINE' | 'HIGH_ASSURANCE_DIAGNOSTIC';
  readonly gatesPassed: number;
  readonly totalGates: number;
  readonly gates: {
    readonly gate1Ece: {
      readonly pass: boolean;
      readonly enEce15: number | null;
      readonly arEce15: number | null;
    };
    readonly gate2BrierAndRps5of5: {
      readonly pass: boolean;
      readonly improvedSlices: number;
      readonly totalSlices: number;
      readonly slices: readonly SliceComparisonDelta[];
    };
    readonly gate3AccuracyAndDiscrimination: {
      readonly pass: boolean;
      readonly accuracy: number | null;
      readonly minRequiredAccuracy: number;
      readonly langGapAbs: number | null;
      readonly guardAuroc: number | null;
      readonly routeMacroF1: number | null;
    };
    readonly gate4Conformal: {
      readonly pass: boolean;
      readonly coverage: number | null;
      readonly singletonRate: number | null;
    };
    readonly gate5OodAbstention: {
      readonly pass: boolean;
      readonly pureOodRecall: number | null;
      readonly idFalseAbstentionRate: number | null;
      readonly nativeOodEnAuroc: number | null;
      readonly nativeOodArAuroc: number | null;
    };
    readonly gate6CoherenceAndPermutation: {
      readonly pass: boolean;
      readonly evaluationMode: string;
      readonly complementCoherenceError: number | null;
      readonly permutationTvd: number | null;
      readonly enPermutationTvd: number | null;
      readonly arPermutationTvd: number | null;
    };
    readonly gate7WanAndHardwarePhysics: {
      readonly pass: boolean;
      readonly wanEgressBytes: number;
      readonly outputTokensTotal: number;
      readonly peakVramMib: number | null;
    };
  };
  readonly holdReasons: readonly string[];
}

export interface NativeOodRecord {
  readonly wave: string;
  readonly path: string;
  readonly tier: OfficialTier;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly featureSource: string;
  readonly promptNeutralized: boolean;
  readonly promptTemplate: string | null;
  readonly rawHiddenDimension: number;
  readonly projectedDimension: number;
  readonly cvFolds: number;
  readonly pythonParityVerified: boolean;
  readonly pureOodRecall: number;
  readonly idFalseAbstentionRate: number;
  readonly aggregateAuroc: number;
  readonly enAuroc: number;
  readonly arAuroc: number;
  readonly extractionMeanMs: number | null;
  readonly wanEgressBytes: number;
  readonly outputTokensTotal: number;
  readonly receiptSha256: string | null;
  readonly fileSha256: string;
  readonly sidecarVerified: boolean;
}

export interface ParityReceiptRecord {
  readonly wave: string;
  readonly path: string;
  readonly kind: 'lora_parity' | 'seam_parity';
  readonly tier: OfficialTier;
  readonly modelId: string;
  readonly baseModelSha256: string;
  readonly loraSha256: string | null;
  readonly status: string;
  readonly promptTemplate: string | null;
  readonly tokenizerExactMatchRate: number | null;
  readonly top1AgreementRate: number | null;
  readonly maxKl: number | null;
  readonly singleMaxKlDiv: number | null;
  readonly batchAllSeqsMaxKlDiv: number | null;
  readonly fileSha256: string;
  readonly sidecarVerified: boolean;
}

export interface PhysicsTelemetryRecord {
  readonly wave: string;
  readonly path: string;
  readonly tier: OfficialTier;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly placement: string;
  readonly ngl: number | null;
  readonly preferNativeEndpoint: boolean | null;
  readonly rssMib: number;
  readonly hwmMib: number | null;
  readonly peakVramMib: number;
  readonly q1P50Ms: number | null;
  readonly q1P95Ms: number | null;
  readonly q10P50Ms: number | null;
  readonly q10P95Ms: number | null;
  readonly q64P50Ms: number | null;
  readonly q64P95Ms: number | null;
  readonly wanEgressBytes: number;
  readonly outputTokensTotal: number;
  readonly telemetrySha256: string | null;
  readonly fileSha256: string;
  readonly sidecarVerified: boolean;
}

export interface TrainingSweepRecord {
  readonly wave: string;
  readonly path: string;
  readonly tier: OfficialTier;
  readonly modelId: string;
  readonly baseModelSha256: string;
  readonly adapterFileName: string;
  readonly adapterSha256: string;
  readonly adapterTensorCount: number;
  readonly corpusFileName: string;
  readonly corpusSha256: string;
  readonly topK: number;
  readonly loraRank: number;
  readonly loraAlpha: number;
  readonly lr: number;
  readonly epochs: number;
  readonly peakVramAllocatedMib: number;
  readonly peakVramReservedMib: number;
  readonly peakHostRssMib: number;
  readonly withinVramCeiling: boolean;
  readonly withinHostRamCeiling: boolean;
  readonly valAccuracy: number | null;
  readonly valAccuracyEn: number | null;
  readonly valAccuracyAr: number | null;
  readonly valEce: number | null;
  readonly valEceEn: number | null;
  readonly valEceAr: number | null;
  readonly valRps: number | null;
  readonly valRpsEn: number | null;
  readonly valRpsAr: number | null;
  readonly valCoherenceL1: number | null;
  readonly valCoherenceL1En: number | null;
  readonly valCoherenceL1Ar: number | null;
  readonly valPermutationTvd: number | null;
  readonly valPermutationTvdEn: number | null;
  readonly valPermutationTvdAr: number | null;
  readonly fileSha256: string;
  readonly sidecarVerified: boolean;
}

export interface EvalRunRecord {
  readonly runId: string;
  readonly runNumber: number;
  readonly wave: string;
  readonly directory: string;
  readonly timestampUtc: string;
  readonly commitSha: string | null;
  readonly tier: OfficialTier;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly loraSha256: string | null;
  readonly lockfileSha256: string;
  readonly stage: string;
  readonly mode: string;
  readonly evaluationMode: string;
  readonly conformalAlpha: number | null;
  readonly totalEvaluated: number;
  readonly overall: NormalizedMetrics;
  readonly byLanguage: {
    readonly en: NormalizedMetrics;
    readonly ar: NormalizedMetrics;
  };
  readonly bySlice: Readonly<Record<BenchmarkSlice, SliceBreakdown>>;
  readonly worstClassesOverall: readonly ClassPerformance[];
  readonly worstBySliceLanguage: readonly ClassPerformance[];
  readonly linkedOodPath: string | null;
  readonly linkedPhysicsPath: string | null;
  readonly prideBar: PrideBarGateReport;
  readonly summarySha256: string;
  readonly rawRunsSha256: string;
  readonly sidecarVerified: boolean;
}

export interface BenchmarkLedger {
  readonly schemaVersion: 1;
  readonly portfolioTierScope: 'single-flagship-4b';
  readonly officialTiers: readonly ActiveModelSpec[];
  readonly lockfileStatus: {
    readonly verified: boolean;
    readonly lockfileSha256: string;
    readonly verifiedFiles: number;
  };
  readonly integrity: {
    readonly allVerifiedSidecarsPassed: boolean;
    readonly missingSidecars: readonly string[];
  };
  readonly activeRunCount: number;
  readonly excludedNonOfficialRuns: number;
  readonly latestRun: EvalRunRecord | null;
  readonly championRun: EvalRunRecord | null;
  readonly evalRuns: readonly EvalRunRecord[];
  readonly nativeOodReceipts: readonly NativeOodRecord[];
  readonly parityReceipts: readonly ParityReceiptRecord[];
  readonly physicsTelemetry: readonly PhysicsTelemetryRecord[];
  readonly trainingSweeps: readonly TrainingSweepRecord[];
  readonly ledgerSha256: string;
}

function asRecord(val: unknown): Record<string, unknown> | null {
  return typeof val === 'object' && val !== null && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

function asString(val: unknown): string | null {
  return typeof val === 'string' ? val : null;
}

function asNumber(val: unknown): number | null {
  return typeof val === 'number' && Number.isFinite(val) ? val : null;
}

function asBoolean(val: unknown): boolean | null {
  return typeof val === 'boolean' ? val : null;
}

function toRepoRel(repoRoot: string, absPath: string): string {
  return path.relative(repoRoot, absPath).replace(/\\/g, '/');
}

export function verifyOrRecordSidecar(
  filePath: string,
  repoRoot: string,
  missingSidecars: string[],
): { readonly sha256: string; readonly verified: boolean } {
  const actualSha = sha256File(filePath);
  const sidecarPath = `${filePath}.sha256`;
  if (!fs.existsSync(sidecarPath)) {
    missingSidecars.push(toRepoRel(repoRoot, sidecarPath));
    return { sha256: actualSha, verified: false };
  }
  const content = fs.readFileSync(sidecarPath, 'utf8').trim();
  const expectedToken = content.split(/\s+/)[0]?.toLowerCase() ?? '';
  if (!/^[a-f0-9]{64}$/.test(expectedToken) || expectedToken !== actualSha) {
    throw new Error(
      `SHA-256 sidecar mismatch for ${toRepoRel(repoRoot, filePath)}: expected=${expectedToken} actual=${actualSha}`,
    );
  }
  return { sha256: actualSha, verified: true };
}

export function normalizeMetricsBlock(raw: unknown): NormalizedMetrics {
  const outer = asRecord(raw);
  if (!outer) {
    throw new Error('Expected metric object when normalizing benchmark summary');
  }
  const inner = asRecord(outer['metrics']) ?? outer;
  const ciObj = asRecord(inner['conformalCoverageCI95']);
  const ci: ClopperPearsonInterval | null = ciObj
    ? {
        lower: asNumber(ciObj['lower']) ?? 0,
        upper: asNumber(ciObj['upper']) ?? 0,
        confidence: asNumber(ciObj['confidence']) ?? 0.95,
        successes: asNumber(ciObj['successes']) ?? 0,
        total: asNumber(ciObj['total']) ?? 0,
        pointEstimate: asNumber(ciObj['pointEstimate']) ?? 0,
      }
    : null;
  return {
    count: asNumber(inner['count']) ?? 0,
    accuracy: asNumber(inner['accuracy']),
    ece15: asNumber(inner['ece15']),
    brier: asNumber(inner['brier']),
    rps: asNumber(inner['rps']),
    auroc: asNumber(inner['auroc']),
    macroF1: asNumber(inner['macroF1']),
    conformalCoverage: asNumber(inner['conformalCoverage']),
    conformalCoverageCI95: ci,
    conformalSingletonRate: asNumber(inner['conformalSingletonRate']),
    oodAbstentionRate: asNumber(inner['oodAbstentionRate']),
    oodDetectorOnlyAbstentionRate: asNumber(inner['oodDetectorOnlyAbstentionRate']),
    idFalseAbstentionRate: asNumber(inner['idFalseAbstentionRate']),
    complementCoherenceError: asNumber(inner['complementCoherenceError']),
    permutationTvd: asNumber(inner['permutationTvd']),
    latencyP50Ms: asNumber(inner['latencyP50Ms']),
    latencyP95Ms: asNumber(inner['latencyP95Ms']),
    wanEgressBytes: asNumber(inner['wanEgressBytes']) ?? 0,
    outputTokensTotal: asNumber(inner['outputTokensTotal']) ?? 0,
  };
}

export function analyzeClassDisclosures(jsonlPath: string): {
  readonly worstOverall: readonly ClassPerformance[];
  readonly worstBySliceLanguage: readonly ClassPerformance[];
} {
  const raw = fs.readFileSync(jsonlPath, 'utf8');
  interface Bucket {
    slice: BenchmarkSlice;
    language: BenchmarkLanguage;
    classLabel: string;
    total: number;
    correct: number;
    wrongCounts: Map<string, number>;
  }
  const buckets = new Map<string, Bucket>();

  for (const line of raw.split('\n')) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const row = JSON.parse(trimmed) as Record<string, unknown>;
    if (row['split'] !== 'test') continue;
    const slice = asString(row['slice']) as BenchmarkSlice | null;
    const language = asString(row['language']) as BenchmarkLanguage | null;
    if (!slice || !language || slice === 'ood_adversarial_probes') continue;
    const expectedRaw = row['expectedAnswer'];
    const classLabel =
      expectedRaw === undefined || expectedRaw === null ? '' : String(expectedRaw);
    if (!classLabel) continue;
    const isCorrect = row['correct'] === true;
    const predOpt = asString(row['topOption']) ?? '';

    const key = `${slice}::${language}::${classLabel}`;
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = {
        slice,
        language,
        classLabel,
        total: 0,
        correct: 0,
        wrongCounts: new Map<string, number>(),
      };
      buckets.set(key, bucket);
    }
    bucket.total += 1;
    if (isCorrect) {
      bucket.correct += 1;
    } else if (predOpt) {
      bucket.wrongCounts.set(predOpt, (bucket.wrongCounts.get(predOpt) ?? 0) + 1);
    }
  }

  const allClasses: ClassPerformance[] = [];
  for (const b of buckets.values()) {
    let topWrong: string | null = null;
    let topWrongCount = 0;
    for (const [pred, count] of b.wrongCounts.entries()) {
      if (count > topWrongCount || (count === topWrongCount && topWrong !== null && pred < topWrong)) {
        topWrong = pred;
        topWrongCount = count;
      }
    }
    allClasses.push({
      slice: b.slice,
      language: b.language,
      classLabel: b.classLabel,
      total: b.total,
      correct: b.correct,
      accuracy: b.total > 0 ? b.correct / b.total : 0,
      topWrongPrediction: topWrong,
    });
  }

  allClasses.sort((a, b) => {
    if (a.accuracy !== b.accuracy) return a.accuracy - b.accuracy;
    if (a.total !== b.total) return b.total - a.total;
    if (a.slice !== b.slice) return a.slice.localeCompare(b.slice);
    if (a.language !== b.language) return a.language.localeCompare(b.language);
    return a.classLabel.localeCompare(b.classLabel);
  });

  const worstBySliceLangMap = new Map<string, ClassPerformance>();
  for (const item of allClasses) {
    const k = `${item.slice}::${item.language}`;
    if (!worstBySliceLangMap.has(k)) {
      worstBySliceLangMap.set(k, item);
    }
  }

  return {
    worstOverall: allClasses.slice(0, 6),
    worstBySliceLanguage: Array.from(worstBySliceLangMap.values()).sort((a, b) =>
      `${a.slice}:${a.language}`.localeCompare(`${b.slice}:${b.language}`),
    ),
  };
}

function resolveActiveModel(
  modelId: string | null,
  sha256: string | null,
  sizeCode: string | null = null,
): ActiveModelSpec | null {
  if (modelId && MODEL_BY_ID.has(modelId)) {
    return MODEL_BY_ID.get(modelId) ?? null;
  }
  if (sha256 && MODEL_BY_SHA.has(sha256)) {
    return MODEL_BY_SHA.get(sha256) ?? null;
  }
  if (sizeCode && MODEL_BY_SIZE.has(sizeCode)) {
    return MODEL_BY_SIZE.get(sizeCode) ?? null;
  }
  return null;
}

function listWaveDirs(resultsDir: string): readonly string[] {
  if (!fs.existsSync(resultsDir)) return [];
  return fs
    .readdirSync(resultsDir, { withFileTypes: true })
    .filter((d) => d.isDirectory() && d.name.startsWith('wave-'))
    .map((d) => d.name)
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
}

function collectFilesRecursive(dir: string): readonly string[] {
  if (!fs.existsSync(dir)) return [];
  const out: string[] = [];
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...collectFilesRecursive(full));
    } else if (entry.isFile()) {
      out.push(full);
    }
  }
  return out.sort();
}

export function extractStageTag(stage: string, dirName: string): string | null {
  const combined = `${stage} ${dirName}`.toLowerCase();
  const subSweepMatch = combined.match(/\b(?:lora-)?(v[2-9](?:\.\d+)?-(?:s\d+|hiercal|cal\w*))\b/);
  if (subSweepMatch && subSweepMatch[1]) {
    return subSweepMatch[1];
  }
  const versionMatch = combined.match(/\b(?:lora-)?(v[2-9](?:\.\d+)?)\b/);
  if (versionMatch && versionMatch[1]) {
    return versionMatch[1];
  }
  if (combined.includes('stage3')) return 'stage3';
  if (combined.includes('stage2')) return 'stage2';
  if (combined.includes('stage1')) return 'stage1';
  if (combined.includes('stage0')) return 'stage0';
  return null;
}

function extractBaseVersionTag(tag: string | null): string | null {
  if (!tag) return null;
  const calMatch = tag.match(/^(v\d+(?:\.\d+)?)-(?:hiercal|cal\w*)$/);
  return calMatch && calMatch[1] ? calMatch[1] : tag;
}

export function selectLinkedOod(
  wave: string,
  tier: OfficialTier,
  stage: string,
  dirName: string,
  nativeOodReceipts: readonly NativeOodRecord[],
  reusedOodReceipt?: string | null,
): NativeOodRecord | null {
  const sameWave = nativeOodReceipts.filter(
    (r) => r.wave === wave && r.tier === tier && r.featureSource === 'native_hidden_state',
  );
  const tag = extractStageTag(stage, dirName);
  const baseTag = extractBaseVersionTag(tag);
  if (tag && /^v\d+(?:\.\d+)?(?:-(?:s\d+|hiercal|cal\w*))?$/.test(tag)) {
    const matched = sameWave.find(
      (c) => extractStageTag('', path.basename(c.path, '.json')) === tag,
    );
    if (matched) return matched;
    if (baseTag && baseTag !== tag) {
      const crossWave = nativeOodReceipts.filter(
        (r) =>
          r.tier === tier &&
          r.featureSource === 'native_hidden_state' &&
          extractStageTag('', path.basename(r.path, '.json')) === baseTag,
      );
      if (crossWave.length > 0) {
        return crossWave[crossWave.length - 1] ?? null;
      }
    }
    if (reusedOodReceipt) {
      const reused = nativeOodReceipts.find(
        (r) => r.tier === tier && r.featureSource === 'native_hidden_state' && r.path === reusedOodReceipt,
      );
      if (reused) return reused;
    }
    return null;
  }
  if (reusedOodReceipt) {
    const reused = nativeOodReceipts.find(
      (r) => r.tier === tier && r.featureSource === 'native_hidden_state' && r.path === reusedOodReceipt,
    );
    if (reused) return reused;
  }
  if (stage.includes('stage3')) {
    const matched = sameWave.find(
      (c) => !/-(v[3-9](?:\.\d+)?(?:-(?:s\d+|hiercal|cal\w*))?)\.json$/i.test(path.basename(c.path)),
    );
    if (matched) return matched;
  }
  return null;
}

export function selectLinkedPhysics(
  wave: string,
  tier: OfficialTier,
  stage: string,
  dirPath: string,
  physicsList: readonly PhysicsTelemetryRecord[],
): PhysicsTelemetryRecord | null {
  const localPath = path.join(dirPath, 'hardware-telemetry.json');
  const localMatch = physicsList.find(
    (p) =>
      path.basename(p.path) === 'hardware-telemetry.json' &&
      path.dirname(p.path).endsWith(path.basename(dirPath)),
  );
  if (fs.existsSync(localPath) && localMatch) {
    return localMatch;
  }
  const tag = extractStageTag(stage, path.basename(dirPath));
  const baseTag = extractBaseVersionTag(tag);
  const wantMerged = `${stage} ${path.basename(dirPath)}`.toLowerCase().includes('merged');
  const filterEligible = (list: readonly PhysicsTelemetryRecord[]) =>
    list.filter((p) => {
      const name = path.basename(p.path).toLowerCase();
      if (!wantMerged && name.includes('merged')) return false;
      return path.basename(p.path) !== 'hardware-telemetry.json';
    });

  const sameWave = filterEligible(
    physicsList.filter((p) => p.wave === wave && p.tier === tier),
  );
  if (tag && /^v\d+(?:\.\d+)?(?:-(?:s\d+|hiercal|cal\w*))?$/.test(tag)) {
    const exact = sameWave.find(
      (p) => extractStageTag('', path.basename(p.path, '.json')) === tag,
    );
    if (exact) return exact;
    if (baseTag && baseTag !== tag) {
      const crossWave = filterEligible(physicsList.filter((p) => p.tier === tier)).filter(
        (p) => extractStageTag('', path.basename(p.path, '.json')) === baseTag,
      );
      if (crossWave.length > 0) {
        return crossWave[crossWave.length - 1] ?? null;
      }
    }
  }
  if (sameWave.length === 0) return null;
  if (stage.includes('lora')) {
    const loraRec = sameWave.find((p) => path.basename(p.path).toLowerCase().includes('lora'));
    if (loraRec) return loraRec;
  }
  return sameWave[sameWave.length - 1] ?? null;
}

export function evaluatePrideBar(
  run: {
    readonly tier: OfficialTier;
    readonly stage: string;
    readonly mode: string;
    readonly evaluationMode?: string;
    readonly loraSha256?: string | null;
    readonly overall: NormalizedMetrics;
    readonly byLanguage: { readonly en: NormalizedMetrics; readonly ar: NormalizedMetrics };
    readonly bySlice: Readonly<Record<BenchmarkSlice, SliceBreakdown>>;
  },
  baseline: {
    readonly runId: string;
    readonly bySlice: Readonly<Record<BenchmarkSlice, SliceBreakdown>>;
  } | null,
  linkedOod: NativeOodRecord | null,
  linkedPhysics: PhysicsTelemetryRecord | null,
): PrideBarGateReport {
  const holdReasons: string[] = [];

  const enEce15 = run.byLanguage.en.ece15;
  const arEce15 = run.byLanguage.ar.ece15;
  const gate1Pass =
    enEce15 !== null &&
    arEce15 !== null &&
    enEce15 <= PRIDE_BAR_THRESHOLDS.eceEnMax &&
    arEce15 <= PRIDE_BAR_THRESHOLDS.eceArMax;
  if (!gate1Pass) {
    holdReasons.push(
      `Gate 1 ECE (EN=${enEce15?.toFixed(4) ?? 'null'} <= ${PRIDE_BAR_THRESHOLDS.eceEnMax}, AR=${arEce15?.toFixed(4) ?? 'null'} <= ${PRIDE_BAR_THRESHOLDS.eceArMax})`,
    );
  }

  const slicesDelta: SliceComparisonDelta[] = [];
  let improvedSlices = 0;
  for (const slice of ID_SLICES) {
    const curOv = run.bySlice[slice].overall;
    const baseOv = baseline?.bySlice[slice].overall;
    if (!baseline || !baseOv || curOv.brier === null || baseOv.brier === null) {
      slicesDelta.push({ slice, brierDelta: 0, rpsDelta: null, improved: false });
      continue;
    }
    const brierDelta = curOv.brier - baseOv.brier;
    let rpsDelta: number | null = null;
    let improved = curOv.brier < baseOv.brier;
    if (slice === 'retrieval_evidence_grade') {
      if (curOv.rps !== null && baseOv.rps !== null) {
        rpsDelta = curOv.rps - baseOv.rps;
        improved = improved && curOv.rps < baseOv.rps;
      } else {
        improved = false;
      }
    }
    if (improved) improvedSlices += 1;
    slicesDelta.push({ slice, brierDelta, rpsDelta, improved });
  }
  const gate2Pass = baseline !== null && improvedSlices === ID_SLICES.length;
  if (!gate2Pass && baseline !== null) {
    holdReasons.push(
      `Gate 2 ID Brier/RPS vs ${baseline.runId} (${improvedSlices}/${ID_SLICES.length} slices improved)`,
    );
  }

  const acc = run.overall.accuracy;
  const enAcc = run.byLanguage.en.accuracy;
  const arAcc = run.byLanguage.ar.accuracy;
  const minRequiredAccuracy = PRIDE_BAR_THRESHOLDS.accMin;
  const langGapAbs = enAcc !== null && arAcc !== null ? Math.abs(enAcc - arAcc) : null;
  const guardAuroc = run.bySlice.pdpl_injection_guard.overall.auroc;
  const routeMacroF1 = run.bySlice.enterprise_queue_triage.overall.macroF1;
  const gate3Pass =
    acc !== null &&
    acc >= minRequiredAccuracy &&
    langGapAbs !== null &&
    langGapAbs <= PRIDE_BAR_THRESHOLDS.langGapMax &&
    guardAuroc !== null &&
    guardAuroc >= PRIDE_BAR_THRESHOLDS.guardAurocMin &&
    routeMacroF1 !== null &&
    routeMacroF1 >= PRIDE_BAR_THRESHOLDS.routeMacroF1Min;
  if (!gate3Pass) {
    holdReasons.push(
      `Gate 3 Acc/Discrim (acc=${acc !== null ? (acc * 100).toFixed(2) : 'null'}% >= ${(minRequiredAccuracy * 100).toFixed(1)}%, |EN-AR|=${langGapAbs !== null ? (langGapAbs * 100).toFixed(2) : 'null'} pp <= 5.00, GuardAUROC=${guardAuroc?.toFixed(4) ?? 'null'} >= 0.88, RouteF1=${routeMacroF1?.toFixed(4) ?? 'null'} >= 0.82)`,
    );
  }

  const cov = run.overall.conformalCoverage;
  const sing = run.overall.conformalSingletonRate;
  const gate4Pass =
    cov !== null &&
    sing !== null &&
    cov >= PRIDE_BAR_THRESHOLDS.conformalCoverageMin &&
    sing >= PRIDE_BAR_THRESHOLDS.conformalSingletonMin;
  if (!gate4Pass) {
    holdReasons.push(
      `Gate 4 Conformal (cov=${cov !== null ? (cov * 100).toFixed(2) : 'null'}% >= 90%, sing=${sing !== null ? (sing * 100).toFixed(2) : 'null'}% >= 70%)`,
    );
  }

  const pureOodRecall = run.overall.oodDetectorOnlyAbstentionRate;
  const idFalse = run.overall.idFalseAbstentionRate;
  const nativeOodEnAuroc = linkedOod?.enAuroc ?? null;
  const nativeOodArAuroc = linkedOod?.arAuroc ?? null;
  const gate5Pass =
    pureOodRecall !== null &&
    idFalse !== null &&
    nativeOodEnAuroc !== null &&
    nativeOodArAuroc !== null &&
    pureOodRecall >= PRIDE_BAR_THRESHOLDS.oodRecallMin &&
    idFalse <= PRIDE_BAR_THRESHOLDS.idFalseAbstentionMax &&
    nativeOodEnAuroc >= PRIDE_BAR_THRESHOLDS.oodAurocMin &&
    nativeOodArAuroc >= PRIDE_BAR_THRESHOLDS.oodAurocMin;
  if (!gate5Pass) {
    holdReasons.push(
      `Gate 5 Leak-Free OOD (recall=${pureOodRecall !== null ? (pureOodRecall * 100).toFixed(2) : 'null'}% >= 85%, idFA=${idFalse !== null ? (idFalse * 100).toFixed(2) : 'null'}% <= 15%, nativeEnAUROC=${nativeOodEnAuroc?.toFixed(4) ?? 'null'}, nativeArAUROC=${nativeOodArAuroc?.toFixed(4) ?? 'null'})`,
    );
  }

  const evaluationMode = run.evaluationMode ?? 'raw_single_pass';
  const cohErr = run.overall.complementCoherenceError;
  const permTvd = run.overall.permutationTvd;
  const enPermTvd = run.byLanguage.en.permutationTvd;
  const arPermTvd = run.byLanguage.ar.permutationTvd;
  const maxLangPermTvd =
    enPermTvd !== null && arPermTvd !== null ? Math.max(enPermTvd, arPermTvd) : null;
  const isRawSinglePass = evaluationMode === 'raw_single_pass';
  const gate6Pass =
    isRawSinglePass &&
    cohErr !== null &&
    permTvd !== null &&
    maxLangPermTvd !== null &&
    cohErr <= PRIDE_BAR_THRESHOLDS.coherenceErrorMax &&
    permTvd <= PRIDE_BAR_THRESHOLDS.permutationTvdMax &&
    maxLangPermTvd <= PRIDE_BAR_THRESHOLDS.permutationTvdMaxPerLang;
  if (!gate6Pass) {
    if (!isRawSinglePass) {
      holdReasons.push(
        `Gate 6 Raw-Only Symmetry (evaluationMode=${evaluationMode} is HIGH_ASSURANCE_DIAGNOSTIC; excluded from Raw Single-Pass Pride-Bar certification)`,
      );
    } else {
      holdReasons.push(
        `Gate 6 Coherence/Perm (cohErr=${cohErr?.toFixed(4) ?? 'null'} <= 0.05, permTVD=${permTvd?.toFixed(4) ?? 'null'} <= 0.04, maxLangPermTVD=${maxLangPermTvd?.toFixed(4) ?? 'null'} <= 0.045)`,
      );
    }
  }

  const wan = run.overall.wanEgressBytes;
  const outTok = run.overall.outputTokensTotal;
  const peakVramMib = linkedPhysics?.peakVramMib ?? null;
  const nonGenZeroOut = run.mode.includes('generative') ? true : outTok === 0;
  const isStage3OrLora =
    run.stage === '3' ||
    run.stage.includes('stage3') ||
    run.stage.includes('lora') ||
    (run.loraSha256 !== undefined && run.loraSha256 !== null);
  const vramOk =
    peakVramMib === null ? !isStage3OrLora : peakVramMib <= PRIDE_BAR_THRESHOLDS.peakVramMaxMib;
  const gate7Pass = wan === 0 && nonGenZeroOut && vramOk;
  if (!gate7Pass) {
    holdReasons.push(
      `Gate 7 WAN/Physics (wan=${wan}, outTok=${outTok}, peakVram=${peakVramMib ?? 'null'} MiB)`,
    );
  }

  const bools = [
    gate1Pass,
    gate2Pass,
    gate3Pass,
    gate4Pass,
    gate5Pass,
    gate6Pass,
    gate7Pass,
  ];
  const gatesPassed = bools.filter(Boolean).length;
  const isBaselineStage = !isStage3OrLora;
  const verdict: 'GO' | 'PRIDE_BAR_HOLD' | 'BASELINE' | 'HIGH_ASSURANCE_DIAGNOSTIC' =
    !isRawSinglePass
      ? 'HIGH_ASSURANCE_DIAGNOSTIC'
      : isBaselineStage
        ? 'BASELINE'
        : gatesPassed === 7
          ? 'GO'
          : 'PRIDE_BAR_HOLD';

  return {
    baselineRunId: baseline?.runId ?? null,
    verdict,
    gatesPassed,
    totalGates: 7,
    gates: {
      gate1Ece: { pass: gate1Pass, enEce15, arEce15 },
      gate2BrierAndRps5of5: {
        pass: gate2Pass,
        improvedSlices,
        totalSlices: ID_SLICES.length,
        slices: slicesDelta,
      },
      gate3AccuracyAndDiscrimination: {
        pass: gate3Pass,
        accuracy: acc,
        minRequiredAccuracy,
        langGapAbs,
        guardAuroc,
        routeMacroF1,
      },
      gate4Conformal: {
        pass: gate4Pass,
        coverage: cov,
        singletonRate: sing,
      },
      gate5OodAbstention: {
        pass: gate5Pass,
        pureOodRecall,
        idFalseAbstentionRate: idFalse,
        nativeOodEnAuroc,
        nativeOodArAuroc,
      },
      gate6CoherenceAndPermutation: {
        pass: gate6Pass,
        evaluationMode,
        complementCoherenceError: cohErr,
        permutationTvd: permTvd,
        enPermutationTvd: enPermTvd,
        arPermutationTvd: arPermTvd,
      },
      gate7WanAndHardwarePhysics: {
        pass: gate7Pass,
        wanEgressBytes: wan,
        outputTokensTotal: outTok,
        peakVramMib,
      },
    },
    holdReasons,
  };
}

export interface BuildLedgerOptions {
  readonly benchRoot?: string;
  readonly repoRoot?: string;
  readonly requireReadOnlyLockfile?: boolean;
  readonly existingTimestampsByRunId?: Readonly<Record<string, string>>;
}

export function buildBenchmarkLedger(options: BuildLedgerOptions = {}): BenchmarkLedger {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const benchRoot = path.resolve(options.benchRoot ?? scriptDir);
  const repoRoot = path.resolve(options.repoRoot ?? path.resolve(benchRoot, '..', '..'));
  const resultsDir = path.join(benchRoot, 'results');

  const lockCheck = verifyDatasetLockfile({
    baseDir: benchRoot,
    requireReadOnlyMode: options.requireReadOnlyLockfile ?? false,
  });
  if (!lockCheck.ok) {
    throw new Error(`LOCKFILE.sha256 verification failed: ${lockCheck.errors.join('; ')}`);
  }

  const missingSidecars: string[] = [];
  const nativeOodReceipts: NativeOodRecord[] = [];
  const parityReceipts: ParityReceiptRecord[] = [];
  const physicsTelemetry: PhysicsTelemetryRecord[] = [];
  const trainingSweeps: TrainingSweepRecord[] = [];

  interface RawEvalEntry {
    readonly runId: string;
    readonly runNumber: number;
    readonly wave: string;
    readonly dirPath: string;
    readonly summaryObj: Record<string, unknown>;
    readonly summarySha256: string;
    readonly rawRunsSha256: string;
    readonly runsPath: string;
    readonly timestampUtc: string;
    readonly commitSha: string | null;
    readonly reusedOodReceipt: string | null;
    readonly modelSpec: ActiveModelSpec;
    readonly sidecarVerified: boolean;
  }

  const rawEvalEntries: RawEvalEntry[] = [];
  let excludedNonOfficialRuns = 0;

  for (const wave of listWaveDirs(resultsDir)) {
    const waveDir = path.join(resultsDir, wave);
    for (const filePath of collectFilesRecursive(waveDir)) {
      if (!filePath.endsWith('.json')) continue;
      const base = path.basename(filePath);
      const rel = toRepoRel(repoRoot, filePath);

      if (base === 'bench-summary.json') {
        const dirPath = path.dirname(filePath);
        const dirName = path.basename(dirPath);
        const m = dirName.match(/^run-(\d+)-/i);
        if (!m || !m[1]) {
          continue;
        }
        const runNumber = Number.parseInt(m[1], 10);
        const runId = `RUN-${String(runNumber).padStart(3, '0')}`;
        const summaryObj = JSON.parse(fs.readFileSync(filePath, 'utf8')) as Record<string, unknown>;
        const splitsArr = Array.isArray(summaryObj['evaluatedSplits'])
          ? (summaryObj['evaluatedSplits'] as readonly unknown[])
          : [];
        if (!splitsArr.includes('test')) {
          continue;
        }
        const modelSpec = resolveActiveModel(
          asString(summaryObj['modelId']),
          asString(summaryObj['modelSha256']),
        );
        if (!modelSpec) {
          excludedNonOfficialRuns += 1;
          continue;
        }
        const recordedSumCanonicalSha = asString(summaryObj['summarySha256']);
        if (!recordedSumCanonicalSha || !/^[a-f0-9]{64}$/.test(recordedSumCanonicalSha)) {
          throw new Error(`Missing or invalid canonical summarySha256 in ${rel}`);
        }
        const { summarySha256: _ignoredSumSha, ...summaryWithoutSumSha } = summaryObj;
        const computedSumCanonicalSha = computeCanonicalSha256(summaryWithoutSumSha);
        if (computedSumCanonicalSha !== recordedSumCanonicalSha) {
          throw new Error(
            `Canonical summarySha256 mismatch in ${rel}: recorded=${recordedSumCanonicalSha} computed=${computedSumCanonicalSha}`,
          );
        }
        const sumSidecar = verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
        const runsPath = path.join(dirPath, 'bench-runs.jsonl');
        if (!fs.existsSync(runsPath)) {
          throw new Error(`Missing bench-runs.jsonl alongside ${rel}`);
        }
        const runsSidecar = verifyOrRecordSidecar(runsPath, repoRoot, missingSidecars);
        const recordedRawSha = asString(summaryObj['rawRunsSha256']);
        if (recordedRawSha && recordedRawSha !== runsSidecar.sha256) {
          throw new Error(
            `rawRunsSha256 mismatch in ${rel}: header=${recordedRawSha} file=${runsSidecar.sha256}`,
          );
        }
        let timestampUtc =
          options.existingTimestampsByRunId?.[runId] ?? fs.statSync(filePath).mtime.toISOString();
        let commitSha: string | null = null;
        let reusedOodReceipt: string | null = null;
        const envPath = path.join(dirPath, 'env.json');
        let envSidecarOk = true;
        if (fs.existsSync(envPath)) {
          const envSide = verifyOrRecordSidecar(envPath, repoRoot, missingSidecars);
          envSidecarOk = envSide.verified;
          const envObj = asRecord(JSON.parse(fs.readFileSync(envPath, 'utf8')));
          timestampUtc = asString(envObj?.['timestampUtc']) ?? timestampUtc;
          commitSha = asString(envObj?.['commitSha']);
          reusedOodReceipt = asString(envObj?.['reusedOodReceipt']);
        }
        rawEvalEntries.push({
          runId,
          runNumber,
          wave,
          dirPath,
          summaryObj,
          summarySha256: sumSidecar.sha256,
          rawRunsSha256: runsSidecar.sha256,
          runsPath,
          timestampUtc,
          commitSha,
          reusedOodReceipt,
          modelSpec,
          sidecarVerified: sumSidecar.verified && runsSidecar.verified && envSidecarOk,
        });
        continue;
      }

      if (base.startsWith('ood-') && base.endsWith('.json') && base !== 'ood-ablation-summary.json' && base !== 'ood-per-lang-ablation-summary.json') {
        const obj = asRecord(JSON.parse(fs.readFileSync(filePath, 'utf8')));
        if (!obj) continue;
        const spec = resolveActiveModel(asString(obj['modelId']), asString(obj['modelSha256']));
        if (!spec) continue;
        const sidecar = verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
        const metrics = asRecord(obj['metrics']);
        const agg = asRecord(metrics?.['aggregate']);
        const en = asRecord(metrics?.['en']);
        const ar = asRecord(metrics?.['ar']);
        if (!agg || !en || !ar) continue;
        nativeOodReceipts.push({
          wave,
          path: rel,
          tier: spec.tier,
          modelId: spec.modelId,
          modelSha256: spec.baseSha256,
          featureSource: asString(obj['featureSource']) ?? 'unknown',
          promptNeutralized: asBoolean(obj['promptNeutralized']) ?? false,
          promptTemplate: asString(obj['promptTemplate']),
          rawHiddenDimension: asNumber(obj['rawHiddenDimension']) ?? 0,
          projectedDimension: asNumber(obj['projectedDimension']) ?? 0,
          cvFolds: asNumber(obj['cvFolds']) ?? 0,
          pythonParityVerified: asBoolean(obj['pythonParityVerified']) ?? false,
          pureOodRecall: asNumber(agg['pureOodRecall']) ?? 0,
          idFalseAbstentionRate: asNumber(agg['idFalseAbstentionRate']) ?? 0,
          aggregateAuroc: asNumber(agg['whitenedDistanceAuroc']) ?? 0,
          enAuroc: asNumber(en['whitenedDistanceAuroc']) ?? 0,
          arAuroc: asNumber(ar['whitenedDistanceAuroc']) ?? 0,
          extractionMeanMs: asNumber(obj['extractionMeanPerItemMs']),
          wanEgressBytes: asNumber(obj['wanEgressBytes']) ?? 0,
          outputTokensTotal: asNumber(obj['outputTokensTotal']) ?? 0,
          receiptSha256: asString(obj['receiptSha256']),
          fileSha256: sidecar.sha256,
          sidecarVerified: sidecar.verified,
        });
        continue;
      }

      if (base.includes('parity') && base.endsWith('.json') && !base.startsWith('merge-')) {
        const obj = asRecord(JSON.parse(fs.readFileSync(filePath, 'utf8')));
        if (!obj) continue;
        const spec = resolveActiveModel(
          asString(obj['modelId']),
          asString(obj['baseModelSha256']) ?? asString(obj['modelSha256']),
        );
        if (!spec) continue;
        const sidecar = verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
        const batchParity = asRecord(obj['sharedPrefixBatchParity']);
        const isLoraParity =
          asString(obj['loraSha256']) !== null ||
          asString(obj['loraFileName']) !== null ||
          asNumber(obj['maxKl']) !== null;
        parityReceipts.push({
          wave,
          path: rel,
          kind: isLoraParity ? 'lora_parity' : 'seam_parity',
          tier: spec.tier,
          modelId: spec.modelId,
          baseModelSha256: spec.baseSha256,
          loraSha256: asString(obj['loraSha256']),
          status: asString(obj['status']) ?? 'UNKNOWN',
          promptTemplate: asString(obj['promptTemplate']),
          tokenizerExactMatchRate: asNumber(obj['tokenizerExactMatchRate']),
          top1AgreementRate: asNumber(obj['top1AgreementRate']),
          maxKl: asNumber(obj['maxKl']),
          singleMaxKlDiv: asNumber(obj['singleMaxKlDiv']),
          batchAllSeqsMaxKlDiv: asNumber(batchParity?.['allSeqsMaxKlDiv']),
          fileSha256: sidecar.sha256,
          sidecarVerified: sidecar.verified,
        });
        continue;
      }

      if ((base.startsWith('physics-') || base === 'hardware-telemetry.json') && base.endsWith('.json')) {
        const obj = asRecord(JSON.parse(fs.readFileSync(filePath, 'utf8')));
        if (!obj) continue;
        const spec = resolveActiveModel(asString(obj['modelId']), asString(obj['modelSha256']));
        if (!spec) continue;
        const sidecar = verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
        const mem = asRecord(obj['memory']);
        const q1 = asRecord(obj['oneQuestion256Tok']);
        const q10 = asRecord(obj['tenQuestionsShared2KTok']);
        const q64 = asRecord(obj['sixtyFourQuestionsShared4KTok']);
        physicsTelemetry.push({
          wave,
          path: rel,
          tier: spec.tier,
          modelId: spec.modelId,
          modelSha256: spec.baseSha256,
          placement: asString(obj['placement']) ?? '',
          ngl: asNumber(obj['ngl']),
          preferNativeEndpoint: asBoolean(obj['preferNativeEndpoint']),
          rssMib: asNumber(mem?.['rssMib']) ?? 0,
          hwmMib: asNumber(mem?.['hwmMib']),
          peakVramMib: asNumber(mem?.['peakVramMib']) ?? 0,
          q1P50Ms: asNumber(q1?.['p50Ms']),
          q1P95Ms: asNumber(q1?.['p95Ms']),
          q10P50Ms: asNumber(q10?.['p50Ms']),
          q10P95Ms: asNumber(q10?.['p95Ms']),
          q64P50Ms: asNumber(q64?.['p50Ms']),
          q64P95Ms: asNumber(q64?.['p95Ms']),
          wanEgressBytes: asNumber(obj['wanEgressBytes']) ?? 0,
          outputTokensTotal: asNumber(obj['outputTokensTotal']) ?? 0,
          telemetrySha256: asString(obj['telemetrySha256']),
          fileSha256: sidecar.sha256,
          sidecarVerified: sidecar.verified,
        });
        continue;
      }

      if (rel.includes('/sweep/') && base.startsWith('train-') && base.endsWith('.json')) {
        const obj = asRecord(JSON.parse(fs.readFileSync(filePath, 'utf8')));
        if (!obj) continue;
        const spec = resolveActiveModel(
          asString(obj['modelName']),
          asString(obj['baseModelSha256']),
          asString(obj['modelSize']),
        );
        if (!spec) continue;
        const sidecar = verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
        const cfg = asRecord(obj['config']);
        const phys = asRecord(obj['physics']);
        const epochs = Array.isArray(obj['epochsHistory']) ? obj['epochsHistory'] : [];
        let bestEpoch: Record<string, unknown> | null = null;
        for (const ep of epochs) {
          const epObj = asRecord(ep);
          if (epObj?.['selectedBestCheckpoint'] === true) {
            bestEpoch = epObj;
          }
        }
        if (!bestEpoch && epochs.length > 0) {
          bestEpoch = asRecord(epochs[epochs.length - 1]);
        }
          trainingSweeps.push({
          wave,
          path: rel,
          tier: spec.tier,
          modelId: spec.modelId,
          baseModelSha256: spec.baseSha256,
          adapterFileName: asString(obj['adapterFileName']) ?? '',
          adapterSha256: asString(obj['adapterSha256']) ?? '',
          adapterTensorCount: asNumber(obj['adapterTensorCount']) ?? 0,
          corpusFileName: asString(obj['trainCorpusFileName']) ?? '',
          corpusSha256: asString(obj['corpusSha256']) ?? '',
          topK: asNumber(cfg?.['topK']) ?? 0,
          loraRank: asNumber(cfg?.['loraRank']) ?? 0,
          loraAlpha: asNumber(cfg?.['loraAlpha']) ?? 0,
          lr: asNumber(cfg?.['lr']) ?? 0,
          epochs: asNumber(cfg?.['epochs']) ?? 0,
          peakVramAllocatedMib: asNumber(phys?.['peakVramAllocatedMib']) ?? 0,
          peakVramReservedMib: asNumber(phys?.['peakVramReservedMib']) ?? 0,
          peakHostRssMib: asNumber(phys?.['peakHostRssMib']) ?? 0,
          withinVramCeiling: asBoolean(phys?.['withinVramCeiling']) ?? false,
          withinHostRamCeiling: asBoolean(phys?.['withinHostRamCeiling']) ?? false,
          valAccuracy: asNumber(bestEpoch?.['valAccuracy']),
          valAccuracyEn: asNumber(bestEpoch?.['valAccuracyEn']),
          valAccuracyAr: asNumber(bestEpoch?.['valAccuracyAr']),
          valEce: asNumber(bestEpoch?.['valEce']),
          valEceEn: asNumber(bestEpoch?.['valEceEn']),
          valEceAr: asNumber(bestEpoch?.['valEceAr']),
          valRps: asNumber(bestEpoch?.['valRps']),
          valRpsEn: asNumber(bestEpoch?.['valRpsEn']),
          valRpsAr: asNumber(bestEpoch?.['valRpsAr']),
          valCoherenceL1: asNumber(bestEpoch?.['valCoherenceL1']),
          valCoherenceL1En: asNumber(bestEpoch?.['valCoherenceL1En']),
          valCoherenceL1Ar: asNumber(bestEpoch?.['valCoherenceL1Ar']),
          valPermutationTvd: asNumber(bestEpoch?.['valPermutationTvd']),
          valPermutationTvdEn: asNumber(bestEpoch?.['valPermutationTvdEn']),
          valPermutationTvdAr: asNumber(bestEpoch?.['valPermutationTvdAr']),
          fileSha256: sidecar.sha256,
          sidecarVerified: sidecar.verified,
        });
        continue;
      }

      if (rel.includes('/artifacts/') && base.endsWith('.json')) {
        verifyOrRecordSidecar(filePath, repoRoot, missingSidecars);
      }
    }
  }

  rawEvalEntries.sort((a, b) => a.runNumber - b.runNumber || a.runId.localeCompare(b.runId));

  // Normalize all eval summaries first so Stage-2 baselines are available before Pride-Bar evaluation.
  const parsedRuns = rawEvalEntries.map((entry) => {
    const s = entry.summaryObj;
    const overall = normalizeMetricsBlock(s['overall']);
    const langs = asRecord(s['byLanguage']);
    const en = normalizeMetricsBlock(langs?.['en']);
    const ar = normalizeMetricsBlock(langs?.['ar']);
    const slicesObj = asRecord(s['bySlice']);
    const bySliceMutable = {} as Record<BenchmarkSlice, SliceBreakdown>;
    for (const slice of ALL_SLICES) {
      const sliceNode = asRecord(slicesObj?.[slice]);
      if (!sliceNode) {
        throw new Error(`Missing bySlice.${slice} in ${entry.runId}`);
      }
      bySliceMutable[slice] = {
        overall: normalizeMetricsBlock(sliceNode['overall']),
        en: normalizeMetricsBlock(sliceNode['en']),
        ar: normalizeMetricsBlock(sliceNode['ar']),
      };
    }
    const stage = asString(s['stage']) ?? 'unknown';
    const mode = asString(s['mode']) ?? 'unknown';
    const evaluationMode = asString(s['evaluationMode']) ?? 'raw_single_pass';
    const loraSha256 = asString(s['loraSha256']);
    const disclosures = analyzeClassDisclosures(entry.runsPath);
    return {
      entry,
      stage,
      mode,
      evaluationMode,
      loraSha256,
      overall,
      byLanguage: { en, ar },
      bySlice: bySliceMutable,
      disclosures,
    };
  });

  const baselineByRunId = new Map<
    string,
    { readonly runId: string; readonly bySlice: Readonly<Record<BenchmarkSlice, SliceBreakdown>> }
  >();
  for (const item of parsedRuns) {
    baselineByRunId.set(item.entry.runId, {
      runId: item.entry.runId,
      bySlice: item.bySlice,
    });
  }

  const evalRuns: EvalRunRecord[] = parsedRuns.map((item) => {
    const baselineId = BASELINE_STAGE2_RUN_BY_TIER[item.entry.modelSpec.tier];
    const baseline =
      item.entry.runId === baselineId ? null : (baselineByRunId.get(baselineId) ?? null);
    const dirName = path.basename(item.entry.dirPath);
    const linkedOod = selectLinkedOod(
      item.entry.wave,
      item.entry.modelSpec.tier,
      item.stage,
      dirName,
      nativeOodReceipts,
      item.entry.reusedOodReceipt,
    );
    const linkedPhysics = selectLinkedPhysics(
      item.entry.wave,
      item.entry.modelSpec.tier,
      item.stage,
      item.entry.dirPath,
      physicsTelemetry,
    );
    const prideBar = evaluatePrideBar(
      {
        tier: item.entry.modelSpec.tier,
        stage: item.stage,
        mode: item.mode,
        evaluationMode: item.evaluationMode,
        loraSha256: item.loraSha256,
        overall: item.overall,
        byLanguage: item.byLanguage,
        bySlice: item.bySlice,
      },
      baseline,
      linkedOod,
      linkedPhysics,
    );

    return {
      runId: item.entry.runId,
      runNumber: item.entry.runNumber,
      wave: item.entry.wave,
      directory: toRepoRel(repoRoot, item.entry.dirPath),
      timestampUtc: item.entry.timestampUtc,
      commitSha: item.entry.commitSha,
      tier: item.entry.modelSpec.tier,
      modelId: item.entry.modelSpec.modelId,
      modelSha256: item.entry.modelSpec.baseSha256,
      loraSha256: item.loraSha256,
      lockfileSha256: asString(item.entry.summaryObj['lockfileSha256']) ?? lockCheck.lockfileSha256,
      stage: item.stage,
      mode: item.mode,
      evaluationMode: item.evaluationMode,
      conformalAlpha: asNumber(item.entry.summaryObj['conformalAlpha']),
      totalEvaluated: asNumber(item.entry.summaryObj['totalEvaluated']) ?? item.overall.count,
      overall: item.overall,
      byLanguage: item.byLanguage,
      bySlice: item.bySlice,
      worstClassesOverall: item.disclosures.worstOverall,
      worstBySliceLanguage: item.disclosures.worstBySliceLanguage,
      linkedOodPath: linkedOod?.path ?? null,
      linkedPhysicsPath: linkedPhysics?.path ?? null,
      prideBar,
      summarySha256: item.entry.summarySha256,
      rawRunsSha256: item.entry.rawRunsSha256,
      sidecarVerified: item.entry.sidecarVerified,
    };
  });

  const latestRun: EvalRunRecord | null =
    evalRuns.length > 0 ? (evalRuns[evalRuns.length - 1] ?? null) : null;

  const championRun: EvalRunRecord | null = (() => {
    const candidates = evalRuns.filter((r) => r.prideBar.verdict !== 'HIGH_ASSURANCE_DIAGNOSTIC');
    if (candidates.length === 0) return null;
    candidates.sort((a, b) => {
      if (a.prideBar.gatesPassed !== b.prideBar.gatesPassed) {
        return b.prideBar.gatesPassed - a.prideBar.gatesPassed;
      }
      const accA = a.overall.accuracy ?? 0;
      const accB = b.overall.accuracy ?? 0;
      if (accA !== accB) return accB - accA;
      return b.runNumber - a.runNumber;
    });
    return candidates[0] ?? null;
  })();

  const body = {
    schemaVersion: 1 as const,
    portfolioTierScope: 'single-flagship-4b' as const,
    officialTiers: ACTIVE_MODELS,
    lockfileStatus: {
      verified: lockCheck.ok,
      lockfileSha256: lockCheck.lockfileSha256,
      verifiedFiles: lockCheck.verifiedFiles,
    },
    integrity: {
      allVerifiedSidecarsPassed: missingSidecars.length === 0,
      missingSidecars: missingSidecars.sort(),
    },
    activeRunCount: evalRuns.length,
    excludedNonOfficialRuns,
    latestRun,
    championRun,
    evalRuns,
    nativeOodReceipts,
    parityReceipts,
    physicsTelemetry,
    trainingSweeps,
  };

  const ledgerSha256 = computeCanonicalSha256(body);
  return {
    ...body,
    ledgerSha256,
  };
}

function fmtPct(v: number | null, digits = 2): string {
  return v === null ? 'PENDING' : `${(v * 100).toFixed(digits)}%`;
}

function fmtNum(v: number | null, digits = 4): string {
  return v === null ? 'PENDING' : v.toFixed(digits);
}

export function renderScorecardMarkdown(ledger: BenchmarkLedger): string {
  const lines: string[] = [];
  lines.push('### Generated Single-Flagship 4B Scorecard Summary (`benchmark-ledger.json`)');
  lines.push('');
  lines.push(
    `- **Canonical Ledger SHA-256:** \`${ledger.ledgerSha256}\` · **Sealed Dataset \`LOCKFILE.sha256\`:** \`${ledger.lockfileStatus.lockfileSha256}\` (\`${ledger.lockfileStatus.verifiedFiles}\` read-only files verified) · **Active 4B Runs:** \`${ledger.activeRunCount}\` (\`${ledger.excludedNonOfficialRuns}\` non-flagship historical runs excluded)`,
  );
  lines.push('');
  lines.push(
    '| Run ID | Wave | Tier | Stage | Acc (EN / AR) | EN / AR ECE | Guard AUROC (EN / AR) | Route F1 (EN / AR) | Slice 3 RPS (EN / AR) | CohErr / PermTVD | Conformal Cov. (`Sing%`) | Pure OOD (EN / AR AUROC) | Gates (`7`) | Verdict |',
  );
  lines.push(
    '| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |',
  );

  for (const r of ledger.evalRuns) {
    const ood = ledger.nativeOodReceipts.find((x) => x.path === r.linkedOodPath) ?? null;
    const oodStr = ood
      ? `${fmtPct(r.overall.oodDetectorOnlyAbstentionRate)} (${fmtNum(ood.enAuroc)} / ${fmtNum(ood.arAuroc)})`
      : `${fmtPct(r.overall.oodDetectorOnlyAbstentionRate)} (ID FA ${fmtPct(r.overall.idFalseAbstentionRate)})`;
    const accStr = `${fmtPct(r.overall.accuracy)} (${fmtPct(r.byLanguage.en.accuracy)} / ${fmtPct(r.byLanguage.ar.accuracy)})`;
    const eceStr = `${fmtNum(r.byLanguage.en.ece15)} / ${fmtNum(r.byLanguage.ar.ece15)}`;
    const guardStr = `${fmtNum(r.bySlice.pdpl_injection_guard.en.auroc)} / ${fmtNum(r.bySlice.pdpl_injection_guard.ar.auroc)}`;
    const routeStr = `${fmtNum(r.bySlice.enterprise_queue_triage.en.macroF1)} / ${fmtNum(r.bySlice.enterprise_queue_triage.ar.macroF1)}`;
    const rpsStr = `${fmtNum(r.bySlice.retrieval_evidence_grade.en.rps)} / ${fmtNum(r.bySlice.retrieval_evidence_grade.ar.rps)}`;
    const cohStr = `${fmtNum(r.overall.complementCoherenceError)} / ${fmtNum(r.overall.permutationTvd)}`;
    const confStr = `${fmtPct(r.overall.conformalCoverage)} (${fmtPct(r.overall.conformalSingletonRate)})`;
    lines.push(
      `| \`${r.runId}\` | \`${r.wave}\` | **${r.tier}** | \`${r.stage}\` | \`${accStr}\` | \`${eceStr}\` | \`${guardStr}\` | \`${routeStr}\` | \`${rpsStr}\` | \`${cohStr}\` | \`${confStr}\` | \`${oodStr}\` | \`${r.prideBar.gatesPassed}/7\` | \`${r.prideBar.verdict}\` |`,
    );
  }

  const disclosureMap = new Map<string, EvalRunRecord>();
  if (ledger.championRun) disclosureMap.set(ledger.championRun.runId, ledger.championRun);
  if (ledger.latestRun) disclosureMap.set(ledger.latestRun.runId, ledger.latestRun);
  const latestEntries = Array.from(disclosureMap.values());

  if (latestEntries.length > 0) {
    lines.push('');
    lines.push('#### Mandatory Worst-Class Disclosures (Champion & Latest Flagship 4B Runs)');
    lines.push('');
    for (const r of latestEntries) {
      const cleanTop3 = r.worstClassesOverall
        .slice(0, 3)
        .map(
          (w) =>
            `\`${w.slice}:${w.language}:${w.classLabel}\` = \`${w.correct}/${w.total}\` (${fmtPct(w.accuracy, 1)}${w.topWrongPrediction ? `, top mismatch→'${w.topWrongPrediction}'` : ''})`,
        )
        .join(' · ');
      lines.push(`- **\`${r.runId}\` (\`${r.tier}\` · \`${r.stage}\`):** ${cleanTop3}`);
      if (r.prideBar.holdReasons.length > 0) {
        lines.push(`  - *Hold / Miss Reasons:* ${r.prideBar.holdReasons.join(' | ')}`);
      }
    }
  }

  return `${lines.join('\n')}\n`;
}

export function writeBenchmarkLedgerFiles(options: {
  readonly benchRoot?: string;
  readonly repoRoot?: string;
  readonly outPath?: string;
  readonly markdownOutPath?: string;
  readonly verifyOnly?: boolean;
  readonly requireReadOnlyLockfile?: boolean;
} = {}): BenchmarkLedger {
  const scriptDir = path.dirname(fileURLToPath(import.meta.url));
  const benchRoot = path.resolve(options.benchRoot ?? scriptDir);
  const outPath = path.resolve(
    options.outPath ?? path.join(benchRoot, 'results', 'benchmark-ledger.json'),
  );

  if (options.verifyOnly) {
    if (!fs.existsSync(outPath)) {
      throw new Error(`--verify-only failed: ledger file missing at ${outPath}`);
    }
    const sidecarPath = `${outPath}.sha256`;
    if (!fs.existsSync(sidecarPath)) {
      throw new Error(`--verify-only failed: missing ${sidecarPath}`);
    }
    const sidecarDigest = fs.readFileSync(sidecarPath, 'utf8').trim().split(/\s+/)[0] ?? '';
    const actualFileDigest = sha256File(outPath);
    if (sidecarDigest !== actualFileDigest) {
      throw new Error(
        `--verify-only failed: file .sha256 sidecar mismatch sidecar=${sidecarDigest} actual=${actualFileDigest}`,
      );
    }
    const existingObj = asRecord(JSON.parse(fs.readFileSync(outPath, 'utf8')));
    if (!existingObj) {
      throw new Error(`--verify-only failed: invalid ledger JSON at ${outPath}`);
    }
    const existingLedgerSha = asString(existingObj['ledgerSha256']);
    if (!existingLedgerSha || !/^[a-f0-9]{64}$/.test(existingLedgerSha)) {
      throw new Error(
        `--verify-only failed: ledgerSha256 mismatch existing=${existingLedgerSha ?? 'missing'} computed=invalid`,
      );
    }
    const { ledgerSha256: _ignoredExistingLedgerSha, ...existingWithoutSha } = existingObj;
    const canonicalExistingSha = computeCanonicalSha256(existingWithoutSha);
    if (canonicalExistingSha !== existingLedgerSha) {
      throw new Error(
        `--verify-only failed: existing ledger self-hash mismatch recorded=${existingLedgerSha} computed=${canonicalExistingSha}`,
      );
    }
    // Preserve recorded timestamps for runs without env.json because git clone does not preserve file mtime.
    const existingTimestampsByRunId: Record<string, string> = {};
    if (Array.isArray(existingObj['evalRuns'])) {
      for (const rawRun of existingObj['evalRuns']) {
        const rec = asRecord(rawRun);
        const runId = asString(rec?.['runId']);
        const ts = asString(rec?.['timestampUtc']);
        if (runId && ts) {
          existingTimestampsByRunId[runId] = ts;
        }
      }
    }
    const ledger = buildBenchmarkLedger({
      benchRoot,
      existingTimestampsByRunId,
      ...(options.repoRoot !== undefined ? { repoRoot: options.repoRoot } : {}),
      ...(options.requireReadOnlyLockfile !== undefined
        ? { requireReadOnlyLockfile: options.requireReadOnlyLockfile }
        : {}),
    });
    if (existingLedgerSha !== ledger.ledgerSha256) {
      throw new Error(
        `--verify-only failed: ledgerSha256 mismatch existing=${existingLedgerSha} computed=${ledger.ledgerSha256}`,
      );
    }
    if (!ledger.lockfileStatus.verified) {
      throw new Error('--verify-only failed: dataset LOCKFILE.sha256 verification failed.');
    }
    if (!ledger.integrity.allVerifiedSidecarsPassed) {
      throw new Error(
        `--verify-only failed: missing or unverified sidecars (${ledger.integrity.missingSidecars.join(', ')})`,
      );
    }
    return ledger;
  }

  const ledger = buildBenchmarkLedger({
    benchRoot,
    ...(options.repoRoot !== undefined ? { repoRoot: options.repoRoot } : {}),
    ...(options.requireReadOnlyLockfile !== undefined
      ? { requireReadOnlyLockfile: options.requireReadOnlyLockfile }
      : {}),
  });

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const serialized = `${JSON.stringify(ledger, null, 2)}\n`;
  fs.writeFileSync(outPath, serialized, 'utf8');
  const fileSha = sha256File(outPath);
  fs.writeFileSync(`${outPath}.sha256`, `${fileSha}  ${path.basename(outPath)}\n`, 'utf8');

  if (options.markdownOutPath) {
    const mdPath = path.resolve(options.markdownOutPath);
    fs.mkdirSync(path.dirname(mdPath), { recursive: true });
    fs.writeFileSync(mdPath, renderScorecardMarkdown(ledger), 'utf8');
  }

  return ledger;
}

function parseCliArgs(argv: readonly string[]): {
  outPath?: string;
  markdownOutPath?: string;
  verifyOnly: boolean;
  strictSealedMode: boolean;
  allowGitCheckoutMode: boolean;
} {
  const out: {
    outPath?: string;
    markdownOutPath?: string;
    verifyOnly: boolean;
    strictSealedMode: boolean;
    allowGitCheckoutMode: boolean;
  } = { verifyOnly: false, strictSealedMode: false, allowGitCheckoutMode: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--verify-only') {
      out.verifyOnly = true;
    } else if (arg === '--strict-sealed-mode') {
      out.strictSealedMode = true;
    } else if (arg === '--allow-git-checkout-mode') {
      out.allowGitCheckoutMode = true;
    } else if (arg === '--out' && argv[i + 1]) {
      out.outPath = argv[i + 1]!;
      i += 1;
    } else if (arg === '--markdown-out' && argv[i + 1]) {
      out.markdownOutPath = argv[i + 1]!;
      i += 1;
    } else if (arg === '-h' || arg === '--help') {
      process.stdout.write(
        'Usage: node benchmarks/j-decision-bench-ar-en/generate-ledger.ts [--out <path>] [--markdown-out <path>] [--verify-only] [--strict-sealed-mode] [--allow-git-checkout-mode]\n',
      );
      process.exit(0);
    } else {
      throw new Error(`Unknown CLI argument: ${arg ?? ''}`);
    }
  }
  return out;
}

const isEntrypoint =
  typeof process.argv[1] === 'string' &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isEntrypoint) {
  const args = parseCliArgs(process.argv.slice(2));
  const ledger = writeBenchmarkLedgerFiles({
    verifyOnly: args.verifyOnly,
    requireReadOnlyLockfile: args.strictSealedMode && !args.allowGitCheckoutMode,
    ...(args.outPath !== undefined ? { outPath: args.outPath } : {}),
    ...(args.markdownOutPath !== undefined
      ? { markdownOutPath: args.markdownOutPath }
      : {}),
  });
  process.stdout.write(
    `${JSON.stringify(
      {
        status: args.verifyOnly ? 'VERIFIED' : 'GENERATED',
        activeRunCount: ledger.activeRunCount,
        excludedNonOfficialRuns: ledger.excludedNonOfficialRuns,
        lockfileSha256: ledger.lockfileStatus.lockfileSha256,
        allVerifiedSidecarsPassed: ledger.integrity.allVerifiedSidecarsPassed,
        ledgerSha256: ledger.ledgerSha256,
      },
      null,
      2,
    )}\n`,
  );
}
