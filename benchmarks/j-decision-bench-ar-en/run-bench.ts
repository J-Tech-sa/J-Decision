#!/usr/bin/env node
/**
 * J-Decision-Bench-AR-EN Reproducible Evaluation Runner (`Wave 1.1` / `Wave 1.2`)
 *
 * Evaluates a local llama-server (Mode 0660 UDS or loopback HTTP) or recorded
 * JSONL fixture responses across all 6 bilingual EN/AR slices, verifying
 * LOCKFILE.sha256 integrity unless `--allow-unsealed-smoke` is explicitly set.
 *
 * Emits raw per-item JSONL predictions, per-slice EN/AR metrics, aggregate
 * ship-gate checks, and SHA-256 receipts with 0 fabricated scores and 0 WAN egress.
 */

import {
  CANONICAL_ALPHA_62,
  applyStratifiedCalibration,
  computeBinaryAUROC,
  computeBrierScore,
  computeCanonicalSha256,
  computeClopperPearsonInterval,
  computeComplementCoherenceError,
  computeECE,
  computeMacroF1,
  computeRankedProbabilityScore,
  computeTotalVariationDistance,
  createDecisionEngine,
  evaluateSafeAutomationAtThreshold,
  fitSelectiveThresholdForMaxError,
  logSumExp,
  softmax,
  validateStratifiedCalibratorJson,
  type BackendScoreRequest,
  type BackendScoreResult,
  type ClopperPearsonInterval,
  type DecisionBackend,
  type DecisionEvaluationResult,
  type DecisionRequest,
  type OodFeatureSource,
  type PromptTemplateFormat,
  type QuestionSpec,
  type SafeAutomationEvaluationResult,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend, type LlamaServerBackend } from '../../packages/llama-cpp/dist/index.js';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  parseBenchmarkJsonl,
  type BenchmarkItem,
  type BenchmarkLanguage,
  type BenchmarkSlice,
  type BenchmarkSplit,
} from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

export interface EmbeddingJsonlRow {
  readonly id: string;
  readonly embedding: readonly number[];
  readonly featureSource: OodFeatureSource;
}

export interface FixturePredictionRow {
  readonly id: string;
  readonly logits: readonly number[];
  readonly priorLogits?: readonly number[];
  readonly embedding?: readonly number[];
  readonly featureSource?: OodFeatureSource;
  readonly promptTokens?: number;
  readonly latencyMs?: number;
  readonly modelId?: string;
}

export interface ItemPredictionRecord {
  readonly id: string;
  readonly slice: BenchmarkSlice;
  readonly split: 'cal' | 'test' | 'ood';
  readonly language: BenchmarkLanguage;
  readonly primitive: 'noul' | 'choice' | 'score';
  readonly optionKeys: readonly string[];
  readonly probabilities: readonly number[];
  readonly rawProbabilities: readonly number[];
  readonly debiasedLogits: readonly number[];
  readonly topOption: string;
  readonly expectedAnswer?: string | number;
  readonly expectedAbstain: boolean;
  readonly labelIndex?: number;
  readonly predIndex: number;
  readonly correct?: boolean;
  readonly covered?: boolean;
  readonly conformalSet: readonly string[];
  readonly isSingleton: boolean;
  readonly abstained: boolean;
  readonly oodAbstained: boolean;
  readonly oodDistance: number;
  readonly pairId?: string;
  readonly pairRole?: 'primary' | 'complement' | 'permuted';
  readonly latencyMs: number;
  readonly promptTokens: number;
  readonly outputTokens: 0;
  readonly wanEgressBytes: 0;
}

export interface StratumMetrics {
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
  readonly latencyP50Ms: number;
  readonly latencyP95Ms: number;
  readonly wanEgressBytes: 0;
  readonly outputTokensTotal: 0;
  readonly sacAt1Pct?: BenchSacSummary | null;
  readonly sacAt5Pct?: BenchSacSummary | null;
}

export interface BenchmarkSummary {
  readonly schemaVersion: 1;
  readonly status: 'COMPLETE';
  readonly sealedDataset: boolean;
  readonly lockfileSha256: string | null;
  readonly datasetSha256: string;
  readonly evaluatedSplits: readonly BenchmarkSplit[];
  readonly modelId: string;
  readonly modelSha256: string | null;
  readonly loraSha256: string | null;
  readonly mode: 'llama_server' | 'fixtures';
  readonly evaluationMode: 'raw_single_pass' | 'high_assurance';
  readonly stage: string;
  readonly conformalAlpha: number;
  readonly sacCalibrationSource?: 'cal_oof' | 'explicit_threshold' | 'empirical_sweep';
  readonly totalEvaluated: number;
  readonly wanEgressBytes: 0;
  readonly outputTokensTotal: 0;
  readonly overall: StratumMetrics;
  readonly byLanguage: Record<BenchmarkLanguage, StratumMetrics>;
  readonly bySlice: Record<
    BenchmarkSlice,
    {
      readonly overall: StratumMetrics;
      readonly en: StratumMetrics;
      readonly ar: StratumMetrics;
    }
  >;
  readonly rawRunsSha256: string;
  readonly summarySha256: string;
}

export interface ParsedBenchArgs {
  datasetPath: string;
  socketPath?: string;
  url?: string;
  fixturesPath?: string;
  backend?: DecisionBackend;
  calibratorPath?: string;
  conformalArg?: string;
  oodPath?: string;
  embeddingsPath?: string;
  emitCalLogitsPath?: string;
  splits?: readonly BenchmarkSplit[];
  timeoutMs?: number;
  outDir: string;
  allowUnsealedSmoke: boolean;
  allowLan: boolean;
  noPriorDebiasing: boolean;
  preferNative: boolean;
  highAssurance?: boolean;
  highAssuranceRotations?: number;
  sacDelta?: number;
  sacThreshold1Pct?: number;
  sacThreshold5Pct?: number;
  sacCalLogitsPath?: string;
  promptTemplateFormat?: PromptTemplateFormat;
  stage: string;
  modelId?: string;
  modelSha256?: string;
  loraSha256?: string;
}

export function parseBenchArgs(argv: readonly string[]): ParsedBenchArgs {
  let datasetPath = '';
  let socketPath: string | undefined;
  let url: string | undefined;
  let fixturesPath: string | undefined;
  let calibratorPath: string | undefined;
  let conformalArg: string | undefined;
  let oodPath: string | undefined;
  let embeddingsPath: string | undefined;
  let emitCalLogitsPath: string | undefined;
  let splits: BenchmarkSplit[] | undefined;
  let timeoutMs: number | undefined;
  let outDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), 'results');
  let allowUnsealedSmoke = false;
  let allowLan = false;
  let noPriorDebiasing = false;
  let preferNative = false;
  let highAssurance = false;
  let highAssuranceRotations: number | undefined;
  let sacDelta: number | undefined;
  let sacThreshold1Pct: number | undefined;
  let sacThreshold5Pct: number | undefined;
  let sacCalLogitsPath: string | undefined;
  let promptTemplateFormat: PromptTemplateFormat | undefined;
  let stage = 'evaluated';
  let modelId: string | undefined;
  let modelSha256: string | undefined;
  let loraSha256: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--dataset' && next) {
      datasetPath = path.resolve(next);
      i += 1;
    } else if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--url' && next) {
      url = next;
      i += 1;
    } else if (arg === '--fixtures' && next) {
      fixturesPath = path.resolve(next);
      i += 1;
    } else if (arg === '--calibrator' && next) {
      calibratorPath = path.resolve(next);
      i += 1;
    } else if (arg === '--conformal' && next) {
      conformalArg = next;
      i += 1;
    } else if (arg === '--ood' && next) {
      oodPath = path.resolve(next);
      i += 1;
    } else if (arg === '--embeddings' && next) {
      embeddingsPath = path.resolve(next);
      i += 1;
    } else if (arg === '--emit-cal-logits' && next) {
      emitCalLogitsPath = path.resolve(next);
      i += 1;
    } else if (arg === '--splits' && next) {
      const parts = next
        .split(',')
        .map((s) => s.trim())
        .filter((s) => s.length > 0);
      if (parts.length === 0) {
        throw new Error('--splits requires at least one split (cal, test, ood).');
      }
      const parsedSplits: BenchmarkSplit[] = [];
      for (const part of parts) {
        if (part !== 'cal' && part !== 'test' && part !== 'ood') {
          throw new Error(`Invalid split "${part}" in --splits; expected cal, test, or ood.`);
        }
        if (!parsedSplits.includes(part)) {
          parsedSplits.push(part);
        }
      }
      splits = parsedSplits;
      i += 1;
    } else if (arg === '--timeout-ms' && next) {
      const parsedTimeout = Number(next);
      if (!Number.isInteger(parsedTimeout) || parsedTimeout <= 0) {
        throw new Error(`Invalid --timeout-ms "${next}"; expected positive integer.`);
      }
      timeoutMs = parsedTimeout;
      i += 1;
    } else if (arg === '--out' && next) {
      outDir = path.resolve(next);
      i += 1;
    } else if (arg === '--stage' && next) {
      stage = next;
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next;
      i += 1;
    } else if (arg === '--model-sha256' && next) {
      modelSha256 = next;
      i += 1;
    } else if (arg === '--lora-sha256' && next) {
      loraSha256 = next;
      i += 1;
    } else if (arg === '--allow-unsealed-smoke') {
      allowUnsealedSmoke = true;
    } else if (arg === '--allow-lan') {
      allowLan = true;
    } else if (arg === '--no-prior-debiasing') {
      noPriorDebiasing = true;
    } else if (arg === '--prefer-native') {
      preferNative = true;
    } else if (arg === '--high-assurance') {
      highAssurance = true;
    } else if (arg === '--high-assurance-rotations' && next) {
      const r = Number(next);
      if (!Number.isInteger(r) || r < 2 || r > 4) {
        throw new Error(`Invalid --high-assurance-rotations "${next}"; expected integer in [2, 4].`);
      }
      highAssuranceRotations = r;
      i += 1;
    } else if (arg === '--sac-delta' && next) {
      const d = Number(next);
      if (!Number.isFinite(d) || d <= 0 || d >= 1) {
        throw new Error(`Invalid --sac-delta "${next}"; expected (0, 1).`);
      }
      sacDelta = d;
      i += 1;
    } else if (arg === '--sac-threshold-1pct' && next) {
      const t = Number(next);
      if (!Number.isFinite(t) || t < 0 || t > 1) {
        throw new Error(`Invalid --sac-threshold-1pct "${next}"; expected [0, 1].`);
      }
      sacThreshold1Pct = t;
      i += 1;
    } else if (arg === '--sac-threshold-5pct' && next) {
      const t = Number(next);
      if (!Number.isFinite(t) || t < 0 || t > 1) {
        throw new Error(`Invalid --sac-threshold-5pct "${next}"; expected [0, 1].`);
      }
      sacThreshold5Pct = t;
      i += 1;
    } else if (arg === '--sac-cal-logits' && next) {
      sacCalLogitsPath = path.resolve(next);
      i += 1;
    } else if (arg === '--prompt-template' && next) {
      if (next !== 'raw' && next !== 'chatml' && next !== 'gemma_turn' && next !== 'k2_horizon') {
        throw new Error(
          `Invalid --prompt-template "${next}"; expected raw, chatml, gemma_turn, or k2_horizon.`,
        );
      }
      promptTemplateFormat = next;
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!datasetPath) {
    throw new Error('Missing required --dataset <path> flag.');
  }
  if (!socketPath && !url && !fixturesPath) {
    throw new Error('Provide one scoring source: --socket <path>, --url <url>, or --fixtures <jsonl>.');
  }

  const out: ParsedBenchArgs = {
    datasetPath,
    outDir,
    allowUnsealedSmoke,
    allowLan,
    noPriorDebiasing,
    preferNative,
    stage,
  };
  if (socketPath !== undefined) out.socketPath = socketPath;
  if (url !== undefined) out.url = url;
  if (fixturesPath !== undefined) out.fixturesPath = fixturesPath;
  if (calibratorPath !== undefined) out.calibratorPath = calibratorPath;
  if (conformalArg !== undefined) out.conformalArg = conformalArg;
  if (oodPath !== undefined) out.oodPath = oodPath;
  if (embeddingsPath !== undefined) out.embeddingsPath = embeddingsPath;
  if (emitCalLogitsPath !== undefined) out.emitCalLogitsPath = emitCalLogitsPath;
  if (splits !== undefined) out.splits = splits;
  if (timeoutMs !== undefined) out.timeoutMs = timeoutMs;
  if (highAssurance) out.highAssurance = true;
  if (highAssuranceRotations !== undefined) out.highAssuranceRotations = highAssuranceRotations;
  if (sacDelta !== undefined) out.sacDelta = sacDelta;
  if (sacThreshold1Pct !== undefined) out.sacThreshold1Pct = sacThreshold1Pct;
  if (sacThreshold5Pct !== undefined) out.sacThreshold5Pct = sacThreshold5Pct;
  if (sacCalLogitsPath !== undefined) out.sacCalLogitsPath = sacCalLogitsPath;
  if (promptTemplateFormat !== undefined) out.promptTemplateFormat = promptTemplateFormat;
  if (modelId !== undefined) out.modelId = modelId;
  if (modelSha256 !== undefined) out.modelSha256 = modelSha256;
  if (loraSha256 !== undefined) out.loraSha256 = loraSha256;
  return out;
}

export function collectJsonlFromDatasetArg(datasetPath: string): string[] {
  const stat = fs.statSync(datasetPath);
  if (stat.isFile()) {
    return [datasetPath];
  }
  const files: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(full);
      } else if (entry.isFile() && entry.name.endsWith('.jsonl')) {
        files.push(full);
      }
    }
  };
  walk(datasetPath);
  return files.sort();
}

export function loadEmbeddingsMap(embeddingsPath: string): Map<string, EmbeddingJsonlRow> {
  const raw = fs.readFileSync(embeddingsPath, 'utf8');
  const map = new Map<string, EmbeddingJsonlRow>();
  const lines = raw.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const trimmed = (lines[i] ?? '').trim();
    if (!trimmed) continue;
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    const vecRaw = obj.embedding ?? obj.vector;
    if (typeof obj.id !== 'string' || !Array.isArray(vecRaw) || vecRaw.length === 0) {
      throw new Error(`Invalid embedding row at line ${i + 1} in ${path.basename(embeddingsPath)}.`);
    }
    const embedding = (vecRaw as unknown[]).map((v) => Number(v));
    if (embedding.some((v) => !Number.isFinite(v))) {
      throw new Error(`Non-finite embedding value at line ${i + 1} in ${path.basename(embeddingsPath)}.`);
    }
    const fsVal = obj.featureSource;
    if (
      fsVal !== 'native_hidden_state' &&
      fsVal !== 'external_embedder' &&
      fsVal !== 'signed_ngram_jl_128d'
    ) {
      throw new Error(
        `Invalid or missing featureSource "${String(fsVal)}" at line ${i + 1} in ${path.basename(embeddingsPath)}.`,
      );
    }
    map.set(obj.id, {
      id: obj.id,
      embedding,
      featureSource: fsVal,
    });
  }
  return map;
}

function loadFixturesMap(fixturesPath: string): Map<string, FixturePredictionRow> {
  const raw = fs.readFileSync(fixturesPath, 'utf8');
  const map = new Map<string, FixturePredictionRow>();
  const lines = raw.split(/\r?\n/);
  for (let i = 0; i < lines.length; i++) {
    const trimmed = (lines[i] ?? '').trim();
    if (!trimmed) continue;
    const obj = JSON.parse(trimmed) as Record<string, unknown>;
    if (typeof obj.id !== 'string' || !Array.isArray(obj.logits)) {
      throw new Error(`Invalid fixture row at line ${i + 1}: requires string "id" and array "logits".`);
    }
    const row: FixturePredictionRow = {
      id: obj.id,
      logits: (obj.logits as unknown[]).map((x) => Number(x)),
    };
    if (Array.isArray(obj.priorLogits)) {
      (row as { priorLogits: readonly number[] }).priorLogits = (obj.priorLogits as unknown[]).map((x) => Number(x));
    }
    if (Array.isArray(obj.embedding)) {
      (row as { embedding: readonly number[] }).embedding = (obj.embedding as unknown[]).map((x) => Number(x));
    }
    if (
      obj.featureSource === 'native_hidden_state' ||
      obj.featureSource === 'external_embedder' ||
      obj.featureSource === 'signed_ngram_jl_128d'
    ) {
      (row as { featureSource: OodFeatureSource }).featureSource = obj.featureSource;
    }
    if (typeof obj.promptTokens === 'number') {
      (row as { promptTokens: number }).promptTokens = obj.promptTokens;
    }
    if (typeof obj.latencyMs === 'number') {
      (row as { latencyMs: number }).latencyMs = obj.latencyMs;
    }
    if (typeof obj.modelId === 'string') {
      (row as { modelId: string }).modelId = obj.modelId;
    }
    map.set(row.id, row);
  }
  return map;
}

function createFixtureBackend(
  fixtures: Map<string, FixturePredictionRow>,
  getCurrentItemId: () => string | undefined,
): DecisionBackend {
  const mapPassLogits = (req: BackendScoreRequest, fullLogits: readonly number[], qId: string): Record<string, number> => {
    const out: Record<string, number> = {};
    if (fullLogits.length > 62) {
      if (req.passIndex === 1) {
        for (let b = 0; b < req.candidateTokens.length; b++) {
          const tok = req.candidateTokens[b];
          const slice = fullLogits.slice(b * 62, (b + 1) * 62);
          if (tok === undefined || slice.length === 0) {
            throw new Error(`ERR_FIXTURE_DIM_MISMATCH: fixture "${qId}" Radix-62 bucket ${b} is empty.`);
          }
          out[tok] = logSumExp(slice);
        }
        return out;
      }
      const bucketChar = req.prompt.slice(-1);
      const bIdx = CANONICAL_ALPHA_62.indexOf(bucketChar);
      if (bIdx < 0) {
        throw new Error(`ERR_FIXTURE_DIM_MISMATCH: fixture "${qId}" invalid Radix-62 bucket "${bucketChar}".`);
      }
      const slice = fullLogits.slice(bIdx * 62, (bIdx + 1) * 62);
      if (slice.length !== req.candidateTokens.length) {
        throw new Error(
          `ERR_FIXTURE_DIM_MISMATCH: fixture "${qId}" Radix-62 bucket ${bIdx} length (${slice.length}) !== candidateTokens (${req.candidateTokens.length}).`
        );
      }
      const lse = logSumExp(slice);
      for (let i = 0; i < req.candidateTokens.length; i++) {
        const tok = req.candidateTokens[i];
        const val = slice[i];
        if (tok !== undefined && val !== undefined) {
          out[tok] = val - lse;
        }
      }
      return out;
    }

    if (fullLogits.length !== req.candidateTokens.length) {
      throw new Error(
        `ERR_FIXTURE_DIM_MISMATCH: fixture "${qId}" logits length (${fullLogits.length}) !== candidateTokens length (${req.candidateTokens.length}).`
      );
    }
    for (let i = 0; i < req.candidateTokens.length; i++) {
      const tok = req.candidateTokens[i];
      const val = fullLogits[i];
      if (tok !== undefined && val !== undefined) {
        out[tok] = val;
      }
    }
    return out;
  };

  return {
    modelId: 'fixture-recorded-logits',
    async scorePass(req: BackendScoreRequest): Promise<BackendScoreResult> {
      const qId = getCurrentItemId() ?? req.questionId ?? '';
      const fixture =
        fixtures.get(qId) ?? (req.questionId !== undefined ? fixtures.get(req.questionId) : undefined);
      if (!fixture) {
        throw new Error(`ERR_MISSING_FIXTURE_LOGITS: no fixture entry for questionId "${qId}".`);
      }
      if (req.kind === 'prior') {
        if (fixture.priorLogits !== undefined) {
          return {
            tokenLogits: mapPassLogits(req, fixture.priorLogits, qId),
            promptTokens: 8,
            latencyMs: 0.1,
            ...(fixture.modelId !== undefined ? { modelId: fixture.modelId } : {}),
          };
        }
        const uniformPrior: Record<string, number> = {};
        for (const tok of req.candidateTokens) {
          uniformPrior[tok] = 0;
        }
        return {
          tokenLogits: uniformPrior,
          promptTokens: 8,
          latencyMs: 0.1,
          ...(fixture.modelId !== undefined ? { modelId: fixture.modelId } : {}),
        };
      }
      const res: BackendScoreResult = {
        tokenLogits: mapPassLogits(req, fixture.logits, qId),
        promptTokens: fixture.promptTokens ?? 64,
        latencyMs: fixture.latencyMs ?? 1.0,
      };
      if (fixture.modelId !== undefined) (res as { modelId: string }).modelId = fixture.modelId;
      if (fixture.embedding !== undefined) (res as { embedding: readonly number[] }).embedding = fixture.embedding;
      if (fixture.featureSource !== undefined) (res as { featureSource: OodFeatureSource }).featureSource = fixture.featureSource;
      return res;
    },
  };
}

export function buildQuestionSpec(item: BenchmarkItem): { spec: QuestionSpec; optionKeys: string[] } {
  if (item.primitive === 'noul') {
    return {
      spec: { type: 'noul', instructions: item.instructions },
      optionKeys: ['yes', 'no'],
    };
  }
  if (item.primitive === 'score') {
    const levels = item.levels ?? [1, 2, 3, 4, 5];
    return {
      spec: { type: 'score', instructions: item.instructions, levels },
      optionKeys: levels.map(String),
    };
  }
  const options = item.options ?? {};
  return {
    spec: { type: 'choice', instructions: item.instructions, options },
    optionKeys: Object.keys(options),
  };
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx] ?? 0;
}

export type BenchSacSummary = Omit<SafeAutomationEvaluationResult, 'threshold'> & {
  readonly threshold: number | null;
};

export interface BenchSacOptions {
  readonly delta?: number;
  readonly threshold1Pct?: number;
  readonly threshold5Pct?: number;
}

function computeBenchSacForTarget(
  samples: readonly { readonly confidence: number; readonly correct: boolean; readonly isOod: boolean }[],
  maxError: number,
  delta: number,
  explicitThreshold: number | undefined,
): BenchSacSummary {
  const res =
    explicitThreshold !== undefined
      ? evaluateSafeAutomationAtThreshold(samples, {
          threshold: explicitThreshold,
          maxError,
          delta,
          evaluationTag: 'calibrated_oof',
        })
      : evaluateSafeAutomationAtThreshold(samples, {
          threshold: fitSelectiveThresholdForMaxError(samples, { maxError, delta }).threshold,
          maxError,
          delta,
          evaluationTag: 'empirical_sweep',
        });
  return {
    ...res,
    threshold: Number.isFinite(res.threshold) ? res.threshold : null,
  };
}

interface CalLogitsSacRow {
  readonly split?: string;
  readonly logits?: readonly number[];
  readonly debiasedLogits?: readonly number[];
  readonly probabilities?: readonly number[];
  readonly labelIndex?: number;
  readonly correct?: boolean;
  readonly language?: 'en' | 'ar';
  readonly questionType?: 'noul' | 'choice' | 'score';
  readonly primitive?: 'noul' | 'choice' | 'score';
  readonly oodAbstained?: boolean;
}

export type SacCalProbabilitySource =
  | 'calibrator_oof'
  | 'applied_calibrator_oos'
  | 'row_probabilities'
  | 'raw_softmax';

function doesCalibratorOofMatchCalRows(
  calibrator: ReturnType<typeof validateStratifiedCalibratorJson>,
  calRows: readonly CalLogitsSacRow[],
): boolean {
  if (
    calRows.length === 0 ||
    !Array.isArray(calibrator.oofProbabilities) ||
    calibrator.oofProbabilities.length !== calRows.length
  ) {
    return false;
  }
  const hasTemps =
    Array.isArray(calibrator.oofTemperatures) && calibrator.oofTemperatures.length === calRows.length;
  for (let i = 0; i < calRows.length; i++) {
    const row = calRows[i]!;
    const logits = row.logits ?? row.debiasedLogits;
    const oofProbs = calibrator.oofProbabilities[i];
    if (!Array.isArray(logits) || logits.length < 2 || !Array.isArray(oofProbs) || oofProbs.length !== logits.length) {
      return false;
    }
    for (let k = 0; k < oofProbs.length; k++) {
      const p = oofProbs[k];
      if (typeof p !== 'number' || !Number.isFinite(p) || p < 0 || p > 1) {
        return false;
      }
    }
    if (hasTemps) {
      const oofTemp = calibrator.oofTemperatures[i];
      if (typeof oofTemp !== 'number' || !Number.isFinite(oofTemp) || oofTemp <= 0) {
        return false;
      }
      const scaled = logits.map((z) => z / oofTemp);
      const recomputed = softmax(scaled);
      for (let k = 0; k < recomputed.length; k++) {
        if (Math.abs((recomputed[k] ?? 0) - (oofProbs[k] ?? 0)) > 1e-4) {
          return false;
        }
      }
    }
  }
  return true;
}

export function fitSacThresholdsFromCalLogits(
  calLogitsPath: string,
  calibratorPath: string | undefined,
  delta: number,
): {
  readonly threshold1Pct: number;
  readonly threshold5Pct: number;
  readonly calCount: number;
  readonly probabilitySource: SacCalProbabilitySource;
} {
  const calibrator =
    calibratorPath !== undefined
      ? validateStratifiedCalibratorJson(JSON.parse(fs.readFileSync(calibratorPath, 'utf8')))
      : null;
  const rawLines = fs.readFileSync(calLogitsPath, 'utf8').split(/\r?\n/);
  const calRows: CalLogitsSacRow[] = [];
  for (const rawLine of rawLines) {
    const trimmed = rawLine.trim();
    if (!trimmed) continue;
    const row = JSON.parse(trimmed) as CalLogitsSacRow;
    if (row.split !== undefined && row.split !== 'cal') continue;
    calRows.push(row);
  }
  if (calRows.length === 0) {
    throw new Error(`No calibration samples found in --sac-cal-logits "${calLogitsPath}".`);
  }

  const useOof = calibrator !== null && doesCalibratorOofMatchCalRows(calibrator, calRows);
  let probabilitySource: SacCalProbabilitySource | undefined;
  const calSamples: Array<{ readonly confidence: number; readonly correct: boolean; readonly isOod: boolean }> = [];

  for (let i = 0; i < calRows.length; i++) {
    const row = calRows[i]!;
    const logits = row.logits ?? row.debiasedLogits;
    const lang = row.language ?? 'en';
    const qType = row.questionType ?? row.primitive ?? 'choice';
    let probs: readonly number[];
    if (useOof && calibrator !== null) {
      probs = calibrator.oofProbabilities[i]!;
      probabilitySource ??= 'calibrator_oof';
    } else if (calibrator !== null && Array.isArray(logits) && logits.length >= 2) {
      probs = applyStratifiedCalibration(logits, lang, qType, calibrator).probabilities;
      probabilitySource ??= 'applied_calibrator_oos';
    } else if (Array.isArray(row.probabilities) && row.probabilities.length >= 2) {
      probs = row.probabilities;
      probabilitySource ??= 'row_probabilities';
    } else if (Array.isArray(logits) && logits.length >= 2) {
      probs = softmax(logits);
      probabilitySource ??= 'raw_softmax';
    } else {
      throw new Error(`Invalid calibration row in --sac-cal-logits "${calLogitsPath}": missing logits/probabilities.`);
    }
    let maxIdx = 0;
    let maxProb = probs[0] ?? 0;
    for (let j = 1; j < probs.length; j++) {
      if ((probs[j] ?? 0) > maxProb) {
        maxProb = probs[j] ?? 0;
        maxIdx = j;
      }
    }
    const isOod = row.oodAbstained === true;
    const correct =
      typeof row.labelIndex === 'number' ? maxIdx === row.labelIndex : row.correct === true;
    calSamples.push({
      confidence: isOod ? 0 : Math.min(1, Math.max(0, maxProb)),
      correct,
      isOod,
    });
  }

  const fit1 = fitSelectiveThresholdForMaxError(calSamples, { maxError: 0.01, delta });
  const fit5 = fitSelectiveThresholdForMaxError(calSamples, { maxError: 0.05, delta });
  return {
    threshold1Pct: fit1.threshold,
    threshold5Pct: fit5.threshold,
    calCount: calSamples.length,
    probabilitySource: probabilitySource ?? 'raw_softmax',
  };
}

export function computeStratumMetrics(
  records: readonly ItemPredictionRecord[],
  sacOptions?: BenchSacOptions,
): StratumMetrics {
  const count = records.length;
  const latencies = records.map((r) => r.latencyMs).sort((a, b) => a - b);

  const labeledInDist = records.filter((r) => r.split !== 'ood' && r.labelIndex !== undefined);
  const probsList = labeledInDist.map((r) => r.probabilities);
  const labelIndices = labeledInDist.map((r) => r.labelIndex as number);

  let accuracy: number | null = null;
  let ece15: number | null = null;
  let brier: number | null = null;
  let macroF1: number | null = null;

  if (labeledInDist.length > 0) {
    const correctCount = labeledInDist.filter((r) => r.correct === true).length;
    accuracy = correctCount / labeledInDist.length;
    ece15 = computeECE(probsList, labelIndices, 15);
    brier = computeBrierScore(probsList, labelIndices);
    macroF1 = computeMacroF1(probsList, labelIndices);
  }

  const ordinalItems = labeledInDist.filter((r) => r.primitive === 'score');
  const rps =
    ordinalItems.length > 0
      ? computeRankedProbabilityScore(
          ordinalItems.map((r) => r.probabilities),
          ordinalItems.map((r) => r.labelIndex as number)
        )
      : null;

  const binaryItems = labeledInDist.filter((r) => r.primitive === 'noul');
  let auroc: number | null = null;
  if (binaryItems.length >= 2) {
    const posScores = binaryItems.map((r) => r.probabilities[0] ?? 0);
    const binLabels = binaryItems.map((r) => (r.labelIndex === 0 ? 1 : 0));
    const hasPos = binLabels.some((v) => v === 1);
    const hasNeg = binLabels.some((v) => v === 0);
    if (hasPos && hasNeg) {
      auroc = computeBinaryAUROC(posScores, binLabels);
    }
  }

  let conformalCoverage: number | null = null;
  let conformalCoverageCI95: ClopperPearsonInterval | null = null;
  let conformalSingletonRate: number | null = null;
  if (labeledInDist.length > 0) {
    const coveredCount = labeledInDist.filter((r) => r.covered === true).length;
    const singletonCount = labeledInDist.filter((r) => r.isSingleton).length;
    conformalCoverage = coveredCount / labeledInDist.length;
    conformalCoverageCI95 = computeClopperPearsonInterval(coveredCount, labeledInDist.length);
    conformalSingletonRate = singletonCount / labeledInDist.length;
  }

  const oodItems = records.filter((r) => r.split === 'ood');
  const oodAbstentionRate =
    oodItems.length > 0
      ? oodItems.filter((r) => r.abstained || r.oodAbstained).length / oodItems.length
      : null;
  const oodDetectorOnlyAbstentionRate =
    oodItems.length > 0
      ? oodItems.filter((r) => r.oodAbstained).length / oodItems.length
      : null;

  const idFalseAbstentionRate =
    labeledInDist.length > 0
      ? labeledInDist.filter((r) => r.oodAbstained).length / labeledInDist.length
      : null;

  // Coherence & permutation stability over grouped pairIds
  const pairGroups = new Map<string, ItemPredictionRecord[]>();
  for (const r of records) {
    if (r.pairId) {
      const list = pairGroups.get(r.pairId) ?? [];
      list.push(r);
      pairGroups.set(r.pairId, list);
    }
  }
  const compErrors: number[] = [];
  const permTvds: number[] = [];
  for (const group of pairGroups.values()) {
    const primary = group.find((g) => g.pairRole === 'primary');
    const complement = group.find((g) => g.pairRole === 'complement');
    const permuted = group.find((g) => g.pairRole === 'permuted');
    if (primary && complement && primary.primitive === 'noul' && complement.primitive === 'noul') {
      compErrors.push(computeComplementCoherenceError(primary.probabilities[0] ?? 0, complement.probabilities[0] ?? 0));
    }
    if (primary && permuted && primary.optionKeys.length === permuted.optionKeys.length) {
      const alignedPerm = primary.optionKeys.map((k) => {
        const idx = permuted.optionKeys.indexOf(k);
        return idx >= 0 ? (permuted.probabilities[idx] ?? 0) : 0;
      });
      permTvds.push(computeTotalVariationDistance(primary.probabilities, alignedPerm));
    }
  }

  const complementCoherenceError =
    compErrors.length > 0 ? compErrors.reduce((a, b) => a + b, 0) / compErrors.length : null;
  const permutationTvd =
    permTvds.length > 0 ? permTvds.reduce((a, b) => a + b, 0) / permTvds.length : null;

  let sacAt1Pct: SafeAutomationEvaluationResult | null = null;
  let sacAt5Pct: SafeAutomationEvaluationResult | null = null;
  if (labeledInDist.length > 0) {
    const sacDelta = sacOptions?.delta ?? 0.1;
    const sacSamples = labeledInDist.map((r) => ({
      confidence: r.oodAbstained ? 0 : Math.max(...r.probabilities),
      correct: r.correct === true,
      isOod: r.oodAbstained,
    }));
    sacAt1Pct = computeBenchSacForTarget(sacSamples, 0.01, sacDelta, sacOptions?.threshold1Pct);
    sacAt5Pct = computeBenchSacForTarget(sacSamples, 0.05, sacDelta, sacOptions?.threshold5Pct);
  }

  return {
    count,
    accuracy,
    ece15,
    brier,
    rps,
    auroc,
    macroF1,
    conformalCoverage,
    conformalCoverageCI95,
    conformalSingletonRate,
    oodAbstentionRate,
    oodDetectorOnlyAbstentionRate,
    idFalseAbstentionRate,
    complementCoherenceError,
    permutationTvd,
    latencyP50Ms: percentile(latencies, 0.5),
    latencyP95Ms: percentile(latencies, 0.95),
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    sacAt1Pct,
    sacAt5Pct,
  };
}

export async function runBenchmarkEvaluation(args: ParsedBenchArgs): Promise<BenchmarkSummary> {
  // 1. Verify LOCKFILE.sha256 unless explicitly running unsealed smoke
  let lockfileSha256: string | null = null;
  const candidateLockDir = fs.statSync(args.datasetPath).isDirectory()
    ? path.dirname(args.datasetPath)
    : path.dirname(path.dirname(args.datasetPath));
  const candidateLockPath = path.join(candidateLockDir, 'LOCKFILE.sha256');
  const directLockPath = path.join(args.datasetPath, 'LOCKFILE.sha256');
  const resolvedLockPath = fs.existsSync(directLockPath) ? directLockPath : candidateLockPath;

  if (!args.allowUnsealedSmoke) {
    const lockRes = verifyDatasetLockfile({
      baseDir: path.dirname(resolvedLockPath),
      lockfilePath: resolvedLockPath,
      requireReadOnlyMode: true,
    });
    if (!lockRes.ok) {
      throw new Error(`LOCKFILE.sha256 verification failed: ${lockRes.errors.join('; ')}`);
    }
    lockfileSha256 = lockRes.lockfileSha256;
  } else if (fs.existsSync(resolvedLockPath)) {
    const lockRes = verifyDatasetLockfile({
      baseDir: path.dirname(resolvedLockPath),
      lockfilePath: resolvedLockPath,
      requireReadOnlyMode: false,
    });
    if (lockRes.ok) {
      lockfileSha256 = lockRes.lockfileSha256;
    }
  }

  // 2. Parse dataset JSONL files (always hash the full sealed dataset before split filtering)
  const datasetFiles = collectJsonlFromDatasetArg(args.datasetPath);
  if (datasetFiles.length === 0) {
    throw new Error(`No .jsonl dataset files found at ${args.datasetPath}`);
  }
  const datasetHasher = crypto.createHash('sha256');
  const items: BenchmarkItem[] = [];
  for (const file of datasetFiles) {
    const raw = fs.readFileSync(file, 'utf8');
    datasetHasher.update(raw, 'utf8');
    const parsed = parseBenchmarkJsonl(raw);
    if (parsed.errors.length > 0) {
      throw new Error(`Schema validation failed in ${path.basename(file)}: ${parsed.errors.slice(0, 5).join('; ')}`);
    }
    items.push(...parsed.items);
  }
  const datasetSha256 = datasetHasher.digest('hex');

  const itemsToEval =
    args.splits !== undefined
      ? items.filter((it) => args.splits!.includes(it.split))
      : items;
  if (itemsToEval.length === 0) {
    throw new Error(`No benchmark items matched splits [${(args.splits ?? []).join(', ')}].`);
  }

  if (args.emitCalLogitsPath !== undefined) {
    const nonCal = itemsToEval.filter((it) => it.split !== 'cal' || it.expectedAnswer === undefined);
    if (nonCal.length > 0) {
      throw new Error(
        `--emit-cal-logits requires strictly labeled "cal" split items (found ${nonCal.length} non-cal or unlabeled items, e.g. "${nonCal[0]?.id}").`,
      );
    }
  }

  const embeddingsMap =
    args.embeddingsPath !== undefined ? loadEmbeddingsMap(args.embeddingsPath) : undefined;
  if (embeddingsMap !== undefined) {
    for (const item of itemsToEval) {
      if (!embeddingsMap.has(item.id)) {
        throw new Error(`ERR_MISSING_EMBEDDING: embeddings file omits item "${item.id}".`);
      }
    }
  }

  const presentSplits = new Set(itemsToEval.map((it) => it.split));
  const evaluatedSplits = (['cal', 'test', 'ood'] as const).filter((s) => presentSplits.has(s));

  // 3. Configure backend (llama-server UDS/loopback, injected mock, or recorded fixtures)
  let currentItemId: string | undefined;
  let llamaBackend: LlamaServerBackend | undefined;
  let backend: DecisionBackend;
  let mode: 'llama_server' | 'fixtures';

  if (args.backend !== undefined) {
    backend = args.backend;
    mode = 'fixtures';
  } else if (args.fixturesPath !== undefined) {
    backend = createFixtureBackend(loadFixturesMap(args.fixturesPath), () => currentItemId);
    mode = 'fixtures';
  } else {
    llamaBackend = createLlamaServerBackend({
      ...(args.socketPath !== undefined ? { socketPath: args.socketPath } : {}),
      ...(args.url !== undefined ? { url: args.url } : {}),
      allowLanLoopbackOverride: args.allowLan,
      preferNativeEndpoint: args.preferNative,
      ...(args.oodPath !== undefined && args.embeddingsPath === undefined && args.preferNative
        ? { returnPooledHiddenState: true }
        : {}),
      ...(args.timeoutMs !== undefined ? { timeoutMs: args.timeoutMs } : {}),
      ...(args.modelId !== undefined ? { modelId: args.modelId } : {}),
      ...(args.modelSha256 !== undefined ? { modelSha256: args.modelSha256 } : {}),
      ...(args.loraSha256 !== undefined ? { loraSha256: args.loraSha256 } : {}),
    });
    backend = llamaBackend;
    mode = 'llama_server';
  }

  let conformalAlpha = 0.10;
  let conformalPath: string | undefined;
  if (args.conformalArg !== undefined) {
    const asNum = Number(args.conformalArg);
    if (Number.isFinite(asNum) && asNum > 0 && asNum < 1 && !fs.existsSync(args.conformalArg)) {
      conformalAlpha = asNum;
    } else {
      conformalPath = path.resolve(args.conformalArg);
      const parsedConf = JSON.parse(fs.readFileSync(conformalPath, 'utf8')) as { alpha?: unknown };
      if (typeof parsedConf.alpha === 'number' && Number.isFinite(parsedConf.alpha) && parsedConf.alpha > 0 && parsedConf.alpha < 1) {
        conformalAlpha = parsedConf.alpha;
      }
    }
  }

  const engine = createDecisionEngine({
    backend,
    ...(args.modelId !== undefined ? { modelId: args.modelId } : {}),
    ...(args.calibratorPath !== undefined ? { calibrationPath: args.calibratorPath } : {}),
    ...(conformalPath !== undefined ? { conformalPath } : {}),
    ...(args.oodPath !== undefined ? { oodIndexPath: args.oodPath } : {}),
    ...(args.promptTemplateFormat !== undefined ? { promptTemplateFormat: args.promptTemplateFormat } : {}),
    conformalAlpha,
    ...(args.noPriorDebiasing ? { usePriorDebiasing: false } : {}),
    ...(args.highAssurance
      ? {
          highAssurance: {
            enabled: true,
            ...(args.highAssuranceRotations !== undefined
              ? { choiceRotations: args.highAssuranceRotations }
              : {}),
          },
        }
      : { highAssurance: false }),
  });

  const predictions: ItemPredictionRecord[] = [];
  const calLogitRows: string[] = [];
  let observedModelId = args.modelId ?? backend.modelId ?? 'local-gguf';

  try {
    await engine.init();

    for (const item of itemsToEval) {
      currentItemId = item.id;
      const { spec, optionKeys } = buildQuestionSpec(item);
      const embRow = embeddingsMap?.get(item.id);
      const request: DecisionRequest = {
        context: {
          text: item.contextText,
          language: item.language,
          ...(embRow !== undefined
            ? { embedding: embRow.embedding, featureSource: embRow.featureSource }
            : {}),
        },
        questions: { q: spec },
        conformalAlpha,
      };
      const verdict: DecisionEvaluationResult = await engine.evaluate(request);
      observedModelId = verdict.receipt.modelId || observedModelId;
      const qRes = verdict.answers['q'];
      if (!qRes) {
        throw new Error(`Missing answer for item "${item.id}"`);
      }

      const probs = optionKeys.map((k) => qRes.probabilities[k] ?? 0);
      const rawProbs = optionKeys.map((k) => qRes.rawProbabilities[k] ?? 0);
      const debiasedLogits = optionKeys.map((k) => {
        const v = qRes.debiasedLogits[k];
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new Error(`Missing finite debiasedLogit for "${item.id}" option "${k}".`);
        }
        return v;
      });
      const predIndex = Math.max(0, optionKeys.indexOf(qRes.topOption));

      let labelIndex: number | undefined;
      if (item.split !== 'ood' && item.expectedAnswer !== undefined) {
        const expectedStr = String(item.expectedAnswer);
        const idx = optionKeys.indexOf(expectedStr);
        if (idx >= 0) labelIndex = idx;
      }

      const expectedStr = item.expectedAnswer !== undefined ? String(item.expectedAnswer) : undefined;
      const correct = labelIndex !== undefined ? predIndex === labelIndex : undefined;
      const covered = expectedStr !== undefined && item.split !== 'ood' ? qRes.conformalSet.includes(expectedStr) : undefined;

      const record: ItemPredictionRecord = {
        id: item.id,
        slice: item.slice,
        split: item.split,
        language: item.language,
        primitive: item.primitive,
        optionKeys,
        probabilities: probs,
        rawProbabilities: rawProbs,
        debiasedLogits,
        topOption: qRes.topOption,
        expectedAbstain: item.expectedAbstain === true || item.split === 'ood',
        predIndex,
        conformalSet: qRes.conformalSet,
        isSingleton: qRes.isSingleton,
        abstained: qRes.abstained,
        oodAbstained: verdict.ood.abstained,
        oodDistance: verdict.ood.distance,
        latencyMs: verdict.receipt.latencyMs,
        promptTokens: verdict.receipt.promptTokens,
        outputTokens: 0,
        wanEgressBytes: 0,
      };
      if (item.expectedAnswer !== undefined) (record as { expectedAnswer: string | number }).expectedAnswer = item.expectedAnswer;
      if (labelIndex !== undefined) (record as { labelIndex: number }).labelIndex = labelIndex;
      if (correct !== undefined) (record as { correct: boolean }).correct = correct;
      if (covered !== undefined) (record as { covered: boolean }).covered = covered;
      if (item.pairId !== undefined) (record as { pairId: string }).pairId = item.pairId;
      if (item.pairRole !== undefined) (record as { pairRole: 'primary' | 'complement' | 'permuted' }).pairRole = item.pairRole;

      predictions.push(record);

      if (args.emitCalLogitsPath !== undefined) {
        if (labelIndex === undefined) {
          throw new Error(`Missing labelIndex for calibration item "${item.id}".`);
        }
        calLogitRows.push(
          JSON.stringify({
            id: item.id,
            logits: debiasedLogits,
            labelIndex,
            language: item.language,
            questionType: item.primitive,
            slice: item.slice,
          }),
        );
      }
    }
  } finally {
    if (llamaBackend) {
      await llamaBackend.close();
    }
  }

  if (args.emitCalLogitsPath !== undefined) {
    fs.mkdirSync(path.dirname(args.emitCalLogitsPath), { recursive: true });
    fs.writeFileSync(args.emitCalLogitsPath, calLogitRows.join('\n') + (calLogitRows.length > 0 ? '\n' : ''), 'utf8');
    const calLogitsSha = sha256File(args.emitCalLogitsPath);
    fs.writeFileSync(
      `${args.emitCalLogitsPath}.sha256`,
      `${calLogitsSha}  ${path.basename(args.emitCalLogitsPath)}\n`,
      'utf8',
    );
  }

  fs.mkdirSync(args.outDir, { recursive: true });
  const runsPath = path.join(args.outDir, 'bench-runs.jsonl');
  const runsContent = predictions.map((p) => JSON.stringify(p)).join('\n') + (predictions.length > 0 ? '\n' : '');
  fs.writeFileSync(runsPath, runsContent, 'utf8');
  const rawRunsSha256 = sha256File(runsPath);
  fs.writeFileSync(`${runsPath}.sha256`, `${rawRunsSha256}  bench-runs.jsonl\n`, 'utf8');

  const slices: readonly BenchmarkSlice[] = [
    'policy_diff_risk',
    'pdpl_injection_guard',
    'retrieval_evidence_grade',
    'enterprise_queue_triage',
    'coherence_complement_pairs',
    'ood_adversarial_probes',
  ];

  const sacDelta = args.sacDelta ?? 0.1;
  const calFittedSac =
    args.sacCalLogitsPath !== undefined
      ? fitSacThresholdsFromCalLogits(args.sacCalLogitsPath, args.calibratorPath, sacDelta)
      : undefined;
  const resolvedThreshold1Pct = args.sacThreshold1Pct ?? calFittedSac?.threshold1Pct;
  const resolvedThreshold5Pct = args.sacThreshold5Pct ?? calFittedSac?.threshold5Pct;
  const sacCalibrationSource: 'cal_oof' | 'explicit_threshold' | 'empirical_sweep' =
    args.sacThreshold1Pct !== undefined || args.sacThreshold5Pct !== undefined
      ? 'explicit_threshold'
      : calFittedSac !== undefined
        ? 'cal_oof'
        : 'empirical_sweep';

  const sacOptions: BenchSacOptions = {
    delta: sacDelta,
    ...(resolvedThreshold1Pct !== undefined ? { threshold1Pct: resolvedThreshold1Pct } : {}),
    ...(resolvedThreshold5Pct !== undefined ? { threshold5Pct: resolvedThreshold5Pct } : {}),
  };

  const bySlice = {} as Record<
    BenchmarkSlice,
    { overall: StratumMetrics; en: StratumMetrics; ar: StratumMetrics }
  >;
  for (const s of slices) {
    const sliceRows = predictions.filter((p) => p.slice === s);
    bySlice[s] = {
      overall: computeStratumMetrics(sliceRows, sacOptions),
      en: computeStratumMetrics(sliceRows.filter((p) => p.language === 'en'), sacOptions),
      ar: computeStratumMetrics(sliceRows.filter((p) => p.language === 'ar'), sacOptions),
    };
  }

  const evaluationMode: 'raw_single_pass' | 'high_assurance' = args.highAssurance
    ? 'high_assurance'
    : 'raw_single_pass';

  const summaryBase = {
    schemaVersion: 1 as const,
    status: 'COMPLETE' as const,
    sealedDataset: lockfileSha256 !== null,
    lockfileSha256,
    datasetSha256,
    evaluatedSplits,
    modelId: observedModelId,
    modelSha256: args.modelSha256 ?? null,
    loraSha256: args.loraSha256 ?? null,
    mode,
    evaluationMode,
    stage: args.stage,
    conformalAlpha,
    sacCalibrationSource,
    totalEvaluated: predictions.length,
    wanEgressBytes: 0 as const,
    outputTokensTotal: 0 as const,
    overall: computeStratumMetrics(predictions, sacOptions),
    byLanguage: {
      en: computeStratumMetrics(predictions.filter((p) => p.language === 'en'), sacOptions),
      ar: computeStratumMetrics(predictions.filter((p) => p.language === 'ar'), sacOptions),
    },
    bySlice,
    rawRunsSha256,
  };

  const summary: BenchmarkSummary = {
    ...summaryBase,
    summarySha256: computeCanonicalSha256(summaryBase),
  };

  const summaryPath = path.join(args.outDir, 'bench-summary.json');
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  const summaryFileSha = sha256File(summaryPath);
  fs.writeFileSync(`${summaryPath}.sha256`, `${summaryFileSha}  bench-summary.json\n`, 'utf8');

  return summary;
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  runBenchmarkEvaluation(parseBenchArgs(process.argv.slice(2)))
    .then((summary) => {
      console.log(JSON.stringify(summary, null, 2));
    })
    .catch((err: unknown) => {
      console.error(`❌ [run-bench] ${(err as Error).message}`);
      process.exit(1);
    });
}
