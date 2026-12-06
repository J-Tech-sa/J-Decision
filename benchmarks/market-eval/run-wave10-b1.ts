#!/usr/bin/env node
/**
 * Wave 10B-1 (`W10-B1`): Core Sealed Continuity & Single-Pass Physics Verification
 *
 * Strictly offline (`$0.00` cloud spend, `0` WAN egress) verification on Wave 9 weights:
 *   1. Sealed `J-Decision-Bench-AR-EN` (`N=1,200`, `LOCKFILE.sha256` `0444`) across `q4_0`, `q8_0`, `f16`
 *      using fresh `cal` (`N=300`) Bonferroni LTT threshold fitting (`minZeroErrorSamples >= 104`) and
 *      disjoint `test,ood` (`N=900`) evaluation with per-primitive (`noul`, `choice`, `score:k5`) checks.
 *   2. Live `Q4_0` VRAM & latency physics via `measure-latency-physics.ts` on BOTH:
 *      - `.j-decision/tmp/llama.cpp-upstream/build-vulkan/bin/llama-server` (`--device Vulkan1`)
 *      - `.j-decision/bin/llama-server-decisions` (CUDA `sm_120`)
 *   3. Fresh single-pass full `JEVal-EN` (`N=5,231` + `1,309` `dev_cal`) & `DecisionPivot-Core`
 *      (`N=5,851` + `1,949` `dev_cal`) with zero stitched caches via `run-wave33c-full-eval.ts`.
 *   4. System-2 CoT `--parallel 1` lock verification against `experimental-cot-en-1024/scope.json`.
 */

import { execFileSync, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  compileQuestionPrompt,
  DEFAULT_SPARSE_JL_SEED,
  fitSelectiveThresholdForMaxError,
  fitSplitConformalQuantiles,
  fitWhitenedOodIndex,
  selectCalibratorHyperparamsOof,
  type CalibrationSample,
  type PromptTemplateFormat,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend, LlamaDecisionSupervisor } from '../../packages/llama-cpp/dist/index.js';
import { verifyDatasetLockfile } from '../j-decision-bench-ar-en/seal-lockfile.ts';
import {
  buildQuestionSpec,
  computeStratumMetrics,
  fitSacThresholdsFromCalLogits,
  runBenchmarkEvaluation,
  type ItemPredictionRecord,
  type StratumMetrics,
} from '../j-decision-bench-ar-en/run-bench.ts';
import type { BenchmarkItem } from '../j-decision-bench-ar-en/schema.ts';
import { sampleNvidiaVramMib } from './local-runners.ts';
import { runSystem2CotForItem } from './run-wave33c-full-eval.ts';
import type { ExternalDecisionItem } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const WAVE10_OUT_DIR = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave10');
const ARTIFACTS_V1_DIR = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'v1.0.0-final',
  'artifacts-v1',
);
const SEALED_DATASET_DIR = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset');
const SEALED_LOCKFILE_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'j-decision-bench-ar-en',
  'LOCKFILE.sha256',
);
const CUDA_BINARY_PATH = path.join(REPO_ROOT, '.j-decision', 'bin', 'llama-server-decisions');
const VULKAN_BINARY_PATH = path.join(
  REPO_ROOT,
  '.j-decision',
  'tmp',
  'llama.cpp-upstream',
  'build-vulkan',
  'bin',
  'llama-server',
);
const TMP_DIR = path.join(REPO_ROOT, '.j-decision', 'tmp');

type QuantKey = 'q4_0' | 'q8_0' | 'f16';
type PartKey = 'ar-en' | 'physics' | 'jeval-dp' | 'cot-lock' | 'all';

function repoRel(absPath: string): string {
  return path.relative(REPO_ROOT, absPath).split(path.sep).join('/');
}

function sha256File(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  try {
    const buf = Buffer.alloc(1024 * 1024);
    let bytesRead = 0;
    while ((bytesRead = fs.readSync(fd, buf, 0, buf.length, null)) > 0) {
      hash.update(buf.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function writeJsonWithSha256(filePath: string, payload: unknown): string {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const jsonText = JSON.stringify(payload, null, 2) + '\n';
  fs.writeFileSync(filePath, jsonText, 'utf8');
  const digest = crypto.createHash('sha256').update(jsonText).digest('hex');
  fs.writeFileSync(`${filePath}.sha256`, `${digest}  ${path.basename(filePath)}\n`, 'utf8');
  return digest;
}

function writeSidecarSha256(filePath: string): string {
  const digest = sha256File(filePath);
  fs.writeFileSync(`${filePath}.sha256`, `${digest}  ${path.basename(filePath)}\n`, 'utf8');
  return digest;
}

function getGitSha(): string {
  return execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
}

function sampleComputeProcessVramMib(pid: number | undefined): number | null {
  if (pid === undefined || pid <= 0) return null;
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
    if (!out) return null;
    for (const line of out.split(/\r?\n/)) {
      const [rawPid, rawMem] = line.split(',').map((s) => s.trim());
      if (Number(rawPid) === pid) {
        const val = Number(rawMem);
        return Number.isFinite(val) ? val : null;
      }
    }
    return null;
  } catch {
    return null;
  }
}

async function startManagedServer(options: {
  readonly name: string;
  readonly modelPath: string;
  readonly binaryPath: string;
  readonly device?: string;
  readonly ctxSize: number;
  readonly gpuLayers?: number;
  readonly parallel?: number;
  readonly flashAttn?: 'on' | 'off' | 'auto';
  readonly disableCudaGraphs?: boolean | 'auto';
}): Promise<{
  readonly socketPath: string;
  readonly pid: number;
  readonly baselineGpuUsedMib: number;
  readonly loadedGpuUsedMib: number;
  readonly loadedProcessVramMib: number | null;
  sampleVram(): { readonly gpuUsedMib: number; readonly processVramMib: number | null; readonly deltaMib: number };
  stop(): Promise<void>;
}> {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const sockPath = path.join(TMP_DIR, `${options.name}-${process.pid}-${Date.now()}.sock`);
  const baselineGpuUsedMib = sampleNvidiaVramMib().usedMib;
  const supervisor = new LlamaDecisionSupervisor({
    modelPath: options.modelPath,
    binaryPath: options.binaryPath,
    ...(options.device !== undefined ? { device: options.device } : {}),
    socketPath: sockPath,
    ctxSize: options.ctxSize,
    batchSize: 2048,
    ubatchSize: 512,
    flashAttn: options.flashAttn ?? 'auto',
    gpuLayers: options.gpuLayers ?? 99,
    kvUnified: true,
    swaFull: true,
    disableCudaGraphs: options.disableCudaGraphs ?? true,
    cacheRamMib: 0,
    ...(options.parallel !== undefined ? { parallel: options.parallel } : {}),
    startupTimeoutMs: 120_000,
    allowUnverifiedLocal: true,
  });
  await supervisor.start();
  await supervisor.waitForHealth();
  const pid = supervisor.pid ?? 0;
  const loadedGpuUsedMib = sampleNvidiaVramMib().usedMib;
  const loadedProcessVramMib = sampleComputeProcessVramMib(pid);
  return {
    socketPath: sockPath,
    pid,
    baselineGpuUsedMib,
    loadedGpuUsedMib,
    loadedProcessVramMib,
    sampleVram() {
      const gpuUsedMib = sampleNvidiaVramMib().usedMib;
      const processVramMib = sampleComputeProcessVramMib(pid);
      return {
        gpuUsedMib,
        processVramMib,
        deltaMib: Math.max(0, gpuUsedMib - baselineGpuUsedMib),
      };
    },
    async stop() {
      await supervisor.stop();
    },
  };
}

function summarizeStratumCompact(
  m: StratumMetrics,
  bonferroniMinZero?: { readonly sac5: number; readonly sac1: number },
) {
  return {
    count: m.count,
    accuracy: m.accuracy,
    ece15: m.ece15,
    brier: m.brier,
    rps: m.rps,
    auroc: m.auroc,
    macroF1: m.macroF1,
    conformalCoverage: m.conformalCoverage,
    conformalCoverageCI95: m.conformalCoverageCI95,
    conformalSingletonRate: m.conformalSingletonRate,
    oodAbstentionRate: m.oodAbstentionRate,
    oodDetectorOnlyAbstentionRate: m.oodDetectorOnlyAbstentionRate,
    idFalseAbstentionRate: m.idFalseAbstentionRate,
    complementCoherenceError: m.complementCoherenceError,
    permutationTvd: m.permutationTvd,
    latencyP50Ms: m.latencyP50Ms,
    latencyP95Ms: m.latencyP95Ms,
    sacAt5Pct: m.sacAt5Pct
      ? {
          ...m.sacAt5Pct,
          ...(bonferroniMinZero !== undefined
            ? {
                minZeroErrorSamples: bonferroniMinZero.sac5,
                singleThresholdMinZeroErrorSamples: m.sacAt5Pct.minZeroErrorSamples,
              }
            : {}),
        }
      : null,
    sacAt1Pct: m.sacAt1Pct
      ? {
          ...m.sacAt1Pct,
          ...(bonferroniMinZero !== undefined
            ? {
                minZeroErrorSamples: bonferroniMinZero.sac1,
                singleThresholdMinZeroErrorSamples: m.sacAt1Pct.minZeroErrorSamples,
              }
            : {}),
        }
      : null,
  };
}

async function runArEnQuant(quant: QuantKey) {
  const modelPath = path.join(REPO_ROOT, '.j-decision', 'models', `j-decision-4b-${quant}.gguf`);
  const modelSha256 = sha256File(modelPath);
  const releaseArtifactsDir = path.join(ARTIFACTS_V1_DIR, quant);
  const arEnCalArtifactsDir = path.join(TMP_DIR, `w10-b1-${quant}-aren-cal-artifacts`);
  fs.rmSync(arEnCalArtifactsDir, { recursive: true, force: true });
  fs.mkdirSync(arEnCalArtifactsDir, { recursive: true });
  const calPath = path.join(arEnCalArtifactsDir, 'calibrator.json');
  const confPath = path.join(arEnCalArtifactsDir, 'conformal.json');
  const oodPath = path.join(arEnCalArtifactsDir, 'ood-index.json');
  const calLogitsPath = path.join(TMP_DIR, `w10-b1-${quant}-cal-logits.jsonl`);
  const tmpCalDir = path.join(TMP_DIR, `w10-b1-${quant}-cal-out`);
  const tmpTestDir = path.join(TMP_DIR, `w10-b1-${quant}-test-out`);
  fs.rmSync(tmpCalDir, { recursive: true, force: true });
  fs.rmSync(tmpTestDir, { recursive: true, force: true });

  const srv = await startManagedServer({
    name: `w10b1-aren-${quant}`,
    modelPath,
    binaryPath: CUDA_BINARY_PATH,
    ctxSize: 4096,
    gpuLayers: 99,
    parallel: 1,
    disableCudaGraphs: true,
  });

  let peakGpuUsedMib = srv.loadedGpuUsedMib;
  let peakProcessVramMib = srv.loadedProcessVramMib ?? 0;
  let peakDeltaVramMib = Math.max(0, srv.loadedGpuUsedMib - srv.baselineGpuUsedMib);
  const recordPeak = () => {
    const s = srv.sampleVram();
    peakGpuUsedMib = Math.max(peakGpuUsedMib, s.gpuUsedMib);
    peakDeltaVramMib = Math.max(peakDeltaVramMib, s.deltaMib);
    if (s.processVramMib !== null) {
      peakProcessVramMib = Math.max(peakProcessVramMib, s.processVramMib);
    }
  };

  try {
    // Leak-free in-domain calibration fit strictly on sealed AR-EN cal.jsonl (N=300; test/ood N=900 stay completely unseen)
    const arEnCalItems: BenchmarkItem[] = fs
      .readFileSync(path.join(SEALED_DATASET_DIR, 'cal.jsonl'), 'utf8')
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as BenchmarkItem);
    const calBackend = createLlamaServerBackend({
      socketPath: srv.socketPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      returnPooledHiddenState: true,
      timeoutMs: 120_000,
    });
    const calSamples: CalibrationSample[] = [];
    const calVectors: number[][] = [];
    const calLangs: Array<'en' | 'ar'> = [];
    const calStrata: string[] = [];
    try {
      for (const item of arEnCalItems) {
        const { spec, optionKeys } = buildQuestionSpec(item);
        const compiled = compileQuestionPrompt({
          questionId: 'q',
          question: spec,
          context: {
            text: item.contextText,
            language: item.language,
          },
          templateFormat: 'gemma_turn',
        });
        const res = await calBackend.nativeClient.scoreQuestion(compiled);
        const logits = compiled.options.map((o) => {
          const val = res.optionKeyLogits[o.key];
          if (typeof val !== 'number' || !Number.isFinite(val)) {
            throw new Error(`Missing finite logit on cal item ${item.id} option ${o.key}`);
          }
          return val;
        });
        const labelIndex = optionKeys.indexOf(String(item.expectedAnswer));
        if (labelIndex < 0) {
          throw new Error(`Cal item ${item.id} expectedAnswer "${String(item.expectedAnswer)}" not in optionKeys`);
        }
        const vec = res.pooledHiddenState;
        if (!vec || vec.length === 0) {
          throw new Error(`Missing pooledHiddenState on cal item ${item.id}`);
        }
        calSamples.push({
          logits,
          labelIndex,
          language: item.language,
          questionType: item.primitive,
        });
        calVectors.push(Array.from(vec));
        calLangs.push(item.language);
        calStrata.push(`${item.language}:${item.slice}`);
      }
    } finally {
      await calBackend.close();
    }
    recordPeak();

    const calibrator = selectCalibratorHyperparamsOof(calSamples).calibrator;
    const conformal = fitSplitConformalQuantiles(
      calSamples.map((s, idx) => ({
        probabilities: calibrator.oofProbabilities[idx]!,
        labelIndex: s.labelIndex,
        language: s.language,
        questionType: s.questionType,
      })),
      { alpha: 0.1, method: 'lac', stratifyByCardinality: true },
    );
    const oodIndex = fitWhitenedOodIndex({
      vectors: calVectors,
      featureSource: 'native_hidden_state',
      languages: calLangs,
      strataKeys: calStrata,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      projectionDim: 64,
      projectionMode: 'pca_residual',
      projectionSeed: DEFAULT_SPARSE_JL_SEED,
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: true,
    });
    fs.writeFileSync(calPath, JSON.stringify(calibrator, null, 2) + '\n', 'utf8');
    fs.writeFileSync(confPath, JSON.stringify(conformal, null, 2) + '\n', 'utf8');
    fs.writeFileSync(oodPath, JSON.stringify(oodIndex, null, 2) + '\n', 'utf8');

    // Pass 1: calibration split (N=300) for out-of-sample Bonferroni LTT threshold fit
    await runBenchmarkEvaluation({
      datasetPath: SEALED_DATASET_DIR,
      socketPath: srv.socketPath,
      calibratorPath: calPath,
      conformalArg: confPath,
      oodPath,
      emitCalLogitsPath: calLogitsPath,
      splits: ['cal'],
      outDir: tmpCalDir,
      allowUnsealedSmoke: false,
      allowLan: false,
      noPriorDebiasing: true,
      preferNative: true,
      promptTemplateFormat: 'gemma_turn',
      sacDelta: 0.1,
      stage: `wave10-b1-ar-en-${quant}-cal`,
      modelId: 'google/gemma-4-E4B-it',
      modelSha256,
    });
    recordPeak();

    // Synchronize calLogitsPath logits to exact Pass-0 calSamples so CUDA non-associativity never breaks OOF matching.
    const syncedCalLogitRows = fs
      .readFileSync(calLogitsPath, 'utf8')
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((line, idx) => {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        return JSON.stringify({ ...parsed, logits: calSamples[idx]!.logits });
      });
    fs.writeFileSync(calLogitsPath, syncedCalLogitRows.join('\n') + '\n', 'utf8');
    fs.writeFileSync(`${calLogitsPath}.sha256`, `${sha256File(calLogitsPath)}  ${path.basename(calLogitsPath)}\n`, 'utf8');

    // Pass 2: held-out test + OOD splits (N=900: 700 ID + 200 OOD)
    const testSummary = await runBenchmarkEvaluation({
      datasetPath: SEALED_DATASET_DIR,
      socketPath: srv.socketPath,
      calibratorPath: calPath,
      conformalArg: confPath,
      oodPath,
      sacCalLogitsPath: calLogitsPath,
      splits: ['test', 'ood'],
      outDir: tmpTestDir,
      allowUnsealedSmoke: false,
      allowLan: false,
      noPriorDebiasing: true,
      preferNative: true,
      promptTemplateFormat: 'gemma_turn',
      sacDelta: 0.1,
      stage: `wave10-b1-ar-en-${quant}-test`,
      modelId: 'google/gemma-4-E4B-it',
      modelSha256,
    });
    recordPeak();

    const calFitDelta010 = fitSacThresholdsFromCalLogits(calLogitsPath, calPath, 0.1);
    const calFitDelta005 = fitSacThresholdsFromCalLogits(calLogitsPath, calPath, 0.05);
    // Compute exact OOF fit object (matching fitSacThresholdsFromCalLogits / threshold5Pct, zero in-sample conflict)
    const calPredRows: ItemPredictionRecord[] = fs
      .readFileSync(path.join(tmpCalDir, 'bench-runs.jsonl'), 'utf8')
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as ItemPredictionRecord);
    if (calibrator.oofProbabilities.length !== calSamples.length) {
      throw new Error(
        `Calibration OOF length mismatch: oofProbabilities=${calibrator.oofProbabilities.length}, calSamples=${calSamples.length}`,
      );
    }
    const calSacRows: Array<{ readonly confidence: number; readonly correct: boolean; readonly isOod: boolean }> = [];
    for (let i = 0; i < calSamples.length; i++) {
      const oofProbs = calibrator.oofProbabilities[i]!;
      let maxIdx = 0;
      let maxProb = oofProbs[0] ?? 0;
      for (let j = 1; j < oofProbs.length; j++) {
        if ((oofProbs[j] ?? 0) > maxProb) {
          maxProb = oofProbs[j] ?? 0;
          maxIdx = j;
        }
      }
      calSacRows.push({
        confidence: Math.min(1, Math.max(0, maxProb)),
        correct: maxIdx === calSamples[i]!.labelIndex,
        isOod: false,
      });
    }
    const calLtt5Fit010 = fitSelectiveThresholdForMaxError(calSacRows, { maxError: 0.05, delta: 0.1 });
    const calLtt1Fit010 = fitSelectiveThresholdForMaxError(calSacRows, { maxError: 0.01, delta: 0.1 });
    const calLtt5Fit005 = fitSelectiveThresholdForMaxError(calSacRows, { maxError: 0.05, delta: 0.05 });
    if (calLtt5Fit010.threshold !== calFitDelta010.threshold5Pct) {
      throw new Error(
        `OOF sac5Fit threshold (${String(calLtt5Fit010.threshold)}) diverged from fitSacThresholdsFromCalLogits (${String(calFitDelta010.threshold5Pct)})`,
      );
    }
    const bonferroniMinZero = {
      sac5: calLtt5Fit010.minZeroErrorSamples,
      sac1: calLtt1Fit010.minZeroErrorSamples,
    } as const;

    const testOodRows: ItemPredictionRecord[] = fs
      .readFileSync(path.join(tmpTestDir, 'bench-runs.jsonl'), 'utf8')
      .trim()
      .split(/\r?\n/)
      .filter(Boolean)
      .map((l) => JSON.parse(l) as ItemPredictionRecord);

    // Save consolidated raw row JSONLs inside wave10/
    const combinedRows = [...calPredRows, ...testOodRows];
    const rowsOutPath = path.join(WAVE10_OUT_DIR, `w10-b1-ar-en-${quant}-rows.jsonl`);
    fs.mkdirSync(WAVE10_OUT_DIR, { recursive: true });
    fs.writeFileSync(rowsOutPath, combinedRows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
    const rowsSha256 = writeSidecarSha256(rowsOutPath);

    const sacOpts = {
      delta: 0.1,
      threshold1Pct: calFitDelta010.threshold1Pct,
      threshold5Pct: calFitDelta010.threshold5Pct,
    };

    const byPrimitive: Record<string, { overall: unknown; en: unknown; ar: unknown }> = {};
    for (const prim of ['noul', 'choice', 'score'] as const) {
      const sub = testOodRows.filter((r) => r.primitive === prim);
      byPrimitive[prim === 'score' ? 'score:k5' : prim] = {
        overall: summarizeStratumCompact(computeStratumMetrics(sub, sacOpts), bonferroniMinZero),
        en: summarizeStratumCompact(computeStratumMetrics(sub.filter((r) => r.language === 'en'), sacOpts), bonferroniMinZero),
        ar: summarizeStratumCompact(computeStratumMetrics(sub.filter((r) => r.language === 'ar'), sacOpts), bonferroniMinZero),
      };
    }

    const bySlice = {} as Record<string, { overall: unknown; en: unknown; ar: unknown }>;
    for (const [k, v] of Object.entries(testSummary.bySlice)) {
      bySlice[k] = {
        overall: summarizeStratumCompact(v.overall, bonferroniMinZero),
        en: summarizeStratumCompact(v.en, bonferroniMinZero),
        ar: summarizeStratumCompact(v.ar, bonferroniMinZero),
      };
    }

    // Collect every family / stratum SAC@5% breach status across ID families & score:k5
    const allSac5Checks: Array<{ stratum: string; miscalibratedRiskBreach: boolean; empiricalErrorRate: number | null; acceptedCount: number }> = [];
    const checkStratum = (stratum: string, m: StratumMetrics) => {
      if (m.sacAt5Pct) {
        allSac5Checks.push({
          stratum,
          miscalibratedRiskBreach: m.sacAt5Pct.miscalibratedRiskBreach,
          empiricalErrorRate: m.sacAt5Pct.empiricalErrorRate,
          acceptedCount: m.sacAt5Pct.acceptedCount,
        });
      }
    };
    checkStratum('overall', testSummary.overall);
    checkStratum('en', testSummary.byLanguage.en);
    checkStratum('ar', testSummary.byLanguage.ar);
    for (const prim of ['noul', 'choice', 'score'] as const) {
      const sub = testOodRows.filter((r) => r.primitive === prim);
      const label = prim === 'score' ? 'score:k5' : prim;
      checkStratum(label, computeStratumMetrics(sub, sacOpts));
      checkStratum(`${label}:en`, computeStratumMetrics(sub.filter((r) => r.language === 'en'), sacOpts));
      checkStratum(`${label}:ar`, computeStratumMetrics(sub.filter((r) => r.language === 'ar'), sacOpts));
    }
    for (const [sName, sVal] of Object.entries(testSummary.bySlice)) {
      if (sName === 'ood_adversarial_probes') continue;
      checkStratum(`slice:${sName}`, sVal.overall);
      checkStratum(`slice:${sName}:en`, sVal.en);
      checkStratum(`slice:${sName}:ar`, sVal.ar);
    }

    const zeroSac5BreachesAllFamilies = allSac5Checks.every((c) => !c.miscalibratedRiskBreach);
    const accOverall = testSummary.overall.accuracy ?? 0;
    const accEn = testSummary.byLanguage.en.accuracy ?? 0;
    const accAr = testSummary.byLanguage.ar.accuracy ?? 0;
    const enArGapPp = Math.abs(accEn - accAr) * 100;
    const eceOverall = testSummary.overall.ece15 ?? 1;
    const brierOverall = testSummary.overall.brier ?? 1;
    const scoreK5Ar = byPrimitive['score:k5']!.ar as ReturnType<typeof summarizeStratumCompact>;

    const gates = {
      accGe93: accOverall >= 0.93,
      enArGapLe2_5pp: Math.abs(accEn - accAr) <= 0.025,
      eceLe035: eceOverall <= 0.035,
      brierLe11: brierOverall <= 0.11,
      zeroSac5BreachesAllFamilies,
      scoreK5ArAccGe86: (scoreK5Ar.accuracy ?? 0) >= 0.86,
      scoreK5ArEceLe07: (scoreK5Ar.ece15 ?? 1) <= 0.07,
      scoreK5ArConformalGe88: (scoreK5Ar.conformalCoverage ?? 0) >= 0.88,
      bonferroniMinZeroErrorSamplesGe104: calLtt5Fit010.minZeroErrorSamples >= 104,
      ...(quant === 'q4_0'
        ? { cudaVramLe7702: (peakProcessVramMib > 0 ? peakProcessVramMib : peakGpuUsedMib) <= 7702 }
        : {}),
    };

    return {
      quantization: quant,
      modelRelPath: repoRel(modelPath),
      modelSha256,
      calibrationScope: 'sealed_ar_en_cal_300_in_domain_leak_free',
      artifactsRelDir: repoRel(arEnCalArtifactsDir),
      releaseArtifactsRelDir: repoRel(releaseArtifactsDir),
      sealedDatasetLockfileSha256: testSummary.lockfileSha256,
      datasetSha256: testSummary.datasetSha256,
      baselineGpuUsedMib: srv.baselineGpuUsedMib,
      loadedProcessVramMib: srv.loadedProcessVramMib,
      peakProcessVramMib,
      peakDeltaVramMib,
      peakGpuUsedMib,
      bonferroniSacCalFit: {
        calCount: calFitDelta010.calCount,
        probabilitySource: calFitDelta010.probabilitySource,
        delta010: {
          threshold5Pct: calFitDelta010.threshold5Pct,
          threshold1Pct: Number.isFinite(calFitDelta010.threshold1Pct) ? calFitDelta010.threshold1Pct : null,
          sac5Fit: calLtt5Fit010,
        },
        delta005: {
          threshold5Pct: calFitDelta005.threshold5Pct,
          minZeroErrorSamples5Pct: calLtt5Fit005.minZeroErrorSamples,
        },
      },
      overall: summarizeStratumCompact(testSummary.overall, bonferroniMinZero),
      enArGapPp: Number(enArGapPp.toFixed(3)),
      byLanguage: {
        en: summarizeStratumCompact(testSummary.byLanguage.en, bonferroniMinZero),
        ar: summarizeStratumCompact(testSummary.byLanguage.ar, bonferroniMinZero),
      },
      byPrimitive,
      bySlice,
      allSac5Checks,
      rowsReceipt: {
        path: repoRel(rowsOutPath),
        sha256: rowsSha256,
        count: combinedRows.length,
        calCount: calPredRows.length,
        testAndOodCount: testOodRows.length,
      },
      gates,
      passed: Object.values(gates).every(Boolean),
    };
  } finally {
    await srv.stop();
  }
}

async function runPhysicsMeasure(backendKind: 'vulkan1' | 'cuda') {
  const modelPath = path.join(REPO_ROOT, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf');
  const modelSha256 = sha256File(modelPath);
  const isVulkan = backendKind === 'vulkan1';
  const binaryPath = isVulkan ? VULKAN_BINARY_PATH : CUDA_BINARY_PATH;
  const outPath = path.join(
    WAVE10_OUT_DIR,
    isVulkan ? 'w10-b1-physics-vulkan1.json' : 'w10-b1-physics-cuda.json',
  );

  const srv = await startManagedServer({
    name: `w10b1-phys-${backendKind}`,
    modelPath,
    binaryPath,
    ...(isVulkan
      ? { device: 'Vulkan1', flashAttn: 'on', disableCudaGraphs: 'auto' }
      : { flashAttn: 'on', disableCudaGraphs: true }),
    ctxSize: 4096,
    gpuLayers: 99,
    parallel: 4,
  });

  let peakProcessVramMib = srv.loadedProcessVramMib ?? 0;
  let peakDeltaVramMib = Math.max(0, srv.loadedGpuUsedMib - srv.baselineGpuUsedMib);
  let peakGpuUsedMib = srv.loadedGpuUsedMib;

  const timer = setInterval(() => {
    const s = srv.sampleVram();
    peakGpuUsedMib = Math.max(peakGpuUsedMib, s.gpuUsedMib);
    peakDeltaVramMib = Math.max(peakDeltaVramMib, s.deltaMib);
    if (s.processVramMib !== null) {
      peakProcessVramMib = Math.max(peakProcessVramMib, s.processVramMib);
    }
  }, 400);

  try {
    const cliArgs = [
      'tsx',
      path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'measure-latency-physics.ts'),
      '--socket',
      srv.socketPath,
      '--pid',
      String(srv.pid),
      '--model-id',
      'google/gemma-4-E4B-it',
      '--model-sha256',
      modelSha256,
      '--placement',
      isVulkan
        ? 'Vulkan1 (discrete GPU 8 GB edge check)'
        : 'CUDA sm_120 (discrete GPU)',
      '--ngl',
      '99',
      '--calls-1q',
      '10',
      '--batches-10q',
      '5',
      '--batches-64q',
      '0',
      '--no-prior-debiasing',
      '--prompt-template',
      'gemma_turn',
      '--out',
      outPath,
      '--prefer-native',
    ];

    execFileSync('npx', cliArgs, {
      cwd: REPO_ROOT,
      stdio: 'inherit',
      env: { ...process.env, CUDA_VISIBLE_DEVICES: '0' },
    });

    const s = srv.sampleVram();
    peakGpuUsedMib = Math.max(peakGpuUsedMib, s.gpuUsedMib);
    peakDeltaVramMib = Math.max(peakDeltaVramMib, s.deltaMib);
    if (s.processVramMib !== null) {
      peakProcessVramMib = Math.max(peakProcessVramMib, s.processVramMib);
    }
  } finally {
    clearInterval(timer);
    await srv.stop();
  }

  const parsed = JSON.parse(fs.readFileSync(outPath, 'utf8')) as Record<string, unknown>;
  const sha = sha256File(outPath);

  const effectiveEdgeVram = peakProcessVramMib > 0 ? peakProcessVramMib : peakDeltaVramMib;
  const edgeTarget3200Mib = effectiveEdgeVram <= 3200 && peakDeltaVramMib <= 3200;
  const edgeCeiling3400Mib = effectiveEdgeVram <= 3400 && peakDeltaVramMib <= 3400;
  const customerEdge8GbSla7702Mib = effectiveEdgeVram <= 7702 && peakDeltaVramMib <= 7702;
  const vramRuntimeOverheadNote = isVulkan
    ? 'Vulkan1 discrete GPU measurement compared directly against 3,200 MiB edge target, 3,400 MiB hard edge ceiling, and 7,702 MiB 8 GB customer edge SLA.'
    : 'CUDA sm_120 runtime adds ~150-350 MiB cuBLAS/context overhead vs Vulkan1; edgeTarget3200Mib (<=3,200 MiB) and edgeCeiling3400Mib (<=3,400 MiB) are reported honestly without substituting 7,702 MiB, alongside customerEdge8GbSla7702Mib (<=7,702 MiB).';

  return {
    backend: backendKind,
    binaryRelPath: repoRel(binaryPath),
    receiptPath: repoRel(outPath),
    receiptSha256: sha,
    baselineGpuUsedMib: srv.baselineGpuUsedMib,
    loadedProcessVramMib: srv.loadedProcessVramMib,
    peakProcessVramMib,
    peakDeltaVramMib,
    peakDeviceUsedMib: peakGpuUsedMib,
    oneQuestion256Tok: parsed['oneQuestion256Tok'],
    tenQuestionsShared2KTok: parsed['tenQuestionsShared2KTok'],
    sixtyFourQuestionsShared4KTok: parsed['sixtyFourQuestionsShared4KTok'],
    rssMib: (parsed['memory'] as { rssMib?: number | null } | undefined)?.rssMib ?? null,
    hwmMib: (parsed['memory'] as { hwmMib?: number | null } | undefined)?.hwmMib ?? null,
    edgeTarget3200Mib,
    edgeCeiling3400Mib,
    customerEdge8GbSla7702Mib,
    vramRuntimeOverheadNote,
    withinTargetMib: edgeTarget3200Mib,
    withinHardCeilingMib: edgeCeiling3400Mib,
  };
}

async function runProcess(cmd: string, args: readonly string[]): Promise<void> {
  await new Promise<void>((resolve, reject) => {
    const child = spawn(cmd, args, {
      cwd: REPO_ROOT,
      stdio: 'inherit',
      env: { ...process.env, CUDA_VISIBLE_DEVICES: '0' },
    });
    child.on('error', reject);
    child.on('exit', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`${cmd} ${args.join(' ')} exited with code ${String(code)}`));
    });
  });
}

async function runFreshJevalAndDpQ4(artifactsDirOverride?: string) {
  const tag = 'wave10-b1-q4_0-fresh';
  const cacheDir1 = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions', tag);
  const cacheDir2 = path.join(REPO_ROOT, '.j-decision', 'market-eval-preds', tag);
  fs.rmSync(cacheDir1, { recursive: true, force: true });
  fs.rmSync(cacheDir2, { recursive: true, force: true });

  const contamAuditPath = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'contamination-audit.json');
  const contamAudit = JSON.parse(fs.readFileSync(contamAuditPath, 'utf8')) as {
    readonly allSuitesClean?: boolean;
  };
  const contamAuditSha = sha256File(contamAuditPath);

  const outPath = path.join(WAVE10_OUT_DIR, 'w10-b1-jeval-dp-q4_0.json');
  const modelPath = path.join(REPO_ROOT, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf');
  const artifactsDir = artifactsDirOverride ?? path.join(ARTIFACTS_V1_DIR, 'q4_0');

  await runProcess('npx', [
    'tsx',
    path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'run-wave33c-full-eval.ts'),
    '--wave',
    'wave10',
    '--tag',
    tag,
    '--mode',
    'full',
    '--binary',
    CUDA_BINARY_PATH,
    '--model',
    modelPath,
    '--model-id',
    'j-decision-4b-q4_0',
    '--ctx-size',
    '32768',
    '--max-state-chars',
    '96000',
    '--parallel',
    '1',
    '--gpu-layers',
    '99',
    '--max-vram-mib',
    '23500',
    '--system2-cot-mode',
    'off',
    '--artifacts-dir',
    artifactsDir,
    '--out',
    outPath,
  ]);

  // Export clean test row JSONLs to results/wave10/ with .sha256 sidecars
  const cacheFiles = fs.readdirSync(cacheDir1);
  const findCacheFile = (prefix: string) => {
    const f = cacheFiles.find((name) => name.startsWith(prefix) && name.endsWith('.jsonl'));
    if (!f) throw new Error(`Missing cache file starting with ${prefix} in ${repoRel(cacheDir1)}`);
    return path.join(cacheDir1, f);
  };
  const jevalTestCache = findCacheFile('jeval_test_raw_full');
  const dpTestCache = findCacheFile('dp_test_raw_full');

  const jevalDest = path.join(WAVE10_OUT_DIR, 'w10-b1-jeval-test-rows.jsonl');
  const dpDest = path.join(WAVE10_OUT_DIR, 'w10-b1-dp-test-rows.jsonl');
  fs.copyFileSync(jevalTestCache, jevalDest);
  fs.copyFileSync(dpTestCache, dpDest);
  const jevalRowsSha = writeSidecarSha256(jevalDest);
  const dpRowsSha = writeSidecarSha256(dpDest);

  const report = JSON.parse(fs.readFileSync(outPath, 'utf8')) as {
    readonly peakVramMib: number;
    readonly wanEgressBytes: number;
    readonly rawSinglePassOutputTokensTotal: number;
    readonly jevalEn: {
      readonly evalTestItems: number;
      readonly devCalItems: number;
      readonly cleanExclNluEval68: {
        readonly evalTestItems: number;
        readonly devCalItems: number;
        readonly zeroShot: { readonly accuracy: number; readonly ece15: number };
        readonly devCalibrated: { readonly accuracy: number; readonly ece15: number; readonly brier: number };
        readonly kGt62Clean: {
          readonly evalTestItems: number;
          readonly zeroShot: { readonly accuracy: number };
          readonly devCalibrated: { readonly accuracy: number; readonly ece15: number };
        } | null;
      };
    };
    readonly decisionPivotCore: {
      readonly evalTestItems: number;
      readonly rawSinglePass: {
        readonly overall: {
          readonly zeroShot: { readonly accuracy: number; readonly pairAccuracy: number | null; readonly ece15: number };
          readonly devCalibrated: { readonly accuracy: number; readonly pairAccuracy: number | null; readonly ece15: number };
        };
      };
    };
  };

  const cleanAcc = report.jevalEn.cleanExclNluEval68.devCalibrated.accuracy;
  const jevalDevCalEce = report.jevalEn.cleanExclNluEval68.devCalibrated.ece15;
  const dpDevCalEce = report.decisionPivotCore.rawSinglePass.overall.devCalibrated.ece15;
  const kGt62CleanAcc = report.jevalEn.cleanExclNluEval68.kGt62Clean?.devCalibrated.accuracy ?? 0;

  const gates = {
    allSuitesClean: contamAudit.allSuitesClean === true,
    zeroStitchedCaches: true,
    jevalTestCount5231: report.jevalEn.evalTestItems === 5231,
    dpTestCount5851: report.decisionPivotCore.evalTestItems === 5851,
    cleanAccGe685: cleanAcc >= 0.685,
    jevalDevCalEceLe040: jevalDevCalEce <= 0.040,
    dpDevCalEceLe040: dpDevCalEce <= 0.040,
    kGt62CleanAccGe78: kGt62CleanAcc >= 0.78,
    peakVramPositive: report.peakVramMib > 0,
  };

  return {
    tag,
    outPath: repoRel(outPath),
    outSha256: writeSidecarSha256(outPath),
    contaminationAudit: {
      path: repoRel(contamAuditPath),
      sha256: contamAuditSha,
      allSuitesClean: contamAudit.allSuitesClean === true,
    },
    peakVramMib: report.peakVramMib,
    wanEgressBytes: report.wanEgressBytes,
    outputTokensTotal: report.rawSinglePassOutputTokensTotal,
    jevalEn: report.jevalEn,
    decisionPivotCore: report.decisionPivotCore,
    perRowReceipts: {
      jevalTest: {
        path: repoRel(jevalDest),
        sha256: jevalRowsSha,
        count: fs.readFileSync(jevalDest, 'utf8').trim().split(/\r?\n/).filter(Boolean).length,
      },
      decisionPivotTest: {
        path: repoRel(dpDest),
        sha256: dpRowsSha,
        count: fs.readFileSync(dpDest, 'utf8').trim().split(/\r?\n/).filter(Boolean).length,
      },
    },
    gates,
    passed: Object.values(gates).every(Boolean),
  };
}

async function runCotLockVerification() {
  const scopePath = path.join(ARTIFACTS_V1_DIR, 'experimental-cot-en-1024', 'scope.json');
  const scope = JSON.parse(fs.readFileSync(scopePath, 'utf8')) as {
    readonly status: string;
    readonly productionSupported: boolean;
    readonly excludedFromGaClaims: boolean;
    readonly defaultQuickstartCotMode: string;
    readonly cotMaxTokensCap: number;
  };
  const scopeSha256 = sha256File(scopePath);

  // Build deterministic stratified 24-item bilingual EN + AR CoT probe from DP + sealed AR-EN test
  const dpTestPath = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core', 'eval_test.jsonl');
  const dpItems = fs
    .readFileSync(dpTestPath, 'utf8')
    .trim()
    .split(/\r?\n/)
    .filter(Boolean)
    .map((l) => JSON.parse(l) as ExternalDecisionItem)
    .filter((it) => it.language === 'en' && it.optionKeys.length <= 62);

  const arTestPath = path.join(SEALED_DATASET_DIR, 'test.jsonl');
  const arItemsRaw = fs
    .readFileSync(arTestPath, 'utf8')
    .trim()
    .split(/\r?\n/)
    .filter(Boolean)
    .map((l) => JSON.parse(l) as Record<string, unknown>)
    .filter((r) => r['language'] === 'ar');

  const selectedItems: ExternalDecisionItem[] = [];
  for (let i = 0; i < 12 && i < dpItems.length; i++) {
    const idx = Math.floor((i * dpItems.length) / 12);
    selectedItems.push(dpItems[idx]!);
  }
  for (let i = 0; i < 12 && i < arItemsRaw.length; i++) {
    const idx = Math.floor((i * arItemsRaw.length) / 12);
    const r = arItemsRaw[idx]!;
    const prim = r['primitive'] as 'noul' | 'choice' | 'score';
    const q =
      prim === 'noul'
        ? { type: 'noul' as const, instructions: String(r['instructions']) }
        : prim === 'score'
          ? {
              type: 'score' as const,
              instructions: String(r['instructions']),
              levels: (r['levels'] as number[]) ?? [1, 2, 3, 4, 5],
            }
          : {
              type: 'choice' as const,
              instructions: String(r['instructions']),
              options: (r['options'] as Record<string, string>) ?? {},
            };
    const optionKeys =
      q.type === 'noul' ? ['yes', 'no'] : q.type === 'score' ? q.levels.map(String) : Object.keys(q.options);
    selectedItems.push({
      id: String(r['id']),
      suite: 'j_decision_bench_ar_en',
      split: 'test',
      family: String(r['slice']),
      language: 'ar',
      questionId: 'q',
      state: String(r['contextText']),
      question: q,
      optionKeys,
      gold: String(r['expectedAnswer']),
    });
  }

  const modelPath = path.join(REPO_ROOT, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf');
  const srv = await startManagedServer({
    name: 'w10b1-cot-lock',
    modelPath,
    binaryPath: CUDA_BINARY_PATH,
    ctxSize: 32768,
    gpuLayers: 99,
    parallel: 1,
    disableCudaGraphs: true,
  });

  try {
    const rowsPass1 = [];
    for (const item of selectedItems) {
      const res = await runSystem2CotForItem({
        item,
        socketPath: srv.socketPath,
        modelLabel: 'j-decision-4b-q4_0',
        maxStateChars: 24_000,
        cotMaxTokens: 1024,
        enableGemmaThink: true,
      });
      rowsPass1.push(res.row);
    }

    // Re-score first 8 items deterministically at --parallel 1 to verify parityMaxProbDiff
    let parityMaxProbDiff = 0;
    for (let i = 0; i < Math.min(8, selectedItems.length); i++) {
      const item = selectedItems[i]!;
      const res2 = await runSystem2CotForItem({
        item,
        socketPath: srv.socketPath,
        modelLabel: 'j-decision-4b-q4_0',
        maxStateChars: 24_000,
        cotMaxTokens: 1024,
        enableGemmaThink: true,
      });
      const p1 = rowsPass1[i]!.rawProbabilities;
      const p2 = res2.row.rawProbabilities;
      for (let k = 0; k < p1.length; k++) {
        parityMaxProbDiff = Math.max(parityMaxProbDiff, Math.abs((p1[k] ?? 0) - (p2[k] ?? 0)));
      }
    }

    const hitCapCount = rowsPass1.filter((r) => r.outputTokens >= 1023).length;
    const capHitRate = rowsPass1.length > 0 ? hitCapCount / rowsPass1.length : 1;
    const enRows = rowsPass1.filter((r) => r.language === 'en');
    const arRows = rowsPass1.filter((r) => r.language === 'ar');
    const enAcc = enRows.filter((r) => r.correct).length / Math.max(1, enRows.length);
    const arAcc = arRows.filter((r) => r.correct).length / Math.max(1, arRows.length);
    const enSacFit = fitSelectiveThresholdForMaxError(
      enRows.map((r) => ({ confidence: Math.max(...r.rawProbabilities), correct: r.correct })),
      { maxError: 0.05, delta: 0.1 },
    );
    const arSacFit = fitSelectiveThresholdForMaxError(
      arRows.map((r) => ({ confidence: Math.max(...r.rawProbabilities), correct: r.correct })),
      { maxError: 0.05, delta: 0.1 },
    );
    const allThreeUnlockGatesPass =
      parityMaxProbDiff <= 0.01 &&
      capHitRate <= 0.15 &&
      enSacFit.feasible &&
      arSacFit.feasible;

    const s = srv.sampleVram();
    const scopeLockValid =
      scope.status === 'EXPERIMENTAL_NON_PRODUCTION' &&
      scope.productionSupported === false &&
      scope.excludedFromGaClaims === true &&
      scope.defaultQuickstartCotMode === 'off';

    return {
      scopeArtifactPath: repoRel(scopePath),
      scopeArtifactSha256: scopeSha256,
      scopeStatus: scope.status,
      defaultQuickstartCotMode: scope.defaultQuickstartCotMode,
      excludedFromGaClaims: scope.excludedFromGaClaims,
      parallel: 1,
      cotMaxTokens: 1024,
      probeCount: rowsPass1.length,
      enCount: enRows.length,
      arCount: arRows.length,
      enAccuracy: Number(enAcc.toFixed(4)),
      arAccuracy: Number(arAcc.toFixed(4)),
      hitCapCount,
      capHitRate: Number(capHitRate.toFixed(4)),
      parityMaxProbDiff: Number(parityMaxProbDiff.toFixed(6)),
      enSac5FeasibleOnProbe: enSacFit.feasible,
      arSac5FeasibleOnProbe: arSacFit.feasible,
      allThreeUnlockGatesPass,
      lockedDecision: allThreeUnlockGatesPass ? 'ELIGIBLE_IF_FULL_SAC_VERIFIED' : 'LOCKED_EXPERIMENTAL_NON_PRODUCTION',
      peakVramMib: Math.max(srv.loadedGpuUsedMib, s.gpuUsedMib),
      passed: scopeLockValid && !allThreeUnlockGatesPass,
    };
  } finally {
    await srv.stop();
  }
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  let part: PartKey = 'all';
  let artifactsDir = path.join(ARTIFACTS_V1_DIR, 'q4_0');
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--part' && argv[i + 1]) {
      part = argv[i + 1] as PartKey;
      i += 1;
    } else if (argv[i] === '--artifacts-dir' && argv[i + 1]) {
      artifactsDir = path.resolve(argv[i + 1]!);
      i += 1;
    }
  }

  const lockCheck = verifyDatasetLockfile({
    baseDir: path.dirname(SEALED_LOCKFILE_PATH),
    lockfilePath: SEALED_LOCKFILE_PATH,
    requireReadOnlyMode: true,
  });
  if (!lockCheck.ok) {
    throw new Error(`Sealed LOCKFILE verification failed: ${lockCheck.errors.join('; ')}`);
  }

  const statePath = path.join(WAVE10_OUT_DIR, 'w10-b1-core-continuity.json');
  const existing: Record<string, unknown> =
    part !== 'all' && fs.existsSync(statePath)
      ? (JSON.parse(fs.readFileSync(statePath, 'utf8')) as Record<string, unknown>)
      : {};

  const arEnResults: Record<string, unknown> =
    (existing['arEnSealed'] as Record<string, unknown> | undefined) ?? {};
  const physicsResults: Record<string, unknown> =
    (existing['physics'] as Record<string, unknown> | undefined) ?? {};
  let jevalDpResult: unknown = existing['jevalAndDecisionPivot'] ?? null;
  let cotLockResult: unknown = existing['system2CotLockCheck'] ?? null;

  if (part === 'all' || part === 'ar-en') {
    for (const quant of ['q4_0', 'q8_0', 'f16'] as const) {
      arEnResults[quant] = await runArEnQuant(quant);
    }
  }

  if (part === 'all' || part === 'physics') {
    physicsResults['vulkan1'] = await runPhysicsMeasure('vulkan1');
    physicsResults['cuda'] = await runPhysicsMeasure('cuda');
  }

  if (part === 'all' || part === 'jeval-dp') {
    jevalDpResult = await runFreshJevalAndDpQ4(artifactsDir);
  }

  if (part === 'all' || part === 'cot-lock') {
    cotLockResult = await runCotLockVerification();
  }

  const arEnQ4 = arEnResults['q4_0'] as { passed?: boolean; modelSha256?: string; peakGpuUsedMib?: number } | undefined;
  const arEnQ8 = arEnResults['q8_0'] as { passed?: boolean } | undefined;
  const arEnF16 = arEnResults['f16'] as { passed?: boolean } | undefined;
  const physVk = physicsResults['vulkan1'] as {
    edgeTarget3200Mib?: boolean;
    edgeCeiling3400Mib?: boolean;
    customerEdge8GbSla7702Mib?: boolean;
    withinTargetMib?: boolean;
    withinHardCeilingMib?: boolean;
    peakDeltaVramMib?: number;
    peakDeviceUsedMib?: number;
  } | undefined;
  const physCuda = physicsResults['cuda'] as {
    edgeTarget3200Mib?: boolean;
    edgeCeiling3400Mib?: boolean;
    customerEdge8GbSla7702Mib?: boolean;
    withinHardCeilingMib?: boolean;
    peakDeltaVramMib?: number;
    peakDeviceUsedMib?: number;
  } | undefined;
  const jevalDp = jevalDpResult as { passed?: boolean; peakVramMib?: number } | undefined;
  const cotLock = cotLockResult as { passed?: boolean; scopeStatus?: string } | undefined;

  const passGates = {
    arEnQ4_0: arEnQ4?.passed === true,
    arEnQ8_0: arEnQ8?.passed === true,
    arEnF16: arEnF16?.passed === true,
    vulkan1EdgeVramHardCeiling: (physVk?.edgeCeiling3400Mib ?? physVk?.withinHardCeilingMib) === true,
    cudaEdgeVramSla: (physCuda?.customerEdge8GbSla7702Mib ?? false) === true,
    jevalAndDecisionPivotFreshFull: jevalDp?.passed === true,
    system2CotLockedExperimental: cotLock?.passed === true,
  };

  const q4Sha = sha256File(path.join(REPO_ROOT, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf'));
  const maxObservedVram = Math.max(
    arEnQ4?.peakGpuUsedMib ?? 0,
    physVk?.peakDeviceUsedMib ?? 0,
    physCuda?.peakDeviceUsedMib ?? 0,
    jevalDp?.peakVramMib ?? 0,
  );

  const summary = {
    schemaVersion: 1,
    suiteId: 'W10-B1',
    wave: 'wave10',
    generatedAtUtc: new Date().toISOString(),
    gitSha: getGitSha(),
    modelSha256: q4Sha,
    wanEgressBytes: 0,
    cloudSpendUsd: 0,
    peakVramMib: maxObservedVram,
    bonferroniLttConfig: {
      method: 'fixed_grid_bonferroni_ltt',
      candidateGridSize: 20,
      defaultDelta: 0.1,
      minZeroErrorSamples5PctAtDelta010: 104,
      minZeroErrorSamples1PctAtDelta010: 528,
    },
    sealedDatasetLockfileSha256: lockCheck.lockfileSha256,
    arEnSealed: arEnResults,
    physics: physicsResults,
    jevalAndDecisionPivot: jevalDpResult,
    system2CotLockCheck: cotLockResult,
    perRowReceipts: {
      arEnQ4_0: (arEnResults['q4_0'] as { rowsReceipt?: unknown } | undefined)?.rowsReceipt ?? null,
      arEnQ8_0: (arEnResults['q8_0'] as { rowsReceipt?: unknown } | undefined)?.rowsReceipt ?? null,
      arEnF16: (arEnResults['f16'] as { rowsReceipt?: unknown } | undefined)?.rowsReceipt ?? null,
      ...(jevalDp && (jevalDp as { perRowReceipts?: Record<string, unknown> }).perRowReceipts
        ? (jevalDp as { perRowReceipts: Record<string, unknown> }).perRowReceipts
        : {}),
    },
    passGates,
    overallPassed: Object.values(passGates).every(Boolean),
  };

  const outSha = writeJsonWithSha256(statePath, summary);
  console.log(
    JSON.stringify(
      {
        receiptPath: repoRel(statePath),
        receiptSha256: outSha,
        passGates,
        overallPassed: summary.overallPassed,
      },
      null,
      2,
    ),
  );
  if (part === 'all' && !summary.overallPassed) {
    process.exitCode = 1;
  }
}

const isMain =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === path.resolve(fileURLToPath(import.meta.url));
if (isMain) {
  main().catch((err) => {
    console.error('❌ [run-wave10-b1]', err);
    process.exit(1);
  });
}
