#!/usr/bin/env node
/**
 * Wave 3.3c $0 Local RTX 4060 / CPU Diagnostic Runner (D1-D5).
 *
 * Strictly zero RunPod spin-ups and $0.00 cloud spend.
 * Sequentially executes:
 *   D1: Offline Conformal Coverage + LOO Audit across RUN-034, RUN-035, RUN-036
 *   D2: Context Truncation Isolation (--ctx-size 12288 vs max safe high ctx <= 7,702 MiB VRAM)
 *   D3: Orthogonal Thin-QR/SVD Rank-64 F16 LoRA Soups (w in {0.25, 0.50, 0.75}) vs Parents & Base
 *   D4: /v1/decisions SWA Long-Context Parity (T in {128, 1024, 2048, 4096}) + Offline HF QAT Cache Check
 *   D5: 0-Token vs HA Rotation vs system2_cot (<|channel>thought) on DecisionPivot Failures
 */

import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  applyStratifiedCalibration,
  buildConformalPredictionSet,
  compileQuestionPrompt,
  fitSplitConformalQuantiles,
  parseSplitConformalArtifact,
  softmax,
  type ConformalCalibrationSample,
  type LanguageTag,
  type QuestionPrimitiveType,
  type SplitConformalArtifact,
  type StratifiedTemperatureCalibrator,
} from '../../packages/core/dist/index.js';
import { LOCAL_PATHS, requireLocalPath, runJDecisionLocalSuite, startLocalLlamaServer } from './local-runners.ts';
import { computeSuiteMetrics } from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const TMP_DIR = path.join(REPO_ROOT, '.j-decision', 'tmp');
const V33A_LORA = path.join(REPO_ROOT, 'training', 'checkpoints', 'wave33a-e4b-pilot', 'j-decision-e4b-rlcd-f16.gguf');
const V33A_V2_LORA = path.join(
  REPO_ROOT,
  'training',
  'checkpoints',
  'wave33a-v2-e4b-pilot',
  'j-decision-e4b-rlcd-f16.gguf',
);

function resolvePythonBin(): string {
  const envOverride = process.env.J_DECISION_LIVE_PYTHON?.trim();
  const candidates = [
    ...(envOverride ? [envOverride] : []),
    path.resolve(REPO_ROOT, '.venv', 'bin', 'python'),
    'python3',
  ];
  for (const c of candidates) {
    if (c === 'python3' || fs.existsSync(c)) {
      return c;
    }
  }
  return 'python3';
}

function loadJsonl<T>(p: string): T[] {
  return fs
    .readFileSync(p, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
}

function buildStratifiedJevalTestSlice(): ExternalDecisionItem[] {
  const items = loadJsonl<ExternalDecisionItem>(
    path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'jeval', 'eval_test.jsonl'),
  );
  const bySrc = new Map<string, ExternalDecisionItem[]>();
  for (const it of items) {
    const arr = bySrc.get(it.family) ?? [];
    if (arr.length < 30) arr.push(it);
    bySrc.set(it.family, arr);
  }
  return Array.from(bySrc.values()).flat();
}

interface CalLogitRow {
  readonly id: string;
  readonly logits: readonly number[];
  readonly labelIndex: number;
  readonly language: LanguageTag;
  readonly questionType: QuestionPrimitiveType;
  readonly slice?: string;
}

interface BenchRunRow {
  readonly id: string;
  readonly slice: string;
  readonly split: string;
  readonly language: LanguageTag;
  readonly primitive: QuestionPrimitiveType;
  readonly optionKeys: readonly string[];
  readonly probabilities: readonly number[];
  readonly rawProbabilities: readonly number[];
  readonly debiasedLogits: readonly number[];
  readonly expectedAnswer: string | number;
  readonly oodAbstained: boolean;
}

function evalConformalVariant(params: {
  readonly testRows: readonly BenchRunRow[];
  readonly probsByRow: ReadonlyArray<readonly number[]>;
  readonly quantiles: SplitConformalArtifact;
  readonly forceNonEmpty: boolean;
}): {
  readonly coverage: number;
  readonly emptyRate: number;
  readonly singletonRate: number;
  readonly meanSetSize: number;
} {
  let covered = 0;
  let empty = 0;
  let singleton = 0;
  let sumSize = 0;

  for (let i = 0; i < params.testRows.length; i++) {
    const r = params.testRows[i]!;
    const probs = params.probsByRow[i]!;
    const numericLevels = r.primitive === 'score' ? r.optionKeys.map((_, idx) => idx + 1) : undefined;
    const res = buildConformalPredictionSet({
      probabilities: probs,
      optionKeys: r.optionKeys,
      language: r.language,
      questionType: r.primitive,
      quantiles: params.quantiles,
      allowEmptySet: true,
      ...(numericLevels !== undefined ? { numericLevels } : {}),
    });

    let cSet = res.conformalSet.slice();
    if (cSet.length === 0) {
      empty += 1;
      if (params.forceNonEmpty) {
        let bestIdx = 0;
        for (let k = 1; k < probs.length; k++) {
          if ((probs[k] ?? 0) > (probs[bestIdx] ?? 0)) bestIdx = k;
        }
        cSet = [r.optionKeys[bestIdx]!];
      }
    }
    if (cSet.length === 1) singleton += 1;
    sumSize += cSet.length;
    if (cSet.includes(String(r.expectedAnswer))) covered += 1;
  }

  const n = Math.max(1, params.testRows.length);
  return {
    coverage: Number((covered / n).toFixed(6)),
    emptyRate: Number((empty / n).toFixed(6)),
    singletonRate: Number((singleton / n).toFixed(6)),
    meanSetSize: Number((sumSize / n).toFixed(6)),
  };
}

function computeLooCalCoverage(params: {
  readonly calSamples: readonly ConformalCalibrationSample[];
  readonly method: 'lac' | 'raps';
  readonly alpha: number;
  readonly forceNonEmpty: boolean;
}): number {
  let covered = 0;
  const n = params.calSamples.length;
  for (let i = 0; i < n; i++) {
    const train: ConformalCalibrationSample[] = [];
    for (let j = 0; j < n; j++) {
      if (j !== i) train.push(params.calSamples[j]!);
    }
    const q = fitSplitConformalQuantiles(train, {
      method: params.method,
      alpha: params.alpha,
      rapsLambda: 0.01,
      rapsKReg: 1,
      minLanguageSamples: 20,
    });
    const held = params.calSamples[i]!;
    const opts = held.probabilities.map((_, idx) => String(idx));
    const res = buildConformalPredictionSet({
      probabilities: held.probabilities,
      optionKeys: opts,
      language: held.language,
      questionType: 'choice',
      quantiles: q,
      allowEmptySet: true,
    });
    let inc = res.includedIndices.slice();
    if (inc.length === 0 && params.forceNonEmpty) {
      let best = 0;
      for (let k = 1; k < held.probabilities.length; k++) {
        if ((held.probabilities[k] ?? 0) > (held.probabilities[best] ?? 0)) best = k;
      }
      inc = [best];
    }
    if (inc.includes(held.labelIndex)) covered += 1;
  }
  return Number((covered / Math.max(1, n)).toFixed(6));
}

function runD1ConformalAudit(): Record<string, unknown> {
  const runs = [
    {
      runId: 'RUN-034',
      label: 'wave-2.7b-v6.3-s1',
      calibratorPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-2.7b/artifacts/gemma-4-e4b-lora-v6.3-s1-hiercal/calibrator.json'),
      conformalPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-2.7b/artifacts/gemma-4-e4b-lora-v6.3-s1-hiercal/conformal.json'),
      runsPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-2.7b/run-034-gemma-4-e4b-stage3-lora-v6.3-s1-raw/bench-runs.jsonl'),
      calLogitsPath: undefined,
    },
    {
      runId: 'RUN-035',
      label: 'wave-3.3a-pilot',
      calibratorPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a/artifacts/wave33a-pilot-hiercal/calibrator.json'),
      conformalPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a/artifacts/wave33a-pilot-hiercal/conformal.json'),
      runsPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a/run-035-gemma-4-e4b-stage3-lora-wave33a-pilot-raw/bench-runs.jsonl'),
      calLogitsPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a/artifacts/wave33a-pilot-hiercal/cal-logits.jsonl'),
    },
    {
      runId: 'RUN-036',
      label: 'wave-3.3a-v2-pilot',
      calibratorPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a-v2/artifacts/wave33a-v2-pilot-hiercal/calibrator.json'),
      conformalPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a-v2/artifacts/wave33a-v2-pilot-hiercal/conformal.json'),
      runsPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a-v2/run-036-gemma-4-e4b-stage3-lora-wave33a-v2-pilot-raw/bench-runs.jsonl'),
      calLogitsPath: path.join(REPO_ROOT, 'benchmarks/j-decision-bench-ar-en/results/wave-3.3a-v2/artifacts/wave33a-v2-pilot-hiercal/cal-logits.jsonl'),
    },
  ];

  const report: Record<string, unknown> = {};
  for (const r of runs) {
    const calibrator = JSON.parse(fs.readFileSync(r.calibratorPath, 'utf8')) as StratifiedTemperatureCalibrator;
    const conformalLac = parseSplitConformalArtifact(JSON.parse(fs.readFileSync(r.conformalPath, 'utf8')));
    const allRows = loadJsonl<BenchRunRow>(r.runsPath);
    const testRows = allRows.filter((row) => row.split === 'test');

    const postOodProbs = testRows.map((row) => row.probabilities);
    const preOodProbs = testRows.map((row) =>
      applyStratifiedCalibration(row.debiasedLogits, row.language, row.primitive, calibrator).probabilities,
    );

    // Check max prob diff on non-OOD rows to verify calibration faithfulness
    let maxNonOodDiff = 0;
    for (let i = 0; i < testRows.length; i++) {
      if (!testRows[i]!.oodAbstained) {
        for (let k = 0; k < preOodProbs[i]!.length; k++) {
          maxNonOodDiff = Math.max(maxNonOodDiff, Math.abs((preOodProbs[i]![k] ?? 0) - (postOodProbs[i]![k] ?? 0)));
        }
      }
    }

    // Reconstruct 300 cal ConformalCalibrationSample entries from calibrator oofProbabilities + calLogits (or infer EN/AR order from cal-logits or RUN-035 alignment)
    const calLogitRefPath = r.calLogitsPath ?? runs[1]!.calLogitsPath!;
    const calLogitRows = loadJsonl<CalLogitRow>(calLogitRefPath);
    const oofProbs = calibrator.oofProbabilities!;
    const calSamples: ConformalCalibrationSample[] = calLogitRows.map((c, idx) => ({
      probabilities: oofProbs[idx]!,
      labelIndex: c.labelIndex,
      language: c.language,
    }));
    const rapsQuantiles = fitSplitConformalQuantiles(calSamples, {
      method: 'raps',
      alpha: 0.10,
      rapsLambda: 0.01,
      rapsKReg: 1,
      minLanguageSamples: 20,
    });

    const variants = {
      historicalBuggyPostOodEmptyAllowed: evalConformalVariant({
        testRows,
        probsByRow: postOodProbs,
        quantiles: conformalLac,
        forceNonEmpty: false,
      }),
      lacNonEmptyOnlyPostOod: evalConformalVariant({
        testRows,
        probsByRow: postOodProbs,
        quantiles: conformalLac,
        forceNonEmpty: true,
      }),
      lacPreOodDiscountOnlyEmptyAllowed: evalConformalVariant({
        testRows,
        probsByRow: preOodProbs,
        quantiles: conformalLac,
        forceNonEmpty: false,
      }),
      lacNonEmptyAndPreOodDiscount: evalConformalVariant({
        testRows,
        probsByRow: preOodProbs,
        quantiles: conformalLac,
        forceNonEmpty: true,
      }),
      rapsNonEmptyAndPreOodDiscount: evalConformalVariant({
        testRows,
        probsByRow: preOodProbs,
        quantiles: rapsQuantiles,
        forceNonEmpty: true,
      }),
    };

    const calLoo = {
      reportedInSampleEmpiricalCoverageOob: conformalLac.empiricalCoverageOob,
      lacEmptyAllowedLooCoverage: computeLooCalCoverage({
        calSamples,
        method: 'lac',
        alpha: 0.10,
        forceNonEmpty: false,
      }),
      lacNonEmptyLooCoverage: computeLooCalCoverage({
        calSamples,
        method: 'lac',
        alpha: 0.10,
        forceNonEmpty: true,
      }),
      rapsNonEmptyLooCoverage: computeLooCalCoverage({
        calSamples,
        method: 'raps',
        alpha: 0.10,
        forceNonEmpty: true,
      }),
    };

    report[r.runId] = {
      label: r.label,
      testCount: testRows.length,
      oodAbstainedOnIdCount: testRows.filter((x) => x.oodAbstained).length,
      maxNonOodCalibrationDiff: Number(maxNonOodDiff.toExponential(3)),
      conformalGlobalQuantile: conformalLac.globalQuantile,
      rapsGlobalQuantile: rapsQuantiles.globalQuantile,
      calLooAudit: calLoo,
      testVariants: variants,
    };
  }
  return report;
}

async function runD2ContextTruncation(): Promise<Record<string, unknown>> {
  const jevalTestSlice = buildStratifiedJevalTestSlice();
  const truncatedIds = new Set(jevalTestSlice.filter((it) => it.state.length > 24_000).map((it) => it.id));
  const truncatedItems = jevalTestSlice.filter((it) => truncatedIds.has(it.id));

  // Cached historical breakdown (v6.3-s1 vs wave33a vs wave33a-v2)
  const summarizeCache = (cacheFile: string): Record<string, unknown> | null => {
    if (!fs.existsSync(cacheFile)) return null;
    const rows = loadJsonl<ModelPredictionRow>(cacheFile).filter((r) => jevalTestSlice.some((it) => it.id === r.id));
    const tr = rows.filter((r) => truncatedIds.has(r.id));
    const ntr = rows.filter((r) => !truncatedIds.has(r.id));
    return {
      totalCount: rows.length,
      totalAcc: rows.length ? Number((rows.filter((r) => r.correct).length / rows.length).toFixed(6)) : 0,
      truncatedCount: tr.length,
      truncatedAcc: tr.length ? Number((tr.filter((r) => r.correct).length / tr.length).toFixed(6)) : 0,
      nonTruncatedCount: ntr.length,
      nonTruncatedAcc: ntr.length ? Number((ntr.filter((r) => r.correct).length / ntr.length).toFixed(6)) : 0,
    };
  };

  const cachedBreakdown = {
    v63_s1: summarizeCache(path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/jeval_test_jdec_raw.jsonl')),
    wave33a: summarizeCache(path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/wave33a-e4b-pilot/jeval_test_slice_raw.jsonl')),
    wave33a_v2: summarizeCache(path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/wave33a-v2-e4b-pilot/jeval_test_slice_raw.jsonl')),
  };

  // Stratified sample of up to 4 items per truncated family across all 7 long families (~26 items)
  // to test 24k vs 48k high-ctx within a practical local RTX 4060 runtime (~15 min instead of ~3 hrs).
  const byFamily = new Map<string, ExternalDecisionItem[]>();
  for (const it of truncatedItems) {
    const arr = byFamily.get(it.family) ?? [];
    if (arr.length < 4) arr.push(it);
    byFamily.set(it.family, arr);
  }
  const sampledTruncated = Array.from(byFamily.values()).flat();
  const sampledIdSet = new Set(sampledTruncated.map((it) => it.id));

  const loadCachedSliceSubset = (cacheFile: string): Record<string, unknown> | null => {
    if (!fs.existsSync(cacheFile)) return null;
    const rows = loadJsonl<ModelPredictionRow>(cacheFile).filter((r) => sampledIdSet.has(r.id));
    if (rows.length === 0) return null;
    const met = computeSuiteMetrics({ modelLabel: path.basename(cacheFile), modeLabel: 'zero_shot', testRows: rows, useCalibrated: false });
    return {
      source: 'cached_24k_slice',
      ctxSize: 12288,
      count: rows.length,
      stillTruncatedCount: rows.filter((x) => x.truncated).length,
      accuracy: met.accuracy,
      ece15: met.ece15,
    };
  };

  // Probe highest safe high-ctx config <= 7,702 MiB VRAM
  const tryConfigs: Array<{ ctxSize: number; swaFull: boolean }> = [
    { ctxSize: 16384, swaFull: true },
    { ctxSize: 16384, swaFull: false },
    { ctxSize: 14336, swaFull: false },
  ];
  let chosenHighCtx: { ctxSize: number; swaFull: boolean; vramMib: number } | null = null;
  const ctxProbes: Array<Record<string, unknown>> = [];

  for (const cfg of tryConfigs) {
    try {
      const s = await startLocalLlamaServer({
        name: `d2-ctx-probe-${cfg.ctxSize}-${cfg.swaFull}`,
        loraPath: V33A_LORA,
        ctxSize: cfg.ctxSize,
        swaFull: cfg.swaFull,
        gpuLayers: 99,
      });
      ctxProbes.push({ ...cfg, status: 'OK', peakVramMib: s.peakVramMib });
      await s.stop();
      chosenHighCtx = { ...cfg, vramMib: s.peakVramMib };
      break;
    } catch (err) {
      ctxProbes.push({ ...cfg, status: 'FAILED', error: err instanceof Error ? err.message : String(err) });
    }
  }

  const models: Array<{ label: string; loraPath?: string; cached24kPath?: string }> = [
    { label: 'base-e4b' },
    { label: 'wave33a', loraPath: V33A_LORA, cached24kPath: path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/wave33a-e4b-pilot/jeval_test_slice_raw.jsonl') },
    { label: 'wave33a-v2', loraPath: V33A_V2_LORA, cached24kPath: path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/wave33a-v2-e4b-pilot/jeval_test_slice_raw.jsonl') },
  ];

  const liveRuns: Record<string, unknown> = {};
  for (const m of models) {
    const outM: Record<string, unknown> = {};
    if (m.cached24kPath) {
      outM.at24kChars = loadCachedSliceSubset(m.cached24kPath);
    } else {
      // Live 24K chars baseline only for Base E4B (no cached run exists)
      const srvStd = await startLocalLlamaServer({
        name: `d2-std-${m.label}`,
        ctxSize: 12288,
        swaFull: true,
        gpuLayers: 99,
      });
      try {
        const resStd = await runJDecisionLocalSuite({
          items: sampledTruncated,
          socketPath: srvStd.socketPath,
          highAssurance: false,
          modelLabel: `${m.label}-24k`,
          maxStateChars: 24_000,
          progressEvery: 26,
        });
        const metStd = computeSuiteMetrics({ modelLabel: m.label, modeLabel: 'zero_shot', testRows: resStd.rows, useCalibrated: false });
        outM.at24kChars = {
          source: 'live_24k',
          ctxSize: 12288,
          peakVramMib: Math.max(srvStd.peakVramMib, resStd.peakVramMib),
          count: resStd.rows.length,
          stillTruncatedCount: resStd.rows.filter((x) => x.truncated).length,
          accuracy: metStd.accuracy,
          ece15: metStd.ece15,
        };
      } finally {
        await srvStd.stop();
      }
    }

    // Expanded 48K chars at highest safe high-ctx
    if (chosenHighCtx) {
      const srvHigh = await startLocalLlamaServer({
        name: `d2-high-${m.label}`,
        ...(m.loraPath !== undefined ? { loraPath: m.loraPath } : {}),
        ctxSize: chosenHighCtx.ctxSize,
        swaFull: chosenHighCtx.swaFull,
        gpuLayers: 99,
      });
      try {
        const resHigh = await runJDecisionLocalSuite({
          items: sampledTruncated,
          socketPath: srvHigh.socketPath,
          highAssurance: false,
          modelLabel: `${m.label}-48k`,
          maxStateChars: 48_000,
          progressEvery: 26,
        });
        const metHigh = computeSuiteMetrics({ modelLabel: m.label, modeLabel: 'zero_shot', testRows: resHigh.rows, useCalibrated: false });
        outM.at48kChars = {
          ctxSize: chosenHighCtx.ctxSize,
          swaFull: chosenHighCtx.swaFull,
          peakVramMib: Math.max(srvHigh.peakVramMib, resHigh.peakVramMib),
          count: resHigh.rows.length,
          stillTruncatedCount: resHigh.rows.filter((x) => x.truncated).length,
          accuracy: metHigh.accuracy,
          ece15: metHigh.ece15,
        };
      } finally {
        await srvHigh.stop();
      }
    }
    liveRuns[m.label] = outM;
  }

  return {
    truncatedItemCountInJevalSlice: truncatedItems.length,
    liveSampledTruncatedCount: sampledTruncated.length,
    sampledFamilies: Array.from(byFamily.keys()),
    highCtxProbes: ctxProbes,
    chosenHighCtx,
    cachedBreakdown,
    liveTruncatedSliceRuns: liveRuns,
  };
}

async function runD3SoupDiagnostic(pythonBin: string): Promise<Record<string, unknown>> {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const probePath = path.join(TMP_DIR, 'd3-disjoint-probe-seed99991.jsonl');
  const soupOut = execFileSync(
    pythonBin,
    [
      path.join(REPO_ROOT, 'training/local_diagnostics_d1_d5.py'),
      'build-soups',
      '--lora-a', V33A_LORA,
      '--lora-b', V33A_V2_LORA,
      '--out-dir', TMP_DIR,
      '--rank', '64',
      '--weights', '0.25', '0.50', '0.75',
    ],
    { encoding: 'utf8' },
  );
  const soupSummary = JSON.parse(soupOut) as { soups: Array<{ weightB: number; path: string; sha256: string }> };

  const probeBuildOut = execFileSync(
    pythonBin,
    [
      path.join(REPO_ROOT, 'training/local_diagnostics_d1_d5.py'),
      'build-probe',
      '--seed', '99991',
      '--out', probePath,
    ],
    { encoding: 'utf8' },
  );
  const probeMeta = JSON.parse(probeBuildOut) as Record<string, unknown>;
  const probeItems = loadJsonl<ExternalDecisionItem>(probePath);

  const candidates: Array<{ label: string; loraPath?: string }> = [
    { label: 'base-e4b' },
    { label: 'wave33a-w0.00', loraPath: V33A_LORA },
    ...soupSummary.soups.map((s) => ({
      label: `soup-w${s.weightB.toFixed(2)}`,
      loraPath: path.isAbsolute(s.path) ? s.path : path.resolve(REPO_ROOT, s.path),
    })),
    { label: 'wave33a-v2-w1.00', loraPath: V33A_V2_LORA },
  ];

  const evalResults: Record<string, unknown> = {};
  for (const c of candidates) {
    const srv = await startLocalLlamaServer({
      name: `d3-${c.label}`,
      ...(c.loraPath !== undefined ? { loraPath: c.loraPath } : {}),
      ctxSize: 8192,
      swaFull: true,
      gpuLayers: 99,
    });
    try {
      const res = await runJDecisionLocalSuite({
        items: probeItems,
        socketPath: srv.socketPath,
        highAssurance: false,
        modelLabel: c.label,
        progressEvery: 48,
      });
      const overall = computeSuiteMetrics({ modelLabel: c.label, modeLabel: 'zero_shot', testRows: res.rows, useCalibrated: false });
      const bySlice: Record<string, unknown> = {};
      for (const sName of ['score_en', 'score_ar', 'noul_coherence', 'choice_contrast']) {
        const sub = res.rows.filter((r) => r.subtrack === sName);
        if (sub.length > 0) {
          const m = computeSuiteMetrics({ modelLabel: `${c.label}:${sName}`, modeLabel: 'zero_shot', testRows: sub, useCalibrated: false });
          bySlice[sName] = {
            count: sub.length,
            accuracy: m.accuracy,
            ece15: m.ece15,
            pairAccuracy: m.pairAccuracy,
          };
        }
      }
      evalResults[c.label] = {
        peakVramMib: Math.max(srv.peakVramMib, res.peakVramMib),
        overall: {
          accuracy: overall.accuracy,
          ece15: overall.ece15,
          pairAccuracy: overall.pairAccuracy,
        },
        bySlice,
      };
    } finally {
      await srv.stop();
    }
  }

  return {
    geometry: soupSummary,
    probeMeta,
    evaluations: evalResults,
  };
}

async function runD4ParityAndQatCheck(pythonBin: string): Promise<Record<string, unknown>> {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const snapPath = path.join(TMP_DIR, 'd4-server-snapshot.json');
  const outPath = path.join(TMP_DIR, 'd4-parity-report.json');

  const srv = await startLocalLlamaServer({
    name: 'd4-parity-v2',
    loraPath: V33A_V2_LORA,
    ctxSize: 16384,
    swaFull: true,
    parallel: 1,
    gpuLayers: 99,
  });
  try {
    execFileSync(
      pythonBin,
      [
        path.join(REPO_ROOT, 'training/local_diagnostics_d1_d5.py'),
        'collect-server-d4',
        '--socket-path', srv.socketPath,
        '--lengths', '128', '1024', '2048', '4096',
        '--out', snapPath,
      ],
      { encoding: 'utf8' },
    );
  } finally {
    await srv.stop();
  }

  // Host CPU PyTorch check runs strictly after llama-server stop (avoids 8 GB VRAM OOM on 42/42 dequantized blocks)
  execFileSync(
    pythonBin,
    [
      path.join(REPO_ROOT, 'training/local_diagnostics_d1_d5.py'),
      'compare-torch-d4',
      '--base-model', requireLocalPath('baseModelGguf'),
      '--lora', V33A_V2_LORA,
      '--snapshot', snapPath,
      '--compute-dtype', 'bfloat16',
      '--out', outPath,
    ],
    { encoding: 'utf8', maxBuffer: 16 * 1024 * 1024 },
  );
  return JSON.parse(fs.readFileSync(outPath, 'utf8')) as Record<string, unknown>;
}

function udsPostJson(socketPath: string, endpoint: string, payload: unknown): Promise<Record<string, unknown>> {
  const body = JSON.stringify(payload);
  return new Promise((resolve, reject) => {
    const req = http.request(
      {
        socketPath,
        path: endpoint,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(body, 'utf8'),
        },
        timeout: 120_000,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          const text = Buffer.concat(chunks).toString('utf8');
          if ((res.statusCode ?? 500) >= 300) {
            reject(new Error(`HTTP ${res.statusCode} ${endpoint}: ${text.slice(0, 200)}`));
            return;
          }
          resolve(JSON.parse(text) as Record<string, unknown>);
        });
      },
    );
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

function sanitizeQuestionForD5(q: ExternalDecisionItem['question']): ExternalDecisionItem['question'] {
  if (q.type !== 'choice') {
    return q;
  }
  const cleanOpts: Record<string, string> = {};
  for (const [k, v] of Object.entries(q.options)) {
    const trimmed = typeof v === 'string' ? v.trim() : '';
    cleanOpts[k] = trimmed.length > 0 ? v : '-';
  }
  return {
    type: 'choice',
    instructions: q.instructions.trim().length > 0 ? q.instructions : 'Select the best option.',
    options: cleanOpts,
  };
}

function selectSentinelForD5(tokens: readonly string[]): string {
  const candidates = [']', '|', '~', '\n', '\t'];
  for (const ch of candidates) {
    if (!tokens.includes(ch)) return ch;
  }
  for (let code = 0x21; code <= 0x7e; code++) {
    const ch = String.fromCharCode(code);
    if (!tokens.includes(ch)) return ch;
  }
  throw new Error('No free sentinel token found for D5 logit_bias.');
}

async function runSystem2CotSuite(params: {
  readonly items: readonly ExternalDecisionItem[];
  readonly socketPath: string;
  readonly modelLabel: string;
}): Promise<Record<string, unknown>> {
  let okCount = 0;
  let totalOutputTokens = 0;
  let emptyThoughtCount = 0;
  let sumThoughtChars = 0;
  const latencies: number[] = [];
  const byGroup = new Map<string, boolean[]>();

  for (const it of params.items) {
    const t0 = performance.now();
    const compiled = compileQuestionPrompt({
      questionId: it.questionId,
      question: sanitizeQuestionForD5(it.question),
      context: { text: it.state, domain: it.family, language: it.language },
      templateFormat: 'gemma_turn',
    });
    const marker = '<|channel>thought\n<channel|>';
    const markerIdx = compiled.prompt.indexOf(marker);
    if (markerIdx < 0) {
      throw new Error(`Missing gemma_turn thought marker in prompt for ${it.id}`);
    }
    const prefixBeforeThought = compiled.prompt.slice(0, markerIdx + '<|channel>thought\n'.length);
    const suffixAfterThought = compiled.prompt.slice(markerIdx + marker.length);

    // 1. Bounded chain-of-thought generation inside <|channel>thought ... <channel|>
    const cotResp = (await udsPostJson(params.socketPath, '/completion', {
      prompt: prefixBeforeThought,
      n_predict: 256,
      temperature: 0.0,
      top_k: 1,
      stop: ['<channel|>', '<turn|>', '<eos>'],
      cache_prompt: true,
    })) as { content?: string; tokens_predicted?: number };

    const rawThought = typeof cotResp.content === 'string' ? cotResp.content.trim() : '';
    if (rawThought.length === 0) emptyThoughtCount += 1;
    sumThoughtChars += rawThought.length;
    totalOutputTokens += typeof cotResp.tokens_predicted === 'number' ? cotResp.tokens_predicted : 0;

    // 2. Constrained single-token answer readout after thought (fail-closed on missing token probs)
    const answerPrompt = `${prefixBeforeThought}${rawThought}<channel|>${suffixAfterThought}`;
    const gbnf = `root ::= ${compiled.tokens.map((t) => `"${t}"`).join(' | ')}`;
    const sent = selectSentinelForD5(compiled.tokens);
    const scoreResp = (await udsPostJson(params.socketPath, '/completion', {
      prompt: answerPrompt,
      n_predict: 1,
      grammar: gbnf,
      post_sampling_probs: true,
      temperature: 1.0,
      top_k: 0,
      top_p: 1.0,
      min_p: 0.0,
      samplers: ['temperature'],
      logit_bias: [[sent, 200.0]],
      cache_prompt: true,
      n_probs: Math.max(16, compiled.tokens.length),
    })) as {
      completion_probabilities?: Array<{
        top_probs?: Array<{ token: string; prob: number }>;
        top_logprobs?: Array<{ token: string; logprob: number }>;
      }>;
    };

    const step0 = scoreResp.completion_probabilities?.[0];
    if (!step0) {
      throw new Error(`ERR_MISSING_TOKEN_PROBS: D5 response.completion_probabilities missing for ${it.id}`);
    }
    const logProbMap = new Map<string, number>();
    if (Array.isArray(step0.top_probs) && step0.top_probs.length > 0) {
      for (const e of step0.top_probs) {
        if (!logProbMap.has(e.token) && typeof e.prob === 'number' && Number.isFinite(e.prob) && e.prob >= 0) {
          logProbMap.set(e.token, e.prob > 0 ? Math.log(e.prob) : -88.0);
        }
      }
    } else if (Array.isArray(step0.top_logprobs) && step0.top_logprobs.length > 0) {
      for (const e of step0.top_logprobs) {
        if (!logProbMap.has(e.token) && typeof e.logprob === 'number') {
          logProbMap.set(e.token, Number.isFinite(e.logprob) ? e.logprob : -88.0);
        }
      }
    } else {
      throw new Error(`ERR_MISSING_TOKEN_PROBS: top_probs and top_logprobs both missing for ${it.id}`);
    }

    const missing = compiled.tokens.filter((t) => !logProbMap.has(t));
    if (missing.length > 0) {
      throw new Error(`ERR_MISSING_TOKEN_PROBS: D5 missing candidate tokens ${JSON.stringify(missing)} for ${it.id}`);
    }
    const logitsVec = compiled.tokens.map((t) => logProbMap.get(t)!);
    const sm = softmax(logitsVec);
    let bestIdx = 0;
    for (let k = 1; k < sm.length; k++) {
      if ((sm[k] ?? 0) > (sm[bestIdx] ?? 0)) bestIdx = k;
    }
    const predTok = compiled.tokens[bestIdx]!;
    const predKey = compiled.tokenToOptionKey[predTok]!;
    const isOk = predKey === it.gold;
    if (isOk) okCount += 1;
    if (it.groupId) {
      const g = byGroup.get(it.groupId) ?? [];
      g.push(isOk);
      byGroup.set(it.groupId, g);
    }
    latencies.push(performance.now() - t0);
  }

  let pairCount = 0;
  let pairOk = 0;
  for (const ms of byGroup.values()) {
    if (ms.length >= 2) {
      pairCount += 1;
      if (ms.every(Boolean)) pairOk += 1;
    }
  }
  latencies.sort((a, b) => a - b);
  return {
    modelLabel: params.modelLabel,
    itemCount: params.items.length,
    accuracy: Number((okCount / Math.max(1, params.items.length)).toFixed(6)),
    pairCount,
    pairAccuracy: pairCount > 0 ? Number((pairOk / pairCount).toFixed(6)) : null,
    emptyThoughtCount,
    meanThoughtChars: Number((sumThoughtChars / Math.max(1, params.items.length)).toFixed(1)),
    meanOutputTokensPerItem: Number((totalOutputTokens / Math.max(1, params.items.length)).toFixed(2)),
    latencyP50Ms: Number((latencies[Math.floor(latencies.length * 0.5)] ?? 0).toFixed(1)),
  };
}

async function runD5System2CotHeadroom(): Promise<Record<string, unknown>> {
  const dpItems = loadJsonl<ExternalDecisionItem>(
    path.join(REPO_ROOT, '.j-decision/market-eval-data/decisionpivot-core/phase0_pilot.jsonl'),
  );
  const v2Cached = loadJsonl<ModelPredictionRow>(
    path.join(REPO_ROOT, '.j-decision/market-eval-cache/predictions/wave33a-v2-e4b-pilot/dp_phase0_raw.jsonl'),
  );

  const byGroup = new Map<string, ModelPredictionRow[]>();
  for (const r of v2Cached) {
    if (!r.groupId) continue;
    const arr = byGroup.get(r.groupId) ?? [];
    arr.push(r);
    byGroup.set(r.groupId, arr);
  }
  const failedGroupIds: string[] = [];
  for (const [gid, rows] of byGroup.entries()) {
    if (rows.length >= 2 && !rows.every((x) => x.correct)) {
      failedGroupIds.push(gid);
      if (failedGroupIds.length >= 25) break;
    }
  }
  const failSet = new Set(failedGroupIds);
  const evalItems = dpItems.filter((it) => it.groupId && failSet.has(it.groupId));

  const out: Record<string, unknown> = {
    sampledFailedGroupCount: failedGroupIds.length,
    sampledItemCount: evalItems.length,
  };

  for (const m of [
    { label: 'base-e4b', loraPath: undefined },
    { label: 'wave33a-v2', loraPath: V33A_V2_LORA },
  ]) {
    const srv = await startLocalLlamaServer({
      name: `d5-${m.label}`,
      ...(m.loraPath !== undefined ? { loraPath: m.loraPath } : {}),
      ctxSize: 8192,
      swaFull: true,
      gpuLayers: 99,
    });
    try {
      const z0 = await runJDecisionLocalSuite({
        items: evalItems,
        socketPath: srv.socketPath,
        highAssurance: false,
        modelLabel: `${m.label}-0tok`,
        progressEvery: 100,
      });
      const m0 = computeSuiteMetrics({ modelLabel: `${m.label}-0tok`, modeLabel: 'zero_shot', testRows: z0.rows, useCalibrated: false });

      const ha = await runJDecisionLocalSuite({
        items: evalItems,
        socketPath: srv.socketPath,
        highAssurance: true,
        modelLabel: `${m.label}-ha`,
        progressEvery: 100,
      });
      const mHa = computeSuiteMetrics({ modelLabel: `${m.label}-ha`, modeLabel: 'zero_shot', testRows: ha.rows, useCalibrated: false });

      const cot = await runSystem2CotSuite({
        items: evalItems,
        socketPath: srv.socketPath,
        modelLabel: `${m.label}-system2-cot`,
      });

      out[m.label] = {
        zeroShot0Tok: { accuracy: m0.accuracy, pairAccuracy: m0.pairAccuracy, latencyP50Ms: m0.latencyP50Ms },
        highAssurance0Tok: { accuracy: mHa.accuracy, pairAccuracy: mHa.pairAccuracy, latencyP50Ms: mHa.latencyP50Ms },
        system2Cot: cot,
      };
    } finally {
      await srv.stop();
    }
  }
  return out;
}

function cleanupTmpFiles(cleanStages: boolean): void {
  if (!fs.existsSync(TMP_DIR)) return;
  for (const name of fs.readdirSync(TMP_DIR)) {
    if (
      name.startsWith('soup-w') ||
      name.startsWith('d3-') ||
      name.startsWith('d4-') ||
      (cleanStages && name.startsWith('wave33c-stage-'))
    ) {
      fs.rmSync(path.join(TMP_DIR, name), { force: true });
    }
  }
}

async function runWithStageCache(
  stageKey: string,
  fn: () => Promise<Record<string, unknown>> | Record<string, unknown>,
): Promise<Record<string, unknown>> {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  const cacheFile = path.join(TMP_DIR, `wave33c-stage-${stageKey}.json`);
  if (fs.existsSync(cacheFile)) {
    process.stderr.write(`[Wave 3.3c] Reusing cached stage ${stageKey}\n`);
    return JSON.parse(fs.readFileSync(cacheFile, 'utf8')) as Record<string, unknown>;
  }
  const result = await fn();
  fs.writeFileSync(cacheFile, JSON.stringify(result, null, 2) + '\n', 'utf8');
  return result;
}

async function main(): Promise<void> {
  const pythonBin = resolvePythonBin();
  const outPath = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave-3.3c-local-diagnostics.json');
  fs.mkdirSync(path.dirname(outPath), { recursive: true });

  const startedAt = new Date().toISOString();
  let allDone = false;
  try {
    process.stderr.write('[Wave 3.3c] Running D1 Conformal Offline Audit...\n');
    const d1 = await runWithStageCache('d1', () => runD1ConformalAudit());
    process.stderr.write('[Wave 3.3c] Running D2 Context Truncation Isolation...\n');
    const d2 = await runWithStageCache('d2', () => runD2ContextTruncation());
    process.stderr.write('[Wave 3.3c] Running D3 LoRA Soup & Disjoint Probe Eval...\n');
    const d3 = await runWithStageCache('d3', () => runD3SoupDiagnostic(pythonBin));
    process.stderr.write('[Wave 3.3c] Running D4 /v1/decisions SWA Long-Ctx Parity & QAT Cache Check...\n');
    const d4 = await runWithStageCache('d4', () => runD4ParityAndQatCheck(pythonBin));
    process.stderr.write('[Wave 3.3c] Running D5 0-Token vs system2_cot Headroom...\n');
    const d5 = await runWithStageCache('d5', () => runD5System2CotHeadroom());

    const payload = {
      schemaVersion: 1,
      wave: '3.3c-local-diagnostics',
      startedAtUtc: startedAt,
      finishedAtUtc: new Date().toISOString(),
      cloudSpendUsd: 0,
      wanEgressBytes: 0,
      d1ConformalAudit: d1,
      d2ContextTruncation: d2,
      d3LoraSoupDiagnostic: d3,
      d4DecisionsSwaParityAndQatCheck: d4,
      d5System2CotHeadroom: d5,
    };

    const jsonStr = JSON.stringify(payload, null, 2) + '\n';
    fs.writeFileSync(outPath, jsonStr, 'utf8');
    const sha = crypto.createHash('sha256').update(jsonStr).digest('hex');
    fs.writeFileSync(`${outPath}.sha256`, `${sha}  ${path.basename(outPath)}\n`, 'utf8');
    allDone = true;
    process.stdout.write(`Saved ${outPath} (sha256=${sha})\n`);
  } finally {
    cleanupTmpFiles(allDone);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
