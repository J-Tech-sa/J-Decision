#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Wave 3.3c Full-Denominator Evaluation Harness (`$0` Cloud APIs, `0.0 B` WAN).
 *
 * Evaluates a trained 4B checkpoint (unmerged F16 GGUF LoRA or merged GGUF) over:
 *   1. Full JEVal EN (1,309 dev_cal + 5,231 eval_test) or paired pilot slice at
 *      `--ctx-size 32768 --swa-full --max-state-chars 96000` in canonical `raw_single_pass`
 *      with 95% Clopper-Pearson CIs, K-buckets, and separate `K > 62` highAssurance diagnostic.
 *   2. Full DecisionPivot Core (1,949 dev_cal + 5,851 eval_test) or Phase 0 pilot in
 *      canonical `raw_single_pass` (`outputTokensTotal: 0`) PLUS separately labeled
 *      `system2_cot` escalation (`selective` via RAPS cardinality-stratified conformal trigger
 *      or confidence threshold, with separate CoT `dev_cal` calibration).
 *   3. Optional `PROUD_GO_4B` gate evaluation when linked to `--ar-en-summary`,
 *      `--ood-summary`, `--parity-receipt`, and `--physics-receipt`.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  assembleThoughtAnswerPrompt,
  buildConformalPredictionSet,
  buildThoughtPromptParts,
  compileQuestionPrompt,
  fitSplitConformalQuantiles,
  parseSplitConformalArtifact,
  softmax,
  validateStratifiedCalibratorJson,
  type SplitConformalArtifact,
  type StratifiedTemperatureCalibrator,
} from '../../packages/core/dist/index.js';
import {
  LOCAL_PATHS,
  requireLocalPath,
  runJDecisionLocalSuite,
  sampleNvidiaVramMib,
  sanitizeQuestionForEngine,
  startLocalLlamaServer,
  truncateStateSymmetric,
} from './local-runners.ts';
import {
  applyCalibratorToPredictions,
  applyOofCalibratorToDevPredictions,
  computeSuiteMetrics,
  percentile,
  selectCalibratorHyperparamsOof,
} from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SuiteMetrics } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

type EvalMode = 'pilot' | 'full';
type CotMode = 'off' | 'selective' | 'all';
type CotTrigger = 'conformal' | 'threshold';

interface CliArgs {
  readonly modelPath: string;
  readonly modelId: string;
  readonly binaryPath?: string;
  readonly loraPath?: string;
  readonly tag: string;
  readonly wave: string;
  readonly outPath: string;
  readonly artifactsDir?: string;
  readonly mode: EvalMode;
  readonly ctxSize: number;
  readonly maxStateChars: number;
  readonly parallel: number;
  readonly gpuLayers: number;
  readonly cacheRamMib: number;
  readonly maxVramMib: number;
  readonly disableCudaGraphs: boolean | 'auto';
  readonly evalKgt62Ha: boolean;
  readonly system2CotMode: CotMode;
  readonly cotTrigger: CotTrigger;
  readonly cotConformalMethod: 'lac' | 'raps';
  readonly cotConformalAlpha: number;
  readonly cotConfThreshold: number;
  readonly cotMaxTokens: number;
  readonly cotConcurrency: number;
  readonly cotDevcalMax: number;
  readonly cotDevcalScalarT: boolean;
  readonly enableGemmaThink: boolean;
  readonly arEnSummaryPath?: string;
  readonly oodSummaryPath?: string;
  readonly parityReceiptPath?: string;
  readonly physicsReceiptPath?: string;
}

function printHelp(): void {
  process.stdout.write(`Usage:
  node --experimental-strip-types benchmarks/market-eval/run-wave33c-full-eval.ts [options]

Options:
  --lora <path>                   Unmerged F16 GGUF LoRA path (optional if evaluating merged --model)
  --model <path>                  Base or merged GGUF model path (default: env J_DECISION_BASE_MODEL_GGUF)
  --model-id <id>                 Provenance model identifier (default: google/gemma-4-E4B-it)
  --binary <path>                 llama-server binary path override (default: .j-decision/bin/llama-server-decisions)
  --tag <name>                    Cache/output run tag (default: wave33c-e4b-full)
  --wave <name>                   Wave tag written into output JSON (default: 3.4-pre)
  --out <path>                    Output summary JSON path (writes .sha256 sidecar)
  --artifacts-dir <dir>           Optional v1.0.0 artifacts dir ({calibrator,conformal,cot-calibrator,cot-conformal}.json)
  --mode <pilot|full>             pilot (1,020 JEVal + 500-grp DP) or full (5,231 JEVal + 5,851 DP; default: full)
  --ctx-size <int>                llama-server context size (default: 32768)
  --max-state-chars <int>         Symmetric head/tail state char cap (default: 96000)
  --parallel <int>                llama-server parallel slots (default: 1)
  --gpu-layers <int>              GPU layers (-ngl, default: 99)
  --cache-ram-mib <int>           llama-server prompt KV cache RAM in MiB (>= -1, default: 0)
  --max-vram-mib <int>            Safety VRAM limit in MiB (default: 7702; pass e.g. 75000 on 80GB H100, 0 disables)
  --eval-kgt62-ha                 Enable opt-in 3-rotation Radix-16 highAssurance diagnostic on K > 62 JEVal items (default: false)
  --system2-cot-mode <mode>       off | selective | all for DecisionPivot escalation (default: selective)
  --cot-trigger <mode>            conformal | threshold trigger for selective mode (default: conformal)
  --cot-conformal-method <m>      Split conformal method: lac | raps (default: lac)
  --cot-conformal-alpha <float>   Split conformal alpha when --cot-trigger conformal (default: 0.10)
  --cot-conf-threshold <float>    Confidence threshold when --cot-trigger threshold (default: 0.75)
  --cot-max-tokens <int>          Max thought tokens per escalated item (default: 256)
  --cot-concurrency <int>         Concurrent worker count for system2_cot (default: 1; requires --parallel >= cot-concurrency)
  --cot-devcal-max <int>          Max family/K-stratified dev_cal CoT items (0 = all; keeps full dev_cal for RAPS trigger)
  --cot-devcal-scalar-t           Fit scalar-T OOF calibrator only on dev_cal CoT rows (default: false)
  --no-gemma-think                Disable Gemma 4 <|think|> directive in gemma_turn system2_cot prompts (A/B ablation)
  --ar-en-summary <path>          Sealed AR-EN bench-summary.json path for PROUD_GO_4B check
  --ood-summary <path>            Native OOD receipt JSON path for PROUD_GO_4B check
  --parity-receipt <path>         Parity receipt from training/verify_lora_parity.py --base-model
  --physics-receipt <path>        Standalone measure-latency-physics.ts receipt (required for PROUD_GO_4B Gate 7)
  --help                          Print this help and exit
`);
}

export function parseCliArgs(
  argv: readonly string[],
  options?: { readonly allowDefaultModel?: boolean },
): CliArgs {
  if (argv.includes('--help') || argv.includes('-h')) {
    printHelp();
    process.exit(0);
  }

  let modelPath = LOCAL_PATHS.baseModelGguf;
  let modelId = 'google/gemma-4-E4B-it';
  let customModelSet = options?.allowDefaultModel === true;
  let binaryPath: string | undefined;
  let loraPath: string | undefined;
  let tag = 'wave33c-e4b-full';
  let wave = '3.4-pre';
  let outPath = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave-3.3c-full-eval.json');
  let artifactsDir: string | undefined;
  let mode: EvalMode = 'full';
  let ctxSize = 32768;
  let maxStateChars = 96000;
  let parallel = 1;
  let gpuLayers = 99;
  let cacheRamMib = 0;
  let maxVramMib = 7702;
  let disableCudaGraphs: boolean | 'auto' = true;
  let evalKgt62Ha = false;
  let system2CotMode: CotMode = 'selective';
  let cotTrigger: CotTrigger = 'conformal';
  let cotConformalMethod: 'lac' | 'raps' = 'lac';
  let cotConformalAlpha = 0.10;
  let cotConfThreshold = 0.75;
  let cotMaxTokens = 256;
  let cotConcurrency = 1;
  let cotDevcalMax = 0;
  let cotDevcalScalarT = false;
  let enableGemmaThink = true;
  let arEnSummaryPath: string | undefined;
  let oodSummaryPath: string | undefined;
  let parityReceiptPath: string | undefined;
  let physicsReceiptPath: string | undefined;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--lora' && next) {
      loraPath = path.resolve(next);
      i += 1;
    } else if (arg === '--model' && next) {
      modelPath = path.resolve(next);
      customModelSet = true;
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next.trim();
      i += 1;
    } else if (arg === '--binary' && next) {
      binaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--tag' && next) {
      tag = next;
      i += 1;
    } else if (arg === '--wave' && next) {
      wave = next.trim();
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else if (arg === '--artifacts-dir' && next) {
      artifactsDir = path.resolve(next);
      i += 1;
    } else if (arg === '--mode' && (next === 'pilot' || next === 'full')) {
      mode = next;
      i += 1;
    } else if (arg === '--ctx-size' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 2048) {
        throw new Error(`Invalid --ctx-size "${next}"`);
      }
      ctxSize = parsed;
      i += 1;
    } else if (arg === '--max-state-chars' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 1024) {
        throw new Error(`Invalid --max-state-chars "${next}"`);
      }
      maxStateChars = parsed;
      i += 1;
    } else if (arg === '--parallel' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 1) {
        throw new Error(`Invalid --parallel "${next}"`);
      }
      parallel = parsed;
      i += 1;
    } else if (arg === '--gpu-layers' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 0) {
        throw new Error(`Invalid --gpu-layers "${next}"`);
      }
      gpuLayers = parsed;
      i += 1;
    } else if (arg === '--cache-ram-mib' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < -1) {
        throw new Error(`Invalid --cache-ram-mib "${next}"`);
      }
      cacheRamMib = parsed;
      i += 1;
    } else if (arg === '--max-vram-mib' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 0) {
        throw new Error(`Invalid --max-vram-mib "${next}"`);
      }
      maxVramMib = parsed;
      i += 1;
    } else if (arg === '--disable-cuda-graphs' && next) {
      if (next === 'true') disableCudaGraphs = true;
      else if (next === 'false') disableCudaGraphs = false;
      else if (next === 'auto') disableCudaGraphs = 'auto';
      else throw new Error(`Invalid --disable-cuda-graphs "${next}"`);
      i += 1;
    } else if (arg === '--eval-kgt62-ha') {
      evalKgt62Ha = true;
    } else if (arg === '--system2-cot-mode' && (next === 'off' || next === 'selective' || next === 'all')) {
      system2CotMode = next;
      i += 1;
    } else if (arg === '--cot-trigger' && (next === 'conformal' || next === 'threshold')) {
      cotTrigger = next;
      i += 1;
    } else if (arg === '--cot-conformal-method' && (next === 'lac' || next === 'raps')) {
      cotConformalMethod = next;
      i += 1;
    } else if (arg === '--cot-conformal-alpha' && next) {
      const parsed = Number(next);
      if (!Number.isFinite(parsed) || parsed <= 0 || parsed >= 1) {
        throw new Error(`Invalid --cot-conformal-alpha "${next}"`);
      }
      cotConformalAlpha = parsed;
      i += 1;
    } else if (arg === '--cot-conf-threshold' && next) {
      const parsed = Number(next);
      if (!Number.isFinite(parsed) || parsed <= 0 || parsed > 1) {
        throw new Error(`Invalid --cot-conf-threshold "${next}"`);
      }
      cotConfThreshold = parsed;
      i += 1;
    } else if (arg === '--cot-max-tokens' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 16 || parsed > 2048) {
        throw new Error(`Invalid --cot-max-tokens "${next}"`);
      }
      cotMaxTokens = parsed;
      i += 1;
    } else if (arg === '--cot-concurrency' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 1 || parsed > 32) {
        throw new Error(`Invalid --cot-concurrency "${next}"`);
      }
      cotConcurrency = parsed;
      i += 1;
    } else if (arg === '--cot-devcal-max' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 0) {
        throw new Error(`Invalid --cot-devcal-max "${next}"`);
      }
      cotDevcalMax = parsed;
      i += 1;
    } else if (arg === '--cot-devcal-scalar-t') {
      cotDevcalScalarT = true;
    } else if (arg === '--no-gemma-think') {
      enableGemmaThink = false;
    } else if (arg === '--ar-en-summary' && next) {
      arEnSummaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--ood-summary' && next) {
      oodSummaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--parity-receipt' && next) {
      parityReceiptPath = path.resolve(next);
      i += 1;
    } else if (arg === '--physics-receipt' && next) {
      physicsReceiptPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete flag: ${String(arg)}`);
    }
  }

  if (!loraPath && !customModelSet) {
    throw new Error('Provide --lora <adapter.gguf> or a merged --model <merged.gguf>');
  }
  if (cotConcurrency > parallel) {
    throw new Error(`--cot-concurrency (${cotConcurrency}) cannot exceed --parallel (${parallel}).`);
  }

  return {
    modelPath,
    modelId,
    ...(binaryPath !== undefined ? { binaryPath } : {}),
    ...(loraPath !== undefined ? { loraPath } : {}),
    tag,
    wave,
    outPath,
    ...(artifactsDir !== undefined ? { artifactsDir } : {}),
    mode,
    ctxSize,
    maxStateChars,
    parallel,
    gpuLayers,
    cacheRamMib,
    maxVramMib,
    disableCudaGraphs,
    evalKgt62Ha,
    system2CotMode,
    cotTrigger,
    cotConformalMethod,
    cotConformalAlpha,
    cotConfThreshold,
    cotMaxTokens,
    cotConcurrency,
    cotDevcalMax,
    cotDevcalScalarT,
    enableGemmaThink,
    ...(arEnSummaryPath !== undefined ? { arEnSummaryPath } : {}),
    ...(oodSummaryPath !== undefined ? { oodSummaryPath } : {}),
    ...(parityReceiptPath !== undefined ? { parityReceiptPath } : {}),
    ...(physicsReceiptPath !== undefined ? { physicsReceiptPath } : {}),
  };
}

function sha256FileStream(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(4 * 1024 * 1024);
  try {
    while (true) {
      const bytesRead = fs.readSync(fd, buf, 0, buf.length, null);
      if (bytesRead <= 0) break;
      hash.update(bytesRead === buf.length ? buf : buf.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function repoRel(p: string): string {
  const rel = path.relative(REPO_ROOT, p);
  return rel.startsWith('..') ? path.basename(p) : rel;
}

function loadJsonl<T>(filePath: string): T[] {
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
}

function loadOrNull(cacheFile: string): ModelPredictionRow[] | null {
  if (!fs.existsSync(cacheFile)) return null;
  return loadJsonl<ModelPredictionRow>(cacheFile);
}

function loadFilteredFromFullCache(
  fullCacheFile: string,
  items: readonly ExternalDecisionItem[],
): ModelPredictionRow[] | null {
  if (!fs.existsSync(fullCacheFile)) return null;
  const rows = loadJsonl<ModelPredictionRow>(fullCacheFile);
  const byId = new Map<string, ModelPredictionRow>();
  for (const r of rows) {
    byId.set(r.id, r);
  }
  const matched: ModelPredictionRow[] = [];
  for (const it of items) {
    const row = byId.get(it.id);
    if (!row) return null;
    matched.push(row);
  }
  return matched;
}

function saveJsonl(cacheFile: string, rows: readonly ModelPredictionRow[]): void {
  fs.mkdirSync(path.dirname(cacheFile), { recursive: true });
  fs.writeFileSync(cacheFile, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
}

function buildStratifiedSubset(
  items: readonly ExternalDecisionItem[],
  maxPerSource: number,
): ExternalDecisionItem[] {
  const bySrc = new Map<string, ExternalDecisionItem[]>();
  for (const it of items) {
    const arr = bySrc.get(it.family) ?? [];
    if (arr.length < maxPerSource) arr.push(it);
    bySrc.set(it.family, arr);
  }
  return Array.from(bySrc.values()).flat();
}

export function evaluateBothModes(
  modelLabel: string,
  devRows: readonly ModelPredictionRow[],
  testRows: readonly ModelPredictionRow[],
): {
  readonly zeroShot: SuiteMetrics;
  readonly devCalibrated: SuiteMetrics;
  readonly calibrateTimeMs: number;
  readonly calDevRows: readonly ModelPredictionRow[];
  readonly calTestRows: readonly ModelPredictionRow[];
} {
  const zeroShot = computeSuiteMetrics({
    modelLabel,
    modeLabel: 'zero_shot',
    testRows,
    devRows,
    useCalibrated: false,
  });
  const t0 = performance.now();
  const calSel = selectCalibratorHyperparamsOof(devRows);
  const calDev = applyOofCalibratorToDevPredictions(devRows, calSel.calibrator);
  const calTest = applyCalibratorToPredictions(testRows, calSel.calibrator);
  const calibrateTimeMs = performance.now() - t0;
  const devCalibrated = computeSuiteMetrics({
    modelLabel,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest,
    devRows: calDev,
    useCalibrated: true,
  });
  return { zeroShot, devCalibrated, calibrateTimeMs, calDevRows: calDev, calTestRows: calTest };
}

export interface ConformalEvalSummary {
  readonly count: number;
  readonly method: 'lac' | 'raps';
  readonly alpha: number;
  readonly coverage: number | null;
  readonly singletonRate: number | null;
  readonly singletonAccuracy: number | null;
  readonly emptyFallbackRate: number | null;
  readonly meanSetSize: number | null;
  readonly globalQuantile: number | null;
  readonly singletonConfidenceThreshold: number | null;
  readonly cardinalityQuantiles: Readonly<Record<string, number>> | null;
}

export function evaluateConformalOnRows(
  rows: readonly ModelPredictionRow[],
  quantiles: SplitConformalArtifact,
  useCalibrated: boolean,
): ConformalEvalSummary {
  const valid = rows.filter((r) => !r.parseFailed && r.rawProbabilities.length >= 2);
  let covered = 0;
  let singletons = 0;
  let singletonCorrect = 0;
  let emptyFallbacks = 0;
  let sumSetSize = 0;

  for (const r of valid) {
    const probs = useCalibrated ? (r.calibratedProbabilities ?? r.rawProbabilities) : r.rawProbabilities;
    const isOk = useCalibrated ? r.calibratedCorrect === true : r.correct === true;
    const cRes = buildConformalPredictionSet({
      probabilities: probs,
      optionKeys: r.optionKeys,
      language: r.language,
      questionType: r.optionKeys.length === 2 ? 'noul' : 'choice',
      quantiles,
    });
    if (cRes.conformalSet.includes(r.gold)) covered += 1;
    if (cRes.isSingleton) {
      singletons += 1;
      if (isOk) singletonCorrect += 1;
    }
    if (cRes.emptyFallbackUsed === true) emptyFallbacks += 1;
    sumSetSize += cRes.conformalSet.length;
  }

  const n = valid.length;
  return {
    count: n,
    method: quantiles.method,
    alpha: quantiles.alpha,
    coverage: n > 0 ? Number((covered / n).toFixed(4)) : null,
    singletonRate: n > 0 ? Number((singletons / n).toFixed(4)) : null,
    singletonAccuracy: singletons > 0 ? Number((singletonCorrect / singletons).toFixed(4)) : null,
    emptyFallbackRate: n > 0 ? Number((emptyFallbacks / n).toFixed(4)) : null,
    meanSetSize: n > 0 ? Number((sumSetSize / n).toFixed(4)) : null,
    globalQuantile: Number.isFinite(quantiles.globalQuantile) ? quantiles.globalQuantile : null,
    singletonConfidenceThreshold:
      quantiles.singletonConfidenceThreshold !== undefined &&
      Number.isFinite(quantiles.singletonConfidenceThreshold)
        ? quantiles.singletonConfidenceThreshold
        : null,
    cardinalityQuantiles: quantiles.cardinalityQuantiles
      ? Object.fromEntries(
          Object.entries(quantiles.cardinalityQuantiles).map(([k, v]) => [k, Number.isFinite(v) ? v : -1]),
        )
      : null,
  };
}

export function fitCotConformalTrigger(
  dpDevCal: readonly ModelPredictionRow[],
  alpha: number,
  method: 'lac' | 'raps' = 'lac',
): SplitConformalArtifact {
  return fitSplitConformalQuantiles(
    dpDevCal.map((r) => ({
      probabilities: r.calibratedProbabilities ?? r.rawProbabilities,
      labelIndex: r.labelIndex,
      language: r.language,
    })),
    {
      alpha,
      method,
      stratifyByCardinality: true,
    },
  );
}

export function fitRapsCotConformalTrigger(
  dpDevCal: readonly ModelPredictionRow[],
  alpha: number,
): SplitConformalArtifact {
  return fitCotConformalTrigger(dpDevCal, alpha, 'raps');
}

export interface CotEscalationTarget {
  readonly idx: number;
  readonly id: string;
  readonly scannedIdx: number;
}

export function selectCotEscalationTargets(
  calRows: readonly ModelPredictionRow[],
  opts: {
    readonly mode: 'selective' | 'all';
    readonly trigger: CotTrigger;
    readonly conformalQuantiles: SplitConformalArtifact | null;
    readonly confThreshold: number;
  },
): CotEscalationTarget[] {
  const targets: CotEscalationTarget[] = [];
  for (let i = 0; i < calRows.length; i++) {
    const calRow = calRows[i]!;
    const probs = calRow.calibratedProbabilities ?? calRow.rawProbabilities;
    const maxConf = Math.max(...probs);
    let shouldEscalate = opts.mode === 'all';
    if (opts.mode === 'selective' && calRow.optionKeys.length <= 62) {
      if (opts.trigger === 'conformal' && opts.conformalQuantiles) {
        const conformalSet = buildConformalPredictionSet({
          probabilities: probs,
          optionKeys: calRow.optionKeys,
          language: calRow.language,
          questionType: calRow.optionKeys.length === 2 ? 'noul' : 'choice',
          quantiles: opts.conformalQuantiles,
        });
        const singThresh = opts.conformalQuantiles.singletonConfidenceThreshold;
        const meetsSingletonGate =
          conformalSet.isSingleton &&
          (singThresh === undefined || (Number.isFinite(singThresh) && maxConf >= singThresh));
        shouldEscalate = !meetsSingletonGate;
      } else {
        shouldEscalate = maxConf < opts.confThreshold;
      }
    }
    if (shouldEscalate) {
      targets.push({ idx: targets.length, id: calRow.id, scannedIdx: i });
    }
  }
  return targets;
}

export function stratifyCotDevTargets(
  targets: readonly CotEscalationTarget[],
  devRows: readonly ModelPredictionRow[],
  maxCount: number,
): CotEscalationTarget[] {
  if (maxCount <= 0 || targets.length <= maxCount) {
    return targets.map((t, idx) => ({ ...t, idx }));
  }
  const buckets = new Map<string, CotEscalationTarget[]>();
  for (const t of targets) {
    const row = devRows[t.scannedIdx];
    const key = row ? `${row.family}:k${row.optionKeys.length}` : `unknown:k0`;
    const arr = buckets.get(key) ?? [];
    arr.push(t);
    buckets.set(key, arr);
  }
  const sortedKeys = Array.from(buckets.keys()).sort();
  const offsets = new Map<string, number>(sortedKeys.map((k) => [k, 0]));
  const picked: CotEscalationTarget[] = [];
  while (picked.length < maxCount) {
    let progressed = false;
    for (const k of sortedKeys) {
      if (picked.length >= maxCount) break;
      const arr = buckets.get(k)!;
      const off = offsets.get(k)!;
      if (off < arr.length) {
        picked.push(arr[off]!);
        offsets.set(k, off + 1);
        progressed = true;
      }
    }
    if (!progressed) break;
  }
  picked.sort((a, b) => a.scannedIdx - b.scannedIdx);
  return picked.map((t, idx) => ({ ...t, idx }));
}

export interface CombinedCotEvaluationResult {
  readonly zeroShot: SuiteMetrics;
  readonly devCalibrated: SuiteMetrics;
  readonly calibrateTimeMs: number;
  readonly combinedDevRows: ModelPredictionRow[];
  readonly combinedTestRows: ModelPredictionRow[];
  readonly cotCalibratorUsed: boolean;
  readonly cotDevCalItemCount: number;
  readonly devCalCotFraction: number;
  readonly testCotFraction: number;
  readonly exchangeableDevCotCal: boolean;
  readonly rawCalibratorHyperparams: {
    readonly l2Lambda: number;
    readonly hierarchicalPriorStrength: number;
    readonly oofEce: number;
  };
  readonly cotCalibratorHyperparams: {
    readonly l2Lambda: number;
    readonly hierarchicalPriorStrength: number;
    readonly oofEce: number;
  } | null;
}

function subsampleNonEscalatedStratified(
  rows: readonly ModelPredictionRow[],
  targetCount: number,
): ModelPredictionRow[] {
  if (targetCount <= 0) return [];
  if (targetCount >= rows.length) return [...rows];
  const buckets = new Map<string, ModelPredictionRow[]>();
  for (const r of rows) {
    const key = `${r.family}:k${r.optionKeys.length}`;
    const arr = buckets.get(key) ?? [];
    arr.push(r);
    buckets.set(key, arr);
  }
  const sortedKeys = Array.from(buckets.keys()).sort();
  const offsets = new Map<string, number>(sortedKeys.map((k) => [k, 0]));
  const picked: ModelPredictionRow[] = [];
  while (picked.length < targetCount) {
    let progressed = false;
    for (const k of sortedKeys) {
      if (picked.length >= targetCount) break;
      const arr = buckets.get(k)!;
      const off = offsets.get(k)!;
      if (off < arr.length) {
        picked.push(arr[off]!);
        offsets.set(k, off + 1);
        progressed = true;
      }
    }
    if (!progressed) break;
  }
  return picked;
}

export function evaluateCombinedCotWithSeparateCalibration(params: {
  readonly tag: string;
  readonly dpDevRows: readonly ModelPredictionRow[];
  readonly dpDevCotRows: readonly ModelPredictionRow[];
  readonly dpTestRows: readonly ModelPredictionRow[];
  readonly dpTestCotRows: readonly ModelPredictionRow[];
  readonly cotScalarOnly?: boolean;
  readonly devEscalationTargetIds?: ReadonlySet<string>;
}): CombinedCotEvaluationResult {
  const { tag, dpDevRows, dpDevCotRows, dpTestRows, dpTestCotRows } = params;
  const testCotById = new Map(dpTestCotRows.map((r) => [r.id, r]));

  const devTargetIds =
    params.devEscalationTargetIds ?? new Set(dpDevCotRows.map((r) => r.id));
  const fullEscalationOnTest =
    dpTestRows.length > 0 && dpTestCotRows.length === dpTestRows.length;
  const fullEscalationOnDev = devTargetIds.size >= dpDevRows.length;

  let sampledNonEscalatedDevRows: ModelPredictionRow[] = [];
  if (!fullEscalationOnTest && !fullEscalationOnDev) {
    const nonEscalatedDevPool = dpDevRows.filter((r) => !devTargetIds.has(r.id));
    const escalationSamplingRatio =
      devTargetIds.size > 0 ? Math.min(1, dpDevCotRows.length / devTargetIds.size) : 1;
    const targetNonEscCount = Math.round(nonEscalatedDevPool.length * escalationSamplingRatio);
    sampledNonEscalatedDevRows = subsampleNonEscalatedStratified(
      nonEscalatedDevPool,
      targetNonEscCount,
    );
  }

  const combinedDevRows =
    dpDevCotRows.length > 0
      ? [...dpDevCotRows, ...sampledNonEscalatedDevRows]
      : [...dpDevRows];
  const combinedTestRows = dpTestRows.map((r) => testCotById.get(r.id) ?? r);

  const devCalCotFraction =
    combinedDevRows.length > 0 && dpDevCotRows.length > 0
      ? dpDevCotRows.length / combinedDevRows.length
      : 0;
  const testCotFraction =
    dpTestRows.length > 0 ? dpTestCotRows.length / dpTestRows.length : 0;

  const label = `${tag}+system2_cot`;
  const zeroShot = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'zero_shot',
    testRows: combinedTestRows,
    devRows: combinedDevRows,
    useCalibrated: false,
  });

  const t0 = performance.now();
  const rawSel = selectCalibratorHyperparamsOof(dpDevRows);
  const validCotDevCount = dpDevCotRows.filter((r) => !r.parseFailed && r.rawProbabilities.length >= 2).length;
  const cotSel =
    validCotDevCount >= 2
      ? selectCalibratorHyperparamsOof(dpDevCotRows, params.cotScalarOnly ? { scalarOnly: true } : undefined)
      : null;

  const calDevRawForNonEsc = applyOofCalibratorToDevPredictions(dpDevRows, rawSel.calibrator);
  const calDevRawById = new Map(calDevRawForNonEsc.map((r) => [r.id, r]));
  const calDevCot = cotSel ? applyOofCalibratorToDevPredictions(dpDevCotRows, cotSel.calibrator) : [];
  const sampledCalNonEscDev = sampledNonEscalatedDevRows.map(
    (r) => calDevRawById.get(r.id) ?? r,
  );
  const combinedCalDev =
    dpDevCotRows.length > 0
      ? [...(cotSel ? calDevCot : dpDevCotRows), ...sampledCalNonEscDev]
      : calDevRawForNonEsc;

  const nonEscalatedTest = dpTestRows.filter((r) => !testCotById.has(r.id));
  const calTestRawMap = new Map(
    applyCalibratorToPredictions(nonEscalatedTest, rawSel.calibrator).map((r) => [r.id, r]),
  );
  const cotCalibratorForTest = cotSel ? cotSel.calibrator : rawSel.calibrator;
  const calTestCotMap = new Map(
    applyCalibratorToPredictions(dpTestCotRows, cotCalibratorForTest).map((r) => [r.id, r]),
  );
  const combinedCalTest = dpTestRows.map((r) => calTestCotMap.get(r.id) ?? calTestRawMap.get(r.id) ?? r);
  const calibrateTimeMs = performance.now() - t0;

  const devCalibrated = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'dev_cal_calibrated',
    testRows: combinedCalTest,
    devRows: combinedCalDev,
    useCalibrated: true,
  });

  return {
    zeroShot,
    devCalibrated,
    calibrateTimeMs,
    combinedDevRows,
    combinedTestRows,
    cotCalibratorUsed: cotSel !== null,
    cotDevCalItemCount: dpDevCotRows.length,
    devCalCotFraction,
    testCotFraction,
    exchangeableDevCotCal: true,
    rawCalibratorHyperparams: {
      l2Lambda: rawSel.l2Lambda,
      hierarchicalPriorStrength: rawSel.hierarchicalPriorStrength,
      oofEce: rawSel.oofEce,
    },
    cotCalibratorHyperparams: cotSel
      ? {
          l2Lambda: cotSel.l2Lambda,
          hierarchicalPriorStrength: cotSel.hierarchicalPriorStrength,
          oofEce: cotSel.oofEce,
        }
      : null,
  };
}

function computeKBucketBreakdown(
  modelLabel: string,
  devRows: readonly ModelPredictionRow[],
  testRows: readonly ModelPredictionRow[],
): Record<string, unknown> {
  const buckets: ReadonlyArray<{ name: string; minK: number; maxK: number }> = [
    { name: 'k_le_8', minK: 2, maxK: 8 },
    { name: 'k_9_to_16', minK: 9, maxK: 16 },
    { name: 'k_17_to_62', minK: 17, maxK: 62 },
    { name: 'k_gt_62', minK: 63, maxK: 255 },
  ];
  const out: Record<string, unknown> = {};
  for (const b of buckets) {
    const subTest = testRows.filter((r) => r.optionKeys.length >= b.minK && r.optionKeys.length <= b.maxK);
    const subDev = devRows.filter((r) => r.optionKeys.length >= b.minK && r.optionKeys.length <= b.maxK);
    if (subTest.length === 0) {
      out[b.name] = { count: 0 };
      continue;
    }
    const zeroShot = computeSuiteMetrics({
      modelLabel: `${modelLabel}:${b.name}`,
      modeLabel: 'zero_shot',
      testRows: subTest,
      ...(subDev.length >= 2 ? { devRows: subDev } : {}),
      useCalibrated: false,
    });
    out[b.name] = {
      count: subTest.length,
      pairCount: zeroShot.pairCount,
      accuracy: zeroShot.accuracy,
      accuracyCI95: zeroShot.accuracyCI95,
      pairAccuracy: zeroShot.pairAccuracy,
      constSlotWinCount: zeroShot.constSlotWinCount,
      trueSlotSwitchPairAccuracy: zeroShot.trueSlotSwitchPairAccuracy,
      ece15: zeroShot.ece15,
      latencyP50Ms: zeroShot.latencyP50Ms,
    };
  }
  return out;
}

function udsPostJson(
  socketPath: string,
  endpoint: string,
  payload: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  return new Promise((resolve, reject) => {
    const body = JSON.stringify(payload);
    const req = http.request(
      {
        socketPath,
        path: endpoint,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(body, 'utf8'),
        },
        timeout: 300_000,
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
    req.on('timeout', () => {
      req.destroy(new Error(`UDS request timed out after 300s (${endpoint})`));
    });
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

function selectSentinel(tokens: readonly string[]): string {
  for (const ch of [']', '|', '~', '\n', '\t']) {
    if (!tokens.includes(ch)) return ch;
  }
  for (let code = 0x21; code <= 0x7e; code++) {
    const ch = String.fromCharCode(code);
    if (!tokens.includes(ch)) return ch;
  }
  throw new Error('No free sentinel character available for GBNF logit_bias.');
}

interface CotRowMeta {
  readonly thoughtChars: number;
  readonly emptyThought: boolean;
}

export async function runSystem2CotForItem(params: {
  readonly item: ExternalDecisionItem;
  readonly socketPath: string;
  readonly modelLabel: string;
  readonly maxStateChars: number;
  readonly cotMaxTokens: number;
  readonly enableGemmaThink?: boolean;
}): Promise<{ readonly row: ModelPredictionRow; readonly meta: CotRowMeta }> {
  const { item } = params;
  const cleanQ = sanitizeQuestionForEngine(item.question);
  let budget = params.maxStateChars;
  let truncated = false;
  let lastErr: unknown;

  for (let retry = 0; retry < 5; retry++) {
    const prep = truncateStateSymmetric(item.state, budget);
    truncated = prep.truncated;
    const compiled = compileQuestionPrompt({
      questionId: item.questionId,
      question: cleanQ,
      context: { text: prep.text, domain: item.family, language: item.language },
      templateFormat: 'gemma_turn',
    });
    if (compiled.strategy !== 'single_pass_gbnf') {
      throw new Error(`system2_cot requires single-pass K <= 62 (got ${item.optionKeys.length} on ${item.id}).`);
    }
    const thoughtParts = buildThoughtPromptParts(compiled, {
      enableGemmaThink: params.enableGemmaThink ?? true,
      brevityProfile: 'concise',
    });

    try {
      const t0 = performance.now();
      const cotResp = (await udsPostJson(params.socketPath, '/completion', {
        prompt: thoughtParts.prefixBeforeThought,
        n_predict: params.cotMaxTokens,
        temperature: 0.0,
        top_k: 1,
        stop: [...thoughtParts.thoughtStopSequences],
        cache_prompt: true,
      })) as { content?: string; tokens_predicted?: number; tokens_evaluated?: number };

      const rawThought = typeof cotResp.content === 'string' ? cotResp.content.trim() : '';
      const outTokens = typeof cotResp.tokens_predicted === 'number' ? cotResp.tokens_predicted : 0;
      const inTokens = typeof cotResp.tokens_evaluated === 'number' ? cotResp.tokens_evaluated : 0;

      const answerPrompt = assembleThoughtAnswerPrompt(thoughtParts, rawThought);
      const gbnf = `root ::= ${compiled.tokens.map((t) => `"${t}"`).join(' | ')}`;
      const sent = selectSentinel(compiled.tokens);
      const scoreResp = (await udsPostJson(params.socketPath, '/completion', {
        prompt: answerPrompt,
        n_predict: 1,
        grammar: gbnf,
        post_sampling_probs: true,
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repeat_penalty: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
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
        throw new Error(`ERR_MISSING_TOKEN_PROBS: system2_cot omitted completion_probabilities for ${item.id}.`);
      }
      const logProbMap = new Map<string, number>();
      if (Array.isArray(step0.top_probs) && step0.top_probs.length > 0) {
        for (const entry of step0.top_probs) {
          if (!logProbMap.has(entry.token) && typeof entry.prob === 'number' && Number.isFinite(entry.prob) && entry.prob >= 0) {
            logProbMap.set(entry.token, entry.prob > 0 ? Math.log(entry.prob) : -88.0);
          }
        }
      } else if (Array.isArray(step0.top_logprobs) && step0.top_logprobs.length > 0) {
        for (const entry of step0.top_logprobs) {
          if (!logProbMap.has(entry.token) && typeof entry.logprob === 'number') {
            logProbMap.set(entry.token, Number.isFinite(entry.logprob) ? entry.logprob : -88.0);
          }
        }
      } else {
        throw new Error(`ERR_MISSING_TOKEN_PROBS: top_probs and top_logprobs both missing for ${item.id}.`);
      }

      const missing = compiled.tokens.filter((t) => !logProbMap.has(t));
      if (missing.length > 0) {
        throw new Error(`ERR_MISSING_TOKEN_PROBS: system2_cot missing tokens ${JSON.stringify(missing)} for ${item.id}.`);
      }

      const logitsVec = compiled.tokens.map((t) => logProbMap.get(t)!);
      const meanLogit = logitsVec.reduce((s, v) => s + v, 0) / Math.max(1, logitsVec.length);
      const centeredLogits = logitsVec.map((v) => v - meanLogit);
      const probs = softmax(logitsVec);
      let bestIdx = 0;
      for (let k = 1; k < probs.length; k++) {
        if ((probs[k] ?? 0) > (probs[bestIdx] ?? 0)) bestIdx = k;
      }
      const predTok = compiled.tokens[bestIdx]!;
      const predKey = compiled.tokenToOptionKey[predTok]!;
      const optionKeyProbs = item.optionKeys.map((ok) => {
        const idx = compiled.options.findIndex((o) => o.key === ok);
        return idx >= 0 ? (probs[idx] ?? 0) : 0;
      });
      const optionKeyLogits = item.optionKeys.map((ok) => {
        const idx = compiled.options.findIndex((o) => o.key === ok);
        return idx >= 0 ? (centeredLogits[idx] ?? -88) : -88;
      });
      const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
      const predIndex = Math.max(0, item.optionKeys.indexOf(predKey));
      const latencyMs = performance.now() - t0;

      return {
        row: {
          id: item.id,
          suite: item.suite,
          family: item.family,
          language: item.language,
          ...(item.groupId !== undefined ? { groupId: item.groupId } : {}),
          ...(item.subtrack !== undefined ? { subtrack: item.subtrack } : {}),
          primitive: item.question.type,
          optionKeys: item.optionKeys,
          gold: item.gold,
          labelIndex,
          rawLogits: optionKeyLogits,
          rawProbabilities: optionKeyProbs,
          predKey,
          predIndex,
          correct: predKey === item.gold,
          parseFailed: false,
          truncated,
          abstained: false,
          latencyMs,
          promptTokens: inTokens,
          outputTokens: outTokens,
          wanEgressBytes: 0,
          usdCost: 0,
          modelUsed: `${params.modelLabel}-system2-cot`,
        },
        meta: {
          thoughtChars: rawThought.length,
          emptyThought: rawThought.length === 0,
        },
      };
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err);
      if (retry < 4 && (msg.includes('exceed') || msg.includes('context') || msg.includes('HTTP 400') || msg.includes('HTTP 500'))) {
        budget = Math.max(1024, Math.floor(budget * 0.5));
        continue;
      }
      throw err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(String(lastErr));
}

interface CotBatchRunResult {
  readonly rows: ModelPredictionRow[];
  readonly emptyThoughtCount: number;
  readonly sumThoughtChars: number;
}

async function runCotEscalationBatch(params: {
  readonly targets: readonly CotEscalationTarget[];
  readonly itemById: ReadonlyMap<string, ExternalDecisionItem>;
  readonly cachePath: string;
  readonly socketPath: string;
  readonly modelLabel: string;
  readonly maxStateChars: number;
  readonly cotMaxTokens: number;
  readonly concurrency: number;
  readonly phaseTag: string;
  readonly enableGemmaThink: boolean;
  readonly seedPaths?: readonly string[];
}): Promise<CotBatchRunResult> {
  const {
    targets,
    itemById,
    cachePath,
    socketPath,
    modelLabel,
    maxStateChars,
    cotMaxTokens,
    concurrency,
    phaseTag,
    enableGemmaThink,
    seedPaths = [],
  } = params;
  const resumePartPath = `${cachePath}.part`;
  const metaRowsPath = `${cachePath}.meta-rows.jsonl`;
  const resumedById = new Map<string, { readonly row: ModelPredictionRow; readonly meta?: CotRowMeta }>();
  const loadSeedEntries = (filePath: string, overwriteExisting: boolean): void => {
    if (!fs.existsSync(filePath)) return;
    for (const rawEntry of loadJsonl<unknown>(filePath)) {
      if (rawEntry && typeof rawEntry === 'object' && 'row' in rawEntry && (rawEntry as { row?: unknown }).row) {
        const wrapped = rawEntry as { row: ModelPredictionRow; meta?: CotRowMeta };
        if (overwriteExisting || !resumedById.has(wrapped.row.id)) {
          resumedById.set(wrapped.row.id, wrapped);
        }
      } else if (rawEntry && typeof rawEntry === 'object' && 'id' in rawEntry) {
        const bare = rawEntry as ModelPredictionRow;
        if (overwriteExisting || !resumedById.has(bare.id)) {
          resumedById.set(bare.id, { row: bare });
        }
      }
    }
  };
  for (const sp of seedPaths) {
    loadSeedEntries(sp, false);
  }
  loadSeedEntries(resumePartPath, true);

  const orderedRows: Array<ModelPredictionRow | undefined> = new Array(targets.length);
  const orderedMetaEntries: Array<{ readonly row: ModelPredictionRow; readonly meta?: CotRowMeta } | undefined> =
    new Array(targets.length);
  const pending: CotEscalationTarget[] = [];
  let emptyThoughtCount = 0;
  let sumThoughtChars = 0;
  let completedCount = 0;

  for (const t of targets) {
    const cached = resumedById.get(t.id);
    if (cached) {
      if (cached.meta?.emptyThought) emptyThoughtCount += 1;
      if (typeof cached.meta?.thoughtChars === 'number' && Number.isFinite(cached.meta.thoughtChars)) {
        sumThoughtChars += cached.meta.thoughtChars;
      }
      orderedRows[t.idx] = cached.row;
      orderedMetaEntries[t.idx] = cached;
      completedCount += 1;
    } else {
      pending.push(t);
    }
  }

  let cursor = 0;
  const workerCount = Math.min(concurrency, Math.max(1, pending.length));
  const workers = Array.from({ length: pending.length > 0 ? workerCount : 0 }, async () => {
    while (true) {
      const jobIdx = cursor;
      cursor += 1;
      const job = pending[jobIdx];
      if (!job) break;
      const origItem = itemById.get(job.id);
      if (!origItem) {
        throw new Error(`Missing DecisionPivot item "${job.id}" for ${phaseTag}.`);
      }
      const { row, meta } = await runSystem2CotForItem({
        item: origItem,
        socketPath,
        modelLabel,
        maxStateChars,
        cotMaxTokens,
        enableGemmaThink,
      });
      orderedRows[job.idx] = row;
      orderedMetaEntries[job.idx] = { row, meta };
      if (meta.emptyThought) emptyThoughtCount += 1;
      sumThoughtChars += meta.thoughtChars;
      completedCount += 1;
      fs.appendFileSync(resumePartPath, JSON.stringify({ row, meta }) + '\n', 'utf8');
      if (completedCount % 100 === 0 || completedCount === targets.length) {
        process.stderr.write(`[${phaseTag}:${modelLabel}] ${completedCount}/${targets.length} escalated (conc=${concurrency})...\n`);
      }
    }
  });
  await Promise.all(workers);

  const rows: ModelPredictionRow[] = orderedRows.map((row, idx) => {
    if (!row) {
      throw new Error(`Internal error: missing CoT output row at deterministic index ${idx} (${phaseTag}).`);
    }
    return row;
  });
  saveJsonl(cachePath, rows);
  fs.mkdirSync(path.dirname(metaRowsPath), { recursive: true });
  fs.writeFileSync(
    metaRowsPath,
    orderedMetaEntries.map((entry) => JSON.stringify(entry)).join('\n') + '\n',
    'utf8',
  );
  fs.rmSync(resumePartPath, { force: true });
  return { rows, emptyThoughtCount, sumThoughtChars };
}

export interface Option2ProudGo4bResult {
  readonly verdict: 'OPTION2_PROUD_GO_4B' | 'HOLD_4B_REVIEW_REQUIRED';
  readonly allPassed: boolean;
  readonly passedCount: number;
  readonly totalChecks: number;
  readonly jevalSacAt5Waived: true;
  readonly waivedTo: 'BYO Stock 12B / optional v1.1';
  readonly checks: Record<string, { pass: boolean; [k: string]: unknown }>;
}

const isFiniteLe = (v: unknown, max: number): v is number =>
  typeof v === 'number' && Number.isFinite(v) && v <= max;
const isFiniteGe = (v: unknown, min: number): v is number =>
  typeof v === 'number' && Number.isFinite(v) && v >= min;

export interface ArEnSummaryLike {
  readonly prideBar?: { readonly verdict?: string | null } | null;
  readonly evaluationMode?: string;
  readonly wanEgressBytes?: number;
  readonly outputTokensTotal?: number;
  readonly overall: {
    readonly accuracy: number;
    readonly ece15: number;
    readonly permutationTvd?: number | null;
    readonly complementCoherenceError?: number | null;
    readonly conformalCoverage?: number | null;
    readonly conformalSingletonRate?: number | null;
    readonly oodDetectorOnlyAbstentionRate?: number | null;
    readonly idFalseAbstentionRate?: number | null;
    readonly sacAt5Pct?: { readonly coverage?: number; readonly miscalibratedRiskBreach?: boolean } | null;
    readonly sacAt1Pct?: { readonly coverage?: number; readonly miscalibratedRiskBreach?: boolean } | null;
  };
  readonly byLanguage: {
    readonly en: {
      readonly accuracy: number;
      readonly ece15?: number | null;
      readonly permutationTvd?: number | null;
    };
    readonly ar: {
      readonly accuracy: number;
      readonly ece15?: number | null;
      readonly permutationTvd?: number | null;
    };
  };
  readonly bySlice?: {
    readonly pdpl_injection_guard?: { readonly overall?: { readonly auroc?: number | null } } | null;
    readonly enterprise_queue_triage?: { readonly overall?: { readonly macroF1?: number | null } } | null;
  } | null;
}

export interface OodSummaryLike {
  readonly metrics?: {
    readonly en?: { readonly whitenedDistanceAuroc?: number | null };
    readonly ar?: { readonly whitenedDistanceAuroc?: number | null };
  };
  readonly pureDetectorOnly?: {
    readonly en?: { readonly auroc?: number | null };
    readonly ar?: { readonly auroc?: number | null };
  };
}

export interface PhysicsSummaryLike {
  readonly memory?: { readonly peakVramMib?: number | null };
  readonly wanEgressBytes?: number;
  readonly outputTokensTotal?: number;
}

export function resolveArEnPrideBarVerdict(
  arEn: ArEnSummaryLike,
  ood: OodSummaryLike | null,
  physics: PhysicsSummaryLike | null,
): 'GO' | 'PRIDE_BAR_HOLD' {
  const existing = arEn.prideBar?.verdict;
  if (existing === 'GO' || existing === 'PRIDE_BAR_HOLD') {
    return existing;
  }
  const enEce = arEn.byLanguage.en.ece15 ?? null;
  const arEce = arEn.byLanguage.ar.ece15 ?? null;
  const gate1Pass = isFiniteLe(enEce, 0.035) && isFiniteLe(arEce, 0.045);

  const acc = arEn.overall.accuracy;
  const langGapAbs = Math.abs(arEn.byLanguage.en.accuracy - arEn.byLanguage.ar.accuracy);
  const guardAuroc = arEn.bySlice?.pdpl_injection_guard?.overall?.auroc ?? null;
  const routeMacroF1 = arEn.bySlice?.enterprise_queue_triage?.overall?.macroF1 ?? null;
  const gate3Pass =
    isFiniteGe(acc, 0.85) &&
    isFiniteLe(langGapAbs, 0.05) &&
    isFiniteGe(guardAuroc, 0.88) &&
    isFiniteGe(routeMacroF1, 0.82);

  const gate4Pass =
    isFiniteGe(arEn.overall.conformalCoverage, 0.90) &&
    isFiniteGe(arEn.overall.conformalSingletonRate, 0.70);

  const pureOodRecall = arEn.overall.oodDetectorOnlyAbstentionRate ?? null;
  const idFalse = arEn.overall.idFalseAbstentionRate ?? null;
  const oodEn = ood?.metrics?.en?.whitenedDistanceAuroc ?? ood?.pureDetectorOnly?.en?.auroc ?? null;
  const oodAr = ood?.metrics?.ar?.whitenedDistanceAuroc ?? ood?.pureDetectorOnly?.ar?.auroc ?? null;
  const gate5Pass =
    isFiniteGe(pureOodRecall, 0.85) &&
    isFiniteLe(idFalse, 0.15) &&
    isFiniteGe(oodEn, 0.95) &&
    isFiniteGe(oodAr, 0.95);

  const enPermTvd = arEn.byLanguage.en.permutationTvd ?? null;
  const arPermTvd = arEn.byLanguage.ar.permutationTvd ?? null;
  const maxLangPermTvd = enPermTvd !== null && arPermTvd !== null ? Math.max(enPermTvd, arPermTvd) : null;
  const evaluationMode = arEn.evaluationMode ?? 'raw_single_pass';
  const gate6Pass =
    evaluationMode === 'raw_single_pass' &&
    isFiniteLe(arEn.overall.complementCoherenceError, 0.05) &&
    isFiniteLe(arEn.overall.permutationTvd, 0.04) &&
    isFiniteLe(maxLangPermTvd, 0.045);

  const wan = arEn.wanEgressBytes ?? null;
  const outTok = arEn.outputTokensTotal ?? null;
  const physicsVram = physics?.memory?.peakVramMib ?? null;
  const gate7Pass = wan === 0 && outTok === 0 && isFiniteLe(physicsVram, 7702);

  return gate1Pass && gate3Pass && gate4Pass && gate5Pass && gate6Pass && gate7Pass
    ? 'GO'
    : 'PRIDE_BAR_HOLD';
}

export function evaluateOption2ProudGo4b(params: {
  readonly arEnPrideBarVerdict: string | null;
  readonly arEnAcc: number | null;
  readonly arEnSac5Cov: number | null;
  readonly arEnSac5Breach: boolean;
  readonly arEnSac1Cov: number | null;
  readonly arEnSac1Breach: boolean;
  readonly oodMin: number | null;
  readonly effectiveDpPairAcc: number | null;
  readonly dpPrimaryEvalMode: string;
  readonly jevalAcc: number | null;
  readonly maxExtEce: number | null;
  readonly permTvd: number | null;
  readonly cohErr: number | null;
  readonly parityMaxKl: number | null;
  readonly parityTokenizerMatchRate: number | null;
  readonly physicsReceiptLinked: boolean;
  readonly physicsVram: number | null;
  readonly physicsWan: number | null;
  readonly physicsOutTok: number | null;
}): Option2ProudGo4bResult {
  const checks: Record<string, { pass: boolean; [k: string]: unknown }> = {
    arEnPrideBarGo: {
      observed: params.arEnPrideBarVerdict,
      required: 'GO',
      pass: params.arEnPrideBarVerdict === 'GO',
    },
    arEnAccGe93: {
      observed: params.arEnAcc,
      threshold: 0.93,
      pass: isFiniteGe(params.arEnAcc, 0.93),
    },
    arEnSacAt5Ge88: {
      observed: params.arEnSac5Cov,
      miscalibratedBreach: params.arEnSac5Breach,
      threshold: 0.88,
      pass: isFiniteGe(params.arEnSac5Cov, 0.88) && !params.arEnSac5Breach,
    },
    arEnSacAt1Ge45: {
      observed: params.arEnSac1Cov,
      miscalibratedBreach: params.arEnSac1Breach,
      threshold: 0.45,
      pass: isFiniteGe(params.arEnSac1Cov, 0.45) && !params.arEnSac1Breach,
    },
    nativeOodAurocGe0985: {
      observedMin: params.oodMin,
      threshold: 0.985,
      pass: isFiniteGe(params.oodMin, 0.985),
    },
    decisionPivotPairAccGe52: {
      observed: params.effectiveDpPairAcc,
      floorThreshold: 0.52,
      targetThreshold: 0.55,
      evaluationMode: params.dpPrimaryEvalMode,
      pass: isFiniteGe(params.effectiveDpPairAcc, 0.52),
    },
    jevalEnAccGe70: {
      observed: params.jevalAcc,
      threshold: 0.70,
      pass: isFiniteGe(params.jevalAcc, 0.70),
    },
    externalEceLe0040: {
      observedMax: params.maxExtEce,
      threshold: 0.040,
      pass: isFiniteLe(params.maxExtEce, 0.040),
    },
    permTvdLe0020: {
      observed: params.permTvd,
      threshold: 0.020,
      pass: isFiniteLe(params.permTvd, 0.020),
    },
    cohErrLe0025: {
      observed: params.cohErr,
      threshold: 0.025,
      pass: isFiniteLe(params.cohErr, 0.025),
    },
    parityMaxKlLe0010: {
      observed: params.parityMaxKl,
      tokenizerExactMatchRate: params.parityTokenizerMatchRate,
      threshold: 0.010,
      pass: isFiniteLe(params.parityMaxKl, 0.010) && params.parityTokenizerMatchRate === 1.0,
    },
    physicsVramLe7702AndZeroWan: {
      physicsReceiptLinked: params.physicsReceiptLinked,
      observedPeakVramMib: params.physicsVram,
      wanEgressBytes: params.physicsWan,
      outputTokensTotal: params.physicsOutTok,
      maxVramMib: 7702,
      pass:
        params.physicsReceiptLinked &&
        isFiniteLe(params.physicsVram, 7702) &&
        params.physicsWan === 0 &&
        params.physicsOutTok === 0,
    },
  };
  const passedCount = Object.values(checks).filter((c) => c.pass).length;
  const totalChecks = Object.keys(checks).length;
  const allPassed = passedCount === totalChecks;
  return {
    verdict: allPassed ? 'OPTION2_PROUD_GO_4B' : 'HOLD_4B_REVIEW_REQUIRED',
    allPassed,
    passedCount,
    totalChecks,
    jevalSacAt5Waived: true,
    waivedTo: 'BYO Stock 12B / optional v1.1',
    checks,
  };
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const predDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions', args.tag);
  fs.mkdirSync(predDir, { recursive: true });
  fs.mkdirSync(path.dirname(args.outPath), { recursive: true });

  const dpDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core');
  const jevalDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'jeval');

  const dpDevAll = loadJsonl<ExternalDecisionItem>(path.join(dpDir, 'dev_cal.jsonl'));
  const dpTestItems =
    args.mode === 'full'
      ? loadJsonl<ExternalDecisionItem>(path.join(dpDir, 'eval_test.jsonl'))
      : loadJsonl<ExternalDecisionItem>(path.join(dpDir, 'phase0_pilot.jsonl'));

  const jevalDevAll = loadJsonl<ExternalDecisionItem>(path.join(jevalDir, 'dev_cal.jsonl'));
  const jevalTestAll = loadJsonl<ExternalDecisionItem>(path.join(jevalDir, 'eval_test.jsonl'));
  const jevalDevItems = args.mode === 'full' ? jevalDevAll : buildStratifiedSubset(jevalDevAll, 12);
  const jevalTestItems = args.mode === 'full' ? jevalTestAll : buildStratifiedSubset(jevalTestAll, 30);
  const jevalDevKgt62 = jevalDevItems.filter((it) => it.optionKeys.length > 62);
  const jevalTestKgt62 = jevalTestItems.filter((it) => it.optionKeys.length > 62);

  const effectiveModelPath = args.modelPath || process.env.J_DECISION_BASE_MODEL_GGUF?.trim() || '';
  const modelSha256 =
    effectiveModelPath && fs.existsSync(effectiveModelPath)
      ? sha256FileStream(effectiveModelPath)
      : null;
  const loraSha256 = args.loraPath && fs.existsSync(args.loraPath) ? sha256FileStream(args.loraPath) : null;
  const artifactKey = (loraSha256 ?? modelSha256 ?? 'unknown').slice(0, 10);

  const modeTag = args.mode === 'full' ? '_full' : '_pilot';
  const ctxTag = `_c${args.maxStateChars}`;
  const cacheSuffix = `${modeTag}${ctxTag}_${artifactKey}`;
  const fullCacheSuffix = `_full${ctxTag}_${artifactKey}`;

  let dpDevRows =
    loadOrNull(path.join(predDir, `dp_devcal_raw${cacheSuffix}.jsonl`)) ??
    (args.mode === 'pilot' ? loadOrNull(path.join(predDir, `dp_devcal_raw${fullCacheSuffix}.jsonl`)) : null);
  let dpTestRows =
    loadOrNull(path.join(predDir, `dp_test_raw${cacheSuffix}.jsonl`)) ??
    (args.mode === 'pilot' ? loadFilteredFromFullCache(path.join(predDir, `dp_test_raw${fullCacheSuffix}.jsonl`), dpTestItems) : null);
  let jevalDevRows =
    loadOrNull(path.join(predDir, `jeval_dev_raw${cacheSuffix}.jsonl`)) ??
    (args.mode === 'pilot' ? loadFilteredFromFullCache(path.join(predDir, `jeval_dev_raw${fullCacheSuffix}.jsonl`), jevalDevItems) : null);
  let jevalTestRows =
    loadOrNull(path.join(predDir, `jeval_test_raw${cacheSuffix}.jsonl`)) ??
    (args.mode === 'pilot' ? loadFilteredFromFullCache(path.join(predDir, `jeval_test_raw${fullCacheSuffix}.jsonl`), jevalTestItems) : null);
  let jevalKgt62HaDev = loadOrNull(path.join(predDir, `jeval_dev_kgt62_ha${cacheSuffix}.jsonl`));
  let jevalKgt62HaTest = loadOrNull(path.join(predDir, `jeval_test_kgt62_ha${cacheSuffix}.jsonl`));

  let peakVramMib = 0;

  const needRawPass =
    !dpDevRows ||
    !dpTestRows ||
    !jevalDevRows ||
    !jevalTestRows ||
    (args.evalKgt62Ha && (!jevalKgt62HaDev || !jevalKgt62HaTest));
  const needCotPass = args.system2CotMode !== 'off';

  const triggerKey =
    args.cotTrigger === 'conformal'
      ? `conformal_${args.cotConformalMethod}_card_a${Math.round(args.cotConformalAlpha * 100)}`
      : `threshold_t${Math.round(args.cotConfThreshold * 100)}`;
  const cotCachePath = path.join(
    predDir,
    `dp_test_cot_${args.system2CotMode}_${triggerKey}_tok${args.cotMaxTokens}${cacheSuffix}.jsonl`,
  );
  const devCotCountTag = args.cotDevcalMax > 0 ? `_n${args.cotDevcalMax}` : '';
  const sharedCotDevCachePath = path.join(
    predDir,
    `dp_devcal_cot_${args.system2CotMode}_${triggerKey}_tok${args.cotMaxTokens}${devCotCountTag}${ctxTag}_${artifactKey}.jsonl`,
  );
  const legacyCotDevCachePath = path.join(
    predDir,
    `dp_devcal_cot_${args.system2CotMode}_${triggerKey}_tok${args.cotMaxTokens}${cacheSuffix}.jsonl`,
  );
  const cotDevCachePath =
    args.cotDevcalMax === 0 && !fs.existsSync(sharedCotDevCachePath) && fs.existsSync(legacyCotDevCachePath)
      ? legacyCotDevCachePath
      : sharedCotDevCachePath;
  const pilotCotCachePath = path.join(
    predDir,
    `dp_test_cot_${args.system2CotMode}_${triggerKey}_tok${args.cotMaxTokens}_pilot${ctxTag}_${artifactKey}.jsonl`,
  );
  const rawMetaCachePath = path.join(predDir, `raw_meta${cacheSuffix}.json`);
  const cotMetaCachePath = `${cotCachePath}.meta.json`;
  const needCotServer = needCotPass && (!fs.existsSync(cotCachePath) || !fs.existsSync(cotDevCachePath));

  if (needRawPass || needCotServer) {
    const resolvedModelPath = requireLocalPath('baseModelGguf', effectiveModelPath);
    const srv = await startLocalLlamaServer({
      name: `w33c-${args.tag}`,
      modelPath: resolvedModelPath,
      ...(args.binaryPath !== undefined ? { binaryPath: args.binaryPath } : {}),
      ...(args.loraPath !== undefined ? { loraPath: args.loraPath } : {}),
      ctxSize: args.ctxSize,
      parallel: args.parallel,
      gpuLayers: args.gpuLayers,
      cacheRamMib: args.cacheRamMib,
      maxVramMib: args.maxVramMib,
      swaFull: true,
      disableCudaGraphs: args.disableCudaGraphs,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);

    const onSignal = (sig: NodeJS.Signals): void => {
      void srv.stop().finally(() => {
        process.exit(sig === 'SIGINT' ? 130 : 143);
      });
    };
    process.once('SIGINT', onSignal);
    process.once('SIGTERM', onSignal);

    try {
      if (!dpDevRows) {
        const res = await runJDecisionLocalSuite({
          items: dpDevAll,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          modelId: args.modelId,
          maxStateChars: args.maxStateChars,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        dpDevRows = res.rows;
        saveJsonl(path.join(predDir, `dp_devcal_raw${cacheSuffix}.jsonl`), dpDevRows);
      }
      if (!dpTestRows) {
        const res = await runJDecisionLocalSuite({
          items: dpTestItems,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          modelId: args.modelId,
          maxStateChars: args.maxStateChars,
          progressEvery: 500,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        dpTestRows = res.rows;
        saveJsonl(path.join(predDir, `dp_test_raw${cacheSuffix}.jsonl`), dpTestRows);
      }
      if (!jevalDevRows) {
        const res = await runJDecisionLocalSuite({
          items: jevalDevItems,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          modelId: args.modelId,
          maxStateChars: args.maxStateChars,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalDevRows = res.rows;
        saveJsonl(path.join(predDir, `jeval_dev_raw${cacheSuffix}.jsonl`), jevalDevRows);
      }
      if (!jevalTestRows) {
        const res = await runJDecisionLocalSuite({
          items: jevalTestItems,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          modelId: args.modelId,
          maxStateChars: args.maxStateChars,
          progressEvery: 500,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalTestRows = res.rows;
        saveJsonl(path.join(predDir, `jeval_test_raw${cacheSuffix}.jsonl`), jevalTestRows);
      }
      if (needCotServer) {
        const dpCalibrator = selectCalibratorHyperparamsOof(dpDevRows).calibrator;
        const dpDevCal = applyOofCalibratorToDevPredictions(dpDevRows, dpCalibrator);
        const dpConformal =
          args.cotTrigger === 'conformal'
            ? fitCotConformalTrigger(dpDevCal, args.cotConformalAlpha, args.cotConformalMethod)
            : null;
        const dpCalTest = applyCalibratorToPredictions(dpTestRows, dpCalibrator);
        const triggerOpts = {
          mode: args.system2CotMode === 'all' ? ('all' as const) : ('selective' as const),
          trigger: args.cotTrigger,
          conformalQuantiles: dpConformal,
          confThreshold: args.cotConfThreshold,
        };

        let devCotResult: CotBatchRunResult | null = null;
        if (!fs.existsSync(cotDevCachePath)) {
          const allDevTargets = selectCotEscalationTargets(dpDevCal, triggerOpts);
          const devTargets = stratifyCotDevTargets(allDevTargets, dpDevCal, args.cotDevcalMax);
          const devItemById = new Map(dpDevAll.map((it) => [it.id, it]));
          devCotResult = await runCotEscalationBatch({
            targets: devTargets,
            itemById: devItemById,
            cachePath: cotDevCachePath,
            socketPath: srv.socketPath,
            modelLabel: args.tag,
            maxStateChars: args.maxStateChars,
            cotMaxTokens: args.cotMaxTokens,
            concurrency: args.cotConcurrency,
            phaseTag: 'system2_cot_dev_cal',
            enableGemmaThink: args.enableGemmaThink,
          });
        }

        if (!fs.existsSync(cotCachePath) || !fs.existsSync(cotMetaCachePath)) {
          const allDevTargetsForMeta = selectCotEscalationTargets(dpDevCal, triggerOpts);
          const testTargets = selectCotEscalationTargets(dpCalTest, triggerOpts);
          const itemById = new Map(dpTestItems.map((it) => [it.id, it]));
          const testCotResult = await runCotEscalationBatch({
            targets: testTargets,
            itemById,
            cachePath: cotCachePath,
            socketPath: srv.socketPath,
            modelLabel: args.tag,
            maxStateChars: args.maxStateChars,
            cotMaxTokens: args.cotMaxTokens,
            concurrency: args.cotConcurrency,
            phaseTag: 'system2_cot',
            enableGemmaThink: args.enableGemmaThink,
            seedPaths:
              args.mode === 'full'
                ? [`${pilotCotCachePath}.meta-rows.jsonl`, pilotCotCachePath]
                : [],
          });

          peakVramMib = Math.max(peakVramMib, sampleNvidiaVramMib().usedMib);
          fs.writeFileSync(
            cotMetaCachePath,
            JSON.stringify(
              {
                cotTrigger: args.cotTrigger,
                conformalMethod: dpConformal ? dpConformal.method : null,
                stratifyByCardinality: dpConformal !== null,
                cotConformalAlpha: args.cotTrigger === 'conformal' ? args.cotConformalAlpha : null,
                conformalGlobalQuantile:
                  dpConformal && Number.isFinite(dpConformal.globalQuantile) ? dpConformal.globalQuantile : null,
                cardinalityQuantiles: dpConformal?.cardinalityQuantiles ?? null,
                singletonConfidenceThreshold:
                  dpConformal?.singletonConfidenceThreshold !== undefined &&
                  Number.isFinite(dpConformal.singletonConfidenceThreshold)
                    ? dpConformal.singletonConfidenceThreshold
                    : null,
                ctxSize: args.ctxSize,
                parallel: args.parallel,
                swaFull: true,
                disableCudaGraphs: args.disableCudaGraphs,
                peakVramMib,
                escalatedItemCount: testCotResult.rows.length,
                devCalEscalatedItemCount: devCotResult ? devCotResult.rows.length : loadOrNull(cotDevCachePath)?.length ?? 0,
                devCalEscalationTargetIds: allDevTargetsForMeta.map((t) => t.id),
                emptyThoughtCount: testCotResult.emptyThoughtCount,
                meanThoughtChars:
                  testCotResult.rows.length > 0
                    ? Number((testCotResult.sumThoughtChars / testCotResult.rows.length).toFixed(1))
                    : 0,
              },
              null,
              2,
            ) + '\n',
            'utf8',
          );
        }
      }
      if (args.evalKgt62Ha) {
        if (!jevalKgt62HaDev) {
          if (jevalDevKgt62.length > 0) {
            const res = await runJDecisionLocalSuite({
              items: jevalDevKgt62,
              socketPath: srv.socketPath,
              highAssurance: true,
              modelLabel: `${args.tag}-jeval-kgt62-ha`,
              modelId: args.modelId,
              maxStateChars: args.maxStateChars,
              progressEvery: 50,
            });
            peakVramMib = Math.max(peakVramMib, res.peakVramMib);
            jevalKgt62HaDev = res.rows;
          } else {
            jevalKgt62HaDev = [];
          }
          saveJsonl(path.join(predDir, `jeval_dev_kgt62_ha${cacheSuffix}.jsonl`), jevalKgt62HaDev);
        }
        if (!jevalKgt62HaTest) {
          if (jevalTestKgt62.length > 0) {
            const res = await runJDecisionLocalSuite({
              items: jevalTestKgt62,
              socketPath: srv.socketPath,
              highAssurance: true,
              modelLabel: `${args.tag}-jeval-kgt62-ha`,
              modelId: args.modelId,
              maxStateChars: args.maxStateChars,
              progressEvery: 50,
            });
            peakVramMib = Math.max(peakVramMib, res.peakVramMib);
            jevalKgt62HaTest = res.rows;
          } else {
            jevalKgt62HaTest = [];
          }
          saveJsonl(path.join(predDir, `jeval_test_kgt62_ha${cacheSuffix}.jsonl`), jevalKgt62HaTest);
        }
      } else {
        jevalKgt62HaDev = jevalKgt62HaDev ?? [];
        jevalKgt62HaTest = jevalKgt62HaTest ?? [];
      }
    } finally {
      process.off('SIGINT', onSignal);
      process.off('SIGTERM', onSignal);
      await srv.stop();
    }
  }
  if (!args.evalKgt62Ha) {
    jevalKgt62HaDev = jevalKgt62HaDev ?? [];
    jevalKgt62HaTest = jevalKgt62HaTest ?? [];
  }

  if (!dpDevRows || !dpTestRows || !jevalDevRows || !jevalTestRows || !jevalKgt62HaDev || !jevalKgt62HaTest) {
    throw new Error('Internal error: raw evaluation prediction arrays were not populated.');
  }

  const dpRawMetrics = evaluateBothModes(args.tag, dpDevRows, dpTestRows);
  const dpKBuckets = computeKBucketBreakdown(args.tag, dpDevRows, dpTestRows);

  const jevalMetrics = evaluateBothModes(args.tag, jevalDevRows, jevalTestRows);
  const jevalConformalLacArtifact = fitSplitConformalQuantiles(
    jevalMetrics.calDevRows
      .filter((r) => !r.parseFailed && (r.calibratedProbabilities ?? r.rawProbabilities).length >= 2)
      .map((r) => ({
        probabilities: r.calibratedProbabilities ?? r.rawProbabilities,
        labelIndex: r.labelIndex,
        language: r.language,
      })),
    { alpha: 0.10, method: 'lac', stratifyByCardinality: true },
  );
  const jevalConformalLac = evaluateConformalOnRows(
    jevalMetrics.calTestRows,
    jevalConformalLacArtifact,
    true,
  );
  const jevalKBuckets = computeKBucketBreakdown(`${args.tag}:jeval`, jevalDevRows, jevalTestRows);
  const jevalKgt62HaMetrics =
    jevalKgt62HaTest.length > 0 && jevalKgt62HaDev.length >= 2
      ? evaluateBothModes(`${args.tag}-jeval-kgt62-ha`, jevalKgt62HaDev, jevalKgt62HaTest)
      : null;
  const jevalEv = evaluateBothModes(
    `${args.tag}:evidence`,
    jevalDevRows.filter((r) => r.subtrack === 'evidence_grounded'),
    jevalTestRows.filter((r) => r.subtrack === 'evidence_grounded'),
  );
  const jevalLat = evaluateBothModes(
    `${args.tag}:latent`,
    jevalDevRows.filter((r) => r.subtrack === 'latent_specialist'),
    jevalTestRows.filter((r) => r.subtrack === 'latent_specialist'),
  );
  const jevalCleanDevRows = jevalDevRows.filter((r) => r.family !== 'nlu-eval-68');
  const jevalCleanTestRows = jevalTestRows.filter((r) => r.family !== 'nlu-eval-68');
  const jevalCleanMetrics = evaluateBothModes(
    `${args.tag}:excl_nlu_eval_68`,
    jevalCleanDevRows,
    jevalCleanTestRows,
  );
  const jevalCleanKgt62DevRows = jevalCleanDevRows.filter((r) => r.optionKeys.length > 62);
  const jevalCleanKgt62TestRows = jevalCleanTestRows.filter((r) => r.optionKeys.length > 62);
  const jevalCleanKgt62Metrics =
    jevalCleanKgt62TestRows.length > 0 && jevalCleanKgt62DevRows.length >= 2
      ? evaluateBothModes(`${args.tag}:kgt62_excl_nlu_eval_68`, jevalCleanKgt62DevRows, jevalCleanKgt62TestRows)
      : null;

  let reportCtxSize = args.ctxSize;
  let reportParallel = args.parallel;
  let reportSwaFull = true;
  let reportDisableCudaGraphs: boolean | 'auto' = args.disableCudaGraphs;
  let system2CotSection: Record<string, unknown> | null = null;
  let dpTestCotRowsSnapshot: ModelPredictionRow[] | null = null;
  let dpCombinedTestRowsSnapshot: ModelPredictionRow[] | null = null;
  let effectiveDpPairAcc = dpRawMetrics.zeroShot.pairAccuracy ?? 0;
  let effectiveDpAcc = dpRawMetrics.zeroShot.accuracy;
  let dpPrimaryEvalMode: 'raw_single_pass' | 'system2_cot_escalation' = 'raw_single_pass';

  if (args.system2CotMode !== 'off' && fs.existsSync(cotCachePath)) {
    const cotRows = loadJsonl<ModelPredictionRow>(cotCachePath);
    dpTestCotRowsSnapshot = cotRows;
    const dpDevCotRows = fs.existsSync(cotDevCachePath) ? loadJsonl<ModelPredictionRow>(cotDevCachePath) : [];
    const cotMeta = fs.existsSync(cotMetaCachePath)
      ? (JSON.parse(fs.readFileSync(cotMetaCachePath, 'utf8')) as {
          cotTrigger?: string;
          conformalMethod?: string | null;
          stratifyByCardinality?: boolean;
          cotConformalAlpha?: number | null;
          conformalGlobalQuantile?: number | null;
          cardinalityQuantiles?: Record<string, number> | null;
          ctxSize?: number;
          parallel?: number;
          swaFull?: boolean;
          disableCudaGraphs?: boolean | 'auto';
          peakVramMib?: number;
          escalatedItemCount?: number;
          devCalEscalatedItemCount?: number;
          devCalEscalationTargetIds?: string[];
          emptyThoughtCount?: number;
          meanThoughtChars?: number;
          parityMatches?: number | null;
          parityMaxProbDiff?: number | null;
        })
      : {};
    if (typeof cotMeta.ctxSize === 'number') reportCtxSize = cotMeta.ctxSize;
    if (typeof cotMeta.parallel === 'number') reportParallel = cotMeta.parallel;
    if (typeof cotMeta.swaFull === 'boolean') reportSwaFull = cotMeta.swaFull;
    if (cotMeta.disableCudaGraphs !== undefined) reportDisableCudaGraphs = cotMeta.disableCudaGraphs;
    if (typeof cotMeta.peakVramMib === 'number' && cotMeta.peakVramMib > 0) {
      peakVramMib = Math.max(peakVramMib, cotMeta.peakVramMib);
    }
    let devEscalationTargetIds: Set<string> | undefined;
    if (Array.isArray(cotMeta.devCalEscalationTargetIds)) {
      devEscalationTargetIds = new Set(cotMeta.devCalEscalationTargetIds);
    } else if (dpDevRows.length > 0 && args.system2CotMode === 'selective') {
      const calTmp = selectCalibratorHyperparamsOof(dpDevRows).calibrator;
      const devCalTmp = applyOofCalibratorToDevPredictions(dpDevRows, calTmp);
      const confMethod = (cotMeta.conformalMethod === 'raps' ? 'raps' : 'lac') as 'lac' | 'raps';
      const triggerMode = (cotMeta.cotTrigger === 'threshold' ? 'threshold' : 'conformal') as CotTrigger;
      const confQ =
        triggerMode === 'conformal'
          ? fitCotConformalTrigger(devCalTmp, cotMeta.cotConformalAlpha ?? args.cotConformalAlpha, confMethod)
          : null;
      const targetsTmp = selectCotEscalationTargets(devCalTmp, {
        mode: 'selective',
        trigger: triggerMode,
        conformalQuantiles: confQ,
        confThreshold: args.cotConfThreshold,
      });
      devEscalationTargetIds = new Set(targetsTmp.map((t) => t.id));
    }
    const combinedEval = evaluateCombinedCotWithSeparateCalibration({
      tag: args.tag,
      dpDevRows,
      dpDevCotRows,
      dpTestRows,
      dpTestCotRows: cotRows,
      cotScalarOnly: args.cotDevcalScalarT,
      ...(devEscalationTargetIds !== undefined ? { devEscalationTargetIds } : {}),
    });
    const combinedTestRows = combinedEval.combinedTestRows;
    dpCombinedTestRowsSnapshot = combinedTestRows;
    const combinedMetrics = {
      zeroShot: combinedEval.zeroShot,
      devCalibrated: combinedEval.devCalibrated,
      calibrateTimeMs: combinedEval.calibrateTimeMs,
    };
    const combinedKBuckets = computeKBucketBreakdown(
      `${args.tag}+system2_cot`,
      combinedEval.combinedDevRows,
      combinedTestRows,
    );
    const escalatedOnlyMetrics =
      cotRows.length > 0
        ? computeSuiteMetrics({
            modelLabel: `${args.tag}:cot_escalated_only`,
            modeLabel: 'zero_shot',
            testRows: cotRows,
            useCalibrated: false,
          })
        : null;
    const totalOutTokens = cotRows.reduce((s, r) => s + r.outputTokens, 0);
    const hitCapCount = cotRows.filter((r) => r.outputTokens >= args.cotMaxTokens - 1).length;
    const hitCapRate = cotRows.length > 0 ? Number((hitCapCount / cotRows.length).toFixed(4)) : 0;

    const combinedByFamily = new Map<string, ModelPredictionRow[]>();
    for (const r of combinedTestRows) {
      const arr = combinedByFamily.get(r.family) ?? [];
      arr.push(r);
      combinedByFamily.set(r.family, arr);
    }
    const cotByFamily = new Map<string, ModelPredictionRow[]>();
    for (const r of cotRows) {
      const arr = cotByFamily.get(r.family) ?? [];
      arr.push(r);
      cotByFamily.set(r.family, arr);
    }
    const byFamily: Record<string, unknown> = {};
    for (const fam of Array.from(combinedByFamily.keys()).sort()) {
      const famCombined = combinedByFamily.get(fam)!;
      const famCot = cotByFamily.get(fam) ?? [];
      const famMetrics = computeSuiteMetrics({
        modelLabel: `${args.tag}+cot:${fam}`,
        modeLabel: 'zero_shot',
        testRows: famCombined,
        useCalibrated: false,
      });
      const famHitCap = famCot.filter((r) => r.outputTokens >= args.cotMaxTokens - 1).length;
      byFamily[fam] = {
        count: famMetrics.count,
        pairCount: famMetrics.pairCount,
        accuracy: famMetrics.accuracy,
        pairAccuracy: famMetrics.pairAccuracy,
        escalatedCount: famCot.length,
        meanOutputTokensEscalated:
          famCot.length > 0 ? Number((famCot.reduce((s, r) => s + r.outputTokens, 0) / famCot.length).toFixed(2)) : 0,
        hitCapCount: famHitCap,
        hitCapRate: famCot.length > 0 ? Number((famHitCap / famCot.length).toFixed(4)) : 0,
      };
    }

    effectiveDpPairAcc = combinedMetrics.zeroShot.pairAccuracy ?? 0;
    effectiveDpAcc = combinedMetrics.zeroShot.accuracy;
    dpPrimaryEvalMode = 'system2_cot_escalation';

    const sortedCotLatencies = cotRows.map((r) => r.latencyMs).sort((a, b) => a - b);
    const sortedCombinedLatencies = combinedTestRows.map((r) => r.latencyMs).sort((a, b) => a - b);

    system2CotSection = {
      evaluationMode: 'system2_cot_escalation',
      cotMode: args.system2CotMode,
      cotTrigger: cotMeta.cotTrigger ?? args.cotTrigger,
      conformalMethod: cotMeta.conformalMethod ?? (args.cotTrigger === 'conformal' ? args.cotConformalMethod : null),
      stratifyByCardinality: cotMeta.stratifyByCardinality ?? args.cotTrigger === 'conformal',
      cotConformalAlpha: cotMeta.cotConformalAlpha ?? (args.cotTrigger === 'conformal' ? args.cotConformalAlpha : null),
      conformalGlobalQuantile: cotMeta.conformalGlobalQuantile ?? null,
      cardinalityQuantiles: cotMeta.cardinalityQuantiles ?? null,
      cotConfThreshold: args.cotConfThreshold,
      cotMaxTokens: args.cotMaxTokens,
      cotConcurrency: cotMeta.parallel ?? args.cotConcurrency,
      swaFull: cotMeta.swaFull ?? null,
      disableCudaGraphs: cotMeta.disableCudaGraphs ?? null,
      ...(cotMeta.parityMatches !== undefined ? { parityMatches: cotMeta.parityMatches } : {}),
      ...(cotMeta.parityMaxProbDiff !== undefined ? { parityMaxProbDiff: cotMeta.parityMaxProbDiff } : {}),
      peakVramMib: typeof cotMeta.peakVramMib === 'number' ? cotMeta.peakVramMib : peakVramMib,
      cotDevCalMax: args.cotDevcalMax,
      cotDevCalScalarT: args.cotDevcalScalarT,
      enableGemmaThink: args.enableGemmaThink,
      totalItems: dpTestRows.length,
      escalatedCount: cotRows.length,
      devCalEscalatedCount: dpDevCotRows.length,
      devCalCotFraction: combinedEval.devCalCotFraction,
      testCotFraction: combinedEval.testCotFraction,
      exchangeableDevCotCal: combinedEval.exchangeableDevCotCal,
      cotCalibratorUsed: combinedEval.cotCalibratorUsed,
      rawCalibratorHyperparams: combinedEval.rawCalibratorHyperparams,
      cotCalibratorHyperparams: combinedEval.cotCalibratorHyperparams,
      escalationRate: dpTestRows.length > 0 ? cotRows.length / dpTestRows.length : 0,
      emptyThoughtCount: cotMeta.emptyThoughtCount ?? null,
      meanThoughtChars: cotMeta.meanThoughtChars ?? null,
      escalatedLatencyP50Ms: sortedCotLatencies.length > 0 ? percentile(sortedCotLatencies, 0.5) : null,
      escalatedLatencyP95Ms: sortedCotLatencies.length > 0 ? percentile(sortedCotLatencies, 0.95) : null,
      combinedLatencyP50Ms: sortedCombinedLatencies.length > 0 ? percentile(sortedCombinedLatencies, 0.5) : null,
      combinedLatencyP95Ms: sortedCombinedLatencies.length > 0 ? percentile(sortedCombinedLatencies, 0.95) : null,
      outputTokensTotal: totalOutTokens,
      meanOutputTokensEscalated: cotRows.length > 0 ? Number((totalOutTokens / cotRows.length).toFixed(2)) : 0,
      hitCapCount,
      hitCapRate,
      escalatedSliceZeroShot: escalatedOnlyMetrics,
      combinedWithRawFallback: combinedMetrics,
      combinedKBuckets,
      byFamily,
    };
  }

  let proudGo4bGate: Record<string, unknown> | null = null;
  let option2ProudGo4b: Option2ProudGo4bResult | null = null;
  if (args.arEnSummaryPath && args.oodSummaryPath && args.parityReceiptPath) {
    const arEn = JSON.parse(fs.readFileSync(args.arEnSummaryPath, 'utf8')) as ArEnSummaryLike;
    const ood = JSON.parse(fs.readFileSync(args.oodSummaryPath, 'utf8')) as OodSummaryLike;
    const parity = JSON.parse(fs.readFileSync(args.parityReceiptPath, 'utf8')) as {
      maxKl?: number | null;
      tokenizerExactMatchRate?: number | null;
    };
    const physics = args.physicsReceiptPath
      ? (JSON.parse(fs.readFileSync(args.physicsReceiptPath, 'utf8')) as PhysicsSummaryLike)
      : null;

    const jevalAcc = jevalMetrics.zeroShot.accuracy;
    const jevalExtEce = jevalMetrics.devCalibrated.ece15;
    const dpExtEce = dpRawMetrics.devCalibrated.ece15;
    const maxExtEce = Math.max(jevalExtEce, dpExtEce);
    const jevalSac5 = jevalMetrics.devCalibrated.sacAt5Pct;

    const arEnAcc = arEn.overall.accuracy;
    const arEnGapAbs = Math.abs(arEn.byLanguage.en.accuracy - arEn.byLanguage.ar.accuracy);
    const arEnEce = arEn.overall.ece15;
    const permTvd = arEn.overall.permutationTvd ?? null;
    const cohErr = arEn.overall.complementCoherenceError ?? null;
    const confCov = arEn.overall.conformalCoverage ?? null;
    const confSing = arEn.overall.conformalSingletonRate ?? null;
    const arEnSac5Cov = arEn.overall.sacAt5Pct?.coverage ?? null;
    const arEnSac5Breach = arEn.overall.sacAt5Pct?.miscalibratedRiskBreach ?? true;
    const arEnSac1Cov = arEn.overall.sacAt1Pct?.coverage ?? null;
    const arEnSac1Breach = arEn.overall.sacAt1Pct?.miscalibratedRiskBreach ?? true;

    const oodEn = ood.metrics?.en?.whitenedDistanceAuroc ?? ood.pureDetectorOnly?.en?.auroc ?? null;
    const oodAr = ood.metrics?.ar?.whitenedDistanceAuroc ?? ood.pureDetectorOnly?.ar?.auroc ?? null;
    const oodMin = oodEn !== null && oodAr !== null ? Math.min(oodEn, oodAr) : null;
    const physicsVram = physics?.memory?.peakVramMib ?? null;
    const physicsWan = physics?.wanEgressBytes ?? null;
    const physicsOutTok = physics?.outputTokensTotal ?? null;

    const checks: Record<string, { pass: boolean; [k: string]: unknown }> = {
      jevalEnAccGe70: { observed: jevalAcc, threshold: 0.70, mode: 'raw_single_pass', pass: isFiniteGe(jevalAcc, 0.70) },
      decisionPivotPairAccGe40: {
        observed: effectiveDpPairAcc,
        observedAcc: effectiveDpAcc,
        threshold: 0.40,
        evaluationMode: dpPrimaryEvalMode,
        pass: isFiniteGe(effectiveDpPairAcc, 0.40),
      },
      arEnAccGe91_5: { observed: arEnAcc, threshold: 0.915, pass: isFiniteGe(arEnAcc, 0.915) },
      arEnLangGapLe1_5pp: {
        observedPp: Number.isFinite(arEnGapAbs) ? Number((arEnGapAbs * 100).toFixed(2)) : null,
        maxPp: 1.5,
        pass: isFiniteLe(arEnGapAbs, 0.015),
      },
      arEnEceLe0030: { observed: arEnEce, threshold: 0.030, pass: isFiniteLe(arEnEce, 0.030) },
      externalEceLe0040: {
        observedJevalCalEce: jevalExtEce,
        observedDpCalEce: dpExtEce,
        observedMax: maxExtEce,
        threshold: 0.040,
        pass: isFiniteLe(maxExtEce, 0.040),
      },
      permTvdLe0020: { observed: permTvd, threshold: 0.020, pass: isFiniteLe(permTvd, 0.020) },
      cohErrLe0025: { observed: cohErr, threshold: 0.025, pass: isFiniteLe(cohErr, 0.025) },
      conformalCovGe90AndSingGe70: {
        observedCoverage: confCov,
        observedSingletonRate: confSing,
        minCoverage: 0.90,
        minSingletonRate: 0.70,
        pass: isFiniteGe(confCov, 0.90) && isFiniteGe(confSing, 0.70),
      },
      nativeOodAurocGe0985: {
        observedEn: oodEn,
        observedAr: oodAr,
        observedMin: oodMin,
        threshold: 0.985,
        pass: isFiniteGe(oodMin, 0.985),
      },
      arEnSacAt5Ge85: {
        observed: arEnSac5Cov,
        miscalibratedBreach: arEnSac5Breach,
        threshold: 0.85,
        pass: isFiniteGe(arEnSac5Cov, 0.85) && !arEnSac5Breach,
      },
      jevalSacAt5Ge40: {
        observed: jevalSac5.coverage,
        severeRiskBreach: jevalSac5.severeRiskBreach,
        threshold: 0.40,
        pass: isFiniteGe(jevalSac5.coverage, 0.40) && !jevalSac5.severeRiskBreach,
      },
      parityMaxKlLe0010: {
        observed: parity.maxKl ?? null,
        tokenizerExactMatchRate: parity.tokenizerExactMatchRate ?? null,
        threshold: 0.010,
        pass: isFiniteLe(parity.maxKl, 0.010) && parity.tokenizerExactMatchRate === 1.0,
      },
      physicsVramLe7702AndZeroWan: {
        physicsReceiptLinked: physics !== null,
        observedPeakVramMib: physicsVram,
        wanEgressBytes: physicsWan,
        outputTokensTotal: physicsOutTok,
        maxVramMib: 7702,
        pass:
          physics !== null &&
          isFiniteLe(physicsVram, 7702) &&
          physicsWan === 0 &&
          physicsOutTok === 0,
      },
    };

    const resolvedArEnPrideBarVerdict = resolveArEnPrideBarVerdict(arEn, ood, physics);
    option2ProudGo4b = evaluateOption2ProudGo4b({
      arEnPrideBarVerdict: resolvedArEnPrideBarVerdict,
      arEnAcc,
      arEnSac5Cov,
      arEnSac5Breach,
      arEnSac1Cov,
      arEnSac1Breach,
      oodMin,
      effectiveDpPairAcc,
      dpPrimaryEvalMode,
      jevalAcc,
      maxExtEce,
      permTvd,
      cohErr,
      parityMaxKl: parity.maxKl ?? null,
      parityTokenizerMatchRate: parity.tokenizerExactMatchRate ?? null,
      physicsReceiptLinked: physics !== null,
      physicsVram,
      physicsWan,
      physicsOutTok,
    });

    const allPassed = Object.values(checks).every((c) => c.pass);
    proudGo4bGate = {
      verdict: allPassed ? 'PROUD_GO_4B' : 'HOLD_4B_REVIEW_REQUIRED',
      allPassed,
      passedCount: Object.values(checks).filter((c) => c.pass).length,
      totalChecks: Object.keys(checks).length,
      checks,
      option2ProudGo4b,
    };
  }

  let shippedArtifactsV1: Record<string, unknown> | null = null;
  if (args.artifactsDir !== undefined) {
    const calPath = path.join(args.artifactsDir, 'calibrator.json');
    const confPath = path.join(args.artifactsDir, 'conformal.json');
    const cotCalPath = path.join(args.artifactsDir, 'cot-calibrator.json');
    const cotConfPath = path.join(args.artifactsDir, 'cot-conformal.json');
    if (!fs.existsSync(calPath) || !fs.existsSync(confPath)) {
      throw new Error(`--artifacts-dir missing required shipped artifacts in ${args.artifactsDir}`);
    }
    const shippedCal = validateStratifiedCalibratorJson(JSON.parse(fs.readFileSync(calPath, 'utf8')));
    const shippedConf = parseSplitConformalArtifact(JSON.parse(fs.readFileSync(confPath, 'utf8')));
    const hasCotArtifacts = fs.existsSync(cotCalPath) && fs.existsSync(cotConfPath);
    const shippedCotCal = hasCotArtifacts
      ? validateStratifiedCalibratorJson(JSON.parse(fs.readFileSync(cotCalPath, 'utf8')))
      : null;
    const shippedCotConf = hasCotArtifacts
      ? parseSplitConformalArtifact(JSON.parse(fs.readFileSync(cotConfPath, 'utf8')))
      : null;

    const jevalShippedDev = applyCalibratorToPredictions(jevalDevRows, shippedCal);
    const jevalShippedTest = applyCalibratorToPredictions(jevalTestRows, shippedCal);
    const jevalShippedMetrics = computeSuiteMetrics({
      modelLabel: `${args.tag}:artifacts_v1_jeval`,
      modeLabel: 'dev_cal_calibrated',
      testRows: jevalShippedTest,
      devRows: jevalShippedDev,
      useCalibrated: true,
    });
    const jevalShippedConformal = evaluateConformalOnRows(jevalShippedTest, shippedConf, true);

    const dpRawShippedDev = applyCalibratorToPredictions(dpDevRows, shippedCal);
    const dpRawShippedTest = applyCalibratorToPredictions(dpTestRows, shippedCal);
    const dpRawShippedMetrics = computeSuiteMetrics({
      modelLabel: `${args.tag}:artifacts_v1_dp_raw`,
      modeLabel: 'dev_cal_calibrated',
      testRows: dpRawShippedTest,
      devRows: dpRawShippedDev,
      useCalibrated: true,
    });
    const dpRawShippedConformal = evaluateConformalOnRows(dpRawShippedTest, shippedConf, true);

    let cotShippedSummary: Record<string, unknown> | null = null;
    if (dpTestCotRowsSnapshot && dpCombinedTestRowsSnapshot) {
      const nonHitCapRows = dpTestCotRowsSnapshot.filter((r) => r.outputTokens < args.cotMaxTokens - 1);
      const hitCapRows = dpTestCotRowsSnapshot.filter((r) => r.outputTokens >= args.cotMaxTokens - 1);
      const hitCapIdSet = new Set(hitCapRows.map((r) => r.id));
      const escalatedIdSet = new Set(dpTestCotRowsSnapshot.map((r) => r.id));

      const nonHitCapMetrics =
        nonHitCapRows.length > 0
          ? computeSuiteMetrics({
              modelLabel: `${args.tag}:cot_non_hit_cap`,
              modeLabel: 'zero_shot',
              testRows: nonHitCapRows,
              useCalibrated: false,
            })
          : null;

      // Pair accuracy on combined test rows excluding groups with >= 1 hitCap item
      const combinedNonHitCapRows = dpCombinedTestRowsSnapshot.filter((r) => !hitCapIdSet.has(r.id));
      const cleanGroupsByGroupId = new Map<string, ModelPredictionRow[]>();
      for (const r of dpCombinedTestRowsSnapshot) {
        if (!r.groupId) continue;
        const arr = cleanGroupsByGroupId.get(r.groupId) ?? [];
        arr.push(r);
        cleanGroupsByGroupId.set(r.groupId, arr);
      }
      const cleanCombinedGroupRows: ModelPredictionRow[] = [];
      const cleanEscalatedGroupRows: ModelPredictionRow[] = [];
      let totalTestGroups = 0;
      let hitCapGroupCount = 0;
      for (const members of cleanGroupsByGroupId.values()) {
        if (members.length < 2) continue;
        totalTestGroups += 1;
        if (members.some((m) => hitCapIdSet.has(m.id))) {
          hitCapGroupCount += 1;
          continue;
        }
        cleanCombinedGroupRows.push(...members);
        if (members.some((m) => escalatedIdSet.has(m.id))) {
          cleanEscalatedGroupRows.push(...members);
        }
      }
      const cleanCombinedGroupMetrics =
        cleanCombinedGroupRows.length > 0
          ? computeSuiteMetrics({
              modelLabel: `${args.tag}:cot_combined_non_hit_cap_groups`,
              modeLabel: 'zero_shot',
              testRows: cleanCombinedGroupRows,
              useCalibrated: false,
            })
          : null;
      const cleanEscalatedGroupMetrics =
        cleanEscalatedGroupRows.length > 0
          ? computeSuiteMetrics({
              modelLabel: `${args.tag}:cot_escalated_non_hit_cap_groups`,
              modeLabel: 'zero_shot',
              testRows: cleanEscalatedGroupRows,
              useCalibrated: false,
            })
          : null;

      const cotShippedCalRows =
        shippedCotCal !== null ? applyCalibratorToPredictions(nonHitCapRows, shippedCotCal) : [];
      const cotShippedMetrics =
        cotShippedCalRows.length > 0
          ? computeSuiteMetrics({
              modelLabel: `${args.tag}:artifacts_v1_cot_non_hit_cap`,
              modeLabel: 'dev_cal_calibrated',
              testRows: cotShippedCalRows,
              useCalibrated: true,
            })
          : null;
      const cotShippedConformal =
        cotShippedCalRows.length > 0 && shippedCotConf !== null
          ? evaluateConformalOnRows(cotShippedCalRows, shippedCotConf, true)
          : null;

      cotShippedSummary = {
        cotShippedArtifactsRemoved: !hasCotArtifacts,
        totalEscalated: dpTestCotRowsSnapshot.length,
        nonHitCapCount: nonHitCapRows.length,
        hitCapCount: hitCapRows.length,
        nonHitCapRate:
          dpTestCotRowsSnapshot.length > 0
            ? Number((nonHitCapRows.length / dpTestCotRowsSnapshot.length).toFixed(4))
            : 0,
        hitCapRate:
          dpTestCotRowsSnapshot.length > 0
            ? Number((hitCapRows.length / dpTestCotRowsSnapshot.length).toFixed(4))
            : 0,
        nonHitCapAccuracy: nonHitCapMetrics?.accuracy ?? null,
        nonHitCapEscalatedOnlyPairCount: nonHitCapMetrics?.pairCount ?? 0,
        nonHitCapEscalatedOnlyPairAccuracy: nonHitCapMetrics?.pairAccuracy ?? null,
        totalTestGroups,
        hitCapGroupCount,
        nonHitCapGroupCount: totalTestGroups - hitCapGroupCount,
        nonHitCapCombinedGroupsPairAccuracy: cleanCombinedGroupMetrics?.pairAccuracy ?? null,
        nonHitCapCombinedGroupsAccuracy: cleanCombinedGroupMetrics?.accuracy ?? null,
        nonHitCapEscalatedGroupsPairCount: cleanEscalatedGroupMetrics?.pairCount ?? 0,
        nonHitCapEscalatedGroupsPairAccuracy: cleanEscalatedGroupMetrics?.pairAccuracy ?? null,
        nonHitCapEscalatedItemsRemainingCount: combinedNonHitCapRows.length,
        cotCalibratedNonHitCapAccuracy: cotShippedMetrics?.accuracy ?? null,
        cotCalibratedNonHitCapEce15: cotShippedMetrics?.ece15 ?? null,
        cotCalibratedNonHitCapBrier: cotShippedMetrics?.brier ?? null,
        cotConformalNonHitCap: cotShippedConformal,
      };
    }

    shippedArtifactsV1 = {
      artifactsDir: repoRel(args.artifactsDir),
      cotShippedArtifactsRemoved: !hasCotArtifacts,
      artifactSha256: {
        calibrator: shippedCal.artifactSha256 ?? sha256FileStream(calPath),
        conformal: shippedConf.artifactSha256 ?? sha256FileStream(confPath),
        cotCalibrator: shippedCotCal ? (shippedCotCal.artifactSha256 ?? sha256FileStream(cotCalPath)) : null,
        cotConformal: shippedCotConf ? (shippedCotConf.artifactSha256 ?? sha256FileStream(cotConfPath)) : null,
      },
      jevalEn: {
        accuracy: jevalShippedMetrics.accuracy,
        ece15: jevalShippedMetrics.ece15,
        brier: jevalShippedMetrics.brier,
        sacAt5Pct: jevalShippedMetrics.sacAt5Pct,
        conformal: jevalShippedConformal,
      },
      decisionPivotRaw: {
        accuracy: dpRawShippedMetrics.accuracy,
        pairAccuracy: dpRawShippedMetrics.pairAccuracy,
        ece15: dpRawShippedMetrics.ece15,
        sacAt5Pct: dpRawShippedMetrics.sacAt5Pct,
        conformal: dpRawShippedConformal,
      },
      system2CotNonHitCap: cotShippedSummary,
    };
  }

  const report = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    wave: args.wave,
    evalDenominatorMode: args.mode,
    canonicalRawMode: 'raw_single_pass',
    tag: args.tag,
    modelId: args.modelId,
    modelRelPath: repoRel(args.modelPath),
    modelSha256,
    loraRelPath: args.loraPath ? repoRel(args.loraPath) : null,
    loraSha256,
    ctxSize: reportCtxSize,
    parallel: reportParallel,
    swaFull: reportSwaFull,
    disableCudaGraphs: reportDisableCudaGraphs,
    maxStateChars: args.maxStateChars,
    peakVramMib,
    wanEgressBytes: 0,
    rawSinglePassOutputTokensTotal: 0,
    jevalEn: {
      devCalItems: jevalDevItems.length,
      evalTestItems: jevalTestItems.length,
      oodIndexApplied: false,
      overall: {
        zeroShot: jevalMetrics.zeroShot,
        devCalibrated: jevalMetrics.devCalibrated,
        calibrateTimeMs: jevalMetrics.calibrateTimeMs,
      },
      conformalLac: jevalConformalLac,
      byKBucketRaw: jevalKBuckets,
      kGt62HighAssuranceDiagnostic: {
        jevalKgt62HaSkipped: !args.evalKgt62Ha && jevalKgt62HaTest.length === 0,
        itemCount: jevalTestKgt62.length,
        metrics: jevalKgt62HaMetrics
          ? {
              zeroShot: jevalKgt62HaMetrics.zeroShot,
              devCalibrated: jevalKgt62HaMetrics.devCalibrated,
              calibrateTimeMs: jevalKgt62HaMetrics.calibrateTimeMs,
            }
          : null,
      },
      evidenceGrounded: {
        zeroShot: jevalEv.zeroShot,
        devCalibrated: jevalEv.devCalibrated,
        calibrateTimeMs: jevalEv.calibrateTimeMs,
      },
      latentSpecialist: {
        zeroShot: jevalLat.zeroShot,
        devCalibrated: jevalLat.devCalibrated,
        calibrateTimeMs: jevalLat.calibrateTimeMs,
      },
      cleanExclNluEval68: {
        excludedFamily: 'nlu-eval-68',
        devCalItems: jevalCleanDevRows.length,
        evalTestItems: jevalCleanTestRows.length,
        zeroShot: jevalCleanMetrics.zeroShot,
        devCalibrated: jevalCleanMetrics.devCalibrated,
        kGt62Clean: jevalCleanKgt62Metrics
          ? {
              devCalItems: jevalCleanKgt62DevRows.length,
              evalTestItems: jevalCleanKgt62TestRows.length,
              zeroShot: jevalCleanKgt62Metrics.zeroShot,
              devCalibrated: jevalCleanKgt62Metrics.devCalibrated,
            }
          : null,
      },
    },
    decisionPivotCore: {
      devCalItems: dpDevAll.length,
      evalTestItems: dpTestItems.length,
      rawSinglePass: {
        evaluationMode: 'raw_single_pass',
        outputTokensTotal: 0,
        overall: {
          zeroShot: dpRawMetrics.zeroShot,
          devCalibrated: dpRawMetrics.devCalibrated,
          calibrateTimeMs: dpRawMetrics.calibrateTimeMs,
        },
        byKBucketRaw: dpKBuckets,
      },
      system2CotEscalation: system2CotSection,
    },
    ...(shippedArtifactsV1 !== null ? { shippedArtifactsV1 } : {}),
    proudGo4bGate,
    option2ProudGo4b,
  };

  const outJson = JSON.stringify(report, null, 2) + '\n';
  fs.writeFileSync(args.outPath, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${args.outPath}.sha256`, `${sha}  ${path.basename(args.outPath)}\n`, 'utf8');

  process.stdout.write(
    `Wave 3.3c (${args.mode}) complete: JEVal_ZS=${(jevalMetrics.zeroShot.accuracy * 100).toFixed(2)}% (N=${jevalTestItems.length}) DP_Raw_Pair=${((dpRawMetrics.zeroShot.pairAccuracy ?? 0) * 100).toFixed(2)}% DP_Effective_Pair=${(effectiveDpPairAcc * 100).toFixed(2)}% (${dpPrimaryEvalMode}) gate=${proudGo4bGate ? String(proudGo4bGate.verdict) : 'UNLINKED'}\n`,
  );
}

const isMainEntry =
  process.argv[1] !== undefined &&
  path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1]);

if (isMainEntry) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
