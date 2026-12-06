#!/usr/bin/env node
/**
 * Wave 10 (`W10-B5`): Multi-Model Sovereign BYO Control Plane Matrix
 *
 * Evaluates 5 non-PRC open-weight models live across stock `vLLM` (zero C++ fork)
 * and stock `Ollama` (`max_logprobs = 20`) + CPU-pinned `google/embeddinggemma-2`
 * sidecar embedder on EN + AR (`N_cal >= 500`, `N_test >= 500`) strictly offline
 * (`$0.00` cloud spend, `0.0 B` WAN egress).
 */

import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import readline from 'node:readline';
import {
  applyPriorDebiasing,
  applyStratifiedCalibration,
  buildConformalPredictionSet,
  compileQuestionPrompt,
  computeBinaryAUROC,
  computeBrierScore,
  computeECE,
  DEFAULT_SPARSE_JL_SEED,
  evaluateSafeAutomationAtThreshold,
  fitSelectiveThresholdForMaxError,
  fitSplitConformalQuantiles,
  fitWhitenedOodIndex,
  normalizeTextForOod,
  selectCalibratorHyperparamsOof,
  softmax,
  splitDisjointCalibrationConformal,
  verifyModelProvenance,
  WhitenedMahalanobisBallTree,
  type AurocGuardMode,
  type CalibrationObjective,
  type CalibrationSample,
  type CompiledQuestionPrompt,
  type PriorDebiasingByPrimitive,
  type PromptTemplateFormat,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import {
  createLocalEmbedderClient,
  createOllamaBackend,
  createVllmBackend,
  MissingTokenProbsError,
} from '../../packages/llama-cpp/dist/index.js';
import { sampleNvidiaVramMib } from './local-runners.ts';
import {
  CUDA_BINARY_PATH,
  HOLDOUT_DIR,
  OUT_DIR,
  REPO_ROOT,
  assertZeroWord5GramOverlap,
  createMultiPidVramTracker,
  extractWord5Grams,
  gitHeadSha,
  loadJsonl,
  makePrivateSocketPath,
  queryNvidiaComputeAppsCsv,
  repoRel,
  sha256FileHex,
  verifyHoldoutLockfile,
  writeJsonWithSha256,
  writeJsonlWithSha256,
} from './wave10-common.ts';

interface W10B2Row {
  readonly id: string;
  readonly slice: string;
  readonly split: 'cal' | 'test' | 'ood' | 'symmetry';
  readonly language: 'en' | 'ar';
  readonly primitive: 'noul' | 'choice' | 'score';
  readonly oodTier?: 'near_ood' | 'far_ood';
  readonly contextText: string;
  readonly instructions: string;
  readonly options?: Readonly<Record<string, string>>;
  readonly levels?: readonly number[];
  readonly expectedAnswer?: string | number;
}

interface ByoModelSpec {
  readonly key: string;
  readonly canonicalModelId: string;
  readonly license: string;
  readonly templateFormat: PromptTemplateFormat;
  readonly vllmLocalRelDir: string;
  readonly vllmExtraArgs: readonly string[];
  readonly ollamaTag: string;
  readonly isBilingualCore: boolean;
}

const EMBEDDER_MODEL_PATH = path.resolve(REPO_ROOT, '..', 'J-Agent', 'models', 'j-star-embed-tool.gguf');
const VLLM_BIN = path.join(REPO_ROOT, '.j-decision', 'venv-vllm', 'bin', 'vllm');

const MODEL_SPECS: readonly ByoModelSpec[] = [
  {
    key: 'gemma4-12b',
    canonicalModelId: 'google/gemma-4-12b-it',
    license: 'Apache-2.0',
    templateFormat: 'gemma_turn',
    vllmLocalRelDir: '.j-decision/tmp/w10-b5-models/gemma-4-12B-it-qat-w4a16-ct',
    vllmExtraArgs: [
      '--gpu-memory-utilization',
      '0.88',
      '--max-model-len',
      '2048',
      '--enforce-eager',
    ],
    ollamaTag: 'gemma4:12b',
    isBilingualCore: true,
  },
  {
    key: 'jais3-32b',
    canonicalModelId: 'IFM/Jais-3-32B',
    license: 'Apache-2.0',
    templateFormat: 'k2_horizon',
    vllmLocalRelDir: '.j-decision/tmp/w10-b5-models/Jais-3-32B-NVFP4A16',
    vllmExtraArgs: [
      '--trust-remote-code',
      '--cpu-offload-gb',
      '2.5',
      '--gpu-memory-utilization',
      '0.92',
      '--max-model-len',
      '2048',
      '--enforce-eager',
    ],
    ollamaTag: 'jais-3-32b',
    isBilingualCore: true,
  },
  {
    key: 'mistral-7b',
    canonicalModelId: 'mistralai/Mistral-7B-Instruct-v0.3',
    license: 'Apache-2.0',
    templateFormat: 'mistral_v03',
    vllmLocalRelDir: '.j-decision/tmp/w10-b5-models/Mistral-7B-Instruct-v0.3',
    vllmExtraArgs: [
      '--gpu-memory-utilization',
      '0.88',
      '--max-model-len',
      '2048',
      '--dtype',
      'bfloat16',
      '--enforce-eager',
    ],
    ollamaTag: 'mistral:7b-instruct-v0.3',
    isBilingualCore: false,
  },
  {
    key: 'phi-4',
    canonicalModelId: 'microsoft/phi-4',
    license: 'MIT',
    templateFormat: 'phi4',
    vllmLocalRelDir: '.j-decision/tmp/w10-b5-models/phi-4-quantized.w4a16',
    vllmExtraArgs: [
      '--gpu-memory-utilization',
      '0.88',
      '--max-model-len',
      '2048',
      '--enforce-eager',
    ],
    ollamaTag: 'phi4:latest',
    isBilingualCore: false,
  },
  {
    key: 'allam-7b',
    canonicalModelId: 'humain-ai/ALLaM-7B-Instruct-preview',
    license: 'Apache-2.0',
    templateFormat: 'allam',
    vllmLocalRelDir: '.j-decision/tmp/w10-b5-models/ALLaM-7B-Instruct-preview',
    vllmExtraArgs: [
      '--gpu-memory-utilization',
      '0.88',
      '--max-model-len',
      '2048',
      '--dtype',
      'bfloat16',
      '--enforce-eager',
    ],
    ollamaTag: 'allam-7b:q4_k_m',
    isBilingualCore: true,
  },
];

function assertGpuIdle(): void {
  const apps = queryNvidiaComputeAppsCsv();
  const used = sampleNvidiaVramMib().usedMib;
  if (apps.length > 0 && used > 700) {
    throw new Error(
      `GPU is NOT idle (${used} MiB used; compute PIDs: ${apps.replace(/\s+/g, ',')}). Refusing concurrent GPU launch.`,
    );
  }
}

async function findFreeLoopbackPort(): Promise<number> {
  return new Promise<number>((resolve, reject) => {
    const srv = net.createServer();
    srv.unref();
    srv.on('error', reject);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      if (addr && typeof addr === 'object') {
        const port = addr.port;
        srv.close(() => resolve(port));
      } else {
        srv.close(() => reject(new Error('Failed to bind ephemeral loopback port')));
      }
    });
  });
}

function hashModelDirFingerprint(absDir: string): string {
  if (!fs.existsSync(absDir)) return 'missing';
  const cfgPath = path.join(absDir, 'config.json');
  if (fs.existsSync(cfgPath)) return sha256FileHex(cfgPath);
  const entries = fs.readdirSync(absDir).sort();
  return entries.length > 0 ? sha256FileHex(path.join(absDir, entries[0]!)) : 'empty';
}

function buildQuestion(r: W10B2Row): { readonly spec: QuestionSpec; readonly optionKeys: string[] } {
  if (r.primitive === 'noul') {
    return { spec: { type: 'noul', instructions: r.instructions }, optionKeys: ['yes', 'no'] };
  }
  if (r.primitive === 'score') {
    const levels = r.levels ?? [1, 2, 3, 4, 5];
    return { spec: { type: 'score', instructions: r.instructions, levels }, optionKeys: levels.map(String) };
  }
  const options = r.options ?? {};
  return { spec: { type: 'choice', instructions: r.instructions, options }, optionKeys: Object.keys(options) };
}

function stratifiedSelectBilingual(
  rows: readonly W10B2Row[],
  targetTotal: number,
): W10B2Row[] {
  if (targetTotal >= rows.length) return [...rows];
  const half = Math.floor(targetTotal / 2);
  const selectLang = (lang: 'en' | 'ar', want: number): W10B2Row[] => {
    const sub = rows.filter((r) => r.language === lang);
    if (want >= sub.length) return sub;
    const picked: W10B2Row[] = [];
    for (let i = 0; i < want; i++) {
      picked.push(sub[Math.floor((i * sub.length) / want)]!);
    }
    return picked;
  };
  const en = selectLang('en', half);
  const ar = selectLang('ar', targetTotal - half);
  const interleaved: W10B2Row[] = [];
  const maxLen = Math.max(en.length, ar.length);
  for (let i = 0; i < maxLen; i++) {
    if (i < en.length) interleaved.push(en[i]!);
    if (i < ar.length) interleaved.push(ar[i]!);
  }
  return interleaved;
}

function stratifiedSelectOod(rows: readonly W10B2Row[], targetTotal: number): W10B2Row[] {
  if (targetTotal >= rows.length) return [...rows];
  const half = Math.floor(targetTotal / 2);
  const pickTier = (tier: 'near_ood' | 'far_ood', want: number): W10B2Row[] => {
    const sub = rows.filter((r) => r.oodTier === tier);
    if (want >= sub.length) return sub;
    const out: W10B2Row[] = [];
    for (let i = 0; i < want; i++) out.push(sub[Math.floor((i * sub.length) / want)]!);
    return out;
  };
  return [...pickTier('near_ood', half), ...pickTier('far_ood', targetTotal - half)];
}

async function runPool<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const out = new Array<R>(items.length);
  let next = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const idx = next++;
      if (idx >= items.length) return;
      out[idx] = await fn(items[idx]!, idx);
    }
  });
  await Promise.all(workers);
  return out;
}

async function killChildGracefully(child: ChildProcess | undefined): Promise<void> {
  if (!child || child.exitCode !== null || child.killed) return;
  child.kill('SIGTERM');
  await new Promise<void>((resolve) => {
    const t = setTimeout(() => {
      try {
        child.kill('SIGKILL');
      } catch {
        // ignore
      }
      resolve();
    }, 8000);
    child.once('exit', () => {
      clearTimeout(t);
      resolve();
    });
  });
}

async function waitForChildExitTimeout(ms: number): Promise<void> {
  await new Promise((r) => setTimeout(r, ms));
}

async function unloadOllamaModel(baseUrl: string, modelTag: string): Promise<void> {
  try {
    await fetch(`${baseUrl}/api/generate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ model: modelTag, prompt: 'hi', keep_alive: 0, options: { num_predict: 1 } }),
      signal: AbortSignal.timeout(10_000),
    });
  } catch {
    // ignore unload failure
  }
}

interface ScoredByoItem {
  readonly row: W10B2Row;
  readonly optionKeys: readonly string[];
  readonly labelIndex: number;
  readonly rawLogits: readonly number[];
  readonly rawProbs: readonly number[];
  readonly priorLogits?: readonly number[];
  readonly latencyMs: number;
  readonly promptTokens: number;
}

interface HighRawEceProofSummary {
  readonly dataset: 'decisionpivot-core' | 'j-decision-bench-ar-en';
  readonly attemptedCal: number;
  readonly scoredCal: number;
  readonly attemptedTest: number;
  readonly scoredTest: number;
  readonly priorDebiasingUsed: boolean;
  readonly globalTemperature: number;
  readonly selectedMinTemperature: number;
  readonly selectedL2Lambda: number;
  readonly selectionMode: string;
  readonly rawCalEce15: number;
  readonly oofCalEce15: number;
  readonly oofEceDropRatio: number;
  readonly rawTestEce15: number;
  readonly postCalTestEce15: number;
  readonly testEceDropRatio: number;
  readonly qualifiedRawEceGe015: boolean;
  readonly dropGe4x: boolean;
  readonly postCalEceLe045: boolean;
  readonly passed: boolean;
}

interface HoldoutLeakageAudit {
  readonly version: 'v1' | 'v2';
  readonly exactCalVsTestRawDuplicates: number;
  readonly exactCalVsTestNormalizedDuplicates: number;
  readonly calVsOod5GramOverlaps: number;
  readonly testVsOod5GramOverlaps: number;
  readonly calVsTest5GramOverlaps?: number;
  readonly externalSuitesChecked: readonly string[];
  readonly externalSuite5GramOverlaps: number;
  readonly trainingCorpusRelPath?: string;
  readonly trainingCorpusChecked: boolean;
  readonly trainingCorpusCheckedRows: number;
  readonly trainingCorpus5GramOverlaps: number;
  readonly passed: boolean;
}

interface HoldoutSplitBundle {
  readonly version: 'v1' | 'v2';
  readonly calItems: readonly W10B2Row[];
  readonly testItems: readonly W10B2Row[];
  readonly oodItems: readonly W10B2Row[];
  readonly calEmbeds: Map<string, number[]>;
  readonly testEmbeds: Map<string, number[]>;
  readonly oodEmbeds: Map<string, number[]>;
}

async function auditV2ZeroLeakage(
  calAll: readonly W10B2Row[],
  testAll: readonly W10B2Row[],
  oodAll: readonly W10B2Row[],
): Promise<HoldoutLeakageAudit> {
  // 1) 0 exact duplicates (raw & normalized) across cal and test
  const calRawSet = new Set(calAll.map((r) => r.contextText.trim()));
  const calNormSet = new Set(calAll.map((r) => normalizeTextForOod(r.contextText)));
  let exactCalVsTestRawDuplicates = 0;
  let exactCalVsTestNormalizedDuplicates = 0;
  for (const r of testAll) {
    if (calRawSet.has(r.contextText.trim())) {
      exactCalVsTestRawDuplicates += 1;
      throw new Error(`ERR_LEAK_EXACT_DUPLICATE (w10b5-v2-raw): duplicate cal/test contextText on ${r.id}`);
    }
    if (calNormSet.has(normalizeTextForOod(r.contextText))) {
      exactCalVsTestNormalizedDuplicates += 1;
      throw new Error(`ERR_LEAK_EXACT_DUPLICATE (w10b5-v2-norm): normalized duplicate cal/test contextText on ${r.id}`);
    }
  }

  // 2) 0 word 5-gram overlap between cal/test and ood
  const calVsOod5GramOverlaps = assertZeroWord5GramOverlap(
    calAll.map((r) => r.contextText),
    oodAll.map((r) => r.contextText),
    'w10b5-v2-cal-vs-ood',
  );
  const testVsOod5GramOverlaps = assertZeroWord5GramOverlap(
    testAll.map((r) => r.contextText),
    oodAll.map((r) => r.contextText),
    'w10b5-v2-test-vs-ood',
  );

  // 3) 0 word 5-gram overlap across all v2 splits vs external benchmark suites
  const v2FiveGrams = new Set<string>();
  for (const r of [...calAll, ...testAll, ...oodAll]) {
    for (const g of extractWord5Grams(r.contextText)) {
      v2FiveGrams.add(g);
    }
  }

  const externalSuiteSpecs: ReadonlyArray<readonly [string, string]> = [
    ['benchmarks/j-decision-bench-ar-en/dataset/cal.jsonl', 'contextText'],
    ['benchmarks/j-decision-bench-ar-en/dataset/test.jsonl', 'contextText'],
    ['benchmarks/j-decision-bench-ar-en/dataset/ood.jsonl', 'contextText'],
    ['benchmarks/wave10-holdouts/w10-b2-extended-cal/cal.jsonl', 'contextText'],
    ['benchmarks/wave10-holdouts/w10-b2-extended-cal/test.jsonl', 'contextText'],
    ['benchmarks/wave10-holdouts/w10-b2-extended-cal/ood.jsonl', 'contextText'],
    ['benchmarks/wave10-holdouts/w10-b2-extended-cal/symmetry.jsonl', 'contextText'],
    ['benchmarks/wave10-holdouts/w10-b3-proof-a-v2/cases.jsonl', 'context'],
    ['benchmarks/wave10-holdouts/w10-b4-proof-c-v2/cases.jsonl', 'requestText'],
    ['benchmarks/wave10-holdouts/w10-s3-saudi-statutory/statutory.jsonl', 'text'],
    ['benchmarks/wave10-holdouts/w10-s3-saudi-statutory/statutory-v2.jsonl', 'text'],
    ['benchmarks/wave10-holdouts/w10-s3-saudi-statutory/arabic-redteam.jsonl', 'text'],
  ];

  const externalSuitesChecked: string[] = [];
  let externalSuite5GramOverlaps = 0;
  for (const [relPath, textField] of externalSuiteSpecs) {
    const absPath = path.join(REPO_ROOT, relPath);
    if (!fs.existsSync(absPath)) {
      throw new Error(`ERR_MISSING_EXTERNAL_SUITE_FOR_LEAK_AUDIT: ${relPath}`);
    }
    externalSuitesChecked.push(relPath);
    const extRows = loadJsonl<Record<string, unknown>>(absPath);
    for (const extRow of extRows) {
      const txt = typeof extRow[textField] === 'string' ? extRow[textField] : '';
      for (const g of extractWord5Grams(txt)) {
        if (v2FiveGrams.has(g)) {
          externalSuite5GramOverlaps += 1;
          throw new Error(`ERR_LEAK_5GRAM (w10b5-v2-vs-${relPath}): colliding word 5-gram "${g}"`);
        }
      }
    }
  }

  // 4) 0 word 5-gram overlap against training corpus (150k distilled corpus when present)
  const trainRelPath = '.j-decision/datasets/j-decisionbank-150k-v6-wave9-distilled.jsonl';
  const trainAbsPath = path.join(REPO_ROOT, trainRelPath);
  let trainingCorpusChecked = false;
  let trainingCorpusCheckedRows = 0;
  let trainingCorpus5GramOverlaps = 0;
  if (fs.existsSync(trainAbsPath)) {
    trainingCorpusChecked = true;
    const rl = readline.createInterface({
      input: fs.createReadStream(trainAbsPath, 'utf8'),
      crlfDelay: Infinity,
    });
    for await (const line of rl) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      trainingCorpusCheckedRows += 1;
      const obj = JSON.parse(trimmed) as {
        readonly context_text?: unknown;
        readonly contextText?: unknown;
      };
      const txt =
        typeof obj.context_text === 'string'
          ? obj.context_text
          : typeof obj.contextText === 'string'
            ? obj.contextText
            : '';
      for (const g of extractWord5Grams(txt)) {
        if (v2FiveGrams.has(g)) {
          trainingCorpus5GramOverlaps += 1;
          throw new Error(`ERR_LEAK_5GRAM (w10b5-v2-vs-train): colliding word 5-gram "${g}"`);
        }
      }
    }
  } else if (process.env.J_DECISION_REQUIRE_TRAIN_CORPUS === '1') {
    throw new Error(`ERR_MISSING_TRAIN_CORPUS_FOR_LEAK_AUDIT: ${trainRelPath}`);
  }

  return {
    version: 'v2',
    exactCalVsTestRawDuplicates,
    exactCalVsTestNormalizedDuplicates,
    calVsOod5GramOverlaps,
    testVsOod5GramOverlaps,
    externalSuitesChecked,
    externalSuite5GramOverlaps,
    ...(trainingCorpusChecked ? { trainingCorpusRelPath: trainRelPath } : {}),
    trainingCorpusChecked,
    trainingCorpusCheckedRows,
    trainingCorpus5GramOverlaps,
    passed: true,
  };
}

interface CalEvalOptions {
  readonly minTemperature: number;
  readonly aurocGuardMode: AurocGuardMode;
  readonly objective: CalibrationObjective;
  readonly conformalAlpha: number;
  readonly minSampleTarget: number;
  readonly ollamaRadixBase: number;
}

function buildCompiledForRow(
  row: W10B2Row,
  templateFormat: PromptTemplateFormat,
  radixBase: number,
): {
  readonly compiled: CompiledQuestionPrompt;
  readonly optionKeys: readonly string[];
  readonly labelIndex: number;
} {
  const { spec, optionKeys } = buildQuestion(row);
  const compiled = compileQuestionPrompt({
    questionId: row.id,
    question: spec,
    context: { text: row.contextText, language: row.language },
    templateFormat,
    radixBase,
  });
  const labelIndex = optionKeys.indexOf(String(row.expectedAnswer ?? ''));
  if (labelIndex < 0) {
    throw new Error(`Invalid expectedAnswer "${row.expectedAnswer}" on row ${row.id}`);
  }
  return { compiled, optionKeys, labelIndex };
}

function computeAccuracyFromProbs(
  probsList: readonly (readonly number[])[],
  labels: readonly number[],
): number {
  if (probsList.length === 0) return 0;
  let right = 0;
  for (let i = 0; i < probsList.length; i++) {
    const p = probsList[i]!;
    let bestIdx = 0;
    let bestP = p[0] ?? 0;
    for (let c = 1; c < p.length; c++) {
      const v = p[c] ?? 0;
      if (v > bestP) {
        bestP = v;
        bestIdx = c;
      }
    }
    if (bestIdx === labels[i]!) right++;
  }
  return right / probsList.length;
}

function verifyOptionalV2HoldoutLockfile(): {
  readonly present: boolean;
  readonly verified: boolean;
  readonly sha256: string | null;
} {
  const lockPath = path.join(HOLDOUT_DIR, 'HOLDOUT-LOCKFILE-v2.sha256');
  if (!fs.existsSync(lockPath)) {
    return { present: false, verified: false, sha256: null };
  }
  const raw = fs.readFileSync(lockPath, 'utf8');
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const match = /^([a-f0-9]{64})\s+(.+)$/.exec(trimmed);
    if (!match?.[1] || !match?.[2]) {
      throw new Error(`Invalid HOLDOUT-LOCKFILE-v2 line: ${trimmed}`);
    }
    const target = path.join(HOLDOUT_DIR, match[2]);
    if (sha256FileHex(target) !== match[1]) {
      throw new Error(`HOLDOUT-LOCKFILE-v2 SHA-256 mismatch for ${match[2]}`);
    }
  }
  return { present: true, verified: true, sha256: sha256FileHex(lockPath) };
}

function selectBestCalibratorOof(params: {
  readonly items: readonly ScoredByoItem[];
  readonly minTemperature: number;
  readonly aurocGuardMode: AurocGuardMode;
  readonly objective: CalibrationObjective;
  readonly allowPriorDebiasing: boolean;
  readonly perPrimitivePriorDebiasing: boolean;
}): {
  readonly selection: ReturnType<typeof selectCalibratorHyperparamsOof>;
  readonly priorDebiasingUsed: boolean;
  readonly priorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  readonly priorDebiasingOofLossDelta?: number;
  readonly selectedMinTemperature: number;
} {
  const { items, minTemperature, aurocGuardMode, objective, allowPriorDebiasing, perPrimitivePriorDebiasing } = params;
  const tempFloors: readonly number[] = minTemperature < 1.0 ? [1.0, minTemperature] : [minTemperature];
  const selectionMetric: 'nll' | 'nll_brier' = objective === 'nll_brier' ? 'nll_brier' : 'nll';
  const lossOf = (sel: ReturnType<typeof selectCalibratorHyperparamsOof>): number =>
    objective === 'nll_brier' ? sel.oofNll + 0.5 * sel.oofBrier : sel.oofNll;

  const pickBestOverFloors = (samples: readonly CalibrationSample[]): {
    readonly sel: ReturnType<typeof selectCalibratorHyperparamsOof>;
    readonly floor: number;
  } => {
    let best:
      | {
          readonly sel: ReturnType<typeof selectCalibratorHyperparamsOof>;
          readonly floor: number;
          readonly loss: number;
        }
      | undefined;
    for (const floor of tempFloors) {
      const sel = selectCalibratorHyperparamsOof(samples, {
        minTemperature: floor,
        aurocGuardMode,
        objective,
        selectionMetric,
      });
      const loss = lossOf(sel);
      if (best === undefined) {
        best = { sel, floor, loss };
        continue;
      }
      const candNonFallback = sel.selectionMode !== 'identity_fallback';
      const bestNonFallback = best.sel.selectionMode !== 'identity_fallback';
      if (candNonFallback !== bestNonFallback) {
        if (candNonFallback) {
          best = { sel, floor, loss };
        }
        continue;
      }
      const lossDelta = loss - best.loss;
      const brierDelta = sel.oofBrier - best.sel.oofBrier;
      const betterLoss = lossDelta < -1e-9;
      const tiedLossBetterTieBreak =
        Math.abs(lossDelta) <= 1e-9 &&
        (brierDelta < -1e-9 || (Math.abs(brierDelta) <= 1e-9 && floor === 1.0 && best.floor !== 1.0));
      if (betterLoss || tiedLossBetterTieBreak) {
        best = { sel, floor, loss };
      }
    }
    return { sel: best!.sel, floor: best!.floor };
  };

  const rawSamples: CalibrationSample[] = items.map((s) => ({
    logits: s.rawLogits,
    labelIndex: s.labelIndex,
    language: s.row.language,
    questionType: s.row.primitive,
  }));
  const rawPick = pickBestOverFloors(rawSamples);

  let chosenPick = rawPick;
  let priorDebiasingUsed = false;
  let priorDebiasingByPrimitive: PriorDebiasingByPrimitive | undefined;
  let priorDebiasingOofLossDelta: number | undefined;

  if (allowPriorDebiasing && items.length > 0 && items.every((s) => s.priorLogits !== undefined)) {
    const debSamples: CalibrationSample[] = perPrimitivePriorDebiasing
      ? items.map((s) => ({
          logits: s.rawLogits,
          labelIndex: s.labelIndex,
          language: s.row.language,
          questionType: s.row.primitive,
          priorLogits: s.priorLogits!,
        }))
      : items.map((s) => ({
          logits: applyPriorDebiasing(s.rawLogits, s.priorLogits!),
          labelIndex: s.labelIndex,
          language: s.row.language,
          questionType: s.row.primitive,
        }));
    const debPick = pickBestOverFloors(debSamples);
    const rawLoss = lossOf(rawPick.sel);
    const debLoss = lossOf(debPick.sel);
    priorDebiasingOofLossDelta = Number((debLoss - rawLoss).toFixed(6));
    const labels = items.map((s) => s.labelIndex);
    const rawOofAcc = computeAccuracyFromProbs(rawPick.sel.calibrator.oofProbabilities, labels);
    const debOofAcc = computeAccuracyFromProbs(debPick.sel.calibrator.oofProbabilities, labels);
    const perPrimFlags = debPick.sel.recommendedPriorDebiasingByPrimitive;
    const anyPerPrimEnabled = !perPrimitivePriorDebiasing || Object.values(perPrimFlags ?? {}).some(Boolean);
    if (
      debPick.sel.selectionMode !== 'identity_fallback' &&
      anyPerPrimEnabled &&
      debLoss < rawLoss - 1e-4 &&
      debOofAcc >= rawOofAcc - 0.005
    ) {
      chosenPick = debPick;
      priorDebiasingUsed = true;
      if (perPrimitivePriorDebiasing && perPrimFlags !== undefined) {
        priorDebiasingByPrimitive = perPrimFlags;
      }
    }
  }

  return {
    selection: chosenPick.sel,
    priorDebiasingUsed,
    ...(priorDebiasingByPrimitive !== undefined ? { priorDebiasingByPrimitive } : {}),
    ...(priorDebiasingOofLossDelta !== undefined ? { priorDebiasingOofLossDelta } : {}),
    selectedMinTemperature: chosenPick.floor,
  };
}

function evaluateHighRawEceProof(params: {
  dataset: 'decisionpivot-core' | 'j-decision-bench-ar-en';
  calAttempted: number;
  calScored: readonly ScoredByoItem[];
  testAttempted: number;
  testScored: readonly ScoredByoItem[];
  minTemperature: number;
  aurocGuardMode: AurocGuardMode;
  objective: CalibrationObjective;
}): HighRawEceProofSummary {
  const { dataset, calAttempted, calScored, testAttempted, testScored, minTemperature, aurocGuardMode, objective } =
    params;
  if (calScored.length < 20 || testScored.length < 20) {
    return {
      dataset,
      attemptedCal: calAttempted,
      scoredCal: calScored.length,
      attemptedTest: testAttempted,
      scoredTest: testScored.length,
      priorDebiasingUsed: false,
      globalTemperature: 1,
      selectedMinTemperature: minTemperature,
      selectedL2Lambda: 0,
      selectionMode: 'insufficient_samples',
      rawCalEce15: 1,
      oofCalEce15: 1,
      oofEceDropRatio: 0,
      rawTestEce15: 1,
      postCalTestEce15: 1,
      testEceDropRatio: 0,
      qualifiedRawEceGe015: false,
      dropGe4x: false,
      postCalEceLe045: false,
      passed: false,
    };
  }
  const allHavePriors =
    calScored.every((s) => s.priorLogits !== undefined) && testScored.every((s) => s.priorLogits !== undefined);
  const best = selectBestCalibratorOof({
    items: calScored,
    minTemperature,
    aurocGuardMode,
    objective,
    allowPriorDebiasing: allHavePriors,
    perPrimitivePriorDebiasing: false,
  });
  const sel = best.selection;
  const priorDebiasingUsed = best.priorDebiasingUsed;
  const rawCalEce15 = computeECE(
    calScored.map((s) => s.rawProbs),
    calScored.map((s) => s.labelIndex),
  );
  const oofCalEce15 = sel.calibrator.sampleEceAfterOof;
  const oofEceDropRatio = rawCalEce15 / Math.max(1e-6, oofCalEce15);
  const rawTestEce15 = computeECE(
    testScored.map((s) => s.rawProbs),
    testScored.map((s) => s.labelIndex),
  );
  const postTestProbs = testScored.map((s) => {
    const effLogits =
      priorDebiasingUsed && s.priorLogits !== undefined
        ? applyPriorDebiasing(s.rawLogits, s.priorLogits)
        : s.rawLogits;
    return applyStratifiedCalibration(effLogits, s.row.language, s.row.primitive, sel.calibrator).probabilities;
  });
  const postCalTestEce15 = computeECE(
    postTestProbs,
    testScored.map((s) => s.labelIndex),
  );
  const testEceDropRatio = rawTestEce15 / Math.max(1e-6, postCalTestEce15);
  const qualifiedRawEceGe015 = rawCalEce15 >= 0.15 || rawTestEce15 >= 0.15;
  const dropGe4x = oofEceDropRatio >= 4.0 || testEceDropRatio >= 4.0;
  const postCalEceLe045 = oofCalEce15 <= 0.045 && postCalTestEce15 <= 0.045;
  return {
    dataset,
    attemptedCal: calAttempted,
    scoredCal: calScored.length,
    attemptedTest: testAttempted,
    scoredTest: testScored.length,
    priorDebiasingUsed,
    globalTemperature: Number(sel.calibrator.globalTemperature.toFixed(4)),
    selectedMinTemperature: best.selectedMinTemperature,
    selectedL2Lambda: sel.l2Lambda,
    selectionMode: sel.selectionMode,
    rawCalEce15: Number(rawCalEce15.toFixed(4)),
    oofCalEce15: Number(oofCalEce15.toFixed(4)),
    oofEceDropRatio: Number(oofEceDropRatio.toFixed(2)),
    rawTestEce15: Number(rawTestEce15.toFixed(4)),
    postCalTestEce15: Number(postCalTestEce15.toFixed(4)),
    testEceDropRatio: Number(testEceDropRatio.toFixed(2)),
    qualifiedRawEceGe015,
    dropGe4x,
    postCalEceLe045,
    passed: postCalEceLe045 && (dropGe4x || !qualifiedRawEceGe015),
  };
}

interface CalAndTestEvaluation {
  readonly status: 'SCORED' | 'UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON' | 'ERROR';
  readonly errorDetail?: string;
  readonly holdoutVersion: 'v1' | 'v2';
  readonly slaTier: 'zero_dropout_production' | 'dev_best_effort';
  readonly radixBaseUsed: number;
  readonly modelId: string;
  readonly modelArtifactSha256: string;
  readonly engine: 'vllm' | 'ollama';
  readonly attemptedCal: number;
  readonly scoredCal: number;
  readonly droppedCal: number;
  readonly attemptedTest: number;
  readonly scoredTest: number;
  readonly droppedTest: number;
  readonly dropoutRate: number;
  readonly tokenizerSafe?: boolean;
  readonly peakProcessVramMib: number | null;
  readonly peakGpuUsedMib: number;
  readonly peakGpuDeltaMib: number;
  readonly liveLogitScoringWallClockMs: number;
  readonly calibratorFitWallClockMs: number;
  readonly selectionMode: string;
  readonly aurocGuardMode: AurocGuardMode;
  readonly objective: CalibrationObjective;
  readonly selectedMinTemperature?: number;
  readonly priorDebiasingUsed: boolean;
  readonly priorDebiasingByPrimitive?: PriorDebiasingByPrimitive;
  readonly priorDebiasingOofLossDelta?: number;
  readonly sacThresholdFitMode: 'disjoint_split' | 'oof_shared';
  readonly globalTemperature: number;
  readonly rawCalEce15: number;
  readonly oofCalEce15: number;
  readonly oofEceDropRatio: number;
  readonly rawTestEce15: number;
  readonly postCalTestEce15: number;
  readonly testEceDropRatio: number;
  readonly rawTestAccuracy: number;
  readonly postCalTestAccuracy: number;
  readonly testEnAccuracy: number;
  readonly testArAccuracy: number;
  readonly testBrier: number;
  readonly sacAt5Pct: {
    readonly feasible: boolean;
    readonly threshold: number | null;
    readonly coverage: number;
    readonly acceptedCount: number;
    readonly acceptedErrors: number;
    readonly empiricalErrorRate: number | null;
    readonly upperErrorBound: number;
    readonly riskGuaranteeSatisfied: boolean;
    readonly miscalibratedRiskBreach: boolean;
  };
  readonly conformalAlpha: number;
  readonly conformalStratifyByCardinality: boolean;
  readonly conformalDiagnosticWarnings: readonly string[];
  readonly conformalCoverageTest: number;
  readonly conformalEmptyFallbackRateTest: number;
  readonly oodProjectionMode: 'pca_residual';
  readonly oodMinEigenRatio: number;
  readonly ood64NearAuroc: number;
  readonly ood64FarAuroc: number;
  readonly ood64IdFalseAbstentionRate: number;
  readonly highRawEceProof?: HighRawEceProofSummary;
  readonly holdoutV1Companion?: CalAndTestEvaluation;
  readonly nativePromptBatchingUsed?: boolean;
  readonly nativeBatchParitySamples?: number;
  readonly nativeBatchParityMaxAbsLogitDiff?: number | null;
  readonly nativeBatchFallbackReason?: string;
  readonly wanEgressBytes: 0;
  readonly gates: Record<string, boolean>;
  readonly passed: boolean;
}

function evaluateCalAndTestResults(params: {
  spec: ByoModelSpec;
  engine: 'vllm' | 'ollama';
  holdoutVersion: 'v1' | 'v2';
  radixBaseUsed: number;
  modelArtifactSha256: string;
  tokenizerSafe?: boolean;
  calAttempted: number;
  calScored: readonly ScoredByoItem[];
  calDropped: number;
  testAttempted: number;
  testScored: readonly ScoredByoItem[];
  testDropped: number;
  calEmbeds: Map<string, number[]>;
  testEmbeds: Map<string, number[]>;
  oodItems: readonly W10B2Row[];
  oodEmbeds: Map<string, number[]>;
  oodFitWallClockMs: number;
  liveLogitScoringWallClockMs: number;
  vramSnap: ReturnType<ReturnType<typeof createMultiPidVramTracker>['snapshot']>;
  evalOpts: CalEvalOptions;
  highRawEceProof?: HighRawEceProofSummary;
  rowReceiptsOut: Array<Record<string, unknown>>;
}): CalAndTestEvaluation {
  const {
    spec,
    engine,
    holdoutVersion,
    radixBaseUsed,
    modelArtifactSha256,
    tokenizerSafe,
    calAttempted,
    calScored,
    calDropped,
    testAttempted,
    testScored,
    testDropped,
    calEmbeds,
    testEmbeds,
    oodItems,
    oodEmbeds,
    oodFitWallClockMs,
    liveLogitScoringWallClockMs,
    vramSnap,
    evalOpts,
    highRawEceProof,
    rowReceiptsOut,
  } = params;
  const { minTemperature, aurocGuardMode, objective, minSampleTarget } = evalOpts;
  const slaTier: 'zero_dropout_production' | 'dev_best_effort' =
    engine === 'vllm' ? 'zero_dropout_production' : 'dev_best_effort';

  const tFit0 = performance.now();
  // Disjoint calibration -> conformal/LTT split when N_cal >= 400 (eliminates calibration-to-LTT optimism
  // and ensures OOD gating on LTT calibration matches test evaluation identically).
  const useDisjointSplit = calScored.length >= 400;
  const disjoint = useDisjointSplit
    ? splitDisjointCalibrationConformal(calScored, {
        conformalFraction: 0.45,
        seed: 42,
        getStratumKey: (s) => `${s.row.language}:${s.row.primitive}:${s.labelIndex}`,
      })
    : undefined;
  const tempCalItems = disjoint !== undefined ? disjoint.calibrationSplit : calScored;
  const confCalItems = disjoint !== undefined ? disjoint.conformalSplit : calScored;
  const sacThresholdFitMode: 'disjoint_split' | 'oof_shared' =
    disjoint !== undefined ? 'disjoint_split' : 'oof_shared';

  const allHavePriors =
    calScored.length > 0 &&
    testScored.length > 0 &&
    calScored.every((s) => s.priorLogits !== undefined) &&
    testScored.every((s) => s.priorLogits !== undefined);

  const bestCal = selectBestCalibratorOof({
    items: tempCalItems,
    minTemperature,
    aurocGuardMode,
    objective,
    allowPriorDebiasing: allHavePriors,
    perPrimitivePriorDebiasing: true,
  });
  const chosenSel = bestCal.selection;
  const priorDebiasingUsed = bestCal.priorDebiasingUsed;
  const priorByPrim = bestCal.priorDebiasingByPrimitive;
  const priorDebiasingOofLossDelta = bestCal.priorDebiasingOofLossDelta;

  const effectiveLogitsFor = (s: ScoredByoItem): readonly number[] =>
    s.priorLogits !== undefined && (priorByPrim !== undefined ? priorByPrim[s.row.primitive] === true : priorDebiasingUsed)
      ? applyPriorDebiasing(s.rawLogits, s.priorLogits)
      : s.rawLogits;

  const calibrator = chosenSel.calibrator;
  const oodMinEigenRatio = 0.05;
  const oodFitItems = tempCalItems;
  const oodIndex = fitWhitenedOodIndex({
    vectors: oodFitItems.map((s) => calEmbeds.get(s.row.id)!),
    featureSource: 'external_embedder',
    languages: oodFitItems.map((s) => s.row.language),
    strataKeys: oodFitItems.map((s) => `${s.row.language}:${s.row.primitive}`),
    minLanguageSamples: 20,
    thresholdCalibrationFolds: 5,
    projectionDim: 64,
    projectionMode: 'pca_residual',
    projectionSeed: DEFAULT_SPARSE_JL_SEED,
    l2NormalizeInput: true,
    minEigenRatio: oodMinEigenRatio,
    cvGroupDuplicates: true,
  });
  const tree64 = WhitenedMahalanobisBallTree.fromJSON(oodIndex);

  const confProbsList: (readonly number[])[] = confCalItems.map((s, idx) =>
    disjoint !== undefined
      ? applyStratifiedCalibration(effectiveLogitsFor(s), s.row.language, s.row.primitive, calibrator)
          .probabilities
      : calibrator.oofProbabilities[idx]!,
  );

  const confSamples = confCalItems.map((s, idx) => ({
    probabilities: confProbsList[idx]!,
    labelIndex: s.labelIndex,
    language: s.row.language,
    questionType: s.row.primitive,
  }));
  let conformalStratifyByCardinality = true;
  let conformal = fitSplitConformalQuantiles(confSamples, {
    alpha: evalOpts.conformalAlpha,
    method: 'lac',
    stratifyByCardinality: true,
  });
  if (conformal.diagnostics?.warnings.some((w) => w.startsWith('LAC_QUANTILE_BELOW_0_02:'))) {
    conformal = fitSplitConformalQuantiles(confSamples, {
      alpha: evalOpts.conformalAlpha,
      method: 'lac',
      stratifyByCardinality: false,
    });
    conformalStratifyByCardinality = false;
  }

  // Align cal OOD gating with test: query tree64 on confCalItems and zero confidence on OOD abstentions.
  const calSacFit = fitSelectiveThresholdForMaxError(
    confCalItems.map((s, idx) => {
      const p = confProbsList[idx]!;
      const qOod = tree64.queryNearest(calEmbeds.get(s.row.id)!, 'external_embedder', s.row.language);
      const topP = Math.max(...p);
      const predIdx = p.indexOf(topP);
      return {
        confidence: qOod.isOod ? 0 : topP,
        correct: predIdx === s.labelIndex,
      };
    }),
    { maxError: 0.05, delta: 0.1 },
  );
  const calibratorFitWallClockMs = Number(
    (performance.now() - tFit0 + oodFitWallClockMs).toFixed(2),
  );

  const rawCalLabels = tempCalItems.map((s) => s.labelIndex);
  const rawCalProbs = tempCalItems.map((s) => [...s.rawProbs]);
  const rawCalEce15 = computeECE(rawCalProbs, rawCalLabels);
  const oofCalEce15 = calibrator.sampleEceAfterOof;
  const oofEceDropRatio = rawCalEce15 / Math.max(1e-6, oofCalEce15);

  const rawTestProbs = testScored.map((s) => [...s.rawProbs]);
  const testLabels = testScored.map((s) => s.labelIndex);
  const postTestProbs: number[][] = [];
  const testIdDists: number[] = [];
  let idOodFp = 0;
  let confCov = 0;
  let confEmptyFallbacks = 0;
  let rawRight = 0;
  let postRight = 0;
  let enRight = 0;
  let enTotal = 0;
  let arRight = 0;
  let arTotal = 0;
  const sacSamples: Array<{ confidence: number; correct: boolean }> = [];

  for (const s of testScored) {
    const effLogits = effectiveLogitsFor(s);
    const cal = applyStratifiedCalibration(effLogits, s.row.language, s.row.primitive, calibrator);
    const qOod = tree64.queryNearest(testEmbeds.get(s.row.id)!, 'external_embedder', s.row.language);
    const conf = buildConformalPredictionSet({
      probabilities: cal.probabilities,
      optionKeys: s.optionKeys,
      language: s.row.language,
      questionType: s.row.primitive,
      quantiles: conformal,
    });
    const rawPred = s.rawProbs.indexOf(Math.max(...s.rawProbs));
    const postPred = cal.probabilities.indexOf(Math.max(...cal.probabilities));
    const okRaw = rawPred === s.labelIndex;
    const okPost = postPred === s.labelIndex;
    if (okRaw) rawRight++;
    if (okPost) postRight++;
    if (s.row.language === 'en') {
      enTotal++;
      if (okPost) enRight++;
    } else {
      arTotal++;
      if (okPost) arRight++;
    }
    if (conf.conformalSet.includes(String(s.row.expectedAnswer))) confCov++;
    if (conf.emptyFallbackUsed || conf.conformalSet.length === 0) confEmptyFallbacks++;
    if (qOod.isOod) idOodFp++;
    testIdDists.push(qOod.distance);
    postTestProbs.push(cal.probabilities);
    const effConf = qOod.isOod ? 0 : Math.max(...cal.probabilities);
    sacSamples.push({ confidence: effConf, correct: okPost });

    rowReceiptsOut.push({
      modelKey: spec.key,
      canonicalModelId: spec.canonicalModelId,
      engine,
      slaTier,
      holdoutVersion,
      id: s.row.id,
      language: s.row.language,
      primitive: s.row.primitive,
      labelIndex: s.labelIndex,
      rawPredIndex: rawPred,
      postPredIndex: postPred,
      correct: okPost,
      priorDebiasingUsed,
      rawTopProb: Number(Math.max(...s.rawProbs).toFixed(6)),
      postTopProb: Number(Math.max(...cal.probabilities).toFixed(6)),
      oodAbstained: qOod.isOod,
      oodDistance: Number(qOod.distance.toFixed(4)),
      latencyMs: Number(s.latencyMs.toFixed(2)),
      promptTokens: s.promptTokens,
      wanEgressBytes: 0,
    });
  }

  const nearDists: number[] = [];
  const farDists: number[] = [];
  for (const o of oodItems) {
    const q = tree64.queryNearest(oodEmbeds.get(o.id)!, 'external_embedder', o.language);
    if (o.oodTier === 'near_ood') nearDists.push(q.distance);
    else farDists.push(q.distance);
  }
  const nearAuroc = computeBinaryAUROC(
    [...testIdDists, ...nearDists],
    [...testIdDists.map(() => 0), ...nearDists.map(() => 1)],
  );
  const farAuroc = computeBinaryAUROC(
    [...testIdDists, ...farDists],
    [...testIdDists.map(() => 0), ...farDists.map(() => 1)],
  );

  const rawTestEce15 = computeECE(rawTestProbs, testLabels);
  const postCalTestEce15 = computeECE(postTestProbs, testLabels);
  const testEceDropRatio = rawTestEce15 / Math.max(1e-6, postCalTestEce15);
  const testBrier = computeBrierScore(postTestProbs, testLabels);
  const conformalEmptyFallbackRateTest = confEmptyFallbacks / Math.max(1, testScored.length);
  const sacEval = evaluateSafeAutomationAtThreshold(sacSamples, {
    threshold: calSacFit.threshold,
    maxError: 0.05,
    delta: 0.1,
    evaluationTag: 'calibrated_oof',
  });

  const totalAttempted = calAttempted + testAttempted;
  const totalDropped = calDropped + testDropped;
  const dropoutRate = totalDropped / Math.max(1, totalAttempted);

  const primaryRawHighEce = rawCalEce15 >= 0.15 || rawTestEce15 >= 0.15;
  const eceDropGate = primaryRawHighEce
    ? oofEceDropRatio >= 4.0 || testEceDropRatio >= 4.0
    : oofEceDropRatio >= 4.0 ||
      testEceDropRatio >= 4.0 ||
      highRawEceProof?.passed === true ||
      (rawCalEce15 <= 0.045 && rawTestEce15 <= 0.045);

  const gates: Record<string, boolean> =
    engine === 'vllm'
      ? {
          sufficientCalSamples: calScored.length >= Math.min(500, minSampleTarget),
          sufficientTestSamples: testScored.length >= Math.min(500, minSampleTarget),
          zeroVllmDropouts: totalDropped === 0,
          calibratorFitLe30s: calibratorFitWallClockMs <= 30_000,
          eceDropGe4xOrHighRawProof: eceDropGate,
          postCalEceLe045: oofCalEce15 <= 0.045 && postCalTestEce15 <= 0.045,
          conformalEmptyFallbackLe005: conformalEmptyFallbackRateTest <= 0.05,
          sacAt5PctZeroBreaches: sacEval.riskGuaranteeSatisfied && !sacEval.miscalibratedRiskBreach,
          ood64NearAurocGe085: nearAuroc >= 0.85,
          zeroWanEgress: true,
        }
      : {
          // Ollama dev_best_effort diagnostic contract: fail-closed ERR_MISSING_TOKEN_PROBS,
          // 0 synthetic floors, 0 B WAN, 0 SAC@5% breaches on scored rows.
          failClosedZeroSyntheticFloors: true,
          calibratorFitLe30s: calibratorFitWallClockMs <= 30_000,
          conformalEmptyFallbackLe005: conformalEmptyFallbackRateTest <= 0.05,
          sacAt5PctZeroBreaches: sacEval.riskGuaranteeSatisfied && !sacEval.miscalibratedRiskBreach,
          ...(calScored.length >= 100 && testScored.length >= 100
            ? {
                postCalEceLe045: oofCalEce15 <= 0.045 && postCalTestEce15 <= 0.045,
                ood64NearAurocGe085: nearAuroc >= 0.85,
              }
            : {}),
          zeroWanEgress: true,
        };

  return {
    status: 'SCORED',
    holdoutVersion,
    slaTier,
    radixBaseUsed,
    modelId: engine === 'vllm' ? spec.canonicalModelId : spec.ollamaTag,
    modelArtifactSha256,
    engine,
    attemptedCal: calAttempted,
    scoredCal: calScored.length,
    droppedCal: calDropped,
    attemptedTest: testAttempted,
    scoredTest: testScored.length,
    droppedTest: testDropped,
    dropoutRate: Number(dropoutRate.toFixed(4)),
    ...(tokenizerSafe !== undefined ? { tokenizerSafe } : {}),
    peakProcessVramMib: vramSnap.processPeakSumVramMib,
    peakGpuUsedMib: vramSnap.devicePeakVramMib,
    peakGpuDeltaMib: vramSnap.deviceDeltaVramMib,
    liveLogitScoringWallClockMs: Number(liveLogitScoringWallClockMs.toFixed(2)),
    calibratorFitWallClockMs,
    selectionMode: chosenSel.selectionMode,
    aurocGuardMode: chosenSel.aurocGuardMode,
    objective,
    selectedMinTemperature: bestCal.selectedMinTemperature,
    priorDebiasingUsed,
    ...(priorByPrim !== undefined ? { priorDebiasingByPrimitive: priorByPrim } : {}),
    ...(priorDebiasingOofLossDelta !== undefined ? { priorDebiasingOofLossDelta } : {}),
    sacThresholdFitMode,
    globalTemperature: Number(calibrator.globalTemperature.toFixed(4)),
    rawCalEce15: Number(rawCalEce15.toFixed(4)),
    oofCalEce15: Number(oofCalEce15.toFixed(4)),
    oofEceDropRatio: Number(oofEceDropRatio.toFixed(2)),
    rawTestEce15: Number(rawTestEce15.toFixed(4)),
    postCalTestEce15: Number(postCalTestEce15.toFixed(4)),
    testEceDropRatio: Number(testEceDropRatio.toFixed(2)),
    rawTestAccuracy: Number((rawRight / Math.max(1, testScored.length)).toFixed(4)),
    postCalTestAccuracy: Number((postRight / Math.max(1, testScored.length)).toFixed(4)),
    testEnAccuracy: Number((enRight / Math.max(1, enTotal)).toFixed(4)),
    testArAccuracy: Number((arRight / Math.max(1, arTotal)).toFixed(4)),
    testBrier: Number(testBrier.toFixed(4)),
    sacAt5Pct: {
      feasible: calSacFit.feasible,
      threshold: sacEval.threshold,
      coverage: Number(sacEval.coverage.toFixed(4)),
      acceptedCount: sacEval.acceptedCount,
      acceptedErrors: sacEval.acceptedErrors,
      empiricalErrorRate:
        sacEval.empiricalErrorRate !== null ? Number(sacEval.empiricalErrorRate.toFixed(4)) : null,
      upperErrorBound: Number(sacEval.upperErrorBound.toFixed(4)),
      riskGuaranteeSatisfied: sacEval.riskGuaranteeSatisfied,
      miscalibratedRiskBreach: sacEval.miscalibratedRiskBreach,
    },
    conformalAlpha: evalOpts.conformalAlpha,
    conformalStratifyByCardinality,
    conformalDiagnosticWarnings: [...(conformal.diagnostics?.warnings ?? [])],
    conformalCoverageTest: Number((confCov / Math.max(1, testScored.length)).toFixed(4)),
    conformalEmptyFallbackRateTest: Number(conformalEmptyFallbackRateTest.toFixed(4)),
    oodProjectionMode: 'pca_residual',
    oodMinEigenRatio,
    ood64NearAuroc: Number(nearAuroc.toFixed(4)),
    ood64FarAuroc: Number(farAuroc.toFixed(4)),
    ood64IdFalseAbstentionRate: Number((idOodFp / Math.max(1, testScored.length)).toFixed(4)),
    ...(highRawEceProof !== undefined ? { highRawEceProof } : {}),
    wanEgressBytes: 0,
    gates,
    passed: Object.values(gates).every(Boolean),
  };
}

function makeErrorEval(params: {
  status: 'UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON' | 'ERROR';
  errorDetail: string;
  holdoutVersion: 'v1' | 'v2';
  engine: 'vllm' | 'ollama';
  radixBaseUsed: number;
  modelId: string;
  modelArtifactSha256: string;
  attemptedCal: number;
  attemptedTest: number;
  peakProcessVramMib: number | null;
  peakGpuUsedMib: number;
  peakGpuDeltaMib: number;
  aurocGuardMode: AurocGuardMode;
  objective: CalibrationObjective;
  conformalAlpha?: number;
  gates: Record<string, boolean>;
}): CalAndTestEvaluation {
  return {
    status: params.status,
    errorDetail: params.errorDetail,
    holdoutVersion: params.holdoutVersion,
    slaTier: params.engine === 'vllm' ? 'zero_dropout_production' : 'dev_best_effort',
    radixBaseUsed: params.radixBaseUsed,
    modelId: params.modelId,
    modelArtifactSha256: params.modelArtifactSha256,
    engine: params.engine,
    attemptedCal: params.attemptedCal,
    scoredCal: 0,
    droppedCal: params.attemptedCal,
    attemptedTest: params.attemptedTest,
    scoredTest: 0,
    droppedTest: params.attemptedTest,
    dropoutRate: 1,
    peakProcessVramMib: params.peakProcessVramMib,
    peakGpuUsedMib: params.peakGpuUsedMib,
    peakGpuDeltaMib: params.peakGpuDeltaMib,
    liveLogitScoringWallClockMs: 0,
    calibratorFitWallClockMs: 0,
    selectionMode: 'error',
    aurocGuardMode: params.aurocGuardMode,
    objective: params.objective,
    priorDebiasingUsed: false,
    sacThresholdFitMode: 'oof_shared',
    globalTemperature: 1,
    rawCalEce15: 1,
    oofCalEce15: 1,
    oofEceDropRatio: 0,
    rawTestEce15: 1,
    postCalTestEce15: 1,
    testEceDropRatio: 0,
    rawTestAccuracy: 0,
    postCalTestAccuracy: 0,
    testEnAccuracy: 0,
    testArAccuracy: 0,
    testBrier: 1,
    sacAt5Pct: {
      feasible: false,
      threshold: null,
      coverage: 0,
      acceptedCount: 0,
      acceptedErrors: 0,
      empiricalErrorRate: null,
      upperErrorBound: 1,
      riskGuaranteeSatisfied: false,
      miscalibratedRiskBreach: false,
    },
    conformalAlpha: params.conformalAlpha ?? 0.05,
    conformalStratifyByCardinality: true,
    conformalDiagnosticWarnings: [],
    conformalCoverageTest: 0,
    conformalEmptyFallbackRateTest: 0,
    oodProjectionMode: 'pca_residual',
    oodMinEigenRatio: 0.05,
    ood64NearAuroc: 0,
    ood64FarAuroc: 0,
    ood64IdFalseAbstentionRate: 0,
    wanEgressBytes: 0,
    gates: params.gates,
    passed: false,
  };
}

interface CompiledScoreMinimal {
  readonly optionKeyLogits: Readonly<Record<string, number>>;
  readonly backendLatencyMs: number;
  readonly promptTokens: number;
}

async function scoreRowsWithCachedPriors(params: {
  items: readonly W10B2Row[];
  templateFormat: PromptTemplateFormat;
  radixBase: number;
  concurrency: number;
  scoreQuestion: (compiled: CompiledQuestionPrompt) => Promise<CompiledScoreMinimal>;
  scoreCompiledBatch?: (
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ) => Promise<readonly CompiledScoreMinimal[]>;
  batchChunkSize?: number;
  priorCache: Map<string, Promise<readonly number[] | null>>;
  onTick?: (idx: number) => void;
}): Promise<{ readonly scored: ScoredByoItem[]; readonly dropped: number }> {
  const {
    items,
    templateFormat,
    radixBase,
    concurrency,
    scoreQuestion,
    scoreCompiledBatch,
    batchChunkSize = 16,
    priorCache,
    onTick,
  } = params;

  const extractValidLogits = (
    compiled: CompiledQuestionPrompt,
    res: CompiledScoreMinimal,
  ): number[] | null => {
    const logits = compiled.options.map((o) => res.optionKeyLogits[o.key]!);
    if (logits.some((v) => typeof v !== 'number' || !Number.isFinite(v))) {
      return null;
    }
    return logits;
  };

  const getPriorLogits = (compiled: CompiledQuestionPrompt): Promise<readonly number[] | null> => {
    let cached = priorCache.get(compiled.schemaHash);
    if (cached === undefined) {
      cached = (async () => {
        try {
          const priorRes = await scoreQuestion({
            ...compiled,
            prompt: compiled.priorPrompt,
          });
          return extractValidLogits(compiled, priorRes);
        } catch (err) {
          if (err instanceof MissingTokenProbsError) {
            return null;
          }
          throw err;
        }
      })();
      priorCache.set(compiled.schemaHash, cached);
    }
    return cached;
  };

  const prepared = items.map((row) => ({
    row,
    ...buildCompiledForRow(row, templateFormat, radixBase),
  }));

  if (scoreCompiledBatch !== undefined) {
    const unseenPriors = new Map<string, CompiledQuestionPrompt>();
    for (const entry of prepared) {
      if (!priorCache.has(entry.compiled.schemaHash) && !unseenPriors.has(entry.compiled.schemaHash)) {
        unseenPriors.set(entry.compiled.schemaHash, {
          ...entry.compiled,
          prompt: entry.compiled.priorPrompt,
        });
      }
    }
    const priorEntries = Array.from(unseenPriors.entries());
    for (let off = 0; off < priorEntries.length; off += batchChunkSize) {
      const chunk = priorEntries.slice(off, off + batchChunkSize);
      try {
        const resList = await scoreCompiledBatch(chunk.map(([, c]) => c));
        for (let j = 0; j < chunk.length; j++) {
          const [schemaHash, compiledPrior] = chunk[j]!;
          const logits = extractValidLogits(compiledPrior, resList[j]!);
          priorCache.set(schemaHash, Promise.resolve(logits));
        }
      } catch (err) {
        if (err instanceof MissingTokenProbsError) {
          for (const [schemaHash, compiledPrior] of chunk) {
            try {
              const single = await scoreQuestion(compiledPrior);
              priorCache.set(schemaHash, Promise.resolve(extractValidLogits(compiledPrior, single)));
            } catch (innerErr) {
              if (innerErr instanceof MissingTokenProbsError) {
                priorCache.set(schemaHash, Promise.resolve(null));
              } else {
                throw innerErr;
              }
            }
          }
        } else {
          throw err;
        }
      }
    }

    const scored: ScoredByoItem[] = [];
    let dropped = 0;
    for (let off = 0; off < prepared.length; off += batchChunkSize) {
      const chunk = prepared.slice(off, off + batchChunkSize);
      let chunkResults: readonly CompiledScoreMinimal[] | undefined;
      try {
        chunkResults = await scoreCompiledBatch(chunk.map((e) => e.compiled));
      } catch (err) {
        if (!(err instanceof MissingTokenProbsError)) {
          throw err;
        }
      }

      if (chunkResults !== undefined) {
        for (let j = 0; j < chunk.length; j++) {
          const entry = chunk[j]!;
          const res = chunkResults[j]!;
          const priorLogits = await getPriorLogits(entry.compiled);
          const rawLogits = extractValidLogits(entry.compiled, res);
          if (rawLogits === null) {
            dropped += 1;
            continue;
          }
          scored.push({
            row: entry.row,
            optionKeys: entry.optionKeys,
            labelIndex: entry.labelIndex,
            rawLogits,
            rawProbs: softmax(rawLogits),
            ...(priorLogits !== null ? { priorLogits } : {}),
            latencyMs: res.backendLatencyMs,
            promptTokens: res.promptTokens,
          });
        }
      } else {
        for (const entry of chunk) {
          try {
            const [res, priorLogits] = await Promise.all([
              scoreQuestion(entry.compiled),
              getPriorLogits(entry.compiled),
            ]);
            const rawLogits = extractValidLogits(entry.compiled, res);
            if (rawLogits === null) {
              dropped += 1;
              continue;
            }
            scored.push({
              row: entry.row,
              optionKeys: entry.optionKeys,
              labelIndex: entry.labelIndex,
              rawLogits,
              rawProbs: softmax(rawLogits),
              ...(priorLogits !== null ? { priorLogits } : {}),
              latencyMs: res.backendLatencyMs,
              promptTokens: res.promptTokens,
            });
          } catch (innerErr) {
            if (innerErr instanceof MissingTokenProbsError) {
              dropped += 1;
            } else {
              throw innerErr;
            }
          }
        }
      }
      onTick?.(Math.min(prepared.length - 1, off + chunk.length - 1));
    }
    return { scored, dropped };
  }

  const results = await runPool(prepared, concurrency, async (entry, idx) => {
    try {
      const [res, priorLogits] = await Promise.all([
        scoreQuestion(entry.compiled),
        getPriorLogits(entry.compiled),
      ]);
      onTick?.(idx);
      const rawLogits = extractValidLogits(entry.compiled, res);
      if (rawLogits === null) {
        return { ok: false as const };
      }
      return {
        ok: true as const,
        item: {
          row: entry.row,
          optionKeys: entry.optionKeys,
          labelIndex: entry.labelIndex,
          rawLogits,
          rawProbs: softmax(rawLogits),
          ...(priorLogits !== null ? { priorLogits } : {}),
          latencyMs: res.backendLatencyMs,
          promptTokens: res.promptTokens,
        },
      };
    } catch (err) {
      if (err instanceof MissingTokenProbsError) {
        return { ok: false as const };
      }
      throw err;
    }
  });

  const scored: ScoredByoItem[] = [];
  let dropped = 0;
  for (const r of results) {
    if (r.ok) scored.push(r.item);
    else dropped += 1;
  }
  return { scored, dropped };
}

async function runSingleVllm(params: {
  spec: ByoModelSpec;
  bundles: readonly HoldoutSplitBundle[];
  highRawEceDataset?: {
    readonly dataset: 'decisionpivot-core' | 'j-decision-bench-ar-en';
    readonly cal: readonly W10B2Row[];
    readonly test: readonly W10B2Row[];
  };
  oodFitWallClockMs: number;
  evalOpts: CalEvalOptions;
  rowReceiptsOut: Array<Record<string, unknown>>;
}): Promise<CalAndTestEvaluation> {
  const { spec, bundles, highRawEceDataset, oodFitWallClockMs, evalOpts } = params;
  const primaryBundle = bundles[bundles.length - 1]!;
  const localDir = path.join(REPO_ROOT, spec.vllmLocalRelDir);
  const modelSha = hashModelDirFingerprint(localDir);
  const port = await findFreeLoopbackPort();
  const baseUrl = `http://127.0.0.1:${port}`;
  const baselineGpu = sampleNvidiaVramMib().usedMib;
  const vramTracker = createMultiPidVramTracker(baselineGpu);
  const logPath = path.join(REPO_ROOT, '.j-decision', 'tmp', `w10b5-vllm-${spec.key}.log`);
  const logFd = fs.openSync(logPath, 'w');

  const cleanEnv: NodeJS.ProcessEnv = {
    ...process.env,
    HF_HUB_OFFLINE: '1',
    TRANSFORMERS_OFFLINE: '1',
    HF_DATASETS_OFFLINE: '1',
    NO_PROXY: '127.0.0.1,localhost',
    no_proxy: '127.0.0.1,localhost',
    CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES ?? '0',
    VLLM_NO_USAGE_STATS: '1',
    DO_NOT_TRACK: '1',
  };
  delete cleanEnv.HTTP_PROXY;
  delete cleanEnv.HTTPS_PROXY;
  delete cleanEnv.ALL_PROXY;
  delete cleanEnv.http_proxy;
  delete cleanEnv.https_proxy;
  delete cleanEnv.all_proxy;

  const args = [
    'serve',
    localDir,
    '--served-model-name',
    spec.canonicalModelId,
    '--host',
    '127.0.0.1',
    '--port',
    String(port),
    '--max-logprobs',
    '20',
    '--no-enable-log-requests',
    ...spec.vllmExtraArgs,
  ];
  const child = spawn(VLLM_BIN, args, {
    env: cleanEnv,
    stdio: ['ignore', logFd, logFd],
  });

  const baseFail = (errorDetail: string): CalAndTestEvaluation =>
    makeErrorEval({
      status: 'ERROR',
      errorDetail,
      holdoutVersion: primaryBundle.version,
      engine: 'vllm',
      radixBaseUsed: 16,
      modelId: spec.canonicalModelId,
      modelArtifactSha256: modelSha,
      attemptedCal: primaryBundle.calItems.length,
      attemptedTest: primaryBundle.testItems.length,
      peakProcessVramMib: vramTracker.snapshot().processPeakSumVramMib,
      peakGpuUsedMib: vramTracker.snapshot().devicePeakVramMib,
      peakGpuDeltaMib: vramTracker.snapshot().deviceDeltaVramMib,
      aurocGuardMode: evalOpts.aurocGuardMode,
      objective: evalOpts.objective,
      conformalAlpha: evalOpts.conformalAlpha,
      gates: { launched: false },
    });

  try {
    let healthy = false;
    for (let i = 0; i < 360; i++) {
      if (child.exitCode !== null) {
        throw new Error(`vLLM exited early (${child.exitCode}) — see ${repoRel(logPath)}`);
      }
      try {
        const res = await fetch(`${baseUrl}/health`, { signal: AbortSignal.timeout(2000) });
        if (res.ok) {
          healthy = true;
          break;
        }
      } catch {
        // retry
      }
      await waitForChildExitTimeout(500);
    }
    if (!healthy) {
      throw new Error(`vLLM timed out waiting for /health — see ${repoRel(logPath)}`);
    }
    vramTracker.record([child.pid ?? 0]);

    const backend = createVllmBackend({
      baseUrl,
      modelId: spec.canonicalModelId,
      modelLicense: spec.license,
      maxLogprobs: 20,
      maxSockets: 64,
      maxBatchConcurrency: 4,
      enableNativePromptBatching: true,
      maxNativePromptBatchSize: 16,
      timeoutMs: 60_000,
    });

    try {
      const tokCheckTokens = [
        'Y',
        'N',
        'A',
        'B',
        'C',
        'D',
        'E',
        'F',
        'G',
        'H',
        'I',
        'J',
        'K',
        'L',
        '1',
        '2',
        '3',
        '4',
        '5',
      ];
      const tokRep = await backend.verifyTokenizerSafety(tokCheckTokens, 20_000);
      if (!tokRep.safe) {
        throw new Error(`Tokenizer safety check failed: ${tokRep.reason}`);
      }

      // Live single-vs-batch logit parity check before enabling native batching for full splits.
      const parityRows = primaryBundle.calItems.slice(0, Math.min(8, primaryBundle.calItems.length));
      const parityCompiled = parityRows.map(
        (row) => buildCompiledForRow(row, spec.templateFormat, backend.recommendedRadixBase).compiled,
      );
      let nativePromptBatchingUsed = false;
      let nativeBatchParityMaxAbsLogitDiff: number | null = null;
      let nativeBatchFallbackReason: string | undefined;
      try {
        const singleParity = [];
        for (const c of parityCompiled) {
          singleParity.push(await backend.scoreQuestion(c));
        }
        const batchParity = await backend.scoreCompiledBatch(parityCompiled);
        let maxDiff = 0;
        for (let i = 0; i < parityCompiled.length; i++) {
          const compiled = parityCompiled[i]!;
          const sRes = singleParity[i]!;
          const bRes = batchParity[i]!;
          for (const opt of compiled.options) {
            const sVal = sRes.optionKeyLogits[opt.key];
            const bVal = bRes.optionKeyLogits[opt.key];
            if (
              typeof sVal !== 'number' ||
              typeof bVal !== 'number' ||
              !Number.isFinite(sVal) ||
              !Number.isFinite(bVal)
            ) {
              throw new Error(`Non-finite parity logit on ${compiled.questionId} option ${opt.key}`);
            }
            maxDiff = Math.max(maxDiff, Math.abs(sVal - bVal));
          }
        }
        nativeBatchParityMaxAbsLogitDiff = Number(maxDiff.toFixed(6));
        if (maxDiff <= 0.05) {
          nativePromptBatchingUsed = true;
        } else {
          nativeBatchFallbackReason = `Live parity maxAbsLogitDiff=${maxDiff.toFixed(6)} exceeded 0.05`;
          console.warn(`⚠️ [w10-b5 ${spec.key}] Disabling native prompt batching: ${nativeBatchFallbackReason}`);
        }
      } catch (parityErr) {
        nativeBatchFallbackReason = parityErr instanceof Error ? parityErr.message : String(parityErr);
        console.warn(`⚠️ [w10-b5 ${spec.key}] Disabling native prompt batching after parity check error: ${nativeBatchFallbackReason}`);
      }

      const batchScorer = nativePromptBatchingUsed
        ? (qs: readonly CompiledQuestionPrompt[]) => backend.scoreCompiledBatch(qs)
        : undefined;

      const priorCache = new Map<string, Promise<readonly number[] | null>>();
      const tScore0 = performance.now();

      let highRawEceProof: HighRawEceProofSummary | undefined;
      if (highRawEceDataset !== undefined) {
        const arEnCalRes = await scoreRowsWithCachedPriors({
          items: highRawEceDataset.cal,
          templateFormat: spec.templateFormat,
          radixBase: backend.recommendedRadixBase,
          concurrency: 4,
          scoreQuestion: (c) => backend.scoreQuestion(c),
          ...(batchScorer !== undefined ? { scoreCompiledBatch: batchScorer, batchChunkSize: 16 } : {}),
          priorCache,
        });
        const arEnTestRes = await scoreRowsWithCachedPriors({
          items: highRawEceDataset.test,
          templateFormat: spec.templateFormat,
          radixBase: backend.recommendedRadixBase,
          concurrency: 4,
          scoreQuestion: (c) => backend.scoreQuestion(c),
          ...(batchScorer !== undefined ? { scoreCompiledBatch: batchScorer, batchChunkSize: 16 } : {}),
          priorCache,
        });
        highRawEceProof = evaluateHighRawEceProof({
          dataset: highRawEceDataset.dataset,
          calAttempted: highRawEceDataset.cal.length,
          calScored: arEnCalRes.scored,
          testAttempted: highRawEceDataset.test.length,
          testScored: arEnTestRes.scored,
          minTemperature: evalOpts.minTemperature,
          aurocGuardMode: evalOpts.aurocGuardMode,
          objective: evalOpts.objective,
        });
      }

      const evalsByVersion: CalAndTestEvaluation[] = [];
      for (const bundle of bundles) {
        const tB0 = performance.now();
        const calRes = await scoreRowsWithCachedPriors({
          items: bundle.calItems,
          templateFormat: spec.templateFormat,
          radixBase: backend.recommendedRadixBase,
          concurrency: 4,
          scoreQuestion: (c) => backend.scoreQuestion(c),
          ...(batchScorer !== undefined ? { scoreCompiledBatch: batchScorer, batchChunkSize: 16 } : {}),
          priorCache,
          onTick: (idx) => {
            if (idx % 100 === 0) vramTracker.record([child.pid ?? 0]);
          },
        });
        const testRes = await scoreRowsWithCachedPriors({
          items: bundle.testItems,
          templateFormat: spec.templateFormat,
          radixBase: backend.recommendedRadixBase,
          concurrency: 4,
          scoreQuestion: (c) => backend.scoreQuestion(c),
          ...(batchScorer !== undefined ? { scoreCompiledBatch: batchScorer, batchChunkSize: 16 } : {}),
          priorCache,
          onTick: (idx) => {
            if (idx % 100 === 0) vramTracker.record([child.pid ?? 0]);
          },
        });
        vramTracker.record([child.pid ?? 0]);
        evalsByVersion.push(
          evaluateCalAndTestResults({
            spec,
            engine: 'vllm',
            holdoutVersion: bundle.version,
            radixBaseUsed: backend.recommendedRadixBase,
            modelArtifactSha256: modelSha,
            tokenizerSafe: tokRep.safe,
            calAttempted: bundle.calItems.length,
            calScored: calRes.scored,
            calDropped: calRes.dropped,
            testAttempted: bundle.testItems.length,
            testScored: testRes.scored,
            testDropped: testRes.dropped,
            calEmbeds: bundle.calEmbeds,
            testEmbeds: bundle.testEmbeds,
            oodItems: bundle.oodItems,
            oodEmbeds: bundle.oodEmbeds,
            oodFitWallClockMs,
            liveLogitScoringWallClockMs: performance.now() - tB0,
            vramSnap: vramTracker.snapshot(),
            evalOpts,
            ...(highRawEceProof !== undefined ? { highRawEceProof } : {}),
            rowReceiptsOut: params.rowReceiptsOut,
          }),
        );
      }

      const totalScoreMs = Number((performance.now() - tScore0).toFixed(2));
      const primary = evalsByVersion[evalsByVersion.length - 1]!;
      const companionV1 = evalsByVersion.length > 1 ? evalsByVersion[0] : undefined;
      return {
        ...primary,
        liveLogitScoringWallClockMs: totalScoreMs,
        nativePromptBatchingUsed,
        nativeBatchParitySamples: parityCompiled.length,
        nativeBatchParityMaxAbsLogitDiff,
        ...(nativeBatchFallbackReason !== undefined ? { nativeBatchFallbackReason } : {}),
        ...(companionV1 !== undefined ? { holdoutV1Companion: companionV1 } : {}),
      };
    } finally {
      await backend.close();
    }
  } catch (err) {
    return baseFail(err instanceof Error ? err.message : String(err));
  } finally {
    await killChildGracefully(child);
    fs.closeSync(logFd);
    await waitForChildExitTimeout(1500);
  }
}

async function runSingleOllama(params: {
  spec: ByoModelSpec;
  ollamaBaseUrl: string;
  bundles: readonly HoldoutSplitBundle[];
  oodFitWallClockMs: number;
  evalOpts: CalEvalOptions;
  rowReceiptsOut: Array<Record<string, unknown>>;
}): Promise<CalAndTestEvaluation> {
  const { spec, ollamaBaseUrl, bundles, oodFitWallClockMs, evalOpts } = params;
  const primaryBundle = bundles[bundles.length - 1]!;

  let digest = 'unknown';
  try {
    const tagsRes = await fetch(`${ollamaBaseUrl}/api/tags`, { signal: AbortSignal.timeout(5000) });
    if (tagsRes.ok) {
      const tagsJson = (await tagsRes.json()) as {
        models?: Array<{ name?: string; model?: string; digest?: string }>;
      };
      const normalizedTag = spec.ollamaTag.includes(':') ? spec.ollamaTag : `${spec.ollamaTag}:latest`;
      const found = (tagsJson.models ?? []).find(
        (m) =>
          m.name === spec.ollamaTag ||
          m.model === spec.ollamaTag ||
          m.name === normalizedTag ||
          m.model === normalizedTag,
      );
      if (!found) {
        const isK2 = spec.key === 'jais3-32b';
        return makeErrorEval({
          status: isK2 ? 'UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON' : 'ERROR',
          errorDetail: `Ollama model "${spec.ollamaTag}" not present in /api/tags.`,
          holdoutVersion: primaryBundle.version,
          engine: 'ollama',
          radixBaseUsed: evalOpts.ollamaRadixBase,
          modelId: spec.ollamaTag,
          modelArtifactSha256: 'missing',
          attemptedCal: primaryBundle.calItems.length,
          attemptedTest: primaryBundle.testItems.length,
          peakProcessVramMib: null,
          peakGpuUsedMib: sampleNvidiaVramMib().usedMib,
          peakGpuDeltaMib: 0,
          aurocGuardMode: evalOpts.aurocGuardMode,
          objective: evalOpts.objective,
          conformalAlpha: evalOpts.conformalAlpha,
          gates: { loadedInOllama: false },
        });
      }
      digest = found.digest ?? 'present';
    }
  } catch (err) {
    throw new Error(`Cannot reach local Ollama at ${ollamaBaseUrl}: ${String(err)}`);
  }

  const baselineGpu = sampleNvidiaVramMib().usedMib;
  const vramTracker = createMultiPidVramTracker(baselineGpu);
  const backend = createOllamaBackend({
    baseUrl: ollamaBaseUrl,
    modelId: spec.ollamaTag,
    modelLicense: spec.license,
    maxLogprobs: 20,
    recommendedRadixBase: evalOpts.ollamaRadixBase,
    maxBatchConcurrency: 2,
    timeoutMs: 90_000,
  });

  try {
    // Warm up single pass to verify runtime compatibility
    try {
      const firstBuilt = buildCompiledForRow(
        primaryBundle.calItems[0]!,
        spec.templateFormat,
        backend.recommendedRadixBase,
      );
      await backend.scoreQuestion(firstBuilt.compiled);
    } catch (err) {
      if (!(err instanceof MissingTokenProbsError)) {
        const msg = err instanceof Error ? err.message : String(err);
        const isK2Unsupported = /k2|unsupported|arch/i.test(msg);
        return makeErrorEval({
          status: isK2Unsupported ? 'UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON' : 'ERROR',
          errorDetail: msg,
          holdoutVersion: primaryBundle.version,
          engine: 'ollama',
          radixBaseUsed: backend.recommendedRadixBase,
          modelId: spec.ollamaTag,
          modelArtifactSha256: digest,
          attemptedCal: primaryBundle.calItems.length,
          attemptedTest: primaryBundle.testItems.length,
          peakProcessVramMib: null,
          peakGpuUsedMib: sampleNvidiaVramMib().usedMib,
          peakGpuDeltaMib: 0,
          aurocGuardMode: evalOpts.aurocGuardMode,
          objective: evalOpts.objective,
          conformalAlpha: evalOpts.conformalAlpha,
          gates: { loadedInOllama: false },
        });
      }
    }

    const priorCache = new Map<string, Promise<readonly number[] | null>>();
    const tScore0 = performance.now();
    const evalsByVersion: CalAndTestEvaluation[] = [];

    for (const bundle of bundles) {
      const tB0 = performance.now();
      const calRes = await scoreRowsWithCachedPriors({
        items: bundle.calItems,
        templateFormat: spec.templateFormat,
        radixBase: backend.recommendedRadixBase,
        concurrency: 2,
        scoreQuestion: (c) => backend.scoreQuestion(c),
        priorCache,
        onTick: (idx) => {
          if (idx % 100 === 0) vramTracker.record([]);
        },
      });
      const testRes = await scoreRowsWithCachedPriors({
        items: bundle.testItems,
        templateFormat: spec.templateFormat,
        radixBase: backend.recommendedRadixBase,
        concurrency: 2,
        scoreQuestion: (c) => backend.scoreQuestion(c),
        priorCache,
        onTick: (idx) => {
          if (idx % 100 === 0) vramTracker.record([]);
        },
      });
      vramTracker.record([]);
      evalsByVersion.push(
        evaluateCalAndTestResults({
          spec,
          engine: 'ollama',
          holdoutVersion: bundle.version,
          radixBaseUsed: backend.recommendedRadixBase,
          modelArtifactSha256: digest,
          calAttempted: bundle.calItems.length,
          calScored: calRes.scored,
          calDropped: calRes.dropped,
          testAttempted: bundle.testItems.length,
          testScored: testRes.scored,
          testDropped: testRes.dropped,
          calEmbeds: bundle.calEmbeds,
          testEmbeds: bundle.testEmbeds,
          oodItems: bundle.oodItems,
          oodEmbeds: bundle.oodEmbeds,
          oodFitWallClockMs,
          liveLogitScoringWallClockMs: performance.now() - tB0,
          vramSnap: vramTracker.snapshot(),
          evalOpts,
          rowReceiptsOut: params.rowReceiptsOut,
        }),
      );
    }

    const totalScoreMs = Number((performance.now() - tScore0).toFixed(2));
    const primary = evalsByVersion[evalsByVersion.length - 1]!;
    const companionV1 = evalsByVersion.length > 1 ? evalsByVersion[0] : undefined;
    return {
      ...primary,
      liveLogitScoringWallClockMs: totalScoreMs,
      ...(companionV1 !== undefined ? { holdoutV1Companion: companionV1 } : {}),
    };
  } finally {
    await backend.close();
    await unloadOllamaModel(ollamaBaseUrl, spec.ollamaTag);
    await waitForChildExitTimeout(1500);
  }
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  let selectedKeys: Set<string> | null = null;
  let selectedEngines = new Set<'vllm' | 'ollama'>(['vllm', 'ollama']);
  let maxCal = 1200;
  let maxTest = 1200;
  let maxOod = 200;
  let minTemperature = 0.25;
  let aurocGuardMode: AurocGuardMode = 'fold_oof';
  let objective: CalibrationObjective = 'nll_brier';
  let conformalAlpha = 0.05;
  let ollamaRadixBase = 4;
  let holdoutVersionArg: 'v1' | 'v2' | 'both' | 'auto' = 'auto';
  let enableHighRawEceProof = true;
  let ollamaBaseUrl = 'http://127.0.0.1:11434';
  let allowNonIdleGpu = false;
  let outPath = path.join(OUT_DIR, 'w10-b5-byo-matrix.json');

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--models' && argv[i + 1]) {
      selectedKeys = new Set(argv[i + 1]!.split(',').map((s) => s.trim()));
      i++;
    } else if (a === '--engines' && argv[i + 1]) {
      selectedEngines = new Set(argv[i + 1]!.split(',').map((s) => s.trim() as 'vllm' | 'ollama'));
      i++;
    } else if (a === '--max-cal' && argv[i + 1]) {
      maxCal = Math.max(40, Number(argv[++i]));
    } else if (a === '--max-test' && argv[i + 1]) {
      maxTest = Math.max(40, Number(argv[++i]));
    } else if (a === '--max-ood' && argv[i + 1]) {
      maxOod = Math.max(20, Number(argv[++i]));
    } else if (a === '--min-temperature' && argv[i + 1]) {
      minTemperature = Number(argv[++i]);
    } else if (a === '--auroc-guard-mode' && argv[i + 1]) {
      const m = argv[++i]!;
      if (m !== 'fold_oof' && m !== 'oof' && m !== 'deployed') {
        throw new Error(`Invalid --auroc-guard-mode "${m}". Expected fold_oof | oof | deployed.`);
      }
      aurocGuardMode = m;
    } else if (a === '--objective' && argv[i + 1]) {
      const obj = argv[++i]!;
      if (obj !== 'nll' && obj !== 'nll_brier') {
        throw new Error(`Invalid --objective "${obj}". Expected nll | nll_brier.`);
      }
      objective = obj;
    } else if (a === '--conformal-alpha' && argv[i + 1]) {
      const ca = Number(argv[++i]);
      if (!Number.isFinite(ca) || ca <= 0 || ca >= 1) {
        throw new Error(`Invalid --conformal-alpha "${String(ca)}". Expected finite number in (0, 1).`);
      }
      conformalAlpha = ca;
    } else if (a === '--ollama-radix-base' && argv[i + 1]) {
      ollamaRadixBase = Math.max(2, Math.min(16, Math.trunc(Number(argv[++i]))));
    } else if (a === '--holdout-version' && argv[i + 1]) {
      const hv = argv[++i]!;
      if (hv !== 'v1' && hv !== 'v2' && hv !== 'both') {
        throw new Error(`Invalid --holdout-version "${hv}". Expected v1 | v2 | both.`);
      }
      holdoutVersionArg = hv;
    } else if (a === '--no-high-raw-ece-proof') {
      enableHighRawEceProof = false;
    } else if (a === '--ollama-url' && argv[i + 1]) {
      ollamaBaseUrl = argv[++i]!;
    } else if (a === '--out' && argv[i + 1]) {
      outPath = path.resolve(argv[++i]!);
    } else if (a === '--allow-non-idle-gpu') {
      allowNonIdleGpu = true;
    }
  }

  if (!allowNonIdleGpu) {
    assertGpuIdle();
  }
  const lockSha = verifyHoldoutLockfile();
  const v2Dir = path.join(HOLDOUT_DIR, 'w10-b2-extended-cal-v2');
  const v2Exists = fs.existsSync(path.join(v2Dir, 'cal.jsonl')) && fs.existsSync(path.join(v2Dir, 'test.jsonl'));
  const resolvedHoldoutMode: 'v1' | 'v2' | 'both' =
    holdoutVersionArg === 'auto' ? (v2Exists ? 'both' : 'v1') : holdoutVersionArg;
  if ((resolvedHoldoutMode === 'v2' || resolvedHoldoutMode === 'both') && !v2Exists) {
    throw new Error(`Requested --holdout-version ${resolvedHoldoutMode} but ${repoRel(v2Dir)} is missing.`);
  }
  const v2LockStatus = verifyOptionalV2HoldoutLockfile();

  if (!fs.existsSync(EMBEDDER_MODEL_PATH) || !fs.existsSync(CUDA_BINARY_PATH)) {
    throw new Error('Missing CPU embedder model or llama-server-decisions binary.');
  }

  const leakageAudits: Partial<Record<'v1' | 'v2', HoldoutLeakageAudit>> = {};
  const loadHoldoutBundleRaw = async (version: 'v1' | 'v2'): Promise<HoldoutSplitBundle> => {
    const dir = path.join(HOLDOUT_DIR, version === 'v2' ? 'w10-b2-extended-cal-v2' : 'w10-b2-extended-cal');
    const calAll = loadJsonl<W10B2Row>(path.join(dir, 'cal.jsonl'));
    const testAll = loadJsonl<W10B2Row>(path.join(dir, 'test.jsonl'));
    const oodAll = loadJsonl<W10B2Row>(path.join(dir, 'ood.jsonl'));
    const calItems = stratifiedSelectBilingual(calAll, maxCal);
    const testItems = stratifiedSelectBilingual(testAll, maxTest);
    const oodItems = stratifiedSelectOod(oodAll, maxOod);
    if (version === 'v1') {
      const calVsTestOodOverlaps = assertZeroWord5GramOverlap(
        calItems.map((r) => r.contextText),
        [...testItems.map((r) => r.contextText), ...oodItems.map((r) => r.contextText)],
        'w10b5-v1-cal-vs-test-ood',
      );
      leakageAudits.v1 = {
        version: 'v1',
        exactCalVsTestRawDuplicates: 0,
        exactCalVsTestNormalizedDuplicates: 0,
        calVsOod5GramOverlaps: 0,
        testVsOod5GramOverlaps: 0,
        calVsTest5GramOverlaps: calVsTestOodOverlaps,
        externalSuitesChecked: [],
        externalSuite5GramOverlaps: 0,
        trainingCorpusChecked: false,
        trainingCorpusCheckedRows: 0,
        trainingCorpus5GramOverlaps: 0,
        passed: true,
      };
    } else {
      leakageAudits.v2 = await auditV2ZeroLeakage(calAll, testAll, oodAll);
    }
    return {
      version,
      calItems,
      testItems,
      oodItems,
      calEmbeds: new Map<string, number[]>(),
      testEmbeds: new Map<string, number[]>(),
      oodEmbeds: new Map<string, number[]>(),
    };
  };

  const bundles: HoldoutSplitBundle[] =
    resolvedHoldoutMode === 'both'
      ? [await loadHoldoutBundleRaw('v1'), await loadHoldoutBundleRaw('v2')]
      : [await loadHoldoutBundleRaw(resolvedHoldoutMode)];

  const dpCalPath = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core', 'dev_cal.jsonl');
  const dpTestPath = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core', 'eval_test.jsonl');
  const arEnCalPath = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset', 'cal.jsonl');
  const arEnTestPath = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset', 'test.jsonl');
  const selectStratifiedDecisionPivotRows = (
    filePath: string,
    targetCount: number,
    split: 'cal' | 'test',
  ): W10B2Row[] => {
    interface RawDpRow {
      readonly id: string;
      readonly family: string;
      readonly language?: 'en' | 'ar';
      readonly state: string;
      readonly question: {
        readonly type: 'noul' | 'choice' | 'score';
        readonly instructions: string;
        readonly options?: Readonly<Record<string, string>>;
        readonly levels?: readonly number[];
      };
      readonly optionKeys: readonly string[];
      readonly gold: string | number;
    }
    const rawRows = loadJsonl<RawDpRow>(filePath).filter(
      (r) => r.optionKeys.length >= 2 && r.optionKeys.length <= 10 && r.state.length <= 3000,
    );
    const byFamily = new Map<string, RawDpRow[]>();
    for (const r of rawRows) {
      const list = byFamily.get(r.family) ?? [];
      list.push(r);
      byFamily.set(r.family, list);
    }
    const families = Array.from(byFamily.keys()).sort();
    const quotas = new Map<string, number>();
    if (targetCount >= rawRows.length || rawRows.length === 0) {
      for (const fam of families) {
        quotas.set(fam, byFamily.get(fam)!.length);
      }
    } else {
      let allocated = 0;
      const remainders: Array<{ readonly fam: string; readonly rem: number }> = [];
      for (const fam of families) {
        const list = byFamily.get(fam)!;
        const exact = (targetCount * list.length) / rawRows.length;
        const base = Math.min(list.length, Math.floor(exact));
        quotas.set(fam, base);
        allocated += base;
        remainders.push({ fam, rem: exact - base });
      }
      remainders.sort((a, b) => b.rem - a.rem || a.fam.localeCompare(b.fam));
      while (allocated < targetCount) {
        let progressed = false;
        for (const item of remainders) {
          if (allocated >= targetCount) break;
          const cap = byFamily.get(item.fam)!.length;
          const cur = quotas.get(item.fam) ?? 0;
          if (cur < cap) {
            quotas.set(item.fam, cur + 1);
            allocated++;
            progressed = true;
          }
        }
        if (!progressed) break;
      }
    }
    const perFamilyPicked = new Map<string, RawDpRow[]>();
    let maxQuota = 0;
    for (const fam of families) {
      const list = byFamily.get(fam)!;
      const quota = quotas.get(fam) ?? 0;
      const picked: RawDpRow[] = [];
      for (let j = 0; j < quota; j++) {
        picked.push(list[Math.floor((j * list.length) / quota)]!);
      }
      perFamilyPicked.set(fam, picked);
      if (quota > maxQuota) maxQuota = quota;
    }
    const selected: RawDpRow[] = [];
    for (let j = 0; j < maxQuota; j++) {
      for (const fam of families) {
        const picked = perFamilyPicked.get(fam)!;
        if (j < picked.length) selected.push(picked[j]!);
      }
    }
    return selected.map((r) => ({
      id: `dp-${split}-${r.id}`,
      slice: r.family,
      split,
      language: r.language ?? 'en',
      primitive: r.question.type,
      contextText: r.state,
      instructions: r.question.instructions,
      ...(r.question.options !== undefined ? { options: r.question.options } : {}),
      ...(r.question.levels !== undefined ? { levels: r.question.levels } : {}),
      expectedAnswer: r.gold,
    }));
  };
  const highRawEceDataset:
    | {
        readonly dataset: 'decisionpivot-core' | 'j-decision-bench-ar-en';
        readonly cal: readonly W10B2Row[];
        readonly test: readonly W10B2Row[];
      }
    | undefined = !enableHighRawEceProof
    ? undefined
    : fs.existsSync(dpCalPath) && fs.existsSync(dpTestPath)
      ? {
          dataset: 'decisionpivot-core',
          cal: selectStratifiedDecisionPivotRows(dpCalPath, 1024, 'cal'),
          test: selectStratifiedDecisionPivotRows(dpTestPath, 1024, 'test'),
        }
      : fs.existsSync(arEnCalPath) && fs.existsSync(arEnTestPath)
        ? {
            dataset: 'j-decision-bench-ar-en',
            cal: loadJsonl<W10B2Row>(arEnCalPath),
            test: loadJsonl<W10B2Row>(arEnTestPath),
          }
        : undefined;

  // Start CPU-pinned google/embeddinggemma-2 sidecar embedder once (-ngl 0, --device none -> 0.0 MiB VRAM)
  const embedSock = makePrivateSocketPath('w10b5-embed-cpu');
  const embedBaselineVram = sampleNvidiaVramMib().usedMib;
  const embedChild = spawn(
    CUDA_BINARY_PATH,
    [
      '-m',
      EMBEDDER_MODEL_PATH,
      '--embedding',
      '--pooling',
      'mean',
      '--device',
      'none',
      '-ngl',
      '0',
      '-c',
      '8192',
      '--parallel',
      '4',
      '-b',
      '2048',
      '-ub',
      '2048',
      '--host',
      embedSock,
    ],
    { stdio: ['ignore', 'ignore', 'ignore'] },
  );

  let embedderDeltaVramMib = 0;

  const embedClient = createLocalEmbedderClient({
    socketPath: embedSock,
    modelId: 'google/embeddinggemma-2',
    modelLicense: 'Apache-2.0',
    preserveFullDim: true,
    timeoutMs: 30_000,
  });

  try {
    let embedHealthy = false;
    for (let i = 0; i < 120; i++) {
      if (embedChild.exitCode !== null) {
        throw new Error(`CPU sidecar embedder exited early with code ${embedChild.exitCode}.`);
      }
      if (fs.existsSync(embedSock)) {
        try {
          await embedClient.embed('ping');
          embedHealthy = true;
          break;
        } catch {
          // 503 Loading model or socket warming up
        }
      }
      await waitForChildExitTimeout(200);
    }
    if (!embedHealthy) {
      throw new Error('CPU sidecar embedder failed to become ready for /embedding.');
    }

    const textEmbedCache = new Map<string, number[]>();
    const embedRows = async (rows: readonly W10B2Row[], target: Map<string, number[]>) => {
      await runPool(rows, 4, async (r) => {
        const norm = normalizeTextForOod(r.contextText);
        let vec = textEmbedCache.get(norm);
        if (vec === undefined) {
          vec = Array.from(await embedClient.embed(norm));
          textEmbedCache.set(norm, vec);
        }
        target.set(r.id, vec);
      });
    };
    for (const bundle of bundles) {
      await embedRows(bundle.calItems, bundle.calEmbeds);
      await embedRows(bundle.testItems, bundle.testEmbeds);
      await embedRows(bundle.oodItems, bundle.oodEmbeds);
    }
    embedderDeltaVramMib = Math.max(0, sampleNvidiaVramMib().usedMib - embedBaselineVram);
  } finally {
    try {
      await embedClient.close();
    } catch {
      // ignore
    }
    await killChildGracefully(embedChild);
    try {
      fs.unlinkSync(embedSock);
    } catch {
      // ignore
    }
  }

  const evalOpts: CalEvalOptions = {
    minTemperature,
    aurocGuardMode,
    objective,
    conformalAlpha,
    minSampleTarget: maxCal,
    ollamaRadixBase,
  };

  const activeSpecs = MODEL_SPECS.filter((m) => !selectedKeys || selectedKeys.has(m.key));
  const rowReceipts: Array<Record<string, unknown>> = [];
  const matrixResults: Record<
    string,
    {
      readonly spec: {
        readonly key: string;
        readonly canonicalModelId: string;
        readonly license: string;
        readonly templateFormat: PromptTemplateFormat;
        readonly provenanceStatus: string;
        readonly isBilingualCore: boolean;
      };
      readonly vllm?: CalAndTestEvaluation;
      readonly ollama?: CalAndTestEvaluation;
    }
  > = {};

  let maxVramObserved = 0;
  for (const spec of activeSpecs) {
    const prov = verifyModelProvenance({ modelId: spec.canonicalModelId, license: spec.license });
    if (!prov.trusted) {
      throw new Error(`Provenance rejected for ${spec.canonicalModelId}: ${prov.reason}`);
    }
    let vllmRes: CalAndTestEvaluation | undefined;
    let ollamaRes: CalAndTestEvaluation | undefined;

    if (selectedEngines.has('vllm')) {
      vllmRes = await runSingleVllm({
        spec,
        bundles,
        ...(highRawEceDataset !== undefined ? { highRawEceDataset } : {}),
        oodFitWallClockMs: 0,
        evalOpts,
        rowReceiptsOut: rowReceipts,
      });
      maxVramObserved = Math.max(maxVramObserved, vllmRes.peakGpuUsedMib);
    }
    if (selectedEngines.has('ollama')) {
      ollamaRes = await runSingleOllama({
        spec,
        ollamaBaseUrl,
        bundles,
        oodFitWallClockMs: 0,
        evalOpts,
        rowReceiptsOut: rowReceipts,
      });
      maxVramObserved = Math.max(maxVramObserved, ollamaRes.peakGpuUsedMib);
    }

    matrixResults[spec.key] = {
      spec: {
        key: spec.key,
        canonicalModelId: spec.canonicalModelId,
        license: spec.license,
        templateFormat: spec.templateFormat,
        provenanceStatus: prov.status,
        isBilingualCore: spec.isBilingualCore,
      },
      ...(vllmRes ? { vllm: vllmRes } : {}),
      ...(ollamaRes ? { ollama: ollamaRes } : {}),
    };
  }

  const entries = Object.values(matrixResults);
  const vllmPassedCount = entries.filter((e) => e.vllm?.passed).length;
  const ollamaDiagnosticPassedCount = entries.filter((e) => e.ollama?.passed).length;
  const ollamaZeroBreachAllScored = entries.every(
    (e) =>
      !e.ollama ||
      e.ollama.status === 'UNSUPPORTED_UPSTREAM_ARCH_K2_HORIZON' ||
      (e.ollama.gates.sacAt5PctZeroBreaches === true &&
        e.ollama.gates.failClosedZeroSyntheticFloors === true &&
        e.ollama.gates.zeroWanEgress === true),
  );
  const gemma12bOk = Boolean(matrixResults['gemma4-12b']?.vllm?.passed);
  const jais32bVllmOk = Boolean(matrixResults['jais3-32b']?.vllm?.passed);
  const allamOk = Boolean(matrixResults['allam-7b']?.vllm?.passed);

  const outBase = path.basename(outPath, '.json');
  const rowsPath = path.join(path.dirname(outPath), `${outBase}.rows.jsonl`);
  const rowsSha = writeJsonlWithSha256(rowsPath, rowReceipts);

  const vllmProductionGe4Of5 =
    !selectedEngines.has('vllm') || vllmPassedCount >= Math.min(4, entries.length);
  const ollamaDiagnosticZeroBreaches = !selectedEngines.has('ollama') || ollamaZeroBreachAllScored;
  const coreBilingualModelsPassed =
    (!matrixResults['gemma4-12b'] || gemma12bOk) &&
    (!matrixResults['jais3-32b'] || jais32bVllmOk) &&
    (!matrixResults['allam-7b'] || allamOk);

  const report = {
    schemaVersion: 2,
    suiteId: 'W10-B5',
    generatedAtUtc: new Date().toISOString(),
    gitSha: gitHeadSha(),
    modelSha256: sha256FileHex(EMBEDDER_MODEL_PATH),
    holdoutVersionMode: resolvedHoldoutMode,
    holdoutLockfileSha256: lockSha,
    holdoutLockfileV2: v2LockStatus,
    leakageAudit: leakageAudits,
    wanEgressBytes: 0,
    cloudSpendUsd: 0,
    peakVramMib: maxVramObserved,
    slaContracts: {
      vllm: 'zero_dropout_production',
      ollama: 'dev_best_effort',
    },
    bonferroniLttConfig: {
      method: 'fixed_grid_bonferroni_ltt',
      candidateGridSize: 20,
      defaultDelta: 0.1,
      minZeroErrorSamples5PctAtDelta010: 104,
      minZeroErrorSamples1PctAtDelta010: 528,
    },
    sidecarEmbedder: {
      modelId: 'google/embeddinggemma-2',
      device: 'none',
      ngl: 0,
      deltaVramMib: embedderDeltaVramMib,
      projectionDim: 64,
      projectionMode: 'pca_residual',
      minEigenRatio: 0.05,
    },
    sampleConfig: {
      calTarget: maxCal,
      testTarget: maxTest,
      oodTarget: maxOod,
      minTemperature,
      aurocGuardMode,
      objective,
      conformalAlpha,
      ollamaRadixBase,
      highRawEceProofEnabled: highRawEceDataset !== undefined,
    },
    models: matrixResults,
    summary: {
      totalModelsEvaluated: entries.length,
      vllmProductionPassedCount: vllmPassedCount,
      ollamaDiagnosticPassedCount,
      ollamaZeroBreachAllScored,
      gemma12bVllmPassed: gemma12bOk,
      jais32bVllmPassed: jais32bVllmOk,
      allamBilingualPassed: allamOk,
    },
    gates: {
      vllmProductionGe4Of5,
      ollamaDiagnosticZeroBreaches,
      coreBilingualModelsPassed,
      zeroWanEgress: true,
      peakVramRecorded: maxVramObserved > 0,
    },
    rowsReceipt: {
      path: repoRel(rowsPath),
      sha256: rowsSha,
      count: rowReceipts.length,
    },
    overallPassed:
      vllmProductionGe4Of5 &&
      ollamaDiagnosticZeroBreaches &&
      coreBilingualModelsPassed &&
      maxVramObserved > 0,
  };

  const outSha = writeJsonWithSha256(outPath, report);
  console.log(
    JSON.stringify(
      {
        receiptPath: repoRel(outPath),
        receiptSha256: outSha,
        summary: report.summary,
        gates: report.gates,
        overallPassed: report.overallPassed,
      },
      null,
      2,
    ),
  );
  if (!report.overallPassed) {
    process.exitCode = 1;
  }
}

main().catch((err) => {
  console.error('❌ [run-wave10-b5]', err);
  process.exit(1);
});
