#!/usr/bin/env node
/**
 * Wave 10 (`W10-B2`): Extended Enterprise Calibration, Bonferroni SAC@1%/5%,
 * Bilingual Symmetry, Dialects/Code-Switch & Matched-K 32D/64D OOD Audit
 *
 * Evaluates frozen `benchmarks/wave10-holdouts/w10-b2-extended-cal/`
 * (`cal` 1,200, `test` 1,200, `ood` 400 [200 Near / 200 Far], `symmetry` 880)
 * strictly offline ($0.00 cloud, 0 WAN egress).
 */

import { execFileSync, spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  applyStratifiedCalibration,
  buildConformalPredictionSet,
  compileQuestionPrompt,
  computeBinaryAUROC,
  computeBrierScore,
  computeComplementCoherenceError,
  computeECE,
  computeTotalVariationDistance,
  DEFAULT_SPARSE_JL_SEED,
  evaluateSafeAutomationAtThreshold,
  fitSelectiveThresholdForMaxError,
  fitSplitConformalQuantiles,
  fitWhitenedOodIndex,
  normalizeTextForOod,
  selectCalibratorHyperparamsOof,
  softmax,
  WhitenedMahalanobisBallTree,
  type CalibrationSample,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend, LlamaDecisionSupervisor } from '../../packages/llama-cpp/dist/index.js';
import { sampleNvidiaVramMib } from './local-runners.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const HOLDOUT_DIR = path.join(REPO_ROOT, 'benchmarks', 'wave10-holdouts');
const B2_DIR_V1 = path.join(HOLDOUT_DIR, 'w10-b2-extended-cal');
const B2_DIR_V2 = path.join(HOLDOUT_DIR, 'w10-b2-extended-cal-v2');
const LOCKFILE_V1_PATH = path.join(HOLDOUT_DIR, 'HOLDOUT-LOCKFILE.sha256');
const LOCKFILE_V2_PATH = path.join(HOLDOUT_DIR, 'HOLDOUT-LOCKFILE-v2.sha256');
const OUT_DIR = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave10');
const CUDA_BINARY_PATH = path.join(REPO_ROOT, '.j-decision', 'bin', 'llama-server-decisions');
const EMBEDDER_MODEL_PATH = path.resolve(REPO_ROOT, '..', 'J-Agent', 'models', 'j-star-embed-tool.gguf');
const TMP_DIR = path.join(REPO_ROOT, '.j-decision', 'tmp');

type QuantKey = 'q4_0' | 'q8_0' | 'f16';
type HoldoutVersion = 'v1' | 'v2';
type HoldoutVersionSelection = 'v1' | 'v2' | 'both';

interface W10B2Row {
  readonly id: string;
  readonly slice: string;
  readonly split: 'cal' | 'test' | 'ood' | 'symmetry';
  readonly language: 'en' | 'ar';
  readonly primitive: 'noul' | 'choice' | 'score';
  readonly domain?: string;
  readonly oodTier?: 'near_ood' | 'far_ood';
  readonly contextText: string;
  readonly instructions: string;
  readonly options?: Readonly<Record<string, string>>;
  readonly levels?: readonly number[];
  readonly expectedAnswer?: string | number;
  readonly labelIndex?: number;
  readonly pairId?: string;
  readonly pairRole?: 'primary' | 'complement' | 'permuted';
}

function repoRel(absPath: string): string {
  return path.relative(REPO_ROOT, absPath).split(path.sep).join('/');
}

function sha256File(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  try {
    const buf = Buffer.alloc(1024 * 1024);
    let n = 0;
    while ((n = fs.readSync(fd, buf, 0, buf.length, null)) > 0) {
      hash.update(buf.subarray(0, n));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function writeJsonWithSha256(filePath: string, payload: unknown): string {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  const text = JSON.stringify(payload, null, 2) + '\n';
  fs.writeFileSync(filePath, text, 'utf8');
  const sha = crypto.createHash('sha256').update(text).digest('hex');
  fs.writeFileSync(`${filePath}.sha256`, `${sha}  ${path.basename(filePath)}\n`, 'utf8');
  return sha;
}

function writeSidecarSha256(filePath: string): string {
  const sha = sha256File(filePath);
  fs.writeFileSync(`${filePath}.sha256`, `${sha}  ${path.basename(filePath)}\n`, 'utf8');
  return sha;
}

function verifyLockfileAt(lockPath: string): string {
  const raw = fs.readFileSync(lockPath, 'utf8');
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const m = /^([a-f0-9]{64})\s+(.+)$/.exec(trimmed);
    if (!m) throw new Error(`Invalid lockfile line in ${path.basename(lockPath)}: ${trimmed}`);
    const full = path.join(HOLDOUT_DIR, m[2]!);
    if (sha256File(full) !== m[1]) {
      throw new Error(`${path.basename(lockPath)} mismatch on ${m[2]}`);
    }
  }
  return sha256File(lockPath);
}

function resolveHoldoutVersion(version: HoldoutVersion): {
  readonly version: HoldoutVersion;
  readonly dir: string;
  readonly lockfileSha256: string;
  readonly lockfilePathRel: string;
  readonly sealed: boolean;
} {
  if (version === 'v1') {
    return {
      version: 'v1',
      dir: B2_DIR_V1,
      lockfileSha256: verifyLockfileAt(LOCKFILE_V1_PATH),
      lockfilePathRel: repoRel(LOCKFILE_V1_PATH),
      sealed: true,
    };
  }
  if (fs.existsSync(LOCKFILE_V2_PATH)) {
    return {
      version: 'v2',
      dir: B2_DIR_V2,
      lockfileSha256: verifyLockfileAt(LOCKFILE_V2_PATH),
      lockfilePathRel: repoRel(LOCKFILE_V2_PATH),
      sealed: true,
    };
  }
  const files = ['cal.jsonl', 'test.jsonl', 'ood.jsonl', 'symmetry.jsonl'];
  const manifest = files.map((f) => `${sha256File(path.join(B2_DIR_V2, f))}  w10-b2-extended-cal-v2/${f}`).join('\n') + '\n';
  return {
    version: 'v2',
    dir: B2_DIR_V2,
    lockfileSha256: crypto.createHash('sha256').update(manifest, 'utf8').digest('hex'),
    lockfilePathRel: repoRel(LOCKFILE_V2_PATH),
    sealed: false,
  };
}

function loadJsonl<T>(p: string): T[] {
  return fs
    .readFileSync(p, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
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

function sampleComputeProcessVramMib(pid: number | undefined): number | null {
  if (pid === undefined || pid <= 0) return null;
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
    for (const line of out.split(/\r?\n/)) {
      const [p, mem] = line.split(',').map((s) => s.trim());
      if (Number(p) === pid && Number.isFinite(Number(mem))) return Number(mem);
    }
    return null;
  } catch {
    return null;
  }
}

interface ExternalEmbedderOodSummary {
  readonly modelId: string;
  readonly projectionMode: 'pca_residual';
  readonly l2NormalizeInput: boolean;
  readonly minEigenRatio: number;
  readonly dim64: {
    readonly nearOodAuroc: number;
    readonly farOodAuroc: number;
    readonly nearOodRecall: number;
    readonly farOodRecall: number;
    readonly idFalseOodRate: number;
    readonly thresholdTauGlobal: number;
  };
  readonly dim32: {
    readonly nearOodAuroc: number;
    readonly farOodAuroc: number;
    readonly nearOodRecall: number;
    readonly farOodRecall: number;
    readonly idFalseOodRate: number;
    readonly thresholdTauGlobal: number;
  };
}

async function computeExternalEmbedderOod(
  calItems: readonly W10B2Row[],
  testItems: readonly W10B2Row[],
  oodItems: readonly W10B2Row[],
): Promise<ExternalEmbedderOodSummary> {
  if (!fs.existsSync(EMBEDDER_MODEL_PATH)) {
    throw new Error(`Missing sibling embedder GGUF: ${EMBEDDER_MODEL_PATH}`);
  }
  const port = 18797;
  const child = spawn(
    CUDA_BINARY_PATH,
    [
      '-m',
      EMBEDDER_MODEL_PATH,
      '--embedding',
      '--pooling',
      'mean',
      '-ngl',
      '99',
      '-c',
      '8192',
      '-b',
      '8192',
      '-ub',
      '8192',
      '--parallel',
      '1',
      '--host',
      '127.0.0.1',
      '--port',
      String(port),
    ],
    {
      stdio: ['ignore', 'ignore', 'ignore'],
      env: { ...process.env, CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES ?? '0' },
    },
  );
  try {
    let healthy = false;
    for (let i = 0; i < 120; i++) {
      try {
        const res = await fetch(`http://127.0.0.1:${port}/health`);
        if (res.ok) {
          healthy = true;
          break;
        }
      } catch {
        // retry until ready
      }
      await new Promise((r) => setTimeout(r, 250));
    }
    if (!healthy) {
      throw new Error(`External embedder server failed to become healthy on port ${port}`);
    }

    const embedRows = async (rows: readonly W10B2Row[]): Promise<number[][]> => {
      const vecs: number[][] = [];
      const batchSize = 16;
      for (let i = 0; i < rows.length; i += batchSize) {
        const chunk = rows.slice(i, i + batchSize).map((r) => normalizeTextForOod(r.contextText));
        const res = await fetch(`http://127.0.0.1:${port}/v1/embeddings`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ input: chunk }),
        });
        if (!res.ok) {
          throw new Error(`Embedder HTTP ${res.status}: ${await res.text()}`);
        }
        const json = (await res.json()) as { data?: Array<{ embedding: number[] }> };
        if (!Array.isArray(json.data) || json.data.length !== chunk.length) {
          throw new Error(`Unexpected embedder response count ${json.data?.length ?? 0}`);
        }
        for (const item of json.data) {
          vecs.push(item.embedding);
        }
      }
      return vecs;
    };

    const calVecs = await embedRows(calItems);
    const testVecs = await embedRows(testItems);
    const oodVecs = await embedRows(oodItems);

    const calLangs = calItems.map((r) => r.language);
    const calStrata = calItems.map((r) => `${r.language}:${r.primitive}`);
    const idx64 = fitWhitenedOodIndex({
      vectors: calVecs,
      featureSource: 'external_embedder',
      languages: calLangs,
      strataKeys: calStrata,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      projectionDim: 64,
      projectionMode: 'pca_residual',
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: true,
    });
    const idx32 = fitWhitenedOodIndex({
      vectors: calVecs,
      featureSource: 'external_embedder',
      languages: calLangs,
      strataKeys: calStrata,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      projectionDim: 32,
      projectionMode: 'pca_residual',
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: true,
    });
    const tree64 = WhitenedMahalanobisBallTree.fromJSON(idx64);
    const tree32 = WhitenedMahalanobisBallTree.fromJSON(idx32);

    const evalTree = (tree: WhitenedMahalanobisBallTree, tau: number) => {
      const idD: number[] = [];
      let idFp = 0;
      for (let i = 0; i < testItems.length; i++) {
        const q = tree.queryNearest(testVecs[i]!, 'external_embedder', testItems[i]!.language);
        idD.push(q.distance);
        if (q.isOod) idFp++;
      }
      const nearD: number[] = [];
      const farD: number[] = [];
      let nearRec = 0;
      let farRec = 0;
      for (let i = 0; i < oodItems.length; i++) {
        const item = oodItems[i]!;
        const q = tree.queryNearest(oodVecs[i]!, 'external_embedder', item.language);
        if (item.oodTier === 'near_ood') {
          nearD.push(q.distance);
          if (q.isOod) nearRec++;
        } else {
          farD.push(q.distance);
          if (q.isOod) farRec++;
        }
      }
      return {
        nearOodAuroc: Number(computeBinaryAUROC([...idD, ...nearD], [...idD.map(() => 0), ...nearD.map(() => 1)]).toFixed(4)),
        farOodAuroc: Number(computeBinaryAUROC([...idD, ...farD], [...idD.map(() => 0), ...farD.map(() => 1)]).toFixed(4)),
        nearOodRecall: Number((nearRec / Math.max(1, nearD.length)).toFixed(4)),
        farOodRecall: Number((farRec / Math.max(1, farD.length)).toFixed(4)),
        idFalseOodRate: Number((idFp / Math.max(1, testItems.length)).toFixed(4)),
        thresholdTauGlobal: tau,
      };
    };

    return {
      modelId: 'google/embeddinggemma-2',
      projectionMode: 'pca_residual',
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      dim64: evalTree(tree64, idx64.thresholdTau),
      dim32: evalTree(tree32, idx32.thresholdTau),
    };
  } finally {
    child.kill('SIGTERM');
    await new Promise<void>((resolve) => {
      const t = setTimeout(() => {
        try {
          child.kill('SIGKILL');
        } catch {
          // ignore
        }
        resolve();
      }, 4000);
      child.once('exit', () => {
        clearTimeout(t);
        resolve();
      });
    });
  }
}

async function runQuantB2(
  quant: QuantKey,
  checkDomainSensitivity: boolean,
  extOod: ExternalEmbedderOodSummary,
  holdoutVersion: HoldoutVersion,
  b2Dir: string,
) {
  const modelPath = path.join(REPO_ROOT, '.j-decision', 'models', `j-decision-4b-${quant}.gguf`);
  const modelSha256 = sha256File(modelPath);
  const calItems = loadJsonl<W10B2Row>(path.join(b2Dir, 'cal.jsonl'));
  const testItems = loadJsonl<W10B2Row>(path.join(b2Dir, 'test.jsonl'));
  const oodItems = loadJsonl<W10B2Row>(path.join(b2Dir, 'ood.jsonl'));
  const symItems = loadJsonl<W10B2Row>(path.join(b2Dir, 'symmetry.jsonl'));

  fs.mkdirSync(TMP_DIR, { recursive: true });
  const sockPath = path.join(TMP_DIR, `w10b2-${quant}-${process.pid}-${Date.now()}.sock`);
  const baselineGpuUsedMib = sampleNvidiaVramMib().usedMib;
  const srv = new LlamaDecisionSupervisor({
    modelPath,
    binaryPath: CUDA_BINARY_PATH,
    socketPath: sockPath,
    ctxSize: 4096,
    gpuLayers: 99,
    parallel: 1,
    kvUnified: true,
    swaFull: true,
    disableCudaGraphs: true,
    cacheRamMib: 0,
    startupTimeoutMs: 120_000,
    allowUnverifiedLocal: true,
  });

  await srv.start();
  await srv.waitForHealth();
  let peakGpuUsedMib = sampleNvidiaVramMib().usedMib;
  let peakProcessVramMib = sampleComputeProcessVramMib(srv.pid) ?? 0;

  const trackVram = () => {
    peakGpuUsedMib = Math.max(peakGpuUsedMib, sampleNvidiaVramMib().usedMib);
    const procMem = sampleComputeProcessVramMib(srv.pid);
    if (procMem !== null) peakProcessVramMib = Math.max(peakProcessVramMib, procMem);
  };

  try {
    const backend = createLlamaServerBackend({
      socketPath: sockPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      returnPooledHiddenState: true,
      timeoutMs: 120_000,
    });

    interface ScoredRaw {
      readonly item: W10B2Row;
      readonly optionKeys: readonly string[];
      readonly rawLogits: readonly number[];
      readonly rawProbs: readonly number[];
      readonly hiddenState: readonly number[];
      readonly labelIndex?: number;
      readonly latencyMs: number;
    }

    const scoreSplit = async (items: readonly W10B2Row[], passDomain: boolean): Promise<ScoredRaw[]> => {
      const out: ScoredRaw[] = [];
      for (const item of items) {
        const { spec, optionKeys } = buildQuestion(item);
        const compiled = compileQuestionPrompt({
          questionId: 'q',
          question: spec,
          context: {
            text: item.contextText,
            language: item.language,
            ...(passDomain && item.domain ? { domain: item.domain } : {}),
          },
          templateFormat: 'gemma_turn',
        });
        const t0 = performance.now();
        const res = await backend.nativeClient.scoreQuestion(compiled);
        const latencyMs = performance.now() - t0;
        const vec = res.pooledHiddenState;
        if (!vec || vec.length === 0) {
          throw new Error(`Missing pooledHiddenState on ${item.id}`);
        }
        const rawLogits = compiled.options.map((o) => {
          const val = res.optionKeyLogits[o.key];
          if (typeof val !== 'number' || !Number.isFinite(val)) {
            throw new Error(`Missing finite logit for ${item.id} option ${o.key}`);
          }
          return val;
        });
        const labelIndex =
          item.split !== 'ood' && item.expectedAnswer !== undefined
            ? optionKeys.indexOf(String(item.expectedAnswer))
            : undefined;
        out.push({
          item,
          optionKeys,
          rawLogits,
          rawProbs: softmax(rawLogits),
          hiddenState: Array.from(vec),
          ...(labelIndex !== undefined && labelIndex >= 0 ? { labelIndex } : {}),
          latencyMs,
        });
      }
      trackVram();
      return out;
    };

    const calScored = await scoreSplit(calItems, false);
    const testScored = await scoreSplit(testItems, false);
    const oodScored = await scoreSplit(oodItems, false);
    const symScored = await scoreSplit(symItems, false);

    // Optional domain-header comparison on score:k5 subset & dialects
    let domainHeaderComparison: Record<string, unknown> | null = null;
    if (checkDomainSensitivity) {
      const testScore = testItems.filter((r) => r.primitive === 'score').slice(0, 60);
      const testDomScored = await scoreSplit(testScore, true);
      const okDom = testDomScored.filter(
        (x) => x.rawProbs.indexOf(Math.max(...x.rawProbs)) === x.labelIndex,
      ).length;
      const noDomSlice = testScored.filter((x) => x.item.primitive === 'score').slice(0, 60);
      const okNoDom = noDomSlice.filter(
        (x) => x.rawProbs.indexOf(Math.max(...x.rawProbs)) === x.labelIndex,
      ).length;
      domainHeaderComparison = {
        sampleCount: testScore.length,
        scoreK5NoDomainAcc: Number((okNoDom / Math.max(1, noDomSlice.length)).toFixed(4)),
        scoreK5WithDomainAcc: Number((okDom / Math.max(1, testDomScored.length)).toFixed(4)),
      };
    }

    await backend.close();

    // Fit leak-free on cal(1200): Calibrator, Conformal, SAC@1% & SAC@5% (delta=0.10 & delta=0.05), 32D & 64D OOD
    const calSamples: CalibrationSample[] = calScored.map((s) => ({
      logits: s.rawLogits,
      labelIndex: s.labelIndex!,
      language: s.item.language,
      questionType: s.item.primitive,
    }));
    const tFit0 = performance.now();
    const calibrator = selectCalibratorHyperparamsOof(calSamples, { minTemperature: 1.0 }).calibrator;
    const conformal = fitSplitConformalQuantiles(
      calSamples.map((s, idx) => ({
        probabilities: calibrator.oofProbabilities[idx]!,
        labelIndex: s.labelIndex,
        language: s.language,
        questionType: s.questionType,
      })),
      { alpha: 0.1, method: 'lac', stratifyByCardinality: true },
    );

    const calVectors = calScored.map((s) => s.hiddenState);
    const calLangs = calScored.map((s) => s.item.language);
    const calStrata = calScored.map((s) => `${s.item.language}:${s.item.primitive}`);
    const oodIndex64 = fitWhitenedOodIndex({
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
    const oodIndex32 = fitWhitenedOodIndex({
      vectors: calVectors,
      featureSource: 'native_hidden_state',
      languages: calLangs,
      strataKeys: calStrata,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      projectionDim: 32,
      projectionMode: 'pca_residual',
      projectionSeed: DEFAULT_SPARSE_JL_SEED,
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: true,
    });
    const tree64 = WhitenedMahalanobisBallTree.fromJSON(oodIndex64);
    const tree32 = WhitenedMahalanobisBallTree.fromJSON(oodIndex32);

    const calSacSamples = calScored.map((s, idx) => {
      const p = calibrator.oofProbabilities[idx]!;
      const topIdx = p.indexOf(Math.max(...p));
      return {
        confidence: Math.max(...p),
        correct: topIdx === s.labelIndex,
        language: s.item.language,
      };
    });
    const sacDelta = 0.05; // 95% confidence upper bound (UB_95 <= 1.0%)
    const calSac1Global005 = fitSelectiveThresholdForMaxError(calSacSamples, { maxError: 0.01, delta: sacDelta });
    const calSac1Global010 = fitSelectiveThresholdForMaxError(calSacSamples, { maxError: 0.01, delta: 0.1 });
    const calSac1En = fitSelectiveThresholdForMaxError(
      calSacSamples.filter((s) => s.language === 'en'),
      { maxError: 0.01, delta: 0.1 },
    );
    const calSac1Ar = fitSelectiveThresholdForMaxError(
      calSacSamples.filter((s) => s.language === 'ar'),
      { maxError: 0.01, delta: 0.1 },
    );
    const calSac5En = fitSelectiveThresholdForMaxError(
      calSacSamples.filter((s) => s.language === 'en'),
      { maxError: 0.05, delta: sacDelta },
    );
    const calSac5Ar = fitSelectiveThresholdForMaxError(
      calSacSamples.filter((s) => s.language === 'ar'),
      { maxError: 0.05, delta: sacDelta },
    );
    const fitWallClockMs = Number((performance.now() - tFit0).toFixed(2));

    // Evaluate test(1200)
    const evalRows: Array<Record<string, unknown>> = [];
    const testProbs: number[][] = [];
    const testLabels: number[] = [];
    const testOod64: Array<{ isOod: boolean; distance: number }> = [];
    const testOod32: Array<{ isOod: boolean; distance: number }> = [];
    const dialectProbs: number[][] = [];
    const dialectLabels: number[] = [];
    const dialectOod64: boolean[] = [];

    const testSacAll005: Array<{ confidence: number; correct: boolean; isOod: boolean; lang: 'en' | 'ar' }> = [];

    let confCovered = 0;
    for (const s of testScored) {
      const cal = applyStratifiedCalibration(s.rawLogits, s.item.language, s.item.primitive, calibrator);
      const q64 = tree64.queryNearest(s.hiddenState, 'native_hidden_state', s.item.language);
      const q32 = tree32.queryNearest(s.hiddenState, 'native_hidden_state', s.item.language);
      const confSet = buildConformalPredictionSet({
        probabilities: cal.probabilities,
        optionKeys: s.optionKeys,
        language: s.item.language,
        questionType: s.item.primitive,
        quantiles: conformal,
      });
      const predIdx = cal.probabilities.indexOf(Math.max(...cal.probabilities));
      const correct = predIdx === s.labelIndex;
      const covered = confSet.conformalSet.includes(String(s.item.expectedAnswer));
      if (covered) confCovered++;
      testProbs.push(cal.probabilities);
      testLabels.push(s.labelIndex!);
      testOod64.push({ isOod: q64.isOod, distance: q64.distance });
      testOod32.push({ isOod: q32.isOod, distance: q32.distance });
      testSacAll005.push({
        confidence: q64.isOod ? 0 : Math.max(...cal.probabilities),
        correct,
        isOod: q64.isOod,
        lang: s.item.language,
      });

      if (s.item.slice === 'dialects_code_switch') {
        dialectProbs.push(cal.probabilities);
        dialectLabels.push(s.labelIndex!);
        dialectOod64.push(q64.isOod);
      }

      evalRows.push({
        id: s.item.id,
        split: s.item.split,
        slice: s.item.slice,
        language: s.item.language,
        primitive: s.item.primitive,
        optionKeys: s.optionKeys,
        probabilities: cal.probabilities,
        rawProbabilities: s.rawProbs,
        labelIndex: s.labelIndex,
        predIndex: predIdx,
        correct,
        covered,
        ood64Abstained: q64.isOod,
        ood64Distance: q64.distance,
        ood32Abstained: q32.isOod,
        ood32Distance: q32.distance,
        latencyMs: s.latencyMs,
      });
    }

    const testSac1Global005 = evaluateSafeAutomationAtThreshold(testSacAll005, {
      threshold: calSac1Global005.threshold,
      maxError: 0.01,
      delta: sacDelta,
      evaluationTag: 'calibrated_oof',
    });
    const testSac1Global010 = evaluateSafeAutomationAtThreshold(testSacAll005, {
      threshold: calSac1Global010.threshold,
      maxError: 0.01,
      delta: 0.1,
      evaluationTag: 'calibrated_oof',
    });
    const testSac1En = evaluateSafeAutomationAtThreshold(
      testSacAll005.filter((x) => x.lang === 'en'),
      { threshold: calSac1Global005.threshold, maxError: 0.01, delta: sacDelta, evaluationTag: 'calibrated_oof' },
    );
    const testSac1Ar = evaluateSafeAutomationAtThreshold(
      testSacAll005.filter((x) => x.lang === 'ar'),
      { threshold: calSac1Global005.threshold, maxError: 0.01, delta: sacDelta, evaluationTag: 'calibrated_oof' },
    );
    const testSac5En = evaluateSafeAutomationAtThreshold(
      testSacAll005.filter((x) => x.lang === 'en'),
      { threshold: calSac5En.threshold, maxError: 0.05, delta: sacDelta, evaluationTag: 'calibrated_oof' },
    );
    const testSac5Ar = evaluateSafeAutomationAtThreshold(
      testSacAll005.filter((x) => x.lang === 'ar'),
      { threshold: calSac5Ar.threshold, maxError: 0.05, delta: sacDelta, evaluationTag: 'calibrated_oof' },
    );

    // Evaluate OOD(400) [200 near, 200 far]
    const nearD64: number[] = [];
    const farD64: number[] = [];
    const nearD32: number[] = [];
    const farD32: number[] = [];
    let nearRec64 = 0;
    let farRec64 = 0;
    let nearRec32 = 0;
    let farRec32 = 0;
    for (const s of oodScored) {
      const q64 = tree64.queryNearest(s.hiddenState, 'native_hidden_state', s.item.language);
      const q32 = tree32.queryNearest(s.hiddenState, 'native_hidden_state', s.item.language);
      if (s.item.oodTier === 'near_ood') {
        nearD64.push(q64.distance);
        nearD32.push(q32.distance);
        if (q64.isOod) nearRec64++;
        if (q32.isOod) nearRec32++;
      } else {
        farD64.push(q64.distance);
        farD32.push(q32.distance);
        if (q64.isOod) farRec64++;
        if (q32.isOod) farRec32++;
      }
      evalRows.push({
        id: s.item.id,
        split: s.item.split,
        slice: s.item.slice,
        oodTier: s.item.oodTier,
        language: s.item.language,
        ood64Abstained: q64.isOod,
        ood64Distance: q64.distance,
        ood32Abstained: q32.isOod,
        ood32Distance: q32.distance,
        latencyMs: s.latencyMs,
      });
    }

    const idD64 = testOod64.map((x) => x.distance);
    const idD32 = testOod32.map((x) => x.distance);
    const nearAuroc64 = computeBinaryAUROC([...idD64, ...nearD64], [...idD64.map(() => 0), ...nearD64.map(() => 1)]);
    const farAuroc64 = computeBinaryAUROC([...idD64, ...farD64], [...idD64.map(() => 0), ...farD64.map(() => 1)]);
    const nearAuroc32 = computeBinaryAUROC([...idD32, ...nearD32], [...idD32.map(() => 0), ...nearD32.map(() => 1)]);
    const farAuroc32 = computeBinaryAUROC([...idD32, ...farD32], [...idD32.map(() => 0), ...farD32.map(() => 1)]);

    // Evaluate symmetry(880)
    const symGroups = new Map<string, Array<{ role: string; lang: 'en' | 'ar'; probs: number[]; optionKeys: readonly string[] }>>();
    for (const s of symScored) {
      const cal = applyStratifiedCalibration(s.rawLogits, s.item.language, s.item.primitive, calibrator);
      if (s.item.pairId && s.item.pairRole) {
        const list = symGroups.get(s.item.pairId) ?? [];
        list.push({
          role: s.item.pairRole,
          lang: s.item.language,
          probs: cal.probabilities,
          optionKeys: s.optionKeys,
        });
        symGroups.set(s.item.pairId, list);
      }
      evalRows.push({
        id: s.item.id,
        split: s.item.split,
        slice: s.item.slice,
        language: s.item.language,
        pairId: s.item.pairId,
        pairRole: s.item.pairRole,
        probabilities: cal.probabilities,
        rawProbabilities: s.rawProbs,
        labelIndex: s.labelIndex,
        latencyMs: s.latencyMs,
      });
    }

    const cohEn: number[] = [];
    const cohAr: number[] = [];
    const permEn: number[] = [];
    const permAr: number[] = [];
    for (const g of symGroups.values()) {
      const p = g.find((x) => x.role === 'primary');
      const c = g.find((x) => x.role === 'complement');
      const m = g.find((x) => x.role === 'permuted');
      if (p && c) {
        const err = computeComplementCoherenceError(p.probs[0] ?? 0, c.probs[0] ?? 0);
        if (p.lang === 'en') cohEn.push(err);
        else cohAr.push(err);
      }
      if (p && m) {
        const aligned = p.optionKeys.map((k) => {
          const idx = m.optionKeys.indexOf(k);
          return idx >= 0 ? (m.probs[idx] ?? 0) : 0;
        });
        const tvd = computeTotalVariationDistance(p.probs, aligned);
        if (p.lang === 'en') permEn.push(tvd);
        else permAr.push(tvd);
      }
    }
    const mean = (xs: readonly number[]) => (xs.length > 0 ? xs.reduce((a, b) => a + b, 0) / xs.length : null);

    // Slice breakdown on test
    const bySlice: Record<string, unknown> = {};
    for (const sliceName of [...new Set(testScored.map((s) => s.item.slice))].sort()) {
      const subIdx = testScored
        .map((s, idx) => ({ s, idx }))
        .filter(({ s }) => s.item.slice === sliceName);
      const subP = subIdx.map(({ idx }) => testProbs[idx]!);
      const subY = subIdx.map(({ idx }) => testLabels[idx]!);
      const subAcc = subP.filter((p, k) => p.indexOf(Math.max(...p)) === subY[k]).length / Math.max(1, subY.length);
      bySlice[sliceName] = {
        count: subY.length,
        accuracy: Number(subAcc.toFixed(4)),
        ece15: Number(computeECE(subP, subY, 15).toFixed(4)),
        brier: Number(computeBrierScore(subP, subY).toFixed(4)),
        falseOodRate64: Number(
          (subIdx.filter(({ idx }) => testOod64[idx]!.isOod).length / Math.max(1, subIdx.length)).toFixed(4),
        ),
      };
    }

    const rowsSuffix = holdoutVersion === 'v1' ? '' : `-${holdoutVersion}`;
    const rowsPath = path.join(OUT_DIR, `w10-b2-extended${rowsSuffix}-${quant}-rows.jsonl`);
    fs.mkdirSync(OUT_DIR, { recursive: true });
    fs.writeFileSync(rowsPath, evalRows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
    const rowsSha = writeSidecarSha256(rowsPath);

    const testAcc = testProbs.filter((p, i) => p.indexOf(Math.max(...p)) === testLabels[i]).length / Math.max(1, testLabels.length);
    const dialectAcc = dialectProbs.filter((p, i) => p.indexOf(Math.max(...p)) === dialectLabels[i]).length / Math.max(1, dialectLabels.length);
    const dialectEce = computeECE(dialectProbs, dialectLabels, 15);
    const dialectFalseOod = dialectOod64.filter(Boolean).length / Math.max(1, dialectOod64.length);
    const idFalseOodRate64 = testOod64.filter((x) => x.isOod).length / Math.max(1, testOod64.length);
    const idFalseOodRate32 = testOod32.filter((x) => x.isOod).length / Math.max(1, testOod32.length);

    const arCohMean = mean(cohAr) ?? 1;
    const enCohMean = mean(cohEn) ?? 1;
    const permMean = mean([...permEn, ...permAr]) ?? 1;

    const gates = {
      sac1CalMinZeroSamplesGe528: calSac1Global005.minZeroErrorSamples >= 528,
      sac1Ub95Le1Pct:
        testSac1Global005.upperErrorBound <= 0.01 &&
        !testSac1Global005.miscalibratedRiskBreach &&
        !testSac1En.miscalibratedRiskBreach &&
        !testSac1Ar.miscalibratedRiskBreach,
      sac1CovGe50Pct: testSac1Global005.coverage >= 0.5,
      sac5PerLangNoBreachAndCovGe75:
        !testSac5En.miscalibratedRiskBreach &&
        !testSac5Ar.miscalibratedRiskBreach &&
        testSac5En.coverage >= 0.75 &&
        testSac5Ar.coverage >= 0.75,
      arCohErrLe025Target: arCohMean <= 0.025,
      arCohErrLe035Hard: arCohMean <= 0.035,
      enCohErrLe025: enCohMean <= 0.025,
      permErrLe025: permMean <= 0.025,
      dialectsAccGe88: dialectAcc >= 0.88,
      dialectsEceLe05: dialectEce <= 0.05,
      dialectsFalseOodLe5Pct: dialectFalseOod <= 0.05,
      // No Math.max cherry-picking: native 64D AND native 32D must each independently clear Near >= 0.85 & Far >= 0.96
      nativeNearOod64Ge85: nearAuroc64 >= 0.85,
      nativeFarOod64Ge96: farAuroc64 >= 0.96,
      nativeNearOod32Ge85: nearAuroc32 >= 0.85,
      nativeFarOod32Ge96: farAuroc32 >= 0.96,
    };
    const oodVariantDiagnostics = {
      nativeNearOod64Ge85: nearAuroc64 >= 0.85,
      nativeFarOod64Ge96: farAuroc64 >= 0.96,
      nativeNearOod32Ge85: nearAuroc32 >= 0.85,
      nativeFarOod32Ge96: farAuroc32 >= 0.96,
      extNearOod64Ge85: extOod.dim64.nearOodAuroc >= 0.85,
      extFarOod64Ge96: extOod.dim64.farOodAuroc >= 0.96,
    };

    return {
      holdoutVersion,
      quantization: quant,
      modelRelPath: repoRel(modelPath),
      modelSha256,
      baselineGpuUsedMib,
      peakProcessVramMib,
      peakGpuUsedMib,
      calibratorSummary: {
        fitWallClockMs,
        globalTemperature: calibrator.globalTemperature,
        languageTemperatures: calibrator.languageTemperatures,
        sampleEceBefore: calibrator.sampleEceBefore,
        sampleEceAfterOof: calibrator.sampleEceAfterOof,
        conformalAlpha: 0.1,
        conformalCoverageTest: Number((confCovered / Math.max(1, testScored.length)).toFixed(4)),
      },
      testOverall: {
        count: testScored.length,
        accuracy: Number(testAcc.toFixed(4)),
        ece15: Number(computeECE(testProbs, testLabels, 15).toFixed(4)),
        brier: Number(computeBrierScore(testProbs, testLabels).toFixed(4)),
        idFalseOodRate64: Number(idFalseOodRate64.toFixed(4)),
        idFalseOodRate32: Number(idFalseOodRate32.toFixed(4)),
      },
      bySlice,
      domainHeaderComparison,
      sacAnalysis: {
        calSac1Delta005: { ...calSac1Global005, threshold: Number.isFinite(calSac1Global005.threshold) ? calSac1Global005.threshold : null },
        calSac1Delta010: { ...calSac1Global010, threshold: Number.isFinite(calSac1Global010.threshold) ? calSac1Global010.threshold : null },
        calSac1EnDelta010: { ...calSac1En, threshold: Number.isFinite(calSac1En.threshold) ? calSac1En.threshold : null },
        calSac1ArDelta010: { ...calSac1Ar, threshold: Number.isFinite(calSac1Ar.threshold) ? calSac1Ar.threshold : null },
        perLangSac1UpperBound95: {
          globalUpperErrorBound: testSac1Global005.upperErrorBound,
          globalCoverage: testSac1Global005.coverage,
          enUpperErrorBound: testSac1En.upperErrorBound,
          enCoverage: testSac1En.coverage,
          arUpperErrorBound: testSac1Ar.upperErrorBound,
          arCoverage: testSac1Ar.coverage,
        },
        testSac1Global005,
        testSac1Global010,
        testSac1EnAtGlobal005: testSac1En,
        testSac1ArAtGlobal005: testSac1Ar,
        calSac5En: { ...calSac5En, threshold: Number.isFinite(calSac5En.threshold) ? calSac5En.threshold : null },
        calSac5Ar: { ...calSac5Ar, threshold: Number.isFinite(calSac5Ar.threshold) ? calSac5Ar.threshold : null },
        testSac5En,
        testSac5Ar,
      },
      symmetry: {
        enComplementPairs: cohEn.length,
        arComplementPairs: cohAr.length,
        enCohErr: Number(enCohMean.toFixed(6)),
        arCohErr: Number(arCohMean.toFixed(6)),
        enPermPairs: permEn.length,
        arPermPairs: permAr.length,
        enPermTvd: Number((mean(permEn) ?? 0).toFixed(6)),
        arPermTvd: Number((mean(permAr) ?? 0).toFixed(6)),
        overallPermTvd: Number(permMean.toFixed(6)),
      },
      dialectsAndCodeSwitch: {
        count: dialectLabels.length,
        accuracy: Number(dialectAcc.toFixed(4)),
        ece15: Number(dialectEce.toFixed(4)),
        falseOodRate64: Number(dialectFalseOod.toFixed(4)),
      },
      oodEvaluation: {
        projectionMode: 'pca_residual',
        minEigenRatio: 0.05,
        oodCount: oodScored.length,
        dim64: {
          nearOodAuroc: Number(nearAuroc64.toFixed(4)),
          farOodAuroc: Number(farAuroc64.toFixed(4)),
          nearOodRecall: Number((nearRec64 / Math.max(1, nearD64.length)).toFixed(4)),
          farOodRecall: Number((farRec64 / Math.max(1, farD64.length)).toFixed(4)),
          idFalseOodRate: Number(idFalseOodRate64.toFixed(4)),
          thresholdTauGlobal: oodIndex64.thresholdTau,
          residualSigmaGlobal: oodIndex64.residualSigma ?? null,
          langTaus: {
            ar: oodIndex64.languageSubIndices?.ar?.thresholdTau ?? null,
            en: oodIndex64.languageSubIndices?.en?.thresholdTau ?? null,
          },
        },
        dim32: {
          nearOodAuroc: Number(nearAuroc32.toFixed(4)),
          farOodAuroc: Number(farAuroc32.toFixed(4)),
          nearOodRecall: Number((nearRec32 / Math.max(1, nearD32.length)).toFixed(4)),
          farOodRecall: Number((farRec32 / Math.max(1, farD32.length)).toFixed(4)),
          idFalseOodRate: Number(idFalseOodRate32.toFixed(4)),
          thresholdTauGlobal: oodIndex32.thresholdTau,
          residualSigmaGlobal: oodIndex32.residualSigma ?? null,
          langTaus: {
            ar: oodIndex32.languageSubIndices?.ar?.thresholdTau ?? null,
            en: oodIndex32.languageSubIndices?.en?.thresholdTau ?? null,
          },
        },
        externalEmbedder: extOod,
      },
      rowsReceipt: {
        path: repoRel(rowsPath),
        sha256: rowsSha,
        count: evalRows.length,
      },
      gates,
      oodVariantDiagnostics,
      passed: Object.values(gates).every(Boolean),
    };
  } finally {
    await srv.stop();
  }
}

async function runHoldoutVersionB2(
  version: HoldoutVersion,
  quants: readonly QuantKey[],
  checkDomainSensitivity: boolean,
  gitSha: string,
) {
  const resolved = resolveHoldoutVersion(version);
  const calItemsShared = loadJsonl<W10B2Row>(path.join(resolved.dir, 'cal.jsonl'));
  const testItemsShared = loadJsonl<W10B2Row>(path.join(resolved.dir, 'test.jsonl'));
  const oodItemsShared = loadJsonl<W10B2Row>(path.join(resolved.dir, 'ood.jsonl'));
  const extOod = await computeExternalEmbedderOod(calItemsShared, testItemsShared, oodItemsShared);
  const results: Record<string, unknown> = {};
  let maxVram = 0;
  for (const q of quants) {
    const res = await runQuantB2(q, checkDomainSensitivity, extOod, version, resolved.dir);
    results[q] = res;
    maxVram = Math.max(maxVram, res.peakGpuUsedMib);
  }

  const q4 = results['q4_0'] as { modelSha256?: string; gates?: Record<string, boolean>; passed?: boolean } | undefined;
  return {
    schemaVersion: 1,
    suiteId: 'W10-B2',
    holdoutVersion: version,
    holdoutDirRel: repoRel(resolved.dir),
    holdoutLockfileRel: resolved.lockfilePathRel,
    holdoutLockfileSealed: resolved.sealed,
    generatedAtUtc: new Date().toISOString(),
    gitSha,
    modelSha256: q4?.modelSha256 ?? sha256File(path.join(REPO_ROOT, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf')),
    holdoutLockfileSha256: resolved.lockfileSha256,
    wanEgressBytes: 0,
    cloudSpendUsd: 0,
    peakVramMib: maxVram,
    bonferroniLttConfig: {
      method: 'fixed_grid_bonferroni_ltt',
      candidateGridSize: 20,
      minZeroErrorSamples5PctAtDelta010: 104,
      minZeroErrorSamples1PctAtDelta010: 528,
      minZeroErrorSamples1PctAtDelta005: 597,
    },
    quantizations: results,
    perRowReceipts: Object.fromEntries(
      Object.entries(results).map(([q, r]) => [q, (r as { rowsReceipt: unknown }).rowsReceipt]),
    ),
    passGates: Object.fromEntries(
      Object.entries(results).map(([q, r]) => [q, (r as { passed: boolean }).passed]),
    ),
    overallPassed: Object.values(results).every((r) => (r as { passed: boolean }).passed),
  };
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  let quants: QuantKey[] = ['q4_0', 'q8_0'];
  let checkDomainSensitivity = true;
  let holdoutSelection: HoldoutVersionSelection = 'both';
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--quants' && argv[i + 1]) {
      quants = argv[i + 1]!.split(',').map((s) => s.trim() as QuantKey);
      i += 1;
    } else if (argv[i] === '--no-domain-check') {
      checkDomainSensitivity = false;
    } else if (argv[i] === '--holdout-version' && argv[i + 1]) {
      const val = argv[i + 1]!.trim();
      if (val !== 'v1' && val !== 'v2' && val !== 'both') {
        throw new Error(`Invalid --holdout-version "${val}"; expected v1, v2, or both.`);
      }
      holdoutSelection = val;
      i += 1;
    }
  }

  const gitSha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
  const versionsToRun: HoldoutVersion[] =
    holdoutSelection === 'both' ? ['v1', 'v2'] : [holdoutSelection];

  const versionReports: Partial<Record<HoldoutVersion, Awaited<ReturnType<typeof runHoldoutVersionB2>>>> = {};
  for (const ver of versionsToRun) {
    const rep = await runHoldoutVersionB2(ver, quants, checkDomainSensitivity, gitSha);
    versionReports[ver] = rep;
    const verPath = path.join(OUT_DIR, `w10-b2-extended-audit-${ver}.json`);
    writeJsonWithSha256(verPath, rep);
  }

  const primaryReport = versionReports.v2 ?? versionReports.v1!;
  const combinedReport =
    holdoutSelection === 'both'
      ? {
          ...primaryReport,
          holdoutVersion: 'both' as const,
          canonicalHoldoutVersion: 'v2' as const,
          peakVramMib: Math.max(versionReports.v1?.peakVramMib ?? 0, versionReports.v2?.peakVramMib ?? 0),
          holdoutVersions: {
            v1: versionReports.v1,
            v2: versionReports.v2,
          },
        }
      : primaryReport;

  const outPath = path.join(OUT_DIR, 'w10-b2-extended-audit.json');
  const outSha = writeJsonWithSha256(outPath, combinedReport);
  console.log(
    JSON.stringify(
      {
        receiptPath: repoRel(outPath),
        receiptSha256: outSha,
        holdoutSelection,
        passGates: combinedReport.passGates,
        v1OverallPassed: versionReports.v1?.overallPassed ?? null,
        v2OverallPassed: versionReports.v2?.overallPassed ?? null,
        overallPassed: combinedReport.overallPassed,
      },
      null,
      2,
    ),
  );
}

main().catch((err) => {
  console.error('❌ [run-wave10-b2]', err);
  process.exit(1);
});
