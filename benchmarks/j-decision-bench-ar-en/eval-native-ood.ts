#!/usr/bin/env node
/**
 * Wave 2.2 / 2.4B Live Leak-Free `'native_hidden_state'` OOD Evaluator (`POST /v1/decisions`)
 *
 * Extracts final-prefix penultimate hidden states and decision option logits across all
 * N=1,200 sealed items (`cal=300`, `test=700`, `ood=200`) using prompt-neutralized inputs
 * (`domain: undefined`, `questionId: 'q'`), fits per-language 5-fold CV Whitened Mahalanobis
 * Ball-Tree indices (deterministic 128D sparse JL projection + Python SHA-256 parity
 * cross-check), fits `cal`-only Stage-2 temperature + Split Conformal (`alpha=0.10`),
 * reports BOTH:
 *   (a) pure whitened-distance AUROC & pure OOD recall / ID FA (EN, AR, aggregate)
 *   (b) combined (OOD + Conformal) abstention, conformal coverage & singleton rate
 * plus entropy/energy diagnostics, verifies live `DecisionEngine` integration, and writes
 * path-leak-free receipts + `.sha256` sidecars.
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  applyEpistemicDiscount,
  applyStratifiedCalibration,
  buildConformalPredictionSet,
  compileQuestionPrompt,
  computeBinaryAUROC,
  computeCanonicalSha256,
  createDecisionEngine,
  DEFAULT_SPARSE_JL_SEED,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  logSumExp,
  projectVectorSparseJl,
  softmax,
  WhitenedMahalanobisBallTree,
  type CalibrationSample,
  type ConformalCalibrationSample,
  type PromptTemplateFormat,
  type SplitConformalArtifact,
  type StratifiedTemperatureCalibrator,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend } from '../../packages/llama-cpp/dist/index.js';
import { buildQuestionSpec } from './run-bench.ts';
import { parseBenchmarkJsonl, type BenchmarkItem, type BenchmarkLanguage } from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(SCRIPT_DIR, '../..');
const DATASET_DIR = path.join(SCRIPT_DIR, 'dataset');

interface CliArgs {
  readonly socketPath: string;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly ngl: number;
  readonly projectionDim: number;
  readonly cvFolds: number;
  readonly minLangSamples: number;
  readonly verifyPythonParity: boolean;
  readonly promptTemplate: PromptTemplateFormat;
  readonly midLayerIndex?: number;
  readonly allowUnverifiedLocal: boolean;
  readonly saveOodIndexPath?: string;
  readonly saveDiagPath?: string;
  readonly outPath: string;
}

interface ExtractedItemOutput {
  readonly vector: readonly number[];
  readonly rawLogits: readonly number[];
  readonly optionKeys: readonly string[];
  readonly numericLevels?: readonly number[];
  readonly labelIndex?: number;
}

function parseArgs(argv: readonly string[]): CliArgs {
  let socketPath = '';
  let modelId = '';
  let modelSha256 = '';
  let ngl = 0;
  let projectionDim = 128;
  let cvFolds = 5;
  let minLangSamples = 20;
  let verifyPythonParity = false;
  let promptTemplate: PromptTemplateFormat = 'raw';
  let midLayerIndex: number | undefined;
  let allowUnverifiedLocal = false;
  let saveOodIndexPath: string | undefined;
  let saveDiagPath: string | undefined;
  let outPath = '';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next;
      i += 1;
    } else if (arg === '--model-sha256' && next) {
      modelSha256 = next;
      i += 1;
    } else if (arg === '--ngl' && next) {
      ngl = Number(next);
      i += 1;
    } else if (arg === '--projection-dim' && next) {
      projectionDim = Number(next);
      i += 1;
    } else if (arg === '--cv-folds' && next) {
      cvFolds = Number(next);
      i += 1;
    } else if (arg === '--min-lang-samples' && next) {
      minLangSamples = Number(next);
      i += 1;
    } else if (arg === '--verify-python-parity') {
      verifyPythonParity = true;
    } else if (arg === '--prompt-template' && next) {
      if (next !== 'raw' && next !== 'chatml' && next !== 'gemma_turn' && next !== 'k2_horizon') {
        throw new Error(
          `Invalid --prompt-template "${next}"; expected raw, chatml, gemma_turn, or k2_horizon.`,
        );
      }
      promptTemplate = next;
      i += 1;
    } else if (arg === '--mid-layer-index' && next) {
      midLayerIndex = Number(next);
      if (!Number.isInteger(midLayerIndex) || midLayerIndex < -1) {
        throw new Error(`Invalid --mid-layer-index "${next}"; expected integer >= -1.`);
      }
      i += 1;
    } else if (arg === '--allow-unverified-local') {
      allowUnverifiedLocal = true;
    } else if (arg === '--save-ood-index' && next) {
      saveOodIndexPath = path.resolve(next);
      i += 1;
    } else if (arg === '--save-diag' && next) {
      saveDiagPath = path.resolve(next);
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!socketPath || !modelId || !modelSha256 || !outPath) {
    throw new Error(
      'Required flags: --socket <sock> --model-id <id> --model-sha256 <hex> --out <file.json>',
    );
  }

  return {
    socketPath,
    modelId,
    modelSha256,
    ngl,
    projectionDim,
    cvFolds,
    minLangSamples,
    verifyPythonParity,
    promptTemplate,
    ...(midLayerIndex !== undefined ? { midLayerIndex } : {}),
    allowUnverifiedLocal,
    ...(saveOodIndexPath !== undefined ? { saveOodIndexPath } : {}),
    ...(saveDiagPath !== undefined ? { saveDiagPath } : {}),
    outPath,
  };
}

function normalizeUnit(v: readonly number[]): Float64Array {
  const out = new Float64Array(v.length);
  let normSq = 0;
  for (let i = 0; i < v.length; i++) {
    const val = v[i]!;
    out[i] = val;
    normSq += val * val;
  }
  const inv = normSq > 0 ? 1 / Math.sqrt(normSq) : 0;
  for (let i = 0; i < v.length; i++) {
    out[i] = out[i]! * inv;
  }
  return out;
}

function minCosineDistanceToTrain(
  query: Float64Array,
  train: readonly Float64Array[],
): number {
  let maxDot = -1;
  const dim = query.length;
  for (let i = 0; i < train.length; i++) {
    const t = train[i]!;
    let dot = 0;
    for (let d = 0; d < dim; d++) {
      dot += query[d]! * t[d]!;
    }
    if (dot > maxDot) maxDot = dot;
  }
  return Math.max(0, 1 - maxDot);
}

function computeNormalizedEntropy(probs: readonly number[]): number {
  const k = probs.length;
  if (k <= 1) return 0;
  let ent = 0;
  for (const p of probs) {
    if (p > 1e-12) {
      ent -= p * Math.log(p);
    }
  }
  return ent / Math.log(k);
}

interface ItemDiagnosticSummary {
  readonly whitenedDistance: number;
  readonly rawCosineDist: number;
  readonly projCosineDist: number;
  readonly entropyNorm: number;
  readonly freeEnergy: number;
  readonly isOod: boolean;
  readonly combinedAbstained: boolean;
  readonly covered?: boolean;
  readonly isSingleton: boolean;
}

function evaluateSingleItem(
  item: BenchmarkItem,
  ext: ExtractedItemOutput,
  tree: WhitenedMahalanobisBallTree,
  calibrator: StratifiedTemperatureCalibrator,
  conformal: SplitConformalArtifact,
  calUnitByLang: Readonly<Record<BenchmarkLanguage, readonly Float64Array[]>>,
  calProjUnitByLang: Readonly<Record<BenchmarkLanguage, readonly Float64Array[]>>,
  projectionDim: number,
): ItemDiagnosticSummary {
  const q = tree.queryNearest(ext.vector, 'native_hidden_state', item.language);
  const rawCosineDist = minCosineDistanceToTrain(normalizeUnit(ext.vector), calUnitByLang[item.language]);
  const projCosineDist = minCosineDistanceToTrain(
    normalizeUnit(projectVectorSparseJl(ext.vector, projectionDim, DEFAULT_SPARSE_JL_SEED)),
    calProjUnitByLang[item.language],
  );

  const calRes = applyStratifiedCalibration(ext.rawLogits, item.language, item.primitive, calibrator);
  const discounted = q.gamma > 0 ? applyEpistemicDiscount(calRes.probabilities, q.gamma) : calRes.probabilities;
  const confRes = buildConformalPredictionSet({
    probabilities: discounted,
    optionKeys: ext.optionKeys,
    language: item.language,
    questionType: item.primitive,
    quantiles: conformal,
    ...(ext.numericLevels !== undefined ? { numericLevels: ext.numericLevels } : {}),
  });

  const combinedAbstained = q.isOod || !confRes.isSingleton;
  const expectedStr = item.expectedAnswer !== undefined ? String(item.expectedAnswer) : undefined;
  const covered =
    expectedStr !== undefined && item.split !== 'ood'
      ? confRes.conformalSet.includes(expectedStr)
      : undefined;

  const rawProbs = softmax(ext.rawLogits);
  return {
    whitenedDistance: q.distance,
    rawCosineDist,
    projCosineDist,
    entropyNorm: computeNormalizedEntropy(rawProbs),
    freeEnergy: -logSumExp(ext.rawLogits),
    isOod: q.isOod,
    combinedAbstained,
    ...(covered !== undefined ? { covered } : {}),
    isSingleton: confRes.isSingleton,
  };
}

function computeSubsetOodMetrics(
  tree: WhitenedMahalanobisBallTree,
  calibrator: StratifiedTemperatureCalibrator,
  conformal: SplitConformalArtifact,
  testItems: readonly BenchmarkItem[],
  testExts: readonly ExtractedItemOutput[],
  oodItems: readonly BenchmarkItem[],
  oodExts: readonly ExtractedItemOutput[],
  calUnitByLang: Readonly<Record<BenchmarkLanguage, readonly Float64Array[]>>,
  calProjUnitByLang: Readonly<Record<BenchmarkLanguage, readonly Float64Array[]>>,
  projectionDim: number,
  langFilter?: BenchmarkLanguage,
) {
  let idTotal = 0;
  let idPureAbstain = 0;
  let idCombinedAbstain = 0;
  let idCovered = 0;
  let idSingleton = 0;

  let oodTotal = 0;
  let oodPureRecall = 0;
  let oodCombinedAbstain = 0;

  const scoresWhitened: number[] = [];
  const scoresRawCosine: number[] = [];
  const scoresProjCosine: number[] = [];
  const scoresEntropy: number[] = [];
  const scoresEnergy: number[] = [];
  const labels: number[] = [];

  for (let i = 0; i < testItems.length; i++) {
    const item = testItems[i]!;
    if (langFilter !== undefined && item.language !== langFilter) continue;
    const d = evaluateSingleItem(
      item,
      testExts[i]!,
      tree,
      calibrator,
      conformal,
      calUnitByLang,
      calProjUnitByLang,
      projectionDim,
    );
    idTotal += 1;
    if (d.isOod) idPureAbstain += 1;
    if (d.combinedAbstained) idCombinedAbstain += 1;
    if (d.covered) idCovered += 1;
    if (d.isSingleton) idSingleton += 1;

    scoresWhitened.push(d.whitenedDistance);
    scoresRawCosine.push(d.rawCosineDist);
    scoresProjCosine.push(d.projCosineDist);
    scoresEntropy.push(d.entropyNorm);
    scoresEnergy.push(d.freeEnergy);
    labels.push(0);
  }

  for (let i = 0; i < oodItems.length; i++) {
    const item = oodItems[i]!;
    if (langFilter !== undefined && item.language !== langFilter) continue;
    const d = evaluateSingleItem(
      item,
      oodExts[i]!,
      tree,
      calibrator,
      conformal,
      calUnitByLang,
      calProjUnitByLang,
      projectionDim,
    );
    oodTotal += 1;
    if (d.isOod) oodPureRecall += 1;
    if (d.combinedAbstained) oodCombinedAbstain += 1;

    scoresWhitened.push(d.whitenedDistance);
    scoresRawCosine.push(d.rawCosineDist);
    scoresProjCosine.push(d.projCosineDist);
    scoresEntropy.push(d.entropyNorm);
    scoresEnergy.push(d.freeEnergy);
    labels.push(1);
  }

  return {
    idItems: idTotal,
    oodItems: oodTotal,
    idFalseAbstentionRate: Number((idPureAbstain / Math.max(1, idTotal)).toFixed(4)),
    pureOodRecall: Number((oodPureRecall / Math.max(1, oodTotal)).toFixed(4)),
    combinedIdFalseAbstentionRate: Number((idCombinedAbstain / Math.max(1, idTotal)).toFixed(4)),
    combinedOodAbstentionRate: Number((oodCombinedAbstain / Math.max(1, oodTotal)).toFixed(4)),
    conformalCoverage: Number((idCovered / Math.max(1, idTotal)).toFixed(4)),
    conformalSingletonRate: Number((idSingleton / Math.max(1, idTotal)).toFixed(4)),
    whitenedDistanceAuroc: Number(computeBinaryAUROC(scoresWhitened, labels).toFixed(4)),
    rawFullDimCosineNnAuroc: Number(computeBinaryAUROC(scoresRawCosine, labels).toFixed(4)),
    projected128dCosineNnAuroc: Number(computeBinaryAUROC(scoresProjCosine, labels).toFixed(4)),
    normalizedEntropyAuroc: Number(computeBinaryAUROC(scoresEntropy, labels).toFixed(4)),
    freeEnergyAuroc: Number(computeBinaryAUROC(scoresEnergy, labels).toFixed(4)),
  };
}

async function extractNativeHiddenStates(
  backend: ReturnType<typeof createLlamaServerBackend>,
  items: readonly BenchmarkItem[],
  promptTemplate: PromptTemplateFormat,
): Promise<{ readonly items: readonly ExtractedItemOutput[]; readonly rawDim: number }> {
  const outputs: ExtractedItemOutput[] = [];
  let rawDim = 0;

  for (const item of items) {
    const { spec, optionKeys } = buildQuestionSpec(item);
    const compiled = compileQuestionPrompt({
      questionId: 'q',
      question: spec,
      context: { text: item.contextText, language: item.language },
      templateFormat: promptTemplate,
    });
    const res = await backend.nativeClient.scoreQuestion(compiled);
    const vec = res.pooledHiddenState;
    if (!vec || vec.length < 1) {
      throw new Error(`Missing penultimate_embedding for item ${item.id}`);
    }
    if (rawDim === 0) {
      rawDim = vec.length;
    } else if (vec.length !== rawDim) {
      throw new Error(`Inconsistent native hidden state dim (${vec.length} vs ${rawDim}) on ${item.id}`);
    }
    const rawLogits = compiled.options.map((o) => {
      const val = res.optionKeyLogits[o.key];
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        throw new Error(`Missing finite logit for option "${o.key}" on item ${item.id}`);
      }
      return val;
    });
    let labelIndex: number | undefined;
    if (item.split !== 'ood' && item.expectedAnswer !== undefined) {
      const idx = optionKeys.indexOf(String(item.expectedAnswer));
      if (idx >= 0) labelIndex = idx;
    }
    const numericLevels =
      compiled.questionType === 'score'
        ? compiled.options.map((o) => o.numericValue!)
        : undefined;

    outputs.push({
      vector: vec,
      rawLogits,
      optionKeys,
      ...(numericLevels !== undefined ? { numericLevels } : {}),
      ...(labelIndex !== undefined ? { labelIndex } : {}),
    });
  }

  return { items: outputs, rawDim };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const lockRes = verifyDatasetLockfile({ baseDir: SCRIPT_DIR, requireReadOnlyMode: true });
  if (!lockRes.ok) {
    throw new Error(`LOCKFILE verification failed: ${lockRes.errors.join('; ')}`);
  }

  const calParsed = parseBenchmarkJsonl(fs.readFileSync(path.join(DATASET_DIR, 'cal.jsonl'), 'utf8'));
  const testParsed = parseBenchmarkJsonl(fs.readFileSync(path.join(DATASET_DIR, 'test.jsonl'), 'utf8'));
  const oodParsed = parseBenchmarkJsonl(fs.readFileSync(path.join(DATASET_DIR, 'ood.jsonl'), 'utf8'));
  if (calParsed.errors.length + testParsed.errors.length + oodParsed.errors.length > 0) {
    throw new Error('Dataset parse error in sealed JSONL splits.');
  }

  const backend = createLlamaServerBackend({
    socketPath: args.socketPath,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    allowUnverifiedLocal: args.allowUnverifiedLocal,
    ...(args.midLayerIndex !== undefined ? { midLayerIndex: args.midLayerIndex } : {}),
    preferNativeEndpoint: true,
    returnPooledHiddenState: true,
    timeoutMs: 120_000,
  });

  try {
    const t0 = performance.now();
    const calExt = await extractNativeHiddenStates(backend, calParsed.items, args.promptTemplate);
    const testExt = await extractNativeHiddenStates(backend, testParsed.items, args.promptTemplate);
    const oodExt = await extractNativeHiddenStates(backend, oodParsed.items, args.promptTemplate);
    const extractMs = performance.now() - t0;

    const calLangs = calParsed.items.map((it) => it.language);
    const calVectors = calExt.items.map((x) => x.vector);
    const artifact = fitWhitenedOodIndex({
      vectors: calVectors,
      featureSource: 'native_hidden_state',
      languages: calLangs,
      minLanguageSamples: args.minLangSamples,
      thresholdCalibrationFolds: args.cvFolds,
      projectionDim: args.projectionDim,
      projectionSeed: DEFAULT_SPARSE_JL_SEED,
    });

    if (args.saveOodIndexPath !== undefined) {
      fs.mkdirSync(path.dirname(args.saveOodIndexPath), { recursive: true });
      fs.writeFileSync(args.saveOodIndexPath, JSON.stringify(artifact, null, 2) + '\n', 'utf8');
      const idxSha = sha256File(args.saveOodIndexPath);
      fs.writeFileSync(
        `${args.saveOodIndexPath}.sha256`,
        `${idxSha}  ${path.basename(args.saveOodIndexPath)}\n`,
        'utf8',
      );
    }

    let pythonParityVerified = false;
    if (args.verifyPythonParity) {
      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'j-decision-native-ood-'));
      try {
        const calJsonl = path.join(tmpDir, 'cal_vectors.jsonl');
        const outArtifact = path.join(tmpDir, 'py_ood.json');
        const lines = calVectors.map((vec, i) =>
          JSON.stringify({ id: calParsed.items[i]!.id, language: calLangs[i], embedding: vec }),
        );
        fs.writeFileSync(calJsonl, lines.join('\n') + '\n', 'utf8');
        execFileSync(
          'python3',
          [
            path.join(REPO_ROOT, 'training/build_whitened_ood_index.py'),
            '--input',
            calJsonl,
            '--feature-source',
            'native_hidden_state',
            '--min-language-samples',
            String(args.minLangSamples),
            '--threshold-cv-folds',
            String(args.cvFolds),
            '--projection-dim',
            String(args.projectionDim),
            '--projection-seed',
            String(DEFAULT_SPARSE_JL_SEED),
            '--out',
            outArtifact,
          ],
          { stdio: 'pipe' },
        );
        const pyDoc = JSON.parse(fs.readFileSync(outArtifact, 'utf8')) as { artifactSha256: string };
        if (pyDoc.artifactSha256 !== artifact.artifactSha256) {
          throw new Error(
            `Python<->TS OOD artifactSha256 mismatch: ${pyDoc.artifactSha256} vs ${artifact.artifactSha256}`,
          );
        }
        pythonParityVerified = true;
      } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true });
      }
    }

    // Fit cal-only Stage-2 temperature calibrator & per-language Split Conformal (alpha=0.10)
    const calSamples: CalibrationSample[] = calParsed.items.map((it, idx) => {
      const ext = calExt.items[idx]!;
      if (ext.labelIndex === undefined) {
        throw new Error(`Missing labelIndex on cal item ${it.id}`);
      }
      return {
        logits: ext.rawLogits,
        labelIndex: ext.labelIndex,
        language: it.language,
        questionType: it.primitive,
      };
    });
    const calibrator = fitStratifiedTemperatureCalibrator(calSamples);
    const calConfSamples: ConformalCalibrationSample[] = calSamples.map((s, idx) => ({
      probabilities: calibrator.oofProbabilities[idx]!,
      labelIndex: s.labelIndex,
      language: s.language,
    }));
    const conformal = fitSplitConformalQuantiles(calConfSamples, { alpha: 0.10, method: 'lac' });

    const tree = WhitenedMahalanobisBallTree.fromJSON(artifact);
    const calUnitByLang: Record<BenchmarkLanguage, Float64Array[]> = { en: [], ar: [] };
    const calProjUnitByLang: Record<BenchmarkLanguage, Float64Array[]> = { en: [], ar: [] };
    for (let i = 0; i < calParsed.items.length; i++) {
      const lang = calParsed.items[i]!.language;
      const v = calVectors[i]!;
      calUnitByLang[lang].push(normalizeUnit(v));
      calProjUnitByLang[lang].push(
        normalizeUnit(projectVectorSparseJl(v, args.projectionDim, DEFAULT_SPARSE_JL_SEED)),
      );
    }

    const aggregate = computeSubsetOodMetrics(
      tree,
      calibrator,
      conformal,
      testParsed.items,
      testExt.items,
      oodParsed.items,
      oodExt.items,
      calUnitByLang,
      calProjUnitByLang,
      args.projectionDim,
    );
    const enMetrics = computeSubsetOodMetrics(
      tree,
      calibrator,
      conformal,
      testParsed.items,
      testExt.items,
      oodParsed.items,
      oodExt.items,
      calUnitByLang,
      calProjUnitByLang,
      args.projectionDim,
      'en',
    );
    const arMetrics = computeSubsetOodMetrics(
      tree,
      calibrator,
      conformal,
      testParsed.items,
      testExt.items,
      oodParsed.items,
      oodExt.items,
      calUnitByLang,
      calProjUnitByLang,
      args.projectionDim,
      'ar',
    );

    if (args.saveDiagPath !== undefined) {
      const diagRows: Array<Record<string, unknown>> = [];
      const pushSplit = (items: readonly BenchmarkItem[], exts: readonly ExtractedItemOutput[]) => {
        for (let i = 0; i < items.length; i++) {
          const item = items[i]!;
          const ext = exts[i]!;
          const d = evaluateSingleItem(
            item,
            ext,
            tree,
            calibrator,
            conformal,
            calUnitByLang,
            calProjUnitByLang,
            args.projectionDim,
          );
          diagRows.push({
            id: item.id,
            split: item.split,
            language: item.language,
            slice: item.slice,
            primitive: item.primitive,
            ...d,
          });
        }
      };
      pushSplit(testParsed.items, testExt.items);
      pushSplit(oodParsed.items, oodExt.items);
      fs.mkdirSync(path.dirname(args.saveDiagPath), { recursive: true });
      fs.writeFileSync(args.saveDiagPath, JSON.stringify({ modelId: args.modelId, rows: diagRows }, null, 2) + '\n', 'utf8');
    }

    // Live DecisionEngine + NativeDecisionsClient + OodIndex smoke check (8 test + 8 ood)
    const engine = createDecisionEngine({
      backend,
      modelId: args.modelId,
      oodIndex: artifact,
      calibrator,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      promptTemplateFormat: args.promptTemplate,
    });
    await engine.init();
    const smokeItems = [...testParsed.items.slice(0, 8), ...oodParsed.items.slice(0, 8)];
    let smokeOodFeaturesObserved = 0;
    for (const item of smokeItems) {
      const { spec } = buildQuestionSpec(item);
      const evalRes = await engine.evaluate({
        context: { text: item.contextText, language: item.language },
        questions: { q: spec },
      });
      const oodInfo = evalRes.ood;
      if (oodInfo.featureSource === 'native_hidden_state' && Number.isFinite(oodInfo.distance)) {
        smokeOodFeaturesObserved += 1;
      }
    }

    const payload = {
      schemaVersion: 2 as const,
      status: 'COMPLETE' as const,
      modelId: args.modelId,
      modelSha256: args.modelSha256,
      ngl: args.ngl,
      featureSource: 'native_hidden_state' as const,
      promptNeutralized: true as const,
      promptTemplate: args.promptTemplate,
      ...(args.midLayerIndex !== undefined ? { midLayerIndex: args.midLayerIndex } : {}),
      rawHiddenDimension: calExt.rawDim,
      projectedDimension: args.projectionDim,
      projectionSeed: DEFAULT_SPARSE_JL_SEED,
      cvFolds: args.cvFolds,
      pythonParityVerified,
      extractionTotalMs: Number(extractMs.toFixed(1)),
      extractionMeanPerItemMs: Number((extractMs / 1200).toFixed(2)),
      indexSha256: artifact.artifactSha256,
      calibratorSha256: calibrator.artifactSha256,
      conformalSha256: conformal.artifactSha256,
      subIndices: {
        global: {
          shrinkageBeta: Number(artifact.shrinkageBeta.toFixed(6)),
          thresholdTau: Number(artifact.thresholdTau.toFixed(6)),
        },
        ...(artifact.languageSubIndices?.en
          ? {
              en: {
                shrinkageBeta: Number(artifact.languageSubIndices.en.shrinkageBeta.toFixed(6)),
                thresholdTau: Number(artifact.languageSubIndices.en.thresholdTau.toFixed(6)),
              },
            }
          : {}),
        ...(artifact.languageSubIndices?.ar
          ? {
              ar: {
                shrinkageBeta: Number(artifact.languageSubIndices.ar.shrinkageBeta.toFixed(6)),
                thresholdTau: Number(artifact.languageSubIndices.ar.thresholdTau.toFixed(6)),
              },
            }
          : {}),
      },
      metrics: {
        aggregate,
        en: enMetrics,
        ar: arMetrics,
      },
      wave21BaselineComparison: {
        baselineModel: 'google/embeddinggemma-2 (271M Q8_0)',
        baselineFeatureSource: 'external_embedder',
        baselineIdFalseAbstentionRate: 0.0543,
        baselinePureOodRecall: 0.13,
        baselineDistanceAuroc: 0.6382,
      },
      liveDecisionEngineSmokeVerified: smokeOodFeaturesObserved === smokeItems.length,
      outputTokensTotal: 0 as const,
      wanEgressBytes: 0 as const,
    };

    const fullDoc = {
      ...payload,
      receiptSha256: computeCanonicalSha256(payload),
    };

    fs.mkdirSync(path.dirname(args.outPath), { recursive: true });
    fs.writeFileSync(args.outPath, JSON.stringify(fullDoc, null, 2) + '\n', 'utf8');
    const fileSha = sha256File(args.outPath);
    fs.writeFileSync(`${args.outPath}.sha256`, `${fileSha}  ${path.basename(args.outPath)}\n`, 'utf8');

    console.log(JSON.stringify(fullDoc, null, 2));
  } finally {
    await backend.close();
  }
}

main().catch((err: unknown) => {
  console.error(`❌ [eval-native-ood] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
