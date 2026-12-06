#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { applyStratifiedCalibration } from '../../packages/core/dist/index.js';
import {
  mapWithConcurrency,
  readSpendLedger,
  resolveGeminiKeyRing,
  scoreItemGeminiDecision1,
  scoreItemGeminiGenerative,
} from './gemini-client.ts';
import {
  loadOodIndex,
  loadV63Calibrator,
  runCleanRoomAnyJevSuite,
  runJDecisionLocalSuite,
  startLocalLlamaServer,
  SYMMETRIC_MAX_STATE_CHARS,
} from './local-runners.ts';
import {
  applyCalibratorToPredictions,
  computeSuiteMetrics,
  evaluateCascade,
  fitCalibratorFromPredictions,
} from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SuiteMetrics } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DATA_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'jeval');
const PRED_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions');
const OUT_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'jeval-en-summary.json',
);

function loadJsonl(filePath: string): ExternalDecisionItem[] {
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as ExternalDecisionItem);
}

function loadOrNull(cacheFile: string): ModelPredictionRow[] | null {
  if (!fs.existsSync(cacheFile)) return null;
  return fs
    .readFileSync(cacheFile, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as ModelPredictionRow);
}

function saveJsonl(cacheFile: string, rows: readonly ModelPredictionRow[]): void {
  fs.mkdirSync(path.dirname(cacheFile), { recursive: true });
  fs.writeFileSync(cacheFile, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
}

function summarizeBySubtrack(
  label: string,
  devRows: readonly ModelPredictionRow[],
  testRows: readonly ModelPredictionRow[],
): {
  readonly overall: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics; calibrateTimeMs: number };
  readonly evidenceGrounded: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics };
  readonly latentSpecialist: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics };
} {
  const zeroShot = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'zero_shot',
    testRows,
    devRows,
    useCalibrated: false,
  });
  const t0 = performance.now();
  const cal = fitCalibratorFromPredictions(devRows);
  const calDev = applyCalibratorToPredictions(devRows, cal);
  const calTest = applyCalibratorToPredictions(testRows, cal);
  const calibrateTimeMs = performance.now() - t0;
  const devCalibrated = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest,
    devRows: calDev,
    useCalibrated: true,
  });

  const evDev = devRows.filter((r) => r.subtrack === 'evidence_grounded');
  const evTest = testRows.filter((r) => r.subtrack === 'evidence_grounded');
  const evCalDev = calDev.filter((r) => r.subtrack === 'evidence_grounded');
  const evCalTest = calTest.filter((r) => r.subtrack === 'evidence_grounded');

  const latDev = devRows.filter((r) => r.subtrack === 'latent_specialist');
  const latTest = testRows.filter((r) => r.subtrack === 'latent_specialist');
  const latCalDev = calDev.filter((r) => r.subtrack === 'latent_specialist');
  const latCalTest = calTest.filter((r) => r.subtrack === 'latent_specialist');

  return {
    overall: { zeroShot, devCalibrated, calibrateTimeMs },
    evidenceGrounded: {
      zeroShot: computeSuiteMetrics({
        modelLabel: `${label}:evidence`,
        modeLabel: 'zero_shot',
        testRows: evTest,
        devRows: evDev,
        useCalibrated: false,
      }),
      devCalibrated: computeSuiteMetrics({
        modelLabel: `${label}:evidence`,
        modeLabel: 'dev_cal_calibrated',
        testRows: evCalTest,
        devRows: evCalDev,
        useCalibrated: true,
      }),
    },
    latentSpecialist: {
      zeroShot: computeSuiteMetrics({
        modelLabel: `${label}:latent`,
        modeLabel: 'zero_shot',
        testRows: latTest,
        devRows: latDev,
        useCalibrated: false,
      }),
      devCalibrated: computeSuiteMetrics({
        modelLabel: `${label}:latent`,
        modeLabel: 'dev_cal_calibrated',
        testRows: latCalTest,
        devRows: latCalDev,
        useCalibrated: true,
      }),
    },
  };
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

async function main(): Promise<void> {
  const envFileIdx = process.argv.indexOf('--env-file');
  const envFile = envFileIdx >= 0 ? process.argv[envFileIdx + 1] : undefined;

  const devAll = loadJsonl(path.join(DATA_DIR, 'dev_cal.jsonl'));
  const testAll = loadJsonl(path.join(DATA_DIR, 'eval_test.jsonl'));
  const v63Cal = loadV63Calibrator();
  const oodIndex = loadOodIndex();
  let peakVramMib = 0;

  const gemDevSlice = buildStratifiedSubset(devAll, 12); // ~550 dev items
  const gemTestSlice = buildStratifiedSubset(testAll, 30); // ~1,410 eval_test items across all EN subtasks

  // 1) Local J-Decision 4B Raw over FULL JEVal EN (1,309 dev_cal + 5,231 eval_test),
  //    plus Row 2 highAssurance over paired stratified slice
  let jRawDev = loadOrNull(path.join(PRED_DIR, 'jeval_dev_jdec_raw.jsonl'));
  let jRawTest = loadOrNull(path.join(PRED_DIR, 'jeval_test_jdec_raw.jsonl'));
  let jHaDev = loadOrNull(path.join(PRED_DIR, 'jeval_dev_slice_jdec_ha.jsonl'));
  let jHaTest = loadOrNull(path.join(PRED_DIR, 'jeval_test_slice_jdec_ha.jsonl'));

  if (!jRawDev || !jRawTest || !jHaDev || !jHaTest) {
    const srv = await startLocalLlamaServer({
      name: 'jeval-jdec',
      loraPath: path.join(REPO_ROOT, '.j-decision', 'models', 'gemma-4-e4b-rlcd-lora-v6.3-s1.gguf'),
      ctxSize: 12288,
      gpuLayers: 99,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);
    try {
      if (!jRawDev) {
        const res = await runJDecisionLocalSuite({
          items: devAll,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: 'j-decision-4b-raw',
          oodIndex,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jRawDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_dev_jdec_raw.jsonl'), jRawDev);
      }
      if (!jRawTest) {
        const res = await runJDecisionLocalSuite({
          items: testAll,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: 'j-decision-4b-raw',
          oodIndex,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jRawTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_test_jdec_raw.jsonl'), jRawTest);
      }
      if (!jHaDev) {
        const res = await runJDecisionLocalSuite({
          items: gemDevSlice,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
          oodIndex,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jHaDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_dev_slice_jdec_ha.jsonl'), jHaDev);
      }
      if (!jHaTest) {
        const res = await runJDecisionLocalSuite({
          items: gemTestSlice,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
          oodIndex,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jHaTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_test_slice_jdec_ha.jsonl'), jHaTest);
      }
    } finally {
      await srv.stop();
    }
  }

  // 2) Clean-room AnyJev-1pass & AnyJev-Full on identical base E4B (NO LoRA) on paired stratified slice
  let aj1Dev = loadOrNull(path.join(PRED_DIR, 'jeval_dev_slice_anyjev_1pass.jsonl'));
  let aj1Test = loadOrNull(path.join(PRED_DIR, 'jeval_test_slice_anyjev_1pass.jsonl'));
  let ajFullDev = loadOrNull(path.join(PRED_DIR, 'jeval_dev_slice_anyjev_full.jsonl'));
  let ajFullTest = loadOrNull(path.join(PRED_DIR, 'jeval_test_slice_anyjev_full.jsonl'));

  if (!aj1Dev || !aj1Test || !ajFullDev || !ajFullTest) {
    const srv = await startLocalLlamaServer({
      name: 'jeval-anyjev',
      ctxSize: 12288,
      gpuLayers: 99,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);
    try {
      if (!aj1Dev) {
        const res = await runCleanRoomAnyJevSuite({
          items: gemDevSlice,
          socketPath: srv.socketPath,
          mode: '1pass',
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        aj1Dev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_dev_slice_anyjev_1pass.jsonl'), aj1Dev);
      }
      if (!aj1Test) {
        const res = await runCleanRoomAnyJevSuite({
          items: gemTestSlice,
          socketPath: srv.socketPath,
          mode: '1pass',
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        aj1Test = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_test_slice_anyjev_1pass.jsonl'), aj1Test);
      }
      if (!ajFullDev) {
        const res = await runCleanRoomAnyJevSuite({
          items: gemDevSlice,
          socketPath: srv.socketPath,
          mode: 'full',
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        ajFullDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_dev_slice_anyjev_full.jsonl'), ajFullDev);
      }
      if (!ajFullTest) {
        const res = await runCleanRoomAnyJevSuite({
          items: gemTestSlice,
          socketPath: srv.socketPath,
          mode: 'full',
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
          progressEvery: 300,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        ajFullTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'jeval_test_slice_anyjev_full.jsonl'), ajFullTest);
      }
    } finally {
      await srv.stop();
    }
  }

  // 3) Live Gemini Baselines on identical paired stratified JEVal EN slice
  const keyRing = resolveGeminiKeyRing(envFile);
  const runSpend = { usd: 0, maxUsd: 35.0 };

  const runGem = async (
    label: string,
    kind: 'decision1' | 'flash' | 'pro',
  ): Promise<{ dev: ModelPredictionRow[]; test: ModelPredictionRow[] }> => {
    const devCache = path.join(PRED_DIR, `jeval_dev_${label}.jsonl`);
    const testCache = path.join(PRED_DIR, `jeval_test_${label}.jsonl`);
    let devRows = loadOrNull(devCache);
    let testRows = loadOrNull(testCache);
    const fn = (it: ExternalDecisionItem): Promise<ModelPredictionRow> => {
      if (kind === 'decision1') {
        return scoreItemGeminiDecision1({
          item: it,
          keyRing,
          runSpendState: runSpend,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
        });
      }
      if (kind === 'flash') {
        return scoreItemGeminiGenerative({
          item: it,
          model: 'gemini-3-flash-preview',
          keyRing,
          runSpendState: runSpend,
          maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
        });
      }
      return scoreItemGeminiGenerative({
        item: it,
        model: 'gemini-3.1-pro-preview',
        keyRing,
        runSpendState: runSpend,
        maxStateChars: SYMMETRIC_MAX_STATE_CHARS,
      });
    };
    if (!devRows) {
      devRows = await mapWithConcurrency(gemDevSlice, 8, fn);
      saveJsonl(devCache, devRows);
    }
    if (!testRows) {
      testRows = await mapWithConcurrency(gemTestSlice, 8, fn);
      saveJsonl(testCache, testRows);
    }
    return { dev: devRows, test: testRows };
  };

  const dec1 = await runGem('gemini-decision-1', 'decision1');
  const flash = await runGem('gemini-3-flash-preview', 'flash');
  const pro = await runGem('gemini-3.1-pro-preview', 'pro');

  // Out-of-the-box v6.3 calibrator transfer on J-Decision 4B Raw
  const jRawV63OobTest = jRawTest.map((row) => {
    const logits = row.rawLogits ?? [];
    if (logits.length < 2) return row;
    const calRes = applyStratifiedCalibration(logits, row.language, row.primitive, v63Cal);
    let bestIdx = 0;
    for (let i = 1; i < calRes.probabilities.length; i++) {
      if ((calRes.probabilities[i] ?? 0) > (calRes.probabilities[bestIdx] ?? 0)) bestIdx = i;
    }
    const pk = row.optionKeys[bestIdx] ?? row.predKey;
    return {
      ...row,
      rawProbabilities: calRes.probabilities,
      predIndex: bestIdx,
      predKey: pk,
      correct: pk === row.gold,
    };
  });
  const jRawV63OobDev = jRawDev.map((row) => {
    const logits = row.rawLogits ?? [];
    if (logits.length < 2) return row;
    const calRes = applyStratifiedCalibration(logits, row.language, row.primitive, v63Cal);
    let bestIdx = 0;
    for (let i = 1; i < calRes.probabilities.length; i++) {
      if ((calRes.probabilities[i] ?? 0) > (calRes.probabilities[bestIdx] ?? 0)) bestIdx = i;
    }
    const pk = row.optionKeys[bestIdx] ?? row.predKey;
    return {
      ...row,
      rawProbabilities: calRes.probabilities,
      predIndex: bestIdx,
      predKey: pk,
      correct: pk === row.gold,
    };
  });

  // Paired subset metrics (exact same gemTestSlice IDs for fair head-to-head + cascade)
  const pairedIdSet = new Set(gemTestSlice.map((x) => x.id));
  const pairedDevIdSet = new Set(gemDevSlice.map((x) => x.id));

  const jRawDevCal = fitCalibratorFromPredictions(jRawDev);
  const jRawTestCalibrated = applyCalibratorToPredictions(jRawTest, jRawDevCal);

  const cascadeRawZeroShot = evaluateCascade({
    s1Label: 'j-decision-4b-raw-zeroshot',
    s2Label: pro.test[0]?.modelUsed ?? 'gemini-3.1-pro-preview',
    s1Rows: jRawTest.filter((r) => pairedIdSet.has(r.id)),
    s2Rows: pro.test,
    useCalibratedS1: false,
    useOodAbstain: false,
  });
  const cascadeRawCalibrated = evaluateCascade({
    s1Label: 'j-decision-4b-raw-devcal',
    s2Label: pro.test[0]?.modelUsed ?? 'gemini-3.1-pro-preview',
    s1Rows: jRawTestCalibrated.filter((r) => pairedIdSet.has(r.id)),
    s2Rows: pro.test,
    useCalibratedS1: true,
    useOodAbstain: false,
  });

  const summary = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    suite: 'jeval_en',
    fullCounts: { devCal: devAll.length, evalTest: testAll.length },
    pairedGeminiSliceCounts: { devCal: gemDevSlice.length, evalTest: gemTestSlice.length },
    peakVramMib,
    fullEvalTestLocal: {
      row1_jDecision4bRaw: summarizeBySubtrack('j-decision-4b-raw', jRawDev, jRawTest),
      row1_jDecision4bV63CalTransfer: summarizeBySubtrack(
        'j-decision-4b-raw-v63cal-transfer',
        jRawV63OobDev,
        jRawV63OobTest,
      ),
    },
    pairedSliceHeadToHead: {
      row1_jDecision4bRaw: summarizeBySubtrack(
        'j-decision-4b-raw',
        jRawDev.filter((r) => pairedDevIdSet.has(r.id)),
        jRawTest.filter((r) => pairedIdSet.has(r.id)),
      ),
      row2_jDecision4bHighAssurance: summarizeBySubtrack('j-decision-4b-ha', jHaDev, jHaTest),
      row3a_anyjev1passE4b: summarizeBySubtrack('anyjev-1pass-e4b-cleanroom', aj1Dev, aj1Test),
      row3b_anyjevFullE4b: summarizeBySubtrack('anyjev-full-e4b-cleanroom', ajFullDev, ajFullTest),
      row4a_geminiFlash: summarizeBySubtrack(
        flash.test[0]?.modelUsed ?? 'gemini-3.8-flash',
        flash.dev,
        flash.test,
      ),
      row4b_geminiProAnchor: summarizeBySubtrack(
        pro.test[0]?.modelUsed ?? 'gemini-3.1-pro-preview',
        pro.dev,
        pro.test,
      ),
      row5_geminiDecision1: summarizeBySubtrack('gemini-decision-1', dec1.dev, dec1.test),
    },
    escalationCascadeToPro: {
      zeroShot: cascadeRawZeroShot,
      devCalibrated: cascadeRawCalibrated,
    },
    runSpendUsd: runSpend.usd,
    cumulativeSpendLedger: readSpendLedger(),
  };

  const outJson = JSON.stringify(summary, null, 2) + '\n';
  fs.writeFileSync(OUT_PATH, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${OUT_PATH}.sha256`, `${sha}  jeval-en-summary.json\n`, 'utf8');
  process.stdout.write(
    `JEVal EN complete: Row1_Full_Acc=${(summary.fullEvalTestLocal.row1_jDecision4bRaw.overall.zeroShot.accuracy * 100).toFixed(2)}% Row1_Slice_Acc=${(summary.pairedSliceHeadToHead.row1_jDecision4bRaw.overall.zeroShot.accuracy * 100).toFixed(2)}% AjFull_Slice_Acc=${(summary.pairedSliceHeadToHead.row3b_anyjevFullE4b.overall.zeroShot.accuracy * 100).toFixed(2)}% spend=$${runSpend.usd.toFixed(4)}\n`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
