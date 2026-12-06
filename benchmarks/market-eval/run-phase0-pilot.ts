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
  loadV63Calibrator,
  runCleanRoomAnyJevSuite,
  runJDecisionLocalSuite,
  startLocalLlamaServer,
  SYMMETRIC_MAX_STATE_CHARS,
} from './local-runners.ts';
import {
  applyCalibratorToPredictions,
  computeSuiteMetrics,
  fitCalibratorFromPredictions,
} from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SuiteMetrics } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DATA_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core');
const PRED_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions');
const OUT_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'phase0-decisionpivot-pilot.json',
);

function loadJsonl(filePath: string): ExternalDecisionItem[] {
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as ExternalDecisionItem);
}

function loadOrRunJsonl(cacheFile: string): ModelPredictionRow[] | null {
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

function evaluateBothModes(
  modelLabel: string,
  devRows: readonly ModelPredictionRow[],
  testRows: readonly ModelPredictionRow[],
): {
  readonly zeroShot: SuiteMetrics;
  readonly devCalibrated: SuiteMetrics;
  readonly calibrateTimeMs: number;
} {
  const zeroShot = computeSuiteMetrics({
    modelLabel,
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
    modelLabel,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest,
    devRows: calDev,
    useCalibrated: true,
  });
  return { zeroShot, devCalibrated, calibrateTimeMs };
}

async function main(): Promise<void> {
  const envFileIdx = process.argv.indexOf('--env-file');
  const envFile = envFileIdx >= 0 ? process.argv[envFileIdx + 1] : undefined;

  const devCalAll = loadJsonl(path.join(DATA_DIR, 'dev_cal.jsonl'));
  const phase0Items = loadJsonl(path.join(DATA_DIR, 'phase0_pilot.jsonl'));
  fs.mkdirSync(PRED_DIR, { recursive: true });
  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });

  const v63Cal = loadV63Calibrator();
  let peakVramMib = 0;

  // 1) J-Decision 4B (v6.3-s1 LoRA): Row 1 Raw + Row 2 highAssurance
  let jRawDev = loadOrRunJsonl(path.join(PRED_DIR, 'dp_devcal_jdec_raw.jsonl'));
  let jRawTest = loadOrRunJsonl(path.join(PRED_DIR, 'dp_phase0_jdec_raw.jsonl'));
  let jHaDev = loadOrRunJsonl(path.join(PRED_DIR, 'dp_devcal_jdec_ha.jsonl'));
  let jHaTest = loadOrRunJsonl(path.join(PRED_DIR, 'dp_phase0_jdec_ha.jsonl'));

  if (!jRawDev || !jRawTest || !jHaDev || !jHaTest) {
    const srv = await startLocalLlamaServer({
      name: 'phase0-jdec',
      loraPath: path.join(REPO_ROOT, '.j-decision', 'models', 'gemma-4-e4b-rlcd-lora-v6.3-s1.gguf'),
      ctxSize: 12288,
      gpuLayers: 99,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);
    try {
      if (!jRawDev) {
        const res = await runJDecisionLocalSuite({
          items: devCalAll,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: 'j-decision-4b-raw',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jRawDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_devcal_jdec_raw.jsonl'), jRawDev);
      }
      if (!jRawTest) {
        const res = await runJDecisionLocalSuite({
          items: phase0Items,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: 'j-decision-4b-raw',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jRawTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_phase0_jdec_raw.jsonl'), jRawTest);
      }
      if (!jHaDev) {
        const res = await runJDecisionLocalSuite({
          items: devCalAll,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jHaDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_devcal_jdec_ha.jsonl'), jHaDev);
      }
      if (!jHaTest) {
        const res = await runJDecisionLocalSuite({
          items: phase0Items,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jHaTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_phase0_jdec_ha.jsonl'), jHaTest);
      }
    } finally {
      await srv.stop();
    }
  }

  // 2) Clean-room AnyJev-1pass & AnyJev-Full on identical base E4B (NO LoRA)
  let aj1Dev = loadOrRunJsonl(path.join(PRED_DIR, 'dp_devcal_anyjev_1pass.jsonl'));
  let aj1Test = loadOrRunJsonl(path.join(PRED_DIR, 'dp_phase0_anyjev_1pass.jsonl'));
  let ajFullDev = loadOrRunJsonl(path.join(PRED_DIR, 'dp_devcal_anyjev_full.jsonl'));
  let ajFullTest = loadOrRunJsonl(path.join(PRED_DIR, 'dp_phase0_anyjev_full.jsonl'));

  if (!aj1Dev || !aj1Test || !ajFullDev || !ajFullTest) {
    const srv = await startLocalLlamaServer({
      name: 'phase0-anyjev',
      ctxSize: 12288,
      gpuLayers: 99,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);
    try {
      if (!aj1Dev) {
        const res = await runCleanRoomAnyJevSuite({
          items: devCalAll,
          socketPath: srv.socketPath,
          mode: '1pass',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        aj1Dev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_devcal_anyjev_1pass.jsonl'), aj1Dev);
      }
      if (!aj1Test) {
        const res = await runCleanRoomAnyJevSuite({
          items: phase0Items,
          socketPath: srv.socketPath,
          mode: '1pass',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        aj1Test = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_phase0_anyjev_1pass.jsonl'), aj1Test);
      }
      if (!ajFullDev) {
        const res = await runCleanRoomAnyJevSuite({
          items: devCalAll,
          socketPath: srv.socketPath,
          mode: 'full',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        ajFullDev = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_devcal_anyjev_full.jsonl'), ajFullDev);
      }
      if (!ajFullTest) {
        const res = await runCleanRoomAnyJevSuite({
          items: phase0Items,
          socketPath: srv.socketPath,
          mode: 'full',
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        ajFullTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'dp_phase0_anyjev_full.jsonl'), ajFullTest);
      }
    } finally {
      await srv.stop();
    }
  }

  // Also compute out-of-the-box v6.3-s1 transfer calibrator (zero target-domain calibration)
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

  const row1Raw = evaluateBothModes('j-decision-4b-raw', jRawDev, jRawTest);
  const row1V63Transfer = computeSuiteMetrics({
    modelLabel: 'j-decision-4b-raw-v63cal-transfer',
    modeLabel: 'zero_shot',
    testRows: jRawV63OobTest,
    devRows: jRawV63OobDev,
    useCalibrated: false,
  });
  const row2Ha = evaluateBothModes('j-decision-4b-high-assurance', jHaDev, jHaTest);
  const row3Aj1 = evaluateBothModes('anyjev-1pass-e4b-cleanroom', aj1Dev, aj1Test);
  const row3AjFull = evaluateBothModes('anyjev-full-e4b-cleanroom', ajFullDev, ajFullTest);

  const row1PairAcc = row1Raw.zeroShot.pairAccuracy ?? 0;
  const ajFullPairAcc = row3AjFull.zeroShot.pairAccuracy ?? 0;
  const phase0AbortReasons: string[] = [];
  if (row1PairAcc < 0.48) {
    phase0AbortReasons.push(
      `Row 1 PairAcc ${(row1PairAcc * 100).toFixed(2)}% < 48.00% hard abort threshold.`,
    );
  }
  if (ajFullPairAcc - row1PairAcc > 0.02) {
    phase0AbortReasons.push(
      `Row 1 PairAcc ${(row1PairAcc * 100).toFixed(2)}% trails AnyJev-Full ${(ajFullPairAcc * 100).toFixed(2)}% by > 2.0 pp.`,
    );
  }
  const hardAbortTriggered = phase0AbortReasons.length > 0;

  // Run bounded <= $10 USD Gemini diagnostic slice on the exact same 500 Phase 0 groups
  // (using a stratified 260-item dev_cal slice for dev_cal calibration + SAC fitting).
  const keyRing = resolveGeminiKeyRing(envFile);
  const devSliceByFamily = new Map<string, ExternalDecisionItem[]>();
  for (const item of devCalAll) {
    const arr = devSliceByFamily.get(item.family) ?? [];
    if (arr.length < 20) arr.push(item);
    devSliceByFamily.set(item.family, arr);
  }
  const diagDevSlice = Array.from(devSliceByFamily.values()).flat();
  const runSpend = { usd: 0, maxUsd: 10.0 };

  const geminiDiagnostic: Record<string, unknown> = {};

  const runGeminiModel = async (
    label: string,
    kind: 'decision1' | 'flash' | 'pro',
    testItems: readonly ExternalDecisionItem[],
    devItems: readonly ExternalDecisionItem[],
  ): Promise<void> => {
    const devCache = path.join(PRED_DIR, `dp_diag_dev_${label}.jsonl`);
    const testCache = path.join(PRED_DIR, `dp_phase0_${label}.jsonl`);
    let devRows = loadOrRunJsonl(devCache);
    let testRows = loadOrRunJsonl(testCache);

    const scoreFn = (it: ExternalDecisionItem): Promise<ModelPredictionRow> => {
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
      devRows = await mapWithConcurrency(devItems, 8, scoreFn);
      saveJsonl(devCache, devRows);
    }
    if (!testRows) {
      testRows = await mapWithConcurrency(testItems, 8, scoreFn);
      saveJsonl(testCache, testRows);
    }
    geminiDiagnostic[label] = evaluateBothModes(label, devRows, testRows);
  };

  await runGeminiModel('gemini-decision-1', 'decision1', phase0Items, diagDevSlice);
  await runGeminiModel('gemini-3-flash-preview', 'flash', phase0Items, diagDevSlice);
  // Bounded Pro diagnostic slice: first 200 contrast groups (~460 items) to stay well under $10 diagnostic cap
  const proGroups = new Set<string>();
  const proPhase0Slice: ExternalDecisionItem[] = [];
  for (const it of phase0Items) {
    const gid = it.groupId ?? it.id;
    if (!proGroups.has(gid) && proGroups.size >= 200) continue;
    proGroups.add(gid);
    proPhase0Slice.push(it);
  }
  await runGeminiModel('gemini-3.1-pro-preview-200grp', 'pro', proPhase0Slice, diagDevSlice);

  const summary = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    suite: 'decisionpivot_core_phase0_pilot',
    phase0ContrastGroups: 500,
    phase0Items: phase0Items.length,
    devCalItems: devCalAll.length,
    peakVramMib,
    hardAbortTriggered,
    phase0AbortReasons,
    localModels: {
      row1_jDecision4bRaw: row1Raw,
      row1_jDecision4bV63CalTransfer: row1V63Transfer,
      row2_jDecision4bHighAssurance: row2Ha,
      row3a_anyjev1passE4b: row3Aj1,
      row3b_anyjevFullE4b: row3AjFull,
    },
    geminiDiagnosticSlice: geminiDiagnostic,
    diagnosticRunSpendUsd: runSpend.usd,
    cumulativeSpendLedger: readSpendLedger(),
  };

  const outJson = JSON.stringify(summary, null, 2) + '\n';
  fs.writeFileSync(OUT_PATH, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${OUT_PATH}.sha256`, `${sha}  phase0-decisionpivot-pilot.json\n`, 'utf8');
  process.stdout.write(
    `Phase 0 Pilot complete: hardAbort=${hardAbortTriggered} Row1_PairAcc=${(row1PairAcc * 100).toFixed(2)}% AnyJevFull_PairAcc=${(ajFullPairAcc * 100).toFixed(2)}% diagSpend=$${runSpend.usd.toFixed(4)}\n`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
