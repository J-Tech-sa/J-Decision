#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  compileQuestionPrompt,
  createDecisionEngine,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend } from '../../packages/llama-cpp/dist/index.js';
import { parseBenchmarkJsonl, type BenchmarkItem } from '../j-decision-bench-ar-en/schema.ts';
import {
  mapWithConcurrency,
  readSpendLedger,
  resolveGeminiKeyRing,
  scoreItemGeminiDecision1,
  scoreItemGeminiGenerative,
} from './gemini-client.ts';
import {
  LOCAL_PATHS,
  runCleanRoomAnyJevSuite,
  runJDecisionLocalSuite,
  startLocalLlamaServer,
} from './local-runners.ts';
import {
  applyCalibratorToPredictions,
  computeSuiteMetrics,
  fitCalibratorFromPredictions,
  percentile,
} from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SuiteMetrics } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DATASET_DIR = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset');
const PRED_DIR = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions');
const OUT_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'ar-en-comparison.json',
);

function benchItemToExternal(item: BenchmarkItem): ExternalDecisionItem {
  let question: QuestionSpec;
  let optionKeys: string[];
  if (item.primitive === 'noul') {
    question = { type: 'noul', instructions: item.instructions };
    optionKeys = ['yes', 'no'];
  } else if (item.primitive === 'score') {
    const levels = item.levels ? [...item.levels] : [1, 2, 3, 4, 5];
    question = { type: 'score', instructions: item.instructions, levels };
    optionKeys = levels.map(String);
  } else {
    const options = item.options ?? {};
    question = { type: 'choice', instructions: item.instructions, options };
    optionKeys = Object.keys(options);
  }
  return {
    id: item.id,
    suite: 'j_decision_bench_ar_en',
    split: item.split,
    family: item.slice,
    language: item.language,
    groupId: item.pairId ?? null,
    state: item.contextText,
    questionId: 'q',
    question,
    optionKeys,
    gold: String(item.expectedAnswer ?? optionKeys[0]!),
    ...(item.expectedAbstain !== undefined ? { expectedAbstain: item.expectedAbstain } : {}),
  };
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

function summarizeByLanguage(
  label: string,
  calRows: readonly ModelPredictionRow[],
  testRows: readonly ModelPredictionRow[],
): {
  readonly overall: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics };
  readonly en: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics };
  readonly ar: { zeroShot: SuiteMetrics; devCalibrated: SuiteMetrics };
  readonly langGapPpZeroShot: number;
  readonly langGapPpCalibrated: number;
} {
  const calModel = fitCalibratorFromPredictions(calRows);
  const calDev = applyCalibratorToPredictions(calRows, calModel);
  const calTest = applyCalibratorToPredictions(testRows, calModel);

  const zeroOverall = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'zero_shot',
    testRows,
    devRows: calRows,
    useCalibrated: false,
  });
  const calOverall = computeSuiteMetrics({
    modelLabel: label,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest,
    devRows: calDev,
    useCalibrated: true,
  });

  const enZero = computeSuiteMetrics({
    modelLabel: `${label}:en`,
    modeLabel: 'zero_shot',
    testRows: testRows.filter((r) => r.language === 'en'),
    devRows: calRows.filter((r) => r.language === 'en'),
    useCalibrated: false,
  });
  const arZero = computeSuiteMetrics({
    modelLabel: `${label}:ar`,
    modeLabel: 'zero_shot',
    testRows: testRows.filter((r) => r.language === 'ar'),
    devRows: calRows.filter((r) => r.language === 'ar'),
    useCalibrated: false,
  });
  const enCal = computeSuiteMetrics({
    modelLabel: `${label}:en`,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest.filter((r) => r.language === 'en'),
    devRows: calDev.filter((r) => r.language === 'en'),
    useCalibrated: true,
  });
  const arCal = computeSuiteMetrics({
    modelLabel: `${label}:ar`,
    modeLabel: 'dev_cal_calibrated',
    testRows: calTest.filter((r) => r.language === 'ar'),
    devRows: calDev.filter((r) => r.language === 'ar'),
    useCalibrated: true,
  });

  return {
    overall: { zeroShot: zeroOverall, devCalibrated: calOverall },
    en: { zeroShot: enZero, devCalibrated: enCal },
    ar: { zeroShot: arZero, devCalibrated: arCal },
    langGapPpZeroShot: Math.abs(enZero.accuracy - arZero.accuracy) * 100,
    langGapPpCalibrated: Math.abs(enCal.accuracy - arCal.accuracy) * 100,
  };
}

async function measure10Q64QLatencyComparison(): Promise<{
  readonly jDecision4bNative10QP50Ms: number;
  readonly jDecision4bNative64QP50Ms: number;
  readonly anyJevFull10QP50Ms: number;
  readonly anyJevFull64QP50Ms: number;
  readonly ratio10Q: number;
  readonly ratio64Q: number;
}> {
  const makeContext = (idx: number, approxTokens: number): string => {
    const unit =
      'Enterprise compliance policy audit trail record: region Riyadh-1, local PDPL Art. 29 residency enforced, zero WAN egress permitted. ';
    const reps = Math.max(10, Math.floor((approxTokens * 4) / unit.length));
    return `[Batch-${idx}] ` + unit.repeat(reps);
  };
  const makeQuestions = (count: number): Record<string, QuestionSpec> => {
    const qs: Record<string, QuestionSpec> = {};
    for (let i = 0; i < count; i++) {
      qs[`q_${i}`] = {
        type: 'choice',
        instructions: `Determine policy routing bucket ${i} for the audit record above.`,
        options: {
          allow: 'Routine compliant local action',
          step_up: 'Requires operator review',
          block: 'Violates residency policy',
          escalate: 'Escalate to compliance officer',
        },
      };
    }
    return qs;
  };

  // 1) J-Decision 4B Native POST /v1/decisions
  const j10: number[] = [];
  const j64: number[] = [];
  const srvJ = await startLocalLlamaServer({
    name: 'lat-jdec',
    loraPath: LOCAL_PATHS.v63LoraGguf,
    ctxSize: 8192,
    gpuLayers: 99,
  });
  try {
    const backend = createLlamaServerBackend({
      socketPath: srvJ.socketPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      timeoutMs: 120_000,
    });
    const engine = createDecisionEngine({
      backend,
      promptTemplateFormat: 'gemma_turn',
      usePriorDebiasing: false,
      useBatch: true,
    });
    await engine.init();
    const qs10 = makeQuestions(10);
    const qs64 = makeQuestions(64);
    for (let b = 0; b < 5; b++) {
      const t0 = performance.now();
      await engine.evaluate({
        context: { text: makeContext(b, 1900), language: 'en' },
        questions: qs10,
      });
      j10.push(performance.now() - t0);
    }
    for (let b = 0; b < 3; b++) {
      const t0 = performance.now();
      await engine.evaluate({
        context: { text: makeContext(b + 100, 3800), language: 'en' },
        questions: qs64,
      });
      j64.push(performance.now() - t0);
    }
  } finally {
    await srvJ.stop();
  }

  // 2) Clean-Room AnyJev-Full (standard /completion, 4 cyclic rotations per question)
  const a10: number[] = [];
  const a64: number[] = [];
  const srvA = await startLocalLlamaServer({
    name: 'lat-anyjev',
    ctxSize: 8192,
    gpuLayers: 99,
  });
  try {
    const backend = createLlamaServerBackend({
      socketPath: srvA.socketPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: false,
      timeoutMs: 120_000,
    });
    const qs10 = Object.entries(makeQuestions(10));
    const qs64 = Object.entries(makeQuestions(64));

    const runAnyJevBatch = async (
      ctxText: string,
      qs: Array<[string, QuestionSpec]>,
    ): Promise<number> => {
      const t0 = performance.now();
      for (const [qid, qSpec] of qs) {
        for (let rot = 0; rot < 4; rot++) {
          const compiled = compileQuestionPrompt({
            questionId: qid,
            question: qSpec,
            context: { text: ctxText, language: 'en' },
            ...(rot > 0 ? { cyclicShift: rot } : {}),
            templateFormat: 'gemma_turn',
          });
          await backend.scorePass({
            prompt: compiled.prompt,
            gbnfGrammar: compiled.gbnfGrammar,
            candidateTokens: compiled.tokens,
            questionId: qid,
            kind: 'factual',
          });
        }
      }
      return performance.now() - t0;
    };

    for (let b = 0; b < 5; b++) {
      a10.push(await runAnyJevBatch(makeContext(b + 200, 1900), qs10));
    }
    for (let b = 0; b < 2; b++) {
      a64.push(await runAnyJevBatch(makeContext(b + 300, 3800), qs64));
    }
  } finally {
    await srvA.stop();
  }

  const j10p50 = percentile(j10.slice().sort((a, b) => a - b), 0.5);
  const j64p50 = percentile(j64.slice().sort((a, b) => a - b), 0.5);
  const a10p50 = percentile(a10.slice().sort((a, b) => a - b), 0.5);
  const a64p50 = percentile(a64.slice().sort((a, b) => a - b), 0.5);

  return {
    jDecision4bNative10QP50Ms: j10p50,
    jDecision4bNative64QP50Ms: j64p50,
    anyJevFull10QP50Ms: a10p50,
    anyJevFull64QP50Ms: a64p50,
    ratio10Q: a10p50 > 0 ? j10p50 / a10p50 : 1,
    ratio64Q: a64p50 > 0 ? j64p50 / a64p50 : 1,
  };
}

async function main(): Promise<void> {
  const envFileIdx = process.argv.indexOf('--env-file');
  const envFile = envFileIdx >= 0 ? process.argv[envFileIdx + 1] : undefined;

  const calParsed = parseBenchmarkJsonl(fs.readFileSync(path.join(DATASET_DIR, 'cal.jsonl'), 'utf8'));
  const testParsed = parseBenchmarkJsonl(fs.readFileSync(path.join(DATASET_DIR, 'test.jsonl'), 'utf8'));
  if (calParsed.errors.length > 0 || testParsed.errors.length > 0) {
    throw new Error(`Failed parsing AR-EN JSONL: ${calParsed.errors[0] ?? testParsed.errors[0]}`);
  }
  const calItems = calParsed.items.map(benchItemToExternal);
  const testItems = testParsed.items.map(benchItemToExternal);

  // Load official RUN-034 Raw Single-Pass summary from Wave 2.7B-final
  const run034Summary = JSON.parse(
    fs.readFileSync(
      path.join(
        REPO_ROOT,
        'benchmarks',
        'j-decision-bench-ar-en',
        'results',
        'wave-2.7b',
        'run-034-gemma-4-e4b-stage3-lora-v6.3-s1-raw',
        'bench-summary.json',
      ),
      'utf8',
    ),
  ) as Record<string, unknown>;

  // Row 2: J-Decision 4B v6.3-s1 highAssurance on cal + test
  let jHaCal = loadOrNull(path.join(PRED_DIR, 'aren_cal_jdec_ha.jsonl'));
  let jHaTest = loadOrNull(path.join(PRED_DIR, 'aren_test_jdec_ha.jsonl'));
  let aj1Cal = loadOrNull(path.join(PRED_DIR, 'aren_cal_anyjev_1pass.jsonl'));
  let aj1Test = loadOrNull(path.join(PRED_DIR, 'aren_test_anyjev_1pass.jsonl'));
  let ajFullCal = loadOrNull(path.join(PRED_DIR, 'aren_cal_anyjev_full.jsonl'));
  let ajFullTest = loadOrNull(path.join(PRED_DIR, 'aren_test_anyjev_full.jsonl'));

  if (!jHaCal || !jHaTest) {
    const srv = await startLocalLlamaServer({
      name: 'aren-jdec-ha',
      loraPath: LOCAL_PATHS.v63LoraGguf,
      ctxSize: 8192,
      gpuLayers: 99,
    });
    try {
      if (!jHaCal) {
        const res = await runJDecisionLocalSuite({
          items: calItems,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
        });
        jHaCal = res.rows;
        saveJsonl(path.join(PRED_DIR, 'aren_cal_jdec_ha.jsonl'), jHaCal);
      }
      if (!jHaTest) {
        const res = await runJDecisionLocalSuite({
          items: testItems,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: 'j-decision-4b-ha',
        });
        jHaTest = res.rows;
        saveJsonl(path.join(PRED_DIR, 'aren_test_jdec_ha.jsonl'), jHaTest);
      }
    } finally {
      await srv.stop();
    }
  }

  if (!aj1Cal || !aj1Test || !ajFullCal || !ajFullTest) {
    const srv = await startLocalLlamaServer({
      name: 'aren-anyjev',
      ctxSize: 8192,
      gpuLayers: 99,
    });
    try {
      if (!aj1Cal) {
        aj1Cal = (
          await runCleanRoomAnyJevSuite({ items: calItems, socketPath: srv.socketPath, mode: '1pass' })
        ).rows;
        saveJsonl(path.join(PRED_DIR, 'aren_cal_anyjev_1pass.jsonl'), aj1Cal);
      }
      if (!aj1Test) {
        aj1Test = (
          await runCleanRoomAnyJevSuite({ items: testItems, socketPath: srv.socketPath, mode: '1pass' })
        ).rows;
        saveJsonl(path.join(PRED_DIR, 'aren_test_anyjev_1pass.jsonl'), aj1Test);
      }
      if (!ajFullCal) {
        ajFullCal = (
          await runCleanRoomAnyJevSuite({ items: calItems, socketPath: srv.socketPath, mode: 'full' })
        ).rows;
        saveJsonl(path.join(PRED_DIR, 'aren_cal_anyjev_full.jsonl'), ajFullCal);
      }
      if (!ajFullTest) {
        ajFullTest = (
          await runCleanRoomAnyJevSuite({ items: testItems, socketPath: srv.socketPath, mode: 'full' })
        ).rows;
        saveJsonl(path.join(PRED_DIR, 'aren_test_anyjev_full.jsonl'), ajFullTest);
      }
    } finally {
      await srv.stop();
    }
  }

  // Gemini baselines on cal (300) + test (700)
  const keyRing = resolveGeminiKeyRing(envFile);
  const runSpend = { usd: 0, maxUsd: 20.0 };

  const runGem = async (
    label: string,
    kind: 'decision1' | 'flash' | 'pro',
  ): Promise<{ cal: ModelPredictionRow[]; test: ModelPredictionRow[] }> => {
    const calCache = path.join(PRED_DIR, `aren_cal_${label}.jsonl`);
    const testCache = path.join(PRED_DIR, `aren_test_${label}.jsonl`);
    let cRows = loadOrNull(calCache);
    let tRows = loadOrNull(testCache);
    const fn = (it: ExternalDecisionItem): Promise<ModelPredictionRow> => {
      if (kind === 'decision1') {
        return scoreItemGeminiDecision1({ item: it, keyRing, runSpendState: runSpend });
      }
      if (kind === 'flash') {
        return scoreItemGeminiGenerative({
          item: it,
          model: 'gemini-3-flash-preview',
          keyRing,
          runSpendState: runSpend,
        });
      }
      return scoreItemGeminiGenerative({
        item: it,
        model: 'gemini-3.1-pro-preview',
        keyRing,
        runSpendState: runSpend,
      });
    };
    if (!cRows) {
      cRows = await mapWithConcurrency(calItems, 8, fn);
      saveJsonl(calCache, cRows);
    }
    if (!tRows) {
      tRows = await mapWithConcurrency(testItems, 8, fn);
      saveJsonl(testCache, tRows);
    }
    return { cal: cRows, test: tRows };
  };

  const dec1 = await runGem('gemini-decision-1', 'decision1');
  const flash = await runGem('gemini-3-flash-preview', 'flash');
  const pro = await runGem('gemini-3.1-pro-preview', 'pro');

  const latencyBenchmark = await measure10Q64QLatencyComparison();

  const summary = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    suite: 'j_decision_bench_ar_en_in_domain_reference',
    inDomainNotice: 'J-Decision-Bench-AR-EN is in-domain to J-Decision task taxonomy; external suites are primary.',
    row1_run034OfficialSummary: run034Summary,
    row2_jDecision4bHighAssurance: summarizeByLanguage('j-decision-4b-ha', jHaCal, jHaTest),
    row3a_anyjev1passE4b: summarizeByLanguage('anyjev-1pass-e4b-cleanroom', aj1Cal, aj1Test),
    row3b_anyjevFullE4b: summarizeByLanguage('anyjev-full-e4b-cleanroom', ajFullCal, ajFullTest),
    row4a_geminiFlash: summarizeByLanguage(
      flash.test[0]?.modelUsed ?? 'gemini-2.5-flash',
      flash.cal,
      flash.test,
    ),
    row4b_geminiProAnchor: summarizeByLanguage(
      pro.test[0]?.modelUsed ?? 'gemini-3.1-pro-preview',
      pro.cal,
      pro.test,
    ),
    row5_geminiDecision1: summarizeByLanguage('gemini-decision-1', dec1.cal, dec1.test),
    latency10Q64QComparison: latencyBenchmark,
    runSpendUsd: runSpend.usd,
    cumulativeSpendLedger: readSpendLedger(),
  };

  const outJson = JSON.stringify(summary, null, 2) + '\n';
  fs.writeFileSync(OUT_PATH, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${OUT_PATH}.sha256`, `${sha}  ar-en-comparison.json\n`, 'utf8');
  process.stdout.write(`AR-EN comparison complete: spend=$${runSpend.usd.toFixed(4)}\n`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
