#!/usr/bin/env node
/**
 * Wave 3.3a Non-Clobbering Local Pilot Gate Evaluator (`$0` Cloud APIs, `0.0 B` WAN).
 *
 * Evaluates a candidate LoRA checkpoint over:
 *   1. DecisionPivot Core Phase 0 (500 contrast groups / 1,227 items + 1,949 dev_cal)
 *      in canonical `raw_single_pass` (`highAssurance: false`) with K-bucket breakdown
 *      AND separate `K > 62` `highAssurance: true` diagnostic.
 *   2. JEVal EN paired stratified slice (408 dev_cal / 1,020 eval_test) in `raw_single_pass`.
 *   3. Optional 7-metric Wave 3.3a Hard Stop Gate check when `--ar-en-summary`,
 *      `--ood-summary`, and `--parity-receipt` are supplied.
 *
 * Never modifies Wave 2.7C caches or results.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { runJDecisionLocalSuite, startLocalLlamaServer, SYMMETRIC_MAX_STATE_CHARS } from './local-runners.ts';
import { applyCalibratorToPredictions, computeSuiteMetrics, fitCalibratorFromPredictions } from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SuiteMetrics } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

interface CliArgs {
  readonly loraPath: string;
  readonly tag: string;
  readonly outPath: string;
  readonly oodIndexPath?: string;
  readonly arEnSummaryPath?: string;
  readonly oodSummaryPath?: string;
  readonly parityReceiptPath?: string;
  readonly maxStateChars: number;
  readonly ctxSize: number;
  readonly gateProfile: 'wave33a' | 'wave33c';
}

function parseCliArgs(argv: readonly string[]): CliArgs {
  let loraPath = '';
  let tag = 'wave33a-e4b-pilot';
  let outPath = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave-3.3a-pilot-eval.json');
  let oodIndexPath: string | undefined;
  let arEnSummaryPath: string | undefined;
  let oodSummaryPath: string | undefined;
  let parityReceiptPath: string | undefined;
  let maxStateChars = SYMMETRIC_MAX_STATE_CHARS;
  let ctxSize = 12288;
  let gateProfile: 'wave33a' | 'wave33c' = 'wave33a';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--lora' && next) {
      loraPath = path.resolve(next);
      i += 1;
    } else if (arg === '--tag' && next) {
      tag = next;
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else if (arg === '--ood-index' && next) {
      oodIndexPath = path.resolve(next);
      i += 1;
    } else if (arg === '--ar-en-summary' && next) {
      arEnSummaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--ood-summary' && next) {
      oodSummaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--parity-receipt' && next) {
      parityReceiptPath = path.resolve(next);
      i += 1;
    } else if (arg === '--max-state-chars' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 1024) {
        throw new Error(`Invalid --max-state-chars "${next}"`);
      }
      maxStateChars = parsed;
      i += 1;
    } else if (arg === '--ctx-size' && next) {
      const parsed = Number(next);
      if (!Number.isInteger(parsed) || parsed < 2048) {
        throw new Error(`Invalid --ctx-size "${next}"`);
      }
      ctxSize = parsed;
      i += 1;
    } else if (arg === '--gate-profile' && (next === 'wave33a' || next === 'wave33c')) {
      gateProfile = next;
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete flag: ${String(arg)}`);
    }
  }
  if (!loraPath) {
    throw new Error('--lora <path/to/adapter.gguf> is required');
  }
  return {
    loraPath,
    tag,
    outPath,
    maxStateChars,
    ctxSize,
    gateProfile,
    ...(oodIndexPath !== undefined ? { oodIndexPath } : {}),
    ...(arEnSummaryPath !== undefined ? { arEnSummaryPath } : {}),
    ...(oodSummaryPath !== undefined ? { oodSummaryPath } : {}),
    ...(parityReceiptPath !== undefined ? { parityReceiptPath } : {}),
  };
}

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
      pairAccuracy: zeroShot.pairAccuracy,
      ece15: zeroShot.ece15,
      latencyP50Ms: zeroShot.latencyP50Ms,
    };
  }
  return out;
}

function repoRel(p: string): string {
  const rel = path.relative(REPO_ROOT, p);
  return rel.startsWith('..') ? path.basename(p) : rel;
}

async function main(): Promise<void> {
  const args = parseCliArgs(process.argv.slice(2));
  const predDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache', 'predictions', args.tag);
  fs.mkdirSync(predDir, { recursive: true });
  fs.mkdirSync(path.dirname(args.outPath), { recursive: true });

  const dpDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core');
  const jevalDir = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'jeval');

  const dpDevAll = loadJsonl(path.join(dpDir, 'dev_cal.jsonl'));
  const dpPhase0 = loadJsonl(path.join(dpDir, 'phase0_pilot.jsonl'));

  const jevalDevSlice = buildStratifiedSubset(loadJsonl(path.join(jevalDir, 'dev_cal.jsonl')), 12);
  const jevalTestSlice = buildStratifiedSubset(loadJsonl(path.join(jevalDir, 'eval_test.jsonl')), 30);
  const jevalDevKgt62 = jevalDevSlice.filter((it) => it.optionKeys.length > 62);
  const jevalTestKgt62 = jevalTestSlice.filter((it) => it.optionKeys.length > 62);

  // NOTE: Never apply an AR-EN OOD index to unrelated JEVal EN tasks (causes false cross-domain abstentions).
  void args.oodIndexPath;
  const ctxTag = args.maxStateChars !== SYMMETRIC_MAX_STATE_CHARS ? `_c${args.maxStateChars}` : '';

  let peakVramMib = 0;

  let dpDevRows = loadOrNull(path.join(predDir, `dp_devcal_raw${ctxTag}.jsonl`));
  let dpTestRows = loadOrNull(path.join(predDir, `dp_phase0_raw${ctxTag}.jsonl`));
  let jevalKgt62HaDev = loadOrNull(path.join(predDir, `jeval_dev_kgt62_ha${ctxTag}.jsonl`));
  let jevalKgt62HaTest = loadOrNull(path.join(predDir, `jeval_test_kgt62_ha${ctxTag}.jsonl`));
  let jevalDevRows = loadOrNull(path.join(predDir, `jeval_dev_slice_raw${ctxTag}.jsonl`));
  let jevalTestRows = loadOrNull(path.join(predDir, `jeval_test_slice_raw${ctxTag}.jsonl`));

  if (!dpDevRows || !dpTestRows || !jevalKgt62HaDev || !jevalKgt62HaTest || !jevalDevRows || !jevalTestRows) {
    const srv = await startLocalLlamaServer({
      name: `pilot-${args.tag}`,
      loraPath: args.loraPath,
      ctxSize: args.ctxSize,
      gpuLayers: 99,
    });
    peakVramMib = Math.max(peakVramMib, srv.peakVramMib);
    try {
      if (!dpDevRows) {
        const res = await runJDecisionLocalSuite({
          items: dpDevAll,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          maxStateChars: args.maxStateChars,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        dpDevRows = res.rows;
        saveJsonl(path.join(predDir, `dp_devcal_raw${ctxTag}.jsonl`), dpDevRows);
      }
      if (!dpTestRows) {
        const res = await runJDecisionLocalSuite({
          items: dpPhase0,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          maxStateChars: args.maxStateChars,
          progressEvery: 250,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        dpTestRows = res.rows;
        saveJsonl(path.join(predDir, `dp_phase0_raw${ctxTag}.jsonl`), dpTestRows);
      }
      if (!jevalKgt62HaDev) {
        const res = await runJDecisionLocalSuite({
          items: jevalDevKgt62,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: `${args.tag}-jeval-kgt62-ha`,
          maxStateChars: args.maxStateChars,
          progressEvery: 50,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalKgt62HaDev = res.rows;
        saveJsonl(path.join(predDir, `jeval_dev_kgt62_ha${ctxTag}.jsonl`), jevalKgt62HaDev);
      }
      if (!jevalKgt62HaTest) {
        const res = await runJDecisionLocalSuite({
          items: jevalTestKgt62,
          socketPath: srv.socketPath,
          highAssurance: true,
          modelLabel: `${args.tag}-jeval-kgt62-ha`,
          maxStateChars: args.maxStateChars,
          progressEvery: 50,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalKgt62HaTest = res.rows;
        saveJsonl(path.join(predDir, `jeval_test_kgt62_ha${ctxTag}.jsonl`), jevalKgt62HaTest);
      }
      if (!jevalDevRows) {
        const res = await runJDecisionLocalSuite({
          items: jevalDevSlice,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          maxStateChars: args.maxStateChars,
          progressEvery: 200,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalDevRows = res.rows;
        saveJsonl(path.join(predDir, `jeval_dev_slice_raw${ctxTag}.jsonl`), jevalDevRows);
      }
      if (!jevalTestRows) {
        const res = await runJDecisionLocalSuite({
          items: jevalTestSlice,
          socketPath: srv.socketPath,
          highAssurance: false,
          modelLabel: args.tag,
          maxStateChars: args.maxStateChars,
          progressEvery: 200,
        });
        peakVramMib = Math.max(peakVramMib, res.peakVramMib);
        jevalTestRows = res.rows;
        saveJsonl(path.join(predDir, `jeval_test_slice_raw${ctxTag}.jsonl`), jevalTestRows);
      }
    } finally {
      await srv.stop();
    }
  }

  const dpMetrics = evaluateBothModes(args.tag, dpDevRows, dpTestRows);
  const dpKBuckets = computeKBucketBreakdown(args.tag, dpDevRows, dpTestRows);

  const jevalMetrics = evaluateBothModes(args.tag, jevalDevRows, jevalTestRows);
  const jevalKBuckets = computeKBucketBreakdown(`${args.tag}:jeval`, jevalDevRows, jevalTestRows);
  const jevalKgt62HaMetrics =
    jevalKgt62HaTest.length > 0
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

  let stopGate: Record<string, unknown> | null = null;
  if (args.arEnSummaryPath && args.oodSummaryPath && args.parityReceiptPath) {
    const arEn = JSON.parse(fs.readFileSync(args.arEnSummaryPath, 'utf8')) as {
      overall: { accuracy: number; ece15: number; permutationTvd: number; conformalCoverage?: number | null };
    };
    const ood = JSON.parse(fs.readFileSync(args.oodSummaryPath, 'utf8')) as {
      metrics?: {
        aggregate?: { whitenedDistanceAuroc?: number };
        en?: { whitenedDistanceAuroc?: number };
        ar?: { whitenedDistanceAuroc?: number };
      };
      pureDetectorOnly?: { overall?: { auroc?: number }; en?: { auroc?: number }; ar?: { auroc?: number } };
    };
    const parity = JSON.parse(fs.readFileSync(args.parityReceiptPath, 'utf8')) as {
      maxKl: number;
      tokenizerExactMatchRate: number;
    };

    const jevalAcc = jevalMetrics.zeroShot.accuracy;
    const dpPairAcc = dpMetrics.zeroShot.pairAccuracy ?? 0;
    const arEnAcc = arEn.overall.accuracy;
    const arEnEce = arEn.overall.ece15;
    const permTvd = arEn.overall.permutationTvd;
    const conformalCov = arEn.overall.conformalCoverage ?? 0;
    const oodAurocEn = ood.metrics?.en?.whitenedDistanceAuroc ?? ood.pureDetectorOnly?.en?.auroc ?? 0;
    const oodAurocAr = ood.metrics?.ar?.whitenedDistanceAuroc ?? ood.pureDetectorOnly?.ar?.auroc ?? 0;
    const oodAurocMin = Math.min(oodAurocEn, oodAurocAr);
    const maxKl = parity.maxKl;

    const checks: Record<string, { pass: boolean; [k: string]: unknown }> =
      args.gateProfile === 'wave33c'
        ? {
            jevalEnAccGe68: { observed: jevalAcc, threshold: 0.68, pass: jevalAcc >= 0.68 },
            arEnAccGe91_5: { observed: arEnAcc, threshold: 0.915, pass: arEnAcc >= 0.915 },
            arEnEceLe0035: { observed: arEnEce, threshold: 0.035, pass: arEnEce <= 0.035 },
            permTvdLe0025: { observed: permTvd, threshold: 0.025, pass: permTvd <= 0.025 },
            conformalCoverageGe90: { observed: conformalCov, threshold: 0.90, pass: conformalCov >= 0.90 },
            nativeOodAurocGe0985: {
              observedEn: oodAurocEn,
              observedAr: oodAurocAr,
              observedMin: oodAurocMin,
              threshold: 0.985,
              pass: oodAurocMin >= 0.985,
            },
            parityMaxKlLe0010: {
              observed: maxKl,
              tokenizerExactMatchRate: parity.tokenizerExactMatchRate,
              threshold: 0.010,
              pass: maxKl <= 0.010 && parity.tokenizerExactMatchRate === 1.0,
            },
          }
        : {
            jevalEnAccGe64: { observed: jevalAcc, threshold: 0.64, pass: jevalAcc >= 0.64 },
            decisionPivotPairAccGe35: { observed: dpPairAcc, threshold: 0.35, pass: dpPairAcc >= 0.35 },
            arEnAccGe90: { observed: arEnAcc, threshold: 0.90, pass: arEnAcc >= 0.90 },
            nativeOodAurocGe0975: {
              observedEn: oodAurocEn,
              observedAr: oodAurocAr,
              observedMin: oodAurocMin,
              threshold: 0.975,
              pass: oodAurocMin >= 0.975,
            },
            arEnEceLe0045: { observed: arEnEce, threshold: 0.045, pass: arEnEce <= 0.045 },
            permTvdLe0030: { observed: permTvd, threshold: 0.030, pass: permTvd <= 0.030 },
            parityMaxKlLe0020: {
              observed: maxKl,
              tokenizerExactMatchRate: parity.tokenizerExactMatchRate,
              threshold: 0.020,
              pass: maxKl <= 0.020 && parity.tokenizerExactMatchRate === 1.0,
            },
          };
    const allPassed = Object.values(checks).every((c) => c.pass);
    stopGate = {
      profile: args.gateProfile,
      verdict: allPassed ? 'PILOT_GATE_PASS_READY_FOR_CEO_3_3B_REVIEW' : 'HARD_STOP_GATE_TRIGGERED',
      allPassed,
      checks,
    };
  }

  const report = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    wave: `${args.gateProfile}-pilot`,
    gateProfile: args.gateProfile,
    evaluationMode: 'raw_single_pass',
    maxStateChars: args.maxStateChars,
    ctxSize: args.ctxSize,
    tag: args.tag,
    loraRelPath: repoRel(args.loraPath),
    loraSha256: crypto.createHash('sha256').update(fs.readFileSync(args.loraPath)).digest('hex'),
    peakVramMib,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    decisionPivotPhase0: {
      phase0Items: dpPhase0.length,
      devCalItems: dpDevAll.length,
      overall: dpMetrics,
      byKBucketRaw: dpKBuckets,
    },
    jevalEnPairedSlice: {
      devCalItems: jevalDevSlice.length,
      evalTestItems: jevalTestSlice.length,
      oodIndexApplied: false,
      overall: jevalMetrics,
      byKBucketRaw: jevalKBuckets,
      kGt62HighAssuranceDiagnostic: {
        itemCount: jevalTestKgt62.length,
        metrics: jevalKgt62HaMetrics,
      },
      evidenceGrounded: jevalEv,
      latentSpecialist: jevalLat,
    },
    pilotStopGate: stopGate,
  };

  const outJson = JSON.stringify(report, null, 2) + '\n';
  fs.writeFileSync(args.outPath, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${args.outPath}.sha256`, `${sha}  ${path.basename(args.outPath)}\n`, 'utf8');
  process.stdout.write(
    `Wave 3.3a Pilot Eval complete: JEVal_ZS=${(jevalMetrics.zeroShot.accuracy * 100).toFixed(2)}% DP_PairAcc_ZS=${((dpMetrics.zeroShot.pairAccuracy ?? 0) * 100).toFixed(2)}% stopGate=${stopGate ? String(stopGate.verdict) : 'UNLINKED'}\n`,
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
