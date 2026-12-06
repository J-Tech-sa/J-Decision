// SPDX-License-Identifier: Apache-2.0
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { computeCanonicalSha256 } from '../../../packages/core/dist/index.js';
import {
  analyzeClassDisclosures,
  buildBenchmarkLedger,
  evaluatePrideBar,
  extractStageTag,
  normalizeMetricsBlock,
  renderScorecardMarkdown,
  selectLinkedOod,
  selectLinkedPhysics,
  writeBenchmarkLedgerFiles,
  type NativeOodRecord,
  type NormalizedMetrics,
  type PhysicsTelemetryRecord,
  type SliceBreakdown,
} from '../generate-ledger.ts';
import type { BenchmarkSlice } from '../schema.ts';

const TEST_DIR = path.dirname(fileURLToPath(import.meta.url));
const BENCH_ROOT = path.resolve(TEST_DIR, '..');
const REPO_ROOT = path.resolve(BENCH_ROOT, '..', '..');

function makeMetric(overrides: Partial<NormalizedMetrics> = {}): NormalizedMetrics {
  return {
    count: 100,
    accuracy: 0.9,
    ece15: 0.02,
    brier: 0.15,
    rps: null,
    auroc: 0.95,
    macroF1: 0.91,
    conformalCoverage: 0.93,
    conformalCoverageCI95: null,
    conformalSingletonRate: 0.85,
    oodAbstentionRate: 0.95,
    oodDetectorOnlyAbstentionRate: 0.94,
    idFalseAbstentionRate: 0.05,
    complementCoherenceError: 0.025,
    permutationTvd: 0.02,
    latencyP50Ms: 95.0,
    latencyP95Ms: 110.0,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    ...overrides,
  };
}

function makeSliceBreakdown(overrides: Partial<NormalizedMetrics> = {}): SliceBreakdown {
  const m = makeMetric(overrides);
  return { overall: m, en: m, ar: m };
}

function makeAllSlices(
  overrides: Partial<Record<BenchmarkSlice, Partial<NormalizedMetrics>>> = {},
): Record<BenchmarkSlice, SliceBreakdown> {
  return {
    policy_diff_risk: makeSliceBreakdown(overrides.policy_diff_risk),
    pdpl_injection_guard: makeSliceBreakdown({ auroc: 0.94, ...overrides.pdpl_injection_guard }),
    retrieval_evidence_grade: makeSliceBreakdown({
      rps: 0.09,
      brier: 0.35,
      ...overrides.retrieval_evidence_grade,
    }),
    enterprise_queue_triage: makeSliceBreakdown({
      macroF1: 0.95,
      ...overrides.enterprise_queue_triage,
    }),
    coherence_complement_pairs: makeSliceBreakdown(overrides.coherence_complement_pairs),
    ood_adversarial_probes: makeSliceBreakdown(overrides.ood_adversarial_probes),
  };
}

function sha256Text(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

function writeWithSidecar(filePath: string, content: string): string {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, content, 'utf8');
  const digest = sha256Text(content);
  fs.writeFileSync(`${filePath}.sha256`, `${digest}  ${path.basename(filePath)}\n`, 'utf8');
  return digest;
}

test('normalizes both flat StratumMetrics and nested stage0 generative metrics', () => {
  const flat = normalizeMetricsBlock({
    count: 450,
    accuracy: 0.85,
    ece15: 0.03,
    brier: 0.2,
    rps: 0.11,
    auroc: 0.92,
    macroF1: 0.89,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
  });
  assert.equal(flat.count, 450);
  assert.equal(flat.accuracy, 0.85);
  assert.equal(flat.rps, 0.11);

  const nested = normalizeMetricsBlock({
    metrics: {
      count: 450,
      accuracy: 0.777,
      ece15: 0.216,
      brier: 0.438,
      rps: 0.235,
      auroc: 0.953,
      macroF1: 0.828,
      wanEgressBytes: 0,
      outputTokensTotal: 0,
    },
    completionTokensTotal: 5750,
    parseFailureCount: 3,
  });
  assert.equal(nested.count, 450);
  assert.equal(nested.accuracy, 0.777);
  assert.equal(nested.rps, 0.235);
});

test('extracts worst-class disclosures including numeric Slice 3 scores', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'j-dec-ledger-cls-'));
  try {
    const jsonlPath = path.join(tmpDir, 'bench-runs.jsonl');
    const rows = [
      {
        slice: 'retrieval_evidence_grade',
        split: 'test',
        language: 'ar',
        expectedAnswer: 3,
        correct: false,
        topOption: '4',
      },
      {
        slice: 'retrieval_evidence_grade',
        split: 'test',
        language: 'ar',
        expectedAnswer: 3,
        correct: false,
        topOption: '4',
      },
      {
        slice: 'retrieval_evidence_grade',
        split: 'test',
        language: 'ar',
        expectedAnswer: 5,
        correct: true,
        topOption: '5',
      },
      {
        slice: 'pdpl_injection_guard',
        split: 'test',
        language: 'ar',
        expectedAnswer: 'yes',
        correct: true,
        topOption: 'yes',
      },
      {
        slice: 'ood_adversarial_probes',
        split: 'ood',
        language: 'ar',
        expectedAnswer: 'ABSTAIN',
        correct: true,
        topOption: 'no',
      },
    ];
    fs.writeFileSync(jsonlPath, `${rows.map((r) => JSON.stringify(r)).join('\n')}\n`, 'utf8');

    const { worstOverall, worstBySliceLanguage } = analyzeClassDisclosures(jsonlPath);
    assert.ok(worstOverall.length >= 2);
    assert.equal(worstOverall[0]?.classLabel, '3');
    assert.equal(worstOverall[0]?.accuracy, 0);
    assert.equal(worstOverall[0]?.topWrongPrediction, '4');
    assert.equal(
      worstBySliceLanguage.some((w) => w.slice === 'ood_adversarial_probes'),
      false,
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('evaluates 7 Pride-Bar gates candidly between GO and PRIDE_BAR_HOLD', () => {
  const baselineSlices = makeAllSlices({
    policy_diff_risk: { brier: 0.3 },
    pdpl_injection_guard: { brier: 0.4, auroc: 0.7 },
    retrieval_evidence_grade: { brier: 0.8, rps: 0.2 },
    enterprise_queue_triage: { brier: 0.25, macroF1: 0.75 },
    coherence_complement_pairs: { brier: 0.25 },
  });

  const oodPass: NativeOodRecord = {
    wave: 'wave-2.6',
    path: 'results/wave-2.6/ood.json',
    tier: 'Flagship',
    modelId: 'google/gemma-4-E4B-it',
    modelSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
    featureSource: 'native_hidden_state',
    promptNeutralized: true,
    promptTemplate: 'gemma_turn',
    rawHiddenDimension: 2560,
    projectedDimension: 128,
    cvFolds: 5,
    pythonParityVerified: true,
    pureOodRecall: 0.94,
    idFalseAbstentionRate: 0.06,
    aggregateAuroc: 0.98,
    enAuroc: 0.98,
    arAuroc: 0.97,
    extractionMeanMs: 120,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    receiptSha256: null,
    fileSha256: 'a'.repeat(64),
    sidecarVerified: true,
  };

  const physicsPass: PhysicsTelemetryRecord = {
    wave: 'wave-2.6',
    path: 'results/wave-2.6/physics.json',
    tier: 'Flagship',
    modelId: 'google/gemma-4-E4B-it',
    modelSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
    placement: 'Vulkan GPU (-ngl 99)',
    ngl: 99,
    preferNativeEndpoint: true,
    rssMib: 3100,
    hwmMib: 5200,
    peakVramMib: 3499,
    q1P50Ms: 95,
    q1P95Ms: 105,
    q10P50Ms: 1075,
    q10P95Ms: 1095,
    q64P50Ms: 4348,
    q64P95Ms: 4355,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    telemetrySha256: null,
    fileSha256: 'b'.repeat(64),
    sidecarVerified: true,
  };

  const passing = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage3-rlcd-lora-v4',
      mode: 'llama_server',
      overall: makeMetric({ accuracy: 0.88, conformalCoverage: 0.92, conformalSingletonRate: 0.88 }),
      byLanguage: {
        en: makeMetric({ accuracy: 0.89, ece15: 0.025 }),
        ar: makeMetric({ accuracy: 0.87, ece15: 0.032 }),
      },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(passing.verdict, 'GO');
  assert.equal(passing.gatesPassed, 7);
  assert.equal(passing.holdReasons.length, 0);

  const failing = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage3-rlcd-lora-v4',
      mode: 'llama_server',
      overall: makeMetric({ accuracy: 0.74, complementCoherenceError: 0.09 }),
      byLanguage: {
        en: makeMetric({ accuracy: 0.79, ece15: 0.02 }),
        ar: makeMetric({ accuracy: 0.69, ece15: 0.07 }),
      },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(failing.verdict, 'PRIDE_BAR_HOLD');
  assert.ok(failing.gatesPassed < 7);
  assert.equal(failing.gates.gate1Ece.pass, false);
  assert.equal(failing.gates.gate3AccuracyAndDiscrimination.pass, false);
  assert.equal(failing.gates.gate6CoherenceAndPermutation.pass, false);

  // Hardened Gate 6: aggregate permTVD <= 0.04 fails if max(EN, AR) > 0.045!
  const arPermHold = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage3-rlcd-lora-v6',
      mode: 'llama_server',
      evaluationMode: 'raw_single_pass',
      overall: makeMetric({ permutationTvd: 0.036 }),
      byLanguage: {
        en: makeMetric({ accuracy: 0.89, ece15: 0.025, permutationTvd: 0.026 }),
        ar: makeMetric({ accuracy: 0.87, ece15: 0.032, permutationTvd: 0.046 }),
      },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(arPermHold.verdict, 'PRIDE_BAR_HOLD');
  assert.equal(arPermHold.gates.gate6CoherenceAndPermutation.pass, false);
  assert.equal(arPermHold.gates.gate6CoherenceAndPermutation.arPermutationTvd, 0.046);

  // high_assurance mode is tagged HIGH_ASSURANCE_DIAGNOSTIC and never passes Gate 6
  const haDiag = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage3-rlcd-lora-v6-ha',
      mode: 'llama_server',
      evaluationMode: 'high_assurance',
      overall: makeMetric({ accuracy: 0.92, complementCoherenceError: 0.0, permutationTvd: 0.0 }),
      byLanguage: {
        en: makeMetric({ accuracy: 0.93, ece15: 0.02, permutationTvd: 0.0 }),
        ar: makeMetric({ accuracy: 0.91, ece15: 0.025, permutationTvd: 0.0 }),
      },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(haDiag.verdict, 'HIGH_ASSURANCE_DIAGNOSTIC');
  assert.equal(haDiag.gates.gate6CoherenceAndPermutation.pass, false);

  // Hardened Gate 7: Stage-3/LoRA run fails closed when peakVramMib === null
  const missingVramStage3 = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage3-rlcd-lora-v6',
      mode: 'llama_server',
      loraSha256: 'c'.repeat(64),
      overall: makeMetric(),
      byLanguage: { en: makeMetric(), ar: makeMetric() },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    null,
  );
  assert.equal(missingVramStage3.gates.gate7WanAndHardwarePhysics.pass, false);
  assert.equal(missingVramStage3.verdict, 'PRIDE_BAR_HOLD');

  // Stage-1 baseline retains peakVramMib === null pass compatibility
  const stage1Baseline = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: 'stage1_base',
      mode: 'llama_server',
      overall: makeMetric(),
      byLanguage: { en: makeMetric(), ar: makeMetric() },
      bySlice: makeAllSlices(),
    },
    null,
    null,
    null,
  );
  assert.equal(stage1Baseline.verdict, 'BASELINE');
  assert.equal(stage1Baseline.gates.gate7WanAndHardwarePhysics.pass, true);

  // Shorthand stage='3' with non-null loraSha256 classifies as GO or PRIDE_BAR_HOLD, never BASELINE
  const shorthandStage3Hold = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: '3',
      mode: 'llama_server',
      loraSha256: 'd'.repeat(64),
      overall: makeMetric({ complementCoherenceError: 0.0826 }),
      byLanguage: { en: makeMetric(), ar: makeMetric() },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(shorthandStage3Hold.verdict, 'PRIDE_BAR_HOLD');

  const shorthandStage3Go = evaluatePrideBar(
    {
      tier: 'Flagship',
      stage: '3',
      mode: 'llama_server',
      loraSha256: 'd'.repeat(64),
      overall: makeMetric({ accuracy: 0.89, conformalCoverage: 0.92, conformalSingletonRate: 0.88 }),
      byLanguage: {
        en: makeMetric({ accuracy: 0.90, ece15: 0.025 }),
        ar: makeMetric({ accuracy: 0.88, ece15: 0.032 }),
      },
      bySlice: makeAllSlices(),
    },
    { runId: 'RUN-004', bySlice: baselineSlices },
    oodPass,
    physicsPass,
  );
  assert.equal(shorthandStage3Go.verdict, 'GO');
});

test('excludes non-official models, fails closed on sidecar tampering, and passes --verify-only', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'j-dec-ledger-tmp-'));
  try {
    const benchRoot = path.join(tmpRoot, 'benchmarks', 'j-decision-bench-ar-en');
    const datasetDir = path.join(benchRoot, 'dataset');
    fs.mkdirSync(datasetDir, { recursive: true });
    const calContent = '{"id":"cal-1"}\n';
    fs.writeFileSync(path.join(datasetDir, 'cal.jsonl'), calContent, 'utf8');
    fs.writeFileSync(
      path.join(benchRoot, 'LOCKFILE.sha256'),
      `${sha256Text(calContent)}  dataset/cal.jsonl\n`,
      'utf8',
    );

    const makeSummaryPayload = (
      modelId: string,
      modelSha256: string,
      rawSha: string,
      extra: Record<string, unknown> = {},
    ) => {
      const baseObj = {
        schemaVersion: 1,
        status: 'COMPLETE',
        sealedDataset: true,
        lockfileSha256: sha256Text(
          `${sha256Text(calContent)}  dataset/cal.jsonl\n`,
        ),
        evaluatedSplits: ['test', 'ood'],
        modelId,
        modelSha256,
        loraSha256: null,
        mode: 'llama_server',
        evaluationMode: 'raw_single_pass',
        stage: 'stage2-calibrated',
        totalEvaluated: 1,
        overall: makeMetric(),
        byLanguage: { en: makeMetric(), ar: makeMetric() },
        bySlice: makeAllSlices(),
        rawRunsSha256: rawSha,
        ...extra,
      };
      return JSON.stringify(
        {
          ...baseObj,
          summarySha256: computeCanonicalSha256(baseObj),
        },
        null,
        2,
      );
    };

    const runsLine =
      JSON.stringify({
        slice: 'policy_diff_risk',
        split: 'test',
        language: 'en',
        expectedAnswer: 'low',
        correct: true,
        topOption: 'low',
      }) + '\n';

    const offDir = path.join(benchRoot, 'results', 'wave-1.2', 'run-004-gemma-4-e4b-stage2-calibrated');
    const offRawSha = writeWithSidecar(path.join(offDir, 'bench-runs.jsonl'), runsLine);
    writeWithSidecar(
      path.join(offDir, 'bench-summary.json'),
      makeSummaryPayload(
        'google/gemma-4-E4B-it',
        'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
        offRawSha,
      ),
    );
    writeWithSidecar(
      path.join(benchRoot, 'results', 'wave-1.2', 'artifacts', 'gemma-4', 'calibrator.json'),
      JSON.stringify({ schemaVersion: 1, globalTemperature: 1.0 }),
    );

    const haDir = path.join(benchRoot, 'results', 'wave-2.7b', 'run-090-gemma-4-e4b-stage3-lora-v6-ha');
    const haRawSha = writeWithSidecar(path.join(haDir, 'bench-runs.jsonl'), runsLine);
    writeWithSidecar(
      path.join(haDir, 'bench-summary.json'),
      makeSummaryPayload(
        'google/gemma-4-E4B-it',
        'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
        haRawSha,
        {
          evaluationMode: 'high_assurance',
          stage: 'stage3-rlcd-lora-v6-high-assurance',
          overall: makeMetric({ accuracy: 0.99 }),
        },
      ),
    );

    const retiredDir = path.join(benchRoot, 'results', 'wave-1.2', 'run-099-unsupported-3b-test');
    const retRawSha = writeWithSidecar(path.join(retiredDir, 'bench-runs.jsonl'), runsLine);
    writeWithSidecar(
      path.join(retiredDir, 'bench-summary.json'),
      makeSummaryPayload('example/unsupported-tier-3b', '0'.repeat(64), retRawSha),
    );

    const outPath = path.join(benchRoot, 'results', 'benchmark-ledger.json');
    const mdPath = path.join(benchRoot, 'results', 'scorecard.md');
    const ledger = writeBenchmarkLedgerFiles({
      benchRoot,
      repoRoot: tmpRoot,
      outPath,
      markdownOutPath: mdPath,
      requireReadOnlyLockfile: false,
    });
    assert.equal(ledger.activeRunCount, 2);
    assert.equal(ledger.excludedNonOfficialRuns, 1);
    assert.equal(ledger.integrity.allVerifiedSidecarsPassed, true);
    assert.equal(ledger.latestRun?.prideBar.verdict, 'HIGH_ASSURANCE_DIAGNOSTIC');
    assert.equal(ledger.championRun?.runId, 'RUN-004');

    const verified = writeBenchmarkLedgerFiles({
      benchRoot,
      repoRoot: tmpRoot,
      outPath,
      verifyOnly: true,
      requireReadOnlyLockfile: false,
    });
    assert.equal(verified.ledgerSha256, ledger.ledgerSha256);

    // Staging candidate RUN-042 sealed eval outside benchmarks/j-decision-bench-ar-en/results/ must NOT pollute the canonical ledger
    const stagedOutsideDir = path.join(
      tmpRoot,
      'benchmarks',
      'market-eval',
      'results',
      'wave-3.4-4b',
      'ar-en-sealed',
      'run-042-gemma-4-e4b-stage3-lora-polish40k',
    );
    const stagedRawSha = writeWithSidecar(path.join(stagedOutsideDir, 'bench-runs.jsonl'), runsLine);
    writeWithSidecar(
      path.join(stagedOutsideDir, 'bench-summary.json'),
      makeSummaryPayload(
        'google/gemma-4-E4B-it',
        'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
        stagedRawSha,
        { overall: makeMetric({ accuracy: 0.999 }) },
      ),
    );
    const ledgerAfterOutsideStage = buildBenchmarkLedger({
      benchRoot,
      repoRoot: tmpRoot,
      requireReadOnlyLockfile: false,
    });
    assert.equal(ledgerAfterOutsideStage.activeRunCount, 2);
    assert.equal(ledgerAfterOutsideStage.championRun?.runId, 'RUN-004');
    assert.equal(ledgerAfterOutsideStage.ledgerSha256, ledger.ledgerSha256);

    const md = fs.readFileSync(mdPath, 'utf8');
    assert.ok(md.includes('RUN-004'));
    assert.equal(md.includes('unsupported-tier-3b'), false);

    // Sidecar tampering fails closed
    fs.writeFileSync(`${outPath}.sha256`, `${'f'.repeat(64)}  benchmark-ledger.json\n`, 'utf8');
    assert.throws(
      () =>
        writeBenchmarkLedgerFiles({
          benchRoot,
          repoRoot: tmpRoot,
          outPath,
          verifyOnly: true,
          requireReadOnlyLockfile: false,
        }),
      /sidecar mismatch/i,
    );

    // Missing artifact sidecar flips allVerifiedSidecarsPassed=false and fails --verify-only
    const artSidecar = path.join(
      benchRoot,
      'results',
      'wave-1.2',
      'artifacts',
      'gemma-4',
      'calibrator.json.sha256',
    );
    fs.unlinkSync(artSidecar);
    writeBenchmarkLedgerFiles({
      benchRoot,
      repoRoot: tmpRoot,
      outPath,
      requireReadOnlyLockfile: false,
    });
    assert.throws(
      () =>
        writeBenchmarkLedgerFiles({
          benchRoot,
          repoRoot: tmpRoot,
          outPath,
          verifyOnly: true,
          requireReadOnlyLockfile: false,
        }),
      /missing or unverified sidecars/i,
    );

    // Canonical summarySha256 tampering fails closed
    writeWithSidecar(artSidecar.replace(/\.sha256$/, ''), JSON.stringify({ schemaVersion: 1 }));
    const parsedHa = JSON.parse(fs.readFileSync(path.join(haDir, 'bench-summary.json'), 'utf8')) as Record<string, unknown>;
    parsedHa.summarySha256 = '0'.repeat(64);
    writeWithSidecar(path.join(haDir, 'bench-summary.json'), JSON.stringify(parsedHa));
    assert.throws(
      () =>
        buildBenchmarkLedger({
          benchRoot,
          repoRoot: tmpRoot,
          requireReadOnlyLockfile: false,
        }),
      /Canonical summarySha256 mismatch/i,
    );
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('audits real active single-flagship 4B benchmark results cleanly', () => {
  const ledger = buildBenchmarkLedger({
    benchRoot: BENCH_ROOT,
    repoRoot: REPO_ROOT,
    requireReadOnlyLockfile: false,
  });
  assert.equal(ledger.portfolioTierScope, 'single-flagship-4b');
  assert.equal(ledger.officialTiers.length, 1);
  assert.equal(ledger.officialTiers[0]?.modelId, 'google/gemma-4-E4B-it');
  assert.equal(ledger.lockfileStatus.verified, true);
  assert.equal(ledger.integrity.allVerifiedSidecarsPassed, true);
  assert.ok(ledger.activeRunCount >= 4);
  for (const r of ledger.evalRuns) {
    assert.equal(r.tier, 'Flagship');
    assert.equal(r.modelId, 'google/gemma-4-E4B-it');
    assert.equal(r.overall.wanEgressBytes, 0);
  }
  const run022 = ledger.evalRuns.find((r) => r.runId === 'RUN-022');
  assert.ok(run022 !== undefined);
  assert.equal(run022.prideBar.verdict, 'PRIDE_BAR_HOLD');
  const md = renderScorecardMarkdown(ledger);
  assert.ok(md.includes('RUN-022'));
  assert.ok(md.includes(ledger.ledgerSha256));
});

test('disambiguates v4 vs v4-s2 and cross-wave v4-hiercal OOD and physics receipts cleanly', () => {
  assert.equal(extractStageTag('stage3-rlcd-lora-v4-s2', 'run-023-gemma-4-e4b-stage3-lora-v4-s2'), 'v4-s2');
  assert.equal(extractStageTag('stage3-rlcd-lora-v4-hiercal', 'run-027-gemma-4-e4b-stage3-lora-v4-hiercal'), 'v4-hiercal');
  assert.equal(extractStageTag('stage3-rlcd-lora-v4', 'run-022-gemma-4-e4b-stage3-lora-v4'), 'v4');

  const mkOod = (p: string): NativeOodRecord => ({
    wave: 'wave-2.6',
    path: p,
    tier: 'Flagship',
    modelId: 'google/gemma-4-E4B-it',
    modelSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
    featureSource: 'native_hidden_state',
    promptNeutralized: true,
    promptTemplate: 'gemma_turn',
    rawHiddenDimension: 2560,
    projectedDimension: 128,
    cvFolds: 5,
    pythonParityVerified: true,
    pureOodRecall: 0.95,
    idFalseAbstentionRate: 0.06,
    aggregateAuroc: 0.98,
    enAuroc: 0.98,
    arAuroc: 0.98,
    extractionMeanMs: 120,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    receiptSha256: null,
    fileSha256: 'a'.repeat(64),
    sidecarVerified: true,
  });

  const oods = [
    mkOod('benchmarks/j-decision-bench-ar-en/results/wave-2.6/gemma-4-e4b/ood-native-post-lora-v4.json'),
    mkOod('benchmarks/j-decision-bench-ar-en/results/wave-2.6/gemma-4-e4b/ood-native-post-lora-v4-s2.json'),
  ];
  assert.equal(
    selectLinkedOod('wave-2.6', 'Flagship', 'stage3-rlcd-lora-v4', 'run-022-gemma-4-e4b-stage3-lora-v4', oods)?.path,
    oods[0]?.path,
  );
  assert.equal(
    selectLinkedOod('wave-2.6', 'Flagship', 'stage3-rlcd-lora-v4-s2', 'run-023-gemma-4-e4b-stage3-lora-v4-s2', oods)?.path,
    oods[1]?.path,
  );
  assert.equal(
    selectLinkedOod('wave-2.7a', 'Flagship', 'stage3-rlcd-lora-v4-hiercal', 'run-027-gemma-4-e4b-stage3-lora-v4-hiercal', oods)?.path,
    oods[0]?.path,
  );

  const mkPhys = (p: string): PhysicsTelemetryRecord => ({
    wave: 'wave-2.6',
    path: p,
    tier: 'Flagship',
    modelId: 'google/gemma-4-E4B-it',
    modelSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
    placement: 'Vulkan GPU',
    ngl: 99,
    preferNativeEndpoint: true,
    rssMib: 3100,
    hwmMib: 5200,
    peakVramMib: 3492,
    q1P50Ms: 100,
    q1P95Ms: 110,
    q10P50Ms: 1100,
    q10P95Ms: 1120,
    q64P50Ms: 4700,
    q64P95Ms: 4720,
    wanEgressBytes: 0,
    outputTokensTotal: 0,
    telemetrySha256: null,
    fileSha256: 'b'.repeat(64),
    sidecarVerified: true,
  });

  const phys = [
    mkPhys('benchmarks/j-decision-bench-ar-en/results/wave-2.6/physics-gemma-4-e4b-lora-v4-vulkan-native.json'),
    mkPhys('benchmarks/j-decision-bench-ar-en/results/wave-2.6/physics-gemma-4-e4b-lora-v4-s2-vulkan-native.json'),
  ];
  assert.equal(
    selectLinkedPhysics('wave-2.6', 'Flagship', 'stage3-rlcd-lora-v4', 'results/wave-2.6/run-022-gemma-4-e4b-stage3-lora-v4', phys)?.path,
    phys[0]?.path,
  );
  assert.equal(
    selectLinkedPhysics('wave-2.6', 'Flagship', 'stage3-rlcd-lora-v4-s2', 'results/wave-2.6/run-023-gemma-4-e4b-stage3-lora-v4-s2', phys)?.path,
    phys[1]?.path,
  );
  assert.equal(
    selectLinkedPhysics('wave-2.7a', 'Flagship', 'stage3-rlcd-lora-v4-hiercal', 'results/wave-2.7a/run-027-gemma-4-e4b-stage3-lora-v4-hiercal', phys)?.path,
    phys[0]?.path,
  );
});

test('ingests wave-2.7a RUN-027, links wave-2.6 v4 OOD/physics across waves, and selects non-diagnostic champion', () => {
  const ledger = buildBenchmarkLedger({
    benchRoot: BENCH_ROOT,
    repoRoot: REPO_ROOT,
    requireReadOnlyLockfile: false,
  });
  assert.ok(ledger.activeRunCount >= 4);
  assert.equal(ledger.integrity.allVerifiedSidecarsPassed, true);

  const run027 = ledger.evalRuns.find((r) => r.runId === 'RUN-027');
  assert.ok(run027 !== undefined);
  assert.equal(run027.wave, 'wave-2.7a');
  assert.equal(run027.tier, 'Flagship');
  assert.equal(
    run027.linkedOodPath,
    'benchmarks/j-decision-bench-ar-en/results/wave-2.6/gemma-4-e4b/ood-native-post-lora-v4.json',
  );
  assert.equal(
    run027.linkedPhysicsPath,
    'benchmarks/j-decision-bench-ar-en/results/wave-2.6/physics-gemma-4-e4b-lora-v4-vulkan-native.json',
  );
  const run028 = ledger.evalRuns.find((r) => r.runId === 'RUN-028');
  if (run028) {
    assert.notEqual(run028.prideBar.verdict, 'BASELINE');
  }
  assert.equal(ledger.latestRun?.runId, ledger.evalRuns[ledger.evalRuns.length - 1]?.runId);
  assert.ok((ledger.latestRun?.runNumber ?? 0) >= 27);
  assert.ok(ledger.championRun !== null);
  assert.notEqual(ledger.championRun.prideBar.verdict, 'HIGH_ASSURANCE_DIAGNOSTIC');
  assert.ok(ledger.championRun.runNumber >= 27);
});

test('verify-only preserves recorded run timestamps across mtime changes while failing closed on tampering', () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'j-dec-ledger-mtime-'));
  try {
    const benchRoot = path.join(tmpRoot, 'benchmarks', 'j-decision-bench-ar-en');
    const datasetDir = path.join(benchRoot, 'dataset');
    fs.mkdirSync(datasetDir, { recursive: true });
    const calContent = '{"id":"cal-1"}\n';
    fs.writeFileSync(path.join(datasetDir, 'cal.jsonl'), calContent, 'utf8');
    const lockContent = `${sha256Text(calContent)}  dataset/cal.jsonl\n`;
    fs.writeFileSync(path.join(benchRoot, 'LOCKFILE.sha256'), lockContent, 'utf8');

    const runDir = path.join(
      benchRoot,
      'results',
      'wave-1.2',
      'run-004-gemma-4-e4b-stage2-calibrated',
    );
    const runsLine =
      JSON.stringify({
        slice: 'policy_diff_risk',
        split: 'test',
        language: 'en',
        expectedAnswer: 'low',
        correct: true,
        topOption: 'low',
      }) + '\n';
    const rawSha = writeWithSidecar(path.join(runDir, 'bench-runs.jsonl'), runsLine);

    const baseSummary = {
      schemaVersion: 1,
      status: 'COMPLETE',
      sealedDataset: true,
      lockfileSha256: sha256Text(lockContent),
      evaluatedSplits: ['test', 'ood'],
      modelId: 'google/gemma-4-E4B-it',
      modelSha256: 'd0e1fb6ecd10d9dbd991adf72f5b73e64dbb81e98aaeb7cecff9856fe700f0d8',
      loraSha256: null,
      mode: 'llama_server',
      evaluationMode: 'raw_single_pass',
      stage: 'stage2-calibrated',
      totalEvaluated: 1,
      overall: makeMetric(),
      byLanguage: { en: makeMetric(), ar: makeMetric() },
      bySlice: makeAllSlices(),
      rawRunsSha256: rawSha,
    };
    const summaryPath = path.join(runDir, 'bench-summary.json');
    writeWithSidecar(
      summaryPath,
      JSON.stringify(
        {
          ...baseSummary,
          summarySha256: computeCanonicalSha256(baseSummary),
        },
        null,
        2,
      ),
    );

    const outPath = path.join(benchRoot, 'results', 'benchmark-ledger.json');
    const generated = writeBenchmarkLedgerFiles({
      benchRoot,
      repoRoot: tmpRoot,
      outPath,
      requireReadOnlyLockfile: false,
    });
    const recordedTs = generated.evalRuns[0]?.timestampUtc;
    assert.ok(recordedTs !== undefined);

    // Shift bench-summary.json mtime forward (simulating fresh git clone without env.json)
    const futureDate = new Date(Date.now() + 86_400_000);
    fs.utimesSync(summaryPath, futureDate, futureDate);

    const verifiedAfterMtime = writeBenchmarkLedgerFiles({
      benchRoot,
      repoRoot: tmpRoot,
      outPath,
      verifyOnly: true,
      requireReadOnlyLockfile: false,
    });
    assert.equal(verifiedAfterMtime.ledgerSha256, generated.ledgerSha256);
    assert.equal(verifiedAfterMtime.evalRuns[0]?.timestampUtc, recordedTs);

    // Tampering a metric in benchmark-ledger.json + updating .sha256 without updating self-hash fails closed
    const tamperedLedger = JSON.parse(fs.readFileSync(outPath, 'utf8')) as {
      activeRunCount: number;
      [key: string]: unknown;
    };
    const origActiveCount = tamperedLedger.activeRunCount;
    tamperedLedger.activeRunCount = 999;
    writeWithSidecar(outPath, `${JSON.stringify(tamperedLedger, null, 2)}\n`);
    assert.throws(
      () =>
        writeBenchmarkLedgerFiles({
          benchRoot,
          repoRoot: tmpRoot,
          outPath,
          verifyOnly: true,
          requireReadOnlyLockfile: false,
        }),
      /self-hash mismatch/i,
    );

    // Even recomputing ledgerSha256 + sidecar on tampered ledger fails against underlying summary files
    const { ledgerSha256: _drop, ...tamperedBody } = tamperedLedger;
    const recomputedTamperedSha = computeCanonicalSha256(tamperedBody);
    writeWithSidecar(
      outPath,
      `${JSON.stringify({ ...tamperedBody, ledgerSha256: recomputedTamperedSha }, null, 2)}\n`,
    );
    assert.throws(
      () =>
        writeBenchmarkLedgerFiles({
          benchRoot,
          repoRoot: tmpRoot,
          outPath,
          verifyOnly: true,
          requireReadOnlyLockfile: false,
        }),
      /ledgerSha256 mismatch/i,
    );

    // Restore ledger and tamper underlying bench-summary.json + its sidecar -> fails closed
    tamperedBody.activeRunCount = origActiveCount;
    writeWithSidecar(outPath, `${JSON.stringify(generated, null, 2)}\n`);
    const alteredSummary = {
      ...baseSummary,
      totalEvaluated: 42,
    };
    writeWithSidecar(
      summaryPath,
      JSON.stringify(
        {
          ...alteredSummary,
          summarySha256: computeCanonicalSha256(alteredSummary),
        },
        null,
        2,
      ),
    );
    assert.throws(
      () =>
        writeBenchmarkLedgerFiles({
          benchRoot,
          repoRoot: tmpRoot,
          outPath,
          verifyOnly: true,
          requireReadOnlyLockfile: false,
        }),
      /ledgerSha256 mismatch/i,
    );
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
