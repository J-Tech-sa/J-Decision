/**
 * Behavioral Verification Suite for Wave 3.3e Eval Harness Hardening (`Rule T`)
 *
 * Verifies:
 *  1. `selectCalibratorHyperparamsOof` searches all 9 `(l2Lambda, hierarchicalPriorStrength)` grid combinations
 *     strictly on `dev_cal` and improves held-out ECE over the fixed baseline on miscalibrated splits.
 *  2. `parseCliArgs` defaults `--ctx-size 32768` and `--max-state-chars 96000`.
 *  3. `fitRapsCotConformalTrigger` uses `method === 'raps'` with populated `cardinalityQuantiles`, and
 *     `selectCotEscalationTargets` escalates ambiguous items while keeping singletons in System-1.
 *  4. `evaluateCombinedCotWithSeparateCalibration` fits separate raw and CoT `dev_cal` calibrators and
 *     applies each only to its matching subset (preventing CoT logit shift distortion).
 */

import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  computeECE,
  fitStratifiedTemperatureCalibrator,
  selectCalibratorHyperparamsOof as coreSelectCalibratorHyperparamsOof,
  softmax,
} from '../../../packages/core/dist/index.js';
import {
  applyCalibratorToPredictions,
  applyOofCalibratorToDevPredictions,
  CALIBRATION_OOF_HPS_GRID,
  CALIBRATION_OOF_L2_GRID,
  CALIBRATION_OOF_MAX_AUROC_DROP,
  computeSuiteMetrics,
  evaluateSacOnTest,
  selectCalibratorHyperparamsOof,
} from '../../market-eval/metrics.ts';
import {
  evaluateBothModes,
  evaluateCombinedCotWithSeparateCalibration,
  evaluateOption2ProudGo4b,
  fitCotConformalTrigger,
  fitRapsCotConformalTrigger,
  parseCliArgs,
  resolveArEnPrideBarVerdict,
  selectCotEscalationTargets,
  stratifyCotDevTargets,
} from '../../market-eval/run-wave33c-full-eval.ts';
import type { ModelPredictionRow } from '../../market-eval/types.ts';

function makeSyntheticRow(params: {
  id: string;
  logits: number[];
  labelIndex: number;
  language?: 'en' | 'ar';
  primitive?: 'noul' | 'choice' | 'score';
  modelUsed?: string;
}): ModelPredictionRow {
  const probs = softmax(params.logits);
  let predIndex = 0;
  for (let k = 1; k < probs.length; k++) {
    if ((probs[k] ?? 0) > (probs[predIndex] ?? 0)) predIndex = k;
  }
  const optionKeys = params.logits.map((_, idx) => `opt_${idx}`);
  return {
    id: params.id,
    suite: 'decisionpivot_core',
    family: 'unit_test_family',
    language: params.language ?? 'en',
    primitive: params.primitive ?? (params.logits.length === 2 ? 'noul' : 'choice'),
    optionKeys,
    gold: optionKeys[params.labelIndex]!,
    labelIndex: params.labelIndex,
    rawLogits: params.logits,
    rawProbabilities: probs,
    predKey: optionKeys[predIndex]!,
    predIndex,
    correct: predIndex === params.labelIndex,
    parseFailed: false,
    truncated: false,
    abstained: false,
    latencyMs: 4.0,
    promptTokens: 120,
    outputTokens: 0,
    wanEgressBytes: 0,
    usdCost: 0,
    modelUsed: params.modelUsed ?? 'unit-test-model',
  };
}

describe('Wave 3.3e Eval Harness Hardening', () => {
  it('selectCalibratorHyperparamsOof searches 3x4 grid on dev_cal and beats fixed l2=0.01/hps=4 on skewed temps', () => {
    assert.deepEqual([...CALIBRATION_OOF_L2_GRID], [1e-4, 1e-3, 1e-2]);
    assert.deepEqual([...CALIBRATION_OOF_HPS_GRID], [0, 4, 16, 48]);

    // Build a seeded synthetic logistic dataset with known stratum temperatures:
    // noul:k2 needs T=7.5 (overconfident logits) while choice:k10 needs T=0.35 (underconfident logits),
    // matching DecisionPivot calibration regimes while preserving within-tolerance pooled mistakeAUROC.
    const nextRand = (() => {
      let s = 20261128 >>> 0;
      return (): number => {
        s = (1664525 * s + 1013904223) >>> 0;
        return s / 0x100000000;
      };
    })();
    const sampleCategorical = (probs: readonly number[]): number => {
      const u = nextRand();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i]!;
        if (u <= acc) return i;
      }
      return probs.length - 1;
    };
    const makeSplit = (prefix: string, nPerStratum: number): ModelPredictionRow[] => {
      const rows: ModelPredictionRow[] = [];
      for (let i = 0; i < nPerStratum; i++) {
        const z2Top = 2.5 + nextRand() * 3.5;
        const z2 = i % 2 === 0 ? [z2Top, -z2Top] : [-z2Top, z2Top];
        const trueProbs2 = softmax(z2.map((v) => v / 7.5));
        const label2 = sampleCategorical(trueProbs2);
        rows.push(makeSyntheticRow({ id: `${prefix}-k2-${i}`, logits: z2, labelIndex: label2, primitive: 'noul' }));

        const peak = i % 10;
        const mag = 0.55 + nextRand() * 0.50;
        const z10 = Array.from({ length: 10 }, (_, k) => (k === peak ? mag : -mag / 9));
        const trueProbs10 = softmax(z10.map((v) => v / 0.35));
        const label10 = sampleCategorical(trueProbs10);
        rows.push(makeSyntheticRow({ id: `${prefix}-k10-${i}`, logits: z10, labelIndex: label10, primitive: 'choice' }));
      }
      return rows;
    };

    const devRows = makeSplit('dev', 150);
    const testRows = makeSplit('test', 400);

    const sel = selectCalibratorHyperparamsOof(devRows);
    assert.equal(sel.candidatesEvaluated, 15);
    assert.ok(sel.l2Lambda < 0.01 || sel.hierarchicalPriorStrength < 4);

    const fixedCal = fitStratifiedTemperatureCalibrator(
      devRows.map((r) => ({
        logits: r.rawLogits!,
        labelIndex: r.labelIndex,
        language: r.language,
        questionType: r.primitive,
      })),
      {
        stratifyByCardinality: true,
        hierarchicalParent: 'primitive_cardinality',
        minStratumSamples: 20,
        l2Lambda: 0.01,
        minTemperature: 0.25,
        hierarchicalPriorStrength: 4.0,
        objective: 'nll',
      },
    );

    assert.ok(sel.oofEce <= fixedCal.sampleEceAfterOof);

    const oofCalTest = applyCalibratorToPredictions(testRows, sel.calibrator);
    const fixedCalTest = applyCalibratorToPredictions(testRows, fixedCal);
    const oofEce = computeECE(
      oofCalTest.map((r) => r.calibratedProbabilities!),
      testRows.map((r) => r.labelIndex),
      15,
    );
    const fixedEce = computeECE(
      fixedCalTest.map((r) => r.calibratedProbabilities!),
      testRows.map((r) => r.labelIndex),
      15,
    );
    assert.ok(oofEce < fixedEce, `Expected OOF test ECE (${oofEce}) < fixed l2=0.01/hps=4 (${fixedEce})`);
  });

  it('parseCliArgs defaults --ctx-size to 32768 and --max-state-chars to 96000', () => {
    const parsed = parseCliArgs([], { allowDefaultModel: true });
    assert.equal(parsed.ctxSize, 32768);
    assert.equal(parsed.maxStateChars, 96000);
    assert.equal(parsed.cotTrigger, 'conformal');
  });

  it('fitRapsCotConformalTrigger uses RAPS + cardinality stratification and selects ambiguous items cleanly', () => {
    const devCal: ModelPredictionRow[] = [];
    for (let i = 0; i < 60; i++) {
      // K=2 crisp
      devCal.push(makeSyntheticRow({ id: `raps-dev-k2-${i}`, logits: [2.4, -2.4], labelIndex: 0, primitive: 'noul' }));
      // K=6 moderate uncertainty
      devCal.push(
        makeSyntheticRow({
          id: `raps-dev-k6-${i}`,
          logits: i % 5 === 0 ? [0.6, 0.5, 0.2, 0.1, -0.2, -0.4] : [1.8, -0.3, -0.4, -0.5, -0.5, -0.6],
          labelIndex: i % 5 === 0 ? 1 : 0,
          primitive: 'choice',
        }),
      );
    }

    const rapsTrigger = fitRapsCotConformalTrigger(devCal, 0.10);
    assert.equal(rapsTrigger.method, 'raps');
    assert.ok(rapsTrigger.cardinalityQuantiles !== undefined);
    assert.ok('k2' in (rapsTrigger.cardinalityQuantiles ?? {}));
    assert.ok('k3_8' in (rapsTrigger.cardinalityQuantiles ?? {}));

    const testCandidates = [
      makeSyntheticRow({ id: 'confident-k2', logits: [3.2, -3.2], labelIndex: 0, primitive: 'noul' }),
      makeSyntheticRow({ id: 'ambiguous-k6', logits: [0.3, 0.28, 0.25, -0.2, -0.3, -0.4], labelIndex: 1, primitive: 'choice' }),
    ];
    const targets = selectCotEscalationTargets(testCandidates, {
      mode: 'selective',
      trigger: 'conformal',
      conformalQuantiles: rapsTrigger,
      confThreshold: 0.75,
    });
    assert.deepEqual(
      targets.map((t) => t.id),
      ['ambiguous-k6'],
    );
  });

  it('evaluateCombinedCotWithSeparateCalibration isolates raw vs CoT dev_cal temperature scaling', () => {
    // Raw dev_cal & easy non-escalated rows are underconfident (need T < 1 -> sharpens raw logits)
    // CoT dev_cal & CoT-escalated rows are strongly overconfident (need T > 1 -> cools CoT logits)
    const dpDevRows: ModelPredictionRow[] = [];
    const dpDevCotRows: ModelPredictionRow[] = [];
    const dpTestRows: ModelPredictionRow[] = [];
    const dpTestCotRows: ModelPredictionRow[] = [];

    for (let i = 0; i < 60; i++) {
      // Raw rows: mildly confident (~0.60 prob), high accuracy (55/60 correct) -> T < 1
      const rawOk = i % 12 !== 0;
      const g = i % 3;
      const p = rawOk ? g : (g + 1) % 3;
      const rawLogits = Array.from({ length: 3 }, (_, k) => (k === p ? 0.45 : -0.22));
      dpDevRows.push(makeSyntheticRow({ id: `dp-dev-${i}`, logits: rawLogits, labelIndex: g }));
      dpTestRows.push(makeSyntheticRow({ id: `dp-test-${i}`, logits: rawLogits, labelIndex: g }));

      // Escalated subset (every second item): CoT is overconfident (logit gap 4.0 -> ~96% conf), actual acc 65%
      if (i % 2 === 1) {
        const cotOk = i % 6 !== 1;
        const cg = i % 3;
        const cp = cotOk ? cg : (cg + 1) % 3;
        const cotLogits = Array.from({ length: 3 }, (_, k) => (k === cp ? 2.5 : -1.2));
        dpDevCotRows.push(
          makeSyntheticRow({
            id: `dp-dev-${i}`,
            logits: cotLogits,
            labelIndex: cg,
            modelUsed: 'unit-system2-cot',
          }),
        );
        dpTestCotRows.push(
          makeSyntheticRow({
            id: `dp-test-${i}`,
            logits: cotLogits,
            labelIndex: cg,
            modelUsed: 'unit-system2-cot',
          }),
        );
      }
    }

    const res = evaluateCombinedCotWithSeparateCalibration({
      tag: 'unit-w33e',
      dpDevRows,
      dpDevCotRows,
      dpTestRows,
      dpTestCotRows,
    });

    assert.equal(res.cotCalibratorUsed, true);
    assert.equal(res.cotDevCalItemCount, dpDevCotRows.length);
    assert.ok(res.cotCalibratorHyperparams !== null);
    assert.ok(
      res.devCalibrated.ece15 < res.zeroShot.ece15,
      `Expected combined separate devCal ECE (${res.devCalibrated.ece15}) < uncalibrated zeroShot ECE (${res.zeroShot.ece15})`,
    );

    // Mixing raw-only calibrator onto combined rows would make CoT rows even more overconfident!
    const rawOnlySel = selectCalibratorHyperparamsOof(dpDevRows);
    const mixedWronglyCalibrated = applyCalibratorToPredictions(res.combinedTestRows, rawOnlySel.calibrator);
    const mixedEce = computeECE(
      mixedWronglyCalibrated.map((r) => r.calibratedProbabilities!),
      res.combinedTestRows.map((r) => r.labelIndex),
      15,
    );
    assert.ok(
      res.devCalibrated.ece15 < mixedEce,
      `Expected separate CoT calibration ECE (${res.devCalibrated.ece15}) < raw-calibrator-on-CoT (${mixedEce})`,
    );
  });

  it('Wave 3.4-Pre: enforces global fallback / mistakeAUROC guard, strict OOF dev_cal without leakage, evaluationTag fidelity, option2ProudGo4b, and --no-gemma-think', () => {
    // 1. Sparse strata where global_oof / identity_fallback prevents AUROC collapse below raw - 0.005
    const sparseDev: ModelPredictionRow[] = [];
    for (let i = 0; i < 60; i++) {
      const k = i < 20 ? 3 : i < 40 ? 4 : 5;
      const g = i % k;
      const wrong = i % 5 === 0;
      const pred = wrong ? (g + 1) % k : g;
      const margin = wrong ? 0.55 : 2.1;
      const logits = Array.from({ length: k }, (_, idx) => (idx === pred ? margin : -margin / Math.max(1, k - 1)));
      sparseDev.push(
        makeSyntheticRow({
          id: `sparse-${i}`,
          logits,
          labelIndex: g,
          language: i % 2 === 0 ? 'en' : 'ar',
          primitive: 'choice',
        }),
      );
    }
    const sparseSel = selectCalibratorHyperparamsOof(sparseDev);
    assert.equal(sparseSel.candidatesEvaluated, 15);
    if (
      sparseSel.rawMistakeAuroc !== null &&
      sparseSel.rawMistakeAuroc !== undefined &&
      sparseSel.oofMistakeAuroc !== null &&
      sparseSel.oofMistakeAuroc !== undefined
    ) {
      assert.ok(
        sparseSel.oofMistakeAuroc >= sparseSel.rawMistakeAuroc - CALIBRATION_OOF_MAX_AUROC_DROP - 1e-9,
        `oofMistakeAuroc=${sparseSel.oofMistakeAuroc} dropped below raw=${sparseSel.rawMistakeAuroc} - ${CALIBRATION_OOF_MAX_AUROC_DROP}`,
      );
    }

    // 2. applyOofCalibratorToDevPredictions matches calibrator.oofProbabilities strictly
    const oofApplied = applyOofCalibratorToDevPredictions(sparseDev, sparseSel.calibrator);
    assert.equal(oofApplied.length, sparseDev.length);
    for (let i = 0; i < sparseDev.length; i++) {
      assert.deepEqual(oofApplied[i]?.calibratedProbabilities, sparseSel.calibrator.oofProbabilities[i]);
    }

    // 3. computeSuiteMetrics marks empirical_sweep when devRows omitted vs calibrated_oof when provided
    const testMetricsWithDev = computeSuiteMetrics({
      modelLabel: 'unit-sac',
      modeLabel: 'dev_cal_calibrated',
      testRows: oofApplied,
      devRows: oofApplied,
      useCalibrated: true,
    });
    assert.equal(testMetricsWithDev.sacAt5Pct.evaluationTag, 'calibrated_oof');
    assert.equal(testMetricsWithDev.sacAt1Pct.evaluationTag, 'calibrated_oof');

    const testMetricsNoDev = computeSuiteMetrics({
      modelLabel: 'unit-sac-nodev',
      modeLabel: 'zero_shot',
      testRows: sparseDev,
      useCalibrated: false,
    });
    assert.equal(testMetricsNoDev.sacAt5Pct.evaluationTag, 'empirical_sweep');
    assert.equal(testMetricsNoDev.sacAt1Pct.evaluationTag, 'empirical_sweep');

    // 4. evaluateBothModes runs cleanly with out-of-fold dev_cal calibration
    const bothRes = evaluateBothModes('unit-oof-both', sparseDev, sparseDev);
    assert.equal(bothRes.devCalibrated.sacAt5Pct.evaluationTag, 'calibrated_oof');

    // 5. evaluateOption2ProudGo4b waives JEVal SAC@5% while checking Option 2 thresholds strictly
    const passOpt2 = evaluateOption2ProudGo4b({
      arEnPrideBarVerdict: 'GO',
      arEnAcc: 0.9357,
      arEnSac5Cov: 0.9029,
      arEnSac5Breach: false,
      arEnSac1Cov: 0.5643,
      arEnSac1Breach: false,
      oodMin: 0.989,
      effectiveDpPairAcc: 0.5703,
      dpPrimaryEvalMode: 'system2_cot_selective',
      jevalAcc: 0.705,
      maxExtEce: 0.025,
      permTvd: 0.015,
      cohErr: 0.020,
      parityMaxKl: 0.0001,
      parityTokenizerMatchRate: 1.0,
      physicsReceiptLinked: true,
      physicsVram: 3819,
      physicsWan: 0,
      physicsOutTok: 0,
    });
    assert.equal(passOpt2.verdict, 'OPTION2_PROUD_GO_4B');
    assert.equal(passOpt2.passedCount, 12);
    assert.equal(passOpt2.totalChecks, 12);
    assert.equal(passOpt2.jevalSacAt5Waived, true);

    const holdOpt2 = evaluateOption2ProudGo4b({
      arEnPrideBarVerdict: 'GO',
      arEnAcc: 0.9357,
      arEnSac5Cov: 0.9029,
      arEnSac5Breach: false,
      arEnSac1Cov: 0.5643,
      arEnSac1Breach: false,
      oodMin: 0.989,
      effectiveDpPairAcc: 0.5703,
      dpPrimaryEvalMode: 'system2_cot_selective',
      jevalAcc: 0.6807,
      maxExtEce: 0.025,
      permTvd: 0.0238,
      cohErr: 0.0463,
      parityMaxKl: 0.000066,
      parityTokenizerMatchRate: 1.0,
      physicsReceiptLinked: true,
      physicsVram: 3819,
      physicsWan: 0,
      physicsOutTok: 0,
    });
    assert.equal(holdOpt2.verdict, 'HOLD_4B_REVIEW_REQUIRED');
    assert.equal(holdOpt2.passedCount, 9);

    // 6. parseCliArgs enableGemmaThink default true and --no-gemma-think toggle
    const defArgs = parseCliArgs(['--model', '/tmp/fake.gguf']);
    assert.equal(defArgs.enableGemmaThink, true);
    const noThinkArgs = parseCliArgs(['--model', '/tmp/fake.gguf', '--no-gemma-think']);
    assert.equal(noThinkArgs.enableGemmaThink, false);

    // 7. AUROC non-regression guard activates identity_fallback when all 12 candidates drop below raw - 0.005
    let seedGuard = 20261128 >>> 0;
    const nextG = (): number => {
      seedGuard = (1664525 * seedGuard + 1013904223) >>> 0;
      return seedGuard / 0x100000000;
    };
    const sampleG = (probs: readonly number[]): number => {
      const u = nextG();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i]!;
        if (u <= acc) return i;
      }
      return probs.length - 1;
    };
    const aurocRegressRows: ModelPredictionRow[] = [];
    for (let i = 0; i < 150; i++) {
      const z2Top = 0.8 + nextG() * 2.2;
      const z2 = i % 2 === 0 ? [z2Top, -z2Top] : [-z2Top, z2Top];
      const l2 = sampleG(softmax(z2.map((v) => v / 3.2)));
      aurocRegressRows.push(makeSyntheticRow({ id: `reg-k2-${i}`, logits: z2, labelIndex: l2, primitive: 'noul' }));
      const peak = i % 10;
      const mag = 0.35 + nextG() * 0.55;
      const z10 = Array.from({ length: 10 }, (_, k) => (k === peak ? mag : -mag / 9));
      const l10 = sampleG(softmax(z10.map((v) => v / 0.35)));
      aurocRegressRows.push(makeSyntheticRow({ id: `reg-k10-${i}`, logits: z10, labelIndex: l10, primitive: 'choice' }));
    }
    // 7a. Both pooled `oof` and default within-fold `fold_oof` enforce mistake-AUROC non-regression on `aurocRegressRows`
    // (with L2-guarded `minTemperature=0.25`, stronger shrinkage or `fold_oof` prevents unnecessary jitter fallbacks).
    const pooledOofGuardSel = coreSelectCalibratorHyperparamsOof(
      aurocRegressRows.map((r) => ({
        logits: r.rawLogits!,
        labelIndex: r.labelIndex,
        language: r.language,
        questionType: r.primitive,
      })),
      { aurocGuardMode: 'oof' },
    );
    assert.equal(pooledOofGuardSel.candidatesEvaluated, 15);
    assert.ok(
      pooledOofGuardSel.oofMistakeAuroc !== null &&
        pooledOofGuardSel.rawMistakeAuroc !== null &&
        pooledOofGuardSel.oofMistakeAuroc >=
          pooledOofGuardSel.rawMistakeAuroc - CALIBRATION_OOF_MAX_AUROC_DROP - 1e-9,
    );

    const foldOofCalSel = selectCalibratorHyperparamsOof(aurocRegressRows);
    assert.equal(foldOofCalSel.candidatesEvaluated, 15);
    assert.ok(
      foldOofCalSel.oofMistakeAuroc !== null &&
        foldOofCalSel.oofMistakeAuroc !== undefined &&
        foldOofCalSel.rawMistakeAuroc !== null &&
        foldOofCalSel.rawMistakeAuroc !== undefined &&
        foldOofCalSel.oofMistakeAuroc >=
          foldOofCalSel.rawMistakeAuroc - CALIBRATION_OOF_MAX_AUROC_DROP - 1e-9,
    );

    // 7b. Genuine within-fold rank-inverting multi-K split triggers `identity_fallback` under BOTH `oof` and default `fold_oof`
    // (K=10 correct rows cool below K=2 wrong rows under both global and stratified T > 1 across all 12 candidates).
    const foldOofRankInvertRows: ModelPredictionRow[] = [];
    for (let i = 0; i < 150; i++) {
      const wrong2 = i % 10 < 2;
      const d2 = wrong2 ? 1.9 : 2.1;
      foldOofRankInvertRows.push(
        makeSyntheticRow({
          id: `inv-k2-${i}`,
          logits: [d2, 0],
          labelIndex: wrong2 ? 1 : 0,
          primitive: 'noul',
        }),
      );
      const wrong10 = i % 10 < 5;
      const d10 = wrong10 ? 3.9 : 4.4;
      foldOofRankInvertRows.push(
        makeSyntheticRow({
          id: `inv-k10-${i}`,
          logits: [d10, 0, 0, 0, 0, 0, 0, 0, 0, 0],
          labelIndex: wrong10 ? 1 : 0,
          primitive: 'choice',
        }),
      );
    }
    const guardSel = selectCalibratorHyperparamsOof(foldOofRankInvertRows);
    assert.equal(guardSel.candidatesEvaluated, 15);
    assert.equal(guardSel.selectionMode, 'identity_fallback');
    assert.equal(guardSel.oofMistakeAuroc, guardSel.rawMistakeAuroc);
    assert.equal(guardSel.calibrator.globalTemperature, 1.0);

    const guardSelPooledOof = coreSelectCalibratorHyperparamsOof(
      foldOofRankInvertRows.map((r) => ({
        logits: r.rawLogits!,
        labelIndex: r.labelIndex,
        language: r.language,
        questionType: r.primitive,
      })),
      { aurocGuardMode: 'oof' },
    );
    assert.equal(guardSelPooledOof.candidatesEvaluated, 15);
    assert.equal(guardSelPooledOof.selectionMode, 'identity_fallback');
    assert.equal(guardSelPooledOof.oofMistakeAuroc, guardSelPooledOof.rawMistakeAuroc);
    assert.equal(guardSelPooledOof.calibrator.globalTemperature, 1.0);

    // 8. resolveArEnPrideBarVerdict computes standalone Pride-Bar GO vs PRIDE_BAR_HOLD when prideBar is absent
    const baseArEnSummary = {
      evaluationMode: 'raw_single_pass',
      wanEgressBytes: 0,
      outputTokensTotal: 0,
      overall: {
        accuracy: 0.9357,
        ece15: 0.0177,
        conformalCoverage: 0.97,
        conformalSingletonRate: 0.7586,
        oodDetectorOnlyAbstentionRate: 0.94,
        idFalseAbstentionRate: 0.0529,
        complementCoherenceError: 0.0463,
        permutationTvd: 0.0238,
      },
      byLanguage: {
        en: { accuracy: 0.9229, ece15: 0.0265, permutationTvd: 0.0442 },
        ar: { accuracy: 0.9486, ece15: 0.0366, permutationTvd: 0.0035 },
      },
      bySlice: {
        pdpl_injection_guard: { overall: { auroc: 0.9729 } },
        enterprise_queue_triage: { overall: { macroF1: 0.9931 } },
      },
    };
    const oodPass = { metrics: { en: { whitenedDistanceAuroc: 0.9896 }, ar: { whitenedDistanceAuroc: 0.9890 } } };
    const physicsPass = { memory: { peakVramMib: 3819 }, wanEgressBytes: 0, outputTokensTotal: 0 };
    assert.equal(resolveArEnPrideBarVerdict(baseArEnSummary, oodPass, physicsPass), 'GO');
    assert.equal(
      resolveArEnPrideBarVerdict(
        {
          ...baseArEnSummary,
          byLanguage: {
            ...baseArEnSummary.byLanguage,
            en: { accuracy: 0.9229, ece15: 0.0389, permutationTvd: 0.0442 },
          },
        },
        oodPass,
        physicsPass,
      ),
      'PRIDE_BAR_HOLD',
    );
  });

  it('Wave 3.4-GPU: supports scalarOnly CoT OOF calibration, family/K-stratified dev_cal target sampling, and --cot-devcal-* CLI flags', () => {
    const devRows: ModelPredictionRow[] = [];
    const targets: Array<{ idx: number; id: string; scannedIdx: number }> = [];
    const families = ['clause_change', 'policy_case', 'ledger_reconcile', 'record_rule'];
    for (let i = 0; i < 120; i++) {
      const k = i % 3 === 0 ? 2 : i % 3 === 1 ? 4 : 6;
      const g = i % k;
      const pred = i % 5 === 0 ? (g + 1) % k : g;
      const logits = Array.from({ length: k }, (_, c) => (c === pred ? 1.8 : -0.6));
      const row = makeSyntheticRow({
        id: `strat-${i}`,
        logits,
        labelIndex: g,
        primitive: k === 2 ? 'noul' : 'choice',
      });
      devRows.push({
        ...row,
        family: families[i % families.length]!,
      });
      targets.push({ idx: i, id: row.id, scannedIdx: i });
    }

    const scalarSel = selectCalibratorHyperparamsOof(devRows, { scalarOnly: true });
    assert.equal(scalarSel.candidatesEvaluated, 3);
    assert.ok(scalarSel.selectionMode === 'global_oof' || scalarSel.selectionMode === 'identity_fallback');
    assert.equal(scalarSel.stratified, false);

    const sampled = stratifyCotDevTargets(targets, devRows, 24);
    assert.equal(sampled.length, 24);
    assert.deepEqual(
      sampled.map((t) => t.idx),
      Array.from({ length: 24 }, (_, idx) => idx),
    );
    const bucketCounts = new Map<string, number>();
    for (const t of sampled) {
      const r = devRows[t.scannedIdx]!;
      const bKey = `${r.family}:k${r.optionKeys.length}`;
      bucketCounts.set(bKey, (bucketCounts.get(bKey) ?? 0) + 1);
    }
    assert.ok(bucketCounts.size >= 8, `Expected balanced coverage across family:K buckets, got ${bucketCounts.size}`);
    const sampledAgain = stratifyCotDevTargets(targets, devRows, 24);
    assert.deepEqual(sampledAgain, sampled);

    const parsed = parseCliArgs([
      '--model',
      '/tmp/fake.gguf',
      '--cot-devcal-max',
      '500',
      '--cot-devcal-scalar-t',
    ]);
    assert.equal(parsed.cotDevcalMax, 500);
    assert.equal(parsed.cotDevcalScalarT, true);

    const defaultParsed = parseCliArgs(['--model', '/tmp/fake.gguf']);
    assert.equal(defaultParsed.cotDevcalMax, 0);
    assert.equal(defaultParsed.cotDevcalScalarT, false);
    assert.equal(defaultParsed.cotConformalMethod, 'lac');

    const lacParsed = parseCliArgs(['--model', '/tmp/fake.gguf', '--cot-conformal-method', 'raps']);
    assert.equal(lacParsed.cotConformalMethod, 'raps');

    const lacArtifact = fitCotConformalTrigger(devRows.slice(0, 60), 0.10, 'lac');
    assert.equal(lacArtifact.method, 'lac');
    assert.ok(lacArtifact.cardinalityQuantiles !== undefined);
    assert.ok(lacArtifact.singletonConfidenceThreshold !== undefined);
    const selectedLac = selectCotEscalationTargets(devRows.slice(0, 12), {
      mode: 'selective',
      trigger: 'conformal',
      conformalQuantiles: lacArtifact,
      confThreshold: 0.75,
    });
    assert.ok(selectedLac.length > 0);
  });

  it('maintains dev_cal exchangeability in evaluateCombinedCotWithSeparateCalibration and flags CP UCB breaches', () => {
    const families = ['fam_a', 'fam_b', 'fam_c', 'fam_d'];
    const devRaw = Array.from({ length: 40 }, (_, i) =>
      makeSyntheticRow({
        id: `dp-dev-${i}`,
        family: families[i % families.length]!,
        k: i % 2 === 0 ? 4 : 6,
        logits: [2.0, -0.5, -1.0, -1.5, -1.8, -2.0].slice(0, i % 2 === 0 ? 4 : 6),
        labelIndex: i % 4 === 0 ? 1 : 0,
      }),
    );
    const devCot = devRaw.slice(0, 12).map((r) =>
      makeSyntheticRow({
        id: r.id,
        family: r.family,
        k: r.optionKeys.length,
        logits: [2.5, -1.0, -1.0, -1.0, -1.0, -1.0].slice(0, r.optionKeys.length),
        labelIndex: 0,
      }),
    );
    const testRaw = Array.from({ length: 20 }, (_, i) =>
      makeSyntheticRow({
        id: `dp-test-${i}`,
        family: families[i % families.length]!,
        k: i % 2 === 0 ? 4 : 6,
        logits: [2.0, -0.5, -1.0, -1.5, -1.8, -2.0].slice(0, i % 2 === 0 ? 4 : 6),
        labelIndex: 0,
      }),
    );
    const testCotFull = testRaw.map((r) =>
      makeSyntheticRow({
        id: r.id,
        family: r.family,
        k: r.optionKeys.length,
        logits: [2.5, -1.0, -1.0, -1.0, -1.0, -1.0].slice(0, r.optionKeys.length),
        labelIndex: 0,
      }),
    );

    // 100% CoT on test must keep 100% CoT on dev_cal (never dilute with un-escalated raw rows)
    const fullEsc = evaluateCombinedCotWithSeparateCalibration({
      tag: 'test-cot-exch',
      dpDevRows: devRaw,
      dpDevCotRows: devCot,
      dpTestRows: testRaw,
      dpTestCotRows: testCotFull,
    });
    assert.equal(fullEsc.exchangeableDevCotCal, true);
    assert.equal(fullEsc.devCalCotFraction, 1.0);
    assert.equal(fullEsc.combinedDevRows.length, devCot.length);

    // Partial trigger with subsampled dev_cal keeps matching escalation rate
    const targetIds = new Set(devRaw.slice(0, 24).map((r) => r.id));
    const partialEsc = evaluateCombinedCotWithSeparateCalibration({
      tag: 'test-cot-partial',
      dpDevRows: devRaw,
      dpDevCotRows: devCot,
      dpTestRows: testRaw,
      dpTestCotRows: testCotFull.slice(0, 12),
      devEscalationTargetIds: targetIds,
    });
    assert.equal(partialEsc.exchangeableDevCotCal, true);
    assert.equal(partialEsc.combinedDevRows.length, 20); // 12 CoT + round(16 * 0.5) = 8 non-escalated
    assert.ok(Math.abs(partialEsc.devCalCotFraction - 0.6) < 0.01);

    // Clopper-Pearson UCB breach (> maxError) must flag miscalibratedRiskBreach even if point error <= 0.06
    const sacTestRows = [
      ...Array.from({ length: 129 }, (_, i) =>
        makeSyntheticRow({
          id: `sac-ok-${i}`,
          family: 'fam_a',
          k: 4,
          logits: [3.0, -1.0, -1.0, -1.0],
          labelIndex: 0,
        }),
      ),
      ...Array.from({ length: 6 }, (_, i) =>
        makeSyntheticRow({
          id: `sac-err-${i}`,
          family: 'fam_a',
          k: 4,
          logits: [3.0, -1.0, -1.0, -1.0],
          labelIndex: 1,
        }),
      ),
    ];
    const sacRes = evaluateSacOnTest(sacTestRows, false, 0.05, 0.80, 0.10, 'calibrated_oof');
    assert.ok((sacRes.empiricalErrorRate ?? 0) <= 0.05);
    assert.ok(sacRes.upperErrorBound > 0.05);
    assert.equal(sacRes.riskGuaranteeSatisfied, false);
    assert.equal(sacRes.miscalibratedRiskBreach, true);
  });
});
