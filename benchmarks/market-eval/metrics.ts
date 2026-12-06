import {
  applyStratifiedCalibration,
  CALIBRATION_OOF_HPS_GRID,
  CALIBRATION_OOF_L2_GRID,
  CALIBRATION_OOF_MAX_AUROC_DROP,
  computeBinaryAUROC,
  computeBrierScore,
  computeClopperPearsonInterval,
  computeECE,
  computeMacroF1,
  evalSingleHypothesisMinZeroErrorSamples,
  evaluateSafeAutomationAtThreshold,
  fitBonferroniMinZeroErrorSamples,
  fitSelectiveThresholdForMaxError,
  selectCalibratorHyperparamsOof as coreSelectCalibratorHyperparamsOof,
  softmax,
  type CalibrationSample,
  type StratifiedTemperatureCalibrator,
} from '../../packages/core/dist/index.js';
import type {
  CascadeMetrics,
  CascadePoint,
  ModelPredictionRow,
  SacSummary,
  SuiteMetrics,
} from './types.ts';

export function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) {
    return 0;
  }
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx] ?? 0;
}

export function probabilitiesToPseudoLogits(probs: readonly number[]): number[] {
  const eps = 1e-12;
  return probs.map((p) => Math.log(Math.max(eps, Math.min(1, Number.isFinite(p) ? p : eps))));
}

export { CALIBRATION_OOF_L2_GRID, CALIBRATION_OOF_HPS_GRID, CALIBRATION_OOF_MAX_AUROC_DROP };

export interface CalibratorOofSelectionResult {
  readonly calibrator: StratifiedTemperatureCalibrator;
  readonly l2Lambda: number;
  readonly hierarchicalPriorStrength: number;
  readonly oofEce: number;
  readonly oofNll: number;
  readonly candidatesEvaluated: number;
  readonly stratified?: boolean;
  readonly rawMistakeAuroc?: number | null;
  readonly oofMistakeAuroc?: number | null;
  readonly selectionMode?: 'stratified_oof' | 'global_oof' | 'identity_fallback';
}

export function selectCalibratorHyperparamsOof(
  devRows: readonly ModelPredictionRow[],
  options?: { readonly scalarOnly?: boolean },
): CalibratorOofSelectionResult {
  const samples: CalibrationSample[] = devRows
    .filter((r) => !r.parseFailed && r.rawProbabilities.length >= 2)
    .map((r) => ({
      logits: r.rawLogits ?? probabilitiesToPseudoLogits(r.rawProbabilities),
      labelIndex: r.labelIndex,
      language: r.language,
      questionType: r.primitive,
    }));

  if (samples.length < 2) {
    throw new Error(`Cannot fit calibrator: only ${samples.length} valid dev_cal samples.`);
  }

  const coreRes = coreSelectCalibratorHyperparamsOof(samples, {
    ...(options?.scalarOnly === true ? { scalarOnly: true } : {}),
  });

  return {
    calibrator: coreRes.calibrator,
    l2Lambda: coreRes.l2Lambda,
    hierarchicalPriorStrength: coreRes.hierarchicalPriorStrength,
    oofEce: coreRes.oofEce,
    oofNll: coreRes.oofNll,
    candidatesEvaluated: coreRes.candidatesEvaluated,
    stratified: coreRes.stratified,
    rawMistakeAuroc: coreRes.rawMistakeAuroc,
    oofMistakeAuroc: coreRes.oofMistakeAuroc,
    selectionMode: coreRes.selectionMode,
  };
}

/**
 * Applies strictly out-of-fold probabilities stored on `calibrator.oofProbabilities`
 * to the matching `devRows` used during fitting, preventing in-sample `dev_cal` leakage.
 */
export function applyOofCalibratorToDevPredictions(
  devRows: readonly ModelPredictionRow[],
  calibrator: StratifiedTemperatureCalibrator,
): ModelPredictionRow[] {
  let validIdx = 0;
  return devRows.map((row) => {
    if (row.parseFailed || row.rawProbabilities.length < 2) {
      return {
        ...row,
        calibratedProbabilities: row.rawProbabilities,
        calibratedPredIndex: row.predIndex,
        calibratedPredKey: row.predKey,
        calibratedCorrect: false,
      };
    }
    const oofProbs = calibrator.oofProbabilities[validIdx];
    validIdx += 1;
    const probs =
      oofProbs !== undefined && oofProbs.length === row.rawProbabilities.length
        ? oofProbs.slice()
        : applyStratifiedCalibration(
            row.rawLogits ?? probabilitiesToPseudoLogits(row.rawProbabilities),
            row.language,
            row.primitive,
            calibrator,
          ).probabilities;
    let bestIdx = 0;
    let bestP = -1;
    for (let i = 0; i < probs.length; i++) {
      const p = probs[i] ?? 0;
      if (p > bestP) {
        bestP = p;
        bestIdx = i;
      }
    }
    const predKey = row.optionKeys[bestIdx] ?? row.predKey;
    return {
      ...row,
      calibratedProbabilities: probs,
      calibratedPredIndex: bestIdx,
      calibratedPredKey: predKey,
      calibratedCorrect: bestIdx === row.labelIndex && !row.parseFailed,
    };
  });
}

export function fitCalibratorFromPredictions(
  devRows: readonly ModelPredictionRow[],
): StratifiedTemperatureCalibrator {
  return selectCalibratorHyperparamsOof(devRows).calibrator;
}

export function applyCalibratorToPredictions(
  rows: readonly ModelPredictionRow[],
  calibrator: StratifiedTemperatureCalibrator,
): ModelPredictionRow[] {
  return rows.map((row) => {
    if (row.parseFailed) {
      return {
        ...row,
        calibratedProbabilities: row.rawProbabilities,
        calibratedPredIndex: row.predIndex,
        calibratedPredKey: row.predKey,
        calibratedCorrect: false,
      };
    }
    const logits = row.rawLogits ?? probabilitiesToPseudoLogits(row.rawProbabilities);
    const res = applyStratifiedCalibration(logits, row.language, row.primitive, calibrator);
    let bestIdx = 0;
    let bestP = -1;
    for (let i = 0; i < res.probabilities.length; i++) {
      const p = res.probabilities[i] ?? 0;
      if (p > bestP) {
        bestP = p;
        bestIdx = i;
      }
    }
    const predKey = row.optionKeys[bestIdx] ?? row.predKey;
    return {
      ...row,
      calibratedProbabilities: res.probabilities,
      calibratedPredIndex: bestIdx,
      calibratedPredKey: predKey,
      calibratedCorrect: bestIdx === row.labelIndex && !row.parseFailed,
    };
  });
}

export function computeAurc(confidences: readonly number[], corrects: readonly boolean[]): number {
  if (confidences.length === 0 || confidences.length !== corrects.length) {
    return 1;
  }
  const pairs = confidences.map((c, i) => ({ c, ok: corrects[i] === true }));
  pairs.sort((a, b) => b.c - a.c);
  const n = pairs.length;
  let errors = 0;
  let sumRisk = 0;
  for (let k = 1; k <= n; k++) {
    if (!pairs[k - 1]!.ok) {
      errors += 1;
    }
    sumRisk += errors / k;
  }
  return sumRisk / n;
}

export function computePairAndFlipMetrics(
  rows: readonly ModelPredictionRow[],
  useCalibrated: boolean,
): {
  readonly pairCount: number;
  readonly pairAccuracy: number | null;
  readonly flipOrderCount: number;
  readonly flipOrderAccuracy: number | null;
  readonly constSlotWinCount: number;
  readonly trueSlotSwitchPairAccuracy: number | null;
  readonly constKeyGroupRate: number | null;
} {
  const byGroup = new Map<string, ModelPredictionRow[]>();
  for (const row of rows) {
    if (!row.groupId) continue;
    const list = byGroup.get(row.groupId) ?? [];
    list.push(row);
    byGroup.set(row.groupId, list);
  }

  let pairCount = 0;
  let pairCorrect = 0;
  let flipOrderCount = 0;
  let flipOrderCorrect = 0;
  let constSlotWinCount = 0;
  let trueSlotSwitchCount = 0;
  let trueSlotSwitchCorrect = 0;
  let constKeyGroupCount = 0;

  for (const members of byGroup.values()) {
    if (members.length < 2) continue;
    pairCount += 1;
    const allOk = members.every((m) => (useCalibrated ? m.calibratedCorrect === true : m.correct === true));
    if (allOk) {
      pairCorrect += 1;
    }

    const distinctGolds = new Set(members.map((m) => m.gold));
    if (distinctGolds.size === 1) {
      if (allOk) constSlotWinCount += 1;
    } else {
      trueSlotSwitchCount += 1;
      if (allOk) trueSlotSwitchCorrect += 1;
    }

    const predKeys = members.map((m) => (useCalibrated ? (m.calibratedPredKey ?? m.predKey) : m.predKey));
    if (predKeys.every((pk) => pk === predKeys[0])) {
      constKeyGroupCount += 1;
    }

    for (let i = 0; i < members.length; i++) {
      for (let j = i + 1; j < members.length; j++) {
        const a = members[i]!;
        const b = members[j]!;
        if (a.gold === b.gold) continue;
        const probsA = useCalibrated ? (a.calibratedProbabilities ?? a.rawProbabilities) : a.rawProbabilities;
        const probsB = useCalibrated ? (b.calibratedProbabilities ?? b.rawProbabilities) : b.rawProbabilities;
        const pGoldAInA = probsA[a.labelIndex] ?? 0;
        const idxAInB = b.optionKeys.indexOf(a.gold);
        const pGoldAInB = idxAInB >= 0 ? (probsB[idxAInB] ?? 0) : 0;
        const pGoldBInB = probsB[b.labelIndex] ?? 0;
        const idxBInA = a.optionKeys.indexOf(b.gold);
        const pGoldBInA = idxBInA >= 0 ? (probsA[idxBInA] ?? 0) : 0;
        flipOrderCount += 1;
        if (pGoldAInA > pGoldAInB && pGoldBInB > pGoldBInA) {
          flipOrderCorrect += 1;
        }
      }
    }
  }

  return {
    pairCount,
    pairAccuracy: pairCount > 0 ? pairCorrect / pairCount : null,
    flipOrderCount,
    flipOrderAccuracy: flipOrderCount > 0 ? flipOrderCorrect / flipOrderCount : null,
    constSlotWinCount,
    trueSlotSwitchPairAccuracy: trueSlotSwitchCount > 0 ? trueSlotSwitchCorrect / trueSlotSwitchCount : null,
    constKeyGroupRate: pairCount > 0 ? constKeyGroupCount / pairCount : null,
  };
}

export function fitSacThresholdsOnDev(
  devRows: readonly ModelPredictionRow[],
  useCalibrated: boolean,
  delta = 0.10,
): { readonly threshold5Pct: number; readonly threshold1Pct: number } {
  const samples = devRows.map((r) => {
    const probs = useCalibrated ? (r.calibratedProbabilities ?? r.rawProbabilities) : r.rawProbabilities;
    const conf = r.parseFailed ? 0 : Math.max(...probs);
    const correct = useCalibrated ? r.calibratedCorrect === true : r.correct === true;
    return {
      confidence: Math.min(1, Math.max(0, conf)),
      correct,
      isOod: r.oodAbstained === true,
    };
  });
  const fit5 = fitSelectiveThresholdForMaxError(samples, { maxError: 0.05, delta });
  const fit1 = fitSelectiveThresholdForMaxError(samples, { maxError: 0.01, delta });
  return {
    threshold5Pct: fit5.threshold,
    threshold1Pct: fit1.threshold,
  };
}

export function evaluateSacOnTest(
  testRows: readonly ModelPredictionRow[],
  useCalibrated: boolean,
  maxError: number,
  threshold: number,
  delta = 0.10,
  evaluationTag: 'calibrated_oof' | 'empirical_sweep' = 'calibrated_oof',
): SacSummary {
  const samples = testRows.map((r) => {
    const probs = useCalibrated ? (r.calibratedProbabilities ?? r.rawProbabilities) : r.rawProbabilities;
    const conf = r.parseFailed ? 0 : Math.max(...probs);
    const correct = useCalibrated ? r.calibratedCorrect === true : r.correct === true;
    return {
      confidence: Math.min(1, Math.max(0, conf)),
      correct,
      isOod: r.oodAbstained === true,
    };
  });
  const evalRes = evaluateSafeAutomationAtThreshold(samples, {
    threshold,
    maxError,
    delta,
    evaluationTag,
  });
  const riskGuaranteeSatisfied = evalRes.riskGuaranteeSatisfied;
  const miscalibratedRiskBreach =
    evalRes.miscalibratedRiskBreach || (evalRes.acceptedCount > 0 && !riskGuaranteeSatisfied);
  const severeRiskBreach =
    maxError === 0.05 &&
    evalRes.empiricalErrorRate !== null &&
    evalRes.empiricalErrorRate > 0.075;

  const fitBonferroniMinZero = fitBonferroniMinZeroErrorSamples(maxError, delta);
  const evalSingleMinZero = evalSingleHypothesisMinZeroErrorSamples(maxError, delta);
  return {
    feasible: Number.isFinite(threshold) && evalRes.acceptedCount > 0,
    threshold: Number.isFinite(threshold) ? threshold : null,
    maxError,
    delta,
    minZeroErrorSamples: fitBonferroniMinZero,
    fitBonferroniMinZeroErrorSamples: fitBonferroniMinZero,
    evalSingleHypothesisMinZeroErrorSamples: evalSingleMinZero,
    totalCount: evalRes.totalCount,
    acceptedCount: evalRes.acceptedCount,
    acceptedErrors: evalRes.acceptedErrors,
    coverage: evalRes.coverage,
    empiricalErrorRate: evalRes.empiricalErrorRate,
    upperErrorBound: evalRes.upperErrorBound,
    riskGuaranteeSatisfied,
    miscalibratedRiskBreach,
    severeRiskBreach,
    evaluationTag: evalRes.evaluationTag,
  };
}

export function computeSuiteMetrics(params: {
  readonly modelLabel: string;
  readonly modeLabel: 'zero_shot' | 'dev_cal_calibrated';
  readonly testRows: readonly ModelPredictionRow[];
  readonly devRows?: readonly ModelPredictionRow[];
  readonly useCalibrated: boolean;
  readonly delta?: number;
}): SuiteMetrics {
  const { modelLabel, modeLabel, testRows, devRows, useCalibrated } = params;
  const delta = params.delta ?? 0.10;
  const count = testRows.length;
  const parseFailCount = testRows.filter((r) => r.parseFailed).length;
  const truncatedCount = testRows.filter((r) => r.truncated).length;

  const probsList = testRows.map((r) => {
    const p = useCalibrated ? (r.calibratedProbabilities ?? r.rawProbabilities) : r.rawProbabilities;
    return p;
  });
  const labels = testRows.map((r) => r.labelIndex);
  const corrects = testRows.map((r) =>
    useCalibrated ? r.calibratedCorrect === true : r.correct === true,
  );
  const correctCount = corrects.filter(Boolean).length;
  const accuracy = count > 0 ? correctCount / count : 0;
  const accuracyCI95 = computeClopperPearsonInterval(correctCount, Math.max(1, count));
  const confidences = probsList.map((p, idx) => (testRows[idx]!.parseFailed ? 0 : Math.max(...p)));

  const ece15 = count > 0 ? computeECE(probsList, labels, 15) : 0;
  const brier = count > 0 ? computeBrierScore(probsList, labels) : 0;
  const aurc = computeAurc(confidences, corrects);
  const mistakeLabels = corrects.map((ok) => (ok ? 0 : 1));
  const uncertaintyScores = confidences.map((c) => Math.min(1, Math.max(0, 1 - c)));
  const hasPosMistake = mistakeLabels.some((v) => v === 1);
  const hasNegCorrect = mistakeLabels.some((v) => v === 0);
  const mistakeDetectionAuroc =
    hasPosMistake && hasNegCorrect ? computeBinaryAUROC(uncertaintyScores, mistakeLabels) : null;

  let macroF1 = 0;
  try {
    const sameDim = probsList.every((p) => p.length === probsList[0]?.length);
    if (count > 0 && sameDim) {
      macroF1 = computeMacroF1(probsList, labels);
    } else if (count > 0) {
      // Macro-F1 across mixed-cardinality items computed per cardinality bucket weighted by count
      const byDim = new Map<number, { probs: number[][]; labels: number[] }>();
      for (let i = 0; i < count; i++) {
        const d = probsList[i]!.length;
        const b = byDim.get(d) ?? { probs: [], labels: [] };
        b.probs.push(probsList[i]!.slice());
        b.labels.push(labels[i]!);
        byDim.set(d, b);
      }
      let wSum = 0;
      for (const b of byDim.values()) {
        macroF1 += computeMacroF1(b.probs, b.labels) * b.probs.length;
        wSum += b.probs.length;
      }
      macroF1 = wSum > 0 ? macroF1 / wSum : 0;
    }
  } catch {
    macroF1 = accuracy;
  }

  const pairStats = computePairAndFlipMetrics(testRows, useCalibrated);

  let thresh5 = Number.POSITIVE_INFINITY;
  let thresh1 = Number.POSITIVE_INFINITY;
  let sacEvaluationTag: 'calibrated_oof' | 'empirical_sweep' = 'calibrated_oof';
  if (devRows && devRows.length > 0) {
    const fitted = fitSacThresholdsOnDev(devRows, useCalibrated, delta);
    thresh5 = fitted.threshold5Pct;
    thresh1 = fitted.threshold1Pct;
  } else {
    sacEvaluationTag = 'empirical_sweep';
    const fitted = fitSacThresholdsOnDev(testRows, useCalibrated, delta);
    thresh5 = fitted.threshold5Pct;
    thresh1 = fitted.threshold1Pct;
  }

  const sacAt5Pct = evaluateSacOnTest(testRows, useCalibrated, 0.05, thresh5, delta, sacEvaluationTag);
  const sacAt1Pct = evaluateSacOnTest(testRows, useCalibrated, 0.01, thresh1, delta, sacEvaluationTag);

  const latencies = testRows.map((r) => r.latencyMs).sort((a, b) => a - b);
  const promptTokensTotal = testRows.reduce((s, r) => s + r.promptTokens, 0);
  const outputTokensTotal = testRows.reduce((s, r) => s + r.outputTokens, 0);
  const wanEgressBytesTotal = testRows.reduce((s, r) => s + r.wanEgressBytes, 0);
  const usdTotal = testRows.reduce((s, r) => s + r.usdCost, 0);
  const usdPer1MDecisions = count > 0 ? (usdTotal / count) * 1_000_000 : 0;

  const cohVals = testRows
    .map((r) => r.complementCoherenceError)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
  const permVals = testRows
    .map((r) => r.permutationTvd)
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));

  return {
    modelLabel,
    modeLabel,
    count,
    parseFailCount,
    parseFailRate: count > 0 ? parseFailCount / count : 0,
    truncatedCount,
    accuracy,
    accuracyCI95,
    macroF1,
    pairCount: pairStats.pairCount,
    pairAccuracy: pairStats.pairAccuracy,
    flipOrderCount: pairStats.flipOrderCount,
    flipOrderAccuracy: pairStats.flipOrderAccuracy,
    constSlotWinCount: pairStats.constSlotWinCount,
    trueSlotSwitchPairAccuracy: pairStats.trueSlotSwitchPairAccuracy,
    constKeyGroupRate: pairStats.constKeyGroupRate,
    mistakeDetectionAuroc,
    ece15,
    brier,
    aurc,
    sacAt5Pct,
    sacAt1Pct,
    complementCoherenceError:
      cohVals.length > 0 ? cohVals.reduce((a, b) => a + b, 0) / cohVals.length : null,
    permutationTvd:
      permVals.length > 0 ? permVals.reduce((a, b) => a + b, 0) / permVals.length : null,
    latencyP50Ms: percentile(latencies, 0.5),
    latencyP95Ms: percentile(latencies, 0.95),
    promptTokensTotal,
    outputTokensTotal,
    wanEgressBytesTotal,
    usdTotal,
    usdPer1MDecisions,
  };
}

export function evaluateCascade(params: {
  readonly s1Label: string;
  readonly s2Label: string;
  readonly s1Rows: readonly ModelPredictionRow[];
  readonly s2Rows: readonly ModelPredictionRow[];
  readonly useCalibratedS1: boolean;
  readonly useOodAbstain?: boolean;
}): CascadeMetrics {
  const s2Map = new Map<string, ModelPredictionRow>();
  for (const r of params.s2Rows) {
    s2Map.set(r.id, r);
  }

  const paired: Array<{ s1: ModelPredictionRow; s2: ModelPredictionRow }> = [];
  for (const s1 of params.s1Rows) {
    const s2 = s2Map.get(s1.id);
    if (s2) {
      paired.push({ s1, s2 });
    }
  }

  const n = paired.length;
  if (n === 0) {
    return {
      s1Label: params.s1Label,
      s2Label: params.s2Label,
      itemCount: 0,
      s1Accuracy: 0,
      s2Accuracy: 0,
      mistakeDetectionAuroc: null,
      matchedProTargetGapPp: 1.0,
      bestMatchedPoint: null,
      threshold50PctLocal: null,
      curve: [],
    };
  }

  const s1OkList = paired.map(({ s1 }) =>
    params.useCalibratedS1 ? s1.calibratedCorrect === true : s1.correct === true,
  );
  const s2OkList = paired.map(({ s2 }) => s2.correct === true);
  const s1Accuracy = s1OkList.filter(Boolean).length / n;
  const s2Accuracy = s2OkList.filter(Boolean).length / n;

  const s1Confs = paired.map(({ s1 }) => {
    const probs = params.useCalibratedS1
      ? (s1.calibratedProbabilities ?? s1.rawProbabilities)
      : s1.rawProbabilities;
    return s1.parseFailed ? 0 : Math.max(...probs);
  });
  const useOod = params.useOodAbstain !== false;
  const uncertaintyScores = s1Confs.map((c, idx) => {
    const s1 = paired[idx]!.s1;
    let score = 1 - c;
    if (useOod && s1.oodAbstained) score = Math.max(score, 0.999);
    if (s1.isSingleton === false) score = Math.max(score, 0.85);
    return score;
  });
  const mistakeLabels = s1OkList.map((ok) => (ok ? 0 : 1));
  const hasMistakes = mistakeLabels.some((v) => v === 1);
  const hasCorrect = mistakeLabels.some((v) => v === 0);
  const mistakeDetectionAuroc =
    hasMistakes && hasCorrect ? computeBinaryAUROC(uncertaintyScores, mistakeLabels) : null;

  const totalS2Usd = paired.reduce((s, p) => s + p.s2.usdCost, 0);
  const totalS2Latency = paired.reduce((s, p) => s + p.s2.latencyMs, 0);

  const thresholds = [
    0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99, 0.995,
  ];
  const curve: CascadePoint[] = [];

  for (const tau of thresholds) {
    let localCount = 0;
    let escalatedCount = 0;
    let cascadeCorrect = 0;
    let cascadeUsd = 0;
    let cascadeLatency = 0;

    for (let i = 0; i < n; i++) {
      const { s1, s2 } = paired[i]!;
      const conf = s1Confs[i]!;
      const handleLocal = (!useOod || !s1.oodAbstained) && s1.isSingleton !== false && conf >= tau;
      if (handleLocal) {
        localCount += 1;
        if (s1OkList[i]) cascadeCorrect += 1;
        cascadeUsd += s1.usdCost;
        cascadeLatency += s1.latencyMs;
      } else {
        escalatedCount += 1;
        if (s2OkList[i]) cascadeCorrect += 1;
        cascadeUsd += s1.usdCost + s2.usdCost;
        cascadeLatency += s1.latencyMs + s2.latencyMs;
      }
    }

    const cascadeAccuracy = cascadeCorrect / n;
    const accuracyGapPp = (s2Accuracy - cascadeAccuracy) * 100;
    const usdSavedPct = totalS2Usd > 0 ? ((totalS2Usd - cascadeUsd) / totalS2Usd) * 100 : 100;
    const latencySavedPct =
      totalS2Latency > 0 ? ((totalS2Latency - cascadeLatency) / totalS2Latency) * 100 : 0;

    curve.push({
      threshold: tau,
      localCoverage: localCount / n,
      localCount,
      escalatedCount,
      cascadeAccuracy,
      s2Accuracy,
      accuracyGapPp,
      usdSavedPct,
      latencySavedPct,
    });
  }

  const matched = curve
    .filter((pt) => pt.accuracyGapPp <= 1.0)
    .sort((a, b) => b.localCoverage - a.localCoverage);
  const bestMatchedPoint = matched[0] ?? null;

  const halfPlus = curve
    .filter((pt) => pt.localCoverage >= 0.5)
    .sort((a, b) => a.accuracyGapPp - b.accuracyGapPp);
  const threshold50PctLocal = halfPlus[0] ?? null;

  return {
    s1Label: params.s1Label,
    s2Label: params.s2Label,
    itemCount: n,
    s1Accuracy,
    s2Accuracy,
    mistakeDetectionAuroc,
    matchedProTargetGapPp: 1.0,
    bestMatchedPoint,
    threshold50PctLocal,
    curve,
  };
}

export function normalizeDist(raw: readonly number[]): number[] {
  const clean = raw.map((x) => (Number.isFinite(x) && x > 0 ? x : 0));
  const sum = clean.reduce((a, b) => a + b, 0);
  if (sum <= 0) {
    return softmax(new Array<number>(raw.length).fill(0));
  }
  return clean.map((x) => x / sum);
}
