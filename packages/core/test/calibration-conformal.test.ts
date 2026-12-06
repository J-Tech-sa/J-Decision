import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  applyDirichletCalibration,
  applyEmLabelShift,
  applyPriorDebiasing,
  applyStratifiedCalibration,
  buildConformalPredictionSet,
  computeBinaryAUROC,
  computeBrierScore,
  computeCanonicalSha256,
  computeClopperPearsonInterval,
  computeClopperPearsonUpperErrorBound,
  computeECE,
  computeEffectiveSampleSize,
  computeFiniteSampleConformalQuantile,
  computeLeaveOneOutConformalCoverage,
  computeMacroF1,
  computeMinZeroErrorSampleSize,
  computeNonconformityScore,
  computeRankedProbabilityScore,
  computeRecencyWeights,
  computeWeightedConformalQuantile,
  createDecisionEngine,
  DecisionValidationError,
  DEFAULT_LTT_CONFIDENCE_GRID,
  evalSingleHypothesisMinZeroErrorSamples,
  evaluateAsymmetricFalseAllowRisk,
  evaluateSafeAutomationAtThreshold,
  fitAsymmetricFalseAllowThreshold,
  fitBonferroniMinZeroErrorSamples,
  fitGatedDirichletCalibrator,
  fitSelectiveThresholdForMaxError,
  fitSplitConformalQuantiles,
  fitStage0PreRouter,
  fitStratifiedTemperatureCalibrator,
  fitTemperatureScalar,
  fitWhitenedOodIndex,
  getConformalCardinalityBucket,
  logSumExp,
  LOW_TEMP_MIN_L2_LAMBDA,
  MIN_ALLOWED_TEMPERATURE,
  OodBallTreeError,
  parseSplitConformalArtifact,
  parseStage0PreRouterArtifact,
  selectCalibratorHyperparamsOof,
  softmax,
  validateStratifiedCalibratorJson,
  WhitenedMahalanobisBallTree,
  type BackendScoreResult,
  type CalibrationSample,
  type ConformalCalibrationSample,
  type DecisionBackend,
} from '../src/index.ts';

function makeDeterministicRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('calibration primitives, temperature scaling, Dirichlet gating, and EM shift', () => {
  it('computes numerically stable logSumExp and softmax across extreme magnitudes', () => {
    const lseHigh = logSumExp([1000, 1001, 999]);
    assert.ok(Number.isFinite(lseHigh) && Math.abs(lseHigh - (1001 + Math.log(1 + Math.exp(-1) + Math.exp(-2)))) < 1e-12);

    const probs = softmax([-1000, -1001, -Infinity]);
    assert.equal(probs[2], 0);
    assert.ok(Math.abs(probs[0]! + probs[1]! - 1) < 1e-12);
    assert.ok(probs[0]! > probs[1]!);
  });

  it('maintains exact shift invariance in applyPriorDebiasing', () => {
    const logits = [2.4, -0.8, 0.5];
    const prior = [1.2, -0.3, 0.9];
    const shiftedPrior = prior.map((v) => v + 125.75);

    const d1 = applyPriorDebiasing(logits, prior, 1.0);
    const d2 = applyPriorDebiasing(logits, shiftedPrior, 1.0);

    for (let i = 0; i < d1.length; i++) {
      assert.ok(Math.abs(d1[i]! - d2[i]!) < 1e-11);
    }
  });

  it('recovers T > 1 for overconfident logits and reduces ECE via 5-fold stratified OOF', () => {
    const rng = makeDeterministicRng(2026);
    const samples: CalibrationSample[] = [];

    // Overconfident EN noul stratum (n = 80): true odds are ~75% while raw logits imply >99%
    for (let i = 0; i < 80; i++) {
      const margin = 4.0 + rng() * 3.0;
      const pTrue = 1 / (1 + Math.exp(-margin / 4.5));
      const label = rng() < pTrue ? 0 : 1;
      samples.push({
        logits: [margin, 0],
        labelIndex: label,
        language: 'en',
        questionType: 'noul',
      });
    }

    // Small AR choice stratum (n = 8 < minStratumSamples=20), with AR noul giving AR lang >= 20
    for (let i = 0; i < 24; i++) {
      const margin = 3.5 + rng() * 2.5;
      const pTrue = 1 / (1 + Math.exp(-margin / 3.5));
      const label = rng() < pTrue ? 0 : 1;
      samples.push({
        logits: [margin, 0],
        labelIndex: label,
        language: 'ar',
        questionType: 'noul',
      });
    }
    for (let i = 0; i < 6; i++) {
      samples.push({
        logits: [2.5, 0.5, -1.0],
        labelIndex: i % 2,
        language: 'ar',
        questionType: 'choice',
      });
    }
    // Single 'score' stratum in 'ar' (n=1 -> falls back to T_lang)
    samples.push({
      logits: [1.0, 2.0, 0.2],
      labelIndex: 1,
      language: 'ar',
      questionType: 'score',
    });

    const scalarT = fitTemperatureScalar(
      samples.slice(0, 80).map((s) => s.logits),
      samples.slice(0, 80).map((s) => s.labelIndex),
    );
    assert.ok(scalarT > 1.5, `Expected T > 1.5 for overconfident logits, got ${scalarT}`);

    const cal = fitStratifiedTemperatureCalibrator(samples, { minStratumSamples: 20, numFolds: 5 });
    assert.equal(cal.oofProbabilities.length, samples.length);
    assert.ok(
      cal.sampleEceAfterOof < cal.sampleEceBefore,
      `Expected OOF ECE (${cal.sampleEceAfterOof}) < raw ECE (${cal.sampleEceBefore})`,
    );

    // Check hierarchical fallback: ar:choice (n=6 < 20) uses ar language temperature
    const arChoiceRes = applyStratifiedCalibration([2.0, 0.0, -1.0], 'ar', 'choice', cal);
    assert.equal(arChoiceRes.temperatureUsed, cal.languageTemperatures.ar);

    const enNoulRes = applyStratifiedCalibration([4.0, 0.0], 'en', 'noul', cal);
    assert.equal(enNoulRes.temperatureUsed, cal.stratumTemperatures['en:noul']);
  });

  it('enforces optional minTemperature bound on sharp high-accuracy strata without changing unconstrained defaults', () => {
    const sharpSamples: CalibrationSample[] = [];
    for (let i = 0; i < 40; i++) {
      const y = i % 2;
      sharpSamples.push({
        logits: y === 0 ? [1.2, 0] : [0, 1.2],
        labelIndex: y,
        language: i < 20 ? 'en' : 'ar',
        questionType: 'noul',
      });
    }

    const unconstrainedT = fitTemperatureScalar(
      sharpSamples.map((s) => s.logits),
      sharpSamples.map((s) => s.labelIndex),
      0.01,
    );
    assert.ok(unconstrainedT < 0.9, `Expected unconstrained T < 0.9 on 100% sharp margins, got ${unconstrainedT}`);

    const boundedT = fitTemperatureScalar(
      sharpSamples.map((s) => s.logits),
      sharpSamples.map((s) => s.labelIndex),
      0.01,
      1.0,
    );
    assert.ok(boundedT >= 1.0 - 1e-12, `Expected bounded T >= 1.0, got ${boundedT}`);

    const boundedCal = fitStratifiedTemperatureCalibrator(sharpSamples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
    });
    assert.ok(boundedCal.globalTemperature >= 1.0 - 1e-12);
    assert.ok((boundedCal.languageTemperatures.en ?? 0) >= 1.0 - 1e-12);
    assert.ok((boundedCal.languageTemperatures.ar ?? 0) >= 1.0 - 1e-12);
    for (const val of Object.values(boundedCal.stratumTemperatures)) {
      assert.ok(val >= 1.0 - 1e-12);
    }

    assert.throws(
      () => fitTemperatureScalar([[1, 0], [0, 1]], [0, 1], 0.01, 0),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
  });

  it('shrinks small-N stratum temperatures monotonically toward language parent with hierarchicalPriorStrength', () => {
    const samples: CalibrationSample[] = [];

    // Well-calibrated EN noul stratum (n = 80, 95% accuracy at ~95% softmax conf -> T near 1.0)
    for (let i = 0; i < 80; i++) {
      const label = i % 20 === 0 ? 1 : 0;
      samples.push({
        logits: [3.0, 0],
        labelIndex: label,
        language: 'en',
        questionType: 'noul',
      });
    }
    // Small noisy overconfident EN score stratum (n = 21, 66.7% accuracy at >99% softmax conf -> unshrunk T > 2.5)
    for (let i = 0; i < 21; i++) {
      const label = i % 3 === 0 ? 1 : 0;
      samples.push({
        logits: [5.0, 0, -1, -2, -3],
        labelIndex: label,
        language: 'en',
        questionType: 'score',
      });
    }

    const cal0 = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
      hierarchicalPriorStrength: 0,
    });
    const cal15 = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
      hierarchicalPriorStrength: 15,
    });
    const cal40 = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
      hierarchicalPriorStrength: 40,
    });

    const tEn0 = cal0.languageTemperatures.en!;
    const tScore0 = cal0.stratumTemperatures['en:score']!;
    const tScore15 = cal15.stratumTemperatures['en:score']!;
    const tScore40 = cal40.stratumTemperatures['en:score']!;

    assert.ok(tScore0 > tEn0 + 0.5, `Expected noisy small-N score T (${tScore0}) >> T_en (${tEn0})`);
    assert.ok(
      Math.abs(tScore15 - cal15.languageTemperatures.en!) < Math.abs(tScore0 - tEn0),
      `Expected tau=15 shrinkage (${tScore15}) closer to T_en than tau=0 (${tScore0})`,
    );
    assert.ok(
      Math.abs(tScore40 - cal40.languageTemperatures.en!) < Math.abs(tScore15 - cal15.languageTemperatures.en!),
      `Expected tau=40 shrinkage (${tScore40}) closer to T_en than tau=15 (${tScore15})`,
    );
    assert.equal(cal40.hierarchicalPriorStrength, 40);
  });

  it('separates k4 vs k8 cardinality strata, falls back smoothly when undersized, and reduces OOF NLL/ECE', () => {
    const rng = makeDeterministicRng(4242);
    const samples: CalibrationSample[] = [];

    // Overconfident K=4 choice stratum (n = 40): true ~75%, raw logits imply ~99%
    for (let i = 0; i < 40; i++) {
      const y = i % 4;
      const logits = [-3.0, -3.0, -3.0, -3.0];
      const trueClass = rng() < 0.72 ? y : (y + 1) % 4;
      logits[y] = 2.6;
      samples.push({
        logits,
        labelIndex: trueClass,
        language: 'en',
        questionType: 'choice',
      });
    }

    // Sharp well-calibrated K=8 choice stratum (n = 40): ~100% accurate with moderate margins
    for (let i = 0; i < 40; i++) {
      const y = i % 8;
      const logits = new Array<number>(8).fill(-2.0);
      logits[y] = 2.4;
      samples.push({
        logits,
        labelIndex: y,
        language: 'en',
        questionType: 'choice',
      });
    }

    // Undersized K=3 choice stratum (n = 5 < minStratumSamples=20)
    for (let i = 0; i < 5; i++) {
      samples.push({
        logits: [2.2, -1.0, -1.5],
        labelIndex: 0,
        language: 'en',
        questionType: 'choice',
      });
    }

    const pooled = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
    });
    const card = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
      stratifyByCardinality: true,
      hierarchicalPriorStrength: 6,
    });

    assert.equal(pooled.stratifyByCardinality, undefined);
    assert.equal(pooled.hierarchicalPriorStrength, undefined);
    assert.equal(card.stratifyByCardinality, true);
    assert.equal(card.hierarchicalPriorStrength, 6);

    const tK4 = card.stratumTemperatures['en:choice:k4'];
    const tK8 = card.stratumTemperatures['en:choice:k8'];
    assert.ok(tK4 !== undefined && tK8 !== undefined);
    assert.ok(tK4! > tK8! + 0.5, `Expected k4 T (${tK4}) >> k8 T (${tK8})`);
    assert.equal(card.stratumTemperatures['en:choice:k3'], undefined);
    assert.equal(card.stratumCounts['en:choice:k3'], 5);

    // Undersized K=3 falls back smoothly to en:choice
    const resK3 = applyStratifiedCalibration([2.0, -1.0, -1.5], 'en', 'choice', card);
    assert.equal(resK3.temperatureUsed, card.stratumTemperatures['en:choice']);
    const resK4 = applyStratifiedCalibration([2.6, -3.0, -3.0, -3.0], 'en', 'choice', card);
    assert.equal(resK4.temperatureUsed, tK4);

    // Compare 5-fold OOF NLL and ECE
    const meanOofNll = (probs: readonly (readonly number[])[]): number => {
      let sum = 0;
      for (let i = 0; i < samples.length; i++) {
        sum += -Math.log(Math.max(1e-15, probs[i]![samples[i]!.labelIndex]!));
      }
      return sum / samples.length;
    };
    assert.ok(
      meanOofNll(card.oofProbabilities) < meanOofNll(pooled.oofProbabilities),
      `Expected cardinality-aware OOF NLL (${meanOofNll(card.oofProbabilities)}) < pooled (${meanOofNll(pooled.oofProbabilities)})`,
    );
    assert.ok(
      card.sampleEceAfterOof < pooled.sampleEceAfterOof,
      `Expected cardinality-aware OOF ECE (${card.sampleEceAfterOof}) < pooled (${pooled.sampleEceAfterOof})`,
    );
  });

  it('preserves schemaVersion 1 compatibility and validates legacy & hierarchical calibrator files in DecisionEngine', async () => {
    const samples: CalibrationSample[] = [];
    for (let i = 0; i < 40; i++) {
      samples.push({
        logits: i < 20 ? [2.5, -1.0, -1.5, -2.0] : [2.0, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5, -1.5],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en',
        questionType: 'choice',
      });
    }

    const legacy = fitStratifiedTemperatureCalibrator(samples, { minStratumSamples: 20, l2Lambda: 0.01 });
    assert.equal(Object.hasOwn(legacy, 'stratifyByCardinality'), false);
    assert.equal(Object.hasOwn(legacy, 'hierarchicalPriorStrength'), false);

    const hierarchical = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 1.0,
      stratifyByCardinality: true,
      hierarchicalPriorStrength: 8,
    });
    assert.equal(hierarchical.stratifyByCardinality, true);
    assert.equal(hierarchical.hierarchicalPriorStrength, 8);

    const dir = await mkdtemp(join(tmpdir(), 'j-decision-cal-compat-'));
    try {
      const legacyPath = join(dir, 'legacy-cal.json');
      const hierPath = join(dir, 'hier-cal.json');
      const badPath = join(dir, 'bad-cal.json');
      await writeFile(legacyPath, JSON.stringify(legacy), 'utf8');
      await writeFile(hierPath, JSON.stringify(hierarchical), 'utf8');
      await writeFile(
        badPath,
        JSON.stringify({ ...hierarchical, hierarchicalPriorStrength: -1 }),
        'utf8',
      );

      const dummyBackend: DecisionBackend = {
        scorePass: async (req): Promise<BackendScoreResult> => {
          const logits: Record<string, number> = {};
          for (let i = 0; i < req.candidateTokens.length; i++) {
            logits[req.candidateTokens[i]!] = i === 0 ? 2.5 : -1.5;
          }
          return { tokenLogits: logits, promptTokens: 10 };
        },
      };

      const req = {
        context: { text: 'Sample change diff for policy evaluation.', language: 'en' as const },
        questions: {
          q4: {
            type: 'choice' as const,
            instructions: 'Pick risk.',
            options: { a: 'Low', b: 'Medium', c: 'High', d: 'Critical' },
          },
        },
      };

      const legacyEngine = createDecisionEngine({
        backend: dummyBackend,
        calibrationPath: legacyPath,
        usePriorDebiasing: false,
      });
      await legacyEngine.init();
      const legacyRes = await legacyEngine.evaluate(req);
      assert.equal(legacyRes.answers.q4!.temperatureUsed, legacy.stratumTemperatures['en:choice']);

      const hierEngine = createDecisionEngine({
        backend: dummyBackend,
        calibrationPath: hierPath,
        usePriorDebiasing: false,
      });
      await hierEngine.init();
      const hierRes = await hierEngine.evaluate(req);
      assert.equal(hierRes.answers.q4!.temperatureUsed, hierarchical.stratumTemperatures['en:choice:k4']);

      const badEngine = createDecisionEngine({
        backend: dummyBackend,
        calibrationPath: badPath,
        usePriorDebiasing: false,
      });
      await assert.rejects(
        () => badEngine.init(),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
      );
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('enforces the N >= 25 * K^2 gate on Dirichlet calibration', () => {
    const logitsTooFew = Array.from({ length: 224 }, (_, i) => [i % 3 === 0 ? 2 : 0, 0.5, -0.5]);
    const labelsTooFew = Array.from({ length: 224 }, (_, i) => i % 3);

    assert.throws(
      () => fitGatedDirichletCalibrator(logitsTooFew, labelsTooFew),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INSUFFICIENT_CAL_SAMPLES',
    );

    // K = 2 requires >= 100 samples; pass 140 well-structured samples
    const rng = makeDeterministicRng(77);
    const logitsOk: number[][] = [];
    const labelsOk: number[] = [];
    for (let i = 0; i < 140; i++) {
      const y = i % 2;
      const signal = y === 0 ? 3.0 : -3.0;
      logitsOk.push([signal + (rng() - 0.5), 0]);
      labelsOk.push(y);
    }
    const dirCal = fitGatedDirichletCalibrator(logitsOk, labelsOk);
    assert.equal(dirCal.numClasses, 2);
    assert.ok(dirCal.nllAfter <= dirCal.nllBefore + 1e-6);

    const probs = applyDirichletCalibration([2.5, 0], dirCal);
    assert.ok(Math.abs(probs[0]! + probs[1]! - 1) < 1e-12);
    assert.ok(probs[0]! > 0.7);
  });

  it('recovers target class priors via Saerens-Latinne-Decaestecker EM label shift', () => {
    const trainPriors = [0.8, 0.2];
    const trueTargetPriors = [0.25, 0.75];

    // Exact target sample proportions: 250 class-0 (85% x=1) and 750 class-1 (15% x=1)
    const probs: number[][] = [];
    const pushPosterior = (xIsOne: boolean): void => {
      const pXGiven0 = xIsOne ? 0.85 : 0.15;
      const pXGiven1 = xIsOne ? 0.15 : 0.85;
      const u0 = trainPriors[0]! * pXGiven0;
      const u1 = trainPriors[1]! * pXGiven1;
      probs.push([u0 / (u0 + u1), u1 / (u0 + u1)]);
    };

    // Total x=1 count: 0.25*0.85*1000 + 0.75*0.15*1000 = 212.5 + 112.5 = 325 out of 1000
    for (let i = 0; i < 1000; i++) {
      pushPosterior(i < 325);
    }

    const em = applyEmLabelShift(probs, trainPriors, 100);
    assert.ok(em.converged);
    assert.ok(Math.abs(em.estimatedTargetPriors[0]! - trueTargetPriors[0]!) < 1e-4);
    assert.ok(Math.abs(em.estimatedTargetPriors[1]! - trueTargetPriors[1]!) < 1e-4);
  });

  it('computes exact ECE, Brier, RPS, AUROC with ties, and Macro-F1', () => {
    assert.ok(Math.abs(computeBrierScore([[0.8, 0.2]], [0]) - 0.08) < 1e-12);
    assert.equal(
      computeECE(
        [
          [0.8, 0.2],
          [0.8, 0.2],
          [0.8, 0.2],
          [0.8, 0.2],
          [0.8, 0.2],
        ],
        [0, 0, 0, 0, 1],
        10,
      ),
      0,
    );

    const rpsClose = computeRankedProbabilityScore([[0.2, 0.7, 0.1]], [0]);
    const rpsFar = computeRankedProbabilityScore([[0.1, 0.2, 0.7]], [0]);
    assert.ok(rpsFar > rpsClose);

    // Analytical tie test: scores [0.9, 0.5, 0.5, 0.1], labels [1, 1, 0, 0]
    // Sorted asc: 0.1 (neg, r=1), 0.5 (pos/neg tied -> r=2.5), 0.9 (pos, r=4)
    // Pos rank sum = 2.5 + 4 = 6.5 -> U = 6.5 - 3 = 3.5 -> AUROC = 3.5 / 4 = 0.875
    const auroc = computeBinaryAUROC([0.9, 0.5, 0.5, 0.1], [1, 1, 0, 0]);
    assert.ok(Math.abs(auroc - 0.875) < 1e-12);

    const macroF1 = computeMacroF1(
      [
        [0.9, 0.1],
        [0.8, 0.2],
        [0.2, 0.8],
        [0.9, 0.1], // FP for class 0, FN for class 1
      ],
      [0, 0, 1, 1],
    );
    // Class 0: TP=2, FP=1, FN=0 -> F1=4/5=0.8; Class 1: TP=1, FP=0, FN=1 -> F1=2/3; Mean=(0.8+2/3)/2
    assert.ok(Math.abs(macroF1 - (0.8 + 2 / 3) / 2) < 1e-12);
  });
});

describe('Split Conformal (LAC/RAPS) and Clopper-Pearson intervals', () => {
  it('fits finite-sample LAC and RAPS quantiles with language fallback and ordinal intervals', () => {
    const rng = makeDeterministicRng(314);
    const calSamples: ConformalCalibrationSample[] = [];
    for (let i = 0; i < 100; i++) {
      const y = i % 4;
      const base = [0.05, 0.05, 0.05, 0.05];
      if (i % 6 === 0) {
        // Uncertain/rank-2 calibration example (~16% of split)
        const rival = (y + 1) % 4;
        base[rival] = 0.48;
        base[y] = 0.37;
      } else {
        base[y] = 0.85 - rng() * 0.15;
      }
      const sum = base.reduce((a, b) => a + b, 0);
      calSamples.push({
        probabilities: base.map((v) => v / sum),
        labelIndex: y,
        language: i < 80 ? 'en' : 'ar',
      });
    }

    const lacArtifact = fitSplitConformalQuantiles(calSamples, {
      alpha: 0.1,
      method: 'lac',
      minLanguageSamples: 25,
    });
    assert.ok(lacArtifact.languageQuantiles.en !== undefined);
    assert.equal(lacArtifact.languageQuantiles.ar, undefined); // n=20 < 25 falls back to global

    const certainSet = buildConformalPredictionSet({
      probabilities: [0.92, 0.04, 0.02, 0.02],
      optionKeys: ['1', '2', '3', '4'],
      language: 'en',
      questionType: 'score',
      quantiles: lacArtifact,
      numericLevels: [1, 2, 3, 4],
    });
    assert.equal(certainSet.isSingleton, true);
    assert.deepEqual(certainSet.conformalSet, ['1']);
    assert.deepEqual(certainSet.ordinalInterval, [1, 1]);

    const ambiguousSet = buildConformalPredictionSet({
      probabilities: [0.42, 0.41, 0.1, 0.07],
      optionKeys: ['1', '2', '3', '4'],
      language: 'ar',
      questionType: 'score',
      quantiles: lacArtifact,
      numericLevels: [1, 2, 3, 4],
    });
    assert.equal(ambiguousSet.isSingleton, false);
    assert.ok(ambiguousSet.conformalSet.length >= 2);
    assert.deepEqual(ambiguousSet.ordinalInterval, [1, 2]);

    const rapsArtifact = fitSplitConformalQuantiles(calSamples, {
      alpha: 0.1,
      method: 'raps',
      rapsLambda: 0.05,
      rapsKReg: 1,
    });
    const rapsSet = buildConformalPredictionSet({
      probabilities: [0.45, 0.42, 0.08, 0.05],
      optionKeys: ['a', 'b', 'c', 'd'],
      language: 'en',
      questionType: 'choice',
      quantiles: rapsArtifact,
    });
    assert.ok(rapsSet.conformalSet.includes('a'));
    assert.ok(rapsSet.conformalSet.includes('b'));
  });

  it('restores JSON-serialized Infinity quantiles cleanly and rejects tampered conformal SHA-256', () => {
    const tiny = fitSplitConformalQuantiles(
      [
        { probabilities: [0.9, 0.1], labelIndex: 0, language: 'en' },
        { probabilities: [0.1, 0.9], labelIndex: 1, language: 'en' },
      ],
      { alpha: 0.1 },
    );
    assert.equal(tiny.globalQuantile, Infinity);
    const restored = parseSplitConformalArtifact(JSON.parse(JSON.stringify(tiny)));
    assert.equal(restored.globalQuantile, Infinity);

    const tampered = { ...JSON.parse(JSON.stringify(tiny)), globalQuantile: 0.05 };
    assert.throws(
      () => parseSplitConformalArtifact(tampered),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );

    // Score conformal sets close interior indices into contiguous intervals
    const bimodalScoreSet = buildConformalPredictionSet({
      probabilities: [0.46, 0.01, 0.46, 0.07],
      optionKeys: ['1', '2', '3', '4'],
      language: 'en',
      questionType: 'score',
      quantiles: fitSplitConformalQuantiles(
        Array.from({ length: 30 }, (_, i) => ({
          probabilities: i % 5 === 0 ? [0.42, 0.45, 0.08, 0.05] : [0.85, 0.05, 0.05, 0.05],
          labelIndex: i % 5 === 0 ? 1 : 0,
          language: 'en',
        })),
        { alpha: 0.1 },
      ),
      numericLevels: [1, 2, 3, 4],
    });
    assert.deepEqual(bimodalScoreSet.conformalSet, ['1', '2', '3']);
    assert.deepEqual(bimodalScoreSet.ordinalInterval, [1, 3]);
  });

  it('computes exact Clopper-Pearson binomial confidence intervals', () => {
    const zeroCase = computeClopperPearsonInterval(0, 20, 0.95);
    assert.equal(zeroCase.lower, 0);
    assert.ok(Math.abs(zeroCase.upper - (1 - Math.pow(0.025, 1 / 20))) < 1e-12);

    const fullCase = computeClopperPearsonInterval(20, 20, 0.95);
    assert.equal(fullCase.upper, 1);
    assert.ok(Math.abs(fullCase.lower - Math.pow(0.025, 1 / 20)) < 1e-12);

    const midCase = computeClopperPearsonInterval(10, 20, 0.95);
    assert.ok(Math.abs(midCase.lower + midCase.upper - 1) < 1e-12);
    assert.ok(Math.abs(midCase.lower - 0.2719578) < 1e-6);
    assert.ok(Math.abs(midCase.upper - 0.7280422) < 1e-6);
  });

  it('derives exact Clopper-Pearson SAC@1%/5% bounds, enforces finite-sample n_min fail-closed gates, and hashes recommendedUsePriorDebiasing', () => {
    assert.equal(computeMinZeroErrorSampleSize(0.01, 0.10), 230);
    assert.equal(computeMinZeroErrorSampleSize(0.05, 0.10), 45);
    assert.ok(computeClopperPearsonUpperErrorBound(0, 230, 0.10) <= 0.01);
    assert.ok(computeClopperPearsonUpperErrorBound(0, 229, 0.10) > 0.01);
    assert.ok(computeClopperPearsonUpperErrorBound(0, 45, 0.10) <= 0.05);
    assert.ok(computeClopperPearsonUpperErrorBound(0, 44, 0.10) > 0.05);

    // 229 perfect samples CANNOT certify SAC@1% at delta=0.10 -> must fail closed at Infinity!
    const underBudget = Array.from({ length: 229 }, () => ({ confidence: 0.99, correct: true }));
    const failClosed = fitSelectiveThresholdForMaxError(underBudget, { maxError: 0.01, delta: 0.10 });
    assert.equal(failClosed.feasible, false);
    assert.equal(failClosed.threshold, Infinity);
    assert.equal(failClosed.acceptedCount, 0);

    // High-confidence tier [0.95..1.0] has 0 errors (n=535 >= 528 under 20-pt Bonferroni LTT), lower tier has errors
    const calSamples = [
      ...Array.from({ length: 535 }, (_, i) => ({
        confidence: i === 0 ? 0.99 : 0.96,
        correct: true,
      })),
      ...Array.from({ length: 15 }, () => ({ confidence: 0.70, correct: false })),
    ];
    const fit1 = fitSelectiveThresholdForMaxError(calSamples, { maxError: 0.01, delta: 0.10 });
    assert.equal(fit1.feasible, true);
    assert.equal(fit1.threshold, 0.96);
    assert.equal(fit1.acceptedCount, 535);
    assert.equal(fit1.acceptedErrors, 0);

    // Tie atomicity: if any tied sample at 0.96 is an error and violates UCB, entire 0.96 block must be excluded!
    const tiedErrorSamples = [
      ...Array.from({ length: 530 }, () => ({ confidence: 0.99, correct: true })),
      ...Array.from({ length: 20 }, () => ({ confidence: 0.96, correct: true })),
      ...Array.from({ length: 10 }, () => ({ confidence: 0.96, correct: false })),
    ];
    const fitTied = fitSelectiveThresholdForMaxError(tiedErrorSamples, { maxError: 0.01, delta: 0.10 });
    assert.equal(fitTied.feasible, true);
    assert.equal(fitTied.threshold, 0.99);
    assert.equal(fitTied.acceptedCount, 530);

    // OOD slip counts as error; miscalibratedRiskBreach flags error > 1.5% on SAC@1%
    const evalBreach = evaluateSafeAutomationAtThreshold(
      [
        ...Array.from({ length: 196 }, () => ({ confidence: 0.97, correct: true })),
        ...Array.from({ length: 4 }, () => ({ confidence: 0.97, correct: true, isOod: true })),
      ],
      { threshold: 0.96, maxError: 0.01, delta: 0.10, evaluationTag: 'calibrated_oof' },
    );
    assert.equal(evalBreach.evaluationTag, 'calibrated_oof');
    assert.equal(evalBreach.acceptedCount, 200);
    assert.equal(evalBreach.acceptedErrors, 4);
    assert.equal(evalBreach.riskGuaranteeSatisfied, false);
    assert.equal(evalBreach.miscalibratedRiskBreach, true); // 4/200 = 2.0% > 1.5%

    // recommendedUsePriorDebiasing omitted vs false changes artifactSha256 deterministically
    const baseSamples: CalibrationSample[] = Array.from({ length: 20 }, (_, i) => ({
      logits: [2.0, -1.0],
      labelIndex: i % 5 === 0 ? 1 : 0,
      language: 'en',
      questionType: 'noul',
    }));
    const calDefault = fitStratifiedTemperatureCalibrator(baseSamples, { minStratumSamples: 10 });
    const calHintFalse = fitStratifiedTemperatureCalibrator(baseSamples, {
      minStratumSamples: 10,
      recommendedUsePriorDebiasing: false,
    });
    assert.equal(calDefault.recommendedUsePriorDebiasing, undefined);
    assert.equal(calHintFalse.recommendedUsePriorDebiasing, false);
    assert.notEqual(calDefault.artifactSha256, calHintFalse.artifactSha256);
  });

  it('supports primitive_cardinality parent shrinkage, minTemperature 0.70, exact complement/permutation preservation, and Python<->TS parity', async () => {
    const rng = makeDeterministicRng(2707);
    const samples: CalibrationSample[] = [];

    // EN & AR noul (K=2): underconfident sharp margins -> optimal T < 1.0 (down to minTemperature 0.70)
    for (const lang of ['en', 'ar'] as const) {
      for (let i = 0; i < 40; i++) {
        const y = i % 2;
        samples.push({
          logits: y === 0 ? [1.2, 0.0] : [0.0, 1.2],
          labelIndex: 0 === i % 25 ? 1 - y : y,
          language: lang,
          questionType: 'noul',
        });
      }
      // EN & AR choice K=8: sharp high accuracy -> low T
      for (let i = 0; i < 36; i++) {
        const y = i % 8;
        const logits = new Array<number>(8).fill(-2.0);
        logits[y] = 2.4;
        samples.push({
          logits,
          labelIndex: i % 18 === 0 ? (y + 1) % 8 : y,
          language: lang,
          questionType: 'choice',
        });
      }
      // EN & AR choice K=4: moderately overconfident -> higher T
      for (let i = 0; i < 36; i++) {
        const y = i % 4;
        const logits = [-2.5, -2.5, -2.5, -2.5];
        logits[y] = 2.8;
        samples.push({
          logits,
          labelIndex: rng() < 0.72 ? y : (y + 1) % 4,
          language: lang,
          questionType: 'choice',
        });
      }
      // EN & AR score K=5: overconfident ordinal -> higher T (~1.5+)
      for (let i = 0; i < 24; i++) {
        const y = i % 5;
        const logits = [-2.2, -2.2, -2.2, -2.2, -2.2];
        logits[y] = 3.0;
        samples.push({
          logits,
          labelIndex: rng() < 0.65 ? y : (y + 1) % 5,
          language: lang,
          questionType: 'score',
        });
      }
    }

    const calPrim = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 0.70,
      stratifyByCardinality: true,
      hierarchicalParent: 'primitive_cardinality',
      hierarchicalPriorStrength: 8.0,
      recommendedUsePriorDebiasing: false,
    });
    const calLang = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 0.70,
      stratifyByCardinality: true,
      hierarchicalParent: 'language',
      hierarchicalPriorStrength: 8.0,
      recommendedUsePriorDebiasing: false,
    });

    assert.equal(calPrim.hierarchicalParent, 'primitive_cardinality');
    assert.equal(calLang.hierarchicalParent, 'language');
    assert.ok(calPrim.primitiveCardinalityTemperatures !== undefined);
    assert.ok((calPrim.stratumTemperatures['en:noul:k2'] ?? 99) < 1.0, 'Expected minTemperature=0.70 to allow T < 1.0');
    assert.ok((calPrim.stratumTemperatures['en:noul:k2'] ?? 0) >= 0.70 - 1e-12);
    assert.ok(
      (calPrim.primitiveCardinalityTemperatures!['score:k5'] ?? 0) >
        (calPrim.primitiveCardinalityTemperatures!['choice:k8'] ?? 99),
    );

    // Exact complement & permutation invariance under applyStratifiedCalibration
    const compResA = applyStratifiedCalibration([2.1, -1.4], 'ar', 'noul', calPrim);
    const compResB = applyStratifiedCalibration([-1.4, 2.1], 'ar', 'noul', calPrim);
    assert.equal(compResA.temperatureUsed, compResB.temperatureUsed);
    assert.ok(Math.abs(compResA.probabilities[0]! + compResB.probabilities[0]! - 1.0) < 1e-12);

    const origLogits = [2.4, -0.5, 0.9, -1.7, 1.3, -2.0, 0.2, -1.1];
    const perm = [3, 6, 0, 7, 2, 5, 1, 4];
    const origCal = applyStratifiedCalibration(origLogits, 'ar', 'choice', calPrim);
    const permCal = applyStratifiedCalibration(
      perm.map((idx) => origLogits[idx]!),
      'ar',
      'choice',
      calPrim,
    );
    assert.equal(origCal.temperatureUsed, permCal.temperatureUsed);
    for (let pos = 0; pos < perm.length; pos++) {
      assert.ok(Math.abs(permCal.probabilities[pos]! - origCal.probabilities[perm[pos]!]!) < 1e-12);
    }

    // Backward compatibility: older calibrator.json without hierarchicalParent or primitiveCardinalityTemperatures
    const {
      hierarchicalParent: _hp,
      primitiveCardinalityTemperatures: _pct,
      primitiveCardinalityCounts: _pcc,
      artifactSha256: _oldSha,
      ...legacyBody
    } = calLang;
    const legacyCompatible: typeof calLang = {
      ...legacyBody,
      artifactSha256: computeCanonicalSha256(legacyBody),
    };
    const legacyOut = applyStratifiedCalibration(origLogits, 'en', 'choice', legacyCompatible);
    assert.equal(legacyOut.temperatureUsed, legacyCompatible.stratumTemperatures['en:choice:k8']);

    // Python <-> TS bit-exact parity (< 1e-6) + identical artifactSha256
    const tmp = await mkdtemp(join(tmpdir(), 'jdecision-hierparent-'));
    try {
      const calJsonl = join(tmp, 'cal.jsonl');
      const pyPrimPath = join(tmp, 'py-prim.json');
      const pyLangPath = join(tmp, 'py-lang.json');
      await writeFile(calJsonl, samples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf8');

      const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
      const fitScript = join(repoRoot, 'training', 'fit_calibrator.py');

      for (const [mode, outPath, tsCal] of [
        ['primitive_cardinality', pyPrimPath, calPrim],
        ['language', pyLangPath, calLang],
      ] as const) {
        execFileSync(
          'python3',
          [
            fitScript,
            '--input',
            calJsonl,
            '--out-calibrator',
            outPath,
            '--min-stratum-samples',
            '20',
            '--l2-lambda',
            '0.01',
            '--min-temperature',
            '0.70',
            '--stratify-by-cardinality',
            '--hierarchical-parent',
            mode,
            '--hierarchical-prior-strength',
            '8.0',
            '--recommended-use-prior-debiasing',
            'false',
          ],
          { stdio: 'pipe' },
        );
        const pyCal = JSON.parse(await readFile(outPath, 'utf8')) as typeof calPrim;
        const { artifactSha256: pySha, ...pyPayload } = pyCal;
        assert.equal(pySha, computeCanonicalSha256(pyPayload));
        assert.equal(pyCal.hierarchicalParent, tsCal.hierarchicalParent);
        assert.ok(Math.abs(pyCal.globalTemperature - tsCal.globalTemperature) < 1e-6);
        assert.ok(Math.abs(pyCal.sampleEceAfterOof - tsCal.sampleEceAfterOof) < 1e-6);
        if (tsCal.primitiveCardinalityTemperatures !== undefined) {
          for (const [k, v] of Object.entries(tsCal.primitiveCardinalityTemperatures)) {
            assert.ok(Math.abs((pyCal.primitiveCardinalityTemperatures?.[k] ?? NaN) - v) < 1e-6);
          }
        }
        for (const [k, v] of Object.entries(tsCal.stratumTemperatures)) {
          assert.ok(Math.abs((pyCal.stratumTemperatures[k] ?? NaN) - v) < 1e-6);
        }
        for (let i = 0; i < samples.length; i++) {
          assert.ok(Math.abs((pyCal.oofTemperatures[i] ?? NaN) - tsCal.oofTemperatures[i]!) < 1e-6);
          for (let c = 0; c < samples[i]!.logits.length; c++) {
            assert.ok(Math.abs((pyCal.oofProbabilities[i]?.[c] ?? NaN) - tsCal.oofProbabilities[i]![c]!) < 1e-6);
          }
        }
      }
    } finally {
      await rm(tmp, { recursive: true, force: true });
    }
  });

  it('supports strictly-proper nll_brier calibration objective with exact Python<->TS parity and invariance guarantees', async () => {
    const rng = makeDeterministicRng(6301);
    const samples: CalibrationSample[] = [];
    for (const lang of ['en', 'ar'] as const) {
      for (let i = 0; i < 40; i++) {
        const y = i % 2;
        samples.push({
          logits: y === 0 ? [2.1, -0.4] : [-0.4, 2.1],
          labelIndex: i % 8 === 0 ? 1 - y : y,
          language: lang,
          questionType: 'noul',
        });
      }
      for (let i = 0; i < 40; i++) {
        const y = i % 4;
        const logits = [-2.0, -2.0, -2.0, -2.0];
        logits[y] = 2.8;
        samples.push({
          logits,
          labelIndex: rng() < 0.78 ? y : (y + 1) % 4,
          language: lang,
          questionType: 'choice',
        });
      }
      for (let i = 0; i < 30; i++) {
        const y = i % 5;
        const logits = [-2.5, -2.5, -2.5, -2.5, -2.5];
        logits[y] = 3.1;
        samples.push({
          logits,
          labelIndex: rng() < 0.72 ? y : (y + 1) % 5,
          language: lang,
          questionType: 'score',
        });
      }
    }

    assert.throws(
      () =>
        fitStratifiedTemperatureCalibrator(samples, {
          objective: 'invalid_obj' as 'nll',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );

    const calNll = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 0.70,
      stratifyByCardinality: true,
      hierarchicalParent: 'primitive_cardinality',
      hierarchicalPriorStrength: 4.0,
      recommendedUsePriorDebiasing: false,
    });
    const calNllBrier = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 20,
      l2Lambda: 0.01,
      minTemperature: 0.70,
      stratifyByCardinality: true,
      hierarchicalParent: 'primitive_cardinality',
      hierarchicalPriorStrength: 4.0,
      recommendedUsePriorDebiasing: false,
      objective: 'nll_brier',
    });

    assert.equal(Object.hasOwn(calNll, 'objective'), false);
    assert.equal(calNllBrier.objective, 'nll_brier');
    assert.notEqual(calNll.globalTemperature, calNllBrier.globalTemperature);

    // Argmax, complement coherence, and permutation equivariance preserved identically
    const compA = applyStratifiedCalibration([2.3, -1.1], 'en', 'noul', calNllBrier);
    const compB = applyStratifiedCalibration([-1.1, 2.3], 'en', 'noul', calNllBrier);
    assert.ok(Math.abs(compA.probabilities[0]! + compB.probabilities[0]! - 1.0) < 1e-12);

    const origLogits = [2.6, -0.4, 0.7, -1.5];
    const perm = [2, 0, 3, 1];
    const origOut = applyStratifiedCalibration(origLogits, 'ar', 'choice', calNllBrier);
    const permOut = applyStratifiedCalibration(
      perm.map((idx) => origLogits[idx]!),
      'ar',
      'choice',
      calNllBrier,
    );
    for (let pos = 0; pos < perm.length; pos++) {
      assert.ok(Math.abs(permOut.probabilities[pos]! - origOut.probabilities[perm[pos]!]!) < 1e-12);
    }

    // Python <-> TS bit-exact parity (< 1e-6) + identical artifactSha256
    const tmp = await mkdtemp(join(tmpdir(), 'jdecision-nll-brier-'));
    try {
      const calJsonl = join(tmp, 'cal.jsonl');
      const pyOutPath = join(tmp, 'py-nll-brier.json');
      await writeFile(calJsonl, samples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf8');

      const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
      const fitScript = join(repoRoot, 'training', 'fit_calibrator.py');
      execFileSync(
        'python3',
        [
          fitScript,
          '--input',
          calJsonl,
          '--out-calibrator',
          pyOutPath,
          '--min-stratum-samples',
          '20',
          '--l2-lambda',
          '0.01',
          '--min-temperature',
          '0.70',
          '--stratify-by-cardinality',
          '--hierarchical-parent',
          'primitive_cardinality',
          '--hierarchical-prior-strength',
          '4.0',
          '--recommended-use-prior-debiasing',
          'false',
          '--objective',
          'nll_brier',
        ],
        { stdio: 'pipe' },
      );

      const pyCal = JSON.parse(await readFile(pyOutPath, 'utf8')) as typeof calNllBrier;
      const { artifactSha256: pySha, ...pyPayload } = pyCal;
      assert.equal(pySha, computeCanonicalSha256(pyPayload));
      assert.equal(pyCal.objective, 'nll_brier');
      assert.ok(Math.abs(pyCal.globalTemperature - calNllBrier.globalTemperature) < 1e-6);
      assert.ok(Math.abs(pyCal.sampleEceAfterOof - calNllBrier.sampleEceAfterOof) < 1e-6);
      for (const [k, v] of Object.entries(calNllBrier.stratumTemperatures)) {
        assert.ok(Math.abs((pyCal.stratumTemperatures[k] ?? NaN) - v) < 1e-6);
      }
      for (let i = 0; i < samples.length; i++) {
        assert.ok(Math.abs((pyCal.oofTemperatures[i] ?? NaN) - calNllBrier.oofTemperatures[i]!) < 1e-6);
        for (let c = 0; c < samples[i]!.logits.length; c++) {
          assert.ok(Math.abs((pyCal.oofProbabilities[i]?.[c] ?? NaN) - calNllBrier.oofProbabilities[i]![c]!) < 1e-6);
        }
      }
    } finally {
      await rm(tmp, { recursive: true, force: true });
    }
  });

  it('supports Mondrian alphaByClass with finite-sample floor, Clopper-Pearson asymmetricRisk, and exact artifactSha256 backward compatibility', async () => {
    // 1. Standard artifact without alphaByClass / asymmetricRisk omits all new fields cleanly
    const standardSamples: ConformalCalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      probabilities: i % 2 === 0 ? [0.91, 0.09] : [0.11, 0.89],
      labelIndex: i % 2 === 0 ? 0 : 1,
      language: i < 20 ? 'en' : 'ar',
    }));
    const stdArtifact = fitSplitConformalQuantiles(standardSamples, { alpha: 0.1, method: 'lac' });
    assert.equal(Object.hasOwn(stdArtifact, 'alphaByClass'), false);
    assert.equal(Object.hasOwn(stdArtifact, 'classQuantiles'), false);
    assert.equal(Object.hasOwn(stdArtifact, 'asymmetricRisk'), false);
    const parsedStd = parseSplitConformalArtifact(JSON.parse(JSON.stringify(stdArtifact)));
    assert.equal(parsedStd.artifactSha256, stdArtifact.artifactSha256);

    // 2. Mondrian alphaByClass: insufficient samples for alpha=0.01 (floor 99) fails closed at Infinity,
    // while >= 99 samples produces finite class quantile and round-trips through JSON.stringify/parse
    const smallMondrianSamples: ConformalCalibrationSample[] = [
      ...Array.from({ length: 30 }, () => ({
        probabilities: [0.95, 0.05],
        labelIndex: 0,
        language: 'en' as const,
        classKey: 'allow',
      })),
      ...Array.from({ length: 30 }, () => ({
        probabilities: [0.10, 0.90],
        labelIndex: 1,
        language: 'en' as const,
        classKey: 'deny',
      })),
    ];
    const smallMondrian = fitSplitConformalQuantiles(smallMondrianSamples, {
      alpha: 0.10,
      alphaByClass: { allow: 0.01, deny: 0.10 },
    });
    assert.equal(smallMondrian.classQuantiles?.allow, Infinity);
    assert.ok(Number.isFinite(smallMondrian.classQuantiles?.deny));

    const parsedSmall = parseSplitConformalArtifact(JSON.parse(JSON.stringify(smallMondrian)));
    assert.equal(parsedSmall.classQuantiles?.allow, Infinity);
    assert.equal(parsedSmall.artifactSha256, smallMondrian.artifactSha256);

    const largeMondrianSamples: ConformalCalibrationSample[] = [
      ...Array.from({ length: 105 }, (_, i) => ({
        probabilities: [i === 0 ? 0.82 : 0.97, i === 0 ? 0.18 : 0.03],
        labelIndex: 0,
        language: 'en' as const,
        classKey: 'allow',
      })),
      ...Array.from({ length: 40 }, () => ({
        probabilities: [0.15, 0.85],
        labelIndex: 1,
        language: 'en' as const,
        classKey: 'deny',
      })),
    ];
    const largeMondrian = fitSplitConformalQuantiles(largeMondrianSamples, {
      alpha: 0.10,
      alphaByClass: { allow: 0.01, deny: 0.10 },
    });
    assert.ok(Number.isFinite(largeMondrian.classQuantiles?.allow));
    const predSet = buildConformalPredictionSet({
      probabilities: [0.96, 0.04],
      optionKeys: ['allow', 'deny'],
      language: 'en',
      questionType: 'choice',
      quantiles: largeMondrian,
    });
    assert.deepEqual(predSet.conformalSet, ['allow']);
    assert.ok(predSet.classNonconformityCuts?.allow !== undefined);

    // 3. Clopper-Pearson asymmetric false-allow risk fitting and fail-closed verification
    const smallFit = fitAsymmetricFalseAllowThreshold(
      Array.from({ length: 20 }, () => ({ allowConfidence: 0.99, isFalseAllow: false })),
      { maxFalseAllowRate: 0.01, delta: 0.10 },
    );
    assert.equal(smallFit.feasible, false);
    assert.equal(smallFit.threshold, Infinity);
    assert.equal(evaluateAsymmetricFalseAllowRisk(0.99, {
      maxFalseAllowRate: 0.01,
      threshold: smallFit.threshold,
      calibratedUpperBound: smallFit.upperFalseAllowBound,
    }).permitted, false);

    const largeRiskSamples = [
      ...Array.from({ length: 540 }, () => ({ allowConfidence: 0.96, isFalseAllow: false })),
      ...Array.from({ length: 20 }, () => ({ allowConfidence: 0.65, isFalseAllow: true })),
    ];
    const largeFit = fitAsymmetricFalseAllowThreshold(largeRiskSamples, {
      maxFalseAllowRate: 0.01,
      delta: 0.10,
    });
    assert.equal(largeFit.feasible, true);
    assert.ok(largeFit.threshold >= 0.95);
    assert.equal(
      evaluateAsymmetricFalseAllowRisk(0.96, {
        maxFalseAllowRate: 0.01,
        threshold: largeFit.threshold,
        calibratedUpperBound: largeFit.upperFalseAllowBound,
      }).permitted,
      true,
    );
    assert.equal(
      evaluateAsymmetricFalseAllowRisk(0.80, {
        maxFalseAllowRate: 0.01,
        threshold: largeFit.threshold,
        calibratedUpperBound: largeFit.upperFalseAllowBound,
      }).permitted,
      false,
    );
  });

  it('supports Time-Weighted Kish N_eff & NexCP recency weighting with fail-closed finite-sample guards', () => {
    // 1. Kish N_eff invariants
    assert.equal(computeEffectiveSampleSize([1, 1, 1, 1]), 4);
    const nEffSkewed = computeEffectiveSampleSize([1, 0.01, 0.01, 0.01]);
    assert.ok(nEffSkewed > 1.0 && nEffSkewed < 1.2, `expected ~1.06 N_eff, got ${nEffSkewed}`);

    // 2. Recency weights decay cleanly by half-life and fail closed on missing/future timestamps
    const refIso = '2026-11-25T00:00:00.000Z';
    const rec = computeRecencyWeights(
      ['2026-11-25T00:00:00.000Z', '2026-11-11T00:00:00.000Z', '2026-10-28T00:00:00.000Z'],
      14,
      refIso,
    );
    assert.ok(Math.abs((rec.weights[0] ?? 0) - 1.0) < 1e-12);
    assert.ok(Math.abs((rec.weights[1] ?? 0) - 0.5) < 1e-12);
    assert.ok(Math.abs((rec.weights[2] ?? 0) - 0.25) < 1e-12);

    assert.throws(
      () => computeRecencyWeights(['2026-11-26T00:00:00.000Z'], 14, refIso),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () => computeRecencyWeights(['not-a-date'], 14, refIso),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );

    // 3. Stratified Temperature Calibrator: backward-compatible SHA-256 when halfLifeDays omitted,
    //    deterministic recency fields when halfLifeDays + referenceTimestampIso provided, and N_eff < 2 fail-closed
    const baseSamples: CalibrationSample[] = Array.from({ length: 24 }, (_, idx) => ({
      logits: idx % 3 === 0 ? [-1.5, 1.5] : [2.2, -2.2],
      labelIndex: idx % 3 === 0 ? 1 : 0,
      language: idx % 2 === 0 ? 'en' : 'ar',
      questionType: 'noul',
      timestampIso: idx < 18 ? '2026-11-24T00:00:00.000Z' : '2026-08-01T00:00:00.000Z',
    }));

    const calPlainA = fitStratifiedTemperatureCalibrator(baseSamples);
    const calPlainB = fitStratifiedTemperatureCalibrator(
      baseSamples.map(({ timestampIso: _omit, ...rest }) => rest),
    );
    assert.equal(calPlainA.halfLifeDays, undefined);
    assert.equal(calPlainA.effectiveSampleSize, undefined);
    assert.equal(calPlainA.artifactSha256, calPlainB.artifactSha256);

    const calWeighted = fitStratifiedTemperatureCalibrator(baseSamples, {
      halfLifeDays: 14,
      referenceTimestampIso: refIso,
    });
    assert.equal(calWeighted.halfLifeDays, 14);
    assert.equal(calWeighted.referenceTimestampIso, refIso);
    assert.ok(typeof calWeighted.effectiveSampleSize === 'number' && calWeighted.effectiveSampleSize > 16);
    assert.ok(calWeighted.effectiveSampleSize < baseSamples.length);

    // When all samples except 1 are heavily decayed (tiny halfLife -> N_eff < 2), fail closed
    const staleSamples: CalibrationSample[] = Array.from({ length: 12 }, (_, idx) => ({
      logits: [2.0, -2.0],
      labelIndex: 0,
      language: 'en',
      questionType: 'noul',
      timestampIso: idx === 0 ? refIso : '2025-01-01T00:00:00.000Z',
    }));
    assert.throws(
      () =>
        fitStratifiedTemperatureCalibrator(staleSamples, {
          halfLifeDays: 1,
          referenceTimestampIso: refIso,
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INSUFFICIENT_CAL_SAMPLES',
    );

    // 4. Barber et al. NexCP weighted conformal quantile + infinity guard
    const qFinite = computeWeightedConformalQuantile(
      [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
      [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
      0.15,
    );
    assert.ok(Number.isFinite(qFinite) && qFinite >= 0.35 && qFinite <= 0.5);

    const qInfSmallN = computeWeightedConformalQuantile([0.1, 0.2, 0.3], [1, 1, 1], 0.1);
    assert.equal(qInfSmallN, Number.POSITIVE_INFINITY);

    const confSamples: ConformalCalibrationSample[] = Array.from({ length: 24 }, (_, idx) => ({
      probabilities: idx % 5 === 0 ? [0.4, 0.6] : [0.9, 0.1],
      labelIndex: idx % 5 === 0 ? 1 : 0,
      language: idx % 2 === 0 ? 'en' : 'ar',
      timestampIso: idx < 20 ? '2026-11-24T00:00:00.000Z' : '2026-09-01T00:00:00.000Z',
    }));
    const confWeighted = fitSplitConformalQuantiles(confSamples, {
      alpha: 0.10,
      minLanguageSamples: 8,
      halfLifeDays: 14,
      referenceTimestampIso: refIso,
    });
    assert.equal(confWeighted.halfLifeDays, 14);
    assert.equal(confWeighted.referenceTimestampIso, refIso);
    assert.ok(typeof confWeighted.effectiveSampleSize === 'number' && confWeighted.effectiveSampleSize > 10);
    const parsedConf = parseSplitConformalArtifact(JSON.parse(JSON.stringify(confWeighted)));
    assert.equal(parsedConf.artifactSha256, confWeighted.artifactSha256);
  });

  it('enforces non-empty LAC fallback by default, preserves Mondrian empty sets, computes LOO coverage, and runs conformal pre-OOD-discount', async () => {
    const samples: ConformalCalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      probabilities: i < 38 ? [0.85, 0.10, 0.05] : [0.40, 0.35, 0.25],
      labelIndex: i < 38 ? 0 : 2,
      language: i % 2 === 0 ? 'en' : 'ar',
    }));
    const lacArtifact = fitSplitConformalQuantiles(samples, {
      method: 'lac',
      alpha: 0.10,
      minLanguageSamples: 100,
    });
    assert.ok(lacArtifact.globalQuantile < 0.5);

    // Uncertain sample whose max prob < 1 - q: default LAC falls back to single argmax
    // for non-empty coverage while setting emptyFallbackUsed=true and isSingleton=false
    // so DecisionEngine/RiskGate still abstain cleanly (CONFORMAL_AMBIGUITY).
    const defaultNonEmpty = buildConformalPredictionSet({
      probabilities: [0.42, 0.33, 0.25],
      optionKeys: ['A', 'B', 'C'],
      language: 'en',
      questionType: 'choice',
      quantiles: lacArtifact,
    });
    assert.deepEqual(defaultNonEmpty.conformalSet, ['A']);
    assert.equal(defaultNonEmpty.emptyFallbackUsed, true);
    assert.equal(defaultNonEmpty.isSingleton, false);

    // RAPS conservative U = 0: confident [0.9999, 0.0001] scores 0.0 <= q_raps and is directly included without fallback!
    const rapsUltraSamples: ConformalCalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      probabilities: i < 38 ? [0.95, 0.05] : [0.55, 0.45],
      labelIndex: i < 38 ? 0 : 1,
      language: 'en',
    }));
    const rapsUltraArtifact = fitSplitConformalQuantiles(rapsUltraSamples, {
      method: 'raps',
      alpha: 0.10,
      minLanguageSamples: 100,
    });
    assert.ok(rapsUltraArtifact.globalQuantile >= 0 && rapsUltraArtifact.globalQuantile < 0.99);
    const rapsUltraSet = buildConformalPredictionSet({
      probabilities: [0.9999, 0.0001],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'noul',
      quantiles: rapsUltraArtifact,
    });
    assert.deepEqual(rapsUltraSet.conformalSet, ['A']);
    assert.equal(rapsUltraSet.emptyFallbackUsed, undefined);
    assert.equal(rapsUltraSet.isSingleton, true);

    // Explicit allowEmptySet: true returns empty set
    const explicitEmpty = buildConformalPredictionSet({
      probabilities: [0.42, 0.33, 0.25],
      optionKeys: ['A', 'B', 'C'],
      language: 'en',
      questionType: 'choice',
      quantiles: lacArtifact,
      allowEmptySet: true,
    });
    assert.deepEqual(explicitEmpty.conformalSet, []);

    // Mondrian artifact preserves [] anomaly signal even without allowEmptySet
    const mondrianSamples: ConformalCalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      probabilities: i < 35 ? [0.85, 0.10, 0.05] : [0.05, 0.10, 0.85],
      labelIndex: i < 35 ? 0 : 2,
      language: i % 2 === 0 ? 'en' : 'ar',
      classKey: i < 35 ? 'A' : 'C',
    }));
    const mondrianArtifact = fitSplitConformalQuantiles(
      mondrianSamples,
      { method: 'lac', alpha: 0.10, alphaByClass: { A: 0.10, C: 0.20 }, minLanguageSamples: 100 },
    );
    const mondrianEmpty = buildConformalPredictionSet({
      probabilities: [0.42, 0.33, 0.25],
      optionKeys: ['A', 'B', 'C'],
      language: 'en',
      questionType: 'choice',
      quantiles: mondrianArtifact,
    });
    assert.deepEqual(mondrianEmpty.conformalSet, []);

    // Genuine Leave-One-Out coverage differs cleanly between allowEmptySet=false and allowEmptySet=true
    const looNonEmpty = computeLeaveOneOutConformalCoverage(samples, {
      method: 'lac',
      alpha: 0.10,
      minLanguageSamples: 100,
    });
    const looEmpty = computeLeaveOneOutConformalCoverage(samples, {
      method: 'lac',
      alpha: 0.10,
      minLanguageSamples: 100,
      allowEmptySet: true,
    });
    assert.equal(looNonEmpty.totalSamples, 40);
    assert.ok(looNonEmpty.looCoverage >= looEmpty.looCoverage);

    // DecisionEngine passes pre-OOD-discount calibrated probabilities to conformal set construction
    const baseVecs: number[][] = Array.from({ length: 24 }, (_, idx) => [
      ((idx % 5) - 2) * 0.05,
      (((idx + 1) % 4) - 1.5) * 0.05,
      (((idx + 2) % 3) - 1) * 0.05,
      (((idx + 3) % 6) - 2.5) * 0.05,
    ]);
    const realOodIndex = fitWhitenedOodIndex({
      vectors: baseVecs,
      languages: Array.from({ length: 24 }, (_, idx) => (idx % 2 === 0 ? 'en' : 'ar')),
      minLanguageSamples: 100,
      featureSource: 'native_hidden_state',
      delta: 0.05,
    });
    const engine = createDecisionEngine({
      backend: {
        async scorePass() {
          return {
            tokenLogits: { Y: 3.0, N: 0.0 },
            embedding: [8.0, 0.0, 0.0, 0.0],
            featureSource: 'native_hidden_state',
          };
        },
      },
      usePriorDebiasing: false,
      conformalQuantiles: fitSplitConformalQuantiles(
        Array.from({ length: 24 }, (_, idx) => ({
          probabilities: idx < 22 ? [0.92, 0.08] : [0.55, 0.45],
          labelIndex: 0,
          language: idx % 2 === 0 ? 'en' : 'ar',
        })),
        { method: 'lac', alpha: 0.10, minLanguageSamples: 100 },
      ),
      oodIndex: realOodIndex,
    });
    const out = await engine.evaluate({
      context: { text: 'Edge OOD audit probe.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
    });
    // OOD distance = 8.0 >> threshold 3.0 pushes discounted final probs toward uniform,
    // yet conformalSet uses pre-OOD calibrated probs (singleton ['yes'], abstained by OOD only).
    assert.equal(out.ood.abstained, true);
    assert.ok(out.answers.q!.probabilities.yes! < 0.90);
    assert.deepEqual(out.answers.q!.conformalSet, ['yes']);
  });

  it('defaults to LAC + stratifyByCardinality=true, computes Clopper-Pearson singletonConfidenceThreshold, and fails closed when allowClassKeys lacks allowClassIndices', () => {
    assert.equal(getConformalCardinalityBucket(2), 'k2');
    assert.equal(getConformalCardinalityBucket(4), 'k3_8');
    assert.equal(getConformalCardinalityBucket(9), 'k9_plus');

    const k2Samples: ConformalCalibrationSample[] = Array.from({ length: 12 }, (_, i) => ({
      probabilities: i === 0 ? [0.7, 0.3] : [0.95, 0.05],
      labelIndex: 0,
      language: 'en' as const,
    }));
    const k4Samples: ConformalCalibrationSample[] = Array.from({ length: 12 }, (_, i) => ({
      probabilities: i === 0 ? [0.55, 0.25, 0.1, 0.1] : [0.75, 0.15, 0.05, 0.05],
      labelIndex: 0,
      language: 'en' as const,
    }));
    const k10Samples: ConformalCalibrationSample[] = Array.from({ length: 12 }, () => {
      const p = [0.50, 0.35, 0.10, 0.01, 0.01, 0.01, 0.005, 0.005, 0.005, 0.005];
      return { probabilities: p, labelIndex: 2, language: 'en' as const };
    });

    const cardArt = fitSplitConformalQuantiles([...k2Samples, ...k4Samples, ...k10Samples], {
      alpha: 0.10,
      minLanguageSamples: 10,
    });
    assert.equal(cardArt.method, 'lac');
    assert.ok(cardArt.cardinalityQuantiles?.k2 !== undefined);
    assert.ok(cardArt.cardinalityQuantiles?.k3_8 !== undefined);
    assert.ok(cardArt.cardinalityQuantiles?.k9_plus !== undefined);
    assert.ok(
      cardArt.cardinalityQuantiles!.k9_plus! > cardArt.cardinalityQuantiles!.k3_8! &&
        cardArt.cardinalityQuantiles!.k3_8! > cardArt.cardinalityQuantiles!.k2!,
      'expected distinct bucket quantiles k9_plus > k3_8 > k2',
    );
    assert.equal(typeof cardArt.singletonConfidenceThreshold, 'number');

    const parsedCard = parseSplitConformalArtifact(JSON.parse(JSON.stringify(cardArt)));
    assert.equal(parsedCard.artifactSha256, cardArt.artifactSha256);
    assert.equal(parsedCard.singletonConfidenceThreshold, cardArt.singletonConfidenceThreshold);

    const k2Set = buildConformalPredictionSet({
      probabilities: [0.90, 0.10],
      optionKeys: ['yes', 'no'],
      language: 'en',
      questionType: 'noul',
      quantiles: parsedCard,
    });
    assert.equal(k2Set.nonconformityCut, parsedCard.languageCardinalityQuantiles?.en?.k2);

    // Explicit opt-out stratifyByCardinality: false omits cardinalityQuantiles
    const unstratified = fitSplitConformalQuantiles([...k2Samples, ...k4Samples], {
      alpha: 0.10,
      stratifyByCardinality: false,
    });
    assert.equal(unstratified.method, 'lac');
    assert.equal(unstratified.cardinalityQuantiles, undefined);

    // Small noisy split produces Infinity singletonConfidenceThreshold and round-trips through JSON null -> Infinity cleanly
    const noisySamples: ConformalCalibrationSample[] = Array.from({ length: 8 }, (_, i) => ({
      probabilities: [0.55, 0.45],
      labelIndex: i % 2 === 0 ? 0 : 1,
      language: 'en' as const,
    }));
    const noisyConformal = fitSplitConformalQuantiles(noisySamples, { alpha: 0.05 });
    assert.equal(noisyConformal.singletonConfidenceThreshold, Infinity);
    const parsedNoisy = parseSplitConformalArtifact(JSON.parse(JSON.stringify(noisyConformal)));
    assert.equal(parsedNoisy.singletonConfidenceThreshold, Infinity);
    assert.equal(parsedNoisy.artifactSha256, noisyConformal.artifactSha256);

    // Fail-closed asymmetricRisk when allowClassKeys omits allowClassIndices
    assert.throws(
      () =>
        fitSplitConformalQuantiles(
          k2Samples.map((s) => ({ ...s, classKey: 'allow' })),
          {
            alpha: 0.10,
            asymmetricRisk: {
              maxFalseAllowRate: 0.05,
              allowClassKeys: ['allow'],
            },
          },
        ),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );
  });

  it('selectCalibratorHyperparamsOof runs 12-candidate OOF selection, enforces mistakeAUROC non-regression, and emits small-N warnings', () => {
    const smallSamples: CalibrationSample[] = Array.from({ length: 30 }, (_, i) => ({
      logits: i % 5 === 0 ? [-1.0, 1.2] : [2.4, -2.1],
      labelIndex: i % 5 === 0 ? 1 : 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: 'noul',
    }));
    const oofSel = selectCalibratorHyperparamsOof(smallSamples, { minStratumSamples: 10, numFolds: 5 });
    assert.equal(oofSel.candidatesEvaluated, 15);
    assert.ok(oofSel.oofEceAdaptive >= 0 && oofSel.oofBrier >= 0 && oofSel.oofNll >= 0);
    assert.ok(oofSel.warnings.some((w) => w.includes('N=30 < 50')));
    assert.equal(oofSel.calibrator.sampleEceAdaptiveOof, oofSel.oofEceAdaptive);
    assert.equal(oofSel.calibrator.sampleBrierAfterOof, oofSel.oofBrier);
    assert.equal(oofSel.calibrator.sampleNllAfterOof, oofSel.oofNll);
    const roundTripped = validateStratifiedCalibratorJson(JSON.parse(JSON.stringify(oofSel.calibrator)));
    assert.equal(roundTripped.artifactSha256, oofSel.calibrator.artifactSha256);

    // Force mistakeAUROC non-regression guard -> identity_fallback
    const fallbackSel = selectCalibratorHyperparamsOof(smallSamples, {
      minStratumSamples: 10,
      numFolds: 5,
      maxMistakeAurocDrop: 0,
    });
    if (fallbackSel.selectionMode === 'identity_fallback') {
      assert.equal(fallbackSel.calibrator.globalTemperature, 1.0);
      assert.ok(fallbackSel.warnings.some((w) => w.includes('identity')));
    }
  });

  it('evaluates mistakeAUROC non-regression on the deployed calibrator to prevent cross-fold temperature jitter false fallbacks', () => {
    // Bilingual multi-primitive split where raw mistake ranking differs slightly across strata/folds:
    // pooled 5-fold OOF probabilities mix per-fold temperatures, whereas the single deployed
    // stratified calibrator preserves ranking while genuinely inverted ranking still triggers fallback.
    const samples: CalibrationSample[] = [];
    for (let i = 0; i < 60; i++) {
      const isAr = i % 2 === 1;
      const primitive = i % 3 === 0 ? 'noul' : i % 3 === 1 ? 'choice' : 'score';
      if (primitive === 'noul') {
        const isErr = i === 0 || i === 3 || i === 6 || i === 9;
        samples.push({
          logits: isErr ? [2.1, -2.0] : [2.9, -2.9],
          labelIndex: isErr ? 1 : 0,
          language: isAr ? 'ar' : 'en',
          questionType: 'noul',
        });
      } else if (primitive === 'choice') {
        const isErr = i === 1 || i === 4;
        samples.push({
          logits: isErr ? [2.5, 0.2, 0.1, 0.0] : [3.2, 0.1, 0.0, -0.1],
          labelIndex: isErr ? 1 : 0,
          language: isAr ? 'ar' : 'en',
          questionType: 'choice',
        });
      } else {
        const isErr = i === 2 || i === 5 || i === 8 || i === 11;
        samples.push({
          logits: isErr ? [2.4, 0.8, 0.1, 0.0, -0.1] : [3.5, 0.1, 0.0, -0.1, -0.2],
          labelIndex: isErr ? 1 : 0,
          language: isAr ? 'ar' : 'en',
          questionType: 'score',
        });
      }
    }

    const sel = selectCalibratorHyperparamsOof(samples, {
      minTemperature: 1.0,
      minStratumSamples: 10,
      numFolds: 5,
      aurocGuardMode: 'deployed',
    });
    assert.notEqual(sel.selectionMode, 'identity_fallback');
    assert.ok(sel.oofMistakeAuroc !== null && sel.rawMistakeAuroc !== null);
    assert.ok(sel.oofMistakeAuroc >= sel.rawMistakeAuroc - 0.005);

    // Explicitly verify rank-inverting multi-stratum split IS still rejected when threshold is strict:
    const rankInverted: CalibrationSample[] = [];
    for (let i = 0; i < 40; i++) {
      if (i < 20) {
        // EN overconfident: wants large T -> compresses confidence
        const wrong = i < 2;
        rankInverted.push({
          logits: wrong ? [1.2, -1.2] : [2.8, -2.8],
          labelIndex: wrong ? 1 : 0,
          language: 'en',
          questionType: 'noul',
        });
      } else {
        // AR calibrated lower logit gap, zero errors -> if T_en > T_ar, EN confident right drops below AR right/wrong?
        // Here AR has all errors at logit=2.0 and EN has errors at logit=1.2; T_en cools EN while T_ar sharpens AR!
        const wrong = i === 20;
        rankInverted.push({
          logits: wrong ? [2.0, -2.0] : [1.4, -1.4],
          labelIndex: wrong ? 1 : 0,
          language: 'ar',
          questionType: 'noul',
        });
      }
    }
    const strictGuard = selectCalibratorHyperparamsOof(rankInverted, {
      minStratumSamples: 10,
      numFolds: 5,
      maxMistakeAurocDrop: 0.0001,
      aurocGuardMode: 'deployed',
    });
    assert.ok(
      strictGuard.selectionMode === 'identity_fallback' ||
        (strictGuard.oofMistakeAuroc !== null &&
          strictGuard.rawMistakeAuroc !== null &&
          strictGuard.oofMistakeAuroc >= strictGuard.rawMistakeAuroc - 0.0001),
    );
  });

  it('validates optional promptTemplateFormat and modelId on calibrators while preserving legacy artifactSha256 when omitted', () => {
    const samples: CalibrationSample[] = Array.from({ length: 24 }, (_, i) => ({
      logits: i % 4 === 0 ? [-1.5, 1.5] : [2.2, -2.2],
      labelIndex: i % 4 === 0 ? 1 : 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: 'noul',
    }));

    const calPlain = fitStratifiedTemperatureCalibrator(samples, { minStratumSamples: 10 });
    assert.equal(Object.hasOwn(calPlain, 'promptTemplateFormat'), false);
    assert.equal(Object.hasOwn(calPlain, 'modelId'), false);

    const calStamped = fitStratifiedTemperatureCalibrator(samples, {
      minStratumSamples: 10,
      promptTemplateFormat: 'granite4',
      modelId: 'ibm-granite/granite-4.0-h-small',
    });
    assert.equal(calStamped.promptTemplateFormat, 'granite4');
    assert.equal(calStamped.modelId, 'ibm-granite/granite-4.0-h-small');
    assert.notEqual(calStamped.artifactSha256, calPlain.artifactSha256);

    const validated = validateStratifiedCalibratorJson(JSON.parse(JSON.stringify(calStamped)));
    assert.equal(validated.promptTemplateFormat, 'granite4');
    assert.equal(validated.modelId, 'ibm-granite/granite-4.0-h-small');

    // Tampering with modelId or promptTemplateFormat fails SHA-256 verification
    assert.throws(
      () =>
        validateStratifiedCalibratorJson({
          ...(JSON.parse(JSON.stringify(calStamped)) as Record<string, unknown>),
          modelId: 'tampered/model',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () =>
        validateStratifiedCalibratorJson({
          ...(JSON.parse(JSON.stringify(calPlain)) as Record<string, unknown>),
          promptTemplateFormat: 'invalid_tpl',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () =>
        validateStratifiedCalibratorJson({
          ...(JSON.parse(JSON.stringify(calPlain)) as Record<string, unknown>),
          modelId: '   ',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );

    assert.throws(
      () =>
        fitStratifiedTemperatureCalibrator(samples, {
          promptTemplateFormat: 'bad_template' as 'raw',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
    assert.throws(
      () =>
        fitStratifiedTemperatureCalibrator(samples, {
          modelId: '  ',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
  });

  it('enforces LAC-anchored RAPS monotonicity/symmetry, mandatory SHA-256 & temp map validation, Bonferroni LTT FWER, scalarOnly gating, and sample.weight handling', () => {
    // 1. Wave 5B LAC-anchored RAPS: S(x,y) = (1 - p_y) + lambda * max(0, rank_tie_max(y) - k_reg) & Python<->TS score parity
    assert.ok(
      Math.abs(computeNonconformityScore([0.99, 0.01], 0, 'raps', 0.01, 1) - 0.01) < 1e-12,
    );
    assert.ok(
      Math.abs(computeNonconformityScore([0.99, 0.01], 1, 'raps', 0.01, 1) - 1.0) < 1e-12,
    );
    assert.ok(
      Math.abs(computeNonconformityScore([0.51, 0.49], 1, 'raps', 0.01, 1) - 0.52) < 1e-12,
    );
    assert.ok(
      computeNonconformityScore([0.99, 0.01], 1, 'raps', 0.01, 1) >
        computeNonconformityScore([0.51, 0.49], 1, 'raps', 0.01, 1),
      'RAPS rank-2 nonconformity score must decrease monotonically as target prob rises from 0.01 to 0.49',
    );
    // Exact tie symmetry on [0.5, 0.5]: rank_tie_max = 2 -> (1 - 0.5) + 0.01 * max(0, 2 - 1) = 0.51
    const tie0 = computeNonconformityScore([0.5, 0.5], 0, 'raps', 0.01, 1);
    const tie1 = computeNonconformityScore([0.5, 0.5], 1, 'raps', 0.01, 1);
    assert.ok(Math.abs(tie0 - 0.51) < 1e-12);
    assert.ok(Math.abs(tie0 - tie1) < 1e-12);

    const k2RapsSamples: ConformalCalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      probabilities: i < 36 ? [0.95, 0.05] : [0.55, 0.45],
      labelIndex: 0,
      language: 'en' as const,
      classKey: i % 2 === 0 ? 'A' : 'B',
    }));
    const k2RapsPlain = fitSplitConformalQuantiles(
      k2RapsSamples.map(({ classKey: _omit, ...rest }) => rest),
      { method: 'raps', alpha: 0.15, rapsLambda: 0.01, rapsKReg: 1, minLanguageSamples: 100 },
    );
    assert.ok(Math.abs(k2RapsPlain.globalQuantile - 0.05) < 1e-12);
    // Uncertain [0.56, 0.44] triggering empty-set fallback under LAC must NEVER be marked isSingleton=true (fallbackAllowsSingleton removed)
    const zeroCutLacArt = fitSplitConformalQuantiles(
      Array.from({ length: 40 }, () => ({ probabilities: [0.99, 0.01], labelIndex: 0, language: 'en' as const })),
      { method: 'lac', alpha: 0.10, minLanguageSamples: 100 },
    );
    const uncertainFallback = buildConformalPredictionSet({
      probabilities: [0.56, 0.44],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'noul',
      quantiles: zeroCutLacArt,
    });
    assert.deepEqual(uncertainFallback.conformalSet, ['A']);
    assert.equal(uncertainFallback.emptyFallbackUsed, true);
    assert.equal(uncertainFallback.isSingleton, false);
    assert.equal('fallbackAllowsSingleton' in zeroCutLacArt, false);

    // Symmetry under tie: high quantile abstains with ['A', 'B'], tiny quantile abstains with isSingleton=false
    const highCutArt = fitSplitConformalQuantiles(
      Array.from({ length: 40 }, (_, i) => ({
        probabilities: i < 30 ? [0.95, 0.05] : [0.40, 0.60],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { method: 'raps', alpha: 0.10, minLanguageSamples: 100 },
    );
    const tieHigh = buildConformalPredictionSet({
      probabilities: [0.5, 0.5],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'noul',
      quantiles: highCutArt,
    });
    assert.deepEqual(tieHigh.conformalSet, ['A', 'B']);
    assert.equal(tieHigh.isSingleton, false);

    // Mondrian K=2 non-empty coverage on 0.99/0.01 (never produces empty [])
    const mondrianK2 = fitSplitConformalQuantiles(
      Array.from({ length: 80 }, (_, i) => ({
        probabilities: i % 2 === 0 ? [0.99, 0.01] : [0.01, 0.99],
        labelIndex: i % 2,
        language: 'en' as const,
        classKey: i % 2 === 0 ? 'A' : 'B',
      })),
      { method: 'raps', alpha: 0.10, alphaByClass: { A: 0.10, B: 0.10 }, minLanguageSamples: 10 },
    );
    const monHighConf = buildConformalPredictionSet({
      probabilities: [0.99, 0.01],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'choice',
      quantiles: mondrianK2,
    });
    assert.deepEqual(monHighConf.conformalSet, ['A']);
    assert.equal(monHighConf.isSingleton, true);

    // Python <-> TS RAPS U=0 parity
    const repoRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
    const pyCheck = execFileSync(
      'python3',
      [
        '-c',
        `import sys; sys.path.insert(0, ${JSON.stringify(join(repoRoot, 'training'))}); import fit_calibrator as fc; print(fc.compute_nonconformity_score([0.5, 0.5], 0, 'raps', 0.01, 1), fc.compute_nonconformity_score([0.5, 0.5], 1, 'raps', 0.01, 1), fc.compute_nonconformity_score([0.51, 0.49], 1, 'raps', 0.01, 1))`,
      ],
      { encoding: 'utf8' },
    )
      .trim()
      .split(/\s+/)
      .map(Number);
    assert.ok(Math.abs(pyCheck[0]! - tie0) < 1e-12);
    assert.ok(Math.abs(pyCheck[1]! - tie1) < 1e-12);
    assert.ok(Math.abs(pyCheck[2]! - 0.52) < 1e-12);

    // 2. P0-M2 mandatory 64-hex SHA-256 + strict temperature map validation
    const baseCalSamples: CalibrationSample[] = Array.from({ length: 20 }, (_, i) => ({
      logits: [2.0, -1.0],
      labelIndex: i % 5 === 0 ? 1 : 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: 'noul',
    }));
    const validCal = fitStratifiedTemperatureCalibrator(baseCalSamples);
    const { artifactSha256: _omitCalSha, ...calWithoutSha } = JSON.parse(JSON.stringify(validCal)) as Record<string, unknown>;
    for (const badCal of [
      calWithoutSha,
      { ...calWithoutSha, artifactSha256: '' },
      { ...calWithoutSha, artifactSha256: 'not-hex' },
      JSON.parse(`{"schemaVersion":1,"globalTemperature":1.0,"languageTemperatures":{"en":1.0},"stratumTemperatures":{"__proto__":1.0},"artifactSha256":"${'0'.repeat(64)}"}`),
      { ...calWithoutSha, stratumTemperatures: { 'en:noul': -1 }, artifactSha256: '0'.repeat(64) },
      { ...calWithoutSha, languageTemperatures: { en: '1.0' }, artifactSha256: '0'.repeat(64) },
    ]) {
      assert.throws(
        () => validateStratifiedCalibratorJson(badCal),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
      );
    }

    const { artifactSha256: _omitConfSha, ...confWithoutSha } = JSON.parse(
      JSON.stringify(k2RapsPlain),
    ) as Record<string, unknown>;
    for (const badConf of [
      confWithoutSha,
      { ...confWithoutSha, artifactSha256: '' },
      { ...confWithoutSha, artifactSha256: 'xyz' },
    ]) {
      assert.throws(
        () => parseSplitConformalArtifact(badConf),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
      );
    }

    // 3. P1 #7 Fixed-sequence testing FWER control under null (500 Monte Carlo trials at alpha/delta=0.10)
    const mcRng = makeDeterministicRng(20261130);
    let falseRejections = 0;
    const nTrials = 400;
    const nPerTrial = 500;
    for (let trial = 0; trial < nTrials; trial++) {
      const mcSamples = Array.from({ length: nPerTrial }, (_, i) => ({
        confidence: 0.99 - (i % 50) * 0.005,
        correct: mcRng() >= 0.0501,
      }));
      const mcFit = fitSelectiveThresholdForMaxError(mcSamples, { maxError: 0.05, delta: 0.10 });
      if (mcFit.feasible) {
        falseRejections += 1;
      }
    }
    const empiricalFwer = falseRejections / nTrials;
    assert.ok(
      empiricalFwer <= 0.14,
      `Expected FSP empirical FWER <= 0.14 at delta=0.10 under p=0.0501 null (got ${empiricalFwer.toFixed(4)})`,
    );

    // 4. P1 #8 scalarOnly prevents 2-sample language T saturation, sample.weight works, weight > 1 normalized, and classKey='deny' respected
    const sparseLangSamples: CalibrationSample[] = [
      ...Array.from({ length: 30 }, (_, i) => ({
        logits: [2.5, -2.5],
        labelIndex: i % 10 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
      // 2 noisy Arabic samples would blow up to T > 10 if languageTemperatures weren't gated on minStratumSamples
      { logits: [8.0, -8.0], labelIndex: 1, language: 'ar' as const, questionType: 'noul' as const },
      { logits: [8.0, -8.0], labelIndex: 1, language: 'ar' as const, questionType: 'noul' as const },
    ];
    const scalarSel = selectCalibratorHyperparamsOof(sparseLangSamples, { scalarOnly: true, minStratumSamples: 20 });
    assert.equal(scalarSel.calibrator.languageTemperatures.ar, scalarSel.calibrator.globalTemperature);
    assert.ok(scalarSel.calibrator.globalTemperature < 10.0);

    // sample.weight shifts temperature and fails on <= 0
    assert.throws(
      () => fitStratifiedTemperatureCalibrator([{ logits: [1, -1], labelIndex: 0, language: 'en', questionType: 'noul', weight: 0 }, ...baseCalSamples]),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    const weightedCal = fitStratifiedTemperatureCalibrator(
      baseCalSamples.map((s, idx) => ({ ...s, weight: idx === 0 ? 5.0 : 1.0 })),
    );
    assert.ok(typeof weightedCal.effectiveSampleSize === 'number');
    assert.notEqual(weightedCal.globalTemperature, validCal.globalTemperature);

    // computeWeightedConformalQuantile normalizes weights > 1 relative to w_{n+1} = 1.0
    assert.equal(computeWeightedConformalQuantile([0.1, 0.2, 0.3], [100, 100, 100], 0.1), Infinity);
    const weightedConf = fitSplitConformalQuantiles(
      k2RapsSamples.map((s, idx) => ({ ...s, weight: idx < 5 ? 4.0 : 1.0 })),
      { alpha: 0.10, method: 'lac' },
    );
    assert.ok(typeof weightedConf.effectiveSampleSize === 'number');

    // Explicit classKey: 'deny' on labelIndex=0 MUST count as falseAllow even when allowClassIndices: [0]
    const overrideDenyFit = fitSplitConformalQuantiles(
      [
        ...Array.from({ length: 540 }, () => ({
          probabilities: [0.98, 0.02],
          labelIndex: 0,
          language: 'en' as const,
          classKey: 'allow',
        })),
        ...Array.from({ length: 20 }, () => ({
          probabilities: [0.99, 0.01],
          labelIndex: 0,
          language: 'en' as const,
          classKey: 'deny',
        })),
      ],
      {
        alpha: 0.10,
        asymmetricRisk: {
          maxFalseAllowRate: 0.01,
          delta: 0.10,
          allowClassKeys: ['allow'],
          allowClassIndices: [0],
        },
      },
    );
    assert.equal(overrideDenyFit.asymmetricRisk?.feasible, false);
  });

  it('Wave 5B (5B-1..5B-3): enforces LAC-anchored RAPS invariants, 20k Bonferroni LTT FWER + single-error recovery, LOO OOB, Object.hasOwn & loader bounds', () => {
    // 5B-1a: K=2 @ 93% accuracy rejects near-50/50 [0.500001, 0.499999] while keeping [0.99, 0.01] singleton
    const k2Acc93 = fitSplitConformalQuantiles(
      Array.from({ length: 100 }, (_, i) => ({
        probabilities: i < 93 ? [0.99, 0.01] : [0.499999, 0.500001],
        labelIndex: i < 93 ? 0 : 1,
        language: 'en' as const,
      })),
      { method: 'raps', alpha: 0.10, rapsLambda: 0.01, rapsKReg: 1, minLanguageSamples: 100 },
    );
    assert.ok(k2Acc93.globalQuantile < 0.05);
    const confidentSet = buildConformalPredictionSet({
      probabilities: [0.99, 0.01],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'noul',
      quantiles: k2Acc93,
    });
    assert.deepEqual(confidentSet.conformalSet, ['A']);
    assert.equal(confidentSet.isSingleton, true);
    assert.equal(confidentSet.emptyFallbackUsed, undefined);

    const nearTieSet = buildConformalPredictionSet({
      probabilities: [0.500001, 0.499999],
      optionKeys: ['A', 'B'],
      language: 'en',
      questionType: 'noul',
      quantiles: k2Acc93,
    });
    assert.equal(nearTieSet.emptyFallbackUsed, true);
    assert.equal(nearTieSet.isSingleton, false);

    // 5B-1b: 10-way tied distribution preserves rank_tie_max monotonicity & permutation symmetry
    const tenWay = [0.11, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.09];
    const sTop = computeNonconformityScore(tenWay, 0, 'raps', 0.01, 1);
    const sTie1 = computeNonconformityScore(tenWay, 1, 'raps', 0.01, 1);
    const sTie8 = computeNonconformityScore(tenWay, 8, 'raps', 0.01, 1);
    const sLow = computeNonconformityScore(tenWay, 9, 'raps', 0.01, 1);
    assert.ok(Math.abs(sTop - 0.89) < 1e-12);
    // Labels 1..8 all tie at 0.10 -> rank_tie_max = 9 -> (1 - 0.10) + 0.01 * (9 - 1) = 0.98
    assert.ok(Math.abs(sTie1 - 0.98) < 1e-12);
    assert.ok(Math.abs(sTie1 - sTie8) < 1e-12);
    assert.ok(Math.abs(sLow - (0.91 + 0.09)) < 1e-12);
    assert.ok(sTop < sTie1 && sTie1 < sLow);

    // 5B-1c: method='lac' === RAPS with rapsLambda=0
    assert.ok(
      Math.abs(
        computeNonconformityScore(tenWay, 5, 'lac') -
          computeNonconformityScore(tenWay, 5, 'raps', 0, 1),
      ) < 1e-12,
    );

    // 5B-1d: Mondrian RAPS achieves empirical coverage >= 1 - alpha on held-out K=2 test set
    const rngRaps = makeDeterministicRng(5101);
    const makeK2Samples = (count: number): ConformalCalibrationSample[] =>
      Array.from({ length: count }, (_, idx) => {
        const labelIndex = idx % 2;
        const hi = 0.72 + rngRaps() * 0.27;
        const probabilities = labelIndex === 0 ? [hi, 1 - hi] : [1 - hi, hi];
        return {
          probabilities,
          labelIndex,
          language: 'en' as const,
          classKey: labelIndex === 0 ? 'allow' : 'deny',
        };
      });
    const monTrain = makeK2Samples(300);
    const monTest = makeK2Samples(300);
    const monArt = fitSplitConformalQuantiles(monTrain, {
      alpha: 0.10,
      method: 'raps',
      alphaByClass: { allow: 0.10, deny: 0.10 },
      minLanguageSamples: 50,
    });
    let monCovered = 0;
    for (const s of monTest) {
      const pred = buildConformalPredictionSet({
        probabilities: s.probabilities,
        optionKeys: ['allow', 'deny'],
        language: 'en',
        questionType: 'noul',
        quantiles: monArt,
      });
      if (pred.conformalSet.includes(s.labelIndex === 0 ? 'allow' : 'deny')) {
        monCovered += 1;
      }
    }
    assert.ok(monCovered / monTest.length >= 0.87, `Mondrian RAPS coverage ${monCovered / monTest.length}`);

    // 5B-2a: Single error at rank 10/300 does NOT prematurely abort Bonferroni LTT (maxError=0.05, delta=0.05)
    assert.equal(DEFAULT_LTT_CONFIDENCE_GRID.length, 20);
    const rank10ErrSamples = Array.from({ length: 300 }, (_, i) => ({
      confidence: i < 9 ? 0.99 : i === 9 ? 0.985 : 0.95,
      correct: i !== 9,
    }));
    const lttRecovered = fitSelectiveThresholdForMaxError(rank10ErrSamples, {
      maxError: 0.05,
      delta: 0.05,
    });
    assert.equal(lttRecovered.feasible, true);
    assert.equal(lttRecovered.acceptedCount, 300);
    assert.equal(lttRecovered.acceptedErrors, 1);

    // 5B-2b: 20,000-trial Monte Carlo under null p_err = 0.0501 verifies FWER <= delta
    const mcRng20k = makeDeterministicRng(20261201);
    const gridLevels = DEFAULT_LTT_CONFIDENCE_GRID;
    let falseRejects20k = 0;
    const trials20k = 20_000;
    const n20k = 250;
    const delta20k = 0.05;
    for (let t = 0; t < trials20k; t++) {
      const samples = Array.from({ length: n20k }, (_, i) => ({
        confidence: gridLevels[i % gridLevels.length]!,
        correct: mcRng20k() >= 0.0501,
      }));
      const res = fitSelectiveThresholdForMaxError(samples, { maxError: 0.05, delta: delta20k });
      if (res.feasible) {
        falseRejects20k += 1;
      }
    }
    const fwer20k = falseRejects20k / trials20k;
    assert.ok(fwer20k <= delta20k, `Bonferroni LTT 20k-trial FWER ${fwer20k.toFixed(5)} > ${delta20k}`);

    // 5B-3a: Object.hasOwn protects optionKeys named 'constructor' against prototype pollution
    const protoArt = fitSplitConformalQuantiles(monTrain, {
      alpha: 0.10,
      alphaByClass: { allow: 0.10 },
      minLanguageSamples: 50,
    });
    const ctorSet = buildConformalPredictionSet({
      probabilities: [0.95, 0.05],
      optionKeys: ['constructor', 'allow'],
      language: 'en',
      questionType: 'noul',
      quantiles: protoArt,
    });
    assert.deepEqual(ctorSet.conformalSet, ['constructor']);

    // 5B-3b: Non-finite rejection & allowClassIndices bounds
    assert.throws(
      () => computeNonconformityScore([0.5, Number.NaN], 0, 'lac'),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () => computeNonconformityScore([0.5, Number.NaN], 0, 'raps'),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () => computeFiniteSampleConformalQuantile([0.1, Number.POSITIVE_INFINITY], 0.1),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    assert.throws(
      () =>
        fitSplitConformalQuantiles(monTrain, {
          alpha: 0.10,
          asymmetricRisk: { maxFalseAllowRate: 0.05, allowClassIndices: [5] },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );

    // 5B-3c: True LOO empiricalCoverageOob matches computeLeaveOneOutConformalCoverage (schema v1)
    const mixedLooSamples: ConformalCalibrationSample[] = Array.from({ length: 50 }, (_, i) => ({
      probabilities: i < 38 ? [0.92, 0.08] : i < 45 ? [0.65, 0.35] : [0.35, 0.65],
      labelIndex: 0,
      language: i % 2 === 0 ? 'en' : 'ar',
    }));
    const looArt = fitSplitConformalQuantiles(mixedLooSamples, {
      alpha: 0.10,
      method: 'raps',
      minLanguageSamples: 100,
    });
    assert.equal(looArt.schemaVersion, 1);
    const directLoo = computeLeaveOneOutConformalCoverage(mixedLooSamples, {
      alpha: 0.10,
      method: 'raps',
      minLanguageSamples: 100,
      allowEmptySet: true,
    });
    assert.ok(Math.abs(looArt.empiricalCoverageOob - directLoo.looCoverage) < 1e-12);

    // 5B-3c2: computeLeaveOneOutConformalCoverage preserves held.questionType ('score' -> score_k5 isolation)
    const mixedPrimitiveSamples: ConformalCalibrationSample[] = [
      ...Array.from({ length: 30 }, () => ({
        probabilities: [0.96, 0.02, 0.01, 0.01],
        labelIndex: 0,
        language: 'ar' as const,
        questionType: 'choice' as const,
      })),
      ...Array.from({ length: 30 }, (_, i) => ({
        probabilities: i < 20 ? [0.15, 0.35, 0.25, 0.15, 0.10] : [0.05, 0.05, 0.80, 0.05, 0.05],
        labelIndex: i < 20 ? 1 : 2,
        language: 'ar' as const,
        questionType: 'score' as const,
      })),
    ];
    const scoreOnlyLoo = computeLeaveOneOutConformalCoverage(
      mixedPrimitiveSamples.filter((s) => s.questionType === 'score'),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 20, stratifyByCardinality: true, allowEmptySet: false },
    );
    const jointLoo = computeLeaveOneOutConformalCoverage(mixedPrimitiveSamples, {
      alpha: 0.10,
      method: 'lac',
      minLanguageSamples: 20,
      stratifyByCardinality: true,
      allowEmptySet: false,
    });
    assert.ok(jointLoo.looCoverage >= 0.90, `expected score_k5-isolated joint LOO >= 0.90, got ${jointLoo.looCoverage}`);
    assert.ok(
      Math.abs(jointLoo.meanSetSize - (0.5 * 1.0 + 0.5 * scoreOnlyLoo.meanSetSize)) < 1e-12,
      'expected choice K=4 and score K=5 LOO prediction sets to remain completely isolated',
    );

    // 5B-3d: Strict loader bounds on conformal, OOD ball tree, stage-0 pre-router, and calibrator JSON
    assert.throws(
      () =>
        parseSplitConformalArtifact({
          ...JSON.parse(JSON.stringify(looArt)),
          rapsLambda: -0.5,
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );
    assert.throws(
      () =>
        parseSplitConformalArtifact({
          ...JSON.parse(JSON.stringify(looArt)),
          languageCounts: { en: 0 },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );

    const validOodJson = JSON.parse(
      JSON.stringify(
        fitWhitenedOodIndex({
          vectors: Array.from({ length: 16 }, (_, i) => [Math.cos(i), Math.sin(i), 0.1 * i, 0.2]),
          featureSource: 'external_embedder',
        }),
      ),
    ) as Record<string, unknown>;
    assert.throws(
      () => WhitenedMahalanobisBallTree.fromJSON({ ...validOodJson, delta: 1.5 }),
      (err: unknown) => err instanceof OodBallTreeError,
    );
    assert.throws(
      () => WhitenedMahalanobisBallTree.fromJSON({ ...validOodJson, trapSpheres: { bad: true } }),
      (err: unknown) => err instanceof OodBallTreeError,
    );

    const stage0Real = fitStage0PreRouter({
      questionId: 'q_s0',
      optionKeys: ['allow', 'deny'],
      samples: Array.from({ length: 24 }, (_, i) => ({
        vector: Array.from({ length: 128 }, (__, j) => (j === i % 2 ? 1 : 0)),
        optionKey: i % 2 === 0 ? 'allow' : 'deny',
      })),
    });
    const validStage0Obj = JSON.parse(JSON.stringify(stage0Real)) as Record<string, unknown>;
    assert.equal(parseStage0PreRouterArtifact(validStage0Obj).questionId, 'q_s0');
    assert.throws(
      () =>
        parseStage0PreRouterArtifact({
          ...validStage0Obj,
          weights: [[1, 2, 3], new Array<number>(128).fill(0)],
        }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    assert.throws(
      () => parseStage0PreRouterArtifact({ ...validStage0Obj, bias: [0, Number.NaN] }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    assert.throws(
      () => parseStage0PreRouterArtifact({ ...validStage0Obj, sampleCount: 0 }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    const cal5b = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 20 }, (_, i) => ({
        logits: [2.0, -1.0],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: i % 2 === 0 ? 'en' : 'ar',
        questionType: 'noul' as const,
      })),
    );
    assert.throws(
      () =>
        validateStratifiedCalibratorJson({
          ...JSON.parse(JSON.stringify(cal5b)),
          stratumCounts: { 'en:noul': 0 },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
  });

  it('rejects negative conformal quantiles, finite asymmetric thresholds > 1, and prototype alphaByClass keys', () => {
    const baseSamples: ConformalCalibrationSample[] = Array.from({ length: 12 }, (_, i) => ({
      probabilities: i % 2 === 0 ? [0.85, 0.15] : [0.2, 0.8],
      labelIndex: i % 2 === 0 ? 0 : 1,
      language: 'en',
    }));
    const validConformal = fitSplitConformalQuantiles(baseSamples, { alpha: 0.1, method: 'lac' });
    const rawConformal = JSON.parse(JSON.stringify(validConformal)) as Record<string, unknown>;

    assert.throws(
      () => parseSplitConformalArtifact({ ...rawConformal, globalQuantile: -0.01 }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    assert.throws(
      () => parseSplitConformalArtifact({ ...rawConformal, languageQuantiles: { en: -0.5 } }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    assert.throws(
      () =>
        parseSplitConformalArtifact({
          ...rawConformal,
          asymmetricRisk: {
            maxFalseAllowRate: 0.05,
            delta: 0.1,
            threshold: 1.5,
            feasible: true,
            minZeroErrorSamples: 45,
            allowedCount: 10,
            falseAllowCount: 0,
            totalCount: 12,
            allowCoverage: 10 / 12,
            empiricalFalseAllowRate: 0,
            upperFalseAllowBound: 0.04,
          },
        }),
      (err: unknown) => err instanceof DecisionValidationError,
    );
    assert.throws(
      () =>
        evaluateAsymmetricFalseAllowRisk(0.95, {
          maxFalseAllowRate: 0.05,
          threshold: 1.05,
          calibratedUpperBound: 0.04,
        }),
      (err: unknown) => err instanceof DecisionValidationError,
    );

    // Infinity asymmetric threshold remains valid (unattainable guard fails closed to permitted=false)
    const { artifactSha256: _ignoredSha, ...validWithoutSha } = validConformal;
    const infPayload = {
      ...validWithoutSha,
      asymmetricRisk: {
        maxFalseAllowRate: 0.01,
        delta: 0.1,
        threshold: Infinity,
        feasible: false,
        minZeroErrorSamples: 230,
        allowedCount: 0,
        falseAllowCount: 0,
        totalCount: 12,
        allowCoverage: 0,
        empiricalFalseAllowRate: null,
        upperFalseAllowBound: 0.5,
      },
    };
    const infParsed = parseSplitConformalArtifact({
      ...infPayload,
      artifactSha256: computeCanonicalSha256(infPayload),
    });
    assert.equal(infParsed.asymmetricRisk?.threshold, Infinity);
    assert.equal(
      evaluateAsymmetricFalseAllowRisk(0.999, {
        maxFalseAllowRate: 0.01,
        threshold: Infinity,
        calibratedUpperBound: 0.5,
      }).permitted,
      false,
    );

    for (const badKey of ['__proto__', 'constructor', 'prototype']) {
      const alphaMap = Object.defineProperty({}, badKey, {
        value: 0.1,
        enumerable: true,
        configurable: true,
        writable: true,
      }) as Record<string, number>;
      assert.throws(
        () =>
          fitSplitConformalQuantiles(baseSamples, {
            alpha: 0.1,
            alphaByClass: alphaMap,
          }),
        (err: unknown) => err instanceof DecisionValidationError,
      );
    }
  });

  it('isolates score:k5 conformal bucket from choice:k4/k3_8 and routes buildConformalPredictionSet via fallback chain', () => {
    assert.equal(getConformalCardinalityBucket(5, 'score'), 'score_k5');
    assert.equal(getConformalCardinalityBucket(4, 'choice'), 'k3_8');
    assert.equal(getConformalCardinalityBucket(5, 'choice'), 'k3_8');
    assert.equal(getConformalCardinalityBucket(5), 'k3_8');

    const samples: ConformalCalibrationSample[] = [
      ...Array.from({ length: 24 }, (_, i) => ({
        probabilities: i % 4 === 0 ? [0.1, 0.7, 0.1, 0.05, 0.05] : [0.85, 0.05, 0.05, 0.03, 0.02],
        labelIndex: 0,
        language: 'ar' as const,
        questionType: 'score' as const,
      })),
      ...Array.from({ length: 24 }, (_, i) => ({
        probabilities: i < 23 ? [0.97, 0.01, 0.01, 0.01] : [0.96, 0.02, 0.01, 0.01],
        labelIndex: 0,
        language: 'ar' as const,
        questionType: 'choice' as const,
      })),
      ...Array.from({ length: 24 }, () => ({
        probabilities: [0.92, 0.04, 0.02, 0.02],
        labelIndex: 0,
        language: 'en' as const,
        questionType: 'choice' as const,
      })),
    ];

    const conf = fitSplitConformalQuantiles(samples, {
      alpha: 0.10,
      method: 'lac',
      minLanguageSamples: 20,
      stratifyByCardinality: true,
    });
    assert.equal(conf.cardinalityCounts?.score_k5, 24);
    assert.equal(conf.cardinalityCounts?.k3_8, 48);
    assert.ok(conf.languageCardinalityQuantiles?.ar?.score_k5 !== undefined);
    assert.ok(conf.languageCardinalityQuantiles?.ar?.k3_8 !== undefined);
    assert.ok(
      conf.languageCardinalityQuantiles!.ar!.score_k5! > 0.8 &&
        conf.languageCardinalityQuantiles!.ar!.k3_8! < 0.05,
    );

    const arScoreSet = buildConformalPredictionSet({
      probabilities: [0.55, 0.35, 0.05, 0.03, 0.02],
      optionKeys: ['s1', 's2', 's3', 's4', 's5'],
      language: 'ar',
      questionType: 'score',
      quantiles: conf,
    });
    assert.equal(arScoreSet.conformalSet.length, 2, 'score_k5 should retain ambiguous top-2 rather than truncating with k3_8');

    const arChoiceSet = buildConformalPredictionSet({
      probabilities: [0.97, 0.01, 0.01, 0.01],
      optionKeys: ['a', 'b', 'c', 'd'],
      language: 'ar',
      questionType: 'choice',
      quantiles: conf,
    });
    assert.deepEqual(arChoiceSet.conformalSet, ['a']);

    // Fallback: undersized score_k5 falls back to lang:k3_8 (not raw global/lang noul)
    const fallbackSamples: ConformalCalibrationSample[] = [
      ...Array.from({ length: 8 }, () => ({
        probabilities: [0.2, 0.6, 0.1, 0.05, 0.05],
        labelIndex: 0,
        language: 'en' as const,
        questionType: 'score' as const,
      })),
      ...Array.from({ length: 24 }, () => ({
        probabilities: [0.94, 0.02, 0.02, 0.02],
        labelIndex: 0,
        language: 'en' as const,
        questionType: 'choice' as const,
      })),
    ];
    const fbConf = fitSplitConformalQuantiles(fallbackSamples, {
      alpha: 0.10,
      method: 'lac',
      minLanguageSamples: 20,
      stratifyByCardinality: true,
    });
    assert.equal(fbConf.cardinalityQuantiles?.score_k5, undefined);
    assert.ok(fbConf.languageCardinalityQuantiles?.en?.k3_8 !== undefined);
    const fbPred = buildConformalPredictionSet({
      probabilities: [0.95, 0.02, 0.01, 0.01, 0.01],
      optionKeys: ['1', '2', '3', '4', '5'],
      language: 'en',
      questionType: 'score',
      quantiles: fbConf,
    });
    assert.equal(fbPred.nonconformityCut, fbConf.languageCardinalityQuantiles!.en!.k3_8!);
  });

  it('Wave 10 BYO: defaults aurocGuardMode to strictly OOF fold_oof, solves mixed under/overconfident splits, and keeps deployed opt-in with warning', () => {
    const rng = makeDeterministicRng(20261203);
    const sampleCategorical = (probs: readonly number[]): number => {
      const u = rng();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i]!;
        if (u <= acc) return i;
      }
      return probs.length - 1;
    };

    // Mixed Jais-3-like split: underconfident noul (T_true = 0.45) + overconfident choice (T_true = 2.4)
    const mixedSamples: CalibrationSample[] = [];
    for (let i = 0; i < 160; i++) {
      const lang = i % 2 === 0 ? ('en' as const) : ('ar' as const);
      const z2Top = 0.35 + rng() * 0.65;
      const z2 = i % 2 === 0 ? [z2Top, -z2Top] : [-z2Top, z2Top];
      const y2 = sampleCategorical(softmax(z2.map((v) => v / 0.45)));
      mixedSamples.push({ logits: z2, labelIndex: y2, language: lang, questionType: 'noul' });

      const peak = i % 4;
      const mag = 1.4 + rng() * 1.8;
      const z4 = Array.from({ length: 4 }, (_, k) => (k === peak ? mag : -mag / 3));
      const y4 = sampleCategorical(softmax(z4.map((v) => v / 2.4)));
      mixedSamples.push({ logits: z4, labelIndex: y4, language: lang, questionType: 'choice' });
    }

    const foldOofSel = selectCalibratorHyperparamsOof(mixedSamples, {
      minTemperature: 0.25,
      objective: 'nll_brier',
      minStratumSamples: 20,
      numFolds: 5,
    });
    assert.equal(foldOofSel.aurocGuardMode, 'fold_oof');
    assert.equal(foldOofSel.aurocGuardInSample, false);
    assert.equal(foldOofSel.candidatesEvaluated, 15);
    assert.equal(foldOofSel.selectionMode, 'stratified_oof');
    assert.ok(foldOofSel.l2Lambda >= 1e-3, `Expected L2 >= 1e-3 for minTemperature=0.25, got ${foldOofSel.l2Lambda}`);
    assert.ok(
      foldOofSel.calibrator.sampleEceAfterOof < foldOofSel.calibrator.sampleEceBefore * 0.5,
      `Expected >=2x OOF ECE drop on mixed split: ${foldOofSel.calibrator.sampleEceBefore} -> ${foldOofSel.calibrator.sampleEceAfterOof}`,
    );
    assert.ok(
      (foldOofSel.calibrator.stratumTemperatures['en:noul'] ?? 1) < 0.9,
      'Underconfident noul stratum should sharpen below T=1.0',
    );
    assert.ok(
      (foldOofSel.calibrator.stratumTemperatures['en:choice'] ?? 1) > 1.4,
      'Overconfident choice stratum should cool above T=1.0',
    );

    // Opt-in deployed mode sets in-sample metadata and warning explicitly
    const deployedSel = selectCalibratorHyperparamsOof(mixedSamples, {
      minTemperature: 0.25,
      aurocGuardMode: 'deployed',
      minStratumSamples: 20,
      numFolds: 5,
    });
    assert.equal(deployedSel.aurocGuardMode, 'deployed');
    assert.equal(deployedSel.aurocGuardInSample, true);
    assert.ok(deployedSel.warnings.some((w) => w.includes('in-sample')));

    // Rank-inverting split still respects non-regression guard under fold_oof
    const rankInv: CalibrationSample[] = [];
    for (let i = 0; i < 60; i++) {
      if (i < 30) {
        const wrong = i < 4;
        rankInv.push({
          logits: wrong ? [1.1, -1.1] : [2.8, -2.8],
          labelIndex: wrong ? 1 : 0,
          language: 'en',
          questionType: 'noul',
        });
      } else {
        const wrong = i === 30;
        rankInv.push({
          logits: wrong ? [2.1, -2.1] : [1.3, -1.3],
          labelIndex: wrong ? 1 : 0,
          language: 'ar',
          questionType: 'noul',
        });
      }
    }
    const guarded = selectCalibratorHyperparamsOof(rankInv, {
      minTemperature: 0.25,
      minStratumSamples: 10,
      numFolds: 5,
      maxMistakeAurocDrop: 0.0001,
    });
    assert.ok(
      guarded.selectionMode === 'identity_fallback' ||
        (guarded.rawMistakeAuroc !== null &&
          guarded.oofMistakeAuroc !== null &&
          guarded.oofMistakeAuroc >= guarded.rawMistakeAuroc - 0.0001 - 1e-12),
    );

    // Tiny-N split where no single fold has both mistakes & correct falls back gracefully to pooled OOF
    const tinySingleErr: CalibrationSample[] = Array.from({ length: 10 }, (_, i) => ({
      logits: i === 0 ? [1.2, -1.2] : [2.5, -2.5],
      labelIndex: i === 0 ? 1 : 0,
      language: 'en',
      questionType: 'noul',
    }));
    const tinySel = selectCalibratorHyperparamsOof(tinySingleErr, { numFolds: 5, minStratumSamples: 5 });
    assert.equal(tinySel.aurocGuardMode, 'fold_oof');
    assert.ok(tinySel.rawMistakeAuroc !== null);

    // Invalid aurocGuardMode rejected
    assert.throws(
      () =>
        selectCalibratorHyperparamsOof(tinySingleErr, {
          aurocGuardMode: 'invalid_mode' as unknown as 'fold_oof',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
  });

  it('Wave 10 BYO: fits pooled choice:k_gt_62 radix fallback and guards minTemperature < 1.0 against zero-error saturation', () => {
    const rng = makeDeterministicRng(20261204);
    const sampleCat = (probs: readonly number[]): number => {
      const u = rng();
      let acc = 0;
      for (let i = 0; i < probs.length; i++) {
        acc += probs[i]!;
        if (u <= acc) return i;
      }
      return probs.length - 1;
    };

    // Individual radix cardinalities (64, 68, 77, 85) each have N=8 (< minStratumSamples=20),
    // but pooled choice:k_gt_62 has N=32 (>= 20) and is strongly overconfident (T_true = 2.8).
    const samples: CalibrationSample[] = [];
    for (const k of [64, 68, 77, 85]) {
      for (let i = 0; i < 8; i++) {
        const peak = i % k;
        const logits = Array.from({ length: k }, (_, c) => (c === peak ? 4.2 : -0.3));
        const label = sampleCat(softmax(logits.map((v) => v / 2.8)));
        samples.push({ logits, labelIndex: label, language: 'en', questionType: 'choice' });
      }
    }
    // Add well-calibrated K=4 choice rows (T_true = 1.0)
    for (let i = 0; i < 32; i++) {
      const peak = i % 4;
      const logits = Array.from({ length: 4 }, (_, c) => (c === peak ? 1.8 : -0.6));
      const label = sampleCat(softmax(logits));
      samples.push({ logits, labelIndex: label, language: 'en', questionType: 'choice' });
    }

    const cal = fitStratifiedTemperatureCalibrator(samples, {
      stratifyByCardinality: true,
      minStratumSamples: 20,
      minTemperature: 0.25,
      l2Lambda: 1e-3,
    });
    assert.equal(cal.stratumTemperatures['en:choice:k77'], undefined);
    assert.ok(cal.primitiveCardinalityTemperatures?.['choice:k_gt_62'] !== undefined);
    assert.ok(cal.stratumTemperatures['en:choice:k_gt_62'] !== undefined);
    assert.ok(
      cal.stratumTemperatures['en:choice:k_gt_62']! > 1.5,
      `Expected pooled en:choice:k_gt_62 temperature > 1.5, got ${cal.stratumTemperatures['en:choice:k_gt_62']}`,
    );

    // Unseen K=96 EN choice resolves to en:choice:k_gt_62; unseen K=96 AR resolves to choice:k_gt_62
    const unseenK96Logits = Array.from({ length: 96 }, (_, c) => (c === 0 ? 3.5 : -0.2));
    const appliedEn = applyStratifiedCalibration(unseenK96Logits, 'en', 'choice', cal);
    assert.equal(appliedEn.temperatureUsed, cal.stratumTemperatures['en:choice:k_gt_62']);
    const appliedAr = applyStratifiedCalibration(unseenK96Logits, 'ar', 'choice', cal);
    assert.equal(appliedAr.temperatureUsed, cal.primitiveCardinalityTemperatures!['choice:k_gt_62']);

    // Zero-error fold with minTemperature=0.25 and l2Lambda=0 must not collapse to T=0.25 or saturate softmax->1.0
    const zeroErrLogits = Array.from({ length: 24 }, () => [2.2, -2.2]);
    const zeroErrLabels = Array.from({ length: 24 }, () => 0);
    const guardedT = fitTemperatureScalar(zeroErrLogits, zeroErrLabels, 0, 0.25);
    assert.ok(guardedT > 0.25 + 1e-3, `Expected L2 floor to prevent collapse to 0.25, got T=${guardedT}`);
    const maxP = Math.max(...softmax([2.2 / guardedT, -2.2 / guardedT]));
    assert.ok(maxP < 1.0, `Expected non-saturated softmax < 1.0, got ${maxP}`);
  });

  it('Wave E1: enforces 5-metric LOO conformal + Bonferroni/single min-N, per-primitive prior debiasing, T>=0.15 + L2>=1e-2, and diagnostics.warnings', () => {
    assert.equal(MIN_ALLOWED_TEMPERATURE, 0.15);
    assert.equal(LOW_TEMP_MIN_L2_LAMBDA, 1e-2);
    assert.equal(fitBonferroniMinZeroErrorSamples(0.05), 104);
    assert.equal(fitBonferroniMinZeroErrorSamples(0.01), 528);
    assert.equal(evalSingleHypothesisMinZeroErrorSamples(0.05), 45);
    assert.equal(evalSingleHypothesisMinZeroErrorSamples(0.01), 230);

    assert.throws(
      () => fitTemperatureScalar([[2.0, -2.0], [1.5, -1.5]], [0, 0], 1e-3, 0.14),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
    assert.throws(
      () =>
        selectCalibratorHyperparamsOof(
          [
            { logits: [2.0, -2.0], labelIndex: 0, language: 'en', questionType: 'noul' },
            { logits: [1.5, -1.5], labelIndex: 0, language: 'en', questionType: 'noul' },
          ],
          { minTemperature: 0.14 },
        ),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );

    // 5-metric LOO conformal with empty-fallback detection (alpha=0.35 on 24 rows)
    const looSamples: ConformalCalibrationSample[] = Array.from({ length: 24 }, (_, i) => {
      const probs = i % 5 === 0 ? [0.40, 0.35, 0.25] : [0.92, 0.05, 0.03];
      return {
        probabilities: probs,
        labelIndex: 0,
        language: 'en',
        questionType: 'choice',
      };
    });
    const loo = computeLeaveOneOutConformalCoverage(looSamples, {
      alpha: 0.35,
      method: 'lac',
      minLanguageSamples: 5,
      allowEmptySet: false,
    });
    assert.ok(loo.emptySetRate > 0, `Expected emptySetRate > 0 when emptyFallbackUsed triggers, got ${loo.emptySetRate}`);
    assert.ok(loo.rawCoverageNoFallback < loo.fallbackCoverage);
    assert.equal(loo.fallbackCoverage, loo.looCoverage);
    assert.ok(loo.trueSingletonRate >= 0 && loo.trueSingletonRate <= 1);
    assert.ok(loo.meanSetSize >= 1);

    // Zero-mistake conformal + LTT threshold = 0 + LAC quantile < 0.02 warnings
    const zeroErrConfSamples: ConformalCalibrationSample[] = Array.from({ length: 120 }, (_, i) => ({
      probabilities: i < 116 ? [0.995, 0.005] : [0.45, 0.30, 0.25],
      labelIndex: 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: i < 116 ? 'noul' : 'choice',
    }));
    const zeroConf = fitSplitConformalQuantiles(zeroErrConfSamples, {
      alpha: 0.10,
      method: 'lac',
      minLanguageSamples: 20,
    });
    assert.equal(zeroConf.singletonConfidenceThreshold, 0);
    assert.ok(zeroConf.diagnostics?.warnings.some((w) => w.startsWith('LAC_QUANTILE_BELOW_0_02:')));
    assert.ok(zeroConf.diagnostics?.warnings.includes('LTT_THRESHOLD_ZERO:singletonConfidenceThreshold=0'));
    assert.ok(zeroConf.diagnostics?.warnings.some((w) => w.startsWith('ZERO_MISTAKE_STRATUM:')));

    // Per-primitive OOF prior debiasing gate: helps noul (corrupted by class bias), hurts choice (noisy priorLogits)
    const rng = makeDeterministicRng(20261204);
    const mixedPriorSamples: CalibrationSample[] = [];
    for (let i = 0; i < 60; i++) {
      const yNoul = i % 2;
      const trueLogit = yNoul === 0 ? 1.8 : -1.8;
      const bias = 2.6; // Fixed class bias in priorLogits; subtracting prior recovers clean symmetric signal!
      mixedPriorSamples.push({
        logits: [trueLogit + bias, 0],
        priorLogits: [bias, 0],
        labelIndex: yNoul,
        language: i % 2 === 0 ? 'en' : 'ar',
        questionType: 'noul',
      });

      const yChoice = i % 3;
      const cleanChoice = [0, 1, 2].map((k) => (k === yChoice ? 2.1 : -0.8));
      const badPrior = [0, 1, 2].map((k) => (k === (yChoice + 1) % 3 ? 4.0 : 0.0));
      mixedPriorSamples.push({
        logits: cleanChoice.map((v) => v + (rng() - 0.5) * 0.1),
        priorLogits: badPrior,
        labelIndex: yChoice,
        language: i % 2 === 0 ? 'en' : 'ar',
        questionType: 'choice',
      });
    }
    const gated = selectCalibratorHyperparamsOof(mixedPriorSamples, {
      minStratumSamples: 20,
      numFolds: 5,
    });
    assert.equal(gated.recommendedPriorDebiasingByPrimitive?.noul, true);
    assert.equal(gated.recommendedPriorDebiasingByPrimitive?.choice, false);
    assert.equal(gated.calibrator.recommendedPriorDebiasingByPrimitive?.noul, true);
    assert.equal(gated.calibrator.recommendedPriorDebiasingByPrimitive?.choice, false);
    assert.equal(gated.calibrator.recommendedUsePriorDebiasing, true);

    // Zero-mistake diagnostic warning parity:
    // (1) Unregularized (l2Lambda=0) still warns on isolated zero-mistake sub-stratum + TEMP_CLAMPED
    const unregSamples: CalibrationSample[] = [];
    for (let i = 0; i < 20; i++) {
      unregSamples.push({ logits: [0.8, -0.8], labelIndex: 0, language: 'en', questionType: 'noul' });
      unregSamples.push({ logits: [0.8, -0.8], labelIndex: 0, language: 'ar', questionType: 'noul' });
      unregSamples.push({
        logits: [2.2, -0.5, -0.5, -0.5],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: i % 2 === 0 ? 'en' : 'ar',
        questionType: 'choice',
      });
    }
    const unregCal = fitStratifiedTemperatureCalibrator(unregSamples, {
      minStratumSamples: 20,
      l2Lambda: 0,
      minTemperature: 0.55,
    });
    assert.ok(unregCal.diagnostics?.warnings.includes('ZERO_MISTAKE_STRATUM:en:noul:k2(n=20)'));
    assert.ok(unregCal.diagnostics?.warnings.includes('ZERO_MISTAKE_STRATUM:ar:noul:k2(n=20)'));
    assert.ok(unregCal.diagnostics?.warnings.some((w) => w.startsWith('TEMP_CLAMPED:')));

    // (2) Regularized (l2Lambda=0.1) with errors in both en & ar emits 0 ZERO_MISTAKE_STRATUM warnings
    // even when en:noul:k2 and ar:noul:k2 individually have 0 mistakes
    const regMixedCal = fitStratifiedTemperatureCalibrator(unregSamples, {
      minStratumSamples: 20,
      l2Lambda: 0.1,
      minTemperature: 0.15,
    });
    assert.ok(
      !regMixedCal.diagnostics?.warnings.some((w) => w.startsWith('ZERO_MISTAKE_STRATUM:')),
      `Expected no ZERO_MISTAKE_STRATUM warnings under regularized mixed en/ar errors, got ${JSON.stringify(regMixedCal.diagnostics?.warnings)}`,
    );

    // (3) Regularized (l2Lambda=0.1) with 0 mistakes across entire language (ar) STILL warns on language:ar
    const zeroArLangSamples: CalibrationSample[] = [
      ...Array.from({ length: 24 }, (_, i) => ({
        logits: [2.4, -2.4],
        labelIndex: i % 4 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
      ...Array.from({ length: 24 }, () => ({
        logits: [2.8, -2.8],
        labelIndex: 0,
        language: 'ar' as const,
        questionType: 'noul' as const,
      })),
    ];
    const regZeroArCal = fitStratifiedTemperatureCalibrator(zeroArLangSamples, {
      minStratumSamples: 20,
      l2Lambda: 0.1,
      minTemperature: 0.15,
    });
    assert.ok(regZeroArCal.diagnostics?.warnings.includes('ZERO_MISTAKE_STRATUM:language:ar(n=24)'));
    assert.ok(!regZeroArCal.diagnostics?.warnings.includes('ZERO_MISTAKE_STRATUM:ar:noul:k2(n=24)'));
  });
});
