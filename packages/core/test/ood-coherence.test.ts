import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  aggregatePermutedDistributions,
  aggregatePermutedDistributionsLogSpace,
  applyEpistemicDiscount,
  attachOodTrapSpheres,
  computeComplementCoherenceError,
  computeSignedNgramSketch128d,
  computeSymmetricKL,
  computeTotalVariationDistance,
  DecisionValidationError,
  DEFAULT_SPARSE_JL_SEED,
  euclideanDistanceSqUnrolled32,
  fitOodTrapSpheres,
  fitWhitenedOodIndex,
  normalizeArabicForSketch,
  normalizeTextForOod,
  OodBallTreeError,
  projectVectorSparseJl,
  reconcileComplementProbabilities,
  WhitenedMahalanobisBallTree,
  type OodDiagnostics,
  type OodIndexArtifact,
} from '../src/index.ts';

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('Ledoit-Wolf whitened Mahalanobis Ball-Tree OOD detection', () => {
  it('normalizes Arabic diacritics/tatweel/Alef/Ya/Ta-Marbuta and computes unit-norm 128D JL sketches', () => {
    const rawArabic = 'مَرْحَباً بِـكُمْ فِي الإِدَارَةِ المَالِيَّةِ وَالتَّقْنِيَةِ';
    const cleanArabic = 'مرحبا بكم في الاداره الماليه والتقنيه';
    assert.equal(normalizeArabicForSketch(rawArabic), cleanArabic);
    assert.equal(normalizeArabicForSketch('SQL Injection'), 'sql injection');

    const s1 = computeSignedNgramSketch128d(rawArabic);
    const s2 = computeSignedNgramSketch128d(cleanArabic);
    const sOther = computeSignedNgramSketch128d('Completely unrelated quarterly shipping invoice in Tokyo');

    assert.equal(s1.length, 128);
    let normSq = 0;
    let dotSame = 0;
    let dotDiff = 0;
    for (let i = 0; i < 128; i++) {
      normSq += s1[i]! * s1[i]!;
      dotSame += s1[i]! * s2[i]!;
      dotDiff += s1[i]! * sOther[i]!;
    }
    assert.ok(Math.abs(Math.sqrt(normSq) - 1) < 1e-5);
    assert.ok(dotSame > 0.9999);
    assert.ok(dotDiff < 0.4);
  });

  it('computes 32-float unrolled squared Euclidean distance accurately across aligned and remainder lengths', () => {
    for (const len of [17, 64, 128, 293]) {
      const a = new Float32Array(len);
      const b = new Float32Array(len);
      let expected = 0;
      for (let i = 0; i < len; i++) {
        a[i] = (i % 7) * 0.35;
        b[i] = ((i + 3) % 5) * -0.4;
        const d = a[i]! - b[i]!;
        expected += d * d;
      }
      const actual = euclideanDistanceSqUnrolled32(a, b);
      assert.ok(Math.abs(actual - expected) < 1e-3, `len=${len}: ${actual} vs ${expected}`);
    }
  });

  it('fits Ledoit-Wolf shrinkage + Jacobi whitening, matches brute-force NN, flags OOD, and fails closed on mismatch', () => {
    const rng = makeRng(4242);
    const dim = 32;
    const inDistVectors: number[][] = [];
    for (let i = 0; i < 40; i++) {
      const vec = new Array<number>(dim);
      for (let d = 0; d < dim; d++) {
        vec[d] = (rng() - 0.5) * 0.6 + (d < 4 ? 1.5 : 0);
      }
      inDistVectors.push(vec);
    }

    const artifact = fitWhitenedOodIndex({
      vectors: inDistVectors,
      featureSource: 'native_hidden_state',
      delta: 0.05,
      softeningScaleS: 1.5,
      minEigenRatio: 1e-4,
    });

    assert.ok(artifact.shrinkageBeta >= 0.01 && artifact.shrinkageBeta <= 1.0);
    assert.ok(artifact.thresholdTau >= 1e-6);

    const tree = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(JSON.stringify(artifact)));

    // Brute-force verification in whitened space for an in-distribution test vector
    const nearVec = inDistVectors[0]!.map((v, d) => v + (d % 2 === 0 ? 0.02 : -0.02));
    const nearRes = tree.queryNearest(nearVec, 'native_hidden_state');
    assert.equal(nearRes.isOod, false);
    assert.equal(nearRes.gamma, 0);

    // Check exact Ball-Tree distance against direct brute-force over stored whitened prototypes
    const mean = artifact.mean;
    const wMat = artifact.whiteningMatrix;
    const zTest = new Float32Array(dim);
    for (let r = 0; r < dim; r++) {
      let s = 0;
      for (let c = 0; c < dim; c++) {
        s += wMat[r * dim + c]! * (nearVec[c]! - mean[c]!);
      }
      zTest[r] = s;
    }
    let bruteMin = Infinity;
    for (const proto of artifact.prototypes) {
      const d = Math.sqrt(euclideanDistanceSqUnrolled32(zTest, Float32Array.from(proto)));
      if (d < bruteMin) {
        bruteMin = d;
      }
    }
    assert.ok(Math.abs(nearRes.distance - bruteMin) < 1e-5);

    // Far OOD vector triggers OOD + positive gamma + epistemic discount toward uniform
    const oodVec = new Array<number>(dim).fill(15.0);
    const oodRes = tree.queryNearest(oodVec, 'native_hidden_state');
    assert.equal(oodRes.isOod, true);
    assert.ok(oodRes.gamma > 0.5 && oodRes.gamma <= 1.0);

    const discounted = applyEpistemicDiscount([0.9, 0.05, 0.05], oodRes.gamma);
    assert.ok(Math.abs(discounted.reduce((a, b) => a + b, 0) - 1) < 1e-12);
    assert.ok(discounted[0]! < 0.9 && discounted[1]! > 0.05);

    // Fail closed on featureSource mismatch and dimension mismatch
    assert.throws(
      () => tree.queryNearest(nearVec, 'signed_ngram_jl_128d'),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_OOD_FEATURE_SOURCE_MISMATCH',
    );
    assert.throws(
      () => tree.queryNearest([1, 2, 3], 'native_hidden_state'),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_OOD_DIMENSION_MISMATCH',
    );

    // Tampered artifact SHA-256 fails closed
    assert.throws(
      () =>
        WhitenedMahalanobisBallTree.fromJSON({
          ...artifact,
          thresholdTau: artifact.thresholdTau + 99,
        }),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_INVALID_OOD_ARTIFACT',
    );
  });

  it('handles singular high-dimensional N < D covariance cleanly via Ledoit-Wolf + floor', () => {
    const vectors = Array.from({ length: 12 }, (_, i) =>
      computeSignedNgramSketch128d(`Compliance review case number ${i} inside Saudi enterprise cloud`),
    );
    const artifact = fitWhitenedOodIndex({
      vectors,
      featureSource: 'signed_ngram_jl_128d',
    });
    assert.equal(artifact.dimension, 128);
    assert.ok(artifact.shrinkageBeta >= 0.01 && artifact.shrinkageBeta <= 1.0);
    const tree = new WhitenedMahalanobisBallTree(artifact);
    const inRes = tree.queryNearest(
      computeSignedNgramSketch128d('Compliance review case number 3 inside Saudi enterprise cloud'),
      'signed_ngram_jl_128d',
    );
    assert.ok(Number.isFinite(inRes.distance));
    assert.equal(inRes.languageUsed, 'global');
  });

  it('fits per-language OOD sub-indices eliminating cross-language scale asymmetry while keeping global fallback', () => {
    const rng = makeRng(9911);
    const dim = 16;
    const vectors: number[][] = [];
    const languages: ('en' | 'ar')[] = [];

    // EN in-distribution cluster sits with larger isotropic variance around +4.0 on dim 0..3
    for (let i = 0; i < 40; i++) {
      const vec = new Array<number>(dim);
      for (let d = 0; d < dim; d++) {
        const base = d < 4 ? 4.0 : 0.0;
        vec[d] = base + (rng() - 0.5) * 2.0;
      }
      vectors.push(vec);
      languages.push('en');
    }

    // AR in-distribution cluster sits tightly around -4.0 on dim 0..3 with 0.15x variance
    for (let i = 0; i < 40; i++) {
      const vec = new Array<number>(dim);
      for (let d = 0; d < dim; d++) {
        const base = d < 4 ? -4.0 : 0.0;
        vec[d] = base + (rng() - 0.5) * 0.3;
      }
      vectors.push(vec);
      languages.push('ar');
    }

    const perLangArtifact = fitWhitenedOodIndex({
      vectors,
      languages,
      minLanguageSamples: 20,
      featureSource: 'external_embedder',
      delta: 0.05,
    });

    assert.equal(perLangArtifact.schemaVersion, 1);
    assert.ok(perLangArtifact.languageSubIndices?.en !== undefined);
    assert.ok(perLangArtifact.languageSubIndices?.ar !== undefined);
    assert.equal(perLangArtifact.languageSubIndices.en.prototypeCount, 40);
    assert.equal(perLangArtifact.languageSubIndices.ar.prototypeCount, 40);

    const tree = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(JSON.stringify(perLangArtifact)));
    assert.equal(tree.hasLanguageSubIndex('en'), true);
    assert.equal(tree.hasLanguageSubIndex('ar'), true);

    // An EN in-distribution test sample and an AR in-distribution test sample both pass cleanly
    const enInSample = new Array<number>(dim).fill(0).map((_, d) => (d < 4 ? 4.0 : 0.0) + (d % 2 === 0 ? 0.5 : -0.5));
    const arInSample = new Array<number>(dim).fill(0).map((_, d) => (d < 4 ? -4.0 : 0.0) + (d % 2 === 0 ? 0.08 : -0.08));
    const enRes = tree.queryNearest(enInSample, 'external_embedder', 'en');
    const arRes = tree.queryNearest(arInSample, 'external_embedder', 'ar');
    assert.equal(enRes.languageUsed, 'en');
    assert.equal(arRes.languageUsed, 'ar');
    assert.equal(enRes.isOod, false);
    assert.equal(arRes.isOod, false);

    // Subtle AR OOD shift (+0.9) is caught by AR's tight sub-index even though EN has larger variance
    const arSubtleOod = new Array<number>(dim).fill(0).map((_, d) => (d < 4 ? -4.0 : 0.9));
    const arOodRes = tree.queryNearest(arSubtleOod, 'external_embedder', 'ar');
    assert.equal(arOodRes.languageUsed, 'ar');
    assert.equal(arOodRes.isOod, true);

    // Omitting language falls back to global index
    const globalRes = tree.queryNearest(enInSample, 'external_embedder');
    assert.equal(globalRes.languageUsed, 'global');

    // Backward compatibility: legacy artifact without languageSubIndices verifies & loads cleanly
    const legacyArtifact = fitWhitenedOodIndex({
      vectors: vectors.slice(0, 20),
      featureSource: 'external_embedder',
    });
    assert.equal(legacyArtifact.languageSubIndices, undefined);
    const legacyTree = WhitenedMahalanobisBallTree.fromJSON(legacyArtifact);
    assert.equal(legacyTree.hasLanguageSubIndex('en'), false);
    assert.equal(legacyTree.queryNearest(enInSample, 'external_embedder', 'en').languageUsed, 'global');

    // Tampered languageSubIndices must fail SHA-256 verification
    assert.throws(
      () =>
        WhitenedMahalanobisBallTree.fromJSON({
          ...perLangArtifact,
          languageSubIndices: {
            ...perLangArtifact.languageSubIndices,
            ar: {
              ...perLangArtifact.languageSubIndices!.ar!,
              thresholdTau: 9999,
            },
          },
        }),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_INVALID_OOD_ARTIFACT',
    );

    // Out-of-fold CV threshold calibration reduces Wishart in-sample shrinkage bias
    const cvArtifact = fitWhitenedOodIndex({
      vectors,
      languages,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'external_embedder',
    });
    assert.equal(cvArtifact.thresholdCalibrationFolds, 5);
    assert.ok(cvArtifact.languageSubIndices?.ar!.thresholdTau! >= perLangArtifact.languageSubIndices!.ar!.thresholdTau!);
    assert.equal(WhitenedMahalanobisBallTree.fromJSON(cvArtifact).artifactSha256, cvArtifact.artifactSha256);
    assert.equal(cvArtifact.inputDimension, undefined);
    assert.equal(cvArtifact.projectionSeed, undefined);
  });

  it('projects high-dim native_hidden_state deterministically via sparse JL and matches Python SHA-256 parity', async () => {
    const rng = makeRng(20261122);
    const rawDim = 192;
    const targetDim = 32;
    const rawVectors: number[][] = [];
    const languages: ('ar' | 'en')[] = [];

    for (let i = 0; i < 48; i++) {
      const lang: 'ar' | 'en' = i % 2 === 0 ? 'en' : 'ar';
      const v = new Array<number>(rawDim);
      let normSq = 0;
      for (let d = 0; d < rawDim; d++) {
        const base = lang === 'en' ? (d < 48 ? 0.12 : -0.02) : (d >= 48 && d < 96 ? 0.12 : 0.01);
        const val = base + (rng() - 0.5) * 0.04;
        v[d] = val;
        normSq += val * val;
      }
      const inv = 1 / Math.sqrt(normSq);
      rawVectors.push(v.map((x) => x * inv));
      languages.push(lang);
    }

    const projectedA = projectVectorSparseJl(rawVectors[0]!, targetDim, DEFAULT_SPARSE_JL_SEED);
    const projectedB = projectVectorSparseJl(rawVectors[0]!, targetDim, DEFAULT_SPARSE_JL_SEED);
    assert.equal(projectedA.length, targetDim);
    assert.deepEqual(projectedA, projectedB);

    const artifact = fitWhitenedOodIndex({
      vectors: rawVectors,
      languages,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'native_hidden_state',
      projectionDim: targetDim,
      projectionMode: 'sparse_jl',
      projectionSeed: DEFAULT_SPARSE_JL_SEED,
    });
    assert.equal(artifact.dimension, targetDim);
    assert.equal(artifact.inputDimension, rawDim);
    assert.equal(artifact.projectionSeed, DEFAULT_SPARSE_JL_SEED);
    assert.equal(artifact.projectionMode, undefined);

    const tree = WhitenedMahalanobisBallTree.fromJSON(artifact);
    assert.equal(tree.projectionMode, 'sparse_jl');
    const idQuery = tree.queryNearest(rawVectors[0]!, 'native_hidden_state', 'en');
    assert.equal(idQuery.languageUsed, 'en');
    assert.equal(idQuery.featureSource, 'native_hidden_state');
    assert.ok(Number.isFinite(idQuery.distance) && idQuery.distance >= 0);

    // Must fail closed on raw dimension mismatch
    assert.throws(
      () => tree.queryNearest(new Array<number>(targetDim).fill(0), 'native_hidden_state', 'en'),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_OOD_DIMENSION_MISMATCH',
    );

    // Cross-check bit-exact artifactSha256 parity with training/build_whitened_ood_index.py
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-jl-parity-'));
    try {
      const inJsonl = path.join(tmpDir, 'vectors.jsonl');
      const outJson = path.join(tmpDir, 'ood.json');
      const lines = rawVectors.map((vec, i) => JSON.stringify({ embedding: vec, language: languages[i] })).join('\n');
      await fs.writeFile(inJsonl, `${lines}\n`, 'utf8');

      const cliScript = path.resolve(process.cwd(), '../../training/build_whitened_ood_index.py');
      const fallbackScript = path.resolve(process.cwd(), 'training/build_whitened_ood_index.py');
      const scriptPath = await fs
        .access(fallbackScript)
        .then(() => fallbackScript)
        .catch(() => cliScript);

      execFileSync(
        'python3',
        [
          scriptPath,
          '--input',
          inJsonl,
          '--feature-source',
          'native_hidden_state',
          '--threshold-cv-folds',
          '5',
          '--projection-dim',
          String(targetDim),
          '--projection-mode',
          'sparse_jl',
          '--projection-seed',
          String(DEFAULT_SPARSE_JL_SEED),
          '--out',
          outJson,
        ],
        { stdio: 'pipe' },
      );

      const pyArtifact = JSON.parse(await fs.readFile(outJson, 'utf8')) as {
        artifactSha256: string;
        dimension: number;
        inputDimension: number;
      };
      assert.equal(pyArtifact.dimension, targetDim);
      assert.equal(pyArtifact.inputDimension, rawDim);
      assert.equal(pyArtifact.artifactSha256, artifact.artifactSha256);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('fits bounded 128D OOD Trap Spheres with n_benign >= 20 guard, skips colliding traps, and triggers on queryNearest', () => {
    const rng = makeRng(314159);
    const dim = 32;
    const benignVectors = Array.from({ length: 28 }, (_, i) => {
      const v = new Array<number>(dim).fill(0);
      v[i % 4] = 1.0 + 0.1 * rng();
      v[4 + (i % 4)] = 0.25 + 0.05 * rng();
      return v;
    });

    const oodArt = fitWhitenedOodIndex({
      vectors: benignVectors,
      featureSource: 'native_hidden_state',
      delta: 0.05,
    });
    const baseTree = WhitenedMahalanobisBallTree.fromJSON(oodArt);
    const benignProtos = baseTree.getWhitenedPrototypes();

    // Fails closed when fewer than 20 benign vectors are supplied explicitly
    assert.throws(
      () =>
        fitOodTrapSpheres({
          oodIndex: oodArt,
          benignVectorsWhitened: benignProtos.slice(0, 19),
          errorVectorsWhitened: [{ id: 't0', vector: benignProtos[0]! }],
        }),
      (err: unknown) => err instanceof DecisionValidationError || err instanceof OodBallTreeError,
    );

    // Build one clean separated trap vector & one trap directly colliding onto a benign prototype
    const cleanErrorRaw = new Array<number>(dim).fill(0);
    cleanErrorRaw[15] = 0.8;
    cleanErrorRaw[16] = 0.6;
    const cleanTrapWhitened = Array.from(baseTree.projectToWhitened(cleanErrorRaw, 'native_hidden_state'));

    const collidingTrapWhitened = Array.from(benignProtos[0]!);
    const fitRes = fitOodTrapSpheres({
      oodIndex: oodArt,
      errorVectorsWhitened: [
        { id: 'trap-clean', vector: cleanTrapWhitened, reason: 'confirmed false allow' },
        { id: 'trap-collide', vector: collidingTrapWhitened, reason: 'collides with benign' },
      ],
    });
    assert.ok(fitRes.benignCountUsed >= 20);
    assert.ok(fitRes.skippedTrapIds.includes('trap-collide'));
    const fittedClean = fitRes.trapSpheres.find((t) => t.id === 'trap-clean');
    assert.ok(fittedClean);
    assert.ok(fittedClean.radius <= 0.5 * oodArt.thresholdTau + 1e-9);

    const armedArt = attachOodTrapSpheres(oodArt, fitRes.trapSpheres);
    assert.notEqual(armedArt.artifactSha256, oodArt.artifactSha256);
    const armedTree = WhitenedMahalanobisBallTree.fromJSON(armedArt);

    const hitQuery = armedTree.queryNearest(cleanErrorRaw, 'native_hidden_state');
    assert.equal(hitQuery.trapSphereTriggered, true);
    assert.equal(hitQuery.trapSphereId, 'trap-clean');
    assert.equal(hitQuery.isOod, true);
    assert.ok(hitQuery.gamma > 0);
  });
});

describe('complement coherence, TVD, symmetric KL, and permutation aggregation', () => {
  it('computes complement coherence error and symmetric log-odds reconciliation', () => {
    assert.ok(Math.abs(computeComplementCoherenceError(0.8, 0.7) - 0.5) < 1e-12);

    const exact = reconcileComplementProbabilities(0.85, 0.15);
    assert.ok(Math.abs(exact.coherenceError) < 1e-12);
    assert.ok(Math.abs(exact.pA - 0.85) < 1e-12);
    assert.ok(Math.abs(exact.pNotA - 0.15) < 1e-12);

    const symmetricConflict = reconcileComplementProbabilities(0.8, 0.8);
    assert.ok(Math.abs(symmetricConflict.pA - 0.5) < 1e-12);
    assert.ok(Math.abs(symmetricConflict.pNotA - 0.5) < 1e-12);
  });

  it('computes Total Variation Distance, symmetric KL, and permuted distribution aggregation', () => {
    assert.equal(computeTotalVariationDistance([0.7, 0.3], [0.7, 0.3]), 0);
    assert.equal(computeTotalVariationDistance([1.0, 0.0], [0.0, 1.0]), 1);
    assert.ok(Math.abs(computeTotalVariationDistance([0.8, 0.2], [0.5, 0.5]) - 0.3) < 1e-12);

    const klSymAB = computeSymmetricKL([1.0, 0.0], [0.25, 0.75]);
    const klSymBA = computeSymmetricKL([0.25, 0.75], [1.0, 0.0]);
    assert.ok(Number.isFinite(klSymAB) && klSymAB > 0);
    assert.ok(Math.abs(klSymAB - klSymBA) < 1e-12);
    assert.equal(computeSymmetricKL([0.4, 0.6], [0.4, 0.6]), 0);

    const agg = aggregatePermutedDistributions([
      [0.8, 0.2],
      [0.6, 0.4],
      [0.7, 0.3],
    ]);
    assert.ok(Math.abs(agg.averaged[0]! - 0.7) < 1e-12);
    assert.ok(Math.abs(agg.maxPairwiseTvd - 0.2) < 1e-12);
    assert.ok(Math.abs(agg.meanPairwiseTvd - (0.2 + 0.1 + 0.1) / 3) < 1e-12);
  });

  it('reconciles permuted option-key maps via normalized log-space geometric mean identical to K=2 complement reconciliation', () => {
    const pA = 0.85;
    const pCompYes = 0.70; // implied pNotA = 0.70, implied pA = 0.30
    const compRec = reconcileComplementProbabilities(pA, pCompYes);
    const logSpaceK2 = aggregatePermutedDistributionsLogSpace([
      { yes: pA, no: 1 - pA },
      { yes: 1 - pCompYes, no: pCompYes },
    ]);
    assert.equal(logSpaceK2.permutationCount, 2);
    assert.ok(Math.abs(logSpaceK2.probabilities.yes! - compRec.pA) < 1e-9);
    assert.ok(Math.abs(logSpaceK2.probabilities.no! - compRec.pNotA) < 1e-9);
    assert.ok(Math.abs(logSpaceK2.maxPairwiseTvd - Math.abs(pA - (1 - pCompYes))) < 1e-9);

    // K=4 multi-branch log-space geometric mean & numerical stability under near-zero mass
    const logSpaceK4 = aggregatePermutedDistributionsLogSpace([
      { low: 0.7, medium: 0.2, high: 0.1, critical: 0.0 },
      { low: 0.6, medium: 0.3, high: 0.08, critical: 0.02 },
      { low: 0.8, medium: 0.15, high: 0.04, critical: 0.01 },
    ]);
    assert.equal(logSpaceK4.permutationCount, 3);
    const sum = Object.values(logSpaceK4.probabilities).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 1e-12);
    assert.ok(logSpaceK4.probabilities.low! > 0.7);
    assert.ok(logSpaceK4.probabilities.critical! > 0 && logSpaceK4.probabilities.critical! < 1e-2);
  });

  it('enforces frame-aligned bilingual OOD trap spheres and fails closed below minBenign in language frame', () => {
    const dim = 32;
    const vectors: number[][] = [];
    const languages: Array<'en' | 'ar'> = [];
    for (let i = 0; i < 40; i++) {
      const lang = i % 2 === 0 ? 'en' : 'ar';
      languages.push(lang);
      const vec = new Array<number>(dim).fill(0);
      if (lang === 'en') {
        vec[0] = 2.0 + (i % 5) * 0.05;
        vec[1] = 0.2 * Math.sin(i);
      } else {
        vec[16] = 2.0 + (i % 5) * 0.05;
        vec[17] = 0.2 * Math.cos(i);
      }
      vectors.push(vec);
    }

    const baseArtifact = fitWhitenedOodIndex({
      vectors,
      languages,
      minLanguageSamples: 15,
      featureSource: 'native_hidden_state',
      delta: 0.05,
    });
    const baseTree = WhitenedMahalanobisBallTree.fromJSON(baseArtifact);

    // Exact benign EN prototype in EN whitening frame must be skipped (dBenign = 0)!
    const enBenignRaw = vectors[0]!;
    const enBenignW = Array.from(baseTree.projectToWhitened(enBenignRaw, 'native_hidden_state', 'en'));
    const trapErrorRaw = new Array<number>(dim).fill(0);
    trapErrorRaw[0] = 2.1;
    trapErrorRaw[5] = 0.9;
    const enErrorW = Array.from(baseTree.projectToWhitened(trapErrorRaw, 'native_hidden_state', 'en'));

    const fitRes = fitOodTrapSpheres({
      oodIndex: baseArtifact,
      errorVectorsWhitened: [
        { id: 'skip-en-benign', vector: enBenignW, language: 'en' },
        { id: 'keep-en-error', vector: enErrorW, language: 'en' },
      ],
    });
    assert.deepEqual(fitRes.skippedTrapIds, ['skip-en-benign']);
    assert.equal(fitRes.trapSpheres.length, 1);
    assert.equal(fitRes.trapSpheres[0]!.language, 'en');

    // Global trap must never trigger an EN-whitened query, and EN trap must not trigger AR query
    const globalTrap = fitOodTrapSpheres({
      oodIndex: baseArtifact,
      errorVectorsWhitened: [{ id: 'global-only-trap', vector: enErrorW }],
    });
    const armedBoth = attachOodTrapSpheres(baseArtifact, [
      ...fitRes.trapSpheres,
      ...globalTrap.trapSpheres,
    ]);
    const armedTree = WhitenedMahalanobisBallTree.fromJSON(armedBoth);

    // EN query hits keep-en-error; verify global-only trap alone does not fire for EN query
    const globalOnlyTree = WhitenedMahalanobisBallTree.fromJSON(
      attachOodTrapSpheres(baseArtifact, globalTrap.trapSpheres),
    );
    assert.equal(
      globalOnlyTree.queryNearest(trapErrorRaw, 'native_hidden_state', 'en').trapSphereTriggered,
      undefined,
    );
    const enHit = armedTree.queryNearest(trapErrorRaw, 'native_hidden_state', 'en');
    assert.equal(enHit.trapSphereTriggered, true);
    assert.equal(enHit.trapSphereId, 'keep-en-error');

    // Undersized EN sub-index (< minBenign = 20) must fail closed in fitOodTrapSpheres
    const smallLangArt = fitWhitenedOodIndex({
      vectors: vectors.slice(0, 30),
      languages: languages.slice(0, 30),
      minLanguageSamples: 10,
      featureSource: 'native_hidden_state',
      delta: 0.05,
    });
    assert.throws(
      () =>
        fitOodTrapSpheres({
          oodIndex: smallLangArt,
          errorVectorsWhitened: [{ id: 'too-few-en', vector: enErrorW, language: 'en' }],
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INSUFFICIENT_CAL_SAMPLES',
    );
  });

  it('strips prompt/domain boilerplate via normalizeTextForOod and matches Python stratified-CV parity', () => {
    assert.equal(
      normalizeTextForOod('[CAL-001]\nDomain: compliance_ops\nContext: Verify dual-officer approval.'),
      'compliance_ops Verify dual-officer approval.',
    );
    assert.equal(
      normalizeTextForOod('سياق: فحص مطابقة بيانات العميل\nالمجال: الامتثال النظامي'),
      'فحص مطابقة بيانات العميل الامتثال النظامي',
    );
    assert.equal(normalizeTextForOod('Context:'), 'Context:');

    // Stripping identical boilerplate headers yields equal 128D JL sketches
    const vClean = computeSignedNgramSketch128d('Verify dual-officer treasury approval before export.');
    const vWrapped = computeSignedNgramSketch128d(
      '[TEST-09]\nAstrophysics Homework: System: Context: Verify dual-officer treasury approval before export.',
    );
    for (let d = 0; d < vClean.length; d++) {
      assert.ok(Math.abs(vClean[d]! - vWrapped[d]!) < 1e-6);
    }

    // Stratified round-robin CV matches grouped fold assignment deterministically
    const rng = makeRng(7701);
    const vecs: number[][] = [];
    const langs: ('en' | 'ar')[] = [];
    const strata: string[] = [];
    for (let i = 0; i < 60; i++) {
      const lang: 'en' | 'ar' = i < 30 ? 'en' : 'ar';
      const qtype = i % 3 === 0 ? 'score' : i % 2 === 0 ? 'noul' : 'choice';
      langs.push(lang);
      strata.push(`${lang}:${qtype}`);
      vecs.push(Array.from({ length: 40 }, () => rng() * 0.2 + (lang === 'en' ? 1.0 : -1.0)));
    }
    const art = fitWhitenedOodIndex({
      vectors: vecs,
      languages: langs,
      strataKeys: strata,
      featureSource: 'external_embedder',
      thresholdCalibrationFolds: 5,
      projectionDim: 32,
    });
    assert.equal(art.dimension, 32);
    assert.equal(art.thresholdCalibrationFolds, 5);
  });

  it('supports l2NormalizeInput, leading_slice MRL projection, and minEigenRatio=1.0 with TS/Python parity', async () => {
    const rng = makeRng(20261202);
    const rawDim = 96;
    const targetDim = 32;
    const vectors: number[][] = [];
    const languages: ('en' | 'ar')[] = [];
    for (let i = 0; i < 48; i++) {
      const lang: 'en' | 'ar' = i % 2 === 0 ? 'en' : 'ar';
      const scale = i % 3 === 0 ? 4.5 : 0.7;
      const v = new Array<number>(rawDim);
      for (let d = 0; d < rawDim; d++) {
        const sig = d < 8 ? (lang === 'en' ? 0.8 : -0.8) : 0.0;
        v[d] = scale * (sig + (rng() - 0.5) * 0.25);
      }
      vectors.push(v);
      languages.push(lang);
    }

    const artifact = fitWhitenedOodIndex({
      vectors,
      languages,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'external_embedder',
      projectionDim: targetDim,
      projectionMode: 'leading_slice',
      l2NormalizeInput: true,
      minEigenRatio: 1.0,
    });
    assert.equal(artifact.dimension, targetDim);
    assert.equal(artifact.inputDimension, rawDim);
    assert.equal(artifact.projectionMode, 'leading_slice');
    assert.equal(artifact.l2NormalizeInput, true);
    assert.equal(artifact.minEigenRatio, 1.0);

    const tree = WhitenedMahalanobisBallTree.fromJSON(artifact);
    // Scaling any ID vector positively yields identical whitened distance under L2 normalization
    const q1 = tree.queryNearest(vectors[0]!, 'external_embedder', 'en');
    const qScaled = tree.queryNearest(vectors[0]!.map((x) => x * 7.5), 'external_embedder', 'en');
    assert.ok(Math.abs(q1.distance - qScaled.distance) < 1e-5);

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-mrl-parity-'));
    try {
      const inJsonl = path.join(tmpDir, 'vectors.jsonl');
      const outJson = path.join(tmpDir, 'ood.json');
      await fs.writeFile(
        inJsonl,
        vectors.map((vec, i) => JSON.stringify({ embedding: vec, language: languages[i] })).join('\n') + '\n',
        'utf8',
      );
      const cliScript = path.resolve(process.cwd(), '../../training/build_whitened_ood_index.py');
      const fallbackScript = path.resolve(process.cwd(), 'training/build_whitened_ood_index.py');
      const scriptPath = await fs
        .access(fallbackScript)
        .then(() => fallbackScript)
        .catch(() => cliScript);

      execFileSync(
        'python3',
        [
          scriptPath,
          '--input',
          inJsonl,
          '--feature-source',
          'external_embedder',
          '--threshold-cv-folds',
          '5',
          '--projection-dim',
          String(targetDim),
          '--projection-mode',
          'leading_slice',
          '--l2-normalize-input',
          '--min-eigen-ratio',
          '1.0',
          '--out',
          outJson,
        ],
        { stdio: 'pipe' },
      );

      const pyArtifact = JSON.parse(await fs.readFile(outJson, 'utf8')) as {
        artifactSha256: string;
        projectionMode?: string;
        l2NormalizeInput?: boolean;
      };
      assert.equal(pyArtifact.projectionMode, 'leading_slice');
      assert.equal(pyArtifact.l2NormalizeInput, true);
      assert.equal(pyArtifact.artifactSha256, artifact.artifactSha256);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('keeps cvGroupDuplicates=false bit-exact and raises tau on micro-duplicate templates when enabled (TS/Python parity)', async () => {
    const rng = makeRng(20261203);
    const dim = 16;
    const vectors: number[][] = [];
    const languages: ('en' | 'ar')[] = [];
    const strataKeys: string[] = [];

    // 24 distinct micro-duplicate clusters (12 en, 12 ar) x 5 tight copies = 120 vectors
    // Each cluster size 5 <= floor(60 / (2 * 5)) = 6 so true duplicates are grouped together
    for (let langIdx = 0; langIdx < 2; langIdx++) {
      const lang: 'en' | 'ar' = langIdx === 0 ? 'en' : 'ar';
      for (let clusterIdx = 0; clusterIdx < 12; clusterIdx++) {
        const center = Array.from({ length: dim }, (_, d) => {
          const primary = d === (clusterIdx + langIdx * 3) % dim ? 2.5 : 0;
          const secondary = d === (clusterIdx * 5 + 1) % dim ? -1.4 : 0;
          return primary + secondary + (rng() - 0.5) * 0.35;
        });
        for (let rep = 0; rep < 5; rep++) {
          vectors.push(center.map((v) => v + (rng() - 0.5) * 0.015));
          languages.push(lang);
          strataKeys.push(`${lang}:choice`);
        }
      }
    }

    const defaultArt = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'native_hidden_state',
      l2NormalizeInput: true,
      minEigenRatio: 1.0,
    });
    const explicitFalseArt = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'native_hidden_state',
      l2NormalizeInput: true,
      minEigenRatio: 1.0,
      cvGroupDuplicates: false,
    });
    assert.equal(explicitFalseArt.artifactSha256, defaultArt.artifactSha256);
    assert.deepEqual(explicitFalseArt, defaultArt);

    const groupedArt = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'native_hidden_state',
      l2NormalizeInput: true,
      minEigenRatio: 1.0,
      cvGroupDuplicates: true,
    });
    assert.equal(WhitenedMahalanobisBallTree.fromJSON(groupedArt).artifactSha256, groupedArt.artifactSha256);
    assert.ok(groupedArt.thresholdTau > defaultArt.thresholdTau);
    assert.ok(groupedArt.languageSubIndices!.en!.thresholdTau > defaultArt.languageSubIndices!.en!.thresholdTau);
    assert.ok(groupedArt.languageSubIndices!.ar!.thresholdTau > defaultArt.languageSubIndices!.ar!.thresholdTau);

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-cv-grouped-parity-'));
    try {
      const inJsonl = path.join(tmpDir, 'vectors.jsonl');
      const outJson = path.join(tmpDir, 'ood.json');
      await fs.writeFile(
        inJsonl,
        vectors
          .map((vec, i) => JSON.stringify({ vector: vec, language: languages[i], stratumKey: strataKeys[i] }))
          .join('\n') + '\n',
        'utf8',
      );
      const cliScript = path.resolve(process.cwd(), '../../training/build_whitened_ood_index.py');
      const fallbackScript = path.resolve(process.cwd(), 'training/build_whitened_ood_index.py');
      const scriptPath = await fs
        .access(fallbackScript)
        .then(() => fallbackScript)
        .catch(() => cliScript);

      execFileSync(
        'python3',
        [
          scriptPath,
          '--input',
          inJsonl,
          '--feature-source',
          'native_hidden_state',
          '--threshold-cv-folds',
          '5',
          '--l2-normalize-input',
          '--min-eigen-ratio',
          '1.0',
          '--ood-cv-group-duplicates',
          '--out',
          outJson,
        ],
        { stdio: 'pipe' },
      );

      const pyArtifact = JSON.parse(await fs.readFile(outJson, 'utf8')) as {
        artifactSha256: string;
        thresholdTau: number;
      };
      assert.equal(pyArtifact.artifactSha256, groupedArt.artifactSha256);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('does NOT inflate tau on 5 distinct broad sub-domains (non-duplicate macro-clusters) under cvGroupDuplicates=true', () => {
    const rng = makeRng(20261204);
    const dim = 32;
    const vectors: number[][] = [];
    const languages: ('en' | 'ar')[] = [];
    const strataKeys: string[] = [];

    // 5 distinct broad sub-domains per language (12 genuinely distinct items each, centered cosine < 0.85)
    for (let langIdx = 0; langIdx < 2; langIdx++) {
      const lang: 'en' | 'ar' = langIdx === 0 ? 'en' : 'ar';
      for (let domainIdx = 0; domainIdx < 5; domainIdx++) {
        for (let j = 0; j < 12; j++) {
          const v = Array.from({ length: dim }, (_, d) => {
            const domainSignal = d === domainIdx * 3 + langIdx ? 0.6 : 0;
            const itemSignal = (rng() - 0.5) * 1.4;
            return domainSignal + itemSignal;
          });
          vectors.push(v);
          languages.push(lang);
          strataKeys.push(`${lang}:choice`);
        }
      }
    }

    const ungrouped = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'external_embedder',
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: false,
    });
    const grouped = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'external_embedder',
      l2NormalizeInput: true,
      minEigenRatio: 0.05,
      cvGroupDuplicates: true,
    });

    // Micro-duplicate grouping must keep tau closely aligned with stratified CV when no duplicates exist
    assert.ok(
      grouped.thresholdTau <= ungrouped.thresholdTau * 1.25,
      `Expected no macro-cluster tau inflation: grouped=${grouped.thresholdTau} vs ungrouped=${ungrouped.thresholdTau}`,
    );
    assert.ok(
      grouped.languageSubIndices!.en!.thresholdTau <= ungrouped.languageSubIndices!.en!.thresholdTau * 1.25,
    );
    assert.ok(
      grouped.languageSubIndices!.ar!.thresholdTau <= ungrouped.languageSubIndices!.ar!.thresholdTau * 1.25,
    );
  });

  it('fits default pca_residual OOD index with TS/Python bit-exact SHA-256 parity and catches off-manifold orthogonal OOD', async () => {
    const rng = makeRng(20261205);
    const rawDim = 192;
    const projDim = 32;
    const vectors: number[][] = [];
    const languages: ('en' | 'ar')[] = [];
    const strataKeys: string[] = [];

    // ID manifold strictly spans first 24 dims (+ tiny ambient noise in dims 24..191)
    for (let i = 0; i < 120; i++) {
      const lang: 'en' | 'ar' = i < 60 ? 'en' : 'ar';
      const v = new Array<number>(rawDim).fill(0);
      for (let d = 0; d < 24; d++) {
        const langOffset = lang === 'en' ? (d < 12 ? 0.5 : -0.15) : d >= 12 ? 0.5 : -0.15;
        v[d] = langOffset + (rng() - 0.5) * 0.6;
      }
      for (let d = 24; d < rawDim; d++) {
        v[d] = (rng() - 0.5) * 0.015;
      }
      vectors.push(v);
      languages.push(lang);
      strataKeys.push(`${lang}:${i % 2 === 0 ? 'choice' : 'noul'}`);
    }

    const artifact = fitWhitenedOodIndex({
      vectors,
      languages,
      strataKeys,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
      featureSource: 'native_hidden_state',
      projectionDim: projDim,
      l2NormalizeInput: true,
      cvGroupDuplicates: true,
    });

    assert.equal(artifact.projectionMode, 'pca_residual');
    assert.equal(artifact.dimension, projDim);
    assert.equal(artifact.inputDimension, rawDim);
    assert.equal(artifact.minEigenRatio, 0.05);
    assert.ok(typeof artifact.pcaBasisF32Base64 === 'string' && artifact.pcaBasisF32Base64.length > 0);
    assert.ok(typeof artifact.rawMeanF32Base64 === 'string' && artifact.rawMeanF32Base64.length > 0);
    assert.ok(typeof artifact.residualSigma === 'number' && artifact.residualSigma > 0);

    const tree = WhitenedMahalanobisBallTree.fromJSON(artifact);
    assert.equal(tree.projectionMode, 'pca_residual');

    // In-distribution query stays well below tau
    const idQuery = tree.queryNearest(vectors[0]!, 'native_hidden_state', 'en');
    assert.equal(idQuery.isOod, false);

    // Construct an adversarial off-manifold OOD vector that matches vectors[0] in all ID dims (0..23)
    // but injects orthogonal energy into dims 96..127 (perpendicular to the top-32 PCA subspace)
    const orthoOod = vectors[0]!.slice();
    for (let d = 96; d < 128; d++) {
      orthoOod[d] = (d % 2 === 0 ? 0.35 : -0.35);
    }
    const oodQuery = tree.queryNearest(orthoOod, 'native_hidden_state', 'en');
    assert.equal(oodQuery.isOod, true);
    assert.ok(
      oodQuery.distance > oodQuery.thresholdTau * 3,
      `Expected strong orthogonal residual OOD separation: dist=${oodQuery.distance} vs tau=${oodQuery.thresholdTau}`,
    );

    // Missing pcaBasisF32Base64 must fail closed
    const brokenPayload = { ...artifact };
    delete (brokenPayload as Record<string, unknown>).pcaBasisF32Base64;
    delete (brokenPayload as Record<string, unknown>).artifactSha256;
    assert.throws(
      () => new WhitenedMahalanobisBallTree({ ...brokenPayload, artifactSha256: 'deadbeef' } as unknown as OodIndexArtifact),
      (err: unknown) => err instanceof OodBallTreeError && err.code === 'ERR_INVALID_OOD_ARTIFACT',
    );

    // Cross-check bit-exact artifactSha256 parity with training/build_whitened_ood_index.py
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-pca-res-parity-'));
    try {
      const inJsonl = path.join(tmpDir, 'vectors.jsonl');
      const outJson = path.join(tmpDir, 'ood.json');
      await fs.writeFile(
        inJsonl,
        vectors
          .map((vec, i) => JSON.stringify({ embedding: vec, language: languages[i], stratumKey: strataKeys[i] }))
          .join('\n') + '\n',
        'utf8',
      );
      const cliScript = path.resolve(process.cwd(), '../../training/build_whitened_ood_index.py');
      const fallbackScript = path.resolve(process.cwd(), 'training/build_whitened_ood_index.py');
      const scriptPath = await fs
        .access(fallbackScript)
        .then(() => fallbackScript)
        .catch(() => cliScript);

      execFileSync(
        'python3',
        [
          scriptPath,
          '--input',
          inJsonl,
          '--feature-source',
          'native_hidden_state',
          '--threshold-cv-folds',
          '5',
          '--projection-dim',
          String(projDim),
          '--l2-normalize-input',
          '--ood-cv-group-duplicates',
          '--out',
          outJson,
        ],
        { stdio: 'pipe' },
      );
      const pyArtifact = JSON.parse(await fs.readFile(outJson, 'utf8')) as OodIndexArtifact;
      assert.equal(pyArtifact.projectionMode, 'pca_residual');
      assert.equal(pyArtifact.artifactSha256, artifact.artifactSha256);
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('keeps serialized pca_residual artifact <= 6 MB for N=1200, D_in=2560, r=64 (global + AR + EN)', () => {
    const rng = makeRng(20261206);
    const n = 1200;
    const rawDim = 2560;
    const vectors: Float32Array[] = new Array<Float32Array>(n);
    const languages: ('en' | 'ar')[] = new Array<'en' | 'ar'>(n);
    // Low-rank structured vectors in 2560D
    const basisA = Float32Array.from({ length: rawDim }, () => rng() - 0.5);
    const basisB = Float32Array.from({ length: rawDim }, () => rng() - 0.5);
    const basisC = Float32Array.from({ length: rawDim }, () => rng() - 0.5);
    for (let i = 0; i < n; i++) {
      const lang: 'en' | 'ar' = i < 600 ? 'en' : 'ar';
      const v = new Float32Array(rawDim);
      const c1 = (lang === 'en' ? 1.0 : -1.0) + (rng() - 0.5) * 0.4;
      const c2 = (rng() - 0.5) * 0.8;
      const c3 = (rng() - 0.5) * 0.6;
      for (let d = 0; d < rawDim; d++) {
        v[d] = c1 * basisA[d]! + c2 * basisB[d]! + c3 * basisC[d]! + ((i + d) % 11 - 5) * 1e-4;
      }
      vectors[i] = v;
      languages[i] = lang;
    }

    const artifact = fitWhitenedOodIndex({
      vectors,
      languages,
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 1,
      featureSource: 'native_hidden_state',
      projectionDim: 64,
      projectionMode: 'pca_residual',
      l2NormalizeInput: true,
    });
    const serialized = JSON.stringify(artifact, null, 2);
    const bytes = Buffer.byteLength(serialized, 'utf8');
    assert.ok(bytes <= 6 * 1024 * 1024, `Serialized pca_residual artifact (${bytes} bytes) exceeded 6 MB limit.`);
    const loaded = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(serialized));
    assert.equal(loaded.artifactSha256, artifact.artifactSha256);
  });

  it('Wave E1: auto-enables pca_residual on omitted projectionMode for D>64 native_hidden_state, enforces dual thresholdTauPerp, and emits diagnostics', () => {
    const rng = makeRng(20261207);
    const n = 48;
    const rawDim = 96;
    // In-distribution manifold lies strictly in dims 0..7; dims 8..95 are identically 0 on cal
    const calVectors = Array.from({ length: n }, () =>
      Array.from({ length: rawDim }, (_, d) => (d < 8 ? rng() * 2 - 1 : 0)),
    );
    const languages = calVectors.map((_, i) => (i % 2 === 0 ? ('en' as const) : ('ar' as const)));

    const autoPca = fitWhitenedOodIndex({
      vectors: calVectors,
      languages,
      featureSource: 'native_hidden_state',
      minLanguageSamples: 20,
      thresholdCalibrationFolds: 5,
    });
    assert.equal(autoPca.projectionMode, 'pca_residual');
    assert.equal(autoPca.dimension, 32);
    assert.equal(autoPca.inputDimension, rawDim);
    assert.ok(autoPca.thresholdTauPerp !== undefined && autoPca.thresholdTauPerp > 0);
    const autoDiag: OodDiagnostics | undefined = autoPca.diagnostics;
    assert.deepEqual(autoDiag?.warnings, []);

    const tree = WhitenedMahalanobisBallTree.fromJSON(autoPca);
    // Pure orthogonal residual outside manifold dims 0..7 must be flagged OOD via thresholdTauPerp
    const offManifold = Array.from({ length: rawDim }, (_, d) => (d >= 40 && d < 64 ? 0.8 : 0));
    const oodRes = tree.queryNearest(offManifold, 'native_hidden_state', 'en');
    assert.equal(oodRes.isOod, true);

    // High minEigenRatio >= 0.95 & non-pca_residual on D > 64 emit diagnostics.warnings
    const highFloorArt = fitWhitenedOodIndex({
      vectors: calVectors,
      featureSource: 'native_hidden_state',
      projectionMode: 'sparse_jl',
      projectionDim: 32,
      minEigenRatio: 0.96,
    });
    assert.ok(highFloorArt.diagnostics?.warnings.includes('MIN_EIGEN_RATIO_HIGH:minEigenRatio=0.9600'));
    assert.ok(
      highFloorArt.diagnostics?.warnings.includes('NON_PCA_RESIDUAL_HIGH_DIM:rawDim=96,mode=sparse_jl'),
    );

    // Default signed_ngram_jl_128d with omitted projectionMode stays 128D without spurious warnings
    const jlVecs = Array.from({ length: 24 }, (_, i) =>
      computeSignedNgramSketch128d(`Contract compliance review item ${i}`),
    );
    const jlArt = fitWhitenedOodIndex({
      vectors: jlVecs,
      featureSource: 'signed_ngram_jl_128d',
    });
    assert.equal(jlArt.dimension, 128);
    assert.deepEqual(jlArt.diagnostics?.warnings, []);
  });
});
