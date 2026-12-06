import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  createArtifactHotReloader,
  createDecisionEngine,
  DecisionValidationError,
  fitSplitConformalQuantiles,
  fitStage0PreRouter,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  isStage0BlockedQuestion,
  parseStage0PreRouterArtifact,
  PrefixCache,
  type BackendScoreRequest,
  type DecisionBackend,
} from '../src/index.ts';

function makeNormalized128d(axisA: number, axisB: number, noiseSeed: number): number[] {
  const v = new Array<number>(128).fill(0);
  v[axisA] = 1.0;
  v[axisB] = 0.25;
  v[(noiseSeed * 7) % 128] = (v[(noiseSeed * 7) % 128] ?? 0) + 0.03;
  const norm = Math.sqrt(v.reduce((acc, x) => acc + x * x, 0));
  return v.map((x) => x / norm);
}

describe('Wave 3.1 PrefixCache, ArtifactHotReloader, and Stage-0 128D Pre-Router', () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    while (tempDirs.length > 0) {
      const d = tempDirs.pop()!;
      await fs.rm(d, { recursive: true, force: true });
    }
  });

  it('enforces bounded LRU eviction, TTL expiration, and engine priorCache isolation', async () => {
    let nowMs = 1_000;
    const cache = new PrefixCache<readonly number[]>({
      maxEntries: 2,
      ttlMs: 500,
      now: () => nowMs,
    });

    cache.set('k1', [1, 2]);
    cache.set('k2', [3, 4]);
    assert.deepEqual(cache.get('k1'), [1, 2]); // k1 becomes MRU; k2 becomes LRU
    cache.set('k3', [5, 6]); // evicts k2
    assert.equal(cache.has('k2'), false);
    assert.equal(cache.has('k1'), true);
    assert.equal(cache.has('k3'), true);

    nowMs += 600; // expire all
    assert.equal(cache.get('k1'), undefined);
    assert.equal(cache.size, 0);
    const st = cache.stats();
    assert.equal(st.hits, 1);
    assert.equal(st.evictions, 1);
    assert.ok(st.expirations >= 1);

    // Wire bounded PrefixCache into DecisionEngine
    let priorCalls = 0;
    const backend: DecisionBackend = {
      modelId: 'mock-cache-model',
      async scorePass(req: BackendScoreRequest) {
        if (req.kind === 'prior') priorCalls += 1;
        const out: Record<string, number> = {};
        req.candidateTokens.forEach((t, idx) => {
          out[t] = idx === 0 ? 1.5 : -0.5;
        });
        return { tokenLogits: out, promptTokens: 12 };
      },
    };

    const engine = createDecisionEngine({
      backend,
      maxPriorCacheEntries: 1,
      usePriorDebiasing: true,
    });
    const q1 = { type: 'noul' as const, instructions: 'Check A?' };
    const q2 = { type: 'noul' as const, instructions: 'Check B?' };
    await engine.evaluate({ context: { text: 'doc 1' }, questions: { q1 } });
    await engine.evaluate({ context: { text: 'doc 2' }, questions: { q1 } });
    assert.equal(priorCalls, 1);
    await engine.evaluate({ context: { text: 'doc 3' }, questions: { q2 } });
    assert.equal(engine.getPriorCacheSize(), 1);
    assert.equal(priorCalls, 2);
    await engine.evaluate({ context: { text: 'doc 4' }, questions: { q1 } }); // q1 was evicted
    assert.equal(priorCalls, 3);
  });

  it('atomically hot-reloads SHA-256 verified artifacts and retains previous snapshot on corrupt update', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-hotreload-'));
    tempDirs.push(dir);
    const calPath = path.join(dir, 'calibrator.json');
    const confPath = path.join(dir, 'conformal.json');

    const calV1 = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: i % 4 === 0 ? [-2.0, 2.0] : [2.5, -2.5],
        labelIndex: i % 4 === 0 ? 1 : 0,
        language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
        questionType: 'noul' as const,
      })),
    );
    const confV1 = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        probabilities: i % 5 === 0 ? [0.4, 0.6] : [0.92, 0.08],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
      })),
      { alpha: 0.10, minLanguageSamples: 10 },
    );

    await fs.writeFile(calPath, JSON.stringify(calV1, null, 2), 'utf8');
    await fs.writeFile(confPath, JSON.stringify(confV1, null, 2), 'utf8');

    let reloadEvents = 0;
    let errorEvents = 0;
    const reloader = createArtifactHotReloader({
      calibrationPath: calPath,
      conformalPath: confPath,
      pollIntervalMs: 50,
      onReload: () => {
        reloadEvents += 1;
      },
      onError: () => {
        errorEvents += 1;
      },
    });

    const backend: DecisionBackend = {
      modelId: 'mock-hotreload',
      async scorePass(req) {
        return {
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 2.0 : -2.0])),
          promptTokens: 16,
        };
      },
    };
    const engine = createDecisionEngine({
      backend,
      hotReloader: reloader,
      usePriorDebiasing: false,
    });

    const r1 = await engine.evaluate({
      context: { text: 'Initial hot reload turn.' },
      questions: { q: { type: 'noul', instructions: 'Check?' } },
    });
    assert.equal(r1.receipt.calibratorSha256, calV1.artifactSha256);
    assert.equal(r1.receipt.conformalSha256, confV1.artifactSha256);
    assert.equal(reloadEvents, 1);

    // Corrupt calibrator.json -> must fail closed and retain v1 snapshot untouched
    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(calPath, JSON.stringify({ ...calV1, globalTemperature: 999.0 }), 'utf8');
    const badReload = await reloader.reloadNow();
    assert.equal(badReload.ok, false);
    assert.equal(errorEvents, 1);
    assert.equal(reloader.getSnapshot().revision, 1);

    const rAfterCorrupt = await engine.evaluate({
      context: { text: 'Turn after corrupt write.' },
      questions: { q: { type: 'noul', instructions: 'Check?' } },
    });
    assert.equal(rAfterCorrupt.receipt.calibratorSha256, calV1.artifactSha256);

    // Write valid v2 calibrator -> atomic revision 2 swap
    const calV2 = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: i % 3 === 0 ? [-1.5, 1.5] : [1.8, -1.8],
        labelIndex: i % 3 === 0 ? 1 : 0,
        language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
        questionType: 'noul' as const,
      })),
    );
    await fs.writeFile(calPath, JSON.stringify(calV2, null, 2), 'utf8');
    await engine.reloadArtifacts();
    const r2 = await engine.evaluate({
      context: { text: 'Turn after valid v2 reload.' },
      questions: { q: { type: 'noul', instructions: 'Check?' } },
    });
    assert.equal(r2.receipt.calibratorSha256, calV2.artifactSha256);
    assert.notEqual(calV2.artifactSha256, calV1.artifactSha256);
  });

  it('fits calibrated Stage-0 128D pre-router, short-circuits opt-in choice, falls through below threshold, and strictly blocks noul & guard/risk questions', async () => {
    const samples = [
      ...Array.from({ length: 12 }, (_, i) => ({
        vector: makeNormalized128d(0, 10, i),
        optionKey: 'billing',
      })),
      ...Array.from({ length: 12 }, (_, i) => ({
        vector: makeNormalized128d(1, 20, i),
        optionKey: 'support',
      })),
      ...Array.from({ length: 12 }, (_, i) => ({
        vector: makeNormalized128d(2, 30, i),
        optionKey: 'sales',
      })),
    ];

    const artifact = fitStage0PreRouter({
      questionId: 'queue_route',
      optionKeys: ['billing', 'support', 'sales'],
      samples,
      embedderModelId: 'google/embeddinggemma-2',
      minConfidence: 0.80,
    });
    const parsed = parseStage0PreRouterArtifact(JSON.parse(JSON.stringify(artifact)));
    assert.equal(parsed.artifactSha256, artifact.artifactSha256);
    assert.equal(parsed.dimension, 128);
    assert.ok(parsed.temperature > 0);

    // Strictly blocked on noul, guard, and risk questions
    assert.equal(
      isStage0BlockedQuestion('any_binary', { type: 'noul', instructions: 'Check?' }),
      true,
    );
    assert.equal(
      isStage0BlockedQuestion('prompt_injection', {
        type: 'choice',
        instructions: 'Check',
        options: { a: 'A', b: 'B' },
      }),
      true,
    );
    assert.equal(
      isStage0BlockedQuestion('op_risk', {
        type: 'choice',
        instructions: 'Risk?',
        options: { low: 'L', high: 'H' },
      }),
      true,
    );
    assert.equal(
      isStage0BlockedQuestion('queue_route', {
        type: 'choice',
        instructions: 'Route?',
        options: { billing: 'B', support: 'S', sales: 'X' },
      }),
      false,
    );

    let llmCalls = 0;
    const backend: DecisionBackend = {
      modelId: 'mock-llm-fallback',
      async scorePass(req) {
        llmCalls += 1;
        return {
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 1 ? 3.0 : -1.0])),
          promptTokens: 20,
        };
      },
    };

    // Fails closed at construction if caller tries to opt-in a guard/risk question
    assert.throws(
      () =>
        createDecisionEngine({
          backend,
          stage0PreRouter: {
            artifact,
            enabledQuestionIds: ['prompt_injection'],
          },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );

    const engine = createDecisionEngine({
      backend,
      usePriorDebiasing: false,
      stage0PreRouter: {
        artifact,
        enabledQuestionIds: ['queue_route'],
        minConfidence: 0.75,
        embedder: {
          mode: 'local_sidecar',
          modelId: 'google/embeddinggemma-2',
          async embed(text: string) {
            if (text.includes('invoice')) {
              return makeNormalized128d(0, 10, 1);
            }
            // Equal mixture -> low confidence -> forces neural LLM fallthrough
            const mixed = new Array<number>(128).fill(0);
            mixed[0] = 1 / Math.sqrt(3);
            mixed[1] = 1 / Math.sqrt(3);
            mixed[2] = 1 / Math.sqrt(3);
            return mixed;
          },
        },
      },
    });

    // 1. Confident Stage-0 hit -> resolves with 0 LLM calls
    const fastRes = await engine.evaluate({
      context: { text: 'Customer asking about invoice #991.' },
      questions: {
        queue_route: {
          type: 'choice',
          instructions: 'Route ticket',
          options: { billing: 'Billing', support: 'Support', sales: 'Sales' },
        },
      },
    });
    assert.equal(llmCalls, 0);
    assert.equal(fastRes.receipt.executionPath, 'stage0_prerouter');
    assert.equal(fastRes.answers.queue_route?.resolutionPath, 'stage0_prerouter');
    assert.equal(fastRes.answers.queue_route?.topOption, 'billing');
    assert.equal(fastRes.answers.queue_route?.stage0EmbedderMode, 'local_sidecar');
    assert.ok((fastRes.receipt.stage0MatchedQuestions?.queue_route?.confidence ?? 0) >= 0.75);

    // 2. Hybrid turn: queue_route resolves via Stage-0, noul safety guard ALWAYS goes to neural LLM
    const hybridRes = await engine.evaluate({
      context: { text: 'Customer asking about invoice #992.' },
      questions: {
        queue_route: {
          type: 'choice',
          instructions: 'Route ticket',
          options: { billing: 'Billing', support: 'Support', sales: 'Sales' },
        },
        safety_check: {
          type: 'noul',
          instructions: 'Unsafe?',
        },
      },
    });
    assert.equal(llmCalls, 1);
    assert.equal(hybridRes.receipt.executionPath, 'hybrid');
    assert.equal(hybridRes.answers.queue_route?.resolutionPath, 'stage0_prerouter');
    assert.equal(hybridRes.answers.safety_check?.resolutionPath, 'neural');

    // 3. Ambiguous Stage-0 vector -> falls through to neural LLM cleanly
    const fallthroughRes = await engine.evaluate({
      context: { text: 'General inquiry.' },
      questions: {
        queue_route: {
          type: 'choice',
          instructions: 'Route ticket',
          options: { billing: 'Billing', support: 'Support', sales: 'Sales' },
        },
      },
    });
    assert.equal(llmCalls, 2);
    assert.equal(fallthroughRes.receipt.executionPath, 'neural');
    assert.equal(fallthroughRes.answers.queue_route?.resolutionPath, 'neural');

    // 4. Rejects PRC embedder provenance fail-closed in both fitStage0PreRouter and parseStage0PreRouterArtifact
    assert.throws(
      () =>
        fitStage0PreRouter({
          questionId: 'queue_route',
          optionKeys: ['billing', 'support'],
          embedderModelId: 'Alibaba/blocked-embed',
          samples: [
            { embedding: makeNormalized128d(0, 1, 1), labelIndex: 0, language: 'en' },
            { embedding: makeNormalized128d(2, 3, 2), labelIndex: 1, language: 'en' },
          ],
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
    assert.throws(
      () =>
        parseStage0PreRouterArtifact({
          ...(JSON.parse(JSON.stringify(artifact)) as Record<string, unknown>),
          embedderModelId: 'Alibaba/blocked-embed',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );

    // 5. Enforces oodTree on Stage-0 hits when external_embedder vector is present
    const oodVectors = Array.from({ length: 24 }, (_, idx) => makeNormalized128d(0, 10, idx + 1));
    const stage0Ood = fitWhitenedOodIndex({
      vectors: oodVectors,
      languages: Array.from({ length: 24 }, (_, idx) => (idx % 2 === 0 ? 'en' : 'ar')),
      featureSource: 'external_embedder',
      minLanguageSamples: 10,
      delta: 0.05,
    });
    const engineWithOod = createDecisionEngine({
      backend,
      usePriorDebiasing: false,
      oodIndex: stage0Ood,
      stage0PreRouter: {
        artifact,
        enabledQuestionIds: ['queue_route'],
        minConfidence: 0.75,
        embedder: {
          mode: 'local_sidecar',
          modelId: 'google/embeddinggemma-2',
          async embed(text: string) {
            if (text.includes('far_ood')) {
              const far = new Array<number>(128).fill(0);
              far[0] = 0.25;
              far[88] = 8.0;
              return far;
            }
            return makeNormalized128d(0, 10, 1);
          },
        },
      },
    });
    const oodHit = await engineWithOod.evaluate({
      context: { text: 'far_ood Alien telemetry payload' },
      questions: {
        queue_route: {
          type: 'choice',
          instructions: 'Route ticket',
          options: { billing: 'Billing', support: 'Support', sales: 'Sales' },
        },
      },
    });
    assert.equal(oodHit.ood.checked, true);
    assert.equal(oodHit.ood.abstained, true);
    assert.equal(oodHit.status, 'ABSTAIN');
    assert.equal(oodHit.abstained, true);
    assert.equal(oodHit.escalationReason, 'OOD_MANIFOLD_SHIFT');
    assert.equal(oodHit.answers.queue_route?.abstained, true);
    assert.equal(oodHit.answers.queue_route?.abstentionReason, 'OOD_MANIFOLD_SHIFT');

    // 6. Wall #4: Standalone config.oodEmbedder AND Stage-0-blocked noul/guard questions with external_embedder
    //    must compute OOD embeddings without throwing ERR_OOD_FEATURE_SOURCE_MISMATCH or requesting backend hidden states
    const capturedExtractFlags: Array<boolean | undefined> = [];
    let embedCalls = 0;
    const sharedExternalEmbedder = {
      mode: 'local_sidecar' as const,
      modelId: 'google/embeddinggemma-2',
      async embed(text: string) {
        embedCalls += 1;
        if (text.includes('far_ood')) {
          const far = new Array<number>(128).fill(0);
          far[0] = 0.25;
          far[88] = 8.0;
          return far;
        }
        return makeNormalized128d(0, 10, 1);
      },
    };
    const trackingBackend: DecisionBackend = {
      modelId: 'mock-llm-no-hidden-state',
      async scorePass(req) {
        capturedExtractFlags.push(req.extractEmbedding);
        return {
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3.0 : -1.0])),
          promptTokens: 20,
        };
      },
    };

    const standaloneOodEngine = createDecisionEngine({
      backend: trackingBackend,
      usePriorDebiasing: false,
      oodIndex: stage0Ood,
      oodEmbedder: sharedExternalEmbedder,
    });
    const standaloneOodRes = await standaloneOodEngine.evaluate({
      context: { text: 'far_ood Unknown telemetry payload' },
      questions: { safety_check: { type: 'noul', instructions: 'Unsafe?' } },
    });
    assert.equal(embedCalls, 1);
    assert.equal(capturedExtractFlags.every((f) => f !== true), true);
    assert.equal(standaloneOodRes.ood.checked, true);
    assert.equal(standaloneOodRes.ood.abstained, true);
    assert.equal(standaloneOodRes.ood.featureSource, 'external_embedder');
    assert.equal(standaloneOodRes.escalationReason, 'OOD_MANIFOLD_SHIFT');

    // Stage-0-blocked noul-only turn with stage0PreRouter.embedder + external_embedder oodIndex
    const stage0BlockedOodEngine = createDecisionEngine({
      backend: trackingBackend,
      usePriorDebiasing: false,
      oodIndex: stage0Ood,
      stage0PreRouter: {
        artifact,
        enabledQuestionIds: ['queue_route'],
        embedder: sharedExternalEmbedder,
      },
    });
    const blockedInDistRes = await stage0BlockedOodEngine.evaluate({
      context: { text: 'Normal invoice #102 check' },
      questions: { safety_check: { type: 'noul', instructions: 'Unsafe?' } },
    });
    assert.equal(embedCalls, 2);
    assert.equal(blockedInDistRes.ood.checked, true);
    assert.equal(blockedInDistRes.ood.abstained, false);
    assert.equal(blockedInDistRes.status, 'DECIDED');
  });

  it('fits Stage-0 via 5-fold OOF with minTemperature>=1.0, emits Stage-0 score fields, enforces native OOD fallthrough, and hot-reloads cotCalibrator + alpha', async () => {
    const scoreSamples = [
      ...Array.from({ length: 12 }, (_, i) => ({
        vector: makeNormalized128d(0, 10, i),
        optionKey: '1',
      })),
      ...Array.from({ length: 12 }, (_, i) => ({
        vector: makeNormalized128d(1, 20, i),
        optionKey: '3',
      })),
    ];
    const scoreStage0Art = fitStage0PreRouter({
      questionId: 'severity_score',
      optionKeys: ['1', '2', '3'],
      samples: scoreSamples,
      minConfidence: 0.65,
    });
    assert.ok(scoreStage0Art.temperature >= 1.0 - 1e-12);

    let llmCalls = 0;
    const scoreEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-llm',
        async scorePass(req) {
          llmCalls += 1;
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, idx) => [t, idx === 0 ? 3.0 : -1.0])),
            embedding: makeNormalized128d(0, 10, 1),
            featureSource: 'native_hidden_state',
            promptTokens: 12,
          };
        },
      },
      usePriorDebiasing: false,
      stage0PreRouter: {
        artifact: scoreStage0Art,
        enabledQuestionIds: ['severity_score'],
        embedder: {
          mode: 'local_sidecar',
          async embed() {
            return makeNormalized128d(1, 20, 1);
          },
        },
      },
    });
    const scoreRes = await scoreEngine.evaluate({
      context: { text: 'Score Stage-0 test.' },
      questions: {
        severity_score: {
          type: 'score',
          instructions: 'Rate severity',
          levels: [1, 2, 3],
        },
      },
    });
    assert.equal(llmCalls, 0);
    assert.equal(scoreRes.answers.severity_score?.resolutionPath, 'stage0_prerouter');
    assert.equal(scoreRes.answers.severity_score?.topNumericLevel, 3);
    assert.equal(typeof scoreRes.answers.severity_score?.expectedScore, 'number');
    assert.deepEqual(scoreRes.answers.severity_score?.ordinalInterval, [3, 3]);

    // When oodIndex uses native_hidden_state and context.embedding is absent, Stage-0 alone must fall through so OOD runs
    const nativeOod = fitWhitenedOodIndex({
      vectors: Array.from({ length: 24 }, (_, idx) => makeNormalized128d(0, 10, idx + 1)),
      languages: Array.from({ length: 24 }, (_, idx) => (idx % 2 === 0 ? 'en' : 'ar')),
      featureSource: 'native_hidden_state',
      minLanguageSamples: 10,
      delta: 0.05,
    });
    const oodFallthroughEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-native-ood',
        async scorePass(req) {
          llmCalls += 1;
          const far = new Array<number>(128).fill(0);
          far[99] = 9.0;
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, idx) => [t, idx === 0 ? 3.0 : -1.0])),
            embedding: far,
            featureSource: 'native_hidden_state',
            promptTokens: 12,
          };
        },
      },
      oodIndex: nativeOod,
      usePriorDebiasing: false,
      stage0PreRouter: {
        artifact: scoreStage0Art,
        enabledQuestionIds: ['severity_score'],
        embedder: {
          mode: 'local_sidecar',
          async embed() {
            return makeNormalized128d(1, 20, 1);
          },
        },
      },
    });
    const nativeOodRes = await oodFallthroughEngine.evaluate({
      context: { text: 'Out of distribution native hidden state probe' },
      questions: {
        severity_score: {
          type: 'score',
          instructions: 'Rate severity',
          levels: [1, 2, 3],
        },
      },
    });
    assert.equal(llmCalls, 1);
    assert.equal(nativeOodRes.ood.checked, true);
    assert.equal(nativeOodRes.ood.abstained, true);

    // Hot-reload cotCalibrator & reloadArtifacts(forceReload = true) without hotReloader + conformalAlpha check
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-reload-cot-'));
    tempDirs.push(dir);
    const cotCalPath = path.join(dir, 'cot-cal.json');
    const confPath = path.join(dir, 'conformal.json');
    const makeCal = (scale: number) =>
      fitStratifiedTemperatureCalibrator(
        Array.from({ length: 24 }, (_, i) => ({
          logits: i % 4 === 0 ? [-1.0 * scale, 1.0 * scale] : [2.0 * scale, -2.0 * scale],
          labelIndex: i % 4 === 0 ? 1 : 0,
          language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
          questionType: 'noul' as const,
        })),
      );
    const cotCal1 = makeCal(1.0);
    const cotCal2 = makeCal(1.5);
    const conf10 = fitSplitConformalQuantiles(
      Array.from({ length: 24 }, () => ({ probabilities: [0.92, 0.08], labelIndex: 0, language: 'en' as const })),
      { alpha: 0.10, minLanguageSamples: 10 },
    );
    const conf20 = fitSplitConformalQuantiles(
      Array.from({ length: 24 }, () => ({ probabilities: [0.92, 0.08], labelIndex: 0, language: 'en' as const })),
      { alpha: 0.20, minLanguageSamples: 10 },
    );
    await fs.writeFile(cotCalPath, JSON.stringify(cotCal1), 'utf8');
    await fs.writeFile(confPath, JSON.stringify(conf10), 'utf8');

    const directReloadEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-reload',
        scorePass: async () => ({ tokenLogits: { Y: 2.0, N: -2.0 }, promptTokens: 8 }),
      },
      cotCalibrationPath: cotCalPath,
      conformalPath: confPath,
      conformalAlpha: 0.10,
      usePriorDebiasing: false,
    });
    await directReloadEngine.init();
    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(cotCalPath, JSON.stringify(cotCal2), 'utf8');
    await directReloadEngine.reloadArtifacts();

    // Hot-reloaded conformal with mismatched alpha fails closed
    const reloader = createArtifactHotReloader({
      cotCalibrationPath: cotCalPath,
      conformalPath: confPath,
      pollIntervalMs: 50,
    });
    const hotEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-hot-alpha',
        scorePass: async () => ({ tokenLogits: { Y: 2.0, N: -2.0 }, promptTokens: 8 }),
      },
      hotReloader: reloader,
      conformalAlpha: 0.10,
      usePriorDebiasing: false,
    });
    await hotEngine.init();
    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(confPath, JSON.stringify(conf20), 'utf8');
    await assert.rejects(
      () => hotEngine.reloadArtifacts(),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );
  });

  it('Wave 5B (5B-4): transactional HotReloader preserves prior valid state on callback/alpha error, PrefixCache isolates loraId, and Stage-0 128D respects explicit OOD embedder + softens numeric score outputs', async () => {
    // 1. PrefixCache isolates loraId across engines sharing a cache
    const sharedCache = new PrefixCache<readonly number[]>({ maxEntries: 16 });
    const cacheBackend: DecisionBackend = {
      modelId: 'shared-lora-model',
      scorePass: async (req) => ({
        tokenLogits: { Y: req.loraId === 1 ? 1.5 : 3.0, N: -3.0 },
        promptTokens: 8,
      }),
    };
    const engLora0 = createDecisionEngine({
      backend: cacheBackend,
      priorCache: sharedCache,
      loraId: 0,
      usePriorDebiasing: true,
    });
    const engLora1 = createDecisionEngine({
      backend: cacheBackend,
      priorCache: sharedCache,
      loraId: 1,
      usePriorDebiasing: true,
    });
    const cacheReq = {
      context: { text: 'Check LoRA prior cache isolation.' },
      questions: { q: { type: 'noul' as const, instructions: 'Approve?' } },
    };
    const rLora0 = await engLora0.evaluate(cacheReq);
    assert.equal(rLora0.receipt.priorCacheMisses, 1);
    assert.equal(rLora0.receipt.priorCacheHits, 0);
    const rLora1 = await engLora1.evaluate(cacheReq);
    assert.equal(rLora1.receipt.priorCacheMisses, 1);
    assert.equal(rLora1.receipt.priorCacheHits, 0);
    const rLora0Again = await engLora0.evaluate(cacheReq);
    assert.equal(rLora0Again.receipt.priorCacheHits, 1);
    assert.equal(rLora0Again.receipt.priorCacheMisses, 0);
    assert.equal(sharedCache.size, 2);

    // 2. Transactional HotReloader + non-bricking engine.evaluate() vs strict reloadArtifacts()
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-tx-hot-'));
    tempDirs.push(dir);
    const calPath = path.join(dir, 'cal.json');
    const confPath = path.join(dir, 'conformal.json');

    const cal1 = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: [2.0, -2.0],
        labelIndex: i % 6 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
    );
    const makeConf = (alpha: number) =>
      fitSplitConformalQuantiles(
        Array.from({ length: 40 }, () => ({
          probabilities: [0.95, 0.05],
          labelIndex: 0,
          language: 'en' as const,
        })),
        { alpha, minLanguageSamples: 10 },
      );
    const conf10 = makeConf(0.10);
    const conf25 = makeConf(0.25);
    await fs.writeFile(calPath, JSON.stringify(cal1), 'utf8');
    await fs.writeFile(confPath, JSON.stringify(conf10), 'utf8');

    let reloadHookCalls = 0;
    const txReloader = createArtifactHotReloader({
      calibrationPath: calPath,
      conformalPath: confPath,
      pollIntervalMs: 10_000,
      onReload: () => {
        reloadHookCalls += 1;
        if (reloadHookCalls === 2) {
          throw new Error('transient downstream reload hook failure');
        }
      },
    });
    const initReload = await txReloader.reloadNow();
    assert.equal(initReload.ok, true);
    assert.equal(initReload.snapshot.conformalQuantiles?.alpha, 0.10);
    const revBefore = initReload.revision;

    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(confPath, JSON.stringify(conf25), 'utf8');
    const failedReload = await txReloader.reloadNow();
    assert.equal(failedReload.ok, false);
    assert.equal(failedReload.changed, false);
    // Snapshot and conformal quantile were NOT committed on failure!
    assert.equal(txReloader.getSnapshot().conformalQuantiles?.alpha, 0.10);
    assert.equal(txReloader.getSnapshot().revision, revBefore);

    // Retrying reloadNow() still sees the disk diff and commits cleanly now!
    const retryReload = await txReloader.reloadNow();
    assert.equal(retryReload.ok, true);
    assert.equal(retryReload.changed, true);
    assert.equal(retryReload.snapshot.conformalQuantiles?.alpha, 0.25);

    // Engine keeps working when background file becomes incompatible with conformalAlpha
    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(confPath, JSON.stringify(conf10), 'utf8');
    const engineReloader = createArtifactHotReloader({
      calibrationPath: calPath,
      conformalPath: confPath,
      pollIntervalMs: 50,
    });
    const resilientEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-tx-engine',
        scorePass: async () => ({ tokenLogits: { Y: 3.0, N: -3.0 }, promptTokens: 8 }),
      },
      hotReloader: engineReloader,
      conformalAlpha: 0.10,
      usePriorDebiasing: false,
    });
    await resilientEngine.init();
    await new Promise((r) => setTimeout(r, 15));
    await fs.writeFile(confPath, JSON.stringify(conf25), 'utf8');
    // Strict reloadArtifacts rejects atomically without corrupting active alpha=0.10 state
    await assert.rejects(
      () => resilientEngine.reloadArtifacts(),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CONFORMAL_CONFIG',
    );
    // Normal evaluate() degrades safely using last good alpha=0.10 artifacts instead of crashing!
    const okVerdict = await resilientEngine.evaluate({
      context: { text: 'Resilient policy check during bad disk artifact.' },
      questions: { allow: { type: 'noul', instructions: 'Allow?' } },
    });
    assert.equal(okVerdict.answers.allow?.topOption, 'yes');

    // 3. Stage-0 128D does NOT override explicit 6D OOD embedder AND softens score outputs after oodGamma
    const inDistOodVecs = Array.from({ length: 20 }, (_, i) => [
      Math.cos(i * 0.1),
      Math.sin(i * 0.1),
      0.5,
      0.25,
      0.1,
      0.05,
    ]);
    const explicitOodTree = fitWhitenedOodIndex({
      vectors: inDistOodVecs,
      featureSource: 'external_embedder',
      delta: 0.1,
      softeningScaleS: 0.05,
    });
    let explicitEmbedderCalls = 0;
    let stage0EmbedderCalls = 0;
    const scoreStage0 = fitStage0PreRouter({
      questionId: 'rating',
      optionKeys: ['1', '2', '3', '4', '5'],
      samples: Array.from({ length: 40 }, (_, i) => ({
        vector: makeNormalized128d(i % 2 === 0 ? 0 : 40, 1, i),
        optionKey: i % 2 === 0 ? '5' : '1',
      })),
    });
    const stage0ScoreEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-stage0-ood',
        scorePass: async () => {
          throw new Error('Stage-0 should short-circuit score question');
        },
      },
      usePriorDebiasing: false,
      oodIndex: explicitOodTree,
      oodEmbedder: {
        mode: 'local_sidecar',
        embed: async () => {
          explicitEmbedderCalls += 1;
          // Mild OOD vector to induce moderate oodGamma > 0 without full abstention
          return [1.2, 0.8, 0.5, 0.25, 0.1, 0.05];
        },
      },
      stage0PreRouter: {
        artifact: scoreStage0,
        embedder: {
          mode: 'in_process',
          embed: async () => {
            stage0EmbedderCalls += 1;
            return makeNormalized128d(0, 1, 0);
          },
        },
        minConfidence: 0.5,
      },
    });
    const s0Verdict = await stage0ScoreEngine.evaluate({
      context: { text: 'Compute score rating via Stage-0 with explicit 6D OOD embedder.' },
      questions: {
        rating: { type: 'score', instructions: 'Rate 1..5', levels: [1, 2, 3, 4, 5] },
      },
    });
    assert.equal(stage0EmbedderCalls, 1);
    assert.equal(explicitEmbedderCalls, 1);
    assert.ok(s0Verdict.ood.gamma > 0);
    const ans = s0Verdict.answers.rating!;
    assert.equal(ans.resolutionPath, 'stage0_prerouter');
    const expectedFromProbs = Object.entries(ans.probabilities).reduce(
      (acc, [k, p]) => acc + p * Number(k),
      0,
    );
    assert.ok(Math.abs((ans.expectedScore ?? 0) - expectedFromProbs) < 1e-12);
    assert.equal(ans.topNumericLevel, Number(ans.topOption));
  });

  it('rejects prototype-polluting optionKeys in fitStage0PreRouter and parseStage0PreRouterArtifact', () => {
    const validSamples = Array.from({ length: 12 }, (_, i) => ({
      vector: makeNormalized128d(i % 2 === 0 ? 0 : 4, i % 2 === 0 ? 1 : 5, i + 1),
      optionKey: i % 2 === 0 ? 'billing' : 'support',
    }));
    const validArtifact = fitStage0PreRouter({
      questionId: 'queue_route',
      optionKeys: ['billing', 'support'],
      embedderModelId: 'google/embeddinggemma-2',
      samples: validSamples,
    });
    const rawObj = JSON.parse(JSON.stringify(validArtifact)) as Record<string, unknown>;

    for (const badKey of ['__proto__', 'constructor', 'prototype']) {
      assert.throws(
        () =>
          fitStage0PreRouter({
            questionId: 'queue_route',
            optionKeys: ['billing', badKey],
            embedderModelId: 'google/embeddinggemma-2',
            samples: validSamples,
          }),
        (err: unknown) => err instanceof DecisionValidationError,
      );
      assert.throws(
        () =>
          parseStage0PreRouterArtifact({
            ...rawObj,
            optionKeys: ['billing', badKey],
          }),
        (err: unknown) => err instanceof DecisionValidationError,
      );
    }
  });
});
