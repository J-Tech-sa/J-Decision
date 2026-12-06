import assert from 'node:assert/strict';
import http from 'node:http';
import { afterEach, describe, it } from 'node:test';
import {
  createDecisionEngine,
  DecisionValidationError,
  fitSplitConformalQuantiles,
  verifyVerdictReceiptSha256,
  type BackendScoreRequest,
  type BackendScoreResult,
  type DecisionBackend,
} from '@j-tech/decision';
import {
  createLocalEmbedderClient,
  createSystemOneClient,
  createSystemOneServer,
  createVllmBackend,
  discoverEmbedderModelId,
  MIN_SYSTEMONE_API_KEY_LENGTH,
} from '../src/index.ts';

const closers: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (closers.length > 0) {
    const fn = closers.pop()!;
    await fn();
  }
});

describe('Wave 7 Llama-CPP Server, Drain, Embedder Discovery & vLLM Logprobs (7B, 7D)', () => {
  it('7B.1 + 7B.2: enforces >=32-char API key floor, echoes/generates X-Request-Id, verifies wire receiptSha256 (with Infinity), and drains in-flight requests on close()', async () => {
    let slowRelease: (() => void) | undefined;
    let inBackendStarted: (() => void) | undefined;
    const backendStartedPromise = new Promise<void>((resolve) => {
      inBackendStarted = resolve;
    });

    const slowBackend: DecisionBackend = {
      modelId: 'google/gemma-4-12b-it',
      async scorePass(req: BackendScoreRequest): Promise<BackendScoreResult> {
        if (req.prompt.includes('SLOW_DRAIN_CASE')) {
          inBackendStarted?.();
          await new Promise<void>((resolve) => {
            slowRelease = resolve;
          });
        }
        const tokenLogits: Record<string, number> = {};
        req.candidateTokens.forEach((tok, idx) => {
          tokenLogits[tok] = idx === 0 ? 4.0 : -4.0;
        });
        return {
          tokenLogits,
          modelId: 'google/gemma-4-12b-it',
          promptTokens: 20,
          latencyMs: 3.0,
        };
      },
    };

    // Tiny conformal artifact produces Infinity quantile to verify wire round-trip receiptSha256!
    const tinyConformal = fitSplitConformalQuantiles(
      Array.from({ length: 5 }, () => ({
        probabilities: [0.95, 0.05],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.05, method: 'lac' },
    );

    const engine = createDecisionEngine({
      backend: slowBackend,
      modelId: 'google/gemma-4-12b-it',
      conformalQuantiles: tinyConformal,
    });
    await engine.init();

    // 1. Weak API key (< 32 chars) rejected at startup
    assert.throws(
      () =>
        createSystemOneServer({
          engine,
          host: '127.0.0.1',
          port: 0,
          apiKey: 'short-weak-key-16',
        }),
      (err: unknown) => err instanceof Error && err.message.includes(String(MIN_SYSTEMONE_API_KEY_LENGTH)),
    );

    const strongKey = 'wave7-strong-api-key-0123456789abcdef';
    const authFailures: Array<{ requestId: string; path: string }> = [];
    const completedEvents: Array<{ requestId: string; statusCode: number; path: string }> = [];

    const srv = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      apiKey: strongKey,
      shutdownPrestopMs: 80,
      shutdownDrainMs: 5_000,
      onAuthFailure: (ev) => authFailures.push({ requestId: ev.requestId, path: ev.path }),
      onRequestComplete: (ev) =>
        completedEvents.push({ requestId: ev.requestId, statusCode: ev.statusCode, path: ev.path }),
    });
    const addr = await srv.start();
    let closed = false;
    closers.push(async () => {
      if (!closed) {
        closed = true;
        await srv.close();
      }
    });

    // 2. 401 echoes X-Request-Id and fires onAuthFailure
    const unauthRes = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-Request-Id': 'req-unauth-401',
      },
      body: JSON.stringify({ input: 'hi', questions: { q: { type: 'boolean', instructions: 'Ok?' } } }),
    });
    assert.equal(unauthRes.status, 401);
    assert.equal(unauthRes.headers.get('x-request-id'), 'req-unauth-401');
    assert.equal(authFailures.length, 1);
    assert.equal(authFailures[0]?.requestId, 'req-unauth-401');

    // 3. Auto-generates X-Request-Id when omitted on 400
    const badRes = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${strongKey}`,
      },
      body: JSON.stringify({ input: '', questions: {} }),
    });
    assert.equal(badRes.status, 400);
    const genReqId = badRes.headers.get('x-request-id');
    assert.ok(typeof genReqId === 'string' && genReqId.length >= 16);

    // 4. Wire round-trip via createSystemOneClient preserves valid receiptSha256 even with Infinity quantile
    const client = createSystemOneClient({ baseUrl: addr.url!, apiKey: strongKey });
    closers.push(() => client.close());
    const wireResp = await client.evaluate({
      context: 'Verify canonical receipt hash across wire JSON.',
      questions: { approve: { type: 'boolean', instructions: 'Approve?' } },
    });
    assert.equal(verifyVerdictReceiptSha256(wireResp.verdict), true);
    assert.ok(wireResp.verdict.receipt.actorId?.startsWith('key:'));

    // 4b. Server-layer DoS ceiling enforces client-requested selective CoT escalation before touching backend
    const q16Choice: Record<string, { type: 'choice'; instructions: string; options: Record<string, string> }> = {};
    for (let i = 0; i < 16; i += 1) {
      q16Choice[`q_${i}`] = {
        type: 'choice',
        instructions: `Pick ${i}`,
        options: { a: 'A', b: 'B', c: 'C', d: 'D' },
      };
    }
    const cotDosRes = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${strongKey}`,
      },
      body: JSON.stringify({
        input: 'Client CoT DoS amplification probe',
        questions: q16Choice,
        highAssurance: { enabled: true, choiceRotations: 4 },
        cotPolicy: { mode: 'selective', cotTrigger: 'confidence_threshold', cotConfidenceThreshold: 0.99 },
      }),
    });
    assert.equal(cotDosRes.status, 400);

    // 5. Graceful drain: start slow request, initiate close(), verify /ready returns 503 draining during prestop while slow request finishes 200
    const inFlightPromise = fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${strongKey}`,
        'X-Request-Id': 'req-drain-200',
      },
      body: JSON.stringify({
        input: 'SLOW_DRAIN_CASE must complete before shutdown.',
        questions: { q: { type: 'boolean', instructions: 'Ok?' } },
      }),
    });

    await backendStartedPromise;
    const closePromise = srv.close();
    closed = true;

    // During shutdownPrestopMs (80ms), /ready MUST immediately return 503 with status="draining" and X-Request-Id
    const readyDuringDrain = await fetch(`${addr.url}/ready`, {
      headers: { 'X-Request-Id': 'req-ready-drain' },
    });
    assert.equal(readyDuringDrain.status, 503);
    assert.equal(readyDuringDrain.headers.get('x-request-id'), 'req-ready-drain');
    const readyBody = (await readyDuringDrain.json()) as { status: string };
    assert.equal(readyBody.status, 'draining');

    // Wait past shutdownPrestopMs so server enters drain phase (srv.close() called, waiting on inFlightRequests === 0)
    await new Promise((r) => setTimeout(r, 110));
    // Release the slow backend handler
    slowRelease?.();

    const slowRes = await inFlightPromise;
    assert.equal(slowRes.status, 200);
    assert.equal(slowRes.headers.get('x-request-id'), 'req-drain-200');
    await closePromise;
    assert.ok(completedEvents.some((ev) => ev.requestId === 'req-drain-200' && ev.statusCode === 200));
    assert.ok(completedEvents.some((ev) => ev.requestId === 'req-ready-drain' && ev.statusCode === 503));
  });

  it('7D.2: auto-discovers embedder modelId from /v1/models and /api/tags while rejecting PRC models fail-closed', async () => {
    let mode: 'v1_models' | 'api_tags' | 'prc' = 'v1_models';
    const srv = http.createServer((req, res) => {
      if (req.url === '/v1/models') {
        if (mode === 'v1_models') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ data: [{ id: 'google/embeddinggemma-2' }] }));
          return;
        }
        if (mode === 'prc') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ data: [{ id: ['BA', 'AI/bg', 'e-m3'].join('') }] }));
          return;
        }
        res.writeHead(404).end();
        return;
      }
      if (req.url === '/api/tags' && mode === 'api_tags') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ models: [{ name: 'nomic-embed-text:latest' }] }));
        return;
      }
      if (req.url === '/v1/embeddings') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: [{ embedding: [3, 4] }] }));
        return;
      }
      res.writeHead(404).end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;
    const baseUrl = `http://127.0.0.1:${port}`;

    // 1. /v1/models auto-discovery
    const disc1 = await discoverEmbedderModelId({ baseUrl });
    assert.equal(disc1.modelId, 'google/embeddinggemma-2');
    assert.equal(disc1.source, 'v1_models');

    // 2. Lazy autoDiscoverModelId on createLocalEmbedderClient via /api/tags
    mode = 'api_tags';
    const lazyClient = createLocalEmbedderClient({
      baseUrl,
      autoDiscoverModelId: true,
    });
    closers.push(() => lazyClient.close());
    const vec = await lazyClient.embed('Hello embedder');
    assert.equal(lazyClient.modelId, 'nomic-embed-text:latest');
    assert.equal(vec.length, 2);

    // 3. PRC embedder discovered via /v1/models fails closed
    mode = 'prc';
    await assert.rejects(
      () => discoverEmbedderModelId({ baseUrl }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
  });

  it('7D.3: keeps vLLM requestedLogprobs at 20 by default and shrinks only when logprobTokenIdsVerified is true', async () => {
    const seenLogprobs: number[] = [];
    const srv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prompt?: string;
          logprobs?: number;
        };
        if (req.url === '/tokenize') {
          const p = body.prompt ?? '';
          const map: Record<string, number[]> = { '[': [10], Y: [20], N: [21], '[Y': [10, 20], '[N': [10, 21] };
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens: map[p] ?? [99] }));
          return;
        }
        if (req.url === '/v1/completions') {
          seenLogprobs.push(body.logprobs ?? -1);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'mistralai/Mistral-7B-Instruct-v0.3',
              choices: [{ logprobs: { top_logprobs: [{ Y: -0.1, N: -2.2 }] } }],
            }),
          );
          return;
        }
        res.writeHead(404).end();
      });
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    // Default (logprobTokenIdsVerified omitted -> false): MUST request logprobs=20
    const defaultVllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'mistralai/Mistral-7B-Instruct-v0.3',
    });
    closers.push(() => defaultVllm.close());
    await defaultVllm.scorePass({
      prompt: 'Check [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'q_default',
    });
    assert.equal(seenLogprobs.at(-1), 20);

    // Explicit logprobTokenIdsVerified: true permits compact logprobs=5
    const verifiedVllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'mistralai/Mistral-7B-Instruct-v0.3',
      logprobTokenIdsVerified: true,
    });
    closers.push(() => verifiedVllm.close());
    await verifiedVllm.scorePass({
      prompt: 'Check [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'q_verified',
    });
    assert.equal(seenLogprobs.at(-1), 5);
  });
});
