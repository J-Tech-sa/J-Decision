import assert from 'node:assert/strict';
import http from 'node:http';
import { afterEach, describe, it } from 'node:test';
import {
  createDecisionEngine,
  type BackendScoreRequest,
  type BackendScoreResult,
  type DecisionBackend,
} from '@j-tech-sa/decision';
import {
  CircuitBreakerOpenError,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  MissingTokenProbsError,
  createSystemOneServer,
  createVllmBackend,
  parseRetryAfterHeaderMs,
} from '../src/index.ts';

const serversToClose: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (serversToClose.length > 0) {
    const fn = serversToClose.pop();
    if (fn !== undefined) {
      await fn();
    }
  }
});

async function startRawHttpServer(
  handler: http.RequestListener,
): Promise<{ readonly url: string; readonly port: number }> {
  const srv = http.createServer(handler);
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  serversToClose.push(
    () =>
      new Promise<void>((resolve) => {
        srv.closeAllConnections?.();
        srv.close(() => resolve());
      }),
  );
  const port = (srv.address() as { port: number }).port;
  return { url: `http://127.0.0.1:${port}`, port };
}

describe('Wave 8B: Prometheus /metrics, W3C traceparent, /ready, Circuit Breaker, Slow-Trickle Deadline & vLLM /tokenize AbortSignal', () => {
  it('exposes Prometheus /metrics (histograms, RiskGate, OOD drift, 401/503/MissingTokenProbs, hot-reload) and propagates W3C traceparent/tracestate end-to-end', async () => {
    const seenTraceparents: string[] = [];
    const seenTracestates: string[] = [];

    const upstream = await startRawHttpServer((req, res) => {
      if (typeof req.headers.traceparent === 'string') {
        seenTraceparents.push(req.headers.traceparent);
      }
      if (typeof req.headers.tracestate === 'string') {
        seenTracestates.push(req.headers.tracestate);
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
    });
    const upstreamClient = new LlamaUdsHttpClient({ baseUrl: upstream.url });
    serversToClose.push(() => upstreamClient.close());

    let failMissingProbs = false;
    const backend: DecisionBackend = {
      async scorePass(req: BackendScoreRequest): Promise<BackendScoreResult> {
        await upstreamClient.getJson('/probe-trace');
        if (failMissingProbs) {
          throw new MissingTokenProbsError('q1', 'missing probs');
        }
        const tokenLogits: Record<string, number> = {};
        req.candidateTokens.forEach((sym, i) => {
          tokenLogits[sym] = i === 0 ? -0.05 : -3.2;
        });
        return { tokenLogits, promptTokens: 10, latencyMs: 1 };
      },
      async close(): Promise<void> {},
    };

    const engine = createDecisionEngine({ backend, modelId: 'test-model', usePriorDebiasing: false });
    await engine.init();

    const server = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      apiKey: 'metrics-test-api-key-0123456789abcdef',
      evaluateGate: () => ({ action: 'allow', reasonCode: 'CLEAR_ALLOW' }),
      getOodDriftSnapshot: () => ({
        sampleCount: 12,
        abstentionRate: 0.083333,
        p95DistanceRatio: 0.72,
        status: 'ok',
      }),
      getHotReloaderStats: () => ({ revision: 3, errorCount: 1 }),
      checkReady: () => ({
        ready: true,
        calibrated: true,
        artifactRevision: 3,
        artifactSha256s: { calibrator: 'a'.repeat(64) },
      }),
    });
    const addr = await server.start();
    serversToClose.push(() => server.close());

    // 1. Trigger a 401 auth failure
    const r401 = await fetch(`${addr.url}/v1/models`);
    assert.equal(r401.status, 401);

    // 2. Successful /v1/systemone with W3C traceparent + tracestate
    const tp = '00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01';
    const ts = 'vendor=jtech';
    const rOk = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer metrics-test-api-key-0123456789abcdef',
        traceparent: tp,
        tracestate: ts,
      },
      body: JSON.stringify({
        input: 'Evaluate transaction.',
        questions: { q1: { type: 'noul', instructions: 'Safe?' } },
      }),
    });
    assert.equal(rOk.status, 200);
    assert.equal(rOk.headers.get('traceparent'), tp);
    assert.equal(rOk.headers.get('tracestate'), ts);
    assert.ok(seenTraceparents.includes(tp), 'traceparent must propagate end-to-end into upstream HTTP client');
    assert.ok(seenTracestates.includes(ts), 'tracestate must propagate end-to-end into upstream HTTP client');

    // 3. Trigger MissingTokenProbsError
    failMissingProbs = true;
    const rMiss = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer metrics-test-api-key-0123456789abcdef',
      },
      body: JSON.stringify({
        input: 'Evaluate transaction 2.',
        questions: { q1: { type: 'noul', instructions: 'Safe?' } },
      }),
    });
    assert.ok(rMiss.status >= 400);

    // 4. Verify upgraded GET /ready payload
    const readyRes = await fetch(`${addr.url}/ready`);
    assert.equal(readyRes.status, 200);
    const readyJson = (await readyRes.json()) as {
      ready: boolean;
      calibrated: boolean;
      artifactRevision: number;
      artifactSha256s: Record<string, string>;
    };
    assert.equal(readyJson.ready, true);
    assert.equal(readyJson.calibrated, true);
    assert.equal(readyJson.artifactRevision, 3);
    assert.equal(readyJson.artifactSha256s.calibrator, 'a'.repeat(64));

    // 5. Main listener GET /metrics requires authentication when API key is configured
    const unauthMetrics = await fetch(`${addr.url}/metrics`);
    assert.equal(unauthMetrics.status, 401);
    assert.equal(
      (JSON.parse(await unauthMetrics.text()) as { error: { code: string } }).error.code,
      'ERR_UNAUTHORIZED',
    );

    // 6. Scrape GET /metrics with valid Bearer token in standard Prometheus text format
    const mRes = await fetch(`${addr.url}/metrics`, {
      headers: { Authorization: 'Bearer metrics-test-api-key-0123456789abcdef' },
    });
    assert.equal(mRes.status, 200);
    assert.match(mRes.headers.get('content-type') ?? '', /text\/plain; version=0\.0\.4/);
    const text = await mRes.text();
    assert.ok(text.includes('j_decision_http_request_duration_seconds_bucket{route="/v1/systemone"'));
    assert.ok(text.includes('j_decision_in_flight_requests 0'));
    assert.ok(text.includes('j_decision_risk_gate_decisions_total{action="allow",reason_code="CLEAR_ALLOW"} 1'));
    assert.ok(text.includes('j_decision_auth_failures_total 2'));
    assert.ok(text.includes('j_decision_missing_token_probs_total 1'));
    assert.ok(text.includes('j_decision_ood_drift_samples 12'));
    assert.ok(text.includes('j_decision_ood_drift_status{status="ok"} 1'));
    assert.ok(text.includes('j_decision_hot_reload_revision 3'));
    assert.ok(text.includes('j_decision_hot_reload_errors_total 1'));

    // 7. DNS-rebinding Host header protection -> HTTP 403 ERR_DNS_REBINDING_HOST_FORBIDDEN
    const targetUrl = new URL(addr.url);
    const rebindRes = await new Promise<{ status: number; body: string }>((resolve, reject) => {
      const req = http.request(
        {
          hostname: targetUrl.hostname,
          port: Number(targetUrl.port),
          path: '/health',
          method: 'GET',
          headers: { Host: 'evil.example.com' },
        },
        (res) => {
          const chunks: Buffer[] = [];
          res.on('data', (c: Buffer) => chunks.push(c));
          res.on('end', () =>
            resolve({ status: res.statusCode ?? 0, body: Buffer.concat(chunks).toString('utf8') }),
          );
        },
      );
      req.on('error', reject);
      req.end();
    });
    assert.equal(rebindRes.status, 403);
    assert.equal(
      (JSON.parse(rebindRes.body) as { error: { code: string } }).error.code,
      'ERR_DNS_REBINDING_HOST_FORBIDDEN',
    );
  });

  it('trips per-upstream circuit breaker on repeated 5xx, recovers via half-open probe, and honors Retry-After on 503', async () => {
    assert.equal(parseRetryAfterHeaderMs('2'), 2000);
    assert.equal(parseRetryAfterHeaderMs('0.05'), 50);

    let mode: '503_retry_after' | '500' | '400' | '200' = '503_retry_after';
    let callCount = 0;
    const srv = await startRawHttpServer((_req, res) => {
      callCount += 1;
      if (mode === '503_retry_after') {
        if (callCount === 1) {
          res.writeHead(503, { 'Retry-After': '0.06', 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'overloaded' }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return;
      }
      if (mode === '500') {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'boom' }));
        return;
      }
      if (mode === '400') {
        res.writeHead(400, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'bad request' }));
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ ok: true }));
    });

    const client = new LlamaUdsHttpClient({
      baseUrl: srv.url,
      retryOn503: { maxRetries: 2, baseDelayMs: 5, maxDelayMs: 250, jitter: true },
      circuitBreaker: { failureThreshold: 2, resetTimeoutMs: 80 },
    });
    serversToClose.push(() => client.close());

    // Retry-After honoring (0.06s = 60ms)
    const t0 = Date.now();
    const res1 = await client.getJson<{ ok: boolean }>('/test');
    const elapsed = Date.now() - t0;
    assert.equal(res1.ok, true);
    assert.equal(callCount, 2);
    assert.ok(elapsed >= 45, `Expected Retry-After >= 45ms wait, got ${elapsed}ms`);

    // 4xx does NOT trip circuit breaker
    mode = '400';
    for (let i = 0; i < 3; i += 1) {
      await assert.rejects(() => client.getJson('/bad'), LlamaServerHttpError);
    }
    assert.equal(client.getCircuitState(), 'closed');

    // Two 500s trip the circuit breaker open -> 3rd call fails fast with CircuitBreakerOpenError (0 upstream hits)
    mode = '500';
    await assert.rejects(() => client.getJson('/err1'), LlamaServerHttpError);
    await assert.rejects(() => client.getJson('/err2'), LlamaServerHttpError);
    assert.equal(client.getCircuitState(), 'open');
    const callsBeforeFastFail = callCount;
    await assert.rejects(() => client.getJson('/fast-fail'), CircuitBreakerOpenError);
    assert.equal(callCount, callsBeforeFastFail);

    // After resetTimeoutMs, half-open probe succeeds and closes circuit
    await new Promise((r) => setTimeout(r, 100));
    assert.equal(client.getCircuitState(), 'half_open');
    mode = '200';
    const recovered = await client.getJson<{ ok: boolean }>('/recover');
    assert.equal(recovered.ok, true);
    assert.equal(client.getCircuitState(), 'closed');
  });

  it('enforces total wall-clock request deadline defeating slow-trickle responses', async () => {
    const timers: Array<ReturnType<typeof setInterval>> = [];
    const trickleSrv = await startRawHttpServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.write('{');
      const iv = setInterval(() => {
        if (!res.destroyed && !res.writableEnded) {
          res.write(' ');
        }
      }, 20);
      timers.push(iv);
      res.on('close', () => clearInterval(iv));
    });

    const client = new LlamaUdsHttpClient({
      baseUrl: trickleSrv.url,
      defaultTimeoutMs: 120,
      retryOn503: { maxRetries: 0 },
    });
    serversToClose.push(async () => {
      for (const iv of timers) clearInterval(iv);
      await client.close();
    });

    const t0 = Date.now();
    await assert.rejects(
      () => client.getJson('/slow-trickle', 120),
      (err: unknown) =>
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        (err as { code?: unknown }).code === 'ERR_REQUEST_TIMEOUT',
    );
    const elapsed = Date.now() - t0;
    assert.ok(elapsed < 600, `Slow-trickle should abort near 120ms deadline, took ${elapsed}ms`);
  });

  it('propagates request.signal into vLLM /tokenize and aborts hung tokenize immediately', async () => {
    let tokenizeSawRequest = false;
    const hungVllm = await startRawHttpServer((req, _res) => {
      if (req.url === '/tokenize') {
        tokenizeSawRequest = true;
        // Intentionally never respond to simulate hung /tokenize
      }
    });

    const vllm = createVllmBackend({
      baseUrl: hungVllm.url,
      modelId: 'google/gemma-4-12b-it',
      timeoutMs: 10_000,
    });
    serversToClose.push(() => vllm.close());

    const ac = new AbortController();
    setTimeout(() => ac.abort(new Error('client cancelled')), 50);
    const t0 = Date.now();
    await assert.rejects(
      () =>
        vllm.scorePass({
          prompt: 'Test [',
          gbnfGrammar: 'root ::= "Y" | "N"',
          candidateTokens: ['Y', 'N'],
          questionId: 'q1',
          signal: ac.signal,
        }),
      (err: unknown) =>
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        (err as { code?: unknown }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.equal(tokenizeSawRequest, true);
    assert.ok(Date.now() - t0 < 1_000, 'Aborted /tokenize should reject immediately');
  });

  it('isolates concurrent caller AbortSignals on shared vLLM /tokenize checks so cancelling caller A never poisons caller B', async () => {
    const delayedVllm = await startRawHttpServer((req, res) => {
      let body = '';
      req.on('data', (c) => {
        body += c;
      });
      req.on('end', () => {
        if (req.url === '/tokenize') {
          const parsed = JSON.parse(body) as { prompt?: string };
          const prompt = parsed.prompt ?? '';
          const tokens =
            prompt === '['
              ? [10]
              : prompt === 'Y'
                ? [21]
                : prompt === 'N'
                  ? [22]
                  : prompt === '[Y'
                    ? [10, 21]
                    : prompt === '[N'
                      ? [10, 22]
                      : [99];
          setTimeout(() => {
            if (!res.destroyed && !res.writableEnded) {
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ tokens }));
            }
          }, 80);
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            choices: [
              {
                text: 'Y',
                logprobs: {
                  top_logprobs: [{ Y: -0.05, N: -3.0 }],
                },
              },
            ],
            usage: { prompt_tokens: 10, completion_tokens: 1 },
          }),
        );
      });
    });

    const vllm = createVllmBackend({
      baseUrl: delayedVllm.url,
      modelId: 'google/gemma-4-12b-it',
      timeoutMs: 10_000,
    });
    serversToClose.push(() => vllm.close());

    const acA = new AbortController();
    const acB = new AbortController();
    setTimeout(() => acA.abort(new Error('caller A cancelled')), 20);

    const reqA = vllm.scorePass({
      prompt: 'Test A [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'q_a',
      signal: acA.signal,
    });
    const reqB = vllm.scorePass({
      prompt: 'Test B [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'q_b',
      signal: acB.signal,
    });

    const [resA, resB] = await Promise.allSettled([reqA, reqB]);
    assert.equal(resA.status, 'rejected', 'Caller A must reject when its signal aborts');
    assert.equal((resA.reason as { code?: unknown })?.code, 'ERR_REQUEST_ABORTED');
    assert.equal(resB.status, 'fulfilled', 'Caller B must NOT be poisoned by Caller A aborting shared /tokenize');
    assert.equal(resB.value.tokenLogits.Y, -0.05);
  });

  it('enforces server requestTimeoutMs wall-clock deadline against hung engine execution and returns HTTP 504 with bilingual error', async () => {
    let sawSignalAbort = false;
    const hungBackend: DecisionBackend = {
      scorePass: (req: BackendScoreRequest): Promise<BackendScoreResult> =>
        new Promise((_resolve, reject) => {
          req.signal?.addEventListener(
            'abort',
            () => {
              sawSignalAbort = true;
              const err = new Error('aborted') as Error & { code: string };
              err.code = 'ERR_REQUEST_ABORTED';
              reject(err);
            },
            { once: true },
          );
        }),
    };
    const engine = createDecisionEngine({
      backend: hungBackend,
      modelId: 'hung-model',
      usePriorDebiasing: false,
    });
    await engine.init();

    const srv = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      requestTimeoutMs: 120,
    });
    const addr = await srv.start();
    serversToClose.push(() => srv.close());

    const t0 = Date.now();
    const res = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept-Language': 'ar',
      },
      body: JSON.stringify({
        context: { text: 'Test server wall-clock timeout' },
        questions: { q1: { type: 'noul', instructions: 'Approve?' } },
      }),
    });
    const elapsed = Date.now() - t0;
    assert.equal(res.status, 504);
    assert.equal(res.headers.get('retry-after'), '1');
    const body = (await res.json()) as {
      error: { code: string; message: string; messageAr?: string };
    };
    assert.equal(body.error.code, 'ERR_REQUEST_TIMEOUT');
    assert.match(body.error.messageAr ?? '', /مهلة/);
    assert.equal(sawSignalAbort, true, 'Server timeout must abort downstream AbortSignal');
    assert.ok(elapsed < 1_000, `Expected 504 near 120ms deadline, got ${elapsed}ms`);
  });
});
