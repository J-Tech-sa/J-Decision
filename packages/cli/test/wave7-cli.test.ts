import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  computeSignedNgramSketch128d,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  verifyVerdictReceiptSha256,
} from '@j-tech-sa/decision';
import { verifyGateReceiptSha256 } from '@j-tech-sa/decision-taac';
import { runCli, startServeCommand, type CliIo } from '../src/index.ts';

function createBufferIo(): {
  readonly io: CliIo;
  readonly getStdout: () => string;
  readonly getStderr: () => string;
} {
  let out = '';
  let err = '';
  return {
    io: {
      stdout(chunk: string) {
        out += chunk;
      },
      stderr(chunk: string) {
        err += chunk;
      },
    },
    getStdout: () => out,
    getStderr: () => err,
  };
}

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanups.length > 0) {
    const fn = cleanups.pop()!;
    await fn();
  }
});

async function startMockBackendServer(): Promise<{
  readonly url: string;
  readonly getScoreCalls: () => number;
}> {
  let scoreCalls = 0;
  const srv = http.createServer((req, res) => {
    if (req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ data: [{ id: 'google/gemma-4-12b-it' }] }));
      return;
    }
    if (req.url === '/v1/decisions') {
      res.writeHead(404).end();
      return;
    }
    if (req.url === '/completion') {
      scoreCalls += 1;
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { grammar?: string };
        const isBool = body.grammar?.includes('"Y"') && body.grammar?.includes('"N"');
        const topProbs = isBool
          ? [
              { token: 'N', prob: 0.98 },
              { token: 'Y', prob: 0.02 },
            ]
          : [
              { token: 'A', prob: 0.98 },
              { token: 'B', prob: 0.02 },
            ];
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'google/gemma-4-12b-it',
            tokens_evaluated: 24,
            completion_probabilities: [{ content: topProbs[0]!.token, top_probs: topProbs }],
          }),
        );
      });
      return;
    }
    res.writeHead(404).end();
  });
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
  cleanups.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
  const port = (srv.address() as { port: number }).port;
  return { url: `http://127.0.0.1:${port}`, getScoreCalls: () => scoreCalls };
}

describe('Wave 7 CLI Hardening, Auth Floor, Calibrated Boot & Aliases (7A, 7B, 7D)', () => {
  it('7B.2 + 7B.3: enforces >=32-char API key floor, cal&&conf&&ood refusal on uncalibrated --risk-gate, and UNCALIBRATED_SINGLETON_BYPASS under --allow-uncalibrated', async () => {
    const mock = await startMockBackendServer();
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdec-w7-cli-'));
    cleanups.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    // Write only calibrator (partial calibration — missing conformal & ood!)
    const calPath = path.join(tmpDir, 'calibrator.json');
    const cal = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 30 }, (_, i) => ({
        logits: i % 2 === 0 ? [3.0, -3.0] : [-3.0, 3.0],
        labelIndex: i % 2,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
    );
    await fs.writeFile(calPath, JSON.stringify(cal), 'utf8');

    // 1. Weak <32-char --listen-api-key-env refused
    const weakEnv = 'J_DECISION_W7_WEAK_KEY';
    const prevWeak = process.env[weakEnv];
    process.env[weakEnv] = 'too-short-secret-20';
    cleanups.push(async () => {
      if (prevWeak === undefined) delete process.env[weakEnv];
      else process.env[weakEnv] = prevWeak;
    });
    await assert.rejects(
      () =>
        startServeCommand(
          ['--url', mock.url, '--listen-port', '0', '--listen-api-key-env', weakEnv],
          createBufferIo().io,
        ),
      /at least 32 characters/i,
    );

    // 2. Partial calibration (cal only, no conf/ood) with --risk-gate OR implicit --taac-rules/--guard-questions/--min-allow-confidence/--deny-threshold MUST refuse!
    for (const extraArgs of [
      ['--risk-gate'],
      ['--taac-rules', 'gcc_and_global'],
      ['--guard-questions', 'q_safety'],
      ['--min-allow-confidence', '0.85'],
      ['--deny-threshold', '0.7'],
    ]) {
      await assert.rejects(
        () =>
          startServeCommand(
            ['--url', mock.url, '--listen-port', '0', '--calibrator', calPath, ...extraArgs],
            createBufferIo().io,
          ),
        /--allow-uncalibrated/i,
        `Expected refusal for uncalibrated serve with ${extraArgs.join(' ')}`,
      );
    }

    // 3. Explicit --allow-uncalibrated starts, uses --url alias, stamps conformalApplied: false & UNCALIBRATED_SINGLETON_BYPASS, wires --guard-questions into Layer-0, and logs real requestContextSha256 + 401 JSON stderr!
    const strongEnv = 'J_DECISION_W7_STRONG_KEY';
    const saltEnv = 'J_DECISION_W7_SALT';
    const prevStrong = process.env[strongEnv];
    const prevSalt = process.env[saltEnv];
    process.env[strongEnv] = 'wave7-cli-strong-key-0123456789abcdef';
    process.env[saltEnv] = 'wave7-cli-shadow-salt-0123456789abcdef';
    cleanups.push(async () => {
      if (prevStrong === undefined) delete process.env[strongEnv];
      else process.env[strongEnv] = prevStrong;
      if (prevSalt === undefined) delete process.env[saltEnv];
      else process.env[saltEnv] = prevSalt;
    });

    const shadowPath = path.join(tmpDir, 'shadow.jsonl');
    const serveIo = createBufferIo();
    const handle = await startServeCommand(
      [
        '--url',
        mock.url,
        '--listen-port',
        '0',
        '--listen-api-key-env',
        strongEnv,
        '--risk-gate',
        '--taac-rules',
        'gcc_and_global',
        '--guard-questions',
        'custom_shield',
        '--allow-uncalibrated',
        '--shadow-log',
        shadowPath,
        '--shadow-hash-salt-env',
        saltEnv,
      ],
      serveIo.io,
    );
    cleanups.push(() => handle.close());
    assert.equal(handle.calibrated, false);

    // 3a. 401 emits structured JSON to stderr and echoes X-Request-Id
    const res401 = await fetch(`${handle.address.url}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Request-Id': 'w7-401-id' },
      body: JSON.stringify({ input: 'hi', questions: { q: { type: 'boolean', instructions: 'Ok?' } } }),
    });
    assert.equal(res401.status, 401);
    assert.equal(res401.headers.get('x-request-id'), 'w7-401-id');
    assert.ok(serveIo.getStderr().includes('"event":"auth_failed"'));
    assert.ok(serveIo.getStderr().includes('"requestId":"w7-401-id"'));

    // 3b. Uncalibrated benign allow returns UNCALIBRATED_SINGLETON_BYPASS (never CLEAR_ALLOW) & valid split receipts
    const resOk = await fetch(`${handle.address.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${process.env[strongEnv]}`,
        'X-Request-Id': 'w7-ok-id',
      },
      body: JSON.stringify({
        input: 'Benign operations ticket.',
        questions: { q: { type: 'boolean', instructions: 'Hazardous?' } },
      }),
    });
    assert.equal(resOk.status, 200);
    const okBody = (await resOk.json()) as {
      verdict: Parameters<typeof verifyVerdictReceiptSha256>[0];
      gate: Parameters<typeof verifyGateReceiptSha256>[0] & { action: string; reasonCode: string };
    };
    assert.equal(okBody.verdict.receipt.conformalApplied, false);
    assert.equal(okBody.gate.action, 'allow');
    assert.equal(okBody.gate.reasonCode, 'UNCALIBRATED_SINGLETON_BYPASS');
    assert.equal(verifyVerdictReceiptSha256(okBody.verdict), true);
    assert.equal(verifyGateReceiptSha256(okBody.gate), true);

    // 3c. --guard-questions custom_shield wired to Layer-0 compliance rule pack -> 0 LLM calls on PII + real requestContextSha256 logged!
    const beforeCalls = mock.getScoreCalls();
    const resPii = await fetch(`${handle.address.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${process.env[strongEnv]}`,
      },
      body: JSON.stringify({
        input: 'Transfer citizen ID 1000000008 outside KSA.',
        questions: {
          custom_shield: { type: 'boolean', instructions: 'Violation?' },
          route: { type: 'choice', instructions: 'Queue', options: { a: 'A', b: 'B' } },
        },
      }),
    });
    assert.equal(resPii.status, 200);
    assert.equal(mock.getScoreCalls(), beforeCalls, 'Layer-0 hard_deny on --guard-questions must make 0 LLM calls');
    const piiBody = (await resPii.json()) as {
      verdict: { receipt: { requestContextSha256: string; executionPath: string } };
      gate: { action: string };
    };
    assert.equal(piiBody.verdict.receipt.executionPath, 'layer0_deterministic');
    assert.equal(piiBody.gate.action, 'deny');

    // Shadow log contains real requestContextSha256 matching verdict
    const shadowLines = (await fs.readFile(shadowPath, 'utf8')).trim().split('\n').map((l) => JSON.parse(l));
    assert.ok(shadowLines.length >= 1);
    assert.equal(shadowLines[0].requestSha256, piiBody.verdict.receipt.requestContextSha256);

    // 3d. Server DoS ceiling: 17 questions rejected with HTTP 400 and 0 LLM calls
    const q17: Record<string, { type: 'boolean'; instructions: string }> = {};
    for (let i = 0; i < 17; i += 1) {
      q17[`q_${i}`] = { type: 'boolean', instructions: `Q${i}?` };
    }
    const resDos = await fetch(`${handle.address.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${process.env[strongEnv]}`,
      },
      body: JSON.stringify({ input: 'DoS probe', questions: q17 }),
    });
    assert.equal(resDos.status, 400);
    assert.equal(mock.getScoreCalls(), beforeCalls);
  });

  it('7D.2: supports --dataset/--input aliases, lexical signed_ngram_jl_128d fallback warning, and embedder auto-discovery', async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdec-w7-alias-'));
    cleanups.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    // Build small synthetic calibration JSONL using type: "boolean" (no vectors -> triggers signed_ngram_jl_128d fallback warning!)
    const calJsonl = path.join(tmpDir, 'cal.jsonl');
    const rows = Array.from({ length: 30 }, (_, i) =>
      JSON.stringify({
        id: `r-${i}`,
        language: i % 2 === 0 ? 'en' : 'ar',
        type: 'boolean',
        contextText: `Synthetic invoice record ${i}`,
        logits: i % 2 === 0 ? [3.2, -3.2] : [-3.2, 3.2],
        labelIndex: i % 2,
      }),
    ).join('\n');
    await fs.writeFile(calJsonl, `${rows}\n`, 'utf8');

    const calOut = path.join(tmpDir, 'cal.json');
    const confOut = path.join(tmpDir, 'conf.json');
    const oodOut = path.join(tmpDir, 'ood.json');

    // 1. calibrate accepts --dataset alias for --input AND warns on lexical signed_ngram_jl_128d fallback
    const calIo = createBufferIo();
    const calCode = await runCli(
      [
        'calibrate',
        '--dataset',
        calJsonl,
        '--out-calibrator',
        calOut,
        '--out-conformal',
        confOut,
        '--out-ood',
        oodOut,
        '--json',
      ],
      calIo.io,
    );
    assert.equal(calCode, 0);
    assert.match(calIo.getStderr(), /signed_ngram_jl_128d/);
    const calOutJson = JSON.parse(calIo.getStdout()) as { oodFeatureSource: string; warnings?: string[] };
    assert.equal(calOutJson.oodFeatureSource, 'signed_ngram_jl_128d');
    assert.ok(calOutJson.warnings?.some((w) => w.includes('signed_ngram_jl_128d')));

    // 2. eval accepts --input alias for --dataset
    const evalIo = createBufferIo();
    const evalCode = await runCli(
      ['eval', '--input', calJsonl, '--fixtures', '--calibrator', calOut, '--json'],
      evalIo.io,
    );
    assert.equal(evalCode, 0);
    const evalOutJson = JSON.parse(evalIo.getStdout()) as { overall: { sampleCount: number } };
    assert.equal(evalOutJson.overall.sampleCount, 30);

    // 3. serve auto-discovers embedder modelId when --embedder-url alias is passed without --embedder-model-id
    const mock = await startMockBackendServer();
    const embSrv = http.createServer((req, res) => {
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: [{ id: 'google/embeddinggemma-2' }] }));
        return;
      }
      if (req.url === '/embedding') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ embedding: [1, 0, 0, 0] }));
        return;
      }
      res.writeHead(404).end();
    });
    await new Promise<void>((resolve) => embSrv.listen(0, '127.0.0.1', () => resolve()));
    cleanups.push(() => new Promise<void>((resolve) => embSrv.close(() => resolve())));
    const embPort = (embSrv.address() as { port: number }).port;

    // Fit 3-artifact calibrated set so calibrated === true
    const conf = fitSplitConformalQuantiles(
      Array.from({ length: 120 }, () => ({
        probabilities: [0.85, 0.15],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.1, method: 'lac' },
    );
    const ood = fitWhitenedOodIndex({
      vectors: Array.from({ length: 25 }, (_, i) => computeSignedNgramSketch128d(`Doc ${i}`)),
      featureSource: 'signed_ngram_jl_128d',
      languages: Array.from({ length: 25 }, () => 'en' as const),
      minLanguageSamples: 10,
      thresholdCalibrationFolds: 5,
    });
    await fs.writeFile(confOut, JSON.stringify(conf), 'utf8');
    await fs.writeFile(oodOut, JSON.stringify(ood), 'utf8');

    const srvHandle = await startServeCommand(
      [
        '--url',
        mock.url,
        '--listen-port',
        '0',
        '--calibrator',
        calOut,
        '--conformal',
        confOut,
        '--ood-index',
        oodOut,
        '--embedder-url',
        `http://127.0.0.1:${embPort}`,
        '--risk-gate',
      ],
      createBufferIo().io,
    );
    cleanups.push(() => srvHandle.close());
    assert.equal(srvHandle.calibrated, true);

    // 4. Partial calibration (--conformal ONLY, missing --calibrator & --ood-index) under --allow-uncalibrated
    //    MUST still emit UNCALIBRATED_SINGLETON_BYPASS (NEVER silent CLEAR_ALLOW!)
    const partialHandle = await startServeCommand(
      [
        '--url',
        mock.url,
        '--listen-port',
        '0',
        '--conformal',
        confOut,
        '--risk-gate',
        '--allow-uncalibrated',
      ],
      createBufferIo().io,
    );
    cleanups.push(() => partialHandle.close());
    assert.equal(partialHandle.calibrated, false);
    const partialRes = await fetch(`${partialHandle.address.url}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input: 'Benign query under partial calibration.',
        questions: { q: { type: 'boolean', instructions: 'Hazardous?' } },
      }),
    });
    assert.equal(partialRes.status, 200);
    const partialBody = (await partialRes.json()) as {
      gate: { action: string; reasonCode: string };
    };
    assert.equal(partialBody.gate.action, 'allow');
    assert.equal(partialBody.gate.reasonCode, 'UNCALIBRATED_SINGLETON_BYPASS');
  });
});
