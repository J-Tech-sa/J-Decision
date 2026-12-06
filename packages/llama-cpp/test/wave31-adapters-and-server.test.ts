import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { getEventListeners } from 'node:events';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { promisify } from 'node:util';
import {
  compileQuestionPrompt,
  createDecisionEngine,
  DecisionValidationError,
  fitSplitConformalQuantiles,
  OodBallTreeError,
  type DecisionBackend,
} from '@j-tech-sa/decision';

const execFileAsync = promisify(execFile);
import {
  createLocalEmbedderClient,
  createOllamaBackend,
  createSystemOneClient,
  createSystemOneServer,
  createVllmBackend,
  LlamaServerHttpError,
  MissingTokenProbsError,
  SystemOneHttpError,
  WanEgressForbiddenError,
} from '../src/index.ts';

async function readJsonBody(req: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  for await (const chunk of req) {
    chunks.push(typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk);
  }
  return JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
}

describe('Wave 3.1 vLLM, Ollama, Local Embedder, & /v1/systemone Server', () => {
  const closers: Array<() => Promise<void>> = [];
  const tempDirs: string[] = [];

  afterEach(async () => {
    while (closers.length > 0) {
      await closers.pop()!();
    }
    while (tempDirs.length > 0) {
      await fs.rm(tempDirs.pop()!, { recursive: true, force: true });
    }
  });

  it('supports vLLM /v1/completions logprobs without structured_outputs, two-pass radixBase <= 16, and WAN guard', async () => {
    assert.throws(
      () => createVllmBackend({ baseUrl: 'https://api.example.com', modelId: 'google/gemma-4-E4B-it' }),
      WanEgressForbiddenError,
    );

    const seenPayloads: Array<Record<string, unknown>> = [];
    const srv = http.createServer(async (req, res) => {
      if (req.method === 'POST' && req.url === '/v1/completions') {
        const body = await readJsonBody(req);
        seenPayloads.push(body);
        const prompt = String(body.prompt ?? '');
        if (prompt === 'x') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ model: body.model, choices: [{ logprobs: { top_logprobs: [{ A: -0.1 }] } }] }));
          return;
        }
        let candidateList: string[];
        if (prompt.includes('[Y]')) {
          candidateList = ['Y', 'N'];
        } else if (prompt.endsWith('Answer: [A')) {
          candidateList = 'ABCDEFGHIJKLMNOP'.split('');
        } else if (prompt.endsWith('Answer: [B')) {
          candidateList = 'ABCDEFGH'.split('');
        } else {
          candidateList = ['A', 'B'];
        }
        const topMap: Record<string, number> = {};
        candidateList.forEach((tok, idx) => {
          topMap[tok] = idx === 1 ? -0.15 : -2.2 - idx * 0.1;
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 34 },
            choices: [{ logprobs: { top_logprobs: [topMap] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/gemma-4-E4B-it',
      maxLogprobs: 20,
    });
    closers.push(() => vllm.close());
    assert.equal(vllm.recommendedRadixBase, 16);
    assert.equal(vllm.provenanceStatus, 'PROVENANCE_TRUSTED');
    assert.equal(vllm.resolvedLicense, 'Apache-2.0');
    assert.equal(vllm.provenanceAttestation, 'string_only_allowlist');

    // K=24 with radixBase=16 triggers two-pass (< 20 tokens per pass!)
    const options24: Record<string, string> = {};
    for (let i = 0; i < 24; i++) {
      options24[`cat_${i}`] = `Category ${i}`;
    }
    const engine = createDecisionEngine({
      backend: vllm,
      radixBase: vllm.recommendedRadixBase,
      usePriorDebiasing: false,
    });
    const res = await engine.evaluate({
      context: { text: 'Route enterprise ticket.' },
      questions: {
        cat: { type: 'choice', instructions: 'Pick category', options: options24 },
      },
    });
    assert.equal(res.status, 'DECIDED');
    // bucket 1 (B) had idx=1 (-0.15), slot 1 in bucket 1 (cat_17) had idx=1 (-0.15)
    assert.equal(res.answers.cat?.topOption, 'cat_17');
    assert.equal(seenPayloads[0]?.max_tokens, 1);
    assert.equal(seenPayloads[0]?.logprobs, 20);
    assert.equal(seenPayloads[0]?.structured_outputs, undefined);
    assert.equal(seenPayloads[1]?.logprobs, 20);

    // Single-pass and two-pass scoreQuestion must report backendKind === 'vllm' and normalize joint probabilities via logSumExp
    const qSingle = compileQuestionPrompt({
      questionId: 'single_vllm',
      question: { type: 'noul', instructions: 'Approve?' },
      context: { text: 'Direct check' },
    });
    const singleScored = await vllm.scoreQuestion(qSingle);
    assert.equal(singleScored.backendKind, 'vllm');

    const qTwoPass = compileQuestionPrompt({
      questionId: 'cat',
      question: { type: 'choice', instructions: 'Pick category', options: options24 },
      context: { text: 'Route enterprise ticket.' },
      radixBase: vllm.recommendedRadixBase,
    });
    const twoPassScored = await vllm.scoreQuestion(qTwoPass);
    assert.equal(twoPassScored.backendKind, 'vllm');
    const sumJointProb = Object.values(twoPassScored.optionKeyLogits).reduce(
      (acc, lp) => acc + Math.exp(lp),
      0,
    );
    assert.ok(Math.abs(sumJointProb - 1.0) < 1e-6, `Expected logSumExp sum ~1.0, got ${sumJointProb}`);

    // Fail closed when Gate J provenance rejects PRC modelId
    assert.throws(
      () => createVllmBackend({ baseUrl: `http://127.0.0.1:${port}`, modelId: 'Alibaba/blocked-7b' }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );

    // Fail closed when vLLM omits a candidate token
    await assert.rejects(
      () =>
        vllm.scorePass({
          prompt: 'x',
          gbnfGrammar: 'root ::= "A"',
          candidateTokens: ['A', 'MISSING_TRIGGER'],
          questionId: 'q_missing',
        }),
      (err: unknown) => err instanceof MissingTokenProbsError && err.code === 'ERR_MISSING_TOKEN_PROBS',
    );
  });

  it('supports Ollama v0.12+ /api/generate logprobs and fails closed when top_logprobs is absent', async () => {
    assert.throws(
      () => createOllamaBackend({ baseUrl: 'http://8.8.8.8:11434', modelId: 'gemma4:e4b' }),
      WanEgressForbiddenError,
    );

    let omitLogprobs = false;
    const srv = http.createServer(async (req, res) => {
      if (req.method === 'POST' && req.url === '/api/generate') {
        const body = await readJsonBody(req);
        if (omitLogprobs) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ model: body.model, response: 'Y', prompt_eval_count: 18 }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            prompt_eval_count: 25,
            logprobs: [
              {
                token: 'Y',
                logprob: -0.2,
                top_logprobs: [
                  { token: 'Y', logprob: -0.2 },
                  { token: 'N', logprob: -1.8 },
                ],
              },
            ],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const ollama = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'gemma4:e4b',
      maxLogprobs: 16,
    });
    closers.push(() => ollama.close());

    const compiled = compileQuestionPrompt({
      questionId: 'guard',
      question: { type: 'noul', instructions: 'Safe?' },
      context: { text: 'Local check' },
    });
    const scored = await ollama.scoreQuestion(compiled);
    assert.equal(scored.backendKind, 'ollama');
    assert.equal(scored.optionKeyLogits.yes, -0.2);
    assert.equal(scored.optionKeyLogits.no, -1.8);
    assert.equal(scored.promptTokens, 25);

    omitLogprobs = true;
    await assert.rejects(
      () => ollama.scoreQuestion(compiled),
      (err: unknown) => err instanceof MissingTokenProbsError && err.code === 'ERR_MISSING_TOKEN_PROBS',
    );

    assert.throws(
      () => createOllamaBackend({ baseUrl: `http://127.0.0.1:${port}`, modelId: 'Alibaba/blocked-7b' }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
  });

  it('truncates & L2-normalizes 128D embeddings via createLocalEmbedderClient behind validateLocalHost and enforces Gate J', async () => {
    assert.throws(
      () =>
        createLocalEmbedderClient({
          baseUrl: 'https://remote.invalid:8080',
          modelId: 'google/embeddinggemma-2',
        }),
      WanEgressForbiddenError,
    );
    assert.throws(
      () => createLocalEmbedderClient({ baseUrl: 'http://127.0.0.1:8080' }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
    assert.throws(
      () =>
        createLocalEmbedderClient({
          baseUrl: 'http://127.0.0.1:8080',
          modelLicense: 'Apache-2.0',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );

    let mockEmbedModel: string | undefined;
    const srv = http.createServer(async (req, res) => {
      if (req.method === 'POST' && req.url === '/embedding') {
        await readJsonBody(req);
        const vec256 = Array.from({ length: 256 }, (_, i) => (i === 0 ? 3 : i === 1 ? 4 : 0));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            embedding: vec256,
            ...(mockEmbedModel !== undefined ? { model: mockEmbedModel } : {}),
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const embedder = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/embeddinggemma-2',
      targetDim: 128,
    });
    closers.push(() => embedder.close());

    const vec = await embedder.embed('Test 128D MRL embedding');
    assert.equal(vec.length, 128);
    assert.ok(Math.abs(vec[0]! - 0.6) < 1e-6);
    assert.ok(Math.abs(vec[1]! - 0.8) < 1e-6);

    mockEmbedModel = ['BA', 'AI/b', 'ge-m3'].join('');
    await assert.rejects(
      () => embedder.embed('Runtime swapped embedder model'),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
    mockEmbedModel = undefined;

    assert.throws(
      () =>
        createLocalEmbedderClient({
          baseUrl: `http://127.0.0.1:${port}`,
          modelId: 'Alibaba/blocked-embed',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
  });

  it('serves POST /v1/systemone over loopback HTTP & Mode 0660 UDS and interoperates live with Python SDK', async () => {
    const backend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      async scorePass(req) {
        const out: Record<string, number> = {};
        req.candidateTokens.forEach((tok, idx) => {
          out[tok] = idx === 0 ? 2.5 : -1.5;
        });
        return { tokenLogits: out, promptTokens: 30 };
      },
    };
    const engine = createDecisionEngine({ backend, usePriorDebiasing: false });

    // 1. Loopback HTTP server
    const httpServer = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
    });
    const httpAddr = await httpServer.start();
    closers.push(() => httpServer.close());
    assert.equal(httpAddr.transport, 'http');
    assert.ok(httpAddr.url !== undefined);

    const healthResp = await fetch(`${httpAddr.url}/health`);
    assert.equal(healthResp.status, 200);
    const healthJson = (await healthResp.json()) as { status: string; wanEgressBytes: number };
    assert.equal(healthJson.status, 'ok');
    assert.equal(healthJson.wanEgressBytes, 0);

    // Shorthand OpenAI-style payload
    const sys1Resp = await fetch(`${httpAddr.url}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input: 'Evaluate local compliance status.',
        domain: 'compliance',
        questions: {
          route: {
            type: 'choice',
            instructions: 'Route?',
            options: { auto: 'Auto', review: 'Review' },
          },
        },
      }),
    });
    assert.equal(sys1Resp.status, 200);
    const sys1Json = (await sys1Resp.json()) as {
      object: string;
      verdict: { status: string; answers: Record<string, { topOption: string }> };
    };
    assert.equal(sys1Json.object, 'decision.systemone');
    assert.equal(sys1Json.verdict.status, 'DECIDED');
    assert.equal(sys1Json.verdict.answers.route?.topOption, 'auto');

    // 2. Mode 0660 UDS server + live Python SDK end-to-end call
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-sys1-uds-'));
    tempDirs.push(tmpDir);
    const sockPath = path.join(tmpDir, 'systemone.sock');
    const udsServer = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      socketPath: sockPath,
    });
    const udsAddr = await udsServer.start();
    closers.push(() => udsServer.close());
    assert.equal(udsAddr.transport, 'uds');

    const sockStat = await fs.stat(sockPath);
    assert.equal(sockStat.mode & 0o777, 0o660);

    const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
    const pySdkDir = path.join(repoRoot, 'sdks', 'python');
    const { stdout: pyOut } = await execFileAsync(
      'python3',
      [
        '-c',
        [
          'import json, sys',
          `sys.path.insert(0, ${JSON.stringify(pySdkDir)})`,
          'from j_decision import JDecisionClient',
          `with JDecisionClient(base_url=${JSON.stringify(httpAddr.url)}) as c_http:`,
          '    v_http = c_http.evaluate("مراجعة بيانات محلية", {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}})',
          `with JDecisionClient(socket_path=${JSON.stringify(sockPath)}) as c_uds:`,
          '    v_uds = c_uds.evaluate("Safe local audit.", {"route": {"type": "choice", "instructions": "Pick", "options": {"auto": "A", "review": "B"}}})',
          'print(json.dumps({"http_lang": v_http.language, "http_opt": v_http.answers["route"].top_option, "uds_opt": v_uds.answers["route"].top_option, "wan": v_uds.receipt.wan_egress_bytes}))',
        ].join('\n'),
      ],
      { encoding: 'utf8' },
    );
    const pyParsed = JSON.parse(pyOut.trim()) as {
      http_lang: string;
      http_opt: string;
      uds_opt: string;
      wan: number;
    };
    assert.equal(pyParsed.http_lang, 'ar');
    assert.equal(pyParsed.http_opt, 'auto');
    assert.equal(pyParsed.uds_opt, 'auto');
    assert.equal(pyParsed.wan, 0);
  });

  it('executes vLLM scoreBatch with bounded concurrency and preserves strict index order', async () => {
    let inFlight = 0;
    let maxInFlight = 0;
    const srv = http.createServer(async (req, res) => {
      if (req.method === 'POST' && req.url === '/v1/completions') {
        inFlight += 1;
        if (inFlight > maxInFlight) maxInFlight = inFlight;
        const body = await readJsonBody(req);
        const prompt = String(body.prompt ?? '');
        const match = prompt.match(/idx=(\d+)/);
        const idx = match ? Number(match[1]) : 0;
        const delayMs = idx % 2 === 0 ? 45 : 15;
        await new Promise((r) => setTimeout(r, delayMs));
        inFlight -= 1;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 10 + idx },
            choices: [{ logprobs: { top_logprobs: [{ Y: -0.1 - idx * 0.05, N: -2.0 }] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/gemma-4-E4B-it',
      maxBatchConcurrency: 3,
    });
    closers.push(() => vllm.close());

    const reqs = Array.from({ length: 7 }, (_, i) => ({
      prompt: `Check idx=${i}`,
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'] as const,
      questionId: `q_${i}`,
    }));
    const results = await vllm.scoreBatch!(reqs);
    assert.equal(results.length, 7);
    assert.ok(maxInFlight >= 2 && maxInFlight <= 3, `Expected maxInFlight in [2,3], got ${maxInFlight}`);
    for (let i = 0; i < 7; i++) {
      assert.equal(results[i]!.promptTokens, 10 + i);
      assert.ok(Math.abs(results[i]!.tokenLogits.Y! - (-0.1 - i * 0.05)) < 1e-9);
    }

    // Verify scoreCompiledBatch also enforces bounded concurrency
    inFlight = 0;
    maxInFlight = 0;
    const compiledBatch = reqs.map((_, i) =>
      compileQuestionPrompt({
        questionId: `qc_${i}`,
        question: { type: 'noul', instructions: `Check idx=${i}` },
        context: { text: `Context idx=${i}` },
      }),
    );
    const compiledResults = await vllm.scoreCompiledBatch(compiledBatch);
    assert.equal(compiledResults.length, 7);
    assert.ok(maxInFlight >= 2 && maxInFlight <= 3, `Expected compiledBatch maxInFlight in [2,3], got ${maxInFlight}`);
    assert.equal(compiledResults[0]!.backendKind, 'vllm');
  });

  it('supports template-driven scoreQuestionWithThought on vLLM/Ollama and onVerdict + cot_policy in SystemOneServer', async () => {
    const seenPrompts: string[] = [];
    const srv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/v1/completions') {
        seenPrompts.push(String(body.prompt ?? ''));
        if (body.structured_outputs === undefined && body.logprobs === undefined) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: body.model,
              usage: { prompt_tokens: 28, completion_tokens: 19 },
              choices: [{ text: 'Evidence satisfies constraint.', finish_reason: 'stop' }],
            }),
          );
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 34 },
            choices: [{ logprobs: { top_logprobs: [{ Y: -0.05, N: -3.5 }] } }],
          }),
        );
        return;
      }
      if (req.method === 'POST' && req.url === '/api/generate') {
        seenPrompts.push(String(body.prompt ?? ''));
        if (body.logprobs === true) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: body.model,
              prompt_eval_count: 24,
              logprobs: [
                {
                  token: 'Y',
                  logprob: -0.08,
                  top_logprobs: [
                    { token: 'Y', logprob: -0.08 },
                    { token: 'N', logprob: -3.2 },
                  ],
                },
              ],
            }),
          );
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            prompt_eval_count: 22,
            eval_count: 128,
            done_reason: 'length',
            response: 'Truncated chain of thought',
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const compiledChatml = compileQuestionPrompt({
      questionId: 'audit',
      question: { type: 'noul', instructions: 'Approve?' },
      context: { text: 'Review compliance package.' },
      templateFormat: 'chatml',
    });

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/gemma-4-E4B-it',
    });
    closers.push(() => vllm.close());
    const vllmThought = await vllm.scoreQuestionWithThought!(compiledChatml, {
      maxThoughtTokens: 128,
      stopSequences: ['</thought>', '<|im_end|>'],
    });
    assert.equal(vllmThought.cotHitCap, false);
    assert.equal(vllmThought.thoughtTokens, 19);
    assert.equal(vllmThought.thoughtText, 'Evidence satisfies constraint.');
    assert.ok(seenPrompts.some((p) => p.includes('<thought>\nEvidence satisfies constraint.\n</thought>')));

    const ollama = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'gemma4:e4b',
    });
    closers.push(() => ollama.close());
    const ollamaThought = await ollama.scoreQuestionWithThought!(compiledChatml, {
      maxThoughtTokens: 128,
      stopSequences: ['</thought>', '<|im_end|>'],
    });
    assert.equal(ollamaThought.cotHitCap, true);
    assert.equal(ollamaThought.thoughtTokens, 128);

    // SystemOneServer normalizes cot_policy and fires onVerdict callback
    let callbackCount = 0;
    const engine = createDecisionEngine({
      backend: vllm,
      usePriorDebiasing: false,
      allowClientCotOverride: true,
      promptTemplateFormat: 'chatml',
    });
    const server = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      onVerdict: (verdict) => {
        if (verdict.receipt.executionPath === 'system2_cot') {
          callbackCount += 1;
        }
      },
    });
    const addr = await server.start();
    closers.push(() => server.close());

    const resp = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input: 'Evaluate contract.',
        cot_policy: { mode: 'always', max_thought_tokens: 64 },
        questions: {
          audit: { type: 'noul', instructions: 'Approve?' },
        },
      }),
    });
    assert.equal(resp.status, 200);
    const json = (await resp.json()) as {
      verdict: { receipt: { executionPath: string; outputTokens: number } };
    };
    assert.equal(json.verdict.receipt.executionPath, 'system2_cot');
    assert.equal(json.verdict.receipt.outputTokens, 19);
    assert.equal(callbackCount, 1);
  });

  it('enforces Wall #1 /tokenize -> logprob_token_ids & BPE context-merge check and radix62_two_pass CoT on vLLM', async () => {
    const completionPayloads: Array<Record<string, unknown>> = [];
    const tokenTable: Record<string, number> = { '[': 91 };
    for (let i = 0; i < 26; i += 1) {
      const ch = String.fromCharCode(65 + i);
      tokenTable[ch] = 200 + i;
    }
    tokenTable['Y'] = 301;
    tokenTable['N'] = 302;
    tokenTable['1'] = 303;
    tokenTable['2'] = 304;
    tokenTable['Z'] = 305; // triggers BPE merge across '[' (outside A..P radix-16 slots)

    const idToToken = new Map<number, string>();
    for (const [k, v] of Object.entries(tokenTable)) {
      idToToken.set(v, k);
    }

    const srv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/tokenize') {
        const p = String(body.prompt ?? '');
        if (p === '[Z') {
          // Simulate a tokenizer BPE merge "[Z" -> single merged token 999
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens: [999] }));
          return;
        }
        if (p === 'MULTI') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens: [401, 402] }));
          return;
        }
        if (p.startsWith('[') && p.length === 2) {
          const id = tokenTable[p[1]!];
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens: id !== undefined ? [91, id] : [998] }));
          return;
        }
        const id = tokenTable[p];
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ tokens: id !== undefined ? [id] : [1, 2] }));
        return;
      }

      if (req.method === 'POST' && req.url === '/v1/completions') {
        completionPayloads.push(body);
        if (body.logprobs === undefined) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: body.model,
              usage: { prompt_tokens: 20, completion_tokens: 7 },
              choices: [{ text: 'Radix CoT rationale', finish_reason: 'stop' }],
            }),
          );
          return;
        }
        const ids = (body.logprob_token_ids as number[]) ?? [];
        const topMap: Record<string, number> = {};
        ids.forEach((id, idx) => {
          const tok = idToToken.get(id)!;
          topMap[tok] = idx === 0 ? -0.1 : -2.0 - idx * 0.1;
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 25 },
            choices: [{ logprobs: { top_logprobs: [topMap] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'custom/local-model',
      modelLicense: 'Apache-2.0',
    });
    closers.push(() => vllm.close());
    assert.equal(vllm.resolvedLicense, 'Apache-2.0');
    assert.equal(vllm.provenanceAttestation, 'self_attested_spdx');

    const safeRep = await vllm.verifyTokenizerSafety(['Y', 'N']);
    assert.equal(safeRep.tokenizeSupported, true);
    assert.equal(safeRep.safe, true);
    assert.equal(safeRep.bracketTokenId, 91);

    const mergeFailRep = await vllm.verifyTokenizerSafety(['A', 'Z']);
    assert.equal(mergeFailRep.safe, false);
    assert.equal(mergeFailRep.checkedTokens[1]?.contextSafe, false);

    const multiFailRep = await vllm.verifyTokenizerSafety(['MULTI']);
    assert.equal(multiFailRep.safe, false);
    assert.equal(multiFailRep.checkedTokens[0]?.singleToken, false);

    // scorePass must fail closed BEFORE /v1/completions if any candidate fails context-merge check
    const beforeCompletions = completionPayloads.length;
    await assert.rejects(
      () =>
        vllm.scorePass({
          prompt: 'Check [',
          gbnfGrammar: 'root ::= "A" | "Z"',
          candidateTokens: ['A', 'Z'],
          questionId: 'bpe_trap',
        }),
      (err: unknown) => err instanceof MissingTokenProbsError && err.code === 'ERR_MISSING_TOKEN_PROBS',
    );
    assert.equal(completionPayloads.length, beforeCompletions);

    // Safe single-pass sends logprob_token_ids and omits structured_outputs
    const passOk = await vllm.scorePass({
      prompt: 'Check [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'safe_q',
    });
    assert.equal(passOk.tokenLogits.Y, -0.1);
    const lastPayload = completionPayloads.at(-1)!;
    assert.deepEqual(lastPayload.logprob_token_ids, [301, 302]);
    // Wave 7D: stock vLLM ignores logprob_token_ids, so keep logprobs at maxLogprobs (20) unless verified
    assert.equal(lastPayload.logprobs, 20);
    assert.equal(lastPayload.structured_outputs, undefined);

    // Radix-62 two-pass CoT (K=24, radixBase=16) via vLLM
    const opts24: Record<string, string> = {};
    for (let i = 0; i < 24; i += 1) {
      opts24[`k_${i}`] = `Option ${i}`;
    }
    const compiledRadix = compileQuestionPrompt({
      questionId: 'vllm_cot_radix',
      question: { type: 'choice', instructions: 'Pick one.', options: opts24 },
      context: { text: 'Test two-pass CoT.' },
      templateFormat: 'chatml',
      radixBase: 16,
    });
    const cotRadixRes = await vllm.scoreQuestionWithThought!(compiledRadix, {
      maxThoughtTokens: 64,
      stopSequences: ['</thought>', '<|im_end|>'],
    });
    assert.equal(cotRadixRes.thoughtText, 'Radix CoT rationale');
    assert.equal(Object.keys(cotRadixRes.tokenLogits).length, 24);
    const totalProb = Object.values(cotRadixRes.tokenLogits).reduce((a, lp) => a + Math.exp(lp), 0);
    assert.ok(Math.abs(totalProb - 1.0) < 1e-6);
  });

  it('supports SentencePiece contextual token IDs and BPE spaced-bracket fallback while failing closed on spaced merges', async () => {
    const spPayloads: Array<Record<string, unknown>> = [];
    const spSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/tokenize') {
        const p = String(body.prompt ?? '');
        let tokens: number[];
        if (p === '[') {
          tokens = [1501];
        } else if (p === 'Y') {
          tokens = [1395]; // ▁Y
        } else if (p === 'N') {
          tokens = [1203]; // ▁N
        } else if (p === '[Y') {
          tokens = [1501, 29570]; // [, non-space Y
        } else if (p === '[N') {
          tokens = [1501, 29548]; // [, non-space N
        } else {
          tokens = [1, 2];
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ tokens }));
        return;
      }
      if (req.method === 'POST' && req.url === '/v1/completions') {
        spPayloads.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 12 },
            choices: [{ logprobs: { top_logprobs: [{ Y: -0.05, N: -3.2 }] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => spSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => spSrv.close(() => resolve())));
    const spPort = (spSrv.address() as { port: number }).port;

    const spVllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${spPort}`,
      modelId: 'mistralai/Mistral-7B-Instruct-v0.3',
      modelLicense: 'Apache-2.0',
    });
    closers.push(() => spVllm.close());

    const spRep = await spVllm.verifyTokenizerSafety(['Y', 'N']);
    assert.equal(spRep.safe, true);
    assert.equal(spRep.bracketTokenId, 1501);
    assert.equal(spRep.checkedTokens[0]?.tokenId, 29570);
    assert.equal(spRep.checkedTokens[1]?.tokenId, 29548);

    const spPass = await spVllm.scorePass({
      prompt: 'Answer: [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'sp_q',
    });
    assert.equal(spPass.tokenLogits.Y, -0.05);
    assert.deepEqual(spPayloads.at(-1)?.logprob_token_ids, [29570, 29548]);

    // BPE tokenizer where bare "[Y" merges but " [" + "Y" splits cleanly, while " [" + "Z" still merges
    const bpePayloads: Array<Record<string, unknown>> = [];
    const bpeSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/tokenize') {
        const p = String(body.prompt ?? '');
        let tokens: number[];
        if (p === '[') {
          tokens = [58];
        } else if (p === ' [') {
          tokens = [510];
        } else if (p === 'Y') {
          tokens = [56];
        } else if (p === 'Z') {
          tokens = [57];
        } else if (p === '[Y') {
          tokens = [71007];
        } else if (p === '[Z') {
          tokens = [71008];
        } else if (p === ' [Y') {
          tokens = [510, 56];
        } else if (p === ' [Z') {
          tokens = [99999];
        } else {
          tokens = [1, 2];
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ tokens }));
        return;
      }
      if (req.method === 'POST' && req.url === '/v1/completions') {
        bpePayloads.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 14 },
            choices: [{ logprobs: { top_logprobs: [{ Y: -0.1, N: -2.4 }] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => bpeSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => bpeSrv.close(() => resolve())));
    const bpePort = (bpeSrv.address() as { port: number }).port;

    const bpeVllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${bpePort}`,
      modelId: 'microsoft/phi-4',
      modelLicense: 'MIT',
    });
    closers.push(() => bpeVllm.close());

    const bpePassRep = await bpeVllm.verifyTokenizerSafety(['Y']);
    assert.equal(bpePassRep.safe, true);
    assert.equal(bpePassRep.checkedTokens[0]?.contextSafe, true);
    assert.equal(bpePassRep.checkedTokens[0]?.tokenId, 56);

    const bpeFailRep = await bpeVllm.verifyTokenizerSafety(['Y', 'Z']);
    assert.equal(bpeFailRep.safe, false);
    assert.equal(bpeFailRep.checkedTokens[0]?.contextSafe, true);
    assert.equal(bpeFailRep.checkedTokens[1]?.contextSafe, false);
  });

  it('supports Ollama /v1/completions integer logprobs, provenance metadata, and radix62_two_pass CoT', async () => {
    const compatPayloads: Array<Record<string, unknown>> = [];
    const srv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/v1/completions') {
        compatPayloads.push(body);
        if (body.logprobs === undefined) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: body.model,
              usage: { prompt_tokens: 18, completion_tokens: 6 },
              choices: [{ text: 'Ollama thought', finish_reason: 'stop' }],
            }),
          );
          return;
        }
        const prompt = String(body.prompt ?? '');
        let tokens: string[];
        if (prompt.includes('[Y]')) {
          tokens = ['Y', 'N'];
        } else if (prompt.endsWith('Answer: [A')) {
          tokens = 'ABCDEFGHIJKLMNOP'.split('');
        } else if (prompt.endsWith('Answer: [B')) {
          tokens = 'ABCDEFGH'.split('');
        } else {
          tokens = ['A', 'B'];
        }
        const topMap: Record<string, number> = {};
        tokens.forEach((t, idx) => {
          topMap[t] = idx === 0 ? -0.1 : -2.0 - idx * 0.1;
        });
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 20 },
            choices: [{ logprobs: { top_logprobs: [topMap] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const ollamaCompat = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'custom:local-ft',
      allowUnverifiedLocal: true,
      useOpenAiCompat: true,
      maxLogprobs: 16,
    });
    closers.push(() => ollamaCompat.close());
    assert.equal(ollamaCompat.provenanceStatus, 'PROVENANCE_TRUSTED');
    assert.equal(ollamaCompat.provenanceAttestation, 'unverified_local_override');

    await ollamaCompat.scorePass({
      prompt: 'Check [Y] [N]',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'compat_q',
    });
    assert.equal(compatPayloads[0]?.logprobs, 16);
    assert.equal(typeof compatPayloads[0]?.logprobs, 'number');
    assert.equal(compatPayloads[0]?.top_logprobs, undefined);

    const opts24: Record<string, string> = {};
    for (let i = 0; i < 24; i += 1) {
      opts24[`k_${i}`] = `Option ${i}`;
    }
    const compiledRadix = compileQuestionPrompt({
      questionId: 'ollama_cot_radix',
      question: { type: 'choice', instructions: 'Pick one.', options: opts24 },
      context: { text: 'Test Ollama two-pass CoT.' },
      templateFormat: 'chatml',
      radixBase: 16,
    });
    const cotRadixRes = await ollamaCompat.scoreQuestionWithThought!(compiledRadix, {
      maxThoughtTokens: 64,
      stopSequences: ['</thought>', '<|im_end|>'],
    });
    assert.equal(cotRadixRes.thoughtText, 'Ollama thought');
    assert.equal(Object.keys(cotRadixRes.tokenLogits).length, 24);
    const totalProb = Object.values(cotRadixRes.tokenLogits).reduce((a, lp) => a + Math.exp(lp), 0);
    assert.ok(Math.abs(totalProb - 1.0) < 1e-6);
  });

  it('supports embedder auto-discovery, URL path stripping, Ollama embeddings shape, and preserveFullDim', async () => {
    const seenUrls: string[] = [];
    const seenPayloads: Array<Record<string, unknown>> = [];
    let allowOllamaEmbeddingShape = false;
    const srv = http.createServer(async (req, res) => {
      seenUrls.push(req.url ?? '');
      const body = await readJsonBody(req);
      seenPayloads.push(body);
      if (req.url === '/v1/embeddings') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify(
            allowOllamaEmbeddingShape
              ? { embeddings: [[0, 6, 8, 0]] }
              : { data: [{ embedding: [3, 4, 0, 0] }] },
          ),
        );
        return;
      }
      if (req.url === '/ollama-prefix/embedding') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ embeddings: [[0, 6, 8, 0]] }));
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    // 1. Auto mode falls back from 404 /embedding -> /v1/embeddings and caches it
    const autoEmbedder = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/embeddinggemma-2',
      preserveFullDim: true,
    });
    closers.push(() => autoEmbedder.close());
    const v1 = await autoEmbedder.embed('hello');
    assert.equal(v1.length, 4);
    assert.ok(Math.abs(v1[0]! - 0.6) < 1e-6);
    assert.ok(Math.abs(v1[1]! - 0.8) < 1e-6);
    assert.deepEqual(seenUrls, ['/embedding', '/v1/embeddings']);
    assert.equal(seenPayloads[1]?.dimensions, undefined);

    seenUrls.length = 0;
    await autoEmbedder.embed('cached-endpoint');
    assert.deepEqual(seenUrls, ['/v1/embeddings']);

    // 2. Trailing /v1/embeddings in baseUrl is stripped and endpoint locked
    seenUrls.length = 0;
    const strippedEmbedder = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${port}/v1/embeddings`,
      modelId: 'custom-embed',
      modelLicense: 'MIT',
      targetDim: 2,
    });
    closers.push(() => strippedEmbedder.close());
    assert.equal(strippedEmbedder.resolvedLicense, 'MIT');
    const v2 = await strippedEmbedder.embed('direct');
    assert.equal(v2.length, 2);
    assert.deepEqual(seenUrls, ['/v1/embeddings']);
    assert.equal(seenPayloads.at(-1)?.dimensions, 2);

    // 3. Trailing /embedding in baseUrl is stripped and Ollama { embeddings: [[...]] } shape is parsed
    seenUrls.length = 0;
    const strippedNativeEmbedder = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${port}/ollama-prefix/embedding`,
      modelId: 'custom-ollama-embed',
      allowUnverifiedLocal: true,
      preserveFullDim: true,
    });
    closers.push(() => strippedNativeEmbedder.close());
    assert.equal(strippedNativeEmbedder.provenanceAttestation, 'unverified_local_override');
    const v3 = await strippedNativeEmbedder.embed('ollama-shape');
    assert.equal(v3.length, 4);
    assert.ok(Math.abs(v3[1]! - 0.6) < 1e-6);
    assert.ok(Math.abs(v3[2]! - 0.8) < 1e-6);
    assert.deepEqual(seenUrls, ['/ollama-prefix/embedding']);

    // 4. Explicit endpoint option overrides URL-inferred endpoint
    seenUrls.length = 0;
    allowOllamaEmbeddingShape = true;
    const overriddenEmbedder = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${port}/embedding`,
      endpoint: '/v1/embeddings',
      modelId: 'google/embeddinggemma-2',
      preserveFullDim: true,
    });
    closers.push(() => overriddenEmbedder.close());
    const v4 = await overriddenEmbedder.embed('override-endpoint');
    assert.equal(v4.length, 4);
    assert.ok(Math.abs(v4[1]! - 0.6) < 1e-6);
    assert.deepEqual(seenUrls, ['/v1/embeddings']);
  });

  it('normalizes full snake_case payloads with context and enforces optional apiKey auth on SystemOneServer', async () => {
    const seenRequests: Array<{
      featureSource?: string;
      highAssurance?: unknown;
      conformalAlpha?: number;
      radixBase?: number;
      evaluateComplement?: boolean;
      permutationSeed?: number;
      cotPolicy?: unknown;
    }> = [];

    const backend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      async scorePass(req) {
        const out: Record<string, number> = {};
        req.candidateTokens.forEach((tok, idx) => {
          out[tok] = idx === 0 ? 2.5 : -1.5;
        });
        return { tokenLogits: out, promptTokens: 20 };
      },
      async scoreQuestionWithThought() {
        return {
          tokenLogits: { Y: 3.0, N: -2.0 },
          thoughtText: 'Verified.',
          thoughtTokens: 5,
          outputTokens: 5,
          cotHitCap: false,
        };
      },
    };
    const engine = createDecisionEngine({ backend, usePriorDebiasing: false });
    const spyEngine = {
      init: () => engine.init(),
      reloadArtifacts: () => engine.reloadArtifacts(),
      clearPriorCache: () => engine.clearPriorCache(),
      getPriorCacheSize: () => engine.getPriorCacheSize(),
      async evaluate(req: Parameters<typeof engine.evaluate>[0]) {
        seenRequests.push({
          featureSource: req.context.featureSource,
          highAssurance: req.highAssurance,
          conformalAlpha: req.conformalAlpha,
          radixBase: req.radixBase,
          evaluateComplement: req.evaluateComplement,
          permutationSeed: req.permutationSeed,
          cotPolicy: req.cotPolicy,
        });
        return engine.evaluate(req);
      },
    };

    assert.throws(
      () => createSystemOneServer({ engine: spyEngine, apiKey: '   ' }),
      /apiKey must be non-empty/,
    );
    assert.throws(
      () => createSystemOneServer({ engine: spyEngine, apiKey: 'too-short-key-123' }),
      /at least 32 characters/,
    );

    const testServerApiKey = 'sovereign-local-key-1234567890abcdef';
    const server = createSystemOneServer({
      engine: spyEngine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      apiKey: testServerApiKey,
    });
    const addr = await server.start();
    closers.push(() => server.close());

    // GET /health remains unauthenticated and advertises authRequired: true
    const healthResp = await fetch(`${addr.url}/health`);
    assert.equal(healthResp.status, 200);
    const healthJson = (await healthResp.json()) as { status: string; authRequired?: boolean };
    assert.equal(healthJson.status, 'ok');
    assert.equal(healthJson.authRequired, true);

    // Protected endpoints reject missing or wrong credentials with 401 + WWW-Authenticate: Bearer
    const unauthModels = await fetch(`${addr.url}/v1/models`);
    assert.equal(unauthModels.status, 401);
    assert.equal(unauthModels.headers.get('www-authenticate'), 'Bearer');
    const unauthBody = (await unauthModels.json()) as { error: { code: string } };
    assert.equal(unauthBody.error.code, 'ERR_UNAUTHORIZED');

    const badKeySys1 = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: 'Bearer wrong-key',
      },
      body: JSON.stringify({ input: 'test', questions: { q: { type: 'noul', instructions: 'Ok?' } } }),
    });
    assert.equal(badKeySys1.status, 401);

    // Authorized via X-API-Key on /v1/models
    const authModels = await fetch(`${addr.url}/v1/models`, {
      headers: { 'X-API-Key': testServerApiKey },
    });
    assert.equal(authModels.status, 200);

    // Authorized via Bearer on /v1/systemone with full snake_case context + top-level payload
    const authSys1 = await fetch(`${addr.url}/v1/systemone`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${testServerApiKey}`,
      },
      body: JSON.stringify({
        context: {
          text: 'Inspect local compliance document.',
          language: 'en',
          feature_source: 'external_embedder',
          embedding: [0.1, 0.2, 0.3],
        },
        questions: {
          ok: { type: 'noul', instructions: 'Compliant?' },
        },
        cot_policy: { mode: 'always', max_thought_tokens: 64 },
        high_assurance: {
          enabled: true,
          choice_rotations: 2,
          complement_conflict_threshold: 0.45,
        },
        conformal_alpha: 0.1,
        radix_base: 16,
        evaluate_complement: true,
        permutation_seed: 42,
      }),
    });
    assert.equal(authSys1.status, 200);
    assert.equal(seenRequests.length, 1);
    assert.equal(seenRequests[0]?.featureSource, 'external_embedder');
    assert.deepEqual(seenRequests[0]?.highAssurance, {
      enabled: true,
      choiceRotations: 2,
      complementConflictThreshold: 0.45,
    });
    assert.equal(seenRequests[0]?.conformalAlpha, 0.1);
    assert.equal(seenRequests[0]?.radixBase, 16);
    assert.equal(seenRequests[0]?.evaluateComplement, true);
    assert.equal(seenRequests[0]?.permutationSeed, 42);
    assert.deepEqual(seenRequests[0]?.cotPolicy, { mode: 'always', maxThoughtTokens: 64 });
  });

  it('supports GET /ready, cotMode in GET /health, non-fatal onVerdict, preserveFullDim embedder, and parallel Pass-2 K>62 across vLLM/Ollama', async () => {
    const embRequests: Array<Record<string, unknown>> = [];
    const embSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      embRequests.push(body);
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          data: [
            {
              embedding: Array.from({ length: 128 }, (_, idx) =>
                idx === 0 ? 0.6 : idx === 1 ? 0.8 : 0.0,
              ),
            },
          ],
        }),
      );
    });
    await new Promise<void>((resolve) => embSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => embSrv.close(() => resolve())));
    const embPort = (embSrv.address() as { port: number }).port;

    const fullDimClient = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${embPort}/v1/embeddings`,
      modelId: 'nomic-ai/nomic-embed-text-v2-moe',
    });
    closers.push(() => fullDimClient.close());
    await fullDimClient.embed('Hello full dim.');
    assert.equal(Object.hasOwn(embRequests[0]!, 'dimensions'), false);

    const requestedDimClient = createLocalEmbedderClient({
      baseUrl: `http://127.0.0.1:${embPort}/v1/embeddings`,
      modelId: 'nomic-ai/nomic-embed-text-v2-moe',
      targetDim: 128,
    });
    closers.push(() => requestedDimClient.close());
    await requestedDimClient.embed('Hello resized dim.');
    assert.equal(embRequests[1]?.dimensions, 128);

    // Parallel Pass-2 K>62 verification on vLLM and Ollama
    let vllmPass2Active = 0;
    let vllmPass2Max = 0;
    const vllmSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.url === '/tokenize') {
        const text = String(body.prompt ?? '');
        const toks = Array.from(text).map((c) => 1000 + c.charCodeAt(0));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ tokens: toks, count: toks.length }));
        return;
      }
      const prompt = String(body.prompt ?? '');
      const isPass2 = /Bucket|Select|[A-C]$/.test(prompt) && (body.logprob_token_ids as number[]).length < 16;
      if (isPass2) {
        vllmPass2Active += 1;
        vllmPass2Max = Math.max(vllmPass2Max, vllmPass2Active);
        await new Promise((r) => setTimeout(r, 25));
        vllmPass2Active -= 1;
      }
      const tids = (body.logprob_token_ids as number[]) ?? [];
      const topMap: Record<string, number> = {};
      for (const id of tids) {
        topMap[String.fromCharCode(id - 1000)] = -1.0;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          model: body.model,
          usage: { prompt_tokens: 10 },
          choices: [{ logprobs: { top_logprobs: [topMap] } }],
        }),
      );
    });
    await new Promise<void>((resolve) => vllmSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => vllmSrv.close(() => resolve())));
    const vllmPort = (vllmSrv.address() as { port: number }).port;

    const k20Opts: Record<string, string> = {};
    for (let i = 0; i < 20; i++) k20Opts[`opt_${i}`] = `Option ${i}`;
    const compiled20 = compileQuestionPrompt({
      questionId: 'q20',
      question: { type: 'choice', instructions: 'Pick one', options: k20Opts },
      context: { text: 'Parallel pass-2 test.' },
      radixBase: 8,
    });
    const vllmBackend = createVllmBackend({
      baseUrl: `http://127.0.0.1:${vllmPort}`,
      modelId: 'google/gemma-4-12b-it',
      maxBatchConcurrency: 4,
    });
    closers.push(() => vllmBackend.close());
    await vllmBackend.scoreQuestion(compiled20);
    assert.ok(vllmPass2Max >= 2, `Expected parallel vLLM pass-2 concurrency >= 2, got ${vllmPass2Max}`);

    let ollamaPass2Active = 0;
    let ollamaPass2Max = 0;
    const ollamaSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      const isPass2 = String(body.prompt ?? '').length > compiled20.prompt.length;
      if (isPass2) {
        ollamaPass2Active += 1;
        ollamaPass2Max = Math.max(ollamaPass2Max, ollamaPass2Active);
        await new Promise((r) => setTimeout(r, 25));
        ollamaPass2Active -= 1;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          model: body.model,
          prompt_eval_count: 10,
          logprobs: [
            {
              token: 'A',
              logprob: -1.0,
              top_logprobs: Array.from('ABCDEFGH').map((t) => ({ token: t, logprob: -1.0 })),
            },
          ],
        }),
      );
    });
    await new Promise<void>((resolve) => ollamaSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => ollamaSrv.close(() => resolve())));
    const ollamaPort = (ollamaSrv.address() as { port: number }).port;
    const ollamaBackend = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${ollamaPort}`,
      modelId: 'granite4:3b',
      maxBatchConcurrency: 4,
    });
    closers.push(() => ollamaBackend.close());
    await ollamaBackend.scoreQuestion(compiled20);
    assert.ok(ollamaPass2Max >= 2, `Expected parallel Ollama pass-2 concurrency >= 2, got ${ollamaPass2Max}`);

    // GET /ready + cotMode in GET /health + non-fatal onVerdict error isolation
    let isReady = false;
    const mockBackend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async () => ({ tokenLogits: { Y: 3.0, N: -2.0 }, promptTokens: 5 }),
    };
    const eng = createDecisionEngine({
      backend: mockBackend,
      cotPolicy: { mode: 'selective', maxThoughtTokens: 512 },
      usePriorDebiasing: false,
    });
    const sys1Srv = createSystemOneServer({
      engine: eng,
      modelId: 'google/gemma-4-E4B-it',
      cotMode: 'selective',
      checkReady: async () => isReady,
      onVerdict: async () => {
        throw new Error('simulated audit sink failure');
      },
    });
    const sys1Addr = await sys1Srv.start();
    closers.push(() => sys1Srv.close());

    const notReady = await fetch(`${sys1Addr.url}/ready`);
    assert.equal(notReady.status, 503);
    isReady = true;
    const readyResp = await fetch(`${sys1Addr.url}/ready`);
    assert.equal(readyResp.status, 200);

    const hResp = await fetch(`${sys1Addr.url}/health`);
    const hJson = (await hResp.json()) as { cotMode?: string };
    assert.equal(hJson.cotMode, 'selective');

    const vResp = await fetch(`${sys1Addr.url}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        input: 'Check transfer.',
        questions: { q: { type: 'noul', instructions: 'Safe?' } },
      }),
    });
    assert.equal(vResp.status, 200, 'onVerdict failure must not abort HTTP 200 response');
  });

  it('delivers HTTP 413 JSON cleanly, preserves shorthand metadata, and maps OodBallTreeError to HTTP 400', async () => {
    const engine = createDecisionEngine({
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async () => ({ tokenLogits: { Y: 3.0, N: -2.0 }, promptTokens: 5 }),
      },
      usePriorDebiasing: false,
      deterministicRules: [
        {
          id: 'meta_rule',
          mode: 'exact_match',
          questionIds: ['q'],
          evaluate: (ctx) =>
            ctx.context.metadata?.tenant === 'ksa-gov'
              ? { optionKey: 'yes', reason: 'Metadata preserved' }
              : null,
        },
      ],
    });
    const srv = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      maxBodyBytes: 1024,
    });
    const addr = await srv.start();
    try {
      // 1. Shorthand metadata passthrough
      const metaResp = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: 'Short payload.',
          metadata: { tenant: 'ksa-gov' },
          questions: { q: { type: 'noul', instructions: 'Rule hit?' } },
        }),
      });
      assert.equal(metaResp.status, 200);
      const metaJson = (await metaResp.json()) as {
        verdict: { answers: { q: { resolutionPath: string; deterministicRuleId?: string } } };
      };
      assert.equal(metaJson.verdict.answers.q.resolutionPath, 'layer0_deterministic');
      assert.equal(metaJson.verdict.answers.q.deterministicRuleId, 'meta_rule');

      // 2. Oversized body returns clean HTTP 413 JSON instead of ECONNRESET
      const bigResp = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input: 'X'.repeat(1536),
          questions: { q: { type: 'noul', instructions: 'Too big?' } },
        }),
      });
      assert.equal(bigResp.status, 413);
      const bigJson = (await bigResp.json()) as { error?: { code?: string; message?: string } };
      assert.ok(bigJson.error?.message?.includes('1024'));

      // 3. OodBallTreeError maps to HTTP 400 (via separate server whose engine throws OodBallTreeError)
      const oodErrSrv = createSystemOneServer({
        engine: {
          ...engine,
          async evaluate() {
            throw new OodBallTreeError('ERR_OOD_DIMENSION_MISMATCH', 'Bad vector dim');
          },
        },
        modelId: 'google/gemma-4-E4B-it',
        host: '127.0.0.1',
        port: 0,
      });
      const oodErrAddr = await oodErrSrv.start();
      try {
        const oodResp = await fetch(`${oodErrAddr.url}/v1/systemone`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            input: 'Test OOD error mapping.',
            questions: { q: { type: 'noul', instructions: 'Ok?' } },
          }),
        });
        assert.equal(oodResp.status, 400);
        const oodJson = (await oodResp.json()) as { error?: { code?: string } };
        assert.equal(oodJson.error?.code, 'ERR_OOD_DIMENSION_MISMATCH');
      } finally {
        await oodErrSrv.close();
      }
    } finally {
      await srv.close();
    }
  });

  it('refuses symlink and world-writable UDS parent directories on SystemOneServer', async () => {
    const engine = createDecisionEngine({
      backend: {
        async scorePass(req) {
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 1 : -1])),
            promptTokens: 8,
          };
        },
      },
      usePriorDebiasing: false,
    });
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-sys1-uds-guard-'));
    tempDirs.push(dir);

    const targetFile = path.join(dir, 'target.txt');
    const symSock = path.join(dir, 'sym.sock');
    await fs.writeFile(targetFile, 'intact', { mode: 0o600 });
    await fs.symlink(targetFile, symSock);

    const symSrv = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      socketPath: symSock,
    });
    await assert.rejects(() => symSrv.start(), /Refusing to unlink non-socket/);
    assert.equal(await fs.readFile(targetFile, 'utf8'), 'intact');
    assert.equal((await fs.stat(targetFile)).mode & 0o777, 0o600);

    const looseDir = path.join(dir, 'world-dir');
    await fs.mkdir(looseDir, { mode: 0o777 });
    await fs.chmod(looseDir, 0o777);
    const looseSrv = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      socketPath: path.join(looseDir, 'sys1.sock'),
    });
    await assert.rejects(() => looseSrv.start(), /permits world access/);
  });

  it('enforces maxConcurrentRequests semaphore (503 ERR_SERVER_OVERLOADED) and propagates client disconnect AbortSignal', async () => {
    const releases: Array<() => void> = [];
    let abortObserved = false;
    let normalSignalAborted: boolean | undefined;

    const srv = createSystemOneServer({
      maxConcurrentRequests: 2,
      keepAliveTimeoutMs: 200,
      engine: {
        async init() {},
        async reloadArtifacts() {},
        clearPriorCache() {},
        getPriorCacheSize() {
          return 0;
        },
        async evaluate(request, options) {
          if (request.context.text === 'HOLD') {
            await new Promise<void>((resolve) => {
              releases.push(resolve);
            });
          } else if (request.context.text === 'ABORT_ME') {
            await new Promise<void>((_resolve, reject) => {
              options?.signal?.addEventListener('abort', () => {
                abortObserved = true;
                const err = new Error('Client aborted request') as Error & { code?: string };
                err.name = 'AbortError';
                err.code = 'ERR_REQUEST_ABORTED';
                reject(err);
              });
            });
          } else {
            normalSignalAborted = options?.signal?.aborted;
          }
          return {
            status: 'DECIDED',
            abstained: false,
            escalationReason: null,
            language: 'en',
            answers: {
              q: {
                questionId: 'q',
                questionType: 'noul',
                status: 'DECIDED',
                topOption: 'yes',
                confidence: 0.99,
                probabilities: { yes: 0.99, no: 0.01 },
                rawProbabilities: { yes: 0.99, no: 0.01 },
                debiasedLogits: { yes: 2.3, no: -2.3 },
                temperatureUsed: 1,
                abstained: false,
                resolutionPath: 'neural',
                isSingleton: true,
                schemaHash: 'a'.repeat(64),
              },
            },
            ood: {
              checked: false,
              abstained: false,
              distance: 0,
              thresholdTau: Infinity,
              gamma: 0,
            },
            receipt: {
              receiptVersion: 1,
              modelId: 'google/gemma-4-E4B-it',
              language: 'en',
              outputTokens: 0,
              wanEgressBytes: 0,
              promptTokens: 8,
              latencyMs: 1,
              questionHashes: { q: 'a'.repeat(64) },
              priorCacheHits: 0,
              priorCacheMisses: 1,
              receiptSha256: 'b'.repeat(64),
            },
          };
        },
      },
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
    });

    const addr = await srv.start();
    try {
      const payloadHold = JSON.stringify({
        input: 'HOLD',
        questions: { q: { type: 'noul', instructions: 'Ok?' } },
      });
      const req1 = fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payloadHold,
      });
      const req2 = fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: payloadHold,
      });

      while (releases.length < 2) {
        await new Promise((r) => setTimeout(r, 10));
      }

      const overloaded = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: 'FAST', questions: { q: { type: 'noul', instructions: 'Ok?' } } }),
      });
      assert.equal(overloaded.status, 503);
      const overloadedBody = (await overloaded.json()) as { error?: { code?: string } };
      assert.equal(overloadedBody.error?.code, 'ERR_SERVER_OVERLOADED');

      releases.shift()!();
      releases.shift()!();
      const [r1, r2] = await Promise.all([req1, req2]);
      assert.equal(r1.status, 200);
      assert.equal(r2.status, 200);

      // Normal keep-alive request completes with signal.aborted === false
      const okResp = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: 'NORMAL', questions: { q: { type: 'noul', instructions: 'Ok?' } } }),
      });
      assert.equal(okResp.status, 200);
      assert.equal(normalSignalAborted, false);

      // Premature client socket close triggers AbortSignal propagation
      const rawReq = http.request({
        host: '127.0.0.1',
        port: addr.port,
        path: '/v1/systemone',
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
      });
      rawReq.on('error', () => undefined);
      rawReq.end(JSON.stringify({ input: 'ABORT_ME', questions: { q: { type: 'noul', instructions: 'Ok?' } } }));

      await new Promise((r) => setTimeout(r, 40));
      rawReq.destroy();
      for (let i = 0; i < 40 && !abortObserved; i += 1) {
        await new Promise((r) => setTimeout(r, 15));
      }
      assert.equal(abortObserved, true);
    } finally {
      while (releases.length > 0) {
        releases.shift()!();
      }
      await srv.close();
    }
  });

  it('enforces P1 #10 SystemOneServer failed start reset, bounded keep-alive close, and per-task remaining CoT timeout in vLLM/Ollama', async () => {
    // 1. SystemOneServer failed bind resets internal state cleanly + fast close on active keep-alive socket
    const blocker = http.createServer((_req, res) => res.end('ok'));
    await new Promise<void>((resolve) => blocker.listen(0, '127.0.0.1', resolve));
    const occupiedPort = (blocker.address() as { port: number }).port;

    const okEngine = {
      modelId: 'google/gemma-4-E4B-it',
      evaluate: async () => {
        throw new Error('not invoked in health/close test');
      },
    } as unknown as ReturnType<typeof createDecisionEngine>;

    const failSrv = createSystemOneServer({
      engine: okEngine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: occupiedPort,
    });
    await assert.rejects(() => failSrv.start(), /EADDRINUSE/);
    // Closing after failed start must be a clean no-op
    await failSrv.close();
    await new Promise<void>((resolve) => blocker.close(() => resolve()));

    // Now start cleanly on ephemeral port, hold an idle keep-alive socket, and ensure close() settles promptly
    const recovAddr = await failSrv.start();
    const keepAliveAgent = new http.Agent({ keepAlive: true, maxSockets: 4 });
    try {
      await new Promise<void>((resolve, reject) => {
        const req = http.request(
          `${recovAddr.url}/health`,
          { agent: keepAliveAgent, method: 'GET' },
          (res) => {
            res.resume();
            res.on('end', resolve);
          },
        );
        req.on('error', reject);
        req.end();
      });
      const closeStart = Date.now();
      await failSrv.close();
      const closeElapsedMs = Date.now() - closeStart;
      assert.ok(
        closeElapsedMs < 600,
        `Expected keep-alive close() to finish within 600ms via 250ms fallback, took ${closeElapsedMs}ms`,
      );
    } finally {
      keepAliveAgent.destroy();
    }

    // 2. vLLM & Ollama CoT recomputes remaining timeout per runBoundedPool task
    const slowBackendSrv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      const isScoringCall =
        (req.url === '/v1/completions' &&
          (body.logprobs !== undefined || body.structured_outputs !== undefined)) ||
        (req.url === '/api/generate' && body.logprobs === true);
      if (isScoringCall) {
        // Longer than remaining timeout after 90ms CoT, shorter than full 240ms if budget wasn't decremented across pool tasks
        await new Promise((r) => setTimeout(r, 200));
        if (res.writableEnded || res.destroyed) return;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (req.url === '/v1/completions') {
          res.end(
            JSON.stringify({
              model: body.model,
              usage: { prompt_tokens: 10 },
              choices: [{ logprobs: { top_logprobs: [{ A: -0.1, B: -2.0 }] } }],
            }),
          );
        } else {
          res.end(
            JSON.stringify({
              model: body.model,
              prompt_eval_count: 10,
              logprobs: [{ token: 'A', logprob: -0.1, top_logprobs: [{ token: 'A', logprob: -0.1 }] }],
            }),
          );
        }
        return;
      }
      if (req.url === '/v1/completions' || req.url === '/api/generate') {
        // CoT step consumes ~95ms of a 220ms total budget
        await new Promise((r) => setTimeout(r, 95));
        if (res.writableEnded || res.destroyed) return;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (req.url === '/v1/completions') {
          res.end(
            JSON.stringify({
              model: body.model,
              usage: { prompt_tokens: 10, completion_tokens: 4 },
              choices: [{ text: 'Short thought', finish_reason: 'stop' }],
            }),
          );
        } else {
          res.end(
            JSON.stringify({
              model: body.model,
              prompt_eval_count: 10,
              eval_count: 4,
              done_reason: 'stop',
              response: 'Short thought',
            }),
          );
        }
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => slowBackendSrv.listen(0, '127.0.0.1', resolve));
    closers.push(() => new Promise<void>((resolve) => slowBackendSrv.close(() => resolve())));
    const backendPort = (slowBackendSrv.address() as { port: number }).port;

    const opts24: Record<string, string> = {};
    for (let i = 0; i < 24; i += 1) {
      opts24[`k_${i}`] = `Opt ${i}`;
    }
    const compiledRadix = compileQuestionPrompt({
      questionId: 'cot_budget_check',
      question: { type: 'choice', instructions: 'Pick one.', options: opts24 },
      context: { text: 'Test bounded CoT pool timeout.' },
      templateFormat: 'chatml',
      radixBase: 16,
    });

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${backendPort}`,
      modelId: 'google/gemma-4-E4B-it',
      retryOn503: { maxRetries: 0 },
    });
    closers.push(() => vllm.close());

    const vllmStart = Date.now();
    await assert.rejects(() =>
      vllm.scoreQuestionWithThought!(compiledRadix, {
        maxThoughtTokens: 32,
        stopSequences: ['</thought>', '<|im_end|>'],
        timeoutMs: 220,
      }),
    );
    assert.ok(Date.now() - vllmStart < 450, 'vLLM CoT must fail on overall deadline rather than resetting per task');

    const ollama = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${backendPort}`,
      modelId: 'gemma4:e4b',
      retryOn503: { maxRetries: 0 },
    });
    closers.push(() => ollama.close());

    const ollamaStart = Date.now();
    await assert.rejects(() =>
      ollama.scoreQuestionWithThought!(compiledRadix, {
        maxThoughtTokens: 32,
        stopSequences: ['</thought>', '<|im_end|>'],
        timeoutMs: 220,
      }),
    );
    assert.ok(
      Date.now() - ollamaStart < 450,
      'Ollama CoT must fail on overall deadline rather than resetting per task',
    );
  });

  it('Wave 5A-5: hardens SystemOneServer (redacted 503 + onError, security headers, Allow/Retry-After, Content-Length pre-check, 0770 UDS dir ban)', async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-sys1-5a5-'));
    closers.push(() => fs.rm(tmpDir, { recursive: true, force: true }));

    // 1) Reject group-writable 0770 UDS parent dir
    const gwDir = path.join(tmpDir, 'gw-uds');
    await fs.mkdir(gwDir, { mode: 0o770 });
    await fs.chmod(gwDir, 0o770);
    const gwSrv = createSystemOneServer({
      engine: createDecisionEngine({
        backend: {
          modelId: 'google/gemma-4-E4B-it',
          async scorePass(req) {
            return {
              tokenLogits: Object.fromEntries(req.candidateTokens.map((t) => [t, 0])),
              promptTokens: 1,
            };
          },
        },
        usePriorDebiasing: false,
      }),
      socketPath: path.join(gwDir, 'sys1.sock'),
    });
    await assert.rejects(() => gwSrv.start(), /group write/i);

    // 2) HTTP hardening: redacted 503, onError, security headers, Allow: POST on 405, Retry-After, Content-Length pre-check
    const capturedErrors: unknown[] = [];
    const secretLeak = 'SECRET_INTERNAL_FS_PATH_/var/private/leak';
    let readyThrow = true;
    const failingEngine = createDecisionEngine({
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        async scorePass() {
          throw new Error(secretLeak);
        },
      },
      usePriorDebiasing: false,
    });
    const sys1 = createSystemOneServer({
      engine: failingEngine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      maxBodyBytes: 1024,
      maxConnections: 32,
      checkReady: () => {
        if (readyThrow) {
          throw new Error(secretLeak);
        }
        return true;
      },
      onError: (err) => capturedErrors.push(err),
    });
    const addr = await sys1.start();
    closers.push(() => sys1.close());
    const base = addr.url!;

    const healthRes = await fetch(`${base}/health`);
    assert.equal(healthRes.status, 200);
    assert.equal(healthRes.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(healthRes.headers.get('x-frame-options'), 'DENY');
    assert.equal(healthRes.headers.get('referrer-policy'), 'no-referrer');
    assert.match(healthRes.headers.get('content-security-policy') ?? '', /default-src 'none'/);

    const readyFailRes = await fetch(`${base}/ready`);
    assert.equal(readyFailRes.status, 503);
    assert.equal(readyFailRes.headers.get('retry-after'), '1');
    const readyFailText = await readyFailRes.text();
    assert.equal(readyFailText.includes(secretLeak), false);

    readyThrow = false;
    const method405Res = await fetch(`${base}/v1/systemone`, { method: 'GET' });
    assert.equal(method405Res.status, 405);
    assert.equal(method405Res.headers.get('allow'), 'POST');

    const post503Res = await fetch(`${base}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        context: { text: 'Check safety', language: 'en' },
        questions: { q: { type: 'noul', instructions: 'Safe?' } },
      }),
    });
    assert.equal(post503Res.status, 503);
    assert.equal(post503Res.headers.get('retry-after'), '1');
    const post503Text = await post503Res.text();
    assert.equal(post503Text.includes(secretLeak), false);
    assert.ok(capturedErrors.length >= 2);

    // Content-Length pre-check rejects declared oversized payloads cleanly
    const rawHttp = await import('node:http');
    const cl413Status = await new Promise<number>((resolve, reject) => {
      const req = rawHttp.request(
        `${base}/v1/systemone`,
        {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'Content-Length': '99999999',
          },
        },
        (res) => {
          res.resume();
          resolve(res.statusCode ?? 0);
        },
      );
      req.on('error', reject);
      req.end('{}');
    });
    assert.equal(cl413Status, 413);
  });

  it('Wave 5C-3: createSystemOneClient() provides zero-dep HTTP & UDS parity with apiKey, type: boolean, fast 503 ready(), Float32Array, and Infinity restoration', async () => {
    // Reject WAN hosts fail-closed
    assert.throws(
      () => createSystemOneClient({ baseUrl: 'https://api.example.com' }),
      WanEgressForbiddenError,
    );

    const smallConformal = fitSplitConformalQuantiles(
      Array.from({ length: 12 }, (_, i) => ({
        probabilities: [0.92, 0.08],
        labelIndex: i === 0 ? 1 : 0,
        language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
      })),
      { alpha: 0.10, minLanguageSamples: 5 },
    );
    assert.equal(smallConformal.singletonConfidenceThreshold, Infinity);

    let readyOk = false;
    let readyCalls = 0;
    const engine = createDecisionEngine({
      modelId: 'google/gemma-4-E4B-it',
      conformalQuantiles: smallConformal,
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        async scorePass(req) {
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3.2 : -2.5])),
            promptTokens: 14,
          };
        },
      },
    });
    const sys1SecretToken = 'sys1-secret-token-0123456789abcdef';
    const sys1Http = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      apiKey: sys1SecretToken,
      checkReady: () => {
        readyCalls += 1;
        return readyOk;
      },
    });
    const addr = await sys1Http.start();
    closers.push(() => sys1Http.close());

    const client = createSystemOneClient({
      url: addr.url!,
      apiKey: sys1SecretToken,
      retryOn503: { maxRetries: 2, baseDelayMs: 250, maxDelayMs: 500 },
    });
    closers.push(() => client.close());

    assert.equal(client.transportMode, 'loopback');
    const health = await client.health();
    assert.equal(health.status, 'ok');
    assert.equal(health.authRequired, true);

    // ready() fails immediately on 503 with zero retry backoff (typed SystemOneHttpError)
    await assert.rejects(
      () => client.ready(),
      (err: unknown) =>
        err instanceof SystemOneHttpError && err.statusCode === 503 && err.retryable === true,
    );
    assert.equal(readyCalls, 1);

    readyOk = true;
    const ready = await client.ready();
    assert.equal(ready.status, 'ready');

    const models = await client.models();
    assert.equal(models.data[0]?.id, 'google/gemma-4-E4B-it');

    const evalRes = await client.evaluate({
      context: 'Client shorthand request with Float32Array embedding.',
      domain: 'operations',
      embedding: new Float32Array([0.1, 0.2, 0.3, 0.4]),
      questions: {
        approve: { type: 'boolean', instructions: 'Approve deployment?' },
      },
    });
    assert.equal(evalRes.object, 'decision.systemone');
    assert.equal(evalRes.verdict.answers.approve?.questionType, 'noul');
    assert.equal(evalRes.verdict.answers.approve?.topOption, 'yes');
    assert.equal(evalRes.verdict.receipt.singletonConfidenceThreshold, Infinity);
    assert.equal(evalRes.verdict.answers.approve?.singletonConfidenceThreshold, Infinity);

    // Mode 0660 UDS transport parity
    const udsDir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-sys1-client-'));
    tempDirs.push(udsDir);
    await fs.chmod(udsDir, 0o700);
    const sockPath = path.join(udsDir, 'systemone.sock');
    const sys1Uds = createSystemOneServer({
      engine,
      modelId: 'google/gemma-4-E4B-it',
      socketPath: sockPath,
    });
    await sys1Uds.start();
    closers.push(() => sys1Uds.close());

    const udsClient = createSystemOneClient({ socketPath: sockPath });
    closers.push(() => udsClient.close());
    assert.equal(udsClient.transportMode, 'uds');
    const udsEval = await udsClient.evaluate({
      context: { text: 'UDS Mode 0660 request.' },
      questions: { approve: { type: 'boolean', instructions: 'Approve over UDS?' } },
    });
    assert.equal(udsEval.verdict.answers.approve?.topOption, 'yes');
    assert.equal(udsEval.verdict.receipt.wanEgressBytes, 0);
  });

  it('Wave 6: rejects vLLM & Ollama placeholders, mismatched runtime resp.model in scorePass & CoT, malformed SystemOne payloads, and secret control chars', async () => {
    const prcTestModel = ['Q', 'wen/', 'Q', 'wen2.5-7B-Instruct'].join('');
    // 1. Placeholder / PRC modelId rejected synchronously at vLLM & Ollama factory construction
    for (const badId of ['default', 'local-model', prcTestModel]) {
      assert.throws(
        () => createVllmBackend({ baseUrl: 'http://127.0.0.1:8000', modelId: badId }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
      );
      assert.throws(
        () => createOllamaBackend({ baseUrl: 'http://127.0.0.1:11434', modelId: badId }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
      );
    }

    // 2. Runtime resp.model mismatch fails closed on BOTH scorePass AND scoreQuestionWithThought for vLLM and Ollama
    let returnModel = prcTestModel;
    const mismatchSrv = http.createServer(async (req, res) => {
      if (req.method === 'POST' && req.url === '/v1/completions') {
        const body = await readJsonBody(req);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (body.logprobs !== undefined || String(body.prompt ?? '') === 'x') {
          res.end(
            JSON.stringify({
              model: returnModel,
              usage: { prompt_tokens: 16 },
              choices: [{ logprobs: { top_logprobs: [{ Y: -0.1, N: -2.5 }] } }],
            }),
          );
          return;
        }
        res.end(
          JSON.stringify({
            model: returnModel,
            usage: { prompt_tokens: 16, completion_tokens: 8 },
            choices: [{ text: 'short thought</thought>' }],
          }),
        );
        return;
      }
      if (req.method === 'POST' && req.url === '/api/generate') {
        const body = await readJsonBody(req);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (body.logprobs === true) {
          res.end(
            JSON.stringify({
              model: returnModel,
              prompt_eval_count: 16,
              logprobs: [
                {
                  token: 'Y',
                  logprob: -0.1,
                  top_logprobs: [
                    { token: 'Y', logprob: -0.1 },
                    { token: 'N', logprob: -2.5 },
                  ],
                },
              ],
            }),
          );
          return;
        }
        res.end(
          JSON.stringify({
            model: returnModel,
            prompt_eval_count: 16,
            eval_count: 8,
            response: 'short thought</thought>',
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => mismatchSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => mismatchSrv.close(() => resolve())));
    const mPort = (mismatchSrv.address() as { port: number }).port;

    const compiledQ = compileQuestionPrompt({
      questionId: 'q_prov',
      question: { type: 'noul', instructions: 'Approve?' },
      context: { text: 'Check provenance.' },
      templateFormat: 'gemma_turn',
    });

    const vllm = createVllmBackend({ baseUrl: `http://127.0.0.1:${mPort}`, modelId: 'google/gemma-4-12b-it' });
    const ollama = createOllamaBackend({ baseUrl: `http://127.0.0.1:${mPort}`, modelId: 'google/gemma-4-12b-it' });

    for (const [label, backend] of [
      ['vllm', vllm],
      ['ollama', ollama],
    ] as const) {
      returnModel = prcTestModel;
      await assert.rejects(
        () => backend.scoreQuestion(compiledQ),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
        `${label} scoreQuestion must reject mismatched runtime resp.model`,
      );
      await assert.rejects(
        () =>
          backend.scoreQuestionWithThought(compiledQ, {
            maxThoughtTokens: 32,
            stopSequences: ['</thought>'],
          }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
        `${label} scoreQuestionWithThought must reject mismatched runtime resp.model`,
      );
    }

    // 3. SystemOneClient input & response validation + SystemOneServer secret trim/control-char handling
    assert.throws(
      () => createSystemOneClient({ url: 'http://127.0.0.1:4460', apiKey: 'bad\r\nkey' }),
      /control|newline/i,
    );
    assert.throws(
      () =>
        createSystemOneServer({
          engine: createDecisionEngine({ backend: vllm, usePriorDebiasing: false }),
          modelId: 'google/gemma-4-12b-it',
          listenHost: '127.0.0.1',
          listenPort: 0,
          apiKey: 'bad\nkey',
        }),
      /control|newline/i,
    );

    returnModel = 'google/gemma-4-12b-it';
    const trimmedSecretKey = 'trimmed-secret-key-0123456789abcdef';
    const authServer = createSystemOneServer({
      engine: createDecisionEngine({ backend: vllm, usePriorDebiasing: false }),
      modelId: 'google/gemma-4-12b-it',
      listenHost: '127.0.0.1',
      listenPort: 0,
      apiKey: `  ${trimmedSecretKey}  `,
    });
    const authAddr = await authServer.start();
    closers.push(() => authServer.close());

    const trimmedClient = createSystemOneClient({ url: authAddr.url!, apiKey: trimmedSecretKey });
    closers.push(() => trimmedClient.close());
    await assert.rejects(
      () =>
        trimmedClient.evaluate({
          context: null as unknown as { text: string },
          questions: { q: { type: 'boolean', instructions: 'Ok?' } },
        }),
      /context/i,
    );
    const trimmedOk = await trimmedClient.evaluate({
      context: { text: 'Valid local check.' },
      questions: { q: { type: 'boolean', instructions: 'Ok?' } },
    });
    assert.equal(trimmedOk.verdict.status, 'DECIDED');

    // Malformed envelope, non-string verdict.status, and __proto__ answer key rejected fail-closed
    let customPayload: unknown = {};
    const badClientSrv = http.createServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(typeof customPayload === 'string' ? customPayload : JSON.stringify(customPayload));
    });
    await new Promise<void>((resolve) => badClientSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => badClientSrv.close(() => resolve())));
    const badClientPort = (badClientSrv.address() as { port: number }).port;
    const badClient = createSystemOneClient({ url: `http://127.0.0.1:${badClientPort}` });
    closers.push(() => badClient.close());

    const reqSample = {
      context: { text: 'Payload validation check.' },
      questions: { q: { type: 'boolean', instructions: 'Ok?' } as const },
    };

    customPayload = { id: 'd-1', object: 'bad.object', model: 'google/gemma-4-12b-it', verdict: {} };
    await assert.rejects(() => badClient.evaluate(reqSample), /malformed/i);

    customPayload = { id: 'd-1', object: 'decision.systemone', model: 'google/gemma-4-12b-it', verdict: null };
    await assert.rejects(() => badClient.evaluate(reqSample), /response\.verdict/i);

    customPayload = {
      id: 'd-1',
      object: 'decision.systemone',
      model: 'google/gemma-4-12b-it',
      verdict: { status: 123, answers: {} },
    };
    await assert.rejects(() => badClient.evaluate(reqSample), /verdict\.status/i);

    customPayload =
      '{"id":"d-1","object":"decision.systemone","model":"google/gemma-4-12b-it","verdict":{"status":"DECIDED","answers":{"__proto__":{"topOption":"yes","probabilities":{"yes":0.9}}}}}';
    await assert.rejects(() => badClient.evaluate(reqSample), /__proto__/i);
  });

  it('Wave 6.5B: createSystemOneClient() propagates AbortSignal to destroy slow HTTP & UDS sockets mid-flight with zero listener leaks', async () => {
    const activeTimers = new Set<ReturnType<typeof setTimeout>>();
    let serverCloseCount = 0;
    const slowListener: http.RequestListener = (req, res) => {
      const timer = setTimeout(() => {
        activeTimers.delete(timer);
        if (!res.writableEnded && !res.destroyed) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ status: 'ok' }));
        }
      }, 5_000);
      activeTimers.add(timer);
      req.on('close', () => {
        clearTimeout(timer);
        activeTimers.delete(timer);
        if (!res.writableEnded) {
          serverCloseCount += 1;
        }
      });
    };

    const httpSrv = http.createServer(slowListener);
    await new Promise<void>((resolve) => httpSrv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(async () => {
      for (const t of activeTimers) clearTimeout(t);
      await new Promise<void>((resolve) => httpSrv.close(() => resolve()));
    });
    const port = (httpSrv.address() as { port: number }).port;

    const udsDir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdecision-sys1-abort-'));
    tempDirs.push(udsDir);
    const sockPath = path.join(udsDir, 'slow-sys1.sock');
    const udsSrv = http.createServer(slowListener);
    await new Promise<void>((resolve) => udsSrv.listen(sockPath, () => resolve()));
    closers.push(() => new Promise<void>((resolve) => udsSrv.close(() => resolve())));

    // 1. Per-call AbortSignal on evaluate() and health() over HTTP
    const httpClient = createSystemOneClient({ baseUrl: `http://127.0.0.1:${port}`, timeoutMs: 10_000 });
    closers.push(() => httpClient.close());
    const evalAc = new AbortController();
    const t0 = performance.now();
    setTimeout(() => evalAc.abort('sys1-eval-abort'), 35);
    await assert.rejects(
      () =>
        httpClient.evaluate(
          {
            context: 'Slow server test.',
            questions: { ok: { type: 'boolean', instructions: 'Approve?' } },
          },
          { signal: evalAc.signal },
        ),
      (err: unknown) =>
        err instanceof Error &&
        err.name === 'AbortError' &&
        (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.ok(performance.now() - t0 < 400);
    assert.equal(getEventListeners(evalAc.signal, 'abort').length, 0);

    const healthAc = new AbortController();
    setTimeout(() => healthAc.abort('sys1-health-abort'), 35);
    await assert.rejects(
      () => httpClient.health({ signal: healthAc.signal }),
      (err: unknown) => (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.equal(getEventListeners(healthAc.signal, 'abort').length, 0);

    // 2. Client-level AbortSignal propagated to UDS evaluate()
    const clientAc = new AbortController();
    const udsClient = createSystemOneClient({
      socketPath: sockPath,
      timeoutMs: 10_000,
      signal: clientAc.signal,
    });
    closers.push(() => udsClient.close());
    setTimeout(() => clientAc.abort('sys1-client-uds-abort'), 35);
    await assert.rejects(
      () =>
        udsClient.evaluate({
          context: 'Slow UDS test.',
          questions: { ok: { type: 'boolean', instructions: 'Approve?' } },
        }),
      (err: unknown) => (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    await new Promise((r) => setTimeout(r, 40));
    assert.ok(serverCloseCount >= 3);
    assert.equal(getEventListeners(clientAc.signal, 'abort').length, 0);
  });

  it('Wave 6.7: createSystemOneServer() cleans up aborted body reads cleanly on premature socket destroy without onError', async () => {
    let onErrorCalls = 0;
    const srv = createSystemOneServer({
      modelId: 'google/gemma-4-E4B-it',
      host: '127.0.0.1',
      port: 0,
      onError: () => {
        onErrorCalls += 1;
      },
      engine: {
        async init() {},
        async reloadArtifacts() {},
        clearPriorCache() {},
        getPriorCacheSize() {
          return 0;
        },
        async evaluate() {
          return {
            status: 'DECIDED',
            abstained: false,
            escalationReason: null,
            language: 'en',
            answers: {
              q: {
                questionId: 'q',
                questionType: 'noul',
                status: 'DECIDED',
                topOption: 'yes',
                confidence: 0.99,
                probabilities: { yes: 0.99, no: 0.01 },
                rawProbabilities: { yes: 0.99, no: 0.01 },
                debiasedLogits: { yes: 2.3, no: -2.3 },
                temperatureUsed: 1,
                abstained: false,
                resolutionPath: 'neural',
                isSingleton: true,
                schemaHash: 'a'.repeat(64),
              },
            },
            ood: {
              checked: false,
              abstained: false,
              distance: 0,
              thresholdTau: Infinity,
              gamma: 0,
            },
            receipt: {
              receiptVersion: 1,
              modelId: 'google/gemma-4-E4B-it',
              language: 'en',
              outputTokens: 0,
              wanEgressBytes: 0,
              promptTokens: 8,
              latencyMs: 1,
              questionHashes: { q: 'a'.repeat(64) },
              priorCacheHits: 0,
              priorCacheMisses: 1,
              receiptSha256: 'b'.repeat(64),
            },
          };
        },
      },
    });

    const addr = await srv.start();
    try {
      const net = await import('node:net');
      await new Promise<void>((resolve, reject) => {
        const sock = net.connect({ host: '127.0.0.1', port: addr.port! }, () => {
          sock.write(
            'POST /v1/systemone HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: 4096\r\n\r\n{"input":"partial',
            () => {
              sock.destroy();
              resolve();
            },
          );
        });
        sock.on('error', reject);
      });

      await new Promise((r) => setTimeout(r, 60));
      assert.equal(onErrorCalls, 0);

      const healthRes = await fetch(`${addr.url}/health`);
      assert.equal(healthRes.status, 200);
      const validRes = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ input: 'Ok', questions: { q: { type: 'noul', instructions: 'Ok?' } } }),
      });
      assert.equal(validRes.status, 200);
    } finally {
      await srv.close();
    }
  });

  it('Wave 10 BYO: accepts Mistral-7B SentencePiece split_digits in vLLM verifyTokenizerSafety while rejecting non-space prefixes & merges', async () => {
    const vllmPayloads: Array<Record<string, unknown>> = [];
    const srv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/tokenize') {
        const p = String(body.prompt ?? '');
        let tokens: number[];
        if (p === '[') {
          tokens = [1501];
        } else if (p === ' ') {
          tokens = [29473]; // SentencePiece ▁ dummy space token
        } else if (p === ' [') {
          tokens = [1501];
        } else if (p === '1') {
          tokens = [29473, 29508]; // ▁ + 1
        } else if (p === '2') {
          tokens = [29473, 29518]; // ▁ + 2
        } else if (p === '[1') {
          tokens = [1501, 29508]; // clean context split
        } else if (p === '[2') {
          tokens = [1501, 29518]; // clean context split
        } else if (p === 'X') {
          tokens = [999, 29555]; // arbitrary non-space 2-token prefix -> MUST FAIL
        } else if (p === '[X') {
          tokens = [1501, 29555];
        } else if (p === '12') {
          tokens = [29473, 29508, 29518]; // multi-token -> MUST FAIL
        } else if (p === '[12') {
          tokens = [1501, 29508, 29518];
        } else if (p === '3') {
          tokens = [29473, 29538];
        } else if (p === '[3' || p === ' [3') {
          tokens = [88888]; // context merge -> MUST FAIL
        } else {
          tokens = [1, 2, 3];
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ tokens }));
        return;
      }
      if (req.method === 'POST' && req.url === '/v1/completions') {
        vllmPayloads.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            usage: { prompt_tokens: 16 },
            choices: [{ logprobs: { top_logprobs: [{ '1': -0.05, '2': -2.8 }] } }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const vllm = createVllmBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'mistralai/Mistral-7B-Instruct-v0.3',
      modelLicense: 'Apache-2.0',
    });
    closers.push(() => vllm.close());
    assert.equal(vllm.slaTier, 'zero_dropout_production');

    const safeRep = await vllm.verifyTokenizerSafety(['1', '2']);
    assert.equal(safeRep.safe, true);
    assert.equal(safeRep.checkedTokens[0]?.singleToken, true);
    assert.equal(safeRep.checkedTokens[0]?.contextSafe, true);
    assert.equal(safeRep.checkedTokens[0]?.tokenId, 29508);
    assert.equal(safeRep.checkedTokens[1]?.tokenId, 29518);

    const passRes = await vllm.scorePass({
      prompt: 'Answer: [',
      gbnfGrammar: 'root ::= "1" | "2"',
      candidateTokens: ['1', '2'],
      questionId: 'mistral_digits_q',
    });
    assert.equal(passRes.tokenLogits['1'], -0.05);
    assert.deepEqual(vllmPayloads.at(-1)?.logprob_token_ids, [29508, 29518]);

    // Negative guards: non-space 2-token prefix, multi-token string, and context merge all fail closed
    const badPrefix = await vllm.verifyTokenizerSafety(['X']);
    assert.equal(badPrefix.safe, false);
    assert.equal(badPrefix.checkedTokens[0]?.singleToken, false);

    const multiTok = await vllm.verifyTokenizerSafety(['12']);
    assert.equal(multiTok.safe, false);
    assert.equal(multiTok.checkedTokens[0]?.contextSafe, false);

    const mergedDigit = await vllm.verifyTokenizerSafety(['3']);
    assert.equal(mergedDigit.safe, false);
    assert.equal(mergedDigit.checkedTokens[0]?.contextSafe, false);
  });

  it('Wave 10 BYO: Ollama adapter defaults to maxLogprobs=20, sends think=false & top_k=0/top_p=1.0, exposes dev_best_effort SLA, and fails closed on dropouts', async () => {
    const generatePayloads: Array<Record<string, unknown>> = [];
    let dropCandidate = false;
    const srv = http.createServer(async (req, res) => {
      const body = await readJsonBody(req);
      if (req.method === 'POST' && req.url === '/api/generate') {
        generatePayloads.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: body.model,
            prompt_eval_count: 22,
            logprobs: [
              {
                token: 'Y',
                logprob: -0.1,
                top_logprobs: dropCandidate
                  ? [{ token: 'Y', logprob: -0.1 }]
                  : [
                      { token: 'Y', logprob: -0.1 },
                      { token: 'N', logprob: -2.4 },
                    ],
              },
            ],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    closers.push(() => new Promise<void>((resolve) => srv.close(() => resolve())));
    const port = (srv.address() as { port: number }).port;

    const ollamaDefault = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'gemma4:12b',
    });
    closers.push(() => ollamaDefault.close());
    assert.equal(ollamaDefault.maxLogprobs, 20);
    assert.equal(ollamaDefault.slaTier, 'dev_best_effort');
    assert.equal(ollamaDefault.recommendedLowDropoutRadixBase, 4);

    const ollamaLowRadix = createOllamaBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'gemma4:12b',
      recommendedRadixBase: 4,
    });
    closers.push(() => ollamaLowRadix.close());
    assert.equal(ollamaLowRadix.recommendedRadixBase, 4);

    assert.throws(
      () =>
        createOllamaBackend({
          baseUrl: `http://127.0.0.1:${port}`,
          modelId: 'gemma4:12b',
          recommendedRadixBase: 25,
        }),
      /recommendedRadixBase/,
    );

    const scored = await ollamaDefault.scorePass({
      prompt: 'Answer: [',
      gbnfGrammar: 'root ::= "Y" | "N"',
      candidateTokens: ['Y', 'N'],
      questionId: 'ollama_w10_q',
    });
    assert.equal(scored.tokenLogits.Y, -0.1);
    const reqBody = generatePayloads[0]!;
    assert.equal(reqBody.raw, true);
    assert.equal(reqBody.think, false);
    assert.equal(reqBody.top_logprobs, 20);
    assert.deepEqual(reqBody.options, { num_predict: 1, temperature: 1.0, top_k: 0, top_p: 1.0 });

    // Missing candidate token fails closed with ERR_MISSING_TOKEN_PROBS (zero synthetic floor)
    dropCandidate = true;
    await assert.rejects(
      () =>
        ollamaDefault.scorePass({
          prompt: 'Answer: [',
          gbnfGrammar: 'root ::= "Y" | "N"',
          candidateTokens: ['Y', 'N'],
          questionId: 'ollama_drop_q',
        }),
      (err: unknown) => err instanceof MissingTokenProbsError && err.code === 'ERR_MISSING_TOKEN_PROBS',
    );
  });

  it('Wave E1: supports native batched vLLM /v1/completions (prompt: string[]), maxSockets >= 64, and Ollama OpenAI-compat temp=1.0', async () => {
    const batchPayloads: Array<{ prompt: unknown; logprob_token_ids?: number[]; logprobs?: number }> = [];
    const singlePayloads: Array<{ prompt: unknown; logprob_token_ids?: number[]; logprobs?: number }> = [];
    const tokMap = new Map<string, number>([
      ['[', 100],
      ['Y', 101],
      ['N', 102],
      ['A', 103],
      ['B', 104],
      ['C', 105],
    ]);
    const logitTable: Record<string, Record<string, number>> = {
      P1: { Y: -0.08, N: -2.6 },
      P2: { Y: -1.9, N: -0.18 },
      P3: { A: -0.3, B: -1.4, C: -2.2 },
    };

    const vllmSrv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          content?: string;
          prompt?: unknown;
          logprobs?: number;
          logprob_token_ids?: number[];
        };
        if (req.url === '/tokenize') {
          const content = typeof body.prompt === 'string' ? body.prompt : (body.content ?? '');
          if (content.length > 1 && content.startsWith('[')) {
            const rest = content.slice(1);
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ tokens: [100, tokMap.get(rest) ?? 999] }));
            return;
          }
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ tokens: [tokMap.get(content) ?? 999] }));
          return;
        }
        if (req.url === '/v1/completions') {
          if (Array.isArray(body.prompt)) {
            batchPayloads.push({
              prompt: body.prompt,
              ...(body.logprob_token_ids !== undefined ? { logprob_token_ids: body.logprob_token_ids } : {}),
              ...(body.logprobs !== undefined ? { logprobs: body.logprobs } : {}),
            });
            // Return choices intentionally out of order with explicit index to verify choice.index alignment
            const choices = body.prompt
              .map((p, idx) => ({
                index: idx,
                text: '',
                logprobs: { top_logprobs: [logitTable[String(p)] ?? {}] },
              }))
              .reverse();
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(
              JSON.stringify({
                model: 'google/gemma-4-12b-it',
                usage: { prompt_tokens: body.prompt.length * 10 },
                choices,
              }),
            );
            return;
          }
          singlePayloads.push({ prompt: body.prompt });
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-12b-it',
              usage: { prompt_tokens: 10 },
              choices: [
                {
                  text: '',
                  logprobs: { top_logprobs: [logitTable[String(body.prompt)] ?? {}] },
                },
              ],
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });
    await new Promise<void>((resolve) => vllmSrv.listen(0, '127.0.0.1', () => resolve()));
    const vllmPort = (vllmSrv.address() as { port: number }).port;

    const ollamaCompatPayloads: Array<Record<string, unknown>> = [];
    const ollamaSrv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
        if (req.url === '/v1/completions') {
          ollamaCompatPayloads.push(body);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'gemma4:12b',
              usage: { prompt_tokens: 8 },
              choices: [{ text: '', logprobs: { top_logprobs: [{ Y: -0.2, N: -1.8 }] } }],
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });
    await new Promise<void>((resolve) => ollamaSrv.listen(0, '127.0.0.1', () => resolve()));
    const ollamaPort = (ollamaSrv.address() as { port: number }).port;

    try {
      const vllm = createVllmBackend({
        baseUrl: `http://127.0.0.1:${vllmPort}`,
        modelId: 'google/gemma-4-12b-it',
        enableNativePromptBatching: true,
        logprobTokenIdsVerified: true,
      });
      try {
        assert.ok(vllm.maxSockets >= 64, `Expected default maxSockets >= 64, got ${vllm.maxSockets}`);
        const reqs = [
          { prompt: 'P1', gbnfGrammar: 'g', candidateTokens: ['Y', 'N'], questionId: 'q1' },
          { prompt: 'P3', gbnfGrammar: 'g', candidateTokens: ['A', 'B', 'C'], questionId: 'q3' },
          { prompt: 'P2', gbnfGrammar: 'g', candidateTokens: ['Y', 'N'], questionId: 'q2' },
        ] as const;
        const batchRes = await vllm.scoreBatch(reqs);
        assert.equal(singlePayloads.length, 0, 'Expected enableNativePromptBatching to avoid single-prompt POSTs');
        assert.equal(batchPayloads.length, 2, 'Expected Y/N and A/B/C groups to batch cleanly into 2 calls');
        assert.deepEqual(batchRes[0]!.tokenLogits, logitTable.P1);
        assert.deepEqual(batchRes[1]!.tokenLogits, logitTable.P3);
        assert.deepEqual(batchRes[2]!.tokenLogits, logitTable.P2);

        const single0 = await vllm.scorePass(reqs[0]);
        assert.deepEqual(batchRes[0]!.tokenLogits, single0.tokenLogits);

        const c1 = compileQuestionPrompt({
          questionId: 'cb1',
          question: { type: 'noul', instructions: 'Approve?' },
          context: { text: 'Case 1' },
          templateFormat: 'gemma_turn',
        });
        const c2 = compileQuestionPrompt({
          questionId: 'cb2',
          question: { type: 'choice', instructions: 'Route?', options: { A: 'Alpha', B: 'Beta', C: 'Gamma' } },
          context: { text: 'Case 2' },
          templateFormat: 'gemma_turn',
        });
        logitTable[c1.prompt] = { Y: -0.11, N: -2.45 };
        logitTable[c2.prompt] = { A: -0.25, B: -1.9, C: -2.7 };
        const singleBefore = singlePayloads.length;
        const batchBefore = batchPayloads.length;
        const compiledBatch = await vllm.scoreCompiledBatch([c1, c2]);
        assert.equal(singlePayloads.length, singleBefore, 'scoreCompiledBatch should not emit single-prompt POSTs');
        assert.equal(batchPayloads.length, batchBefore + 2, 'Expected Y/N and A/B/C compiled prompts to batch into 2 calls');
        const compiledSingle0 = await vllm.scoreQuestion(c1);
        const compiledSingle1 = await vllm.scoreQuestion(c2);
        assert.deepEqual(compiledBatch[0]!.optionKeyLogits, compiledSingle0.optionKeyLogits);
        assert.deepEqual(compiledBatch[0]!.canonicalKeyLogits, compiledSingle0.canonicalKeyLogits);
        assert.deepEqual(compiledBatch[1]!.optionKeyLogits, compiledSingle1.optionKeyLogits);
        assert.deepEqual(compiledBatch[1]!.canonicalKeyLogits, compiledSingle1.canonicalKeyLogits);
      } finally {
        await vllm.close();
      }

      const ollamaCompat = createOllamaBackend({
        baseUrl: `http://127.0.0.1:${ollamaPort}`,
        modelId: 'gemma4:12b',
        useOpenAiCompat: true,
      });
      try {
        await ollamaCompat.scorePass({
          prompt: 'Q: [',
          gbnfGrammar: 'root ::= "Y" | "N"',
          candidateTokens: ['Y', 'N'],
          questionId: 'o1',
        });
        assert.equal(ollamaCompatPayloads.length, 1);
        assert.equal(ollamaCompatPayloads[0]!.temperature, 1.0);
      } finally {
        await ollamaCompat.close();
      }
    } finally {
      await new Promise<void>((resolve) => vllmSrv.close(() => resolve()));
      await new Promise<void>((resolve) => ollamaSrv.close(() => resolve()));
    }
  });
});
