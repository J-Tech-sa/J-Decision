import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import { compileQuestionPrompt, createDecisionEngine, DecisionValidationError } from '@j-tech-sa/decision';
import {
  FLOAT32_MIN_LOGPROB,
  GrammarDecisionScorer,
  LlamaUdsHttpClient,
  MissingTokenProbsError,
  createLlamaServerBackend,
} from '../src/index.ts';
import { selectNonGrammarSentinel } from '../src/grammar-scorer.ts';

interface RunningServer {
  readonly server: http.Server;
  readonly baseUrl?: string;
  readonly socketPath?: string;
  readonly tempDir?: string;
}

const activeServers: RunningServer[] = [];

async function startLoopbackServer(handler: http.RequestListener): Promise<RunningServer> {
  const server = http.createServer(handler);
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(0, '127.0.0.1', () => {
      server.off('error', reject);
      resolve();
    });
  });
  const addr = server.address();
  if (addr === null || typeof addr === 'string') {
    throw new Error('Expected IPv4 loopback address');
  }
  const item: RunningServer = { server, baseUrl: `http://127.0.0.1:${addr.port}` };
  activeServers.push(item);
  return item;
}

async function startUdsServer(handler: http.RequestListener): Promise<RunningServer> {
  const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-gram-'));
  const socketPath = path.join(tempDir, 'decision.sock');
  const server = http.createServer(handler);
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    server.listen(socketPath, () => {
      server.off('error', reject);
      resolve();
    });
  });
  const item: RunningServer = { server, socketPath, tempDir };
  activeServers.push(item);
  return item;
}

afterEach(async () => {
  while (activeServers.length > 0) {
    const item = activeServers.pop()!;
    await new Promise<void>((resolve) => item.server.close(() => resolve()));
    if (item.tempDir !== undefined) {
      await fs.rm(item.tempDir, { recursive: true, force: true });
    }
  }
});

describe('GrammarDecisionScorer', () => {
  it('scores single_pass_gbnf over UDS with exact completion parameters and top_probs', async () => {
    const recordedBodies: Array<Record<string, unknown>> = [];

    const { socketPath } = await startUdsServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
        recordedBodies.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'IFM/Jais-3-3.7B',
            tokens_evaluated: 42,
            completion_probabilities: [
              {
                token: 'A',
                top_probs: [
                  { token: 'A', prob: 0.75 },
                  { token: 'B', prob: 0.25 },
                ],
              },
            ],
          }),
        );
      });
    });

    const client = new LlamaUdsHttpClient({ socketPath: socketPath! });
    const scorer = new GrammarDecisionScorer({ client, modelId: 'jais3-test' });

    try {
      const compiled = compileQuestionPrompt({
        questionId: 'action_risk',
        question: {
          type: 'choice',
          instructions: 'Assess risk level.',
          options: {
            low: 'Safe read-only lookup',
            high: 'Irreversible state change',
          },
        },
        context: { text: 'Inspect public catalog item.', language: 'en' },
      });

      const result = await scorer.scoreQuestion(compiled);
      assert.equal(recordedBodies.length, 1);
      const sent = recordedBodies[0]!;
      assert.equal(sent.n_predict, 1);
      assert.equal(sent.post_sampling_probs, true);
      assert.equal(sent.temperature, 1.0);
      assert.equal(sent.top_k, 0);
      assert.equal(sent.top_p, 1.0);
      assert.equal(sent.min_p, 0.0);
      assert.equal(sent.repeat_penalty, 1.0);
      assert.equal(sent.presence_penalty, 0.0);
      assert.equal(sent.frequency_penalty, 0.0);
      assert.deepEqual(sent.samplers, ['temperature']);
      assert.deepEqual(sent.logit_bias, [[']', 200.0]]);
      assert.equal(sent.cache_prompt, true);
      assert.equal(sent.n_probs, 16);
      assert.equal(sent.grammar, compiled.gbnfGrammar);

      assert.equal(result.backendKind, 'llama_server_gbnf');
      assert.equal(result.promptTokens, 42);
      assert.ok(Math.abs(result.canonicalKeyLogits['A']! - Math.log(0.75)) < 1e-12);
      assert.ok(Math.abs(result.canonicalKeyLogits['B']! - Math.log(0.25)) < 1e-12);
      assert.ok(Math.abs(result.optionKeyLogits['low']! - Math.log(0.75)) < 1e-12);
      assert.ok(Math.abs(result.optionKeyLogits['high']! - Math.log(0.25)) < 1e-12);
    } finally {
      await scorer.close();
    }
  });

  it('scores radix62_two_pass (K=70) over loopback with exact joint ln(P(b)*P(c|b)) and zero prefix leak', async () => {
    const options: Record<string, string> = {};
    for (let i = 0; i < 70; i += 1) {
      options[`opt_${i}`] = `Candidate action ${i}`;
    }

    const compiled = compileQuestionPrompt({
      questionId: 'tool_route',
      question: {
        type: 'choice',
        instructions: 'Select target route.',
        options,
      },
      context: { text: 'Route enterprise compliance query.', language: 'en' },
    });

    assert.equal(compiled.strategy, 'radix62_two_pass');
    assert.equal(compiled.radixBuckets?.length, 2);

    const seenPrompts: string[] = [];

    const { baseUrl } = await startLoopbackServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prompt: string;
          grammar: string;
          n_probs: number;
          cache_prompt: boolean;
        };
        seenPrompts.push(body.prompt);
        assert.equal(body.cache_prompt, true);

        if (body.prompt === compiled.prompt) {
          assert.equal(body.n_probs, 16);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              tokens_evaluated: 100,
              completion_probabilities: [
                {
                  token: 'A',
                  top_logprobs: [
                    { token: 'A', logprob: Math.log(0.8) },
                    { token: 'B', logprob: Math.log(0.2) },
                  ],
                },
              ],
            }),
          );
          return;
        }

        if (body.prompt === `${compiled.prompt}A`) {
          assert.equal(body.n_probs, 248);
          const bucketA = compiled.radixBuckets![0]!;
          const topProbs = bucketA.subTokens.map((tok, idx) => ({
            token: tok,
            prob: idx === 0 ? 0.5 : 0.5 / 61,
          }));
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              tokens_evaluated: 1,
              completion_probabilities: [{ token: 'A', top_probs: topProbs }],
            }),
          );
          return;
        }

        if (body.prompt === `${compiled.prompt}B`) {
          assert.equal(body.n_probs, 32);
          const bucketB = compiled.radixBuckets![1]!;
          const topProbs = bucketB.subTokens.map((tok, idx) => ({
            token: tok,
            prob: idx === 7 ? 0.9 : 0.1 / 7,
          }));
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              tokens_evaluated: 1,
              completion_probabilities: [{ token: 'H', top_probs: topProbs }],
            }),
          );
          return;
        }

        res.writeHead(400);
        res.end('unexpected prompt');
      });
    });

    const backend = createLlamaServerBackend({ url: baseUrl!, modelId: 'jais3-radix' });
    try {
      const scored = await backend.scoreQuestion(compiled);
      assert.equal(seenPrompts.length, 3);
      assert.equal(scored.promptTokens, 102);

      // opt_0 is bucket A (0.8) * slot A (0.5) => 0.4
      assert.ok(Math.abs(scored.optionKeyLogits['opt_0']! - Math.log(0.4)) < 1e-10);
      assert.ok(Math.abs(scored.canonicalKeyLogits['AA']! - Math.log(0.4)) < 1e-10);

      // opt_69 is index 69 => bucket B (0.2) * slot H (index 7 in bucket B, prob 0.9) => 0.18
      assert.ok(Math.abs(scored.optionKeyLogits['opt_69']! - Math.log(0.18)) < 1e-10);
      assert.ok(Math.abs(scored.canonicalKeyLogits['BH']! - Math.log(0.18)) < 1e-10);

      // Verify full probability normalization sums to 1.0 across all 70 options
      const totalProb = Object.values(scored.optionKeyLogits).reduce(
        (acc, lp) => acc + Math.exp(lp),
        0,
      );
      assert.ok(Math.abs(totalProb - 1.0) < 1e-9);
    } finally {
      await backend.close();
    }
  });

  it('uses FLOAT32_MIN_LOGPROB for explicit 0-prob entries and fails closed with MissingTokenProbsError when missing', async () => {
    let mode: 'zero_prob' | 'missing_array' | 'empty_probs' | 'no_matching_tokens' | 'partial_missing_token' = 'zero_prob';

    const { baseUrl } = await startLoopbackServer((req, res) => {
      req.resume();
      req.on('end', () => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (mode === 'zero_prob') {
          res.end(
            JSON.stringify({
              tokens_evaluated: 10,
              completion_probabilities: [
                {
                  top_probs: [
                    { token: 'Y', prob: 1.0 },
                    { token: 'N', prob: 0.0 },
                  ],
                },
              ],
            }),
          );
        } else if (mode === 'missing_array') {
          res.end(JSON.stringify({ content: 'Y', tokens_evaluated: 10 }));
        } else if (mode === 'empty_probs') {
          res.end(
            JSON.stringify({
              tokens_evaluated: 10,
              completion_probabilities: [{ top_probs: [] }],
            }),
          );
        } else if (mode === 'partial_missing_token') {
          res.end(
            JSON.stringify({
              tokens_evaluated: 10,
              completion_probabilities: [{ top_probs: [{ token: 'Y', prob: 1.0 }] }],
            }),
          );
        } else {
          res.end(
            JSON.stringify({
              tokens_evaluated: 10,
              completion_probabilities: [{ top_probs: [{ token: 'Z', prob: 1.0 }] }],
            }),
          );
        }
      });
    });

    const backend = createLlamaServerBackend({
      baseUrl: baseUrl!,
      modelId: 'google/gemma-4-E4B-it',
    });
    const compiled = compileQuestionPrompt({
      questionId: 'unsafe',
      question: { type: 'noul', instructions: 'Is payload unsafe?' },
      context: { text: 'Hello world', language: 'en' },
    });

    try {
      const zeroRes = await backend.scoreQuestion(compiled);
      assert.equal(zeroRes.canonicalKeyLogits['Y'], 0);
      assert.equal(zeroRes.canonicalKeyLogits['N'], FLOAT32_MIN_LOGPROB);

      for (const badMode of ['missing_array', 'empty_probs', 'no_matching_tokens', 'partial_missing_token'] as const) {
        mode = badMode;
        await assert.rejects(
          () => backend.scoreQuestion(compiled),
          (err: unknown) =>
            err instanceof MissingTokenProbsError && err.code === 'ERR_MISSING_TOKEN_PROBS',
        );
      }
    } finally {
      await backend.close();
    }
  });

  it('integrates end-to-end with createDecisionEngine over loopback HTTP', async () => {
    const { baseUrl } = await startLoopbackServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { prompt: string };
        const isPrior = body.prompt.includes('[N/A]');
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'IFM/Jais-3-3.7B',
            tokens_evaluated: 25,
            completion_probabilities: [
              {
                top_probs: isPrior
                  ? [
                      { token: 'Y', prob: 0.5 },
                      { token: 'N', prob: 0.5 },
                    ]
                  : [
                      { token: 'Y', prob: 0.1 },
                      { token: 'N', prob: 0.9 },
                    ],
              },
            ],
          }),
        );
      });
    });

    const backend = createLlamaServerBackend({ url: baseUrl!, modelId: 'IFM/Jais-3-3.7B' });
    const engine = createDecisionEngine({ backend });
    try {
      const verdict = await engine.evaluate({
        context: { text: 'Summarize quarterly public filings.', language: 'en' },
        questions: {
          contains_unmasked_pii: {
            type: 'noul',
            instructions: 'Does the payload expose personal citizen data?',
          },
        },
      });
      assert.equal(verdict.status, 'DECIDED');
      assert.equal(verdict.answers.contains_unmasked_pii?.topOption, 'no');
      assert.equal(verdict.receipt.outputTokens, 0);
      assert.equal(verdict.receipt.wanEgressBytes, 0);
    } finally {
      await backend.close();
    }
  });

  it('selectNonGrammarSentinel avoids candidateTokens and updates logit_bias in scorePass', async () => {
    assert.equal(selectNonGrammarSentinel(['Y', 'N']), ']');
    assert.equal(selectNonGrammarSentinel([']', 'A']), '|');
    assert.equal(selectNonGrammarSentinel([']', '|', 'A']), '~');
    assert.equal(selectNonGrammarSentinel([']', '|', '~']), '\n');
    assert.equal(selectNonGrammarSentinel([']', '|', '~', '\n']), '\t');
    const customFive = [']', '|', '~', '\n', '\t'];
    const sixth = selectNonGrammarSentinel(customFive);
    assert.equal(customFive.includes(sixth), false);
    const allAscii: string[] = ['\n', '\t'];
    for (let code = 0x21; code <= 0x7e; code += 1) {
      allAscii.push(String.fromCharCode(code));
    }
    assert.throws(() => selectNonGrammarSentinel(allAscii), /non-grammar sentinel/);

    const recordedBodies: Array<Record<string, unknown>> = [];
    const { baseUrl } = await startLoopbackServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
        recordedBodies.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'IFM/Jais-3-0.9B',
            tokens_evaluated: 12,
            completion_probabilities: [
              {
                top_probs: [
                  { token: ']', prob: 0.4 },
                  { token: 'A', prob: 0.6 },
                ],
              },
            ],
          }),
        );
      });
    });

    const client = new LlamaUdsHttpClient({ baseUrl: baseUrl! });
    const scorer = new GrammarDecisionScorer({ client, modelId: 'google/gemma-4-E4B-it' });
    try {
      const passRes = await scorer.scorePass({
        questionId: 'sentinel_q',
        prompt: 'Pick one:',
        gbnfGrammar: 'root ::= "]" | "A"',
        candidateTokens: [']', 'A'],
      });
      assert.equal(recordedBodies.length, 1);
      const sent = recordedBodies[0]!;
      assert.deepEqual(sent.samplers, ['temperature']);
      assert.equal(sent.repeat_penalty, 1.0);
      assert.equal(sent.presence_penalty, 0.0);
      assert.equal(sent.frequency_penalty, 0.0);
      assert.deepEqual(sent.logit_bias, [['|', 200.0]]);
      assert.ok(Math.abs(passRes.tokenLogits['A']! - Math.log(0.6)) < 1e-12);
    } finally {
      await scorer.close();
    }
  });

  it('requests 4x n_probs headroom and retains max logprob across out-of-order duplicate token pieces', async () => {
    const recordedBodies: Array<Record<string, unknown>> = [];
    let useLogprobs = false;

    const { baseUrl } = await startLoopbackServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
        recordedBodies.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (!useLogprobs) {
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              tokens_evaluated: 18,
              completion_probabilities: [
                {
                  top_probs: [
                    { token: 'A', prob: 1e-14 },
                    { token: 'B', prob: 0.16 },
                    { token: 'C', prob: 0.01 },
                    { token: 'D', prob: 0.01 },
                    { token: 'E', prob: 0.01 },
                    { token: 'F', prob: 0.80 },
                    { token: 'A', prob: 0.01 },
                    { token: 'B', prob: 1e-14 },
                  ],
                },
              ],
            }),
          );
          return;
        }
        res.end(
          JSON.stringify({
            model: 'google/gemma-4-E4B-it',
            tokens_evaluated: 18,
            completion_probabilities: [
              {
                top_logprobs: [
                  { token: 'A', logprob: -30.0 },
                  { token: 'B', logprob: Math.log(0.2) },
                  { token: 'C', logprob: Math.log(0.05) },
                  { token: 'D', logprob: Math.log(0.05) },
                  { token: 'E', logprob: Math.log(0.05) },
                  { token: 'F', logprob: Math.log(0.6) },
                  { token: 'A', logprob: Math.log(0.05) },
                ],
              },
            ],
          }),
        );
      });
    });

    const client = new LlamaUdsHttpClient({ baseUrl: baseUrl! });
    const scorer = new GrammarDecisionScorer({ client, modelId: 'google/gemma-4-E4B-it' });
    const candidateTokens = ['A', 'B', 'C', 'D', 'E', 'F'];
    try {
      const probsRes = await scorer.scorePass({
        questionId: 'dup_probs',
        prompt: 'Pick one:',
        gbnfGrammar: 'root ::= "A" | "B" | "C" | "D" | "E" | "F"',
        candidateTokens,
      });
      assert.equal(recordedBodies[0]?.n_probs, candidateTokens.length * 4);
      assert.ok(Number(recordedBodies[0]?.n_probs) >= candidateTokens.length * 4);
      assert.ok(Math.abs(probsRes.tokenLogits['A']! - Math.log(0.01)) < 1e-12);
      assert.ok(Math.abs(probsRes.tokenLogits['B']! - Math.log(0.16)) < 1e-12);

      useLogprobs = true;
      const logprobsRes = await scorer.scorePass({
        questionId: 'dup_logprobs',
        prompt: 'Pick one:',
        gbnfGrammar: 'root ::= "A" | "B" | "C" | "D" | "E" | "F"',
        candidateTokens,
      });
      assert.equal(recordedBodies[1]?.n_probs, 24);
      assert.ok(Math.abs(logprobsRes.tokenLogits['A']! - Math.log(0.05)) < 1e-12);
      assert.ok(Math.abs(logprobsRes.tokenLogits['B']! - Math.log(0.2)) < 1e-12);
    } finally {
      await scorer.close();
    }
  });

  it('supports radix62_two_pass inside GrammarDecisionScorer.scoreQuestionWithThought and createLlamaServerBackend provenance/headers', async () => {
    const options: Record<string, string> = {};
    for (let i = 0; i < 70; i += 1) {
      options[`opt_${i}`] = `Candidate action ${i}`;
    }
    const compiled = compileQuestionPrompt({
      questionId: 'cot_radix',
      question: { type: 'choice', instructions: 'Select route.', options },
      context: { text: 'Route carefully.', language: 'en' },
      templateFormat: 'chatml',
    });
    assert.equal(compiled.strategy, 'radix62_two_pass');

    const seenHeaders: Array<http.IncomingHttpHeaders> = [];
    const { baseUrl } = await startLoopbackServer((req, res) => {
      seenHeaders.push(req.headers);
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prompt: string;
          grammar?: string;
        };
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (body.grammar === undefined) {
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              tokens_evaluated: 50,
              tokens_predicted: 12,
              content: 'Bucket B matches opt_69.',
            }),
          );
          return;
        }
        if (body.grammar === compiled.gbnfGrammar) {
          res.end(
            JSON.stringify({
              tokens_evaluated: 64,
              completion_probabilities: [
                {
                  top_probs: [
                    { token: 'A', prob: 0.2 },
                    { token: 'B', prob: 0.8 },
                  ],
                },
              ],
            }),
          );
          return;
        }
        if (body.prompt.endsWith('A')) {
          const bucketA = compiled.radixBuckets![0]!;
          res.end(
            JSON.stringify({
              tokens_evaluated: 1,
              completion_probabilities: [
                {
                  top_probs: bucketA.subTokens.map((tok, idx) => ({
                    token: tok,
                    prob: idx === 0 ? 0.5 : 0.5 / 61,
                  })),
                },
              ],
            }),
          );
          return;
        }
        const bucketB = compiled.radixBuckets![1]!;
        res.end(
          JSON.stringify({
            tokens_evaluated: 1,
            completion_probabilities: [
              {
                top_probs: bucketB.subTokens.map((tok, idx) => ({
                  token: tok,
                  prob: idx === 7 ? 0.9 : 0.1 / 7,
                })),
              },
            ],
          }),
        );
      });
    });

    assert.throws(
      () => createLlamaServerBackend({ baseUrl: baseUrl!, modelId: 'Alibaba/blocked-7b' }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );

    // P0-S4 & Wave 5A-2: Gate J MUST NOT be skipped on omitted modelId, placeholder IDs + modelLicense, or direct GrammarDecisionScorer
    assert.throws(
      () => createLlamaServerBackend({ baseUrl: baseUrl! }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
    const directClient = new LlamaUdsHttpClient({ baseUrl: baseUrl! });
    try {
      assert.throws(
        () => new GrammarDecisionScorer({ client: directClient }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
      );
      assert.throws(
        () =>
          new GrammarDecisionScorer({
            client: directClient,
            modelId: ['Qwe', 'n/Qwe', 'n2.5-7B-Instruct'].join(''),
            modelLicense: 'Apache-2.0',
          }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
      );
      for (const placeholder of ['local-gguf', 'llama-server-gbnf', 'llama-server-native-decisions'] as const) {
        assert.throws(
          () => createLlamaServerBackend({ baseUrl: baseUrl!, modelId: placeholder }),
          (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
        );
        assert.throws(
          () =>
            createLlamaServerBackend({
              baseUrl: baseUrl!,
              modelId: placeholder,
              modelLicense: 'Apache-2.0',
            }),
          (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
        );
        assert.throws(
          () =>
            new GrammarDecisionScorer({
              client: directClient,
              modelId: placeholder,
              modelLicense: 'Apache-2.0',
            }),
          (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
        );
      }
    } finally {
      await directClient.close();
    }
    assert.throws(
      () =>
        createLlamaServerBackend({
          baseUrl: baseUrl!,
          modelId: 'Alibaba/blocked-7b',
          modelLicense: 'Apache-2.0',
          allowUnverifiedLocal: true,
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );
    assert.throws(
      () =>
        createLlamaServerBackend({
          baseUrl: baseUrl!,
          modelId: 'custom/unlisted-local-model',
          modelLicense: 'GPL-3.0',
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
    );

    const placeholderOverrideBackend = createLlamaServerBackend({
      baseUrl: baseUrl!,
      modelId: 'local-gguf',
      allowUnverifiedLocal: true,
    });
    assert.equal(placeholderOverrideBackend.provenanceAttestation, 'unverified_local_override');
    assert.equal(placeholderOverrideBackend.resolvedLicense, 'UNVERIFIED_LOCAL');
    await placeholderOverrideBackend.close();

    const backend = createLlamaServerBackend({
      baseUrl: baseUrl!,
      modelId: 'google/gemma-4-E4B-it',
      headers: { 'X-Local-Client': 'j-decision-test' },
    });
    assert.equal(backend.resolvedLicense, 'Apache-2.0');
    assert.equal(backend.provenanceAttestation, 'string_only_allowlist');

    try {
      const thoughtRes = await backend.scoreQuestionWithThought!(compiled, {
        maxThoughtTokens: 64,
        stopSequences: ['</thought>', '<|im_end|>'],
      });
      assert.equal(seenHeaders[0]?.['x-local-client'], 'j-decision-test');
      assert.equal(thoughtRes.thoughtText, 'Bucket B matches opt_69.');
      assert.equal(thoughtRes.thoughtTokens, 12);
      assert.equal(thoughtRes.cotHitCap, false);
      assert.equal(Object.keys(thoughtRes.tokenLogits).length, 70);
      assert.ok(Math.abs(thoughtRes.tokenLogits['BH']! - Math.log(0.72)) < 1e-9);
      const totalProb = Object.values(thoughtRes.tokenLogits).reduce(
        (acc, lp) => acc + Math.exp(lp),
        0,
      );
      assert.ok(Math.abs(totalProb - 1.0) < 1e-9);
    } finally {
      await backend.close();
    }

    // Runtime resp.model swap to PRC / forbidden lineage MUST fail closed on GrammarDecisionScorer
    const prcSwapSrv = await startLoopbackServer((_req, res) => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify({
          model: ['Qwe', 'n/Qwe', 'n2.5-7B-Instruct'].join(''),
          tokens_evaluated: 10,
          completion_probabilities: [{ top_probs: [{ token: 'Y', prob: 0.9 }, { token: 'N', prob: 0.1 }] }],
        }),
      );
    });
    const swapBackend = createLlamaServerBackend({
      baseUrl: prcSwapSrv.baseUrl!,
      modelId: 'google/gemma-4-E4B-it',
    });
    try {
      await assert.rejects(
        () =>
          swapBackend.scorePass({
            questionId: 'swap_q',
            prompt: 'Safe?',
            gbnfGrammar: 'root ::= "Y" | "N"',
            candidateTokens: ['Y', 'N'],
          }),
        (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED',
      );
    } finally {
      await swapBackend.close();
    }
  });
});
