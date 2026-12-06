import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  buildThoughtPromptParts,
  compileQuestionPrompt,
  createDecisionEngine,
  detectPromptTemplateFromModelId,
  type DecisionBackend,
} from '@j-tech-sa/decision';
import {
  LlamaServerHttpError,
  MissingTokenProbsError,
  SystemOneHttpError,
  createSystemOneClient,
  createSystemOneServer,
} from '../src/index.ts';

describe('Wave 8D: 422/502 error taxonomy, SystemOneHttpError, Accept-Language: ar, domain fix, batch & llama3/allam templates', () => {
  it('maps MissingTokenProbsError -> 422 (non-retryable) and upstream 4xx -> 502 (non-retryable) with Accept-Language: ar bilingual errors', async () => {
    let mode: 'ok' | 'missing_probs' | 'upstream_400' = 'ok';
    const seenContexts: Array<{ text: string; domain?: string }> = [];

    const backend: DecisionBackend = {
      modelId: 'local-wave8d',
      async scorePass(req) {
        if (mode === 'missing_probs') {
          throw new MissingTokenProbsError('q1', 'missing constrained token prob');
        }
        if (mode === 'upstream_400') {
          throw new LlamaServerHttpError(
            400,
            '/completion',
            'SENSITIVE_UPSTREAM_INTERNAL_400_DETAIL',
            'vLLM',
          );
        }
        const tokenLogits: Record<string, number> = {};
        req.candidateTokens.forEach((t, idx) => {
          tokenLogits[t] = idx === 0 ? 3.5 : -2.0;
        });
        return { tokenLogits, modelId: 'local-wave8d', promptTokens: 12, latencyMs: 1 };
      },
    };
    const engine = createDecisionEngine({ backend, modelId: 'local-wave8d' });
    await engine.init();

    const server = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      onVerdict: (_v, _g, req) => {
        if (req !== undefined) {
          seenContexts.push({
            text: req.context.text,
            ...(req.context.domain !== undefined ? { domain: req.context.domain } : {}),
          });
        }
      },
    });
    const addr = await server.start();
    const arClient = createSystemOneClient({
      baseUrl: addr.url!,
      acceptLanguage: 'ar',
      retryOn503: { maxRetries: 1, baseDelayMs: 5, maxDelayMs: 10 },
    });

    try {
      // 1. Fix silent domain drop when context is object WITHOUT domain + top-level shorthand domain is passed
      const okRes = await arClient.evaluate({
        context: { text: 'Wire transfer request for vendor invoice.' },
        domain: 'saudi_banking',
        questions: { q1: { type: 'noul', instructions: 'Approve?' } },
      });
      assert.equal(okRes.verdict.answers.q1?.topOption, 'yes');
      assert.equal(seenContexts[0]?.domain, 'saudi_banking');

      // 2. MissingTokenProbsError -> HTTP 422, non-retryable, no Retry-After, messageAr present
      mode = 'missing_probs';
      const raw422 = await fetch(`${addr.url}/v1/systemone`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept-Language': 'ar-SA,ar;q=0.9,en;q=0.5',
        },
        body: JSON.stringify({
          context: { text: 'Check probs.' },
          questions: { q1: { type: 'noul', instructions: 'Safe?' } },
        }),
      });
      assert.equal(raw422.status, 422);
      assert.equal(raw422.headers.get('retry-after'), null);
      const body422 = (await raw422.json()) as {
        error: { code: string; message: string; messageAr?: string };
      };
      assert.equal(body422.error.code, 'ERR_MISSING_TOKEN_PROBS');
      assert.ok(typeof body422.error.messageAr === 'string' && /[\u0600-\u06FF]/.test(body422.error.messageAr));

      await assert.rejects(
        () =>
          arClient.evaluate({
            context: 'Check probs via SDK.',
            questions: { q1: { type: 'noul', instructions: 'Safe?' } },
          }),
        (err: unknown) =>
          err instanceof SystemOneHttpError &&
          err.statusCode === 422 &&
          err.code === 'ERR_MISSING_TOKEN_PROBS' &&
          err.retryable === false &&
          typeof err.messageAr === 'string' &&
          /[\u0600-\u06FF]/.test(err.messageAr),
      );

      // 3. Deterministic upstream 4xx -> HTTP 502, non-retryable, upstream detail redacted
      mode = 'upstream_400';
      await assert.rejects(
        () =>
          arClient.evaluate({
            context: 'Trigger upstream 400.',
            questions: { q1: { type: 'noul', instructions: 'Safe?' } },
          }),
        (err: unknown) =>
          err instanceof SystemOneHttpError &&
          err.statusCode === 502 &&
          err.code === 'ERR_UPSTREAM_BAD_GATEWAY' &&
          err.retryable === false &&
          !err.responseBody.includes('SENSITIVE_UPSTREAM_INTERNAL_400_DETAIL') &&
          typeof err.messageAr === 'string',
      );
    } finally {
      await arClient.close();
      await server.close();
    }
  });

  it('supports POST /v1/systemone/batch and client.evaluateBatch() with per-item error isolation and bounds', async () => {
    const backend: DecisionBackend = {
      modelId: 'local-wave8d-batch',
      async scorePass(req) {
        if (req.prompt.includes('TRIGGER_422_BATCH')) {
          throw new MissingTokenProbsError('q1', 'forced dropout');
        }
        const tokenLogits: Record<string, number> = {};
        req.candidateTokens.forEach((t, idx) => {
          tokenLogits[t] = idx === 0 ? 2.8 : -1.2;
        });
        return { tokenLogits, modelId: 'local-wave8d-batch', promptTokens: 10, latencyMs: 1 };
      },
    };
    const engine = createDecisionEngine({ backend, modelId: 'local-wave8d-batch' });
    await engine.init();

    const apiKey = 'batch-secret-key-0123456789abcdef0123456789';
    const server = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      apiKey,
      maxBatchItems: 4,
      evaluateGate: () => ({ action: 'allow', reasonCode: 'CLEAR_ALLOW' }),
    });
    const addr = await server.start();
    const client = createSystemOneClient({
      baseUrl: addr.url!,
      apiKey,
      acceptLanguage: 'ar',
    });

    try {
      const batchRes = await client.evaluateBatch([
        {
          context: 'First domestic payment check.',
          domain: 'payments',
          questions: { q1: { type: 'noul', instructions: 'Approve?' } },
        },
        {
          context: 'TRIGGER_422_BATCH second item dropout.',
          questions: { q1: { type: 'noul', instructions: 'Approve?' } },
        },
        {
          context: { text: 'Third item with shorthand domain.' },
          domain: 'compliance',
          questions: {
            q2: {
              type: 'choice',
              instructions: 'Category?',
              options: { a: 'Alpha', b: 'Beta' },
            },
          },
        },
      ]);

      assert.equal(batchRes.object, 'decision.systemone.batch');
      assert.equal(batchRes.results.length, 3);
      assert.equal(batchRes.results[0]?.ok, true);
      if (batchRes.results[0]?.ok) {
        assert.equal(batchRes.results[0].verdict.answers.q1?.topOption, 'yes');
        assert.equal(batchRes.results[0].gate?.action, 'allow');
      }
      assert.equal(batchRes.results[1]?.ok, false);
      if (batchRes.results[1] && !batchRes.results[1].ok) {
        assert.equal(batchRes.results[1].statusCode, 422);
        assert.equal(batchRes.results[1].error.code, 'ERR_MISSING_TOKEN_PROBS');
        assert.ok(typeof batchRes.results[1].error.messageAr === 'string');
      }
      assert.equal(batchRes.results[2]?.ok, true);

      // Exceeding maxBatchItems returns HTTP 400
      await assert.rejects(
        () =>
          client.evaluateBatch(
            Array.from({ length: 5 }, (_, i) => ({
              context: `Item ${i}`,
              questions: { q1: { type: 'noul', instructions: 'Ok?' } },
            })),
          ),
        (err: unknown) => err instanceof SystemOneHttpError && err.statusCode === 400,
      );
    } finally {
      await client.close();
      await server.close();
    }
  });

  it('compiles llama3 and allam prompt templates, auto-detects model IDs, and builds System-2 CoT parts', () => {
    assert.equal(detectPromptTemplateFromModelId('meta-llama/Llama-3.1-8B-Instruct'), 'llama3');
    assert.equal(detectPromptTemplateFromModelId('Llama-3.3-70B-Instruct'), 'llama3');
    assert.equal(detectPromptTemplateFromModelId('HUM-AI/ALLaM-7B-Instruct-preview'), 'allam');
    assert.equal(detectPromptTemplateFromModelId('allam-34b-instruct'), 'allam');

    const llamaCompiled = compileQuestionPrompt({
      questionId: 'q_llama',
      question: { type: 'noul', instructions: 'Approve?' },
      context: { text: 'Test Llama-3 prompt format.' },
      templateFormat: 'llama3',
    });
    assert.ok(llamaCompiled.prompt.startsWith('<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n'));
    assert.ok(llamaCompiled.prompt.includes('<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nAnswer: ['));
    const llamaCot = buildThoughtPromptParts(llamaCompiled, { brevityProfile: 'concise' });
    assert.ok(llamaCot.prefixBeforeThought.includes('<|start_header_id|>system<|end_header_id|>'));
    assert.ok(llamaCot.thoughtStopSequences.includes('<|eot_id|>'));

    const allamCompiled = compileQuestionPrompt({
      questionId: 'q_allam',
      question: { type: 'noul', instructions: 'هل الطلب مقبول؟' },
      context: { text: 'مراجعة فاتورة تجارية محلية.', language: 'ar' },
      templateFormat: 'allam',
    });
    assert.ok(allamCompiled.prompt.startsWith('<s> [INST] '));
    assert.ok(allamCompiled.prompt.endsWith(' [/INST]الإجابة: ['));
    const allamCot = buildThoughtPromptParts(allamCompiled, { brevityProfile: 'concise' });
    assert.ok(allamCot.prefixBeforeThought.includes('<<SYS>>'));
    assert.ok(allamCot.thoughtStopSequences.includes('</s>'));
  });
});
