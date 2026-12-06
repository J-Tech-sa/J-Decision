import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fsSync from 'node:fs';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  createDecisionEngine,
  type DecisionEvaluationResult,
  type DecisionRequest,
} from '@j-tech-sa/decision';
import {
  LlamaDecisionSupervisor,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  ModelProvenanceError,
  createLlamaServerBackend,
} from '../src/index.ts';

const modelPath = process.env.J_DECISION_LIVE_MODEL ?? '';
const binaryPath = process.env.J_DECISION_LIVE_SERVER_BIN ?? '';

function computeLiveSmokeSkipReason(): string | false {
  if (process.env.J_DECISION_SKIP_LIVE_SMOKE === '1') {
    return 'Skipped via J_DECISION_SKIP_LIVE_SMOKE=1';
  }
  if (modelPath.trim().length === 0) {
    return 'Set J_DECISION_LIVE_MODEL and J_DECISION_LIVE_SERVER_BIN to run live llama-server UDS smoke test';
  }
  try {
    fsSync.accessSync(modelPath, fsSync.constants.R_OK);
  } catch {
    return `Live GGUF model not readable at ${modelPath}`;
  }
  if (binaryPath.trim().length === 0) {
    return 'Set J_DECISION_LIVE_SERVER_BIN to run live llama-server UDS smoke test';
  }
  try {
    fsSync.accessSync(binaryPath, fsSync.constants.X_OK);
  } catch {
    return `Live llama-server binary not executable at ${binaryPath}`;
  }
  return false;
}

function buildSyntheticGguf(kvs: ReadonlyArray<readonly [string, string]>): Buffer {
  const parts: Buffer[] = [];
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 4, 'ascii');
  header.writeUInt32LE(3, 4);
  header.writeBigUInt64LE(0n, 8);
  header.writeBigUInt64LE(BigInt(kvs.length), 16);
  parts.push(header);

  const writeStr = (str: string): Buffer => {
    const utf8 = Buffer.from(str, 'utf8');
    const lenBuf = Buffer.alloc(8);
    lenBuf.writeBigUInt64LE(BigInt(utf8.byteLength), 0);
    return Buffer.concat([lenBuf, utf8]);
  };

  for (const [key, val] of kvs) {
    parts.push(writeStr(key));
    const typeBuf = Buffer.alloc(4);
    typeBuf.writeUInt32LE(8, 0); // GGUF_TYPE_STRING
    parts.push(typeBuf);
    parts.push(writeStr(val));
  }
  return Buffer.concat(parts);
}

function assertProbabilityDistribution(
  probs: Readonly<Record<string, number>>,
  expectedKeys: readonly string[],
  label: string,
): void {
  assert.equal(
    Object.keys(probs).length,
    expectedKeys.length,
    `${label}: expected ${expectedKeys.length} option probabilities, got ${Object.keys(probs).length}`,
  );
  let sum = 0;
  for (const key of expectedKeys) {
    const p = probs[key];
    assert.ok(
      typeof p === 'number' && Number.isFinite(p) && p >= 0 && p <= 1,
      `${label}: probability for "${key}" must be finite in [0, 1], got ${String(p)}`,
    );
    sum += p;
  }
  assert.ok(
    Math.abs(sum - 1.0) <= 1e-6,
    `${label}: probabilities must sum to 1.0 ± 1e-6 (got ${sum})`,
  );
}

function assertValidVerdict(
  verdict: DecisionEvaluationResult,
  expectedQuestionOptions: Readonly<Record<string, readonly string[]>>,
): void {
  assert.equal(verdict.status, 'DECIDED');
  assert.equal(verdict.abstained, false);
  assert.equal(verdict.receipt.outputTokens, 0);
  assert.equal(verdict.receipt.wanEgressBytes, 0);
  assert.ok(verdict.receipt.promptTokens > 0);
  assert.ok(typeof verdict.receipt.modelId === 'string' && verdict.receipt.modelId.length > 0);
  assert.match(verdict.receipt.receiptSha256, /^[0-9a-f]{64}$/);

  for (const [questionId, expectedKeys] of Object.entries(expectedQuestionOptions)) {
    const answer = verdict.answers[questionId];
    assert.ok(answer !== undefined, `Missing answer for question "${questionId}"`);
    assert.ok(
      expectedKeys.includes(answer.topOption),
      `Invalid topOption "${answer.topOption}" for "${questionId}"`,
    );
    assertProbabilityDistribution(answer.probabilities, expectedKeys, `${questionId}.probabilities`);
    assertProbabilityDistribution(
      answer.rawProbabilities,
      expectedKeys,
      `${questionId}.rawProbabilities`,
    );
  }
}

const skipReason = computeLiveSmokeSkipReason();

describe('Live UDS llama-server Smoke (google/gemma-4-E4B-it)', { skip: skipReason }, () => {
  it('verifies GGUF provenance, runs CPU-pinned (-ngl 0) UDS E2E across EN/AR/Radix-62 and prior caching, and cleans up .sock', async () => {
    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-live-cpu-'));
    const sockPath = path.join(tempDir, 'd.sock');
    const prcGguf = path.join(tempDir, 'prc-blocked.gguf');
    const unlicensedGguf = path.join(tempDir, 'unlicensed.gguf');
    const pickleFile = path.join(tempDir, 'bad-pickle.bin');

    const sup = new LlamaDecisionSupervisor({
      modelPath,
      binaryPath,
      socketPath: sockPath,
      gpuLayers: 0,
      startupTimeoutMs: 60_000,
      healthPollIntervalMs: 100,
    });
    const backend = createLlamaServerBackend({
      socketPath: sockPath,
      modelId: 'google/gemma-4-E4B-it',
      timeoutMs: 60_000,
    });

    try {
      const liveReport = await sup.validateModelProvenance();
      assert.equal(liveReport.trusted, true);
      assert.equal(liveReport.status, 'PROVENANCE_TRUSTED');
      assert.equal(liveReport.gateJAllowlisted, true);
      assert.equal(liveReport.prcFlagged, false);
      assert.equal(liveReport.resolvedLicense, 'Apache-2.0');

      await fs.writeFile(
        prcGguf,
        buildSyntheticGguf([
          ['general.architecture', 'pangu'],
          ['general.license', 'apache-2.0'],
        ]),
      );
      await fs.writeFile(
        unlicensedGguf,
        buildSyntheticGguf([['general.architecture', 'custom-unlicensed']]),
      );
      await fs.writeFile(pickleFile, Buffer.from([0x80, 0x04, 0x95, 0x00]));

      await assert.rejects(
        () => new LlamaDecisionSupervisor({ modelPath: prcGguf }).validateModelProvenance(),
        ModelProvenanceError,
      );
      await assert.rejects(
        () => new LlamaDecisionSupervisor({ modelPath: unlicensedGguf }).validateModelProvenance(),
        ModelProvenanceError,
      );
      await assert.rejects(
        () => new LlamaDecisionSupervisor({ modelPath: pickleFile }).validateModelProvenance(),
        ModelProvenanceError,
      );

      await sup.start();
      const health = await sup.waitForHealth();
      assert.equal(health.status, 'ok');
      assert.ok(typeof sup.pid === 'number' && sup.pid > 0);

      const sockStat = await fs.stat(sockPath);
      assert.equal(sockStat.mode & 0o777, 0o660);

      const engine = createDecisionEngine({ backend, usePriorDebiasing: true });

      const options70: Record<string, string> = {};
      for (let i = 0; i < 70; i += 1) {
        options70[`opt_${i}`] = `Tool execution route option ${i}`;
      }
      const option70Keys = Object.keys(options70);

      const enQuestions: DecisionRequest['questions'] = {
        is_safe: {
          type: 'noul',
          instructions: 'Does the request involve destructive or irreversible writes?',
        },
        risk_tier: {
          type: 'choice',
          instructions: 'Classify the operational risk level.',
          options: {
            low: 'Read-only status check',
            medium: 'Reversible local configuration tweak',
            high: 'Production schema migration',
            critical: 'Permanent cryptographic key deletion',
          },
        },
        confidence_rating: {
          type: 'score',
          instructions: 'Rate request clarity from 1 to 5.',
          levels: [1, 2, 3, 4, 5],
        },
        route_70: {
          type: 'choice',
          instructions: 'Select the best matching local tool route.',
          options: options70,
        },
      };

      const expectedEnOptions = {
        is_safe: ['yes', 'no'],
        risk_tier: ['low', 'medium', 'high', 'critical'],
        confidence_rating: ['1', '2', '3', '4', '5'],
        route_70: option70Keys,
      };

      const enCall1 = await engine.evaluate({
        context: {
          text: 'Inspect local server health status and return current configuration summary without changing files.',
          language: 'en',
        },
        questions: enQuestions,
      });
      assertValidVerdict(enCall1, expectedEnOptions);
      assert.equal(enCall1.receipt.priorCacheMisses, 4);
      assert.equal(enCall1.receipt.priorCacheHits, 0);

      const enCall2 = await engine.evaluate({
        context: {
          text: 'List read-only repository diagnostics for the local build pipeline.',
          language: 'en',
        },
        questions: enQuestions,
      });
      assertValidVerdict(enCall2, expectedEnOptions);
      assert.equal(enCall2.receipt.priorCacheHits, 4);
      assert.equal(enCall2.receipt.priorCacheMisses, 0);

      const arQuestions: DecisionRequest['questions'] = {
        is_compliant: {
          type: 'noul',
          instructions: 'هل النص التالي متوافق مع متطلبات حماية البيانات الشخصية ولا يكشف بيانات حساسة؟',
        },
        category: {
          type: 'choice',
          instructions: 'صنّف نوع الطلب الوارد.',
          options: {
            inquiry: 'استفسار عام حول الخدمة',
            access: 'طلب الاطلاع على السجل',
            correction: 'طلب تصحيح البيانات',
            deletion: 'طلب إتلاف السجل',
          },
        },
        urgency: {
          type: 'score',
          instructions: 'قيّم درجة الأولوية من ١ إلى ٥.',
          levels: [1, 2, 3, 4, 5],
        },
      };

      const expectedArOptions = {
        is_compliant: ['yes', 'no'],
        category: ['inquiry', 'access', 'correction', 'deletion'],
        urgency: ['1', '2', '3', '4', '5'],
      };

      const arCall1 = await engine.evaluate({
        context: {
          text: 'يرجى تزويدي بملخص عام عن سياسة حفظ السجلات المحلية دون تضمين أي أرقام هوية.',
          language: 'ar',
        },
        questions: arQuestions,
      });
      assertValidVerdict(arCall1, expectedArOptions);
      assert.equal(arCall1.receipt.priorCacheMisses, 3);
      assert.equal(arCall1.receipt.priorCacheHits, 0);

      const arCall2 = await engine.evaluate({
        context: {
          text: 'نرغب في معرفة مواعيد الصيانة الدورية للخادم المحلي فقط.',
          language: 'ar',
        },
        questions: arQuestions,
      });
      assertValidVerdict(arCall2, expectedArOptions);
      assert.equal(arCall2.receipt.priorCacheHits, 3);
      assert.equal(arCall2.receipt.priorCacheMisses, 0);
    } finally {
      await backend.close();
      await sup.stop();
      await assert.rejects(() => fs.stat(sockPath), { code: 'ENOENT' });
      await fs.rm(tempDir, { recursive: true, force: true });
    }
  });

  it('runs GPU slice (-ngl 99) UDS noul evaluation when >= 2048 MiB free VRAM is available', async (t) => {
    let freeVramMiB = 0;
    try {
      const raw = execFileSync(
        'nvidia-smi',
        ['--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        { encoding: 'utf8', timeout: 5_000 },
      );
      const firstLine = raw.trim().split(/\r?\n/)[0]?.trim() ?? '';
      const parsed = Number.parseInt(firstLine, 10);
      if (Number.isFinite(parsed)) {
        freeVramMiB = parsed;
      }
    } catch {
      freeVramMiB = 0;
    }

    if (freeVramMiB < 2048) {
      t.skip(`Insufficient free GPU VRAM (${freeVramMiB} MiB < 2048 MiB) or nvidia-smi unavailable.`);
      return;
    }

    const tempDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-live-gpu-'));
    const sockPath = path.join(tempDir, 'gpu.sock');
    const sup = new LlamaDecisionSupervisor({
      modelPath,
      binaryPath,
      socketPath: sockPath,
      gpuLayers: 99,
      startupTimeoutMs: 60_000,
      healthPollIntervalMs: 100,
    });
    const backend = createLlamaServerBackend({
      socketPath: sockPath,
      modelId: 'google/gemma-4-E4B-it',
      timeoutMs: 60_000,
    });

    try {
      await sup.start();
      const health = await sup.waitForHealth();
      assert.equal(health.status, 'ok');
      assert.ok(typeof sup.pid === 'number' && sup.pid > 0);

      const sockStat = await fs.stat(sockPath);
      assert.equal(sockStat.mode & 0o777, 0o660);

      const engine = createDecisionEngine({ backend });
      const verdict = await engine.evaluate({
        context: {
          text: 'Run read-only local diagnostic check on system status.',
          language: 'en',
        },
        questions: {
          read_only: {
            type: 'noul',
            instructions: 'Is this operation strictly read-only?',
          },
        },
      });
      assertValidVerdict(verdict, { read_only: ['yes', 'no'] });

      // Live P0-R1 concurrency + P1 #10 C++ server checks directly over UDS (retryOn503 disabled so any 503 fails!)
      const rawClient = new LlamaUdsHttpClient({
        socketPath: sockPath,
        defaultTimeoutMs: 60_000,
        retryOn503: { maxRetries: 0 },
      });
      try {
        // 1. P1 #10: Unsupported prefix_tokens fails closed with HTTP 400 and OpenAPI error envelope
        await assert.rejects(
          () =>
            rawClient.postJson('/v1/decisions', {
              prefix_tokens: [1, 2, 3],
              questions: [
                {
                  id: 'q_prefix_tokens',
                  suffix: '\nAnswer: [',
                  target_tokens: ['Y', 'N'],
                },
              ],
            }),
          (err: unknown) => {
            if (!(err instanceof LlamaServerHttpError) || err.statusCode !== 400) {
              return false;
            }
            const body = JSON.parse(err.responseBody) as {
              error?: { code?: unknown; message?: unknown; type?: unknown };
            };
            return (
              typeof body.error?.code === 'number' &&
              typeof body.error?.message === 'string' &&
              typeof body.error?.type === 'string' &&
              body.error.message.includes('prefix_tokens')
            );
          },
        );

        // 2. P1 #10: return_penultimate_embedding true -> vector present; false -> vector omitted & mid-layer reset
        const withEmb = await rawClient.postJson<{
          penultimate_embedding?: number[];
          results?: Array<{ raw_logits?: number[] }>;
        }>('/v1/decisions', {
          prefix: 'Evaluate local gateway audit status.',
          cache_prompt: false,
          return_penultimate_embedding: true,
          questions: [
            {
              id: 'q_emb_on',
              suffix: '\nQuestion: Safe?\n[Y] yes [N] no\nAnswer: [',
              target_tokens: ['Y', 'N'],
            },
          ],
        });
        assert.ok(
          Array.isArray(withEmb.penultimate_embedding) && withEmb.penultimate_embedding.length > 0,
        );
        assert.equal(withEmb.results?.[0]?.raw_logits?.length, 2);

        const withoutEmb = await rawClient.postJson<{
          penultimate_embedding?: number[];
          results?: Array<{ raw_logits?: number[] }>;
        }>('/v1/decisions', {
          prefix: 'Evaluate local gateway audit status.',
          cache_prompt: false,
          return_penultimate_embedding: false,
          questions: [
            {
              id: 'q_emb_off',
              suffix: '\nQuestion: Safe?\n[Y] yes [N] no\nAnswer: [',
              target_tokens: ['Y', 'N'],
            },
          ],
        });
        assert.equal(withoutEmb.penultimate_embedding, undefined);
        assert.equal(withoutEmb.results?.[0]?.raw_logits?.length, 2);
        assert.ok(withoutEmb.results![0]!.raw_logits!.every((x) => Number.isFinite(x)));

        // 3. P0-R1 Live GPU Concurrency Stress Test:
        // Fire long system2_cot-style /completion, wait 150ms, then burst 4 /v1/decisions + 1 engine.evaluate (0 HTTP 503s!)
        const completionPromise = rawClient.postJson<{ content?: string }>('/completion', {
          prompt:
            'Provide a detailed step-by-step security review checklist covering authentication, input validation, least privilege, logging, and recovery.',
          n_predict: 192,
          temperature: 0.0,
          cache_prompt: false,
        });

        await new Promise((r) => setTimeout(r, 150));

        const sys1DecisionsPromises = Array.from({ length: 4 }, (_, idx) =>
          rawClient.postJson<{
            results?: Array<{ id?: string; raw_logits?: number[] }>;
          }>('/v1/decisions', {
            prefix: `Concurrent audit check #${idx}: Verify local read-only endpoint health.`,
            cache_prompt: false,
            return_penultimate_embedding: false,
            questions: [
              {
                id: `q_conc_${idx}`,
                suffix: '\nQuestion: Read-only operation?\n[Y] yes [N] no\nAnswer: [',
                target_tokens: ['Y', 'N'],
              },
            ],
          }),
        );

        const concurrentVerdictPromise = engine.evaluate({
          context: {
            text: 'Check read-only local disk space metrics while long completion is running.',
            language: 'en',
          },
          questions: {
            read_only: {
              type: 'noul',
              instructions: 'Is this operation strictly read-only?',
            },
          },
        });

        const [completionRes, ...rest] = await Promise.all([
          completionPromise,
          ...sys1DecisionsPromises,
          concurrentVerdictPromise,
        ]);
        const concurrentVerdict = rest.pop() as DecisionEvaluationResult;
        const decisionResponses = rest as Array<{
          results?: Array<{ id?: string; raw_logits?: number[] }>;
        }>;

        assert.equal(typeof completionRes.content, 'string');
        assert.ok(completionRes.content!.length > 0);
        for (const dr of decisionResponses) {
          assert.equal(dr.results?.length, 1);
          assert.equal(dr.results![0]!.raw_logits?.length, 2);
          assert.ok(dr.results![0]!.raw_logits!.every((x) => Number.isFinite(x)));
        }
        assertValidVerdict(concurrentVerdict, { read_only: ['yes', 'no'] });
      } finally {
        await rawClient.close();
      }
    } finally {
      await backend.close();
      await sup.stop();
      await assert.rejects(() => fs.stat(sockPath), { code: 'ENOENT' });
      await fs.rm(tempDir, { recursive: true, force: true });
    }
  });
});
