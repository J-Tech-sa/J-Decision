import {
  assembleThoughtAnswerPrompt,
  buildThoughtPromptParts,
  logSumExp,
  type BackendScoreRequest,
  type BackendScoreResult,
  type CompiledQuestionPrompt,
  type DecisionBackend,
  type ProvenanceAttestation,
  type ProvenanceStatus,
  type ThoughtScoreResult,
  type ThoughtScoringOptions,
} from '@j-tech-sa/decision';
import {
  FLOAT32_MIN_LOGPROB,
  MissingTokenProbsError,
  type CompiledQuestionScoreResult,
} from './grammar-scorer.ts';
import {
  assertRuntimeResponseModelProvenance,
  verifyBackendModelProvenance,
  type RuntimeProvenanceConfig,
} from './provenance-guard.ts';
import {
  LlamaUdsHttpClient,
  computeRemainingCotTimeoutMs,
  type CircuitBreakerOptions,
  type LlamaTlsOptions,
  type RetryOn503Options,
} from './uds-http-client.ts';

export interface OllamaDecisionBackendOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly modelId: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  /** Ollama `top_logprobs` cap (`<= 20`; unconstrained by GBNF grammar, so any candidate missing from top-K fails closed). */
  readonly maxLogprobs?: number;
  /** Optional explicit radix base recommendation (integer in `[2, maxLogprobs]`; e.g. `4` for low-dropout `K <= 16` routing). */
  readonly recommendedRadixBase?: number;
  readonly maxBatchConcurrency?: number;
  readonly useOpenAiCompat?: boolean;
  readonly timeoutMs?: number;
  readonly maxSockets?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly headers?: Readonly<Record<string, string>>;
}

interface OllamaTopLogprobItem {
  readonly token?: string;
  readonly logprob?: number;
}

interface OllamaGenerateResponse {
  readonly model?: string;
  readonly response?: string;
  readonly done_reason?: string;
  readonly prompt_eval_count?: number;
  readonly eval_count?: number;
  readonly usage?: {
    readonly prompt_tokens?: number;
    readonly completion_tokens?: number;
  };
  readonly logprobs?: readonly {
    readonly token?: string;
    readonly logprob?: number;
    readonly top_logprobs?: readonly OllamaTopLogprobItem[] | Readonly<Record<string, number>>;
  }[];
  readonly choices?: readonly {
    readonly text?: string;
    readonly finish_reason?: string | null;
    readonly logprobs?: {
      readonly top_logprobs?: readonly Readonly<Record<string, number>>[];
      readonly content?: readonly {
        readonly top_logprobs?: readonly OllamaTopLogprobItem[];
      }[];
    };
  }[];
}

export interface OllamaDecisionBackend extends DecisionBackend {
  readonly modelId: string;
  readonly maxLogprobs: number;
  readonly recommendedRadixBase: number;
  readonly recommendedLowDropoutRadixBase: number;
  readonly slaTier: 'dev_best_effort';
  readonly client: LlamaUdsHttpClient;
  readonly provenanceStatus: ProvenanceStatus;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult>;
  scoreCompiledBatch(
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]>;
  close(): Promise<void>;
}

function normalizeOllamaLogprob(lp: number): number {
  return Number.isFinite(lp) ? lp : FLOAT32_MIN_LOGPROB;
}

/**
 * Extracts exact candidate token logprobs from Ollama v0.12+ `/api/generate`
 * (`logprobs: true, top_logprobs`) or `/v1/completions`. Fails closed via `MissingTokenProbsError`.
 */
export function extractOllamaTokenLogprobs(
  questionId: string,
  response: OllamaGenerateResponse,
  candidateTokens: readonly string[],
): Record<string, number> {
  const tokenMap = new Map<string, number>();

  if (Array.isArray(response.logprobs) && response.logprobs.length > 0) {
    const step0 = response.logprobs[0];
    const top = step0?.top_logprobs;
    if (Array.isArray(top) && top.length > 0) {
      for (const entry of top) {
        if (
          typeof entry?.token !== 'string' ||
          typeof entry.logprob !== 'number' ||
          Number.isNaN(entry.logprob)
        ) {
          throw new MissingTokenProbsError(
            questionId,
            'Ollama logprobs[0].top_logprobs contains an invalid entry.',
          );
        }
        const lp = normalizeOllamaLogprob(entry.logprob);
        const prev = tokenMap.get(entry.token);
        if (prev === undefined || lp > prev) {
          tokenMap.set(entry.token, lp);
        }
      }
    } else if (top !== undefined && typeof top === 'object' && !Array.isArray(top)) {
      for (const [tok, val] of Object.entries(top)) {
        if (typeof val !== 'number' || Number.isNaN(val)) {
          throw new MissingTokenProbsError(questionId, `Invalid Ollama logprob for token "${tok}".`);
        }
        const lp = normalizeOllamaLogprob(val);
        const prev = tokenMap.get(tok);
        if (prev === undefined || lp > prev) {
          tokenMap.set(tok, lp);
        }
      }
    } else {
      throw new MissingTokenProbsError(
        questionId,
        'Ollama response logprobs[0].top_logprobs is missing or empty (requires Ollama v0.12+ logprobs support).',
      );
    }
  } else if (Array.isArray(response.choices) && response.choices.length > 0) {
    const lpObj = response.choices[0]?.logprobs;
    const stepContent = lpObj?.content?.[0]?.top_logprobs;
    const stepMap = lpObj?.top_logprobs?.[0];
    if (Array.isArray(stepContent) && stepContent.length > 0) {
      for (const entry of stepContent) {
        if (
          typeof entry?.token !== 'string' ||
          typeof entry.logprob !== 'number' ||
          Number.isNaN(entry.logprob)
        ) {
          throw new MissingTokenProbsError(questionId, 'Invalid Ollama OpenAI-compat top_logprobs entry.');
        }
        const lp = normalizeOllamaLogprob(entry.logprob);
        const prev = tokenMap.get(entry.token);
        if (prev === undefined || lp > prev) {
          tokenMap.set(entry.token, lp);
        }
      }
    } else if (stepMap !== undefined && typeof stepMap === 'object' && stepMap !== null) {
      for (const [tok, val] of Object.entries(stepMap)) {
        if (typeof val !== 'number' || Number.isNaN(val)) {
          throw new MissingTokenProbsError(questionId, `Invalid Ollama top_logprobs value for "${tok}".`);
        }
        const lp = normalizeOllamaLogprob(val);
        const prev = tokenMap.get(tok);
        if (prev === undefined || lp > prev) {
          tokenMap.set(tok, lp);
        }
      }
    } else {
      throw new MissingTokenProbsError(
        questionId,
        'Ollama OpenAI-compat response omitted logprobs/top_logprobs.',
      );
    }
  } else {
    throw new MissingTokenProbsError(
      questionId,
      'Ollama response omitted logprobs (requires Ollama v0.12+ with logprobs: true).',
    );
  }

  const out: Record<string, number> = {};
  const missing: string[] = [];
  for (const tok of candidateTokens) {
    const val = tokenMap.get(tok);
    if (val === undefined) {
      missing.push(tok);
    } else {
      out[tok] = val;
    }
  }
  if (missing.length > 0) {
    throw new MissingTokenProbsError(
      questionId,
      `Ollama top_logprobs omitted candidate tokens [${missing.join(', ')}].`,
    );
  }
  return out;
}

async function runOllamaBoundedPool<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) {
    return [];
  }
  const out = new Array<R>(items.length);
  const workerCount = Math.min(concurrency, items.length);
  let nextIdx = 0;

  const worker = async (): Promise<void> => {
    while (true) {
      const idx = nextIdx;
      nextIdx += 1;
      if (idx >= items.length) {
        return;
      }
      out[idx] = await fn(items[idx]!);
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  return out;
}

/**
 * Drop-in local `Ollama` v0.12+ adapter strictly inside `@j-tech-sa/decision-llama`
 * behind `validateLocalHost`. Enforces Gate J / non-PRC provenance via `verifyModelProvenance`.
 * Note: Ollama computes unconstrained `top_logprobs <= 20` BEFORE grammar/`format` masking
 * (so passing `format` returns constrained characters outside the top-K distribution); therefore
 * Ollama is a dev/best-effort adapter without `format` wrapping, failing closed via
 * `ERR_MISSING_TOKEN_PROBS` on dropouts, while `llama-server` and `vLLM` provide zero-dropout
 * production SLAs.
 */
export function createOllamaBackend(options: OllamaDecisionBackendOptions): OllamaDecisionBackend {
  if (typeof options.modelId !== 'string' || options.modelId.trim().length === 0) {
    throw new Error('createOllamaBackend requires a non-empty modelId.');
  }
  const provReport = verifyBackendModelProvenance({
    modelId: options.modelId,
    ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
    ...(options.allowNonOsiLicense !== undefined
      ? { allowNonOsiLicense: options.allowNonOsiLicense }
      : {}),
    ...(options.allowUnverifiedLocal !== undefined
      ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
      : {}),
  });
  const runtimeProvConfig: RuntimeProvenanceConfig = {
    modelId: options.modelId.trim(),
    ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
    ...(options.allowNonOsiLicense !== undefined
      ? { allowNonOsiLicense: options.allowNonOsiLicense }
      : {}),
    allowUnverifiedLocal: options.allowUnverifiedLocal === true,
  };
  const maxLogprobs = options.maxLogprobs ?? 20;
  if (!Number.isInteger(maxLogprobs) || maxLogprobs < 2 || maxLogprobs > 20) {
    throw new Error(`Ollama maxLogprobs must be an integer in [2, 20] (got ${String(maxLogprobs)}).`);
  }
  const maxBatchConcurrency = options.maxBatchConcurrency ?? 4;
  if (!Number.isInteger(maxBatchConcurrency) || maxBatchConcurrency < 1) {
    throw new Error(
      `Ollama maxBatchConcurrency must be an integer >= 1 (got ${String(maxBatchConcurrency)}).`,
    );
  }
  const recommendedRadixBase = options.recommendedRadixBase ?? Math.min(16, maxLogprobs);
  if (
    !Number.isInteger(recommendedRadixBase) ||
    recommendedRadixBase < 2 ||
    recommendedRadixBase > maxLogprobs
  ) {
    throw new Error(
      `Ollama recommendedRadixBase must be an integer in [2, ${maxLogprobs}] (got ${String(recommendedRadixBase)}).`,
    );
  }
  const recommendedLowDropoutRadixBase = Math.min(4, maxLogprobs);
  const useOpenAiCompat = options.useOpenAiCompat === true;

  const client = new LlamaUdsHttpClient({
    ...(options.socketPath !== undefined ? { socketPath: options.socketPath } : {}),
    ...(options.baseUrl !== undefined ? { baseUrl: options.baseUrl } : {}),
    ...(options.allowLanLoopbackOverride !== undefined
      ? { allowLanLoopbackOverride: options.allowLanLoopbackOverride }
      : {}),
    ...(options.allowedLanDomains !== undefined
      ? { allowedLanDomains: options.allowedLanDomains }
      : {}),
    ...(options.timeoutMs !== undefined ? { defaultTimeoutMs: options.timeoutMs } : {}),
    ...(options.maxSockets !== undefined ? { maxSockets: options.maxSockets } : {}),
    ...(options.tls !== undefined ? { tls: options.tls } : {}),
    ...(options.retryOn503 !== undefined ? { retryOn503: options.retryOn503 } : {}),
    ...(options.circuitBreaker !== undefined ? { circuitBreaker: options.circuitBreaker } : {}),
    ...(options.headers !== undefined ? { headers: options.headers } : {}),
    backendLabel: 'Ollama',
  });

  const scorePass = async (
    request: BackendScoreRequest,
    timeoutOverrideMs?: number,
  ): Promise<BackendScoreResult> => {
    const qId = request.questionId ?? 'ollama_decision_pass';
    if (request.candidateTokens.length > maxLogprobs) {
      throw new MissingTokenProbsError(
        qId,
        `candidateTokens (${request.candidateTokens.length}) exceeds Ollama top_logprobs=${maxLogprobs}; use radixBase <= ${recommendedRadixBase}.`,
      );
    }
    const startMs = performance.now();
    const endpoint = useOpenAiCompat ? '/v1/completions' : '/api/generate';
    const payload = useOpenAiCompat
      ? {
          model: options.modelId,
          prompt: request.prompt,
          max_tokens: 1,
          temperature: 1.0,
          logprobs: maxLogprobs,
        }
      : {
          model: options.modelId,
          prompt: request.prompt,
          stream: false,
          raw: true,
          think: false,
          logprobs: true,
          top_logprobs: maxLogprobs,
          options: {
            num_predict: 1,
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
          },
        };

    const resp = await client.postJson<OllamaGenerateResponse>(
      endpoint,
      payload,
      timeoutOverrideMs ?? options.timeoutMs,
      request.signal,
    );
    assertRuntimeResponseModelProvenance(resp.model, runtimeProvConfig);
    const tokenLogits = extractOllamaTokenLogprobs(qId, resp, request.candidateTokens);
    const latencyMs = Math.max(0, performance.now() - startMs);
    const promptTokens =
      typeof resp.prompt_eval_count === 'number' && Number.isFinite(resp.prompt_eval_count)
        ? Math.max(0, Math.trunc(resp.prompt_eval_count))
        : Math.max(0, Math.trunc(resp.usage?.prompt_tokens ?? 0));
    return {
      tokenLogits,
      modelId: resp.model ?? options.modelId,
      promptTokens,
      latencyMs,
    };
  };

  const scoreBatch = async (
    requests: readonly BackendScoreRequest[],
  ): Promise<readonly BackendScoreResult[]> =>
    runOllamaBoundedPool(requests, maxBatchConcurrency, (req) => scorePass(req));

  const scoreQuestion = async (
    compiled: CompiledQuestionPrompt,
  ): Promise<CompiledQuestionScoreResult> => {
    const startMs = performance.now();
    if (compiled.strategy === 'single_pass_gbnf') {
      const res = await scorePass({
        prompt: compiled.prompt,
        gbnfGrammar: compiled.gbnfGrammar,
        candidateTokens: compiled.tokens,
        questionId: compiled.questionId,
        kind: 'factual',
        passIndex: 1,
      });
      const optionKeyLogits: Record<string, number> = {};
      for (const tok of compiled.tokens) {
        const key = compiled.tokenToOptionKey[tok];
        const logit = res.tokenLogits[tok];
        if (key !== undefined && logit !== undefined) {
          optionKeyLogits[key] = logit;
        }
      }
      return {
        canonicalKeyLogits: { ...res.tokenLogits },
        optionKeyLogits,
        promptTokens: res.promptTokens ?? 0,
        backendLatencyMs: Math.max(0, performance.now() - startMs),
        backendModelId: res.modelId ?? options.modelId,
        backendKind: 'ollama',
      };
    }

    const buckets = compiled.radixBuckets ?? [];
    if (buckets.length === 0) {
      throw new MissingTokenProbsError(
        compiled.questionId,
        'radix62_two_pass requires non-empty radixBuckets.',
      );
    }
    const bucketKeys = buckets.map((b) => b.bucketKey);
    const p1 = await scorePass({
      prompt: compiled.prompt,
      gbnfGrammar: compiled.gbnfGrammar,
      candidateTokens: bucketKeys,
      questionId: compiled.questionId,
      kind: 'factual',
      passIndex: 1,
    });
    const bucketRaw = bucketKeys.map((bk) => {
      const val = p1.tokenLogits[bk];
      if (val === undefined) {
        throw new MissingTokenProbsError(
          compiled.questionId,
          `Missing Pass 1 Ollama logprob for bucket "${bk}".`,
        );
      }
      return val;
    });
    const bucketLse = logSumExp(bucketRaw);

    const p2Results = await runOllamaBoundedPool(buckets, maxBatchConcurrency, (bucket) =>
      scorePass({
        prompt: `${compiled.prompt}${bucket.bucketKey}`,
        gbnfGrammar: bucket.gbnfGrammar,
        candidateTokens: bucket.subTokens,
        questionId: `${compiled.questionId}__b${bucket.bucketIndex}`,
        kind: 'factual',
        passIndex: 2,
      }),
    );

    let totalTokens = p1.promptTokens ?? 0;
    const canonicalKeyLogits: Record<string, number> = {};
    const optionKeyLogits: Record<string, number> = {};
    for (let b = 0; b < buckets.length; b += 1) {
      const bucket = buckets[b]!;
      const p2 = p2Results[b]!;
      const logPB = bucketRaw[b]! - bucketLse;
      totalTokens += p2.promptTokens ?? 0;
      const slotRaw = bucket.options.map((slot) => {
        const val = p2.tokenLogits[slot.subToken];
        if (val === undefined) {
          throw new MissingTokenProbsError(
            compiled.questionId,
            `Missing Pass 2 Ollama logprob for slot "${slot.fullToken}".`,
          );
        }
        return val;
      });
      const slotLse = logSumExp(slotRaw);
      for (let j = 0; j < bucket.options.length; j += 1) {
        const slot = bucket.options[j]!;
        const joint = logPB + (slotRaw[j]! - slotLse);
        canonicalKeyLogits[slot.fullToken] = joint;
        optionKeyLogits[slot.optionKey] = joint;
      }
    }

    return {
      canonicalKeyLogits,
      optionKeyLogits,
      promptTokens: totalTokens,
      backendLatencyMs: Math.max(0, performance.now() - startMs),
      backendModelId: p1.modelId ?? options.modelId,
      backendKind: 'ollama',
    };
  };

  const scoreQuestionWithThought = async (
    compiled: CompiledQuestionPrompt,
    thoughtOpts: ThoughtScoringOptions,
  ): Promise<ThoughtScoreResult> => {
    const startMs = performance.now();
    const parts = buildThoughtPromptParts(compiled, {
      ...(thoughtOpts.brevityProfile !== undefined
        ? { brevityProfile: thoughtOpts.brevityProfile }
        : {}),
    });
    const stopSeqs =
      thoughtOpts.stopSequences.length > 0 ? thoughtOpts.stopSequences : parts.thoughtStopSequences;
    const reqTimeout = thoughtOpts.timeoutMs ?? options.timeoutMs;
    const endpoint = useOpenAiCompat ? '/v1/completions' : '/api/generate';
    const cotPayload = useOpenAiCompat
      ? {
          model: options.modelId,
          prompt: parts.prefixBeforeThought,
          max_tokens: thoughtOpts.maxThoughtTokens,
          temperature: 0,
          stop: [...stopSeqs],
        }
      : {
          model: options.modelId,
          prompt: parts.prefixBeforeThought,
          stream: false,
          raw: true,
          options: {
            num_predict: thoughtOpts.maxThoughtTokens,
            temperature: 0,
            stop: [...stopSeqs],
          },
        };

    const cotResp = await client.postJson<OllamaGenerateResponse>(
      endpoint,
      cotPayload,
      reqTimeout,
      thoughtOpts.signal,
    );
    assertRuntimeResponseModelProvenance(cotResp.model, runtimeProvConfig);
    const choice0 = Array.isArray(cotResp.choices) ? cotResp.choices[0] : undefined;
    const rawThought = useOpenAiCompat
      ? (choice0?.text ?? '')
      : (cotResp.response ?? '');
    const thoughtText = typeof rawThought === 'string' ? rawThought.trim() : '';
    const thoughtTokens = useOpenAiCompat
      ? Math.max(0, Math.trunc(cotResp.usage?.completion_tokens ?? 0))
      : Math.max(0, Math.trunc(cotResp.eval_count ?? 0));
    const cotHitCap =
      (useOpenAiCompat ? choice0?.finish_reason === 'length' : cotResp.done_reason === 'length') ||
      thoughtTokens >= thoughtOpts.maxThoughtTokens;

    const answerPrompt = assembleThoughtAnswerPrompt(parts, thoughtText);
    const cotPromptTokens = useOpenAiCompat
      ? Math.max(0, Math.trunc(cotResp.usage?.prompt_tokens ?? 0))
      : Math.max(0, Math.trunc(cotResp.prompt_eval_count ?? 0));

    if (compiled.strategy === 'radix62_two_pass') {
      const buckets = compiled.radixBuckets ?? [];
      if (buckets.length === 0) {
        throw new MissingTokenProbsError(
          compiled.questionId,
          'radix62_two_pass requires non-empty radixBuckets.',
        );
      }
      const bucketKeys = buckets.map((b) => b.bucketKey);
      const pass1Timeout = computeRemainingCotTimeoutMs(
        thoughtOpts.timeoutMs,
        startMs,
        options.timeoutMs,
      );
      const p1 = await scorePass(
        {
          prompt: answerPrompt,
          gbnfGrammar: compiled.gbnfGrammar,
          candidateTokens: bucketKeys,
          questionId: compiled.questionId,
          kind: 'factual',
          passIndex: 1,
          ...(thoughtOpts.signal !== undefined ? { signal: thoughtOpts.signal } : {}),
        },
        pass1Timeout,
      );
      const bucketRaw = bucketKeys.map((bk) => {
        const val = p1.tokenLogits[bk];
        if (val === undefined) {
          throw new MissingTokenProbsError(
            compiled.questionId,
            `Missing Pass 1 Ollama logprob for bucket "${bk}".`,
          );
        }
        return val;
      });
      const bucketLse = logSumExp(bucketRaw);

      const p2Results = await runOllamaBoundedPool(buckets, maxBatchConcurrency, (bucket) => {
        const taskTimeout = computeRemainingCotTimeoutMs(
          thoughtOpts.timeoutMs,
          startMs,
          options.timeoutMs,
        );
        return scorePass(
          {
            prompt: `${answerPrompt}${bucket.bucketKey}`,
            gbnfGrammar: bucket.gbnfGrammar,
            candidateTokens: bucket.subTokens,
            questionId: `${compiled.questionId}__b${bucket.bucketIndex}`,
            kind: 'factual',
            passIndex: 2,
            ...(thoughtOpts.signal !== undefined ? { signal: thoughtOpts.signal } : {}),
          },
          taskTimeout,
        );
      });

      let passPromptTokens = p1.promptTokens ?? 0;
      const tokenLogits: Record<string, number> = {};
      for (let b = 0; b < buckets.length; b += 1) {
        const bucket = buckets[b]!;
        const p2 = p2Results[b]!;
        passPromptTokens += p2.promptTokens ?? 0;
        const logPB = bucketRaw[b]! - bucketLse;
        const slotRaw = bucket.options.map((slot) => {
          const val = p2.tokenLogits[slot.subToken];
          if (val === undefined) {
            throw new MissingTokenProbsError(
              compiled.questionId,
              `Missing Pass 2 Ollama logprob for slot "${slot.fullToken}".`,
            );
          }
          return val;
        });
        const slotLse = logSumExp(slotRaw);
        for (let j = 0; j < bucket.options.length; j += 1) {
          const slot = bucket.options[j]!;
          tokenLogits[slot.fullToken] = logPB + (slotRaw[j]! - slotLse);
        }
      }

      return {
        tokenLogits,
        modelId: p1.modelId ?? cotResp.model ?? options.modelId,
        promptTokens: cotPromptTokens > 0 ? cotPromptTokens : passPromptTokens,
        latencyMs: Math.max(0, performance.now() - startMs),
        thoughtText,
        thoughtTokens,
        outputTokens: thoughtTokens,
        cotHitCap,
      };
    }

    const answerTimeout = computeRemainingCotTimeoutMs(
      thoughtOpts.timeoutMs,
      startMs,
      options.timeoutMs,
    );
    const passRes = await scorePass(
      {
        prompt: answerPrompt,
        gbnfGrammar: compiled.gbnfGrammar,
        candidateTokens: compiled.tokens,
        questionId: compiled.questionId,
        kind: 'factual',
        passIndex: 1,
        ...(thoughtOpts.signal !== undefined ? { signal: thoughtOpts.signal } : {}),
      },
      answerTimeout,
    );

    return {
      ...passRes,
      modelId: passRes.modelId ?? cotResp.model ?? options.modelId,
      promptTokens: cotPromptTokens > 0 ? cotPromptTokens : (passRes.promptTokens ?? 0),
      latencyMs: Math.max(0, performance.now() - startMs),
      thoughtText,
      thoughtTokens,
      outputTokens: thoughtTokens,
      cotHitCap,
    };
  };

  return {
    modelId: options.modelId,
    maxLogprobs,
    recommendedRadixBase,
    recommendedLowDropoutRadixBase,
    slaTier: 'dev_best_effort' as const,
    client,
    provenanceStatus: provReport.status,
    ...(provReport.attestation !== undefined
      ? { provenanceAttestation: provReport.attestation }
      : {}),
    ...(provReport.resolvedLicense !== undefined
      ? { resolvedLicense: provReport.resolvedLicense }
      : {}),
    scorePass: (req) => scorePass(req),
    scoreBatch,
    scoreQuestion,
    scoreQuestionWithThought,
    scoreCompiledBatch: (compiledQuestions: readonly CompiledQuestionPrompt[]) =>
      runOllamaBoundedPool(compiledQuestions, maxBatchConcurrency, (q) => scoreQuestion(q)),
    close: () => client.close(),
  };
}
