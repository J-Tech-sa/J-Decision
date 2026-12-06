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
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  computeRemainingCotTimeoutMs,
  type CircuitBreakerOptions,
  type LlamaTlsOptions,
  type RetryOn503Options,
} from './uds-http-client.ts';

export interface VllmDecisionBackendOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly modelId: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly maxLogprobs?: number;
  /**
   * Set true ONLY when the upstream vLLM build is verified to honor `logprob_token_ids`
   * on `/v1/completions`; otherwise J-Decision keeps `logprobs` at `maxLogprobs` (default 20)
   * so stock vLLM never drops constrained candidate tokens past rank 5.
   */
  readonly logprobTokenIdsVerified?: boolean;
  readonly timeoutMs?: number;
  readonly maxSockets?: number;
  readonly maxBatchConcurrency?: number;
  readonly enableNativePromptBatching?: boolean;
  readonly maxNativePromptBatchSize?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly headers?: Readonly<Record<string, string>>;
}

export interface VllmTokenizerSafetyCheckedToken {
  readonly token: string;
  readonly tokenId?: number;
  readonly singleToken: boolean;
  readonly contextSafe: boolean;
}

export interface VllmTokenizerSafetyReport {
  readonly modelId: string;
  readonly tokenizeSupported: boolean;
  readonly safe: boolean;
  readonly bracketTokenId?: number;
  readonly checkedTokens: readonly VllmTokenizerSafetyCheckedToken[];
  readonly reason?: string;
}

interface VllmTokenizeResponse {
  readonly tokens?: readonly number[];
}

interface VllmTopLogprobItem {
  readonly token?: string;
  readonly logprob?: number;
}

interface VllmCompletionChoice {
  readonly index?: number;
  readonly text?: string;
  readonly finish_reason?: string | null;
  readonly logprobs?: {
    readonly top_logprobs?: readonly Readonly<Record<string, number>>[];
    readonly content?: readonly {
      readonly top_logprobs?: readonly VllmTopLogprobItem[];
    }[];
  };
}

interface VllmCompletionResponse {
  readonly model?: string;
  readonly usage?: {
    readonly prompt_tokens?: number;
    readonly completion_tokens?: number;
  };
  readonly choices?: readonly VllmCompletionChoice[];
}

export interface VllmDecisionBackend extends DecisionBackend {
  readonly modelId: string;
  readonly maxLogprobs: number;
  readonly maxSockets: number;
  readonly recommendedRadixBase: number;
  readonly slaTier: 'zero_dropout_production';
  readonly client: LlamaUdsHttpClient;
  readonly provenanceStatus: ProvenanceStatus;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  verifyTokenizerSafety(
    tokens?: readonly string[],
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<VllmTokenizerSafetyReport>;
  scorePromptBatch(
    requests: readonly BackendScoreRequest[],
    timeoutOverrideMs?: number,
  ): Promise<readonly BackendScoreResult[]>;
  scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult>;
  scoreCompiledBatch(
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]>;
  close(): Promise<void>;
}

function normalizeLogprob(lp: number): number {
  return Number.isFinite(lp) ? lp : FLOAT32_MIN_LOGPROB;
}

function extractChoiceTokenLogprobs(
  questionId: string,
  choice: VllmCompletionChoice | undefined,
  candidateTokens: readonly string[],
  choiceLabel = 'choices[0]',
): Record<string, number> {
  const lpObj = choice?.logprobs;
  if (lpObj === undefined || lpObj === null) {
    throw new MissingTokenProbsError(questionId, `vLLM response omitted ${choiceLabel}.logprobs.`);
  }

  const tokenMap = new Map<string, number>();

  if (Array.isArray(lpObj.top_logprobs) && lpObj.top_logprobs.length > 0) {
    const step0 = lpObj.top_logprobs[0];
    if (step0 === undefined || typeof step0 !== 'object' || step0 === null) {
      throw new MissingTokenProbsError(questionId, `vLLM ${choiceLabel}.logprobs.top_logprobs[0] is invalid.`);
    }
    for (const [tok, val] of Object.entries(step0)) {
      if (typeof val !== 'number' || Number.isNaN(val)) {
        throw new MissingTokenProbsError(questionId, `Invalid vLLM logprob for token "${tok}".`);
      }
      const lp = normalizeLogprob(val);
      const prev = tokenMap.get(tok);
      if (prev === undefined || lp > prev) {
        tokenMap.set(tok, lp);
      }
    }
  } else if (Array.isArray(lpObj.content) && lpObj.content.length > 0) {
    const step0 = lpObj.content[0];
    const items = step0?.top_logprobs;
    if (!Array.isArray(items) || items.length === 0) {
      throw new MissingTokenProbsError(questionId, `vLLM ${choiceLabel}.logprobs.content[0].top_logprobs is empty.`);
    }
    for (const entry of items) {
      if (typeof entry?.token !== 'string' || typeof entry.logprob !== 'number' || Number.isNaN(entry.logprob)) {
        throw new MissingTokenProbsError(
          questionId,
          `vLLM ${choiceLabel}.logprobs.content[0].top_logprobs contains invalid entry.`,
        );
      }
      const lp = normalizeLogprob(entry.logprob);
      const prev = tokenMap.get(entry.token);
      if (prev === undefined || lp > prev) {
        tokenMap.set(entry.token, lp);
      }
    }
  } else {
    throw new MissingTokenProbsError(questionId, `vLLM response ${choiceLabel} contained no top_logprobs entries.`);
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
      `vLLM top_logprobs omitted constrained candidate tokens [${missing.join(', ')}].`,
    );
  }
  return out;
}

/**
 * Extracts exact candidate token logprobs from vLLM `POST /v1/completions`
 * (`logprob_token_ids` + `max_logprobs = 20`). Fails closed with `MissingTokenProbsError`.
 */
export function extractVllmTokenLogprobs(
  questionId: string,
  response: VllmCompletionResponse,
  candidateTokens: readonly string[],
): Record<string, number> {
  const choice0 = Array.isArray(response.choices) ? response.choices[0] : undefined;
  return extractChoiceTokenLogprobs(questionId, choice0, candidateTokens, 'choices[0]');
}

/**
 * Extracts ordered per-item candidate token logprobs from a native batched vLLM
 * `POST /v1/completions` (`prompt: string[]`) response, aligning `choices[].index`.
 */
export function extractVllmBatchTokenLogprobs(
  requests: ReadonlyArray<{ readonly questionId?: string; readonly candidateTokens: readonly string[] }>,
  response: VllmCompletionResponse,
): Record<string, number>[] {
  if (requests.length === 0) {
    return [];
  }
  const choices = response.choices;
  if (!Array.isArray(choices) || choices.length !== requests.length) {
    const qId = requests[0]?.questionId ?? 'vllm_batch_pass';
    throw new MissingTokenProbsError(
      qId,
      `vLLM batched response returned ${Array.isArray(choices) ? choices.length : 0} choices for ${requests.length} prompts.`,
    );
  }
  const hasExplicitIndices = choices.some((c) => c.index !== undefined);
  const orderedChoices = new Array<VllmCompletionChoice | undefined>(requests.length);
  if (hasExplicitIndices) {
    const seen = new Set<number>();
    for (let i = 0; i < choices.length; i++) {
      const choice = choices[i];
      const idx = choice?.index;
      if (
        typeof idx !== 'number' ||
        !Number.isInteger(idx) ||
        idx < 0 ||
        idx >= requests.length ||
        seen.has(idx)
      ) {
        const qId = requests[0]?.questionId ?? 'vllm_batch_pass';
        throw new MissingTokenProbsError(
          qId,
          `vLLM batched response returned invalid or duplicate choice.index=${String(idx)}.`,
        );
      }
      seen.add(idx);
      orderedChoices[idx] = choice;
    }
  } else {
    for (let i = 0; i < requests.length; i++) {
      orderedChoices[i] = choices[i];
    }
  }
  return requests.map((req, idx) =>
    extractChoiceTokenLogprobs(
      req.questionId ?? `vllm_batch_pass_${idx}`,
      orderedChoices[idx],
      req.candidateTokens,
      `choices[${idx}]`,
    ),
  );
}

async function runBoundedPool<T, R>(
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
 * Drop-in local `vLLM` adapter strictly inside `@j-tech-sa/decision-llama` behind `validateLocalHost`.
 * Enforces Gate J / non-PRC provenance via `verifyModelProvenance`, performs `/tokenize` single-token
 * and `"["`-prefix context-merge verification (`logprob_token_ids`), omits `structured_outputs`
 * for zero-dropout candidate scoring, and supports `radixBase <= 16` two-pass `logSumExp` scoring.
 */
export function createVllmBackend(options: VllmDecisionBackendOptions): VllmDecisionBackend {
  if (typeof options.modelId !== 'string' || options.modelId.trim().length === 0) {
    throw new Error('createVllmBackend requires a non-empty modelId.');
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
    throw new Error(`vLLM maxLogprobs must be an integer in [2, 20] (got ${String(maxLogprobs)}).`);
  }
  const maxBatchConcurrency = options.maxBatchConcurrency ?? 8;
  if (!Number.isInteger(maxBatchConcurrency) || maxBatchConcurrency < 1) {
    throw new Error(`vLLM maxBatchConcurrency must be an integer >= 1 (got ${String(maxBatchConcurrency)}).`);
  }
  const maxSockets = options.maxSockets ?? Math.max(64, maxBatchConcurrency);
  if (!Number.isInteger(maxSockets) || maxSockets < 1) {
    throw new Error(`vLLM maxSockets must be an integer >= 1 (got ${String(maxSockets)}).`);
  }
  const enableNativePromptBatching = options.enableNativePromptBatching === true;
  const maxNativePromptBatchSize = options.maxNativePromptBatchSize ?? 32;
  if (!Number.isInteger(maxNativePromptBatchSize) || maxNativePromptBatchSize < 1) {
    throw new Error(
      `vLLM maxNativePromptBatchSize must be an integer >= 1 (got ${String(maxNativePromptBatchSize)}).`,
    );
  }
  const recommendedRadixBase = Math.min(16, maxLogprobs);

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
    maxSockets,
    ...(options.tls !== undefined ? { tls: options.tls } : {}),
    ...(options.retryOn503 !== undefined ? { retryOn503: options.retryOn503 } : {}),
    ...(options.circuitBreaker !== undefined ? { circuitBreaker: options.circuitBreaker } : {}),
    ...(options.headers !== undefined ? { headers: options.headers } : {}),
    backendLabel: 'vLLM',
  });

  interface SharedAbortableTask<T> {
    readonly promise: Promise<T>;
    readonly controller: AbortController;
    activeWaiters: number;
    settled: boolean;
  }

  let tokenizeSupported: boolean | undefined;
  let cachedBracketTokenId: number | undefined;
  let cachedSpacedBracketTokenId: number | null | undefined;
  let cachedDummySpaceTokenId: number | null | undefined;
  let bracketInitTask: SharedAbortableTask<VllmTokenizerSafetyReport | undefined> | undefined;
  let spacedBracketInitTask: SharedAbortableTask<number | null> | undefined;
  let dummySpaceInitTask: SharedAbortableTask<number | null> | undefined;
  const checkedTokenCache = new Map<string, VllmTokenizerSafetyCheckedToken>();
  const pendingTokenChecks = new Map<string, SharedAbortableTask<VllmTokenizerSafetyCheckedToken>>();

  const createTokenizeAbortError = (): Error & { code: string } => {
    const err = new Error('vLLM /tokenize request aborted by caller.') as Error & { code: string };
    err.name = 'AbortError';
    err.code = 'ERR_REQUEST_ABORTED';
    return err;
  };

  const awaitSharedTask = <T>(
    task: SharedAbortableTask<T>,
    signal?: AbortSignal,
  ): Promise<T> => {
    if (signal?.aborted) {
      return Promise.reject(createTokenizeAbortError());
    }
    task.activeWaiters += 1;
    if (signal === undefined) {
      return task.promise.finally(() => {
        task.activeWaiters = Math.max(0, task.activeWaiters - 1);
      });
    }
    return new Promise<T>((resolve, reject) => {
      let done = false;
      const releaseWaiter = (didAbort: boolean): void => {
        if (done) {
          return;
        }
        done = true;
        signal.removeEventListener('abort', onAbort);
        task.activeWaiters = Math.max(0, task.activeWaiters - 1);
        if (didAbort && !task.settled && task.activeWaiters === 0) {
          task.controller.abort(signal.reason);
        }
      };
      const onAbort = (): void => {
        releaseWaiter(true);
        reject(createTokenizeAbortError());
      };
      signal.addEventListener('abort', onAbort, { once: true });
      task.promise.then(
        (val) => {
          releaseWaiter(false);
          resolve(val);
        },
        (err) => {
          releaseWaiter(false);
          reject(err);
        },
      );
    });
  };

  const callTokenize = async (
    prompt: string,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<readonly number[]> => {
    const resp = await client.postJson<VllmTokenizeResponse>(
      '/tokenize',
      {
        model: options.modelId,
        prompt,
        add_special_tokens: false,
      },
      timeoutMs ?? options.timeoutMs,
      signal,
    );
    return Array.isArray(resp.tokens) ? resp.tokens : [];
  };

  const ensureBracketToken = async (
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<VllmTokenizerSafetyReport | undefined> => {
    if (tokenizeSupported === false) {
      return {
        modelId: options.modelId,
        tokenizeSupported: false,
        safe: true,
        checkedTokens: [],
        reason: 'Server does not expose /tokenize; skipped context-merge check.',
      };
    }
    if (cachedBracketTokenId !== undefined) {
      return undefined;
    }
    if (signal?.aborted) {
      throw createTokenizeAbortError();
    }
    if (bracketInitTask !== undefined && !bracketInitTask.controller.signal.aborted) {
      return awaitSharedTask(bracketInitTask, signal);
    }
    const controller = new AbortController();
    const task: SharedAbortableTask<VllmTokenizerSafetyReport | undefined> = {
      controller,
      activeWaiters: 0,
      settled: false,
      promise: (async (): Promise<VllmTokenizerSafetyReport | undefined> => {
        let bracketTokens: readonly number[];
        try {
          bracketTokens = await callTokenize('[', timeoutMs, controller.signal);
        } catch (err) {
          if (
            err instanceof LlamaServerHttpError &&
            (err.statusCode === 404 || err.statusCode === 405 || err.statusCode === 501)
          ) {
            tokenizeSupported = false;
            return {
              modelId: options.modelId,
              tokenizeSupported: false,
              safe: true,
              checkedTokens: [],
              reason: 'Server does not expose /tokenize; skipped context-merge check.',
            };
          }
          throw err;
        }

        tokenizeSupported = true;
        if (bracketTokens.length !== 1 || !Number.isInteger(bracketTokens[0])) {
          return {
            modelId: options.modelId,
            tokenizeSupported: true,
            safe: false,
            checkedTokens: [],
            reason: 'Prompt delimiter "[" did not tokenize to a single token ID.',
          };
        }
        cachedBracketTokenId = bracketTokens[0]!;
        return undefined;
      })().finally(() => {
        task.settled = true;
        if (bracketInitTask === task) {
          bracketInitTask = undefined;
        }
      }),
    };
    // Prevent unhandled rejection when all waiters abort before the cancelled HTTP call settles
    task.promise.catch(() => {});
    bracketInitTask = task;
    return awaitSharedTask(task, signal);
  };

  const ensureSpacedBracketToken = async (
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<number | null> => {
    if (tokenizeSupported === false) {
      return null;
    }
    if (cachedSpacedBracketTokenId !== undefined) {
      return cachedSpacedBracketTokenId;
    }
    if (signal?.aborted) {
      throw createTokenizeAbortError();
    }
    if (spacedBracketInitTask !== undefined && !spacedBracketInitTask.controller.signal.aborted) {
      return awaitSharedTask(spacedBracketInitTask, signal);
    }
    const controller = new AbortController();
    const task: SharedAbortableTask<number | null> = {
      controller,
      activeWaiters: 0,
      settled: false,
      promise: (async (): Promise<number | null> => {
        const spacedBracketTokens = await callTokenize(' [', timeoutMs, controller.signal);
        if (spacedBracketTokens.length === 1 && Number.isInteger(spacedBracketTokens[0])) {
          cachedSpacedBracketTokenId = spacedBracketTokens[0]!;
        } else {
          cachedSpacedBracketTokenId = null;
        }
        return cachedSpacedBracketTokenId;
      })().finally(() => {
        task.settled = true;
        if (spacedBracketInitTask === task) {
          spacedBracketInitTask = undefined;
        }
      }),
    };
    task.promise.catch(() => {});
    spacedBracketInitTask = task;
    return awaitSharedTask(task, signal);
  };

  const ensureDummySpaceToken = async (
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<number | null> => {
    if (tokenizeSupported === false) {
      return null;
    }
    if (cachedDummySpaceTokenId !== undefined) {
      return cachedDummySpaceTokenId;
    }
    if (signal?.aborted) {
      throw createTokenizeAbortError();
    }
    if (dummySpaceInitTask !== undefined && !dummySpaceInitTask.controller.signal.aborted) {
      return awaitSharedTask(dummySpaceInitTask, signal);
    }
    const controller = new AbortController();
    const task: SharedAbortableTask<number | null> = {
      controller,
      activeWaiters: 0,
      settled: false,
      promise: (async (): Promise<number | null> => {
        const spaceTokens = await callTokenize(' ', timeoutMs, controller.signal);
        if (spaceTokens.length === 1 && Number.isInteger(spaceTokens[0])) {
          cachedDummySpaceTokenId = spaceTokens[0]!;
        } else {
          cachedDummySpaceTokenId = null;
        }
        return cachedDummySpaceTokenId;
      })().finally(() => {
        task.settled = true;
        if (dummySpaceInitTask === task) {
          dummySpaceInitTask = undefined;
        }
      }),
    };
    task.promise.catch(() => {});
    dummySpaceInitTask = task;
    return awaitSharedTask(task, signal);
  };

  const checkSingleTokenSafety = async (
    tok: string,
    bracketId: number,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<VllmTokenizerSafetyCheckedToken> => {
    const cached = checkedTokenCache.get(tok);
    if (cached !== undefined) {
      return cached;
    }
    if (signal?.aborted) {
      throw createTokenizeAbortError();
    }
    const existing = pendingTokenChecks.get(tok);
    if (existing !== undefined && !existing.controller.signal.aborted) {
      return awaitSharedTask(existing, signal);
    }
    const controller = new AbortController();
    const task: SharedAbortableTask<VllmTokenizerSafetyCheckedToken> = {
      controller,
      activeWaiters: 0,
      settled: false,
      promise: (async (): Promise<VllmTokenizerSafetyCheckedToken> => {
        const tokTokens = await callTokenize(tok, timeoutMs, controller.signal);
        const rawSingleToken = tokTokens.length === 1 && Number.isInteger(tokTokens[0]);
        let contextSafe = false;
        let resolvedCtxTokenId: number | undefined;

        const ctxTokens = await callTokenize(`[${tok}`, timeoutMs, controller.signal);
        if (ctxTokens.length === 2 && ctxTokens[0] === bracketId && Number.isInteger(ctxTokens[1])) {
          contextSafe = true;
          resolvedCtxTokenId = ctxTokens[1]!;
        } else {
          const spacedBracketId = await ensureSpacedBracketToken(timeoutMs, controller.signal);
          if (spacedBracketId !== null) {
            const spacedCtxTokens = await callTokenize(` [${tok}`, timeoutMs, controller.signal);
            if (
              spacedCtxTokens.length === 2 &&
              spacedCtxTokens[0] === spacedBracketId &&
              Number.isInteger(spacedCtxTokens[1])
            ) {
              contextSafe = true;
              resolvedCtxTokenId = spacedCtxTokens[1]!;
            }
          }
        }

        let singleToken = rawSingleToken;
        if (
          !singleToken &&
          contextSafe &&
          resolvedCtxTokenId !== undefined &&
          tokTokens.length === 2 &&
          tokTokens[1] === resolvedCtxTokenId
        ) {
          // SentencePiece tokenizers with `add_dummy_prefix=true` + `split_digits=true`
          // (e.g. Mistral-7B-Instruct-v0.3) tokenize bare digits as `[dummy_space_id, digit_id]`
          // while contextual `"[1"` cleanly yields `[bracket_id, digit_id]` with zero merge.
          const dummySpaceTokenId = await ensureDummySpaceToken(timeoutMs, controller.signal);
          if (dummySpaceTokenId !== null && tokTokens[0] === dummySpaceTokenId) {
            singleToken = true;
          }
        }

        const tokenId: number | undefined = contextSafe
          ? resolvedCtxTokenId
          : rawSingleToken
            ? tokTokens[0]!
            : undefined;
        const entry: VllmTokenizerSafetyCheckedToken = {
          token: tok,
          ...(tokenId !== undefined ? { tokenId } : {}),
          singleToken,
          contextSafe,
        };
        checkedTokenCache.set(tok, entry);
        return entry;
      })().finally(() => {
        task.settled = true;
        if (pendingTokenChecks.get(tok) === task) {
          pendingTokenChecks.delete(tok);
        }
      }),
    };
    task.promise.catch(() => {});
    pendingTokenChecks.set(tok, task);
    return awaitSharedTask(task, signal);
  };

  const verifyTokenizerSafety = async (
    tokens: readonly string[] = ['Y', 'N', 'A', 'B', '1', '2'],
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<VllmTokenizerSafetyReport> => {
    const bracketFailure = await ensureBracketToken(timeoutMs, signal);
    if (bracketFailure !== undefined) {
      return bracketFailure;
    }

    const bracketId = cachedBracketTokenId!;
    const uniqueTokens: string[] = [];
    const seenTokens = new Set<string>();
    for (const tok of tokens) {
      if (!seenTokens.has(tok)) {
        seenTokens.add(tok);
        uniqueTokens.push(tok);
      }
    }

    const needCheck = uniqueTokens.filter((tok) => !checkedTokenCache.has(tok));
    if (needCheck.length > 0) {
      await runBoundedPool(needCheck, maxBatchConcurrency, (tok) =>
        checkSingleTokenSafety(tok, bracketId, timeoutMs, signal),
      );
    }

    const checkedTokens = tokens.map((tok) => checkedTokenCache.get(tok)!);
    const unsafeTokens = checkedTokens
      .filter((entry) => !entry.singleToken || !entry.contextSafe)
      .map((entry) => entry.token);
    const safe = unsafeTokens.length === 0;

    return {
      modelId: options.modelId,
      tokenizeSupported: true,
      safe,
      bracketTokenId: bracketId,
      checkedTokens,
      ...(!safe
        ? {
            reason: `Candidate tokens [${unsafeTokens.join(', ')}] failed single-token or "["-prefix context-merge check.`,
          }
        : {}),
    };
  };

  const resolveLogprobParams = async (
    request: BackendScoreRequest,
    timeoutOverrideMs?: number,
  ): Promise<{ readonly requestedLogprobs: number; readonly logprobTokenIds?: readonly number[] }> => {
    const qId = request.questionId ?? 'vllm_decision_pass';
    if (request.candidateTokens.length > maxLogprobs) {
      throw new MissingTokenProbsError(
        qId,
        `candidateTokens (${request.candidateTokens.length}) exceeds vLLM maxLogprobs=${maxLogprobs}; use radixBase <= ${recommendedRadixBase}.`,
      );
    }

    let logprobTokenIds: number[] | undefined;
    if (tokenizeSupported !== false) {
      const uncached = request.candidateTokens.filter((tok) => !checkedTokenCache.has(tok));
      if (uncached.length > 0 || cachedBracketTokenId === undefined) {
        const report = await verifyTokenizerSafety(
          uncached,
          timeoutOverrideMs ?? options.timeoutMs,
          request.signal,
        );
        if (report.tokenizeSupported && !report.safe) {
          throw new MissingTokenProbsError(
            qId,
            report.reason ??
              `vLLM tokenizer safety check failed for candidate tokens [${request.candidateTokens.join(', ')}].`,
          );
        }
      }
      if (tokenizeSupported === true) {
        if (cachedBracketTokenId === undefined) {
          throw new MissingTokenProbsError(
            qId,
            'vLLM tokenizer safety check failed: "[" did not tokenize to a single token ID.',
          );
        }
        const resolvedIds: number[] = [];
        const unsafeTokens: string[] = [];
        for (const tok of request.candidateTokens) {
          const entry = checkedTokenCache.get(tok);
          if (
            entry === undefined ||
            !entry.singleToken ||
            !entry.contextSafe ||
            entry.tokenId === undefined
          ) {
            unsafeTokens.push(tok);
          } else {
            resolvedIds.push(entry.tokenId);
          }
        }
        if (unsafeTokens.length > 0) {
          throw new MissingTokenProbsError(
            qId,
            `vLLM tokenizer context-merge check failed for candidate tokens [${unsafeTokens.join(', ')}].`,
          );
        }
        logprobTokenIds = resolvedIds;
      }
    }

    const requestedLogprobs =
      logprobTokenIds !== undefined && options.logprobTokenIdsVerified === true
        ? Math.min(maxLogprobs, Math.max(5, request.candidateTokens.length))
        : maxLogprobs;
    return {
      requestedLogprobs,
      ...(logprobTokenIds !== undefined ? { logprobTokenIds } : {}),
    };
  };

  const scorePass = async (
    request: BackendScoreRequest,
    timeoutOverrideMs?: number,
  ): Promise<BackendScoreResult> => {
    const qId = request.questionId ?? 'vllm_decision_pass';
    const { requestedLogprobs, logprobTokenIds } = await resolveLogprobParams(
      request,
      timeoutOverrideMs,
    );
    const startMs = performance.now();
    const payload = {
      model: options.modelId,
      prompt: request.prompt,
      max_tokens: 1,
      temperature: 0.0,
      logprobs: requestedLogprobs,
      ...(logprobTokenIds !== undefined ? { logprob_token_ids: logprobTokenIds } : {}),
    };
    const resp = await client.postJson<VllmCompletionResponse>(
      '/v1/completions',
      payload,
      timeoutOverrideMs ?? options.timeoutMs,
      request.signal,
    );
    assertRuntimeResponseModelProvenance(resp.model, runtimeProvConfig);
    const tokenLogits = extractVllmTokenLogprobs(qId, resp, request.candidateTokens);
    const latencyMs = Math.max(0, performance.now() - startMs);
    return {
      tokenLogits,
      modelId: resp.model ?? options.modelId,
      promptTokens: Math.max(0, Math.trunc(resp.usage?.prompt_tokens ?? 0)),
      latencyMs,
    };
  };

  const scorePromptBatch = async (
    requests: readonly BackendScoreRequest[],
    timeoutOverrideMs?: number,
  ): Promise<readonly BackendScoreResult[]> => {
    if (requests.length === 0) {
      return [];
    }
    const indexedRequests = requests.map((req, idx) => ({ idx, req }));
    const resolvedItems = await runBoundedPool(indexedRequests, maxBatchConcurrency, async (entry) => ({
      idx: entry.idx,
      req: entry.req,
      params: await resolveLogprobParams(entry.req, timeoutOverrideMs),
    }));

    const groups = new Map<
      string,
      Array<{
        readonly idx: number;
        readonly req: BackendScoreRequest;
        readonly requestedLogprobs: number;
        readonly logprobTokenIds?: readonly number[];
      }>
    >();
    let signalBucket = 0;
    const signalIds = new WeakMap<AbortSignal, number>();
    for (const item of resolvedItems) {
      let sigKey = 'none';
      if (item.req.signal !== undefined) {
        let sid = signalIds.get(item.req.signal);
        if (sid === undefined) {
          signalBucket += 1;
          sid = signalBucket;
          signalIds.set(item.req.signal, sid);
        }
        sigKey = `sig:${sid}`;
      }
      const key = `${item.params.requestedLogprobs}|${item.params.logprobTokenIds?.join(',') ?? 'all'}|${sigKey}`;
      let list = groups.get(key);
      if (list === undefined) {
        list = [];
        groups.set(key, list);
      }
      list.push({
        idx: item.idx,
        req: item.req,
        requestedLogprobs: item.params.requestedLogprobs,
        ...(item.params.logprobTokenIds !== undefined
          ? { logprobTokenIds: item.params.logprobTokenIds }
          : {}),
      });
    }

    const chunks: Array<
      Array<{
        readonly idx: number;
        readonly req: BackendScoreRequest;
        readonly requestedLogprobs: number;
        readonly logprobTokenIds?: readonly number[];
      }>
    > = [];
    for (const group of groups.values()) {
      for (let off = 0; off < group.length; off += maxNativePromptBatchSize) {
        chunks.push(group.slice(off, off + maxNativePromptBatchSize));
      }
    }

    const out = new Array<BackendScoreResult>(requests.length);
    await runBoundedPool(chunks, maxBatchConcurrency, async (chunk) => {
      const startMs = performance.now();
      const first = chunk[0]!;
      const payload = {
        model: options.modelId,
        prompt: chunk.map((entry) => entry.req.prompt),
        max_tokens: 1,
        temperature: 0.0,
        logprobs: first.requestedLogprobs,
        ...(first.logprobTokenIds !== undefined ? { logprob_token_ids: first.logprobTokenIds } : {}),
      };
      const resp = await client.postJson<VllmCompletionResponse>(
        '/v1/completions',
        payload,
        timeoutOverrideMs ?? options.timeoutMs,
        first.req.signal,
      );
      assertRuntimeResponseModelProvenance(resp.model, runtimeProvConfig);
      const batchLogits = extractVllmBatchTokenLogprobs(
        chunk.map((entry, localIdx) => ({
          questionId: entry.req.questionId ?? `vllm_batch_pass_${entry.idx}_${localIdx}`,
          candidateTokens: entry.req.candidateTokens,
        })),
        resp,
      );
      const latencyMs = Math.max(0, performance.now() - startMs);
      const totalPromptTokens = Math.max(0, Math.trunc(resp.usage?.prompt_tokens ?? 0));
      const basePromptTokens = Math.floor(totalPromptTokens / chunk.length);
      const remPromptTokens = totalPromptTokens - basePromptTokens * chunk.length;
      const modelId = resp.model ?? options.modelId;
      for (let j = 0; j < chunk.length; j++) {
        const entry = chunk[j]!;
        out[entry.idx] = {
          tokenLogits: batchLogits[j]!,
          modelId,
          promptTokens: basePromptTokens + (j === 0 ? remPromptTokens : 0),
          latencyMs,
        };
      }
    });
    return out;
  };

  const scoreBatch = async (
    requests: readonly BackendScoreRequest[],
  ): Promise<readonly BackendScoreResult[]> =>
    enableNativePromptBatching
      ? scorePromptBatch(requests)
      : runBoundedPool(requests, maxBatchConcurrency, (req) => scorePass(req));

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
        backendKind: 'vllm',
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
          `Missing Pass 1 vLLM logprob for bucket "${bk}".`,
        );
      }
      return val;
    });
    const bucketLse = logSumExp(bucketRaw);

    const p2Requests: BackendScoreRequest[] = buckets.map((bucket) => ({
      prompt: `${compiled.prompt}${bucket.bucketKey}`,
      gbnfGrammar: bucket.gbnfGrammar,
      candidateTokens: bucket.subTokens,
      questionId: `${compiled.questionId}__b${bucket.bucketIndex}`,
      kind: 'factual',
      passIndex: 2,
    }));
    const p2Results = await scoreBatch(p2Requests);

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
            `Missing Pass 2 vLLM logprob for slot "${slot.fullToken}".`,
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
      backendKind: 'vllm',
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

    const cotResp = await client.postJson<VllmCompletionResponse>(
      '/v1/completions',
      {
        model: options.modelId,
        prompt: parts.prefixBeforeThought,
        max_tokens: thoughtOpts.maxThoughtTokens,
        temperature: 0.0,
        stop: [...stopSeqs],
      },
      reqTimeout,
      thoughtOpts.signal,
    );
    assertRuntimeResponseModelProvenance(cotResp.model, runtimeProvConfig);

    const choice0 = Array.isArray(cotResp.choices) ? cotResp.choices[0] : undefined;
    const thoughtText = typeof choice0?.text === 'string' ? choice0.text.trim() : '';
    const thoughtTokens = Math.max(0, Math.trunc(cotResp.usage?.completion_tokens ?? 0));
    const cotHitCap =
      choice0?.finish_reason === 'length' || thoughtTokens >= thoughtOpts.maxThoughtTokens;

    const answerPrompt = assembleThoughtAnswerPrompt(parts, thoughtText);
    const cotPromptTokens = Math.max(0, Math.trunc(cotResp.usage?.prompt_tokens ?? 0));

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
            `Missing Pass 1 vLLM logprob for bucket "${bk}".`,
          );
        }
        return val;
      });
      const bucketLse = logSumExp(bucketRaw);

      const p2Results = await runBoundedPool(buckets, maxBatchConcurrency, (bucket) => {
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
              `Missing Pass 2 vLLM logprob for slot "${slot.fullToken}".`,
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

  const scoreCompiledBatch = async (
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]> => {
    if (compiledQuestions.length === 0) {
      return [];
    }
    if (!enableNativePromptBatching) {
      return runBoundedPool(compiledQuestions, maxBatchConcurrency, (q) => scoreQuestion(q));
    }

    const out = new Array<CompiledQuestionScoreResult>(compiledQuestions.length);
    const singlePassItems: Array<{
      readonly idx: number;
      readonly compiled: CompiledQuestionPrompt;
    }> = [];
    const twoPassItems: Array<{
      readonly idx: number;
      readonly compiled: CompiledQuestionPrompt;
    }> = [];

    for (let i = 0; i < compiledQuestions.length; i += 1) {
      const compiled = compiledQuestions[i]!;
      if (compiled.strategy === 'single_pass_gbnf') {
        singlePassItems.push({ idx: i, compiled });
      } else {
        twoPassItems.push({ idx: i, compiled });
      }
    }

    const singleTask = async (): Promise<void> => {
      if (singlePassItems.length === 0) {
        return;
      }
      const reqs: BackendScoreRequest[] = singlePassItems.map(({ compiled }) => ({
        prompt: compiled.prompt,
        gbnfGrammar: compiled.gbnfGrammar,
        candidateTokens: compiled.tokens,
        questionId: compiled.questionId,
        kind: 'factual',
        passIndex: 1,
      }));
      const results = await scorePromptBatch(reqs);
      for (let i = 0; i < singlePassItems.length; i += 1) {
        const entry = singlePassItems[i]!;
        const res = results[i]!;
        const optionKeyLogits: Record<string, number> = {};
        for (const tok of entry.compiled.tokens) {
          const key = entry.compiled.tokenToOptionKey[tok];
          const logit = res.tokenLogits[tok];
          if (key !== undefined && logit !== undefined) {
            optionKeyLogits[key] = logit;
          }
        }
        out[entry.idx] = {
          canonicalKeyLogits: { ...res.tokenLogits },
          optionKeyLogits,
          promptTokens: res.promptTokens ?? 0,
          backendLatencyMs: res.latencyMs ?? 0,
          backendModelId: res.modelId ?? options.modelId,
          backendKind: 'vllm',
        };
      }
    };

    const twoPassTask = async (): Promise<void> => {
      if (twoPassItems.length === 0) {
        return;
      }
      const resList = await runBoundedPool(twoPassItems, maxBatchConcurrency, (entry) =>
        scoreQuestion(entry.compiled),
      );
      for (let i = 0; i < twoPassItems.length; i += 1) {
        out[twoPassItems[i]!.idx] = resList[i]!;
      }
    };

    await Promise.all([singleTask(), twoPassTask()]);
    return out;
  };

  return {
    modelId: options.modelId,
    maxLogprobs,
    maxSockets,
    recommendedRadixBase,
    slaTier: 'zero_dropout_production' as const,
    client,
    provenanceStatus: provReport.status,
    ...(provReport.attestation !== undefined
      ? { provenanceAttestation: provReport.attestation }
      : {}),
    ...(provReport.resolvedLicense !== undefined
      ? { resolvedLicense: provReport.resolvedLicense }
      : {}),
    verifyTokenizerSafety,
    scorePass: (req) => scorePass(req),
    scoreBatch,
    scorePromptBatch,
    scoreQuestion,
    scoreQuestionWithThought,
    scoreCompiledBatch,
    close: () => client.close(),
  };
}
