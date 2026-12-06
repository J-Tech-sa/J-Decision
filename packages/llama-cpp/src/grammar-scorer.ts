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
  assertRuntimeResponseModelProvenance,
  verifyBackendModelProvenance,
} from './provenance-guard.ts';
import { computeRemainingCotTimeoutMs, type LlamaUdsHttpClient } from './uds-http-client.ts';

/**
 * Float32 minimum log-probability sentinel (`ln(approx 6e-39)`).
 * Used strictly when the server explicitly returns `prob === 0` or `-Infinity` logprob
 * for an option present in `top_probs` / `top_logprobs`. Missing options fail closed.
 */
export const FLOAT32_MIN_LOGPROB = -88.0;

/**
 * Error thrown when `llama-server` omits `completion_probabilities`, `top_probs`,
 * or `top_logprobs` or returns zero expected candidate tokens.
 * Fails closed rather than fabricating synthetic probability floors.
 */
export class MissingTokenProbsError extends Error {
  readonly code = 'ERR_MISSING_TOKEN_PROBS' as const;
  readonly questionId: string;

  constructor(questionId: string, reason: string) {
    super(
      `Missing token probabilities from llama-server for question "${questionId}": ${reason}`,
    );
    this.name = 'MissingTokenProbsError';
    this.questionId = questionId;
  }
}

export interface LlamaCompletionProbEntry {
  readonly token: string;
  readonly prob?: number;
  readonly logprob?: number;
}

export interface LlamaCompletionStep {
  readonly token?: string;
  readonly top_probs?: readonly LlamaCompletionProbEntry[];
  readonly top_logprobs?: readonly LlamaCompletionProbEntry[];
}

export interface LlamaCompletionResponse {
  readonly content?: string;
  readonly model?: string;
  readonly tokens_evaluated?: number;
  readonly tokens_predicted?: number;
  readonly stopped_limit?: boolean;
  readonly stop_type?: string;
  readonly timings?: {
    readonly prompt_n?: number;
    readonly predicted_n?: number;
  };
  readonly completion_probabilities?: readonly LlamaCompletionStep[];
}

export interface CompiledQuestionScoreResult {
  readonly canonicalKeyLogits: Record<string, number>;
  readonly optionKeyLogits: Record<string, number>;
  readonly promptTokens: number;
  readonly backendLatencyMs: number;
  readonly backendModelId: string;
  readonly backendKind: 'llama_server_gbnf' | 'llama_server_native_decisions' | 'vllm' | 'ollama';
  readonly pooledHiddenState?: readonly number[];
}

export interface GrammarDecisionScorerOptions {
  readonly client: LlamaUdsHttpClient;
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly modelSha256?: string;
  readonly loraSha256?: string;
  readonly cachePrompt?: boolean;
  readonly timeoutMs?: number;
}

function extractPromptTokens(resp: LlamaCompletionResponse): number {
  if (typeof resp.tokens_evaluated === 'number' && Number.isFinite(resp.tokens_evaluated)) {
    return Math.max(0, Math.trunc(resp.tokens_evaluated));
  }
  if (
    resp.timings !== undefined &&
    typeof resp.timings.prompt_n === 'number' &&
    Number.isFinite(resp.timings.prompt_n)
  ) {
    return Math.max(0, Math.trunc(resp.timings.prompt_n));
  }
  return 0;
}

/**
 * Extracts per-token log-probabilities strictly from `completion_probabilities[0].top_probs`
 * or `completion_probabilities[0].top_logprobs`. Fails closed with `MissingTokenProbsError`.
 */
export function extractCompletionLogProbs(
  questionId: string,
  response: LlamaCompletionResponse,
  expectedTokens: readonly string[],
): Record<string, number> {
  if (!Array.isArray(response.completion_probabilities) || response.completion_probabilities.length === 0) {
    throw new MissingTokenProbsError(
      questionId,
      'response.completion_probabilities is missing or empty.',
    );
  }

  const step0 = response.completion_probabilities[0];
  if (step0 === undefined || typeof step0 !== 'object') {
    throw new MissingTokenProbsError(questionId, 'completion_probabilities[0] is invalid.');
  }

  const tokenLogProbs = new Map<string, number>();

  if (Array.isArray(step0.top_probs) && step0.top_probs.length > 0) {
    for (const entry of step0.top_probs) {
      if (
        typeof entry?.token !== 'string' ||
        typeof entry.prob !== 'number' ||
        Number.isNaN(entry.prob) ||
        !Number.isFinite(entry.prob) ||
        entry.prob < 0
      ) {
        throw new MissingTokenProbsError(
          questionId,
          'completion_probabilities[0].top_probs contains an invalid entry.',
        );
      }
      const lp = entry.prob > 0 ? Math.log(entry.prob) : FLOAT32_MIN_LOGPROB;
      const prev = tokenLogProbs.get(entry.token);
      if (prev === undefined || lp > prev) {
        tokenLogProbs.set(entry.token, lp);
      }
    }
  } else if (Array.isArray(step0.top_logprobs) && step0.top_logprobs.length > 0) {
    for (const entry of step0.top_logprobs) {
      if (
        typeof entry?.token !== 'string' ||
        typeof entry.logprob !== 'number' ||
        Number.isNaN(entry.logprob)
      ) {
        throw new MissingTokenProbsError(
          questionId,
          'completion_probabilities[0].top_logprobs contains an invalid entry.',
        );
      }
      const lp = Number.isFinite(entry.logprob) ? entry.logprob : FLOAT32_MIN_LOGPROB;
      const prev = tokenLogProbs.get(entry.token);
      if (prev === undefined || lp > prev) {
        tokenLogProbs.set(entry.token, lp);
      }
    }
  } else {
    throw new MissingTokenProbsError(
      questionId,
      'completion_probabilities[0] has neither non-empty top_probs nor non-empty top_logprobs.',
    );
  }

  const out: Record<string, number> = {};
  const missingTokens: string[] = [];

  for (const token of expectedTokens) {
    const found = tokenLogProbs.get(token);
    if (found !== undefined) {
      out[token] = found;
    } else {
      missingTokens.push(token);
    }
  }

  if (missingTokens.length > 0) {
    throw new MissingTokenProbsError(
      questionId,
      `missing constrained token probabilities for [${missingTokens.join(', ')}] in top_probs/top_logprobs.`,
    );
  }

  return out;
}

const SENTINEL_FALLBACK_CANDIDATES = [']', '|', '~', '\n', '\t'] as const;

/**
 * Selects a single non-grammar sentinel symbol absent from `candidateTokens`
 * so `logit_bias` forces `llama-server` optimistic grammar sampling to fall back
 * to exact grammar-first masking and return clean `top_probs` over all candidates.
 */
export function selectNonGrammarSentinel(candidateTokens: readonly string[]): string {
  const used = new Set(candidateTokens);
  for (const sym of SENTINEL_FALLBACK_CANDIDATES) {
    if (!used.has(sym)) {
      return sym;
    }
  }
  for (let code = 0x21; code <= 0x7e; code += 1) {
    const ch = String.fromCharCode(code);
    if (!used.has(ch)) {
      return ch;
    }
  }
  throw new Error('Unable to select a non-grammar sentinel symbol absent from candidateTokens.');
}

/**
 * Constrained GBNF logit scorer calling `llama-server` `POST /completion` with
 * `n_predict: 1`, `post_sampling_probs: true`, and `cache_prompt: true`.
 * Implements `DecisionBackend` (`scorePass`/`scoreBatch`) for `createDecisionEngine`
 * and also provides direct `scoreQuestion` (including 2-pass Radix-62 scoring).
 */
export class GrammarDecisionScorer implements DecisionBackend {
  readonly modelId: string;
  readonly modelSha256?: string;
  readonly loraSha256?: string;
  readonly provenanceStatus: ProvenanceStatus;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;

  private readonly client: LlamaUdsHttpClient;
  private readonly cachePrompt: boolean;
  private readonly timeoutMs?: number;
  private readonly modelLicense?: string;
  private readonly allowNonOsiLicense: boolean;
  private readonly allowUnverifiedLocal: boolean;

  constructor(options: GrammarDecisionScorerOptions) {
    const provReport = verifyBackendModelProvenance({
      ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
      ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
      ...(options.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: options.allowNonOsiLicense }
        : {}),
      ...(options.allowUnverifiedLocal !== undefined
        ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
        : {}),
    });
    this.client = options.client;
    this.modelId = options.modelId?.trim() || 'llama-server-gbnf';
    this.cachePrompt = options.cachePrompt ?? true;
    this.provenanceStatus = provReport.status;
    this.allowNonOsiLicense = options.allowNonOsiLicense ?? false;
    this.allowUnverifiedLocal = options.allowUnverifiedLocal ?? false;
    if (options.modelLicense !== undefined) {
      this.modelLicense = options.modelLicense;
    }
    if (provReport.attestation !== undefined) {
      this.provenanceAttestation = provReport.attestation;
    }
    if (provReport.resolvedLicense !== undefined) {
      this.resolvedLicense = provReport.resolvedLicense;
    }
    if (options.modelSha256 !== undefined) {
      this.modelSha256 = options.modelSha256;
    }
    if (options.loraSha256 !== undefined) {
      this.loraSha256 = options.loraSha256;
    }
    if (options.timeoutMs !== undefined) {
      this.timeoutMs = options.timeoutMs;
    }
  }

  /**
   * Executes one constrained 1-token GBNF scoring pass for `DecisionEngine`.
   */
  async scorePass(
    request: BackendScoreRequest,
    timeoutOverrideMs?: number,
  ): Promise<BackendScoreResult> {
    const startMs = performance.now();
    const resp = await this.requestCompletion(
      request.prompt,
      request.gbnfGrammar,
      request.candidateTokens,
      timeoutOverrideMs,
      request.signal,
    );
    const tokenLogits = extractCompletionLogProbs(
      request.questionId ?? 'decision_pass',
      resp,
      request.candidateTokens,
    );
    const latencyMs = Math.max(0, performance.now() - startMs);
    return {
      tokenLogits,
      modelId: resp.model ?? this.modelId,
      promptTokens: extractPromptTokens(resp),
      latencyMs,
    };
  }

  async scoreBatch(
    requests: readonly BackendScoreRequest[],
    timeoutOverrideMs?: number,
  ): Promise<readonly BackendScoreResult[]> {
    const results: BackendScoreResult[] = [];
    for (const req of requests) {
      results.push(await this.scorePass(req, timeoutOverrideMs));
    }
    return results;
  }

  /**
   * Scores a complete compiled question directly (`single_pass_gbnf` or `radix62_two_pass`).
   */
  async scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult> {
    const startMs = performance.now();

    if (compiled.strategy === 'single_pass_gbnf') {
      const resp = await this.requestCompletion(
        compiled.prompt,
        compiled.gbnfGrammar,
        compiled.tokens,
      );
      const canonicalKeyLogits = extractCompletionLogProbs(
        compiled.questionId,
        resp,
        compiled.tokens,
      );
      const optionKeyLogits: Record<string, number> = {};
      for (const token of compiled.tokens) {
        const optionKey = compiled.tokenToOptionKey[token];
        const logit = canonicalKeyLogits[token];
        if (optionKey !== undefined && logit !== undefined) {
          optionKeyLogits[optionKey] = logit;
        }
      }

      const elapsedMs = Math.max(0, performance.now() - startMs);
      return {
        canonicalKeyLogits,
        optionKeyLogits,
        promptTokens: extractPromptTokens(resp),
        backendLatencyMs: elapsedMs,
        backendModelId: resp.model ?? this.modelId,
        backendKind: 'llama_server_gbnf',
      };
    }

    // Two-pass Radix-62 conditional scoring: ln(P(b) * P(c | b)) = ln P(b) + ln P(c | b)
    const buckets = compiled.radixBuckets;
    if (buckets === undefined || buckets.length === 0) {
      throw new MissingTokenProbsError(
        compiled.questionId,
        'radix62_two_pass strategy requires non-empty radixBuckets.',
      );
    }

    const bucketKeys = buckets.map((b) => b.bucketKey);
    const pass1Resp = await this.requestCompletion(
      compiled.prompt,
      compiled.gbnfGrammar,
      bucketKeys,
    );
    const bucketLogProbs = extractCompletionLogProbs(
      compiled.questionId,
      pass1Resp,
      bucketKeys,
    );

    let totalPromptTokens = extractPromptTokens(pass1Resp);
    let resolvedModelId = pass1Resp.model ?? this.modelId;
    const canonicalKeyLogits: Record<string, number> = {};
    const optionKeyLogits: Record<string, number> = {};

    for (const bucket of buckets) {
      const logPB = bucketLogProbs[bucket.bucketKey];
      if (logPB === undefined) {
        throw new MissingTokenProbsError(
          compiled.questionId,
          `Missing Pass 1 logprob for bucket "${bucket.bucketKey}".`,
        );
      }

      const pass2Prompt = `${compiled.prompt}${bucket.bucketKey}`;
      const pass2Resp = await this.requestCompletion(
        pass2Prompt,
        bucket.gbnfGrammar,
        bucket.subTokens,
      );
      totalPromptTokens += extractPromptTokens(pass2Resp);
      if (pass2Resp.model !== undefined) {
        resolvedModelId = pass2Resp.model;
      }

      const slotLogProbs = extractCompletionLogProbs(
        compiled.questionId,
        pass2Resp,
        bucket.subTokens,
      );

      for (const slot of bucket.options) {
        const logPCGivenB = slotLogProbs[slot.subToken];
        if (logPCGivenB === undefined) {
          throw new MissingTokenProbsError(
            compiled.questionId,
            `Missing Pass 2 logprob for slot "${slot.fullToken}".`,
          );
        }
        const jointLogProb = logPB + logPCGivenB;
        canonicalKeyLogits[slot.fullToken] = jointLogProb;
        optionKeyLogits[slot.optionKey] = jointLogProb;
      }
    }

    const elapsedMs = Math.max(0, performance.now() - startMs);
    return {
      canonicalKeyLogits,
      optionKeyLogits,
      promptTokens: totalPromptTokens,
      backendLatencyMs: elapsedMs,
      backendModelId: resolvedModelId,
      backendKind: 'llama_server_gbnf',
    };
  }

  async scoreCompiledBatch(
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]> {
    const results: CompiledQuestionScoreResult[] = [];
    for (const compiled of compiledQuestions) {
      results.push(await this.scoreQuestion(compiled));
    }
    return results;
  }

  /**
   * Executes template-driven System-2 CoT thought generation followed by single-byte
   * GBNF-constrained answer logprob scoring (`scoreQuestionWithThought`).
   */
  async scoreQuestionWithThought(
    compiled: CompiledQuestionPrompt,
    options: ThoughtScoringOptions,
  ): Promise<ThoughtScoreResult> {
    if (options.signal?.aborted) {
      const abortErr = new Error('Thought scoring aborted before request dispatch.') as Error & {
        code?: string;
      };
      abortErr.name = 'AbortError';
      abortErr.code = 'ERR_REQUEST_ABORTED';
      throw abortErr;
    }
    const startMs = performance.now();
    const parts = buildThoughtPromptParts(compiled, {
      ...(options.brevityProfile !== undefined ? { brevityProfile: options.brevityProfile } : {}),
    });
    const stopSeqs =
      options.stopSequences.length > 0 ? options.stopSequences : parts.thoughtStopSequences;
    const reqTimeout = options.timeoutMs ?? this.timeoutMs;

    const cotResp = await this.client.postJson<LlamaCompletionResponse>(
      '/completion',
      {
        prompt: parts.prefixBeforeThought,
        n_predict: options.maxThoughtTokens,
        temperature: 0.0,
        top_k: 1,
        stop: [...stopSeqs],
        cache_prompt: this.cachePrompt,
      },
      reqTimeout,
      options.signal,
    );
    assertRuntimeResponseModelProvenance(cotResp.model, {
      modelId: this.modelId,
      ...(this.modelLicense !== undefined ? { modelLicense: this.modelLicense } : {}),
      ...(this.allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
      allowUnverifiedLocal: this.allowUnverifiedLocal,
    });

    const thoughtText = typeof cotResp.content === 'string' ? cotResp.content.trim() : '';
    const thoughtTokens =
      typeof cotResp.tokens_predicted === 'number' && Number.isFinite(cotResp.tokens_predicted)
        ? Math.max(0, Math.trunc(cotResp.tokens_predicted))
        : typeof cotResp.timings?.predicted_n === 'number' && Number.isFinite(cotResp.timings.predicted_n)
          ? Math.max(0, Math.trunc(cotResp.timings.predicted_n))
          : 0;
    const cotHitCap =
      cotResp.stopped_limit === true ||
      cotResp.stop_type === 'limit' ||
      thoughtTokens >= options.maxThoughtTokens;

    const answerPrompt = assembleThoughtAnswerPrompt(parts, thoughtText);
    const cotPromptTokens = extractPromptTokens(cotResp);

    if (compiled.strategy === 'radix62_two_pass') {
      const buckets = compiled.radixBuckets ?? [];
      if (buckets.length === 0) {
        throw new MissingTokenProbsError(
          compiled.questionId,
          'radix62_two_pass requires non-empty radixBuckets.',
        );
      }

      const bucketKeys = buckets.map((b) => b.bucketKey);
      const pass1Timeout = computeRemainingCotTimeoutMs(options.timeoutMs, startMs, this.timeoutMs);
      const pass1Resp = await this.requestCompletion(
        answerPrompt,
        compiled.gbnfGrammar,
        bucketKeys,
        pass1Timeout,
        options.signal,
      );
      const bucketLogProbs = extractCompletionLogProbs(
        compiled.questionId,
        pass1Resp,
        bucketKeys,
      );
      const bucketRaw = bucketKeys.map((bk) => {
        const val = bucketLogProbs[bk];
        if (val === undefined) {
          throw new MissingTokenProbsError(
            compiled.questionId,
            `Missing Pass 1 logprob for bucket "${bk}".`,
          );
        }
        return val;
      });
      const bucketLse = logSumExp(bucketRaw);

      let passPromptTokens = extractPromptTokens(pass1Resp);
      let resolvedModelId = pass1Resp.model ?? cotResp.model ?? this.modelId;
      const tokenLogits: Record<string, number> = {};

      for (let b = 0; b < buckets.length; b += 1) {
        const bucket = buckets[b]!;
        const logPB = bucketRaw[b]! - bucketLse;
        const pass2Timeout = computeRemainingCotTimeoutMs(options.timeoutMs, startMs, this.timeoutMs);
        const pass2Resp = await this.requestCompletion(
          `${answerPrompt}${bucket.bucketKey}`,
          bucket.gbnfGrammar,
          bucket.subTokens,
          pass2Timeout,
          options.signal,
        );
        passPromptTokens += extractPromptTokens(pass2Resp);
        if (pass2Resp.model !== undefined) {
          resolvedModelId = pass2Resp.model;
        }
        const slotLogProbs = extractCompletionLogProbs(
          `${compiled.questionId}__b${bucket.bucketIndex}`,
          pass2Resp,
          bucket.subTokens,
        );
        const slotRaw = bucket.options.map((slot) => {
          const val = slotLogProbs[slot.subToken];
          if (val === undefined) {
            throw new MissingTokenProbsError(
              compiled.questionId,
              `Missing Pass 2 logprob for slot "${slot.fullToken}".`,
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
        modelId: resolvedModelId,
        promptTokens: cotPromptTokens > 0 ? cotPromptTokens : passPromptTokens,
        latencyMs: Math.max(0, performance.now() - startMs),
        thoughtText,
        thoughtTokens,
        outputTokens: thoughtTokens,
        cotHitCap,
      };
    }

    const answerTimeout = computeRemainingCotTimeoutMs(options.timeoutMs, startMs, this.timeoutMs);
    const scoreResp = await this.requestCompletion(
      answerPrompt,
      compiled.gbnfGrammar,
      compiled.tokens,
      answerTimeout,
      options.signal,
    );
    const tokenLogits = extractCompletionLogProbs(
      compiled.questionId,
      scoreResp,
      compiled.tokens,
    );

    const promptTokens =
      cotPromptTokens > 0 ? cotPromptTokens : extractPromptTokens(scoreResp);

    return {
      tokenLogits,
      modelId: scoreResp.model ?? cotResp.model ?? this.modelId,
      promptTokens,
      latencyMs: Math.max(0, performance.now() - startMs),
      thoughtText,
      thoughtTokens,
      outputTokens: thoughtTokens,
      cotHitCap,
    };
  }

  async close(): Promise<void> {
    await this.client.close();
  }

  private async requestCompletion(
    prompt: string,
    grammar: string,
    candidateTokens: readonly string[],
    timeoutOverrideMs?: number,
    signal?: AbortSignal,
  ): Promise<LlamaCompletionResponse> {
    const payload = {
      prompt,
      n_predict: 1,
      grammar,
      post_sampling_probs: true,
      temperature: 1.0,
      top_k: 0,
      top_p: 1.0,
      min_p: 0.0,
      repeat_penalty: 1.0,
      presence_penalty: 0.0,
      frequency_penalty: 0.0,
      samplers: ['temperature'],
      logit_bias: [[selectNonGrammarSentinel(candidateTokens), 200.0]],
      cache_prompt: this.cachePrompt,
      n_probs: Math.max(candidateTokens.length * 4, 16),
    };
    const resp = await this.client.postJson<LlamaCompletionResponse>(
      '/completion',
      payload,
      timeoutOverrideMs ?? this.timeoutMs,
      signal,
    );
    assertRuntimeResponseModelProvenance(resp.model, {
      modelId: this.modelId,
      ...(this.modelLicense !== undefined ? { modelLicense: this.modelLicense } : {}),
      ...(this.allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
      allowUnverifiedLocal: this.allowUnverifiedLocal,
    });
    return resp;
  }
}
