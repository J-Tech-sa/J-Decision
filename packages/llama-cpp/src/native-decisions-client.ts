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
  type GrammarDecisionScorer,
  type LlamaCompletionResponse,
} from './grammar-scorer.ts';
import {
  assertRuntimeResponseModelProvenance,
  verifyBackendModelProvenance,
} from './provenance-guard.ts';
import {
  LlamaServerHttpError,
  computeRemainingCotTimeoutMs,
  type LlamaUdsHttpClient,
} from './uds-http-client.ts';

/**
 * Error thrown when `llama-server` returns HTTP 404 or 501 for `POST /v1/decisions`
 * and no fallback scorer was configured.
 */
export class NativeDecisionsUnsupportedError extends Error {
  readonly code = 'ERR_NATIVE_DECISIONS_UNSUPPORTED' as const;
  readonly statusCode: number;

  constructor(statusCode: number, detail?: string) {
    super(
      `llama-server endpoint POST /v1/decisions returned HTTP ${statusCode} (unsupported by this server build)${
        detail ? `: ${detail.slice(0, 200)}` : ''
      }.`,
    );
    this.name = 'NativeDecisionsUnsupportedError';
    this.statusCode = statusCode;
  }
}

export interface NativeDecisionItemResponse {
  readonly id?: string;
  readonly questionId?: string;
  readonly target_token_ids?: readonly number[];
  readonly target_tokens?: readonly string[];
  readonly raw_logits?: readonly number[];
  readonly probabilities?: readonly number[];
  readonly suffix_tokens?: number;
  readonly output_tokens?: number;
  readonly canonicalKeyLogits?: Readonly<Record<string, number>>;
  readonly tokenLogits?: Readonly<Record<string, number>>;
  readonly logits?: Readonly<Record<string, number>>;
  readonly optionKeyLogits?: Readonly<Record<string, number>>;
  readonly promptTokens?: number;
  readonly pooledHiddenState?: readonly number[];
  readonly backendModelId?: string;
}

export interface NativeDecisionsResponse {
  readonly model?: string;
  readonly modelId?: string;
  readonly prompt_tokens?: number;
  readonly promptTokens?: number;
  readonly penultimate_embedding?: readonly number[];
  readonly timings?: {
    readonly prefix_prefill_ms?: number;
    readonly batch_eval_ms?: number;
    readonly total_ms?: number;
  };
  readonly results?: readonly NativeDecisionItemResponse[];
}

export interface NativeDecisionsClientOptions {
  readonly client: LlamaUdsHttpClient;
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly modelSha256?: string;
  readonly loraSha256?: string;
  readonly loraId?: number;
  readonly midLayerIndex?: number;
  readonly cachePrompt?: boolean;
  readonly returnPooledHiddenState?: boolean;
  readonly timeoutMs?: number;
  readonly fallbackScorer?: GrammarDecisionScorer;
  readonly onUnsupportedFallback?: (
    requests: readonly BackendScoreRequest[],
  ) => Promise<readonly BackendScoreResult[]>;
}

function longestCommonPrefix(strings: readonly string[]): string {
  if (strings.length === 0) {
    return '';
  }
  const first = strings[0]!;
  let prefixLen = first.length;
  for (let i = 1; i < strings.length; i += 1) {
    const s = strings[i]!;
    const limit = Math.min(prefixLen, s.length);
    let j = 0;
    while (j < limit && first.charCodeAt(j) === s.charCodeAt(j)) {
      j += 1;
    }
    prefixLen = j;
    if (prefixLen === 0) {
      break;
    }
  }
  return first.slice(0, prefixLen);
}

function validateEmbedding(
  raw: readonly number[] | undefined,
  contextLabel: string,
): readonly number[] | undefined {
  if (raw === undefined) {
    return undefined;
  }
  if (
    !Array.isArray(raw) ||
    raw.length === 0 ||
    raw.some((v) => typeof v !== 'number' || !Number.isFinite(v))
  ) {
    throw new Error(
      `Invalid penultimate embedding returned by POST /v1/decisions for "${contextLabel}".`,
    );
  }
  return raw;
}

function extractItemTokenLogits(
  item: NativeDecisionItemResponse,
  candidateTokens: readonly string[],
  questionId: string,
): Record<string, number> {
  const tokenLogits: Record<string, number> = {};

  if (Array.isArray(item.raw_logits)) {
    if (item.raw_logits.length !== candidateTokens.length) {
      throw new MissingTokenProbsError(
        questionId,
        `POST /v1/decisions raw_logits length (${item.raw_logits.length}) !== candidateTokens (${candidateTokens.length}).`,
      );
    }
    for (let i = 0; i < candidateTokens.length; i += 1) {
      const tok = candidateTokens[i]!;
      const val = item.raw_logits[i];
      if (typeof val !== 'number' || !Number.isFinite(val)) {
        throw new MissingTokenProbsError(
          questionId,
          `POST /v1/decisions raw_logits[${i}] for token "${tok}" is non-finite.`,
        );
      }
      tokenLogits[tok] = val;
    }
    return tokenLogits;
  }

  if (Array.isArray(item.probabilities)) {
    if (item.probabilities.length !== candidateTokens.length) {
      throw new MissingTokenProbsError(
        questionId,
        `POST /v1/decisions probabilities length (${item.probabilities.length}) !== candidateTokens (${candidateTokens.length}).`,
      );
    }
    for (let i = 0; i < candidateTokens.length; i += 1) {
      const tok = candidateTokens[i]!;
      const p = item.probabilities[i];
      if (typeof p !== 'number' || !Number.isFinite(p) || p < 0) {
        throw new MissingTokenProbsError(
          questionId,
          `POST /v1/decisions probabilities[${i}] for token "${tok}" is invalid.`,
        );
      }
      tokenLogits[tok] = p > 0 ? Math.log(p) : FLOAT32_MIN_LOGPROB;
    }
    return tokenLogits;
  }

  const mapRaw = item.tokenLogits ?? item.canonicalKeyLogits ?? item.logits;
  if (mapRaw === undefined || typeof mapRaw !== 'object' || mapRaw === null) {
    throw new MissingTokenProbsError(
      questionId,
      'POST /v1/decisions response item omitted raw_logits/probabilities/tokenLogits.',
    );
  }

  for (const tok of candidateTokens) {
    const val = mapRaw[tok];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      throw new MissingTokenProbsError(
        questionId,
        `POST /v1/decisions response missing finite logit for candidate token "${tok}".`,
      );
    }
    tokenLogits[tok] = val;
  }
  return tokenLogits;
}

/**
 * Adapter for Phase 2 `POST /v1/decisions` shared-prefix tree-batched scoring.
 * Implements the OpenAPI 3.1 contract (`cpp-patch/v1-decisions-openapi.json`) and
 * `DecisionBackend` (`scorePass` / `scoreBatch`), delegating cleanly to an optional
 * fallback scorer on HTTP 404/501 or failing closed with `NativeDecisionsUnsupportedError`.
 */
export class NativeDecisionsClient implements DecisionBackend {
  readonly modelId: string;
  readonly modelSha256?: string;
  readonly loraSha256?: string;
  readonly loraId?: number;
  readonly midLayerIndex?: number;
  readonly provenanceStatus: ProvenanceStatus;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  readonly returnPooledHiddenState: boolean;

  private readonly client: LlamaUdsHttpClient;
  private readonly cachePrompt: boolean;
  private readonly timeoutMs?: number;
  private readonly modelLicense?: string;
  private readonly allowNonOsiLicense: boolean;
  private readonly allowUnverifiedLocal: boolean;
  private readonly fallbackScorer?: GrammarDecisionScorer;
  private readonly onUnsupportedFallback?: (
    requests: readonly BackendScoreRequest[],
  ) => Promise<readonly BackendScoreResult[]>;

  constructor(options: NativeDecisionsClientOptions) {
    if (options.loraId !== undefined) {
      if (!Number.isInteger(options.loraId) || options.loraId < -1) {
        throw new Error(`Invalid loraId "${String(options.loraId)}"; expected integer >= -1.`);
      }
      this.loraId = options.loraId;
    }
    if (options.midLayerIndex !== undefined) {
      if (!Number.isInteger(options.midLayerIndex) || options.midLayerIndex < 0) {
        throw new Error(
          `Invalid midLayerIndex "${String(options.midLayerIndex)}"; expected non-negative integer.`,
        );
      }
      this.midLayerIndex = options.midLayerIndex;
    }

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
    this.modelId = options.modelId?.trim() || 'llama-server-native-decisions';
    this.cachePrompt = options.cachePrompt ?? true;
    this.returnPooledHiddenState = options.returnPooledHiddenState ?? false;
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
    if (options.fallbackScorer !== undefined) {
      this.fallbackScorer = options.fallbackScorer;
    }
    if (options.onUnsupportedFallback !== undefined) {
      this.onUnsupportedFallback = options.onUnsupportedFallback;
    }
  }

  async scorePass(
    request: BackendScoreRequest,
    timeoutOverrideMs?: number,
  ): Promise<BackendScoreResult> {
    const results = await this.scoreBatch([request], timeoutOverrideMs);
    const first = results[0];
    if (first === undefined) {
      throw new MissingTokenProbsError(
        request.questionId ?? 'decision_pass',
        'POST /v1/decisions returned an empty results array.',
      );
    }
    return first;
  }

  async scoreBatch(
    requests: readonly BackendScoreRequest[],
    timeoutOverrideMs?: number,
  ): Promise<readonly BackendScoreResult[]> {
    return this.scoreBatchWithFallback(requests, true, timeoutOverrideMs);
  }

  private async scoreBatchWithFallback(
    requests: readonly BackendScoreRequest[],
    allowFallback: boolean,
    timeoutOverrideMs?: number,
  ): Promise<readonly BackendScoreResult[]> {
    if (requests.length === 0) {
      return [];
    }

    const MAX_BATCH = 256;
    if (requests.length > MAX_BATCH) {
      const merged: BackendScoreResult[] = [];
      for (let offset = 0; offset < requests.length; offset += MAX_BATCH) {
        const chunk = requests.slice(offset, offset + MAX_BATCH);
        const chunkRes = await this.scoreBatchWithFallback(chunk, allowFallback, timeoutOverrideMs);
        merged.push(...chunkRes);
      }
      return merged;
    }

    const startMs = performance.now();
    const firstCtxPrefix = requests[0]?.contextPrefix;
    const sharedCtxPrefix =
      typeof firstCtxPrefix === 'string' &&
      firstCtxPrefix.length > 0 &&
      requests.every(
        (r) =>
          r.contextPrefix === firstCtxPrefix &&
          r.prompt.startsWith(firstCtxPrefix) &&
          r.prompt.length > firstCtxPrefix.length,
      )
        ? firstCtxPrefix
        : undefined;

    let prefix: string;
    if (requests.length === 1 && sharedCtxPrefix !== undefined) {
      prefix = sharedCtxPrefix;
    } else {
      prefix = longestCommonPrefix(requests.map((r) => r.prompt));
      const minPromptLen = requests.reduce((minLen, r) => Math.min(minLen, r.prompt.length), Infinity);
      if (minPromptLen > 0 && prefix.length >= minPromptLen) {
        let cut = minPromptLen - 1;
        if (cut > 0) {
          const prevCode = prefix.charCodeAt(cut - 1);
          if (prevCode >= 0xd800 && prevCode <= 0xdbff) {
            cut -= 1;
          }
        }
        prefix = prefix.slice(0, cut);
      }
    }

    const wantEmbedding =
      this.returnPooledHiddenState || requests.some((r) => r.extractEmbedding === true);

    const requestIds = requests.map((r, idx) =>
      r.questionId !== undefined ? `${r.questionId}#${idx}` : `q_${idx}`,
    );

    const payload = {
      prefix,
      ...(sharedCtxPrefix !== undefined
        ? {
            context_prefix: sharedCtxPrefix,
            context_prefix_length: Buffer.byteLength(sharedCtxPrefix, 'utf8'),
          }
        : {}),
      cache_prompt: this.cachePrompt,
      return_penultimate_embedding: wantEmbedding,
      ...(this.midLayerIndex !== undefined ? { mid_layer_index: this.midLayerIndex } : {}),
      temperature: 1.0,
      questions: requests.map((r, idx) => {
        const effectiveLoraId = r.loraId ?? this.loraId;
        if (effectiveLoraId !== undefined && (!Number.isInteger(effectiveLoraId) || effectiveLoraId < -1)) {
          throw new Error(`Invalid loraId "${String(effectiveLoraId)}"; expected integer >= -1.`);
        }
        return {
          id: requestIds[idx]!,
          suffix: r.prompt.slice(prefix.length),
          target_tokens: r.candidateTokens,
          ...(effectiveLoraId !== undefined ? { lora_id: effectiveLoraId } : {}),
        };
      }),
    };

    const distinctSignals = new Set<AbortSignal>();
    for (const r of requests) {
      if (r.signal !== undefined) {
        distinctSignals.add(r.signal);
      }
    }
    const batchSignal =
      distinctSignals.size === 0
        ? undefined
        : distinctSignals.size === 1
          ? Array.from(distinctSignals)[0]
          : AbortSignal.any(Array.from(distinctSignals));

    let response: NativeDecisionsResponse;
    try {
      response = await this.client.postJson<NativeDecisionsResponse>(
        '/v1/decisions',
        payload,
        timeoutOverrideMs ?? this.timeoutMs,
        batchSignal,
      );
    } catch (err) {
      if (err instanceof LlamaServerHttpError && (err.statusCode === 404 || err.statusCode === 501)) {
        if (allowFallback) {
          if (this.onUnsupportedFallback !== undefined) {
            return this.onUnsupportedFallback(requests);
          }
          if (this.fallbackScorer !== undefined) {
            return this.fallbackScorer.scoreBatch(requests, timeoutOverrideMs);
          }
        }
        throw new NativeDecisionsUnsupportedError(err.statusCode, err.responseBody);
      }
      throw err;
    }

    if (!Array.isArray(response.results) || response.results.length !== requests.length) {
      throw new MissingTokenProbsError(
        requests[0]?.questionId ?? 'decision_batch',
        `POST /v1/decisions returned ${
          Array.isArray(response.results) ? response.results.length : 'non-array'
        } results for ${requests.length} requests.`,
      );
    }

    const runtimeProvConfig = {
      modelId: this.modelId,
      ...(this.modelLicense !== undefined ? { modelLicense: this.modelLicense } : {}),
      ...(this.allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
      allowUnverifiedLocal: this.allowUnverifiedLocal,
    };
    assertRuntimeResponseModelProvenance(response.model, runtimeProvConfig);
    assertRuntimeResponseModelProvenance(response.modelId, runtimeProvConfig);

    const elapsedMs = Math.max(0, performance.now() - startMs);
    const defaultModelId = response.model ?? response.modelId ?? this.modelId;
    const defaultPromptTokens =
      typeof response.prompt_tokens === 'number' && Number.isFinite(response.prompt_tokens)
        ? Math.max(0, Math.trunc(response.prompt_tokens))
        : typeof response.promptTokens === 'number' && Number.isFinite(response.promptTokens)
          ? Math.max(0, Math.trunc(response.promptTokens))
          : 0;

    const topLevelEmbedding = validateEmbedding(response.penultimate_embedding, 'batch_prefix');
    const byId = new Map<string, NativeDecisionItemResponse>();
    for (const item of response.results) {
      assertRuntimeResponseModelProvenance(item.backendModelId, runtimeProvConfig);
      const itemId = item.id ?? item.questionId;
      if (typeof itemId === 'string') {
        byId.set(itemId, item);
      }
    }

    return requests.map((req, idx) => {
      const reqId = requestIds[idx]!;
      const rawQId = req.questionId ?? reqId;
      const item = byId.get(reqId) ?? byId.get(rawQId) ?? response.results![idx]!;
      const tokenLogits = extractItemTokenLogits(item, req.candidateTokens, rawQId);

      const pooled =
        validateEmbedding(item.pooledHiddenState, rawQId) ??
        (idx === 0 || req.extractEmbedding === true ? topLevelEmbedding : undefined);

      const itemTokens =
        typeof item.suffix_tokens === 'number' && Number.isFinite(item.suffix_tokens)
          ? Math.max(0, Math.trunc(item.suffix_tokens))
          : typeof item.promptTokens === 'number' && Number.isFinite(item.promptTokens)
            ? Math.max(0, Math.trunc(item.promptTokens))
            : undefined;
      const promptTokens =
        idx === 0
          ? defaultPromptTokens + (itemTokens ?? 0)
          : (itemTokens ?? defaultPromptTokens);

      return {
        tokenLogits,
        modelId: item.backendModelId ?? defaultModelId,
        promptTokens,
        latencyMs: elapsedMs,
        ...(pooled !== undefined
          ? { embedding: pooled, featureSource: 'native_hidden_state' as const }
          : {}),
      };
    });
  }

  /**
   * Scores compiled question prompts via `POST /v1/decisions`, handling both
   * `single_pass_gbnf` (`<= 62` options) and 2-pass `radix62_two_pass` (`63..255` options).
   */
  async scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult> {
    const results = await this.scoreCompiledBatch([compiled]);
    const first = results[0];
    if (first === undefined) {
      throw new MissingTokenProbsError(
        compiled.questionId,
        'POST /v1/decisions returned an empty results array.',
      );
    }
    return first;
  }

  async scoreCompiledBatch(
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]> {
    if (compiledQuestions.length === 0) {
      return [];
    }

    const startMs = performance.now();
    const pass1Requests: BackendScoreRequest[] = compiledQuestions.map((q) => ({
      questionId: q.questionId,
      prompt: q.prompt,
      gbnfGrammar: q.gbnfGrammar,
      candidateTokens: q.tokens,
      kind: 'factual',
      passIndex: 1,
      contextPrefix: q.contextPrefix,
      contextPrefixLength: q.contextPrefixLength,
      ...(this.loraId !== undefined ? { loraId: this.loraId } : {}),
      ...(this.returnPooledHiddenState ? { extractEmbedding: true } : {}),
    }));

    let pass1Results: readonly BackendScoreResult[];
    try {
      pass1Results = await this.scoreBatchWithFallback(pass1Requests, false);
    } catch (err) {
      if (err instanceof NativeDecisionsUnsupportedError && this.fallbackScorer !== undefined) {
        return this.fallbackScorer.scoreCompiledBatch(compiledQuestions);
      }
      throw err;
    }
    const outResults: CompiledQuestionScoreResult[] = [];

    for (let i = 0; i < compiledQuestions.length; i += 1) {
      const compiled = compiledQuestions[i]!;
      const p1 = pass1Results[i]!;

      if (compiled.strategy === 'single_pass_gbnf') {
        const canonicalKeyLogits: Record<string, number> = {};
        const optionKeyLogits: Record<string, number> = {};
        for (const opt of compiled.options) {
          const val = p1.tokenLogits[opt.token]!;
          canonicalKeyLogits[opt.token] = val;
          optionKeyLogits[opt.key] = val;
        }
        const pooled =
          p1.embedding instanceof Float32Array ? Array.from(p1.embedding) : p1.embedding;
        outResults.push({
          canonicalKeyLogits,
          optionKeyLogits,
          promptTokens: p1.promptTokens ?? 0,
          backendLatencyMs: Math.max(0, performance.now() - startMs),
          ...(pooled !== undefined ? { pooledHiddenState: pooled } : {}),
          backendModelId: p1.modelId ?? this.modelId,
          backendKind: 'llama_server_native_decisions',
        });
        continue;
      }

      const buckets = compiled.radixBuckets ?? [];
      if (buckets.length === 0) {
        throw new MissingTokenProbsError(
          compiled.questionId,
          'radix62_two_pass requires non-empty radixBuckets.',
        );
      }

      const bucketRawLogits = compiled.tokens.map((tok) => p1.tokenLogits[tok]!);
      const bucketLse = logSumExp(bucketRawLogits);
      const bucketLogProbs = bucketRawLogits.map((z) => z - bucketLse);

      const pass2Requests: BackendScoreRequest[] = buckets.map((bucket) => ({
        questionId: `${compiled.questionId}__b${bucket.bucketIndex}`,
        prompt: `${compiled.prompt}${bucket.bucketKey}`,
        gbnfGrammar: bucket.gbnfGrammar,
        candidateTokens: bucket.subTokens,
        kind: 'factual',
        passIndex: 2,
        contextPrefix: compiled.contextPrefix,
        contextPrefixLength: compiled.contextPrefixLength,
        ...(this.loraId !== undefined ? { loraId: this.loraId } : {}),
      }));

      const pass2Results = await this.scoreBatchWithFallback(pass2Requests, false);
      let totalTokens = p1.promptTokens ?? 0;
      const canonicalKeyLogits: Record<string, number> = {};
      const optionKeyLogits: Record<string, number> = {};

      for (let b = 0; b < buckets.length; b += 1) {
        const bucket = buckets[b]!;
        const p2 = pass2Results[b]!;
        totalTokens += p2.promptTokens ?? 0;

        const slotRawLogits = bucket.subTokens.map((tok) => p2.tokenLogits[tok]!);
        const slotLse = logSumExp(slotRawLogits);
        const logPB = bucketLogProbs[b]!;

        for (let j = 0; j < bucket.options.length; j += 1) {
          const opt = bucket.options[j]!;
          const joint = logPB + (slotRawLogits[j]! - slotLse);
          canonicalKeyLogits[opt.fullToken] = joint;
          optionKeyLogits[opt.optionKey] = joint;
        }
      }

      const pooled =
        p1.embedding instanceof Float32Array ? Array.from(p1.embedding) : p1.embedding;
      outResults.push({
        canonicalKeyLogits,
        optionKeyLogits,
        promptTokens: totalTokens,
        backendLatencyMs: Math.max(0, performance.now() - startMs),
        ...(pooled !== undefined ? { pooledHiddenState: pooled } : {}),
        backendModelId: p1.modelId ?? this.modelId,
        backendKind: 'llama_server_native_decisions',
      });
    }

    return outResults;
  }

  /**
   * Executes template-driven System-2 CoT thought generation over `/completion` followed
   * by constrained single-token scoring over `/v1/decisions` (or GBNF fallback).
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
    const loraToUse = options.loraId ?? this.loraId;
    if (loraToUse !== undefined && (!Number.isInteger(loraToUse) || loraToUse < -1)) {
      throw new Error(`Invalid loraId "${String(loraToUse)}"; expected integer >= -1.`);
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
        ...(loraToUse !== undefined
          ? { lora: loraToUse === -1 ? [] : [{ id: loraToUse, scale: 1.0 }] }
          : {}),
      },
      reqTimeout,
      options.signal,
    );
    if (options.signal?.aborted) {
      const abortErr = new Error('Thought scoring aborted after /completion.') as Error & {
        code?: string;
      };
      abortErr.name = 'AbortError';
      abortErr.code = 'ERR_REQUEST_ABORTED';
      throw abortErr;
    }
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
    const ctxIdx =
      compiled.contextPrefix.length > 0
        ? parts.prefixBeforeThought.indexOf(compiled.contextPrefix)
        : -1;
    const cotContextPrefix =
      ctxIdx >= 0
        ? answerPrompt.slice(0, ctxIdx + compiled.contextPrefix.length)
        : undefined;
    const cotContextPrefixFields =
      cotContextPrefix !== undefined
        ? {
            contextPrefix: cotContextPrefix,
            contextPrefixLength: cotContextPrefix.length,
          }
        : {};
    const cotPromptTokens =
      typeof cotResp.tokens_evaluated === 'number' && Number.isFinite(cotResp.tokens_evaluated)
        ? Math.max(0, Math.trunc(cotResp.tokens_evaluated))
        : typeof cotResp.timings?.prompt_n === 'number' && Number.isFinite(cotResp.timings.prompt_n)
          ? Math.max(0, Math.trunc(cotResp.timings.prompt_n))
          : 0;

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
      const p1 = await this.scorePass(
        {
          prompt: answerPrompt,
          gbnfGrammar: compiled.gbnfGrammar,
          candidateTokens: bucketKeys,
          questionId: compiled.questionId,
          kind: 'factual',
          passIndex: 1,
          ...cotContextPrefixFields,
          ...(options.extractEmbedding ? { extractEmbedding: true } : {}),
          ...(loraToUse !== undefined ? { loraId: loraToUse } : {}),
          ...(options.signal !== undefined ? { signal: options.signal } : {}),
        },
        pass1Timeout,
      );

      const bucketRaw = bucketKeys.map((bk) => {
        const val = p1.tokenLogits[bk];
        if (val === undefined) {
          throw new MissingTokenProbsError(
            compiled.questionId,
            `Missing Pass 1 logprob for bucket "${bk}".`,
          );
        }
        return val;
      });
      const bucketLse = logSumExp(bucketRaw);

      const pass2Requests: BackendScoreRequest[] = buckets.map((bucket) => ({
        questionId: `${compiled.questionId}__b${bucket.bucketIndex}`,
        prompt: `${answerPrompt}${bucket.bucketKey}`,
        gbnfGrammar: bucket.gbnfGrammar,
        candidateTokens: bucket.subTokens,
        kind: 'factual',
        passIndex: 2,
        ...cotContextPrefixFields,
        ...(loraToUse !== undefined ? { loraId: loraToUse } : {}),
        ...(options.signal !== undefined ? { signal: options.signal } : {}),
      }));
      const pass2Timeout = computeRemainingCotTimeoutMs(options.timeoutMs, startMs, this.timeoutMs);
      const pass2Results = await this.scoreBatch(pass2Requests, pass2Timeout);

      let passPromptTokens = p1.promptTokens ?? 0;
      const tokenLogits: Record<string, number> = {};
      for (let b = 0; b < buckets.length; b += 1) {
        const bucket = buckets[b]!;
        const p2 = pass2Results[b]!;
        passPromptTokens += p2.promptTokens ?? 0;
        const logPB = bucketRaw[b]! - bucketLse;
        const slotRaw = bucket.options.map((slot) => {
          const val = p2.tokenLogits[slot.subToken];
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
        modelId: p1.modelId ?? cotResp.model ?? this.modelId,
        promptTokens: cotPromptTokens > 0 ? cotPromptTokens : passPromptTokens,
        latencyMs: Math.max(0, performance.now() - startMs),
        ...(p1.embedding !== undefined
          ? {
              embedding: p1.embedding,
              ...(p1.featureSource !== undefined ? { featureSource: p1.featureSource } : {}),
            }
          : {}),
        thoughtText,
        thoughtTokens,
        outputTokens: thoughtTokens,
        cotHitCap,
      };
    }

    const answerTimeout = computeRemainingCotTimeoutMs(options.timeoutMs, startMs, this.timeoutMs);
    const scoreRes = await this.scorePass(
      {
        prompt: answerPrompt,
        gbnfGrammar: compiled.gbnfGrammar,
        candidateTokens: compiled.tokens,
        questionId: compiled.questionId,
        kind: 'factual',
        passIndex: 1,
        ...cotContextPrefixFields,
        ...(options.extractEmbedding ? { extractEmbedding: true } : {}),
        ...(loraToUse !== undefined ? { loraId: loraToUse } : {}),
        ...(options.signal !== undefined ? { signal: options.signal } : {}),
      },
      answerTimeout,
    );

    return {
      ...scoreRes,
      promptTokens: cotPromptTokens > 0 ? cotPromptTokens : (scoreRes.promptTokens ?? 0),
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
}
