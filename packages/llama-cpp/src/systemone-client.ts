import type dns from 'node:dns';
import {
  type CotPolicy,
  type DecisionContext,
  type DecisionEvaluationResult,
  type DecisionRequest,
  type HighAssuranceOptions,
  type LanguageTag,
  type OodFeatureSource,
  type QuestionDecisionResult,
  type QuestionSpecInput,
} from '@j-tech-sa/decision';
import {
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  type LlamaTlsOptions,
  type LlamaTransportMode,
  type RetryOn503Options,
} from './uds-http-client.ts';

/**
 * Typed HTTP error raised by `createSystemOneClient()` on non-2xx responses from `/v1/systemone`,
 * exposing server error `code`, optional Arabic `messageAr`, `retryable` classification (`429`/`503`/`504`),
 * and `retryAfterMs`.
 */
export class SystemOneHttpError extends Error {
  readonly statusCode: number;
  readonly code: string;
  readonly messageAr?: string;
  readonly retryable: boolean;
  readonly retryAfterMs?: number;
  readonly path: string;
  readonly responseBody: string;

  constructor(params: {
    readonly statusCode: number;
    readonly code: string;
    readonly message: string;
    readonly messageAr?: string;
    readonly retryable?: boolean;
    readonly retryAfterMs?: number;
    readonly path: string;
    readonly responseBody: string;
    readonly cause?: unknown;
  }) {
    super(params.message, params.cause !== undefined ? { cause: params.cause } : undefined);
    this.name = 'SystemOneHttpError';
    this.statusCode = params.statusCode;
    this.code = params.code;
    if (params.messageAr !== undefined) {
      this.messageAr = params.messageAr;
    }
    this.retryable =
      params.retryable ??
      (params.statusCode === 429 || params.statusCode === 503 || params.statusCode === 504);
    if (params.retryAfterMs !== undefined) {
      this.retryAfterMs = params.retryAfterMs;
    }
    this.path = params.path;
    this.responseBody = params.responseBody;
  }
}

function wrapSystemOneHttpError(err: unknown): never {
  if (err instanceof LlamaServerHttpError) {
    let parsedCode = 'ERR_SYSTEMONE_HTTP';
    let parsedMessage: string | undefined;
    let parsedMessageAr: string | undefined;
    try {
      const parsed = JSON.parse(err.responseBody) as {
        readonly error?: {
          readonly code?: unknown;
          readonly message?: unknown;
          readonly messageAr?: unknown;
        };
      };
      if (typeof parsed?.error?.code === 'string' && parsed.error.code.length > 0) {
        parsedCode = parsed.error.code;
      }
      if (typeof parsed?.error?.message === 'string' && parsed.error.message.length > 0) {
        parsedMessage = parsed.error.message;
      }
      if (typeof parsed?.error?.messageAr === 'string' && parsed.error.messageAr.length > 0) {
        parsedMessageAr = parsed.error.messageAr;
      }
    } catch {
      // Non-JSON error body
    }
    throw new SystemOneHttpError({
      statusCode: err.statusCode,
      code: parsedCode,
      message:
        parsedMessage !== undefined
          ? `J-Decision HTTP ${err.statusCode} (${parsedCode}) on ${err.path}: ${parsedMessage}`
          : err.message,
      ...(parsedMessageAr !== undefined ? { messageAr: parsedMessageAr } : {}),
      ...(err.retryAfterMs !== undefined ? { retryAfterMs: err.retryAfterMs } : {}),
      path: err.path,
      responseBody: err.responseBody,
      cause: err,
    });
  }
  throw err;
}

// Reject all ASCII C0 control characters (including \r, \n, \t, \0) and DEL (\x7f)
const FORBIDDEN_API_KEY_CONTROL_REGEX = /[\x00-\x1f\x7f]/;
const FORBIDDEN_RESPONSE_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

function assertPlainRecord(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) {
    throw new Error(`SystemOne client error: expected object for "${label}".`);
  }
  return value as Record<string, unknown>;
}

export interface SystemOneRequestOptions {
  readonly timeoutMs?: number;
  readonly signal?: AbortSignal;
}

export interface SystemOneClientOptions {
  readonly baseUrl?: string;
  readonly url?: string;
  readonly socketPath?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowLan?: boolean;
  /**
   * Explicit suffix-only private LAN DNS allowlist (e.g. `['.svc', '.svc.cluster.local', '.bank.internal']`).
   * Rejects wildcards (`*`) and bare public TLDs (`.com`). Post-DNS validation checks ALL A/AAAA records.
   */
  readonly allowedLanDomains?: readonly string[];
  readonly timeoutMs?: number;
  readonly signal?: AbortSignal;
  readonly maxSockets?: number;
  readonly maxResponseBytes?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly apiKey?: string;
  /** Optional `Accept-Language` preference (`'ar'` requests localized `error.messageAr` alongside immutable English `error.code`). */
  readonly acceptLanguage?: 'en' | 'ar';
  readonly headers?: Readonly<Record<string, string>>;
  readonly lookup?: typeof dns.lookup;
}

export interface SystemOneHealthResponse {
  readonly status: string;
  readonly service: string;
  readonly modelId?: string;
  readonly cotMode?: string;
  readonly outputTokens?: number;
  readonly wanEgressBytes?: number;
  readonly authRequired?: boolean;
}

export interface SystemOneReadyResponse {
  readonly status: string;
  readonly ready?: boolean;
  readonly calibrated?: boolean;
  readonly artifactRevision?: number;
  readonly artifactSha256s?: Readonly<Record<string, string>>;
  readonly checks?: Readonly<Record<string, boolean>>;
  readonly service: string;
  readonly modelId: string;
  readonly cotMode: string;
  readonly outputTokens: number;
  readonly wanEgressBytes: number;
}

export interface SystemOneModelsResponse {
  readonly object: 'list';
  readonly data: ReadonlyArray<{
    readonly id: string;
    readonly object: string;
    readonly owned_by?: string;
  }>;
}

export interface SystemOneRiskGateResult {
  readonly action: 'allow' | 'stepUp' | 'deny' | string;
  readonly reasonCode: string;
  readonly recommendedEscalation: string;
  readonly reason: string;
  readonly flaggedQuestions: readonly string[];
  readonly [key: string]: unknown;
}

export interface SystemOneEvaluateInput {
  readonly context: string | DecisionContext;
  readonly questions: Readonly<Record<string, QuestionSpecInput>>;
  readonly domain?: string;
  readonly language?: LanguageTag;
  readonly embedding?: readonly number[] | Float32Array;
  readonly featureSource?: OodFeatureSource;
  readonly metadata?: Readonly<Record<string, string | number | boolean>>;
  readonly permutationSeed?: number;
  readonly evaluateComplement?: boolean;
  readonly conformalAlpha?: number;
  readonly highAssurance?: boolean | HighAssuranceOptions;
  readonly cotPolicy?: CotPolicy;
  readonly radixBase?: number;
}

export interface SystemOneEvaluateResponse {
  readonly id: string;
  readonly object: 'decision.systemone';
  readonly model: string;
  readonly verdict: DecisionEvaluationResult;
  readonly gate?: SystemOneRiskGateResult;
}

export interface SystemOneBatchItemSuccess extends SystemOneEvaluateResponse {
  readonly index: number;
  readonly ok: true;
}

export interface SystemOneBatchItemError {
  readonly index: number;
  readonly ok: false;
  readonly statusCode: number;
  readonly error: {
    readonly code: string;
    readonly message: string;
    readonly messageAr?: string;
  };
}

export type SystemOneBatchItemResult = SystemOneBatchItemSuccess | SystemOneBatchItemError;

export interface SystemOneBatchResponse {
  readonly id: string;
  readonly object: 'decision.systemone.batch';
  readonly model: string;
  readonly results: readonly SystemOneBatchItemResult[];
}

export interface SystemOneClient {
  readonly transportMode: LlamaTransportMode;
  readonly target: string;
  health(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneHealthResponse>;
  ready(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneReadyResponse>;
  models(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneModelsResponse>;
  evaluate(
    request: DecisionRequest | SystemOneEvaluateInput,
    options?: SystemOneRequestOptions,
  ): Promise<SystemOneEvaluateResponse>;
  evaluateBatch(
    items: readonly (DecisionRequest | SystemOneEvaluateInput)[],
    options?: SystemOneRequestOptions,
  ): Promise<SystemOneBatchResponse>;
  close(): Promise<void>;
}

function mergeAbortSignals(
  defaultSignal: AbortSignal | undefined,
  callSignal: AbortSignal | undefined,
): AbortSignal | undefined {
  if (defaultSignal === undefined) {
    return callSignal;
  }
  if (callSignal === undefined || callSignal === defaultSignal) {
    return defaultSignal;
  }
  return AbortSignal.any([defaultSignal, callSignal]);
}

function resolveSystemOneRequestArgs(
  timeoutMsOrOptions: number | SystemOneRequestOptions | undefined,
  defaultSignal: AbortSignal | undefined,
): { readonly timeoutMs?: number; readonly signal?: AbortSignal } {
  if (typeof timeoutMsOrOptions === 'number') {
    return {
      timeoutMs: timeoutMsOrOptions,
      ...(defaultSignal !== undefined ? { signal: defaultSignal } : {}),
    };
  }
  const signal = mergeAbortSignals(defaultSignal, timeoutMsOrOptions?.signal);
  return {
    ...(timeoutMsOrOptions?.timeoutMs !== undefined ? { timeoutMs: timeoutMsOrOptions.timeoutMs } : {}),
    ...(signal !== undefined ? { signal } : {}),
  };
}

function serializeContext(
  input: DecisionRequest | SystemOneEvaluateInput,
): Record<string, unknown> {
  if (typeof input !== 'object' || input === null || Array.isArray(input)) {
    throw new Error('SystemOneClient.evaluate requires a request object.');
  }
  if (
    typeof input.questions !== 'object' ||
    input.questions === null ||
    Array.isArray(input.questions)
  ) {
    throw new Error('SystemOneClient.evaluate requires a non-null questions map.');
  }
  if (typeof input.context === 'string') {
    const shorthand = input as SystemOneEvaluateInput;
    const rawEmbedding =
      shorthand.embedding instanceof Float32Array
        ? Array.from(shorthand.embedding)
        : shorthand.embedding;
    return {
      text: input.context,
      ...(shorthand.domain !== undefined ? { domain: shorthand.domain } : {}),
      ...(shorthand.language !== undefined ? { language: shorthand.language } : {}),
      ...(shorthand.metadata !== undefined ? { metadata: shorthand.metadata } : {}),
      ...(rawEmbedding !== undefined ? { embedding: rawEmbedding } : {}),
      ...(shorthand.featureSource !== undefined ? { featureSource: shorthand.featureSource } : {}),
    };
  }
  if (
    typeof input.context !== 'object' ||
    input.context === null ||
    Array.isArray(input.context) ||
    typeof input.context.text !== 'string'
  ) {
    throw new Error(
      'SystemOneClient.evaluate requires context to be a string or a DecisionContext object with string "text".',
    );
  }
  const ctx = input.context;
  const shorthand = input as SystemOneEvaluateInput;
  const effectiveDomain = ctx.domain ?? shorthand.domain;
  const effectiveLanguage = ctx.language ?? shorthand.language;
  const effectiveMetadata = ctx.metadata ?? shorthand.metadata;
  const effectiveEmbedding = ctx.embedding ?? shorthand.embedding;
  const effectiveFeatureSource = ctx.featureSource ?? shorthand.featureSource;
  const rawEmbedding =
    effectiveEmbedding instanceof Float32Array ? Array.from(effectiveEmbedding) : effectiveEmbedding;
  return {
    text: ctx.text,
    ...(effectiveDomain !== undefined ? { domain: effectiveDomain } : {}),
    ...(effectiveLanguage !== undefined ? { language: effectiveLanguage } : {}),
    ...(effectiveMetadata !== undefined ? { metadata: effectiveMetadata } : {}),
    ...(rawEmbedding !== undefined ? { embedding: rawEmbedding } : {}),
    ...(effectiveFeatureSource !== undefined ? { featureSource: effectiveFeatureSource } : {}),
  };
}

function serializeEvaluatePayload(
  request: DecisionRequest | SystemOneEvaluateInput,
): Record<string, unknown> {
  return {
    context: serializeContext(request),
    questions: request.questions,
    ...(request.permutationSeed !== undefined
      ? { permutationSeed: request.permutationSeed }
      : {}),
    ...(request.evaluateComplement !== undefined
      ? { evaluateComplement: request.evaluateComplement }
      : {}),
    ...(request.conformalAlpha !== undefined ? { conformalAlpha: request.conformalAlpha } : {}),
    ...(request.highAssurance !== undefined ? { highAssurance: request.highAssurance } : {}),
    ...(request.cotPolicy !== undefined ? { cotPolicy: request.cotPolicy } : {}),
    ...(request.radixBase !== undefined ? { radixBase: request.radixBase } : {}),
  };
}

function restoreJsonInfinity(rawObj: Record<string, unknown>, key: string): number | undefined {
  if (!Object.hasOwn(rawObj, key)) {
    return undefined;
  }
  const val = rawObj[key];
  if (val === null || val === 'Infinity' || val === Infinity) {
    return Infinity;
  }
  return typeof val === 'number' ? val : undefined;
}

function restoreVerdictInfinities(rawVerdict: unknown): DecisionEvaluationResult {
  const verdictObj = assertPlainRecord(rawVerdict, 'response.verdict');
  if (typeof verdictObj.status !== 'string') {
    throw new Error('SystemOne client error: response.verdict.status must be a string.');
  }
  const rawAnswers = assertPlainRecord(verdictObj.answers, 'response.verdict.answers');
  const answers = Object.create(null) as Record<string, QuestionDecisionResult>;
  for (const qId of Object.getOwnPropertyNames(rawAnswers)) {
    if (FORBIDDEN_RESPONSE_KEYS.has(qId)) {
      throw new Error(`SystemOne client error: forbidden key "${qId}" in response.verdict.answers.`);
    }
    const ansObj = assertPlainRecord(rawAnswers[qId], `response.verdict.answers["${qId}"]`);
    const restoredNonconformity = restoreJsonInfinity(ansObj, 'nonconformityCut');
    const restoredThreshold = restoreJsonInfinity(ansObj, 'singletonConfidenceThreshold');
    answers[qId] = {
      ...(ansObj as unknown as QuestionDecisionResult),
      ...(restoredNonconformity !== undefined ? { nonconformityCut: restoredNonconformity } : {}),
      ...(restoredThreshold !== undefined ? { singletonConfidenceThreshold: restoredThreshold } : {}),
    };
  }

  const oodObj = assertPlainRecord(verdictObj.ood, 'response.verdict.ood');
  const restoredDistance = restoreJsonInfinity(oodObj, 'distance');
  const restoredTau = restoreJsonInfinity(oodObj, 'thresholdTau');

  const recObj = assertPlainRecord(verdictObj.receipt, 'response.verdict.receipt');
  const restoredReceiptThreshold = restoreJsonInfinity(recObj, 'singletonConfidenceThreshold');

  const typedVerdict = verdictObj as unknown as DecisionEvaluationResult;
  return {
    ...typedVerdict,
    answers,
    ood: {
      ...typedVerdict.ood,
      ...(restoredDistance !== undefined ? { distance: restoredDistance } : {}),
      ...(restoredTau !== undefined ? { thresholdTau: restoredTau } : {}),
    },
    receipt: {
      ...typedVerdict.receipt,
      ...(restoredReceiptThreshold !== undefined
        ? { singletonConfidenceThreshold: restoredReceiptThreshold }
        : {}),
    },
  };
}

/**
 * Creates a zero-dependency TypeScript HTTP/UDS client for local `J-Decision` `/v1/systemone` servers,
 * matching Python `JDecisionClient` ergonomics (`health`, `ready`, `models`, `evaluate`, `close`)
 * while enforcing Saudi PDPL Article 29 loopback/LAN residency bounds.
 */
export function createSystemOneClient(options: SystemOneClientOptions): SystemOneClient {
  if (
    options.baseUrl !== undefined &&
    options.url !== undefined &&
    options.baseUrl !== options.url
  ) {
    throw new Error('Provide either baseUrl or url to createSystemOneClient, not conflicting values.');
  }
  if (
    options.allowLanLoopbackOverride !== undefined &&
    options.allowLan !== undefined &&
    options.allowLanLoopbackOverride !== options.allowLan
  ) {
    throw new Error(
      'Provide either allowLanLoopbackOverride or allowLan to createSystemOneClient, not conflicting values.',
    );
  }

  const resolvedBaseUrl = options.baseUrl ?? options.url;
  const resolvedAllowLan = options.allowLanLoopbackOverride ?? options.allowLan ?? false;

  const mergedHeaders: Record<string, string> = {};
  if (options.headers !== undefined) {
    for (const [k, v] of Object.entries(options.headers)) {
      mergedHeaders[k] = v;
    }
  }
  if (options.apiKey !== undefined) {
    if (typeof options.apiKey !== 'string' || options.apiKey.trim().length === 0) {
      throw new Error('SystemOneClientOptions.apiKey must be a non-empty string when provided.');
    }
    if (FORBIDDEN_API_KEY_CONTROL_REGEX.test(options.apiKey)) {
      throw new Error('SystemOneClientOptions.apiKey contains forbidden C0/DEL control bytes.');
    }
    const hasAuthHeader = Object.keys(mergedHeaders).some(
      (k) => k.toLowerCase() === 'authorization',
    );
    if (hasAuthHeader) {
      throw new Error(
        'Conflicting auth options: specify either apiKey or an explicit Authorization header, not both.',
      );
    }
    mergedHeaders.Authorization = `Bearer ${options.apiKey.trim()}`;
  }
  if (options.acceptLanguage !== undefined) {
    const hasAcceptLang = Object.keys(mergedHeaders).some(
      (k) => k.toLowerCase() === 'accept-language',
    );
    if (!hasAcceptLang) {
      mergedHeaders['Accept-Language'] = options.acceptLanguage;
    }
  }

  const hasHeaders = Object.keys(mergedHeaders).length > 0;
  // Single persistent keep-alive http.Agent pool (no duplicate readyClient pool)
  const client = new LlamaUdsHttpClient({
    ...(options.socketPath !== undefined ? { socketPath: options.socketPath } : {}),
    ...(resolvedBaseUrl !== undefined ? { baseUrl: resolvedBaseUrl } : {}),
    allowLanLoopbackOverride: resolvedAllowLan,
    ...(options.allowedLanDomains !== undefined
      ? { allowedLanDomains: options.allowedLanDomains }
      : {}),
    ...(options.timeoutMs !== undefined ? { defaultTimeoutMs: options.timeoutMs } : {}),
    ...(options.maxSockets !== undefined ? { maxSockets: options.maxSockets } : {}),
    ...(options.maxResponseBytes !== undefined ? { maxResponseBytes: options.maxResponseBytes } : {}),
    ...(options.tls !== undefined ? { tls: options.tls } : {}),
    ...(options.retryOn503 !== undefined ? { retryOn503: options.retryOn503 } : {}),
    ...(hasHeaders ? { headers: mergedHeaders } : {}),
    ...(options.lookup !== undefined ? { lookup: options.lookup } : {}),
    backendLabel: 'j-decision-systemone',
  });

  const runWrapped = async <T>(fn: () => Promise<T>): Promise<T> => {
    try {
      return await fn();
    } catch (err) {
      wrapSystemOneHttpError(err);
    }
  };

  return {
    transportMode: client.transportMode,
    target: client.target,
    health(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneHealthResponse> {
      const reqArgs = resolveSystemOneRequestArgs(timeoutMsOrOptions, options.signal);
      return runWrapped(() =>
        client.getJson<SystemOneHealthResponse>('/health', reqArgs.timeoutMs, reqArgs.signal),
      );
    },
    ready(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneReadyResponse> {
      const reqArgs = resolveSystemOneRequestArgs(timeoutMsOrOptions, options.signal);
      return runWrapped(() =>
        client.getJsonNoRetry<SystemOneReadyResponse>('/ready', reqArgs.timeoutMs, reqArgs.signal),
      );
    },
    models(timeoutMsOrOptions?: number | SystemOneRequestOptions): Promise<SystemOneModelsResponse> {
      const reqArgs = resolveSystemOneRequestArgs(timeoutMsOrOptions, options.signal);
      return runWrapped(() =>
        client.getJson<SystemOneModelsResponse>('/v1/models', reqArgs.timeoutMs, reqArgs.signal),
      );
    },
    async evaluate(
      request: DecisionRequest | SystemOneEvaluateInput,
      evalOptions?: SystemOneRequestOptions,
    ): Promise<SystemOneEvaluateResponse> {
      const reqArgs = resolveSystemOneRequestArgs(evalOptions, options.signal);
      const payload = serializeEvaluatePayload(request);
      const resp = await runWrapped(() =>
        client.postJson<unknown>('/v1/systemone', payload, reqArgs.timeoutMs, reqArgs.signal),
      );
      const respObj = assertPlainRecord(resp, 'response');
      if (typeof respObj.status === 'string' && respObj.verdict === undefined && !('verdict' in respObj)) {
        throw new Error('SystemOne client error: response missing required "verdict" object.');
      }
      if (
        typeof respObj.id !== 'string' ||
        respObj.object !== 'decision.systemone' ||
        typeof respObj.model !== 'string'
      ) {
        throw new Error('SystemOne client error: malformed SystemOneEvaluateResponse envelope.');
      }
      return {
        ...(respObj as unknown as SystemOneEvaluateResponse),
        verdict: restoreVerdictInfinities(respObj.verdict),
      };
    },
    async evaluateBatch(
      items: readonly (DecisionRequest | SystemOneEvaluateInput)[],
      evalOptions?: SystemOneRequestOptions,
    ): Promise<SystemOneBatchResponse> {
      if (!Array.isArray(items) || items.length === 0) {
        throw new Error('SystemOneClient.evaluateBatch requires a non-empty array of items.');
      }
      const reqArgs = resolveSystemOneRequestArgs(evalOptions, options.signal);
      const payload = {
        items: items.map((item) => serializeEvaluatePayload(item)),
      };
      const resp = await runWrapped(() =>
        client.postJson<unknown>('/v1/systemone/batch', payload, reqArgs.timeoutMs, reqArgs.signal),
      );
      const respObj = assertPlainRecord(resp, 'batchResponse');
      if (
        typeof respObj.id !== 'string' ||
        respObj.object !== 'decision.systemone.batch' ||
        typeof respObj.model !== 'string' ||
        !Array.isArray(respObj.results)
      ) {
        throw new Error('SystemOne client error: malformed SystemOneBatchResponse envelope.');
      }
      const results: SystemOneBatchItemResult[] = respObj.results.map((rawItem, i) => {
        const itemObj = assertPlainRecord(rawItem, `batchResponse.results[${i}]`);
        if (itemObj.ok === true) {
          return {
            ...(itemObj as unknown as SystemOneBatchItemSuccess),
            verdict: restoreVerdictInfinities(itemObj.verdict),
          };
        }
        return itemObj as unknown as SystemOneBatchItemError;
      });
      return {
        id: respObj.id,
        object: 'decision.systemone.batch',
        model: respObj.model,
        results,
      };
    },
    async close(): Promise<void> {
      await client.close();
    },
  };
}
