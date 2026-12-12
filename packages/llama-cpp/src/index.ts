import {
  type BackendScoreRequest,
  type BackendScoreResult,
  type CompiledQuestionPrompt,
  type DecisionBackend,
  type ProvenanceAttestation,
  type ThoughtScoreResult,
  type ThoughtScoringOptions,
} from '@j-tech-sa/decision';
import { verifyBackendModelProvenance } from './provenance-guard.ts';
import {
  FLOAT32_MIN_LOGPROB,
  GrammarDecisionScorer,
  MissingTokenProbsError,
  extractCompletionLogProbs,
  type CompiledQuestionScoreResult,
  type GrammarDecisionScorerOptions,
  type LlamaCompletionProbEntry,
  type LlamaCompletionResponse,
  type LlamaCompletionStep,
} from './grammar-scorer.ts';
import {
  NativeDecisionsClient,
  NativeDecisionsUnsupportedError,
  type NativeDecisionItemResponse,
  type NativeDecisionsClientOptions,
  type NativeDecisionsResponse,
} from './native-decisions-client.ts';
import {
  DEFAULT_DECISION_SERVER_PORT,
  LlamaDecisionSupervisor,
  ModelProvenanceError,
  selectPreferredLlamaDevice,
  type LlamaDecisionSupervisorOptions,
} from './supervisor.ts';
import {
  createLocalEmbedderClient,
  discoverEmbedderModelId,
  type DiscoverEmbedderModelOptions,
  type DiscoveredEmbedderModelResult,
  type LocalEmbedderClient,
  type LocalEmbedderClientOptions,
} from './embedder-client.ts';
import {
  createOllamaBackend,
  extractOllamaTokenLogprobs,
  type OllamaDecisionBackend,
  type OllamaDecisionBackendOptions,
} from './ollama-adapter.ts';
import {
  SystemOneHttpError,
  createSystemOneClient,
  type SystemOneBatchItemError,
  type SystemOneBatchItemResult,
  type SystemOneBatchItemSuccess,
  type SystemOneBatchResponse,
  type SystemOneClient,
  type SystemOneClientOptions,
  type SystemOneEvaluateInput,
  type SystemOneEvaluateResponse,
  type SystemOneHealthResponse,
  type SystemOneModelsResponse,
  type SystemOneReadyResponse,
  type SystemOneRequestOptions,
  type SystemOneRiskGateResult,
} from './systemone-client.ts';
import {
  DEFAULT_MAX_BATCH_ITEMS,
  DEFAULT_SHUTDOWN_DRAIN_MS,
  DEFAULT_SHUTDOWN_PRESTOP_MS,
  MAX_RATE_LIMIT_BUCKETS,
  MIN_SYSTEMONE_API_KEY_LENGTH,
  createSystemOneServer,
  loadApiKeysFromFile,
  parseApiKeysSecretContent,
  type SystemOneApiKeyInput,
  type SystemOneAuthFailureEvent,
  type SystemOneHotReloaderMetricsSnapshot,
  type SystemOneHttpServer,
  type SystemOneOodDriftMetricsSnapshot,
  type SystemOneOpsAddress,
  type SystemOneOpsListenOptions,
  type SystemOneRateLimitOptions,
  type SystemOneReadyProbeResult,
  type SystemOneRequestEvent,
  type SystemOneServerAddress,
  type SystemOneServerOptions,
  type SystemOneTlsOptions,
  type SystemOneVerdictMeta,
} from './systemone-server.ts';
import {
  ensurePrivateSocketDirectory,
  safeChmodSocket,
  safeUnlinkSocket,
  type UdsSocketSecurityOptions,
} from './uds-socket-security.ts';
import {
  CircuitBreakerOpenError,
  DEFAULT_MAX_RESPONSE_BYTES,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  WanEgressForbiddenError,
  createSafeLocalLookup,
  getActiveTraceContext,
  parseRetryAfterHeaderMs,
  resolveW3cTraceContext,
  runWithTraceContext,
  validateAllowedLanDomains,
  validateBindHost,
  validateLocalHost,
  validateResolvedIpAddress,
  type CircuitBreakerOptions,
  type CircuitBreakerState,
  type LlamaTlsOptions,
  type LlamaTransportMode,
  type LlamaUdsHttpClientOptions,
  type RetryOn503Options,
  type ValidatedLocalHost,
  type W3cTraceContext,
} from './uds-http-client.ts';
import {
  createVllmBackend,
  extractVllmBatchTokenLogprobs,
  extractVllmTokenLogprobs,
  type VllmDecisionBackend,
  type VllmDecisionBackendOptions,
  type VllmTokenizerSafetyCheckedToken,
  type VllmTokenizerSafetyReport,
} from './vllm-adapter.ts';
import {
  CascadeHardwareCeilingError,
  DEFAULT_LOCAL_VRAM_CEILING_MIB,
  assertCascadeHardwareCeiling,
  createTieredDecisionCascade,
  type CascadeEscalationDecision,
  type CascadeEscalationPolicyContext,
  type CascadeEvaluateReturn,
  type CascadeHardwareCeilingGuardOptions,
  type CascadeRiskGateDecision,
  type CascadeRiskGateEvaluator,
  type CascadeTierConfig,
  type CascadeTierId,
  type TieredDecisionCascade,
  type TieredDecisionCascadeOptions,
  type TieredDecisionCascadeResult,
} from './cascade.ts';

export {
  CascadeHardwareCeilingError,
  CircuitBreakerOpenError,
  DEFAULT_DECISION_SERVER_PORT,
  DEFAULT_LOCAL_VRAM_CEILING_MIB,
  DEFAULT_MAX_BATCH_ITEMS,
  DEFAULT_MAX_RESPONSE_BYTES,
  DEFAULT_SHUTDOWN_DRAIN_MS,
  DEFAULT_SHUTDOWN_PRESTOP_MS,
  FLOAT32_MIN_LOGPROB,
  GrammarDecisionScorer,
  LlamaDecisionSupervisor,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  MAX_RATE_LIMIT_BUCKETS,
  MIN_SYSTEMONE_API_KEY_LENGTH,
  MissingTokenProbsError,
  ModelProvenanceError,
  NativeDecisionsClient,
  NativeDecisionsUnsupportedError,
  SystemOneHttpError,
  WanEgressForbiddenError,
  assertCascadeHardwareCeiling,
  createLocalEmbedderClient,
  createOllamaBackend,
  createSafeLocalLookup,
  createSystemOneClient,
  createSystemOneServer,
  createTieredDecisionCascade,
  createVllmBackend,
  discoverEmbedderModelId,
  ensurePrivateSocketDirectory,
  extractCompletionLogProbs,
  extractOllamaTokenLogprobs,
  extractVllmBatchTokenLogprobs,
  extractVllmTokenLogprobs,
  getActiveTraceContext,
  loadApiKeysFromFile,
  parseApiKeysSecretContent,
  parseRetryAfterHeaderMs,
  resolveW3cTraceContext,
  runWithTraceContext,
  safeChmodSocket,
  safeUnlinkSocket,
  selectPreferredLlamaDevice,
  validateAllowedLanDomains,
  validateBindHost,
  validateLocalHost,
  validateResolvedIpAddress,
  type CascadeEscalationDecision,
  type CascadeEscalationPolicyContext,
  type CascadeEvaluateReturn,
  type CascadeHardwareCeilingGuardOptions,
  type CascadeRiskGateDecision,
  type CascadeRiskGateEvaluator,
  type CascadeTierConfig,
  type CascadeTierId,
  type CircuitBreakerOptions,
  type CircuitBreakerState,
  type CompiledQuestionScoreResult,
  type DiscoverEmbedderModelOptions,
  type DiscoveredEmbedderModelResult,
  type GrammarDecisionScorerOptions,
  type LlamaCompletionProbEntry,
  type LlamaCompletionResponse,
  type LlamaCompletionStep,
  type LlamaDecisionSupervisorOptions,
  type LlamaTlsOptions,
  type LlamaTransportMode,
  type LlamaUdsHttpClientOptions,
  type LocalEmbedderClient,
  type LocalEmbedderClientOptions,
  type NativeDecisionItemResponse,
  type NativeDecisionsClientOptions,
  type NativeDecisionsResponse,
  type OllamaDecisionBackend,
  type OllamaDecisionBackendOptions,
  type RetryOn503Options,
  type SystemOneApiKeyInput,
  type SystemOneAuthFailureEvent,
  type SystemOneBatchItemError,
  type SystemOneBatchItemResult,
  type SystemOneBatchItemSuccess,
  type SystemOneBatchResponse,
  type SystemOneClient,
  type SystemOneClientOptions,
  type SystemOneEvaluateInput,
  type SystemOneEvaluateResponse,
  type SystemOneHealthResponse,
  type SystemOneHotReloaderMetricsSnapshot,
  type SystemOneHttpServer,
  type SystemOneModelsResponse,
  type SystemOneOodDriftMetricsSnapshot,
  type SystemOneOpsAddress,
  type SystemOneOpsListenOptions,
  type SystemOneRateLimitOptions,
  type SystemOneReadyProbeResult,
  type SystemOneReadyResponse,
  type SystemOneRequestEvent,
  type SystemOneRequestOptions,
  type SystemOneRiskGateResult,
  type SystemOneServerAddress,
  type SystemOneServerOptions,
  type SystemOneTlsOptions,
  type SystemOneVerdictMeta,
  type TieredDecisionCascade,
  type TieredDecisionCascadeOptions,
  type TieredDecisionCascadeResult,
  type UdsSocketSecurityOptions,
  type ValidatedLocalHost,
  type VllmDecisionBackend,
  type VllmDecisionBackendOptions,
  type VllmTokenizerSafetyCheckedToken,
  type VllmTokenizerSafetyReport,
  type W3cTraceContext,
};

export interface CreateLlamaServerBackendOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly url?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly timeoutMs?: number;
  readonly maxSockets?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly headers?: Readonly<Record<string, string>>;
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly modelSha256?: string;
  readonly loraSha256?: string;
  readonly loraId?: number;
  readonly midLayerIndex?: number;
  readonly cachePrompt?: boolean;
  readonly preferNativeEndpoint?: boolean;
  readonly returnPooledHiddenState?: boolean;
}

export interface LlamaServerBackend extends DecisionBackend {
  readonly modelId: string;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  readonly client: LlamaUdsHttpClient;
  readonly scorer: GrammarDecisionScorer;
  readonly nativeClient: NativeDecisionsClient;
  scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult>;
  scoreCompiledBatch(
    compiledQuestions: readonly CompiledQuestionPrompt[],
  ): Promise<readonly CompiledQuestionScoreResult[]>;
  close(): Promise<void>;
}

/**
 * Creates a unified `llama-server` backend implementing `DecisionBackend`
 * over a persistent Mode `0660` UDS or fail-closed loopback HTTP client.
 * When `preferNativeEndpoint` is `true`, uses `POST /v1/decisions` and
 * falls back cleanly to constrained `POST /completion` GBNF scoring on `404`/`501`.
 */
export function createLlamaServerBackend(
  options: CreateLlamaServerBackendOptions,
): LlamaServerBackend {
  if (
    options.baseUrl !== undefined &&
    options.url !== undefined &&
    options.baseUrl !== options.url
  ) {
    throw new Error('Provide either baseUrl or url to createLlamaServerBackend, not conflicting values.');
  }
  const resolvedBaseUrl = options.baseUrl ?? options.url;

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
  const provenanceAttestation: ProvenanceAttestation | undefined = provReport.attestation;
  const resolvedLicense: string | undefined = provReport.resolvedLicense;

  const client = new LlamaUdsHttpClient({
    ...(options.socketPath !== undefined ? { socketPath: options.socketPath } : {}),
    ...(resolvedBaseUrl !== undefined ? { baseUrl: resolvedBaseUrl } : {}),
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
  });

  const scorer = new GrammarDecisionScorer({
    client,
    ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
    ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
    ...(options.allowNonOsiLicense !== undefined
      ? { allowNonOsiLicense: options.allowNonOsiLicense }
      : {}),
    ...(options.allowUnverifiedLocal !== undefined
      ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
      : {}),
    ...(options.modelSha256 !== undefined ? { modelSha256: options.modelSha256 } : {}),
    ...(options.loraSha256 !== undefined ? { loraSha256: options.loraSha256 } : {}),
    ...(options.cachePrompt !== undefined ? { cachePrompt: options.cachePrompt } : {}),
    ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}),
  });

  const nativeClient = new NativeDecisionsClient({
    client,
    fallbackScorer: scorer,
    ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
    ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
    ...(options.allowNonOsiLicense !== undefined
      ? { allowNonOsiLicense: options.allowNonOsiLicense }
      : {}),
    ...(options.allowUnverifiedLocal !== undefined
      ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
      : {}),
    ...(options.modelSha256 !== undefined ? { modelSha256: options.modelSha256 } : {}),
    ...(options.loraSha256 !== undefined ? { loraSha256: options.loraSha256 } : {}),
    ...(options.loraId !== undefined ? { loraId: options.loraId } : {}),
    ...(options.midLayerIndex !== undefined ? { midLayerIndex: options.midLayerIndex } : {}),
    ...(options.cachePrompt !== undefined ? { cachePrompt: options.cachePrompt } : {}),
    ...(options.returnPooledHiddenState !== undefined
      ? { returnPooledHiddenState: options.returnPooledHiddenState }
      : {}),
    ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}),
  });

  const active: DecisionBackend = options.preferNativeEndpoint ? nativeClient : scorer;

  return {
    modelId: scorer.modelId,
    ...(provenanceAttestation !== undefined ? { provenanceAttestation } : {}),
    ...(resolvedLicense !== undefined ? { resolvedLicense } : {}),
    client,
    scorer,
    nativeClient,
    scorePass: (request: BackendScoreRequest) => active.scorePass(request),
    scoreBatch: (requests: readonly BackendScoreRequest[]) =>
      active.scoreBatch !== undefined
        ? active.scoreBatch(requests)
        : Promise.all(requests.map((r) => active.scorePass(r))),
    scoreQuestion: (compiled: CompiledQuestionPrompt) =>
      options.preferNativeEndpoint
        ? nativeClient.scoreQuestion(compiled)
        : scorer.scoreQuestion(compiled),
    scoreQuestionWithThought: (
      compiled: CompiledQuestionPrompt,
      thoughtOpts: ThoughtScoringOptions,
    ): Promise<ThoughtScoreResult> =>
      options.preferNativeEndpoint
        ? nativeClient.scoreQuestionWithThought(compiled, thoughtOpts)
        : scorer.scoreQuestionWithThought(compiled, thoughtOpts),
    scoreCompiledBatch: (compiledQuestions: readonly CompiledQuestionPrompt[]) =>
      options.preferNativeEndpoint
        ? nativeClient.scoreCompiledBatch(compiledQuestions)
        : scorer.scoreCompiledBatch(compiledQuestions),
    close: () => client.close(),
  };
}
