import path from 'node:path';
import {
  type ModelProvenanceReport,
  type ProvenanceAttestation,
  type Stage0Embedder,
  type Stage0EmbedderMode,
} from '@j-tech-sa/decision';
import {
  assertRuntimeResponseModelProvenance,
  verifyBackendModelProvenance,
} from './provenance-guard.ts';
import {
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  type CircuitBreakerOptions,
  type LlamaTlsOptions,
  type RetryOn503Options,
} from './uds-http-client.ts';

export interface LocalEmbedderClientOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  /**
   * When true and `modelId` is omitted, lazily discovers the embedder `modelId`
   * from `/v1/models`, `/api/tags`, or `/props` and verifies Gate J provenance before embedding.
   */
  readonly autoDiscoverModelId?: boolean;
  readonly endpoint?: 'auto' | '/embedding' | '/v1/embeddings';
  readonly targetDim?: number;
  readonly preserveFullDim?: boolean;
  readonly mode?: Stage0EmbedderMode;
  readonly timeoutMs?: number;
  readonly maxSockets?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly headers?: Readonly<Record<string, string>>;
}

export interface DiscoveredEmbedderModelResult {
  readonly modelId: string;
  readonly source: 'v1_models' | 'api_tags' | 'props';
  readonly provenance: ModelProvenanceReport;
}

export interface DiscoverEmbedderModelOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly timeoutMs?: number;
  readonly tls?: LlamaTlsOptions;
  readonly headers?: Readonly<Record<string, string>>;
}

export interface LocalEmbedderClient extends Stage0Embedder {
  readonly client: LlamaUdsHttpClient;
  readonly provenanceAttestation?: ProvenanceAttestation | undefined;
  readonly resolvedLicense?: string | undefined;
  close(): Promise<void>;
}

function extractEmbeddingArray(resp: unknown): readonly number[] {
  if (Array.isArray(resp) && resp.length > 0) {
    const first = resp[0] as { readonly embedding?: unknown };
    if (Array.isArray(first?.embedding)) {
      const inner = first.embedding;
      if (Array.isArray(inner[0])) {
        return inner[0] as readonly number[];
      }
      return inner as readonly number[];
    }
  }
  if (typeof resp === 'object' && resp !== null) {
    const rec = resp as {
      readonly embedding?: unknown;
      readonly embeddings?: unknown;
      readonly data?: readonly { readonly embedding?: unknown }[];
    };
    if (Array.isArray(rec.embedding)) {
      return rec.embedding as readonly number[];
    }
    if (Array.isArray(rec.embeddings) && rec.embeddings.length > 0) {
      const firstEmbed = rec.embeddings[0];
      if (Array.isArray(firstEmbed)) {
        return firstEmbed as readonly number[];
      }
      if (typeof firstEmbed === 'number') {
        return rec.embeddings as readonly number[];
      }
    }
    const firstData = rec.data?.[0]?.embedding;
    if (Array.isArray(firstData)) {
      return firstData as readonly number[];
    }
  }
  throw new Error('Local embedding sidecar returned unexpected embedding response format.');
}

export function stripEndpointFromBaseUrl(baseUrl: string | undefined): {
  readonly sanitizedBaseUrl?: string;
  readonly inferredEndpoint?: '/embedding' | '/v1/embeddings';
} {
  if (baseUrl === undefined) {
    return {};
  }
  const trimmed = baseUrl.trim();
  if (trimmed.length === 0) {
    return { sanitizedBaseUrl: trimmed };
  }
  let end = trimmed.length;
  while (end > 0 && trimmed.charCodeAt(end - 1) === 0x2f /* '/' */) {
    end -= 1;
  }
  const withoutTrailingSlash = end === trimmed.length ? trimmed : trimmed.slice(0, end);
  if (withoutTrailingSlash.endsWith('/v1/embeddings')) {
    return {
      sanitizedBaseUrl: withoutTrailingSlash.slice(0, -'/v1/embeddings'.length),
      inferredEndpoint: '/v1/embeddings',
    };
  }
  if (withoutTrailingSlash.endsWith('/embedding')) {
    return {
      sanitizedBaseUrl: withoutTrailingSlash.slice(0, -'/embedding'.length),
      inferredEndpoint: '/embedding',
    };
  }
  return { sanitizedBaseUrl: trimmed };
}

function nonEmptyString(value: unknown): string | undefined {
  if (typeof value !== 'string') {
    return undefined;
  }
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function normalizeDiscoveredEmbedderId(raw: string): string {
  const looksLikePath =
    raw.startsWith('/') ||
    raw.startsWith('\\') ||
    raw.startsWith('./') ||
    raw.startsWith('../') ||
    /^[A-Za-z]:[\\/]/.test(raw) ||
    /\.gguf$/i.test(raw);
  if (!looksLikePath) {
    return raw;
  }
  return nonEmptyString(path.basename(raw.replace(/\\/g, '/'))) ?? raw;
}

async function tryGetEmbedderDiscoveryJson(
  client: LlamaUdsHttpClient,
  reqPath: string,
  timeoutMs: number | undefined,
  signal?: AbortSignal,
): Promise<unknown> {
  try {
    return await client.getJson<unknown>(reqPath, timeoutMs, signal);
  } catch (err) {
    if (err instanceof LlamaServerHttpError && (err.statusCode === 401 || err.statusCode === 403)) {
      throw err;
    }
    if (
      err instanceof LlamaServerHttpError &&
      (err.statusCode === 404 || err.statusCode === 405 || err.statusCode === 501)
    ) {
      return undefined;
    }
    throw err;
  }
}

async function discoverEmbedderModelFromClient(
  client: LlamaUdsHttpClient,
  timeoutMs: number | undefined,
  signal?: AbortSignal,
): Promise<{ readonly modelId: string; readonly source: 'v1_models' | 'api_tags' | 'props' }> {
  const modelsResp = await tryGetEmbedderDiscoveryJson(client, '/v1/models', timeoutMs, signal);
  if (typeof modelsResp === 'object' && modelsResp !== null) {
    const rec = modelsResp as {
      readonly data?: readonly { readonly id?: unknown }[];
      readonly models?: readonly { readonly model?: unknown; readonly name?: unknown }[];
    };
    const dataIds = (rec.data ?? [])
      .map((entry) => nonEmptyString(entry?.id))
      .filter((id): id is string => id !== undefined);
    const preferredDataId = dataIds.find((id) => /embed/i.test(id)) ?? dataIds[0];
    if (preferredDataId !== undefined) {
      return { modelId: normalizeDiscoveredEmbedderId(preferredDataId), source: 'v1_models' };
    }
    const modelIds = (rec.models ?? [])
      .map((entry) => nonEmptyString(entry?.model) ?? nonEmptyString(entry?.name))
      .filter((id): id is string => id !== undefined);
    const preferredModelId = modelIds.find((id) => /embed/i.test(id)) ?? modelIds[0];
    if (preferredModelId !== undefined) {
      return { modelId: normalizeDiscoveredEmbedderId(preferredModelId), source: 'v1_models' };
    }
  }

  const tagsResp = await tryGetEmbedderDiscoveryJson(client, '/api/tags', timeoutMs, signal);
  if (typeof tagsResp === 'object' && tagsResp !== null) {
    const rec = tagsResp as {
      readonly models?: readonly { readonly name?: unknown; readonly model?: unknown }[];
    };
    const tagIds = (rec.models ?? [])
      .map((entry) => nonEmptyString(entry?.name) ?? nonEmptyString(entry?.model))
      .filter((id): id is string => id !== undefined);
    const preferredTag = tagIds.find((id) => /embed/i.test(id)) ?? tagIds[0];
    if (preferredTag !== undefined) {
      return { modelId: normalizeDiscoveredEmbedderId(preferredTag), source: 'api_tags' };
    }
  }

  const propsResp = await tryGetEmbedderDiscoveryJson(client, '/props', timeoutMs, signal);
  if (typeof propsResp === 'object' && propsResp !== null) {
    const props = propsResp as {
      readonly model_alias?: unknown;
      readonly model?: unknown;
      readonly model_path?: unknown;
      readonly default_generation_settings?: { readonly model?: unknown };
    };
    const candidate =
      nonEmptyString(props.model_alias) ??
      nonEmptyString(props.default_generation_settings?.model) ??
      nonEmptyString(props.model) ??
      nonEmptyString(props.model_path);
    if (candidate !== undefined) {
      return { modelId: normalizeDiscoveredEmbedderId(candidate), source: 'props' };
    }
  }

  throw new Error(
    'Unable to auto-discover embedder modelId from /v1/models, /api/tags, or /props; pass --embedder-model-id <id> (or --ood-embedder-model-id <id>).',
  );
}

/**
 * Queries a local embedding sidecar (`/v1/models`, `/api/tags`, or `/props`) strictly behind
 * `validateLocalHost` to auto-discover its active `modelId` and verify Gate J provenance.
 */
export async function discoverEmbedderModelId(
  options: DiscoverEmbedderModelOptions,
): Promise<DiscoveredEmbedderModelResult> {
  const { sanitizedBaseUrl } = stripEndpointFromBaseUrl(options.baseUrl);
  const client = new LlamaUdsHttpClient({
    ...(options.socketPath !== undefined ? { socketPath: options.socketPath } : {}),
    ...(sanitizedBaseUrl !== undefined ? { baseUrl: sanitizedBaseUrl } : {}),
    ...(options.allowLanLoopbackOverride !== undefined
      ? { allowLanLoopbackOverride: options.allowLanLoopbackOverride }
      : {}),
    ...(options.allowedLanDomains !== undefined
      ? { allowedLanDomains: options.allowedLanDomains }
      : {}),
    ...(options.timeoutMs !== undefined ? { defaultTimeoutMs: options.timeoutMs } : {}),
    ...(options.tls !== undefined ? { tls: options.tls } : {}),
    ...(options.headers !== undefined ? { headers: options.headers } : {}),
    retryOn503: { maxRetries: 0 },
    backendLabel: 'embedder',
  });
  try {
    const discovered = await discoverEmbedderModelFromClient(client, options.timeoutMs);
    const provenance = verifyBackendModelProvenance({
      modelId: discovered.modelId,
      ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
      ...(options.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: options.allowNonOsiLicense }
        : {}),
      ...(options.allowUnverifiedLocal !== undefined
        ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
        : {}),
    });
    return {
      modelId: discovered.modelId,
      source: discovered.source,
      provenance,
    };
  } finally {
    await client.close();
  }
}

/**
 * Local UDS / loopback embedding client for opt-in `Stage-0` / OOD pre-routing
 * strictly behind `validateLocalHost` and Gate J provenance verification.
 */
export function createLocalEmbedderClient(
  options: LocalEmbedderClientOptions,
): LocalEmbedderClient {
  const trimmedInitialModelId = options.modelId?.trim();
  const deferDiscovery =
    options.autoDiscoverModelId === true &&
    (trimmedInitialModelId === undefined || trimmedInitialModelId.length === 0);

  let resolvedProvReport: ModelProvenanceReport | undefined;
  if (!deferDiscovery) {
    resolvedProvReport = verifyBackendModelProvenance({
      ...(options.modelId !== undefined ? { modelId: options.modelId } : {}),
      ...(options.modelLicense !== undefined ? { modelLicense: options.modelLicense } : {}),
      ...(options.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: options.allowNonOsiLicense }
        : {}),
      ...(options.allowUnverifiedLocal !== undefined
        ? { allowUnverifiedLocal: options.allowUnverifiedLocal }
        : {}),
    });
  }
  let resolvedModelId = trimmedInitialModelId && trimmedInitialModelId.length > 0
    ? trimmedInitialModelId
    : 'local-embedder';
  let discoveredOnce = !deferDiscovery;
  let pendingDiscovery: Promise<void> | undefined;
  const modelLicense = options.modelLicense;
  const allowNonOsiLicense = options.allowNonOsiLicense ?? false;
  const allowUnverifiedLocal = options.allowUnverifiedLocal ?? false;
  const preserveFullDim =
    options.targetDim === undefined ? (options.preserveFullDim ?? true) : false;
  const targetDim = preserveFullDim ? undefined : (options.targetDim ?? 128);
  if (targetDim !== undefined && (!Number.isInteger(targetDim) || targetDim < 1)) {
    throw new Error(`Invalid targetDim "${String(targetDim)}"; expected integer >= 1.`);
  }
  const { sanitizedBaseUrl, inferredEndpoint } = stripEndpointFromBaseUrl(options.baseUrl);
  const configuredEndpoint: 'auto' | '/embedding' | '/v1/embeddings' =
    options.endpoint ?? inferredEndpoint ?? 'auto';
  let resolvedEndpoint: '/embedding' | '/v1/embeddings' | undefined =
    configuredEndpoint === 'auto' ? undefined : configuredEndpoint;
  const mode: Stage0EmbedderMode = options.mode ?? 'local_sidecar';

  const client = new LlamaUdsHttpClient({
    ...(options.socketPath !== undefined ? { socketPath: options.socketPath } : {}),
    ...(sanitizedBaseUrl !== undefined ? { baseUrl: sanitizedBaseUrl } : {}),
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
    backendLabel: 'embedder',
  });

  const ensureDiscoveredModelId = async (signal?: AbortSignal): Promise<void> => {
    if (discoveredOnce) {
      return;
    }
    if (pendingDiscovery === undefined) {
      pendingDiscovery = (async () => {
        const discovered = await discoverEmbedderModelFromClient(client, options.timeoutMs, signal);
        const report = verifyBackendModelProvenance({
          modelId: discovered.modelId,
          ...(modelLicense !== undefined ? { modelLicense } : {}),
          ...(allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
          ...(allowUnverifiedLocal ? { allowUnverifiedLocal: true } : {}),
        });
        resolvedModelId = discovered.modelId;
        resolvedProvReport = report;
        discoveredOnce = true;
      })().finally(() => {
        pendingDiscovery = undefined;
      });
    }
    await pendingDiscovery;
  };

  const postToEndpoint = async (
    endpoint: '/embedding' | '/v1/embeddings',
    text: string,
    signal?: AbortSignal,
  ): Promise<unknown> => {
    const payload =
      endpoint === '/v1/embeddings'
        ? {
            model: resolvedModelId,
            input: text,
            ...(targetDim !== undefined ? { dimensions: targetDim } : {}),
          }
        : { content: text };
    return client.postJson<unknown>(endpoint, payload, options.timeoutMs, signal);
  };

  return {
    get modelId(): string {
      return resolvedModelId;
    },
    mode,
    client,
    get provenanceAttestation(): ProvenanceAttestation | undefined {
      return resolvedProvReport?.attestation;
    },
    get resolvedLicense(): string | undefined {
      return resolvedProvReport?.resolvedLicense;
    },
    async embed(
      text: string,
      embedOptions?: { readonly signal?: AbortSignal },
    ): Promise<Float32Array> {
      const signal = embedOptions?.signal;
      if (!discoveredOnce) {
        await ensureDiscoveredModelId(signal);
      }
      let resp: unknown;
      if (resolvedEndpoint !== undefined) {
        resp = await postToEndpoint(resolvedEndpoint, text, signal);
      } else {
        try {
          resp = await postToEndpoint('/embedding', text, signal);
          resolvedEndpoint = '/embedding';
        } catch (err) {
          if (
            err instanceof LlamaServerHttpError &&
            (err.statusCode === 404 || err.statusCode === 405)
          ) {
            resolvedEndpoint = '/v1/embeddings';
            resp = await postToEndpoint('/v1/embeddings', text, signal);
          } else {
            throw err;
          }
        }
      }

      if (
        typeof resp === 'object' &&
        resp !== null &&
        'model' in resp &&
        typeof (resp as { readonly model?: unknown }).model === 'string'
      ) {
        assertRuntimeResponseModelProvenance((resp as { readonly model: string }).model, {
          modelId: resolvedModelId,
          ...(modelLicense !== undefined ? { modelLicense } : {}),
          ...(allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
          allowUnverifiedLocal,
        });
      }

      const raw = extractEmbeddingArray(resp);
      if (raw.length === 0) {
        throw new Error('Local embedding sidecar returned an empty embedding vector.');
      }
      const outDim = targetDim ?? raw.length;
      if (targetDim !== undefined && raw.length < targetDim) {
        throw new Error(
          `Embedding sidecar returned ${raw.length} dims, fewer than targetDim=${targetDim}.`,
        );
      }
      const out = new Float32Array(outDim);
      let normSq = 0;
      for (let i = 0; i < outDim; i += 1) {
        const v = raw[i]!;
        if (typeof v !== 'number' || !Number.isFinite(v)) {
          throw new Error(`Non-finite embedding coordinate at index ${i}.`);
        }
        out[i] = v;
        normSq += v * v;
      }
      if (normSq > 0) {
        const inv = 1 / Math.sqrt(normSq);
        for (let i = 0; i < outDim; i += 1) {
          out[i] = out[i]! * inv;
        }
      }
      return out;
    },
    close: () => client.close(),
  };
}
