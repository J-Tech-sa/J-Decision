import { randomBytes } from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import {
  DecisionValidationError,
  validateCotPolicy,
  type CompiledQuestionPrompt,
  type CotBrevityProfile,
  type CotPolicy,
  type CotPolicyMode,
  type CotTriggerMode,
  type DecisionBackend,
  type PromptTemplateFormat,
  type ProvenanceAttestation,
  type ProvenanceStatus,
} from '@j-tech-sa/decision';
import {
  createLlamaServerBackend,
  createLocalEmbedderClient,
  createOllamaBackend,
  createVllmBackend,
  discoverEmbedderModelId,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  validateAllowedLanDomains,
  validateBindHost,
  validateLocalHost,
  type CircuitBreakerOptions,
  type CompiledQuestionScoreResult,
  type LlamaTlsOptions,
  type LocalEmbedderClient,
  type VllmTokenizerSafetyReport,
} from '@j-tech-sa/decision-llama';

export type CliBackendKind = 'llama' | 'vllm' | 'ollama';

export interface CliScoringBackend extends DecisionBackend {
  readonly recommendedRadixBase?: number;
  readonly slaTier?: 'zero_dropout_production' | 'dev_best_effort';
  readonly provenanceStatus?: ProvenanceStatus;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  scoreQuestion(compiled: CompiledQuestionPrompt): Promise<CompiledQuestionScoreResult>;
  verifyTokenizerSafety?(
    tokens?: readonly string[],
    timeoutMs?: number,
  ): Promise<VllmTokenizerSafetyReport>;
  close(): Promise<void>;
}

export interface CreateCliScoringBackendInput {
  readonly backendRaw?: string;
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLan?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly tls?: LlamaTlsOptions;
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly headers?: Readonly<Record<string, string>>;
  readonly maxLogprobs?: number;
  readonly maxBatchConcurrency?: number;
  readonly timeoutMs?: number;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly preferNativeEndpoint?: boolean;
  readonly returnPooledHiddenState?: boolean;
}

const RFC7230_TOKEN_REGEX = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
const ENV_VAR_NAME_REGEX = /^[A-Za-z_][A-Za-z0-9_]*$/;

export function parseCliBackendKind(raw: string | undefined): CliBackendKind {
  const value = raw ?? 'llama';
  if (value !== 'llama' && value !== 'vllm' && value !== 'ollama') {
    throw new CliUsageError(
      `Invalid "--backend" value "${value}"; expected llama | vllm | ollama.`,
    );
  }
  return value;
}

export function parsePromptTemplateFlag(raw: string | undefined): PromptTemplateFormat | undefined {
  if (raw === undefined) {
    return undefined;
  }
  if (
    raw !== 'raw' &&
    raw !== 'chatml' &&
    raw !== 'gemma_turn' &&
    raw !== 'k2_horizon' &&
    raw !== 'granite4' &&
    raw !== 'ministral3' &&
    raw !== 'llama3' &&
    raw !== 'allam' &&
    raw !== 'phi4' &&
    raw !== 'mistral_v03'
  ) {
    throw new CliUsageError(
      `Invalid "--prompt-template" value "${raw}"; expected raw | chatml | gemma_turn | k2_horizon | granite4 | ministral3 | llama3 | allam | phi4 | mistral_v03.`,
    );
  }
  return raw;
}

/**
 * Validates a local POSIX UDS socket path against NUL bytes, `.sock` extension, and `sun_path` bounds.
 */
export function validateCliSocketPath(rawSocket: string, flagName = '--socket'): string {
  const trimmed = rawSocket.trim();
  if (rawSocket.includes('\0') || trimmed.length === 0) {
    throw new CliUsageError(`Invalid local socket path for ${flagName}.`);
  }
  if (!trimmed.endsWith('.sock')) {
    throw new CliUsageError(
      `Local UDS socket path for ${flagName} must end with ".sock" for llama-server --host parsing.`,
    );
  }
  if (Buffer.byteLength(trimmed, 'utf8') > 107) {
    throw new CliUsageError(
      `Local UDS socket path for ${flagName} exceeds POSIX sun_path limit (107 UTF-8 bytes).`,
    );
  }
  return trimmed;
}

/**
 * Parses `--allowed-lan-domains` (comma-separated or repeatable suffix list such as `.svc,.svc.cluster.local,.bank.internal`)
 * and validates strictly via `validateAllowedLanDomains`.
 */
export function parseAllowedLanDomainsFlag(parsed: ParsedFlags): readonly string[] | undefined {
  const multi = parsed.multiValues.get('allowed-lan-domains');
  const single = parsed.values.get('allowed-lan-domains');
  const rawEntries: string[] = [];
  if (multi !== undefined && multi.length > 0) {
    for (const chunk of multi) {
      for (const part of chunk.split(',')) {
        const t = part.trim();
        if (t.length > 0) {
          rawEntries.push(t);
        }
      }
    }
  } else if (single !== undefined) {
    for (const part of single.split(',')) {
      const t = part.trim();
      if (t.length > 0) {
        rawEntries.push(t);
      }
    }
  }
  if (rawEntries.length === 0) {
    return undefined;
  }
  return validateAllowedLanDomains(rawEntries);
}

/**
 * Reads a PEM certificate, CA bundle, or private key safely via `O_NOFOLLOW | O_NONBLOCK`,
 * enforcing `0600`/`0640` permissions and UID/`fsGroup` ownership for private keys.
 */
export async function readTlsPemFileNoFollow(
  filePath: string,
  flagName: string,
  options?: { readonly isPrivateKey?: boolean; readonly allowFsgroupDir?: boolean },
): Promise<string> {
  const fh = await fs.open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new CliUsageError(`Refusing ${flagName} "${filePath}": expected a regular non-symlink file.`);
    }
    if (st.size === 0 || st.size > 1024 * 1024) {
      throw new CliUsageError(`Refusing ${flagName} "${filePath}": PEM size must be between 1 B and 1 MiB.`);
    }
    if (options?.isPrivateKey === true) {
      if (typeof process.getuid === 'function' && st.uid !== process.getuid()) {
        const allowFsgroup = options.allowFsgroupDir === true;
        const allowedGroup =
          allowFsgroup &&
          ((typeof process.getgid === 'function' && process.getgid() === st.gid) ||
            (typeof process.getgroups === 'function' && process.getgroups().includes(st.gid)));
        if (!allowedGroup) {
          throw new CliUsageError(
            `Refusing ${flagName} "${filePath}": owned by uid ${st.uid}, expected ${process.getuid()}.`,
          );
        }
      }
      if ((st.mode & 0o037) !== 0) {
        throw new CliUsageError(
          `Refusing ${flagName} "${filePath}": overly permissive mode ${(st.mode & 0o777).toString(8)} (expected 0600 or 0640).`,
        );
      }
    }
    const raw = (await fh.readFile('utf8')).trim();
    if (raw.length === 0 || !raw.includes('-----BEGIN')) {
      throw new CliUsageError(`${flagName} "${filePath}" does not contain valid PEM data.`);
    }
    return raw;
  } finally {
    await fh.close();
  }
}

/**
 * Loads optional outbound TLS 1.3 / mTLS options from `--upstream-ca`, `--upstream-cert`, and `--upstream-key`.
 * Strictly enforces `minVersion: 'TLSv1.3'` and `rejectUnauthorized: true` (zero `--insecure` flags).
 */
export async function loadUpstreamTlsOptions(
  parsed: ParsedFlags,
  options?: { readonly allowFsgroupDir?: boolean },
): Promise<LlamaTlsOptions | undefined> {
  const caPath = parsed.values.get('upstream-ca');
  const certPath = parsed.values.get('upstream-cert');
  const keyPath = parsed.values.get('upstream-key');
  if (caPath === undefined && certPath === undefined && keyPath === undefined) {
    return undefined;
  }
  if ((certPath !== undefined) !== (keyPath !== undefined)) {
    throw new CliUsageError(
      'Outbound mTLS requires both "--upstream-cert <pem>" and "--upstream-key <pem>" together.',
    );
  }
  const allowFsgroupDir = options?.allowFsgroupDir === true;
  const ca =
    caPath !== undefined
      ? await readTlsPemFileNoFollow(caPath, '--upstream-ca', { allowFsgroupDir })
      : undefined;
  const cert =
    certPath !== undefined
      ? await readTlsPemFileNoFollow(certPath, '--upstream-cert', { allowFsgroupDir })
      : undefined;
  const key =
    keyPath !== undefined
      ? await readTlsPemFileNoFollow(keyPath, '--upstream-key', {
          isPrivateKey: true,
          allowFsgroupDir,
        })
      : undefined;
  return {
    minVersion: 'TLSv1.3',
    rejectUnauthorized: true,
    ...(ca !== undefined ? { ca } : {}),
    ...(cert !== undefined ? { cert } : {}),
    ...(key !== undefined ? { key } : {}),
  };
}

/**
 * Validates a local `http:` or `https:` URL using `validateLocalHost` (Saudi PDPL Art. 29 guard).
 */
export function validateCliHttpUrl(
  rawUrl: string,
  allowLan = false,
  flagName = '--url',
  allowedLanDomains?: readonly string[],
): URL {
  const trimmed = rawUrl.trim();
  let parsedUrl: URL;
  try {
    parsedUrl = new URL(trimmed);
  } catch (err) {
    throw new CliUsageError(
      `Invalid URL "${rawUrl}" for ${flagName}: ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  if (
    parsedUrl.username !== '' ||
    parsedUrl.password !== '' ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/?#]*@/.test(trimmed)
  ) {
    throw new CliUsageError(
      `Embedded URL credentials are not permitted for ${flagName} ("${rawUrl}").`,
    );
  }
  validateLocalHost(parsedUrl.hostname, allowLan, allowedLanDomains);
  if (parsedUrl.protocol !== 'http:' && parsedUrl.protocol !== 'https:') {
    throw new CliUsageError(
      `Unsupported protocol "${parsedUrl.protocol}" for ${flagName}; local http: or https: required.`,
    );
  }
  return parsedUrl;
}

/**
 * Validates a bind host passed to `--listen-host`, permitting wildcard `0.0.0.0`/`::`
 * strictly when `--allow-lan` or `--allow-container-bind` is enabled.
 */
export function validateCliBindHost(
  rawHost: string,
  allowBindAll = false,
): string {
  return validateBindHost(rawHost, allowBindAll).bareHost;
}

function nonEmptyDiscoveredString(val: unknown): string | undefined {
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : undefined;
}

async function tryGetDiscoveryJson(
  client: LlamaUdsHttpClient,
  reqPath: string,
  timeoutMs: number,
): Promise<unknown | undefined> {
  try {
    return await client.getJson<unknown>(reqPath, timeoutMs);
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

export interface DiscoveredModelIdResult {
  readonly modelId: string;
  readonly source: 'v1_models' | 'api_tags' | 'props' | 'default_local_gguf';
}

function normalizeDiscoveredModelId(raw: string): string {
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
  const base = nonEmptyDiscoveredString(path.basename(raw.replace(/\\/g, '/')));
  return base ?? raw;
}

/**
 * Auto-discovers the active model identifier from `/v1/models`, Ollama `/api/tags`,
 * or `llama-server` `/props`, falling back cleanly to `'local-gguf'` on `llama` when unadvertised.
 */
export async function discoverModelId(input: {
  readonly backendKind: CliBackendKind;
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLan: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly tls?: LlamaTlsOptions;
  readonly headers?: Readonly<Record<string, string>>;
  readonly timeoutMs: number;
}): Promise<DiscoveredModelIdResult> {
  const client = new LlamaUdsHttpClient({
    ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
    ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
    allowLanLoopbackOverride: input.allowLan,
    ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
    ...(input.tls !== undefined ? { tls: input.tls } : {}),
    defaultTimeoutMs: input.timeoutMs,
    ...(input.headers !== undefined ? { headers: input.headers } : {}),
    retryOn503: { maxRetries: 0 },
  });
  try {
    const modelsResp = await tryGetDiscoveryJson(client, '/v1/models', input.timeoutMs);
    if (typeof modelsResp === 'object' && modelsResp !== null) {
      const rec = modelsResp as {
        readonly data?: readonly { readonly id?: unknown }[];
        readonly models?: readonly { readonly model?: unknown; readonly name?: unknown }[];
      };
      const firstId = nonEmptyDiscoveredString(rec.data?.[0]?.id);
      if (firstId !== undefined) {
        return { modelId: normalizeDiscoveredModelId(firstId), source: 'v1_models' };
      }
      const altId =
        nonEmptyDiscoveredString(rec.models?.[0]?.model) ??
        nonEmptyDiscoveredString(rec.models?.[0]?.name);
      if (altId !== undefined) {
        return { modelId: normalizeDiscoveredModelId(altId), source: 'v1_models' };
      }
    }

    if (input.backendKind === 'ollama') {
      const tagsResp = await tryGetDiscoveryJson(client, '/api/tags', input.timeoutMs);
      if (typeof tagsResp === 'object' && tagsResp !== null) {
        const tags = tagsResp as {
          readonly models?: readonly { readonly name?: unknown; readonly model?: unknown }[];
        };
        const firstTag =
          nonEmptyDiscoveredString(tags.models?.[0]?.name) ??
          nonEmptyDiscoveredString(tags.models?.[0]?.model);
        if (firstTag !== undefined) {
          return { modelId: normalizeDiscoveredModelId(firstTag), source: 'api_tags' };
        }
      }
      throw new Error(
        'Unable to auto-discover modelId from Ollama /v1/models or /api/tags; pass --model-id <id>.',
      );
    }

    if (input.backendKind === 'vllm') {
      throw new Error(
        'Unable to auto-discover modelId from vLLM /v1/models (data[0].id missing); pass --model-id <id>.',
      );
    }

    const propsResp = await tryGetDiscoveryJson(client, '/props', input.timeoutMs);
    if (typeof propsResp === 'object' && propsResp !== null) {
      const props = propsResp as {
        readonly model_alias?: unknown;
        readonly model?: unknown;
        readonly model_path?: unknown;
        readonly default_generation_settings?: { readonly model?: unknown };
      };
      const alias = nonEmptyDiscoveredString(props.model_alias);
      if (alias !== undefined) {
        return { modelId: normalizeDiscoveredModelId(alias), source: 'props' };
      }
      const defaultModel = nonEmptyDiscoveredString(props.default_generation_settings?.model);
      if (defaultModel !== undefined) {
        return { modelId: normalizeDiscoveredModelId(defaultModel), source: 'props' };
      }
      const rawModel = nonEmptyDiscoveredString(props.model);
      if (rawModel !== undefined) {
        return { modelId: normalizeDiscoveredModelId(rawModel), source: 'props' };
      }
      const modelPath = nonEmptyDiscoveredString(props.model_path);
      if (modelPath !== undefined) {
        const base = nonEmptyDiscoveredString(path.basename(modelPath.replace(/\\/g, '/')));
        if (base !== undefined) {
          return { modelId: base, source: 'props' };
        }
      }
    }

    return { modelId: 'local-gguf', source: 'default_local_gguf' };
  } finally {
    await client.close();
  }
}

const FORBIDDEN_SECRET_ENV_CONTROL_REGEX = /[\x00-\x1f\x7f]/;

/**
 * Reads a required secret from `process.env[envVarName]` after validating identifier syntax
 * and rejecting ASCII control characters (`\r`, `\n`, `\0`, C0/DEL), returning the trimmed secret.
 */
export function readRequiredSecretEnv(envVarName: string, flagName: string): string {
  const trimmedName = envVarName.trim();
  if (!ENV_VAR_NAME_REGEX.test(trimmedName)) {
    throw new CliUsageError(
      `Invalid environment variable name "${envVarName}" for ${flagName}.`,
    );
  }
  const value = process.env[trimmedName];
  if (typeof value !== 'string' || value.trim().length === 0) {
    throw new CliUsageError(
      `Environment variable "${trimmedName}" required by ${flagName} is unset or empty.`,
    );
  }
  if (FORBIDDEN_SECRET_ENV_CONTROL_REGEX.test(value)) {
    throw new CliUsageError(
      `Environment variable "${trimmedName}" for ${flagName} contains forbidden C0/DEL control characters.`,
    );
  }
  return value.trim();
}

/**
 * Parses repeatable `--header "Name: Value"` and `--api-key-env <ENV>` flags into validated HTTP headers.
 */
const FORBIDDEN_CLI_HEADER_NAMES = new Set([
  'host',
  'content-length',
  'connection',
  'content-type',
  'transfer-encoding',
  'te',
  'upgrade',
]);

// Reject all C0 control bytes except HTAB (0x09) and reject DEL (0x7f)
const FORBIDDEN_CLI_HEADER_VALUE_REGEX = /[\x00-\x08\x0a-\x1f\x7f]/;

export function parseHeadersAndApiKey(
  parsed: ParsedFlags,
  options?: { readonly apiKeyFlag?: string; readonly headerFlag?: string },
): Record<string, string> | undefined {
  const apiKeyFlag = options?.apiKeyFlag ?? 'api-key-env';
  const headerFlag = options?.headerFlag ?? 'header';

  const rawHeaders =
    parsed.multiValues.get(headerFlag) ??
    (parsed.values.has(headerFlag) ? [parsed.values.get(headerFlag)!] : []);
  const headers: Record<string, string> = {};
  const lowerToKey = new Map<string, string>();

  for (const rawHeader of rawHeaders) {
    const colonIdx = rawHeader.indexOf(':');
    if (colonIdx <= 0) {
      throw new CliUsageError(
        `Invalid --${headerFlag} value "${rawHeader}"; expected "Name: Value".`,
      );
    }
    const name = rawHeader.slice(0, colonIdx).trim();
    const rawValue = rawHeader.slice(colonIdx + 1);
    if (!RFC7230_TOKEN_REGEX.test(name)) {
      throw new CliUsageError(`Invalid HTTP header name "${name}" in --${headerFlag}.`);
    }
    const lower = name.toLowerCase();
    if (FORBIDDEN_CLI_HEADER_NAMES.has(lower) || lower.startsWith('proxy-')) {
      throw new CliUsageError(
        `Forbidden HTTP header "${name}" in --${headerFlag}: hop-by-hop and framing headers cannot be overridden.`,
      );
    }
    if (FORBIDDEN_CLI_HEADER_VALUE_REGEX.test(rawValue)) {
      throw new CliUsageError(
        `Invalid C0/DEL control character in value for header "${name}".`,
      );
    }
    const value = rawValue.trim();
    if (value.length === 0) {
      throw new CliUsageError(`Header "${name}" in --${headerFlag} requires a non-empty value.`);
    }
    const existingKey = lowerToKey.get(lower);
    if (existingKey !== undefined && existingKey !== name) {
      delete headers[existingKey];
    }
    lowerToKey.set(lower, name);
    headers[name] = value;
  }

  const apiKeyEnv = parsed.values.get(apiKeyFlag);
  if (apiKeyEnv !== undefined) {
    const secret = readRequiredSecretEnv(apiKeyEnv, `--${apiKeyFlag}`);
    if (FORBIDDEN_CLI_HEADER_VALUE_REGEX.test(secret)) {
      throw new CliUsageError(
        `Environment variable "${apiKeyEnv}" for --${apiKeyFlag} contains forbidden C0/DEL control characters.`,
      );
    }
    if (lowerToKey.has('authorization')) {
      throw new CliUsageError(
        `Conflicting auth flags: specify either --${apiKeyFlag} or an explicit Authorization --${headerFlag}, not both.`,
      );
    }
    headers.Authorization = `Bearer ${secret}`;
  }

  return Object.keys(headers).length > 0 ? headers : undefined;
}

/**
 * Parses `--embedder-api-key-env <ENV>` and repeatable `--embedder-header "Name: Value"`
 * strictly for embedder sidecars so LLM backend secrets never leak to external embedder hosts.
 */
export function parseEmbedderHeaders(
  parsed: ParsedFlags,
): Record<string, string> | undefined {
  return parseHeadersAndApiKey(parsed, {
    apiKeyFlag: 'embedder-api-key-env',
    headerFlag: 'embedder-header',
  });
}

/**
 * Parses `--ood-embedder-dim <N|full>` (default `preserveFullDim: true` when omitted or `'full'`).
 */
export function parseOodEmbedderDimFlag(raw: string | undefined): {
  readonly preserveFullDim: boolean;
  readonly targetDim?: number;
} {
  if (raw === undefined || raw.trim().toLowerCase() === 'full') {
    return { preserveFullDim: true };
  }
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 8) {
    throw new CliUsageError(
      `Invalid "--ood-embedder-dim" value "${raw}"; expected "full" or an integer >= 8.`,
    );
  }
  return { preserveFullDim: false, targetDim: n };
}

/**
 * Resolves `--embedder-model-license` (or optional alias `--ood-embedder-model-license`).
 */
export function parseEmbedderModelLicenseFlag(parsed: ParsedFlags): string | undefined {
  const primary = parsed.values.get('embedder-model-license');
  const alias = parsed.values.get('ood-embedder-model-license');
  if (primary !== undefined && alias !== undefined && primary !== alias) {
    throw new CliUsageError(
      'Conflicting flags "--embedder-model-license" and "--ood-embedder-model-license".',
    );
  }
  return primary ?? alias;
}

/**
 * Resolves two equivalent CLI value flag aliases (e.g. `--backend-url` / `--url` or `--input` / `--dataset`),
 * failing closed with `CliUsageError` when both are provided with conflicting values.
 */
export function parseAliasedValueFlag(
  parsed: ParsedFlags,
  primary: string,
  alias: string,
): string | undefined {
  const pVal = parsed.values.get(primary);
  const aVal = parsed.values.get(alias);
  if (pVal !== undefined && aVal !== undefined && pVal !== aVal) {
    throw new CliUsageError(`Conflicting flags "--${primary}" and "--${alias}".`);
  }
  return pVal ?? aVal;
}

/**
 * Resolves two equivalent boolean CLI flag aliases (e.g. `--ood-embedder-allow-lan` / `--embedder-allow-lan`).
 */
export function parseAliasedBooleanFlag(
  parsed: ParsedFlags,
  primary: string,
  alias: string,
): boolean {
  return parsed.booleans.has(primary) || parsed.booleans.has(alias);
}

/**
 * Resolves `--ood` / `--ood-index` path aliases cleanly across `serve`, `verify`, and `eval`.
 */
export function parseOodArtifactPathFlag(parsed: ParsedFlags): string | undefined {
  return parseAliasedValueFlag(parsed, 'ood-index', 'ood');
}

/**
 * Parses and validates optional `--cot-mode`, `--cot-max-tokens`, `--cot-latency-budget-ms`,
 * `--cot-trigger`, `--cot-confidence-threshold`, `--cot-brevity-profile`, `--cot-calibrator`,
 * and `--cot-conformal` flags into a normalized `CotPolicy`.
 */
export function parseCotPolicyFromFlags(parsed: ParsedFlags): CotPolicy | undefined {
  const cotCalPath = parsed.values.get('cot-calibrator');
  const cotConfPath = parsed.values.get('cot-conformal');
  const cotMaxTokens = parsed.values.has('cot-max-tokens')
    ? parseIntegerFlag(parsed.values, 'cot-max-tokens', 512, { min: 16, max: 2048 })
    : undefined;
  const cotLatencyBudgetMs = parsed.values.has('cot-latency-budget-ms')
    ? parseFiniteNumberFlag(parsed.values, 'cot-latency-budget-ms', 5_000, { min: 1 })
    : undefined;
  const cotTriggerRaw = parsed.values.get('cot-trigger');
  const cotTrigger =
    cotTriggerRaw !== undefined
      ? (cotTriggerRaw as CotTriggerMode)
      : undefined;
  const cotConfidenceThreshold = parsed.values.has('cot-confidence-threshold')
    ? parseFiniteNumberFlag(parsed.values, 'cot-confidence-threshold', 0.85, {
        min: 0,
        max: 1,
        exclusiveMin: true,
      })
    : undefined;
  const cotBrevityRaw = parsed.values.get('cot-brevity-profile');
  const brevityProfile =
    cotBrevityRaw !== undefined
      ? (cotBrevityRaw as CotBrevityProfile)
      : undefined;
  const cotModeRaw = parsed.values.get('cot-mode');
  if (
    cotModeRaw === undefined &&
    cotMaxTokens === undefined &&
    cotLatencyBudgetMs === undefined &&
    cotCalPath === undefined &&
    cotConfPath === undefined &&
    cotTrigger === undefined &&
    cotConfidenceThreshold === undefined &&
    brevityProfile === undefined
  ) {
    return undefined;
  }
  const inferredMode = (cotModeRaw ?? 'selective') as CotPolicyMode;
  return validateCotPolicy({
    mode: inferredMode,
    ...(cotMaxTokens !== undefined ? { maxThoughtTokens: cotMaxTokens } : {}),
    ...(cotLatencyBudgetMs !== undefined ? { latencyBudgetMs: cotLatencyBudgetMs } : {}),
    ...(cotTrigger !== undefined ? { cotTrigger } : {}),
    ...(cotConfidenceThreshold !== undefined ? { cotConfidenceThreshold } : {}),
    ...(brevityProfile !== undefined ? { brevityProfile } : {}),
  });
}

export interface CreateCliEmbedderInput {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLan?: boolean;
  readonly allowedLanDomains?: readonly string[];
  readonly tls?: LlamaTlsOptions;
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly headers?: Readonly<Record<string, string>>;
  readonly timeoutMs?: number;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly targetDim?: number;
  readonly preserveFullDim?: boolean;
  readonly socketFlag?: string;
  readonly urlFlag?: string;
}

/**
 * Validates embedder endpoint flags and creates a local `LocalEmbedderClient` when configured.
 */
export function createCliEmbedderClient(
  input: CreateCliEmbedderInput,
): LocalEmbedderClient | undefined {
  const socketFlag = input.socketFlag ?? '--embedder-socket';
  const urlFlag = input.urlFlag ?? '--embedder-url';
  if (input.socketPath !== undefined && input.baseUrl !== undefined) {
    throw new CliUsageError(`Specify either "${socketFlag}" or "${urlFlag}", not both.`);
  }
  if (input.socketPath === undefined && input.baseUrl === undefined) {
    return undefined;
  }
  if (input.socketPath !== undefined) {
    validateCliSocketPath(input.socketPath, socketFlag);
  }
  if (input.baseUrl !== undefined) {
    validateCliHttpUrl(input.baseUrl, input.allowLan ?? false, urlFlag, input.allowedLanDomains);
  }
  return createLocalEmbedderClient({
    ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
    ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
    ...(input.allowLan !== undefined ? { allowLanLoopbackOverride: input.allowLan } : {}),
    ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
    ...(input.tls !== undefined ? { tls: input.tls } : {}),
    ...(input.modelId !== undefined ? { modelId: input.modelId } : {}),
    ...(input.modelLicense !== undefined ? { modelLicense: input.modelLicense } : {}),
    ...(input.allowNonOsiLicense !== undefined
      ? { allowNonOsiLicense: input.allowNonOsiLicense }
      : {}),
    ...(input.allowUnverifiedLocal !== undefined
      ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
      : {}),
    ...(input.headers !== undefined ? { headers: input.headers } : {}),
    ...(input.timeoutMs !== undefined ? { timeoutMs: input.timeoutMs } : {}),
    ...(input.circuitBreaker !== undefined ? { circuitBreaker: input.circuitBreaker } : {}),
    ...(input.targetDim !== undefined ? { targetDim: input.targetDim } : {}),
    ...(input.targetDim === undefined
      ? { preserveFullDim: input.preserveFullDim ?? true }
      : { preserveFullDim: false }),
  });
}

/**
 * Validates embedder endpoint flags, auto-discovers `modelId` from `/v1/models`, `/api/tags`, or `/props`
 * when omitted (verifying Gate J provenance fail-closed), and returns a configured `LocalEmbedderClient`.
 */
export async function resolveCliEmbedderClient(
  input: CreateCliEmbedderInput,
): Promise<LocalEmbedderClient | undefined> {
  const socketFlag = input.socketFlag ?? '--embedder-socket';
  const urlFlag = input.urlFlag ?? '--embedder-url';
  if (input.socketPath !== undefined && input.baseUrl !== undefined) {
    throw new CliUsageError(`Specify either "${socketFlag}" or "${urlFlag}", not both.`);
  }
  if (input.socketPath === undefined && input.baseUrl === undefined) {
    return undefined;
  }
  if (input.socketPath !== undefined) {
    validateCliSocketPath(input.socketPath, socketFlag);
  }
  if (input.baseUrl !== undefined) {
    validateCliHttpUrl(input.baseUrl, input.allowLan ?? false, urlFlag, input.allowedLanDomains);
  }

  let resolvedModelId = input.modelId?.trim();
  if (resolvedModelId === undefined || resolvedModelId.length === 0) {
    try {
      const discovered = await discoverEmbedderModelId({
        ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
        ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
        ...(input.allowLan !== undefined ? { allowLanLoopbackOverride: input.allowLan } : {}),
        ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
        ...(input.tls !== undefined ? { tls: input.tls } : {}),
        ...(input.modelLicense !== undefined ? { modelLicense: input.modelLicense } : {}),
        ...(input.allowNonOsiLicense !== undefined
          ? { allowNonOsiLicense: input.allowNonOsiLicense }
          : {}),
        ...(input.allowUnverifiedLocal !== undefined
          ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
          : {}),
        ...(input.headers !== undefined ? { headers: input.headers } : {}),
        ...(input.timeoutMs !== undefined ? { timeoutMs: input.timeoutMs } : {}),
      });
      resolvedModelId = discovered.modelId;
    } catch (err) {
      if (err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED') {
        throw err;
      }
      if (!input.allowUnverifiedLocal) {
        throw err;
      }
      resolvedModelId = undefined;
    }
  }

  return createCliEmbedderClient({
    ...input,
    ...(resolvedModelId !== undefined ? { modelId: resolvedModelId } : {}),
  });
}

export function createCliScoringBackend(input: CreateCliScoringBackendInput): {
  readonly backendKind: CliBackendKind;
  readonly modelId: string;
  readonly backend: CliScoringBackend;
} {
  const backendKind = parseCliBackendKind(input.backendRaw);
  const modelId = input.modelId ?? 'local-gguf';
  if ((backendKind === 'vllm' || backendKind === 'ollama') && input.modelId === undefined) {
    throw new CliUsageError(
      `"--model-id <id>" is required when --backend ${backendKind} is selected.`,
    );
  }
  if (input.socketPath !== undefined) {
    validateCliSocketPath(input.socketPath, '--socket');
  }
  if (input.baseUrl !== undefined) {
    validateCliHttpUrl(input.baseUrl, input.allowLan ?? false, '--url', input.allowedLanDomains);
  }

  if (backendKind === 'vllm') {
    return {
      backendKind,
      modelId,
      backend: createVllmBackend({
        ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
        ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
        ...(input.allowLan !== undefined ? { allowLanLoopbackOverride: input.allowLan } : {}),
        ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
        ...(input.tls !== undefined ? { tls: input.tls } : {}),
        modelId,
        ...(input.modelLicense !== undefined ? { modelLicense: input.modelLicense } : {}),
        ...(input.allowNonOsiLicense !== undefined
          ? { allowNonOsiLicense: input.allowNonOsiLicense }
          : {}),
        ...(input.allowUnverifiedLocal !== undefined
          ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
          : {}),
        ...(input.headers !== undefined ? { headers: input.headers } : {}),
        ...(input.maxLogprobs !== undefined ? { maxLogprobs: input.maxLogprobs } : {}),
        ...(input.maxBatchConcurrency !== undefined
          ? { maxBatchConcurrency: input.maxBatchConcurrency }
          : {}),
        ...(input.timeoutMs !== undefined ? { timeoutMs: input.timeoutMs } : {}),
        ...(input.circuitBreaker !== undefined ? { circuitBreaker: input.circuitBreaker } : {}),
      }),
    };
  }
  if (backendKind === 'ollama') {
    return {
      backendKind,
      modelId,
      backend: createOllamaBackend({
        ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
        ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
        ...(input.allowLan !== undefined ? { allowLanLoopbackOverride: input.allowLan } : {}),
        ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
        ...(input.tls !== undefined ? { tls: input.tls } : {}),
        modelId,
        ...(input.modelLicense !== undefined ? { modelLicense: input.modelLicense } : {}),
        ...(input.allowNonOsiLicense !== undefined
          ? { allowNonOsiLicense: input.allowNonOsiLicense }
          : {}),
        ...(input.allowUnverifiedLocal !== undefined
          ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
          : {}),
        ...(input.headers !== undefined ? { headers: input.headers } : {}),
        ...(input.maxLogprobs !== undefined ? { maxLogprobs: input.maxLogprobs } : {}),
        ...(input.maxBatchConcurrency !== undefined
          ? { maxBatchConcurrency: input.maxBatchConcurrency }
          : {}),
        ...(input.timeoutMs !== undefined ? { timeoutMs: input.timeoutMs } : {}),
        ...(input.circuitBreaker !== undefined ? { circuitBreaker: input.circuitBreaker } : {}),
      }),
    };
  }

  return {
    backendKind,
    modelId,
    backend: createLlamaServerBackend({
      ...(input.socketPath !== undefined ? { socketPath: input.socketPath } : {}),
      ...(input.baseUrl !== undefined ? { baseUrl: input.baseUrl } : {}),
      ...(input.allowLan !== undefined ? { allowLanLoopbackOverride: input.allowLan } : {}),
      ...(input.allowedLanDomains !== undefined ? { allowedLanDomains: input.allowedLanDomains } : {}),
      ...(input.tls !== undefined ? { tls: input.tls } : {}),
      ...(input.modelId !== undefined ? { modelId: input.modelId } : {}),
      ...(input.modelLicense !== undefined ? { modelLicense: input.modelLicense } : {}),
      ...(input.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: input.allowNonOsiLicense }
        : {}),
      ...(input.allowUnverifiedLocal !== undefined
        ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
        : {}),
      ...(input.headers !== undefined ? { headers: input.headers } : {}),
      ...(input.preferNativeEndpoint !== undefined ? { preferNativeEndpoint: input.preferNativeEndpoint } : {}),
      ...(input.returnPooledHiddenState !== undefined
        ? { returnPooledHiddenState: input.returnPooledHiddenState }
        : {}),
      ...(input.timeoutMs !== undefined ? { timeoutMs: input.timeoutMs } : {}),
      ...(input.circuitBreaker !== undefined ? { circuitBreaker: input.circuitBreaker } : {}),
    }),
  };
}

/**
 * Executes an async mapper over `items` with bounded concurrency while preserving output order.
 */
export async function runBoundedConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) {
    return [];
  }
  const workerCount = Math.max(1, Math.min(Math.trunc(concurrency), items.length));
  const out = new Array<R>(items.length);
  let nextIndex = 0;

  const worker = async (): Promise<void> => {
    while (true) {
      const idx = nextIndex;
      if (idx >= items.length) {
        return;
      }
      nextIndex += 1;
      out[idx] = await fn(items[idx]!, idx);
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => worker()));
  return out;
}

/**
 * Injectable output streams for running CLI commands cleanly in tests or subprocesses.
 */
export interface CliIo {
  readonly stdout: (text: string) => void;
  readonly stderr: (text: string) => void;
}

export const DEFAULT_CLI_IO: CliIo = {
  stdout: (text: string) => {
    process.stdout.write(text);
  },
  stderr: (text: string) => {
    process.stderr.write(text);
  },
};

/**
 * Error thrown when CLI arguments or options are invalid.
 */
export class CliUsageError extends Error {
  readonly code = 'ERR_CLI_USAGE' as const;
  readonly exitCode = 2;

  constructor(message: string) {
    super(message);
    this.name = 'CliUsageError';
  }
}

export interface FlagSchema {
  readonly valueFlags: ReadonlySet<string>;
  readonly booleanFlags: ReadonlySet<string>;
  readonly multiValueFlags?: ReadonlySet<string>;
}

export interface ParsedFlags {
  readonly values: ReadonlyMap<string, string>;
  readonly multiValues: ReadonlyMap<string, readonly string[]>;
  readonly booleans: ReadonlySet<string>;
  readonly explicitFalseBooleans?: ReadonlySet<string>;
  readonly positionals: readonly string[];
}

/**
 * Parses `--flag value`, `--flag=value`, repeatable multi-value flags, boolean flags, and `-h`/`--help` strictly.
 * Fails closed on unknown flags or missing values.
 */
export function parseCliFlags(args: readonly string[], schema: FlagSchema): ParsedFlags {
  const values = new Map<string, string>();
  const multiValues = new Map<string, string[]>();
  const booleans = new Set<string>();
  const explicitFalseBooleans = new Set<string>();
  const positionals: string[] = [];

  for (let i = 0; i < args.length; i += 1) {
    const token = args[i];
    if (token === undefined) {
      continue;
    }

    if (token === '-h' || token === '--help') {
      booleans.add('help');
      continue;
    }

    if (token === '--') {
      for (let j = i + 1; j < args.length; j += 1) {
        const rest = args[j];
        if (rest !== undefined) {
          positionals.push(rest);
        }
      }
      break;
    }

    if (!token.startsWith('--')) {
      if (token.startsWith('-') && token.length > 1) {
        throw new CliUsageError(`Unknown short flag "${token}".`);
      }
      positionals.push(token);
      continue;
    }

    const eqIdx = token.indexOf('=');
    const flagName = eqIdx >= 0 ? token.slice(2, eqIdx) : token.slice(2);
    const inlineValue = eqIdx >= 0 ? token.slice(eqIdx + 1) : undefined;

    if (schema.booleanFlags.has(flagName)) {
      if (inlineValue !== undefined) {
        if (inlineValue === 'true') {
          booleans.add(flagName);
          explicitFalseBooleans.delete(flagName);
        } else if (inlineValue === 'false') {
          booleans.delete(flagName);
          explicitFalseBooleans.add(flagName);
        } else {
          throw new CliUsageError(`Boolean flag "--${flagName}" does not accept value "${inlineValue}".`);
        }
      } else {
        booleans.add(flagName);
        explicitFalseBooleans.delete(flagName);
      }
      continue;
    }

    const isMulti = schema.multiValueFlags?.has(flagName) ?? false;
    if (schema.valueFlags.has(flagName) || isMulti) {
      let value = inlineValue;
      if (value === undefined) {
        const next = args[i + 1];
        if (next === undefined || next.startsWith('--')) {
          throw new CliUsageError(`Flag "--${flagName}" requires a value.`);
        }
        value = next;
        i += 1;
      }
      if (value.trim().length === 0) {
        throw new CliUsageError(`Flag "--${flagName}" requires a non-empty value.`);
      }
      values.set(flagName, value);
      if (isMulti) {
        const existing = multiValues.get(flagName);
        if (existing !== undefined) {
          existing.push(value);
        } else {
          multiValues.set(flagName, [value]);
        }
      }
      continue;
    }

    throw new CliUsageError(`Unknown flag "--${flagName}".`);
  }

  return { values, multiValues, booleans, explicitFalseBooleans, positionals };
}

export function parseFiniteNumberFlag(
  values: ReadonlyMap<string, string>,
  name: string,
  defaultValue: number,
  constraints?: {
    readonly min?: number;
    readonly max?: number;
    readonly exclusiveBounds?: boolean;
    readonly exclusiveMin?: boolean;
    readonly exclusiveMax?: boolean;
  },
): number {
  const raw = values.get(name);
  if (raw === undefined) {
    return defaultValue;
  }
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) {
    throw new CliUsageError(`Flag "--${name}" must be a finite number (got "${raw}").`);
  }
  const exMin = constraints?.exclusiveMin ?? constraints?.exclusiveBounds ?? false;
  const exMax = constraints?.exclusiveMax ?? constraints?.exclusiveBounds ?? false;
  if (constraints?.min !== undefined) {
    const bad = exMin ? parsed <= constraints.min : parsed < constraints.min;
    if (bad) {
      throw new CliUsageError(
        `Flag "--${name}" must be ${exMin ? '>' : '>='} ${constraints.min} (got ${parsed}).`,
      );
    }
  }
  if (constraints?.max !== undefined) {
    const bad = exMax ? parsed >= constraints.max : parsed > constraints.max;
    if (bad) {
      throw new CliUsageError(
        `Flag "--${name}" must be ${exMax ? '<' : '<='} ${constraints.max} (got ${parsed}).`,
      );
    }
  }
  return parsed;
}

export function parseIntegerFlag(
  values: ReadonlyMap<string, string>,
  name: string,
  defaultValue: number,
  constraints?: { readonly min?: number; readonly max?: number },
): number {
  const parsed = parseFiniteNumberFlag(values, name, defaultValue, constraints);
  if (!Number.isInteger(parsed)) {
    throw new CliUsageError(`Flag "--${name}" must be an integer (got ${parsed}).`);
  }
  return parsed;
}

export interface JsonlRecordWithLine {
  readonly lineNumber: number;
  readonly record: Record<string, unknown>;
}

/**
 * Reads a non-empty UTF-8 JSONL file, rejecting empty files or malformed lines.
 */
export async function readJsonlFile(filePath: string): Promise<readonly JsonlRecordWithLine[]> {
  const raw = await fs.readFile(filePath, 'utf8');
  const lines = raw.split('\n');
  const records: JsonlRecordWithLine[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const line = lines[i];
    if (line === undefined || line.trim().length === 0) {
      continue;
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      throw new Error(
        `Invalid JSON in "${filePath}" at line ${i + 1}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      throw new Error(`Expected JSON object in "${filePath}" at line ${i + 1}.`);
    }
    records.push({
      lineNumber: i + 1,
      record: parsed as Record<string, unknown>,
    });
  }

  if (records.length === 0) {
    throw new Error(`JSONL file "${filePath}" contains zero records.`);
  }
  return records;
}

/**
 * Reads and parses a regular JSON object file safely (`O_NOFOLLOW | O_NONBLOCK`, bounded byte size).
 */
export async function readJsonObjectFile(
  filePath: string,
  options?: { readonly maxBytes?: number },
): Promise<Record<string, unknown>> {
  const maxBytes = options?.maxBytes ?? 64 * 1024 * 1024;
  const fh = await fs.open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  let raw: string;
  try {
    const stat = await fh.stat();
    if (!stat.isFile()) {
      throw new CliUsageError(
        `Refusing to read "${filePath}": expected a regular non-symlink file.`,
      );
    }
    if (stat.size > maxBytes) {
      throw new CliUsageError(
        `Refusing to read "${filePath}": file size (${stat.size} bytes) exceeds ${maxBytes}-byte safety limit.`,
      );
    }
    raw = await fh.readFile('utf8');
    if (Buffer.byteLength(raw, 'utf8') > maxBytes) {
      throw new CliUsageError(
        `Refusing to read "${filePath}": payload exceeds ${maxBytes}-byte safety limit.`,
      );
    }
  } finally {
    await fh.close();
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(raw);
  } catch (err) {
    throw new Error(
      `Invalid JSON in "${filePath}": ${err instanceof Error ? err.message : String(err)}`,
    );
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new Error(`Expected JSON object in "${filePath}".`);
  }
  return parsed as Record<string, unknown>;
}

/**
 * Atomically writes formatted JSON to disk via temp-file + `fs.rename`, creating parent directories if needed.
 */
export async function writeJsonFile(filePath: string, value: unknown): Promise<void> {
  await fs.mkdir(path.dirname(filePath), { recursive: true });
  const content = `${JSON.stringify(value, null, 2)}\n`;
  const tmpPath = `${filePath}.tmp.${process.pid}.${randomBytes(6).toString('hex')}`;
  try {
    await fs.writeFile(tmpPath, content, 'utf8');
    await fs.rename(tmpPath, filePath);
  } catch (err) {
    try {
      await fs.unlink(tmpPath);
    } catch {
      // Best-effort cleanup of temp artifact
    }
    throw err;
  }
}
