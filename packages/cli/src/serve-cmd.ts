import { createHash, createPublicKey, type KeyObject } from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import fs from 'node:fs/promises';
import {
  DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS,
  DEFAULT_SERVER_MAX_LLM_SUBCALLS,
  DEFAULT_SERVER_MAX_PASS2_BUCKETS,
  DEFAULT_SERVER_MAX_QUESTIONS,
  DEFAULT_SERVER_MIN_RADIX_BASE,
  DecisionValidationError,
  createArtifactHotReloader,
  createDecisionEngine,
  detectPromptTemplateFromModelId,
  parseStage0PreRouterArtifact,
  type ArtifactHotReloader,
  type CotPolicyMode,
  type Stage0PreRouterConfig,
} from '@j-tech-sa/decision';
import {
  DEFAULT_SHUTDOWN_DRAIN_MS,
  DEFAULT_SHUTDOWN_PRESTOP_MS,
  LlamaServerHttpError,
  MAX_RATE_LIMIT_BUCKETS,
  MIN_SYSTEMONE_API_KEY_LENGTH,
  createSystemOneServer,
  LlamaUdsHttpClient,
  loadApiKeysFromFile,
  parseApiKeysSecretContent,
  validateBindHost,
  type CircuitBreakerOptions,
  type LocalEmbedderClient,
  type SystemOneApiKeyInput,
  type SystemOneHttpServer,
  type SystemOneOpsListenOptions,
  type SystemOneRateLimitOptions,
  type SystemOneReadyProbeResult,
  type SystemOneServerAddress,
  type SystemOneTlsOptions,
} from '@j-tech-sa/decision-llama';
import {
  createComplianceRulePack,
  createDecisionRiskGate,
  createOodDriftMonitor,
  ShadowOverrideLogger,
  type AuditSigAlg,
  type AuditSigningKeyConfig,
  type ComplianceRulePreset,
} from '@j-tech-sa/decision-taac';
import {
  CliUsageError,
  createCliScoringBackend,
  DEFAULT_CLI_IO,
  discoverModelId,
  loadUpstreamTlsOptions,
  parseAliasedBooleanFlag,
  parseAliasedValueFlag,
  parseAllowedLanDomainsFlag,
  parseCliBackendKind,
  parseCliFlags,
  parseCotPolicyFromFlags,
  parseEmbedderHeaders,
  parseEmbedderModelLicenseFlag,
  parseFiniteNumberFlag,
  parseHeadersAndApiKey,
  parseIntegerFlag,
  parseOodArtifactPathFlag,
  parseOodEmbedderDimFlag,
  parsePromptTemplateFlag,
  readJsonObjectFile,
  readRequiredSecretEnv,
  readTlsPemFileNoFollow,
  resolveCliEmbedderClient,
  type CliBackendKind,
  type CliIo,
  type FlagSchema,
  type ParsedFlags,
} from './cli-utils.ts';

export type ServeBackendKind = CliBackendKind;

export interface ServeCommandStartResult {
  readonly ok: true;
  readonly once: boolean;
  readonly backend: ServeBackendKind;
  readonly modelId: string;
  readonly address: SystemOneServerAddress;
  readonly calibrated: boolean;
  readonly hotReloadEnabled: boolean;
  readonly riskGateEnabled: boolean;
  readonly stage0Enabled: boolean;
  readonly oodEmbedderEnabled: boolean;
  readonly shadowLogEnabled: boolean;
  readonly allowClientCotOverride: boolean;
  readonly cotMode: CotPolicyMode;
  readonly server: SystemOneHttpServer;
  readonly shadowLogger?: ShadowOverrideLogger;
  /** Live-reloads mounted API keys, audit signing key, PII key secrets, and TLS certs (invoked on SIGHUP). */
  reloadSecrets(): Promise<{
    readonly apiKeysReloaded: boolean;
    readonly auditSigningKeyRotated: boolean;
    readonly piiKeysRotated: boolean;
    readonly tlsReloaded: boolean;
  }>;
  close(): Promise<void>;
}

const SERVE_FLAGS: FlagSchema = {
  valueFlags: new Set([
    'config',
    'backend',
    'socket',
    'backend-url',
    'url',
    'listen-host',
    'listen-port',
    'listen-socket',
    'listen-api-key-env',
    'listen-api-keys-env',
    'listen-api-keys-file',
    'api-keys-reload-ms',
    'tls-cert',
    'tls-key',
    'tls-client-ca',
    'ops-listen-host',
    'ops-listen-port',
    'upstream-ca',
    'upstream-cert',
    'upstream-key',
    'model-id',
    'model-license',
    'api-key-env',
    'embedder-api-key-env',
    'prompt-template',
    'calibrator',
    'conformal',
    'cot-conformal',
    'ood',
    'ood-index',
    'artifact-manifest',
    'artifact-signing-pubkey',
    'ood-embedder-socket',
    'ood-embedder-url',
    'ood-embedder-model-id',
    'embedder-socket',
    'embedder-url',
    'embedder-model-id',
    'embedder-model-license',
    'ood-embedder-model-license',
    'ood-embedder-dim',
    'radix-base',
    'max-logprobs',
    'max-questions',
    'max-high-assurance-rotations',
    'min-radix-base',
    'max-llm-subcalls',
    'max-concurrent-requests',
    'max-body-bytes',
    'request-timeout-ms',
    'circuit-breaker-threshold',
    'circuit-breaker-reset-ms',
    'rate-limit-rps',
    'rate-limit-burst',
    'rate-limit-max-buckets',
    'trust-proxy-hops',
    'taac-rules',
    'guard-questions',
    'min-allow-confidence',
    'deny-threshold',
    'hot-reload-ms',
    'timeout-ms',
    'shutdown-prestop-ms',
    'shutdown-drain-ms',
    'stage0',
    'stage0-questions',
    'stage0-min-confidence',
    'stage0-embedder-socket',
    'stage0-embedder-url',
    'stage0-model-id',
    'shadow-log',
    'shadow-hash-salt-env',
    'shadow-hash-salt-file',
    'audit-signing-key-id',
    'audit-signing-key-env',
    'audit-signing-key-pem',
    'audit-max-bytes',
    'cot-mode',
    'cot-max-tokens',
    'cot-latency-budget-ms',
    'cot-calibrator',
    'cot-trigger',
    'cot-confidence-threshold',
    'cot-brevity-profile',
  ]),
  multiValueFlags: new Set(['header', 'embedder-header', 'allowed-lan-domains']),
  booleanFlags: new Set([
    'json',
    'allow-lan',
    'allow-container-bind',
    'allow-unauthenticated-bind',
    'allow-uncalibrated',
    'allow-non-osi-license',
    'allow-unverified-local',
    'allow-client-cot-override',
    'allow-unsalted-shadow-log',
    'allow-fsgroup-dir',
    'audit-all-verdicts',
    'audit-fail-closed',
    'audit-siem-stdout',
    'redact-snippets-hash-only',
    'no-redact-snippets-hash-only',
    'hot-reload',
    'prior-debiasing',
    'no-prior-debiasing',
    'once',
    'risk-gate',
    'stage0-allow-lan',
    'ood-embedder-allow-lan',
    'embedder-allow-lan',
  ]),
};

export const SERVE_USAGE = `Usage: j-decision serve (--socket <llama.sock> | --backend-url <http(s)://127.0.0.1:port> | --config <serve.json>) [options]

Options:
  --config <file.json>             Load JSON configuration file (CLI flags override config entries)
  --backend <llama|vllm|ollama>    Local scoring backend adapter (default: llama)
  --socket <path.sock>             Upstream backend Mode 0660 UDS socket path
  --backend-url <url>              Upstream backend local HTTP(S) URL (alias: --url)
  --model-id <id>                  Model identifier (auto-discovered from /v1/models or /api/tags if omitted)
  --model-license <spdx>           Optional explicit SPDX license identifier for Gate J
  --allow-non-osi-license          Opt-in to non-PRC community-licensed weights (e.g. Llama-3.1/3.3; PRC & copyleft still blocked)
  --allow-unverified-local         Allow non-PRC local models lacking Gate J metadata
  --api-key-env <ENV>              Read upstream Bearer API key from environment variable for LLM backend
  --header <Name: Value>           Repeatable custom HTTP header for LLM backend
  --embedder-api-key-env <ENV>     Optional Bearer API key ENV for Stage-0 / OOD embedding sidecar
  --embedder-header <Name: Value>  Optional repeatable HTTP header for Stage-0 / OOD embedding sidecar
  --prompt-template <fmt>          raw | chatml | gemma_turn | k2_horizon | granite4 | ministral3 | llama3 | allam | phi4 | mistral_v03 (auto-detected from --model-id if omitted)
  --listen-host <host>             /v1/systemone bind host (default: 127.0.0.1)
  --listen-port <port>             /v1/systemone bind port (default: 4460)
  --listen-socket <path.sock>      Listen on Mode 0660 UDS instead of TCP
  --listen-api-key-env <ENV>       Require Bearer API key(s) from ENV on /v1/* (>= 32 chars each; supports comma/newline multi-key ring)
  --listen-api-keys-env <ENV>      Alias for --listen-api-key-env (e.g. J_DECISION_API_KEYS)
  --listen-api-keys-file <path>    Mounted Secret file (O_NOFOLLOW, 0600/0640) live-reloaded on SIGHUP/poll
  --api-keys-reload-ms <ms>        Poll interval for --listen-api-keys-file (default: 5000)
  --tls-cert <file.pem>            Inbound TLS 1.3 server certificate PEM (live-reloaded via setSecureContext on SIGHUP)
  --tls-key <file.pem>             Inbound TLS 1.3 server private key PEM (O_NOFOLLOW, 0600/0640)
  --tls-client-ca <file.pem>       Inbound mTLS client CA PEM (enforces req.socket.authorized on /v1/*; probes stay reachable)
  --ops-listen-host <host>         Optional loopback plaintext ops listener host for /health, /ready, /metrics (default: 127.0.0.1)
  --ops-listen-port <port>         Optional plaintext ops listener port (/health, /ready, /metrics only; blocks /v1/*)
  --upstream-ca <file.pem>         Outbound TLS 1.3 CA bundle PEM for upstream LLM/embedder verification
  --upstream-cert <file.pem>       Outbound mTLS client certificate PEM for upstream LLM/embedder
  --upstream-key <file.pem>        Outbound mTLS client private key PEM (O_NOFOLLOW, 0600/0640)
  --allowed-lan-domains <suffixes> Suffix-only private LAN DNS allowlist (e.g. .svc,.svc.cluster.local,.bank.internal; rejects * and public TLDs)
  --allow-unauthenticated-bind     Explicitly allow non-loopback binds without inbound Bearer auth
  --calibrator <path.json>         StratifiedTemperatureCalibrator JSON path
  --conformal <path.json>          SplitConformalArtifact JSON path
  --cot-conformal <path.json>      Separate SplitConformalArtifact JSON for System-2 CoT answers
  --ood-index <path.json>          OodIndexArtifact JSON path
  --ood <path.json>                Alias for --ood-index
  --artifact-manifest <file.json>  Ed25519-signed atomic bundle manifest.json for ArtifactHotReloader
  --artifact-signing-pubkey <path> Ed25519 public key PEM or JSON key-map for --artifact-manifest verification
  --ood-embedder-socket <sock>     Optional local UDS embedding sidecar socket for OOD checks
  --ood-embedder-url <url>         Optional local HTTP(S) embedding sidecar URL for OOD checks
  --ood-embedder-model-id <id>     OOD embedder model identifier override (Gate J checked)
  --embedder-model-license <spdx>  Explicit SPDX license identifier for embedder Gate J verification
  --ood-embedder-dim <N|full>      OOD embedder output dimensionality (default: full)
  --ood-embedder-allow-lan         Allow RFC1918/mDNS/Compose LAN host for --ood-embedder-url
  --hot-reload                     Enable atomic ArtifactHotReloader on artifact paths
  --hot-reload-ms <ms>             ArtifactHotReloader poll interval in ms (default: 2000)
  --radix-base <2..62>             Generalized Radix branching base (default: 16 for vllm/ollama, 62 for llama)
  --max-logprobs <2..20>           Max token logprobs requested from vllm/ollama
  --max-questions <N>              Max questions per HTTP request (default: 16)
  --max-high-assurance-rotations <1..4> Max cyclic rotations allowed per request (default: 4)
  --min-radix-base <2..62>         Minimum client-supplied radixBase allowed per request (default: 16)
  --max-llm-subcalls <N>           Max worst-case LLM sub-calls per HTTP request (default: 64)
  --max-concurrent-requests <N>    Max concurrent in-flight /v1/systemone requests (default: 32)
  --max-body-bytes <N>             Max HTTP request payload size in bytes (default: 1048576)
  --request-timeout-ms <ms>        Inbound HTTP request timeout in ms (default: 120000)
  --circuit-breaker-threshold <N>  Upstream consecutive 5xx/network failures to trip circuit breaker (default: 5; 0 disables)
  --circuit-breaker-reset-ms <ms>  Upstream circuit breaker open reset window in ms (default: 10000)
  --taac-rules <preset>            gcc | global | gcc_and_global Layer-0 compliance rule pack
  --risk-gate                      Enable RiskGate evaluation on /v1/systemone verdicts (requires --calibrator, --conformal, & --ood-index unless --allow-uncalibrated)
  --allow-uncalibrated             Explicitly permit non-production RiskGate serving without full calibration artifacts (emits UNCALIBRATED_SINGLETON_BYPASS)
  --guard-questions <q1,q2>        Comma-separated noul question IDs treated as RiskGate security/safety guards
  --min-allow-confidence <0..1>    RiskGate minimum calibrated confidence required for allow (default: 0.85)
  --deny-threshold <0..1>          RiskGate guard deny probability threshold (default: 0.85)
  --stage0 <artifact.json>         Enable opt-in Stage-0 128D micro pre-router artifact
  --stage0-questions <q1,q2>       Comma-separated question IDs eligible for Stage-0 routing
  --stage0-min-confidence <float>  Override Stage-0 confidence threshold in (0, 1]
  --stage0-embedder-socket <sock>  Optional local UDS embedder sidecar socket for Stage-0
  --stage0-embedder-url <url>      Optional local HTTP(S) embedder sidecar URL for Stage-0
  --stage0-model-id <id>           Embedder model identifier override (Gate J checked)
  --stage0-allow-lan               Allow RFC1918/mDNS/Compose LAN host for --stage0-embedder-url
  --shadow-log <path.jsonl>        Log PDPL Art. 29 redacted audit/escalation events to JSONL
  --shadow-hash-salt-env <ENV>     Read keyed HMAC-SHA256 salt (plain >= 32 chars or versioned v2:<secret>,v1:<secret>) from ENV
  --shadow-hash-salt-file <path>   Read PII HMAC key list from mounted Secret file (O_NOFOLLOW, 0600/0640, SIGHUP rotatable)
  --allow-unsalted-shadow-log      Permit unsalted SHA-256 tokenization for local non-prod shadow logging
  --audit-signing-key-id <kid>     Key ID for keyed HMAC-SHA256 / Ed25519 schemaVersion 2 SIEM audit envelopes
  --audit-signing-key-env <ENV>    Env var holding HMAC-SHA256 (>= 32 chars) or Ed25519 private key PEM / JSON key descriptor
  --audit-signing-key-pem <path>   Mounted Ed25519 private key PEM or JSON key descriptor (O_NOFOLLOW, 0600/0640, SIGHUP rotatable)
  --audit-all-verdicts             Log every verdict (including allow) to the SIEM audit trail (default: escalations/denies only)
  --audit-fail-closed              Return HTTP 503 ERR_AUDIT_LOG_FAILED if audit log persistence fails (e.g. ENOSPC)
  --audit-siem-stdout              Mirror each durable audit JSONL record to stdout for SIEM collectors
  --audit-max-bytes <N>            Rotate audit log to .part-NNNN.jsonl with chain_rotation_checkpoint above N bytes
  --redact-snippets-hash-only      Store only keyed hash tokens for contextSnippet (zero prose; default: true on serve)
  --no-redact-snippets-hash-only   Include PII-redacted contextSnippet prose instead of hash-only tokenization
  --allow-fsgroup-dir              Permit Kubernetes securityContext.fsGroup dirs/files (2770/0640, zero world bits, non-symlink)
  --rate-limit-rps <N>             Enable bounded-LRU (<= 10000 buckets) per-IP rate limit on /v1/*
  --rate-limit-burst <N>           Burst capacity for per-IP rate limiter (default: max(1, ceil(2 * rps)))
  --rate-limit-max-buckets <N>     Bounded-LRU IP bucket cap in [1, 10000] (default: 10000)
  --trust-proxy-hops <N>           Trusted reverse-proxy hops for X-Forwarded-For (default: 0 = ignore X-Forwarded-For)
  --cot-mode <off|selective|always> Opt-in System-2 CoT policy mode (default: off)
  --cot-max-tokens <16..2048>      Max thought tokens for System-2 CoT (default: 512, cap: 2048)
  --cot-latency-budget-ms <ms>     CoT latency circuit breaker budget in milliseconds
  --cot-calibrator <path.json>     Separate StratifiedTemperatureCalibrator JSON for CoT answers
  --cot-trigger <mode>             conformal | confidence_threshold (default: conformal)
  --cot-confidence-threshold <f>   Confidence cutoff in (0, 1] when --cot-trigger confidence_threshold
  --cot-brevity-profile <mode>     concise | standard (default: concise)
  --allow-client-cot-override      Allow per-request cotPolicy to exceed server cotPolicy ceiling (default: false)
  --prior-debiasing                Enable content-free prior debiasing
  --no-prior-debiasing             Disable content-free prior debiasing
  --allow-lan                      Allow RFC1918/mDNS/Compose LAN hosts (0.0 B WAN still enforced)
  --allow-container-bind           Allow binding --listen-host 0.0.0.0 / :: inside private containers
  --timeout-ms <ms>                Upstream request timeout in ms (default: 60000)
  --shutdown-prestop-ms <ms>       Grace period after /ready flips 503 draining before closing listener (default: 0; K8s: 5000)
  --shutdown-drain-ms <ms>         Max ms to wait for in-flight requests to drain on SIGTERM (default: 15000)
  --once                           Start, print ready payload, and shut down immediately (for smoke checks)
  --json                           Print structured JSON startup status
`;

const NUMERIC_SERVE_VALUE_FLAGS = new Set([
  'listen-port',
  'ops-listen-port',
  'api-keys-reload-ms',
  'hot-reload-ms',
  'timeout-ms',
  'shutdown-prestop-ms',
  'shutdown-drain-ms',
  'radix-base',
  'max-logprobs',
  'max-questions',
  'max-high-assurance-rotations',
  'min-radix-base',
  'max-llm-subcalls',
  'max-concurrent-requests',
  'max-body-bytes',
  'request-timeout-ms',
  'circuit-breaker-threshold',
  'circuit-breaker-reset-ms',
  'rate-limit-rps',
  'rate-limit-burst',
  'rate-limit-max-buckets',
  'trust-proxy-hops',
  'audit-max-bytes',
  'min-allow-confidence',
  'deny-threshold',
  'stage0-min-confidence',
  'cot-max-tokens',
  'cot-latency-budget-ms',
  'cot-confidence-threshold',
  'ood-embedder-dim',
]);
const COMMA_LIST_SERVE_FLAGS = new Set(['guard-questions', 'stage0-questions', 'allowed-lan-domains']);
const FORBIDDEN_CONFIG_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

const SERVE_CONFIG_KEY_TO_FLAG: ReadonlyMap<string, string> = (() => {
  const map = new Map<string, string>();
  const toCamel = (kebab: string): string =>
    kebab.replace(/-([a-z0-9])/g, (_m, ch: string) => ch.toUpperCase());
  for (const f of SERVE_FLAGS.valueFlags) {
    if (f === 'config') continue;
    map.set(f, f);
    map.set(toCamel(f), f);
  }
  for (const f of SERVE_FLAGS.booleanFlags) {
    map.set(f, f);
    map.set(toCamel(f), f);
  }
  for (const f of SERVE_FLAGS.multiValueFlags ?? []) {
    map.set(f, f);
    map.set(toCamel(f), f);
  }
  map.set('headers', 'header');
  map.set('embedder-headers', 'embedder-header');
  map.set('embedderHeaders', 'embedder-header');
  return map;
})();

function hasHeaderEntryNamed(
  rawHeaders: readonly string[] | undefined,
  headerNameLower: string,
): boolean {
  if (rawHeaders === undefined || rawHeaders.length === 0) {
    return false;
  }
  return rawHeaders.some((raw) => {
    const colonIdx = raw.indexOf(':');
    return colonIdx > 0 && raw.slice(0, colonIdx).trim().toLowerCase() === headerNameLower;
  });
}

function isOverriddenByCli(flagName: string, cliParsed: ParsedFlags): boolean {
  if (
    cliParsed.values.has(flagName) ||
    cliParsed.booleans.has(flagName) ||
    cliParsed.explicitFalseBooleans?.has(flagName) ||
    cliParsed.multiValues.has(flagName)
  ) {
    return true;
  }
  if (
    (flagName === 'prior-debiasing' || flagName === 'no-prior-debiasing') &&
    (cliParsed.booleans.has('prior-debiasing') ||
      cliParsed.explicitFalseBooleans?.has('prior-debiasing') ||
      cliParsed.booleans.has('no-prior-debiasing') ||
      cliParsed.explicitFalseBooleans?.has('no-prior-debiasing'))
  ) {
    return true;
  }
  if (
    flagName === 'api-key-env' &&
    (cliParsed.values.has('api-key-env') ||
      hasHeaderEntryNamed(cliParsed.multiValues.get('header'), 'authorization'))
  ) {
    return true;
  }
  if (
    flagName === 'embedder-api-key-env' &&
    (cliParsed.values.has('embedder-api-key-env') ||
      hasHeaderEntryNamed(cliParsed.multiValues.get('embedder-header'), 'authorization'))
  ) {
    return true;
  }
  if (
    (flagName === 'socket' || flagName === 'backend-url' || flagName === 'url') &&
    (cliParsed.values.has('socket') || cliParsed.values.has('backend-url') || cliParsed.values.has('url'))
  ) {
    return true;
  }
  if ((flagName === 'ood' || flagName === 'ood-index') && (cliParsed.values.has('ood') || cliParsed.values.has('ood-index'))) {
    return true;
  }
  if (
    (flagName === 'embedder-model-license' || flagName === 'ood-embedder-model-license') &&
    (cliParsed.values.has('embedder-model-license') || cliParsed.values.has('ood-embedder-model-license'))
  ) {
    return true;
  }
  if (
    (flagName === 'embedder-model-id' || flagName === 'ood-embedder-model-id') &&
    (cliParsed.values.has('embedder-model-id') || cliParsed.values.has('ood-embedder-model-id'))
  ) {
    return true;
  }
  if (
    (flagName === 'stage0-embedder-socket' || flagName === 'stage0-embedder-url') &&
    (cliParsed.values.has('stage0-embedder-socket') || cliParsed.values.has('stage0-embedder-url'))
  ) {
    return true;
  }
  if (
    (flagName === 'ood-embedder-socket' ||
      flagName === 'ood-embedder-url' ||
      flagName === 'embedder-socket' ||
      flagName === 'embedder-url') &&
    (cliParsed.values.has('ood-embedder-socket') ||
      cliParsed.values.has('ood-embedder-url') ||
      cliParsed.values.has('embedder-socket') ||
      cliParsed.values.has('embedder-url'))
  ) {
    return true;
  }
  if (
    (flagName === 'listen-host' || flagName === 'listen-port') &&
    cliParsed.values.has('listen-socket')
  ) {
    return true;
  }
  if (
    flagName === 'listen-socket' &&
    (cliParsed.values.has('listen-host') || cliParsed.values.has('listen-port'))
  ) {
    return true;
  }
  return false;
}

async function parseServeArgsWithConfig(args: readonly string[]): Promise<ParsedFlags> {
  let configPath: string | undefined;
  const cliArgsWithoutConfig: string[] = [];

  for (let i = 0; i < args.length; i += 1) {
    const token = args[i]!;
    if (token === '--') {
      cliArgsWithoutConfig.push(...args.slice(i));
      break;
    }
    if (token === '--config') {
      const next = args[i + 1];
      if (next === undefined || next.startsWith('--') || next.trim().length === 0) {
        throw new CliUsageError('Flag "--config" requires a non-empty file path.');
      }
      if (configPath !== undefined && configPath !== next) {
        throw new CliUsageError('Conflicting "--config" flags provided.');
      }
      configPath = next;
      i += 1;
      continue;
    }
    if (token.startsWith('--config=')) {
      const val = token.slice('--config='.length);
      if (val.trim().length === 0) {
        throw new CliUsageError('Flag "--config" requires a non-empty file path.');
      }
      if (configPath !== undefined && configPath !== val) {
        throw new CliUsageError('Conflicting "--config" flags provided.');
      }
      configPath = val;
      continue;
    }
    cliArgsWithoutConfig.push(token);
  }

  if (configPath === undefined) {
    return parseCliFlags(args, SERVE_FLAGS);
  }

  const cliParsed = parseCliFlags(cliArgsWithoutConfig, SERVE_FLAGS);
  if (cliParsed.booleans.has('help')) {
    return cliParsed;
  }

  const cliHasApiKeyEnv = cliParsed.values.has('api-key-env');
  const cliHasAuthHeader = hasHeaderEntryNamed(cliParsed.multiValues.get('header'), 'authorization');
  const cliHasEmbedderApiKeyEnv = cliParsed.values.has('embedder-api-key-env');
  const cliHasEmbedderAuthHeader = hasHeaderEntryNamed(
    cliParsed.multiValues.get('embedder-header'),
    'authorization',
  );

  const rawConfig = await readJsonObjectFile(configPath, { maxBytes: 256 * 1024 });
  const configArgs: string[] = [];
  const seenCanonicalInConfig = new Map<string, string>();

  for (const rawKey of Object.getOwnPropertyNames(rawConfig)) {
    if (FORBIDDEN_CONFIG_KEYS.has(rawKey)) {
      throw new CliUsageError(`Forbidden prototype key "${rawKey}" in serve config "${configPath}".`);
    }
    const flagName = SERVE_CONFIG_KEY_TO_FLAG.get(rawKey);
    if (flagName === undefined) {
      throw new CliUsageError(`Unknown serve config field "${rawKey}" in "${configPath}".`);
    }
    const priorKey = seenCanonicalInConfig.get(flagName);
    if (priorKey !== undefined && priorKey !== rawKey) {
      throw new CliUsageError(
        `Duplicate serve config keys "${priorKey}" and "${rawKey}" for "--${flagName}" in "${configPath}".`,
      );
    }
    seenCanonicalInConfig.set(flagName, rawKey);

    const rawVal = rawConfig[rawKey];
    if (rawVal === undefined) {
      continue;
    }

    if (SERVE_FLAGS.booleanFlags.has(flagName)) {
      if (typeof rawVal !== 'boolean') {
        throw new CliUsageError(
          `Serve config "${rawKey}" must be a boolean (got ${typeof rawVal}).`,
        );
      }
      if (!isOverriddenByCli(flagName, cliParsed)) {
        configArgs.push(`--${flagName}=${rawVal ? 'true' : 'false'}`);
      }
      continue;
    }

    if (SERVE_FLAGS.multiValueFlags?.has(flagName)) {
      const entries: string[] = [];
      if (typeof rawVal === 'string') {
        if (rawVal.trim().length === 0) {
          throw new CliUsageError(`Serve config "${rawKey}" must be non-empty.`);
        }
        entries.push(rawVal);
      } else if (Array.isArray(rawVal)) {
        for (const item of rawVal) {
          if (typeof item !== 'string' || item.trim().length === 0) {
            throw new CliUsageError(
              `Serve config "${rawKey}" array entries must be non-empty strings.`,
            );
          }
          entries.push(item);
        }
      } else if (typeof rawVal === 'object' && rawVal !== null) {
        const headerMap = rawVal as Record<string, unknown>;
        for (const hName of Object.getOwnPropertyNames(headerMap)) {
          if (FORBIDDEN_CONFIG_KEYS.has(hName)) {
            throw new CliUsageError(`Forbidden header key "${hName}" in serve config "${rawKey}".`);
          }
          const hVal = headerMap[hName];
          if (typeof hVal !== 'string' || hVal.trim().length === 0) {
            throw new CliUsageError(
              `Serve config "${rawKey}.${hName}" header value must be a non-empty string.`,
            );
          }
          entries.push(`${hName}: ${hVal}`);
        }
      } else {
        throw new CliUsageError(
          `Serve config "${rawKey}" must be a string, string[], or header map.`,
        );
      }
      const suppressConfigAuth =
        (flagName === 'header' && (cliHasApiKeyEnv || cliHasAuthHeader)) ||
        (flagName === 'embedder-header' && (cliHasEmbedderApiKeyEnv || cliHasEmbedderAuthHeader));
      for (const entry of entries) {
        if (suppressConfigAuth) {
          const colonIdx = entry.indexOf(':');
          if (colonIdx > 0 && entry.slice(0, colonIdx).trim().toLowerCase() === 'authorization') {
            continue;
          }
        }
        configArgs.push(`--${flagName}=${entry}`);
      }
      continue;
    }

    let formattedVal: string;
    if (COMMA_LIST_SERVE_FLAGS.has(flagName) && Array.isArray(rawVal)) {
      const items = rawVal.map((item) => {
        if (typeof item !== 'string' || item.trim().length === 0) {
          throw new CliUsageError(
            `Serve config "${rawKey}" array items must be non-empty strings.`,
          );
        }
        return item.trim();
      });
      if (items.length === 0) {
        continue;
      }
      formattedVal = items.join(',');
    } else if (
      NUMERIC_SERVE_VALUE_FLAGS.has(flagName) &&
      typeof rawVal === 'number' &&
      Number.isFinite(rawVal)
    ) {
      formattedVal = String(rawVal);
    } else if (typeof rawVal === 'string' && rawVal.trim().length > 0) {
      formattedVal = rawVal;
    } else {
      throw new CliUsageError(
        `Serve config "${rawKey}" must be a non-empty string${
          NUMERIC_SERVE_VALUE_FLAGS.has(flagName) ? ' or finite number' : ''
        }.`,
      );
    }

    if (!isOverriddenByCli(flagName, cliParsed)) {
      configArgs.push(`--${flagName}=${formattedVal}`);
    }
  }

  return parseCliFlags([...configArgs, ...cliArgsWithoutConfig], SERVE_FLAGS);
}

function emitStructuredServeLog(io: CliIo, fields: Readonly<Record<string, unknown>>): void {
  io.stderr(
    `${JSON.stringify({
      ts: new Date().toISOString(),
      service: 'j-decision-serve',
      ...fields,
    })}\n`,
  );
}

async function readPrivateSecretFileNoFollow(
  filePath: string,
  flagName: string,
  allowFsgroupDir: boolean,
): Promise<string> {
  const fh = await fs.open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new CliUsageError(`Refusing ${flagName} "${filePath}": expected a regular file.`);
    }
    if (st.size > 256 * 1024) {
      throw new CliUsageError(`Refusing ${flagName} "${filePath}": exceeds 256 KiB limit.`);
    }
    if (typeof process.getuid === 'function' && st.uid !== process.getuid()) {
      const allowedGroup =
        allowFsgroupDir &&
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
    return await fh.readFile('utf8');
  } finally {
    await fh.close();
  }
}

function parseAuditSigningKeyMaterial(
  rawText: string,
  fallbackKeyId: string | undefined,
  sourceLabel: string,
): { readonly config: AuditSigningKeyConfig; readonly fingerprintSha256: string } {
  const trimmed = rawText.trim();
  if (trimmed.length === 0) {
    throw new CliUsageError(`${sourceLabel} must contain non-empty signing key material.`);
  }
  const fingerprintSha256 = createHash('sha256').update(trimmed, 'utf8').digest('hex');

  if (trimmed.startsWith('{')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new CliUsageError(
        `Invalid JSON in ${sourceLabel}: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      throw new CliUsageError(`${sourceLabel} JSON must be an object { keyId, sigAlg?, key }.`);
    }
    const obj = parsed as Record<string, unknown>;
    const keyId =
      typeof obj.keyId === 'string' && obj.keyId.trim().length > 0
        ? obj.keyId.trim()
        : fallbackKeyId;
    if (keyId === undefined || keyId.length === 0) {
      throw new CliUsageError(
        `${sourceLabel} requires "keyId" or "--audit-signing-key-id <kid>".`,
      );
    }
    const keyStr = typeof obj.key === 'string' ? obj.key.trim() : '';
    if (keyStr.length === 0) {
      throw new CliUsageError(`${sourceLabel} JSON requires non-empty string "key".`);
    }
    const sigAlg: AuditSigAlg =
      obj.sigAlg === 'ed25519' || obj.sigAlg === 'hmac-sha256'
        ? obj.sigAlg
        : keyStr.includes('-----BEGIN')
          ? 'ed25519'
          : 'hmac-sha256';
    return {
      config: { keyId, sigAlg, key: keyStr },
      fingerprintSha256,
    };
  }

  if (fallbackKeyId === undefined || fallbackKeyId.trim().length === 0) {
    throw new CliUsageError(
      `${sourceLabel} requires "--audit-signing-key-id <kid>" (or JSON { keyId, sigAlg, key }).`,
    );
  }
  const sigAlg: AuditSigAlg = trimmed.includes('-----BEGIN') ? 'ed25519' : 'hmac-sha256';
  return {
    config: { keyId: fallbackKeyId.trim(), sigAlg, key: trimmed },
    fingerprintSha256,
  };
}

async function loadArtifactSigningPublicKeys(
  targetPath: string,
): Promise<KeyObject | Readonly<Record<string, KeyObject>>> {
  const fh = await fs.open(
    targetPath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  let raw: string;
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new CliUsageError(
        `--artifact-signing-pubkey "${targetPath}" must be a regular file.`,
      );
    }
    raw = (await fh.readFile('utf8')).trim();
  } finally {
    await fh.close();
  }
  if (raw.startsWith('{')) {
    const parsed = JSON.parse(raw) as Record<string, unknown>;
    const out: Record<string, KeyObject> = Object.create(null) as Record<string, KeyObject>;
    for (const kId of Object.getOwnPropertyNames(parsed)) {
      if (FORBIDDEN_CONFIG_KEYS.has(kId)) {
        throw new CliUsageError(`Forbidden key "${kId}" in --artifact-signing-pubkey.`);
      }
      const val = parsed[kId];
      if (typeof val !== 'string' || val.trim().length === 0) {
        throw new CliUsageError(`--artifact-signing-pubkey["${kId}"] must be a PEM string.`);
      }
      const keyObj = createPublicKey(val);
      if (keyObj.asymmetricKeyType !== 'ed25519') {
        throw new CliUsageError(`--artifact-signing-pubkey["${kId}"] must be an Ed25519 public key.`);
      }
      out[kId] = keyObj;
    }
    return out;
  }
  const keyObj = createPublicKey(raw);
  if (keyObj.asymmetricKeyType !== 'ed25519') {
    throw new CliUsageError(
      `--artifact-signing-pubkey "${targetPath}" must be an Ed25519 public key.`,
    );
  }
  return keyObj;
}

/**
 * Starts a local `/v1/systemone` HTTP/UDS control-plane server backed by
 * `llama.cpp`, `vLLM`, or `Ollama` with optional `ArtifactHotReloader`, `RiskGate`,
 * `Stage-0`, standalone `oodEmbedder`, `ShadowOverrideLogger`, opt-in `system2_cot`,
 * inbound Bearer auth, `--config <file.json>`, and TAAC compliance packs.
 */
export async function startServeCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<ServeCommandStartResult> {
  const parsed = await parseServeArgsWithConfig(args);
  if (parsed.booleans.has('help')) {
    io.stdout(SERVE_USAGE);
    throw new CliUsageError('Help requested.');
  }
  if (parsed.booleans.has('prior-debiasing') && parsed.booleans.has('no-prior-debiasing')) {
    throw new CliUsageError('Cannot combine "--prior-debiasing" and "--no-prior-debiasing".');
  }

  const backendSocket = parsed.values.get('socket');
  const backendUrl = parseAliasedValueFlag(parsed, 'backend-url', 'url');
  if (backendSocket === undefined && backendUrl === undefined) {
    throw new CliUsageError('Missing required "--socket <path>" or "--backend-url <url>" flag.');
  }
  if (backendSocket !== undefined && backendUrl !== undefined) {
    throw new CliUsageError('Specify either "--socket" or "--backend-url", not both.');
  }

  const allowLan = parsed.booleans.has('allow-lan');
  const allowContainerBind = parsed.booleans.has('allow-container-bind');
  const allowUnauthenticatedBind = parsed.booleans.has('allow-unauthenticated-bind');
  const allowUncalibrated = parsed.booleans.has('allow-uncalibrated');
  const allowNonOsiLicense = parsed.booleans.has('allow-non-osi-license');
  const allowUnverifiedLocal = parsed.booleans.has('allow-unverified-local');
  const allowClientCotOverride = parsed.booleans.has('allow-client-cot-override');
  const allowFsgroupDir = parsed.booleans.has('allow-fsgroup-dir');
  const auditAllVerdicts = parsed.booleans.has('audit-all-verdicts');
  const auditFailClosed = parsed.booleans.has('audit-fail-closed');
  const auditSiemStdout = parsed.booleans.has('audit-siem-stdout');
  if (
    parsed.booleans.has('redact-snippets-hash-only') &&
    parsed.booleans.has('no-redact-snippets-hash-only')
  ) {
    throw new CliUsageError(
      'Cannot combine "--redact-snippets-hash-only" and "--no-redact-snippets-hash-only".',
    );
  }
  const redactSnippetsHashOnly =
    parsed.booleans.has('no-redact-snippets-hash-only') ||
    parsed.explicitFalseBooleans?.has('redact-snippets-hash-only') === true
      ? false
      : true;
  const modelLicense = parsed.values.get('model-license');
  const embedderLicense = parseEmbedderModelLicenseFlag(parsed);
  const oodEmbedderDim = parseOodEmbedderDimFlag(parsed.values.get('ood-embedder-dim'));
  const upstreamHeaders = parseHeadersAndApiKey(parsed);
  const embedderHeaders = parseEmbedderHeaders(parsed);
  const timeoutMs = parseFiniteNumberFlag(parsed.values, 'timeout-ms', 60_000, { min: 100 });
  const maxConcurrentRequests = parseIntegerFlag(
    parsed.values,
    'max-concurrent-requests',
    32,
    { min: 1, max: 4096 },
  );
  const maxBodyBytes = parseIntegerFlag(
    parsed.values,
    'max-body-bytes',
    1_048_576,
    { min: 1024, max: 64 * 1024 * 1024 },
  );
  const requestTimeoutMs = parseIntegerFlag(
    parsed.values,
    'request-timeout-ms',
    120_000,
    { min: 100, max: 3_600_000 },
  );
  const circuitBreakerThreshold = parseIntegerFlag(
    parsed.values,
    'circuit-breaker-threshold',
    5,
    { min: 0, max: 1000 },
  );
  const circuitBreakerResetMs = parseIntegerFlag(
    parsed.values,
    'circuit-breaker-reset-ms',
    10_000,
    { min: 10, max: 300_000 },
  );
  const circuitBreakerOptions: CircuitBreakerOptions | undefined =
    circuitBreakerThreshold > 0
      ? {
          failureThreshold: circuitBreakerThreshold,
          resetTimeoutMs: circuitBreakerResetMs,
        }
      : undefined;
  const shutdownPrestopMs = parseIntegerFlag(
    parsed.values,
    'shutdown-prestop-ms',
    DEFAULT_SHUTDOWN_PRESTOP_MS,
    { min: 0, max: 300_000 },
  );
  const shutdownDrainMs = parseIntegerFlag(
    parsed.values,
    'shutdown-drain-ms',
    DEFAULT_SHUTDOWN_DRAIN_MS,
    { min: 0, max: 300_000 },
  );
  const maxLogprobs = parsed.values.has('max-logprobs')
    ? parseIntegerFlag(parsed.values, 'max-logprobs', 16, { min: 2, max: 20 })
    : undefined;
  const promptTemplate = parsePromptTemplateFlag(parsed.values.get('prompt-template'));

  const listenApiKeyEnv = parseAliasedValueFlag(
    parsed,
    'listen-api-key-env',
    'listen-api-keys-env',
  );
  const listenApiKeysFile = parsed.values.get('listen-api-keys-file');
  if (listenApiKeyEnv !== undefined && listenApiKeysFile !== undefined) {
    throw new CliUsageError(
      'Specify either "--listen-api-key-env" / "--listen-api-keys-env" or "--listen-api-keys-file", not both.',
    );
  }
  const apiKeysReloadMs = parseIntegerFlag(parsed.values, 'api-keys-reload-ms', 5_000, {
    min: 50,
    max: 3_600_000,
  });
  let listenApiKeys: readonly SystemOneApiKeyInput[] | undefined;
  if (listenApiKeyEnv !== undefined) {
    const rawKeys = readRequiredSecretEnv(listenApiKeyEnv, '--listen-api-key-env');
    try {
      listenApiKeys = parseApiKeysSecretContent(rawKeys, `--listen-api-key-env "${listenApiKeyEnv}"`);
    } catch (err) {
      throw new CliUsageError(err instanceof Error ? err.message : String(err));
    }
  } else if (listenApiKeysFile !== undefined) {
    try {
      listenApiKeys = await loadApiKeysFromFile(listenApiKeysFile, { allowFsgroupDir });
    } catch (err) {
      throw new CliUsageError(err instanceof Error ? err.message : String(err));
    }
  }

  let rateLimitOptions: SystemOneRateLimitOptions | undefined;
  if (parsed.values.has('rate-limit-rps')) {
    const requestsPerSecond = parseFiniteNumberFlag(parsed.values, 'rate-limit-rps', 10, {
      min: 0,
      exclusiveMin: true,
    });
    const burst = parsed.values.has('rate-limit-burst')
      ? parseFiniteNumberFlag(parsed.values, 'rate-limit-burst', Math.max(1, Math.ceil(requestsPerSecond * 2)), {
          min: 1,
        })
      : undefined;
    const maxBuckets = parseIntegerFlag(
      parsed.values,
      'rate-limit-max-buckets',
      MAX_RATE_LIMIT_BUCKETS,
      { min: 1, max: MAX_RATE_LIMIT_BUCKETS },
    );
    const trustProxyHops = parseIntegerFlag(parsed.values, 'trust-proxy-hops', 0, {
      min: 0,
      max: 10,
    });
    rateLimitOptions = {
      requestsPerSecond,
      ...(burst !== undefined ? { burst } : {}),
      maxBuckets,
      trustProxyHops,
    };
  }

  const shadowLogPath = parsed.values.get('shadow-log');
  const shadowHashSaltEnv = parsed.values.get('shadow-hash-salt-env');
  const shadowHashSaltFile = parsed.values.get('shadow-hash-salt-file');
  const allowUnsaltedShadowLog = parsed.booleans.has('allow-unsalted-shadow-log');
  const auditSigningKeyId = parsed.values.get('audit-signing-key-id');
  const auditSigningKeyEnv = parsed.values.get('audit-signing-key-env');
  const auditSigningKeyPem = parsed.values.get('audit-signing-key-pem');
  const auditMaxBytes = parsed.values.has('audit-max-bytes')
    ? parseIntegerFlag(parsed.values, 'audit-max-bytes', 10 * 1024 * 1024, { min: 512 })
    : undefined;
  if (shadowHashSaltEnv !== undefined && shadowHashSaltFile !== undefined) {
    throw new CliUsageError(
      'Specify either "--shadow-hash-salt-env" or "--shadow-hash-salt-file", not both.',
    );
  }
  if (auditSigningKeyEnv !== undefined && auditSigningKeyPem !== undefined) {
    throw new CliUsageError(
      'Specify either "--audit-signing-key-env" or "--audit-signing-key-pem", not both.',
    );
  }
  if (
    (shadowHashSaltEnv !== undefined ||
      shadowHashSaltFile !== undefined ||
      auditSigningKeyEnv !== undefined ||
      auditSigningKeyPem !== undefined ||
      auditAllVerdicts ||
      auditFailClosed ||
      auditSiemStdout ||
      auditMaxBytes !== undefined) &&
    shadowLogPath === undefined
  ) {
    throw new CliUsageError(
      'Audit/shadow-log flags (--shadow-hash-salt-*, --audit-*) require "--shadow-log <path.jsonl>".',
    );
  }
  if (allowUnsaltedShadowLog && shadowLogPath === undefined) {
    throw new CliUsageError('"--allow-unsalted-shadow-log" requires "--shadow-log <path.jsonl>".');
  }
  let shadowHashSalt: string | undefined;
  if (shadowHashSaltEnv !== undefined) {
    shadowHashSalt = readRequiredSecretEnv(shadowHashSaltEnv, '--shadow-hash-salt-env');
  } else if (shadowHashSaltFile !== undefined) {
    shadowHashSalt = (
      await readPrivateSecretFileNoFollow(
        shadowHashSaltFile,
        '--shadow-hash-salt-file',
        allowFsgroupDir,
      )
    ).trim();
  }
  if (shadowLogPath !== undefined && shadowHashSalt === undefined && !allowUnsaltedShadowLog) {
    throw new CliUsageError(
      '"--shadow-log" requires "--shadow-hash-salt-env <ENV>" or "--shadow-hash-salt-file <path>" for keyed HMAC-SHA256 PII masking (or pass "--allow-unsalted-shadow-log" for local non-production testing).',
    );
  }

  let initialAuditSigningKey:
    | { readonly config: AuditSigningKeyConfig; readonly fingerprintSha256: string }
    | undefined;
  if (auditSigningKeyEnv !== undefined) {
    const rawKey = readRequiredSecretEnv(auditSigningKeyEnv, '--audit-signing-key-env');
    initialAuditSigningKey = parseAuditSigningKeyMaterial(
      rawKey,
      auditSigningKeyId,
      `--audit-signing-key-env "${auditSigningKeyEnv}"`,
    );
  } else if (auditSigningKeyPem !== undefined) {
    const rawKey = await readPrivateSecretFileNoFollow(
      auditSigningKeyPem,
      '--audit-signing-key-pem',
      allowFsgroupDir,
    );
    initialAuditSigningKey = parseAuditSigningKeyMaterial(
      rawKey,
      auditSigningKeyId,
      `--audit-signing-key-pem "${auditSigningKeyPem}"`,
    );
  }

  const listenSocket = parsed.values.get('listen-socket');
  const listenHost = parsed.values.get('listen-host') ?? '127.0.0.1';
  const allowedLanDomains = parseAllowedLanDomainsFlag(parsed);
  const upstreamTls = await loadUpstreamTlsOptions(parsed, { allowFsgroupDir });

  const tlsCertPath = parsed.values.get('tls-cert');
  const tlsKeyPath = parsed.values.get('tls-key');
  const tlsClientCaPath = parsed.values.get('tls-client-ca');
  if ((tlsCertPath !== undefined) !== (tlsKeyPath !== undefined)) {
    throw new CliUsageError('Inbound TLS requires both "--tls-cert <pem>" and "--tls-key <pem>".');
  }
  if (tlsClientCaPath !== undefined && tlsCertPath === undefined) {
    throw new CliUsageError('"--tls-client-ca <pem>" requires "--tls-cert <pem>" and "--tls-key <pem>".');
  }
  if (tlsCertPath !== undefined && listenSocket !== undefined) {
    throw new CliUsageError('Cannot combine inbound TLS ("--tls-cert"/"--tls-key") with "--listen-socket".');
  }
  const loadInboundTlsConfig = async (): Promise<SystemOneTlsOptions | undefined> => {
    if (tlsCertPath === undefined || tlsKeyPath === undefined) {
      return undefined;
    }
    const cert = await readTlsPemFileNoFollow(tlsCertPath, '--tls-cert', { allowFsgroupDir });
    const key = await readTlsPemFileNoFollow(tlsKeyPath, '--tls-key', {
      isPrivateKey: true,
      allowFsgroupDir,
    });
    const ca =
      tlsClientCaPath !== undefined
        ? await readTlsPemFileNoFollow(tlsClientCaPath, '--tls-client-ca', { allowFsgroupDir })
        : undefined;
    return {
      cert,
      key,
      minVersion: 'TLSv1.3',
      ...(ca !== undefined ? { ca, requireClientCert: true } : {}),
    };
  };
  const inboundTls = await loadInboundTlsConfig();

  const opsListenHost = parsed.values.get('ops-listen-host');
  const opsListenPort = parsed.values.has('ops-listen-port')
    ? parseIntegerFlag(parsed.values, 'ops-listen-port', 4461, { min: 0, max: 65535 })
    : undefined;
  if (opsListenHost !== undefined && opsListenPort === undefined) {
    throw new CliUsageError('"--ops-listen-host" requires "--ops-listen-port <port>".');
  }
  const opsListenOptions: SystemOneOpsListenOptions | undefined =
    opsListenPort !== undefined
      ? {
          host: opsListenHost ?? '127.0.0.1',
          port: opsListenPort,
        }
      : undefined;

  if (listenSocket === undefined) {
    const validatedBind = validateBindHost(listenHost, allowLan || allowContainerBind);
    if (
      validatedBind.mode !== 'loopback' &&
      listenApiKeys === undefined &&
      tlsClientCaPath === undefined &&
      !allowUnauthenticatedBind
    ) {
      throw new CliUsageError(
        `Non-loopback --listen-host "${validatedBind.bareHost}" requires "--listen-api-key-env <ENV>", "--listen-api-keys-file <path>", or "--tls-client-ca <pem>" for inbound authentication (or pass "--allow-unauthenticated-bind" to explicitly opt out).`,
      );
    }
  }

  const parsedBackendKind = parseCliBackendKind(parsed.values.get('backend'));
  let explicitOrDiscoveredModelId = parsed.values.get('model-id');
  if (explicitOrDiscoveredModelId === undefined) {
    const discovered = await discoverModelId({
      backendKind: parsedBackendKind,
      ...(backendSocket !== undefined ? { socketPath: backendSocket } : {}),
      ...(backendUrl !== undefined ? { baseUrl: backendUrl } : {}),
      allowLan,
      ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
      ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
      ...(upstreamHeaders !== undefined ? { headers: upstreamHeaders } : {}),
      timeoutMs,
    });
    if (discovered.source !== 'default_local_gguf') {
      explicitOrDiscoveredModelId = discovered.modelId;
    }
  }

  const builtBackend = createCliScoringBackend({
    ...(parsed.values.has('backend') ? { backendRaw: parsed.values.get('backend')! } : {}),
    ...(backendSocket !== undefined ? { socketPath: backendSocket } : {}),
    ...(backendUrl !== undefined ? { baseUrl: backendUrl } : {}),
    allowLan,
    ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
    ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
    ...(explicitOrDiscoveredModelId !== undefined
      ? { modelId: explicitOrDiscoveredModelId }
      : {}),
    ...(modelLicense !== undefined ? { modelLicense } : {}),
    ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
    ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
    ...(upstreamHeaders !== undefined ? { headers: upstreamHeaders } : {}),
    ...(maxLogprobs !== undefined ? { maxLogprobs } : {}),
    timeoutMs,
    ...(circuitBreakerOptions !== undefined ? { circuitBreaker: circuitBreakerOptions } : {}),
    preferNativeEndpoint: true,
  });
  const backendKind = builtBackend.backendKind;
  const modelId = builtBackend.modelId;
  const backend = builtBackend.backend;
  const effectivePromptTemplate =
    promptTemplate ??
    (explicitOrDiscoveredModelId !== undefined
      ? detectPromptTemplateFromModelId(modelId)
      : undefined);

  let hotReloader: ArtifactHotReloader | undefined;
  let stage0Embedder: LocalEmbedderClient | undefined;
  let oodEmbedder: LocalEmbedderClient | undefined;
  let calibratedFlag = false;
  const staticArtifactSha256s: Record<string, string> = {};

  const getArtifactMetadata = (): {
    readonly calibrated: boolean;
    readonly artifactRevision: number;
    readonly artifactSha256s: Readonly<Record<string, string>>;
  } => {
    if (hotReloader !== undefined) {
      const snap = hotReloader.getSnapshot();
      const shaMap: Record<string, string> = {};
      if (snap.artifactSha256s !== undefined) {
        for (const [k, v] of Object.entries(snap.artifactSha256s)) {
          if (typeof v === 'string') {
            shaMap[k] = v;
          }
        }
      }
      return {
        calibrated:
          snap.calibrator !== undefined &&
          snap.conformalQuantiles !== undefined &&
          snap.oodTree !== undefined,
        artifactRevision: snap.revision,
        artifactSha256s: shaMap,
      };
    }
    return {
      calibrated: calibratedFlag,
      artifactRevision: 0,
      artifactSha256s: { ...staticArtifactSha256s },
    };
  };

  const probeSidecarReady = async (
    sidecarClient: LlamaUdsHttpClient,
    probeTimeoutMs: number,
  ): Promise<boolean> => {
    for (const candidatePath of ['/health', '/v1/models', '/api/tags']) {
      try {
        await sidecarClient.getOk(candidatePath, probeTimeoutMs);
        return true;
      } catch (err) {
        if (
          err instanceof LlamaServerHttpError &&
          (err.statusCode === 404 || err.statusCode === 405 || err.statusCode === 501)
        ) {
          continue;
        }
        return false;
      }
    }
    return false;
  };

  const READY_PROBE_TIMEOUT_MS = 1_500;
  const READY_PROBE_CACHE_TTL_MS = 1_500;
  const readyProbeClient = new LlamaUdsHttpClient({
    ...(backendSocket !== undefined ? { socketPath: backendSocket } : {}),
    ...(backendUrl !== undefined ? { baseUrl: backendUrl } : {}),
    allowLanLoopbackOverride: allowLan,
    ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
    ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
    defaultTimeoutMs: READY_PROBE_TIMEOUT_MS,
    ...(upstreamHeaders !== undefined ? { headers: upstreamHeaders } : {}),
    retryOn503: { maxRetries: 0 },
  });
  let cachedReady: { readonly result: SystemOneReadyProbeResult; readonly expiresAtMs: number } | undefined;
  let readyProbeInFlight: Promise<SystemOneReadyProbeResult> | undefined;
  const readyProbePath = backendKind === 'ollama' ? '/api/tags' : '/health';
  const checkUpstreamReady = async (): Promise<SystemOneReadyProbeResult> => {
    const now = Date.now();
    if (cachedReady !== undefined && now < cachedReady.expiresAtMs) {
      const meta = getArtifactMetadata();
      return {
        ...cachedReady.result,
        calibrated: meta.calibrated,
        artifactRevision: meta.artifactRevision,
        artifactSha256s: meta.artifactSha256s,
      };
    }
    if (readyProbeInFlight !== undefined) {
      return readyProbeInFlight;
    }
    readyProbeInFlight = (async (): Promise<SystemOneReadyProbeResult> => {
      const checks: Record<string, boolean> = {};
      const reasons: string[] = [];

      if (backendKind === 'ollama') {
        try {
          const tags = await readyProbeClient.getJson<{
            readonly models?: readonly { readonly name?: unknown; readonly model?: unknown }[];
          }>('/api/tags', READY_PROBE_TIMEOUT_MS);
          checks.primaryLlm = true;
          const targetLower = modelId.trim().toLowerCase();
          const targetWithoutLatest = targetLower.endsWith(':latest')
            ? targetLower.slice(0, -':latest'.length)
            : targetLower;
          const targetWithLatest = targetLower.includes(':')
            ? targetLower
            : `${targetLower}:latest`;
          const pulled =
            Array.isArray(tags?.models) &&
            tags.models.some((entry) => {
              const names = [entry?.name, entry?.model]
                .filter((x): x is string => typeof x === 'string')
                .map((x) => x.trim().toLowerCase());
              return names.some(
                (n) =>
                  n === targetLower ||
                  n === targetWithLatest ||
                  n === targetWithoutLatest,
              );
            });
          checks.ollamaModelPulled = pulled;
          if (!pulled) {
            reasons.push(`Ollama model "${modelId}" is not pulled in /api/tags.`);
          }
        } catch {
          checks.primaryLlm = false;
          checks.ollamaModelPulled = false;
          reasons.push('Ollama /api/tags probe failed.');
        }
      } else {
        const llmOk = await readyProbeClient.checkHealth(readyProbePath, READY_PROBE_TIMEOUT_MS);
        checks.primaryLlm = llmOk;
        if (!llmOk) {
          reasons.push(`Primary ${backendKind} ${readyProbePath} probe failed.`);
        }
      }

      if (oodEmbedder !== undefined) {
        const oodOk = await probeSidecarReady(oodEmbedder.client, READY_PROBE_TIMEOUT_MS);
        checks.oodEmbedder = oodOk;
        if (!oodOk) {
          reasons.push('OOD embedder readiness probe failed.');
        }
      }
      if (stage0Embedder !== undefined) {
        const stage0Ok = await probeSidecarReady(stage0Embedder.client, READY_PROBE_TIMEOUT_MS);
        checks.stage0Embedder = stage0Ok;
        if (!stage0Ok) {
          reasons.push('Stage-0 embedder readiness probe failed.');
        }
      }

      const ready = Object.values(checks).every((ok) => ok === true);
      const meta = getArtifactMetadata();
      const result: SystemOneReadyProbeResult = {
        ready,
        calibrated: meta.calibrated,
        artifactRevision: meta.artifactRevision,
        artifactSha256s: meta.artifactSha256s,
        checks,
        ...(reasons.length > 0 ? { reason: reasons.join(' ') } : {}),
      };
      cachedReady = { result, expiresAtMs: Date.now() + READY_PROBE_CACHE_TTL_MS };
      return result;
    })().finally(() => {
      readyProbeInFlight = undefined;
    });
    return readyProbeInFlight;
  };

  const cleanupStartupResources = async (): Promise<void> => {
    hotReloader?.stop();
    await readyProbeClient.close();
    if (oodEmbedder !== undefined) {
      await oodEmbedder.close();
    }
    if (stage0Embedder !== undefined) {
      await stage0Embedder.close();
    }
    await backend.close();
  };

  try {
    const radixBase = parsed.values.has('radix-base')
      ? parseIntegerFlag(parsed.values, 'radix-base', 16, { min: 2, max: 62 })
      : backend.recommendedRadixBase ??
        (backendKind === 'vllm' || backendKind === 'ollama' ? 16 : undefined);
    const maxQuestions = parseIntegerFlag(
      parsed.values,
      'max-questions',
      DEFAULT_SERVER_MAX_QUESTIONS,
      { min: 1, max: 256 },
    );
    const maxHighAssuranceRotations = parseIntegerFlag(
      parsed.values,
      'max-high-assurance-rotations',
      DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS,
      { min: 1, max: DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS },
    );
    const defaultMinRadixBase =
      radixBase !== undefined
        ? Math.min(DEFAULT_SERVER_MIN_RADIX_BASE, radixBase)
        : DEFAULT_SERVER_MIN_RADIX_BASE;
    const minRadixBase = parseIntegerFlag(
      parsed.values,
      'min-radix-base',
      defaultMinRadixBase,
      { min: 2, max: 62 },
    );
    const maxPass2Buckets = DEFAULT_SERVER_MAX_PASS2_BUCKETS;
    const maxLlmSubCallsPerRequest = parseIntegerFlag(
      parsed.values,
      'max-llm-subcalls',
      DEFAULT_SERVER_MAX_LLM_SUBCALLS,
      { min: 1, max: 1024 },
    );

    const calPath = parsed.values.get('calibrator');
    const cotCalPath = parsed.values.get('cot-calibrator');
    const confPath = parsed.values.get('conformal');
    const cotConfPath = parsed.values.get('cot-conformal');
    const oodPath = parseOodArtifactPathFlag(parsed);
    const artifactManifestPath = parsed.values.get('artifact-manifest');
    const artifactSigningPubkeyPath = parsed.values.get('artifact-signing-pubkey');
    const hotReloadRequested = parsed.booleans.has('hot-reload') || artifactManifestPath !== undefined;
    const hotReloadMs = parseFiniteNumberFlag(parsed.values, 'hot-reload-ms', 2_000, { min: 20 });

    if (artifactManifestPath !== undefined && artifactSigningPubkeyPath === undefined) {
      throw new CliUsageError(
        '"--artifact-manifest" requires "--artifact-signing-pubkey <pem-or-json-path>" for Ed25519 signature verification.',
      );
    }

    if (hotReloadRequested) {
      if (
        artifactManifestPath === undefined &&
        calPath === undefined &&
        cotCalPath === undefined &&
        confPath === undefined &&
        cotConfPath === undefined &&
        oodPath === undefined
      ) {
        throw new CliUsageError(
          '"--hot-reload" requires --artifact-manifest or at least one of --calibrator, --cot-calibrator, --conformal, --cot-conformal, or --ood-index.',
        );
      }
      const loadedPubKeys =
        artifactSigningPubkeyPath !== undefined
          ? await loadArtifactSigningPublicKeys(artifactSigningPubkeyPath)
          : undefined;
      hotReloader = createArtifactHotReloader({
        ...(artifactManifestPath !== undefined
          ? {
              manifestPath: artifactManifestPath,
              ...(loadedPubKeys !== undefined
                ? typeof loadedPubKeys === 'object' &&
                  'asymmetricKeyType' in loadedPubKeys
                  ? { ed25519PublicKeyPem: loadedPubKeys as KeyObject }
                  : { ed25519PublicKeys: loadedPubKeys as Readonly<Record<string, KeyObject>> }
                : {}),
              requireSignedManifest: true,
            }
          : {
              ...(calPath !== undefined ? { calibrationPath: calPath } : {}),
              ...(cotCalPath !== undefined ? { cotCalibrationPath: cotCalPath } : {}),
              ...(confPath !== undefined ? { conformalPath: confPath } : {}),
              ...(cotConfPath !== undefined ? { cotConformalPath: cotConfPath } : {}),
              ...(oodPath !== undefined ? { oodIndexPath: oodPath } : {}),
            }),
        pollIntervalMs: hotReloadMs,
        onReload: (snapshot) => {
          emitStructuredServeLog(io, {
            level: 'info',
            event: 'hot_reload_success',
            revision: snapshot.revision,
            ...(snapshot.bundleId !== undefined ? { bundleId: snapshot.bundleId } : {}),
            ...(snapshot.loadedAtIso !== undefined ? { loadedAtIso: snapshot.loadedAtIso } : {}),
            ...(snapshot.calibrator !== undefined
              ? { calibratorSha256: snapshot.calibrator.artifactSha256 }
              : {}),
            ...(snapshot.conformalQuantiles !== undefined
              ? { conformalSha256: snapshot.conformalQuantiles.artifactSha256 }
              : {}),
            ...(snapshot.oodTree !== undefined
              ? { oodIndexSha256: snapshot.oodTree.artifactSha256 }
              : {}),
          });
        },
        onError: (err: Error) => {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'hot_reload_error',
            message: `Warning: artifact hot-reload failed (keeping last known good): ${err.message}`,
          });
        },
      });
    }

    if (artifactManifestPath !== undefined && hotReloader !== undefined) {
      const preRes = await hotReloader.reloadNow();
      if (!preRes.ok) {
        throw new CliUsageError(
          `Failed to load signed --artifact-manifest "${artifactManifestPath}": ${
            preRes.error?.message ?? 'unknown error'
          }`,
        );
      }
    }

    const manifestSnap = artifactManifestPath !== undefined ? hotReloader?.getSnapshot() : undefined;
    const calibrated =
      manifestSnap !== undefined
        ? manifestSnap.calibrator !== undefined &&
          manifestSnap.conformalQuantiles !== undefined &&
          manifestSnap.oodTree !== undefined
        : calPath !== undefined && confPath !== undefined && oodPath !== undefined;
    calibratedFlag = calibrated;

    if (hotReloader === undefined) {
      const hashStaticFile = async (slot: string, p: string | undefined): Promise<void> => {
        if (p === undefined) {
          return;
        }
        try {
          const buf = await fs.readFile(p);
          staticArtifactSha256s[slot] = createHash('sha256').update(buf).digest('hex');
        } catch {
          // engine.init() will surface missing/unreadable artifact errors cleanly
        }
      };
      await Promise.all([
        hashStaticFile('calibrator', calPath),
        hashStaticFile('cotCalibrator', cotCalPath),
        hashStaticFile('conformal', confPath),
        hashStaticFile('cotConformal', cotConfPath),
        hashStaticFile('oodIndex', oodPath),
      ]);
    }

    const taacPresetRaw = parsed.values.get('taac-rules');
    let taacPreset: ComplianceRulePreset | undefined;
    if (taacPresetRaw !== undefined) {
      if (taacPresetRaw !== 'gcc' && taacPresetRaw !== 'global' && taacPresetRaw !== 'gcc_and_global') {
        throw new CliUsageError(
          `Invalid "--taac-rules" preset "${taacPresetRaw}"; expected gcc | global | gcc_and_global.`,
        );
      }
      taacPreset = taacPresetRaw;
    }

    const rawGuardQuestions = parsed.values.get('guard-questions');
    const guardQuestionIds =
      rawGuardQuestions !== undefined
        ? rawGuardQuestions
            .split(',')
            .map((s) => s.trim())
            .filter((s) => s.length > 0)
        : undefined;
    const deterministicRules =
      taacPreset !== undefined
        ? createComplianceRulePack({
            preset: taacPreset,
            ...(guardQuestionIds !== undefined && guardQuestionIds.length > 0
              ? { guardQuestionIds }
              : {}),
          })
        : undefined;
    const minAllowConfidence = parsed.values.has('min-allow-confidence')
      ? parseFiniteNumberFlag(parsed.values, 'min-allow-confidence', 0.85, {
          min: 0,
          max: 1,
          exclusiveMin: true,
        })
      : undefined;
    const denyThreshold = parsed.values.has('deny-threshold')
      ? parseFiniteNumberFlag(parsed.values, 'deny-threshold', 0.85, {
          min: 0,
          max: 1,
          exclusiveMin: true,
        })
      : undefined;
    const riskGateEnabled =
      parsed.booleans.has('risk-gate') ||
      taacPreset !== undefined ||
      guardQuestionIds !== undefined ||
      minAllowConfidence !== undefined ||
      denyThreshold !== undefined;
    if (riskGateEnabled && !calibrated && !allowUncalibrated) {
      const missingArtifacts: string[] = [];
      if (manifestSnap !== undefined) {
        if (manifestSnap.calibrator === undefined) missingArtifacts.push('manifest.artifacts.calibrator');
        if (manifestSnap.conformalQuantiles === undefined) missingArtifacts.push('manifest.artifacts.conformal');
        if (manifestSnap.oodTree === undefined) missingArtifacts.push('manifest.artifacts.oodIndex');
      } else {
        if (calPath === undefined) missingArtifacts.push('--calibrator');
        if (confPath === undefined) missingArtifacts.push('--conformal');
        if (oodPath === undefined) missingArtifacts.push('--ood-index');
      }
      throw new CliUsageError(
        `Refusing uncalibrated RiskGate startup: missing ${missingArtifacts.join(', ')}. Run "j-decision calibrate" and supply all 3 artifacts (--calibrator, --conformal, --ood-index, or a complete signed --artifact-manifest), or explicitly pass "--allow-uncalibrated" for non-production local testing.`,
      );
    }
    if (riskGateEnabled && !allowUncalibrated && hotReloader !== undefined) {
      hotReloader.registerValidator?.((snap) => {
        if (
          snap.calibrator === undefined ||
          snap.conformalQuantiles === undefined ||
          snap.oodTree === undefined
        ) {
          throw new DecisionValidationError(
            'ERR_INVALID_CALIBRATION_DATA',
            'Refusing hot-reload snapshot that omits calibrator, conformal, or oodIndex while RiskGate is active without --allow-uncalibrated.',
          );
        }
      });
    }
    const riskGate = riskGateEnabled
      ? createDecisionRiskGate({
          ...(guardQuestionIds !== undefined && guardQuestionIds.length > 0
            ? { guardQuestionIds }
            : {}),
          ...(minAllowConfidence !== undefined ? { minAllowConfidence } : {}),
          ...(denyThreshold !== undefined ? { denyThreshold } : {}),
          ...(!calibrated && allowUncalibrated ? { allowUncalibrated: true } : {}),
        })
      : undefined;

    let stage0PreRouter: Stage0PreRouterConfig | undefined;
    const stage0ArtifactPath = parsed.values.get('stage0');
    if (stage0ArtifactPath !== undefined) {
      const rawStage0 = await readJsonObjectFile(stage0ArtifactPath);
      const artifact = parseStage0PreRouterArtifact(rawStage0);
      stage0Embedder = await resolveCliEmbedderClient({
        ...(parsed.values.has('stage0-embedder-socket')
          ? { socketPath: parsed.values.get('stage0-embedder-socket')! }
          : {}),
        ...(parsed.values.has('stage0-embedder-url')
          ? { baseUrl: parsed.values.get('stage0-embedder-url')! }
          : {}),
        allowLan: parsed.booleans.has('stage0-allow-lan'),
        ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
        ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
        modelId: parsed.values.get('stage0-model-id') ?? artifact.embedderModelId,
        ...(embedderLicense !== undefined ? { modelLicense: embedderLicense } : {}),
        ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
        ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
        ...(embedderHeaders !== undefined ? { headers: embedderHeaders } : {}),
        timeoutMs,
        ...(circuitBreakerOptions !== undefined ? { circuitBreaker: circuitBreakerOptions } : {}),
        targetDim: artifact.dimension,
        socketFlag: '--stage0-embedder-socket',
        urlFlag: '--stage0-embedder-url',
      });
      const minConfidence = parsed.values.has('stage0-min-confidence')
        ? parseFiniteNumberFlag(parsed.values, 'stage0-min-confidence', artifact.minConfidence, {
            min: 0,
            max: 1,
            exclusiveMin: true,
          })
        : undefined;
      const rawQList = parsed.values.get('stage0-questions');
      const enabledQuestionIds =
        rawQList !== undefined
          ? rawQList
              .split(',')
              .map((s) => s.trim())
              .filter((s) => s.length > 0)
          : undefined;
      stage0PreRouter = {
        artifact,
        ...(stage0Embedder !== undefined ? { embedder: stage0Embedder } : {}),
        ...(enabledQuestionIds !== undefined && enabledQuestionIds.length > 0
          ? { enabledQuestionIds }
          : {}),
        ...(minConfidence !== undefined ? { minConfidence } : {}),
      };
    }

    const oodEmbedderSocket = parseAliasedValueFlag(parsed, 'ood-embedder-socket', 'embedder-socket');
    const oodEmbedderUrl = parseAliasedValueFlag(parsed, 'ood-embedder-url', 'embedder-url');
    const oodEmbedderModelId = parseAliasedValueFlag(
      parsed,
      'ood-embedder-model-id',
      'embedder-model-id',
    );
    const oodEmbedderAllowLan = parseAliasedBooleanFlag(
      parsed,
      'ood-embedder-allow-lan',
      'embedder-allow-lan',
    );
    oodEmbedder = await resolveCliEmbedderClient({
      ...(oodEmbedderSocket !== undefined ? { socketPath: oodEmbedderSocket } : {}),
      ...(oodEmbedderUrl !== undefined ? { baseUrl: oodEmbedderUrl } : {}),
      allowLan: oodEmbedderAllowLan,
      ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
      ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
      ...(oodEmbedderModelId !== undefined ? { modelId: oodEmbedderModelId } : {}),
      ...(embedderLicense !== undefined ? { modelLicense: embedderLicense } : {}),
      preserveFullDim: oodEmbedderDim.preserveFullDim,
      ...(oodEmbedderDim.targetDim !== undefined ? { targetDim: oodEmbedderDim.targetDim } : {}),
      ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
      ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
      ...(embedderHeaders !== undefined ? { headers: embedderHeaders } : {}),
      timeoutMs,
      ...(circuitBreakerOptions !== undefined ? { circuitBreaker: circuitBreakerOptions } : {}),
      socketFlag: '--ood-embedder-socket',
      urlFlag: '--ood-embedder-url',
    });

    const cotPolicy = parseCotPolicyFromFlags(parsed);
    const cotModeActive: CotPolicyMode = cotPolicy?.mode ?? 'off';
    if (
      cotPolicy !== undefined &&
      cotPolicy.mode === 'selective' &&
      (cotPolicy.cotTrigger ?? 'conformal') === 'conformal' &&
      confPath === undefined &&
      manifestSnap?.conformalQuantiles === undefined
    ) {
      throw new CliUsageError(
        '"--cot-mode selective" with conformal triggering requires "--conformal <path.json>" or a signed "--artifact-manifest" containing "conformal" (or pass "--cot-trigger confidence_threshold").',
      );
    }
    if (
      cotPolicy !== undefined &&
      cotPolicy.mode === 'selective' &&
      (cotPolicy.cotTrigger ?? 'conformal') === 'conformal' &&
      hotReloader !== undefined
    ) {
      hotReloader.registerValidator?.((snap) => {
        if (snap.conformalQuantiles === undefined) {
          throw new DecisionValidationError(
            'ERR_INVALID_CONFORMAL_CONFIG',
            'Refusing hot-reload snapshot that omits conformal quantiles while --cot-mode selective (conformal trigger) is active.',
          );
        }
      });
    }

    const shadowLogger =
      shadowLogPath !== undefined
        ? new ShadowOverrideLogger({
            filePath: shadowLogPath,
            mode: 'redact',
            redactSnippetsHashOnly,
            allowFsgroupDir,
            ...(shadowHashSalt !== undefined ? { hashSalt: shadowHashSalt } : {}),
            ...(allowUnsaltedShadowLog ? { allowUnsaltedHash: true } : {}),
            ...(initialAuditSigningKey !== undefined
              ? { signingKey: initialAuditSigningKey.config }
              : {}),
            ...(auditMaxBytes !== undefined ? { maxFileBytes: auditMaxBytes } : {}),
            ...(auditSiemStdout ? { siemSink: (line: string) => io.stdout(`${line}\n`) } : {}),
          })
        : undefined;
    if (shadowLogger !== undefined) {
      await shadowLogger.validateParentDirectory();
    }

    const engine = createDecisionEngine({
      backend,
      modelId,
      ...(hotReloader !== undefined
        ? { hotReloader }
        : {
            ...(calPath !== undefined ? { calibrationPath: calPath } : {}),
            ...(cotCalPath !== undefined ? { cotCalibrationPath: cotCalPath } : {}),
            ...(confPath !== undefined ? { conformalPath: confPath } : {}),
            ...(cotConfPath !== undefined ? { cotConformalPath: cotConfPath } : {}),
            ...(oodPath !== undefined ? { oodIndexPath: oodPath } : {}),
          }),
      ...(oodEmbedder !== undefined ? { oodEmbedder } : {}),
      ...(cotPolicy !== undefined ? { cotPolicy } : {}),
      allowClientCotOverride,
      ...(effectivePromptTemplate !== undefined
        ? { promptTemplateFormat: effectivePromptTemplate }
        : {}),
      ...(stage0PreRouter !== undefined ? { stage0PreRouter } : {}),
      ...(radixBase !== undefined ? { radixBase } : {}),
      maxQuestions,
      maxHighAssuranceRotations,
      minRadixBase,
      maxPass2Buckets,
      maxLlmSubCallsPerRequest,
      ...(parsed.booleans.has('prior-debiasing')
        ? { usePriorDebiasing: true }
        : parsed.booleans.has('no-prior-debiasing') ||
            parsed.explicitFalseBooleans?.has('prior-debiasing')
          ? { usePriorDebiasing: false }
          : {}),
      ...(deterministicRules !== undefined ? { deterministicRules } : {}),
      ...(backend.provenanceAttestation !== undefined
        ? { provenanceAttestation: backend.provenanceAttestation }
        : {}),
      ...(backend.resolvedLicense !== undefined
        ? { resolvedLicense: backend.resolvedLicense }
        : {}),
    });
    await engine.init();
    hotReloader?.start();

    const onceRequested = parsed.booleans.has('once');
    if (onceRequested) {
      const upstreamReady = await checkUpstreamReady();
      if (!upstreamReady.ready) {
        throw new Error(
          `Upstream ${backendKind} readiness probe (${readyProbePath}) reported not ready during --once startup check${
            upstreamReady.reason ? `: ${upstreamReady.reason}` : '.'
          }`,
        );
      }
    }

    const listenPort = parseIntegerFlag(parsed.values, 'listen-port', 4460, {
      min: 0,
      max: 65535,
    });

    const oodDriftMonitor = createOodDriftMonitor();

    const server = createSystemOneServer({
      engine,
      modelId,
      ...(listenSocket !== undefined
        ? { socketPath: listenSocket }
        : { host: listenHost, port: listenPort }),
      allowLanLoopbackOverride: allowLan,
      allowContainerBind,
      allowFsgroupDir,
      ...(inboundTls !== undefined ? { tls: inboundTls } : {}),
      ...(opsListenOptions !== undefined ? { opsListen: opsListenOptions } : {}),
      cotMode: cotModeActive,
      maxConcurrentRequests,
      maxBodyBytes,
      requestTimeoutMs,
      maxQuestions,
      maxHighAssuranceRotations,
      minRadixBase,
      maxPass2Buckets,
      maxLlmSubCallsPerRequest,
      shutdownPrestopMs,
      shutdownDrainMs,
      checkReady: checkUpstreamReady,
      calibrated,
      getArtifactMetadata,
      getOodDriftSnapshot: () => oodDriftMonitor.snapshot(),
      getHotReloaderStats: () => hotReloader?.getStats() ?? { revision: 0, errorCount: 0 },
      onError: (err, ctx) => {
        emitStructuredServeLog(io, {
          level: 'error',
          event: 'server_error',
          ...(ctx?.requestId !== undefined ? { requestId: ctx.requestId } : {}),
          ...(ctx?.method !== undefined ? { method: ctx.method } : {}),
          ...(ctx?.path !== undefined ? { path: ctx.path } : {}),
          message: err instanceof Error ? err.message : String(err),
        });
      },
      onAuthFailure: (event) => {
        emitStructuredServeLog(io, {
          level: 'warn',
          event: 'auth_failed',
          statusCode: 401,
          requestId: event.requestId,
          method: event.method,
          path: event.path,
          ...(event.remoteAddress !== undefined ? { remoteAddress: event.remoteAddress } : {}),
        });
      },
      onRequestComplete: (event) => {
        if (event.statusCode === 503) {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'http_503',
            statusCode: event.statusCode,
            requestId: event.requestId,
            ...(event.traceparent !== undefined ? { traceparent: event.traceparent } : {}),
            method: event.method,
            path: event.path,
            latencyMs: event.latencyMs,
            ...(event.errorCode !== undefined ? { errorCode: event.errorCode } : {}),
          });
        }
      },
      ...(listenApiKeys !== undefined ? { apiKeys: listenApiKeys } : {}),
      ...(rateLimitOptions !== undefined ? { rateLimit: rateLimitOptions } : {}),
      ...(auditFailClosed ? { auditFailClosed: true } : {}),
      ...(riskGate !== undefined ? { evaluateGate: (v) => riskGate.evaluate(v) } : {}),
      onVerdictError: (hookErr: unknown) => {
        emitStructuredServeLog(io, {
          level: auditFailClosed ? 'error' : 'warn',
          event: 'shadow_log_error',
          failClosed: auditFailClosed,
          message: `Shadow-log write failed (${auditFailClosed ? 'fail-closed HTTP 503' : 'non-fatal'}): ${
            hookErr instanceof Error ? hookErr.message : String(hookErr)
          }`,
        });
      },
      onVerdict: async (verdict, gate, request, meta) => {
        oodDriftMonitor.record(verdict);
        if (shadowLogger === undefined) {
          return;
        }
        const gateRec =
          typeof gate === 'object' && gate !== null
            ? (gate as {
                action?: unknown;
                reason?: unknown;
                reasonCode?: unknown;
                gateReceiptSha256?: unknown;
              })
            : undefined;
        const isEscalated =
          verdict.abstained ||
          gateRec?.action === 'stepUp' ||
          gateRec?.action === 'deny';
        const shouldLog = auditAllVerdicts || isEscalated;
        if (!shouldLog) {
          return;
        }
        const contextSnippet = request?.context.text ?? '';
        const domain = request?.context.domain ?? 'general';
        const reason =
          typeof gateRec?.reason === 'string'
            ? gateRec.reason
            : isEscalated
              ? (verdict.escalationReason ?? 'auto_escalation')
              : 'verdict_audit';
        const requestSha256 =
          verdict.receipt.requestContextSha256 ?? verdict.receipt.receiptSha256;
        const actorId = meta?.actorId ?? verdict.receipt.actorId;
        const gateAction = typeof gateRec?.action === 'string' ? gateRec.action : undefined;
        const gateReasonCode =
          typeof gateRec?.reasonCode === 'string' ? gateRec.reasonCode : undefined;
        const gateReceiptSha256 =
          typeof gateRec?.gateReceiptSha256 === 'string'
            ? gateRec.gateReceiptSha256
            : undefined;
        const questionIds = Object.keys(verdict.answers);
        if (questionIds.length === 0) {
          await shadowLogger.append({
            eventKind: isEscalated ? 'auto_escalation' : 'verdict_audit',
            requestSha256,
            questionId: '__empty_verdict__',
            language: verdict.language,
            domain,
            contextSnippet,
            modelTopOption: 'ABSTAINED',
            humanSelectedOption: 'ABSTAINED',
            reason,
            receiptSha256: verdict.receipt.receiptSha256,
            ...(verdict.ood.checked ? { oodDistance: verdict.ood.distance } : {}),
            ...(actorId !== undefined ? { actorId } : {}),
            ...(gateAction !== undefined ? { gateAction } : {}),
            ...(gateReasonCode !== undefined ? { gateReasonCode } : {}),
            ...(gateReceiptSha256 !== undefined ? { gateReceiptSha256 } : {}),
          });
        } else {
          for (const qId of questionIds) {
            await shadowLogger.appendFromVerdict({
              verdict,
              questionId: qId,
              eventKind: isEscalated ? 'auto_escalation' : 'verdict_audit',
              requestSha256,
              contextSnippet,
              domain,
              reason,
              ...(actorId !== undefined ? { actorId } : {}),
              ...(gateAction !== undefined ? { gateAction } : {}),
              ...(gateReasonCode !== undefined ? { gateReasonCode } : {}),
              ...(gateReceiptSha256 !== undefined ? { gateReceiptSha256 } : {}),
            });
          }
        }
      },
    });

    const address = await server.start();
    let activeAuditKeyFingerprint = initialAuditSigningKey?.fingerprintSha256;
    let activeAuditKeyId = initialAuditSigningKey?.config.keyId;
    const baseAuditKeyId = auditSigningKeyId ?? initialAuditSigningKey?.config.keyId ?? 'audit';
    const usedAuditKeyIds = new Set<string>(
      activeAuditKeyId !== undefined ? [activeAuditKeyId] : [],
    );
    let activePiiSaltFingerprint =
      shadowHashSalt !== undefined
        ? createHash('sha256').update(shadowHashSalt, 'utf8').digest('hex')
        : undefined;
    let auditAutoRotationSeq = 0;

    const reloadSecretsImpl = async (): Promise<{
      readonly apiKeysReloaded: boolean;
      readonly auditSigningKeyRotated: boolean;
      readonly piiKeysRotated: boolean;
      readonly tlsReloaded: boolean;
    }> => {
      let apiKeysReloaded = false;
      let auditSigningKeyRotated = false;
      let piiKeysRotated = false;
      let tlsReloaded = false;

      if (listenApiKeysFile !== undefined) {
        try {
          const nextKeys = await loadApiKeysFromFile(listenApiKeysFile, { allowFsgroupDir });
          server.setApiKeys(nextKeys);
          apiKeysReloaded = true;
        } catch (err) {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'api_keys_reload_error',
            message: `Keeping previous Bearer API keys after reload failure: ${
              err instanceof Error ? err.message : String(err)
            }`,
          });
        }
      }

      if (shadowLogger !== undefined && shadowLogger.isSignedAuditEnabled()) {
        try {
          let nextRaw: string | undefined;
          let sourceLabel = '';
          if (auditSigningKeyPem !== undefined) {
            nextRaw = await readPrivateSecretFileNoFollow(
              auditSigningKeyPem,
              '--audit-signing-key-pem',
              allowFsgroupDir,
            );
            sourceLabel = `--audit-signing-key-pem "${auditSigningKeyPem}"`;
          } else if (auditSigningKeyEnv !== undefined) {
            const envVal = process.env[auditSigningKeyEnv];
            if (typeof envVal === 'string' && envVal.trim().length > 0) {
              nextRaw = envVal;
              sourceLabel = `--audit-signing-key-env "${auditSigningKeyEnv}"`;
            }
          }
          if (nextRaw !== undefined) {
            const parsedNext = parseAuditSigningKeyMaterial(
              nextRaw,
              activeAuditKeyId,
              sourceLabel,
            );
            if (
              parsedNext.fingerprintSha256 !== activeAuditKeyFingerprint ||
              parsedNext.config.keyId !== activeAuditKeyId
            ) {
              let nextConfig = parsedNext.config;
              while (usedAuditKeyIds.has(nextConfig.keyId)) {
                auditAutoRotationSeq += 1;
                nextConfig = {
                  ...nextConfig,
                  keyId: `${baseAuditKeyId}-r${auditAutoRotationSeq}`,
                };
              }
              await shadowLogger.rotateSigningKey(nextConfig, 'sighup_rotation');
              usedAuditKeyIds.add(nextConfig.keyId);
              activeAuditKeyFingerprint = parsedNext.fingerprintSha256;
              activeAuditKeyId = nextConfig.keyId;
              auditSigningKeyRotated = true;
            }
          }
        } catch (err) {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'audit_key_rotation_error',
            message: `Keeping active audit signing key after reload failure: ${
              err instanceof Error ? err.message : String(err)
            }`,
          });
        }
      }

      if (shadowLogger !== undefined) {
        try {
          let nextSaltRaw: string | undefined;
          if (shadowHashSaltFile !== undefined) {
            nextSaltRaw = (
              await readPrivateSecretFileNoFollow(
                shadowHashSaltFile,
                '--shadow-hash-salt-file',
                allowFsgroupDir,
              )
            ).trim();
          } else if (shadowHashSaltEnv !== undefined) {
            const envVal = process.env[shadowHashSaltEnv];
            if (typeof envVal === 'string' && envVal.trim().length > 0) {
              nextSaltRaw = envVal.trim();
            }
          }
          if (nextSaltRaw !== undefined) {
            const fp = createHash('sha256').update(nextSaltRaw, 'utf8').digest('hex');
            if (fp !== activePiiSaltFingerprint) {
              shadowLogger.rotatePiiKeys(nextSaltRaw);
              activePiiSaltFingerprint = fp;
              piiKeysRotated = true;
            }
          }
        } catch (err) {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'pii_key_rotation_error',
            message: `Keeping active PII tokenization key after reload failure: ${
              err instanceof Error ? err.message : String(err)
            }`,
          });
        }
      }

      if (inboundTls !== undefined) {
        try {
          const nextTls = await loadInboundTlsConfig();
          if (nextTls !== undefined) {
            server.reloadTlsContext(nextTls);
            tlsReloaded = true;
          }
        } catch (err) {
          emitStructuredServeLog(io, {
            level: 'warn',
            event: 'tls_reload_error',
            message: `Keeping active TLS context after reload failure: ${
              err instanceof Error ? err.message : String(err)
            }`,
          });
        }
      }

      emitStructuredServeLog(io, {
        level: 'info',
        event: 'secrets_reloaded',
        apiKeysReloaded,
        auditSigningKeyRotated,
        piiKeysRotated,
        tlsReloaded,
      });

      return { apiKeysReloaded, auditSigningKeyRotated, piiKeysRotated, tlsReloaded };
    };

    let reloadSecretsQueue: Promise<unknown> = Promise.resolve();
    const reloadSecrets = (): Promise<{
      readonly apiKeysReloaded: boolean;
      readonly auditSigningKeyRotated: boolean;
      readonly piiKeysRotated: boolean;
      readonly tlsReloaded: boolean;
    }> => {
      const next = reloadSecretsQueue.then(() => reloadSecretsImpl());
      reloadSecretsQueue = next.then(
        () => undefined,
        () => undefined,
      );
      return next;
    };

    let apiKeysPollTimer: ReturnType<typeof setInterval> | undefined;
    if (listenApiKeysFile !== undefined) {
      apiKeysPollTimer = setInterval(() => {
        void loadApiKeysFromFile(listenApiKeysFile, { allowFsgroupDir })
          .then((nextKeys) => {
            server.setApiKeys(nextKeys);
          })
          .catch((err: unknown) => {
            emitStructuredServeLog(io, {
              level: 'warn',
              event: 'api_keys_reload_error',
              message: `Keeping previous Bearer API keys after poll failure: ${
                err instanceof Error ? err.message : String(err)
              }`,
            });
          });
      }, apiKeysReloadMs);
      apiKeysPollTimer.unref?.();
    }

    let closePromise: Promise<void> | undefined;
    const close = async (): Promise<void> => {
      if (closePromise !== undefined) {
        return closePromise;
      }
      closePromise = (async () => {
        let firstErr: unknown;
        const capture = async (fn: () => Promise<void> | void): Promise<void> => {
          try {
            await fn();
          } catch (err) {
            if (firstErr === undefined) {
              firstErr = err;
            }
          }
        };
        if (apiKeysPollTimer !== undefined) {
          clearInterval(apiKeysPollTimer);
          apiKeysPollTimer = undefined;
        }
        hotReloader?.stop();
        // 1. Graceful HTTP/UDS drain (/ready -> 503 draining -> prestop -> srv.close + closeIdle -> drain <= 15s)
        await capture(() => server.close());
        // 2. Flush durable shadow audit writes after in-flight requests finish
        if (shadowLogger !== undefined) {
          await capture(() => shadowLogger.flush());
        }
        // 3. Close upstream readiness client, embedders, and backend strictly AFTER drain completes
        await capture(() => readyProbeClient.close());
        if (oodEmbedder !== undefined) {
          await capture(() => oodEmbedder!.close());
        }
        if (stage0Embedder !== undefined) {
          await capture(() => stage0Embedder!.close());
        }
        await capture(() => backend.close());
        if (firstErr !== undefined) {
          throw firstErr;
        }
      })();
      return closePromise;
    };

    if (!calibrated) {
      io.stderr(
        'Notice: serving uncalibrated (requires all 3 of --calibrator, --conformal, and --ood-index for calibrated=true). Run "j-decision calibrate" before production gating.\n',
      );
    }

    if (parsed.booleans.has('json')) {
      io.stdout(
        `${JSON.stringify(
          {
            ok: true,
            backend: backendKind,
            modelId,
            address,
            calibrated,
            hotReloadEnabled: hotReloader !== undefined,
            riskGateEnabled,
            stage0Enabled: stage0PreRouter !== undefined,
            oodEmbedderEnabled: oodEmbedder !== undefined,
            shadowLogEnabled: shadowLogger !== undefined,
            allowClientCotOverride,
            cotMode: cotModeActive,
            wanEgressBytes: 0,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      io.stdout(
        `J-Decision /v1/systemone serving on ${address.url ?? address.socketPath ?? 'local'} (backend=${backendKind}, model=${modelId}, calibrated=${calibrated}, wanEgressBytes=0)\n`,
      );
    }

    return {
      ok: true,
      once: onceRequested,
      backend: backendKind,
      modelId,
      address,
      calibrated,
      hotReloadEnabled: hotReloader !== undefined,
      riskGateEnabled,
      stage0Enabled: stage0PreRouter !== undefined,
      oodEmbedderEnabled: oodEmbedder !== undefined,
      shadowLogEnabled: shadowLogger !== undefined,
      allowClientCotOverride,
      cotMode: cotModeActive,
      server,
      ...(shadowLogger !== undefined ? { shadowLogger } : {}),
      reloadSecrets,
      close,
    };
  } catch (err) {
    await cleanupStartupResources();
    throw err;
  }
}

/**
 * Runs `j-decision serve` until SIGINT/SIGTERM (or exits immediately when `--once` is passed),
 * reloading mounted Bearer/audit/PII secrets live on `SIGHUP`.
 */
export async function runServeCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<void> {
  const handle = await startServeCommand(args, io);
  if (handle.once) {
    await handle.close();
    return;
  }

  await new Promise<void>((resolve) => {
    const onSighup = (): void => {
      void handle.reloadSecrets().catch((err: unknown) => {
        emitStructuredServeLog(io, {
          level: 'error',
          event: 'sighup_reload_error',
          message: err instanceof Error ? err.message : String(err),
        });
      });
    };
    const shutdown = (): void => {
      process.off('SIGINT', shutdown);
      process.off('SIGTERM', shutdown);
      process.off('SIGHUP', onSighup);
      void handle
        .close()
        .catch((err: unknown) => {
          emitStructuredServeLog(io, {
            level: 'error',
            event: 'shutdown_error',
            message: err instanceof Error ? err.message : String(err),
          });
        })
        .finally(resolve);
    };
    process.on('SIGHUP', onSighup);
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
  });
}
