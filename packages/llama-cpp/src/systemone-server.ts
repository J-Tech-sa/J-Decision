import crypto from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import fs from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import type tls from 'node:tls';
import {
  DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS,
  DEFAULT_SERVER_MAX_LLM_SUBCALLS,
  DEFAULT_SERVER_MAX_PASS2_BUCKETS,
  DEFAULT_SERVER_MAX_QUESTIONS,
  DEFAULT_SERVER_MIN_RADIX_BASE,
  DecisionValidationError,
  OodBallTreeError,
  estimateWorstCaseLlmSubCalls,
  validateDecisionRequest,
  validateHighAssuranceOptions,
  type CotPolicy,
  type CotPolicyMode,
  type DecisionContext,
  type DecisionEngine,
  type DecisionEvaluationResult,
  type DecisionRequest,
  type HighAssuranceOptions,
  type LanguageTag,
  type QuestionSpec,
} from '@j-tech-sa/decision';
import { MissingTokenProbsError } from './grammar-scorer.ts';
import {
  CircuitBreakerOpenError,
  LlamaServerHttpError,
  resolveW3cTraceContext,
  runWithTraceContext,
  validateBindHost,
  validateLocalHost,
} from './uds-http-client.ts';
import {
  ensurePrivateSocketDirectory,
  safeChmodSocket,
  safeUnlinkSocket,
} from './uds-socket-security.ts';

export const MIN_SYSTEMONE_API_KEY_LENGTH = 32;
export const MAX_RATE_LIMIT_BUCKETS = 10_000;
export const DEFAULT_MAX_BATCH_ITEMS = 64;
export const DEFAULT_SHUTDOWN_PRESTOP_MS = 0;
export const DEFAULT_SHUTDOWN_DRAIN_MS = 15_000;

function wantsArabicErrorMessage(req: http.IncomingMessage): boolean {
  const raw = req.headers['accept-language'];
  const header = Array.isArray(raw) ? raw.join(',') : raw;
  if (typeof header !== 'string' || header.trim().length === 0) {
    return false;
  }
  for (const part of header.split(',')) {
    const trimmed = part.trim().toLowerCase();
    if (trimmed.length === 0) {
      continue;
    }
    const [tagPart, ...params] = trimmed.split(';');
    const tag = tagPart?.trim() ?? '';
    if (tag === 'ar' || tag.startsWith('ar-')) {
      const qParam = params.find((p) => p.trim().startsWith('q='));
      if (qParam !== undefined) {
        const qVal = Number(qParam.trim().slice(2));
        if (Number.isFinite(qVal) && qVal <= 0) {
          continue;
        }
      }
      return true;
    }
  }
  return false;
}

function translateErrorCodeToArabic(code: string, statusCode: number): string {
  switch (code) {
    case 'ERR_UNAUTHORIZED':
      return 'مفتاح واجهة البرمجة مفقود أو غير صالح.';
    case 'ERR_DNS_REBINDING_HOST_FORBIDDEN':
      return 'ترويسة Host غير مسموح بها (حماية ضد هجمات إعادة ربط DNS).';
    case 'ERR_MTLS_CLIENT_CERT_REQUIRED':
      return 'شهادة العميل (mTLS) مطلوبة للوصول إلى مسارات /v1/*.';
    case 'ERR_MTLS_CLIENT_CERT_INVALID':
      return 'تم رفض شهادة العميل (mTLS) لأنها غير موثوقة أو منتهية الصلاحية.';
    case 'ERR_RATE_LIMITED':
      return 'تم تجاوز حد معدل الطلبات؛ يرجى إعادة المحاولة بعد قليل.';
    case 'ERR_INVALID_JSON':
      return 'صيغة JSON في جسم الطلب غير صالحة.';
    case 'ERR_INVALID_REQUEST':
    case 'ERR_INVALID_PARAMETER':
    case 'ERR_INVALID_OPTIONS_COUNT':
      return 'بيانات الطلب غير صالحة؛ يرجى مراجعة الحقول والحدود المسموحة.';
    case 'ERR_MISSING_TOKEN_PROBS':
      return 'لم يُرجِع النموذج الخلفي احتمالات الرموز المطلوبة للخيارات المحددة.';
    case 'ERR_UPSTREAM_BAD_GATEWAY':
      return 'رفض خادم الاستدلال الخلفي الطلب بسبب خطأ حتمي في المدخلات.';
    case 'ERR_CIRCUIT_OPEN':
      return 'قاطع الدائرة للخادم الخلفي مفتوح مؤقتاً بسبب أعطال متكررة؛ يرجى إعادة المحاولة لاحقاً.';
    case 'ERR_SERVER_DRAINING':
      return 'الخادم في وضع الإيقاف الآمن؛ يرجى توجيه الطلب إلى نسخة أخرى.';
    case 'ERR_SERVER_OVERLOADED':
      return 'تم الوصول إلى الحد الأقصى للطلبات المتزامنة؛ يرجى إعادة المحاولة بعد قليل.';
    case 'ERR_REQUEST_TIMEOUT':
      return 'انتهت مهلة معالجة الطلب في الخادم؛ يرجى إعادة المحاولة لاحقاً.';
    case 'ERR_AUDIT_LOG_FAILED':
      return 'تعذر حفظ سجل التدقيق الإلزامي؛ تم رفض الطلب وفق سياسة الإغلاق الآمن.';
    case 'ERR_PAYLOAD_TOO_LARGE':
      return 'حجم جسم الطلب يتجاوز الحد الأقصى المسموح به.';
    case 'ERR_NOT_FOUND':
      return 'المسار المطلوب غير موجود.';
    case 'ERR_METHOD_NOT_ALLOWED':
      return 'طريقة HTTP المستخدمة غير مسموحة لهذا المسار.';
    case 'ERR_PROVENANCE_REJECTED':
      return 'تم رفض النموذج وفق سياسة التحقق من المصدر والترخيص.';
    default:
      if (statusCode === 400) {
        return 'طلب غير صالح؛ يرجى التحقق من المدخلات.';
      }
      if (statusCode === 422) {
        return 'تعذر معالجة الطلب بسبب عدم توفر احتمالات الرموز المطلوبة.';
      }
      if (statusCode === 502) {
        return 'استجابة خطأ غير قابلة لإعادة المحاولة من الخادم الخلفي.';
      }
      if (statusCode === 504) {
        return 'انتهت مهلة معالجة الطلب في الخادم؛ يرجى إعادة المحاولة لاحقاً.';
      }
      if (statusCode >= 500) {
        return 'الخدمة غير متاحة مؤقتاً؛ يرجى إعادة المحاولة لاحقاً.';
      }
      return 'تعذر إتمام الطلب.';
  }
}

const FORBIDDEN_IMDS_HOSTS = new Set([
  'metadata.google.internal',
  'metadata.goog',
  'metadata.internal',
  'metadata',
  'instance-data',
  '169.254.169.254',
  '100.100.100.200',
  'fd00:ec2::254',
  '::ffff:169.254.169.254',
]);

const ALLOWED_INBOUND_HOST_SUFFIXES: readonly string[] = [
  '.svc.cluster.local',
  '.cluster.local',
  '.svc',
  '.local',
  '.internal',
  '.lan',
  '.home.arpa',
  '.corp',
  '.intranet',
];

function isValidInboundPort(portRaw: string): boolean {
  if (!/^\d{1,5}$/.test(portRaw)) {
    return false;
  }
  const port = Number(portRaw);
  return Number.isInteger(port) && port >= 1 && port <= 65535;
}

function isAllowedInboundHostHeader(
  rawHostHeader: string | readonly string[] | undefined,
): boolean {
  if (rawHostHeader === undefined) {
    return true;
  }
  if (Array.isArray(rawHostHeader)) {
    if (rawHostHeader.length === 0) {
      return true;
    }
    if (rawHostHeader.length > 1) {
      return false;
    }
  }
  const single = Array.isArray(rawHostHeader) ? rawHostHeader[0]! : rawHostHeader;
  const raw = single.trim().toLowerCase();
  if (
    raw.length === 0 ||
    /\s/.test(raw) ||
    raw.includes(',') ||
    raw.includes('@') ||
    raw.includes('/') ||
    raw.includes('\\')
  ) {
    return false;
  }

  let hostname: string;
  if (raw.startsWith('[')) {
    const bracketMatch = /^\[([^\]]+)\](?::(\d{1,5}))?$/.exec(raw);
    if (bracketMatch === null || bracketMatch[1] === undefined) {
      return false;
    }
    if (bracketMatch[2] !== undefined && !isValidInboundPort(bracketMatch[2])) {
      return false;
    }
    hostname = bracketMatch[1];
  } else {
    const colonCount = (raw.match(/:/g) ?? []).length;
    if (colonCount > 1) {
      return false;
    }
    if (colonCount === 1) {
      const colonIdx = raw.indexOf(':');
      const hostPart = raw.slice(0, colonIdx);
      const portPart = raw.slice(colonIdx + 1);
      if (!isValidInboundPort(portPart)) {
        return false;
      }
      hostname = hostPart;
    } else {
      hostname = raw;
    }
  }

  if (hostname.endsWith('.') && hostname.length > 1) {
    hostname = hostname.slice(0, -1);
  }
  if (hostname.length === 0 || FORBIDDEN_IMDS_HOSTS.has(hostname)) {
    return false;
  }

  try {
    validateLocalHost(hostname, true, ALLOWED_INBOUND_HOST_SUFFIXES);
    return true;
  } catch {
    return false;
  }
}

function classifySystemOneError(err: unknown): {
  readonly statusCode: number;
  readonly code: string;
  readonly message: string;
  readonly retryAfterSec?: number;
  readonly isServerError: boolean;
} {
  if (err instanceof MissingTokenProbsError) {
    return {
      statusCode: 422,
      code: 'ERR_MISSING_TOKEN_PROBS',
      message:
        'Upstream model omitted required candidate token probabilities (unconstrained or missing logprobs).',
      isServerError: false,
    };
  }
  if (err instanceof CircuitBreakerOpenError) {
    return {
      statusCode: 503,
      code: 'ERR_CIRCUIT_OPEN',
      message: 'Service temporarily unavailable (upstream circuit breaker open).',
      retryAfterSec: err.retryAfterSec,
      isServerError: true,
    };
  }
  if (err instanceof LlamaServerHttpError) {
    if (err.statusCode >= 400 && err.statusCode < 500) {
      return {
        statusCode: 502,
        code: 'ERR_UPSTREAM_BAD_GATEWAY',
        message: 'Upstream inference backend rejected request with a deterministic 4xx error.',
        isServerError: true,
      };
    }
    return {
      statusCode: 503,
      code: 'ERR_UPSTREAM_UNAVAILABLE',
      message: 'Service temporarily unavailable.',
      retryAfterSec:
        err.retryAfterMs !== undefined ? Math.max(1, Math.ceil(err.retryAfterMs / 1000)) : 1,
      isServerError: true,
    };
  }
  if (err instanceof DecisionValidationError || err instanceof OodBallTreeError) {
    return {
      statusCode: 400,
      code: err.code,
      message: err.message,
      isServerError: false,
    };
  }
  const explicitStatus =
    typeof err === 'object' &&
    err !== null &&
    'statusCode' in err &&
    typeof (err as { statusCode?: unknown }).statusCode === 'number'
      ? (err as { statusCode: number }).statusCode
      : 503;
  const errCode =
    typeof err === 'object' &&
    err !== null &&
    'code' in err &&
    typeof (err as { code?: unknown }).code === 'string'
      ? (err as { code: string }).code
      : 'ERR_SYSTEMONE_EXECUTION';
  const isServerError = explicitStatus >= 500;
  if (errCode === 'ERR_REQUEST_TIMEOUT' || explicitStatus === 504) {
    return {
      statusCode: 504,
      code: 'ERR_REQUEST_TIMEOUT',
      message:
        err instanceof Error && err.message.trim().length > 0
          ? err.message
          : 'Request exceeded server requestTimeoutMs wall-clock deadline.',
      retryAfterSec: 1,
      isServerError: true,
    };
  }
  return {
    statusCode: explicitStatus,
    code: errCode,
    message: isServerError
      ? 'Service temporarily unavailable.'
      : err instanceof Error
        ? err.message
        : String(err),
    ...(explicitStatus === 503 ? { retryAfterSec: 1 } : {}),
    isServerError,
  };
}

export interface SystemOneApiKeyInput {
  readonly keyId?: string;
  readonly secret: string;
}

export interface SystemOneRateLimitOptions {
  /** Sustained requests per second allowed per client IP bucket. */
  readonly requestsPerSecond: number;
  /** Maximum burst capacity per client IP bucket (default: `Math.max(1, Math.ceil(requestsPerSecond * 2))`). */
  readonly burst?: number;
  /** Maximum in-process bounded-LRU IP buckets (default & hard ceiling: `10_000`). */
  readonly maxBuckets?: number;
  /**
   * Number of trusted reverse-proxy hops in front of the server (`0` default = ignore `X-Forwarded-For` completely).
   * When `> 0`, extracts client IP right-to-left at `chain.length - trustProxyHops`.
   */
  readonly trustProxyHops?: number;
}

export interface SystemOneVerdictMeta {
  readonly requestId: string;
  readonly actorId?: string;
}

export interface SystemOneReadyProbeResult {
  readonly ready: boolean;
  readonly calibrated?: boolean;
  readonly artifactRevision?: number;
  readonly artifactSha256s?: Readonly<Record<string, string>>;
  readonly checks?: Readonly<Record<string, boolean>>;
  readonly reason?: string;
}

export interface SystemOneOodDriftMetricsSnapshot {
  readonly sampleCount: number;
  readonly abstentionRate: number;
  readonly p95DistanceRatio: number;
  readonly status: 'ok' | 'warn' | 'critical';
}

export interface SystemOneHotReloaderMetricsSnapshot {
  readonly revision: number;
  readonly errorCount: number;
}

export interface SystemOneRequestEvent {
  readonly requestId: string;
  readonly traceparent?: string;
  readonly method: string;
  readonly path: string;
  readonly statusCode: number;
  readonly latencyMs: number;
  readonly errorCode?: string;
}

export interface SystemOneAuthFailureEvent {
  readonly requestId: string;
  readonly method: string;
  readonly path: string;
  readonly remoteAddress?: string;
}

export interface SystemOneTlsOptions {
  /** PEM server certificate chain. */
  readonly cert: string | Buffer;
  /** PEM server private key. */
  readonly key: string | Buffer;
  /** Optional PEM CA certificate(s) for verifying inbound mTLS client certificates on `/v1/*` routes. */
  readonly ca?: string | Buffer;
  /**
   * Require verified mTLS client certificates (`req.socket.authorized === true`) on `/v1/*` routes.
   * Defaults to `true` when `ca` is provided, `false` otherwise. `/health`, `/ready`, and `/metrics`
   * remain accessible without client certs so kubelet probes never break.
   */
  readonly requireClientCert?: boolean;
  /** Minimum TLS protocol version (strict floor: `'TLSv1.3'`). */
  readonly minVersion?: 'TLSv1.3';
}

export interface SystemOneOpsListenOptions {
  /** Bind host for dedicated plaintext kubelet/ops listener (default: `'127.0.0.1'`). */
  readonly host?: string;
  /** Bind port for dedicated plaintext kubelet/ops listener (`/health`, `/ready`, `/metrics` only). */
  readonly port: number;
}

export interface SystemOneServerOptions {
  readonly engine: DecisionEngine | (() => DecisionEngine);
  readonly modelId?: string;
  readonly host?: string;
  readonly port?: number;
  readonly socketPath?: string;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowContainerBind?: boolean;
  /** Permit Kubernetes `securityContext.fsGroup` group-owned UDS directories/sockets (`2770`/`0660`, zero world bits, non-symlink). */
  readonly allowFsgroupDir?: boolean;
  /** Optional native TLS 1.3 / mTLS configuration for inbound TCP serving. */
  readonly tls?: SystemOneTlsOptions;
  /** Optional dedicated plaintext loopback listener serving ONLY `/health`, `/ready`, and `/metrics`. */
  readonly opsListen?: SystemOneOpsListenOptions;
  readonly cotMode?: CotPolicyMode;
  readonly checkReady?: () =>
    | boolean
    | SystemOneReadyProbeResult
    | Promise<boolean | SystemOneReadyProbeResult>;
  /** Optional calibration metadata exposed on `GET /ready` when `checkReady` returns a plain boolean. */
  readonly calibrated?: boolean;
  readonly getArtifactMetadata?: () => {
    readonly calibrated?: boolean;
    readonly artifactRevision: number;
    readonly artifactSha256s: Readonly<Record<string, string>>;
  };
  /** Optional `OodDriftMonitor.snapshot()` provider wired into Prometheus `GET /metrics`. */
  readonly getOodDriftSnapshot?: () => SystemOneOodDriftMetricsSnapshot;
  /** Optional `ArtifactHotReloader.getStats()` provider wired into Prometheus `GET /metrics`. */
  readonly getHotReloaderStats?: () => SystemOneHotReloaderMetricsSnapshot;
  readonly maxBodyBytes?: number;
  readonly maxConcurrentRequests?: number;
  readonly maxConnections?: number;
  readonly maxQuestions?: number;
  readonly maxHighAssuranceRotations?: number;
  readonly minRadixBase?: number;
  readonly maxPass2Buckets?: number;
  readonly maxLlmSubCallsPerRequest?: number;
  /** Maximum items permitted per `POST /v1/systemone/batch` call (default: `64`). */
  readonly maxBatchItems?: number;
  readonly headersTimeoutMs?: number;
  readonly requestTimeoutMs?: number;
  readonly keepAliveTimeoutMs?: number;
  readonly shutdownPrestopMs?: number;
  readonly shutdownDrainMs?: number;
  readonly apiKey?: string;
  /** Multiple active Bearer keys (for zero-downtime key rotation); every key enforces `>= 32` chars and full-set constant-time scan. */
  readonly apiKeys?: readonly (string | SystemOneApiKeyInput)[];
  /** Optional strict in-process bounded-LRU (`<= 10_000` buckets) XFF-safe rate limiter. */
  readonly rateLimit?: SystemOneRateLimitOptions;
  /** Fail closed with HTTP 503 (`ERR_AUDIT_LOG_FAILED`) if `onVerdict` audit persistence fails (e.g. `ENOSPC`). */
  readonly auditFailClosed?: boolean;
  readonly onError?: (error: unknown, context?: { readonly requestId?: string; readonly method?: string; readonly path?: string }) => void;
  readonly onAuthFailure?: (event: SystemOneAuthFailureEvent) => void;
  readonly onRequestComplete?: (event: SystemOneRequestEvent) => void;
  readonly evaluateGate?: (verdict: DecisionEvaluationResult) => unknown;
  readonly onVerdict?: (
    verdict: DecisionEvaluationResult,
    gate?: unknown,
    request?: DecisionRequest,
    meta?: SystemOneVerdictMeta,
  ) => void | Promise<void>;
  readonly onVerdictError?: (error: unknown) => void;
}

export interface SystemOneOpsAddress {
  readonly host: string;
  readonly port: number;
  readonly url: string;
}

export interface SystemOneServerAddress {
  readonly transport: 'uds' | 'http' | 'https';
  readonly socketPath?: string;
  readonly host?: string;
  readonly port?: number;
  readonly url?: string;
  readonly opsAddress?: SystemOneOpsAddress;
}

export interface SystemOneHttpServer {
  start(): Promise<SystemOneServerAddress>;
  close(): Promise<void>;
  address(): SystemOneServerAddress | undefined;
  /** Atomically replaces the active inbound Bearer API key ring (enforcing `>= 32`-char floor on all keys). */
  setApiKeys(keys: readonly (string | SystemOneApiKeyInput)[]): void;
  /**
   * Atomically swaps the inbound TLS 1.3 / mTLS certificate, private key, and optional client CA
   * via `https.Server.setSecureContext` with zero dropped connections.
   */
  reloadTlsContext(tlsOptions: SystemOneTlsOptions): void;
  /** Returns current bounded-LRU rate-limit bucket count (for diagnostics/metrics). */
  getRateLimitBucketCount(): number;
}

const PROMETHEUS_LATENCY_BUCKETS_SEC = [
  0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
] as const;

const KNOWN_METRIC_ROUTES = new Set([
  '/health',
  '/ready',
  '/metrics',
  '/v1/models',
  '/v1/systemone',
  '/v1/systemone/batch',
]);

function normalizeMetricRoute(reqPath: string): string {
  return KNOWN_METRIC_ROUTES.has(reqPath) ? reqPath : 'other';
}

function escapePromLabel(val: string): string {
  return val.replace(/\\/g, '\\\\').replace(/"/g, '\\"').replace(/\n/g, '\\n');
}

interface RouteHistogram {
  readonly counts: number[];
  sumSec: number;
  total: number;
}

class SystemOneMetricsCollector {
  private readonly requestsTotal = new Map<string, number>();
  private readonly latencyHistograms = new Map<string, RouteHistogram>();
  private readonly riskGateTotal = new Map<string, number>();
  private authFailuresTotal = 0;
  private http503Total = 0;
  private rateLimitedTotal = 0;
  private missingTokenProbsTotal = 0;

  recordRequest(method: string, reqPath: string, statusCode: number, latencyMs: number): void {
    const route = normalizeMetricRoute(reqPath);
    const key = `${method}|${route}|${statusCode}`;
    this.requestsTotal.set(key, (this.requestsTotal.get(key) ?? 0) + 1);
    if (statusCode === 401 || statusCode === 403) {
      this.authFailuresTotal += 1;
    } else if (statusCode === 429) {
      this.rateLimitedTotal += 1;
    } else if (statusCode === 503) {
      this.http503Total += 1;
    }
    const sec = Math.max(0, latencyMs) / 1000;
    let hist = this.latencyHistograms.get(route);
    if (hist === undefined) {
      hist = {
        counts: new Array<number>(PROMETHEUS_LATENCY_BUCKETS_SEC.length).fill(0),
        sumSec: 0,
        total: 0,
      };
      this.latencyHistograms.set(route, hist);
    }
    for (let i = 0; i < PROMETHEUS_LATENCY_BUCKETS_SEC.length; i += 1) {
      if (sec <= PROMETHEUS_LATENCY_BUCKETS_SEC[i]!) {
        hist.counts[i] = (hist.counts[i] ?? 0) + 1;
      }
    }
    hist.sumSec += sec;
    hist.total += 1;
  }

  recordRiskGate(action: string, reasonCode: string): void {
    const key = `${action}|${reasonCode}`;
    this.riskGateTotal.set(key, (this.riskGateTotal.get(key) ?? 0) + 1);
  }

  recordMissingTokenProbs(): void {
    this.missingTokenProbsTotal += 1;
  }

  renderPrometheusText(input: {
    readonly inFlightRequests: number;
    readonly oodDrift?: SystemOneOodDriftMetricsSnapshot;
    readonly hotReload?: SystemOneHotReloaderMetricsSnapshot;
  }): string {
    const lines: string[] = [];

    lines.push('# HELP j_decision_http_requests_total Total HTTP requests handled by J-Decision.');
    lines.push('# TYPE j_decision_http_requests_total counter');
    for (const [k, count] of this.requestsTotal.entries()) {
      const [method, route, status] = k.split('|');
      lines.push(
        `j_decision_http_requests_total{method="${escapePromLabel(method ?? '')}",route="${escapePromLabel(route ?? '')}",status="${escapePromLabel(status ?? '')}"} ${count}`,
      );
    }

    lines.push('# HELP j_decision_http_request_duration_seconds HTTP request duration histogram in seconds.');
    lines.push('# TYPE j_decision_http_request_duration_seconds histogram');
    for (const [route, hist] of this.latencyHistograms.entries()) {
      const rLabel = escapePromLabel(route);
      for (let i = 0; i < PROMETHEUS_LATENCY_BUCKETS_SEC.length; i += 1) {
        lines.push(
          `j_decision_http_request_duration_seconds_bucket{route="${rLabel}",le="${PROMETHEUS_LATENCY_BUCKETS_SEC[i]}"} ${hist.counts[i] ?? 0}`,
        );
      }
      lines.push(
        `j_decision_http_request_duration_seconds_bucket{route="${rLabel}",le="+Inf"} ${hist.total}`,
      );
      lines.push(
        `j_decision_http_request_duration_seconds_sum{route="${rLabel}"} ${hist.sumSec.toFixed(6)}`,
      );
      lines.push(
        `j_decision_http_request_duration_seconds_count{route="${rLabel}"} ${hist.total}`,
      );
    }

    lines.push('# HELP j_decision_in_flight_requests Current in-flight /v1/systemone requests.');
    lines.push('# TYPE j_decision_in_flight_requests gauge');
    lines.push(`j_decision_in_flight_requests ${input.inFlightRequests}`);

    lines.push('# HELP j_decision_risk_gate_decisions_total Total RiskGate decisions by action and reason_code.');
    lines.push('# TYPE j_decision_risk_gate_decisions_total counter');
    for (const [k, count] of this.riskGateTotal.entries()) {
      const [action, reasonCode] = k.split('|');
      lines.push(
        `j_decision_risk_gate_decisions_total{action="${escapePromLabel(action ?? '')}",reason_code="${escapePromLabel(reasonCode ?? '')}"} ${count}`,
      );
    }

    lines.push('# HELP j_decision_auth_failures_total Total inbound HTTP 401 authentication failures.');
    lines.push('# TYPE j_decision_auth_failures_total counter');
    lines.push(`j_decision_auth_failures_total ${this.authFailuresTotal}`);

    lines.push('# HELP j_decision_http_503_total Total HTTP 503 service unavailable responses.');
    lines.push('# TYPE j_decision_http_503_total counter');
    lines.push(`j_decision_http_503_total ${this.http503Total}`);

    lines.push('# HELP j_decision_rate_limited_total Total HTTP 429 rate-limited responses.');
    lines.push('# TYPE j_decision_rate_limited_total counter');
    lines.push(`j_decision_rate_limited_total ${this.rateLimitedTotal}`);

    lines.push('# HELP j_decision_missing_token_probs_total Total MissingTokenProbsError failures.');
    lines.push('# TYPE j_decision_missing_token_probs_total counter');
    lines.push(`j_decision_missing_token_probs_total ${this.missingTokenProbsTotal}`);

    if (input.oodDrift !== undefined) {
      lines.push('# HELP j_decision_ood_drift_samples Active rolling window sample count in OodDriftMonitor.');
      lines.push('# TYPE j_decision_ood_drift_samples gauge');
      lines.push(`j_decision_ood_drift_samples ${input.oodDrift.sampleCount}`);
      lines.push('# HELP j_decision_ood_abstention_rate Rolling OOD abstention rate in [0, 1].');
      lines.push('# TYPE j_decision_ood_abstention_rate gauge');
      lines.push(`j_decision_ood_abstention_rate ${input.oodDrift.abstentionRate.toFixed(6)}`);
      lines.push('# HELP j_decision_ood_p95_distance_ratio Rolling OOD P95 distance/tau ratio.');
      lines.push('# TYPE j_decision_ood_p95_distance_ratio gauge');
      lines.push(`j_decision_ood_p95_distance_ratio ${input.oodDrift.p95DistanceRatio.toFixed(6)}`);
      lines.push('# HELP j_decision_ood_drift_status Active OodDriftMonitor status (1=active).');
      lines.push('# TYPE j_decision_ood_drift_status gauge');
      for (const st of ['ok', 'warn', 'critical'] as const) {
        lines.push(`j_decision_ood_drift_status{status="${st}"} ${input.oodDrift.status === st ? 1 : 0}`);
      }
    }

    const rev = input.hotReload?.revision ?? 0;
    const hrErr = input.hotReload?.errorCount ?? 0;
    lines.push('# HELP j_decision_hot_reload_revision Current ArtifactHotReloader revision.');
    lines.push('# TYPE j_decision_hot_reload_revision gauge');
    lines.push(`j_decision_hot_reload_revision ${rev}`);
    lines.push('# HELP j_decision_hot_reload_errors_total Total failed ArtifactHotReloader swap attempts.');
    lines.push('# TYPE j_decision_hot_reload_errors_total counter');
    lines.push(`j_decision_hot_reload_errors_total ${hrErr}`);

    return `${lines.join('\n')}\n`;
  }
}

function sendJson(
  res: http.ServerResponse,
  statusCode: number,
  body: unknown,
  extraHeaders?: Readonly<Record<string, string | number>>,
): void {
  if (res.writableEnded || res.destroyed) {
    return;
  }
  const json = JSON.stringify(body);
  res.writeHead(statusCode, {
    ...(extraHeaders ?? {}),
    'X-Content-Type-Options': 'nosniff',
    'X-Frame-Options': 'DENY',
    'Content-Security-Policy': "default-src 'none'; frame-ancestors 'none'",
    'Referrer-Policy': 'no-referrer',
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(json, 'utf8'),
    'Cache-Control': 'no-store',
  });
  res.end(json);
}

async function readRequestBody(
  req: http.IncomingMessage,
  maxBodyBytes: number,
  signal?: AbortSignal,
): Promise<string> {
  if (signal?.aborted) {
    const err = new Error('Request aborted before reading body.') as Error & { code?: string };
    err.name = 'AbortError';
    err.code = 'ERR_REQUEST_ABORTED';
    throw err;
  }

  const rawContentLength = req.headers['content-length'];
  if (rawContentLength !== undefined) {
    const headerStr = Array.isArray(rawContentLength) ? rawContentLength[0] : rawContentLength;
    const declaredBytes = headerStr !== undefined ? Number(headerStr.trim()) : NaN;
    if (!Number.isFinite(declaredBytes) || declaredBytes < 0 || declaredBytes > maxBodyBytes) {
      req.resume();
      const err = new Error(`Request payload exceeds ${maxBodyBytes} bytes.`) as Error & {
        statusCode?: number;
      };
      err.statusCode = 413;
      return Promise.reject(err);
    }
  }

  return new Promise<string>((resolve, reject) => {
    const chunks: Buffer[] = [];
    let totalBytes = 0;
    let settled = false;

    const cleanup = (): void => {
      req.off('data', onData);
      req.off('end', onEnd);
      req.off('error', onError);
      req.off('close', onClose);
      signal?.removeEventListener('abort', onAbort);
    };

    const failAborted = (): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      req.pause();
      const err = new Error('Request aborted while reading body.') as Error & { code?: string };
      err.name = 'AbortError';
      err.code = 'ERR_REQUEST_ABORTED';
      reject(err);
    };

    const onData = (chunk: Buffer | string): void => {
      if (settled) {
        return;
      }
      const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
      totalBytes += buf.byteLength;
      if (totalBytes > maxBodyBytes) {
        settled = true;
        cleanup();
        req.pause();
        const err = new Error(`Request payload exceeds ${maxBodyBytes} bytes.`) as Error & {
          statusCode?: number;
        };
        err.statusCode = 413;
        reject(err);
        return;
      }
      chunks.push(buf);
    };

    const onEnd = (): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      resolve(Buffer.concat(chunks).toString('utf8'));
    };

    const onError = (err: Error): void => {
      if (settled) {
        return;
      }
      settled = true;
      cleanup();
      reject(err);
    };

    const onClose = (): void => {
      if (!settled && !req.complete) {
        failAborted();
      }
    };

    const onAbort = (): void => {
      failAborted();
    };

    req.on('data', onData);
    req.on('end', onEnd);
    req.on('error', onError);
    req.on('close', onClose);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

function normalizeCotPolicyInput(raw: unknown): CotPolicy | undefined {
  if (raw === undefined) {
    return undefined;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return raw as CotPolicy;
  }
  const obj = raw as Record<string, unknown>;
  const maxThoughtTokens = (obj.maxThoughtTokens ?? obj.max_thought_tokens) as number | undefined;
  const latencyBudgetMs = (obj.latencyBudgetMs ?? obj.latency_budget_ms) as number | undefined;
  const requireConformalAmbiguity = (obj.requireConformalAmbiguity ??
    obj.require_conformal_ambiguity) as boolean | undefined;
  const cotTrigger = (obj.cotTrigger ?? obj.cot_trigger) as CotPolicy['cotTrigger'];
  const cotConfidenceThreshold = (obj.cotConfidenceThreshold ??
    obj.cot_confidence_threshold) as number | undefined;
  const brevityProfile = (obj.brevityProfile ?? obj.brevity_profile) as CotPolicy['brevityProfile'];
  return {
    mode: obj.mode as CotPolicyMode,
    ...(maxThoughtTokens !== undefined ? { maxThoughtTokens } : {}),
    ...(latencyBudgetMs !== undefined ? { latencyBudgetMs } : {}),
    ...(requireConformalAmbiguity !== undefined ? { requireConformalAmbiguity } : {}),
    ...(cotTrigger !== undefined ? { cotTrigger } : {}),
    ...(cotConfidenceThreshold !== undefined ? { cotConfidenceThreshold } : {}),
    ...(brevityProfile !== undefined ? { brevityProfile } : {}),
  };
}

function normalizeContextInput(raw: unknown): DecisionContext {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return raw as DecisionContext;
  }
  const ctx = raw as Record<string, unknown>;
  const {
    feature_source: snakeFeatureSource,
    featureSource: camelFeatureSource,
    ...rest
  } = ctx;
  const featureSource = camelFeatureSource ?? snakeFeatureSource;
  return {
    ...(rest as unknown as Omit<DecisionContext, 'featureSource'>),
    ...(featureSource !== undefined
      ? { featureSource: featureSource as NonNullable<DecisionContext['featureSource']> }
      : {}),
  };
}

function normalizeHighAssuranceInput(
  raw: unknown,
): boolean | HighAssuranceOptions | undefined {
  if (raw === undefined || typeof raw === 'boolean') {
    return raw;
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    return raw as HighAssuranceOptions;
  }
  const obj = raw as Record<string, unknown>;
  const {
    choice_rotations: snakeChoiceRotations,
    choiceRotations: camelChoiceRotations,
    complement_conflict_threshold: snakeComplementThreshold,
    complementConflictThreshold: camelComplementThreshold,
    ...rest
  } = obj;
  const choiceRotations = camelChoiceRotations ?? snakeChoiceRotations;
  const complementConflictThreshold =
    camelComplementThreshold ?? snakeComplementThreshold;
  return {
    ...(rest as unknown as Omit<
      HighAssuranceOptions,
      'choiceRotations' | 'complementConflictThreshold'
    >),
    ...(choiceRotations !== undefined ? { choiceRotations: choiceRotations as number } : {}),
    ...(complementConflictThreshold !== undefined
      ? { complementConflictThreshold: complementConflictThreshold as number }
      : {}),
  };
}

function normalizeSystemOnePayload(raw: unknown): DecisionRequest {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError('ERR_INVALID_REQUEST', 'Request body must be a JSON object.');
  }
  const obj = raw as Record<string, unknown>;
  const cotPolicy = normalizeCotPolicyInput(obj.cotPolicy ?? obj.cot_policy);
  const highAssurance = normalizeHighAssuranceInput(obj.highAssurance ?? obj.high_assurance);
  const conformalAlpha = (obj.conformalAlpha ?? obj.conformal_alpha) as number | undefined;
  const radixBase = (obj.radixBase ?? obj.radix_base) as number | undefined;
  const evaluateComplement = (obj.evaluateComplement ?? obj.evaluate_complement) as
    | boolean
    | undefined;
  const permutationSeed = (obj.permutationSeed ?? obj.permutation_seed) as number | undefined;

  if (obj.context !== undefined) {
    const {
      context: rawContext,
      cotPolicy: _cotPolicyCamel,
      cot_policy: _cotPolicySnake,
      highAssurance: _highAssuranceCamel,
      high_assurance: _highAssuranceSnake,
      conformalAlpha: _conformalAlphaCamel,
      conformal_alpha: _conformalAlphaSnake,
      radixBase: _radixBaseCamel,
      radix_base: _radixBaseSnake,
      evaluateComplement: _evaluateComplementCamel,
      evaluate_complement: _evaluateComplementSnake,
      permutationSeed: _permutationSeedCamel,
      permutation_seed: _permutationSeedSnake,
      ...rest
    } = obj;
    return {
      ...(rest as unknown as Omit<
        DecisionRequest,
        | 'context'
        | 'cotPolicy'
        | 'highAssurance'
        | 'conformalAlpha'
        | 'radixBase'
        | 'evaluateComplement'
        | 'permutationSeed'
      >),
      context: normalizeContextInput(rawContext),
      ...(highAssurance !== undefined ? { highAssurance } : {}),
      ...(cotPolicy !== undefined ? { cotPolicy } : {}),
      ...(conformalAlpha !== undefined ? { conformalAlpha } : {}),
      ...(radixBase !== undefined ? { radixBase } : {}),
      ...(evaluateComplement !== undefined ? { evaluateComplement } : {}),
      ...(permutationSeed !== undefined ? { permutationSeed } : {}),
    };
  }

  // OpenAI-compatible shorthand: { input, domain?, language?, embedding?, feature_source?, questions, ... }
  const inputText = obj.input;
  if (typeof inputText !== 'string' || inputText.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_EMPTY_CONTEXT',
      'POST /v1/systemone requires either "context": { "text": ... } or "input": "<text>".',
    );
  }

  const language = obj.language as LanguageTag | undefined;
  const domain = typeof obj.domain === 'string' ? obj.domain : undefined;
  const metadata = obj.metadata;
  const embedding = obj.embedding as readonly number[] | undefined;
  const featureSource = (obj.featureSource ?? obj.feature_source) as
    | 'native_hidden_state'
    | 'external_embedder'
    | 'signed_ngram_jl_128d'
    | undefined;

  return {
    context: {
      text: inputText,
      ...(domain !== undefined ? { domain } : {}),
      ...(language !== undefined ? { language } : {}),
      ...(metadata !== undefined
        ? { metadata: metadata as NonNullable<DecisionContext['metadata']> }
        : {}),
      ...(embedding !== undefined ? { embedding } : {}),
      ...(featureSource !== undefined ? { featureSource } : {}),
    },
    questions: obj.questions as Readonly<Record<string, QuestionSpec>>,
    ...(highAssurance !== undefined ? { highAssurance } : {}),
    ...(cotPolicy !== undefined ? { cotPolicy } : {}),
    ...(conformalAlpha !== undefined ? { conformalAlpha } : {}),
    ...(radixBase !== undefined ? { radixBase } : {}),
    ...(evaluateComplement !== undefined ? { evaluateComplement } : {}),
    ...(permutationSeed !== undefined ? { permutationSeed } : {}),
  };
}

const FORBIDDEN_SERVER_API_KEY_CONTROL_REGEX = /[\x00-\x1f\x7f]/;
const VALID_API_KEY_ID_REGEX = /^[A-Za-z0-9._-]{1,64}$/;
const FORBIDDEN_KEY_OBJECT_NAMES = new Set(['__proto__', 'constructor', 'prototype']);
const EPHEMERAL_API_KEY_HKDF_SALT: Buffer = crypto.randomBytes(32);
const API_KEY_HKDF_INFO = 'j-decision-api-key-ring-v1';
const API_KEY_FINGERPRINT_HKDF_SALT: Buffer = Buffer.from(
  'j-decision-api-key-actor-fingerprint-salt-v1',
  'utf8',
);
const API_KEY_FINGERPRINT_HKDF_INFO = 'j-decision-api-key-actor-fingerprint-v1';

function deriveApiKeyRingDigest(secret: string): Buffer {
  // RFC 5869 HKDF-SHA256 keyed with a per-process 256-bit random salt:
  // HKDF-Extract computes HMAC-SHA256(salt, IKM) and HKDF-Expand domain-separates
  // the 32-byte digest used for constant-time timingSafeEqual verification.
  return Buffer.from(
    crypto.hkdfSync(
      'sha256',
      Buffer.from(secret, 'utf8'),
      EPHEMERAL_API_KEY_HKDF_SALT,
      API_KEY_HKDF_INFO,
      32,
    ),
  );
}

function deriveApiKeyActorFingerprint(secret: string): string {
  // Deterministic, domain-separated RFC 5869 HKDF-SHA256 4-byte non-secret audit fingerprint
  // so `key:<8hex>` / `key:<kid>:<8hex>` actorId stays identical across restarts and pods.
  return Buffer.from(
    crypto.hkdfSync(
      'sha256',
      Buffer.from(secret, 'utf8'),
      API_KEY_FINGERPRINT_HKDF_SALT,
      API_KEY_FINGERPRINT_HKDF_INFO,
      4,
    ),
  ).toString('hex');
}

interface CompiledApiKeyEntry {
  readonly keyDigest: Buffer;
  readonly actorId: string;
  readonly keyId?: string;
}

function compileApiKeyRing(
  inputs: readonly (string | SystemOneApiKeyInput)[],
  label = 'apiKeys',
  singleKeyMode = false,
): readonly CompiledApiKeyEntry[] {
  if (inputs.length === 0) {
    throw new Error(`${label} must contain at least one API key.`);
  }
  const compiled: CompiledApiKeyEntry[] = [];
  for (let i = 0; i < inputs.length; i += 1) {
    const itemLabel = singleKeyMode && inputs.length === 1 ? label : `${label}[${i}]`;
    const raw = inputs[i];
    let keyId: string | undefined;
    let secretRaw: string;
    if (typeof raw === 'string') {
      secretRaw = raw;
    } else if (typeof raw === 'object' && raw !== null && typeof raw.secret === 'string') {
      secretRaw = raw.secret;
      if (raw.keyId !== undefined) {
        if (typeof raw.keyId !== 'string' || !VALID_API_KEY_ID_REGEX.test(raw.keyId)) {
          throw new Error(`${itemLabel}.keyId is invalid.`);
        }
        keyId = raw.keyId;
      }
    } else {
      throw new Error(`${itemLabel} must be a non-empty string or { keyId?, secret }.`);
    }
    if (secretRaw.trim().length === 0) {
      throw new Error(`${itemLabel} must be non-empty when provided.`);
    }
    if (FORBIDDEN_SERVER_API_KEY_CONTROL_REGEX.test(secretRaw)) {
      throw new Error(`${itemLabel} contains forbidden C0/DEL control bytes.`);
    }
    const trimmedKey = secretRaw.trim();
    if (trimmedKey.length < MIN_SYSTEMONE_API_KEY_LENGTH) {
      throw new Error(
        `${itemLabel} must be at least ${MIN_SYSTEMONE_API_KEY_LENGTH} characters (got ${trimmedKey.length}).`,
      );
    }
    const keyDigest = deriveApiKeyRingDigest(trimmedKey);
    const fingerprint = deriveApiKeyActorFingerprint(trimmedKey);
    const actorId = keyId !== undefined ? `key:${keyId}:${fingerprint}` : `key:${fingerprint}`;
    compiled.push({
      keyDigest,
      actorId,
      ...(keyId !== undefined ? { keyId } : {}),
    });
  }
  return compiled;
}

/**
 * Parses `J_DECISION_API_KEYS` (comma/newline-separated secrets, or JSON array/object mapping `kid -> secret`).
 * Enforces the `>= 32`-character minimum length on every key.
 */
export function parseApiKeysSecretContent(
  rawText: string,
  label = 'J_DECISION_API_KEYS',
): readonly SystemOneApiKeyInput[] {
  const trimmed = rawText.trim();
  if (trimmed.length === 0) {
    throw new Error(`${label} must contain at least one API key.`);
  }
  if (trimmed.startsWith('{') || trimmed.startsWith('[')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch (err) {
      throw new Error(
        `${label} invalid JSON key ring: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
    const out: SystemOneApiKeyInput[] = [];
    if (Array.isArray(parsed)) {
      for (const item of parsed) {
        if (typeof item === 'string') {
          out.push({ secret: item });
        } else if (typeof item === 'object' && item !== null && !Array.isArray(item)) {
          const obj = item as Record<string, unknown>;
          if (typeof obj.secret !== 'string') {
            throw new Error(`${label} JSON array objects must have string "secret".`);
          }
          out.push({
            ...(typeof obj.keyId === 'string' ? { keyId: obj.keyId } : {}),
            secret: obj.secret,
          });
        } else {
          throw new Error(`${label} JSON array entries must be strings or { keyId?, secret }.`);
        }
      }
    } else if (typeof parsed === 'object' && parsed !== null) {
      const obj = parsed as Record<string, unknown>;
      for (const kId of Object.getOwnPropertyNames(obj)) {
        if (FORBIDDEN_KEY_OBJECT_NAMES.has(kId)) {
          throw new Error(`${label} contains forbidden key "${kId}".`);
        }
        const val = obj[kId];
        if (typeof val !== 'string') {
          throw new Error(`${label}["${kId}"] must be a string secret.`);
        }
        out.push({ keyId: kId, secret: val });
      }
    } else {
      throw new Error(`${label} JSON must be an array or object.`);
    }
    compileApiKeyRing(out, label);
    return out;
  }

  const lines = trimmed
    .split(/[\r\n,]+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !s.startsWith('#'));
  const out: SystemOneApiKeyInput[] = lines.map((secret) => ({ secret }));
  compileApiKeyRing(out, label);
  return out;
}

/**
 * Loads inbound Bearer API keys from a mounted Secret file using `O_NOFOLLOW` and strict
 * `0600` / `0640` (zero group-write and zero world permissions) validation.
 */
export async function loadApiKeysFromFile(
  filePath: string,
  options?: { readonly allowFsgroupDir?: boolean },
): Promise<readonly SystemOneApiKeyInput[]> {
  const fh = await fs.open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new Error(`Refusing API keys file "${filePath}": expected a regular file.`);
    }
    if (st.size > 256 * 1024) {
      throw new Error(`Refusing API keys file "${filePath}": exceeds 256 KiB limit.`);
    }
    if (typeof process.getuid === 'function' && st.uid !== process.getuid()) {
      const allowedGroup =
        options?.allowFsgroupDir === true &&
        ((typeof process.getgid === 'function' && process.getgid() === st.gid) ||
          (typeof process.getgroups === 'function' && process.getgroups().includes(st.gid)));
      if (!allowedGroup) {
        throw new Error(
          `Refusing API keys file "${filePath}": owned by uid ${st.uid}, expected ${process.getuid()}.`,
        );
      }
    }
    // Enforce 0600 / 0640: zero world bits (0o007) and zero group-write/exec bits (0o030)
    if ((st.mode & 0o037) !== 0) {
      throw new Error(
        `Refusing API keys file "${filePath}": overly permissive mode ${(st.mode & 0o777).toString(8)} (expected 0600 or 0640).`,
      );
    }
    const raw = await fh.readFile('utf8');
    return parseApiKeysSecretContent(raw, filePath);
  } finally {
    await fh.close();
  }
}

function isAsciiBearerWhitespace(code: number): boolean {
  return code === 0x20 || code === 0x09;
}

function extractBearerTokenLinear(authHeader: string): string | undefined {
  if (authHeader.length <= 6) {
    return undefined;
  }
  if (
    (authHeader.charCodeAt(0) | 0x20) !== 0x62 || // b
    (authHeader.charCodeAt(1) | 0x20) !== 0x65 || // e
    (authHeader.charCodeAt(2) | 0x20) !== 0x61 || // a
    (authHeader.charCodeAt(3) | 0x20) !== 0x72 || // r
    (authHeader.charCodeAt(4) | 0x20) !== 0x65 || // e
    (authHeader.charCodeAt(5) | 0x20) !== 0x72    // r
  ) {
    return undefined;
  }
  let start = 6;
  while (start < authHeader.length && isAsciiBearerWhitespace(authHeader.charCodeAt(start))) {
    start += 1;
  }
  if (start === 6 || start >= authHeader.length) {
    return undefined;
  }
  let end = authHeader.length;
  while (end > start && isAsciiBearerWhitespace(authHeader.charCodeAt(end - 1))) {
    end -= 1;
  }
  if (end <= start) {
    return undefined;
  }
  for (let i = start; i < end; i += 1) {
    const code = authHeader.charCodeAt(i);
    if (code === 0x0a || code === 0x0d || code === 0x2028 || code === 0x2029) {
      return undefined;
    }
  }
  return authHeader.slice(start, end);
}

export function extractInboundApiKey(req: http.IncomingMessage): string | undefined {
  const authHeader = req.headers.authorization;
  if (typeof authHeader === 'string' && authHeader.length > 0) {
    return extractBearerTokenLinear(authHeader);
  }
  const xApiKey = req.headers['x-api-key'];
  if (typeof xApiKey === 'string' && xApiKey.length > 0) {
    const trimmed = xApiKey.trim();
    return trimmed.length > 0 ? trimmed : undefined;
  }
  return undefined;
}

/**
 * Constant-time full-set Bearer key verification (never early-returns on match,
 * preventing timing side-channels across active key ring positions).
 */
function verifyInboundApiKeyRing(
  req: http.IncomingMessage,
  ring: readonly CompiledApiKeyEntry[],
): CompiledApiKeyEntry | undefined {
  if (ring.length === 0) {
    return undefined;
  }
  const candidate = extractInboundApiKey(req);
  if (typeof candidate !== 'string' || candidate.length === 0) {
    return undefined;
  }
  const candidateDigest = deriveApiKeyRingDigest(candidate);
  let matched: CompiledApiKeyEntry | undefined;
  for (let i = 0; i < ring.length; i += 1) {
    const entry = ring[i]!;
    const eq = crypto.timingSafeEqual(candidateDigest, entry.keyDigest);
    if (eq) {
      matched = entry;
    }
  }
  return matched;
}

interface TokenBucketState {
  tokens: number;
  lastRefillMs: number;
}

function extractRateLimitClientIp(
  req: http.IncomingMessage,
  trustProxyHops: number,
): string {
  const socketIp = req.socket?.remoteAddress ?? 'local';
  if (trustProxyHops <= 0) {
    return socketIp;
  }
  const rawXff = req.headers['x-forwarded-for'];
  const headerStr = Array.isArray(rawXff) ? rawXff.join(',') : rawXff;
  if (typeof headerStr !== 'string' || headerStr.trim().length === 0) {
    return socketIp;
  }
  const hops = headerStr
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0);
  if (hops.length < trustProxyHops) {
    // Fewer forwarded hops than configured trusted proxies indicates direct/unproxied or forged XFF; fall back to socket peer.
    return socketIp;
  }
  const candidate = hops[hops.length - trustProxyHops];
  if (candidate === undefined || candidate.length === 0) {
    return socketIp;
  }
  return candidate.length > 64 ? candidate.slice(0, 64) : candidate;
}

class BoundedLruRateLimiter {
  private readonly rps: number;
  private readonly burst: number;
  private readonly maxBuckets: number;
  private readonly trustProxyHops: number;
  private readonly buckets = new Map<string, TokenBucketState>();

  constructor(options: SystemOneRateLimitOptions) {
    if (!Number.isFinite(options.requestsPerSecond) || options.requestsPerSecond <= 0) {
      throw new Error(
        `Invalid rateLimit.requestsPerSecond "${String(options.requestsPerSecond)}"; expected finite number > 0.`,
      );
    }
    const burst = options.burst ?? Math.max(1, Math.ceil(options.requestsPerSecond * 2));
    if (!Number.isFinite(burst) || burst < 1) {
      throw new Error(`Invalid rateLimit.burst "${String(burst)}"; expected finite number >= 1.`);
    }
    const maxBuckets = options.maxBuckets ?? MAX_RATE_LIMIT_BUCKETS;
    if (!Number.isInteger(maxBuckets) || maxBuckets < 1 || maxBuckets > MAX_RATE_LIMIT_BUCKETS) {
      throw new Error(
        `Invalid rateLimit.maxBuckets "${String(maxBuckets)}"; expected integer in [1, ${MAX_RATE_LIMIT_BUCKETS}].`,
      );
    }
    const trustProxyHops = options.trustProxyHops ?? 0;
    if (!Number.isInteger(trustProxyHops) || trustProxyHops < 0 || trustProxyHops > 10) {
      throw new Error(
        `Invalid rateLimit.trustProxyHops "${String(trustProxyHops)}"; expected integer in [0, 10].`,
      );
    }
    this.rps = options.requestsPerSecond;
    this.burst = burst;
    this.maxBuckets = maxBuckets;
    this.trustProxyHops = trustProxyHops;
  }

  consume(req: http.IncomingMessage): { readonly allowed: boolean; readonly retryAfterSec: number } {
    const now = Date.now();
    const key = extractRateLimitClientIp(req, this.trustProxyHops);
    const existing = this.buckets.get(key);
    let bucket: TokenBucketState;
    if (existing !== undefined) {
      // Refresh MRU position
      this.buckets.delete(key);
      const elapsedSec = Math.max(0, (now - existing.lastRefillMs) / 1000);
      existing.tokens = Math.min(this.burst, existing.tokens + elapsedSec * this.rps);
      existing.lastRefillMs = now;
      bucket = existing;
    } else {
      if (this.buckets.size >= this.maxBuckets) {
        const oldestKey = this.buckets.keys().next().value;
        if (oldestKey !== undefined) {
          this.buckets.delete(oldestKey);
        }
      }
      bucket = { tokens: this.burst, lastRefillMs: now };
    }
    this.buckets.set(key, bucket);

    if (bucket.tokens >= 1) {
      bucket.tokens -= 1;
      return { allowed: true, retryAfterSec: 0 };
    }
    const deficit = 1 - bucket.tokens;
    const retryAfterSec = Math.max(1, Math.ceil(deficit / this.rps));
    return { allowed: false, retryAfterSec };
  }

  size(): number {
    return this.buckets.size;
  }
}

/**
 * Local OpenAI-compatible `POST /v1/systemone` HTTP/UDS control-plane server
 * (`GET /health`, `GET /v1/models`, `POST /v1/systemone`), fail-closed on WAN hosts
 * via `validateLocalHost` (`0.0 B` WAN egress, Saudi PDPL Article 29 compliant).
 */
export function createSystemOneServer(options: SystemOneServerOptions): SystemOneHttpServer {
  const maxBodyBytes = options.maxBodyBytes ?? 1_048_576;
  if (!Number.isInteger(maxBodyBytes) || maxBodyBytes < 1024) {
    throw new Error(`Invalid maxBodyBytes "${String(maxBodyBytes)}"; expected integer >= 1024.`);
  }
  const maxConcurrentRequests = options.maxConcurrentRequests ?? 32;
  if (!Number.isInteger(maxConcurrentRequests) || maxConcurrentRequests < 1) {
    throw new Error(
      `Invalid maxConcurrentRequests "${String(maxConcurrentRequests)}"; expected integer >= 1.`,
    );
  }
  const maxConnections = options.maxConnections ?? 128;
  if (!Number.isInteger(maxConnections) || maxConnections < 1) {
    throw new Error(
      `Invalid maxConnections "${String(maxConnections)}"; expected integer >= 1.`,
    );
  }
  const maxQuestions = options.maxQuestions ?? DEFAULT_SERVER_MAX_QUESTIONS;
  if (!Number.isInteger(maxQuestions) || maxQuestions < 1) {
    throw new Error(
      `Invalid maxQuestions "${String(maxQuestions)}"; expected integer >= 1.`,
    );
  }
  const maxHighAssuranceRotations =
    options.maxHighAssuranceRotations ?? DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS;
  if (
    !Number.isInteger(maxHighAssuranceRotations) ||
    maxHighAssuranceRotations < 1 ||
    maxHighAssuranceRotations > DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS
  ) {
    throw new Error(
      `Invalid maxHighAssuranceRotations "${String(maxHighAssuranceRotations)}"; expected integer in [1, ${DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS}].`,
    );
  }
  const minRadixBase = options.minRadixBase ?? DEFAULT_SERVER_MIN_RADIX_BASE;
  if (!Number.isInteger(minRadixBase) || minRadixBase < 2 || minRadixBase > 62) {
    throw new Error(
      `Invalid minRadixBase "${String(minRadixBase)}"; expected integer in [2, 62].`,
    );
  }
  const maxPass2Buckets = options.maxPass2Buckets ?? DEFAULT_SERVER_MAX_PASS2_BUCKETS;
  if (!Number.isInteger(maxPass2Buckets) || maxPass2Buckets < 1 || maxPass2Buckets > 62) {
    throw new Error(
      `Invalid maxPass2Buckets "${String(maxPass2Buckets)}"; expected integer in [1, 62].`,
    );
  }
  const maxLlmSubCallsPerRequest =
    options.maxLlmSubCallsPerRequest ?? DEFAULT_SERVER_MAX_LLM_SUBCALLS;
  if (!Number.isInteger(maxLlmSubCallsPerRequest) || maxLlmSubCallsPerRequest < 1) {
    throw new Error(
      `Invalid maxLlmSubCallsPerRequest "${String(maxLlmSubCallsPerRequest)}"; expected integer >= 1.`,
    );
  }
  const maxBatchItems = options.maxBatchItems ?? DEFAULT_MAX_BATCH_ITEMS;
  if (!Number.isInteger(maxBatchItems) || maxBatchItems < 1 || maxBatchItems > 256) {
    throw new Error(
      `Invalid maxBatchItems "${String(maxBatchItems)}"; expected integer in [1, 256].`,
    );
  }
const SAFE_REQUEST_ID_REGEX = /^[\x21-\x7e]{1,128}$/;

function resolveRequestId(req: http.IncomingMessage): string {
  const raw = req.headers['x-request-id'];
  if (typeof raw === 'string') {
    const trimmed = raw.trim();
    if (SAFE_REQUEST_ID_REGEX.test(trimmed)) {
      return trimmed;
    }
  }
  return crypto.randomUUID();
}

function sleepMs(ms: number): Promise<void> {
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise<void>((resolve) => {
    const t = setTimeout(resolve, ms);
    t.unref?.();
  });
}

  let activeApiKeys: readonly CompiledApiKeyEntry[] = [];
  if (options.apiKey !== undefined && options.apiKeys !== undefined) {
    throw new Error('Specify either SystemOneServerOptions.apiKey or apiKeys, not both.');
  }
  if (options.apiKey !== undefined) {
    activeApiKeys = compileApiKeyRing([options.apiKey], 'SystemOneServerOptions.apiKey', true);
  } else if (options.apiKeys !== undefined) {
    activeApiKeys = compileApiKeyRing(options.apiKeys, 'SystemOneServerOptions.apiKeys');
  }

  const rateLimiter =
    options.rateLimit !== undefined ? new BoundedLruRateLimiter(options.rateLimit) : undefined;
  const auditFailClosed = options.auditFailClosed === true;
  const allowFsgroupDir = options.allowFsgroupDir === true;

  const useUds = options.socketPath !== undefined && options.socketPath.trim().length > 0;
  const cleanSocketPath = useUds ? options.socketPath!.trim() : undefined;
  const hostInput = options.host ?? '127.0.0.1';
  const portInput = options.port ?? 4460;
  const headersTimeoutMs = options.headersTimeoutMs ?? 15_000;
  const requestTimeoutMs = options.requestTimeoutMs ?? 120_000;
  const keepAliveTimeoutMs = options.keepAliveTimeoutMs ?? 30_000;
  const shutdownPrestopMs = options.shutdownPrestopMs ?? DEFAULT_SHUTDOWN_PRESTOP_MS;
  if (!Number.isInteger(shutdownPrestopMs) || shutdownPrestopMs < 0) {
    throw new Error(
      `Invalid shutdownPrestopMs "${String(shutdownPrestopMs)}"; expected integer >= 0.`,
    );
  }
  const shutdownDrainMs = options.shutdownDrainMs ?? DEFAULT_SHUTDOWN_DRAIN_MS;
  if (!Number.isInteger(shutdownDrainMs) || shutdownDrainMs < 0) {
    throw new Error(
      `Invalid shutdownDrainMs "${String(shutdownDrainMs)}"; expected integer >= 0.`,
    );
  }

  const tlsConfig = options.tls;
  if (tlsConfig !== undefined) {
    if (useUds) {
      throw new Error('Cannot combine SystemOneServerOptions.tls with UDS socketPath.');
    }
    if (
      (typeof tlsConfig.cert !== 'string' && !Buffer.isBuffer(tlsConfig.cert)) ||
      tlsConfig.cert.length === 0
    ) {
      throw new Error('SystemOneServerOptions.tls.cert must be a non-empty PEM string or Buffer.');
    }
    if (
      (typeof tlsConfig.key !== 'string' && !Buffer.isBuffer(tlsConfig.key)) ||
      tlsConfig.key.length === 0
    ) {
      throw new Error('SystemOneServerOptions.tls.key must be a non-empty PEM string or Buffer.');
    }
    if (tlsConfig.minVersion !== undefined && tlsConfig.minVersion !== 'TLSv1.3') {
      throw new Error(
        `Invalid SystemOneServerOptions.tls.minVersion "${String(tlsConfig.minVersion)}"; TLSv1.3 is the strict floor.`,
      );
    }
    if (tlsConfig.requireClientCert === true && tlsConfig.ca === undefined) {
      throw new Error(
        'SystemOneServerOptions.tls.requireClientCert requires tls.ca (client CA PEM).',
      );
    }
  }
  let mtlsRequired =
    tlsConfig !== undefined && (tlsConfig.requireClientCert ?? tlsConfig.ca !== undefined);

  const allowBindAll =
    (options.allowLanLoopbackOverride ?? false) || (options.allowContainerBind ?? false);
  let validatedHost: string | undefined;
  if (!useUds) {
    validatedHost = validateBindHost(hostInput, allowBindAll).bareHost;
    if (!Number.isInteger(portInput) || portInput < 0 || portInput > 65535) {
      throw new Error(`Invalid port "${String(portInput)}"; expected integer in [0, 65535].`);
    }
  } else if (cleanSocketPath!.includes('\0') || Buffer.byteLength(cleanSocketPath!, 'utf8') > 107) {
    throw new Error(`Invalid UDS socketPath "${cleanSocketPath!}".`);
  }

  let validatedOpsHost: string | undefined;
  let validatedOpsPort: number | undefined;
  if (options.opsListen !== undefined) {
    const opsHostInput = options.opsListen.host ?? '127.0.0.1';
    validatedOpsHost = validateBindHost(opsHostInput, allowBindAll).bareHost;
    if (
      !Number.isInteger(options.opsListen.port) ||
      options.opsListen.port < 0 ||
      options.opsListen.port > 65535
    ) {
      throw new Error(
        `Invalid opsListen.port "${String(options.opsListen.port)}"; expected integer in [0, 65535].`,
      );
    }
    validatedOpsPort = options.opsListen.port;
  }

  const getEngine = (): DecisionEngine =>
    typeof options.engine === 'function' ? options.engine() : options.engine;
  const modelId = options.modelId ?? 'j-decision-local';
  const cotMode: CotPolicyMode = options.cotMode ?? 'off';

  let activeAddress: SystemOneServerAddress | undefined;
  let server: http.Server | https.Server | undefined;
  let opsServer: http.Server | undefined;
  let closing = false;
  let rejectNewRequests = false;
  let closePromise: Promise<void> | undefined;
  let inFlightRequests = 0;
  const drainWaiters: Array<() => void> = [];
  const metrics = new SystemOneMetricsCollector();

  const extractMtlsActorId = (tlsSocket: tls.TLSSocket): string => {
    const peer = tlsSocket.getPeerCertificate();
    const rawCn = typeof peer?.subject?.CN === 'string' ? peer.subject.CN.trim() : '';
    const safeCn = rawCn.replace(/[^A-Za-z0-9._:@-]/g, '').slice(0, 48);
    const fpHex =
      typeof peer?.fingerprint256 === 'string'
        ? peer.fingerprint256.replace(/:/g, '').toLowerCase().slice(0, 8)
        : '';
    if (safeCn.length > 0 && fpHex.length > 0) {
      return `mtls:${safeCn}:${fpHex}`;
    }
    if (fpHex.length > 0) {
      return `mtls:${fpHex}`;
    }
    return 'mtls:verified';
  };

  const notifyDrainWaiters = (): void => {
    if (inFlightRequests === 0 && drainWaiters.length > 0) {
      const copy = drainWaiters.splice(0, drainWaiters.length);
      for (const resolve of copy) {
        resolve();
      }
    }
  };

  const handleRequestInner = async (
    req: http.IncomingMessage,
    res: http.ServerResponse,
    traceCtx: { readonly traceparent: string; readonly tracestate?: string },
    isOpsListener: boolean,
  ): Promise<void> => {
    const reqStartMs = Date.now();
    const requestId = resolveRequestId(req);
    const method = req.method ?? 'GET';
    const rawUrl = req.url ?? '/';
    const reqPath = rawUrl.split('?')[0] ?? '/';
    const wantsArabic = wantsArabicErrorMessage(req);

    const traceHeaders: Record<string, string> = {
      traceparent: traceCtx.traceparent,
      ...(traceCtx.tracestate !== undefined ? { tracestate: traceCtx.tracestate } : {}),
    };

    const localizeErrorPayload = (statusCode: number, body: unknown): unknown => {
      if (!wantsArabic || typeof body !== 'object' || body === null || Array.isArray(body)) {
        return body;
      }
      const rec = body as Record<string, unknown>;
      const errObj = rec.error;
      if (typeof errObj !== 'object' || errObj === null || Array.isArray(errObj)) {
        return body;
      }
      const errRec = errObj as Record<string, unknown>;
      if (typeof errRec.code !== 'string' || typeof errRec.messageAr === 'string') {
        return body;
      }
      return {
        ...rec,
        error: {
          ...errRec,
          messageAr: translateErrorCodeToArabic(errRec.code, statusCode),
        },
      };
    };

    const reply = (
      statusCode: number,
      body: unknown,
      extraHeaders?: Readonly<Record<string, string | number>>,
      errorCode?: string,
    ): void => {
      const latencyMs = Math.max(0, Date.now() - reqStartMs);
      sendJson(res, statusCode, localizeErrorPayload(statusCode, body), {
        ...traceHeaders,
        ...(extraHeaders ?? {}),
        'X-Request-Id': requestId,
      });
      metrics.recordRequest(method, reqPath, statusCode, latencyMs);
      options.onRequestComplete?.({
        requestId,
        traceparent: traceCtx.traceparent,
        method,
        path: reqPath,
        statusCode,
        latencyMs,
        ...(errorCode !== undefined ? { errorCode } : {}),
      });
    };

    const isUnixSocket =
      typeof req.socket?.remoteAddress !== 'string' || req.socket.remoteAddress.length === 0;
    if (!isUnixSocket && !isAllowedInboundHostHeader(req.headers.host)) {
      reply(
        403,
        {
          error: {
            code: 'ERR_DNS_REBINDING_HOST_FORBIDDEN',
            message: 'Forbidden Host header (DNS rebinding protection).',
          },
        },
        undefined,
        'ERR_DNS_REBINDING_HOST_FORBIDDEN',
      );
      return;
    }

    const enforceInboundAuth = (routeScopeLabel: string): string | null => {
      let actorId = '';
      if (mtlsRequired) {
        const tlsSocket = req.socket as tls.TLSSocket;
        if (tlsSocket.authorized !== true) {
          const peerCert =
            typeof tlsSocket.getPeerCertificate === 'function'
              ? tlsSocket.getPeerCertificate()
              : undefined;
          const hasPresentedCert =
            peerCert !== undefined &&
            typeof peerCert === 'object' &&
            Object.keys(peerCert).length > 0;
          const remoteAddress = req.socket?.remoteAddress;
          options.onAuthFailure?.({
            requestId,
            method,
            path: reqPath,
            ...(remoteAddress !== undefined ? { remoteAddress } : {}),
          });
          const statusCode = hasPresentedCert ? 403 : 401;
          const errCode = hasPresentedCert
            ? 'ERR_MTLS_CLIENT_CERT_INVALID'
            : 'ERR_MTLS_CLIENT_CERT_REQUIRED';
          const reason =
            tlsSocket.authorizationError !== undefined && tlsSocket.authorizationError !== null
              ? String(tlsSocket.authorizationError)
              : 'client certificate not presented';
          reply(
            statusCode,
            {
              error: {
                code: errCode,
                message: hasPresentedCert
                  ? `mTLS client certificate rejected (${reason}).`
                  : `mTLS client certificate required on ${routeScopeLabel}.`,
              },
            },
            undefined,
            errCode,
          );
          return null;
        }
        actorId = extractMtlsActorId(tlsSocket);
      }

      if (activeApiKeys.length > 0) {
        const matchedKey = verifyInboundApiKeyRing(req, activeApiKeys);
        if (matchedKey === undefined) {
          const remoteAddress = req.socket?.remoteAddress;
          options.onAuthFailure?.({
            requestId,
            method,
            path: reqPath,
            ...(remoteAddress !== undefined ? { remoteAddress } : {}),
          });
          reply(
            401,
            {
              error: {
                code: 'ERR_UNAUTHORIZED',
                message: 'Missing or invalid API key.',
              },
            },
            { 'WWW-Authenticate': 'Bearer' },
            'ERR_UNAUTHORIZED',
          );
          return null;
        }
        actorId = actorId.length > 0 ? `${actorId}+${matchedKey.actorId}` : matchedKey.actorId;
      }

      return actorId;
    };

    if (method === 'GET' && reqPath === '/metrics') {
      if (!isOpsListener && enforceInboundAuth('main-listener /metrics') === null) {
        return;
      }
      if (!res.writableEnded && !res.destroyed) {
        const body = metrics.renderPrometheusText({
          inFlightRequests,
          ...(options.getOodDriftSnapshot !== undefined
            ? { oodDrift: options.getOodDriftSnapshot() }
            : {}),
          ...(options.getHotReloaderStats !== undefined
            ? { hotReload: options.getHotReloaderStats() }
            : {}),
        });
        res.writeHead(200, {
          ...traceHeaders,
          'X-Request-Id': requestId,
          'X-Content-Type-Options': 'nosniff',
          'Cache-Control': 'no-store',
          'Content-Type': 'text/plain; version=0.0.4; charset=utf-8',
          'Content-Length': Buffer.byteLength(body, 'utf8'),
        });
        res.end(body);
        const latencyMs = Math.max(0, Date.now() - reqStartMs);
        metrics.recordRequest(method, reqPath, 200, latencyMs);
        options.onRequestComplete?.({
          requestId,
          traceparent: traceCtx.traceparent,
          method,
          path: reqPath,
          statusCode: 200,
          latencyMs,
        });
      }
      return;
    }

    if (method === 'GET' && reqPath === '/health') {
      const mtlsEnforcedHere = mtlsRequired && !isOpsListener;
      const authRequired = activeApiKeys.length > 0 || mtlsEnforcedHere;
      const mtlsAuthed =
        !mtlsEnforcedHere || (req.socket as tls.TLSSocket).authorized === true;
      const apiKeyAuthed =
        activeApiKeys.length === 0 || verifyInboundApiKeyRing(req, activeApiKeys) !== undefined;
      const healthAuthed = !authRequired || (mtlsAuthed && apiKeyAuthed);
      if (authRequired && !healthAuthed) {
        reply(200, {
          status: 'ok',
          service: 'j-decision-systemone',
          authRequired: true,
        });
        return;
      }
      reply(200, {
        status: 'ok',
        service: 'j-decision-systemone',
        modelId,
        cotMode,
        outputTokens: 0,
        wanEgressBytes: 0,
        ...(authRequired ? { authRequired: true } : {}),
      });
      return;
    }

    if (method === 'GET' && reqPath === '/ready') {
      const meta = options.getArtifactMetadata?.();
      const defaultCalibrated = meta?.calibrated ?? options.calibrated ?? false;
      const defaultRevision = meta?.artifactRevision ?? options.getHotReloaderStats?.().revision ?? 0;
      const defaultDigests = meta?.artifactSha256s ?? {};

      if (closing || server === undefined || activeAddress === undefined) {
        reply(
          503,
          {
            status: closing ? 'draining' : 'not_ready',
            ready: false,
            calibrated: defaultCalibrated,
            artifactRevision: defaultRevision,
            artifactSha256s: defaultDigests,
            service: 'j-decision-systemone',
            modelId,
            cotMode,
            reason: closing ? 'Server draining for shutdown.' : 'Server not listening.',
            wanEgressBytes: 0,
          },
          { 'Retry-After': '1' },
          closing ? 'ERR_SERVER_DRAINING' : 'ERR_NOT_READY',
        );
        return;
      }
      let probeDetail: SystemOneReadyProbeResult | undefined;
      if (options.checkReady !== undefined) {
        try {
          const rawProbe = await options.checkReady();
          probeDetail =
            typeof rawProbe === 'boolean' ? { ready: rawProbe } : rawProbe;
          if (!probeDetail.ready) {
            reply(
              503,
              {
                status: 'not_ready',
                ready: false,
                calibrated: probeDetail.calibrated ?? defaultCalibrated,
                artifactRevision: probeDetail.artifactRevision ?? defaultRevision,
                artifactSha256s: probeDetail.artifactSha256s ?? defaultDigests,
                ...(probeDetail.checks !== undefined ? { checks: probeDetail.checks } : {}),
                service: 'j-decision-systemone',
                modelId,
                cotMode,
                reason: probeDetail.reason ?? 'Readiness probe reported not ready.',
                wanEgressBytes: 0,
              },
              { 'Retry-After': '1' },
              'ERR_UPSTREAM_NOT_READY',
            );
            return;
          }
        } catch (err) {
          options.onError?.(err, { requestId, method, path: reqPath });
          reply(
            503,
            {
              status: 'not_ready',
              ready: false,
              calibrated: defaultCalibrated,
              artifactRevision: defaultRevision,
              artifactSha256s: defaultDigests,
              service: 'j-decision-systemone',
              modelId,
              cotMode,
              reason: 'Readiness probe failed; service unavailable.',
              wanEgressBytes: 0,
            },
            { 'Retry-After': '1' },
            'ERR_READY_PROBE_FAILED',
          );
          return;
        }
      }
      reply(200, {
        status: 'ready',
        ready: true,
        calibrated: probeDetail?.calibrated ?? defaultCalibrated,
        artifactRevision: probeDetail?.artifactRevision ?? defaultRevision,
        artifactSha256s: probeDetail?.artifactSha256s ?? defaultDigests,
        ...(probeDetail?.checks !== undefined ? { checks: probeDetail.checks } : {}),
        service: 'j-decision-systemone',
        modelId,
        cotMode,
        outputTokens: 0,
        wanEgressBytes: 0,
      });
      return;
    }

    if (isOpsListener) {
      // Dedicated kubelet/ops listener serves ONLY /health, /ready, and /metrics.
      reply(
        404,
        {
          error: {
            code: 'ERR_NOT_FOUND',
            message: `Route "${method} ${reqPath}" is not exposed on the ops listener.`,
          },
        },
        undefined,
        'ERR_NOT_FOUND',
      );
      return;
    }

    const isV1ApiRoute =
      reqPath === '/v1/models' ||
      reqPath === '/v1/systemone' ||
      reqPath === '/v1/systemone/batch';

    if (rateLimiter !== undefined && isV1ApiRoute) {
      const rl = rateLimiter.consume(req);
      if (!rl.allowed) {
        reply(
          429,
          {
            error: {
              code: 'ERR_RATE_LIMITED',
              message: 'Rate limit exceeded; retry shortly.',
            },
          },
          { 'Retry-After': String(rl.retryAfterSec) },
          'ERR_RATE_LIMITED',
        );
        return;
      }
    }

    let requestActorId: string | undefined;
    if (isV1ApiRoute && (mtlsRequired || activeApiKeys.length > 0)) {
      const authenticatedActorId = enforceInboundAuth('/v1/* routes');
      if (authenticatedActorId === null) {
        return;
      }
      if (authenticatedActorId.length > 0) {
        requestActorId = authenticatedActorId;
      }
    }

    if (method === 'GET' && reqPath === '/v1/models') {
      reply(200, {
        object: 'list',
        data: [
          {
            id: modelId,
            object: 'model',
            owned_by: 'j-tech',
          },
        ],
      });
      return;
    }

    if (reqPath !== '/v1/systemone' && reqPath !== '/v1/systemone/batch') {
      reply(
        404,
        {
          error: {
            code: 'ERR_NOT_FOUND',
            message: `Route "${method} ${reqPath}" not found.`,
          },
        },
        undefined,
        'ERR_NOT_FOUND',
      );
      return;
    }

    const isBatchRoute = reqPath === '/v1/systemone/batch';
    if (method !== 'POST') {
      reply(
        405,
        {
          error: {
            code: 'ERR_METHOD_NOT_ALLOWED',
            message: `Method "${method}" not allowed on ${reqPath}; expected POST.`,
          },
        },
        { Allow: 'POST' },
        'ERR_METHOD_NOT_ALLOWED',
      );
      return;
    }

    if (rejectNewRequests) {
      reply(
        503,
        {
          error: {
            code: 'ERR_SERVER_DRAINING',
            message: 'Server is draining for graceful shutdown; retry on another replica.',
          },
        },
        { 'Retry-After': '1', Connection: 'close' },
        'ERR_SERVER_DRAINING',
      );
      return;
    }

    if (inFlightRequests >= maxConcurrentRequests) {
      reply(
        503,
        {
          error: {
            code: 'ERR_SERVER_OVERLOADED',
            message: `Server concurrency ceiling (${maxConcurrentRequests}) reached; retry shortly.`,
          },
        },
        { 'Retry-After': '1' },
        'ERR_SERVER_OVERLOADED',
      );
      return;
    }

    inFlightRequests += 1;
    const abortController = new AbortController();
    let requestTimedOut = false;
    let triggerRequestTimeout: (() => void) | undefined;
    const requestTimeoutPromise = new Promise<never>((_resolve, reject) => {
      triggerRequestTimeout = () => {
        const timeoutErr = new Error(
          `Request exceeded server requestTimeoutMs wall-clock deadline (${requestTimeoutMs} ms).`,
        ) as Error & { code: string; statusCode: number };
        timeoutErr.code = 'ERR_REQUEST_TIMEOUT';
        timeoutErr.statusCode = 504;
        reject(timeoutErr);
      };
    });
    // Prevent unhandled rejection when request settles normally before deadline
    requestTimeoutPromise.catch(() => {});
    const requestDeadlineTimer =
      requestTimeoutMs > 0
        ? setTimeout(() => {
            requestTimedOut = true;
            abortController.abort(new Error('ERR_REQUEST_TIMEOUT'));
            triggerRequestTimeout?.();
          }, requestTimeoutMs)
        : undefined;
    requestDeadlineTimer?.unref?.();

    const onReqClose = (): void => {
      if (!req.complete) {
        abortController.abort();
      }
    };
    const onResClose = (): void => {
      if (!res.writableEnded) {
        abortController.abort();
      }
    };
    req.on('close', onReqClose);
    res.on('close', onResClose);

    const validateAndEstimateOne = (
      rawItem: unknown,
    ): { readonly decisionRequest: DecisionRequest; readonly estimatedSubCalls: number } => {
      const decisionRequest = normalizeSystemOnePayload(rawItem);
      const validatedForDos = validateDecisionRequest(decisionRequest, {
        maxQuestions,
        maxHighAssuranceRotations,
        minRadixBase,
        maxPass2Buckets,
      });
      const reqHa = validateHighAssuranceOptions(validatedForDos.highAssurance, {
        maxRotations: maxHighAssuranceRotations,
      });
      const effectiveServerCotMode = validatedForDos.cotPolicy?.mode ?? cotMode;
      const estimatedSubCalls = estimateWorstCaseLlmSubCalls({
        questions: validatedForDos.questions,
        ...(validatedForDos.radixBase !== undefined ? { radixBase: validatedForDos.radixBase } : {}),
        highAssurance: reqHa,
        ...(validatedForDos.evaluateComplement !== undefined
          ? { evaluateComplement: validatedForDos.evaluateComplement }
          : {}),
        cotMode: effectiveServerCotMode,
      });
      if (estimatedSubCalls > maxLlmSubCallsPerRequest) {
        throw new DecisionValidationError(
          'ERR_INVALID_REQUEST',
          `Request worst-case LLM sub-calls (${estimatedSubCalls}) exceed server maxLlmSubCallsPerRequest ceiling (${maxLlmSubCallsPerRequest}).`,
          {
            estimatedLlmSubCalls: estimatedSubCalls,
            maxLlmSubCallsPerRequest,
          },
        );
      }
      return { decisionRequest, estimatedSubCalls };
    };

    const executeOneDecision = async (
      decisionRequest: DecisionRequest,
      itemRequestId: string,
    ): Promise<{
      readonly id: string;
      readonly object: 'decision.systemone';
      readonly model: string;
      readonly verdict: DecisionEvaluationResult;
      readonly gate?: unknown;
    }> => {
      const verdict = await Promise.race([
        getEngine().evaluate(decisionRequest, {
          signal: abortController.signal,
          ...(requestActorId !== undefined ? { actorId: requestActorId } : {}),
        }),
        requestTimeoutPromise,
      ]);
      const gate = options.evaluateGate !== undefined ? options.evaluateGate(verdict) : undefined;
      if (typeof gate === 'object' && gate !== null) {
        const g = gate as { action?: unknown; reasonCode?: unknown };
        if (typeof g.action === 'string') {
          metrics.recordRiskGate(
            g.action,
            typeof g.reasonCode === 'string' ? g.reasonCode : 'UNKNOWN',
          );
        }
      }
      if (options.onVerdict !== undefined) {
        try {
          await options.onVerdict(verdict, gate, decisionRequest, {
            requestId: itemRequestId,
            ...(requestActorId !== undefined ? { actorId: requestActorId } : {}),
          });
        } catch (hookErr) {
          options.onVerdictError?.(hookErr);
          if (auditFailClosed) {
            const failErr = new Error(
              `Audit log persistence failed (fail-closed): ${
                hookErr instanceof Error ? hookErr.message : String(hookErr)
              }`,
            ) as Error & { code: string; statusCode: number };
            failErr.code = 'ERR_AUDIT_LOG_FAILED';
            failErr.statusCode = 503;
            throw failErr;
          }
        }
      }
      return {
        id: `sys1_${verdict.receipt.receiptSha256.slice(0, 16)}`,
        object: 'decision.systemone',
        model: verdict.receipt.modelId,
        verdict,
        ...(gate !== undefined ? { gate } : {}),
      };
    };

    try {
      const bodyText = await Promise.race([
        readRequestBody(req, maxBodyBytes, abortController.signal),
        requestTimeoutPromise,
      ]);
      let parsed: unknown;
      try {
        parsed = JSON.parse(bodyText);
      } catch (err) {
        reply(
          400,
          {
            error: {
              code: 'ERR_INVALID_JSON',
              message: `Malformed JSON request body: ${err instanceof Error ? err.message : String(err)}`,
            },
          },
          undefined,
          'ERR_INVALID_JSON',
        );
        return;
      }

      if (isBatchRoute) {
        if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
          throw new DecisionValidationError(
            'ERR_INVALID_REQUEST',
            'Batch request body must be a JSON object with an "items" array.',
          );
        }
        const batchObj = parsed as Record<string, unknown>;
        if (!Array.isArray(batchObj.items) || batchObj.items.length === 0) {
          throw new DecisionValidationError(
            'ERR_INVALID_REQUEST',
            'Batch request "items" must be a non-empty array.',
          );
        }
        if (batchObj.items.length > maxBatchItems) {
          throw new DecisionValidationError(
            'ERR_INVALID_REQUEST',
            `Batch request contains ${batchObj.items.length} items, exceeding server maxBatchItems ceiling (${maxBatchItems}).`,
          );
        }

        const preparedItems: DecisionRequest[] = [];
        let totalBatchSubCalls = 0;
        const maxBatchSubCalls = maxLlmSubCallsPerRequest * 4;
        for (let i = 0; i < batchObj.items.length; i += 1) {
          const { decisionRequest, estimatedSubCalls } = validateAndEstimateOne(batchObj.items[i]);
          totalBatchSubCalls += estimatedSubCalls;
          if (totalBatchSubCalls > maxBatchSubCalls) {
            throw new DecisionValidationError(
              'ERR_INVALID_REQUEST',
              `Batch worst-case LLM sub-calls (${totalBatchSubCalls}) exceed server batch ceiling (${maxBatchSubCalls}).`,
            );
          }
          preparedItems.push(decisionRequest);
        }

        const results = new Array<Record<string, unknown>>(preparedItems.length);
        const batchConcurrency = Math.min(4, preparedItems.length);
        let nextIdx = 0;
        let fatalAuditErr: unknown;

        const runWorker = async (): Promise<void> => {
          while (true) {
            if (fatalAuditErr !== undefined || abortController.signal.aborted) {
              return;
            }
            const idx = nextIdx;
            if (idx >= preparedItems.length) {
              return;
            }
            nextIdx += 1;
            const itemReq = preparedItems[idx]!;
            try {
              const resObj = await executeOneDecision(itemReq, `${requestId}:${idx}`);
              results[idx] = {
                index: idx,
                ok: true,
                ...resObj,
              };
            } catch (itemErr) {
              if (
                typeof itemErr === 'object' &&
                itemErr !== null &&
                'code' in itemErr &&
                (itemErr as { code?: unknown }).code === 'ERR_AUDIT_LOG_FAILED'
              ) {
                fatalAuditErr = itemErr;
                return;
              }
              if (itemErr instanceof MissingTokenProbsError) {
                metrics.recordMissingTokenProbs();
              }
              const classified = classifySystemOneError(itemErr);
              if (classified.isServerError) {
                options.onError?.(itemErr, { requestId: `${requestId}:${idx}`, method, path: reqPath });
              }
              results[idx] = {
                index: idx,
                ok: false,
                statusCode: classified.statusCode,
                error: {
                  code: classified.code,
                  message: classified.message,
                  ...(wantsArabic
                    ? { messageAr: translateErrorCodeToArabic(classified.code, classified.statusCode) }
                    : {}),
                },
              };
            }
          }
        };

        await Promise.race([
          Promise.all(Array.from({ length: batchConcurrency }, () => runWorker())),
          requestTimeoutPromise,
        ]);
        if (requestTimedOut) {
          const timeoutErr = new Error(
            `Request exceeded server requestTimeoutMs wall-clock deadline (${requestTimeoutMs} ms).`,
          ) as Error & { code: string; statusCode: number };
          timeoutErr.code = 'ERR_REQUEST_TIMEOUT';
          timeoutErr.statusCode = 504;
          throw timeoutErr;
        }
        if (fatalAuditErr !== undefined) {
          throw fatalAuditErr;
        }
        if (abortController.signal.aborted) {
          if (!res.writableEnded && !res.destroyed) {
            res.destroy();
          }
          return;
        }
        const batchIdHash = crypto
          .createHash('sha256')
          .update(`${requestId}:${results.length}`, 'utf8')
          .digest('hex')
          .slice(0, 16);
        reply(200, {
          id: `sys1b_${batchIdHash}`,
          object: 'decision.systemone.batch',
          model: modelId,
          results,
        });
        return;
      }

      const { decisionRequest } = validateAndEstimateOne(parsed);
      const singleRes = await executeOneDecision(decisionRequest, requestId);
      reply(200, singleRes);
    } catch (err) {
      if (err instanceof MissingTokenProbsError) {
        metrics.recordMissingTokenProbs();
      }
      if (requestTimedOut && !res.writableEnded && !res.destroyed) {
        const timeoutErr = new Error(
          `Request exceeded server requestTimeoutMs wall-clock deadline (${requestTimeoutMs} ms).`,
        ) as Error & { code: string; statusCode: number };
        timeoutErr.code = 'ERR_REQUEST_TIMEOUT';
        timeoutErr.statusCode = 504;
        options.onError?.(timeoutErr, { requestId, method, path: reqPath });
        reply(
          504,
          {
            error: {
              code: 'ERR_REQUEST_TIMEOUT',
              message: timeoutErr.message,
            },
          },
          { 'Retry-After': '1' },
          'ERR_REQUEST_TIMEOUT',
        );
        return;
      }
      const rawErrCode =
        typeof err === 'object' &&
        err !== null &&
        'code' in err &&
        typeof (err as { code?: unknown }).code === 'string'
          ? (err as { code: string }).code
          : 'ERR_SYSTEMONE_EXECUTION';
      if (
        (res.writableEnded || res.destroyed || abortController.signal.aborted) &&
        rawErrCode === 'ERR_REQUEST_ABORTED'
      ) {
        if (!res.writableEnded && !res.destroyed) {
          res.destroy();
        }
        return;
      }
      if ((res.writableEnded || res.destroyed) && abortController.signal.aborted) {
        return;
      }
      const classified = classifySystemOneError(err);
      if (classified.isServerError) {
        options.onError?.(err, { requestId, method, path: reqPath });
      }
      const extraHeaders: Record<string, string | number> | undefined =
        classified.statusCode === 413
          ? { Connection: 'close' }
          : classified.retryAfterSec !== undefined
            ? { 'Retry-After': String(classified.retryAfterSec) }
            : undefined;
      reply(
        classified.statusCode,
        {
          error: {
            code: classified.code,
            message: classified.message,
          },
        },
        extraHeaders,
        classified.code,
      );
    } finally {
      if (requestDeadlineTimer !== undefined) {
        clearTimeout(requestDeadlineTimer);
      }
      req.off('close', onReqClose);
      res.off('close', onResClose);
      inFlightRequests = Math.max(0, inFlightRequests - 1);
      notifyDrainWaiters();
      if (rejectNewRequests && inFlightRequests === 0) {
        server?.closeIdleConnections?.();
      }
    }
  };

  const handleRequest = (
    req: http.IncomingMessage,
    res: http.ServerResponse,
    isOpsListener = false,
  ): Promise<void> => {
    const traceCtx = resolveW3cTraceContext(
      req.headers.traceparent,
      req.headers.tracestate,
    );
    return runWithTraceContext(traceCtx, () =>
      handleRequestInner(req, res, traceCtx, isOpsListener),
    );
  };

  return {
    async start(): Promise<SystemOneServerAddress> {
      if (server !== undefined && activeAddress !== undefined) {
        return activeAddress;
      }
      closing = false;
      rejectNewRequests = false;
      closePromise = undefined;
      const srv: http.Server | https.Server =
        tlsConfig !== undefined
          ? https.createServer(
              {
                cert: tlsConfig.cert,
                key: tlsConfig.key,
                ...(tlsConfig.ca !== undefined ? { ca: tlsConfig.ca } : {}),
                minVersion: 'TLSv1.3',
                requestCert: mtlsRequired,
                // Per-route mTLS enforcement on /v1/* via req.socket.authorized === true
                // so /health, /ready, and /metrics probes remain reachable without client certs.
                rejectUnauthorized: false,
              },
              (req, res) => {
                void handleRequest(req, res, false);
              },
            )
          : http.createServer((req, res) => {
              void handleRequest(req, res, false);
            });
      srv.maxConnections = maxConnections;
      srv.headersTimeout = headersTimeoutMs;
      srv.requestTimeout = requestTimeoutMs;
      srv.keepAliveTimeout = keepAliveTimeoutMs;
      server = srv;

      let opsSrv: http.Server | undefined;
      let opsAddress: SystemOneOpsAddress | undefined;

      try {
        if (validatedOpsHost !== undefined && validatedOpsPort !== undefined) {
          opsSrv = http.createServer((req, res) => {
            void handleRequest(req, res, true);
          });
          opsSrv.maxConnections = Math.min(maxConnections, 64);
          opsSrv.headersTimeout = headersTimeoutMs;
          opsSrv.requestTimeout = Math.min(requestTimeoutMs, 30_000);
          opsSrv.keepAliveTimeout = keepAliveTimeoutMs;
          opsServer = opsSrv;
          await new Promise<void>((resolve, reject) => {
            opsSrv!.once('error', reject);
            opsSrv!.listen(validatedOpsPort!, validatedOpsHost!, () => {
              opsSrv!.removeListener('error', reject);
              resolve();
            });
          });
          const opsBound = opsSrv.address();
          const boundOpsPort =
            opsBound !== null && typeof opsBound === 'object' ? opsBound.port : validatedOpsPort;
          const displayOpsHost = validatedOpsHost.includes(':')
            ? `[${validatedOpsHost}]`
            : validatedOpsHost;
          opsAddress = {
            host: validatedOpsHost,
            port: boundOpsPort,
            url: `http://${displayOpsHost}:${boundOpsPort}`,
          };
        }

        if (useUds && cleanSocketPath !== undefined) {
          await ensurePrivateSocketDirectory(cleanSocketPath, { allowFsgroupDir });
          await safeUnlinkSocket(cleanSocketPath, { allowFsgroupDir });
          await new Promise<void>((resolve, reject) => {
            srv.once('error', reject);
            srv.listen(cleanSocketPath, () => {
              srv.removeListener('error', reject);
              resolve();
            });
          });
          await safeChmodSocket(cleanSocketPath, 0o660, { allowFsgroupDir });
          activeAddress = {
            transport: 'uds',
            socketPath: cleanSocketPath,
            ...(opsAddress !== undefined ? { opsAddress } : {}),
          };
          return activeAddress;
        }

        await new Promise<void>((resolve, reject) => {
          srv.once('error', reject);
          srv.listen(portInput, validatedHost!, () => {
            srv.removeListener('error', reject);
            resolve();
          });
        });
        const addr = srv.address();
        const boundPort =
          addr !== null && typeof addr === 'object' ? addr.port : portInput;
        const displayHost =
          validatedHost!.includes(':') ? `[${validatedHost!}]` : validatedHost!;
        const isHttps = tlsConfig !== undefined;
        activeAddress = {
          transport: isHttps ? 'https' : 'http',
          host: validatedHost!,
          port: boundPort,
          url: `${isHttps ? 'https' : 'http'}://${displayHost}:${boundPort}`,
          ...(opsAddress !== undefined ? { opsAddress } : {}),
        };
        return activeAddress;
      } catch (err) {
        server = undefined;
        opsServer = undefined;
        activeAddress = undefined;
        for (const s of [srv, opsSrv]) {
          if (s !== undefined && s.listening) {
            try {
              s.closeAllConnections?.();
              await new Promise<void>((resolve) => {
                s.close(() => resolve());
              });
            } catch {
              // Ignore cleanup failure while propagating startup error
            }
          }
        }
        throw err;
      }
    },

    async close(): Promise<void> {
      if (closePromise !== undefined) {
        return closePromise;
      }
      if (server === undefined && opsServer === undefined) {
        return;
      }
      const srv = server;
      const opsSrv = opsServer;
      closePromise = (async () => {
        // 1. Immediately flip /ready to 503 draining while keeping listeners alive during prestop grace.
        closing = true;
        if (shutdownPrestopMs > 0) {
          await sleepMs(shutdownPrestopMs);
        }

        // 2. Stop accepting new requests & close idle keep-alive sockets while letting in-flight requests finish.
        rejectNewRequests = true;
        const closeOne = (s: http.Server | https.Server | undefined): Promise<void> => {
          if (s === undefined) {
            return Promise.resolve();
          }
          const p = new Promise<void>((resolve, reject) => {
            s.close((err) => {
              if (err && (err as NodeJS.ErrnoException).code !== 'ERR_SERVER_NOT_RUNNING') {
                reject(err);
              } else {
                resolve();
              }
            });
          });
          s.closeIdleConnections?.();
          return p;
        };
        const srvClosePromise = closeOne(srv);
        const opsClosePromise = closeOne(opsSrv);

        // 3. Wait up to shutdownDrainMs (default 15_000 ms) for inFlightRequests === 0; wake immediately on drain.
        let forceCloseTimer: ReturnType<typeof setTimeout> | undefined;
        try {
          if (inFlightRequests > 0) {
            await new Promise<void>((resolve) => {
              const onDrained = (): void => {
                if (forceCloseTimer !== undefined) {
                  clearTimeout(forceCloseTimer);
                  forceCloseTimer = undefined;
                }
                resolve();
              };
              drainWaiters.push(onDrained);
              forceCloseTimer = setTimeout(() => {
                const idx = drainWaiters.indexOf(onDrained);
                if (idx >= 0) {
                  drainWaiters.splice(idx, 1);
                }
                srv?.closeAllConnections?.();
                opsSrv?.closeAllConnections?.();
                resolve();
              }, shutdownDrainMs);
              forceCloseTimer.unref?.();
            });
          }

          // Once in-flight work completes, tear down remaining keep-alive sockets so close() resolves promptly.
          srv?.closeIdleConnections?.();
          opsSrv?.closeIdleConnections?.();
          const finalCloseTimer = setTimeout(() => {
            srv?.closeAllConnections?.();
            opsSrv?.closeAllConnections?.();
          }, Math.min(250, Math.max(50, shutdownDrainMs)));
          finalCloseTimer.unref?.();
          try {
            await Promise.all([srvClosePromise, opsClosePromise]);
          } finally {
            clearTimeout(finalCloseTimer);
          }
        } finally {
          if (forceCloseTimer !== undefined) {
            clearTimeout(forceCloseTimer);
          }
          server = undefined;
          opsServer = undefined;
          if (useUds && cleanSocketPath !== undefined) {
            try {
              await safeUnlinkSocket(cleanSocketPath, { allowFsgroupDir });
            } catch {
              // Ignore already removed or non-socket cleanup
            }
          }
          activeAddress = undefined;
          closing = false;
          rejectNewRequests = false;
          closePromise = undefined;
        }
      })();
      return closePromise;
    },

    address: () => activeAddress,
    setApiKeys(keys: readonly (string | SystemOneApiKeyInput)[]): void {
      activeApiKeys = compileApiKeyRing(keys, 'SystemOneHttpServer.setApiKeys');
    },
    reloadTlsContext(nextTls: SystemOneTlsOptions): void {
      if (server === undefined || typeof (server as https.Server).setSecureContext !== 'function') {
        throw new Error('Cannot reload TLS context: server is not running in HTTPS mode.');
      }
      if (
        (typeof nextTls.cert !== 'string' && !Buffer.isBuffer(nextTls.cert)) ||
        nextTls.cert.length === 0
      ) {
        throw new Error('reloadTlsContext requires non-empty cert PEM.');
      }
      if (
        (typeof nextTls.key !== 'string' && !Buffer.isBuffer(nextTls.key)) ||
        nextTls.key.length === 0
      ) {
        throw new Error('reloadTlsContext requires non-empty key PEM.');
      }
      if (nextTls.minVersion !== undefined && nextTls.minVersion !== 'TLSv1.3') {
        throw new Error(
          `Invalid reloadTlsContext minVersion "${String(nextTls.minVersion)}"; TLSv1.3 is the strict floor.`,
        );
      }
      const nextRequireClientCert = nextTls.requireClientCert ?? nextTls.ca !== undefined;
      if (nextRequireClientCert && nextTls.ca === undefined) {
        throw new Error('reloadTlsContext with requireClientCert=true requires ca PEM.');
      }
      (server as https.Server).setSecureContext({
        cert: nextTls.cert,
        key: nextTls.key,
        ...(nextTls.ca !== undefined ? { ca: nextTls.ca } : {}),
        minVersion: 'TLSv1.3',
      });
      (server as unknown as { requestCert?: boolean }).requestCert = nextRequireClientCert;
      mtlsRequired = nextRequireClientCert;
    },
    getRateLimitBucketCount: () => rateLimiter?.size() ?? 0,
  };
}
