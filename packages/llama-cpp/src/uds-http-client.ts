import { AsyncLocalStorage } from 'node:async_hooks';
import crypto from 'node:crypto';
import dns from 'node:dns';
import http from 'node:http';
import https from 'node:https';
import net from 'node:net';

export interface W3cTraceContext {
  readonly traceparent: string;
  readonly tracestate?: string;
}

const W3C_TRACEPARENT_REGEX = /^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$/;
const ALL_ZERO_32 = '0'.repeat(32);
const ALL_ZERO_16 = '0'.repeat(16);
const SAFE_TRACESTATE_REGEX = /^[\x20-\x7e]{1,512}$/;
export const MAX_RETRY_WAIT_MS = 60_000;

export function clampRetryWaitMs(ms: number): number {
  if (!Number.isFinite(ms) || ms <= 0) {
    return 0;
  }
  if (ms <= MAX_RETRY_WAIT_MS) {
    return ms;
  }
  return MAX_RETRY_WAIT_MS;
}

const activeTraceStorage = new AsyncLocalStorage<W3cTraceContext>();

/**
 * Validates an inbound W3C `traceparent` header or generates a fresh valid W3C `00-<32hex>-<16hex>-01` value.
 */
export function resolveW3cTraceContext(
  inboundTraceparent?: string | readonly string[],
  inboundTracestate?: string | readonly string[],
): W3cTraceContext {
  const rawTp = Array.isArray(inboundTraceparent) ? inboundTraceparent[0] : inboundTraceparent;
  let traceparent: string | undefined;
  if (typeof rawTp === 'string') {
    const trimmed = rawTp.trim().toLowerCase();
    const m = W3C_TRACEPARENT_REGEX.exec(trimmed);
    if (m !== null && m[1] !== ALL_ZERO_32 && m[2] !== ALL_ZERO_16) {
      traceparent = trimmed;
    }
  }
  if (traceparent === undefined) {
    const traceId = crypto.randomBytes(16).toString('hex');
    const spanId = crypto.randomBytes(8).toString('hex');
    traceparent = `00-${traceId}-${spanId}-01`;
  }
  const rawTs = Array.isArray(inboundTracestate) ? inboundTracestate.join(',') : inboundTracestate;
  let tracestate: string | undefined;
  if (typeof rawTs === 'string') {
    const trimmedTs = rawTs.trim();
    if (SAFE_TRACESTATE_REGEX.test(trimmedTs)) {
      tracestate = trimmedTs;
    }
  }
  return {
    traceparent,
    ...(tracestate !== undefined ? { tracestate } : {}),
  };
}

/**
 * Runs an async callback with an active W3C `traceparent`/`tracestate` context so all
 * outbound `LlamaUdsHttpClient` calls automatically propagate trace headers end-to-end.
 */
export function runWithTraceContext<T>(ctx: W3cTraceContext, fn: () => T): T {
  return activeTraceStorage.run(ctx, fn);
}

/**
 * Returns the active W3C trace context if executing inside `runWithTraceContext`.
 */
export function getActiveTraceContext(): W3cTraceContext | undefined {
  return activeTraceStorage.getStore();
}

/**
 * Error thrown when a configured endpoint attempts non-local WAN egress
 * without an explicit RFC1918/mDNS LAN override.
 */
export class WanEgressForbiddenError extends Error {
  readonly code = 'ERR_WAN_EGRESS_FORBIDDEN' as const;
  readonly host: string;

  constructor(host: string, message?: string) {
    super(
      message ??
        `Outbound WAN egress is forbidden by default (PDPL Article 29 residency guard); rejected host "${host}". Use a local UDS socket or loopback address (127.0.0.1, localhost, ::1).`,
    );
    this.name = 'WanEgressForbiddenError';
    this.host = host;
  }
}

/**
 * Parses an HTTP `Retry-After` header (delta-seconds or HTTP-date) into non-negative milliseconds.
 */
export function parseRetryAfterHeaderMs(rawHeader: string | readonly string[] | undefined): number | undefined {
  const raw = Array.isArray(rawHeader) ? rawHeader[0] : rawHeader;
  if (typeof raw !== 'string') {
    return undefined;
  }
  const trimmed = raw.trim();
  if (trimmed.length === 0) {
    return undefined;
  }
  if (/^\d+(?:\.\d+)?$/.test(trimmed)) {
    const secs = Number(trimmed);
    return Number.isFinite(secs) && secs >= 0 ? Math.round(secs * 1000) : undefined;
  }
  const dateMs = Date.parse(trimmed);
  if (Number.isFinite(dateMs)) {
    return Math.max(0, dateMs - Date.now());
  }
  return undefined;
}

/**
 * Error thrown when an upstream circuit breaker is open after repeated consecutive failures.
 */
export class CircuitBreakerOpenError extends Error {
  readonly code = 'ERR_CIRCUIT_OPEN' as const;
  readonly statusCode = 503 as const;
  readonly retryAfterSec: number;
  readonly backendLabel: string;

  constructor(backendLabel: string, retryAfterMs: number) {
    const retryAfterSec = Math.max(1, Math.ceil(retryAfterMs / 1000));
    super(
      `${backendLabel} circuit breaker is open after repeated upstream failures; retry after ${retryAfterSec}s.`,
    );
    this.name = 'CircuitBreakerOpenError';
    this.backendLabel = backendLabel;
    this.retryAfterSec = retryAfterSec;
  }
}

/**
 * Error thrown when `llama-server` responds with a non-2xx HTTP status code.
 */
export class LlamaServerHttpError extends Error {
  readonly code = 'ERR_LLAMA_SERVER_HTTP' as const;
  readonly statusCode: number;
  readonly path: string;
  readonly responseBody: string;
  readonly backendLabel: string;
  readonly retryAfterMs?: number;

  constructor(
    statusCode: number,
    path: string,
    responseBody: string,
    backendLabel = 'llama-server',
    retryAfterMs?: number,
  ) {
    const preview =
      responseBody.length > 240 ? `${responseBody.slice(0, 240)}...` : responseBody;
    super(`${backendLabel} HTTP ${statusCode} on ${path}: ${preview || '(empty body)'}`);
    this.name = 'LlamaServerHttpError';
    this.statusCode = statusCode;
    this.path = path;
    this.responseBody = responseBody;
    this.backendLabel = backendLabel;
    if (retryAfterMs !== undefined) {
      this.retryAfterMs = retryAfterMs;
    }
  }
}

class StaleKeepAliveSocketError extends Error {
  readonly originalError: Error;

  constructor(originalError: Error) {
    super(originalError.message);
    this.name = 'StaleKeepAliveSocketError';
    this.originalError = originalError;
  }
}

function isRetryableStaleSocketError(err: Error): boolean {
  const code = (err as NodeJS.ErrnoException).code;
  if (
    code === 'EPIPE' ||
    code === 'ECONNRESET' ||
    code === 'ECONNABORTED' ||
    code === 'ERR_SOCKET_CLOSED'
  ) {
    return true;
  }
  return err.message.toLowerCase().includes('socket hang up');
}

function createAbortError(signal?: AbortSignal, contextLabel?: string): Error & { code: string } {
  const reasonText =
    signal?.reason instanceof Error
      ? signal.reason.message
      : typeof signal?.reason === 'string' && signal.reason.length > 0
        ? signal.reason
        : undefined;
  const baseMsg =
    contextLabel !== undefined
      ? `Request to ${contextLabel} aborted by caller.`
      : 'Request aborted by caller.';
  const err = new Error(reasonText !== undefined ? `${baseMsg} (${reasonText})` : baseMsg) as Error & {
    code: string;
  };
  err.name = 'AbortError';
  err.code = 'ERR_REQUEST_ABORTED';
  return err;
}

/**
 * Computes the remaining CoT latency budget in milliseconds or throws `ERR_COT_LATENCY_BUDGET_EXCEEDED`
 * once the budget has elapsed so multi-pass CoT scoring never exceeds its time ceiling.
 */
export function computeRemainingCotTimeoutMs(
  budgetMs: number | undefined,
  startMs: number,
  fallbackTimeoutMs?: number,
): number | undefined {
  if (budgetMs === undefined) {
    return fallbackTimeoutMs;
  }
  const remaining = Math.round(budgetMs - (performance.now() - startMs));
  if (remaining <= 0) {
    const err = new Error(`CoT latency budget (${budgetMs} ms) exceeded.`) as Error & {
      code?: string;
    };
    err.code = 'ERR_COT_LATENCY_BUDGET_EXCEEDED';
    throw err;
  }
  return fallbackTimeoutMs !== undefined ? Math.min(fallbackTimeoutMs, remaining) : remaining;
}

export type LlamaTransportMode = 'uds' | 'loopback' | 'lan';

export interface ValidatedLocalHost {
  readonly bareHost: string;
  readonly mode: 'loopback' | 'lan';
}

export interface LlamaTlsOptions {
  readonly ca?: string | Buffer;
  readonly cert?: string | Buffer;
  readonly key?: string | Buffer;
  readonly rejectUnauthorized?: boolean;
  /** Minimum TLS protocol version (default: `'TLSv1.3'`). */
  readonly minVersion?: 'TLSv1.3' | 'TLSv1.2';
}

export interface RetryOn503Options {
  readonly maxRetries?: number;
  readonly baseDelayMs?: number;
  readonly maxDelayMs?: number;
  /** Enable equal-jitter backoff on HTTP 503 retries (default: `true`). */
  readonly jitter?: boolean;
}

export type CircuitBreakerState = 'closed' | 'open' | 'half_open';

export interface CircuitBreakerOptions {
  /** Consecutive upstream 5xx/transport failures required to open the circuit (default: `5`). */
  readonly failureThreshold?: number;
  /** Milliseconds to stay open before allowing a half-open probe (default: `10_000`). */
  readonly resetTimeoutMs?: number;
}

export const DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024;

export interface LlamaUdsHttpClientOptions {
  readonly socketPath?: string;
  readonly baseUrl?: string;
  readonly allowLanLoopbackOverride?: boolean;
  /**
   * Explicit suffix-only private LAN DNS allowlist (e.g. `['.svc', '.svc.cluster.local', '.bank.internal']`).
   * Rejects wildcards (`*`) and bare public TLDs (`.com`). Post-DNS validation STILL checks ALL returned A/AAAA records.
   */
  readonly allowedLanDomains?: readonly string[];
  readonly defaultTimeoutMs?: number;
  readonly maxSockets?: number;
  readonly maxResponseBytes?: number;
  readonly tls?: LlamaTlsOptions;
  readonly retryOn503?: RetryOn503Options;
  readonly circuitBreaker?: CircuitBreakerOptions;
  readonly headers?: Readonly<Record<string, string>>;
  readonly lookup?: typeof dns.lookup;
  readonly backendLabel?: string;
}

const VALID_MDNS_LOCAL_HOST = /^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\.local$/i;
const VALID_COMPOSE_SERVICE_HOST = /^(?!\d+$)(?!0x[0-9a-f]+$)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i;
const VALID_DNS_LABEL = /^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$/i;
const PERMITTED_SINGLE_LABEL_LAN_SUFFIXES = new Set([
  'svc',
  'local',
  'internal',
  'lan',
  'corp',
  'intranet',
  'private',
  'home',
  'cluster',
]);
const PUBLIC_SECOND_LEVEL_CCTLD_PREFIXES = new Set([
  'com',
  'co',
  'org',
  'net',
  'gov',
  'edu',
  'ac',
  'mil',
  'sch',
]);
const RFC7230_HEADER_NAME_REGEX = /^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$/;
// Reject all C0 control bytes (except HTAB 0x09 per RFC 7230 field-vchar/obs-text) and DEL (0x7f)
const FORBIDDEN_HEADER_VALUE_REGEX = /[\x00-\x08\x0a-\x1f\x7f]/;
const FORBIDDEN_CUSTOM_HEADER_NAMES = new Set([
  'host',
  'content-length',
  'connection',
  'content-type',
  'transfer-encoding',
  'te',
  'upgrade',
]);

function isForbiddenCustomHeaderName(lowerName: string): boolean {
  return FORBIDDEN_CUSTOM_HEADER_NAMES.has(lowerName) || lowerName.startsWith('proxy-');
}

function stripIpv6Brackets(hostname: string): string {
  if (hostname.startsWith('[') && hostname.endsWith(']')) {
    return hostname.slice(1, -1);
  }
  return hostname;
}

function isIpv6LoopbackHextets(hextets: readonly number[]): boolean {
  return (
    hextets[0] === 0 &&
    hextets[1] === 0 &&
    hextets[2] === 0 &&
    hextets[3] === 0 &&
    hextets[4] === 0 &&
    hextets[5] === 0 &&
    hextets[6] === 0 &&
    hextets[7] === 1
  );
}

function isIpv6Ec2ImdsHextets(hextets: readonly number[]): boolean {
  // AWS EC2 IPv6 Instance Metadata Service range fd00:ec2::/32 (including ::254, ::253, ::123)
  return hextets[0] === 0xfd00 && hextets[1] === 0x0ec2;
}

function isIpv6UlaHextets(hextets: readonly number[]): boolean {
  return (hextets[0]! & 0xfe00) === 0xfc00;
}

function isIpv6UnspecifiedHextets(hextets: readonly number[]): boolean {
  return hextets.every((h) => h === 0);
}

function isRfc1918Octets(octets: readonly [number, number, number, number]): boolean {
  const [a, b] = octets;
  return a === 10 || (a === 192 && b === 168) || (a === 172 && b >= 16 && b <= 31);
}

/**
 * Validates and normalizes suffix-only private LAN DNS domain allowlists
 * (e.g. `.svc`, `.svc.cluster.local`, `.bank.internal`). Rejects wildcards (`*`),
 * missing leading dots, invalid DNS labels, bare public TLDs (`.com`, `.sa`, `.io`),
 * and public 2-level ccTLD suffixes (`.com.sa`, `.co.uk`).
 */
export function validateAllowedLanDomains(
  domains: readonly string[] | undefined,
): readonly string[] {
  if (domains === undefined || domains.length === 0) {
    return [];
  }
  const normalized: string[] = [];
  const seen = new Set<string>();
  for (const raw of domains) {
    if (typeof raw !== 'string') {
      throw new WanEgressForbiddenError(
        String(raw),
        'allowedLanDomains entries must be suffix strings starting with ".".',
      );
    }
    const trimmed = raw.trim().toLowerCase();
    const withoutTrailingDot =
      trimmed.endsWith('.') && trimmed.length > 1 ? trimmed.slice(0, -1) : trimmed;
    if (
      withoutTrailingDot.length < 2 ||
      !withoutTrailingDot.startsWith('.') ||
      withoutTrailingDot.includes('*') ||
      withoutTrailingDot.includes('..') ||
      withoutTrailingDot.length > 253
    ) {
      throw new WanEgressForbiddenError(
        raw,
        `Invalid allowed LAN domain suffix "${raw}": must be a concrete suffix starting with "." (e.g. ".svc.cluster.local", ".bank.internal"); wildcards ("*") are forbidden.`,
      );
    }
    const labels = withoutTrailingDot.slice(1).split('.');
    if (labels.length === 0 || labels.some((lbl) => !VALID_DNS_LABEL.test(lbl))) {
      throw new WanEgressForbiddenError(
        raw,
        `Invalid allowed LAN domain suffix "${raw}": contains illegal DNS label characters.`,
      );
    }
    const tld = labels[labels.length - 1]!;
    if (/^\d+$/.test(tld)) {
      throw new WanEgressForbiddenError(
        raw,
        `Invalid allowed LAN domain suffix "${raw}": numeric TLD is forbidden.`,
      );
    }
    if (labels.length === 1) {
      if (!PERMITTED_SINGLE_LABEL_LAN_SUFFIXES.has(tld)) {
        throw new WanEgressForbiddenError(
          raw,
          `Bare public TLD suffix "${raw}" is forbidden in allowedLanDomains (PDPL Article 29 residency guard); specify a private internal suffix such as ".svc", ".svc.cluster.local", or ".bank.internal".`,
        );
      }
    } else if (
      labels.length === 2 &&
      tld.length === 2 &&
      PUBLIC_SECOND_LEVEL_CCTLD_PREFIXES.has(labels[0]!)
    ) {
      throw new WanEgressForbiddenError(
        raw,
        `Public second-level suffix "${raw}" is forbidden in allowedLanDomains (PDPL Article 29 residency guard); specify a private enterprise subdomain suffix.`,
      );
    }
    if (!seen.has(withoutTrailingDot)) {
      seen.add(withoutTrailingDot);
      normalized.push(withoutTrailingDot);
    }
  }
  return normalized;
}

function isValidFqdnHostname(trimmedHost: string): boolean {
  if (trimmedHost.length === 0 || trimmedHost.length > 253 || trimmedHost.includes('..')) {
    return false;
  }
  const labels = trimmedHost.split('.');
  if (labels.length < 2) {
    return false;
  }
  if (/^\d+$/.test(labels[labels.length - 1]!)) {
    return false;
  }
  return labels.every((lbl) => VALID_DNS_LABEL.test(lbl));
}

function matchesAllowedLanDomainSuffix(
  bareHost: string,
  allowedSuffixes: readonly string[],
): boolean {
  if (allowedSuffixes.length === 0) {
    return false;
  }
  const trimmed = bareHost.endsWith('.') ? bareHost.slice(0, -1) : bareHost;
  if (!isValidFqdnHostname(trimmed)) {
    return false;
  }
  return allowedSuffixes.some(
    (suffix) => trimmed.length > suffix.length && trimmed.endsWith(suffix),
  );
}

function isPermittedLanHostname(bareHost: string): boolean {
  const trimmed = bareHost.endsWith('.') ? bareHost.slice(0, -1) : bareHost;
  if (trimmed.length === 0) {
    return false;
  }
  return (
    VALID_MDNS_LOCAL_HOST.test(trimmed) ||
    trimmed === 'host.docker.internal' ||
    VALID_COMPOSE_SERVICE_HOST.test(trimmed)
  );
}

function parseIpv4Octets(host: string): readonly [number, number, number, number] | null {
  if (!net.isIPv4(host)) {
    return null;
  }
  const parts = host.split('.').map((part) => Number(part));
  if (parts.length !== 4 || parts.some((octet) => !Number.isInteger(octet) || octet < 0 || octet > 255)) {
    return null;
  }
  const a = parts[0];
  const b = parts[1];
  const c = parts[2];
  const d = parts[3];
  if (a === undefined || b === undefined || c === undefined || d === undefined) {
    return null;
  }
  return [a, b, c, d];
}

/**
 * Validates that an outbound egress target host refers strictly to loopback, or (when explicitly
 * enabled via `allowLanLoopbackOverride` or `allowedLanDomains`) an RFC1918 / IPv6 ULA (`fc00::/7`) /
 * `.local` / Compose single-label / `host.docker.internal` / suffix-matched private LAN DNS host
 * (re-validated post-DNS over ALL returned A/AAAA records against private IPs).
 * Always fails closed on wildcard (`0.0.0.0`, `::`) and public WAN hosts.
 */
export function validateLocalHost(
  hostname: string,
  allowLanLoopbackOverride = false,
  allowedLanDomains?: readonly string[],
): ValidatedLocalHost {
  const normalizedSuffixes = validateAllowedLanDomains(allowedLanDomains);
  const bareHost = stripIpv6Brackets(hostname.trim().toLowerCase());
  if (bareHost.length === 0) {
    throw new WanEgressForbiddenError(hostname, 'Empty host is not permitted.');
  }
  if (bareHost.includes('%')) {
    throw new WanEgressForbiddenError(
      hostname,
      `IPv6 zone identifiers ("%") are not permitted in host "${hostname}".`,
    );
  }

  if (bareHost === 'localhost' || bareHost === '::1' || bareHost === '0:0:0:0:0:0:0:1') {
    return { bareHost, mode: 'loopback' };
  }

  const ipv4 = parseIpv4Octets(bareHost);
  if (ipv4 !== null) {
    if (ipv4[0] === 127) {
      return { bareHost, mode: 'loopback' };
    }
    if (allowLanLoopbackOverride && isRfc1918Octets(ipv4)) {
      return { bareHost, mode: 'lan' };
    }
    throw new WanEgressForbiddenError(bareHost);
  }

  const ipv6 = parseIpv6Hextets(bareHost);
  if (ipv6 !== null) {
    if (isIpv6LoopbackHextets(ipv6)) {
      return { bareHost, mode: 'loopback' };
    }
    if (isIpv6Ec2ImdsHextets(ipv6)) {
      throw new WanEgressForbiddenError(
        bareHost,
        `Cloud metadata IPv6 address "${bareHost}" (fd00:ec2::/32) is strictly forbidden even with --allow-lan (PDPL Article 29 residency guard).`,
      );
    }
    if (allowLanLoopbackOverride && isIpv6UlaHextets(ipv6)) {
      return { bareHost, mode: 'lan' };
    }
    throw new WanEgressForbiddenError(bareHost);
  }

  if (matchesAllowedLanDomainSuffix(bareHost, normalizedSuffixes)) {
    return { bareHost, mode: 'lan' };
  }

  if (allowLanLoopbackOverride && isPermittedLanHostname(bareHost)) {
    return { bareHost, mode: 'lan' };
  }

  throw new WanEgressForbiddenError(bareHost);
}

/**
 * Validates a local server listen/bind host.
 * Allows wildcard bind hosts (`0.0.0.0`, `::`) ONLY when `allowBindAll` is true
 * (e.g. `--allow-lan` or `--allow-container-bind`); never permitted for outbound egress.
 */
export function validateBindHost(
  hostname: string,
  allowBindAll = false,
): ValidatedLocalHost {
  const bareHost = stripIpv6Brackets(hostname.trim().toLowerCase());
  if (bareHost.length === 0) {
    throw new WanEgressForbiddenError(hostname, 'Empty bind host is not permitted.');
  }
  if (bareHost.includes('%')) {
    throw new WanEgressForbiddenError(
      hostname,
      `IPv6 zone identifiers ("%") are not permitted in bind host "${hostname}".`,
    );
  }
  if (bareHost === 'localhost' || bareHost === '::1' || bareHost === '0:0:0:0:0:0:0:1') {
    return { bareHost, mode: 'loopback' };
  }

  const ipv4 = parseIpv4Octets(bareHost);
  if (ipv4 !== null) {
    if (ipv4[0] === 127) {
      return { bareHost, mode: 'loopback' };
    }
    if (allowBindAll && (bareHost === '0.0.0.0' || isRfc1918Octets(ipv4))) {
      return { bareHost, mode: 'lan' };
    }
    throw new WanEgressForbiddenError(
      bareHost,
      `Bind host "${bareHost}" rejected (PDPL Article 29 residency guard). Use 127.0.0.1 / localhost, or pass --allow-container-bind / --allow-lan for 0.0.0.0/::.`,
    );
  }

  const ipv6 = parseIpv6Hextets(bareHost);
  if (ipv6 !== null) {
    if (isIpv6LoopbackHextets(ipv6)) {
      return { bareHost, mode: 'loopback' };
    }
    if (isIpv6Ec2ImdsHextets(ipv6)) {
      throw new WanEgressForbiddenError(
        bareHost,
        `Bind host "${bareHost}" in cloud metadata IPv6 range (fd00:ec2::/32) is strictly forbidden (PDPL Article 29 residency guard).`,
      );
    }
    if (allowBindAll && (isIpv6UnspecifiedHextets(ipv6) || isIpv6UlaHextets(ipv6))) {
      return { bareHost, mode: 'lan' };
    }
    throw new WanEgressForbiddenError(
      bareHost,
      `Bind host "${bareHost}" rejected (PDPL Article 29 residency guard).`,
    );
  }

  throw new WanEgressForbiddenError(bareHost);
}

function validateIpv4Octets(
  octets: readonly [number, number, number, number],
  allowLanLoopbackOverride: boolean,
  originalHost: string,
  displayIp: string,
): void {
  const [a, b] = octets;
  if (a === 127) {
    return;
  }
  if (allowLanLoopbackOverride) {
    const isRfc1918 =
      a === 10 ||
      (a === 192 && b === 168) ||
      (a === 172 && b >= 16 && b <= 31);
    if (isRfc1918) {
      return;
    }
  }
  throw new WanEgressForbiddenError(
    originalHost || displayIp,
    `Outbound WAN egress is forbidden by default (PDPL Article 29 residency guard); DNS resolution for "${originalHost || displayIp}" returned non-local IP "${displayIp}".`,
  );
}

function parseIpv6Hextets(rawAddr: string): readonly number[] | null {
  if (rawAddr.length === 0 || rawAddr.includes('%') || !net.isIPv6(rawAddr)) {
    return null;
  }
  const doubleColonParts = rawAddr.split('::');
  if (doubleColonParts.length > 2) {
    return null;
  }
  const parseSide = (side: string): number[] | null => {
    if (side === '') {
      return [];
    }
    const segs = side.split(':');
    const out: number[] = [];
    for (let i = 0; i < segs.length; i += 1) {
      const seg = segs[i]!;
      if (seg.includes('.')) {
        if (i !== segs.length - 1) {
          return null;
        }
        const octets = parseIpv4Octets(seg);
        if (octets === null) {
          return null;
        }
        out.push((octets[0] << 8) | octets[1], (octets[2] << 8) | octets[3]);
      } else {
        if (!/^[0-9a-f]{1,4}$/i.test(seg)) {
          return null;
        }
        out.push(Number.parseInt(seg, 16));
      }
    }
    return out;
  };

  if (doubleColonParts.length === 1) {
    const hextets = parseSide(doubleColonParts[0]!);
    return hextets !== null && hextets.length === 8 ? hextets : null;
  }

  const left = parseSide(doubleColonParts[0]!);
  const right = parseSide(doubleColonParts[1]!);
  if (left === null || right === null) {
    return null;
  }
  const missing = 8 - (left.length + right.length);
  if (missing < 1) {
    return null;
  }
  return [...left, ...new Array<number>(missing).fill(0), ...right];
}

/**
 * Validates a DNS-resolved IP address against the PDPL Article 29 residency guard
 * (`127.0.0.0/8`, `::1`, or RFC1918 when `allowLanLoopbackOverride` is enabled).
 * Rejects link-local (`169.254/16`, `fe80::/10`), `0/8`, `100.64/10`, `::`, and all public IPs.
 */
export function validateResolvedIpAddress(
  ip: string,
  allowLanLoopbackOverride: boolean,
  originalHost: string,
): void {
  const bareIp = stripIpv6Brackets(ip.trim().toLowerCase());
  if (bareIp.length === 0) {
    throw new WanEgressForbiddenError(
      originalHost || ip,
      `DNS resolution for "${originalHost}" returned an empty IP address.`,
    );
  }

  const ipv4 = parseIpv4Octets(bareIp);
  if (ipv4 !== null) {
    validateIpv4Octets(ipv4, allowLanLoopbackOverride, originalHost, bareIp);
    return;
  }

  const hextets = parseIpv6Hextets(bareIp);
  if (hextets !== null) {
    const h0 = hextets[0]!;
    if (h0 >= 0xfe80 && h0 <= 0xfebf) {
      throw new WanEgressForbiddenError(
        originalHost || bareIp,
        `Outbound WAN egress is forbidden by default (PDPL Article 29 residency guard); DNS resolution for "${originalHost || bareIp}" returned link-local IPv6 "${bareIp}".`,
      );
    }

    if (isIpv6LoopbackHextets(hextets)) {
      return;
    }

    if (isIpv6Ec2ImdsHextets(hextets)) {
      throw new WanEgressForbiddenError(
        originalHost || bareIp,
        `Outbound WAN egress is forbidden (PDPL Article 29 residency guard); DNS resolution for "${originalHost || bareIp}" returned cloud metadata IPv6 "${bareIp}".`,
      );
    }

    if (allowLanLoopbackOverride && isIpv6UlaHextets(hextets)) {
      return;
    }

    const isIpv4MappedV6 =
      hextets[0] === 0 &&
      hextets[1] === 0 &&
      hextets[2] === 0 &&
      hextets[3] === 0 &&
      hextets[4] === 0 &&
      hextets[5] === 0xffff;
    if (isIpv4MappedV6) {
      const h6 = hextets[6]!;
      const h7 = hextets[7]!;
      validateIpv4Octets(
        [(h6 >> 8) & 0xff, h6 & 0xff, (h7 >> 8) & 0xff, h7 & 0xff],
        allowLanLoopbackOverride,
        originalHost,
        bareIp,
      );
      return;
    }
  }

  throw new WanEgressForbiddenError(
    originalHost || bareIp,
    `Outbound WAN egress is forbidden by default (PDPL Article 29 residency guard); DNS resolution for "${originalHost || bareIp}" returned non-local IP "${bareIp}".`,
  );
}

/**
 * Wraps `dns.lookup` so every resolved IP address (for both `all: true` and single-address modes)
 * is re-validated via `validateResolvedIpAddress` BEFORE establishing a TCP connection.
 */
export function createSafeLocalLookup(
  allowLanLoopbackOverride: boolean,
  originalHost: string,
  baseLookup: typeof dns.lookup = dns.lookup,
): typeof dns.lookup {
  const safeLookup = (
    hostname: string,
    optionsOrCallback:
      | number
      | dns.LookupOptions
      | ((
          err: NodeJS.ErrnoException | null,
          address: string | dns.LookupAddress[],
          family?: number,
        ) => void),
    maybeCallback?: (
      err: NodeJS.ErrnoException | null,
      address: string | dns.LookupAddress[],
      family?: number,
    ) => void,
  ): void => {
    let options: number | dns.LookupOptions;
    let callback: (
      err: NodeJS.ErrnoException | null,
      address: string | dns.LookupAddress[],
      family?: number,
    ) => void;

    if (typeof optionsOrCallback === 'function') {
      options = {};
      callback = optionsOrCallback;
    } else {
      options = optionsOrCallback ?? {};
      if (typeof maybeCallback !== 'function') {
        throw new TypeError('DNS lookup callback must be a function.');
      }
      callback = maybeCallback;
    }

    const wantAll = typeof options === 'object' && options !== null && options.all === true;
    const targetHost = originalHost || hostname;

    const wrappedCallback = (
      err: NodeJS.ErrnoException | null,
      addressOrAddresses: string | dns.LookupAddress[],
      family?: number,
    ): void => {
      if (err !== null) {
        callback(err, addressOrAddresses, family);
        return;
      }

      try {
        if (Array.isArray(addressOrAddresses)) {
          if (addressOrAddresses.length === 0) {
            throw new WanEgressForbiddenError(
              targetHost,
              `DNS resolution for "${targetHost}" returned zero addresses.`,
            );
          }
          // Validate EVERY returned A/AAAA record so mixed responses like [10.0.0.5, 8.8.8.8] fail closed!
          for (const entry of addressOrAddresses) {
            validateResolvedIpAddress(entry.address, allowLanLoopbackOverride, targetHost);
          }
          if (wantAll) {
            callback(null, addressOrAddresses);
          } else {
            const first = addressOrAddresses[0]!;
            callback(null, first.address, first.family);
          }
          return;
        }

        if (typeof addressOrAddresses !== 'string' || addressOrAddresses.length === 0) {
          throw new WanEgressForbiddenError(
            targetHost,
            `DNS resolution for "${targetHost}" returned an empty IP address.`,
          );
        }
        validateResolvedIpAddress(addressOrAddresses, allowLanLoopbackOverride, targetHost);
        if (wantAll) {
          callback(null, [
            {
              address: addressOrAddresses,
              family: family ?? (net.isIPv6(addressOrAddresses) ? 6 : 4),
            },
          ]);
        } else {
          callback(null, addressOrAddresses, family);
        }
      } catch (validationErr) {
        const outErr = (
          validationErr instanceof Error
            ? validationErr
            : new WanEgressForbiddenError(targetHost, String(validationErr))
        ) as NodeJS.ErrnoException;
        callback(outErr, wantAll ? [] : '', 0);
      }
    };

    // Always request ALL A/AAAA records from the resolver so mixed local+WAN responses cannot slip past single-address lookup.
    const lookupAllOptions: dns.LookupAllOptions =
      typeof options === 'number'
        ? { family: options, all: true }
        : { ...options, all: true };
    (baseLookup as (...args: unknown[]) => void)(hostname, lookupAllOptions, wrappedCallback);
  };

  return safeLookup as typeof dns.lookup;
}

interface ParsedHttpTarget {
  readonly bareHost: string;
  readonly port: number;
  readonly basePath: string;
  readonly mode: 'loopback' | 'lan';
  readonly isHttps: boolean;
  readonly displayTarget: string;
}

function parseAndValidateBaseUrl(
  baseUrl: string,
  allowLanLoopbackOverride: boolean,
  allowedLanDomains?: readonly string[],
): ParsedHttpTarget {
  const trimmedUrl = baseUrl.trim();
  let parsed: URL;
  try {
    parsed = new URL(trimmedUrl);
  } catch (err) {
    throw new WanEgressForbiddenError(
      baseUrl,
      `Invalid llama-server baseUrl "${baseUrl}": ${err instanceof Error ? err.message : String(err)}`,
    );
  }

  if (
    parsed.username !== '' ||
    parsed.password !== '' ||
    /^[a-zA-Z][a-zA-Z0-9+.-]*:\/\/[^/?#]*@/.test(trimmedUrl)
  ) {
    throw new WanEgressForbiddenError(
      parsed.hostname,
      'Embedded URL credentials are not permitted in local llama-server URLs.',
    );
  }

  const hostCheck = validateLocalHost(
    parsed.hostname,
    allowLanLoopbackOverride,
    allowedLanDomains,
  );

  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error(
      `Unsupported protocol "${parsed.protocol}" for local llama-server URL; expected "http:" or "https:".`,
    );
  }

  const isHttps = parsed.protocol === 'https:';
  const port = parsed.port === '' ? (isHttps ? 443 : 80) : Number(parsed.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error(`Invalid port "${parsed.port}" in baseUrl "${baseUrl}".`);
  }

  const rawPath = parsed.pathname === '/' ? '' : parsed.pathname.replace(/\/+$/, '');
  return {
    bareHost: hostCheck.bareHost,
    port,
    basePath: rawPath,
    mode: hostCheck.mode,
    isHttps,
    displayTarget: parsed.origin + rawPath,
  };
}

function normalizeRequestPath(basePath: string, reqPath: string): string {
  if (!reqPath.startsWith('/') || reqPath.startsWith('//') || /[\r\n]/.test(reqPath)) {
    throw new Error(`Invalid relative request path "${reqPath}".`);
  }
  return `${basePath}${reqPath}`;
}

/**
 * Persistent HTTP/HTTPS client for local `llama-server` instances over Mode `0660`
 * POSIX Unix Domain Sockets or fail-closed loopback HTTP/HTTPS with bounded 503 backoff.
 */
export class LlamaUdsHttpClient {
  readonly transportMode: LlamaTransportMode;
  readonly target: string;

  private readonly socketPath?: string;
  private readonly httpTarget?: ParsedHttpTarget;
  private readonly safeLookup?: typeof dns.lookup;
  private readonly agent: http.Agent | https.Agent;
  private readonly defaultTimeoutMs: number;
  private readonly retryMaxRetries: number;
  private readonly retryBaseDelayMs: number;
  private readonly retryMaxDelayMs: number;
  private readonly retryJitter: boolean;
  private readonly maxResponseBytes: number;
  private readonly customHeaders?: Readonly<Record<string, string>>;
  private readonly backendLabel: string;
  private readonly pendingWaitAborters = new Set<() => void>();
  private readonly circuitFailureThreshold?: number;
  private readonly circuitResetTimeoutMs: number;
  private circuitState: CircuitBreakerState = 'closed';
  private circuitConsecutiveFailures = 0;
  private circuitOpenedAtMs = 0;
  private circuitHalfOpenInFlight = false;
  private closed = false;

  constructor(options: LlamaUdsHttpClientOptions) {
    const hasSocket = options.socketPath !== undefined && options.socketPath.trim().length > 0;
    const hasBaseUrl = options.baseUrl !== undefined && options.baseUrl.trim().length > 0;

    if (hasSocket && hasBaseUrl) {
      throw new Error('Provide either socketPath or baseUrl to LlamaUdsHttpClient, not both.');
    }
    if (!hasSocket && !hasBaseUrl) {
      throw new Error('LlamaUdsHttpClient requires either a local socketPath or baseUrl.');
    }

    const maxSockets = options.maxSockets ?? 16;
    if (!Number.isInteger(maxSockets) || maxSockets < 1) {
      throw new Error(`Invalid maxSockets "${maxSockets}".`);
    }

    const maxResponseBytes = options.maxResponseBytes ?? DEFAULT_MAX_RESPONSE_BYTES;
    if (!Number.isInteger(maxResponseBytes) || maxResponseBytes < 1) {
      throw new Error(`Invalid maxResponseBytes "${String(maxResponseBytes)}".`);
    }

    const defaultTimeoutMs = options.defaultTimeoutMs ?? 30_000;
    if (!Number.isFinite(defaultTimeoutMs) || defaultTimeoutMs <= 0) {
      throw new Error(`Invalid defaultTimeoutMs "${defaultTimeoutMs}".`);
    }

    const maxRetries = options.retryOn503?.maxRetries ?? 3;
    const baseDelayMs = options.retryOn503?.baseDelayMs ?? 50;
    const maxDelayMs = options.retryOn503?.maxDelayMs ?? 1_000;
    const retryJitter = options.retryOn503?.jitter ?? true;
    if (!Number.isInteger(maxRetries) || maxRetries < 0) {
      throw new Error(`Invalid retryOn503.maxRetries "${String(maxRetries)}".`);
    }
    if (!Number.isFinite(baseDelayMs) || baseDelayMs < 0) {
      throw new Error(`Invalid retryOn503.baseDelayMs "${String(baseDelayMs)}".`);
    }
    if (!Number.isFinite(maxDelayMs) || maxDelayMs < 0) {
      throw new Error(`Invalid retryOn503.maxDelayMs "${String(maxDelayMs)}".`);
    }

    if (options.circuitBreaker !== undefined) {
      const thresh = options.circuitBreaker.failureThreshold ?? 5;
      const resetMs = options.circuitBreaker.resetTimeoutMs ?? 10_000;
      if (!Number.isInteger(thresh) || thresh < 1) {
        throw new Error(
          `Invalid circuitBreaker.failureThreshold "${String(thresh)}"; expected integer >= 1.`,
        );
      }
      if (!Number.isFinite(resetMs) || resetMs < 10) {
        throw new Error(
          `Invalid circuitBreaker.resetTimeoutMs "${String(resetMs)}"; expected finite number >= 10.`,
        );
      }
      this.circuitFailureThreshold = thresh;
      this.circuitResetTimeoutMs = resetMs;
    } else {
      this.circuitResetTimeoutMs = 10_000;
    }

    this.defaultTimeoutMs = defaultTimeoutMs;
    this.backendLabel = options.backendLabel?.trim() || 'llama-server';
    this.retryMaxRetries = maxRetries;
    this.retryBaseDelayMs = baseDelayMs;
    this.retryMaxDelayMs = Math.max(baseDelayMs, maxDelayMs);
    this.retryJitter = retryJitter;
    this.maxResponseBytes = maxResponseBytes;
    if (options.headers !== undefined) {
      if (typeof options.headers !== 'object' || options.headers === null || Array.isArray(options.headers)) {
        throw new Error('LlamaUdsHttpClientOptions.headers must be a plain record of string header values.');
      }
      const validatedHeaders: Record<string, string> = {};
      const keyByLower = new Map<string, string>();
      for (const [name, value] of Object.entries(options.headers)) {
        if (!RFC7230_HEADER_NAME_REGEX.test(name)) {
          throw new Error(
            `Invalid HTTP header name "${name}": must contain only RFC 7230 token characters.`,
          );
        }
        const lower = name.toLowerCase();
        if (isForbiddenCustomHeaderName(lower)) {
          throw new Error(
            `Forbidden HTTP header name "${name}": hop-by-hop and framing headers cannot be overridden.`,
          );
        }
        if (typeof value !== 'string' || FORBIDDEN_HEADER_VALUE_REGEX.test(value)) {
          throw new Error(
            `Invalid HTTP header value for "${name}": must be a string free of C0/DEL control bytes.`,
          );
        }
        const existingKey = keyByLower.get(lower);
        if (existingKey !== undefined && existingKey !== name) {
          delete validatedHeaders[existingKey];
        }
        keyByLower.set(lower, name);
        validatedHeaders[name] = value;
      }
      this.customHeaders = validatedHeaders;
    }

    if (hasSocket) {
      const sock = options.socketPath!.trim();
      if (sock.includes('\0')) {
        throw new Error('socketPath must not contain NUL bytes.');
      }
      this.socketPath = sock;
      this.transportMode = 'uds';
      this.target = sock;
      this.agent = new http.Agent({
        keepAlive: true,
        maxSockets,
      });
    } else {
      const allowLan = options.allowLanLoopbackOverride ?? false;
      const normalizedLanDomains = validateAllowedLanDomains(options.allowedLanDomains);
      const target = parseAndValidateBaseUrl(
        options.baseUrl!.trim(),
        allowLan,
        normalizedLanDomains,
      );
      this.httpTarget = target;
      const allowLanPostDns = allowLan || target.mode === 'lan';
      this.safeLookup = createSafeLocalLookup(
        allowLanPostDns,
        target.bareHost,
        options.lookup ?? dns.lookup,
      );
      this.transportMode = target.mode;
      this.target = target.displayTarget;
      this.agent = target.isHttps
        ? new https.Agent({
            keepAlive: true,
            maxSockets,
            minVersion: options.tls?.minVersion ?? 'TLSv1.3',
            ...(options.tls?.ca !== undefined ? { ca: options.tls.ca } : {}),
            ...(options.tls?.cert !== undefined ? { cert: options.tls.cert } : {}),
            ...(options.tls?.key !== undefined ? { key: options.tls.key } : {}),
            rejectUnauthorized: options.tls?.rejectUnauthorized ?? true,
          })
        : new http.Agent({
            keepAlive: true,
            maxSockets,
          });
    }
  }

  /**
   * Sends a JSON POST request to the local `llama-server` and parses its JSON response.
   */
  async postJson<TResponse = unknown>(
    path: string,
    body: unknown,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<TResponse> {
    const payload = JSON.stringify(body);
    return this.requestJson<TResponse>('POST', path, payload, timeoutMs, signal);
  }

  /**
   * Sends a JSON GET request to the local `llama-server` and parses its JSON response.
   */
  async getJson<TResponse = unknown>(
    path: string,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<TResponse> {
    return this.requestJson<TResponse>('GET', path, undefined, timeoutMs, signal);
  }

  /**
   * Sends an HTTP GET request expecting any HTTP 2xx status (`200..299`),
   * accepting empty (`Content-Length: 0`), plain-text, or JSON bodies (e.g., `vLLM` `/health`).
   * Throws `LlamaServerHttpError` on non-2xx responses or rejects on network/timeout errors.
   */
  async getOk(path: string, timeoutMs?: number, signal?: AbortSignal): Promise<boolean> {
    await this.requestRaw('GET', path, undefined, timeoutMs, 'application/json, */*;q=0.8', signal);
    return true;
  }

  /**
   * Probes endpoint health (`GET /health` by default) and returns `true` for any HTTP 2xx
   * (with empty or JSON body) or `false` on non-2xx, timeout, or connection errors.
   */
  async checkHealth(path = '/health', timeoutMs?: number, signal?: AbortSignal): Promise<boolean> {
    try {
      return await this.getOk(path, timeoutMs, signal);
    } catch {
      return false;
    }
  }

  /**
   * Returns the current per-upstream circuit breaker state (`'closed'`, `'open'`, or `'half_open'`).
   */
  getCircuitState(): CircuitBreakerState {
    if (this.circuitFailureThreshold === undefined) {
      return 'closed';
    }
    if (
      this.circuitState === 'open' &&
      Date.now() - this.circuitOpenedAtMs >= this.circuitResetTimeoutMs
    ) {
      return 'half_open';
    }
    return this.circuitState;
  }

  /**
   * Sends a JSON GET request with zero 503 retries (sharing the same persistent keep-alive pool).
   */
  async getJsonNoRetry<TResponse = unknown>(
    path: string,
    timeoutMs?: number,
    signal?: AbortSignal,
  ): Promise<TResponse> {
    return this.requestJson<TResponse>('GET', path, undefined, timeoutMs, signal, 0);
  }

  /**
   * Destroys the underlying persistent keep-alive socket pool and cancels pending retry sleeps.
   */
  async close(): Promise<void> {
    if (this.closed) {
      return;
    }
    this.closed = true;
    for (const abortWait of this.pendingWaitAborters) {
      abortWait();
    }
    this.pendingWaitAborters.clear();
    this.agent.destroy();
  }

  private waitWithCloseAbort(ms: number, signal?: AbortSignal): Promise<void> {
    if (signal?.aborted) {
      return Promise.reject(createAbortError(signal));
    }
    const boundedMs = clampRetryWaitMs(ms);
    if (boundedMs <= 0) {
      return Promise.resolve();
    }
    if (boundedMs > MAX_RETRY_WAIT_MS) {
      return Promise.reject(
        new RangeError(`Retry wait ${boundedMs}ms exceeds MAX_RETRY_WAIT_MS (${MAX_RETRY_WAIT_MS}ms).`),
      );
    }
    if (this.closed) {
      return Promise.reject(new Error('LlamaUdsHttpClient is closed.'));
    }
    return new Promise<void>((resolve, reject) => {
      let settled = false;
      const cleanup = (): void => {
        clearTimeout(timer);
        this.pendingWaitAborters.delete(onCloseAbort);
        signal?.removeEventListener('abort', onSignalAbort);
      };
      const onCloseAbort = (): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        reject(new Error('LlamaUdsHttpClient is closed.'));
      };
      const onSignalAbort = (): void => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        reject(createAbortError(signal));
      };
      const timer = setTimeout(() => {
        if (settled) {
          return;
        }
        settled = true;
        cleanup();
        resolve();
      }, boundedMs);
      this.pendingWaitAborters.add(onCloseAbort);
      signal?.addEventListener('abort', onSignalAbort, { once: true });
    });
  }

  private async requestJson<TResponse>(
    method: 'GET' | 'POST',
    reqPath: string,
    bodyText: string | undefined,
    timeoutMs?: number,
    signal?: AbortSignal,
    maxRetriesOverride?: number,
  ): Promise<TResponse> {
    const basePath = this.httpTarget?.basePath ?? '';
    const fullPath = normalizeRequestPath(basePath, reqPath);
    const { bodyText: text } = await this.requestRaw(
      method,
      reqPath,
      bodyText,
      timeoutMs,
      'application/json',
      signal,
      maxRetriesOverride,
    );
    if (text.trim().length === 0) {
      throw new Error(`Empty JSON response from ${this.backendLabel} on ${method} ${fullPath}.`);
    }
    try {
      return JSON.parse(text) as TResponse;
    } catch (err) {
      throw new Error(
        `Malformed JSON response from ${this.backendLabel} on ${method} ${fullPath}: ${
          err instanceof Error ? err.message : String(err)
        }`,
      );
    }
  }

  private acquireCircuitBreakerSlot(): boolean {
    if (this.circuitFailureThreshold === undefined) {
      return false;
    }
    if (this.circuitState === 'open') {
      const elapsed = Date.now() - this.circuitOpenedAtMs;
      if (elapsed < this.circuitResetTimeoutMs) {
        throw new CircuitBreakerOpenError(
          this.backendLabel,
          this.circuitResetTimeoutMs - elapsed,
        );
      }
      if (this.circuitHalfOpenInFlight) {
        throw new CircuitBreakerOpenError(this.backendLabel, Math.min(1_000, this.circuitResetTimeoutMs));
      }
      this.circuitState = 'half_open';
      this.circuitHalfOpenInFlight = true;
      return true;
    }
    if (this.circuitState === 'half_open') {
      if (this.circuitHalfOpenInFlight) {
        throw new CircuitBreakerOpenError(this.backendLabel, Math.min(1_000, this.circuitResetTimeoutMs));
      }
      this.circuitHalfOpenInFlight = true;
      return true;
    }
    return false;
  }

  private recordCircuitSuccess(wasHalfOpenProbe: boolean): void {
    if (this.circuitFailureThreshold === undefined) {
      return;
    }
    if (wasHalfOpenProbe) {
      this.circuitHalfOpenInFlight = false;
    }
    this.circuitConsecutiveFailures = 0;
    this.circuitState = 'closed';
  }

  private recordCircuitFailure(err: unknown, wasHalfOpenProbe: boolean): void {
    if (this.circuitFailureThreshold === undefined) {
      return;
    }
    if (wasHalfOpenProbe) {
      this.circuitHalfOpenInFlight = false;
    }
    // Caller-initiated aborts and deterministic 4xx client errors do not indicate upstream outage
    if (
      typeof err === 'object' &&
      err !== null &&
      'code' in err &&
      (err as { code?: unknown }).code === 'ERR_REQUEST_ABORTED'
    ) {
      return;
    }
    if (err instanceof LlamaServerHttpError && err.statusCode >= 400 && err.statusCode < 500) {
      if (wasHalfOpenProbe) {
        this.circuitConsecutiveFailures = 0;
        this.circuitState = 'closed';
      }
      return;
    }
    this.circuitConsecutiveFailures += 1;
    if (wasHalfOpenProbe || this.circuitConsecutiveFailures >= this.circuitFailureThreshold) {
      this.circuitState = 'open';
      this.circuitOpenedAtMs = Date.now();
    }
  }

  private async requestRaw(
    method: 'GET' | 'POST',
    reqPath: string,
    bodyText: string | undefined,
    timeoutMs: number | undefined,
    acceptHeader: string,
    signal?: AbortSignal,
    maxRetriesOverride?: number,
  ): Promise<{ readonly statusCode: number; readonly bodyText: string }> {
    if (this.closed) {
      throw new Error('LlamaUdsHttpClient is closed.');
    }

    const basePath = this.httpTarget?.basePath ?? '';
    const fullPath = normalizeRequestPath(basePath, reqPath);
    if (signal?.aborted) {
      throw createAbortError(signal, `${this.backendLabel} (${method} ${fullPath})`);
    }

    const effectiveTimeoutMs = timeoutMs ?? this.defaultTimeoutMs;
    if (!Number.isFinite(effectiveTimeoutMs) || effectiveTimeoutMs <= 0) {
      throw new Error(`Invalid timeoutMs "${effectiveTimeoutMs}".`);
    }

    const wasHalfOpenProbe = this.acquireCircuitBreakerSlot();
    const effectiveMaxRetries = maxRetriesOverride ?? this.retryMaxRetries;
    const bodyBuffer = bodyText !== undefined ? Buffer.from(bodyText, 'utf8') : undefined;
    const deadline = Date.now() + effectiveTimeoutMs;
    let staleSocketRetried = false;

    try {
      for (let attempt = 0; attempt <= effectiveMaxRetries; attempt += 1) {
        if (this.closed) {
          throw new Error('LlamaUdsHttpClient is closed.');
        }
        if (signal?.aborted) {
          throw createAbortError(signal, `${this.backendLabel} (${method} ${fullPath})`);
        }
        const remainingMs = deadline - Date.now();
        if (remainingMs <= 0) {
          const timeoutErr = new Error(
            `Request to ${this.backendLabel} (${method} ${fullPath}) timed out after ${effectiveTimeoutMs} ms.`,
          ) as Error & { code?: string };
          timeoutErr.code = 'ERR_REQUEST_TIMEOUT';
          throw timeoutErr;
        }

        try {
          const result = await this.executeSingleRawRequest(
            method,
            fullPath,
            bodyBuffer,
            remainingMs,
            acceptHeader,
            signal,
          );
          this.recordCircuitSuccess(wasHalfOpenProbe);
          return result;
        } catch (err) {
          if (
            signal?.aborted ||
            (typeof err === 'object' &&
              err !== null &&
              'code' in err &&
              (err as { code?: unknown }).code === 'ERR_REQUEST_ABORTED')
          ) {
            throw err;
          }
          if (err instanceof StaleKeepAliveSocketError) {
            if (!staleSocketRetried && !this.closed) {
              staleSocketRetried = true;
              attempt -= 1;
              continue;
            }
            throw err.originalError;
          }
          const is503 = err instanceof LlamaServerHttpError && err.statusCode === 503;
          if (!is503 || attempt >= effectiveMaxRetries || this.closed) {
            throw err;
          }
          const expDelay = Math.min(this.retryMaxDelayMs, this.retryBaseDelayMs * 2 ** attempt);
          const jitteredDelay = this.retryJitter
            ? Math.max(1, Math.round(expDelay * (0.5 + Math.random() * 0.5)))
            : expDelay;
          const retryAfterMs = err.retryAfterMs;
          const targetDelay =
            retryAfterMs !== undefined && retryAfterMs > 0
              ? Math.min(this.retryMaxDelayMs, Math.max(jitteredDelay, retryAfterMs))
              : jitteredDelay;
          const remainingAfter = deadline - Date.now();
          if (remainingAfter <= 1) {
            throw err;
          }
          const sleepMs = Math.min(targetDelay, remainingAfter - 1);
          await this.waitWithCloseAbort(sleepMs, signal);
        }
      }

      throw new Error(`Request to ${this.backendLabel} (${method} ${fullPath}) exhausted retries.`);
    } catch (finalErr) {
      this.recordCircuitFailure(finalErr, wasHalfOpenProbe);
      throw finalErr;
    }
  }

  private executeSingleRawRequest(
    method: 'GET' | 'POST',
    fullPath: string,
    bodyBuffer: Buffer | undefined,
    timeoutMs: number,
    acceptHeader: string,
    signal?: AbortSignal,
  ): Promise<{ readonly statusCode: number; readonly bodyText: string }> {
    if (signal?.aborted) {
      return Promise.reject(createAbortError(signal, `${this.backendLabel} (${method} ${fullPath})`));
    }

    const safeCustomHeaders: Record<string, string> = {};
    if (this.customHeaders !== undefined) {
      for (const [k, v] of Object.entries(this.customHeaders)) {
        const lower = k.toLowerCase();
        if (
          !isForbiddenCustomHeaderName(lower) &&
          lower !== 'accept' &&
          lower !== 'content-type' &&
          lower !== 'content-length'
        ) {
          safeCustomHeaders[k] = v;
        }
      }
    }
    const headers: Record<string, string | number> = {
      ...safeCustomHeaders,
      Accept: acceptHeader,
    };
    const traceCtx = getActiveTraceContext();
    if (traceCtx !== undefined) {
      if (headers.traceparent === undefined && headers.Traceparent === undefined) {
        headers.traceparent = traceCtx.traceparent;
      }
      if (
        traceCtx.tracestate !== undefined &&
        headers.tracestate === undefined &&
        headers.Tracestate === undefined
      ) {
        headers.tracestate = traceCtx.tracestate;
      }
    }
    if (bodyBuffer !== undefined) {
      headers['Content-Type'] = 'application/json; charset=utf-8';
      headers['Content-Length'] = bodyBuffer.byteLength;
    }

    const isHttps = this.httpTarget?.isHttps === true;

    let abortListener: (() => void) | undefined;
    let deadlineTimer: ReturnType<typeof setTimeout> | undefined;
    const cleanupResources = (): void => {
      if (deadlineTimer !== undefined) {
        clearTimeout(deadlineTimer);
        deadlineTimer = undefined;
      }
      if (abortListener !== undefined && signal !== undefined) {
        signal.removeEventListener('abort', abortListener);
        abortListener = undefined;
      }
    };

    const rawPromise = new Promise<{ readonly statusCode: number; readonly bodyText: string }>(
      (resolve, reject) => {
        let settled = false;
        let responseReceived = false;
        let socketReused = false;
        let req: http.ClientRequest | undefined;
        let activeRes: http.IncomingMessage | undefined;

        const fail = (err: Error): void => {
          if (settled) {
            return;
          }
          settled = true;
          cleanupResources();
          reject(err);
        };
        const succeed = (value: { readonly statusCode: number; readonly bodyText: string }): void => {
          if (settled) {
            return;
          }
          settled = true;
          cleanupResources();
          resolve(value);
        };

        const makeTooLargeError = (observedBytes: number): Error => {
          const err = new Error(
            `Response from ${this.backendLabel} (${method} ${fullPath}) exceeded maxResponseBytes (${observedBytes} > ${this.maxResponseBytes}).`,
          ) as Error & { code?: string };
          err.code = 'ERR_RESPONSE_TOO_LARGE';
          return err;
        };

        const makeTimeoutError = (): Error => {
          const timeoutErr = new Error(
            `Request to ${this.backendLabel} (${method} ${fullPath}) timed out after ${timeoutMs} ms.`,
          ) as Error & { code?: string };
          timeoutErr.code = 'ERR_REQUEST_TIMEOUT';
          return timeoutErr;
        };

        // Total wall-clock deadline cap defeating slow-trickle responses (unlike socket inactivity timeout alone)
        deadlineTimer = setTimeout(() => {
          const timeoutErr = makeTimeoutError();
          fail(timeoutErr);
          if (activeRes !== undefined && !activeRes.destroyed) {
            activeRes.destroy(timeoutErr);
          }
          if (req !== undefined && !req.destroyed) {
            req.destroy(timeoutErr);
          }
        }, timeoutMs);
        deadlineTimer.unref?.();

        const handleResponse = (res: http.IncomingMessage): void => {
          activeRes = res;
          responseReceived = true;
          const contentLenHeader = res.headers['content-length'];
          if (typeof contentLenHeader === 'string' && /^\d+$/.test(contentLenHeader.trim())) {
            const declaredLen = Number(contentLenHeader.trim());
            if (declaredLen > this.maxResponseBytes) {
              fail(makeTooLargeError(declaredLen));
              res.destroy();
              req?.destroy();
              return;
            }
          }

          const chunks: Buffer[] = [];
          let receivedBytes = 0;
          res.on('data', (chunk: Buffer | string) => {
            if (settled) {
              return;
            }
            const buf = typeof chunk === 'string' ? Buffer.from(chunk, 'utf8') : chunk;
            receivedBytes += buf.byteLength;
            if (receivedBytes > this.maxResponseBytes) {
              fail(makeTooLargeError(receivedBytes));
              res.destroy();
              req?.destroy();
              return;
            }
            chunks.push(buf);
          });
          res.on('error', (err) => {
            fail(err instanceof Error ? err : new Error(String(err)));
          });
          res.on('end', () => {
            if (settled) {
              return;
            }
            const statusCode = res.statusCode ?? 0;
            const text = Buffer.concat(chunks).toString('utf8');
            if (statusCode < 200 || statusCode >= 300) {
              const retryAfterMs = parseRetryAfterHeaderMs(res.headers['retry-after']);
              fail(
                new LlamaServerHttpError(
                  statusCode,
                  fullPath,
                  text,
                  this.backendLabel,
                  retryAfterMs,
                ),
              );
              return;
            }
            succeed({ statusCode, bodyText: text });
          });
        };

        req = isHttps
          ? https.request(
              {
                hostname: this.httpTarget!.bareHost,
                port: this.httpTarget!.port,
                path: fullPath,
                method,
                headers,
                agent: this.agent as https.Agent,
                ...(this.safeLookup !== undefined ? { lookup: this.safeLookup as net.LookupFunction } : {}),
              },
              handleResponse,
            )
          : http.request(
              this.socketPath !== undefined
                ? {
                    socketPath: this.socketPath,
                    path: fullPath,
                    method,
                    headers,
                    agent: this.agent as http.Agent,
                  }
                : {
                    hostname: this.httpTarget!.bareHost,
                    port: this.httpTarget!.port,
                    path: fullPath,
                    method,
                    headers,
                    agent: this.agent as http.Agent,
                    ...(this.safeLookup !== undefined ? { lookup: this.safeLookup as net.LookupFunction } : {}),
                  },
              handleResponse,
            );

        req.setTimeout(timeoutMs, () => {
          const timeoutErr = makeTimeoutError();
          req?.destroy(timeoutErr);
        });

        req.on('socket', () => {
          if (req?.reusedSocket) {
            socketReused = true;
          }
        });

        req.on('error', (err) => {
          const normalized = err instanceof Error ? err : new Error(String(err));
          if (
            !signal?.aborted &&
            !responseReceived &&
            (socketReused || req?.reusedSocket) &&
            isRetryableStaleSocketError(normalized)
          ) {
            fail(new StaleKeepAliveSocketError(normalized));
            return;
          }
          fail(normalized);
        });

        if (signal !== undefined) {
          abortListener = (): void => {
            const abortErr = createAbortError(signal, `${this.backendLabel} (${method} ${fullPath})`);
            fail(abortErr);
            if (activeRes !== undefined && !activeRes.destroyed) {
              activeRes.destroy(abortErr);
            }
            if (req !== undefined && !req.destroyed) {
              req.destroy(abortErr);
            }
          };
          signal.addEventListener('abort', abortListener, { once: true });
          if (signal.aborted) {
            abortListener();
            return;
          }
        }

        if (bodyBuffer !== undefined) {
          req.write(bodyBuffer);
        }
        req.end();
      },
    );
    return rawPromise.finally(cleanupResources);
  }
}
