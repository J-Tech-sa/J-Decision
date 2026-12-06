import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { getEventListeners } from 'node:events';
import http from 'node:http';
import https from 'node:https';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  DEFAULT_MAX_RESPONSE_BYTES,
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  WanEgressForbiddenError,
  createSafeLocalLookup,
  validateBindHost,
  validateLocalHost,
  validateResolvedIpAddress,
} from '../src/uds-http-client.ts';

async function startHttpServer(
  handler: http.RequestListener,
  listenTarget: { readonly host: string; readonly port: number } | { readonly socketPath: string },
): Promise<{ readonly server: http.Server; readonly baseUrl?: string; readonly socketPath?: string }> {
  const server = http.createServer(handler);
  await new Promise<void>((resolve, reject) => {
    server.once('error', reject);
    if ('socketPath' in listenTarget) {
      server.listen(listenTarget.socketPath, () => {
        server.off('error', reject);
        resolve();
      });
    } else {
      server.listen(listenTarget.port, listenTarget.host, () => {
        server.off('error', reject);
        resolve();
      });
    }
  });

  if ('socketPath' in listenTarget) {
    return { server, socketPath: listenTarget.socketPath };
  }
  const addr = server.address();
  if (addr === null || typeof addr === 'string') {
    throw new Error('Unexpected server address');
  }
  const hostPart = addr.family === 'IPv6' ? `[${addr.address}]` : addr.address;
  return { server, baseUrl: `http://${hostPart}:${addr.port}` };
}

async function closeServer(server: http.Server): Promise<void> {
  await new Promise<void>((resolve) => {
    server.close(() => resolve());
  });
}

describe('LlamaUdsHttpClient', () => {
  it('communicates over loopback HTTP (127.0.0.1:0) with persistent keep-alive agent', async () => {
    const receivedPaths: string[] = [];
    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        receivedPaths.push(`${req.method ?? ''} ${req.url ?? ''}`);
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          if (req.url === '/health') {
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ status: 'ok' }));
            return;
          }
          if (req.url === '/completion') {
            const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { prompt: string };
            res.writeHead(200, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ echoedPrompt: body.prompt }));
            return;
          }
          res.writeHead(404, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'not found' }));
        });
      },
      { host: '127.0.0.1', port: 0 },
    );

    const client = new LlamaUdsHttpClient({ baseUrl: baseUrl! });
    try {
      assert.equal(client.transportMode, 'loopback');
      const health = await client.getJson<{ status: string }>('/health');
      assert.deepEqual(health, { status: 'ok' });

      const comp = await client.postJson<{ echoedPrompt: string }>('/completion', {
        prompt: 'مرحبا بالعالم',
      });
      assert.equal(comp.echoedPrompt, 'مرحبا بالعالم');
      assert.deepEqual(receivedPaths, ['GET /health', 'POST /completion']);
    } finally {
      await client.close();
      await closeServer(server);
    }
  });

  it('communicates over a POSIX Unix Domain Socket in os.tmpdir()', async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-uds-'));
    const sockPath = path.join(tmpDir, 'llama.sock');

    const { server } = await startHttpServer(
      (req, res) => {
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              transport: 'uds',
              method: req.method,
              path: req.url,
              bodySize: Buffer.concat(chunks).byteLength,
            }),
          );
        });
      },
      { socketPath: sockPath },
    );

    const client = new LlamaUdsHttpClient({ socketPath: sockPath });
    try {
      assert.equal(client.transportMode, 'uds');
      const res = await client.postJson<{ transport: string; method: string; path: string; bodySize: number }>(
        '/completion',
        { hello: 'world' },
      );
      assert.equal(res.transport, 'uds');
      assert.equal(res.method, 'POST');
      assert.equal(res.path, '/completion');
      assert.ok(res.bodySize > 0);
    } finally {
      await client.close();
      await closeServer(server);
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('rejects public WAN hosts and non-loopback hosts by default with WanEgressForbiddenError', () => {
    const forbiddenByDefault = [
      'https://api.openai.com/v1',
      'http://8.8.8.8:8080',
      'http://192.168.1.50:8080',
      'http://10.0.0.12:8080',
      'http://172.16.0.5:8080',
      'http://inference.local:8080',
      'http://0.0.0.0:8080',
      'http://169.254.169.254:80',
    ];

    for (const url of forbiddenByDefault) {
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: url }),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
        `Expected WanEgressForbiddenError for ${url}`,
      );
    }
  });

  it('allows RFC1918 and .local only when allowLanLoopbackOverride is true, still rejecting public WAN', () => {
    const allowedLan = [
      'http://10.20.30.40:43180',
      'http://192.168.100.5:43180',
      'http://172.16.0.1:43180',
      'http://172.31.255.254:43180',
      'http://gpu-box.local:43180',
    ];

    for (const url of allowedLan) {
      const client = new LlamaUdsHttpClient({ baseUrl: url, allowLanLoopbackOverride: true });
      assert.equal(client.transportMode, 'lan');
      void client.close();
    }

    assert.equal(validateLocalHost('localhost').mode, 'loopback');
    assert.equal(validateLocalHost('127.0.0.1').mode, 'loopback');
    assert.equal(validateLocalHost('[::1]').mode, 'loopback');

    const stillForbidden = [
      'http://8.8.8.8:8080',
      'http://api.example.com:8080',
      'http://172.32.0.1:8080',
      'http://169.254.169.254:80',
      'http://0.0.0.0:8080',
    ];
    for (const url of stillForbidden) {
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: url, allowLanLoopbackOverride: true }),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
      );
    }
  });

  it('throws LlamaServerHttpError on non-2xx responses and fails closed on malformed JSON', async () => {
    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        if (req.url === '/not-implemented') {
          res.writeHead(501, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'unsupported' }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end('{not-json');
      },
      { host: '127.0.0.1', port: 0 },
    );

    const client = new LlamaUdsHttpClient({ baseUrl: baseUrl! });
    try {
      await assert.rejects(
        () => client.postJson('/not-implemented', {}),
        (err: unknown) => err instanceof LlamaServerHttpError && err.statusCode === 501,
      );
      await assert.rejects(() => client.getJson('/bad-json'), /Malformed JSON/);
    } finally {
      await client.close();
      await closeServer(server);
    }
  });

  it('supports https: loopback with custom TLS CA pinning and rejects unpinned or non-http/https protocols', async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-tls-'));
    const keyPath = path.join(tmpDir, 'server.key');
    const certPath = path.join(tmpDir, 'server.crt');

    execFileSync(
      'openssl',
      [
        'req',
        '-x509',
        '-newkey',
        'rsa:2048',
        '-nodes',
        '-keyout',
        keyPath,
        '-out',
        certPath,
        '-days',
        '1',
        '-subj',
        '/CN=127.0.0.1',
        '-addext',
        'subjectAltName=IP:127.0.0.1,DNS:localhost',
      ],
      { stdio: 'pipe' },
    );

    const key = await fs.readFile(keyPath);
    const cert = await fs.readFile(certPath);
    const tlsServer = https.createServer({ key, cert }, (req, res) => {
      if (req.url === '/health') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok', tls: true }));
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => tlsServer.listen(0, '127.0.0.1', resolve));
    const addr = tlsServer.address() as { port: number };
    const httpsUrl = `https://127.0.0.1:${addr.port}`;

    const pinnedClient = new LlamaUdsHttpClient({
      baseUrl: httpsUrl,
      tls: { ca: cert, rejectUnauthorized: true },
    });
    const unpinnedClient = new LlamaUdsHttpClient({
      baseUrl: httpsUrl,
      tls: { rejectUnauthorized: true },
    });

    try {
      assert.equal(pinnedClient.transportMode, 'loopback');
      const health = await pinnedClient.getJson<{ status: string; tls: boolean }>('/health');
      assert.deepEqual(health, { status: 'ok', tls: true });

      // Untrusted self-signed cert fails closed when ca is omitted
      await assert.rejects(() => unpinnedClient.getJson('/health'));

      // WAN https host still throws WanEgressForbiddenError before protocol/TLS checks
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: 'https://api.example.com:443' }),
        WanEgressForbiddenError,
      );

      // Non-http(s) protocol throws unsupported protocol error
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: 'ftp://127.0.0.1:2121' }),
        /Unsupported protocol/,
      );
    } finally {
      await pinnedClient.close();
      await unpinnedClient.close();
      await new Promise<void>((resolve) => tlsServer.close(() => resolve()));
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('retries HTTP 503 with bounded exponential backoff, never retries 4xx/500/501/502/504, and respects maxRetries: 0', async () => {
    let calls = 0;
    let statusQueue: number[] = [];

    const { server, baseUrl } = await startHttpServer(
      (_req, res) => {
        calls += 1;
        const code = statusQueue.shift() ?? 200;
        if (code !== 200) {
          res.writeHead(code, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: `err_${code}` }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, calls }));
      },
      { host: '127.0.0.1', port: 0 },
    );

    const retryClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      retryOn503: { maxRetries: 2, baseDelayMs: 5, maxDelayMs: 20 },
    });
    const noRetryClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      retryOn503: { maxRetries: 0 },
    });

    try {
      // Two 503s followed by 200 succeeds on attempt 3
      calls = 0;
      statusQueue = [503, 503, 200];
      const okRes = await retryClient.getJson<{ ok: boolean; calls: number }>('/health');
      assert.equal(okRes.ok, true);
      assert.equal(calls, 3);

      // Persistent 503 exhausts maxRetries=2 (3 attempts total) and throws LlamaServerHttpError(503)
      calls = 0;
      statusQueue = [503, 503, 503, 503];
      await assert.rejects(
        () => retryClient.getJson('/health'),
        (err: unknown) => err instanceof LlamaServerHttpError && err.statusCode === 503,
      );
      assert.equal(calls, 3);

      // maxRetries: 0 fails immediately on single 503 without retrying
      calls = 0;
      statusQueue = [503, 200];
      await assert.rejects(
        () => noRetryClient.getJson('/health'),
        (err: unknown) => err instanceof LlamaServerHttpError && err.statusCode === 503,
      );
      assert.equal(calls, 1);

      // Non-503 errors (400, 500, 501, 502, 504) are never retried
      for (const nonRetryStatus of [400, 500, 501, 502, 504]) {
        calls = 0;
        statusQueue = [nonRetryStatus, 200];
        await assert.rejects(
          () => retryClient.getJson('/health'),
          (err: unknown) => err instanceof LlamaServerHttpError && err.statusCode === nonRetryStatus,
        );
        assert.equal(calls, 1, `Expected zero retries for HTTP ${nonRetryStatus}`);
      }
    } finally {
      await retryClient.close();
      await noRetryClient.close();
      await closeServer(server);
    }
  });

  it('validates custom HTTP headers against RFC 7230 token names and CRLF/NUL injection', async () => {
    const seenHeaders: Array<http.IncomingHttpHeaders> = [];
    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        seenHeaders.push(req.headers);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      },
      { host: '127.0.0.1', port: 0 },
    );

    const validClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      headers: {
        Authorization: 'Bearer local-secret',
        'X-Custom_Token.1': 'value-ok',
      },
    });
    try {
      const resp = await validClient.getJson<{ ok: boolean }>('/health');
      assert.equal(resp.ok, true);
      assert.equal(seenHeaders[0]?.authorization, 'Bearer local-secret');
      assert.equal(seenHeaders[0]?.['x-custom_token.1'], 'value-ok');

      for (const badName of ['', 'Bad Name', 'X-Bad:Header', 'X-CRLF\r\n', 'A/B']) {
        assert.throws(
          () => new LlamaUdsHttpClient({ baseUrl: baseUrl!, headers: { [badName]: 'ok' } }),
          /Invalid HTTP header name/,
        );
      }

      for (const badVal of ['val\r\ninjected: 1', 'val\ninjected', 'val\r', 'val\0']) {
        assert.throws(
          () => new LlamaUdsHttpClient({ baseUrl: baseUrl!, headers: { 'X-Test': badVal } }),
          /Invalid HTTP header value/,
        );
      }

      assert.throws(
        () =>
          new LlamaUdsHttpClient({
            baseUrl: baseUrl!,
            headers: { 'X-Test': 123 as unknown as string },
          }),
        /Invalid HTTP header value/,
      );
    } finally {
      await validClient.close();
      await closeServer(server);
    }
  });

  it('re-validates DNS-resolved IPs (IPv4/IPv6/link-local/CGNAT/mapped) before TCP connect', async () => {
    // Direct validateResolvedIpAddress checks
    validateResolvedIpAddress('127.0.0.1', false, 'localhost');
    validateResolvedIpAddress('127.0.5.9', false, 'localhost');
    validateResolvedIpAddress('::1', false, 'localhost');
    validateResolvedIpAddress('[0:0:0:0:0:0:0:1]', false, 'localhost');
    validateResolvedIpAddress('::ffff:127.0.0.1', false, 'localhost');
    validateResolvedIpAddress('10.1.2.3', true, 'lan.local');
    validateResolvedIpAddress('192.168.10.20', true, 'lan.local');
    validateResolvedIpAddress('172.16.0.1', true, 'lan.local');
    validateResolvedIpAddress('172.31.255.254', true, 'lan.local');
    validateResolvedIpAddress('fc00::1', true, 'lan.local');
    validateResolvedIpAddress('fd12:3456:789a::1', true, 'lan.local');
    validateResolvedIpAddress('::ffff:192.168.1.10', true, 'lan.local');

    assert.throws(() => validateResolvedIpAddress('10.1.2.3', false, 'lan.local'), WanEgressForbiddenError);
    assert.throws(() => validateResolvedIpAddress('fc00::1', false, 'lan.local'), WanEgressForbiddenError);
    assert.throws(
      () => validateResolvedIpAddress('::ffff:10.1.2.3', false, 'lan.local'),
      WanEgressForbiddenError,
    );

    const alwaysForbiddenIps = [
      '169.254.169.254',
      '0.0.0.0',
      '100.64.0.1',
      '172.15.255.254',
      '172.32.0.1',
      '8.8.8.8',
      'fe80::1%eth0',
      'febf::abcd',
      '::',
      '::ffff:169.254.169.254',
      '::ffff:8.8.8.8',
      '2001:4860:4860::8888',
      'not-an-ip',
    ];
    for (const ip of alwaysForbiddenIps) {
      assert.throws(
        () => validateResolvedIpAddress(ip, true, 'gpu-box.local'),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
        `Expected WanEgressForbiddenError for IP ${ip}`,
      );
    }

    // createSafeLocalLookup handles both all:true and single-address callbacks
    const rebindAllLookup = createSafeLocalLookup(
      true,
      'gpu-box.local',
      ((_host: string, _opts: unknown, cb: (err: null, addrs: Array<{ address: string; family: number }>) => void) => {
        cb(null, [
          { address: '192.168.1.50', family: 4 },
          { address: '169.254.169.254', family: 4 },
        ]);
      }) as unknown as typeof import('node:dns').lookup,
    );
    await new Promise<void>((resolve) => {
      (rebindAllLookup as (...args: unknown[]) => void)('gpu-box.local', { all: true }, (err: unknown) => {
        assert.ok(err instanceof WanEgressForbiddenError);
        resolve();
      });
    });

    const singleBadLookup = createSafeLocalLookup(
      true,
      'gpu-box.local',
      ((_host: string, _opts: unknown, cb: (err: null, addr: string, family: number) => void) => {
        cb(null, 'fe80::1%eth0', 6);
      }) as unknown as typeof import('node:dns').lookup,
    );
    await new Promise<void>((resolve) => {
      (singleBadLookup as (...args: unknown[]) => void)('gpu-box.local', {}, (err: unknown) => {
        assert.ok(err instanceof WanEgressForbiddenError);
        resolve();
      });
    });

    // Live LlamaUdsHttpClient fails BEFORE TCP connect when .local resolves to non-local IP
    const { server, baseUrl } = await startHttpServer(
      (_req, res) => {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      },
      { host: '127.0.0.1', port: 0 },
    );
    const port = new URL(baseUrl!).port;

    const blockedLocalClient = new LlamaUdsHttpClient({
      baseUrl: `http://rebind.local:${port}`,
      allowLanLoopbackOverride: true,
      lookup: ((_host: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        if (opts?.all) {
          cb(null, [{ address: '8.8.8.8', family: 4 }]);
        } else {
          cb(null, '8.8.8.8', 4);
        }
      }) as unknown as typeof import('node:dns').lookup,
    });

    const allowedLocalClient = new LlamaUdsHttpClient({
      baseUrl: `http://valid-mdns.local:${port}`,
      allowLanLoopbackOverride: true,
      lookup: ((_host: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        if (opts?.all) {
          cb(null, [{ address: '127.0.0.1', family: 4 }]);
        } else {
          cb(null, '127.0.0.1', 4);
        }
      }) as unknown as typeof import('node:dns').lookup,
    });

    try {
      await assert.rejects(
        () => blockedLocalClient.getJson('/health'),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
      );
      const ok = await allowedLocalClient.getJson<{ ok: boolean }>('/health');
      assert.equal(ok.ok, true);
    } finally {
      await blockedLocalClient.close();
      await allowedLocalClient.close();
      await closeServer(server);
    }
  });

  it('splits bind-host validation (0.0.0.0/:: behind allowBindAll) from egress, allows Compose/host.docker.internal with DNS gate, and tags backendLabel on HTTP errors', async () => {
    assert.throws(() => validateBindHost('0.0.0.0', false), WanEgressForbiddenError);
    assert.throws(() => validateBindHost('::', false), WanEgressForbiddenError);
    assert.equal(validateBindHost('0.0.0.0', true).mode, 'lan');
    assert.equal(validateBindHost('::', true).mode, 'lan');

    // Egress validateLocalHost never allows 0.0.0.0, ::, numeric, or hex IP encodings
    for (const forbidden of ['0.0.0.0', '::', '2130706433', '0x7f000001']) {
      assert.throws(() => validateLocalHost(forbidden, true), WanEgressForbiddenError);
    }

    assert.equal(validateLocalHost('vllm', true).bareHost, 'vllm');
    assert.equal(validateLocalHost('host.docker.internal', true).bareHost, 'host.docker.internal');
    assert.equal(validateLocalHost('fd00::1', true).bareHost, 'fd00::1');

    const { server, baseUrl } = await startHttpServer(
      (_req, res) => {
        res.writeHead(422, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'invalid prompt' }));
      },
      { host: '127.0.0.1', port: 0 },
    );
    const port = new URL(baseUrl!).port;
    const composeClient = new LlamaUdsHttpClient({
      baseUrl: `http://vllm:${port}`,
      allowLanLoopbackOverride: true,
      backendLabel: 'vLLM',
      lookup: ((_host: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        if (opts?.all) {
          cb(null, [{ address: '172.18.0.5', family: 4 }]);
        } else {
          cb(null, '172.18.0.5', 4);
        }
      }) as unknown as typeof import('node:dns').lookup,
    });
    const rebindComposeClient = new LlamaUdsHttpClient({
      baseUrl: `http://vllm:${port}`,
      allowLanLoopbackOverride: true,
      lookup: ((_host: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        if (opts?.all) {
          cb(null, [{ address: '8.8.4.4', family: 4 }]);
        } else {
          cb(null, '8.8.4.4', 4);
        }
      }) as unknown as typeof import('node:dns').lookup,
    });
    const directPortClient = new LlamaUdsHttpClient({
      baseUrl: `http://127.0.0.1:${port}`,
      backendLabel: 'vLLM',
    });

    try {
      assert.equal(typeof composeClient, 'object');
      await assert.rejects(() => rebindComposeClient.getJson('/v1/models'), WanEgressForbiddenError);
      await assert.rejects(
        () => directPortClient.postJson('/v1/completions', { prompt: 'x' }),
        (err: unknown) =>
          err instanceof LlamaServerHttpError &&
          err.backendLabel === 'vLLM' &&
          err.message.startsWith('vLLM HTTP 422'),
      );
    } finally {
      await composeClient.close();
      await rebindComposeClient.close();
      await directPortClient.close();
      await closeServer(server);
    }
  });

  it('retries once transparently on a stale reused keep-alive socket and bounds consecutive socket failures', async () => {
    let requestNumber = 0;
    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        requestNumber += 1;
        // Simulate server closing idle keep-alive socket right as reused request 2 arrives (before headers).
        if (requestNumber === 2) {
          req.socket.destroy();
          return;
        }
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: true, requestNumber }));
        });
      },
      { host: '127.0.0.1', port: 0 },
    );

    const client = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      retryOn503: { maxRetries: 0 },
    });

    try {
      const first = await client.postJson<{ ok: boolean; requestNumber: number }>('/ping', { n: 1 });
      assert.deepEqual(first, { ok: true, requestNumber: 1 });

      // Second logical call reuses keep-alive socket -> server destroys pre-header -> transparent single retry succeeds on req #3.
      const second = await client.postJson<{ ok: boolean; requestNumber: number }>('/ping', { n: 2 });
      assert.deepEqual(second, { ok: true, requestNumber: 3 });
    } finally {
      await client.close();
      await closeServer(server);
    }

    // Also verify bounded retry: if both request 2 (reused) and request 3 (fresh) reset before headers, caller sees rejection.
    let failCount = 0;
    const failing = await startHttpServer(
      (req, res) => {
        failCount += 1;
        if (failCount >= 2) {
          req.socket.destroy();
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true, failCount }));
      },
      { host: '127.0.0.1', port: 0 },
    );
    const boundedClient = new LlamaUdsHttpClient({
      baseUrl: failing.baseUrl!,
      retryOn503: { maxRetries: 2, baseDelayMs: 1, maxDelayMs: 2 },
    });

    try {
      await boundedClient.getJson('/warmup');
      await assert.rejects(() => boundedClient.getJson('/reset'), /socket hang up|ECONNRESET|EPIPE/i);
      assert.equal(failCount, 3);
    } finally {
      await boundedClient.close();
      await closeServer(failing.server);
    }
  });

  it('blocks AWS EC2 IPv6 IMDS (fd00:ec2::/32) pre/post-DNS even with allowLanLoopbackOverride', () => {
    for (const imdsIp of ['fd00:ec2::254', '[fd00:ec2::254]', 'fd00:ec2::253', 'fd00:ec2::123', 'FD00:EC2:0:1::1']) {
      assert.throws(() => validateLocalHost(imdsIp, true), WanEgressForbiddenError);
      assert.throws(() => validateBindHost(imdsIp, true), WanEgressForbiddenError);
      assert.throws(() => validateResolvedIpAddress(imdsIp, true, 'imds.local'), WanEgressForbiddenError);
      assert.throws(
        () =>
          new LlamaUdsHttpClient({
            baseUrl: `http://${imdsIp.startsWith('[') ? imdsIp : `[${imdsIp}]`}/latest/meta-data/`,
            allowLanLoopbackOverride: true,
          }),
        WanEgressForbiddenError,
      );
    }

    // Benign RFC4193 IPv6 ULA outside fd00:ec2::/32 remains allowed under allowLanLoopbackOverride: true
    assert.equal(validateLocalHost('[fd12:3456:789a::1]', true).mode, 'lan');
    assert.doesNotThrow(() => validateResolvedIpAddress('fd12:3456:789a::1', true, 'ula.local'));
  });

  it('rejects forbidden hop-by-hop/framing headers, C0/DEL control chars, and enforces maxResponseBytes', async () => {
    assert.equal(DEFAULT_MAX_RESPONSE_BYTES, 16 * 1024 * 1024);

    for (const badHeader of [
      'Host',
      'host',
      'Content-Length',
      'Connection',
      'Content-Type',
      'Transfer-Encoding',
      'TE',
      'Upgrade',
      'Proxy-Authorization',
      'proxy-connection',
    ]) {
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: 'http://127.0.0.1:8080', headers: { [badHeader]: 'evil' } }),
        /Forbidden HTTP header name/,
      );
    }

    for (const badCtrl of ['val\x01x', 'val\x08x', 'val\x0bx', 'val\x1bx', 'val\x7fx']) {
      assert.throws(
        () => new LlamaUdsHttpClient({ baseUrl: 'http://127.0.0.1:8080', headers: { 'X-Trace': badCtrl } }),
        /Invalid HTTP header value/,
      );
    }
    assert.doesNotThrow(() => {
      const c = new LlamaUdsHttpClient({ baseUrl: 'http://127.0.0.1:8080', headers: { 'X-Tab': 'ok\tval' } });
      return c.close();
    });

    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        if (req.url === '/declared-oversize') {
          const payload = JSON.stringify({ data: 'x'.repeat(512) });
          res.writeHead(200, {
            'Content-Type': 'application/json',
            'Content-Length': String(Buffer.byteLength(payload)),
          });
          res.end(payload);
          return;
        }
        if (req.url === '/chunked-oversize') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.write('{"a":"');
          res.write('y'.repeat(200));
          res.end('"}');
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      },
      { host: '127.0.0.1', port: 0 },
    );

    const cappedClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      maxResponseBytes: 128,
      retryOn503: { maxRetries: 0 },
    });

    try {
      const ok = await cappedClient.getJson<{ ok: boolean }>('/ok');
      assert.equal(ok.ok, true);

      await assert.rejects(
        () => cappedClient.getJson('/declared-oversize'),
        (err: unknown) => (err as Error & { code?: string }).code === 'ERR_RESPONSE_TOO_LARGE',
      );
      await assert.rejects(
        () => cappedClient.getJson('/chunked-oversize'),
        (err: unknown) => (err as Error & { code?: string }).code === 'ERR_RESPONSE_TOO_LARGE',
      );

      // P1 #10 retry deadline timeout sets stable err.code === 'ERR_REQUEST_TIMEOUT'
      const slowRetrySrv = await startHttpServer(
        async (_req, res) => {
          await new Promise((r) => setTimeout(r, 45));
          res.writeHead(503, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: { message: 'busy' } }));
        },
        { host: '127.0.0.1', port: 0 },
      );
      const retryDeadlineClient = new LlamaUdsHttpClient({
        baseUrl: slowRetrySrv.baseUrl!,
        defaultTimeoutMs: 85,
        retryOn503: { maxRetries: 4, baseDelayMs: 35, maxDelayMs: 50 },
      });
      try {
        await assert.rejects(
          () => retryDeadlineClient.getJson('/slow-503'),
          (err: unknown) =>
            err instanceof Error &&
            (err as Error & { code?: string }).code === 'ERR_REQUEST_TIMEOUT',
        );
      } finally {
        await retryDeadlineClient.close();
        await closeServer(slowRetrySrv.server);
      }
    } finally {
      await cappedClient.close();
      await closeServer(server);
    }
  });

  it('Wave 5A-5: rejects IPv6 %zone IDs, bare @ userinfo, and deduplicates case-insensitive custom headers', async () => {
    for (const badHost of ['::1%lo', '[::1%lo]', 'fe80::1%eth0']) {
      assert.throws(() => validateLocalHost(badHost, true), WanEgressForbiddenError);
      assert.throws(() => validateBindHost(badHost, true), WanEgressForbiddenError);
    }

    assert.throws(
      () => new LlamaUdsHttpClient({ baseUrl: 'http://@127.0.0.1:8080' }),
      WanEgressForbiddenError,
    );
    assert.throws(
      () => new LlamaUdsHttpClient({ baseUrl: 'http://[::1%25lo]:8080', allowLanLoopbackOverride: true }),
      WanEgressForbiddenError,
    );

    const seenHeaders: Array<readonly string[]> = [];
    const { server, baseUrl } = await startHttpServer(
      (req, res) => {
        seenHeaders.push(req.rawHeaders);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
      },
      { host: '127.0.0.1', port: 0 },
    );
    const dedupClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      headers: {
        'X-Trace': 'first-value',
        'x-trace': 'second-value',
        accept: 'text/plain',
      },
    });
    try {
      await dedupClient.getJson('/headers-check');
      const raw = seenHeaders[0] ?? [];
      const traceVals: string[] = [];
      const acceptVals: string[] = [];
      for (let i = 0; i < raw.length; i += 2) {
        const key = raw[i]?.toLowerCase();
        const val = raw[i + 1] ?? '';
        if (key === 'x-trace') {
          traceVals.push(val);
        } else if (key === 'accept') {
          acceptVals.push(val);
        }
      }
      assert.deepEqual(traceVals, ['second-value']);
      assert.deepEqual(acceptVals, ['application/json']);
    } finally {
      await dedupClient.close();
      await closeServer(server);
    }
  });

  it('Wave 5C-1: getOk() and checkHealth() accept empty 200 OK (vLLM /health) and JSON 200 OK while failing closed on 503/unreachable', async () => {
    let mode: 'empty_200' | 'json_200' | 'text_204' | 'fail_503' = 'empty_200';
    const { server, baseUrl } = await startHttpServer(
      (_req, res) => {
        if (mode === 'empty_200') {
          res.writeHead(200, { 'Content-Length': '0' });
          res.end();
          return;
        }
        if (mode === 'json_200') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ status: 'ok' }));
          return;
        }
        if (mode === 'text_204') {
          res.writeHead(204);
          res.end();
          return;
        }
        res.writeHead(503, { 'Content-Type': 'text/plain' });
        res.end('loading');
      },
      { host: '127.0.0.1', port: 0 },
    );
    const client = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      retryOn503: { maxRetries: 0 },
    });
    try {
      assert.equal(await client.getOk('/health'), true);
      assert.equal(await client.checkHealth('/health'), true);
      await assert.rejects(() => client.getJson('/health'), /Empty JSON response/);

      mode = 'json_200';
      assert.equal(await client.getOk('/health'), true);
      assert.equal(await client.checkHealth('/health'), true);

      mode = 'text_204';
      assert.equal(await client.getOk('/health'), true);
      assert.equal(await client.checkHealth('/health'), true);

      mode = 'fail_503';
      assert.equal(await client.checkHealth('/health'), false);
      await assert.rejects(
        () => client.getOk('/health'),
        (err: unknown) => err instanceof LlamaServerHttpError && err.statusCode === 503,
      );
    } finally {
      await closeServer(server);
    }
    // Unreachable port returns false on checkHealth() without throwing
    assert.equal(await client.checkHealth('/health'), false);
    await client.close();
  });

  it('Wave 6.5B: mid-flight AbortSignal destroys active HTTP/UDS sockets, cancels 503 backoff, and leaks zero listeners', async () => {
    let seenRequests = 0;
    let serverClosedObserved = 0;
    const activeTimers = new Set<ReturnType<typeof setTimeout>>();

    const slowHandler: http.RequestListener = (req, res) => {
      seenRequests += 1;
      if (req.url === '/fast') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ ok: true }));
        return;
      }
      if (req.url === '/retry-503') {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'busy' }));
        return;
      }
      if (req.url === '/stream-hang') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.write('{"partial":true');
        req.on('close', () => {
          if (!res.writableEnded) {
            serverClosedObserved += 1;
          }
        });
        return;
      }
      const timer = setTimeout(() => {
        activeTimers.delete(timer);
        if (!res.writableEnded && !res.destroyed) {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ ok: true }));
        }
      }, 5_000);
      activeTimers.add(timer);
      req.on('close', () => {
        clearTimeout(timer);
        activeTimers.delete(timer);
        if (!res.writableEnded) {
          serverClosedObserved += 1;
        }
      });
    };

    const { server, baseUrl } = await startHttpServer(slowHandler, { host: '127.0.0.1', port: 0 });
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-abort-uds-'));
    const sockPath = path.join(tmpDir, 'abort.sock');
    const udsSrv = await startHttpServer(slowHandler, { socketPath: sockPath });

    const httpClient = new LlamaUdsHttpClient({
      baseUrl: baseUrl!,
      defaultTimeoutMs: 10_000,
      retryOn503: { maxRetries: 3, baseDelayMs: 2_000, maxDelayMs: 2_000 },
    });
    const udsClient = new LlamaUdsHttpClient({
      socketPath: sockPath,
      defaultTimeoutMs: 10_000,
      retryOn503: { maxRetries: 0 },
    });

    try {
      // 1. Pre-aborted signal rejects immediately without hitting the server
      const preAc = new AbortController();
      preAc.abort('pre-aborted');
      await assert.rejects(
        () => httpClient.postJson('/slow', { ping: 1 }, undefined, preAc.signal),
        (err: unknown) =>
          err instanceof Error &&
          err.name === 'AbortError' &&
          (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
      assert.equal(seenRequests, 0);

      // 2. Mid-flight HTTP abort destroys active socket quickly (< 400ms vs 5000ms server delay)
      const httpAc = new AbortController();
      const tHttp = performance.now();
      const abortTimer = setTimeout(() => httpAc.abort('caller-cancelled-http'), 40);
      await assert.rejects(
        () => httpClient.postJson('/slow', { ping: 2 }, 10_000, httpAc.signal),
        (err: unknown) =>
          err instanceof Error &&
          err.name === 'AbortError' &&
          (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
      clearTimeout(abortTimer);
      assert.ok(performance.now() - tHttp < 400, 'HTTP mid-flight abort must resolve promptly');
      await new Promise((r) => setTimeout(r, 40));
      assert.ok(serverClosedObserved >= 1, 'HTTP server must observe mid-flight socket destruction');
      assert.equal(getEventListeners(httpAc.signal, 'abort').length, 0);

      // 3. Mid-flight streaming body abort destroys active response & socket cleanly
      const streamAc = new AbortController();
      setTimeout(() => streamAc.abort('caller-cancelled-stream'), 40);
      await assert.rejects(
        () => httpClient.getJson('/stream-hang', 10_000, streamAc.signal),
        (err: unknown) =>
          err instanceof Error &&
          err.name === 'AbortError' &&
          (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
      assert.equal(getEventListeners(streamAc.signal, 'abort').length, 0);

      // 4. Mid-flight POSIX UDS abort destroys active UDS socket cleanly
      const udsAc = new AbortController();
      const tUds = performance.now();
      setTimeout(() => udsAc.abort('caller-cancelled-uds'), 40);
      await assert.rejects(
        () => udsClient.postJson('/slow', { ping: 3 }, 10_000, udsAc.signal),
        (err: unknown) =>
          err instanceof Error &&
          err.name === 'AbortError' &&
          (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
      assert.ok(performance.now() - tUds < 400, 'UDS mid-flight abort must resolve promptly');
      assert.equal(getEventListeners(udsAc.signal, 'abort').length, 0);

      // 5. Abort during 503 retry backoff exits immediately without retrying
      const before503 = seenRequests;
      const retryAc = new AbortController();
      const tRetry = performance.now();
      setTimeout(() => retryAc.abort('cancel-during-backoff'), 40);
      await assert.rejects(
        () => httpClient.getJson('/retry-503', 10_000, retryAc.signal),
        (err: unknown) =>
          err instanceof Error &&
          err.name === 'AbortError' &&
          (err as Error & { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
      assert.ok(performance.now() - tRetry < 400);
      assert.equal(seenRequests - before503, 1);
      assert.equal(getEventListeners(retryAc.signal, 'abort').length, 0);

      // 6. Listener leak check across 50 completed requests sharing one persistent AbortController
      const sharedAc = new AbortController();
      for (let i = 0; i < 50; i += 1) {
        const fast = await httpClient.getJson<{ ok: boolean }>('/fast', 5_000, sharedAc.signal);
        assert.equal(fast.ok, true);
      }
      assert.equal(getEventListeners(sharedAc.signal, 'abort').length, 0);
    } finally {
      for (const t of activeTimers) {
        clearTimeout(t);
      }
      await httpClient.close();
      await udsClient.close();
      await closeServer(server);
      await closeServer(udsSrv.server);
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });
});
