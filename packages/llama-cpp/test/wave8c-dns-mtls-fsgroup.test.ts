import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import tls from 'node:tls';
import { describe, it } from 'node:test';
import { createDecisionEngine, type DecisionBackend } from '@j-tech-sa/decision';
import {
  WanEgressForbiddenError,
  createSafeLocalLookup,
  createSystemOneClient,
  createSystemOneServer,
  ensurePrivateSocketDirectory,
  safeChmodSocket,
  safeUnlinkSocket,
  validateAllowedLanDomains,
  validateLocalHost,
} from '../src/index.ts';

function createStubEngine() {
  const backend: DecisionBackend = {
    modelId: 'local-wave8c-stub',
    async scorePass(req) {
      const tokenLogits: Record<string, number> = {};
      req.candidateTokens.forEach((tok, idx) => {
        tokenLogits[tok] = idx === 0 ? 3.2 : -1.5;
      });
      return {
        tokenLogits,
        modelId: 'local-wave8c-stub',
        promptTokens: 16,
        latencyMs: 1,
      };
    },
  };
  return createDecisionEngine({ backend, modelId: 'local-wave8c-stub' });
}

interface GeneratedMtlsFixtures {
  readonly dir: string;
  readonly caCert: Buffer;
  readonly serverCertV1: Buffer;
  readonly serverKeyV1: Buffer;
  readonly serverCertV2: Buffer;
  readonly serverKeyV2: Buffer;
  readonly validClientCert: Buffer;
  readonly validClientKey: Buffer;
  readonly untrustedClientCert: Buffer;
  readonly untrustedClientKey: Buffer;
  readonly expiredClientCert: Buffer;
  readonly expiredClientKey: Buffer;
}

async function generateMtlsFixtures(): Promise<GeneratedMtlsFixtures> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave8c-mtls-'));
  const runSsl = (args: string[]) => execFileSync('openssl', args, { cwd: dir, stdio: 'pipe' });

  // Root CA
  runSsl([
    'req',
    '-x509',
    '-newkey',
    'ec',
    '-pkeyopt',
    'ec_paramgen_curve:prime256v1',
    '-nodes',
    '-keyout',
    'ca.key',
    '-out',
    'ca.crt',
    '-days',
    '2',
    '-subj',
    '/CN=J-Decision-Test-CA',
  ]);

  const extFile = path.join(dir, 'server-ext.cnf');
  await fs.writeFile(
    extFile,
    'subjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n',
    'utf8',
  );
  const clientExtFile = path.join(dir, 'client-ext.cnf');
  await fs.writeFile(clientExtFile, 'extendedKeyUsage=clientAuth\n', 'utf8');

  // Server cert v1 & v2 signed by CA
  for (const ver of ['v1', 'v2']) {
    runSsl([
      'req',
      '-newkey',
      'ec',
      '-pkeyopt',
      'ec_paramgen_curve:prime256v1',
      '-nodes',
      '-keyout',
      `server-${ver}.key`,
      '-out',
      `server-${ver}.csr`,
      '-subj',
      `/CN=127.0.0.1-${ver}`,
    ]);
    runSsl([
      'x509',
      '-req',
      '-in',
      `server-${ver}.csr`,
      '-CA',
      'ca.crt',
      '-CAkey',
      'ca.key',
      '-CAcreateserial',
      '-out',
      `server-${ver}.crt`,
      '-days',
      '2',
      '-extfile',
      extFile,
    ]);
  }

  // Valid client cert signed by CA
  runSsl([
    'req',
    '-newkey',
    'ec',
    '-pkeyopt',
    'ec_paramgen_curve:prime256v1',
    '-nodes',
    '-keyout',
    'client-valid.key',
    '-out',
    'client-valid.csr',
    '-subj',
    '/CN=core-banking-gw',
  ]);
  runSsl([
    'x509',
    '-req',
    '-in',
    'client-valid.csr',
    '-CA',
    'ca.crt',
    '-CAkey',
    'ca.key',
    '-CAcreateserial',
    '-out',
    'client-valid.crt',
    '-days',
    '2',
    '-extfile',
    clientExtFile,
  ]);

  // Untrusted self-signed client cert
  runSsl([
    'req',
    '-x509',
    '-newkey',
    'ec',
    '-pkeyopt',
    'ec_paramgen_curve:prime256v1',
    '-nodes',
    '-keyout',
    'client-untrusted.key',
    '-out',
    'client-untrusted.crt',
    '-days',
    '2',
    '-subj',
    '/CN=rogue-client',
  ]);

  // Expired client cert signed by CA (using openssl ca with past notBefore/notAfter)
  await fs.writeFile(path.join(dir, 'index.txt'), '', 'utf8');
  await fs.writeFile(path.join(dir, 'serial'), '1000\n', 'utf8');
  const caConf = path.join(dir, 'ca.cnf');
  await fs.writeFile(
    caConf,
    [
      '[ca]',
      'default_ca = test_ca',
      '[test_ca]',
      `dir = ${dir}`,
      'database = $dir/index.txt',
      'new_certs_dir = $dir',
      'certificate = $dir/ca.crt',
      'serial = $dir/serial',
      'private_key = $dir/ca.key',
      'default_md = sha256',
      'policy = policy_any',
      'x509_extensions = client_ext',
      '[policy_any]',
      'commonName = supplied',
      '[client_ext]',
      'extendedKeyUsage = clientAuth',
      '',
    ].join('\n'),
    'utf8',
  );
  runSsl([
    'req',
    '-newkey',
    'ec',
    '-pkeyopt',
    'ec_paramgen_curve:prime256v1',
    '-nodes',
    '-keyout',
    'client-expired.key',
    '-out',
    'client-expired.csr',
    '-subj',
    '/CN=expired-gw',
  ]);
  runSsl([
    'ca',
    '-batch',
    '-config',
    caConf,
    '-startdate',
    '20200101000000Z',
    '-enddate',
    '20200102000000Z',
    '-in',
    'client-expired.csr',
    '-out',
    'client-expired.crt',
  ]);

  return {
    dir,
    caCert: await fs.readFile(path.join(dir, 'ca.crt')),
    serverCertV1: await fs.readFile(path.join(dir, 'server-v1.crt')),
    serverKeyV1: await fs.readFile(path.join(dir, 'server-v1.key')),
    serverCertV2: await fs.readFile(path.join(dir, 'server-v2.crt')),
    serverKeyV2: await fs.readFile(path.join(dir, 'server-v2.key')),
    validClientCert: await fs.readFile(path.join(dir, 'client-valid.crt')),
    validClientKey: await fs.readFile(path.join(dir, 'client-valid.key')),
    untrustedClientCert: await fs.readFile(path.join(dir, 'client-untrusted.crt')),
    untrustedClientKey: await fs.readFile(path.join(dir, 'client-untrusted.key')),
    expiredClientCert: await fs.readFile(path.join(dir, 'client-expired.crt')),
    expiredClientKey: await fs.readFile(path.join(dir, 'client-expired.key')),
  };
}

function rawHttpsRequest(
  urlStr: string,
  options: {
    method?: string;
    body?: string;
    ca: Buffer;
    cert?: Buffer;
    key?: Buffer;
    freshConnection?: boolean;
  },
): Promise<{ status: number; body: string; peerCertFp256?: string; tlsProtocol?: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(urlStr);
    const req = https.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: parsed.pathname,
        method: options.method ?? 'GET',
        ca: options.ca,
        ...(options.cert !== undefined ? { cert: options.cert } : {}),
        ...(options.key !== undefined ? { key: options.key } : {}),
        ...(options.freshConnection ? { agent: false } : {}),
        minVersion: 'TLSv1.3',
        rejectUnauthorized: true,
        headers:
          options.body !== undefined
            ? {
                'Content-Type': 'application/json',
                'Content-Length': Buffer.byteLength(options.body),
              }
            : undefined,
      },
      (res) => {
        const chunks: Buffer[] = [];
        const tlsSock = res.socket as tls.TLSSocket;
        const peerCert = tlsSock.getPeerCertificate?.();
        const tlsProtocol = tlsSock.getProtocol?.() ?? undefined;
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () => {
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
            ...(peerCert?.fingerprint256 !== undefined
              ? { peerCertFp256: peerCert.fingerprint256 }
              : {}),
            ...(tlsProtocol !== undefined ? { tlsProtocol } : {}),
          });
        });
      },
    );
    req.on('error', reject);
    if (options.body !== undefined) {
      req.write(options.body);
    }
    req.end();
  });
}

function rawHttpRequest(
  urlStr: string,
  method = 'GET',
): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(urlStr);
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: parsed.pathname,
        method,
      },
      (res) => {
        const chunks: Buffer[] = [];
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
          }),
        );
      },
    );
    req.on('error', reject);
    req.end();
  });
}

describe('Wave 8C: K8s/Bank DNS allowlist, Native TLS 1.3 mTLS, Kubelet split & fsGroup', () => {
  it('enforces suffix-only --allowed-lan-domains and post-DNS all-A/AAAA SSRF checks (mixed [10.x, 8.8.8.8] fails closed)', async () => {
    // Valid internal suffixes pass
    assert.deepEqual(
      validateAllowedLanDomains(['.svc', '.svc.cluster.local', '.bank.internal.']),
      ['.svc', '.svc.cluster.local', '.bank.internal'],
    );

    // Wildcards, bare public TLDs, 2-level public ccTLD suffixes, and missing leading dot fail closed
    for (const bad of ['*', '*.svc', '*.bank.internal', '.com', '.sa', '.io', '.com.sa', '.co.uk', 'svc.cluster.local', '..', '']) {
      assert.throws(
        () => validateAllowedLanDomains([bad]),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
        `Expected WanEgressForbiddenError for suffix "${bad}"`,
      );
    }

    // Hostname matching suffix passes pre-DNS validation even without wildcard allowLan, while unrelated domains fail
    assert.equal(
      validateLocalHost('j-decision.prod.svc.cluster.local', false, ['.svc.cluster.local']).mode,
      'lan',
    );
    assert.equal(
      validateLocalHost('risk-gw.bank.internal', true, ['.bank.internal']).mode,
      'lan',
    );
    assert.throws(
      () => validateLocalHost('evil.example.com', true, ['.svc.cluster.local']),
      WanEgressForbiddenError,
    );
    // Exact suffix without subdomain label is rejected (when not independently allowed via mDNS .local)
    assert.throws(
      () => validateLocalHost('svc.cluster.local', false, ['.svc.cluster.local']),
      WanEgressForbiddenError,
    );
    assert.throws(
      () => validateLocalHost('bank.internal', true, ['.bank.internal']),
      WanEgressForbiddenError,
    );

    // Post-DNS single-address lookup STILL queries all:true and rejects mixed [10.96.0.12, 8.8.8.8]
    const mixedLookup = createSafeLocalLookup(
      true,
      'j-decision.prod.svc.cluster.local',
      ((_host: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        assert.equal(opts.all, true, 'createSafeLocalLookup must request all:true from resolver');
        cb(null, [
          { address: '10.96.0.12', family: 4 },
          { address: '8.8.8.8', family: 4 },
        ]);
      }) as unknown as typeof import('node:dns').lookup,
    );
    await new Promise<void>((resolve) => {
      // Caller uses single-address mode (no all:true)
      (mixedLookup as (...args: unknown[]) => void)(
        'j-decision.prod.svc.cluster.local',
        {},
        (err: unknown) => {
          assert.ok(err instanceof WanEgressForbiddenError);
          assert.equal(err.code, 'ERR_WAN_EGRESS_FORBIDDEN');
          resolve();
        },
      );
    });

    // Live SystemOneClient with allowedLanDomains succeeds on local/RFC1918 and blocks mixed WAN / IMDS
    const engine = createStubEngine();
    await engine.init();
    const srv = createSystemOneServer({ engine, host: '127.0.0.1', port: 0 });
    const addr = await srv.start();
    const port = addr.port!;

    const goodClient = createSystemOneClient({
      baseUrl: `http://j-decision.prod.svc.cluster.local:${port}`,
      allowedLanDomains: ['.svc.cluster.local'],
      lookup: ((_h: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        assert.equal(opts.all, true);
        cb(null, [{ address: '127.0.0.1', family: 4 }]);
      }) as unknown as typeof import('node:dns').lookup,
    });
    const mixedClient = createSystemOneClient({
      baseUrl: `http://j-decision.prod.svc.cluster.local:${port}`,
      allowedLanDomains: ['.svc.cluster.local'],
      lookup: ((_h: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        assert.equal(opts.all, true);
        cb(null, [
          { address: '10.96.0.12', family: 4 },
          { address: '8.8.8.8', family: 4 },
        ]);
      }) as unknown as typeof import('node:dns').lookup,
    });
    const imdsClient = createSystemOneClient({
      baseUrl: `http://meta.bank.internal:${port}`,
      allowedLanDomains: ['.bank.internal'],
      lookup: ((_h: string, opts: { all?: boolean }, cb: (...args: unknown[]) => void) => {
        assert.equal(opts.all, true);
        cb(null, [
          { address: '10.0.0.5', family: 4 },
          { address: 'fd00:ec2::254', family: 6 },
        ]);
      }) as unknown as typeof import('node:dns').lookup,
    });

    try {
      const health = await goodClient.health();
      assert.equal(health.status, 'ok');
      await assert.rejects(
        () => mixedClient.health(),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
      );
      await assert.rejects(
        () => imdsClient.health(),
        (err: unknown) => err instanceof WanEgressForbiddenError && err.code === 'ERR_WAN_EGRESS_FORBIDDEN',
      );
    } finally {
      await goodClient.close();
      await mixedClient.close();
      await imdsClient.close();
      await srv.close();
    }
  });

  it('enforces native TLS 1.3 per-route mTLS on /v1/*, kubelet ops split, and zero-drop setSecureContext rotation', async () => {
    const fx = await generateMtlsFixtures();
    const engine = createStubEngine();
    await engine.init();

    const server = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      tls: {
        cert: fx.serverCertV1,
        key: fx.serverKeyV1,
        ca: fx.caCert,
        requireClientCert: true,
        minVersion: 'TLSv1.3',
      },
      opsListen: {
        host: '127.0.0.1',
        port: 0,
      },
    });

    try {
      const addr = await server.start();
      assert.equal(addr.transport, 'https');
      assert.ok(addr.url?.startsWith('https://127.0.0.1:'));
      assert.ok(addr.opsAddress?.url.startsWith('http://127.0.0.1:'));

      const evalBody = JSON.stringify({
        context: { text: 'Authorize domestic wire transfer.' },
        questions: {
          q_ok: { type: 'noul', instructions: 'Is the request well-formed?' },
        },
      });

      // 1. Valid mTLS client cert -> 200 OK over TLSv1.3 with mtls actorId stamped
      const okRes = await rawHttpsRequest(`${addr.url}/v1/systemone`, {
        method: 'POST',
        body: evalBody,
        ca: fx.caCert,
        cert: fx.validClientCert,
        key: fx.validClientKey,
      });
      assert.equal(okRes.status, 200);
      assert.equal(okRes.tlsProtocol, 'TLSv1.3');
      const okJson = JSON.parse(okRes.body) as { verdict: { receipt: { actorId?: string } } };
      assert.ok(okJson.verdict.receipt.actorId?.startsWith('mtls:core-banking-gw:'));
      const fpV1 = okRes.peerCertFp256;
      assert.ok(fpV1 !== undefined);

      // 2. Missing client cert on /v1/* -> 401 ERR_MTLS_CLIENT_CERT_REQUIRED
      const noCertRes = await rawHttpsRequest(`${addr.url}/v1/systemone`, {
        method: 'POST',
        body: evalBody,
        ca: fx.caCert,
      });
      assert.equal(noCertRes.status, 401);
      assert.equal(
        (JSON.parse(noCertRes.body) as { error: { code: string } }).error.code,
        'ERR_MTLS_CLIENT_CERT_REQUIRED',
      );

      // 3. Untrusted self-signed client cert -> 403 ERR_MTLS_CLIENT_CERT_INVALID
      const untrustedRes = await rawHttpsRequest(`${addr.url}/v1/systemone`, {
        method: 'POST',
        body: evalBody,
        ca: fx.caCert,
        cert: fx.untrustedClientCert,
        key: fx.untrustedClientKey,
      });
      assert.equal(untrustedRes.status, 403);
      assert.equal(
        (JSON.parse(untrustedRes.body) as { error: { code: string } }).error.code,
        'ERR_MTLS_CLIENT_CERT_INVALID',
      );

      // 4. Expired client cert -> 403 ERR_MTLS_CLIENT_CERT_INVALID
      const expiredRes = await rawHttpsRequest(`${addr.url}/v1/systemone`, {
        method: 'POST',
        body: evalBody,
        ca: fx.caCert,
        cert: fx.expiredClientCert,
        key: fx.expiredClientKey,
      });
      assert.equal(expiredRes.status, 403);
      assert.equal(
        (JSON.parse(expiredRes.body) as { error: { code: string } }).error.code,
        'ERR_MTLS_CLIENT_CERT_INVALID',
      );

      // 5. Kubelet probes work WITHOUT client cert on HTTPS port (/health, /ready) AND plaintext opsAddress;
      // main-listener /health redacts modelId/cotMode and advertises authRequired:true when pure-mTLS client cert is missing,
      // while presenting a valid mTLS client cert unlocks the full /health details;
      // main-listener GET /metrics requires mTLS client cert when mtlsRequired is active.
      const httpsHealth = await rawHttpsRequest(`${addr.url}/health`, { ca: fx.caCert });
      assert.equal(httpsHealth.status, 200);
      const httpsHealthNoCertJson = JSON.parse(httpsHealth.body) as Record<string, unknown>;
      assert.equal(httpsHealthNoCertJson.status, 'ok');
      assert.equal(httpsHealthNoCertJson.authRequired, true);
      assert.equal(httpsHealthNoCertJson.modelId, undefined);

      const httpsHealthAuthed = await rawHttpsRequest(`${addr.url}/health`, {
        ca: fx.caCert,
        cert: fx.validClientCert,
        key: fx.validClientKey,
      });
      assert.equal(httpsHealthAuthed.status, 200);
      const httpsHealthAuthedJson = JSON.parse(httpsHealthAuthed.body) as Record<string, unknown>;
      assert.equal(httpsHealthAuthedJson.status, 'ok');
      assert.equal(httpsHealthAuthedJson.authRequired, true);
      assert.equal(typeof httpsHealthAuthedJson.modelId, 'string');

      const httpsReady = await rawHttpsRequest(`${addr.url}/ready`, { ca: fx.caCert });
      assert.equal(httpsReady.status, 200);

      const mainMetricsNoCert = await rawHttpsRequest(`${addr.url}/metrics`, { ca: fx.caCert });
      assert.equal(mainMetricsNoCert.status, 401);
      assert.equal(
        (JSON.parse(mainMetricsNoCert.body) as { error: { code: string } }).error.code,
        'ERR_MTLS_CLIENT_CERT_REQUIRED',
      );
      const mainMetricsUntrusted = await rawHttpsRequest(`${addr.url}/metrics`, {
        ca: fx.caCert,
        cert: fx.untrustedClientCert,
        key: fx.untrustedClientKey,
      });
      assert.equal(mainMetricsUntrusted.status, 403);
      assert.equal(
        (JSON.parse(mainMetricsUntrusted.body) as { error: { code: string } }).error.code,
        'ERR_MTLS_CLIENT_CERT_INVALID',
      );
      const mainMetricsValid = await rawHttpsRequest(`${addr.url}/metrics`, {
        ca: fx.caCert,
        cert: fx.validClientCert,
        key: fx.validClientKey,
      });
      assert.equal(mainMetricsValid.status, 200);

      const opsHealth = await rawHttpRequest(`${addr.opsAddress!.url}/health`);
      assert.equal(opsHealth.status, 200);
      const opsReady = await rawHttpRequest(`${addr.opsAddress!.url}/ready`);
      assert.equal(opsReady.status, 200);
      const opsMetrics = await rawHttpRequest(`${addr.opsAddress!.url}/metrics`);
      assert.equal(opsMetrics.status, 200);
      assert.match(opsMetrics.body, /j_decision_auth_failures_total 5/);
      // Ops listener strictly blocks /v1/*
      const opsV1 = await rawHttpRequest(`${addr.opsAddress!.url}/v1/models`);
      assert.equal(opsV1.status, 404);

      // 6. Live setSecureContext cert rotation under concurrent load -> 0 drops + new server cert fingerprint
      const inflight = Array.from({ length: 6 }, () =>
        rawHttpsRequest(`${addr.url}/v1/systemone`, {
          method: 'POST',
          body: evalBody,
          ca: fx.caCert,
          cert: fx.validClientCert,
          key: fx.validClientKey,
        }),
      );
      server.reloadTlsContext({
        cert: fx.serverCertV2,
        key: fx.serverKeyV2,
        ca: fx.caCert,
        requireClientCert: true,
      });
      const inflightResults = await Promise.all(inflight);
      assert.ok(inflightResults.every((r) => r.status === 200));

      const afterRotate = await rawHttpsRequest(`${addr.url}/v1/systemone`, {
        method: 'POST',
        body: evalBody,
        ca: fx.caCert,
        cert: fx.validClientCert,
        key: fx.validClientKey,
        freshConnection: true,
      });
      assert.equal(afterRotate.status, 200);
      assert.ok(afterRotate.peerCertFp256 !== undefined && afterRotate.peerCertFp256 !== fpV1);
    } finally {
      await server.close();
      await fs.rm(fx.dir, { recursive: true, force: true });
    }
  });

  it('supports K8s securityContext.fsGroup (2770/0770) on UDS socket security while rejecting 0777 and symlinks', async () => {
    const baseDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave8c-fsgroup-'));
    try {
      const fsgroupDir = path.join(baseDir, 'fsgroup-run');
      await fs.mkdir(fsgroupDir, { mode: 0o770 });
      await fs.chmod(fsgroupDir, 0o2770);
      const sockPath = path.join(fsgroupDir, 'decision.sock');

      // Default strict mode rejects group-writable 2770 directory
      await assert.rejects(() => ensurePrivateSocketDirectory(sockPath), /permits group write access/);

      // Explicit allowFsgroupDir accepts 2770 (zero world bits, non-symlink, uid/fsGroup match)
      await assert.doesNotReject(() =>
        ensurePrivateSocketDirectory(sockPath, { allowFsgroupDir: true }),
      );

      // World-accessible 0777 ALWAYS fails even with allowFsgroupDir: true
      const worldDir = path.join(baseDir, 'world-run');
      await fs.mkdir(worldDir, { mode: 0o777 });
      await fs.chmod(worldDir, 0o777);
      await assert.rejects(
        () => ensurePrivateSocketDirectory(path.join(worldDir, 'decision.sock'), { allowFsgroupDir: true }),
        /permits world access/,
      );

      // Symlink parent directory ALWAYS fails even with allowFsgroupDir: true
      const symDir = path.join(baseDir, 'sym-run');
      await fs.symlink(fsgroupDir, symDir);
      await assert.rejects(
        () => ensurePrivateSocketDirectory(path.join(symDir, 'decision.sock'), { allowFsgroupDir: true }),
        /not a symlink/,
      );

      // End-to-end UDS server boot inside 2770 fsGroup dir + safeChmodSocket world-bit rejection
      const engine = createStubEngine();
      await engine.init();
      const udsServer = createSystemOneServer({
        engine,
        socketPath: sockPath,
        allowFsgroupDir: true,
      });
      await udsServer.start();
      try {
        await assert.rejects(
          () => safeChmodSocket(sockPath, 0o666, { allowFsgroupDir: true }),
          /world-accessible/,
        );
      } finally {
        await udsServer.close();
      }
      await assert.doesNotReject(() => safeUnlinkSocket(sockPath, { allowFsgroupDir: true }));
    } finally {
      await fs.rm(baseDir, { recursive: true, force: true });
    }
  });
});
