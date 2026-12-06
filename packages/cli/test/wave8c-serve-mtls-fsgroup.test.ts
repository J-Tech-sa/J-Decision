import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import http from 'node:http';
import https from 'node:https';
import os from 'node:os';
import path from 'node:path';
import type tls from 'node:tls';
import { describe, it } from 'node:test';
import { startServeCommand } from '../src/serve-cmd.ts';

function captureIo() {
  let stdout = '';
  let stderr = '';
  return {
    io: {
      stdout: (s: string) => {
        stdout += s;
      },
      stderr: (s: string) => {
        stderr += s;
      },
    },
    getStdout: () => stdout,
    getStderr: () => stderr,
  };
}

function httpsReq(
  urlStr: string,
  opts: {
    method?: string;
    body?: string;
    ca: Buffer;
    cert?: Buffer;
    key?: Buffer;
    freshConnection?: boolean;
  },
): Promise<{ status: number; body: string; peerCertFp256?: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(urlStr);
    const req = https.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: parsed.pathname,
        method: opts.method ?? 'GET',
        ca: opts.ca,
        ...(opts.cert !== undefined ? { cert: opts.cert } : {}),
        ...(opts.key !== undefined ? { key: opts.key } : {}),
        ...(opts.freshConnection ? { agent: false } : {}),
        minVersion: 'TLSv1.3',
        rejectUnauthorized: true,
        headers:
          opts.body !== undefined
            ? {
                'Content-Type': 'application/json',
                'Content-Length': Buffer.byteLength(opts.body),
              }
            : undefined,
      },
      (res) => {
        const chunks: Buffer[] = [];
        const tlsSock = res.socket as tls.TLSSocket;
        const fp = tlsSock.getPeerCertificate?.()?.fingerprint256;
        res.on('data', (c: Buffer) => chunks.push(c));
        res.on('end', () =>
          resolve({
            status: res.statusCode ?? 0,
            body: Buffer.concat(chunks).toString('utf8'),
            ...(fp !== undefined ? { peerCertFp256: fp } : {}),
          }),
        );
      },
    );
    req.on('error', reject);
    if (opts.body !== undefined) {
      req.write(opts.body);
    }
    req.end();
  });
}

function httpReq(urlStr: string): Promise<{ status: number; body: string }> {
  return new Promise((resolve, reject) => {
    const parsed = new URL(urlStr);
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: Number(parsed.port),
        path: parsed.pathname,
        method: 'GET',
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

describe('Wave 8C CLI serve: inbound/outbound TLS 1.3 mTLS, ops split, SIGHUP TLS reload & fsGroup (all 4 sites)', () => {
  it('runs j-decision serve with outbound mTLS + inbound mTLS + ops listener + live reloadSecrets TLS swap + 2770 fsGroup shadow log', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave8c-cli-'));
    const runSsl = (args: string[]) => execFileSync('openssl', args, { cwd: dir, stdio: 'pipe' });

    // Generate CA, upstream server cert, inbound server certs v1 & v2, client cert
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
      '/CN=J-Decision-CLI-CA',
    ]);
    await fs.writeFile(
      path.join(dir, 'srv-ext.cnf'),
      'subjectAltName=IP:127.0.0.1,DNS:localhost\nextendedKeyUsage=serverAuth\n',
      'utf8',
    );
    await fs.writeFile(
      path.join(dir, 'cli-ext.cnf'),
      'extendedKeyUsage=clientAuth\n',
      'utf8',
    );
    for (const name of ['upstream', 'inbound-v1', 'inbound-v2']) {
      runSsl([
        'req',
        '-newkey',
        'ec',
        '-pkeyopt',
        'ec_paramgen_curve:prime256v1',
        '-nodes',
        '-keyout',
        `${name}.key`,
        '-out',
        `${name}.csr`,
        '-subj',
        `/CN=${name}`,
      ]);
      runSsl([
        'x509',
        '-req',
        '-in',
        `${name}.csr`,
        '-CA',
        'ca.crt',
        '-CAkey',
        'ca.key',
        '-CAcreateserial',
        '-out',
        `${name}.crt`,
        '-days',
        '2',
        '-extfile',
        path.join(dir, 'srv-ext.cnf'),
      ]);
      await fs.chmod(path.join(dir, `${name}.key`), 0o600);
    }
    runSsl([
      'req',
      '-newkey',
      'ec',
      '-pkeyopt',
      'ec_paramgen_curve:prime256v1',
      '-nodes',
      '-keyout',
      'client.key',
      '-out',
      'client.csr',
      '-subj',
      '/CN=edge-svc',
    ]);
    runSsl([
      'x509',
      '-req',
      '-in',
      'client.csr',
      '-CA',
      'ca.crt',
      '-CAkey',
      'ca.key',
      '-CAcreateserial',
      '-out',
      'client.crt',
      '-days',
      '2',
      '-extfile',
      path.join(dir, 'cli-ext.cnf'),
    ]);
    await fs.chmod(path.join(dir, 'client.key'), 0o600);

    // Copy active inbound cert/key to live paths that we will atomically rotate
    const activeCertPath = path.join(dir, 'active.crt');
    const activeKeyPath = path.join(dir, 'active.key');
    await fs.copyFile(path.join(dir, 'inbound-v1.crt'), activeCertPath);
    await fs.copyFile(path.join(dir, 'inbound-v1.key'), activeKeyPath);
    await fs.chmod(activeKeyPath, 0o600);

    const caCert = await fs.readFile(path.join(dir, 'ca.crt'));
    const clientCert = await fs.readFile(path.join(dir, 'client.crt'));
    const clientKey = await fs.readFile(path.join(dir, 'client.key'));

    // Upstream mTLS llama-server mock (enforces client cert!)
    let upstreamMtlsVerified = false;
    const upstreamSrv = https.createServer(
      {
        cert: await fs.readFile(path.join(dir, 'upstream.crt')),
        key: await fs.readFile(path.join(dir, 'upstream.key')),
        ca: caCert,
        minVersion: 'TLSv1.3',
        requestCert: true,
        rejectUnauthorized: true,
      },
      (req, res) => {
        upstreamMtlsVerified = (req.socket as tls.TLSSocket).authorized === true;
        if (req.url === '/health') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ status: 'ok' }));
          return;
        }
        if (req.url === '/v1/models') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ data: [{ id: 'google/gemma-4-E4B-it' }] }));
          return;
        }
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          if (req.url === '/v1/decisions') {
            res.writeHead(404);
            res.end();
            return;
          }
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              content: 'Y',
              tokens_evaluated: 12,
              completion_probabilities: [
                {
                  token: 'Y',
                  top_probs: [
                    { token: 'Y', prob: 0.94 },
                    { token: 'N', prob: 0.06 },
                  ],
                },
              ],
            }),
          );
        });
      },
    );
    await new Promise<void>((resolve) => upstreamSrv.listen(0, '127.0.0.1', resolve));
    const upstreamPort = (upstreamSrv.address() as { port: number }).port;

    // 2770 fsGroup shadow-log directory (verifies shadow-logger fsGroup sites alongside UDS)
    const fsgroupLogDir = path.join(dir, 'audit-fsgroup');
    await fs.mkdir(fsgroupLogDir, { mode: 0o770 });
    await fs.chmod(fsgroupLogDir, 0o2770);
    const shadowLogPath = path.join(fsgroupLogDir, 'audit.jsonl');
    const piiSaltFile = path.join(dir, 'pii-salt.txt');
    await fs.writeFile(piiSaltFile, `v1:${'a'.repeat(40)}\n`, { mode: 0o640 });

    const cap = captureIo();
    const handle = await startServeCommand(
      [
        '--backend',
        'llama',
        '--backend-url',
        `https://127.0.0.1:${upstreamPort}`,
        '--model-id',
        'google/gemma-4-E4B-it',
        '--upstream-ca',
        path.join(dir, 'ca.crt'),
        '--upstream-cert',
        path.join(dir, 'client.crt'),
        '--upstream-key',
        path.join(dir, 'client.key'),
        '--listen-host',
        '127.0.0.1',
        '--listen-port',
        '0',
        '--tls-cert',
        activeCertPath,
        '--tls-key',
        activeKeyPath,
        '--tls-client-ca',
        path.join(dir, 'ca.crt'),
        '--ops-listen-host',
        '127.0.0.1',
        '--ops-listen-port',
        '0',
        '--shadow-log',
        shadowLogPath,
        '--shadow-hash-salt-file',
        piiSaltFile,
        '--audit-all-verdicts',
        '--allow-fsgroup-dir',
        '--json',
      ],
      cap.io,
    );

    try {
      assert.equal(handle.address.transport, 'https');
      assert.ok(handle.address.url?.startsWith('https://127.0.0.1:'));
      assert.ok(handle.address.opsAddress?.url.startsWith('http://127.0.0.1:'));

      // Ops listener /ready probes upstream over outbound mTLS!
      const readyRes = await httpReq(`${handle.address.opsAddress!.url}/ready`);
      assert.equal(readyRes.status, 200);
      assert.equal(upstreamMtlsVerified, true);

      // Inbound mTLS call succeeds with valid client cert and writes into 2770 fsGroup shadow log
      const body = JSON.stringify({
        context: { text: 'Domestic compliance review.' },
        questions: { q1: { type: 'noul', instructions: 'Approve?' } },
      });
      const eval1 = await httpsReq(`${handle.address.url}/v1/systemone`, {
        method: 'POST',
        body,
        ca: caCert,
        cert: clientCert,
        key: clientKey,
      });
      assert.equal(eval1.status, 200);
      const fp1 = eval1.peerCertFp256;
      assert.ok(fp1 !== undefined);

      // Missing client cert rejected on /v1/systemone
      const noCert = await httpsReq(`${handle.address.url}/v1/systemone`, {
        method: 'POST',
        body,
        ca: caCert,
      });
      assert.equal(noCert.status, 401);

      // Rotate cert on disk and invoke reloadSecrets() (SIGHUP handler path)
      await fs.copyFile(path.join(dir, 'inbound-v2.crt'), activeCertPath);
      await fs.copyFile(path.join(dir, 'inbound-v2.key'), activeKeyPath);
      await fs.chmod(activeKeyPath, 0o600);
      const reloadRes = await handle.reloadSecrets();
      assert.equal(reloadRes.tlsReloaded, true);

      const eval2 = await httpsReq(`${handle.address.url}/v1/systemone`, {
        method: 'POST',
        body,
        ca: caCert,
        cert: clientCert,
        key: clientKey,
        freshConnection: true,
      });
      assert.equal(eval2.status, 200);
      assert.ok(eval2.peerCertFp256 !== undefined && eval2.peerCertFp256 !== fp1);

      // Verify shadow log was written inside 2770 fsGroup dir
      const rawLog = (await fs.readFile(shadowLogPath, 'utf8')).trim().split('\n');
      assert.equal(rawLog.length, 2);

      // Verify --allowed-lan-domains rejects wildcards & bare public TLDs
      await assert.rejects(
        () =>
          startServeCommand(
            [
              '--backend-url',
              'http://127.0.0.1:8080',
              '--allowed-lan-domains',
              '.com',
              '--once',
            ],
            cap.io,
          ),
        /Bare public TLD suffix/,
      );
    } finally {
      await handle.close();
      await new Promise<void>((resolve) => upstreamSrv.close(() => resolve()));
      await fs.rm(dir, { recursive: true, force: true });
    }
  });
});
