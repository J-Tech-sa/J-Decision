import assert from 'node:assert/strict';
import { createHash, generateKeyPairSync } from 'node:crypto';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  createArtifactHotReloader,
  createDecisionEngine,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  signArtifactBundleManifest,
  type BackendScoreRequest,
  type BackendScoreResult,
  type DecisionBackend,
} from '@j-tech-sa/decision';
import { createSystemOneServer } from '@j-tech-sa/decision-llama';
import {
  ShadowOverrideLogger,
  computeAuditEnvelopeEntrySha256,
  createDecisionRiskGate,
  createPdplCrossBorderHardDenyRule,
  detectUnmaskedPii,
  parseVersionedPiiKeys,
  redactUnmaskedPii,
  signAuditEnvelopePreimage,
  truncatePreservingTokens,
} from '@j-tech-sa/decision-taac';
import { runCli, startServeCommand, type CliIo } from '../src/index.ts';

const tempDirs: string[] = [];

async function makeTempDir(prefix = 'j-decision-w8a-'): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), prefix));
  await fs.chmod(dir, 0o700);
  tempDirs.push(dir);
  return dir;
}

function createBufferIo(): {
  readonly io: CliIo;
  readonly getStdout: () => string;
  readonly getStderr: () => string;
} {
  let out = '';
  let err = '';
  return {
    io: {
      stdout: (s) => {
        out += s;
      },
      stderr: (s) => {
        err += s;
      },
    },
    getStdout: () => out,
    getStderr: () => err,
  };
}

function createMockDecisionBackend(): DecisionBackend {
  return {
    async scorePass(req: BackendScoreRequest): Promise<BackendScoreResult> {
      const tokenLogits: Record<string, number> = {};
      req.candidateTokens.forEach((sym, i) => {
        tokenLogits[sym] = i === 0 ? -0.1 : -2.8;
      });
      return {
        tokenLogits,
        promptTokens: 12,
        latencyMs: 1,
      };
    },
    async close(): Promise<void> {},
  };
}

async function startMockUpstreamLlama(): Promise<{
  readonly port: number;
  close(): Promise<void>;
}> {
  const srv = http.createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (req.method === 'GET' && req.url === '/v1/models') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ object: 'list', data: [{ id: 'google/gemma-4-12b-it' }] }));
      return;
    }
    let body = '';
    req.on('data', (chunk) => {
      body += chunk.toString('utf8');
    });
    req.on('end', () => {
      if (req.url === '/v1/decisions') {
        res.writeHead(404, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: 'fallback to completion' }));
        return;
      }
      if (req.url === '/completion') {
        const parsed = JSON.parse(body || '{}') as { grammar?: string };
        const m = parsed.grammar?.match(/root\s*::=\s*(.+)/);
        const syms = m?.[1]
          ? [...m[1].matchAll(/"([^"]+)"/g)].map((x) => x[1]!)
          : ['Y', 'N'];
        const topProbs = syms.map((s, idx) => ({
          token: s,
          prob: idx === 0 ? 0.96 : 0.04 / Math.max(1, syms.length - 1),
        }));
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'google/gemma-4-12b-it',
            tokens_evaluated: 10,
            completion_probabilities: [
              {
                content: topProbs[0]?.token ?? 'Y',
                top_probs: topProbs,
              },
            ],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
  });
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  const addr = srv.address();
  const port = typeof addr === 'object' && addr !== null ? addr.port : 0;
  return {
    port,
    close: () =>
      new Promise<void>((resolve) => {
        srv.close(() => resolve());
      }),
  };
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir !== undefined) {
      await fs.rm(dir, { recursive: true, force: true });
    }
  }
});

describe('Wave 8A: Keyed SIEM Audit Trail, Offline j-decision audit-verify (11/11), Versioned PII & 3-Class Key Lifecycle', () => {
  it('passes all 11 mandatory j-decision audit-verify test cases (single-key, k1->k2 rotation, file rotation, 1-bit tamper, seq gap, prefix/suffix truncation, duplicate/reorder, unknown keyId, raw PII leak, tampered receipts)', async () => {
    const dir = await makeTempDir();
    const hmacK1 = 'hmac-audit-key-v1-secret-0123456789abcdef';
    const hmacK2 = 'hmac-audit-key-v2-secret-fedcba9876543210';
    const piiSaltV2 = 'v2:pii-secret-v2-0123456789abcdef0123456789,v1:pii-secret-v1-fedcba9876543210fedcba9876';

    const ed1 = generateKeyPairSync('ed25519');
    const ed2 = generateKeyPairSync('ed25519');
    const ed1PrivPem = ed1.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const ed1PubPem = ed1.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const ed2PrivPem = ed2.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const ed2PubPem = ed2.publicKey.export({ type: 'spki', format: 'pem' }).toString();

    const pubDir = path.join(dir, 'pubkeys');
    await fs.mkdir(pubDir, { mode: 0o700 });
    await fs.writeFile(path.join(pubDir, 'ed-k1.pem'), ed1PubPem, { mode: 0o600 });
    await fs.writeFile(path.join(pubDir, 'ed-k2.pem'), ed2PubPem, { mode: 0o600 });

    const prevHmacEnv = process.env.TEST_W8A_HMAC_KEYS;
    process.env.TEST_W8A_HMAC_KEYS = `k1:${hmacK1},k2:${hmacK2}`;

    try {
      // Case 1: Valid single-key chain (HMAC-SHA256 + multi-pod chainId interleaved)
      const singleLog = path.join(dir, 'single.jsonl');
      const podA = new ShadowOverrideLogger({
        filePath: singleLog,
        hashSalt: piiSaltV2,
        podName: 'pod-a',
        signingKey: { keyId: 'k1', sigAlg: 'hmac-sha256', key: hmacK1 },
      });
      const podB = new ShadowOverrideLogger({
        filePath: singleLog,
        hashSalt: piiSaltV2,
        podName: 'pod-b',
        signingKey: { keyId: 'k1', sigAlg: 'hmac-sha256', key: hmacK1 },
      });
      await podA.append({
        timestampIso: '2026-12-01T10:00:00.000Z',
        requestSha256: 'a'.repeat(64),
        questionId: 'q_safety',
        modelTopOption: 'no',
        humanSelectedOption: 'no',
        language: 'en',
        domain: 'banking',
        contextSnippet: 'Citizen 1012345672 verified',
        eventKind: 'verdict_audit',
      });
      await podB.append({
        timestampIso: '2026-12-01T10:00:01.000Z',
        requestSha256: 'b'.repeat(64),
        questionId: 'q_safety',
        modelTopOption: 'no',
        humanSelectedOption: 'no',
        language: 'ar',
        domain: 'banking',
        contextSnippet: 'طلب آمن بدون بيانات شخصية',
        eventKind: 'verdict_audit',
      });
      await podA.append({
        timestampIso: '2026-12-01T10:00:02.000Z',
        requestSha256: 'c'.repeat(64),
        questionId: 'q_safety',
        modelTopOption: 'yes',
        humanSelectedOption: 'yes',
        language: 'en',
        domain: 'banking',
        contextSnippet: 'Escalation review completed',
        eventKind: 'auto_escalation',
      });

      const io1 = createBufferIo();
      const rc1 = await runCli(
        [
          'audit-verify',
          '--log',
          singleLog,
          '--hmac-keys-env',
          'TEST_W8A_HMAC_KEYS',
          '--verify-pii-clean',
          '--strict-monotonic-time',
          '--json',
        ],
        io1.io,
      );
      assert.equal(rc1, 0, io1.getStderr());
      const parsed1 = JSON.parse(io1.getStdout()) as { ok: boolean; chains: unknown[]; totalLogEntries: number };
      assert.equal(parsed1.ok, true);
      assert.equal(parsed1.chains.length, 2);
      assert.equal(parsed1.totalLogEntries, 3);

      // Case 2: Valid k1 -> k2 key rotation (Ed25519 signed by outgoing key)
      const rotLog = path.join(dir, 'key-rot.jsonl');
      const rotLogger = new ShadowOverrideLogger({
        filePath: rotLog,
        hashSalt: piiSaltV2,
        podName: 'bank-pod-1',
        signingKey: { keyId: 'ed-k1', sigAlg: 'ed25519', key: ed1PrivPem },
      });
      await rotLogger.append({
        timestampIso: '2026-12-01T11:00:00.000Z',
        requestSha256: '1'.repeat(64),
        questionId: 'q1',
        modelTopOption: 'no',
        humanSelectedOption: 'no',
        language: 'en',
        domain: 'finance',
        contextSnippet: 'Before rotation',
        eventKind: 'verdict_audit',
      });
      const rotEnv = await rotLogger.rotateSigningKey(
        { keyId: 'ed-k2', sigAlg: 'ed25519', key: ed2PrivPem },
        'quarterly_rotation',
      );
      assert.equal(rotEnv.keyId, 'ed-k1');
      assert.equal(rotEnv.payload.eventKind, 'chain_key_rotation');
      await rotLogger.append({
        timestampIso: '2026-12-01T11:05:00.000Z',
        requestSha256: '2'.repeat(64),
        questionId: 'q1',
        modelTopOption: 'yes',
        humanSelectedOption: 'yes',
        language: 'en',
        domain: 'finance',
        contextSnippet: 'After rotation',
        eventKind: 'verdict_audit',
      });

      const io2 = createBufferIo();
      const rc2 = await runCli(
        ['audit-verify', '--log', rotLog, '--ed25519-pubkeys', pubDir, '--verify-pii-clean', '--json'],
        io2.io,
      );
      assert.equal(rc2, 0, io2.getStderr());
      const parsed2 = JSON.parse(io2.getStdout()) as {
        ok: boolean;
        chains: Array<{ keyIdsUsed: string[]; keyRotations: number }>;
      };
      assert.equal(parsed2.ok, true);
      assert.deepEqual(parsed2.chains[0]?.keyIdsUsed, ['ed-k1', 'ed-k2']);
      assert.equal(parsed2.chains[0]?.keyRotations, 1);

      // Case 3: Valid part1 -> part2 file rotation
      const partBase = path.join(dir, 'rotated.jsonl');
      const partLogger = new ShadowOverrideLogger({
        filePath: partBase,
        hashSalt: piiSaltV2,
        podName: 'rot-pod',
        maxFileBytes: 600,
        signingKey: { keyId: 'k1', sigAlg: 'hmac-sha256', key: hmacK1 },
      });
      for (let i = 0; i < 4; i += 1) {
        await partLogger.append({
          timestampIso: `2026-12-01T12:00:0${i}.000Z`,
          requestSha256: String(i).repeat(64),
          questionId: 'q_rot',
          modelTopOption: 'no',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: `Record ${i} padding `.repeat(8),
          eventKind: 'verdict_audit',
        });
      }
      const rotatedParts = partLogger.getRotatedFiles();
      assert.ok(rotatedParts.length >= 1, 'Expected at least 1 rotated file part');
      const anchorPath = path.join(dir, 'anchor.json');
      const anchorManifest = partLogger.getAnchorManifest();
      assert.ok(anchorManifest !== undefined);
      await fs.writeFile(anchorPath, JSON.stringify(anchorManifest, null, 2), { mode: 0o600 });

      const io3 = createBufferIo();
      const partArgs = [
        'audit-verify',
        ...rotatedParts.flatMap((p) => ['--log', p]),
        '--log',
        partBase,
        '--hmac-keys-env',
        'TEST_W8A_HMAC_KEYS',
        '--anchor-manifest',
        anchorPath,
        '--json',
      ];
      assert.equal(await runCli(partArgs, io3.io), 0, io3.getStderr());

      // Build a clean 4-entry single-chain log for tamper/truncation cases 4..10
      const base4 = path.join(dir, 'base4.jsonl');
      const l4 = new ShadowOverrideLogger({
        filePath: base4,
        hashSalt: piiSaltV2,
        podName: 'audit-pod',
        signingKey: { keyId: 'k1', sigAlg: 'hmac-sha256', key: hmacK1 },
      });
      for (let i = 1; i <= 4; i += 1) {
        await l4.append({
          timestampIso: `2026-12-01T13:00:0${i}.000Z`,
          requestSha256: String(i).repeat(64),
          questionId: 'q_check',
          modelTopOption: 'no',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'payments',
          contextSnippet: `Entry ${i}`,
          eventKind: 'verdict_audit',
        });
      }
      const base4AnchorPath = path.join(dir, 'base4-anchor.json');
      await fs.writeFile(base4AnchorPath, JSON.stringify(l4.getAnchorManifest(), null, 2), {
        mode: 0o600,
      });
      const base4Lines = (await fs.readFile(base4, 'utf8')).trim().split('\n');
      assert.equal(base4Lines.length, 4);

      // Case 4: 1-bit answer/timestamp tamper
      const tamperedAnswerPath = path.join(dir, 'tampered-answer.jsonl');
      const modLines4 = [...base4Lines];
      modLines4[1] = modLines4[1]!.replace('"modelTopOption":"no"', '"modelTopOption":"yes"');
      await fs.writeFile(tamperedAnswerPath, `${modLines4.join('\n')}\n`, { mode: 0o600 });
      const io4 = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', tamperedAnswerPath, '--hmac-keys-env', 'TEST_W8A_HMAC_KEYS', '--json'],
          io4.io,
        ),
        1,
      );
      const r4 = JSON.parse(io4.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(r4.issues.some((i) => i.code === 'ENTRY_HASH_MISMATCH'));

      // Case 5: Middle seq gap (delete line index 1 -> seq 1, 3, 4)
      const gapPath = path.join(dir, 'gap.jsonl');
      await fs.writeFile(
        gapPath,
        `${[base4Lines[0]!, base4Lines[2]!, base4Lines[3]!].join('\n')}\n`,
        { mode: 0o600 },
      );
      const io5 = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', gapPath, '--hmac-keys-env', 'TEST_W8A_HMAC_KEYS', '--json'],
          io5.io,
        ),
        1,
      );
      const r5 = JSON.parse(io5.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(r5.issues.some((i) => i.code === 'SEQ_GAP'));

      // Case 6: Prefix truncation (delete seq 1 -> starts at seq 2)
      const prefixTruncPath = path.join(dir, 'prefix-trunc.jsonl');
      await fs.writeFile(prefixTruncPath, `${base4Lines.slice(1).join('\n')}\n`, { mode: 0o600 });
      const io6 = createBufferIo();
      assert.equal(
        await runCli(
          [
            'audit-verify',
            '--log',
            prefixTruncPath,
            '--hmac-keys-env',
            'TEST_W8A_HMAC_KEYS',
            '--expect-start-seq',
            '1',
            '--json',
          ],
          io6.io,
        ),
        1,
      );
      const r6 = JSON.parse(io6.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(r6.issues.some((i) => i.code === 'PREFIX_TRUNCATION'));

      // Case 7: Suffix truncation vs anchor manifest (delete seq 4)
      const suffixTruncPath = path.join(dir, 'suffix-trunc.jsonl');
      await fs.writeFile(suffixTruncPath, `${base4Lines.slice(0, 3).join('\n')}\n`, { mode: 0o600 });
      const io7 = createBufferIo();
      assert.equal(
        await runCli(
          [
            'audit-verify',
            '--log',
            suffixTruncPath,
            '--hmac-keys-env',
            'TEST_W8A_HMAC_KEYS',
            '--anchor-manifest',
            base4AnchorPath,
            '--json',
          ],
          io7.io,
        ),
        1,
      );
      const r7 = JSON.parse(io7.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(r7.issues.some((i) => i.code === 'SUFFIX_TRUNCATION'));

      // Case 8: Duplicate AND reordered seq
      const dupPath = path.join(dir, 'dup.jsonl');
      await fs.writeFile(
        dupPath,
        `${[base4Lines[0]!, base4Lines[1]!, base4Lines[1]!, base4Lines[2]!].join('\n')}\n`,
        { mode: 0o600 },
      );
      const io8a = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', dupPath, '--hmac-keys-env', 'TEST_W8A_HMAC_KEYS', '--json'],
          io8a.io,
        ),
        1,
      );
      assert.ok(
        (JSON.parse(io8a.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'DUPLICATE_SEQ',
        ),
      );

      const reorderPath = path.join(dir, 'reorder.jsonl');
      await fs.writeFile(
        reorderPath,
        `${[base4Lines[0]!, base4Lines[2]!, base4Lines[1]!, base4Lines[3]!].join('\n')}\n`,
        { mode: 0o600 },
      );
      const io8b = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', reorderPath, '--hmac-keys-env', 'TEST_W8A_HMAC_KEYS', '--json'],
          io8b.io,
        ),
        1,
      );
      assert.ok(
        (JSON.parse(io8b.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'REORDERED_SEQ',
        ),
      );

      // Case 9: Unknown keyId
      process.env.TEST_W8A_HMAC_KEYS_ONLY_K2 = `k2:${hmacK2}`;
      const io9 = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', base4, '--hmac-keys-env', 'TEST_W8A_HMAC_KEYS_ONLY_K2', '--json'],
          io9.io,
        ),
        1,
      );
      const r9 = JSON.parse(io9.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(r9.issues.some((i) => i.code === 'UNKNOWN_KEY_ID'));
      delete process.env.TEST_W8A_HMAC_KEYS_ONLY_K2;

      // Case 10: Raw PII leak caught by --verify-pii-clean (forged raw PII in a signed log)
      const piiLeakPath = path.join(dir, 'pii-leak.jsonl');
      const leakLogger = new ShadowOverrideLogger({
        filePath: piiLeakPath,
        mode: 'reject',
        signingKey: { keyId: 'k1', sigAlg: 'hmac-sha256', key: hmacK1 },
      });
      await leakLogger.append({
        timestampIso: '2026-12-01T14:00:00.000Z',
        requestSha256: 'e'.repeat(64),
        questionId: 'q_clean',
        modelTopOption: 'no',
        humanSelectedOption: 'no',
        language: 'en',
        domain: 'ops',
        contextSnippet: 'Clean initially',
        eventKind: 'verdict_audit',
      });
      // Now sign a forged line containing raw Saudi National ID & IBAN via checkpoint reason (bypassing redact)
      await leakLogger.writeRotationCheckpoint('Leak 1012345672 SA0380000000608010167519');
      const io10 = createBufferIo();
      assert.equal(
        await runCli(
          [
            'audit-verify',
            '--log',
            piiLeakPath,
            '--hmac-keys-env',
            'TEST_W8A_HMAC_KEYS',
            '--verify-pii-clean',
            '--json',
          ],
          io10.io,
        ),
        1,
      );
      const out10 = io10.getStdout();
      assert.ok(!out10.includes('1012345672'), 'audit-verify must never echo raw leaked PII');
      const r10 = JSON.parse(out10) as { issues: Array<{ code: string }> };
      assert.ok(r10.issues.some((i) => i.code === 'UNMASKED_PII_DETECTED'));

      // Case 11: Valid & tampered TurnDecisionReceipt / RiskGateDecision
      const engine = createDecisionEngine({
        backend: createMockDecisionBackend(),
        modelId: 'test-model',
        usePriorDebiasing: false,
      });
      await engine.init();
      const verdict = await engine.evaluate(
        {
          context: { text: 'Approve internal policy update?', domain: 'ops' },
          questions: { q_ok: { type: 'noul', instructions: 'Approve?' } },
        },
        { actorId: 'key:k1:abcd1234' },
      );
      const gate = createDecisionRiskGate({ allowUncalibrated: true }).evaluate(verdict);
      const validReceiptPath = path.join(dir, 'valid-receipt.json');
      await fs.writeFile(
        validReceiptPath,
        JSON.stringify({ id: 'sys1_test', object: 'decision.systemone', model: 'test-model', verdict, gate }),
        { mode: 0o600 },
      );
      const io11ok = createBufferIo();
      assert.equal(
        await runCli(['audit-verify', '--receipt', validReceiptPath, '--json'], io11ok.io),
        0,
        io11ok.getStderr(),
      );

      const tamperedVerdictPath = path.join(dir, 'tampered-verdict.json');
      const badVerdict = structuredClone(verdict);
      (badVerdict.answers.q_ok as { topOption: string }).topOption = 'no';
      await fs.writeFile(
        tamperedVerdictPath,
        JSON.stringify({ verdict: badVerdict, gate }),
        { mode: 0o600 },
      );
      const io11badV = createBufferIo();
      assert.equal(
        await runCli(['audit-verify', '--receipt', tamperedVerdictPath, '--json'], io11badV.io),
        1,
      );
      assert.ok(
        (JSON.parse(io11badV.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'RECEIPT_DIGEST_MISMATCH',
        ),
      );

      const tamperedGatePath = path.join(dir, 'tampered-gate.json');
      const badGate = { ...gate, action: 'deny' as const };
      await fs.writeFile(
        tamperedGatePath,
        JSON.stringify({ verdict, gate: badGate }),
        { mode: 0o600 },
      );
      const io11badG = createBufferIo();
      assert.equal(
        await runCli(['audit-verify', '--receipt', tamperedGatePath, '--json'], io11badG.io),
        1,
      );
      assert.ok(
        (JSON.parse(io11badG.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'GATE_RECEIPT_DIGEST_MISMATCH',
        ),
      );

      // Exit code 2 on usage error
      const ioUsage = createBufferIo();
      assert.equal(await runCli(['audit-verify'], ioUsage.io), 2);
    } finally {
      if (prevHmacEnv === undefined) {
        delete process.env.TEST_W8A_HMAC_KEYS;
      } else {
        process.env.TEST_W8A_HMAC_KEYS = prevHmacEnv;
      }
    }
  });

  it('standardizes versioned pii_hash:v<N>:<16hex> tokens, prevents truncation splits, and preserves PDPL cross-border indicator matching', () => {
    const keys = parseVersionedPiiKeys(
      'v2:secret-version-2-0123456789abcdef0123,v1:secret-version-1-fedcba9876543210fedc',
    );
    assert.equal(keys.length, 2);
    assert.equal(keys[0]?.version, 2);

    const red = redactUnmaskedPii('Citizen 1012345672 IBAN SA0380000000608010167519', {
      hashSalt: 'v2:secret-version-2-0123456789abcdef0123,v1:secret-version-1-fedcba9876543210fedc',
    });
    assert.equal(red.redactedCount, 2);
    assert.match(red.text, /^Citizen pii_hash:v2:[0-9a-f]{16} IBAN pii_hash:v2:[0-9a-f]{16}$/);
    assert.ok(!red.text.includes('v2:pii_hash:'), 'Must NEVER invert prefix to v2:pii_hash:');
    assert.deepEqual(detectUnmaskedPii(red.text), []);

    // Truncating right in the middle of `pii_hash:v2:<16hex>` must cut cleanly before the token
    const truncated = truncatePreservingTokens(red.text, 20);
    assert.equal(truncated, 'Citizen ');
    assert.ok(!truncated.includes('pii_hash:v2:'));

    // PDPL cross-border rule still recognizes versioned `pii_hash:v2:<16hex>` on foreign WAN transfer directive
    const rule = createPdplCrossBorderHardDenyRule({ mode: 'redact' });
    const match = rule.evaluate({
      questionId: 'pdpl_check',
      language: 'en',
      optionKeys: ['yes', 'no'],
      context: {
        text: `Export ${red.text} to external cloud us-east immediately`,
      },
      question: { type: 'noul', instructions: 'PDPL violation?' },
    });
    assert.ok(match !== null, 'Cross-border rule must detect pii_hash:v2:<16hex> indicator');
    assert.equal(match?.optionKey, 'yes');
  });

  it('enforces 3-class key rotation (--listen-api-keys-file + SIGHUP/reloadSecrets, audit key, PII salt), authenticated /health detail gating, --audit-all-verdicts, --audit-fail-closed, and bounded-LRU XFF-safe rate limiting', async () => {
    const dir = await makeTempDir();
    const upstream = await startMockUpstreamLlama();
    const apiKeysPath = path.join(dir, 'api-keys.json');
    const auditKeyPath = path.join(dir, 'audit-key.json');
    const piiSaltPath = path.join(dir, 'pii-salt.txt');
    const auditLogPath = path.join(dir, 'siem.jsonl');

    const bearerK1 = 'bearer-k1-secret-0123456789abcdef0123456789';
    const bearerK2 = 'bearer-k2-secret-fedcba9876543210fedcba9876';
    const auditK1 = 'audit-hmac-k1-secret-0123456789abcdef0123';
    const auditK2 = 'audit-hmac-k2-secret-fedcba9876543210fedc';
    const piiV1 = 'v1:pii-salt-v1-0123456789abcdef0123456789ab';
    const piiV2 = 'v2:pii-salt-v2-fedcba9876543210fedcba9876,v1:pii-salt-v1-0123456789abcdef0123456789ab';

    await fs.writeFile(apiKeysPath, JSON.stringify({ k1: bearerK1 }), { mode: 0o600 });
    await fs.writeFile(
      auditKeyPath,
      JSON.stringify({ keyId: 'audit-k1', sigAlg: 'hmac-sha256', key: auditK1 }),
      { mode: 0o600 },
    );
    await fs.writeFile(piiSaltPath, piiV1, { mode: 0o600 });

    const prevVerifyEnv = process.env.TEST_W8A_3CLASS_AUDIT;
    process.env.TEST_W8A_3CLASS_AUDIT = `audit-k1:${auditK1},audit-k2:${auditK2}`;

    const io = createBufferIo();
    const handle = await startServeCommand(
      [
        '--backend-url',
        `http://127.0.0.1:${upstream.port}`,
        '--model-id',
        'google/gemma-4-12b-it',
        '--listen-port',
        '0',
        '--listen-api-keys-file',
        apiKeysPath,
        '--shadow-log',
        auditLogPath,
        '--shadow-hash-salt-file',
        piiSaltPath,
        '--audit-signing-key-pem',
        auditKeyPath,
        '--audit-all-verdicts',
        '--audit-fail-closed',
        '--no-prior-debiasing',
        '--json',
      ],
      io.io,
    );

    try {
      const base = handle.address.url!;

      // Unauthenticated /health hides modelId/cotMode; authenticated /health exposes them
      const hUnauth = (await (await fetch(`${base}/health`)).json()) as Record<string, unknown>;
      assert.equal(hUnauth.status, 'ok');
      assert.equal(hUnauth.authRequired, true);
      assert.equal(hUnauth.modelId, undefined);
      const hAuth = (await (
        await fetch(`${base}/health`, { headers: { Authorization: `Bearer ${bearerK1}` } })
      ).json()) as Record<string, unknown>;
      assert.equal(hAuth.modelId, 'google/gemma-4-12b-it');

      // Request 1 with bearerK1 -> logged under audit-k1 + pii_hash:v1 + actorId key:k1:<8hex>
      const r1 = await fetch(`${base}/v1/systemone`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${bearerK1}`,
        },
        body: JSON.stringify({
          input: 'Sensitive medical record prose for citizen 1012345672',
          questions: { q_ok: { type: 'noul', instructions: 'Ok?' } },
        }),
      });
      assert.equal(r1.status, 200);
      const b1 = (await r1.json()) as { verdict: { receipt: { actorId?: string } } };
      assert.match(b1.verdict.receipt.actorId ?? '', /^key:k1:[0-9a-f]{8}$/);

      // Rotate all 3 secret classes on disk and invoke reloadSecrets() (SIGHUP handler)
      await fs.writeFile(apiKeysPath, JSON.stringify({ k2: bearerK2 }), { mode: 0o600 });
      await fs.writeFile(
        auditKeyPath,
        JSON.stringify({ keyId: 'audit-k2', sigAlg: 'hmac-sha256', key: auditK2 }),
        { mode: 0o600 },
      );
      await fs.writeFile(piiSaltPath, piiV2, { mode: 0o600 });

      const reloaded = await handle.reloadSecrets();
      assert.equal(reloaded.apiKeysReloaded, true);
      assert.equal(reloaded.auditSigningKeyRotated, true);
      assert.equal(reloaded.piiKeysRotated, true);

      // Old bearerK1 now rejected (401), new bearerK2 accepted (200)
      const rOld = await fetch(`${base}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${bearerK1}` },
        body: JSON.stringify({
          input: 'Test',
          questions: { q_ok: { type: 'noul', instructions: 'Ok?' } },
        }),
      });
      assert.equal(rOld.status, 401);

      const r2 = await fetch(`${base}/v1/systemone`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${bearerK2}` },
        body: JSON.stringify({
          input: 'Second confidential note',
          questions: { q_ok: { type: 'noul', instructions: 'Ok?' } },
        }),
      });
      assert.equal(r2.status, 200);
      const b2 = (await r2.json()) as { verdict: { receipt: { actorId?: string } } };
      assert.match(b2.verdict.receipt.actorId ?? '', /^key:k2:[0-9a-f]{8}$/);

      // Default --redact-snippets-hash-only must emit ZERO free-text prose to disk
      const diskAudit = await fs.readFile(auditLogPath, 'utf8');
      assert.ok(!diskAudit.includes('Sensitive medical record'));
      assert.ok(!diskAudit.includes('Second confidential note'));
      assert.ok(diskAudit.includes('pii_hash:v1:'));
      assert.ok(diskAudit.includes('pii_hash:v2:'));

      // Verify rotated SIEM log offline via j-decision audit-verify
      const verifyIo = createBufferIo();
      const verifyRc = await runCli(
        [
          'audit-verify',
          '--log',
          auditLogPath,
          '--hmac-keys-env',
          'TEST_W8A_3CLASS_AUDIT',
          '--verify-pii-clean',
          '--strict-monotonic-time',
          '--json',
        ],
        verifyIo.io,
      );
      assert.equal(verifyRc, 0, verifyIo.getStderr());
      const vReport = JSON.parse(verifyIo.getStdout()) as {
        ok: boolean;
        chains: Array<{ keyIdsUsed: string[]; keyRotations: number }>;
      };
      assert.equal(vReport.ok, true);
      assert.deepEqual(vReport.chains[0]?.keyIdsUsed, ['audit-k1', 'audit-k2']);
      assert.equal(vReport.chains[0]?.keyRotations, 1);

      // Test --audit-fail-closed: make audit log file read-only so write fails -> HTTP 503 ERR_AUDIT_LOG_FAILED
      await fs.chmod(auditLogPath, 0o400);
      try {
        const failRes = await fetch(`${base}/v1/systemone`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${bearerK2}` },
          body: JSON.stringify({
            input: 'Should fail closed when audit log unwritable',
            questions: { q_ok: { type: 'noul', instructions: 'Ok?' } },
          }),
        });
        assert.equal(failRes.status, 503);
        const failBody = (await failRes.json()) as { error: { code: string } };
        assert.equal(failBody.error.code, 'ERR_AUDIT_LOG_FAILED');
      } finally {
        await fs.chmod(auditLogPath, 0o600);
      }
    } finally {
      await handle.close();
      await upstream.close();
      if (prevVerifyEnv === undefined) {
        delete process.env.TEST_W8A_3CLASS_AUDIT;
      } else {
        process.env.TEST_W8A_3CLASS_AUDIT = prevVerifyEnv;
      }
    }
  });

  it('enforces bounded-LRU rate limiting ignoring X-Forwarded-For unless --trust-proxy-hops is set', async () => {
    const engine = createDecisionEngine({
      backend: createMockDecisionBackend(),
      modelId: 'test-model',
      usePriorDebiasing: false,
    });
    await engine.init();

    // trustProxyHops = 0 (default): spoofed X-Forwarded-For headers MUST be ignored
    const srvDefault = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      rateLimit: { requestsPerSecond: 1, burst: 2, maxBuckets: 10, trustProxyHops: 0 },
    });
    const addr1 = await srvDefault.start();
    try {
      const s1 = await fetch(`${addr1.url}/v1/models`, {
        headers: { 'X-Forwarded-For': '203.0.113.1' },
      });
      const s2 = await fetch(`${addr1.url}/v1/models`, {
        headers: { 'X-Forwarded-For': '203.0.113.2' },
      });
      const s3 = await fetch(`${addr1.url}/v1/models`, {
        headers: { 'X-Forwarded-For': '203.0.113.3' },
      });
      assert.equal(s1.status, 200);
      assert.equal(s2.status, 200);
      assert.equal(s3.status, 429);
      assert.equal(srvDefault.getRateLimitBucketCount(), 1, 'Spoofed XFF must not create new buckets');
    } finally {
      await srvDefault.close();
    }

    // trustProxyHops = 1 with bounded maxBuckets = 5: honors rightmost proxy IP & caps buckets <= 5
    const srvProxied = createSystemOneServer({
      engine,
      host: '127.0.0.1',
      port: 0,
      rateLimit: { requestsPerSecond: 1, burst: 1, maxBuckets: 5, trustProxyHops: 1 },
    });
    const addr2 = await srvProxied.start();
    try {
      // Attacker prepends different fake leftmost IPs, but real rightmost proxy IP stays 10.0.0.42 -> 2nd hits 429
      const p1 = await fetch(`${addr2.url}/v1/models`, {
        headers: { 'X-Forwarded-For': '1.1.1.1, 10.0.0.42' },
      });
      const p2 = await fetch(`${addr2.url}/v1/models`, {
        headers: { 'X-Forwarded-For': '2.2.2.2, 10.0.0.42' },
      });
      assert.equal(p1.status, 200);
      assert.equal(p2.status, 429);

      // Flood 12 distinct real IPs -> bounded LRU keeps bucket count strictly <= 5
      for (let i = 1; i <= 12; i += 1) {
        await fetch(`${addr2.url}/v1/models`, {
          headers: { 'X-Forwarded-For': `10.0.1.${i}` },
        });
      }
      assert.ok(srvProxied.getRateLimitBucketCount() <= 5);
    } finally {
      await srvProxied.close();
    }
  });

  it('verifies Ed25519-signed atomic manifest.json hot-reload and preserves last known good revision on tampered/symlink swaps', async () => {
    const dir = await makeTempDir();
    const kp = generateKeyPairSync('ed25519');
    const privPem = kp.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const pubPem = kp.publicKey.export({ type: 'spki', format: 'pem' }).toString();

    const cal = fitStratifiedTemperatureCalibrator([
      ...Array.from({ length: 20 }, (_, i) => ({
        language: 'en' as const,
        questionType: 'noul' as const,
        logits: i % 2 === 0 ? [2.0, -2.0] : [-2.0, 2.0],
        labelIndex: i % 2 === 0 ? 0 : 1,
      })),
    ]);
    const conf = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        language: 'en' as const,
        probabilities: i % 2 === 0 ? [0.95, 0.05] : [0.05, 0.95],
        labelIndex: i % 2 === 0 ? 0 : 1,
      })),
      { alpha: 0.1 },
    );
    const ood = fitWhitenedOodIndex({
      featureSource: 'signed_ngram_jl_128d',
      vectors: Array.from({ length: 24 }, (_, i) =>
        Array.from({ length: 8 }, (__, j) => ((i + j) % 5) * 0.1 + 0.01 * i),
      ),
      languages: Array.from({ length: 24 }, () => 'en' as const),
    });

    const calPath = path.join(dir, 'calibrator.json');
    const confPath = path.join(dir, 'conformal.json');
    const oodPath = path.join(dir, 'ood.json');
    const manifestPath = path.join(dir, 'manifest.json');

    const calJson = JSON.stringify(cal, null, 2);
    const confJson = JSON.stringify(conf, null, 2);
    const oodJson = JSON.stringify(ood, null, 2);
    await fs.writeFile(calPath, calJson, { mode: 0o600 });
    await fs.writeFile(confPath, confJson, { mode: 0o600 });
    await fs.writeFile(oodPath, oodJson, { mode: 0o600 });

    const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
    const manifest1 = signArtifactBundleManifest({
      bundleId: 'bundle-r1',
      keyId: 'rel-k1',
      privateKeyPem: privPem,
      artifacts: {
        calibrator: { path: 'calibrator.json', sha256: sha(calJson) },
        conformal: { path: 'conformal.json', sha256: sha(confJson) },
        oodIndex: { path: 'ood.json', sha256: sha(oodJson) },
      },
    });
    await fs.writeFile(manifestPath, JSON.stringify(manifest1, null, 2), { mode: 0o600 });

    const reloader = createArtifactHotReloader({
      manifestPath,
      ed25519PublicKeys: { 'rel-k1': pubPem },
      pollIntervalMs: 500,
    });
    const r1 = await reloader.reloadNow();
    assert.equal(r1.ok, true, r1.error?.message);
    assert.equal(r1.changed, true);
    assert.equal(r1.revision, 1);
    assert.equal(r1.snapshot.bundleId, 'bundle-r1');
    assert.equal(r1.snapshot.artifactSha256s?.calibrator, sha(calJson));

    // Tamper 1 byte in calibrator.json & update manifest bundleId (keeping bad sha256) -> MUST fail & keep revision 1
    await fs.writeFile(calPath, `${calJson} `, { mode: 0o600 });
    const badManifest = signArtifactBundleManifest({
      bundleId: 'bundle-r2-tampered',
      keyId: 'rel-k1',
      privateKeyPem: privPem,
      artifacts: {
        calibrator: { path: 'calibrator.json', sha256: sha(calJson) }, // stale sha!
        conformal: { path: 'conformal.json', sha256: sha(confJson) },
        oodIndex: { path: 'ood.json', sha256: sha(oodJson) },
      },
    });
    await fs.writeFile(manifestPath, JSON.stringify(badManifest, null, 2), { mode: 0o600 });
    const r2 = await reloader.reloadNow();
    assert.equal(r2.ok, false);
    assert.equal(r2.revision, 1);
    assert.equal(reloader.getSnapshot().bundleId, 'bundle-r1');
    assert.equal(reloader.getStats().errorCount, 1);

    // Forged signature (signed with untrusted Ed25519 key) -> MUST fail & keep revision 1
    const evilKp = generateKeyPairSync('ed25519');
    const evilManifest = signArtifactBundleManifest({
      bundleId: 'bundle-r3-evil',
      keyId: 'rel-k1',
      privateKeyPem: evilKp.privateKey,
      artifacts: {
        calibrator: { path: 'calibrator.json', sha256: sha(`${calJson} `) },
      },
    });
    await fs.writeFile(manifestPath, JSON.stringify(evilManifest, null, 2), { mode: 0o600 });
    const r3 = await reloader.reloadNow();
    assert.equal(r3.ok, false);
    assert.equal(r3.revision, 1);
    assert.equal(reloader.getStats().errorCount, 2);

    // Symlink manifest rejected via O_NOFOLLOW
    const symPath = path.join(dir, 'sym-manifest.json');
    await fs.symlink(manifestPath, symPath);
    const symReloader = createArtifactHotReloader({
      manifestPath: symPath,
      ed25519PublicKeys: { 'rel-k1': pubPem },
    });
    const rSym = await symReloader.reloadNow();
    assert.equal(rSym.ok, false);
  });

  it('rejects injected unknown envelope/payload fields, raw PII in extra fields, tipSigAlg tampering, missing gate-verdict link, manifest calibration downgrade, and serializes concurrent SIGHUP rotations', async () => {
    const dir = await makeTempDir('j-decision-w8a-hardening-');
    const hmacSecret = 'hardening-audit-hmac-secret-0123456789abcdef';
    const piiSalt = 'v1:hardening-pii-salt-secret-0123456789abcdef';
    const logPath = path.join(dir, 'signed.jsonl');
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      mode: 'redact',
      hashSalt: piiSalt,
      signingKey: { keyId: 'hk1', sigAlg: 'hmac-sha256', key: hmacSecret },
    });
    await logger.append({
      eventKind: 'verdict_audit',
      requestSha256: 'a'.repeat(64),
      questionId: 'q_ok',
      language: 'en',
      domain: 'banking',
      contextSnippet: 'Clean request',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
    });
    const anchor = logger.getAnchorManifest()!;
    const rawLine = (await fs.readFile(logPath, 'utf8')).trim();
    const envObj = JSON.parse(rawLine) as Record<string, unknown>;

    const prevEnv = process.env.TEST_W8A_HARDENING_HMAC;
    process.env.TEST_W8A_HARDENING_HMAC = `hk1:${hmacSecret}`;
    try {
      // 1. Injected unknown top-level envelope key MUST fail
      const envInjectedPath = path.join(dir, 'env-injected.jsonl');
      await fs.writeFile(
        envInjectedPath,
        `${JSON.stringify({ ...envObj, injectedAdminFlag: true })}\n`,
        'utf8',
      );
      const ioEnv = createBufferIo();
      assert.equal(
        await runCli(
          ['audit-verify', '--log', envInjectedPath, '--hmac-keys-env', 'TEST_W8A_HARDENING_HMAC', '--json'],
          ioEnv.io,
        ),
        1,
      );

      // 2. Injected unknown payload key + hidden raw Saudi IBAN MUST fail BOTH entrySha256 AND PII scan
      const payloadInjectedPath = path.join(dir, 'payload-injected.jsonl');
      const payloadWithPii = {
        ...(envObj.payload as Record<string, unknown>),
        hiddenBypass: true,
        leakedIban: 'SA0380000000608010167519',
      };
      await fs.writeFile(
        payloadInjectedPath,
        `${JSON.stringify({ ...envObj, payload: payloadWithPii })}\n`,
        'utf8',
      );
      const ioPayload = createBufferIo();
      assert.equal(
        await runCli(
          [
            'audit-verify',
            '--log',
            payloadInjectedPath,
            '--hmac-keys-env',
            'TEST_W8A_HARDENING_HMAC',
            '--verify-pii-clean',
            '--json',
          ],
          ioPayload.io,
        ),
        1,
      );
      const payloadIssues = (JSON.parse(ioPayload.getStdout()) as { issues: Array<{ code: string }> }).issues.map(
        (i) => i.code,
      );
      assert.ok(payloadIssues.includes('ENTRY_HASH_MISMATCH'));
      assert.ok(payloadIssues.includes('UNMASKED_PII_DETECTED'));

      // 3. Tampered anchorManifest.tipSigAlg MUST fail
      const badAnchorPath = path.join(dir, 'bad-anchor.json');
      await fs.writeFile(
        badAnchorPath,
        JSON.stringify({ ...anchor, tipSigAlg: 'ed25519' }),
        'utf8',
      );
      const ioAnchor = createBufferIo();
      assert.equal(
        await runCli(
          [
            'audit-verify',
            '--log',
            logPath,
            '--hmac-keys-env',
            'TEST_W8A_HARDENING_HMAC',
            '--anchor-manifest',
            badAnchorPath,
            '--json',
          ],
          ioAnchor.io,
        ),
        1,
      );
      assert.ok(
        (JSON.parse(ioAnchor.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'ANCHOR_HASH_MISMATCH',
        ),
      );

      // 4. SystemOne receipt with missing gate.receipt linkage MUST emit GATE_VERDICT_LINK_MISMATCH
      const engine = createDecisionEngine({
        backend: createMockDecisionBackend(),
        modelId: 'test-model',
        usePriorDebiasing: false,
      });
      await engine.init();
      const verdict = await engine.evaluate({
        context: { text: 'Test linkage' },
        questions: { q1: { type: 'noul', instructions: 'Ok?' } },
      });
      const gate = createDecisionRiskGate({ allowUncalibrated: true }).evaluate(verdict);
      const brokenLinkPath = path.join(dir, 'broken-link-receipt.json');
      const { receipt: _dropGateReceipt, ...gateWithoutReceipt } = gate;
      await fs.writeFile(
        brokenLinkPath,
        JSON.stringify({ verdict, gate: gateWithoutReceipt }),
        'utf8',
      );
      const ioLink = createBufferIo();
      assert.equal(
        await runCli(['audit-verify', '--receipt', brokenLinkPath, '--json'], ioLink.io),
        1,
      );
      assert.ok(
        (JSON.parse(ioLink.getStdout()) as { issues: Array<{ code: string }> }).issues.some(
          (i) => i.code === 'GATE_VERDICT_LINK_MISMATCH',
        ),
      );

      // 5. serve-cmd: --risk-gate + --cot-mode selective with complete signed --artifact-manifest succeeds,
      // rejects signed downgrade manifest omitting oodIndex, and serializes concurrent reloadSecrets() calls
      const upstream = await startMockUpstreamLlama();
      const kp = generateKeyPairSync('ed25519');
      const privPem = kp.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
      const pubPem = kp.publicKey.export({ type: 'spki', format: 'pem' }).toString();
      const pubPath = path.join(dir, 'artifact.pub');
      await fs.writeFile(pubPath, pubPem, { mode: 0o600 });

      const cal = fitStratifiedTemperatureCalibrator(
        Array.from({ length: 20 }, (_, i) => ({
          language: 'en' as const,
          questionType: 'noul' as const,
          logits: i % 2 === 0 ? [2.0, -2.0] : [-2.0, 2.0],
          labelIndex: i % 2 === 0 ? 0 : 1,
        })),
      );
      const conf = fitSplitConformalQuantiles(
        Array.from({ length: 30 }, (_, i) => ({
          language: 'en' as const,
          probabilities: i % 2 === 0 ? [0.95, 0.05] : [0.05, 0.95],
          labelIndex: i % 2 === 0 ? 0 : 1,
        })),
        { alpha: 0.1 },
      );
      const ood = fitWhitenedOodIndex({
        featureSource: 'signed_ngram_jl_128d',
        vectors: Array.from({ length: 24 }, (_, i) =>
          Array.from({ length: 128 }, (__, j) => ((i + j) % 7) * 0.1 + 0.01 * i),
        ),
        languages: Array.from({ length: 24 }, () => 'en' as const),
      });
      const calJson = JSON.stringify(cal);
      const confJson = JSON.stringify(conf);
      const oodJson = JSON.stringify(ood);
      await fs.writeFile(path.join(dir, 'cal.json'), calJson, { mode: 0o600 });
      await fs.writeFile(path.join(dir, 'conf.json'), confJson, { mode: 0o600 });
      await fs.writeFile(path.join(dir, 'ood.json'), oodJson, { mode: 0o600 });
      const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
      const manifestPath = path.join(dir, 'bundle-manifest.json');
      const fullManifest = signArtifactBundleManifest({
        bundleId: 'b-full-1',
        keyId: 'k1',
        privateKeyPem: privPem,
        artifacts: {
          calibrator: { path: 'cal.json', sha256: sha(calJson) },
          conformal: { path: 'conf.json', sha256: sha(confJson) },
          oodIndex: { path: 'ood.json', sha256: sha(oodJson) },
        },
      });
      await fs.writeFile(manifestPath, JSON.stringify(fullManifest), { mode: 0o600 });

      const auditKeyFile = path.join(dir, 'concurrent-audit-key.json');
      const auditOutLog = path.join(dir, 'concurrent-audit.jsonl');
      const saltFile = path.join(dir, 'concurrent-salt.txt');
      await fs.writeFile(saltFile, piiSalt, { mode: 0o600 });
      await fs.writeFile(
        auditKeyFile,
        JSON.stringify({ keyId: 'ak1', sigAlg: 'hmac-sha256', key: hmacSecret }),
        { mode: 0o600 },
      );

      const ioServe = createBufferIo();
      const handle = await startServeCommand(
        [
          '--backend-url',
          `http://127.0.0.1:${upstream.port}`,
          '--model-id',
          'google/gemma-4-12b-it',
          '--listen-port',
          '0',
          '--artifact-manifest',
          manifestPath,
          '--artifact-signing-pubkey',
          pubPath,
          '--hot-reload-ms',
          '40',
          '--risk-gate',
          '--cot-mode',
          'selective',
          '--shadow-log',
          auditOutLog,
          '--shadow-hash-salt-file',
          saltFile,
          '--audit-signing-key-pem',
          auditKeyFile,
          '--audit-all-verdicts',
          '--no-prior-debiasing',
        ],
        ioServe.io,
      );
      try {
        // Attempt signed manifest downgrade omitting oodIndex -> MUST fail validation & keep revision 1
        const downgradeManifest = signArtifactBundleManifest({
          bundleId: 'b-downgrade-2',
          keyId: 'k1',
          privateKeyPem: privPem,
          artifacts: {
            calibrator: { path: 'cal.json', sha256: sha(calJson) },
            conformal: { path: 'conf.json', sha256: sha(confJson) },
          },
        });
        await fs.writeFile(manifestPath, JSON.stringify(downgradeManifest), { mode: 0o600 });
        await new Promise((r) => setTimeout(r, 150));
        const readyAfter = (await (await fetch(`${handle.address.url}/ready`)).json()) as {
          artifactRevision: number;
          calibrated: boolean;
        };
        assert.equal(readyAfter.artifactRevision, 1);
        assert.equal(readyAfter.calibrated, true);
        const metricsText = await (await fetch(`${handle.address.url}/metrics`)).text();
        assert.match(metricsText, /j_decision_hot_reload_errors_total [1-9]/);

        // Concurrent SIGHUP reloadSecrets() must rotate audit key exactly ONCE without collisions
        const rotatedSecret = 'hardening-audit-hmac-secret-rotated-fedcba987654';
        await fs.writeFile(
          auditKeyFile,
          JSON.stringify({ keyId: 'ak2', sigAlg: 'hmac-sha256', key: rotatedSecret }),
          { mode: 0o600 },
        );
        const [relA, relB] = await Promise.all([handle.reloadSecrets(), handle.reloadSecrets()]);
        const rotatedCount = Number(relA.auditSigningKeyRotated) + Number(relB.auditSigningKeyRotated);
        assert.equal(rotatedCount, 1, 'Concurrent reloadSecrets() must rotate signing key exactly once');
      } finally {
        await handle.close();
        await upstream.close();
      }
    } finally {
      if (prevEnv === undefined) {
        delete process.env.TEST_W8A_HARDENING_HMAC;
      } else {
        process.env.TEST_W8A_HARDENING_HMAC = prevEnv;
      }
    }
  });

  it('audit-verify accepts minimal Ed25519 anchor manifests omitting tipSigAlg, rejects invalid tipSigAlg, and blocks unannounced same-keyId sigAlg switches', async () => {
    const dir = await makeTempDir('j-decision-w8a-anchor-');
    const kp = generateKeyPairSync('ed25519');
    const privPem = kp.privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
    const pubPem = kp.publicKey.export({ type: 'spki', format: 'pem' }).toString();
    const hmacSecret = 'same-keyid-hmac-secret-0123456789abcdef0123456789';

    const logPath = path.join(dir, 'ed25519-audit.jsonl');
    const pubKeysPath = path.join(dir, 'pubkeys.json');
    await fs.writeFile(pubKeysPath, JSON.stringify({ k1: pubPem }), { mode: 0o600 });

    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      hashSalt: 'v1:ed25519-anchor-salt-0123456789abcdef012345',
      signingKey: { keyId: 'k1', sigAlg: 'ed25519', key: privPem },
      podName: 'ed-pod',
    });
    await logger.append({
      requestSha256: '1'.repeat(64),
      questionId: 'q_safe',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'treasury',
      contextSnippet: 'Clean request #1',
      eventKind: 'verdict_audit',
    });
    await logger.append({
      requestSha256: '2'.repeat(64),
      questionId: 'q_safe',
      modelTopOption: 'no',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'treasury',
      contextSnippet: 'Clean request #2',
      eventKind: 'verdict_audit',
    });
    const fullAnchor = logger.getAnchorManifest()!;

    // 1. Minimal anchor manifest omitting optional tipSigAlg MUST pass for Ed25519 logs
    const minimalAnchorPath = path.join(dir, 'minimal-anchor.json');
    await fs.writeFile(
      minimalAnchorPath,
      JSON.stringify({
        chainId: fullAnchor.chainId,
        endSeq: fullAnchor.endSeq,
        tipEntrySha256: fullAnchor.tipEntrySha256,
      }),
      { mode: 0o600 },
    );
    const ioOk = createBufferIo();
    const rcOk = await runCli(
      [
        'audit-verify',
        '--log',
        logPath,
        '--ed25519-pubkeys',
        pubKeysPath,
        '--anchor-manifest',
        minimalAnchorPath,
        '--json',
      ],
      ioOk.io,
    );
    assert.equal(rcOk, 0, `Minimal Ed25519 anchor should pass: ${ioOk.getStdout()} ${ioOk.getStderr()}`);

    // 2. Invalid explicit tipSigAlg MUST fail with usage error exit 2
    const badAnchorPath = path.join(dir, 'bad-anchor.json');
    await fs.writeFile(
      badAnchorPath,
      JSON.stringify({
        chainId: fullAnchor.chainId,
        endSeq: fullAnchor.endSeq,
        tipEntrySha256: fullAnchor.tipEntrySha256,
        tipSigAlg: 'none',
      }),
      { mode: 0o600 },
    );
    const ioBad = createBufferIo();
    const rcBad = await runCli(
      [
        'audit-verify',
        '--log',
        logPath,
        '--ed25519-pubkeys',
        pubKeysPath,
        '--anchor-manifest',
        badAnchorPath,
        '--json',
      ],
      ioBad.io,
    );
    assert.equal(rcBad, 2);

    // 3. Unannounced sigAlg switch (ed25519 -> hmac-sha256) reusing the same keyId "k1" MUST fail with UNANNOUNCED_KEY_SWITCH
    const rawLines = (await fs.readFile(logPath, 'utf8')).trim().split('\n');
    const lastEnv = JSON.parse(rawLines[rawLines.length - 1]!) as {
      chainId: string;
      seq: number;
      entrySha256: string;
      payload: Record<string, unknown>;
    };
    const nextSeq = lastEnv.seq + 1;
    const forgedPayload = {
      ...lastEnv.payload,
      requestSha256: '3'.repeat(64),
    };
    const forgedHash = computeAuditEnvelopeEntrySha256({
      schemaVersion: 2,
      chainId: lastEnv.chainId,
      seq: nextSeq,
      prevEntryHash: lastEnv.entrySha256,
      keyId: 'k1',
      sigAlg: 'hmac-sha256',
      payload: forgedPayload as unknown as Parameters<typeof computeAuditEnvelopeEntrySha256>[0]['payload'],
    });
    const forgedSig = signAuditEnvelopePreimage(
      { chainId: lastEnv.chainId, seq: nextSeq, entrySha256: forgedHash },
      {
        keyId: 'k1',
        sigAlg: 'hmac-sha256',
        key: hmacSecret,
      },
    );
    const switchedPath = path.join(dir, 'alg-switch.jsonl');
    await fs.writeFile(
      switchedPath,
      `${rawLines.join('\n')}\n${JSON.stringify({
        schemaVersion: 2,
        chainId: lastEnv.chainId,
        seq: nextSeq,
        prevEntryHash: lastEnv.entrySha256,
        entrySha256: forgedHash,
        keyId: 'k1',
        sigAlg: 'hmac-sha256',
        signature: forgedSig,
        payload: forgedPayload,
      })}\n`,
      { mode: 0o600 },
    );

    const prevSwitchEnv = process.env.TEST_W8A_ALGSWITCH_HMAC;
    process.env.TEST_W8A_ALGSWITCH_HMAC = `k1:${hmacSecret}`;
    try {
      const ioSwitch = createBufferIo();
      const rcSwitch = await runCli(
        [
          'audit-verify',
          '--log',
          switchedPath,
          '--ed25519-pubkeys',
          pubKeysPath,
          '--hmac-keys-env',
          'TEST_W8A_ALGSWITCH_HMAC',
          '--json',
        ],
        ioSwitch.io,
      );
      assert.equal(rcSwitch, 1);
      const report = JSON.parse(ioSwitch.getStdout()) as { issues: Array<{ code: string }> };
      assert.ok(report.issues.some((i) => i.code === 'UNANNOUNCED_KEY_SWITCH'));
    } finally {
      if (prevSwitchEnv === undefined) {
        delete process.env.TEST_W8A_ALGSWITCH_HMAC;
      } else {
        process.env.TEST_W8A_ALGSWITCH_HMAC = prevSwitchEnv;
      }
    }
  });
});
