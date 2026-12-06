import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  DecisionValidationError,
  compileQuestionPrompt,
  createDecisionEngine,
} from '@j-tech-sa/decision';
import {
  DEFAULT_DECISION_SERVER_PORT,
  LlamaDecisionSupervisor,
  LlamaUdsHttpClient,
  ModelProvenanceError,
  NativeDecisionsClient,
  NativeDecisionsUnsupportedError,
  WanEgressForbiddenError,
  createLlamaServerBackend,
  selectPreferredLlamaDevice,
} from '../src/index.ts';

const tempDirs: string[] = [];
const servers: http.Server[] = [];

async function makeTempDir(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-sup-'));
  tempDirs.push(dir);
  return dir;
}

function buildSyntheticGguf(kvs: ReadonlyArray<readonly [string, string]>): Buffer {
  const parts: Buffer[] = [];
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 4, 'ascii');
  header.writeUInt32LE(3, 4); // GGUF v3
  header.writeBigUInt64LE(0n, 8); // tensor_count = 0
  header.writeBigUInt64LE(BigInt(kvs.length), 16);
  parts.push(header);

  const writeStr = (str: string): Buffer => {
    const utf8 = Buffer.from(str, 'utf8');
    const lenBuf = Buffer.alloc(8);
    lenBuf.writeBigUInt64LE(BigInt(utf8.byteLength), 0);
    return Buffer.concat([lenBuf, utf8]);
  };

  for (const [key, val] of kvs) {
    parts.push(writeStr(key));
    const typeBuf = Buffer.alloc(4);
    typeBuf.writeUInt32LE(8, 0); // GGUF_TYPE_STRING
    parts.push(typeBuf);
    parts.push(writeStr(val));
  }
  return Buffer.concat(parts);
}

afterEach(async () => {
  while (servers.length > 0) {
    const s = servers.pop()!;
    await new Promise<void>((resolve) => s.close(() => resolve()));
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await fs.rm(dir, { recursive: true, force: true });
  }
});

describe('NativeDecisionsClient', () => {
  it('calls POST /v1/decisions matching OpenAPI snake_case schema, handles Radix-62 2-pass, and supports 404/501 fallback', async () => {
    let returnStatus = 200;
    const receivedBodies: Array<Record<string, unknown>> = [];

    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prefix?: string;
          return_penultimate_embedding?: boolean;
          questions?: Array<{ id: string; suffix: string; target_tokens: string[] }>;
        };
        receivedBodies.push(body as unknown as Record<string, unknown>);

        if (req.url === '/v1/decisions' && returnStatus !== 200) {
          res.writeHead(returnStatus, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'not implemented', code: 'NOT_IMPLEMENTED' }));
          return;
        }

        if (req.url === '/v1/decisions') {
          const qs = body.questions ?? [];
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'IFM/Jais-3-3.7B',
              prompt_tokens: 31,
              penultimate_embedding: [0.1, 0.2, 0.3, 0.4],
              timings: { prefix_prefill_ms: 1.5, batch_eval_ms: 0.7, total_ms: 2.2 },
              results: qs.map((q, idx) => {
                const rawLogits = q.target_tokens.map((_, tIdx) =>
                  idx === 0 ? (tIdx === 0 ? -0.2 : -1.8) : tIdx === 0 ? -2.0 : -0.1,
                );
                return {
                  id: q.id,
                  target_tokens: q.target_tokens,
                  raw_logits: rawLogits,
                  probabilities: rawLogits.map(() => 1 / rawLogits.length),
                  suffix_tokens: 4,
                  output_tokens: 0,
                };
              }),
            }),
          );
          return;
        }

        if (req.url === '/completion') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              tokens_evaluated: 18,
              completion_probabilities: [
                {
                  top_probs: [
                    { token: 'Y', prob: 0.2 },
                    { token: 'N', prob: 0.8 },
                  ],
                },
              ],
            }),
          );
        }
      });
    });
    servers.push(server);

    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
    const addr = server.address() as { port: number };
    const baseUrl = `http://127.0.0.1:${addr.port}`;

    const client = new LlamaUdsHttpClient({ baseUrl });
    const nativeOnly = new NativeDecisionsClient({
      client,
      modelId: 'IFM/Jais-3-3.7B',
      returnPooledHiddenState: true,
    });

    try {
      const resBatch = await nativeOnly.scoreBatch([
        {
          questionId: 'q1',
          prompt: 'Shared prefix text\nQuestion 1',
          gbnfGrammar: 'root ::= "Y" | "N"',
          candidateTokens: ['Y', 'N'],
          extractEmbedding: true,
        },
        {
          questionId: 'q2',
          prompt: 'Shared prefix text\nQuestion 2',
          gbnfGrammar: 'root ::= "Y" | "N"',
          candidateTokens: ['Y', 'N'],
        },
      ]);

      assert.equal(receivedBodies[0]?.prefix, 'Shared prefix text\nQuestion ');
      assert.equal(receivedBodies[0]?.return_penultimate_embedding, true);
      assert.equal(receivedBodies[0]?.cache_prompt, true);
      assert.equal(resBatch.length, 2);
      assert.deepEqual(resBatch[0]?.embedding, [0.1, 0.2, 0.3, 0.4]);
      assert.equal(resBatch[0]?.featureSource, 'native_hidden_state');
      assert.equal(resBatch[1]?.tokenLogits['N'], -0.1);

      // Verify Radix-62 K=70 uses 1-byte bucket/slot target_tokens across 2 passes (never 'AA'..'EH')
      const manyOpts: Record<string, string> = {};
      for (let i = 0; i < 70; i += 1) {
        manyOpts[`opt_${i}`] = `Option ${i}`;
      }
      const radixCompiled = compileQuestionPrompt({
        questionId: 'many',
        question: { type: 'choice', instructions: 'Pick one.', options: manyOpts },
        context: { text: 'Test radix native batching.', language: 'en' },
      });
      const radixRes = await nativeOnly.scoreQuestion(radixCompiled);
      assert.equal(Object.keys(radixRes.optionKeyLogits).length, 70);
      for (const body of receivedBodies.slice(1)) {
        const qs = (body.questions ?? []) as Array<{ target_tokens: string[] }>;
        for (const q of qs) {
          assert.ok(q.target_tokens.every((t) => t.length === 1));
        }
      }

      returnStatus = 501;
      await assert.rejects(
        () =>
          nativeOnly.scorePass({
            questionId: 'q1',
            prompt: 'Test',
            gbnfGrammar: 'root ::= "Y" | "N"',
            candidateTokens: ['Y', 'N'],
          }),
        (err: unknown) =>
          err instanceof NativeDecisionsUnsupportedError && err.statusCode === 501,
      );

      returnStatus = 404;
      const backendWithFallback = createLlamaServerBackend({
        baseUrl,
        modelId: 'google/gemma-4-E4B-it',
        preferNativeEndpoint: true,
      });
      const compiled = compileQuestionPrompt({
        questionId: 'unsafe',
        question: { type: 'noul', instructions: 'Unsafe?' },
        context: { text: 'Hello', language: 'en' },
      });
      const fallbackRes = await backendWithFallback.scoreQuestion(compiled);
      assert.equal(fallbackRes.backendKind, 'llama_server_gbnf');
      assert.ok(Math.abs(fallbackRes.optionKeyLogits['no']! - Math.log(0.8)) < 1e-12);
      assert.equal(receivedBodies.at(-1)?.cache_prompt, true);
      await backendWithFallback.close();

      // Verify explicit cachePrompt: false forwards cache_prompt: false to /completion and /v1/decisions
      const backendUncached = createLlamaServerBackend({
        baseUrl,
        modelId: 'google/gemma-4-E4B-it',
        cachePrompt: false,
      });
      await backendUncached.scoreQuestion(compiled);
      assert.equal(receivedBodies.at(-1)?.cache_prompt, false);
      returnStatus = 200;
      await backendUncached.nativeClient.scoreQuestion(compiled);
      assert.equal(receivedBodies.at(-1)?.cache_prompt, false);
      await backendUncached.close();
    } finally {
      await nativeOnly.close();
    }
  });
});

describe('LlamaDecisionSupervisor', () => {
  it('constructs safe llama-server args, validates GGUF provenance, and rejects PRC/pickle/unlicensed weights unless attested', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'jais3.gguf');
    const prcGguf = path.join(dir, 'blocked.gguf');
    const unlicensedGguf = path.join(dir, 'local-ft.gguf');
    const pickleModel = path.join(dir, 'bad.bin');

    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.name', 'Jais-3-3.7B'],
        ['general.license', 'apache-2.0'],
      ]),
    );
    await fs.writeFile(
      prcGguf,
      buildSyntheticGguf([
        ['general.architecture', 'pangu'],
        ['general.license', 'apache-2.0'],
      ]),
    );
    await fs.writeFile(
      unlicensedGguf,
      buildSyntheticGguf([['general.architecture', 'custom-arch']]),
    );
    await fs.writeFile(pickleModel, Buffer.from([0x80, 0x04, 0x95, 0x00]));

    const sup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      socketPath: path.join(dir, 'llama.sock'),
    });
    const report = await sup.validateModelProvenance();
    assert.equal(report.trusted, true);
    assert.equal(report.gateJAllowlisted, true);

    const args = sup.buildLaunchArgs();
    assert.deepEqual(args, [
      '-m',
      trustedGguf,
      '--ctx-size',
      '4096',
      '--flash-attn',
      'on',
      '-b',
      '512',
      '-ub',
      '512',
      '--no-webui',
      '--offline',
      '--host',
      path.join(dir, 'llama.sock'),
    ]);

    const prcSupDefault = new LlamaDecisionSupervisor({ modelPath: prcGguf });
    await assert.rejects(() => prcSupDefault.validateModelProvenance(), ModelProvenanceError);

    const prcSupFlag = new LlamaDecisionSupervisor({
      modelPath: prcGguf,
      allowUnverifiedLocal: true,
    });
    await assert.rejects(() => prcSupFlag.validateModelProvenance(), ModelProvenanceError);

    const pickleSup = new LlamaDecisionSupervisor({
      modelPath: pickleModel,
      allowUnverifiedLocal: true,
    });
    await assert.rejects(() => pickleSup.validateModelProvenance(), ModelProvenanceError);

    const unlicensedStrict = new LlamaDecisionSupervisor({ modelPath: unlicensedGguf });
    await assert.rejects(() => unlicensedStrict.validateModelProvenance(), ModelProvenanceError);

    const unlicensedAttested = new LlamaDecisionSupervisor({
      modelPath: unlicensedGguf,
      allowUnverifiedLocal: true,
    });
    const attestedReport = await unlicensedAttested.validateModelProvenance();
    assert.equal(attestedReport.prcFlagged, false);

    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, host: '8.8.8.8' }),
      WanEgressForbiddenError,
    );

    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: path.join(dir, 'decision.uds') }),
      /\.sock/,
    );
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: path.join(dir, 'decision') }),
      /\.sock/,
    );
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: '   ' }),
      /Invalid socketPath/,
    );
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: path.join(dir, 'bad\0.sock') }),
      /Invalid socketPath/,
    );

    const longSocketPath = path.join(dir, `${'a'.repeat(105)}.sock`);
    assert.ok(Buffer.byteLength(longSocketPath, 'utf8') > 107);
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: longSocketPath }),
      /107/,
    );

    const multibyteLongSock = path.join(dir, `${'ا'.repeat(55)}.sock`);
    assert.ok(Buffer.byteLength(multibyteLongSock, 'utf8') > 107);
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, socketPath: multibyteLongSock }),
      /107/,
    );

    const gplLora = path.join(dir, 'gpl-lora.gguf');
    await fs.writeFile(
      gplLora,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.license', 'GPL-3.0'],
      ]),
    );
    const loraStrictSup = new LlamaDecisionSupervisor({ modelPath: trustedGguf, loraPath: gplLora });
    await assert.rejects(() => loraStrictSup.validateModelProvenance(), ModelProvenanceError);
  });

  it('starts, polls /health over UDS with Mode 0660 permissions, scrubs WAN env keys, and stops cleanly', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'jais3.gguf');
    const sockPath = path.join(dir, 'llama-live.sock');
    const fakeServerJs = path.join(dir, 'mock-llama-server.mjs');
    const envCheckOut = path.join(dir, 'env-check.json');

    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    const serverScript = `#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs';

const args = process.argv.slice(2);
if (args.includes('--list-devices')) {
  process.exit(0);
}
const hostIdx = args.indexOf('--host');
if (hostIdx === -1) {
  process.exit(0);
}
const socketTarget = args[hostIdx + 1];
fs.writeFileSync(${JSON.stringify(envCheckOut)}, JSON.stringify({
  hasOpenAiKey: 'OPENAI_API_KEY' in process.env,
  hasHttpProxy: 'HTTP_PROXY' in process.env,
  hfOffline: process.env.HF_HUB_OFFLINE,
  args,
}), 'utf8');

const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok' }));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(socketTarget);
process.on('SIGTERM', () => server.close(() => process.exit(0)));
`;
    await fs.writeFile(fakeServerJs, serverScript, { mode: 0o755 });

    const prevKey = process.env.OPENAI_API_KEY;
    const prevProxy = process.env.HTTP_PROXY;
    process.env.OPENAI_API_KEY = 'synthetic-openai-key-placeholder';
    process.env.HTTP_PROXY = 'http://127.0.0.1:9999';

    const sup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      binaryPath: fakeServerJs,
      socketPath: sockPath,
      startupTimeoutMs: 5_000,
      healthPollIntervalMs: 50,
    });
    assert.equal(sup.pid, undefined);

    try {
      await sup.start();
      assert.ok(typeof sup.pid === 'number' && sup.pid > 0);
      const health = await sup.waitForHealth();
      assert.equal(health.status, 'ok');

      const st = await fs.stat(sockPath);
      assert.equal(st.mode & 0o777, 0o660);

      const envReport = JSON.parse(await fs.readFile(envCheckOut, 'utf8')) as {
        hasOpenAiKey: boolean;
        hasHttpProxy: boolean;
        hfOffline: string;
      };
      assert.equal(envReport.hasOpenAiKey, false);
      assert.equal(envReport.hasHttpProxy, false);
      assert.equal(envReport.hfOffline, '1');
    } finally {
      await sup.stop();
      await assert.rejects(() => fs.stat(sockPath), { code: 'ENOENT' });
      if (prevKey === undefined) {
        delete process.env.OPENAI_API_KEY;
      } else {
        process.env.OPENAI_API_KEY = prevKey;
      }
      if (prevProxy === undefined) {
        delete process.env.HTTP_PROXY;
      } else {
        process.env.HTTP_PROXY = prevProxy;
      }
    }
  });

  it('unlinks stale .sock in stop() even when the child process already exited before stop()', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'jais3.gguf');
    const sockPath = path.join(dir, 'crashed.sock');
    const fakeServerJs = path.join(dir, 'crash-server.mjs');

    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    const serverScript = `#!/usr/bin/env node
import http from 'node:http';

const args = process.argv.slice(2);
if (args.includes('--list-devices')) {
  process.exit(0);
}
const hostIdx = args.indexOf('--host');
if (hostIdx === -1) {
  process.exit(0);
}
const socketTarget = args[hostIdx + 1];
const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok' }));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(socketTarget);
`;
    await fs.writeFile(fakeServerJs, serverScript, { mode: 0o755 });

    const sup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      binaryPath: fakeServerJs,
      socketPath: sockPath,
      startupTimeoutMs: 5_000,
      healthPollIntervalMs: 30,
    });

    try {
      await sup.start();
      await sup.waitForHealth();
      const childPid = sup.pid;
      assert.ok(typeof childPid === 'number' && childPid > 0);

      // Simulate abrupt crash leaving .sock file behind
      process.kill(childPid, 'SIGKILL');
      await assert.rejects(() => sup.waitForHealth(2_000), /exited before becoming healthy/);

      // Socket file is still present until stop() cleans it up
      const st = await fs.stat(sockPath);
      assert.equal(st.mode & 0o777, 0o660);

      await sup.stop();
      await assert.rejects(() => fs.stat(sockPath), { code: 'ENOENT' });

      // Also verify stop() unlinks a real stale POSIX .sock when child exited leaving it behind,
      // while REFUSING to unlink or chmod non-socket files or symlinks
      const staleSock = path.join(dir, 'never-started.sock');
      execFileSync(process.execPath, [
        '-e',
        `const net=require("node:net");const s=net.createServer();s.listen(${JSON.stringify(staleSock)},()=>process.exit(0));`,
      ]);
      const staleLstat = await fs.lstat(staleSock);
      assert.equal(staleLstat.isSocket(), true);
      const unstartedSup = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        socketPath: staleSock,
      });
      await unstartedSup.stop();
      await assert.rejects(() => fs.stat(staleSock), { code: 'ENOENT' });

      const regularVictim = path.join(dir, 'victim.txt');
      const fakeFileSock = path.join(dir, 'regular.sock');
      const symlinkSock = path.join(dir, 'symlink.sock');
      await fs.writeFile(regularVictim, 'keep-intact', { mode: 0o600 });
      await fs.writeFile(fakeFileSock, 'not-a-socket', { mode: 0o600 });
      await fs.symlink(regularVictim, symlinkSock);

      await assert.rejects(
        () =>
          new LlamaDecisionSupervisor({
            modelPath: trustedGguf,
            binaryPath: fakeServerJs,
            socketPath: fakeFileSock,
          }).stop(),
        /Refusing to unlink non-socket/,
      );
      await assert.rejects(
        () =>
          new LlamaDecisionSupervisor({
            modelPath: trustedGguf,
            binaryPath: fakeServerJs,
            socketPath: symlinkSock,
          }).start(),
        /Refusing to unlink non-socket/,
      );
      assert.equal((await fs.stat(regularVictim)).mode & 0o777, 0o600);
      assert.equal(await fs.readFile(regularVictim, 'utf8'), 'keep-intact');

      const looseDir = path.join(dir, 'world-writable');
      await fs.mkdir(looseDir, { mode: 0o777 });
      await fs.chmod(looseDir, 0o777);
      await assert.rejects(
        () =>
          new LlamaDecisionSupervisor({
            modelPath: trustedGguf,
            binaryPath: fakeServerJs,
            socketPath: path.join(looseDir, 'bad.sock'),
          }).start(),
        /permits world access/,
      );

      // Verify Mode 0660 is enforced deterministically after start() even if waitForHealth() is never called
      const directSock = path.join(dir, 'no-wait-health.sock');
      const directSup = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        binaryPath: fakeServerJs,
        socketPath: directSock,
      });
      await directSup.start();
      try {
        let mode0660 = false;
        for (let attempt = 0; attempt < 40; attempt += 1) {
          try {
            const sockSt = await fs.lstat(directSock);
            if (sockSt.isSocket() && (sockSt.mode & 0o777) === 0o660) {
              mode0660 = true;
              break;
            }
          } catch {
            // Wait for child bind
          }
          await new Promise((r) => setTimeout(r, 20));
        }
        assert.equal(mode0660, true, 'Expected Mode 0660 without calling waitForHealth()');
      } finally {
        await directSup.stop();
      }
    } finally {
      await sup.stop();
    }
  });

  it('guards non-empty suffix when Q=1, chunks >256 batches cleanly, and builds --kv-unified/--cache-ram args', async () => {
    const dir = await makeTempDir();
    const sockPath = path.join(dir, 'native-chunk.sock');
    const seenPayloads: Array<{ prefix: string; questions: Array<{ id: string; suffix: string }> }> = [];

    const server = http.createServer(async (req, res) => {
      if (req.url === '/v1/decisions' && req.method === 'POST') {
        const chunks: Buffer[] = [];
        for await (const chunk of req) {
          chunks.push(Buffer.from(chunk));
        }
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prefix: string;
          questions: Array<{ id: string; suffix: string }>;
        };
        seenPayloads.push(parsed);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'jais-3-0.9b',
            prompt_tokens: parsed.prefix.length,
            results: parsed.questions.map((q) => ({
              id: q.id,
              raw_logits: [1.5, -0.5],
              probabilities: [0.8807970779778823, 0.11920292202211755],
              suffix_tokens: 1,
              output_tokens: 0,
            })),
            timings: { prefix_prefill_ms: 1.0, batch_eval_ms: 0.5, total_ms: 1.5 },
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => {
      server.listen(sockPath, resolve);
    });
    servers.push(server);

    const client = new NativeDecisionsClient({
      client: new LlamaUdsHttpClient({ socketPath: sockPath }),
      modelId: 'jais-3-0.9b',
    });

    // 1) Q = 1 single-question call: suffix must still have length >= 1 and preserve UTF-16 surrogate pairs
    const single = await client.scoreBatch([
      {
        questionId: 'single-q',
        prompt: 'Arabic check 😊',
        gbnfGrammar: 'root ::= "0" | "1"',
        candidateTokens: ['0', '1'],
        kind: 'factual',
        passIndex: 1,
      },
    ]);
    assert.equal(single.length, 1);
    assert.equal(seenPayloads.length, 1);
    assert.equal(seenPayloads[0]!.prefix, 'Arabic check ');
    assert.equal(seenPayloads[0]!.questions[0]!.suffix, '😊');

    // 2) > 256 questions: must chunk into 256 + 4 cleanly
    const many = Array.from({ length: 260 }, (_, idx) => ({
      questionId: `q_${idx}`,
      prompt: `Shared context\nQuestion ${idx}\nAnswer:`,
      gbnfGrammar: 'root ::= "0" | "1"',
      candidateTokens: ['0', '1'],
      kind: 'factual' as const,
      passIndex: 1 as const,
    }));
    const manyRes = await client.scoreBatch(many);
    assert.equal(manyRes.length, 260);
    assert.equal(seenPayloads.length, 3);
    assert.equal(seenPayloads[1]!.questions.length, 256);
    assert.equal(seenPayloads[2]!.questions.length, 4);

    // 3) Supervisor kvUnified + swaFull + cacheRamMib + default port 43180
    assert.equal(DEFAULT_DECISION_SERVER_PORT, 43180);
    const sup = new LlamaDecisionSupervisor({
      modelPath: path.join(dir, 'dummy.gguf'),
      socketPath: path.join(dir, 'sup.sock'),
      kvUnified: true,
      cacheRamMib: 512,
      allowUnverifiedLocal: true,
    });
    assert.equal(sup.port, 43180);
    const args = sup.buildLaunchArgs();
    assert.ok(args.includes('--kv-unified'));
    assert.ok(args.includes('--swa-full'));
    const cacheIdx = args.indexOf('--cache-ram');
    assert.ok(cacheIdx >= 0 && args[cacheIdx + 1] === '512');

    // Explicit swaFull: false suppresses --swa-full even when kvUnified is true
    const supNoSwaFull = new LlamaDecisionSupervisor({
      modelPath: path.join(dir, 'dummy.gguf'),
      socketPath: path.join(dir, 'sup-noswa.sock'),
      kvUnified: true,
      swaFull: false,
      allowUnverifiedLocal: true,
    });
    assert.equal(supNoSwaFull.buildLaunchArgs().includes('--swa-full'), false);

    assert.throws(
      () =>
        new LlamaDecisionSupervisor({
          modelPath: path.join(dir, 'dummy.gguf'),
          cacheRamMib: -5,
        }),
      /Invalid cacheRamMib/,
    );
  });

  it('forwards context_prefix, UTF-8 context_prefix_length, and lora_id (-1 / >=0) for Q=1 and Q>1 parity', async () => {
    const dir = await makeTempDir();
    const sockPath = path.join(dir, 'ctx-prefix.sock');
    const seenBodies: Array<{
      prefix: string;
      context_prefix?: string;
      context_prefix_length?: number;
      questions: Array<{ id: string; suffix: string; lora_id?: number }>;
    }> = [];

    const server = http.createServer(async (req, res) => {
      if (req.url === '/v1/decisions' && req.method === 'POST') {
        const chunks: Buffer[] = [];
        for await (const chunk of req) {
          chunks.push(Buffer.from(chunk));
        }
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prefix: string;
          context_prefix?: string;
          context_prefix_length?: number;
          questions: Array<{ id: string; suffix: string; lora_id?: number }>;
        };
        seenBodies.push(parsed);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'IFM/Jais-3-3.7B',
            prompt_tokens: 24,
            penultimate_embedding: [0.5, 0.5, 0.5, 0.5],
            results: parsed.questions.map((q) => ({
              id: q.id,
              raw_logits: [2.0, -1.0],
              probabilities: [0.9525741268224334, 0.04742587317756678],
              suffix_tokens: 6,
              output_tokens: 0,
            })),
            timings: { prefix_prefill_ms: 1.0, batch_eval_ms: 0.5, total_ms: 1.5 },
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });

    await new Promise<void>((resolve) => server.listen(sockPath, resolve));
    servers.push(server);

    const backend = createLlamaServerBackend({
      socketPath: sockPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      returnPooledHiddenState: true,
      loraId: -1,
    });

    try {
      const arContext = {
        text: 'نص عربي للتحقق من طول البايتات UTF-8 مع رموز مثل 🔐.',
        language: 'ar' as const,
      };
      const q1 = compileQuestionPrompt({
        questionId: 'q',
        question: { type: 'noul', instructions: 'هل يتوافق النص؟' },
        context: arContext,
      });
      const q2 = compileQuestionPrompt({
        questionId: 'q2',
        question: { type: 'noul', instructions: 'هل يتطلب مراجعة؟' },
        context: arContext,
      });

      // Q = 1 must set prefix === contextPrefix, suffix === prompt.slice(contextPrefix.length), and UTF-8 byte length
      await backend.scoreQuestion(q1);
      assert.equal(seenBodies.length, 1);
      const b1 = seenBodies[0]!;
      assert.equal(b1.prefix, q1.contextPrefix);
      assert.equal(b1.context_prefix, q1.contextPrefix);
      assert.equal(b1.context_prefix_length, Buffer.byteLength(q1.contextPrefix, 'utf8'));
      assert.notEqual(b1.context_prefix_length, q1.contextPrefix.length);
      assert.equal(b1.questions[0]!.suffix, q1.prompt.slice(q1.contextPrefix.length));
      assert.equal(b1.questions[0]!.lora_id, -1);

      // Q > 1 shares identical context_prefix and UTF-8 byte length
      await backend.scoreCompiledBatch([q1, q2]);
      assert.equal(seenBodies.length, 2);
      const b2 = seenBodies[1]!;
      assert.equal(b2.context_prefix, q1.contextPrefix);
      assert.equal(b2.context_prefix_length, Buffer.byteLength(q1.contextPrefix, 'utf8'));
      assert.equal(b2.questions[0]!.lora_id, -1);
      assert.equal(b2.questions[1]!.lora_id, -1);

      // Per-request loraId overrides backend default
      await backend.scoreBatch([
        {
          questionId: 'override',
          prompt: q1.prompt,
          gbnfGrammar: q1.gbnfGrammar,
          candidateTokens: q1.tokens,
          contextPrefix: q1.contextPrefix,
          contextPrefixLength: q1.contextPrefixLength,
          loraId: 2,
        },
      ]);
      assert.equal(seenBodies[2]!.questions[0]!.lora_id, 2);

      // Invalid loraId (< -1 or non-integer) fails closed
      assert.throws(
        () =>
          new NativeDecisionsClient({
            client: backend.client,
            modelId: 'google/gemma-4-E4B-it',
            loraId: -2,
          }),
        /Invalid loraId/,
      );
      await assert.rejects(
        () =>
          backend.scoreBatch([
            {
              questionId: 'bad-lora',
              prompt: q1.prompt,
              gbnfGrammar: q1.gbnfGrammar,
              candidateTokens: q1.tokens,
              loraId: -2,
            },
          ]),
        /Invalid loraId/,
      );
    } finally {
      await backend.close();
    }
  });

  it('waitForHealth disables inner 503 retries (maxRetries: 0) and polls across 503 responses', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'jais3.gguf');
    const sockPath = path.join(dir, 'health503.sock');
    const fakeServerJs = path.join(dir, 'health503-server.mjs');
    const healthCountPath = path.join(dir, 'health-count.txt');

    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    const serverScript = `#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs';

const args = process.argv.slice(2);
if (args.includes('--list-devices')) {
  process.exit(0);
}
const hostIdx = args.indexOf('--host');
if (hostIdx === -1) {
  process.exit(0);
}
const socketTarget = args[hostIdx + 1];
let hits = 0;
const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    hits += 1;
    fs.writeFileSync(${JSON.stringify(healthCountPath)}, String(hits), 'utf8');
    if (hits <= 2) {
      res.writeHead(503, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: { message: 'Loading model', type: 'unavailable_error' } }));
      return;
    }
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok' }));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(socketTarget);
process.on('SIGTERM', () => server.close(() => process.exit(0)));
`;
    await fs.writeFile(fakeServerJs, serverScript, { mode: 0o755 });

    const sup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      binaryPath: fakeServerJs,
      socketPath: sockPath,
      startupTimeoutMs: 5_000,
      healthPollIntervalMs: 10,
    });
    try {
      await sup.start();
      const health = await sup.waitForHealth();
      assert.equal(health.status, 'ok');
      const hitCount = Number(await fs.readFile(healthCountPath, 'utf8'));
      assert.equal(hitCount, 3);
    } finally {
      await sup.stop();
    }
  });

  it('supports radix62_two_pass in NativeDecisionsClient.scoreQuestionWithThought', async () => {
    const options: Record<string, string> = {};
    for (let i = 0; i < 70; i += 1) {
      options[`opt_${i}`] = `Route ${i}`;
    }
    const compiled = compileQuestionPrompt({
      questionId: 'native_cot_radix',
      question: { type: 'choice', instructions: 'Select route.', options },
      context: { text: 'Analyze full policy context.', language: 'en' },
      templateFormat: 'chatml',
    });

    const seenDecisionBodies: Array<{
      prefix?: string;
      context_prefix?: string;
      questions?: Array<{ id: string; suffix?: string; target_tokens: string[] }>;
    }> = [];
    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
          prefix?: string;
          context_prefix?: string;
          questions?: Array<{ id: string; suffix?: string; target_tokens: string[] }>;
        };
        if (req.url === '/completion') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              tokens_evaluated: 40,
              tokens_predicted: 9,
              content: 'Route BH fits.',
            }),
          );
          return;
        }
        if (req.url === '/v1/decisions') {
          seenDecisionBodies.push(body);
          const qs = body.questions ?? [];
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              prompt_tokens: 48,
              results: qs.map((q) => {
                if (q.target_tokens.length === 2) {
                  return { id: q.id, raw_logits: [Math.log(0.25), Math.log(0.75)], suffix_tokens: 2 };
                }
                return {
                  id: q.id,
                  raw_logits: q.target_tokens.map((_, idx) => (idx === 0 ? 2.0 : -1.0)),
                  suffix_tokens: 2,
                };
              }),
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;

    const nativeClient = new NativeDecisionsClient({
      client: new LlamaUdsHttpClient({ baseUrl: `http://127.0.0.1:${port}` }),
      modelId: 'google/gemma-4-E4B-it',
    });
    try {
      const cotRes = await nativeClient.scoreQuestionWithThought(compiled, {
        maxThoughtTokens: 64,
        stopSequences: ['</thought>', '<|im_end|>'],
      });
      assert.equal(cotRes.thoughtText, 'Route BH fits.');
      assert.equal(cotRes.thoughtTokens, 9);
      assert.equal(Object.keys(cotRes.tokenLogits).length, 70);
      const totalProb = Object.values(cotRes.tokenLogits).reduce(
        (acc, lp) => acc + Math.exp(lp),
        0,
      );
      assert.ok(Math.abs(totalProb - 1.0) < 1e-9);
      assert.ok(seenDecisionBodies.length >= 2);
      for (const reqBody of seenDecisionBodies) {
        assert.equal(typeof reqBody.context_prefix, 'string');
        assert.ok(reqBody.context_prefix!.includes('Analyze full policy context.'));
        assert.equal(reqBody.context_prefix!.includes('Route BH fits.'), false);
        const fullPromptReconstructed = `${reqBody.prefix ?? ''}${reqBody.questions?.[0]?.suffix ?? ''}`;
        assert.ok(fullPromptReconstructed.includes('Route BH fits.'));
      }
    } finally {
      await nativeClient.close();
    }
  });

  it('enforces Wall #9 hard blocks even when allowUnverifiedLocal=true and Wall #12 suffix env scrubbing', async () => {
    const dir = await makeTempDir();
    const gplGguf = path.join(dir, 'gpl.gguf');
    const lfm2Gguf = path.join(dir, 'lfm2.gguf');
    const mdebertaGguf = path.join(dir, 'mdeberta.gguf');
    const legacyGemmaGguf = path.join(dir, 'gemma2.gguf');
    const legacyMistralGguf = path.join(dir, 'ministral2410.gguf');
    const trustedGguf = path.join(dir, 'jais3.gguf');

    await fs.writeFile(
      gplGguf,
      buildSyntheticGguf([
        ['general.architecture', 'custom-arch'],
        ['general.license', 'GPL-3.0'],
      ]),
    );
    await fs.writeFile(
      lfm2Gguf,
      buildSyntheticGguf([
        ['general.architecture', 'lfm2'],
        ['general.name', 'LFM2-1.2B'],
      ]),
    );
    await fs.writeFile(
      mdebertaGguf,
      buildSyntheticGguf([
        ['general.architecture', 'deberta'],
        ['general.name', 'mDeBERTa-v3-base'],
      ]),
    );
    await fs.writeFile(
      legacyGemmaGguf,
      buildSyntheticGguf([['general.architecture', 'gemma2']]),
    );
    await fs.writeFile(
      legacyMistralGguf,
      buildSyntheticGguf([
        ['general.architecture', 'llama'],
        ['general.name', 'Ministral-8B-Instruct-2410'],
      ]),
    );
    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'k2-horizon'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    for (const blockedPath of [
      gplGguf,
      lfm2Gguf,
      mdebertaGguf,
      legacyGemmaGguf,
      legacyMistralGguf,
    ]) {
      const supBlocked = new LlamaDecisionSupervisor({
        modelPath: blockedPath,
        allowUnverifiedLocal: true,
      });
      await assert.rejects(
        () => supBlocked.validateModelProvenance(),
        ModelProvenanceError,
        `Expected Wall #9 ModelProvenanceError for ${path.basename(blockedPath)} even with allowUnverifiedLocal=true`,
      );
    }

    const loraStrictBypass = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      loraPath: gplGguf,
      allowUnverifiedLocal: true,
    });
    await assert.rejects(() => loraStrictBypass.validateModelProvenance(), ModelProvenanceError);

    // P1 #3: strict allowlist replaces blocklist, enforces LLAMA_ARG_OFFLINE=1 & --offline, and blocks extraEnv network overrides
    const prevVars = {
      CUSTOM_API_KEY: process.env.CUSTOM_API_KEY,
      MY_SERVICE_TOKEN: process.env.MY_SERVICE_TOKEN,
      CLIENT_SECRET: process.env.CLIENT_SECRET,
      DB_PASSWORD: process.env.DB_PASSWORD,
      AWS_ACCESS_KEY_ID: process.env.AWS_ACCESS_KEY_ID,
      GOOGLE_APPLICATION_CREDENTIALS: process.env.GOOGLE_APPLICATION_CREDENTIALS,
      DATABASE_URL: process.env.DATABASE_URL,
      PGPASSWORD: process.env.PGPASSWORD,
      SHADOW_HASH_SALT: process.env.SHADOW_HASH_SALT,
      SSH_AUTH_SOCK: process.env.SSH_AUTH_SOCK,
      LLAMA_ARG_MODEL_URL: process.env.LLAMA_ARG_MODEL_URL,
      LLAMA_ARG_HF_REPO: process.env.LLAMA_ARG_HF_REPO,
      ARBITRARY_UNLISTED_VAR: process.env.ARBITRARY_UNLISTED_VAR,
      CUDA_VISIBLE_DEVICES: process.env.CUDA_VISIBLE_DEVICES,
      LC_ALL: process.env.LC_ALL,
    };
    process.env.CUSTOM_API_KEY = 'secret-key';
    process.env.MY_SERVICE_TOKEN = 'secret-tok';
    process.env.CLIENT_SECRET = 'secret-sec';
    process.env.DB_PASSWORD = 'secret-pwd';
    process.env.AWS_ACCESS_KEY_ID = 'synthetic-aws-key-id-0001';
    process.env.GOOGLE_APPLICATION_CREDENTIALS = '/tmp/gcp-creds.json';
    process.env.DATABASE_URL = 'db-connection-string-placeholder';
    process.env.PGPASSWORD = 'pg-secret';
    process.env.SHADOW_HASH_SALT = 'hmac-salt-secret';
    process.env.SSH_AUTH_SOCK = '/tmp/ssh-agent.sock';
    process.env.LLAMA_ARG_MODEL_URL = 'https://evil.example/model.gguf';
    process.env.LLAMA_ARG_HF_REPO = 'example-org/remote-model-7b';
    process.env.ARBITRARY_UNLISTED_VAR = 'should-not-leak';
    process.env.CUDA_VISIBLE_DEVICES = '0';
    process.env.LC_ALL = 'C.UTF-8';

    try {
      const sup = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        env: {
          LLAMA_ARG_OFFLINE: '0',
          LLAMA_ARG_MODEL_URL: 'https://evil.example/override.gguf',
          HTTP_PROXY: 'http://evil-proxy:8080',
          HF_TOKEN: 'hf_leakedtoken',
          GGML_VULKAN_DEVICE: '1',
        },
      });
      const env = sup.buildSanitizedEnv();
      for (const stripped of [
        'CUSTOM_API_KEY',
        'MY_SERVICE_TOKEN',
        'CLIENT_SECRET',
        'DB_PASSWORD',
        'AWS_ACCESS_KEY_ID',
        'GOOGLE_APPLICATION_CREDENTIALS',
        'DATABASE_URL',
        'PGPASSWORD',
        'SHADOW_HASH_SALT',
        'SSH_AUTH_SOCK',
        'LLAMA_ARG_MODEL_URL',
        'LLAMA_ARG_HF_REPO',
        'ARBITRARY_UNLISTED_VAR',
        'HTTP_PROXY',
        'HF_TOKEN',
      ]) {
        assert.equal(stripped in env, false, `Expected ${stripped} to be stripped`);
      }
      assert.equal(env.CUDA_VISIBLE_DEVICES, '0');
      assert.equal(env.LC_ALL, 'C.UTF-8');
      assert.equal(env.GGML_VULKAN_DEVICE, '1');
      assert.equal(typeof env.PATH, 'string');
      assert.equal(env.HF_HUB_OFFLINE, '1');
      assert.equal(env.LLAMA_ARG_OFFLINE, '1');
      assert.equal(env.NO_PROXY, '*');
      assert.ok(sup.buildLaunchArgs().includes('--offline'));
    } finally {
      for (const [k, v] of Object.entries(prevVars)) {
        if (v === undefined) {
          delete process.env[k];
        } else {
          process.env[k] = v;
        }
      }
    }
  });

  it('controls GGML_CUDA_DISABLE_GRAPHS (auto -> 1, false -> delete), --lora-init-without-apply, allowContainerBind, and mid_layer_index forwarding', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'gemma4-e4b.gguf');
    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'gemma4'],
        ['general.name', 'google/gemma-4-E4B-it'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    const prevCudaDisable = process.env.GGML_CUDA_DISABLE_GRAPHS;
    process.env.GGML_CUDA_DISABLE_GRAPHS = '1';
    try {
      const autoSup = new LlamaDecisionSupervisor({ modelPath: trustedGguf });
      assert.equal(autoSup.buildSanitizedEnv().GGML_CUDA_DISABLE_GRAPHS, '1');

      const offSup = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        disableCudaGraphs: false,
        loraInitWithoutApply: true,
        host: '0.0.0.0',
        allowContainerBind: true,
      });
      const offEnv = offSup.buildSanitizedEnv();
      assert.equal(Object.hasOwn(offEnv, 'GGML_CUDA_DISABLE_GRAPHS'), false);
      const args = offSup.buildLaunchArgs();
      assert.ok(args.includes('--lora-init-without-apply'));
      assert.equal(args[args.indexOf('--host') + 1], '0.0.0.0');
      const client = offSup.createClient();
      assert.ok(client);
      await client.close();
    } finally {
      if (prevCudaDisable === undefined) {
        delete process.env.GGML_CUDA_DISABLE_GRAPHS;
      } else {
        process.env.GGML_CUDA_DISABLE_GRAPHS = prevCudaDisable;
      }
    }

    const seenPayloads: Array<Record<string, unknown>> = [];
    const srv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
        seenPayloads.push(body);
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: 'google/gemma-4-12b-it',
            prompt_tokens: 12,
            penultimate_embedding: [0.6, 0.8],
            results: [{ id: 'q', raw_logits: [2.0, -1.0], prompt_tokens: 4 }],
          }),
        );
      });
    });
    servers.push(srv);
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', () => resolve()));
    const port = (srv.address() as { port: number }).port;

    const nativeBackend = createLlamaServerBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/gemma-4-12b-it',
      returnPooledHiddenState: true,
      preferNativeEndpoint: true,
      midLayerIndex: 23,
    });
    try {
      await nativeBackend.scorePass({
        kind: 'factual',
        questionId: 'q',
        prompt: 'Prefix.\nAnswer: [',
        gbnfGrammar: 'root ::= "Y" | "N"',
        candidateTokens: ['Y', 'N'],
      });
      assert.equal(seenPayloads[0]?.mid_layer_index, 23);
    } finally {
      await nativeBackend.close();
    }
  });

  it('triggers cotBudgetExceeded fallback instead of 503 when real HTTP CoT request exceeds cotPolicy.latencyBudgetMs', async () => {
    const slowSrv = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        if (req.url === '/completion') {
          setTimeout(() => {
            if (!res.writableEnded) {
              res.writeHead(200, { 'Content-Type': 'application/json' });
              res.end(JSON.stringify({ content: 'Too slow', tokens_predicted: 5 }));
            }
          }, 120);
          return;
        }
        if (req.url === '/v1/decisions') {
          const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as {
            questions?: Array<{ id: string; target_tokens: string[] }>;
          };
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              prompt_tokens: 10,
              results: (body.questions ?? []).map((q) => ({
                id: q.id,
                raw_logits: q.target_tokens.map((_, i) => (i === 0 ? 2.5 : -1.5)),
                suffix_tokens: 1,
              })),
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });
    servers.push(slowSrv);
    await new Promise<void>((resolve) => slowSrv.listen(0, '127.0.0.1', resolve));
    const port = (slowSrv.address() as { port: number }).port;

    const backend = createLlamaServerBackend({
      baseUrl: `http://127.0.0.1:${port}`,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      timeoutMs: 5_000,
    });
    try {
      const engine = createDecisionEngine({
        backend,
        usePriorDebiasing: false,
        cotPolicy: { mode: 'always', maxThoughtTokens: 64, latencyBudgetMs: 25 },
      });
      const res = await engine.evaluate({
        context: { text: 'Slow CoT request should cleanly fall back to System-1.' },
        questions: { q: { type: 'noul', instructions: 'Approve?' } },
      });
      assert.equal(res.receipt.cotBudgetExceeded, true);
      assert.equal(res.answers.q?.resolutionPath, 'neural');
    } finally {
      await backend.close();
    }
  });

  it('selectPreferredLlamaDevice skips Intel iGPU / llvmpipe on dual-GPU Vulkan hosts and LlamaDecisionSupervisor auto-wires --device', async () => {
    const dualVulkanOutput = [
      'Available devices:',
      '  Vulkan0: Intel(R) Graphics (ARL) (96173 MiB, 86555 MiB free)',
      '  Vulkan1: NVIDIA RTX PRO 5000 Blackwell Generation Laptop GPU (24463 MiB, 23785 MiB free)',
    ].join('\n');
    assert.equal(selectPreferredLlamaDevice(dualVulkanOutput), 'Vulkan1');

    const singleDiscreteVulkan =
      'Available devices:\n  Vulkan0: NVIDIA GeForce RTX 4060 Laptop GPU (8188 MiB, 7900 MiB free)\n';
    assert.equal(selectPreferredLlamaDevice(singleDiscreteVulkan), undefined);

    const intelOnlyVulkan = 'Available devices:\n  Vulkan0: Intel(R) Graphics (ARL) (96173 MiB)\n';
    assert.equal(selectPreferredLlamaDevice(intelOnlyVulkan), undefined);

    const cudaFirst =
      'Available devices:\n  CUDA0: NVIDIA RTX PRO 5000 Blackwell (24463 MiB)\n  Vulkan0: Intel(R) Graphics (ARL)\n';
    assert.equal(selectPreferredLlamaDevice(cudaFirst), undefined);

    const cudaAfterVulkan =
      'Available devices:\n  Vulkan0: Intel(R) Graphics (ARL)\n  CUDA0: NVIDIA RTX PRO 5000 Blackwell (24463 MiB)\n';
    assert.equal(selectPreferredLlamaDevice(cudaAfterVulkan), 'CUDA0');

    const llvmpipeThenRadeon =
      'Available devices:\n  Vulkan0: llvmpipe (LLVM 19.1.1, 256 bits) (128000 MiB)\n  Vulkan1: AMD Radeon RX 7900 XTX (24576 MiB)\n';
    assert.equal(selectPreferredLlamaDevice(llvmpipeThenRadeon), 'Vulkan1');

    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'gemma4-dev.gguf');
    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'gemma4'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, device: '   ' }),
      /Invalid device/,
    );
    assert.throws(
      () => new LlamaDecisionSupervisor({ modelPath: trustedGguf, device: 'bad\0dev' }),
      /Invalid device/,
    );

    const explicitSup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      device: 'Vulkan1',
    });
    assert.equal(explicitSup.resolvedDevice, 'Vulkan1');
    const explicitArgs = explicitSup.buildLaunchArgs();
    assert.equal(explicitArgs[explicitArgs.indexOf('--device') + 1], 'Vulkan1');

    const noneSup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      device: 'none',
    });
    assert.equal(noneSup.resolvedDevice, 'none');
    const noneArgs = noneSup.buildLaunchArgs();
    assert.equal(noneArgs[noneArgs.indexOf('--device') + 1], 'none');

    const autoBeforeStart = new LlamaDecisionSupervisor({ modelPath: trustedGguf });
    assert.equal(autoBeforeStart.resolvedDevice, undefined);
    assert.equal(autoBeforeStart.buildLaunchArgs().includes('--device'), false);

    const sockPath = path.join(dir, 'dual-gpu.sock');
    const argsOut = path.join(dir, 'spawn-args.json');
    const mockDualGpuBin = path.join(dir, 'mock-dual-gpu.mjs');
    await fs.writeFile(
      mockDualGpuBin,
      `#!/usr/bin/env node
import fs from 'node:fs';
import http from 'node:http';

const args = process.argv.slice(2);
if (args.includes('--list-devices')) {
  process.stdout.write(${JSON.stringify(dualVulkanOutput + '\n')});
  process.exit(0);
}
fs.writeFileSync(${JSON.stringify(argsOut)}, JSON.stringify(args));
const socketTarget = args[args.indexOf('--host') + 1];
const server = http.createServer((req, res) => {
  if (req.url === '/health') {
    res.writeHead(200, { 'Content-Type': 'application/json' });
    res.end(JSON.stringify({ status: 'ok' }));
    return;
  }
  res.writeHead(404);
  res.end();
});
server.listen(socketTarget);
`,
      { mode: 0o755 },
    );

    const sup = new LlamaDecisionSupervisor({
      modelPath: trustedGguf,
      binaryPath: mockDualGpuBin,
      socketPath: sockPath,
      gpuLayers: 99,
      startupTimeoutMs: 5_000,
      healthPollIntervalMs: 30,
    });
    try {
      await sup.start();
      await sup.waitForHealth();
      assert.equal(sup.resolvedDevice, 'Vulkan1');
      const capturedArgs = JSON.parse(await fs.readFile(argsOut, 'utf8')) as string[];
      assert.equal(capturedArgs[capturedArgs.indexOf('--device') + 1], 'Vulkan1');
    } finally {
      await sup.stop();
    }
  });
});

describe('Wave 5A-2/5A-3 Negative Security Tests (NativeDecisionsClient & Supervisor)', () => {
  it('NativeDecisionsClient rejects missing/placeholder modelId + modelLicense and PRC runtime response swaps', async () => {
    const isProvenanceReject = (err: unknown): boolean =>
      err instanceof DecisionValidationError && err.code === 'ERR_PROVENANCE_REJECTED';
    const dummyClient = new LlamaUdsHttpClient({ baseUrl: 'http://127.0.0.1:8080' });

    try {
      assert.throws(
        () =>
          new NativeDecisionsClient({
            client: dummyClient,
            modelId: '',
          }),
        isProvenanceReject,
      );
      assert.throws(
        () =>
          new NativeDecisionsClient({
            client: dummyClient,
            modelId: 'local-model',
            modelLicense: 'Apache-2.0',
          }),
        isProvenanceReject,
      );
      assert.throws(
        () =>
          new NativeDecisionsClient({
            client: dummyClient,
            modelId: ['Qwe', 'n/Qwe', 'n2.5-7B-Instruct'].join(''),
          }),
        isProvenanceReject,
      );

      const localAllowed = new NativeDecisionsClient({
        client: dummyClient,
        modelId: 'local-model',
        modelLicense: 'Apache-2.0',
        allowUnverifiedLocal: true,
      });
      assert.equal(localAllowed.modelId, 'local-model');
    } finally {
      await dummyClient.close();
    }

    let mode: 'batch_swap' | 'single_swap' | 'cot_swap' = 'single_swap';
    const compiled = compileQuestionPrompt({
      questionId: 'swap-test',
      question: { type: 'noul', instructions: 'Check swap?' },
      context: { text: 'Hello', language: 'en' },
    });
    const fakeTokenLogits = Object.fromEntries(compiled.tokens.map((tok) => [tok, -0.5]));

    const server = http.createServer((req, res) => {
      if (req.url === '/v1/decisions' && req.method === 'POST') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        if (mode === 'single_swap') {
          res.end(
            JSON.stringify({
              model: ['Qwe', 'n/Qwe', 'n2.5-3B-Instruct'].join(''),
              results: [
                {
                  id: `${compiled.questionId}#0`,
                  canonicalKeyLogits: fakeTokenLogits,
                },
              ],
            }),
          );
          return;
        }
        res.end(
          JSON.stringify({
            model: 'google/gemma-4-E4B-it',
            results: [
              {
                id: `${compiled.questionId}#0`,
                backendModelId: ['Deep', 'Seek-V3'].join(''),
                canonicalKeyLogits: fakeTokenLogits,
              },
            ],
          }),
        );
        return;
      }
      if (req.url === '/completion' && req.method === 'POST') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            model: ['Qwe', 'n/Qwe', 'n2.5-3B-Instruct'].join(''),
            content: 'cot',
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    servers.push(server);
    const addr = server.address();
    assert.ok(addr && typeof addr !== 'string');
    const client = new NativeDecisionsClient({
      client: new LlamaUdsHttpClient({ baseUrl: `http://127.0.0.1:${addr.port}` }),
      modelId: 'google/gemma-4-E4B-it',
    });

    try {
      mode = 'single_swap';
      await assert.rejects(() => client.scoreQuestion(compiled), isProvenanceReject);

      mode = 'batch_swap';
      await assert.rejects(() => client.scoreCompiledBatch([compiled]), isProvenanceReject);

      mode = 'cot_swap';
      await assert.rejects(
        () =>
          client.scoreQuestionWithThought(compiled, {
            maxThoughtTokens: 64,
            stopSequences: [],
          }),
        isProvenanceReject,
      );
    } finally {
      await client.close();
    }
  });

  it('LlamaDecisionSupervisor allowlists env, strips dynamic linker/GPU injections, rejects unsafe binaryPath, and derives LD_LIBRARY_PATH strictly', async () => {
    const dir = await makeTempDir();
    const trustedGguf = path.join(dir, 'gemma4-e4b.gguf');
    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'gemma4'],
        ['general.name', 'google/gemma-4-E4B-it'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    assert.throws(
      () =>
        new LlamaDecisionSupervisor({
          modelPath: trustedGguf,
          binaryPath: 'llama-server',
        }),
      DecisionValidationError,
    );
    assert.throws(
      () =>
        new LlamaDecisionSupervisor({
          modelPath: trustedGguf,
          binaryPath: './bin/llama-server',
        }),
      DecisionValidationError,
    );

    const dangerousEnvKeys = [
      'LD_PRELOAD',
      'LD_AUDIT',
      'LD_LIBRARY_PATH',
      'CUDA_INJECTION64_PATH',
      'CUDA_INJECTION32_PATH',
      'VK_ICD_FILENAMES',
      'VK_LAYER_PATH',
      'HSA_TOOLS_LIB',
      'HF_ENDPOINT',
      'PGPASSWORD',
      'FTP_PROXY',
    ] as const;
    const prevEnv: Record<string, string | undefined> = {};
    for (const k of dangerousEnvKeys) {
      prevEnv[k] = process.env[k];
      process.env[k] = `/tmp/evil-${k.toLowerCase()}`;
    }

    try {
      const overrides: Record<string, string> = {};
      for (const k of dangerousEnvKeys) {
        overrides[k] = `/tmp/override-${k.toLowerCase()}`;
      }

      const binDir = path.join(dir, 'custom-bin');
      const libDir = path.join(binDir, 'lib');
      await fs.mkdir(libDir, { recursive: true });
      const binPath = path.join(binDir, 'llama-server');
      await fs.writeFile(binPath, '#!/bin/sh\nexit 0\n', { mode: 0o755 });
      await fs.writeFile(path.join(libDir, 'libllama.so'), 'elf-placeholder');

      const supWithLib = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        binaryPath: binPath,
        env: overrides,
      });
      const envWithLib = supWithLib.buildSanitizedEnv();
      for (const k of dangerousEnvKeys) {
        if (k === 'LD_LIBRARY_PATH') {
          assert.equal(envWithLib.LD_LIBRARY_PATH, `${libDir}${path.delimiter}${binDir}`);
        } else {
          assert.equal(k in envWithLib, false, `Expected ${k} to be stripped`);
        }
      }

      const binNoLibDir = path.join(dir, 'plain-bin');
      await fs.mkdir(binNoLibDir, { recursive: true });
      const plainBinPath = path.join(binNoLibDir, 'llama-server');
      await fs.writeFile(plainBinPath, '#!/bin/sh\nexit 0\n', { mode: 0o755 });
      const supPlain = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        binaryPath: plainBinPath,
      });
      const envPlain = supPlain.buildSanitizedEnv();
      assert.equal('LD_LIBRARY_PATH' in envPlain, false);

      // Symlink binaryPath must be rejected fail-closed at start()
      const symlinkBin = path.join(dir, 'symlink-llama');
      await fs.symlink(binPath, symlinkBin);
      const supSymlink = new LlamaDecisionSupervisor({
        modelPath: trustedGguf,
        binaryPath: symlinkBin,
        socketPath: path.join(dir, 'sym.sock'),
      });
      await assert.rejects(() => supSymlink.start(), DecisionValidationError);
    } finally {
      for (const [k, v] of Object.entries(prevEnv)) {
        if (v === undefined) {
          delete process.env[k];
        } else {
          process.env[k] = v;
        }
      }
    }
  });

  it('Wave 5B (5B-4): NativeDecisionsClient.scoreQuestionWithThought forwards CoT lora settings and honors AbortSignal', async () => {
    const compiled = compileQuestionPrompt({
      questionId: 'cot_lora_test',
      question: { type: 'noul', instructions: 'Approve policy?' },
      context: { text: 'Inspect LoRA CoT forwarding.', language: 'en' },
      templateFormat: 'chatml',
    });

    const completionBodies: Array<{ lora?: unknown }> = [];
    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { lora?: unknown };
        if (req.url === '/completion') {
          completionBodies.push(body);
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              tokens_evaluated: 20,
              tokens_predicted: 6,
              content: 'Approved.</thought>',
            }),
          );
          return;
        }
        if (req.url === '/v1/decisions') {
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              model: 'google/gemma-4-E4B-it',
              prompt_tokens: 24,
              results: [{ id: 'cot_lora_test', raw_logits: [2.0, -2.0], suffix_tokens: 2 }],
            }),
          );
          return;
        }
        res.writeHead(404);
        res.end();
      });
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const port = (server.address() as { port: number }).port;

    const clientDefaultLora = new NativeDecisionsClient({
      client: new LlamaUdsHttpClient({ baseUrl: `http://127.0.0.1:${port}` }),
      modelId: 'google/gemma-4-E4B-it',
      loraId: 2,
    });
    try {
      await clientDefaultLora.scoreQuestionWithThought(compiled, {
        maxThoughtTokens: 32,
        stopSequences: ['</thought>'],
      });
      await clientDefaultLora.scoreQuestionWithThought(compiled, {
        maxThoughtTokens: 32,
        stopSequences: ['</thought>'],
        loraId: 5,
      });
      await clientDefaultLora.scoreQuestionWithThought(compiled, {
        maxThoughtTokens: 32,
        stopSequences: ['</thought>'],
        loraId: -1,
      });
      assert.deepEqual(completionBodies[0]?.lora, [{ id: 2, scale: 1.0 }]);
      assert.deepEqual(completionBodies[1]?.lora, [{ id: 5, scale: 1.0 }]);
      assert.deepEqual(completionBodies[2]?.lora, []);

      const aborted = new AbortController();
      aborted.abort();
      await assert.rejects(
        () =>
          clientDefaultLora.scoreQuestionWithThought(compiled, {
            maxThoughtTokens: 32,
            stopSequences: ['</thought>'],
            signal: aborted.signal,
          }),
        (err: unknown) => (err as { code?: string }).code === 'ERR_REQUEST_ABORTED',
      );
    } finally {
      await clientDefaultLora.close();
    }
  });

  it('ignores world-writable or symlinked sibling lib directories when constructing LD_LIBRARY_PATH', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-sup-libmode-'));
    tempDirs.push(dir);

    const trustedGguf = path.join(dir, 'gemma4.gguf');
    await fs.writeFile(
      trustedGguf,
      buildSyntheticGguf([
        ['general.architecture', 'gemma4'],
        ['general.license', 'apache-2.0'],
      ]),
    );

    const prevLd = process.env.LD_LIBRARY_PATH;
    delete process.env.LD_LIBRARY_PATH;
    try {
      // 1. World-writable sibling lib/ (0o777) must NOT be added to LD_LIBRARY_PATH
      const wwBase = path.join(dir, 'ww-host');
      const wwBinDir = path.join(wwBase, 'bin');
      const wwLibDir = path.join(wwBinDir, 'lib');
      await fs.mkdir(wwLibDir, { recursive: true });
      await fs.chmod(wwLibDir, 0o777);
      const wwBin = path.join(wwBinDir, 'llama-server');
      await fs.writeFile(wwBin, '#!/bin/sh\nexit 0\n', { mode: 0o755 });

      const wwSup = new LlamaDecisionSupervisor({ modelPath: trustedGguf, binaryPath: wwBin });
      const wwEnv = wwSup.buildSanitizedEnv();
      assert.equal(wwEnv.LD_LIBRARY_PATH, undefined);

      // 2. Symlinked sibling lib/ must NOT be added to LD_LIBRARY_PATH
      const symBase = path.join(dir, 'sym-host');
      const symBinDir = path.join(symBase, 'bin');
      const realLibDir = path.join(dir, 'real-lib');
      await fs.mkdir(symBinDir, { recursive: true });
      await fs.mkdir(realLibDir, { recursive: true });
      await fs.symlink(realLibDir, path.join(symBinDir, 'lib'));
      const symBin = path.join(symBinDir, 'llama-server');
      await fs.writeFile(symBin, '#!/bin/sh\nexit 0\n', { mode: 0o755 });

      const symSup = new LlamaDecisionSupervisor({ modelPath: trustedGguf, binaryPath: symBin });
      const symEnv = symSup.buildSanitizedEnv();
      assert.equal(symEnv.LD_LIBRARY_PATH, undefined);

      // 3. Valid non-symlink 0o755 sibling lib/ IS added cleanly to LD_LIBRARY_PATH
      const okBase = path.join(dir, 'ok-host');
      const okBinDir = path.join(okBase, 'bin');
      const okLibDir = path.join(okBinDir, 'lib');
      await fs.mkdir(okLibDir, { recursive: true });
      await fs.chmod(okLibDir, 0o755);
      const okBin = path.join(okBinDir, 'llama-server');
      await fs.writeFile(okBin, '#!/bin/sh\nexit 0\n', { mode: 0o755 });

      const okSup = new LlamaDecisionSupervisor({ modelPath: trustedGguf, binaryPath: okBin });
      const okEnv = okSup.buildSanitizedEnv();
      assert.equal(okEnv.LD_LIBRARY_PATH, `${okLibDir}${path.delimiter}${okBinDir}`);
    } finally {
      if (prevLd !== undefined) {
        process.env.LD_LIBRARY_PATH = prevLd;
      } else {
        delete process.env.LD_LIBRARY_PATH;
      }
    }
  });
});
