#!/usr/bin/env node
/**
 * Sequential CPU-Pinned `google/embeddinggemma-2` MRL 128D Feature Extractor (`Wave 1.2`)
 *
 * Launches a single air-gapped `llama-server --embedding --pooling mean -ngl 0` process over
 * POSIX Mode 0660 UDS (`CUDA_VISIBLE_DEVICES=""`, `HF_HUB_OFFLINE=1`, `0.0 B` WAN egress),
 * verifies sealed LOCKFILE.sha256 & GGUF Gate J provenance, extracts 128D L2-normalized MRL
 * embeddings for all N=1,200 items, and cleanly stops/unlinks before returning.
 */

import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  inspectGgufHeaderFile,
  verifyModelProvenance,
} from '../../packages/core/dist/index.js';
import {
  LlamaServerHttpError,
  LlamaUdsHttpClient,
} from '../../packages/llama-cpp/dist/index.js';
import { parseBenchmarkJsonl, type BenchmarkItem } from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

const SCRUBBED_ENV_KEYS = new Set([
  'OPENAI_API_KEY',
  'GEMINI_API_KEY',
  'GOOGLE_API_KEY',
  'ANTHROPIC_API_KEY',
  'XAI_API_KEY',
  'GROK_API_KEY',
  'HF_TOKEN',
  'HUGGING_FACE_HUB_TOKEN',
  'HTTP_PROXY',
  'HTTPS_PROXY',
  'ALL_PROXY',
  'http_proxy',
  'https_proxy',
  'all_proxy',
]);

interface ExtractCliArgs {
  readonly datasetDir: string;
  readonly modelPath: string;
  readonly binaryPath: string;
  readonly socketPath: string;
  readonly outCalPath: string;
  readonly outAllPath: string;
  readonly summaryOutPath?: string;
  readonly mrlDim: number;
  readonly ctxSize: number;
  readonly batchSize: number;
  readonly ubatchSize: number;
}

function parseArgs(argv: readonly string[]): ExtractCliArgs {
  const benchDir = path.dirname(fileURLToPath(import.meta.url));
  const repoRoot = path.resolve(benchDir, '..', '..');
  let datasetDir = path.join(benchDir, 'dataset');
  let modelPath = process.env.J_DECISION_EMBED_MODEL_GGUF?.trim() ?? '';
  let binaryPath = process.env.J_DECISION_LLAMA_BIN?.trim() ?? '';
  let socketPath = '/tmp/jd-embed.sock';
  let outCalPath = '/tmp/j-decision-wave12/embed-cal-128d.jsonl';
  let outAllPath = '/tmp/j-decision-wave12/embed-all-128d.jsonl';
  let summaryOutPath: string | undefined;
  let mrlDim = 128;
  let ctxSize = 4096;
  let batchSize = 512;
  let ubatchSize = 512;

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--dataset' && next) {
      datasetDir = path.resolve(next);
      i += 1;
    } else if (arg === '--model' && next) {
      modelPath = path.resolve(next);
      i += 1;
    } else if (arg === '--binary' && next) {
      binaryPath = path.resolve(next);
      i += 1;
    } else if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--out-cal' && next) {
      outCalPath = path.resolve(next);
      i += 1;
    } else if (arg === '--out-all' && next) {
      outAllPath = path.resolve(next);
      i += 1;
    } else if (arg === '--summary-out' && next) {
      summaryOutPath = path.resolve(next);
      i += 1;
    } else if (arg === '--mrl-dim' && next) {
      mrlDim = Number(next);
      i += 1;
    } else if (arg === '--ctx-size' && next) {
      ctxSize = Number(next);
      i += 1;
    } else if (arg === '--batch-size' && next) {
      batchSize = Number(next);
      i += 1;
    } else if (arg === '--ubatch-size' && next) {
      ubatchSize = Number(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!modelPath) {
    throw new Error('Missing embedding model path: pass --model <path.gguf> or set J_DECISION_EMBED_MODEL_GGUF.');
  }
  if (!binaryPath) {
    throw new Error('Missing llama-server binary path: pass --binary <path> or set J_DECISION_LLAMA_BIN.');
  }
  if (!socketPath.endsWith('.sock') || Buffer.byteLength(socketPath, 'utf8') > 107) {
    throw new Error(`Invalid UDS socketPath "${socketPath}" (must end in .sock and be <= 107 bytes).`);
  }
  if (!Number.isInteger(mrlDim) || mrlDim < 1) {
    throw new Error(`Invalid --mrl-dim "${mrlDim}".`);
  }

  return {
    datasetDir,
    modelPath,
    binaryPath,
    socketPath,
    outCalPath,
    outAllPath,
    ...(summaryOutPath !== undefined ? { summaryOutPath } : {}),
    mrlDim,
    ctxSize,
    batchSize,
    ubatchSize,
  };
}

function buildSanitizedCpuEnv(): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [k, v] of Object.entries(process.env)) {
    if (v !== undefined && !SCRUBBED_ENV_KEYS.has(k)) {
      out[k] = v;
    }
  }
  out.NO_PROXY = '*';
  out.no_proxy = '*';
  out.HF_HUB_OFFLINE = '1';
  out.CUDA_VISIBLE_DEVICES = '';
  return out;
}

function readProcStatusMib(pid: number): { readonly rssMib: number | null; readonly hwmMib: number | null } {
  try {
    const raw = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
    const parseKb = (key: string): number | null => {
      const m = raw.match(new RegExp(`^${key}:\\s+(\\d+)\\s+kB`, 'm'));
      return m ? Number(m[1]) / 1024 : null;
    };
    return {
      rssMib: parseKb('VmRSS'),
      hwmMib: parseKb('VmHWM'),
    };
  } catch {
    return { rssMib: null, hwmMib: null };
  }
}

function readGpuUsedMib(): number | null {
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    );
    const first = out.trim().split(/\r?\n/)[0];
    const val = Number(first);
    return Number.isFinite(val) ? val : null;
  } catch {
    return null;
  }
}

function sliceAndNormalizeMrl(rawVec: readonly number[], dim: number): number[] {
  if (rawVec.length < dim) {
    throw new Error(`Embedding vector length ${rawVec.length} < requested MRL dimension ${dim}.`);
  }
  const sliced = new Array<number>(dim);
  let normSq = 0;
  for (let i = 0; i < dim; i++) {
    const v = rawVec[i]!;
    if (!Number.isFinite(v)) {
      throw new Error(`Non-finite embedding value at index ${i}.`);
    }
    sliced[i] = v;
    normSq += v * v;
  }
  if (normSq <= 0) {
    throw new Error('Zero-norm embedding returned by llama-server.');
  }
  const invNorm = 1 / Math.sqrt(normSq);
  for (let i = 0; i < dim; i++) {
    sliced[i] = sliced[i]! * invNorm;
  }
  return sliced;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function stopChildAndCleanupSocket(child: ChildProcess | undefined, socketPath: string): Promise<void> {
  try {
    if (child !== undefined && child.exitCode === null && child.signalCode === null) {
      await new Promise<void>((resolve) => {
        let doneFlag = false;
        const finish = (): void => {
          if (doneFlag) return;
          doneFlag = true;
          clearTimeout(timer);
          resolve();
        };
        child.once('exit', finish);
        child.once('error', finish);
        const timer = setTimeout(() => {
          if (!doneFlag) child.kill('SIGKILL');
        }, 5000);
        child.kill('SIGTERM');
      });
    }
  } finally {
    try {
      await fsp.unlink(socketPath);
    } catch (err) {
      const code = (err as { code?: unknown })?.code;
      if (code !== 'ENOENT') throw err;
    }
  }
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const benchBase = path.dirname(args.datasetDir);
  const lockRes = verifyDatasetLockfile({
    baseDir: benchBase,
    lockfilePath: path.join(benchBase, 'LOCKFILE.sha256'),
    requireReadOnlyMode: true,
  });
  if (!lockRes.ok) {
    throw new Error(`LOCKFILE verification failed: ${lockRes.errors.join('; ')}`);
  }

  const header = await inspectGgufHeaderFile(args.modelPath);
  const prov = verifyModelProvenance({ header, fileName: path.basename(args.modelPath) });
  if (!prov.trusted || prov.prcFlagged) {
    throw new Error(`Embedding model provenance rejected: ${prov.reason}`);
  }
  const modelSha256 = sha256File(args.modelPath);

  const items: BenchmarkItem[] = [];
  for (const fname of ['cal.jsonl', 'test.jsonl', 'ood.jsonl']) {
    const raw = fs.readFileSync(path.join(args.datasetDir, fname), 'utf8');
    const parsed = parseBenchmarkJsonl(raw);
    if (parsed.errors.length > 0) {
      throw new Error(`Schema errors in ${fname}: ${parsed.errors[0]}`);
    }
    items.push(...parsed.items);
  }

  await fsp.mkdir(path.dirname(args.socketPath), { recursive: true, mode: 0o750 });
  try {
    await fsp.unlink(args.socketPath);
  } catch (err) {
    if ((err as { code?: unknown })?.code !== 'ENOENT') throw err;
  }

  const vramBeforeMib = readGpuUsedMib();
  const launchArgs = [
    '-m',
    args.modelPath,
    '--embedding',
    '--pooling',
    'mean',
    '--ctx-size',
    String(args.ctxSize),
    '-b',
    String(args.batchSize),
    '-ub',
    String(args.ubatchSize),
    '--no-webui',
    '-ngl',
    '0',
    '--host',
    args.socketPath,
  ];

  let stderrTail = '';
  let exitInfo: { code: number | null; signal: NodeJS.Signals | null } | undefined;
  let spawnErr: Error | undefined;
  const child = spawn(args.binaryPath, launchArgs, {
    shell: false,
    stdio: ['ignore', 'pipe', 'pipe'],
    env: buildSanitizedCpuEnv(),
  });

  child.stderr?.on('data', (chunk: Buffer | string) => {
    stderrTail = (stderrTail + chunk.toString()).slice(-16 * 1024);
  });
  child.stdout?.on('data', (chunk: Buffer | string) => {
    stderrTail = (stderrTail + chunk.toString()).slice(-16 * 1024);
  });
  child.once('error', (err) => {
    spawnErr = err;
  });
  child.once('exit', (code, signal) => {
    exitInfo = { code, signal };
  });

  const client = new LlamaUdsHttpClient({ socketPath: args.socketPath, defaultTimeoutMs: 30_000 });
  const calRows: string[] = [];
  const allRows: string[] = [];
  let peakVramMib = vramBeforeMib;
  let rssMib: number | null = null;
  let hwmMib: number | null = null;
  let nativeDim = 0;
  const tStart = performance.now();

  try {
    const deadline = Date.now() + 45_000;
    let chmodApplied = false;
    let healthy = false;
    while (Date.now() <= deadline) {
      if (spawnErr !== undefined) throw spawnErr;
      if (exitInfo !== undefined) {
        throw new Error(`llama-server exited early (${exitInfo.code}/${exitInfo.signal}): ${stderrTail}`);
      }
      if (!chmodApplied) {
        try {
          await fsp.chmod(args.socketPath, 0o660);
          chmodApplied = true;
        } catch (err) {
          if ((err as { code?: unknown })?.code !== 'ENOENT') throw err;
        }
      }
      try {
        const h = await client.getJson<{ status?: string }>('/health', 2000);
        if (h.status === 'ok' || h.status === undefined) {
          if (!chmodApplied) {
            await fsp.chmod(args.socketPath, 0o660);
            chmodApplied = true;
          }
          healthy = true;
          break;
        }
      } catch (err) {
        if (err instanceof LlamaServerHttpError && err.statusCode !== 503) throw err;
      }
      await delay(150);
    }
    if (!healthy) {
      throw new Error(`Timed out waiting for embedding llama-server /health: ${stderrTail}`);
    }

    for (let idx = 0; idx < items.length; idx++) {
      const item = items[idx]!;
      const resp = await client.postJson<{
        readonly data?: readonly { readonly embedding?: readonly number[] }[];
        readonly embedding?: readonly number[];
      }>('/v1/embeddings', { input: item.contextText });

      const rawVec = resp.data?.[0]?.embedding ?? resp.embedding;
      if (!Array.isArray(rawVec) || rawVec.length === 0) {
        throw new Error(`Empty embedding returned for item "${item.id}".`);
      }
      if (nativeDim === 0) nativeDim = rawVec.length;

      const mrlVec = sliceAndNormalizeMrl(rawVec, args.mrlDim);
      allRows.push(
        JSON.stringify({
          id: item.id,
          embedding: mrlVec,
          featureSource: 'external_embedder',
        }),
      );
      if (item.split === 'cal') {
        calRows.push(
          JSON.stringify({
            id: item.id,
            language: item.language,
            embedding: mrlVec,
            featureSource: 'external_embedder',
          }),
        );
      }

      if (idx === 0 || idx === items.length - 1 || (idx + 1) % 300 === 0) {
        const procMem = child.pid !== undefined ? readProcStatusMib(child.pid) : { rssMib: null, hwmMib: null };
        if (procMem.rssMib !== null) rssMib = Math.max(rssMib ?? 0, procMem.rssMib);
        if (procMem.hwmMib !== null) hwmMib = Math.max(hwmMib ?? 0, procMem.hwmMib);
        const curVram = readGpuUsedMib();
        if (curVram !== null) peakVramMib = Math.max(peakVramMib ?? 0, curVram);
      }
    }
  } finally {
    await client.close();
    await stopChildAndCleanupSocket(child, args.socketPath);
  }

  const elapsedMs = performance.now() - tStart;
  const vramAfterMib = readGpuUsedMib();

  fs.mkdirSync(path.dirname(args.outCalPath), { recursive: true });
  fs.writeFileSync(args.outCalPath, calRows.join('\n') + '\n', 'utf8');
  fs.mkdirSync(path.dirname(args.outAllPath), { recursive: true });
  fs.writeFileSync(args.outAllPath, allRows.join('\n') + '\n', 'utf8');

  const summary = {
    schemaVersion: 1,
    status: 'COMPLETE',
    lockfileSha256: lockRes.lockfileSha256,
    modelId: prov.resolvedModelId ?? 'google/embeddinggemma-2',
    modelSha256,
    provenanceStatus: prov.status,
    nativeDimension: nativeDim,
    mrlDimension: args.mrlDim,
    totalItems: allRows.length,
    calItems: calRows.length,
    elapsedMs: Number(elapsedMs.toFixed(2)),
    msPerItem: Number((elapsedMs / Math.max(1, allRows.length)).toFixed(3)),
    rssMib: rssMib !== null ? Number(rssMib.toFixed(1)) : null,
    hwmMib: hwmMib !== null ? Number(hwmMib.toFixed(1)) : null,
    vramBeforeMib,
    peakVramMib,
    vramAfterMib,
    wanEgressBytes: 0,
    calEmbeddingsSha256: sha256File(args.outCalPath),
    allEmbeddingsSha256: sha256File(args.outAllPath),
  };

  if (args.summaryOutPath !== undefined) {
    fs.mkdirSync(path.dirname(args.summaryOutPath), { recursive: true });
    fs.writeFileSync(args.summaryOutPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
    fs.writeFileSync(
      `${args.summaryOutPath}.sha256`,
      `${sha256File(args.summaryOutPath)}  ${path.basename(args.summaryOutPath)}\n`,
      'utf8',
    );
  }

  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err: unknown) => {
  console.error(`❌ [extract-embeddings] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
