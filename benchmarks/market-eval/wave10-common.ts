import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { computeSignedNgramSketch128d, normalizeTextForOod } from '../../packages/core/dist/index.js';
import { sampleNvidiaVramMib, sampleProcessRssMib, type NvidiaVramSample } from './local-runners.ts';

export const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
export const HOLDOUT_DIR = path.join(REPO_ROOT, 'benchmarks', 'wave10-holdouts');
export const HOLDOUT_LOCKFILE_PATH = path.join(HOLDOUT_DIR, 'HOLDOUT-LOCKFILE.sha256');
export const OUT_DIR = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results', 'wave10');
export const TMP_DIR = path.join(REPO_ROOT, '.j-decision', 'tmp');
export const CUDA_BINARY_PATH = path.join(REPO_ROOT, '.j-decision', 'bin', 'llama-server-decisions');
export const ARTIFACTS_Q4_DIR = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'v1.0.0-final',
  'artifacts-v1',
  'q4_0',
);
export const HOST_PATH_LEAK_REGEX = /\/(?:home|workspace)\/[^\s"']+/;

export function repoRel(absPath: string): string {
  return path.relative(REPO_ROOT, absPath).split(path.sep).join('/');
}

export function sha256FileHex(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(1024 * 1024);
  try {
    let n = 0;
    while ((n = fs.readSync(fd, buf, 0, buf.length, null)) > 0) {
      hash.update(n === buf.length ? buf : buf.subarray(0, n));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

export function gitHeadSha(): string {
  return execFileSync('git', ['rev-parse', 'HEAD'], { cwd: REPO_ROOT, encoding: 'utf8' }).trim();
}

export function loadJsonl<T>(filePath: string): T[] {
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
}

export function verifyHoldoutLockfile(): string {
  const raw = fs.readFileSync(HOLDOUT_LOCKFILE_PATH, 'utf8');
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const match = /^([a-f0-9]{64})\s+(.+)$/.exec(trimmed);
    if (!match?.[1] || !match?.[2]) {
      throw new Error(`Invalid HOLDOUT-LOCKFILE line: ${trimmed}`);
    }
    const target = path.join(HOLDOUT_DIR, match[2]);
    if (sha256FileHex(target) !== match[1]) {
      throw new Error(`HOLDOUT-LOCKFILE SHA-256 mismatch for ${match[2]}`);
    }
  }
  return sha256FileHex(HOLDOUT_LOCKFILE_PATH);
}

export function assertNoHostPathLeak(serialized: string, label: string): void {
  const m = HOST_PATH_LEAK_REGEX.exec(serialized);
  if (m) {
    throw new Error(`ERR_HOST_PATH_LEAK (${label}): found host path literal "${m[0]}"`);
  }
}

export function writeJsonWithSha256(filePath: string, payload: unknown): string {
  const text = JSON.stringify(payload, null, 2) + '\n';
  assertNoHostPathLeak(text, path.basename(filePath));
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, text, 'utf8');
  const sha = crypto.createHash('sha256').update(text, 'utf8').digest('hex');
  fs.writeFileSync(`${filePath}.sha256`, `${sha}  ${path.basename(filePath)}\n`, 'utf8');
  return sha;
}

export function writeJsonlWithSha256(filePath: string, rows: readonly unknown[]): string {
  const lines = rows.map((r) => JSON.stringify(r)).join('\n') + '\n';
  assertNoHostPathLeak(lines, path.basename(filePath));
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, lines, 'utf8');
  const sha = crypto.createHash('sha256').update(lines, 'utf8').digest('hex');
  fs.writeFileSync(`${filePath}.sha256`, `${sha}  ${path.basename(filePath)}\n`, 'utf8');
  return sha;
}

export function makePrivateSocketPath(prefix: string): string {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  fs.chmodSync(TMP_DIR, 0o700);
  return path.join(TMP_DIR, `${prefix}-${process.pid}-${Date.now()}.sock`);
}

export function queryNvidiaComputeAppsCsv(): string {
  try {
    return execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
  } catch {
    return '';
  }
}

export interface GpuAppVramEntry {
  readonly pid: number;
  readonly usedMib: number;
}

export interface GpuProcessVramSample {
  readonly computeMib: number | null;
  readonly graphicsMib: number | null;
  readonly activeComputeApps: readonly GpuAppVramEntry[];
  readonly activeGraphicsApps: readonly GpuAppVramEntry[];
}

export function parseNvidiaAppsCsv(csv: string): GpuAppVramEntry[] {
  const out: GpuAppVramEntry[] = [];
  for (const line of csv.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    const parts = trimmed.split(',').map((s) => s.trim());
    const p = Number(parts[0]);
    const mem = Number(parts[1]);
    if (Number.isInteger(p) && p > 0) {
      out.push({ pid: p, usedMib: Number.isFinite(mem) ? mem : 0 });
    }
  }
  return out;
}

export function parseGpuProcessVramFromCsvs(
  pid: number | undefined,
  computeCsv: string,
  graphicsCsv: string,
): GpuProcessVramSample {
  const activeComputeApps = parseNvidiaAppsCsv(computeCsv);
  const activeGraphicsApps = parseNvidiaAppsCsv(graphicsCsv);
  let computeMib: number | null = null;
  let graphicsMib: number | null = null;
  if (pid !== undefined && pid > 0) {
    for (const app of activeComputeApps) {
      if (app.pid === pid) {
        computeMib = computeMib === null ? app.usedMib : Math.max(computeMib, app.usedMib);
      }
    }
    for (const app of activeGraphicsApps) {
      if (app.pid === pid) {
        graphicsMib = graphicsMib === null ? app.usedMib : Math.max(graphicsMib, app.usedMib);
      }
    }
  }
  return { computeMib, graphicsMib, activeComputeApps, activeGraphicsApps };
}

export function sampleGpuProcessVramMib(pid: number | undefined): GpuProcessVramSample {
  let computeCsv = '';
  let graphicsCsv = '';
  try {
    computeCsv = execFileSync(
      'nvidia-smi',
      ['--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
  } catch {
    computeCsv = '';
  }
  try {
    graphicsCsv = execFileSync(
      'nvidia-smi',
      ['--query-graphics-apps=pid,used_memory', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    ).trim();
  } catch {
    graphicsCsv = '';
  }
  return parseGpuProcessVramFromCsvs(pid, computeCsv, graphicsCsv);
}

export function checkZeroGpuLayerOffloadFromStderr(stderr: string): boolean {
  if (/offloaded\s+[1-9]\d*\/\d+\s+layers\s+to\s+GPU/i.test(stderr)) {
    return false;
  }
  if (/(?:CUDA|Vulkan|ROCm)\d+\s+(?:model|KV)\s+buffer\s+size\s*=\s*[1-9]/i.test(stderr)) {
    return false;
  }
  return true;
}

export function sampleComputeProcessVramMib(pid: number | undefined): number | null {
  if (pid === undefined || pid <= 0) return null;
  return sampleGpuProcessVramMib(pid).computeMib;
}

export function createMultiPidVramTracker(baselineDeviceUsedMib: number) {
  let devicePeakVramMib = baselineDeviceUsedMib;
  let rssPeakMib = 0;
  const processPeaks = new Map<number, number>();

  const record = (pids: readonly number[]): void => {
    const dev = sampleNvidiaVramMib();
    if (dev.usedMib > devicePeakVramMib) {
      devicePeakVramMib = dev.usedMib;
    }
    for (const pid of pids) {
      if (pid <= 0) continue;
      const pv = sampleComputeProcessVramMib(pid);
      if (pv !== null) {
        const prev = processPeaks.get(pid) ?? 0;
        if (pv > prev) processPeaks.set(pid, pv);
      }
      const rss = sampleProcessRssMib(pid);
      if (rss.hwmMib > rssPeakMib) rssPeakMib = rss.hwmMib;
    }
  };

  const snapshot = () => {
    let processSumMib = 0;
    for (const v of processPeaks.values()) processSumMib += v;
    return {
      baselineDeviceUsedMib,
      devicePeakVramMib,
      deviceDeltaVramMib: Math.max(0, devicePeakVramMib - baselineDeviceUsedMib),
      processPeakSumVramMib: processPeaks.size > 0 ? processSumMib : null,
      rssPeakMib: Math.round(rssPeakMib * 10) / 10,
      perPidVramMib: Object.fromEntries(processPeaks),
    };
  };

  return { record, snapshot };
}

export function extractWord5Grams(text: string): Set<string> {
  const norm = normalizeTextForOod(text);
  const words = norm.split(/\s+/).filter(Boolean);
  const out = new Set<string>();
  for (let i = 0; i <= words.length - 5; i++) {
    out.add(words.slice(i, i + 5).join(' '));
  }
  return out;
}

export function assertZeroWord5GramOverlap(
  candidateTexts: readonly string[],
  evalTexts: readonly string[],
  label: string,
): number {
  const evalGrams = new Set<string>();
  for (const t of evalTexts) {
    for (const g of extractWord5Grams(t)) evalGrams.add(g);
  }
  let overlapCount = 0;
  for (const c of candidateTexts) {
    for (const g of extractWord5Grams(c)) {
      if (evalGrams.has(g)) {
        overlapCount += 1;
        throw new Error(`ERR_LEAK_5GRAM (${label}): colliding word 5-gram "${g}"`);
      }
    }
  }
  return overlapCount;
}

export function tokenizeBilingualBm25(text: string): string[] {
  const norm = normalizeTextForOod(text).replace(/[^\p{L}\p{N}_]+/gu, ' ');
  return norm.split(/\s+/).filter((t) => t.length >= 2);
}

export function cosineSimilarity(a: readonly number[], b: readonly number[]): number {
  let dot = 0;
  let na = 0;
  let nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    const x = a[i]!;
    const y = b[i]!;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

export function assertMaxNgramSketchCosineBelow(
  candidateTexts: readonly string[],
  evalTexts: readonly string[],
  maxCosine: number,
  label: string,
): { readonly maxObservedCosine: number } {
  const evalSketches = evalTexts.map((t) => computeSignedNgramSketch128d(t));
  let maxObservedCosine = -1;
  for (let i = 0; i < candidateTexts.length; i++) {
    const cSketch = computeSignedNgramSketch128d(candidateTexts[i]!);
    for (let j = 0; j < evalSketches.length; j++) {
      const eSketch = evalSketches[j]!;
      let dot = 0;
      for (let d = 0; d < 128; d++) {
        dot += cSketch[d]! * eSketch[d]!;
      }
      if (dot > maxObservedCosine) {
        maxObservedCosine = dot;
      }
      if (dot >= maxCosine) {
        throw new Error(
          `ERR_LEAK_COSINE (${label}): candidate[${i}] vs eval[${j}] sketch cosine ${dot.toFixed(4)} >= ${maxCosine}`,
        );
      }
    }
  }
  return { maxObservedCosine: Number(Math.max(0, maxObservedCosine).toFixed(4)) };
}

export interface Single24Gb4bPlus32bVerdict {
  readonly status: 'INFEASIBLE_SINGLE_24GB' | 'FEASIBLE';
  readonly hostTotalVramMib: number;
  readonly hostReservedVramMib: number;
  readonly headlessAllocatableVramMib: number;
  readonly baselineHostUsedMib: number;
  readonly liveFreeVramMib: number;
  readonly observedDualContextOverheadMib: number;
  readonly standalone4bVramMib: number;
  readonly standalone32bZeroTokVramMib: number;
  readonly combinedProcessSumMib: number;
  readonly projectedHeadlessDemandMib: number;
  readonly projectedLiveDeviceDemandMib: number;
  readonly infeasibleHeadless: boolean;
  readonly infeasibleOnHost: boolean;
  readonly note: string;
}

export function evaluateSingle24Gb4bPlus32bFeasibility(input: {
  readonly hostVram: NvidiaVramSample;
  readonly fallbackTotalVramMib?: number;
  readonly standalone4bVramMib: number;
  readonly standalone32bZeroTokVramMib: number;
  readonly observedDualContextOverheadMib: number;
}): Single24Gb4bPlus32bVerdict {
  const hostTotalVramMib =
    input.hostVram.totalMib > 0 ? input.hostVram.totalMib : (input.fallbackTotalVramMib ?? 24463);
  const hostReservedVramMib = Math.max(0, input.hostVram.reservedMib);
  const headlessAllocatableVramMib = Math.max(0, hostTotalVramMib - hostReservedVramMib);
  const baselineHostUsedMib = Math.max(0, input.hostVram.usedMib);
  const liveFreeVramMib =
    input.hostVram.freeMib > 0
      ? input.hostVram.freeMib
      : Math.max(0, headlessAllocatableVramMib - baselineHostUsedMib);
  const observedDualContextOverheadMib = Math.max(0, Number(input.observedDualContextOverheadMib.toFixed(1)));
  const combinedProcessSumMib = Number((input.standalone4bVramMib + input.standalone32bZeroTokVramMib).toFixed(1));
  const projectedHeadlessDemandMib = Number((combinedProcessSumMib + observedDualContextOverheadMib).toFixed(1));
  const projectedLiveDeviceDemandMib = Number(
    (baselineHostUsedMib + combinedProcessSumMib + observedDualContextOverheadMib).toFixed(1),
  );
  const infeasibleHeadless = projectedHeadlessDemandMib > headlessAllocatableVramMib;
  const infeasibleOnHost =
    projectedLiveDeviceDemandMib > headlessAllocatableVramMib || projectedHeadlessDemandMib > liveFreeVramMib;
  const status: 'INFEASIBLE_SINGLE_24GB' | 'FEASIBLE' =
    infeasibleHeadless || infeasibleOnHost ? 'INFEASIBLE_SINGLE_24GB' : 'FEASIBLE';

  const note = infeasibleHeadless
    ? `4B (${input.standalone4bVramMib} MiB) + 32B (${input.standalone32bZeroTokVramMib} MiB) + dual-context overhead (${observedDualContextOverheadMib} MiB) = ${projectedHeadlessDemandMib} MiB exceeds headless allocatable GPU memory (${headlessAllocatableVramMib} MiB = ${hostTotalVramMib} MiB total - ${hostReservedVramMib} MiB driver/firmware reserved); Pooled Cluster / dual-node LAN RPC topology required.`
    : infeasibleOnHost
      ? `4B + 32B projected live demand (${projectedLiveDeviceDemandMib} MiB including ${baselineHostUsedMib} MiB baseline host usage) exceeds allocatable GPU memory (${headlessAllocatableVramMib} MiB; live free ${liveFreeVramMib} MiB) on this workstation; Pooled Cluster / dual-node LAN RPC topology required.`
      : `4B + 32B projected live demand (${projectedLiveDeviceDemandMib} MiB) fits within allocatable GPU memory (${headlessAllocatableVramMib} MiB; live free ${liveFreeVramMib} MiB).`;

  return {
    status,
    hostTotalVramMib,
    hostReservedVramMib,
    headlessAllocatableVramMib,
    baselineHostUsedMib,
    liveFreeVramMib,
    observedDualContextOverheadMib,
    standalone4bVramMib: input.standalone4bVramMib,
    standalone32bZeroTokVramMib: input.standalone32bZeroTokVramMib,
    combinedProcessSumMib,
    projectedHeadlessDemandMib,
    projectedLiveDeviceDemandMib,
    infeasibleHeadless,
    infeasibleOnHost,
    note,
  };
}

export function quantile(sortedAsc: readonly number[], q: number): number {
  if (sortedAsc.length === 0) return 0;
  const idx = Math.min(sortedAsc.length - 1, Math.max(0, Math.floor(q * (sortedAsc.length - 1))));
  return sortedAsc[idx]!;
}
