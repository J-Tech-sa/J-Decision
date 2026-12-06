#!/usr/bin/env node
// SPDX-License-Identifier: Apache-2.0
/**
 * Wave 3.4-Pre Mandatory $0 Local RTX 4060 Gemma 4 `<|think|>` Live Smoke (0.0 B WAN):
 *   - Smoke A: 50-item stratified DecisionPivot (`phase0_pilot.jsonl`, 21 groups / 13 families)
 *     `<|think|>` A/B on RUN-041 (`J-Decision-4B` F16 LoRA, `cotMaxTokens = 1024`).
 *   - Smoke B: 10-item (5 contrast pairs across 5 families) `<|think|>` verification on
 *     stock `google/gemma-4-12b-it` (`j-star-12b.gguf`, `-ngl <= 32`, `cotMaxTokens = 512`).
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  LOCAL_PATHS,
  requireLocalPath,
  sampleNvidiaVramMib,
  startLocalLlamaServer,
  type ManagedLlamaServer,
} from './local-runners.ts';
import { computeSuiteMetrics } from './metrics.ts';
import { runSystem2CotForItem } from './run-wave33c-full-eval.ts';
import type { ExternalDecisionItem, ModelPredictionRow } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const DEFAULT_OUT_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'wave-3.4-pre-think-ab-smoke.json',
);

function repoRel(p: string): string {
  const rel = path.relative(REPO_ROOT, p);
  return rel.startsWith('..') ? path.basename(p) : rel;
}

function sha256FileStream(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(4 * 1024 * 1024);
  try {
    while (true) {
      const bytesRead = fs.readSync(fd, buf, 0, buf.length, null);
      if (bytesRead <= 0) break;
      hash.update(bytesRead === buf.length ? buf : buf.subarray(0, bytesRead));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function loadJsonl<T>(filePath: string): T[] {
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as T);
}

export function selectStratifiedSmoke50(items: readonly ExternalDecisionItem[]): {
  readonly items: ExternalDecisionItem[];
  readonly groupCount: number;
  readonly familyCount: number;
} {
  const byFamily = new Map<string, Map<string, ExternalDecisionItem[]>>();
  for (const it of items) {
    let fMap = byFamily.get(it.family);
    if (!fMap) {
      fMap = new Map();
      byFamily.set(it.family, fMap);
    }
    const gk = it.groupId ?? it.id;
    const grp = fMap.get(gk) ?? [];
    grp.push(it);
    fMap.set(gk, grp);
  }

  const families = Array.from(byFamily.keys()).sort();
  const selected: ExternalDecisionItem[] = [];
  const usedGroups = new Set<string>();
  let round = 0;
  while (selected.length < 50 && round < 20) {
    let addedAny = false;
    for (const fam of families) {
      const groups = Array.from(byFamily.get(fam)!.entries()).filter(([, arr]) => arr.length >= 2);
      if (round < groups.length) {
        const [gk, arr] = groups[round]!;
        if (!usedGroups.has(gk) && selected.length + arr.length <= 50) {
          usedGroups.add(gk);
          selected.push(...arr);
          addedAny = true;
        }
      }
    }
    if (!addedAny) break;
    round += 1;
  }

  return {
    items: selected,
    groupCount: usedGroups.size,
    familyCount: new Set(selected.map((it) => it.family)).size,
  };
}

export function selectContrastSmoke10(items: readonly ExternalDecisionItem[]): {
  readonly items: ExternalDecisionItem[];
  readonly groupCount: number;
  readonly familyCount: number;
} {
  const targetFamilies = ['clause_change', 'policy_case', 'filter_match', 'toolcall_valid', 'answerable_facts'];
  const selected: ExternalDecisionItem[] = [];
  const usedGroups = new Set<string>();
  for (const fam of targetFamilies) {
    const byGroup = new Map<string, ExternalDecisionItem[]>();
    for (const it of items) {
      if (it.family !== fam) continue;
      const gk = it.groupId ?? it.id;
      const arr = byGroup.get(gk) ?? [];
      arr.push(it);
      byGroup.set(gk, arr);
    }
    const pairEntry = Array.from(byGroup.entries()).find(([, arr]) => arr.length === 2);
    if (!pairEntry) {
      throw new Error(`Could not find a 2-item contrast pair for family "${fam}" in phase0_pilot.`);
    }
    usedGroups.add(pairEntry[0]);
    selected.push(...pairEntry[1]);
  }
  return {
    items: selected,
    groupCount: usedGroups.size,
    familyCount: new Set(selected.map((it) => it.family)).size,
  };
}

interface ThinkArmResult {
  readonly enableGemmaThink: boolean;
  readonly itemCount: number;
  readonly pairCount: number;
  readonly accuracy: number;
  readonly pairAccuracy: number | null;
  readonly flipOrderAccuracy: number | null;
  readonly emptyThoughtCount: number;
  readonly emptyThoughtRate: number;
  readonly meanThoughtChars: number;
  readonly outputTokensTotal: number;
  readonly meanOutputTokens: number;
  readonly hitCapCount: number;
  readonly hitCapRate: number;
  readonly latencyP50Ms: number;
  readonly peakVramMib: number;
  readonly parseFailCount: number;
}

async function runThinkArm(params: {
  readonly tag: string;
  readonly items: readonly ExternalDecisionItem[];
  readonly socketPath: string;
  readonly maxStateChars: number;
  readonly cotMaxTokens: number;
  readonly enableGemmaThink: boolean;
}): Promise<ThinkArmResult> {
  const rows: ModelPredictionRow[] = [];
  let emptyThoughtCount = 0;
  let sumThoughtChars = 0;
  let peakVramMib = sampleNvidiaVramMib().usedMib;

  for (let i = 0; i < params.items.length; i++) {
    const item = params.items[i]!;
    const { row, meta } = await runSystem2CotForItem({
      item,
      socketPath: params.socketPath,
      modelLabel: `${params.tag}-${params.enableGemmaThink ? 'think' : 'nothink'}`,
      maxStateChars: params.maxStateChars,
      cotMaxTokens: params.cotMaxTokens,
      enableGemmaThink: params.enableGemmaThink,
    });
    rows.push(row);
    if (meta.emptyThought) emptyThoughtCount += 1;
    sumThoughtChars += meta.thoughtChars;
    if ((i + 1) % 10 === 0 || i + 1 === params.items.length) {
      const curVram = sampleNvidiaVramMib().usedMib;
      peakVramMib = Math.max(peakVramMib, curVram);
      process.stderr.write(
        `[${params.tag}:think=${String(params.enableGemmaThink)}] ${i + 1}/${params.items.length} (empty=${emptyThoughtCount}, vram=${curVram} MiB)...\n`,
      );
    }
  }

  const metrics = computeSuiteMetrics({
    modelLabel: `${params.tag}-${params.enableGemmaThink ? 'think' : 'nothink'}`,
    modeLabel: 'zero_shot',
    testRows: rows,
    useCalibrated: false,
  });
  const outTok = rows.reduce((s, r) => s + r.outputTokens, 0);
  const hitCapCount = rows.filter((r) => r.outputTokens >= params.cotMaxTokens - 1).length;
  return {
    enableGemmaThink: params.enableGemmaThink,
    itemCount: rows.length,
    pairCount: metrics.pairCount,
    accuracy: Number(metrics.accuracy.toFixed(4)),
    pairAccuracy: metrics.pairAccuracy !== null ? Number(metrics.pairAccuracy.toFixed(4)) : null,
    flipOrderAccuracy:
      metrics.flipOrderAccuracy !== null ? Number(metrics.flipOrderAccuracy.toFixed(4)) : null,
    emptyThoughtCount,
    emptyThoughtRate: Number((emptyThoughtCount / Math.max(1, rows.length)).toFixed(4)),
    meanThoughtChars: Number((sumThoughtChars / Math.max(1, rows.length)).toFixed(1)),
    outputTokensTotal: outTok,
    meanOutputTokens: Number((outTok / Math.max(1, rows.length)).toFixed(2)),
    hitCapCount,
    hitCapRate: Number((hitCapCount / Math.max(1, rows.length)).toFixed(4)),
    latencyP50Ms: Number(metrics.latencyP50Ms.toFixed(1)),
    peakVramMib,
    parseFailCount: metrics.parseFailCount,
  };
}

function cleanupTempSockets(): void {
  if (!fs.existsSync(LOCAL_PATHS.tmpDir)) return;
  for (const name of fs.readdirSync(LOCAL_PATHS.tmpDir)) {
    if (name.startsWith('think-ab-') && name.endsWith('.sock')) {
      fs.rmSync(path.join(LOCAL_PATHS.tmpDir, name), { force: true });
    }
  }
}

async function main(): Promise<void> {
  const phase0Path = path.join(REPO_ROOT, '.j-decision', 'market-eval-data', 'decisionpivot-core', 'phase0_pilot.jsonl');
  const lora4bPath = path.join(
    REPO_ROOT,
    'training',
    'checkpoints',
    'wave33c-e4b-full',
    'j-decision-e4b-rlcd-f16.gguf',
  );
  const base4bPath = requireLocalPath('baseModelGguf');
  const base12bPath = requireLocalPath('trunk12bGguf');

  for (const p of [phase0Path, LOCAL_PATHS.llamaDecisionsBin, base4bPath, lora4bPath, base12bPath]) {
    if (!fs.existsSync(p)) {
      throw new Error(`Missing required local asset for Wave 3.4-Pre live smoke: ${repoRel(p)}`);
    }
  }

  const allPilot = loadJsonl<ExternalDecisionItem>(phase0Path);
  const smoke50 = selectStratifiedSmoke50(allPilot);
  const smoke10 = selectContrastSmoke10(allPilot);
  if (smoke50.items.length !== 50 || smoke10.items.length !== 10) {
    throw new Error(`Unexpected smoke subset lengths: ${smoke50.items.length}, ${smoke10.items.length}`);
  }

  const base4bSha = sha256FileStream(base4bPath);
  const lora4bSha = sha256FileStream(lora4bPath);
  const stock12bSha = sha256FileStream(base12bPath);

  cleanupTempSockets();

  // Smoke A: RUN-041 4B <|think|> A/B (50 items, cotMaxTokens=1024, ctx=8192, ngl=99)
  let arm4bNoThink: ThinkArmResult;
  let arm4bThink: ThinkArmResult;
  const srv4b = await startLocalLlamaServer({
    name: 'think-ab-4b',
    modelPath: base4bPath,
    loraPath: lora4bPath,
    ctxSize: 8192,
    parallel: 1,
    gpuLayers: 99,
    cacheRamMib: 0,
    swaFull: true,
    maxVramMib: 7702,
  });
  try {
    arm4bNoThink = await runThinkArm({
      tag: 'run041-4b-smoke50',
      items: smoke50.items,
      socketPath: srv4b.socketPath,
      maxStateChars: 24000,
      cotMaxTokens: 1024,
      enableGemmaThink: false,
    });
    arm4bThink = await runThinkArm({
      tag: 'run041-4b-smoke50',
      items: smoke50.items,
      socketPath: srv4b.socketPath,
      maxStateChars: 24000,
      cotMaxTokens: 1024,
      enableGemmaThink: true,
    });
  } finally {
    await srv4b.stop();
    cleanupTempSockets();
  }

  // Smoke B: Stock Gemma 4 12B <|think|> Verification (10 items = 5 pairs, cotMaxTokens=512, ctx=8192, ngl<=32)
  let srv12b: ManagedLlamaServer | null = null;
  let selected12bNgl = 32;
  for (const ngl of [32, 24, 16, 8]) {
    try {
      srv12b = await startLocalLlamaServer({
        name: `think-ab-12b-ngl${ngl}`,
        modelPath: base12bPath,
        ctxSize: 8192,
        parallel: 1,
        gpuLayers: ngl,
        cacheRamMib: 0,
        swaFull: true,
        maxVramMib: 7702,
      });
      selected12bNgl = ngl;
      break;
    } catch (err) {
      cleanupTempSockets();
      const msg = err instanceof Error ? err.message : String(err);
      process.stderr.write(`[smoke12b] -ngl ${ngl} did not stay under VRAM cap (${msg}); trying next...\n`);
      if (ngl === 8) throw err;
    }
  }
  if (!srv12b) {
    throw new Error('Failed to start local stock 12B llama-server within 7,702 MiB VRAM limit.');
  }

  let arm12bNoThink: ThinkArmResult;
  let arm12bThink: ThinkArmResult;
  try {
    arm12bNoThink = await runThinkArm({
      tag: 'stock-12b-smoke10',
      items: smoke10.items,
      socketPath: srv12b.socketPath,
      maxStateChars: 24000,
      cotMaxTokens: 512,
      enableGemmaThink: false,
    });
    arm12bThink = await runThinkArm({
      tag: 'stock-12b-smoke10',
      items: smoke10.items,
      socketPath: srv12b.socketPath,
      maxStateChars: 24000,
      cotMaxTokens: 512,
      enableGemmaThink: true,
    });
  } finally {
    await srv12b.stop();
    cleanupTempSockets();
  }

  const pairDelta4bPp =
    arm4bThink.pairAccuracy !== null && arm4bNoThink.pairAccuracy !== null
      ? Number(((arm4bThink.pairAccuracy - arm4bNoThink.pairAccuracy) * 100).toFixed(2))
      : null;

  const receipt = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    wave: '3.4-pre',
    device: 'RTX 4060 Laptop GPU (8188 MiB)',
    wanEgressBytes: 0,
    cloudApiSpendUsd: 0,
    runpodSpendUsd: 0,
    smokeA_run041_4b_decisionPivot50: {
      modelId: 'google/gemma-4-E4B-it',
      baseModelRelPath: repoRel(base4bPath),
      baseModelSha256: base4bSha,
      loraRelPath: repoRel(lora4bPath),
      loraSha256: lora4bSha,
      ctxSize: 8192,
      gpuLayers: 99,
      cotMaxTokens: 1024,
      subset: {
        source: repoRel(phase0Path),
        itemCount: smoke50.items.length,
        groupCount: smoke50.groupCount,
        familyCount: smoke50.familyCount,
      },
      withoutGemmaThink: arm4bNoThink,
      withGemmaThink: arm4bThink,
      deltas: {
        pairAccuracyDeltaPp: pairDelta4bPp,
        accuracyDeltaPp: Number(((arm4bThink.accuracy - arm4bNoThink.accuracy) * 100).toFixed(2)),
        meanOutputTokensDelta: Number((arm4bThink.meanOutputTokens - arm4bNoThink.meanOutputTokens).toFixed(2)),
        hitCapRateDeltaPp: Number(((arm4bThink.hitCapRate - arm4bNoThink.hitCapRate) * 100).toFixed(2)),
      },
    },
    smokeB_stock_12b_decisionPivot10: {
      modelId: 'google/gemma-4-12b-it',
      modelRelPath: repoRel(base12bPath),
      modelSha256: stock12bSha,
      ctxSize: 8192,
      gpuLayers: selected12bNgl,
      cotMaxTokens: 512,
      subset: {
        source: repoRel(phase0Path),
        itemCount: smoke10.items.length,
        groupCount: smoke10.groupCount,
        familyCount: smoke10.familyCount,
      },
      withoutGemmaThink: arm12bNoThink,
      withGemmaThink: arm12bThink,
      deltas: {
        emptyThoughtCountWithoutThink: arm12bNoThink.emptyThoughtCount,
        emptyThoughtCountWithThink: arm12bThink.emptyThoughtCount,
        meanOutputTokensWithThink: arm12bThink.meanOutputTokens,
        pairAccuracyWithoutThink: arm12bNoThink.pairAccuracy,
        pairAccuracyWithThink: arm12bThink.pairAccuracy,
        nonEmptyThinkingRestored:
          arm12bThink.emptyThoughtCount < arm12bNoThink.emptyThoughtCount &&
          arm12bThink.emptyThoughtRate <= 0.5,
      },
    },
  };

  fs.mkdirSync(path.dirname(DEFAULT_OUT_PATH), { recursive: true });
  const outText = JSON.stringify(receipt, null, 2) + '\n';
  fs.writeFileSync(DEFAULT_OUT_PATH, outText, 'utf8');
  const digest = crypto.createHash('sha256').update(outText, 'utf8').digest('hex');
  fs.writeFileSync(`${DEFAULT_OUT_PATH}.sha256`, `${digest}  ${path.basename(DEFAULT_OUT_PATH)}\n`, 'utf8');
  process.stdout.write(outText);
  process.stdout.write(`Receipt sha256: ${digest}\n`);
}

const isMainEntry =
  process.argv[1] !== undefined &&
  path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1]);

if (isMainEntry) {
  main().catch((err) => {
    cleanupTempSockets();
    console.error(err);
    process.exit(1);
  });
}
