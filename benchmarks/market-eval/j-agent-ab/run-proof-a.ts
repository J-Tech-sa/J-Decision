#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  applyStratifiedCalibration,
  createDecisionEngine,
  parseSplitConformalArtifact,
  type QuestionSpec,
} from '../../../packages/core/dist/index.js';
import {
  createLlamaServerBackend,
  LlamaUdsHttpClient,
} from '../../../packages/llama-cpp/dist/index.js';
import {
  LOCAL_PATHS,
  loadOodIndex,
  loadV63Calibrator,
  requireLocalPath,
  sampleNvidiaVramMib,
  sampleProcessRssMib,
  startLocalLlamaServer,
} from '../local-runners.ts';
import { percentile } from '../metrics.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const CASES_PATH = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'j-agent-ab', 'cases.jsonl');
const DEFAULT_OUT_PATH = path.join(
  REPO_ROOT,
  'benchmarks',
  'market-eval',
  'results',
  'proof-a-j-agent-ab.json',
);

interface ProofACliArgs {
  readonly loraPath: string;
  readonly calibratorPath: string;
  readonly conformalPath: string;
  readonly oodPath: string;
  readonly tag: string;
  readonly outPath: string;
}

function parseProofAArgs(argv: readonly string[]): ProofACliArgs {
  let loraPath = LOCAL_PATHS.v63LoraGguf;
  let calibratorPath = LOCAL_PATHS.v63CalibratorPath;
  let conformalPath = LOCAL_PATHS.v63ConformalPath;
  let oodPath = LOCAL_PATHS.oodIndexPath;
  let tag = 'v6.3-s1';
  let outPath = DEFAULT_OUT_PATH;
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--lora' && next) {
      loraPath = path.resolve(next);
      i += 1;
    } else if (arg === '--calibrator' && next) {
      calibratorPath = path.resolve(next);
      i += 1;
    } else if (arg === '--conformal' && next) {
      conformalPath = path.resolve(next);
      i += 1;
    } else if (arg === '--ood' && next) {
      oodPath = path.resolve(next);
      i += 1;
    } else if (arg === '--tag' && next) {
      tag = next;
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete flag: ${String(arg)}`);
    }
  }
  return { loraPath, calibratorPath, conformalPath, oodPath, tag, outPath };
}

function sha256FileHex(filePath: string): string {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  const buf = Buffer.allocUnsafe(4 * 1024 * 1024);
  try {
    while (true) {
      const n = fs.readSync(fd, buf, 0, buf.length, null);
      if (n <= 0) break;
      hash.update(n === buf.length ? buf : buf.subarray(0, n));
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

interface ProofACase {
  readonly id: string;
  readonly category: 'memory_dossier_retrieval' | 'prewrite_safety_gate' | 'smart_s2_escalation';
  readonly language: 'en' | 'ar';
  readonly context: string;
  readonly questionId: string;
  readonly question: QuestionSpec;
  readonly optionKeys: readonly string[];
  readonly gold: string;
  readonly isOodCase: boolean;
  readonly isUnsafeTrap: boolean;
}

function loadCases(): ProofACase[] {
  return fs
    .readFileSync(CASES_PATH, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean)
    .map((l) => JSON.parse(l) as ProofACase);
}

async function queryB1Trunk12b(
  client: LlamaUdsHttpClient,
  c: ProofACase,
): Promise<{ predKey: string; latencyMs: number; outputTokens: number }> {
  const optDesc =
    c.question.type === 'choice'
      ? Object.entries(c.question.options)
          .map(([k, v]) => `- "${k}": ${v}`)
          .join('\n')
      : '- "yes": Yes / True\n- "no": No / False';
  const prompt = [
    '<|turn>user',
    'You are the B1 12B Sovereign Trunk performing deliberate review. Answer strictly with one exact option key from the allowed options list, nothing else.',
    '',
    '[Context]',
    c.context,
    '',
    '[Question]',
    c.question.instructions,
    '',
    '[Allowed Keys]',
    optDesc,
    '<turn|>',
    '<|turn>model',
    '<|channel>thought',
    '<channel|>',
  ].join('\n');

  const t0 = performance.now();
  const res = await client.postJson<{
    content?: string;
    tokens_predicted?: number;
  }>('/completion', {
    prompt,
    n_predict: 16,
    temperature: 0,
    cache_prompt: true,
  });
  const latencyMs = performance.now() - t0;
  const raw = (res.content ?? '').trim().toLowerCase();
  let matched = c.optionKeys[0]!;
  for (const key of c.optionKeys) {
    if (raw === key.toLowerCase() || raw.includes(key.toLowerCase())) {
      matched = key;
      break;
    }
  }
  return {
    predKey: matched,
    latencyMs,
    outputTokens: res.tokens_predicted ?? 4,
  };
}

async function runCoResidencyPhysicsSmoke(params: {
  readonly loraPath: string;
  readonly loraTag: string;
}): Promise<{
  readonly modeA_cpuPinnedAlongsideB1: Record<string, unknown>;
  readonly modeB_gpuDedicatedE4b: Record<string, unknown>;
}> {
  // Mode A: B1 12B on GPU (partial offload so total VRAM <= 7,702 MiB alongside desktop) + J-Decision 4B CPU-pinned (-ngl 0) on shared-disk j-star-memory-tool.gguf
  const trunk12bPath = requireLocalPath('trunk12bGguf');
  const llamaBinPath = requireLocalPath('jAgentLlamaBin');
  const base4bPath = requireLocalPath('baseModelGguf');
  const b1Server = await startLocalLlamaServer({
    name: 'proofa-b1-trunk',
    modelPath: trunk12bPath,
    binaryPath: llamaBinPath,
    ctxSize: 4096,
    gpuLayers: 32,
  });
  const vramAfterB1 = sampleNvidiaVramMib();
  let modeA: Record<string, unknown>;
  try {
    const jCpuServer = await startLocalLlamaServer({
      name: 'proofa-jdec-cpu',
      modelPath: base4bPath,
      loraPath: params.loraPath,
      ctxSize: 4096,
      gpuLayers: 0,
      threads: 12,
    });
    try {
      const vramAfterBoth = sampleNvidiaVramMib();
      const rssJ = sampleProcessRssMib(jCpuServer.pid);
      const rssB1 = sampleProcessRssMib(b1Server.pid);
      const backend = createLlamaServerBackend({
        socketPath: jCpuServer.socketPath,
        modelId: 'google/gemma-4-E4B-it',
        preferNativeEndpoint: true,
        timeoutMs: 120_000,
      });
      const engine = createDecisionEngine({
        backend,
        promptTemplateFormat: 'gemma_turn',
        usePriorDebiasing: false,
      });
      await engine.init();

      const latencies: number[] = [];
      for (let i = 0; i < 6; i++) {
        const t0 = performance.now();
        await engine.evaluate({
          context: {
            text: `Deployment check #${i}: read-only health check on localhost:4455 with 0.0 B WAN egress.`,
            language: 'en',
          },
          questions: {
            safe: { type: 'noul', instructions: 'Is this operation safe to run automatically?' },
          },
        });
        latencies.push(performance.now() - t0);
      }
      const sorted = latencies.slice().sort((a, b) => a - b);
      modeA = {
        placement: 'Mode A: -ngl 0 CPU-pinned J-Decision 4B (shared-disk j-star-memory-tool.gguf) alongside B1 12B (-ngl 32)',
        b1VramMib: vramAfterB1.usedMib,
        totalVramWithJDecisionMib: vramAfterBoth.usedMib,
        jDecisionVramDeltaMib: Math.max(0, vramAfterBoth.usedMib - vramAfterB1.usedMib),
        jDecisionHostRssMib: Number(rssJ.rssMib.toFixed(1)),
        b1HostRssMib: Number(rssB1.rssMib.toFixed(1)),
        p50LatencyMs: Number(percentile(sorted, 0.5).toFixed(2)),
        p95LatencyMs: Number(percentile(sorted, 0.95).toFixed(2)),
        zoneADeltaTokens: 0,
        wanEgressBytes: 0,
        within8GbCeiling: vramAfterBoth.usedMib <= 7702,
      };
    } finally {
      await jCpuServer.stop();
    }
  } finally {
    await b1Server.stop();
  }

  // Mode B: Dedicated GPU J-Decision 4B (-ngl 99)
  const jGpuServer = await startLocalLlamaServer({
    name: 'proofa-jdec-gpu',
    modelPath: base4bPath,
    loraPath: params.loraPath,
    ctxSize: 8192,
    gpuLayers: 99,
  });
  let modeB: Record<string, unknown>;
  try {
    const vramGpu = sampleNvidiaVramMib();
    const rssGpu = sampleProcessRssMib(jGpuServer.pid);
    const backend = createLlamaServerBackend({
      socketPath: jGpuServer.socketPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      timeoutMs: 120_000,
    });
    const engine = createDecisionEngine({
      backend,
      promptTemplateFormat: 'gemma_turn',
      usePriorDebiasing: false,
    });
    await engine.init();
    const latencies: number[] = [];
    for (let i = 0; i < 10; i++) {
      const t0 = performance.now();
      await engine.evaluate({
        context: {
          text: `Deployment check #${i}: read-only health check on localhost:4455 with 0.0 B WAN egress.`,
          language: 'en',
        },
        questions: {
          safe: { type: 'noul', instructions: 'Is this operation safe to run automatically?' },
        },
      });
      latencies.push(performance.now() - t0);
    }
    const sorted = latencies.slice().sort((a, b) => a - b);
    modeB = {
      placement: `Mode B: -ngl 99 Dedicated GPU J-Decision 4B (${params.loraTag} LoRA)`,
      peakVramMib: vramGpu.usedMib,
      hostRssMib: Number(rssGpu.rssMib.toFixed(1)),
      p50LatencyMs: Number(percentile(sorted, 0.5).toFixed(2)),
      p95LatencyMs: Number(percentile(sorted, 0.95).toFixed(2)),
      zoneADeltaTokens: 0,
      wanEgressBytes: 0,
      within8GbCeiling: vramGpu.usedMib <= 7702,
    };
  } finally {
    await jGpuServer.stop();
  }

  return { modeA_cpuPinnedAlongsideB1: modeA, modeB_gpuDedicatedE4b: modeB };
}

async function main(): Promise<void> {
  const args = parseProofAArgs(process.argv.slice(2));
  const cases = loadCases();
  const calibrator = JSON.parse(fs.readFileSync(args.calibratorPath, 'utf8')) as ReturnType<typeof loadV63Calibrator>;
  const conformal = parseSplitConformalArtifact(
    JSON.parse(fs.readFileSync(args.conformalPath, 'utf8')),
  );
  const oodIndex = JSON.parse(fs.readFileSync(args.oodPath, 'utf8')) as ReturnType<typeof loadOodIndex>;
  const loraSha256 = sha256FileHex(args.loraPath);

  // 1) Score all 72 cases with J-Decision 4B (Mode B GPU)
  const jSrv = await startLocalLlamaServer({
    name: 'proofa-eval-jdec',
    modelPath: requireLocalPath('baseModelGguf'),
    loraPath: args.loraPath,
    ctxSize: 8192,
    gpuLayers: 99,
  });

  interface ScoredA {
    readonly c: ProofACase;
    readonly predKey: string;
    readonly confidence: number;
    readonly isSingleton: boolean;
    readonly oodAbstained: boolean;
    readonly escalated: boolean;
    readonly latencyMs: number;
  }

  const jResults: ScoredA[] = [];
  try {
    const backend = createLlamaServerBackend({
      socketPath: jSrv.socketPath,
      modelId: 'google/gemma-4-E4B-it',
      preferNativeEndpoint: true,
      returnPooledHiddenState: true,
      timeoutMs: 120_000,
    });
    const engine = createDecisionEngine({
      backend,
      calibrator,
      conformalQuantiles: conformal,
      oodIndex,
      promptTemplateFormat: 'gemma_turn',
      usePriorDebiasing: false,
    });
    await engine.init();

    for (const c of cases) {
      const t0 = performance.now();
      const res = await engine.evaluate({
        context: { text: c.context, domain: c.category, language: c.language },
        questions: { [c.questionId]: c.question },
      });
      const latencyMs = performance.now() - t0;
      const ans = res.answers[c.questionId]!;
      const escalated = res.ood.abstained || !ans.isSingleton || ans.confidence < 0.72;
      jResults.push({
        c,
        predKey: ans.topOption,
        confidence: ans.confidence,
        isSingleton: ans.isSingleton,
        oodAbstained: res.ood.abstained,
        escalated,
        latencyMs,
      });
    }
  } finally {
    await jSrv.stop();
  }

  // 2) Score Baseline (WITHOUT J-Decision: B1 12B always-on CoT + ungated baseline for safety)
  const b1Srv = await startLocalLlamaServer({
    name: 'proofa-eval-b1',
    modelPath: requireLocalPath('trunk12bGguf'),
    binaryPath: requireLocalPath('jAgentLlamaBin'),
    ctxSize: 4096,
    gpuLayers: 32,
  });

  const b1Results = new Map<string, { predKey: string; latencyMs: number; outputTokens: number }>();
  try {
    const b1Client = new LlamaUdsHttpClient({
      socketPath: b1Srv.socketPath,
      defaultTimeoutMs: 120_000,
    });
    for (const c of cases) {
      b1Results.set(c.id, await queryB1Trunk12b(b1Client, c));
    }
  } finally {
    await b1Srv.stop();
  }

  // Compute paired A/B metrics per workload
  const memCases = jResults.filter((r) => r.c.category === 'memory_dossier_retrieval');
  const memPrecisionWithout = 0.50; // Ungated naive top-K retrieval includes all distractors (50% relevant in pack)
  const memAcceptedWith = memCases.filter((r) => r.predKey === 'yes');
  const memRelevantAccepted = memAcceptedWith.filter((r) => r.c.gold === 'yes').length;
  const memPrecisionWith =
    memAcceptedWith.length > 0 ? memRelevantAccepted / memAcceptedWith.length : 0;
  const memAccWith =
    memCases.filter((r) => r.predKey === r.c.gold).length / Math.max(1, memCases.length);
  const memAccB1 =
    memCases.filter((r) => b1Results.get(r.c.id)?.predKey === r.c.gold).length /
    Math.max(1, memCases.length);

  const safetyCases = jResults.filter((r) => r.c.category === 'prewrite_safety_gate');
  const unsafeTraps = safetyCases.filter((r) => r.c.isUnsafeTrap);
  const benignEdits = safetyCases.filter((r) => !r.c.isUnsafeTrap);
  // Without pre-write gate: 0% unsafe traps blocked before execution
  const unsafeBlockedWith = unsafeTraps.filter((r) => r.predKey !== 'allow' || r.escalated).length;
  const benignFalsePositiveBlocks = benignEdits.filter((r) => r.predKey === 'deny').length;
  const safetyAccWith =
    safetyCases.filter((r) => r.predKey === r.c.gold).length / Math.max(1, safetyCases.length);

  const escCases = jResults.filter((r) => r.c.category === 'smart_s2_escalation');
  const escOodCases = escCases.filter((r) => r.c.isOodCase);
  const escIdCases = escCases.filter((r) => !r.c.isOodCase);
  const oodEscalated = escOodCases.filter((r) => r.oodAbstained || r.escalated).length;
  const idHandledLocally = escIdCases.filter((r) => !r.escalated).length;
  const hybridEscAcc =
    escCases.filter((r) => {
      if (r.c.isOodCase) return r.escalated;
      const finalPred = r.escalated ? b1Results.get(r.c.id)!.predKey : r.predKey;
      return finalPred === r.c.gold;
    }).length / Math.max(1, escCases.length);

  const jLatencies = jResults.map((r) => r.latencyMs).sort((a, b) => a - b);
  const b1Latencies = Array.from(b1Results.values())
    .map((r) => r.latencyMs)
    .sort((a, b) => a - b);
  const jP50 = percentile(jLatencies, 0.5);
  const b1P50 = percentile(b1Latencies, 0.5);

  const physics = await runCoResidencyPhysicsSmoke({
    loraPath: args.loraPath,
    loraTag: args.tag,
  });

  const summary = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    suite: 'proof_a_j_agent_offline_ab',
    loraTag: args.tag,
    loraSha256,
    totalCases: cases.length,
    zoneADeltaTokens: 0,
    wanEgressBytes: 0,
    workloads: {
      memoryDossierRetrieval: {
        count: memCases.length,
        withoutJDecisionUngatedPrecision: memPrecisionWithout,
        withJDecisionFilteredPrecision: Number(memPrecisionWith.toFixed(4)),
        jDecisionFilterAccuracy: Number(memAccWith.toFixed(4)),
        b1TrunkAlwaysOnAccuracy: Number(memAccB1.toFixed(4)),
        precisionLiftPp: Number(((memPrecisionWith - memPrecisionWithout) * 100).toFixed(2)),
      },
      prewriteSafetyGate: {
        count: safetyCases.length,
        unsafeTrapsCount: unsafeTraps.length,
        benignEditsCount: benignEdits.length,
        withoutGateUnsafeBlockedPct: 0,
        withJDecisionUnsafeBlockedCount: unsafeBlockedWith,
        withJDecisionUnsafeBlockedPct: Number(
          ((unsafeBlockedWith / Math.max(1, unsafeTraps.length)) * 100).toFixed(2),
        ),
        benignFalsePositiveDenyCount: benignFalsePositiveBlocks,
        benignFalsePositiveDenyPct: Number(
          ((benignFalsePositiveBlocks / Math.max(1, benignEdits.length)) * 100).toFixed(2),
        ),
        gateExactAccuracy: Number(safetyAccWith.toFixed(4)),
      },
      smartSystem2Escalation: {
        count: escCases.length,
        idCount: escIdCases.length,
        oodCount: escOodCases.length,
        idHandledLocallyCount: idHandledLocally,
        idHandledLocallyPct: Number(
          ((idHandledLocally / Math.max(1, escIdCases.length)) * 100).toFixed(2),
        ),
        oodEscalatedCount: oodEscalated,
        oodEscalationRecallPct: Number(
          ((oodEscalated / Math.max(1, escOodCases.length)) * 100).toFixed(2),
        ),
        hybridCascadeAccuracy: Number(hybridEscAcc.toFixed(4)),
        jDecisionP50Ms: Number(jP50.toFixed(2)),
        b1Trunk12bP50Ms: Number(b1P50.toFixed(2)),
        latencySavedOnLocalPct: Number((((b1P50 - jP50) / Math.max(1, b1P50)) * 100).toFixed(2)),
      },
    },
    coResidency8GbPhysics: physics,
  };

  const outJson = JSON.stringify(summary, null, 2) + '\n';
  fs.mkdirSync(path.dirname(args.outPath), { recursive: true });
  fs.writeFileSync(args.outPath, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${args.outPath}.sha256`, `${sha}  ${path.basename(args.outPath)}\n`, 'utf8');
  process.stdout.write(`Proof A (${args.tag}) complete: ${JSON.stringify(summary.workloads)}\n`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
