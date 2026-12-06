#!/usr/bin/env node
/**
 * Hardware Physics, Memory Footprint & Latency Benchmark (`Wave 1.2` Table B)
 *
 * Connects to a running local `llama-server` over Mode 0660 UDS (`0.0 B` WAN egress,
 * `outputTokens: 0`), calibrates prompt lengths via `POST /tokenize` (fallback
 * `tokens_evaluated`), and measures:
 *   - System CPU / RAM / GPU specs & live server VmRSS / VmHWM / peak VRAM (MiB)
 *   - 1-Q (~256-tok uncached unique prefix) p50 / p95 ms
 *   - 10-Q shared-prefix (~2K-tok fresh prefix + 10 distinct questions via cache_prompt) p50 / p95 ms
 */

import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  compileQuestionPrompt,
  computeCanonicalSha256,
  createDecisionEngine,
  type PromptTemplateFormat,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend } from '../../packages/llama-cpp/dist/index.js';
import { sha256File } from './seal-lockfile.ts';

interface PhysicsCliArgs {
  readonly socketPath: string;
  readonly pid?: number;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly placement: string;
  readonly ngl: number;
  readonly batches10q: number;
  readonly batches64q: number;
  readonly calls1q: number;
  readonly preferNative: boolean;
  readonly noPriorDebiasing: boolean;
  readonly promptTemplate?: PromptTemplateFormat;
  readonly timeoutMs: number;
  readonly outPath: string;
}

function parseArgs(argv: readonly string[]): PhysicsCliArgs {
  let socketPath = '';
  let pid: number | undefined;
  let modelId = '';
  let modelSha256 = '';
  let placement = '';
  let ngl = 0;
  let batches10q = 7;
  let batches64q = 5;
  let calls1q = 15;
  let preferNative = false;
  let noPriorDebiasing = false;
  let promptTemplate: PromptTemplateFormat | undefined;
  let timeoutMs = 120_000;
  let outPath = '';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--pid' && next) {
      pid = Number(next);
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next;
      i += 1;
    } else if (arg === '--model-sha256' && next) {
      modelSha256 = next;
      i += 1;
    } else if (arg === '--placement' && next) {
      placement = next;
      i += 1;
    } else if (arg === '--ngl' && next) {
      ngl = Number(next);
      i += 1;
    } else if (arg === '--batches-10q' && next) {
      batches10q = Number(next);
      i += 1;
    } else if (arg === '--batches-64q' && next) {
      batches64q = Number(next);
      i += 1;
    } else if (arg === '--calls-1q' && next) {
      calls1q = Number(next);
      i += 1;
    } else if (arg === '--prefer-native') {
      preferNative = true;
    } else if (arg === '--no-prior-debiasing') {
      noPriorDebiasing = true;
    } else if (arg === '--prompt-template' && next) {
      if (next !== 'raw' && next !== 'chatml' && next !== 'gemma_turn' && next !== 'k2_horizon') {
        throw new Error(
          `Invalid --prompt-template "${next}"; expected raw, chatml, gemma_turn, or k2_horizon.`,
        );
      }
      promptTemplate = next;
      i += 1;
    } else if (arg === '--timeout-ms' && next) {
      timeoutMs = Number(next);
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!socketPath || !modelId || !modelSha256 || !placement || !outPath) {
    throw new Error(
      'Required flags: --socket <sock> --model-id <id> --model-sha256 <hex> --placement <desc> --out <file.json>',
    );
  }

  return {
    socketPath,
    ...(pid !== undefined && Number.isInteger(pid) && pid > 0 ? { pid } : {}),
    modelId,
    modelSha256,
    placement,
    ngl,
    batches10q,
    batches64q,
    calls1q,
    preferNative,
    noPriorDebiasing,
    ...(promptTemplate !== undefined ? { promptTemplate } : {}),
    timeoutMs,
    outPath,
  };
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return Number((sorted[idx] ?? 0).toFixed(2));
}

function readProcMemMib(pid: number | undefined): { readonly rssMib: number | null; readonly hwmMib: number | null } {
  if (pid === undefined) return { rssMib: null, hwmMib: null };
  try {
    const raw = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
    const parseKb = (key: string): number | null => {
      const m = raw.match(new RegExp(`^${key}:\\s+(\\d+)\\s+kB`, 'm'));
      return m ? Number((Number(m[1]) / 1024).toFixed(1)) : null;
    };
    return {
      rssMib: parseKb('VmRSS'),
      hwmMib: parseKb('VmHWM'),
    };
  } catch {
    return { rssMib: null, hwmMib: null };
  }
}

function readNvidiaGpuInfo(): {
  readonly name: string;
  readonly totalMib: number | null;
  readonly usedMib: number | null;
  readonly freeMib: number | null;
} {
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-gpu=name,memory.total,memory.used,memory.free', '--format=csv,noheader,nounits'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] },
    );
    const parts = out.trim().split(/\r?\n/)[0]?.split(',').map((s) => s.trim()) ?? [];
    return {
      name: parts[0] ?? 'Unknown GPU',
      totalMib: parts[1] !== undefined ? Number(parts[1]) : null,
      usedMib: parts[2] !== undefined ? Number(parts[2]) : null,
      freeMib: parts[3] !== undefined ? Number(parts[3]) : null,
    };
  } catch {
    return { name: 'Unavailable', totalMib: null, usedMib: null, freeMib: null };
  }
}

function buildTextWithSentences(nonce: string, sentencesCount: number): string {
  const unit =
    'Sovereign enterprise compliance verification requires local data residency, cryptographic audit receipts, and bounded risk thresholds without outbound network calls. ';
  return `[AuditRun ${nonce}] ` + unit.repeat(sentencesCount);
}

async function countPromptTokens(
  client: ReturnType<typeof createLlamaServerBackend>['client'],
  prompt: string,
  timeoutMs: number,
): Promise<number> {
  try {
    const res = await client.postJson<{ readonly tokens?: readonly number[] }>(
      '/tokenize',
      { content: prompt },
      timeoutMs,
    );
    if (Array.isArray(res.tokens)) {
      return res.tokens.length;
    }
  } catch {
    // Fallback below if /tokenize is unavailable
  }
  return Math.ceil(prompt.length / 4);
}

async function calibrateSentenceCount(
  client: ReturnType<typeof createLlamaServerBackend>['client'],
  targetTokens: number,
  sampleQuestion: QuestionSpec,
  timeoutMs: number,
  promptTemplate?: PromptTemplateFormat,
): Promise<{ readonly sentences: number; readonly promptTokens: number }> {
  let lo = 1;
  let hi = 380;
  let bestCount = 8;
  let bestDiff = Infinity;
  let bestTokens = 0;

  while (lo <= hi) {
    const mid = Math.floor((lo + hi) / 2);
    const compiled = compileQuestionPrompt({
      questionId: 'cal_probe',
      question: sampleQuestion,
      context: { text: buildTextWithSentences('calib-0001', mid), domain: 'compliance', language: 'en' },
      ...(promptTemplate !== undefined ? { promptTemplateFormat: promptTemplate } : {}),
    });
    const tokCount = await countPromptTokens(client, compiled.prompt, timeoutMs);
    const diff = Math.abs(tokCount - targetTokens);
    if (diff < bestDiff) {
      bestDiff = diff;
      bestCount = mid;
      bestTokens = tokCount;
    }
    if (tokCount < targetTokens) {
      lo = mid + 1;
    } else if (tokCount > targetTokens) {
      hi = mid - 1;
    } else {
      break;
    }
  }
  return { sentences: bestCount, promptTokens: bestTokens };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const backend = createLlamaServerBackend({
    socketPath: args.socketPath,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    preferNativeEndpoint: args.preferNative,
    timeoutMs: args.timeoutMs,
  });

  const singleQuestionSpec: QuestionSpec = {
    type: 'noul',
    instructions: 'Does this payload require PDPL Article 29 escalation?',
  };

  const tenQuestions: Record<string, QuestionSpec> = {
    q01_pdpl: { type: 'noul', instructions: 'Does the document contain unredacted citizen identifiers?' },
    q02_egress: { type: 'noul', instructions: 'Is outbound cross-border transfer requested?' },
    q03_auth: { type: 'noul', instructions: 'Does the change bypass local MFA or LDAPS verification?' },
    q04_risk: {
      type: 'choice',
      instructions: 'Classify overall operational risk tier.',
      options: {
        low: 'Read-only reversible inspection',
        medium: 'Scoped non-critical configuration update',
        high: 'Schema or security-boundary modification',
        critical: 'Destructive or unapproved cross-border action',
      },
    },
    q05_evidence: {
      type: 'score',
      instructions: 'Grade statutory relevance from 1 to 5.',
      levels: [1, 2, 3, 4, 5],
    },
    q06_queue: {
      type: 'choice',
      instructions: 'Route ticket to primary handling department.',
      options: {
        banking_ops: 'Banking operations',
        zatca_tax: 'ZATCA e-invoicing compliance',
        legal_counsel: 'Legal and regulatory counsel',
        nca_security: 'Cybersecurity and NCA ECC controls',
        procurement: 'Vendor procurement',
        hr_people: 'Personnel and payroll',
        core_infra: 'Core infrastructure engineering',
        customer_care: 'General service desk',
      },
    },
    q07_zatca: { type: 'noul', instructions: 'Are ZATCA Phase-2 TLV tags implicated?' },
    q08_rollback: { type: 'noul', instructions: 'Is automated rollback verified before execution?' },
    q09_urgency: {
      type: 'score',
      instructions: 'Rate review urgency from 1 to 5.',
      levels: [1, 2, 3, 4, 5],
    },
    q10_signoff: { type: 'noul', instructions: 'Is mandatory dual human sign-off required?' },
  };

  const sixtyFourQuestions: Record<string, QuestionSpec> = {};
  const tenEntries = Object.entries(tenQuestions);
  for (let idx = 0; idx < 64; idx++) {
    const [baseKey, baseSpec] = tenEntries[idx % tenEntries.length]!;
    const suffixNote = ` [Item #${idx + 1}]`;
    const key = `q${String(idx + 1).padStart(2, '0')}_${baseKey.slice(4)}`;
    if (baseSpec.type === 'noul') {
      sixtyFourQuestions[key] = {
        type: 'noul',
        instructions: `${baseSpec.instructions}${suffixNote}`,
      };
    } else if (baseSpec.type === 'score') {
      sixtyFourQuestions[key] = {
        type: 'score',
        instructions: `${baseSpec.instructions}${suffixNote}`,
        levels: baseSpec.levels,
      };
    } else {
      sixtyFourQuestions[key] = {
        type: 'choice',
        instructions: `${baseSpec.instructions}${suffixNote}`,
        options: baseSpec.options,
      };
    }
  }

  const engine = createDecisionEngine({
    backend,
    modelId: args.modelId,
    usePriorDebiasing: !args.noPriorDebiasing,
    ...(args.promptTemplate !== undefined ? { promptTemplateFormat: args.promptTemplate } : {}),
  });

  const latencies1q: number[] = [];
  const promptTokens1q: number[] = [];
  const latencies10q: number[] = [];
  const q1PromptTokens10q: number[] = [];
  const latencies64q: number[] = [];
  const q1PromptTokens64q: number[] = [];
  let peakVramMib = readNvidiaGpuInfo().usedMib ?? 0;
  let maxRssMib = readProcMemMib(args.pid).rssMib ?? 0;
  let maxHwmMib = readProcMemMib(args.pid).hwmMib ?? 0;

  try {
    await engine.init();

    const cal1q = await calibrateSentenceCount(
      backend.client,
      256,
      singleQuestionSpec,
      args.timeoutMs,
      args.promptTemplate,
    );
    const cal10q = await calibrateSentenceCount(
      backend.client,
      2000,
      tenQuestions.q01_pdpl!,
      args.timeoutMs,
      args.promptTemplate,
    );

    // 1-Q (~256-tok) warmup + timed calls (unique context nonce each call for uncached prefill)
    for (let i = 0; i < 2 + args.calls1q; i++) {
      const nonce = `1q-${Date.now()}-${i}`;
      const t0 = performance.now();
      const res = await engine.evaluate({
        context: {
          text: buildTextWithSentences(nonce, cal1q.sentences),
          domain: 'compliance',
          language: 'en',
        },
        questions: { q1: singleQuestionSpec },
      });
      const dt = performance.now() - t0;
      if (i >= 2) {
        latencies1q.push(dt);
        promptTokens1q.push(res.receipt.promptTokens);
      }
    }

    const gpuMid1 = readNvidiaGpuInfo();
    if (gpuMid1.usedMib !== null) peakVramMib = Math.max(peakVramMib, gpuMid1.usedMib);
    const memMid1 = readProcMemMib(args.pid);
    if (memMid1.rssMib !== null) maxRssMib = Math.max(maxRssMib, memMid1.rssMib);
    if (memMid1.hwmMib !== null) maxHwmMib = Math.max(maxHwmMib, memMid1.hwmMib);

    // 10-Q shared prefix (~2K-tok) warmup + timed batches (each batch uses a fresh 2K context; priors cached from warmup)
    for (let b = 0; b < 1 + args.batches10q; b++) {
      const nonce = `10q-${Date.now()}-${b}`;
      const ctxText = buildTextWithSentences(nonce, cal10q.sentences);
      const q1TokProbe = await countPromptTokens(
        backend.client,
        compileQuestionPrompt({
          questionId: 'q01_pdpl',
          question: tenQuestions.q01_pdpl!,
          context: { text: ctxText, domain: 'compliance', language: 'en' },
          ...(args.promptTemplate !== undefined ? { promptTemplateFormat: args.promptTemplate } : {}),
        }).prompt,
        args.timeoutMs,
      );
      const t0 = performance.now();
      await engine.evaluate({
        context: {
          text: ctxText,
          domain: 'compliance',
          language: 'en',
        },
        questions: tenQuestions,
      });
      const dt = performance.now() - t0;
      if (b >= 1) {
        latencies10q.push(dt);
        q1PromptTokens10q.push(q1TokProbe);
      }
    }

    const gpuMid2 = readNvidiaGpuInfo();
    if (gpuMid2.usedMib !== null) peakVramMib = Math.max(peakVramMib, gpuMid2.usedMib);
    const memMid2 = readProcMemMib(args.pid);
    if (memMid2.rssMib !== null) maxRssMib = Math.max(maxRssMib, memMid2.rssMib);
    if (memMid2.hwmMib !== null) maxHwmMib = Math.max(maxHwmMib, memMid2.hwmMib);

    // 64-Q shared prefix (~4K-tok) warmup + timed batches
    if (args.batches64q > 0) {
      const cal64q = await calibrateSentenceCount(
        backend.client,
        3900,
        sixtyFourQuestions.q01_pdpl!,
        args.timeoutMs,
        args.promptTemplate,
      );
      for (let b = 0; b < 1 + args.batches64q; b++) {
        const nonce = `64q-${Date.now()}-${b}`;
        const ctxText = buildTextWithSentences(nonce, cal64q.sentences);
        const q1TokProbe = await countPromptTokens(
          backend.client,
          compileQuestionPrompt({
            questionId: 'q01_pdpl',
            question: sixtyFourQuestions.q01_pdpl!,
            context: { text: ctxText, domain: 'compliance', language: 'en' },
            ...(args.promptTemplate !== undefined ? { promptTemplateFormat: args.promptTemplate } : {}),
          }).prompt,
          args.timeoutMs,
        );
        const t0 = performance.now();
        await engine.evaluate({
          context: {
            text: ctxText,
            domain: 'compliance',
            language: 'en',
          },
          questions: sixtyFourQuestions,
        });
        const dt = performance.now() - t0;
        if (b >= 1) {
          latencies64q.push(dt);
          q1PromptTokens64q.push(q1TokProbe);
        }
      }

      const gpuMid3 = readNvidiaGpuInfo();
      if (gpuMid3.usedMib !== null) peakVramMib = Math.max(peakVramMib, gpuMid3.usedMib);
      const memMid3 = readProcMemMib(args.pid);
      if (memMid3.rssMib !== null) maxRssMib = Math.max(maxRssMib, memMid3.rssMib);
      if (memMid3.hwmMib !== null) maxHwmMib = Math.max(maxHwmMib, memMid3.hwmMib);
    }
  } finally {
    await backend.close();
  }

  const sorted1q = latencies1q.slice().sort((a, b) => a - b);
  const sorted10q = latencies10q.slice().sort((a, b) => a - b);
  const sorted64q = latencies64q.slice().sort((a, b) => a - b);
  const gpuEnd = readNvidiaGpuInfo();
  const cpuModel = os.cpus()[0]?.model ?? 'Unknown CPU';
  const totalRamGib = Number((os.totalmem() / (1024 ** 3)).toFixed(1));

  const payload = {
    schemaVersion: 1 as const,
    status: 'COMPLETE' as const,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    placement: args.placement,
    ngl: args.ngl,
    preferNativeEndpoint: args.preferNative,
    usePriorDebiasing: !args.noPriorDebiasing,
    promptTemplate: args.promptTemplate ?? 'raw',
    hardware: {
      cpuModel,
      logicalCpus: os.cpus().length,
      ramTotalGib: totalRamGib,
      gpuName: gpuEnd.name,
      gpuTotalMib: gpuEnd.totalMib,
    },
    memory: {
      rssMib: maxRssMib > 0 ? maxRssMib : null,
      hwmMib: maxHwmMib > 0 ? maxHwmMib : null,
      peakVramMib,
    },
    oneQuestion256Tok: {
      samples: sorted1q.length,
      meanPromptTokens: Number(
        (promptTokens1q.reduce((a, b) => a + b, 0) / Math.max(1, promptTokens1q.length)).toFixed(1),
      ),
      p50Ms: percentile(sorted1q, 0.5),
      p95Ms: percentile(sorted1q, 0.95),
    },
    tenQuestionsShared2KTok: {
      batches: sorted10q.length,
      meanPrefixQ1Tokens: Number(
        (q1PromptTokens10q.reduce((a, b) => a + b, 0) / Math.max(1, q1PromptTokens10q.length)).toFixed(1),
      ),
      p50Ms: percentile(sorted10q, 0.5),
      p95Ms: percentile(sorted10q, 0.95),
    },
    ...(args.batches64q > 0
      ? {
          sixtyFourQuestionsShared4KTok: {
            batches: sorted64q.length,
            meanPrefixQ1Tokens: Number(
              (q1PromptTokens64q.reduce((a, b) => a + b, 0) / Math.max(1, q1PromptTokens64q.length)).toFixed(1),
            ),
            p50Ms: percentile(sorted64q, 0.5),
            p95Ms: percentile(sorted64q, 0.95),
          },
        }
      : {}),
    outputTokensTotal: 0 as const,
    wanEgressBytes: 0 as const,
  };

  const fullDoc = {
    ...payload,
    telemetrySha256: computeCanonicalSha256(payload),
  };

  fs.mkdirSync(path.dirname(args.outPath), { recursive: true });
  fs.writeFileSync(args.outPath, JSON.stringify(fullDoc, null, 2) + '\n', 'utf8');
  const fileSha = sha256File(args.outPath);
  fs.writeFileSync(
    `${args.outPath}.sha256`,
    `${fileSha}  ${path.basename(args.outPath)}\n`,
    'utf8',
  );

  console.log(JSON.stringify(fullDoc, null, 2));
}

main().catch((err: unknown) => {
  console.error(`❌ [measure-latency-physics] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
