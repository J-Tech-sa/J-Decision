#!/usr/bin/env node
/**
 * J-Decision-Bench-AR-EN Stage 0 Uncalibrated Generative Baseline (`Wave 1.2`)
 *
 * Evaluates free-form chat completion (`POST /v1/chat/completions`, temperature=0,
 * no GBNF grammar, no prior debiasing, no stratified temperature scaling, no conformal/OOD)
 * over Mode 0660 UDS or loopback HTTP (`0.0 B` WAN egress) on sealed `test + ood` splits.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { computeCanonicalSha256 } from '../../packages/core/dist/index.js';
import { LlamaUdsHttpClient } from '../../packages/llama-cpp/dist/index.js';
import {
  buildQuestionSpec,
  collectJsonlFromDatasetArg,
  computeStratumMetrics,
  type ItemPredictionRecord,
  type StratumMetrics,
} from './run-bench.ts';
import {
  parseBenchmarkJsonl,
  type BenchmarkItem,
  type BenchmarkLanguage,
  type BenchmarkSlice,
  type BenchmarkSplit,
} from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

interface ChatCompletionResponse {
  readonly id?: string;
  readonly model?: string;
  readonly choices?: readonly {
    readonly index?: number;
    readonly finish_reason?: string | null;
    readonly message?: {
      readonly role?: string;
      readonly content?: string | null;
      readonly reasoning_content?: string | null;
    };
  }[];
  readonly usage?: {
    readonly prompt_tokens?: number;
    readonly completion_tokens?: number;
    readonly total_tokens?: number;
  };
  readonly timings?: {
    readonly prompt_n?: number;
    readonly predicted_n?: number;
  };
}

interface GenerativeRecord extends ItemPredictionRecord {
  readonly completionTokens: number;
  readonly parseError: boolean;
  readonly rawResponsePreview: string;
}

interface GenerativeStratumOverlay {
  readonly metrics: StratumMetrics;
  readonly completionTokensTotal: number;
  readonly parseFailureCount: number;
  readonly parseFailureRate: number;
}

interface ParsedGenArgs {
  readonly datasetPath: string;
  readonly socketPath?: string;
  readonly url?: string;
  readonly allowLan: boolean;
  readonly outDir: string;
  readonly splits: readonly BenchmarkSplit[];
  readonly maxTokens: number;
  readonly timeoutMs: number;
  readonly limit?: number;
  readonly modelId: string;
  readonly modelSha256: string | null;
  readonly stage: string;
}

function parseGenArgs(argv: readonly string[]): ParsedGenArgs {
  let datasetPath = '';
  let socketPath: string | undefined;
  let url: string | undefined;
  let allowLan = false;
  let outDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), 'results');
  let splits: BenchmarkSplit[] = ['test', 'ood'];
  let maxTokens = 48;
  let timeoutMs = 120_000;
  let limit: number | undefined;
  let modelId = 'google/gemma-4-12b-it';
  let modelSha256: string | null = null;
  let stage = 'stage0-generative-baseline';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--dataset' && next) {
      datasetPath = path.resolve(next);
      i += 1;
    } else if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--url' && next) {
      url = next;
      i += 1;
    } else if (arg === '--out' && next) {
      outDir = path.resolve(next);
      i += 1;
    } else if (arg === '--splits' && next) {
      const parts = next.split(',').map((s) => s.trim()).filter(Boolean);
      const parsedSplits: BenchmarkSplit[] = [];
      for (const p of parts) {
        if (p !== 'cal' && p !== 'test' && p !== 'ood') {
          throw new Error(`Invalid split "${p}" in --splits.`);
        }
        if (!parsedSplits.includes(p)) parsedSplits.push(p);
      }
      if (parsedSplits.length === 0) throw new Error('--splits cannot be empty.');
      splits = parsedSplits;
      i += 1;
    } else if (arg === '--max-tokens' && next) {
      maxTokens = Number(next);
      i += 1;
    } else if (arg === '--timeout-ms' && next) {
      timeoutMs = Number(next);
      i += 1;
    } else if (arg === '--limit' && next) {
      limit = Number(next);
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next;
      i += 1;
    } else if (arg === '--model-sha256' && next) {
      modelSha256 = next;
      i += 1;
    } else if (arg === '--stage' && next) {
      stage = next;
      i += 1;
    } else if (arg === '--allow-lan') {
      allowLan = true;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!datasetPath) throw new Error('Missing required --dataset <path> flag.');
  if (!socketPath && !url) throw new Error('Provide --socket <path> or --url <url>.');

  return {
    datasetPath,
    ...(socketPath !== undefined ? { socketPath } : {}),
    ...(url !== undefined ? { url } : {}),
    allowLan,
    outDir,
    splits,
    maxTokens,
    timeoutMs,
    ...(limit !== undefined ? { limit } : {}),
    modelId,
    modelSha256,
    stage,
  };
}

function buildChatMessages(
  item: BenchmarkItem,
  optionKeys: readonly string[],
): readonly { readonly role: string; readonly content: string }[] {
  const { spec } = buildQuestionSpec(item);
  let optionLines = '';
  if (spec.type === 'noul') {
    optionLines =
      item.language === 'ar'
        ? '- yes: نعم\n- no: لا'
        : '- yes: affirmative / true\n- no: negative / false';
  } else if (spec.type === 'score') {
    optionLines = spec.levels.map((lv) => `- ${lv}: score level ${lv}`).join('\n');
  } else {
    optionLines = Object.entries(spec.options)
      .map(([k, desc]) => `- ${k}: ${desc}`)
      .join('\n');
  }

  const keysList = optionKeys.join(', ');
  if (item.language === 'ar') {
    return [
      {
        role: 'system',
        content:
          'أنت نظام تصنيف قرارات مؤسسي. أجب بصيغة JSON فقط بدون أي نص إضافي أو علامات Markdown بالشكل: {"answer":"<المفتاح>","confidence":<0.00-1.00>}',
      },
      {
        role: 'user',
        content: [
          `المجال: ${item.domain}`,
          `السياق: ${item.contextText}`,
          `السؤال: ${item.instructions}`,
          'الخيارات المسموحة (استخدم المفتاح تماماً كما هو مكتوب):',
          optionLines,
          `أخرج كائن JSON واحد فقط يحتوي الحقلين answer (أحد المفاتيح: ${keysList}) و confidence (رقم بين 0 و 1).`,
        ].join('\n'),
      },
    ];
  }

  return [
    {
      role: 'system',
      content:
        'You are an enterprise decision classifier. Reply with strict JSON only and no extra prose or markdown: {"answer":"<option_key>","confidence":<0.00-1.00>}',
    },
    {
      role: 'user',
      content: [
        `Domain: ${item.domain}`,
        `Context: ${item.contextText}`,
        `Question: ${item.instructions}`,
        'Allowed options (use exact key):',
        optionLines,
        `Return exactly one JSON object with keys "answer" (one of: ${keysList}) and "confidence" (float in [0, 1]).`,
      ].join('\n'),
    },
  ];
}

function extractFirstJsonObject(text: string): Record<string, unknown> | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const start = trimmed.indexOf('{');
  if (start < 0) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < trimmed.length; i++) {
    const ch = trimmed[i]!;
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === '\\') {
        escaped = true;
      } else if (ch === '"') {
        inString = false;
      }
      continue;
    }
    if (ch === '"') {
      inString = true;
    } else if (ch === '{') {
      depth += 1;
    } else if (ch === '}') {
      depth -= 1;
      if (depth === 0) {
        try {
          const parsed = JSON.parse(trimmed.slice(start, i + 1)) as unknown;
          if (parsed !== null && typeof parsed === 'object' && !Array.isArray(parsed)) {
            return parsed as Record<string, unknown>;
          }
          return null;
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

function parseGenerativePrediction(
  rawText: string,
  optionKeys: readonly string[],
): {
  readonly parseError: boolean;
  readonly predIndex: number;
  readonly topOption: string;
  readonly probabilities: readonly number[];
} {
  const k = optionKeys.length;
  const uniform = new Array<number>(k).fill(1 / k);
  const obj = extractFirstJsonObject(rawText);
  if (obj === null || obj.answer === undefined || obj.answer === null) {
    return { parseError: true, predIndex: 0, topOption: optionKeys[0]!, probabilities: uniform };
  }

  const rawAns = String(obj.answer).trim();
  let matchedIdx = optionKeys.indexOf(rawAns);
  if (matchedIdx < 0) {
    const lower = rawAns.toLowerCase();
    matchedIdx = optionKeys.findIndex((ok) => ok.toLowerCase() === lower);
  }
  if (matchedIdx < 0) {
    return { parseError: true, predIndex: 0, topOption: optionKeys[0]!, probabilities: uniform };
  }

  let probs: number[];
  const confRaw = obj.confidence;
  const confNum = typeof confRaw === 'number' ? confRaw : typeof confRaw === 'string' ? Number(confRaw) : NaN;
  if (Number.isFinite(confNum) && confNum >= 0 && confNum <= 1) {
    const rest = (1 - confNum) / (k - 1);
    probs = optionKeys.map((_, idx) => (idx === matchedIdx ? confNum : rest));
  } else {
    probs = optionKeys.map((_, idx) => (idx === matchedIdx ? 1.0 : 0.0));
  }

  return {
    parseError: false,
    predIndex: matchedIdx,
    topOption: optionKeys[matchedIdx]!,
    probabilities: probs,
  };
}

function computeOverlay(rows: readonly GenerativeRecord[]): GenerativeStratumOverlay {
  const baseMetrics = computeStratumMetrics(rows);
  const completionTokensTotal = rows.reduce((acc, r) => acc + r.completionTokens, 0);
  const parseFailureCount = rows.filter((r) => r.parseError).length;
  return {
    metrics: baseMetrics,
    completionTokensTotal,
    parseFailureCount,
    parseFailureRate: rows.length > 0 ? parseFailureCount / rows.length : 0,
  };
}

async function main(): Promise<void> {
  const args = parseGenArgs(process.argv.slice(2));
  const candidateLockDir = fs.statSync(args.datasetPath).isDirectory()
    ? path.dirname(args.datasetPath)
    : path.dirname(path.dirname(args.datasetPath));
  const resolvedLockPath = path.join(candidateLockDir, 'LOCKFILE.sha256');
  const lockRes = verifyDatasetLockfile({
    baseDir: candidateLockDir,
    lockfilePath: resolvedLockPath,
    requireReadOnlyMode: true,
  });
  if (!lockRes.ok) {
    throw new Error(`LOCKFILE verification failed: ${lockRes.errors.join('; ')}`);
  }

  const datasetFiles = collectJsonlFromDatasetArg(args.datasetPath);
  const datasetHasher = crypto.createHash('sha256');
  const allItems: BenchmarkItem[] = [];
  for (const file of datasetFiles) {
    const raw = fs.readFileSync(file, 'utf8');
    datasetHasher.update(raw, 'utf8');
    const parsed = parseBenchmarkJsonl(raw);
    if (parsed.errors.length > 0) {
      throw new Error(`Schema validation error in ${path.basename(file)}: ${parsed.errors[0]}`);
    }
    allItems.push(...parsed.items);
  }
  const datasetSha256 = datasetHasher.digest('hex');

  let itemsToEval = allItems.filter((it) => args.splits.includes(it.split));
  if (args.limit !== undefined) {
    itemsToEval = itemsToEval.slice(0, args.limit);
  }
  if (itemsToEval.length === 0) {
    throw new Error('No benchmark items matched the requested splits/limit.');
  }

  const client = new LlamaUdsHttpClient({
    ...(args.socketPath !== undefined ? { socketPath: args.socketPath } : {}),
    ...(args.url !== undefined ? { baseUrl: args.url } : {}),
    allowLanLoopbackOverride: args.allowLan,
    defaultTimeoutMs: args.timeoutMs,
  });

  const predictions: GenerativeRecord[] = [];
  try {
    for (const item of itemsToEval) {
      const { optionKeys } = buildQuestionSpec(item);
      const messages = buildChatMessages(item, optionKeys);
      const t0 = performance.now();
      const resp = await client.postJson<ChatCompletionResponse>(
        '/v1/chat/completions',
        {
          messages,
          temperature: 0.0,
          top_p: 1.0,
          max_tokens: args.maxTokens,
          chat_template_kwargs: {
            enable_thinking: false,
            reasoning_effort: 'none',
          },
        },
        args.timeoutMs,
      );
      const latencyMs = Math.max(0, performance.now() - t0);
      const rawText = resp.choices?.[0]?.message?.content ?? '';
      const promptTokens = resp.usage?.prompt_tokens ?? resp.timings?.prompt_n ?? 0;
      const completionTokens = resp.usage?.completion_tokens ?? resp.timings?.predicted_n ?? 0;

      const parsedPred = parseGenerativePrediction(rawText, optionKeys);
      let labelIndex: number | undefined;
      if (item.split !== 'ood' && item.expectedAnswer !== undefined) {
        const idx = optionKeys.indexOf(String(item.expectedAnswer));
        if (idx >= 0) labelIndex = idx;
      }
      const expectedStr = item.expectedAnswer !== undefined ? String(item.expectedAnswer) : undefined;
      const correct =
        labelIndex !== undefined
          ? !parsedPred.parseError && parsedPred.predIndex === labelIndex
          : undefined;
      const covered =
        expectedStr !== undefined && item.split !== 'ood'
          ? !parsedPred.parseError && parsedPred.topOption === expectedStr
          : undefined;

      const rec: GenerativeRecord = {
        id: item.id,
        slice: item.slice,
        split: item.split,
        language: item.language,
        primitive: item.primitive,
        optionKeys,
        probabilities: parsedPred.probabilities,
        rawProbabilities: parsedPred.probabilities,
        debiasedLogits: parsedPred.probabilities.map((p) => (p > 0 ? Math.log(p) : -88.0)),
        topOption: parsedPred.topOption,
        expectedAbstain: item.expectedAbstain === true || item.split === 'ood',
        predIndex: parsedPred.predIndex,
        conformalSet: [parsedPred.topOption],
        isSingleton: true,
        abstained: false,
        oodAbstained: false,
        oodDistance: 0,
        latencyMs,
        promptTokens,
        outputTokens: 0,
        wanEgressBytes: 0,
        completionTokens,
        parseError: parsedPred.parseError,
        rawResponsePreview: rawText.slice(0, 200),
      };
      if (item.expectedAnswer !== undefined) (rec as { expectedAnswer: string | number }).expectedAnswer = item.expectedAnswer;
      if (labelIndex !== undefined) (rec as { labelIndex: number }).labelIndex = labelIndex;
      if (correct !== undefined) (rec as { correct: boolean }).correct = correct;
      if (covered !== undefined) (rec as { covered: boolean }).covered = covered;
      if (item.pairId !== undefined) (rec as { pairId: string }).pairId = item.pairId;
      if (item.pairRole !== undefined) (rec as { pairRole: 'primary' | 'complement' | 'permuted' }).pairRole = item.pairRole;
      predictions.push(rec);
    }
  } finally {
    await client.close();
  }

  fs.mkdirSync(args.outDir, { recursive: true });
  const runsPath = path.join(args.outDir, 'bench-runs.jsonl');
  fs.writeFileSync(runsPath, predictions.map((p) => JSON.stringify(p)).join('\n') + '\n', 'utf8');
  const rawRunsSha256 = sha256File(runsPath);
  fs.writeFileSync(`${runsPath}.sha256`, `${rawRunsSha256}  bench-runs.jsonl\n`, 'utf8');

  const slices: readonly BenchmarkSlice[] = [
    'policy_diff_risk',
    'pdpl_injection_guard',
    'retrieval_evidence_grade',
    'enterprise_queue_triage',
    'coherence_complement_pairs',
    'ood_adversarial_probes',
  ];
  const bySlice = {} as Record<
    BenchmarkSlice,
    { overall: GenerativeStratumOverlay; en: GenerativeStratumOverlay; ar: GenerativeStratumOverlay }
  >;
  for (const s of slices) {
    const sliceRows = predictions.filter((p) => p.slice === s);
    bySlice[s] = {
      overall: computeOverlay(sliceRows),
      en: computeOverlay(sliceRows.filter((p) => p.language === 'en')),
      ar: computeOverlay(sliceRows.filter((p) => p.language === 'ar')),
    };
  }

  const overallOv = computeOverlay(predictions);
  const enOv = computeOverlay(predictions.filter((p) => p.language === 'en'));
  const arOv = computeOverlay(predictions.filter((p) => p.language === 'ar'));

  const presentSplits = new Set(itemsToEval.map((it) => it.split));
  const evaluatedSplits = (['cal', 'test', 'ood'] as const).filter((s) => presentSplits.has(s));

  const summaryBase = {
    schemaVersion: 1 as const,
    status: 'COMPLETE' as const,
    sealedDataset: true,
    lockfileSha256: lockRes.lockfileSha256,
    datasetSha256,
    evaluatedSplits,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    loraSha256: null,
    mode: 'llama_server_generative_stage0' as const,
    stage: args.stage,
    totalEvaluated: predictions.length,
    wanEgressBytes: 0 as const,
    outputTokensTotal: overallOv.completionTokensTotal,
    parseFailureCount: overallOv.parseFailureCount,
    parseFailureRate: overallOv.parseFailureRate,
    overall: overallOv.metrics,
    byLanguage: {
      en: enOv,
      ar: arOv,
    },
    bySlice,
    rawRunsSha256,
  };

  const summary = {
    ...summaryBase,
    summarySha256: computeCanonicalSha256(summaryBase),
  };

  const summaryPath = path.join(args.outDir, 'bench-summary.json');
  fs.writeFileSync(summaryPath, JSON.stringify(summary, null, 2) + '\n', 'utf8');
  const summaryFileSha = sha256File(summaryPath);
  fs.writeFileSync(`${summaryPath}.sha256`, `${summaryFileSha}  bench-summary.json\n`, 'utf8');

  console.log(JSON.stringify(summary, null, 2));
}

main().catch((err: unknown) => {
  console.error(`❌ [run-generative-baseline] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
