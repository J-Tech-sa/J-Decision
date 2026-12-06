import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { normalizeDist } from './metrics.ts';
import type { ExternalDecisionItem, ModelPredictionRow, SpendLedger } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const CACHE_ROOT = path.join(REPO_ROOT, '.j-decision', 'market-eval-cache');
const SPEND_LEDGER_PATH = path.join(CACHE_ROOT, 'spend-ledger.json');

export const DEFAULT_HARD_CAP_USD = 80.0;

export type GeminiModelName =
  | 'gemini-2.5-flash'
  | 'gemini-3-flash-preview'
  | 'gemini-3.8-flash'
  | 'gemini-2.5-pro'
  | 'gemini-3.1-pro-preview'
  | 'gemini-decision-1';

interface ModelPricing {
  readonly inputUsdPer1M: number;
  readonly outputUsdPer1M: number;
}

const PRICING: Readonly<Record<string, ModelPricing>> = {
  'gemini-decision-1': { inputUsdPer1M: 0.10, outputUsdPer1M: 0.0 },
  'gemini-2.5-flash': { inputUsdPer1M: 0.30, outputUsdPer1M: 2.50 },
  'gemini-3-flash-preview': { inputUsdPer1M: 0.50, outputUsdPer1M: 3.00 },
  'gemini-3.8-flash': { inputUsdPer1M: 0.50, outputUsdPer1M: 3.00 },
  'gemini-2.5-pro': { inputUsdPer1M: 1.25, outputUsdPer1M: 10.0 },
  'gemini-3.1-pro-preview': { inputUsdPer1M: 2.00, outputUsdPer1M: 12.00 },
};

export interface GeminiKeyRing {
  readonly keys: readonly string[];
}

function parseEnvFileForKeys(filePath: string): string[] {
  if (!fs.existsSync(filePath)) return [];
  const raw = fs.readFileSync(filePath, 'utf8');
  const out: string[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const m = line.match(/^(?:export\s+)?(?:GEMINI_API_KEY|GOOGLE_API_KEY)=["']?([^\s"']+)["']?/);
    if (m?.[1] && !out.includes(m[1])) {
      out.push(m[1]);
    }
  }
  return out;
}

export function resolveGeminiKeyRing(envFilePath?: string): GeminiKeyRing {
  const keys: string[] = [];
  const pushUnique = (k: string | undefined): void => {
    const clean = k?.trim();
    if (clean && !keys.includes(clean)) {
      keys.push(clean);
    }
  };
  pushUnique(process.env.GEMINI_API_KEY);
  pushUnique(process.env.GOOGLE_API_KEY);
  if (envFilePath) {
    for (const k of parseEnvFileForKeys(path.resolve(envFilePath))) {
      pushUnique(k);
    }
  }
  // Standard runtime-only user key locations (never logged or committed)
  const fallbackPaths = [
    path.join(os.homedir(), '.hermes', '.env'),
    path.join(os.homedir(), '.hermes', '.env.save'),
    path.resolve(REPO_ROOT, '..', 'J-Studio', '.env.local'),
  ];
  for (const p of fallbackPaths) {
    for (const k of parseEnvFileForKeys(p)) {
      pushUnique(k);
    }
  }
  if (keys.length === 0) {
    throw new Error('No GEMINI_API_KEY or GOOGLE_API_KEY found in environment or --env-file.');
  }
  return { keys };
}

export function readSpendLedger(): SpendLedger {
  fs.mkdirSync(CACHE_ROOT, { recursive: true });
  if (!fs.existsSync(SPEND_LEDGER_PATH)) {
    return {
      schemaVersion: 1,
      hardCapUsd: DEFAULT_HARD_CAP_USD,
      totalUsd: 0,
      totalInputTokens: 0,
      totalOutputTokens: 0,
      totalRequests: 0,
      totalCacheHits: 0,
      byModel: {},
    };
  }
  return JSON.parse(fs.readFileSync(SPEND_LEDGER_PATH, 'utf8')) as SpendLedger;
}

function writeSpendLedger(ledger: SpendLedger): void {
  fs.mkdirSync(CACHE_ROOT, { recursive: true });
  const tmp = `${SPEND_LEDGER_PATH}.tmp.${process.pid}`;
  fs.writeFileSync(tmp, JSON.stringify(ledger, null, 2) + '\n', 'utf8');
  fs.renameSync(tmp, SPEND_LEDGER_PATH);
}

function estimateUsd(model: string, inputTokens: number, outputTokens: number): number {
  const p = PRICING[model] ?? { inputUsdPer1M: 2.0, outputUsdPer1M: 12.0 };
  return (inputTokens * p.inputUsdPer1M + outputTokens * p.outputUsdPer1M) / 1_000_000;
}

function recordSpend(
  model: string,
  inputTokens: number,
  outputTokens: number,
  usd: number,
  cacheHit: boolean,
): SpendLedger {
  const cur = readSpendLedger();
  const prevModel = cur.byModel[model] ?? {
    requests: 0,
    cacheHits: 0,
    inputTokens: 0,
    outputTokens: 0,
    usd: 0,
  };
  const next: SpendLedger = {
    schemaVersion: 1,
    hardCapUsd: DEFAULT_HARD_CAP_USD,
    totalUsd: cur.totalUsd + (cacheHit ? 0 : usd),
    totalInputTokens: cur.totalInputTokens + (cacheHit ? 0 : inputTokens),
    totalOutputTokens: cur.totalOutputTokens + (cacheHit ? 0 : outputTokens),
    totalRequests: cur.totalRequests + 1,
    totalCacheHits: cur.totalCacheHits + (cacheHit ? 1 : 0),
    byModel: {
      ...cur.byModel,
      [model]: {
        requests: prevModel.requests + 1,
        cacheHits: prevModel.cacheHits + (cacheHit ? 1 : 0),
        inputTokens: prevModel.inputTokens + (cacheHit ? 0 : inputTokens),
        outputTokens: prevModel.outputTokens + (cacheHit ? 0 : outputTokens),
        usd: prevModel.usd + (cacheHit ? 0 : usd),
      },
    },
  };
  writeSpendLedger(next);
  return next;
}

function assertBudgetAvailable(runSpendUsd: number, runMaxUsd: number): void {
  const ledger = readSpendLedger();
  if (ledger.totalUsd >= ledger.hardCapUsd) {
    throw new Error(
      `ERR_SPEND_CAP_ABORT: Global spend ledger reached $${ledger.totalUsd.toFixed(4)} >= $${ledger.hardCapUsd.toFixed(2)} hard cap.`,
    );
  }
  if (runSpendUsd >= runMaxUsd) {
    throw new Error(
      `ERR_RUN_SPEND_CAP_ABORT: Run spend reached $${runSpendUsd.toFixed(4)} >= $${runMaxUsd.toFixed(2)} run cap.`,
    );
  }
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function cachePathFor(cacheNamespace: string, keyObj: unknown): string {
  const hash = crypto.createHash('sha256').update(JSON.stringify(keyObj)).digest('hex');
  const dir = path.join(CACHE_ROOT, cacheNamespace);
  fs.mkdirSync(dir, { recursive: true });
  return path.join(dir, `${hash}.json`);
}

function toDecision1QuestionPayload(item: ExternalDecisionItem): Record<string, unknown> {
  if (item.question.type === 'noul') {
    return { type: 'noul', instructions: item.question.instructions };
  }
  if (item.question.type === 'choice') {
    return {
      type: 'choice',
      instructions: item.question.instructions,
      criteria: item.question.options,
    };
  }
  // score primitive: Gemini Decision 1 expects an array of string descriptions
  const criteria = item.optionKeys.map((k) => {
    const desc = item.question.type === 'score' ? item.question.levelDescriptions?.[k] : undefined;
    return desc ? `${k}: ${desc}` : `Level ${k}`;
  });
  return {
    type: 'score',
    instructions: item.question.instructions,
    criteria,
  };
}

export async function callGeminiDecision1Raw(params: {
  readonly input: string;
  readonly questions: Readonly<Record<string, Record<string, unknown>>>;
  readonly keyRing: GeminiKeyRing;
  readonly runSpendState: { usd: number; maxUsd: number };
  readonly cacheTag: string;
  readonly bypassCache?: boolean;
}): Promise<{
  readonly answers: Readonly<Record<string, Record<string, unknown>>>;
  readonly inputTokens: number;
  readonly latencyMs: number;
  readonly usd: number;
  readonly cacheHit: boolean;
}> {
  const payload = {
    model: 'gemini-decision-1',
    input: params.input,
    questions: params.questions,
  };
  const cPath = cachePathFor(`gemini-decision-1_${params.cacheTag}`, payload);
  if (!params.bypassCache && fs.existsSync(cPath)) {
    const cached = JSON.parse(fs.readFileSync(cPath, 'utf8')) as {
      answers: Record<string, Record<string, unknown>>;
      inputTokens: number;
      latencyMs: number;
      usd: number;
    };
    recordSpend('gemini-decision-1', cached.inputTokens, 0, cached.usd, true);
    return { ...cached, cacheHit: true };
  }

  assertBudgetAvailable(params.runSpendState.usd, params.runSpendState.maxUsd);

  const bodyStr = JSON.stringify(payload);
  let lastErr = '';
  for (let attempt = 0; attempt < 5; attempt++) {
    const key = params.keyRing.keys[attempt % params.keyRing.keys.length]!;
    const t0 = performance.now();
    const res = await fetch('https://generativelanguage.googleapis.com/v1beta/decisions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
      body: bodyStr,
    });
    const latencyMs = performance.now() - t0;
    const text = await res.text();
    if (res.ok) {
      const json = JSON.parse(text) as {
        answers?: Record<string, Record<string, unknown>>;
        usage?: { total_input_tokens?: number; total_tokens?: number };
      };
      const inputTokens = json.usage?.total_input_tokens ?? json.usage?.total_tokens ?? 0;
      const usd = estimateUsd('gemini-decision-1', inputTokens, 0);
      params.runSpendState.usd += usd;
      recordSpend('gemini-decision-1', inputTokens, 0, usd, false);
      const out = {
        answers: json.answers ?? {},
        inputTokens,
        latencyMs,
        usd,
      };
      fs.writeFileSync(cPath, JSON.stringify(out), 'utf8');
      return { ...out, cacheHit: false };
    }
    lastErr = `HTTP ${res.status}: ${text.slice(0, 240)}`;
    if (res.status === 429 || res.status >= 500) {
      await delay(500 * Math.pow(2, attempt));
      continue;
    }
    break;
  }
  throw new Error(`gemini-decision-1 failed: ${lastErr}`);
}

function truncateStateSymmetricGemini(
  state: string,
  maxChars?: number,
): { readonly text: string; readonly truncated: boolean } {
  if (state.trim().length === 0) {
    return {
      text: '(No external context provided — evaluate directly from the question.)',
      truncated: false,
    };
  }
  if (maxChars === undefined || state.length <= maxChars) {
    return { text: state, truncated: false };
  }
  const headChars = Math.floor(maxChars * 0.65);
  const tailChars = maxChars - headChars - 24;
  return {
    text: `${state.slice(0, headChars)}\n...[truncated]...\n${state.slice(state.length - tailChars)}`,
    truncated: true,
  };
}

export async function scoreItemGeminiDecision1(params: {
  readonly item: ExternalDecisionItem;
  readonly keyRing: GeminiKeyRing;
  readonly runSpendState: { usd: number; maxUsd: number };
  readonly maxStateChars?: number;
}): Promise<ModelPredictionRow> {
  const { item } = params;
  const qPayload = toDecision1QuestionPayload(item);
  const prep = truncateStateSymmetricGemini(item.state, params.maxStateChars);
  try {
    const resp = await callGeminiDecision1Raw({
      input: prep.text,
      questions: { [item.questionId]: qPayload },
      keyRing: params.keyRing,
      runSpendState: params.runSpendState,
      cacheTag: item.suite,
    });
    const ans = resp.answers[item.questionId] ?? {};
    let probs: number[];
    if (item.question.type === 'noul') {
      const pYes = typeof ans.noul === 'number' ? ans.noul : 0.5;
      const pNo = 1 - pYes;
      probs = normalizeDist(item.optionKeys.map((k) => (k === 'yes' ? pYes : pNo)));
    } else if (item.question.type === 'score') {
      const rawMap = (ans.probabilities ?? {}) as Record<string, number>;
      probs = normalizeDist(item.optionKeys.map((_, idx) => Number(rawMap[String(idx)] ?? 0)));
    } else {
      const rawMap = (ans.probabilities ?? {}) as Record<string, number>;
      probs = normalizeDist(item.optionKeys.map((k) => Number(rawMap[k] ?? 0)));
    }
    let bestIdx = 0;
    let bestP = -1;
    for (let i = 0; i < probs.length; i++) {
      if ((probs[i] ?? 0) > bestP) {
        bestP = probs[i] ?? 0;
        bestIdx = i;
      }
    }
    const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
    const predKey = item.optionKeys[bestIdx] ?? item.optionKeys[0]!;
    const requestBytes = Buffer.byteLength(JSON.stringify({ input: item.state, qPayload }), 'utf8');
    return {
      id: item.id,
      suite: item.suite,
      family: item.family,
      language: item.language,
      ...(item.groupId !== undefined ? { groupId: item.groupId } : {}),
      ...(item.subtrack !== undefined ? { subtrack: item.subtrack } : {}),
      primitive: item.question.type,
      optionKeys: item.optionKeys,
      gold: item.gold,
      labelIndex,
      rawProbabilities: probs,
      predKey,
      predIndex: bestIdx,
      correct: predKey === item.gold,
      parseFailed: false,
      truncated: prep.truncated,
      latencyMs: resp.latencyMs,
      promptTokens: resp.inputTokens,
      outputTokens: 0,
      wanEgressBytes: requestBytes,
      usdCost: resp.usd,
      modelUsed: 'gemini-decision-1',
    };
  } catch {
    const uniform = normalizeDist(item.optionKeys.map(() => 1));
    const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
    return {
      id: item.id,
      suite: item.suite,
      family: item.family,
      language: item.language,
      ...(item.groupId !== undefined ? { groupId: item.groupId } : {}),
      ...(item.subtrack !== undefined ? { subtrack: item.subtrack } : {}),
      primitive: item.question.type,
      optionKeys: item.optionKeys,
      gold: item.gold,
      labelIndex,
      rawProbabilities: uniform,
      predKey: item.optionKeys[0]!,
      predIndex: 0,
      correct: false,
      parseFailed: true,
      truncated: false,
      latencyMs: 0,
      promptTokens: 0,
      outputTokens: 0,
      wanEgressBytes: 0,
      usdCost: 0,
      modelUsed: 'gemini-decision-1',
    };
  }
}

function buildGenerativeDecisionPrompt(item: ExternalDecisionItem, stateText: string): {
  readonly prompt: string;
  readonly schema: Record<string, unknown>;
} {
  const optLines = item.optionKeys.map((k) => {
    if (item.question.type === 'choice') {
      return `- "${k}": ${item.question.options[k] ?? k}`;
    }
    if (item.question.type === 'score') {
      return `- "${k}": ${item.question.levelDescriptions?.[k] ?? `Level ${k}`}`;
    }
    return `- "${k}"`;
  });
  const prompt = [
    'You are a calibrated structured decision model. Read the context and question carefully, then select the best answer key and assign well-calibrated probabilities across all allowed option keys summing to 1.0.',
    '',
    '[Context]',
    stateText,
    '',
    '[Question]',
    item.question.instructions,
    '',
    '[Allowed Option Keys]',
    ...optLines,
    '',
    'Return strictly valid JSON with fields "answer" (one of the exact allowed option keys) and "probabilities" (an array of numbers aligned in order with Allowed Option Keys summing to 1.0).',
  ].join('\n');

  const schema = {
    type: 'OBJECT',
    properties: {
      answer: { type: 'STRING', enum: item.optionKeys.slice() },
      probabilities: {
        type: 'ARRAY',
        items: { type: 'NUMBER' },
      },
    },
    required: ['answer', 'probabilities'],
  };
  return { prompt, schema };
}

export async function callGeminiGenerateJson(params: {
  readonly requestedModel:
    | 'gemini-2.5-flash'
    | 'gemini-3-flash-preview'
    | 'gemini-3.8-flash'
    | 'gemini-3.1-pro-preview';
  readonly prompt: string;
  readonly responseSchema: Record<string, unknown>;
  readonly keyRing: GeminiKeyRing;
  readonly runSpendState: { usd: number; maxUsd: number };
  readonly cacheTag: string;
  readonly bypassCache?: boolean;
}): Promise<{
  readonly text: string;
  readonly modelUsed: string;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly latencyMs: number;
  readonly usd: number;
  readonly cacheHit: boolean;
}> {
  const keyHash = {
    requestedModel: params.requestedModel,
    prompt: params.prompt,
    responseSchema: params.responseSchema,
  };
  const cPath = cachePathFor(`${params.requestedModel}_${params.cacheTag}`, keyHash);
  if (!params.bypassCache && fs.existsSync(cPath)) {
    const cached = JSON.parse(fs.readFileSync(cPath, 'utf8')) as {
      text: string;
      modelUsed: string;
      inputTokens: number;
      outputTokens: number;
      latencyMs: number;
      usd: number;
    };
    recordSpend(cached.modelUsed, cached.inputTokens, cached.outputTokens, cached.usd, true);
    return { ...cached, cacheHit: true };
  }

  assertBudgetAvailable(params.runSpendState.usd, params.runSpendState.maxUsd);

  const modelChain: string[] =
    params.requestedModel === 'gemini-2.5-flash' || params.requestedModel === 'gemini-3.8-flash'
      ? ['gemini-3-flash-preview']
      : [params.requestedModel];

  let lastErr = '';
  for (const model of modelChain) {
    const genConfig: Record<string, unknown> = {
      temperature: 0,
      responseMimeType: 'application/json',
      responseSchema: params.responseSchema,
      maxOutputTokens: model.includes('pro') ? 2048 : 1024,
    };
    if (model === 'gemini-2.5-flash' || model === 'gemini-3-flash-preview' || model === 'gemini-3.8-flash') {
      genConfig.thinkingConfig = { thinkingBudget: 0 };
    } else if (model === 'gemini-3.1-pro-preview') {
      genConfig.thinkingConfig = { thinkingLevel: 'low' };
    }

    const bodyStr = JSON.stringify({
      contents: [{ parts: [{ text: params.prompt }] }],
      generationConfig: genConfig,
    });

    for (let keyIdx = 0; keyIdx < params.keyRing.keys.length; keyIdx++) {
      const key = params.keyRing.keys[keyIdx]!;
      for (let attempt = 0; attempt < 3; attempt++) {
        const t0 = performance.now();
        const res = await fetch(
          `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent`,
          {
            method: 'POST',
            headers: { 'Content-Type': 'application/json', 'x-goog-api-key': key },
            body: bodyStr,
          },
        );
        const latencyMs = performance.now() - t0;
        const bodyText = await res.text();
        if (res.ok) {
          const json = JSON.parse(bodyText) as {
            candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
            usageMetadata?: {
              promptTokenCount?: number;
              candidatesTokenCount?: number;
              thoughtsTokenCount?: number;
            };
          };
          const outText = json.candidates?.[0]?.content?.parts?.[0]?.text ?? '';
          const inputTokens = json.usageMetadata?.promptTokenCount ?? 0;
          const outputTokens =
            (json.usageMetadata?.candidatesTokenCount ?? 0) +
            (json.usageMetadata?.thoughtsTokenCount ?? 0);
          const usd = estimateUsd(model, inputTokens, outputTokens);
          params.runSpendState.usd += usd;
          recordSpend(model, inputTokens, outputTokens, usd, false);
          const result = {
            text: outText,
            modelUsed: model,
            inputTokens,
            outputTokens,
            latencyMs,
            usd,
          };
          fs.writeFileSync(cPath, JSON.stringify(result), 'utf8');
          return { ...result, cacheHit: false };
        }
        lastErr = `${model} HTTP ${res.status}: ${bodyText.slice(0, 220)}`;
        if (res.status === 404) {
          break; // try next key or fallback model
        }
        if (res.status === 429 && bodyText.includes('limit: 0')) {
          break; // free-tier 0 quota on this key, try next key
        }
        if (res.status === 429 || res.status >= 500) {
          await delay(600 * Math.pow(2, attempt));
          continue;
        }
        break;
      }
    }
  }
  throw new Error(`Gemini generateContent failed: ${lastErr}`);
}

export function extractCleanJsonObject(rawText: string): unknown {
  const trimmed = rawText.trim();
  try {
    return JSON.parse(trimmed);
  } catch {
    const fenced = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/i);
    if (fenced?.[1]) {
      return JSON.parse(fenced[1].trim());
    }
    const objMatch = trimmed.match(/\{[\s\S]*\}/);
    if (objMatch?.[0]) {
      return JSON.parse(objMatch[0]);
    }
    throw new Error('No JSON object found in model output');
  }
}

export async function scoreItemGeminiGenerative(params: {
  readonly item: ExternalDecisionItem;
  readonly model:
    | 'gemini-2.5-flash'
    | 'gemini-3-flash-preview'
    | 'gemini-3.8-flash'
    | 'gemini-3.1-pro-preview';
  readonly keyRing: GeminiKeyRing;
  readonly runSpendState: { usd: number; maxUsd: number };
  readonly maxStateChars?: number;
}): Promise<ModelPredictionRow> {
  const { item } = params;
  const prep = truncateStateSymmetricGemini(item.state, params.maxStateChars);
  const { prompt, schema } = buildGenerativeDecisionPrompt(item, prep.text);
  const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
  try {
    const resp = await callGeminiGenerateJson({
      requestedModel: params.model,
      prompt,
      responseSchema: schema,
      keyRing: params.keyRing,
      runSpendState: params.runSpendState,
      cacheTag: item.suite,
    });
    let parseFailed = false;
    let probs = normalizeDist(item.optionKeys.map(() => 1));
    let predKey = item.optionKeys[0]!;
    let predIdx = 0;
    try {
      const parsed = extractCleanJsonObject(resp.text) as {
        answer?: string;
        probabilities?: unknown;
      };
      if (
        typeof parsed.answer === 'string' &&
        item.optionKeys.includes(parsed.answer) &&
        Array.isArray(parsed.probabilities) &&
        parsed.probabilities.length === item.optionKeys.length
      ) {
        const nums = parsed.probabilities.map((x) => Number(x));
        if (nums.some((x) => !Number.isFinite(x) || x < 0)) {
          parseFailed = true;
        } else {
          probs = normalizeDist(nums);
          predKey = parsed.answer;
          predIdx = item.optionKeys.indexOf(predKey);
          // Reconcile predKey if argmax differs slightly only when probabilities sum > 0
          let maxI = 0;
          for (let i = 1; i < probs.length; i++) {
            if ((probs[i] ?? 0) > (probs[maxI] ?? 0)) maxI = i;
          }
          if (probs[predIdx]! < 0.01 && probs[maxI]! > 0.5) {
            predIdx = maxI;
            predKey = item.optionKeys[maxI]!;
          }
        }
      } else {
        parseFailed = true;
      }
    } catch {
      parseFailed = true;
    }

    const reqBytes = Buffer.byteLength(prompt, 'utf8');
    return {
      id: item.id,
      suite: item.suite,
      family: item.family,
      language: item.language,
      ...(item.groupId !== undefined ? { groupId: item.groupId } : {}),
      ...(item.subtrack !== undefined ? { subtrack: item.subtrack } : {}),
      primitive: item.question.type,
      optionKeys: item.optionKeys,
      gold: item.gold,
      labelIndex,
      rawProbabilities: probs,
      predKey,
      predIndex: predIdx,
      correct: !parseFailed && predKey === item.gold,
      parseFailed,
      truncated: prep.truncated,
      latencyMs: resp.latencyMs,
      promptTokens: resp.inputTokens,
      outputTokens: resp.outputTokens,
      wanEgressBytes: reqBytes,
      usdCost: resp.usd,
      modelUsed: resp.modelUsed,
    };
  } catch (err) {
    if (err instanceof Error && err.message.includes('SPEND_CAP_ABORT')) {
      throw err;
    }
    return {
      id: item.id,
      suite: item.suite,
      family: item.family,
      language: item.language,
      ...(item.groupId !== undefined ? { groupId: item.groupId } : {}),
      ...(item.subtrack !== undefined ? { subtrack: item.subtrack } : {}),
      primitive: item.question.type,
      optionKeys: item.optionKeys,
      gold: item.gold,
      labelIndex,
      rawProbabilities: normalizeDist(item.optionKeys.map(() => 1)),
      predKey: item.optionKeys[0]!,
      predIndex: 0,
      correct: false,
      parseFailed: true,
      truncated: false,
      latencyMs: 0,
      promptTokens: 0,
      outputTokens: 0,
      wanEgressBytes: 0,
      usdCost: 0,
      modelUsed: params.model,
    };
  }
}

export async function mapWithConcurrency<T, R>(
  items: readonly T[],
  concurrency: number,
  fn: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let cursor = 0;
  const workers = Array.from({ length: Math.min(concurrency, items.length) }, async () => {
    while (true) {
      const idx = cursor++;
      if (idx >= items.length) break;
      results[idx] = await fn(items[idx]!, idx);
    }
  });
  await Promise.all(workers);
  return results;
}
