import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import {
  applyPriorDebiasing,
  buildContentFreeContext,
  compileQuestionPrompt,
  createDecisionEngine,
  softmax,
  type OodIndexArtifact,
  type QuestionDecisionResult,
  type StratifiedTemperatureCalibrator,
} from '../../packages/core/dist/index.js';
import {
  createLlamaServerBackend,
  LlamaDecisionSupervisor,
} from '../../packages/llama-cpp/dist/index.js';
import type { ExternalDecisionItem, ModelPredictionRow } from './types.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

export const LOCAL_PATHS = {
  repoRoot: REPO_ROOT,
  llamaDecisionsBin: path.join(REPO_ROOT, '.j-decision', 'bin', 'llama-server-decisions'),
  jAgentLlamaBin: process.env.J_DECISION_LLAMA_BIN?.trim() || '',
  baseModelGguf: process.env.J_DECISION_BASE_MODEL_GGUF?.trim() || '',
  trunk12bGguf: process.env.J_DECISION_TRUNK_12B_GGUF?.trim() || '',
  v63LoraGguf: path.join(REPO_ROOT, '.j-decision', 'models', 'gemma-4-e4b-rlcd-lora-v6.3-s1.gguf'),
  v63CalibratorPath: path.join(
    REPO_ROOT,
    'benchmarks',
    'market-eval',
    'results',
    'v1.0.0-final',
    'artifacts-v1',
    'f16',
    'calibrator.json',
  ),
  v63ConformalPath: path.join(
    REPO_ROOT,
    'benchmarks',
    'market-eval',
    'results',
    'v1.0.0-final',
    'artifacts-v1',
    'f16',
    'conformal.json',
  ),
  oodIndexPath: path.join(
    REPO_ROOT,
    'benchmarks',
    'market-eval',
    'results',
    'v1.0.0-final',
    'artifacts-v1',
    'f16',
    'ood-index.json',
  ),
  tmpDir: path.join(REPO_ROOT, '.j-decision', 'tmp'),
};

export type LocalEnvPathKey = 'jAgentLlamaBin' | 'baseModelGguf' | 'trunk12bGguf';

const LOCAL_PATH_ENV_NAMES: Readonly<Record<LocalEnvPathKey, string>> = {
  jAgentLlamaBin: 'J_DECISION_LLAMA_BIN',
  baseModelGguf: 'J_DECISION_BASE_MODEL_GGUF',
  trunk12bGguf: 'J_DECISION_TRUNK_12B_GGUF',
};

/**
 * Resolves a local model or llama-server binary path from an explicit override,
 * its corresponding `J_DECISION_*` environment variable, or throws explicitly.
 */
export function requireLocalPath(key: LocalEnvPathKey, overridePath?: string): string {
  if (typeof overridePath === 'string' && overridePath.trim().length > 0) {
    return path.resolve(overridePath.trim());
  }
  const envName = LOCAL_PATH_ENV_NAMES[key];
  const fromEnv = process.env[envName]?.trim();
  if (typeof fromEnv === 'string' && fromEnv.length > 0) {
    return path.resolve(fromEnv);
  }
  const configured = LOCAL_PATHS[key];
  if (typeof configured === 'string' && configured.trim().length > 0) {
    return path.resolve(configured.trim());
  }
  throw new Error(
    `Missing local runner path for "${key}". Pass an explicit path argument/flag or set ${envName}.`,
  );
}

export interface NvidiaVramSample {
  readonly usedMib: number;
  readonly reservedMib: number;
  readonly freeMib: number;
  readonly totalMib: number;
}

export function parseNvidiaGpuMemoryCsv(csv: string): NvidiaVramSample {
  const firstLine = csv.trim().split(/\r?\n/)[0]?.trim() ?? '';
  if (!firstLine) {
    return { usedMib: 0, reservedMib: 0, freeMib: 0, totalMib: 0 };
  }
  const parts = firstLine.split(/\s*,\s*/).map((s) => {
    const n = Number(s);
    return Number.isFinite(n) ? n : 0;
  });
  if (parts.length >= 4) {
    return {
      usedMib: parts[0] ?? 0,
      reservedMib: parts[1] ?? 0,
      freeMib: parts[2] ?? 0,
      totalMib: parts[3] ?? 0,
    };
  }
  return {
    usedMib: parts[0] ?? 0,
    reservedMib: 0,
    freeMib: parts[1] ?? 0,
    totalMib: parts[2] ?? 0,
  };
}

export function sampleNvidiaVramMib(): NvidiaVramSample {
  try {
    const out = execFileSync(
      'nvidia-smi',
      ['--query-gpu=memory.used,memory.reserved,memory.free,memory.total', '--format=csv,noheader,nounits'],
      { encoding: 'utf8' },
    ).trim();
    return parseNvidiaGpuMemoryCsv(out);
  } catch {
    try {
      const fallback = execFileSync(
        'nvidia-smi',
        ['--query-gpu=memory.used,memory.free,memory.total', '--format=csv,noheader,nounits'],
        { encoding: 'utf8' },
      ).trim();
      return parseNvidiaGpuMemoryCsv(fallback);
    } catch {
      return { usedMib: 0, reservedMib: 0, freeMib: 0, totalMib: 0 };
    }
  }
}

export function sampleProcessRssMib(pid: number): { rssMib: number; hwmMib: number } {
  try {
    const status = fs.readFileSync(`/proc/${pid}/status`, 'utf8');
    const rssMatch = status.match(/^VmRSS:\s+(\d+)\s+kB/m);
    const hwmMatch = status.match(/^VmHWM:\s+(\d+)\s+kB/m);
    return {
      rssMib: rssMatch ? Number(rssMatch[1]) / 1024 : 0,
      hwmMib: hwmMatch ? Number(hwmMatch[1]) / 1024 : 0,
    };
  } catch {
    return { rssMib: 0, hwmMib: 0 };
  }
}

export interface ManagedLlamaServer {
  readonly socketPath: string;
  readonly pid: number;
  readonly peakVramMib: number;
  readonly ctxSize: number;
  readonly swaFull: boolean;
  readonly disableCudaGraphs: boolean | 'auto';
  stop(): Promise<void>;
}

export async function startLocalLlamaServer(options: {
  readonly name: string;
  readonly modelPath?: string;
  readonly binaryPath?: string;
  readonly loraPath?: string;
  readonly ctxSize?: number;
  readonly gpuLayers?: number;
  readonly threads?: number;
  readonly swaFull?: boolean;
  readonly disableCudaGraphs?: boolean | 'auto';
  readonly parallel?: number;
  readonly cacheRamMib?: number;
  readonly maxVramMib?: number;
}): Promise<ManagedLlamaServer> {
  fs.mkdirSync(LOCAL_PATHS.tmpDir, { recursive: true });
  const sockPath = path.join(LOCAL_PATHS.tmpDir, `${options.name}-${process.pid}.sock`);
  const ctxSize = options.ctxSize ?? 12288;
  const resolvedModelPath = requireLocalPath('baseModelGguf', options.modelPath);
  const resolvedBinaryPath =
    typeof options.binaryPath === 'string' && options.binaryPath.trim().length > 0
      ? path.resolve(options.binaryPath.trim())
      : fs.existsSync(LOCAL_PATHS.llamaDecisionsBin)
        ? LOCAL_PATHS.llamaDecisionsBin
        : requireLocalPath('jAgentLlamaBin');
  const swaFull = options.swaFull ?? true;
  const disableCudaGraphs = options.disableCudaGraphs ?? true;
  const supervisor = new LlamaDecisionSupervisor({
    modelPath: resolvedModelPath,
    binaryPath: resolvedBinaryPath,
    socketPath: sockPath,
    ctxSize,
    batchSize: 2048,
    ubatchSize: 512,
    flashAttn: 'auto',
    gpuLayers: options.gpuLayers ?? 99,
    kvUnified: true,
    swaFull,
    disableCudaGraphs,
    cacheRamMib: options.cacheRamMib ?? 0,
    ...(options.parallel !== undefined ? { parallel: options.parallel } : {}),
    ...(options.threads !== undefined ? { threads: options.threads } : {}),
    ...(options.loraPath !== undefined ? { loraPath: options.loraPath } : {}),
    startupTimeoutMs: 120_000,
    allowUnverifiedLocal: true,
  });

  await supervisor.start();
  await supervisor.waitForHealth();
  const vram = sampleNvidiaVramMib();
  const maxVramMib = options.maxVramMib ?? 7702;
  if (maxVramMib > 0 && vram.usedMib > maxVramMib) {
    await supervisor.stop();
    throw new Error(`GPU VRAM safety abort: ${vram.usedMib} MiB > ${maxVramMib} MiB limit.`);
  }
  return {
    socketPath: sockPath,
    pid: supervisor.pid ?? 0,
    peakVramMib: vram.usedMib,
    ctxSize,
    swaFull,
    disableCudaGraphs,
    async stop() {
      await supervisor.stop();
    },
  };
}

export const SYMMETRIC_MAX_STATE_CHARS = 24_000;

export function truncateStateSymmetric(
  state: string,
  maxChars: number = SYMMETRIC_MAX_STATE_CHARS,
): { readonly text: string; readonly truncated: boolean } {
  if (state.trim().length === 0) {
    return { text: '(No external context provided — evaluate directly from the question.)', truncated: false };
  }
  if (state.length <= maxChars) {
    return { text: state, truncated: false };
  }
  const headChars = Math.floor(maxChars * 0.65);
  const tailChars = maxChars - headChars - 24;
  return {
    text: `${state.slice(0, headChars)}\n...[truncated]...\n${state.slice(state.length - tailChars)}`,
    truncated: true,
  };
}

/**
 * Retains highAssurance pooled probabilities as centered log-odds logits so
 * temperature calibration never reverts HA predictions back to unrotated r=0 debiasedLogits.
 */
export function extractRunnerRowLogits(
  ans: Pick<QuestionDecisionResult, 'probabilities' | 'debiasedLogits' | 'highAssurance'>,
  optionKeys: readonly string[],
  highAssurance: boolean,
): number[] {
  if (highAssurance || ans.highAssurance !== undefined) {
    const raw = optionKeys.map((k) => Math.log(Math.max(1e-12, ans.probabilities[k] ?? 1e-12)));
    const mean = raw.reduce((acc, v) => acc + v, 0) / Math.max(1, raw.length);
    return raw.map((v) => v - mean);
  }
  return optionKeys.map((k) => ans.debiasedLogits[k] ?? -88);
}

export function sanitizeQuestionForEngine(q: ExternalDecisionItem['question']): ExternalDecisionItem['question'] {
  if (q.type !== 'choice') {
    return q;
  }
  const cleanOpts: Record<string, string> = {};
  for (const [k, v] of Object.entries(q.options)) {
    const trimmed = typeof v === 'string' ? v.trim() : '';
    cleanOpts[k] = trimmed.length > 0 ? v : '-';
  }
  return {
    type: 'choice',
    instructions: q.instructions.trim().length > 0 ? q.instructions : 'Select the best option.',
    options: cleanOpts,
  };
}

export async function runJDecisionLocalSuite(params: {
  readonly items: readonly ExternalDecisionItem[];
  readonly socketPath: string;
  readonly highAssurance: boolean;
  readonly modelLabel: string;
  readonly modelId?: string;
  readonly oodIndex?: OodIndexArtifact;
  readonly maxStateChars?: number;
  readonly radixBase?: number;
  readonly timeoutMs?: number;
  readonly progressEvery?: number;
}): Promise<{
  readonly rows: ModelPredictionRow[];
  readonly peakVramMib: number;
}> {
  const maxStateChars = params.maxStateChars ?? SYMMETRIC_MAX_STATE_CHARS;
  const resolvedModelId = params.modelId ?? 'google/gemma-4-E4B-it';
  const backend = createLlamaServerBackend({
    socketPath: params.socketPath,
    modelId: resolvedModelId,
    preferNativeEndpoint: true,
    returnPooledHiddenState: params.oodIndex !== undefined,
    timeoutMs: params.timeoutMs ?? 300_000,
  });
  const engine = createDecisionEngine({
    backend,
    modelId: resolvedModelId,
    promptTemplateFormat: 'gemma_turn',
    usePriorDebiasing: false,
    useBatch: true,
    highAssurance: params.highAssurance ? { enabled: true, choiceRotations: 3 } : false,
    ...(params.oodIndex !== undefined ? { oodIndex: params.oodIndex } : {}),
  });
  await engine.init();

  const rows: ModelPredictionRow[] = [];
  let peakVramMib = sampleNvidiaVramMib().usedMib;
  const progressEvery = params.progressEvery ?? 250;

  for (let i = 0; i < params.items.length; i++) {
    const item = params.items[i]!;
    const cleanQuestion = sanitizeQuestionForEngine(item.question);
    let budget = maxStateChars;
    let truncated = false;
    let evalRes;
    const t0 = performance.now();

    for (let retry = 0; retry < 6; retry++) {
      const prep = truncateStateSymmetric(item.state, budget);
      truncated = prep.truncated;
      const effectiveRadixBase = params.radixBase ?? (item.optionKeys.length > 62 ? 16 : undefined);
      try {
        evalRes = await engine.evaluate({
          context: {
            text: prep.text,
            domain: item.family,
            language: item.language,
          },
          questions: {
            [item.questionId]: cleanQuestion,
          },
          ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
        });
        break;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (
          retry < 5 &&
          (msg.includes('exceeds') ||
            msg.includes('context') ||
            msg.includes('exceed_context') ||
            msg.includes('HTTP 400') ||
            msg.includes('HTTP 500'))
        ) {
          budget = Math.max(512, Math.floor(budget * 0.5));
          continue;
        }
        throw err;
      }
    }

    const latencyMs = performance.now() - t0;
    const ans = evalRes!.answers[item.questionId]!;
    const rawProbs = item.optionKeys.map((k) => ans.rawProbabilities[k] ?? 0);
    const rawLogits = extractRunnerRowLogits(ans, item.optionKeys, params.highAssurance);
    const probs = item.optionKeys.map((k) => ans.probabilities[k] ?? 0);
    const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
    const predIndex = Math.max(0, item.optionKeys.indexOf(ans.topOption));

    rows.push({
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
      rawLogits,
      rawProbabilities: rawProbs,
      predKey: ans.topOption,
      predIndex,
      correct: ans.topOption === item.gold,
      parseFailed: false,
      truncated,
      abstained: evalRes!.abstained || ans.abstained,
      oodAbstained: evalRes!.ood.abstained,
      oodDistance: evalRes!.ood.distance,
      isSingleton: ans.isSingleton,
      ...(ans.coherence !== undefined ? { complementCoherenceError: ans.coherence.error } : {}),
      ...(ans.highAssurance?.meanPairwiseTvd !== undefined
        ? { permutationTvd: ans.highAssurance.meanPairwiseTvd }
        : {}),
      latencyMs,
      promptTokens: evalRes!.receipt.promptTokens,
      outputTokens: 0,
      wanEgressBytes: 0,
      usdCost: 0,
      modelUsed: params.modelLabel,
      ...(evalRes!.ood.featureSource !== undefined
        ? { featureSource: evalRes!.ood.featureSource }
        : {}),
    });

    if ((i + 1) % progressEvery === 0 || i + 1 === params.items.length) {
      const curVram = sampleNvidiaVramMib().usedMib;
      if (curVram > peakVramMib) peakVramMib = curVram;
      process.stderr.write(`[${params.modelLabel}] ${i + 1}/${params.items.length} (VRAM ${curVram} MiB)\n`);
    }
    void probs;
  }

  return { rows, peakVramMib };
}

/**
 * Clean-room AnyJev readout (`0` copied code, `0` downloaded AnyJev weights) on identical base `E4B`.
 * - `mode === '1pass'`: single-pass option-token readout + content-free label-prior debiasing.
 * - `mode === 'full'`: label-prior debiasing + log-space averaging across all K cyclic option rotations.
 */
export async function runCleanRoomAnyJevSuite(params: {
  readonly items: readonly ExternalDecisionItem[];
  readonly socketPath: string;
  readonly mode: '1pass' | 'full';
  readonly preferNativeEndpoint?: boolean;
  readonly maxStateChars?: number;
  readonly radixBase?: number;
  readonly progressEvery?: number;
}): Promise<{
  readonly rows: ModelPredictionRow[];
  readonly peakVramMib: number;
}> {
  const maxStateChars = params.maxStateChars ?? SYMMETRIC_MAX_STATE_CHARS;
  const preferNative = params.preferNativeEndpoint ?? true;
  const backend = createLlamaServerBackend({
    socketPath: params.socketPath,
    modelId: 'google/gemma-4-E4B-it',
    preferNativeEndpoint: preferNative,
    returnPooledHiddenState: false,
    timeoutMs: 120_000,
  });

  const priorCache = new Map<string, number[]>();
  const rows: ModelPredictionRow[] = [];
  let peakVramMib = sampleNvidiaVramMib().usedMib;
  const progressEvery = params.progressEvery ?? 250;

  for (let i = 0; i < params.items.length; i++) {
    const item = params.items[i]!;
    const cleanQuestion = sanitizeQuestionForEngine(item.question);
    const kCount = item.optionKeys.length;

    // For K > 62 (Radix two-pass items such as nlu-eval-68 / helmet), run 1-pass generalized radixBase with prior debiasing via DecisionEngine on base E4B.
    if (kCount > 62) {
      const engine = createDecisionEngine({
        backend,
        modelId: 'google/gemma-4-E4B-it',
        promptTemplateFormat: 'gemma_turn',
        usePriorDebiasing: true,
        priorDebiasAlpha: 1.0,
        useBatch: preferNative,
        highAssurance: false,
        radixBase: params.radixBase ?? 16,
      });
      await engine.init();
      let budget = maxStateChars;
      let truncated = false;
      let evalRes;
      const t0 = performance.now();
      for (let retry = 0; retry < 6; retry++) {
        const prep = truncateStateSymmetric(item.state, budget);
        truncated = prep.truncated;
        try {
          evalRes = await engine.evaluate({
            context: { text: prep.text, domain: item.family, language: item.language },
            questions: { [item.questionId]: cleanQuestion },
          });
          break;
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          if (retry < 5 && (msg.includes('exceeds') || msg.includes('context') || msg.includes('exceed_context') || msg.includes('HTTP 400') || msg.includes('HTTP 500'))) {
            budget = Math.max(512, Math.floor(budget * 0.5));
            continue;
          }
          throw err;
        }
      }
      const latencyMs = performance.now() - t0;
      const ans = evalRes!.answers[item.questionId]!;
      const probs = item.optionKeys.map((k) => ans.probabilities[k] ?? 0);
      const rawLogits = item.optionKeys.map((k) => ans.debiasedLogits[k] ?? -88);
      const predIndex = Math.max(0, item.optionKeys.indexOf(ans.topOption));
      const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));
      rows.push({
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
        rawLogits,
        rawProbabilities: probs,
        predKey: ans.topOption,
        predIndex,
        correct: ans.topOption === item.gold,
        parseFailed: false,
        truncated,
        latencyMs,
        promptTokens: evalRes!.receipt.promptTokens,
        outputTokens: 0,
        wanEgressBytes: 0,
        usdCost: 0,
        modelUsed: params.mode === '1pass' ? 'anyjev-1pass-e4b-cleanroom' : 'anyjev-full-e4b-cleanroom',
      });
      continue;
    }

    const rotations = params.mode === 'full' && cleanQuestion.type === 'choice' ? Math.min(kCount, 10) : 1;
    let budget = maxStateChars;
    let truncated = false;
    let sumDebiasedLogits = new Array<number>(kCount).fill(0);
    let totalPromptTokens = 0;
    const t0 = performance.now();

    for (let retry = 0; retry < 6; retry++) {
      const prep = truncateStateSymmetric(item.state, budget);
      truncated = prep.truncated;
      sumDebiasedLogits = new Array<number>(kCount).fill(0);
      totalPromptTokens = 0;

      try {
        const requestsToScore: Array<{
          rot: number;
          optionOrder: readonly string[];
          compiled: ReturnType<typeof compileQuestionPrompt>;
        }> = [];

        for (let rot = 0; rot < rotations; rot++) {
          const compiled = compileQuestionPrompt({
            questionId: item.questionId,
            question: cleanQuestion,
            context: {
              text: prep.text,
              domain: item.family,
              language: item.language,
            },
            ...(rot > 0 ? { cyclicShift: rot } : {}),
            templateFormat: 'gemma_turn',
          });
          requestsToScore.push({
            rot,
            optionOrder: compiled.options.map((o) => o.key),
            compiled,
          });
        }

        // Compute or reuse content-free prior logits for shift 0
        const priorKey = `${item.language}:${cleanQuestion.type}:${kCount}:${cleanQuestion.instructions}`;
        let basePriorLogits = priorCache.get(priorKey);
        if (!basePriorLogits) {
          const priorCompiled = compileQuestionPrompt({
            questionId: item.questionId,
            question: cleanQuestion,
            context: buildContentFreeContext(item.language, item.family),
            templateFormat: 'gemma_turn',
          });
          const priorRes = await backend.scorePass({
            prompt: priorCompiled.prompt,
            gbnfGrammar: priorCompiled.gbnfGrammar,
            candidateTokens: priorCompiled.tokens,
            questionId: item.questionId,
            kind: 'prior',
            contextPrefix: priorCompiled.contextPrefix,
            contextPrefixLength: priorCompiled.contextPrefixLength,
          });
          basePriorLogits = priorCompiled.tokens.map((t) => priorRes.tokenLogits[t] ?? -88);
          priorCache.set(priorKey, basePriorLogits);
        }

        if (preferNative && backend.scoreBatch && requestsToScore.length > 1) {
          const batchRes = await backend.scoreBatch(
            requestsToScore.map((r) => ({
              prompt: r.compiled.prompt,
              gbnfGrammar: r.compiled.gbnfGrammar,
              candidateTokens: r.compiled.tokens,
              questionId: item.questionId,
              kind: 'factual' as const,
              contextPrefix: r.compiled.contextPrefix,
              contextPrefixLength: r.compiled.contextPrefixLength,
            })),
          );
          for (let b = 0; b < requestsToScore.length; b++) {
            const reqInfo = requestsToScore[b]!;
            const res = batchRes[b]!;
            totalPromptTokens += res.promptTokens ?? 0;
            const rawVec = reqInfo.compiled.tokens.map((t) => res.tokenLogits[t] ?? -88);
            const debiased = applyPriorDebiasing(rawVec, basePriorLogits, 1.0);
            for (let oi = 0; oi < reqInfo.optionOrder.length; oi++) {
              const origIdx = item.optionKeys.indexOf(reqInfo.optionOrder[oi]!);
              if (origIdx >= 0) {
                sumDebiasedLogits[origIdx] = (sumDebiasedLogits[origIdx] ?? 0) + debiased[oi]!;
              }
            }
          }
        } else {
          for (const reqInfo of requestsToScore) {
            const res = await backend.scorePass({
              prompt: reqInfo.compiled.prompt,
              gbnfGrammar: reqInfo.compiled.gbnfGrammar,
              candidateTokens: reqInfo.compiled.tokens,
              questionId: item.questionId,
              kind: 'factual',
              contextPrefix: reqInfo.compiled.contextPrefix,
              contextPrefixLength: reqInfo.compiled.contextPrefixLength,
            });
            totalPromptTokens += res.promptTokens ?? 0;
            const rawVec = reqInfo.compiled.tokens.map((t) => res.tokenLogits[t] ?? -88);
            const debiased = applyPriorDebiasing(rawVec, basePriorLogits, 1.0);
            for (let oi = 0; oi < reqInfo.optionOrder.length; oi++) {
              const origIdx = item.optionKeys.indexOf(reqInfo.optionOrder[oi]!);
              if (origIdx >= 0) {
                sumDebiasedLogits[origIdx] = (sumDebiasedLogits[origIdx] ?? 0) + debiased[oi]!;
              }
            }
          }
        }
        break;
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (
          retry < 5 &&
          (msg.includes('exceeds') ||
            msg.includes('context') ||
            msg.includes('exceed_context') ||
            msg.includes('HTTP 400') ||
            msg.includes('HTTP 500'))
        ) {
          budget = Math.max(512, Math.floor(budget * 0.5));
          continue;
        }
        throw err;
      }
    }

    const latencyMs = performance.now() - t0;
    const meanLogits = sumDebiasedLogits.map((v) => v / rotations);
    const probs = softmax(meanLogits);
    let predIndex = 0;
    for (let k = 1; k < probs.length; k++) {
      if ((probs[k] ?? 0) > (probs[predIndex] ?? 0)) predIndex = k;
    }
    const predKey = item.optionKeys[predIndex] ?? item.optionKeys[0]!;
    const labelIndex = Math.max(0, item.optionKeys.indexOf(item.gold));

    rows.push({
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
      rawLogits: meanLogits,
      rawProbabilities: probs,
      predKey,
      predIndex,
      correct: predKey === item.gold,
      parseFailed: false,
      truncated,
      latencyMs,
      promptTokens: totalPromptTokens,
      outputTokens: 0,
      wanEgressBytes: 0,
      usdCost: 0,
      modelUsed: params.mode === '1pass' ? 'anyjev-1pass-e4b-cleanroom' : 'anyjev-full-e4b-cleanroom',
    });

    if ((i + 1) % progressEvery === 0 || i + 1 === params.items.length) {
      const curVram = sampleNvidiaVramMib().usedMib;
      if (curVram > peakVramMib) peakVramMib = curVram;
      process.stderr.write(
        `[AnyJev-${params.mode}] ${i + 1}/${params.items.length} (VRAM ${curVram} MiB)\n`,
      );
    }
  }

  return { rows, peakVramMib };
}

export function loadV63Calibrator(): StratifiedTemperatureCalibrator {
  return JSON.parse(fs.readFileSync(LOCAL_PATHS.v63CalibratorPath, 'utf8')) as StratifiedTemperatureCalibrator;
}

export function loadOodIndex(): OodIndexArtifact {
  return JSON.parse(fs.readFileSync(LOCAL_PATHS.oodIndexPath, 'utf8')) as OodIndexArtifact;
}
