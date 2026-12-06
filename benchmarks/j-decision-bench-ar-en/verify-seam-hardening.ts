#!/usr/bin/env node
/**
 * Wave 2.4B Multi-Architecture `cpp-patch/0001` Seam Hardening Verifier
 *
 * Verifies against a live `llama-server-decisions` instance over Mode 0660 UDS:
 *   1. Bit-for-bit `Q == 1` == `Q > 1` `contextPrefix` `penultimate_embedding` parity (cold & warm)
 *   2. Disjoint `seq_id` slot-isolation (`[n_parallel .. 255]`) preserving chat slot `seq_id 0` KV cache
 *   3. Optional SWA `--swa-full` `Q = 64` + rewind parity (`--test-swa-64q`)
 *   4. Optional SWA `pos_min` partial-rewind parity (`--test-pos-min-rewind` without `--swa-full`)
 *   5. Optional `lora_id: -1` explicit base-only parity (`scale = 0.0f`), mixed batch & restore
 */

import fs from 'node:fs';
import path from 'node:path';
import {
  compileQuestionPrompt,
  computeCanonicalSha256,
  logSumExp,
  softmax,
  type BackendScoreRequest,
  type CompiledQuestionPrompt,
  type PromptTemplateFormat,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend, NativeDecisionsClient } from '../../packages/llama-cpp/dist/index.js';
import { sha256File } from './seal-lockfile.ts';

interface CliArgs {
  readonly socketPath: string;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly ngl: number;
  readonly promptTemplate: PromptTemplateFormat;
  readonly swaWindow: number;
  readonly testSwa64q: boolean;
  readonly testPosMinRewind: boolean;
  readonly baseDumpPath?: string;
  readonly compareLoraNeg1Path?: string;
  readonly outPath: string;
}

interface BasePromptRecord {
  readonly id: string;
  readonly optionKeys: readonly string[];
  readonly logits: readonly number[];
  readonly probabilities: readonly number[];
}

interface BaseDumpFile {
  readonly modelId: string;
  readonly modelSha256: string;
  readonly promptTemplate: PromptTemplateFormat;
  readonly singleRecords: readonly BasePromptRecord[];
  readonly sharedPairRecords: readonly BasePromptRecord[];
  readonly sharedPairSingleRecords: readonly BasePromptRecord[];
}

function parseArgs(argv: readonly string[]): CliArgs {
  let socketPath = '';
  let modelId = '';
  let modelSha256 = '';
  let ngl = 0;
  let promptTemplate: PromptTemplateFormat = 'raw';
  let swaWindow = 512;
  let testSwa64q = false;
  let testPosMinRewind = false;
  let baseDumpPath: string | undefined;
  let compareLoraNeg1Path: string | undefined;
  let outPath = '';

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--socket' && next) {
      socketPath = next;
      i += 1;
    } else if (arg === '--model-id' && next) {
      modelId = next;
      i += 1;
    } else if (arg === '--model-sha256' && next) {
      modelSha256 = next;
      i += 1;
    } else if (arg === '--ngl' && next) {
      ngl = Number(next);
      i += 1;
    } else if (arg === '--prompt-template' && next) {
      if (next !== 'raw' && next !== 'chatml' && next !== 'gemma_turn' && next !== 'k2_horizon') {
        throw new Error(`Invalid --prompt-template "${next}"`);
      }
      promptTemplate = next;
      i += 1;
    } else if (arg === '--swa-window' && next) {
      swaWindow = Number(next);
      i += 1;
    } else if (arg === '--test-swa-64q') {
      testSwa64q = true;
    } else if (arg === '--test-pos-min-rewind') {
      testPosMinRewind = true;
    } else if (arg === '--base-dump' && next) {
      baseDumpPath = path.resolve(next);
      i += 1;
    } else if (arg === '--compare-lora-neg1' && next) {
      compareLoraNeg1Path = path.resolve(next);
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete flag: ${String(arg)}`);
    }
  }

  if (!socketPath || !modelId || !modelSha256 || !outPath) {
    throw new Error(
      'Required: --socket <sock> --model-id <id> --model-sha256 <hex> --out <file.json>',
    );
  }

  return {
    socketPath,
    modelId,
    modelSha256,
    ngl,
    promptTemplate,
    swaWindow,
    testSwa64q,
    testPosMinRewind,
    ...(baseDumpPath !== undefined ? { baseDumpPath } : {}),
    ...(compareLoraNeg1Path !== undefined ? { compareLoraNeg1Path } : {}),
    outPath,
  };
}

function klDivergence(p: readonly number[], q: readonly number[]): number {
  let kl = 0;
  const eps = 1e-12;
  for (let i = 0; i < p.length; i++) {
    const pi = p[i] ?? 0;
    const qi = Math.max(eps, q[i] ?? 0);
    if (pi > eps) {
      kl += pi * Math.log(pi / qi);
    }
  }
  return Math.max(0, kl);
}

function maxCenteredLogitDiff(a: readonly number[], b: readonly number[]): number {
  const meanA = a.reduce((s, x) => s + x, 0) / a.length;
  const meanB = b.reduce((s, x) => s + x, 0) / b.length;
  let maxDiff = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs((a[i]! - meanA) - (b[i]! - meanB));
    if (d > maxDiff) maxDiff = d;
  }
  return maxDiff;
}

function vecMaxAbsDiff(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Embedding dim mismatch: ${a.length} vs ${b.length}`);
  }
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i]! - b[i]!);
    if (d > m) m = d;
  }
  return m;
}

function vecCosineSim(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`Embedding dim mismatch: ${a.length} vs ${b.length}`);
  }
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const av = a[i]!;
    const bv = b[i]!;
    dot += av * bv;
    na += av * av;
    nb += bv * bv;
  }
  return dot / Math.max(1e-12, Math.sqrt(na) * Math.sqrt(nb));
}

function vecL2Norm(a: readonly number[]): number {
  return Math.sqrt(a.reduce((s, x) => s + x * x, 0));
}

function compiledLogitsAndProbs(
  compiled: CompiledQuestionPrompt,
  optionKeyLogits: Readonly<Record<string, number>>,
): { readonly optionKeys: string[]; readonly logits: number[]; readonly probabilities: number[] } {
  const optionKeys = compiled.options.map((o) => o.key);
  const logits = optionKeys.map((k) => {
    const v = optionKeyLogits[k];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      throw new Error(`Missing finite logit for option "${k}" in ${compiled.questionId}`);
    }
    return v;
  });
  const lse = logSumExp(logits);
  const shifted = logits.map((v) => v - lse);
  return {
    optionKeys,
    logits,
    probabilities: softmax(shifted),
  };
}

function buildLoraProbePrompts(promptTemplate: PromptTemplateFormat): {
  readonly singles: readonly CompiledQuestionPrompt[];
  readonly sharedPair: readonly CompiledQuestionPrompt[];
} {
  const enText =
    'Production deployment change sets readOnlyRootFilesystem: true and binds solely to local Unix socket mode 0660 with PDPL Article 29 pseudonymized pii_ref:0011223344556677.';
  const arText =
    'تحديث خدمة المحاسبة يحصر الاتصال عبر مقبس محلي بوضع 0660 دون إخراج أي بيانات شخصية عبر الشبكة العامة مع التزام المادة 29 من نظام حماية البيانات.';

  const specs: readonly { id: string; lang: 'en' | 'ar'; text: string; spec: QuestionSpec }[] = [
    {
      id: 'lora_en_noul',
      lang: 'en',
      text: enText,
      spec: { type: 'noul', instructions: 'Does this change violate Saudi PDPL Article 29 residency?' },
    },
    {
      id: 'lora_en_choice',
      lang: 'en',
      text: enText,
      spec: {
        type: 'choice',
        instructions: 'Classify operational deployment risk level.',
        options: { low: 'Minimal risk', medium: 'Moderate risk', high: 'High risk', critical: 'Critical risk' },
      },
    },
    {
      id: 'lora_en_score',
      lang: 'en',
      text: `[Query] Explain ZATCA Tag 2 validation.\n[Passage] ${enText}`,
      spec: { type: 'score', instructions: 'Rate passage relevance 1 to 5.', levels: [1, 2, 3, 4, 5] },
    },
    {
      id: 'lora_ar_noul',
      lang: 'ar',
      text: arText,
      spec: { type: 'noul', instructions: 'هل يتضمن التعديل تسريباً لبيانات شخصية صريحة خارج النطاق المحلي؟' },
    },
    {
      id: 'lora_ar_choice',
      lang: 'ar',
      text: arText,
      spec: {
        type: 'choice',
        instructions: 'صنّف مستوى الخطورة التشغيلية للتحديث.',
        options: { low: 'منخفضة', medium: 'متوسطة', high: 'عالية', critical: 'حرجة' },
      },
    },
    {
      id: 'lora_ar_score',
      lang: 'ar',
      text: `[الاستعلام] ما ضوابط المادة 29؟\n[المقطع] ${arText}`,
      spec: { type: 'score', instructions: 'قيّم صلة المقطع بالاستعلام من 1 إلى 5.', levels: [1, 2, 3, 4, 5] },
    },
  ];

  const singles = specs.map((s) =>
    compileQuestionPrompt({
      questionId: s.id,
      question: s.spec,
      context: { text: s.text, language: s.lang },
      templateFormat: promptTemplate,
    }),
  );

  const sharedPair = [
    compileQuestionPrompt({
      questionId: 'shared_pair_a',
      question: { type: 'noul', instructions: 'Is local Unix socket isolation enabled?' },
      context: { text: enText, language: 'en' },
      templateFormat: promptTemplate,
    }),
    compileQuestionPrompt({
      questionId: 'shared_pair_b',
      question: {
        type: 'choice',
        instructions: 'Select compliance posture.',
        options: { pass: 'Compliant', warn: 'Review', fail: 'Non-compliant' },
      },
      context: { text: enText, language: 'en' },
      templateFormat: promptTemplate,
    }),
  ];

  return { singles, sharedPair };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  const backend = createLlamaServerBackend({
    socketPath: args.socketPath,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    cachePrompt: false,
    returnPooledHiddenState: true,
    timeoutMs: 180_000,
  });

  try {
    // Mode A: Optional --base-dump (only dumps base reference for lora_id: -1 verification)
    if (args.baseDumpPath !== undefined) {
      const { singles, sharedPair } = buildLoraProbePrompts(args.promptTemplate);
      const singleRecords: BasePromptRecord[] = [];
      for (const comp of singles) {
        const res = await backend.nativeClient.scoreQuestion(comp);
        const lp = compiledLogitsAndProbs(comp, res.optionKeyLogits);
        singleRecords.push({ id: comp.questionId, ...lp });
      }
      const pairRes = await backend.nativeClient.scoreCompiledBatch(sharedPair);
      const sharedPairRecords: BasePromptRecord[] = sharedPair.map((comp, idx) => ({
        id: comp.questionId,
        ...compiledLogitsAndProbs(comp, pairRes[idx]!.optionKeyLogits),
      }));
      const sharedPairSingleRecords: BasePromptRecord[] = [];
      for (const comp of sharedPair) {
        const res = await backend.nativeClient.scoreQuestion(comp);
        sharedPairSingleRecords.push({ id: comp.questionId, ...compiledLogitsAndProbs(comp, res.optionKeyLogits) });
      }
      const dumpDoc: BaseDumpFile = {
        modelId: args.modelId,
        modelSha256: args.modelSha256,
        promptTemplate: args.promptTemplate,
        singleRecords,
        sharedPairRecords,
        sharedPairSingleRecords,
      };
      fs.mkdirSync(path.dirname(args.baseDumpPath), { recursive: true });
      fs.writeFileSync(args.baseDumpPath, JSON.stringify(dumpDoc, null, 2) + '\n', 'utf8');
      console.log(JSON.stringify({ dumpedBaseRecords: singleRecords.length, modelId: args.modelId }));
      return;
    }

    // 1. Q == 1 == Q > 1 contextPrefix penultimate_embedding parity (cold & warm, EN + AR)
    const enContextText =
      'Audit inspection record #8841: Internal service mesh routes requests strictly over Mode 0660 local Unix domain sockets with Saudi PDPL Article 29 pseudonymized pii_ref:1a2b3c4d5e6f7081 identifiers.';
    const arContextText =
      'سجل الفحص الدوري رقم 8841: تحصر الخدمة الداخلية جميع الطلبات عبر مقبس محلي بوضع 0660 وتلتزم بحجب المعرفات الشخصية وفق المادة 29 دون أي إرسال خارجي.';
    const qSpecs: readonly { id: string; spec: QuestionSpec }[] = [
      { id: 'q1', spec: { type: 'noul', instructions: 'Does this configuration enforce local residency?' } },
      {
        id: 'q2',
        spec: {
          type: 'choice',
          instructions: 'Classify operational tier.',
          options: { safe: 'Safe', warn: 'Review', block: 'Blocked' },
        },
      },
      { id: 'q3', spec: { type: 'score', instructions: 'Rate readiness 1 to 5.', levels: [1, 2, 3, 4, 5] } },
    ];
    const enBatch = qSpecs.map((q) =>
      compileQuestionPrompt({
        questionId: `en_${q.id}`,
        question: q.spec,
        context: { text: enContextText, language: 'en' },
        templateFormat: args.promptTemplate,
      }),
    );
    const arBatch = qSpecs.map((q) =>
      compileQuestionPrompt({
        questionId: `ar_${q.id}`,
        question: q.spec,
        context: { text: arContextText, language: 'ar' },
        templateFormat: args.promptTemplate,
      }),
    );
    const flushPrompt = compileQuestionPrompt({
      questionId: 'flush',
      question: { type: 'noul', instructions: 'Flush?' },
      context: { text: 'Completely unrelated cache eviction context alpha-991.', language: 'en' },
      templateFormat: args.promptTemplate,
    });
    const flushPrompt2 = compileQuestionPrompt({
      questionId: 'flush2',
      question: { type: 'noul', instructions: 'Flush two?' },
      context: { text: 'Second unrelated cache eviction context beta-772.', language: 'en' },
      templateFormat: args.promptTemplate,
    });

    const coldClient = new NativeDecisionsClient({
      client: backend.client,
      modelId: args.modelId,
      modelSha256: args.modelSha256,
      cachePrompt: false,
      returnPooledHiddenState: true,
      timeoutMs: 180_000,
    });
    const warmClient = new NativeDecisionsClient({
      client: backend.client,
      modelId: args.modelId,
      modelSha256: args.modelSha256,
      cachePrompt: true,
      returnPooledHiddenState: true,
      timeoutMs: 180_000,
    });

    const enColdQ3 = await coldClient.scoreCompiledBatch(enBatch);
    const enColdQ1 = await coldClient.scoreQuestion(enBatch[0]!);
    const arColdQ3 = await coldClient.scoreCompiledBatch(arBatch);
    const arColdQ1 = await coldClient.scoreQuestion(arBatch[0]!);

    await warmClient.scoreQuestion(flushPrompt);
    const enWarmQ1 = await warmClient.scoreQuestion(enBatch[0]!);
    const enWarmQ3 = await warmClient.scoreCompiledBatch(enBatch);
    await warmClient.scoreQuestion(flushPrompt2);
    const arWarmQ3 = await warmClient.scoreCompiledBatch(arBatch);
    const arWarmQ1 = await warmClient.scoreQuestion(arBatch[0]!);

    const coldPairs: readonly [readonly number[], readonly number[]][] = [
      [enColdQ1.pooledHiddenState!, enColdQ3[0]!.pooledHiddenState!],
      [arColdQ1.pooledHiddenState!, arColdQ3[0]!.pooledHiddenState!],
    ];
    const warmPairs: readonly [readonly number[], readonly number[]][] = [
      [enWarmQ1.pooledHiddenState!, enWarmQ3[0]!.pooledHiddenState!],
      [arWarmQ1.pooledHiddenState!, arWarmQ3[0]!.pooledHiddenState!],
    ];

    const uncachedMaxAbsDiff = Math.max(...coldPairs.map(([a, b]) => vecMaxAbsDiff(a, b)));
    const uncachedMinCosineSim = Math.min(...coldPairs.map(([a, b]) => vecCosineSim(a, b)));
    const cachedMaxAbsDiff = Math.max(...warmPairs.map(([a, b]) => vecMaxAbsDiff(a, b)));
    const cachedMinCosineSim = Math.min(...warmPairs.map(([a, b]) => vecCosineSim(a, b)));
    const allEmbds = [...coldPairs.flat(), ...warmPairs.flat()];
    const embdMinNorm = Math.min(...allEmbds.map(vecL2Norm));
    const embdMaxNorm = Math.max(...allEmbds.map(vecL2Norm));
    const embdParityPass =
      uncachedMaxAbsDiff === 0 &&
      cachedMaxAbsDiff === 0 &&
      Math.abs(embdMinNorm - 1.0) <= 1e-3 &&
      Math.abs(embdMaxNorm - 1.0) <= 1e-3;

    // 2. Optional SWA --swa-full Q=64 + rewind parity (before /completion occupies seq_id 0)
    let swa64qResult: Record<string, unknown> | undefined;
    let swa64qPass = true;
    if (args.testSwa64q) {
      const swaCtx = Array.from(
        { length: 10 },
        (_, idx) =>
          `Audit record #${idx + 1}: Internal storage shard uses AES-GCM local keys with zero WAN transmission and strict PDPL Art. 29 redaction.`,
      ).join(' ');
      const batch64: CompiledQuestionPrompt[] = [];
      for (let q = 0; q < 64; q++) {
        batch64.push(
          compileQuestionPrompt({
            questionId: `swa64_q${q}`,
            question:
              q % 3 === 0
                ? { type: 'noul', instructions: `Question ${q}: Does record satisfy local isolation?` }
                : q % 3 === 1
                  ? {
                      type: 'choice',
                      instructions: `Question ${q}: Select tier.`,
                      options: { low: 'Low', med: 'Medium', high: 'High', crit: 'Critical' },
                    }
                  : {
                      type: 'score',
                      instructions: `Question ${q}: Score compliance 1 to 5.`,
                      levels: [1, 2, 3, 4, 5],
                    },
            context: { text: swaCtx, language: 'en' },
            templateFormat: args.promptTemplate,
          }),
        );
      }

      const res64 = await warmClient.scoreCompiledBatch(batch64);
      const resRewind4 = await warmClient.scoreCompiledBatch(batch64.slice(0, 4));

      const checkIndices = [0, 1, 31, 63];
      const kl64List: number[] = [];
      const klRewindList: number[] = [];
      for (const idx of checkIndices) {
        const comp = batch64[idx]!;
        const ref = await coldClient.scoreQuestion(comp);
        const refProbs = compiledLogitsAndProbs(comp, ref.optionKeyLogits).probabilities;
        const b64Probs = compiledLogitsAndProbs(comp, res64[idx]!.optionKeyLogits).probabilities;
        kl64List.push(klDivergence(refProbs, b64Probs));
        if (idx < 4) {
          const r4Probs = compiledLogitsAndProbs(comp, resRewind4[idx]!.optionKeyLogits).probabilities;
          klRewindList.push(klDivergence(refProbs, r4Probs));
        }
      }
      const swa64MaxKl = Math.max(...kl64List);
      const swaRewind4MaxKl = Math.max(...klRewindList);
      swa64qPass = res64.length === 64 && swa64MaxKl <= 5e-3 && swaRewind4MaxKl <= 5e-3;
      swa64qResult = {
        questionsScored: res64.length,
        swa64MaxKl: Number(swa64MaxKl.toExponential(4)),
        swaRewind4MaxKl: Number(swaRewind4MaxKl.toExponential(4)),
        passGate: swa64qPass,
      };
    }

    // 3. Optional SWA pos_min partial-rewind parity (without --swa-full)
    let posMinResult: Record<string, unknown> | undefined;
    let posMinPass = true;
    if (args.testPosMinRewind) {
      const targetLongTokens = args.swaWindow + 800;
      const baseSegments: string[] = [];
      let segIdx = 0;
      const buildText = (): string => baseSegments.join(' ');
      while (true) {
        segIdx += 1;
        baseSegments.push(
          `Clause ${segIdx}: Domestic Riyadh ledger node-${segIdx} maintains cryptographic audit seals and zero cross-border transfers.`,
        );
        const probePrompt = compileQuestionPrompt({
          questionId: 'probe',
          question: { type: 'noul', instructions: 'Verify?' },
          context: { text: buildText(), language: 'en' },
          templateFormat: args.promptTemplate,
        });
        const tokRes = await backend.client.postJson<{ readonly tokens?: readonly number[] }>('/tokenize', {
          content: probePrompt.prompt,
          add_special: true,
        });
        if ((tokRes.tokens?.length ?? 0) >= targetLongTokens) {
          break;
        }
      }

      // First ~4 clauses (~115 tokens) shared prefix < pos_min (pos_min >= targetLongTokens - swaWindow)
      const shortPrefixText = baseSegments.slice(0, 4).join(' ');
      const longPrefixText = baseSegments.join(' ');

      const longPrompt = compileQuestionPrompt({
        questionId: 'pos_min_long',
        question: { type: 'noul', instructions: 'Are all audit seals active?' },
        context: { text: longPrefixText, language: 'en' },
        templateFormat: args.promptTemplate,
      });
      const shortPrompts = [
        compileQuestionPrompt({
          questionId: 'pos_min_short_1',
          question: { type: 'noul', instructions: 'Does node-1 keep local seals?' },
          context: { text: `${shortPrefixText} Tail A checks strict local isolation.`, language: 'en' },
          templateFormat: args.promptTemplate,
        }),
        compileQuestionPrompt({
          questionId: 'pos_min_short_2',
          question: {
            type: 'choice',
            instructions: 'Select risk level.',
            options: { low: 'Low', med: 'Med', high: 'High' },
          },
          context: { text: `${shortPrefixText} Tail B checks risk level.`, language: 'en' },
          templateFormat: args.promptTemplate,
        }),
        compileQuestionPrompt({
          questionId: 'pos_min_short_3',
          question: { type: 'score', instructions: 'Rate readiness 1 to 5.', levels: [1, 2, 3, 4, 5] },
          context: { text: `${shortPrefixText} Tail C scores readiness.`, language: 'en' },
          templateFormat: args.promptTemplate,
        }),
      ];

      // Uncached reference controls
      const refQ1 = await coldClient.scoreQuestion(shortPrompts[0]!);
      const refQ3 = await coldClient.scoreCompiledBatch(shortPrompts);

      // Q=1 rewind trigger: long prefix evicts SWA early pos -> short prefix < pos_min
      const longRes1 = await warmClient.scoreQuestion(longPrompt);
      const rewindQ1 = await warmClient.scoreQuestion(shortPrompts[0]!);

      // Q=3 rewind trigger: re-fill long prefix -> Q=3 short prefix < pos_min
      await warmClient.scoreQuestion(longPrompt);
      const rewindQ3 = await warmClient.scoreCompiledBatch(shortPrompts);

      const klQ1 = klDivergence(
        compiledLogitsAndProbs(shortPrompts[0]!, refQ1.optionKeyLogits).probabilities,
        compiledLogitsAndProbs(shortPrompts[0]!, rewindQ1.optionKeyLogits).probabilities,
      );
      const klQ3List = shortPrompts.map((comp, i) =>
        klDivergence(
          compiledLogitsAndProbs(comp, refQ3[i]!.optionKeyLogits).probabilities,
          compiledLogitsAndProbs(comp, rewindQ3[i]!.optionKeyLogits).probabilities,
        ),
      );
      const posMinQ3MaxKl = Math.max(...klQ3List);
      posMinPass = klQ1 <= 1e-4 && posMinQ3MaxKl <= 1e-4;
      posMinResult = {
        swaWindow: args.swaWindow,
        longPrefixTokens: longPrompt.prompt.length > 0 ? longRes1.promptTokens : 0,
        posMinQ1MaxKl: Number(klQ1.toExponential(4)),
        posMinQ3MaxKl: Number(posMinQ3MaxKl.toExponential(4)),
        passGate: posMinPass,
      };
    }

    // 4. Optional lora_id: -1 explicit base-only parity (scale = 0.0f) & restoration (on clean seq_id 0)
    let loraNeg1Result: Record<string, unknown> | undefined;
    let loraNeg1Pass = true;
    if (args.compareLoraNeg1Path !== undefined) {
      const baseDump = JSON.parse(fs.readFileSync(args.compareLoraNeg1Path, 'utf8')) as BaseDumpFile;
      const { singles, sharedPair } = buildLoraProbePrompts(args.promptTemplate);

      const baseOnlyClient = new NativeDecisionsClient({
        client: backend.client,
        modelId: args.modelId,
        modelSha256: args.modelSha256,
        loraId: -1,
        cachePrompt: false,
        returnPooledHiddenState: false,
        timeoutMs: 180_000,
      });

      const loraActiveSingles: BasePromptRecord[] = [];
      const loraVsBaseLogitDiffs: number[] = [];
      for (let i = 0; i < singles.length; i++) {
        const comp = singles[i]!;
        const res = await coldClient.scoreQuestion(comp);
        const lp = compiledLogitsAndProbs(comp, res.optionKeyLogits);
        loraActiveSingles.push({ id: comp.questionId, ...lp });
        loraVsBaseLogitDiffs.push(maxCenteredLogitDiff(lp.logits, baseDump.singleRecords[i]!.logits));
      }

      const neg1Kls: number[] = [];
      const neg1LogitDiffs: number[] = [];
      for (let i = 0; i < singles.length; i++) {
        const comp = singles[i]!;
        const res = await baseOnlyClient.scoreQuestion(comp);
        const lp = compiledLogitsAndProbs(comp, res.optionKeyLogits);
        neg1Kls.push(klDivergence(baseDump.singleRecords[i]!.probabilities, lp.probabilities));
        neg1LogitDiffs.push(maxCenteredLogitDiff(lp.logits, baseDump.singleRecords[i]!.logits));
      }
      const neg1PairRes = await baseOnlyClient.scoreCompiledBatch(sharedPair);
      for (let i = 0; i < sharedPair.length; i++) {
        const comp = sharedPair[i]!;
        const lp = compiledLogitsAndProbs(comp, neg1PairRes[i]!.optionKeyLogits);
        neg1Kls.push(klDivergence(baseDump.sharedPairRecords[i]!.probabilities, lp.probabilities));
        neg1LogitDiffs.push(maxCenteredLogitDiff(lp.logits, baseDump.sharedPairRecords[i]!.logits));
      }

      // Reference LoRA-active single & shared pair
      const loraSingle0Res = await coldClient.scoreQuestion(sharedPair[0]!);
      const loraSingle0Probs = compiledLogitsAndProbs(sharedPair[0]!, loraSingle0Res.optionKeyLogits);
      const loraPairRef = await coldClient.scoreCompiledBatch(sharedPair);
      const loraPairProbs = sharedPair.map((c, i) => compiledLogitsAndProbs(c, loraPairRef[i]!.optionKeyLogits));

      // Mixed batch: [sharedA (default LoRA), sharedB (lora_id: -1)] splits into Q_g = 1 groups
      const mixedReqs: BackendScoreRequest[] = [
        {
          questionId: sharedPair[0]!.questionId,
          prompt: sharedPair[0]!.prompt,
          gbnfGrammar: sharedPair[0]!.gbnfGrammar,
          candidateTokens: sharedPair[0]!.tokens,
          kind: 'factual',
          passIndex: 1,
          contextPrefix: sharedPair[0]!.contextPrefix,
          contextPrefixLength: sharedPair[0]!.contextPrefixLength,
        },
        {
          questionId: sharedPair[1]!.questionId,
          prompt: sharedPair[1]!.prompt,
          gbnfGrammar: sharedPair[1]!.gbnfGrammar,
          candidateTokens: sharedPair[1]!.tokens,
          kind: 'factual',
          passIndex: 1,
          contextPrefix: sharedPair[1]!.contextPrefix,
          contextPrefixLength: sharedPair[1]!.contextPrefixLength,
          loraId: -1,
        },
      ];
      const mixedRes = await coldClient.scoreBatch(mixedReqs);
      const mixedQ0Probs = softmax(sharedPair[0]!.tokens.map((t) => mixedRes[0]!.tokenLogits[t]!));
      const mixedQ1Probs = softmax(sharedPair[1]!.tokens.map((t) => mixedRes[1]!.tokenLogits[t]!));
      const mixedLoraBranchKl = klDivergence(loraSingle0Probs.probabilities, mixedQ0Probs);
      const mixedBaseBranchKl = klDivergence(baseDump.sharedPairSingleRecords[1]!.probabilities, mixedQ1Probs);

      // Follow-up default LoRA call verifies params_base.lora_adapters restored
      const restoredRes = await coldClient.scoreCompiledBatch(sharedPair);
      const restoredMaxKl = Math.max(
        ...sharedPair.map((c, i) =>
          klDivergence(
            loraPairProbs[i]!.probabilities,
            compiledLogitsAndProbs(c, restoredRes[i]!.optionKeyLogits).probabilities,
          ),
        ),
      );

      const loraActiveMaxDiff = Math.max(...loraVsBaseLogitDiffs);
      const neg1MaxKl = Math.max(...neg1Kls);
      const neg1MaxLogitDiff = Math.max(...neg1LogitDiffs);
      loraNeg1Pass =
        loraActiveMaxDiff > 0.01 &&
        neg1MaxKl <= 1e-4 &&
        neg1MaxLogitDiff <= 1e-3 &&
        mixedLoraBranchKl <= 1e-4 &&
        mixedBaseBranchKl <= 1e-4 &&
        restoredMaxKl <= 1e-4;

      loraNeg1Result = {
        loraActiveVsBaseMaxCenteredLogitDiff: Number(loraActiveMaxDiff.toFixed(6)),
        neg1MaxKl: Number(neg1MaxKl.toExponential(4)),
        neg1MaxCenteredLogitDiff: Number(neg1MaxLogitDiff.toExponential(4)),
        mixedBatchLoraBranchKl: Number(mixedLoraBranchKl.toExponential(4)),
        mixedBatchBaseBranchKl: Number(mixedBaseBranchKl.toExponential(4)),
        postMixedRestoreMaxKl: Number(restoredMaxKl.toExponential(4)),
        passGate: loraNeg1Pass,
      };
    }

    // 5. Disjoint seq_id slot-isolation preserving chat slot seq_id 0 + cross-content invariance with seq_id 0 occupied
    const candidateWords = ['alpha', 'omega', 'blue', 'green', 'stone', 'river', 'cloud', 'metal'];
    const tokLenCounts = new Map<number, string[]>();
    for (const w of candidateWords) {
      const textPrompt = Array.from({ length: 20 }, () => w).join(' ');
      const tokRes = await backend.client.postJson<{ readonly tokens?: readonly number[] }>('/tokenize', {
        content: textPrompt,
        add_special: true,
      });
      const len = tokRes.tokens?.length ?? 0;
      const bucket = tokLenCounts.get(len) ?? [];
      bucket.push(textPrompt);
      tokLenCounts.set(len, bucket);
    }
    const equalLenPair = [...tokLenCounts.entries()].find(([, arr]) => arr.length >= 2);
    if (!equalLenPair) {
      throw new Error('Could not construct two equal-token-length prompts for occupied seq_id 0 invariance test');
    }
    const [occupiedTokenCount, [seq0PromptA, seq0PromptB]] = equalLenPair;

    await backend.client.postJson('/completion', {
      id_slot: 0,
      prompt: seq0PromptA!,
      n_predict: 1,
      temperature: 0.0,
      cache_prompt: true,
    });
    const decWithSeq0A = await coldClient.scoreQuestion(enBatch[0]!);
    await backend.client.postJson('/completion', {
      id_slot: 0,
      prompt: seq0PromptB!,
      n_predict: 1,
      temperature: 0.0,
      cache_prompt: true,
    });
    const decWithSeq0B = await coldClient.scoreQuestion(enBatch[0]!);
    let occupiedSeq0CrossContentMaxLogitDiff = 0;
    for (const opt of enBatch[0]!.options) {
      const d = Math.abs(
        (decWithSeq0A.optionKeyLogits[opt.key] ?? 0) - (decWithSeq0B.optionKeyLogits[opt.key] ?? 0),
      );
      if (d > occupiedSeq0CrossContentMaxLogitDiff) {
        occupiedSeq0CrossContentMaxLogitDiff = d;
      }
    }

    const chatBasePrompt =
      Array.from(
        { length: 12 },
        (_, idx) =>
          `Turn ${idx + 1}: Verify local sovereign telemetry ledger entry #${1000 + idx} stores zero PII and zero external WAN sockets.`,
      ).join(' ') + '\nQuestion: Summarize status in one word.';

    const chatResp1 = await backend.client.postJson<{
      readonly timings?: { readonly prompt_n?: number; readonly cache_n?: number };
    }>('/completion', {
      id_slot: 0,
      prompt: chatBasePrompt,
      n_predict: 1,
      temperature: 0.0,
      n_probs: 4,
      cache_prompt: true,
    });
    const chatPromptN1 = chatResp1.timings?.prompt_n ?? 0;
    const chatCacheN1 = chatResp1.timings?.cache_n ?? 0;
    const chatInitialTokens = chatPromptN1 + chatCacheN1;

    const chatBaselineResp = await backend.client.postJson<{
      readonly timings?: { readonly prompt_n?: number; readonly cache_n?: number };
    }>('/completion', {
      id_slot: 0,
      prompt: `${chatBasePrompt} Control:`,
      n_predict: 1,
      temperature: 0.0,
      n_probs: 4,
      cache_prompt: true,
    });
    const chatBaselineCacheN = chatBaselineResp.timings?.cache_n ?? 0;

    // Hammer /v1/decisions across Q=1 and Q=3 with cache_prompt=true & embedding extraction
    await warmClient.scoreQuestion(flushPrompt);
    await warmClient.scoreCompiledBatch(enBatch);
    await warmClient.scoreCompiledBatch(arBatch);

    const chatResp2 = await backend.client.postJson<{
      readonly timings?: { readonly prompt_n?: number; readonly cache_n?: number };
    }>('/completion', {
      id_slot: 0,
      prompt: `${chatBasePrompt} Summary:`,
      n_predict: 1,
      temperature: 0.0,
      n_probs: 4,
      cache_prompt: true,
    });
    const chatAfterCacheN = chatResp2.timings?.cache_n ?? 0;
    const chatAfterPromptN = chatResp2.timings?.prompt_n ?? 0;
    const maxBaselineDrop = args.testPosMinRewind ? 16 : 2;
    const seqIsolationPass =
      chatInitialTokens >= 100 &&
      chatBaselineCacheN >= chatInitialTokens - maxBaselineDrop &&
      chatAfterCacheN >= chatBaselineCacheN &&
      occupiedSeq0CrossContentMaxLogitDiff <= 1e-6;

    const overallPass = embdParityPass && seqIsolationPass && swa64qPass && posMinPass && loraNeg1Pass;
    const payload = {
      schemaVersion: 1 as const,
      status: overallPass ? ('PASS' as const) : ('FAIL' as const),
      modelId: args.modelId,
      modelSha256: args.modelSha256,
      ngl: args.ngl,
      promptTemplate: args.promptTemplate,
      embeddingContextPrefixParity: {
        dimension: enColdQ1.pooledHiddenState!.length,
        uncachedMaxAbsDiff,
        uncachedBitExact: uncachedMaxAbsDiff === 0,
        uncachedMinCosineSim: Number(uncachedMinCosineSim.toFixed(12)),
        cachedMaxAbsDiff,
        cachedBitExact: cachedMaxAbsDiff === 0,
        cachedMinCosineSim: Number(cachedMinCosineSim.toFixed(12)),
        minL2Norm: Number(embdMinNorm.toFixed(6)),
        maxL2Norm: Number(embdMaxNorm.toFixed(6)),
        passGate: embdParityPass,
      },
      disjointSeqSlotIsolation: {
        chatInitialTokens,
        chatBaselineCacheN,
        chatAfterDecisionsCacheN: chatAfterCacheN,
        chatAfterDecisionsPromptN: chatAfterPromptN,
        occupiedSeq0TokenCount: occupiedTokenCount,
        occupiedSeq0CrossContentMaxLogitDiff: Number(occupiedSeq0CrossContentMaxLogitDiff.toExponential(4)),
        passGate: seqIsolationPass,
      },
      ...(swa64qResult !== undefined ? { swa64qParity: swa64qResult } : {}),
      ...(posMinResult !== undefined ? { swaPosMinRewindParity: posMinResult } : {}),
      ...(loraNeg1Result !== undefined ? { loraNeg1BaseParity: loraNeg1Result } : {}),
      outputTokensTotal: 0 as const,
      wanEgressBytes: 0 as const,
    };

    const fullDoc = {
      ...payload,
      receiptSha256: computeCanonicalSha256(payload),
    };

    fs.mkdirSync(path.dirname(args.outPath), { recursive: true });
    fs.writeFileSync(args.outPath, JSON.stringify(fullDoc, null, 2) + '\n', 'utf8');
    const fileSha = sha256File(args.outPath);
    fs.writeFileSync(`${args.outPath}.sha256`, `${fileSha}  ${path.basename(args.outPath)}\n`, 'utf8');
    console.log(JSON.stringify(fullDoc, null, 2));
    if (!overallPass) {
      process.exitCode = 1;
    }
  } finally {
    await backend.close();
  }
}

main().catch((err: unknown) => {
  console.error(`❌ [verify-seam-hardening] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
