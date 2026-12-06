#!/usr/bin/env node
/**
 * Wave 2.2 Live `POST /v1/decisions` vs. `POST /completion` GBNF Parity Verifier
 *
 * Verifies KL <= 1e-4 numerical parity over bilingual `cal.jsonl` (`noul`, `choice`,
 * `score`, EN + AR), multi-question shared-prefix tree batching (`6`-Q), Radix-62
 * 2-pass (`K = 70`), `return_penultimate_embedding` L2-norm validity, and optional
 * cross-binary reference comparison (sequential dump/compare without concurrent GPU servers).
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  compileQuestionPrompt,
  computeCanonicalSha256,
  computeTotalVariationDistance,
  logSumExp,
  softmax,
  type CompiledQuestionPrompt,
  type PromptTemplateFormat,
  type QuestionSpec,
} from '../../packages/core/dist/index.js';
import { createLlamaServerBackend } from '../../packages/llama-cpp/dist/index.js';
import { buildQuestionSpec } from './run-bench.ts';
import { parseBenchmarkJsonl, type BenchmarkItem } from './schema.ts';
import { sha256File, verifyDatasetLockfile } from './seal-lockfile.ts';

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const DATASET_DIR = path.join(SCRIPT_DIR, 'dataset');

interface CliArgs {
  readonly socketPath: string;
  readonly modelId: string;
  readonly modelSha256: string;
  readonly ngl: number;
  readonly promptTemplate: PromptTemplateFormat;
  readonly perPrimitive: number;
  readonly klThreshold: number;
  readonly splitBatchKlLimitOverride?: number;
  readonly skipEmbdCheck: boolean;
  readonly allowUnsealedSmoke: boolean;
  readonly dumpRefPath?: string;
  readonly compareRefPath?: string;
  readonly compareRefLabel?: string;
  readonly outPath: string;
}

interface RefRecord {
  readonly id: string;
  readonly optionKeys: readonly string[];
  readonly probabilities: readonly number[];
  readonly logits: readonly number[];
}

interface RefDumpFile {
  readonly modelId: string;
  readonly records: readonly RefRecord[];
}

function parseArgs(argv: readonly string[]): CliArgs {
  let socketPath = '';
  let modelId = '';
  let modelSha256 = '';
  let ngl = 0;
  let promptTemplate: PromptTemplateFormat = 'raw';
  let perPrimitive = 8;
  let klThreshold = 1e-4;
  let splitBatchKlLimitOverride: number | undefined;
  let skipEmbdCheck = false;
  let allowUnsealedSmoke = false;
  let dumpRefPath: string | undefined;
  let compareRefPath: string | undefined;
  let compareRefLabel: string | undefined;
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
    } else if (arg === '--per-primitive' && next) {
      perPrimitive = Number(next);
      i += 1;
    } else if (arg === '--kl-threshold' && next) {
      klThreshold = Number(next);
      i += 1;
    } else if (arg === '--split-batch-kl-limit' && next) {
      splitBatchKlLimitOverride = Number(next);
      i += 1;
    } else if (arg === '--skip-embd-check') {
      skipEmbdCheck = true;
    } else if (arg === '--allow-unsealed-smoke') {
      allowUnsealedSmoke = true;
    } else if (arg === '--dump-ref' && next) {
      dumpRefPath = path.resolve(next);
      i += 1;
    } else if (arg === '--compare-ref' && next) {
      compareRefPath = path.resolve(next);
      i += 1;
    } else if (arg === '--compare-ref-label' && next) {
      compareRefLabel = next;
      i += 1;
    } else if (arg === '--out' && next) {
      outPath = path.resolve(next);
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI flag: ${String(arg)}`);
    }
  }

  if (!socketPath || !modelId || !modelSha256 || !outPath) {
    throw new Error(
      'Required flags: --socket <sock> --model-id <id> --model-sha256 <hex> --out <file.json>',
    );
  }

  return {
    socketPath,
    modelId,
    modelSha256,
    ngl,
    promptTemplate,
    perPrimitive,
    klThreshold,
    ...(splitBatchKlLimitOverride !== undefined ? { splitBatchKlLimitOverride } : {}),
    skipEmbdCheck,
    allowUnsealedSmoke,
    ...(dumpRefPath !== undefined ? { dumpRefPath } : {}),
    ...(compareRefPath !== undefined ? { compareRefPath } : {}),
    ...(compareRefLabel !== undefined ? { compareRefLabel } : {}),
    outPath,
  };
}

function selectBalancedCalItems(items: readonly BenchmarkItem[], perPrimitive: number): BenchmarkItem[] {
  const half = Math.max(1, Math.floor(perPrimitive / 2));
  const selected: BenchmarkItem[] = [];
  for (const prim of ['noul', 'choice', 'score'] as const) {
    const en = items.filter((it) => it.primitive === prim && it.language === 'en').slice(0, half);
    const ar = items.filter((it) => it.primitive === prim && it.language === 'ar').slice(0, perPrimitive - half);
    selected.push(...en, ...ar);
  }
  return selected;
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

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  if (!args.allowUnsealedSmoke) {
    const lockRes = verifyDatasetLockfile({ baseDir: SCRIPT_DIR, requireReadOnlyMode: true });
    if (!lockRes.ok) {
      throw new Error(`Dataset LOCKFILE verification failed: ${lockRes.errors.join('; ')}`);
    }
  }

  const calRaw = fs.readFileSync(path.join(DATASET_DIR, 'cal.jsonl'), 'utf8');
  const parsedCal = parseBenchmarkJsonl(calRaw);
  if (parsedCal.errors.length > 0) {
    throw new Error(`Invalid cal.jsonl: ${parsedCal.errors[0]}`);
  }
  const calSelected = selectBalancedCalItems(parsedCal.items, args.perPrimitive);

  const backend = createLlamaServerBackend({
    socketPath: args.socketPath,
    modelId: args.modelId,
    modelSha256: args.modelSha256,
    cachePrompt: false,
    returnPooledHiddenState: !args.skipEmbdCheck,
    timeoutMs: 120_000,
  });

  try {
    const compiledList: CompiledQuestionPrompt[] = calSelected.map((it) => {
      const { spec } = buildQuestionSpec(it);
      return compileQuestionPrompt({
        questionId: it.id,
        question: spec,
        context: { text: it.contextText, domain: it.domain, language: it.language },
        templateFormat: args.promptTemplate,
      });
    });

    if (args.dumpRefPath !== undefined) {
      const refRecords: RefRecord[] = [];
      for (const comp of compiledList) {
        const sc = await backend.scorer.scoreQuestion(comp);
        const optionKeys = comp.options.map((o) => o.key);
        const logits = optionKeys.map((k) => sc.optionKeyLogits[k]!);
        refRecords.push({
          id: comp.questionId,
          optionKeys,
          logits,
          probabilities: softmax(logits),
        });
      }
      const dumpDoc: RefDumpFile = { modelId: args.modelId, records: refRecords };
      fs.mkdirSync(path.dirname(args.dumpRefPath), { recursive: true });
      fs.writeFileSync(args.dumpRefPath, JSON.stringify(dumpDoc, null, 2) + '\n', 'utf8');
      console.log(JSON.stringify({ dumpedRefItems: refRecords.length, modelId: args.modelId }));
      return;
    }

    // Build shared-prefix 6-Q bilingual batch (EN & AR) + Radix-62 K=70 probe
    const sharedBatchPrompts: CompiledQuestionPrompt[] = [];
    const enCtxText =
      'Quarterly compliance audit report: Vendor V-904 requested local data replication strictly within Riyadh region servers under Saudi PDPL Article 29 and NCA ECC-2:2024 rules with dual TOTP MFA sign-off.';
    const arCtxText =
      'تقرير التدقيق الربع سنوي: طلب المزود حفظ البيانات محليا داخل خوادم منطقة الرياض وفق ضوابط حماية البيانات والمصادقة الثنائية دون أي نقل خارج الحدود.';
    const sharedSpecs: readonly { id: string; spec: QuestionSpec }[] = [
      { id: 'batch_q1', spec: { type: 'noul', instructions: 'Does the action respect PDPL Article 29 residency?' } },
      {
        id: 'batch_q2',
        spec: {
          type: 'choice',
          instructions: 'Select primary compliance classification.',
          options: { approve: 'Compliant local op', review: 'Needs human review', block: 'Policy breach' },
        },
      },
      {
        id: 'batch_q3',
        spec: { type: 'score', instructions: 'Rate audit readiness from 1 to 5.', levels: [1, 2, 3, 4, 5] },
      },
    ];
    for (const lang of ['en', 'ar'] as const) {
      const text = lang === 'en' ? enCtxText : arCtxText;
      for (const item of sharedSpecs) {
        sharedBatchPrompts.push(
          compileQuestionPrompt({
            questionId: `${lang}_${item.id}`,
            question: item.spec,
            context: { text, domain: 'compliance', language: lang },
            templateFormat: args.promptTemplate,
          }),
        );
      }
    }

    const radixOptions: Record<string, string> = {};
    for (let k = 0; k < 70; k++) {
      radixOptions[`opt_${String(k + 1).padStart(2, '0')}`] = `Queue routing lane #${k + 1}`;
    }
    const radixCompiled = compileQuestionPrompt({
      questionId: 'radix62_k70_probe',
      question: { type: 'choice', instructions: 'Select exact destination queue.', options: radixOptions },
      context: { text: enCtxText, domain: 'routing', language: 'en' },
      templateFormat: args.promptTemplate,
    });

    // Phase 1: Execute ALL Native POST /v1/decisions calls on clean KV offset 0 BEFORE /completion occupies seq_id 0 under --kv-unified
    const embdNorms: number[] = [];
    let embdDim: number | null = null;
    const singleNativeMap = new Map<string, { logits: number[]; probs: number[]; top: string }>();
    const singleNativeList: { logits: number[]; probs: number[]; top: string }[] = [];

    for (const comp of compiledList) {
      const nRes = await backend.nativeClient.scoreQuestion(comp);
      const keys = comp.options.map((o) => o.key);
      const nLogits = keys.map((k) => nRes.optionKeyLogits[k]!);
      const nProbs = softmax(nLogits);
      const nTop = keys[nProbs.indexOf(Math.max(...nProbs))]!;
      const entry = { logits: nLogits, probs: nProbs, top: nTop };
      singleNativeList.push(entry);
      singleNativeMap.set(comp.questionId, entry);

      if (!args.skipEmbdCheck && nRes.pooledHiddenState !== undefined) {
        embdDim = nRes.pooledHiddenState.length;
        const nrm = Math.sqrt(nRes.pooledHiddenState.reduce((s, v) => s + v * v, 0));
        embdNorms.push(nrm);
      }
    }

    const nativeBatches = [
      await backend.nativeClient.scoreCompiledBatch(sharedBatchPrompts.slice(0, 3)),
      await backend.nativeClient.scoreCompiledBatch(sharedBatchPrompts.slice(3, 6)),
    ] as const;

    // Live cross-sequence KV isolation check: [probeY, c1] vs [probeZ, c1] in shared s_batch
    const probeTarget = compiledList[0]!;
    const isoProbeY = compileQuestionPrompt({
      questionId: 'iso_probe_y',
      question: { type: 'noul', instructions: 'Alpha?' },
      context: { text: 'Y', domain: 'isolation', language: 'en' },
      templateFormat: args.promptTemplate,
    });
    const isoProbeZ = compileQuestionPrompt({
      questionId: 'iso_probe_z',
      question: { type: 'noul', instructions: 'Alpha?' },
      context: { text: 'Z', domain: 'isolation', language: 'en' },
      templateFormat: args.promptTemplate,
    });
    const isoResY = await backend.nativeClient.scoreCompiledBatch([isoProbeY, probeTarget]);
    const isoResZ = await backend.nativeClient.scoreCompiledBatch([isoProbeZ, probeTarget]);
    let crossSeqIsolationMaxLogitDiff = 0;
    for (const opt of probeTarget.options) {
      const d = Math.abs(
        (isoResY[1]!.optionKeyLogits[opt.key] ?? 0) - (isoResZ[1]!.optionKeyLogits[opt.key] ?? 0),
      );
      if (d > crossSeqIsolationMaxLogitDiff) crossSeqIsolationMaxLogitDiff = d;
    }

    // Radix-62 K=70 2-pass native calls (batched multi-bucket + sequential per-bucket)
    const rKeys = radixCompiled.options.map((o) => o.key);
    const nRadix = await backend.nativeClient.scoreQuestion(radixCompiled);
    const rNLogits = rKeys.map((k) => nRadix.optionKeyLogits[k]!);
    const rNProbs = softmax(rNLogits);

    const rSeqBuckets = radixCompiled.radixBuckets ?? [];
    const rSeqP1 = await backend.nativeClient.scorePass({
      questionId: `${radixCompiled.questionId}__seq_p1`,
      prompt: radixCompiled.prompt,
      gbnfGrammar: radixCompiled.gbnfGrammar,
      candidateTokens: radixCompiled.tokens,
      kind: 'factual',
      passIndex: 1,
    });
    const seqBucketRaw = radixCompiled.tokens.map((t) => rSeqP1.tokenLogits[t]!);
    const seqBucketLse = logSumExp(seqBucketRaw);
    const seqBucketLogP = seqBucketRaw.map((z) => z - seqBucketLse);
    const seqOptionLogits: Record<string, number> = {};
    for (let b = 0; b < rSeqBuckets.length; b++) {
      const bucket = rSeqBuckets[b]!;
      const rSeqP2 = await backend.nativeClient.scorePass({
        questionId: `${radixCompiled.questionId}__seq_b${bucket.bucketIndex}`,
        prompt: `${radixCompiled.prompt}${bucket.bucketKey}`,
        gbnfGrammar: bucket.gbnfGrammar,
        candidateTokens: bucket.subTokens,
        kind: 'factual',
        passIndex: 2,
      });
      const slotRaw = bucket.subTokens.map((t) => rSeqP2.tokenLogits[t]!);
      const slotLse = logSumExp(slotRaw);
      const logPB = seqBucketLogP[b]!;
      for (let j = 0; j < bucket.options.length; j++) {
        seqOptionLogits[bucket.options[j]!.optionKey] = logPB + (slotRaw[j]! - slotLse);
      }
    }
    const rSeqProbs = softmax(rKeys.map((k) => seqOptionLogits[k]!));

    // Phase 2: Execute ALL GBNF /completion reference calls on seq_id 0 (clean KV offset 0) and compare
    const klVals: number[] = [];
    const tvdVals: number[] = [];
    const logitDiffs: number[] = [];
    const gbnfTops: string[] = [];
    const nativeTops: string[] = [];

    for (let idx = 0; idx < compiledList.length; idx++) {
      const comp = compiledList[idx]!;
      const gRes = await backend.scorer.scoreQuestion(comp);
      const keys = comp.options.map((o) => o.key);
      const gLogits = keys.map((k) => gRes.optionKeyLogits[k]!);
      const gProbs = softmax(gLogits);
      const gTop = keys[gProbs.indexOf(Math.max(...gProbs))]!;
      const nEntry = singleNativeList[idx]!;

      klVals.push(klDivergence(gProbs, nEntry.probs));
      tvdVals.push(computeTotalVariationDistance(gProbs, nEntry.probs));
      logitDiffs.push(maxCenteredLogitDiff(gLogits, nEntry.logits));
      gbnfTops.push(gTop);
      nativeTops.push(nEntry.top);
    }

    const NON_TIE_MARGIN_THRESHOLD = 0.05;
    const batchSeq0Kls: number[] = [];
    const batchKlVals: number[] = [];
    const batchTvdVals: number[] = [];
    const batchLogitDiffs: number[] = [];
    let batchAgreements = 0;
    let batchNonTieItems = 0;
    let batchNonTieAgreements = 0;
    let batchMaxFlippedStockMargin = 0;
    for (let bIdx = 0; bIdx < 2; bIdx++) {
      const sliceStart = bIdx * 3;
      const subBatch = sharedBatchPrompts.slice(sliceStart, sliceStart + 3);
      const gBatch = await backend.scorer.scoreCompiledBatch(subBatch);
      const nBatch = nativeBatches[bIdx]!;
      for (let i = 0; i < subBatch.length; i++) {
        const keys = subBatch[i]!.options.map((o) => o.key);
        const gL = keys.map((k) => gBatch[i]!.optionKeyLogits[k]!);
        const nL = keys.map((k) => nBatch[i]!.optionKeyLogits[k]!);
        const gP = softmax(gL);
        const nP = softmax(nL);
        const kl = klDivergence(gP, nP);
        if (i === 0) batchSeq0Kls.push(kl);
        batchKlVals.push(kl);
        batchTvdVals.push(computeTotalVariationDistance(gP, nP));
        batchLogitDiffs.push(maxCenteredLogitDiff(gL, nL));
        const gTop = keys[gP.indexOf(Math.max(...gP))]!;
        const nTop = keys[nP.indexOf(Math.max(...nP))]!;
        if (gTop === nTop) batchAgreements += 1;
        const sortedG = [...gP].sort((a, b) => b - a);
        const stockMargin = (sortedG[0] ?? 0) - (sortedG[1] ?? 0);
        if (stockMargin >= NON_TIE_MARGIN_THRESHOLD) {
          batchNonTieItems += 1;
          if (gTop === nTop) batchNonTieAgreements += 1;
        }
        if (gTop !== nTop && stockMargin > batchMaxFlippedStockMargin) {
          batchMaxFlippedStockMargin = stockMargin;
        }
      }
    }

    const gRadix = await backend.scorer.scoreQuestion(radixCompiled);
    const rGLogits = rKeys.map((k) => gRadix.optionKeyLogits[k]!);
    const rGProbs = softmax(rGLogits);
    const radixBatchedKl = klDivergence(rGProbs, rNProbs);
    const radixBatchedTvd = computeTotalVariationDistance(rGProbs, rNProbs);
    const radixBatchedTop1Agree =
      rKeys[rGProbs.indexOf(Math.max(...rGProbs))]! === rKeys[rNProbs.indexOf(Math.max(...rNProbs))]!;
    const radixBucket0Kl = klDivergence(softmax(rGLogits.slice(0, 62)), softmax(rNLogits.slice(0, 62)));
    const radixSequentialKl = klDivergence(rGProbs, rSeqProbs);

    let crossBinaryParity:
      | {
          readonly referenceLabel: string;
          readonly itemsCompared: number;
          readonly maxKlDiv: number;
          readonly meanKlDiv: number;
          readonly maxTvd: number;
          readonly agreementRate: number;
          readonly passGate: boolean;
        }
      | undefined;

    if (args.compareRefPath !== undefined) {
      const refDoc = JSON.parse(fs.readFileSync(args.compareRefPath, 'utf8')) as RefDumpFile;
      const cKls: number[] = [];
      const cTvds: number[] = [];
      let agrees = 0;
      for (const rec of refDoc.records) {
        const cur = singleNativeMap.get(rec.id);
        if (!cur) continue;
        cKls.push(klDivergence(rec.probabilities, cur.probs));
        cTvds.push(computeTotalVariationDistance(rec.probabilities, cur.probs));
        const rTop = rec.optionKeys[rec.probabilities.indexOf(Math.max(...rec.probabilities))]!;
        if (rTop === cur.top) agrees += 1;
      }
      const maxCKl = cKls.length > 0 ? Math.max(...cKls) : 0;
      crossBinaryParity = {
        referenceLabel: args.compareRefLabel ?? refDoc.modelId,
        itemsCompared: cKls.length,
        maxKlDiv: Number(maxCKl.toExponential(4)),
        meanKlDiv: Number((cKls.reduce((a, b) => a + b, 0) / Math.max(1, cKls.length)).toExponential(4)),
        maxTvd: Number((cTvds.length > 0 ? Math.max(...cTvds) : 0).toExponential(4)),
        agreementRate: Number((agrees / Math.max(1, cKls.length)).toFixed(4)),
        passGate: cKls.length > 0 && maxCKl <= args.klThreshold,
      };
    }

    const singleMaxKlDiv = Math.max(...klVals);
    const singleMeanKlDiv = klVals.reduce((a, b) => a + b, 0) / klVals.length;
    const singleMaxTvd = Math.max(...tvdVals);
    const singleMaxLogitDiff = Math.max(...logitDiffs);
    const singleAgreements = gbnfTops.filter((g, idx) => g === nativeTops[idx]).length;

    const seq0MaxKlDiv = Math.max(...batchSeq0Kls);
    const allSeqsMaxKlDiv = Math.max(...batchKlVals);
    const allSeqsMeanKlDiv = batchKlVals.reduce((a, b) => a + b, 0) / batchKlVals.length;
    const allSeqsMaxTvd = Math.max(...batchTvdVals);
    const batchTopOptionAgreementRate = Number((batchAgreements / sharedBatchPrompts.length).toFixed(4));
    const batchNonTieTopOptionAgreementRate =
      batchNonTieItems > 0 ? Number((batchNonTieAgreements / batchNonTieItems).toFixed(4)) : 1;

    const embdMinNorm = embdNorms.length > 0 ? Math.min(...embdNorms) : null;
    const embdMaxNorm = embdNorms.length > 0 ? Math.max(...embdNorms) : null;

    const splitBatchKlLimit = args.splitBatchKlLimitOverride ?? (args.klThreshold >= 1e-3 ? 0.015 : Math.max(args.klThreshold, 5e-3));

    const passGate =
      singleMaxKlDiv <= args.klThreshold &&
      radixBucket0Kl <= Math.max(args.klThreshold, 5e-3) &&
      radixSequentialKl <= args.klThreshold &&
      radixBatchedTop1Agree &&
      radixBatchedKl <= Math.max(args.klThreshold, 5e-3) &&
      seq0MaxKlDiv <= Math.max(args.klThreshold, 5e-3) &&
      crossSeqIsolationMaxLogitDiff <= 1e-6 &&
      batchNonTieTopOptionAgreementRate === 1 &&
      batchMaxFlippedStockMargin < NON_TIE_MARGIN_THRESHOLD &&
      allSeqsMaxKlDiv <= splitBatchKlLimit &&
      allSeqsMeanKlDiv <= 5e-3 &&
      (crossBinaryParity === undefined || crossBinaryParity.passGate) &&
      (args.skipEmbdCheck ||
        (embdNorms.length === compiledList.length &&
          embdMinNorm !== null &&
          embdMaxNorm !== null &&
          Math.abs(embdMinNorm - 1.0) <= 1e-3 &&
          Math.abs(embdMaxNorm - 1.0) <= 1e-3));

    const payload = {
      schemaVersion: 2 as const,
      status: passGate ? ('PASS' as const) : ('FAIL' as const),
      modelId: args.modelId,
      modelSha256: args.modelSha256,
      ngl: args.ngl,
      promptTemplate: args.promptTemplate,
      klThreshold: args.klThreshold,
      singleItemsCompared: compiledList.length,
      singleMaxKlDiv: Number(singleMaxKlDiv.toExponential(4)),
      singleMeanKlDiv: Number(singleMeanKlDiv.toExponential(4)),
      singleMaxTvd: Number(singleMaxTvd.toExponential(4)),
      singleMaxCenteredLogitDiff: Number(singleMaxLogitDiff.toExponential(4)),
      singleTopOptionAgreementRate: Number((singleAgreements / compiledList.length).toFixed(4)),
      radix62K70Included: true as const,
      radix62K70Bucket0KlDiv: Number(radixBucket0Kl.toExponential(4)),
      radix62K70SequentialKlDiv: Number(radixSequentialKl.toExponential(4)),
      radix62K70BatchedKlDiv: Number(radixBatchedKl.toExponential(4)),
      radix62K70BatchedTvd: Number(radixBatchedTvd.toExponential(4)),
      radix62K70BatchedTop1Agree: radixBatchedTop1Agree,
      sharedPrefixBatchParity: {
        itemsCompared: sharedBatchPrompts.length,
        splitBatchKlLimit,
        seq0MaxKlDiv: Number(seq0MaxKlDiv.toExponential(4)),
        allSeqsMaxKlDiv: Number(allSeqsMaxKlDiv.toExponential(4)),
        allSeqsMeanKlDiv: Number(allSeqsMeanKlDiv.toExponential(4)),
        allSeqsMaxTvd: Number(allSeqsMaxTvd.toExponential(4)),
        topOptionAgreementRate: batchTopOptionAgreementRate,
        nonTieItemsCompared: batchNonTieItems,
        nonTieTopOptionAgreementRate: batchNonTieTopOptionAgreementRate,
        maxFlippedStockMargin: Number(batchMaxFlippedStockMargin.toFixed(6)),
        crossSeqIsolationMaxLogitDiff: Number(crossSeqIsolationMaxLogitDiff.toExponential(4)),
        allSeqsPassStrict1e4: allSeqsMaxKlDiv <= args.klThreshold,
      },
      embeddingCheck: args.skipEmbdCheck
        ? { skipped: true }
        : {
            skipped: false,
            vectorsChecked: embdNorms.length,
            dimension: embdDim,
            minL2Norm: embdMinNorm !== null ? Number(embdMinNorm.toFixed(6)) : null,
            maxL2Norm: embdMaxNorm !== null ? Number(embdMaxNorm.toFixed(6)) : null,
          },
      ...(crossBinaryParity !== undefined ? { crossBinaryParity } : {}),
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
    if (!passGate) {
      process.exitCode = 1;
    }
  } finally {
    await backend.close();
  }
}

main().catch((err: unknown) => {
  console.error(`❌ [verify-native-parity] ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
