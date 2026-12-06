import assert from 'node:assert/strict';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  extractRunnerRowLogits,
  requireLocalPath,
  SYMMETRIC_MAX_STATE_CHARS,
  truncateStateSymmetric,
} from '../../market-eval/local-runners.ts';

describe('Wave 3.1 Market-Eval Harness Fixes', () => {
  it('retains highAssurance pooled distribution logits instead of reverting to r=0 debiasedLogits', () => {
    const mockAnswer = {
      probabilities: { optA: 0.12, optB: 0.88 },
      debiasedLogits: { optA: 2.1, optB: -0.4 }, // unrotated r=0 favored optA!
      highAssurance: { branches: 3, maxPairwiseTvd: 0.35, meanPairwiseTvd: 0.2 },
    };

    const haLogits = extractRunnerRowLogits(mockAnswer, ['optA', 'optB'], true);
    assert.ok(
      haLogits[1]! > haLogits[0]!,
      'highAssurance logits must preserve pooled HA argmax (optB > optA)',
    );
    // Reconstructed softmax matches pooled probabilities
    const e0 = Math.exp(haLogits[0]!);
    const e1 = Math.exp(haLogits[1]!);
    const p1 = e1 / (e0 + e1);
    assert.ok(Math.abs(p1 - 0.88) < 1e-6);

    const rawLogits = extractRunnerRowLogits(
      { probabilities: { optA: 0.12, optB: 0.88 }, debiasedLogits: { optA: 2.1, optB: -0.4 } },
      ['optA', 'optB'],
      false,
    );
    assert.deepEqual(rawLogits, [2.1, -0.4]);
  });

  it('applies symmetric 24,000-char 65%/35% middle truncation deterministically', () => {
    assert.equal(SYMMETRIC_MAX_STATE_CHARS, 24_000);
    const longText = 'A'.repeat(16_000) + 'MIDDLE' + 'Z'.repeat(16_000);
    const res = truncateStateSymmetric(longText);
    assert.equal(res.truncated, true);
    assert.ok(res.text.includes('...[truncated]...'));
    assert.ok(res.text.startsWith('AAAA'));
    assert.ok(res.text.endsWith('ZZZZ'));
    assert.ok(res.text.length <= SYMMETRIC_MAX_STATE_CHARS);

    const shortRes = truncateStateSymmetric('short context');
    assert.equal(shortRes.truncated, false);
    assert.equal(shortRes.text, 'short context');
  });

  it('requires explicit override or J_DECISION_* env vars instead of hardcoded sibling paths', () => {
    const savedBase = process.env.J_DECISION_BASE_MODEL_GGUF;
    const savedBin = process.env.J_DECISION_LLAMA_BIN;
    const saved12b = process.env.J_DECISION_TRUNK_12B_GGUF;
    try {
      delete process.env.J_DECISION_BASE_MODEL_GGUF;
      delete process.env.J_DECISION_LLAMA_BIN;
      delete process.env.J_DECISION_TRUNK_12B_GGUF;

      assert.throws(
        () => requireLocalPath('baseModelGguf'),
        /J_DECISION_BASE_MODEL_GGUF/,
      );
      assert.throws(
        () => requireLocalPath('jAgentLlamaBin'),
        /J_DECISION_LLAMA_BIN/,
      );
      assert.throws(
        () => requireLocalPath('trunk12bGguf'),
        /J_DECISION_TRUNK_12B_GGUF/,
      );

      assert.equal(
        requireLocalPath('baseModelGguf', 'models/custom-base.gguf'),
        path.resolve('models/custom-base.gguf'),
      );
      process.env.J_DECISION_LLAMA_BIN = 'bin/custom-llama-server';
      assert.equal(
        requireLocalPath('jAgentLlamaBin'),
        path.resolve('bin/custom-llama-server'),
      );
    } finally {
      if (savedBase !== undefined) process.env.J_DECISION_BASE_MODEL_GGUF = savedBase;
      else delete process.env.J_DECISION_BASE_MODEL_GGUF;
      if (savedBin !== undefined) process.env.J_DECISION_LLAMA_BIN = savedBin;
      else delete process.env.J_DECISION_LLAMA_BIN;
      if (saved12b !== undefined) process.env.J_DECISION_TRUNK_12B_GGUF = saved12b;
      else delete process.env.J_DECISION_TRUNK_12B_GGUF;
    }
  });
});
