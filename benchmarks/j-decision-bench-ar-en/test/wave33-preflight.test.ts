/**
 * Behavioral Verification Suite for Wave 3.3 $0 Pre-Flight & F16 GGUF Provenance (`Rule T`)
 *
 * Verifies:
 *  1. `verify_lora_parity.py --verify-synthetic-preflight` (E4B 42/42 + 12B 48/48 F16 k_eq_v parity)
 *  2. F16 GGUF v3 LoRA files emitted by `gguf_lora_io.py` pass `@j-tech-sa/decision`'s
 *     `inspectGgufHeaderFile` and `verifyModelFileProvenance` (Gate J + non-PRC).
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { inspectGgufHeaderFile, verifyModelFileProvenance } from '../../../packages/core/dist/index.js';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const TRAINING_DIR = path.join(REPO_ROOT, 'training');

describe('Wave 3.3 $0 Pre-Flight: F16 GGUF LoRA, Shared-KV Lifting, & 42/42 + 48/48 k_eq_v Parity', () => {
  it('passes verify_lora_parity.py --verify-synthetic-preflight on CPU', () => {
    const raw = execFileSync(
      'python3',
      [path.join(TRAINING_DIR, 'verify_lora_parity.py'), '--verify-synthetic-preflight'],
      {
        cwd: REPO_ROOT,
        env: { ...process.env, CUDA_VISIBLE_DEVICES: '' },
        encoding: 'utf8',
      },
    );
    const report = JSON.parse(raw) as {
      status: string;
      preflightVariants: Array<{
        variant: string;
        status: string;
        dtype: string;
        targetModules: number;
        tensorCount: number;
        maxKl: number;
      }>;
    };
    assert.equal(report.status, 'PARITY_PASS');
    assert.equal(report.preflightVariants.length, 2);
    const byVar = new Map(report.preflightVariants.map((v) => [v.variant, v]));
    const e4b = byVar.get('e4b_42_42')!;
    const b12 = byVar.get('12b_48_48')!;
    assert.equal(e4b.status, 'PARITY_PASS');
    assert.equal(e4b.dtype, 'f16');
    assert.equal(e4b.targetModules, 254);
    assert.equal(e4b.tensorCount, 508);
    assert.ok(e4b.maxKl <= 1e-4);
    assert.equal(b12.status, 'PARITY_PASS');
    assert.equal(b12.dtype, 'f16');
    assert.equal(b12.targetModules, 328);
    assert.equal(b12.tensorCount, 656);
    assert.ok(b12.maxKl <= 1e-4);
  });

  it('verifies F16 GGUF v3 LoRA files pass inspectGgufHeaderFile & verifyModelFileProvenance', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-f16-lora-'));
    try {
      const f16Path = path.join(tmpDir, 'e4b-full-f16.gguf');
      const raw = execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'gguf_lora_io.py'),
          '--write-synthetic',
          f16Path,
          '--architecture',
          'gemma4',
          '--base-model-name',
          'google/gemma-4-E4B-it',
          '--model-name',
          'J-Decision-4B F16 PreFlight',
          '--num-layers',
          '42',
          '--top-k',
          '42',
          '--hidden-size',
          '16',
          '--q-dim',
          '16',
          '--kv-dim',
          '8',
          '--intermediate-size',
          '32',
          '--rank',
          '2',
          '--dtype',
          'f16',
          '--shared-kv-layers',
          '18',
          '--k-eq-v-stride',
          '6',
        ],
        {
          cwd: REPO_ROOT,
          env: { ...process.env, CUDA_VISIBLE_DEVICES: '' },
          encoding: 'utf8',
        },
      );
      const summary = JSON.parse(raw) as { tensorDtype: string; tensorCount: number };
      assert.equal(summary.tensorDtype, 'f16');
      assert.equal(summary.tensorCount, 508);

      const header = await inspectGgufHeaderFile(f16Path);
      assert.equal(header.valid, true);
      assert.equal(header.tensorCount, 508);
      assert.equal(header.metadata['j_decision.lora.top_k'], 42);
      assert.equal(header.metadata['general.license'], 'apache-2.0');

      const report = await verifyModelFileProvenance(f16Path);
      assert.equal(report.trusted, true);
      assert.equal(report.gateJAllowlisted, true);
      assert.equal(report.prcFlagged, false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
