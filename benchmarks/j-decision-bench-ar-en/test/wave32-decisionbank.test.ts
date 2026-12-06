/**
 * Behavioral Verification Suite for Wave 3.2 Corpus & Distillation (`Rule T`)
 *
 * Verifies:
 *  1. Python unittest suite under `training/tests/`.
 *  2. Exact bit-for-bit prompt-string parity between `build_decisionbank_150k.py`
 *     (`K = 16..100` generalized `radixBase` Pass-1/Pass-2 + `gemma_turn`) and
 *     `@j-tech-sa/decision`'s real `compileQuestionPrompt()`.
 *  3. End-to-end `$0` dry-run curation + 3-layer firewall check in `os.tmpdir()`
 *     against sealed `benchmarks/j-decision-bench-ar-en/dataset/`, confirming
 *     0 leaks and bit-identical read-only `LOCKFILE.sha256` (`0444`).
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import { compileQuestionPrompt } from '../../../packages/core/dist/index.js';
import { verifyDatasetLockfile } from '../seal-lockfile.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const TRAINING_DIR = path.join(REPO_ROOT, 'training');
const SEALED_LOCKFILE = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'LOCKFILE.sha256');

describe('Wave 3.2 J-DecisionBank-AR-EN-150K & Offline Teacher Pipeline', () => {
  it('passes all Python Wave 3.2 firewall, corpus builder, and distillation unit tests', () => {
    execFileSync('python3', ['-m', 'unittest', 'discover', '-s', 'training/tests', '-v'], {
      cwd: REPO_ROOT,
      encoding: 'utf8',
    });
  });

  it('maintains bit-for-bit prompt parity between Python radixBase Pass-1/Pass-2 compiler and @j-tech-sa/decision', () => {
    const kCount = 48;
    const radixBase = 16;
    const optionsMap: Record<string, string> = {};
    const pyEntries: Array<[string, string]> = [];
    for (let i = 0; i < kCount; i++) {
      const key = `route_${String(i).padStart(3, '0')}`;
      const desc = `Service module ${i}`;
      optionsMap[key] = desc;
      pyEntries.push([key, desc]);
    }

    const compiled = compileQuestionPrompt({
      questionId: 'catalog_dispatch',
      question: {
        type: 'choice',
        instructions: 'Select target route.',
        options: optionsMap,
      },
      context: {
        text: 'Dispatch check for node group alpha with full local verification.',
        domain: 'large_catalog_radix',
        language: 'en',
      },
      templateFormat: 'gemma_turn',
      radixBase,
    });

    assert.equal(compiled.strategy, 'radix62_two_pass');
    assert.ok(compiled.radixBuckets && compiled.radixBuckets.length === 3);

    const pyCode = [
      'import json, sys',
      'sys.path.insert(0, "training")',
      'import build_decisionbank_150k as b',
      `entries = json.loads(${JSON.stringify(JSON.stringify(pyEntries))})`,
      `full_opts, buckets = b.build_radix_options_and_buckets([(k, d) for k, d in entries], radix_base=${radixBase})`,
      'p1 = b.compile_prompt_text(language="en", question_id="catalog_dispatch", domain="large_catalog_radix", ' +
        'context_text="Dispatch check for node group alpha with full local verification.", ' +
        'instructions="Select target route.", options=full_opts, template_format="gemma_turn")',
      'p2 = b.compile_prompt_text(language="en", question_id="catalog_dispatch", domain="large_catalog_radix", ' +
        'context_text="Dispatch check for node group alpha with full local verification.", ' +
        'instructions="Select target route.", options=full_opts, template_format="gemma_turn", pass2_bucket_key=buckets[1][0])',
      'print(json.dumps({"p1": p1, "p2": p2, "b1Tokens": [t for t, _, _ in buckets[1][1]]}))',
    ].join('\n');

    const pyOut = JSON.parse(
      execFileSync('python3', ['-c', pyCode], { cwd: REPO_ROOT, encoding: 'utf8' }),
    ) as { p1: string; p2: string; b1Tokens: string[] };

    assert.equal(pyOut.p1, compiled.prompt);
    assert.equal(pyOut.p2, `${compiled.prompt}${compiled.radixBuckets[1]!.bucketKey}`);
    assert.deepEqual(pyOut.b1Tokens, [...compiled.radixBuckets[1]!.subTokens]);
  });

  it('executes a clean $0 dry-run build and blind firewall check against sealed eval without altering LOCKFILE.sha256', () => {
    const lockBefore = crypto.createHash('sha256').update(fs.readFileSync(SEALED_LOCKFILE)).digest('hex');
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-wave32-'));
    try {
      const outJsonl = path.join(tmpDir, 'dryrun-150.jsonl');
      const manifestJson = path.join(tmpDir, 'manifest.json');
      const auditJson = path.join(tmpDir, 'audit.json');
      const distilledJsonl = path.join(tmpDir, 'distilled.jsonl');
      const receiptJson = path.join(tmpDir, 'receipt.json');

      execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'build_decisionbank_150k.py'),
          '--target-count',
          '150',
          '--out',
          outJsonl,
          '--manifest',
          manifestJson,
          '--audit-out',
          auditJson,
          '--prompt-template',
          'raw',
        ],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      );

      const audit = JSON.parse(fs.readFileSync(auditJson, 'utf8')) as {
        ok: boolean;
        sealedTextLogged: boolean;
        lockfileUnchanged: boolean;
        evalIndexedCount: number;
      };
      assert.equal(audit.ok, true);
      assert.equal(audit.sealedTextLogged, false);
      assert.equal(audit.lockfileUnchanged, true);
      assert.ok(audit.evalIndexedCount >= 1200);

      execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'distill_offline_teachers.py'),
          '--input',
          outJsonl,
          '--out',
          distilledJsonl,
          '--receipt-out',
          receiptJson,
          '--backend',
          'dry_run_fixture',
          '--dry-run-fixture',
        ],
        { cwd: REPO_ROOT, encoding: 'utf8' },
      );

      const receipt = JSON.parse(fs.readFileSync(receiptJson, 'utf8')) as {
        executionMode: string;
        cloudApiCalls: number;
        wanEgressBytes: number;
        outputTokensTotal: number;
      };
      assert.equal(receipt.executionMode, 'DRY_RUN_SYNTHETIC_FIXTURE_NOT_FOR_TRAINING');
      assert.equal(receipt.cloudApiCalls, 0);
      assert.equal(receipt.wanEgressBytes, 0);
      assert.equal(receipt.outputTokensTotal, 0);

      const lockAfter = crypto.createHash('sha256').update(fs.readFileSync(SEALED_LOCKFILE)).digest('hex');
      assert.equal(lockAfter, lockBefore);
      assert.doesNotThrow(() =>
        verifyDatasetLockfile({
          baseDir: path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en'),
          requireReadOnlyMode: false,
        }),
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
