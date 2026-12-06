/**
 * Sealed Dataset Integrity, Quota & Zero-Leak Behavioral Tests (`Rule T`)
 *
 * Verifies the committed `J-Decision-Bench-AR-EN` (`N = 1,200`) splits against
 * `LOCKFILE.sha256`, `sha256sum -c`, `schema.ts`, and `training/schema_validator.py`.
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  BENCHMARK_TOTAL_ITEMS,
  detectDuplicatePrompts,
  detectFiveGramOverlap,
  parseBenchmarkJsonl,
  validateDatasetQuotas,
  type BenchmarkItem,
} from '../schema.ts';
import { verifyDatasetLockfile } from '../seal-lockfile.ts';

const BENCH_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const REPO_ROOT = path.resolve(BENCH_DIR, '..', '..');
const DATASET_DIR = path.join(BENCH_DIR, 'dataset');

function loadSplit(filename: string): BenchmarkItem[] {
  const raw = fs.readFileSync(path.join(DATASET_DIR, filename), 'utf8');
  const parsed = parseBenchmarkJsonl(raw);
  assert.equal(parsed.errors.length, 0, `${filename} schema errors: ${parsed.errors.slice(0, 5).join('; ')}`);
  return parsed.items;
}

describe('J-Decision-Bench-AR-EN Sealed N=1,200 Dataset Integrity', () => {
  it('matches LOCKFILE.sha256 via verifyDatasetLockfile and external sha256sum -c', () => {
    const verifyRes = verifyDatasetLockfile({
      baseDir: BENCH_DIR,
      requireReadOnlyMode: false,
    });
    assert.equal(verifyRes.ok, true, `LOCKFILE verification failed: ${verifyRes.errors.join('; ')}`);
    assert.equal(verifyRes.verifiedFiles, 3);

    execFileSync('sha256sum', ['-c', 'LOCKFILE.sha256'], { cwd: BENCH_DIR, stdio: 'pipe' });
  });

  it('enforces exact N=1,200 EN/AR split quotas, Slice 5 pair invariants, zero duplicates, and zero cross-split 5-gram leaks', () => {
    const cal = loadSplit('cal.jsonl');
    const test = loadSplit('test.jsonl');
    const ood = loadSplit('ood.jsonl');

    assert.equal(cal.length, 300);
    assert.equal(test.length, 700);
    assert.equal(ood.length, 200);

    assert.equal(cal.filter((it) => it.language === 'en').length, 150);
    assert.equal(cal.filter((it) => it.language === 'ar').length, 150);
    assert.equal(test.filter((it) => it.language === 'en').length, 350);
    assert.equal(test.filter((it) => it.language === 'ar').length, 350);
    assert.equal(ood.filter((it) => it.language === 'en').length, 100);
    assert.equal(ood.filter((it) => it.language === 'ar').length, 100);

    const all = [...cal, ...test, ...ood];
    assert.equal(all.length, BENCHMARK_TOTAL_ITEMS);

    const quotaRes = validateDatasetQuotas(all);
    assert.equal(quotaRes.ok, true, `Quota validation failed: ${quotaRes.errors.join('; ')}`);

    const dupRes = detectDuplicatePrompts(all);
    assert.equal(dupRes.ok, true, `Duplicate prompts detected: ${dupRes.duplicates.map((d) => d.ids.join(',')).join('; ')}`);

    const textOf = (it: BenchmarkItem): string => `${it.contextText}\n${it.instructions}`;
    for (const [label, src, dst] of [
      ['cal vs test', cal, test],
      ['cal vs ood', cal, ood],
      ['test vs ood', test, ood],
    ] as const) {
      const overlap = detectFiveGramOverlap(src.map(textOf), dst.map(textOf));
      assert.equal(overlap.hasLeaks, false, `5-gram overlap detected in ${label} (${overlap.leakedEvalIndices.length} items)`);
    }

    const pairs = new Map<string, BenchmarkItem[]>();
    for (const item of all) {
      if (item.slice === 'coherence_complement_pairs' && item.pairId) {
        const list = pairs.get(item.pairId) ?? [];
        list.push(item);
        pairs.set(item.pairId, list);
      }
    }
    assert.equal(pairs.size, 50);

    let enPairs = 0;
    let arPairs = 0;
    for (const [pairId, grp] of pairs.entries()) {
      assert.equal(grp.length, 2, `${pairId} must contain 2 items`);
      const [a, b] = grp as [BenchmarkItem, BenchmarkItem];
      assert.equal(a.language, b.language, `${pairId} language mismatch`);
      assert.equal(a.split, b.split, `${pairId} split mismatch`);
      assert.equal(a.primitive, b.primitive, `${pairId} primitive mismatch`);
      assert.equal(a.contextText, b.contextText, `${pairId} contextText must match`);
      if (a.language === 'en') enPairs += 1;
      else arPairs += 1;

      if (a.primitive === 'noul') {
        assert.deepEqual(new Set([a.pairRole, b.pairRole]), new Set(['primary', 'complement']));
        assert.notEqual(a.expectedAnswer, b.expectedAnswer, `${pairId} complement answers must differ`);
      } else {
        assert.equal(a.primitive, 'choice');
        assert.deepEqual(new Set([a.pairRole, b.pairRole]), new Set(['primary', 'permuted']));
        assert.equal(a.instructions, b.instructions);
        assert.equal(a.expectedAnswer, b.expectedAnswer);
        const keysA = Object.keys(a.options ?? {});
        const keysB = Object.keys(b.options ?? {});
        assert.notEqual(keysA.join(','), keysB.join(','), `${pairId} permuted choice keys must differ in order`);
        assert.deepEqual([...keysA].sort(), [...keysB].sort(), `${pairId} option key sets must match`);
      }
    }
    assert.equal(enPairs, 25);
    assert.equal(arPairs, 25);
  });

  it('passes Python training/schema_validator.py cross-split leak check across cal, test, and ood', () => {
    const pyScript = [
      'from pathlib import Path',
      'import sys',
      `sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'training'))})`,
      'import schema_validator as sv',
      `ds = Path(${JSON.stringify(DATASET_DIR)})`,
      'cal = sv.collect_eval_texts(ds / "cal.jsonl")',
      'test = sv.collect_eval_texts(ds / "test.jsonl")',
      'ood = sv.collect_eval_texts(ds / "ood.jsonl")',
      'assert len(cal) == 300 and len(test) == 700 and len(ood) == 200',
      'for name, a, b in [("cal-test", cal, test), ("cal-ood", cal, ood), ("test-ood", test, ood)]:',
      '    errs = sv.check_train_eval_leakage(a, b)',
      '    assert not errs, f"{name}: {errs[:3]}"',
    ].join('\n');

    execFileSync('python3', ['-c', pyScript], { stdio: 'pipe' });
  });
});
