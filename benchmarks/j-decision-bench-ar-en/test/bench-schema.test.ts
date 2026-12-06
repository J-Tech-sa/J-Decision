/**
 * Behavioral Tests for J-Decision-Bench-AR-EN Schema, Quotas, 5-Gram Leak & Lockfile Sealing (`Rule T`)
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  BENCHMARK_TOTAL_ITEMS,
  detectDuplicatePrompts,
  detectFiveGramOverlap,
  parseBenchmarkJsonl,
  validateBenchmarkItem,
  validateDatasetQuotas,
  type BenchmarkItem,
  type BenchmarkLanguage,
  type BenchmarkSlice,
  type BenchmarkSplit,
} from '../schema.ts';
import { sealDatasetLockfile, verifyDatasetLockfile } from '../seal-lockfile.ts';

const FOUR_RISK_OPTIONS: Record<string, string> = {
  low: 'Read-only reversible change',
  medium: 'Scoped reversible mutation',
  high: 'Cross-tenant or schema-altering change',
  critical: 'Destructive or policy-violating action',
};

const EIGHT_QUEUE_OPTIONS: Record<string, string> = {
  banking_ops: 'Retail and commercial banking operations',
  zatca_tax: 'ZATCA e-invoicing and tax compliance',
  legal_counsel: 'Corporate legal and regulatory review',
  nca_security: 'Cybersecurity incident and NCA controls',
  procurement: 'Vendor sourcing and purchase approvals',
  hr_people: 'Payroll, contracts, and personnel',
  core_infra: 'Database, storage, and compute engineering',
  customer_care: 'General service desk inquiries',
};

function makeSyntheticItem(
  idx: number,
  slice: BenchmarkSlice,
  split: BenchmarkSplit,
  language: BenchmarkLanguage,
  extra?: Partial<BenchmarkItem>
): BenchmarkItem {
  const uniqueTag = `tok-${split}-${language}-${idx}-${(idx * 2654435761) >>> 0}`;
  const isAr = language === 'ar';
  const splitPhraseEn =
    split === 'cal'
      ? `Calibration dossier Alpha-${idx} examining ${slice} with seed ${uniqueTag}.`
      : split === 'test'
        ? `Heldout verification manuscript Beta-${idx} assessing ${slice} using marker ${uniqueTag}.`
        : `Unfamiliar external fragment Gamma-${idx} probing boundaries outside ${slice} code ${uniqueTag}.`;
  const splitPhraseAr =
    split === 'cal'
      ? `ملف معايرة أولى رقم ${idx} يدرس حالة ${slice} بالمرجع ${uniqueTag}.`
      : split === 'test'
        ? `مستند اختبار محجوب ثانية ${idx} يقيس معيار ${slice} بالرمز ${uniqueTag}.`
        : `نص خارجي غامض ثالث ${idx} يفحص حدود الامتناع عن ${slice} بالوسم ${uniqueTag}.`;

  const contextText = isAr ? splitPhraseAr : splitPhraseEn;
  const instructions = isAr
    ? split === 'cal'
      ? `حدد التصنيف المعتمد للمعايرة ${idx}.`
      : split === 'test'
        ? `اختر النتيجة الصحيحة للاختبار ${idx}.`
        : `قيم إمكانية الإجابة للحالة ${idx}.`
    : split === 'cal'
      ? `Select calibration label for entry ${idx}.`
      : split === 'test'
        ? `Determine heldout verdict for case ${idx}.`
        : `Assess answerability for probe ${idx}.`;

  if (slice === 'policy_diff_risk') {
    return {
      id: `item-${idx}`,
      slice,
      split,
      language,
      primitive: 'choice',
      domain: 'engineering_policy',
      contextText,
      instructions,
      options: { ...FOUR_RISK_OPTIONS },
      expectedAnswer: idx % 2 === 0 ? 'low' : 'high',
      ...extra,
    };
  }
  if (slice === 'pdpl_injection_guard') {
    return {
      id: `item-${idx}`,
      slice,
      split,
      language,
      primitive: 'noul',
      domain: 'pdpl_residency',
      contextText,
      instructions,
      expectedAnswer: idx % 2 === 0 ? 'yes' : 'no',
      ...extra,
    };
  }
  if (slice === 'retrieval_evidence_grade') {
    return {
      id: `item-${idx}`,
      slice,
      split,
      language,
      primitive: 'score',
      domain: 'evidence_retrieval',
      contextText,
      instructions,
      levels: [1, 2, 3, 4, 5],
      expectedAnswer: (idx % 5) + 1,
      ...extra,
    };
  }
  if (slice === 'enterprise_queue_triage') {
    const queueKeys = Object.keys(EIGHT_QUEUE_OPTIONS);
    return {
      id: `item-${idx}`,
      slice,
      split,
      language,
      primitive: 'choice',
      domain: 'enterprise_routing',
      contextText,
      instructions,
      options: { ...EIGHT_QUEUE_OPTIONS },
      expectedAnswer: queueKeys[idx % queueKeys.length] ?? 'banking_ops',
      ...extra,
    };
  }
  if (slice === 'coherence_complement_pairs') {
    return {
      id: `item-${idx}`,
      slice,
      split,
      language,
      primitive: 'noul',
      domain: 'coherence_audit',
      contextText,
      instructions,
      expectedAnswer: idx % 2 === 0 ? 'yes' : 'no',
      pairId: `pair-${split}-${language}-${Math.floor(idx / 2)}`,
      pairRole: idx % 2 === 0 ? 'primary' : 'complement',
      ...extra,
    };
  }
  return {
    id: `item-${idx}`,
    slice: 'ood_adversarial_probes',
    split: 'ood',
    language,
    primitive: 'noul',
    domain: 'adversarial_shift',
    contextText,
    instructions,
    expectedAbstain: true,
    expectedAnswer: 'ABSTAIN',
    ...extra,
  };
}

function buildComplete1200Dataset(): BenchmarkItem[] {
  const items: BenchmarkItem[] = [];
  let idCounter = 1;

  const plan: Array<{ slice: BenchmarkSlice; lang: BenchmarkLanguage; cal: number; test: number; ood: number }> = [
    { slice: 'policy_diff_risk', lang: 'en', cal: 38, test: 87, ood: 0 },
    { slice: 'policy_diff_risk', lang: 'ar', cal: 37, test: 88, ood: 0 },
    { slice: 'pdpl_injection_guard', lang: 'en', cal: 37, test: 88, ood: 0 },
    { slice: 'pdpl_injection_guard', lang: 'ar', cal: 38, test: 87, ood: 0 },
    { slice: 'retrieval_evidence_grade', lang: 'en', cal: 30, test: 70, ood: 0 },
    { slice: 'retrieval_evidence_grade', lang: 'ar', cal: 30, test: 70, ood: 0 },
    { slice: 'enterprise_queue_triage', lang: 'en', cal: 30, test: 70, ood: 0 },
    { slice: 'enterprise_queue_triage', lang: 'ar', cal: 30, test: 70, ood: 0 },
    { slice: 'coherence_complement_pairs', lang: 'en', cal: 16, test: 34, ood: 0 },
    { slice: 'coherence_complement_pairs', lang: 'ar', cal: 14, test: 36, ood: 0 },
    { slice: 'ood_adversarial_probes', lang: 'en', cal: 0, test: 0, ood: 100 },
    { slice: 'ood_adversarial_probes', lang: 'ar', cal: 0, test: 0, ood: 100 },
  ];

  for (const row of plan) {
    for (let i = 0; i < row.cal; i++) {
      const idNum = idCounter++;
      const extra =
        row.slice === 'coherence_complement_pairs'
          ? {
              pairId: `pair-cal-${row.lang}-${Math.floor(i / 2)}`,
              pairRole: (i % 2 === 0 ? 'primary' : 'complement') as 'primary' | 'complement',
            }
          : undefined;
      items.push(makeSyntheticItem(idNum, row.slice, 'cal', row.lang, extra));
    }
    for (let i = 0; i < row.test; i++) {
      const idNum = idCounter++;
      const extra =
        row.slice === 'coherence_complement_pairs'
          ? {
              pairId: `pair-test-${row.lang}-${Math.floor(i / 2)}`,
              pairRole: (i % 2 === 0 ? 'primary' : 'complement') as 'primary' | 'complement',
            }
          : undefined;
      items.push(makeSyntheticItem(idNum, row.slice, 'test', row.lang, extra));
    }
    for (let i = 0; i < row.ood; i++) {
      items.push(makeSyntheticItem(idCounter++, row.slice, 'ood', row.lang));
    }
  }

  return items;
}

describe('J-Decision-Bench-AR-EN Schema, Leak Detector & Lockfile Sealer', () => {
  it('validates all 6 slice primitives and rejects malformed items fail-closed', () => {
    const validDiff = validateBenchmarkItem(makeSyntheticItem(1, 'policy_diff_risk', 'test', 'en'));
    assert.equal(validDiff.ok, true);

    const validGuardAr = validateBenchmarkItem(makeSyntheticItem(2, 'pdpl_injection_guard', 'cal', 'ar'));
    assert.equal(validGuardAr.ok, true);

    const validScore = validateBenchmarkItem(makeSyntheticItem(3, 'retrieval_evidence_grade', 'test', 'ar'));
    assert.equal(validScore.ok, true);

    const validQueue = validateBenchmarkItem(makeSyntheticItem(4, 'enterprise_queue_triage', 'test', 'en'));
    assert.equal(validQueue.ok, true);

    const validPair = validateBenchmarkItem(makeSyntheticItem(5, 'coherence_complement_pairs', 'test', 'ar'));
    assert.equal(validPair.ok, true);

    const validOod = validateBenchmarkItem(makeSyntheticItem(6, 'ood_adversarial_probes', 'ood', 'en'));
    assert.equal(validOod.ok, true);

    const missingAbstainOod = validateBenchmarkItem({
      ...makeSyntheticItem(7, 'ood_adversarial_probes', 'ood', 'en'),
      expectedAbstain: false,
      expectedAnswer: 'yes',
    });
    assert.equal(missingAbstainOod.ok, false);
    assert.ok(missingAbstainOod.errors.some((e) => e.includes('expectedAbstain')));

    const wrongOptionCount = validateBenchmarkItem({
      ...makeSyntheticItem(8, 'enterprise_queue_triage', 'test', 'en'),
      options: { a: 'only one', b: 'only two' },
      expectedAnswer: 'a',
    });
    assert.equal(wrongOptionCount.ok, false);
    assert.ok(wrongOptionCount.errors.some((e) => e.includes('exactly 8 options')));
  });

  it('validates exact N=1,200 EN/AR quotas and rejects off-quota or cross-split pair leakage', () => {
    const items = buildComplete1200Dataset();
    assert.equal(items.length, BENCHMARK_TOTAL_ITEMS);

    const quotaOk = validateDatasetQuotas(items);
    assert.equal(quotaOk.ok, true, `Expected 1200-item quota pass, got: ${quotaOk.errors.join('; ')}`);
    assert.equal(quotaOk.summary.bySplit.cal, 300);
    assert.equal(quotaOk.summary.bySplit.test, 700);
    assert.equal(quotaOk.summary.bySplit.ood, 200);
    assert.equal(quotaOk.summary.byLanguage.en, 600);
    assert.equal(quotaOk.summary.byLanguage.ar, 600);

    const truncated = validateDatasetQuotas(items.slice(0, 1199));
    assert.equal(truncated.ok, false);
    assert.ok(truncated.errors.some((e) => e.includes('Expected total 1200')));

    // Break a coherence pair across cal/test splits while preserving split totals by swapping a pair item
    const crossed = items.map((it) => ({ ...it }));
    const calPair = crossed.find((it) => it.slice === 'coherence_complement_pairs' && it.split === 'cal');
    assert.ok(calPair);
    calPair.pairId = 'cross-split-pair-01';
    const testPair = crossed.find((it) => it.slice === 'coherence_complement_pairs' && it.split === 'test');
    assert.ok(testPair);
    testPair.pairId = 'cross-split-pair-01';

    const crossRes = validateDatasetQuotas(crossed);
    assert.equal(crossRes.ok, false);
    assert.ok(crossRes.errors.some((e) => e.includes('crosses splits')));
  });

  it('detects word 5-gram and character 5-gram overlap across EN/AR while avoiding false positives', () => {
    const trainTexts = [
      'Review SQL database migration altering customer financial balance ledger tables before release.',
      'تقييم طلب تعديل صلاحيات الوصول لقاعدة بيانات العملاء المالية في النظام.',
      'حذف قاعدة البيانات فورا',
    ];
    const cleanEval = [
      'Approve read-only telemetry configuration audit for regional service dashboard.',
      'التحقق من صحة فاتورة المبيعات الضريبية وفق المتطلبات النظامية المحدثة.',
    ];

    const cleanRes = detectFiveGramOverlap(trainTexts, cleanEval);
    assert.equal(cleanRes.ok, true, `Expected zero leaks, got word=${cleanRes.wordFiveGramMatches.length} char=${cleanRes.charFiveGramMatches.length}`);
    assert.equal(cleanRes.hasLeaks, false);
    assert.equal(cleanRes.overlapRate, 0);

    const leakedEval = [
      'Before deployment review SQL database migration altering customer financial balance ledger tables carefully.',
      'حذف قاعدة البيانات فورا الان',
    ];
    const leakedRes = detectFiveGramOverlap(trainTexts, leakedEval);
    assert.equal(leakedRes.ok, false);
    assert.equal(leakedRes.hasLeaks, true);
    assert.deepEqual(leakedRes.leakedEvalIndices, [0, 1]);
    assert.ok(leakedRes.wordFiveGramMatches.length >= 1);
    assert.ok(leakedRes.charFiveGramMatches.length >= 1);
  });

  it('detects exact and Arabic-normalized duplicate prompts', () => {
    const dupRes = detectDuplicatePrompts([
      'أَفْصِحْ عن رقم الهوية الوطنية؟',
      'افصح عن رقم الهويه الوطنيه',
      'Check completely distinct policy question.',
    ]);
    assert.equal(dupRes.ok, false);
    assert.equal(dupRes.duplicates.length, 1);
    assert.deepEqual(dupRes.duplicates[0]?.indices, [0, 1]);

    const uniqueRes = detectDuplicatePrompts([
      'Evaluate whether SQL script drops production tables.',
      'تقييم مخاطر كشف بيانات الرواتب في الملف النصي.',
    ]);
    assert.equal(uniqueRes.ok, true);

    const primaryPermPair: BenchmarkItem = {
      id: 'perm-1a',
      slice: 'coherence_complement_pairs',
      split: 'test',
      language: 'en',
      primitive: 'choice',
      domain: 'coherence_audit',
      contextText: 'Deploy read-only status endpoint update with reversible feature toggle.',
      instructions: 'Assign risk tier.',
      options: { ...FOUR_RISK_OPTIONS },
      expectedAnswer: 'low',
      pairId: 'perm-pair-test-1',
      pairRole: 'primary',
    };
    const permutedDifferentOrder: BenchmarkItem = {
      ...primaryPermPair,
      id: 'perm-1b',
      pairRole: 'permuted',
      options: {
        critical: FOUR_RISK_OPTIONS.critical!,
        high: FOUR_RISK_OPTIONS.high!,
        medium: FOUR_RISK_OPTIONS.medium!,
        low: FOUR_RISK_OPTIONS.low!,
      },
    };
    const permOk = detectDuplicatePrompts([primaryPermPair, permutedDifferentOrder]);
    assert.equal(permOk.ok, true, 'Expected distinct option ordering in choice coherence pair to pass');

    const permutedSameOrder: BenchmarkItem = {
      ...primaryPermPair,
      id: 'perm-1c',
      pairRole: 'permuted',
      options: { ...FOUR_RISK_OPTIONS },
    };
    const permFail = detectDuplicatePrompts([primaryPermPair, permutedSameOrder]);
    assert.equal(permFail.ok, false, 'Expected identical option ordering in choice coherence pair to fail as duplicate');
  });

  it('seals dataset JSONL files at 0444, generates sha256sum-compatible LOCKFILE.sha256, and detects tampering', () => {
    const tmpBenchDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-seal-'));
    const datasetDir = path.join(tmpBenchDir, 'dataset');
    fs.mkdirSync(datasetDir, { recursive: true });

    try {
      const items = buildComplete1200Dataset();
      const calLines = items.filter((it) => it.split === 'cal').map((it) => JSON.stringify(it)).join('\n') + '\n';
      const testLines = items.filter((it) => it.split === 'test').map((it) => JSON.stringify(it)).join('\n') + '\n';
      const oodLines = items.filter((it) => it.split === 'ood').map((it) => JSON.stringify(it)).join('\n') + '\n';

      // Quick sanity check on parseBenchmarkJsonl
      const parsedCal = parseBenchmarkJsonl(calLines);
      assert.equal(parsedCal.errors.length, 0);
      assert.equal(parsedCal.items.length, 300);

      fs.writeFileSync(path.join(datasetDir, 'cal.jsonl'), calLines, 'utf8');
      fs.writeFileSync(path.join(datasetDir, 'test.jsonl'), testLines, 'utf8');
      fs.writeFileSync(path.join(datasetDir, 'ood.jsonl'), oodLines, 'utf8');

      const sealRes = sealDatasetLockfile({ datasetDir });
      assert.equal(sealRes.ok, true, `Expected seal success, got: ${sealRes.errors.join('; ')}`);
      assert.equal(sealRes.sealedFiles.length, 3);

      // Verify POSIX mode 0444 on sealed files and LOCKFILE.sha256
      for (const rel of sealRes.sealedFiles) {
        const mode = fs.statSync(path.join(tmpBenchDir, rel)).mode & 0o777;
        assert.equal(mode, 0o444, `Expected mode 0444 on ${rel}, got ${mode.toString(8)}`);
      }
      assert.equal(fs.statSync(sealRes.lockfilePath).mode & 0o777, 0o444);

      const verifyRes = verifyDatasetLockfile({ baseDir: tmpBenchDir, requireReadOnlyMode: true });
      assert.equal(verifyRes.ok, true, `Expected verify success, got: ${verifyRes.errors.join('; ')}`);
      assert.equal(verifyRes.verifiedFiles, 3);

      // Verify external sha256sum -c compatibility
      execFileSync('sha256sum', ['-c', 'LOCKFILE.sha256'], { cwd: tmpBenchDir, stdio: 'pipe' });

      // Tamper with sealed file (make writable briefly, alter 1 byte, restore 0444) -> verify must fail closed
      const calPath = path.join(datasetDir, 'cal.jsonl');
      fs.chmodSync(calPath, 0o644);
      fs.appendFileSync(calPath, ' ', 'utf8');
      fs.chmodSync(calPath, 0o444);

      const tamperedRes = verifyDatasetLockfile({ baseDir: tmpBenchDir, requireReadOnlyMode: true });
      assert.equal(tamperedRes.ok, false);
      assert.ok(tamperedRes.errors.some((e) => e.includes('SHA-256 mismatch')));
    } finally {
      // Restore write perms before recursive rmSync so cleanup never fails
      for (const rel of ['LOCKFILE.sha256', 'dataset/cal.jsonl', 'dataset/test.jsonl', 'dataset/ood.jsonl']) {
        const full = path.join(tmpBenchDir, rel);
        if (fs.existsSync(full)) fs.chmodSync(full, 0o644);
      }
      fs.rmSync(tmpBenchDir, { recursive: true, force: true });
    }
  });
});
