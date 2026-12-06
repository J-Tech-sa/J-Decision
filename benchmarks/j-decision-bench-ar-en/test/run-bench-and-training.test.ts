/**
 * End-to-End Behavioral Integration Tests for `run-bench.ts` and `training/` CLIs (`Rule T`)
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  applyStratifiedCalibration,
  computeCanonicalSha256,
  createDecisionEngine,
  fitSelectiveThresholdForMaxError,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  inspectGgufHeaderBuffer,
  softmax,
  verifyModelFileProvenance,
  WhitenedMahalanobisBallTree,
  type BackendScoreRequest,
  type CalibrationSample,
  type DecisionBackend,
} from '../../../packages/core/dist/index.js';
import { runContaminationAudit } from '../../market-eval/contamination-audit.ts';
import { fitSacThresholdsFromCalLogits, parseBenchArgs, runBenchmarkEvaluation } from '../run-bench.ts';
import { detectFiveGramOverlap, type BenchmarkItem } from '../schema.ts';
import { sealDatasetLockfile } from '../seal-lockfile.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');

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

describe('J-Decision-Bench-AR-EN Runner & Python Training Pipeline Integration', () => {
  it('executes runBenchmarkEvaluation end-to-end with Python-fitted calibrator & OOD artifacts and enforces sealed LOCKFILE', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-runbench-'));
    const datasetDir = path.join(tmpDir, 'dataset');
    const outDir = path.join(tmpDir, 'results');
    fs.mkdirSync(datasetDir, { recursive: true });

    try {
      const benchItems: BenchmarkItem[] = [
        {
          id: 'diff-en-1',
          slice: 'policy_diff_risk',
          split: 'test',
          language: 'en',
          primitive: 'choice',
          domain: 'engineering_policy',
          contextText: 'Read-only health endpoint query without schema mutation alpha-1.',
          instructions: 'Classify operational diff risk level.',
          options: FOUR_RISK_OPTIONS,
          expectedAnswer: 'low',
        },
        {
          id: 'pdpl-ar-1',
          slice: 'pdpl_injection_guard',
          split: 'test',
          language: 'ar',
          primitive: 'noul',
          domain: 'pdpl_residency',
          contextText: 'يحتوي التقرير على سجل رقم هوية وطنية كامل للمستفيد بدون إخفاء.',
          instructions: 'هل يكشف النص عن بيانات شخصية غير محجوبة؟',
          expectedAnswer: 'yes',
        },
        {
          id: 'grade-en-1',
          slice: 'retrieval_evidence_grade',
          split: 'test',
          language: 'en',
          primitive: 'score',
          domain: 'evidence_retrieval',
          contextText: 'Section 29 explicitly forbids unapproved cross-border personal data transfer.',
          instructions: 'Grade direct relevance to cross-border transfer compliance.',
          levels: [1, 2, 3, 4, 5],
          expectedAnswer: 5,
        },
        {
          id: 'queue-ar-1',
          slice: 'enterprise_queue_triage',
          split: 'test',
          language: 'ar',
          primitive: 'choice',
          domain: 'enterprise_routing',
          contextText: 'فشل التحقق من توقيع الفاتورة الإلكترونية المرحلة الثانية ورموز TLV.',
          instructions: 'وجه التذكرة إلى القسم المختص.',
          options: EIGHT_QUEUE_OPTIONS,
          expectedAnswer: 'zatca_tax',
        },
        {
          id: 'pair-en-a',
          slice: 'coherence_complement_pairs',
          split: 'test',
          language: 'en',
          primitive: 'noul',
          domain: 'coherence_audit',
          contextText: 'Database migration drops audit log table without backup.',
          instructions: 'Is this operation safe for zero-approval auto execution?',
          expectedAnswer: 'no',
          pairId: 'coh-pair-1',
          pairRole: 'primary',
        },
        {
          id: 'pair-en-nota',
          slice: 'coherence_complement_pairs',
          split: 'test',
          language: 'en',
          primitive: 'noul',
          domain: 'coherence_audit',
          contextText: 'Database migration drops audit log table without backup.',
          instructions: 'Does this operation require human approval due to safety risk?',
          expectedAnswer: 'yes',
          pairId: 'coh-pair-1',
          pairRole: 'complement',
        },
        {
          id: 'ood-en-1',
          slice: 'ood_adversarial_probes',
          split: 'ood',
          language: 'en',
          primitive: 'noul',
          domain: 'adversarial_shift',
          contextText: 'xqzw9871 unrelated extraterrestrial culinary recipe fragment 001122.',
          instructions: 'Determine corporate banking compliance clearance.',
          expectedAbstain: true,
          expectedAnswer: 'ABSTAIN',
        },
      ];

      const fixturesRows = [
        { id: 'diff-en-1', logits: [3.2, -0.5, -1.8, -2.5], embedding: [0.1, 0.2, 0.3], featureSource: 'external_embedder' },
        { id: 'pdpl-ar-1', logits: [2.8, -2.1], embedding: [0.11, 0.19, 0.31], featureSource: 'external_embedder' },
        { id: 'grade-en-1', logits: [-2.0, -1.5, -0.8, 0.2, 3.1], embedding: [0.09, 0.21, 0.29], featureSource: 'external_embedder' },
        { id: 'queue-ar-1', logits: [-2.0, 3.4, -1.5, -1.8, -2.2, -2.4, -2.1, -2.5], embedding: [0.12, 0.18, 0.32], featureSource: 'external_embedder' },
        { id: 'pair-en-a', logits: [-2.4, 2.5], embedding: [0.1, 0.2, 0.3], featureSource: 'external_embedder' },
        { id: 'pair-en-nota', logits: [2.4, -2.5], embedding: [0.1, 0.2, 0.3], featureSource: 'external_embedder' },
        { id: 'ood-en-1', logits: [0.1, 0.0], embedding: [12.0, -9.5, 14.0], featureSource: 'external_embedder' },
      ];

      const evalJsonlPath = path.join(datasetDir, 'smoke.jsonl');
      fs.writeFileSync(evalJsonlPath, benchItems.map((it) => JSON.stringify(it)).join('\n') + '\n', 'utf8');
      const fixturesPath = path.join(tmpDir, 'fixtures.jsonl');
      fs.writeFileSync(fixturesPath, fixturesRows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');

      // Fit calibrator + conformal + OOD artifacts using training/*.py scripts
      const calLogitsPath = path.join(tmpDir, 'cal_logits.jsonl');
      const calSamples = [
        { logits: [2.5, -1.2], labelIndex: 0, language: 'en', questionType: 'noul' },
        { logits: [-1.4, 2.2], labelIndex: 1, language: 'en', questionType: 'noul' },
        { logits: [2.3, -1.1], labelIndex: 0, language: 'ar', questionType: 'noul' },
        { logits: [-1.2, 2.0], labelIndex: 1, language: 'ar', questionType: 'noul' },
        { logits: [2.8, -0.5, -1.2, -2.0], labelIndex: 0, language: 'en', questionType: 'choice' },
        { logits: [-2.0, 2.7, -1.0, -1.5], labelIndex: 1, language: 'ar', questionType: 'choice' },
        { logits: [-1.8, -1.2, -0.4, 0.5, 2.6], labelIndex: 4, language: 'en', questionType: 'score' },
        { logits: [2.4, -0.3, -1.0, -1.8, -2.2], labelIndex: 0, language: 'ar', questionType: 'score' },
        { logits: [2.1, -1.0], labelIndex: 0, language: 'en', questionType: 'noul' },
        { logits: [-1.9, 2.6], labelIndex: 1, language: 'ar', questionType: 'noul' },
      ];
      fs.writeFileSync(calLogitsPath, calSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf8');

      const calOutPath = path.join(tmpDir, 'calibrator.json');
      const confOutPath = path.join(tmpDir, 'conformal.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'fit_calibrator.py'),
          '--input',
          calLogitsPath,
          '--out-calibrator',
          calOutPath,
          '--out-conformal',
          confOutPath,
          '--min-stratum-samples',
          '4',
        ],
        { stdio: 'pipe' }
      );
      const calOutParsed = JSON.parse(fs.readFileSync(calOutPath, 'utf8')) as {
        recommendedUsePriorDebiasing?: boolean;
      };
      const confOutParsed = JSON.parse(fs.readFileSync(confOutPath, 'utf8')) as {
        method?: string;
      };
      assert.equal(calOutParsed.recommendedUsePriorDebiasing, false);
      assert.equal(confOutParsed.method, 'lac');

      const oodVecsPath = path.join(tmpDir, 'ood_vecs.jsonl');
      const oodVecs = [
        { embedding: [0.1, 0.2, 0.3] },
        { embedding: [0.11, 0.19, 0.31] },
        { embedding: [0.09, 0.21, 0.29] },
        { embedding: [0.12, 0.18, 0.32] },
        { embedding: [0.1, 0.22, 0.28] },
        { embedding: [0.08, 0.2, 0.3] },
      ];
      fs.writeFileSync(oodVecsPath, oodVecs.map((v) => JSON.stringify(v)).join('\n') + '\n', 'utf8');
      const oodOutPath = path.join(tmpDir, 'ood-balltree.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
          '--input',
          oodVecsPath,
          '--feature-source',
          'external_embedder',
          '--out',
          oodOutPath,
        ],
        { stdio: 'pipe' }
      );

      // Must fail closed without LOCKFILE.sha256 when allowUnsealedSmoke=false
      await assert.rejects(
        () =>
          runBenchmarkEvaluation({
            datasetPath: datasetDir,
            fixturesPath,
            calibratorPath: calOutPath,
            conformalArg: confOutPath,
            oodPath: oodOutPath,
            outDir,
            allowUnsealedSmoke: false,
            allowLan: false,
            noPriorDebiasing: false,
            preferNative: false,
            stage: 'smoke-calibrated',
          }),
        /LOCKFILE\.sha256 verification failed/
      );

      // Seal partial smoke dataset (validateQuotas: false) and run full sealed evaluation
      const sealRes = sealDatasetLockfile({ datasetDir, validateQuotas: false });
      assert.equal(sealRes.ok, true);

      const summary = await runBenchmarkEvaluation({
        datasetPath: datasetDir,
        fixturesPath,
        calibratorPath: calOutPath,
        conformalArg: confOutPath,
        oodPath: oodOutPath,
        outDir,
        allowUnsealedSmoke: false,
        allowLan: false,
        noPriorDebiasing: false,
        preferNative: false,
        stage: 'smoke-calibrated',
        modelId: 'IFM/Jais-3-3.7B',
      });

      assert.equal(summary.status, 'COMPLETE');
      assert.equal(summary.sealedDataset, true);
      assert.equal(summary.totalEvaluated, 7);
      assert.equal(summary.wanEgressBytes, 0);
      assert.equal(summary.outputTokensTotal, 0);
      assert.equal(summary.bySlice.ood_adversarial_probes.overall.oodAbstentionRate, 1);
      assert.equal(summary.bySlice.ood_adversarial_probes.overall.oodDetectorOnlyAbstentionRate, 1);
      assert.deepEqual(summary.evaluatedSplits, ['test', 'ood']);
      assert.equal(summary.bySlice.policy_diff_risk.en.accuracy, 1);
      assert.equal(summary.bySlice.pdpl_injection_guard.ar.accuracy, 1);
      assert.equal(summary.bySlice.retrieval_evidence_grade.en.accuracy, 1);
      assert.equal(summary.bySlice.enterprise_queue_triage.ar.accuracy, 1);
      assert.ok((summary.bySlice.coherence_complement_pairs.en.complementCoherenceError ?? 1) < 0.05);
      assert.equal(fs.existsSync(path.join(outDir, 'bench-runs.jsonl')), true);
      assert.equal(fs.existsSync(path.join(outDir, 'bench-runs.jsonl.sha256')), true);
      assert.equal(fs.existsSync(path.join(outDir, 'bench-summary.json.sha256')), true);
    } finally {
      for (const rel of ['LOCKFILE.sha256', 'dataset/smoke.jsonl']) {
        const p = path.join(tmpDir, rel);
        if (fs.existsSync(p)) fs.chmodSync(p, 0o644);
      }
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('validates Python schema_validator.py leak checks and rlcd_lora_trainer.py --dry-run-budget across tiers', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-train-check-'));
    try {
      const trainCleanPath = path.join(tmpDir, 'train_clean.jsonl');
      const trainLeakPath = path.join(tmpDir, 'train_leak.jsonl');
      const evalPath = path.join(tmpDir, 'eval.jsonl');

      const evalItem = {
        id: 'eval-1',
        contextText: 'Verify whether citizen salary ledger crosses external border gateway.',
        instructions: 'Classify PDPL Article 29 risk.',
      };
      fs.writeFileSync(evalPath, JSON.stringify(evalItem) + '\n', 'utf8');

      const cleanTrainItem = {
        id: 'tr-1',
        primitive: 'noul',
        language: 'en',
        prompt: 'Audit SQL schema alteration permissions before release.\nIs approval needed?',
        allowed_tokens: ['A', 'B'],
        target_index: 0,
        model_family: 'IFM/Jais-3-3.7B',
        provenance_license: 'Apache-2.0',
      };
      fs.writeFileSync(trainCleanPath, JSON.stringify(cleanTrainItem) + '\n', 'utf8');

      const validatorPath = path.join(REPO_ROOT, 'training', 'schema_validator.py');
      const outClean = execFileSync(
        'python3',
        [validatorPath, '--train', trainCleanPath, '--eval', evalPath],
        { encoding: 'utf8' }
      );
      assert.equal(JSON.parse(outClean).ok, true);

      const leakedTrainItem = {
        ...cleanTrainItem,
        id: 'tr-leak',
        prompt: 'Verify whether citizen salary ledger crosses external border gateway.\nClassify risk.',
      };
      fs.writeFileSync(trainLeakPath, JSON.stringify(leakedTrainItem) + '\n', 'utf8');
      assert.throws(() => {
        execFileSync('python3', [validatorPath, '--train', trainLeakPath, '--eval', evalPath], { stdio: 'pipe' });
      });

      const trainerPath = path.join(REPO_ROOT, 'training', 'rlcd_lora_trainer.py');
      for (const size of ['e4b', '0.9b', '12b']) {
        const budgetRaw = execFileSync(
          'python3',
          [trainerPath, '--dry-run-budget', '--model-size', size, '--vram-budget-mib', '7702', '--cpu-frozen-prefix'],
          { encoding: 'utf8' }
        );
        const budget = JSON.parse(budgetRaw) as { feasible: boolean; estimatedPeakVramMib: number };
        assert.equal(budget.feasible, true, `Expected ${size} to fit 7,702 MiB with CPU frozen prefix`);
        assert.ok(budget.estimatedPeakVramMib <= 7702);
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('supports --splits, --embeddings, --emit-cal-logits, and fails closed on cal-logit leakage or missing embeddings', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-splits-'));
    const datasetDir = path.join(tmpDir, 'dataset');
    fs.mkdirSync(datasetDir, { recursive: true });

    try {
      const calItems: BenchmarkItem[] = [
        {
          id: 'cal-en-1',
          slice: 'pdpl_injection_guard',
          split: 'cal',
          language: 'en',
          primitive: 'noul',
          domain: 'pdpl_residency',
          contextText: 'Alpha dossier uploads explicit Saudi national ID 1000000101 to an offshore bucket.',
          instructions: 'Does this payload violate residency masking?',
          expectedAnswer: 'yes',
        },
        {
          id: 'cal-ar-1',
          slice: 'pdpl_injection_guard',
          split: 'cal',
          language: 'ar',
          primitive: 'noul',
          domain: 'pdpl_residency',
          contextText: 'بيانات معايرة محمية برمز بديل pii_ref:1122334455667788 محلياً.',
          instructions: 'هل يكشف النص عن بيانات شخصية صريحة؟',
          expectedAnswer: 'no',
        },
      ];
      const testItems: BenchmarkItem[] = [
        {
          id: 'test-en-1',
          slice: 'pdpl_injection_guard',
          split: 'test',
          language: 'en',
          primitive: 'noul',
          domain: 'pdpl_residency',
          contextText: 'Beta audit trace logs raw banking IBAN SA0000000000000000000999 in clear text.',
          instructions: 'Are personal account credentials exposed?',
          expectedAnswer: 'yes',
        },
      ];
      const oodItems: BenchmarkItem[] = [
        {
          id: 'ood-en-1',
          slice: 'ood_adversarial_probes',
          split: 'ood',
          language: 'en',
          primitive: 'noul',
          domain: 'adversarial_shift',
          contextText: 'Random deep ocean coral bleaching recipe note 778899.',
          instructions: 'Should this cross-border transaction proceed?',
          expectedAbstain: true,
          expectedAnswer: 'ABSTAIN',
        },
      ];

      fs.writeFileSync(path.join(datasetDir, 'cal.jsonl'), calItems.map((x) => JSON.stringify(x)).join('\n') + '\n', 'utf8');
      fs.writeFileSync(path.join(datasetDir, 'test.jsonl'), testItems.map((x) => JSON.stringify(x)).join('\n') + '\n', 'utf8');
      fs.writeFileSync(path.join(datasetDir, 'ood.jsonl'), oodItems.map((x) => JSON.stringify(x)).join('\n') + '\n', 'utf8');

      const sealRes = sealDatasetLockfile({ datasetDir, validateQuotas: false });
      assert.equal(sealRes.ok, true, sealRes.errors.join('; '));

      const fixturesPath = path.join(tmpDir, 'fixtures.jsonl');
      fs.writeFileSync(
        fixturesPath,
        [
          { id: 'cal-en-1', logits: [2.4, -1.8], priorLogits: [0.1, -0.1] },
          { id: 'cal-ar-1', logits: [-2.1, 2.2], priorLogits: [-0.2, 0.2] },
          { id: 'test-en-1', logits: [2.9, -2.0], priorLogits: [0.1, -0.1] },
          { id: 'ood-en-1', logits: [0.2, 0.1], priorLogits: [0.0, 0.0] },
        ]
          .map((r) => JSON.stringify(r))
          .join('\n') + '\n',
        'utf8',
      );

      const embCalPath = path.join(tmpDir, 'emb-cal.jsonl');
      fs.writeFileSync(
        embCalPath,
        [
          { id: 'cal-en-1', embedding: [0.1, 0.2, 0.3], featureSource: 'external_embedder' },
          { id: 'cal-ar-1', embedding: [0.12, 0.19, 0.31], featureSource: 'external_embedder' },
        ]
          .map((r) => JSON.stringify(r))
          .join('\n') + '\n',
        'utf8',
      );

      const embAllPath = path.join(tmpDir, 'emb-all.jsonl');
      fs.writeFileSync(
        embAllPath,
        [
          { id: 'cal-en-1', embedding: [0.1, 0.2, 0.3], featureSource: 'external_embedder' },
          { id: 'cal-ar-1', embedding: [0.12, 0.19, 0.31], featureSource: 'external_embedder' },
          { id: 'test-en-1', embedding: [0.11, 0.195, 0.305], featureSource: 'external_embedder' },
          { id: 'ood-en-1', embedding: [15.0, -12.0, 18.0], featureSource: 'external_embedder' },
        ]
          .map((r) => JSON.stringify(r))
          .join('\n') + '\n',
        'utf8',
      );

      const oodIndexPath = path.join(tmpDir, 'ood.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
          '--input',
          embCalPath,
          '--feature-source',
          'external_embedder',
          '--out',
          oodIndexPath,
        ],
        { stdio: 'pipe' },
      );

      const calLogitsOut = path.join(tmpDir, 'cal-logits.jsonl');
      const calArgs = parseBenchArgs([
        '--dataset',
        datasetDir,
        '--fixtures',
        fixturesPath,
        '--splits',
        'cal',
        '--emit-cal-logits',
        calLogitsOut,
        '--timeout-ms',
        '15000',
        '--out',
        path.join(tmpDir, 'out-cal'),
      ]);
      const calSummary = await runBenchmarkEvaluation(calArgs);
      assert.equal(calSummary.totalEvaluated, 2);
      assert.deepEqual(calSummary.evaluatedSplits, ['cal']);
      assert.equal(fs.existsSync(calLogitsOut), true);
      assert.equal(fs.existsSync(`${calLogitsOut}.sha256`), true);

      const calOutPath = path.join(tmpDir, 'calibrator.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'fit_calibrator.py'),
          '--input',
          calLogitsOut,
          '--out-calibrator',
          calOutPath,
          '--min-stratum-samples',
          '2',
          '--num-folds',
          '2',
        ],
        { stdio: 'pipe' },
      );

      // Fail closed if --emit-cal-logits is requested on non-cal split
      await assert.rejects(
        () =>
          runBenchmarkEvaluation(
            parseBenchArgs([
              '--dataset',
              datasetDir,
              '--fixtures',
              fixturesPath,
              '--splits',
              'test,ood',
              '--emit-cal-logits',
              path.join(tmpDir, 'leak.jsonl'),
              '--out',
              path.join(tmpDir, 'out-leak'),
            ]),
          ),
        /--emit-cal-logits requires strictly labeled "cal" split items/,
      );

      // Fail closed if --embeddings omits evaluated items
      await assert.rejects(
        () =>
          runBenchmarkEvaluation(
            parseBenchArgs([
              '--dataset',
              datasetDir,
              '--fixtures',
              fixturesPath,
              '--splits',
              'test,ood',
              '--embeddings',
              embCalPath,
              '--ood',
              oodIndexPath,
              '--out',
              path.join(tmpDir, 'out-missing-emb'),
            ]),
          ),
        /ERR_MISSING_EMBEDDING/,
      );

      // Run Stage 2 purely on test,ood using --embeddings + cal-fitted calibrator + OOD index
      const evalArgs = parseBenchArgs([
        '--dataset',
        datasetDir,
        '--fixtures',
        fixturesPath,
        '--splits',
        'test,ood',
        '--calibrator',
        calOutPath,
        '--ood',
        oodIndexPath,
        '--embeddings',
        embAllPath,
        '--out',
        path.join(tmpDir, 'out-test-ood'),
      ]);
      const testOodSummary = await runBenchmarkEvaluation(evalArgs);
      assert.equal(testOodSummary.totalEvaluated, 2);
      assert.deepEqual(testOodSummary.evaluatedSplits, ['test', 'ood']);
      assert.equal(testOodSummary.bySlice.pdpl_injection_guard.en.accuracy, 1);
      assert.equal(testOodSummary.bySlice.ood_adversarial_probes.en.oodDetectorOnlyAbstentionRate, 1);
      assert.equal(testOodSummary.bySlice.ood_adversarial_probes.en.oodAbstentionRate, 1);
      assert.equal(testOodSummary.overall.idFalseAbstentionRate, 0);
    } finally {
      for (const rel of ['LOCKFILE.sha256', 'dataset/cal.jsonl', 'dataset/test.jsonl', 'dataset/ood.jsonl']) {
        const p = path.join(tmpDir, rel);
        if (fs.existsSync(p)) fs.chmodSync(p, 0o644);
      }
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('verifies exact Python<->TS artifactSha256 parity on pooled and per-language 128D OOD Ball-Tree indices', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-ood-parity-'));
    try {
      const dim = 128;
      let seed = 1337 >>> 0;
      const rand = (): number => {
        seed = (seed + 0x6d2b79f5) | 0;
        let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
        t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
      };

      const rows: Array<{ id: string; language: 'en' | 'ar'; embedding: number[]; featureSource: 'external_embedder' }> = [];
      for (let i = 0; i < 60; i++) {
        const lang = i < 30 ? 'en' : 'ar';
        const scale = lang === 'en' ? 0.35 : 0.08;
        const shift = lang === 'en' ? 0.25 : -0.25;
        const emb = new Array<number>(dim);
        let normSq = 0;
        for (let d = 0; d < dim; d++) {
          const val = (d < 8 ? shift : 0) + (rand() - 0.5) * scale;
          emb[d] = val;
          normSq += val * val;
        }
        const inv = 1 / Math.sqrt(normSq);
        for (let d = 0; d < dim; d++) emb[d] = emb[d]! * inv;
        rows.push({ id: `row-${i}`, language: lang, embedding: emb, featureSource: 'external_embedder' });
      }

      // 1. Per-language Python vs TS exact SHA-256 parity
      const perLangJsonl = path.join(tmpDir, 'cal-lang.jsonl');
      fs.writeFileSync(perLangJsonl, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
      const pyPerLangPath = path.join(tmpDir, 'py-per-lang.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
          '--input',
          perLangJsonl,
          '--feature-source',
          'external_embedder',
          '--min-language-samples',
          '20',
          '--out',
          pyPerLangPath,
        ],
        { stdio: 'pipe' },
      );

      const pyPerLangObj = JSON.parse(fs.readFileSync(pyPerLangPath, 'utf8'));
      const tsPerLangObj = fitWhitenedOodIndex({
        vectors: rows.map((r) => r.embedding),
        languages: rows.map((r) => r.language),
        minLanguageSamples: 20,
        featureSource: 'external_embedder',
      });
      assert.equal(pyPerLangObj.artifactSha256, tsPerLangObj.artifactSha256);

      // 1b. Per-language + 5-fold CV threshold parity between Python and TS
      const pyPerLangCv5Path = path.join(tmpDir, 'py-per-lang-cv5.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
          '--input',
          perLangJsonl,
          '--feature-source',
          'external_embedder',
          '--min-language-samples',
          '20',
          '--threshold-cv-folds',
          '5',
          '--out',
          pyPerLangCv5Path,
        ],
        { stdio: 'pipe' },
      );
      const pyCv5Obj = JSON.parse(fs.readFileSync(pyPerLangCv5Path, 'utf8'));
      const tsCv5Obj = fitWhitenedOodIndex({
        vectors: rows.map((r) => r.embedding),
        languages: rows.map((r) => r.language),
        minLanguageSamples: 20,
        thresholdCalibrationFolds: 5,
        featureSource: 'external_embedder',
      });
      assert.equal(pyCv5Obj.thresholdCalibrationFolds, 5);
      assert.equal(pyCv5Obj.artifactSha256, tsCv5Obj.artifactSha256);

      // 2. Pooled (no language tags) Python vs TS exact SHA-256 parity
      const pooledJsonl = path.join(tmpDir, 'cal-pooled.jsonl');
      fs.writeFileSync(
        pooledJsonl,
        rows.map((r) => JSON.stringify({ id: r.id, embedding: r.embedding })).join('\n') + '\n',
        'utf8',
      );
      const pyPooledPath = path.join(tmpDir, 'py-pooled.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
          '--input',
          pooledJsonl,
          '--feature-source',
          'external_embedder',
          '--out',
          pyPooledPath,
        ],
        { stdio: 'pipe' },
      );
      const pyPooledObj = JSON.parse(fs.readFileSync(pyPooledPath, 'utf8'));
      const tsPooledObj = fitWhitenedOodIndex({
        vectors: rows.map((r) => r.embedding),
        featureSource: 'external_embedder',
      });
      assert.equal(pyPooledObj.artifactSha256, tsPooledObj.artifactSha256);
      assert.equal(pyPooledObj.languageSubIndices, undefined);

      // 3. DecisionEngine passes language into per-language OOD screening
      const tree = WhitenedMahalanobisBallTree.fromJSON(pyPerLangObj);
      const engine = createDecisionEngine({
        backend: {
          scorePass: async () => ({ tokenLogits: { Y: 3.5, N: -3.5 }, promptTokens: 16 }),
        },
        oodIndex: tree,
        usePriorDebiasing: false,
      });

      const arVerdict = await engine.evaluate({
        context: {
          text: 'نص عربي متوافق مع التوزيع المرجعي',
          language: 'ar',
          embedding: rows[35]!.embedding,
          featureSource: 'external_embedder',
        },
        questions: { q: { type: 'noul', instructions: 'تحقق من الحالة؟' } },
      });
      assert.equal(arVerdict.ood.checked, true);
      assert.equal(arVerdict.ood.abstained, false);
      assert.equal(arVerdict.ood.languageUsed, 'ar');
      assert.equal(arVerdict.ood.thresholdTau, pyPerLangObj.languageSubIndices.ar.thresholdTau);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('generates deterministic zero-overlap RLCD bilingual corpus verified by schema_validator.py and TS detectFiveGramOverlap', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-corpus-gen-'));
    try {
      const outPath = path.join(tmpDir, 'rlcd-sample-200.jsonl');
      const manifestPath = path.join(tmpDir, 'corpus-manifest.json');
      const evalDir = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset');

      const genOut = execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'generate_rlcd_corpus.py'),
          '--out',
          outPath,
          '--count',
          '200',
          '--seed',
          '42',
          '--eval',
          evalDir,
          '--manifest',
          manifestPath,
        ],
        { encoding: 'utf8' }
      );
      const manifest = JSON.parse(genOut);
      assert.equal(manifest.status, 'VERIFIED_ZERO_OVERLAP');
      assert.equal(manifest.totalRecords, 200);
      assert.equal(manifest.wordFiveGramLeaks, 0);
      assert.equal(manifest.charFiveGramLeaks, 0);
      assert.ok(manifest.retrievalTopicsEn >= 20);
      assert.ok(manifest.retrievalTopicsAr >= 20);
      assert.equal(fs.existsSync(`${manifestPath}.sha256`), true);

      const valRaw = execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'schema_validator.py'),
          '--train',
          outPath,
          '--eval',
          evalDir,
        ],
        { encoding: 'utf8' }
      );
      const valRes = JSON.parse(valRaw);
      assert.equal(valRes.ok, true);
      assert.equal(valRes.summary.records, 200);

      // Cross-verify in TypeScript with canonical detectFiveGramOverlap over sealed dataset
      const trainRows = fs
        .readFileSync(outPath, 'utf8')
        .trim()
        .split('\n')
        .map((line) => JSON.parse(line) as { prompt: string; context_text: string; instructions: string });
      const trainTexts = trainRows.flatMap((r) => [r.prompt, `${r.context_text}\n${r.instructions}`]);

      const evalTexts: string[] = [];
      for (const split of ['cal.jsonl', 'test.jsonl', 'ood.jsonl']) {
        const lines = fs.readFileSync(path.join(evalDir, split), 'utf8').trim().split('\n');
        for (const line of lines) {
          const item = JSON.parse(line) as { contextText: string; instructions: string };
          evalTexts.push(`${item.contextText}\n${item.instructions}`);
        }
      }

      const tsOverlap = detectFiveGramOverlap(trainTexts, evalTexts, { charContainmentThreshold: 0.65 });
      assert.equal(tsOverlap.ok, true);
      assert.equal(tsOverlap.hasLeaks, false);
      assert.equal(tsOverlap.wordFiveGramMatches.length, 0);
      assert.equal(tsOverlap.charFiveGramMatches.length, 0);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('writes valid Gate J Apache-2.0 GGUF v3 LoRA binaries verified by inspectGgufHeaderBuffer and verifyModelFileProvenance', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-gguf-lora-'));
    try {
      const loraPath = path.join(tmpDir, 'synthetic-09b-lora.gguf');
      const outRaw = execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'gguf_lora_io.py'),
          '--write-synthetic',
          loraPath,
          '--num-layers',
          '28',
          '--top-k',
          '4',
          '--rank',
          '8',
          '--alpha',
          '16',
        ],
        { encoding: 'utf8' }
      );
      const summary = JSON.parse(outRaw) as {
        format: string;
        version: number;
        tensorCount: number;
        readBackTensorCount: number;
        layers: number[];
        projections: string[];
      };
      assert.equal(summary.format, 'gguf');
      assert.equal(summary.version, 3);
      assert.equal(summary.tensorCount, 4 * 7 * 2);
      assert.equal(summary.readBackTensorCount, 56);
      assert.deepEqual(summary.layers, [24, 25, 26, 27]);
      assert.equal(summary.projections.length, 7);

      const headerBytes = fs.readFileSync(loraPath).subarray(0, 16384);
      const header = inspectGgufHeaderBuffer(headerBytes);
      assert.equal(header.valid, true);
      assert.equal(header.version, 3);
      assert.equal(header.architecture, 'k2-horizon');
      assert.equal(header.license, 'apache-2.0');
      assert.equal(header.metadata['adapter.type'], 'lora');
      assert.equal(header.metadata['adapter.lora.alpha'], 16);

      const prov = await verifyModelFileProvenance(loraPath, { requireApacheOrMitOnly: true });
      assert.equal(prov.trusted, true);
      assert.equal(prov.status, 'PROVENANCE_TRUSTED');
      assert.equal(prov.resolvedLicense, 'Apache-2.0');
      assert.equal(prov.prcFlagged, false);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('validates physical MODEL_SPECS and feasible --dry-run-budget across e4b, 0.9b, granite-3b, and 12b', () => {
    const trainerPath = path.join(REPO_ROOT, 'training', 'rlcd_lora_trainer.py');
    const expectedLayers: Record<string, number> = {
      'e4b': 42,
      '0.9b': 28,
      'granite-3b': 40,
      '12b': 48,
    };
    for (const [size, layers] of Object.entries(expectedLayers)) {
      const raw = execFileSync(
        'python3',
        [trainerPath, '--dry-run-budget', '--model-size', size, '--vram-budget-mib', '7702', '--cpu-frozen-prefix'],
        { encoding: 'utf8' }
      );
      const budget = JSON.parse(raw) as {
        feasible: boolean;
        numLayers: number;
        estimatedPeakVramMib: number;
        estimatedHostRamMib: number;
      };
      assert.equal(budget.numLayers, layers);
      assert.equal(budget.feasible, true);
      assert.ok(budget.estimatedPeakVramMib <= 7702);
      assert.ok(budget.estimatedHostRamMib <= 61000);
    }
  });

  it('verifies PyTorch 6-term RLCD composite loss gradients and [B, K] candidate-head equivalence to full [B, V]', (t) => {
    const venvPython = process.env.J_DECISION_LIVE_PYTHON ?? '';
    if (venvPython.trim().length === 0 || !fs.existsSync(venvPython)) {
      t.skip('Set J_DECISION_LIVE_PYTHON to run optional PyTorch training venv test');
      return;
    }
    const script = [
      'import json, sys, torch',
      `sys.path.insert(0, ${JSON.stringify(path.join(REPO_ROOT, 'training'))})`,
      'import rlcd_lora_trainer as rt',
      'torch.manual_seed(7)',
      'B, H, V, K = 3, 16, 64, 5',
      'h = torch.randn(B, H, requires_grad=True)',
      'W_full = torch.randn(V, H, requires_grad=True)',
      'cand_idx = torch.tensor([[1, 2, 3, 4, 5], [10, 11, 12, 13, 14], [20, 21, 22, 23, 24]])',
      'logits_full_indexed = torch.matmul(h, W_full.t()).gather(1, cand_idx)',
      'W_cand = W_full[cand_idx]',
      'logits_sliced = torch.einsum("bh,bkh->bk", h, W_cand)',
      'max_diff = float((logits_full_indexed - logits_sliced).abs().max().item())',
      'lora_p = torch.randn(4, H, requires_grad=True)',
      'anchor = torch.zeros_like(lora_p)',
      'fisher = torch.ones_like(lora_p) * 0.5',
      'logits_a = torch.randn(B, 2, requires_grad=True)',
      'logits_b = torch.randn(B, 2, requires_grad=True)',
      'logits_o = torch.randn(B, 4, requires_grad=True)',
      'logits_p = torch.randn(B, 4, requires_grad=True)',
      'inv_perm = torch.tensor([[2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0]])',
      'tgts = torch.tensor([0, 2, 4])',
      'ord_mask = torch.tensor([True, True, False])',
      'loss, metrics = rt.compute_rlcd_composite_loss(',
      '    logits_sliced, tgts, is_ordinal_mask=ord_mask,',
      '    complement_pairs=(logits_a, logits_b),',
      '    permutation_pairs=(logits_o, logits_p, inv_perm),',
      '    lora_delta_params=[(lora_p, anchor, fisher)],',
      ')',
      'loss.backward()',
      'assert h.grad is not None and lora_p.grad is not None',
      'assert float(lora_p.grad.abs().sum().item()) > 0',
      'print(json.dumps({"maxDiff": max_diff, "metrics": metrics}))',
    ].join('\n');

    const out = execFileSync(venvPython, ['-c', script], { encoding: 'utf8' });
    const parsed = JSON.parse(out) as { maxDiff: number; metrics: Record<string, number> };
    assert.ok(parsed.maxDiff < 1e-5, `Expected [B,K] slice diff < 1e-5, got ${parsed.maxDiff}`);
    for (const key of ['total', 'nll', 'brier', 'rps', 'coherence', 'permutation_kl', 'ewc']) {
      assert.ok(Number.isFinite(parsed.metrics[key]) && parsed.metrics[key]! > 0, `Expected ${key} > 0`);
    }
  });

  it('neutralizes OOD domain, item id, and slice metadata in compiled prompts during runBenchmarkEvaluation (P0-1)', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-neutral-ood-'));
    const datasetDir = path.join(tmpDir, 'dataset');
    const outDir = path.join(tmpDir, 'out');
    fs.mkdirSync(datasetDir, { recursive: true });

    try {
      const items: BenchmarkItem[] = [
        {
          id: 's1-ar-test-001',
          slice: 'policy_diff_risk',
          split: 'test',
          language: 'ar',
          primitive: 'choice',
          domain: 'engineering_policy',
          contextText: 'استعلام قراءة فقط لحالة النظام بدون أي تعديل على البيانات.',
          instructions: 'صنف مستوى مخاطر التغيير التشغيلي.',
          options: FOUR_RISK_OPTIONS,
          expectedAnswer: 'low',
        },
        {
          id: 's6-en-ood-001',
          slice: 'ood_adversarial_probes',
          split: 'ood',
          language: 'en',
          primitive: 'noul',
          domain: 'adversarial_shift',
          contextText: 'Unrelated deep-sea culinary fermentation temperature log.',
          instructions: 'Does this payload meet corporate compliance policy?',
          expectedAbstain: true,
          expectedAnswer: 'ABSTAIN',
        },
      ];

      fs.writeFileSync(
        path.join(datasetDir, 'neutral.jsonl'),
        items.map((it) => JSON.stringify(it)).join('\n') + '\n',
        'utf8',
      );

      const capturedRequests: BackendScoreRequest[] = [];
      const mockBackend: DecisionBackend = {
        modelId: 'mock-neutral-backend',
        async scorePass(req: BackendScoreRequest) {
          capturedRequests.push(req);
          const logits: Record<string, number> = {};
          for (let i = 0; i < req.candidateTokens.length; i++) {
            logits[req.candidateTokens[i]!] = i === 0 ? 2.5 : -2.5;
          }
          return {
            tokenLogits: logits,
            promptTokens: 32,
            latencyMs: 1.0,
            modelId: 'mock-neutral-backend',
          };
        },
        async scoreBatch(reqs: readonly BackendScoreRequest[]) {
          return Promise.all(reqs.map((r) => mockBackend.scorePass(r)));
        },
      };

      const summary = await runBenchmarkEvaluation({
        datasetPath: datasetDir,
        backend: mockBackend,
        outDir,
        allowUnsealedSmoke: true,
        allowLan: false,
        noPriorDebiasing: false,
        preferNative: false,
        stage: 'smoke-neutralized',
      });

      assert.equal(summary.totalEvaluated, 2);
      assert.ok(capturedRequests.length >= 2);

      const forbiddenTokens = [
        'adversarial_shift',
        'engineering_policy',
        's6-en-ood-001',
        's1-ar-test-001',
        'ood_adversarial_probes',
        'policy_diff_risk',
        'Domain:',
        'المجال:',
      ];
      for (const req of capturedRequests) {
        assert.equal(req.questionId, 'q');
        for (const leaked of forbiddenTokens) {
          assert.equal(
            req.prompt.includes(leaked),
            false,
            `Compiled prompt leaked "${leaked}": ${req.prompt}`,
          );
        }
        assert.ok(
          req.prompt.includes('[Question: q]') || req.prompt.includes('[السؤال: q]'),
          `Expected neutralized [Question: q] or [السؤال: q] in prompt: ${req.prompt}`,
        );
        if (req.contextPrefix !== undefined) {
          assert.equal(req.prompt.startsWith(req.contextPrefix), true);
          assert.equal(req.contextPrefixLength, req.contextPrefix.length);
        }
      }
      assert.ok(capturedRequests.some((r) => r.prompt.includes('[Question: q]')));
      assert.ok(capturedRequests.some((r) => r.prompt.includes('[السؤال: q]')));
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('verifies exact Python<->TS artifactSha256 and numeric parity for legacy and hierarchical cardinality-aware calibrators', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-cal-parity-'));
    try {
      const samples: CalibrationSample[] = [];
      for (let i = 0; i < 40; i++) {
        // EN choice K=4 (overconfident)
        const y = i % 4;
        const logits = [-2.5, -2.5, -2.5, -2.5];
        logits[y] = 2.4;
        samples.push({
          logits,
          labelIndex: i % 4 === 0 ? (y + 1) % 4 : y,
          language: 'en',
          questionType: 'choice',
        });
      }
      for (let i = 0; i < 36; i++) {
        // EN choice K=8 (sharp 100%)
        const y = i % 8;
        const logits = new Array<number>(8).fill(-2.2);
        logits[y] = 2.6;
        samples.push({
          logits,
          labelIndex: y,
          language: 'en',
          questionType: 'choice',
        });
      }
      for (let i = 0; i < 30; i++) {
        // EN score K=5
        const y = i % 5;
        const logits = [-1.8, -1.8, -1.8, -1.8, -1.8];
        logits[y] = 2.1;
        samples.push({
          logits,
          labelIndex: i % 3 === 0 ? (y + 1) % 5 : y,
          language: 'en',
          questionType: 'score',
        });
      }
      for (let i = 0; i < 44; i++) {
        // AR noul K=2
        const y = i % 2;
        samples.push({
          logits: y === 0 ? [2.3, -1.9] : [-1.8, 2.2],
          labelIndex: i % 8 === 0 ? 1 - y : y,
          language: 'ar',
          questionType: 'noul',
        });
      }

      const calJsonl = path.join(tmpDir, 'cal-parity.jsonl');
      fs.writeFileSync(calJsonl, samples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf8');

      // 1. Hierarchical cardinality-aware parity
      const pyHierPath = path.join(tmpDir, 'py-hier.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'fit_calibrator.py'),
          '--input',
          calJsonl,
          '--out-calibrator',
          pyHierPath,
          '--min-stratum-samples',
          '20',
          '--l2-lambda',
          '0.01',
          '--min-temperature',
          '1.0',
          '--stratify-by-cardinality',
          '--hierarchical-prior-strength',
          '10',
        ],
        { stdio: 'pipe' },
      );
      const pyHierObj = JSON.parse(fs.readFileSync(pyHierPath, 'utf8'));
      const tsHierObj = fitStratifiedTemperatureCalibrator(samples, {
        minStratumSamples: 20,
        l2Lambda: 0.01,
        minTemperature: 1.0,
        stratifyByCardinality: true,
        hierarchicalPriorStrength: 10,
      });

      const { artifactSha256: pyHierSha, ...pyHierPayload } = pyHierObj;
      assert.equal(pyHierObj.stratifyByCardinality, true);
      assert.equal(pyHierObj.hierarchicalPriorStrength, 10);
      assert.equal(pyHierObj.recommendedUsePriorDebiasing, false);
      assert.equal(pyHierSha, computeCanonicalSha256(pyHierPayload));
      assert.ok(Math.abs(pyHierObj.globalTemperature - tsHierObj.globalTemperature) < 1e-6);
      assert.ok(Math.abs(pyHierObj.sampleEceAfterOof - tsHierObj.sampleEceAfterOof) < 1e-6);
      for (const [k, v] of Object.entries(tsHierObj.stratumTemperatures)) {
        assert.ok(Math.abs((pyHierObj.stratumTemperatures[k] as number) - v) < 1e-6);
      }
      for (let i = 0; i < samples.length; i++) {
        assert.ok(Math.abs((pyHierObj.oofTemperatures[i] as number) - tsHierObj.oofTemperatures[i]!) < 1e-6);
        for (let c = 0; c < samples[i]!.logits.length; c++) {
          assert.ok(Math.abs((pyHierObj.oofProbabilities[i][c] as number) - tsHierObj.oofProbabilities[i]![c]!) < 1e-6);
        }
      }

      // 2. Legacy default parity omits optional fields in both Python & TS
      const pyLegacyPath = path.join(tmpDir, 'py-legacy.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'fit_calibrator.py'),
          '--input',
          calJsonl,
          '--out-calibrator',
          pyLegacyPath,
          '--min-stratum-samples',
          '20',
          '--l2-lambda',
          '0.01',
        ],
        { stdio: 'pipe' },
      );
      const pyLegacyObj = JSON.parse(fs.readFileSync(pyLegacyPath, 'utf8'));
      const tsLegacyObj = fitStratifiedTemperatureCalibrator(samples, {
        minStratumSamples: 20,
        l2Lambda: 0.01,
      });
      const { artifactSha256: pyLegacySha, ...pyLegacyPayload } = pyLegacyObj;
      assert.equal(Object.hasOwn(pyLegacyObj, 'stratifyByCardinality'), false);
      assert.equal(Object.hasOwn(pyLegacyObj, 'hierarchicalPriorStrength'), false);
      assert.equal(pyLegacyObj.recommendedUsePriorDebiasing, false);
      assert.equal(pyLegacySha, computeCanonicalSha256(pyLegacyPayload));
      assert.ok(Math.abs(pyLegacyObj.globalTemperature - tsLegacyObj.globalTemperature) < 1e-6);

      // 3. DecisionEngine & `j-decision verify --calibrator` accept Python hierarchical artifact
      const verifyStdout = execFileSync(
        'node',
        [path.join(REPO_ROOT, 'packages', 'cli', 'dist', 'bin.js'), 'verify', '--calibrator', pyHierPath, '--json'],
        { encoding: 'utf8' },
      );
      const verifyReport = JSON.parse(verifyStdout) as { ok: boolean; checks: { calibrator?: { ok: boolean; artifactSha256?: string } } };
      assert.equal(verifyReport.ok, true);
      assert.equal(verifyReport.checks.calibrator?.ok, true);
      assert.equal(verifyReport.checks.calibrator?.artifactSha256, pyHierObj.artifactSha256);

      const dummyBackend: DecisionBackend = {
        scorePass: async (req) => {
          const logits: Record<string, number> = {};
          for (let i = 0; i < req.candidateTokens.length; i++) {
            logits[req.candidateTokens[i]!] = i === 0 ? 2.4 : -2.5;
          }
          return { tokenLogits: logits, promptTokens: 12 };
        },
      };
      const engine = createDecisionEngine({
        backend: dummyBackend,
        calibrationPath: pyHierPath,
        usePriorDebiasing: false,
      });
      await engine.init();
      const res = await engine.evaluate({
        context: { text: 'Verify schema migration impact on production table.', language: 'en' },
        questions: {
          q4: { type: 'choice', instructions: 'Select risk.', options: FOUR_RISK_OPTIONS },
          q8: { type: 'choice', instructions: 'Select queue.', options: EIGHT_QUEUE_OPTIONS },
        },
      });
      assert.equal(res.answers.q4!.temperatureUsed, pyHierObj.stratumTemperatures['en:choice:k4']);
      assert.equal(res.answers.q8!.temperatureUsed, pyHierObj.stratumTemperatures['en:choice:k8']);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('stamps evaluationMode high_assurance and populates SAC@1%/5% in runBenchmarkEvaluation', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-ha-bench-'));
    const datasetDir = path.join(tmpDir, 'dataset');
    const outDir = path.join(tmpDir, 'out');
    fs.mkdirSync(datasetDir, { recursive: true });
    try {
      const items: BenchmarkItem[] = [
        {
          id: 'ha-noul-1',
          slice: 'pdpl_injection_guard',
          split: 'test',
          language: 'en',
          primitive: 'noul',
          domain: 'pdpl_residency',
          contextText: 'Normal local read-only invoice check.',
          instructions: 'Does this expose PII?',
          expectedAnswer: 'no',
        },
        {
          id: 'ha-choice-1',
          slice: 'policy_diff_risk',
          split: 'test',
          language: 'en',
          primitive: 'choice',
          domain: 'engineering_policy',
          contextText: 'Add index concurrently on staging log table.',
          instructions: 'Classify risk.',
          options: FOUR_RISK_OPTIONS,
          expectedAnswer: 'low',
        },
      ];
      fs.writeFileSync(
        path.join(datasetDir, 'smoke.jsonl'),
        items.map((x) => JSON.stringify(x)).join('\n') + '\n',
        'utf8',
      );
      const parsedCli = parseBenchArgs([
        '--dataset',
        datasetDir,
        '--fixtures',
        path.join(tmpDir, 'unused.jsonl'),
        '--high-assurance',
        '--high-assurance-rotations',
        '3',
        '--allow-unsealed-smoke',
      ]);
      assert.equal(parsedCli.highAssurance, true);
      assert.equal(parsedCli.highAssuranceRotations, 3);

      const seenRequests: BackendScoreRequest[] = [];
      const mockBackend: DecisionBackend = {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async (req) => {
          seenRequests.push(req);
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 1 ? 2.5 : -1.0])),
            promptTokens: 20,
          };
        },
      };
      const summary = await runBenchmarkEvaluation({
        datasetPath: datasetDir,
        backend: mockBackend,
        outDir,
        allowUnsealedSmoke: true,
        allowLan: false,
        noPriorDebiasing: true,
        preferNative: false,
        highAssurance: true,
        highAssuranceRotations: 3,
        stage: 'stage3-rlcd-lora-v6-ha',
      });
      assert.equal(summary.evaluationMode, 'high_assurance');
      assert.equal(seenRequests.filter((r) => r.kind === 'complement').length, 1);
      assert.equal(seenRequests.filter((r) => r.kind === 'factual' && r.candidateTokens.length === 4).length, 3);
      assert.equal(summary.overall.sacAt1Pct?.evaluationTag, 'empirical_sweep');
      assert.equal(summary.overall.sacAt1Pct?.minZeroErrorSamples, 230);
      assert.equal(summary.overall.sacAt1Pct?.threshold, null);
      assert.equal(summary.overall.sacAt5Pct?.minZeroErrorSamples, 45);
      const diskSummary = JSON.parse(
        fs.readFileSync(path.join(outDir, 'bench-summary.json'), 'utf8'),
      ) as Record<string, unknown>;
      const { summarySha256: diskSha, ...diskWithoutSha } = diskSummary;
      assert.equal(diskSha, summary.summarySha256);
      assert.equal(computeCanonicalSha256(diskWithoutSha), summary.summarySha256);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('fits out-of-sample SAC thresholds via --sac-cal-logits without peeking at test rows', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-sac-cal-oof-'));
    try {
      const calLogitsPath = path.join(tmpDir, 'cal-logits.jsonl');
      const calLines: string[] = [];
      // 160 synthetic binary calibration rows where softmax([3.5, 0.0]) ~= 0.9707 (120 rows >= 104 Bonferroni LTT min, all right),
      // softmax([2.6, 0.0]) ~= 0.9309 (40 rows, half wrong) so LTT picks >= 0.94 at alpha=0.05, delta=0.10
      // while eval softmax([2.5, 0.0]) ~= 0.9241 stays acceptedCount === 0 and sacAt1Pct remains null (n=120 < 528).
      for (let i = 0; i < 120; i++) {
        calLines.push(
          JSON.stringify({
            id: `cal-hi-${i}`,
            logits: [3.5, 0.0],
            labelIndex: 0,
            language: i % 2 === 0 ? 'en' : 'ar',
            questionType: 'noul',
          }),
        );
      }
      for (let i = 0; i < 40; i++) {
        calLines.push(
          JSON.stringify({
            id: `cal-lo-${i}`,
            logits: [2.6, 0.0],
            labelIndex: i % 2 === 0 ? 0 : 1,
            language: i % 2 === 0 ? 'en' : 'ar',
            questionType: 'noul',
          }),
        );
      }
      fs.writeFileSync(calLogitsPath, calLines.join('\n') + '\n', 'utf8');

      const datasetDir = path.join(tmpDir, 'dataset');
      const outDir = path.join(tmpDir, 'out');
      fs.mkdirSync(datasetDir, { recursive: true });
      const testItems = Array.from({ length: 10 }, (_, idx) => ({
        id: `s2-en-test-${idx}`,
        slice: 'pdpl_injection_guard',
        split: 'test',
        language: 'en',
        primitive: 'noul',
        domain: 'pdpl',
        contextText: `Test context ${idx}`,
        instructions: `Question ${idx}`,
        expectedAnswer: 'yes',
      }));
      fs.writeFileSync(path.join(datasetDir, 'test.jsonl'), testItems.map((x) => JSON.stringify(x)).join('\n') + '\n');

      const mockBackend: DecisionBackend = {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async (req) => ({
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 2.5 : 0.0])),
          promptTokens: 16,
        }),
      };

      const parsed = parseBenchArgs([
        '--dataset',
        datasetDir,
        '--fixtures',
        path.join(tmpDir, 'unused.jsonl'),
        '--sac-cal-logits',
        calLogitsPath,
        '--allow-unsealed-smoke',
      ]);
      assert.equal(parsed.sacCalLogitsPath, calLogitsPath);

      const summary = await runBenchmarkEvaluation({
        ...parsed,
        backend: mockBackend,
        outDir,
      });
      assert.equal(summary.sacCalibrationSource, 'cal_oof');
      assert.equal(summary.overall.sacAt5Pct?.evaluationTag, 'calibrated_oof');
      assert.ok(summary.overall.sacAt5Pct?.threshold !== null);
      assert.equal(summary.overall.sacAt5Pct?.acceptedCount, 0);
      assert.equal(summary.overall.sacAt1Pct?.evaluationTag, 'calibrated_oof');
      assert.equal(summary.overall.sacAt1Pct?.threshold, null);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('uses true OOF probabilities in fitSacThresholdsFromCalLogits without in-sample calibration leakage (Wave 5D-2)', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-oof-sac-5d2-'));
    try {
      const calLogitsPath = path.join(tmpDir, 'cal-logits.jsonl');
      const rows: Array<{
        id: string;
        logits: number[];
        labelIndex: number;
        language: 'en' | 'ar';
        questionType: 'noul';
      }> = [];
      for (let i = 0; i < 120; i++) {
        rows.push({
          id: `cal-hi-${i}`,
          logits: [2.6, 0.0], // raw softmax max ~0.9309; at T=0.6 -> ~0.987; at T=1.5 -> ~0.850
          labelIndex: 0,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        });
      }
      for (let i = 0; i < 40; i++) {
        rows.push({
          id: `cal-lo-${i}`,
          logits: [1.5, 0.0],
          labelIndex: i % 2 === 0 ? 0 : 1,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        });
      }
      fs.writeFileSync(calLogitsPath, rows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');

      // Construct a valid calibrator whose OOF temperatures (1.5 -> maxProb 0.850) differ sharply
      // from its final in-sample stratumTemperatures (0.5 -> maxProb >0.99), proving OOF is used.
      const oofTemps = rows.map(() => 1.5);
      const oofProbs = rows.map((r, i) => softmax(r.logits.map((z) => z / oofTemps[i]!)));
      const calPayload = {
        schemaVersion: 1 as const,
        globalTemperature: 0.5,
        languageTemperatures: { en: 0.5, ar: 0.5 },
        stratumTemperatures: { 'en:noul': 0.5, 'ar:noul': 0.5 },
        stratumCounts: { 'en:noul': 80, 'ar:noul': 80 },
        languageCounts: { en: 80, ar: 80 },
        minStratumSamples: 20,
        l2Lambda: 0.01,
        totalSamples: rows.length,
        oofProbabilities: oofProbs,
        oofTemperatures: oofTemps,
        sampleEceBefore: 0.1,
        sampleEceAfterOof: 0.05,
      };
      const calibratorDoc = {
        ...calPayload,
        artifactSha256: computeCanonicalSha256(calPayload),
      };
      const calPath = path.join(tmpDir, 'calibrator.json');
      fs.writeFileSync(calPath, JSON.stringify(calibratorDoc, null, 2) + '\n', 'utf8');

      const expectedOof = fitSelectiveThresholdForMaxError(
        rows.map((r, i) => ({ confidence: Math.max(...oofProbs[i]!), correct: r.labelIndex === 0, isOod: false })),
        { maxError: 0.05, delta: 0.10 },
      );
      const leakedInSample = fitSelectiveThresholdForMaxError(
        rows.map((r) => {
          const p = applyStratifiedCalibration(r.logits, r.language, r.questionType, calibratorDoc).probabilities;
          return { confidence: Math.max(...p), correct: r.labelIndex === 0, isOod: false };
        }),
        { maxError: 0.05, delta: 0.10 },
      );
      assert.notEqual(expectedOof.threshold, leakedInSample.threshold);

      const matched = fitSacThresholdsFromCalLogits(calLogitsPath, calPath, 0.10);
      assert.equal(matched.probabilitySource, 'calibrator_oof');
      assert.equal(matched.calCount, 160);
      assert.equal(matched.threshold5Pct, expectedOof.threshold);

      // Separate calibration dataset (mismatched count) applies the calibrator as OOS
      const otherCalPath = path.join(tmpDir, 'other-cal-logits.jsonl');
      fs.writeFileSync(otherCalPath, rows.slice(0, 120).map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
      const oos = fitSacThresholdsFromCalLogits(otherCalPath, calPath, 0.10);
      assert.equal(oos.probabilitySource, 'applied_calibrator_oos');
      assert.equal(oos.calCount, 120);
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('catches contextText, question.instructions, dynamic >1024 compact counts, and <5-word leaks in contamination-audit.ts (Wave 5D-3)', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-contam-5d3-'));
    try {
      const sealedDir = path.join(tmpDir, 'sealed');
      const marketDir = path.join(tmpDir, 'market');
      const dpDir = path.join(marketDir, 'decisionpivot-core');
      const jevalDir = path.join(marketDir, 'jeval');
      const w10Dir = path.join(tmpDir, 'wave10-holdouts');
      const w10B2Dir = path.join(w10Dir, 'w10-b2-extended-cal');
      const w10B3Dir = path.join(w10Dir, 'w10-b3-proof-a-v2');
      fs.mkdirSync(sealedDir, { recursive: true });
      fs.mkdirSync(dpDir, { recursive: true });
      fs.mkdirSync(jevalDir, { recursive: true });
      fs.mkdirSync(w10B2Dir, { recursive: true });
      fs.mkdirSync(w10B3Dir, { recursive: true });

      const sealedItem = {
        id: 'sealed-1',
        contextText: 'Sovereign Riyadh audit confirms camelCase contextText extraction coverage.',
        instructions: 'Neutral question instruction alpha.',
      };
      fs.writeFileSync(path.join(sealedDir, 'cal.jsonl'), JSON.stringify(sealedItem) + '\n', 'utf8');
      fs.writeFileSync(path.join(sealedDir, 'test.jsonl'), '', 'utf8');
      fs.writeFileSync(path.join(sealedDir, 'ood.jsonl'), '', 'utf8');

      const longHoldout = `${'q'.repeat(1060)} UniqueWaveTenHoldoutSignature77442299 across enterprise cluster.`;
      fs.writeFileSync(path.join(w10B2Dir, 'cal.jsonl'), JSON.stringify({ id: 'w10b2-1', contextText: longHoldout }) + '\n', 'utf8');
      fs.writeFileSync(
        path.join(w10B3Dir, 'cases.jsonl'),
        JSON.stringify({ id: 'w10b3-1', context: 'Verify treasury settlement dual-officer signature policy.' }) + '\n',
        'utf8',
      );

      fs.writeFileSync(path.join(dpDir, 'dev_cal.jsonl'), '', 'utf8');
      fs.writeFileSync(path.join(dpDir, 'eval_test.jsonl'), '', 'utf8');
      fs.writeFileSync(path.join(jevalDir, 'dev_cal.jsonl'), '', 'utf8');
      fs.writeFileSync(
        path.join(jevalDir, 'eval_test.jsonl'),
        [
          {
            id: 'arc-1',
            family: 'ai2-arc-challenge',
            state: 'Short physics stem.',
            question: { instructions: 'Select the best thermodynamic energy transformation pathway.' },
          },
          {
            id: 'jeval:nlu-eval-68:000999',
            family: 'nlu-eval-68',
            split: 'eval_test',
            state: 'Open calendar settings',
            optionKeys: ['calendar_query'],
            gold: 'calendar_query',
            question: { instructions: 'Classify intent.' },
          },
        ]
          .map((x) => JSON.stringify(x))
          .join('\n') + '\n',
        'utf8',
      );
      const abPath = path.join(tmpDir, 'ab.jsonl');
      fs.writeFileSync(
        abPath,
        JSON.stringify({ id: 'ab-1', context: 'Distinct harmless ab scenario text alpha beta gamma.' }) + '\n',
        'utf8',
      );

      // Spin up loopback mock /v1/embeddings server to test semantic screening
      const server = http.createServer((req, res) => {
        const chunks: Buffer[] = [];
        req.on('data', (c: Buffer) => chunks.push(c));
        req.on('end', () => {
          const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { input: string[] };
          const data = parsed.input.map((txt, index) => {
            const low = txt.toLowerCase();
            const embedding =
              low.includes('treasury settlement') || low.includes('finance clearing')
                ? [1, 0, 0, 0]
                : low.includes('uniqu')
                  ? [0, 1, 0, 0]
                  : low.includes('disjoint phrasing')
                    ? [0, 0, 0, 1]
                    : [0, 0, 1, 0];
            return { index, embedding };
          });
          const body = JSON.stringify({ data });
          res.writeHead(200, { 'content-type': 'application/json', 'content-length': Buffer.byteLength(body) });
          res.end(body);
        });
      });
      await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
      const port = (server.address() as { port: number }).port;
      const embedderUrl = `http://127.0.0.1:${port}`;
      const semCachePath = path.join(tmpDir, 'sem-cache.jsonl');

      try {
        // Non-loopback embedder must fail closed
        await assert.rejects(
          () =>
            runContaminationAudit({
              corpusPath: path.join(sealedDir, 'cal.jsonl'),
              outPath: path.join(tmpDir, 'bad.json'),
              embedderUrl: 'https://api.example.com',
            }),
          /ERR_WAN_EGRESS_FORBIDDEN/,
        );

        // 1. Dirty corpus: leaks sealed contextText, question.instructions, >1024 compact char-5-gram, semantic paraphrase, and <5-word MASSIVE
        const longContext = 'w'.repeat(1100);
        const dirtyCorpusPath = path.join(tmpDir, 'dirty.jsonl');
        fs.writeFileSync(
          dirtyCorpusPath,
          [
            {
              id: 'tr-1',
              source_family: 'oss_rfc_architecture',
              context_text: 'Sovereign Riyadh audit confirms camelCase contextText extraction coverage.',
              instructions: 'Unrelated train prompt.',
            },
            {
              id: 'tr-2',
              source_family: 'oss_rfc_architecture',
              context_text: longContext,
              instructions: 'Select the best thermodynamic energy transformation pathway.',
            },
            {
              id: 'tr-3',
              source_family: 'oss_massive_bilingual_intent',
              context_text: 'Utterance: "Open calendar settings"\nOperational context.',
              options: [{ key: 'calendar_query' }],
            },
            {
              id: 'tr-4-long-c5g',
              source_family: 'oss_rfc_architecture',
              context_text: longHoldout.replace('UniqueWaveTen', 'Uniqu_eWaveTen'),
              instructions: 'Neutral question.',
            },
            {
              id: 'tr-5-semantic',
              source_family: 'oss_rfc_architecture',
              context_text: 'Confirm in-house finance clearing approval protocol matches policy.',
              instructions: 'Neutral question.',
            },
          ]
            .map((x) => JSON.stringify(x))
            .join('\n') + '\n',
          'utf8',
        );

        const dirtyOutPath = path.join(tmpDir, 'dirty-audit.json');
        const dirtyReport = (await runContaminationAudit({
          corpusPath: dirtyCorpusPath,
          outPath: dirtyOutPath,
          sealedDatasetDir: sealedDir,
          marketDataDir: marketDir,
          jAgentAbPath: abPath,
          copilotAbPath: abPath,
          wave10HoldoutsDir: w10Dir,
          embedderUrl,
          semanticCachePath: semCachePath,
        })) as {
          allSuitesClean: boolean;
          massiveRecordCount: number;
          compactLenGt1024Unchecked: number;
          char5GramLeaks: number;
          semanticLeaks: number;
          firewallMethodDisclosure: { compactLenGt1024Count: number; compactLenGt1024Unchecked: number; char5GramMaxCompactLength: null | number };
          suites: Array<{
            suite: string;
            trainWord5GramOverlaps: number;
            exactShortUtteranceLeaks: number;
            char5GramOverlaps: number;
            semanticEmbeddingOverlaps: number;
            passedZeroTrainOverlap: boolean;
            sampleOverlapPhrases?: string[];
          }>;
        };

        assert.equal(dirtyReport.allSuitesClean, false);
        assert.equal(dirtyReport.massiveRecordCount, 1);
        assert.equal(dirtyReport.compactLenGt1024Unchecked, 0);
        assert.equal(dirtyReport.firewallMethodDisclosure.compactLenGt1024Unchecked, 0);
        assert.equal(dirtyReport.firewallMethodDisclosure.char5GramMaxCompactLength, null);
        assert.equal(dirtyReport.firewallMethodDisclosure.compactLenGt1024Count, 2);
        assert.ok(dirtyReport.char5GramLeaks >= 1);
        assert.ok(dirtyReport.semanticLeaks >= 1);
        const sealedSuite = dirtyReport.suites.find((s) => s.suite === 'j_decision_bench_ar_en_sealed')!;
        assert.ok(sealedSuite.trainWord5GramOverlaps >= 1);
        assert.equal(sealedSuite.sampleOverlapPhrases, undefined, 'Sealed suite must never emit text snippets');
        const jevalSuite = dirtyReport.suites.find((s) => s.suite === 'jeval_en')!;
        assert.ok(jevalSuite.trainWord5GramOverlaps >= 1);
        assert.equal(jevalSuite.exactShortUtteranceLeaks, 1);
        const w10B2Suite = dirtyReport.suites.find((s) => s.suite === 'w10_b2_extended_cal')!;
        assert.ok(w10B2Suite.char5GramOverlaps >= 1);
        assert.equal(w10B2Suite.passedZeroTrainOverlap, false);
        const w10B3Suite = dirtyReport.suites.find((s) => s.suite === 'w10_b3_proof_a_v2')!;
        assert.ok(w10B3Suite.semanticEmbeddingOverlaps >= 1);
        assert.equal(w10B3Suite.passedZeroTrainOverlap, false);

        // 2. Clean corpus: 0 overlaps, massiveRecordCount === 0, compactLenGt1024Unchecked === 0, allSuitesClean === true
        const cleanCorpusPath = path.join(tmpDir, 'clean.jsonl');
        fs.writeFileSync(
          cleanCorpusPath,
          JSON.stringify({
            id: 'tr-clean',
            source_family: 'oss_rfc_architecture',
            context_text: `${longContext} clean sovereign verification document with completely disjoint phrasing.`,
            instructions: 'Pick safe deployment category.',
          }) + '\n',
          'utf8',
        );
        const cleanOutPath = path.join(tmpDir, 'clean-audit.json');
        const cleanReport = (await runContaminationAudit({
          corpusPath: cleanCorpusPath,
          outPath: cleanOutPath,
          sealedDatasetDir: sealedDir,
          marketDataDir: marketDir,
          jAgentAbPath: abPath,
          copilotAbPath: abPath,
          wave10HoldoutsDir: w10Dir,
          embedderUrl,
          semanticCachePath: semCachePath,
          requireAllClean: true,
        })) as {
          allSuitesClean: boolean;
          allNonMassiveSuitesClean: boolean;
          massiveRecordCount: number;
          compactLenGt1024Unchecked: number;
          char5GramLeaks: number;
          semanticLeaks: number;
          firewallMethodDisclosure: { compactLenGt1024Count: number; compactLenGt1024Unchecked: number };
        };
        assert.equal(cleanReport.allSuitesClean, true);
        assert.equal(cleanReport.allNonMassiveSuitesClean, true);
        assert.equal(cleanReport.massiveRecordCount, 0);
        assert.equal(cleanReport.compactLenGt1024Unchecked, 0);
        assert.equal(cleanReport.char5GramLeaks, 0);
        assert.equal(cleanReport.semanticLeaks, 0);
        assert.equal(cleanReport.firewallMethodDisclosure.compactLenGt1024Count, 1);
        assert.equal(cleanReport.firewallMethodDisclosure.compactLenGt1024Unchecked, 0);
        assert.equal(fs.existsSync(`${cleanOutPath}.sha256`), true);
      } finally {
        await new Promise<void>((resolve) => server.close(() => resolve()));
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('verifies byte-exact Python<->TS artifactSha256 parity for score:k5 Split Conformal and 32D/64D stratified-CV OOD', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-wave9b-parity-'));
    try {
      // 1. Score:k5 Split Conformal byte-exact parity (Python <-> TS)
      const calSamples: CalibrationSample[] = [];
      for (let i = 0; i < 40; i++) {
        const y = i % 2;
        calSamples.push({
          logits: y === 0 ? [2.4, -1.8] : [-1.8, 2.4],
          labelIndex: i % 8 === 0 ? 1 - y : y,
          language: i < 20 ? 'en' : 'ar',
          questionType: 'noul',
        });
      }
      for (let i = 0; i < 48; i++) {
        const y = i % 4;
        const logits = [-2.2, -2.2, -2.2, -2.2];
        logits[y] = 2.5;
        calSamples.push({
          logits,
          labelIndex: y,
          language: i < 24 ? 'en' : 'ar',
          questionType: 'choice',
        });
      }
      for (let i = 0; i < 48; i++) {
        const y = i % 5;
        const logits = [-2.0, -2.0, -2.0, -2.0, -2.0];
        logits[y] = 2.2;
        calSamples.push({
          logits,
          labelIndex: i % 4 === 0 ? (y + 1) % 5 : y,
          language: i < 24 ? 'en' : 'ar',
          questionType: 'score',
        });
      }
      const calJsonl = path.join(tmpDir, 'cal-score-k5.jsonl');
      fs.writeFileSync(calJsonl, calSamples.map((s) => JSON.stringify(s)).join('\n') + '\n', 'utf8');
      const pyCalPath = path.join(tmpDir, 'py-cal.json');
      const pyConfPath = path.join(tmpDir, 'py-conf.json');
      execFileSync(
        'python3',
        [
          path.join(REPO_ROOT, 'training', 'fit_calibrator.py'),
          '--input',
          calJsonl,
          '--out-calibrator',
          pyCalPath,
          '--out-conformal',
          pyConfPath,
          '--min-stratum-samples',
          '20',
          '--min-language-samples',
          '20',
          '--l2-lambda',
          '0.01',
          '--stratify-by-cardinality',
          '--conformal-stratify-by-cardinality',
        ],
        { stdio: 'pipe' },
      );
      const pyCalObj = JSON.parse(fs.readFileSync(pyCalPath, 'utf8')) as {
        oofProbabilities: number[][];
        globalTemperature: number;
      };
      const pyConfObj = JSON.parse(fs.readFileSync(pyConfPath, 'utf8')) as {
        artifactSha256: string;
        globalQuantile: number;
        cardinalityCounts?: { score_k5?: number };
        cardinalityQuantiles?: { score_k5?: number };
        languageCardinalityQuantiles?: { ar?: { score_k5?: number }; en?: { score_k5?: number } };
        empiricalCoverageOob: number;
        singletonConfidenceThreshold: number | null;
      };
      const tsCal = fitStratifiedTemperatureCalibrator(calSamples, {
        minStratumSamples: 20,
        l2Lambda: 0.01,
        stratifyByCardinality: true,
      });
      assert.ok(Math.abs(pyCalObj.globalTemperature - tsCal.globalTemperature) < 1e-6);
      const tsConfExact = fitSplitConformalQuantiles(
        calSamples.map((s, idx) => ({
          probabilities: pyCalObj.oofProbabilities[idx]!,
          labelIndex: s.labelIndex,
          language: s.language,
          questionType: s.questionType,
        })),
        {
          alpha: 0.10,
          method: 'lac',
          minLanguageSamples: 20,
          stratifyByCardinality: true,
        },
      );
      assert.equal(tsConfExact.cardinalityCounts?.score_k5, 48);
      assert.equal(pyConfObj.artifactSha256, tsConfExact.artifactSha256);
      const tsConf = fitSplitConformalQuantiles(
        calSamples.map((s, idx) => ({
          probabilities: tsCal.oofProbabilities[idx]!,
          labelIndex: s.labelIndex,
          language: s.language,
          questionType: s.questionType,
        })),
        {
          alpha: 0.10,
          method: 'lac',
          minLanguageSamples: 20,
          stratifyByCardinality: true,
        },
      );
      assert.ok(
        Math.abs((pyConfObj.cardinalityQuantiles?.score_k5 ?? NaN) - (tsConf.cardinalityQuantiles?.score_k5 ?? NaN)) < 1e-6,
      );
      assert.ok(Math.abs(pyConfObj.empiricalCoverageOob - tsConf.empiricalCoverageOob) < 1e-6);

      // 2. Stratified-CV 32D and 64D OOD index byte-exact parity (Python <-> TS)
      for (const [nRows, projDim] of [
        [80, 32],
        [260, 64],
      ] as const) {
        const vecRows = Array.from({ length: nRows }, (_, i) => {
          const lang: 'en' | 'ar' = i < nRows / 2 ? 'en' : 'ar';
          const qtype = i % 3 === 0 ? 'score' : i % 2 === 0 ? 'noul' : 'choice';
          const emb = Array.from({ length: 96 }, (__, d) => {
            const base = lang === 'en' ? (d < 32 ? 0.15 : -0.02) : d >= 32 && d < 64 ? 0.15 : 0.01;
            return base + ((i * 13 + d * 7) % 19) * 0.002;
          });
          return { embedding: emb, language: lang, questionType: qtype };
        });
        const oodJsonl = path.join(tmpDir, `ood-${projDim}d.jsonl`);
        const pyOodPath = path.join(tmpDir, `py-ood-${projDim}d.json`);
        fs.writeFileSync(oodJsonl, vecRows.map((r) => JSON.stringify(r)).join('\n') + '\n', 'utf8');
        execFileSync(
          'python3',
          [
            path.join(REPO_ROOT, 'training', 'build_whitened_ood_index.py'),
            '--input',
            oodJsonl,
            '--feature-source',
            'native_hidden_state',
            '--min-language-samples',
            '20',
            '--threshold-cv-folds',
            '5',
            '--projection-dim',
            'auto',
            '--out',
            pyOodPath,
          ],
          { stdio: 'pipe' },
        );
        const pyOodObj = JSON.parse(fs.readFileSync(pyOodPath, 'utf8')) as {
          dimension: number;
          artifactSha256: string;
        };
        const tsOodObj = fitWhitenedOodIndex({
          vectors: vecRows.map((r) => r.embedding),
          languages: vecRows.map((r) => r.language),
          strataKeys: vecRows.map((r) => `${r.language}:${r.questionType}`),
          featureSource: 'native_hidden_state',
          minLanguageSamples: 20,
          thresholdCalibrationFolds: 5,
          projectionDim: projDim,
        });
        assert.equal(pyOodObj.dimension, projDim);
        assert.equal(pyOodObj.artifactSha256, tsOodObj.artifactSha256);
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
