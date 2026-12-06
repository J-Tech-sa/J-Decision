import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import {
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
} from '@j-tech-sa/decision';
import { ShadowOverrideLogger } from '@j-tech-sa/decision-taac';
import { runCalibrateCommand, runCli, runValidateCalCommand } from '../src/index.ts';

function captureIo() {
  let stdout = '';
  let stderr = '';
  return {
    io: {
      stdout: (s: string) => {
        stdout += s;
      },
      stderr: (s: string) => {
        stderr += s;
      },
    },
    getStdout: () => stdout,
    getStderr: () => stderr,
  };
}

describe('Wave 8D CLI: j-decision validate-cal, calibrate --dry-run, and --checkpoint / --resume', () => {
  it('validates calibration JSONL offline via j-decision validate-cal and calibrate --dry-run', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave8d-valcal-'));
    try {
      // Valid 24-row bilingual dataset
      const goodRows = Array.from({ length: 24 }, (_, i) =>
        JSON.stringify({
          id: `row-${i}`,
          language: i % 2 === 0 ? 'en' : 'ar',
          type: 'noul',
          contextText: i % 2 === 0 ? `Invoice review sample ${i}` : `مراجعة فاتورة رقم ${i}`,
          instructions: i % 2 === 0 ? 'Approve?' : 'هل توافق؟',
          logits: i % 3 === 0 ? [-1.5, 2.5] : [2.4, -1.2],
          labelIndex: i % 3 === 0 ? 1 : 0,
        }),
      ).join('\n');
      const goodPath = path.join(dir, 'good.jsonl');
      await fs.writeFile(goodPath, `${goodRows}\n`, 'utf8');

      const capGood = captureIo();
      const exitOk = await runCli(['validate-cal', '--input', goodPath, '--json'], capGood.io);
      assert.equal(exitOk, 0);
      const parsedGood = JSON.parse(capGood.getStdout()) as {
        ok: boolean;
        validRows: number;
        byLanguage: { en: number; ar: number };
        warningCount: number;
      };
      assert.equal(parsedGood.ok, true);
      assert.equal(parsedGood.validRows, 24);
      assert.equal(parsedGood.byLanguage.en, 12);
      assert.equal(parsedGood.byLanguage.ar, 12);
      // Small-N warning (< 104 for Bonferroni SAC@5%) emitted
      assert.ok(parsedGood.warningCount >= 1);

      // --strict turns small-N warning into exit 1
      const capStrict = captureIo();
      const strictRes = await runValidateCalCommand([goodPath, '--strict', '--json'], capStrict.io);
      assert.equal(strictRes.exitCode, 1);

      // Invalid dataset (out-of-bounds labelIndex + mismatched vector dim) -> exit 1
      const badPath = path.join(dir, 'bad.jsonl');
      await fs.writeFile(
        badPath,
        [
          JSON.stringify({
            id: 'ok1',
            language: 'en',
            type: 'noul',
            contextText: 'Good row',
            logits: [1, -1],
            labelIndex: 0,
            vector: [0.1, 0.2, 0.3],
          }),
          JSON.stringify({
            id: 'bad1',
            language: 'en',
            type: 'noul',
            contextText: 'Out of bounds label',
            logits: [1, -1],
            labelIndex: 5,
            vector: [0.1, 0.2],
          }),
        ].join('\n') + '\n',
        'utf8',
      );
      const capBad = captureIo();
      const exitBad = await runCli(['validate-cal', '--input', badPath, '--min-samples', '1', '--json'], capBad.io);
      assert.equal(exitBad, 1);
      const parsedBad = JSON.parse(capBad.getStdout()) as { errorCount: number };
      assert.ok(parsedBad.errorCount >= 2);

      // calibrate --dry-run succeeds offline without writing output files
      const outCal = path.join(dir, 'should-not-exist-cal.json');
      const capDry = captureIo();
      const dryRes = await runCalibrateCommand(
        ['--input', goodPath, '--out-calibrator', outCal, '--dry-run', '--json'],
        capDry.io,
      );
      assert.equal(dryRes.dryRun, true);
      assert.equal(dryRes.sampleCount, 24);
      await assert.rejects(() => fs.access(outCal));
    } finally {
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it('checkpoints live scored calibration rows to JSONL and resumes cleanly skipping completed rows (ignoring truncated tail)', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave8d-ckpt-'));
    let completionCalls = 0;
    let failAfterCalls = 5;

    const srv = http.createServer((req, res) => {
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: [{ id: 'google/gemma-4-E4B-it' }] }));
        return;
      }
      if (req.url === '/v1/decisions') {
        res.writeHead(404);
        res.end();
        return;
      }
      const chunks: Buffer[] = [];
      req.on('data', (c: Buffer) => chunks.push(c));
      req.on('end', () => {
        completionCalls += 1;
        if (completionCalls > failAfterCalls) {
          res.writeHead(500, { 'Content-Type': 'application/json' });
          res.end(JSON.stringify({ error: 'simulated mid-run crash' }));
          return;
        }
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            content: 'Y',
            tokens_evaluated: 12,
            completion_probabilities: [
              {
                token: 'Y',
                top_probs: [
                  { token: 'Y', prob: 0.85 },
                  { token: 'N', prob: 0.15 },
                ],
              },
            ],
          }),
        );
      });
    });
    await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
    const port = (srv.address() as { port: number }).port;

    try {
      const dsPath = path.join(dir, 'live-cal.jsonl');
      const ckptPath = path.join(dir, 'scores.ckpt.jsonl');
      const rows = Array.from({ length: 12 }, (_, i) =>
        JSON.stringify({
          id: `live-${i}`,
          language: i % 2 === 0 ? 'en' : 'ar',
          type: 'noul',
          contextText: i % 2 === 0 ? `Live case ${i}` : `حالة حية ${i}`,
          instructions: 'Approve?',
          expectedAnswer: i % 3 === 0 ? 'no' : 'yes',
        }),
      ).join('\n');
      await fs.writeFile(dsPath, `${rows}\n`, 'utf8');

      // Pass 1: crash after 5 scored rows with concurrency=1 -> 5 rows durably checkpointed
      await assert.rejects(() =>
        runCalibrateCommand(
          [
            '--input',
            dsPath,
            '--url',
            `http://127.0.0.1:${port}`,
            '--model-id',
            'google/gemma-4-E4B-it',
            '--no-prior-debiasing',
            '--concurrency',
            '1',
            '--checkpoint',
            ckptPath,
            '--num-folds',
            '2',
            '--min-stratum-samples',
            '2',
            '--min-language-samples',
            '2',
            '--min-ood-language-samples',
            '2',
          ],
          captureIo().io,
        ),
      );

      // Append a simulated truncated JSON fragment to checkpoint tail (power loss mid-write)
      await fs.appendFile(ckptPath, '{"rowKey":"partial-corrupt', 'utf8');

      // Pass 2: backend recovers; --resume loads the 5 completed rows and scores ONLY the remaining 7!
      completionCalls = 0;
      failAfterCalls = 100;
      const cap2 = captureIo();
      const resumed = await runCalibrateCommand(
        [
          '--input',
          dsPath,
          '--url',
          `http://127.0.0.1:${port}`,
          '--model-id',
          'google/gemma-4-E4B-it',
          '--no-prior-debiasing',
          '--concurrency',
          '1',
          '--checkpoint',
          ckptPath,
          '--resume',
          '--num-folds',
          '2',
          '--min-stratum-samples',
          '2',
          '--min-language-samples',
          '2',
          '--min-ood-language-samples',
          '2',
          '--json',
        ],
        cap2.io,
      );

      assert.equal(resumed.ok, true);
      assert.equal(resumed.sampleCount, 12);
      assert.equal(resumed.resumedRowCount, 5);
      assert.equal(completionCalls, 7, 'Should score ONLY the 7 uncheckpointed rows on --resume');
    } finally {
      await new Promise<void>((resolve) => srv.close(() => resolve()));
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it('Wave 8E: calibrate --disjoint-conformal-split fits temperature & conformal on strictly disjoint halves and reports decoupled control layers', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdec-w8e-disjoint-'));
    try {
      const dsPath = path.join(dir, 'cal-disjoint.jsonl');
      const rows = Array.from({ length: 24 }, (_, i) =>
        JSON.stringify({
          id: `d-${i}`,
          language: i % 2 === 0 ? 'en' : 'ar',
          type: 'noul',
          contextText: i % 2 === 0 ? `Invoice review ${i}` : `مراجعة الفاتورة ${i}`,
          logits: i % 4 === 0 ? [-1.1, 2.2] : [2.4, -1.5],
          labelIndex: i % 4 === 0 ? 1 : 0,
        }),
      ).join('\n');
      await fs.writeFile(dsPath, `${rows}\n`, 'utf8');

      const cap = captureIo();
      const res = await runCalibrateCommand(
        [
          '--input',
          dsPath,
          '--disjoint-conformal-split',
          '--conformal-split-fraction',
          '0.5',
          '--conformal-split-seed',
          '42',
          '--selection-metric',
          'nll_brier',
          '--num-folds',
          '3',
          '--min-stratum-samples',
          '4',
          '--min-language-samples',
          '4',
          '--min-ood-language-samples',
          '4',
          '--json',
        ],
        cap.io,
      );

      assert.equal(res.ok, true);
      assert.equal(res.calibratorSelectionMetric, 'nll_brier');
      assert.equal(res.calibrationConformalSplit?.mode, 'disjoint');
      assert.equal(res.calibrationConformalSplit?.calibrationSamples, 12);
      assert.equal(res.calibrationConformalSplit?.conformalSamples, 12);
      assert.equal(res.calibrator.totalSamples, 12);
      assert.equal(res.conformal.totalSamples, 12);
      assert.equal(res.decisionLayerControls?.conformalAlpha, 0.1);
      assert.equal(res.decisionLayerControls?.operationalMinAllowConfidence.standard, 0.85);
      assert.equal(res.decisionLayerControls?.operationalMinAllowConfidence.strict, 0.94);
      assert.equal(res.decisionLayerControls?.lttControlMode, 'bonferroni_clopper_pearson');
    } finally {
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it('calibrate --from-overrides unwraps Wave 8A signed v2 SIEM logs, supports --dry-run, and invalidates --checkpoint on model/template change', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'jdec-w8d-v2-overrides-'));
    await fs.chmod(dir, 0o700);
    try {
      const logPath = path.join(dir, 'signed-siem.jsonl');
      const logger = new ShadowOverrideLogger({
        filePath: logPath,
        mode: 'redact',
        hashSalt: 'v1:wave8d-override-unwrap-salt-0123456789abcdef',
        signingKey: {
          keyId: 'k1',
          sigAlg: 'hmac-sha256',
          key: 'wave8d-override-hmac-key-0123456789abcdef',
        },
      });
      await logger.append({
        eventKind: 'verdict_audit',
        requestSha256: '1'.repeat(64),
        questionId: 'q_audit_only',
        language: 'en',
        domain: 'banking',
        contextSnippet: 'Audit-only event should be skipped',
        modelTopOption: 'no',
        humanSelectedOption: 'no',
      });
      await logger.rotateSigningKey(
        {
          keyId: 'k2',
          sigAlg: 'hmac-sha256',
          key: 'wave8d-override-hmac-key-k2-fedcba9876543210',
        },
        'test_rotation',
      );
      for (let i = 0; i < 12; i += 1) {
        await logger.append({
          eventKind: i % 3 === 0 ? 'human_override' : 'human_confirmed',
          requestSha256: `${(i + 2).toString(16).padStart(2, '0')}`.repeat(32),
          questionId: `q-${i}`,
          questionType: 'noul',
          optionKeys: ['yes', 'no'],
          debiasedLogits: i % 2 === 0 ? [2.1, -1.7] : [-1.8, 2.3],
          language: i % 2 === 0 ? 'en' : 'ar',
          domain: 'banking',
          contextSnippet: i % 2 === 0 ? `Wire review ${i}` : `مراجعة تحويل ${i}`,
          modelTopOption: i % 2 === 0 ? 'yes' : 'no',
          humanSelectedOption: i % 3 === 0 ? (i % 2 === 0 ? 'no' : 'yes') : (i % 2 === 0 ? 'yes' : 'no'),
        });
      }

      // 1. --from-overrides --dry-run must validate signed v2 logs without writing outputs
      const outCalDry = path.join(dir, 'should-not-exist-cal.json');
      const capDry = captureIo();
      const dryRes = await runCalibrateCommand(
        ['--from-overrides', logPath, '--dry-run', '--out-calibrator', outCalDry, '--json'],
        capDry.io,
      );
      assert.equal(dryRes.ok, true);
      assert.equal(dryRes.sampleCount, 12);
      await assert.rejects(() => fs.stat(outCalDry));

      // 2. Full calibration from signed v2 SIEM logs succeeds and skips verdict_audit + chain_key_rotation
      const capFull = captureIo();
      const fullRes = await runCalibrateCommand(
        [
          '--from-overrides',
          logPath,
          '--num-folds',
          '2',
          '--min-stratum-samples',
          '2',
          '--min-language-samples',
          '2',
          '--min-ood-language-samples',
          '2',
          '--json',
        ],
        capFull.io,
      );
      assert.equal(fullRes.ok, true);
      assert.equal(fullRes.sampleCount, 12);
      assert.equal(fullRes.overrideSummary?.humanConfirmedCount, 8);
      assert.equal(fullRes.overrideSummary?.humanOverrideCount, 4);

      // 3. --checkpoint --resume invalidates stale cached rows when --model-id changes
      let serverCalls = 0;
      const srv = http.createServer((req, res) => {
        if (req.url === '/v1/decisions') {
          res.writeHead(404);
          res.end();
          return;
        }
        req.resume();
        req.on('end', () => {
          serverCalls += 1;
          res.writeHead(200, { 'Content-Type': 'application/json' });
          res.end(
            JSON.stringify({
              content: 'Y',
              completion_probabilities: [
                {
                  content: 'Y',
                  top_probs: [
                    { token: 'Y', prob: 0.85 },
                    { token: 'N', prob: 0.15 },
                  ],
                },
              ],
            }),
          );
        });
      });
      await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
      const port = (srv.address() as { port: number }).port;
      try {
        const dsPath = path.join(dir, 'live-ds.jsonl');
        const rows = Array.from({ length: 6 }, (_, i) =>
          JSON.stringify({
            id: `m-${i}`,
            language: i % 2 === 0 ? 'en' : 'ar',
            type: 'noul',
            contextText: i % 2 === 0 ? `Check ${i}` : `فحص ${i}`,
            labelIndex: i % 2 === 0 ? 0 : 1,
          }),
        ).join('\n');
        await fs.writeFile(dsPath, `${rows}\n`, 'utf8');
        const ckptPath = path.join(dir, 'model-ckpt.jsonl');

        await runCalibrateCommand(
          [
            '--input',
            dsPath,
            '--url',
            `http://127.0.0.1:${port}`,
            '--model-id',
            'google/gemma-4-E4B-it',
            '--no-prior-debiasing',
            '--concurrency',
            '1',
            '--checkpoint',
            ckptPath,
            '--num-folds',
            '2',
            '--min-stratum-samples',
            '2',
            '--min-language-samples',
            '2',
            '--min-ood-language-samples',
            '2',
          ],
          captureIo().io,
        );
        assert.equal(serverCalls, 6);

        // Resuming with a DIFFERENT --model-id must NOT reuse stale cached logits
        serverCalls = 0;
        const switched = await runCalibrateCommand(
          [
            '--input',
            dsPath,
            '--url',
            `http://127.0.0.1:${port}`,
            '--model-id',
            'google/gemma-4-12b-it',
            '--no-prior-debiasing',
            '--concurrency',
            '1',
            '--checkpoint',
            ckptPath,
            '--resume',
            '--num-folds',
            '2',
            '--min-stratum-samples',
            '2',
            '--min-language-samples',
            '2',
            '--min-ood-language-samples',
            '2',
          ],
          captureIo().io,
        );
        assert.equal(switched.resumedRowCount ?? 0, 0);
        assert.equal(serverCalls, 6, 'Switching --model-id must re-score all rows instead of reusing stale checkpoint');
      } finally {
        await new Promise<void>((resolve) => srv.close(() => resolve()));
      }
    } finally {
      await fs.rm(dir, { recursive: true, force: true });
    }
  });

  it('Wave E1: decouples --objective/--min-temperature from auto-select, rejects minTemperature < 0.15, and fails validate-cal --strict on degenerate artifacts', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-wave-e1-cli-'));
    try {
      const dsPath = path.join(dir, 'cal.jsonl');
      const calLines: string[] = [];
      for (let i = 0; i < 40; i++) {
        const err = i % 5 === 0;
        calLines.push(
          JSON.stringify({
            id: `e1-${i}`,
            language: i % 2 === 0 ? 'en' : 'ar',
            type: 'noul',
            logits: err ? [1.2, 0.2] : [2.8, 0.1],
            labelIndex: err ? 1 : 0,
            contextText: `Audit clause #${i} in contract`,
          }),
        );
      }
      await fs.writeFile(dsPath, `${calLines.join('\n')}\n`, 'utf8');

      // 1. Passing --objective nll_brier + --min-temperature 0.70 must NOT disable OOF auto-selection
      const autoCalOut = path.join(dir, 'auto-cal.json');
      const autoConfOut = path.join(dir, 'auto-conf.json');
      const autoOodOut = path.join(dir, 'auto-ood.json');
      const calRes = await runCalibrateCommand(
        [
          '--input',
          dsPath,
          '--no-prior-debiasing',
          '--objective',
          'nll_brier',
          '--min-temperature',
          '0.70',
          '--min-stratum-samples',
          '10',
          '--min-language-samples',
          '10',
          '--min-ood-language-samples',
          '10',
          '--num-folds',
          '4',
          '--out-calibrator',
          autoCalOut,
          '--out-conformal',
          autoConfOut,
          '--out-ood',
          autoOodOut,
          '--json',
        ],
        captureIo().io,
      );
      assert.ok(
        calRes.calibrator.selectionMode === 'stratified_oof' ||
          calRes.calibrator.selectionMode === 'global_oof' ||
          calRes.calibrator.selectionMode === 'identity_fallback',
      );
      assert.equal(calRes.calibrator.objective, 'nll_brier');

      // 2. --min-temperature < 0.15 fails closed
      await assert.rejects(
        () =>
          runCalibrateCommand(
            ['--input', dsPath, '--min-temperature', '0.14', '--no-prior-debiasing'],
            captureIo().io,
          ),
        (err: unknown) => err instanceof Error && err.message.includes('0.15'),
      );

      // 3. validate-cal --strict fails on degenerate artifacts (T_min clamp + ZERO_MISTAKE / LAC < 0.02 / LTT=0 + high minEigenRatio)
      const degCal = fitStratifiedTemperatureCalibrator(
        Array.from({ length: 24 }, (_, i) => ({
          logits: [3.2, -3.2],
          labelIndex: 0,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        })),
        { minStratumSamples: 20, l2Lambda: 0, minTemperature: 0.15 },
      );
      const degConf = fitSplitConformalQuantiles(
        Array.from({ length: 120 }, (_, i) => ({
          probabilities: [0.995, 0.005],
          labelIndex: 0,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        })),
        { alpha: 0.1, method: 'lac', minLanguageSamples: 20 },
      );
      const degOod = fitWhitenedOodIndex({
        vectors: Array.from({ length: 24 }, (_, i) => Array.from({ length: 80 }, (__, d) => ((i + d) % 5) * 0.1)),
        featureSource: 'native_hidden_state',
        projectionMode: 'sparse_jl',
        projectionDim: 32,
        minEigenRatio: 0.96,
      });
      const degCalPath = path.join(dir, 'deg-cal.json');
      const degConfPath = path.join(dir, 'deg-conf.json');
      const degOodPath = path.join(dir, 'deg-ood.json');
      await fs.writeFile(degCalPath, JSON.stringify(degCal), 'utf8');
      await fs.writeFile(degConfPath, JSON.stringify(degConf), 'utf8');
      await fs.writeFile(degOodPath, JSON.stringify(degOod), 'utf8');

      const strictIo = captureIo();
      const strictRes = await runValidateCalCommand(
        [
          '--calibrator',
          degCalPath,
          '--conformal',
          degConfPath,
          '--ood-index',
          degOodPath,
          '--strict',
          '--json',
        ],
        strictIo.io,
      );
      assert.equal(strictRes.ok, false);
      assert.equal(strictRes.exitCode, 1);
      assert.ok(strictRes.warnings.some((w) => w.message.startsWith('[calibrator]')));
      assert.ok(strictRes.warnings.some((w) => w.message.startsWith('[conformal]')));
      assert.ok(strictRes.warnings.some((w) => w.message.startsWith('[ood-index]')));

      // Clean artifacts pass validate-cal --strict cleanly
      const cleanCal = fitStratifiedTemperatureCalibrator(
        Array.from({ length: 45 }, (_, i) => ({
          logits: [2.8, -2.8],
          labelIndex: i % 3 === 0 ? 1 : 0,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        })),
        { minStratumSamples: 10 },
      );
      const cleanConf = fitSplitConformalQuantiles(
        Array.from({ length: 40 }, (_, i) => ({
          probabilities: i % 5 === 0 ? [0.73, 0.27] : [0.94, 0.06],
          labelIndex: i % 5 === 0 ? 1 : 0,
          language: i % 2 === 0 ? 'en' : 'ar',
          questionType: 'noul',
        })),
        { alpha: 0.1, method: 'lac', minLanguageSamples: 10 },
      );
      const cleanCalPath = path.join(dir, 'clean-cal.json');
      const cleanConfPath = path.join(dir, 'clean-conf.json');
      await fs.writeFile(cleanCalPath, JSON.stringify(cleanCal), 'utf8');
      await fs.writeFile(cleanConfPath, JSON.stringify(cleanConf), 'utf8');
      const passRes = await runValidateCalCommand(
        ['--calibrator', cleanCalPath, '--conformal', cleanConfPath, '--ood-index', autoOodOut, '--strict'],
        captureIo().io,
      );
      assert.equal(passRes.ok, true, `Unexpected strict warnings: ${JSON.stringify(passRes.warnings)}`);
      assert.equal(passRes.exitCode, 0);
    } finally {
      await fs.rm(dir, { recursive: true, force: true });
    }
  });
});
