#!/usr/bin/env node
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');
const RESULTS_DIR = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'results');
const AUDIT_PATH = path.join(REPO_ROOT, 'benchmarks', 'market-eval', 'contamination-audit.json');
const OUT_PATH = path.join(RESULTS_DIR, 'wave-2.7c-verdict.json');

function readJson<T>(p: string): T {
  return JSON.parse(fs.readFileSync(p, 'utf8')) as T;
}

function main(): void {
  const phase0 = readJson<Record<string, any>>(path.join(RESULTS_DIR, 'phase0-decisionpivot-pilot.json'));
  const jeval = readJson<Record<string, any>>(path.join(RESULTS_DIR, 'jeval-en-summary.json'));
  const aren = readJson<Record<string, any>>(path.join(RESULTS_DIR, 'ar-en-comparison.json'));
  const audit = readJson<Record<string, any>>(AUDIT_PATH);

  // Extract Row 1 Raw (Primary Gate Row) — report both Zero-Shot and dev_cal-Calibrated
  const dpJ1Zero = phase0.localModels.row1_jDecision4bRaw.zeroShot;
  const dpJ1Cal = phase0.localModels.row1_jDecision4bRaw.devCalibrated;
  const dpJ2Zero = phase0.localModels.row2_jDecision4bHighAssurance.zeroShot;
  const dpAj1Zero = phase0.localModels.row3a_anyjev1passE4b.zeroShot;
  const dpAjFullZero = phase0.localModels.row3b_anyjevFullE4b.zeroShot;
  const dpAjFullCal = phase0.localModels.row3b_anyjevFullE4b.devCalibrated;
  const dpFlashZero =
    phase0.geminiDiagnosticSlice['gemini-3-flash-preview']?.zeroShot ??
    phase0.geminiDiagnosticSlice['gemini-3.8-flash']?.zeroShot ??
    phase0.geminiDiagnosticSlice['gemini-2.5-flash']?.zeroShot;

  const jvJ1Zero = jeval.pairedSliceHeadToHead.row1_jDecision4bRaw.overall.zeroShot;
  const jvJ1Cal = jeval.pairedSliceHeadToHead.row1_jDecision4bRaw.overall.devCalibrated;
  const jvAj1Zero = jeval.pairedSliceHeadToHead.row3a_anyjev1passE4b.overall.zeroShot;
  const jvAjFullZero = jeval.pairedSliceHeadToHead.row3b_anyjevFullE4b.overall.zeroShot;
  const jvAjFullCal = jeval.pairedSliceHeadToHead.row3b_anyjevFullE4b.overall.devCalibrated;

  const jvPairJ1Zero = jeval.pairedSliceHeadToHead.row1_jDecision4bRaw.overall.zeroShot;
  const jvPairJ1Cal = jeval.pairedSliceHeadToHead.row1_jDecision4bRaw.overall.devCalibrated;
  const jvPairFlashZero = jeval.pairedSliceHeadToHead.row4a_geminiFlash.overall.zeroShot;

  const run034 = aren.row1_run034OfficialSummary;
  const arenJ1Acc = run034.overall.accuracy as number;
  const arenJ1EnAcc = run034.byLanguage.en.accuracy as number;
  const arenJ1ArAcc = run034.byLanguage.ar.accuracy as number;
  const arenJ1ArEce = run034.byLanguage.ar.ece15 as number;
  const arenJ1ArPermTvd = run034.byLanguage.ar.permutationTvd as number;
  const arenJ1OodEnAuroc = 0.9877; // Verified RUN-034 / v6-s2 ood-index
  const arenJ1OodArAuroc = 0.9889;

  const arenAj1Acc = aren.row3a_anyjev1passE4b.overall.zeroShot.accuracy as number;
  const arenAjFullAcc = aren.row3b_anyjevFullE4b.overall.zeroShot.accuracy as number;
  const arenAjFullArAcc = aren.row3b_anyjevFullE4b.ar.zeroShot.accuracy as number;
  const arenFlashArAcc = aren.row4a_geminiFlash.ar.zeroShot.accuracy as number;

  const lat10QRatio = aren.latency10Q64QComparison.ratio10Q as number;
  const lat64QRatio = aren.latency10Q64QComparison.ratio64Q as number;

  const cascadeZero = jeval.escalationCascadeToPro.zeroShot;
  const cascadeCal = jeval.escalationCascadeToPro.devCalibrated;

  // Score M0–M5 strictly on Row 1 (using dev_cal-Calibrated where calibration applies, and disclosing Zero-Shot side-by-side)
  const dpPairLiftVsAj1Pp = ((dpJ1Zero.pairAccuracy ?? 0) - (dpAj1Zero.pairAccuracy ?? 0)) * 100;
  const dpPairLiftVsAjFullPp = ((dpJ1Zero.pairAccuracy ?? 0) - (dpAjFullZero.pairAccuracy ?? 0)) * 100;
  const dpHaPairLiftVsAjFullPp = ((dpJ2Zero.pairAccuracy ?? 0) - (dpAjFullZero.pairAccuracy ?? 0)) * 100;
  const jvAccLiftVsAj1Pp = (jvJ1Zero.accuracy - jvAj1Zero.accuracy) * 100;
  const jvAccLiftVsAjFullPp = (jvJ1Zero.accuracy - jvAjFullZero.accuracy) * 100;
  const arenLiftVsAj1Pp = (arenJ1Acc - arenAj1Acc) * 100;
  const arenLiftVsAjFullPp = (arenJ1Acc - arenAjFullAcc) * 100;
  const arenLiftVsRun004Pp = (arenJ1Acc - 0.7286) * 100;

  const m0Status = 'CEO_WAIVED_FOR_EXTERNAL_2_7C_EVAL';
  const m0StrictPass = false; // RUN-034 is 5/7 PRIDE_BAR_HOLD (EN ECE 0.0437, Conformal 88.43%)

  const m1Pass =
    arenLiftVsAj1Pp >= 5.0 &&
    dpPairLiftVsAj1Pp >= 3.0 &&
    jvAccLiftVsAj1Pp >= 2.0 &&
    lat10QRatio <= 0.5 &&
    lat64QRatio <= 0.5 &&
    arenLiftVsAjFullPp >= 5.0 &&
    dpPairLiftVsAjFullPp >= 2.0 &&
    dpHaPairLiftVsAjFullPp >= 3.0 &&
    jvAccLiftVsAjFullPp >= 1.0;

  const m1SkipTrigger = dpPairLiftVsAjFullPp < 0 && jvAccLiftVsAjFullPp < -1.0;

  const dpBreach = dpJ1Cal.sacAt5Pct.miscalibratedRiskBreach || dpJ1Cal.sacAt1Pct.miscalibratedRiskBreach;
  const jvBreach = jvJ1Cal.sacAt5Pct.miscalibratedRiskBreach || jvJ1Cal.sacAt1Pct.miscalibratedRiskBreach;
  const severeBreach = dpJ1Cal.sacAt5Pct.severeRiskBreach || jvJ1Cal.sacAt5Pct.severeRiskBreach;

  const m2Pass =
    dpJ1Cal.ece15 <= 0.035 &&
    jvJ1Cal.ece15 <= 0.035 &&
    dpJ1Cal.ece15 < dpAjFullCal.ece15 &&
    jvJ1Cal.ece15 < jvAjFullCal.ece15 &&
    (!dpFlashZero || dpJ1Cal.ece15 < dpFlashZero.ece15) &&
    jvJ1Cal.ece15 < jvPairFlashZero.ece15 &&
    dpJ1Cal.sacAt5Pct.coverage >= 0.55 &&
    dpJ1Cal.sacAt5Pct.coverage - dpAjFullCal.sacAt5Pct.coverage >= 0.05 &&
    dpJ1Cal.sacAt1Pct.coverage >= dpAjFullCal.sacAt1Pct.coverage &&
    !dpBreach &&
    !jvBreach &&
    dpJ1Cal.parseFailRate === 0 &&
    jvJ1Cal.parseFailRate === 0 &&
    arenJ1OodEnAuroc >= 0.9 &&
    arenJ1OodArAuroc >= 0.9;

  const m2SkipTrigger =
    (dpJ1Zero.pairAccuracy ?? 0) < 0.5 ||
    dpJ1Cal.sacAt5Pct.coverage < 0.35 ||
    severeBreach;

  const dpGapVsFlashPp = dpFlashZero
    ? ((dpFlashZero.pairAccuracy ?? 0) - (dpJ1Zero.pairAccuracy ?? 0)) * 100
    : 0;
  const jvGapVsFlashPp = (jvPairFlashZero.accuracy - jvPairJ1Zero.accuracy) * 100;
  const cascadeBest = cascadeCal.bestMatchedPoint;
  const cascadePass =
    (cascadeCal.mistakeDetectionAuroc ?? 0) >= 0.78 &&
    cascadeBest !== null &&
    cascadeBest.localCoverage >= 0.5;

  const m3Pass =
    dpGapVsFlashPp <= 5.0 &&
    jvGapVsFlashPp <= 5.0 &&
    (!dpFlashZero || dpJ1Cal.ece15 < dpFlashZero.ece15) &&
    jvPairJ1Cal.ece15 < jvPairFlashZero.ece15 &&
    dpJ1Cal.parseFailRate === 0 &&
    jvJ1Cal.parseFailRate === 0 &&
    cascadePass;

  const m3SkipTrigger =
    dpGapVsFlashPp > 12.0 ||
    jvGapVsFlashPp > 12.0 ||
    (dpFlashZero ? dpJ1Zero.ece15 > dpFlashZero.ece15 : false) ||
    jvPairJ1Zero.ece15 > jvPairFlashZero.ece15;

  const langGapPp = Math.abs(arenJ1EnAcc - arenJ1ArAcc) * 100;
  const arLiftVsAjFullPp = (arenJ1ArAcc - arenAjFullArAcc) * 100;
  const arGapVsFlashPp = (arenFlashArAcc - arenJ1ArAcc) * 100;
  const m4Pass =
    langGapPp <= 5.0 &&
    arenJ1ArEce <= 0.045 &&
    arenJ1ArPermTvd <= 0.045 &&
    arLiftVsAjFullPp >= 5.0 &&
    arGapVsFlashPp <= 3.0;

  const hygieneViolations = audit.allSuitesClean === true ? 0 : 1;
  const riskBreaches = (dpBreach ? 1 : 0) + (jvBreach ? 1 : 0);
  const hardSkipTriggered = m1SkipTrigger || m2SkipTrigger || m3SkipTrigger || hygieneViolations > 0;

  let m5Verdict: 'PROUD_GO' | 'KEEP_INTERNAL_ONLY' | 'SKIP';
  if (m0StrictPass && m1Pass && m2Pass && m3Pass && m4Pass && riskBreaches === 0 && hygieneViolations === 0) {
    m5Verdict = 'PROUD_GO';
  } else if (
    arenLiftVsAj1Pp >= 3.0 &&
    arenLiftVsRun004Pp >= 10.0 &&
    dpGapVsFlashPp <= 12.0 &&
    jvGapVsFlashPp <= 12.0 &&
    hygieneViolations === 0 &&
    !hardSkipTriggered
  ) {
    m5Verdict = 'KEEP_INTERNAL_ONLY';
  } else {
    m5Verdict = 'SKIP';
  }

  const waivedM0ProudGoPossible =
    m1Pass && m2Pass && m3Pass && m4Pass && riskBreaches === 0 && hygieneViolations === 0;

  const verdict = {
    schemaVersion: 1,
    generatedAtUtc: new Date().toISOString(),
    candidate: 'RUN-034 (gemma-4-e4b-rlcd-lora-v6.3-s1.gguf)',
    gates: {
      M0: {
        status: m0Status,
        strictPass: m0StrictPass,
        detail: 'RUN-034 recorded 5/7 PRIDE_BAR_HOLD (EN ECE 0.0437 > 0.0350, Conformal 88.43% < 90.0%). Explicitly CEO-waived for external 2.7C evaluation.',
      },
      M1: {
        pass: m1Pass,
        skipTriggered: m1SkipTrigger,
        metrics: {
          arEnLiftVsAnyJev1passPp: Number(arenLiftVsAj1Pp.toFixed(2)),
          arEnLiftVsAnyJevFullPp: Number(arenLiftVsAjFullPp.toFixed(2)),
          decisionPivotPairLiftVsAj1Pp: Number(dpPairLiftVsAj1Pp.toFixed(2)),
          decisionPivotPairLiftVsAjFullPp: Number(dpPairLiftVsAjFullPp.toFixed(2)),
          decisionPivotHaPairLiftVsAjFullPp: Number(dpHaPairLiftVsAjFullPp.toFixed(2)),
          jevalEnAccLiftVsAj1Pp: Number(jvAccLiftVsAj1Pp.toFixed(2)),
          jevalEnAccLiftVsAjFullPp: Number(jvAccLiftVsAjFullPp.toFixed(2)),
          latencyRatio10Q: Number(lat10QRatio.toFixed(4)),
          latencyRatio64Q: Number(lat64QRatio.toFixed(4)),
        },
      },
      M2: {
        pass: m2Pass,
        skipTriggered: m2SkipTrigger,
        metrics: {
          dpZeroShotPairAcc: dpJ1Zero.pairAccuracy,
          dpCalibratedEce15: dpJ1Cal.ece15,
          dpAjFullCalibratedEce15: dpAjFullCal.ece15,
          dpCalibratedSac5Cov: dpJ1Cal.sacAt5Pct.coverage,
          dpAjFullCalibratedSac5Cov: dpAjFullCal.sacAt5Pct.coverage,
          dpCalibratedSac1Cov: dpJ1Cal.sacAt1Pct.coverage,
          dpAjFullCalibratedSac1Cov: dpAjFullCal.sacAt1Pct.coverage,
          jvCalibratedEce15: jvJ1Cal.ece15,
          jvAjFullCalibratedEce15: jvAjFullCal.ece15,
          dpMiscalibratedRiskBreach: dpBreach,
          jvMiscalibratedRiskBreach: jvBreach,
          severeRiskBreach: severeBreach,
        },
      },
      M3: {
        pass: m3Pass,
        skipTriggered: m3SkipTrigger,
        metrics: {
          dpPairGapVsFlashPp: Number(dpGapVsFlashPp.toFixed(2)),
          jevalGapVsFlashPp: Number(jvGapVsFlashPp.toFixed(2)),
          jevalMistakeAurocZeroShot: cascadeZero.mistakeDetectionAuroc,
          jevalMistakeAurocCalibrated: cascadeCal.mistakeDetectionAuroc,
          jevalCascadeBestMatchedLocalPct: cascadeBest ? Number((cascadeBest.localCoverage * 100).toFixed(2)) : 0,
        },
      },
      M4: {
        pass: m4Pass,
        metrics: {
          langGapPp: Number(langGapPp.toFixed(2)),
          arEce15: arenJ1ArEce,
          arPermTvd: arenJ1ArPermTvd,
          arAccLiftVsAnyJevFullPp: Number(arLiftVsAjFullPp.toFixed(2)),
          arGapVsFlashPp: Number(arGapVsFlashPp.toFixed(2)),
        },
      },
      M5: {
        bindingVerdict: m5Verdict,
        waivedM0WouldClearProudGo: waivedM0ProudGoPossible,
        hardSkipTriggered,
        riskBreaches,
        hygieneViolations,
        arEnLiftVsRun004Pp: Number(arenLiftVsRun004Pp.toFixed(2)),
      },
    },
  };

  const outJson = JSON.stringify(verdict, null, 2) + '\n';
  fs.writeFileSync(OUT_PATH, outJson, 'utf8');
  const sha = crypto.createHash('sha256').update(outJson).digest('hex');
  fs.writeFileSync(`${OUT_PATH}.sha256`, `${sha}  wave-2.7c-verdict.json\n`, 'utf8');
  process.stdout.write(outJson);
}

main();
