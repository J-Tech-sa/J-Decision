#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for training/fit_calibrator.py Wave 6 fixes."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import fit_calibrator  # noqa: E402
import build_whitened_ood_index  # noqa: E402


class FitCalibratorWave6Tests(unittest.TestCase):
    def test_split_conformal_empirical_coverage_oob_is_true_loo(self) -> None:
        # 9 confident samples (nonconformity score = 0.05) + 1 hard outlier (score = 0.90).
        # With alpha = 0.15 and m = 10 -> m' = 9, k = ceil(10 * 0.85) = 9 <= 9:
        # When leaving out a confident sample, the 9 remaining include 0.90 (k-th = 0.90 -> covered).
        # When leaving out the 0.90 outlier, ALL 9 remaining scores are 0.05 (k-th = 0.05 < 0.90 -> NOT covered!).
        # True LOO coverage is strictly 9/10 = 0.9 (not inflated to 1.0 by in-sample quantile 0.90).
        samples = [
            {"labelIndex": 0, "language": "en", "questionType": "noul"}
            for _ in range(10)
        ]
        oof_probs = [[0.95, 0.05] for _ in range(9)] + [[0.10, 0.90]]
        artifact = fit_calibrator.fit_split_conformal(
            samples=samples,
            oof_probs=oof_probs,
            alpha=0.15,
            method="lac",
            min_language_samples=20,
        )
        self.assertAlmostEqual(artifact["globalQuantile"], 0.9, places=6)
        self.assertAlmostEqual(artifact["empiricalCoverageOob"], 0.9, places=6)

        # Verify per-language LOO path when len(lang) >= min_language_samples
        en_samples = [{"labelIndex": 0, "language": "en", "questionType": "noul"} for _ in range(20)]
        ar_samples = [{"labelIndex": 0, "language": "ar", "questionType": "noul"} for _ in range(20)]
        probs_40 = [[0.95, 0.05] for _ in range(19)] + [[0.10, 0.90]] + [[0.95, 0.05] for _ in range(20)]
        lang_artifact = fit_calibrator.fit_split_conformal(
            samples=en_samples + ar_samples,
            oof_probs=probs_40,
            alpha=0.15,
            method="lac",
            min_language_samples=20,
        )
        # m_lang = 20 -> m' = 19, k = ceil(20 * 0.85) = 17: leaving out 0.90 leaves only 0.05 at rank 17 -> 39/40 = 0.975
        self.assertAlmostEqual(lang_artifact["empiricalCoverageOob"], 39.0 / 40.0, places=6)

    def test_load_calibration_samples_rejects_non_finite_logits_and_prior_logits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_logits = Path(tmp) / "bad-logits.jsonl"
            bad_logits.write_text(
                json.dumps({"logits": [1.0, float("nan")], "labelIndex": 0, "language": "en", "questionType": "noul"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                fit_calibrator.load_calibration_samples_with_stats(bad_logits)

            bad_prior = Path(tmp) / "bad-prior.jsonl"
            bad_prior.write_text(
                json.dumps({
                    "logits": [1.2, -0.4],
                    "priorLogits": [0.1, float("inf")],
                    "labelIndex": 0,
                    "language": "en",
                    "questionType": "noul",
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "finite"):
                fit_calibrator.load_calibration_samples_with_stats(bad_prior)

    def test_main_stamps_recommended_use_prior_debiasing_from_prior_rows_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows_no_prior = [
                {
                    "logits": [2.2, -1.5] if i % 2 == 0 else [-1.5, 2.2],
                    "labelIndex": 0 if i % 2 == 0 else 1,
                    "language": "en" if i < 12 else "ar",
                    "questionType": "noul",
                }
                for i in range(24)
            ]
            in_no_prior = root / "no-prior.jsonl"
            in_no_prior.write_text("\n".join(json.dumps(r) for r in rows_no_prior) + "\n", encoding="utf-8")
            out_no_prior = root / "cal-no-prior.json"
            self.assertEqual(
                fit_calibrator.main(["--input", str(in_no_prior), "--out-calibrator", str(out_no_prior), "--min-stratum-samples", "5"]),
                0,
            )
            cal_no_prior = json.loads(out_no_prior.read_text(encoding="utf-8"))
            self.assertIs(cal_no_prior["recommendedUsePriorDebiasing"], False)

            rows_with_prior = [
                {**r, "priorLogits": [0.4, -0.4]}
                for r in rows_no_prior
            ]
            in_with_prior = root / "with-prior.jsonl"
            in_with_prior.write_text("\n".join(json.dumps(r) for r in rows_with_prior) + "\n", encoding="utf-8")
            out_with_prior = root / "cal-with-prior.json"
            self.assertEqual(
                fit_calibrator.main(["--input", str(in_with_prior), "--out-calibrator", str(out_with_prior), "--min-stratum-samples", "5"]),
                0,
            )
            cal_with_prior = json.loads(out_with_prior.read_text(encoding="utf-8"))
            self.assertIs(cal_with_prior["recommendedUsePriorDebiasing"], True)

            out_override = root / "cal-override-false.json"
            self.assertEqual(
                fit_calibrator.main([
                    "--input",
                    str(in_with_prior),
                    "--out-calibrator",
                    str(out_override),
                    "--min-stratum-samples",
                    "5",
                    "--recommended-use-prior-debiasing",
                    "false",
                ]),
                0,
            )
            cal_override = json.loads(out_override.read_text(encoding="utf-8"))
            self.assertIs(cal_override["recommendedUsePriorDebiasing"], False)

    def test_score_k5_conformal_isolation_and_stratified_cv_ood(self) -> None:
        self.assertEqual(fit_calibrator.get_conformal_cardinality_bucket(5, "score"), "score_k5")
        self.assertEqual(fit_calibrator.get_conformal_cardinality_bucket(5, "choice"), "k3_8")
        samples = (
            [{"labelIndex": 0, "language": "ar", "questionType": "score"} for _ in range(24)]
            + [{"labelIndex": 0, "language": "ar", "questionType": "choice"} for _ in range(24)]
            + [{"labelIndex": 0, "language": "en", "questionType": "choice"} for _ in range(24)]
        )
        oof_probs = (
            [[0.15, 0.70, 0.05, 0.05, 0.05] if i % 4 == 0 else [0.85, 0.05, 0.05, 0.03, 0.02] for i in range(24)]
            + [[0.97, 0.01, 0.01, 0.01] for _ in range(24)]
            + [[0.92, 0.04, 0.02, 0.02] for _ in range(24)]
        )
        conf = fit_calibrator.fit_split_conformal(
            samples=samples,
            oof_probs=oof_probs,
            alpha=0.10,
            method="lac",
            min_language_samples=20,
            stratify_by_cardinality=True,
        )
        self.assertEqual(conf["cardinalityCounts"]["score_k5"], 24)
        self.assertGreater(conf["languageCardinalityQuantiles"]["ar"]["score_k5"], 0.80)
        self.assertLess(conf["languageCardinalityQuantiles"]["ar"]["k3_8"], 0.05)

        self.assertEqual(
            build_whitened_ood_index.normalize_text_for_ood(
                "[CAL-12]\nDomain: banking\nContext: Check transfer compliance."
            ),
            "banking Check transfer compliance.",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ood_in = root / "ood.jsonl"
            rows = [
                {
                    "embedding": [(1.0 if i < 20 else -1.0) + 0.02 * ((i + d) % 7) for d in range(80)],
                    "language": "en" if i < 20 else "ar",
                    "questionType": "score" if i % 2 == 0 else "noul",
                }
                for i in range(40)
            ]
            ood_in.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            ood_out = root / "ood.json"
            rc = build_whitened_ood_index.main([
                "--input", str(ood_in),
                "--feature-source", "external_embedder",
                "--threshold-cv-folds", "5",
                "--projection-dim", "auto",
                "--out", str(ood_out),
            ])
            self.assertEqual(rc, 0)
            art = json.loads(ood_out.read_text(encoding="utf-8"))
            self.assertEqual(art["dimension"], 32)
            self.assertEqual(art["inputDimension"], 80)
            self.assertEqual(art["thresholdCalibrationFolds"], 5)

            ood_mrl_out = root / "ood_mrl.json"
            rc2 = build_whitened_ood_index.main([
                "--input", str(ood_in),
                "--feature-source", "external_embedder",
                "--threshold-cv-folds", "5",
                "--projection-dim", "32",
                "--projection-mode", "leading_slice",
                "--l2-normalize-input",
                "--min-eigen-ratio", "1.0",
                "--out", str(ood_mrl_out),
            ])
            self.assertEqual(rc2, 0)
            mrl_art = json.loads(ood_mrl_out.read_text(encoding="utf-8"))
            self.assertEqual(mrl_art["dimension"], 32)
            self.assertEqual(mrl_art["inputDimension"], 80)
            self.assertEqual(mrl_art["projectionMode"], "leading_slice")
            self.assertEqual(mrl_art["l2NormalizeInput"], True)
            self.assertEqual(mrl_art["minEigenRatio"], 1.0)

    def test_fold_oof_solves_mixed_confidence_and_rejects_rank_inversion(self) -> None:
        # 1. Mixed underconfident (en:noul, small margins, high acc) + overconfident (ar:score, large margins, moderate acc)
        samples: list[dict[str, object]] = []
        for i in range(40):
            # en:noul underconfident (92.5% accurate with tiny logit gap ~0.55)
            is_err = (i % 13 == 0)
            z = [0.55, 0.0] if not is_err else [0.12, 0.0]
            samples.append({
                "logits": z,
                "labelIndex": 0 if not is_err else 1,
                "language": "en",
                "questionType": "noul",
            })
        for i in range(40):
            # ar:score overconfident (70% accurate with huge logit gap ~4.5)
            is_err = (i % 10 < 3)
            z = [4.5, 0.0, -0.5, -1.0, -1.2] if not is_err else [3.0, 2.2, 0.0, -0.5, -1.0]
            samples.append({
                "logits": z,
                "labelIndex": 0 if not is_err else 1,
                "language": "ar",
                "questionType": "score",
            })

        res = fit_calibrator.select_calibrator_hyperparams_oof(
            samples,
            min_stratum_samples=20,
            num_folds=5,
            min_temperature=0.25,
            objective="nll_brier",
            auroc_guard_mode="fold_oof",
        )
        self.assertEqual(res["aurocGuardMode"], "fold_oof")
        self.assertFalse(res["aurocGuardInSample"])
        self.assertEqual(res["candidatesEvaluated"], 15)
        self.assertIn(res["selectionMode"], ("stratified_oof", "global_oof"))
        self.assertNotEqual(res["selectionMode"], "identity_fallback")
        # Should meaningfully reduce NLL/ECE vs uncalibrated raw softmax
        raw_probs = [fit_calibrator.softmax(s["logits"]) for s in samples]
        labels = [int(s["labelIndex"]) for s in samples]
        raw_nll = fit_calibrator.compute_mean_nll(raw_probs, labels)
        self.assertLess(res["oofNll"], raw_nll * 0.75)
        self.assertIsNotNone(res["rawMistakeAuroc"])
        self.assertIsNotNone(res["oofMistakeAuroc"])
        self.assertGreaterEqual(res["oofMistakeAuroc"], res["rawMistakeAuroc"] - 0.005)

        # 2. Rank-inverting two-stratum split: en:noul has high acc on small logits while ar:choice has low acc on larger logits.
        #    Verify fold_oof guard strictly enforces oofMistakeAuroc >= rawMistakeAuroc - max_drop (never accepts rank inversion).
        inv_samples: list[dict[str, object]] = []
        for i in range(30):
            # Stratum A: errors have LOWER raw confidence than Stratum B errors; aggressive sharpening on A vs softening on B can shift cross-stratum ranks
            is_err = (i < 3)
            inv_samples.append({
                "logits": [1.8, 0.0] if not is_err else [0.3, 0.0],
                "labelIndex": 0 if not is_err else 1,
                "language": "en",
                "questionType": "noul",
            })
        for i in range(30):
            is_err = (i < 15)
            inv_samples.append({
                "logits": [3.5, 0.0, -0.5] if not is_err else [2.9, 0.0, -0.5],
                "labelIndex": 0 if not is_err else 1,
                "language": "ar",
                "questionType": "choice",
            })
        inv_res = fit_calibrator.select_calibrator_hyperparams_oof(
            inv_samples,
            min_stratum_samples=15,
            num_folds=5,
            min_temperature=0.25,
            auroc_guard_mode="fold_oof",
            max_mistake_auroc_drop=0.005,
        )
        self.assertGreaterEqual(inv_res["oofMistakeAuroc"], inv_res["rawMistakeAuroc"] - 0.005)

        # 3. Fallback to pooled 'oof' when no individual fold contains both a mistake and a correct sample
        tiny_raw = [[0.9, 0.1], [0.8, 0.2], [0.6, 0.4], [0.55, 0.45]]
        tiny_oof = [[0.85, 0.15], [0.75, 0.25], [0.62, 0.38], [0.58, 0.42]]
        tiny_labels = [0, 0, 0, 1]
        # Each sample in its own fold -> every fold has pos==0 or neg==0 -> falls back to pooled AUROC
        fb_raw, fb_oof = fit_calibrator.compute_within_fold_mistake_auroc_comparison(
            tiny_raw, tiny_oof, tiny_labels, [0, 1, 2, 3], 4
        )
        self.assertAlmostEqual(fb_raw, fit_calibrator.compute_mistake_auroc_from_probs(tiny_raw, tiny_labels), places=9)
        self.assertAlmostEqual(fb_oof, fit_calibrator.compute_mistake_auroc_from_probs(tiny_oof, tiny_labels), places=9)

    def test_pooled_choice_k_gt_62_radix_fallback(self) -> None:
        def make_radix_logits(k: int, margin: float) -> list[float]:
            return [margin] + [0.0] * (k - 1)

        # Case 1: 12 EN K=68 + 12 EN K=74 (=24 EN >62) and 12 AR K=68 + 12 AR K=74 (=24 AR >62) + 24 EN K=4
        # With min_stratum_samples=20, exact en:choice:k68 (12) is too small, while en:choice:k_gt_62 (24) & choice:k_gt_62 (48) fit!
        samples_c1: list[dict[str, object]] = []
        for i in range(12):
            samples_c1.append({"logits": make_radix_logits(68, 6.0), "labelIndex": 0 if i < 9 else 1, "language": "en", "questionType": "choice"})
            samples_c1.append({"logits": make_radix_logits(74, 6.0), "labelIndex": 0 if i < 9 else 1, "language": "en", "questionType": "choice"})
            samples_c1.append({"logits": make_radix_logits(68, 2.0), "labelIndex": 0 if i < 10 else 1, "language": "ar", "questionType": "choice"})
            samples_c1.append({"logits": make_radix_logits(74, 2.0), "labelIndex": 0 if i < 10 else 1, "language": "ar", "questionType": "choice"})
        for i in range(24):
            samples_c1.append({"logits": [1.5, 0.0, -0.2, -0.4], "labelIndex": 0 if i < 20 else 1, "language": "en", "questionType": "choice"})

        cal1 = fit_calibrator.fit_stratified_calibrator(
            samples_c1,
            min_stratum_samples=20,
            stratify_by_cardinality=True,
            hierarchical_parent="primitive_cardinality",
            min_temperature=0.25,
        )
        self.assertNotIn("en:choice:k68", cal1["stratumTemperatures"])
        self.assertIn("en:choice:k_gt_62", cal1["stratumTemperatures"])
        self.assertIn("ar:choice:k_gt_62", cal1["stratumTemperatures"])
        self.assertIn("choice:k_gt_62", cal1["primitiveCardinalityTemperatures"])
        _, t_unseen_en80 = fit_calibrator.apply_temp(make_radix_logits(80, 4.0), "en", "choice", cal1)
        self.assertAlmostEqual(t_unseen_en80, cal1["stratumTemperatures"]["en:choice:k_gt_62"], places=12)

        # Case 2: 12 EN K=68 + 12 AR K=74 (=24 pooled >62, <20 per lang) -> falls back to primitiveCardinalityTemperatures["choice:k_gt_62"]
        samples_c2 = [
            {"logits": make_radix_logits(68, 5.5), "labelIndex": 0 if i < 9 else 1, "language": "en", "questionType": "choice"}
            for i in range(12)
        ] + [
            {"logits": make_radix_logits(74, 5.5), "labelIndex": 0 if i < 9 else 1, "language": "ar", "questionType": "choice"}
            for i in range(12)
        ] + [
            {"logits": [1.0, 0.0], "labelIndex": 0 if i < 18 else 1, "language": "en", "questionType": "noul"}
            for i in range(24)
        ]
        cal2 = fit_calibrator.fit_stratified_calibrator(
            samples_c2,
            min_stratum_samples=20,
            stratify_by_cardinality=True,
            hierarchical_parent="primitive_cardinality",
            min_temperature=0.25,
        )
        self.assertNotIn("en:choice:k_gt_62", cal2["stratumTemperatures"])
        self.assertIn("choice:k_gt_62", cal2["primitiveCardinalityTemperatures"])
        _, t_pooled = fit_calibrator.apply_temp(make_radix_logits(90, 4.0), "en", "choice", cal2)
        self.assertAlmostEqual(t_pooled, cal2["primitiveCardinalityTemperatures"]["choice:k_gt_62"], places=12)

    def test_l2_guarded_min_temperature_025(self) -> None:
        # Zero-error calibration stratum: with min_temperature=0.25, effective L2 floor (>= 1e-3) keeps T strictly above 0.25
        # and avoids hard saturation to 1.0 (unlike unregularized l2=0).
        zero_err_logits = [[2.5, 0.0] for _ in range(30)]
        zero_err_labels = [0] * 30
        t_guarded = fit_calibrator.fit_temperature_scalar(
            zero_err_logits,
            zero_err_labels,
            l2_lambda=0.0,
            min_temperature=0.25,
            objective="nll",
        )
        self.assertGreater(t_guarded, 0.25 + 1e-3)
        p_max = fit_calibrator.softmax([2.5 / t_guarded, 0.0])[0]
        self.assertLess(p_max, 0.9999)

        # In select_calibrator_hyperparams_oof, min_temperature=0.25 MUST use CALIBRATION_OOF_LOW_TEMP_L2_GRID (>= 1e-3)
        samples = [
            {"logits": [2.2, 0.0] if i % 10 != 0 else [0.8, 0.0], "labelIndex": 0 if i % 10 != 0 else 1, "language": "en" if i < 25 else "ar", "questionType": "noul"}
            for i in range(50)
        ]
        sel = fit_calibrator.select_calibrator_hyperparams_oof(
            samples,
            min_stratum_samples=15,
            min_temperature=0.25,
            objective="nll_brier",
            auroc_guard_mode="fold_oof",
        )
        self.assertGreaterEqual(sel["l2Lambda"], 1e-3)

    def test_ts_python_numerical_parity_and_sha_validation(self) -> None:
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available for TS<->Python parity check")
        repo_root = TRAINING_DIR.parent
        cal_ts = repo_root / "packages" / "core" / "src" / "calibration.ts"
        self.assertTrue(cal_ts.exists())

        def radix_logits(k: int, top: float) -> list[float]:
            return [top] + [0.0] * (k - 1)

        samples: list[dict[str, object]] = []
        for i in range(25):
            samples.append({"logits": [2.8, 0.1] if i % 5 != 0 else [1.1, 0.2], "labelIndex": 0 if i % 5 != 0 else 1, "language": "en", "questionType": "noul"})
        for i in range(25):
            samples.append({"logits": [3.5, 0.5, -0.2, -0.7, -1.0] if i % 4 != 0 else [1.6, 1.1, 0.2, -0.3, -0.8], "labelIndex": 0 if i % 4 != 0 else 1, "language": "ar", "questionType": "score"})
        for i in range(12):
            samples.append({"logits": radix_logits(68, 5.0 if i < 9 else 2.2), "labelIndex": 0 if i < 9 else 1, "language": "en", "questionType": "choice"})
            samples.append({"logits": radix_logits(74, 4.8 if i < 9 else 2.0), "labelIndex": 0 if i < 9 else 1, "language": "en", "questionType": "choice"})
        for i in range(12):
            samples.append({"logits": radix_logits(68, 3.2 if i < 9 else 1.5), "labelIndex": 0 if i < 9 else 1, "language": "ar", "questionType": "choice"})

        py_res = fit_calibrator.select_calibrator_hyperparams_oof(
            samples,
            min_stratum_samples=20,
            num_folds=5,
            min_temperature=0.25,
            objective="nll_brier",
            auroc_guard_mode="fold_oof",
            recommended_use_prior_debiasing=False,
        )
        py_cal = py_res["calibrator"]

        node_script = r"""
import fs from 'node:fs';
import {
  selectCalibratorHyperparamsOof,
  validateStratifiedCalibratorJson,
  applyStratifiedCalibration,
} from './packages/core/src/calibration.ts';

const payload = JSON.parse(fs.readFileSync(0, 'utf8'));
const tsRes = selectCalibratorHyperparamsOof(payload.samples, {
  minStratumSamples: 20,
  numFolds: 5,
  minTemperature: 0.25,
  objective: 'nll_brier',
  aurocGuardMode: 'fold_oof',
  recommendedUsePriorDebiasing: false,
});
// Verify TS validateStratifiedCalibratorJson accepts Python-emitted artifact + SHA-256!
const validatedPy = validateStratifiedCalibratorJson(payload.pyCalibrator);
const radixAppliedTs = applyStratifiedCalibration(payload.radixQuery, 'en', 'choice', tsRes.calibrator);
const radixAppliedPy = applyStratifiedCalibration(payload.radixQuery, 'en', 'choice', validatedPy);
process.stdout.write(JSON.stringify({
  tsRes: {
    selectionMode: tsRes.selectionMode,
    l2Lambda: tsRes.l2Lambda,
    hierarchicalPriorStrength: tsRes.hierarchicalPriorStrength,
    candidatesEvaluated: tsRes.candidatesEvaluated,
    oofEce: tsRes.oofEce,
    oofEceAdaptive: tsRes.oofEceAdaptive,
    oofBrier: tsRes.oofBrier,
    oofNll: tsRes.oofNll,
    rawMistakeAuroc: tsRes.rawMistakeAuroc,
    oofMistakeAuroc: tsRes.oofMistakeAuroc,
    aurocGuardMode: tsRes.aurocGuardMode,
    globalTemperature: tsRes.calibrator.globalTemperature,
    languageTemperatures: tsRes.calibrator.languageTemperatures,
    stratumTemperatures: tsRes.calibrator.stratumTemperatures,
    primitiveCardinalityTemperatures: tsRes.calibrator.primitiveCardinalityTemperatures ?? {},
    artifactSha256: tsRes.calibrator.artifactSha256,
  },
  validatedPySha: validatedPy.artifactSha256,
  radixAppliedTsTemp: radixAppliedTs.temperatureUsed,
  radixAppliedPyTemp: radixAppliedPy.temperatureUsed,
}));
"""
        radix_query = radix_logits(80, 3.5)
        proc = subprocess.run(
            [node_bin, "--input-type=module", "-e", node_script],
            input=json.dumps({"samples": samples, "pyCalibrator": py_cal, "radixQuery": radix_query}),
            text=True,
            capture_output=True,
            cwd=str(repo_root),
            check=True,
        )
        out = json.loads(proc.stdout)
        ts = out["tsRes"]
        self.assertEqual(out["validatedPySha"], py_cal["artifactSha256"])
        self.assertEqual(py_res["selectionMode"], ts["selectionMode"])
        self.assertEqual(py_res["aurocGuardMode"], ts["aurocGuardMode"])
        self.assertEqual(py_res["candidatesEvaluated"], ts["candidatesEvaluated"])
        self.assertAlmostEqual(py_res["l2Lambda"], ts["l2Lambda"], places=12)
        self.assertAlmostEqual(py_res["hierarchicalPriorStrength"], ts["hierarchicalPriorStrength"], places=12)
        self.assertAlmostEqual(py_res["oofNll"], ts["oofNll"], delta=1e-8)
        self.assertAlmostEqual(py_res["oofBrier"], ts["oofBrier"], delta=1e-8)
        self.assertAlmostEqual(py_res["oofEce"], ts["oofEce"], delta=1e-8)
        self.assertAlmostEqual(py_res["oofEceAdaptive"], ts["oofEceAdaptive"], delta=1e-8)
        self.assertAlmostEqual(py_res["rawMistakeAuroc"], ts["rawMistakeAuroc"], places=9)
        self.assertAlmostEqual(py_res["oofMistakeAuroc"], ts["oofMistakeAuroc"], places=9)
        self.assertAlmostEqual(py_cal["globalTemperature"], ts["globalTemperature"], delta=1e-7)
        for k, v in ts["languageTemperatures"].items():
            self.assertAlmostEqual(py_cal["languageTemperatures"][k], v, delta=1e-7)
        for k, v in ts["stratumTemperatures"].items():
            self.assertAlmostEqual(py_cal["stratumTemperatures"][k], v, delta=1e-7)
        for k, v in ts["primitiveCardinalityTemperatures"].items():
            self.assertAlmostEqual(py_cal["primitiveCardinalityTemperatures"][k], v, delta=1e-7)
        self.assertAlmostEqual(out["radixAppliedPyTemp"], out["radixAppliedTsTemp"], delta=1e-7)
        _, py_applied_t = fit_calibrator.apply_temp(radix_query, "en", "choice", py_cal)
        self.assertAlmostEqual(py_applied_t, out["radixAppliedTsTemp"], delta=1e-7)

        # Verify CLI --select-oof --auroc-guard-mode fold_oof end-to-end
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            in_jsonl = root / "cal.jsonl"
            in_jsonl.write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")
            out_cal = root / "cal.json"
            rc = fit_calibrator.main([
                "--input", str(in_jsonl),
                "--out-calibrator", str(out_cal),
                "--min-stratum-samples", "20",
                "--objective", "nll_brier",
                "--select-oof",
                "--auroc-guard-mode", "fold_oof",
            ])
            self.assertEqual(rc, 0)
            cli_cal = json.loads(out_cal.read_text(encoding="utf-8"))
            self.assertEqual(cli_cal["artifactSha256"], py_cal["artifactSha256"])
            self.assertEqual(cli_cal["selectionMode"], ts["selectionMode"])

    def test_wave_e1_conformal_5_metrics_hull_min_temp_and_prior_gate(self) -> None:
        self.assertEqual(fit_calibrator.MIN_ALLOWED_TEMPERATURE, 0.15)
        self.assertEqual(fit_calibrator.fit_bonferroni_min_zero_error_samples(0.05), 104)
        self.assertEqual(fit_calibrator.fit_bonferroni_min_zero_error_samples(0.01), 528)
        self.assertEqual(fit_calibrator.eval_single_hypothesis_min_zero_error_samples(0.05), 45)
        self.assertEqual(fit_calibrator.eval_single_hypothesis_min_zero_error_samples(0.01), 230)

        with self.assertRaises(ValueError):
            fit_calibrator.fit_temperature_scalar([[2.0, -2.0], [1.5, -1.5]], [0, 0], min_temperature=0.14)

        # Ordinal score K=5 hull + multi-tie empty fallback + 5 LOO metrics
        samples = [
            {"labelIndex": 2, "language": "en", "questionType": "score"}
            for _ in range(25)
        ]
        # Force sparse/tie middle mass on index 0 & 4 while probs cover non-adjacent ends or ties
        oof_probs = [
            [0.36, 0.05, 0.18, 0.05, 0.36] if i % 5 == 0 else [0.02, 0.03, 0.90, 0.03, 0.02]
            for i in range(25)
        ]
        loo = fit_calibrator.compute_loo_conformal_coverage(
            samples, oof_probs, alpha=0.10, method="lac", min_language_samples=20
        )
        for key in (
            "rawCoverageNoFallback",
            "fallbackCoverage",
            "emptySetRate",
            "trueSingletonRate",
            "meanSetSize",
        ):
            self.assertIn(key, loo)
        self.assertLessEqual(loo["rawCoverageNoFallback"], loo["fallbackCoverage"])
        self.assertGreaterEqual(loo["meanSetSize"], 1.0)

        # Zero-mistake conformal warnings match TS
        zero_samples = [
            {
                "labelIndex": 0,
                "language": "en" if i % 2 == 0 else "ar",
                "questionType": "noul" if i < 116 else "choice",
            }
            for i in range(120)
        ]
        zero_probs = [[0.995, 0.005] if i < 116 else [0.45, 0.30, 0.25] for i in range(120)]
        conf = fit_calibrator.fit_split_conformal(zero_samples, zero_probs, alpha=0.10, method="lac")
        self.assertEqual(conf["singletonConfidenceThreshold"], 0.0)
        self.assertTrue(any(w.startswith("LAC_QUANTILE_BELOW_0_02:") for w in conf["diagnostics"]["warnings"]))
        self.assertIn("LTT_THRESHOLD_ZERO:singletonConfidenceThreshold=0", conf["diagnostics"]["warnings"])
        self.assertTrue(any(w.startswith("ZERO_MISTAKE_STRATUM:") for w in conf["diagnostics"]["warnings"]))

        # Per-primitive OOF prior debiasing gate: helps noul with biased priorLogits, rejects bad choice priors
        mixed_prior: list[dict[str, object]] = []
        for i in range(50):
            y_n = i % 2
            t_z = 1.8 if y_n == 0 else -1.8
            mixed_prior.append({
                "logits": [t_z + 2.6, 0.0],
                "priorLogits": [2.6, 0.0],
                "labelIndex": y_n,
                "language": "en" if i % 2 == 0 else "ar",
                "questionType": "noul",
            })
            y_c = i % 3
            mixed_prior.append({
                "logits": [2.1 if k == y_c else -0.8 for k in range(3)],
                "priorLogits": [4.0 if k == (y_c + 1) % 3 else 0.0 for k in range(3)],
                "labelIndex": y_c,
                "language": "en" if i % 2 == 0 else "ar",
                "questionType": "choice",
            })
        gated = fit_calibrator.select_calibrator_hyperparams_oof(mixed_prior, min_stratum_samples=20, num_folds=5)
        self.assertIs(gated["recommendedPriorDebiasingByPrimitive"]["noul"], True)
        self.assertIs(gated["recommendedPriorDebiasingByPrimitive"]["choice"], False)

        # Zero-mistake diagnostic warning parity: unregularized vs regularized sub-strata vs full language
        diag_samples: list[dict[str, object]] = []
        for i in range(20):
            diag_samples.append({"logits": [0.8, -0.8], "labelIndex": 0, "language": "en", "questionType": "noul"})
            diag_samples.append({"logits": [0.8, -0.8], "labelIndex": 0, "language": "ar", "questionType": "noul"})
            diag_samples.append({
                "logits": [2.2, -0.5, -0.5, -0.5],
                "labelIndex": 1 if i % 5 == 0 else 0,
                "language": "en" if i % 2 == 0 else "ar",
                "questionType": "choice",
            })
        unreg_cal = fit_calibrator.fit_stratified_calibrator(
            diag_samples, min_stratum_samples=20, l2_lambda=0.0, min_temperature=0.55
        )
        self.assertIn("ZERO_MISTAKE_STRATUM:en:noul:k2(n=20)", unreg_cal["diagnostics"]["warnings"])
        self.assertIn("ZERO_MISTAKE_STRATUM:ar:noul:k2(n=20)", unreg_cal["diagnostics"]["warnings"])
        self.assertTrue(any(w.startswith("TEMP_CLAMPED:") for w in unreg_cal["diagnostics"]["warnings"]))

        reg_mixed_cal = fit_calibrator.fit_stratified_calibrator(
            diag_samples, min_stratum_samples=20, l2_lambda=0.1, min_temperature=0.15
        )
        self.assertFalse(
            any(w.startswith("ZERO_MISTAKE_STRATUM:") for w in reg_mixed_cal["diagnostics"]["warnings"])
        )

        zero_ar_lang_samples: list[dict[str, object]] = [
            {"logits": [2.4, -2.4], "labelIndex": 1 if i % 4 == 0 else 0, "language": "en", "questionType": "noul"}
            for i in range(24)
        ] + [
            {"logits": [2.8, -2.8], "labelIndex": 0, "language": "ar", "questionType": "noul"}
            for _ in range(24)
        ]
        reg_zero_ar_cal = fit_calibrator.fit_stratified_calibrator(
            zero_ar_lang_samples, min_stratum_samples=20, l2_lambda=0.1, min_temperature=0.15
        )
        self.assertIn("ZERO_MISTAKE_STRATUM:language:ar(n=24)", reg_zero_ar_cal["diagnostics"]["warnings"])
        self.assertNotIn("ZERO_MISTAKE_STRATUM:ar:noul:k2(n=24)", reg_zero_ar_cal["diagnostics"]["warnings"])


if __name__ == "__main__":
    unittest.main()
