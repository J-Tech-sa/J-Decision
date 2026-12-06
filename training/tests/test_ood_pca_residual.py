#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only behavioral & parity unit tests for Wave 10 `pca_residual` OOD and micro-duplicate CV."""

from __future__ import annotations

import base64
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = REPO_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_whitened_ood_index as ood  # noqa: E402


def _decode_f32_b64(b64_str: str) -> list[float]:
    raw = base64.b64decode(b64_str)
    return list(struct.unpack(f"<{len(raw) // 4}f", raw))


class TestOodPcaResidual(unittest.TestCase):
    def test_pca_residual_default_and_orthogonal_ood_residual(self) -> None:
        rng = random.Random(20261205)
        raw_dim = 128
        proj_dim = 24
        vectors: list[list[float]] = []
        languages: list[str] = []
        strata: list[str] = []

        # ID manifold lives strictly in dims 0..19 with tiny ambient noise in dims 20..127
        for i in range(100):
            lang = "en" if i < 50 else "ar"
            v = [0.0] * raw_dim
            for d in range(20):
                offset = (0.45 if d < 10 else -0.15) if lang == "en" else (0.45 if d >= 10 else -0.15)
                v[d] = offset + (rng.random() - 0.5) * 0.5
            for d in range(20, raw_dim):
                v[d] = (rng.random() - 0.5) * 0.01
            vectors.append(v)
            languages.append(lang)
            strata.append(f"{lang}:{'choice' if i % 2 == 0 else 'noul'}")

        art = ood.fit_whitened_ood_index(
            vectors=vectors,
            feature_source="native_hidden_state",
            languages=languages,
            strata_keys=strata,
            min_language_samples=20,
            threshold_calibration_folds=5,
            projection_dim=proj_dim,
            l2_normalize_input=True,
            cv_group_duplicates=True,
        )
        self.assertEqual(art["schemaVersion"], 1)
        self.assertEqual(art["projectionMode"], "pca_residual")
        self.assertEqual(art["dimension"], proj_dim)
        self.assertEqual(art["inputDimension"], raw_dim)
        self.assertEqual(art["minEigenRatio"], 0.05)
        self.assertIn("pcaBasisF32Base64", art)
        self.assertIn("rawMeanF32Base64", art)
        self.assertGreater(art["residualSigma"], 0.0)
        self.assertIn("en", art["languageSubIndices"])
        self.assertIn("ar", art["languageSubIndices"])

        # Decode basis and verify orthonormal rows and strong orthogonal residual on off-manifold OOD
        en_sub = art["languageSubIndices"]["en"]
        basis_flat = _decode_f32_b64(en_sub["pcaBasisF32Base64"])
        raw_mean = _decode_f32_b64(en_sub["rawMeanF32Base64"])
        self.assertEqual(len(basis_flat), proj_dim * raw_dim)
        self.assertEqual(len(raw_mean), raw_dim)

        # Verify basis row 0 is unit norm
        row0 = basis_flat[:raw_dim]
        row0_norm = math.sqrt(sum(x * x for x in row0))
        self.assertAlmostEqual(row0_norm, 1.0, places=4)

        # Compute orthogonal residual z_perp on ID point vs off-manifold orthogonal point
        def z_perp_of(vec: list[float]) -> float:
            nv = ood.l2_normalize_vector(vec)
            y = [nv[d] - raw_mean[d] for d in range(raw_dim)]
            y_sq = sum(x * x for x in y)
            c_sq = 0.0
            for r in range(proj_dim):
                row = basis_flat[r * raw_dim : (r + 1) * raw_dim]
                c = sum(row[d] * y[d] for d in range(raw_dim))
                c_sq += c * c
            return math.sqrt(max(0.0, y_sq - c_sq)) / en_sub["residualSigma"]

        id_zperp = z_perp_of(vectors[0])
        ortho_vec = list(vectors[0])
        for d in range(64, 96):
            ortho_vec[d] = 0.4 if d % 2 == 0 else -0.4
        ood_zperp = z_perp_of(ortho_vec)
        self.assertGreater(ood_zperp, en_sub["thresholdTau"] * 3.0)
        self.assertGreater(ood_zperp, id_zperp * 10.0)

    def test_micro_duplicate_cv_groups_duplicates_without_macro_cluster_inflation(self) -> None:
        rng = random.Random(20261206)
        dim = 24

        # Part A: 12 micro-duplicate groups x 5 copies = 60 per language -> grouped tau > ungrouped tau
        dup_vecs: list[list[float]] = []
        dup_langs: list[str] = []
        dup_strata: list[str] = []
        for lang_idx, lang in enumerate(("en", "ar")):
            for cid in range(12):
                center = [
                    (2.5 if d == (cid + lang_idx * 3) % dim else 0.0)
                    + (-1.4 if d == (cid * 5 + 1) % dim else 0.0)
                    + (rng.random() - 0.5) * 0.3
                    for d in range(dim)
                ]
                for _ in range(5):
                    dup_vecs.append([c + (rng.random() - 0.5) * 0.015 for c in center])
                    dup_langs.append(lang)
                    dup_strata.append(f"{lang}:choice")

        art_ungrouped = ood.fit_whitened_ood_index(
            vectors=dup_vecs,
            feature_source="external_embedder",
            languages=dup_langs,
            strata_keys=dup_strata,
            threshold_calibration_folds=5,
            l2_normalize_input=True,
            min_eigen_ratio=1.0,
            cv_group_duplicates=False,
        )
        art_grouped = ood.fit_whitened_ood_index(
            vectors=dup_vecs,
            feature_source="external_embedder",
            languages=dup_langs,
            strata_keys=dup_strata,
            threshold_calibration_folds=5,
            l2_normalize_input=True,
            min_eigen_ratio=1.0,
            cv_group_duplicates=True,
        )
        self.assertGreater(art_grouped["thresholdTau"], art_ungrouped["thresholdTau"])

        # Part B: 5 broad non-duplicate sub-domains (12 spread items each) -> NO macro-cluster tau inflation
        broad_vecs: list[list[float]] = []
        broad_langs: list[str] = []
        broad_strata: list[str] = []
        for lang_idx, lang in enumerate(("en", "ar")):
            for dom in range(5):
                for _ in range(12):
                    v = [
                        (0.5 if d == dom * 3 + lang_idx else 0.0) + (rng.random() - 0.5) * 1.4
                        for d in range(dim)
                    ]
                    broad_vecs.append(v)
                    broad_langs.append(lang)
                    broad_strata.append(f"{lang}:choice")

        broad_un = ood.fit_whitened_ood_index(
            vectors=broad_vecs,
            feature_source="external_embedder",
            languages=broad_langs,
            strata_keys=broad_strata,
            threshold_calibration_folds=5,
            l2_normalize_input=True,
            min_eigen_ratio=0.05,
            cv_group_duplicates=False,
        )
        broad_gr = ood.fit_whitened_ood_index(
            vectors=broad_vecs,
            feature_source="external_embedder",
            languages=broad_langs,
            strata_keys=broad_strata,
            threshold_calibration_folds=5,
            l2_normalize_input=True,
            min_eigen_ratio=0.05,
            cv_group_duplicates=True,
        )
        self.assertLessEqual(broad_gr["thresholdTau"], broad_un["thresholdTau"] * 1.25)

    def test_legacy_sparse_jl_and_leading_slice_cli_and_ts_parity(self) -> None:
        rng = random.Random(20261207)
        rows = []
        for i in range(60):
            lang = "en" if i < 30 else "ar"
            emb = [(0.3 if lang == "en" else -0.3) + (rng.random() - 0.5) * 0.2 for _ in range(80)]
            rows.append({"embedding": emb, "language": lang, "questionType": "choice" if i % 2 == 0 else "noul"})

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_jsonl = tmp_dir / "cal.jsonl"
            in_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            # Verify CLI pca_residual, sparse_jl, and leading_slice all match TS bit-for-bit
            for mode, extra_cli, ts_mode_js in [
                ("pca_residual", ["--projection-dim", "32", "--l2-normalize-input", "--ood-cv-group-duplicates"], "'pca_residual'"),
                ("sparse_jl", ["--projection-dim", "32", "--projection-mode", "sparse_jl"], "'sparse_jl'"),
                ("leading_slice", ["--projection-dim", "32", "--projection-mode", "leading_slice", "--l2-normalize-input"], "'leading_slice'"),
            ]:
                out_json = tmp_dir / f"py-{mode}.json"
                rc = ood.main([
                    "--input", str(in_jsonl),
                    "--feature-source", "native_hidden_state",
                    "--threshold-cv-folds", "5",
                    *extra_cli,
                    "--out", str(out_json),
                ])
                self.assertEqual(rc, 0)
                py_art = json.loads(out_json.read_text(encoding="utf-8"))

                l2_js = "true" if "--l2-normalize-input" in extra_cli else "false"
                grp_js = "true" if "--ood-cv-group-duplicates" in extra_cli else "false"
                node_code = (
                    f"import fs from 'node:fs';"
                    f"import {{ fitWhitenedOodIndex, WhitenedMahalanobisBallTree }} from './packages/core/dist/index.js';"
                    f"const rows = fs.readFileSync({json.dumps(str(in_jsonl))}, 'utf8').trim().split('\\n').map(l => JSON.parse(l));"
                    f"const tsArt = fitWhitenedOodIndex({{"
                    f"  vectors: rows.map(r => r.embedding),"
                    f"  languages: rows.map(r => r.language),"
                    f"  strataKeys: rows.map(r => `${{r.language}}:${{r.questionType}}`),"
                    f"  featureSource: 'native_hidden_state',"
                    f"  thresholdCalibrationFolds: 5,"
                    f"  projectionDim: 32,"
                    f"  projectionMode: {ts_mode_js},"
                    f"  l2NormalizeInput: {l2_js},"
                    f"  cvGroupDuplicates: {grp_js},"
                    f"}});"
                    f"const loaded = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(fs.readFileSync({json.dumps(str(out_json))}, 'utf8')));"
                    f"console.log(JSON.stringify({{ tsSha: tsArt.artifactSha256, loadedSha: loaded.artifactSha256, mode: loaded.projectionMode }}));"
                )
                proc = subprocess.run(
                    ["node", "--input-type=module", "-e", node_code],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                ts_out = json.loads(proc.stdout.strip())
                self.assertEqual(py_art["artifactSha256"], ts_out["tsSha"], f"SHA mismatch for mode={mode}")
                self.assertEqual(ts_out["loadedSha"], ts_out["tsSha"])
                self.assertEqual(ts_out["mode"], mode)

    def test_wave_e1_omitted_projection_mode_native_high_dim_and_warnings(self) -> None:
        vecs = [
            [(0.5 if ((i + d) % 3 == 0) else -0.25) for d in range(96)]
            for i in range(40)
        ]
        langs = ["en" if i % 2 == 0 else "ar" for i in range(40)]
        py_auto = ood.fit_whitened_ood_index(
            vectors=vecs,
            feature_source="native_hidden_state",
            languages=langs,
            min_language_samples=20,
            threshold_calibration_folds=5,
            projection_mode=None,
            projection_dim=None,
        )
        self.assertEqual(py_auto["projectionMode"], "pca_residual")
        self.assertEqual(py_auto["dimension"], 32)
        self.assertIn("thresholdTauPerp", py_auto)
        self.assertEqual(py_auto["diagnostics"]["warnings"], [])

        py_warn = ood.fit_whitened_ood_index(
            vectors=vecs,
            feature_source="native_hidden_state",
            projection_mode="sparse_jl",
            projection_dim=32,
            min_eigen_ratio=0.96,
        )
        self.assertIn("MIN_EIGEN_RATIO_HIGH:minEigenRatio=0.9600", py_warn["diagnostics"]["warnings"])
        self.assertIn("NON_PCA_RESIDUAL_HIGH_DIM:rawDim=96,mode=sparse_jl", py_warn["diagnostics"]["warnings"])


if __name__ == "__main__":
    unittest.main()
