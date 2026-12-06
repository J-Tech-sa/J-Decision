#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only behavioral unit tests for Wave 9P-v8 trainer QAT, label smoothing, corpus taxonomy, and v2 holdout firewalls."""

from __future__ import annotations

import collections
import json
import math
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_wave9_polish_corpus as bw9p  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import hf_rlcd_trainer as hf_trainer  # noqa: E402
import schema_validator as sv  # noqa: E402

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


class Wave9V8PrepTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "CPU PyTorch not installed in current interpreter")
    def test_symmetric_label_smoothing_applies_to_binary_k2(self) -> None:
        assert torch is not None and F is not None
        logits_no_ls = torch.tensor([[2.5, -1.0], [-0.4, 1.8]], dtype=torch.float32, requires_grad=True)
        logits_ls = logits_no_ls.detach().clone().requires_grad_(True)
        labels = torch.tensor([0, 1], dtype=torch.long)

        loss_0, m_0 = hf_trainer.compute_wave33_loss(
            student_logits=logits_no_ls,
            valid_k=[2, 2],
            labels=labels,
            primitives=["noul", "noul"],
            label_smoothing=0.0,
            lambda_cal=0.0,
            lambda_logit_l2=0.0,
            lambda_ewc=0.0,
            lambda_coh=0.0,
            lambda_flip=0.0,
            lambda_perm=0.0,
        )
        eps = 0.10
        loss_ls, m_ls = hf_trainer.compute_wave33_loss(
            student_logits=logits_ls,
            valid_k=[2, 2],
            labels=labels,
            primitives=["noul", "noul"],
            label_smoothing=eps,
            lambda_cal=0.0,
            lambda_logit_l2=0.0,
            lambda_ewc=0.0,
            lambda_coh=0.0,
            lambda_flip=0.0,
            lambda_perm=0.0,
        )
        # Exact analytical symmetric binary smoothing: target = [1 - eps/2, eps/2] for y=0, [eps/2, 1 - eps/2] for y=1
        lp0 = F.log_softmax(logits_ls[0], dim=-1)
        lp1 = F.log_softmax(logits_ls[1], dim=-1)
        expected_ce = 0.5 * (
            -((1.0 - eps / 2.0) * lp0[0] + (eps / 2.0) * lp0[1])
            - ((eps / 2.0) * lp1[0] + (1.0 - eps / 2.0) * lp1[1])
        )
        self.assertAlmostEqual(m_ls["lossCe"], float(expected_ce.item()), places=5)
        self.assertGreater(m_ls["lossCe"], m_0["lossCe"] + 0.05)

        loss_ls.backward()
        self.assertIsNotNone(logits_ls.grad)
        assert logits_ls.grad is not None
        self.assertTrue(torch.isfinite(logits_ls.grad).all().item())
        self.assertGreater(float(logits_ls.grad.abs().sum().item()), 0.0)

    @unittest.skipIf(torch is None, "CPU PyTorch not installed in current interpreter")
    def test_per_group_32_symmetric_int4_ste_fake_quant_and_lora_gradients(self) -> None:
        assert torch is not None and nn is not None and F is not None
        torch.manual_seed(20261209)

        # 1. Verify exact symmetric PerGroup(32) quantization levels in [-8, 7] * scale
        w = torch.randn(16, 64, dtype=torch.float32) * 0.4
        w_q = hf_trainer.fake_quant_symmetric_int4_per_group(w, group_size=32)
        self.assertEqual(tuple(w_q.shape), (16, 64))
        w_grp = w.reshape(16, 2, 32)
        wq_grp = w_q.reshape(16, 2, 32)
        scales = (w_grp.abs().amax(dim=-1, keepdim=True) / 7.0).clamp(min=1e-8)
        q_ints = torch.round(wq_grp / scales)
        self.assertTrue(torch.allclose(wq_grp, q_ints * scales, atol=1e-5))
        self.assertGreaterEqual(float(q_ints.min().item()), -8.0)
        self.assertLessEqual(float(q_ints.max().item()), 7.0)
        # Per-element error bounded by half a quantization step
        self.assertLessEqual(float((w_grp - wq_grp).abs().max().item()), float((0.5 * scales).max().item()) + 1e-5)

        # Non-multiple of 32 input dimension must pad/slice cleanly
        w_odd = torch.randn(8, 40, dtype=torch.float32)
        w_odd_q = hf_trainer.fake_quant_symmetric_int4_per_group(w_odd, group_size=32)
        self.assertEqual(tuple(w_odd_q.shape), (8, 40))

        # 2. Tiny CPU Linear+LoRA module with PerGroupInt4QatController
        class TinyLoraLinear(nn.Module):
            def __init__(self, in_f: int, out_f: int, r: int = 4, alpha: float = 8.0) -> None:
                super().__init__()
                self.base_layer = nn.Linear(in_f, out_f, bias=True)
                self.base_layer.weight.requires_grad_(False)
                self.base_layer.bias.requires_grad_(False)
                self.lora_A = nn.ModuleDict({"default": nn.Linear(in_f, r, bias=False)})
                self.lora_B = nn.ModuleDict({"default": nn.Linear(r, out_f, bias=False)})
                nn.init.normal_(self.lora_A["default"].weight, std=0.1)
                nn.init.normal_(self.lora_B["default"].weight, std=0.1)
                self.scaling = {"default": alpha / float(r)}
                self.active_adapters = ["default"]
                self.merged = False
                self.disable_adapters = False

            def forward(self, x: Any) -> Any:
                return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x)) * self.scaling["default"]

        class TinyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([TinyLoraLinear(64, 32, r=4, alpha=8.0)])

            def forward(self, x: Any) -> Any:
                return self.layers[0](x)

        model = TinyModel()
        layer = model.layers[0]
        x = torch.randn(5, 3, 64, dtype=torch.float32, requires_grad=True)
        y_fp = model(x).detach()

        controller = hf_trainer.PerGroupInt4QatController(model, group_size=32, enabled=True)
        self.assertEqual(controller.wrapped_module_count, 1)

        # Forward with QAT matches explicit quantized merged weight exactly and differs from unquantized FP32
        y_qat = model(x)
        w_eff = layer.base_layer.weight + layer.scaling["default"] * (
            layer.lora_B["default"].weight @ layer.lora_A["default"].weight
        )
        w_eff_q_ref = hf_trainer.fake_quant_symmetric_int4_per_group(w_eff, group_size=32)
        y_ref = F.linear(x, w_eff_q_ref, layer.base_layer.bias)
        self.assertTrue(torch.allclose(y_qat, y_ref, atol=1e-5))
        self.assertGreater(float((y_qat.detach() - y_fp).abs().max().item()), 1e-4)

        # Backward through custom STE function matches explicit STE gradients for LoRA A, B, and x
        loss_qat = (y_qat ** 2).mean()
        loss_qat.backward()
        grad_a_qat = layer.lora_A["default"].weight.grad.detach().clone()
        grad_b_qat = layer.lora_B["default"].weight.grad.detach().clone()
        grad_x_qat = x.grad.detach().clone()
        self.assertGreater(float(grad_a_qat.abs().sum().item()), 0.0)
        self.assertGreater(float(grad_b_qat.abs().sum().item()), 0.0)
        self.assertGreater(float(grad_x_qat.abs().sum().item()), 0.0)

        # Compare against explicit STE autograd graph
        layer.lora_A["default"].weight.grad = None
        layer.lora_B["default"].weight.grad = None
        x_ref = x.detach().clone().requires_grad_(True)
        w_eff2 = layer.base_layer.weight + layer.scaling["default"] * (
            layer.lora_B["default"].weight @ layer.lora_A["default"].weight
        )
        y_ref2 = F.linear(x_ref, hf_trainer.fake_quant_symmetric_int4_per_group(w_eff2, group_size=32), layer.base_layer.bias)
        (y_ref2 ** 2).mean().backward()
        self.assertTrue(torch.allclose(grad_a_qat, layer.lora_A["default"].weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(grad_b_qat, layer.lora_B["default"].weight.grad, atol=1e-5))
        self.assertTrue(torch.allclose(grad_x_qat, x_ref.grad, atol=1e-5))

        # Toggle disabled & remove restores unquantized forward identically
        controller.set_enabled(False)
        self.assertTrue(torch.allclose(model(x.detach()), y_fp, atol=1e-6))
        controller.remove()
        self.assertEqual(controller.wrapped_module_count, 0)
        self.assertTrue(torch.allclose(model(x.detach()), y_fp, atol=1e-6))

    @unittest.skipIf(torch is None, "CPU PyTorch not installed in current interpreter")
    def test_eval_split_reports_brier_general_en_replay_and_anti_memorization_warning(self) -> None:
        assert torch is not None and nn is not None

        class MockOut:
            def __init__(self, logits: Any) -> None:
                self.logits = logits

        class MockTokenizer:
            pad_token_id = 0

            def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
                return [1, 2, 3 if "HIT" in text else 4]

        class MockModel(nn.Module):
            def __init__(self, perfect: bool) -> None:
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))
                self.perfect = perfect

            def forward(self, input_ids: Any, **kwargs: Any) -> MockOut:
                bsz, seq = input_ids.shape
                logits = torch.zeros((bsz, seq, 10), dtype=torch.float32)
                for i in range(bsz):
                    is_hit = int(input_ids[i, -1].item()) == 3
                    if self.perfect or is_hit:
                        logits[i, -1, 5] = 4.0
                        logits[i, -1, 6] = -1.0
                    else:
                        logits[i, -1, 5] = -1.0
                        logits[i, -1, 6] = 4.0
                return MockOut(logits)

        tok_map = {"Y": 5, "N": 6}
        val_rows = [
            {
                "id": "v1",
                "prompt": "HIT general en replay",
                "allowed_tokens": ["Y", "N"],
                "target_index": 0,
                "language": "en",
                "source_family": "oss_bigbench_reasoning",
                "is_replay": True,
            },
            {
                "id": "v2",
                "prompt": "MISS general en replay",
                "allowed_tokens": ["Y", "N"],
                "target_index": 0,
                "language": "en",
                "source_family": "oss_qasc_8choice",
                "is_replay": True,
            },
            {
                "id": "v3",
                "prompt": "HIT ar task",
                "allowed_tokens": ["Y", "N"],
                "target_index": 0,
                "language": "ar",
                "source_family": "w9pv8_tool_call_safety",
                "is_replay": False,
            },
        ]
        m_imperfect = hf_trainer._evaluate_hf_val_split(
            MockModel(perfect=False),
            val_rows,
            MockTokenizer(),
            seq_len=32,
            batch_size=2,
            get_tok_id=lambda ch: tok_map[ch],
            supports_logits_to_keep=False,
        )
        self.assertFalse(m_imperfect["antiMemorizationWarning"])
        self.assertEqual(m_imperfect["valGeneralEnReplayCount"], 2)
        self.assertAlmostEqual(m_imperfect["valGeneralEnReplayAcc"], 0.5, places=6)
        self.assertGreater(m_imperfect["valBrier"], 0.1)

        m_perfect = hf_trainer._evaluate_hf_val_split(
            MockModel(perfect=True),
            val_rows,
            MockTokenizer(),
            seq_len=32,
            batch_size=2,
            get_tok_id=lambda ch: tok_map[ch],
            supports_logits_to_keep=False,
        )
        self.assertTrue(m_perfect["antiMemorizationWarning"])
        self.assertAlmostEqual(m_perfect["valAcc"], 1.0, places=6)
        self.assertAlmostEqual(m_perfect["valGeneralEnReplayAcc"], 1.0, places=6)

    def test_v8_score_k5_taxonomy_level1_and_level2_and_contrast_pairs(self) -> None:
        rng = random.Random(20261209)
        rows = bw9p._generate_v8_slice1a_score_k5_query_passage(rng, count_per_lang=100)
        self.assertEqual(len(rows), 200)

        for lang in ("en", "ar"):
            sub = [r for r in rows if r["language"] == lang]
            lvl_counts = collections.Counter(r["target_index"] for r in sub)
            self.assertEqual(dict(lvl_counts), {0: 20, 1: 20, 2: 20, 3: 20, 4: 20})

            lvl1_roles = collections.Counter(r.get("score_taxonomy_role") for r in sub if r["target_index"] == 0)
            self.assertEqual(lvl1_roles["level1_offtopic"], 10)
            self.assertEqual(lvl1_roles["level1_direct_contradiction"], 10)

            lvl2_roles = collections.Counter(r.get("score_taxonomy_role") for r in sub if r["target_index"] == 1)
            self.assertEqual(dict(lvl2_roles), {"level2_wrong_or_repealed": 20})

        # Verify every Level-1 direct contradiction is paired via contrast_pair_id & split_group with a Level-5 compliant row
        by_cp: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in rows:
            if r.get("contrast_pair_id"):
                by_cp[str(r["contrast_pair_id"])].append(r)
        self.assertEqual(len(by_cp), 20)
        for cp_id, pair in by_cp.items():
            self.assertEqual(len(pair), 2, cp_id)
            targets = sorted(r["target_index"] for r in pair)
            self.assertEqual(targets, [0, 4], cp_id)
            self.assertEqual(pair[0]["split_group"], pair[1]["split_group"], cp_id)
            # Same query header + query body (entity/ID overlap between Level 1 contradiction and Level 5 compliant)
            q0 = pair[0]["context_text"].split("\n", 1)[0]
            q1 = pair[1]["context_text"].split("\n", 1)[0]
            self.assertEqual(q0, q1, cp_id)

        for idx, rec in enumerate(rows, start=1):
            self.assertEqual(sv.validate_training_record(rec, idx), [])
            self.assertEqual(fw.check_brand_and_statutory_hygiene(rec), [])
            self.assertIn("<|turn>user", rec["prompt"])
            self.assertIn("<|turn>model", rec["prompt"])

    def test_v8_antonym_coherence_clean_dialects_and_policy_diff_contrasts(self) -> None:
        rng = random.Random(20261209)

        # 1. >= 20 diverse AR antonym verb pairs + zero single-item cloning
        ant_rows = bw9p._generate_v8_slice5_diverse_antonym_coherence(rng, pair_count_ar=60, pair_count_en=30)
        self.assertEqual(len(ant_rows), 180)
        ar_verb_keys = {r["antonym_pair_key"] for r in ant_rows if r["language"] == "ar"}
        self.assertGreaterEqual(len(ar_verb_keys), 20)
        by_pair: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in ant_rows:
            by_pair[str(r["pair_id"])].append(r)
        self.assertEqual(len(by_pair), 90)
        unique_pair_contexts = set()
        for pid, pair in by_pair.items():
            self.assertEqual(len(pair), 2, pid)
            roles = {p["pair_role"] for p in pair}
            self.assertEqual(roles, {"primary", "complement"})
            self.assertEqual(pair[0]["context_text"], pair[1]["context_text"])
            self.assertEqual(pair[0]["target_index"] + pair[1]["target_index"], 1)
            unique_pair_contexts.add(pair[0]["context_text"])
        self.assertEqual(len(unique_pair_contexts), 90)

        # 2. Clean single-intent dialects: zero dialect_zero_pivot, zero contradictory two-ticket gluing
        dial_rows = bw9p._generate_v8_slice4_clean_single_intent_dialects(rng, count=120)
        self.assertEqual(len(dial_rows), 120)
        ks = {len(r["options"]) for r in dial_rows}
        self.assertEqual(ks, {4, 8, 12})
        for idx, r in enumerate(dial_rows, start=1):
            self.assertEqual(r["slice"], "w9pv8_clean_single_intent_dialects")
            self.assertNotIn("dialect_zero_pivot", r["slice"])
            self.assertIs(r.get("single_intent_dialect"), True)
            self.assertNotIn("Colleague note: '", r["context_text"])
            self.assertNotIn("رسالة عميل حجازي", r["context_text"])
            self.assertEqual(sv.validate_training_record(r, idx), [])
            self.assertEqual(fw.check_brand_and_statutory_hygiene(r), [])

        # 3. Adjacent-severity policy_diff contrast pairs (medium/high, high/critical, low/medium)
        pdiff_rows = bw9p._generate_v8_slice3_policy_diff_adjacent_contrasts(rng, pair_count_per_lang=24)
        self.assertEqual(len(pdiff_rows), 96)
        by_cp: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
        for r in pdiff_rows:
            by_cp[str(r["contrast_pair_id"])].append(r)
        self.assertEqual(len(by_cp), 48)
        for cp_id, pair in by_cp.items():
            self.assertEqual(len(pair), 2, cp_id)
            self.assertNotEqual(pair[0]["target_index"], pair[1]["target_index"], cp_id)
            self.assertEqual(pair[0]["split_group"], pair[1]["split_group"], cp_id)

    def test_v8_scaled_build_and_v2_holdout_firewalls_python_and_ts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Build a small synthetic v6 replay source and test scaled v8 end-to-end build
            v6_path = root / "v6-mini.jsonl"
            rng = random.Random(123)
            synth_v6: List[Dict[str, Any]] = []
            for idx in range(160):
                lang = "en" if idx < 120 else "ar"
                sf = (
                    "radix_two_pass_k16_100"
                    if idx < 40
                    else (
                        "oss_bigbench_reasoning"
                        if idx < 80
                        else ("v63_policy_diff_risk" if idx < 120 else "gcc_nca_ecc_triage")
                    )
                )
                synth_v6.append(
                    bw9p._make_w9p_record(
                        rec_id=f"mini-v6-{idx:04d}",
                        slice_name=sf,
                        source_family=sf,
                        language=lang,
                        primitive="choice",
                        domain="ops",
                        drop_domain=False,
                        context_text=f"Synthetic replay context item {idx} for clean v8 test.",
                        instructions="Select category.",
                        question_id="q",
                        options=[("A", "alpha", "Alpha"), ("B", "beta", "Beta")],
                        target_index=idx % 2,
                        split_group=f"mini_sg_{idx}",
                    )
                )
            v6_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in synth_v6) + "\n", encoding="utf-8")
            raw_out = root / "v8-mini-raw.jsonl"
            manifest_out = root / "v8-mini-manifest.json"
            manifest = bw9p.build_wave9p_v8_polish_corpus(
                v6_distilled_path=v6_path,
                raw_out_path=raw_out,
                manifest_out_path=manifest_out,
                seed=20261209,
                scale_factor=0.04,
            )
            self.assertEqual(manifest["massiveRecordCount"], 0)
            self.assertEqual(manifest["bannedDialectZeroPivotCount"], 0)
            self.assertEqual(manifest["arAntonymVerbPairCount"], 24)
            self.assertGreater(manifest["replayCount"], 0)
            self.assertTrue(raw_out.exists())
            self.assertTrue(Path(f"{raw_out}.sha256").exists())

            # 2. Verify Python firewall discovers & enforces v2 holdouts cleanly (graceful when absent, fail-closed when required)
            fake_repo = root / "repo"
            w10 = fake_repo / "benchmarks" / "wave10-holdouts"
            (w10 / "w10-b2-extended-cal").mkdir(parents=True)
            (w10 / "w10-b2-extended-cal" / "test.jsonl").write_text(
                json.dumps({"id": "v1-b2", "contextText": "Wave ten version one benchmark item unique phrase."}) + "\n",
                encoding="utf-8",
            )
            (w10 / "w10-s3-saudi-statutory").mkdir(parents=True)
            (w10 / "w10-s3-saudi-statutory" / "statutory.jsonl").write_text(
                json.dumps({"id": "v1-s3", "contextText": "Statutory version one compliance verification item."}) + "\n",
                encoding="utf-8",
            )
            # Graceful when optional v2 is absent
            suites_v1_only, _ = fw.discover_default_eval_suites(fake_repo)
            names_v1 = {n for n, _ in suites_v1_only}
            self.assertIn("w10_b2_extended_cal", names_v1)
            self.assertIn("w10_s3_saudi_statutory", names_v1)
            self.assertNotIn("w10_b2_extended_cal_v2", names_v1)
            self.assertNotIn("w10_s3_saudi_statutory_v2", names_v1)

            # Fail-closed when require_v2_holdouts=True and v2 is absent
            with self.assertRaisesRegex(FileNotFoundError, "ERR_MISSING_V2_HOLDOUT"):
                fw.discover_default_eval_suites(fake_repo, require_v2_holdouts=True)

            # Now create BOTH v2 holdouts + HOLDOUT-LOCKFILE-v2.sha256
            v2_b2_dir = w10 / "w10-b2-extended-cal-v2"
            v2_b2_dir.mkdir(parents=True)
            v2_b2_canary_text = "Exclusive holdout v2 dialect ticket alpha nine seven five three calibration check."
            for split_f in ("cal.jsonl", "test.jsonl", "ood.jsonl", "symmetry.jsonl"):
                txt = v2_b2_canary_text if split_f == "test.jsonl" else f"Distinct v2 {split_f} holdout verification row."
                (v2_b2_dir / split_f).write_text(json.dumps({"id": f"v2-{split_f}", "contextText": txt}) + "\n", encoding="utf-8")

            v2_s3_canary_text = "Exclusive statutory v2 valid iban and zatca tag seven compliance attestation row."
            v2_s3_file = w10 / "w10-s3-saudi-statutory" / "statutory-v2.jsonl"
            v2_s3_file.write_text(json.dumps({"id": "v2-s3", "contextText": v2_s3_canary_text}) + "\n", encoding="utf-8")
            v2_lock = w10 / "HOLDOUT-LOCKFILE-v2.sha256"
            v2_lock.write_text("0" * 64 + "  w10-s3-saudi-statutory/statutory-v2.jsonl\n", encoding="utf-8")

            suites_v2, _ = fw.discover_default_eval_suites(fake_repo, require_v2_holdouts=True)
            names_v2 = {n for n, _ in suites_v2}
            self.assertIn("w10_b2_extended_cal_v2", names_v2)
            self.assertIn("w10_s3_saudi_statutory_v2", names_v2)
            # Ensure statutory-v2.jsonl is registered strictly under w10_s3_saudi_statutory_v2 (not double-indexed in v1)
            s3_v1_paths = [p.name for n, p in suites_v2 if n == "w10_s3_saudi_statutory"]
            self.assertNotIn("statutory-v2.jsonl", s3_v1_paths)

            cand_rows = [
                {"id": "leak-b2-v2", "source_license": "Apache-2.0", "context_text": v2_b2_canary_text},
                {"id": "leak-s3-v2", "source_license": "Apache-2.0", "context_text": v2_s3_canary_text},
                {"id": "clean-row", "source_license": "Apache-2.0", "context_text": "Completely unrelated sovereign architectural verification memo with distinct vocabulary."},
            ]
            kept, report = fw.run_dedup_firewall(
                cand_rows,
                eval_dirs=suites_v2,
                holdout_lockfile_v2_path=v2_lock,
                mode="filter",
            )
            self.assertEqual([r["id"] for r in kept], ["clean-row"])
            self.assertTrue(report["holdoutLockfileV2Unchanged"])
            self.assertEqual(report["evalSuiteCounts"]["w10_b2_extended_cal_v2"], 4)
            self.assertEqual(report["evalSuiteCounts"]["w10_s3_saudi_statutory_v2"], 1)

            # 3. Verify TS contamination-audit.ts indexes BOTH v2 holdouts & catches leaks + fails closed when missing
            node_bin = shutil.which("node")
            if node_bin:
                sealed_dir = fake_repo / "sealed"
                sealed_dir.mkdir(parents=True)
                for f_name in ("cal.jsonl", "test.jsonl", "ood.jsonl"):
                    (sealed_dir / f_name).write_text(json.dumps({"id": f_name, "contextText": f"Sealed {f_name} distinct sentence."}) + "\n", encoding="utf-8")
                market_dir = fake_repo / "market"
                (market_dir / "decisionpivot-core").mkdir(parents=True)
                (market_dir / "jeval").mkdir(parents=True)
                ab_path = fake_repo / "ab.jsonl"
                ab_path.write_text("", encoding="utf-8")
                dirty_corpus = root / "ts-dirty.jsonl"
                dirty_corpus.write_text(
                    "\n".join(json.dumps(r) for r in cand_rows) + "\n",
                    encoding="utf-8",
                )
                ts_script = r"""
import { runContaminationAudit } from './benchmarks/market-eval/contamination-audit.ts';
const cfg = JSON.parse(process.argv[1]);
const rep = await runContaminationAudit(cfg);
process.stdout.write(JSON.stringify({
  allSuitesClean: rep.allSuitesClean,
  holdoutLockfileV2Sha256: rep.holdoutLockfileV2Sha256 ?? null,
  suites: rep.suites.map(s => ({
    suite: s.suite,
    itemsScanned: s.itemsScanned,
    trainWord5GramOverlaps: s.trainWord5GramOverlaps,
    passedZeroTrainOverlap: s.passedZeroTrainOverlap,
  })),
}));
"""
                cfg = {
                    "corpusPath": str(dirty_corpus),
                    "outPath": str(root / "ts-audit.json"),
                    "sealedDatasetDir": str(sealed_dir),
                    "marketDataDir": str(market_dir),
                    "jAgentAbPath": str(ab_path),
                    "copilotAbPath": str(ab_path),
                    "wave10HoldoutsDir": str(w10),
                    "requireV2Holdouts": True,
                }
                proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", ts_script, json.dumps(cfg)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                ts_out = json.loads(proc.stdout)
                self.assertFalse(ts_out["allSuitesClean"])
                self.assertIsNotNone(ts_out["holdoutLockfileV2Sha256"])
                by_suite = {s["suite"]: s for s in ts_out["suites"]}
                self.assertIn("w10_b2_extended_cal_v2", by_suite)
                self.assertIn("w10_s3_saudi_statutory_v2", by_suite)
                self.assertEqual(by_suite["w10_b2_extended_cal_v2"]["itemsScanned"], 4)
                self.assertEqual(by_suite["w10_s3_saudi_statutory_v2"]["itemsScanned"], 1)
                self.assertFalse(by_suite["w10_b2_extended_cal_v2"]["passedZeroTrainOverlap"])
                self.assertFalse(by_suite["w10_s3_saudi_statutory_v2"]["passedZeroTrainOverlap"])

                # Verify TS contamination-audit.ts fails closed when requireV2Holdouts=true and v2 files are absent
                w10_missing_v2 = fake_repo / "benchmarks" / "wave10-holdouts-v1-only"
                w10_missing_v2.mkdir(parents=True)
                cfg_fail = {**cfg, "wave10HoldoutsDir": str(w10_missing_v2), "requireV2Holdouts": True}
                fail_proc = subprocess.run(
                    [node_bin, "--input-type=module", "-e", ts_script, json.dumps(cfg_fail)],
                    cwd=str(REPO_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(fail_proc.returncode, 0)
                self.assertIn("ERR_MISSING_V2_HOLDOUT", fail_proc.stderr)


if __name__ == "__main__":
    unittest.main()
