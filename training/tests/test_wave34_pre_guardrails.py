#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for Wave 3.4-Pre trainer guardrails and pure-v6 40K polish mix."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Dict, List

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402
import hf_rlcd_trainer as hf_trainer  # noqa: E402
import schema_validator as sv  # noqa: E402

try:
    import torch  # type: ignore

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [10 + (b % 200) for b in text.encode("utf-8")]
        return ([2] + ids) if add_special_tokens else ids


class TestWave34PreTrainerGuardrails(unittest.TestCase):
    def test_dual_cot_thought_gate_when_lambda_cot_lm_zero(self) -> None:
        tok = _ByteTokenizer()
        prompt = bank_builder.compile_prompt_text(
            language="en",
            question_id="q",
            domain="compliance",
            context_text="Check cross-border transfer log under PDPL Article 29 rules.",
            instructions="Pick the compliant option.",
            options=[("A", "allow", "Allow"), ("B", "block", "Block")],
            template_format="gemma_turn",
        )
        poisoned_thought = "[Reasoning Target] compressed rationale that must not leak when lambda_cot_lm=0"
        ids_disabled, labels_disabled = hf_trainer.build_cot_training_sequence(
            prompt,
            poisoned_thought,
            tok,
            max_seq_len=512,
            enable_cot=False,
        )
        self.assertTrue(all(lbl == -100 for lbl in labels_disabled))
        expected_plain_ids = tok.encode(prompt, add_special_tokens=True)
        self.assertEqual(ids_disabled, expected_plain_ids)

        rec = {
            "id": "cot-shuf-1",
            "primitive": "choice",
            "language": "en",
            "domain": "compliance",
            "context_text": "Check cross-border transfer log under PDPL Article 29 rules.",
            "instructions": "Pick the compliant option.",
            "options": [
                {"token": "A", "key": "allow", "description": "Allow"},
                {"token": "B", "key": "block", "description": "Block"},
            ],
            "allowed_tokens": ["A", "B"],
            "target_index": 1,
            "cot_thought": poisoned_thought,
            "cot_eligible": True,
            "prompt": prompt,
        }
        # Default preserve_cot_thought=True keeps Wave 3.3e CoT shuffle skip intact
        kept_rec = hf_trainer.permute_choice_record_options(dict(rec), random.Random(3), template_format="gemma_turn")
        self.assertNotIn("_shuffle_perm", kept_rec)
        self.assertIn("cot_thought", kept_rec)

        # When lambda_cot_lm == 0.0 (preserve_cot_thought=False), shuffling works and strips cot_thought
        shuf_rec = None
        for seed in range(1, 20):
            cand = hf_trainer.permute_choice_record_options(
                dict(rec),
                random.Random(seed),
                template_format="gemma_turn",
                preserve_cot_thought=False,
            )
            if "_shuffle_perm" in cand:
                shuf_rec = cand
                break
        self.assertIsNotNone(shuf_rec)
        assert shuf_rec is not None
        self.assertEqual(shuf_rec["_shuffle_perm"], [1, 0])
        self.assertEqual(shuf_rec["target_index"], 0)
        self.assertNotIn("cot_thought", shuf_rec)
        self.assertNotIn("cot_eligible", shuf_rec)

    def test_resumed_peft_parity_and_12b_ungating(self) -> None:
        prof12 = hf_trainer.FULL_DEPTH_PROFILES["12b"]
        self.assertIsNone(prof12.conditional_gate)

        ok_model = types.SimpleNamespace(
            peft_config={"default": types.SimpleNamespace(r=64, lora_alpha=128.0)}
        )
        hf_trainer.assert_resumed_peft_parity(ok_model, lora_rank=64, lora_alpha=128.0)

        bad_rank = types.SimpleNamespace(
            peft_config={"default": types.SimpleNamespace(r=32, lora_alpha=128.0)}
        )
        with self.assertRaisesRegex(RuntimeError, "ERR_RESUME_ADAPTER_CONFIG_MISMATCH"):
            hf_trainer.assert_resumed_peft_parity(bad_rank, lora_rank=64, lora_alpha=128.0)

        bad_alpha = types.SimpleNamespace(
            peft_config={"default": types.SimpleNamespace(r=64, lora_alpha=64.0)}
        )
        with self.assertRaisesRegex(RuntimeError, "ERR_RESUME_ADAPTER_CONFIG_MISMATCH"):
            hf_trainer.assert_resumed_peft_parity(bad_alpha, lora_rank=64, lora_alpha=128.0)

        missing_cfg = types.SimpleNamespace(peft_config={})
        with self.assertRaisesRegex(RuntimeError, "ERR_RESUME_ADAPTER_CONFIG_MISMATCH"):
            hf_trainer.assert_resumed_peft_parity(missing_cfg, lora_rank=64, lora_alpha=128.0)

        self.assertEqual(hf_trainer.resolve_replay_anchor_mode(None, True), "resumed")
        self.assertEqual(hf_trainer.resolve_replay_anchor_mode(None, False), "base")
        self.assertEqual(hf_trainer.resolve_replay_anchor_mode("base", True), "base")
        self.assertEqual(hf_trainer.resolve_replay_anchor_mode("resumed", False), "resumed")

        # 12B dry-run plan works cleanly without ERR_WAVE34_GATE_LOCKED
        plan_12 = hf_trainer.build_dry_run_plan(prof12)
        self.assertIsNone(plan_12["conditionalGate"])

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_factored_resume_ewc_matches_dense_frobenius_value_and_gradient(self) -> None:
        torch.manual_seed(20261128)
        r = 8
        d_in = 16
        d_out = 24
        ewc_scale_sq = 4.0  # (alpha/r)^2 = (16/8)^2

        a0_init = torch.randn(r, d_in, dtype=torch.bfloat16) * 0.05
        b0_init = torch.randn(d_out, r, dtype=torch.bfloat16) * 0.05

        p_a = torch.nn.Parameter(a0_init.clone())
        p_b = torch.nn.Parameter(b0_init.clone())
        anchors = hf_trainer.build_midlayer_ewc_anchors([(p_a, p_b)], anchor_to_current=True)

        # At exact resumed initialization, factored EWC delta MUST be 0.0
        zero_loss = hf_trainer.compute_factored_midlayer_ewc_loss(
            anchors,
            ewc_scale_sq=ewc_scale_sq,
            device=p_a.device,
        )
        self.assertLessEqual(float(zero_loss.item()), 1e-6)

        # Perturb weights and compare factored trace identity vs dense ||B A - B0 A0||_F^2
        delta_a = torch.randn(r, d_in, dtype=torch.float32) * 0.03
        delta_b = torch.randn(d_out, r, dtype=torch.float32) * 0.03
        p_a_fact = torch.nn.Parameter((a0_init.float() + delta_a))
        p_b_fact = torch.nn.Parameter((b0_init.float() + delta_b))
        fact_anchors = [(p_a_fact, p_b_fact, anchors[0][2], anchors[0][3], anchors[0][4])]
        fact_loss = hf_trainer.compute_factored_midlayer_ewc_loss(
            fact_anchors,
            ewc_scale_sq=ewc_scale_sq,
            device=p_a_fact.device,
        )
        fact_loss.backward()

        p_a_dense = torch.nn.Parameter((a0_init.float() + delta_a))
        p_b_dense = torch.nn.Parameter((b0_init.float() + delta_b))
        dense_diff = (p_b_dense @ p_a_dense) - (b0_init.float() @ a0_init.float())
        dense_loss = ewc_scale_sq * torch.sum(dense_diff * dense_diff)
        dense_loss.backward()

        self.assertAlmostEqual(float(fact_loss.item()), float(dense_loss.item()), places=4)
        self.assertLess(float((p_a_fact.grad - p_a_dense.grad).abs().max().item()), 1e-4)
        self.assertLess(float((p_b_fact.grad - p_b_dense.grad).abs().max().item()), 1e-4)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_scoped_rag_score_ce_weight_and_batch_normalized_rps(self) -> None:
        logits = torch.tensor(
            [
                [0.2, 0.4, 1.5, -0.3, -0.8],  # score RAG (v63)
                [0.2, 0.4, 1.5, -0.3, -0.8],  # score non-RAG (oasst1)
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        labels = torch.tensor([2, 2], dtype=torch.long)

        # Base CE=1.0 vs scoped rag_score_ce_weight=1.4 only boosts row 0, NOT row 1
        _, m_base = hf_trainer.compute_wave33_loss(
            student_logits=logits.detach(),
            valid_k=[5, 5],
            labels=labels,
            primitives=["score", "score"],
            source_families=["v63_retrieval_evidence_grade", "oss_oasst1_ordinal_score"],
            score_ce_weight=1.0,
            rag_score_ce_weight=None,
        )
        _, m_rag = hf_trainer.compute_wave33_loss(
            student_logits=logits.detach(),
            valid_k=[5, 5],
            labels=labels,
            primitives=["score", "score"],
            source_families=["v63_retrieval_evidence_grade", "oss_oasst1_ordinal_score"],
            score_ce_weight=1.0,
            rag_score_ce_weight=1.4,
        )
        self.assertAlmostEqual(m_rag["lossCe"], m_base["lossCe"] * 1.2, places=5)

        # Non-RAG score_ce_weight still strictly capped at 1.0
        with self.assertRaisesRegex(ValueError, "ERR_INVALID_SCORE_CE_WEIGHT"):
            hf_trainer.compute_wave33_loss(
                student_logits=logits.detach(),
                valid_k=[5, 5],
                labels=labels,
                primitives=["score", "score"],
                score_ce_weight=1.2,
            )

        # Scoped RAG weight capped at 1.5
        with self.assertRaisesRegex(ValueError, "ERR_INVALID_RAG_SCORE_CE_WEIGHT"):
            hf_trainer.compute_wave33_loss(
                student_logits=logits.detach(),
                valid_k=[5, 5],
                labels=labels,
                primitives=["score", "score"],
                rag_score_ce_weight=1.55,
            )

        # Verify L_rps stays batch-normalized (1 score row in batch=8 contributes 1/8 of single-row value)
        # and rejects unvalidated lambda_rps > 1.0
        logits_single = torch.tensor([[0.1, 0.2, 1.4, -0.5, -0.7]], dtype=torch.float32)
        _, m_rps_1 = hf_trainer.compute_wave33_loss(
            student_logits=logits_single,
            valid_k=[5],
            labels=torch.tensor([2], dtype=torch.long),
            primitives=["score"],
            lambda_rps=0.20,
            normalize_aux_by_batch=True,
        )
        logits_8 = torch.cat([logits_single, torch.zeros((7, 5), dtype=torch.float32)], dim=0)
        _, m_rps_8 = hf_trainer.compute_wave33_loss(
            student_logits=logits_8,
            valid_k=[5] + [2] * 7,
            labels=torch.tensor([2] + [0] * 7, dtype=torch.long),
            primitives=["score"] + ["noul"] * 7,
            lambda_rps=0.20,
            normalize_aux_by_batch=True,
        )
        self.assertAlmostEqual(m_rps_8["lossRps"], m_rps_1["lossRps"] / 8.0, places=6)

        with self.assertRaisesRegex(ValueError, "ERR_INVALID_LAMBDA_RPS"):
            hf_trainer.compute_wave33_loss(
                student_logits=logits_single,
                valid_k=[5],
                labels=torch.tensor([2], dtype=torch.long),
                primitives=["score"],
                lambda_rps=1.5,
            )

    def test_build_polish_40k_corpus_strips_cot_balances_k_and_tags_replay(self) -> None:
        # Build synthetic distilled-v6 fixture with K=9..16, K=20..30, v63_* permuted, cot_thought, and score rows
        base, _, _ = bank_builder.build_v6_clean_corpus(
            target_count=240,
            seed=707,
            template_format="gemma_turn",
            eval_dirs=(),
            lockfile_path=None,
            equalized_perm_target_per_lang=8,
            coherence_pair_count=20,
            cot_target_count=40,
        )
        # Inject teacher_probs + synthetic cot_thought + K=9..16 / K=20..30 + v63_policy_diff_risk permuted rows
        for idx, r in enumerate(base):
            k_len = len(r["allowed_tokens"])
            r["teacher_probs"] = [0.7 if j == r["target_index"] else 0.3 / max(1, k_len - 1) for j in range(k_len)]
            if r.get("cot_eligible"):
                r["cot_thought"] = f"Sample rationale #{idx}"
            if idx < 16 and r["primitive"] == "choice" and not r.get("pair_id") and not r.get("contrast_pair_id"):
                r["source_family"] = "v63_policy_diff_risk"
                r["slice"] = "v63_policy_diff_risk"
        # Add K=12 and K=24 single-pass rows
        for k_sz, sf_k in ((12, "oss_banking77_k9_30"), (24, "oss_dbpedia_k9_30")):
            for m in range(20):
                opts = [(bank_builder.CANONICAL_ALPHA_62[i], f"k_{i}", f"Option {i}") for i in range(k_sz)]
                rec = bank_builder._make_record(
                    rec_id=f"syn-{sf_k}-{m}",
                    track="track_a_oss_en",
                    slice_name=sf_k,
                    source_family=sf_k,
                    language="en",
                    primitive="choice",
                    domain="routing",
                    context_text=f"Synthetic {sf_k} classification case #{m} with sufficient domain context padding for testing polish sampling.",
                    instructions="Select the matching category.",
                    question_id="q",
                    options=opts,
                    target_index=m % k_sz,
                    split_group=f"syn_{sf_k}_{m}",
                    template_format="gemma_turn",
                )
                rec["teacher_probs"] = [0.6 if j == rec["target_index"] else 0.4 / (k_sz - 1) for j in range(k_sz)]
                base.append(rec)

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_p = tdir / "v6-distilled.jsonl"
            out_p = tdir / "polish.jsonl"
            with src_p.open("w", encoding="utf-8") as fh:
                for r in base:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            kept, manifest, audit = bank_builder.build_polish_40k_corpus(
                v6_distilled_source=src_p,
                target_count=120,
                seed=20261128,
                template_format="gemma_turn",
                eval_dirs=(),
                lockfile_path=None,
                replay_fraction=0.10,
            )
            with out_p.open("w", encoding="utf-8") as fh:
                for r in kept:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            self.assertTrue(audit["ok"])
            self.assertTrue(manifest["polish40k"])
            self.assertEqual(len(kept), 120)
            self.assertFalse(any("cot_thought" in r or "cot_eligible" in r for r in kept))
            pstats = manifest["polish40kStats"]
            self.assertGreater(pstats["strippedCotThoughtCount"], 0)
            self.assertGreater(pstats["replayTotalCount"], 0)
            ok_sv, _, errs = sv.validate_training_corpus(out_p, require_split_group=True)
            self.assertTrue(ok_sv, errs)

    def test_offload_frozen_tables_bit_exact_and_exec_device(self) -> None:
        if not HAS_TORCH:
            self.skipTest("Requires PyTorch")
        import copy
        import torch
        import torch.nn as nn
        import hf_rlcd_trainer as trainer

        class MockLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.embed_tokens = nn.Embedding(16, 8)
                self.embed_tokens_per_layer = nn.Embedding(16, 8)
                self.proj = nn.Linear(8, 12, bias=False)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                x = self.embed_tokens(input_ids) + self.embed_tokens_per_layer(input_ids)
                return self.proj(x)

        class MockComposite(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.language_model = MockLM()
                self.vision_tower = nn.Linear(4, 4)
                self.audio_tower = nn.Linear(4, 4)

        class MockTop(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.model = MockComposite()
                self.lm_head = nn.Linear(8, 16, bias=False)
                self.lm_head.weight = self.model.language_model.embed_tokens.weight

            def tie_weights(self) -> None:
                self.lm_head.weight = self.model.language_model.embed_tokens.weight

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                h = self.model.language_model(input_ids)
                return self.lm_head(h[..., :8])

        torch.manual_seed(42)
        ref_model = MockTop()
        offload_model = copy.deepcopy(ref_model)
        offload_model.tie_weights()

        exec_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if exec_dev.type == "cuda":
            ref_model = ref_model.to(exec_dev)

        x_ids = torch.tensor([[1, 5, 9, 13]], dtype=torch.long, device=exec_dev)
        with torch.no_grad():
            y_ref = ref_model(x_ids).detach().cpu()

        hooks = trainer._place_model_with_offloaded_frozen_tables(offload_model, exec_dev)
        try:
            self.assertEqual(offload_model.model.language_model.embed_tokens_per_layer.weight.device.type, "cpu")
            self.assertFalse(offload_model.model.language_model.embed_tokens_per_layer.weight.requires_grad)
            self.assertEqual(offload_model.model.vision_tower.weight.device.type, "cpu")
            self.assertEqual(offload_model.model.audio_tower.weight.device.type, "cpu")
            self.assertEqual(offload_model.model.language_model.proj.weight.device, exec_dev)
            self.assertEqual(offload_model.lm_head.weight.device, exec_dev)
            self.assertIs(offload_model.lm_head.weight, offload_model.model.language_model.embed_tokens.weight)
            self.assertEqual(trainer._resolve_exec_device(offload_model), exec_dev)
            with torch.no_grad():
                y_off = offload_model(x_ids).detach().cpu()
            self.assertEqual(float((y_ref - y_off).abs().max().item()), 0.0)
        finally:
            for h in hooks:
                h.remove()


if __name__ == "__main__":
    unittest.main()
