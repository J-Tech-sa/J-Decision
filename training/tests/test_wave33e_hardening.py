#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for Wave 3.3e trainer, topology, and corpus/CoT hardening."""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Tuple

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import distill_offline_teachers as distill  # noqa: E402
import fetch_permissive_oss_corpora as oss_fetch  # noqa: E402
import hf_rlcd_trainer as hf_trainer  # noqa: E402
import schema_validator as sv  # noqa: E402

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _DummyLinear:
    pass


class _DummyNamedModel:
    def __init__(self, module_names: List[str], *, config: object) -> None:
        self._modules_list: List[Tuple[str, object]] = [(n, _DummyLinear()) for n in module_names]
        self.config = config

    def named_modules(self) -> List[Tuple[str, object]]:
        return self._modules_list


def _make_12b_config(*, k_eq_v: bool = True, num_layers: int = 48, full_indices: Tuple[int, ...] = hf_trainer.EXPECTED_12B_K_EQ_V_LAYERS) -> object:
    layer_types = ["full_attention" if i in full_indices else "sliding_attention" for i in range(num_layers)]
    text_cfg = types.SimpleNamespace(
        num_hidden_layers=num_layers,
        attention_k_eq_v=k_eq_v,
        layer_types=layer_types,
    )
    return types.SimpleNamespace(
        _name_or_path="google/gemma-4-12b-it",
        text_config=text_cfg,
    )


class _ByteTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = True) -> List[int]:
        ids = [10 + (b % 200) for b in text.encode("utf-8")]
        return ([2] + ids) if add_special_tokens else ids


class TestWave33eTrainerHardening(unittest.TestCase):
    def test_12b_topology_parity_passes_and_fails_closed(self) -> None:
        prof12 = hf_trainer.FULL_DEPTH_PROFILES["12b"]
        topo_12 = hf_trainer.build_gemma4_layer_topology(prof12)
        self.assertEqual(len(topo_12), 328)
        valid_model = _DummyNamedModel(topo_12, config=_make_12b_config())
        discovered = hf_trainer.discover_lora_target_modules(valid_model, prof12)
        self.assertEqual(len(discovered), 328)

        audit = hf_trainer.assert_model_topology_parity(
            valid_model,
            prof12,
            target_modules=discovered,
            model_src="google/gemma-4-12b-it",
        )
        self.assertEqual(audit["targetModuleCount"], 328)
        self.assertEqual(audit["midLid"], 26)

        # Fail closed when v_proj slips onto k_eq_v layer blk.5
        bad_with_v = list(discovered) + ["model.layers.5.self_attn.v_proj"]
        with self.assertRaisesRegex(RuntimeError, "ERR_12B_TOPOLOGY_MISMATCH"):
            hf_trainer.assert_model_topology_parity(valid_model, prof12, target_modules=bad_with_v)

        # Fail closed when v_proj is missing from non-k_eq_v layer blk.4
        bad_missing_v = [m for m in discovered if m != "model.layers.4.self_attn.v_proj"]
        with self.assertRaisesRegex(RuntimeError, "ERR_12B_TOPOLOGY_MISMATCH"):
            hf_trainer.assert_model_topology_parity(valid_model, prof12, target_modules=bad_missing_v)

        # Fail closed when attention_k_eq_v is False
        bad_cfg_k_eq_v = _DummyNamedModel(topo_12, config=_make_12b_config(k_eq_v=False))
        with self.assertRaisesRegex(RuntimeError, "ERR_12B_TOPOLOGY_MISMATCH"):
            hf_trainer.assert_model_topology_parity(bad_cfg_k_eq_v, prof12, target_modules=discovered)

        # Fail closed when full_attention pattern mismatches {5,11,17,23,29,35,41,47}
        bad_layer_types = _DummyNamedModel(topo_12, config=_make_12b_config(full_indices=(5, 11, 17, 23)))
        with self.assertRaisesRegex(RuntimeError, "ERR_12B_TOPOLOGY_MISMATCH"):
            hf_trainer.assert_model_topology_parity(bad_layer_types, prof12, target_modules=discovered)

        # Fail closed on wrong HF Hub ID
        with self.assertRaisesRegex(RuntimeError, "ERR_12B_TOPOLOGY_MISMATCH"):
            hf_trainer.assert_model_topology_parity(
                valid_model,
                prof12,
                target_modules=discovered,
                model_src="google/gemma-4-E4B-it",
            )

    def test_12b_dry_run_plan_and_cli_score_ce_weight_cap(self) -> None:
        plan_12 = hf_trainer.build_dry_run_plan(hf_trainer.FULL_DEPTH_PROFILES["12b"])
        self.assertEqual(plan_12["targetModuleCount"], 328)
        self.assertEqual(plan_12["midLayerOodAnchor"], "0..26")
        defaults = plan_12["wave33cRecipeDefaults"]
        self.assertEqual(defaults["scoreCeWeight"], 1.0)
        self.assertEqual(defaults["lambdaEwc"], 0.06)
        self.assertEqual(defaults["cohLogitSymWeight"], 0.5)
        self.assertEqual(defaults["permTemp"], 2.0)
        self.assertEqual(defaults["permLogitWeight"], 0.65)
        self.assertEqual(defaults["lambdaCotLm"], 0.35)
        self.assertEqual(defaults["saveCheckpointsAt"], [0.25, 0.5, 0.75])
        self.assertIn("--save-checkpoints-at 0.25 0.5 0.75", plan_12["commands"]["wave33cFull150k"])

        with self.assertRaises(SystemExit) as cm:
            hf_trainer.main(["--dry-run-plan", "--score-ce-weight", "1.25"])
        self.assertNotEqual(cm.exception.code, 0)

    def test_cot_training_sequence_truncation_and_shuffle_skip(self) -> None:
        tok = _ByteTokenizer()
        long_ctx = "clause-evidence " * 25
        prompt = bank_builder.compile_prompt_text(
            language="en",
            question_id="q",
            domain="compliance",
            context_text=long_ctx,
            instructions="Pick the compliant policy action.",
            options=[("A", "allow", "Allow action"), ("B", "block", "Block action")],
            template_format="gemma_turn",
        )
        thought = "Clause evidence points to option B."
        ids_full, labels_full = hf_trainer.build_cot_training_sequence(prompt, thought, tok, max_seq_len=1024)
        self.assertEqual(len(ids_full), len(labels_full))
        supervised_ids = [tid for tid, lbl in zip(ids_full, labels_full) if lbl != -100]
        expected_thought_ids = tok.encode(f"{thought}<channel|>", add_special_tokens=False)
        self.assertEqual(supervised_ids, expected_thought_ids)
        # Answer suffix remains masked as -100 so RLCD handles the answer logit cleanly
        self.assertTrue(all(lbl == -100 for lbl in labels_full[-5:]))

        # Head/tail truncation trims prefix while keeping 100% of thought + Answer: [ intact
        ids_trunc, labels_trunc = hf_trainer.build_cot_training_sequence(prompt, thought, tok, max_seq_len=140)
        self.assertLessEqual(len(ids_trunc), 140)
        self.assertEqual([lbl for lbl in labels_trunc if lbl != -100], expected_thought_ids)

        # Standard non-CoT prompt yields all -100 lm_labels
        _, labels_plain = hf_trainer.build_cot_training_sequence(prompt, None, tok, max_seq_len=256)
        self.assertTrue(all(lbl == -100 for lbl in labels_plain))

        # Online option shuffle must skip records carrying pre-answer cot_thought
        rec_with_cot = {
            "id": "cot-skip-1",
            "primitive": "choice",
            "language": "en",
            "context_text": long_ctx,
            "instructions": "Pick the compliant policy action.",
            "options": [
                {"token": "A", "key": "allow", "description": "Allow action"},
                {"token": "B", "key": "block", "description": "Block action"},
            ],
            "allowed_tokens": ["A", "B"],
            "target_index": 1,
            "cot_thought": thought,
            "prompt": prompt,
        }
        after = hf_trainer.permute_choice_record_options(dict(rec_with_cot), random.Random(7), template_format="gemma_turn")
        self.assertEqual(after["allowed_tokens"], ["A", "B"])
        self.assertNotIn("_shuffle_perm", after)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_restored_l_coh_exact_formula_and_undiluted(self) -> None:
        logits_pair = torch.tensor([[1.8, -0.4], [-0.2, 0.7]], dtype=torch.float32, requires_grad=True)
        labels_pair = torch.tensor([0, 1], dtype=torch.long)

        # Exact reference calculation matching rlcd_lora_trainer.py
        with torch.no_grad():
            p_a_yes = F.softmax(logits_pair[0:1], dim=-1)[0, 0]
            p_b_yes = F.softmax(logits_pair[1:2], dim=-1)[0, 0]
            p_a_gold = p_a_yes
            p_b_gold = 1.0 - p_b_yes
            a_is_anchor = bool((p_a_gold >= p_b_gold).item())
            p_weak = p_b_yes if a_is_anchor else p_a_yes
            p_anchor = p_a_yes if a_is_anchor else p_b_yes
            prob_err = torch.abs(p_weak - (1.0 - p_anchor))
            delta_a = logits_pair[0, 0] - logits_pair[0, 1]
            delta_b = logits_pair[1, 0] - logits_pair[1, 1]
            expected_coh = float((prob_err ** 2 + 0.5 * prob_err + 0.5 * F.smooth_l1_loss(delta_a + delta_b, torch.zeros_like(delta_a), beta=0.5)).item())

        loss_2, m_2 = hf_trainer.compute_wave33_loss(
            student_logits=logits_pair,
            valid_k=[2, 2],
            labels=labels_pair,
            primitives=["noul", "noul"],
            pair_ids=["c1", "c1"],
            pair_roles=["primary", "complement"],
            coh_logit_sym_weight=0.5,
            normalize_aux_by_batch=True,
        )
        loss_2.backward()
        self.assertAlmostEqual(m_2["lossCoh"], expected_coh, places=5)

        # Adding 6 standalone rows (B=8) MUST NOT dilute lossCoh even when normalize_aux_by_batch=True!
        padded_logits = torch.cat(
            [logits_pair.detach(), torch.tensor([[0.5, -0.5]] * 6, dtype=torch.float32)],
            dim=0,
        ).requires_grad_(True)
        padded_labels = torch.cat([labels_pair, torch.zeros(6, dtype=torch.long)], dim=0)
        _, m_8 = hf_trainer.compute_wave33_loss(
            student_logits=padded_logits,
            valid_k=[2] * 8,
            labels=padded_labels,
            primitives=["noul"] * 8,
            pair_ids=["c1", "c1"] + [None] * 6,
            pair_roles=["primary", "complement"] + [None] * 6,
            coh_logit_sym_weight=0.5,
            normalize_aux_by_batch=True,
        )
        self.assertAlmostEqual(m_8["lossCoh"], m_2["lossCoh"], places=6)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_restored_l_perm_heated_jsd_and_undiluted(self) -> None:
        # Original order [0, 1, 2, 3], permuted order moves [0,1,2,3] -> indices inv=[2, 0, 3, 1]
        z_o = torch.tensor([2.1, -0.3, 0.4, -1.2], dtype=torch.float32)
        z_p_aligned = torch.tensor([1.1, 0.2, 0.9, -0.8], dtype=torch.float32)
        perm = [1, 3, 0, 2]
        inv = [0] * 4
        for new_i, old_i in enumerate(perm):
            inv[old_i] = new_i
        z_p_raw = z_p_aligned[torch.tensor(perm, dtype=torch.long)]
        logits_2 = torch.stack([z_o, z_p_raw], dim=0).requires_grad_(True)

        t_perm = 2.0
        with torch.no_grad():
            lpo = F.log_softmax(z_o / t_perm, dim=-1)
            lpp = F.log_softmax(z_p_aligned / t_perm, dim=-1)
            po = torch.exp(lpo)
            pp = torch.exp(lpp)
            lm = torch.log(0.5 * (po + pp))
            jsd_t = 0.5 * (torch.sum(po * (lpo - lm)) + torch.sum(pp * (lpp - lm))) * (t_perm * t_perm)
            lsym = F.smooth_l1_loss(z_o - z_o.mean(), z_p_aligned - z_p_aligned.mean(), beta=0.5)
            expected_perm = float((jsd_t + 0.65 * lsym).item())

        _, m_2 = hf_trainer.compute_wave33_loss(
            student_logits=logits_2,
            valid_k=[4, 4],
            labels=torch.tensor([0, inv[0]], dtype=torch.long),
            primitives=["choice", "choice"],
            pair_ids=["p1", "p1"],
            pair_roles=["primary", "permuted"],
            inv_perm_indices=[None, inv],
            perm_temp=2.0,
            perm_logit_weight=0.65,
            normalize_aux_by_batch=True,
        )
        self.assertAlmostEqual(m_2["lossPerm"], expected_perm, places=5)

        logits_8 = torch.cat([logits_2.detach(), torch.zeros((6, 4), dtype=torch.float32)], dim=0).requires_grad_(True)
        _, m_8 = hf_trainer.compute_wave33_loss(
            student_logits=logits_8,
            valid_k=[4] * 8,
            labels=torch.tensor([0, inv[0]] + [0] * 6, dtype=torch.long),
            primitives=["choice"] * 8,
            pair_ids=["p1", "p1"] + [None] * 6,
            pair_roles=["primary", "permuted"] + [None] * 6,
            inv_perm_indices=[None, inv] + [None] * 6,
            perm_temp=2.0,
            perm_logit_weight=0.65,
            normalize_aux_by_batch=True,
        )
        self.assertAlmostEqual(m_8["lossPerm"], m_2["lossPerm"], places=6)

    @unittest.skipUnless(HAS_TORCH, "Requires PyTorch")
    def test_score_ce_weight_bounds_and_mixed_cot_lm_loss_backward(self) -> None:
        s_logits = torch.tensor([[0.8, 0.2, 0.1], [0.2, 1.1, -0.3]], dtype=torch.float32, requires_grad=True)
        for bad_w in (0.0, -0.5, 1.01, 1.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "ERR_INVALID_SCORE_CE_WEIGHT"):
                hf_trainer.compute_wave33_loss(
                    student_logits=s_logits,
                    valid_k=[3, 3],
                    labels=torch.tensor([0, 1], dtype=torch.long),
                    primitives=["score", "choice"],
                    score_ce_weight=bad_w,
                )

        # Mixed batch: row 0 has 3 pre-answer thought tokens, row 1 is standard 0-token RLCD (all -100)
        seq_logits = torch.randn((2, 8, 12), dtype=torch.float32, requires_grad=True)
        lm_labels = torch.tensor(
            [
                [-100, -100, -100, 4, 7, 9, -100, -100],
                [-100, -100, -100, -100, -100, -100, -100, -100],
            ],
            dtype=torch.long,
        )
        cot_lm_loss = hf_trainer.compute_cot_lm_loss(seq_logits, lm_labels)
        last_logits = seq_logits[:, -1, :3]
        total, metrics = hf_trainer.compute_wave33_loss(
            student_logits=last_logits,
            valid_k=[3, 2],
            labels=torch.tensor([1, 0], dtype=torch.long),
            primitives=["choice", "noul"],
            score_ce_weight=0.8,
            cot_lm_loss=cot_lm_loss,
            lambda_cot_lm=0.35,
        )
        total.backward()
        self.assertGreater(metrics["lossCotLm"], 0.0)
        self.assertAlmostEqual(metrics["lossCotLm"], float(cot_lm_loss.detach().item()), places=5)
        # Thought supervision acts at positions (2, 3, 4) predicting (3, 4, 5); row 1 has zero LM gradient at pos 2
        self.assertGreater(float(seq_logits.grad[0, 2].abs().sum().item()), 0.0)
        self.assertEqual(float(seq_logits.grad[1, 2].abs().sum().item()), 0.0)


class TestWave33eCorpusAndConciseCotPipeline(unittest.TestCase):
    def test_wave33e_oss_normalizers_k9_30_legallens_and_oasst1_score(self) -> None:
        # LegalLensNLI "Contradict" casing
        ll = oss_fetch.normalize_oss_row(
            "legallens_nli",
            {
                "premise": "A corporate employer collected fingerprints from warehouse staff without written consent under BIPA.",
                "hypothesis": "The employer complied fully with biometric prior-consent notice duties.",
                "legal_act": "privacy",
                "label": "Contradict",
            },
            idx=12,
        )
        self.assertEqual(len(ll), 1)
        self.assertEqual(ll[0]["target_index"], 1)

        # DBPedia K=9..30 single-pass
        l1s = ["Agent", "Device", "Event", "Place", "Species", "SportsSeason", "TopicalConcept", "UnitOfWork", "Work"]
        l2_agent = [f"AgentSub_{i:02d}" for i in range(30)]
        l2_place = [f"PlaceSub_{i:02d}" for i in range(16)]
        l2_groups = {"Agent": l2_agent, "Place": l2_place}
        l2_all = l2_agent + l2_place
        r_l1 = oss_fetch.normalize_oss_row(
            "dbpedia_classes_k9_30",
            {"text": "William Massey served as Senator in the late 19th century.", "l1": "Agent", "l2": "AgentSub_03", "_l1_labels": l1s, "_l2_groups": l2_groups, "_l2_all": l2_all},
            idx=4,
        )
        self.assertEqual(len(r_l1[0]["allowed_tokens"]), 9)
        self.assertIsNone(r_l1[0].get("radix_stage"))
        r_place = oss_fetch.normalize_oss_row(
            "dbpedia_classes_k9_30",
            {"text": "Mount Robson stands prominently inside British Columbia.", "l1": "Place", "l2": "PlaceSub_05", "_l1_labels": l1s, "_l2_groups": l2_groups, "_l2_all": l2_all},
            idx=1,
        )
        self.assertEqual(len(r_place[0]["allowed_tokens"]), 16)
        r_agent = oss_fetch.normalize_oss_row(
            "dbpedia_classes_k9_30",
            {"text": "Marie Curie conducted foundational radioactivity experiments.", "l1": "Agent", "l2": "AgentSub_02", "_l1_labels": l1s, "_l2_groups": l2_groups, "_l2_all": l2_all},
            idx=5,
        )
        self.assertEqual(len(r_agent[0]["allowed_tokens"]), 30)

        # banking77_singlepass + massive_singlepass EN/AR
        pool_bank = [f"intent_{i:02d}" for i in range(77)]
        b_row = oss_fetch.normalize_oss_row(
            "banking77_singlepass",
            {"text": "My physical card never arrived after two weeks.", "label_text": "intent_11", "_candidate_pool": pool_bank},
            idx=1,
        )
        self.assertTrue(9 <= len(b_row[0]["allowed_tokens"]) <= 28)
        self.assertIsNone(b_row[0].get("radix_stage"))

        pool_mass = [f"alarm_{i:02d}" for i in range(60)]
        m_ar = oss_fetch.normalize_oss_row(
            "massive_singlepass",
            {"text": "أيقظني غداً الساعة السابعة صباحاً", "label_text": "alarm_04", "lang": "ar", "_candidate_pool": pool_mass},
            idx=2,
        )
        self.assertEqual(m_ar[0]["language"], "ar")
        self.assertTrue(9 <= len(m_ar[0]["allowed_tokens"]) <= 28)

        # oasst1_score 1..5 non-RAG human quality scoring
        s1 = oss_fetch.normalize_oss_row(
            "oasst1_score",
            {
                "parent_id": "p_1",
                "parent_text": "Explain how HTTPS certificates establish identity.",
                "reply_text": "Maybe check a search engine.",
                "lang": "en",
                "labels": {"name": ["quality", "spam"], "value": [0.15, 0.0]},
            },
            idx=0,
        )
        s5 = oss_fetch.normalize_oss_row(
            "oasst1_score",
            {
                "parent_id": "p_5",
                "parent_text": "Explain how HTTPS certificates establish identity.",
                "reply_text": "X.509 certificates bind a server public key to a verified domain name signed by a trusted CA chain.",
                "lang": "en",
                "labels": {"name": ["quality", "spam"], "value": [0.94, 0.0]},
            },
            idx=1,
        )
        self.assertEqual(s1[0]["primitive"], "score")
        self.assertEqual(s1[0]["domain"], "human_response_quality")
        self.assertEqual(s1[0]["target_index"], 0)
        self.assertEqual(s5[0]["target_index"], 4)

    def test_v6_clean_builder_plugs_gaps_equalizes_pairs_and_diversifies_topics(self) -> None:
        # Build synthetic v5 fixture containing items we want upgraded/purged plus clean v63 EN+AR
        base, _, _ = bank_builder.build_corpus(target_count=180, seed=909, template_format="gemma_turn", remediated=True)
        for j, rec in enumerate(base[:36]):
            if rec["primitive"] == "choice" and not rec.get("pair_id") and not rec.get("contrast_pair_id") and not rec.get("radix_stage"):
                rec["source_family"] = "v63_policy_diff_risk"
                rec["slice"] = "v63_policy_diff_risk"
                rec["language"] = "en" if (j % 2 == 0) else "ar"

        # Build synthetic OSS delta rows across K=9..16, K=30, LegalLensNLI, and oasst1 1..5
        pool_bank = [f"banking_cat_{i:02d}" for i in range(60)]
        delta_rows: List[Dict[str, object]] = []
        for k_i in range(18):
            delta_rows.extend(
                oss_fetch.normalize_oss_row(
                    "banking77_singlepass",
                    {"text": f"Banking card delivery inquiry ticket #{k_i} pending settlement", "label_text": pool_bank[k_i], "_candidate_pool": pool_bank},
                    idx=k_i,
                    template_format="gemma_turn",
                )
            )
        delta_rows.extend(
            oss_fetch.normalize_oss_row(
                "legallens_nli",
                {"premise": "Notice was sent only 10 days before automated renewal cutoff.", "hypothesis": "The termination notice met the 30-day rule.", "legal_act": "consumer_protection", "label": "Contradict"},
                idx=0,
                template_format="gemma_turn",
            )
        )
        for lv_i, qv in enumerate((0.1, 0.35, 0.55, 0.75, 0.95)):
            delta_rows.extend(
                oss_fetch.normalize_oss_row(
                    "oasst1_score",
                    {"parent_id": f"op_{lv_i}", "parent_text": f"Prompt topic #{lv_i} on distributed locking", "reply_text": f"Detailed reply quality level {lv_i + 1} discussing leases.", "lang": "en", "labels": {"name": ["quality"], "value": [qv]}},
                    idx=lv_i,
                    template_format="gemma_turn",
                )
            )

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            v5_p = tdir / "v5.jsonl"
            oss_p = tdir / "delta.jsonl"
            out_p = tdir / "v6.jsonl"
            with v5_p.open("w", encoding="utf-8") as fh:
                for r in base:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            with oss_p.open("w", encoding="utf-8") as fh:
                for r in delta_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            v6_recs, v6_man, v6_audit = bank_builder.build_v6_clean_corpus(
                v5_source=v5_p,
                oss_delta_inputs=[oss_p],
                target_count=260,
                seed=20261128,
                template_format="gemma_turn",
                eval_dirs=(),
                lockfile_path=None,
                equalized_perm_target_per_lang=12,
                coherence_pair_count=40,
            )
            with out_p.open("w", encoding="utf-8") as fh:
                for r in v6_recs:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            self.assertTrue(v6_audit["ok"])
            self.assertTrue(v6_man["v6Clean"])
            stats = v6_man["v6SurgeryStats"]
            self.assertGreaterEqual(stats["coherenceDistinctTopicsEn"], 16)
            self.assertGreaterEqual(stats["coherenceDistinctTopicsAr"], 16)
            self.assertEqual(stats["equalizedPermPairsEn"], stats["equalizedPermPairsAr"])
            self.assertGreater(stats["k9to16SinglePassCount"], 0)
            self.assertGreater(stats["legallensNliCount"], 0)
            self.assertGreater(stats["oasst1OrdinalScoreCount"], 0)
            self.assertGreater(stats["cotEligibleCount"], 0)
            self.assertFalse(any(r.get("source_family") in ("oss_rag_faithfulness", "gcc_arabic_rag_evidence") for r in v6_recs))

            # Verify zero verbatim routing option quote substrings leak into oss_enterprise_routing contexts
            for r in v6_recs:
                if r.get("source_family") == "oss_enterprise_routing":
                    gold_desc = r["options"][r["target_index"]]["description"].lower()
                    self.assertNotIn(gold_desc, r["context_text"].lower())

            ok_sv, _, errs = sv.validate_training_corpus(out_p, require_split_group=True)
            self.assertTrue(ok_sv, errs)

    def test_concise_cot_local_vllm_batch_rejection_and_cache_reuse(self) -> None:
        recs, _, _ = bank_builder.build_corpus(target_count=32, seed=77, template_format="gemma_turn", remediated=True)
        chosen_idxs = distill.select_cot_distillation_indices(recs, target_count=3, seed=77)
        self.assertEqual(len(chosen_idxs), 3)
        sample_rows = [dict(recs[i], language="en") for i in chosen_idxs]
        # Force deterministic targets & distinct marker substrings inside context_text for mock vLLM server
        for j, r in enumerate(sample_rows):
            r["id"] = f"mock-cot-{j}"
            r["context_text"] = f"CASE_MARKER_{j}: " + str(r["context_text"])
            r["prompt"] = bank_builder.compile_prompt_text(
                language="en",
                question_id="q",
                domain="ops",
                context_text=r["context_text"],
                instructions=r["instructions"],
                options=[(o["token"], o["key"], o["description"]) for o in r["options"]],
                template_format="gemma_turn",
            )

        state_lock = threading.Lock()
        call_counts = {"gen": 0, "ans": 0, "soft": 0}

        class _MockVllmHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                if self.path != "/v1/completions":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = str(payload.get("prompt", ""))
                max_toks = int(payload.get("max_tokens", 1))

                if max_toks > 1:
                    with state_lock:
                        call_counts["gen"] += 1
                    if "CASE_MARKER_1:" in prompt:
                        resp = {
                            "choices": [{"text": "Verbose rambling thought truncated at cap...", "finish_reason": "length"}],
                            "usage": {"completion_tokens": max_toks},
                        }
                    else:
                        resp = {
                            "choices": [{"text": "Key clause favors the gold policy branch.", "finish_reason": "stop"}],
                            "usage": {"completion_tokens": 14},
                        }
                elif "Key clause favors" in prompt:
                    if "structured_outputs" in payload:
                        raise AssertionError("Pass 2 must not send structured_outputs")
                    with state_lock:
                        call_counts["ans"] += 1
                    # Row 0 returns matching gold logit; Row 2 intentionally picks wrong option index
                    target_rec = sample_rows[0] if "CASE_MARKER_0:" in prompt else sample_rows[2]
                    wrong_idx = (int(target_rec["target_index"]) + 1) % len(target_rec["allowed_tokens"])
                    chosen_idx = int(target_rec["target_index"]) if "CASE_MARKER_0:" in prompt else wrong_idx
                    lp = {
                        tok: (-0.1 if k == chosen_idx else -4.5)
                        for k, tok in enumerate(target_rec["allowed_tokens"])
                    }
                    resp = {"choices": [{"logprobs": {"top_logprobs": [lp]}}]}
                else:
                    with state_lock:
                        call_counts["soft"] += 1
                    rec_match = next(r for r in sample_rows if r["context_text"][:20] in prompt)
                    lp = {
                        tok: (2.0 if k == int(rec_match["target_index"]) else -1.0)
                        for k, tok in enumerate(rec_match["allowed_tokens"])
                    }
                    resp = {"choices": [{"logprobs": {"top_logprobs": [lp]}}]}

                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        # Reject cloud API teacher & WAN URL fail-closed
        with self.assertRaisesRegex(distill.DistillationError, "ERR_CLOUD_API_TEACHER_FORBIDDEN"):
            distill.assert_teacher_allowed("gpt-4o")
        with self.assertRaisesRegex(distill.DistillationError, "ERR_WAN_EGRESS_FORBIDDEN"):
            distill.validate_local_endpoint("https://api.example.com/v1")

        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockVllmHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            cot_res, cot_sum = distill.distill_concise_cot_local_vllm(
                sample_rows,
                teacher_id="google/gemma-4-31B-it",
                endpoint_url=url,
                cot_max_tokens=128,
                cot_target_tokens=96,
                concurrency=3,
            )
            # Only Row 0 passed both cap check and gold-answer rejection sampling!
            self.assertEqual(cot_sum["acceptedCount"], 1)
            self.assertEqual(cot_sum["hitCapRejectedCount"], 1)
            self.assertEqual(cot_sum["goldMismatchRejectedCount"], 1)
            self.assertIsNotNone(cot_res[0])
            self.assertIsNone(cot_res[1])
            self.assertIsNone(cot_res[2])

            with tempfile.TemporaryDirectory() as tmp:
                tp = Path(tmp)
                in_p = tp / "in.jsonl"
                out1 = tp / "out1.jsonl"
                cache_gz = tp / "cache.jsonl.gz"
                out2 = tp / "out2.jsonl"
                with in_p.open("w", encoding="utf-8") as fh:
                    for r in sample_rows[:1]:
                        r["cot_eligible"] = True
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

                rc1, _ = distill.run_distillation(
                    input_path=in_p,
                    out_path=out1,
                    backend="local_vllm",
                    en_teacher="google/gemma-4-31B-it",
                    en_url=url,
                    distill_concise_cot=True,
                    cot_target_count=1,
                    cot_max_tokens=128,
                    cot_target_tokens=96,
                    cot_concurrency=2,
                )
                self.assertEqual(rc1["cloudApiCalls"], 0)
                self.assertEqual(rc1["wanEgressBytes"], 0)
                self.assertEqual(rc1["cotDistillation"]["acceptedCount"], 1)
                distill.export_distilled_cache(out1, cache_gz)

                prev_calls = call_counts["gen"]
                rc2, _ = distill.run_distillation(
                    input_path=in_p,
                    out_path=out2,
                    backend="local_vllm",
                    en_teacher="google/gemma-4-31B-it",
                    en_url=url,
                    reuse_distilled_cache=cache_gz,
                    distill_concise_cot=True,
                    cot_target_count=1,
                )
                self.assertEqual(rc2["cacheHits"], 1)
                self.assertEqual(rc2["cotDistillation"]["cacheHits"], 1)
                self.assertEqual(call_counts["gen"], prev_calls)
                ok_sv, _, errs = sv.validate_training_corpus(out2, require_split_group=True)
                self.assertTrue(ok_sv, errs)
                audit_rows = [obj for _, obj in sv.load_jsonl_records(out2)]
                self.assertEqual(fw.audit_source_provenance(audit_rows[0]), [])
        finally:
            server.shutdown()
            server.server_close()

    def test_vllm_cot_pass2_tokenize_resolution_exact_key_priority_and_resumed_zero_http(self) -> None:
        rec = {
            "id": "cot-pass2-fix-0",
            "language": "en",
            "question_id": "q",
            "domain": "compliance",
            "context_text": "Pass2 /tokenize + exact-key logprobs test context.",
            "instructions": "Select the valid policy option.",
            "options": [
                {"token": "A", "key": "deny", "description": "Deny"},
                {"token": "B", "key": "allow", "description": "Allow"},
            ],
            "allowed_tokens": ["A", "B"],
            "target_index": 1,
        }
        tok_map = {"A": 236776, "B": 236799}
        seen_paths: List[str] = []
        ans_payloads: List[Dict[str, object]] = []

        class _Pass2Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_paths.append(self.path)
                if self.path == "/tokenize":
                    tok_s = str(body.get("prompt", ""))
                    resp = {"tokens": [tok_map[tok_s]]} if tok_s in tok_map else {"tokens": []}
                elif int(body.get("max_tokens", 1)) > 1:
                    resp = {
                        "choices": [{"text": "Concise decisive rationale.", "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 8},
                    }
                else:
                    ans_payloads.append(body)
                    # Include ' B' AFTER 'B' to prove exact-key priority preserves 'B': -0.001
                    lp = {"B": -0.001, "A": -8.0, " B": -13.0}
                    resp = {"choices": [{"logprobs": {"top_logprobs": [lp]}}]}
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Pass2Handler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with tempfile.TemporaryDirectory() as tmp:
                shard_p = Path(tmp) / "cot_shard.jsonl"
                res1, sum1 = distill.distill_concise_cot_local_vllm(
                    [rec],
                    teacher_id="google/gemma-4-31B-it",
                    endpoint_url=url,
                    cot_max_tokens=128,
                    cot_target_tokens=96,
                    concurrency=1,
                    shard_checkpoint_path=shard_p,
                )
                self.assertEqual(sum1["acceptedCount"], 1)
                self.assertIsNotNone(res1[0])
                self.assertEqual(len(ans_payloads), 1)
                self.assertNotIn("structured_outputs", ans_payloads[0])
                self.assertEqual(ans_payloads[0].get("logprob_token_ids"), [236776, 236799])

                # When pending is empty (100% shard resumed), ZERO HTTP requests may occur
                before = len(seen_paths)
                res2, sum2 = distill.distill_concise_cot_local_vllm(
                    [rec],
                    teacher_id="google/gemma-4-31B-it",
                    endpoint_url=url,
                    cot_max_tokens=128,
                    cot_target_tokens=96,
                    concurrency=1,
                    shard_checkpoint_path=shard_p,
                )
                self.assertEqual(sum2["acceptedCount"], 1)
                self.assertEqual(res2[0]["cot_thought"], "Concise decisive rationale.")  # type: ignore[index]
                self.assertEqual(len(seen_paths), before)
        finally:
            server.shutdown()
            server.server_close()

    def test_jais3_k2_horizon_concise_cot_prompt_and_stop_tokens(self) -> None:
        ar_rec = {
            "id": "ar-cot-test-0",
            "language": "ar",
            "question_id": "q",
            "domain": "gcc_pdpl",
            "context_text": "يتضمن السجل بيانات شخصية غير محجوبة.",
            "instructions": "هل يلزم الحجب وفق المادة 29؟",
            "options": [
                {"token": "Y", "key": "yes", "description": "نعم"},
                {"token": "N", "key": "no", "description": "لا"},
            ],
            "allowed_tokens": ["Y", "N"],
            "target_index": 0,
        }
        prefix, closing = distill.build_concise_cot_teacher_prompt(
            ar_rec,
            teacher_id="IFM/Jais-3-32B",
            ar_template_format="k2_horizon",
            target_tokens=220,
        )
        self.assertIn("<|ifm|im_start|>system\n", prefix)
        self.assertIn("<|ifm|im_start|>assistant\n<ifm|think_fast>\n", prefix)
        self.assertTrue(prefix.endswith("<ifm|think_fast>\n"))
        self.assertTrue(closing.startswith("</ifm|think_fast>"))
        self.assertIn("الإجابة: [", closing)

        captured_stops: List[List[str]] = []

        class _JaisMockHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if int(body.get("max_tokens", 1)) > 1:
                    captured_stops.append(list(body.get("stop") or []))
                    resp = {
                        "choices": [{"text": "</ifm|think_faster>تتطلب المادة 29 حجب الهوية قبل أي نقل.", "finish_reason": "stop"}],
                        "usage": {"completion_tokens": 12},
                    }
                else:
                    resp = {
                        "choices": [{"logprobs": {"top_logprobs": [{"Y": -0.05, "N": -4.0}]}}],
                    }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = ThreadingHTTPServer(("127.0.0.1", 0), _JaisMockHandler)
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            res, summary = distill.distill_concise_cot_local_vllm(
                [ar_rec],
                teacher_id="IFM/Jais-3-32B",
                endpoint_url=url,
                ar_template_format="k2_horizon",
                cot_max_tokens=256,
                cot_target_tokens=220,
                concurrency=1,
            )
            self.assertEqual(summary["acceptedCount"], 1)
            self.assertIsNotNone(res[0])
            self.assertEqual(res[0]["cot_thought"], "تتطلب المادة 29 حجب الهوية قبل أي نقل.")  # type: ignore[index]
            self.assertLessEqual(len(captured_stops[0]), 4)
            self.assertIn("</ifm|think_fast>", captured_stops[0])
            self.assertIn("<|ifm|im_end|>", captured_stops[0])
        finally:
            server.shutdown()
            server.server_close()

    def test_validate_disjoint_train_val_fails_closed(self) -> None:
        train_rows = [{"id": "t1", "split_group": "sg_train"}]
        val_clean = [{"id": "v1", "split_group": "sg_val"}]
        hf_trainer.validate_disjoint_train_val(train_rows, val_clean)

        with self.assertRaisesRegex(ValueError, "ERR_TRAIN_VAL_OVERLAP"):
            hf_trainer.validate_disjoint_train_val(train_rows, [{"id": "t1", "split_group": "sg_other"}])

        with self.assertRaisesRegex(ValueError, "ERR_TRAIN_VAL_OVERLAP"):
            hf_trainer.validate_disjoint_train_val(train_rows, [{"id": "v2", "split_group": "sg_train"}])


if __name__ == "__main__":
    unittest.main()
