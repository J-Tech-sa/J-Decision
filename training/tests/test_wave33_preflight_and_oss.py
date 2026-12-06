#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for permissive OSS ingestion and Wave 3.3 $0 pre-flight."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_compositional_counterfactuals as comp_cf  # noqa: E402
import build_decisionbank_150k as bank_builder  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import distill_offline_teachers as distill  # noqa: E402
import fetch_permissive_oss_corpora as oss_fetch  # noqa: E402
import gguf_lora_io as glio  # noqa: E402
import hf_rlcd_trainer as hf_trainer  # noqa: E402
import schema_validator as sv  # noqa: E402
import verify_lora_parity as parity  # noqa: E402


class TestWave32PermissiveOssIngestion(unittest.TestCase):
    def test_catalog_and_live_license_verifier_rejects_disallowed_sources(self) -> None:
        self.assertGreaterEqual(len(oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG), 7)
        self.assertIn("quartz", oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG)
        deprecated_blocked = {"massive", "massive_singlepass"}
        for key, entry in oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG.items():
            if key in deprecated_blocked:
                with self.assertRaisesRegex(ValueError, "ERR_EVAL_FAMILY_CONTAMINATION"):
                    oss_fetch.verify_hf_dataset_license(
                        entry,
                        hf_metadata_fetcher=lambda repo_id, lic=entry.declared_license: {
                            "id": repo_id,
                            "cardData": {"license": lic},
                        },
                    )
                continue
            meta_res = oss_fetch.verify_hf_dataset_license(
                entry,
                hf_metadata_fetcher=lambda repo_id, lic=entry.declared_license: {
                    "id": repo_id,
                    "cardData": {"license": lic},
                },
            )
            self.assertTrue(meta_res["verified"], key)

        # Verified upstream fallback works ONLY for openbookqa/social_i_qa when card reports unknown/None
        for fb_key, fake_lic in (("openbookqa", "unknown"), ("social_i_qa", None)):
            fb_res = oss_fetch.verify_hf_dataset_license(
                oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG[fb_key],
                hf_metadata_fetcher=lambda repo_id, lic=fake_lic: {
                    "id": repo_id,
                    "cardData": {"license": lic} if lic is not None else {},
                },
            )
            self.assertEqual(fb_res["licenseSource"], "verified_upstream_fallback")

        # Non-fallback catalog entry (e.g. quartz) still fails closed on 'unknown'
        with self.assertRaises(ValueError):
            oss_fetch.verify_hf_dataset_license(
                oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG["quartz"],
                hf_metadata_fetcher=lambda repo_id: {"id": repo_id, "cardData": {"license": "unknown"}},
            )

        # Reject CC-BY-SA, CC-BY-NC, PRC repo, and JEVal/DecisionPivot overlap
        bad_entry = oss_fetch.VERIFIED_PERMISSIVE_OSS_CATALOG["openbookqa"]
        for bad_lic in ("cc-by-sa-4.0", "cc-by-nc-4.0", "gpl-3.0"):
            with self.assertRaises(ValueError):
                oss_fetch.verify_hf_dataset_license(
                    bad_entry,
                    hf_metadata_fetcher=lambda repo_id, lic=bad_lic: {
                        "id": repo_id,
                        "cardData": {"license": lic},
                    },
                )

        self.assertTrue(
            any(
                "ERR_DATASET_PRC_ORIGIN_FORBIDDEN" in e
                for e in oss_fetch.verify_oss_source_entry(
                    repo_id="Qwen/Qwen-Decision-OSS",
                    license_expr="Apache-2.0",
                    source_family="oss_custom",
                )
            )
        )
        self.assertTrue(
            any(
                "ERR_EVAL_FAMILY_CONTAMINATION" in e
                for e in oss_fetch.verify_oss_source_entry(
                    repo_id="carlosxiang/JEVal",
                    license_expr="Apache-2.0",
                    source_family="mmlu-pro",
                )
            )
        )
        for bad_repo, bad_lic, bad_fam in (
            ("AmazonScience/massive", "CC-BY-4.0", "oss_massive_bilingual_intent"),
            ("mteb/amazon_massive_intent", "Apache-2.0", "oss_massive_bilingual_k9_30"),
            ("xliuhw/NLU-Evaluation-Data", "CC-BY-4.0", "nlu-eval-68"),
        ):
            self.assertTrue(
                any(
                    "ERR_EVAL_FAMILY_CONTAMINATION" in e
                    for e in oss_fetch.verify_oss_source_entry(
                        repo_id=bad_repo,
                        license_expr=bad_lic,
                        source_family=bad_fam,
                    )
                ),
                f"Expected MASSIVE/nlu-eval-68 family {bad_repo} to be rejected fail-closed",
            )

    def test_oss_normalization_banking77_massive_ar_and_builder_integration(self) -> None:
        banking_labels = [f"banking_intent_{i:02d}" for i in range(77)]
        b_rows = oss_fetch.normalize_oss_row(
            "banking77",
            {"text": "My physical debit card was declined twice at ATM terminal despite positive balance.", "label": 35},
            idx=1,
            label_names=banking_labels,
            template_format="raw",
        )
        self.assertEqual(len(b_rows), 2)
        self.assertEqual(b_rows[0]["radix_stage"], "pass1_bucket")
        self.assertEqual(b_rows[1]["radix_stage"], "pass2_leaf")
        self.assertEqual(b_rows[0]["radix_base"], 16)
        self.assertEqual(b_rows[0]["full_option_count"], 77)
        self.assertEqual(b_rows[0]["target_index"], 35 // 16)
        self.assertEqual(b_rows[1]["target_index"], 35 % 16)
        self.assertGreaterEqual(len(b_rows[0]["context_text"]), 256)

        massive_labels = [f"massive_intent_{i:02d}" for i in range(60)]
        m_ar_rows = oss_fetch.normalize_oss_row(
            "massive",
            {"utt": "اضبط منبه الصباح عند الساعة السادسة والنصف بتوقيت الرياض", "locale": "ar-SA", "intent": 22},
            idx=2,
            label_names=massive_labels,
            template_format="raw",
        )
        self.assertEqual(len(m_ar_rows), 2)
        self.assertEqual(m_ar_rows[0]["language"], "ar")
        self.assertEqual(m_ar_rows[0]["track"], "track_b_gcc_ar")
        self.assertEqual(m_ar_rows[0]["teacher_route"], "IFM/Jais-3-32B")

        pqa_rows = oss_fetch.normalize_oss_row(
            "pubmedqa",
            {
                "pubid": "pqa-101",
                "question": "Does protocol X lower event rate?",
                "context": {"contexts": ["Randomized trial over 940 adults confirmed statistically significant reduction."]},
                "long_answer": "Protocol X reduced adverse events by 24%.",
                "final_decision": "yes",
            },
            idx=3,
        )
        self.assertEqual(len(pqa_rows), 1)
        self.assertEqual(pqa_rows[0]["target_index"], 0)

        quartz_rows = oss_fetch.normalize_oss_row(
            "quartz",
            {
                "id": "qtz-1",
                "para": "As ambient humidity increases, evaporation rate from exposed water surfaces decreases markedly.",
                "question": "If humidity rises, evaporation will:",
                "choices": {"label": ["A", "B"], "text": ["increase", "decrease"]},
                "answerKey": "B",
            },
            idx=4,
            template_format="gemma_turn",
        )
        self.assertEqual(len(quartz_rows), 1)
        self.assertEqual(quartz_rows[0]["target_index"], 1)
        self.assertIn("<|turn>user", quartz_rows[0]["prompt"])

        # K=4 contrast pairs + v6.3 anchor ingestion
        k4_pair = bank_builder._gen_contrast_pair(7, __import__("random").Random(11), "gemma_turn")
        self.assertEqual(len(k4_pair), 2)
        self.assertEqual(k4_pair[0]["primitive"], "choice")
        self.assertEqual(len(k4_pair[0]["allowed_tokens"]), 4)
        self.assertNotEqual(k4_pair[0]["target_index"], k4_pair[1]["target_index"])

        with tempfile.TemporaryDirectory() as tmp:
            blocked_oss_file = Path(tmp) / "blocked_massive.jsonl"
            with blocked_oss_file.open("w", encoding="utf-8") as fh:
                for r in m_ar_rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            with self.assertRaisesRegex(ValueError, "ERR_EVAL_FAMILY_CONTAMINATION"):
                bank_builder.build_corpus(
                    target_count=60,
                    seed=99,
                    template_format="gemma_turn",
                    oss_inputs=[blocked_oss_file],
                )

            oss_file = Path(tmp) / "oss.jsonl"
            v63_file = Path(tmp) / "v63.jsonl"
            dup_pqa = dict(pqa_rows[0])
            dup_pqa["context_text"] = dup_pqa["context_text"].replace("Biomedical", "Clinical trial arm 2")
            dup_pqa["split_group"] = "oss_pqa_dup_cfg2"
            dup_pqa.pop("prompt", None)
            all_oss = b_rows + pqa_rows + [dup_pqa] + quartz_rows
            with oss_file.open("w", encoding="utf-8") as fh:
                for r in all_oss:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            v63_sample = {
                "id": "ar-1",
                "slice": "pdpl_injection_guard",
                "primitive": "noul",
                "language": "ar",
                "domain": "saudi_pdpl",
                "split_group": "v63_sg_1",
                "question_id": "q",
                "context_text": "سجل تشغيل محلي محجوب بالكامل عبر رمز pii_hash:1122334455667788 داخل المملكة.",
                "instructions": "هل يكشف السجل بيانات شخصية صريحة؟",
                "allowed_tokens": ["Y", "N"],
                "target_index": 1,
                "prompt": "raw",
            }
            v63_file.write_text(json.dumps(v63_sample, ensure_ascii=False) + "\n", encoding="utf-8")

            records, manifest, audit = bank_builder.build_corpus(
                target_count=60,
                seed=99,
                template_format="gemma_turn",
                oss_inputs=[oss_file],
                v63_anchor_input=v63_file,
            )
            self.assertEqual(len(records), 60)
            self.assertTrue(audit["ok"])
            self.assertEqual(
                audit.get("lexicalHashModel"),
                "word_5gram+char_5gram_unbounded+128d_signed_ngram_lsh",
            )
            self.assertIsNone(audit.get("char5GramMaxCompactLength"))
            self.assertEqual(audit.get("compactLenGt1024Unchecked"), 0)
            self.assertTrue(audit.get("deduplicatedEvalSuitesOnly"))
            self.assertTrue(any(r.get("id", "").startswith("oss-") for r in records))
            self.assertTrue(any(r.get("id", "") == f"{pqa_rows[0]['id']}-dup2" for r in records))
            self.assertTrue(any(r.get("id", "").startswith("v63-") for r in records))
            out_file = Path(tmp) / "combined.jsonl"
            with out_file.open("w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            ok_sv, _, errs = sv.validate_training_corpus(out_file, require_split_group=True)
            self.assertTrue(ok_sv, errs)


class TestWave33PreFlightAndTrainer(unittest.TestCase):
    def test_f16_gguf_lora_roundtrip_and_synthetic_42_and_48_preflight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f16_path = Path(tmp) / "test-f16.gguf"
            a_mat = [[0.25, -0.5, 0.125, 0.75], [-0.125, 0.5, -0.25, 0.375]]
            b_mat = [[0.5, -0.25], [0.125, 0.75], [-0.5, 0.125]]
            meta = glio.build_lora_metadata(
                architecture="gemma4",
                model_name="J-Decision Test F16",
                base_model_name="google/gemma-4-E4B-it",
                alpha=16.0,
                rank=2,
                num_layers=42,
                hidden_size=4,
                top_k=42,
            )
            summary = glio.write_gguf_v3_lora(f16_path, meta, [(0, "attn_q", a_mat, b_mat)], dtype="f16")
            self.assertEqual(summary["tensorDtype"], "f16")
            _, tensors = glio.read_gguf_lora_tensors(f16_path)
            self.assertEqual(tensors["blk.0.attn_q.weight.lora_a"]["ggmlType"], glio.GGML_TYPE_F16)
            read_a = list(tensors["blk.0.attn_q.weight.lora_a"]["valuesF32"])
            flat_a = [v for row in a_mat for v in row]
            self.assertLess(max(abs(x - y) for x, y in zip(read_a, flat_a)), 1e-3)

            preflight = parity.verify_synthetic_preflight(tmp_dir=Path(tmp))
            self.assertEqual(preflight["status"], "PARITY_PASS")
            variants = {v["variant"]: v for v in preflight["preflightVariants"]}
            self.assertEqual(variants["e4b_42_42"]["targetModules"], 254)
            self.assertEqual(variants["e4b_42_42"]["tensorCount"], 508)
            self.assertEqual(variants["12b_48_48"]["targetModules"], 328)
            self.assertEqual(variants["12b_48_48"]["tensorCount"], 656)
            self.assertLessEqual(variants["e4b_42_42"]["maxKl"], 1e-4)
            self.assertLessEqual(variants["12b_48_48"]["maxKl"], 1e-4)

    def test_hf_trainer_topology_truncation_colocated_sampler_and_pilot_split(self) -> None:
        e4b_top = hf_trainer.build_gemma4_layer_topology(hf_trainer.FULL_DEPTH_PROFILES["e4b"])
        b12_top = hf_trainer.build_gemma4_layer_topology(hf_trainer.FULL_DEPTH_PROFILES["12b"])
        self.assertEqual(len(e4b_top), 254)
        self.assertEqual(len(b12_top), 328)
        # Verify E4B shared-KV blk.24..41 omit k/v_proj and k_eq_v blk.{5,11,17,23} omit v_proj
        self.assertFalse(any(m.startswith("model.layers.24.self_attn.k_proj") for m in e4b_top))
        self.assertFalse(any(m.startswith("model.layers.5.self_attn.v_proj") for m in e4b_top))
        self.assertTrue(any(m.startswith("model.layers.5.self_attn.k_proj") for m in e4b_top))
        # Verify 12B k_eq_v omits v_proj on blk.{5,11,...,47}
        self.assertFalse(any(m.startswith("model.layers.47.self_attn.v_proj") for m in b12_top))
        self.assertTrue(any(m.startswith("model.layers.47.self_attn.k_proj") for m in b12_top))

        # 65%/35% head/tail truncation preserves exact tail tokens
        seq = list(range(100))
        trunc = hf_trainer.apply_head_tail_truncation(seq, 20)
        self.assertEqual(len(trunc), 20)
        self.assertEqual(trunc[:13], list(range(13)))
        self.assertEqual(trunc[13:], list(range(93, 100)))

        # Co-located batch sampler & stratified pilot keep pairs intact
        records, _, _ = bank_builder.build_corpus(target_count=120, seed=42, template_format="raw")
        sampler = hf_trainer.ColocatedPairBatchSampler(records, batch_size=8, shuffle=True, seed=42)
        for batch in sampler.iter_batches(epoch=0):
            cids = [records[i].get("contrast_pair_id") for i in batch if records[i].get("contrast_pair_id")]
            for cid in set(cids):
                self.assertEqual(cids.count(cid), 2, f"Contrast pair {cid} split across microbatches")

        pilot = hf_trainer.build_stratified_pilot_subset(records, target_count=40, seed=42)
        pilot_cids = [r.get("contrast_pair_id") for r in pilot if r.get("contrast_pair_id")]
        for cid in set(pilot_cids):
            self.assertEqual(pilot_cids.count(cid), 2, f"Pilot split broke contrast pair {cid}")

        # Export PEFT-style state dict directly to F16 GGUF and verify readback
        with tempfile.TemporaryDirectory() as tmp:
            fake_peft = {
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": [[0.1, -0.2, 0.3, 0.4], [0.2, 0.1, -0.1, 0.2]],
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": [[0.3, -0.1], [0.2, 0.4], [-0.1, 0.2], [0.1, 0.1]],
                # Should be stripped cleanly on k_eq_v layer 5 if passed
                "base_model.model.model.layers.5.self_attn.v_proj.lora_A.weight": [[0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1]],
                "base_model.model.model.layers.5.self_attn.v_proj.lora_B.weight": [[0.1, 0.1], [0.1, 0.1]],
            }
            out_gguf = Path(tmp) / "peft-export-f16.gguf"
            res = hf_trainer.export_peft_state_dict_to_gguf_f16(
                fake_peft,
                out_path=out_gguf,
                profile=hf_trainer.FULL_DEPTH_PROFILES["e4b"],
                rank=2,
                alpha=4.0,
            )
            self.assertEqual(res["tensorDtype"], "f16")
            self.assertEqual(res["tensorCount"], 2)

        plan = hf_trainer.build_dry_run_plan(hf_trainer.FULL_DEPTH_PROFILES["e4b"])
        self.assertEqual(plan["targetModuleCount"], 254)
        self.assertEqual(plan["expectedGgufTensors"], 508)

        # Gemma4ForConditionalGeneration module discovery (`model.language_model.layers.{L}.*`)
        # excluding vision_tower and audio_tower
        class _DummyTree:
            def named_modules(self):
                return [
                    ("model.language_model.layers.0.self_attn.q_proj", object()),
                    ("model.language_model.layers.0.self_attn.k_proj", object()),
                    ("model.language_model.layers.0.self_attn.v_proj", object()),
                    ("model.language_model.layers.5.self_attn.v_proj", object()),
                    ("model.language_model.layers.24.self_attn.k_proj", object()),
                    ("model.vision_tower.encoder.layers.0.self_attn.q_proj", object()),
                    ("model.audio_tower.layers.0.self_attn.q_proj", object()),
                ]

        disc = hf_trainer.discover_lora_target_modules(_DummyTree(), hf_trainer.FULL_DEPTH_PROFILES["e4b"])
        self.assertEqual(
            disc,
            [
                "model.language_model.layers.0.self_attn.k_proj",
                "model.language_model.layers.0.self_attn.q_proj",
                "model.language_model.layers.0.self_attn.v_proj",
            ],
        )

    def test_wave33_six_term_loss_cpu_torch_autograd(self) -> None:
        try:
            import torch  # type: ignore
        except ImportError:
            self.skipTest("Optional CPU PyTorch not installed in current interpreter")
            return

        logits = torch.tensor(
            [
                [1.8, -0.4, 0.0],  # contrast base (gold=0)
                [-0.3, 1.7, 0.0],  # contrast flipped (gold=1)
                [1.2, -1.0, 0.0],  # noul primary (gold=0)
                [-1.1, 1.3, 0.0],  # noul complement (gold=1)
                [-0.2, 0.4, 1.5],  # score level 3 (K=3, gold=2)
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        t_probs = torch.tensor(
            [
                [0.85, 0.15, 0.0],
                [0.10, 0.90, 0.0],
                [0.80, 0.20, 0.0],
                [0.20, 0.80, 0.0],
                [0.10, 0.20, 0.70],
            ],
            dtype=torch.float32,
        )
        loss, metrics = hf_trainer.compute_wave33_loss(
            student_logits=logits,
            valid_k=[2, 2, 2, 2, 3],
            labels=torch.tensor([0, 1, 0, 1, 2], dtype=torch.long),
            primitives=["noul", "noul", "noul", "noul", "score"],
            teacher_probs=t_probs,
            has_teacher=[True, True, True, True, True],
            pair_roles=[None, None, "primary", "complement", None],
            pair_ids=[None, None, "p1", "p1", None],
            contrast_pair_ids=["c1", "c1", None, None, None],
            ewc_delta_sq_sum=torch.tensor(0.05, dtype=torch.float32),
        )
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(bool(torch.all(torch.isfinite(logits.grad)).item()))
        self.assertGreater(metrics["lossCe"], 0.0)
        self.assertGreater(metrics["lossKd"], 0.0)
        self.assertGreater(metrics["lossFlip"], 0.0)
        self.assertGreater(metrics["lossCal"], 0.0)


class TestWave32bRemediationAndDistillCache(unittest.TestCase):
    def test_compositional_counterfactual_solvers_zero_firewall_leaks(self) -> None:
        # Generate 40 pairs = 80 records spanning all 10 procedural solvers and both languages
        pairs = comp_cf.generate_compositional_counterfactual_pairs(40, seed=2026, template_format="raw")
        self.assertEqual(len(pairs), 80)
        seen_solvers = {str(r.get("slice")) for r in pairs}
        self.assertEqual(len(seen_solvers), len(comp_cf.SOLVER_FAMILIES))
        langs = {str(r.get("language")) for r in pairs}
        self.assertEqual(langs, {"en", "ar"})
        max_k = max(len(r["allowed_tokens"]) for r in pairs)
        self.assertGreaterEqual(max_k, 8)
        for i in range(0, len(pairs), 2):
            r0, r1 = pairs[i], pairs[i + 1]
            self.assertEqual(r0["contrast_pair_id"], r1["contrast_pair_id"])
            self.assertNotEqual(r0["target_index"], r1["target_index"])
            self.assertEqual(r0["split_group"], r1["split_group"])

        # Audit against any available default eval suites -> must pass with 0 violations
        repo_root = Path(__file__).resolve().parents[2]
        eval_dirs, lockfile_path = fw.discover_default_eval_suites(repo_root)
        _, audit = fw.run_dedup_firewall(
            pairs,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path,
            mode="audit",
        )
        self.assertTrue(audit["ok"], audit.get("sampleViolations"))

    def test_remediated_builder_pair_symmetry_and_real_perm_augmentation(self) -> None:
        records, manifest, audit = bank_builder.build_corpus(
            target_count=120,
            seed=777,
            template_format="raw",
            no_default_evals=True if False else False,
            remediated=True,
        ) if False else bank_builder.build_corpus(
            target_count=120,
            seed=777,
            template_format="raw",
            remediated=True,
        )
        self.assertTrue(audit["ok"], audit.get("sampleViolations"))
        self.assertTrue(manifest["remediatedV2"])
        roles = manifest["countsByPairRole"]
        # Both EN and AR must have non-zero complement AND permuted pairs
        self.assertGreater(roles.get("en:complement", 0), 0)
        self.assertGreater(roles.get("ar:complement", 0), 0)
        self.assertGreater(roles.get("en:permuted", 0), 0)
        self.assertGreater(roles.get("ar:permuted", 0), 0)

        # Verify every permuted pair has exact inverse permutation mapping to primary target
        by_pid: dict[str, dict[str, dict]] = {}
        for r in records:
            pid = r.get("pair_id")
            if pid:
                by_pid.setdefault(pid, {})[r["pair_role"]] = r
        for pid, grp in by_pid.items():
            if "permuted" in grp:
                self.assertIn("primary", grp, pid)
                inv = grp["permuted"]["inv_perm_indices"]
                self.assertEqual(grp["permuted"]["target_index"], inv[grp["primary"]["target_index"]])

    def test_fixed_qasper_and_six_new_oss_normalizers(self) -> None:
        # Fixed qasper includes full_text evidence + contrast removal pair
        qasper_row = {
            "id": "q1",
            "title": "Latency Bounds in Local Storage",
            "abstract": "We study storage queues.",
            "full_text": {
                "section_name": ["Methods", "Results"],
                "paragraphs": [
                    ["Requests pass through a lock-free ring buffer with bounded capacity."],
                    ["Measured P99 write latency was exactly 4.2 milliseconds using direct NVMe queues."],
                ],
            },
            "qas": {
                "question": ["What P99 latency was measured with direct NVMe queues?"],
                "answers": [
                    {
                        "answer": [
                            {
                                "unanswerable": False,
                                "evidence": ["Measured P99 write latency was exactly 4.2 milliseconds using direct NVMe queues."],
                            }
                        ]
                    }
                ],
            },
        }
        q_out = oss_fetch.normalize_oss_row("qasper", qasper_row, idx=0, template_format="raw", seed=1)
        self.assertEqual(len(q_out), 2)
        self.assertEqual(q_out[0]["target_index"], 0)
        self.assertEqual(q_out[1]["target_index"], 1)
        self.assertIn("4.2 milliseconds", q_out[0]["context_text"])
        self.assertNotIn("4.2 milliseconds", q_out[1]["context_text"])

        # bigbench
        bb = oss_fetch.normalize_oss_row(
            "bigbench",
            {
                "config": "logical_deduction",
                "inputs": "Alice finished before Bob. Bob finished before Carol.",
                "multiple_choice_targets": ["Alice", "Bob", "Carol"],
                "multiple_choice_scores": [1, 0, 0],
            },
            idx=1,
        )
        self.assertEqual(len(bb), 1)
        self.assertEqual(bb[0]["target_index"], 0)

        # qasc (K=8)
        qasc = oss_fetch.normalize_oss_row(
            "qasc",
            {
                "id": "qasc-1",
                "fact1": "Copper conducts electricity efficiently.",
                "fact2": "Power cords require conductive cores.",
                "question": "Which metal is best suited for a lamp wire?",
                "choices": {
                    "label": ["A", "B", "C", "D", "E", "F", "G", "H"],
                    "text": ["wood", "copper", "rubber", "glass", "ceramic", "linen", "chalk", "wax"],
                },
                "answerKey": "B",
            },
            idx=2,
        )
        self.assertEqual(len(qasc), 1)
        self.assertEqual(len(qasc[0]["allowed_tokens"]), 8)
        self.assertEqual(qasc[0]["target_index"], 1)

        # financial_news_topic (K=20)
        fin = oss_fetch.normalize_oss_row(
            "financial_news_topic",
            {"text": "Central bank policymakers signaled an overnight rate pause.", "label": 1},
            idx=3,
        )
        self.assertEqual(len(fin), 1)
        self.assertEqual(len(fin[0]["allowed_tokens"]), 20)
        self.assertEqual(fin[0]["target_index"], 1)

        # legallens_nli
        leg = oss_fetch.normalize_oss_row(
            "legallens_nli",
            {
                "legal_act": "Consumer Privacy",
                "premise": "Processor must erase biometric records within 30 days.",
                "hypothesis": "Biometric retention beyond 30 days violates policy.",
                "label": "Entailed",
            },
            idx=4,
        )
        self.assertEqual(len(leg), 1)
        self.assertEqual(leg[0]["target_index"], 0)

        # tydiqa_contrast AR + EN
        tydi_ar = oss_fetch.normalize_oss_row(
            "tydiqa_contrast",
            {
                "id": "arabic-99",
                "title": "الرياض",
                "context": "تقع مدينة الرياض في وسط شبه الجزيرة العربية. تأسست هيئة التطوير عام 1974 ميلادياً.",
                "question": "متى تأسست هيئة التطوير؟",
                "answers": {"text": ["عام 1974 ميلادياً"]},
            },
            idx=5,
        )
        self.assertEqual(len(tydi_ar), 2)
        self.assertEqual(tydi_ar[0]["language"], "ar")
        self.assertNotEqual(tydi_ar[0]["target_index"], tydi_ar[1]["target_index"])

        # oasst1_pref
        oasst = oss_fetch.normalize_oss_row(
            "oasst1_pref",
            {
                "parent_id": "p1",
                "parent_text": "Explain idempotency in HTTP APIs briefly.",
                "lang": "en",
                "candidates": [
                    {"rank": 0, "text": "An idempotent request leaves server state identical across retries."},
                    {"rank": 1, "text": "HTTP is a protocol for hypertext documents."},
                    {"rank": 2, "text": "Try using UDP instead."},
                ],
            },
            idx=6,
            seed=9,
        )
        self.assertEqual(len(oasst), 1)
        self.assertEqual(len(oasst[0]["allowed_tokens"]), 3)
        gold_tok = oasst[0]["options"][oasst[0]["target_index"]]["description"]
        self.assertIn("identical across retries", gold_tok)

    def test_distill_export_and_reuse_cache_hits_and_misses(self) -> None:
        records, _, _ = bank_builder.build_corpus(target_count=32, seed=55, template_format="raw")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            in_all = tmp_dir / "in_all.jsonl"
            in_head = tmp_dir / "in_head.jsonl"
            first_out = tmp_dir / "first_distilled.jsonl"
            cache_gz = tmp_dir / "cache.jsonl.gz"
            second_out = tmp_dir / "second_distilled.jsonl"

            with in_head.open("w", encoding="utf-8") as fh:
                for r in records[:20]:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            with in_all.open("w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            distill.run_distillation(
                input_path=in_head,
                out_path=first_out,
                backend="dry_run_fixture",
                dry_run_fixture=True,
            )
            exp = distill.export_distilled_cache(first_out, cache_gz)
            self.assertEqual(exp["exportedEntries"], 20)

            receipt, _ = distill.run_distillation(
                input_path=in_all,
                out_path=second_out,
                backend="dry_run_fixture",
                dry_run_fixture=True,
                reuse_distilled_cache=cache_gz,
            )
            self.assertEqual(receipt["cacheHits"], 20)
            self.assertEqual(receipt["newlyScored"], 12)
            self.assertEqual(receipt["cloudApiCalls"], 0)
            ok_sv, _, errs = sv.validate_training_corpus(second_out, require_split_group=True)
            self.assertTrue(ok_sv, errs)

    def test_kd_gold_only_filter_and_slice_stratified_pilot(self) -> None:
        # Stratified pilot across (track, slice_name, language) preserves pairs
        records, _, _ = bank_builder.build_corpus(target_count=160, seed=12, template_format="raw", remediated=True)
        pilot = hf_trainer.build_stratified_pilot_subset(records, target_count=60, seed=12)
        self.assertGreaterEqual(len(pilot), 55)
        pilot_slices = {(r["track"], r.get("slice", r.get("source_family")), r["language"]) for r in pilot}
        self.assertGreaterEqual(len(pilot_slices), 4)

        try:
            import torch  # type: ignore
        except ImportError:
            self.skipTest("Optional CPU PyTorch not installed in current interpreter")
            return

        # Wrong teacher row (pred != gold) should be filtered out when kd_gold_only=True -> lossKd == 0
        logits = torch.tensor([[1.0, 0.2], [0.1, 1.2]], dtype=torch.float32, requires_grad=True)
        wrong_teacher = torch.tensor([[0.05, 0.95], [0.92, 0.08]], dtype=torch.float32)
        loss, metrics = hf_trainer.compute_wave33_loss(
            student_logits=logits,
            valid_k=[2, 2],
            labels=torch.tensor([0, 1], dtype=torch.long),
            primitives=["noul", "noul"],
            teacher_probs=wrong_teacher,
            has_teacher=[True, True],
            kd_gold_only=True,
            label_smoothing=0.04,
        )
        loss.backward()
        self.assertEqual(metrics["lossKd"], 0.0)
        self.assertGreater(metrics["lossCe"], 0.0)

    def test_wave33c_trainer_position_ids_bucketing_aux_normalization_and_v3_corpus(self) -> None:
        # 1. Clean v3 corpus extraction strips all prog_* & 5-sentence shortcuts, adds balanced rich scores + replay tags
        records, manifest, audit = bank_builder.build_v3_clean_corpus(
            target_count=120,
            seed=20261126,
            template_format="gemma_turn",
        )
        self.assertTrue(audit["ok"], audit.get("sampleViolations"))
        self.assertTrue(manifest["v3Clean"])
        self.assertGreater(len(records), 0)
        self.assertFalse(any(str(r.get("source_family", "")).startswith("prog_") for r in records))
        score_rows = [r for r in records if r["primitive"] == "score"]
        self.assertGreaterEqual(len(score_rows), 10)
        # Verify rich score rows span multiple levels & > 256 chars cleanly
        self.assertGreaterEqual(len({int(r["target_index"]) for r in score_rows}), 4)
        self.assertTrue(all(len(str(r["context_text"])) >= 256 for r in score_rows))
        self.assertGreater(manifest["v3SurgeryStats"]["replayTaggedCount"], 0)

        # 2. Length-bucketed ColocatedPairBatchSampler preserves pair co-location and groups similar lengths
        sampler = hf_trainer.ColocatedPairBatchSampler(records, batch_size=6, shuffle=True, seed=17, length_bucket_size=16)
        batches = list(sampler.iter_batches(epoch=0))
        seen = [i for b in batches for i in b]
        self.assertEqual(sorted(seen), list(range(len(records))))
        for batch in batches:
            cids = [records[i].get("contrast_pair_id") for i in batch if records[i].get("contrast_pair_id")]
            for cid in set(cids):
                self.assertEqual(cids.count(cid), 2)
            pids = [records[i].get("pair_id") for i in batch if records[i].get("pair_id")]
            for pid in set(pids):
                self.assertEqual(pids.count(pid), 2)

        # 3. Online choice permutation updates target_index + teacher_probs synchronously
        sample_choice = next(
            r for r in records if r["primitive"] == "choice" and not r.get("pair_id") and not r.get("contrast_pair_id") and not r.get("radix_stage")
        )
        sample_choice = dict(sample_choice)
        k_c = len(sample_choice["allowed_tokens"])
        sample_choice["teacher_probs"] = [0.5 if idx == sample_choice["target_index"] else 0.5 / max(1, k_c - 1) for idx in range(k_c)]
        gold_desc = sample_choice["options"][sample_choice["target_index"]]["description"]
        shuf = hf_trainer.permute_choice_record_options(sample_choice, __import__("random").Random(99), template_format="gemma_turn")
        self.assertEqual(shuf["options"][shuf["target_index"]]["description"], gold_desc)
        self.assertAlmostEqual(shuf["teacher_probs"][shuf["target_index"]], 0.5, places=6)

        # 4. LR schedules (cosine & wsd)
        lr_wsd_mid = hf_trainer.compute_lr_for_step(50, lr=4e-5, warmup_steps=5, total_opt_steps=100, schedule="wsd")
        lr_wsd_end = hf_trainer.compute_lr_for_step(99, lr=4e-5, warmup_steps=5, total_opt_steps=100, schedule="wsd")
        self.assertAlmostEqual(lr_wsd_mid, 4e-5, places=10)
        self.assertLess(lr_wsd_end, 4e-5)

        # 4b. Bug #1/#2 pure-Python regression: template auto-detection, shuffled replay logit alignment & dry-run plan
        gemma_choice = dict(sample_choice)
        gemma_choice["teacher_probs"] = [0.6 if idx == gemma_choice["target_index"] else 0.4 / max(1, k_c - 1) for idx in range(k_c)]
        shuf_auto = hf_trainer.permute_choice_record_options(gemma_choice, __import__("random").Random(123), template_format=None)
        self.assertIn("<|turn>user", shuf_auto["prompt"])
        self.assertIn("_shuffle_perm", shuf_auto)
        raw_replay_logits = [float(10 + idx) for idx in range(k_c)]
        aligned_replay = hf_trainer.align_replay_logits_for_record(shuf_auto, raw_replay_logits)
        self.assertIsNotNone(aligned_replay)
        shuf_perm = shuf_auto["_shuffle_perm"]
        self.assertEqual(aligned_replay, [raw_replay_logits[old_i] for old_i in shuf_perm])
        self.assertAlmostEqual(
            aligned_replay[shuf_auto["target_index"]],
            raw_replay_logits[gemma_choice["target_index"]],
            places=6,
        )

        plan_e4b = hf_trainer.build_dry_run_plan(hf_trainer.FULL_DEPTH_PROFILES["e4b"])
        pilot_cmd = plan_e4b["commands"]["wave33cPilot35k"]
        full_cmd = plan_e4b["commands"]["wave33cFull150k"]
        for cmd in (pilot_cmd, full_cmd):
            self.assertIn(".j-decision/datasets/j-decisionbank-150k-v6.jsonl", cmd)
            self.assertIn("--require-gemma-turn", cmd)
            self.assertIn("--lr 3e-5", cmd)
            self.assertIn("--lr-schedule cosine", cmd)
            self.assertIn("--lower-layer-lr-mult 0.50", cmd)
            self.assertIn("--lambda-ewc 0.06", cmd)
            self.assertIn("--lambda-base-kl 0.12", cmd)
            self.assertIn("--lambda-rps 0.20", cmd)
            self.assertIn("--lambda-coh 4.0", cmd)
            self.assertIn("--coh-logit-sym-weight 0.5", cmd)
            self.assertIn("--lambda-perm 2.5", cmd)
            self.assertIn("--perm-temp 2.0", cmd)
            self.assertIn("--perm-logit-weight 0.65", cmd)
            self.assertIn("--lambda-cot-lm 0.35", cmd)
            self.assertIn("--alpha-kd 0.45", cmd)
            self.assertIn("--kd-gold-only", cmd)
            self.assertIn("--skip-kd-on-replay", cmd)
            self.assertIn("--skip-kd-on-pairs", cmd)
            self.assertIn("--disable-kd-primitives score", cmd)
            self.assertIn("--score-ce-weight 1.0", cmd)
        self.assertIn("--save-checkpoints-at 0.25 0.5 0.75", full_cmd)

        # 4c. Builder Track B backfill hits multiple subkinds & recounts hydrated realperm pairs (pure Python)
        v2_synth, _, _ = bank_builder.build_corpus(target_count=160, seed=314, template_format="gemma_turn", remediated=True)
        with tempfile.TemporaryDirectory() as tmp:
            v2_path = Path(tmp) / "v2.jsonl"
            with v2_path.open("w", encoding="utf-8") as fh:
                for row in v2_synth:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            v3_recs, v3_man, v3_audit = bank_builder.build_v3_clean_corpus(
                v2_distilled_source=v2_path,
                target_count=240,
                seed=20261126,
                template_format="gemma_turn",
            )
            self.assertTrue(v3_audit["ok"])
            self.assertGreater(v3_man["realTaskPermutedPairs"]["en"], 0)
            self.assertGreater(v3_man["realTaskPermutedPairs"]["ar"], 0)
            ar_backfill_slices = {
                r.get("slice")
                for r in v3_recs
                if r.get("language") == "ar" and str(r.get("id", "")).startswith("db32-b-")
            }
            self.assertGreaterEqual(len(ar_backfill_slices), 3)

        try:
            import torch  # type: ignore
            import torch.nn as nn  # type: ignore
        except ImportError:
            self.skipTest("Optional CPU PyTorch not installed")
            return

        # 5. compute_left_pad_position_ids gives 0-indexed positions right-aligned across padding
        mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long)
        pos = hf_trainer.compute_left_pad_position_ids(mask)
        self.assertEqual(pos[0].tolist(), [0, 0, 0, 1, 2])
        self.assertEqual(pos[1].tolist(), [0, 1, 2, 3, 4])

        # 6. Auxiliary batch normalization, k_i > 2 label smoothing guard, disable_kd_primitives, lambda_rps, lambda_base_kl
        s_logits = torch.tensor([[2.0, -1.0, 0.0], [0.2, 0.3, 1.5], [1.5, -0.5, 0.0], [1.2, 0.4, -0.1]], dtype=torch.float32, requires_grad=True)
        b_logits = torch.tensor([[1.9, -0.9, 0.0], [0.0, 0.0, 0.0], [1.4, -0.4, 0.0], [0.5, 0.5, 0.5]], dtype=torch.float32)
        t_probs = torch.tensor([[0.9, 0.1, 0.0], [0.1, 0.2, 0.7], [0.8, 0.2, 0.0], [0.6, 0.3, 0.1]], dtype=torch.float32)
        loss, m = hf_trainer.compute_wave33_loss(
            student_logits=s_logits,
            valid_k=[2, 3, 2, 3],
            labels=torch.tensor([0, 2, 0, 0], dtype=torch.long),
            primitives=["noul", "score", "noul", "choice"],
            teacher_probs=t_probs,
            has_teacher=[True, True, True, True],
            disable_kd_primitives=["score"],
            lambda_rps=1.0,
            lambda_base_kl=0.25,
            base_logits=b_logits,
            is_replay=[True, False, False, False],
            normalize_aux_by_batch=True,
        )
        loss.backward()
        self.assertGreater(m["lossRps"], 0.0)
        self.assertGreater(m["lossBaseKl"], 0.0)
        self.assertGreater(m["lossKd"], 0.0)

        # Differential LR group splitting across layers.0..mid_lid vs higher layers
        class _MiniNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(4)])

        net = _MiniNet()
        groups = hf_trainer.split_optimizer_param_groups(net, lr=4e-5, mid_lid=1, lower_layer_lr_mult=0.25)
        self.assertEqual(len(groups), 2)
        self.assertAlmostEqual(groups[0]["lr"], 4e-5)
        self.assertAlmostEqual(groups[1]["lr"], 1e-5)

        # 7. Verify skip_kd_on_replay zeroes KD loss both with L_base_kl and cleanly decoupled (base_logits=None)
        replay_loss, replay_m = hf_trainer.compute_wave33_loss(
            student_logits=s_logits[:2].detach().clone().requires_grad_(True),
            valid_k=[2, 3],
            labels=torch.tensor([0, 2], dtype=torch.long),
            primitives=["noul", "choice"],
            teacher_probs=t_probs[:2, :3],
            has_teacher=[False, False],
            skip_kd_on_replay=True,
            lambda_base_kl=0.10,
            base_logits=b_logits[:2, :3],
            is_replay=[True, True],
        )
        replay_loss.backward()
        self.assertEqual(replay_m["lossKd"], 0.0)
        self.assertGreater(replay_m["lossBaseKl"], 0.0)

        replay_no_cache_loss, replay_no_cache_m = hf_trainer.compute_wave33_loss(
            student_logits=s_logits[:2].detach().clone().requires_grad_(True),
            valid_k=[2, 3],
            labels=torch.tensor([0, 2], dtype=torch.long),
            primitives=["noul", "choice"],
            teacher_probs=t_probs[:2, :3],
            has_teacher=[True, True],
            skip_kd_on_replay=True,
            lambda_base_kl=0.0,
            base_logits=None,
            is_replay=[True, True],
        )
        replay_no_cache_loss.backward()
        self.assertEqual(replay_no_cache_m["lossKd"], 0.0)
        self.assertEqual(replay_no_cache_m["lossBaseKl"], 0.0)

        # 8. Wave 3.3c-v2: _gen_track_a_item subkind==2 (oss_rag_faithfulness) spans all 5 grades (0..4)
        faith_targets = set()
        for fid in (2, 7, 12, 17, 22):
            rec_f = bank_builder._gen_track_a_item(fid, __import__("random").Random(fid), "gemma_turn")
            self.assertEqual(rec_f["source_family"], "oss_rag_faithfulness")
            faith_targets.add(int(rec_f["target_index"]))
        self.assertEqual(faith_targets, {0, 1, 2, 3, 4})

        # 9. augment_permuted_choice_pairs prioritizes K=6..12, avoids pair_id collisions, and aligns teacher_probs
        high_k_cand = dict(
            bank_builder._make_record(
                rec_id="hk-ar-1",
                track="track_b_gcc_ar",
                slice_name="gcc_nca_ecc_triage",
                source_family="gcc_nca_ecc_triage",
                language="ar",
                primitive="choice",
                domain="triage",
                context_text="سياق تجريبي لتوجيه التذاكر ضمن ثمانية أقسام تشغيلية محلية مع تدقيق الصلاحيات الكامل.",
                instructions="اختر الجهة المسؤولة عن البلاغ.",
                question_id="q_hk",
                options=[(bank_builder.CANONICAL_ALPHA_62[j], f"k{j}", f"خيار {j}") for j in range(8)],
                target_index=3,
                split_group="sg_hk",
                template_format="gemma_turn",
            )
        )
        high_k_cand["teacher_probs"] = [0.02, 0.03, 0.05, 0.72, 0.08, 0.05, 0.03, 0.02]
        low_k_cand = dict(sample_choice)
        low_k_cand["id"] = "lk-en-1"
        low_k_cand["language"] = "ar"
        low_k_cand["pair_id"] = None
        low_k_cand["pair_role"] = None
        low_k_cand["contrast_pair_id"] = None
        low_k_cand["radix_stage"] = None
        # Pre-seed collision on realperm-v4-ar-000000 to verify collision avoidance
        existing_collision = dict(low_k_cand)
        existing_collision["id"] = "existing-col"
        existing_collision["pair_id"] = "realperm-v4-ar-000000"
        existing_collision["pair_role"] = "primary"
        aug_list = [existing_collision, low_k_cand, high_k_cand]
        _, ar_aug = bank_builder.augment_permuted_choice_pairs(
            aug_list,
            max_en_pairs=0,
            max_ar_pairs=1,
            rng=__import__("random").Random(42),
            template_format="gemma_turn",
            pid_prefix="realperm-v4",
            prefer_high_k=True,
        )
        self.assertEqual(ar_aug, 1)
        self.assertEqual(high_k_cand["pair_role"], "primary")
        self.assertEqual(high_k_cand["pair_id"], "realperm-v4-ar-000001")
        hk_twin = aug_list[-1]
        self.assertEqual(hk_twin["pair_role"], "permuted")
        self.assertEqual(hk_twin["pair_id"], "realperm-v4-ar-000001")
        hk_inv = hk_twin["inv_perm_indices"]
        self.assertAlmostEqual(
            hk_twin["teacher_probs"][hk_twin["target_index"]],
            high_k_cand["teacher_probs"][high_k_cand["target_index"]],
            places=6,
        )
        self.assertAlmostEqual(hk_twin["teacher_probs"][hk_inv[4]], high_k_cand["teacher_probs"][4], places=6)

        # 10. build_v3_clean_corpus excludes v63_* from is_replay and mixes concise rubric & Level/المستوى scores
        v2_anchor_synth, _, _ = bank_builder.build_corpus(target_count=180, seed=555, template_format="gemma_turn", remediated=True)
        for idx_a in range(min(30, len(v2_anchor_synth))):
            if v2_anchor_synth[idx_a]["primitive"] == "choice" and not v2_anchor_synth[idx_a].get("pair_id"):
                v2_anchor_synth[idx_a]["source_family"] = "v63_policy_diff_risk"
                v2_anchor_synth[idx_a]["slice"] = "v63_policy_diff_risk"
        with tempfile.TemporaryDirectory() as tmp4:
            v2_p4 = Path(tmp4) / "v2_4.jsonl"
            with v2_p4.open("w", encoding="utf-8") as fh:
                for row in v2_anchor_synth:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            v4_recs, v4_man, v4_audit = bank_builder.build_v3_clean_corpus(
                v2_distilled_source=v2_p4,
                target_count=260,
                seed=20261127,
                template_format="gemma_turn",
                rich_score_fraction=0.05,
                replay_fraction=0.10,
            )
            self.assertTrue(v4_audit["ok"])
            self.assertFalse(any(str(r.get("source_family", "")).startswith("v63_") and r.get("is_replay") for r in v4_recs))
            rich_scores = [r for r in v4_recs if r.get("source_family") in ("oss_rich_evidence_grade", "gcc_rich_arabic_evidence")]
            self.assertGreaterEqual(len(rich_scores), 10)
            descs_flat = {r["options"][2]["description"] for r in rich_scores}
            self.assertTrue(any("Level 3" in d or "المستوى 3" in d for d in descs_flat))
            self.assertTrue(any("Partial background" in d or "سياق تمهيدي" in d for d in descs_flat))
            en_grades = {r["target_index"] for r in rich_scores if r["language"] == "en"}
            ar_grades = {r["target_index"] for r in rich_scores if r["language"] == "ar"}
            self.assertEqual(en_grades, {0, 1, 2, 3, 4})
            self.assertEqual(ar_grades, {0, 1, 2, 3, 4})
            for rs in rich_scores:
                self.assertEqual(rs["question_id"], "q")
                self.assertEqual(rs["domain"], "evidence_retrieval")
                ctx = str(rs["context_text"])
                self.assertLess(len(ctx), 800)
                for forbidden in ("[Document A]", "[Document B]", "[Candidate Claim]", "[الملخص قيد التقييم]"):
                    self.assertNotIn(forbidden, ctx)

        # 11. compute_wave33_loss with skip_kd_on_pairs=True zeroes KD on (primary, complement) AND (primary, permuted) pairs only
        pair_loss, pair_m = hf_trainer.compute_wave33_loss(
            student_logits=s_logits[:4].detach().clone().requires_grad_(True),
            valid_k=[2, 2, 3, 3],
            labels=torch.tensor([0, 1, 2, 0], dtype=torch.long),
            primitives=["noul", "noul", "score", "choice"],
            teacher_probs=torch.tensor(
                [[0.8, 0.2, 0.0], [0.2, 0.8, 0.0], [0.1, 0.2, 0.7], [0.7, 0.2, 0.1]],
                dtype=torch.float32,
            ),
            has_teacher=[True, True, True, True],
            pair_roles=["primary", "complement", None, "contrast"],
            pair_ids=["p1", "p1", None, None],
            skip_kd_on_pairs=True,
            kd_gold_only=True,
            disable_kd_primitives=[],
        )
        pair_loss.backward()
        self.assertGreater(pair_m["lossKd"], 0.0)

        only_pair_loss, only_pair_m = hf_trainer.compute_wave33_loss(
            student_logits=s_logits[:4].detach().clone().requires_grad_(True),
            valid_k=[2, 2, 3, 3],
            labels=torch.tensor([0, 1, 0, 2], dtype=torch.long),
            primitives=["noul", "noul", "choice", "choice"],
            teacher_probs=torch.tensor(
                [[0.8, 0.2, 0.0], [0.2, 0.8, 0.0], [0.7, 0.2, 0.1], [0.1, 0.2, 0.7]],
                dtype=torch.float32,
            ),
            has_teacher=[True, True, True, True],
            pair_roles=["primary", "complement", "primary", "permuted"],
            pair_ids=["p1", "p1", "p2", "p2"],
            skip_kd_on_pairs=True,
            kd_gold_only=True,
        )
        only_pair_loss.backward()
        self.assertEqual(only_pair_m["lossKd"], 0.0)

        # 12. score_ce_weight <= 1.0 scales score CE proportionally while > 1.0 fails closed
        score_logits = torch.tensor([[0.4, 0.2, 1.1, -0.3, -0.5], [1.2, -0.4, 0.3, 0.1, 0.0]], dtype=torch.float32)
        score_labels = torch.tensor([2, 1], dtype=torch.long)
        _, sc_m_base = hf_trainer.compute_wave33_loss(
            student_logits=score_logits,
            valid_k=[5, 5],
            labels=score_labels,
            primitives=["score", "score"],
            score_ce_weight=1.0,
        )
        _, sc_m_scaled = hf_trainer.compute_wave33_loss(
            student_logits=score_logits,
            valid_k=[5, 5],
            labels=score_labels,
            primitives=["score", "score"],
            score_ce_weight=0.5,
        )
        self.assertAlmostEqual(sc_m_scaled["lossCe"], sc_m_base["lossCe"] * 0.5, places=5)
        with self.assertRaisesRegex(ValueError, "ERR_INVALID_SCORE_CE_WEIGHT"):
            hf_trainer.compute_wave33_loss(
                student_logits=score_logits,
                valid_k=[5, 5],
                labels=score_labels,
                primitives=["score", "score"],
                score_ce_weight=1.5,
            )

        non_score_logits = score_logits[:, :3]
        _, ch_m_base = hf_trainer.compute_wave33_loss(
            student_logits=non_score_logits,
            valid_k=[3, 2],
            labels=torch.tensor([1, 0], dtype=torch.long),
            primitives=["choice", "noul"],
            score_ce_weight=1.0,
        )
        _, ch_m_scaled = hf_trainer.compute_wave33_loss(
            student_logits=non_score_logits,
            valid_k=[3, 2],
            labels=torch.tensor([1, 0], dtype=torch.long),
            primitives=["choice", "noul"],
            score_ce_weight=0.5,
        )
        self.assertAlmostEqual(ch_m_scaled["lossCe"], ch_m_base["lossCe"], places=6)

    def test_wave5a5_fetch_and_normalize_never_passes_trust_remote_code(self) -> None:
        import types

        captured_calls: list[dict[str, object]] = []

        def fake_load_dataset(
            repo_id: str,
            cfg: str | None = None,
            *,
            split: str = "train",
            trust_remote_code: bool = False,
            **extra: object,
        ) -> object:
            captured_calls.append(
                {
                    "repo_id": repo_id,
                    "cfg": cfg,
                    "split": split,
                    "trust_remote_code": trust_remote_code,
                    "extra": extra,
                }
            )
            raise RuntimeError("stop-after-capture")

        fake_mod = types.ModuleType("datasets")
        fake_mod.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
        prev = sys.modules.get("datasets")
        sys.modules["datasets"] = fake_mod
        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(RuntimeError, "stop-after-capture"):
                    oss_fetch.fetch_and_normalize_oss_datasets(
                        dataset_keys=["quartz"],
                        out_path=Path(tmp) / "out.jsonl",
                        skip_live_license_check=True,
                    )
        finally:
            if prev is None:
                sys.modules.pop("datasets", None)
            else:
                sys.modules["datasets"] = prev

        self.assertEqual(len(captured_calls), 1)
        self.assertFalse(bool(captured_calls[0]["trust_remote_code"]))


if __name__ == "__main__":
    unittest.main()
