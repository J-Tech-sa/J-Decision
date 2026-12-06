#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for Wave 3.2 corpus builder, 3-layer firewall, and offline distillation."""

from __future__ import annotations

import hashlib
import http.server
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path
from typing import Any, Dict, List

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import distill_offline_teachers as distill  # noqa: E402
import schema_validator as sv  # noqa: E402


class TestWave32Firewall(unittest.TestCase):
    def test_layer1_license_and_provenance_gate(self) -> None:
        for lic in ("Apache-2.0", "MIT", "BSD-3-Clause", "(MIT OR Apache-2.0)", "CC-BY-4.0", "CC0-1.0"):
            ok, msg = fw.evaluate_dataset_license(lic)
            self.assertTrue(ok, f"Expected permissive license {lic} to pass: {msg}")

        for bad in ("CC-BY-SA-4.0", "CC-BY-NC-4.0", "GPL-3.0-only", "AGPL-3.0", "LGPL-2.1", "SSPL-1.0", "", None):
            ok, _ = fw.evaluate_dataset_license(bad)
            self.assertFalse(ok, f"Expected disallowed license {bad!r} to fail closed")

        clean = {
            "source_license": "Apache-2.0",
            "source_repo": "j-tech-oss/sample-en-governance",
            "source_family": "oss_rfc_architecture",
            "context_text": "Sovereign evaluation using J-Decision and PDPL Article 29 masking.",
        }
        self.assertEqual(fw.audit_source_provenance(clean), [])

        # Reject PRC dataset origin
        prc_rec = {
            "source_license": "Apache-2.0",
            "source_repo": "Qwen/Qwen2.5-Decision",
            "source_family": "oss_rfc_architecture",
        }
        errs = fw.audit_source_provenance(prc_rec)
        self.assertTrue(any("ERR_DATASET_PRC_ORIGIN_FORBIDDEN" in e for e in errs), errs)

        # Reject cloud-API distilled corpus
        cloud_rec = {
            "source_license": "MIT",
            "source_repo": "community/ShareGPT-distill",
            "distilled_from_cloud_api": True,
        }
        errs_cloud = fw.audit_source_provenance(cloud_rec)
        self.assertTrue(any("ERR_CLOUD_API_DISTILLATION_FORBIDDEN" in e for e in errs_cloud), errs_cloud)

        # Reject Arabic phonetic brand spelling & PDPL Art 33 residency misuse & invalid ZATCA TIN
        bad_brand = "\u062c\u0627\u064a \u062a\u0643"
        brand_rec = {
            "source_license": "Apache-2.0",
            "source_family": "gcc_pdpl_art29_compliance",
            "context_text": f"مذكرة {bad_brand} لنقل البيانات بموجب المادة 33 cross-border residency",
            "zatca_tin": "212345678901233",
        }
        hygiene_errs = fw.check_brand_and_statutory_hygiene(brand_rec)
        self.assertTrue(any("ERR_BRAND_PHONETIC_ARABIC" in e for e in hygiene_errs), hygiene_errs)
        self.assertTrue(any("ERR_PDPL_STATUTE_MISCITATION" in e for e in hygiene_errs), hygiene_errs)
        self.assertTrue(any("ERR_ZATCA_TIN_INVALID" in e for e in hygiene_errs), hygiene_errs)

    def test_layer2_source_family_disjointness(self) -> None:
        for bad_fam in (
            "clause_change",
            "ledger_reconcile",
            "mmlu-pro",
            "lex-glue-scotus",
            "halueval-qa",
            "nlu-eval-68",
            "oss_massive_bilingual_intent",
            "oss_massive_bilingual_k9_30",
        ):
            errs = fw.check_source_family_disjointness({"source_family": bad_fam})
            self.assertTrue(any("ERR_EVAL_FAMILY_CONTAMINATION" in e for e in errs), f"Expected {bad_fam} rejected")

        for bad_repo in (
            "carlosxiang/JEVal",
            "startlux-models/DecisionPivot",
            "AmazonScience/massive",
            "mteb/amazon_massive_intent",
            "xliuhw/NLU-Evaluation-Data",
        ):
            errs = fw.check_source_family_disjointness({"source_repo": bad_repo})
            self.assertTrue(any("ERR_EVAL_FAMILY_CONTAMINATION" in e for e in errs), f"Expected {bad_repo} rejected")

        self.assertEqual(fw.check_source_family_disjointness({"source_family": "oss_rfc_architecture"}), [])

    def test_layer3_dedup_firewall_catches_all_tiers_and_logs_zero_eval_text(self) -> None:
        eval_canary_text = "CANARY_EVAL_MARKER_XYZ sovereign audit ledger verification window across Riyadh clusters."
        eval_ar = "مراجعة امتثال الفاتورة الإلكترونية المرحلة الثانية للمنشأة السيادية بالرياض"

        idx = fw.BlindContaminationIndex(cosine_threshold=0.85, char_threshold=0.65)
        idx.add_text(eval_canary_text, suite_label="sealed")
        idx.add_text(eval_ar, suite_label="sealed")
        idx.finalize()

        # 1. Exact raw match
        hit_raw = idx.check_text(eval_canary_text)
        self.assertIsNotNone(hit_raw)
        self.assertEqual(hit_raw[0], "exact_raw_sha256")

        # 2. Normalized Arabic diacritics / alef / ta-marbuta match
        eval_ar_diacritics = "مُرَاجَعَة امتثال الفاتوره الالكترونيه المرحله الثانيه للمنشأه السياديه بالرياض!"
        hit_norm = idx.check_text(eval_ar_diacritics)
        self.assertIsNotNone(hit_norm)
        self.assertEqual(hit_norm[0], "normalized_sha256")

        # 3. Word 5-gram overlap
        hit_w5 = idx.check_text("Prefix clause: sovereign audit ledger verification window across unrelated nodes.")
        self.assertIsNotNone(hit_w5)
        self.assertEqual(hit_w5[0], "word_5gram")

        # 4. Cosine >= 0.85 near-duplicate check via run_dedup_firewall
        base_doc = (
            "Operational postmortem ticket OPS-991 confirms internal certificate rotation window across zone-b nodes "
            "with TLS_AES_256_GCM_SHA384 and zero outbound external socket allocations during peak window."
        )
        near_dup = (
            "Operational postmortem ticket OPS-991 confirms internal certificate rotation window across zone-b nodes "
            "with TLS_AES_256_GCM_SHA384 and zero outbound external socket allocations during maintenance."
        )
        with tempfile.TemporaryDirectory() as tmp:
            eval_file = Path(tmp) / "eval.jsonl"
            eval_file.write_text(json.dumps({"state": base_doc}) + "\n", encoding="utf-8")
            # Also include raw eval_canary_text to confirm report never leaks eval text
            eval_file.write_text(
                json.dumps({"state": base_doc}) + "\n" + json.dumps({"state": eval_canary_text}) + "\n",
                encoding="utf-8",
            )
            candidates = [
                {
                    "id": "cand-near-dup",
                    "source_license": "Apache-2.0",
                    "source_family": "oss_rfc_architecture",
                    "context_text": near_dup,
                    "instructions": "Evaluate?",
                },
                {
                    "id": "cand-clean",
                    "source_license": "Apache-2.0",
                    "source_family": "oss_rfc_architecture",
                    "context_text": (
                        "Unrelated procurement budget directive for Abha cold-chain storage depots specifying "
                        "refrigerated pallet sensors, backup diesel generator thresholds, and local maintenance sign-offs."
                    ),
                    "instructions": "Evaluate?",
                },
            ]
            kept, report = fw.run_dedup_firewall(
                candidates,
                eval_dirs=[("mock_eval", eval_file)],
                cosine_threshold=0.85,
                mode="filter",
            )
            self.assertEqual([r["id"] for r in kept], ["cand-clean"])
            self.assertFalse(report["sealedTextLogged"])
            report_json = json.dumps(report)
            self.assertNotIn("CANARY_EVAL_MARKER_XYZ", report_json)
            self.assertGreaterEqual(
                report["dropCounts"]["eval_word_5gram"] + report["dropCounts"]["eval_embedding_cosine"],
                1,
            )

    def test_wave9_unbounded_char5gram_semantic_and_wave10_holdout_firewall(self) -> None:
        # 1. Verify default suite discovery registers all 4 frozen Wave 10 holdouts
        suites, _ = fw.discover_default_eval_suites(TRAINING_DIR.parent)
        suite_names = {name for name, _ in suites}
        for req in ("w10_b2_extended_cal", "w10_b3_proof_a_v2", "w10_b4_proof_c_v2", "w10_s3_saudi_statutory"):
            self.assertIn(req, suite_names)

        # 2. Verify non-loopback embedder URL fails closed
        with self.assertRaisesRegex(ValueError, "ERR_WAN_EGRESS_FORBIDDEN"):
            fw.validate_loopback_embedder_url("https://api.example.com/v1/embeddings")

        # 3. Verify >1024 compact-char eval leak & semantic paraphrase detection
        long_pad = "x" * 1050
        eval_long_tail = (
            f"{long_pad} UniqueSovereignFinancialLedgerAttestationCheck77442299 across airgapped node cluster."
        )
        paraphrase_target = "Verify whether the internal treasury settlement ledger complies with dual-officer approval rules."
        paraphrase_train = "Confirm if the in-house finance clearing book obeys two-signatory authorization policy."

        class MockEmbedHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(n).decode("utf-8"))
                out_data = []
                for idx, txt in enumerate(payload.get("input", [])):
                    low = txt.lower()
                    if "treasury settlement" in low or "finance clearing" in low:
                        vec = [1.0, 0.0, 0.0, 0.0]
                    elif "long" in low or "uniqu" in low or "xxxx" in low:
                        vec = [0.0, 1.0, 0.0, 0.0]
                    else:
                        vec = [0.0, 0.0, 1.0, 0.0]
                    out_data.append({"index": idx, "embedding": vec})
                body = json.dumps({"data": out_data}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockEmbedHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}"
            with tempfile.TemporaryDirectory() as tmp:
                eval_file = Path(tmp) / "holdout.jsonl"
                eval_file.write_text(
                    "\n".join([
                        json.dumps({"state": eval_long_tail}),
                        json.dumps({"state": paraphrase_target}),
                    ]) + "\n",
                    encoding="utf-8",
                )
                sem_cache = Path(tmp) / "sem-cache.jsonl"
                # Insert extra tokens inside the unique phrase so word-5-gram misses, testing unbounded char-5-gram
                obfuscated_long_leak = (
                    f"{long_pad} Unique Sovereign Financial Ledger Attestation Check 77442299 across airgapped nodes!"
                )
                obfuscated_long_leak = obfuscated_long_leak.replace("Sovereign", "Sov_e_reign")
                candidates = [
                    {
                        "id": "cand-long-char5-leak",
                        "source_license": "Apache-2.0",
                        "source_family": "oss_rfc_architecture",
                        "context_text": eval_long_tail.replace("UniqueSovereign", "Uniqu_eSovereign"),
                        "instructions": "Evaluate?",
                    },
                    {
                        "id": "cand-sem-paraphrase",
                        "source_license": "Apache-2.0",
                        "source_family": "oss_rfc_architecture",
                        "context_text": paraphrase_train,
                        "instructions": "Evaluate?",
                    },
                    {
                        "id": "cand-clean",
                        "source_license": "Apache-2.0",
                        "source_family": "oss_rfc_architecture",
                        "context_text": "Completely separate solar panel inverter cooling check at Najran depot unit 42.",
                        "instructions": "Evaluate?",
                    },
                ]
                kept, report = fw.run_dedup_firewall(
                    candidates,
                    eval_dirs=[("mock_w10", eval_file)],
                    embedder_url=url,
                    semantic_cosine_threshold=0.90,
                    semantic_cache_path=sem_cache,
                    mode="filter",
                )
                self.assertEqual([r["id"] for r in kept], ["cand-clean"])
                self.assertEqual(report["compactLenGt1024Unchecked"], 0)
                self.assertIsNone(report["char5GramMaxCompactLength"])
                self.assertEqual(report["compactLenGt1024Count"], 1)
                self.assertTrue(report["semanticScreeningEnabled"])
                self.assertGreaterEqual(report["dropCounts"]["eval_char_5gram"], 1)
                self.assertGreaterEqual(report["dropCounts"]["eval_semantic_embedding_cosine"], 1)

                # Audit mode must fail if massiveRecordCount > 0 even when text has no eval overlap
                massive_row = [{
                    "id": "m-1",
                    "source_license": "Apache-2.0",
                    "source_family": "oss_massive_bilingual_intent",
                    "context_text": "Brand new unrelated MASSIVE row never seen before at Riyadh branch office 9912.",
                }]
                _, massive_audit = fw.run_dedup_firewall(
                    massive_row,
                    eval_dirs=[("mock_w10", eval_file)],
                    mode="audit",
                )
                self.assertFalse(massive_audit["ok"])
                self.assertGreaterEqual(massive_audit["massiveRecordCount"], 1)
        finally:
            server.shutdown()
            server.server_close()


class TestWave32CorpusAndDistiller(unittest.TestCase):
    def test_build_corpus_tracks_length_contrast_pairs_and_radix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = Path(tmp) / "bank-300.jsonl"
            manifest_path = Path(tmp) / "manifest.json"
            audit_path = Path(tmp) / "audit.json"

            records, manifest, audit = bank_builder.build_corpus(
                target_count=300,
                seed=12345,
                template_format="gemma_turn",
            )
            self.assertEqual(len(records), 300)
            self.assertTrue(audit["ok"])
            self.assertEqual(manifest["provenanceLicense"], "Apache-2.0")
            self.assertFalse(manifest["cloudApiDistillationUsed"])

            # Verify Track A/B/C presence & 256..6000 char envelope
            tracks = set()
            contrast_groups: Dict[str, List[Dict[str, Any]]] = {}
            radix_records: List[Dict[str, Any]] = []
            for r in records:
                tracks.add(r["track"])
                ctx_len = len(r["context_text"])
                self.assertGreaterEqual(ctx_len, 256)
                self.assertLessEqual(ctx_len, 6000)
                self.assertIn(r["teacher_route"], ("google/gemma-4-31B-it", "IFM/Jais-3-32B"))
                if r.get("pair_role") == "contrast":
                    contrast_groups.setdefault(r["contrast_pair_id"], []).append(r)
                if r.get("radix_stage") is not None:
                    radix_records.append(r)

            self.assertEqual(tracks, {"track_a_oss_en", "track_b_gcc_ar", "track_c_contrast_radix"})
            self.assertGreater(len(contrast_groups), 10)
            for cid, pair in contrast_groups.items():
                self.assertEqual(len(pair), 2, cid)
                r0, r1 = pair
                self.assertEqual(r0["primitive"], r1["primitive"])
                self.assertEqual(r0["language"], r1["language"])
                self.assertEqual(len(r0["options"]), len(r1["options"]))
                self.assertEqual(r0["split_group"], r1["split_group"])
                self.assertNotEqual(r0["target_index"], r1["target_index"], f"Contrast pair {cid} must flip label")

            # Verify K=16..100 two-pass radixBase Pass-1 + Pass-2 formatting
            self.assertGreaterEqual(len(radix_records), 4)
            p1_rows = [r for r in radix_records if r["radix_stage"] == "pass1_bucket"]
            p2_rows = [r for r in radix_records if r["radix_stage"] == "pass2_leaf"]
            self.assertEqual(len(p1_rows), len(p2_rows))
            for r in radix_records:
                self.assertGreaterEqual(r["full_option_count"], 16)
                self.assertLessEqual(r["full_option_count"], 100)
                self.assertIn(r["radix_base"], (10, 16, 62))
                for tok in r["allowed_tokens"]:
                    self.assertEqual(len(tok), 1)

            with out_jsonl.open("w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            ok, _, errs = sv.validate_training_corpus(out_jsonl, require_split_group=True)
            self.assertTrue(ok, f"Schema validator failed: {errs}")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            audit_path.write_text(json.dumps(audit), encoding="utf-8")

    def test_distiller_security_gates_and_local_http_soft_prob_extraction(self) -> None:
        # 1. Reject cloud API teachers, PRC teachers, and public WAN hosts
        for bad_cloud in ("openai/gpt-4o", "gemini-2.5-pro", "anthropic/claude-3.7-sonnet", "xai/grok-3"):
            with self.assertRaises(distill.DistillationError) as ctx:
                distill.assert_teacher_allowed(bad_cloud)
            self.assertEqual(ctx.exception.code, "ERR_CLOUD_API_TEACHER_FORBIDDEN")

        for bad_prc in ("Qwen/Qwen3-32B", "deepseek-ai/DeepSeek-V3"):
            with self.assertRaises(distill.DistillationError) as ctx:
                distill.assert_teacher_allowed(bad_prc)
            self.assertEqual(ctx.exception.code, "ERR_TEACHER_PROVENANCE_REJECTED")

        with self.assertRaises(distill.DistillationError) as ctx_wan:
            distill.validate_local_endpoint("https://api.example.com/v1/decisions")
        self.assertEqual(ctx_wan.exception.code, "ERR_WAN_EGRESS_FORBIDDEN")

        # 2. Fail closed on missing token probability/logit (ERR_MISSING_TOKEN_PROBS)
        with self.assertRaises(distill.DistillationError) as ctx_miss:
            distill.normalize_token_probs_or_fail({"Y": 0.9}, ["Y", "N"])
        self.assertEqual(ctx_miss.exception.code, "ERR_MISSING_TOKEN_PROBS")

        # Exact float32 underflow maps strictly to -88.0
        probs_uf, logits_uf = distill.normalize_token_probs_or_fail({"Y": 1.0, "N": 0.0}, ["Y", "N"])
        self.assertAlmostEqual(sum(probs_uf), 1.0, places=5)
        self.assertEqual(logits_uf[1], distill.FLOAT32_MIN_LOGPROB)

        # 3. Real local 127.0.0.1 HTTP server mimicking /v1/decisions for both Apache-2.0 teachers
        class MockDecisionsHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                tokens = body["target_tokens"]
                assert body.get("n_predict") == 0
                token_logits = {tok: (2.2 if i == 0 else -0.5) for i, tok in enumerate(tokens)}
                resp = json.dumps({"branches": [{"token_logits": token_logits}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        server = http.server.HTTPServer(("127.0.0.1", 0), MockDecisionsHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                in_path = Path(tmp) / "in.jsonl"
                out_path = Path(tmp) / "distilled.jsonl"
                receipt_path = Path(tmp) / "receipt.json"
                manifest_path = Path(tmp) / "manifest.json"

                records, _, _ = bank_builder.build_corpus(target_count=40, seed=77, template_format="raw")
                with in_path.open("w", encoding="utf-8") as fh:
                    for r in records:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")

                url = f"http://127.0.0.1:{port}/v1/decisions"
                receipt, manifest = distill.run_distillation(
                    input_path=in_path,
                    out_path=out_path,
                    receipt_out=receipt_path,
                    manifest_out=manifest_path,
                    backend="local_llama_decisions",
                    en_url=url,
                    ar_url=url,
                )
                self.assertEqual(receipt["executionMode"], "OFFLINE_APACHE2_TEACHER_DISTILLATION")
                self.assertEqual(receipt["cloudApiCalls"], 0)
                self.assertEqual(receipt["wanEgressBytes"], 0)
                self.assertEqual(receipt["outputTokensTotal"], 0)
                self.assertEqual(receipt["totalRecords"], len(records))
                self.assertEqual(len(receipt["receiptSha256"]), 64)
                self.assertTrue(Path(f"{receipt_path}.sha256").exists())
                self.assertTrue(Path(f"{manifest_path}.sha256").exists())
                self.assertTrue(Path(f"{out_path}.sha256").exists())
                self.assertEqual(manifest["provenanceLicense"], "Apache-2.0")

                # Validate distilled JSONL against schema_validator
                ok_sv, _, sv_errs = sv.validate_training_corpus(out_path, require_split_group=True)
                self.assertTrue(ok_sv, sv_errs)
                for _, row in sv.load_jsonl_records(out_path):
                    self.assertEqual(row["teacher_output_tokens"], 0)
                    self.assertEqual(len(row["teacher_probs"]), len(row["allowed_tokens"]))
                    self.assertAlmostEqual(sum(row["teacher_probs"]), 1.0, places=4)
        finally:
            server.shutdown()
            server.server_close()

    def test_wave9_v6_clean_purges_massive_and_adds_five_slices(self) -> None:
        base, _, _ = bank_builder.build_corpus(target_count=120, seed=909, template_format="gemma_turn", remediated=True)
        base.append(
            bank_builder._make_record(
                rec_id="syn-massive-drop-1",
                track="track_a_oss_en",
                slice_name="oss_massive_bilingual_intent",
                source_family="oss_massive_bilingual_intent",
                language="en",
                primitive="choice",
                domain="nlu",
                context_text="Wake me up at six tomorrow morning for my flight itinerary check.",
                instructions="Select intent.",
                question_id="q_intent",
                options=[("A", "alarm_set", "Set alarm"), ("B", "weather_query", "Weather")],
                target_index=0,
                split_group="syn_massive_grp",
                template_format="gemma_turn",
            )
        )
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            v6_in = tdir / "v6_in.jsonl"
            with v6_in.open("w", encoding="utf-8") as fh:
                for r in base:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            kept, manifest, audit = bank_builder.build_v6_clean_corpus(
                v5_source=v6_in,
                target_count=180,
                seed=20261202,
                template_format="gemma_turn",
                eval_dirs=(),
                lockfile_path=None,
                preserve_upgraded_v6=True,
                add_wave9_slices=True,
                equalized_perm_target_per_lang=6,
                coherence_pair_count=12,
                cot_target_count=20,
            )
            self.assertTrue(audit["ok"])
            self.assertEqual(audit["massiveRecordCount"], 0)
            self.assertEqual(manifest["massiveRecordCount"], 0)
            self.assertEqual(manifest["compactLenGt1024Unchecked"], 0)
            sfs = {r.get("source_family") for r in kept}
            self.assertNotIn("oss_massive_bilingual_intent", sfs)
            for expected_w9 in (
                "wave9_safety_hard_neg_polarity",
                "wave9_ar_antonym_complements",
                "wave9_saudi_gulf_dialects",
                "wave9_ar_score_k5_faithfulness",
                "wave9_bilingual_k9_30_routing",
            ):
                self.assertIn(expected_w9, sfs)

    def test_http_post_json_bypasses_proxy_env_on_loopback(self) -> None:
        class EchoHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/embeddings":
                    payload = {"data": [{"embedding": [3.0, 4.0]} for _ in body.get("input", [])]}
                else:
                    payload = {"ok": True, "echo": body}
                resp = json.dumps(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

        server = http.server.HTTPServer(("127.0.0.1", 0), EchoHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:1",
                "http_proxy": "http://127.0.0.1:1",
                "HTTPS_PROXY": "http://127.0.0.1:1",
                "https_proxy": "http://127.0.0.1:1",
                "ALL_PROXY": "http://127.0.0.1:1",
                "all_proxy": "http://127.0.0.1:1",
                "NO_PROXY": "",
                "no_proxy": "",
            }
            with mock.patch.dict(os.environ, proxy_env, clear=False):
                out = distill._http_post_json(
                    f"http://127.0.0.1:{port}/v1/decisions",
                    {"ping": "loopback"},
                    timeout=5,
                )
                vecs = fw.fetch_local_embeddings_batch(
                    ["sample text"],
                    embedder_url=f"http://127.0.0.1:{port}",
                )
            self.assertEqual(out, {"ok": True, "echo": {"ping": "loopback"}})
            self.assertEqual(len(vecs), 1)
            self.assertAlmostEqual(vecs[0][0], 0.6, places=6)
            self.assertAlmostEqual(vecs[0][1], 0.8, places=6)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
