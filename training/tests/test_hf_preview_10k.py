#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Behavioral unit tests for Wave 5D-5 10K pure Apache-2.0 HF dataset preview exporter."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

TRAINING_DIR = Path(__file__).resolve().parents[1]
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import build_hf_preview_10k as builder  # noqa: E402


def _make_record(
    rec_id: str,
    *,
    lang: str = "en",
    primitive: str = "choice",
    source_license: str = "Apache-2.0",
    provenance_license: str = "Apache-2.0",
    source_family: str = "oss_rfc_architecture",
    teacher_license: str = "Apache-2.0",
    pair_id: str | None = None,
    pair_role: str | None = None,
    context_text: str | None = None,
    instructions: str = "Select the verified decision option.",
) -> Dict[str, Any]:
    ctx = context_text or (
        f"Sovereign review record {rec_id} analyzing local cluster policy compliance and routing guarantees."
        if lang == "en"
        else f"سجل مراجعة سيادي رقم {rec_id} لتحليل ضوابط الامتثال وحماية البيانات محلياً."
    )
    opts = (
        [
            {"token": "A", "key": "allow", "description": "Safe deterministic path"},
            {"token": "B", "key": "review", "description": "Escalate for compliance check"},
        ]
        if primitive == "choice"
        else (
            [
                {"token": "Y", "key": "yes", "description": "Yes"},
                {"token": "N", "key": "no", "description": "No"},
            ]
            if primitive == "noul"
            else [
                {"token": "1", "key": "1", "description": "Low"},
                {"token": "2", "key": "2", "description": "Mid"},
                {"token": "3", "key": "3", "description": "High"},
            ]
        )
    )
    rec: Dict[str, Any] = {
        "id": rec_id,
        "slice": source_family,
        "primitive": primitive,
        "language": lang,
        "context_text": ctx,
        "instructions": instructions,
        "options": opts,
        "prompt": f"{ctx}\n{instructions}\n{opts[0]['key']}|{opts[1]['key']}",
        "allowed_tokens": [o["token"] for o in opts],
        "target_index": 0,
        "model_family": "google/gemma-4-E4B-it",
        "provenance_license": provenance_license,
        "source_family": source_family,
        "source_license": source_license,
        "teacher_license": teacher_license,
    }
    if pair_id is not None:
        rec["pair_id"] = pair_id
    if pair_role is not None:
        rec["pair_role"] = pair_role
    return rec


class TestBuildHfPreview10k(unittest.TestCase):
    def test_filters_non_apache2_massive_prc_and_preserves_pairs_deterministically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            corpus_path = tmp_dir / "corpus.jsonl"
            rows: List[Dict[str, Any]] = []

            # Clean Apache-2.0 EN + AR rows (mix of singletons and pairs)
            for i in range(12):
                rows.append(_make_record(f"en-choice-{i}", lang="en", primitive="choice"))
                rows.append(_make_record(f"ar-choice-{i}", lang="ar", primitive="choice", source_family="gcc_nca_ecc_triage"))
            for i in range(4):
                rows.append(
                    _make_record(
                        f"en-pair-{i}-a",
                        lang="en",
                        primitive="noul",
                        source_family="coherence_complement_pairs",
                        pair_id=f"p-en-{i}",
                        pair_role="primary",
                    )
                )
                rows.append(
                    _make_record(
                        f"en-pair-{i}-b",
                        lang="en",
                        primitive="noul",
                        source_family="coherence_complement_pairs",
                        pair_id=f"p-en-{i}",
                        pair_role="complement",
                        context_text=f"Sovereign review record en-pair-{i}-a analyzing local cluster policy compliance and routing guarantees.",
                        instructions="Should automated execution be blocked without compliance sign-off?",
                    )
                )
                rows.append(
                    _make_record(
                        f"ar-pair-{i}-a",
                        lang="ar",
                        primitive="noul",
                        source_family="coherence_complement_pairs",
                        pair_id=f"p-ar-{i}",
                        pair_role="primary",
                    )
                )
                rows.append(
                    _make_record(
                        f"ar-pair-{i}-b",
                        lang="ar",
                        primitive="noul",
                        source_family="coherence_complement_pairs",
                        pair_id=f"p-ar-{i}",
                        pair_role="complement",
                        context_text=f"سجل مراجعة سيادي رقم ar-pair-{i}-a لتحليل ضوابط الامتثال وحماية البيانات محلياً.",
                        instructions="هل يجب حظر التنفيذ الآلي بدون موافقة الامتثال؟",
                    )
                )

            # Orphan pair whose sibling is MIT -> entire pair_id must be excluded cleanly
            rows.append(
                _make_record(
                    "orphan-primary",
                    lang="en",
                    primitive="noul",
                    source_family="coherence_complement_pairs",
                    pair_id="p-orphan",
                    pair_role="primary",
                )
            )
            rows.append(
                _make_record(
                    "orphan-complement-mit",
                    lang="en",
                    primitive="noul",
                    source_family="coherence_complement_pairs",
                    source_license="MIT",
                    pair_id="p-orphan",
                    pair_role="complement",
                    instructions="Negated instruction for orphan.",
                )
            )

            # Disallowed rows that MUST be excluded
            rows.append(_make_record("bad-mit", source_license="MIT"))
            rows.append(_make_record("bad-ccby", source_license="CC-BY-4.0"))
            rows.append(_make_record("bad-cc0", source_license="CC0-1.0"))
            rows.append(_make_record("bad-massive", source_family="oss_massive_bilingual_intent", source_license="Apache-2.0"))
            rows.append(_make_record("bad-massive-k9", source_family="oss_massive_bilingual_k9_30", source_license="Apache-2.0"))
            rows.append(_make_record("bad-teacher-lic", teacher_license="CC-BY-4.0"))
            bad_prc = _make_record("bad-prc-repo")
            bad_prc["source_repo"] = "".join(["Qw", "en", "/", "Qw", "en", "2.5-7B"])
            rows.append(bad_prc)
            rows.append(
                _make_record(
                    "bad-host-path",
                    context_text="Inspect artifact at " + "/ho" + "me/alice/secret/model.gguf immediately.",
                )
            )

            corpus_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

            out1 = tmp_dir / "out1" / "preview.jsonl"
            man1 = tmp_dir / "out1" / "manifest.json"
            out2 = tmp_dir / "out2" / "preview.jsonl"
            man2 = tmp_dir / "out2" / "manifest.json"

            m1 = builder.build_hf_preview_10k(
                input_path=corpus_path,
                out_path=out1,
                manifest_path=man1,
                count=20,
                seed=77,
                skip_firewall_audit=True,
            )
            m2 = builder.build_hf_preview_10k(
                input_path=corpus_path,
                out_path=out2,
                manifest_path=man2,
                count=20,
                seed=77,
                skip_firewall_audit=True,
            )

            self.assertEqual(m1["totalRecords"], 20)
            self.assertEqual(m1["countsByLanguage"], {"ar": 10, "en": 10})
            self.assertEqual(m1["countsBySourceLicense"], {"Apache-2.0": 20})
            self.assertTrue(m1["pureApache2Only"])
            self.assertEqual(m1["massiveRecordCount"], 0)
            self.assertEqual(m1["outputSha256"], m2["outputSha256"])

            # Verify sidecars and absence of disallowed IDs
            out_bytes = out1.read_bytes()
            actual_sha = hashlib.sha256(out_bytes).hexdigest()
            self.assertEqual(Path(f"{out1}.sha256").read_text(encoding="utf-8").strip(), f"{actual_sha}  preview.jsonl")
            man_sha = hashlib.sha256(man1.read_bytes()).hexdigest()
            self.assertEqual(Path(f"{man1}.sha256").read_text(encoding="utf-8").strip(), f"{man_sha}  manifest.json")

            exported = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines() if line.strip()]
            exported_ids = {r["id"] for r in exported}
            for forbidden in ("bad-mit", "bad-ccby", "bad-cc0", "bad-massive", "bad-massive-k9", "bad-teacher-lic", "bad-prc-repo", "bad-host-path", "orphan-primary", "orphan-complement-mit"):
                self.assertNotIn(forbidden, exported_ids)

            # Every exported pair_id must appear with both primary and complement
            pair_groups: Dict[str, List[Dict[str, Any]]] = {}
            for r in exported:
                if "pair_id" in r:
                    pair_groups.setdefault(r["pair_id"], []).append(r)
            for pid, grp in pair_groups.items():
                self.assertEqual(len(grp), 2, f"Broken pair_id {pid}: {grp}")
                self.assertEqual(grp[0]["pair_role"], "primary")


if __name__ == "__main__":
    unittest.main()
