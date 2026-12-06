#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Clean Apache-2.0 10K Hugging Face Dataset Preview Exporter (Wave 5D-5).

Filters a J-DecisionBank JSONL corpus strictly down to pure `Apache-2.0` non-MASSIVE
rows (0 MIT, 0 CC-BY-4.0, 0 CC0-1.0, 0 MASSIVE, 0 PRC/cloud markers), preserves
atomic `pair_id` contrast/complement/permuted pairs, performs deterministic bilingual
stratified sampling (`5,000 EN` + `5,000 AR` by default), runs blind 3-layer firewall
verification across sealed + external eval suites without logging eval text, and writes
SHA-256 sidecars + repo-relative manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import decisionbank_firewall as fw  # noqa: E402
import schema_validator as sv  # noqa: E402

DEFAULT_INPUT_PATH = REPO_ROOT / ".j-decision" / "datasets" / "j-decisionbank-150k-v5.jsonl"
DEFAULT_OUT_PATH = (
    REPO_ROOT
    / ".j-decision"
    / "hf-release-bundle"
    / "dataset-preview"
    / "j-decisionbank-preview-10k-apache2.jsonl"
)
DEFAULT_MANIFEST_PATH = (
    REPO_ROOT
    / ".j-decision"
    / "hf-release-bundle"
    / "dataset-preview"
    / "manifest.json"
)
DEFAULT_SEALED_DIR = REPO_ROOT / "benchmarks" / "j-decision-bench-ar-en" / "dataset"
DEFAULT_MARKET_DIR = REPO_ROOT / ".j-decision" / "market-eval-data"
DEFAULT_J_AGENT_AB = REPO_ROOT / "benchmarks" / "market-eval" / "j-agent-ab" / "cases.jsonl"
DEFAULT_COPILOT_AB = REPO_ROOT / "benchmarks" / "market-eval" / "copilot-ab" / "cases.jsonl"


def _repo_rel(p: Path) -> str:
    resolved = p.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.name


def _write_sha256_sidecar(target: Path) -> str:
    digest = fw.sha256_file(target)
    sidecar = Path(f"{target}.sha256")
    sidecar.write_text(f"{digest}  {target.name}\n", encoding="utf-8")
    return digest


def _has_massive_marker(record: Dict[str, Any]) -> bool:
    for key in ("source_family", "source_repo", "source_dataset", "slice", "family", "subtask"):
        val = record.get(key)
        if isinstance(val, str) and "massive" in val.lower():
            return True
    return False


def is_strict_apache2_eligible(record: Dict[str, Any], line_num: int) -> bool:
    """Return True iff record is strictly Apache-2.0, non-MASSIVE, schema-valid, and Gate-J clean."""
    if not isinstance(record, dict):
        return False
    if record.get("source_license") != "Apache-2.0":
        return False
    if record.get("provenance_license") != "Apache-2.0":
        return False
    teacher_lic = record.get("teacher_license")
    if teacher_lic is not None and teacher_lic != "Apache-2.0":
        return False
    cot_teacher_lic = record.get("cot_teacher_license")
    if cot_teacher_lic is not None and cot_teacher_lic != "Apache-2.0":
        return False
    if _has_massive_marker(record):
        return False
    if fw.audit_source_provenance(record):
        return False
    if sv.validate_training_record(record, line_num):
        return False
    return True


def _sample_language_units(
    units_by_stratum: Dict[Tuple[str, str], List[List[Dict[str, Any]]]],
    target_rows: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    """Deterministically select `target_rows` rows across `(primitive, source_family)` strata."""
    if target_rows <= 0 or not units_by_stratum:
        return []

    strata_rows: Dict[Tuple[str, str], int] = {}
    shuffled_strata: Dict[Tuple[str, str], List[List[Dict[str, Any]]]] = {}
    total_avail = 0
    for key in sorted(units_by_stratum.keys()):
        unit_list = list(units_by_stratum[key])
        rng.shuffle(unit_list)
        shuffled_strata[key] = unit_list
        n_rows = sum(len(u) for u in unit_list)
        strata_rows[key] = n_rows
        total_avail += n_rows

    if total_avail <= target_rows:
        out: List[Dict[str, Any]] = []
        for key in sorted(shuffled_strata.keys()):
            for u in shuffled_strata[key]:
                out.extend(u)
        return out

    # Proportional stratum quotas
    quotas: Dict[Tuple[str, str], int] = {}
    remainders: List[Tuple[float, Tuple[str, str]]] = []
    assigned = 0
    for key in sorted(strata_rows.keys()):
        exact = (target_rows * strata_rows[key]) / total_avail
        q = int(exact)
        quotas[key] = q
        assigned += q
        remainders.append((exact - q, key))
    remainders.sort(key=lambda item: (-item[0], item[1]))
    for _, key in remainders[: max(0, target_rows - assigned)]:
        quotas[key] += 1

    selected: List[Dict[str, Any]] = []
    leftovers: List[List[Dict[str, Any]]] = []
    for key in sorted(shuffled_strata.keys()):
        quota = quotas[key]
        picked_for_stratum = 0
        for u in shuffled_strata[key]:
            if picked_for_stratum + len(u) <= quota and len(selected) + len(u) <= target_rows:
                selected.extend(u)
                picked_for_stratum += len(u)
            else:
                leftovers.append(u)

    if len(selected) < target_rows:
        rng.shuffle(leftovers)
        for u in leftovers:
            if len(selected) >= target_rows:
                break
            if len(selected) + len(u) <= target_rows:
                selected.extend(u)

    return selected


def build_hf_preview_10k(
    *,
    input_path: Path,
    out_path: Path,
    manifest_path: Path,
    count: int = 10000,
    seed: int = 20261201,
    eval_sealed_dir: Path = DEFAULT_SEALED_DIR,
    eval_market_dir: Path = DEFAULT_MARKET_DIR,
    j_agent_ab_path: Path = DEFAULT_J_AGENT_AB,
    copilot_ab_path: Path = DEFAULT_COPILOT_AB,
    skip_firewall_audit: bool = False,
) -> Dict[str, Any]:
    if count <= 0:
        raise ValueError(f"--count must be > 0 (got {count}).")
    if not input_path.exists():
        raise FileNotFoundError(f"Input corpus not found: {_repo_rel(input_path)}")

    eligible_rows: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_non_sibling_norm: Set[str] = set()
    seen_prompt_norm: Set[str] = set()
    total_scanned = 0
    filtered_out = 0

    with input_path.open("r", encoding="utf-8") as fh:
        for line_num, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            total_scanned += 1
            rec = json.loads(stripped)
            if not is_strict_apache2_eligible(rec, line_num):
                filtered_out += 1
                continue
            rec_id = str(rec["id"]).strip()
            if rec_id in seen_ids:
                filtered_out += 1
                continue

            prompt_key_text = str(rec.get("prompt") or fw.extract_record_dedup_text(rec))
            prompt_norm_h = hashlib.sha256(sv.normalize_for_leak_check(prompt_key_text).encode("utf-8")).hexdigest()
            if prompt_norm_h in seen_prompt_norm:
                filtered_out += 1
                continue

            is_sibling = rec.get("pair_role") in ("complement", "permuted", "contrast") or rec.get("radix_stage") == "pass2_leaf"
            dedup_norm_h = hashlib.sha256(
                sv.normalize_for_leak_check(fw.extract_record_dedup_text(rec)).encode("utf-8")
            ).hexdigest()
            if not is_sibling and dedup_norm_h in seen_non_sibling_norm:
                filtered_out += 1
                continue

            seen_ids.add(rec_id)
            seen_prompt_norm.add(prompt_norm_h)
            if not is_sibling:
                seen_non_sibling_norm.add(dedup_norm_h)
            eligible_rows.append(rec)

    # Group pairs atomically so paired contrast/complement/permuted items stay together
    pair_buckets: Dict[str, List[Dict[str, Any]]] = {}
    singleton_rows: List[Dict[str, Any]] = []
    for rec in eligible_rows:
        pid = rec.get("pair_id")
        if isinstance(pid, str) and pid.strip():
            pair_buckets.setdefault(pid.strip(), []).append(rec)
        else:
            singleton_rows.append(rec)

    units_by_lang: Dict[str, Dict[Tuple[str, str], List[List[Dict[str, Any]]]]] = {"en": {}, "ar": {}}

    for pid in sorted(pair_buckets.keys()):
        group = pair_buckets[pid]
        langs = {str(r["language"]) for r in group}
        if len(group) == 2 and len(langs) == 1:
            lang = next(iter(langs))
            # Prefer non-sibling row first so firewall inter-train sees primary before sibling
            ordered = sorted(
                group,
                key=lambda r: (1 if r.get("pair_role") in ("complement", "permuted", "contrast") else 0, str(r["id"])),
            )
            stratum = (str(ordered[0]["primitive"]), str(ordered[0].get("source_family", "unknown")))
            units_by_lang[lang].setdefault(stratum, []).append(ordered)
        else:
            # Drop incomplete pair_id groups so every exported pair_id remains intact with both siblings
            filtered_out += len(group)
            continue

    for r in singleton_rows:
        if r.get("pair_role") in ("complement", "permuted", "contrast"):
            continue
        lang = str(r["language"])
        stratum = (str(r["primitive"]), str(r.get("source_family", "unknown")))
        units_by_lang[lang].setdefault(stratum, []).append([r])

    avail_en = sum(len(u) for s in units_by_lang["en"].values() for u in s)
    avail_ar = sum(len(u) for s in units_by_lang["ar"].values() for u in s)
    if avail_en + avail_ar < count:
        raise ValueError(
            f"Insufficient pure Apache-2.0 non-MASSIVE rows ({avail_en + avail_ar}) for requested --count {count}."
        )

    en_target = min(avail_en, count // 2)
    ar_target = min(avail_ar, count - en_target)
    if en_target + ar_target < count:
        en_target = min(avail_en, count - ar_target)

    rng = random.Random(seed)
    selected_en = _sample_language_units(units_by_lang["en"], en_target, rng)
    selected_ar = _sample_language_units(units_by_lang["ar"], ar_target, rng)
    selected = selected_en + selected_ar
    rng.shuffle(selected)

    # Ensure primary appears before sibling for every pair_id so firewall dedup_inter_train passes cleanly
    pair_order: Dict[str, int] = {}
    reordered: List[Dict[str, Any]] = []
    seen_pid_in_out: Set[str] = set()
    by_pid_selected: Dict[str, List[Dict[str, Any]]] = {}
    for rec in selected:
        pid = rec.get("pair_id")
        if isinstance(pid, str) and pid.strip():
            by_pid_selected.setdefault(pid.strip(), []).append(rec)
    for rec in selected:
        pid = rec.get("pair_id")
        if isinstance(pid, str) and pid.strip():
            p = pid.strip()
            if p in seen_pid_in_out:
                continue
            seen_pid_in_out.add(p)
            grp = sorted(
                by_pid_selected[p],
                key=lambda r: (1 if r.get("pair_role") in ("complement", "permuted", "contrast") else 0, str(r["id"])),
            )
            reordered.extend(grp)
        else:
            reordered.append(rec)
    selected = reordered

    if len(selected) != count:
        raise RuntimeError(f"Expected exactly {count} sampled rows, got {len(selected)}.")

    # Run blind 3-layer firewall audit before writing artifacts
    firewall_audit: Dict[str, Any] = {"skipped": True}
    if not skip_firewall_audit:
        eval_dirs: List[Tuple[str, Path]] = []
        if eval_sealed_dir.exists():
            eval_dirs.append(("j_decision_bench_ar_en_sealed", eval_sealed_dir))
        for label, sub in (
            ("decisionpivot_core", eval_market_dir / "decisionpivot-core"),
            ("jeval_en", eval_market_dir / "jeval"),
        ):
            for split_file in ("dev_cal.jsonl", "eval_test.jsonl"):
                sf = sub / split_file
                if sf.exists():
                    eval_dirs.append((label, sf))
        for label, p in (("j_agent_ab", j_agent_ab_path), ("copilot_ab", copilot_ab_path)):
            if p.exists():
                eval_dirs.append((label, p))
        holdout_lockfile_path: Optional[Path] = None
        if eval_sealed_dir == DEFAULT_SEALED_DIR:
            w10_root = REPO_ROOT / "benchmarks" / "wave10-holdouts"
            if w10_root.exists():
                for w_lbl, w_sub in (
                    ("w10_b2_extended_cal", w10_root / "w10-b2-extended-cal"),
                    ("w10_b3_proof_a_v2", w10_root / "w10-b3-proof-a-v2" / "cases.jsonl"),
                    ("w10_b4_proof_c_v2", w10_root / "w10-b4-proof-c-v2" / "cases.jsonl"),
                    ("w10_s3_saudi_statutory", w10_root / "w10-s3-saudi-statutory"),
                ):
                    if w_sub.exists():
                        eval_dirs.append((w_lbl, w_sub))
                hl = w10_root / "HOLDOUT-LOCKFILE.sha256"
                if hl.exists():
                    holdout_lockfile_path = hl
        lockfile_path = eval_sealed_dir.parent / "LOCKFILE.sha256"
        _, firewall_audit = fw.run_dedup_firewall(
            selected,
            eval_dirs=eval_dirs,
            lockfile_path=lockfile_path if lockfile_path.exists() else None,
            holdout_lockfile_path=holdout_lockfile_path,
            dedup_inter_train=True,
            mode="audit",
        )
        if not firewall_audit.get("ok", False):
            raise RuntimeError(f"Firewall audit failed on preview rows: {json.dumps(firewall_audit)}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as out_fh:
        for rec in selected:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    out_sha256 = _write_sha256_sidecar(out_path)

    lang_counts = Counter(str(r["language"]) for r in selected)
    prim_counts = Counter(str(r["primitive"]) for r in selected)
    lic_counts = Counter(str(r["source_license"]) for r in selected)
    sf_counts = Counter(str(r.get("source_family", "unknown")) for r in selected)
    massive_count = sum(1 for r in selected if _has_massive_marker(r))

    manifest = {
        "schemaVersion": 1,
        "datasetName": "J-DecisionBank-AR-EN-Preview-10K",
        "license": "Apache-2.0",
        "pureApache2Only": lic_counts == {"Apache-2.0": len(selected)},
        "massiveRecordCount": massive_count,
        "seed": seed,
        "totalRecords": len(selected),
        "uniqueIds": len({str(r["id"]) for r in selected}),
        "sourceCorpusRelPath": _repo_rel(input_path),
        "sourceCorpusRecordsScanned": total_scanned,
        "sourceCorpusFilteredOut": filtered_out,
        "outputRelPath": _repo_rel(out_path),
        "outputSha256": out_sha256,
        "countsByLanguage": dict(sorted(lang_counts.items())),
        "countsByPrimitive": dict(sorted(prim_counts.items())),
        "countsBySourceLicense": dict(sorted(lic_counts.items())),
        "countsBySourceFamily": dict(sorted(sf_counts.items())),
        "firewallAuditSummary": {
            "ok": firewall_audit.get("ok", not skip_firewall_audit),
            "skipped": bool(skip_firewall_audit),
            "lockfileUnchanged": firewall_audit.get("lockfileUnchanged", True),
            "dropCounts": firewall_audit.get("dropCounts", {}),
        },
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    _write_sha256_sidecar(manifest_path)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build clean pure Apache-2.0 10K HF dataset preview.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--count", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--eval-sealed-dir", type=Path, default=DEFAULT_SEALED_DIR)
    parser.add_argument("--eval-market-dir", type=Path, default=DEFAULT_MARKET_DIR)
    parser.add_argument("--skip-firewall-audit", action="store_true")
    args = parser.parse_args(argv)

    manifest = build_hf_preview_10k(
        input_path=args.input,
        out_path=args.out,
        manifest_path=args.manifest,
        count=args.count,
        seed=args.seed,
        eval_sealed_dir=args.eval_sealed_dir,
        eval_market_dir=args.eval_market_dir,
        skip_firewall_audit=args.skip_firewall_audit,
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
