#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Training JSONL Schema & Zero-Overlap Leak Validator (stdlib only).

Verifies:
1. Required fields, primitive constraints (noul / choice / score), valid target
   indices/distributions, and paired coherence/permutation metadata.
2. Strict non-PRC Apache-2.0 / MIT model provenance allowlist.
3. 0% word/character 5-gram overlap and 0 duplicate prompts against sealed eval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

VALID_PRIMITIVES = {"noul", "choice", "score"}
VALID_LANGUAGES = {"en", "ar"}
VALID_PAIR_ROLES = {"primary", "complement", "permuted", "contrast"}
VALID_RADIX_STAGES = {"pass1_bucket", "pass2_leaf"}
TRUSTED_LICENSES = {"Apache-2.0", "MIT"}
TRUSTED_SOURCE_LICENSES = {
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "ISC",
    "0BSD",
    "CC0-1.0",
    "CC-BY-4.0",
    "Unlicense",
}
ALLOWED_LOCAL_TEACHER_MODELS = {"google/gemma-4-31B-it", "IFM/Jais-3-32B"}
TRUSTED_NON_PRC_FAMILY_PATTERNS = (
    re.compile(r"^ifm/jais-3", re.IGNORECASE),
    re.compile(r"^jais-?3", re.IGNORECASE),
    re.compile(r"^(?:ibm(?:-granite)?/)?granite[-_. ]?[34]\b", re.IGNORECASE),
    re.compile(r"^google/(?:gemma-4|embeddinggemma-2)", re.IGNORECASE),
    re.compile(r"^gemma-?4", re.IGNORECASE),
    re.compile(r"^(?:mistralai/)?ministral[-_ ]?3\b", re.IGNORECASE),
    re.compile(r"^(?:eurobert|mmbert|modernbert)", re.IGNORECASE),
)

ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
NON_ALNUM_SPACE_RE = re.compile(r"[^\w\s]", re.UNICODE)
WHITESPACE_RE = re.compile(r"\s+")
MACHINE_PATH_RE = re.compile(r"/(?:home|workspace)/")


def normalize_for_leak_check(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = ARABIC_DIACRITICS_RE.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("ة", "ه").replace("ى", "ي")
    s = s.lower()
    s = NON_ALNUM_SPACE_RE.sub(" ", s.replace("_", " "))
    return WHITESPACE_RE.sub(" ", s).strip()


def extract_word_five_grams(text: str) -> Set[str]:
    norm = normalize_for_leak_check(text)
    words = norm.split(" ") if norm else []
    if len(words) < 5:
        return set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def extract_char_five_grams(text: str) -> Set[str]:
    compact = normalize_for_leak_check(text).replace(" ", "")
    if not compact:
        return set()
    if len(compact) < 5:
        return {compact}
    return {compact[i : i + 5] for i in range(len(compact) - 4)}


def is_trusted_non_prc_family(family: str) -> bool:
    clean = family.strip()
    return any(pat.search(clean) for pat in TRUSTED_NON_PRC_FAMILY_PATTERNS)


def validate_training_record(
    record: Any,
    line_num: int,
    *,
    require_split_group: bool = False,
) -> List[str]:
    errors: List[str] = []
    prefix = f"line {line_num}"

    if not isinstance(record, dict):
        return [f"{prefix}: expected JSON object"]

    rec_id = record.get("id")
    if not isinstance(rec_id, str) or not rec_id.strip():
        errors.append(f"{prefix}: missing non-empty string 'id'")
        rec_id_label = prefix
    else:
        rec_id_label = rec_id.strip()

    primitive = record.get("primitive")
    if primitive not in VALID_PRIMITIVES:
        errors.append(f"{rec_id_label}: invalid primitive '{primitive}' (expected {sorted(VALID_PRIMITIVES)})")

    language = record.get("language")
    if language not in VALID_LANGUAGES:
        errors.append(f"{rec_id_label}: invalid language '{language}' (expected en|ar)")

    prompt = record.get("prompt")
    context_text = record.get("context_text", record.get("contextText"))
    instructions = record.get("instructions")
    if isinstance(prompt, str) and prompt.strip():
        pass
    elif (
        isinstance(context_text, str)
        and context_text.strip()
        and isinstance(instructions, str)
        and instructions.strip()
    ):
        pass
    else:
        errors.append(f"{rec_id_label}: requires non-empty 'prompt' or ('context_text' + 'instructions')")

    allowed_tokens = record.get("allowed_tokens")
    if (
        not isinstance(allowed_tokens, list)
        or not (2 <= len(allowed_tokens) <= 255)
        or not all(isinstance(t, str) and len(t) == 1 and t.isascii() for t in allowed_tokens)
    ):
        errors.append(f"{rec_id_label}: 'allowed_tokens' must be a list of 2..255 single-byte ASCII strings")
    elif len(set(allowed_tokens)) != len(allowed_tokens):
        errors.append(f"{rec_id_label}: 'allowed_tokens' must not contain duplicates")

    num_classes = len(allowed_tokens) if isinstance(allowed_tokens, list) else 0
    target_idx = record.get("target_index")
    target_dist = record.get("target_distribution")
    if target_idx is not None:
        if (
            isinstance(target_idx, bool)
            or not isinstance(target_idx, int)
            or not (0 <= target_idx < num_classes)
        ):
            errors.append(f"{rec_id_label}: 'target_index' {target_idx!r} out of range [0, {max(0, num_classes - 1)}]")
    elif target_dist is not None:
        if (
            not isinstance(target_dist, list)
            or len(target_dist) != num_classes
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0 for v in target_dist)
        ):
            errors.append(f"{rec_id_label}: 'target_distribution' must have length {num_classes} with probs in [0, 1]")
        elif abs(sum(float(v) for v in target_dist) - 1.0) > 1e-4:
            errors.append(f"{rec_id_label}: 'target_distribution' probabilities must sum to 1.0")
    else:
        errors.append(f"{rec_id_label}: requires 'target_index' or 'target_distribution'")

    prov_license = record.get("provenance_license")
    if prov_license is not None and prov_license not in TRUSTED_LICENSES:
        errors.append(
            f"{rec_id_label}: provenance_license '{prov_license}' must be Apache-2.0 or MIT"
        )

    model_family = record.get("model_family")
    if model_family is not None:
        if not isinstance(model_family, str) or not is_trusted_non_prc_family(model_family):
            errors.append(
                f"{rec_id_label}: model_family '{model_family}' is not in verified non-PRC Apache-2.0/MIT allowlist"
            )

    for text_field in (prompt, context_text, instructions):
        if isinstance(text_field, str) and MACHINE_PATH_RE.search(text_field):
            errors.append(f"{rec_id_label}: machine-local path leak detected in prompt text")

    pair_id = record.get("pair_id")
    pair_role = record.get("pair_role")
    contrast_pair_id = record.get("contrast_pair_id")
    if pair_id is not None and (not isinstance(pair_id, str) or not pair_id.strip()):
        errors.append(f"{rec_id_label}: optional 'pair_id' must be a non-empty string")
    if contrast_pair_id is not None and (not isinstance(contrast_pair_id, str) or not contrast_pair_id.strip()):
        errors.append(f"{rec_id_label}: optional 'contrast_pair_id' must be a non-empty string")
    if pair_role is not None and pair_role not in VALID_PAIR_ROLES:
        errors.append(f"{rec_id_label}: optional 'pair_role' must be primary|complement|permuted|contrast")
    if pair_role == "contrast":
        has_pid = isinstance(pair_id, str) and bool(pair_id.strip())
        has_cid = isinstance(contrast_pair_id, str) and bool(contrast_pair_id.strip())
        if not has_pid and not has_cid:
            errors.append(f"{rec_id_label}: 'pair_role=contrast' requires non-empty 'contrast_pair_id' or 'pair_id'")
    elif pair_role is not None and (not isinstance(pair_id, str) or not pair_id.strip()):
        errors.append(f"{rec_id_label}: 'pair_role' requires non-empty 'pair_id'")

    inv_perm = record.get("inv_perm_indices")
    if inv_perm is not None:
        if (
            not isinstance(inv_perm, list)
            or len(inv_perm) != num_classes
            or any(isinstance(v, bool) or not isinstance(v, int) for v in inv_perm)
            or sorted(inv_perm) != list(range(num_classes))
        ):
            errors.append(f"{rec_id_label}: 'inv_perm_indices' must be a valid permutation of 0..{max(0, num_classes - 1)}")

    split_group = record.get("split_group")
    if split_group is not None:
        if not isinstance(split_group, str) or not split_group.strip():
            errors.append(f"{rec_id_label}: optional 'split_group' must be a non-empty string")
    elif require_split_group:
        errors.append(f"{rec_id_label}: missing required non-empty 'split_group'")

    # Optional Wave 3.2 radixBase & offline teacher distillation fields
    radix_base = record.get("radix_base")
    if radix_base is not None:
        if isinstance(radix_base, bool) or not isinstance(radix_base, int) or not (2 <= radix_base <= 62):
            errors.append(f"{rec_id_label}: optional 'radix_base' must be an int in [2, 62]")

    radix_stage = record.get("radix_stage")
    if radix_stage is not None and radix_stage not in VALID_RADIX_STAGES:
        errors.append(f"{rec_id_label}: optional 'radix_stage' must be pass1_bucket|pass2_leaf")

    source_license = record.get("source_license")
    if source_license is not None and source_license not in TRUSTED_SOURCE_LICENSES:
        errors.append(f"{rec_id_label}: optional 'source_license' '{source_license}' is not permissive")

    teacher_id = record.get("teacher_id")
    if teacher_id is not None and (not isinstance(teacher_id, str) or teacher_id not in ALLOWED_LOCAL_TEACHER_MODELS):
        errors.append(
            f"{rec_id_label}: optional 'teacher_id' '{teacher_id}' must be in {sorted(ALLOWED_LOCAL_TEACHER_MODELS)}"
        )

    teacher_license = record.get("teacher_license")
    if teacher_license is not None and teacher_license not in TRUSTED_LICENSES:
        errors.append(f"{rec_id_label}: optional 'teacher_license' '{teacher_license}' must be Apache-2.0 or MIT")

    teacher_probs = record.get("teacher_probs")
    if teacher_probs is not None:
        if (
            not isinstance(teacher_probs, list)
            or len(teacher_probs) != num_classes
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0
                for v in teacher_probs
            )
        ):
            errors.append(
                f"{rec_id_label}: optional 'teacher_probs' must have length {num_classes} with probs in [0, 1]"
            )
        elif abs(sum(float(v) for v in teacher_probs) - 1.0) > 1e-4:
            errors.append(f"{rec_id_label}: optional 'teacher_probs' probabilities must sum to 1.0")

    teacher_logits = record.get("teacher_logits")
    if teacher_logits is not None:
        import math

        if (
            not isinstance(teacher_logits, list)
            or len(teacher_logits) != num_classes
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                for v in teacher_logits
            )
        ):
            errors.append(
                f"{rec_id_label}: optional 'teacher_logits' must have length {num_classes} with finite numbers"
            )

    cot_eligible = record.get("cot_eligible")
    if cot_eligible is not None and not isinstance(cot_eligible, bool):
        errors.append(f"{rec_id_label}: optional 'cot_eligible' must be a bool")

    cot_thought = record.get("cot_thought")
    if cot_thought is not None:
        if not isinstance(cot_thought, str) or not cot_thought.strip():
            errors.append(f"{rec_id_label}: optional 'cot_thought' must be a non-empty string")
        elif MACHINE_PATH_RE.search(cot_thought):
            errors.append(f"{rec_id_label}: machine-local path leak detected in 'cot_thought'")

    cot_toks = record.get("cot_thought_tokens")
    if cot_toks is not None:
        if isinstance(cot_toks, bool) or not isinstance(cot_toks, int) or cot_toks < 1:
            errors.append(f"{rec_id_label}: optional 'cot_thought_tokens' must be a positive integer")

    cot_teacher_id = record.get("cot_teacher_id")
    if cot_teacher_id is not None and (
        not isinstance(cot_teacher_id, str) or cot_teacher_id not in ALLOWED_LOCAL_TEACHER_MODELS
    ):
        errors.append(
            f"{rec_id_label}: optional 'cot_teacher_id' '{cot_teacher_id}' must be in {sorted(ALLOWED_LOCAL_TEACHER_MODELS)}"
        )

    cot_teacher_license = record.get("cot_teacher_license")
    if cot_teacher_license is not None and cot_teacher_license not in TRUSTED_LICENSES:
        errors.append(
            f"{rec_id_label}: optional 'cot_teacher_license' '{cot_teacher_license}' must be Apache-2.0 or MIT"
        )

    return errors


def extract_prompt_text(record: Dict[str, Any]) -> str:
    prompt = record.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    ctx = str(record.get("context_text", record.get("contextText", "")))
    inst = str(record.get("instructions", ""))
    return f"{ctx}\n{inst}".strip()


def load_jsonl_records(path: Path) -> List[Tuple[int, Dict[str, Any]]]:
    rows: List[Tuple[int, Dict[str, Any]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{idx}: expected JSON object")
            rows.append((idx, obj))
    return rows


def collect_eval_texts(eval_path: Path) -> List[str]:
    files = sorted(eval_path.rglob("*.jsonl")) if eval_path.is_dir() else [eval_path]
    texts: List[str] = []
    for f in files:
        for _, obj in load_jsonl_records(f):
            texts.append(extract_prompt_text(obj))
    return texts


def check_train_eval_leakage(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    char_threshold: float = 0.65,
) -> List[str]:
    eval_list = list(eval_texts)
    eval_word_map: Dict[str, List[int]] = {}
    eval_cgram_map: Dict[str, List[int]] = {}
    eval_cgram_len: List[int] = [0] * len(eval_list)
    eval_hashes: Dict[str, List[int]] = {}

    for e_idx, e_text in enumerate(eval_list):
        norm = normalize_for_leak_check(e_text)
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        eval_hashes.setdefault(h, []).append(e_idx)
        for wg in extract_word_five_grams(e_text):
            eval_word_map.setdefault(wg, []).append(e_idx)
        compact_len = len(norm.replace(" ", ""))
        if compact_len >= 8:
            e_cgrams = extract_char_five_grams(e_text)
            if e_cgrams:
                eval_cgram_len[e_idx] = len(e_cgrams)
                for cg in e_cgrams:
                    eval_cgram_map.setdefault(cg, []).append(e_idx)

    errors: List[str] = []
    for t_idx, t_text in enumerate(train_texts):
        t_norm = normalize_for_leak_check(t_text)
        t_hash = hashlib.sha256(t_norm.encode("utf-8")).hexdigest()
        if t_hash in eval_hashes:
            errors.append(f"Exact normalized prompt leak: train[{t_idx}] matches eval{eval_hashes[t_hash]}")
            continue

        matched_word_evals: Set[int] = set()
        for wg in extract_word_five_grams(t_text):
            for e_idx in eval_word_map.get(wg, ()):
                matched_word_evals.add(e_idx)
        if matched_word_evals:
            errors.append(
                f"Word 5-gram leak: train[{t_idx}] overlaps eval indices {sorted(matched_word_evals)}"
            )
            continue

        t_compact_len = len(t_norm.replace(" ", ""))
        t_cgrams = extract_char_five_grams(t_text)
        if t_compact_len >= 8 and t_cgrams:
            if char_threshold <= 0.0:
                first_valid = next((i for i, l in enumerate(eval_cgram_len) if l > 0), None)
                if first_valid is not None:
                    errors.append(f"Char 5-gram leak (0.00): train[{t_idx}] overlaps eval[{first_valid}]")
                continue
            hits: Dict[int, int] = {}
            for cg in t_cgrams:
                for e_idx in eval_cgram_map.get(cg, ()):
                    hits[e_idx] = hits.get(e_idx, 0) + 1
            t_len = len(t_cgrams)
            for e_idx in sorted(hits.keys()):
                overlap = hits[e_idx]
                containment = overlap / min(t_len, eval_cgram_len[e_idx])
                if containment >= char_threshold:
                    errors.append(
                        f"Char 5-gram leak ({containment:.2f}): train[{t_idx}] overlaps eval[{e_idx}]"
                    )
                    break
    return errors


def _extract_retrieval_topic_key(record: Dict[str, Any]) -> Optional[str]:
    topic_id = record.get("topic_id")
    if isinstance(topic_id, str) and topic_id.strip():
        return topic_id.strip()
    split_group = record.get("split_group")
    if isinstance(split_group, str) and split_group.strip():
        return split_group.strip()
    ctx = str(record.get("context_text", record.get("contextText", "")))
    for line in ctx.splitlines():
        clean = line.strip()
        if any(
            prefix in clean
            for prefix in (
                "[Query]",
                "Question:",
                "Audit Inquiry:",
                "Search Prompt:",
                "[الاستعلام]",
                "السؤال:",
                "استفسار التدقيق:",
                "نص البحث:",
            )
        ):
            for sep in ("]", ":"):
                if sep in clean:
                    return clean.split(sep, 1)[1].strip()
    return ctx.strip() or None


def validate_training_corpus(
    train_path: Path,
    eval_path: Optional[Path] = None,
    char_threshold: float = 0.65,
    *,
    require_split_group: bool = False,
    min_retrieval_topics: int = 0,
) -> Tuple[bool, Dict[str, Any], List[str]]:
    errors: List[str] = []
    rows = load_jsonl_records(train_path)
    if not rows:
        return False, {"records": 0}, [f"{train_path}: training corpus is empty"]

    seen_ids: Set[str] = set()
    split_groups: Set[str] = set()
    contrast_groups: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}
    retrieval_topics_en: Set[str] = set()
    retrieval_topics_ar: Set[str] = set()
    train_texts: List[str] = []
    for line_num, rec in rows:
        rec_errors = validate_training_record(rec, line_num, require_split_group=require_split_group)
        errors.extend(rec_errors)
        rec_id = str(rec.get("id", "")).strip()
        if rec_id:
            if rec_id in seen_ids:
                errors.append(f"line {line_num}: duplicate record id '{rec_id}'")
            seen_ids.add(rec_id)
        sg = rec.get("split_group")
        if isinstance(sg, str) and sg.strip():
            split_groups.add(sg.strip())
        cid_raw = rec.get("contrast_pair_id")
        pid_raw = rec.get("pair_id")
        contrast_key: Optional[str] = None
        if isinstance(cid_raw, str) and cid_raw.strip():
            contrast_key = cid_raw.strip()
        elif rec.get("pair_role") == "contrast" and isinstance(pid_raw, str) and pid_raw.strip():
            contrast_key = pid_raw.strip()
        if contrast_key is not None:
            contrast_groups.setdefault(contrast_key, []).append((line_num, rec))
        if rec.get("slice") == "retrieval_evidence_grade":
            topic_key = _extract_retrieval_topic_key(rec)
            if topic_key:
                lang = rec.get("language")
                if lang == "en":
                    retrieval_topics_en.add(topic_key)
                elif lang == "ar":
                    retrieval_topics_ar.add(topic_key)
        train_texts.append(extract_prompt_text(rec))

    for contrast_key, grp in contrast_groups.items():
        if len(grp) != 2:
            errors.append(
                f"contrast group '{contrast_key}': expected 2 records, found {len(grp)} (lines {[ln for ln, _ in grp]})"
            )
            continue
        (_, r0), (_, r1) = grp
        sig0 = (r0.get("primitive"), r0.get("language"), len(r0.get("options") or []))
        sig1 = (r1.get("primitive"), r1.get("language"), len(r1.get("options") or []))
        if sig0 != sig1:
            errors.append(
                f"contrast group '{contrast_key}': mismatched (primitive, language, card) across pair: {sig0} vs {sig1}"
            )

    if min_retrieval_topics > 0:
        if len(retrieval_topics_en) < min_retrieval_topics:
            errors.append(
                f"Slice 3 EN retrieval topics ({len(retrieval_topics_en)}) < minimum required ({min_retrieval_topics})"
            )
        if len(retrieval_topics_ar) < min_retrieval_topics:
            errors.append(
                f"Slice 3 AR retrieval topics ({len(retrieval_topics_ar)}) < minimum required ({min_retrieval_topics})"
            )

    if eval_path is not None and eval_path.exists():
        eval_texts = collect_eval_texts(eval_path)
        errors.extend(check_train_eval_leakage(train_texts, eval_texts, char_threshold=char_threshold))

    summary = {
        "records": len(rows),
        "uniqueIds": len(seen_ids),
        "splitGroupCount": len(split_groups),
        "contrastPairCount": len(contrast_groups),
        "retrievalTopicsEn": len(retrieval_topics_en),
        "retrievalTopicsAr": len(retrieval_topics_ar),
        "evalChecked": bool(eval_path is not None and eval_path.exists()),
    }
    return len(errors) == 0, summary, errors


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate J-Decision RLCD training JSONL and eval leak isolation.")
    parser.add_argument("--train", type=Path, required=True, help="Path to training JSONL corpus")
    parser.add_argument("--eval", type=Path, default=None, help="Optional eval JSONL file or directory")
    parser.add_argument("--char-threshold", type=float, default=0.65, help="Char 5-gram containment threshold")
    parser.add_argument(
        "--require-split-group",
        action="store_true",
        help="Require non-empty 'split_group' on every training record",
    )
    parser.add_argument(
        "--min-retrieval-topics",
        type=int,
        default=0,
        help="Minimum distinct Slice 3 retrieval topics required per language (EN & AR)",
    )
    args = parser.parse_args(argv)

    ok, summary, errors = validate_training_corpus(
        args.train,
        eval_path=args.eval,
        char_threshold=args.char_threshold,
        require_split_group=args.require_split_group,
        min_retrieval_topics=args.min_retrieval_topics,
    )
    if not ok:
        print("Training schema validation FAILED:", file=sys.stderr)
        for err in errors[:50]:
            print(f"  - {err}", file=sys.stderr)
        if len(errors) > 50:
            print(f"  ... ({len(errors) - 50} more errors)", file=sys.stderr)
        return 1

    print(json.dumps({"ok": True, "summary": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
