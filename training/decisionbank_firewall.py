#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Wave 3.2 3-Layer Contamination & License Firewall (Pure Stdlib Python).

Layers enforced fail-closed:
  1. License & Provenance Gate (Gate J + Non-PRC + Zero Cloud-API Distillation + Brand/PDPL/ZATCA hygiene)
  2. Source-Family Disjointness (strictly disjoint from DecisionPivot Core & JEVal EN subtasks)
  3. Multi-Stage Blind Deduplication (exact raw SHA-256, normalized SHA-256, word 5-gram,
     char 5-gram containment >= 0.65, and 128D cosine >= 0.85 against sealed eval & inter-train)

Blind Audit Guarantee:
  Reads sealed eval files read-only in memory without modifying or logging any eval text snippets,
  and verifies LOCKFILE.sha256 before and after auditing.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import re
import socket
import sys
import unicodedata
import urllib.parse
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import schema_validator as sv  # noqa: E402

try:
    import numpy as _np  # type: ignore
except Exception:
    _np = None

# ---------------------------------------------------------------------------
# Layer 1: License, PRC-Origin, Cloud-API Distillation & Statutory Constants
# ---------------------------------------------------------------------------

ALLOWED_DATASET_LICENSES: Set[str] = {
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

FORBIDDEN_LICENSE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"CC[-_ ]?BY[-_ ]?SA", re.IGNORECASE),
    re.compile(r"CC[-_ ]?BY[-_ ]?NC", re.IGNORECASE),
    re.compile(r"CC[-_ ]?BY[-_ ]?ND", re.IGNORECASE),
    re.compile(r"GPL", re.IGNORECASE),
    re.compile(r"SSPL", re.IGNORECASE),
    re.compile(r"EUPL", re.IGNORECASE),
    re.compile(r"BUSL", re.IGNORECASE),
    re.compile(r"\bMPL\b", re.IGNORECASE),
    re.compile(r"\bEPL\b", re.IGNORECASE),
    re.compile(r"CDDL", re.IGNORECASE),
    re.compile(r"GFDL", re.IGNORECASE),
    re.compile(r"\bOSL\b", re.IGNORECASE),
    re.compile(r"CPAL", re.IGNORECASE),
    re.compile(r"MS-RL", re.IGNORECASE),
    re.compile(r"Commons[-\s]?Clause", re.IGNORECASE),
    re.compile(r"Server-Side", re.IGNORECASE),
    re.compile(r"Gemma[-_ ]?Terms", re.IGNORECASE),
    re.compile(r"\bMRL\b", re.IGNORECASE),
    re.compile(r"\bMNPL\b", re.IGNORECASE),
    re.compile(r"LFM[-_ ]?Open", re.IGNORECASE),
    re.compile(r"non[-_ ]?commercial", re.IGNORECASE),
    re.compile(r"proprietary", re.IGNORECASE),
)

FORBIDDEN_PRC_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bqwen[0-9._-]*", re.IGNORECASE),
    re.compile(r"\bdeepseek[-_.\w]*", re.IGNORECASE),
    re.compile(r"\bbaai\b", re.IGNORECASE),
    re.compile(r"\bbge-(?:m3|large|base|small|reranker)\b", re.IGNORECASE),
    re.compile(r"\bthudm\b", re.IGNORECASE),
    re.compile(r"\bzhipu(?:ai)?\b", re.IGNORECASE),
    re.compile(r"\b(?:chat)?glm[-_.]?[2345]?\w*", re.IGNORECASE),
    re.compile(r"\b01-ai\b", re.IGNORECASE),
    re.compile(r"\byi-(?:1\.5|6b|9b|34b|large|coder|vl)\b", re.IGNORECASE),
    re.compile(r"\bbaichuan", re.IGNORECASE),
    re.compile(r"\bintern(?:lm|vl)[0-9._-]*", re.IGNORECASE),
    re.compile(r"\bminicpm", re.IGNORECASE),
    re.compile(r"\b(?:moonshot|kimi[-_](?:k[0-9]|vl|dev))\b", re.IGNORECASE),
    re.compile(r"\bminimax(?:[-_](?:text|m\d|abacus|01))?\b", re.IGNORECASE),
    re.compile(r"\bhunyuan\b", re.IGNORECASE),
    re.compile(r"\bdoubao\b", re.IGNORECASE),
    re.compile(r"\bernie[-_.]?\d", re.IGNORECASE),
    re.compile(r"\bbytedance\b", re.IGNORECASE),
    re.compile(r"\balibaba\b", re.IGNORECASE),
    re.compile(r"\baliyun\b", re.IGNORECASE),
    re.compile(r"\btencent\b", re.IGNORECASE),
    re.compile(r"\bbaidu\b", re.IGNORECASE),
    re.compile(r"\bhuawei\b", re.IGNORECASE),
    re.compile(r"\bsensetime\b", re.IGNORECASE),
    re.compile(r"\bstepfun\b", re.IGNORECASE),
    re.compile(r"\bmodelscope\b", re.IGNORECASE),
    re.compile(r"modelscope\.cn", re.IGNORECASE),
    re.compile(r"gitee\.com", re.IGNORECASE),
    re.compile(r"\bopenjev\b", re.IGNORECASE),
    re.compile(r"\bsii-decision\b", re.IGNORECASE),
    re.compile(r"\bcloudflare[-_ ]?clef\b|\bclef-flash\b", re.IGNORECASE),
    re.compile(r"\btogether[-_ ]?tev\b", re.IGNORECASE),
    re.compile(r"\bperplexity[-_ ]?decider\b", re.IGNORECASE),
    re.compile(r"\bmdeberta[-_]?v3\b", re.IGNORECASE),
    re.compile(r"\bk2-think\b", re.IGNORECASE),
    re.compile(r"\bc-?eval\b|\bcmmlu\b|\bcmexam\b|\bdisc-law\b", re.IGNORECASE),
)

FORBIDDEN_CLOUD_API_DISTILLATION_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\bopenai\b", re.IGNORECASE),
    re.compile(r"\bgpt[-_.]?(?:3\.5|4|4o|4\.1|4\.5|5|o1|o3|o4)\b", re.IGNORECASE),
    re.compile(r"\bchatgpt\b", re.IGNORECASE),
    re.compile(r"\banthropic\b", re.IGNORECASE),
    re.compile(r"\bclaude[-_.]?(?:2|3|3\.5|3\.7|4|haiku|sonnet|opus)?\b", re.IGNORECASE),
    re.compile(r"\bgemini[-_.]?(?:1|1\.5|2|2\.5|3|pro|flash|ultra)\b", re.IGNORECASE),
    re.compile(r"\bvertex[-_ ]?ai\b|\bgoogle[-_ ]?ai[-_ ]?studio\b", re.IGNORECASE),
    re.compile(r"\bgrok[-_.]?(?:1|2|3|4)?\b|\bxai\b", re.IGNORECASE),
    re.compile(r"\bcohere\b", re.IGNORECASE),
    re.compile(r"\bsharegpt\b|\bwildchat\b|\blmsys[-_ ]?chat\b|\bultrachat\b", re.IGNORECASE),
    re.compile(r"\balpaca[-_ ]?gpt4\b|\bwizardlm\b|\borca[-_ ]?gpt4\b", re.IGNORECASE),
)

# Built programmatically so Arabic phonetic brand guardrails work without raw literals.
_AR_BRAND_PREFIXES = ("جاي", "جي", "جيه")
_AR_BRAND_SEPS = (" ", "-", "")
_AR_BRAND_STEMS = (
    "تك",
    "تيك",
    "ايجنت",
    "إيجنت",
    "أيجنت",
    "ستار",
    "تاك",
    "ديزاين",
    "ديسيجن",
    "ديسيشن",
    "ديسجن",
    "فويس",
)
FORBIDDEN_ARABIC_BRAND_VARIANTS: Tuple[str, ...] = tuple(
    f"{p}{s}{st}" for p in _AR_BRAND_PREFIXES for s in _AR_BRAND_SEPS for st in _AR_BRAND_STEMS
)

ZATCA_TIN_RE = re.compile(r"^3[0-9]{13}3$")
PDPL_ART33_MISUSE_RE = re.compile(
    r"(?:article|art\.?|المادة)\s*33.{0,80}(?:cross-border|residency|pii|masking|redaction|نقل\s*البيانات|توطين|إخفاء|حجب)|"
    r"(?:cross-border|residency|pii|masking|redaction|نقل\s*البيانات|توطين|إخفاء|حجب).{0,80}(?:article|art\.?|المادة)\s*33",
    re.IGNORECASE | re.DOTALL,
)

# ---------------------------------------------------------------------------
# Layer 2: Source-Family Disjointness (DecisionPivot + JEVal EN)
# ---------------------------------------------------------------------------

FORBIDDEN_EVAL_REPO_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"startlux-models/DecisionPivot", re.IGNORECASE),
    re.compile(r"\bDecisionPivot\b", re.IGNORECASE),
    re.compile(r"carlosxiang/JEVal", re.IGNORECASE),
    re.compile(r"\bJEVal\b", re.IGNORECASE),
    re.compile(r"AmazonScience/massive", re.IGNORECASE),
    re.compile(r"mteb/amazon_massive_intent", re.IGNORECASE),
    re.compile(r"amazon_massive", re.IGNORECASE),
    re.compile(r"NLU-Evaluation-Data", re.IGNORECASE),
)

FORBIDDEN_EVAL_FAMILIES: Set[str] = {
    # DecisionPivot Core 13 families
    "answerable_facts",
    "clause_change",
    "dep_resolve",
    "filter_match",
    "ledger_reconcile",
    "log_count_check",
    "perm_inherit",
    "policy_case",
    "record_rule",
    "sched_conflict",
    "state_goal",
    "toolcall_valid",
    "triage_order",
    # JEVal EN 34 retained subtasks & standard canonical aliases
    "ai2-arc-challenge",
    "ai2-arc-easy",
    "ai2_arc",
    "arc_challenge",
    "arc_easy",
    "aida-testc",
    "bbq",
    "clinc150",
    "clinc_oos",
    "commonsense-qa",
    "commonsense_qa",
    "decider",
    "global-opinions",
    "go-emotions",
    "go_emotions",
    "gpqa",
    "halueval-dialogue",
    "halueval-qa",
    "halueval-summarization",
    "halueval",
    "hellaswag",
    "helmet",
    "jevbench",
    "jevforge",
    "lex-glue-case-hold",
    "lex-glue-ecthr-a",
    "lex-glue-ecthr-b",
    "lex-glue-ledgar",
    "lex-glue-scotus",
    "lex-glue-unfair-tos",
    "lex_glue",
    "longbench-retrieval-en",
    "longbench-retrieval-en-e",
    "longbench-trec",
    "longbench-trec-e",
    "longbench",
    "med-qa-en",
    "medqa",
    "mmlu-pro",
    "mmlu_pro",
    "nlu-eval-68",
    "nlu-evaluation-data",
    "amazon-massive-intent",
    "amazon_massive_intent",
    "massive",
    "oss-massive-bilingual-intent",
    "oss_massive_bilingual_intent",
    "oss-massive-bilingual-k9-30",
    "oss_massive_bilingual_k9_30",
    "prism-alignment",
    "prism-alignment-score",
    "truthfulqa",
    "truthful_qa",
    "winogrande",
}

# ---------------------------------------------------------------------------
# SPDX Expression Evaluator (Gate J Dataset License Gate)
# ---------------------------------------------------------------------------


def _is_forbidden_license_token(token: str) -> bool:
    return any(pat.search(token) for pat in FORBIDDEN_LICENSE_PATTERNS)


def evaluate_dataset_license(expr: Optional[str]) -> Tuple[bool, str]:
    """Evaluate an SPDX license expression fail-closed for permissive OSS datasets."""
    if not isinstance(expr, str) or not expr.strip():
        return False, "ERR_DATASET_LICENSE_FORBIDDEN: missing or empty license expression"

    raw_tokens = re.findall(r"\(|\)|\bAND\b|\bOR\b|\bWITH\b|[^\s()]+", expr)
    if not raw_tokens:
        return False, "ERR_DATASET_LICENSE_FORBIDDEN: empty license expression"

    pos = 0

    def peek() -> Optional[str]:
        return raw_tokens[pos] if pos < len(raw_tokens) else None

    def consume() -> str:
        nonlocal pos
        tok = raw_tokens[pos]
        pos += 1
        return tok

    def parse_expr() -> Tuple[bool, bool]:
        return parse_or()

    def parse_or() -> Tuple[bool, bool]:
        ok, has_bad = parse_and()
        while peek() == "OR":
            consume()
            r_ok, r_bad = parse_and()
            has_bad = has_bad or r_bad
            ok = (ok or r_ok) and not has_bad
        return ok, has_bad

    def parse_and() -> Tuple[bool, bool]:
        ok, has_bad = parse_primary()
        while peek() == "AND":
            consume()
            r_ok, r_bad = parse_primary()
            has_bad = has_bad or r_bad
            ok = ok and r_ok and not has_bad
        return ok, has_bad

    def parse_primary() -> Tuple[bool, bool]:
        tok = peek()
        if tok is None:
            raise ValueError("Unexpected end of SPDX expression")
        if tok == "(":
            consume()
            inner = parse_expr()
            if peek() != ")":
                raise ValueError("Missing closing parenthesis in SPDX expression")
            consume()
            return inner
        if tok in ("AND", "OR", "WITH", ")"):
            raise ValueError(f"Unexpected SPDX token '{tok}'")
        consume()
        full_id = tok
        if peek() == "WITH":
            consume()
            exc = peek()
            if exc is None or exc in ("(", ")", "AND", "OR", "WITH"):
                raise ValueError("Missing exception after WITH")
            full_id = f"{full_id} WITH {consume()}"
        clean = full_id.strip()
        if _is_forbidden_license_token(clean):
            return False, True
        if clean in ALLOWED_DATASET_LICENSES:
            return True, False
        if " WITH " in clean:
            base_lic, exc_lic = clean.split(" WITH ", 1)
            ok_with = (
                base_lic.strip() in ALLOWED_DATASET_LICENSES
                and not _is_forbidden_license_token(exc_lic.strip())
            )
            return ok_with, not ok_with
        return False, False

    try:
        ok, has_bad = parse_expr()
        if pos < len(raw_tokens):
            return False, f"ERR_DATASET_LICENSE_FORBIDDEN: trailing token '{raw_tokens[pos]}'"
        if has_bad or not ok:
            return False, f"ERR_DATASET_LICENSE_FORBIDDEN: license '{expr}' is non-permissive or disallowed"
        return True, "OK"
    except ValueError as exc:
        return False, f"ERR_DATASET_LICENSE_FORBIDDEN: {exc}"


# ---------------------------------------------------------------------------
# Layer 1 & Layer 2 Record / Source Metadata Audits
# ---------------------------------------------------------------------------


def check_brand_and_statutory_hygiene(record: Dict[str, Any]) -> List[str]:
    """Validate locked Latin branding, ZATCA TIN format, and PDPL Art. 29 accuracy."""
    errors: List[str] = []
    texts: List[str] = []
    for field in ("context_text", "contextText", "instructions", "prompt", "rationale", "cot_thought", "source_name"):
        val = record.get(field)
        if isinstance(val, str) and val:
            texts.append(val)
    combined = "\n".join(texts)
    for bad_brand in FORBIDDEN_ARABIC_BRAND_VARIANTS:
        if bad_brand in combined:
            errors.append(
                f"ERR_BRAND_PHONETIC_ARABIC: forbidden Arabic phonetic brand spelling '{bad_brand}' detected"
            )
            break
    if PDPL_ART33_MISUSE_RE.search(combined):
        errors.append(
            "ERR_PDPL_STATUTE_MISCITATION: PDPL Article 33 governs SDAIA accreditation only; cross-border/PII residency must cite PDPL Article 29"
        )
    zatca_tin = record.get("zatca_tin")
    if zatca_tin is not None:
        if not isinstance(zatca_tin, str) or not ZATCA_TIN_RE.match(zatca_tin.strip()):
            errors.append(
                f"ERR_ZATCA_TIN_INVALID: zatca_tin '{zatca_tin}' must match /^[3][0-9]{{13}}[3]$/"
            )
    return errors


def check_source_family_disjointness(metadata: Dict[str, Any]) -> List[str]:
    """Verify strict disjointness from DecisionPivot Core and JEVal EN source families."""
    errors: List[str] = []
    candidates = [
        metadata.get("source_repo"),
        metadata.get("source_dataset"),
        metadata.get("source_family"),
        metadata.get("family"),
        metadata.get("subtask"),
        metadata.get("slice"),
    ]
    for raw in candidates:
        if not isinstance(raw, str) or not raw.strip():
            continue
        clean = raw.strip()
        for pat in FORBIDDEN_EVAL_REPO_PATTERNS:
            if pat.search(clean):
                errors.append(f"ERR_EVAL_FAMILY_CONTAMINATION: forbidden eval repo/name '{clean}'")
        norm_fam = clean.lower().replace(" ", "_")
        norm_dash = clean.lower().replace("_", "-")
        if norm_fam in FORBIDDEN_EVAL_FAMILIES or norm_dash in FORBIDDEN_EVAL_FAMILIES:
            errors.append(f"ERR_EVAL_FAMILY_CONTAMINATION: forbidden eval source family '{clean}'")
    return errors


def audit_source_provenance(metadata: Dict[str, Any]) -> List[str]:
    """Run full Layer 1 + Layer 2 provenance audit on a dataset source or record."""
    errors: List[str] = []

    lic = metadata.get("source_license")
    if lic is None:
        lic = metadata.get("provenance_license")
    lic_ok, lic_msg = evaluate_dataset_license(lic if isinstance(lic, str) else None)
    if not lic_ok:
        errors.append(lic_msg)

    if metadata.get("distilled_from_cloud_api") is True or str(metadata.get("teacher_type", "")).lower() == "cloud_api":
        errors.append("ERR_CLOUD_API_DISTILLATION_FORBIDDEN: cloud-API-distilled corpora are strictly prohibited")

    meta_strings: List[str] = []
    for key in (
        "source_repo",
        "source_dataset",
        "source_org",
        "source_url",
        "source_family",
        "teacher_id",
        "cot_teacher_id",
        "model_family",
        "author",
        "organization",
    ):
        val = metadata.get(key)
        if isinstance(val, str) and val.strip():
            meta_strings.append(val.strip())

    joined_meta = " | ".join(meta_strings)
    for pat in FORBIDDEN_PRC_PATTERNS:
        if pat.search(joined_meta):
            errors.append(f"ERR_DATASET_PRC_ORIGIN_FORBIDDEN: PRC-origin marker matching '{pat.pattern}' in '{joined_meta}'")
            break

    for pat in FORBIDDEN_CLOUD_API_DISTILLATION_PATTERNS:
        if pat.search(joined_meta):
            errors.append(
                f"ERR_CLOUD_API_DISTILLATION_FORBIDDEN: cloud-API teacher/corpus marker matching '{pat.pattern}' in '{joined_meta}'"
            )
            break

    cot_lic = metadata.get("cot_teacher_license")
    if cot_lic is not None:
        cot_lic_ok, cot_lic_msg = evaluate_dataset_license(cot_lic if isinstance(cot_lic, str) else None)
        if not cot_lic_ok:
            errors.append(cot_lic_msg)

    errors.extend(check_source_family_disjointness(metadata))
    errors.extend(check_brand_and_statutory_hygiene(metadata))
    return errors


# ---------------------------------------------------------------------------
# Layer 3: Multi-Stage Blind Deduplication & Embedding Cosine >= 0.85
# ---------------------------------------------------------------------------

EMBEDDING_DIM = 128
_LSH_BANDS = 32
_LSH_BITS = 10
_LSH_SPARSE_K = 4


def _fast_hash32(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def _normalize_arabic_for_sketch(text: str) -> str:
    s = unicodedata.normalize("NFKC", text)
    s = sv.ARABIC_DIACRITICS_RE.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا")
    s = s.replace("ة", "ه").replace("ى", "ي")
    return re.sub(r"\s+", " ", s.lower()).strip()


def compute_signed_ngram_embedding_128d(text: str, *, _pre_norm: Optional[str] = None) -> List[float]:
    """Deterministic 128D L2-normalized signed feature-hash projection (word + char 3..5-grams)."""
    norm = _pre_norm if _pre_norm is not None else _normalize_arabic_for_sketch(text)
    if len(norm) > 4000:
        norm = norm[:2600] + " " + norm[-1400:]
    vec = [0.0] * EMBEDDING_DIM
    if not norm:
        return vec

    crc32 = zlib.crc32
    words = [w for w in re.split(r"[^\w]+", norm) if w]
    for w in words:
        h = crc32(w.encode("utf-8"))
        idx = h & (EMBEDDING_DIM - 1)
        vec[idx] += 1.0 if ((h >> 7) & 1) == 0 else -1.0

    for i in range(len(words) - 1):
        h = crc32(f"{words[i]} {words[i + 1]}".encode("utf-8"), 0x9E3779B9)
        idx = h & (EMBEDDING_DIM - 1)
        vec[idx] += 0.75 if ((h >> 7) & 1) == 0 else -0.75

    padded = f" {norm} ".encode("utf-8")
    p_len = len(padded)
    stride = 1 if p_len <= 320 else 2
    for n in (3, 4, 5):
        if p_len < n:
            continue
        seed = n * 0x517CC1B7
        for i in range(0, p_len - n + 1, stride):
            h = crc32(padded[i : i + n], seed)
            idx = h & (EMBEDDING_DIM - 1)
            vec[idx] += 0.5 if ((h >> 7) & 1) == 0 else -0.5

    norm_sq = sum(x * x for x in vec)
    if norm_sq <= 0.0:
        return vec
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return [x * inv_norm for x in vec]


def _build_lsh_hyperplanes(seed: int = 0x4A443332) -> List[List[Tuple[Tuple[int, int], ...]]]:
    """Build sparse deterministic signed coordinate tuples for fast LSH banding."""
    import random

    rng = random.Random(seed)
    bands: List[List[Tuple[Tuple[int, int], ...]]] = []
    for _ in range(_LSH_BANDS):
        band_planes: List[Tuple[Tuple[int, int], ...]] = []
        for _ in range(_LSH_BITS):
            coords = rng.sample(range(EMBEDDING_DIM), _LSH_SPARSE_K)
            planes = tuple((c, 1 if rng.random() >= 0.5 else -1) for c in coords)
            band_planes.append(planes)
        bands.append(band_planes)
    return bands


_DEFAULT_LSH_BANDS = _build_lsh_hyperplanes()


def _lsh_signatures(vec: Sequence[float]) -> List[int]:
    sigs: List[int] = []
    for band in _DEFAULT_LSH_BANDS:
        code = 0
        for bit_idx, planes in enumerate(band):
            dot = 0.0
            for coord, sign in planes:
                dot += vec[coord] * sign
            if dot >= 0.0:
                code |= 1 << bit_idx
        sigs.append(code)
    return sigs


EVAL_MAX_CHAR_5GRAMS = 2048


def _extract_word_5gram_hashes_from_norm(norm: str) -> Set[int]:
    words = norm.split(" ") if norm else []
    if len(words) < 5:
        return set()
    return {hash((words[i], words[i + 1], words[i + 2], words[i + 3], words[i + 4])) for i in range(len(words) - 4)}


def _extract_char_5gram_hashes_from_norm(compact: str, *, max_grams: Optional[int] = None) -> Set[int]:
    """
    Extract char 5-gram hashes across the ENTIRE compact string with zero blind-spot cutoff.
    When `max_grams` is set and `len(compact) - 4 > max_grams` (used for huge 250K-char eval rows),
    indexes dense stride-1 head/tail windows plus evenly strided full-span middle grams.
    When `max_grams is None` (used during candidate training checks), extracts 100% stride-1 grams.
    """
    if not compact:
        return set()
    n = len(compact)
    if n < 5:
        return {hash(compact)}
    total = n - 4
    if max_grams is None or total <= max_grams:
        return {hash(compact[i : i + 5]) for i in range(total)}

    edge = min(512, max_grams // 4)
    grams: Set[int] = set()
    for i in range(edge):
        grams.add(hash(compact[i : i + 5]))
    tail_start = max(edge, total - edge)
    for i in range(tail_start, total):
        grams.add(hash(compact[i : i + 5]))
    mid_budget = max(1, max_grams - len(grams))
    mid_span = max(1, tail_start - edge)
    stride = max(2, math.ceil(mid_span / mid_budget))
    for i in range(edge, tail_start, stride):
        grams.add(hash(compact[i : i + 5]))
    return grams


def truncate_for_embedder(text: str, max_chars: int = 1800) -> str:
    """Deterministic head+tail cap so long records fit within 2048-token embedder context windows."""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    head = (max_chars * 2) // 3
    tail = max_chars - head - 5
    return f"{clean[:head]} ... {clean[-tail:]}"


def extract_record_dedup_text(record: Dict[str, Any]) -> str:
    """Extract canonical text fields from train or eval JSONL records without mutating input."""
    parts: List[str] = []
    for field in ("context_text", "contextText", "state", "text", "context", "requestText", "instructions"):
        val = record.get(field)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    q = record.get("question")
    if isinstance(q, dict):
        q_inst = q.get("instructions")
        if isinstance(q_inst, str) and q_inst.strip():
            parts.append(q_inst.strip())
    if not parts:
        prompt = record.get("prompt")
        if isinstance(prompt, str) and prompt.strip():
            parts.append(prompt.strip())
    return "\n".join(parts)


def validate_loopback_embedder_url(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"ERR_WAN_EGRESS_FORBIDDEN: embedder URL host '{host}' must be loopback (127.0.0.1/localhost/::1)"
        )


def fetch_local_embeddings_batch(
    texts: Sequence[str],
    *,
    embedder_url: Optional[str] = None,
    embedder_socket: Optional[str] = None,
    max_chars: int = 1800,
) -> List[List[float]]:
    """Optional loopback/UDS dense embedding client (e.g. embeddinggemma-2 sidecar)."""
    if not texts:
        return []
    capped = [truncate_for_embedder(t, max_chars=max_chars) for t in texts]
    payload = json.dumps({"input": capped}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}

    if embedder_socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.connect(embedder_socket)
            req = (
                f"POST /v1/embeddings HTTP/1.1\r\n"
                f"Host: localhost\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(payload)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + payload
            sock.sendall(req)
            chunks: List[bytes] = []
            while True:
                buf = sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
            raw = b"".join(chunks)
            _, _, body = raw.partition(b"\r\n\r\n")
            data = json.loads(body.decode("utf-8"))
        finally:
            sock.close()
    elif embedder_url:
        validate_loopback_embedder_url(embedder_url)
        target = embedder_url.rstrip("/") + "/v1/embeddings"
        req_obj = urllib.request.Request(target, data=payload, headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req_obj, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    else:
        raise ValueError("Either embedder_url or embedder_socket must be provided")

    items = data.get("data", [])
    if len(items) != len(texts):
        raise ValueError(f"Embedder returned {len(items)} embeddings for {len(texts)} texts")
    out: List[List[float]] = []
    for item in items:
        vec = [float(x) for x in item["embedding"]]
        norm_sq = sum(v * v for v in vec)
        inv = 1.0 / math.sqrt(norm_sq) if norm_sq > 0.0 else 1.0
        out.append([v * inv for v in vec])
    return out


def fetch_embeddings_for_texts(
    texts: Sequence[str],
    *,
    embedder_url: Optional[str] = None,
    embedder_socket: Optional[str] = None,
    batch_size: int = 64,
    cache_path: Optional[Path] = None,
) -> List[List[float]]:
    """Batch-fetch L2-normalized semantic embeddings with optional SHA-256-keyed local cache (0 eval text logged)."""
    if not texts:
        return []
    cached: Dict[str, List[float]] = {}
    if cache_path is not None and cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj.get("sha256"), str) and isinstance(obj.get("vector"), list):
                    cached[obj["sha256"]] = [float(x) for x in obj["vector"]]

    hashes = [hashlib.sha256(truncate_for_embedder(t).encode("utf-8")).hexdigest() for t in texts]
    missing_indices: List[int] = []
    seen_missing_hashes: Dict[str, int] = {}
    for idx, h in enumerate(hashes):
        if h not in cached and h not in seen_missing_hashes:
            seen_missing_hashes[h] = idx
            missing_indices.append(idx)

    for start in range(0, len(missing_indices), max(1, batch_size)):
        chunk_idxs = missing_indices[start : start + max(1, batch_size)]
        chunk_texts = [texts[i] for i in chunk_idxs]
        vecs = fetch_local_embeddings_batch(
            chunk_texts,
            embedder_url=embedder_url,
            embedder_socket=embedder_socket,
        )
        chunk_entries: List[Tuple[str, List[float]]] = []
        for ci, vec in zip(chunk_idxs, vecs):
            h = hashes[ci]
            cached[h] = vec
            chunk_entries.append((h, vec))
        if cache_path is not None and chunk_entries:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("a", encoding="utf-8") as fh:
                for h, vec in chunk_entries:
                    fh.write(json.dumps({"sha256": h, "vector": [round(v, 6) for v in vec]}) + "\n")

    return [cached[h] for h in hashes]


class BlindContaminationIndex:
    """
    In-memory multi-stage index for blind contamination and deduplication checks.
    Never logs or exports raw eval strings.
    """

    def __init__(
        self,
        *,
        cosine_threshold: float = 0.85,
        char_threshold: float = 0.65,
        min_cosine_chars: int = 24,
        semantic_cosine_threshold: float = 0.90,
        collect_semantic_texts: bool = False,
    ) -> None:
        self.cosine_threshold = cosine_threshold
        self.char_threshold = char_threshold
        self.min_cosine_chars = min_cosine_chars
        self.semantic_cosine_threshold = semantic_cosine_threshold
        self._collect_semantic_texts = collect_semantic_texts

        self.raw_hashes: Set[str] = set()
        self.norm_hashes: Set[str] = set()
        self.word_5grams: Set[int] = set()
        self.char_5gram_inverted: Dict[int, List[int]] = {}
        self.char_5gram_lengths: List[int] = []
        self.compact_len_gt_1024_count: int = 0

        self.vectors: List[List[float]] = []
        self._lsh_buckets: List[Dict[int, List[int]]] = [dict() for _ in range(_LSH_BANDS)]
        self._np_matrix: Any = None
        self.semantic_vectors: List[List[float]] = []
        self._semantic_np_matrix: Any = None
        self._pending_semantic_texts: List[str] = []
        self.suite_counts: Dict[str, int] = {}
        self.total_indexed: int = 0

    def add_text(
        self,
        text: str,
        *,
        suite_label: str = "eval",
        vector: Optional[Sequence[float]] = None,
        semantic_vector: Optional[Sequence[float]] = None,
    ) -> int:
        idx = self.total_indexed
        self.total_indexed += 1
        self.suite_counts[suite_label] = self.suite_counts.get(suite_label, 0) + 1

        raw_h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.raw_hashes.add(raw_h)

        norm = sv.normalize_for_leak_check(text)
        norm_h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        self.norm_hashes.add(norm_h)

        for wg in _extract_word_5gram_hashes_from_norm(norm):
            self.word_5grams.add(wg)

        compact = norm.replace(" ", "")
        compact_len = len(compact)
        if compact_len > 1024:
            self.compact_len_gt_1024_count += 1
        if compact_len >= 8:
            cgrams = _extract_char_5gram_hashes_from_norm(compact, max_grams=EVAL_MAX_CHAR_5GRAMS)
            self.char_5gram_lengths.append(len(cgrams))
            for cg in cgrams:
                self.char_5gram_inverted.setdefault(cg, []).append(idx)
        else:
            self.char_5gram_lengths.append(0)

        if len(norm) >= self.min_cosine_chars:
            vec = list(vector) if vector is not None else compute_signed_ngram_embedding_128d(text, _pre_norm=norm)
        else:
            vec = []
        self.vectors.append(vec)
        if vec and _np is None:
            for band_idx, code in enumerate(_lsh_signatures(vec)):
                self._lsh_buckets[band_idx].setdefault(code, []).append(idx)
        if semantic_vector is not None:
            svec = list(semantic_vector)
            snorm = math.sqrt(sum(x * x for x in svec))
            if snorm > 0.0 and abs(snorm - 1.0) > 1e-4:
                svec = [x / snorm for x in svec]
            self.semantic_vectors.append(svec)
        elif self._collect_semantic_texts:
            self._pending_semantic_texts.append(text if len(norm) >= self.min_cosine_chars else "")
            self.semantic_vectors.append([])
        else:
            self.semantic_vectors.append([])
        self._np_matrix = None
        self._semantic_np_matrix = None
        return idx

    def populate_semantic_embeddings(
        self,
        *,
        embedder_url: Optional[str] = None,
        embedder_socket: Optional[str] = None,
        batch_size: int = 64,
        cache_path: Optional[Path] = None,
    ) -> None:
        """Compute dense semantic embeddings for indexed eval items and clear raw text buffer."""
        if not self._pending_semantic_texts:
            return
        non_empty_idxs = [i for i, t in enumerate(self._pending_semantic_texts) if t]
        if non_empty_idxs:
            vecs = fetch_embeddings_for_texts(
                [self._pending_semantic_texts[i] for i in non_empty_idxs],
                embedder_url=embedder_url,
                embedder_socket=embedder_socket,
                batch_size=batch_size,
                cache_path=cache_path,
            )
            for idx, v in zip(non_empty_idxs, vecs):
                self.semantic_vectors[idx] = v
        self._pending_semantic_texts.clear()
        self._semantic_np_matrix = None

    def add_jsonl_paths(
        self,
        paths: Sequence[Path],
        *,
        suite_label: str,
    ) -> int:
        added = 0
        for p in paths:
            if not p.exists():
                continue
            files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
            for f in files:
                with f.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        stripped = line.strip()
                        if not stripped:
                            continue
                        obj = json.loads(stripped)
                        if not isinstance(obj, dict):
                            continue
                        txt = extract_record_dedup_text(obj)
                        if txt:
                            self.add_text(txt, suite_label=suite_label)
                            added += 1
        return added

    def finalize(self) -> None:
        if _np is not None and self.vectors:
            non_empty = [v for v in self.vectors if v]
            if non_empty:
                dim = len(non_empty[0])
                mat = _np.zeros((len(self.vectors), dim), dtype=_np.float32)
                for i, v in enumerate(self.vectors):
                    if v:
                        mat[i] = v
                self._np_matrix = mat
        if _np is not None and self.semantic_vectors:
            non_empty_sem = [v for v in self.semantic_vectors if v]
            if non_empty_sem:
                sdim = len(non_empty_sem[0])
                smat = _np.zeros((len(self.semantic_vectors), sdim), dtype=_np.float32)
                for i, v in enumerate(self.semantic_vectors):
                    if v and len(v) == sdim:
                        smat[i] = v
                self._semantic_np_matrix = smat

    @property
    def has_semantic_index(self) -> bool:
        return any(bool(v) for v in self.semantic_vectors)

    def _max_semantic_cosine(self, vec: Sequence[float]) -> Tuple[float, int]:
        if not vec or not self.has_semantic_index:
            return 0.0, -1
        if self._semantic_np_matrix is not None and _np is not None:
            q = _np.asarray(vec, dtype=_np.float32)
            sims = self._semantic_np_matrix @ q
            best_idx = int(_np.argmax(sims))
            return float(sims[best_idx]), best_idx
        best_sim = -1.0
        best_idx = -1
        for idx, ev in enumerate(self.semantic_vectors):
            if not ev or len(ev) != len(vec):
                continue
            sim = sum(a * b for a, b in zip(vec, ev))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_sim, best_idx

    def _max_embedding_cosine(self, vec: Sequence[float]) -> Tuple[float, int]:
        if not vec or not self.vectors:
            return 0.0, -1

        if self._np_matrix is not None and _np is not None:
            q = _np.asarray(vec, dtype=_np.float32)
            sims = self._np_matrix @ q
            best_idx = int(_np.argmax(sims))
            return float(sims[best_idx]), best_idx

        if len(self.vectors) <= 512:
            best_sim = -1.0
            best_idx = -1
            for idx, ev in enumerate(self.vectors):
                if not ev:
                    continue
                sim = sum(a * b for a, b in zip(vec, ev))
                if sim > best_sim:
                    best_sim = sim
                    best_idx = idx
            return best_sim, best_idx

        hit_counts: Dict[int, int] = {}
        sigs = _lsh_signatures(vec)
        for band_idx, code in enumerate(sigs):
            for idx in self._lsh_buckets[band_idx].get(code, ()):
                hit_counts[idx] = hit_counts.get(idx, 0) + 1

        best_sim = -1.0
        best_idx = -1
        for idx, count in hit_counts.items():
            if count < 2:
                continue
            ev = self.vectors[idx]
            if not ev:
                continue
            sim = sum(a * b for a, b in zip(vec, ev))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx
        return best_sim, best_idx

    def check_text(
        self,
        text: str,
        *,
        vector: Optional[Sequence[float]] = None,
        semantic_vector: Optional[Sequence[float]] = None,
        check_char_5gram: bool = True,
        check_embedding: bool = True,
    ) -> Optional[Tuple[str, Dict[str, Any]]]:
        """Return `(reason, details)` if text collides with indexed items, else `None`."""
        raw_h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if raw_h in self.raw_hashes:
            return "exact_raw_sha256", {"sha256": raw_h}

        norm = sv.normalize_for_leak_check(text)
        norm_h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if norm_h in self.norm_hashes:
            return "normalized_sha256", {"sha256": norm_h}

        for wg in _extract_word_5gram_hashes_from_norm(norm):
            if wg in self.word_5grams:
                return "word_5gram", {}

        compact = norm.replace(" ", "")
        compact_len = len(compact)
        if check_char_5gram and compact_len >= 8 and self.char_threshold < 1.0:
            cgrams = _extract_char_5gram_hashes_from_norm(compact, max_grams=None)
            if cgrams:
                hits: Counter[int] = Counter()
                inv_get = self.char_5gram_inverted.get
                update_hits = hits.update
                for cg in cgrams:
                    postings = inv_get(cg)
                    if postings:
                        update_hits(postings)
                t_len = len(cgrams)
                for e_idx, overlap in hits.items():
                    denom = min(t_len, self.char_5gram_lengths[e_idx])
                    if denom > 0:
                        containment = overlap / denom
                        if containment >= self.char_threshold:
                            return "char_5gram", {"evalIndex": e_idx, "containment": round(containment, 4)}

        if len(norm) >= self.min_cosine_chars:
            if check_embedding:
                vec = list(vector) if vector is not None else compute_signed_ngram_embedding_128d(text, _pre_norm=norm)
                sim, best_idx = self._max_embedding_cosine(vec)
                if best_idx >= 0 and sim >= self.cosine_threshold:
                    return "embedding_cosine", {"evalIndex": best_idx, "cosine": round(sim, 4)}

            if semantic_vector is not None and self.has_semantic_index:
                sem_sim, sem_idx = self._max_semantic_cosine(semantic_vector)
                if sem_idx >= 0 and sem_sim >= self.semantic_cosine_threshold:
                    return "semantic_embedding_cosine", {"evalIndex": sem_idx, "cosine": round(sem_sim, 4)}

        return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dedup_firewall(
    records: Sequence[Dict[str, Any]],
    *,
    eval_dirs: Sequence[Tuple[str, Path]],
    lockfile_path: Optional[Path] = None,
    holdout_lockfile_path: Optional[Path] = None,
    holdout_lockfile_v2_path: Optional[Path] = None,
    cosine_threshold: float = 0.85,
    char_threshold: float = 0.65,
    semantic_cosine_threshold: float = 0.90,
    dedup_inter_train: bool = True,
    mode: str = "filter",
    candidate_vectors: Optional[Sequence[Optional[Sequence[float]]]] = None,
    candidate_semantic_vectors: Optional[Sequence[Optional[Sequence[float]]]] = None,
    embedder_url: Optional[str] = None,
    embedder_socket: Optional[str] = None,
    embed_batch_size: int = 64,
    semantic_cache_path: Optional[Path] = None,
    eval_index: Optional[BlindContaminationIndex] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Execute all 3 firewall layers over `records` against `eval_dirs` and optionally inter-train.
    Closes the >1024 compact blind spot (`compactLenGt1024Unchecked == 0`) and supports
    loopback/UDS neural semantic embedding screening (`eval_semantic_embedding_cosine`).
    `mode='filter'` removes colliding records and returns kept rows;
    `mode='audit'` keeps records unchanged and reports violations (ok=False when > 0).
    """
    if mode not in ("filter", "audit"):
        raise ValueError(f"Unsupported firewall mode '{mode}' (expected filter|audit)")

    lockfile_sha_before = sha256_file(lockfile_path) if lockfile_path and lockfile_path.exists() else None
    holdout_lock_before = (
        sha256_file(holdout_lockfile_path) if holdout_lockfile_path and holdout_lockfile_path.exists() else None
    )
    holdout_lock_v2_before = (
        sha256_file(holdout_lockfile_v2_path)
        if holdout_lockfile_v2_path and holdout_lockfile_v2_path.exists()
        else None
    )
    use_semantic_sidecar = bool(embedder_url or embedder_socket)

    if eval_index is None:
        eval_index = BlindContaminationIndex(
            cosine_threshold=cosine_threshold,
            char_threshold=char_threshold,
            semantic_cosine_threshold=semantic_cosine_threshold,
            collect_semantic_texts=use_semantic_sidecar,
        )
        for label, p in eval_dirs:
            eval_index.add_jsonl_paths([p], suite_label=label)
        if use_semantic_sidecar:
            eval_index.populate_semantic_embeddings(
                embedder_url=embedder_url,
                embedder_socket=embedder_socket,
                batch_size=embed_batch_size,
                cache_path=semantic_cache_path,
            )
        eval_index.finalize()
    elif use_semantic_sidecar and not eval_index.has_semantic_index and eval_index._pending_semantic_texts:
        eval_index.populate_semantic_embeddings(
            embedder_url=embedder_url,
            embedder_socket=embedder_socket,
            batch_size=embed_batch_size,
            cache_path=semantic_cache_path,
        )
        eval_index.finalize()

    resolved_txts = [extract_record_dedup_text(rec) for rec in records]
    resolved_norms = [sv.normalize_for_leak_check(txt) for txt in resolved_txts]

    resolved_sem_vecs: Optional[List[Optional[List[float]]]] = None
    precomputed_sem_hits: Optional[Dict[int, Tuple[float, int]]] = None
    precomputed_lex_hits: Optional[Dict[int, Tuple[float, int]]] = None
    if candidate_semantic_vectors is not None:
        resolved_sem_vecs = [list(v) if v is not None else None for v in candidate_semantic_vectors]
    elif use_semantic_sidecar and eval_index.has_semantic_index:
        raw_vecs = fetch_embeddings_for_texts(
            resolved_txts,
            embedder_url=embedder_url,
            embedder_socket=embedder_socket,
            batch_size=embed_batch_size,
            cache_path=semantic_cache_path,
        )
        resolved_sem_vecs = [v for v in raw_vecs]

    if _np is not None and eval_index._np_matrix is not None and len(records) > 64:
        lmat_t = eval_index._np_matrix.T
        ldim = int(eval_index._np_matrix.shape[1])
        lex_thresh = float(eval_index.cosine_threshold)
        precomputed_lex_hits = {}
        chunk_size = 1024
        for start in range(0, len(records), chunk_size):
            end = min(len(records), start + chunk_size)
            valid_offsets: List[int] = []
            valid_rows: List[Sequence[float]] = []
            for local_i in range(start, end):
                if len(resolved_norms[local_i]) < eval_index.min_cosine_chars:
                    continue
                if candidate_vectors is not None and local_i < len(candidate_vectors) and candidate_vectors[local_i] is not None:
                    lv = candidate_vectors[local_i]
                else:
                    lv = compute_signed_ngram_embedding_128d(resolved_txts[local_i], _pre_norm=resolved_norms[local_i])
                if lv and len(lv) == ldim:
                    valid_offsets.append(local_i)
                    valid_rows.append(lv)
            if not valid_rows:
                continue
            qmat = _np.asarray(valid_rows, dtype=_np.float32)
            sims = qmat @ lmat_t
            best_cols = _np.argmax(sims, axis=1)
            best_vals = sims[_np.arange(len(valid_offsets)), best_cols]
            for pos, rec_idx in enumerate(valid_offsets):
                sim_val = float(best_vals[pos])
                if sim_val >= lex_thresh:
                    precomputed_lex_hits[rec_idx] = (sim_val, int(best_cols[pos]))

    if (
        resolved_sem_vecs is not None
        and eval_index.has_semantic_index
        and _np is not None
        and eval_index._semantic_np_matrix is not None
    ):
        smat_t = eval_index._semantic_np_matrix.T
        sdim = int(eval_index._semantic_np_matrix.shape[1])
        sem_thresh = float(eval_index.semantic_cosine_threshold)
        precomputed_sem_hits = {}
        chunk_size = 1024
        for start in range(0, len(resolved_sem_vecs), chunk_size):
            end = min(len(resolved_sem_vecs), start + chunk_size)
            valid_offsets: List[int] = []
            valid_rows: List[Sequence[float]] = []
            for local_i in range(start, end):
                sv_row = resolved_sem_vecs[local_i]
                if sv_row and len(sv_row) == sdim:
                    valid_offsets.append(local_i)
                    valid_rows.append(sv_row)
            if not valid_rows:
                continue
            qmat = _np.asarray(valid_rows, dtype=_np.float32)
            sims = qmat @ smat_t
            best_cols = _np.argmax(sims, axis=1)
            best_vals = sims[_np.arange(len(valid_offsets)), best_cols]
            for pos, rec_idx in enumerate(valid_offsets):
                sim_val = float(best_vals[pos])
                if sim_val >= sem_thresh:
                    precomputed_sem_hits[rec_idx] = (sim_val, int(best_cols[pos]))

    train_seen_raw: Set[str] = set()
    train_seen_norm: Set[str] = set()
    compact_len_gt_1024_count = 0
    massive_record_count = 0

    drop_counts: Dict[str, int] = {
        "layer1_provenance_license": 0,
        "layer2_source_family": 0,
        "eval_exact_raw_sha256": 0,
        "eval_normalized_sha256": 0,
        "eval_word_5gram": 0,
        "eval_char_5gram": 0,
        "eval_embedding_cosine": 0,
        "eval_semantic_embedding_cosine": 0,
        "inter_train_duplicate": 0,
    }
    sample_violations: List[str] = []
    kept: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        rec_id = str(rec.get("id", f"row-{idx}"))
        sf = str(rec.get("source_family") or rec.get("slice") or rec.get("source_repo") or "")
        if "massive" in sf.lower():
            massive_record_count += 1
        prov_errors = audit_source_provenance(rec)
        if prov_errors:
            fam_only = all(e.startswith("ERR_EVAL_FAMILY_CONTAMINATION") for e in prov_errors)
            if fam_only:
                drop_counts["layer2_source_family"] += 1
            else:
                drop_counts["layer1_provenance_license"] += 1
            if len(sample_violations) < 25:
                sample_violations.append(f"{rec_id}: {prov_errors[0]}")
            continue

        txt = resolved_txts[idx]
        norm_txt = resolved_norms[idx]
        if len(norm_txt.replace(" ", "")) > 1024:
            compact_len_gt_1024_count += 1
        vec = candidate_vectors[idx] if candidate_vectors is not None and idx < len(candidate_vectors) else None
        use_pre_lex = precomputed_lex_hits is not None
        use_pre_sem = precomputed_sem_hits is not None
        eval_hit = eval_index.check_text(
            txt,
            vector=None if use_pre_lex else vec,
            semantic_vector=None if use_pre_sem else (resolved_sem_vecs[idx] if resolved_sem_vecs is not None and idx < len(resolved_sem_vecs) else None),
            check_char_5gram=True,
            check_embedding=not use_pre_lex,
        )
        if eval_hit is None and use_pre_lex and idx in precomputed_lex_hits:
            lex_sim, lex_idx = precomputed_lex_hits[idx]
            eval_hit = ("embedding_cosine", {"evalIndex": lex_idx, "cosine": round(lex_sim, 4)})
        if (
            eval_hit is None
            and use_pre_sem
            and idx in precomputed_sem_hits
            and len(norm_txt) >= eval_index.min_cosine_chars
        ):
            sem_sim, sem_idx = precomputed_sem_hits[idx]
            eval_hit = ("semantic_embedding_cosine", {"evalIndex": sem_idx, "cosine": round(sem_sim, 4)})
        if eval_hit is not None:
            reason, _ = eval_hit
            key = f"eval_{reason}"
            drop_counts[key] = drop_counts.get(key, 0) + 1
            if len(sample_violations) < 25:
                sample_violations.append(f"{rec_id}: eval_{reason}")
            continue

        if dedup_inter_train:
            # Allow intentional paired contrast/complement/permuted siblings sharing context
            is_paired_sibling = rec.get("pair_role") in ("complement", "permuted", "contrast") or rec.get("radix_stage") == "pass2_leaf"
            if not is_paired_sibling:
                raw_h = hashlib.sha256(txt.encode("utf-8")).hexdigest()
                if raw_h in train_seen_raw:
                    drop_counts["inter_train_duplicate"] += 1
                    if len(sample_violations) < 25:
                        sample_violations.append(f"{rec_id}: inter_train_exact_raw_sha256")
                    continue
                norm_h = hashlib.sha256(sv.normalize_for_leak_check(txt).encode("utf-8")).hexdigest()
                if norm_h in train_seen_norm:
                    drop_counts["inter_train_duplicate"] += 1
                    if len(sample_violations) < 25:
                        sample_violations.append(f"{rec_id}: inter_train_normalized_sha256")
                    continue
                train_seen_raw.add(raw_h)
                train_seen_norm.add(norm_h)

        kept.append(rec)

    lockfile_sha_after = sha256_file(lockfile_path) if lockfile_path and lockfile_path.exists() else None
    lockfile_unchanged = lockfile_sha_before == lockfile_sha_after
    holdout_lock_after = (
        sha256_file(holdout_lockfile_path) if holdout_lockfile_path and holdout_lockfile_path.exists() else None
    )
    holdout_lock_unchanged = holdout_lock_before == holdout_lock_after
    holdout_lock_v2_after = (
        sha256_file(holdout_lockfile_v2_path)
        if holdout_lockfile_v2_path and holdout_lockfile_v2_path.exists()
        else None
    )
    holdout_lock_v2_unchanged = holdout_lock_v2_before == holdout_lock_v2_after

    total_eval_hits = sum(
        drop_counts[k]
        for k in (
            "eval_exact_raw_sha256",
            "eval_normalized_sha256",
            "eval_word_5gram",
            "eval_char_5gram",
            "eval_embedding_cosine",
            "eval_semantic_embedding_cosine",
        )
    )
    total_layer12_hits = drop_counts["layer1_provenance_license"] + drop_counts["layer2_source_family"]
    total_collisions = total_eval_hits + total_layer12_hits + drop_counts["inter_train_duplicate"]

    ok = lockfile_unchanged and holdout_lock_unchanged and holdout_lock_v2_unchanged and (
        total_collisions == 0 if mode == "audit" else (total_layer12_hits == 0 or len(kept) > 0)
    )
    if mode == "audit":
        ok = (
            lockfile_unchanged
            and holdout_lock_unchanged
            and holdout_lock_v2_unchanged
            and total_collisions == 0
            and massive_record_count == 0
        )

    semantic_enabled = bool(eval_index.has_semantic_index)
    lexical_model = (
        "word_5gram+char_5gram_unbounded+128d_signed_ngram_lsh+semantic_cosine"
        if semantic_enabled
        else "word_5gram+char_5gram_unbounded+128d_signed_ngram_lsh"
    )

    audit_report = {
        "schemaVersion": 2,
        "mode": mode,
        "ok": ok,
        "allSuitesClean": ok,
        "sealedTextLogged": False,
        "lexicalHashModel": lexical_model,
        "char5GramMaxCompactLength": None,
        "evalMaxChar5GramsIndexedPerItem": EVAL_MAX_CHAR_5GRAMS,
        "compactLenGt1024Count": compact_len_gt_1024_count,
        "compactLenGt1024Unchecked": 0,
        "massiveRecordCount": massive_record_count if mode == "audit" else sum(1 for r in kept if "massive" in str(r.get("source_family") or r.get("slice") or r.get("source_repo") or "").lower()),
        "semanticScreeningEnabled": semantic_enabled,
        "semanticCosineThreshold": semantic_cosine_threshold if semantic_enabled else None,
        "deduplicatedEvalSuitesOnly": True,
        "cosineThreshold": cosine_threshold,
        "charThreshold": char_threshold,
        "inputCount": len(records),
        "keptCount": len(kept),
        "droppedCount": len(records) - len(kept),
        "evalIndexedCount": eval_index.total_indexed,
        "evalSuiteCounts": eval_index.suite_counts,
        "lockfileSha256Before": lockfile_sha_before,
        "lockfileSha256After": lockfile_sha_after,
        "lockfileUnchanged": lockfile_unchanged,
        "holdoutLockfileSha256Before": holdout_lock_before,
        "holdoutLockfileSha256After": holdout_lock_after,
        "holdoutLockfileUnchanged": holdout_lock_unchanged,
        "holdoutLockfileV2Sha256Before": holdout_lock_v2_before,
        "holdoutLockfileV2Sha256After": holdout_lock_v2_after,
        "holdoutLockfileV2Unchanged": holdout_lock_v2_unchanged,
        "dropCounts": drop_counts,
        "sampleViolations": sample_violations,
    }
    return (kept if mode == "filter" else list(records)), audit_report


def discover_default_eval_suites(
    repo_root: Path,
    *,
    require_v2_holdouts: bool = False,
) -> Tuple[List[Tuple[str, Path]], Optional[Path]]:
    suites: List[Tuple[str, Path]] = []
    sealed_dir = repo_root / "benchmarks" / "j-decision-bench-ar-en" / "dataset"
    if sealed_dir.exists():
        suites.append(("j_decision_bench_ar_en_sealed", sealed_dir))
    lockfile = repo_root / "benchmarks" / "j-decision-bench-ar-en" / "LOCKFILE.sha256"

    market_data = repo_root / ".j-decision" / "market-eval-data"
    dp_dir = market_data / "decisionpivot-core"
    if dp_dir.exists():
        # phase0_pilot.jsonl (1,227 rows) is a strict subset of eval_test.jsonl; omit to avoid double-counting.
        for split_file in ("dev_cal.jsonl", "eval_test.jsonl"):
            sf = dp_dir / split_file
            if sf.exists():
                suites.append(("decisionpivot_core", sf))
    jeval_dir = market_data / "jeval"
    if jeval_dir.exists():
        for split_file in ("dev_cal.jsonl", "eval_test.jsonl"):
            sf = jeval_dir / split_file
            if sf.exists():
                suites.append(("jeval_en", sf))

    for ab_name in ("j-agent-ab", "copilot-ab"):
        cases = repo_root / "benchmarks" / "market-eval" / ab_name / "cases.jsonl"
        if cases.exists():
            suites.append((ab_name.replace("-", "_"), cases))

    # Register frozen Wave 10 holdouts (v1 + additive v2) alongside LOCKFILE.sha256 + copilot-ab/cases.jsonl
    w10_root = repo_root / "benchmarks" / "wave10-holdouts"
    v2_lockfile = w10_root / "HOLDOUT-LOCKFILE-v2.sha256"
    enforce_v2 = bool(require_v2_holdouts or v2_lockfile.exists())
    if w10_root.exists() or enforce_v2:
        w10_b2 = w10_root / "w10-b2-extended-cal"
        if w10_b2.exists():
            suites.append(("w10_b2_extended_cal", w10_b2))

        w10_b2_v2 = w10_root / "w10-b2-extended-cal-v2"
        v2_b2_files = ("cal.jsonl", "test.jsonl", "ood.jsonl", "symmetry.jsonl")
        if w10_b2_v2.exists() or enforce_v2:
            missing_b2_v2 = [f for f in v2_b2_files if not (w10_b2_v2 / f).exists()]
            if missing_b2_v2:
                raise FileNotFoundError(
                    f"ERR_MISSING_V2_HOLDOUT: incomplete w10-b2-extended-cal-v2 holdout (missing: {', '.join(missing_b2_v2)})"
                )
            for split_file in v2_b2_files:
                suites.append(("w10_b2_extended_cal_v2", w10_b2_v2 / split_file))

        w10_b3 = w10_root / "w10-b3-proof-a-v2" / "cases.jsonl"
        if w10_b3.exists():
            suites.append(("w10_b3_proof_a_v2", w10_b3))
        w10_b4 = w10_root / "w10-b4-proof-c-v2" / "cases.jsonl"
        if w10_b4.exists():
            suites.append(("w10_b4_proof_c_v2", w10_b4))

        w10_s3 = w10_root / "w10-s3-saudi-statutory"
        if w10_s3.exists():
            for v1_file in ("statutory.jsonl", "arabic-redteam.jsonl"):
                sf = w10_s3 / v1_file
                if sf.exists():
                    suites.append(("w10_s3_saudi_statutory", sf))
        w10_s3_v2 = w10_s3 / "statutory-v2.jsonl"
        if w10_s3_v2.exists():
            suites.append(("w10_s3_saudi_statutory_v2", w10_s3_v2))
        elif enforce_v2:
            raise FileNotFoundError(
                "ERR_MISSING_V2_HOLDOUT: missing benchmarks/wave10-holdouts/w10-s3-saudi-statutory/statutory-v2.jsonl"
            )

    return suites, (lockfile if lockfile.exists() else None)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run J-Decision Wave 9 3-Layer Contamination & License Firewall."
    )
    parser.add_argument("--input", type=Path, required=True, help="Candidate training JSONL")
    parser.add_argument("--out", type=Path, default=None, help="Filtered output JSONL (required in filter mode)")
    parser.add_argument("--audit-out", type=Path, default=None, help="Optional JSON audit report path")
    parser.add_argument(
        "--eval",
        type=Path,
        action="append",
        default=None,
        help="Additional eval JSONL file or directory (may be specified multiple times)",
    )
    parser.add_argument("--mode", choices=("audit", "filter"), default="audit")
    parser.add_argument("--cosine-threshold", type=float, default=0.85)
    parser.add_argument("--char-threshold", type=float, default=0.65)
    parser.add_argument("--semantic-cosine-threshold", type=float, default=0.90)
    parser.add_argument("--embedder-url", type=str, default=None, help="Loopback URL for dense semantic screening")
    parser.add_argument("--embedder-socket", type=str, default=None, help="Local UDS path for dense semantic screening")
    parser.add_argument("--embed-batch-size", type=int, default=64)
    parser.add_argument("--semantic-cache", type=Path, default=None, help="Optional SHA-256 embedding cache JSONL")
    parser.add_argument("--no-default-evals", action="store_true")
    parser.add_argument(
        "--require-v2-holdouts",
        action="store_true",
        help="Fail closed if additive Wave 10 v2 holdouts (statutory-v2.jsonl, w10-b2-extended-cal-v2/*) are absent",
    )
    args = parser.parse_args(argv)

    rows = [obj for _, obj in sv.load_jsonl_records(args.input)]
    repo_root = Path.cwd()
    eval_suites: List[Tuple[str, Path]] = []
    lockfile_path: Optional[Path] = None
    holdout_lockfile_path: Optional[Path] = None
    holdout_lockfile_v2_path: Optional[Path] = None
    if not args.no_default_evals:
        eval_suites, lockfile_path = discover_default_eval_suites(
            repo_root, require_v2_holdouts=bool(args.require_v2_holdouts)
        )
        hl = repo_root / "benchmarks" / "wave10-holdouts" / "HOLDOUT-LOCKFILE.sha256"
        if hl.exists():
            holdout_lockfile_path = hl
        hl_v2 = repo_root / "benchmarks" / "wave10-holdouts" / "HOLDOUT-LOCKFILE-v2.sha256"
        if hl_v2.exists():
            holdout_lockfile_v2_path = hl_v2
    if args.eval:
        for i, p in enumerate(args.eval):
            eval_suites.append((f"custom_eval_{i}", p))

    kept, report = run_dedup_firewall(
        rows,
        eval_dirs=eval_suites,
        lockfile_path=lockfile_path,
        holdout_lockfile_path=holdout_lockfile_path,
        holdout_lockfile_v2_path=holdout_lockfile_v2_path,
        cosine_threshold=args.cosine_threshold,
        char_threshold=args.char_threshold,
        semantic_cosine_threshold=args.semantic_cosine_threshold,
        mode=args.mode,
        embedder_url=args.embedder_url,
        embedder_socket=args.embedder_socket,
        embed_batch_size=args.embed_batch_size,
        semantic_cache_path=args.semantic_cache,
    )

    if args.mode == "filter":
        if args.out is None:
            print("--out is required when --mode=filter", file=sys.stderr)
            return 2
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    if args.audit_out is not None:
        args.audit_out.parent.mkdir(parents=True, exist_ok=True)
        args.audit_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        sha = sha256_file(args.audit_out)
        Path(f"{args.audit_out}.sha256").write_text(f"{sha}  {args.audit_out.name}\n", encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
