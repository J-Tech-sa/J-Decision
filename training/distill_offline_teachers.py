#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Wave 3.2 Offline Apache-2.0 Teacher Distillation Runner.

Extracts single-pass (output_tokens = 0) option-aligned K-dim soft probabilities
and logits strictly from local/self-hosted Apache-2.0 teachers:
  - EN / general / logic: google/gemma-4-31B-it (gemma_turn framing)
  - AR / GCC MSA:         IFM/Jais-3-32B       (k2_horizon or raw framing)

Zero cloud API calls (OpenAI / Gemini / Claude / Grok strictly forbidden).
Zero synthetic logit floors (missing option probs fail closed via ERR_MISSING_TOKEN_PROBS;
float32 underflow prob == 0 maps strictly to FLOAT32_MIN_LOGPROB = -88.0).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
import gzip
import hashlib
import inspect
import json
import math
import os
import random
import re
import socket
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_decisionbank_150k as bank_builder  # noqa: E402
import decisionbank_firewall as fw  # noqa: E402
import schema_validator as sv  # noqa: E402

FLOAT32_MIN_LOGPROB = -88.0

APPROVED_APACHE_TEACHERS: Dict[str, str] = {
    "google/gemma-4-31B-it": "Apache-2.0",
    "IFM/Jais-3-32B": "Apache-2.0",
}

DEFAULT_TEACHER_TEMPLATE: Dict[str, str] = {
    "google/gemma-4-31B-it": "gemma_turn",
    "IFM/Jais-3-32B": "k2_horizon",
}

CLOUD_API_KEYWORDS = (
    "openai",
    "gpt-",
    "chatgpt",
    "anthropic",
    "claude",
    "gemini",
    "vertex",
    "google-ai-studio",
    "grok",
    "xai",
    "cohere",
)


class DistillationError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code


def assert_teacher_allowed(teacher_id: str) -> str:
    """Enforce strict allowlist of offline Apache-2.0 teachers and ban cloud/PRC teachers."""
    clean = teacher_id.strip()
    lower = clean.lower()
    if any(kw in lower for kw in CLOUD_API_KEYWORDS):
        raise DistillationError(
            "ERR_CLOUD_API_TEACHER_FORBIDDEN",
            f"Cloud API teacher '{teacher_id}' is strictly prohibited (0 cloud distillation calls allowed).",
        )
    for pat in fw.FORBIDDEN_PRC_PATTERNS:
        if pat.search(clean):
            raise DistillationError(
                "ERR_TEACHER_PROVENANCE_REJECTED",
                f"PRC-origin teacher '{teacher_id}' is strictly prohibited.",
            )
    if clean not in APPROVED_APACHE_TEACHERS:
        raise DistillationError(
            "ERR_TEACHER_PROVENANCE_REJECTED",
            f"Teacher '{teacher_id}' is not in approved offline Apache-2.0 allowlist: {sorted(APPROVED_APACHE_TEACHERS)}",
        )
    return APPROVED_APACHE_TEACHERS[clean]


def validate_local_endpoint(url: str) -> None:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise DistillationError(
            "ERR_WAN_EGRESS_FORBIDDEN",
            f"Remote WAN teacher host '{host}' is forbidden; only loopback/UDS endpoints are permitted.",
        )


def render_teacher_prompt(
    record: Dict[str, Any],
    *,
    teacher_id: str,
    ar_template_format: str = "k2_horizon",
) -> str:
    """Re-compile prompt in the assigned teacher's native framing preserving Pass-1/Pass-2 suffix."""
    lang = str(record["language"])
    if teacher_id == "google/gemma-4-31B-it":
        template_fmt = "gemma_turn"
    elif teacher_id == "IFM/Jais-3-32B":
        template_fmt = ar_template_format
    else:
        template_fmt = DEFAULT_TEACHER_TEMPLATE.get(teacher_id, "raw")

    options = [(str(o["token"]), str(o["key"]), str(o["description"])) for o in record["options"]]
    pass2_bk = record.get("radix_bucket_key") if record.get("radix_stage") == "pass2_leaf" else None
    return bank_builder.compile_prompt_text(
        language=lang,
        question_id=str(record.get("question_id", "decision")),
        domain=record.get("domain"),
        context_text=str(record["context_text"]),
        instructions=str(record["instructions"]),
        options=options,
        template_format=template_fmt,
        pass2_bucket_key=str(pass2_bk) if pass2_bk is not None else None,
    )


def normalize_token_probs_or_fail(
    token_probs: Optional[Dict[str, float]],
    allowed_tokens: Sequence[str],
    *,
    token_logits: Optional[Dict[str, float]] = None,
) -> Tuple[List[float], List[float]]:
    """
    Fail closed via ERR_MISSING_TOKEN_PROBS if any allowed token is absent.
    Maps exact float32 underflow (prob == 0.0) strictly to FLOAT32_MIN_LOGPROB = -88.0.
    """
    if token_logits is not None:
        raw_logits: List[float] = []
        for tok in allowed_tokens:
            if tok not in token_logits:
                raise DistillationError(
                    "ERR_MISSING_TOKEN_PROBS",
                    f"Missing teacher logit for allowed option token '{tok}'.",
                )
            val = float(token_logits[tok])
            if not math.isfinite(val):
                raise DistillationError(
                    "ERR_MISSING_TOKEN_PROBS",
                    f"Non-finite teacher logit '{val}' for option token '{tok}'.",
                )
            raw_logits.append(val)
        m = max(raw_logits)
        exps = [math.exp(x - m) for x in raw_logits]
        z = sum(exps)
        probs = [e / z for e in exps]
        return [round(p, 8) for p in probs], [round(l, 6) for l in raw_logits]

    if token_probs is None:
        raise DistillationError("ERR_MISSING_TOKEN_PROBS", "Teacher response omitted token probability map.")

    raw_p: List[float] = []
    logits_out: List[float] = []
    for tok in allowed_tokens:
        if tok not in token_probs:
            raise DistillationError(
                "ERR_MISSING_TOKEN_PROBS",
                f"Missing teacher probability for allowed option token '{tok}'.",
            )
        p = float(token_probs[tok])
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise DistillationError(
                "ERR_MISSING_TOKEN_PROBS",
                f"Invalid teacher probability {p!r} for option token '{tok}'.",
            )
        raw_p.append(p)
        logits_out.append(FLOAT32_MIN_LOGPROB if p == 0.0 else math.log(p))

    total = sum(raw_p)
    if total <= 0.0:
        raise DistillationError("ERR_MISSING_TOKEN_PROBS", "Sum of option probabilities is <= 0.0.")
    norm_p = [round(p / total, 8) for p in raw_p]
    return norm_p, [round(l, 6) for l in logits_out]


# ---------------------------------------------------------------------------
# Teacher Scoring Backends
# ---------------------------------------------------------------------------


def _http_post_json(
    url: str,
    payload: Dict[str, Any],
    *,
    uds_socket: Optional[str] = None,
    timeout: int = 60,
) -> Dict[str, Any]:
    body_bytes = json.dumps(payload).encode("utf-8")
    if uds_socket:
        parsed = urllib.parse.urlparse(url)
        path = parsed.path or "/v1/decisions"
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect(uds_socket)
            req = (
                f"POST {path} HTTP/1.1\r\n"
                f"Host: localhost\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(body_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8") + body_bytes
            sock.sendall(req)
            chunks: List[bytes] = []
            while True:
                buf = sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
            raw = b"".join(chunks)
            header_raw, _, resp_body = raw.partition(b"\r\n\r\n")
            status_line = header_raw.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            if " 200 " not in status_line:
                raise DistillationError("ERR_TEACHER_HTTP_STATUS", f"UDS teacher error: {status_line}")
            return json.loads(resp_body.decode("utf-8"))
        finally:
            sock.close()

    validate_local_endpoint(url)
    req_obj = urllib.request.Request(
        url,
        data=body_bytes,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req_obj, timeout=timeout) as resp:
            if resp.status != 200:
                raise DistillationError("ERR_TEACHER_HTTP_STATUS", f"HTTP {resp.status} from local teacher")
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            err_body = ""
        raise DistillationError(
            "ERR_TEACHER_HTTP_STATUS",
            f"HTTP {exc.code} from local teacher ({url}): {err_body}",
        ) from exc


def score_batch_local_decisions(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_id: str,
    endpoint_url: str,
    uds_socket: Optional[str] = None,
    ar_template_format: str = "k2_horizon",
    decisions_concurrency: int = 4,
) -> List[Tuple[List[float], List[float], int]]:
    """
    Score a microbatch using local llama.cpp POST /v1/decisions (output_tokens = 0).
    Supports both OpenAPI `{prefix, questions}` (real llama-server-decisions) and
    legacy mock `{prompt, target_tokens, n_predict: 0}`.
    Returns list of `(probs, logits, rationale_output_tokens)` in exact input order.
    """
    assert_teacher_allowed(teacher_id)
    if not records:
        return []

    def _score_one_legacy(rec: Dict[str, Any]) -> Tuple[List[float], List[float], int]:
        prompt = render_teacher_prompt(rec, teacher_id=teacher_id, ar_template_format=ar_template_format)
        allowed = list(rec["allowed_tokens"])
        payload = {
            "prompt": prompt,
            "target_tokens": allowed,
            "n_predict": 0,
            "return_logits": True,
        }
        resp = _http_post_json(endpoint_url, payload, uds_socket=uds_socket)
        branch = resp["branches"][0] if isinstance(resp.get("branches"), list) and resp["branches"] else resp
        t_logits = branch.get("token_logits")
        t_probs = branch.get("token_probs")
        probs, logits = normalize_token_probs_or_fail(
            t_probs if isinstance(t_probs, dict) else None,
            allowed,
            token_logits=t_logits if isinstance(t_logits, dict) else None,
        )
        return (probs, logits, 0)

    def _score_one_openapi(rec: Dict[str, Any]) -> Tuple[List[float], List[float], int]:
        prompt = render_teacher_prompt(rec, teacher_id=teacher_id, ar_template_format=ar_template_format)
        allowed = list(rec["allowed_tokens"])
        rec_id = str(rec.get("id") or "q0")
        payload = {
            "prefix": "",
            "questions": [
                {
                    "id": rec_id,
                    "suffix": prompt,
                    "target_tokens": allowed,
                }
            ],
            "cache_prompt": True,
        }
        resp = _http_post_json(endpoint_url, payload, uds_socket=uds_socket)
        results = resp.get("results")
        if not isinstance(results, list) or not results:
            raise DistillationError("ERR_MISSING_TOKEN_PROBS", "OpenAPI /v1/decisions response missing results[0].")
        item = results[0]
        raw_logits = item.get("raw_logits")
        raw_probs = item.get("probabilities")
        if isinstance(raw_logits, list) and len(raw_logits) == len(allowed):
            t_logits = {tok: float(val) for tok, val in zip(allowed, raw_logits)}
            probs, logits = normalize_token_probs_or_fail(None, allowed, token_logits=t_logits)
            return (probs, logits, 0)
        if isinstance(raw_probs, list) and len(raw_probs) == len(allowed):
            t_probs = {tok: float(val) for tok, val in zip(allowed, raw_probs)}
            probs, logits = normalize_token_probs_or_fail(t_probs, allowed)
            return (probs, logits, 0)
        raise DistillationError("ERR_MISSING_TOKEN_PROBS", "OpenAPI /v1/decisions item missing raw_logits/probabilities.")

    # Auto-detect OpenAPI vs legacy mock using record 0 cleanly
    out: List[Optional[Tuple[List[float], List[float], int]]] = [None] * len(records)
    use_openapi = False
    try:
        out[0] = _score_one_legacy(records[0])
    except DistillationError as exc:
        if exc.code == "ERR_TEACHER_HTTP_STATUS" and "questions" in str(exc):
            use_openapi = True
            out[0] = _score_one_openapi(records[0])
        else:
            raise

    scorer = _score_one_openapi if use_openapi else _score_one_legacy
    if len(records) > 1:
        workers = max(1, int(decisions_concurrency)) if (use_openapi and not uds_socket) else 1
        if workers == 1:
            for idx in range(1, len(records)):
                out[idx] = scorer(records[idx])
        else:
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                future_map = {pool.submit(scorer, records[idx]): idx for idx in range(1, len(records))}
                for fut in concurrent.futures.as_completed(future_map):
                    out[future_map[fut]] = fut.result()

    return [item for item in out if item is not None]


def score_batch_local_vllm(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_id: str,
    endpoint_url: str,
    ar_template_format: str = "k2_horizon",
) -> List[Tuple[List[float], List[float], int]]:
    """
    Score via local loopback OpenAI-compatible vLLM /v1/completions using
    structured_outputs.choice + logprobs=20 (fails closed if any option logprob missing).
    """
    assert_teacher_allowed(teacher_id)
    validate_local_endpoint(endpoint_url)
    target_url = endpoint_url.rstrip("/") + "/v1/completions"
    out: List[Tuple[List[float], List[float], int]] = []
    for rec in records:
        prompt = render_teacher_prompt(rec, teacher_id=teacher_id, ar_template_format=ar_template_format)
        allowed = list(rec["allowed_tokens"])
        if len(allowed) > 20:
            raise DistillationError(
                "ERR_VLLM_LOGPROBS_LIMIT",
                f"vLLM local backend caps top_logprobs at 20, got {len(allowed)} allowed tokens; use hf_transformers or radixBase<=16.",
            )
        payload = {
            "model": teacher_id,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 1.0,
            "logprobs": 20,
            "structured_outputs": {"choice": allowed},
        }
        resp = _http_post_json(target_url, payload)
        choices = resp.get("choices", [])
        if not choices:
            raise DistillationError("ERR_MISSING_TOKEN_PROBS", "vLLM response contained no choices.")
        top_lp_list = (choices[0].get("logprobs") or {}).get("top_logprobs") or []
        if not top_lp_list or not isinstance(top_lp_list[0], dict):
            raise DistillationError("ERR_MISSING_TOKEN_PROBS", "vLLM response missing logprobs.top_logprobs[0].")
        raw_map = {str(k).strip(): float(v) for k, v in top_lp_list[0].items()}
        probs, logits = normalize_token_probs_or_fail(None, allowed, token_logits=raw_map)
        out.append((probs, logits, 0))
    return out


COT_MULTIHOP_FAMILIES = frozenset({
    "oss_bigbench_reasoning",
    "oss_qasc_8choice",
    "oss_legallens_nli",
    "oss_qasper_paper_evidence",
    "oss_pubmedqa_biomed",
    "oss_tydiqa_bilingual_contrast",
    "v63_policy_diff_risk",
    "gcc_arabic_ops_triage",
    "gcc_pdpl_art29_compliance",
    "gcc_zatca_phase2_tlv",
    "gcc_arabic_policy_compliance",
    "oss_api_contract_diff",
    "oss_procurement_sla",
    "oss_rfc_architecture",
})


def select_cot_distillation_indices(
    records: Sequence[Dict[str, Any]],
    *,
    target_count: int = 12_000,
    seed: int = 20261125,
) -> List[int]:
    """
    Select up to `target_count` multi-hop / complex reasoning rows (skipping paired twins,
    short noul complements, and already-populated CoT rows unless explicitly tagged)
    for offline Apache-2.0 pre-answer concise-CoT distillation.
    """
    if target_count <= 0 or not records:
        return []
    flagged_en: List[int] = []
    flagged_ar: List[int] = []
    multihop_en: List[int] = []
    multihop_ar: List[int] = []
    fallback_en: List[int] = []
    fallback_ar: List[int] = []

    for idx, rec in enumerate(records):
        if rec.get("pair_role") in ("complement", "permuted"):
            continue
        if rec.get("radix_stage") is not None:
            continue
        lang = str(rec.get("language", "en"))
        if bool(rec.get("cot_eligible")):
            (flagged_ar if lang == "ar" else flagged_en).append(idx)
            continue
        fam = str(rec.get("source_family") or rec.get("slice") or "")
        if fam in COT_MULTIHOP_FAMILIES or str(rec.get("contrast_flip_type", "")).strip():
            (multihop_ar if lang == "ar" else multihop_en).append(idx)
        elif rec.get("primitive") == "choice" and len(str(rec.get("context_text", ""))) >= 320:
            (fallback_ar if lang == "ar" else fallback_en).append(idx)

    rng = random.Random(seed)
    for bucket in (flagged_en, flagged_ar, multihop_en, multihop_ar, fallback_en, fallback_ar):
        rng.shuffle(bucket)

    if flagged_en or flagged_ar:
        ordered_en = flagged_en + multihop_en + fallback_en
        ordered_ar = flagged_ar + multihop_ar + fallback_ar
    else:
        ordered_en = multihop_en + fallback_en
        ordered_ar = multihop_ar + fallback_ar

    ar_goal = min(len(ordered_ar), max(0, int(round(target_count * 0.30))))
    en_goal = min(len(ordered_en), target_count - ar_goal)
    chosen = ordered_en[:en_goal] + ordered_ar[:ar_goal]
    if len(chosen) < target_count:
        rem = target_count - len(chosen)
        chosen_set = set(chosen)
        for idx in ordered_en + ordered_ar:
            if idx not in chosen_set:
                chosen.append(idx)
                chosen_set.add(idx)
                rem -= 1
                if rem == 0:
                    break
    return sorted(chosen[:target_count])


def build_concise_cot_teacher_prompt(
    record: Dict[str, Any],
    *,
    teacher_id: str,
    ar_template_format: str = "k2_horizon",
    target_tokens: int = 220,
) -> Tuple[str, str]:
    """
    Build `(thought_gen_prompt, answer_prefix_suffix_template)` for pre-answer concise CoT distillation.
    Returns:
      - `thought_prefix`: compiled prompt ending strictly at the teacher's native thought delimiter
      - `answer_closing`: closing delimiter + ending delimiter (`<channel|>Answer: [` or `</ifm|think_fast>الإجابة: [`)
    """
    lang = str(record.get("language", "en"))
    options = [(str(o["token"]), str(o["key"]), str(o["description"])) for o in record["options"]]
    cue = (
        f"\n[Reasoning Target: concise multi-hop trace within ~{target_tokens} tokens citing only decisive facts, ending with final choice token.]"
        if lang != "ar"
        else f"\n[هدف التحليل: استدلال موجز ضمن قرابة {target_tokens} رمزاً يستند إلى الوقائع الحاسمة قبل اختيار الإجابة.]"
    )
    inst_aug = f"{str(record['instructions']).strip()}{cue}"
    if teacher_id == "google/gemma-4-31B-it":
        tpl_fmt = "gemma_turn"
    elif teacher_id == "IFM/Jais-3-32B":
        tpl_fmt = ar_template_format
    else:
        tpl_fmt = DEFAULT_TEACHER_TEMPLATE.get(teacher_id, "raw")
    compiled = bank_builder.compile_prompt_text(
        language=lang,
        question_id=str(record.get("question_id", "decision")),
        domain=record.get("domain"),
        context_text=str(record["context_text"]),
        instructions=inst_aug,
        options=options,
        template_format=tpl_fmt,
    )
    jais_marker = "<ifm|think_fast>\n</ifm|think_fast>"
    j_idx = compiled.rfind(jais_marker)
    if j_idx < 0:
        jais_marker = "<ifm|think_faster>\n</ifm|think_faster>"
        j_idx = compiled.rfind(jais_marker)
    if j_idx >= 0:
        sys_hdr = (
            "<|ifm|im_start|>system\n"
            "أنت محلل قرارات. اكتب استدلالاً موجزاً جداً من ٢ إلى ٣ جمل باللغة العربية فقط يحلل الوقائع الحاسمة، "
            "دون ذكر حرف أو رقم الخيار، ثم أنهِ الإجابة فقط عند الطلب.<|ifm|im_end|>"
        )
        raw_prefix = compiled[:j_idx]
        if "<|ifm|im_start|>user\n" in raw_prefix and "<|ifm|im_start|>system\n" not in raw_prefix:
            raw_prefix = raw_prefix.replace("<|ifm|im_start|>user\n", f"{sys_hdr}<|ifm|im_start|>user\n", 1)
        prefix = f"{raw_prefix}<ifm|think_fast>\n"
        suffix = compiled[j_idx + len(jais_marker) :]
        return prefix, f"</ifm|think_fast>{suffix}"
    marker = "<|channel>thought\n<channel|>"
    m_idx = compiled.rfind(marker)
    if m_idx >= 0:
        prefix = compiled[: m_idx + len("<|channel>thought\n")]
        suffix = compiled[m_idx + len(marker) :]
        return prefix, f"<channel|>{suffix}"
    ending = bank_builder.AR_ENDING_DELIMITER if lang == "ar" else bank_builder.EN_ENDING_DELIMITER
    e_idx = compiled.rfind(ending)
    prefix_body = compiled[:e_idx] if e_idx >= 0 else compiled
    suffix = compiled[e_idx:] if e_idx >= 0 else ending
    return f"{prefix_body}\n<|channel>thought\n", f"<channel|>{suffix}"


def _vllm_post_completion(
    url: str,
    payload: Dict[str, Any],
    *,
    timeout: int = 120,
) -> Dict[str, Any]:
    return _http_post_json(url, payload, timeout=timeout)


def distill_concise_cot_local_vllm(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_id: str,
    endpoint_url: str,
    ar_template_format: str = "k2_horizon",
    cot_max_tokens: int = 256,
    cot_target_tokens: int = 220,
    concurrency: int = 16,
    shard_checkpoint_path: Optional[Path] = None,
    timeout_sec: int = 120,
    option_token_ids: Optional[Dict[str, int]] = None,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any]]:
    """
    Batched concurrent pre-answer `<|channel>thought` concise-CoT distillation over loopback
    OpenAI-compatible vLLM `/v1/completions` (`0` cloud API calls, `0.0 B` WAN egress),
    with gold-answer rejection sampling (`argmax == target_index`) and length-cap filtering.
    """
    teacher_lic = assert_teacher_allowed(teacher_id)
    validate_local_endpoint(endpoint_url)
    target_url = endpoint_url.rstrip("/") + "/v1/completions"

    resumed: Dict[int, Dict[str, Any]] = {}
    if shard_checkpoint_path is not None and shard_checkpoint_path.exists():
        with shard_checkpoint_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if isinstance(obj, dict) and "idx" in obj:
                    resumed[int(obj["idx"])] = obj

    results: List[Optional[Dict[str, Any]]] = [None] * len(records)
    for idx, val in resumed.items():
        if 0 <= idx < len(results):
            if val.get("accepted"):
                results[idx] = {
                    "cot_thought": str(val["cot_thought"]),
                    "cot_thought_tokens": int(val["cot_thought_tokens"]),
                    "cot_teacher_id": teacher_id,
                    "cot_teacher_license": teacher_lic,
                }

    pending = [i for i in range(len(records)) if i not in resumed]
    resolved_token_ids: Dict[str, int] = dict(option_token_ids or {})
    if pending:
        tokenize_url = endpoint_url.rstrip("/") + "/tokenize"
        unique_tokens: List[str] = []
        seen_tokens = set(resolved_token_ids.keys())
        for idx in pending:
            for tok in records[idx].get("allowed_tokens") or []:
                t_str = str(tok)
                if t_str not in seen_tokens:
                    seen_tokens.add(t_str)
                    unique_tokens.append(t_str)
        for tok in unique_tokens:
            try:
                tok_resp = _http_post_json(
                    tokenize_url,
                    {
                        "model": teacher_id,
                        "prompt": tok,
                        "add_special_tokens": False,
                    },
                    timeout=min(10, int(timeout_sec)),
                )
            except Exception:
                break
            tok_ids = tok_resp.get("tokens") if isinstance(tok_resp, dict) else None
            if not isinstance(tok_ids, list):
                break
            if len(tok_ids) == 1:
                resolved_token_ids[tok] = int(tok_ids[0])

    hit_cap_rejected = sum(1 for v in resumed.values() if v.get("hit_cap_rejected"))
    gold_mismatch_rejected = sum(1 for v in resumed.values() if v.get("gold_mismatch_rejected"))
    accepted_count = sum(1 for r in results if r is not None)
    token_sum = sum(int(r["cot_thought_tokens"]) for r in results if r is not None)

    def _process_one(idx: int) -> Tuple[int, Dict[str, Any]]:
        rec = records[idx]
        allowed = [str(t) for t in rec["allowed_tokens"]]
        if len(allowed) > 20:
            return idx, {"idx": idx, "accepted": False, "skipped_k_gt_20": True}
        thought_prefix, answer_closing = build_concise_cot_teacher_prompt(
            rec,
            teacher_id=teacher_id,
            ar_template_format=ar_template_format,
            target_tokens=cot_target_tokens,
        )
        t_low = teacher_id.lower()
        if "jais" in t_low or "ifm" in t_low:
            stop_tokens = [
                "</ifm|think_fast>",
                "<|ifm|im_end|>",
                "الإجابة هي",
                "الإجابة:",
            ]
        else:
            stop_tokens = [
                "<channel|>",
                "<turn|>",
                "<eos>",
            ]
        gen_resp = _vllm_post_completion(
            target_url,
            {
                "model": teacher_id,
                "prompt": thought_prefix,
                "max_tokens": int(cot_max_tokens),
                "temperature": 0.0,
                "top_p": 1.0,
                "stop": stop_tokens,
            },
            timeout=timeout_sec,
        )
        choices = gen_resp.get("choices") or []
        if not choices:
            return idx, {"idx": idx, "accepted": False, "empty_rejected": True}
        ch0 = choices[0]
        raw_thought = str(ch0.get("text", "")).strip()
        cleaned_thought = re.sub(r"</?ifm\|think(?:_faster|_fast)?>", "", raw_thought).strip()
        finish_reason = str(ch0.get("finish_reason", ""))
        usage = gen_resp.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or max(1, math.ceil(len(cleaned_thought) / 4)))
        if not cleaned_thought or finish_reason == "length" or comp_toks >= int(cot_max_tokens):
            return idx, {"idx": idx, "accepted": False, "hit_cap_rejected": True}

        # Pass 2: verify answer token logprobs with thought injected match target_index
        # (omit structured_outputs to avoid vLLM v0.34 XGrammar flat-logprob corruption)
        ans_prompt = f"{thought_prefix}{raw_thought}{answer_closing}"
        ans_payload: Dict[str, Any] = {
            "model": teacher_id,
            "prompt": ans_prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": min(20, max(5, len(allowed))),
        }
        if all(t in resolved_token_ids for t in allowed):
            ans_payload["logprob_token_ids"] = [resolved_token_ids[t] for t in allowed]
        ans_resp = _vllm_post_completion(
            target_url,
            ans_payload,
            timeout=timeout_sec,
        )
        ans_choices = ans_resp.get("choices") or []
        if not ans_choices:
            return idx, {"idx": idx, "accepted": False, "gold_mismatch_rejected": True}
        top_lp = (ans_choices[0].get("logprobs") or {}).get("top_logprobs") or []
        if not top_lp or not isinstance(top_lp[0], dict):
            return idx, {"idx": idx, "accepted": False, "gold_mismatch_rejected": True}
        exact_map = {str(k): float(v) for k, v in top_lp[0].items()}
        raw_map: Dict[str, float] = {}
        for tok in allowed:
            if tok in exact_map:
                raw_map[tok] = exact_map[tok]
            else:
                matches = [v for k, v in exact_map.items() if k.strip() == tok]
                if matches:
                    raw_map[tok] = max(matches)
        gold_tok = allowed[int(rec["target_index"])]
        if gold_tok not in raw_map or not raw_map:
            return idx, {"idx": idx, "accepted": False, "gold_mismatch_rejected": True}
        if len(raw_map) < len(allowed):
            floor_lp = min(raw_map.values()) - 10.0
            for tok in allowed:
                if tok not in raw_map:
                    raw_map[tok] = floor_lp
        probs, _ = normalize_token_probs_or_fail(None, allowed, token_logits=raw_map)
        pred_idx = max(range(len(probs)), key=lambda k: probs[k])
        if pred_idx != int(rec["target_index"]):
            return idx, {"idx": idx, "accepted": False, "gold_mismatch_rejected": True}

        return idx, {
            "idx": idx,
            "accepted": True,
            "cot_thought": cleaned_thought,
            "cot_thought_tokens": max(1, comp_toks),
            "cot_teacher_id": teacher_id,
            "cot_teacher_license": teacher_lic,
        }

    shard_fh = None
    if shard_checkpoint_path is not None:
        shard_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        shard_fh = shard_checkpoint_path.open("a", encoding="utf-8")

    try:
        t_cot_start = time.monotonic()
        done_cot_new = 0
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futures = [pool.submit(_process_one, idx) for idx in pending]
            for fut in as_completed(futures):
                idx, outcome = fut.result()
                done_cot_new += 1
                if shard_fh is not None:
                    shard_fh.write(json.dumps(outcome, ensure_ascii=False) + "\n")
                if outcome.get("accepted"):
                    accepted_count += 1
                    token_sum += int(outcome["cot_thought_tokens"])
                    results[idx] = {
                        "cot_thought": str(outcome["cot_thought"]),
                        "cot_thought_tokens": int(outcome["cot_thought_tokens"]),
                        "cot_teacher_id": teacher_id,
                        "cot_teacher_license": teacher_lic,
                    }
                else:
                    if outcome.get("hit_cap_rejected"):
                        hit_cap_rejected += 1
                    if outcome.get("gold_mismatch_rejected"):
                        gold_mismatch_rejected += 1
                if done_cot_new % 250 == 0 or done_cot_new == len(pending):
                    if shard_fh is not None:
                        shard_fh.flush()
                    elapsed = max(1e-6, time.monotonic() - t_cot_start)
                    rate = done_cot_new / elapsed
                    rem_min = ((len(pending) - done_cot_new) / max(1e-6, rate)) / 60.0
                    print(
                        f"[cot:{teacher_id}] {len(resumed) + done_cot_new}/{len(records)} "
                        f"accepted={accepted_count} hit_cap={hit_cap_rejected} "
                        f"gold_miss={gold_mismatch_rejected} rate={rate:.2f} rec/s ETA={rem_min:.1f}m",
                        file=sys.stderr,
                    )
        if shard_fh is not None:
            shard_fh.flush()
    finally:
        if shard_fh is not None:
            shard_fh.close()

    summary = {
        "teacherId": teacher_id,
        "teacherLicense": teacher_lic,
        "attemptedCount": len(records),
        "acceptedCount": accepted_count,
        "hitCapRejectedCount": hit_cap_rejected,
        "goldMismatchRejectedCount": gold_mismatch_rejected,
        "goldMatchRate": round(accepted_count / max(1, len(records)), 6),
        "meanThoughtTokens": round(token_sum / max(1, accepted_count), 2) if accepted_count else 0.0,
        "targetThoughtTokens": int(cot_target_tokens),
        "maxThoughtTokens": int(cot_max_tokens),
    }
    return results, summary


def distill_concise_cot_dry_run_fixture(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_id: str,
    cot_target_tokens: int = 220,
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any]]:
    """Synthetic $0 dry-run fixture for concise-CoT schema & pipeline testing ONLY."""
    teacher_lic = assert_teacher_allowed(teacher_id)
    out: List[Optional[Dict[str, Any]]] = []
    toks_sum = 0
    for rec in records:
        gold_opt = rec["options"][int(rec["target_index"])]
        lang = str(rec.get("language", "en"))
        if lang == "ar":
            thought = f"بناءً على المعطيات والضوابط الواردة، يتطابق المسار [{gold_opt['token']}] ({gold_opt['key']}) دون تعارض."
        else:
            thought = f"Evaluating decisive evidence clauses isolates option [{gold_opt['token']}] ({gold_opt['key']}) cleanly."
        est_toks = min(cot_target_tokens, max(12, math.ceil(len(thought) / 4)))
        toks_sum += est_toks
        out.append(
            {
                "cot_thought": thought,
                "cot_thought_tokens": est_toks,
                "cot_teacher_id": teacher_id,
                "cot_teacher_license": teacher_lic,
            }
        )
    return out, {
        "teacherId": teacher_id,
        "teacherLicense": teacher_lic,
        "attemptedCount": len(records),
        "acceptedCount": len(records),
        "hitCapRejectedCount": 0,
        "goldMismatchRejectedCount": 0,
        "goldMatchRate": 1.0 if records else 0.0,
        "meanThoughtTokens": round(toks_sum / max(1, len(records)), 2) if records else 0.0,
        "targetThoughtTokens": int(cot_target_tokens),
        "maxThoughtTokens": 256,
    }


def _apply_head_tail_truncation(token_ids: Sequence[int], max_seq_len: int, *, head_ratio: float = 0.65) -> List[int]:
    """Preserve head 65% and tail 35% (keeping Options and Answer: [ intact) when exceeding max_seq_len."""
    if max_seq_len < 16:
        raise ValueError("max_seq_len must be >= 16")
    ids = list(token_ids)
    if len(ids) <= max_seq_len:
        return ids
    head_len = max(1, int(round(max_seq_len * head_ratio)))
    tail_len = max_seq_len - head_len
    if tail_len <= 0:
        return ids[-max_seq_len:]
    return ids[:head_len] + ids[-tail_len:]


def score_batch_hf_transformers(
    records: Sequence[Dict[str, Any]],
    *,
    teacher_id: str,
    model_path_or_id: str,
    revision: Optional[str] = None,
    batch_size: int = 8,
    max_seq_len: int = 6144,
    max_batch_tokens: int = 24576,
    ar_template_format: str = "k2_horizon",
    extract_rationales: bool = False,
    rationale_max_items: int = 0,
    shard_checkpoint_path: Optional[Path] = None,
) -> List[Tuple[List[float], List[float], int, Optional[str]]]:
    """
    Single-pass bf16 forward option-logit distillation via Hugging Face Transformers
    (`output_tokens = 0` on primary soft-prob pass). Imports torch/transformers lazily,
    applies 65%/35% head/tail truncation, uses logits_to_keep=1, sorts by length with
    dynamic token-budget batching, supports shard checkpointing, and clears VRAM on exit.
    """
    assert_teacher_allowed(teacher_id)
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except ImportError as exc:
        raise DistillationError(
            "ERR_MISSING_HF_RUNTIME",
            f"hf_transformers backend requires PyTorch + transformers installed in GPU environment: {exc}",
        ) from exc

    allow_remote_code = teacher_id == "IFM/Jais-3-32B"
    tok_kwargs: Dict[str, Any] = {"trust_remote_code": allow_remote_code}
    if revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id, **tok_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if teacher_id == "google/gemma-4-31B-it":
        turn_ids = tokenizer.encode("<|turn>", add_special_tokens=False)
        if len(turn_ids) != 1:
            raise DistillationError(
                "ERR_TOKENIZER_DELIMITER_SPLIT",
                f"Expected '<|turn>' to map to 1 token on {teacher_id}, got {turn_ids}",
            )

    load_kwargs: Dict[str, Any] = {
        "device_map": "auto",
        "trust_remote_code": allow_remote_code,
    }
    if revision:
        load_kwargs["revision"] = revision

    model = None
    tokenizer_ref = tokenizer
    try:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_path_or_id, dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_path_or_id, torch_dtype=torch.bfloat16, **load_kwargs)
        except ValueError:
            from transformers import AutoModelForImageTextToText  # type: ignore

            try:
                model = AutoModelForImageTextToText.from_pretrained(model_path_or_id, dtype=torch.bfloat16, **load_kwargs)
            except TypeError:
                model = AutoModelForImageTextToText.from_pretrained(model_path_or_id, torch_dtype=torch.bfloat16, **load_kwargs)

        model.eval()
        fwd_params = inspect.signature(model.forward).parameters
        supports_logits_to_keep = "logits_to_keep" in fwd_params

        token_id_cache: Dict[str, int] = {}

        def resolve_single_token_id(ch: str) -> int:
            if ch in token_id_cache:
                return token_id_cache[ch]
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise DistillationError(
                    "ERR_NON_SINGLE_BYTE_TOKEN",
                    f"Teacher '{teacher_id}' tokenizer split single-byte option '{ch}' into {len(ids)} tokens: {ids}",
                )
            token_id_cache[ch] = int(ids[0])
            return int(ids[0])

        # Resume completed shard records if present
        resumed: Dict[int, Tuple[List[float], List[float], int, Optional[str]]] = {}
        if shard_checkpoint_path is not None and shard_checkpoint_path.exists():
            with shard_checkpoint_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    obj = json.loads(s)
                    resumed[int(obj["idx"])] = (
                        list(obj["probs"]),
                        list(obj["logits"]),
                        int(obj.get("rtoks", 0)),
                        obj.get("rtxt"),
                    )
            if resumed:
                print(
                    f"[distill:{teacher_id}] resumed {len(resumed)}/{len(records)} items from {shard_checkpoint_path.name}",
                    file=sys.stderr,
                )

        pending_indices = [i for i in range(len(records)) if i not in resumed]
        # Pre-tokenize with 65%/35% head/tail truncation and sort by length for minimal padding waste
        tokenized_items: List[Tuple[int, str, List[int]]] = []
        for idx in pending_indices:
            p_txt = render_teacher_prompt(records[idx], teacher_id=teacher_id, ar_template_format=ar_template_format)
            t_ids = _apply_head_tail_truncation(tokenizer.encode(p_txt, add_special_tokens=True), max_seq_len)
            tokenized_items.append((idx, p_txt, t_ids))
        tokenized_items.sort(key=lambda x: len(x[2]))

        results: List[Optional[Tuple[List[float], List[float], int, Optional[str]]]] = [None] * len(records)
        for idx, val in resumed.items():
            if 0 <= idx < len(results):
                results[idx] = val

        t_start = time.monotonic()
        done_new = 0
        correct_new = 0
        rationale_done = 0
        pad_id = int(tokenizer.pad_token_id)

        shard_fh = None
        if shard_checkpoint_path is not None:
            shard_checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            shard_fh = shard_checkpoint_path.open("a", encoding="utf-8")

        try:
            pos = 0
            n_pending = len(tokenized_items)
            while pos < n_pending:
                chunk: List[Tuple[int, str, List[int]]] = []
                max_len_in_chunk = 0
                while pos < n_pending and len(chunk) < batch_size:
                    cand = tokenized_items[pos]
                    cand_len = len(cand[2])
                    new_max = max(max_len_in_chunk, cand_len)
                    if chunk and (len(chunk) + 1) * new_max > max_batch_tokens:
                        break
                    chunk.append(cand)
                    max_len_in_chunk = new_max
                    pos += 1

                bsz = len(chunk)
                input_ids = torch.full((bsz, max_len_in_chunk), pad_id, dtype=torch.long, device=model.device)
                attn_mask = torch.zeros((bsz, max_len_in_chunk), dtype=torch.long, device=model.device)
                for b_i, (_, _, seq) in enumerate(chunk):
                    input_ids[b_i, max_len_in_chunk - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=model.device)
                    attn_mask[b_i, max_len_in_chunk - len(seq) :] = 1
                position_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)

                with torch.inference_mode():
                    if supports_logits_to_keep:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            position_ids=position_ids,
                            use_cache=False,
                            logits_to_keep=1,
                        )
                    else:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attn_mask,
                            position_ids=position_ids,
                            use_cache=False,
                        )
                    last_logits = outputs.logits[:, -1, :].float().cpu()

                for b_i, (orig_idx, p_txt, _) in enumerate(chunk):
                    rec = records[orig_idx]
                    allowed = list(rec["allowed_tokens"])
                    row_logits = {tok: float(last_logits[b_i, resolve_single_token_id(tok)].item()) for tok in allowed}
                    probs, logits = normalize_token_probs_or_fail(None, allowed, token_logits=row_logits)
                    pred_idx = max(range(len(probs)), key=lambda k: probs[k])
                    if pred_idx == int(rec["target_index"]):
                        correct_new += 1
                    rationale_text: Optional[str] = None
                    rationale_toks = 0
                    if extract_rationales and rationale_done < rationale_max_items:
                        rationale_done += 1
                        rat_prompt = (
                            f"{p_txt}{allowed[int(rec['target_index'])]}]\n"
                            f"Provide a concise 2-sentence factual justification citing exact policy clauses:"
                        )
                        r_ids = _apply_head_tail_truncation(
                            tokenizer.encode(rat_prompt, add_special_tokens=True), max_seq_len
                        )
                        r_t = torch.tensor([r_ids], dtype=torch.long, device=model.device)
                        with torch.inference_mode():
                            gen = model.generate(input_ids=r_t, max_new_tokens=96, do_sample=False)
                        new_ids = gen[0, r_t.shape[1] :]
                        rationale_toks = int(new_ids.shape[0])
                        rationale_text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()

                    res_tuple = (probs, logits, rationale_toks, rationale_text)
                    results[orig_idx] = res_tuple
                    done_new += 1
                    if shard_fh is not None:
                        shard_fh.write(
                            json.dumps(
                                {
                                    "idx": orig_idx,
                                    "probs": probs,
                                    "logits": logits,
                                    "rtoks": rationale_toks,
                                    "rtxt": rationale_text,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

                if shard_fh is not None and (done_new % 500 < bsz or pos == n_pending):
                    shard_fh.flush()
                if done_new % 500 < bsz or pos == n_pending:
                    elapsed = max(1e-6, time.monotonic() - t_start)
                    rate = done_new / elapsed
                    rem_min = ((n_pending - done_new) / max(1e-6, rate)) / 60.0
                    running_acc = correct_new / max(1, done_new)
                    print(
                        f"[distill:{teacher_id}] {len(resumed) + done_new}/{len(records)} "
                        f"acc={running_acc:.4f} rate={rate:.2f} rec/s ETA={rem_min:.1f}m",
                        file=sys.stderr,
                    )
        finally:
            if shard_fh is not None:
                shard_fh.close()

        return [r for r in results if r is not None]
    finally:
        del model
        del tokenizer_ref
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def score_batch_dry_run_fixture(
    records: Sequence[Dict[str, Any]],
    *,
    seed: int = 20261125,
) -> List[Tuple[List[float], List[float], int]]:
    """
    Synthetic $0 dry-run fixture scoring strictly for pipeline schema & receipt testing.
    Never used for real training; receipt explicitly tags executionMode as DRY_RUN_SYNTHETIC_FIXTURE_NOT_FOR_TRAINING.
    """
    rng = random.Random(seed)
    out: List[Tuple[List[float], List[float], int]] = []
    for rec in records:
        allowed = list(rec["allowed_tokens"])
        k = len(allowed)
        gold = int(rec["target_index"])
        logits = {}
        for j, tok in enumerate(allowed):
            base = 2.15 if j == gold else -0.65
            logits[tok] = base + rng.uniform(-0.25, 0.25)
        probs, norm_logits = normalize_token_probs_or_fail(None, allowed, token_logits=logits)
        out.append((probs, norm_logits, 0))
    return out


# ---------------------------------------------------------------------------
# Teacher Calibration Receipt & 5-Fold OOF Temperature Search (Pure Stdlib)
# ---------------------------------------------------------------------------


def _compute_ece15(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    if not probs_list:
        return 0.0
    bins: List[List[Tuple[float, float]]] = [[] for _ in range(15)]
    for p, y in zip(probs_list, labels):
        conf = max(p)
        pred = max(range(len(p)), key=lambda idx: p[idx])
        acc = 1.0 if pred == y else 0.0
        b = min(14, max(0, int(conf * 15.0)))
        bins[b].append((conf, acc))
    n = len(probs_list)
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return round(ece, 6)


def _compute_brier(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    if not probs_list:
        return 0.0
    total = 0.0
    for p, y in zip(probs_list, labels):
        for k, pk in enumerate(p):
            target = 1.0 if k == y else 0.0
            diff = pk - target
            total += diff * diff
    return round(total / len(probs_list), 6)


def _fit_oof_temperature(logits_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    """5-fold OOF golden-section scalar temperature search minimizing NLL."""
    if len(logits_list) < 10:
        return 1.0

    def eval_nll(log_t: float, indices: Sequence[int]) -> float:
        t = math.exp(log_t)
        loss = 0.0
        for idx in indices:
            row = [x / t for x in logits_list[idx]]
            m = max(row)
            exps = [math.exp(x - m) for x in row]
            z = sum(exps)
            p_y = max(1e-12, exps[labels[idx]] / z)
            loss -= math.log(p_y)
        return loss / max(1, len(indices))

    all_idx = list(range(len(logits_list)))
    fold_temps: List[float] = []
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for fold in range(5):
        train_idx = [i for i in all_idx if i % 5 != fold]
        if not train_idx:
            continue
        lo, hi = -2.0, 2.0
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc = eval_nll(c, train_idx)
        fd = eval_nll(d, train_idx)
        for _ in range(28):
            if fc < fd:
                hi = d
                d = c
                fd = fc
                c = hi - phi * (hi - lo)
                fc = eval_nll(c, train_idx)
            else:
                lo = c
                c = d
                fc = fd
                d = lo + phi * (hi - lo)
                fd = eval_nll(d, train_idx)
        fold_temps.append(math.exp(0.5 * (lo + hi)))
    return round(sum(fold_temps) / max(1, len(fold_temps)), 6)


def compute_teacher_cache_key(
    record: Dict[str, Any],
    *,
    teacher_id: str,
    ar_template_format: str = "k2_horizon",
) -> str:
    """Compute a deterministic SHA-256 key matching rendered teacher prompt + allowed tokens."""
    prompt = render_teacher_prompt(record, teacher_id=teacher_id, ar_template_format=ar_template_format)
    payload = json.dumps(
        {
            "teacher_id": teacher_id,
            "prompt": prompt,
            "allowed_tokens": [str(t) for t in record["allowed_tokens"]],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _open_maybe_gzip(path: Path, mode: str) -> Any:
    if path.suffix == ".gz" or path.name.endswith(".jsonl.gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return path.open(mode, encoding="utf-8")


def export_distilled_cache(
    distilled_path: Path,
    cache_out: Path,
    *,
    ar_template_format: str = "k2_horizon",
) -> Dict[str, Any]:
    """Extract compact SHA-256 keyed teacher probability cache from an existing distilled JSONL."""
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    seen: set[str] = set()
    with _open_maybe_gzip(distilled_path, "r") as fin, _open_maybe_gzip(cache_out, "w") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            t_id = str(rec.get("teacher_id", ""))
            if t_id not in APPROVED_APACHE_TEACHERS:
                continue
            probs = rec.get("teacher_probs")
            logits = rec.get("teacher_logits")
            toks = rec.get("allowed_tokens")
            if not (isinstance(probs, list) and isinstance(logits, list) and isinstance(toks, list) and len(probs) == len(toks)):
                continue
            key = compute_teacher_cache_key(rec, teacher_id=t_id, ar_template_format=ar_template_format)
            if key in seen:
                continue
            seen.add(key)
            cache_entry: Dict[str, Any] = {
                "k": key,
                "t": t_id,
                "lic": str(rec.get("teacher_license", APPROVED_APACHE_TEACHERS[t_id])),
                "n": len(toks),
                "p": probs,
                "l": logits,
            }
            if isinstance(rec.get("cot_thought"), str) and rec["cot_thought"].strip():
                cache_entry["ct"] = str(rec["cot_thought"]).strip()
                cache_entry["ctt"] = int(rec.get("cot_thought_tokens") or max(1, math.ceil(len(cache_entry["ct"]) / 4)))
                cache_entry["cti"] = str(rec.get("cot_teacher_id") or t_id)
                cache_entry["ctl"] = str(rec.get("cot_teacher_license") or cache_entry["lic"])
            fout.write(json.dumps(cache_entry, ensure_ascii=False) + "\n")
            exported += 1
    return {"exportedEntries": exported, "cachePath": str(cache_out)}


def run_distillation(
    *,
    input_path: Path,
    out_path: Path,
    receipt_out: Optional[Path] = None,
    manifest_out: Optional[Path] = None,
    backend: str = "hf_transformers",
    en_teacher: str = "google/gemma-4-31B-it",
    ar_teacher: str = "IFM/Jais-3-32B",
    en_model_path: Optional[str] = None,
    ar_model_path: Optional[str] = None,
    en_revision: Optional[str] = None,
    ar_revision: Optional[str] = None,
    en_url: Optional[str] = None,
    ar_url: Optional[str] = None,
    en_socket: Optional[str] = None,
    ar_socket: Optional[str] = None,
    ar_template_format: str = "k2_horizon",
    batch_size: int = 8,
    max_seq_len: int = 6144,
    max_batch_tokens: int = 24576,
    extract_rationales: bool = False,
    rationale_max_items: int = 0,
    reuse_distilled_cache: Optional[Path] = None,
    decisions_concurrency: int = 4,
    distill_concise_cot: bool = False,
    cot_target_count: int = 12_000,
    cot_max_tokens: int = 256,
    cot_target_tokens: int = 220,
    cot_concurrency: int = 16,
    cot_vllm_url: Optional[str] = None,
    dry_run_fixture: bool = False,
    seed: int = 20261125,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    en_lic = assert_teacher_allowed(en_teacher)
    ar_lic = assert_teacher_allowed(ar_teacher)

    if backend == "dry_run_fixture" and not dry_run_fixture:
        raise DistillationError(
            "ERR_DRY_RUN_FLAG_REQUIRED",
            "backend='dry_run_fixture' requires explicit --dry-run-fixture flag.",
        )

    rows = [obj for _, obj in sv.load_jsonl_records(input_path)]
    if not rows:
        raise DistillationError("ERR_EMPTY_CORPUS", f"Input corpus {input_path} is empty.")

    en_indices = [i for i, r in enumerate(rows) if r.get("language") != "ar"]
    ar_indices = [i for i, r in enumerate(rows) if r.get("language") == "ar"]

    scored: Dict[int, Tuple[List[float], List[float], int, Optional[str], str, str]] = {}

    cache_map: Dict[str, Tuple[List[float], List[float], str, str]] = {}
    cot_cache_map: Dict[str, Dict[str, Any]] = {}
    if reuse_distilled_cache is not None:
        if not reuse_distilled_cache.exists():
            raise FileNotFoundError(f"Distilled cache path not found: {reuse_distilled_cache}")
        with _open_maybe_gzip(reuse_distilled_cache, "r") as cfh:
            for line in cfh:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "k" in obj and "p" in obj and "l" in obj:
                    ckey = str(obj["k"])
                    t_id = str(obj.get("t", ""))
                    t_lic = str(obj.get("lic", APPROVED_APACHE_TEACHERS.get(t_id, "")))
                    probs = [float(x) for x in obj["p"]]
                    logits = [float(x) for x in obj["l"]]
                    if isinstance(obj.get("ct"), str) and obj["ct"].strip():
                        ct_tid = str(obj.get("cti", t_id))
                        if ct_tid in APPROVED_APACHE_TEACHERS:
                            cot_cache_map[ckey] = {
                                "cot_thought": str(obj["ct"]).strip(),
                                "cot_thought_tokens": int(obj.get("ctt") or 1),
                                "cot_teacher_id": ct_tid,
                                "cot_teacher_license": str(obj.get("ctl", APPROVED_APACHE_TEACHERS[ct_tid])),
                            }
                else:
                    t_id = str(obj.get("teacher_id", ""))
                    if t_id not in APPROVED_APACHE_TEACHERS or not isinstance(obj.get("teacher_probs"), list):
                        continue
                    ckey = compute_teacher_cache_key(obj, teacher_id=t_id, ar_template_format=ar_template_format)
                    t_lic = str(obj.get("teacher_license", APPROVED_APACHE_TEACHERS[t_id]))
                    probs = [float(x) for x in obj["teacher_probs"]]
                    logits = [float(x) for x in obj["teacher_logits"]]
                    if isinstance(obj.get("cot_thought"), str) and obj["cot_thought"].strip():
                        ct_tid = str(obj.get("cot_teacher_id", t_id))
                        if ct_tid in APPROVED_APACHE_TEACHERS:
                            cot_cache_map[ckey] = {
                                "cot_thought": str(obj["cot_thought"]).strip(),
                                "cot_thought_tokens": int(obj.get("cot_thought_tokens") or 1),
                                "cot_teacher_id": ct_tid,
                                "cot_teacher_license": str(obj.get("cot_teacher_license", APPROVED_APACHE_TEACHERS[ct_tid])),
                            }
                if t_id in APPROVED_APACHE_TEACHERS:
                    cache_map[ckey] = (probs, logits, t_id, t_lic)

    pending_en: List[int] = []
    pending_ar: List[int] = []
    cache_hits = 0
    for idx in en_indices:
        hit = None
        if cache_map:
            ckey = compute_teacher_cache_key(rows[idx], teacher_id=en_teacher, ar_template_format=ar_template_format)
            hit = cache_map.get(ckey)
        if hit is not None and len(hit[0]) == len(rows[idx]["allowed_tokens"]):
            scored[idx] = (hit[0], hit[1], 0, None, hit[2], hit[3])
            cache_hits += 1
        else:
            pending_en.append(idx)

    for idx in ar_indices:
        hit = None
        if cache_map:
            ckey = compute_teacher_cache_key(rows[idx], teacher_id=ar_teacher, ar_template_format=ar_template_format)
            hit = cache_map.get(ckey)
        if hit is not None and len(hit[0]) == len(rows[idx]["allowed_tokens"]):
            scored[idx] = (hit[0], hit[1], 0, None, hit[2], hit[3])
            cache_hits += 1
        else:
            pending_ar.append(idx)

    def dispatch_shard(
        indices: Sequence[int],
        teacher_id: str,
        teacher_lic: str,
        model_path: Optional[str],
        revision: Optional[str],
        url: Optional[str],
        sock_path: Optional[str],
        shard_tag: str,
    ) -> None:
        if not indices:
            return
        shard_rows = [rows[i] for i in indices]
        if backend == "dry_run_fixture":
            res = score_batch_dry_run_fixture(shard_rows, seed=seed + (1 if teacher_id == ar_teacher else 0))
            for idx, (probs, logits, rtoks) in zip(indices, res):
                scored[idx] = (probs, logits, rtoks, None, teacher_id, teacher_lic)
        elif backend == "local_llama_decisions":
            if not url and not sock_path:
                raise DistillationError("ERR_MISSING_ENDPOINT", f"Missing --en-url/--ar-url or socket for {teacher_id}")
            res = score_batch_local_decisions(
                shard_rows,
                teacher_id=teacher_id,
                endpoint_url=url or "http://127.0.0.1:0/v1/decisions",
                uds_socket=sock_path,
                ar_template_format=ar_template_format,
                decisions_concurrency=decisions_concurrency,
            )
            for idx, (probs, logits, rtoks) in zip(indices, res):
                scored[idx] = (probs, logits, rtoks, None, teacher_id, teacher_lic)
        elif backend == "local_vllm":
            if not url:
                raise DistillationError("ERR_MISSING_ENDPOINT", f"Missing --en-url/--ar-url for vLLM {teacher_id}")
            res = score_batch_local_vllm(
                shard_rows,
                teacher_id=teacher_id,
                endpoint_url=url,
                ar_template_format=ar_template_format,
            )
            for idx, (probs, logits, rtoks) in zip(indices, res):
                scored[idx] = (probs, logits, rtoks, None, teacher_id, teacher_lic)
        elif backend == "hf_transformers":
            ckpt_path = out_path.parent / f"{out_path.name}.shard_{shard_tag}.jsonl"
            res_hf = score_batch_hf_transformers(
                shard_rows,
                teacher_id=teacher_id,
                model_path_or_id=model_path or teacher_id,
                revision=revision,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                max_batch_tokens=max_batch_tokens,
                ar_template_format=ar_template_format,
                extract_rationales=extract_rationales,
                rationale_max_items=rationale_max_items,
                shard_checkpoint_path=ckpt_path,
            )
            for idx, (probs, logits, rtoks, rtxt) in zip(indices, res_hf):
                scored[idx] = (probs, logits, rtoks, rtxt, teacher_id, teacher_lic)
        else:
            raise DistillationError("ERR_UNSUPPORTED_BACKEND", f"Unsupported backend '{backend}'")

    # Sequential shard execution keeps 80GB VRAM safe for 31B/32B bf16 teachers (scoring only cache misses)
    dispatch_shard(pending_en, en_teacher, en_lic, en_model_path, en_revision, en_url, en_socket, "en")
    dispatch_shard(pending_ar, ar_teacher, ar_lic, ar_model_path, ar_revision, ar_url, ar_socket, "ar")

    cot_by_idx: Dict[int, Dict[str, Any]] = {}
    cot_cache_hits = 0
    cot_distill_summary: Optional[Dict[str, Any]] = None
    if distill_concise_cot:
        selected_cot = select_cot_distillation_indices(rows, target_count=cot_target_count, seed=seed)
        pending_cot_en: List[int] = []
        pending_cot_ar: List[int] = []
        for idx in selected_cot:
            rec = rows[idx]
            assigned_t = ar_teacher if rec.get("language") == "ar" else en_teacher
            ckey = compute_teacher_cache_key(rec, teacher_id=assigned_t, ar_template_format=ar_template_format)
            if isinstance(rec.get("cot_thought"), str) and rec["cot_thought"].strip():
                t_used = str(rec.get("cot_teacher_id") or assigned_t)
                cot_by_idx[idx] = {
                    "cot_thought": str(rec["cot_thought"]).strip(),
                    "cot_thought_tokens": int(rec.get("cot_thought_tokens") or 1),
                    "cot_teacher_id": t_used,
                    "cot_teacher_license": str(rec.get("cot_teacher_license") or APPROVED_APACHE_TEACHERS.get(t_used, "Apache-2.0")),
                }
                cot_cache_hits += 1
            elif ckey in cot_cache_map:
                cot_by_idx[idx] = cot_cache_map[ckey]
                cot_cache_hits += 1
            elif rec.get("language") == "ar":
                pending_cot_ar.append(idx)
            else:
                pending_cot_en.append(idx)

        cot_shards: List[Dict[str, Any]] = []
        for shard_tag, p_idxs, t_id, shard_url in (
            ("en", pending_cot_en, en_teacher, cot_vllm_url or en_url),
            ("ar", pending_cot_ar, ar_teacher, cot_vllm_url or ar_url),
        ):
            if not p_idxs:
                continue
            p_rows = [rows[i] for i in p_idxs]
            if backend == "dry_run_fixture":
                c_res, c_sum = distill_concise_cot_dry_run_fixture(
                    p_rows,
                    teacher_id=t_id,
                    cot_target_tokens=cot_target_tokens,
                )
            elif shard_url:
                c_res, c_sum = distill_concise_cot_local_vllm(
                    p_rows,
                    teacher_id=t_id,
                    endpoint_url=shard_url,
                    ar_template_format=ar_template_format,
                    cot_max_tokens=cot_max_tokens,
                    cot_target_tokens=cot_target_tokens,
                    concurrency=cot_concurrency,
                    shard_checkpoint_path=out_path.parent / f"{out_path.name}.cot_shard_{shard_tag}.jsonl",
                )
            else:
                raise DistillationError(
                    "ERR_MISSING_ENDPOINT",
                    f"Concise-CoT distillation requires loopback local vLLM URL (--cot-vllm-url / --en-url / --ar-url) for {t_id}",
                )
            cot_shards.append(c_sum)
            for idx_orig, c_obj in zip(p_idxs, c_res):
                if c_obj is not None:
                    cot_by_idx[idx_orig] = c_obj

        accepted_toks = [int(v["cot_thought_tokens"]) for v in cot_by_idx.values()]
        cot_distill_summary = {
            "enabled": True,
            "targetCount": len(selected_cot),
            "cacheHits": cot_cache_hits,
            "acceptedCount": len(cot_by_idx),
            "meanThoughtTokens": round(sum(accepted_toks) / max(1, len(accepted_toks)), 2) if accepted_toks else 0.0,
            "targetThoughtTokens": int(cot_target_tokens),
            "maxThoughtTokens": int(cot_max_tokens),
            "shards": cot_shards,
            "cloudApiCalls": 0,
            "wanEgressBytes": 0,
        }

    distilled_rows: List[Dict[str, Any]] = []
    all_probs: List[List[float]] = []
    all_logits: List[List[float]] = []
    all_labels: List[int] = []
    en_probs: List[List[float]] = []
    en_labels: List[int] = []
    ar_probs: List[List[float]] = []
    ar_labels: List[int] = []
    contrast_preds: Dict[str, List[Tuple[int, int]]] = {}
    rationale_tokens_total = 0

    for idx, rec in enumerate(rows):
        probs, logits, rtoks, rtxt, t_id, t_lic = scored[idx]
        gold = int(rec["target_index"])
        pred = max(range(len(probs)), key=lambda k: probs[k])
        out_rec = dict(rec)
        out_rec["teacher_id"] = t_id
        out_rec["teacher_license"] = t_lic
        out_rec["teacher_probs"] = probs
        out_rec["teacher_logits"] = logits
        out_rec["teacher_output_tokens"] = 0
        if rtxt is not None:
            out_rec["teacher_rationale"] = rtxt
            out_rec["rationale_output_tokens"] = rtoks
            rationale_tokens_total += rtoks
        if idx in cot_by_idx:
            out_rec.update(cot_by_idx[idx])
        distilled_rows.append(out_rec)

        all_probs.append(probs)
        all_logits.append(logits)
        all_labels.append(gold)
        if rec.get("language") == "ar":
            ar_probs.append(probs)
            ar_labels.append(gold)
        else:
            en_probs.append(probs)
            en_labels.append(gold)

        cid = rec.get("contrast_pair_id")
        if isinstance(cid, str) and cid:
            contrast_preds.setdefault(cid, []).append((pred, gold))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in distilled_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    ok_schema, val_summary, val_errors = sv.validate_training_corpus(out_path, require_split_group=True)
    if not ok_schema:
        raise DistillationError("ERR_DISTILLED_SCHEMA_INVALID", "; ".join(val_errors[:5]))

    acc_all = sum(1 for p, y in zip(all_probs, all_labels) if max(range(len(p)), key=lambda k: p[k]) == y) / len(all_probs)
    acc_en = sum(1 for p, y in zip(en_probs, en_labels) if max(range(len(p)), key=lambda k: p[k]) == y) / max(1, len(en_probs))
    acc_ar = sum(1 for p, y in zip(ar_probs, ar_labels) if max(range(len(p)), key=lambda k: p[k]) == y) / max(1, len(ar_probs))
    mean_entropy = sum(-sum(pk * math.log(max(pk, 1e-12)) for pk in p) for p in all_probs) / len(all_probs)

    valid_pairs = [pair for pair in contrast_preds.values() if len(pair) == 2]
    flip_consistent = sum(1 for (p0, y0), (p1, y1) in valid_pairs if p0 == y0 and p1 == y1 and p0 != p1)
    flip_rate = round(flip_consistent / len(valid_pairs), 6) if valid_pairs else None

    input_sha = fw.sha256_file(input_path)
    out_sha = fw.sha256_file(out_path)
    Path(f"{out_path}.sha256").write_text(f"{out_sha}  {out_path.name}\n", encoding="utf-8")

    exec_mode = "DRY_RUN_SYNTHETIC_FIXTURE_NOT_FOR_TRAINING" if backend == "dry_run_fixture" else "OFFLINE_APACHE2_TEACHER_DISTILLATION"

    receipt = {
        "schemaVersion": 1,
        "executionMode": exec_mode,
        "backend": backend,
        "teachers": {
            "en": {"modelId": en_teacher, "license": en_lic, "count": len(en_indices)},
            "ar": {"modelId": ar_teacher, "license": ar_lic, "count": len(ar_indices)},
        },
        "cloudApiCalls": 0,
        "wanEgressBytes": 0,
        "outputTokensTotal": 0,
        "rationaleOutputTokensTotal": rationale_tokens_total,
        "totalRecords": len(distilled_rows),
        "cacheHits": cache_hits,
        "newlyScored": len(distilled_rows) - cache_hits,
        "teacherAccuracy": round(acc_all, 6),
        "teacherAccuracyEn": round(acc_en, 6),
        "teacherAccuracyAr": round(acc_ar, 6),
        "teacherEce15": _compute_ece15(all_probs, all_labels),
        "teacherEce15En": _compute_ece15(en_probs, en_labels),
        "teacherEce15Ar": _compute_ece15(ar_probs, ar_labels),
        "teacherBrier": _compute_brier(all_probs, all_labels),
        "teacherMeanEntropy": round(mean_entropy, 6),
        "recommendedTeacherTemperature": _fit_oof_temperature(all_logits, all_labels),
        "contrastPairCount": len(valid_pairs),
        "contrastFlipConsistencyRate": flip_rate,
        "cotDistillation": cot_distill_summary,
        "inputCorpusSha256": input_sha,
        "distilledCorpusSha256": out_sha,
    }
    canonical_receipt = json.dumps(receipt, sort_keys=True).encode("utf-8")
    receipt["receiptSha256"] = hashlib.sha256(canonical_receipt).hexdigest()

    if receipt_out is not None:
        receipt_out.parent.mkdir(parents=True, exist_ok=True)
        receipt_out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        r_sha = fw.sha256_file(receipt_out)
        Path(f"{receipt_out}.sha256").write_text(f"{r_sha}  {receipt_out.name}\n", encoding="utf-8")

    manifest = {
        "schemaVersion": 1,
        "corpusName": "J-DecisionBank-AR-EN-150K-Distilled",
        "executionMode": exec_mode,
        "provenanceLicense": "Apache-2.0",
        "cloudApiCalls": 0,
        "wanEgressBytes": 0,
        "totalRecords": len(distilled_rows),
        "inputCorpusSha256": input_sha,
        "distilledCorpusSha256": out_sha,
        "receiptSha256": receipt["receiptSha256"],
        "schemaValidationSummary": val_summary,
    }
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        m_sha = fw.sha256_file(manifest_out)
        Path(f"{manifest_out}.sha256").write_text(f"{m_sha}  {manifest_out.name}\n", encoding="utf-8")

    return receipt, manifest


def build_cloud_plan_text() -> str:
    return json.dumps(
        {
            "wave": "3.4a",
            "gpuSpec": "1x H100-80GB SXM (Wave 3.4a batched delta KD + 12K concise-CoT via local loopback vLLM)",
            "estimatedDurationHours": "0.5 - 1.0h delta KD + concise-CoT via batched local vLLM",
            "estimatedCloudCostUsd": "$2 - $5 delta distillation inside Wave 3.4a gate",
            "cloudApiSpendUsd": "$0.00 (0 OpenAI/Gemini/Claude calls, Apache-2.0 31B/32B teachers only)",
            "commands": [
                "python3 training/distill_offline_teachers.py --input .j-decision/datasets/j-decisionbank-150k-v6.jsonl --out .j-decision/datasets/j-decisionbank-150k-v6-distilled.jsonl --receipt-out .j-decision/datasets/v6-distillation-receipt.json --manifest-out .j-decision/datasets/v6-distilled-manifest.json --backend local_vllm --en-teacher google/gemma-4-31B-it --ar-teacher IFM/Jais-3-32B --en-url http://127.0.0.1:8000 --ar-url http://127.0.0.1:8001 --reuse-distilled-cache .j-decision/datasets/j-decisionbank-150k-v5.jsonl --distill-concise-cot --cot-target-count 12000 --cot-max-tokens 256 --cot-target-tokens 220 --cot-concurrency 16",
            ],
        },
        indent=2,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J-Decision Wave 3.2 Offline Apache-2.0 Teacher Distillation Runner.")
    parser.add_argument("--plan-cloud-run", action="store_true", help="Print 1x H100/A100-80GB execution plan and exit")
    parser.add_argument("--input", type=Path, default=None, help="Input corpus JSONL")
    parser.add_argument("--out", type=Path, default=None, help="Distilled output JSONL")
    parser.add_argument("--receipt-out", type=Path, default=None)
    parser.add_argument("--manifest-out", type=Path, default=None)
    parser.add_argument(
        "--backend",
        choices=("hf_transformers", "local_llama_decisions", "local_vllm", "dry_run_fixture"),
        default="hf_transformers",
    )
    parser.add_argument("--en-teacher", type=str, default="google/gemma-4-31B-it")
    parser.add_argument("--ar-teacher", type=str, default="IFM/Jais-3-32B")
    parser.add_argument("--en-model-path", type=str, default=None)
    parser.add_argument("--ar-model-path", type=str, default=None)
    parser.add_argument("--en-revision", type=str, default=None)
    parser.add_argument("--ar-revision", type=str, default=None)
    parser.add_argument("--en-url", type=str, default=None)
    parser.add_argument("--ar-url", type=str, default=None)
    parser.add_argument("--en-socket", type=str, default=None)
    parser.add_argument("--ar-socket", type=str, default=None)
    parser.add_argument("--ar-template-format", choices=("raw", "k2_horizon", "chatml"), default="k2_horizon")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=6144)
    parser.add_argument("--max-batch-tokens", type=int, default=24576)
    parser.add_argument("--extract-rationales", action="store_true")
    parser.add_argument("--rationale-max-items", type=int, default=0)
    parser.add_argument(
        "--reuse-distilled-cache",
        type=Path,
        default=None,
        help="Optional prior distilled JSONL(.gz) or exported compact cache; exact prompt+teacher matches skip GPU scoring.",
    )
    parser.add_argument(
        "--export-cache",
        type=Path,
        default=None,
        help="Extract a compact gzipped teacher probability cache from an existing distilled JSONL and exit.",
    )
    parser.add_argument("--cache-out", type=Path, default=None, help="Output path for --export-cache")
    parser.add_argument("--distill-concise-cot", action="store_true", help="Enable offline local-vLLM pre-answer concise-CoT distillation.")
    parser.add_argument("--cot-target-count", type=int, default=12_000, help="Target concise-CoT multi-hop rows (default 12000).")
    parser.add_argument("--cot-max-tokens", type=int, default=256, help="Max generation cap per CoT trace (default 256).")
    parser.add_argument("--cot-target-tokens", type=int, default=220, help="Prompted target concise-CoT budget (default 220).")
    parser.add_argument("--cot-concurrency", type=int, default=16, help="Concurrent worker count for loopback vLLM CoT calls.")
    parser.add_argument("--decisions-concurrency", type=int, default=4, help="Concurrent worker count for OpenAPI /v1/decisions HTTP calls.")
    parser.add_argument("--cot-vllm-url", type=str, default=None, help="Loopback local vLLM base URL override for concise-CoT.")
    parser.add_argument("--dry-run-fixture", action="store_true")
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args(argv)

    if args.plan_cloud_run:
        print(build_cloud_plan_text())
        return 0

    if args.export_cache is not None:
        if args.cache_out is None:
            print("--cache-out is required with --export-cache.", file=sys.stderr)
            return 2
        res = export_distilled_cache(
            args.export_cache,
            args.cache_out,
            ar_template_format=args.ar_template_format,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.input is None or args.out is None:
        print("--input and --out are required unless --plan-cloud-run or --export-cache is specified.", file=sys.stderr)
        return 2

    receipt, _ = run_distillation(
        input_path=args.input,
        out_path=args.out,
        receipt_out=args.receipt_out,
        manifest_out=args.manifest_out,
        backend=args.backend,
        en_teacher=args.en_teacher,
        ar_teacher=args.ar_teacher,
        en_model_path=args.en_model_path,
        ar_model_path=args.ar_model_path,
        en_revision=args.en_revision,
        ar_revision=args.ar_revision,
        en_url=args.en_url,
        ar_url=args.ar_url,
        en_socket=args.en_socket,
        ar_socket=args.ar_socket,
        ar_template_format=args.ar_template_format,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        max_batch_tokens=args.max_batch_tokens,
        extract_rationales=args.extract_rationales,
        rationale_max_items=args.rationale_max_items,
        reuse_distilled_cache=args.reuse_distilled_cache,
        decisions_concurrency=int(args.decisions_concurrency),
        distill_concise_cot=bool(args.distill_concise_cot),
        cot_target_count=int(args.cot_target_count),
        cot_max_tokens=int(args.cot_max_tokens),
        cot_target_tokens=int(args.cot_target_tokens),
        cot_concurrency=int(args.cot_concurrency),
        cot_vllm_url=args.cot_vllm_url,
        dry_run_fixture=args.dry_run_fixture,
        seed=args.seed,
    )
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
