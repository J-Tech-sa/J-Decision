#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Offline Calibrator & Split Conformal Fitter (stdlib only).

Fits 5-fold stratified hierarchical temperature scaling (stratum -> language -> global)
and Split Conformal quantiles (LAC / RAPS) from calibration JSONL logits, emitting
TypeScript-compatible `schemaVersion: 1` artifacts with canonical SHA-256 digests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_LANGUAGES = {"en", "ar"}
VALID_QUESTION_TYPES = {"noul", "choice", "score"}
VALID_HIERARCHICAL_PARENTS = {"language", "primitive_cardinality"}
VALID_OBJECTIVES = {"nll", "nll_brier"}
VALID_SELECTION_METRICS = {"nll", "brier", "nll_brier"}
VALID_AUROC_GUARD_MODES = {"fold_oof", "oof", "deployed"}
CONFORMAL_CARDINALITY_BUCKETS = ("k2", "k3_8", "score_k5", "k9_plus")

MIN_ALLOWED_TEMPERATURE: float = 0.15
LOW_TEMP_MIN_L2_LAMBDA: float = 1e-2
CALIBRATION_OOF_L2_GRID: Tuple[float, ...] = (1e-4, 1e-3, 1e-2)
CALIBRATION_OOF_LOW_TEMP_L2_GRID: Tuple[float, ...] = (1e-2, 5e-2, 1e-1)
CALIBRATION_OOF_HPS_GRID: Tuple[int, ...] = (0, 4, 16, 48)
CALIBRATION_OOF_MAX_AUROC_DROP: float = 0.005

DEFAULT_LTT_CONFIDENCE_GRID: Tuple[float, ...] = (
    0.0, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.985, 0.99,
    0.995, 0.998, 0.999,
)

_LANCZOS_COEFFS: Tuple[float, ...] = (
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
)


def _log_gamma(z: float) -> float:
    if z < 0.5:
        return math.log(math.pi / math.sin(math.pi * z)) - _log_gamma(1.0 - z)
    shifted = z - 1.0
    x = _LANCZOS_COEFFS[0]
    for i in range(1, len(_LANCZOS_COEFFS)):
        x += _LANCZOS_COEFFS[i] / (shifted + i)
    t = shifted + 7.5
    return 0.5 * math.log(2.0 * math.pi) + (shifted + 0.5) * math.log(t) - t + math.log(x)


def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - (qab * x) / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = (m * (b - m) * x) / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-300:
            d = 1e-300
        c = 1.0 + aa / c
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-14:
            break
    return h


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(_log_gamma(a + b) - _log_gamma(a) - _log_gamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return (bt * _betacf(a, b, x)) / a
    return 1.0 - (bt * _betacf(b, a, 1.0 - x)) / b


def _invert_regularized_beta(target_p: float, a: float, b: float) -> float:
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _regularized_incomplete_beta(mid, a, b) < target_p:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-14:
            break
    return 0.5 * (lo + hi)


def compute_clopper_pearson_upper_error_bound(errors: int, total: int, delta: float = 0.10) -> float:
    if total == 0 or errors >= total:
        return 1.0
    if errors == 0:
        return 1.0 - math.pow(delta, 1.0 / total)
    return _invert_regularized_beta(1.0 - delta, errors + 1.0, total - errors)


def fit_bonferroni_min_zero_error_samples(
    max_error: float,
    delta: float = 0.10,
    grid_size: int = len(DEFAULT_LTT_CONFIDENCE_GRID),
) -> int:
    if not isinstance(grid_size, int) or isinstance(grid_size, bool) or grid_size < 1:
        raise ValueError(f"grid_size must be integer >= 1 (got {grid_size})")
    return math.ceil(math.log(delta / grid_size) / math.log(1.0 - max_error))


def eval_single_hypothesis_min_zero_error_samples(
    max_error: float,
    delta: float = 0.10,
) -> int:
    return math.ceil(math.log(delta) / math.log(1.0 - max_error))


def fit_selective_threshold_for_max_error(
    samples: Sequence[Tuple[float, bool]],
    max_error: float,
    delta: float = 0.10,
) -> float:
    grid = DEFAULT_LTT_CONFIDENCE_GRID
    alpha_eff = delta / len(grid)
    min_zero_error_samples = fit_bonferroni_min_zero_error_samples(max_error, delta, len(grid))
    total_count = len(samples)
    if total_count < min_zero_error_samples:
        return math.inf

    bucket_counts = [0] * len(grid)
    bucket_errors = [0] * len(grid)
    grid_min = grid[0]
    for conf, is_correct in samples:
        if conf < grid_min:
            continue
        lo = 0
        hi = len(grid) - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if grid[mid] <= conf:
                lo = mid
            else:
                hi = mid - 1
        bucket_counts[lo] += 1
        if not is_correct:
            bucket_errors[lo] += 1

    cum_accepted = 0
    cum_errors = 0
    best_threshold = math.inf
    best_accepted = 0
    for g in range(len(grid) - 1, -1, -1):
        cum_accepted += bucket_counts[g]
        cum_errors += bucket_errors[g]
        if cum_accepted >= min_zero_error_samples and (alpha_eff > 0.5 or (cum_errors / cum_accepted) < max_error):
            ucb = compute_clopper_pearson_upper_error_bound(cum_errors, cum_accepted, alpha_eff)
            if ucb <= max_error and cum_accepted > best_accepted:
                best_threshold = grid[g]
                best_accepted = cum_accepted
    return best_threshold


def get_conformal_cardinality_bucket(num_classes: int, question_type: Optional[str] = None) -> str:
    if not isinstance(num_classes, int) or isinstance(num_classes, bool) or num_classes < 2:
        raise ValueError(f"Cardinality bucket requires integer num_classes >= 2 (got {num_classes!r}).")
    if question_type == "score" and num_classes == 5:
        return "score_k5"
    if num_classes == 2:
        return "k2"
    if num_classes <= 8:
        return "k3_8"
    return "k9_plus"


def format_js_float(value: float) -> str:
    if not math.isfinite(value):
        return json.dumps("Infinity" if value > 0 else ("-Infinity" if value < 0 else "NaN"))
    if value == 0.0:
        return "0"
    if value.is_integer() and abs(value) < 1e21:
        return str(int(value))
    s = repr(value)
    if "e" not in s and "E" not in s:
        return s
    neg = s.startswith("-")
    body = s[1:] if neg else s
    m_part, e_part = body.lower().split("e")
    exp = int(e_part)
    digits = m_part.replace(".", "")
    dot_pos = m_part.index(".") if "." in m_part else len(m_part)
    dec_pos = dot_pos + exp
    exp_norm = dec_pos - 1
    if -6 <= exp_norm < 21:
        if dec_pos <= 0:
            num_str = "0." + ("0" * (-dec_pos)) + digits
        elif dec_pos >= len(digits):
            num_str = digits + ("0" * (dec_pos - len(digits)))
        else:
            num_str = digits[:dec_pos] + "." + digits[dec_pos:]
        return ("-" if neg else "") + num_str
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    e_sign = "+" if exp_norm >= 0 else "-"
    return f"{'-' if neg else ''}{mantissa}e{e_sign}{abs(exp_norm)}"


def canonicalize_json_js(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format_js_float(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join("null" if item is None else canonicalize_json_js(item) for item in value) + "]"
    if isinstance(value, dict):
        items = [
            f"{json.dumps(str(k), ensure_ascii=False)}:{canonicalize_json_js(value[k])}"
            for k in sorted(value.keys())
            if value[k] is not None
        ]
        return "{" + ",".join(items) + "}"
    return json.dumps(str(value), ensure_ascii=False)


def compute_canonical_sha256(payload: Dict[str, Any]) -> str:
    canonical = canonicalize_json_js(payload)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def log_sum_exp(logits: Sequence[float]) -> float:
    m = max(logits)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in logits if math.isfinite(v)))


def softmax(logits: Sequence[float]) -> List[float]:
    lse = log_sum_exp(logits)
    exps = [0.0 if v == -math.inf else math.exp(v - lse) for v in logits]
    s = sum(exps)
    return [p / s for p in exps]


def apply_prior_debiasing(logits: Sequence[float], prior_logits: Sequence[float], alpha: float = 1.0) -> List[float]:
    mean_prior = sum(prior_logits) / len(prior_logits)
    return [z - alpha * (p - mean_prior) for z, p in zip(logits, prior_logits)]


def compute_ece(probs_list: Sequence[Sequence[float]], labels: Sequence[int], num_bins: int = 15) -> float:
    n = len(probs_list)
    if n == 0:
        return 0.0
    bins: List[List[Tuple[float, int]]] = [[] for _ in range(num_bins)]
    for probs, label in zip(probs_list, labels):
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = min(1.0, max(0.0, probs[best_idx]))
        correct = 1 if best_idx == label else 0
        b = min(num_bins - 1, max(0, int(math.floor(conf * num_bins))))
        bins[b].append((conf, correct))
    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(c for c, _ in bucket) / len(bucket)
        avg_acc = sum(a for _, a in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_adaptive_ece(probs_list: Sequence[Sequence[float]], labels: Sequence[int], num_bins: int = 15) -> float:
    n = len(probs_list)
    if n == 0:
        return 0.0
    rows: List[Tuple[float, int]] = []
    for probs, label in zip(probs_list, labels):
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        conf = min(1.0, max(0.0, probs[best_idx]))
        rows.append((conf, 1 if best_idx == label else 0))
    rows.sort(key=lambda r: r[0])
    effective_bins = min(num_bins, n)
    adaptive_ece = 0.0
    for b in range(effective_bins):
        start = (b * n) // effective_bins
        end = ((b + 1) * n) // effective_bins
        count = end - start
        if count <= 0:
            continue
        sum_conf = sum(rows[i][0] for i in range(start, end))
        sum_acc = sum(rows[i][1] for i in range(start, end))
        adaptive_ece += (count / n) * abs(sum_acc / count - sum_conf / count)
    return adaptive_ece


def compute_mean_nll(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    if not probs_list:
        raise ValueError("probs_list must be non-empty.")
    total = 0.0
    for probs, label in zip(probs_list, labels):
        total -= math.log(max(1e-12, probs[label]))
    return total / len(probs_list)


def compute_brier_score(probs_list: Sequence[Sequence[float]], labels: Sequence[int]) -> float:
    if not probs_list:
        raise ValueError("probs_list must be non-empty.")
    total = 0.0
    for probs, label in zip(probs_list, labels):
        for k_idx, p_val in enumerate(probs):
            diff = p_val - (1.0 if k_idx == label else 0.0)
            total += diff * diff
    return total / len(probs_list)


def compute_binary_auroc(positive_scores: Sequence[float], labels: Sequence[int]) -> float:
    if not positive_scores or len(positive_scores) != len(labels):
        raise ValueError("positive_scores and labels must be non-empty and equal length.")
    pairs: List[Tuple[float, bool]] = []
    pos_count = 0
    neg_count = 0
    for score, lbl in zip(positive_scores, labels):
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score: {score}")
        is_pos = bool(lbl == 1 or lbl is True)
        if is_pos:
            pos_count += 1
        else:
            neg_count += 1
        pairs.append((float(score), is_pos))
    if pos_count == 0 or neg_count == 0:
        raise ValueError("Binary AUROC requires at least one positive and one negative sample.")
    pairs.sort(key=lambda p: p[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for t in range(i, j):
            if pairs[t][1]:
                rank_sum_pos += avg_rank
        i = j
    u_stat = rank_sum_pos - (pos_count * (pos_count + 1)) / 2.0
    return u_stat / (pos_count * neg_count)


def compute_mistake_auroc_from_probs(
    probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
) -> Optional[float]:
    mistake_labels: List[int] = []
    uncertainty_scores: List[float] = []
    pos_count = 0
    neg_count = 0
    for probs, y in zip(probs_list, labels):
        best_idx = max(range(len(probs)), key=lambda idx: probs[idx])
        best_p = probs[best_idx]
        is_mistake = 0 if best_idx == y else 1
        if is_mistake == 1:
            pos_count += 1
        else:
            neg_count += 1
        mistake_labels.append(is_mistake)
        uncertainty_scores.append(min(1.0, max(0.0, 1.0 - best_p)))
    if pos_count == 0 or neg_count == 0:
        return None
    return compute_binary_auroc(uncertainty_scores, mistake_labels)


def compute_within_fold_mistake_auroc_comparison(
    raw_probs_list: Sequence[Sequence[float]],
    oof_probs_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    fold_of_sample: Sequence[int],
    effective_folds: int,
) -> Tuple[Optional[float], Optional[float]]:
    total_pair_weight = 0
    weighted_raw_sum = 0.0
    weighted_oof_sum = 0.0
    for fold in range(effective_folds):
        fold_raw: List[Sequence[float]] = []
        fold_oof: List[Sequence[float]] = []
        fold_labels: List[int] = []
        raw_pos = 0
        raw_neg = 0
        for i in range(len(labels)):
            if fold_of_sample[i] != fold:
                continue
            rp = raw_probs_list[i]
            y = labels[i]
            fold_raw.append(rp)
            fold_oof.append(oof_probs_list[i])
            fold_labels.append(y)
            best_idx = max(range(len(rp)), key=lambda idx: rp[idx])
            if best_idx == y:
                raw_neg += 1
            else:
                raw_pos += 1
        if raw_pos == 0 or raw_neg == 0:
            continue
        raw_fold_auroc = compute_mistake_auroc_from_probs(fold_raw, fold_labels)
        oof_fold_auroc = compute_mistake_auroc_from_probs(fold_oof, fold_labels)
        if raw_fold_auroc is None or oof_fold_auroc is None:
            continue
        pair_weight = raw_pos * raw_neg
        total_pair_weight += pair_weight
        weighted_raw_sum += pair_weight * raw_fold_auroc
        weighted_oof_sum += pair_weight * oof_fold_auroc
    if total_pair_weight == 0:
        return (
            compute_mistake_auroc_from_probs(raw_probs_list, labels),
            compute_mistake_auroc_from_probs(oof_probs_list, labels),
        )
    return (weighted_raw_sum / total_pair_weight, weighted_oof_sum / total_pair_weight)


def fit_temperature_scalar(
    logits_list: Sequence[Sequence[float]],
    labels: Sequence[int],
    l2_lambda: float = 1e-3,
    min_temperature: Optional[float] = None,
    prior_log_temperature: Optional[float] = None,
    prior_strength: float = 0.0,
    objective: str = "nll",
) -> float:
    if not math.isfinite(l2_lambda) or l2_lambda < 0.0:
        raise ValueError(f"l2_lambda must be non-negative and finite (got {l2_lambda}).")
    if not math.isfinite(prior_strength) or prior_strength < 0.0:
        raise ValueError(f"prior_strength must be non-negative and finite (got {prior_strength}).")
    if prior_log_temperature is not None and not math.isfinite(prior_log_temperature):
        raise ValueError(f"prior_log_temperature must be finite when provided (got {prior_log_temperature}).")
    if objective not in VALID_OBJECTIVES:
        raise ValueError(f"objective must be 'nll' or 'nll_brier' (got {objective!r}).")

    lo = math.log(MIN_ALLOWED_TEMPERATURE)
    hi = 3.5
    if min_temperature is not None:
        if (
            not math.isfinite(min_temperature)
            or min_temperature < MIN_ALLOWED_TEMPERATURE
            or min_temperature >= math.exp(hi)
        ):
            raise ValueError(
                f"min_temperature must be finite in [{MIN_ALLOWED_TEMPERATURE}, exp({hi})) (got {min_temperature})."
            )
        lo = max(lo, math.log(min_temperature))

    n = len(logits_list)
    prior_weight = (prior_strength / n) if (prior_strength > 0.0 and prior_log_temperature is not None) else 0.0

    def _loss(log_t: float) -> float:
        inv_t = math.exp(-log_t)
        nll_sum = 0.0
        brier_sum = 0.0
        for row, label in zip(logits_list, labels):
            scaled = [z * inv_t for z in row]
            lse = log_sum_exp(scaled)
            nll_sum += lse - scaled[label]
            if objective == "nll_brier":
                for k_idx, s_val in enumerate(scaled):
                    p_k = math.exp(s_val - lse)
                    diff = p_k - (1.0 if k_idx == label else 0.0)
                    brier_sum += diff * diff
        mean_loss = (nll_sum + 0.5 * brier_sum) / n
        effective_l2 = max(l2_lambda, LOW_TEMP_MIN_L2_LAMBDA) if log_t < 0.0 else l2_lambda
        reg = effective_l2 * log_t * log_t
        prior_pen = (
            prior_weight * (log_t - prior_log_temperature) * (log_t - prior_log_temperature)
            if prior_weight > 0.0
            else 0.0
        )
        return mean_loss + reg + prior_pen

    # Coarse grid + golden-section search in log(T) over [lo, 3.5]
    grid_n = 28
    step_size = (hi - lo) / grid_n
    best_idx = 0
    best_val = math.inf
    for i in range(grid_n + 1):
        u = lo + i * step_size
        v = _loss(u)
        if v < best_val:
            best_val = v
            best_idx = i

    a = lo + max(0, best_idx - 1) * step_size
    b = lo + min(grid_n, best_idx + 1) * step_size
    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    inv_phi2 = 1.0 - inv_phi
    c = a + inv_phi2 * (b - a)
    d = a + inv_phi * (b - a)
    fc = _loss(c)
    fd = _loss(d)
    for _ in range(80):
        if b - a <= 1e-10:
            break
        if fc < fd:
            b = d
            d = c
            fd = fc
            c = a + inv_phi2 * (b - a)
            fc = _loss(c)
        else:
            a = c
            c = d
            fc = fd
            d = a + inv_phi * (b - a)
            fd = _loss(d)
    return math.exp(c if fc < fd else d)


def fit_temperatures_from_subset(
    samples: Sequence[Dict[str, Any]],
    min_stratum_samples: int,
    l2_lambda: float,
    min_temperature: Optional[float] = None,
    stratify_by_cardinality: bool = False,
    hierarchical_prior_strength: float = 0.0,
    hierarchical_parent: Optional[str] = None,
    objective: str = "nll",
) -> Dict[str, Any]:
    global_temp = fit_temperature_scalar(
        [s["logits"] for s in samples],
        [s["labelIndex"] for s in samples],
        l2_lambda=l2_lambda,
        min_temperature=min_temperature,
        objective=objective,
    )
    global_log_t = math.log(global_temp)

    by_lang: Dict[str, List[Dict[str, Any]]] = {}
    by_stratum: Dict[str, List[Dict[str, Any]]] = {}
    by_card: Dict[str, List[Dict[str, Any]]] = {}
    by_prim_card: Dict[str, List[Dict[str, Any]]] = {}
    by_radix_lang: Dict[str, List[Dict[str, Any]]] = {}
    by_radix_global: List[Dict[str, Any]] = []
    for s in samples:
        by_lang.setdefault(s["language"], []).append(s)
        by_stratum.setdefault(f"{s['language']}:{s['questionType']}", []).append(s)
        if stratify_by_cardinality:
            by_card.setdefault(f"{s['language']}:{s['questionType']}:k{len(s['logits'])}", []).append(s)
            if hierarchical_parent == "primitive_cardinality":
                by_prim_card.setdefault(f"{s['questionType']}:k{len(s['logits'])}", []).append(s)
            if s["questionType"] == "choice" and len(s["logits"]) > 62:
                by_radix_global.append(s)
                by_radix_lang.setdefault(s["language"], []).append(s)

    lang_temps: Dict[str, float] = {}
    lang_counts: Dict[str, int] = {}
    for lang, items in sorted(by_lang.items()):
        lang_counts[lang] = len(items)
        if len(items) >= min_stratum_samples:
            lang_temps[lang] = fit_temperature_scalar(
                [x["logits"] for x in items],
                [x["labelIndex"] for x in items],
                l2_lambda=l2_lambda,
                min_temperature=min_temperature,
                prior_log_temperature=global_log_t,
                prior_strength=hierarchical_prior_strength,
                objective=objective,
            )
        else:
            lang_temps[lang] = global_temp

    stratum_temps: Dict[str, float] = {}
    stratum_counts: Dict[str, int] = {}
    for skey, items in sorted(by_stratum.items()):
        stratum_counts[skey] = len(items)
        lang = skey.split(":", 1)[0]
        lang_fallback = lang_temps.get(lang, global_temp)
        if len(items) >= min_stratum_samples:
            stratum_temps[skey] = fit_temperature_scalar(
                [x["logits"] for x in items],
                [x["labelIndex"] for x in items],
                l2_lambda=l2_lambda,
                min_temperature=min_temperature,
                prior_log_temperature=math.log(lang_fallback),
                prior_strength=hierarchical_prior_strength,
                objective=objective,
            )
        else:
            stratum_temps[skey] = lang_fallback

    prim_card_temps: Optional[Dict[str, float]] = None
    prim_card_counts: Optional[Dict[str, int]] = None
    if stratify_by_cardinality and hierarchical_parent == "primitive_cardinality":
        prim_card_temps = {}
        prim_card_counts = {}
        for pk_key, items in sorted(by_prim_card.items()):
            prim_card_counts[pk_key] = len(items)
            if len(items) >= min_stratum_samples:
                prim_card_temps[pk_key] = fit_temperature_scalar(
                    [x["logits"] for x in items],
                    [x["labelIndex"] for x in items],
                    l2_lambda=l2_lambda,
                    min_temperature=min_temperature,
                    prior_log_temperature=global_log_t,
                    prior_strength=hierarchical_prior_strength,
                    objective=objective,
                )

    if stratify_by_cardinality and by_radix_global:
        if prim_card_temps is None:
            prim_card_temps = {}
        if prim_card_counts is None:
            prim_card_counts = {}
        prim_card_counts["choice:k_gt_62"] = len(by_radix_global)
        if len(by_radix_global) >= min_stratum_samples:
            prim_card_temps["choice:k_gt_62"] = fit_temperature_scalar(
                [x["logits"] for x in by_radix_global],
                [x["labelIndex"] for x in by_radix_global],
                l2_lambda=l2_lambda,
                min_temperature=min_temperature,
                prior_log_temperature=global_log_t,
                prior_strength=hierarchical_prior_strength,
                objective=objective,
            )
        for lang, r_bucket in sorted(by_radix_lang.items()):
            r_key = f"{lang}:choice:k_gt_62"
            stratum_counts[r_key] = len(r_bucket)
            if len(r_bucket) >= min_stratum_samples:
                if hierarchical_parent == "primitive_cardinality":
                    parent_temp = prim_card_temps.get(
                        "choice:k_gt_62", lang_temps.get(lang, global_temp)
                    )
                else:
                    parent_temp = lang_temps.get(lang, global_temp)
                stratum_temps[r_key] = fit_temperature_scalar(
                    [x["logits"] for x in r_bucket],
                    [x["labelIndex"] for x in r_bucket],
                    l2_lambda=l2_lambda,
                    min_temperature=min_temperature,
                    prior_log_temperature=math.log(parent_temp),
                    prior_strength=hierarchical_prior_strength,
                    objective=objective,
                )

    if stratify_by_cardinality:
        for ckey, items in sorted(by_card.items()):
            stratum_counts[ckey] = len(items)
            if len(items) >= min_stratum_samples:
                lang, qtype, k_part = ckey.split(":", 2)
                pk_key = f"{qtype}:{k_part}"
                is_radix_choice = qtype == "choice" and len(items[0]["logits"]) > 62
                if hierarchical_parent == "primitive_cardinality" and prim_card_temps is not None:
                    parent_temp = prim_card_temps.get(pk_key)
                    if parent_temp is None and is_radix_choice:
                        parent_temp = prim_card_temps.get("choice:k_gt_62")
                    if parent_temp is None:
                        parent_temp = lang_temps.get(lang, global_temp)
                else:
                    parent_temp = (
                        stratum_temps.get(f"{lang}:choice:k_gt_62") if is_radix_choice else None
                    )
                    if parent_temp is None:
                        parent_temp = lang_temps.get(lang, global_temp)
                stratum_temps[ckey] = fit_temperature_scalar(
                    [x["logits"] for x in items],
                    [x["labelIndex"] for x in items],
                    l2_lambda=l2_lambda,
                    min_temperature=min_temperature,
                    prior_log_temperature=math.log(parent_temp),
                    prior_strength=hierarchical_prior_strength,
                    objective=objective,
                )

    result: Dict[str, Any] = {
        "globalTemperature": global_temp,
        "languageTemperatures": lang_temps,
        "stratumTemperatures": stratum_temps,
        "languageCounts": lang_counts,
        "stratumCounts": stratum_counts,
    }
    if prim_card_temps is not None:
        result["primitiveCardinalityTemperatures"] = prim_card_temps
    if prim_card_counts is not None:
        result["primitiveCardinalityCounts"] = prim_card_counts
    return result


def assign_calibration_folds(
    samples: Sequence[Dict[str, Any]],
    num_folds: int,
    stratify_by_cardinality: bool,
) -> Tuple[int, List[int]]:
    effective_folds = min(num_folds, len(samples))
    grouped: Dict[str, List[int]] = {}
    for i, s in enumerate(samples):
        gkey = (
            f"{s['language']}:{s['questionType']}:k{len(s['logits'])}"
            if stratify_by_cardinality
            else f"{s['language']}:{s['questionType']}"
        )
        grouped.setdefault(gkey, []).append(i)
    fold_of = [0] * len(samples)
    cursor = 0
    for key in sorted(grouped.keys()):
        indices = sorted(grouped[key], key=lambda idx: (samples[idx]["labelIndex"], idx))
        for idx in indices:
            fold_of[idx] = cursor % effective_folds
            cursor += 1
    return effective_folds, fold_of


def apply_temp(logits: Sequence[float], lang: str, qtype: str, fit: Dict[str, Any]) -> Tuple[List[float], float]:
    card_key = f"{lang}:{qtype}:k{len(logits)}"
    prim_card_key = f"{qtype}:k{len(logits)}"
    is_radix_choice = qtype == "choice" and len(logits) > 62
    radix_stratum_key = f"{lang}:choice:k_gt_62"
    skey = f"{lang}:{qtype}"
    prim_map = fit.get("primitiveCardinalityTemperatures") or {}
    t = fit["stratumTemperatures"].get(card_key)
    if t is None:
        t = prim_map.get(prim_card_key)
    if t is None and is_radix_choice:
        t = fit["stratumTemperatures"].get(radix_stratum_key)
    if t is None and is_radix_choice:
        t = prim_map.get("choice:k_gt_62")
    if t is None:
        t = fit["stratumTemperatures"].get(skey)
    if t is None:
        t = fit["languageTemperatures"].get(lang)
    if t is None:
        t = fit["globalTemperature"]
    probs = softmax([z / t for z in logits])
    return probs, t


def _compute_calibrator_diagnostic_warnings(
    *,
    samples: Sequence[Dict[str, Any]],
    global_temperature: float,
    language_temperatures: Dict[str, float],
    stratum_temperatures: Dict[str, float],
    min_temperature: Optional[float],
    l2_lambda: float = 0.0,
    hierarchical_prior_strength: float = 0.0,
    is_identity_fallback: bool = False,
    raw_probs: Sequence[Sequence[float]],
    labels: Sequence[int],
    sample_ece_before: float,
    sample_ece_after_oof: float,
    sample_ece_adaptive_oof: float,
    extra_warnings: Sequence[str] = (),
) -> Dict[str, Any]:
    warn_set = set(extra_warnings)
    min_temp_bound = max(
        MIN_ALLOWED_TEMPERATURE,
        min_temperature if min_temperature is not None else MIN_ALLOWED_TEMPERATURE,
    )
    max_temp_bound = math.exp(3.5)

    def _check_clamp(scope: str, t_val: float) -> None:
        if (
            abs(t_val - min_temp_bound) <= 1e-4
            or abs(t_val - MIN_ALLOWED_TEMPERATURE) <= 1e-4
            or abs(t_val - max_temp_bound) <= 1e-3
        ):
            warn_set.add(f"TEMP_CLAMPED:{scope}={t_val:.6f}")

    _check_clamp("global", global_temperature)
    for lang in ("en", "ar"):
        if lang in language_temperatures:
            _check_clamp(f"language:{lang}", language_temperatures[lang])
    for sk in sorted(stratum_temperatures.keys()):
        _check_clamp(f"stratum:{sk}", stratum_temperatures[sk])

    raw_ece_adaptive = compute_adaptive_ece(raw_probs, labels)
    if sample_ece_after_oof > sample_ece_before + 1e-4 or sample_ece_adaptive_oof > raw_ece_adaptive + 1e-4:
        warn_set.add(
            f"OOF_ECE_DEGRADATION:oofEce={sample_ece_after_oof:.6f},rawEce={sample_ece_before:.6f}"
        )

    is_unregularized = l2_lambda == 0.0 and hierarchical_prior_strength == 0.0 and not is_identity_fallback
    total_errors = 0
    lang_totals: Dict[str, int] = {"en": 0, "ar": 0}
    lang_errors: Dict[str, int] = {"en": 0, "ar": 0}
    stratum_totals: Dict[str, int] = {}
    stratum_errors: Dict[str, int] = {}
    for s, rp in zip(samples, raw_probs):
        lang = s["language"]
        if lang in lang_totals:
            lang_totals[lang] += 1
        sk = f"{lang}:{s['questionType']}:k{len(s['logits'])}"
        stratum_totals[sk] = stratum_totals.get(sk, 0) + 1
        best_idx = 0
        best_p = rp[0]
        for k in range(1, len(rp)):
            if rp[k] > best_p:
                best_p = rp[k]
                best_idx = k
        if best_idx != s["labelIndex"]:
            total_errors += 1
            if lang in lang_errors:
                lang_errors[lang] += 1
            stratum_errors[sk] = stratum_errors.get(sk, 0) + 1

    if len(samples) >= 2 and total_errors == 0:
        warn_set.add(f"ZERO_MISTAKE_STRATUM:global(n={len(samples)})")
    for lang in ("en", "ar"):
        lang_cnt = lang_totals.get(lang, 0)
        if lang_cnt >= 2 and lang_errors.get(lang, 0) == 0:
            warn_set.add(f"ZERO_MISTAKE_STRATUM:language:{lang}(n={lang_cnt})")
    if is_unregularized:
        for sk in sorted(stratum_totals.keys()):
            cnt = stratum_totals[sk]
            errs = stratum_errors.get(sk, 0)
            if cnt >= 2 and errs == 0:
                warn_set.add(f"ZERO_MISTAKE_STRATUM:{sk}(n={cnt})")

    return {"warnings": sorted(warn_set)}


def fit_stratified_calibrator(
    samples: Sequence[Dict[str, Any]],
    min_stratum_samples: int = 20,
    l2_lambda: float = 1e-3,
    num_folds: int = 5,
    min_temperature: Optional[float] = None,
    stratify_by_cardinality: bool = False,
    hierarchical_prior_strength: float = 0.0,
    recommended_use_prior_debiasing: Optional[bool] = None,
    hierarchical_parent: Optional[str] = None,
    objective: str = "nll",
    recommended_prior_debiasing_by_primitive: Optional[Dict[str, bool]] = None,
) -> Dict[str, Any]:
    if len(samples) < 2:
        raise ValueError("Stratified calibration requires at least 2 samples.")
    if not math.isfinite(hierarchical_prior_strength) or hierarchical_prior_strength < 0.0:
        raise ValueError(
            f"hierarchical_prior_strength must be non-negative and finite (got {hierarchical_prior_strength})."
        )
    if hierarchical_parent is not None and hierarchical_parent not in VALID_HIERARCHICAL_PARENTS:
        raise ValueError(
            f"hierarchical_parent must be 'language' or 'primitive_cardinality' (got {hierarchical_parent!r})."
        )
    if objective not in VALID_OBJECTIVES:
        raise ValueError(f"objective must be 'nll' or 'nll_brier' (got {objective!r}).")
    resolved_hierarchical_parent: Optional[str] = (
        (hierarchical_parent or "primitive_cardinality") if stratify_by_cardinality else None
    )

    full_fit = fit_temperatures_from_subset(
        samples,
        min_stratum_samples,
        l2_lambda,
        min_temperature,
        stratify_by_cardinality,
        hierarchical_prior_strength,
        resolved_hierarchical_parent,
        objective,
    )
    effective_folds, fold_of = assign_calibration_folds(samples, num_folds, stratify_by_cardinality)

    oof_probs: List[List[float]] = [[] for _ in range(len(samples))]
    oof_temps: List[float] = [1.0] * len(samples)
    for fold in range(effective_folds):
        train_sub = [samples[i] for i in range(len(samples)) if fold_of[i] != fold]
        val_indices = [i for i in range(len(samples)) if fold_of[i] == fold]
        fold_fit = fit_temperatures_from_subset(
            train_sub,
            min_stratum_samples,
            l2_lambda,
            min_temperature,
            stratify_by_cardinality,
            hierarchical_prior_strength,
            resolved_hierarchical_parent,
            objective,
        )
        for idx in val_indices:
            s = samples[idx]
            p, t = apply_temp(s["logits"], s["language"], s["questionType"], fold_fit)
            oof_probs[idx] = p
            oof_temps[idx] = t

    raw_probs = [softmax(s["logits"]) for s in samples]
    labels = [s["labelIndex"] for s in samples]
    sample_ece_before = compute_ece(raw_probs, labels)
    sample_ece_after_oof = compute_ece(oof_probs, labels)
    sample_ece_adaptive_oof = compute_adaptive_ece(oof_probs, labels)
    sample_brier_after_oof = compute_brier_score(oof_probs, labels)
    sample_nll_after_oof = compute_mean_nll(oof_probs, labels)
    diagnostics = _compute_calibrator_diagnostic_warnings(
        samples=samples,
        global_temperature=full_fit["globalTemperature"],
        language_temperatures=full_fit["languageTemperatures"],
        stratum_temperatures=full_fit["stratumTemperatures"],
        min_temperature=min_temperature,
        l2_lambda=l2_lambda,
        hierarchical_prior_strength=hierarchical_prior_strength,
        raw_probs=raw_probs,
        labels=labels,
        sample_ece_before=sample_ece_before,
        sample_ece_after_oof=sample_ece_after_oof,
        sample_ece_adaptive_oof=sample_ece_adaptive_oof,
    )

    payload: Dict[str, Any] = {
        "schemaVersion": 1,
        "globalTemperature": full_fit["globalTemperature"],
        "languageTemperatures": full_fit["languageTemperatures"],
        "stratumTemperatures": full_fit["stratumTemperatures"],
        "stratumCounts": full_fit["stratumCounts"],
        "languageCounts": full_fit["languageCounts"],
        "minStratumSamples": min_stratum_samples,
        "l2Lambda": l2_lambda,
        "totalSamples": len(samples),
        "oofProbabilities": oof_probs,
        "oofTemperatures": oof_temps,
        "sampleEceBefore": sample_ece_before,
        "sampleEceAfterOof": sample_ece_after_oof,
        "sampleEceAdaptiveOof": sample_ece_adaptive_oof,
        "sampleBrierAfterOof": sample_brier_after_oof,
        "sampleNllAfterOof": sample_nll_after_oof,
        "diagnostics": diagnostics,
    }
    if objective != "nll":
        payload["objective"] = objective
    if stratify_by_cardinality:
        payload["stratifyByCardinality"] = True
    if resolved_hierarchical_parent is not None:
        payload["hierarchicalParent"] = resolved_hierarchical_parent
    if "primitiveCardinalityTemperatures" in full_fit:
        payload["primitiveCardinalityTemperatures"] = full_fit["primitiveCardinalityTemperatures"]
    if "primitiveCardinalityCounts" in full_fit:
        payload["primitiveCardinalityCounts"] = full_fit["primitiveCardinalityCounts"]
    if hierarchical_prior_strength > 0.0:
        payload["hierarchicalPriorStrength"] = hierarchical_prior_strength
    if recommended_use_prior_debiasing is not None:
        payload["recommendedUsePriorDebiasing"] = bool(recommended_use_prior_debiasing)
    if recommended_prior_debiasing_by_primitive is not None:
        payload["recommendedPriorDebiasingByPrimitive"] = recommended_prior_debiasing_by_primitive
    return {
        **payload,
        "artifactSha256": compute_canonical_sha256(payload),
    }


def _stamp_calibrator_oof_diagnostics(
    base: Dict[str, Any],
    *,
    sample_ece_adaptive_oof: float,
    sample_brier_after_oof: float,
    sample_nll_after_oof: float,
    selected_l2_lambda: float,
    selected_hierarchical_prior_strength: float,
    selection_mode: str,
    recommended_use_prior_debiasing: Optional[bool] = None,
    recommended_prior_debiasing_by_primitive: Optional[Dict[str, bool]] = None,
    extra_warnings: Sequence[str] = (),
) -> Dict[str, Any]:
    payload = {k: v for k, v in base.items() if k != "artifactSha256"}
    old_warnings = (
        payload.get("diagnostics", {}).get("warnings", [])
        if isinstance(payload.get("diagnostics"), dict)
        else []
    )
    merged_warnings = sorted(set(old_warnings) | set(extra_warnings))
    if recommended_use_prior_debiasing is not None:
        payload["recommendedUsePriorDebiasing"] = bool(recommended_use_prior_debiasing)
    if recommended_prior_debiasing_by_primitive is not None:
        payload["recommendedPriorDebiasingByPrimitive"] = recommended_prior_debiasing_by_primitive
    payload["sampleEceAdaptiveOof"] = sample_ece_adaptive_oof
    payload["sampleBrierAfterOof"] = sample_brier_after_oof
    payload["sampleNllAfterOof"] = sample_nll_after_oof
    payload["selectedL2Lambda"] = selected_l2_lambda
    payload["selectedHierarchicalPriorStrength"] = selected_hierarchical_prior_strength
    payload["selectionMode"] = selection_mode
    payload["diagnostics"] = {"warnings": merged_warnings}
    return {
        **payload,
        "artifactSha256": compute_canonical_sha256(payload),
    }


def _build_identity_fallback_calibrator(
    samples: Sequence[Dict[str, Any]],
    *,
    objective: str = "nll",
    recommended_use_prior_debiasing: Optional[bool] = None,
    recommended_prior_debiasing_by_primitive: Optional[Dict[str, bool]] = None,
    extra_warnings: Sequence[str] = (),
) -> Dict[str, Any]:
    stratum_counts: Dict[str, int] = {}
    stratum_temps: Dict[str, float] = {}
    lang_counts: Dict[str, int] = {}
    lang_temps: Dict[str, float] = {}
    oof_probs: List[List[float]] = []
    oof_temps: List[float] = []
    labels: List[int] = []
    for s in samples:
        sk = f"{s['language']}:{s['questionType']}"
        stratum_counts[sk] = stratum_counts.get(sk, 0) + 1
        stratum_temps[sk] = 1.0
        lang_counts[s["language"]] = lang_counts.get(s["language"], 0) + 1
        lang_temps[s["language"]] = 1.0
        oof_probs.append(softmax(s["logits"]))
        oof_temps.append(1.0)
        labels.append(s["labelIndex"])
    raw_ece = compute_ece(oof_probs, labels)
    raw_adaptive_ece = compute_adaptive_ece(oof_probs, labels)
    raw_brier = compute_brier_score(oof_probs, labels)
    raw_nll = compute_mean_nll(oof_probs, labels)
    diagnostics = _compute_calibrator_diagnostic_warnings(
        samples=samples,
        global_temperature=1.0,
        language_temperatures=lang_temps,
        stratum_temperatures=stratum_temps,
        min_temperature=None,
        l2_lambda=0.0,
        hierarchical_prior_strength=0.0,
        is_identity_fallback=True,
        raw_probs=oof_probs,
        labels=labels,
        sample_ece_before=raw_ece,
        sample_ece_after_oof=raw_ece,
        sample_ece_adaptive_oof=raw_adaptive_ece,
        extra_warnings=extra_warnings,
    )
    payload: Dict[str, Any] = {
        "schemaVersion": 1,
        "globalTemperature": 1.0,
        "languageTemperatures": lang_temps,
        "stratumTemperatures": stratum_temps,
        "stratumCounts": stratum_counts,
        "languageCounts": lang_counts,
        "minStratumSamples": len(samples) + 1,
        "l2Lambda": 0,
        "totalSamples": len(samples),
        "oofProbabilities": oof_probs,
        "oofTemperatures": oof_temps,
        "sampleEceBefore": raw_ece,
        "sampleEceAfterOof": raw_ece,
        "sampleEceAdaptiveOof": raw_adaptive_ece,
        "sampleBrierAfterOof": raw_brier,
        "sampleNllAfterOof": raw_nll,
        "selectedL2Lambda": 0,
        "selectedHierarchicalPriorStrength": 0,
        "selectionMode": "identity_fallback",
        "diagnostics": diagnostics,
    }
    if objective != "nll":
        payload["objective"] = objective
    if recommended_use_prior_debiasing is not None:
        payload["recommendedUsePriorDebiasing"] = bool(recommended_use_prior_debiasing)
    if recommended_prior_debiasing_by_primitive is not None:
        payload["recommendedPriorDebiasingByPrimitive"] = recommended_prior_debiasing_by_primitive
    return {
        **payload,
        "artifactSha256": compute_canonical_sha256(payload),
    }


def select_prior_debiasing_by_primitive_oof(
    samples: Sequence[Dict[str, Any]],
    *,
    min_stratum_samples: int = 20,
    num_folds: int = 5,
    min_temperature: float = 0.25,
    objective: str = "nll",
    selection_metric: Optional[str] = None,
    auroc_guard_mode: str = "fold_oof",
    scalar_only: bool = False,
    hierarchical_parent: str = "primitive_cardinality",
    max_mistake_auroc_drop: float = CALIBRATION_OOF_MAX_AUROC_DROP,
) -> Dict[str, bool]:
    resolved_metric = selection_metric if selection_metric is not None else ("nll_brier" if objective == "nll_brier" else "nll")

    def _loss_of(sel: Dict[str, Any]) -> float:
        if resolved_metric == "brier":
            return float(sel["oofBrier"])
        if resolved_metric == "nll_brier":
            return float(sel["oofNll"]) + 0.5 * float(sel["oofBrier"])
        return float(sel["oofNll"])

    def _acc_of(probs_list: Sequence[Sequence[float]], labels_list: Sequence[int]) -> float:
        if not probs_list:
            return 0.0
        ok = 0
        for probs, y in zip(probs_list, labels_list):
            best_idx = 0
            best_p = probs[0]
            for k in range(1, len(probs)):
                if probs[k] > best_p:
                    best_p = probs[k]
                    best_idx = k
            if best_idx == y:
                ok += 1
        return ok / len(probs_list)

    out: Dict[str, bool] = {}
    for prim in ("noul", "choice", "score"):
        prim_samples = [s for s in samples if s["questionType"] == prim]
        if len(prim_samples) < 2 or not all(s.get("priorLogits") is not None for s in prim_samples):
            continue
        sub_folds = min(num_folds, len(prim_samples))
        raw_samples = [
            {
                "logits": s["logits"],
                "labelIndex": s["labelIndex"],
                "language": s["language"],
                "questionType": s["questionType"],
            }
            for s in prim_samples
        ]
        debiased_samples = [
            {
                "logits": apply_prior_debiasing(s["logits"], s["priorLogits"]),
                "labelIndex": s["labelIndex"],
                "language": s["language"],
                "questionType": s["questionType"],
            }
            for s in prim_samples
        ]
        raw_sel = select_calibrator_hyperparams_oof(
            raw_samples,
            min_stratum_samples=min_stratum_samples,
            num_folds=sub_folds,
            min_temperature=min_temperature,
            objective=objective,
            selection_metric=selection_metric,
            auroc_guard_mode=auroc_guard_mode,
            scalar_only=scalar_only,
            hierarchical_parent=hierarchical_parent,
            max_mistake_auroc_drop=max_mistake_auroc_drop,
            gate_prior_debiasing_by_primitive=False,
        )
        deb_sel = select_calibrator_hyperparams_oof(
            debiased_samples,
            min_stratum_samples=min_stratum_samples,
            num_folds=sub_folds,
            min_temperature=min_temperature,
            objective=objective,
            selection_metric=selection_metric,
            auroc_guard_mode=auroc_guard_mode,
            scalar_only=scalar_only,
            hierarchical_parent=hierarchical_parent,
            max_mistake_auroc_drop=max_mistake_auroc_drop,
            gate_prior_debiasing_by_primitive=False,
        )
        prim_labels = [int(s["labelIndex"]) for s in prim_samples]
        raw_acc = _acc_of(raw_sel["calibrator"]["oofProbabilities"], prim_labels)
        deb_acc = _acc_of(deb_sel["calibrator"]["oofProbabilities"], prim_labels)
        out[prim] = (
            deb_sel["selectionMode"] != "identity_fallback"
            and _loss_of(deb_sel) < _loss_of(raw_sel) - 1e-4
            and deb_acc >= raw_acc - 0.005
        )
    return out


def select_calibrator_hyperparams_oof(
    samples: Sequence[Dict[str, Any]],
    *,
    min_stratum_samples: int = 20,
    num_folds: int = 5,
    min_temperature: float = 0.25,
    objective: str = "nll",
    selection_metric: Optional[str] = None,
    auroc_guard_mode: str = "fold_oof",
    scalar_only: bool = False,
    hierarchical_parent: str = "primitive_cardinality",
    max_mistake_auroc_drop: float = CALIBRATION_OOF_MAX_AUROC_DROP,
    recommended_use_prior_debiasing: Optional[bool] = None,
    recommended_prior_debiasing_by_primitive: Optional[Dict[str, bool]] = None,
    gate_prior_debiasing_by_primitive: bool = True,
) -> Dict[str, Any]:
    """
    Port of TS `selectCalibratorHyperparamsOof`: OOF CV grid search over `l2Lambda x hierarchicalPriorStrength`
    with L2-guarded `minTemperature < 1.0`, within-fold `'fold_oof'` (default) / `'oof'` / `'deployed'`
    mistake-AUROC & OOF NLL/Brier non-degradation guards, per-primitive OOF prior-debiasing gate,
    pooled `choice:k_gt_62` radix fallback, and deterministic identity fallback.
    """
    if len(samples) < 2:
        raise ValueError(f"select_calibrator_hyperparams_oof requires at least 2 samples (got {len(samples)}).")
    if not math.isfinite(min_temperature) or min_temperature < MIN_ALLOWED_TEMPERATURE or min_temperature >= math.exp(3.5):
        raise ValueError(
            f"min_temperature must be finite in [{MIN_ALLOWED_TEMPERATURE}, exp(3.5)) (got {min_temperature})."
        )
    if objective not in VALID_OBJECTIVES:
        raise ValueError(f"objective must be 'nll' or 'nll_brier' (got {objective!r}).")
    resolved_metric = selection_metric if selection_metric is not None else ("nll_brier" if objective == "nll_brier" else "nll")
    if resolved_metric not in VALID_SELECTION_METRICS:
        raise ValueError(f"selection_metric must be 'nll', 'brier', or 'nll_brier' (got {resolved_metric!r}).")
    if auroc_guard_mode not in VALID_AUROC_GUARD_MODES:
        raise ValueError(f"auroc_guard_mode must be 'fold_oof', 'oof', or 'deployed' (got {auroc_guard_mode!r}).")
    if not math.isfinite(max_mistake_auroc_drop) or max_mistake_auroc_drop < 0.0:
        raise ValueError(f"max_mistake_auroc_drop must be finite and >= 0 (got {max_mistake_auroc_drop}).")

    effective_samples: Sequence[Dict[str, Any]] = samples
    resolved_by_primitive = recommended_prior_debiasing_by_primitive
    resolved_rec_debias = recommended_use_prior_debiasing
    if gate_prior_debiasing_by_primitive and any(s.get("priorLogits") is not None for s in samples):
        by_prim = select_prior_debiasing_by_primitive_oof(
            samples,
            min_stratum_samples=min_stratum_samples,
            num_folds=num_folds,
            min_temperature=min_temperature,
            objective=objective,
            selection_metric=selection_metric,
            auroc_guard_mode=auroc_guard_mode,
            scalar_only=scalar_only,
            hierarchical_parent=hierarchical_parent,
            max_mistake_auroc_drop=max_mistake_auroc_drop,
        )
        if by_prim:
            resolved_by_primitive = by_prim
            resolved_rec_debias = any(by_prim.values())
            effective_samples = [
                {
                    "logits": (
                        apply_prior_debiasing(s["logits"], s["priorLogits"])
                        if by_prim.get(s["questionType"]) is True and s.get("priorLogits") is not None
                        else s["logits"]
                    ),
                    "labelIndex": s["labelIndex"],
                    "language": s["language"],
                    "questionType": s["questionType"],
                }
                for s in samples
            ]

    auroc_guard_in_sample = auroc_guard_mode == "deployed"
    warnings: List[str] = []
    if auroc_guard_in_sample:
        warnings.append(
            'aurocGuardMode="deployed" evaluates mistake-AUROC in-sample on the full fitted calibrator; '
            'prefer "fold_oof" for strictly out-of-fold non-regression gating.'
        )
    if len(effective_samples) < 50:
        warnings.append(
            f"Small calibration sample count (N={len(effective_samples)} < 50); OOF temperature estimates may have elevated variance."
        )
    if len(effective_samples) < num_folds:
        warnings.append(
            f"Calibration sample count (N={len(effective_samples)}) < numFolds ({num_folds}); reduced OOF CV folds to {len(effective_samples)}."
        )

    labels = [s["labelIndex"] for s in effective_samples]
    raw_probs_list = [softmax(s["logits"]) for s in effective_samples]
    raw_oof_brier = compute_brier_score(raw_probs_list, labels)
    raw_oof_nll = compute_mean_nll(raw_probs_list, labels)
    pooled_raw_auroc = compute_mistake_auroc_from_probs(raw_probs_list, labels)
    strat_eff_folds, strat_fold_of = assign_calibration_folds(effective_samples, num_folds, True)
    glob_eff_folds, glob_fold_of = assign_calibration_folds(effective_samples, num_folds, False)
    l2_grid = CALIBRATION_OOF_LOW_TEMP_L2_GRID if min_temperature < 1.0 else CALIBRATION_OOF_L2_GRID

    candidates: List[Dict[str, Any]] = []

    def _eval_cand(cal: Dict[str, Any], l2_val: float, hps_val: float, stratified: bool) -> None:
        oof_probs = cal["oofProbabilities"]
        oof_ece = float(cal["sampleEceAfterOof"])
        oof_ece_adaptive = float(cal.get("sampleEceAdaptiveOof", compute_adaptive_ece(oof_probs, labels)))
        oof_brier = float(cal.get("sampleBrierAfterOof", compute_brier_score(oof_probs, labels)))
        oof_nll = float(cal.get("sampleNllAfterOof", compute_mean_nll(oof_probs, labels)))
        if auroc_guard_mode == "fold_oof":
            eff_f, f_of = (strat_eff_folds, strat_fold_of) if stratified else (glob_eff_folds, glob_fold_of)
            guard_raw, guard_oof = compute_within_fold_mistake_auroc_comparison(
                raw_probs_list, oof_probs, labels, f_of, eff_f
            )
        elif auroc_guard_mode == "deployed":
            deployed_probs = [apply_temp(s["logits"], s["language"], s["questionType"], cal)[0] for s in effective_samples]
            guard_raw = pooled_raw_auroc
            guard_oof = compute_mistake_auroc_from_probs(deployed_probs, labels)
        else:
            guard_raw = pooled_raw_auroc
            guard_oof = compute_mistake_auroc_from_probs(oof_probs, labels)
        candidates.append(
            {
                "calibrator": cal,
                "l2Lambda": l2_val,
                "hierarchicalPriorStrength": hps_val,
                "oofEce": oof_ece,
                "oofEceAdaptive": oof_ece_adaptive,
                "oofBrier": oof_brier,
                "oofNll": oof_nll,
                "guardRawAuroc": guard_raw,
                "guardOofAuroc": guard_oof,
                "stratified": stratified,
            }
        )

    if not scalar_only:
        for l2_val in l2_grid:
            for hps_val in CALIBRATION_OOF_HPS_GRID:
                cal = fit_stratified_calibrator(
                    effective_samples,
                    min_stratum_samples=min_stratum_samples,
                    l2_lambda=l2_val,
                    num_folds=num_folds,
                    min_temperature=min_temperature,
                    stratify_by_cardinality=True,
                    hierarchical_prior_strength=float(hps_val),
                    recommended_use_prior_debiasing=resolved_rec_debias,
                    hierarchical_parent=hierarchical_parent,
                    objective=objective,
                    recommended_prior_debiasing_by_primitive=resolved_by_primitive,
                )
                _eval_cand(cal, l2_val, hps_val, True)

    global_min_stratum = max(len(effective_samples) + 1, min_stratum_samples)
    for l2_val in l2_grid:
        cal = fit_stratified_calibrator(
            effective_samples,
            min_stratum_samples=global_min_stratum,
            l2_lambda=l2_val,
            num_folds=num_folds,
            min_temperature=min_temperature,
            stratify_by_cardinality=False,
            hierarchical_prior_strength=0.0,
            recommended_use_prior_debiasing=resolved_rec_debias,
            hierarchical_parent=None,
            objective=objective,
            recommended_prior_debiasing_by_primitive=resolved_by_primitive,
        )
        _eval_cand(cal, l2_val, 0, False)

    def _sel_loss(cand: Dict[str, Any]) -> float:
        if resolved_metric == "brier":
            return float(cand["oofBrier"])
        if resolved_metric == "nll_brier":
            return float(cand["oofNll"]) + 0.5 * float(cand["oofBrier"])
        return float(cand["oofNll"])

    raw_selection_loss = _sel_loss({"oofNll": raw_oof_nll, "oofBrier": raw_oof_brier})

    candidates_evaluated = len(candidates)
    auroc_admissible = [
        c
        for c in candidates
        if c["guardRawAuroc"] is None
        or c["guardOofAuroc"] is None
        or c["guardOofAuroc"] >= c["guardRawAuroc"] - max_mistake_auroc_drop
    ]
    admissible = [
        c
        for c in auroc_admissible
        if _sel_loss(c) <= raw_selection_loss + 1e-6
        and not (c["oofNll"] > raw_oof_nll + 1e-6 and c["oofBrier"] > raw_oof_brier + 1e-6)
    ]

    if not admissible:
        fallback_reason = (
            f"All {candidates_evaluated} OOF calibration candidates degraded mistakeAUROC by > {max_mistake_auroc_drop}; "
            "falling back to T=1.0 identity calibration."
            if not auroc_admissible
            else (
                f"All {len(auroc_admissible)} AUROC-admissible OOF calibration candidates degraded OOF NLL/Brier "
                f"relative to T=1.0 ({raw_oof_nll:.6f}/{raw_oof_brier:.6f}); falling back to T=1.0 identity calibration."
            )
        )
        warnings.append(fallback_reason)
        id_cal = _build_identity_fallback_calibrator(
            effective_samples,
            objective=objective,
            recommended_use_prior_debiasing=resolved_rec_debias,
            recommended_prior_debiasing_by_primitive=resolved_by_primitive,
            extra_warnings=warnings,
        )
        if auroc_guard_mode == "fold_oof":
            fallback_raw, _ = compute_within_fold_mistake_auroc_comparison(
                raw_probs_list, raw_probs_list, labels, glob_fold_of, glob_eff_folds
            )
        else:
            fallback_raw = pooled_raw_auroc
        out_fallback: Dict[str, Any] = {
            "calibrator": id_cal,
            "l2Lambda": 0,
            "hierarchicalPriorStrength": 0,
            "oofEce": id_cal["sampleEceAfterOof"],
            "oofEceAdaptive": id_cal["sampleEceAdaptiveOof"],
            "oofBrier": id_cal["sampleBrierAfterOof"],
            "oofNll": id_cal["sampleNllAfterOof"],
            "selectionMetric": resolved_metric,
            "aurocGuardMode": auroc_guard_mode,
            "aurocGuardInSample": auroc_guard_in_sample,
            "candidatesEvaluated": candidates_evaluated,
            "stratified": False,
            "rawMistakeAuroc": fallback_raw,
            "oofMistakeAuroc": fallback_raw,
            "selectionMode": "identity_fallback",
            "warnings": warnings,
        }
        if resolved_by_primitive is not None:
            out_fallback["recommendedPriorDebiasingByPrimitive"] = resolved_by_primitive
        return out_fallback

    best = admissible[0]
    best_loss = _sel_loss(best)
    for cand in admissible[1:]:
        cand_loss = _sel_loss(cand)
        if resolved_metric == "brier":
            tie_better = cand["oofNll"] < best["oofNll"] - 1e-9 or (
                abs(cand["oofNll"] - best["oofNll"]) <= 1e-9 and cand["oofEceAdaptive"] < best["oofEceAdaptive"]
            )
        else:
            tie_better = cand["oofBrier"] < best["oofBrier"] - 1e-9 or (
                abs(cand["oofBrier"] - best["oofBrier"]) <= 1e-9 and cand["oofEceAdaptive"] < best["oofEceAdaptive"]
            )
        if cand_loss < best_loss - 1e-9 or (abs(cand_loss - best_loss) <= 1e-9 and tie_better):
            best = cand
            best_loss = cand_loss

    selection_mode = "stratified_oof" if best["stratified"] else "global_oof"
    sparse_strata = [k for k, cnt in best["calibrator"]["stratumCounts"].items() if cnt < min_stratum_samples]
    if best["stratified"] and sparse_strata and len(sparse_strata) == len(best["calibrator"]["stratumCounts"]):
        warnings.append(
            f"All strata had < minStratumSamples ({min_stratum_samples}); stratum temperatures fell back to language/global priors."
        )

    stamped = _stamp_calibrator_oof_diagnostics(
        best["calibrator"],
        sample_ece_adaptive_oof=best["oofEceAdaptive"],
        sample_brier_after_oof=best["oofBrier"],
        sample_nll_after_oof=best["oofNll"],
        selected_l2_lambda=best["l2Lambda"],
        selected_hierarchical_prior_strength=best["hierarchicalPriorStrength"],
        selection_mode=selection_mode,
        recommended_use_prior_debiasing=resolved_rec_debias,
        recommended_prior_debiasing_by_primitive=resolved_by_primitive,
        extra_warnings=warnings,
    )
    out_res: Dict[str, Any] = {
        "calibrator": stamped,
        "l2Lambda": best["l2Lambda"],
        "hierarchicalPriorStrength": best["hierarchicalPriorStrength"],
        "oofEce": best["oofEce"],
        "oofEceAdaptive": best["oofEceAdaptive"],
        "oofBrier": best["oofBrier"],
        "oofNll": best["oofNll"],
        "selectionMetric": resolved_metric,
        "aurocGuardMode": auroc_guard_mode,
        "aurocGuardInSample": auroc_guard_in_sample,
        "candidatesEvaluated": candidates_evaluated,
        "stratified": best["stratified"],
        "rawMistakeAuroc": best["guardRawAuroc"],
        "oofMistakeAuroc": best["guardOofAuroc"],
        "selectionMode": selection_mode,
        "warnings": warnings,
    }
    if resolved_by_primitive is not None:
        out_res["recommendedPriorDebiasingByPrimitive"] = resolved_by_primitive
    return out_res


def compute_nonconformity_score(
    probs: Sequence[float],
    class_idx: int,
    method: str = "lac",
    raps_lambda: float = 0.01,
    raps_k_reg: int = 1,
) -> float:
    p_target = probs[class_idx]
    if method == "lac":
        return 1.0 - p_target
    # Deterministic LAC-anchored RAPS:
    # S(x, y) = (1 - p_y) + lambda * max(0, rank_tie_max(y) - k_reg)
    rank_tie_max = 0
    for pj in probs:
        if pj >= p_target:
            rank_tie_max += 1
    return (1.0 - p_target) + raps_lambda * max(0, rank_tie_max - raps_k_reg)


def finite_sample_quantile(scores: Sequence[float], alpha: float) -> float:
    sorted_s = sorted(scores)
    n = len(sorted_s)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return math.inf
    return sorted_s[max(0, k - 1)]


def fit_split_conformal(
    samples: Sequence[Dict[str, Any]],
    oof_probs: Sequence[Sequence[float]],
    alpha: float = 0.10,
    method: str = "lac",
    raps_lambda: float = 0.01,
    raps_k_reg: int = 1,
    min_language_samples: int = 20,
    stratify_by_cardinality: bool = True,
    singleton_confidence_delta: float = 0.10,
) -> Dict[str, Any]:
    if not (isinstance(alpha, (int, float)) and math.isfinite(alpha) and 0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly in (0, 1) (got {alpha})")
    if not (
        isinstance(singleton_confidence_delta, (int, float))
        and math.isfinite(singleton_confidence_delta)
        and 0.0 < singleton_confidence_delta < 1.0
    ):
        raise ValueError(f"singleton_confidence_delta must be in (0, 1) (got {singleton_confidence_delta})")
    if not isinstance(min_language_samples, int) or min_language_samples < 1:
        raise ValueError(f"min_language_samples must be integer >= 1 (got {min_language_samples})")
    if len(samples) == 0:
        raise ValueError("At least 1 conformal calibration sample is required.")

    all_scores: List[float] = []
    scores_by_lang: Dict[str, List[float]] = {}
    scores_by_card: Dict[str, List[float]] = {}
    scores_by_lang_card: Dict[str, Dict[str, List[float]]] = {}
    for s, probs in zip(samples, oof_probs):
        sc = compute_nonconformity_score(probs, s["labelIndex"], method, raps_lambda, raps_k_reg)
        all_scores.append(sc)
        lang = s["language"]
        scores_by_lang.setdefault(lang, []).append(sc)
        if stratify_by_cardinality:
            cbucket = get_conformal_cardinality_bucket(len(probs), s.get("questionType"))
            scores_by_card.setdefault(cbucket, []).append(sc)
            scores_by_lang_card.setdefault(lang, {}).setdefault(cbucket, []).append(sc)

    global_q = finite_sample_quantile(all_scores, alpha)
    lang_q: Dict[str, float] = {}
    lang_counts: Dict[str, int] = {}
    for lang, l_scores in sorted(scores_by_lang.items()):
        lang_counts[lang] = len(l_scores)
        if len(l_scores) >= min_language_samples:
            lang_q[lang] = finite_sample_quantile(l_scores, alpha)

    card_q: Dict[str, float] = {}
    card_counts: Dict[str, int] = {}
    lang_card_q: Dict[str, Dict[str, float]] = {}
    lang_card_counts: Dict[str, Dict[str, int]] = {}
    if stratify_by_cardinality:
        for bucket in CONFORMAL_CARDINALITY_BUCKETS:
            b_scores = scores_by_card.get(bucket, [])
            if b_scores:
                card_counts[bucket] = len(b_scores)
                if len(b_scores) >= min_language_samples:
                    card_q[bucket] = finite_sample_quantile(b_scores, alpha)
            for lang in ("en", "ar"):
                lb_scores = scores_by_lang_card.get(lang, {}).get(bucket, [])
                if lb_scores:
                    lang_card_counts.setdefault(lang, {})[bucket] = len(lb_scores)
                    if len(lb_scores) >= min_language_samples:
                        lang_card_q.setdefault(lang, {})[bucket] = finite_sample_quantile(lb_scores, alpha)

    # Genuine Leave-One-Out out-of-sample Split Conformal coverage matching TS conformal.ts
    n = len(samples)
    covered = 0
    if n == 1:
        covered = 1
    else:
        sorted_global = sorted(all_scores)
        sorted_by_lang = {lang: sorted(scores) for lang, scores in scores_by_lang.items()}
        sorted_by_card = {b: sorted(scores) for b, scores in scores_by_card.items()}
        sorted_by_lang_card = {
            lang: {b: sorted(scores) for b, scores in bmap.items()}
            for lang, bmap in scores_by_lang_card.items()
        }

        def check_loo_unweighted(score: float, sorted_group: Optional[Sequence[float]], min_required: int) -> Optional[bool]:
            if sorted_group is None:
                return None
            m_prime = len(sorted_group) - 1
            if m_prime < min_required:
                return None
            if m_prime <= 0:
                return True
            k = math.ceil((m_prime + 1) * (1.0 - alpha))
            if k > m_prime:
                return True
            return score <= sorted_group[max(0, k - 1)]

        for s, probs, sc in zip(samples, oof_probs, all_scores):
            is_covered: Optional[bool] = None
            lang = s["language"]
            if stratify_by_cardinality:
                cbucket = get_conformal_cardinality_bucket(len(probs), s.get("questionType"))
                is_covered = check_loo_unweighted(
                    sc, sorted_by_lang_card.get(lang, {}).get(cbucket), min_language_samples
                )
                if is_covered is None:
                    is_covered = check_loo_unweighted(sc, sorted_by_card.get(cbucket), min_language_samples)
                if is_covered is None and cbucket == "score_k5":
                    is_covered = check_loo_unweighted(
                        sc, sorted_by_lang_card.get(lang, {}).get("k3_8"), min_language_samples
                    )
                    if is_covered is None:
                        is_covered = check_loo_unweighted(sc, sorted_by_card.get("k3_8"), min_language_samples)
            if is_covered is None:
                is_covered = check_loo_unweighted(sc, sorted_by_lang.get(lang), min_language_samples)
            if is_covered is None:
                glob_covered = check_loo_unweighted(sc, sorted_global, 1)
                is_covered = glob_covered if glob_covered is not None else True
            if is_covered:
                covered += 1

    selective_samples: List[Tuple[float, bool]] = []
    for s, probs in zip(samples, oof_probs):
        best_idx = 0
        best_p = probs[0]
        for k_idx in range(1, len(probs)):
            if probs[k_idx] > best_p:
                best_p = probs[k_idx]
                best_idx = k_idx
        selective_samples.append((min(1.0, max(0.0, best_p)), best_idx == s["labelIndex"]))
    singleton_threshold = fit_selective_threshold_for_max_error(
        selective_samples, max_error=alpha, delta=singleton_confidence_delta
    )

    diag_warn_set = set()
    if method == "lac":
        if math.isfinite(global_q) and global_q < 0.02:
            diag_warn_set.add(f"LAC_QUANTILE_BELOW_0_02:global={global_q:.6f}")
        for lang in ("en", "ar"):
            q_val = lang_q.get(lang)
            if q_val is not None and math.isfinite(q_val) and q_val < 0.02:
                diag_warn_set.add(f"LAC_QUANTILE_BELOW_0_02:language:{lang}={q_val:.6f}")
        if stratify_by_cardinality:
            for bucket in CONFORMAL_CARDINALITY_BUCKETS:
                cq = card_q.get(bucket)
                if cq is not None and math.isfinite(cq) and cq < 0.02:
                    diag_warn_set.add(f"LAC_QUANTILE_BELOW_0_02:cardinality:{bucket}={cq:.6f}")
                for lang in ("en", "ar"):
                    lcq = lang_card_q.get(lang, {}).get(bucket)
                    if lcq is not None and math.isfinite(lcq) and lcq < 0.02:
                        diag_warn_set.add(
                            f"LAC_QUANTILE_BELOW_0_02:languageCardinality:{lang}:{bucket}={lcq:.6f}"
                        )
    if singleton_threshold == 0.0:
        diag_warn_set.add("LTT_THRESHOLD_ZERO:singletonConfidenceThreshold=0")
    errors_by_lang = {"en": 0, "ar": 0}
    total_errors = 0
    for s, (_, is_corr) in zip(samples, selective_samples):
        if not is_corr:
            total_errors += 1
            errors_by_lang[s["language"]] = errors_by_lang.get(s["language"], 0) + 1
    if len(samples) >= 2 and total_errors == 0:
        diag_warn_set.add(f"ZERO_MISTAKE_STRATUM:global(n={len(samples)})")
    for lang in ("en", "ar"):
        cnt = lang_counts.get(lang, 0)
        if cnt >= 2 and errors_by_lang.get(lang, 0) == 0:
            diag_warn_set.add(f"ZERO_MISTAKE_STRATUM:language:{lang}(n={cnt})")
    diagnostics = {"warnings": sorted(diag_warn_set)}

    payload: Dict[str, Any] = {
        "schemaVersion": 1,
        "method": method,
        "alpha": alpha,
        "rapsLambda": raps_lambda,
        "rapsKReg": raps_k_reg,
        "minLanguageSamples": min_language_samples,
        "globalQuantile": global_q,
        "languageQuantiles": lang_q,
        "languageCounts": lang_counts,
        "singletonConfidenceThreshold": singleton_threshold,
        "totalSamples": len(samples),
        "empiricalCoverageOob": covered / len(samples),
        "diagnostics": diagnostics,
    }
    if stratify_by_cardinality:
        payload["cardinalityQuantiles"] = card_q
        payload["cardinalityCounts"] = card_counts
        payload["languageCardinalityQuantiles"] = lang_card_q
        payload["languageCardinalityCounts"] = lang_card_counts

    sha = compute_canonical_sha256(payload)
    json_lang_q = {k: (None if not math.isfinite(v) else v) for k, v in lang_q.items()}
    out_obj: Dict[str, Any] = {
        **payload,
        "globalQuantile": None if not math.isfinite(global_q) else global_q,
        "languageQuantiles": json_lang_q,
        "singletonConfidenceThreshold": None if not math.isfinite(singleton_threshold) else singleton_threshold,
        "artifactSha256": sha,
    }
    if stratify_by_cardinality:
        out_obj["cardinalityQuantiles"] = {k: (None if not math.isfinite(v) else v) for k, v in card_q.items()}
        out_obj["languageCardinalityQuantiles"] = {
            lg: {k: (None if not math.isfinite(v) else v) for k, v in mp.items()}
            for lg, mp in lang_card_q.items()
        }
    return out_obj


def compute_loo_conformal_coverage(
    samples: Sequence[Dict[str, Any]],
    oof_probs: Sequence[Sequence[float]],
    alpha: float = 0.10,
    method: str = "lac",
    raps_lambda: float = 0.01,
    raps_k_reg: int = 1,
    min_language_samples: int = 20,
    allow_empty_set: bool = False,
    stratify_by_cardinality: bool = True,
) -> Dict[str, Any]:
    """Compute genuine out-of-sample Leave-One-Out Split Conformal coverage over calibration rows."""
    n = len(samples)
    if n < 2:
        raise ValueError(f"LOO conformal evaluation requires >= 2 samples (got {n}).")

    all_scores = [
        compute_nonconformity_score(probs, s["labelIndex"], method, raps_lambda, raps_k_reg)
        for s, probs in zip(samples, oof_probs)
    ]
    all_buckets = [
        get_conformal_cardinality_bucket(len(probs), s.get("questionType"))
        for s, probs in zip(samples, oof_probs)
    ]
    covered = 0
    raw_covered = 0
    empty_count = 0
    true_singleton_count = 0
    sum_size = 0
    for i in range(n):
        train_all = [all_scores[j] for j in range(n) if j != i]
        lang_i = samples[i]["language"]
        train_lang = [all_scores[j] for j in range(n) if j != i and samples[j]["language"] == lang_i]
        q: Optional[float] = None
        if stratify_by_cardinality:
            b_i = all_buckets[i]
            train_lb = [
                all_scores[j]
                for j in range(n)
                if j != i and samples[j]["language"] == lang_i and all_buckets[j] == b_i
            ]
            if len(train_lb) >= min_language_samples:
                q = finite_sample_quantile(train_lb, alpha)
            else:
                train_b = [all_scores[j] for j in range(n) if j != i and all_buckets[j] == b_i]
                if len(train_b) >= min_language_samples:
                    q = finite_sample_quantile(train_b, alpha)
            if q is None and b_i == "score_k5":
                train_lk38 = [
                    all_scores[j]
                    for j in range(n)
                    if j != i and samples[j]["language"] == lang_i and all_buckets[j] == "k3_8"
                ]
                if len(train_lk38) >= min_language_samples:
                    q = finite_sample_quantile(train_lk38, alpha)
                else:
                    train_k38 = [all_scores[j] for j in range(n) if j != i and all_buckets[j] == "k3_8"]
                    if len(train_k38) >= min_language_samples:
                        q = finite_sample_quantile(train_k38, alpha)
        if q is None:
            q = (
                finite_sample_quantile(train_lang, alpha)
                if len(train_lang) >= min_language_samples
                else finite_sample_quantile(train_all, alpha)
            )
        probs_i = oof_probs[i]
        included = [
            k
            for k in range(len(probs_i))
            if compute_nonconformity_score(probs_i, k, method, raps_lambda, raps_k_reg) <= q
        ]
        was_empty_before_fallback = len(included) == 0
        if was_empty_before_fallback and not allow_empty_set:
            max_p = max(probs_i)
            included = [k for k, p in enumerate(probs_i) if p == max_p]
        if samples[i].get("questionType") == "score" and len(included) > 0:
            min_idx = min(included)
            max_idx = max(included)
            if max_idx - min_idx + 1 > len(included):
                included = list(range(min_idx, max_idx + 1))
        if was_empty_before_fallback:
            empty_count += 1
        if len(included) == 1 and not was_empty_before_fallback:
            true_singleton_count += 1
        sum_size += len(included)
        if samples[i]["labelIndex"] in included:
            covered += 1
            if not was_empty_before_fallback:
                raw_covered += 1

    return {
        "totalSamples": n,
        "coveredCount": covered,
        "rawCoveredCount": raw_covered,
        "emptySetCount": empty_count,
        "trueSingletonCount": true_singleton_count,
        "looCoverage": covered / n,
        "rawCoverageNoFallback": raw_covered / n,
        "fallbackCoverage": covered / n,
        "emptySetRate": empty_count / n,
        "trueSingletonRate": true_singleton_count / n,
        "meanSetSize": sum_size / n,
        "looEmptySetRate": empty_count / n,
        "looMeanSetSize": sum_size / n,
    }


def load_calibration_samples_with_stats(path: Path) -> Tuple[List[Dict[str, Any]], int]:
    samples: List[Dict[str, Any]] = []
    prior_row_count = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            logits = [float(x) for x in row["logits"]]
            if len(logits) < 2 or not all(math.isfinite(x) for x in logits):
                raise ValueError(f"line {line_num}: logits must contain >= 2 finite numbers")
            prior = row.get("priorLogits", row.get("prior_logits"))
            if prior is not None:
                prior_vals = [float(x) for x in prior]
                if len(prior_vals) != len(logits) or not all(math.isfinite(x) for x in prior_vals):
                    raise ValueError(f"line {line_num}: priorLogits must contain finite numbers matching logits")
                prior_row_count += 1
                logits = apply_prior_debiasing(logits, prior_vals)
            label_idx = int(row.get("labelIndex", row.get("label_index")))
            lang = str(row["language"])
            raw_qtype = row.get("questionType", row.get("question_type", row.get("type", row.get("primitive"))))
            qtype = "noul" if str(raw_qtype) == "boolean" else str(raw_qtype)
            if lang not in VALID_LANGUAGES:
                raise ValueError(f"line {line_num}: invalid language '{lang}'")
            if qtype not in VALID_QUESTION_TYPES:
                raise ValueError(f"line {line_num}: invalid questionType '{qtype}'")
            if not (0 <= label_idx < len(logits)):
                raise ValueError(f"line {line_num}: labelIndex {label_idx} out of range")
            samples.append(
                {
                    "logits": logits,
                    "labelIndex": label_idx,
                    "language": lang,
                    "questionType": qtype,
                }
            )
    return samples, prior_row_count


def load_calibration_samples(path: Path) -> List[Dict[str, Any]]:
    samples, _ = load_calibration_samples_with_stats(path)
    return samples


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Fit J-Decision stratified calibrator and Split Conformal artifacts.")
    parser.add_argument("--input", type=Path, required=True, help="Calibration logits JSONL path")
    parser.add_argument("--out-calibrator", type=Path, required=True, help="Output StratifiedTemperatureCalibrator JSON")
    parser.add_argument("--out-conformal", type=Path, default=None, help="Optional output SplitConformalArtifact JSON")
    parser.add_argument("--alpha", type=float, default=0.10, help="Split Conformal miscoverage rate")
    parser.add_argument("--method", choices=["lac", "raps"], default="lac")
    parser.add_argument("--min-stratum-samples", type=int, default=20)
    parser.add_argument("--min-language-samples", type=int, default=20)
    parser.add_argument("--num-folds", type=int, default=5)
    parser.add_argument("--l2-lambda", type=float, default=1e-3)
    parser.add_argument(
        "--objective",
        choices=["nll", "nll_brier"],
        default="nll",
        help="Strictly proper scalar calibration objective (default: nll)",
    )
    parser.add_argument("--min-temperature", type=float, default=None, help="Optional lower bound on fitted T (e.g. 1.0)")
    parser.add_argument(
        "--stratify-by-cardinality",
        action="store_true",
        help="Fit cardinality-aware ${lang}:${primitive}:k${K} temperature strata when count >= min_stratum_samples",
    )
    parser.add_argument(
        "--conformal-stratify-by-cardinality",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit cardinality-aware Split Conformal buckets including isolated score_k5 (default: enabled)",
    )
    parser.add_argument(
        "--hierarchical-parent",
        choices=["language", "primitive_cardinality"],
        default=None,
        help="Parent level for cardinality strata when --stratify-by-cardinality is enabled (default: primitive_cardinality)",
    )
    parser.add_argument(
        "--hierarchical-prior-strength",
        type=float,
        default=0.0,
        help="Empirical Bayes prior strength tau_hier >= 0 shrinking ln(T) toward parent temperature",
    )
    parser.add_argument(
        "--recommended-use-prior-debiasing",
        choices=["true", "false"],
        default=None,
        help="Optional runtime default hint for DecisionEngine prior debiasing ('true' or 'false')",
    )
    parser.add_argument(
        "--select-oof",
        action="store_true",
        help="Run 12-candidate OOF hyperparameter selection (select_calibrator_hyperparams_oof)",
    )
    parser.add_argument(
        "--auroc-guard-mode",
        choices=["fold_oof", "oof", "deployed"],
        default="fold_oof",
        help="Mistake-AUROC non-regression guard mode for --select-oof (default: fold_oof)",
    )
    parser.add_argument(
        "--selection-metric",
        choices=["nll", "brier", "nll_brier"],
        default=None,
        help="Strictly proper OOF selection metric for --select-oof (default: nll or nll_brier matching --objective)",
    )
    parser.add_argument(
        "--max-mistake-auroc-drop",
        type=float,
        default=CALIBRATION_OOF_MAX_AUROC_DROP,
        help="Maximum allowed mistake-AUROC degradation under --select-oof (default: 0.005)",
    )
    parser.add_argument(
        "--scalar-only",
        action="store_true",
        help="Evaluate only global scalar candidates during --select-oof",
    )
    parser.add_argument("--raps-lambda", type=float, default=0.01)
    parser.add_argument("--raps-k-reg", type=int, default=1)
    args = parser.parse_args(argv)

    samples, prior_row_count = load_calibration_samples_with_stats(args.input)
    rec_debias = (
        (prior_row_count > 0)
        if args.recommended_use_prior_debiasing is None
        else (args.recommended_use_prior_debiasing == "true")
    )
    sel_result: Optional[Dict[str, Any]] = None
    if args.select_oof:
        sel_result = select_calibrator_hyperparams_oof(
            samples,
            min_stratum_samples=args.min_stratum_samples,
            num_folds=args.num_folds,
            min_temperature=0.25 if args.min_temperature is None else args.min_temperature,
            objective=args.objective,
            selection_metric=args.selection_metric,
            auroc_guard_mode=args.auroc_guard_mode,
            scalar_only=args.scalar_only,
            hierarchical_parent=args.hierarchical_parent or "primitive_cardinality",
            max_mistake_auroc_drop=args.max_mistake_auroc_drop,
            recommended_use_prior_debiasing=rec_debias,
        )
        calibrator = sel_result["calibrator"]
    else:
        calibrator = fit_stratified_calibrator(
            samples,
            min_stratum_samples=args.min_stratum_samples,
            l2_lambda=args.l2_lambda,
            num_folds=args.num_folds,
            min_temperature=args.min_temperature,
            stratify_by_cardinality=args.stratify_by_cardinality,
            hierarchical_prior_strength=args.hierarchical_prior_strength,
            recommended_use_prior_debiasing=rec_debias,
            hierarchical_parent=args.hierarchical_parent,
            objective=args.objective,
        )
    args.out_calibrator.parent.mkdir(parents=True, exist_ok=True)
    args.out_calibrator.write_text(json.dumps(calibrator, indent=2) + "\n", encoding="utf-8")

    oof_nll = (
        sum(
            -math.log(max(1e-15, probs[s["labelIndex"]]))
            for s, probs in zip(samples, calibrator["oofProbabilities"])
        )
        / len(samples)
    )

    result_summary: Dict[str, Any] = {
        "calibratorPath": str(args.out_calibrator),
        "calibratorSha256": calibrator["artifactSha256"],
        "objective": args.objective,
        "globalTemperature": round(calibrator["globalTemperature"], 6),
        "sampleEceBefore": round(calibrator["sampleEceBefore"], 6),
        "sampleEceAfterOof": round(calibrator["sampleEceAfterOof"], 6),
        "oofNll": round(oof_nll, 6),
    }
    if sel_result is not None:
        result_summary["selectionMode"] = sel_result["selectionMode"]
        result_summary["aurocGuardMode"] = sel_result["aurocGuardMode"]
        result_summary["selectedL2Lambda"] = sel_result["l2Lambda"]
        result_summary["selectedHierarchicalPriorStrength"] = sel_result["hierarchicalPriorStrength"]
        result_summary["oofBrier"] = round(sel_result["oofBrier"], 6)
        result_summary["oofEceAdaptive"] = round(sel_result["oofEceAdaptive"], 6)
        result_summary["rawMistakeAuroc"] = sel_result["rawMistakeAuroc"]
        result_summary["oofMistakeAuroc"] = sel_result["oofMistakeAuroc"]

    if args.out_conformal is not None:
        conformal = fit_split_conformal(
            samples,
            calibrator["oofProbabilities"],
            alpha=args.alpha,
            method=args.method,
            raps_lambda=args.raps_lambda,
            raps_k_reg=args.raps_k_reg,
            min_language_samples=args.min_language_samples,
            stratify_by_cardinality=args.conformal_stratify_by_cardinality,
        )
        args.out_conformal.parent.mkdir(parents=True, exist_ok=True)
        args.out_conformal.write_text(json.dumps(conformal, indent=2) + "\n", encoding="utf-8")
        result_summary["conformalPath"] = str(args.out_conformal)
        result_summary["conformalSha256"] = conformal["artifactSha256"]
        result_summary["empiricalCoverageOob"] = round(conformal["empiricalCoverageOob"], 6)
        loo_stats = compute_loo_conformal_coverage(
            samples,
            calibrator["oofProbabilities"],
            alpha=args.alpha,
            method=args.method,
            raps_lambda=args.raps_lambda,
            raps_k_reg=args.raps_k_reg,
            min_language_samples=args.min_language_samples,
            allow_empty_set=False,
            stratify_by_cardinality=args.conformal_stratify_by_cardinality,
        )
        result_summary["looCoverageOob"] = round(loo_stats["looCoverage"], 6)
        result_summary["rawCoverageNoFallback"] = round(loo_stats["rawCoverageNoFallback"], 6)
        result_summary["fallbackCoverage"] = round(loo_stats["fallbackCoverage"], 6)
        result_summary["emptySetRate"] = round(loo_stats["emptySetRate"], 6)
        result_summary["trueSingletonRate"] = round(loo_stats["trueSingletonRate"], 6)
        result_summary["meanSetSize"] = round(loo_stats["meanSetSize"], 6)
        result_summary["looEmptySetRate"] = round(loo_stats["looEmptySetRate"], 6)
        result_summary["looMeanSetSize"] = round(loo_stats["looMeanSetSize"], 6)

    print(json.dumps(result_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
