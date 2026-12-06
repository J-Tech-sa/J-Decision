#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Analytical Ledoit-Wolf + Jacobi Whitened Mahalanobis OOD Index Builder (stdlib only).

Fits covariance shrinkage, symmetric whitening matrix W = Q * Lambda^{-1/2} * Q^T,
Float32-quantized whitened prototypes, and leave-one-out conformal OOD threshold tau_OOD,
emitting an exact `OodIndexArtifact` (`schemaVersion: 1`) consumable directly by
`@j-tech-sa/decision`'s `WhitenedMahalanobisBallTree.fromJSON()`.
"""

from __future__ import annotations

import argparse
import base64
import functools
import hashlib
import json
import math
import operator
import re
import struct
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

VALID_FEATURE_SOURCES = {
    "native_hidden_state",
    "external_embedder",
    "signed_ngram_jl_128d",
}
VALID_PROJECTION_MODES = {"pca_residual", "sparse_jl", "leading_slice"}
VALID_LANGUAGES = {"en", "ar"}
MICRO_DUP_CENTERED_COSINE_THRESHOLD = 0.96

_ADD = operator.add
_MUL = operator.mul


def _dot_exact(a: Sequence[float], b: Sequence[float]) -> float:
    return functools.reduce(_ADD, map(_MUL, a, b), 0.0)


def round_to_5_decimals(val: float) -> float:
    rounded = math.trunc(val * 1e5 + (0.5 if val >= 0.0 else -0.5)) / 1e5
    return 0.0 if rounded == 0.0 else rounded


def f32_round(val: float) -> float:
    v = struct.unpack("<f", struct.pack("<f", val))[0]
    return 0.0 if v == 0.0 else v


def encode_float32_base64(values: Sequence[float]) -> str:
    packed = struct.pack(f"<{len(values)}f", *(0.0 if v == 0.0 else v for v in values))
    return base64.b64encode(packed).decode("ascii")

_OOD_HEADER_PREFIX_RE = re.compile(
    r"^(?:\s*(?:\[(?:CAL|TEST|OOD|DEV|EVAL|CASE|TICKET|DOC)[^\]]*\]|"
    r"(?:Verified KB Context|Astrophysics Homework|System|Context|Document|Domain|Category|Ticket|Case|Tenant|Source|Channel|Header|"
    r"سياق|المجال|النظام|تذكرة|مستند|الفئة|المصدر)\s*[:：]))+\s*",
    re.IGNORECASE,
)


def normalize_text_for_ood(text: str) -> str:
    nfc = unicodedata.normalize("NFC", text)
    lines = nfc.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    cleaned_lines: List[str] = []
    for line in lines:
        while True:
            nxt = _OOD_HEADER_PREFIX_RE.sub("", line, count=1)
            if nxt == line:
                break
            line = nxt
        trimmed_line = line.strip()
        if trimmed_line:
            cleaned_lines.append(trimmed_line)
    normalized = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
    if not normalized:
        return re.sub(r"\s+", " ", nfc).strip()
    return normalized


def build_stratified_fold_assignments(
    n: int,
    folds: int,
    strata_keys: Optional[Sequence[str]] = None,
) -> List[int]:
    if strata_keys is None:
        return [i % folds for i in range(n)]
    groups: Dict[str, List[int]] = {}
    for i in range(n):
        groups.setdefault(strata_keys[i], []).append(i)
    fold_of = [0] * n
    cursor = 0
    for key in sorted(groups.keys()):
        for idx in groups[key]:
            fold_of[idx] = cursor % folds
            cursor += 1
    return fold_of


DEFAULT_SPARSE_JL_SEED = 0x4A444543


def _mix_hash_u32(x: int) -> int:
    h = x & 0xFFFFFFFF
    h ^= h >> 16
    h = (h * 0x7FEB352D) & 0xFFFFFFFF
    h ^= h >> 15
    h = (h * 0x846CA68B) & 0xFFFFFFFF
    h ^= h >> 16
    return h & 0xFFFFFFFF


def project_vector_sparse_jl(
    vector: Sequence[float],
    target_dim: int,
    seed: int = DEFAULT_SPARSE_JL_SEED,
) -> List[float]:
    if not isinstance(target_dim, int) or isinstance(target_dim, bool) or target_dim < 1:
        raise ValueError(f"target_dim must be an integer >= 1 (got {target_dim})")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0 or seed > 0xFFFFFFFF:
        raise ValueError(f"seed must be a uint32 integer (got {seed})")
    n_in = len(vector)
    if n_in < 1:
        raise ValueError("Input vector for sparse JL projection must be non-empty.")
    for j, val in enumerate(vector):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite feature value at index {j}")

    s = min(4, target_dim)
    inv_sqrt_s = 1.0 / math.sqrt(s)
    seed_u32 = seed & 0xFFFFFFFF
    out = [0.0] * target_dim

    for j, val in enumerate(vector):
        if val == 0.0:
            continue
        scaled = float(val) * inv_sqrt_s
        j_mix = ((j + 1) * 0x9E3779B1) & 0xFFFFFFFF
        chosen: List[int] = []
        for k in range(s):
            attempt = 0
            while True:
                k_mix = ((k + 1 + attempt * 17) * 0x85EBCA6B) & 0xFFFFFFFF
                h = _mix_hash_u32((seed_u32 ^ j_mix ^ k_mix) & 0xFFFFFFFF)
                row = h % target_dim
                if row not in chosen:
                    chosen.append(row)
                    sign_bit = (_mix_hash_u32((h ^ 0xC2B2AE35) & 0xFFFFFFFF) >> 31) & 1
                    out[row] += scaled if sign_bit == 0 else -scaled
                    break
                attempt += 1
    return out


def l2_normalize_vector(vector: Sequence[float]) -> List[float]:
    n_in = len(vector)
    if n_in < 1:
        raise ValueError("Input vector for L2 normalization must be non-empty.")
    norm_sq = 0.0
    for j, val in enumerate(vector):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite feature value at index {j}")
        norm_sq += float(val) * float(val)
    inv_norm = 1.0 / max(math.sqrt(norm_sq), 1e-12)
    return [float(v) * inv_norm for v in vector]


def _project_ood_input_vector(
    vector: Sequence[float],
    target_dim: Optional[int],
    projection_mode: str,
    projection_seed: int,
    l2_normalize_input: bool,
) -> List[float]:
    working = l2_normalize_vector(vector) if l2_normalize_input else [float(x) for x in vector]
    if target_dim is not None:
        if projection_mode == "leading_slice":
            if target_dim > len(working):
                raise ValueError(
                    f"projection_dim ({target_dim}) exceeds vector dimension ({len(working)}) for leading_slice mode."
                )
            sliced = working[:target_dim]
            working = l2_normalize_vector(sliced) if l2_normalize_input else sliced
        else:
            working = project_vector_sparse_jl(working, target_dim, projection_seed)
    return working


def build_cluster_grouped_fold_assignments(
    vectors: Sequence[Sequence[float]],
    n: int,
    dim: int,
    folds: int,
    strata_keys: Optional[Sequence[str]] = None,
    duplicate_keys: Optional[Sequence[str]] = None,
) -> List[int]:
    fold_of = [0] * n
    groups: Dict[str, List[int]] = {}
    for i in range(n):
        key = strata_keys[i] if strata_keys is not None else "__all__"
        groups.setdefault(key, []).append(i)

    small_cursor = 0
    for key in sorted(groups.keys()):
        indices = groups[key]
        m = len(indices)
        if m < folds * 2:
            for idx in indices:
                fold_of[idx] = small_cursor % folds
                small_cursor += 1
            continue

        max_cluster_size = max(1, m // (2 * folds))

        mean = [0.0] * dim
        for u in range(m):
            vec = vectors[indices[u]]
            for d in range(dim):
                mean[d] += vec[d]
        for d in range(dim):
            mean[d] /= m

        unit_dim = 64 if dim > 128 else dim
        unit_vecs: List[List[float]] = []
        for u in range(m):
            vec = vectors[indices[u]]
            centered = [vec[d] - mean[d] for d in range(dim)]
            raw_rep = (
                project_vector_sparse_jl(centered, 64, DEFAULT_SPARSE_JL_SEED)
                if dim > 128
                else centered
            )
            norm_sq = _dot_exact(raw_rep, raw_rep)
            if norm_sq > 1e-24:
                inv = 1.0 / math.sqrt(norm_sq)
                uv = [raw_rep[d] * inv for d in range(unit_dim)]
            else:
                uv = [0.0] * unit_dim
            unit_vecs.append(uv)

        clusters: List[Dict[str, Any]] = []
        key_to_clusters: Dict[str, List[int]] = {}

        for u in range(m):
            p_idx = indices[u]
            p_unit = unit_vecs[u]
            p_dup_key = duplicate_keys[p_idx] if duplicate_keys is not None else None
            assigned_cluster = -1

            if p_dup_key is not None and len(p_dup_key) > 0:
                candidates = key_to_clusters.get(p_dup_key)
                if candidates is not None:
                    for c_idx in candidates:
                        if len(clusters[c_idx]["members"]) < max_cluster_size:
                            assigned_cluster = c_idx
                            break

            if assigned_cluster < 0:
                best_cos = MICRO_DUP_CENTERED_COSINE_THRESHOLD
                for ci, cl in enumerate(clusters):
                    if len(cl["members"]) >= max_cluster_size:
                        continue
                    dot = _dot_exact(p_unit, cl["seed_unit"])
                    if dot >= best_cos:
                        best_cos = dot
                        assigned_cluster = ci

            if assigned_cluster >= 0:
                cl = clusters[assigned_cluster]
                cl["members"].append(p_idx)
                if p_idx < cl["min_member"]:
                    cl["min_member"] = p_idx
            else:
                new_idx = len(clusters)
                clusters.append(
                    {
                        "members": [p_idx],
                        "min_member": p_idx,
                        "seed_unit": p_unit,
                    }
                )
                if p_dup_key is not None and len(p_dup_key) > 0:
                    key_to_clusters.setdefault(p_dup_key, []).append(new_idx)

        clusters.sort(key=lambda cl: (-len(cl["members"]), cl["min_member"]))

        fold_counts = [0] * folds
        for cl in clusters:
            best_fold = 0
            for f in range(1, folds):
                if fold_counts[f] < fold_counts[best_fold]:
                    best_fold = f
            members = cl["members"]
            for p_idx in members:
                fold_of[p_idx] = best_fold
            fold_counts[best_fold] += len(members)
    return fold_of


def euclidean_distance_sq_unrolled32(a: Sequence[float], b: Sequence[float]) -> float:
    length = len(a)
    total = 0.0
    i = 0
    while i + 31 < length:
        d0 = a[i] - b[i]
        d1 = a[i + 1] - b[i + 1]
        d2 = a[i + 2] - b[i + 2]
        d3 = a[i + 3] - b[i + 3]
        d4 = a[i + 4] - b[i + 4]
        d5 = a[i + 5] - b[i + 5]
        d6 = a[i + 6] - b[i + 6]
        d7 = a[i + 7] - b[i + 7]
        d8 = a[i + 8] - b[i + 8]
        d9 = a[i + 9] - b[i + 9]
        d10 = a[i + 10] - b[i + 10]
        d11 = a[i + 11] - b[i + 11]
        d12 = a[i + 12] - b[i + 12]
        d13 = a[i + 13] - b[i + 13]
        d14 = a[i + 14] - b[i + 14]
        d15 = a[i + 15] - b[i + 15]
        d16 = a[i + 16] - b[i + 16]
        d17 = a[i + 17] - b[i + 17]
        d18 = a[i + 18] - b[i + 18]
        d19 = a[i + 19] - b[i + 19]
        d20 = a[i + 20] - b[i + 20]
        d21 = a[i + 21] - b[i + 21]
        d22 = a[i + 22] - b[i + 22]
        d23 = a[i + 23] - b[i + 23]
        d24 = a[i + 24] - b[i + 24]
        d25 = a[i + 25] - b[i + 25]
        d26 = a[i + 26] - b[i + 26]
        d27 = a[i + 27] - b[i + 27]
        d28 = a[i + 28] - b[i + 28]
        d29 = a[i + 29] - b[i + 29]
        d30 = a[i + 30] - b[i + 30]
        d31 = a[i + 31] - b[i + 31]

        total += (
            d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7
            + d8 * d8 + d9 * d9 + d10 * d10 + d11 * d11
            + d12 * d12 + d13 * d13 + d14 * d14 + d15 * d15
            + d16 * d16 + d17 * d17 + d18 * d18 + d19 * d19
            + d20 * d20 + d21 * d21 + d22 * d22 + d23 * d23
            + d24 * d24 + d25 * d25 + d26 * d26 + d27 * d27
            + d28 * d28 + d29 * d29 + d30 * d30 + d31 * d31
        )
        i += 32

    while i < length:
        d = a[i] - b[i]
        total += d * d
        i += 1
    return total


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


def cyclic_jacobi_eigen(matrix: List[float], dim: int, max_sweeps: int = 100) -> Tuple[List[float], List[float]]:
    a = list(matrix)
    v = [1.0 if r == c else 0.0 for r in range(dim) for c in range(dim)]

    for sweep in range(max_sweeps):
        max_off = 0.0
        max_diag = 0.0
        for i in range(dim):
            diag = abs(a[i * dim + i])
            if diag > max_diag:
                max_diag = diag
            for j in range(i + 1, dim):
                off = abs(a[i * dim + j])
                if off > max_off:
                    max_off = off

        if max_off <= 1e-12 * max(1.0, max_diag):
            break

        sweep_thresh = (0.2 * max_off) / (dim * dim) if sweep < 4 else 0.0

        for p in range(dim - 1):
            for col in range(p + 1, dim):
                apq = a[p * dim + col]
                abs_apq = abs(apq)
                if abs_apq <= 1e-15 or abs_apq < sweep_thresh:
                    continue

                app = a[p * dim + p]
                aqq = a[col * dim + col]
                tau = (aqq - app) / (2.0 * apq)
                t = (
                    1.0 / (tau + math.sqrt(1.0 + tau * tau))
                    if tau >= 0.0
                    else -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                )
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c

                a[p * dim + p] = app - t * apq
                a[col * dim + col] = aqq + t * apq
                a[p * dim + col] = 0.0
                a[col * dim + p] = 0.0

                for r in range(dim):
                    if r != p and r != col:
                        arp = a[r * dim + p]
                        arq = a[r * dim + col]
                        nrp = c * arp - s * arq
                        nrq = s * arp + c * arq
                        a[r * dim + p] = nrp
                        a[p * dim + r] = nrp
                        a[r * dim + col] = nrq
                        a[col * dim + r] = nrq

                    vrp = v[r * dim + p]
                    vrq = v[r * dim + col]
                    v[r * dim + p] = c * vrp - s * vrq
                    v[r * dim + col] = s * vrp + c * vrq

    eigenvalues = [a[i * dim + i] for i in range(dim)]
    return eigenvalues, v


def _orthonormalize_columns_mgs(cols: List[List[float]], rows: int, cols_count: int) -> None:
    for k in range(cols_count):
        col_k = cols[k]
        for _pass in range(2):
            for p in range(k):
                col_p = cols[p]
                dot = _dot_exact(col_p, col_k)
                col_k = [ck - dot * cp for ck, cp in zip(col_k, col_p)]
        norm_sq = _dot_exact(col_k, col_k)
        norm = math.sqrt(norm_sq)
        if norm > 1e-12:
            inv = 1.0 / norm
            cols[k] = [v * inv for v in col_k]
        else:
            cols[k] = [0.0] * rows


def fit_pca_residual_basis(
    raw_vectors: Sequence[Sequence[float]],
    raw_dim: int,
    target_dim: int,
    seed: int,
) -> Dict[str, Any]:
    n = len(raw_vectors)
    raw_mean64 = [0.0] * raw_dim
    for v in raw_vectors:
        for d in range(raw_dim):
            raw_mean64[d] += v[d]
    raw_mean_f32 = [f32_round(raw_mean64[d] / n) for d in range(raw_dim)]

    y_rows: List[List[float]] = [
        [v[d] - raw_mean_f32[d] for d in range(raw_dim)]
        for v in raw_vectors
    ]
    y_cols: List[List[float]] = [
        [y_rows[i][d] for i in range(n)]
        for d in range(raw_dim)
    ]

    effective_rank = min(target_dim, raw_dim, n)
    q = min(raw_dim, n, effective_rank + 8)
    seed_u32 = seed & 0xFFFFFFFF
    inv_sqrt_q = 1.0 / math.sqrt(q)

    q_cols: List[List[float]] = [[0.0] * raw_dim for _ in range(q)]
    for d in range(raw_dim):
        j_mix = ((d + 1) * 0x9E3779B1) & 0xFFFFFFFF
        for k in range(q):
            k_mix = ((k + 1) * 0x85EBCA6B) & 0xFFFFFFFF
            h = _mix_hash_u32((seed_u32 ^ j_mix ^ k_mix) & 0xFFFFFFFF)
            sign_bit = (h >> 31) & 1
            q_cols[k][d] = inv_sqrt_q if sign_bit == 0 else -inv_sqrt_q

    for _sweep in range(4):
        b_cols = [
            [_dot_exact(y_rows[i], q_cols[k]) for i in range(n)]
            for k in range(q)
        ]
        z_cols = [
            [_dot_exact(y_cols[d], b_cols[k]) for d in range(raw_dim)]
            for k in range(q)
        ]
        _orthonormalize_columns_mgs(z_cols, raw_dim, q)
        q_cols = z_cols

    b_cols = [
        [_dot_exact(y_rows[i], q_cols[k]) for i in range(n)]
        for k in range(q)
    ]

    core_cov = [0.0] * (q * q)
    for a in range(q):
        ba = b_cols[a]
        for b in range(a, q):
            val = _dot_exact(ba, b_cols[b]) / n
            core_cov[a * q + b] = val
            core_cov[b * q + a] = val

    eigenvalues, eigenvectors = cyclic_jacobi_eigen(core_cov, q, 100)
    order = sorted(range(q), key=lambda idx: (-eigenvalues[idx], idx))

    q_rows = [[q_cols[c][d] for c in range(q)] for d in range(raw_dim)]
    pca_basis_rows: List[List[float]] = [[0.0] * raw_dim for _ in range(target_dim)]
    num_rows = min(target_dim, q)
    for row in range(num_rows):
        eig_idx = order[row]
        if eigenvalues[eig_idx] <= 1e-15:
            continue
        eig_col = [eigenvectors[c * q + eig_idx] for c in range(q)]
        u_vec = [_dot_exact(q_rows[d], eig_col) for d in range(raw_dim)]
        norm_sq = _dot_exact(u_vec, u_vec)
        norm = math.sqrt(norm_sq)
        if norm <= 1e-12:
            continue
        inv_norm = 1.0 / norm
        max_abs = -1.0
        max_idx = 0
        for d in range(raw_dim):
            scaled = u_vec[d] * inv_norm
            u_vec[d] = scaled
            a_val = abs(scaled)
            if a_val > max_abs:
                max_abs = a_val
                max_idx = d
        sign = -1.0 if u_vec[max_idx] < 0.0 else 1.0
        pca_basis_rows[row] = [f32_round(sign * u_vec[d]) for d in range(raw_dim)]

    pca_basis_flat: List[float] = []
    for basis_row in pca_basis_rows:
        pca_basis_flat.extend(basis_row)

    projected_coords: List[List[float]] = []
    residual_sq_norms: List[float] = []
    for y_row in y_rows:
        y_norm_sq = _dot_exact(y_row, y_row)
        coords = [_dot_exact(pca_basis_rows[r], y_row) for r in range(target_dim)]
        c_norm_sq = _dot_exact(coords, coords)
        projected_coords.append(coords)
        residual_sq_norms.append(max(0.0, y_norm_sq - c_norm_sq))

    return {
        "rawMeanF32": raw_mean_f32,
        "pcaBasisRows": pca_basis_rows,
        "pcaBasisFlat": pca_basis_flat,
        "projectedCoords": projected_coords,
        "residualSqNorms": residual_sq_norms,
    }


def _fit_whitened_subspace_core(
    vectors: Sequence[Sequence[float]],
    dim: int,
    min_eigen_ratio: float,
    compact_prototypes: bool,
) -> Dict[str, Any]:
    n = len(vectors)
    mean = [0.0] * dim
    for v in vectors:
        for d in range(dim):
            mean[d] += v[d]
    for d in range(dim):
        mean[d] /= n

    centered: List[List[float]] = []
    sum_y_norm4 = 0.0
    for v in vectors:
        row = [v[d] - mean[d] for d in range(dim)]
        centered.append(row)
        norm_sq = _dot_exact(row, row)
        sum_y_norm4 += norm_sq * norm_sq

    cov = [0.0] * (dim * dim)
    for row in centered:
        for j in range(dim):
            yj = row[j]
            off = j * dim
            for k in range(j, dim):
                cov[off + k] += yj * row[k]

    trace_s = 0.0
    norm_s_fro_sq = 0.0
    for j in range(dim):
        for k in range(j, dim):
            val = cov[j * dim + k] / n
            cov[j * dim + k] = val
            cov[k * dim + j] = val
            if j == k:
                trace_s += val
                norm_s_fro_sq += val * val
            else:
                norm_s_fro_sq += 2.0 * val * val

    mu_bar = trace_s / dim
    d2 = max(0.0, norm_s_fro_sq - dim * mu_bar * mu_bar)
    b2_raw = max(0.0, (sum_y_norm4 - n * norm_s_fro_sq) / (n * n))
    raw_beta = (b2_raw / d2) if d2 > 1e-18 else 1.0
    shrinkage_beta = max(0.01, min(1.0, raw_beta))

    effective_mu_bar = mu_bar if mu_bar > 1e-12 else 1e-6
    sigma_lw = [
        (1.0 - shrinkage_beta) * cov[j * dim + k] + (shrinkage_beta * effective_mu_bar if j == k else 0.0)
        for j in range(dim)
        for k in range(dim)
    ]

    eigenvalues, eigenvectors = cyclic_jacobi_eigen(sigma_lw, dim, 100)
    pos_eigen_sum = 0.0
    for ev in eigenvalues:
        pos_eigen_sum += max(0.0, ev)
    mean_eigen = max(1e-12, pos_eigen_sum / dim)
    eigen_floor = min_eigen_ratio * mean_eigen
    inv_sqrt_eigen = [1.0 / math.sqrt(max(ev, eigen_floor)) for ev in eigenvalues]

    whitening = [0.0] * (dim * dim)
    for r in range(dim):
        for c in range(r, dim):
            s = 0.0
            for i in range(dim):
                s += eigenvectors[r * dim + i] * inv_sqrt_eigen[i] * eigenvectors[c * dim + i]
            whitening[r * dim + c] = s
            whitening[c * dim + r] = s

    w_rows = [whitening[r * dim : (r + 1) * dim] for r in range(dim)]
    prototypes: List[List[float]] = []
    prototypes_f32: List[List[float]] = []
    for row in centered:
        z_json: List[float] = []
        z_f32: List[float] = []
        for r in range(dim):
            s = _dot_exact(w_rows[r], row)
            if compact_prototypes:
                rounded = round_to_5_decimals(f32_round(s))
                z_json.append(rounded)
                z_f32.append(f32_round(rounded))
            else:
                v32 = f32_round(s)
                z_json.append(v32)
                z_f32.append(v32)
        prototypes.append(z_json)
        prototypes_f32.append(z_f32)

    return {
        "shrinkageBeta": shrinkage_beta,
        "meanEigen": mean_eigen,
        "mean": mean,
        "whiteningMatrix": whitening,
        "wRows": w_rows,
        "prototypes": prototypes,
        "prototypesF32": prototypes_f32,
    }


def _fit_single_whitened_stats(
    vectors: Sequence[Sequence[float]],
    dim: int,
    delta: float,
    min_eigen_ratio: float,
    threshold_calibration_folds: int = 1,
    strata_keys: Optional[Sequence[str]] = None,
    cv_group_duplicates: bool = False,
    duplicate_keys: Optional[Sequence[str]] = None,
    skip_threshold: bool = False,
) -> Dict[str, Any]:
    n = len(vectors)
    core = _fit_whitened_subspace_core(vectors, dim, min_eigen_ratio, False)
    prototypes_f32 = core["prototypesF32"]

    if skip_threshold:
        threshold_tau = 1.0
    elif threshold_calibration_folds > 1 and n >= threshold_calibration_folds * 2:
        fold_of = (
            build_cluster_grouped_fold_assignments(
                vectors, n, dim, threshold_calibration_folds, strata_keys, duplicate_keys
            )
            if cv_group_duplicates
            else build_stratified_fold_assignments(n, threshold_calibration_folds, strata_keys)
        )
        cv_distances: List[float] = []
        for fold in range(threshold_calibration_folds):
            train_vecs = [vectors[i] for i in range(n) if fold_of[i] != fold]
            val_vecs = [vectors[i] for i in range(n) if fold_of[i] == fold]
            fold_core = _fit_whitened_subspace_core(train_vecs, dim, min_eigen_ratio, False)
            fold_mean = fold_core["mean"]
            fold_w_rows = fold_core["wRows"]
            fold_protos = fold_core["prototypesF32"]
            for vec in val_vecs:
                centered_val = [vec[c] - fold_mean[c] for c in range(dim)]
                z = [f32_round(_dot_exact(fold_w_rows[r], centered_val)) for r in range(dim)]
                best_sq = math.inf
                for proto in fold_protos:
                    d_sq = euclidean_distance_sq_unrolled32(z, proto)
                    if d_sq < best_sq:
                        best_sq = d_sq
                cv_distances.append(math.sqrt(best_sq) if math.isfinite(best_sq) else 1e-6)
        cv_distances.sort()
        cv_len = len(cv_distances)
        q_idx = min(cv_len - 1, max(0, math.ceil((cv_len + 1) * (1.0 - delta)) - 1))
        threshold_tau = max(1e-6, cv_distances[q_idx])
    else:
        loo_distances: List[float] = []
        for i in range(n):
            zi = prototypes_f32[i]
            best_sq = math.inf
            for j in range(n):
                if i == j:
                    continue
                d_sq = euclidean_distance_sq_unrolled32(zi, prototypes_f32[j])
                if d_sq < best_sq:
                    best_sq = d_sq
            loo_distances.append(math.sqrt(best_sq) if math.isfinite(best_sq) else 1e-6)

        loo_distances.sort()
        q_idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - delta)) - 1))
        threshold_tau = max(1e-6, loo_distances[q_idx])

    return {
        "prototypeCount": n,
        "shrinkageBeta": core["shrinkageBeta"],
        "thresholdTau": threshold_tau,
        "mean": core["mean"],
        "whiteningMatrix": core["whiteningMatrix"],
        "prototypes": core["prototypes"],
    }


def _fit_single_pca_residual_stats(
    raw_vectors: Sequence[Sequence[float]],
    raw_dim: int,
    dim: int,
    delta: float,
    min_eigen_ratio: float,
    projection_seed: int,
    threshold_calibration_folds: int = 1,
    strata_keys: Optional[Sequence[str]] = None,
    cv_group_duplicates: bool = False,
    duplicate_keys: Optional[Sequence[str]] = None,
    skip_threshold: bool = False,
) -> Dict[str, Any]:
    n = len(raw_vectors)
    pca = fit_pca_residual_basis(raw_vectors, raw_dim, dim, projection_seed)
    core = _fit_whitened_subspace_core(pca["projectedCoords"], dim, min_eigen_ratio, True)
    prototypes_f32 = core["prototypesF32"]

    sum_res_sq = 0.0
    for rsq in pca["residualSqNorms"]:
        sum_res_sq += rsq
    rms_residual = math.sqrt(sum_res_sq / n)
    residual_floor = min_eigen_ratio * math.sqrt(core["meanEigen"])
    residual_sigma = max(rms_residual, residual_floor, 1e-6)

    pca_basis_b64 = encode_float32_base64(pca["pcaBasisFlat"])
    raw_mean_b64 = encode_float32_base64(pca["rawMeanF32"])

    use_dual_threshold = raw_dim > dim
    eff_delta = (delta / 2.0) if use_dual_threshold else delta
    min_tau_floor = max(1e-6, 1e-5 * math.sqrt(dim))
    threshold_tau_perp: Optional[float] = None

    if skip_threshold:
        threshold_tau = 1.0
    elif threshold_calibration_folds > 1 and n >= threshold_calibration_folds * 2:
        fold_of = (
            build_cluster_grouped_fold_assignments(
                raw_vectors, n, raw_dim, threshold_calibration_folds, strata_keys, duplicate_keys
            )
            if cv_group_duplicates
            else build_stratified_fold_assignments(n, threshold_calibration_folds, strata_keys)
        )
        cv_sub_distances: List[float] = []
        cv_perp_distances: List[float] = []
        for fold in range(threshold_calibration_folds):
            train_vecs = [raw_vectors[i] for i in range(n) if fold_of[i] != fold]
            val_vecs = [raw_vectors[i] for i in range(n) if fold_of[i] == fold]
            if len(train_vecs) < 2 or len(val_vecs) == 0:
                continue
            fold_pca = fit_pca_residual_basis(train_vecs, raw_dim, dim, projection_seed)
            fold_core = _fit_whitened_subspace_core(fold_pca["projectedCoords"], dim, min_eigen_ratio, True)
            f_sum_res = 0.0
            for rsq in fold_pca["residualSqNorms"]:
                f_sum_res += rsq
            fold_sigma = max(
                math.sqrt(f_sum_res / len(train_vecs)),
                min_eigen_ratio * math.sqrt(fold_core["meanEigen"]),
                1e-6,
            )
            fold_raw_mean = fold_pca["rawMeanF32"]
            fold_basis_rows = fold_pca["pcaBasisRows"]
            fold_mean = fold_core["mean"]
            fold_w_rows = fold_core["wRows"]
            fold_protos = fold_core["prototypesF32"]

            for vec in val_vecs:
                y_buf = [vec[d] - fold_raw_mean[d] for d in range(raw_dim)]
                y_norm_sq = _dot_exact(y_buf, y_buf)
                c_buf = [_dot_exact(fold_basis_rows[r], y_buf) for r in range(dim)]
                c_norm_sq = _dot_exact(c_buf, c_buf)
                z_perp = math.sqrt(max(0.0, y_norm_sq - c_norm_sq)) / max(fold_sigma, 1e-6)
                centered_val = [c_buf[c] - fold_mean[c] for c in range(dim)]
                z = [f32_round(_dot_exact(fold_w_rows[r], centered_val)) for r in range(dim)]
                best_sq = math.inf
                for proto in fold_protos:
                    d_sq = euclidean_distance_sq_unrolled32(z, proto)
                    if d_sq < best_sq:
                        best_sq = d_sq
                d_sub = math.sqrt(best_sq) if math.isfinite(best_sq) else 1e-6
                cv_sub_distances.append(d_sub)
                cv_perp_distances.append(z_perp if math.isfinite(z_perp) else 1e-6)
        cv_sub_distances.sort()
        cv_perp_distances.sort()
        cv_len = len(cv_sub_distances)
        q_idx = min(cv_len - 1, max(0, math.ceil((cv_len + 1) * (1.0 - eff_delta)) - 1))
        threshold_tau = max(min_tau_floor, cv_sub_distances[q_idx])
        if use_dual_threshold:
            threshold_tau_perp = max(1e-6, cv_perp_distances[q_idx])
    else:
        loo_sub_distances: List[float] = []
        loo_perp_distances: List[float] = []
        res_sq_norms = pca["residualSqNorms"]
        sigma_denom = max(residual_sigma, 1e-6)
        for i in range(n):
            zi = prototypes_f32[i]
            best_sq = math.inf
            for j in range(n):
                if i == j:
                    continue
                d_sq = euclidean_distance_sq_unrolled32(zi, prototypes_f32[j])
                if d_sq < best_sq:
                    best_sq = d_sq
            d_sub = math.sqrt(best_sq) if math.isfinite(best_sq) else 1e-6
            z_perp = math.sqrt(res_sq_norms[i]) / sigma_denom
            loo_sub_distances.append(d_sub)
            loo_perp_distances.append(z_perp if math.isfinite(z_perp) else 1e-6)

        loo_sub_distances.sort()
        loo_perp_distances.sort()
        q_idx = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - eff_delta)) - 1))
        threshold_tau = max(min_tau_floor, loo_sub_distances[q_idx])
        if use_dual_threshold:
            threshold_tau_perp = max(1e-6, loo_perp_distances[q_idx])

    out_stats: Dict[str, Any] = {
        "prototypeCount": n,
        "shrinkageBeta": core["shrinkageBeta"],
        "thresholdTau": threshold_tau,
        "mean": core["mean"],
        "whiteningMatrix": core["whiteningMatrix"],
        "prototypes": core["prototypes"],
        "pcaBasisF32Base64": pca_basis_b64,
        "rawMeanF32Base64": raw_mean_b64,
        "residualSigma": residual_sigma,
    }
    if threshold_tau_perp is not None:
        out_stats["thresholdTauPerp"] = threshold_tau_perp
    return out_stats


def fit_whitened_ood_index(
    vectors: Sequence[Sequence[float]],
    feature_source: str,
    delta: float = 0.05,
    softening_scale_s: float = 1.5,
    min_eigen_ratio: Optional[float] = None,
    languages: Optional[Sequence[str]] = None,
    min_language_samples: int = 20,
    threshold_calibration_folds: int = 1,
    projection_dim: Optional[int] = None,
    projection_seed: int = DEFAULT_SPARSE_JL_SEED,
    strata_keys: Optional[Sequence[str]] = None,
    l2_normalize_input: bool = False,
    projection_mode: Optional[str] = None,
    cv_group_duplicates: bool = False,
    duplicate_keys: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if feature_source not in VALID_FEATURE_SOURCES:
        raise ValueError(f"Invalid feature_source '{feature_source}'")
    n = len(vectors)
    if n < 2:
        raise ValueError("Fitting OOD index requires at least 2 vectors.")
    if min_language_samples < 2:
        raise ValueError(f"min_language_samples must be >= 2 (got {min_language_samples}).")
    if not (1 <= threshold_calibration_folds <= 20):
        raise ValueError(f"threshold_calibration_folds must be in [1, 20] (got {threshold_calibration_folds}).")
    if projection_dim is not None and (not isinstance(projection_dim, int) or isinstance(projection_dim, bool) or projection_dim < 1):
        raise ValueError(f"projection_dim must be an integer >= 1 (got {projection_dim})")
    if not isinstance(projection_seed, int) or isinstance(projection_seed, bool) or projection_seed < 0 or projection_seed > 0xFFFFFFFF:
        raise ValueError(f"projection_seed must be a uint32 integer (got {projection_seed})")
    if projection_mode is not None and projection_mode not in VALID_PROJECTION_MODES:
        raise ValueError(
            f"projection_mode must be 'pca_residual', 'sparse_jl', or 'leading_slice' (got {projection_mode})"
        )
    if not isinstance(l2_normalize_input, bool):
        raise ValueError(f"l2_normalize_input must be a boolean (got {l2_normalize_input})")
    if not isinstance(cv_group_duplicates, bool):
        raise ValueError(f"cv_group_duplicates must be a boolean (got {cv_group_duplicates})")
    raw_dim = len(vectors[0])
    if raw_dim < 1:
        raise ValueError("Vector dimension must be >= 1.")

    for i, v in enumerate(vectors):
        if len(v) != raw_dim:
            raise ValueError(f"Vector {i} has dimension {len(v)}, expected {raw_dim}")
        for d, val in enumerate(v):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite value in vector {i} at dim {d}")

    if languages is not None:
        if len(languages) != n:
            raise ValueError(f"languages length ({len(languages)}) must match vectors length ({n})")
        for i, lang in enumerate(languages):
            if lang not in VALID_LANGUAGES:
                raise ValueError(f"Invalid language '{lang}' at index {i}")
    if strata_keys is not None:
        if len(strata_keys) != n:
            raise ValueError(f"strata_keys length ({len(strata_keys)}) must match vectors length ({n})")
        for i, sk in enumerate(strata_keys):
            if not isinstance(sk, str) or len(sk) == 0:
                raise ValueError(f"Invalid stratum key at index {i}")
    if duplicate_keys is not None:
        if len(duplicate_keys) != n:
            raise ValueError(f"duplicate_keys length ({len(duplicate_keys)}) must match vectors length ({n})")
        for i, dk in enumerate(duplicate_keys):
            if not isinstance(dk, str):
                raise ValueError(f"Invalid duplicate key at index {i}")

    raw_projection_mode = projection_mode
    resolved_mode = raw_projection_mode if raw_projection_mode is not None else "pca_residual"
    if projection_dim is not None:
        effective_projection_dim: Optional[int] = (
            min(projection_dim, raw_dim) if resolved_mode == "pca_residual" else projection_dim
        )
    elif (
        resolved_mode == "pca_residual"
        and raw_dim > 64
        and (raw_projection_mode == "pca_residual" or feature_source != "signed_ngram_jl_128d")
    ):
        effective_projection_dim = 64 if n >= 256 else 32
    else:
        effective_projection_dim = None

    use_pca_residual = effective_projection_dim is not None and resolved_mode == "pca_residual"
    resolved_min_eigen_ratio = (
        min_eigen_ratio
        if min_eigen_ratio is not None
        else (0.05 if use_pca_residual else 1e-4)
    )
    if not math.isfinite(resolved_min_eigen_ratio) or resolved_min_eigen_ratio <= 0.0 or resolved_min_eigen_ratio > 1.0:
        raise ValueError(f"min_eigen_ratio must be in (0, 1] (got {resolved_min_eigen_ratio}).")

    if effective_projection_dim is not None and resolved_mode == "leading_slice" and effective_projection_dim > raw_dim:
        raise ValueError(
            f"projection_dim ({effective_projection_dim}) exceeds vector dimension ({raw_dim}) for leading_slice mode."
        )

    dim = effective_projection_dim if effective_projection_dim is not None else raw_dim
    global_strata = strata_keys if strata_keys is not None else (languages if languages is not None else None)

    language_sub_indices: Dict[str, Dict[str, Any]] = {}
    if use_pca_residual:
        normalized_inputs: Sequence[Sequence[float]] = (
            [l2_normalize_vector(v) for v in vectors] if l2_normalize_input else vectors
        )
        global_stats = _fit_single_pca_residual_stats(
            normalized_inputs,
            raw_dim,
            dim,
            delta,
            resolved_min_eigen_ratio,
            projection_seed,
            threshold_calibration_folds,
            global_strata,
            cv_group_duplicates,
            duplicate_keys,
        )
        if languages is not None:
            for lang in ("ar", "en"):
                lang_vectors = [normalized_inputs[i] for i in range(n) if languages[i] == lang]
                lang_strata = (
                    [strata_keys[i] for i in range(n) if languages[i] == lang]
                    if strata_keys is not None
                    else None
                )
                lang_dups = (
                    [duplicate_keys[i] for i in range(n) if languages[i] == lang]
                    if duplicate_keys is not None
                    else None
                )
                if len(lang_vectors) >= min_language_samples:
                    language_sub_indices[lang] = _fit_single_pca_residual_stats(
                        lang_vectors,
                        raw_dim,
                        dim,
                        delta,
                        resolved_min_eigen_ratio,
                        projection_seed,
                        threshold_calibration_folds,
                        lang_strata,
                        cv_group_duplicates,
                        lang_dups,
                    )
    else:
        working_vectors = (
            [
                _project_ood_input_vector(
                    v,
                    effective_projection_dim,
                    resolved_mode,
                    projection_seed,
                    l2_normalize_input,
                )
                for v in vectors
            ]
            if (effective_projection_dim is not None or l2_normalize_input)
            else vectors
        )
        global_stats = _fit_single_whitened_stats(
            working_vectors,
            dim,
            delta,
            resolved_min_eigen_ratio,
            threshold_calibration_folds,
            global_strata,
            cv_group_duplicates,
            duplicate_keys,
        )
        if languages is not None:
            for lang in ("ar", "en"):
                lang_vectors = [working_vectors[i] for i in range(n) if languages[i] == lang]
                lang_strata = (
                    [strata_keys[i] for i in range(n) if languages[i] == lang]
                    if strata_keys is not None
                    else None
                )
                lang_dups = (
                    [duplicate_keys[i] for i in range(n) if languages[i] == lang]
                    if duplicate_keys is not None
                    else None
                )
                if len(lang_vectors) >= min_language_samples:
                    language_sub_indices[lang] = _fit_single_whitened_stats(
                        lang_vectors,
                        dim,
                        delta,
                        resolved_min_eigen_ratio,
                        threshold_calibration_folds,
                        lang_strata,
                        cv_group_duplicates,
                        lang_dups,
                    )

    proj_meta: Dict[str, Any] = {}
    if effective_projection_dim is not None:
        proj_meta["inputDimension"] = raw_dim
        if resolved_mode == "pca_residual":
            proj_meta["projectionMode"] = resolved_mode
            proj_meta["projectionSeed"] = projection_seed
        elif resolved_mode != "sparse_jl":
            proj_meta["projectionMode"] = resolved_mode
        else:
            proj_meta["projectionSeed"] = projection_seed
    if l2_normalize_input:
        proj_meta["l2NormalizeInput"] = True

    warn_set = set()
    if resolved_min_eigen_ratio >= 0.95:
        warn_set.add(f"MIN_EIGEN_RATIO_HIGH:minEigenRatio={resolved_min_eigen_ratio:.4f}")
    if (
        raw_dim > 64
        and not use_pca_residual
        and (feature_source != "signed_ngram_jl_128d" or raw_projection_mode is not None)
    ):
        warn_set.add(
            f"NON_PCA_RESIDUAL_HIGH_DIM:rawDim={raw_dim},mode={raw_projection_mode or 'none'}"
        )
    diagnostics = {"warnings": sorted(warn_set)}

    payload: Dict[str, Any] = {
        "schemaVersion": 1,
        "featureSource": feature_source,
        "dimension": dim,
        **proj_meta,
        "prototypeCount": global_stats["prototypeCount"],
        "delta": delta,
        "softeningScaleS": softening_scale_s,
        "minEigenRatio": resolved_min_eigen_ratio,
        "shrinkageBeta": global_stats["shrinkageBeta"],
        "thresholdTau": global_stats["thresholdTau"],
        "mean": global_stats["mean"],
        "whiteningMatrix": global_stats["whiteningMatrix"],
        "prototypes": global_stats["prototypes"],
    }
    if "thresholdTauPerp" in global_stats:
        payload["thresholdTauPerp"] = global_stats["thresholdTauPerp"]
    if "pcaBasisF32Base64" in global_stats:
        payload["pcaBasisF32Base64"] = global_stats["pcaBasisF32Base64"]
    if "rawMeanF32Base64" in global_stats:
        payload["rawMeanF32Base64"] = global_stats["rawMeanF32Base64"]
    if "residualSigma" in global_stats:
        payload["residualSigma"] = global_stats["residualSigma"]
    if threshold_calibration_folds > 1:
        payload["thresholdCalibrationFolds"] = threshold_calibration_folds
    if language_sub_indices:
        payload["minLanguageSamples"] = min_language_samples
        payload["languageSubIndices"] = language_sub_indices
    payload["diagnostics"] = diagnostics

    return {
        **payload,
        "artifactSha256": compute_canonical_sha256(payload),
    }


def load_vectors_languages_and_strata(
    path: Path,
) -> Tuple[List[List[float]], Optional[List[str]], Optional[List[str]]]:
    raw = path.read_text(encoding="utf-8").strip()
    if raw.startswith("["):
        data = json.loads(raw)
        return [[float(x) for x in row] for row in data], None, None
    vectors: List[List[float]] = []
    languages: List[Optional[str]] = []
    strata: List[Optional[str]] = []
    for line_num, line in enumerate(raw.splitlines(), start=1):
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        if isinstance(obj, list):
            vectors.append([float(x) for x in obj])
            languages.append(None)
            strata.append(None)
        else:
            vec = obj.get("vector", obj.get("embedding"))
            vectors.append([float(x) for x in vec])
            lang = obj.get("language")
            if lang is not None and lang not in VALID_LANGUAGES:
                raise ValueError(f"Line {line_num}: invalid language '{lang}'")
            languages.append(lang)
            stratum = obj.get("stratumKey") or obj.get("stratum")
            if stratum is None and lang is not None:
                raw_qtype = obj.get("questionType", obj.get("question_type", obj.get("type", obj.get("primitive"))))
                if isinstance(raw_qtype, str) and raw_qtype:
                    norm_qtype = "noul" if raw_qtype == "boolean" else raw_qtype
                    stratum = f"{lang}:{norm_qtype}"
            strata.append(str(stratum) if isinstance(stratum, str) and stratum else None)
    resolved_langs = [str(lang) for lang in languages] if languages and all(lang is not None for lang in languages) else None
    resolved_strata = [str(st) for st in strata] if strata and all(st is not None for st in strata) else None
    return vectors, resolved_langs, resolved_strata


def load_vectors_and_languages(path: Path) -> Tuple[List[List[float]], Optional[List[str]]]:
    vectors, languages, _ = load_vectors_languages_and_strata(path)
    return vectors, languages


def load_vectors(path: Path) -> List[List[float]]:
    vectors, _ = load_vectors_and_languages(path)
    return vectors


def _parse_projection_dim(raw: str) -> Union[str, int]:
    cleaned = raw.strip()
    if cleaned.lower() == "auto":
        return "auto"
    val = int(cleaned)
    if val < 1:
        raise argparse.ArgumentTypeError(f"--projection-dim must be >= 1 or 'auto' (got {raw})")
    return val


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build Ledoit-Wolf whitened Mahalanobis OOD artifact JSON.")
    parser.add_argument("--input", type=Path, required=True, help="JSONL or JSON array of calibration embeddings")
    parser.add_argument(
        "--feature-source",
        choices=sorted(VALID_FEATURE_SOURCES),
        required=True,
        help="Exact OodFeatureSource contract identifier",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output OodIndexArtifact JSON path")
    parser.add_argument("--delta", type=float, default=0.05)
    parser.add_argument("--softening-scale", type=float, default=1.5)
    parser.add_argument(
        "--min-eigen-ratio",
        type=float,
        default=None,
        help="Minimum eigenvalue floor ratio (default: 0.05 for pca_residual, 1e-4 for sparse_jl/leading_slice)",
    )
    parser.add_argument("--min-language-samples", type=int, default=20)
    parser.add_argument(
        "--threshold-cv-folds",
        type=int,
        default=1,
        help="Out-of-fold CV folds on cal to prevent Wishart in-sample tau overfitting (default: 1 = LOO)",
    )
    parser.add_argument(
        "--per-language",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fit per-language sub-indices when all calibration vectors carry language tags (default: enabled)",
    )
    parser.add_argument(
        "--stratify-cv",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stratify threshold CV folds across language/questionType strata when present (default: enabled)",
    )
    parser.add_argument(
        "--projection-dim",
        type=_parse_projection_dim,
        default=None,
        help="Optional projection target dimension (integer >= 1 or 'auto' for 32/64)",
    )
    parser.add_argument(
        "--projection-seed",
        type=lambda v: int(v, 0),
        default=DEFAULT_SPARSE_JL_SEED,
        help="Optional uint32 deterministic seed for pca_residual / sparse_jl projection",
    )
    parser.add_argument(
        "--projection-mode",
        choices=sorted(VALID_PROJECTION_MODES),
        default=None,
        help="Dimensionality reduction mode: pca_residual (default when projecting), sparse_jl, or leading_slice",
    )
    parser.add_argument(
        "--l2-normalize-input",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="L2-normalize OOD feature vectors prior to whitening (and after leading_slice)",
    )
    parser.add_argument(
        "--ood-cv-group-duplicates",
        action="store_true",
        default=False,
        help="Group clustered near-duplicate calibration templates together within OOD CV folds",
    )
    args = parser.parse_args(argv)

    vectors, languages, strata_keys = load_vectors_languages_and_strata(args.input)
    raw_dim = len(vectors[0]) if vectors else 0
    if args.projection_dim == "auto":
        if args.feature_source in {"native_hidden_state", "external_embedder"} and raw_dim > 64:
            resolved_projection_dim: Optional[int] = 64 if len(vectors) >= 256 else 32
        else:
            resolved_projection_dim = None
    else:
        resolved_projection_dim = args.projection_dim
    artifact = fit_whitened_ood_index(
        vectors=vectors,
        feature_source=args.feature_source,
        delta=args.delta,
        softening_scale_s=args.softening_scale,
        min_eigen_ratio=args.min_eigen_ratio,
        languages=languages if args.per_language else None,
        min_language_samples=args.min_language_samples,
        threshold_calibration_folds=args.threshold_cv_folds,
        projection_dim=resolved_projection_dim,
        projection_seed=args.projection_seed,
        strata_keys=strata_keys if args.stratify_cv else None,
        l2_normalize_input=bool(args.l2_normalize_input),
        projection_mode=args.projection_mode,
        cv_group_duplicates=bool(args.ood_cv_group_duplicates),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    lang_summary = {}
    for lang, sub in artifact.get("languageSubIndices", {}).items():
        lang_summary[lang] = {
            "prototypeCount": sub["prototypeCount"],
            "shrinkageBeta": round(sub["shrinkageBeta"], 6),
            "thresholdTau": round(sub["thresholdTau"], 6),
        }

    print(
        json.dumps(
            {
                "oodIndexPath": str(args.out),
                "featureSource": artifact["featureSource"],
                "dimension": artifact["dimension"],
                "prototypeCount": artifact["prototypeCount"],
                "shrinkageBeta": round(artifact["shrinkageBeta"], 6),
                "thresholdTau": round(artifact["thresholdTau"], 6),
                "languageSubIndices": lang_summary,
                "artifactSha256": artifact["artifactSha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
