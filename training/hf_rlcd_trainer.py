#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Wave 3.3 / Wave 3.4 Full-Depth HF RLCD Trainer.

Trains full-depth Gemma 4 decision adapters in bf16 (seqLen = 4096-8192 with 65%/35%
head/tail middle-truncation, topK = all layers with unfrozen K/V projections):
  - Default Flagship (`4B`): google/gemma-4-E4B-it (42/42 layers, mid_lid = 23,
    shared-KV blk.24..41 + k_eq_v blk.{5,11,17,23} -> 254 target modules).
  - Open-Source Scale-Up Profile (`12B`): google/gemma-4-12b-it (48/48 layers, mid_lid = 26,
    k_eq_v blk.{5,11,17,23,29,35,41,47} -> 328 target modules).

Optimizes the 6-Term RLCD + Soft-KD + ECE-Safe Paired Flip + Mid-Layer EWC Loss:
  L = L_CE + alpha * L_KD + lambda_coh * L_coh + lambda_flip * L_flip
      + lambda_perm * L_perm + lambda_cal * (L_Brier + L_RPS + lambda_l2 * ||z||^2)
      + lambda_ewc * L_ewc  (anchoring layers 0..mid_lid)

Exports HF PEFT LoRA + unmerged GGML_TYPE_F16 GGUF v3 LoRA + optional merged weights.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import json
import math
import os
import random
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gguf_lora_io as glio  # noqa: E402
import schema_validator as sv  # noqa: E402

HF_TO_GGUF_PROJ: Dict[str, str] = {
    "q_proj": "attn_q",
    "k_proj": "attn_k",
    "v_proj": "attn_v",
    "o_proj": "attn_output",
    "gate_proj": "ffn_gate",
    "up_proj": "ffn_up",
    "down_proj": "ffn_down",
}

MAX_SCORE_CE_WEIGHT = 1.0
MAX_RAG_SCORE_CE_WEIGHT = 1.5
MAX_LAMBDA_RPS = 1.0
RAG_SCORE_SOURCE_FAMILIES: frozenset[str] = frozenset(
    {
        "v63_retrieval_evidence_grade",
        "oss_rich_evidence_grade",
        "gcc_rich_arabic_evidence",
    }
)
EXPECTED_E4B_K_EQ_V_LAYERS: Tuple[int, ...] = (5, 11, 17, 23)
EXPECTED_12B_K_EQ_V_LAYERS: Tuple[int, ...] = (5, 11, 17, 23, 29, 35, 41, 47)
COT_OPEN_TAG = "<|channel>thought\n"
COT_CLOSE_TAG = "<channel|>"


@dataclasses.dataclass(frozen=True)
class Gemma4FullDepthProfile:
    key: str
    hf_model_id: str
    architecture: str
    num_layers: int
    mid_lid: int
    shared_kv_layers: int
    k_eq_v_stride: int
    hidden_size: int
    expected_target_modules: int
    conditional_gate: Optional[str] = None


FULL_DEPTH_PROFILES: Dict[str, Gemma4FullDepthProfile] = {
    "e4b": Gemma4FullDepthProfile(
        key="e4b",
        hf_model_id="google/gemma-4-E4B-it",
        architecture="gemma4",
        num_layers=42,
        mid_lid=23,
        shared_kv_layers=18,
        k_eq_v_stride=6,
        hidden_size=2560,
        expected_target_modules=254,
        conditional_gate=None,
    ),
    "12b": Gemma4FullDepthProfile(
        key="12b",
        hf_model_id="google/gemma-4-12b-it",
        architecture="gemma4",
        num_layers=48,
        mid_lid=26,
        shared_kv_layers=0,
        k_eq_v_stride=6,
        hidden_size=3840,
        expected_target_modules=328,
        conditional_gate=None,
    ),
}


def build_gemma4_layer_topology(profile: Gemma4FullDepthProfile) -> List[str]:
    """
    Build exact HF PEFT target module names across all layers of E4B (42/42) or 12B (48/48),
    omitting k_proj/v_proj on E4B shared-KV blk.24..41 and v_proj on k_eq_v full-attention layers.
    """
    n_kv_from_start = profile.num_layers - profile.shared_kv_layers
    modules: List[str] = []
    for l_idx in range(profile.num_layers):
        has_kv = l_idx < n_kv_from_start
        is_k_eq_v = profile.k_eq_v_stride > 0 and ((l_idx % profile.k_eq_v_stride) == (profile.k_eq_v_stride - 1))
        attn_targets = ["q_proj"]
        if has_kv:
            attn_targets.append("k_proj")
            if not is_k_eq_v:
                attn_targets.append("v_proj")
        attn_targets.append("o_proj")
        for proj in attn_targets:
            modules.append(f"model.layers.{l_idx}.self_attn.{proj}")
        for mlp_proj in ("gate_proj", "up_proj", "down_proj"):
            modules.append(f"model.layers.{l_idx}.mlp.{mlp_proj}")
    return modules


def discover_lora_target_modules(model: Any, profile: Optional[Gemma4FullDepthProfile] = None) -> List[str]:
    """
    Dynamically inspect an instantiated HF model (or duck-typed module tree) for Linear
    submodules inside attention & MLP blocks, respecting shared-KV and k_eq_v omissions
    while strictly excluding vision_tower and audio_tower modules.
    """
    discovered: List[str] = []
    named_mods = list(model.named_modules()) if hasattr(model, "named_modules") else []
    layer_pattern = re.compile(
        r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )

    for name, mod in named_mods:
        if "vision_tower" in name or "audio_tower" in name:
            continue
        m = layer_pattern.match(name)
        if not m:
            continue
        l_idx = int(m.group(1))
        proj = m.group(3)
        if profile is not None:
            n_kv_from_start = profile.num_layers - profile.shared_kv_layers
            is_k_eq_v = profile.k_eq_v_stride > 0 and ((l_idx % profile.k_eq_v_stride) == (profile.k_eq_v_stride - 1))
            if l_idx >= n_kv_from_start and proj in ("k_proj", "v_proj"):
                continue
            if is_k_eq_v and proj == "v_proj":
                continue
        if mod is not None:
            discovered.append(name)
    return sorted(discovered)


def assert_model_topology_parity(
    model: Any,
    profile: Gemma4FullDepthProfile,
    *,
    target_modules: Sequence[str],
    model_src: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Fail-closed verification of HF model ID, text_config k_eq_v settings, shared-KV layers,
    and exact LoRA target module count (254 for E4B, 328 for 12B) before allocating optimizer state.
    """
    layer_pattern = re.compile(
        r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
    )
    if len(target_modules) != profile.expected_target_modules:
        err_code = "ERR_12B_TOPOLOGY_MISMATCH" if profile.key == "12b" else "ERR_TOPOLOGY_MISMATCH"
        raise RuntimeError(
            f"{err_code}: expected {profile.expected_target_modules} target modules for {profile.hf_model_id}, "
            f"got {len(target_modules)}"
        )

    projs_by_layer: Dict[int, set[str]] = {}
    for mod_name in target_modules:
        m = layer_pattern.match(mod_name)
        if not m:
            err_code = "ERR_12B_TOPOLOGY_MISMATCH" if profile.key == "12b" else "ERR_TOPOLOGY_MISMATCH"
            raise RuntimeError(f"{err_code}: unexpected target module '{mod_name}'")
        projs_by_layer.setdefault(int(m.group(1)), set()).add(m.group(3))

    if len(projs_by_layer) != profile.num_layers or sorted(projs_by_layer.keys()) != list(range(profile.num_layers)):
        err_code = "ERR_12B_TOPOLOGY_MISMATCH" if profile.key == "12b" else "ERR_TOPOLOGY_MISMATCH"
        raise RuntimeError(
            f"{err_code}: expected layers 0..{profile.num_layers - 1}, got {len(projs_by_layer)} layers"
        )

    config = getattr(model, "config", None)
    text_cfg = getattr(config, "text_config", config) if config is not None else None

    if profile.key == "12b":
        if profile.hf_model_id != "google/gemma-4-12b-it":
            raise RuntimeError(f"ERR_12B_TOPOLOGY_MISMATCH: expected profile hf_model_id google/gemma-4-12b-it")
        if model_src is not None and str(model_src).strip():
            src_clean = str(model_src).strip()
            if not Path(src_clean).exists() and src_clean != "google/gemma-4-12b-it":
                raise RuntimeError(
                    f"ERR_12B_TOPOLOGY_MISMATCH: exact HF ID must be google/gemma-4-12b-it (got '{src_clean}')"
                )
        if config is None or text_cfg is None:
            raise RuntimeError("ERR_12B_TOPOLOGY_MISMATCH: model.config.text_config is required for 12B verification")
        name_or_path = getattr(config, "_name_or_path", None)
        if isinstance(name_or_path, str) and name_or_path.strip() and not Path(name_or_path.strip()).exists():
            if "/" in name_or_path.strip() and name_or_path.strip() != "google/gemma-4-12b-it":
                raise RuntimeError(
                    f"ERR_12B_TOPOLOGY_MISMATCH: config._name_or_path must be google/gemma-4-12b-it (got '{name_or_path}')"
                )
        cfg_layers = getattr(text_cfg, "num_hidden_layers", None)
        if cfg_layers != 48:
            raise RuntimeError(f"ERR_12B_TOPOLOGY_MISMATCH: text_config.num_hidden_layers must be 48 (got {cfg_layers!r})")

        k_eq_v_attrs = [getattr(text_cfg, attr) for attr in ("attention_k_eq_v", "use_k_eq_v", "k_eq_v") if hasattr(text_cfg, attr) and getattr(text_cfg, attr) is not None]
        if not k_eq_v_attrs or any(not bool(v) for v in k_eq_v_attrs):
            raise RuntimeError(
                "ERR_12B_TOPOLOGY_MISMATCH: config.text_config must enable k_eq_v (attention_k_eq_v=True) for 12B"
            )
        layer_types = getattr(text_cfg, "layer_types", None)
        if layer_types is not None:
            full_indices = tuple(i for i, lt in enumerate(layer_types) if lt == "full_attention")
            if len(layer_types) != 48 or full_indices != EXPECTED_12B_K_EQ_V_LAYERS:
                raise RuntimeError(
                    f"ERR_12B_TOPOLOGY_MISMATCH: expected full_attention k_eq_v layers {EXPECTED_12B_K_EQ_V_LAYERS}, "
                    f"got {full_indices}"
                )

        k_eq_v_set = set(EXPECTED_12B_K_EQ_V_LAYERS)
        for l_idx in range(48):
            projs = projs_by_layer[l_idx]
            for req_proj in ("q_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
                if req_proj not in projs:
                    raise RuntimeError(f"ERR_12B_TOPOLOGY_MISMATCH: layer {l_idx} missing {req_proj}")
            if l_idx in k_eq_v_set and "v_proj" in projs:
                raise RuntimeError(f"ERR_12B_TOPOLOGY_MISMATCH: blk.{l_idx} must omit v_proj under k_eq_v")
            if l_idx not in k_eq_v_set and "v_proj" not in projs:
                raise RuntimeError(f"ERR_12B_TOPOLOGY_MISMATCH: blk.{l_idx} missing v_proj")

    elif profile.key == "e4b":
        n_kv_from_start = profile.num_layers - profile.shared_kv_layers
        e4b_k_eq_v = set(EXPECTED_E4B_K_EQ_V_LAYERS)
        for l_idx in range(profile.num_layers):
            projs = projs_by_layer[l_idx]
            if l_idx >= n_kv_from_start and ("k_proj" in projs or "v_proj" in projs):
                raise RuntimeError(f"ERR_TOPOLOGY_MISMATCH: E4B shared-KV blk.{l_idx} must omit k_proj/v_proj")
            if l_idx in e4b_k_eq_v and "v_proj" in projs:
                raise RuntimeError(f"ERR_TOPOLOGY_MISMATCH: E4B blk.{l_idx} must omit v_proj")

    return {
        "modelSize": profile.key,
        "hfModelId": profile.hf_model_id,
        "targetModuleCount": len(target_modules),
        "numLayers": profile.num_layers,
        "midLid": profile.mid_lid,
        "kEqVLayers": list(EXPECTED_12B_K_EQ_V_LAYERS if profile.key == "12b" else EXPECTED_E4B_K_EQ_V_LAYERS),
    }


# ---------------------------------------------------------------------------
# 65% / 35% Head/Tail Middle-Truncation (Preserves Question + Options + Answer: [)
# ---------------------------------------------------------------------------


def apply_head_tail_truncation(token_ids: Sequence[int], max_seq_len: int, *, head_ratio: float = 0.65) -> List[int]:
    """Preserve head 65% and tail 35% whenever sequence exceeds `max_seq_len`."""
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


def inject_cot_thought_into_prompt(prompt: str, cot_thought: str) -> Tuple[str, str, str]:
    """
    Split a serialized `gemma_turn` prompt at its `<|channel>thought\\n<channel|>` marker into
    `(prefix_with_open_tag, thought_plus_close_tag, answer_suffix)` for supervised concise-CoT LM training.
    """
    marker = f"{COT_OPEN_TAG}{COT_CLOSE_TAG}"
    idx = prompt.rfind(marker)
    if idx < 0:
        raise ValueError("ERR_COT_TEMPLATE_MISSING: prompt lacks `<|channel>thought\\n<channel|>` delimiter")
    clean_thought = cot_thought.strip()
    if not clean_thought:
        raise ValueError("ERR_COT_THOUGHT_EMPTY: cot_thought must be non-empty")
    prefix = prompt[: idx + len(COT_OPEN_TAG)]
    thought_segment = f"{clean_thought}{COT_CLOSE_TAG}"
    suffix = prompt[idx + len(marker) :]
    return prefix, thought_segment, suffix


def build_cot_training_sequence(
    prompt: str,
    cot_thought: Optional[str],
    tokenizer: Any,
    max_seq_len: int,
    *,
    enable_cot: bool = True,
) -> Tuple[List[int], List[int]]:
    """
    Encode a prompt plus optional pre-answer concise CoT rationale and return `(input_ids, lm_labels)`
    where `lm_labels` masks prompt/suffix tokens with `-100` and supervises strictly the pre-answer
    `<|channel>thought` tokens plus `<channel|>`. When `enable_cot` is False, `cot_thought` is ignored
    and plain System-1 truncation is applied with all `-100` labels.
    """
    if max_seq_len < 16:
        raise ValueError("max_seq_len must be >= 16")
    if (not enable_cot) or not isinstance(cot_thought, str) or not cot_thought.strip():
        ids = apply_head_tail_truncation(tokenizer.encode(prompt, add_special_tokens=True), max_seq_len)
        return ids, [-100] * len(ids)

    prefix, thought_seg, suffix = inject_cot_thought_into_prompt(prompt, cot_thought)
    prefix_ids = list(tokenizer.encode(prefix, add_special_tokens=True))
    thought_ids = list(tokenizer.encode(thought_seg, add_special_tokens=False))
    suffix_ids = list(tokenizer.encode(suffix, add_special_tokens=False))
    tail_len = len(thought_ids) + len(suffix_ids)
    if len(prefix_ids) + tail_len > max_seq_len:
        max_prefix = max_seq_len - tail_len
        if max_prefix >= 16:
            prefix_ids = apply_head_tail_truncation(prefix_ids, max_prefix)
        else:
            keep_prefix = max(1, min(len(prefix_ids), max_seq_len // 4))
            prefix_ids = prefix_ids[-keep_prefix:]
            rem = max_seq_len - len(prefix_ids)
            max_thought = max(1, rem - len(suffix_ids))
            thought_ids = thought_ids[:max_thought]
            if len(prefix_ids) + len(thought_ids) + len(suffix_ids) > max_seq_len:
                suffix_ids = suffix_ids[-(max_seq_len - len(prefix_ids) - len(thought_ids)) :]
    ids = prefix_ids + thought_ids + suffix_ids
    lm_labels = ([-100] * len(prefix_ids)) + thought_ids + ([-100] * len(suffix_ids))
    return ids, lm_labels


def compute_cot_lm_loss(seq_logits: Any, lm_labels: Any) -> Any:
    """Compute shifted next-token cross-entropy strictly over active pre-answer thought tokens (`lm_labels != -100`)."""
    import torch
    import torch.nn.functional as F

    if seq_logits.shape[1] < 2:
        return torch.zeros((), dtype=torch.float32, device=seq_logits.device)
    shift_labels = lm_labels[:, 1:].reshape(-1)
    active_mask = shift_labels != -100
    if not bool(active_mask.any().item()):
        return torch.zeros((), dtype=torch.float32, device=seq_logits.device)
    active_logits = seq_logits[:, :-1, :].reshape(-1, seq_logits.shape[-1])[active_mask].float()
    return F.cross_entropy(active_logits, shift_labels[active_mask])


# ---------------------------------------------------------------------------
# Co-Located Pair Sampler & Stratified 35K Pilot Builder
# ---------------------------------------------------------------------------


def build_pair_clusters(records: Sequence[Dict[str, Any]]) -> List[List[int]]:
    """
    Group indices so contrast pairs (contrast_pair_id), complement/permuted pairs (pair_id),
    and radix Pass-1/Pass-2 records remain co-located inside the same microbatch and split.
    """
    groups: Dict[str, List[int]] = {}
    order: List[str] = []
    for idx, rec in enumerate(records):
        cid = rec.get("contrast_pair_id")
        pid = rec.get("pair_id")
        if isinstance(cid, str) and cid.strip():
            key = f"contrast:{cid.strip()}"
        elif isinstance(pid, str) and pid.strip():
            key = f"pair:{pid.strip()}"
        else:
            key = f"single:{idx}"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(idx)
    return [groups[k] for k in order]


def compute_left_pad_position_ids(attn_mask: Any) -> Any:
    """Compute explicit 0-indexed position_ids for left-padded batches so SWA/RoPE match unpadded sequences."""
    return (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)


class ColocatedPairBatchSampler:
    """Deterministic length-bucketed microbatch sampler guaranteeing paired records land in the same batch."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        *,
        batch_size: int = 8,
        shuffle: bool = True,
        seed: int = 20261126,
        length_bucket_size: int = 256,
    ) -> None:
        if batch_size < 2:
            raise ValueError("batch_size must be >= 2 to co-locate paired records")
        self.clusters = build_pair_clusters(records)
        self._cluster_lengths = [
            max((len(str(records[i].get("prompt", ""))) for i in c), default=0)
            for c in self.clusters
        ]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.length_bucket_size = max(0, int(length_bucket_size))

    def iter_batches(self, epoch: int = 0) -> Iterator[List[int]]:
        if self.length_bucket_size <= 0:
            clusters = [list(c) for c in self.clusters]
            if self.shuffle:
                rng = random.Random(self.seed + epoch)
                rng.shuffle(clusters)
            cur: List[int] = []
            for cluster in clusters:
                if cur and len(cur) + len(cluster) > self.batch_size:
                    yield cur
                    cur = []
                cur.extend(cluster)
                if len(cur) >= self.batch_size:
                    yield cur
                    cur = []
            if cur:
                yield cur
            return

        rng = random.Random(self.seed + epoch)
        sorted_cids = sorted(range(len(self.clusters)), key=lambda ci: self._cluster_lengths[ci])
        batches: List[List[int]] = []
        for start in range(0, len(sorted_cids), self.length_bucket_size):
            bucket = sorted_cids[start : start + self.length_bucket_size]
            if self.shuffle:
                rng.shuffle(bucket)
            cur = []
            for ci in bucket:
                cluster = list(self.clusters[ci])
                if cur and len(cur) + len(cluster) > self.batch_size:
                    batches.append(cur)
                    cur = []
                cur.extend(cluster)
                if len(cur) >= self.batch_size:
                    batches.append(cur)
                    cur = []
            if cur:
                batches.append(cur)
        if self.shuffle:
            rng.shuffle(batches)
        for batch in batches:
            yield batch


def build_stratified_pilot_subset(
    records: Sequence[Dict[str, Any]],
    *,
    target_count: int = 35_000,
    seed: int = 20261126,
) -> List[Dict[str, Any]]:
    """
    Build a deterministic, pair-intact stratified pilot subset (Wave 3.3a Pilot)
    stratifying across (track, slice_name, language) while preserving pair integrity.
    """
    if len(records) <= target_count:
        return list(records)
    clusters = build_pair_clusters(records)
    by_stratum: Dict[Tuple[str, str, str], List[List[int]]] = {}
    for cl in clusters:
        r0 = records[cl[0]]
        skey = (
            str(r0.get("track", "default")),
            str(r0.get("slice") or r0.get("slice_name") or r0.get("source_family") or "default"),
            str(r0.get("language", "en")),
        )
        by_stratum.setdefault(skey, []).append(cl)

    rng = random.Random(seed)
    ratio = target_count / float(len(records))
    selected_clusters: List[List[int]] = []
    leftover_clusters: List[List[int]] = []

    for skey in sorted(by_stratum.keys()):
        st_clusters = list(by_stratum[skey])
        rng.shuffle(st_clusters)
        st_total_rows = sum(len(c) for c in st_clusters)
        st_quota = max(len(st_clusters[0]), round(st_total_rows * ratio))
        taken = 0
        for cl in st_clusters:
            if taken < st_quota:
                selected_clusters.append(cl)
                taken += len(cl)
            else:
                leftover_clusters.append(cl)

    total_selected = sum(len(c) for c in selected_clusters)
    if total_selected < target_count and leftover_clusters:
        rng.shuffle(leftover_clusters)
        for cl in leftover_clusters:
            if total_selected >= target_count:
                break
            selected_clusters.append(cl)
            total_selected += len(cl)

    selected_indices: List[int] = []
    for cl in selected_clusters:
        selected_indices.extend(cl)
    selected_indices.sort()
    return [records[i] for i in selected_indices]


# ---------------------------------------------------------------------------
# 6-Term Wave 3.3 Loss (RLCD + Soft-KD + ECE-Safe Paired Flip + EWC Anchor)
# ---------------------------------------------------------------------------


def compute_wave33_loss(
    *,
    student_logits: Any,  # [B, K_max] padded tensor
    valid_k: Sequence[int],
    labels: Any,  # [B] long tensor
    primitives: Sequence[str],
    teacher_probs: Optional[Any] = None,  # [B, K_max] float tensor or None
    has_teacher: Optional[Sequence[bool]] = None,
    pair_roles: Optional[Sequence[Optional[str]]] = None,
    pair_ids: Optional[Sequence[Optional[str]]] = None,
    contrast_pair_ids: Optional[Sequence[Optional[str]]] = None,
    inv_perm_indices: Optional[Sequence[Optional[Sequence[int]]]] = None,
    ewc_delta_sq_sum: Optional[Any] = None,
    alpha_kd: float = 0.5,
    kd_temp: float = 1.5,
    kd_gold_only: bool = False,
    label_smoothing: float = 0.0,
    lambda_coh: float = 1.0,
    lambda_flip: float = 0.75,
    lambda_perm: float = 0.5,
    lambda_cal: float = 0.25,
    lambda_rps: Optional[float] = None,
    lambda_base_kl: float = 0.0,
    lambda_logit_l2: float = 2e-4,
    lambda_ewc: float = 0.08,
    flip_margin: float = 1.25,
    base_logits: Optional[Any] = None,
    is_replay: Optional[Sequence[bool]] = None,
    disable_kd_primitives: Sequence[str] = (),
    skip_kd_on_replay: bool = True,
    skip_kd_on_pairs: bool = True,
    score_ce_weight: float = 1.0,
    rag_score_ce_weight: Optional[float] = None,
    source_families: Optional[Sequence[Optional[str]]] = None,
    normalize_aux_by_batch: bool = True,
    coh_logit_sym_weight: float = 0.5,
    perm_temp: float = 2.0,
    perm_logit_weight: float = 0.65,
    cot_lm_loss: Optional[Any] = None,
    lambda_cot_lm: float = 0.35,
) -> Tuple[Any, Dict[str, float]]:
    """
    Compute the Wave 3.3/3.4 RLCD + Soft-KD + RPS + Flip + Functional Base-KL + Concise-CoT loss over co-located microbatches.
    """
    import torch
    import torch.nn.functional as F

    b_size = student_logits.shape[0]
    device = student_logits.device
    disabled_kd_set = {str(p) for p in disable_kd_primitives}

    ce_terms: List[torch.Tensor] = []
    kd_terms: List[torch.Tensor] = []
    brier_terms: List[torch.Tensor] = []
    rps_terms: List[torch.Tensor] = []
    l2_terms: List[torch.Tensor] = []
    base_kl_terms: List[torch.Tensor] = []
    row_probs: List[torch.Tensor] = []
    row_logits_valid: List[torch.Tensor] = []

    eps = max(0.0, min(0.5, float(label_smoothing)))
    score_w = float(score_ce_weight)
    if not math.isfinite(score_w) or score_w <= 0.0 or score_w > MAX_SCORE_CE_WEIGHT:
        raise ValueError(
            f"ERR_INVALID_SCORE_CE_WEIGHT: score_ce_weight must be in (0.0, {MAX_SCORE_CE_WEIGHT}] (got {score_w})"
        )
    rag_score_w: Optional[float] = float(rag_score_ce_weight) if rag_score_ce_weight is not None else None
    if rag_score_w is not None and (not math.isfinite(rag_score_w) or rag_score_w <= 0.0 or rag_score_w > MAX_RAG_SCORE_CE_WEIGHT):
        raise ValueError(
            f"ERR_INVALID_RAG_SCORE_CE_WEIGHT: rag_score_ce_weight must be in (0.0, {MAX_RAG_SCORE_CE_WEIGHT}] (got {rag_score_w})"
        )
    if lambda_rps is not None:
        lrps_val = float(lambda_rps)
        if not math.isfinite(lrps_val) or lrps_val < 0.0 or lrps_val > MAX_LAMBDA_RPS:
            raise ValueError(
                f"ERR_INVALID_LAMBDA_RPS: lambda_rps must be in [0.0, {MAX_LAMBDA_RPS}] (got {lambda_rps})"
            )
    for i in range(b_size):
        k_i = int(valid_k[i])
        z = student_logits[i, :k_i].float()
        y_idx = int(labels[i].item()) if hasattr(labels[i], "item") else int(labels[i])
        log_p = F.log_softmax(z, dim=-1)
        p = torch.exp(log_p)
        row_probs.append(p)
        row_logits_valid.append(z)

        if eps > 0.0 and k_i >= 2:
            ce_target = torch.full((k_i,), eps / float(k_i), dtype=torch.float32, device=device)
            ce_target[y_idx] += 1.0 - eps
            ce_i = -(ce_target * log_p).sum()
        else:
            ce_i = -log_p[y_idx]
        if str(primitives[i]) == "score":
            sf_i = str(source_families[i]) if (source_families is not None and source_families[i] is not None) else ""
            if rag_score_w is not None and sf_i in RAG_SCORE_SOURCE_FAMILIES:
                if rag_score_w != 1.0:
                    ce_i = ce_i * rag_score_w
            elif score_w != 1.0:
                ce_i = ce_i * score_w
        ce_terms.append(ce_i)
        z_centered = z - z.mean()
        l2_terms.append((z_centered * z_centered).mean())

        one_hot = torch.zeros(k_i, dtype=torch.float32, device=device)
        one_hot[y_idx] = 1.0
        brier_terms.append(((p - one_hot) ** 2).sum())

        if primitives[i] == "score" and k_i > 1:
            cdf_p = torch.cumsum(p, dim=-1)[:-1]
            cdf_y = torch.cumsum(one_hot, dim=-1)[:-1]
            rps_terms.append(((cdf_p - cdf_y) ** 2).mean())

        row_is_replay = is_replay is not None and bool(is_replay[i])
        row_is_pair = pair_roles is not None and pair_roles[i] in ("primary", "complement", "permuted")
        if (
            teacher_probs is not None
            and has_teacher is not None
            and has_teacher[i]
            and str(primitives[i]) not in disabled_kd_set
            and not (skip_kd_on_replay and row_is_replay)
            and not (skip_kd_on_pairs and row_is_pair)
        ):
            t_p = teacher_probs[i, :k_i].float().clamp(min=1e-8)
            t_p = t_p / t_p.sum()
            if (not kd_gold_only) or (int(torch.argmax(t_p).item()) == y_idx):
                t_log_p_T = torch.log(t_p) / kd_temp
                t_p_T = F.softmax(t_log_p_T, dim=-1)
                s_log_p_T = F.log_softmax(z / kd_temp, dim=-1)
                kd_val = (kd_temp * kd_temp) * F.kl_div(s_log_p_T, t_p_T, reduction="sum")
                kd_terms.append(kd_val)

        if base_logits is not None and is_replay is not None and bool(is_replay[i]):
            b_z = base_logits[i, :k_i].float()
            b_p = F.softmax(b_z, dim=-1).clamp(min=1e-8)
            b_p = b_p / b_p.sum()
            base_kl_terms.append(F.kl_div(log_p, b_p, reduction="sum"))

    def _reduce_aux(terms: List[torch.Tensor], pair_level: bool = False) -> torch.Tensor:
        if not terms:
            return torch.zeros((), dtype=torch.float32, device=device)
        stacked = torch.stack(terms)
        if not normalize_aux_by_batch:
            return stacked.mean()
        denom = float(max(1, b_size // 2)) if pair_level else float(max(1, b_size))
        return stacked.sum() / denom

    l_ce = torch.stack(ce_terms).mean()
    l_kd = _reduce_aux(kd_terms, pair_level=False)
    l_brier = torch.stack(brier_terms).mean()
    l_rps = _reduce_aux(rps_terms, pair_level=False)
    l_l2 = torch.stack(l2_terms).mean()
    l_base_kl = _reduce_aux(base_kl_terms, pair_level=False)
    if lambda_rps is None:
        l_cal = l_brier + l_rps + lambda_logit_l2 * l_l2
        rps_contrib = torch.zeros((), dtype=torch.float32, device=device)
    else:
        l_cal = l_brier + lambda_logit_l2 * l_l2
        rps_contrib = float(lambda_rps) * l_rps

    # Restored rlcd_lora_trainer.py L_coh: gold-anchor prob_err^2 + 0.5*|prob_err| + logit antisymmetry (undiluted)
    coh_terms: List[torch.Tensor] = []
    if pair_ids is not None and pair_roles is not None:
        by_pid: Dict[str, Dict[str, int]] = {}
        for i, (pid, role) in enumerate(zip(pair_ids, pair_roles)):
            if pid and role in ("primary", "complement") and valid_k[i] == 2:
                by_pid.setdefault(pid, {})[role] = i
        for grp in by_pid.values():
            if "primary" in grp and "complement" in grp:
                ia, ib = grp["primary"], grp["complement"]
                p_a_yes = row_probs[ia][0]
                p_not_a_yes = row_probs[ib][0]
                y_a = int(labels[ia].item()) if hasattr(labels[ia], "item") else int(labels[ia])
                y_b = int(labels[ib].item()) if hasattr(labels[ib], "item") else int(labels[ib])
                p_a_gold = p_a_yes if y_a == 0 else (1.0 - p_a_yes)
                p_b_gold = p_not_a_yes if y_b == 0 else (1.0 - p_not_a_yes)
                a_is_anchor = bool((p_a_gold.detach() >= p_b_gold.detach()).item())
                p_weak = p_not_a_yes if a_is_anchor else p_a_yes
                p_anchor = (p_a_yes if a_is_anchor else p_not_a_yes).detach()
                prob_err = torch.abs(p_weak - (1.0 - p_anchor))
                coh_val = prob_err ** 2 + 0.5 * prob_err
                if float(coh_logit_sym_weight) > 0.0:
                    z_a = row_logits_valid[ia]
                    z_b = row_logits_valid[ib]
                    delta_a = z_a[0] - z_a[1]
                    delta_not_a = z_b[0] - z_b[1]
                    logit_sym = F.smooth_l1_loss(delta_a + delta_not_a, torch.zeros_like(delta_a), beta=0.5)
                    coh_val = coh_val + float(coh_logit_sym_weight) * logit_sym
                coh_terms.append(coh_val)
    l_coh = torch.stack(coh_terms).mean() if coh_terms else torch.zeros((), dtype=torch.float32, device=device)

    # ECE-safe paired log-odds contrast loss L_flip over co-located contrast pairs
    flip_terms: List[torch.Tensor] = []
    if contrast_pair_ids is not None:
        by_cid: Dict[str, List[int]] = {}
        for i, cid in enumerate(contrast_pair_ids):
            if cid:
                by_cid.setdefault(cid, []).append(i)
        for idxs in by_cid.values():
            if len(idxs) == 2:
                i0, i1 = idxs
                y0 = int(labels[i0].item()) if hasattr(labels[i0], "item") else int(labels[i0])
                y1 = int(labels[i1].item()) if hasattr(labels[i1], "item") else int(labels[i1])
                if y0 != y1 and valid_k[i0] == valid_k[i1]:
                    z0 = row_logits_valid[i0]
                    z1 = row_logits_valid[i1]
                    # Log-odds difference favoring each branch's distinct gold class relative to the sibling gold class
                    d0 = z0[y0] - z0[y1]
                    d1 = z1[y1] - z1[y0]
                    # Smooth softplus hinge on paired log-odds prevents constant predictions without distorting calibration
                    flip_terms.append(F.softplus(flip_margin - d0) + F.softplus(flip_margin - d1))
    l_flip = _reduce_aux(flip_terms, pair_level=True)

    # Restored rlcd_lora_trainer.py L_perm: heated JSD (T=2.0) * T^2 + 0.65 * SmoothL1(z_o_c, z_p_c) (undiluted)
    perm_terms: List[torch.Tensor] = []
    t_perm = max(1e-3, float(perm_temp))
    if pair_ids is not None and pair_roles is not None and inv_perm_indices is not None:
        by_perm: Dict[str, Dict[str, int]] = {}
        for i, (pid, role) in enumerate(zip(pair_ids, pair_roles)):
            if pid and role in ("primary", "permuted"):
                by_perm.setdefault(pid, {})[role] = i
        for grp in by_perm.values():
            if "primary" in grp and "permuted" in grp:
                ip, iq = grp["primary"], grp["permuted"]
                inv = inv_perm_indices[iq]
                if inv is not None and len(inv) == valid_k[ip] == valid_k[iq]:
                    inv_t = torch.tensor(list(inv), dtype=torch.long, device=device)
                    z_o = row_logits_valid[ip]
                    z_p = row_logits_valid[iq][inv_t]
                    log_p_o_t = F.log_softmax(z_o / t_perm, dim=-1)
                    log_p_p_t = F.log_softmax(z_p / t_perm, dim=-1)
                    p_o_t = torch.exp(log_p_o_t)
                    p_p_t = torch.exp(log_p_p_t)
                    log_m_t = torch.log((0.5 * (p_o_t + p_p_t)).clamp(min=1e-7))
                    kl_o_m = torch.sum(p_o_t * (log_p_o_t - log_m_t))
                    kl_p_m = torch.sum(p_p_t * (log_p_p_t - log_m_t))
                    jsd_heated = 0.5 * (kl_o_m + kl_p_m) * (t_perm * t_perm)
                    z_o_c = z_o - z_o.mean()
                    z_p_c = z_p - z_p.mean()
                    logit_sym = F.smooth_l1_loss(z_o_c, z_p_c, beta=0.5)
                    perm_terms.append(jsd_heated + float(perm_logit_weight) * logit_sym)
    l_perm = torch.stack(perm_terms).mean() if perm_terms else torch.zeros((), dtype=torch.float32, device=device)

    l_ewc = ewc_delta_sq_sum if ewc_delta_sq_sum is not None else torch.zeros((), dtype=torch.float32, device=device)
    l_cot_lm = cot_lm_loss.float().to(device) if cot_lm_loss is not None else torch.zeros((), dtype=torch.float32, device=device)

    total = (
        l_ce
        + alpha_kd * l_kd
        + lambda_coh * l_coh
        + lambda_flip * l_flip
        + lambda_perm * l_perm
        + lambda_cal * l_cal
        + rps_contrib
        + lambda_base_kl * l_base_kl
        + lambda_ewc * l_ewc
        + float(lambda_cot_lm) * l_cot_lm
    )
    metrics = {
        "lossTotal": float(total.detach().item()),
        "lossCe": float(l_ce.detach().item()),
        "lossKd": float(l_kd.detach().item()),
        "lossCoh": float(l_coh.detach().item()),
        "lossFlip": float(l_flip.detach().item()),
        "lossPerm": float(l_perm.detach().item()),
        "lossCal": float(l_cal.detach().item()),
        "lossRps": float(l_rps.detach().item()),
        "lossBaseKl": float(l_base_kl.detach().item()),
        "lossEwc": float(l_ewc.detach().item()),
        "lossCotLm": float(l_cot_lm.detach().item()),
    }
    return total, metrics


# ---------------------------------------------------------------------------
# HF PEFT -> GGML_TYPE_F16 GGUF v3 LoRA Export
# ---------------------------------------------------------------------------


def export_peft_state_dict_to_gguf_f16(
    state_dict: Mapping[str, Any],
    *,
    out_path: Path,
    profile: Gemma4FullDepthProfile,
    rank: int,
    alpha: float,
    model_label: Optional[str] = None,
    corpus_sha256: Optional[str] = None,
    dtype: str = "f16",
) -> Dict[str, Any]:
    """
    Convert an HF PEFT LoRA state_dict (`...layers.{L}.{self_attn,mlp}.{proj}.lora_{A,B}...`)
    directly into a llama.cpp-compatible GGUF v3 F16 LoRA file via gguf_lora_io.py.
    """
    pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_(A|B)(?:\.default)?\.weight$")
    by_target: Dict[Tuple[int, str], Dict[str, Any]] = {}
    n_kv_from_start = profile.num_layers - profile.shared_kv_layers

    for key, tensor in state_dict.items():
        if "vision_tower" in key or "audio_tower" in key:
            continue
        m = pat.search(key)
        if not m:
            continue
        l_idx = int(m.group(1))
        hf_proj = m.group(2)
        side = m.group(3)
        gguf_proj = HF_TO_GGUF_PROJ.get(hf_proj)
        if gguf_proj is None:
            continue
        is_k_eq_v = profile.k_eq_v_stride > 0 and ((l_idx % profile.k_eq_v_stride) == (profile.k_eq_v_stride - 1))
        if l_idx >= n_kv_from_start and gguf_proj in ("attn_k", "attn_v"):
            continue
        if is_k_eq_v and gguf_proj == "attn_v":
            continue
        by_target.setdefault((l_idx, gguf_proj), {})[side] = tensor

    lora_pairs: List[Tuple[int, str, Any, Any]] = []
    for (l_idx, gguf_proj) in sorted(by_target.keys()):
        pair = by_target[(l_idx, gguf_proj)]
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Incomplete PEFT LoRA pair at blk.{l_idx}.{gguf_proj}")
        lora_pairs.append((l_idx, gguf_proj, pair["A"], pair["B"]))

    metadata = glio.build_lora_metadata(
        architecture=profile.architecture,
        model_name=model_label or f"J-Decision-{profile.key.upper()} RLCD LoRA",
        base_model_name=profile.hf_model_id,
        base_model_organization="Google",
        alpha=alpha,
        rank=rank,
        num_layers=profile.num_layers,
        hidden_size=profile.hidden_size,
        top_k=profile.num_layers,
        corpus_sha256=corpus_sha256,
    )
    return glio.write_gguf_v3_lora(out_path, metadata, lora_pairs, dtype=dtype)


# ---------------------------------------------------------------------------
# Dry-Run Plan & Full HF Transformers + PEFT Training Loop
# ---------------------------------------------------------------------------


def compute_lr_for_step(
    opt_step: int,
    *,
    lr: float,
    warmup_steps: int,
    total_opt_steps: int,
    schedule: str = "cosine",
) -> float:
    """Compute step learning rate under `cosine` or `wsd` (Warmup-Stable-Decay, final 20% decay)."""
    base_lr = float(lr)
    min_lr = 0.1 * base_lr
    w_steps = max(1, int(warmup_steps))
    if opt_step < w_steps:
        return base_lr * float(opt_step + 1) / float(w_steps)
    post_steps = max(1, int(total_opt_steps) - w_steps)
    if schedule == "wsd":
        stable_steps = int(round(0.80 * post_steps))
        if (opt_step - w_steps) < stable_steps:
            return base_lr
        decay_steps = max(1, post_steps - stable_steps)
        progress = min(1.0, float(opt_step - w_steps - stable_steps) / float(decay_steps))
        return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))
    progress = min(1.0, float(opt_step - w_steps) / float(post_steps))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def split_optimizer_param_groups(
    model: Any,
    *,
    lr: float,
    mid_lid: int,
    lower_layer_lr_mult: float = 1.0,
    weight_decay: float = 0.01,
) -> List[Dict[str, Any]]:
    """Build optimizer param groups applying differential learning rate multiplier to layers <= mid_lid."""
    lower_params: List[Any] = []
    upper_params: List[Any] = []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        m = re.search(r"layers\.(\d+)\.", pname)
        if m is not None and int(m.group(1)) <= mid_lid and lower_layer_lr_mult != 1.0:
            lower_params.append(param)
        else:
            upper_params.append(param)

    groups: List[Dict[str, Any]] = []
    if upper_params:
        groups.append({"params": upper_params, "lr": float(lr), "lr_mult": 1.0, "weight_decay": float(weight_decay)})
    if lower_params:
        groups.append(
            {
                "params": lower_params,
                "lr": float(lr) * float(lower_layer_lr_mult),
                "lr_mult": float(lower_layer_lr_mult),
                "weight_decay": float(weight_decay),
            }
        )
    return groups


def detect_prompt_template_format(prompt: str) -> str:
    """Detect prompt template framing directly from serialized prompt headers."""
    if "<|turn>user" in prompt:
        return "gemma_turn"
    if "<|im_start|>user" in prompt:
        return "chatml"
    if "<|ifm|im_start|>user" in prompt:
        return "k2_horizon"
    return "raw"


def align_replay_logits_for_record(
    rec: Mapping[str, Any],
    raw_base_logits: Optional[Sequence[float]],
) -> Optional[List[float]]:
    """Reorder cached base-model logits when `--online-option-shuffle` permuted the record."""
    if raw_base_logits is None:
        return None
    shuf_perm = rec.get("_shuffle_perm")
    if isinstance(shuf_perm, list) and len(shuf_perm) == len(raw_base_logits):
        return [float(raw_base_logits[int(old_i)]) for old_i in shuf_perm]
    return [float(v) for v in raw_base_logits]


def permute_choice_record_options(
    rec: Dict[str, Any],
    rng: random.Random,
    *,
    template_format: Optional[str] = None,
    preserve_cot_thought: bool = True,
) -> Dict[str, Any]:
    """Permute choice option order while updating `target_index`, `teacher_probs`, and `_shuffle_perm`."""
    if (
        rec.get("primitive") != "choice"
        or rec.get("pair_id")
        or rec.get("contrast_pair_id")
        or rec.get("radix_stage")
        or (preserve_cot_thought and isinstance(rec.get("cot_thought"), str) and rec["cot_thought"].strip())
    ):
        return rec
    opts_raw = rec.get("options")
    ctx_raw = rec.get("context_text")
    inst_raw = rec.get("instructions")
    lang_raw = rec.get("language")
    if (
        not isinstance(opts_raw, list)
        or len(opts_raw) < 2
        or not isinstance(ctx_raw, str)
        or not isinstance(inst_raw, str)
        or lang_raw not in ("en", "ar")
    ):
        return rec
    try:
        from generate_rlcd_corpus import CANONICAL_ALPHA_62, compile_prompt_text  # noqa: E402
    except Exception:
        return rec

    n_opts = len(opts_raw)
    if n_opts > len(CANONICAL_ALPHA_62):
        return rec
    perm = list(range(n_opts))
    rng.shuffle(perm)
    if perm == list(range(n_opts)):
        return rec

    prompt_str = str(rec.get("prompt", ""))
    resolved_tpl = template_format if template_format is not None else detect_prompt_template_format(prompt_str)
    has_domain_line = ("Domain: " in prompt_str) or ("المجال: " in prompt_str)
    domain_val = str(rec.get("domain")) if (rec.get("domain") is not None and has_domain_line) else None

    new_opts_tuples: List[Tuple[str, str, str]] = []
    new_opts_objs: List[Dict[str, str]] = []
    for new_i, old_i in enumerate(perm):
        o = opts_raw[old_i]
        tok = CANONICAL_ALPHA_62[new_i]
        key = str(o.get("key", tok))
        desc = str(o.get("description", key))
        new_opts_tuples.append((tok, key, desc))
        new_opts_objs.append({"token": tok, "key": key, "description": desc})

    old_y = int(rec["target_index"])
    new_y = perm.index(old_y)
    out = dict(rec)
    if not preserve_cot_thought:
        out.pop("cot_thought", None)
        out.pop("cot_eligible", None)
    out["options"] = new_opts_objs
    out["allowed_tokens"] = [t for t, _, _ in new_opts_tuples]
    out["target_index"] = new_y
    out["target_token"] = new_opts_tuples[new_y][0]
    tp = rec.get("teacher_probs")
    if isinstance(tp, list) and len(tp) == n_opts:
        out["teacher_probs"] = [tp[old_i] for old_i in perm]
    out["prompt"] = compile_prompt_text(
        language=str(lang_raw),
        question_id=str(rec.get("question_id") or "q"),
        domain=domain_val,
        context_text=ctx_raw,
        instructions=inst_raw,
        options=new_opts_tuples,
        template_format=resolved_tpl,
    )
    out["_shuffle_perm"] = list(perm)
    return out


def build_dry_run_plan(profile: Gemma4FullDepthProfile, *, rank: int = 64, seq_len: int = 6144) -> Dict[str, Any]:
    topology = build_gemma4_layer_topology(profile)
    shared_flags = (
        f"--model-size {profile.key} "
        f"--train .j-decision/datasets/j-decisionbank-150k-v6.jsonl "
        f"--seq-len {seq_len} --lora-rank {rank} --lora-alpha {rank * 2} --lora-dropout 0.05 "
        f"--weight-decay 0.01 --lr 3e-5 --lower-layer-lr-mult 0.50 --lr-schedule cosine "
        f"--alpha-kd 0.45 --kd-temp 2.0 --kd-gold-only --disable-kd-primitives score "
        f"--skip-kd-on-replay --skip-kd-on-pairs --score-ce-weight 1.0 "
        f"--lambda-coh 4.0 --coh-logit-sym-weight 0.5 --lambda-flip 0.75 "
        f"--lambda-perm 2.5 --perm-temp 2.0 --perm-logit-weight 0.65 "
        f"--lambda-cal 0.25 --lambda-rps 0.20 --lambda-base-kl 0.12 --lambda-ewc 0.06 "
        f"--lambda-cot-lm 0.35 --label-smoothing 0.01 --lambda-logit-l2 3e-4 "
        f"--normalize-aux-by-batch --cache-replay-base-logits --online-option-shuffle --require-gemma-turn"
    )
    return {
        "schemaVersion": 1,
        "modelSize": profile.key,
        "hfModelId": profile.hf_model_id,
        "numLayers": profile.num_layers,
        "midLayerOodAnchor": f"0..{profile.mid_lid}",
        "sharedKvLayers": profile.shared_kv_layers,
        "kEqVStride": profile.k_eq_v_stride,
        "targetModuleCount": len(topology),
        "expectedTargetModules": profile.expected_target_modules,
        "expectedGgufTensors": len(topology) * 2,
        "loraRank": rank,
        "seqLen": seq_len,
        "truncationPolicy": "65% head / 35% tail",
        "ggufExportDtype": "f16",
        "conditionalGate": profile.conditional_gate,
        "wave33cRecipeDefaults": {
            "lr": 3e-5,
            "lrSchedule": "cosine",
            "lowerLayerLrMult": 0.50,
            "loraRank": rank,
            "loraAlpha": rank * 2,
            "loraDropout": 0.05,
            "weightDecay": 0.01,
            "lengthBucketSize": 256,
            "normalizeAuxByBatch": True,
            "alphaKd": 0.45,
            "kdTemp": 2.0,
            "kdGoldOnly": True,
            "disableKdPrimitives": ["score"],
            "skipKdOnReplay": True,
            "skipKdOnPairs": True,
            "scoreCeWeight": 1.0,
            "lambdaEwc": 0.06,
            "lambdaBaseKl": 0.12,
            "lambdaRps": 0.20,
            "lambdaCoh": 4.0,
            "cohLogitSymWeight": 0.5,
            "lambdaPerm": 2.5,
            "permTemp": 2.0,
            "permLogitWeight": 0.65,
            "lambdaFlip": 0.75,
            "lambdaCal": 0.25,
            "lambdaCotLm": 0.35,
            "lambdaLogitL2": 3e-4,
            "labelSmoothing": 0.01,
            "onlineOptionShuffle": True,
            "requireGemmaTurn": True,
            "positionIds": "left_pad_cumsum",
            "saveCheckpointsAt": [0.25, 0.5, 0.75],
        },
        "pilot35kGate": {
            "estimatedCostUsd": "$6-$10",
            "estimatedGpuHours": "~1.8-2.2h on 1x H100 SXM ($2.69/hr Comm. / $4.39/hr Secure)",
            "hardStopThresholds": {
                "jevalEnMinAcc": 0.68,
                "arEnMinAcc": 0.915,
                "nativeOodMinAuroc": 0.985,
                "arEnMaxEce": 0.035,
                "maxPermTvd": 0.025,
                "conformalMinCoverage": 0.90,
                "maxParityKl": 0.010,
            },
        },
        "commands": {
            "wave33cPilot35k": (
                f"python3 training/hf_rlcd_trainer.py {shared_flags} "
                f"--out-dir training/checkpoints/wave33c-{profile.key}-pilot --pilot-35k"
            ),
            "wave33cFull150k": (
                f"python3 training/hf_rlcd_trainer.py {shared_flags} "
                f"--out-dir training/checkpoints/wave33c-{profile.key}-full "
                f"--save-checkpoints-at 0.25 0.5 0.75 --export-merged"
            ),
        },
    }


def _split_train_val_by_group(
    records: Sequence[Dict[str, Any]],
    *,
    val_ratio: float = 0.05,
    seed: int = 20261126,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split records into pair-intact, split_group-disjoint train and val sets."""
    if val_ratio <= 0.0 or len(records) < 40:
        return list(records), []

    # Group first by split_group, then verify pair clusters stay together
    by_sg: Dict[str, List[int]] = {}
    for idx, rec in enumerate(records):
        sg = str(rec.get("split_group") or f"sg_{idx}")
        by_sg.setdefault(sg, []).append(idx)

    sgs = sorted(by_sg.keys())
    rng = random.Random(seed)
    rng.shuffle(sgs)
    val_target = max(2, int(round(len(records) * val_ratio)))
    val_indices: List[int] = []
    train_indices: List[int] = []
    for sg in sgs:
        idxs = by_sg[sg]
        if len(val_indices) < val_target and len(val_indices) + len(idxs) <= int(len(records) * 0.25):
            val_indices.extend(idxs)
        else:
            train_indices.extend(idxs)
    train_indices.sort()
    val_indices.sort()
    return [records[i] for i in train_indices], [records[i] for i in val_indices]


def validate_disjoint_train_val(
    train_rows: Sequence[Dict[str, Any]],
    val_rows: Sequence[Dict[str, Any]],
) -> None:
    """Fail closed with ERR_TRAIN_VAL_OVERLAP if any record id or split_group overlaps between train and val."""
    train_ids = {str(r.get("id")) for r in train_rows if r.get("id") is not None}
    val_ids = {str(r.get("id")) for r in val_rows if r.get("id") is not None}
    overlap_ids = train_ids & val_ids
    if overlap_ids:
        raise ValueError(
            f"ERR_TRAIN_VAL_OVERLAP: {len(overlap_ids)} overlapping id(s) between --train and --val"
        )
    train_sgs = {
        str(r.get("split_group")).strip()
        for r in train_rows
        if isinstance(r.get("split_group"), str) and str(r.get("split_group")).strip()
    }
    val_sgs = {
        str(r.get("split_group")).strip()
        for r in val_rows
        if isinstance(r.get("split_group"), str) and str(r.get("split_group")).strip()
    }
    overlap_sgs = train_sgs & val_sgs
    if overlap_sgs:
        raise ValueError(
            f"ERR_TRAIN_VAL_OVERLAP: {len(overlap_sgs)} overlapping split_group(s) between --train and --val"
        )


ANTI_MEMORIZATION_VAL_ACC_THRESHOLD = 0.995


def _quantize_symmetric_int4_per_group_nograd(weight: Any, group_size: int = 32) -> Any:
    """
    Pure-PyTorch symmetric PerGroup(group_size) int4 fake-quantization matching GGUF Q4_0:
      q = clamp(round(w / s), -8, 7) * s,  where s = clamp(max(|w_group|) / 7.0, min=1e-8).
    """
    import torch
    import torch.nn.functional as F

    if group_size <= 0:
        raise ValueError(f"group_size must be > 0 (got {group_size})")
    orig_dtype = weight.dtype
    orig_shape = weight.shape
    if weight.ndim < 2:
        raise ValueError(f"Expected weight tensor with ndim >= 2 (got shape {tuple(orig_shape)})")
    in_dim = orig_shape[-1]
    pad = (group_size - (in_dim % group_size)) % group_size
    w_fp32 = weight.detach().float()
    if pad > 0:
        w_fp32 = F.pad(w_fp32, (0, pad), value=0.0)
    w_grp = w_fp32.reshape(*orig_shape[:-1], -1, group_size)
    amax = w_grp.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-8)
    q_int = torch.clamp(torch.round(w_grp / scale), -8.0, 7.0)
    w_dequant = (q_int * scale).reshape(*orig_shape[:-1], in_dim + pad)
    if pad > 0:
        w_dequant = w_dequant[..., :in_dim]
    return w_dequant.to(dtype=orig_dtype)


def fake_quant_symmetric_int4_per_group(weight: Any, group_size: int = 32) -> Any:
    """
    Pure-PyTorch symmetric PerGroup(group_size) int4 Straight-Through Estimator (STE) fake-quantization.
    Forward returns exact symmetric int4 quantized weights; backward passes gradients straight through.
    """
    w_q = _quantize_symmetric_int4_per_group_nograd(weight, group_size=group_size)
    return weight + (w_q - weight).detach()


def _make_qat_ste_merged_linear_fn() -> Any:
    import torch
    import torch.nn.functional as F

    class _QatSteMergedLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            base_weight: Any,
            bias: Any,
            lora_a_w: Any,
            lora_b_w: Any,
            scaling: float,
            group_size: int,
        ) -> Any:
            ctx.save_for_backward(x, base_weight, lora_a_w, lora_b_w)
            ctx.has_bias = bias is not None
            ctx.scaling = float(scaling)
            ctx.group_size = int(group_size)
            delta_w = torch.matmul(lora_b_w.to(base_weight.dtype), lora_a_w.to(base_weight.dtype)) * float(scaling)
            w_q = _quantize_symmetric_int4_per_group_nograd(base_weight + delta_w, group_size=int(group_size))
            return F.linear(x, w_q.to(x.dtype), bias.to(x.dtype) if bias is not None else None)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Tuple[Any, ...]:
            x, base_weight, lora_a_w, lora_b_w = ctx.saved_tensors
            scaling = ctx.scaling
            group_size = ctx.group_size
            grad_x = grad_base = grad_bias = grad_a = grad_b = None
            g2d = grad_out.reshape(-1, grad_out.shape[-1])
            x2d = x.reshape(-1, x.shape[-1])
            if ctx.needs_input_grad[0]:
                delta_w = torch.matmul(lora_b_w.to(base_weight.dtype), lora_a_w.to(base_weight.dtype)) * scaling
                w_q = _quantize_symmetric_int4_per_group_nograd(base_weight + delta_w, group_size=group_size)
                grad_x = torch.matmul(g2d, w_q.to(g2d.dtype)).reshape(x.shape)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                grad_bias = g2d.sum(dim=0)
            if ctx.needs_input_grad[4]:
                xa = torch.matmul(x2d.to(lora_a_w.dtype), lora_a_w.t())
                grad_b = torch.matmul(g2d.to(lora_b_w.dtype).t(), xa.to(lora_b_w.dtype)) * scaling
            if ctx.needs_input_grad[3]:
                gb = torch.matmul(g2d.to(lora_b_w.dtype), lora_b_w)
                grad_a = torch.matmul(gb.t().to(lora_a_w.dtype), x2d.to(lora_a_w.dtype)) * scaling
            if ctx.needs_input_grad[1]:
                grad_base = torch.matmul(g2d.to(base_weight.dtype).t(), x2d.to(base_weight.dtype))
            return grad_x, grad_base, grad_bias, grad_a, grad_b, None, None

    return _QatSteMergedLinearFn


class PerGroupInt4QatController:
    """
    Zero-dependency pure-PyTorch PerGroup(group_size) symmetric int4 STE QAT controller for LoRA linear modules.
    Applies symmetric group fake-quantization to effective `W_base + (alpha/r) * B @ A` forward weights with
    memory-efficient straight-through gradients to LoRA A/B (never materializing full `(out, in)` grad tensors).
    """

    def __init__(self, model: Any, *, group_size: int = 32, enabled: bool = False) -> None:
        if group_size <= 0:
            raise ValueError(f"group_size must be > 0 (got {group_size})")
        self.group_size = int(group_size)
        self.enabled = bool(enabled)
        self._patched: List[Tuple[str, Any, Any]] = []
        self._ste_fn = _make_qat_ste_merged_linear_fn()
        self._install(model)

    def _install(self, model: Any) -> None:
        controller = self
        for name, mod in model.named_modules():
            if "vision_tower" in name or "audio_tower" in name or "embed_tokens" in name:
                continue
            if not (hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B")):
                continue
            base_layer = getattr(mod, "base_layer", None)
            if base_layer is None or not hasattr(base_layer, "weight"):
                continue
            base_w = getattr(base_layer, "weight", None)
            if base_w is None or getattr(base_w, "ndim", 0) != 2:
                continue
            orig_forward = mod.forward

            def _make_wrapped(m: Any, orig_fn: Any) -> Any:
                def _qat_forward(x: Any, *args: Any, **kwargs: Any) -> Any:
                    if not controller.enabled or getattr(m, "merged", False) or getattr(m, "disable_adapters", False):
                        return orig_fn(x, *args, **kwargs)
                    active_adapters = getattr(m, "active_adapters", None)
                    if isinstance(active_adapters, str):
                        active_list = [active_adapters]
                    elif isinstance(active_adapters, (list, tuple)):
                        active_list = list(active_adapters)
                    else:
                        active_list = list(m.lora_A.keys())
                    if len(active_list) != 1:
                        return orig_fn(x, *args, **kwargs)
                    ad = active_list[0]
                    if ad not in m.lora_A or ad not in m.lora_B:
                        return orig_fn(x, *args, **kwargs)
                    lora_a = m.lora_A[ad]
                    lora_b = m.lora_B[ad]
                    if not (hasattr(lora_a, "weight") and hasattr(lora_b, "weight")):
                        return orig_fn(x, *args, **kwargs)
                    scaling_map = getattr(m, "scaling", None)
                    scaling = float(scaling_map[ad]) if isinstance(scaling_map, dict) and ad in scaling_map else float(scaling_map or 1.0)
                    return controller._ste_fn.apply(
                        x,
                        m.base_layer.weight,
                        getattr(m.base_layer, "bias", None),
                        lora_a.weight,
                        lora_b.weight,
                        scaling,
                        controller.group_size,
                    )

                return _qat_forward

            mod.forward = _make_wrapped(mod, orig_forward)
            self._patched.append((name, mod, orig_forward))

    @property
    def wrapped_module_count(self) -> int:
        return len(self._patched)

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = bool(enabled)

    def remove(self) -> None:
        for _, mod, orig_forward in self._patched:
            mod.forward = orig_forward
        self._patched.clear()
        self.enabled = False


def _evaluate_hf_val_split(
    model: Any,
    val_rows: Sequence[Dict[str, Any]],
    tokenizer: Any,
    *,
    seq_len: int,
    batch_size: int,
    get_tok_id: Any,
    supports_logits_to_keep: bool,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if not val_rows:
        return {}
    model.eval()
    exec_device = _resolve_exec_device(model)
    pad_id = int(tokenizer.pad_token_id)
    correct = 0
    total = 0
    brier_sum = 0.0
    replay_correct = 0
    replay_total = 0
    gen_en_replay_correct = 0
    gen_en_replay_total = 0
    all_confs: List[float] = []
    all_corrects: List[float] = []
    contrast_preds: Dict[str, List[Tuple[int, int]]] = {}
    coh_errs: List[float] = []
    perm_tvds: List[float] = []
    coh_map: Dict[str, Dict[str, float]] = {}
    perm_map: Dict[str, Dict[str, Tuple[List[float], Optional[Sequence[int]]]]] = {}

    sampler = ColocatedPairBatchSampler(val_rows, batch_size=max(2, batch_size), shuffle=False, seed=20261126)
    with torch.no_grad():
        for batch_indices in sampler.iter_batches(epoch=0):
            batch_rows = [val_rows[i] for i in batch_indices]
            encoded_seqs = [
                apply_head_tail_truncation(
                    tokenizer.encode(str(r["prompt"]), add_special_tokens=True),
                    seq_len,
                )
                for r in batch_rows
            ]
            max_t = max(len(s) for s in encoded_seqs)
            input_ids = torch.full((len(batch_rows), max_t), pad_id, dtype=torch.long, device=exec_device)
            attn_mask = torch.zeros((len(batch_rows), max_t), dtype=torch.long, device=exec_device)
            for row_i, seq in enumerate(encoded_seqs):
                input_ids[row_i, max_t - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=exec_device)
                attn_mask[row_i, max_t - len(seq) :] = 1
            position_ids = compute_left_pad_position_ids(attn_mask)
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

            for row_i, r in enumerate(batch_rows):
                toks = r["allowed_tokens"]
                c_ids = torch.tensor([get_tok_id(t) for t in toks], dtype=torch.long)
                z = last_logits[row_i, c_ids]
                probs = F.softmax(z, dim=-1).tolist()
                pred = max(range(len(probs)), key=lambda k: probs[k])
                gold = int(r["target_index"])
                is_ok = 1.0 if pred == gold else 0.0
                correct += int(is_ok)
                total += 1
                brier_sum += sum((probs[k] - (1.0 if k == gold else 0.0)) ** 2 for k in range(len(probs)))
                all_confs.append(float(max(probs)))
                all_corrects.append(is_ok)

                sf_r = str(r.get("source_family") or r.get("slice") or "")
                is_rep_r = bool(r.get("is_replay", False))
                if is_rep_r:
                    replay_total += 1
                    replay_correct += int(is_ok)
                if str(r.get("language") or "") == "en" and (is_rep_r or sf_r.startswith("oss_") or sf_r == "radix_two_pass_k16_100"):
                    gen_en_replay_total += 1
                    gen_en_replay_correct += int(is_ok)

                cid = r.get("contrast_pair_id")
                if isinstance(cid, str) and cid:
                    contrast_preds.setdefault(cid, []).append((pred, gold))
                pid = r.get("pair_id")
                role = r.get("pair_role")
                if isinstance(pid, str) and pid and role in ("primary", "complement") and len(probs) == 2:
                    coh_map.setdefault(pid, {})[role] = float(probs[0])
                if isinstance(pid, str) and pid and role in ("primary", "permuted"):
                    perm_map.setdefault(pid, {})[role] = (probs, r.get("inv_perm_indices"))

    for grp in coh_map.values():
        if "primary" in grp and "complement" in grp:
            coh_errs.append(abs(grp["primary"] + grp["complement"] - 1.0))
    for grp in perm_map.values():
        if "primary" in grp and "permuted" in grp:
            p0, _ = grp["primary"]
            p1, inv = grp["permuted"]
            if inv is not None and len(inv) == len(p0) == len(p1):
                tvd = 0.5 * sum(abs(p0[k] - p1[inv[k]]) for k in range(len(p0)))
                perm_tvds.append(tvd)

    # 15-bin ECE
    bins: List[List[Tuple[float, float]]] = [[] for _ in range(15)]
    for c, a in zip(all_confs, all_corrects):
        b = min(14, max(0, int(c * 15.0)))
        bins[b].append((c, a))
    ece = sum((len(b) / max(1, total)) * abs(sum(x[0] for x in b) / len(b) - sum(x[1] for x in b) / len(b)) for b in bins if b)

    valid_cp = [p for p in contrast_preds.values() if len(p) == 2]
    cp_acc = (
        sum(1 for (p0, y0), (p1, y1) in valid_cp if p0 == y0 and p1 == y1 and p0 != p1) / len(valid_cp)
        if valid_cp
        else None
    )
    val_acc = correct / max(1, total)
    anti_mem_warning = bool(total > 0 and val_acc >= ANTI_MEMORIZATION_VAL_ACC_THRESHOLD)
    model.train()
    return {
        "valCount": total,
        "valAcc": round(val_acc, 6),
        "valEce15": round(ece, 6),
        "valBrier": round(brier_sum / max(1, total), 6),
        "valReplayCount": replay_total,
        "valReplayAcc": round(replay_correct / replay_total, 6) if replay_total > 0 else None,
        "valGeneralEnReplayCount": gen_en_replay_total,
        "valGeneralEnReplayAcc": round(gen_en_replay_correct / gen_en_replay_total, 6) if gen_en_replay_total > 0 else None,
        "antiMemorizationWarning": anti_mem_warning,
        "valContrastPairCount": len(valid_cp),
        "valContrastPairAcc": round(cp_acc, 6) if cp_acc is not None else None,
        "valCohErr": round(sum(coh_errs) / len(coh_errs), 6) if coh_errs else None,
        "valPermTvd": round(sum(perm_tvds) / len(perm_tvds), 6) if perm_tvds else None,
    }


def _collect_midlayer_lora_pairs(model: Any, mid_lid: int) -> List[Tuple[Any, Any]]:
    """Pair (lora_A, lora_B) weight tensors strictly for layers 0..mid_lid for delta EWC."""
    by_mod: Dict[str, Dict[str, Any]] = {}
    layer_pat = re.compile(r"^(.*?layers\.(\d+)\.[^.]+(?:\.[^.]+)?)\.lora_(A|B)(?:\.default)?\.weight$")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "vision_tower" in name or "audio_tower" in name:
            continue
        m = layer_pat.match(name)
        if not m:
            continue
        l_idx = int(m.group(2))
        if l_idx > mid_lid:
            continue
        mod_key = m.group(1)
        side = m.group(3)
        by_mod.setdefault(mod_key, {})[side] = param
    pairs: List[Tuple[Any, Any]] = []
    for mod_key in sorted(by_mod.keys()):
        pair = by_mod[mod_key]
        if "A" in pair and "B" in pair:
            pairs.append((pair["A"], pair["B"]))
    return pairs


def assert_resumed_peft_parity(
    model: Any,
    *,
    lora_rank: int,
    lora_alpha: float,
) -> None:
    """Fail closed if `--resume-adapter` loaded a PEFT adapter whose `(r, lora_alpha)` differs from CLI flags."""
    peft_cfg_map = getattr(model, "peft_config", None)
    cfg = peft_cfg_map.get("default") if isinstance(peft_cfg_map, Mapping) else None
    if cfg is None:
        raise RuntimeError(
            "ERR_RESUME_ADAPTER_CONFIG_MISMATCH: resumed PEFT model is missing peft_config['default']"
        )
    loaded_rank = getattr(cfg, "r", None)
    loaded_alpha = getattr(cfg, "lora_alpha", None)
    if loaded_rank is None or int(loaded_rank) != int(lora_rank):
        raise RuntimeError(
            f"ERR_RESUME_ADAPTER_CONFIG_MISMATCH: resumed adapter r={loaded_rank!r} != --lora-rank {lora_rank}"
        )
    if (
        loaded_alpha is None
        or not math.isfinite(float(loaded_alpha))
        or not math.isclose(float(loaded_alpha), float(lora_alpha), rel_tol=1e-6, abs_tol=1e-6)
    ):
        raise RuntimeError(
            f"ERR_RESUME_ADAPTER_CONFIG_MISMATCH: resumed adapter lora_alpha={loaded_alpha!r} != --lora-alpha {lora_alpha}"
        )


def build_midlayer_ewc_anchors(
    anchor_lora_pairs: Sequence[Tuple[Any, Any]],
    *,
    anchor_to_current: bool,
) -> List[Tuple[Any, Any, Optional[Any], Optional[Any], Optional[Any]]]:
    """
    Build mid-layer LoRA EWC anchors. When `anchor_to_current` is True (resumed training),
    store detached `(A_0, B_0)` + precomputed FP32 scalar `c_0 = sum((B_0^T B_0) * (A_0 A_0^T))`
    so `||B A - B_0 A_0||_F^2` is evaluated via the exact r x r factored trace identity.
    """
    if not anchor_to_current:
        return [(p_a, p_b, None, None, None) for p_a, p_b in anchor_lora_pairs]
    import torch

    anchors: List[Tuple[Any, Any, Optional[Any], Optional[Any], Optional[Any]]] = []
    with torch.no_grad():
        for p_a, p_b in anchor_lora_pairs:
            a0 = p_a.detach().clone()
            b0 = p_b.detach().clone()
            a0_f = a0.float()
            b0_f = b0.float()
            c0 = torch.sum((b0_f.t() @ b0_f) * (a0_f @ a0_f.t())).detach()
            anchors.append((p_a, p_b, a0, b0, c0))
    return anchors


def compute_factored_midlayer_ewc_loss(
    ewc_anchors: Sequence[Tuple[Any, Any, Optional[Any], Optional[Any], Optional[Any]]],
    *,
    ewc_scale_sq: float,
    device: Any,
) -> Any:
    """
    Compute average mid-layer LoRA weight-delta EWC penalty in FP32 via the exact `r x r`
    factored trace identity (zero dense `B @ A - B_0 @ A_0` allocation):
      ||B A - B_0 A_0||_F^2 = clamp_min(sum((B^T B) * (A A^T)) + c_0 - 2 * sum((B_0^T B) * (A_0 A^T)), 0.0)
    """
    import torch

    ewc_sum = torch.zeros((), dtype=torch.float32, device=device)
    if not ewc_anchors:
        return ewc_sum
    for p_a, p_b, a0, b0, c0 in ewc_anchors:
        a_f = p_a.float()
        b_f = p_b.float()
        aa = a_f @ a_f.t()
        bb = b_f.t() @ b_f
        term = torch.sum(bb * aa)
        if a0 is not None and b0 is not None and c0 is not None:
            a0_f = a0.to(device=a_f.device, dtype=torch.float32)
            b0_f = b0.to(device=b_f.device, dtype=torch.float32)
            cross = torch.sum((b0_f.t() @ b_f) * (a0_f @ a_f.t()))
            c0_t = c0.to(device=a_f.device, dtype=torch.float32)
            term = torch.clamp_min(term + c0_t - 2.0 * cross, 0.0)
        ewc_sum = ewc_sum + ewc_scale_sq * term
    return ewc_sum / float(len(ewc_anchors))


def resolve_replay_anchor_mode(requested: Optional[str], has_resume_adapter: bool) -> str:
    """Resolve replay anchor mode (`resumed` vs `base`), defaulting to `resumed` when resuming an adapter."""
    if requested is not None:
        if requested not in ("resumed", "base"):
            raise ValueError(f"ERR_INVALID_REPLAY_ANCHOR_MODE: expected 'resumed' or 'base' (got {requested!r})")
        return requested
    return "resumed" if has_resume_adapter else "base"


def _sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _export_adapter_checkpoint(
    model: Any,
    *,
    ckpt_dir: Path,
    profile: Gemma4FullDepthProfile,
    rank: int,
    alpha: float,
    corpus_sha256: str,
) -> Tuple[Path, Dict[str, Any]]:
    """Save HF PEFT adapter directory alongside llama.cpp F16 GGUF LoRA."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = ckpt_dir / "hf_lora"
    model.save_pretrained(str(hf_dir))
    gguf_out = ckpt_dir / f"j-decision-{profile.key}-rlcd-f16.gguf"
    peft_state = {k: v for k, v in model.state_dict().items() if "lora_" in k}
    gguf_info = export_peft_state_dict_to_gguf_f16(
        peft_state,
        out_path=gguf_out,
        profile=profile,
        rank=rank,
        alpha=alpha,
        corpus_sha256=corpus_sha256,
        dtype="f16",
    )
    return hf_dir, gguf_info


def _resolve_exec_device(model: Any) -> Any:
    """Return the device hosting trainable weights (falling back to `model.device`)."""
    for p in model.parameters():
        if p.requires_grad:
            return p.device
    for p in model.parameters():
        return p.device
    return model.device


def _place_model_with_offloaded_frozen_tables(base_model: Any, exec_device: Any) -> List[Any]:
    """
    Keep unused multimodal towers and frozen `embed_tokens_per_layer` tables on CPU
    while placing all active transformer layers, `embed_tokens`, projections, and
    `lm_head` on `exec_device`. Registers non-blocking CPU/GPU bounce hooks on
    `embed_tokens_per_layer` if present and returns hook handles for clean teardown.
    """
    import torch

    inner = getattr(base_model, "model", base_model)
    lm = getattr(inner, "language_model", inner)

    offload_targets: List[Any] = []
    for owner, names in (
        (base_model, ("vision_tower", "audio_tower", "embed_vision", "embed_audio")),
        (inner, ("vision_tower", "audio_tower", "embed_vision", "embed_audio", "embed_tokens_per_layer")),
        (lm, ("embed_tokens_per_layer",)),
    ):
        for attr in names:
            mod = getattr(owner, attr, None)
            if mod is not None and isinstance(mod, torch.nn.Module):
                offload_targets.append(mod)

    cpu_mod_ids = {id(m) for m in offload_targets}
    for m in offload_targets:
        m.to("cpu")
        for p in m.parameters():
            p.requires_grad_(False)

    def _move_non_offloaded(mod: Any) -> None:
        if id(mod) in cpu_mod_ids:
            return
        if not any(id(sub) in cpu_mod_ids for sub in mod.modules()):
            mod.to(exec_device)
            return
        for p in mod.parameters(recurse=False):
            p.data = p.data.to(exec_device)
        for b in mod.buffers(recurse=False):
            b.data = b.data.to(exec_device)
        for child in mod.children():
            _move_non_offloaded(child)

    _move_non_offloaded(base_model)
    if hasattr(base_model, "tie_weights"):
        base_model.tie_weights()

    ple_hooks: List[Any] = []
    ple_mod = getattr(lm, "embed_tokens_per_layer", None)
    if ple_mod is None and inner is not lm:
        ple_mod = getattr(inner, "embed_tokens_per_layer", None)
    if ple_mod is not None and isinstance(ple_mod, torch.nn.Module):
        def _to_cpu(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.to("cpu") if obj.device.type != "cpu" else obj
            if isinstance(obj, tuple):
                return tuple(_to_cpu(x) for x in obj)
            if isinstance(obj, list):
                return [_to_cpu(x) for x in obj]
            return obj

        def _to_exec(obj: Any) -> Any:
            if isinstance(obj, torch.Tensor):
                return obj.to(exec_device, non_blocking=True) if obj.device != exec_device else obj
            if isinstance(obj, tuple):
                return tuple(_to_exec(x) for x in obj)
            if isinstance(obj, list):
                return [_to_exec(x) for x in obj]
            return obj

        def _pre_hook(_mod: Any, args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
            return _to_cpu(args), {k: _to_cpu(v) for k, v in kwargs.items()}

        def _post_hook(_mod: Any, _args: Any, output: Any) -> Any:
            return _to_exec(output)

        ple_hooks.append(ple_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True))
        ple_hooks.append(ple_mod.register_forward_hook(_post_hook))

    return ple_hooks


def train_full_depth_hf(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute full-depth bf16 HF Transformers + PEFT training with dual export."""
    import inspect
    import time

    profile = FULL_DEPTH_PROFILES[args.model_size]
    score_w = float(getattr(args, "score_ce_weight", 1.0))
    if not math.isfinite(score_w) or score_w <= 0.0 or score_w > MAX_SCORE_CE_WEIGHT:
        raise ValueError(
            f"ERR_INVALID_SCORE_CE_WEIGHT: --score-ce-weight must be in (0.0, {MAX_SCORE_CE_WEIGHT}] (got {args.score_ce_weight})"
        )
    raw_rag_score_w = getattr(args, "rag_score_ce_weight", None)
    rag_score_w: Optional[float] = float(raw_rag_score_w) if raw_rag_score_w is not None else None
    if rag_score_w is not None and (not math.isfinite(rag_score_w) or rag_score_w <= 0.0 or rag_score_w > MAX_RAG_SCORE_CE_WEIGHT):
        raise ValueError(
            f"ERR_INVALID_RAG_SCORE_CE_WEIGHT: --rag-score-ce-weight must be in (0.0, {MAX_RAG_SCORE_CE_WEIGHT}] (got {raw_rag_score_w})"
        )
    lambda_rps_val = float(getattr(args, "lambda_rps", 1.0))
    if not math.isfinite(lambda_rps_val) or lambda_rps_val < 0.0 or lambda_rps_val > MAX_LAMBDA_RPS:
        raise ValueError(
            f"ERR_INVALID_LAMBDA_RPS: --lambda-rps must be in [0.0, {MAX_LAMBDA_RPS}] (got {lambda_rps_val})"
        )
    lambda_cot_lm = float(getattr(args, "lambda_cot_lm", 0.35))
    if not math.isfinite(lambda_cot_lm) or lambda_cot_lm < 0.0:
        raise ValueError(f"ERR_INVALID_COT_LM_WEIGHT: --lambda-cot-lm must be >= 0 (got {lambda_cot_lm})")
    replay_anchor_mode = resolve_replay_anchor_mode(
        getattr(args, "replay_anchor_mode", None),
        getattr(args, "resume_adapter", None) is not None,
    )

    import torch
    from peft import LoraConfig, TaskType, get_peft_model  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    all_rows = [obj for _, obj in sv.load_jsonl_records(args.train)]
    if all_rows and args.pilot_35k:
        all_rows = build_stratified_pilot_subset(all_rows, target_count=int(args.pilot_size), seed=args.seed)

    if getattr(args, "val", None) is not None:
        val_rows = [obj for _, obj in sv.load_jsonl_records(args.val)]
        rows = all_rows
        validate_disjoint_train_val(rows, val_rows)
    else:
        rows, val_rows = _split_train_val_by_group(all_rows, val_ratio=args.val_ratio, seed=args.seed)

    model_src = str(args.model_path or profile.hf_model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_src, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if args.require_gemma_turn:
        turn_ids = tokenizer.encode("<|turn>", add_special_tokens=False)
        if len(turn_ids) != 1:
            raise RuntimeError(f"ERR_TOKENIZER_DELIMITER_SPLIT: '<|turn>' encoded to {turn_ids}")
        sample_check = rows[: min(32, len(rows))]
        if not all("<|turn>user" in str(r.get("prompt", "")) for r in sample_check):
            raise RuntimeError("ERR_PROMPT_TEMPLATE_MISMATCH: --require-gemma-turn set, but prompts lack '<|turn>user'")

    offload_frozen_tables = bool(getattr(args, "offload_frozen_tables", False)) and torch.cuda.is_available()
    load_kwargs: Dict[str, Any] = {"trust_remote_code": False}
    if not offload_frozen_tables:
        load_kwargs["device_map"] = "auto"
    try:
        base_model = AutoModelForCausalLM.from_pretrained(model_src, dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(model_src, torch_dtype=torch.bfloat16, **load_kwargs)
    except ValueError:
        from transformers import AutoModelForImageTextToText  # type: ignore

        try:
            base_model = AutoModelForImageTextToText.from_pretrained(model_src, dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            base_model = AutoModelForImageTextToText.from_pretrained(model_src, torch_dtype=torch.bfloat16, **load_kwargs)

    for pname, param in base_model.named_parameters():
        if "vision_tower" in pname or "audio_tower" in pname:
            param.requires_grad_(False)

    ple_hooks: List[Any] = []
    if offload_frozen_tables:
        ple_hooks = _place_model_with_offloaded_frozen_tables(base_model, torch.device("cuda:0"))

    try:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        base_model.gradient_checkpointing_enable()
    if hasattr(base_model, "enable_input_require_grads"):
        base_model.enable_input_require_grads()

    target_modules = discover_lora_target_modules(base_model, profile)
    topology_audit = assert_model_topology_parity(
        base_model,
        profile,
        target_modules=target_modules,
        model_src=model_src,
    )

    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    if args.resume_adapter is not None:
        from peft import PeftModel  # type: ignore

        model = PeftModel.from_pretrained(base_model, str(args.resume_adapter), is_trainable=True)
        assert_resumed_peft_parity(model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha)
    else:
        model = get_peft_model(base_model, peft_cfg)
    model.train()
    exec_device = _resolve_exec_device(model)

    fwd_params = inspect.signature(model.forward).parameters
    supports_logits_to_keep = "logits_to_keep" in fwd_params
    try:
        inner_fwd = inspect.signature(base_model.forward).parameters
        supports_logits_to_keep = supports_logits_to_keep or ("logits_to_keep" in inner_fwd)
    except Exception:
        pass

    # Pre-resolve single-byte candidate token IDs
    token_id_map: Dict[str, int] = {}

    def get_tok_id(ch: str) -> int:
        if ch not in token_id_map:
            ids = tokenizer.encode(ch, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(f"Option token '{ch}' split into {ids}")
            token_id_map[ch] = int(ids[0])
        return token_id_map[ch]

    anchor_lora_pairs = _collect_midlayer_lora_pairs(model, profile.mid_lid)
    ewc_anchors = build_midlayer_ewc_anchors(
        anchor_lora_pairs,
        anchor_to_current=(args.resume_adapter is not None),
    )
    ewc_scale_sq = (float(args.lora_alpha) / float(args.lora_rank)) ** 2

    corpus_sha = _sha256_file_stream(args.train)

    ckpt_fractions: List[Tuple[int, float]] = []
    seen_pcts: set[int] = set()
    for raw_frac in list(getattr(args, "save_checkpoints_at", ()) or ()):
        frac = float(raw_frac)
        if not math.isfinite(frac) or frac <= 0.0 or frac >= 1.0:
            raise ValueError(f"--save-checkpoints-at fractions must be strictly in (0.0, 1.0), got {raw_frac}")
        pct = int(round(frac * 100.0))
        if pct <= 0 or pct >= 100:
            raise ValueError(f"--save-checkpoints-at percentage out of range (1..99), got {raw_frac}")
        if pct not in seen_pcts:
            seen_pcts.add(pct)
            ckpt_fractions.append((pct, frac))
    ckpt_fractions.sort()

    # Optional offline precomputation of replay logits for replay rows (functional KL anchoring)
    cached_replay_logits: Dict[int, List[float]] = {}
    if getattr(args, "cache_replay_base_logits", False) and float(getattr(args, "lambda_base_kl", 0.0)) > 0.0:
        replay_idxs = sorted(
            (idx for idx, r in enumerate(rows) if bool(r.get("is_replay"))),
            key=lambda idx: len(str(rows[idx].get("prompt", ""))),
        )
        if replay_idxs:
            model.eval()
            pad_id_cache = int(tokenizer.pad_token_id)
            anchor_ctx = contextlib.nullcontext() if replay_anchor_mode == "resumed" else model.disable_adapter()
            with torch.no_grad():
                with anchor_ctx:
                    for start_c in range(0, len(replay_idxs), max(1, int(args.batch_size))):
                        chunk_idxs = replay_idxs[start_c : start_c + max(1, int(args.batch_size))]
                        enc_c = [
                            apply_head_tail_truncation(
                                tokenizer.encode(str(rows[i]["prompt"]), add_special_tokens=True),
                                args.seq_len,
                            )
                            for i in chunk_idxs
                        ]
                        max_c = max(len(s) for s in enc_c)
                        inp_c = torch.full((len(chunk_idxs), max_c), pad_id_cache, dtype=torch.long, device=exec_device)
                        mask_c = torch.zeros((len(chunk_idxs), max_c), dtype=torch.long, device=exec_device)
                        for b_i, seq in enumerate(enc_c):
                            inp_c[b_i, max_c - len(seq) :] = torch.tensor(seq, dtype=torch.long, device=exec_device)
                            mask_c[b_i, max_c - len(seq) :] = 1
                        pos_c = compute_left_pad_position_ids(mask_c)
                        if supports_logits_to_keep:
                            out_c = model(
                                input_ids=inp_c,
                                attention_mask=mask_c,
                                position_ids=pos_c,
                                use_cache=False,
                                logits_to_keep=1,
                            )
                        else:
                            out_c = model(
                                input_ids=inp_c,
                                attention_mask=mask_c,
                                position_ids=pos_c,
                                use_cache=False,
                            )
                        last_c = out_c.logits[:, -1, :].float().cpu()
                        for b_i, row_orig_idx in enumerate(chunk_idxs):
                            c_tok_ids = [get_tok_id(t) for t in rows[row_orig_idx]["allowed_tokens"]]
                            cached_replay_logits[row_orig_idx] = [float(last_c[b_i, tid].item()) for tid in c_tok_ids]
            model.train()

    param_groups = split_optimizer_param_groups(
        model,
        lr=args.lr,
        mid_lid=profile.mid_lid,
        lower_layer_lr_mult=float(getattr(args, "lower_layer_lr_mult", 1.0)),
        weight_decay=float(args.weight_decay),
    )
    optimizer = torch.optim.AdamW(param_groups, foreach=not offload_frozen_tables)
    sampler = ColocatedPairBatchSampler(
        rows,
        batch_size=args.batch_size,
        shuffle=True,
        seed=args.seed,
        length_bucket_size=int(getattr(args, "length_bucket_size", 256)),
    )

    grad_accum = max(1, int(args.grad_accum))
    microbatches_per_epoch = sum(1 for _ in sampler.iter_batches(epoch=0))
    total_opt_steps = max(1, math.ceil((microbatches_per_epoch * args.epochs) / grad_accum))
    warmup_steps = max(1, int(round(total_opt_steps * float(args.warmup_ratio))))
    ckpt_step_targets: List[Tuple[int, int]] = (
        [(pct, max(1, min(total_opt_steps - 1, int(round(frac * total_opt_steps))))) for pct, frac in ckpt_fractions]
        if total_opt_steps > 1
        else []
    )
    saved_ckpt_pcts: set[int] = set()
    intermediate_ckpts: List[Dict[str, Any]] = []

    step_losses: List[Dict[str, float]] = []
    val_checkpoints: List[Dict[str, Any]] = []
    epoch0_val_metrics: Optional[Dict[str, Any]] = None
    mid_eval_step = max(1, microbatches_per_epoch // 2)
    opt_step = 0
    micro_step = 0
    optimizer.zero_grad(set_to_none=True)
    t0 = time.monotonic()

    prompt_tpl_for_shuffle: Optional[str] = "gemma_turn" if args.require_gemma_turn else None
    skip_kd_on_replay = bool(getattr(args, "skip_kd_on_replay", True))
    eval_on_start = bool(getattr(args, "eval_on_start", False))

    qat_steps = max(0, int(getattr(args, "qat_steps", 0)))
    qat_vram_smoke_steps = max(0, int(getattr(args, "qat_vram_smoke_steps", 0)))
    qat_per_group_raw = int(getattr(args, "qat_per_group", 0))
    qat_enabled_run = (qat_steps > 0) or (qat_vram_smoke_steps > 0)
    qat_group_size = (qat_per_group_raw if qat_per_group_raw > 0 else 32) if qat_enabled_run else 0
    qat_start_opt_step = 0 if qat_vram_smoke_steps > 0 else max(0, total_opt_steps - qat_steps)
    qat_controller: Optional[PerGroupInt4QatController] = None
    qat_steps_executed = 0

    if eval_on_start and val_rows:
        v0 = _evaluate_hf_val_split(
            model,
            val_rows,
            tokenizer,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            get_tok_id=get_tok_id,
            supports_logits_to_keep=supports_logits_to_keep,
        )
        v0["epoch"] = 0
        v0["microStep"] = 0
        v0["optStep"] = 0
        v0["phase"] = "eval_on_start"
        epoch0_val_metrics = v0
        val_checkpoints.append(v0)
        print(f"[val-start:{profile.key}] {json.dumps(v0)}", file=sys.stderr)
        if v0.get("antiMemorizationWarning"):
            print(
                f"[warn:{profile.key}] antiMemorizationWarning: Epoch-0 valAcc={v0['valAcc']:.4f} >= {ANTI_MEMORIZATION_VAL_ACC_THRESHOLD}",
                file=sys.stderr,
            )

    if qat_enabled_run:
        qat_controller = PerGroupInt4QatController(
            model,
            group_size=qat_group_size,
            enabled=(qat_vram_smoke_steps > 0 or opt_step >= qat_start_opt_step),
        )
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        print(
            f"[qat:{profile.key}] installed PerGroup({qat_group_size}) symmetric int4 STE on "
            f"{qat_controller.wrapped_module_count} LoRA linear modules "
            f"(qat_steps={qat_steps}, start_opt_step={qat_start_opt_step}, smoke_steps={qat_vram_smoke_steps})",
            file=sys.stderr,
        )

    smoke_stopped = False
    try:
        for epoch in range(args.epochs):
            ep_rng = random.Random(args.seed + 10_000 + epoch)
            epoch_batches = list(sampler.iter_batches(epoch=epoch))
            for b_idx, batch_indices in enumerate(epoch_batches):
                if qat_controller is not None:
                    should_qat = (qat_vram_smoke_steps > 0) or (opt_step >= qat_start_opt_step)
                    qat_controller.set_enabled(should_qat)
                batch_rows = [
                    permute_choice_record_options(
                        rows[i],
                        ep_rng,
                        template_format=prompt_tpl_for_shuffle,
                        preserve_cot_thought=(lambda_cot_lm > 0.0),
                    )
                    if getattr(args, "online_option_shuffle", False)
                    else rows[i]
                    for i in batch_indices
                ]
                seq_pairs = [
                    build_cot_training_sequence(
                        str(r["prompt"]),
                        r.get("cot_thought") if (lambda_cot_lm > 0.0 and isinstance(r.get("cot_thought"), str)) else None,
                        tokenizer,
                        args.seq_len,
                        enable_cot=(lambda_cot_lm > 0.0),
                    )
                    for r in batch_rows
                ]
                encoded_seqs = [sp[0] for sp in seq_pairs]
                lm_label_seqs = [sp[1] for sp in seq_pairs]
                batch_has_cot = any(any(lbl != -100 for lbl in lbls) for lbls in lm_label_seqs)

                max_t = max(len(s) for s in encoded_seqs)
                pad_id = int(tokenizer.pad_token_id)
                input_ids = torch.full((len(batch_rows), max_t), pad_id, dtype=torch.long, device=exec_device)
                attn_mask = torch.zeros((len(batch_rows), max_t), dtype=torch.long, device=exec_device)
                lm_labels_t = torch.full((len(batch_rows), max_t), -100, dtype=torch.long, device=exec_device)
                for row_i, (seq, lbl_seq) in enumerate(zip(encoded_seqs, lm_label_seqs)):
                    start_col = max_t - len(seq)
                    input_ids[row_i, start_col:] = torch.tensor(seq, dtype=torch.long, device=exec_device)
                    attn_mask[row_i, start_col:] = 1
                    if batch_has_cot:
                        lm_labels_t[row_i, start_col:] = torch.tensor(lbl_seq, dtype=torch.long, device=exec_device)
                position_ids = compute_left_pad_position_ids(attn_mask)

                max_k = max(len(r["allowed_tokens"]) for r in batch_rows)
                cand_ids = torch.zeros((len(batch_rows), max_k), dtype=torch.long, device=exec_device)
                teacher_probs = torch.zeros((len(batch_rows), max_k), dtype=torch.float32, device=exec_device)
                base_logits_t = torch.zeros((len(batch_rows), max_k), dtype=torch.float32, device=exec_device)
                has_teacher: List[bool] = []
                is_replay_batch: List[bool] = []
                valid_k: List[int] = []
                labels_list: List[int] = []
                for row_i, (orig_i, r) in enumerate(zip(batch_indices, batch_rows)):
                    toks = r["allowed_tokens"]
                    valid_k.append(len(toks))
                    labels_list.append(int(r["target_index"]))
                    for k_j, tok in enumerate(toks):
                        cand_ids[row_i, k_j] = get_tok_id(tok)
                    cached_b = align_replay_logits_for_record(r, cached_replay_logits.get(orig_i))
                    row_has_replay_cache = cached_b is not None and len(cached_b) == len(toks)
                    row_is_replay_flag = bool(r.get("is_replay", False)) or row_has_replay_cache
                    if row_has_replay_cache and cached_b is not None:
                        base_logits_t[row_i, : len(toks)] = torch.tensor(cached_b, dtype=torch.float32, device=exec_device)
                        is_replay_batch.append(True)
                    else:
                        is_replay_batch.append(False)

                    tp = r.get("teacher_probs")
                    if not (row_is_replay_flag and skip_kd_on_replay) and isinstance(tp, list) and len(tp) == len(toks):
                        teacher_probs[row_i, : len(toks)] = torch.tensor(tp, dtype=torch.float32, device=exec_device)
                        has_teacher.append(True)
                    else:
                        has_teacher.append(False)

                need_cot_lm = batch_has_cot and lambda_cot_lm > 0.0
                if supports_logits_to_keep and not need_cot_lm:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=position_ids,
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    cot_lm_loss = None
                else:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=position_ids,
                        use_cache=False,
                    )
                    cot_lm_loss = compute_cot_lm_loss(outputs.logits, lm_labels_t) if need_cot_lm else None
                last_logits = outputs.logits[:, -1, :]
                cand_logits = torch.gather(last_logits, dim=-1, index=cand_ids)

                # Factored Frobenius weight-delta EWC penalty on layers 0..mid_lid in FP32 (r x r trace identity)
                ewc_sum = compute_factored_midlayer_ewc_loss(
                    ewc_anchors,
                    ewc_scale_sq=ewc_scale_sq,
                    device=exec_device,
                )

                loss, metrics = compute_wave33_loss(
                    student_logits=cand_logits,
                    valid_k=valid_k,
                    labels=torch.tensor(labels_list, dtype=torch.long, device=exec_device),
                    primitives=[str(r["primitive"]) for r in batch_rows],
                    teacher_probs=teacher_probs,
                    has_teacher=has_teacher,
                    pair_roles=[r.get("pair_role") for r in batch_rows],
                    pair_ids=[r.get("pair_id") for r in batch_rows],
                    contrast_pair_ids=[r.get("contrast_pair_id") for r in batch_rows],
                    inv_perm_indices=[r.get("inv_perm_indices") for r in batch_rows],
                    ewc_delta_sq_sum=ewc_sum,
                    alpha_kd=float(args.alpha_kd),
                    kd_temp=float(args.kd_temp),
                    kd_gold_only=bool(args.kd_gold_only),
                    label_smoothing=float(args.label_smoothing),
                    lambda_coh=float(args.lambda_coh),
                    lambda_flip=float(args.lambda_flip),
                    lambda_perm=float(args.lambda_perm),
                    lambda_cal=float(args.lambda_cal),
                    lambda_rps=lambda_rps_val,
                    lambda_base_kl=float(getattr(args, "lambda_base_kl", 0.0)),
                    lambda_logit_l2=float(args.lambda_logit_l2),
                    lambda_ewc=float(args.lambda_ewc),
                    flip_margin=float(args.flip_margin),
                    base_logits=base_logits_t if any(is_replay_batch) else None,
                    is_replay=is_replay_batch,
                    disable_kd_primitives=list(getattr(args, "disable_kd_primitives", ()) or ()),
                    skip_kd_on_replay=skip_kd_on_replay,
                    skip_kd_on_pairs=bool(getattr(args, "skip_kd_on_pairs", True)),
                    score_ce_weight=score_w,
                    rag_score_ce_weight=rag_score_w,
                    source_families=[str(r.get("source_family") or r.get("slice") or "") for r in batch_rows],
                    normalize_aux_by_batch=bool(getattr(args, "normalize_aux_by_batch", True)),
                    coh_logit_sym_weight=float(getattr(args, "coh_logit_sym_weight", 0.5)),
                    perm_temp=float(getattr(args, "perm_temp", 2.0)),
                    perm_logit_weight=float(getattr(args, "perm_logit_weight", 0.65)),
                    cot_lm_loss=cot_lm_loss,
                    lambda_cot_lm=lambda_cot_lm,
                )
                (loss / float(grad_accum)).backward()
                micro_step += 1
                step_losses.append(metrics)

                is_last_batch = (b_idx + 1) == len(epoch_batches)
                if (micro_step % grad_accum == 0) or is_last_batch:
                    cur_lr = compute_lr_for_step(
                        opt_step,
                        lr=args.lr,
                        warmup_steps=warmup_steps,
                        total_opt_steps=total_opt_steps,
                        schedule=str(getattr(args, "lr_schedule", "cosine")),
                    )
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr * float(pg.get("lr_mult", 1.0))
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if qat_controller is not None and qat_controller.enabled:
                        qat_steps_executed += 1
                    opt_step += 1
                    if opt_step == 1 or opt_step % 50 == 0 or opt_step == total_opt_steps:
                        elapsed = max(1e-6, time.monotonic() - t0)
                        qat_tag = f" qat=g{qat_group_size}" if (qat_controller is not None and qat_controller.enabled) else ""
                        print(
                            f"[train:{profile.key}] epoch={epoch+1}/{args.epochs} opt_step={opt_step}/{total_opt_steps}{qat_tag} "
                            f"lr={cur_lr:.2e} loss={metrics['lossTotal']:.4f} (ce={metrics['lossCe']:.4f} "
                            f"kd={metrics['lossKd']:.4f} flip={metrics['lossFlip']:.4f} coh={metrics['lossCoh']:.4f} "
                            f"perm={metrics['lossPerm']:.4f} cal={metrics['lossCal']:.4f} cot={metrics['lossCotLm']:.4f} "
                            f"ewc={metrics['lossEwc']:.5f}) elapsed={elapsed/60.0:.1f}m",
                            file=sys.stderr,
                        )
                    if qat_vram_smoke_steps > 0 and opt_step >= qat_vram_smoke_steps:
                        smoke_stopped = True
                        break
                    for pct, step_target in ckpt_step_targets:
                        if pct not in saved_ckpt_pcts and opt_step >= step_target and opt_step < total_opt_steps:
                            ckpt_dir = args.out_dir / f"ckpt-pct{pct}"
                            _, ckpt_gguf = _export_adapter_checkpoint(
                                model,
                                ckpt_dir=ckpt_dir,
                                profile=profile,
                                rank=args.lora_rank,
                                alpha=args.lora_alpha,
                                corpus_sha256=corpus_sha,
                            )
                            saved_ckpt_pcts.add(pct)
                            intermediate_ckpts.append(
                                {
                                    "pct": pct,
                                    "optStep": opt_step,
                                    "dirName": ckpt_dir.name,
                                    "ggufLora": ckpt_gguf,
                                }
                            )
                            print(f"[ckpt:{profile.key}] saved {ckpt_dir.name} at opt_step={opt_step}", file=sys.stderr)

                if val_rows and ((b_idx + 1) == mid_eval_step or is_last_batch):
                    v_metrics = _evaluate_hf_val_split(
                        model,
                        val_rows,
                        tokenizer,
                        seq_len=args.seq_len,
                        batch_size=args.batch_size,
                        get_tok_id=get_tok_id,
                        supports_logits_to_keep=supports_logits_to_keep,
                    )
                    v_metrics["epoch"] = epoch + 1
                    v_metrics["microStep"] = micro_step
                    v_metrics["optStep"] = opt_step
                    val_checkpoints.append(v_metrics)
                    print(f"[val:{profile.key}] {json.dumps(v_metrics)}", file=sys.stderr)
                    if v_metrics.get("antiMemorizationWarning"):
                        print(
                            f"[warn:{profile.key}] antiMemorizationWarning: valAcc={v_metrics['valAcc']:.4f} >= {ANTI_MEMORIZATION_VAL_ACC_THRESHOLD} at opt_step={opt_step}",
                            file=sys.stderr,
                        )
            if smoke_stopped:
                break
    finally:
        qat_wrapped_count = qat_controller.wrapped_module_count if qat_controller is not None else 0
        if qat_controller is not None:
            qat_controller.remove()

    qat_peak_alloc_mib: Optional[float] = None
    qat_peak_reserved_mib: Optional[float] = None
    if qat_enabled_run and torch.cuda.is_available():
        qat_peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        qat_peak_reserved_mib = round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2)

    hf_dir: Optional[Path] = None
    gguf_info: Optional[Dict[str, Any]] = None
    if not smoke_stopped:
        hf_dir, gguf_info = _export_adapter_checkpoint(
            model,
            ckpt_dir=args.out_dir,
            profile=profile,
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            corpus_sha256=corpus_sha,
        )

    for hook_h in ple_hooks:
        hook_h.remove()
    ple_hooks.clear()

    if args.export_merged and not smoke_stopped:
        merged = model.merge_and_unload()
        if offload_frozen_tables:
            merged = merged.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        merged.save_pretrained(str(args.out_dir / "hf_merged"))
        tokenizer.save_pretrained(str(args.out_dir / "hf_merged"))

    epoch_mean_loss: Optional[Dict[str, float]] = None
    if step_losses:
        keys_l = list(step_losses[0].keys())
        epoch_mean_loss = {
            k: round(sum(float(sl[k]) for sl in step_losses) / float(len(step_losses)), 6)
            for k in keys_l
        }

    receipt = {
        "schemaVersion": 1,
        "modelSize": profile.key,
        "hfModelId": profile.hf_model_id,
        "pilot35k": bool(args.pilot_35k),
        "pilotSize": int(args.pilot_size) if args.pilot_35k else len(all_rows),
        "trainRecordCount": len(rows),
        "valRecordCount": len(val_rows),
        "recordCount": len(rows),
        "epochs": args.epochs,
        "microSteps": len(step_losses),
        "optimizerSteps": opt_step,
        "gradAccum": grad_accum,
        "lr": args.lr,
        "lowerLayerLrMult": float(getattr(args, "lower_layer_lr_mult", 1.0)),
        "lrSchedule": str(getattr(args, "lr_schedule", "cosine")),
        "lengthBucketSize": int(getattr(args, "length_bucket_size", 256)),
        "onlineOptionShuffle": bool(getattr(args, "online_option_shuffle", False)),
        "resumeAdapter": str(args.resume_adapter.name) if getattr(args, "resume_adapter", None) is not None else None,
        "ewcAnchorMode": "resumed" if getattr(args, "resume_adapter", None) is not None else "base",
        "replayAnchorMode": replay_anchor_mode,
        "weightDecay": float(args.weight_decay),
        "loraRank": args.lora_rank,
        "loraAlpha": float(args.lora_alpha),
        "lossConfig": {
            "alphaKd": float(args.alpha_kd),
            "kdTemp": float(args.kd_temp),
            "kdGoldOnly": bool(args.kd_gold_only),
            "disableKdPrimitives": list(getattr(args, "disable_kd_primitives", ()) or ()),
            "skipKdOnReplay": skip_kd_on_replay,
            "skipKdOnPairs": bool(getattr(args, "skip_kd_on_pairs", True)),
            "scoreCeWeight": score_w,
            "ragScoreCeWeight": rag_score_w,
            "normalizeAuxByBatch": bool(getattr(args, "normalize_aux_by_batch", True)),
            "labelSmoothing": float(args.label_smoothing),
            "lambdaCoh": float(args.lambda_coh),
            "cohLogitSymWeight": float(getattr(args, "coh_logit_sym_weight", 0.5)),
            "lambdaFlip": float(args.lambda_flip),
            "lambdaPerm": float(args.lambda_perm),
            "permTemp": float(getattr(args, "perm_temp", 2.0)),
            "permLogitWeight": float(getattr(args, "perm_logit_weight", 0.65)),
            "lambdaCal": float(args.lambda_cal),
            "lambdaCotLm": lambda_cot_lm,
            "lambdaRps": lambda_rps_val,
            "lambdaBaseKl": float(getattr(args, "lambda_base_kl", 0.0)),
            "lambdaLogitL2": float(args.lambda_logit_l2),
            "lambdaEwc": float(args.lambda_ewc),
            "flipMargin": float(args.flip_margin),
        },
        "topologyAudit": topology_audit,
        "cachedReplayBaseLogitCount": len(cached_replay_logits),
        "targetModuleCount": len(target_modules),
        "anchorMidLayerPairs": len(anchor_lora_pairs),
        "evalOnStart": eval_on_start,
        "epoch0Baseline": epoch0_val_metrics,
        "antiMemorizationWarning": any(bool(vc.get("antiMemorizationWarning")) for vc in val_checkpoints),
        "qatConfig": {
            "enabled": qat_enabled_run,
            "perGroup": qat_group_size,
            "qatStepsRequested": qat_steps,
            "qatStepsExecuted": qat_steps_executed,
            "qatStartOptStep": qat_start_opt_step if qat_enabled_run else None,
            "qatVramSmokeSteps": qat_vram_smoke_steps,
            "smokeStoppedEarly": smoke_stopped,
            "wrappedModuleCount": qat_wrapped_count,
            "peakCudaAllocatedMib": qat_peak_alloc_mib,
            "peakCudaReservedMib": qat_peak_reserved_mib,
        },
        "epochMeanLoss": epoch_mean_loss,
        "finalLoss": step_losses[-1] if step_losses else None,
        "validationCheckpoints": val_checkpoints,
        "intermediateCheckpoints": intermediate_ckpts,
        "ggufLora": gguf_info,
        "hfAdapterDir": hf_dir.name if hf_dir is not None else None,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = args.out_dir / ("qat-vram-smoke-receipt.json" if smoke_stopped else "training-receipt.json")
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    r_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    Path(f"{receipt_path}.sha256").write_text(f"{r_sha}  {receipt_path.name}\n", encoding="utf-8")
    return receipt


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="J-Decision Wave 3.3/3.4 Full-Depth HF RLCD Trainer.")
    parser.add_argument("--model-size", choices=sorted(FULL_DEPTH_PROFILES.keys()), default="e4b")
    parser.add_argument("--dry-run-plan", action="store_true")
    parser.add_argument("--build-pilot-35k", action="store_true")
    parser.add_argument("--train", type=Path, default=None)
    parser.add_argument("--val", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("training/checkpoints/wave33"))
    parser.add_argument("--model-path", type=str, default=None)
    parser.add_argument("--pilot-35k", action="store_true")
    parser.add_argument("--pilot-size", type=int, default=35_000)
    parser.add_argument("--confirm-wave34-ceo-approved", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--require-gemma-turn", action="store_true")
    parser.add_argument("--seq-len", type=int, default=6144)
    parser.add_argument("--lora-rank", type=int, default=64)
    parser.add_argument("--lora-alpha", type=float, default=128.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--lower-layer-lr-mult", type=float, default=1.0)
    parser.add_argument("--lr-schedule", choices=("cosine", "wsd"), default="cosine")
    parser.add_argument("--length-bucket-size", type=int, default=256)
    parser.add_argument("--resume-adapter", type=Path, default=None)
    parser.add_argument("--replay-anchor-mode", choices=("resumed", "base"), default=None)
    parser.add_argument("--online-option-shuffle", action="store_true")
    parser.add_argument("--cache-replay-base-logits", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--alpha-kd", type=float, default=0.5)
    parser.add_argument("--kd-temp", type=float, default=1.5)
    parser.add_argument("--kd-gold-only", action="store_true")
    parser.add_argument("--disable-kd-primitives", nargs="*", default=[])
    parser.add_argument("--skip-kd-on-replay", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-kd-on-pairs", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--score-ce-weight", type=float, default=1.0)
    parser.add_argument("--rag-score-ce-weight", type=float, default=None)
    parser.add_argument("--save-checkpoints-at", nargs="*", type=float, default=[])
    parser.add_argument("--normalize-aux-by-batch", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--lambda-coh", type=float, default=1.0)
    parser.add_argument("--coh-logit-sym-weight", type=float, default=0.5)
    parser.add_argument("--lambda-flip", type=float, default=0.75)
    parser.add_argument("--lambda-perm", type=float, default=0.5)
    parser.add_argument("--perm-temp", type=float, default=2.0)
    parser.add_argument("--perm-logit-weight", type=float, default=0.65)
    parser.add_argument("--lambda-cal", type=float, default=0.25)
    parser.add_argument("--lambda-cot-lm", type=float, default=0.35)
    parser.add_argument("--lambda-rps", type=float, default=1.0)
    parser.add_argument("--lambda-base-kl", type=float, default=0.0)
    parser.add_argument("--lambda-logit-l2", type=float, default=2e-4)
    parser.add_argument("--lambda-ewc", type=float, default=0.08)
    parser.add_argument("--flip-margin", type=float, default=1.25)
    parser.add_argument("--export-merged", action="store_true")
    parser.add_argument("--offload-frozen-tables", action="store_true")
    parser.add_argument(
        "--eval-on-start",
        action="store_true",
        help="Run Epoch-0 validation before optimizer step 1 to establish anti-regression baseline",
    )
    parser.add_argument(
        "--qat-per-group",
        type=int,
        default=0,
        help="Symmetric int4 PerGroup STE fake-quant group size (e.g. 32 matching GGUF Q4_0; 0 disables unless --qat-steps > 0)",
    )
    parser.add_argument(
        "--qat-steps",
        type=int,
        default=0,
        help="Number of final optimizer steps with pure-PyTorch PerGroup symmetric int4 STE QAT active (default: 0)",
    )
    parser.add_argument(
        "--qat-vram-smoke-steps",
        type=int,
        default=0,
        help="Run N optimizer steps with QAT active from step 0 and exit early with VRAM telemetry (default: 0)",
    )
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args(argv)
    if args.qat_per_group < 0:
        parser.error("--qat-per-group must be >= 0")
    if args.qat_steps < 0:
        parser.error("--qat-steps must be >= 0")
    if args.qat_vram_smoke_steps < 0:
        parser.error("--qat-vram-smoke-steps must be >= 0")
    if not math.isfinite(args.score_ce_weight) or args.score_ce_weight <= 0.0 or args.score_ce_weight > MAX_SCORE_CE_WEIGHT:
        parser.error(f"ERR_INVALID_SCORE_CE_WEIGHT: --score-ce-weight must be in (0.0, {MAX_SCORE_CE_WEIGHT}]")
    if args.rag_score_ce_weight is not None and (
        not math.isfinite(args.rag_score_ce_weight)
        or args.rag_score_ce_weight <= 0.0
        or args.rag_score_ce_weight > MAX_RAG_SCORE_CE_WEIGHT
    ):
        parser.error(
            f"ERR_INVALID_RAG_SCORE_CE_WEIGHT: --rag-score-ce-weight must be in (0.0, {MAX_RAG_SCORE_CE_WEIGHT}]"
        )
    if not math.isfinite(args.lambda_rps) or args.lambda_rps < 0.0 or args.lambda_rps > MAX_LAMBDA_RPS:
        parser.error(f"ERR_INVALID_LAMBDA_RPS: --lambda-rps must be in [0.0, {MAX_LAMBDA_RPS}]")
    if not math.isfinite(args.lambda_cot_lm) or args.lambda_cot_lm < 0.0:
        parser.error("--lambda-cot-lm must be >= 0")

    profile = FULL_DEPTH_PROFILES[args.model_size]
    if args.dry_run_plan:
        print(json.dumps(build_dry_run_plan(profile, rank=args.lora_rank, seq_len=args.seq_len), indent=2))
        return 0

    if args.build_pilot_35k:
        if args.train is None or args.out is None:
            parser.error("--build-pilot-35k requires --train and --out")
        rows = [obj for _, obj in sv.load_jsonl_records(args.train)]
        subset = build_stratified_pilot_subset(rows, target_count=int(args.pilot_size), seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        sha = hashlib.sha256(args.out.read_bytes()).hexdigest()
        Path(f"{args.out}.sha256").write_text(f"{sha}  {args.out.name}\n", encoding="utf-8")
        print(json.dumps({"pilotCount": len(subset), "sha256": sha}, indent=2))
        return 0

    if args.train is None:
        parser.error("--train is required unless --dry-run-plan is specified")
    receipt = train_full_depth_hf(args)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
