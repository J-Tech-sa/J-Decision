#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision RLCD + Coherence + Permutation KL + EWC LoRA Trainer.

Features:
- Strictly evaluates cross-entropy / NLL over candidate option tokens [B, K]
  (K <= 255) at the final decision position, avoiding [B*T, V] logit blowups.
- Composite loss:
    L = NLL(label_smoothing) + lambda_brier * Brier + lambda_rps * RPS
        + lambda_coh * |P(A) + P(~A) - 1|^2
        + lambda_perm * KL(stopgrad(P) || P_permuted_aligned)
        + lambda_ewc * EWC_penalty  (default: base_kl, plus base_jacobian / none)
- Layer-outer NVMe prefix precompute (`--prefix-cache-mode cached_nvme|memory`,
  `< 300 MiB` VRAM streaming 1 frozen block at a time) with SHA-256 verified shards.
- Topic/template-grouped train/val split (`split_group`) asserting strict disjointness.
- Multi-architecture support (`k2-horizon`, `gemma4` E4B/12B, `granite`) via
  `training/gguf_models_torch.py` + Gate J (`Apache-2.0`) LoRA GGUF v3 export.
- `--dry-run-budget` computes exact host RAM and GPU VRAM budgets using stdlib
  without requiring torch to be imported.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


@dataclasses.dataclass(frozen=True)
class ModelArchitectureSpec:
    name: str
    params_billions: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    vocab_size: int
    head_dim: Optional[int] = None
    default_license: str = "Apache-2.0"
    architecture: str = "k2-horizon"
    organization: str = "IFM"
    shared_kv_layers: int = 0
    embd_per_layer: int = 0
    lazy_embeddings: bool = False

    @property
    def resolved_head_dim(self) -> int:
        return self.head_dim if self.head_dim is not None else (self.hidden_size // self.num_attention_heads)

    @property
    def max_top_k(self) -> int:
        if self.shared_kv_layers > 0:
            return min(self.num_layers, self.shared_kv_layers)
        return self.num_layers


# Verified physical GGUF geometry for Flagship 4B and approved non-PRC Apache-2.0 BYO specs
MODEL_SPECS: Dict[str, ModelArchitectureSpec] = {
    "e4b": ModelArchitectureSpec(
        name="google/gemma-4-E4B-it",
        params_billions=7.5,
        num_layers=42,
        hidden_size=2560,
        intermediate_size=10240,
        num_attention_heads=8,
        num_kv_heads=2,
        head_dim=256,
        vocab_size=262144,
        architecture="gemma4",
        organization="Google",
        shared_kv_layers=18,
        embd_per_layer=256,
        lazy_embeddings=True,
    ),
    "0.9b": ModelArchitectureSpec(
        name="IFM/Jais-3-0.9B",
        params_billions=1.1,
        num_layers=28,
        hidden_size=1536,
        intermediate_size=5120,
        num_attention_heads=32,
        num_kv_heads=8,
        head_dim=64,
        vocab_size=64256,
        architecture="k2-horizon",
        organization="IFM",
    ),
    "granite-3b": ModelArchitectureSpec(
        name="ibm-granite/granite-4.0-micro",
        params_billions=3.4,
        num_layers=40,
        hidden_size=2560,
        intermediate_size=8192,
        num_attention_heads=40,
        num_kv_heads=8,
        head_dim=64,
        vocab_size=100352,
        architecture="granite",
        organization="IBM",
        lazy_embeddings=True,
    ),
    "12b": ModelArchitectureSpec(
        name="google/gemma-4-12b-it",
        params_billions=12.0,
        num_layers=48,
        hidden_size=3840,
        intermediate_size=15360,
        num_attention_heads=16,
        num_kv_heads=8,
        head_dim=256,
        vocab_size=262144,
        architecture="gemma4",
        organization="Google",
        lazy_embeddings=True,
    ),
}

QUANT_BYTES_PER_PARAM: Dict[str, float] = {
    "fp16": 2.0,
    "bf16": 2.0,
    "q8_0": 1.0625,
    "q4_k_m": 0.5625,
    "q4_0": 0.5625,
}


def estimate_block_param_counts(spec: ModelArchitectureSpec, lora_rank: int) -> Tuple[int, int, int]:
    """Returns (per_block_base_params, per_block_lora_params, embed_and_head_params)."""
    h = spec.hidden_size
    inter = spec.intermediate_size
    head_d = spec.resolved_head_dim
    q_dim = spec.num_attention_heads * head_d
    kv_dim = spec.num_kv_heads * head_d

    attn_params = h * q_dim + h * kv_dim + h * kv_dim + q_dim * h
    mlp_params = 3 * h * inter + 2 * h
    if spec.embd_per_layer > 0:
        mlp_params += 2 * h * spec.embd_per_layer
    per_block_base = attn_params + mlp_params

    # Gemma4 E4B shared-KV tail omits attn_k & attn_v (5 projections); standard models have 7
    if spec.shared_kv_layers > 0:
        lora_pairs = (
            (h, q_dim),
            (q_dim, h),
            (h, inter),
            (h, inter),
            (inter, h),
        )
    else:
        lora_pairs = (
            (h, q_dim),
            (h, kv_dim),
            (h, kv_dim),
            (q_dim, h),
            (h, inter),
            (h, inter),
            (inter, h),
        )
    per_block_lora = sum((in_d + out_d) * lora_rank for in_d, out_d in lora_pairs)
    embed_params = spec.vocab_size * h
    return per_block_base, per_block_lora, embed_params


def estimate_training_budget(
    model_size: str,
    quant: str = "q4_k_m",
    lora_rank: int = 16,
    top_k: Optional[int] = None,
    batch_size: int = 4,
    seq_len: int = 1024,
    num_options_max: int = 16,
    vram_budget_mib: float = 7702.0,
    host_ram_budget_mib: float = 61000.0,
    cpu_frozen_prefix: bool = True,
    gradient_checkpointing: bool = True,
) -> Dict[str, Any]:
    if model_size not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_size '{model_size}'. Choose from: {sorted(MODEL_SPECS)}")
    if quant not in QUANT_BYTES_PER_PARAM:
        raise ValueError(f"Unsupported quant '{quant}'. Choose from: {sorted(QUANT_BYTES_PER_PARAM)}")

    spec = MODEL_SPECS[model_size]
    per_block_base, per_block_lora, embed_params = estimate_block_param_counts(spec, lora_rank)
    q_bpp = QUANT_BYTES_PER_PARAM[quant]
    mib = 1024.0 * 1024.0
    max_k = spec.max_top_k

    def compute_for_k(k: int) -> Dict[str, Any]:
        frozen_blocks = max(0, spec.num_layers - k)
        if cpu_frozen_prefix:
            host_weight_bpp = 2.0 if spec.params_billions <= 4.5 else q_bpp
            # Lazy memmap embeddings hold ~0 MiB in dense host RAM; non-lazy holds quantized or bf16 table
            emb_ram_bytes = 0.0 if spec.lazy_embeddings else (2 * embed_params * host_weight_bpp)
            frozen_ram_mib = ((frozen_blocks * per_block_base) * host_weight_bpp + emb_ram_bytes) / mib
            prefix_cache_ram_mib = (4 * batch_size * seq_len * spec.hidden_size * 2.0) / mib
            gpu_frozen_base_mib = (per_block_base * 2.0) / mib if frozen_blocks > 0 else 0.0
            gpu_head_slice_mib = (num_options_max * spec.hidden_size * 4.0) / mib
        else:
            frozen_ram_mib = 0.0
            prefix_cache_ram_mib = 0.0
            gpu_frozen_base_mib = (frozen_blocks * per_block_base * 2.0) / mib
            gpu_head_slice_mib = (num_options_max * spec.hidden_size * 4.0) / mib

        gpu_active_base_mib = (k * per_block_base * 2.0) / mib
        trainable_lora_params = k * per_block_lora
        gpu_lora_optimizer_mib = (trainable_lora_params * 24.0) / mib

        ckpt_factor = 1.5 if gradient_checkpointing else float(max(1, k))
        gpu_activations_mib = (
            (batch_size * seq_len * spec.hidden_size * 2.0 * (k + ckpt_factor * 3.0)) / mib
        )
        gpu_decision_logits_mib = (batch_size * num_options_max * 4.0) / mib
        cuda_runtime_overhead_mib = 420.0

        total_gpu_vram_mib = (
            gpu_frozen_base_mib
            + gpu_active_base_mib
            + gpu_head_slice_mib
            + gpu_lora_optimizer_mib
            + gpu_activations_mib
            + gpu_decision_logits_mib
            + cuda_runtime_overhead_mib
        )
        total_host_ram_mib = frozen_ram_mib + prefix_cache_ram_mib + 1536.0

        return {
            "topK": k,
            "frozenBlocks": frozen_blocks,
            "trainableLoraParams": trainable_lora_params,
            "estimatedPeakVramMib": round(total_gpu_vram_mib, 2),
            "estimatedHostRamMib": round(total_host_ram_mib, 2),
            "vramBreakdownMib": {
                "activeTopKWeights": round(gpu_active_base_mib, 2),
                "frozenBaseOnGpu": round(gpu_frozen_base_mib, 2),
                "decisionHeadSlice": round(gpu_head_slice_mib, 2),
                "loraParamsGradsAdamEwc": round(gpu_lora_optimizer_mib, 2),
                "activations": round(gpu_activations_mib, 2),
                "decisionLogits": round(gpu_decision_logits_mib, 4),
                "cudaOverhead": cuda_runtime_overhead_mib,
            },
            "fitsVram": total_gpu_vram_mib <= vram_budget_mib,
            "fitsHostRam": total_host_ram_mib <= host_ram_budget_mib,
        }

    if top_k is not None:
        if not (1 <= top_k <= max_k):
            raise ValueError(f"top_k must be in [1, {max_k}] for {model_size} (got {top_k})")
        selected = compute_for_k(top_k)
        selection_mode = "explicit"
    else:
        selected = compute_for_k(1)
        for candidate_k in range(max_k, 0, -1):
            probe = compute_for_k(candidate_k)
            if probe["fitsVram"] and probe["fitsHostRam"]:
                selected = probe
                break
        selection_mode = "auto_max_safe"

    return {
        "modelSize": model_size,
        "modelName": spec.name,
        "architecture": spec.architecture,
        "baseModelOrganization": spec.organization,
        "license": spec.default_license,
        "quant": quant,
        "numLayers": spec.num_layers,
        "sharedKvLayers": spec.shared_kv_layers,
        "embdPerLayer": spec.embd_per_layer,
        "maxTopK": max_k,
        "hiddenSize": spec.hidden_size,
        "intermediateSize": spec.intermediate_size,
        "numAttentionHeads": spec.num_attention_heads,
        "numKvHeads": spec.num_kv_heads,
        "headDim": spec.resolved_head_dim,
        "vocabSize": spec.vocab_size,
        "loraRank": lora_rank,
        "batchSize": batch_size,
        "seqLen": seq_len,
        "cpuFrozenPrefix": cpu_frozen_prefix,
        "gradientCheckpointing": gradient_checkpointing,
        "vramBudgetMib": vram_budget_mib,
        "hostRamBudgetMib": host_ram_budget_mib,
        "selectionMode": selection_mode,
        "feasible": bool(selected["fitsVram"] and selected["fitsHostRam"]),
        **selected,
    }


def compute_rlcd_composite_loss(
    logits: Any,
    targets: Any,
    *,
    is_ordinal_mask: Optional[Any] = None,
    complement_pairs: Optional[Tuple[Any, Any]] = None,
    complement_targets: Optional[Tuple[Any, Any]] = None,
    permutation_pairs: Optional[Tuple[Any, Any, Any]] = None,
    lora_delta_params: Optional[Sequence[Tuple[Any, Any, Any]]] = None,
    base_logits: Optional[Any] = None,
    ewc_mode: str = "base_kl",
    label_smoothing: float = 0.0,
    lambda_brier: float = 0.50,
    lambda_rps: float = 0.25,
    lambda_coh: float = 0.30,
    coh_logit_sym_weight: float = 0.0,
    lambda_perm: float = 0.20,
    perm_temp: float = 2.0,
    lambda_perm_logit: float = 0.40,
    lambda_ewc: float = 0.05,
    lambda_logit_l2: float = 0.0,
) -> Tuple[Any, Dict[str, float]]:
    """
    Pure PyTorch implementation of J-Decision's strictly proper RLCD + Commitment-Preserving
    Coherence + High-Temperature Symmetric JSD / Centered-Logit SmoothL1 + EWC objective.
    """
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    # Apply label smoothing strictly on choice/score (K >= 3), keeping 0.0 on binary noul (K == 2).
    eps_ls = 0.0 if int(logits.shape[-1]) == 2 else max(0.0, float(label_smoothing))

    if targets.dim() == 1:
        y_one_hot = F.one_hot(targets.long(), num_classes=logits.shape[-1]).to(probs.dtype)
        if eps_ls > 0.0:
            y_smooth = (1.0 - eps_ls) * y_one_hot + eps_ls / float(logits.shape[-1])
            nll = -(y_smooth * log_probs).sum(dim=-1).mean()
        else:
            nll = F.nll_loss(log_probs, targets.long())
    else:
        y_one_hot = targets.to(probs.dtype)
        if eps_ls > 0.0:
            y_smooth = (1.0 - eps_ls) * y_one_hot + eps_ls / float(logits.shape[-1])
            nll = -(y_smooth * log_probs).sum(dim=-1).mean()
        else:
            nll = -(y_one_hot * log_probs).sum(dim=-1).mean()

    brier = torch.mean(torch.sum((probs - y_one_hot) ** 2, dim=-1))

    if is_ordinal_mask is not None and torch.any(is_ordinal_mask):
        p_ord = probs[is_ordinal_mask]
        y_ord = y_one_hot[is_ordinal_mask]
        cdf_p = torch.cumsum(p_ord, dim=-1)[:, :-1]
        cdf_y = torch.cumsum(y_ord, dim=-1)[:, :-1]
        rps = torch.mean((cdf_p - cdf_y) ** 2)
    else:
        rps = torch.zeros((), dtype=logits.dtype, device=logits.device)

    if complement_pairs is not None:
        logits_a, logits_not_a = complement_pairs
        p_a_yes = F.softmax(logits_a, dim=-1)[:, 0]
        p_not_a_yes = F.softmax(logits_not_a, dim=-1)[:, 0]
        if complement_targets is not None:
            tgt_a, tgt_b = complement_targets
            p_a_gold = torch.where(tgt_a == 0, p_a_yes, 1.0 - p_a_yes)
            p_b_gold = torch.where(tgt_b == 0, p_not_a_yes, 1.0 - p_not_a_yes)
            a_is_anchor = p_a_gold.detach() >= p_b_gold.detach()
        else:
            a_is_anchor = torch.abs(p_a_yes - 0.5).detach() >= torch.abs(p_not_a_yes - 0.5).detach()
        p_weak = torch.where(a_is_anchor, p_not_a_yes, p_a_yes)
        p_anchor = torch.where(a_is_anchor, p_a_yes, p_not_a_yes).detach()
        prob_err = torch.abs(p_weak - (1.0 - p_anchor))
        coh_loss = torch.mean(prob_err ** 2 + 0.5 * prob_err)
        if float(coh_logit_sym_weight) > 0.0:
            delta_a = logits_a[:, 0] - logits_a[:, 1]
            delta_not_a = logits_not_a[:, 0] - logits_not_a[:, 1]
            logit_sym = F.smooth_l1_loss(delta_a + delta_not_a, torch.zeros_like(delta_a), beta=0.5)
            coh_loss = coh_loss + float(coh_logit_sym_weight) * logit_sym
    else:
        coh_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)

    if permutation_pairs is not None:
        logits_orig, logits_perm, inv_perm_indices = permutation_pairs
        aligned_logits_perm = torch.gather(logits_perm, dim=-1, index=inv_perm_indices)
        t_perm = max(1e-3, float(perm_temp))
        log_p_o_t = F.log_softmax(logits_orig / t_perm, dim=-1)
        log_p_p_t = F.log_softmax(aligned_logits_perm / t_perm, dim=-1)
        p_o_t = torch.exp(log_p_o_t)
        p_p_t = torch.exp(log_p_p_t)
        log_m_t = torch.log((0.5 * (p_o_t + p_p_t)).clamp(min=1e-7))
        kl_o_m = torch.sum(p_o_t * (log_p_o_t - log_m_t), dim=-1)
        kl_p_m = torch.sum(p_p_t * (log_p_p_t - log_m_t), dim=-1)
        perm_kl = 0.5 * torch.mean(kl_o_m + kl_p_m) * (t_perm * t_perm)
        z_o_c = logits_orig - logits_orig.mean(dim=-1, keepdim=True)
        z_p_c = aligned_logits_perm - aligned_logits_perm.mean(dim=-1, keepdim=True)
        perm_logit = F.smooth_l1_loss(z_o_c, z_p_c, beta=0.5)
    else:
        perm_kl = torch.zeros((), dtype=logits.dtype, device=logits.device)
        perm_logit = torch.zeros((), dtype=logits.dtype, device=logits.device)

    if ewc_mode == "none":
        ewc_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)
    elif base_logits is not None and ewc_mode == "base_kl":
        base_det = base_logits.detach().to(device=logits.device, dtype=logits.dtype)
        p_base = F.softmax(base_det, dim=-1)
        log_p_base = F.log_softmax(base_det, dim=-1)
        ewc_loss = torch.clamp(
            torch.mean(torch.sum(p_base * (log_p_base - log_probs), dim=-1)),
            min=0.0,
        )
    elif lora_delta_params:
        ewc_sum = torch.zeros((), dtype=logits.dtype, device=logits.device)
        for param, anchor, fisher in lora_delta_params:
            ewc_sum = ewc_sum + torch.sum(fisher * (param - anchor) ** 2)
        ewc_loss = 0.5 * ewc_sum
    else:
        ewc_loss = torch.zeros((), dtype=logits.dtype, device=logits.device)

    if float(lambda_logit_l2) > 0.0:
        z_c = logits - logits.mean(dim=-1, keepdim=True)
        logit_l2 = torch.mean(z_c * z_c)
    else:
        logit_l2 = torch.zeros((), dtype=logits.dtype, device=logits.device)

    total = (
        nll
        + lambda_brier * brier
        + lambda_rps * rps
        + lambda_coh * coh_loss
        + lambda_perm * perm_kl
        + lambda_perm_logit * perm_logit
        + lambda_ewc * ewc_loss
        + float(lambda_logit_l2) * logit_l2
    )
    metrics = {
        "total": float(total.detach().item()),
        "nll": float(nll.detach().item()),
        "brier": float(brier.detach().item()),
        "rps": float(rps.detach().item()),
        "coherence": float(coh_loss.detach().item()),
        "permutation_kl": float(perm_kl.detach().item()),
        "permutation_logit": float(perm_logit.detach().item()),
        "ewc": float(ewc_loss.detach().item()),
        "logit_l2": float(logit_l2.detach().item()),
    }
    return total, metrics


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_vmhwm_mib() -> float:
    status_path = Path("/proc/self/status")
    if not status_path.exists():
        return 0.0
    for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024.0, 2)
    return 0.0


def _resolve_split_group(rec: Dict[str, Any]) -> str:
    sg = rec.get("split_group")
    if isinstance(sg, str) and sg.strip():
        return sg.strip()
    sl = str(rec.get("slice", "unknown")).strip()
    lang = str(rec.get("language", "en")).strip()
    topic_or_tpl = (
        rec.get("topic")
        or rec.get("template_id")
        or rec.get("domain")
        or "default"
    )
    return f"{sl}::{lang}::{str(topic_or_tpl).strip()}"


def _tokenize_and_prepare_records(
    records: List[Dict[str, Any]],
    tokenizer: Any,
    max_seq_len: int,
    *,
    prompt_template: str = "raw",
) -> List[Dict[str, Any]]:
    from generate_rlcd_corpus import CANONICAL_ALPHA_62, compile_prompt_text  # noqa: E402

    prepared: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        prompt_text = rec.get("prompt")
        if (
            prompt_template != "raw"
            and isinstance(rec.get("context_text"), str)
            and isinstance(rec.get("instructions"), str)
            and isinstance(rec.get("options"), list)
        ):
            opts_seq = tuple((o["token"], o["key"], o["description"]) for o in rec["options"])
            prompt_text = compile_prompt_text(
                language=rec["language"],
                question_id=str(rec.get("question_id", "q")),
                domain=rec.get("prompt_domain"),
                context_text=rec["context_text"],
                instructions=rec["instructions"],
                options=opts_seq,
                template_format=prompt_template,
            )
        elif not isinstance(prompt_text, str) and isinstance(rec.get("contextText"), str):
            lang = str(rec["language"])
            prim = str(rec["primitive"])
            if prim == "noul":
                opts_seq = (("Y", "yes", "نعم" if lang == "ar" else "Yes"), ("N", "no", "لا" if lang == "ar" else "No"))
            elif prim == "score":
                lvls = rec.get("levels") or [1, 2, 3, 4, 5]
                opts_seq = tuple((str(l), str(l), f"المستوى {l}" if lang == "ar" else f"Level {l}") for l in lvls)
            else:
                raw_opts = rec.get("options") or {}
                opts_seq = tuple((CANONICAL_ALPHA_62[i], k, str(d)) for i, (k, d) in enumerate(raw_opts.items()))
            prompt_text = compile_prompt_text(
                language=lang,
                question_id="q",
                domain=None,
                context_text=rec["contextText"],
                instructions=rec["instructions"],
                options=opts_seq,
                template_format=prompt_template,
            )

        ids = tokenizer.encode(prompt_text)
        if len(ids) > max_seq_len:
            if getattr(tokenizer, "add_bos_token", False) and len(ids) > 1:
                ids = [ids[0]] + ids[-(max_seq_len - 1) :]
            else:
                ids = ids[-max_seq_len:]
        cand_ids = [tokenizer.token_to_id(tok) for tok in rec["allowed_tokens"]]
        prepared.append(
            {
                "item_idx": idx,
                "id": rec["id"],
                "slice": rec.get("slice", "unknown"),
                "split_group": _resolve_split_group(rec),
                "language": rec["language"],
                "primitive": rec["primitive"],
                "input_ids": ids,
                "seq_len": len(ids),
                "cand_ids": cand_ids,
                "target_index": int(rec["target_index"]),
                "pair_id": rec.get("pair_id"),
                "contrast_pair_id": rec.get("contrast_pair_id"),
                "pair_role": rec.get("pair_role"),
                "inv_perm_indices": rec.get("inv_perm_indices"),
            }
        )
    return prepared


def _resolve_pair_unit_key(rec: Mapping[str, Any], fallback_suffix: Any) -> str:
    """Keep primary/complement, primary/permuted, and contrast pairs co-located across splits, caps, and NVMe shards."""
    cid = rec.get("contrast_pair_id")
    if isinstance(cid, str) and cid.strip():
        return f"contrast::{cid.strip()}"
    pid = rec.get("pair_id")
    role = rec.get("pair_role")
    if role == "contrast" and isinstance(pid, str) and pid.strip():
        return f"contrast::{pid.strip()}"
    if isinstance(pid, str) and pid.strip():
        return f"pair::{pid.strip()}"
    return f"solo::{fallback_suffix}"


def group_split_train_val(
    prepared: List[Dict[str, Any]],
    val_fraction: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Template/topic-grouped split over `split_group` (keeping connected `pair_id` and
    `contrast_pair_id` units together) while asserting strict disjointness:
    `set(train_groups).isdisjoint(set(val_groups))`.
    """
    # Union-find over split_group labels connected by shared pair_id / contrast_pair_id
    parent: Dict[str, str] = {}

    def find(g: str) -> str:
        while parent.get(g, g) != g:
            parent[g] = parent.get(parent[g], parent[g])
            g = parent[g]
        return g

    def union(g1: str, g2: str) -> None:
        r1, r2 = find(g1), find(g2)
        if r1 != r2:
            parent[r2] = r1

    pair_groups: Dict[str, List[str]] = {}
    for item in prepared:
        sg = _resolve_split_group(item)
        item["split_group"] = sg
        parent.setdefault(sg, sg)
        u_key = _resolve_pair_unit_key(item, item["item_idx"])
        if not u_key.startswith("solo::"):
            pair_groups.setdefault(u_key, []).append(sg)

    for sgs in pair_groups.values():
        first = sgs[0]
        for other in sgs[1:]:
            union(first, other)

    units_map: Dict[str, List[Dict[str, Any]]] = {}
    for item in prepared:
        root = find(item["split_group"])
        units_map.setdefault(root, []).append(item)

    units = list(units_map.values())
    rng = random.Random(seed)
    rng.shuffle(units)

    if len(units) >= 2 and val_fraction > 0:
        n_val = min(len(units) - 1, max(1, int(round(len(units) * val_fraction))))
    else:
        n_val = 0

    val_units = units[:n_val]
    train_units = units[n_val:] if n_val > 0 else units

    train_items = [it for u in train_units for it in u]
    val_items = [it for u in val_units for it in u]

    train_groups = {it["split_group"] for it in train_items}
    val_groups = {it["split_group"] for it in val_items}
    assert train_groups.isdisjoint(val_groups), (
        f"split_group overlap detected between train and val: {sorted(train_groups & val_groups)[:5]}"
    )
    return train_items, val_items


def _group_pair_safe_split(
    prepared: List[Dict[str, Any]],
    val_fraction: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    return group_split_train_val(prepared, val_fraction=val_fraction, seed=seed)


def _build_training_batches(
    items: List[Dict[str, Any]],
    batch_size: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pair_buckets: Dict[str, List[Dict[str, Any]]] = {}
    contrast_buckets: Dict[str, List[Dict[str, Any]]] = {}
    singletons: List[Dict[str, Any]] = []
    for it in items:
        u_key = _resolve_pair_unit_key(it, it["item_idx"])
        if u_key.startswith("contrast::"):
            contrast_buckets.setdefault(u_key, []).append(it)
        elif u_key.startswith("pair::"):
            pair_buckets.setdefault(u_key, []).append(it)
        else:
            singletons.append(it)

    noul_pairs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    perm_pairs_by_k: Dict[int, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for _, grp in pair_buckets.items():
        if len(grp) != 2:
            singletons.extend(grp)
            continue
        by_role = {g.get("pair_role"): g for g in grp}
        if "primary" in by_role and "complement" in by_role:
            noul_pairs.append((by_role["primary"], by_role["complement"]))
        elif "primary" in by_role and "permuted" in by_role and by_role["permuted"].get("inv_perm_indices"):
            k = len(by_role["primary"]["cand_ids"])
            perm_pairs_by_k.setdefault(k, []).append((by_role["primary"], by_role["permuted"]))
        else:
            singletons.extend(grp)

    contrast_pairs_by_sig: Dict[Tuple[int, bool], List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
    for _, grp in contrast_buckets.items():
        if len(grp) != 2:
            singletons.extend(grp)
            continue
        k0, ord0 = len(grp[0]["cand_ids"]), grp[0]["primitive"] == "score"
        k1, ord1 = len(grp[1]["cand_ids"]), grp[1]["primitive"] == "score"
        if (k0, ord0) != (k1, ord1):
            singletons.extend(grp)
            continue
        contrast_pairs_by_sig.setdefault((k0, ord0), []).append((grp[0], grp[1]))

    batches: List[Dict[str, Any]] = []
    pair_bs = max(1, batch_size // 2)

    noul_pairs.sort(key=lambda pr: max(pr[0]["seq_len"], pr[1]["seq_len"]))
    for i in range(0, len(noul_pairs), pair_bs):
        chunk = noul_pairs[i : i + pair_bs]
        batches.append({"kind": "noul_pair", "items": chunk})

    for _, p_list in perm_pairs_by_k.items():
        p_list.sort(key=lambda pr: max(pr[0]["seq_len"], pr[1]["seq_len"]))
        for i in range(0, len(p_list), pair_bs):
            chunk = p_list[i : i + pair_bs]
            batches.append({"kind": "perm_pair", "items": chunk})

    for (k, is_ord), c_list in contrast_pairs_by_sig.items():
        c_list.sort(key=lambda pr: max(pr[0]["seq_len"], pr[1]["seq_len"]))
        for i in range(0, len(c_list), pair_bs):
            chunk = c_list[i : i + pair_bs]
            flat_chunk = [item for pair in chunk for item in pair]
            batches.append({"kind": "contrast_pair", "k": k, "is_ordinal": is_ord, "items": flat_chunk})

    solo_buckets: Dict[Tuple[int, bool], List[Dict[str, Any]]] = {}
    for it in singletons:
        k = len(it["cand_ids"])
        is_ord = it["primitive"] == "score"
        solo_buckets.setdefault((k, is_ord), []).append(it)

    for (k, is_ord), s_list in solo_buckets.items():
        s_list.sort(key=lambda x: x["seq_len"])
        for i in range(0, len(s_list), batch_size):
            chunk = s_list[i : i + batch_size]
            batches.append({"kind": "singleton", "k": k, "is_ordinal": is_ord, "items": chunk})

    rng.shuffle(batches)
    return batches


def _collate_sequences(seq_items: Sequence[Dict[str, Any]]) -> Tuple[Any, Any, Any, Any]:
    import torch

    max_len = max(it["seq_len"] for it in seq_items)
    b = len(seq_items)
    input_ids = torch.zeros((b, max_len), dtype=torch.long)
    last_pos = torch.empty((b,), dtype=torch.long)
    cand_ids = torch.tensor([it["cand_ids"] for it in seq_items], dtype=torch.long)
    targets = torch.tensor([it["target_index"] for it in seq_items], dtype=torch.long)
    for row_idx, it in enumerate(seq_items):
        ids = it["input_ids"]
        input_ids[row_idx, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        last_pos[row_idx] = len(ids) - 1
    return input_ids, last_pos, cand_ids, targets


def _collate_cached_prefix_batch(
    seq_items: Sequence[Dict[str, Any]],
    entry_map: Mapping[int, Dict[str, Any]],
    compute_dtype: Any,
) -> Tuple[Dict[str, Any], Any, Any, Any, Any]:
    import torch

    bundles = [entry_map[int(it["item_idx"])] for it in seq_items]
    b = len(bundles)
    max_len = max(int(bu["h"].shape[0]) for bu in bundles)
    hidden_size = int(bundles[0]["h"].shape[1])

    h_pad = torch.zeros((b, max_len, hidden_size), dtype=compute_dtype)
    last_pos = torch.empty((b,), dtype=torch.long)
    cand_ids = torch.tensor([it["cand_ids"] for it in seq_items], dtype=torch.long)
    targets = torch.tensor([it["target_index"] for it in seq_items], dtype=torch.long)
    base_logits = torch.stack([bu["base_logits"] for bu in bundles], dim=0).float()

    for idx, bu in enumerate(bundles):
        t = int(bu["h"].shape[0])
        h_pad[idx, :t, :] = bu["h"].to(dtype=compute_dtype)
        last_pos[idx] = t - 1

    prefix_state: Dict[str, Any] = {"h": h_pad, "seq_len": max_len}

    if "ple_tail" in bundles[0]:
        _, top_k_d, emb_ple = bundles[0]["ple_tail"].shape
        ple_pad = torch.zeros((b, max_len, top_k_d, emb_ple), dtype=compute_dtype)
        for idx, bu in enumerate(bundles):
            t = int(bu["ple_tail"].shape[0])
            ple_pad[idx, :t, :, :] = bu["ple_tail"].to(dtype=compute_dtype)
        prefix_state["ple_tail"] = ple_pad

    if "shared_kv" in bundles[0]:
        kv_dict: Dict[str, Tuple[Any, Any]] = {}
        for kv_key, (k0, v0) in bundles[0]["shared_kv"].items():
            n_kv_h, _, head_d = k0.shape
            k_pad = torch.zeros((b, n_kv_h, max_len, head_d), dtype=compute_dtype)
            v_pad = torch.zeros((b, n_kv_h, max_len, head_d), dtype=compute_dtype)
            for idx, bu in enumerate(bundles):
                ki, vi = bu["shared_kv"][kv_key]
                t = int(ki.shape[1])
                k_pad[idx, :, :t, :] = ki.to(dtype=compute_dtype)
                v_pad[idx, :, :t, :] = vi.to(dtype=compute_dtype)
            kv_dict[kv_key] = (k_pad, v_pad)
        prefix_state["shared_kv"] = kv_dict

    return prefix_state, last_pos, cand_ids, targets, base_logits


def compute_prefix_cache_key(
    *,
    gguf_path: Path,
    dataset_sha256: str,
    split_layer: int,
    prompt_template: str,
    max_seq_len: int,
) -> str:
    from gguf_models_torch import sha256_gguf_header  # noqa: E402

    gguf_size = gguf_path.stat().st_size
    gguf_header_digest = sha256_gguf_header(gguf_path)
    payload = json.dumps(
        {
            "schema": 1,
            "gguf_size": gguf_size,
            "gguf_header_digest": gguf_header_digest,
            "dataset_sha256": dataset_sha256,
            "split_layer": int(split_layer),
            "prompt_template": prompt_template,
            "max_seq_len": int(max_seq_len),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _unpad_and_store_batch(
    *,
    batch_items: Sequence[Dict[str, Any]],
    prefix_state: Dict[str, Any],
    base_logits: Any,
    out_entries: Dict[int, Dict[str, Any]],
) -> None:
    import torch

    h_batch = prefix_state["h"].to(dtype=torch.bfloat16).cpu()
    base_cpu = base_logits.detach().to(dtype=torch.float32).cpu()
    ple_batch = prefix_state.get("ple_tail")
    if ple_batch is not None:
        ple_batch = ple_batch.to(dtype=torch.bfloat16).cpu()
    shared_kv = prefix_state.get("shared_kv")
    shared_kv_cpu = (
        {
            k: (v[0].to(dtype=torch.bfloat16).cpu(), v[1].to(dtype=torch.bfloat16).cpu())
            for k, v in shared_kv.items()
        }
        if shared_kv
        else None
    )

    for row_idx, item in enumerate(batch_items):
        t = int(item["seq_len"])
        entry: Dict[str, Any] = {
            "h": h_batch[row_idx, :t, :].clone(),
            "base_logits": base_cpu[row_idx].clone(),
        }
        if ple_batch is not None:
            entry["ple_tail"] = ple_batch[row_idx, :t, :, :].clone()
        if shared_kv_cpu is not None:
            entry["shared_kv"] = {
                k: (kv_t[0][row_idx, :, :t, :].clone(), kv_t[1][row_idx, :, :t, :].clone())
                for k, kv_t in shared_kv_cpu.items()
            }
        out_entries[int(item["item_idx"])] = entry


def _slice_prefix_state(prefix_state: Dict[str, Any], start: int, end: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "h": prefix_state["h"][start:end],
        "seq_len": prefix_state["seq_len"],
    }
    if prefix_state.get("ple_tail") is not None:
        out["ple_tail"] = prefix_state["ple_tail"][start:end]
    if prefix_state.get("shared_kv") is not None:
        out["shared_kv"] = {
            k: (v[0][start:end], v[1][start:end]) for k, v in prefix_state["shared_kv"].items()
        }
    return out


def precompute_prefix_cache(
    *,
    model: Any,
    prepared: Sequence[Dict[str, Any]],
    dataset_sha256: str,
    prompt_template: str,
    max_seq_len: int,
    prefix_cache_mode: str,
    prefix_cache_dir: Path,
    precompute_batch_size: int = 32,
    shard_size: int = 512,
    tail_batch_size: int = 4,
) -> Dict[str, Any]:
    """
    Execute layer-outer streaming prefix precomputation (`< 300 MiB` VRAM) and store
    either sharded SHA-256 verified `bf16` files on NVMe (`cached_nvme`) or in RAM (`memory`).
    """
    import torch

    cache_key = compute_prefix_cache_key(
        gguf_path=model.gguf_path,
        dataset_sha256=dataset_sha256,
        split_layer=model.split_layer,
        prompt_template=prompt_template,
        max_seq_len=max_seq_len,
    )

    if prefix_cache_mode == "cached_nvme":
        cache_root = prefix_cache_dir / cache_key
        manifest_path = cache_root / "manifest.json"
        manifest_sha_path = cache_root / "manifest.sha256"
        if manifest_path.exists() and manifest_sha_path.exists():
            expected_m_sha = manifest_sha_path.read_text(encoding="utf-8").strip().split()[0]
            actual_m_sha = _sha256_file(manifest_path)
            if expected_m_sha == actual_m_sha:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                shards_ok = True
                for sh in manifest.get("shards", []):
                    sh_path = cache_root / sh["file"]
                    if not sh_path.exists() or _sha256_file(sh_path) != sh["sha256"]:
                        shards_ok = False
                        break
                if shards_ok and int(manifest.get("totalItems", -1)) == len(prepared):
                    return {
                        "mode": "cached_nvme",
                        "cacheHit": True,
                        "cacheKey": cache_key,
                        "cacheDir": cache_root,
                        "manifest": manifest,
                    }

    # Partition by length-sorted units while preserving pair_id and contrast_pair_id co-location inside shards
    unit_map: Dict[str, List[Dict[str, Any]]] = {}
    for it in prepared:
        u_key = _resolve_pair_unit_key(it, it["item_idx"])
        unit_map.setdefault(u_key, []).append(it)
    units = sorted(unit_map.values(), key=lambda u: max(x["seq_len"] for x in u))

    shards_items: List[List[Dict[str, Any]]] = []
    cur_shard: List[Dict[str, Any]] = []
    eff_shard_size = max(precompute_batch_size, shard_size)
    for u in units:
        if cur_shard and len(cur_shard) + len(u) > eff_shard_size:
            shards_items.append(cur_shard)
            cur_shard = []
        cur_shard.extend(u)
    if cur_shard:
        shards_items.append(cur_shard)

    was_training = model.training
    model.eval()
    prev_devices = [next(blk.parameters(), next(blk.buffers())).device for blk in model.frozen_blocks]
    stream_dev = model.gpu_device

    shard_records: List[Dict[str, Any]] = []
    item_to_shard: Dict[str, str] = {}
    memory_entries: Dict[int, Dict[str, Any]] = {}

    if prefix_cache_mode == "cached_nvme":
        cache_root = prefix_cache_dir / cache_key
        cache_root.mkdir(parents=True, exist_ok=True)
    else:
        cache_root = None

    offload_active = (
        stream_dev.type == "cuda"
        and model.split_layer > 0
        and hasattr(model, "active_blocks")
        and len(model.active_blocks) > 0
    )
    eff_tail_bs = max(1, int(tail_batch_size))

    with torch.no_grad():
        try:
            for sh_idx, sh_items in enumerate(shards_items):
                by_k: Dict[int, List[Dict[str, Any]]] = {}
                for x in sh_items:
                    by_k.setdefault(len(x["cand_ids"]), []).append(x)
                batches: List[Tuple[List[Dict[str, Any]], Any, Any, Any, Dict[str, Any]]] = []
                step_bs = max(1, precompute_batch_size)
                for _k in sorted(by_k):
                    k_sorted = sorted(by_k[_k], key=lambda x: x["seq_len"])
                    for start in range(0, len(k_sorted), step_bs):
                        b_items = k_sorted[start : start + step_bs]
                        inp, lp, cids, _ = _collate_sequences(b_items)
                        st = model.embed_prefix_inputs(inp)
                        batches.append((b_items, lp, cids, inp, st))

                if offload_active:
                    model.active_blocks.to("cpu")
                    torch.cuda.empty_cache()

                # Layer-outer streaming across frozen blocks 0..split_layer-1 (< 300 MiB VRAM)
                for l_idx in range(model.split_layer):
                    blk = model.frozen_blocks[l_idx]
                    orig_dev = prev_devices[l_idx]
                    if orig_dev != stream_dev:
                        blk.to(stream_dev)
                    for _b_items, _lp, _cids, _inp, st in batches:
                        model.run_frozen_layer_step(l_idx, st, stream_dev)
                    if orig_dev != stream_dev:
                        blk.to(orig_dev)
                if stream_dev.type == "cuda":
                    torch.cuda.empty_cache()

                if offload_active:
                    torch.cuda.empty_cache()
                    model.active_blocks.to(stream_dev)

                sh_entries: Dict[int, Dict[str, Any]] = {}
                for b_items, lp, cids, _inp, st in batches:
                    fin_st = model.finalize_prefix_state(st)
                    n_b = len(b_items)
                    for t_start in range(0, n_b, eff_tail_bs):
                        t_end = min(n_b, t_start + eff_tail_bs)
                        sub_st = _slice_prefix_state(fin_st, t_start, t_end)
                        sub_logits = model.forward_trainable_tail(
                            sub_st, lp[t_start:t_end], cids[t_start:t_end]
                        )
                        _unpad_and_store_batch(
                            batch_items=b_items[t_start:t_end],
                            prefix_state=sub_st,
                            base_logits=sub_logits,
                            out_entries=sh_entries,
                        )
                        del sub_st, sub_logits
                    del fin_st
                del batches

                if prefix_cache_mode == "cached_nvme":
                    assert cache_root is not None
                    sh_name = f"shard_{sh_idx:05d}.pt"
                    sh_path = cache_root / sh_name
                    torch.save(sh_entries, sh_path)
                    sh_sha = _sha256_file(sh_path)
                    shard_records.append(
                        {
                            "file": sh_name,
                            "sha256": sh_sha,
                            "itemCount": len(sh_entries),
                            "itemIndices": sorted(sh_entries.keys()),
                        }
                    )
                    for k_idx in sh_entries:
                        item_to_shard[str(k_idx)] = sh_name
                else:
                    memory_entries.update(sh_entries)
        finally:
            if offload_active:
                model.active_blocks.to(stream_dev)
                torch.cuda.empty_cache()

    if was_training:
        model.train()

    if prefix_cache_mode == "cached_nvme":
        assert cache_root is not None
        manifest = {
            "schemaVersion": 1,
            "cacheKey": cache_key,
            "totalItems": len(prepared),
            "splitLayer": model.split_layer,
            "promptTemplate": prompt_template,
            "maxSeqLen": max_seq_len,
            "shards": shard_records,
            "itemToShard": item_to_shard,
        }
        manifest_path = cache_root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        m_sha = _sha256_file(manifest_path)
        (cache_root / "manifest.sha256").write_text(f"{m_sha}  manifest.json\n", encoding="utf-8")
        return {
            "mode": "cached_nvme",
            "cacheHit": False,
            "cacheKey": cache_key,
            "cacheDir": cache_root,
            "manifest": manifest,
        }

    return {
        "mode": "memory",
        "cacheHit": False,
        "cacheKey": cache_key,
        "entries": memory_entries,
    }


def _partition_items_by_cache_shard(
    items: Sequence[Dict[str, Any]],
    cache_bundle: Mapping[str, Any],
) -> List[Tuple[Optional[str], List[Dict[str, Any]]]]:
    if cache_bundle["mode"] != "cached_nvme":
        return [(None, list(items))]
    item_to_shard = cache_bundle["manifest"]["itemToShard"]
    by_shard: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        sh = item_to_shard[str(it["item_idx"])]
        by_shard.setdefault(sh, []).append(it)
    return sorted(by_shard.items(), key=lambda kv: kv[0])


def _load_shard_entries(cache_bundle: Mapping[str, Any], shard_name: Optional[str]) -> Dict[int, Dict[str, Any]]:
    import torch

    if cache_bundle["mode"] != "cached_nvme":
        return cache_bundle["entries"]
    assert shard_name is not None
    sh_path = Path(cache_bundle["cacheDir"]) / shard_name
    return torch.load(sh_path, map_location="cpu", weights_only=True)


def _evaluate_validation(
    model: Any,
    val_items: List[Dict[str, Any]],
    batch_size: int,
    lambda_brier: float,
    lambda_rps: float,
    lambda_coh: float,
    lambda_perm: float,
    *,
    cache_bundle: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if not val_items:
        return {"valTotal": 0.0, "valAccuracy": 0.0}

    model.eval()
    nll_sum = 0.0
    brier_sum = 0.0
    rps_sum = 0.0
    rps_cnt = 0
    rps_sum_by_lang: Dict[str, float] = {"en": 0.0, "ar": 0.0}
    rps_cnt_by_lang: Dict[str, int] = {"en": 0, "ar": 0}
    coh_sum = 0.0
    coh_cnt = 0
    coh_sum_by_lang: Dict[str, float] = {"en": 0.0, "ar": 0.0}
    coh_cnt_by_lang: Dict[str, int] = {"en": 0, "ar": 0}
    perm_sum = 0.0
    perm_cnt = 0
    perm_tvd_sum = 0.0
    perm_tvd_cnt = 0
    perm_tvd_by_lang: Dict[str, float] = {"en": 0.0, "ar": 0.0}
    perm_tvd_cnt_by_lang: Dict[str, int] = {"en": 0, "ar": 0}
    correct = 0
    total_n = 0
    correct_by_lang: Dict[str, int] = {"en": 0, "ar": 0}
    total_by_lang: Dict[str, int] = {"en": 0, "ar": 0}
    ece_entries: List[Tuple[float, int, str]] = []
    slice_correct: Dict[str, int] = {}
    slice_total: Dict[str, int] = {}
    slice_lang_correct: Dict[str, int] = {}
    slice_lang_total: Dict[str, int] = {}

    shard_groups = (
        _partition_items_by_cache_shard(val_items, cache_bundle)
        if cache_bundle is not None
        else [(None, val_items)]
    )

    with torch.no_grad():
        for sh_name, sh_items in shard_groups:
            entry_map = _load_shard_entries(cache_bundle, sh_name) if cache_bundle is not None else None
            val_batches = _build_training_batches(sh_items, batch_size=max(1, batch_size), seed=1)
            for batch in val_batches:
                kind = batch["kind"]
                if kind == "noul_pair":
                    prs = batch["items"]
                    flat = [p[0] for p in prs] + [p[1] for p in prs]
                    if entry_map is not None:
                        p_st, lp, cids, tgts, _ = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                        logits = model.forward_trainable_tail(p_st, lp, cids)
                    else:
                        inp, lp, cids, tgts = _collate_sequences(flat)
                        logits = model.forward_candidate_logits(inp, lp, cids)
                    p = len(prs)
                    logits_a, logits_b = logits[:p], logits[p:]
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = torch.exp(log_p)
                    tgts_dev = tgts.to(logits.device)
                    y_oh = F.one_hot(tgts_dev, num_classes=logits.shape[-1]).to(probs.dtype)
                    nll_sum += float(F.nll_loss(log_p, tgts_dev, reduction="sum").item())
                    brier_sum += float(torch.sum((probs - y_oh) ** 2).item())
                    pa_yes = F.softmax(logits_a, dim=-1)[:, 0]
                    pb_yes = F.softmax(logits_b, dim=-1)[:, 0]
                    coh_errs = torch.abs(pa_yes + pb_yes - 1.0)
                    coh_sum += float(torch.sum(coh_errs).item())
                    coh_cnt += p
                    for idx_p, pr in enumerate(prs):
                        lg_p = str(pr[0].get("language", "en"))
                        coh_sum_by_lang[lg_p] = coh_sum_by_lang.get(lg_p, 0.0) + float(coh_errs[idx_p].item())
                        coh_cnt_by_lang[lg_p] = coh_cnt_by_lang.get(lg_p, 0) + 1
                elif kind == "perm_pair":
                    prs = batch["items"]
                    flat = [p[0] for p in prs] + [p[1] for p in prs]
                    if entry_map is not None:
                        p_st, lp, cids, tgts, _ = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                        logits = model.forward_trainable_tail(p_st, lp, cids)
                    else:
                        inp, lp, cids, tgts = _collate_sequences(flat)
                        logits = model.forward_candidate_logits(inp, lp, cids)
                    p = len(prs)
                    logits_o, logits_p = logits[:p], logits[p:]
                    inv_idx = torch.tensor([pr[1]["inv_perm_indices"] for pr in prs], dtype=torch.long, device=logits.device)
                    p_o = F.softmax(logits_o, dim=-1).clamp(min=1e-7)
                    al_log_p = torch.gather(F.log_softmax(logits_p, dim=-1), dim=-1, index=inv_idx)
                    perm_sum += float(torch.sum(p_o * (torch.log(p_o) - al_log_p)).item())
                    perm_cnt += p
                    al_p = torch.gather(F.softmax(logits_p, dim=-1), dim=-1, index=inv_idx)
                    tvds = 0.5 * torch.sum(torch.abs(F.softmax(logits_o, dim=-1) - al_p), dim=-1)
                    perm_tvd_sum += float(torch.sum(tvds).item())
                    perm_tvd_cnt += p
                    for idx_p, pr in enumerate(prs):
                        lg_p = str(pr[0].get("language", "en"))
                        perm_tvd_by_lang[lg_p] = perm_tvd_by_lang.get(lg_p, 0.0) + float(tvds[idx_p].item())
                        perm_tvd_cnt_by_lang[lg_p] = perm_tvd_cnt_by_lang.get(lg_p, 0) + 1
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = torch.exp(log_p)
                    tgts_dev = tgts.to(logits.device)
                    y_oh = F.one_hot(tgts_dev, num_classes=logits.shape[-1]).to(probs.dtype)
                    nll_sum += float(F.nll_loss(log_p, tgts_dev, reduction="sum").item())
                    brier_sum += float(torch.sum((probs - y_oh) ** 2).item())
                else:
                    flat = batch["items"]
                    if entry_map is not None:
                        p_st, lp, cids, tgts, _ = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                        logits = model.forward_trainable_tail(p_st, lp, cids)
                    else:
                        inp, lp, cids, tgts = _collate_sequences(flat)
                        logits = model.forward_candidate_logits(inp, lp, cids)
                    log_p = F.log_softmax(logits, dim=-1)
                    probs = torch.exp(log_p)
                    tgts_dev = tgts.to(logits.device)
                    y_oh = F.one_hot(tgts_dev, num_classes=logits.shape[-1]).to(probs.dtype)
                    nll_sum += float(F.nll_loss(log_p, tgts_dev, reduction="sum").item())
                    brier_sum += float(torch.sum((probs - y_oh) ** 2).item())
                    if batch["is_ordinal"]:
                        cdf_p = torch.cumsum(probs, dim=-1)[:, :-1]
                        cdf_y = torch.cumsum(y_oh, dim=-1)[:, :-1]
                        per_item_rps = torch.mean((cdf_p - cdf_y) ** 2, dim=-1)
                        rps_sum += float(per_item_rps.sum().item())
                        rps_cnt += len(flat)
                        for idx_f, it_f in enumerate(flat):
                            lg_f = str(it_f.get("language", "en"))
                            rps_sum_by_lang[lg_f] = rps_sum_by_lang.get(lg_f, 0.0) + float(per_item_rps[idx_f].item())
                            rps_cnt_by_lang[lg_f] = rps_cnt_by_lang.get(lg_f, 0) + 1

                max_probs, pred_indices = torch.max(probs, dim=-1)
                preds = pred_indices.cpu().tolist()
                confs = max_probs.cpu().tolist()
                for it, pr, cf in zip(flat, preds, confs):
                    ok = int(pr == it["target_index"])
                    lang = str(it.get("language", "en"))
                    correct += ok
                    total_n += 1
                    correct_by_lang[lang] = correct_by_lang.get(lang, 0) + ok
                    total_by_lang[lang] = total_by_lang.get(lang, 0) + 1
                    ece_entries.append((float(cf), ok, lang))
                    sl = it["slice"]
                    slice_correct[sl] = slice_correct.get(sl, 0) + ok
                    slice_total[sl] = slice_total.get(sl, 0) + 1
                    sl_lg = f"{sl}:{lang}"
                    slice_lang_correct[sl_lg] = slice_lang_correct.get(sl_lg, 0) + ok
                    slice_lang_total[sl_lg] = slice_lang_total.get(sl_lg, 0) + 1

    def _compute_top1_ece(entries: Sequence[Tuple[float, int]], num_bins: int = 15) -> float:
        n = len(entries)
        if n == 0:
            return 0.0
        bins: List[List[Tuple[float, int]]] = [[] for _ in range(num_bins)]
        for conf, ok in entries:
            clamped = max(0.0, min(1.0, conf))
            b = min(num_bins - 1, max(0, int(clamped * num_bins)))
            bins[b].append((clamped, ok))
        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_c = sum(c for c, _ in bucket) / len(bucket)
            avg_a = sum(a for _, a in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_a - avg_c)
        return ece

    val_ece = _compute_top1_ece([(c, ok) for c, ok, _ in ece_entries])
    val_ece_en = _compute_top1_ece([(c, ok) for c, ok, lg in ece_entries if lg == "en"])
    val_ece_ar = _compute_top1_ece([(c, ok) for c, ok, lg in ece_entries if lg == "ar"])

    mean_nll = nll_sum / max(1, total_n)
    mean_brier = brier_sum / max(1, total_n)
    mean_rps = rps_sum / max(1, rps_cnt)
    mean_coh_l1 = coh_sum / max(1, coh_cnt)
    mean_perm_kl = perm_sum / max(1, perm_cnt)
    mean_perm_tvd = perm_tvd_sum / max(1, perm_tvd_cnt)
    composite_val = mean_nll + lambda_brier * mean_brier + lambda_rps * mean_rps + lambda_coh * (mean_coh_l1 ** 2 + 0.5 * mean_coh_l1) + lambda_perm * mean_perm_kl
    return {
        "valSamples": total_n,
        "valCompositeLoss": round(composite_val, 5),
        "valNll": round(mean_nll, 5),
        "valBrier": round(mean_brier, 5),
        "valRps": round(mean_rps, 5),
        "valRpsEn": round(rps_sum_by_lang.get("en", 0.0) / max(1, rps_cnt_by_lang.get("en", 0)), 5),
        "valRpsAr": round(rps_sum_by_lang.get("ar", 0.0) / max(1, rps_cnt_by_lang.get("ar", 0)), 5),
        "valCoherenceL1": round(mean_coh_l1, 5),
        "valCoherenceL1En": round(coh_sum_by_lang.get("en", 0.0) / max(1, coh_cnt_by_lang.get("en", 0)), 5),
        "valCoherenceL1Ar": round(coh_sum_by_lang.get("ar", 0.0) / max(1, coh_cnt_by_lang.get("ar", 0)), 5),
        "valPermutationKl": round(mean_perm_kl, 5),
        "valPermutationTvd": round(mean_perm_tvd, 5),
        "valPermutationTvdEn": round(perm_tvd_by_lang.get("en", 0.0) / max(1, perm_tvd_cnt_by_lang.get("en", 0)), 5),
        "valPermutationTvdAr": round(perm_tvd_by_lang.get("ar", 0.0) / max(1, perm_tvd_cnt_by_lang.get("ar", 0)), 5),
        "valAccuracy": round(correct / max(1, total_n), 5),
        "valAccuracyEn": round(correct_by_lang.get("en", 0) / max(1, total_by_lang.get("en", 0)), 5),
        "valAccuracyAr": round(correct_by_lang.get("ar", 0) / max(1, total_by_lang.get("ar", 0)), 5),
        "valEce": round(val_ece, 5),
        "valEceEn": round(val_ece_en, 5),
        "valEceAr": round(val_ece_ar, 5),
        "valAccuracyBySlice": {
            sl: round(slice_correct[sl] / max(1, slice_total[sl]), 5) for sl in sorted(slice_total)
        },
        "valAccuracyBySliceLang": {
            k: round(slice_lang_correct[k] / max(1, slice_lang_total[k]), 5) for k in sorted(slice_lang_total)
        },
    }


def _estimate_ewc_base_jacobian(
    model: Any,
    train_items: List[Dict[str, Any]],
    ewc_samples: int,
    seed: int,
    *,
    cache_bundle: Optional[Mapping[str, Any]] = None,
) -> List[Tuple[Any, Any, Any]]:
    """
    Factored base-representation Fisher sensitivity over active LoRA linear modules:
      F_A[r, in]  = mean_batch((dL/dy)^2) * mean_batch(x^2)[in]
      F_B[out, r] = mean_batch((dL/dy)^2)[out] * mean_batch(x^2)
    Yields strictly non-zero Fisher curvature on BOTH lora_a and lora_b even when lora_b == 0.
    """
    import torch
    import torch.nn.functional as F
    from gguf_models_torch import LoRALinear  # noqa: E402

    if ewc_samples <= 0 or not train_items:
        return []

    lora_modules: List[LoRALinear] = []
    for blk in model.active_blocks:
        for mod in blk.modules():
            if isinstance(mod, LoRALinear) and mod.rank > 0 and mod.lora_a is not None and mod.lora_b is not None:
                lora_modules.append(mod)

    if not lora_modules:
        return []

    rng = random.Random(seed + 17)
    pool = [it for it in train_items if _resolve_pair_unit_key(it, it["item_idx"]).startswith("solo::")] or list(train_items)
    rng.shuffle(pool)
    subset = pool[: min(ewc_samples, len(pool))]

    x_sq_acc: Dict[int, Any] = {id(m): torch.zeros(m.in_features, dtype=torch.float32, device=model.gpu_device) for m in lora_modules}
    gy_sq_acc: Dict[int, Any] = {id(m): torch.zeros(m.out_features, dtype=torch.float32, device=model.gpu_device) for m in lora_modules}

    handles: List[Any] = []
    for mod in lora_modules:
        mid = id(mod)

        def _make_fwd_hook(m_id: int) -> Any:
            def _fwd_hook(_module: Any, inputs: Tuple[Any, ...], output: Any) -> None:
                if inputs and isinstance(inputs[0], torch.Tensor):
                    xf = inputs[0].detach().float()
                    x_sq_acc[m_id].add_(xf.pow(2).reshape(-1, xf.shape[-1]).mean(dim=0))
                if isinstance(output, torch.Tensor) and output.requires_grad:
                    def _on_grad(grad_out: torch.Tensor) -> None:
                        gf = grad_out.detach().float()
                        gy_sq_acc[m_id].add_(gf.pow(2).reshape(-1, gf.shape[-1]).mean(dim=0))

                    output.register_hook(_on_grad)

            return _fwd_hook

        handles.append(mod.register_forward_hook(_make_fwd_hook(mid)))

    prev_ckpt = model.gradient_checkpointing
    model.gradient_checkpointing = False
    model.train()
    seen = 0
    try:
        shard_groups = (
            _partition_items_by_cache_shard(subset, cache_bundle)
            if cache_bundle is not None
            else [(None, subset)]
        )
        for sh_name, sh_items in shard_groups:
            entry_map = _load_shard_entries(cache_bundle, sh_name) if cache_bundle is not None else None
            for it in sh_items:
                model.zero_grad(set_to_none=True)
                if entry_map is not None:
                    p_st, lp, cids, tgts, _ = _collate_cached_prefix_batch([it], entry_map, model.compute_dtype)
                    logits = model.forward_trainable_tail(p_st, lp, cids)
                else:
                    inp, lp, cids, tgts = _collate_sequences([it])
                    logits = model.forward_candidate_logits(inp, lp, cids)
                loss = F.cross_entropy(logits, tgts.to(logits.device))
                loss.backward()
                seen += 1
    finally:
        for h in handles:
            h.remove()
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing = prev_ckpt

    triples: List[Tuple[Any, Any, Any]] = []
    if seen <= 0:
        return triples

    for mod in lora_modules:
        assert mod.lora_a is not None and mod.lora_b is not None
        mid = id(mod)
        x_mean = (x_sq_acc[mid] / float(seen)).clamp(min=1e-8)
        gy_mean = (gy_sq_acc[mid] / float(seen)).clamp(min=1e-8)
        fisher_a = (x_mean.unsqueeze(0).expand(mod.rank, -1) * gy_mean.mean()).clamp(min=1e-8, max=100.0)
        fisher_b = (gy_mean.unsqueeze(1).expand(-1, mod.rank) * x_mean.mean()).clamp(min=1e-8, max=100.0)
        triples.append((mod.lora_a, mod.lora_a.detach().clone(), fisher_a))
        triples.append((mod.lora_b, mod.lora_b.detach().clone(), fisher_b))
    return triples


def run_training_cli(args: argparse.Namespace) -> int:
    try:
        import torch
    except ModuleNotFoundError as exc:
        print(
            f"PyTorch is not installed in this environment ({exc}). "
            "Use --dry-run-budget for pure-stdlib VRAM/RAM planning or install PyTorch in a training venv.",
            file=sys.stderr,
        )
        return 2

    if args.train is None or not args.train.exists():
        print("Training requires an existing --train JSONL corpus path.", file=sys.stderr)
        return 1
    if args.base_model is None or not args.base_model.exists():
        print("Training requires an existing local non-PRC GGUF --base-model path.", file=sys.stderr)
        return 1
    if args.out is None:
        print("Training requires --out <adapter.gguf> path.", file=sys.stderr)
        return 1

    budget = estimate_training_budget(
        model_size=args.model_size,
        quant=args.quant,
        lora_rank=args.lora_rank,
        top_k=args.top_k,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        vram_budget_mib=args.vram_budget_mib,
        host_ram_budget_mib=args.host_ram_budget_mib,
        cpu_frozen_prefix=args.cpu_frozen_prefix,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    if not budget["feasible"]:
        print(
            f"Budget check FAILED for {budget['modelName']} (est VRAM {budget['estimatedPeakVramMib']} MiB > "
            f"budget {args.vram_budget_mib} MiB).",
            file=sys.stderr,
        )
        return 1

    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    from gguf_models_torch import load_gguf_model  # noqa: E402

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.reset_peak_memory_stats()

    all_raw_records: List[Dict[str, Any]] = []
    with args.train.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                all_raw_records.append(json.loads(s))

    if args.max_samples is not None and len(all_raw_records) > args.max_samples:
        unit_groups: Dict[str, List[Dict[str, Any]]] = {}
        for rec in all_raw_records:
            u_key = _resolve_pair_unit_key(rec, rec["id"])
            unit_groups.setdefault(u_key, []).append(rec)
        unit_keys = list(unit_groups.keys())
        random.Random(args.seed).shuffle(unit_keys)
        raw_records = []
        for uk in unit_keys:
            grp = unit_groups[uk]
            if len(raw_records) + len(grp) <= args.max_samples or len(raw_records) < 4:
                raw_records.extend(grp)
            if len(raw_records) >= args.max_samples:
                break
    else:
        raw_records = all_raw_records

    if len(raw_records) < 4:
        print("Training corpus must contain at least 4 valid records.", file=sys.stderr)
        return 1

    corpus_sha256 = _sha256_file(args.train)
    chosen_top_k = int(budget["topK"])
    if args.frozen_prefix_mode == "auto":
        prefix_mode = "cpu" if args.cpu_frozen_prefix or not torch.cuda.is_available() else "gpu"
    else:
        prefix_mode = args.frozen_prefix_mode

    lora_targets = tuple(t.strip() for t in args.lora_targets.split(",") if t.strip())
    t_load_start = time.monotonic()
    model = load_gguf_model(
        args.base_model,
        top_k=chosen_top_k,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_targets=lora_targets,
        frozen_prefix_mode=prefix_mode,
        rope_style=None if args.rope_style == "auto" else args.rope_style,
        gradient_checkpointing=args.gradient_checkpointing,
    )
    load_secs = round(time.monotonic() - t_load_start, 2)

    prepared = _tokenize_and_prepare_records(
        raw_records,
        model.tokenizer,
        max_seq_len=args.seq_len,
        prompt_template=args.prompt_template,
    )
    train_items, val_items = group_split_train_val(prepared, val_fraction=args.val_fraction, seed=args.seed)

    # Effective dataset digest covers any max_samples subsetting cleanly
    subset_digest = hashlib.sha256(
        json.dumps([it["id"] for it in prepared], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    eff_dataset_sha = corpus_sha256 if len(prepared) == len(all_raw_records) else hashlib.sha256(
        f"{corpus_sha256}:{subset_digest}".encode("utf-8")
    ).hexdigest()

    t_cache_start = time.monotonic()
    cache_bundle = precompute_prefix_cache(
        model=model,
        prepared=prepared,
        dataset_sha256=eff_dataset_sha,
        prompt_template=args.prompt_template,
        max_seq_len=args.seq_len,
        prefix_cache_mode=args.prefix_cache_mode,
        prefix_cache_dir=args.prefix_cache_dir,
        precompute_batch_size=args.precompute_batch_size,
        shard_size=args.precompute_shard_size,
        tail_batch_size=args.batch_size,
    )
    cache_secs = round(time.monotonic() - t_cache_start, 2)

    ewc_triples: List[Tuple[Any, Any, Any]] = []
    if args.ewc_mode == "base_jacobian":
        ewc_triples = _estimate_ewc_base_jacobian(
            model, train_items, ewc_samples=args.ewc_samples, seed=args.seed, cache_bundle=cache_bundle
        )

    trainable_params = [p for p in model.get_lora_parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    train_shards = _partition_items_by_cache_shard(train_items, cache_bundle)
    train_batch_kind_counts: Dict[str, int] = {"noul_pair": 0, "perm_pair": 0, "contrast_pair": 0, "singleton": 0}
    total_train_batches = 0
    for _, sh_items in train_shards:
        sh_batches = _build_training_batches(sh_items, batch_size=args.batch_size, seed=args.seed)
        total_train_batches += len(sh_batches)
        for b in sh_batches:
            k_name = str(b["kind"])
            train_batch_kind_counts[k_name] = train_batch_kind_counts.get(k_name, 0) + 1
    steps_per_epoch = max(1, math.ceil(total_train_batches / max(1, args.grad_accum)))
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio)) if args.warmup_ratio > 0 else 0

    def lr_lambda(step_idx: int) -> float:
        if warmup_steps > 0 and step_idx < warmup_steps:
            return float(step_idx + 1) / float(warmup_steps)
        progress = float(step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    baseline_val = _evaluate_validation(
        model,
        val_items,
        batch_size=args.batch_size,
        lambda_brier=args.lambda_brier,
        lambda_rps=args.lambda_rps,
        lambda_coh=args.lambda_coh,
        lambda_perm=args.lambda_perm,
        cache_bundle=cache_bundle,
    )

    best_val_score = (
        baseline_val["valCompositeLoss"]
        + 0.5 * max(baseline_val.get("valEceEn", 0.0), baseline_val.get("valEceAr", 0.0))
        + 0.5 * max(baseline_val.get("valPermutationTvdEn", 0.0), baseline_val.get("valPermutationTvdAr", 0.0))
    )
    best_state: Dict[str, Any] = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k
    }
    epoch_history: List[Dict[str, Any]] = []
    t_train_start = time.monotonic()

    global_opt_step = 0
    for epoch in range(1, args.epochs + 1):
        t_ep = time.monotonic()
        model.train()
        ep_rng = random.Random(args.seed + epoch * 101)
        ep_shards = list(train_shards)
        ep_rng.shuffle(ep_shards)

        running_loss = 0.0
        running_nll = 0.0
        running_rps = 0.0
        running_coh = 0.0
        running_perm = 0.0
        running_ewc = 0.0
        batches_seen = 0
        optimizer.zero_grad(set_to_none=True)

        # Count total batches across shards so final grad_accum tail always steps
        shard_batches: List[Tuple[Optional[str], List[Dict[str, Any]]]] = []
        ep_total_batches = 0
        for sh_name, sh_items in ep_shards:
            b_list = _build_training_batches(sh_items, batch_size=args.batch_size, seed=args.seed + epoch * 101)
            shard_batches.append((sh_name, b_list))
            ep_total_batches += len(b_list)

        for sh_name, b_list in shard_batches:
            entry_map = _load_shard_entries(cache_bundle, sh_name)
            for batch in b_list:
                kind = batch["kind"]
                if kind == "noul_pair":
                    prs = batch["items"]
                    flat = [p[0] for p in prs] + [p[1] for p in prs]
                    p_st, lp, cids, tgts, base_l = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                    logits = model.forward_trainable_tail(p_st, lp, cids)
                    p = len(prs)
                    tgts_dev = tgts.to(logits.device)
                    loss, metrics = compute_rlcd_composite_loss(
                        logits,
                        tgts_dev,
                        complement_pairs=(logits[:p], logits[p:]),
                        complement_targets=(tgts_dev[:p], tgts_dev[p:]),
                        lora_delta_params=ewc_triples,
                        base_logits=base_l,
                        ewc_mode=args.ewc_mode,
                        label_smoothing=args.label_smoothing,
                        lambda_brier=args.lambda_brier,
                        lambda_rps=args.lambda_rps,
                        lambda_coh=args.lambda_coh,
                        coh_logit_sym_weight=args.coh_logit_sym_weight,
                        lambda_perm=args.lambda_perm,
                        perm_temp=args.perm_temp,
                        lambda_perm_logit=args.lambda_perm_logit,
                        lambda_ewc=args.lambda_ewc,
                        lambda_logit_l2=args.lambda_logit_l2,
                    )
                elif kind == "perm_pair":
                    prs = batch["items"]
                    flat = [p[0] for p in prs] + [p[1] for p in prs]
                    p_st, lp, cids, tgts, base_l = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                    logits = model.forward_trainable_tail(p_st, lp, cids)
                    p = len(prs)
                    inv_idx = torch.tensor([pr[1]["inv_perm_indices"] for pr in prs], dtype=torch.long, device=logits.device)
                    loss, metrics = compute_rlcd_composite_loss(
                        logits,
                        tgts.to(logits.device),
                        permutation_pairs=(logits[:p], logits[p:], inv_idx),
                        lora_delta_params=ewc_triples,
                        base_logits=base_l,
                        ewc_mode=args.ewc_mode,
                        label_smoothing=args.label_smoothing,
                        lambda_brier=args.lambda_brier,
                        lambda_rps=args.lambda_rps,
                        lambda_coh=args.lambda_coh,
                        coh_logit_sym_weight=args.coh_logit_sym_weight,
                        lambda_perm=args.lambda_perm,
                        perm_temp=args.perm_temp,
                        lambda_perm_logit=args.lambda_perm_logit,
                        lambda_ewc=args.lambda_ewc,
                        lambda_logit_l2=args.lambda_logit_l2,
                    )
                else:
                    flat = batch["items"]
                    p_st, lp, cids, tgts, base_l = _collate_cached_prefix_batch(flat, entry_map, model.compute_dtype)
                    logits = model.forward_trainable_tail(p_st, lp, cids)
                    ord_mask = (
                        torch.ones((len(flat),), dtype=torch.bool, device=logits.device)
                        if batch["is_ordinal"]
                        else None
                    )
                    loss, metrics = compute_rlcd_composite_loss(
                        logits,
                        tgts.to(logits.device),
                        is_ordinal_mask=ord_mask,
                        lora_delta_params=ewc_triples,
                        base_logits=base_l,
                        ewc_mode=args.ewc_mode,
                        label_smoothing=args.label_smoothing,
                        lambda_brier=args.lambda_brier,
                        lambda_rps=args.lambda_rps,
                        lambda_coh=args.lambda_coh,
                        coh_logit_sym_weight=args.coh_logit_sym_weight,
                        lambda_perm=args.lambda_perm,
                        lambda_ewc=args.lambda_ewc,
                        lambda_logit_l2=args.lambda_logit_l2,
                    )

                scaled_loss = loss / float(max(1, args.grad_accum))
                scaled_loss.backward()

                running_loss += metrics["total"]
                running_nll += metrics["nll"]
                running_rps += metrics["rps"]
                running_coh += metrics["coherence"]
                running_perm += metrics["permutation_kl"]
                running_ewc += metrics["ewc"]
                batches_seen += 1

                is_last_batch = (batches_seen == ep_total_batches)
                if (batches_seen % max(1, args.grad_accum) == 0) or is_last_batch:
                    if args.max_grad_norm > 0 and trainable_params:
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_opt_step += 1

                if torch.cuda.is_available() and (batches_seen <= 3 or batches_seen % 50 == 0):
                    res_mib = torch.cuda.max_memory_reserved() / (1024.0 * 1024.0)
                    if res_mib > args.vram_budget_mib:
                        raise RuntimeError(
                            f"Peak reserved VRAM {res_mib:.1f} MiB exceeded ceiling {args.vram_budget_mib:.1f} MiB"
                        )

        val_metrics = _evaluate_validation(
            model,
            val_items,
            batch_size=args.batch_size,
            lambda_brier=args.lambda_brier,
            lambda_rps=args.lambda_rps,
            lambda_coh=args.lambda_coh,
            lambda_perm=args.lambda_perm,
            cache_bundle=cache_bundle,
        )
        val_selection_score = round(
            val_metrics["valCompositeLoss"]
            + 0.5 * max(val_metrics.get("valEceEn", 0.0), val_metrics.get("valEceAr", 0.0))
            + 0.5 * max(val_metrics.get("valPermutationTvdEn", 0.0), val_metrics.get("valPermutationTvdAr", 0.0)),
            5,
        )
        improved = val_selection_score <= best_val_score
        if improved:
            best_val_score = val_selection_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k}

        nb = float(max(1, batches_seen))
        ep_entry = {
            "epoch": epoch,
            "batches": batches_seen,
            "optimizerSteps": global_opt_step,
            "elapsedSec": round(time.monotonic() - t_ep, 2),
            "trainMeanTotal": round(running_loss / nb, 5),
            "trainMeanNll": round(running_nll / nb, 5),
            "trainMeanRps": round(running_rps / nb, 5),
            "trainMeanCoherence": round(running_coh / nb, 5),
            "trainMeanPermKl": round(running_perm / nb, 5),
            "trainMeanEwc": round(running_ewc / nb, 5),
            "valSelectionScore": val_selection_score,
            "selectedBestCheckpoint": improved,
            **val_metrics,
        }
        epoch_history.append(ep_entry)
        print(
            f"[epoch {epoch}/{args.epochs}] train_loss={ep_entry['trainMeanTotal']:.4f} "
            f"val_loss={val_metrics['valCompositeLoss']:.4f} val_sel={val_selection_score:.4f} "
            f"val_acc={val_metrics['valAccuracy']:.4f} "
            f"val_ece(en/ar)={val_metrics['valEceEn']:.4f}/{val_metrics['valEceAr']:.4f} "
            f"val_coh(en/ar)={val_metrics['valCoherenceL1En']:.4f}/{val_metrics['valCoherenceL1Ar']:.4f} "
            f"val_perm(en/ar)={val_metrics['valPermutationTvdEn']:.4f}/{val_metrics['valPermutationTvdAr']:.4f} "
            f"time={ep_entry['elapsedSec']:.1f}s",
            file=sys.stderr,
        )

    if best_state:
        model.load_state_dict(best_state, strict=False)

    export_summary = model.export_lora_gguf(
        args.out,
        corpus_sha256=corpus_sha256,
        model_label=f"{budget['modelName']} RLCD LoRA (r={args.lora_rank}, topK={chosen_top_k})",
        base_model_organization=args.base_model_organization or budget["baseModelOrganization"],
    )
    Path(f"{args.out}.sha256").write_text(f"{export_summary['sha256']}  {args.out.name}\n", encoding="utf-8")

    peak_vram_alloc_mib = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    )
    peak_vram_res_mib = (
        round(torch.cuda.max_memory_reserved() / (1024.0 * 1024.0), 2) if torch.cuda.is_available() else 0.0
    )
    peak_rss_mib = _read_vmhwm_mib()

    if torch.cuda.is_available() and peak_vram_res_mib > args.vram_budget_mib:
        print(
            f"FAILED VRAM CEILING: peak reserved {peak_vram_res_mib} MiB > {args.vram_budget_mib} MiB",
            file=sys.stderr,
        )
        return 1

    receipt = {
        "schemaVersion": 1,
        "status": "TRAINED_GGUF_LORA",
        "modelSize": args.model_size,
        "modelName": budget["modelName"],
        "architecture": model.cfg.architecture,
        "license": "Apache-2.0",
        "baseModelFileName": args.base_model.name,
        "baseModelSha256": model.base_model_sha256,
        "trainCorpusFileName": args.train.name,
        "corpusSha256": corpus_sha256,
        "adapterFileName": args.out.name,
        "adapterSha256": export_summary["sha256"],
        "adapterBytes": export_summary["byteLength"],
        "adapterTensorCount": export_summary["tensorCount"],
        "config": {
            "topK": chosen_top_k,
            "frozenBlocks": model.split_layer,
            "frozenPrefixMode": prefix_mode,
            "prefixCacheMode": args.prefix_cache_mode,
            "prefixCacheKey": cache_bundle["cacheKey"],
            "prefixCacheHit": cache_bundle["cacheHit"],
            "promptTemplate": args.prompt_template,
            "ewcMode": args.ewc_mode,
            "loraRank": args.lora_rank,
            "loraAlpha": args.lora_alpha,
            "loraDropout": args.lora_dropout,
            "labelSmoothing": args.label_smoothing,
            "loraTargets": list(lora_targets),
            "trainableParams": trainable_count,
            "epochs": args.epochs,
            "batchSize": args.batch_size,
            "gradAccum": args.grad_accum,
            "lr": args.lr,
            "seqLen": args.seq_len,
            "ropeStyle": model.rope_style,
            "seed": args.seed,
            "lambdas": {
                "brier": args.lambda_brier,
                "rps": args.lambda_rps,
                "coherence": args.lambda_coh,
                "cohLogitSymWeight": args.coh_logit_sym_weight,
                "permKl": args.lambda_perm,
                "permTemp": args.perm_temp,
                "lambdaPermLogit": args.lambda_perm_logit,
                "ewc": args.lambda_ewc,
                "logitL2": args.lambda_logit_l2,
            },
            "trainRecords": len(train_items),
            "valRecords": len(val_items),
            "trainGroups": len({it["split_group"] for it in train_items}),
            "valGroups": len({it["split_group"] for it in val_items}),
            "trainBatchKindCounts": train_batch_kind_counts,
        },
        "budget": budget,
        "physics": {
            "loadSeconds": load_secs,
            "prefixCacheSeconds": cache_secs,
            "trainSeconds": round(time.monotonic() - t_train_start, 2),
            "peakVramAllocatedMib": peak_vram_alloc_mib,
            "peakVramReservedMib": peak_vram_res_mib,
            "peakHostRssMib": peak_rss_mib,
            "withinVramCeiling": peak_vram_res_mib <= args.vram_budget_mib,
            "withinHostRamCeiling": peak_rss_mib <= args.host_ram_budget_mib,
        },
        "baselineVal": baseline_val,
        "bestValCompositeLoss": best_val_score,
        "epochsHistory": epoch_history,
    }

    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        r_sha = _sha256_file(args.receipt)
        Path(f"{args.receipt}.sha256").write_text(f"{r_sha}  {args.receipt.name}\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="J-Decision RLCD + Coherence + Permutation KL + EWC LoRA Trainer"
    )
    parser.add_argument(
        "--model-size",
        choices=sorted(MODEL_SPECS.keys()),
        default="e4b",
        help="Target flagship (e4b) or non-PRC Apache-2.0 BYO model spec (0.9b, 12b, e4b, granite-3b)",
    )
    parser.add_argument(
        "--quant",
        choices=sorted(QUANT_BYTES_PER_PARAM.keys()),
        default="q4_k_m",
        help="Weight quantization format for footprint estimation",
    )
    parser.add_argument("--base-model-organization", type=str, default=None, help="Override base model org in exported LoRA GGUF")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument(
        "--lora-targets",
        type=str,
        default="attn_q,attn_k,attn_v,attn_output,ffn_gate,ffn_up,ffn_down",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override Top-K trainable blocks (default: auto max safe)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--vram-budget-mib", type=float, default=7702.0)
    parser.add_argument("--host-ram-budget-mib", type=float, default=61000.0)
    parser.add_argument(
        "--cpu-frozen-prefix",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep frozen blocks 0..L-K-1 CPU-resident (default: enabled)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable activation gradient checkpointing on Top-K GPU blocks",
    )
    parser.add_argument(
        "--frozen-prefix-mode",
        choices=["auto", "gpu", "stream_gpu", "cpu"],
        default="auto",
        help="Execution placement for frozen prefix blocks 0..L-K-1",
    )
    parser.add_argument(
        "--prefix-cache-mode",
        choices=["cached_nvme", "memory"],
        default="cached_nvme",
        help="Frozen-prefix activation cache mode (default: cached_nvme)",
    )
    parser.add_argument(
        "--prefix-cache-dir",
        type=Path,
        default=Path(".j-decision/prefix-cache"),
        help="Directory for SHA-256 verified frozen-prefix NVMe shards",
    )
    parser.add_argument(
        "--precompute-batch-size",
        type=int,
        default=32,
        help="Length-bucketed batch size during layer-outer prefix precompute",
    )
    parser.add_argument(
        "--precompute-shard-size",
        type=int,
        default=512,
        help="Items per NVMe prefix cache shard during layer-outer precompute",
    )
    parser.add_argument(
        "--prompt-template",
        choices=["raw", "chatml", "gemma_turn", "k2_horizon"],
        default="raw",
        help="Prompt template framing matching target model chat turns",
    )
    parser.add_argument(
        "--rope-style",
        choices=["auto", "neox", "norm"],
        default="auto",
        help="RoPE pairing convention (auto detects norm for granite, neox for k2-horizon/gemma4)",
    )
    parser.add_argument(
        "--ewc-mode",
        choices=["base_kl", "base_jacobian", "none"],
        default="base_kl",
        help="Anti-forgetting EWC regularization mode (default: base_kl)",
    )
    parser.add_argument("--max-samples", type=int, default=None, help="Optional cap on training corpus rows for spikes")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--ewc-samples", type=int, default=128)
    parser.add_argument("--lambda-brier", type=float, default=0.50)
    parser.add_argument("--lambda-rps", type=float, default=0.25)
    parser.add_argument("--lambda-coh", type=float, default=0.30)
    parser.add_argument("--coh-logit-sym-weight", type=float, default=0.0)
    parser.add_argument("--lambda-perm", type=float, default=0.20)
    parser.add_argument("--perm-temp", type=float, default=2.0)
    parser.add_argument("--lambda-perm-logit", type=float, default=0.40)
    parser.add_argument("--lambda-ewc", type=float, default=0.05)
    parser.add_argument("--lambda-logit-l2", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument(
        "--dry-run-budget",
        action="store_true",
        help="Compute exact CPU RAM and Top-K GPU VRAM budget without importing torch",
    )
    parser.add_argument("--train", type=Path, default=None, help="Training JSONL path")
    parser.add_argument("--base-model", type=Path, default=None, help="Local base model GGUF path")
    parser.add_argument("--out", type=Path, default=None, help="Output GGUF v3 LoRA adapter path")
    parser.add_argument("--receipt", type=Path, default=None, help="Optional training telemetry receipt JSON path")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run_budget:
        budget = estimate_training_budget(
            model_size=args.model_size,
            quant=args.quant,
            lora_rank=args.lora_rank,
            top_k=args.top_k,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            vram_budget_mib=args.vram_budget_mib,
            host_ram_budget_mib=args.host_ram_budget_mib,
            cpu_frozen_prefix=args.cpu_frozen_prefix,
            gradient_checkpointing=args.gradient_checkpointing,
        )
        print(json.dumps(budget, indent=2))
        return 0 if budget["feasible"] else 1

    return run_training_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
