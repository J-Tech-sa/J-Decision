#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Unified Multi-Architecture Apache-2.0 PyTorch Runtime for Local GGUFs.

Supported non-PRC Apache-2.0 architectures:
  - `k2-horizon` (`IFM/Jais-3`: 0.9B, 3.7B, 7B, 32B)
  - `gemma4`     (`google/gemma-4-E4B-it`, `google/gemma-4-12b-it`)
  - `granite`    (`ibm-granite/granite-4.0-micro` dense GQA)

Capabilities:
  - Dynamic `tensor.tensor_type` dequantization via `gguf.GGML_QUANT_SIZES` +
    `gguf.quants.dequantize(...)` (`Q6_K`, `Q4_0`, `Q4_K`, `IQ4_NL`, `Q8_0`, `F16`, `BF16`, `F32`).
  - Memmap-backed `LazyGGUFEmbeddingTable` that only dequantizes requested token IDs.
  - Exact `llama-vocab.cpp` tokenizer parity (`K2HorizonGGUFTokenizer`, `Gemma4GGUFTokenizer`,
    `GraniteGGUFTokenizer` with `dbrx` pre-tokenizer).
  - Exact `llama.cpp` block math (`gemma4.cpp` SWA/Full + shared KV + PLE + logit softcap,
    `granite.cpp` muP scaling + `LLAMA_ROPE_TYPE_NORM`, `k2-horizon` GroupedRMSNorm + YaRN).
  - Unified `load_gguf_model`, `forward_frozen_prefix`, and `forward_trainable_tail`
    APIs supporting layer-outer NVMe prefix precomputation and Top-K LoRA training.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import hashlib
import heapq
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import gguf
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from gguf_lora_io import (  # noqa: E402
    APPROVED_LORA_PROJECTIONS,
    build_lora_metadata,
    read_gguf_lora_tensors,
    write_gguf_v3_lora,
)

K2_HORIZON_PRE_REGEX = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?\p{L}+|\p{N}+|"
    r" ?[^\s\p{L}\p{N}]+|[^\S\r\n]*[\r\n]|\s+(?!\S)|\s+"
)
GPT2_PRE_REGEX = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
DBRX_PRE_REGEX = (
    r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|"
    r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|\s+(?!\S)|\s+"
)

_GEMMA4_NL_SPLIT_RE = re.compile(r"[^\n]+|[\n]+")

_PRC_FORBIDDEN_ARCH_PREFIXES = (
    "qwen",
    "deepseek",
    "baichuan",
    "internlm",
    "chatglm",
    "minicpm",
    "aquila",
    "hunyuan",
    "ernie",
    "telechat",
    "skywork",
    "doubao",
    "moonshot",
    "kimi",
    "minimax",
    "abab",
    "paddle",
    "pangu",
)
_PRC_BOUNDED_ARCH_RE = re.compile(r"^(?:yi|glm|bge|step|seed)(?:$|[-_0-9.v])", re.IGNORECASE)
_PRC_LINEAGE_RE = re.compile(
    r"\b(?:alibaba|qwen|qwq|deepseek|k2[-_\s]?think|thudm|zhipu|moonshot|01[._-]?ai|baichuan|baai|bytedance|tencent|baidu|openbmb|shanghai[-_\s]?ai[-_\s]?lab)\b",
    re.IGNORECASE,
)


def _field_value(reader: gguf.GGUFReader, key: str, default: Any = None) -> Any:
    field = reader.fields.get(key)
    if field is None:
        return default
    return field.contents()


def sha256_file_fast(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_gguf_header(path: Path, max_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        h.update(fh.read(max_bytes))
    return h.hexdigest()


def assert_non_prc_gguf(reader: gguf.GGUFReader) -> None:
    arch = str(_field_value(reader, "general.architecture", "")).strip().lower()
    if any(arch.startswith(p) for p in _PRC_FORBIDDEN_ARCH_PREFIXES) or _PRC_BOUNDED_ARCH_RE.match(arch):
        raise ValueError(f"ERR_PROVENANCE_ORIGIN_DENIED: PRC architecture '{arch}' is forbidden.")
    meta_blob = " ".join(
        str(_field_value(reader, k, ""))
        for k in (
            "general.name",
            "general.author",
            "general.organization",
            "general.basename",
            "general.finetune",
            "general.base_model.0.name",
            "general.base_model.0.organization",
        )
    )
    if _PRC_LINEAGE_RE.search(meta_blob):
        raise ValueError("ERR_PROVENANCE_ORIGIN_DENIED: PRC model lineage metadata is forbidden.")


def dequantize_gguf_tensor(t_info: Any, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dynamically dequantize any GGUF tensor via `gguf.GGML_QUANT_SIZES[tensor_type]`."""
    tensor_type = t_info.tensor_type
    if tensor_type not in gguf.GGML_QUANT_SIZES:
        raise ValueError(f"Unsupported GGML quantization type: {tensor_type!r}")
    _block_size, _type_size = gguf.GGML_QUANT_SIZES[tensor_type]
    arr = gguf.quants.dequantize(t_info.data, tensor_type)
    return torch.from_numpy(np.array(arr, copy=True)).to(dtype=dtype)


class LazyGGUFEmbeddingTable(nn.Module):
    """
    Memmap-backed embedding / tied-output table that dequantizes strictly the
    unique token IDs requested in a batch using dynamic `tensor.tensor_type`.
    """

    def __init__(self, t_info: Any, *, name: str = "token_embd.weight") -> None:
        super().__init__()
        tensor_type = t_info.tensor_type
        if tensor_type not in gguf.GGML_QUANT_SIZES:
            raise ValueError(f"Unsupported GGML quantization type for {name}: {tensor_type!r}")
        block_size, type_size = gguf.GGML_QUANT_SIZES[tensor_type]
        shape = [int(d) for d in t_info.shape]
        if len(shape) != 2:
            raise ValueError(f"Expected 2D embedding tensor for {name}, got shape={shape}")
        self.name = name
        self.tensor_type = tensor_type
        self.block_size = int(block_size)
        self.type_size = int(type_size)
        self.embedding_dim = shape[0]
        self.num_embeddings = shape[1]
        self.data = t_info.data

    def lookup_rows(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        if isinstance(token_ids, torch.Tensor):
            orig_shape = tuple(int(s) for s in token_ids.shape)
            flat_ids = [int(v) for v in token_ids.detach().cpu().reshape(-1).tolist()]
        else:
            flat_ids = [int(v) for v in token_ids]
            orig_shape = (len(flat_ids),)

        if not flat_ids:
            return torch.empty((*orig_shape, self.embedding_dim), dtype=dtype, device=device)

        for tid in flat_ids:
            if tid < 0 or tid >= self.num_embeddings:
                raise IndexError(
                    f"Token ID {tid} out of bounds for {self.name} (num_embeddings={self.num_embeddings})"
                )

        uniq_ids = sorted(set(flat_ids))
        sub = self.data[uniq_ids]
        dq = gguf.quants.dequantize(sub, self.tensor_type)
        dq_t = torch.from_numpy(np.array(dq, copy=True)).to(dtype=dtype)
        if device is not None and dq_t.device != device:
            dq_t = dq_t.to(device)

        if len(uniq_ids) == len(flat_ids) and uniq_ids == flat_ids:
            return dq_t.view(*orig_shape, self.embedding_dim)

        id_to_local = {tid: idx for idx, tid in enumerate(uniq_ids)}
        local_idx = torch.tensor(
            [id_to_local[tid] for tid in flat_ids],
            dtype=torch.long,
            device=dq_t.device,
        )
        return dq_t[local_idx].view(*orig_shape, self.embedding_dim)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        return self.lookup_rows(input_ids, dtype=dtype, device=device)

    def __getitem__(self, token_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        return self.lookup_rows(token_ids, dtype=torch.float32, device=torch.device("cpu"))


# ---------------------------------------------------------------------------
# Tokenizers (K2-Horizon, Gemma 4, Granite 4.0)
# ---------------------------------------------------------------------------


class K2HorizonGGUFTokenizer:
    """Fast Rust `tokenizers` ByteLevel BPE tokenizer reconstructed from GGUF KV metadata."""

    def __init__(self, reader: gguf.GGUFReader, pre_regex: Optional[str] = None) -> None:
        from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

        tokens_list: List[str] = list(_field_value(reader, "tokenizer.ggml.tokens", []))
        merges_raw: List[str] = list(_field_value(reader, "tokenizer.ggml.merges", []))
        token_types: List[int] = list(_field_value(reader, "tokenizer.ggml.token_type", []))

        self.tokens = tokens_list
        self.vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(tokens_list)}
        self.bos_token_id = int(_field_value(reader, "tokenizer.ggml.bos_token_id", 0))
        self.eos_token_id = int(_field_value(reader, "tokenizer.ggml.eos_token_id", 1))
        self.add_bos_token = bool(_field_value(reader, "tokenizer.ggml.add_bos_token", False))
        self.pre_name = str(_field_value(reader, "tokenizer.ggml.pre", "k2-horizon"))

        merges: List[Tuple[str, str]] = []
        for entry in merges_raw:
            pos = entry.find(" ", 1)
            if pos != -1:
                merges.append((entry[:pos], entry[pos + 1 :]))

        bpe_model = models.BPE(vocab=self.vocab, merges=merges, byte_fallback=False)
        tok = Tokenizer(bpe_model)

        regex_pat = pre_regex
        if regex_pat is None:
            if "dbrx" in self.pre_name or "granite" in self.pre_name:
                regex_pat = DBRX_PRE_REGEX
            elif "gpt2" in self.pre_name:
                regex_pat = GPT2_PRE_REGEX
            else:
                regex_pat = K2_HORIZON_PRE_REGEX

        tok.pre_tokenizer = pre_tokenizers.Sequence(
            [
                pre_tokenizers.Split(Regex(regex_pat), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
            ]
        )
        tok.decoder = decoders.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)

        special_added: List[AddedToken] = []
        for idx, t_str in enumerate(tokens_list):
            if idx < len(token_types) and int(token_types[idx]) in (3, 4):
                special_added.append(
                    AddedToken(t_str, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
                )
        if special_added:
            tok.add_special_tokens(special_added)

        self._tok = tok
        self._bos_str = tokens_list[self.bos_token_id] if 0 <= self.bos_token_id < len(tokens_list) else ""

    def encode(self, text: str, *, add_bos: Optional[bool] = None) -> List[int]:
        ids = list(self._tok.encode(text, add_special_tokens=False).ids)
        use_bos = self.add_bos_token if add_bos is None else add_bos
        if use_bos:
            if not ids or ids[0] != self.bos_token_id:
                ids = [self.bos_token_id] + ids
        return ids

    def token_to_id(self, token: str) -> int:
        if token in self.vocab:
            return self.vocab[token]
        encoded = self._tok.encode(token, add_special_tokens=False).ids
        if len(encoded) != 1:
            raise ValueError(f"Candidate option token {token!r} must map to exactly 1 token ID, got {encoded}")
        return int(encoded[0])


class GraniteGGUFTokenizer(K2HorizonGGUFTokenizer):
    """IBM Granite 4.0 ByteLevel BPE tokenizer (`dbrx` pre-tokenizer + `token_type in (3, 4)` specials)."""

    def __init__(self, reader: gguf.GGUFReader) -> None:
        super().__init__(reader, pre_regex=DBRX_PRE_REGEX)


class Gemma4GGUFTokenizer:
    """
    Exact `llama-vocab.cpp` `LLAMA_VOCAB_TYPE_BPE` (`LLAMA_VOCAB_PRE_TYPE_GEMMA4`) tokenizer.

    Implements:
      - Longest-match special-token partitioning for `token_type in (3, 4)` (`<|turn>`, `<turn|>`, `<|channel>`, `<channel|>`, ...)
      - `escape_whitespaces=True` (`' ' -> '▁'`), `add_space_prefix=False`, `add_bos=True`
      - Newline regex splitting (`[^\\n]+|[\\n]+`) with direct `\\n+` vocab lookup
      - `merges` parsed via `entry.find(' ', 1)` and greedy `(rank, left)` heap BPE merges
      - `<0xXX>` uppercase UTF-8 byte fallback for unseen pieces.
    """

    def __init__(self, reader: gguf.GGUFReader) -> None:
        tokens_list = list(_field_value(reader, "tokenizer.ggml.tokens", []))
        merges_raw = list(_field_value(reader, "tokenizer.ggml.merges", []))
        token_types = list(_field_value(reader, "tokenizer.ggml.token_type", []))
        bos_id = int(_field_value(reader, "tokenizer.ggml.bos_token_id", 2))
        eos_id = int(_field_value(reader, "tokenizer.ggml.eos_token_id", 1))
        unk_id = int(_field_value(reader, "tokenizer.ggml.unknown_token_id", 3))
        add_bos = bool(_field_value(reader, "tokenizer.ggml.add_bos_token", True))
        # llama-vocab.cpp:2653 overrides add_bos to True for LLAMA_VOCAB_PRE_TYPE_GEMMA4
        if not add_bos:
            add_bos = True
        self._init_from_vocab(
            tokens_list=tokens_list,
            merges_raw=merges_raw,
            token_types=token_types,
            bos_token_id=bos_id,
            eos_token_id=eos_id,
            unk_token_id=unk_id,
            add_bos_token=add_bos,
            pre_name=str(_field_value(reader, "tokenizer.ggml.pre", "gemma4")),
        )

    @classmethod
    def from_vocab_lists(
        cls,
        *,
        tokens_list: Sequence[str],
        merges_raw: Sequence[str],
        token_types: Sequence[int] = (),
        bos_token_id: int = 2,
        eos_token_id: int = 1,
        unk_token_id: int = 3,
        add_bos_token: bool = True,
        pre_name: str = "gemma4",
    ) -> "Gemma4GGUFTokenizer":
        inst = cls.__new__(cls)
        inst._init_from_vocab(
            tokens_list=list(tokens_list),
            merges_raw=list(merges_raw),
            token_types=list(token_types),
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            unk_token_id=unk_token_id,
            add_bos_token=add_bos_token,
            pre_name=pre_name,
        )
        return inst

    def _init_from_vocab(
        self,
        *,
        tokens_list: List[str],
        merges_raw: List[str],
        token_types: List[int],
        bos_token_id: int,
        eos_token_id: int,
        unk_token_id: int,
        add_bos_token: bool,
        pre_name: str,
    ) -> None:
        self.tokens = tokens_list
        self.vocab: Dict[str, int] = {tok: idx for idx, tok in enumerate(tokens_list)}
        self.bos_token_id = int(bos_token_id)
        self.eos_token_id = int(eos_token_id)
        self.unk_token_id = int(unk_token_id)
        self.add_bos_token = bool(add_bos_token)
        self.pre_name = pre_name

        bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, entry in enumerate(merges_raw):
            pos = entry.find(" ", 1)
            if pos != -1:
                pair = (entry[:pos], entry[pos + 1 :])
                if pair not in bpe_ranks:
                    bpe_ranks[pair] = rank
        self.bpe_ranks = bpe_ranks

        specials: List[Tuple[str, int]] = []
        for idx, t_str in enumerate(tokens_list):
            if not t_str:
                continue
            if idx < len(token_types) and int(token_types[idx]) in (3, 4):
                specials.append((t_str, idx))
        specials.sort(key=lambda pair: (-len(pair[0]), pair[1]))
        self._specials = specials

        self._bpe_word_cached = lru_cache(maxsize=65536)(self._bpe_word_uncached)

    def _bpe_word_uncached(self, word: str) -> Tuple[int, ...]:
        if not word:
            return ()
        n = len(word)
        if n == 1:
            tid = self.vocab.get(word)
            if tid is not None:
                return (tid,)
            out_single: List[int] = []
            for b in word.encode("utf-8"):
                bt = self.vocab.get(f"<0x{b:02X}>", self.unk_token_id)
                out_single.append(bt)
            return tuple(out_single)

        symbols = list(word)
        prev_idx = [i - 1 for i in range(n)]
        next_idx = [i + 1 if i + 1 < n else -1 for i in range(n)]
        heap: List[Tuple[int, int, str]] = []

        bpe_ranks = self.bpe_ranks
        for i in range(n - 1):
            rank = bpe_ranks.get((symbols[i], symbols[i + 1]))
            if rank is not None:
                heapq.heappush(heap, (rank, i, symbols[i] + symbols[i + 1]))

        while heap:
            _rank, left, expected = heapq.heappop(heap)
            right = next_idx[left]
            if right == -1 or not symbols[left] or not symbols[right]:
                continue
            if symbols[left] + symbols[right] != expected:
                continue

            symbols[left] = expected
            symbols[right] = ""
            nxt = next_idx[right]
            next_idx[left] = nxt
            if nxt != -1:
                prev_idx[nxt] = left

            p = prev_idx[left]
            if p != -1:
                r_left = bpe_ranks.get((symbols[p], symbols[left]))
                if r_left is not None:
                    heapq.heappush(heap, (r_left, p, symbols[p] + symbols[left]))
            if nxt != -1:
                r_right = bpe_ranks.get((symbols[left], symbols[nxt]))
                if r_right is not None:
                    heapq.heappush(heap, (r_right, left, symbols[left] + symbols[nxt]))

        out: List[int] = []
        vocab = self.vocab
        unk = self.unk_token_id
        idx = 0
        while idx != -1:
            piece = symbols[idx]
            if piece:
                tid = vocab.get(piece)
                if tid is not None:
                    out.append(tid)
                else:
                    for b in piece.encode("utf-8"):
                        bt = vocab.get(f"<0x{b:02X}>")
                        if bt is not None:
                            out.append(bt)
                        elif unk >= 0:
                            out.append(unk)
            idx = next_idx[idx]
        return tuple(out)

    def _partition_specials(self, text: str) -> List[Tuple[bool, Any]]:
        if not text:
            return []
        active = [(s, sid) for s, sid in self._specials if s in text]
        if not active:
            return [(False, text)]

        fragments: List[Tuple[bool, Any]] = [(False, text)]
        for sp_str, sp_id in active:
            new_frags: List[Tuple[bool, Any]] = []
            sp_len = len(sp_str)
            for is_sp, payload in fragments:
                if is_sp or sp_str not in payload:
                    new_frags.append((is_sp, payload))
                    continue
                pos = 0
                raw_len = len(payload)
                while pos < raw_len:
                    hit = payload.find(sp_str, pos)
                    if hit == -1:
                        new_frags.append((False, payload[pos:]))
                        break
                    if hit > pos:
                        new_frags.append((False, payload[pos:hit]))
                    new_frags.append((True, sp_id))
                    pos = hit + sp_len
            fragments = new_frags
        return fragments

    def encode(self, text: str, *, add_bos: Optional[bool] = None, parse_special: bool = True) -> List[int]:
        ids: List[int] = []
        use_bos = self.add_bos_token if add_bos is None else add_bos
        if use_bos:
            ids.append(self.bos_token_id)

        fragments = self._partition_specials(text) if parse_special else [(False, text)]
        vocab = self.vocab
        for is_sp, payload in fragments:
            if is_sp:
                ids.append(int(payload))
                continue
            escaped = str(payload).replace(" ", "\u2581")
            for word in _GEMMA4_NL_SPLIT_RE.findall(escaped):
                if word[0] == "\n" and word.strip("\n") == "":
                    nl_id = vocab.get(word)
                    if nl_id is not None:
                        ids.append(nl_id)
                        continue
                ids.extend(self._bpe_word_cached(word))

        if use_bos and len(ids) >= 2 and ids[1] == self.bos_token_id and text.startswith(self.tokens[self.bos_token_id]):
            # Avoid accidental duplicate BOS when caller passed explicit <bos> at index 0
            ids = ids[1:]
        return ids

    def token_to_id(self, token: str) -> int:
        if token in self.vocab:
            return self.vocab[token]
        encoded = self.encode(token, add_bos=False, parse_special=True)
        if len(encoded) != 1:
            raise ValueError(f"Candidate option token {token!r} must map to exactly 1 token ID, got {encoded}")
        return int(encoded[0])


# ---------------------------------------------------------------------------
# Shared Normalization, RoPE, and LoRA Linear Primitives
# ---------------------------------------------------------------------------


class GroupedRMSNorm(nn.Module):
    """Exact RMSNorm supporting grouped normalization (`groups=1` for Gemma4/Granite, `>=1` for k2-horizon)."""

    def __init__(self, hidden_size: int, groups: int = 1, eps: float = 1e-6) -> None:
        super().__init__()
        if hidden_size % max(1, groups) != 0:
            raise ValueError(f"hidden_size={hidden_size} must be divisible by groups={groups}")
        self.hidden_size = hidden_size
        self.groups = max(1, groups)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        if self.groups == 1:
            rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = xf * rms
        else:
            g = self.groups
            xg = xf.view(*xf.shape[:-1], g, self.hidden_size // g)
            rms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            normed = (xg * rms).reshape_as(xf)
        return (normed * self.weight).to(orig_dtype)


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rms).to(orig_dtype)


def _compute_rope_freqs_generic(
    *,
    rope_dim: int,
    rope_freq_base: float,
    max_seq_len: int,
    device: torch.device,
    freq_factors: Optional[torch.Tensor] = None,
    rope_scaling_type: Optional[str] = None,
    rope_scaling_factor: float = 1.0,
    rope_orig_ctx_len: int = 8192,
    yarn_attn_factor: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    dim = int(rope_dim)
    pos_idx = torch.arange(0, dim, 2, dtype=torch.float64, device=device)
    freqs_extrap = 1.0 / (float(rope_freq_base) ** (pos_idx / float(dim)))
    if freq_factors is not None:
        ff = freq_factors.to(device=device, dtype=torch.float64).clamp(min=1e-12)
        freqs_extrap = freqs_extrap / ff[: dim // 2]

    attn_scale = 1.0
    if rope_scaling_type == "yarn" and rope_scaling_factor > 1.0:
        factor = float(rope_scaling_factor)
        orig_ctx = float(max(1, rope_orig_ctx_len))
        beta_fast = 32.0
        beta_slow = 1.0

        def find_correction_dim(num_rotations: float) -> float:
            return (dim * math.log(orig_ctx / (num_rotations * 2.0 * math.pi))) / (2.0 * math.log(rope_freq_base))

        low = max(math.floor(find_correction_dim(beta_fast)), 0)
        high = min(math.ceil(find_correction_dim(beta_slow)), dim - 1)
        if low == high:
            high += 0.001

        pair_idx = torch.arange(0, dim // 2, dtype=torch.float64, device=device)
        ramp = ((pair_idx - low) / (high - low)).clamp(0.0, 1.0)
        inv_freq_interp = freqs_extrap / factor
        inv_freq = freqs_extrap * (1.0 - ramp) + inv_freq_interp * ramp
        attn_scale = float(yarn_attn_factor)
    else:
        inv_freq = freqs_extrap

    positions = torch.arange(max_seq_len, dtype=torch.float64, device=device)
    angles = torch.outer(positions, inv_freq)
    cos = (torch.cos(angles) * attn_scale).to(torch.float32)
    sin = (torch.sin(angles) * attn_scale).to(torch.float32)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rope_style: str = "neox") -> torch.Tensor:
    """
    Apply rotary position embedding.
    x: [B, n_heads, T, head_dim]
    cos, sin: [T, head_dim // 2]
    """
    orig_dtype = x.dtype
    xf = x.float()
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    if rope_style == "neox":
        half = xf.shape[-1] // 2
        x1 = xf[..., :half]
        x2 = xf[..., half:]
        out1 = x1 * c - x2 * s
        out2 = x2 * c + x1 * s
        return torch.cat([out1, out2], dim=-1).to(orig_dtype)
    if rope_style == "norm":
        x_even = xf[..., 0::2]
        x_odd = xf[..., 1::2]
        out_even = x_even * c - x_odd * s
        out_odd = x_odd * c + x_even * s
        return torch.stack([out_even, out_odd], dim=-1).flatten(-2).to(orig_dtype)
    raise ValueError(f"Unsupported rope_style '{rope_style}' (expected neox|norm)")


class LoRALinear(nn.Module):
    """Frozen base Linear with optional trainable LoRA adapter matrices + input dropout."""

    def __init__(
        self,
        base_weight: torch.Tensor,
        rank: int = 0,
        alpha: float = 32.0,
        dropout: float = 0.0,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.out_features, self.in_features = int(base_weight.shape[0]), int(base_weight.shape[1])
        self.register_buffer("weight", base_weight, persistent=True)
        if bias is not None:
            self.register_buffer("bias", bias, persistent=True)
        else:
            self.bias: Optional[torch.Tensor] = None
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.dropout = float(dropout)
        self.scaling = float(alpha) / float(rank) if rank > 0 else 0.0
        if self.rank > 0:
            self.lora_a = nn.Parameter(torch.empty(self.rank, self.in_features, dtype=torch.float32))
            self.lora_b = nn.Parameter(torch.zeros(self.out_features, self.rank, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        else:
            self.lora_a = None
            self.lora_b = None

    def set_lora_active(
        self,
        rank: int,
        alpha: float,
        device: torch.device,
        dropout: Optional[float] = None,
    ) -> None:
        self.rank = int(rank)
        self.alpha = float(alpha)
        if dropout is not None:
            self.dropout = float(dropout)
        self.scaling = float(alpha) / float(rank)
        a = torch.empty(self.rank, self.in_features, dtype=torch.float32, device=device)
        b = torch.zeros(self.out_features, self.rank, dtype=torch.float32, device=device)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.lora_a = nn.Parameter(a)
        self.lora_b = nn.Parameter(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        if self.lora_a is not None and self.lora_b is not None and self.rank > 0:
            if self.training and x.dtype == torch.bfloat16 and x.device.type == "cuda":
                xd = F.dropout(x, p=self.dropout, training=True) if self.dropout > 0.0 else x
                delta = F.linear(
                    F.linear(xd, self.lora_a.to(x.dtype)),
                    self.lora_b.to(x.dtype),
                ) * self.scaling
                out = out + delta
            else:
                xf = x.to(self.lora_a.dtype)
                if self.dropout > 0.0 and self.training:
                    xf = F.dropout(xf, p=self.dropout, training=True)
                delta = F.linear(F.linear(xf, self.lora_a), self.lora_b) * self.scaling
                out = out + delta.to(out.dtype)
        return out


# ---------------------------------------------------------------------------
# Candidate LM-Head Helper (shared across all architectures)
# ---------------------------------------------------------------------------


def _project_candidate_logits(
    h_norm: torch.Tensor,
    cand_token_ids: torch.Tensor,
    output_source: Any,
    row_cache: Dict[Tuple[int, ...], torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    flat_cand = cand_token_ids.reshape(-1).cpu().tolist()
    uniq_ids = sorted(set(int(i) for i in flat_cand))
    id_to_local = {tid: idx for idx, tid in enumerate(uniq_ids)}
    cache_key = tuple(uniq_ids)
    w_uniq = row_cache.get(cache_key)
    if w_uniq is None:
        if isinstance(output_source, LazyGGUFEmbeddingTable):
            w_uniq = output_source.lookup_rows(uniq_ids, dtype=torch.float32, device=device)
        else:
            w_uniq = output_source[uniq_ids].to(device, dtype=torch.float32)
        if len(row_cache) > 64:
            row_cache.clear()
        row_cache[cache_key] = w_uniq

    if cand_token_ids.dim() == 1:
        local_idx = torch.tensor([id_to_local[int(i)] for i in flat_cand], device=device, dtype=torch.long)
        w_cand = w_uniq[local_idx]
        return torch.matmul(h_norm.float(), w_cand.t())

    b_c, k_c = cand_token_ids.shape
    local_idx = torch.tensor([id_to_local[int(i)] for i in flat_cand], device=device, dtype=torch.long).view(b_c, k_c)
    w_cand = w_uniq[local_idx]
    return torch.einsum("bh,bkh->bk", h_norm.float(), w_cand)


def _export_active_lora_gguf(
    *,
    blocks: Sequence[nn.Module],
    out_path: Path,
    architecture: str,
    model_name: str,
    base_model_name: str,
    base_model_organization: Optional[str],
    lora_alpha: float,
    lora_rank: int,
    num_layers: int,
    hidden_size: int,
    top_k: int,
    base_model_sha256: str,
    corpus_sha256: Optional[str] = None,
    dtype: str = "f32",
) -> Dict[str, Any]:
    pairs: List[Tuple[int, str, torch.Tensor, torch.Tensor]] = []
    for blk in blocks:
        for proj_name in APPROVED_LORA_PROJECTIONS:
            lin = getattr(blk, proj_name, None)
            if isinstance(lin, LoRALinear) and lin.lora_a is not None and lin.lora_b is not None and lin.rank > 0:
                pairs.append((int(blk.layer_idx), proj_name, lin.lora_a, lin.lora_b))

    metadata = build_lora_metadata(
        architecture=architecture,
        model_name=model_name,
        base_model_name=base_model_name,
        base_model_organization=base_model_organization,
        alpha=lora_alpha,
        rank=lora_rank,
        num_layers=num_layers,
        hidden_size=hidden_size,
        top_k=top_k,
        base_model_sha256=base_model_sha256,
        corpus_sha256=corpus_sha256,
    )
    return write_gguf_v3_lora(out_path, metadata, pairs, dtype=dtype)


def _load_lora_into_blocks(model: Any, lora_path: Path) -> Dict[str, Any]:
    meta, tensors = read_gguf_lora_tensors(lora_path)
    alpha = float(meta.get("adapter.lora.alpha", 32.0))

    by_target: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for t_name, t_info in tensors.items():
        parts = t_name.split(".")
        if len(parts) != 5 or parts[0] != "blk" or parts[3] != "weight":
            raise ValueError(f"Unexpected LoRA tensor name: {t_name}")
        layer_idx = int(parts[1])
        proj_name = parts[2]
        side = parts[4]
        by_target.setdefault((layer_idx, proj_name), {})[side] = t_info

    min_layer = min((k[0] for k in by_target), default=model.cfg.num_layers)

    if min_layer < model.split_layer:
        need_from = min_layer
        moved: List[nn.Module] = []
        stay: List[nn.Module] = []
        for blk in model.frozen_blocks:
            if blk.layer_idx >= need_from:
                blk.to(model.gpu_device)
                moved.append(blk)
            else:
                stay.append(blk)
        model.frozen_blocks = nn.ModuleList(stay)
        model.active_blocks = nn.ModuleList(moved + list(model.active_blocks))
        model.split_layer = need_from
        model.top_k = model.cfg.num_layers - model.split_layer

    blk_map = {blk.layer_idx: blk for blk in list(model.frozen_blocks) + list(model.active_blocks)}
    loaded = 0
    for (layer_idx, proj_name), sides in by_target.items():
        if "lora_a" not in sides or "lora_b" not in sides:
            raise ValueError(f"Incomplete LoRA pair for blk.{layer_idx}.{proj_name}")
        a_info = sides["lora_a"]
        b_info = sides["lora_b"]
        rows_a, cols_a = a_info["shapeRowMajor"]
        rows_b, cols_b = b_info["shapeRowMajor"]
        rank = rows_a
        if cols_b != rank:
            raise ValueError(
                f"Rank mismatch loading blk.{layer_idx}.{proj_name}: A={a_info['shapeRowMajor']}, B={b_info['shapeRowMajor']}"
            )

        blk = blk_map[layer_idx]
        lin = getattr(blk, proj_name, None)
        if not isinstance(lin, LoRALinear):
            raise ValueError(f"Target blk.{layer_idx}.{proj_name} does not exist on model architecture {model.cfg.architecture}")
        if (rows_b, cols_a) != (lin.out_features, lin.in_features):
            raise ValueError(
                f"Shape mismatch loading blk.{layer_idx}.{proj_name}: "
                f"LoRA implies ({rows_b}, {cols_a}), model has ({lin.out_features}, {lin.in_features})"
            )
        lin.set_lora_active(rank=rank, alpha=alpha, device=model.gpu_device, dropout=0.0)
        with torch.no_grad():
            a_t = torch.tensor(a_info["valuesF32"], dtype=torch.float32, device=model.gpu_device).view(rows_a, cols_a)
            b_t = torch.tensor(b_info["valuesF32"], dtype=torch.float32, device=model.gpu_device).view(rows_b, cols_b)
            assert lin.lora_a is not None and lin.lora_b is not None
            lin.lora_a.copy_(a_t)
            lin.lora_b.copy_(b_t)
        loaded += 1

    model.lora_alpha = alpha
    if loaded > 0:
        first_pair = next(iter(by_target.values()))
        model.lora_rank = int(first_pair["lora_a"]["shapeRowMajor"][0])
    return {"loadedPairs": loaded, "alpha": alpha, "rank": model.lora_rank, "topK": model.top_k}


# ---------------------------------------------------------------------------
# Architecture 1: IFM/Jais-3 (`k2-horizon`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class K2HorizonConfig:
    architecture: str
    model_name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    group_norm_groups: int
    rms_norm_eps: float
    vocab_size: int
    rope_dim: int
    rope_freq_base: float
    rope_scaling_type: Optional[str]
    rope_scaling_factor: float
    rope_orig_ctx_len: int
    yarn_attn_factor: float
    yarn_beta_fast: float
    yarn_beta_slow: float
    bos_token_id: int
    eos_token_id: int
    add_bos_token: bool
    pre_tokenizer_name: str


def _compute_rope_freqs(cfg: K2HorizonConfig, max_seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    return _compute_rope_freqs_generic(
        rope_dim=cfg.rope_dim,
        rope_freq_base=cfg.rope_freq_base,
        max_seq_len=max_seq_len,
        device=device,
        rope_scaling_type=cfg.rope_scaling_type,
        rope_scaling_factor=cfg.rope_scaling_factor,
        rope_orig_ctx_len=cfg.rope_orig_ctx_len,
        yarn_attn_factor=cfg.yarn_attn_factor,
    )


class K2HorizonBlock(nn.Module):
    """Single k2-horizon decoder block matching GGUF blk.<L> tensors."""

    def __init__(
        self,
        cfg: K2HorizonConfig,
        weights: Mapping[str, torch.Tensor],
        layer_idx: int,
        lora_targets: Sequence[str] = (),
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.attn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.attn_norm.weight.copy_(weights["attn_norm"].float())

        self.ffn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.ffn_norm.weight.copy_(weights["ffn_norm"].float())

        targets = set(lora_targets)
        self.attn_q = LoRALinear(weights["attn_q"], lora_rank if "attn_q" in targets else 0, lora_alpha, lora_dropout)
        self.attn_k = LoRALinear(weights["attn_k"], lora_rank if "attn_k" in targets else 0, lora_alpha, lora_dropout)
        self.attn_v = LoRALinear(weights["attn_v"], lora_rank if "attn_v" in targets else 0, lora_alpha, lora_dropout)
        self.attn_output = LoRALinear(
            weights["attn_output"], lora_rank if "attn_output" in targets else 0, lora_alpha, lora_dropout
        )
        self.ffn_gate = LoRALinear(weights["ffn_gate"], lora_rank if "ffn_gate" in targets else 0, lora_alpha, lora_dropout)
        self.ffn_up = LoRALinear(weights["ffn_up"], lora_rank if "ffn_up" in targets else 0, lora_alpha, lora_dropout)
        self.ffn_down = LoRALinear(weights["ffn_down"], lora_rank if "ffn_down" in targets else 0, lora_alpha, lora_dropout)

    def copy_base_weights_from(self, src: "K2HorizonBlock") -> None:
        self.attn_norm.weight.copy_(src.attn_norm.weight)
        self.ffn_norm.weight.copy_(src.ffn_norm.weight)
        self.attn_q.weight.copy_(src.attn_q.weight)
        self.attn_k.weight.copy_(src.attn_k.weight)
        self.attn_v.weight.copy_(src.attn_v.weight)
        self.attn_output.weight.copy_(src.attn_output.weight)
        self.ffn_gate.weight.copy_(src.ffn_gate.weight)
        self.ffn_up.weight.copy_(src.ffn_up.weight)
        self.ffn_down.weight.copy_(src.ffn_down.weight)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_style: str = "neox",
    ) -> torch.Tensor:
        b, t, _ = x.shape
        h = self.attn_norm(x)

        q = self.attn_q(h).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.attn_k(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.attn_v(h).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin, rope_style=rope_style)
        k = _apply_rope(k, cos, sin, rope_style=rope_style)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        x = x + self.attn_output(attn_out)

        h2 = self.ffn_norm(x)
        mlp_out = self.ffn_down(F.silu(self.ffn_gate(h2)) * self.ffn_up(h2))
        return x + mlp_out


class K2HorizonGGUFModel(nn.Module):
    """Memory-safe Top-K LoRA GGUF runtime for `IFM/Jais-3` (`k2-horizon`)."""

    def __init__(
        self,
        gguf_path: Path,
        *,
        top_k: int = 12,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        lora_targets: Sequence[str] = APPROVED_LORA_PROJECTIONS,
        frozen_prefix_mode: str = "gpu",
        device: Optional[torch.device] = None,
        rope_style: str = "neox",
        gradient_checkpointing: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gguf_path = gguf_path
        self.base_model_sha256 = sha256_file_fast(gguf_path)
        self.rope_style = rope_style
        self.gradient_checkpointing = gradient_checkpointing
        self.compute_dtype = compute_dtype
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_targets = tuple(lora_targets)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        self.gpu_device = device
        if self.gpu_device.type != "cuda" and frozen_prefix_mode in ("gpu", "stream_gpu"):
            frozen_prefix_mode = "cpu"
        self.frozen_prefix_mode = frozen_prefix_mode

        reader = gguf.GGUFReader(str(gguf_path))
        assert_non_prc_gguf(reader)
        arch = str(_field_value(reader, "general.architecture"))
        if arch != "k2-horizon":
            raise ValueError(f"Expected general.architecture='k2-horizon', got {arch!r}")

        model_name = str(_field_value(reader, "general.name", gguf_path.stem))
        num_layers = int(_field_value(reader, f"{arch}.block_count"))
        hidden_size = int(_field_value(reader, f"{arch}.embedding_length"))
        intermediate_size = int(_field_value(reader, f"{arch}.feed_forward_length"))
        num_heads = int(_field_value(reader, f"{arch}.attention.head_count"))
        num_kv_heads = int(_field_value(reader, f"{arch}.attention.head_count_kv"))
        head_dim = int(_field_value(reader, f"{arch}.attention.key_length", hidden_size // num_heads))
        group_norm_groups = int(_field_value(reader, f"{arch}.attention.group_norm_groups", 1))
        rms_eps = float(_field_value(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        tokens = _field_value(reader, "tokenizer.ggml.tokens")
        vocab_size = len(tokens)
        rope_dim = int(_field_value(reader, f"{arch}.rope.dimension_count", head_dim))
        rope_freq_base = float(_field_value(reader, f"{arch}.rope.freq_base", 10000.0))
        rope_scaling_type = _field_value(reader, f"{arch}.rope.scaling.type", None)
        if rope_scaling_type is not None:
            rope_scaling_type = str(rope_scaling_type)
        rope_scaling_factor = float(_field_value(reader, f"{arch}.rope.scaling.factor", 1.0))
        rope_orig_ctx = int(_field_value(reader, f"{arch}.rope.scaling.original_context_length", 8192))
        yarn_attn_factor = float(_field_value(reader, f"{arch}.rope.scaling.yarn_attn_factor", 1.0))
        yarn_beta_fast = float(_field_value(reader, f"{arch}.rope.scaling.yarn_beta_fast", 32.0))
        yarn_beta_slow = float(_field_value(reader, f"{arch}.rope.scaling.yarn_beta_slow", 1.0))

        self.tokenizer = K2HorizonGGUFTokenizer(reader)
        self.cfg = K2HorizonConfig(
            architecture=arch,
            model_name=model_name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            group_norm_groups=group_norm_groups,
            rms_norm_eps=rms_eps,
            vocab_size=vocab_size,
            rope_dim=rope_dim,
            rope_freq_base=rope_freq_base,
            rope_scaling_type=rope_scaling_type,
            rope_scaling_factor=rope_scaling_factor,
            rope_orig_ctx_len=rope_orig_ctx,
            yarn_attn_factor=yarn_attn_factor,
            yarn_beta_fast=yarn_beta_fast,
            yarn_beta_slow=yarn_beta_slow,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            add_bos_token=self.tokenizer.add_bos_token,
            pre_tokenizer_name=self.tokenizer.pre_name,
        )

        self.top_k = max(0, min(int(top_k), num_layers))
        self.split_layer = num_layers - self.top_k

        tensors_by_name = {t.name: t for t in reader.tensors}
        self._reader = reader

        self.token_embd_table = LazyGGUFEmbeddingTable(tensors_by_name["token_embd.weight"], name="token_embd.weight")
        if "output.weight" in tensors_by_name:
            self.output_table = LazyGGUFEmbeddingTable(tensors_by_name["output.weight"], name="output.weight")
        else:
            self.output_table = self.token_embd_table

        self.output_norm = GroupedRMSNorm(hidden_size, groups=1, eps=rms_eps)
        self.output_norm.weight.copy_(dequantize_gguf_tensor(tensors_by_name["output_norm.weight"], torch.float32))
        self.output_norm.to(self.gpu_device)

        self.frozen_blocks = nn.ModuleList()
        self.active_blocks = nn.ModuleList()

        proj_names = ("attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
        for l_idx in range(num_layers):
            bw: Dict[str, torch.Tensor] = {}
            for p_name in proj_names:
                t_name = f"blk.{l_idx}.{p_name}.weight"
                dt = torch.float32 if p_name.endswith("_norm") else compute_dtype
                bw[p_name] = dequantize_gguf_tensor(tensors_by_name[t_name], dt)

            if l_idx < self.split_layer:
                blk = K2HorizonBlock(cfg=self.cfg, weights=bw, layer_idx=l_idx, lora_targets=(), lora_rank=0)
                if self.frozen_prefix_mode == "gpu":
                    blk.to(self.gpu_device)
                else:
                    blk.to("cpu")
                self.frozen_blocks.append(blk)
            else:
                blk = K2HorizonBlock(
                    cfg=self.cfg,
                    weights=bw,
                    layer_idx=l_idx,
                    lora_targets=self.lora_targets if self.lora_rank > 0 else (),
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                )
                blk.to(self.gpu_device)
                self.active_blocks.append(blk)

        self._stream_scratch: Optional[K2HorizonBlock] = None
        if self.frozen_prefix_mode == "stream_gpu" and self.split_layer > 0:
            dummy_w = {
                "attn_norm": torch.empty(hidden_size, dtype=torch.float32, device=self.gpu_device),
                "ffn_norm": torch.empty(hidden_size, dtype=torch.float32, device=self.gpu_device),
                "attn_q": torch.empty(num_heads * head_dim, hidden_size, dtype=compute_dtype, device=self.gpu_device),
                "attn_k": torch.empty(num_kv_heads * head_dim, hidden_size, dtype=compute_dtype, device=self.gpu_device),
                "attn_v": torch.empty(num_kv_heads * head_dim, hidden_size, dtype=compute_dtype, device=self.gpu_device),
                "attn_output": torch.empty(hidden_size, num_heads * head_dim, dtype=compute_dtype, device=self.gpu_device),
                "ffn_gate": torch.empty(intermediate_size, hidden_size, dtype=compute_dtype, device=self.gpu_device),
                "ffn_up": torch.empty(intermediate_size, hidden_size, dtype=compute_dtype, device=self.gpu_device),
                "ffn_down": torch.empty(hidden_size, intermediate_size, dtype=compute_dtype, device=self.gpu_device),
            }
            self._stream_scratch = K2HorizonBlock(cfg=self.cfg, weights=dummy_w, layer_idx=-1)
            self._stream_scratch.to(self.gpu_device)

        self._rope_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cand_row_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        alloc_len = max(seq_len, 256)
        key = (alloc_len, str(device))
        cached = self._rope_cache.get(key)
        if cached is None:
            cos, sin = _compute_rope_freqs(self.cfg, alloc_len, device)
            self._rope_cache[key] = (cos, sin)
        else:
            cos, sin = cached
        return cos[:seq_len], sin[:seq_len]

    def get_lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for blk in self.active_blocks:
            for proj_name in APPROVED_LORA_PROJECTIONS:
                lin = getattr(blk, proj_name)
                if lin.lora_a is not None:
                    params.append(lin.lora_a)
                if lin.lora_b is not None:
                    params.append(lin.lora_b)
        return params

    def embed_prefix_inputs(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=torch.device("cpu"))
        return {"h": h, "seq_len": int(input_ids.shape[1])}

    def run_frozen_layer_step(self, layer_idx: int, state: Dict[str, Any], compute_device: torch.device) -> None:
        blk = self.frozen_blocks[layer_idx]
        t = int(state["seq_len"])
        cos, sin = self._get_rope(t, compute_device)
        h = state["h"].to(compute_device)
        h = blk(h, cos, sin, rope_style=self.rope_style)
        state["h"] = h.cpu() if compute_device.type != "cpu" else h

    def finalize_prefix_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {"h": state["h"].to(dtype=self.compute_dtype).cpu(), "seq_len": int(state["seq_len"])}

    def forward_frozen_prefix(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        _, t = input_ids.shape
        with torch.no_grad():
            if self.frozen_prefix_mode == "cpu" and self.split_layer > 0:
                cos_cpu, sin_cpu = self._get_rope(t, torch.device("cpu"))
                h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=torch.device("cpu"))
                for blk in self.frozen_blocks:
                    h = blk(h, cos_cpu, sin_cpu, rope_style=self.rope_style)
                return {"h": h, "seq_len": t}
            if self.frozen_prefix_mode == "stream_gpu" and self.split_layer > 0:
                assert self._stream_scratch is not None
                cos_gpu, sin_gpu = self._get_rope(t, self.gpu_device)
                h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=self.gpu_device)
                for blk in self.frozen_blocks:
                    self._stream_scratch.copy_base_weights_from(blk)
                    h = self._stream_scratch(h, cos_gpu, sin_gpu, rope_style=self.rope_style)
                return {"h": h, "seq_len": t}

            target_dev = self.gpu_device if self.frozen_prefix_mode == "gpu" else torch.device("cpu")
            cos_d, sin_d = self._get_rope(t, target_dev)
            h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=target_dev)
            for blk in self.frozen_blocks:
                h = blk(h, cos_d, sin_d, rope_style=self.rope_style)
            return {"h": h, "seq_len": t}

    def forward_trainable_tail(
        self,
        prefix_state: Dict[str, Any],
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        h = prefix_state["h"].to(self.gpu_device, dtype=self.compute_dtype)
        b, t, _ = h.shape
        cos_gpu, sin_gpu = self._get_rope(t, self.gpu_device)

        use_ckpt = self.gradient_checkpointing and self.training and any(p.requires_grad for p in self.get_lora_parameters())
        if use_ckpt and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        for blk in self.active_blocks:
            if use_ckpt:
                h = torch_checkpoint(
                    lambda inp, c, s, _blk=blk: _blk(inp, c, s, rope_style=self.rope_style),
                    h,
                    cos_gpu,
                    sin_gpu,
                    use_reentrant=False,
                )
            else:
                h = blk(h, cos_gpu, sin_gpu, rope_style=self.rope_style)

        batch_idx = torch.arange(b, device=self.gpu_device)
        h_last = h[batch_idx, last_pos.to(self.gpu_device)]
        h_norm = self.output_norm(h_last)
        return _project_candidate_logits(h_norm, cand_token_ids, self.output_table, self._cand_row_cache, self.gpu_device)

    def forward_candidate_logits(
        self,
        input_ids: torch.Tensor,
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        prefix_state = self.forward_frozen_prefix(input_ids)
        return self.forward_trainable_tail(prefix_state, last_pos, cand_token_ids)

    def export_lora_gguf(
        self,
        out_path: Path,
        *,
        corpus_sha256: Optional[str] = None,
        model_label: Optional[str] = None,
        base_model_organization: Optional[str] = None,
        dtype: str = "f32",
    ) -> Dict[str, Any]:
        return _export_active_lora_gguf(
            blocks=self.active_blocks,
            out_path=out_path,
            architecture=self.cfg.architecture,
            model_name=model_label or f"{self.cfg.model_name} RLCD LoRA",
            base_model_name=self.cfg.model_name,
            base_model_organization=base_model_organization,
            lora_alpha=self.lora_alpha,
            lora_rank=self.lora_rank,
            num_layers=self.cfg.num_layers,
            hidden_size=self.cfg.hidden_size,
            top_k=self.top_k,
            base_model_sha256=self.base_model_sha256,
            corpus_sha256=corpus_sha256,
            dtype=dtype,
        )

    def load_lora_gguf(self, lora_path: Path) -> Dict[str, Any]:
        return _load_lora_into_blocks(self, lora_path)


# ---------------------------------------------------------------------------
# Architecture 2: Google Gemma 4 (`gemma4` — E4B & 12B)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Gemma4Config:
    architecture: str
    model_name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    head_count_kv: Tuple[int, ...]
    sliding_window_pattern: Tuple[bool, ...]
    sliding_window: int
    shared_kv_layers: int
    n_layer_kv_from_start: int
    head_dim_full: int
    head_dim_swa: int
    rope_dim_full: int
    rope_dim_swa: int
    rope_freq_base_full: float
    rope_freq_base_swa: float
    embd_per_layer: int
    final_logit_softcapping: float
    rms_norm_eps: float
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    add_bos_token: bool
    pre_tokenizer_name: str


def _build_swa_mask(seq_len: int, window: int, device: torch.device) -> torch.Tensor:
    q_pos = torch.arange(seq_len, device=device).unsqueeze(1)
    k_pos = torch.arange(seq_len, device=device).unsqueeze(0)
    diff = q_pos - k_pos
    return (diff >= 0) & (diff < window)


class Gemma4Block(nn.Module):
    """Single Gemma 4 decoder block supporting SWA/Full, shared KV reuse, k_eq_v, and PLE."""

    def __init__(
        self,
        *,
        cfg: Gemma4Config,
        weights: Mapping[str, torch.Tensor],
        layer_idx: int,
        lora_targets: Sequence[str] = (),
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_swa = cfg.sliding_window_pattern[layer_idx]
        self.has_kv = layer_idx < cfg.n_layer_kv_from_start
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.head_count_kv[layer_idx]
        self.head_dim = cfg.head_dim_swa if self.is_swa else cfg.head_dim_full
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.sliding_window = cfg.sliding_window
        self.rms_norm_eps = cfg.rms_norm_eps

        self.attn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.attn_norm.weight.copy_(weights["attn_norm"].float())

        targets = set(lora_targets)
        self.attn_q = LoRALinear(weights["attn_q"], lora_rank if "attn_q" in targets else 0, lora_alpha, lora_dropout)
        self.attn_q_norm = GroupedRMSNorm(self.head_dim, groups=1, eps=cfg.rms_norm_eps)
        self.attn_q_norm.weight.copy_(weights["attn_q_norm"].float())

        if self.has_kv:
            self.attn_k: Optional[LoRALinear] = LoRALinear(
                weights["attn_k"], lora_rank if "attn_k" in targets else 0, lora_alpha, lora_dropout
            )
            self.attn_k_norm: Optional[GroupedRMSNorm] = GroupedRMSNorm(self.head_dim, groups=1, eps=cfg.rms_norm_eps)
            self.attn_k_norm.weight.copy_(weights["attn_k_norm"].float())
            if "attn_v" in weights:
                self.attn_v: Optional[LoRALinear] = LoRALinear(
                    weights["attn_v"], lora_rank if "attn_v" in targets else 0, lora_alpha, lora_dropout
                )
            else:
                self.attn_v = None
        else:
            self.attn_k = None
            self.attn_k_norm = None
            self.attn_v = None

        self.attn_output = LoRALinear(
            weights["attn_output"], lora_rank if "attn_output" in targets else 0, lora_alpha, lora_dropout
        )
        self.post_attention_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.post_attention_norm.weight.copy_(weights["post_attention_norm"].float())

        self.ffn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.ffn_norm.weight.copy_(weights["ffn_norm"].float())
        self.ffn_gate = LoRALinear(weights["ffn_gate"], lora_rank if "ffn_gate" in targets else 0, lora_alpha, lora_dropout)
        self.ffn_up = LoRALinear(weights["ffn_up"], lora_rank if "ffn_up" in targets else 0, lora_alpha, lora_dropout)
        self.ffn_down = LoRALinear(weights["ffn_down"], lora_rank if "ffn_down" in targets else 0, lora_alpha, lora_dropout)
        self.post_ffw_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.post_ffw_norm.weight.copy_(weights["post_ffw_norm"].float())

        if "inp_gate" in weights:
            self.inp_gate: Optional[LoRALinear] = LoRALinear(weights["inp_gate"], 0, lora_alpha, 0.0)
            self.proj: Optional[LoRALinear] = LoRALinear(weights["proj"], 0, lora_alpha, 0.0)
            self.post_norm: Optional[GroupedRMSNorm] = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
            self.post_norm.weight.copy_(weights["post_norm"].float())
        else:
            self.inp_gate = None
            self.proj = None
            self.post_norm = None

        if "layer_output_scale" in weights:
            self.register_buffer("layer_output_scale", weights["layer_output_scale"].float().reshape(-1), persistent=True)
        else:
            self.layer_output_scale: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        rope_style: str = "neox",
        shared_kv: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
        ple_layer_inp: Optional[torch.Tensor] = None,
        swa_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        b, t, _ = x.shape
        res_attn = x
        cur = self.attn_norm(x)

        q = self.attn_q(cur).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.attn_q_norm(q)
        q = _apply_rope(q, cos, sin, rope_style=rope_style)

        produced_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self.has_kv:
            assert self.attn_k is not None and self.attn_k_norm is not None
            k_raw = self.attn_k(cur)
            v_raw = self.attn_v(cur) if self.attn_v is not None else k_raw
            k = k_raw.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = v_raw.view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
            k = self.attn_k_norm(k)
            v = _unweighted_rms_norm(v, eps=self.rms_norm_eps)
            k = _apply_rope(k, cos, sin, rope_style=rope_style)
            produced_kv = (k, v)
        else:
            assert shared_kv is not None
            kv_key = "swa" if self.is_swa else "full"
            k, v = shared_kv[kv_key]
            k = k.to(device=q.device, dtype=q.dtype)
            v = v.to(device=q.device, dtype=q.dtype)

        if self.num_kv_groups > 1:
            k_rep = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_rep = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_rep, v_rep = k, v

        if self.is_swa and t > self.sliding_window and swa_mask is not None:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=swa_mask, dropout_p=0.0, is_causal=False, scale=1.0
            )
        else:
            attn_out = F.scaled_dot_product_attention(
                q, k_rep, v_rep, attn_mask=None, dropout_p=0.0, is_causal=True, scale=1.0
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        attn_out = self.post_attention_norm(self.attn_output(attn_out))
        h = res_attn + attn_out

        h_ffn = self.ffn_norm(h)
        mlp = self.ffn_down(F.gelu(self.ffn_gate(h_ffn), approximate="tanh") * self.ffn_up(h_ffn))
        mlp = self.post_ffw_norm(mlp)
        h = h + mlp

        if self.inp_gate is not None and self.proj is not None and self.post_norm is not None and ple_layer_inp is not None:
            pe_in = h
            pe = F.gelu(self.inp_gate(h), approximate="tanh") * ple_layer_inp.to(device=h.device, dtype=h.dtype)
            pe = self.post_norm(self.proj(pe))
            h = pe_in + pe

        if self.layer_output_scale is not None:
            h = h * self.layer_output_scale.to(device=h.device, dtype=h.dtype)

        return h, produced_kv


class Gemma4GGUFModel(nn.Module):
    """Memory-safe Top-K LoRA GGUF runtime for `google/gemma-4` (E4B & 12B)."""

    def __init__(
        self,
        gguf_path: Path,
        *,
        top_k: int = 12,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        lora_targets: Sequence[str] = APPROVED_LORA_PROJECTIONS,
        frozen_prefix_mode: str = "gpu",
        device: Optional[torch.device] = None,
        rope_style: str = "neox",
        gradient_checkpointing: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gguf_path = gguf_path
        self.base_model_sha256 = sha256_file_fast(gguf_path)
        self.rope_style = rope_style
        self.gradient_checkpointing = gradient_checkpointing
        self.compute_dtype = compute_dtype
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_targets = tuple(lora_targets)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        self.gpu_device = device
        if self.gpu_device.type != "cuda" and frozen_prefix_mode in ("gpu", "stream_gpu"):
            frozen_prefix_mode = "cpu"
        self.frozen_prefix_mode = frozen_prefix_mode

        reader = gguf.GGUFReader(str(gguf_path))
        assert_non_prc_gguf(reader)
        arch = str(_field_value(reader, "general.architecture"))
        if arch != "gemma4":
            raise ValueError(f"Expected general.architecture='gemma4', got {arch!r}")

        model_name = str(_field_value(reader, "general.name", gguf_path.stem))
        num_layers = int(_field_value(reader, f"{arch}.block_count"))
        hidden_size = int(_field_value(reader, f"{arch}.embedding_length"))
        intermediate_size = int(_field_value(reader, f"{arch}.feed_forward_length"))
        num_heads = int(_field_value(reader, f"{arch}.attention.head_count"))

        raw_kv_heads = _field_value(reader, f"{arch}.attention.head_count_kv")
        if isinstance(raw_kv_heads, (list, tuple, np.ndarray)):
            head_count_kv = tuple(int(v) for v in raw_kv_heads)
        else:
            head_count_kv = tuple(int(raw_kv_heads) for _ in range(num_layers))

        raw_swa_pat = _field_value(reader, f"{arch}.attention.sliding_window_pattern", None)
        if raw_swa_pat is not None:
            swa_pattern = tuple(bool(v) for v in raw_swa_pat)
        else:
            swa_pattern = tuple((il % 6 != 5) for il in range(num_layers))

        shared_kv_layers = int(_field_value(reader, f"{arch}.attention.shared_kv_layers", 0))
        n_layer_kv_from_start = num_layers - shared_kv_layers
        sliding_window = int(_field_value(reader, f"{arch}.attention.sliding_window", 512))
        head_dim_full = int(_field_value(reader, f"{arch}.attention.key_length", 512))
        head_dim_swa = int(_field_value(reader, f"{arch}.attention.key_length_swa", head_dim_full))
        rope_dim_full = int(_field_value(reader, f"{arch}.rope.dimension_count", head_dim_full))
        rope_dim_swa = int(_field_value(reader, f"{arch}.rope.dimension_count_swa", head_dim_swa))
        rope_freq_base_full = float(_field_value(reader, f"{arch}.rope.freq_base", 1000000.0))
        rope_freq_base_swa = float(_field_value(reader, f"{arch}.rope.freq_base_swa", 10000.0))
        embd_per_layer = int(_field_value(reader, f"{arch}.embedding_length_per_layer_input", 0))
        final_logit_softcapping = float(_field_value(reader, f"{arch}.final_logit_softcapping", 30.0))
        rms_eps = float(_field_value(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-6))
        tokens = _field_value(reader, "tokenizer.ggml.tokens")
        vocab_size = len(tokens)

        self.tokenizer = Gemma4GGUFTokenizer(reader)
        self.cfg = Gemma4Config(
            architecture=arch,
            model_name=model_name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_heads,
            head_count_kv=head_count_kv,
            sliding_window_pattern=swa_pattern,
            sliding_window=sliding_window,
            shared_kv_layers=shared_kv_layers,
            n_layer_kv_from_start=n_layer_kv_from_start,
            head_dim_full=head_dim_full,
            head_dim_swa=head_dim_swa,
            rope_dim_full=rope_dim_full,
            rope_dim_swa=rope_dim_swa,
            rope_freq_base_full=rope_freq_base_full,
            rope_freq_base_swa=rope_freq_base_swa,
            embd_per_layer=embd_per_layer,
            final_logit_softcapping=final_logit_softcapping,
            rms_norm_eps=rms_eps,
            vocab_size=vocab_size,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            add_bos_token=self.tokenizer.add_bos_token,
            pre_tokenizer_name=self.tokenizer.pre_name,
        )

        requested_top_k = max(0, int(top_k))
        self.top_k = min(requested_top_k, num_layers)
        self.split_layer = num_layers - self.top_k

        tensors_by_name = {t.name: t for t in reader.tensors}
        self._reader = reader

        self.token_embd_table = LazyGGUFEmbeddingTable(tensors_by_name["token_embd.weight"], name="token_embd.weight")
        if "output.weight" in tensors_by_name:
            self.output_table = LazyGGUFEmbeddingTable(tensors_by_name["output.weight"], name="output.weight")
        else:
            self.output_table = self.token_embd_table

        if embd_per_layer > 0:
            self.per_layer_token_embd: Optional[LazyGGUFEmbeddingTable] = LazyGGUFEmbeddingTable(
                tensors_by_name["per_layer_token_embd.weight"], name="per_layer_token_embd.weight"
            )
            self.register_buffer(
                "per_layer_model_proj",
                dequantize_gguf_tensor(tensors_by_name["per_layer_model_proj.weight"], compute_dtype).cpu(),
            )
            self.per_layer_proj_norm: Optional[GroupedRMSNorm] = GroupedRMSNorm(embd_per_layer, groups=1, eps=rms_eps)
            self.per_layer_proj_norm.weight.copy_(
                dequantize_gguf_tensor(tensors_by_name["per_layer_proj_norm.weight"], torch.float32)
            )
        else:
            self.per_layer_token_embd = None
            self.per_layer_model_proj = None
            self.per_layer_proj_norm = None

        self.output_norm = GroupedRMSNorm(hidden_size, groups=1, eps=rms_eps)
        self.output_norm.weight.copy_(dequantize_gguf_tensor(tensors_by_name["output_norm.weight"], torch.float32))
        self.output_norm.to(self.gpu_device)

        self._rope_factors_by_layer: Dict[int, torch.Tensor] = {}
        global_rope_freqs: Optional[torch.Tensor] = None
        if "rope_freqs.weight" in tensors_by_name:
            global_rope_freqs = dequantize_gguf_tensor(tensors_by_name["rope_freqs.weight"], torch.float32).cpu()

        self.frozen_blocks = nn.ModuleList()
        self.active_blocks = nn.ModuleList()

        for l_idx in range(num_layers):
            per_layer_rf = f"blk.{l_idx}.rope_freqs.weight"
            if per_layer_rf in tensors_by_name:
                self._rope_factors_by_layer[l_idx] = dequantize_gguf_tensor(
                    tensors_by_name[per_layer_rf], torch.float32
                ).cpu()
            elif not swa_pattern[l_idx] and global_rope_freqs is not None:
                self._rope_factors_by_layer[l_idx] = global_rope_freqs

            bw: Dict[str, torch.Tensor] = {}
            for p_name, is_norm in (
                ("attn_norm", True),
                ("attn_q", False),
                ("attn_q_norm", True),
                ("attn_k", False),
                ("attn_k_norm", True),
                ("attn_v", False),
                ("attn_output", False),
                ("post_attention_norm", True),
                ("ffn_norm", True),
                ("ffn_gate", False),
                ("ffn_up", False),
                ("ffn_down", False),
                ("post_ffw_norm", True),
                ("inp_gate", False),
                ("proj", False),
                ("post_norm", True),
                ("layer_output_scale", True),
            ):
                t_name = f"blk.{l_idx}.{p_name}.weight"
                if t_name in tensors_by_name:
                    bw[p_name] = dequantize_gguf_tensor(
                        tensors_by_name[t_name], torch.float32 if is_norm else compute_dtype
                    )

            if l_idx < self.split_layer:
                blk = Gemma4Block(cfg=self.cfg, weights=bw, layer_idx=l_idx, lora_targets=(), lora_rank=0)
                if self.frozen_prefix_mode == "gpu":
                    blk.to(self.gpu_device)
                else:
                    blk.to("cpu")
                self.frozen_blocks.append(blk)
            else:
                blk = Gemma4Block(
                    cfg=self.cfg,
                    weights=bw,
                    layer_idx=l_idx,
                    lora_targets=self.lora_targets if self.lora_rank > 0 else (),
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                )
                blk.to(self.gpu_device)
                self.active_blocks.append(blk)

        self._rope_cache: Dict[Tuple[bool, int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cand_row_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _get_rope(self, layer_idx: int, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        is_swa = self.cfg.sliding_window_pattern[layer_idx]
        alloc_len = max(seq_len, 256)
        key = (is_swa, alloc_len, str(device))
        cached = self._rope_cache.get(key)
        if cached is None:
            if is_swa:
                cos, sin = _compute_rope_freqs_generic(
                    rope_dim=self.cfg.rope_dim_swa,
                    rope_freq_base=self.cfg.rope_freq_base_swa,
                    max_seq_len=alloc_len,
                    device=device,
                )
            else:
                rf = self._rope_factors_by_layer.get(layer_idx)
                cos, sin = _compute_rope_freqs_generic(
                    rope_dim=self.cfg.rope_dim_full,
                    rope_freq_base=self.cfg.rope_freq_base_full,
                    max_seq_len=alloc_len,
                    device=device,
                    freq_factors=rf,
                )
            self._rope_cache[key] = (cos, sin)
        else:
            cos, sin = cached
        return cos[:seq_len], sin[:seq_len]

    def get_lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for blk in self.active_blocks:
            for proj_name in APPROVED_LORA_PROJECTIONS:
                lin = getattr(blk, proj_name, None)
                if isinstance(lin, LoRALinear):
                    if lin.lora_a is not None:
                        params.append(lin.lora_a)
                    if lin.lora_b is not None:
                        params.append(lin.lora_b)
        return params

    def _compute_initial_embeddings(self, input_ids: torch.Tensor, device: torch.device) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t = input_ids.shape
        h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=device)
        h = h * math.sqrt(float(self.cfg.hidden_size))

        inp_per_layer: Optional[torch.Tensor] = None
        if self.cfg.embd_per_layer > 0 and self.per_layer_token_embd is not None:
            assert self.per_layer_model_proj is not None and self.per_layer_proj_norm is not None
            ple_tok = self.per_layer_token_embd.lookup_rows(input_ids, dtype=self.compute_dtype, device=device)
            ple_tok = ple_tok * math.sqrt(float(self.cfg.embd_per_layer))
            ple_tok = ple_tok.view(b, t, self.cfg.num_layers, self.cfg.embd_per_layer)

            proj_w = self.per_layer_model_proj.to(device=device, dtype=self.compute_dtype)
            ple_proj = F.linear(h, proj_w) * (1.0 / math.sqrt(float(self.cfg.hidden_size)))
            ple_proj = ple_proj.view(b, t, self.cfg.num_layers, self.cfg.embd_per_layer)
            self.per_layer_proj_norm.to(device)
            ple_proj = self.per_layer_proj_norm(ple_proj)
            inp_per_layer = (ple_proj + ple_tok) * (1.0 / math.sqrt(2.0))

        return h, inp_per_layer

    def embed_prefix_inputs(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        h, ple_full = self._compute_initial_embeddings(input_ids, torch.device("cpu"))
        return {
            "h": h,
            "ple_full": ple_full,
            "shared_kv": {},
            "seq_len": int(input_ids.shape[1]),
        }

    def run_frozen_layer_step(self, layer_idx: int, state: Dict[str, Any], compute_device: torch.device) -> None:
        blk = self.frozen_blocks[layer_idx]
        t = int(state["seq_len"])
        cos, sin = self._get_rope(layer_idx, t, compute_device)
        swa_mask = _build_swa_mask(t, self.cfg.sliding_window, compute_device) if (blk.is_swa and t > self.cfg.sliding_window) else None
        ple_full = state.get("ple_full")
        ple_slice = ple_full[:, :, layer_idx, :] if ple_full is not None else None
        h = state["h"].to(compute_device)
        shared_kv = state["shared_kv"]
        h, prod_kv = blk(
            h,
            cos,
            sin,
            rope_style=self.rope_style,
            shared_kv=shared_kv,
            ple_layer_inp=ple_slice,
            swa_mask=swa_mask,
        )
        if self.cfg.shared_kv_layers > 0 and prod_kv is not None:
            kv_slot = "swa" if blk.is_swa else "full"
            shared_kv[kv_slot] = (prod_kv[0].cpu(), prod_kv[1].cpu())
        state["h"] = h.cpu() if compute_device.type != "cpu" else h

    def finalize_prefix_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        ple_full = state.get("ple_full")
        ple_tail = (
            ple_full[:, :, self.split_layer :, :].to(dtype=self.compute_dtype).cpu()
            if (ple_full is not None and self.top_k > 0)
            else None
        )
        out: Dict[str, Any] = {
            "h": state["h"].to(dtype=self.compute_dtype).cpu(),
            "seq_len": int(state["seq_len"]),
        }
        shared_kv = state.get("shared_kv")
        if shared_kv:
            out["shared_kv"] = {
                k: (v[0].to(dtype=self.compute_dtype).cpu(), v[1].to(dtype=self.compute_dtype).cpu())
                for k, v in shared_kv.items()
            }
        if ple_tail is not None:
            out["ple_tail"] = ple_tail
        return out

    def forward_frozen_prefix(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        _, t = input_ids.shape
        target_dev = self.gpu_device if self.frozen_prefix_mode == "gpu" else torch.device("cpu")
        with torch.no_grad():
            h, ple_full = self._compute_initial_embeddings(input_ids, target_dev)
            shared_kv: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
            swa_mask = _build_swa_mask(t, self.cfg.sliding_window, target_dev) if t > self.cfg.sliding_window else None

            for blk in self.frozen_blocks:
                cos_l, sin_l = self._get_rope(blk.layer_idx, t, target_dev)
                ple_slice = ple_full[:, :, blk.layer_idx, :] if ple_full is not None else None
                h, prod_kv = blk(
                    h,
                    cos_l,
                    sin_l,
                    rope_style=self.rope_style,
                    shared_kv=shared_kv,
                    ple_layer_inp=ple_slice,
                    swa_mask=swa_mask if blk.is_swa else None,
                )
                if self.cfg.shared_kv_layers > 0 and prod_kv is not None:
                    kv_slot = "swa" if blk.is_swa else "full"
                    shared_kv[kv_slot] = prod_kv

            out: Dict[str, Any] = {"h": h, "seq_len": t}
            if shared_kv:
                out["shared_kv"] = shared_kv
            if ple_full is not None and self.top_k > 0:
                out["ple_tail"] = ple_full[:, :, self.split_layer :, :]
            return out

    def forward_trainable_tail(
        self,
        prefix_state: Dict[str, Any],
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        h = prefix_state["h"].to(self.gpu_device, dtype=self.compute_dtype)
        b, t, _ = h.shape
        shared_kv_raw = prefix_state.get("shared_kv") or {}
        shared_kv = {
            k: (v[0].to(self.gpu_device, dtype=self.compute_dtype), v[1].to(self.gpu_device, dtype=self.compute_dtype))
            for k, v in shared_kv_raw.items()
        }
        ple_tail = prefix_state.get("ple_tail")
        if ple_tail is not None:
            ple_tail = ple_tail.to(self.gpu_device, dtype=self.compute_dtype)

        swa_mask = _build_swa_mask(t, self.cfg.sliding_window, self.gpu_device) if t > self.cfg.sliding_window else None
        use_ckpt = self.gradient_checkpointing and self.training and any(p.requires_grad for p in self.get_lora_parameters())
        if use_ckpt and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        for tail_idx, blk in enumerate(self.active_blocks):
            cos_l, sin_l = self._get_rope(blk.layer_idx, t, self.gpu_device)
            ple_slice = ple_tail[:, :, tail_idx, :] if ple_tail is not None else None
            layer_swa_mask = swa_mask if blk.is_swa else None

            if use_ckpt:
                if self.cfg.shared_kv_layers > 0 and blk.has_kv:
                    # Preserve produced KV tensors across active KV-producing layers so shared-KV tail layers receive live gradients
                    def _ckpt_kv_fn(
                        inp: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        _blk: Gemma4Block = blk,
                        _ple: Optional[torch.Tensor] = ple_slice,
                        _mask: Optional[torch.Tensor] = layer_swa_mask,
                    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                        out_h, prod = _blk(
                            inp,
                            c,
                            s,
                            rope_style=self.rope_style,
                            shared_kv=shared_kv,
                            ple_layer_inp=_ple,
                            swa_mask=_mask,
                        )
                        assert prod is not None
                        return out_h, prod[0], prod[1]

                    h, pk, pv = torch_checkpoint(_ckpt_kv_fn, h, cos_l, sin_l, use_reentrant=False)
                    kv_slot = "swa" if blk.is_swa else "full"
                    shared_kv[kv_slot] = (pk, pv)
                else:
                    def _ckpt_fn(
                        inp: torch.Tensor,
                        c: torch.Tensor,
                        s: torch.Tensor,
                        _blk: Gemma4Block = blk,
                        _ple: Optional[torch.Tensor] = ple_slice,
                        _mask: Optional[torch.Tensor] = layer_swa_mask,
                    ) -> torch.Tensor:
                        out_h, _ = _blk(
                            inp,
                            c,
                            s,
                            rope_style=self.rope_style,
                            shared_kv=shared_kv,
                            ple_layer_inp=_ple,
                            swa_mask=_mask,
                        )
                        return out_h

                    h = torch_checkpoint(_ckpt_fn, h, cos_l, sin_l, use_reentrant=False)
            else:
                h, prod_kv = blk(
                    h,
                    cos_l,
                    sin_l,
                    rope_style=self.rope_style,
                    shared_kv=shared_kv,
                    ple_layer_inp=ple_slice,
                    swa_mask=layer_swa_mask,
                )
                if self.cfg.shared_kv_layers > 0 and prod_kv is not None:
                    kv_slot = "swa" if blk.is_swa else "full"
                    shared_kv[kv_slot] = prod_kv

        batch_idx = torch.arange(b, device=self.gpu_device)
        h_last = h[batch_idx, last_pos.to(self.gpu_device)]
        h_norm = self.output_norm(h_last)
        logits = _project_candidate_logits(h_norm, cand_token_ids, self.output_table, self._cand_row_cache, self.gpu_device)
        if self.cfg.final_logit_softcapping > 0.0:
            cap = float(self.cfg.final_logit_softcapping)
            logits = cap * torch.tanh(logits / cap)
        return logits

    def forward_candidate_logits(
        self,
        input_ids: torch.Tensor,
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        prefix_state = self.forward_frozen_prefix(input_ids)
        return self.forward_trainable_tail(prefix_state, last_pos, cand_token_ids)

    def export_lora_gguf(
        self,
        out_path: Path,
        *,
        corpus_sha256: Optional[str] = None,
        model_label: Optional[str] = None,
        base_model_organization: Optional[str] = None,
        dtype: str = "f32",
    ) -> Dict[str, Any]:
        return _export_active_lora_gguf(
            blocks=self.active_blocks,
            out_path=out_path,
            architecture=self.cfg.architecture,
            model_name=model_label or f"{self.cfg.model_name} RLCD LoRA",
            base_model_name=self.cfg.model_name,
            base_model_organization=base_model_organization,
            lora_alpha=self.lora_alpha,
            lora_rank=self.lora_rank,
            num_layers=self.cfg.num_layers,
            hidden_size=self.cfg.hidden_size,
            top_k=self.top_k,
            base_model_sha256=self.base_model_sha256,
            corpus_sha256=corpus_sha256,
            dtype=dtype,
        )

    def load_lora_gguf(self, lora_path: Path) -> Dict[str, Any]:
        return _load_lora_into_blocks(self, lora_path)


# ---------------------------------------------------------------------------
# Architecture 3: IBM Granite 4.0 Dense (`granite`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraniteConfig:
    architecture: str
    model_name: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    head_count_kv: Tuple[int, ...]
    head_dim: int
    rope_dim: int
    rope_freq_base: float
    rms_norm_eps: float
    embedding_scale: float
    attention_scale: float
    residual_scale: float
    logit_scale: float
    vocab_size: int
    bos_token_id: int
    eos_token_id: int
    add_bos_token: bool
    pre_tokenizer_name: str


class GraniteBlock(nn.Module):
    """Single Granite 4.0 decoder block matching `granite.cpp` (muP residual scaling + NORM RoPE)."""

    def __init__(
        self,
        *,
        cfg: GraniteConfig,
        weights: Mapping[str, torch.Tensor],
        layer_idx: int,
        lora_targets: Sequence[str] = (),
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.head_count_kv[layer_idx]
        self.head_dim = cfg.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.attention_scale = cfg.attention_scale
        self.residual_scale = cfg.residual_scale

        self.attn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.attn_norm.weight.copy_(weights["attn_norm"].float())
        self.ffn_norm = GroupedRMSNorm(cfg.hidden_size, groups=1, eps=cfg.rms_norm_eps)
        self.ffn_norm.weight.copy_(weights["ffn_norm"].float())

        targets = set(lora_targets)
        self.attn_q = LoRALinear(weights["attn_q"], lora_rank if "attn_q" in targets else 0, lora_alpha, lora_dropout)
        self.attn_k = LoRALinear(weights["attn_k"], lora_rank if "attn_k" in targets else 0, lora_alpha, lora_dropout)
        self.attn_v = LoRALinear(weights["attn_v"], lora_rank if "attn_v" in targets else 0, lora_alpha, lora_dropout)
        self.attn_output = LoRALinear(
            weights["attn_output"],
            lora_rank if "attn_output" in targets else 0,
            lora_alpha,
            lora_dropout,
            bias=weights.get("attn_output_bias"),
        )
        self.ffn_gate = LoRALinear(
            weights["ffn_gate"],
            lora_rank if "ffn_gate" in targets else 0,
            lora_alpha,
            lora_dropout,
            bias=weights.get("ffn_gate_bias"),
        )
        self.ffn_up = LoRALinear(
            weights["ffn_up"],
            lora_rank if "ffn_up" in targets else 0,
            lora_alpha,
            lora_dropout,
            bias=weights.get("ffn_up_bias"),
        )
        self.ffn_down = LoRALinear(
            weights["ffn_down"],
            lora_rank if "ffn_down" in targets else 0,
            lora_alpha,
            lora_dropout,
            bias=weights.get("ffn_down_bias"),
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        rope_style: str = "norm",
    ) -> torch.Tensor:
        b, t, _ = x.shape
        inp_sa = x
        cur = self.attn_norm(x)

        q = self.attn_q(cur).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.attn_k(cur).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.attn_v(cur).view(b, t, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos, sin, rope_style=rope_style)
        k = _apply_rope(k, cos, sin, rope_style=rope_style)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True, scale=self.attention_scale
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, self.num_heads * self.head_dim)
        attn_out = self.attn_output(attn_out)
        if self.residual_scale != 0.0:
            attn_out = attn_out * self.residual_scale
        ffn_inp = attn_out + inp_sa

        cur2 = self.ffn_norm(ffn_inp)
        mlp_out = self.ffn_down(F.silu(self.ffn_gate(cur2)) * self.ffn_up(cur2))
        if self.residual_scale != 0.0:
            mlp_out = mlp_out * self.residual_scale
        return mlp_out + ffn_inp


class GraniteGGUFModel(nn.Module):
    """Memory-safe Top-K LoRA GGUF runtime for `ibm-granite/granite-4.0` (`granite`)."""

    def __init__(
        self,
        gguf_path: Path,
        *,
        top_k: int = 12,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        lora_targets: Sequence[str] = APPROVED_LORA_PROJECTIONS,
        frozen_prefix_mode: str = "gpu",
        device: Optional[torch.device] = None,
        rope_style: str = "norm",
        gradient_checkpointing: bool = True,
        compute_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.gguf_path = gguf_path
        self.base_model_sha256 = sha256_file_fast(gguf_path)
        self.rope_style = rope_style
        self.gradient_checkpointing = gradient_checkpointing
        self.compute_dtype = compute_dtype
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_targets = tuple(lora_targets)

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(device)
        self.gpu_device = device
        if self.gpu_device.type != "cuda" and frozen_prefix_mode in ("gpu", "stream_gpu"):
            frozen_prefix_mode = "cpu"
        self.frozen_prefix_mode = frozen_prefix_mode

        reader = gguf.GGUFReader(str(gguf_path))
        assert_non_prc_gguf(reader)
        arch = str(_field_value(reader, "general.architecture"))
        if arch != "granite":
            raise ValueError(f"Expected general.architecture='granite', got {arch!r}")

        expert_count = int(_field_value(reader, f"{arch}.expert_count", 0))
        if expert_count > 0:
            raise ValueError(f"MoE granite expert_count={expert_count} is unsupported; dense Granite GQA required.")

        model_name = str(_field_value(reader, "general.name", gguf_path.stem))
        num_layers = int(_field_value(reader, f"{arch}.block_count"))
        hidden_size = int(_field_value(reader, f"{arch}.embedding_length"))
        intermediate_size = int(_field_value(reader, f"{arch}.feed_forward_length"))
        num_heads = int(_field_value(reader, f"{arch}.attention.head_count"))
        raw_kv_heads = _field_value(reader, f"{arch}.attention.head_count_kv")
        if isinstance(raw_kv_heads, (list, tuple, np.ndarray)):
            head_count_kv = tuple(int(v) for v in raw_kv_heads)
        else:
            head_count_kv = tuple(int(raw_kv_heads) for _ in range(num_layers))

        head_dim = int(_field_value(reader, f"{arch}.attention.key_length", hidden_size // num_heads))
        rope_dim = int(_field_value(reader, f"{arch}.rope.dimension_count", head_dim))
        rope_freq_base = float(_field_value(reader, f"{arch}.rope.freq_base", 10000000.0))
        rms_eps = float(_field_value(reader, f"{arch}.attention.layer_norm_rms_epsilon", 1e-5))
        embedding_scale = float(_field_value(reader, f"{arch}.embedding_scale", 1.0))
        raw_attn_scale = float(_field_value(reader, f"{arch}.attention.scale", 0.0))
        attention_scale = raw_attn_scale if raw_attn_scale != 0.0 else (1.0 / math.sqrt(float(head_dim)))
        residual_scale = float(_field_value(reader, f"{arch}.residual_scale", 1.0))
        raw_logit_scale = float(_field_value(reader, f"{arch}.logit_scale", 1.0))
        logit_scale = raw_logit_scale if raw_logit_scale != 0.0 else 1.0
        tokens = _field_value(reader, "tokenizer.ggml.tokens")
        vocab_size = len(tokens)

        self.tokenizer = GraniteGGUFTokenizer(reader)
        self.cfg = GraniteConfig(
            architecture=arch,
            model_name=model_name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_attention_heads=num_heads,
            head_count_kv=head_count_kv,
            head_dim=head_dim,
            rope_dim=rope_dim,
            rope_freq_base=rope_freq_base,
            rms_norm_eps=rms_eps,
            embedding_scale=embedding_scale,
            attention_scale=attention_scale,
            residual_scale=residual_scale,
            logit_scale=logit_scale,
            vocab_size=vocab_size,
            bos_token_id=self.tokenizer.bos_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            add_bos_token=self.tokenizer.add_bos_token,
            pre_tokenizer_name=self.tokenizer.pre_name,
        )

        self.top_k = max(0, min(int(top_k), num_layers))
        self.split_layer = num_layers - self.top_k

        tensors_by_name = {t.name: t for t in reader.tensors}
        self._reader = reader

        self.token_embd_table = LazyGGUFEmbeddingTable(tensors_by_name["token_embd.weight"], name="token_embd.weight")
        if "output.weight" in tensors_by_name:
            self.output_table = LazyGGUFEmbeddingTable(tensors_by_name["output.weight"], name="output.weight")
        else:
            self.output_table = self.token_embd_table

        self.output_norm = GroupedRMSNorm(hidden_size, groups=1, eps=rms_eps)
        self.output_norm.weight.copy_(dequantize_gguf_tensor(tensors_by_name["output_norm.weight"], torch.float32))
        self.output_norm.to(self.gpu_device)

        self.frozen_blocks = nn.ModuleList()
        self.active_blocks = nn.ModuleList()

        for l_idx in range(num_layers):
            bw: Dict[str, torch.Tensor] = {}
            for p_name in ("attn_norm", "ffn_norm", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"):
                t_name = f"blk.{l_idx}.{p_name}.weight"
                dt = torch.float32 if p_name.endswith("_norm") else compute_dtype
                bw[p_name] = dequantize_gguf_tensor(tensors_by_name[t_name], dt)
            for p_name, out_k in (
                ("attn_output", "attn_output_bias"),
                ("ffn_gate", "ffn_gate_bias"),
                ("ffn_up", "ffn_up_bias"),
                ("ffn_down", "ffn_down_bias"),
            ):
                b_name = f"blk.{l_idx}.{p_name}.bias"
                if b_name in tensors_by_name:
                    bw[out_k] = dequantize_gguf_tensor(tensors_by_name[b_name], compute_dtype)

            if l_idx < self.split_layer:
                blk = GraniteBlock(cfg=self.cfg, weights=bw, layer_idx=l_idx, lora_targets=(), lora_rank=0)
                if self.frozen_prefix_mode == "gpu":
                    blk.to(self.gpu_device)
                else:
                    blk.to("cpu")
                self.frozen_blocks.append(blk)
            else:
                blk = GraniteBlock(
                    cfg=self.cfg,
                    weights=bw,
                    layer_idx=l_idx,
                    lora_targets=self.lora_targets if self.lora_rank > 0 else (),
                    lora_rank=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                )
                blk.to(self.gpu_device)
                self.active_blocks.append(blk)

        self._rope_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._cand_row_cache: Dict[Tuple[int, ...], torch.Tensor] = {}

    def _get_rope(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        alloc_len = max(seq_len, 256)
        key = (alloc_len, str(device))
        cached = self._rope_cache.get(key)
        if cached is None:
            cos, sin = _compute_rope_freqs_generic(
                rope_dim=self.cfg.rope_dim,
                rope_freq_base=self.cfg.rope_freq_base,
                max_seq_len=alloc_len,
                device=device,
            )
            self._rope_cache[key] = (cos, sin)
        else:
            cos, sin = cached
        return cos[:seq_len], sin[:seq_len]

    def get_lora_parameters(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for blk in self.active_blocks:
            for proj_name in APPROVED_LORA_PROJECTIONS:
                lin = getattr(blk, proj_name)
                if lin.lora_a is not None:
                    params.append(lin.lora_a)
                if lin.lora_b is not None:
                    params.append(lin.lora_b)
        return params

    def embed_prefix_inputs(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=torch.device("cpu"))
        if self.cfg.embedding_scale != 0.0:
            h = h * self.cfg.embedding_scale
        return {"h": h, "seq_len": int(input_ids.shape[1])}

    def run_frozen_layer_step(self, layer_idx: int, state: Dict[str, Any], compute_device: torch.device) -> None:
        blk = self.frozen_blocks[layer_idx]
        t = int(state["seq_len"])
        cos, sin = self._get_rope(t, compute_device)
        h = state["h"].to(compute_device)
        h = blk(h, cos, sin, rope_style=self.rope_style)
        state["h"] = h.cpu() if compute_device.type != "cpu" else h

    def finalize_prefix_state(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return {"h": state["h"].to(dtype=self.compute_dtype).cpu(), "seq_len": int(state["seq_len"])}

    def forward_frozen_prefix(self, input_ids: torch.Tensor) -> Dict[str, Any]:
        _, t = input_ids.shape
        target_dev = self.gpu_device if self.frozen_prefix_mode == "gpu" else torch.device("cpu")
        cos_d, sin_d = self._get_rope(t, target_dev)
        with torch.no_grad():
            h = self.token_embd_table.lookup_rows(input_ids, dtype=self.compute_dtype, device=target_dev)
            if self.cfg.embedding_scale != 0.0:
                h = h * self.cfg.embedding_scale
            for blk in self.frozen_blocks:
                h = blk(h, cos_d, sin_d, rope_style=self.rope_style)
            return {"h": h, "seq_len": t}

    def forward_trainable_tail(
        self,
        prefix_state: Dict[str, Any],
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        h = prefix_state["h"].to(self.gpu_device, dtype=self.compute_dtype)
        b, t, _ = h.shape
        cos_gpu, sin_gpu = self._get_rope(t, self.gpu_device)

        use_ckpt = self.gradient_checkpointing and self.training and any(p.requires_grad for p in self.get_lora_parameters())
        if use_ckpt and not h.requires_grad:
            h = h.detach().requires_grad_(True)

        for blk in self.active_blocks:
            if use_ckpt:
                h = torch_checkpoint(
                    lambda inp, c, s, _blk=blk: _blk(inp, c, s, rope_style=self.rope_style),
                    h,
                    cos_gpu,
                    sin_gpu,
                    use_reentrant=False,
                )
            else:
                h = blk(h, cos_gpu, sin_gpu, rope_style=self.rope_style)

        batch_idx = torch.arange(b, device=self.gpu_device)
        h_last = h[batch_idx, last_pos.to(self.gpu_device)]
        h_norm = self.output_norm(h_last)
        logits = _project_candidate_logits(h_norm, cand_token_ids, self.output_table, self._cand_row_cache, self.gpu_device)
        return logits / float(self.cfg.logit_scale)

    def forward_candidate_logits(
        self,
        input_ids: torch.Tensor,
        last_pos: torch.Tensor,
        cand_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        prefix_state = self.forward_frozen_prefix(input_ids)
        return self.forward_trainable_tail(prefix_state, last_pos, cand_token_ids)

    def export_lora_gguf(
        self,
        out_path: Path,
        *,
        corpus_sha256: Optional[str] = None,
        model_label: Optional[str] = None,
        base_model_organization: Optional[str] = None,
        dtype: str = "f32",
    ) -> Dict[str, Any]:
        return _export_active_lora_gguf(
            blocks=self.active_blocks,
            out_path=out_path,
            architecture=self.cfg.architecture,
            model_name=model_label or f"{self.cfg.model_name} RLCD LoRA",
            base_model_name=self.cfg.model_name,
            base_model_organization=base_model_organization,
            lora_alpha=self.lora_alpha,
            lora_rank=self.lora_rank,
            num_layers=self.cfg.num_layers,
            hidden_size=self.cfg.hidden_size,
            top_k=self.top_k,
            base_model_sha256=self.base_model_sha256,
            corpus_sha256=corpus_sha256,
            dtype=dtype,
        )

    def load_lora_gguf(self, lora_path: Path) -> Dict[str, Any]:
        return _load_lora_into_blocks(self, lora_path)


# ---------------------------------------------------------------------------
# Unified Factory & Forward Helpers
# ---------------------------------------------------------------------------


def load_gguf_model(
    gguf_path: Path,
    *,
    top_k: int = 12,
    lora_rank: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    lora_targets: Sequence[str] = APPROVED_LORA_PROJECTIONS,
    frozen_prefix_mode: str = "gpu",
    device: Optional[torch.device] = None,
    rope_style: Optional[str] = None,
    gradient_checkpointing: bool = True,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> nn.Module:
    """Detect non-PRC GGUF architecture (`k2-horizon`, `gemma4`, `granite`) and load unified runtime."""
    reader = gguf.GGUFReader(str(gguf_path))
    assert_non_prc_gguf(reader)
    arch = str(_field_value(reader, "general.architecture", "")).strip()

    if arch == "k2-horizon":
        return K2HorizonGGUFModel(
            gguf_path,
            top_k=top_k,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=lora_targets,
            frozen_prefix_mode=frozen_prefix_mode,
            device=device,
            rope_style=rope_style or "neox",
            gradient_checkpointing=gradient_checkpointing,
            compute_dtype=compute_dtype,
        )
    if arch == "gemma4":
        return Gemma4GGUFModel(
            gguf_path,
            top_k=top_k,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=lora_targets,
            frozen_prefix_mode=frozen_prefix_mode,
            device=device,
            rope_style=rope_style or "neox",
            gradient_checkpointing=gradient_checkpointing,
            compute_dtype=compute_dtype,
        )
    if arch == "granite":
        return GraniteGGUFModel(
            gguf_path,
            top_k=top_k,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=lora_targets,
            frozen_prefix_mode=frozen_prefix_mode,
            device=device,
            rope_style=rope_style or "norm",
            gradient_checkpointing=gradient_checkpointing,
            compute_dtype=compute_dtype,
        )
    raise ValueError(f"Unsupported GGUF architecture '{arch}'. Expected k2-horizon, gemma4, or granite.")


def forward_frozen_prefix(model: Any, input_ids: torch.Tensor) -> Dict[str, Any]:
    """Run frozen prefix layers `0..split_layer-1` across any unified GGUF model."""
    return model.forward_frozen_prefix(input_ids)


def forward_trainable_tail(
    model: Any,
    prefix_state: Dict[str, Any],
    last_pos: torch.Tensor,
    cand_token_ids: torch.Tensor,
) -> torch.Tensor:
    """Run trainable tail `split_layer..num_layers-1` + candidate lm_head across any unified GGUF model."""
    return model.forward_trainable_tail(prefix_state, last_pos, cand_token_ids)
