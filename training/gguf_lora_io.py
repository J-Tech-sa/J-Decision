#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision Pure-Stdlib GGUF v3 LoRA Adapter Writer & Reader.

Writes and reads llama.cpp-compatible GGUF v3 LoRA adapter binaries (`F32`
weights, 32-byte aligned tensor section) stamped with Gate J (`Apache-2.0`)
and non-PRC base-model provenance metadata verified by `@j-tech-sa/decision`.

Dimension contract (zero transpose):
  - PyTorch `lora_A` has C row-major shape `(r, in_features)` -> GGUF `ne = [in_features, r]`.
  - PyTorch `lora_B` has C row-major shape `(out_features, r)` -> GGUF `ne = [r, out_features]`.
  - Tensor naming follows llama.cpp convention:
      `blk.<layer>.<proj>.weight.lora_a`
      `blk.<layer>.<proj>.weight.lora_b`
    where `<proj>` in {attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down}.
"""

from __future__ import annotations

import argparse
from array import array
import hashlib
import math
from pathlib import Path
import random
import struct
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

APPROVED_LORA_PROJECTIONS = (
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
)


def _align_offset(offset: int, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def _pack_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _infer_kv_type(value: Any) -> int:
    if isinstance(value, bool):
        return GGUF_TYPE_BOOL
    if isinstance(value, str):
        return GGUF_TYPE_STRING
    if isinstance(value, int):
        if value < 0:
            return GGUF_TYPE_INT64
        return GGUF_TYPE_UINT32 if value <= 0xFFFFFFFF else GGUF_TYPE_UINT64
    if isinstance(value, float):
        return GGUF_TYPE_FLOAT32
    if isinstance(value, (list, tuple)):
        return GGUF_TYPE_ARRAY
    raise TypeError(f"Unsupported GGUF metadata value type: {type(value).__name__}")


def _pack_typed_scalar(value: Any, val_type: int) -> bytes:
    if val_type == GGUF_TYPE_UINT8:
        return struct.pack("<B", int(value))
    if val_type == GGUF_TYPE_INT8:
        return struct.pack("<b", int(value))
    if val_type == GGUF_TYPE_UINT16:
        return struct.pack("<H", int(value))
    if val_type == GGUF_TYPE_INT16:
        return struct.pack("<h", int(value))
    if val_type == GGUF_TYPE_UINT32:
        return struct.pack("<I", int(value))
    if val_type == GGUF_TYPE_INT32:
        return struct.pack("<i", int(value))
    if val_type == GGUF_TYPE_FLOAT32:
        return struct.pack("<f", float(value))
    if val_type == GGUF_TYPE_FLOAT64:
        return struct.pack("<d", float(value))
    if val_type == GGUF_TYPE_BOOL:
        return struct.pack("<B", 1 if bool(value) else 0)
    if val_type == GGUF_TYPE_STRING:
        return _pack_string(str(value))
    if val_type == GGUF_TYPE_UINT64:
        return struct.pack("<Q", int(value))
    if val_type == GGUF_TYPE_INT64:
        return struct.pack("<q", int(value))
    raise ValueError(f"Unsupported GGUF scalar type ID: {val_type}")


def _pack_kv_entry(key: str, raw_val: Any) -> bytes:
    if isinstance(raw_val, tuple) and len(raw_val) == 2 and isinstance(raw_val[0], int):
        val_type, val = raw_val
    else:
        val = raw_val
        val_type = _infer_kv_type(val)

    out = bytearray()
    out.extend(_pack_string(key))
    out.extend(struct.pack("<I", val_type))
    if val_type == GGUF_TYPE_ARRAY:
        seq = list(val)
        elem_type = GGUF_TYPE_STRING if not seq else _infer_kv_type(seq[0])
        out.extend(struct.pack("<IQ", elem_type, len(seq)))
        for item in seq:
            out.extend(_pack_typed_scalar(item, elem_type))
    else:
        out.extend(_pack_typed_scalar(val, val_type))
    return bytes(out)


def _tensor_to_bytes_and_rowmajor_shape(
    tensor: Any,
    *,
    dtype: str = "f32",
) -> Tuple[bytes, Tuple[int, int]]:
    """Convert a PyTorch Tensor, NumPy array, or nested 2D Python list into F32/F16 bytes + (rows, cols)."""
    if dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported GGUF LoRA dtype '{dtype}' (expected 'f32' or 'f16')")

    # PyTorch tensor (duck-typed without importing torch)
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu") and hasattr(tensor, "numpy"):
        t_cpu = tensor.detach().cpu()
        arr_np = (t_cpu.half() if dtype == "f16" else t_cpu.float()).contiguous().numpy()
        if arr_np.ndim != 2:
            raise ValueError(f"LoRA tensor must be 2D, got shape {arr_np.shape}")
        np_dt = "<f2" if dtype == "f16" else "<f4"
        return arr_np.astype(np_dt, copy=False).tobytes(), (int(arr_np.shape[0]), int(arr_np.shape[1]))

    # NumPy ndarray (duck-typed)
    if hasattr(tensor, "astype") and hasattr(tensor, "ndim") and hasattr(tensor, "tobytes"):
        if int(tensor.ndim) != 2:
            raise ValueError(f"LoRA tensor must be 2D, got shape {tensor.shape}")
        np_dt = "<f2" if dtype == "f16" else "<f4"
        arr_np = tensor.astype(np_dt, copy=False)
        if not arr_np.flags["C_CONTIGUOUS"]:
            arr_np = arr_np.copy(order="C")
        return arr_np.tobytes(), (int(arr_np.shape[0]), int(arr_np.shape[1]))

    # Pure-Python 2D sequence
    if not isinstance(tensor, (list, tuple)) or len(tensor) == 0 or not isinstance(tensor[0], (list, tuple)):
        raise TypeError("Expected 2D PyTorch Tensor, NumPy ndarray, or non-empty 2D Python list")
    rows = len(tensor)
    cols = len(tensor[0])
    if dtype == "f16":
        flat_vals: List[float] = []
        for row in tensor:
            if len(row) != cols:
                raise ValueError("Inconsistent row widths in 2D LoRA tensor")
            flat_vals.extend(float(v) for v in row)
        return struct.pack(f"<{len(flat_vals)}e", *flat_vals), (rows, cols)

    flat = array("f")
    for row in tensor:
        if len(row) != cols:
            raise ValueError("Inconsistent row widths in 2D LoRA tensor")
        flat.extend(float(v) for v in row)
    if sys.byteorder != "little":
        flat.byteswap()
    return flat.tobytes(), (rows, cols)


def _tensor_to_f32_bytes_and_rowmajor_shape(tensor: Any) -> Tuple[bytes, Tuple[int, int]]:
    return _tensor_to_bytes_and_rowmajor_shape(tensor, dtype="f32")


def infer_base_model_organization(
    architecture: str,
    base_model_organization: Optional[str] = None,
) -> str:
    """Infer non-PRC upstream base model organization from architecture unless explicitly provided."""
    if base_model_organization is not None and base_model_organization.strip():
        return base_model_organization.strip()
    arch_lower = architecture.strip().lower()
    if arch_lower.startswith("k2-horizon"):
        return "IFM"
    if arch_lower.startswith("gemma"):
        return "Google"
    if arch_lower.startswith("granite"):
        return "IBM"
    if arch_lower.startswith("ministral"):
        return "Mistral AI"
    return "Independent"


def build_lora_metadata(
    *,
    architecture: str,
    model_name: str,
    base_model_name: str,
    alpha: float,
    rank: int,
    num_layers: int,
    hidden_size: int,
    top_k: int,
    base_model_organization: Optional[str] = None,
    base_model_sha256: Optional[str] = None,
    corpus_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Build complete llama.cpp + Gate J provenance metadata KVs for a LoRA adapter."""
    arch = architecture.strip()
    resolved_base_org = infer_base_model_organization(arch, base_model_organization)
    meta: Dict[str, Any] = {
        "general.type": (GGUF_TYPE_STRING, "adapter"),
        "general.architecture": (GGUF_TYPE_STRING, arch),
        "general.name": (GGUF_TYPE_STRING, model_name),
        "general.author": (GGUF_TYPE_STRING, "J-Tech (Saudi Arabia)"),
        "general.organization": (GGUF_TYPE_STRING, "J-Tech"),
        "general.license": (GGUF_TYPE_STRING, "apache-2.0"),
        "general.license.name": (GGUF_TYPE_STRING, "Apache-2.0"),
        "general.base_model.count": (GGUF_TYPE_UINT32, 1),
        "general.base_model.0.name": (GGUF_TYPE_STRING, base_model_name),
        "general.base_model.0.organization": (GGUF_TYPE_STRING, resolved_base_org),
        "general.base_model.0.license": (GGUF_TYPE_STRING, "apache-2.0"),
        "adapter.type": (GGUF_TYPE_STRING, "lora"),
        "adapter.lora.alpha": (GGUF_TYPE_FLOAT32, float(alpha)),
        "general.block_count": (GGUF_TYPE_UINT32, int(num_layers)),
        f"{arch}.block_count": (GGUF_TYPE_UINT32, int(num_layers)),
        "general.embedding_length": (GGUF_TYPE_UINT32, int(hidden_size)),
        f"{arch}.embedding_length": (GGUF_TYPE_UINT32, int(hidden_size)),
        "j_decision.lora.rank": (GGUF_TYPE_UINT32, int(rank)),
        "j_decision.lora.top_k": (GGUF_TYPE_UINT32, int(top_k)),
    }
    if base_model_sha256:
        meta["j_decision.lora.base_model_sha256"] = (GGUF_TYPE_STRING, base_model_sha256)
    if corpus_sha256:
        meta["j_decision.lora.corpus_sha256"] = (GGUF_TYPE_STRING, corpus_sha256)
    return meta


def write_gguf_v3_lora(
    out_path: Path,
    metadata: Mapping[str, Any],
    lora_pairs: Sequence[Tuple[int, str, Any, Any]],
    *,
    dtype: str = "f32",
) -> Dict[str, Any]:
    """
    Write a llama.cpp GGUF v3 LoRA adapter file (`dtype='f32'|'f16'`).

    `lora_pairs`: sequence of `(layer_idx, proj_name, lora_a_r_by_in, lora_b_out_by_r)`.
    Returns a summary dict with `tensorCount`, `byteLength`, `sha256`, `layers`, `projections`, `tensorDtype`.
    """
    if dtype not in ("f32", "f16"):
        raise ValueError(f"Unsupported GGUF LoRA dtype '{dtype}' (expected 'f32' or 'f16')")
    ggml_type = GGML_TYPE_F16 if dtype == "f16" else GGML_TYPE_F32

    packed_tensors: List[Tuple[str, Tuple[int, int], bytes]] = []
    layers_seen = set()
    projs_seen = set()

    for layer_idx, proj_name, lora_a, lora_b in lora_pairs:
        if proj_name not in APPROVED_LORA_PROJECTIONS:
            raise ValueError(f"Unsupported LoRA projection '{proj_name}'")
        layers_seen.add(int(layer_idx))
        projs_seen.add(proj_name)

        a_bytes, (r_a, in_features) = _tensor_to_bytes_and_rowmajor_shape(lora_a, dtype=dtype)
        b_bytes, (out_features, r_b) = _tensor_to_bytes_and_rowmajor_shape(lora_b, dtype=dtype)
        if r_a != r_b or r_a <= 0:
            raise ValueError(
                f"LoRA rank mismatch at blk.{layer_idx}.{proj_name}: A={r_a}x{in_features}, B={out_features}x{r_b}"
            )

        # GGUF ne0 is the fastest-changing (column) dimension of row-major C layout
        packed_tensors.append((f"blk.{layer_idx}.{proj_name}.weight.lora_a", (in_features, r_a), a_bytes))
        packed_tensors.append((f"blk.{layer_idx}.{proj_name}.weight.lora_b", (r_b, out_features), b_bytes))

    if not packed_tensors:
        raise ValueError("Cannot write an empty GGUF LoRA file (0 tensors).")

    header = bytearray()
    header.extend(GGUF_MAGIC)
    header.extend(struct.pack("<IQQ", GGUF_VERSION, len(packed_tensors), len(metadata)))

    for key, val in metadata.items():
        header.extend(_pack_kv_entry(key, val))

    data_offset = 0
    tensor_offsets: List[int] = []
    for name, (ne0, ne1), raw_bytes in packed_tensors:
        header.extend(_pack_string(name))
        header.extend(struct.pack("<I", 2))  # n_dims = 2
        header.extend(struct.pack("<QQ", int(ne0), int(ne1)))
        header.extend(struct.pack("<IQ", ggml_type, data_offset))
        tensor_offsets.append(data_offset)
        data_offset = _align_offset(data_offset + len(raw_bytes), GGUF_DEFAULT_ALIGNMENT)

    pad_after_header = _align_offset(len(header), GGUF_DEFAULT_ALIGNMENT) - len(header)
    if pad_after_header:
        header.extend(b"\x00" * pad_after_header)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    total_bytes = 0
    with out_path.open("wb") as fh:
        fh.write(header)
        digest.update(header)
        total_bytes += len(header)

        for (_, _, raw_bytes), _ in zip(packed_tensors, tensor_offsets):
            fh.write(raw_bytes)
            digest.update(raw_bytes)
            total_bytes += len(raw_bytes)
            rem = _align_offset(len(raw_bytes), GGUF_DEFAULT_ALIGNMENT) - len(raw_bytes)
            if rem:
                zeros = b"\x00" * rem
                fh.write(zeros)
                digest.update(zeros)
                total_bytes += rem

    return {
        "fileName": out_path.name,
        "format": "gguf",
        "version": GGUF_VERSION,
        "tensorDtype": dtype,
        "tensorCount": len(packed_tensors),
        "byteLength": total_bytes,
        "sha256": digest.hexdigest(),
        "layers": sorted(layers_seen),
        "projections": sorted(projs_seen),
    }


def _read_u32(fh: Any) -> int:
    return struct.unpack("<I", fh.read(4))[0]


def _read_u64(fh: Any) -> int:
    return struct.unpack("<Q", fh.read(8))[0]


def _read_str(fh: Any) -> str:
    n = _read_u64(fh)
    return fh.read(n).decode("utf-8")


def _read_scalar(fh: Any, val_type: int) -> Any:
    if val_type == GGUF_TYPE_UINT8:
        return struct.unpack("<B", fh.read(1))[0]
    if val_type == GGUF_TYPE_INT8:
        return struct.unpack("<b", fh.read(1))[0]
    if val_type == GGUF_TYPE_UINT16:
        return struct.unpack("<H", fh.read(2))[0]
    if val_type == GGUF_TYPE_INT16:
        return struct.unpack("<h", fh.read(2))[0]
    if val_type == GGUF_TYPE_UINT32:
        return _read_u32(fh)
    if val_type == GGUF_TYPE_INT32:
        return struct.unpack("<i", fh.read(4))[0]
    if val_type == GGUF_TYPE_FLOAT32:
        return struct.unpack("<f", fh.read(4))[0]
    if val_type == GGUF_TYPE_FLOAT64:
        return struct.unpack("<d", fh.read(8))[0]
    if val_type == GGUF_TYPE_BOOL:
        return struct.unpack("<B", fh.read(1))[0] != 0
    if val_type == GGUF_TYPE_STRING:
        return _read_str(fh)
    if val_type == GGUF_TYPE_UINT64:
        return _read_u64(fh)
    if val_type == GGUF_TYPE_INT64:
        return struct.unpack("<q", fh.read(8))[0]
    raise ValueError(f"Unsupported GGUF scalar type ID: {val_type}")


def read_gguf_lora_tensors(path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """
    Pure-stdlib GGUF v2/v3 F32 LoRA reader.

    Returns `(metadata, tensors_by_name)` where each tensor entry holds:
      `{"ne": (ne0, ne1), "shapeRowMajor": (ne1, ne0), "valuesF32": array('f')}`.
    """
    with path.open("rb") as fh:
        magic = fh.read(4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Invalid GGUF magic {magic!r} in {path}")
        version = _read_u32(fh)
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        tensor_count = _read_u64(fh)
        kv_count = _read_u64(fh)

        metadata: Dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_str(fh)
            val_type = _read_u32(fh)
            if val_type == GGUF_TYPE_ARRAY:
                elem_type = _read_u32(fh)
                arr_len = _read_u64(fh)
                metadata[key] = [_read_scalar(fh, elem_type) for _ in range(arr_len)]
            else:
                metadata[key] = _read_scalar(fh, val_type)

        tensor_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(tensor_count):
            t_name = _read_str(fh)
            n_dims = _read_u32(fh)
            dims = tuple(_read_u64(fh) for _ in range(n_dims))
            t_type = _read_u32(fh)
            rel_offset = _read_u64(fh)
            tensor_infos.append((t_name, dims, t_type, rel_offset))

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        data_start = _align_offset(fh.tell(), alignment)

        tensors: Dict[str, Dict[str, Any]] = {}
        for t_name, dims, t_type, rel_offset in tensor_infos:
            if t_type not in (GGML_TYPE_F32, GGML_TYPE_F16):
                raise ValueError(f"Expected F32 or F16 LoRA tensor for {t_name}, got type {t_type}")
            if len(dims) != 2:
                raise ValueError(f"Expected 2D tensor for {t_name}, got dims={dims}")
            ne0, ne1 = dims
            n_elems = ne0 * ne1
            elem_bytes = 2 if t_type == GGML_TYPE_F16 else 4
            fh.seek(data_start + rel_offset)
            raw = fh.read(n_elems * elem_bytes)
            if len(raw) != n_elems * elem_bytes:
                raise EOFError(f"Truncated tensor payload for {t_name}")
            if t_type == GGML_TYPE_F16:
                unpacked = struct.unpack(f"<{n_elems}e", raw)
                arr = array("f", unpacked)
            else:
                arr = array("f")
                arr.frombytes(raw)
                if sys.byteorder != "little":
                    arr.byteswap()
            tensors[t_name] = {
                "ne": (ne0, ne1),
                "shapeRowMajor": (ne1, ne0),
                "ggmlType": t_type,
                "valuesF32": arr,
            }

    return metadata, tensors


def create_synthetic_lora(
    *,
    out_path: Path,
    architecture: str = "k2-horizon",
    model_name: str = "IFM/Jais-3-0.9B Synthetic GateJ LoRA",
    base_model_name: str = "IFM/Jais-3-0.9B",
    base_model_organization: Optional[str] = None,
    num_layers: int = 28,
    top_k: int = 4,
    hidden_size: int = 1536,
    q_dim: int = 2048,
    kv_dim: int = 512,
    intermediate_size: int = 5120,
    rank: int = 8,
    alpha: float = 16.0,
    scale: float = 0.015,
    seed: int = 20261121,
    dtype: str = "f32",
    shared_kv_layers: int = 0,
    k_eq_v_stride: int = 0,
) -> Dict[str, Any]:
    """Create a deterministic non-zero synthetic GGUF v3 LoRA across Top-K layers & topology-aware targets."""
    rng = random.Random(seed)
    proj_shapes = {
        "attn_q": (hidden_size, q_dim),
        "attn_k": (hidden_size, kv_dim),
        "attn_v": (hidden_size, kv_dim),
        "attn_output": (q_dim, hidden_size),
        "ffn_gate": (hidden_size, intermediate_size),
        "ffn_up": (hidden_size, intermediate_size),
        "ffn_down": (intermediate_size, hidden_size),
    }

    def rand_mat(rows: int, cols: int, std: float) -> List[List[float]]:
        return [[rng.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]

    start_layer = max(0, num_layers - top_k)
    n_kv_from_start = num_layers - max(0, shared_kv_layers)
    pairs: List[Tuple[int, str, Any, Any]] = []
    for layer_idx in range(start_layer, num_layers):
        has_kv = layer_idx < n_kv_from_start
        is_k_eq_v = k_eq_v_stride > 0 and ((layer_idx % k_eq_v_stride) == (k_eq_v_stride - 1))
        for proj_name, (in_d, out_d) in proj_shapes.items():
            if not has_kv and proj_name in ("attn_k", "attn_v"):
                continue
            if is_k_eq_v and proj_name == "attn_v":
                continue
            a_mat = rand_mat(rank, in_d, 1.0 / math.sqrt(in_d))
            b_mat = rand_mat(out_d, rank, scale)
            pairs.append((layer_idx, proj_name, a_mat, b_mat))

    metadata = build_lora_metadata(
        architecture=architecture,
        model_name=model_name,
        base_model_name=base_model_name,
        base_model_organization=base_model_organization,
        alpha=alpha,
        rank=rank,
        num_layers=num_layers,
        hidden_size=hidden_size,
        top_k=top_k,
    )
    return write_gguf_v3_lora(out_path, metadata, pairs, dtype=dtype)


def main(argv: Optional[List[str]] = None) -> int:
    import json

    parser = argparse.ArgumentParser(description="J-Decision GGUF v3 LoRA utility")
    parser.add_argument("--write-synthetic", type=Path, required=True, help="Output synthetic GGUF v3 LoRA path")
    parser.add_argument("--architecture", type=str, default="k2-horizon")
    parser.add_argument("--num-layers", type=int, default=28)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=1536)
    parser.add_argument("--q-dim", type=int, default=2048)
    parser.add_argument("--kv-dim", type=int, default=512)
    parser.add_argument("--intermediate-size", type=int, default=5120)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=16.0)
    parser.add_argument("--scale", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--dtype", choices=("f32", "f16"), default="f32")
    parser.add_argument("--shared-kv-layers", type=int, default=0)
    parser.add_argument("--k-eq-v-stride", type=int, default=0)
    parser.add_argument("--model-name", type=str, default="IFM/Jais-3-0.9B Synthetic LoRA")
    parser.add_argument("--base-model-name", type=str, default="IFM/Jais-3-0.9B")
    parser.add_argument("--base-model-organization", type=str, default=None)
    args = parser.parse_args(argv)

    summary = create_synthetic_lora(
        out_path=args.write_synthetic,
        architecture=args.architecture,
        model_name=args.model_name,
        base_model_name=args.base_model_name,
        base_model_organization=args.base_model_organization,
        num_layers=args.num_layers,
        top_k=args.top_k,
        hidden_size=args.hidden_size,
        q_dim=args.q_dim,
        kv_dim=args.kv_dim,
        intermediate_size=args.intermediate_size,
        rank=args.rank,
        alpha=args.alpha,
        scale=args.scale,
        seed=args.seed,
        dtype=args.dtype,
        shared_kv_layers=args.shared_kv_layers,
        k_eq_v_stride=args.k_eq_v_stride,
    )
    # Round-trip sanity verify via stdlib reader
    meta, tensors = read_gguf_lora_tensors(args.write_synthetic)
    summary["readBackKvCount"] = len(meta)
    summary["readBackTensorCount"] = len(tensors)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
