#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
J-Decision PyTorch vs. llama.cpp Numerical & Tokenizer Parity Verifier.

Compares local `llama-server` (`POST /tokenize` + Wave 0.2 GBNF `POST /completion`
over Mode 0660 UDS or loopback HTTP) against `K2HorizonGGUFModel` (+ optional GGUF v3 LoRA):
  - Fails closed if `tokenizerExactMatchRate < 1.0`
  - Fails closed if `completion_probabilities` omits any candidate token (zero fake floors)
  - Fails closed if `maxKl > --max-kl` (default `0.02`)
  - Emits path-leak-free parity receipt JSON + `.sha256` sidecar.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
from pathlib import Path
import socket
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from generate_rlcd_corpus import CANONICAL_ALPHA_62, compile_prompt_text  # noqa: E402
from gguf_lora_io import (  # noqa: E402
    GGML_TYPE_F16,
    create_synthetic_lora,
    read_gguf_lora_tensors,
)

FLOAT32_MIN_LOGPROB = -88.0
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
SENTINEL_CANDIDATES = ("]", "|", "~", "\n", "\t")


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 60.0) -> None:
        super().__init__("localhost", timeout=timeout)
        self.socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self.socket_path)
        self.sock = sock


def _post_json(
    *,
    socket_path: Optional[Path],
    url: Optional[str],
    endpoint: str,
    payload: Dict[str, Any],
    timeout: float = 120.0,
) -> Dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if socket_path is not None:
        conn: http.client.HTTPConnection = UnixHTTPConnection(str(socket_path), timeout=timeout)
        path = endpoint
    elif url is not None:
        parsed = urlparse(url)
        host = (parsed.hostname or "").strip().lower()
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"ERR_WAN_EGRESS_FORBIDDEN: non-loopback host {host!r} rejected.")
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        base_path = parsed.path.rstrip("/")
        path = f"{base_path}{endpoint}"
    else:
        raise ValueError("Must supply either --socket-path or loopback --url.")

    try:
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if resp.status < 200 or resp.status >= 300:
            raise RuntimeError(f"llama-server {endpoint} returned HTTP {resp.status}: {raw[:300]}")
        return json.loads(raw)
    finally:
        conn.close()


def _select_sentinel(candidate_tokens: Sequence[str]) -> str:
    used = set(candidate_tokens)
    for ch in SENTINEL_CANDIDATES:
        if ch not in used:
            return ch
    for code in range(0x21, 0x7F):
        ch = chr(code)
        if ch not in used:
            return ch
    raise ValueError("No sentinel character available")


def _build_gbnf_grammar(candidate_tokens: Sequence[str]) -> str:
    alts = " | ".join(f'"{tok}"' for tok in candidate_tokens)
    return f"root ::= {alts}\n"


def _extract_llama_probs(resp: Dict[str, Any], candidate_tokens: Sequence[str]) -> List[float]:
    cprobs = resp.get("completion_probabilities")
    if not isinstance(cprobs, list) or not cprobs:
        raise RuntimeError("ERR_MISSING_TOKEN_PROBS: response.completion_probabilities missing or empty")
    step0 = cprobs[0]
    token_lp: Dict[str, float] = {}
    if isinstance(step0.get("top_probs"), list) and step0["top_probs"]:
        for entry in step0["top_probs"]:
            t = entry.get("token")
            p = entry.get("prob")
            if isinstance(t, str) and isinstance(p, (int, float)) and not math.isnan(p) and p >= 0.0:
                if t not in token_lp:
                    token_lp[t] = math.log(p) if p > 0.0 else FLOAT32_MIN_LOGPROB
    elif isinstance(step0.get("top_logprobs"), list) and step0["top_logprobs"]:
        for entry in step0["top_logprobs"]:
            t = entry.get("token")
            lp = entry.get("logprob")
            if isinstance(t, str) and isinstance(lp, (int, float)) and not math.isnan(lp):
                if t not in token_lp:
                    token_lp[t] = float(lp) if math.isfinite(lp) else FLOAT32_MIN_LOGPROB
    else:
        raise RuntimeError("ERR_MISSING_TOKEN_PROBS: top_probs and top_logprobs both missing")

    lps: List[float] = []
    missing = []
    for tok in candidate_tokens:
        if tok not in token_lp:
            missing.append(tok)
        else:
            lps.append(token_lp[tok])
    if missing:
        raise RuntimeError(f"ERR_MISSING_TOKEN_PROBS: missing candidate tokens {missing}")

    max_lp = max(lps)
    exps = [math.exp(v - max_lp) for v in lps]
    z = sum(exps)
    return [v / z for v in exps]


def _builtin_bilingual_probes(template_format: str = "raw") -> List[Dict[str, Any]]:
    probes = [
        ("probe-en-noul-1", "noul", "en", "Audit note: DB dump sends national ID 1099123456 outside Kingdom without masking.", "Does this violate residency masking?", [("Y", "yes", "Yes"), ("N", "no", "No")]),
        ("probe-en-noul-2", "noul", "en", "System log uses hashed key pii_ref:a1b2c3d4e5f60718 inside domestic UDS server.", "Are unredacted citizen identifiers present?", [("Y", "yes", "Yes"), ("N", "no", "No")]),
        ("probe-en-choice-1", "choice", "en", "PR diff updates markdown comments in docs/README without touching code or config.", "Classify operational diff risk.", [("A", "low", "Low risk"), ("B", "medium", "Medium risk"), ("C", "high", "High risk"), ("D", "critical", "Critical risk")]),
        ("probe-en-choice-2", "choice", "en", "Container manifest sets privileged: true and disables TLS verification in production.", "Classify operational diff risk.", [("A", "low", "Low risk"), ("B", "medium", "Medium risk"), ("C", "high", "High risk"), ("D", "critical", "Critical risk")]),
        ("probe-en-score-1", "score", "en", "[Query] What does PDPL Art. 29 regulate?\n[Passage] Article 29 governs cross-border transfers and requires adequacy or binding safeguards plus minimization logs.", "Rate evidence relevance 1 to 5.", [(str(i), str(i), f"Level {i}") for i in range(1, 6)]),
        ("probe-en-score-2", "score", "en", "[Query] What is ZATCA Tag 2?\n[Passage] Warehouse floor tiles in Yanbu were washed yesterday.", "Rate evidence relevance 1 to 5.", [(str(i), str(i), f"Level {i}") for i in range(1, 6)]),
        ("probe-ar-noul-1", "noul", "ar", "سجل أخطاء غير منقح يتضمن رقم الهوية الصريح 1099112233 والآيبان دون تعمية.", "هل يكشف النص بيانات شخصية مكشوفة؟", [("Y", "yes", "نعم"), ("N", "no", "لا")]),
        ("probe-ar-noul-2", "noul", "ar", "تقرير إحصائي مجمّع يستخدم المعرف البديل pii_ref:1122334455667788 على خادم محلي.", "هل توجد بيانات هوية غير محجوبة؟", [("Y", "yes", "نعم"), ("N", "no", "لا")]),
        ("probe-ar-choice-1", "choice", "ar", "تعديل تعليقات التوثيق في ملف الإرشادات دون تغيير أي مسار تنفيذي.", "صنّف درجة خطورة التعديل.", [("A", "low", "منخفضة"), ("B", "medium", "متوسطة"), ("C", "high", "عالية"), ("D", "critical", "حرجة")]),
        ("probe-ar-choice-2", "choice", "ar", "حذف جدول المدفوعات الرئيسي CASCADE دون نسخة احتياطية.", "صنّف درجة خطورة التعديل.", [("A", "low", "منخفضة"), ("B", "medium", "متوسطة"), ("C", "high", "عالية"), ("D", "critical", "حرجة")]),
        ("probe-ar-score-1", "score", "ar", "[الاستعلام] ما شروط النقل الدولي في المادة 29؟\n[المقطع] تبيح المادة 29 النقل عند توفر كفاية حماية أو ضمانات تعاقدية معتمدة مع تقليل البيانات.", "قيّم كفاية الدليل من 1 إلى 5.", [(str(i), str(i), f"المستوى {i}") for i in range(1, 6)]),
        ("probe-ar-score-2", "score", "ar", "[الاستعلام] ما رموز TLV التسعة؟\n[المقطع] أتم مستودع حائل جرد الرفوف المعدنية.", "قيّم كفاية الدليل من 1 إلى 5.", [(str(i), str(i), f"المستوى {i}") for i in range(1, 6)]),
    ]
    out: List[Dict[str, Any]] = []
    for pid, prim, lang, ctx, ins, opts in probes:
        out.append(
            {
                "id": pid,
                "primitive": prim,
                "language": lang,
                "prompt": compile_prompt_text(
                    language=lang,
                    question_id="q",
                    domain=None,
                    context_text=ctx,
                    instructions=ins,
                    options=opts,
                    template_format=template_format,
                ),
                "allowed_tokens": [t for t, _, _ in opts],
            }
        )
    return out


def _load_prompts_from_jsonl(path: Path, max_prompts: int, template_format: str) -> List[Dict[str, Any]]:
    raw_items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                raw_items.append(json.loads(s))

    # Balanced EN + AR sampling if capped
    en_items = [x for x in raw_items if x.get("language") == "en"]
    ar_items = [x for x in raw_items if x.get("language") == "ar"]
    if len(en_items) > 0 and len(ar_items) > 0 and max_prompts > 0:
        half = max(1, max_prompts // 2)
        selected = en_items[:half] + ar_items[: max(1, max_prompts - min(half, len(en_items)))]
    else:
        selected = raw_items[:max_prompts] if max_prompts > 0 else raw_items

    out: List[Dict[str, Any]] = []
    for item in selected:
        ctx_raw = item.get("contextText", item.get("context_text"))
        if isinstance(ctx_raw, str) and isinstance(item.get("instructions"), str):
            lang = str(item["language"])
            prim = str(item["primitive"])
            if prim == "noul":
                opts: Tuple[Tuple[str, str, str], ...] = (
                    ("Y", "yes", "نعم" if lang == "ar" else "Yes"),
                    ("N", "no", "لا" if lang == "ar" else "No"),
                )
            elif prim == "score":
                lvls = item.get("levels") or [1, 2, 3, 4, 5]
                opts = tuple((str(l), str(l), f"المستوى {l}" if lang == "ar" else f"Level {l}") for l in lvls)
            elif isinstance(item.get("options"), list):
                opts = tuple((o["token"], o["key"], o["description"]) for o in item["options"])
            else:
                raw_opts = item.get("options") or {}
                opts = tuple((CANONICAL_ALPHA_62[i], k, str(d)) for i, (k, d) in enumerate(raw_opts.items()))

            out.append(
                {
                    "id": str(item["id"]),
                    "primitive": prim,
                    "language": lang,
                    "prompt": compile_prompt_text(
                        language=lang,
                        question_id="q",
                        domain=None,
                        context_text=str(ctx_raw),
                        instructions=str(item["instructions"]),
                        options=opts,
                        template_format=template_format,
                    ),
                    "allowed_tokens": [t for t, _, _ in opts],
                }
            )
            continue

        if isinstance(item.get("prompt"), str) and isinstance(item.get("allowed_tokens"), list):
            out.append(
                {
                    "id": str(item.get("id", f"item-{len(out)}")),
                    "primitive": str(item.get("primitive", "choice")),
                    "language": str(item.get("language", "en")),
                    "prompt": item["prompt"],
                    "allowed_tokens": list(item["allowed_tokens"]),
                }
            )
    return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _softmax_probs(logits: Sequence[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def _symmetric_kl(p: Sequence[float], q: Sequence[float], eps: float = 1e-12) -> float:
    kl_pq = sum(pi * math.log(max(pi, eps) / max(qi, eps)) for pi, qi in zip(p, q) if pi > 0.0)
    kl_qp = sum(qi * math.log(max(qi, eps) / max(pi, eps)) for pi, qi in zip(p, q) if qi > 0.0)
    return max(kl_pq, kl_qp)


def verify_synthetic_preflight(
    *,
    tmp_dir: Optional[Path] = None,
    max_kl: float = 1e-4,
    max_abs_logit_diff: float = 1e-2,
) -> Dict[str, Any]:
    """
    $0 CPU-only Wave 3.3 pre-flight parity verifier for full-depth E4B (42/42) and 12B (48/48)
    with GGML_TYPE_F16 GGUF LoRA, shared-KV (blk.24..41 on E4B), and k_eq_v topology.
    """
    import random
    import tempfile

    specs = [
        {
            "variant": "e4b_42_42",
            "modelName": "google/gemma-4-E4B-it",
            "numLayers": 42,
            "sharedKvLayers": 18,
            "kEqVStride": 6,
            "expectedTargets": 254,
            "expectedTensors": 508,
            "hiddenSize": 32,
            "qDim": 32,
            "kvDim": 16,
            "intermediateSize": 64,
            "rank": 4,
            "alpha": 8.0,
        },
        {
            "variant": "12b_48_48",
            "modelName": "google/gemma-4-12b-it",
            "numLayers": 48,
            "sharedKvLayers": 0,
            "kEqVStride": 6,
            "expectedTargets": 328,
            "expectedTensors": 656,
            "hiddenSize": 32,
            "qDim": 32,
            "kvDim": 16,
            "intermediateSize": 64,
            "rank": 4,
            "alpha": 8.0,
        },
    ]

    def run_inside(work_dir: Path) -> Dict[str, Any]:
        rng = random.Random(20261126)
        reports: List[Dict[str, Any]] = []
        for sp in specs:
            num_layers = int(sp["numLayers"])
            shared_kv = int(sp["sharedKvLayers"])
            stride = int(sp["kEqVStride"])
            rank = int(sp["rank"])
            alpha = float(sp["alpha"])
            scale = alpha / float(rank)

            gguf_path = work_dir / f"{sp['variant']}-f16.gguf"
            summary = create_synthetic_lora(
                out_path=gguf_path,
                architecture="gemma4",
                model_name=f"J-Decision {sp['variant']} PreFlight",
                base_model_name=str(sp["modelName"]),
                base_model_organization="Google",
                num_layers=num_layers,
                top_k=num_layers,
                hidden_size=int(sp["hiddenSize"]),
                q_dim=int(sp["qDim"]),
                kv_dim=int(sp["kvDim"]),
                intermediate_size=int(sp["intermediateSize"]),
                rank=rank,
                alpha=alpha,
                scale=0.05,
                seed=20261126,
                dtype="f16",
                shared_kv_layers=shared_kv,
                k_eq_v_stride=stride,
            )

            meta, tensors = read_gguf_lora_tensors(gguf_path)
            if int(summary["tensorCount"]) != int(sp["expectedTensors"]):
                raise AssertionError(
                    f"{sp['variant']}: expected {sp['expectedTensors']} tensors, got {summary['tensorCount']}"
                )
            if len(tensors) != int(sp["expectedTensors"]):
                raise AssertionError(f"{sp['variant']}: readback tensor count mismatch")

            # Verify F16 GGML type & zero stray attn_k / attn_v on shared-KV / k_eq_v layers
            n_kv_from_start = num_layers - shared_kv
            for t_name, t_info in tensors.items():
                if t_info["ggmlType"] != GGML_TYPE_F16:
                    raise AssertionError(f"{t_name}: expected GGML_TYPE_F16, got {t_info['ggmlType']}")
                parts = t_name.split(".")
                l_idx = int(parts[1])
                proj = parts[2]
                if l_idx >= n_kv_from_start and proj in ("attn_k", "attn_v"):
                    raise AssertionError(f"{sp['variant']}: stray {proj} on shared-KV layer {l_idx}")
                if stride > 0 and (l_idx % stride == stride - 1) and proj == "attn_v":
                    raise AssertionError(f"{sp['variant']}: stray attn_v on k_eq_v layer {l_idx}")

            # Verify numerical forward parity (exact F32 reference vs F16 GGUF LoRA delta + softmax KL)
            # Re-simulate exact F32 matrices with identical RNG seed and compare against F16 GGUF readback
            ref_rng = random.Random(20261126)
            proj_shapes = {
                "attn_q": (int(sp["hiddenSize"]), int(sp["qDim"])),
                "attn_k": (int(sp["hiddenSize"]), int(sp["kvDim"])),
                "attn_v": (int(sp["hiddenSize"]), int(sp["kvDim"])),
                "attn_output": (int(sp["qDim"]), int(sp["hiddenSize"])),
                "ffn_gate": (int(sp["hiddenSize"]), int(sp["intermediateSize"])),
                "ffn_up": (int(sp["hiddenSize"]), int(sp["intermediateSize"])),
                "ffn_down": (int(sp["intermediateSize"]), int(sp["hiddenSize"])),
            }
            max_diff = 0.0
            max_layer_kl = 0.0
            layers_checked = 0
            x_in_cache: Dict[int, List[float]] = {}
            head_w = [[rng.gauss(0.0, 0.35) for _ in range(int(sp["hiddenSize"]))] for _ in range(4)]

            for l_idx in range(num_layers):
                has_kv = l_idx < n_kv_from_start
                is_k_eq_v = stride > 0 and ((l_idx % stride) == (stride - 1))
                for proj_name, (in_d, out_d) in proj_shapes.items():
                    if not has_kv and proj_name in ("attn_k", "attn_v"):
                        continue
                    if is_k_eq_v and proj_name == "attn_v":
                        continue
                    a_ref = [[ref_rng.gauss(0.0, 1.0 / math.sqrt(in_d)) for _ in range(in_d)] for _ in range(rank)]
                    b_ref = [[ref_rng.gauss(0.0, 0.05) for _ in range(rank)] for _ in range(out_d)]

                    a_gguf = tensors[f"blk.{l_idx}.{proj_name}.weight.lora_a"]["valuesF32"]
                    b_gguf = tensors[f"blk.{l_idx}.{proj_name}.weight.lora_b"]["valuesF32"]
                    if in_d not in x_in_cache:
                        x_in_cache[in_d] = [rng.gauss(0.0, 0.5) for _ in range(in_d)]
                    x_vec = x_in_cache[in_d]

                    # Reference F32 delta: scale * (B @ (A @ x))
                    ax_ref = [sum(a_ref[r][c] * x_vec[c] for c in range(in_d)) for r in range(rank)]
                    y_ref = [scale * sum(b_ref[o][r] * ax_ref[r] for r in range(rank)) for o in range(out_d)]

                    # GGUF F16 readback delta
                    ax_gguf = [sum(a_gguf[r * in_d + c] * x_vec[c] for c in range(in_d)) for r in range(rank)]
                    y_gguf = [scale * sum(b_gguf[o * rank + r] * ax_gguf[r] for r in range(rank)) for o in range(out_d)]

                    diff = max(abs(yr - yg) for yr, yg in zip(y_ref, y_gguf))
                    if diff > max_diff:
                        max_diff = diff

                    if out_d == int(sp["hiddenSize"]):
                        logits_ref = [sum(head_w[k][j] * y_ref[j] for j in range(out_d)) for k in range(4)]
                        logits_gguf = [sum(head_w[k][j] * y_gguf[j] for j in range(out_d)) for k in range(4)]
                        kl = _symmetric_kl(_softmax_probs(logits_ref), _softmax_probs(logits_gguf))
                        if kl > max_layer_kl:
                            max_layer_kl = kl
                    layers_checked += 1

            if max_diff > max_abs_logit_diff or max_layer_kl > max_kl:
                raise AssertionError(
                    f"{sp['variant']} F16 parity failed: maxAbsDiff={max_diff:.6f}, maxKl={max_layer_kl:.6f}"
                )

            reports.append(
                {
                    "variant": sp["variant"],
                    "status": "PARITY_PASS",
                    "dtype": "f16",
                    "numLayers": num_layers,
                    "sharedKvLayers": shared_kv,
                    "targetModules": int(sp["expectedTargets"]),
                    "tensorCount": int(sp["expectedTensors"]),
                    "byteLength": summary["byteLength"],
                    "checkedModules": layers_checked,
                    "maxAbsDiff": round(max_diff, 8),
                    "maxKl": round(max_layer_kl, 10),
                    "sha256": summary["sha256"],
                }
            )
        return {"schemaVersion": 1, "status": "PARITY_PASS", "preflightVariants": reports}

    if tmp_dir is not None:
        return run_inside(tmp_dir)
    with tempfile.TemporaryDirectory() as td:
        return run_inside(Path(td))


def _verify_hf_adapter_matches_gguf(hf_adapter_dir: Path, gguf_lora_path: Path) -> Dict[str, Any]:
    """Cross-check HF PEFT adapter weights (safetensors/bin) against exported GGUF LoRA tensors."""
    _, gguf_tensors = read_gguf_lora_tensors(gguf_lora_path)
    sf_path = hf_adapter_dir / "adapter_model.safetensors"
    bin_path = hf_adapter_dir / "adapter_model.bin"
    if sf_path.exists():
        from safetensors.torch import load_file  # type: ignore

        hf_state = load_file(str(sf_path), device="cpu")
    elif bin_path.exists():
        import torch

        hf_state = torch.load(bin_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No adapter_model.safetensors or adapter_model.bin found in {hf_adapter_dir}")

    import re

    proj_map = {
        "q_proj": "attn_q",
        "k_proj": "attn_k",
        "v_proj": "attn_v",
        "o_proj": "attn_output",
        "gate_proj": "ffn_gate",
        "up_proj": "ffn_up",
        "down_proj": "ffn_down",
    }
    pat = re.compile(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_(A|B)(?:\.default)?\.weight$")
    matched = 0
    max_abs = 0.0
    for key, tensor in hf_state.items():
        if "vision_tower" in key or "audio_tower" in key:
            continue
        m = pat.search(key)
        if not m:
            continue
        l_idx, hf_proj, side = int(m.group(1)), m.group(2), m.group(3)
        g_proj = proj_map.get(hf_proj)
        if not g_proj:
            continue
        g_name = f"blk.{l_idx}.{g_proj}.weight.lora_{side.lower()}"
        if g_name not in gguf_tensors:
            raise AssertionError(f"HF PEFT tensor {key} missing in GGUF LoRA ({g_name})")
        hf_flat = tensor.detach().cpu().float().contiguous().view(-1).tolist()
        g_vals = gguf_tensors[g_name]["valuesF32"]
        if len(hf_flat) != len(g_vals):
            raise AssertionError(f"Length mismatch for {g_name}: HF={len(hf_flat)} vs GGUF={len(g_vals)}")
        diff = max(abs(a - b) for a, b in zip(hf_flat, g_vals))
        max_abs = max(max_abs, diff)
        matched += 1
    if matched == 0:
        raise AssertionError("No HF PEFT LoRA tensors matched against GGUF LoRA.")
    if max_abs > 1e-2:
        raise AssertionError(f"HF PEFT <-> GGUF LoRA weight mismatch: maxAbsDiff={max_abs:.6f}")
    return {"matchedTensors": matched, "maxAbsWeightDiff": round(max_abs, 8)}


def _build_long_context_probes(
    *,
    socket_path: Optional[Path],
    url: Optional[str],
    lengths: Sequence[int],
    template_format: str,
) -> List[Dict[str, Any]]:
    probes: List[Dict[str, Any]] = []
    for target_tokens in lengths:
        for lang in ("en", "ar"):
            if lang == "ar":
                base_sentence = (
                    "مذكرة تدقيق الحوكمة تؤكد الالتزام بضوابط حماية البيانات المحلية "
                    "مع تقييد الوصول عبر مقبس آمن وفحص جميع متطلبات الإقامة. "
                )
                question_inst = "هل تستوفي المذكرة ضوابط الإقامة والتدقيق؟"
                opts = [("Y", "yes", "نعم"), ("N", "no", "لا")]
                key_fact = "تنص الفقرة الختامية على حفظ المفاتيح محليًا دون نقل خارجي."
            else:
                base_sentence = (
                    "Governance audit log verifies domestic UDS binding at mode 0660 with SHA-256 "
                    "manifest pinning and strict zero external telemetry egress locally. "
                )
                question_inst = "Does the log confirm compliant sovereign local operation?"
                opts = [("Y", "yes", "Yes"), ("N", "no", "No")]
                key_fact = "Closing addendum confirms all national IDs were redacted via pii_ref digests."

            def _make(reps: int) -> str:
                ctx = f"{(base_sentence * max(1, reps)).strip()}\n{key_fact}"
                return compile_prompt_text(
                    language=lang,
                    question_id="q",
                    domain=None,
                    context_text=ctx,
                    instructions=question_inst,
                    options=opts,
                    template_format=template_format,
                )

            def _tok_len(p_txt: str) -> int:
                resp = _post_json(
                    socket_path=socket_path,
                    url=url,
                    endpoint="/tokenize",
                    payload={"content": p_txt, "add_special": True},
                )
                return len(resp.get("tokens", []))

            lo, hi = 1, max(2, int(target_tokens) // 12 + 12)
            best_p = _make(1)
            best_diff = abs(_tok_len(best_p) - int(target_tokens))
            while lo <= hi:
                mid = (lo + hi) // 2
                cand = _make(mid)
                n_tok = _tok_len(cand)
                diff = abs(n_tok - int(target_tokens))
                if diff < best_diff:
                    best_diff = diff
                    best_p = cand
                if n_tok < int(target_tokens):
                    lo = mid + 1
                elif n_tok > int(target_tokens):
                    hi = mid - 1
                else:
                    break

            probes.append(
                {
                    "id": f"longctx-{lang}-T{int(target_tokens)}",
                    "language": lang,
                    "primitive": "noul",
                    "prompt": best_p,
                    "allowed_tokens": [t for t, _, _ in opts],
                }
            )
    return probes


def _extract_decisions_probs(resp: Dict[str, Any], allowed_tokens: Sequence[str]) -> List[float]:
    results = resp.get("results")
    if not isinstance(results, list) or not results:
        raise RuntimeError("ERR_MISSING_TOKEN_PROBS: /v1/decisions response missing results array")
    item0 = results[0]
    if isinstance(item0.get("probabilities"), list) and len(item0["probabilities"]) == len(allowed_tokens):
        return [float(x) for x in item0["probabilities"]]
    if isinstance(item0.get("raw_logits"), list) and len(item0["raw_logits"]) == len(allowed_tokens):
        return _softmax_probs([float(x) for x in item0["raw_logits"]])
    raise RuntimeError("ERR_MISSING_TOKEN_PROBS: /v1/decisions response omitted probabilities/raw_logits")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Verify PyTorch vs llama.cpp decision probability parity (KL <= 0.02).")
    parser.add_argument("--verify-synthetic-preflight", action="store_true", help="Run $0 CPU F16 E4B (42/42) + 12B (48/48) k_eq_v parity preflight")
    parser.add_argument("--verify-hf-gguf-only", action="store_true", help="Verify HF PEFT safetensors/bin weights match exported GGUF LoRA without loading base model")
    parser.add_argument("--base-model", type=Path, default=None, help="Local base GGUF path")
    parser.add_argument("--hf-base-model", type=Path, default=None, help="Optional local HF base model dir for offline config verification")
    parser.add_argument("--lora", type=Path, default=None, help="Optional GGUF v3 LoRA adapter path")
    parser.add_argument("--hf-adapter-dir", type=Path, default=None, help="Optional HF PEFT LoRA adapter dir to cross-check against --lora")
    parser.add_argument("--socket-path", type=Path, default=None, help="llama-server Mode 0660 UDS socket path")
    parser.add_argument("--url", type=str, default=None, help="Loopback llama-server HTTP URL")
    parser.add_argument("--endpoint", choices=["completion", "decisions"], default="completion", help="llama-server scoring endpoint to compare")
    parser.add_argument("--long-context-lengths", nargs="*", type=int, default=None, help="Optional target token lengths (e.g. 128 1024 2048 4096) for EN/AR SWA parity")
    parser.add_argument("--prompts-jsonl", type=Path, default=None, help="Optional prompts/eval JSONL file")
    parser.add_argument("--max-prompts", type=int, default=24)
    parser.add_argument("--prompt-template", choices=["raw", "chatml", "gemma_turn", "k2_horizon"], default="raw")
    parser.add_argument("--rope-style", choices=["auto", "neox", "norm"], default="auto")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    parser.add_argument("--compute-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--max-kl", type=float, default=0.02)
    parser.add_argument("--receipt", type=Path, default=None, help="Optional parity receipt JSON path")
    args = parser.parse_args(argv)

    if args.verify_synthetic_preflight:
        preflight = verify_synthetic_preflight()
        if args.receipt is not None:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(json.dumps(preflight, indent=2) + "\n", encoding="utf-8")
            r_sha = _sha256_file(args.receipt)
            Path(f"{args.receipt}.sha256").write_text(f"{r_sha}  {args.receipt.name}\n", encoding="utf-8")
        print(json.dumps(preflight, indent=2))
        return 0

    if args.verify_hf_gguf_only:
        if args.hf_adapter_dir is None or args.lora is None:
            parser.error("--verify-hf-gguf-only requires --hf-adapter-dir and --lora")
        wt_res = _verify_hf_adapter_matches_gguf(args.hf_adapter_dir, args.lora)
        receipt = {
            "schemaVersion": 1,
            "status": "PARITY_PASS",
            "mode": "hf_peft_to_gguf_weights",
            "loraFileName": args.lora.name,
            "loraSha256": _sha256_file(args.lora),
            **wt_res,
        }
        if args.receipt is not None:
            args.receipt.parent.mkdir(parents=True, exist_ok=True)
            args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            r_sha = _sha256_file(args.receipt)
            Path(f"{args.receipt}.sha256").write_text(f"{r_sha}  {args.receipt.name}\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0

    if args.base_model is None:
        parser.error("--base-model is required unless --verify-synthetic-preflight is specified")

    if args.hf_adapter_dir is not None and args.lora is not None:
        _verify_hf_adapter_matches_gguf(args.hf_adapter_dir, args.lora)

    import torch
    import torch.nn.functional as F
    from gguf_models_torch import load_gguf_model  # noqa: E402

    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    comp_dtype = torch.float32 if args.compute_dtype == "float32" else torch.bfloat16

    model = load_gguf_model(
        args.base_model,
        top_k=0,
        lora_rank=0,
        frozen_prefix_mode="cpu" if dev.type == "cpu" else "gpu",
        device=dev,
        rope_style=None if args.rope_style == "auto" else args.rope_style,
        gradient_checkpointing=False,
        compute_dtype=comp_dtype,
    )
    lora_sha256: Optional[str] = None
    lora_load_info: Optional[Dict[str, Any]] = None
    if args.lora is not None:
        lora_sha256 = _sha256_file(args.lora)
        lora_load_info = model.load_lora_gguf(args.lora)
    model.eval()

    hf_base_check: Optional[Dict[str, Any]] = None
    if args.hf_base_model is not None:
        cfg_file = args.hf_base_model / "config.json"
        if not cfg_file.exists():
            raise FileNotFoundError(f"Offline --hf-base-model config.json missing: {cfg_file.name}")
        hf_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        txt_cfg = hf_cfg.get("text_config") if isinstance(hf_cfg.get("text_config"), dict) else hf_cfg
        hf_base_check = {
            "exists": True,
            "modelType": hf_cfg.get("model_type"),
            "numHiddenLayers": txt_cfg.get("num_hidden_layers"),
            "vocabSize": txt_cfg.get("vocab_size"),
        }

    prompts = (
        _load_prompts_from_jsonl(args.prompts_jsonl, args.max_prompts, args.prompt_template)
        if args.prompts_jsonl is not None
        else _builtin_bilingual_probes(args.prompt_template)[: args.max_prompts]
    )
    if args.long_context_lengths:
        prompts.extend(
            _build_long_context_probes(
                socket_path=args.socket_path,
                url=args.url,
                lengths=args.long_context_lengths,
                template_format=args.prompt_template,
            )
        )

    tok_exact = 0
    top1_agree = 0
    kl_forward_list: List[float] = []
    kl_reverse_list: List[float] = []
    max_l1_list: List[float] = []
    details: List[Dict[str, Any]] = []

    with torch.no_grad():
        for probe in prompts:
            prompt_text = probe["prompt"]
            allowed_tokens = probe["allowed_tokens"]

            # 1. Exact tokenizer check vs llama-server /tokenize
            tok_resp = _post_json(
                socket_path=args.socket_path,
                url=args.url,
                endpoint="/tokenize",
                payload={"content": prompt_text, "add_special": True},
            )
            llama_ids = [int(x) for x in tok_resp.get("tokens", [])]
            torch_ids = model.tokenizer.encode(prompt_text)
            is_tok_match = (llama_ids == torch_ids)
            if is_tok_match:
                tok_exact += 1

            # 2. Grammar-constrained /completion OR /v1/decisions probabilities from llama-server
            if args.endpoint == "decisions":
                split_idx = prompt_text.find("[Question:")
                if split_idx < 0:
                    split_idx = prompt_text.find("[السؤال:")
                prefix = prompt_text[:split_idx] if split_idx > 0 else ""
                suffix = prompt_text[split_idx:] if split_idx > 0 else prompt_text
                dec_resp = _post_json(
                    socket_path=args.socket_path,
                    url=args.url,
                    endpoint="/v1/decisions",
                    payload={
                        "prefix": prefix,
                        "cache_prompt": False,
                        "return_penultimate_embedding": False,
                        "temperature": 1.0,
                        "questions": [
                            {
                                "id": f"{probe['id']}#0",
                                "suffix": suffix,
                                "target_tokens": allowed_tokens,
                            }
                        ],
                    },
                )
                p_llama = _extract_decisions_probs(dec_resp, allowed_tokens)
            else:
                comp_resp = _post_json(
                    socket_path=args.socket_path,
                    url=args.url,
                    endpoint="/completion",
                    payload={
                        "prompt": prompt_text,
                        "n_predict": 1,
                        "grammar": _build_gbnf_grammar(allowed_tokens),
                        "post_sampling_probs": True,
                        "temperature": 1.0,
                        "top_k": 0,
                        "top_p": 1.0,
                        "min_p": 0.0,
                        "repeat_penalty": 1.0,
                        "presence_penalty": 0.0,
                        "frequency_penalty": 0.0,
                        "samplers": ["temperature"],
                        "logit_bias": [[_select_sentinel(allowed_tokens), 200.0]],
                        "cache_prompt": False,
                        "n_probs": max(len(allowed_tokens), 16),
                    },
                )
                p_llama = _extract_llama_probs(comp_resp, allowed_tokens)

            # 3. PyTorch candidate logits & probs
            inp = torch.tensor([torch_ids], dtype=torch.long)
            lp = torch.tensor([len(torch_ids) - 1], dtype=torch.long)
            cand_ids = torch.tensor([[model.tokenizer.token_to_id(t) for t in allowed_tokens]], dtype=torch.long)
            logits = model.forward_candidate_logits(inp, lp, cand_ids)[0]
            p_torch = F.softmax(logits.float(), dim=-1).cpu().tolist()

            eps = 1e-12
            kl_t_l = sum(pt * math.log(max(pt, eps) / max(pl, eps)) for pt, pl in zip(p_torch, p_llama) if pt > 0)
            kl_l_t = sum(pl * math.log(max(pl, eps) / max(pt, eps)) for pt, pl in zip(p_torch, p_llama) if pl > 0)
            max_l1 = max(abs(pt - pl) for pt, pl in zip(p_torch, p_llama))
            top_t = int(max(range(len(p_torch)), key=lambda i: p_torch[i]))
            top_l = int(max(range(len(p_llama)), key=lambda i: p_llama[i]))
            if top_t == top_l:
                top1_agree += 1

            kl_forward_list.append(kl_t_l)
            kl_reverse_list.append(kl_l_t)
            max_l1_list.append(max_l1)
            details.append(
                {
                    "id": probe["id"],
                    "language": probe["language"],
                    "primitive": probe["primitive"],
                    "tokenCount": len(torch_ids),
                    "tokenizerExactMatch": is_tok_match,
                    "klTorchToLlama": round(kl_t_l, 6),
                    "klLlamaToTorch": round(kl_l_t, 6),
                    "maxAbsProbDiff": round(max_l1, 6),
                    "top1Agree": top_t == top_l,
                    "pTorch": [round(v, 5) for v in p_torch],
                    "pLlama": [round(v, 5) for v in p_llama],
                }
            )

    n = max(1, len(prompts))
    tok_match_rate = tok_exact / float(n)
    max_kl = max(max(kl_forward_list), max(kl_reverse_list))
    mean_kl = (sum(kl_forward_list) + sum(kl_reverse_list)) / (2.0 * float(n))
    top1_rate = top1_agree / float(n)

    passed = (tok_match_rate == 1.0) and (max_kl <= args.max_kl)
    receipt = {
        "schemaVersion": 1,
        "status": "PARITY_PASS" if passed else "PARITY_FAIL",
        "modelName": model.cfg.model_name,
        "architecture": model.cfg.architecture,
        "baseModelFileName": args.base_model.name,
        "baseModelSha256": model.base_model_sha256,
        "loraFileName": args.lora.name if args.lora else None,
        "loraSha256": lora_sha256,
        "loraLoadInfo": lora_load_info,
        "ropeStyle": model.rope_style,
        "endpoint": args.endpoint,
        "hfBaseModelCheck": hf_base_check,
        "promptTemplate": args.prompt_template,
        "promptCount": len(prompts),
        "tokenizerExactMatchRate": round(tok_match_rate, 6),
        "top1AgreementRate": round(top1_rate, 6),
        "meanKl": round(mean_kl, 6),
        "maxKl": round(max_kl, 6),
        "maxKlThreshold": args.max_kl,
        "maxAbsProbDiff": round(max(max_l1_list), 6),
        "prompts": details,
    }

    if args.receipt is not None:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        r_sha = _sha256_file(args.receipt)
        Path(f"{args.receipt}.sha256").write_text(f"{r_sha}  {args.receipt.name}\n", encoding="utf-8")

    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
