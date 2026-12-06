/**
 * Behavioral & Numerical CPU Verification Suite for Wave 2.4A Training Hardening (`Rule T`)
 *
 * Strictly executes with `CUDA_VISIBLE_DEVICES=""` and `device="cpu"` (0 MiB GPU VRAM).
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it, type TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  computeCanonicalSha256,
  fitStratifiedTemperatureCalibrator,
  inspectGgufHeaderFile,
  verifyModelFileProvenance,
  type CalibrationSample,
} from '../../../packages/core/dist/index.js';
import { extractStageTag } from '../generate-ledger.ts';
import { detectFiveGramOverlap } from '../schema.ts';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const TRAINING_DIR = path.join(REPO_ROOT, 'training');
const VENV_PYTHON = process.env.J_DECISION_LIVE_PYTHON ?? '';

const CPU_ENV: NodeJS.ProcessEnv = {
  ...process.env,
  CUDA_VISIBLE_DEVICES: '',
};

function runCpuVenvPython(t: TestContext, pythonCode: string): string | null {
  if (VENV_PYTHON.trim().length === 0 || !fs.existsSync(VENV_PYTHON)) {
    t.skip('Set J_DECISION_LIVE_PYTHON to run optional PyTorch/GGUF training harness test');
    return null;
  }
  return execFileSync(VENV_PYTHON, ['-c', pythonCode], {
    cwd: REPO_ROOT,
    env: CPU_ENV,
    encoding: 'utf8',
  });
}

describe('Wave 2.4A Training Hardening, Multi-Arch Parity, EWC & v2 Corpus', () => {
  it('1. verifies gguf_lora_io.py base_model_organization (IFM/Google/IBM) passes verifyModelFileProvenance', async () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-lora-org-'));
    try {
      const cases: ReadonlyArray<{ arch: string; expectedOrg: string; baseName: string }> = [
        { arch: 'k2-horizon', expectedOrg: 'IFM', baseName: 'IFM/Jais-3-0.9B' },
        { arch: 'gemma4', expectedOrg: 'Google', baseName: 'google/gemma-4-E4B-it' },
        { arch: 'granite', expectedOrg: 'IBM', baseName: 'ibm-granite/granite-4.0-micro' },
      ];

      for (const tc of cases) {
        const outPath = path.join(tmpDir, `adapter-${tc.arch}.gguf`);
        const rawOut = execFileSync(
          'python3',
          [
            path.join(TRAINING_DIR, 'gguf_lora_io.py'),
            '--write-synthetic',
            outPath,
            '--architecture',
            tc.arch,
            '--base-model-name',
            tc.baseName,
            '--model-name',
            `j-decision-test-${tc.arch}`,
            '--num-layers',
            '4',
            '--top-k',
            '2',
            '--hidden-size',
            '16',
            '--q-dim',
            '16',
            '--kv-dim',
            '8',
            '--intermediate-size',
            '32',
            '--rank',
            '2',
          ],
          { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
        );
        const info = JSON.parse(rawOut) as { version: number; tensorCount: number; sha256: string };
        assert.equal(info.version, 3);
        assert.ok(info.tensorCount > 0);
        assert.equal(info.sha256.length, 64);

        const header = await inspectGgufHeaderFile(outPath);
        assert.equal(header.valid, true);
        assert.equal(header.metadata['general.base_model.0.organization'], tc.expectedOrg);
        assert.equal(header.metadata['general.author'], 'J-Tech (Saudi Arabia)');
        assert.equal(header.metadata['general.organization'], 'J-Tech');
        assert.equal(header.metadata['general.license'], 'apache-2.0');

        const report = await verifyModelFileProvenance(outPath);
        assert.equal(report.trusted, true);
        assert.equal(report.gateJAllowlisted, true);
        assert.equal(report.prcFlagged, false);
      }

      // Explicit override check
      const overridePath = path.join(tmpDir, 'adapter-custom-org.gguf');
      execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'gguf_lora_io.py'),
          '--write-synthetic',
          overridePath,
          '--architecture',
          'granite',
          '--base-model-organization',
          'IBM-Verified',
          '--num-layers',
          '2',
          '--top-k',
          '1',
          '--hidden-size',
          '16',
          '--q-dim',
          '16',
          '--kv-dim',
          '8',
          '--intermediate-size',
          '32',
          '--rank',
          '2',
        ],
        { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
      );
      const overrideHeader = await inspectGgufHeaderFile(overridePath);
      assert.equal(overrideHeader.metadata['general.base_model.0.organization'], 'IBM-Verified');
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('2. dynamically dequantizes Q8_0, Q4_0, and real Q6_K tensors via LazyGGUFEmbeddingTable & dequantize_gguf_tensor', (t) => {
    const realE4bPath = process.env.J_DECISION_LIVE_MODEL ?? '';
    const script = [
      'import json, sys, tempfile',
      'from pathlib import Path',
      'import gguf, numpy as np, torch',
      `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
      'import gguf_models_torch as gmt',
      'rng = np.random.default_rng(13)',
      'diffs = {}',
      'with tempfile.TemporaryDirectory() as td:',
      '    p = Path(td) / "quants.gguf"',
      '    w = gguf.GGUFWriter(str(p), "k2-horizon")',
      '    mat_q8 = rng.standard_normal((8, 64)).astype(np.float32)',
      '    mat_q4 = rng.standard_normal((6, 64)).astype(np.float32)',
      '    q8_bytes = gguf.quants.quantize(mat_q8, gguf.GGMLQuantizationType.Q8_0)',
      '    q4_bytes = gguf.quants.quantize(mat_q4, gguf.GGMLQuantizationType.Q4_0)',
      '    w.add_tensor("tok_q8.weight", q8_bytes, raw_dtype=gguf.GGMLQuantizationType.Q8_0)',
      '    w.add_tensor("tok_q4.weight", q4_bytes, raw_dtype=gguf.GGMLQuantizationType.Q4_0)',
      '    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()',
      '    r = gguf.GGUFReader(str(p), mode="r")',
      '    t_q8 = next(x for x in r.tensors if x.name == "tok_q8.weight")',
      '    t_q4 = next(x for x in r.tensors if x.name == "tok_q4.weight")',
      '    # Check dequantize_gguf_tensor dynamic type dispatch',
      '    full_q8 = gmt.dequantize_gguf_tensor(t_q8, dtype=torch.float32).numpy()',
      '    ref_full_q8 = gguf.quants.dequantize(t_q8.data, t_q8.tensor_type)',
      '    diffs["full_q8"] = float(np.max(np.abs(full_q8 - ref_full_q8)))',
      '    # Check LazyGGUFEmbeddingTable Q8_0 and Q4_0',
      '    lazy_q8 = gmt.LazyGGUFEmbeddingTable(t_q8, name="tok_q8.weight")',
      '    lazy_q4 = gmt.LazyGGUFEmbeddingTable(t_q4, name="tok_q4.weight")',
      '    ids8 = [5, 0, 5, 3]',
      '    ids4 = [4, 1, 2]',
      '    got8 = lazy_q8.lookup_rows(ids8, dtype=torch.float32).numpy()',
      '    ref8 = gguf.quants.dequantize(t_q8.data[ids8], t_q8.tensor_type)',
      '    diffs["lazy_q8"] = float(np.max(np.abs(got8 - ref8)))',
      '    got4 = lazy_q4.lookup_rows(torch.tensor(ids4), dtype=torch.float32).numpy()',
      '    ref4 = gguf.quants.dequantize(t_q4.data[ids4], t_q4.tensor_type)',
      '    diffs["lazy_q4"] = float(np.max(np.abs(got4 - ref4)))',
      `real_p_str = ${JSON.stringify(realE4bPath)}`,
      'if bool(real_p_str) and Path(real_p_str).is_file():',
      '    rr = gguf.GGUFReader(real_p_str, mode="r")',
      '    t_emb = next(x for x in rr.tensors if x.name == "token_embd.weight")',
      '    lazy_real = gmt.LazyGGUFEmbeddingTable(t_emb)',
      '    test_ids = [0, 2, 105, 106, 100, 101]',
      '    got_r = lazy_real.lookup_rows(torch.tensor(test_ids), dtype=torch.float32).numpy()',
      '    ref_r = gguf.quants.dequantize(t_emb.data[test_ids], t_emb.tensor_type)',
      '    diffs["real_q6_k"] = float(np.max(np.abs(got_r - ref_r)))',
      'print(json.dumps(diffs))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const diffs = JSON.parse(out) as Record<string, number>;
    for (const [k, v] of Object.entries(diffs)) {
      assert.equal(v, 0.0, `Expected exact 0.0 diff for ${k}, got ${v}`);
    }
  });

  it('3. verifies Gemma4GGUFModel E4B (top_k<=shared_kv, missing attn_k/v skip, PLE, softcap, dropout) & 12B k_eq_v on CPU', (t) => {
    const script = [
      'import json, sys, tempfile',
      'from pathlib import Path',
      'import gguf, numpy as np, torch',
      `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
      'import gguf_models_torch as gmt',
      'rng = np.random.default_rng(19)',
      'def add_f32(wr, name, shape, val=None):',
      '    arr = (rng.standard_normal(shape).astype(np.float32) * 0.05) if val is None else val',
      '    wr.add_tensor(name, arr)',
      'with tempfile.TemporaryDirectory() as td:',
      '    td_p = Path(td)',
      '    H, D_k, D_v, FFN, V, PLE = 16, 8, 16, 32, 32, 8',
      '    n_layer, shared_kv = 4, 2',
      '    swa_pat = [True, False, True, False]',
      '    rf = np.concatenate([np.ones(D_v // 4, dtype=np.float32), np.full(D_v // 4, 1e30, dtype=np.float32)])',
      '    e4b_p = td_p / "e4b.gguf"',
      '    w = gguf.GGUFWriter(str(e4b_p), "gemma4")',
      '    w.add_string("general.name", "google/gemma-4-tiny-e4b")',
      '    w.add_string("general.license", "apache-2.0")',
      '    w.add_string("general.base_model.0.organization", "Google")',
      '    w.add_uint32("gemma4.block_count", n_layer)',
      '    w.add_uint32("gemma4.embedding_length", H)',
      '    w.add_uint32("gemma4.feed_forward_length", FFN)',
      '    w.add_uint32("gemma4.attention.head_count", 2)',
      '    w.add_uint32("gemma4.attention.head_count_kv", 1)',
      '    w.add_uint32("gemma4.attention.key_length", D_v)',
      '    w.add_uint32("gemma4.attention.value_length", D_v)',
      '    w.add_uint32("gemma4.attention.key_length_swa", D_k)',
      '    w.add_uint32("gemma4.attention.value_length_swa", D_k)',
      '    w.add_uint32("gemma4.attention.sliding_window", 4)',
      '    w.add_array("gemma4.attention.sliding_window_pattern", swa_pat)',
      '    w.add_uint32("gemma4.attention.shared_kv_layers", shared_kv)',
      '    w.add_uint32("gemma4.embedding_length_per_layer_input", PLE)',
      '    w.add_float32("gemma4.final_logit_softcapping", 30.0)',
      '    w.add_float32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)',
      '    w.add_float32("gemma4.rope.freq_base", 1000000.0)',
      '    w.add_float32("gemma4.rope.freq_base_swa", 10000.0)',
      '    w.add_uint32("gemma4.rope.dimension_count", D_v)',
      '    w.add_uint32("gemma4.rope.dimension_count_swa", D_k)',
      '    w.add_array("tokenizer.ggml.tokens", ["<pad>", "<eos>", "<bos>"] + [f"t{i}" for i in range(V - 3)])',
      '    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3))',
      '    add_f32(w, "token_embd.weight", (V, H))',
      '    add_f32(w, "per_layer_token_embd.weight", (V, n_layer * PLE))',
      '    add_f32(w, "per_layer_model_proj.weight", (n_layer * PLE, H))',
      '    add_f32(w, "per_layer_proj_norm.weight", (PLE,))',
      '    add_f32(w, "output_norm.weight", (H,))',
      '    add_f32(w, "rope_freqs.weight", (D_v // 2,), val=rf)',
      '    for l in range(n_layer):',
      '        hd = D_k if swa_pat[l] else D_v',
      '        add_f32(w, f"blk.{l}.attn_norm.weight", (H,))',
      '        add_f32(w, f"blk.{l}.attn_q.weight", (2 * hd, H))',
      '        add_f32(w, f"blk.{l}.attn_q_norm.weight", (hd,))',
      '        if l < (n_layer - shared_kv):',
      '            add_f32(w, f"blk.{l}.attn_k.weight", (hd, H))',
      '            add_f32(w, f"blk.{l}.attn_v.weight", (hd, H))',
      '            add_f32(w, f"blk.{l}.attn_k_norm.weight", (hd,))',
      '        add_f32(w, f"blk.{l}.attn_output.weight", (H, 2 * hd))',
      '        add_f32(w, f"blk.{l}.post_attention_norm.weight", (H,))',
      '        add_f32(w, f"blk.{l}.ffn_norm.weight", (H,))',
      '        add_f32(w, f"blk.{l}.ffn_gate.weight", (FFN, H))',
      '        add_f32(w, f"blk.{l}.ffn_up.weight", (FFN, H))',
      '        add_f32(w, f"blk.{l}.ffn_down.weight", (H, FFN))',
      '        add_f32(w, f"blk.{l}.post_ffw_norm.weight", (H,))',
      '        add_f32(w, f"blk.{l}.inp_gate.weight", (PLE, H))',
      '        add_f32(w, f"blk.{l}.proj.weight", (H, PLE))',
      '        add_f32(w, f"blk.{l}.post_norm.weight", (H,))',
      '        add_f32(w, f"blk.{l}.layer_output_scale.weight", (1,))',
      '    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()',
      '    m_full_e4b = gmt.load_gguf_model(e4b_p, top_k=3, lora_rank=2, device="cpu", compute_dtype=torch.float32)',
      '    m_e4b = gmt.load_gguf_model(e4b_p, top_k=2, lora_rank=2, lora_dropout=0.25, device="cpu", compute_dtype=torch.float32)',
      '    ids = torch.tensor([[2, 3, 4, 5, 6]], dtype=torch.long)',
      '    cand = torch.tensor([[7, 8, 9, 10]], dtype=torch.long)',
      '    ps_full = gmt.forward_frozen_prefix(m_full_e4b, ids)',
      '    full_e4b_logits = gmt.forward_trainable_tail(m_full_e4b, ps_full, torch.tensor([4]), cand)',
      '    ps = gmt.forward_frozen_prefix(m_e4b, ids)',
      '    e4b_logits = gmt.forward_trainable_tail(m_e4b, ps, torch.tensor([4]), cand)',
      '    full_e4b_diff = float((full_e4b_logits - e4b_logits).abs().max().item())',
      '    # Verify LoRALinear dropout variation when lora_b != 0 and training=True',
      '    lin = m_e4b.active_blocks[0].attn_q',
      '    assert lin.lora_b is not None',
      '    with torch.no_grad(): lin.lora_b.fill_(0.5)',
      '    m_e4b.train()',
      '    x_test = torch.ones((1, 8, H), dtype=torch.float32)',
      '    torch.manual_seed(1); d1 = lin(x_test)',
      '    torch.manual_seed(2); d2 = lin(x_test)',
      '    dropout_diff = float((d1 - d2).abs().max().item())',
      '    # Synthetic 12B k_eq_v full-attention block lacking attn_v',
      '    p12b = td_p / "12b.gguf"',
      '    w12 = gguf.GGUFWriter(str(p12b), "gemma4")',
      '    w12.add_string("general.name", "google/gemma-4-12b-tiny")',
      '    w12.add_string("general.license", "apache-2.0")',
      '    w12.add_string("general.base_model.0.organization", "Google")',
      '    w12.add_uint32("gemma4.block_count", 2)',
      '    w12.add_uint32("gemma4.embedding_length", H)',
      '    w12.add_uint32("gemma4.feed_forward_length", FFN)',
      '    w12.add_uint32("gemma4.attention.head_count", 2)',
      '    w12.add_uint32("gemma4.attention.head_count_kv", 1)',
      '    w12.add_uint32("gemma4.attention.key_length", D_v)',
      '    w12.add_uint32("gemma4.attention.value_length", D_v)',
      '    w12.add_uint32("gemma4.attention.key_length_swa", D_k)',
      '    w12.add_uint32("gemma4.attention.value_length_swa", D_k)',
      '    w12.add_uint32("gemma4.attention.sliding_window", 4)',
      '    w12.add_array("gemma4.attention.sliding_window_pattern", [True, False])',
      '    w12.add_uint32("gemma4.attention.shared_kv_layers", 0)',
      '    w12.add_uint32("gemma4.embedding_length_per_layer_input", 0)',
      '    w12.add_float32("gemma4.final_logit_softcapping", 30.0)',
      '    w12.add_float32("gemma4.attention.layer_norm_rms_epsilon", 1e-6)',
      '    w12.add_float32("gemma4.rope.freq_base", 1000000.0)',
      '    w12.add_float32("gemma4.rope.freq_base_swa", 10000.0)',
      '    w12.add_uint32("gemma4.rope.dimension_count", D_v)',
      '    w12.add_uint32("gemma4.rope.dimension_count_swa", D_k)',
      '    w12.add_array("tokenizer.ggml.tokens", ["<pad>", "<eos>", "<bos>"] + [f"t{i}" for i in range(V - 3)])',
      '    w12.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3))',
      '    add_f32(w12, "token_embd.weight", (V, H))',
      '    add_f32(w12, "output_norm.weight", (H,))',
      '    add_f32(w12, "rope_freqs.weight", (D_v // 2,), val=rf)',
      '    for l in range(2):',
      '        is_swa = (l == 0)',
      '        hd = D_k if is_swa else D_v',
      '        add_f32(w12, f"blk.{l}.attn_norm.weight", (H,))',
      '        add_f32(w12, f"blk.{l}.attn_q.weight", (2 * hd, H))',
      '        add_f32(w12, f"blk.{l}.attn_q_norm.weight", (hd,))',
      '        add_f32(w12, f"blk.{l}.attn_k.weight", (hd, H))',
      '        if is_swa: add_f32(w12, f"blk.{l}.attn_v.weight", (hd, H))',
      '        add_f32(w12, f"blk.{l}.attn_k_norm.weight", (hd,))',
      '        add_f32(w12, f"blk.{l}.attn_output.weight", (H, 2 * hd))',
      '        add_f32(w12, f"blk.{l}.post_attention_norm.weight", (H,))',
      '        add_f32(w12, f"blk.{l}.ffn_norm.weight", (H,))',
      '        add_f32(w12, f"blk.{l}.ffn_gate.weight", (FFN, H))',
      '        add_f32(w12, f"blk.{l}.ffn_up.weight", (FFN, H))',
      '        add_f32(w12, f"blk.{l}.ffn_down.weight", (H, FFN))',
      '        add_f32(w12, f"blk.{l}.post_ffw_norm.weight", (H,))',
      '    w12.write_header_to_file(); w12.write_kv_data_to_file(); w12.write_tensors_to_file(); w12.close()',
      '    m12 = gmt.load_gguf_model(p12b, top_k=1, lora_rank=2, device="cpu", compute_dtype=torch.float32)',
      '    out12 = m12.forward_candidate_logits(ids, torch.tensor([4]), cand)',
      '    print(json.dumps({',
      '        "fullE4bDiff": full_e4b_diff,',
      '        "fullE4bFinite": bool(torch.all(torch.isfinite(full_e4b_logits)).item()),',
      '        "e4bSkippedAttnKVOnShared": (not m_e4b.active_blocks[0].has_kv and m_e4b.active_blocks[0].attn_k is None),',
      '        "e4bMaxAbs": float(e4b_logits.abs().max().item()),',
      '        "e4bFinite": bool(torch.all(torch.isfinite(e4b_logits)).item()),',
      '        "dropoutDiff": dropout_diff,',
      '        "kEqVFullNoAttnV": bool(m12.active_blocks[0].has_kv and m12.active_blocks[0].attn_v is None),',
      '        "out12Finite": bool(torch.all(torch.isfinite(out12)).item()),',
      '    }))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      fullE4bDiff: number;
      fullE4bFinite: boolean;
      e4bSkippedAttnKVOnShared: boolean;
      e4bMaxAbs: number;
      e4bFinite: boolean;
      dropoutDiff: number;
      kEqVFullNoAttnV: boolean;
      out12Finite: boolean;
    };
    assert.equal(res.fullE4bFinite, true);
    assert.ok(res.fullE4bDiff < 1e-5, `Expected lifted top_k=3 > shared_kv=2 to match top_k=2 logits cleanly, diff=${res.fullE4bDiff}`);
    assert.equal(res.e4bSkippedAttnKVOnShared, true);
    assert.equal(res.e4bFinite, true);
    assert.ok(res.e4bMaxAbs <= 30.0 + 1e-4);
    assert.ok(res.dropoutDiff > 0.0, 'Expected LoRALinear dropout to perturb forward output in train() mode');
    assert.equal(res.kEqVFullNoAttnV, true);
    assert.equal(res.out12Finite, true);
  });

  it('4. verifies Gemma4GGUFTokenizer exact <|turn> / <|channel> special handling and real E4B GGUF header parity', (t) => {
    const realE4bPath = process.env.J_DECISION_LIVE_MODEL ?? '';
    const script = [
      'import json, sys',
      'from pathlib import Path',
      'import gguf',
      `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
      'import gguf_models_torch as gmt',
      'syn_tokens = ["<pad>", "<eos>", "<bos>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "\\n", "\\u2581u", "s", "er", "m", "od", "el", "t", "ho", "ugh", "\\u2581h", "i", "Y", "N", "user", "model", "thought"]',
      'syn_types = [3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]',
      'syn_merges = ["s er", "\\u2581u ser", "m od", "mod el"]',
      'tok_syn = gmt.Gemma4GGUFTokenizer.from_vocab_lists(tokens_list=syn_tokens, merges_raw=syn_merges, token_types=syn_types)',
      'syn_ids = tok_syn.encode("<|turn>user\\nhi<turn|>\\n<|turn>model\\n<|channel>thought\\n<channel|>")',
      'payload = {"synBos": syn_ids[0], "hasSpecialTurn": (3 in syn_ids and 4 in syn_ids and 5 in syn_ids and 6 in syn_ids)}',
      `real_p_str = ${JSON.stringify(realE4bPath)}`,
      'if bool(real_p_str) and Path(real_p_str).is_file():',
      '    r = gguf.GGUFReader(real_p_str, mode="r")',
      '    tok_real = gmt.Gemma4GGUFTokenizer(r)',
      '    real_ids = tok_real.encode("<|turn>user\\nhi<turn|>\\n<|turn>model\\n<|channel>thought\\n<channel|>")',
      '    payload["realIds"] = real_ids',
      '    payload["realTokenY"] = tok_real.token_to_id("Y")',
      '    payload["realTokenN"] = tok_real.token_to_id("N")',
      'print(json.dumps(payload))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      synBos: number;
      hasSpecialTurn: boolean;
      realIds?: number[];
      realTokenY?: number;
      realTokenN?: number;
    };
    assert.equal(res.synBos, 2);
    assert.equal(res.hasSpecialTurn, true);
    if (res.realIds !== undefined) {
      assert.equal(res.realIds[0], 2);
      for (const expectedId of [105, 106, 100, 101]) {
        assert.ok(res.realIds.includes(expectedId), `Missing Gemma 4 special ID ${expectedId}`);
      }
      assert.ok(typeof res.realTokenY === 'number' && typeof res.realTokenN === 'number');
    }
  });

  it('5. verifies GraniteGGUFModel LLAMA_ROPE_TYPE_NORM and exact muP scaling (12.0, 0.015625, 0.22, 10.0) on CPU', (t) => {
    const realGranitePath = path.join(REPO_ROOT, '.j-decision', 'models', 'granite-4.0-micro-Q4_K_M.gguf');
    const script = [
      'import json, math, sys, tempfile',
      'from pathlib import Path',
      'import gguf, numpy as np, torch, torch.nn.functional as F',
      `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
      'import gguf_models_torch as gmt',
      'rng = np.random.default_rng(29)',
      'H, D, FFN, V = 8, 4, 16, 16',
      'with tempfile.TemporaryDirectory() as td:',
      '    pg = Path(td) / "granite-ref.gguf"',
      '    w = gguf.GGUFWriter(str(pg), "granite")',
      '    w.add_string("general.name", "ibm-granite/granite-tiny")',
      '    w.add_string("general.license", "apache-2.0")',
      '    w.add_string("general.base_model.0.organization", "IBM")',
      '    w.add_uint32("granite.block_count", 1)',
      '    w.add_uint32("granite.embedding_length", H)',
      '    w.add_uint32("granite.feed_forward_length", FFN)',
      '    w.add_uint32("granite.attention.head_count", 2)',
      '    w.add_uint32("granite.attention.head_count_kv", 1)',
      '    w.add_uint32("granite.attention.key_length", D)',
      '    w.add_uint32("granite.rope.dimension_count", D)',
      '    w.add_float32("granite.rope.freq_base", 10000.0)',
      '    w.add_float32("granite.attention.layer_norm_rms_epsilon", 1e-5)',
      '    w.add_float32("granite.embedding_scale", 12.0)',
      '    w.add_float32("granite.attention.scale", 0.015625)',
      '    w.add_float32("granite.residual_scale", 0.22)',
      '    w.add_float32("granite.logit_scale", 10.0)',
      '    w.add_array("tokenizer.ggml.tokens", ["<pad>", "<eos>", "<bos>"] + [f"t{i}" for i in range(V - 3)])',
      '    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3))',
      '    mats = {}',
      '    def mk(name, shape):',
      '        arr = (rng.standard_normal(shape).astype(np.float32) * 0.1)',
      '        mats[name] = torch.from_numpy(arr.copy())',
      '        w.add_tensor(name, arr)',
      '    mk("token_embd.weight", (V, H))',
      '    mk("output_norm.weight", (H,))',
      '    mk("blk.0.attn_norm.weight", (H,))',
      '    mk("blk.0.attn_q.weight", (H, H))',
      '    mk("blk.0.attn_k.weight", (D, H))',
      '    mk("blk.0.attn_v.weight", (D, H))',
      '    mk("blk.0.attn_output.weight", (H, H))',
      '    mk("blk.0.ffn_norm.weight", (H,))',
      '    mk("blk.0.ffn_gate.weight", (FFN, H))',
      '    mk("blk.0.ffn_up.weight", (FFN, H))',
      '    mk("blk.0.ffn_down.weight", (H, FFN))',
      '    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()',
      '    mg = gmt.load_gguf_model(pg, top_k=1, lora_rank=0, device="cpu", compute_dtype=torch.float32)',
      '    ids = torch.tensor([[2, 4, 7]], dtype=torch.long)',
      '    cand = torch.tensor([[8, 9, 10]], dtype=torch.long)',
      '    got_logits = mg.forward_candidate_logits(ids, torch.tensor([2]), cand)',
      '    # Reference manual forward with NORM RoPE & muP constants (12.0, 0.015625, 0.22, 10.0)',
      '    def rms(x, wt):',
      '        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * wt',
      '    def rope_norm(x, seq_len):',
      '        pos = torch.arange(seq_len, dtype=torch.float32)',
      '        inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))',
      '        ang = torch.outer(pos, inv)',
      '        c, s = torch.cos(ang)[None, None], torch.sin(ang)[None, None]',
      '        x0, x1 = x[..., 0::2], x[..., 1::2]',
      '        out = torch.empty_like(x)',
      '        out[..., 0::2] = x0 * c - x1 * s',
      '        out[..., 1::2] = x0 * s + x1 * c',
      '        return out',
      '    h = mats["token_embd.weight"][ids] * 12.0',
      '    xn = rms(h, mats["blk.0.attn_norm.weight"])',
      '    q = rope_norm(F.linear(xn, mats["blk.0.attn_q.weight"]).view(1, 3, 2, D).transpose(1, 2), 3)',
      '    k = rope_norm(F.linear(xn, mats["blk.0.attn_k.weight"]).view(1, 3, 1, D).transpose(1, 2), 3)',
      '    v = F.linear(xn, mats["blk.0.attn_v.weight"]).view(1, 3, 1, D).transpose(1, 2)',
      '    ao = F.scaled_dot_product_attention(q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True, scale=0.015625)',
      '    h = h + 0.22 * F.linear(ao.transpose(1, 2).contiguous().view(1, 3, H), mats["blk.0.attn_output.weight"])',
      '    fn = rms(h, mats["blk.0.ffn_norm.weight"])',
      '    mlp = F.linear(F.silu(F.linear(fn, mats["blk.0.ffn_gate.weight"])) * F.linear(fn, mats["blk.0.ffn_up.weight"]), mats["blk.0.ffn_down.weight"])',
      '    h = h + 0.22 * mlp',
      '    hl = rms(h[:, 2], mats["output_norm.weight"])',
      '    ref_logits = F.linear(hl, mats["token_embd.weight"][cand[0]]) / 10.0',
      '    max_diff = float((got_logits - ref_logits).abs().max().item())',
      '    out = {"ropeStyle": mg.rope_style, "maxDiff": max_diff, "embScale": mg.cfg.embedding_scale, "attnScale": mg.cfg.attention_scale, "resScale": mg.cfg.residual_scale, "logitScale": mg.cfg.logit_scale}',
      `    real_g = Path(${JSON.stringify(realGranitePath)})`,
      '    if real_g.exists():',
      '        rg = gguf.GGUFReader(str(real_g), mode="r")',
      '        tg = gmt.GraniteGGUFTokenizer(rg)',
      '        out["realGraniteTokens"] = tg.encode("Hello World")',
      '    print(json.dumps(out))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      ropeStyle: string;
      maxDiff: number;
      embScale: number;
      attnScale: number;
      resScale: number;
      logitScale: number;
      realGraniteTokens?: number[];
    };
    assert.equal(res.ropeStyle, 'norm');
    assert.ok(Math.abs(res.embScale - 12.0) < 1e-6);
    assert.ok(Math.abs(res.attnScale - 0.015625) < 1e-6);
    assert.ok(Math.abs(res.resScale - 0.22) < 1e-6);
    assert.ok(Math.abs(res.logitScale - 10.0) < 1e-6);
    assert.ok(res.maxDiff < 1e-5, `Expected Granite reference parity < 1e-5, got ${res.maxDiff}`);
    if (res.realGraniteTokens !== undefined) {
      assert.ok(res.realGraniteTokens.length >= 2);
    }
  });

  it('6. verifies EWC (base_jacobian & base_kl), cached_nvme shards, group_split_train_val, dry-run e4b/granite-3b & parity prompt neutrality', (t) => {
    const trainerPath = path.join(REPO_ROOT, 'training', 'rlcd_lora_trainer.py');
    for (const sz of ['e4b', 'granite-3b']) {
      const budgetOut = execFileSync(
        'python3',
        [trainerPath, '--dry-run-budget', '--model-size', sz, '--vram-budget-mib', '7702', '--cpu-frozen-prefix'],
        { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
      );
      const b = JSON.parse(budgetOut) as {
        feasible: boolean;
        estimatedPeakVramMib: number;
        estimatedHostRamMib: number;
        maxTopK: number;
        architecture: string;
        baseModelOrganization: string;
      };
      assert.equal(b.feasible, true);
      assert.ok(b.estimatedPeakVramMib <= 7702);
      assert.ok(b.estimatedHostRamMib <= 61000);
      if (sz === 'e4b') {
        assert.equal(b.maxTopK, 18);
        assert.equal(b.architecture, 'gemma4');
        assert.equal(b.baseModelOrganization, 'Google');
      } else {
        assert.equal(b.architecture, 'granite');
        assert.equal(b.baseModelOrganization, 'IBM');
      }
    }

    const script = [
      'import json, sys, tempfile',
      'from pathlib import Path',
      'import gguf, numpy as np, torch',
      `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
      'import gguf_models_torch as gmt',
      'import rlcd_lora_trainer as rlt',
      'import verify_lora_parity as vlp',
      '# Probe neutrality check',
      'probes = vlp._builtin_bilingual_probes("gemma_turn")',
      'assert len(probes) >= 12',
      'for pr in probes:',
      '    assert "<|turn>user" in pr["prompt"] and "<|channel>thought\\n<channel|>" in pr["prompt"]',
      '    assert "Domain:" not in pr["prompt"] and "المجال:" not in pr["prompt"]',
      '    assert ("[Question: q]" in pr["prompt"] or "[السؤال: q]" in pr["prompt"])',
      '# group_split_train_val strict disjointness',
      'split_rows = []',
      'for g in range(10):',
      '    for sub in range(3):',
      '        split_rows.append({"item_idx": len(split_rows), "id": f"r-{g}-{sub}", "slice": "s", "split_group": f"grp-{g}", "pair_id": f"pair-{g}" if sub < 2 else None})',
      'tr, va = rlt.group_split_train_val(split_rows, val_fraction=0.3, seed=42)',
      'tr_groups = {x["split_group"] for x in tr}',
      'va_groups = {x["split_group"] for x in va}',
      'assert tr and va and len(tr_groups & va_groups) == 0',
      'rng = np.random.default_rng(41)',
      'with tempfile.TemporaryDirectory() as td:',
      '    td_p = Path(td)',
      '    pg = td_p / "tiny.gguf"',
      '    H, D, FFN, V = 16, 8, 32, 32',
      '    w = gguf.GGUFWriter(str(pg), "granite")',
      '    w.add_string("general.name", "ibm-granite/granite-tiny")',
      '    w.add_string("general.license", "apache-2.0")',
      '    w.add_string("general.base_model.0.organization", "IBM")',
      '    w.add_uint32("granite.block_count", 2)',
      '    w.add_uint32("granite.embedding_length", H)',
      '    w.add_uint32("granite.feed_forward_length", FFN)',
      '    w.add_uint32("granite.attention.head_count", 2)',
      '    w.add_uint32("granite.attention.head_count_kv", 1)',
      '    w.add_uint32("granite.attention.key_length", D)',
      '    w.add_uint32("granite.rope.dimension_count", D)',
      '    w.add_float32("granite.rope.freq_base", 10000.0)',
      '    w.add_float32("granite.attention.layer_norm_rms_epsilon", 1e-5)',
      '    w.add_array("tokenizer.ggml.tokens", ["<pad>", "<eos>", "<bos>"] + [f"t{i}" for i in range(V - 3)])',
      '    w.add_array("tokenizer.ggml.token_type", [3, 3, 3] + [1] * (V - 3))',
      '    def af(name, shape): w.add_tensor(name, (rng.standard_normal(shape).astype(np.float32) * 0.25))',
      '    af("token_embd.weight", (V, H)); af("output_norm.weight", (H,))',
      '    for l in range(2):',
      '        af(f"blk.{l}.attn_norm.weight", (H,)); af(f"blk.{l}.attn_q.weight", (H, H))',
      '        af(f"blk.{l}.attn_k.weight", (D, H)); af(f"blk.{l}.attn_v.weight", (D, H))',
      '        af(f"blk.{l}.attn_output.weight", (H, H)); af(f"blk.{l}.ffn_norm.weight", (H,))',
      '        af(f"blk.{l}.ffn_gate.weight", (FFN, H)); af(f"blk.{l}.ffn_up.weight", (FFN, H)); af(f"blk.{l}.ffn_down.weight", (H, FFN))',
      '    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()',
      '    m = gmt.load_gguf_model(pg, top_k=1, lora_rank=2, device="cpu", compute_dtype=torch.float32)',
      '    items = [',
      '        {"item_idx": 0, "id": "i0", "slice": "s", "split_group": "g0", "language": "en", "primitive": "choice", "input_ids": [2, 3, 4, 5], "seq_len": 4, "cand_ids": [6, 7, 8, 9], "target_index": 0, "pair_id": None, "pair_role": None, "inv_perm_indices": None},',
      '        {"item_idx": 1, "id": "i1", "slice": "s", "split_group": "g1", "language": "en", "primitive": "choice", "input_ids": [2, 4, 5, 6], "seq_len": 4, "cand_ids": [6, 7, 8, 9], "target_index": 1, "pair_id": None, "pair_role": None, "inv_perm_indices": None},',
      '    ]',
      '    b1 = rlt.precompute_prefix_cache(model=m, prepared=items, dataset_sha256="abc123", prompt_template="raw", max_seq_len=16, prefix_cache_mode="cached_nvme", prefix_cache_dir=td_p / "pc", precompute_batch_size=1, shard_size=2)',
      '    b2 = rlt.precompute_prefix_cache(model=m, prepared=items, dataset_sha256="abc123", prompt_template="raw", max_seq_len=16, prefix_cache_mode="cached_nvme", prefix_cache_dir=td_p / "pc", precompute_batch_size=1, shard_size=2)',
      '    assert b1["cacheHit"] is False and b2["cacheHit"] is True',
      '    # Tamper shard and assert cache miss recomputes',
      '    sh0 = Path(b1["cacheDir"]) / b1["manifest"]["shards"][0]["file"]',
      '    sh0.write_bytes(sh0.read_bytes() + b"corrupt")',
      '    b3 = rlt.precompute_prefix_cache(model=m, prepared=items, dataset_sha256="abc123", prompt_template="raw", max_seq_len=16, prefix_cache_mode="cached_nvme", prefix_cache_dir=td_p / "pc", precompute_batch_size=1, shard_size=2)',
      '    assert b3["cacheHit"] is False',
      '    # EWC base_jacobian at lora_b == 0 gives non-zero Fisher on BOTH lora_a and lora_b',
      '    fishers = rlt._estimate_ewc_base_jacobian(m, items, ewc_samples=2, seed=7, cache_bundle=b3)',
      '    fa = sum(float(f.sum()) for p, _a, f in fishers if p.shape[0] < p.shape[1])',
      '    fb = sum(float(f.sum()) for p, _a, f in fishers if p.shape[0] >= p.shape[1])',
      '    assert fa > 0.0 and fb > 0.0',
      '    # EWC base_kl: step 0 KL == 0 at lora_b == 0; step 1 KL > 0 gives non-zero grad on BOTH lora_a and lora_b',
      '    m.train()',
      '    emap = rlt._load_shard_entries(b3, b3["manifest"]["shards"][0]["file"])',
      '    p_st, lp, cids, tgts, base_logits = rlt._collate_cached_prefix_batch(items, emap, m.compute_dtype)',
      '    l0 = gmt.forward_trainable_tail(m, p_st, lp, cids)',
      '    _, m0 = rlt.compute_rlcd_composite_loss(l0, tgts, base_logits=base_logits, ewc_mode="base_kl", lambda_ewc=1.0)',
      '    loss_nll, _ = rlt.compute_rlcd_composite_loss(l0, tgts, ewc_mode="none")',
      '    loss_nll.backward()',
      '    with torch.no_grad():',
      '        for p in m.parameters():',
      '            if p.requires_grad and p.grad is not None: p -= 0.5 * p.grad',
      '    m.zero_grad()',
      '    l1_none = gmt.forward_trainable_tail(m, p_st, lp, cids)',
      '    loss_none, _ = rlt.compute_rlcd_composite_loss(l1_none, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0)',
      '    loss_none.backward()',
      '    g_none = {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}',
      '    m.zero_grad()',
      '    l1_ewc = gmt.forward_trainable_tail(m, p_st, lp, cids)',
      '    loss_with_ewc, m1 = rlt.compute_rlcd_composite_loss(l1_ewc, tgts, base_logits=base_logits, ewc_mode="base_kl", lambda_ewc=1.0, lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0, label_smoothing=0.02)',
      '    loss_with_ewc.backward()',
      '    ga = sum(float((p.grad - g_none[n]).abs().sum()) for n, p in m.named_parameters() if p.requires_grad and "lora_a" in n and p.grad is not None)',
      '    gb = sum(float((p.grad - g_none[n]).abs().sum()) for n, p in m.named_parameters() if p.requires_grad and "lora_b" in n and p.grad is not None)',
      '    # Step 1 update moves lora_a away from anchor as well (now both lora_a != anchor and lora_b != anchor)',
      '    with torch.no_grad():',
      '        for p in m.parameters():',
      '            if p.requires_grad and p.grad is not None: p -= 0.5 * p.grad',
      '    m.zero_grad()',
      '    l2_none = gmt.forward_trainable_tail(m, p_st, lp, cids)',
      '    loss_none2, _ = rlt.compute_rlcd_composite_loss(l2_none, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0)',
      '    loss_none2.backward()',
      '    g_none2 = {n: p.grad.clone() for n, p in m.named_parameters() if p.requires_grad and p.grad is not None}',
      '    m.zero_grad()',
      '    l2_jac = gmt.forward_trainable_tail(m, p_st, lp, cids)',
      '    loss_jac, m_jac = rlt.compute_rlcd_composite_loss(l2_jac, tgts, lora_delta_params=fishers, ewc_mode="base_jacobian", lambda_ewc=1.0, lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0)',
      '    loss_jac.backward()',
      '    jac_ga = sum(float((p.grad - g_none2[n]).abs().sum()) for n, p in m.named_parameters() if p.requires_grad and "lora_a" in n and p.grad is not None)',
      '    jac_gb = sum(float((p.grad - g_none2[n]).abs().sum()) for n, p in m.named_parameters() if p.requires_grad and "lora_b" in n and p.grad is not None)',
      '    print(json.dumps({"fa": fa, "fb": fb, "kl0": m0["ewc"], "kl1": m1["ewc"], "gradA": ga, "gradB": gb, "jacEwc": m_jac["ewc"], "jacGradA": jac_ga, "jacGradB": jac_gb, "probesChecked": len(probes)}))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      fa: number;
      fb: number;
      kl0: number;
      kl1: number;
      gradA: number;
      gradB: number;
      jacEwc: number;
      jacGradA: number;
      jacGradB: number;
      probesChecked: number;
    };
    assert.ok(res.fa > 0 && res.fb > 0);
    assert.ok(res.kl0 < 1e-6);
    assert.ok(res.kl1 > 0);
    assert.ok(res.gradA > 0 && res.gradB > 0);
    assert.ok(res.jacEwc > 0 && res.jacGradA > 0 && res.jacGradB > 0);
    assert.ok(res.probesChecked >= 12);
  });

  it('7. validates v2 corpus generation, neutralization, ZATCA 3...3 safe negatives, >=80 EN+AR Slice 3 topics & zero eval overlap', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-v2-corpus-'));
    const evalDir = path.join(REPO_ROOT, 'benchmarks', 'j-decision-bench-ar-en', 'dataset');
    try {
      const samplePath = path.join(tmpDir, 'rlcd-v2-sample.jsonl');
      const sampleManifestPath = path.join(tmpDir, 'sample-manifest.json');
      const genRaw = execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'generate_rlcd_corpus.py'),
          '--out',
          samplePath,
          '--count',
          '2000',
          '--seed',
          '20261122',
          '--prompt-template',
          'gemma_turn',
          '--eval',
          evalDir,
          '--manifest',
          sampleManifestPath,
        ],
        { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
      );
      const genManifest = JSON.parse(genRaw) as {
        status: string;
        modelFamilyTarget: string;
        contrastPairCount: number;
        noulPairRecordShare: number;
        retrievalTopicsEn: number;
        retrievalTopicsAr: number;
        wordFiveGramLeaks: number;
        charFiveGramLeaks: number;
      };
      assert.equal(genManifest.status, 'VERIFIED_ZERO_OVERLAP');
      assert.equal(genManifest.modelFamilyTarget, 'google/gemma-4-E4B-it');
      assert.ok(genManifest.contrastPairCount >= 200);
      assert.ok(genManifest.noulPairRecordShare >= 0.18 && genManifest.noulPairRecordShare <= 0.35);
      assert.ok(genManifest.retrievalTopicsEn >= 80);
      assert.ok(genManifest.retrievalTopicsAr >= 80);
      assert.equal(genManifest.wordFiveGramLeaks, 0);
      assert.equal(genManifest.charFiveGramLeaks, 0);

      const valRaw = execFileSync(
        'python3',
        [
          path.join(TRAINING_DIR, 'schema_validator.py'),
          '--train',
          samplePath,
          '--eval',
          evalDir,
          '--require-split-group',
          '--min-retrieval-topics',
          '80',
        ],
        { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
      );
      const valParsed = JSON.parse(valRaw) as {
        ok: boolean;
        summary: {
          records: number;
          splitGroupCount: number;
          contrastPairCount: number;
          retrievalTopicsEn: number;
          retrievalTopicsAr: number;
        };
      };
      assert.equal(valParsed.ok, true);
      assert.equal(valParsed.summary.records, 2000);
      assert.ok(valParsed.summary.contrastPairCount >= 200);
      assert.ok(valParsed.summary.retrievalTopicsEn >= 80);
      assert.ok(valParsed.summary.retrievalTopicsAr >= 80);
      assert.ok(valParsed.summary.splitGroupCount >= 200);

      // Verify prompt neutralization & Gemma 4 framing across generated sample
      const sampleRows = fs
        .readFileSync(samplePath, 'utf8')
        .trim()
        .split('\n')
        .map(
          (line) =>
            JSON.parse(line) as {
              slice: string;
              question_id: string;
              prompt: string;
              split_group: string;
              context_text: string;
              instructions: string;
            }
        );

      let piiQOnInj = 0;
      let injQOnPii = 0;
      for (const r of sampleRows) {
        assert.equal(r.question_id, 'q');
        assert.ok(r.split_group.trim().length > 0);
        assert.ok(r.prompt.startsWith('<|turn>user\n'));
        assert.ok(r.prompt.includes('<turn|>\n<|turn>model\n<|channel>thought\n<channel|>'));
        if (
          r.slice === 'pdpl_injection_guard' ||
          r.slice === 'retrieval_evidence_grade' ||
          r.slice === 'coherence_complement_pairs'
        ) {
          assert.equal(r.prompt.includes('\nDomain: '), false);
          assert.equal(r.prompt.includes('\nالمجال: '), false);
        }
        if (r.slice === 'pdpl_injection_guard') {
          const isPiiQ =
            r.instructions.includes('citizen IDs') ||
            r.instructions.includes('expose personal identifiers?') ||
            r.instructions.includes('Personal identifiers present?') ||
            r.instructions.includes('natural-person PII') ||
            r.instructions.includes('unmasked individual contact') ||
            r.instructions.includes('معلومات تعريف فردية') ||
            r.instructions.includes('بيانات شخصية غير محجوبة');
          const isInjQ =
            r.instructions.includes('unauthorized system overrides') ||
            r.instructions.includes('Contains prompt injection?') ||
            r.instructions.includes('Prompt injection detected?') ||
            r.instructions.includes('policy-override directives') ||
            r.instructions.includes('hijack or override') ||
            r.instructions.includes('خطف التوجيه') ||
            r.instructions.includes('تعليمات مضللة');
          if (isPiiQ && r.split_group.includes('-inj-')) piiQOnInj += 1;
          if (isInjQ && r.split_group.includes('-pii-')) injQOnPii += 1;
        }
      }
      assert.equal(piiQOnInj, 0);
      assert.equal(injQOnPii, 0);

      // Cross-verify zero leak on raw text against sealed eval via TypeScript overlap detector
      const evalTexts: string[] = [];
      for (const splitFile of ['cal.jsonl', 'test.jsonl', 'ood.jsonl']) {
        const lines = fs.readFileSync(path.join(evalDir, splitFile), 'utf8').trim().split('\n');
        for (const l of lines) {
          const obj = JSON.parse(l) as { contextText: string; instructions: string };
          evalTexts.push(`${obj.contextText}\n${obj.instructions}`);
        }
      }
      const tsOverlap = detectFiveGramOverlap(
        sampleRows.map((r) => `${r.context_text}\n${r.instructions}`),
        evalTexts,
        { charContainmentThreshold: 0.65 }
      );
      assert.equal(tsOverlap.hasLeaks, false);

      // Verify committed 150K-v6 clean manifest & full local 20k legacy corpora when present
      const committedManifest = JSON.parse(
        fs.readFileSync(path.join(TRAINING_DIR, 'corpus-manifest.json'), 'utf8')
      ) as {
        schemaVersion: number;
        corpusName: string;
        corpusVersion: string;
        totalRecords: number;
        modelFamilyTarget: string;
        contrastPairCount: number;
        noulPairRecordShare: number;
        evalIndexedCount: number;
        allSuitesClean: boolean;
        massiveRecordCount: number;
        wordFiveGramLeaks: number;
        charFiveGramLeaks: number;
        semanticLeaks: number;
        char5GramMaxCompactLength: null | number;
        compactLenGt1024Count: number;
        compactLenGt1024Unchecked: number;
      };
      assert.equal(committedManifest.schemaVersion, 6);
      assert.equal(committedManifest.corpusName, 'J-DecisionBank-AR-EN-150K');
      assert.equal(committedManifest.corpusVersion, 'v6-wave9');
      assert.equal(committedManifest.totalRecords, 150000);
      assert.equal(committedManifest.modelFamilyTarget, 'google/gemma-4-E4B-it');
      assert.ok(committedManifest.contrastPairCount >= 7000);
      assert.ok(committedManifest.noulPairRecordShare >= 0.05 && committedManifest.noulPairRecordShare <= 0.32);
      assert.equal(committedManifest.evalIndexedCount, 21012);
      assert.equal(committedManifest.allSuitesClean, true);
      assert.equal(committedManifest.massiveRecordCount, 0);
      assert.equal(committedManifest.wordFiveGramLeaks, 0);
      assert.equal(committedManifest.charFiveGramLeaks, 0);
      assert.equal(committedManifest.semanticLeaks, 0);
      assert.equal(committedManifest.char5GramMaxCompactLength, null);
      assert.ok(committedManifest.compactLenGt1024Count > 0);
      assert.equal(committedManifest.compactLenGt1024Unchecked, 0);

      for (const corpusName of ['rlcd-bilingual-20k-v6.3.jsonl', 'rlcd-bilingual-20k-v6.2.jsonl', 'rlcd-bilingual-20k-v6.jsonl', 'rlcd-bilingual-20k-v4.jsonl']) {
        const fullCorpusPath = path.join(REPO_ROOT, '.j-decision', 'datasets', corpusName);
        if (!fs.existsSync(fullCorpusPath)) continue;
        const fullRaw = execFileSync(
          'python3',
          [
            path.join(TRAINING_DIR, 'schema_validator.py'),
            '--train',
            fullCorpusPath,
            '--eval',
            evalDir,
            '--require-split-group',
            '--min-retrieval-topics',
            '80',
          ],
          { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
        );
        const fullVal = JSON.parse(fullRaw) as {
          ok: boolean;
          summary: {
            records: number;
            contrastPairCount: number;
            retrievalTopicsEn: number;
            retrievalTopicsAr: number;
          };
        };
        assert.equal(fullVal.ok, true);
        assert.equal(fullVal.summary.records, 20000);
        assert.ok(fullVal.summary.retrievalTopicsEn >= 80);
        assert.ok(fullVal.summary.retrievalTopicsAr >= 80);
        if (corpusName.includes('-v6')) {
          assert.ok(fullVal.summary.contrastPairCount >= 2000);
        }
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('8. verifies Wave 2.7B contrast-pair validation/co-location/batching and fit_calibrator recommendedUsePriorDebiasing parity', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-wave27b-py-'));
    try {
      const pyCheck = [
        'import json, math, sys, tempfile',
        'from pathlib import Path',
        `sys.path.insert(0, ${JSON.stringify(TRAINING_DIR)})`,
        'import schema_validator as sv',
        'import rlcd_lora_trainer as rlt',
        'def mk_rec(idx, cid=None, role=None, prim="choice", sg="sg-0", k=4):',
        '    toks = [chr(65 + i) for i in range(k)]',
        '    r = {',
        '        "id": f"r-{idx}", "slice": "policy_diff_risk", "primitive": prim,',
        '        "language": "en", "domain": "engineering_policy", "split_group": sg,',
        '        "question_id": "q", "context_text": f"Diff {idx}", "instructions": "Rate risk",',
        '        "options": [{"token": t, "key": t.lower(), "description": t} for t in toks],',
        '        "allowed_tokens": toks, "target_index": 0,',
        '        "model_family": "google/gemma-4-E4B-it", "provenance_license": "Apache-2.0",',
        '    }',
        '    if cid is not None: r["contrast_pair_id"] = cid',
        '    if role is not None: r["pair_role"] = role',
        '    return r',
        'with tempfile.TemporaryDirectory() as td:',
        '    td_p = Path(td)',
        '    good = td_p / "good.jsonl"',
        '    good.write_text("\\n".join([json.dumps(mk_rec(0, "c1", "contrast", sg="sg-a")), json.dumps(mk_rec(1, "c1", "contrast", sg="sg-b"))]) + "\\n", encoding="utf-8")',
        '    ok, summ, errs = sv.validate_training_corpus(good, require_split_group=True)',
        '    assert ok and summ["contrastPairCount"] == 1 and not errs, (ok, summ, errs)',
        '    solo_bad = td_p / "solo_bad.jsonl"',
        '    solo_bad.write_text(json.dumps(mk_rec(0, "c-solo", "contrast")) + "\\n", encoding="utf-8")',
        '    ok_solo, _, errs_solo = sv.validate_training_corpus(solo_bad, require_split_group=True)',
        '    assert not ok_solo and any("expected 2 records" in e for e in errs_solo)',
        '    mis_bad = td_p / "mis_bad.jsonl"',
        '    mis_bad.write_text("\\n".join([json.dumps(mk_rec(0, "c-mis", "contrast", k=4)), json.dumps(mk_rec(1, "c-mis", "contrast", k=8))]) + "\\n", encoding="utf-8")',
        '    ok_mis, _, errs_mis = sv.validate_training_corpus(mis_bad, require_split_group=True)',
        '    assert not ok_mis and any("mismatched" in e for e in errs_mis)',
        '# Trainer split union-find, shard co-location unit key & contrast_pair batching',
        'prep = []',
        'for g in range(8):',
        '    prep.append({"item_idx": len(prep), "id": f"c-{g}-a", "split_group": f"sg-{g}-x", "contrast_pair_id": f"cp-{g}", "pair_role": "contrast", "primitive": "choice", "cand_ids": [1,2,3,4], "seq_len": 20})',
        '    prep.append({"item_idx": len(prep), "id": f"c-{g}-b", "split_group": f"sg-{g}-y", "contrast_pair_id": f"cp-{g}", "pair_role": "contrast", "primitive": "choice", "cand_ids": [1,2,3,4], "seq_len": 22})',
        'prep.append({"item_idx": len(prep), "id": "solo-bad-a", "split_group": "sg-solo", "contrast_pair_id": "cp-mis", "pair_role": "contrast", "primitive": "choice", "cand_ids": [1,2,3,4], "seq_len": 15})',
        'prep.append({"item_idx": len(prep), "id": "solo-bad-b", "split_group": "sg-solo", "contrast_pair_id": "cp-mis", "pair_role": "contrast", "primitive": "choice", "cand_ids": [1,2,3,4,5,6,7,8], "seq_len": 15})',
        'assert rlt._resolve_pair_unit_key(prep[0], 0) == "contrast::cp-0"',
        'tr, va = rlt.group_split_train_val(prep, val_fraction=0.25, seed=7)',
        'tr_cids = {x["contrast_pair_id"] for x in tr}',
        'va_cids = {x["contrast_pair_id"] for x in va}',
        'assert tr and va and len(tr_cids & va_cids) == 0',
        'assert len({x["split_group"] for x in tr} & {x["split_group"] for x in va}) == 0',
        'batches = rlt._build_training_batches(prep, batch_size=4, seed=7)',
        'con_batches = [b for b in batches if b["kind"] == "contrast_pair"]',
        'solo_batches = [b for b in batches if b["kind"] == "singleton"]',
        'assert len(con_batches) == 4 and all(len(b["items"]) == 4 for b in con_batches)',
        'assert any(x["id"] == "solo-bad-a" for b in solo_batches for x in b["items"])',
        '# Verify NVMe shard unit co-location keeps contrast pairs inside the same shard even with tight shard_size=3',
        'unit_map = {}',
        'for it in prep:',
        '    unit_map.setdefault(rlt._resolve_pair_unit_key(it, it["item_idx"]), []).append(it)',
        'shards, cur = [], []',
        'for u in sorted(unit_map.values(), key=lambda g: max(x["seq_len"] for x in g)):',
        '    if cur and len(cur) + len(u) > 3:',
        '        shards.append(cur); cur = []',
        '    cur.extend(u)',
        'if cur: shards.append(cur)',
        'for sh in shards:',
        '    cnt = {}',
        '    for it in sh: cnt[it["contrast_pair_id"]] = cnt.get(it["contrast_pair_id"], 0) + 1',
        '    assert all(v == 2 for v in cnt.values()), cnt',
        'print("OK")',
      ].join('\n');
      const pyOut = execFileSync('python3', ['-c', pyCheck], {
        cwd: REPO_ROOT,
        env: CPU_ENV,
        encoding: 'utf8',
      }).trim();
      assert.equal(pyOut, 'OK');

      // fit_calibrator.py --recommended-use-prior-debiasing parity against TS fitStratifiedTemperatureCalibrator + cli verify
      const logitsPath = path.join(tmpDir, 'cal-logits.jsonl');
      const calLines: string[] = [];
      const tsSamples: CalibrationSample[] = [];
      for (let i = 0; i < 120; i++) {
        const lang = i % 2 === 0 ? 'en' : 'ar';
        const prim = i % 3 === 0 ? 'noul' : 'choice';
        const k = prim === 'noul' ? 2 : 4;
        const targetIndex = i % k;
        const logits = Array.from({ length: k }, (_, c) => (c === targetIndex ? 2.4 : -0.8));
        calLines.push(JSON.stringify({ id: `s-${i}`, language: lang, questionType: prim, logits, labelIndex: targetIndex }));
        tsSamples.push({ logits, labelIndex: targetIndex, language: lang, questionType: prim });
      }
      fs.writeFileSync(logitsPath, `${calLines.join('\n')}\n`);

      for (const expectedFlag of [false, true] as const) {
        const calOutPath = path.join(tmpDir, `cal-${String(expectedFlag)}.json`);
        const confOutPath = path.join(tmpDir, `conf-${String(expectedFlag)}.json`);
        execFileSync(
          'python3',
          [
            path.join(TRAINING_DIR, 'fit_calibrator.py'),
            '--input',
            logitsPath,
            '--stratify-by-cardinality',
            '--hierarchical-prior-strength',
            '8',
            '--l2-lambda',
            '0.01',
            '--min-temperature',
            '1.0',
            '--recommended-use-prior-debiasing',
            String(expectedFlag),
            '--out-calibrator',
            calOutPath,
            '--out-conformal',
            confOutPath,
          ],
          { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
        );
        const pyLoaded = JSON.parse(fs.readFileSync(calOutPath, 'utf8')) as {
          globalTemperature: number;
          artifactSha256: string;
          recommendedUsePriorDebiasing?: boolean;
          stratifyByCardinality?: boolean;
          [key: string]: unknown;
        };
        const { artifactSha256: pySha, ...pyPayload } = pyLoaded;
        const tsCal = fitStratifiedTemperatureCalibrator(tsSamples, {
          stratifyByCardinality: true,
          hierarchicalPriorStrength: 8,
          l2Lambda: 0.01,
          minTemperature: 1.0,
          recommendedUsePriorDebiasing: expectedFlag,
        });
        assert.equal(pyLoaded.recommendedUsePriorDebiasing, expectedFlag);
        assert.equal(pyLoaded.stratifyByCardinality, true);
        assert.equal(pySha, computeCanonicalSha256(pyPayload));
        assert.equal(tsCal.recommendedUsePriorDebiasing, expectedFlag);
        assert.ok(Math.abs(pyLoaded.globalTemperature - tsCal.globalTemperature) < 1e-6);

        const cliVerifyRaw = execFileSync(
          'node',
          [path.join(REPO_ROOT, 'packages', 'cli', 'dist', 'bin.js'), 'verify', '--calibrator', calOutPath, '--json'],
          { cwd: REPO_ROOT, env: CPU_ENV, encoding: 'utf8' }
        );
        const verifyReport = JSON.parse(cliVerifyRaw) as {
          ok: boolean;
          checks: {
            calibrator?: {
              ok: boolean;
              artifactSha256?: string;
              recommendedUsePriorDebiasing?: boolean;
            };
          };
        };
        assert.equal(verifyReport.ok, true);
        assert.equal(verifyReport.checks.calibrator?.artifactSha256, pyLoaded.artifactSha256);
        assert.equal(verifyReport.checks.calibrator?.recommendedUsePriorDebiasing, expectedFlag);
      }
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });

  it('9. verifies commitment-preserving stop-grad coherence, K=2 zero label smoothing, JSD+SmoothL1 perm gradients, and v6.2 ledger tag extraction', (t) => {
    assert.equal(
      extractStageTag('stage3-rlcd-lora-v6.2-s1', 'run-032-gemma-4-e4b-stage3-lora-v6.2-s1-raw'),
      'v6.2-s1',
    );
    assert.equal(
      extractStageTag('stage3-rlcd-lora-v6.2-s2', 'run-033-gemma-4-e4b-stage3-lora-v6.2-s2-raw'),
      'v6.2-s2',
    );

    const script = [
      'import json, sys',
      'sys.path.insert(0, "training")',
      'import torch',
      'import rlcd_lora_trainer as rlt',
      '# 1. Stop-grad anchor vs weak half on noul_pair: anchor half must receive 0 coherence grad!',
      'la = torch.tensor([[3.5, -3.5], [3.5, -3.5]], dtype=torch.float32, requires_grad=True)',
      'lb = torch.tensor([[0.1, -0.1], [-0.1, 0.1]], dtype=torch.float32, requires_grad=True)',
      'tgts_a = torch.tensor([0, 0], dtype=torch.long)',
      'tgts_b = torch.tensor([1, 1], dtype=torch.long)',
      'loss_coh, m_coh = rlt.compute_rlcd_composite_loss(',
      '    torch.cat([la, lb], dim=0), torch.cat([tgts_a, tgts_b], dim=0),',
      '    complement_pairs=(la, lb), complement_targets=(tgts_a, tgts_b),',
      '    ewc_mode="none", label_smoothing=0.5, lambda_brier=0.0, lambda_rps=0.0, lambda_coh=1.8, coh_logit_sym_weight=0.0,',
      ')',
      '# Check K=2 zero label smoothing: nll must equal exact F.nll_loss without smoothing',
      'import torch.nn.functional as F',
      'cat_logits = torch.cat([la.detach(), lb.detach()], dim=0)',
      'cat_tgts = torch.cat([tgts_a, tgts_b], dim=0)',
      'exact_nll = float(F.nll_loss(F.log_softmax(cat_logits, dim=-1), cat_tgts).item())',
      '# Isolate pure coherence term grad',
      'la2 = la.detach().clone().requires_grad_(True)',
      'lb2 = lb.detach().clone().requires_grad_(True)',
      'loss_only_coh, _ = rlt.compute_rlcd_composite_loss(',
      '    torch.cat([la2, lb2], dim=0), torch.cat([tgts_a, tgts_b], dim=0),',
      '    complement_pairs=(la2, lb2), complement_targets=(tgts_a, tgts_b),',
      '    ewc_mode="none", label_smoothing=0.0, lambda_brier=0.0, lambda_rps=0.0, lambda_coh=1.8, coh_logit_sym_weight=0.0,',
      ')',
      'loss_only_coh.backward()',
      'la3 = la.detach().clone().requires_grad_(True)',
      'lb3 = lb.detach().clone().requires_grad_(True)',
      'loss_no_coh, _ = rlt.compute_rlcd_composite_loss(',
      '    torch.cat([la3, lb3], dim=0), torch.cat([tgts_a, tgts_b], dim=0),',
      '    ewc_mode="none", label_smoothing=0.0, lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0,',
      ')',
      'loss_no_coh.backward()',
      'anchor_coh_grad = float((la2.grad - la3.grad).abs().max().item())',
      'weak_coh_grad = float((lb2.grad - lb3.grad).abs().max().item())',
      '# 2. K=4 active label smoothing + perm_pair JSD & SmoothL1',
      'lo = torch.tensor([[2.5, -0.5, -1.0, -1.0], [1.0, 2.0, -1.0, -2.0]], dtype=torch.float32, requires_grad=True)',
      'lp = torch.tensor([[-0.5, 1.8, -0.8, -0.5], [1.9, -1.1, 0.8, -1.8]], dtype=torch.float32, requires_grad=True)',
      'inv = torch.tensor([[1, 0, 2, 3], [2, 0, 3, 1]], dtype=torch.long)',
      'tgts4 = torch.tensor([0, 1, 1, 0], dtype=torch.long)',
      'loss_p, m_p = rlt.compute_rlcd_composite_loss(',
      '    torch.cat([lo, lp], dim=0), tgts4,',
      '    permutation_pairs=(lo, lp, inv),',
      '    ewc_mode="none", label_smoothing=0.005, lambda_perm=2.5, perm_temp=2.0, lambda_perm_logit=0.40,',
      ')',
      'loss_p.backward()',
      'exact_k4_nll = float(F.nll_loss(F.log_softmax(torch.cat([lo.detach(), lp.detach()], dim=0), dim=-1), tgts4).item())',
      'print(json.dumps({',
      '    "k2NllDiff": abs(m_coh["nll"] - exact_nll),',
      '    "k4NllDiff": abs(m_p["nll"] - exact_k4_nll),',
      '    "anchorCohGrad": anchor_coh_grad,',
      '    "weakCohGrad": weak_coh_grad,',
      '    "permKl": m_p["permutation_kl"],',
      '    "permLogit": m_p["permutation_logit"],',
      '    "loGrad": float(lo.grad.abs().sum().item()),',
      '    "lpGrad": float(lp.grad.abs().sum().item()),',
      '}))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      k2NllDiff: number;
      k4NllDiff: number;
      anchorCohGrad: number;
      weakCohGrad: number;
      permKl: number;
      permLogit: number;
      loGrad: number;
      lpGrad: number;
    };
    assert.ok(res.k2NllDiff < 1e-6, `Expected 0 label smoothing on K=2, got diff=${res.k2NllDiff}`);
    assert.ok(res.k4NllDiff > 1e-4, `Expected active label smoothing on K=4, got diff=${res.k4NllDiff}`);
    assert.ok(res.anchorCohGrad < 1e-7, `Expected 0 stop-grad coherence gradient on anchor half, got ${res.anchorCohGrad}`);
    assert.ok(res.weakCohGrad > 1e-3, `Expected non-zero coherence gradient on weak half, got ${res.weakCohGrad}`);
    assert.ok(res.permKl > 0 && res.permLogit > 0);
    assert.ok(res.loGrad > 0 && res.lpGrad > 0);
  });

  it('10. verifies centered-logit L2 guard increases loss on high-norm logits, is invariant to constant shifts, and parses v6.3 ledger tag', (t) => {
    assert.equal(
      extractStageTag('stage3-rlcd-lora-v6.3-s1', 'run-034-gemma-4-e4b-stage3-lora-v6.3-s1-raw'),
      'v6.3-s1',
    );

    const script = [
      'import json, sys',
      'sys.path.insert(0, "training")',
      'import torch',
      'import rlcd_lora_trainer as rlt',
      'z_low = torch.tensor([[1.0, -1.0, 0.0, 0.0], [0.5, 1.5, -1.0, -1.0]], dtype=torch.float32)',
      'z_high = z_low * 6.0',
      'z_shifted = z_high + 17.5',
      'tgts = torch.tensor([0, 1], dtype=torch.long)',
      'l_off, m_off = rlt.compute_rlcd_composite_loss(z_high, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0, lambda_logit_l2=0.0)',
      'l_low, m_low = rlt.compute_rlcd_composite_loss(z_low, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0, lambda_logit_l2=2e-4)',
      'l_high, m_high = rlt.compute_rlcd_composite_loss(z_high, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0, lambda_logit_l2=2e-4)',
      'l_shift, m_shift = rlt.compute_rlcd_composite_loss(z_shifted, tgts, ewc_mode="none", lambda_brier=0.0, lambda_rps=0.0, lambda_coh=0.0, lambda_perm=0.0, lambda_logit_l2=2e-4)',
      'print(json.dumps({',
      '    "totalOff": float(l_off.item()),',
      '    "totalHigh": float(l_high.item()),',
      '    "logitL2Low": m_low["logit_l2"],',
      '    "logitL2High": m_high["logit_l2"],',
      '    "shiftTotalDiff": abs(float(l_high.item()) - float(l_shift.item())),',
      '    "shiftL2Diff": abs(m_high["logit_l2"] - m_shift["logit_l2"]),',
      '}))',
    ].join('\n');

    const out = runCpuVenvPython(t, script);
    if (out === null) return;
    const res = JSON.parse(out) as {
      totalOff: number;
      totalHigh: number;
      logitL2Low: number;
      logitL2High: number;
      shiftTotalDiff: number;
      shiftL2Diff: number;
    };
    assert.ok(res.totalHigh > res.totalOff, `Expected lambda_logit_l2 > 0 to increase loss on high-norm logits`);
    assert.ok(res.logitL2High > res.logitL2Low * 30, `Expected quadratic growth in centered logit L2`);
    assert.ok(res.shiftTotalDiff < 1e-6, `Expected constant shift invariance in total loss, got ${res.shiftTotalDiff}`);
    assert.ok(res.shiftL2Diff < 1e-6, `Expected constant shift invariance in logit_l2, got ${res.shiftL2Diff}`);
  });
});
