# `cpp-patch/` — Sovereign `llama.cpp` Decisions Server Patch

Provides the single-pass tree-attention decision scoring endpoint (`POST /v1/decisions`) and Layer-23 hidden-state OOD extraction for `llama-server-decisions` (built on upstream `llama.cpp` `b12921` / `08dc1cea`, which natively includes `k2-horizon` and `gemma-embedding2`).

- **Patch 1:** [`0001-server-add-v1-decisions-tree-batch.patch`](0001-server-add-v1-decisions-tree-batch.patch) (`.sha256` sidecar verified)
- **OpenAPI Spec:** [`v1-decisions-openapi.json`](v1-decisions-openapi.json)

---

## Verify Checksums Offline

Run in a subshell from repository root so your shell working directory stays unchanged:

```bash
(cd cpp-patch && sha256sum -c 0001-server-add-v1-decisions-tree-batch.patch.sha256)
```

---

## Build From Source or Download Prebuilt `llama-server-decisions`

Download prebuilt Linux `x86_64` archives (`cpu`, `vulkan`, `cuda` with `.sha256` sidecars) from **[GitHub Releases (`v1.1.0`)](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)**, or build directly against the pinned permissive `llama.cpp` commit **`08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d`** (`b12921`):

```bash
git clone https://github.com/ggml-org/llama.cpp.git /tmp/llama-cpp-src
git -C /tmp/llama-cpp-src checkout --detach 08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d
git -C /tmp/llama-cpp-src apply "$PWD/cpp-patch/0001-server-add-v1-decisions-tree-batch.patch"

# Pick ONE backend preset:
#   CPU:    -DGGML_VULKAN=OFF -DGGML_CUDA=OFF
#   Vulkan: -DGGML_VULKAN=ON  -DGGML_CUDA=OFF
#   CUDA:   -DGGML_VULKAN=OFF -DGGML_CUDA=ON -DGGML_BACKEND_DL=ON
cmake -S /tmp/llama-cpp-src -B /tmp/llama-cpp-build -G Ninja \
  -DGGML_VULKAN=ON -DGGML_CUDA=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama-cpp-build --target llama-server -j "$(nproc)"
```

## Runtime Physics (`Vulkan1` vs. `CUDA`)

Copy the built binary (or extract the GitHub Release archive) as `.j-decision/bin/llama-server-decisions`:

- **Discrete vs. Integrated GPU (`--device Vulkan1`):** On hybrid Intel + NVIDIA workstations running Vulkan builds, `Vulkan0` enumerates the integrated GPU on shared system RAM; pass `--device Vulkan1` so inference stays in discrete VRAM.
- **CUDA Stability:** On Ampere/Blackwell CUDA builds hitting CUDA graph capture failures during tree-batch scoring, export `GGML_CUDA_DISABLE_GRAPHS=1`.
- **Measured `J-Decision-4B` Footprint (`0` Output Tokens):**
  - Standalone `j-decision-4b-q4_0.gguf` measures **`3,123 MiB`** process VRAM (`3,462 MiB` device VRAM) on `Vulkan1` and **`3,446–3,466 MiB`** process VRAM (`3,771–3,791 MiB` device VRAM) on CUDA across sealed `J-Decision-Bench-AR-EN` and Sovereign Live `Proof C` (well inside the **`<= 7,702 MiB` `8 GB` customer edge SLA**).
  - Unmerged `google/gemma-4-E4B-it` `Q4_0` + `j-decision-e4b-rlcd-f16.gguf` LoRA measures **`3,819 MiB`** VRAM (`120.23 ms` 1Q / `1,436.79 ms` 10Q / `5,685.62 ms` 64Q, `0` cross-sequence KV leakage), enabling base-weight sharing across multiple adapters on `8 GB` GPUs.
