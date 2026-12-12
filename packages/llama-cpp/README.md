# `@j-tech-sa/decision-llama`

Zero-dependency TypeScript inference adapters connecting **`J-Decision`** to local `llama.cpp` (`llama-server` / `llama-server-decisions`), `vLLM`, and `Ollama` backends over Mode `0660` POSIX Unix Domain Sockets or loopback HTTP (`0.0 B` WAN egress).

- **Zero Third-Party Runtime Dependencies** (`node:http`, `node:https`, `node:net`, `node:fs` only)
- **Node.js:** `>= 22.18.0`
- **Registry:** [npm `@j-tech-sa/decision-llama`](https://www.npmjs.com/package/@j-tech-sa/decision-llama) (`v1.1.0`, published with Sigstore provenance)
- **Prebuilt `llama-server-decisions` Binaries:** [GitHub Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0) (`cpu`, `vulkan`, `cuda` `sm_75..sm_120a`, Cosign-signed + `.sha256` + SBOM)
- **License:** `Apache-2.0`

---

## Install

```bash
npm install @j-tech-sa/decision @j-tech-sa/decision-llama
# or
pnpm add @j-tech-sa/decision @j-tech-sa/decision-llama
```

---

## Backends & Transports

- **`createLlamaServerBackend`:** Connects to `llama-server` / `llama-server-decisions` over `--socket` (`Mode 0660` UDS) or loopback HTTP (`127.0.0.1`), supporting native single-pass candidate logit scoring and Layer-23 hidden-state extraction via `POST /v1/decisions`.
- **`createVllmBackend`:** OpenAI-compatible local `vLLM` completions adapter (`logprobs`, optional sidecar embedding adapter for OOD detection).
- **`createOllamaBackend`:** Local Ollama daemon adapter (`logprobs` + optional sidecar embedding adapter).
- **`createSystemOneClient`:** Zero-dependency TypeScript client for `j-decision serve` (`POST /v1/systemone`, `GET /health`, `GET /ready`) over Mode `0660` POSIX UDS or loopback HTTP with Bearer auth, automatic `Infinity` restoration, and mid-flight socket destruction via `signal?: AbortSignal` (client-level or per-request).
- **`createTieredDecisionCascade` & `CascadeHardwareCeilingError`:** Orchestrates `Tier 1 (4B)` -> `Tier 2 (12B local or 32B remote pooled RPC)` escalation on abstained or `stepUp` verdicts while never leaking Layer-0 `hard_deny` blocks to Tier 2, enforcing fail-closed local VRAM ceiling checks (`hardwareCeilingGuard`, default `maxLocalVramMib = 23_983`).

> **GPU & Deployment Tip:** On hybrid Intel + NVIDIA workstations running Vulkan builds of `llama-server-decisions`, pass `--device Vulkan1` so inference binds to the discrete GPU instead of `Vulkan0` integrated shared memory. Keep fast `--cot-mode off` System-1 workers separate from opt-in `--parallel 1` CoT instances.

---

## Usage (`Mode 0660` UDS or Loopback)

```ts
import { createLlamaServerBackend, createSystemOneClient } from '@j-tech-sa/decision-llama';

const backend = createLlamaServerBackend({
  baseUrl: 'http://127.0.0.1:18080',
  // Or POSIX UDS: socketPath: '/run/j-decision/llama.sock',
  modelId: 'google/gemma-4-E4B-it',
  preferNativeEndpoint: true,
});

const controller = new AbortController();
const client = createSystemOneClient({
  url: 'http://127.0.0.1:4460',
  // Or POSIX UDS: socketPath: '/run/j-decision/decision.sock',
  signal: controller.signal, // Optional default AbortSignal destroying active sockets mid-flight
});

async function evaluateWithAbort(): Promise<void> {
  const reqAbort = new AbortController();
  await client.evaluate(
    {
      context: { text: 'Staging health check returned HTTP 200.', domain: 'operations' },
      questions: { approve: { type: 'boolean', instructions: 'Safe to promote?' } },
    },
    { timeoutMs: 10_000, signal: reqAbort.signal },
  );
}

void backend;
void client;
void evaluateWithAbort;
```
