# Contributing to `J-Decision`

Thank you for helping improve **`J-Decision`**! All contributions are licensed under **`Apache-2.0`**, governed by our [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md), and must preserve our sovereign offline, zero-runtime-dependency, and permissive non-copyleft license provenance guarantees.

---

## Development Prerequisites

- **Node.js:** `>= 22.18.0` (`pnpm >= 9` workspace manager; tested on `11.x`)
- **Python:** `>= 3.10` (`sdks/python` uses standard library only)
- **Local Inference (Optional for Live GPU Smoke):** `llama-server-decisions` (see [`cpp-patch/README.md`](cpp-patch/README.md)), `vLLM`, or `Ollama`

---

## Setup & Local Verification

```bash
pnpm install --frozen-lockfile --ignore-scripts
pnpm typecheck
pnpm build
J_DECISION_SKIP_LIVE_SMOKE=1 pnpm test
python3 -m unittest discover -s sdks/python/tests -v
pnpm verify:gates
pnpm bench:ledger --verify-only
```

---

## Engineering & Compliance Standards

1. **Zero Third-Party Runtime Dependencies:** `packages/{core,llama-cpp,taac}/package.json` and `sdks/python/pyproject.toml` must keep strictly `0` external runtime dependencies (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0` dev/build tooling only — zero copyleft).
2. **Sovereign Privacy & Offline Default:** Never introduce external WAN telemetry, auto-downloads at runtime, or un-gated cloud endpoints (`0.0 B` default WAN egress; **Saudi PDPL Article 29**).
3. **Immutable Benchmark Datasets:** Never edit `benchmarks/j-decision-bench-ar-en/dataset/*.jsonl` or `LOCKFILE.sha256`, and never train on sealed evaluation records.
4. **Honest Nomenclature:** Always write `J-Tech`, `J-Decision`, `J-TaaC`, `J-Sigma`, `J-Airlock`, `J-Agent`, `J-Star`, and `J-Cyber` in English Latin letters; keep all tests executing real modules cleanly without fake pass stubs.

---

## Pull Request Checklist

Follow [`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) when opening pull requests:

- All workspace builds, TypeScript strict checks, Node unit tests, Python unit tests, and `pnpm verify:gates` pass locally.
- Any documentation or metric change cites exact checked-in receipt JSONs under `benchmarks/` with zero host-local or developer machine paths.
- Security issues are reported privately via [`SECURITY.md`](SECURITY.md) rather than public issues or pull requests.
