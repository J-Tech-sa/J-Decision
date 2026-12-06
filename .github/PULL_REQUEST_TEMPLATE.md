## Summary

<!-- Describe what this pull request changes and why. -->

## Change Type

- [ ] Bug fix
- [ ] New feature or SDK capability
- [ ] Calibration / OOD / compliance improvement
- [ ] Documentation or repository hygiene
- [ ] Build / CI / packaging

## Verification Checklist

- [ ] `pnpm typecheck` passes cleanly
- [ ] `pnpm build` passes cleanly
- [ ] `J_DECISION_SKIP_LIVE_SMOKE=1 pnpm test` passes cleanly
- [ ] `python3 -m unittest discover -s sdks/python/tests -v` passes cleanly
- [ ] `pnpm verify:gates` passes cleanly (`0` violations)
- [ ] `pnpm bench:ledger --verify-only` reports `VERIFIED`

## Sovereignty, Dependencies & Compliance

- [ ] Zero third-party runtime dependencies added to `packages/{core,llama-cpp,taac,cli}/package.json` or `sdks/python/pyproject.toml`
- [ ] Zero default WAN egress (`0.0 B`), telemetry SDKs, or copyleft/restricted dependencies introduced
- [ ] Sealed `benchmarks/j-decision-bench-ar-en/dataset/*.jsonl` and `LOCKFILE.sha256` remain completely untouched
- [ ] No real PII, credentials, or machine-local absolute developer paths included
