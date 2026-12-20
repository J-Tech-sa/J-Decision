# `@j-tech-sa/decision`

Core bilingual decision engine, stratified out-of-fold calibration, LAC split conformal prediction, fixed-grid Bonferroni LTT selective risk control, Layer-23 whitened Mahalanobis OOD detection, and permissive non-copyleft license provenance enforcement for **`J-Decision`**.

- **100% Standalone & Zero Third-Party Runtime Dependencies** (pure TypeScript / Node.js `>= 22.18.0` built-ins only; `0` mandatory dependency on `J-Sigma`, `J-Airlock`, `J-TaaC`, `J-Agent`, or `J-Cyber`)
- **Zero Default WAN Egress (`0.0 B`)**
- **Registry:** [npm `@j-tech-sa/decision`](https://www.npmjs.com/package/@j-tech-sa/decision) (`v1.1.0`, published with Sigstore provenance)
- **Repository & Release:** [`J-Tech-sa/J-Decision`](https://github.com/J-Tech-sa/J-Decision) · [GitHub Release `v1.1.0`](https://github.com/J-Tech-sa/J-Decision/releases/tag/v1.1.0)
- **License:** `Apache-2.0`

---

## Install

```bash
npm install @j-tech-sa/decision
# or
pnpm add @j-tech-sa/decision
```

---

## Key Capabilities

- **`createDecisionEngine`:** Orchestrates deterministic Layer-0 rules, prompt permutation stabilization, System-1 single-pass candidate logit scoring (`0` output tokens by default), OOD distance checks, out-of-fold temperature calibration, and conformal set construction (`usePriorDebiasing` defaults to `false`).
- **`fitStratifiedTemperatureCalibrator`:** Hierarchical (`global + language + question_type`) 5-fold out-of-fold temperature scaling (`oofProbabilities`).
- **`fitSplitConformalQuantiles` & `fitSelectiveThresholdForMaxError`:** LAC conformal quantiles plus fixed-grid Bonferroni Learn-then-Test (LTT) selective acceptance thresholds (`computeMinZeroErrorSampleSize` enforces statistical sample minimums such as `>= 51` at `alpha = 0.10`, `>= 104` at `alpha = 0.05`, `delta = 0.10`).
- **`WhitenedMahalanobisBallTree` & `fitWhitenedOodIndex`:** Sparse JL / `pca_residual` + regularized whitened Mahalanobis ball tree for Layer-23 hidden-state, embedder-vector, or projected `signed_ngram_jl_128d` (`inputDimension === 128`, projected `dimension` in `[1, 128]`) OOD abstention (`0.9701–0.9754` pure OOD AUROC on sealed `J-Decision-Bench-AR-EN`; `1.0000` on `Proof C` and extended holdout `v2`).
- **`verifyModelProvenance`:** Fail-closed permissive non-copyleft SPDX license provenance validator (`MIT`, `Apache-2.0`, `BSD-3-Clause`, `ISC`, `0BSD`, `Unlicense`, `CC0-1.0`).

---

## Minimal Example

```ts
import {
  createDecisionEngine,
  detectPromptTemplateFromModelId,
  fitSplitConformalQuantiles,
} from '@j-tech-sa/decision';

const conformalQuantiles = fitSplitConformalQuantiles(
  Array.from({ length: 120 }, () => ({
    probabilities: [0.97, 0.03],
    labelIndex: 0,
    language: 'en' as const,
  })),
  { alpha: 0.1, method: 'lac' },
);

const engine = createDecisionEngine({
  backend: yourDecisionBackend,
  modelId: 'google/gemma-4-E4B-it',
  promptTemplateFormat: detectPromptTemplateFromModelId('google/gemma-4-E4B-it'),
  conformalQuantiles,
  usePriorDebiasing: false,
});

await engine.init();
const verdict = await engine.evaluate({
  context: {
    text: 'Approve standard internal staging promotion after green health checks.',
    domain: 'operations',
  },
  questions: {
    safe_to_promote: {
      type: 'boolean',
      instructions: 'Is this promotion safe to execute automatically?',
    },
  },
});

console.log(verdict.status, verdict.answers.safe_to_promote);
```
