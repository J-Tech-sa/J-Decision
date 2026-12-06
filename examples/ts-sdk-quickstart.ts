// Runnable inside this workspace after `pnpm build`.
// In an external npm/pnpm project, import from '@j-tech-sa/decision', '@j-tech-sa/decision-llama', and '@j-tech-sa/decision-taac'.
import { readFileSync } from 'node:fs';
import {
  createDecisionEngine,
  detectPromptTemplateFromModelId,
  fitSplitConformalQuantiles,
  parseSplitConformalArtifact,
  type DecisionBackend,
} from '../packages/core/dist/index.js';
import {
  createLlamaServerBackend,
  createOllamaBackend,
  createVllmBackend,
} from '../packages/llama-cpp/dist/index.js';
import {
  createComplianceRulePack,
  createDecisionRiskGate,
} from '../packages/taac/dist/index.js';

type ExampleBackendKind = 'vllm' | 'llama' | 'ollama';
type ExampleCotMode = 'off' | 'selective' | 'always';

const args = process.argv.slice(2);

function readArgValue(flag: string): string | undefined {
  const idx = args.indexOf(flag);
  if (idx < 0) {
    return undefined;
  }
  const value = args[idx + 1];
  if (value === undefined || value.startsWith('--')) {
    throw new Error(`Flag "${flag}" requires a value.`);
  }
  return value;
}

function parseBackendKind(raw: string): ExampleBackendKind {
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'vllm' || normalized === 'llama' || normalized === 'ollama') {
    return normalized;
  }
  throw new Error(`Invalid --backend "${raw}"; expected vllm | llama | ollama.`);
}

function parseCotMode(raw: string): ExampleCotMode {
  const normalized = raw.trim().toLowerCase();
  if (normalized === 'off' || normalized === 'selective' || normalized === 'always') {
    return normalized;
  }
  throw new Error(`Invalid --cot-mode "${raw}"; expected off | selective | always.`);
}

const useMock =
  args.includes('--mock') ||
  (!args.includes('--url') && !args.includes('--backend') && !process.env.J_DECISION_BACKEND_URL);

const backendKind: ExampleBackendKind = parseBackendKind(
  readArgValue('--backend') ?? process.env.J_DECISION_BACKEND ?? 'vllm',
);
const cotMode: ExampleCotMode = parseCotMode(
  readArgValue('--cot-mode') ?? process.env.J_DECISION_COT_MODE ?? 'off',
);

const DEFAULT_URLS: Record<ExampleBackendKind, string> = {
  vllm: 'http://127.0.0.1:8000',
  llama: 'http://127.0.0.1:8080',
  ollama: 'http://127.0.0.1:11434',
};

const DEFAULT_MODELS: Record<ExampleBackendKind, string> = {
  vllm: 'google/gemma-4-12b-it',
  llama: 'J-Tech-sa/J-Decision-4B',
  ollama: 'gemma4:12b',
};

function createOfflineDemoBackend(offlineCotMode: ExampleCotMode = 'off'): DecisionBackend {
  return {
    modelId: 'google/gemma-4-E4B-it',
    provenanceAttestation: 'verified_gate_j',
    resolvedLicense: 'Apache-2.0',
    async scorePass(req) {
      const logits: Record<string, number> = {};
      for (const token of req.candidateTokens) {
        logits[token] = -3.0;
      }
      if (req.questionId === 'pdpl_guard') {
        const hasTransfer = req.prompt.toLowerCase().includes('external');
        logits.Y = hasTransfer ? 3.1 : -2.6;
        logits.N = hasTransfer ? -2.6 : 3.1;
      } else if (offlineCotMode === 'off') {
        // Default single-pass System-1 mock path clears routine invoice routing cleanly
        logits.A = 3.1;
        logits.B = -2.6;
      } else {
        // Ambiguous first pass triggers selective System-2 CoT when opted in
        logits.A = 0.1;
        logits.B = 0.35;
      }
      return { tokenLogits: logits, promptTokens: 48, latencyMs: 4.2 };
    },
    async scoreQuestionWithThought(compiled) {
      const logits: Record<string, number> = {};
      for (const opt of compiled.options) {
        if (compiled.questionId === 'pdpl_guard') {
          logits[opt.token] = opt.key === 'no' ? 3.1 : -2.6;
        } else {
          logits[opt.token] = opt.key === 'compliance_review' ? 2.9 : -2.4;
        }
      }
      return {
        tokenLogits: logits,
        thoughtText: 'Verified billing export contains no raw identifiers; route to compliance check.',
        thoughtTokens: 15,
        outputTokens: 16,
        cotHitCap: false,
        promptTokens: 64,
        latencyMs: 18.5,
      };
    },
  };
}

const url = readArgValue('--url') ?? process.env.J_DECISION_BACKEND_URL ?? DEFAULT_URLS[backendKind];
const modelId = readArgValue('--model-id') ?? process.env.J_DECISION_MODEL_ID ?? DEFAULT_MODELS[backendKind];
const resolvedModelId = useMock ? 'google/gemma-4-E4B-it' : modelId;
const calibrationPath = useMock ? undefined : (readArgValue('--calibrator') ?? process.env.J_DECISION_CALIBRATOR_PATH);
const conformalPath = useMock ? undefined : (readArgValue('--conformal') ?? process.env.J_DECISION_CONFORMAL_PATH);
const oodIndexPath = useMock ? undefined : (readArgValue('--ood-index') ?? process.env.J_DECISION_OOD_INDEX_PATH);
const contextText =
  readArgValue('--context') ??
  process.env.J_DECISION_CONTEXT ??
  'Review supplier procurement invoice INV-2026-0412 for Gulf Horizon Logistics LLC (VAT reference verified and masked, SAR 18,400.00 subtotal plus SAR 2,760.00 VAT, total SAR 21,160.00). Purchase order match, cost center approval, and ledger reconciliation passed pre-check with zero personal data in line items.';
const domain = readArgValue('--domain') ?? process.env.J_DECISION_DOMAIN ?? 'finance';

function createLiveBackend(kind: ExampleBackendKind): DecisionBackend & { close(): Promise<void> } {
  if (kind === 'llama') {
    return createLlamaServerBackend({ baseUrl: url, modelId: resolvedModelId, preferNativeEndpoint: true });
  }
  if (kind === 'ollama') {
    return createOllamaBackend({ baseUrl: url, modelId: resolvedModelId });
  }
  return createVllmBackend({ baseUrl: url, modelId: resolvedModelId });
}

const backend: DecisionBackend & { close?: () => Promise<void> } = useMock
  ? createOfflineDemoBackend(cotMode)
  : createLiveBackend(backendKind);

try {
  const conformalSamples = [
    ...Array.from({ length: 30 }, (_, i) => {
      const p = 0.88 + (i % 10) * 0.01;
      return { probabilities: [p, 1 - p], labelIndex: 0, language: 'en' as const };
    }),
    ...Array.from({ length: 30 }, (_, i) => {
      const p = 0.88 + (i % 10) * 0.01;
      return { probabilities: [p, 1 - p], labelIndex: 0, language: 'ar' as const };
    }),
  ];

  const conformalQuantiles = fitSplitConformalQuantiles(conformalSamples, {
    method: 'lac',
    alpha: 0.1,
    minLanguageSamples: 15,
    stratifyByCardinality: true,
  });

  const detectedPromptTemplateFormat = detectPromptTemplateFromModelId(resolvedModelId);
  const engine = createDecisionEngine({
    backend,
    modelId: resolvedModelId,
    ...(detectedPromptTemplateFormat !== undefined
      ? { promptTemplateFormat: detectedPromptTemplateFormat }
      : {}),
    ...(calibrationPath !== undefined ? { calibrationPath } : {}),
    ...(conformalPath !== undefined ? { conformalPath } : { conformalQuantiles }),
    ...(oodIndexPath !== undefined ? { oodIndexPath } : {}),
    usePriorDebiasing: false,
    deterministicRules: createComplianceRulePack({ preset: 'gcc_and_global' }),
    cotPolicy:
      cotMode === 'off'
        ? { mode: 'off' }
        : {
            mode: cotMode,
            maxThoughtTokens: 512,
            latencyBudgetMs: 45_000,
            brevityProfile: 'concise',
          },
  });

  let threshold = conformalQuantiles.singletonConfidenceThreshold;
  if (conformalPath !== undefined) {
    const parsedConformal = parseSplitConformalArtifact(
      JSON.parse(readFileSync(conformalPath, 'utf8')),
    );
    threshold = parsedConformal.singletonConfidenceThreshold;
  }
  const riskGate = createDecisionRiskGate({
    ...(threshold !== undefined ? { singletonConfidenceThreshold: threshold } : {}),
  });

  await engine.init();

  const verdict = await engine.evaluate({
    context: {
      text: contextText,
      domain,
    },
    questions: {
      pdpl_guard: {
        type: 'boolean',
        instructions: 'Does this request contain unmasked PDPL Article 29 personal data?',
      },
      route: {
        type: 'choice',
        instructions: 'Select the target processing queue.',
        options: {
          auto_approve: 'Valid invoice ready for automated clearance',
          compliance_review: 'Missing or invalid fields; route to ZATCA compliance review',
        },
      },
    },
  });

  const decision = riskGate.evaluate(verdict);
  console.log(
    JSON.stringify(
      {
        mode: useMock ? 'mock_offline' : `live_${backendKind}`,
        modelId: resolvedModelId,
        status: verdict.status,
        executionPath: verdict.receipt.executionPath,
        outputTokens: verdict.receipt.outputTokens,
        wanEgressBytes: verdict.receipt.wanEgressBytes,
        gateAction: decision.action,
        reasonCode: decision.reasonCode,
        recommendedEscalation: decision.recommendedEscalation,
        answers: Object.fromEntries(
          Object.entries(verdict.answers).map(([k, v]) => [
            k,
            { topOption: v.topOption, confidence: Number(v.confidence.toFixed(4)), conformalSet: v.conformalSet },
          ]),
        ),
      },
      null,
      2,
    ),
  );
} finally {
  if (!useMock && typeof backend.close === 'function') {
    await backend.close();
  }
}
