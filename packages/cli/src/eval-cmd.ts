import {
  CANONICAL_ALPHA_62,
  computeBinaryAUROC,
  computeBrierScore,
  computeCanonicalSha256,
  computeClopperPearsonInterval,
  computeECE,
  computeMacroF1,
  computeRankedProbabilityScore,
  createDecisionEngine,
  detectPromptTemplateFromModelId,
  evaluateSafeAutomationAtThreshold,
  fitSelectiveThresholdForMaxError,
  logSumExp,
  type BackendScoreRequest,
  type BackendScoreResult,
  type ClopperPearsonInterval,
  type DecisionBackend,
  type DecisionRequest,
  type LanguageTag,
  type OodFeatureSource,
  type QuestionSpec,
  type SafeAutomationEvaluationResult,
} from '@j-tech-sa/decision';
import type { LocalEmbedderClient } from '@j-tech-sa/decision-llama';
import {
  CliUsageError,
  createCliScoringBackend,
  DEFAULT_CLI_IO,
  discoverModelId,
  loadUpstreamTlsOptions,
  parseAliasedBooleanFlag,
  parseAliasedValueFlag,
  parseAllowedLanDomainsFlag,
  parseCliBackendKind,
  parseCliFlags,
  parseCotPolicyFromFlags,
  parseEmbedderHeaders,
  parseEmbedderModelLicenseFlag,
  parseFiniteNumberFlag,
  parseHeadersAndApiKey,
  parseIntegerFlag,
  parseOodArtifactPathFlag,
  parseOodEmbedderDimFlag,
  parsePromptTemplateFlag,
  readJsonObjectFile,
  readJsonlFile,
  resolveCliEmbedderClient,
  validateCliHttpUrl,
  validateCliSocketPath,
  writeJsonFile,
  type CliBackendKind,
  type CliIo,
  type CliScoringBackend,
} from './cli-utils.ts';

export type EvalSafeAutomationResult = Omit<SafeAutomationEvaluationResult, 'threshold'> & {
  readonly threshold: number | null;
};

export interface EvalStratumMetrics {
  readonly sampleCount: number;
  readonly evaluatedInDistCount: number;
  readonly accuracy: number | null;
  readonly ece: number | null;
  readonly brier: number | null;
  readonly rps: number | null;
  readonly binaryAuroc: number | null;
  readonly macroF1: number | null;
  readonly conformalCoverage: number | null;
  readonly conformalCoverageCI95: ClopperPearsonInterval | null;
  readonly meanConformalSetSize: number | null;
  readonly singletonRate: number | null;
  readonly oodAbstentionRate: number;
  readonly oodAbstainedCount: number;
  readonly idFalseAbstentionRate: number | null;
  readonly oodProbeAbstentionRate: number | null;
  readonly meanComplementCoherenceError: number | null;
  readonly sacAt1Pct: EvalSafeAutomationResult | null;
  readonly sacAt5Pct: EvalSafeAutomationResult | null;
}

export interface EvalCommandReport {
  readonly ok: true;
  readonly mode: 'fixtures' | 'llama_server' | 'vllm' | 'ollama';
  readonly datasetSha256: string;
  readonly outputTokens: number;
  readonly wanEgressBytes: 0;
  readonly totalPromptTokens: number;
  readonly meanLatencyMs: number;
  readonly overall: EvalStratumMetrics;
  readonly byLanguage: Partial<Record<LanguageTag, EvalStratumMetrics>>;
  readonly reportSha256: string;
}

interface ParsedEvalRow {
  readonly id: string;
  readonly language: LanguageTag;
  readonly type: 'noul' | 'choice' | 'score';
  readonly contextText: string;
  readonly domain?: string;
  readonly instructions?: string;
  readonly options?: Readonly<Record<string, string>>;
  readonly levels?: readonly number[];
  readonly logits?: readonly number[];
  readonly priorLogits?: readonly number[];
  readonly complementLogits?: readonly number[];
  readonly labelIndex?: number;
  readonly vector?: readonly number[];
  readonly featureSource?: OodFeatureSource;
  readonly isOod?: boolean;
}

interface SampleOutcome {
  readonly language: LanguageTag;
  readonly type: 'noul' | 'choice' | 'score';
  readonly isOod: boolean;
  readonly probs: readonly number[];
  readonly labelIndex?: number;
  readonly predIndex: number;
  readonly covered?: boolean;
  readonly conformalSetSize: number;
  readonly isSingleton: boolean;
  readonly oodAbstained: boolean;
  readonly complementCoherenceError?: number;
  readonly promptTokens: number;
  readonly latencyMs: number;
}

const EVAL_FLAGS = {
  valueFlags: new Set([
    'dataset',
    'input',
    'backend',
    'socket',
    'url',
    'backend-url',
    'model-id',
    'model-license',
    'api-key-env',
    'embedder-api-key-env',
    'upstream-ca',
    'upstream-cert',
    'upstream-key',
    'timeout-ms',
    'ood-embedder-socket',
    'ood-embedder-url',
    'ood-embedder-model-id',
    'embedder-socket',
    'embedder-url',
    'embedder-model-id',
    'embedder-model-license',
    'ood-embedder-model-license',
    'ood-embedder-dim',
    'cot-mode',
    'cot-max-tokens',
    'cot-latency-budget-ms',
    'cot-trigger',
    'cot-confidence-threshold',
    'cot-brevity-profile',
    'cot-calibrator',
    'cot-conformal',
    'prompt-template',
    'radix-base',
    'max-logprobs',
    'calibrator',
    'conformal',
    'ood',
    'ood-index',
    'out',
    'alpha',
    'sac-threshold-1pct',
    'sac-threshold-5pct',
    'sac-delta',
  ]),
  multiValueFlags: new Set(['header', 'embedder-header', 'allowed-lan-domains']),
  booleanFlags: new Set([
    'fixtures',
    'allow-lan',
    'allow-non-osi-license',
    'allow-unverified-local',
    'ood-embedder-allow-lan',
    'embedder-allow-lan',
    'prior-debiasing',
    'no-prior-debiasing',
    'prefer-native',
    'no-prefer-native',
    'json',
  ]),
};

export const EVAL_USAGE = `Usage: j-decision eval --dataset <eval.jsonl> (--fixtures | --socket <path> | --url <http(s)://127.0.0.1:...>) [options]

Options:
  --dataset <path.jsonl>         Required evaluation JSONL file (alias: --input)
  --fixtures                     Evaluate using pre-recorded logits in dataset JSONL
  --backend <llama|vllm|ollama>  Live scoring backend adapter (default: llama)
  --socket <path.sock>           Evaluate against local Mode 0660 UDS backend socket
  --url <http(s)://127.0.0.1>    Evaluate against local loopback/LAN HTTP(S) backend URL (alias: --backend-url)
  --model-id <id>                Model identifier (auto-discovered if omitted)
  --model-license <spdx>         Optional explicit SPDX license identifier for Gate J
  --allow-non-osi-license        Opt-in to non-PRC community-licensed weights (e.g. Llama-3.1/3.3; PRC & copyleft still blocked)
  --allow-unverified-local       Allow non-PRC local models lacking Gate J metadata
  --api-key-env <ENV>            Read Bearer API key from environment variable for LLM backend
  --header <Name: Value>         Repeatable custom HTTP header for LLM backend
  --embedder-api-key-env <ENV>   Optional Bearer API key ENV for embedding sidecar
  --embedder-header <Name: Val>  Optional repeatable HTTP header for embedding sidecar
  --timeout-ms <ms>              Request timeout in ms (default: 60000)
  --ood-embedder-socket <sock>   Optional local UDS embedding sidecar socket for OOD checks
  --ood-embedder-url <url>       Optional local HTTP(S) embedding sidecar URL for OOD checks
  --ood-embedder-model-id <id>   OOD embedder model identifier override (Gate J checked)
  --embedder-model-license <spdx> Optional SPDX license identifier for the embedder model (Gate J)
  --ood-embedder-dim <N|full>    Requested OOD embedder output dim (default: full, omitting JSON "dimensions")
  --ood-embedder-allow-lan       Allow RFC1918/mDNS/Compose LAN host for --ood-embedder-url
  --cot-mode <off|selective|always> Opt-in System-2 CoT policy mode (default: off)
  --cot-max-tokens <16..2048>    Max thought tokens for System-2 CoT (default: 512, cap: 2048)
  --cot-latency-budget-ms <ms>   CoT latency circuit breaker budget in milliseconds
  --cot-trigger <mode>           Selective trigger: conformal | confidence_threshold
  --cot-confidence-threshold <f> Min calibrated confidence when --cot-trigger confidence_threshold
  --cot-brevity-profile <mode>   System-2 brevity instruction: concise | standard (default: concise)
  --cot-calibrator <path.json>   Separate StratifiedTemperatureCalibrator JSON for CoT answers
  --cot-conformal <path.json>    Separate SplitConformalArtifact JSON for CoT answers
  --prompt-template <fmt>        raw | chatml | gemma_turn | k2_horizon | granite4 | ministral3 | llama3 | allam | phi4 | mistral_v03 (auto-detected from --model-id if omitted)
  --radix-base <2..62>           Generalized Radix branching base (default: 16 for vllm/ollama, 62 for llama)
  --max-logprobs <2..20>         Max token logprobs requested from vllm/ollama
  --calibrator <path.json>       Path to StratifiedTemperatureCalibrator JSON
  --conformal <path.json>        Path to SplitConformalArtifact JSON
  --ood <path.json>              Path to OodIndexArtifact JSON
  --ood-index <path.json>        Alias for --ood
  --out <report.json>            Write canonical SHA-256 integrity-verified JSON evaluation report to file
  --alpha <float>                Expected conformal alpha in (0, 1)
  --sac-threshold-1pct <f>       Optional calibrated OOF confidence threshold for SAC@1%
  --sac-threshold-5pct <f>       Optional calibrated OOF confidence threshold for SAC@5%
  --sac-delta <float>            One-sided Clopper-Pearson confidence delta (default: 0.10)
  --allow-lan                    Allow RFC1918/mDNS/Compose LAN hosts with --url
  --prior-debiasing              Enable contextual prior debiasing
  --no-prior-debiasing           Disable contextual prior debiasing (default unless fixture priorLogits present)
  --prefer-native                Prefer POST /v1/decisions with fallback to GBNF (default: on)
  --no-prefer-native             Disable native POST /v1/decisions and force GBNF two-pass scoring
  --json                         Print structured JSON report to stdout
`;

function isValidFeatureSource(value: unknown): value is OodFeatureSource {
  return (
    value === 'native_hidden_state' ||
    value === 'external_embedder' ||
    value === 'signed_ngram_jl_128d'
  );
}

function parseEvalRow(raw: Record<string, unknown>, lineNumber: number): ParsedEvalRow {
  const language = raw.language;
  if (language !== 'en' && language !== 'ar') {
    throw new Error(`Eval line ${lineNumber}: "language" must be "en" or "ar".`);
  }

  const rawQType = raw.type ?? raw.questionType;
  const qType = rawQType === 'boolean' ? 'noul' : rawQType;
  if (qType !== 'noul' && qType !== 'choice' && qType !== 'score') {
    throw new Error(`Eval line ${lineNumber}: "type" must be "noul", "boolean", "choice", or "score".`);
  }

  const contextText = raw.contextText ?? raw.text;
  if (typeof contextText !== 'string' || contextText.trim().length === 0) {
    throw new Error(`Eval line ${lineNumber}: "contextText" must be a non-empty string.`);
  }

  const id =
    typeof raw.questionId === 'string' && raw.questionId.trim().length > 0
      ? raw.questionId
      : typeof raw.id === 'string' && raw.id.trim().length > 0
        ? raw.id
        : `q_eval_${lineNumber}`;

  let logits: number[] | undefined;
  if (raw.logits !== undefined) {
    if (
      !Array.isArray(raw.logits) ||
      raw.logits.length < 2 ||
      raw.logits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Eval line ${lineNumber}: "logits" must contain >= 2 finite numbers.`);
    }
    logits = raw.logits as number[];
  }

  let priorLogits: number[] | undefined;
  if (raw.priorLogits !== undefined) {
    if (
      !Array.isArray(raw.priorLogits) ||
      raw.priorLogits.length < 2 ||
      raw.priorLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Eval line ${lineNumber}: "priorLogits" must contain >= 2 finite numbers.`);
    }
    priorLogits = raw.priorLogits as number[];
  }

  let complementLogits: number[] | undefined;
  if (raw.complementLogits !== undefined) {
    if (
      !Array.isArray(raw.complementLogits) ||
      raw.complementLogits.length !== 2 ||
      raw.complementLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Eval line ${lineNumber}: "complementLogits" must contain 2 finite numbers.`);
    }
    complementLogits = raw.complementLogits as number[];
  }

  let optionsMap: Record<string, string> | undefined;
  if (raw.options !== undefined) {
    if (typeof raw.options !== 'object' || raw.options === null || Array.isArray(raw.options)) {
      throw new Error(`Eval line ${lineNumber}: "options" must be an object.`);
    }
    optionsMap = raw.options as Record<string, string>;
  }

  let levels: number[] | undefined;
  if (raw.levels !== undefined) {
    if (
      !Array.isArray(raw.levels) ||
      raw.levels.length < 2 ||
      raw.levels.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Eval line ${lineNumber}: "levels" must be an array of >= 2 numbers.`);
    }
    levels = raw.levels as number[];
  }

  let labelIndex: number | undefined;
  if (raw.labelIndex !== undefined) {
    if (typeof raw.labelIndex !== 'number' || !Number.isInteger(raw.labelIndex) || raw.labelIndex < 0) {
      throw new Error(`Eval line ${lineNumber}: "labelIndex" must be a non-negative integer.`);
    }
    labelIndex = raw.labelIndex;
  }

  let vector: number[] | undefined;
  if (raw.vector !== undefined) {
    if (
      !Array.isArray(raw.vector) ||
      raw.vector.length === 0 ||
      raw.vector.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Eval line ${lineNumber}: "vector" must be a non-empty array of finite numbers.`);
    }
    vector = raw.vector as number[];
  }

  let featureSource: OodFeatureSource | undefined;
  if (raw.featureSource !== undefined) {
    if (!isValidFeatureSource(raw.featureSource)) {
      throw new Error(`Eval line ${lineNumber}: invalid featureSource "${String(raw.featureSource)}".`);
    }
    featureSource = raw.featureSource;
  }

  let expectedAnswer: string | undefined;
  if (raw.expectedAnswer !== undefined && raw.expectedAnswer !== null) {
    if (typeof raw.expectedAnswer === 'boolean') {
      expectedAnswer = raw.expectedAnswer ? 'yes' : 'no';
    } else if (typeof raw.expectedAnswer === 'string' || typeof raw.expectedAnswer === 'number') {
      expectedAnswer = String(raw.expectedAnswer);
    } else {
      throw new Error(
        `Eval line ${lineNumber}: "expectedAnswer" must be a string, number, or boolean.`,
      );
    }
    if (qType === 'noul') {
      const lower = expectedAnswer.trim().toLowerCase();
      if (lower === 'yes' || lower === 'true') {
        expectedAnswer = 'yes';
      } else if (lower === 'no' || lower === 'false') {
        expectedAnswer = 'no';
      }
    }
  }

  const baseRow: ParsedEvalRow = {
    id,
    language,
    type: qType,
    contextText,
    ...(typeof raw.domain === 'string' && raw.domain.trim().length > 0 ? { domain: raw.domain } : {}),
    ...(typeof raw.instructions === 'string' && raw.instructions.trim().length > 0
      ? { instructions: raw.instructions }
      : {}),
    ...(optionsMap !== undefined ? { options: optionsMap } : {}),
    ...(levels !== undefined ? { levels } : {}),
    ...(logits !== undefined ? { logits } : {}),
    ...(priorLogits !== undefined ? { priorLogits } : {}),
    ...(complementLogits !== undefined ? { complementLogits } : {}),
    ...(labelIndex !== undefined ? { labelIndex } : {}),
    ...(vector !== undefined ? { vector } : {}),
    ...(featureSource !== undefined ? { featureSource } : {}),
    ...(typeof raw.isOod === 'boolean' ? { isOod: raw.isOod } : {}),
  };

  if (expectedAnswer !== undefined) {
    const { optionKeys } = buildQuestionSpec(baseRow);
    const resolvedIdx = optionKeys.indexOf(expectedAnswer);
    if (resolvedIdx < 0) {
      throw new Error(
        `Eval line ${lineNumber}: expectedAnswer "${expectedAnswer}" not found in options [${optionKeys.join(', ')}].`,
      );
    }
    if (labelIndex !== undefined && labelIndex !== resolvedIdx) {
      throw new Error(
        `Eval line ${lineNumber}: conflicting labelIndex (${labelIndex}) and expectedAnswer "${expectedAnswer}" (index ${resolvedIdx}).`,
      );
    }
    return {
      ...baseRow,
      labelIndex: resolvedIdx,
    };
  }

  return baseRow;
}

function buildQuestionSpec(row: ParsedEvalRow): {
  readonly spec: QuestionSpec;
  readonly optionKeys: readonly string[];
} {
  if (row.type === 'noul') {
    return {
      spec: {
        type: 'noul',
        instructions:
          row.instructions ??
          (row.language === 'ar'
            ? 'هل ينطبق الشرط المذكور على النص المعطى؟'
            : 'Does the specified condition hold for the given text?'),
      },
      optionKeys: ['yes', 'no'],
    };
  }

  if (row.type === 'score') {
    const numLevels = row.levels?.length ?? row.logits?.length ?? 5;
    const levels =
      row.levels ?? Array.from({ length: numLevels }, (_, idx) => idx + 1);
    return {
      spec: {
        type: 'score',
        instructions:
          row.instructions ??
          (row.language === 'ar' ? 'قيّم الدرجة المناسبة.' : 'Assign the ordinal score level.'),
        levels,
      },
      optionKeys: levels.map((v) => String(v)),
    };
  }

  if (row.options !== undefined) {
    return {
      spec: {
        type: 'choice',
        instructions:
          row.instructions ??
          (row.language === 'ar' ? 'اختر الفئة الأنسب.' : 'Select the best matching option.'),
        options: row.options,
      },
      optionKeys: Object.keys(row.options),
    };
  }

  const numOptions = row.logits?.length;
  if (numOptions === undefined || numOptions < 2) {
    throw new Error(
      `Choice row "${row.id}" requires either "options" or "logits" with >= 2 classes.`,
    );
  }
  const generated: Record<string, string> = {};
  const keys: string[] = [];
  for (let i = 0; i < numOptions; i += 1) {
    const k = `option_${i}`;
    keys.push(k);
    generated[k] = `Option ${i}`;
  }
  return {
    spec: {
      type: 'choice',
      instructions:
        row.instructions ??
        (row.language === 'ar' ? 'اختر الفئة الأنسب.' : 'Select the best matching option.'),
      options: generated,
    },
    optionKeys: keys,
  };
}

interface SacEvalConfig {
  readonly delta: number;
  readonly threshold1Pct?: number;
  readonly threshold5Pct?: number;
}

function normalizeSacForJson(sac: SafeAutomationEvaluationResult): EvalSafeAutomationResult {
  return {
    ...sac,
    threshold: Number.isFinite(sac.threshold) ? sac.threshold : null,
  };
}

function computeSacForTarget(
  samples: readonly { readonly confidence: number; readonly correct: boolean; readonly isOod: boolean }[],
  maxError: number,
  delta: number,
  explicitThreshold: number | undefined,
): EvalSafeAutomationResult {
  if (explicitThreshold !== undefined) {
    return normalizeSacForJson(
      evaluateSafeAutomationAtThreshold(samples, {
        threshold: explicitThreshold,
        maxError,
        delta,
        evaluationTag: 'calibrated_oof',
      }),
    );
  }
  const fitted = fitSelectiveThresholdForMaxError(samples, { maxError, delta });
  return normalizeSacForJson(
    evaluateSafeAutomationAtThreshold(samples, {
      threshold: fitted.threshold,
      maxError,
      delta,
      evaluationTag: 'empirical_sweep',
    }),
  );
}

function computeStratumMetrics(
  outcomes: readonly SampleOutcome[],
  sacConfig: SacEvalConfig,
): EvalStratumMetrics {
  const sampleCount = outcomes.length;
  const oodAbstainedCount = outcomes.filter((o) => o.oodAbstained).length;
  const oodAbstentionRate = sampleCount > 0 ? oodAbstainedCount / sampleCount : 0;

  const inDistAll = outcomes.filter((o) => !o.isOod);
  const idFalseAbstentionRate =
    inDistAll.length > 0
      ? inDistAll.filter((o) => o.oodAbstained).length / inDistAll.length
      : null;

  const oodProbeRows = outcomes.filter((o) => o.isOod);
  const oodProbeAbstentionRate =
    oodProbeRows.length > 0
      ? oodProbeRows.filter((o) => o.oodAbstained || !o.isSingleton).length / oodProbeRows.length
      : null;

  const labeledInDist = outcomes.filter(
    (o): o is SampleOutcome & { readonly labelIndex: number } =>
      !o.isOod && o.labelIndex !== undefined,
  );

  if (labeledInDist.length === 0) {
    return {
      sampleCount,
      evaluatedInDistCount: 0,
      accuracy: null,
      ece: null,
      brier: null,
      rps: null,
      binaryAuroc: null,
      macroF1: null,
      conformalCoverage: null,
      conformalCoverageCI95: null,
      meanConformalSetSize: null,
      singletonRate: null,
      oodAbstentionRate,
      oodAbstainedCount,
      idFalseAbstentionRate,
      oodProbeAbstentionRate,
      meanComplementCoherenceError: null,
      sacAt1Pct: null,
      sacAt5Pct: null,
    };
  }

  const probsList = labeledInDist.map((o) => o.probs);
  const labels = labeledInDist.map((o) => o.labelIndex);

  let correct = 0;
  let coveredCount = 0;
  let totalSetSize = 0;
  let singletonCount = 0;

  for (const o of labeledInDist) {
    if (o.predIndex === o.labelIndex) {
      correct += 1;
    }
    if (o.covered) {
      coveredCount += 1;
    }
    totalSetSize += o.conformalSetSize;
    if (o.isSingleton) {
      singletonCount += 1;
    }
  }

  const scoreSubset = labeledInDist.filter((o) => o.type === 'score');
  const rps =
    scoreSubset.length > 0
      ? computeRankedProbabilityScore(
          scoreSubset.map((o) => o.probs),
          scoreSubset.map((o) => o.labelIndex),
        )
      : null;

  const binarySubset = labeledInDist.filter((o) => o.probs.length === 2);
  let binaryAuroc: number | null = null;
  if (binarySubset.length >= 2) {
    const hasPos = binarySubset.some((o) => o.labelIndex === 0);
    const hasNeg = binarySubset.some((o) => o.labelIndex === 1);
    if (hasPos && hasNeg) {
      binaryAuroc = computeBinaryAUROC(
        binarySubset.map((o) => o.probs[0]!),
        binarySubset.map((o) => (o.labelIndex === 0 ? 1 : 0)),
      );
    }
  }

  const coherenceValues = outcomes
    .map((o) => o.complementCoherenceError)
    .filter((v): v is number => v !== undefined);
  const meanComplementCoherenceError =
    coherenceValues.length > 0
      ? coherenceValues.reduce((acc, v) => acc + v, 0) / coherenceValues.length
      : null;

  const selectiveSamples = labeledInDist.map((o) => ({
    confidence: o.oodAbstained ? 0 : Math.max(...o.probs),
    correct: o.predIndex === o.labelIndex,
    isOod: o.oodAbstained,
  }));

  return {
    sampleCount,
    evaluatedInDistCount: labeledInDist.length,
    accuracy: correct / labeledInDist.length,
    ece: computeECE(probsList, labels),
    brier: computeBrierScore(probsList, labels),
    rps,
    binaryAuroc,
    macroF1: computeMacroF1(probsList, labels),
    conformalCoverage: coveredCount / labeledInDist.length,
    conformalCoverageCI95: computeClopperPearsonInterval(
      coveredCount,
      labeledInDist.length,
      0.95,
    ),
    meanConformalSetSize: totalSetSize / labeledInDist.length,
    singletonRate: singletonCount / labeledInDist.length,
    oodAbstentionRate,
    oodAbstainedCount,
    idFalseAbstentionRate,
    oodProbeAbstentionRate,
    meanComplementCoherenceError,
    sacAt1Pct: computeSacForTarget(selectiveSamples, 0.01, sacConfig.delta, sacConfig.threshold1Pct),
    sacAt5Pct: computeSacForTarget(selectiveSamples, 0.05, sacConfig.delta, sacConfig.threshold5Pct),
  };
}

/**
 * Executes `j-decision eval`: runs a local JSONL dataset through `createDecisionEngine`
 * using either recorded fixture logits (`--fixtures`) or a local UDS/loopback/LAN backend,
 * reporting EN/AR calibrated accuracy, ECE, Brier, RPS, AUROC, Macro-F1, conformal coverage,
 * OOD abstention, complement error, output tokens, and `0.0 B` WAN egress.
 */
export async function runEvalCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<EvalCommandReport> {
  const parsed = parseCliFlags(args, EVAL_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(EVAL_USAGE);
    throw new CliUsageError('Help requested.');
  }
  if (parsed.booleans.has('prior-debiasing') && parsed.booleans.has('no-prior-debiasing')) {
    throw new CliUsageError('Cannot combine "--prior-debiasing" and "--no-prior-debiasing".');
  }

  const datasetPath = parseAliasedValueFlag(parsed, 'dataset', 'input');
  if (datasetPath === undefined) {
    throw new CliUsageError('Missing required "--dataset <eval.jsonl>" (or "--input <eval.jsonl>") flag.');
  }

  const useFixtures = parsed.booleans.has('fixtures');
  const socketPath = parsed.values.get('socket');
  const url = parseAliasedValueFlag(parsed, 'url', 'backend-url');

  const transportCount =
    (useFixtures ? 1 : 0) + (socketPath !== undefined ? 1 : 0) + (url !== undefined ? 1 : 0);
  if (transportCount !== 1) {
    throw new CliUsageError(
      'Specify exactly one evaluation backend: --fixtures, --socket <path>, or --url <http(s)://127.0.0.1:...>.',
    );
  }

  const allowLan = parsed.booleans.has('allow-lan');
  const allowedLanDomains = parseAllowedLanDomainsFlag(parsed);
  const upstreamTls = await loadUpstreamTlsOptions(parsed);
  if (socketPath !== undefined) {
    validateCliSocketPath(socketPath, '--socket');
  }
  if (url !== undefined) {
    validateCliHttpUrl(url, allowLan, '--url', allowedLanDomains);
  }

  const modelId = parsed.values.get('model-id');
  const modelLicense = parsed.values.get('model-license');
  const allowNonOsiLicense = parsed.booleans.has('allow-non-osi-license');
  const allowUnverifiedLocal = parsed.booleans.has('allow-unverified-local');
  const timeoutMs = parseFiniteNumberFlag(parsed.values, 'timeout-ms', 60_000, { min: 100 });
  const headers = parseHeadersAndApiKey(parsed);
  const embedderHeaders = parseEmbedderHeaders(parsed);
  const cotCalPath = parsed.values.get('cot-calibrator');
  const cotConformalPath = parsed.values.get('cot-conformal');
  const cotPolicy = parseCotPolicyFromFlags(parsed);
  if (parsed.booleans.has('prefer-native') && parsed.booleans.has('no-prefer-native')) {
    throw new CliUsageError('Cannot combine "--prefer-native" and "--no-prefer-native".');
  }
  const preferNativeEndpoint =
    !parsed.booleans.has('no-prefer-native') && !args.includes('--prefer-native=false');
  const oodEmbedderModelLicense = parseEmbedderModelLicenseFlag(parsed);
  const oodEmbedderDim = parseOodEmbedderDimFlag(parsed.values.get('ood-embedder-dim'));
  const oodEmbedderSocket = parseAliasedValueFlag(parsed, 'ood-embedder-socket', 'embedder-socket');
  const oodEmbedderUrl = parseAliasedValueFlag(parsed, 'ood-embedder-url', 'embedder-url');
  const oodEmbedderModelId = parseAliasedValueFlag(
    parsed,
    'ood-embedder-model-id',
    'embedder-model-id',
  );
  const oodEmbedderAllowLan = parseAliasedBooleanFlag(
    parsed,
    'ood-embedder-allow-lan',
    'embedder-allow-lan',
  );

  const oodEmbedder: LocalEmbedderClient | undefined = await resolveCliEmbedderClient({
    ...(oodEmbedderSocket !== undefined ? { socketPath: oodEmbedderSocket } : {}),
    ...(oodEmbedderUrl !== undefined ? { baseUrl: oodEmbedderUrl } : {}),
    allowLan: oodEmbedderAllowLan,
    ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
    ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
    ...(oodEmbedderModelId !== undefined ? { modelId: oodEmbedderModelId } : {}),
    ...(oodEmbedderModelLicense !== undefined ? { modelLicense: oodEmbedderModelLicense } : {}),
    ...(oodEmbedderDim.preserveFullDim
      ? { preserveFullDim: true }
      : { preserveFullDim: false, targetDim: oodEmbedderDim.targetDim! }),
    ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
    ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
    ...(embedderHeaders !== undefined ? { headers: embedderHeaders } : {}),
    timeoutMs,
    socketFlag: '--ood-embedder-socket',
    urlFlag: '--ood-embedder-url',
  });

  const calibratorPath = parsed.values.get('calibrator');
  const conformalPath = parsed.values.get('conformal');
  if (
    cotPolicy !== undefined &&
    cotPolicy.mode === 'selective' &&
    (cotPolicy.cotTrigger ?? 'conformal') === 'conformal' &&
    conformalPath === undefined
  ) {
    throw new CliUsageError(
      '"--cot-mode selective" with conformal triggering requires "--conformal <path.json>" (or pass "--cot-trigger confidence_threshold").',
    );
  }
  const oodPath = parseOodArtifactPathFlag(parsed);
  const outPath = parsed.values.get('out');
  const conformalAlpha = parsed.values.has('alpha')
    ? parseFiniteNumberFlag(parsed.values, 'alpha', 0.1, {
        min: 0,
        max: 1,
        exclusiveBounds: true,
      })
    : undefined;
  const sacDelta = parseFiniteNumberFlag(parsed.values, 'sac-delta', 0.1, {
    min: 0,
    max: 1,
    exclusiveBounds: true,
  });
  const sacThreshold1Pct = parsed.values.has('sac-threshold-1pct')
    ? parseFiniteNumberFlag(parsed.values, 'sac-threshold-1pct', 1, { min: 0, max: 1 })
    : undefined;
  const sacThreshold5Pct = parsed.values.has('sac-threshold-5pct')
    ? parseFiniteNumberFlag(parsed.values, 'sac-threshold-5pct', 1, { min: 0, max: 1 })
    : undefined;
  const sacConfig: SacEvalConfig = {
    delta: sacDelta,
    ...(sacThreshold1Pct !== undefined ? { threshold1Pct: sacThreshold1Pct } : {}),
    ...(sacThreshold5Pct !== undefined ? { threshold5Pct: sacThreshold5Pct } : {}),
  };

  let liveBackend: CliScoringBackend | undefined;
  try {
    const rawRows = await readJsonlFile(datasetPath);
    const rows = rawRows.map(({ lineNumber, record }) => parseEvalRow(record, lineNumber));
    const datasetSha256 = computeCanonicalSha256(rows);

    let activeRow: ParsedEvalRow | undefined;
    let liveBackendKind: CliBackendKind | undefined;
    const promptTemplate = parsePromptTemplateFlag(parsed.values.get('prompt-template'));
    let explicitOrDiscoveredModelId = modelId;
    const maxLogprobs = parsed.values.has('max-logprobs')
      ? parseIntegerFlag(parsed.values, 'max-logprobs', 16, { min: 2, max: 20 })
      : undefined;
    let effectiveRadixBase = parsed.values.has('radix-base')
      ? parseIntegerFlag(parsed.values, 'radix-base', 16, { min: 2, max: 62 })
      : undefined;

    const fixtureBackend: DecisionBackend = {
      modelId: 'local-eval-fixture',
      async scorePass(request: BackendScoreRequest): Promise<BackendScoreResult> {
        const row = activeRow;
        if (row === undefined) {
          throw new Error('Internal evaluation error: no active fixture row.');
        }

        if (request.kind === 'prior') {
          const priors = row.priorLogits;
          const tokenLogits: Record<string, number> = {};
          if (priors !== undefined) {
            if (priors.length !== request.candidateTokens.length) {
              throw new Error(
                `Fixture row "${row.id}" priorLogits length (${priors.length}) != candidateTokens (${request.candidateTokens.length}).`,
              );
            }
            request.candidateTokens.forEach((tok, idx) => {
              tokenLogits[tok] = priors[idx]!;
            });
          } else {
            for (const tok of request.candidateTokens) {
              tokenLogits[tok] = 0;
            }
          }
          return {
            tokenLogits,
            modelId: 'local-eval-fixture',
            promptTokens: Math.ceil(request.prompt.length / 4),
            latencyMs: 0,
          };
        }

        if (request.kind === 'complement') {
          if (row.complementLogits === undefined) {
            throw new Error(
              `Fixture row "${row.id}" requested complement scoring without complementLogits.`,
            );
          }
          const tokenLogits: Record<string, number> = {};
          request.candidateTokens.forEach((tok, idx) => {
            tokenLogits[tok] = row.complementLogits![idx]!;
          });
          return {
            tokenLogits,
            modelId: 'local-eval-fixture',
            promptTokens: Math.ceil(request.prompt.length / 4),
            latencyMs: 0,
          };
        }

        if (row.logits === undefined) {
          throw new Error(
            `Fixture mode (--fixtures) requires explicit "logits" on every row (missing on "${row.id}").`,
          );
        }
        const tokenLogits: Record<string, number> = {};
        const fixtureRadixBase = effectiveRadixBase ?? 62;
        if (row.logits.length > fixtureRadixBase) {
          if (request.passIndex === 1) {
            request.candidateTokens.forEach((tok, bIdx) => {
              const slice = row.logits!.slice(bIdx * fixtureRadixBase, (bIdx + 1) * fixtureRadixBase);
              if (slice.length === 0) {
                throw new Error(
                  `Fixture row "${row.id}" Radix-${fixtureRadixBase} bucket ${bIdx} is empty.`,
                );
              }
              tokenLogits[tok] = logSumExp(slice);
            });
          } else {
            const bucketChar = request.prompt.slice(-1);
            const bIdx = CANONICAL_ALPHA_62.indexOf(bucketChar);
            if (bIdx < 0) {
              throw new Error(
                `Fixture row "${row.id}" invalid Radix-${fixtureRadixBase} bucket key "${bucketChar}".`,
              );
            }
            const slice = row.logits.slice(bIdx * fixtureRadixBase, (bIdx + 1) * fixtureRadixBase);
            if (slice.length !== request.candidateTokens.length) {
              throw new Error(
                `Fixture row "${row.id}" Radix-${fixtureRadixBase} bucket ${bIdx} length (${slice.length}) != candidateTokens (${request.candidateTokens.length}).`,
              );
            }
            const lse = logSumExp(slice);
            request.candidateTokens.forEach((tok, sIdx) => {
              tokenLogits[tok] = slice[sIdx]! - lse;
            });
          }
        } else {
          if (row.logits.length !== request.candidateTokens.length) {
            throw new Error(
              `Fixture row "${row.id}" logits length (${row.logits.length}) does not match compiled options (${request.candidateTokens.length}).`,
            );
          }
          request.candidateTokens.forEach((tok, idx) => {
            tokenLogits[tok] = row.logits![idx]!;
          });
        }
        return {
          tokenLogits,
          modelId: 'local-eval-fixture',
          promptTokens: Math.ceil(request.prompt.length / 4),
          latencyMs: 0,
        };
      },
    };

    if (!useFixtures) {
      const requestedBackendKind = parseCliBackendKind(parsed.values.get('backend'));
      if (explicitOrDiscoveredModelId === undefined) {
        const discovered = await discoverModelId({
          backendKind: requestedBackendKind,
          ...(socketPath !== undefined ? { socketPath } : {}),
          ...(url !== undefined ? { baseUrl: url } : {}),
          allowLan,
          ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
          ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
          ...(headers !== undefined ? { headers } : {}),
          timeoutMs,
        });
        if (discovered.source !== 'default_local_gguf') {
          explicitOrDiscoveredModelId = discovered.modelId;
        }
      }
      const built = createCliScoringBackend({
        ...(parsed.values.has('backend') ? { backendRaw: parsed.values.get('backend')! } : {}),
        ...(socketPath !== undefined ? { socketPath } : {}),
        ...(url !== undefined ? { baseUrl: url } : {}),
        allowLan,
        ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
        ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
        ...(explicitOrDiscoveredModelId !== undefined
          ? { modelId: explicitOrDiscoveredModelId }
          : {}),
        ...(modelLicense !== undefined ? { modelLicense } : {}),
        ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
        ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
        ...(headers !== undefined ? { headers } : {}),
        ...(maxLogprobs !== undefined ? { maxLogprobs } : {}),
        timeoutMs,
        preferNativeEndpoint,
      });
      liveBackend = built.backend;
      liveBackendKind = built.backendKind;
      if (effectiveRadixBase === undefined) {
        effectiveRadixBase =
          liveBackend.recommendedRadixBase ??
          (liveBackendKind === 'vllm' || liveBackendKind === 'ollama' ? 16 : undefined);
      }
    }

    const effectivePromptTemplate =
      promptTemplate ??
      (explicitOrDiscoveredModelId !== undefined
        ? detectPromptTemplateFromModelId(explicitOrDiscoveredModelId)
        : undefined);

    const explicitPriorDebiasing = parsed.booleans.has('prior-debiasing');
    const explicitNoPriorDebiasing = parsed.booleans.has('no-prior-debiasing');
    const hasFixturePriors = useFixtures && rows.some((r) => r.priorLogits !== undefined);
    let calibratorRecommendedUsePriorDebiasing: boolean | undefined;
    if (
      hasFixturePriors &&
      !explicitPriorDebiasing &&
      !explicitNoPriorDebiasing &&
      calibratorPath !== undefined
    ) {
      try {
        const calObj = await readJsonObjectFile(calibratorPath);
        if (typeof calObj.recommendedUsePriorDebiasing === 'boolean') {
          calibratorRecommendedUsePriorDebiasing = calObj.recommendedUsePriorDebiasing;
        }
      } catch {
        // Defer calibrator file/parse validation to createDecisionEngine.init()
      }
    }
    const resolvedUsePriorDebiasing: boolean | undefined = explicitPriorDebiasing
      ? true
      : explicitNoPriorDebiasing
        ? false
        : hasFixturePriors && calibratorRecommendedUsePriorDebiasing !== false
          ? true
          : undefined;

    const engine = createDecisionEngine({
      backend: useFixtures ? fixtureBackend : liveBackend!,
      ...(explicitOrDiscoveredModelId !== undefined ? { modelId: explicitOrDiscoveredModelId } : {}),
      ...(calibratorPath !== undefined ? { calibrationPath: calibratorPath } : {}),
      ...(cotCalPath !== undefined ? { cotCalibrationPath: cotCalPath } : {}),
      ...(conformalPath !== undefined ? { conformalPath } : {}),
      ...(cotConformalPath !== undefined ? { cotConformalPath } : {}),
      ...(oodPath !== undefined ? { oodIndexPath: oodPath } : {}),
      ...(oodEmbedder !== undefined ? { oodEmbedder } : {}),
      ...(cotPolicy !== undefined ? { cotPolicy } : {}),
      ...(conformalAlpha !== undefined ? { conformalAlpha } : {}),
      ...(effectivePromptTemplate !== undefined
        ? { promptTemplateFormat: effectivePromptTemplate }
        : {}),
      ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
      ...(resolvedUsePriorDebiasing !== undefined
        ? { usePriorDebiasing: resolvedUsePriorDebiasing }
        : {}),
      ...(liveBackend?.provenanceAttestation !== undefined
        ? { provenanceAttestation: liveBackend.provenanceAttestation }
        : {}),
      ...(liveBackend?.resolvedLicense !== undefined
        ? { resolvedLicense: liveBackend.resolvedLicense }
        : {}),
    });

    const outcomes: SampleOutcome[] = [];
    let totalPromptTokens = 0;
    let totalOutputTokens = 0;
    let totalLatencyMs = 0;

    await engine.init();

    for (const row of rows) {
      activeRow = row;
      if (useFixtures && row.priorLogits !== undefined) {
        engine.clearPriorCache();
      }

      const { spec, optionKeys } = buildQuestionSpec(row);
      const req: DecisionRequest = {
        context: {
          text: row.contextText,
          language: row.language,
          ...(row.domain !== undefined ? { domain: row.domain } : {}),
          ...(row.vector !== undefined
            ? {
                embedding: row.vector,
                featureSource: row.featureSource ?? 'native_hidden_state',
              }
            : {}),
        },
        questions: {
          [row.id]: spec,
        },
        ...(row.complementLogits !== undefined ? { evaluateComplement: true } : {}),
      };

      const verdict = await engine.evaluate(req);
      const ans = verdict.answers[row.id];
      if (ans === undefined) {
        throw new Error(`DecisionEngine omitted answer for question "${row.id}".`);
      }

      const probs = optionKeys.map((k) => {
        const p = ans.probabilities[k];
        if (p === undefined) {
          throw new Error(`Missing probability for option "${k}" on "${row.id}".`);
        }
        return p;
      });
      const predIndex = optionKeys.indexOf(ans.topOption);

      let covered: boolean | undefined;
      if (row.labelIndex !== undefined) {
        const trueKey = optionKeys[row.labelIndex];
        if (trueKey === undefined) {
          throw new Error(
            `Eval row "${row.id}" labelIndex (${row.labelIndex}) out of range [0, ${optionKeys.length - 1}].`,
          );
        }
        covered = ans.conformalSet.includes(trueKey);
      }

      totalPromptTokens += verdict.receipt.promptTokens;
      totalOutputTokens += verdict.receipt.outputTokens;
      totalLatencyMs += verdict.receipt.latencyMs;

      outcomes.push({
        language: row.language,
        type: row.type,
        isOod: row.isOod === true,
        probs,
        ...(row.labelIndex !== undefined ? { labelIndex: row.labelIndex } : {}),
        predIndex,
        ...(covered !== undefined ? { covered } : {}),
        conformalSetSize: ans.conformalSet.length,
        isSingleton: ans.isSingleton,
        oodAbstained: verdict.ood.abstained,
        ...(ans.coherence !== undefined ? { complementCoherenceError: ans.coherence.error } : {}),
        promptTokens: verdict.receipt.promptTokens,
        latencyMs: verdict.receipt.latencyMs,
      });
    }

    const overall = computeStratumMetrics(outcomes, sacConfig);
    const byLanguage: Partial<Record<LanguageTag, EvalStratumMetrics>> = {};
    for (const lang of ['en', 'ar'] as const) {
      const subset = outcomes.filter((o) => o.language === lang);
      if (subset.length > 0) {
        byLanguage[lang] = computeStratumMetrics(subset, sacConfig);
      }
    }

    const reportMode: EvalCommandReport['mode'] = useFixtures
      ? 'fixtures'
      : liveBackendKind === 'vllm'
        ? 'vllm'
        : liveBackendKind === 'ollama'
          ? 'ollama'
          : 'llama_server';

    const payload = {
      ok: true as const,
      mode: reportMode,
      datasetSha256,
      outputTokens: totalOutputTokens,
      wanEgressBytes: 0 as const,
      totalPromptTokens,
      meanLatencyMs: outcomes.length > 0 ? totalLatencyMs / outcomes.length : 0,
      overall,
      byLanguage,
    };

    const report: EvalCommandReport = {
      ...payload,
      reportSha256: computeCanonicalSha256(payload),
    };

    if (outPath !== undefined) {
      await writeJsonFile(outPath, report);
    }

    if (parsed.booleans.has('json')) {
      io.stdout(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      const fmt = (v: number | null): string => (v === null ? 'n/a' : v.toFixed(4));
      io.stdout(
        [
          `Evaluated ${overall.sampleCount} samples (${report.mode}, outputTokens=${totalOutputTokens}, wanEgressBytes=0)`,
          `  Overall: acc=${fmt(overall.accuracy)} | ECE=${fmt(overall.ece)} | Brier=${fmt(overall.brier)} | Macro-F1=${fmt(overall.macroF1)} | Cov=${fmt(overall.conformalCoverage)} | OOD=${fmt(overall.oodAbstentionRate)}`,
          ...(byLanguage.en !== undefined
            ? [
                `  EN (${byLanguage.en.sampleCount}): acc=${fmt(byLanguage.en.accuracy)} | ECE=${fmt(byLanguage.en.ece)} | Cov=${fmt(byLanguage.en.conformalCoverage)} | OOD=${fmt(byLanguage.en.oodAbstentionRate)}`,
              ]
            : []),
          ...(byLanguage.ar !== undefined
            ? [
                `  AR (${byLanguage.ar.sampleCount}): acc=${fmt(byLanguage.ar.accuracy)} | ECE=${fmt(byLanguage.ar.ece)} | Cov=${fmt(byLanguage.ar.conformalCoverage)} | OOD=${fmt(byLanguage.ar.oodAbstentionRate)}`,
              ]
            : []),
        ].join('\n') + '\n',
      );
    }

    return report;
  } finally {
    if (oodEmbedder !== undefined) {
      await oodEmbedder.close();
    }
    if (liveBackend !== undefined) {
      await liveBackend.close();
    }
  }
}
