import fs from 'node:fs/promises';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import {
  applyPriorDebiasing,
  applyStratifiedCalibration,
  buildContentFreeContext,
  buildThoughtPromptParts,
  compileQuestionPrompt,
  computeAdaptiveECE,
  computeBrierScore,
  computeCanonicalSha256,
  computeMeanNll,
  computeSignedNgramSketch128d,
  DecisionValidationError,
  describeDecisionLayerControlGuarantees,
  detectDominantLanguage,
  detectPromptTemplateFromModelId,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  MIN_ALLOWED_TEMPERATURE,
  normalizeTextForOod,
  selectCalibratorHyperparamsOof,
  splitDisjointCalibrationConformal,
  type AurocGuardMode,
  type CalibrationObjective,
  type CalibrationSample,
  type CalibrationSelectionMetric,
  type CompiledQuestionPrompt,
  type ConformalCalibrationSample,
  type ConformalMethod,
  type CotBrevityProfile,
  type DecisionLayerControlGuarantees,
  type HierarchicalParentMode,
  type LanguageTag,
  type OodFeatureSource,
  type OodIndexArtifact,
  type OodProjectionMode,
  type QuestionPrimitiveType,
  type QuestionSpec,
  type SplitConformalArtifact,
  type StratifiedTemperatureCalibrator,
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
  parseOodEmbedderDimFlag,
  parsePromptTemplateFlag,
  readJsonlFile,
  resolveCliEmbedderClient,
  runBoundedConcurrency,
  validateCliHttpUrl,
  validateCliSocketPath,
  writeJsonFile,
  type CliBackendKind,
  type CliIo,
  type CliScoringBackend,
} from './cli-utils.ts';
import {
  validateCalibrationDatasetFile,
  type ValidateCalCommandResult,
} from './validate-cal-cmd.ts';

export interface CalibrationJsonlRow {
  readonly id?: string;
  readonly language: LanguageTag;
  readonly type: QuestionPrimitiveType;
  readonly contextText: string;
  readonly domain?: string;
  readonly instructions?: string;
  readonly options?: Readonly<Record<string, string>>;
  readonly levels?: readonly number[];
  readonly logits?: readonly number[];
  readonly cotLogits?: readonly number[];
  readonly cotHitCap?: boolean;
  readonly priorLogits?: readonly number[];
  readonly labelIndex?: number;
  readonly expectedAnswer?: string;
  readonly vector?: readonly number[];
  readonly featureSource?: OodFeatureSource;
  readonly timestampIso?: string;
}

export interface OverrideCalibrationSummary {
  readonly sourcePath: string;
  readonly baseInputPath?: string;
  readonly totalOverrideRowsRead: number;
  readonly filteredAutoEscalations: number;
  readonly retainedOverrideRows: number;
  readonly humanConfirmedCount: number;
  readonly humanOverrideCount: number;
  readonly baseSampleCount: number;
  readonly allowOverrideOnly: boolean;
}

export interface CalibrateCommandResult {
  readonly ok: true;
  readonly dryRun?: boolean;
  readonly dryRunValidation?: ValidateCalCommandResult;
  readonly checkpointPath?: string;
  readonly resumedRowCount?: number;
  readonly mode: 'live_llama_server' | 'live_vllm' | 'live_ollama' | 'precomputed_jsonl';
  readonly sampleCount: number;
  readonly durationMs: number;
  readonly outputTokens: 0;
  readonly wanEgressBytes: 0;
  readonly datasetSha256: string;
  readonly oodProjectionDimUsed?: number;
  readonly overrideSummary?: OverrideCalibrationSummary;
  readonly calibratorSelectionMode?: 'stratified_oof' | 'global_oof' | 'identity_fallback';
  readonly calibratorSelectionMetric?: CalibrationSelectionMetric;
  readonly calibratorAurocGuardMode?: AurocGuardMode;
  readonly calibrationConformalSplit?: {
    readonly mode: 'disjoint' | 'oof_shared';
    readonly calibrationSamples: number;
    readonly conformalSamples: number;
    readonly conformalFraction?: number;
    readonly seed?: number;
  };
  readonly decisionLayerControls?: DecisionLayerControlGuarantees;
  readonly sampleEceAdaptiveOof?: number;
  readonly sampleBrierAfterOof?: number;
  readonly sampleNllAfterOof?: number;
  readonly warnings?: readonly string[];
  readonly calibrator: StratifiedTemperatureCalibrator;
  readonly cotCalibrator?: StratifiedTemperatureCalibrator;
  readonly conformal: SplitConformalArtifact;
  readonly cotConformal?: SplitConformalArtifact;
  readonly ood: OodIndexArtifact;
  readonly writtenPaths: {
    readonly calibrator?: string;
    readonly cotCalibrator?: string;
    readonly conformal?: string;
    readonly cotConformal?: string;
    readonly ood?: string;
  };
}

const CALIBRATE_FLAGS = {
  valueFlags: new Set([
    'input',
    'dataset',
    'from-overrides',
    'base-input',
    'backend',
    'socket',
    'url',
    'backend-url',
    'prompt-template',
    'radix-base',
    'max-logprobs',
    'timeout-ms',
    'model-id',
    'model-license',
    'api-key-env',
    'embedder-api-key-env',
    'upstream-ca',
    'upstream-cert',
    'upstream-key',
    'concurrency',
    'embedder-socket',
    'embedder-url',
    'embedder-model-id',
    'ood-embedder-socket',
    'ood-embedder-url',
    'ood-embedder-model-id',
    'embedder-model-license',
    'ood-embedder-model-license',
    'ood-embedder-dim',
    'out-calibrator',
    'out-cot-calibrator',
    'out-cot-conformal',
    'cot-max-tokens',
    'cot-trigger',
    'cot-confidence-threshold',
    'cot-brevity-profile',
    'out-conformal',
    'out-ood',
    'alpha',
    'method',
    'delta',
    'min-stratum-samples',
    'min-language-samples',
    'min-ood-language-samples',
    'ood-cv-folds',
    'num-folds',
    'l2-lambda',
    'objective',
    'selection-metric',
    'auroc-guard-mode',
    'min-temperature',
    'hierarchical-parent',
    'hierarchical-prior-strength',
    'ood-projection-dim',
    'ood-projection-mode',
    'ood-min-eigen-ratio',
    'recommended-use-prior-debiasing',
    'raps-lambda',
    'raps-k-reg',
    'feature-source',
    'half-life-days',
    'reference-timestamp',
    'checkpoint',
    'conformal-split-fraction',
    'conformal-split-seed',
  ]),
  multiValueFlags: new Set(['header', 'embedder-header', 'allowed-lan-domains']),
  booleanFlags: new Set([
    'json',
    'dry-run',
    'resume',
    'disjoint-conformal-split',
    'allow-lan',
    'allow-non-osi-license',
    'allow-unverified-local',
    'embedder-allow-lan',
    'ood-embedder-allow-lan',
    'prior-debiasing',
    'no-prior-debiasing',
    'stratify-by-cardinality',
    'no-stratify-by-cardinality',
    'auto-select-calibrator',
    'no-auto-select-calibrator',
    'ood-l2-normalize',
    'no-ood-l2-normalize',
    'ood-cv-group-duplicates',
    'allow-override-only',
  ]),
};

export const CALIBRATE_USAGE = `Usage: j-decision calibrate (--input <cal.jsonl> | --from-overrides <overrides.jsonl>) [options]

Options:
  --input <path.jsonl>                     Calibration JSONL file (alias: --dataset)
  --from-overrides <overrides.jsonl>       Zero-GPU closed-loop calibration from ShadowOverrideLogger JSONL
  --base-input <cal.jsonl>                 Optional base calibration JSONL merged with --from-overrides
  --allow-override-only                    Explicitly allow calibrating from overrides with 0 human_confirmed rows
  --backend <llama|vllm|ollama>            Live scoring backend adapter (default: llama)
  --socket <path.sock>                     Score un-logged rows via local Mode 0660 UDS server (0 GPU retraining)
  --url <http(s)://127.0.0.1:port>         Score un-logged rows via local loopback/LAN HTTP(S) server
  --allow-lan                              Allow RFC1918/mDNS/Compose LAN hosts with --url (still 0.0 B WAN)
  --allowed-lan-domains <suffix,...>       Explicit suffix allowlist for LAN DNS hosts (e.g. .svc,.svc.cluster.local)
  --upstream-ca <pem>                      Optional CA PEM bundle for verifying upstream HTTPS backends
  --upstream-cert <pem>                    Optional client certificate PEM for upstream mTLS
  --upstream-key <pem>                     Optional client private key PEM for upstream mTLS
  --model-id <id>                          Model identifier override (auto-discovered if omitted in live mode)
  --model-license <spdx>                   Optional explicit SPDX license identifier for Gate J
  --allow-unverified-local                 Allow non-PRC local models lacking Gate J metadata
  --api-key-env <ENV>                      Read Bearer API key from environment variable for LLM backend
  --header <Name: Value>                   Repeatable custom HTTP header for LLM backend
  --embedder-api-key-env <ENV>             Optional Bearer API key ENV for embedding sidecar
  --embedder-header <Name: Value>          Optional repeatable HTTP header for embedding sidecar
  --concurrency <1..32>                    Max concurrent requests in live calibration mode (default: 8)
  --embedder-socket <path.sock>            Optional local UDS embedding sidecar socket for OOD vectors
  --embedder-url <http(s)://...>           Optional local HTTP(S) embedding sidecar URL for OOD vectors
  --embedder-model-id <id>                 Embedder model identifier override (Gate J checked)
  --embedder-model-license <spdx>          Optional explicit SPDX license identifier for embedder Gate J check
  --ood-embedder-dim <N|full>              Requested embedder output dimension (default: full, omitting JSON "dimensions")
  --embedder-allow-lan                     Allow RFC1918/mDNS/Compose LAN host for --embedder-url
  --prompt-template <fmt>                  raw | chatml | gemma_turn | k2_horizon | granite4 | ministral3 | llama3 | allam | phi4 | mistral_v03 (auto-detected if omitted)
  --radix-base <2..62>                     Generalized Radix branching base (default: 16 for vllm/ollama, 62 for llama)
  --max-logprobs <2..20>                   Max token logprobs requested from vllm/ollama
  --timeout-ms <ms>                        HTTP/UDS timeout per live request (default: 60000)
  --prior-debiasing                        Enable live prior debiasing passes and stamp recommendedUsePriorDebiasing=true
  --no-prior-debiasing                     Disable prior debiasing (default) and stamp recommendedUsePriorDebiasing=false
  --recommended-use-prior-debiasing <bool> Explicitly stamp recommendedUsePriorDebiasing (true | false) on calibrator.json
  --auto-select-calibrator                 15-candidate OOF selection for l2Lambda & hierarchicalPriorStrength (default: on)
  --no-auto-select-calibrator              Disable OOF hyperparameter selection and use manual --l2-lambda / --hierarchical-prior-strength
  --stratify-by-cardinality                Separate choice/score cardinality strata on calibrator & conformal (k2 / k3_8 / score_k5 / k9_plus, default: on)
  --no-stratify-by-cardinality             Disable choice cardinality stratification
  --hierarchical-parent <mode>             language | primitive_cardinality (default: primitive_cardinality when stratified)
  --hierarchical-prior-strength <tau>      Shrink small-N strata toward parent temperature (disables auto-select unless --auto-select-calibrator)
  --min-temperature <float>                Floor temperature T >= minTemperature (min 0.15; compatible with auto-select)
  --ood-projection-dim <int>               Projection dim (auto: 64 if N >= 256 else 32 when dim > 64)
  --ood-projection-mode <mode>             pca_residual (default) | sparse_jl | leading_slice (Matryoshka)
  --ood-min-eigen-ratio <float>            Whitening eigenvalue floor ratio in (0, 1] (default: 1e-4)
  --ood-l2-normalize                       L2-normalize OOD vectors before whitening (default: off)
  --out-calibrator <path.json>             Output path for StratifiedTemperatureCalibrator
  --out-cot-calibrator <path.json>         Output path for System-2 CoT StratifiedTemperatureCalibrator (non-hit-cap rows)
  --out-cot-conformal <path.json>          Output path for System-2 CoT SplitConformalArtifact (non-hit-cap rows)
  --cot-max-tokens <16..2048>              Max thought tokens for live CoT calibration (default: 512, cap: 2048)
  --cot-trigger <mode>                     Selective trigger metadata check: conformal | confidence_threshold
  --cot-confidence-threshold <f>           Selective confidence threshold validation if provided
  --cot-brevity-profile <mode>             System-2 brevity instruction for live CoT collection: concise | standard (default: concise)
  --out-conformal <path.json>              Output path for SplitConformalArtifact
  --out-ood <path.json>                    Output path for OodIndexArtifact
  --alpha <float>                          Miscoverage rate in (0, 1) (default: 0.10)
  --method <lac|raps>                      Split Conformal method (default: lac)
  --delta <float>                          OOD quantile level in (0, 1) (default: 0.05)
  --feature-source <source>                native_hidden_state | external_embedder | signed_ngram_jl_128d
  --min-stratum-samples <int>              Minimum samples per stratum (default: 20)
  --min-language-samples <int>             Minimum samples per language for conformal (default: 20)
  --min-ood-language-samples <int>         Minimum samples per language for OOD sub-index (default: 20)
  --ood-cv-folds <int>                     Out-of-fold CV folds for OOD threshold tau (default: 5 when N >= 25 else 1)
  --ood-cv-group-duplicates                Group clustered near-duplicate calibration templates together within OOD CV folds
  --num-folds <int>                        Stratified OOF folds (default: 5)
  --l2-lambda <float>                      Manual L2 penalty on ln(T) (disables auto-select unless --auto-select-calibrator)
  --objective <nll|nll_brier>              Strictly proper calibration objective (compatible with auto-select)
  --raps-lambda <float>                    RAPS regularization penalty (default: 0.01)
  --raps-k-reg <int>                       RAPS rank regularization cutoff (default: 1)
  --half-life-days <days>                  Time-weighted N_eff & NexCP exponential recency half-life in days
  --reference-timestamp <iso>              Explicit ISO-8601 reference timestamp for recency weighting
  --dry-run                                Validate dataset/overrides schema and exit without writing artifacts
  --checkpoint <path.jsonl>                Persist per-row live scoring progress for crash-safe resumption
  --resume                                 Resume live scoring from an existing --checkpoint JSONL file
  --disjoint-conformal-split               Reserve a disjoint split for conformal calibration (no OOF reuse)
  --selection-metric <nll|brier|nll_brier> OOF calibrator hyperparameter selection metric (default: nll, or nll_brier when --objective nll_brier)
  --auroc-guard-mode <mode>                Mistake-AUROC non-regression guard: fold_oof (default) | oof | deployed (in-sample)
  --json                                   Print structured JSON summary to stdout
`;

function isValidFeatureSource(value: unknown): value is OodFeatureSource {
  return (
    value === 'native_hidden_state' ||
    value === 'external_embedder' ||
    value === 'signed_ngram_jl_128d'
  );
}

function parseOptionsField(rawOptions: unknown, lineNumber: number): Record<string, string> | undefined {
  if (rawOptions === undefined) {
    return undefined;
  }
  if (Array.isArray(rawOptions)) {
    const out: Record<string, string> = {};
    for (const item of rawOptions) {
      if (
        typeof item === 'object' &&
        item !== null &&
        typeof (item as Record<string, unknown>).key === 'string' &&
        typeof (item as Record<string, unknown>).description === 'string'
      ) {
        out[(item as Record<string, unknown>).key as string] =
          (item as Record<string, unknown>).description as string;
      } else {
        throw new Error(`Line ${lineNumber}: "options" array entries require string "key" and "description".`);
      }
    }
    return out;
  }
  if (typeof rawOptions === 'object' && rawOptions !== null) {
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(rawOptions)) {
      if (typeof v !== 'string') {
        throw new Error(`Line ${lineNumber}: "options.${k}" description must be a string.`);
      }
      out[k] = v;
    }
    return out;
  }
  throw new Error(`Line ${lineNumber}: "options" must be a record or array.`);
}

function parseCalibrationRow(
  raw: Record<string, unknown>,
  lineNumber: number,
): CalibrationJsonlRow {
  const contextTextRaw = raw.contextText ?? raw.text ?? raw.context_text;
  if (typeof contextTextRaw !== 'string' || contextTextRaw.trim().length === 0) {
    throw new Error(`Line ${lineNumber}: "contextText" must be a non-empty string.`);
  }
  const contextText = contextTextRaw;

  const rawInstructions = typeof raw.instructions === 'string' ? raw.instructions : undefined;
  let language: LanguageTag;
  if (raw.language !== undefined) {
    if (raw.language !== 'en' && raw.language !== 'ar') {
      throw new Error(`Line ${lineNumber}: "language" must be "en" or "ar".`);
    }
    language = raw.language;
  } else {
    language = detectDominantLanguage(contextText, rawInstructions);
  }

  const rawQType = raw.type ?? raw.questionType ?? raw.primitive;
  const qType = rawQType === 'boolean' ? 'noul' : rawQType;
  if (qType !== 'noul' && qType !== 'choice' && qType !== 'score') {
    throw new Error(`Line ${lineNumber}: "type" must be "noul", "boolean", "choice", or "score".`);
  }

  let logits: number[] | undefined;
  if (raw.logits !== undefined) {
    if (
      !Array.isArray(raw.logits) ||
      raw.logits.length < 2 ||
      raw.logits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Line ${lineNumber}: "logits" must be an array of >= 2 finite numbers.`);
    }
    logits = raw.logits as number[];
  }

  let cotLogits: number[] | undefined;
  const rawCotLogits = raw.cotLogits ?? raw.cot_logits;
  if (rawCotLogits !== undefined) {
    if (
      !Array.isArray(rawCotLogits) ||
      rawCotLogits.length < 2 ||
      (logits !== undefined && rawCotLogits.length !== logits.length) ||
      rawCotLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(
        `Line ${lineNumber}: "cotLogits" must be an array of >= 2 finite numbers matching "logits".`,
      );
    }
    cotLogits = rawCotLogits as number[];
  }

  const rawCotHitCap = raw.cotHitCap ?? raw.cot_hit_cap;
  let cotHitCap: boolean | undefined;
  if (rawCotHitCap !== undefined) {
    if (typeof rawCotHitCap !== 'boolean') {
      throw new Error(`Line ${lineNumber}: "cotHitCap" must be a boolean.`);
    }
    cotHitCap = rawCotHitCap;
  }

  let priorLogits: number[] | undefined;
  const rawPrior = raw.priorLogits ?? raw.prior_logits;
  if (rawPrior !== undefined) {
    if (
      !Array.isArray(rawPrior) ||
      (logits !== undefined && rawPrior.length !== logits.length) ||
      rawPrior.length < 2 ||
      rawPrior.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(
        `Line ${lineNumber}: "priorLogits" must be an array of finite numbers matching "logits".`,
      );
    }
    priorLogits = rawPrior as number[];
  }

  const options = parseOptionsField(raw.options, lineNumber);

  let levels: number[] | undefined;
  if (raw.levels !== undefined) {
    if (
      !Array.isArray(raw.levels) ||
      raw.levels.length < 2 ||
      raw.levels.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Line ${lineNumber}: "levels" must be an array of >= 2 finite numbers.`);
    }
    levels = raw.levels as number[];
  }

  const rawLabelIndex = raw.labelIndex ?? raw.target_index;
  let labelIndex: number | undefined;
  if (rawLabelIndex !== undefined) {
    if (
      typeof rawLabelIndex !== 'number' ||
      !Number.isInteger(rawLabelIndex) ||
      rawLabelIndex < 0 ||
      (logits !== undefined && rawLabelIndex >= logits.length)
    ) {
      throw new Error(`Line ${lineNumber}: "labelIndex" is out of bounds.`);
    }
    labelIndex = rawLabelIndex;
  }

  let expectedAnswer: string | undefined;
  if (raw.expectedAnswer !== undefined && raw.expectedAnswer !== null) {
    expectedAnswer =
      typeof raw.expectedAnswer === 'boolean'
        ? raw.expectedAnswer
          ? 'yes'
          : 'no'
        : String(raw.expectedAnswer);
    if (qType === 'noul') {
      const lower = expectedAnswer.trim().toLowerCase();
      if (lower === 'yes' || lower === 'true') {
        expectedAnswer = 'yes';
      } else if (lower === 'no' || lower === 'false') {
        expectedAnswer = 'no';
      }
    }
  }
  if (labelIndex === undefined && expectedAnswer === undefined) {
    throw new Error(`Line ${lineNumber}: calibration row requires "labelIndex" or "expectedAnswer".`);
  }

  let vector: number[] | undefined;
  const rawVector = raw.vector ?? raw.embedding;
  if (rawVector !== undefined) {
    if (
      !Array.isArray(rawVector) ||
      rawVector.length === 0 ||
      rawVector.some((v) => typeof v !== 'number' || !Number.isFinite(v))
    ) {
      throw new Error(`Line ${lineNumber}: "vector" must be a non-empty array of finite numbers.`);
    }
    vector = rawVector as number[];
  }

  let featureSource: OodFeatureSource | undefined;
  if (raw.featureSource !== undefined) {
    if (!isValidFeatureSource(raw.featureSource)) {
      throw new Error(`Line ${lineNumber}: invalid featureSource "${String(raw.featureSource)}".`);
    }
    featureSource = raw.featureSource;
  }

  const domainRaw = raw.prompt_domain === undefined ? raw.domain : raw.prompt_domain;
  const domain = typeof domainRaw === 'string' && domainRaw.trim().length > 0 ? domainRaw : undefined;
  const id = typeof raw.id === 'string' && raw.id.trim().length > 0 ? raw.id : undefined;
  const instructions =
    typeof raw.instructions === 'string' && raw.instructions.trim().length > 0
      ? raw.instructions
      : undefined;
  const timestampIso =
    typeof raw.timestampIso === 'string' && raw.timestampIso.trim().length > 0
      ? raw.timestampIso
      : undefined;

  return {
    ...(id !== undefined ? { id } : {}),
    language,
    type: qType,
    contextText,
    ...(domain !== undefined ? { domain } : {}),
    ...(instructions !== undefined ? { instructions } : {}),
    ...(options !== undefined ? { options } : {}),
    ...(levels !== undefined ? { levels } : {}),
    ...(logits !== undefined ? { logits } : {}),
    ...(cotLogits !== undefined ? { cotLogits } : {}),
    ...(cotHitCap !== undefined ? { cotHitCap } : {}),
    ...(priorLogits !== undefined ? { priorLogits } : {}),
    ...(labelIndex !== undefined ? { labelIndex } : {}),
    ...(expectedAnswer !== undefined ? { expectedAnswer } : {}),
    ...(vector !== undefined ? { vector } : {}),
    ...(featureSource !== undefined ? { featureSource } : {}),
    ...(timestampIso !== undefined ? { timestampIso } : {}),
  };
}

function buildCalQuestionSpec(
  row: CalibrationJsonlRow,
  lineNumber: number,
): { readonly spec: QuestionSpec; readonly optionKeys: readonly string[]; readonly labelIndex: number } {
  let spec: QuestionSpec;
  let optionKeys: readonly string[];

  if (row.type === 'noul') {
    spec = {
      type: 'noul',
      instructions:
        row.instructions ??
        (row.language === 'ar'
          ? 'هل ينطبق الشرط المذكور على النص المعطى؟'
          : 'Does the specified condition hold for the given text?'),
    };
    optionKeys = ['yes', 'no'];
  } else if (row.type === 'score') {
    const numLevels = row.levels?.length ?? row.logits?.length ?? 5;
    const levels = row.levels ?? Array.from({ length: numLevels }, (_, idx) => idx + 1);
    spec = {
      type: 'score',
      instructions:
        row.instructions ??
        (row.language === 'ar' ? 'قيّم الدرجة المناسبة.' : 'Assign the ordinal score level.'),
      levels,
    };
    optionKeys = levels.map((v) => String(v));
  } else {
    if (row.options === undefined) {
      throw new Error(`Line ${lineNumber}: choice row without precomputed logits requires "options".`);
    }
    spec = {
      type: 'choice',
      instructions:
        row.instructions ??
        (row.language === 'ar' ? 'اختر الفئة الأنسب.' : 'Select the best matching option.'),
      options: row.options,
    };
    optionKeys = Object.keys(row.options);
  }

  let resolvedLabel = row.labelIndex;
  if (resolvedLabel === undefined && row.expectedAnswer !== undefined) {
    const idx = optionKeys.indexOf(row.expectedAnswer);
    if (idx < 0) {
      throw new Error(
        `Line ${lineNumber}: expectedAnswer "${row.expectedAnswer}" not found in options [${optionKeys.join(', ')}].`,
      );
    }
    resolvedLabel = idx;
  }
  if (resolvedLabel === undefined || resolvedLabel < 0 || resolvedLabel >= optionKeys.length) {
    throw new Error(`Line ${lineNumber}: resolved labelIndex (${String(resolvedLabel)}) out of bounds.`);
  }

  return { spec, optionKeys, labelIndex: resolvedLabel };
}

const FORBIDDEN_OVERRIDE_VECTOR_KEYS = new Set([
  'embedding',
  'hiddenState',
  'hidden_state',
  'pooledHiddenState',
  'pooled_hidden_state',
  'rawHiddenState',
  'raw_hidden_state',
  'penultimateEmbedding',
  'penultimate_embedding',
  'vector',
]);

function parseOverrideRowsForCalibration(
  rawRows: ReadonlyArray<{ readonly lineNumber: number; readonly record: Record<string, unknown> }>,
): {
  readonly rows: Array<{ readonly lineNumber: number; readonly row: CalibrationJsonlRow }>;
  readonly filteredAutoEscalations: number;
  readonly humanConfirmedCount: number;
  readonly humanOverrideCount: number;
} {
  const rows: Array<{ readonly lineNumber: number; readonly row: CalibrationJsonlRow }> = [];
  let filteredAutoEscalations = 0;
  let humanConfirmedCount = 0;
  let humanOverrideCount = 0;

  for (const { lineNumber, record: rawRecord } of rawRows) {
    for (const key of Object.keys(rawRecord)) {
      if (FORBIDDEN_OVERRIDE_VECTOR_KEYS.has(key) && rawRecord[key] !== undefined) {
        const err = new Error(
          `ERR_RAW_HIDDEN_STATE_FORBIDDEN: override log line ${lineNumber} contains forbidden raw vector field "${key}".`,
        ) as Error & { code: string };
        err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
        throw err;
      }
    }

    const record: Record<string, unknown> =
      rawRecord.schemaVersion === 2 &&
      typeof rawRecord.payload === 'object' &&
      rawRecord.payload !== null &&
      !Array.isArray(rawRecord.payload)
        ? (rawRecord.payload as Record<string, unknown>)
        : rawRecord;

    if (record !== rawRecord) {
      for (const key of Object.keys(record)) {
        if (FORBIDDEN_OVERRIDE_VECTOR_KEYS.has(key) && record[key] !== undefined) {
          const err = new Error(
            `ERR_RAW_HIDDEN_STATE_FORBIDDEN: override log line ${lineNumber} contains forbidden raw vector field "${key}".`,
          ) as Error & { code: string };
          err.code = 'ERR_RAW_HIDDEN_STATE_FORBIDDEN';
          throw err;
        }
      }
    }

    const eventKind = record.eventKind;
    if (
      eventKind !== undefined &&
      eventKind !== 'human_override' &&
      eventKind !== 'human_confirmed' &&
      eventKind !== 'auto_escalation' &&
      eventKind !== 'verdict_audit' &&
      eventKind !== 'chain_rotation_checkpoint' &&
      eventKind !== 'chain_key_rotation'
    ) {
      throw new Error(`Override log line ${lineNumber}: invalid eventKind "${String(eventKind)}".`);
    }
    if (
      eventKind === 'auto_escalation' ||
      eventKind === 'verdict_audit' ||
      eventKind === 'chain_rotation_checkpoint' ||
      eventKind === 'chain_key_rotation'
    ) {
      if (eventKind === 'auto_escalation') {
        filteredAutoEscalations += 1;
      }
      continue;
    }

    const humanSelected = record.humanSelectedOption;
    const modelTop = record.modelTopOption;
    if (typeof humanSelected !== 'string' || humanSelected.trim().length === 0) {
      throw new Error(`Override log line ${lineNumber}: missing non-empty "humanSelectedOption".`);
    }
    if (typeof modelTop !== 'string' || modelTop.trim().length === 0) {
      throw new Error(`Override log line ${lineNumber}: missing non-empty "modelTopOption".`);
    }

    if (eventKind === 'human_confirmed' || (eventKind === undefined && humanSelected === modelTop)) {
      humanConfirmedCount += 1;
    } else {
      humanOverrideCount += 1;
    }

    const language = record.language;
    if (language !== 'en' && language !== 'ar') {
      throw new Error(`Override log line ${lineNumber}: "language" must be "en" or "ar".`);
    }

    const rawContext =
      typeof record.contextSnippet === 'string' && record.contextSnippet.trim().length > 0
        ? record.contextSnippet
        : typeof record.contextText === 'string' && record.contextText.trim().length > 0
          ? record.contextText
          : `override:${String(record.requestSha256 ?? lineNumber)}`;

    let optionKeys: string[] | undefined;
    if (record.optionKeys !== undefined) {
      if (!Array.isArray(record.optionKeys) || record.optionKeys.some((k) => typeof k !== 'string' || k.length === 0)) {
        throw new Error(`Override log line ${lineNumber}: invalid "optionKeys" array.`);
      }
      optionKeys = record.optionKeys as string[];
    }

    let qType: QuestionPrimitiveType;
    if (record.questionType === 'noul' || record.questionType === 'choice' || record.questionType === 'score') {
      qType = record.questionType;
    } else if (
      optionKeys === undefined &&
      (humanSelected === 'yes' || humanSelected === 'no') &&
      (modelTop === 'yes' || modelTop === 'no')
    ) {
      qType = 'noul';
      optionKeys = ['yes', 'no'];
    } else if (optionKeys !== undefined) {
      qType = 'choice';
    } else {
      throw new Error(
        `Override log line ${lineNumber}: "questionType" and "optionKeys" are required for non-binary override rows.`,
      );
    }

    if (qType === 'noul' && optionKeys === undefined) {
      optionKeys = ['yes', 'no'];
    }
    if (optionKeys === undefined || optionKeys.length < 2) {
      throw new Error(`Override log line ${lineNumber}: requires at least 2 optionKeys.`);
    }

    const labelIndex = optionKeys.indexOf(humanSelected);
    if (labelIndex < 0) {
      throw new Error(
        `Override log line ${lineNumber}: humanSelectedOption "${humanSelected}" not found in optionKeys [${optionKeys.join(', ')}].`,
      );
    }

    let logits: number[] | undefined;
    if (record.debiasedLogits !== undefined) {
      if (
        !Array.isArray(record.debiasedLogits) ||
        record.debiasedLogits.length !== optionKeys.length ||
        record.debiasedLogits.length > 255 ||
        record.debiasedLogits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        throw new Error(
          `Override log line ${lineNumber}: "debiasedLogits" must be an array of ${optionKeys.length} finite numbers (<= 255).`,
        );
      }
      logits = record.debiasedLogits as number[];
    }

    const options =
      qType === 'choice'
        ? Object.fromEntries(optionKeys.map((k) => [k, k]))
        : undefined;
    const levels =
      qType === 'score'
        ? optionKeys.map((k, idx) => {
            const parsedNum = Number(k);
            return Number.isFinite(parsedNum) ? parsedNum : idx + 1;
          })
        : undefined;

    const domain =
      typeof record.domain === 'string' && record.domain.trim().length > 0 ? record.domain : undefined;
    const id =
      typeof record.questionId === 'string' && record.questionId.trim().length > 0
        ? record.questionId
        : undefined;
    const timestampIso =
      typeof record.timestampIso === 'string' && record.timestampIso.trim().length > 0
        ? record.timestampIso
        : undefined;

    rows.push({
      lineNumber,
      row: {
        ...(id !== undefined ? { id } : {}),
        language,
        type: qType,
        contextText: rawContext,
        ...(domain !== undefined ? { domain } : {}),
        ...(options !== undefined ? { options } : {}),
        ...(levels !== undefined ? { levels } : {}),
        ...(logits !== undefined ? { logits } : {}),
        labelIndex,
        expectedAnswer: humanSelected,
        ...(timestampIso !== undefined ? { timestampIso } : {}),
      },
    });
  }

  return {
    rows,
    filteredAutoEscalations,
    humanConfirmedCount,
    humanOverrideCount,
  };
}

/**
 * Executes `j-decision calibrate`: fits stratified/hierarchical temperature scaling,
 * Split Conformal quantiles (from OOF calibrated probabilities), and Ledoit-Wolf whitened
 * Mahalanobis OOD Ball-Tree — either from precomputed logits, live via bounded concurrent
 * UDS/loopback requests (`--socket`/`--url`), or zero-GPU closed-loop `--from-overrides` logs.
 */
export async function runCalibrateCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<CalibrateCommandResult> {
  const t0 = performance.now();
  const parsed = parseCliFlags(args, CALIBRATE_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(CALIBRATE_USAGE);
    throw new CliUsageError('Help requested.');
  }
  const priorDebiasing = parsed.booleans.has('prior-debiasing');
  const noPriorDebiasing = parsed.booleans.has('no-prior-debiasing');
  if (priorDebiasing && noPriorDebiasing) {
    throw new CliUsageError('Cannot combine "--prior-debiasing" and "--no-prior-debiasing".');
  }

  const inputPath = parseAliasedValueFlag(parsed, 'input', 'dataset');
  const fromOverridesPath = parsed.values.get('from-overrides');
  const baseInputPath = parsed.values.get('base-input');
  const allowOverrideOnly = parsed.booleans.has('allow-override-only');
  const dryRun = parsed.booleans.has('dry-run');
  const checkpointPath = parsed.values.get('checkpoint');
  const resumeRequested = parsed.booleans.has('resume');
  if (resumeRequested && checkpointPath === undefined) {
    throw new CliUsageError('"--resume" requires "--checkpoint <path.jsonl>".');
  }

  if (inputPath === undefined && fromOverridesPath === undefined) {
    throw new CliUsageError('Missing required "--input <cal.jsonl>" or "--from-overrides <overrides.jsonl>" flag.');
  }
  if (inputPath !== undefined && fromOverridesPath !== undefined) {
    throw new CliUsageError('Specify either "--input <path>" or "--from-overrides <path>", not both.');
  }
  if (baseInputPath !== undefined && fromOverridesPath === undefined) {
    throw new CliUsageError('"--base-input <cal.jsonl>" requires "--from-overrides <overrides.jsonl>".');
  }

  if (dryRun && inputPath !== undefined) {
    const validation = await validateCalibrationDatasetFile(inputPath, {
      minSamples: 2,
      minLanguageSamples: 1,
    });
    if (!validation.ok) {
      throw new DecisionValidationError(
        'ERR_INVALID_REQUEST',
        `Calibration dry-run failed with ${validation.errorCount} schema error(s): ${validation.errors
          .slice(0, 5)
          .map((e) => `line ${e.lineNumber}: ${e.message}`)
          .join('; ')}`,
      );
    }
    const durationMs = Math.round((performance.now() - t0) * 100) / 100;
    if (parsed.booleans.has('json')) {
      io.stdout(
        `${JSON.stringify(
          {
            ok: true,
            dryRun: true,
            durationMs,
            wanEgressBytes: 0,
            validation,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      io.stdout(
        `j-decision calibrate --dry-run: PASS (${validation.validRows} valid rows, en=${validation.byLanguage.en}, ar=${validation.byLanguage.ar}, liveScoringRequired=${validation.requiresLiveScoring}, warnings=${validation.warningCount})\n`,
      );
    }
    return {
      ok: true,
      dryRun: true,
      dryRunValidation: validation,
      mode: validation.requiresLiveScoring ? 'live_llama_server' : 'precomputed_jsonl',
      sampleCount: validation.validRows,
      durationMs,
      outputTokens: 0,
      wanEgressBytes: 0,
      datasetSha256: computeCanonicalSha256({ inputPath, validRows: validation.validRows }),
      writtenPaths: {},
    } as unknown as CalibrateCommandResult;
  }

  if (dryRun && fromOverridesPath !== undefined) {
    const rawOverrideRows = await readJsonlFile(fromOverridesPath);
    const parsedOverrides = parseOverrideRowsForCalibration(rawOverrideRows);
    if (
      baseInputPath === undefined &&
      parsedOverrides.humanConfirmedCount === 0 &&
      !allowOverrideOnly
    ) {
      throw new DecisionValidationError(
        'ERR_CALIBRATION_SELECTION_BIAS',
        `Cannot calibrate solely from override-only rows (human_confirmed=0 across ${parsedOverrides.rows.length} retained rows) without --base-input or explicit --allow-override-only.`,
        {
          fromOverridesPath,
          retainedOverrideRows: parsedOverrides.rows.length,
          filteredAutoEscalations: parsedOverrides.filteredAutoEscalations,
          humanConfirmedCount: parsedOverrides.humanConfirmedCount,
          humanOverrideCount: parsedOverrides.humanOverrideCount,
        },
      );
    }
    let baseCount = 0;
    let enCount = 0;
    let arCount = 0;
    let requiresLiveScoring = false;
    for (const entry of parsedOverrides.rows) {
      if (entry.row.language === 'en') enCount += 1;
      else arCount += 1;
      if (entry.row.logits === undefined) requiresLiveScoring = true;
    }
    if (baseInputPath !== undefined) {
      const baseValidation = await validateCalibrationDatasetFile(baseInputPath, {
        minSamples: 1,
        minLanguageSamples: 1,
      });
      if (!baseValidation.ok) {
        throw new DecisionValidationError(
          'ERR_INVALID_REQUEST',
          `Base calibration dry-run failed with ${baseValidation.errorCount} schema error(s): ${baseValidation.errors
            .slice(0, 5)
            .map((e) => `line ${e.lineNumber}: ${e.message}`)
            .join('; ')}`,
        );
      }
      baseCount = baseValidation.validRows;
      enCount += baseValidation.byLanguage.en;
      arCount += baseValidation.byLanguage.ar;
      requiresLiveScoring = requiresLiveScoring || baseValidation.requiresLiveScoring;
    }
    const totalRows = baseCount + parsedOverrides.rows.length;
    if (totalRows === 0) {
      throw new DecisionValidationError(
        'ERR_INSUFFICIENT_CAL_SAMPLES',
        'No usable calibration samples remained after filtering auto_escalation entries.',
      );
    }
    const durationMs = Math.round((performance.now() - t0) * 100) / 100;
    const summaryObj: OverrideCalibrationSummary = {
      sourcePath: fromOverridesPath,
      ...(baseInputPath !== undefined ? { baseInputPath } : {}),
      totalOverrideRowsRead: rawOverrideRows.length,
      filteredAutoEscalations: parsedOverrides.filteredAutoEscalations,
      retainedOverrideRows: parsedOverrides.rows.length,
      humanConfirmedCount: parsedOverrides.humanConfirmedCount,
      humanOverrideCount: parsedOverrides.humanOverrideCount,
      baseSampleCount: baseCount,
      allowOverrideOnly,
    };
    if (parsed.booleans.has('json')) {
      io.stdout(
        `${JSON.stringify(
          {
            ok: true,
            dryRun: true,
            durationMs,
            wanEgressBytes: 0,
            sampleCount: totalRows,
            byLanguage: { en: enCount, ar: arCount },
            requiresLiveScoring,
            overrideSummary: summaryObj,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      io.stdout(
        `j-decision calibrate --from-overrides --dry-run: PASS (${totalRows} valid rows, en=${enCount}, ar=${arCount}, liveScoringRequired=${requiresLiveScoring})\n`,
      );
    }
    return {
      ok: true,
      dryRun: true,
      mode: requiresLiveScoring ? 'live_llama_server' : 'precomputed_jsonl',
      sampleCount: totalRows,
      durationMs,
      outputTokens: 0,
      wanEgressBytes: 0,
      datasetSha256: computeCanonicalSha256({ fromOverridesPath, totalRows }),
      writtenPaths: {},
      overrideSummary: summaryObj,
    } as unknown as CalibrateCommandResult;
  }

  const socketPath = parsed.values.get('socket');
  const url = parseAliasedValueFlag(parsed, 'url', 'backend-url');
  if (socketPath !== undefined && url !== undefined) {
    throw new CliUsageError('Specify either "--socket <path>" or "--url <url>", not both.');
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

  const promptTemplate = parsePromptTemplateFlag(parsed.values.get('prompt-template'));
  const timeoutMs = parseFiniteNumberFlag(parsed.values, 'timeout-ms', 60_000, { min: 100 });
  const modelId = parsed.values.get('model-id');
  const modelLicense = parsed.values.get('model-license');
  const allowNonOsiLicense = parsed.booleans.has('allow-non-osi-license');
  const allowUnverifiedLocal = parsed.booleans.has('allow-unverified-local');
  const headers = parseHeadersAndApiKey(parsed);
  const concurrency = parseIntegerFlag(parsed.values, 'concurrency', 8, { min: 1, max: 32 });
  const cotPolicy = parseCotPolicyFromFlags(parsed);
  const cotMaxTokens = cotPolicy?.maxThoughtTokens ?? 512;
  const cotBrevityProfile: CotBrevityProfile = cotPolicy?.brevityProfile ?? 'concise';

  const maxLogprobs = parsed.values.has('max-logprobs')
    ? parseIntegerFlag(parsed.values, 'max-logprobs', 16, { min: 2, max: 20 })
    : undefined;
  const radixBase = parsed.values.has('radix-base')
    ? parseIntegerFlag(parsed.values, 'radix-base', 16, { min: 2, max: 62 })
    : undefined;
  const usePriorDebiasing = priorDebiasing;
  if (
    parsed.booleans.has('stratify-by-cardinality') &&
    parsed.booleans.has('no-stratify-by-cardinality')
  ) {
    throw new CliUsageError('Cannot combine "--stratify-by-cardinality" and "--no-stratify-by-cardinality".');
  }
  const stratifyByCardinality =
    !parsed.booleans.has('no-stratify-by-cardinality') &&
    !args.includes('--stratify-by-cardinality=false');

  if (
    parsed.booleans.has('auto-select-calibrator') &&
    parsed.booleans.has('no-auto-select-calibrator')
  ) {
    throw new CliUsageError('Cannot combine "--auto-select-calibrator" and "--no-auto-select-calibrator".');
  }
  const autoSelectExplicitTrue = parsed.booleans.has('auto-select-calibrator');
  const autoSelectDisabled =
    parsed.booleans.has('no-auto-select-calibrator') ||
    args.includes('--auto-select-calibrator=false');
  const manualCalFlagProvided =
    parsed.values.has('l2-lambda') ||
    parsed.values.has('hierarchical-prior-strength');
  const autoSelectCalibrator =
    !autoSelectDisabled && (autoSelectExplicitTrue || !manualCalFlagProvided);

  const rawHierarchicalParent = parsed.values.get('hierarchical-parent');
  let hierarchicalParent: HierarchicalParentMode | undefined;
  if (rawHierarchicalParent !== undefined) {
    if (rawHierarchicalParent !== 'language' && rawHierarchicalParent !== 'primitive_cardinality') {
      throw new CliUsageError(
        `Invalid "--hierarchical-parent" value "${rawHierarchicalParent}"; expected "language" or "primitive_cardinality".`,
      );
    }
    hierarchicalParent = rawHierarchicalParent;
  }
  const hierarchicalPriorStrength = parseFiniteNumberFlag(
    parsed.values,
    'hierarchical-prior-strength',
    0,
    { min: 0 },
  );
  const minTemperature = parsed.values.has('min-temperature')
    ? parseFiniteNumberFlag(parsed.values, 'min-temperature', 1.0, {
        min: MIN_ALLOWED_TEMPERATURE,
      })
    : undefined;
  const explicitOodProjectionDim = parsed.values.has('ood-projection-dim')
    ? Math.trunc(parseFiniteNumberFlag(parsed.values, 'ood-projection-dim', 128, { min: 1 }))
    : undefined;
  const explicitOodMinEigenRatio = parsed.values.has('ood-min-eigen-ratio')
    ? parseFiniteNumberFlag(parsed.values, 'ood-min-eigen-ratio', 1e-4, { min: 0, max: 1 })
    : undefined;
  if (
    explicitOodMinEigenRatio !== undefined &&
    (!Number.isFinite(explicitOodMinEigenRatio) ||
      explicitOodMinEigenRatio <= 0 ||
      explicitOodMinEigenRatio > 1)
  ) {
    throw new CliUsageError(
      `Invalid "--ood-min-eigen-ratio" value "${String(explicitOodMinEigenRatio)}"; expected number in (0, 1].`,
    );
  }
  const rawOodProjectionMode = parsed.values.get('ood-projection-mode');
  if (
    rawOodProjectionMode !== undefined &&
    rawOodProjectionMode !== 'pca_residual' &&
    rawOodProjectionMode !== 'sparse_jl' &&
    rawOodProjectionMode !== 'leading_slice'
  ) {
    throw new CliUsageError(
      `Invalid "--ood-projection-mode" value "${rawOodProjectionMode}"; expected "pca_residual", "sparse_jl", or "leading_slice".`,
    );
  }
  const oodProjectionMode: OodProjectionMode | undefined = rawOodProjectionMode;
  if (parsed.booleans.has('ood-l2-normalize') && parsed.booleans.has('no-ood-l2-normalize')) {
    throw new CliUsageError('Cannot combine "--ood-l2-normalize" and "--no-ood-l2-normalize".');
  }
  const oodL2Normalize =
    parsed.booleans.has('ood-l2-normalize') && !args.includes('--ood-l2-normalize=false');
  const oodCvGroupDuplicates =
    parsed.booleans.has('ood-cv-group-duplicates') && !args.includes('--ood-cv-group-duplicates=false');

  let recommendedUsePriorDebiasing: boolean | undefined;
  const rawRecPrior = parsed.values.get('recommended-use-prior-debiasing');
  if (rawRecPrior !== undefined) {
    if (rawRecPrior === 'true') {
      recommendedUsePriorDebiasing = true;
    } else if (rawRecPrior === 'false') {
      recommendedUsePriorDebiasing = false;
    } else {
      throw new CliUsageError(
        `Invalid "--recommended-use-prior-debiasing" value "${rawRecPrior}"; expected "true" or "false".`,
      );
    }
  }

  const outCalibrator = parsed.values.get('out-calibrator');
  const outCotCalibrator = parsed.values.get('out-cot-calibrator');
  const outCotConformal = parsed.values.get('out-cot-conformal');
  const outConformal = parsed.values.get('out-conformal');
  const outOod = parsed.values.get('out-ood');

  const alpha = parseFiniteNumberFlag(parsed.values, 'alpha', 0.1, {
    min: 0,
    max: 1,
    exclusiveBounds: true,
  });
  const delta = parseFiniteNumberFlag(parsed.values, 'delta', 0.05, {
    min: 0,
    max: 1,
    exclusiveBounds: true,
  });
  const minStratumSamples = Math.trunc(
    parseFiniteNumberFlag(parsed.values, 'min-stratum-samples', 20, { min: 2 }),
  );
  const minLanguageSamples = Math.trunc(
    parseFiniteNumberFlag(parsed.values, 'min-language-samples', 20, { min: 1 }),
  );
  const minOodLanguageSamples = Math.trunc(
    parseFiniteNumberFlag(parsed.values, 'min-ood-language-samples', 20, { min: 2 }),
  );
  const explicitOodCvFolds = parsed.values.has('ood-cv-folds')
    ? Math.trunc(parseFiniteNumberFlag(parsed.values, 'ood-cv-folds', 1, { min: 1, max: 20 }))
    : undefined;
  const numFolds = Math.trunc(
    parseFiniteNumberFlag(parsed.values, 'num-folds', 5, { min: 2 }),
  );
  const l2Lambda = parseFiniteNumberFlag(parsed.values, 'l2-lambda', 1e-3, { min: 0 });
  const rawObjective = parsed.values.get('objective') ?? 'nll';
  if (rawObjective !== 'nll' && rawObjective !== 'nll_brier') {
    throw new CliUsageError(`Invalid "--objective" value "${rawObjective}"; expected "nll" or "nll_brier".`);
  }
  const objective: CalibrationObjective = rawObjective;
  const rapsLambda = parseFiniteNumberFlag(parsed.values, 'raps-lambda', 0.01, { min: 0 });
  const rapsKReg = Math.trunc(
    parseFiniteNumberFlag(parsed.values, 'raps-k-reg', 1, { min: 1 }),
  );

  const methodRaw = parsed.values.get('method') ?? 'lac';
  if (methodRaw !== 'lac' && methodRaw !== 'raps') {
    throw new CliUsageError(`Invalid "--method" value "${methodRaw}"; expected "lac" or "raps".`);
  }
  const method: ConformalMethod = methodRaw;

  const featureSourceFlag = parsed.values.get('feature-source');
  if (featureSourceFlag !== undefined && !isValidFeatureSource(featureSourceFlag)) {
    throw new CliUsageError(
      `Invalid "--feature-source" value "${featureSourceFlag}"; expected native_hidden_state | external_embedder | signed_ngram_jl_128d.`,
    );
  }
  const halfLifeDays = parsed.values.has('half-life-days')
    ? parseFiniteNumberFlag(parsed.values, 'half-life-days', 30, {
        min: 0,
        exclusiveBounds: true,
      })
    : undefined;
  const referenceTimestampIso = parsed.values.get('reference-timestamp');
  if (halfLifeDays !== undefined && referenceTimestampIso === undefined) {
    throw new CliUsageError('"--reference-timestamp <iso>" is required when "--half-life-days" is provided.');
  }
  if (halfLifeDays === undefined && referenceTimestampIso !== undefined) {
    throw new CliUsageError('"--half-life-days <days>" is required when "--reference-timestamp" is provided.');
  }
  if (referenceTimestampIso !== undefined && !Number.isFinite(Date.parse(referenceTimestampIso))) {
    throw new CliUsageError(`Invalid "--reference-timestamp" ISO-8601 timestamp "${referenceTimestampIso}".`);
  }

  const embedderHeaders = parseEmbedderHeaders(parsed);
  const embedderModelLicense = parseEmbedderModelLicenseFlag(parsed);
  const oodEmbedderDim = parseOodEmbedderDimFlag(parsed.values.get('ood-embedder-dim'));
  const embedderSocket = parseAliasedValueFlag(parsed, 'embedder-socket', 'ood-embedder-socket');
  const embedderUrl = parseAliasedValueFlag(parsed, 'embedder-url', 'ood-embedder-url');
  const embedderModelId = parseAliasedValueFlag(parsed, 'embedder-model-id', 'ood-embedder-model-id');
  const embedderAllowLan = parseAliasedBooleanFlag(
    parsed,
    'embedder-allow-lan',
    'ood-embedder-allow-lan',
  );
  const embedderClient: LocalEmbedderClient | undefined = await resolveCliEmbedderClient({
    ...(embedderSocket !== undefined ? { socketPath: embedderSocket } : {}),
    ...(embedderUrl !== undefined ? { baseUrl: embedderUrl } : {}),
    allowLan: embedderAllowLan,
    ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
    ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
    ...(embedderModelId !== undefined ? { modelId: embedderModelId } : {}),
    ...(embedderModelLicense !== undefined ? { modelLicense: embedderModelLicense } : {}),
    ...(oodEmbedderDim.preserveFullDim
      ? { preserveFullDim: true }
      : { preserveFullDim: false, targetDim: oodEmbedderDim.targetDim! }),
    ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
    ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
    ...(embedderHeaders !== undefined ? { headers: embedderHeaders } : {}),
    timeoutMs,
    socketFlag: '--embedder-socket',
    urlFlag: '--embedder-url',
  });

  if (embedderClient !== undefined && featureSourceFlag === 'native_hidden_state') {
    await embedderClient.close();
    throw new CliUsageError(
      'Cannot combine "--feature-source native_hidden_state" with "--embedder-socket" or "--embedder-url".',
    );
  }

  let parsedRows: Array<{ readonly lineNumber: number; readonly row: CalibrationJsonlRow }>;
  let overrideSummary: OverrideCalibrationSummary | undefined;

  try {
    if (fromOverridesPath !== undefined) {
      const rawOverrideRows = await readJsonlFile(fromOverridesPath);
      const parsedOverrides = parseOverrideRowsForCalibration(rawOverrideRows);

      if (
        baseInputPath === undefined &&
        parsedOverrides.humanConfirmedCount === 0 &&
        !allowOverrideOnly
      ) {
        throw new DecisionValidationError(
          'ERR_CALIBRATION_SELECTION_BIAS',
          `Cannot calibrate solely from override-only rows (human_confirmed=0 across ${parsedOverrides.rows.length} retained rows) without --base-input or explicit --allow-override-only.`,
          {
            fromOverridesPath,
            retainedOverrideRows: parsedOverrides.rows.length,
            filteredAutoEscalations: parsedOverrides.filteredAutoEscalations,
            humanConfirmedCount: parsedOverrides.humanConfirmedCount,
            humanOverrideCount: parsedOverrides.humanOverrideCount,
          },
        );
      }

      let baseParsedRows: Array<{ readonly lineNumber: number; readonly row: CalibrationJsonlRow }> = [];
      if (baseInputPath !== undefined) {
        const rawBaseRows = await readJsonlFile(baseInputPath);
        baseParsedRows = rawBaseRows.map(({ lineNumber, record }) => ({
          lineNumber,
          row: parseCalibrationRow(record, lineNumber),
        }));
      }

      parsedRows = [...baseParsedRows, ...parsedOverrides.rows];
      if (parsedRows.length === 0) {
        throw new DecisionValidationError(
          'ERR_INSUFFICIENT_CAL_SAMPLES',
          'No usable calibration samples remained after filtering auto_escalation entries.',
        );
      }

      overrideSummary = {
        sourcePath: fromOverridesPath,
        ...(baseInputPath !== undefined ? { baseInputPath } : {}),
        totalOverrideRowsRead: rawOverrideRows.length,
        filteredAutoEscalations: parsedOverrides.filteredAutoEscalations,
        retainedOverrideRows: parsedOverrides.rows.length,
        humanConfirmedCount: parsedOverrides.humanConfirmedCount,
        humanOverrideCount: parsedOverrides.humanOverrideCount,
        baseSampleCount: baseParsedRows.length,
        allowOverrideOnly,
      };
    } else {
      const rawRows = await readJsonlFile(inputPath!);
      parsedRows = rawRows.map(({ lineNumber, record }) => ({
        lineNumber,
        row: parseCalibrationRow(record, lineNumber),
      }));
    }

    const activeInputLabel = fromOverridesPath ?? inputPath!;

    const isLiveServerMode = socketPath !== undefined || url !== undefined;
    const rowsMissingLogits = parsedRows.filter((entry) => entry.row.logits === undefined);
    if (rowsMissingLogits.length > 0 && !isLiveServerMode) {
      throw new CliUsageError(
        `Calibration row at line ${rowsMissingLogits[0]!.lineNumber} omits precomputed "logits"; supply --socket <path> or --url <http(s)://127.0.0.1:...> for live scoring.`,
      );
    }

    let explicitOrDiscoveredModelId = modelId;
    if (isLiveServerMode && explicitOrDiscoveredModelId === undefined) {
      const discovered = await discoverModelId({
        backendKind: parseCliBackendKind(parsed.values.get('backend')),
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

    const effectivePromptTemplate =
      promptTemplate ??
      (explicitOrDiscoveredModelId !== undefined
        ? detectPromptTemplateFromModelId(explicitOrDiscoveredModelId)
        : undefined);
    const collectCotOutputs = outCotCalibrator !== undefined || outCotConformal !== undefined;

    interface ResolvedCalRow {
      readonly language: LanguageTag;
      readonly type: QuestionPrimitiveType;
      readonly contextText: string;
      readonly logits: readonly number[];
      readonly cotLogits?: readonly number[];
      readonly cotHitCap?: boolean;
      readonly priorLogits?: readonly number[];
      readonly labelIndex: number;
      readonly vector?: readonly number[];
      readonly featureSource?: OodFeatureSource;
      readonly timestampIso?: string;
    }

    let resolvedRows: ResolvedCalRow[];
    let liveBackendKind: CliBackendKind | undefined;
    let resumedRowCount = 0;

    const computeCheckpointRowKey = (
      lineNumber: number,
      row: CalibrationJsonlRow,
      scoringConfig: {
        readonly backendKind: CliBackendKind;
        readonly modelId: string | null;
        readonly promptTemplate: string | null;
        readonly usePriorDebiasing: boolean;
        readonly effectiveRadixBase: number | null;
        readonly collectCotOutputs: boolean;
        readonly cotMaxTokens: number | null;
        readonly cotBrevityProfile: string | null;
        readonly embedderModelId: string | null;
        readonly featureSourceFlag: string | null;
      },
    ): string =>
      computeCanonicalSha256({
        lineNumber,
        id: row.id ?? null,
        language: row.language,
        type: row.type,
        contextText: row.contextText,
        domain: row.domain ?? null,
        instructions: row.instructions ?? null,
        options: row.options ?? null,
        levels: row.levels ?? null,
        labelIndex: row.labelIndex ?? null,
        expectedAnswer: row.expectedAnswer ?? null,
        scoringConfig,
      });

    const checkpointCache = new Map<string, ResolvedCalRow>();
    if (checkpointPath !== undefined) {
      await fs.mkdir(path.dirname(checkpointPath), { recursive: true });
      if (resumeRequested) {
        try {
          const ckptText = await fs.readFile(checkpointPath, 'utf8');
          for (const rawLine of ckptText.split('\n')) {
            const trimmed = rawLine.trim();
            if (trimmed.length === 0) continue;
            try {
              const obj = JSON.parse(trimmed) as {
                readonly rowKey?: unknown;
                readonly resolved?: unknown;
              };
              if (
                typeof obj.rowKey === 'string' &&
                typeof obj.resolved === 'object' &&
                obj.resolved !== null
              ) {
                const r = obj.resolved as ResolvedCalRow;
                if (Array.isArray(r.logits) && typeof r.labelIndex === 'number') {
                  checkpointCache.set(obj.rowKey, r);
                }
              }
            } catch {
              // Ignore truncated trailing checkpoint line from an interrupted prior run
            }
          }
        } catch (err) {
          if ((err as NodeJS.ErrnoException).code !== 'ENOENT') {
            throw err;
          }
        }
      } else {
        await fs.writeFile(checkpointPath, '', 'utf8');
      }
    }

    let checkpointWriteChain: Promise<void> = Promise.resolve();
    const appendCheckpointRow = (rowKey: string, lineNumber: number, resolved: ResolvedCalRow): Promise<void> => {
      if (checkpointPath === undefined) {
        return Promise.resolve();
      }
      const line = `${JSON.stringify({ rowKey, lineNumber, resolved })}\n`;
      checkpointWriteChain = checkpointWriteChain.then(() =>
        fs.appendFile(checkpointPath, line, 'utf8'),
      );
      return checkpointWriteChain;
    };

    if (isLiveServerMode) {
      let backend: CliScoringBackend | undefined;
      try {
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
          maxBatchConcurrency: concurrency,
          timeoutMs,
          preferNativeEndpoint: true,
          returnPooledHiddenState: true,
        });
        backend = built.backend;
        liveBackendKind = built.backendKind;
        const effectiveRadixBase =
          radixBase ??
          backend.recommendedRadixBase ??
          (built.backendKind === 'vllm' || built.backendKind === 'ollama' ? 16 : undefined);
        const checkpointScoringConfig = {
          backendKind: built.backendKind,
          modelId: explicitOrDiscoveredModelId ?? null,
          promptTemplate: effectivePromptTemplate ?? null,
          usePriorDebiasing,
          effectiveRadixBase: effectiveRadixBase ?? null,
          collectCotOutputs,
          cotMaxTokens: collectCotOutputs ? cotMaxTokens : null,
          cotBrevityProfile: collectCotOutputs ? cotBrevityProfile : null,
          embedderModelId: embedderClient !== undefined ? (embedderModelId ?? 'default') : null,
          featureSourceFlag: featureSourceFlag ?? null,
        };
        const priorInFlight = new Map<string, Promise<readonly number[]>>();

        resolvedRows = await runBoundedConcurrency(
          parsedRows,
          concurrency,
          async ({ lineNumber, row }): Promise<ResolvedCalRow> => {
            const rowKey = computeCheckpointRowKey(lineNumber, row, checkpointScoringConfig);
            const cached = checkpointCache.get(rowKey);
            if (cached !== undefined) {
              resumedRowCount += 1;
              return cached;
            }
            let logits = row.logits;
            let cotLogits = row.cotHitCap === true ? undefined : row.cotLogits;
            let cotHitCap = row.cotHitCap === true;
            let priorLogits = row.priorLogits;
            let labelIndex = row.labelIndex;
            let vector = row.vector;
            let featureSource = row.featureSource;

            const needSpec =
              logits === undefined ||
              labelIndex === undefined ||
              (collectCotOutputs && cotLogits === undefined && row.cotHitCap !== true);
            const specInfo = needSpec ? buildCalQuestionSpec(row, lineNumber) : undefined;
            if (labelIndex === undefined && specInfo !== undefined) {
              labelIndex = specInfo.labelIndex;
            }

            const qId = row.id ?? 'q';
            let compiledPrompt: CompiledQuestionPrompt | undefined;
            const ensureCompiled = (): CompiledQuestionPrompt => {
              if (compiledPrompt === undefined) {
                compiledPrompt = compileQuestionPrompt({
                  questionId: qId,
                  question: specInfo!.spec,
                  context: {
                    text: row.contextText,
                    language: row.language,
                    ...(row.domain !== undefined ? { domain: row.domain } : {}),
                  },
                  ...(effectivePromptTemplate !== undefined
                    ? { templateFormat: effectivePromptTemplate }
                    : {}),
                  ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
                });
              }
              return compiledPrompt;
            };

            if (logits === undefined) {
              const compiled = ensureCompiled();
              const fRes = await backend!.scoreQuestion(compiled);
              logits = compiled.options.map((opt) => {
                const val = fRes.optionKeyLogits[opt.key];
                if (typeof val !== 'number' || !Number.isFinite(val)) {
                  throw new Error(`Line ${lineNumber}: missing finite logit for option "${opt.key}".`);
                }
                return val;
              });

              if (vector === undefined && featureSourceFlag !== 'signed_ngram_jl_128d') {
                const normalizedOodContextText = normalizeTextForOod(row.contextText);
                if (embedderClient !== undefined) {
                  vector = Array.from(await embedderClient.embed(normalizedOodContextText));
                  featureSource = 'external_embedder';
                } else if (
                  fRes.pooledHiddenState !== undefined &&
                  fRes.pooledHiddenState.length > 0
                ) {
                  if (row.domain !== undefined || normalizedOodContextText !== row.contextText) {
                    // Extract OOD hidden state strictly domain-neutral (domain: undefined) and header-stripped
                    const oodCompiled = compileQuestionPrompt({
                      questionId: qId,
                      question: specInfo!.spec,
                      context: {
                        text: normalizedOodContextText,
                        language: row.language,
                      },
                      ...(effectivePromptTemplate !== undefined
                        ? { templateFormat: effectivePromptTemplate }
                        : {}),
                      ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
                    });
                    const oodRes = await backend!.scoreQuestion(oodCompiled);
                    vector =
                      oodRes.pooledHiddenState !== undefined && oodRes.pooledHiddenState.length > 0
                        ? oodRes.pooledHiddenState
                        : fRes.pooledHiddenState;
                  } else {
                    vector = fRes.pooledHiddenState;
                  }
                  featureSource = 'native_hidden_state';
                } else if (featureSourceFlag === 'native_hidden_state') {
                  throw new Error(
                    `Line ${lineNumber}: --feature-source native_hidden_state requested, but server did not return penultimate_embedding.`,
                  );
                }
              }

              if (usePriorDebiasing && priorLogits === undefined) {
                const priorCompiled = compileQuestionPrompt({
                  questionId: qId,
                  question: specInfo!.spec,
                  context: buildContentFreeContext(row.language, row.domain),
                  ...(effectivePromptTemplate !== undefined
                    ? { templateFormat: effectivePromptTemplate }
                    : {}),
                  ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
                });
                const cacheKey = priorCompiled.schemaHash;
                let priorPromise = priorInFlight.get(cacheKey);
                if (priorPromise === undefined) {
                  priorPromise = (async () => {
                    const pRes = await backend!.scoreQuestion(priorCompiled);
                    return priorCompiled.options.map((opt) => {
                      const val = pRes.optionKeyLogits[opt.key];
                      if (typeof val !== 'number' || !Number.isFinite(val)) {
                        throw new Error(
                          `Line ${lineNumber}: missing finite prior logit for "${opt.key}".`,
                        );
                      }
                      return val;
                    });
                  })();
                  priorInFlight.set(cacheKey, priorPromise);
                  priorPromise.catch(() => {
                    if (priorInFlight.get(cacheKey) === priorPromise) {
                      priorInFlight.delete(cacheKey);
                    }
                  });
                }
                priorLogits = await priorPromise;
              }
            } else if (
              vector === undefined &&
              embedderClient !== undefined &&
              featureSourceFlag !== 'signed_ngram_jl_128d'
            ) {
              vector = Array.from(await embedderClient.embed(normalizeTextForOod(row.contextText)));
              featureSource = 'external_embedder';
            }

            if (
              collectCotOutputs &&
              cotLogits === undefined &&
              row.cotHitCap !== true
            ) {
              if (typeof backend!.scoreQuestionWithThought !== 'function') {
                throw new Error(
                  `Active backend (${built.backendKind}) does not support scoreQuestionWithThought() required by --out-cot-calibrator / --out-cot-conformal.`,
                );
              }
              const compiled = ensureCompiled();
              const parts = buildThoughtPromptParts(compiled, { brevityProfile: cotBrevityProfile });
              const cotRes = await backend!.scoreQuestionWithThought(compiled, {
                maxThoughtTokens: cotMaxTokens,
                stopSequences: parts.thoughtStopSequences,
                brevityProfile: cotBrevityProfile,
                timeoutMs,
              });
              if (cotRes.cotHitCap === true) {
                cotHitCap = true;
              } else {
                cotLogits = compiled.options.map((opt) => {
                  const val = cotRes.tokenLogits[opt.token];
                  if (typeof val !== 'number' || !Number.isFinite(val)) {
                    throw new Error(
                      `Line ${lineNumber}: missing finite CoT logit for option "${opt.key}".`,
                    );
                  }
                  return val;
                });
              }
            }

            if (labelIndex === undefined || labelIndex >= logits.length) {
              throw new Error(
                `Line ${lineNumber}: labelIndex (${String(labelIndex)}) out of logits range.`,
              );
            }

            const resolvedItem: ResolvedCalRow = {
              language: row.language,
              type: row.type,
              contextText: row.contextText,
              logits,
              ...(cotLogits !== undefined ? { cotLogits } : {}),
              ...(cotHitCap ? { cotHitCap: true } : {}),
              ...(priorLogits !== undefined ? { priorLogits } : {}),
              labelIndex,
              ...(vector !== undefined ? { vector } : {}),
              ...(featureSource !== undefined ? { featureSource } : {}),
              ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
            };
            await appendCheckpointRow(rowKey, lineNumber, resolvedItem);
            return resolvedItem;
          },
        );
        await checkpointWriteChain;
      } finally {
        if (backend !== undefined) {
          await backend.close();
        }
      }
    } else {
      resolvedRows = await runBoundedConcurrency(
        parsedRows,
        embedderClient !== undefined ? concurrency : 1,
        async ({ lineNumber, row }): Promise<ResolvedCalRow> => {
          let labelIndex = row.labelIndex;
          if (labelIndex === undefined) {
            labelIndex = buildCalQuestionSpec(row, lineNumber).labelIndex;
          }
          const logits = row.logits!;
          if (labelIndex >= logits.length) {
            throw new Error(
              `Line ${lineNumber}: labelIndex (${labelIndex}) out of logits range [0, ${logits.length - 1}].`,
            );
          }
          let vector = row.vector;
          let featureSource = row.featureSource;
          if (
            vector === undefined &&
            embedderClient !== undefined &&
            featureSourceFlag !== 'signed_ngram_jl_128d'
          ) {
            vector = Array.from(await embedderClient.embed(normalizeTextForOod(row.contextText)));
            featureSource = 'external_embedder';
          }
          const cotLogits = row.cotHitCap === true ? undefined : row.cotLogits;
          return {
            language: row.language,
            type: row.type,
            contextText: row.contextText,
            logits,
            ...(cotLogits !== undefined ? { cotLogits } : {}),
            ...(row.cotHitCap === true ? { cotHitCap: true } : {}),
            ...(row.priorLogits !== undefined ? { priorLogits: row.priorLogits } : {}),
            labelIndex,
            ...(vector !== undefined ? { vector } : {}),
            ...(featureSource !== undefined ? { featureSource } : {}),
            ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
          };
        },
      );
    }

    const datasetSha256 = computeCanonicalSha256(resolvedRows);
    const rowsWithPriorLogits = resolvedRows.filter((row) => row.priorLogits !== undefined).length;
    const explicitPriorFlag =
      priorDebiasing || noPriorDebiasing || recommendedUsePriorDebiasing !== undefined;
    const autoGatePrior = autoSelectCalibrator && !explicitPriorFlag && rowsWithPriorLogits > 0;
    const appliedPriorDebiasingCount = usePriorDebiasing ? rowsWithPriorLogits : 0;
    const effectiveRecommendedUsePriorDebiasing =
      recommendedUsePriorDebiasing !== undefined
        ? recommendedUsePriorDebiasing
        : appliedPriorDebiasingCount > 0;

    const sharedCalOptions = {
      minStratumSamples,
      l2Lambda,
      numFolds,
      stratifyByCardinality,
      ...(objective !== 'nll' ? { objective } : {}),
      ...(minTemperature !== undefined ? { minTemperature } : {}),
      ...(hierarchicalParent !== undefined ? { hierarchicalParent } : {}),
      ...(hierarchicalPriorStrength > 0 ? { hierarchicalPriorStrength } : {}),
      ...(effectivePromptTemplate !== undefined
        ? { promptTemplateFormat: effectivePromptTemplate }
        : {}),
      ...(explicitOrDiscoveredModelId !== undefined
        ? { modelId: explicitOrDiscoveredModelId }
        : {}),
      ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
      ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
    };

    const disjointConformalSplit = parsed.booleans.has('disjoint-conformal-split');
    const conformalSplitFraction = parseFiniteNumberFlag(
      parsed.values,
      'conformal-split-fraction',
      0.5,
      { min: 0.05, max: 0.95 },
    );
    const conformalSplitSeed = parseIntegerFlag(parsed.values, 'conformal-split-seed', 42, {
      min: 0,
      max: 2_147_483_647,
    });
    const rawSelectionMetric = parsed.values.get('selection-metric');
    if (
      rawSelectionMetric !== undefined &&
      rawSelectionMetric !== 'nll' &&
      rawSelectionMetric !== 'brier' &&
      rawSelectionMetric !== 'nll_brier'
    ) {
      throw new CliUsageError(
        `Invalid --selection-metric "${rawSelectionMetric}". Expected "nll", "brier", or "nll_brier".`,
      );
    }
    const selectionMetricFlag: CalibrationSelectionMetric | undefined = rawSelectionMetric;
    const rawAurocGuardMode = parsed.values.get('auroc-guard-mode');
    if (
      rawAurocGuardMode !== undefined &&
      rawAurocGuardMode !== 'fold_oof' &&
      rawAurocGuardMode !== 'oof' &&
      rawAurocGuardMode !== 'deployed'
    ) {
      throw new CliUsageError(
        `Invalid --auroc-guard-mode "${rawAurocGuardMode}". Expected "fold_oof", "oof", or "deployed".`,
      );
    }
    const aurocGuardModeFlag: AurocGuardMode | undefined = rawAurocGuardMode;

    const toCalSample = (row: ResolvedCalRow): CalibrationSample => ({
      logits:
        usePriorDebiasing && row.priorLogits !== undefined
          ? applyPriorDebiasing(row.logits, row.priorLogits)
          : row.logits,
      labelIndex: row.labelIndex,
      language: row.language,
      questionType: row.type,
      ...(autoGatePrior && row.priorLogits !== undefined ? { priorLogits: row.priorLogits } : {}),
      ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
    });

    const disjointSplit = disjointConformalSplit
      ? splitDisjointCalibrationConformal(resolvedRows, {
          conformalFraction: conformalSplitFraction,
          seed: conformalSplitSeed,
          getStratumKey: (row) => `${row.language}:${row.type}:${row.labelIndex}`,
        })
      : undefined;
    const tempRows = disjointSplit !== undefined ? disjointSplit.calibrationSplit : resolvedRows;
    const confRows = disjointSplit !== undefined ? disjointSplit.conformalSplit : resolvedRows;

    const calSamples: CalibrationSample[] = tempRows.map(toCalSample);
    const labelIndices = tempRows.map((row) => row.labelIndex);
    const warnings: string[] = [];
    const cotHitCapExcludedCount = resolvedRows.filter((row) => row.cotHitCap === true).length;

    let calibrator: StratifiedTemperatureCalibrator;
    let calibratorSelectionMode: 'stratified_oof' | 'global_oof' | 'identity_fallback' | undefined;
    let calibratorSelectionMetric: CalibrationSelectionMetric | undefined;
    let calibratorAurocGuardMode: AurocGuardMode | undefined;
    if (autoSelectCalibrator) {
      const oofSel = selectCalibratorHyperparamsOof(calSamples, {
        minStratumSamples,
        numFolds,
        scalarOnly: !stratifyByCardinality,
        ...(parsed.values.has('min-temperature') && minTemperature !== undefined
          ? { minTemperature }
          : {}),
        ...(objective !== 'nll' ? { objective } : {}),
        ...(selectionMetricFlag !== undefined ? { selectionMetric: selectionMetricFlag } : {}),
        ...(aurocGuardModeFlag !== undefined ? { aurocGuardMode: aurocGuardModeFlag } : {}),
        ...(hierarchicalParent !== undefined ? { hierarchicalParent } : {}),
        gatePriorDebiasingByPrimitive: autoGatePrior,
        ...(!autoGatePrior ? { recommendedUsePriorDebiasing: effectiveRecommendedUsePriorDebiasing } : {}),
        ...(effectivePromptTemplate !== undefined
          ? { promptTemplateFormat: effectivePromptTemplate }
          : {}),
        ...(explicitOrDiscoveredModelId !== undefined
          ? { modelId: explicitOrDiscoveredModelId }
          : {}),
        ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
        ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
      });
      calibrator = oofSel.calibrator;
      calibratorSelectionMode = oofSel.selectionMode;
      calibratorSelectionMetric = oofSel.selectionMetric;
      calibratorAurocGuardMode = oofSel.aurocGuardMode;
      warnings.push(...oofSel.warnings);
    } else {
      calibrator = fitStratifiedTemperatureCalibrator(calSamples, {
        ...sharedCalOptions,
        ...(effectiveRecommendedUsePriorDebiasing !== undefined
          ? { recommendedUsePriorDebiasing: effectiveRecommendedUsePriorDebiasing }
          : {}),
      });
      if (tempRows.length < 50) {
        warnings.push(
          `Small calibration sample count (N=${tempRows.length} < 50); OOF temperature estimates may have elevated variance.`,
        );
      }
    }

    const sampleEceAdaptiveOof =
      calibrator.sampleEceAdaptiveOof ??
      computeAdaptiveECE(calibrator.oofProbabilities, labelIndices);
    const sampleBrierAfterOof =
      calibrator.sampleBrierAfterOof ??
      computeBrierScore(calibrator.oofProbabilities, labelIndices);
    const sampleNllAfterOof =
      calibrator.sampleNllAfterOof ??
      computeMeanNll(calibrator.oofProbabilities, labelIndices);

    let cotCalibrator: StratifiedTemperatureCalibrator | undefined;
    let cotConformal: SplitConformalArtifact | undefined;
    if (collectCotOutputs) {
      const cotRows = resolvedRows.filter(
        (row): row is ResolvedCalRow & { readonly cotLogits: readonly number[] } =>
          row.cotHitCap !== true && row.cotLogits !== undefined,
      );
      if (cotRows.length === 0) {
        throw new DecisionValidationError(
          'ERR_INSUFFICIENT_CAL_SAMPLES',
          'No usable non-hit-cap CoT calibration rows found for --out-cot-calibrator / --out-cot-conformal.',
        );
      }
      if (cotHitCapExcludedCount > 0) {
        warnings.push(
          `Excluded ${cotHitCapExcludedCount} cotHitCap=true row(s) from CoT calibration / CoT conformal fitting.`,
        );
      }
      const cotDisjoint =
        disjointConformalSplit && outCotConformal !== undefined && cotRows.length >= 4
          ? splitDisjointCalibrationConformal(cotRows, {
              conformalFraction: conformalSplitFraction,
              seed: conformalSplitSeed,
              getStratumKey: (row) => `${row.language}:${row.type}:${row.labelIndex}`,
            })
          : undefined;
      const cotTempRows = cotDisjoint !== undefined ? cotDisjoint.calibrationSplit : cotRows;
      const cotConfRows = cotDisjoint !== undefined ? cotDisjoint.conformalSplit : cotRows;
      const cotSamples: CalibrationSample[] = cotTempRows.map((row) => ({
        logits: row.cotLogits,
        labelIndex: row.labelIndex,
        language: row.language,
        questionType: row.type,
        ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
      }));
      if (autoSelectCalibrator) {
        const cotOofSel = selectCalibratorHyperparamsOof(cotSamples, {
          minStratumSamples,
          numFolds: Math.min(numFolds, cotSamples.length),
          scalarOnly: !stratifyByCardinality,
          ...(parsed.values.has('min-temperature') && minTemperature !== undefined
            ? { minTemperature }
            : {}),
          ...(objective !== 'nll' ? { objective } : {}),
          ...(selectionMetricFlag !== undefined ? { selectionMetric: selectionMetricFlag } : {}),
          ...(aurocGuardModeFlag !== undefined ? { aurocGuardMode: aurocGuardModeFlag } : {}),
          ...(hierarchicalParent !== undefined ? { hierarchicalParent } : {}),
          recommendedUsePriorDebiasing: false,
          ...(effectivePromptTemplate !== undefined
            ? { promptTemplateFormat: effectivePromptTemplate }
            : {}),
          ...(explicitOrDiscoveredModelId !== undefined
            ? { modelId: explicitOrDiscoveredModelId }
            : {}),
          ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
          ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
        });
        cotCalibrator = cotOofSel.calibrator;
      } else {
        const cotNumFolds = Math.max(2, Math.min(numFolds, cotSamples.length));
        cotCalibrator = fitStratifiedTemperatureCalibrator(cotSamples, {
          ...sharedCalOptions,
          numFolds: cotNumFolds,
          recommendedUsePriorDebiasing: false,
        });
      }
      if (outCotConformal !== undefined) {
        const cotConformalSamples: ConformalCalibrationSample[] =
          cotDisjoint !== undefined
            ? cotConfRows.map((row) => ({
                probabilities: applyStratifiedCalibration(
                  row.cotLogits,
                  row.language,
                  row.type,
                  cotCalibrator!,
                ).probabilities,
                labelIndex: row.labelIndex,
                language: row.language,
                questionType: row.type,
                ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
              }))
            : cotConfRows.map((row, idx) => ({
                probabilities: cotCalibrator!.oofProbabilities[idx]!,
                labelIndex: row.labelIndex,
                language: row.language,
                questionType: row.type,
                ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
              }));
        cotConformal = fitSplitConformalQuantiles(cotConformalSamples, {
          alpha,
          method,
          rapsLambda,
          rapsKReg,
          minLanguageSamples,
          stratifyByCardinality,
          ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
          ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
        });
      }
    }

    const conformalSamples: ConformalCalibrationSample[] =
      disjointSplit !== undefined
        ? confRows.map((row) => {
            const debiasRow =
              calibrator.recommendedPriorDebiasingByPrimitive?.[row.type] ??
              (usePriorDebiasing || (autoGatePrior && calibrator.recommendedUsePriorDebiasing === true));
            const effLogits =
              debiasRow && row.priorLogits !== undefined
                ? applyPriorDebiasing(row.logits, row.priorLogits)
                : row.logits;
            return {
              probabilities: applyStratifiedCalibration(
                effLogits,
                row.language,
                row.type,
                calibrator,
              ).probabilities,
              labelIndex: row.labelIndex,
              language: row.language,
              questionType: row.type,
              ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
            };
          })
        : confRows.map((row, idx) => ({
            probabilities: calibrator.oofProbabilities[idx]!,
            labelIndex: row.labelIndex,
            language: row.language,
            questionType: row.type,
            ...(row.timestampIso !== undefined ? { timestampIso: row.timestampIso } : {}),
          }));

    const calibrationConformalSplit =
      disjointSplit !== undefined
        ? {
            mode: 'disjoint' as const,
            calibrationSamples: tempRows.length,
            conformalSamples: confRows.length,
            conformalFraction: disjointSplit.conformalFraction,
            seed: disjointSplit.seed,
          }
        : {
            mode: 'oof_shared' as const,
            calibrationSamples: tempRows.length,
            conformalSamples: confRows.length,
          };
    const decisionLayerControls = describeDecisionLayerControlGuarantees(alpha);

    const conformal = fitSplitConformalQuantiles(conformalSamples, {
      alpha,
      method,
      rapsLambda,
      rapsKReg,
      minLanguageSamples,
      stratifyByCardinality,
      ...(halfLifeDays !== undefined ? { halfLifeDays } : {}),
      ...(referenceTimestampIso !== undefined ? { referenceTimestampIso } : {}),
    });
    if (!Number.isFinite(conformal.singletonConfidenceThreshold ?? 0)) {
      warnings.push(
        `singletonConfidenceThreshold is Infinity at alpha=${alpha} (insufficient low-error singletons on N=${resolvedRows.length}); RiskGate and selective CoT will fail closed until more calibration samples are provided.`,
      );
    }

    const hasVectorCount = resolvedRows.filter((r) => r.vector !== undefined).length;
    const allowMixedOverrideFallback =
      fromOverridesPath !== undefined &&
      hasVectorCount !== resolvedRows.length &&
      featureSourceFlag === undefined;
    if (
      hasVectorCount !== 0 &&
      hasVectorCount !== resolvedRows.length &&
      featureSourceFlag !== 'signed_ngram_jl_128d' &&
      !allowMixedOverrideFallback
    ) {
      throw new Error(
        `Inconsistent OOD vectors in "${activeInputLabel}": ${hasVectorCount} of ${resolvedRows.length} rows supplied "vector".`,
      );
    }

    let resolvedFeatureSource: OodFeatureSource;
    let vectors: (readonly number[] | Float32Array)[];

    if (
      hasVectorCount === resolvedRows.length &&
      featureSourceFlag !== 'signed_ngram_jl_128d'
    ) {
      const rowSources = new Set(
        resolvedRows.map((r) => r.featureSource).filter((s): s is OodFeatureSource => s !== undefined),
      );
      if (rowSources.size > 1) {
        throw new Error(`Mixed OOD featureSource values in "${activeInputLabel}".`);
      }
      const inferredSource = rowSources.values().next().value;
      if (featureSourceFlag !== undefined && inferredSource !== undefined && featureSourceFlag !== inferredSource) {
        throw new Error(
          `--feature-source "${featureSourceFlag}" conflicts with dataset featureSource "${inferredSource}".`,
        );
      }
      resolvedFeatureSource = featureSourceFlag ?? inferredSource ?? 'native_hidden_state';
      vectors = resolvedRows.map((r) => r.vector!);
    } else {
      if (
        featureSourceFlag !== undefined &&
        featureSourceFlag !== 'signed_ngram_jl_128d'
      ) {
        throw new CliUsageError(
          `Cannot fit "${featureSourceFlag}" OOD index without explicit "vector" arrays or native server embeddings.`,
        );
      }
      resolvedFeatureSource = 'signed_ngram_jl_128d';
      vectors = resolvedRows.map((r) => computeSignedNgramSketch128d(r.contextText));
      if (featureSourceFlag !== 'signed_ngram_jl_128d') {
        const lexicalMsg =
          'Warning: OOD index fell back to lexical signed_ngram_jl_128d because neither native hidden states nor an external embedder sidecar were available; pass --embedder-url/--embedder-socket (or use patched llama-server-decisions /v1/decisions) for semantic OOD protection.';
        warnings.push(lexicalMsg);
        io.stderr(`${lexicalMsg}\n`);
      }
    }

    const rawVectorDim = vectors[0]?.length ?? 0;
    if (
      resolvedFeatureSource === 'signed_ngram_jl_128d' &&
      explicitOodProjectionDim !== undefined &&
      explicitOodProjectionDim > 128
    ) {
      throw new CliUsageError(
        `Invalid "--ood-projection-dim" (${explicitOodProjectionDim}) for featureSource "signed_ngram_jl_128d": projected dimension must be <= 128.`,
      );
    }
    const oodProjectionDimUsed =
      explicitOodProjectionDim !== undefined
        ? explicitOodProjectionDim
        : (resolvedFeatureSource === 'native_hidden_state' ||
              resolvedFeatureSource === 'external_embedder') &&
            rawVectorDim > 64
          ? (resolvedRows.length >= 256 ? 64 : 32)
          : undefined;

    const oodCvFolds = explicitOodCvFolds ?? (resolvedRows.length >= 25 ? 5 : 1);
    if (explicitOodCvFolds === undefined && oodCvFolds === 1) {
      warnings.push(
        `Using --ood-cv-folds 1 because calibration sample count (N=${resolvedRows.length} < 25); supply N >= 25 for 5-fold OOF OOD threshold estimation.`,
      );
    }

    const ood = fitWhitenedOodIndex({
      vectors,
      featureSource: resolvedFeatureSource,
      languages: resolvedRows.map((r) => r.language),
      strataKeys: resolvedRows.map((r) => `${r.language}:${r.type}`),
      minLanguageSamples: minOodLanguageSamples,
      thresholdCalibrationFolds: oodCvFolds,
      delta,
      ...(explicitOodMinEigenRatio !== undefined ? { minEigenRatio: explicitOodMinEigenRatio } : {}),
      ...(oodL2Normalize ? { l2NormalizeInput: true } : {}),
      ...(oodProjectionDimUsed !== undefined ? { projectionDim: oodProjectionDimUsed } : {}),
      ...(oodProjectionMode !== undefined ? { projectionMode: oodProjectionMode } : {}),
      ...(oodCvGroupDuplicates ? { cvGroupDuplicates: true } : {}),
    });

    if (outCalibrator !== undefined) {
      await writeJsonFile(outCalibrator, calibrator);
    }
    if (outCotCalibrator !== undefined && cotCalibrator !== undefined) {
      await writeJsonFile(outCotCalibrator, cotCalibrator);
    }
    if (outConformal !== undefined) {
      await writeJsonFile(outConformal, conformal);
    }
    if (outCotConformal !== undefined && cotConformal !== undefined) {
      await writeJsonFile(outCotConformal, cotConformal);
    }
    if (outOod !== undefined) {
      await writeJsonFile(outOod, ood);
    }

    const calibrateMode: CalibrateCommandResult['mode'] = isLiveServerMode
      ? liveBackendKind === 'vllm'
        ? 'live_vllm'
        : liveBackendKind === 'ollama'
          ? 'live_ollama'
          : 'live_llama_server'
      : 'precomputed_jsonl';
    const durationMs = Math.max(0, performance.now() - t0);
    const result: CalibrateCommandResult = {
      ok: true,
      mode: calibrateMode,
      sampleCount: resolvedRows.length,
      durationMs,
      outputTokens: 0,
      wanEgressBytes: 0,
      datasetSha256,
      ...(oodProjectionDimUsed !== undefined ? { oodProjectionDimUsed } : {}),
      ...(overrideSummary !== undefined ? { overrideSummary } : {}),
      ...(calibratorSelectionMode !== undefined ? { calibratorSelectionMode } : {}),
      ...(calibratorSelectionMetric !== undefined ? { calibratorSelectionMetric } : {}),
      ...(calibratorAurocGuardMode !== undefined ? { calibratorAurocGuardMode } : {}),
      calibrationConformalSplit,
      decisionLayerControls,
      sampleEceAdaptiveOof,
      sampleBrierAfterOof,
      sampleNllAfterOof,
      ...(checkpointPath !== undefined ? { checkpointPath, resumedRowCount } : {}),
      ...(warnings.length > 0 ? { warnings } : {}),
      calibrator,
      ...(cotCalibrator !== undefined ? { cotCalibrator } : {}),
      conformal,
      ...(cotConformal !== undefined ? { cotConformal } : {}),
      ood,
      writtenPaths: {
        ...(outCalibrator !== undefined ? { calibrator: outCalibrator } : {}),
        ...(outCotCalibrator !== undefined ? { cotCalibrator: outCotCalibrator } : {}),
        ...(outConformal !== undefined ? { conformal: outConformal } : {}),
        ...(outCotConformal !== undefined ? { cotConformal: outCotConformal } : {}),
        ...(outOod !== undefined ? { ood: outOod } : {}),
      },
    };

    if (parsed.booleans.has('json')) {
      io.stdout(
        `${JSON.stringify(
          {
            ok: result.ok,
            mode: result.mode,
            sampleCount: result.sampleCount,
            durationMs: Number(result.durationMs.toFixed(1)),
            outputTokens: 0,
            wanEgressBytes: 0,
            datasetSha256: result.datasetSha256,
            ...(checkpointPath !== undefined ? { checkpointPath, resumedRowCount } : {}),
            ...(overrideSummary !== undefined ? { overrideSummary } : {}),
            ...(calibratorSelectionMode !== undefined ? { calibratorSelectionMode } : {}),
            ...(calibratorSelectionMetric !== undefined ? { calibratorSelectionMetric } : {}),
            ...(calibratorAurocGuardMode !== undefined ? { calibratorAurocGuardMode } : {}),
            calibrationConformalSplit,
            decisionLayerControls,
            globalTemperature: calibrator.globalTemperature,
            ...(calibrator.objective !== undefined ? { objective: calibrator.objective } : {}),
            stratifyByCardinality: calibrator.stratifyByCardinality ?? false,
            ...(calibrator.hierarchicalParent !== undefined
              ? { hierarchicalParent: calibrator.hierarchicalParent }
              : {}),
            ...(calibrator.recommendedUsePriorDebiasing !== undefined
              ? { recommendedUsePriorDebiasing: calibrator.recommendedUsePriorDebiasing }
              : {}),
            ...(calibrator.recommendedPriorDebiasingByPrimitive !== undefined
              ? {
                  recommendedPriorDebiasingByPrimitive:
                    calibrator.recommendedPriorDebiasingByPrimitive,
                }
              : {}),
            ...(calibrator.effectiveSampleSize !== undefined
              ? { effectiveSampleSize: calibrator.effectiveSampleSize }
              : {}),
            ...(calibrator.halfLifeDays !== undefined
              ? { halfLifeDays: calibrator.halfLifeDays }
              : {}),
            sampleEceBefore: calibrator.sampleEceBefore,
            sampleEceAfterOof: calibrator.sampleEceAfterOof,
            sampleEceAdaptiveOof,
            sampleBrierAfterOof,
            sampleNllAfterOof,
            ...(cotCalibrator !== undefined
              ? {
                  cotGlobalTemperature: cotCalibrator.globalTemperature,
                  cotSampleCount: cotCalibrator.totalSamples,
                  cotCalibratorSha256: cotCalibrator.artifactSha256,
                }
              : {}),
            conformalMethod: conformal.method,
            conformalAlpha: conformal.alpha,
            conformalGlobalQuantile: conformal.globalQuantile,
            conformalEmpiricalCoverageOob: conformal.empiricalCoverageOob,
            singletonConfidenceThreshold: conformal.singletonConfidenceThreshold ?? null,
            ...(cotConformal !== undefined
              ? {
                  cotConformalGlobalQuantile: cotConformal.globalQuantile,
                  cotConformalSingletonConfidenceThreshold:
                    cotConformal.singletonConfidenceThreshold ?? null,
                  cotConformalSha256: cotConformal.artifactSha256,
                }
              : {}),
            oodFeatureSource: ood.featureSource,
            oodDimension: ood.dimension,
            ...(ood.inputDimension !== undefined ? { oodInputDimension: ood.inputDimension } : {}),
            ...(oodProjectionDimUsed !== undefined ? { oodProjectionDimUsed } : {}),
            oodCvFolds,
            oodThresholdTau: ood.thresholdTau,
            calibratorSha256: calibrator.artifactSha256,
            conformalSha256: conformal.artifactSha256,
            oodSha256: ood.artifactSha256,
            ...(warnings.length > 0 ? { warnings } : {}),
            writtenPaths: result.writtenPaths,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      io.stdout(
        [
          `Calibrated ${resolvedRows.length} samples (${result.mode} in ${durationMs.toFixed(0)} ms, dataset sha256: ${datasetSha256.slice(0, 12)}...)`,
          `  Temperature T_global = ${calibrator.globalTemperature.toFixed(4)} (${calibratorSelectionMode ?? 'manual'}) | ECE ${calibrator.sampleEceBefore.toFixed(4)} -> ${calibrator.sampleEceAfterOof.toFixed(4)} (OOF) | AdaptECE ${sampleEceAdaptiveOof.toFixed(4)} | Brier ${sampleBrierAfterOof.toFixed(4)} | NLL ${sampleNllAfterOof.toFixed(4)}`,
          ...(cotCalibrator !== undefined
            ? [
                `  CoT Temperature T_global = ${cotCalibrator.globalTemperature.toFixed(4)} (${cotCalibrator.totalSamples} non-hit-cap samples) | ECE ${cotCalibrator.sampleEceBefore.toFixed(4)} -> ${cotCalibrator.sampleEceAfterOof.toFixed(4)}`,
              ]
            : []),
          `  Conformal (${conformal.method.toUpperCase()}, alpha=${conformal.alpha}): q_global=${String(conformal.globalQuantile)}, tau_cp=${String(conformal.singletonConfidenceThreshold)} (OOB cov=${conformal.empiricalCoverageOob.toFixed(4)})`,
          ...(cotConformal !== undefined
            ? [
                `  CoT Conformal (${cotConformal.method.toUpperCase()}, alpha=${cotConformal.alpha}): q_global=${String(cotConformal.globalQuantile)}, tau_cp=${String(cotConformal.singletonConfidenceThreshold)}`,
              ]
            : []),
          `  OOD (${ood.featureSource}, dim=${ood.dimension}, folds=${oodCvFolds}): tau=${ood.thresholdTau.toFixed(4)}, beta=${ood.shrinkageBeta.toFixed(4)}`,
          ...(warnings.length > 0 ? warnings.map((w) => `  Warning: ${w}`) : []),
        ].join('\n') + '\n',
      );
    }

    return result;
  } finally {
    if (embedderClient !== undefined) {
      await embedderClient.close();
    }
  }
}
