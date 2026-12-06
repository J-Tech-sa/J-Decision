import { readFile } from 'node:fs/promises';
import { performance } from 'node:perf_hooks';
import {
  applyPriorDebiasing,
  applyStratifiedCalibration,
  logSumExp,
  softmax,
  validateStratifiedCalibratorJson,
  type StratifiedTemperatureCalibrator,
} from './calibration.ts';
import {
  aggregatePermutedDistributionsLogSpace,
  computeComplementCoherenceError,
  reconcileComplementProbabilities,
} from './coherence.ts';
import {
  buildConformalPredictionSet,
  parseSplitConformalArtifact,
  type SplitConformalArtifact,
} from './conformal.ts';
import type { ArtifactHotReloader } from './hot-reloader.ts';
import {
  applyEpistemicDiscount,
  computeSignedNgramSketch128d,
  normalizeTextForOod,
  OodBallTreeError,
  WhitenedMahalanobisBallTree,
  type OodFeatureSource,
  type OodIndexArtifact,
} from './ood-ball-tree.ts';
import { PrefixCache } from './prefix-cache.ts';
import {
  assembleThoughtAnswerPrompt,
  buildThoughtPromptParts,
  compileQuestionPrompt,
  computeCyclicShifts,
  detectPromptTemplateFromModelId,
  type CompiledQuestionPrompt,
  type PromptTemplateFormat,
} from './prompt-compiler.ts';
import type { ProvenanceAttestation } from './provenance.ts';
import {
  computeCanonicalSha256,
  DecisionValidationError,
  DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS,
  detectDominantLanguage,
  normalizeForReceiptHash,
  validateCotPolicy,
  validateDecisionRequest,
  validateHighAssuranceOptions,
  type CotBrevityProfile,
  type CotPolicy,
  type CotPolicyMode,
  type DecisionContext,
  type DecisionRequest,
  type HighAssuranceOptions,
  type LanguageTag,
  type QuestionPrimitiveType,
  type QuestionSpec,
} from './schema.ts';
import {
  evaluateStage0PreRouter,
  isStage0BlockedQuestion,
  parseStage0PreRouterArtifact,
  type Stage0Embedder,
  type Stage0EmbedderMode,
  type Stage0PreRouterConfig,
} from './stage0-prerouter.ts';

export type AbstentionReason =
  | 'OOD_MANIFOLD_SHIFT'
  | 'OOD_TRAP_SPHERE'
  | 'CONFORMAL_AMBIGUITY'
  | 'COHERENCE_CONFLICT'
  | 'COT_HIT_CAP'
  | 'LAYER0_HARD_DENY_SHORT_CIRCUIT';
export type DecisionOutcomeStatus = 'DECIDED' | 'ABSTAIN';
export type ExecutionPath =
  | 'neural'
  | 'layer0_deterministic'
  | 'stage0_prerouter'
  | 'system2_cot'
  | 'hybrid';
export type QuestionResolutionPath =
  | 'neural'
  | 'layer0_deterministic'
  | 'stage0_prerouter'
  | 'system2_cot';
export type DeterministicRuleMode = 'hard_deny' | 'exact_match';

export interface DeterministicRuleContext {
  readonly questionId: string;
  readonly question: QuestionSpec;
  readonly allQuestions?: Readonly<Record<string, QuestionSpec>>;
  readonly context: DecisionContext;
  readonly language: LanguageTag;
  readonly optionKeys: readonly string[];
}

export interface DeterministicRuleMatch {
  readonly optionKey: string;
  readonly reason: string;
  readonly ruleId?: string;
}

export interface DeterministicRule {
  readonly id: string;
  readonly mode: DeterministicRuleMode;
  readonly questionIds?: readonly string[];
  evaluate(input: DeterministicRuleContext): DeterministicRuleMatch | null | undefined;
}

export interface BackendScoreRequest {
  readonly prompt: string;
  readonly gbnfGrammar: string;
  readonly candidateTokens: readonly string[];
  readonly questionId?: string;
  readonly kind?: 'factual' | 'prior' | 'complement';
  readonly passIndex?: 1 | 2;
  readonly extractEmbedding?: boolean;
  readonly contextPrefix?: string;
  readonly contextPrefixLength?: number;
  readonly loraId?: number;
  readonly signal?: AbortSignal;
}

export interface BackendScoreResult {
  readonly tokenLogits: Readonly<Record<string, number>>;
  readonly modelId?: string;
  readonly promptTokens?: number;
  readonly latencyMs?: number;
  readonly embedding?: readonly number[] | Float32Array;
  readonly featureSource?: OodFeatureSource;
}

export interface ThoughtScoringOptions {
  readonly maxThoughtTokens: number;
  readonly stopSequences: readonly string[];
  readonly timeoutMs?: number;
  readonly loraId?: number;
  readonly extractEmbedding?: boolean;
  readonly brevityProfile?: CotBrevityProfile;
  readonly signal?: AbortSignal;
}

export interface ThoughtScoreResult extends BackendScoreResult {
  readonly thoughtText?: string;
  readonly thoughtTokens: number;
  readonly outputTokens?: number;
  readonly cotHitCap: boolean;
}

export interface DecisionBackend {
  readonly modelId?: string;
  readonly recommendedRadixBase?: number;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  scorePass(request: BackendScoreRequest): Promise<BackendScoreResult>;
  scoreBatch?(requests: readonly BackendScoreRequest[]): Promise<readonly BackendScoreResult[]>;
  scoreQuestionWithThought?(
    compiled: CompiledQuestionPrompt,
    options: ThoughtScoringOptions,
  ): Promise<ThoughtScoreResult>;
}

export interface DecisionEngineConfig {
  readonly backend: DecisionBackend;
  readonly modelId?: string;
  readonly calibrationPath?: string;
  readonly cotCalibrationPath?: string;
  readonly conformalPath?: string;
  readonly cotConformalPath?: string;
  readonly oodIndexPath?: string;
  readonly calibrator?: StratifiedTemperatureCalibrator;
  readonly cotCalibrator?: StratifiedTemperatureCalibrator;
  readonly conformalQuantiles?: SplitConformalArtifact;
  readonly cotConformalQuantiles?: SplitConformalArtifact;
  readonly oodIndex?: WhitenedMahalanobisBallTree | OodIndexArtifact;
  readonly oodEmbedder?: Stage0Embedder;
  readonly conformalAlpha?: number;
  /** Enables content-free contextual prior debiasing (default: `false` unless explicitly `true` or recommended by `calibrator`). */
  readonly usePriorDebiasing?: boolean;
  readonly priorDebiasAlpha?: number;
  readonly useBatch?: boolean;
  readonly promptTemplateFormat?: PromptTemplateFormat;
  readonly loraId?: number;
  readonly highAssurance?: boolean | HighAssuranceOptions;
  readonly cotPolicy?: CotPolicy;
  readonly allowClientCotOverride?: boolean;
  readonly radixBase?: number;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  readonly deterministicRules?: readonly DeterministicRule[];
  readonly hotReloader?: ArtifactHotReloader;
  readonly priorCache?: PrefixCache<readonly number[]>;
  readonly maxPriorCacheEntries?: number;
  readonly stage0PreRouter?: Stage0PreRouterConfig;
  readonly maxQuestions?: number;
  readonly maxHighAssuranceRotations?: number;
  readonly minRadixBase?: number;
  readonly maxPass2Buckets?: number;
  readonly maxLlmSubCallsPerRequest?: number;
}

export interface EvaluateOptions {
  readonly signal?: AbortSignal;
  /** Optional non-secret authenticated caller identifier bound into `verdict.receipt`. */
  readonly actorId?: string;
}

export interface ComplementCoherenceReport {
  readonly error: number;
  readonly pComplementPositive: number;
  readonly reconciledPositive: number;
}

export interface QuestionHighAssuranceSummary {
  readonly branches: number;
  readonly maxPairwiseTvd?: number;
  readonly meanPairwiseTvd?: number;
  readonly conflictAbstained?: boolean;
}

export interface QuestionDecisionResult {
  readonly questionId: string;
  readonly questionType: QuestionPrimitiveType;
  readonly status: DecisionOutcomeStatus;
  readonly topOption: string;
  readonly topNumericLevel?: number;
  readonly expectedScore?: number;
  readonly confidence: number;
  readonly probabilities: Readonly<Record<string, number>>;
  readonly rawProbabilities: Readonly<Record<string, number>>;
  readonly debiasedLogits: Readonly<Record<string, number>>;
  readonly temperatureUsed: number;
  readonly conformalSet: readonly string[];
  readonly isSingleton: boolean;
  readonly conformalApplied?: boolean;
  readonly singletonConfidenceThreshold?: number;
  readonly nonconformityCut?: number;
  readonly abstained: boolean;
  readonly abstentionReason?: AbstentionReason;
  readonly ordinalInterval?: readonly [number, number];
  readonly coherence?: ComplementCoherenceReport;
  readonly highAssurance?: QuestionHighAssuranceSummary;
  readonly resolutionPath?: QuestionResolutionPath;
  readonly deterministicRuleId?: string;
  readonly deterministicRuleMode?: DeterministicRuleMode;
  readonly deterministicReason?: string;
  readonly stage0Confidence?: number;
  readonly stage0EmbedderMode?: Stage0EmbedderMode;
  readonly stage0LatencyMs?: number;
  readonly cotApplied?: boolean;
  readonly thoughtTokens?: number;
  readonly cotHitCap?: boolean;
  readonly schemaHash: string;
}

export interface OodEvaluationSummary {
  readonly checked: boolean;
  readonly abstained: boolean;
  readonly distance: number;
  readonly thresholdTau: number;
  readonly gamma: number;
  readonly featureSource?: OodFeatureSource;
  readonly nearestPrototypeIndex?: number;
  readonly languageUsed?: LanguageTag | 'global';
  readonly trapSphereTriggered?: boolean;
  readonly trapSphereId?: string;
  readonly trapSphereDistance?: number;
  readonly trapSphereRadius?: number;
}

export interface Stage0ReceiptMatch {
  readonly mode: Stage0EmbedderMode;
  readonly latencyMs: number;
  readonly confidence: number;
}

export interface TurnDecisionReceipt {
  readonly receiptVersion: 1;
  readonly modelId: string;
  readonly language: LanguageTag;
  readonly outputTokens: number;
  readonly thoughtTokens?: number;
  readonly cotHitCap?: boolean;
  readonly cotBudgetExceeded?: boolean;
  readonly cotScopeStatus?: 'EXPERIMENTAL_NON_PRODUCTION';
  readonly wanEgressBytes: 0;
  readonly promptTokens: number;
  readonly latencyMs: number;
  readonly questionHashes: Readonly<Record<string, string>>;
  readonly priorCacheHits: number;
  readonly priorCacheMisses: number;
  readonly calibratorSha256?: string;
  readonly cotCalibratorSha256?: string;
  readonly conformalSha256?: string;
  readonly cotConformalSha256?: string;
  readonly singletonConfidenceThreshold?: number;
  readonly oodIndexSha256?: string;
  readonly highAssuranceApplied?: boolean;
  readonly highAssuranceBranches?: number;
  readonly executionPath?: ExecutionPath;
  readonly modelLatencyMs?: number;
  readonly layer0MatchedQuestions?: Readonly<Record<string, string>>;
  readonly stage0MatchedQuestions?: Readonly<Record<string, Stage0ReceiptMatch>>;
  readonly provenanceAttestation?: ProvenanceAttestation;
  readonly resolvedLicense?: string;
  readonly warnings?: readonly string[];
  readonly requestContextSha256?: string;
  readonly timestampIso?: string;
  readonly actorId?: string;
  readonly conformalApplied?: boolean;
  readonly receiptSha256: string;
}

export interface VerdictReceiptBindingInput {
  readonly requestContextSha256: string;
  readonly answers: Readonly<Record<string, QuestionDecisionResult>>;
  readonly status: DecisionOutcomeStatus;
  readonly abstained: boolean;
  readonly ood: OodEvaluationSummary;
  readonly timestampIso: string;
  readonly actorId?: string;
}

/**
 * Computes the canonical wire-stable SHA-256 digest binding a Core decision verdict
 * (`{ requestContextSha256, answers, status, abstained, ood, timestampIso, actorId? }`),
 * normalizing `-0 -> 0` and non-finite numbers (`Infinity`, `-Infinity`, `NaN`) `-> null`
 * prior to hashing so HTTP/JSON round-trips preserve exact digest verification.
 */
export function computeVerdictReceiptSha256(input: VerdictReceiptBindingInput): string {
  const normalized = normalizeForReceiptHash({
    requestContextSha256: input.requestContextSha256,
    answers: input.answers,
    status: input.status,
    abstained: input.abstained,
    ood: input.ood,
    timestampIso: input.timestampIso,
    ...(input.actorId !== undefined ? { actorId: input.actorId } : {}),
  });
  return computeCanonicalSha256(normalized);
}

/**
 * Verifies that `verdict.receipt.receiptSha256` cryptographically matches the verdict's
 * bound fields (`requestContextSha256`, `answers`, `status`, `abstained`, `ood`, `timestampIso`, `actorId?`).
 */
export function verifyVerdictReceiptSha256(verdict: DecisionEvaluationResult): boolean {
  const receipt = verdict?.receipt;
  if (receipt === undefined || receipt === null) {
    return false;
  }
  const { requestContextSha256, timestampIso, actorId, receiptSha256 } = receipt;
  if (
    typeof requestContextSha256 !== 'string' ||
    typeof timestampIso !== 'string' ||
    typeof receiptSha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(receiptSha256)
  ) {
    return false;
  }
  const expected = computeVerdictReceiptSha256({
    requestContextSha256,
    answers: verdict.answers,
    status: verdict.status,
    abstained: verdict.abstained,
    ood: verdict.ood,
    timestampIso,
    ...(actorId !== undefined ? { actorId } : {}),
  });
  return expected === receiptSha256;
}

export interface DecisionEvaluationResult {
  readonly status: DecisionOutcomeStatus;
  readonly abstained: boolean;
  readonly escalationReason: AbstentionReason | null;
  readonly language: LanguageTag;
  readonly answers: Readonly<Record<string, QuestionDecisionResult>>;
  readonly ood: OodEvaluationSummary;
  readonly receipt: TurnDecisionReceipt;
}

export interface DecisionEngine {
  init(): Promise<void>;
  reloadArtifacts(): Promise<void>;
  evaluate(request: DecisionRequest, options?: EvaluateOptions): Promise<DecisionEvaluationResult>;
  clearPriorCache(): void;
  getPriorCacheSize(): number;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    const err = new Error('Decision evaluation aborted because the caller cancelled or disconnected.') as Error & {
      code?: string;
    };
    err.name = 'AbortError';
    err.code = 'ERR_REQUEST_ABORTED';
    throw err;
  }
}

function extractOrderedLogits(
  tokenLogits: Readonly<Record<string, number>>,
  candidateTokens: readonly string[],
): number[] {
  const out: number[] = [];
  for (const tok of candidateTokens) {
    const val = tokenLogits[tok];
    if (typeof val !== 'number' || !Number.isFinite(val)) {
      throw new DecisionValidationError(
        'ERR_MISSING_TOKEN_PROBS',
        `Backend score result omitted or returned non-finite logit for candidate token "${tok}".`,
      );
    }
    out.push(val);
  }
  return out;
}

function toLogProbs(logits: readonly number[]): number[] {
  const lse = logSumExp(logits);
  return logits.map((z) => z - lse);
}

interface PendingPass {
  readonly key: string;
  readonly request: BackendScoreRequest;
}

/**
 * Deterministically computes the worst-case number of LLM backend sub-calls
 * a validated request could trigger (across Radix two-pass buckets, High-Assurance
 * cyclic choice rotations, binary complement checks, prior debiasing, and CoT).
 */
export function estimateWorstCaseLlmSubCalls(input: {
  readonly questions: Readonly<Record<string, QuestionSpec>>;
  readonly radixBase?: number;
  readonly highAssurance?: { readonly enabled: boolean; readonly choiceRotations: number };
  readonly evaluateComplement?: boolean;
  readonly usePriorDebiasing?: boolean;
  readonly useCotPrior?: boolean;
  readonly cotMode?: CotPolicyMode;
}): number {
  const effectiveBase = input.radixBase ?? 62;
  const haEnabled = input.highAssurance?.enabled === true;
  const haRotations = input.highAssurance?.choiceRotations ?? 3;
  const evalComplement = input.evaluateComplement === true;
  const priorMultiplier = input.usePriorDebiasing === true ? 2 : 1;
  const cotPriorEnabled = input.useCotPrior ?? input.usePriorDebiasing === true;
  const cotPriorMultiplier = cotPriorEnabled ? 2 : 1;
  const cotMode = input.cotMode ?? 'off';

  let total = 0;
  for (const qSpec of Object.values(input.questions)) {
    let passesPerBranch = 1;
    let branches = 1;
    if (qSpec.type === 'choice') {
      const optionCount = Object.keys(qSpec.options).length;
      if (optionCount > effectiveBase) {
        passesPerBranch += Math.ceil(optionCount / effectiveBase);
      }
      if (haEnabled) {
        branches = computeCyclicShifts(optionCount, haRotations).length;
      }
    } else if (qSpec.type === 'noul' && (evalComplement || haEnabled)) {
      branches = 2;
    }

    if (cotMode === 'always') {
      total += passesPerBranch * cotPriorMultiplier;
    } else if (cotMode === 'selective') {
      // System-1 branches + worst-case selective CoT escalation pass (+ extra prior if CoT prior wasn't computed in System-1)
      const selectiveCotPriorExtra = cotPriorEnabled && input.usePriorDebiasing !== true ? passesPerBranch : 0;
      total += branches * passesPerBranch * priorMultiplier + passesPerBranch + selectiveCotPriorExtra;
    } else {
      total += branches * passesPerBranch * priorMultiplier;
    }
  }
  return total;
}

/**
 * Creates a calibrated, conformal, OOD-aware DecisionEngine backed by a local DecisionBackend.
 */
export function createDecisionEngine(config: DecisionEngineConfig): DecisionEngine {
  if (config.conformalAlpha !== undefined) {
    if (!Number.isFinite(config.conformalAlpha) || config.conformalAlpha <= 0 || config.conformalAlpha >= 1) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `conformalAlpha must be strictly in (0, 1), got ${config.conformalAlpha}.`,
      );
    }
  }
  if (config.priorDebiasAlpha !== undefined && !Number.isFinite(config.priorDebiasAlpha)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `priorDebiasAlpha must be finite (got ${config.priorDebiasAlpha}).`,
    );
  }
  if (
    config.maxQuestions !== undefined &&
    (!Number.isInteger(config.maxQuestions) || config.maxQuestions < 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxQuestions must be a positive integer (got ${String(config.maxQuestions)}).`,
    );
  }
  if (
    config.maxHighAssuranceRotations !== undefined &&
    (!Number.isInteger(config.maxHighAssuranceRotations) ||
      config.maxHighAssuranceRotations < 1 ||
      config.maxHighAssuranceRotations > DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxHighAssuranceRotations must be an integer in [1, ${DEFAULT_MAX_HIGH_ASSURANCE_ROTATIONS}] (got ${String(config.maxHighAssuranceRotations)}).`,
    );
  }
  if (
    config.minRadixBase !== undefined &&
    (!Number.isInteger(config.minRadixBase) || config.minRadixBase < 2 || config.minRadixBase > 62)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `minRadixBase must be an integer in [2, 62] (got ${String(config.minRadixBase)}).`,
    );
  }
  if (
    config.maxPass2Buckets !== undefined &&
    (!Number.isInteger(config.maxPass2Buckets) ||
      config.maxPass2Buckets < 1 ||
      config.maxPass2Buckets > 62)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxPass2Buckets must be an integer in [1, 62] (got ${String(config.maxPass2Buckets)}).`,
    );
  }
  if (
    config.maxLlmSubCallsPerRequest !== undefined &&
    (!Number.isInteger(config.maxLlmSubCallsPerRequest) || config.maxLlmSubCallsPerRequest < 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxLlmSubCallsPerRequest must be a positive integer (got ${String(config.maxLlmSubCallsPerRequest)}).`,
    );
  }
  if (config.loraId !== undefined && (!Number.isInteger(config.loraId) || config.loraId < -1)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `loraId must be an integer >= -1 (got ${config.loraId}).`,
    );
  }
  if (
    config.radixBase !== undefined &&
    (!Number.isInteger(config.radixBase) || config.radixBase < 2 || config.radixBase > 62)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `radixBase must be an integer in [2, 62] (got ${String(config.radixBase)}).`,
    );
  }
  if (
    config.backend.recommendedRadixBase !== undefined &&
    (!Number.isInteger(config.backend.recommendedRadixBase) ||
      config.backend.recommendedRadixBase < 2 ||
      config.backend.recommendedRadixBase > 62)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `backend.recommendedRadixBase must be an integer in [2, 62] (got ${String(config.backend.recommendedRadixBase)}).`,
    );
  }
  const deterministicRules: readonly DeterministicRule[] = config.deterministicRules ?? [];
  for (let i = 0; i < deterministicRules.length; i++) {
    const rule = deterministicRules[i];
    if (
      rule === undefined ||
      typeof rule !== 'object' ||
      typeof rule.id !== 'string' ||
      rule.id.trim().length === 0
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `deterministicRules[${i}] must have a non-empty string id.`,
      );
    }
    if (rule.mode !== 'hard_deny' && rule.mode !== 'exact_match') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `deterministicRules["${rule.id}"].mode must be "hard_deny" or "exact_match" (got "${String(rule.mode)}").`,
      );
    }
    if (typeof rule.evaluate !== 'function') {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `deterministicRules["${rule.id}"].evaluate must be a function.`,
      );
    }
  }
  const defaultHighAssurance = validateHighAssuranceOptions(
    config.highAssurance,
    config.maxHighAssuranceRotations !== undefined
      ? { maxRotations: config.maxHighAssuranceRotations }
      : undefined,
  );
  const defaultCotPolicy =
    config.cotPolicy !== undefined ? validateCotPolicy(config.cotPolicy) : undefined;
  if (
    config.maxPriorCacheEntries !== undefined &&
    (!Number.isInteger(config.maxPriorCacheEntries) || config.maxPriorCacheEntries < 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `maxPriorCacheEntries must be an integer >= 1 (got ${String(config.maxPriorCacheEntries)}).`,
    );
  }
  let stage0Config: Stage0PreRouterConfig | undefined;
  if (config.stage0PreRouter !== undefined) {
    const validatedArt = parseStage0PreRouterArtifact(config.stage0PreRouter.artifact);
    if (
      config.stage0PreRouter.minConfidence !== undefined &&
      (!Number.isFinite(config.stage0PreRouter.minConfidence) ||
        config.stage0PreRouter.minConfidence <= 0 ||
        config.stage0PreRouter.minConfidence > 1)
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `stage0PreRouter.minConfidence must be in (0, 1] (got ${String(config.stage0PreRouter.minConfidence)}).`,
      );
    }
    if (config.stage0PreRouter.enabledQuestionIds !== undefined) {
      for (const qId of config.stage0PreRouter.enabledQuestionIds) {
        if (
          typeof qId !== 'string' ||
          qId.trim().length === 0 ||
          isStage0BlockedQuestion(
            qId,
            { type: 'choice', instructions: 'guard_check', options: { a: 'a', b: 'b' } },
            config.stage0PreRouter.blockedQuestionIds,
          )
        ) {
          throw new DecisionValidationError(
            'ERR_INVALID_PARAMETER',
            `Question "${qId}" is strictly blocked from opt-in Stage-0 pre-routing (guard/risk/noul policy).`,
          );
        }
      }
    }
    stage0Config = {
      ...config.stage0PreRouter,
      artifact: validatedArt,
    };
  }

  const DEFAULT_COT_MAX_THOUGHT_TOKENS = 512;

  let calibrator: StratifiedTemperatureCalibrator | undefined = config.calibrator;
  let cotCalibrator: StratifiedTemperatureCalibrator | undefined = config.cotCalibrator;
  let conformalQuantiles: SplitConformalArtifact | undefined = config.conformalQuantiles;
  let cotConformalQuantiles: SplitConformalArtifact | undefined = config.cotConformalQuantiles;
  let oodTree: WhitenedMahalanobisBallTree | undefined =
    config.oodIndex === undefined
      ? undefined
      : config.oodIndex instanceof WhitenedMahalanobisBallTree
        ? config.oodIndex
        : WhitenedMahalanobisBallTree.fromJSON(config.oodIndex);

  let initPromise: Promise<void> | undefined;
  const priorCache =
    config.priorCache ??
    new PrefixCache<readonly number[]>({
      maxEntries: config.maxPriorCacheEntries ?? 512,
    });
  let lastDetectedModelId: string | undefined = config.modelId;

  const validateConformalAlpha = (
    art: SplitConformalArtifact | undefined,
    label: string,
  ): void => {
    if (
      art !== undefined &&
      config.conformalAlpha !== undefined &&
      Math.abs(art.alpha - config.conformalAlpha) > 1e-6
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Configured conformalAlpha (${config.conformalAlpha}) does not match ${label} (${art.alpha}).`,
      );
    }
  };

  if (config.hotReloader !== undefined && config.conformalAlpha !== undefined) {
    config.hotReloader.registerValidator?.((snap) => {
      validateConformalAlpha(snap.conformalQuantiles, 'hot-reloaded conformal quantiles alpha');
      validateConformalAlpha(
        snap.cotConformalQuantiles,
        'hot-reloaded CoT conformal quantiles alpha',
      );
    });
  }

  const syncFromHotReloader = (strict = true): void => {
    if (config.hotReloader === undefined) {
      return;
    }
    const snap = config.hotReloader.getSnapshot();
    if (snap.revision > 0) {
      try {
        validateConformalAlpha(snap.conformalQuantiles, 'hot-reloaded conformal quantiles alpha');
        validateConformalAlpha(
          snap.cotConformalQuantiles,
          'hot-reloaded CoT conformal quantiles alpha',
        );
      } catch (err) {
        if (strict) {
          throw err;
        }
        return;
      }
      if (snap.calibrator !== undefined) {
        calibrator = snap.calibrator;
      }
      if (snap.cotCalibrator !== undefined) {
        cotCalibrator = snap.cotCalibrator;
      }
      if (snap.conformalQuantiles !== undefined) {
        conformalQuantiles = snap.conformalQuantiles;
      }
      if (snap.cotConformalQuantiles !== undefined) {
        cotConformalQuantiles = snap.cotConformalQuantiles;
      }
      if (snap.oodTree !== undefined) {
        oodTree = snap.oodTree;
      }
    }
  };

  const loadArtifacts = async (forceReload = false): Promise<void> => {
    if (config.hotReloader !== undefined) {
      if (forceReload || config.hotReloader.getSnapshot().revision === 0) {
        const res = await config.hotReloader.reloadNow();
        if (!res.ok && res.error !== undefined) {
          throw res.error;
        }
      }
      syncFromHotReloader(true);
    }

    let nextCalibrator = calibrator;
    let nextCotCalibrator = cotCalibrator;
    let nextConformal = conformalQuantiles;
    let nextCotConformal = cotConformalQuantiles;
    let nextOodTree = oodTree;

    if ((forceReload || nextCalibrator === undefined) && config.calibrationPath !== undefined) {
      const text = await readFile(config.calibrationPath, 'utf8');
      nextCalibrator = validateStratifiedCalibratorJson(JSON.parse(text));
    }
    if ((forceReload || nextCotCalibrator === undefined) && config.cotCalibrationPath !== undefined) {
      const text = await readFile(config.cotCalibrationPath, 'utf8');
      nextCotCalibrator = validateStratifiedCalibratorJson(JSON.parse(text));
    }
    if ((forceReload || nextConformal === undefined) && config.conformalPath !== undefined) {
      const text = await readFile(config.conformalPath, 'utf8');
      nextConformal = parseSplitConformalArtifact(JSON.parse(text));
    }
    if ((forceReload || nextCotConformal === undefined) && config.cotConformalPath !== undefined) {
      const text = await readFile(config.cotConformalPath, 'utf8');
      nextCotConformal = parseSplitConformalArtifact(JSON.parse(text));
    }
    if ((forceReload || nextOodTree === undefined) && config.oodIndexPath !== undefined) {
      const text = await readFile(config.oodIndexPath, 'utf8');
      nextOodTree = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(text));
    }

    validateConformalAlpha(nextConformal, 'loaded conformal quantiles alpha');
    validateConformalAlpha(nextCotConformal, 'loaded CoT conformal quantiles alpha');

    calibrator = nextCalibrator;
    cotCalibrator = nextCotCalibrator;
    conformalQuantiles = nextConformal;
    cotConformalQuantiles = nextCotConformal;
    oodTree = nextOodTree;
  };

  const init = async (): Promise<void> => {
    if (initPromise === undefined) {
      const pending = loadArtifacts(false).catch((err) => {
        if (initPromise === pending) {
          initPromise = undefined;
        }
        throw err;
      });
      initPromise = pending;
    }
    await initPromise;
  };

  const reloadArtifacts = async (): Promise<void> => {
    if (config.hotReloader !== undefined) {
      const res = await config.hotReloader.reloadNow();
      if (!res.ok && res.error !== undefined) {
        throw res.error;
      }
      syncFromHotReloader(true);
      return;
    }
    const prevInit = initPromise;
    const nextInit = loadArtifacts(true).catch((err) => {
      if (initPromise === nextInit) {
        initPromise = prevInit;
      }
      throw err;
    });
    initPromise = nextInit;
    await nextInit;
  };

  const executePasses = async (
    passes: readonly PendingPass[],
    signal?: AbortSignal,
  ): Promise<{
    readonly results: Map<string, BackendScoreResult>;
    readonly promptTokens: number;
    readonly detectedModelId?: string;
  }> => {
    const results = new Map<string, BackendScoreResult>();
    if (passes.length === 0) {
      return { results, promptTokens: 0 };
    }
    throwIfAborted(signal);

    const useBatch = config.useBatch !== false && typeof config.backend.scoreBatch === 'function';
    let promptTokens = 0;
    let detectedModelId: string | undefined;

    if (useBatch && config.backend.scoreBatch !== undefined) {
      const batchRes = await config.backend.scoreBatch(passes.map((p) => p.request));
      throwIfAborted(signal);
      if (batchRes.length !== passes.length) {
        throw new DecisionValidationError(
          'ERR_INVALID_CALIBRATION_DATA',
          `Backend.scoreBatch returned ${batchRes.length} results for ${passes.length} requests.`,
        );
      }
      for (let i = 0; i < passes.length; i++) {
        const res = batchRes[i]!;
        results.set(passes[i]!.key, res);
        promptTokens += res.promptTokens ?? 0;
        if (detectedModelId === undefined && res.modelId !== undefined) {
          detectedModelId = res.modelId;
        }
      }
    } else {
      for (const item of passes) {
        throwIfAborted(signal);
        const res = await config.backend.scorePass(item.request);
        results.set(item.key, res);
        promptTokens += res.promptTokens ?? 0;
        if (detectedModelId === undefined && res.modelId !== undefined) {
          detectedModelId = res.modelId;
        }
      }
    }

    return {
      results,
      promptTokens,
      ...(detectedModelId !== undefined ? { detectedModelId } : {}),
    };
  };

  const scoreTwoPassCollection = async (
    compiled: CompiledQuestionPrompt,
    basePrompt: string,
    pass1Result: BackendScoreResult,
    keyPrefix: string,
    kind: 'factual' | 'prior',
    signal?: AbortSignal,
  ): Promise<{
    readonly logits: number[];
    readonly promptTokens: number;
  }> => {
    throwIfAborted(signal);
    const buckets = compiled.radixBuckets ?? [];
    const bucketLogits = extractOrderedLogits(pass1Result.tokenLogits, compiled.tokens);
    const bucketLogProbs = toLogProbs(bucketLogits);

    const pass2List: PendingPass[] = buckets.map((bucket) => ({
      key: `${keyPrefix}:b${bucket.bucketIndex}`,
      request: {
        prompt: `${basePrompt}${bucket.bucketKey}`,
        gbnfGrammar: bucket.gbnfGrammar,
        candidateTokens: bucket.subTokens,
        questionId: compiled.questionId,
        kind,
        passIndex: 2,
        ...(kind === 'factual' && basePrompt.startsWith(compiled.contextPrefix)
          ? {
              contextPrefix: compiled.contextPrefix,
              contextPrefixLength: compiled.contextPrefixLength,
            }
          : {}),
        ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
        ...(signal !== undefined ? { signal } : {}),
      },
    }));

    const pass2Exec = await executePasses(pass2List, signal);
    const fullLogits = new Array<number>(compiled.options.length);

    for (let b = 0; b < buckets.length; b++) {
      const bucket = buckets[b]!;
      const bucketRes = pass2Exec.results.get(`${keyPrefix}:b${bucket.bucketIndex}`)!;
      const subLogits = extractOrderedLogits(bucketRes.tokenLogits, bucket.subTokens);
      const subLogProbs = toLogProbs(subLogits);
      const bLogP = bucketLogProbs[b]!;

      for (let j = 0; j < bucket.options.length; j++) {
        const opt = bucket.options[j]!;
        fullLogits[opt.optionIndex] = bLogP + subLogProbs[j]!;
      }
    }

    return {
      logits: fullLogits,
      promptTokens: pass2Exec.promptTokens,
    };
  };

  const evaluate = async (
    rawRequest: DecisionRequest,
    options?: EvaluateOptions,
  ): Promise<DecisionEvaluationResult> => {
    const signal = options?.signal;
    throwIfAborted(signal);
    const t0 = performance.now();
    await init();
    throwIfAborted(signal);
    syncFromHotReloader(false);

    const request = validateDecisionRequest(rawRequest, {
      ...(config.maxQuestions !== undefined ? { maxQuestions: config.maxQuestions } : {}),
      ...(config.maxHighAssuranceRotations !== undefined
        ? { maxHighAssuranceRotations: config.maxHighAssuranceRotations }
        : {}),
      ...(config.minRadixBase !== undefined ? { minRadixBase: config.minRadixBase } : {}),
      ...(config.maxPass2Buckets !== undefined ? { maxPass2Buckets: config.maxPass2Buckets } : {}),
    });
    if (
      request.conformalAlpha !== undefined &&
      conformalQuantiles !== undefined &&
      Math.abs(request.conformalAlpha - conformalQuantiles.alpha) > 1e-6
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Request conformalAlpha (${request.conformalAlpha}) does not match loaded conformal quantiles alpha (${conformalQuantiles.alpha}).`,
      );
    }
    if (
      request.conformalAlpha !== undefined &&
      cotConformalQuantiles !== undefined &&
      Math.abs(request.conformalAlpha - cotConformalQuantiles.alpha) > 1e-6
    ) {
      throw new DecisionValidationError(
        'ERR_INVALID_CONFORMAL_CONFIG',
        `Request conformalAlpha (${request.conformalAlpha}) does not match loaded CoT conformal quantiles alpha (${cotConformalQuantiles.alpha}).`,
      );
    }
    const language =
      request.context.language ??
      detectDominantLanguage(
        request.context.text,
        Object.values(request.questions).map((q) => q.instructions),
      );
    const effectiveContext = {
      ...request.context,
      language,
    };

    const effectiveRadixBase =
      request.radixBase ?? config.radixBase ?? config.backend.recommendedRadixBase;
    if (config.maxPass2Buckets !== undefined) {
      const checkBase = effectiveRadixBase ?? 62;
      for (const [qId, qSpec] of Object.entries(request.questions)) {
        if (qSpec.type === 'choice') {
          const optCount = Object.keys(qSpec.options).length;
          if (optCount > checkBase) {
            const buckets = Math.ceil(optCount / checkBase);
            if (buckets > config.maxPass2Buckets) {
              throw new DecisionValidationError(
                'ERR_INVALID_REQUEST',
                `Choice question "${qId}" requires ${buckets} pass-2 radix buckets at radixBase=${checkBase}, exceeding maxPass2Buckets ceiling (${config.maxPass2Buckets}).`,
                { questionId: qId, buckets, maxPass2Buckets: config.maxPass2Buckets, radixBase: checkBase },
              );
            }
          }
        }
      }
    }

    let activeModelId = config.modelId ?? lastDetectedModelId ?? config.backend.modelId ?? 'local-gguf';
    const isPriorDebiasEnabledForQuestion = (qType: QuestionPrimitiveType): boolean =>
      config.usePriorDebiasing !== undefined
        ? config.usePriorDebiasing
        : (calibrator?.recommendedPriorDebiasingByPrimitive?.[qType] ??
          calibrator?.recommendedUsePriorDebiasing ??
          false);
    const usePriorDebiasing =
      config.usePriorDebiasing !== undefined
        ? config.usePriorDebiasing
        : calibrator?.recommendedPriorDebiasingByPrimitive !== undefined
          ? Object.values(calibrator.recommendedPriorDebiasingByPrimitive).some(Boolean)
          : (calibrator?.recommendedUsePriorDebiasing ?? false);
    const priorDebiasAlpha = config.priorDebiasAlpha ?? 1.0;
    const highAssurance =
      request.highAssurance !== undefined
        ? validateHighAssuranceOptions(
            request.highAssurance,
            config.maxHighAssuranceRotations !== undefined
              ? { maxRotations: config.maxHighAssuranceRotations }
              : undefined,
          )
        : defaultHighAssurance;
    const enforceCotCeiling = config.allowClientCotOverride !== true;
    let effectiveCotPolicy: CotPolicy | undefined;
    if (enforceCotCeiling) {
      const ceiling: CotPolicy = defaultCotPolicy ?? {
        mode: 'off',
        maxThoughtTokens: DEFAULT_COT_MAX_THOUGHT_TOKENS,
        cotTrigger: 'conformal',
        brevityProfile: 'concise',
      };
      if (request.cotPolicy === undefined) {
        effectiveCotPolicy = ceiling;
      } else {
        const cotModeRank: Record<CotPolicyMode, number> = {
          off: 0,
          selective: 1,
          always: 2,
        };
        const reqCot = request.cotPolicy;
        const ceilingMax = ceiling.maxThoughtTokens ?? DEFAULT_COT_MAX_THOUGHT_TOKENS;
        const resolvedMode =
          cotModeRank[reqCot.mode] <= cotModeRank[ceiling.mode] ? reqCot.mode : ceiling.mode;
        const resolvedMax = Math.min(reqCot.maxThoughtTokens ?? ceilingMax, ceilingMax);
        const resolvedBudget =
          ceiling.latencyBudgetMs !== undefined
            ? reqCot.latencyBudgetMs !== undefined
              ? Math.min(reqCot.latencyBudgetMs, ceiling.latencyBudgetMs)
              : ceiling.latencyBudgetMs
            : reqCot.latencyBudgetMs;
        const resolvedRequireAmbiguity =
          (ceiling.requireConformalAmbiguity ?? true)
            ? true
            : (reqCot.requireConformalAmbiguity ?? ceiling.requireConformalAmbiguity ?? true);
        const ceilingTrigger = ceiling.cotTrigger ?? 'conformal';
        const resolvedTrigger = ceilingTrigger;
        const resolvedConfThreshold =
          resolvedTrigger === 'confidence_threshold'
            ? (() => {
                const ceilingThresh = ceiling.cotConfidenceThreshold ?? 0.85;
                return reqCot.cotConfidenceThreshold !== undefined
                  ? Math.min(reqCot.cotConfidenceThreshold, ceilingThresh)
                  : ceilingThresh;
              })()
            : undefined;
        const ceilingBrevity = ceiling.brevityProfile ?? 'concise';
        const resolvedBrevity: CotBrevityProfile =
          ceilingBrevity === 'concise'
            ? 'concise'
            : (reqCot.brevityProfile ?? ceilingBrevity);
        effectiveCotPolicy = {
          mode: resolvedMode,
          maxThoughtTokens: resolvedMax,
          ...(resolvedBudget !== undefined ? { latencyBudgetMs: resolvedBudget } : {}),
          requireConformalAmbiguity: resolvedRequireAmbiguity,
          cotTrigger: resolvedTrigger,
          ...(resolvedConfThreshold !== undefined
            ? { cotConfidenceThreshold: resolvedConfThreshold }
            : {}),
          brevityProfile: resolvedBrevity,
        };
      }
    } else {
      effectiveCotPolicy = request.cotPolicy ?? defaultCotPolicy;
    }
    const cotMode = effectiveCotPolicy?.mode ?? 'off';
    const cotMaxTokens = effectiveCotPolicy?.maxThoughtTokens ?? DEFAULT_COT_MAX_THOUGHT_TOKENS;
    const cotLatencyBudgetMs = effectiveCotPolicy?.latencyBudgetMs;
    const cotRequireAmbiguity = effectiveCotPolicy?.requireConformalAmbiguity ?? true;
    const cotTrigger = effectiveCotPolicy?.cotTrigger ?? 'conformal';
    const cotConfidenceThreshold = effectiveCotPolicy?.cotConfidenceThreshold;
    const cotBrevityProfile: CotBrevityProfile = effectiveCotPolicy?.brevityProfile ?? 'concise';

    const useCotPrior =
      config.usePriorDebiasing !== undefined
        ? config.usePriorDebiasing
        : (cotCalibrator?.recommendedUsePriorDebiasing ?? false);

    if (config.maxLlmSubCallsPerRequest !== undefined) {
      const estimatedSubCalls = estimateWorstCaseLlmSubCalls({
        questions: request.questions,
        ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
        highAssurance,
        ...(request.evaluateComplement !== undefined
          ? { evaluateComplement: request.evaluateComplement }
          : {}),
        usePriorDebiasing,
        useCotPrior,
        cotMode,
      });
      if (estimatedSubCalls > config.maxLlmSubCallsPerRequest) {
        throw new DecisionValidationError(
          'ERR_INVALID_REQUEST',
          `Request worst-case LLM sub-calls (${estimatedSubCalls}) exceed maxLlmSubCallsPerRequest ceiling (${config.maxLlmSubCallsPerRequest}).`,
          {
            estimatedLlmSubCalls: estimatedSubCalls,
            maxLlmSubCallsPerRequest: config.maxLlmSubCallsPerRequest,
          },
        );
      }
    }

    const resolvedTemplateFormat =
      config.promptTemplateFormat ??
      calibrator?.promptTemplateFormat ??
      detectPromptTemplateFromModelId(config.modelId ?? config.backend.modelId);
    const questionEntries = Object.entries(request.questions);
    const compiledList: CompiledQuestionPrompt[] = questionEntries.map(([qId, qSpec]) =>
      compileQuestionPrompt({
        questionId: qId,
        question: qSpec,
        context: effectiveContext,
        ...(request.permutationSeed !== undefined ? { permutationSeed: request.permutationSeed } : {}),
        ...(resolvedTemplateFormat !== undefined ? { templateFormat: resolvedTemplateFormat } : {}),
        ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
      }),
    );

    let priorCacheHits = 0;
    let priorCacheMisses = 0;
    let totalPromptTokens = 0;

    const activeOodEmbedder = config.oodEmbedder ?? stage0Config?.embedder;
    const needBackendEmbedding =
      oodTree !== undefined &&
      request.context.embedding === undefined &&
      oodTree.featureSource === 'native_hidden_state';

    let stage0Vector: readonly number[] | Float32Array | undefined;
    let stage0Mode: Stage0EmbedderMode = 'context_embedding';
    let stage0LatencyMs = 0;

    // Synchronous Layer-0 deterministic evaluation (0 ms, 0 synthetic logprobs, Rule O domain-neutral)
    const answers: Record<string, QuestionDecisionResult> = {};
    const questionHashes: Record<string, string> = {};
    const layer0MatchedQuestions: Record<string, string> = {};
    const layer0Fallthrough: CompiledQuestionPrompt[] = [];
    let anyHardDenyMatched = false;
    let firstHardDenyRuleId: string | undefined;
    let firstHardDenyQuestionId: string | undefined;
    let firstHardDenyReason: string | undefined;
    let layer0ShortCircuitedCount = 0;

    for (const compiled of compiledList) {
      questionHashes[compiled.questionId] = compiled.schemaHash;
      const optionKeys = compiled.options.map((o) => o.key);
      const qSpec = request.questions[compiled.questionId]!;

      let matchedRule: DeterministicRule | undefined;
      let ruleMatch: DeterministicRuleMatch | undefined;

      for (const rule of deterministicRules) {
        if (rule.questionIds !== undefined && !rule.questionIds.includes(compiled.questionId)) {
          continue;
        }
        const hit = rule.evaluate({
          questionId: compiled.questionId,
          question: qSpec,
          allQuestions: request.questions,
          context: effectiveContext,
          language,
          optionKeys,
        });
        if (hit !== null && hit !== undefined) {
          matchedRule = rule;
          ruleMatch = hit;
          break;
        }
      }

      if (matchedRule !== undefined && ruleMatch !== undefined) {
        const matchedOpt = compiled.options.find((o) => o.key === ruleMatch.optionKey);
        if (matchedOpt === undefined) {
          throw new DecisionValidationError(
            'ERR_INVALID_PARAMETER',
            `DeterministicRule "${matchedRule.id}" returned unknown optionKey "${ruleMatch.optionKey}" for question "${compiled.questionId}".`,
            { questionId: compiled.questionId, optionKey: ruleMatch.optionKey, allowedKeys: optionKeys },
          );
        }
        const probabilitiesMap: Record<string, number> = {};
        for (const opt of compiled.options) {
          probabilitiesMap[opt.key] = opt.key === matchedOpt.key ? 1.0 : 0.0;
        }
        const resolvedRuleId =
          typeof ruleMatch.ruleId === 'string' && ruleMatch.ruleId.trim().length > 0
            ? ruleMatch.ruleId
            : matchedRule.id;
        layer0MatchedQuestions[compiled.questionId] = resolvedRuleId;
        if (matchedRule.mode === 'hard_deny') {
          anyHardDenyMatched = true;
          firstHardDenyRuleId ??= resolvedRuleId;
          firstHardDenyQuestionId ??= compiled.questionId;
          firstHardDenyReason ??= ruleMatch.reason;
        }

        answers[compiled.questionId] = {
          questionId: compiled.questionId,
          questionType: compiled.questionType,
          status: 'DECIDED',
          topOption: matchedOpt.key,
          ...(matchedOpt.numericValue !== undefined
            ? {
                topNumericLevel: matchedOpt.numericValue,
                expectedScore: matchedOpt.numericValue,
                ordinalInterval: [matchedOpt.numericValue, matchedOpt.numericValue] as const,
              }
            : {}),
          confidence: 1.0,
          probabilities: probabilitiesMap,
          rawProbabilities: {},
          debiasedLogits: {},
          temperatureUsed: 1.0,
          conformalSet: [matchedOpt.key],
          isSingleton: true,
          abstained: false,
          resolutionPath: 'layer0_deterministic',
          deterministicRuleId: resolvedRuleId,
          deterministicRuleMode: matchedRule.mode,
          deterministicReason: ruleMatch.reason,
          schemaHash: compiled.schemaHash,
        };
      } else {
        layer0Fallthrough.push(compiled);
      }
    }

    // Immediate Layer-0 hard_deny short-circuit BEFORE Stage-0, external OOD embedder, CoT, or LLM:
    // guarantees 0 B of raw PII/secrets ever reach any downstream model or embedder sidecar, while
    // preserving exact_match hybrid fallthrough for non-blocking deterministic rules.
    if (anyHardDenyMatched && layer0Fallthrough.length > 0) {
      const siblingReason = `Short-circuited before neural/embedder execution due to Layer-0 hard_deny rule "${firstHardDenyRuleId ?? 'layer0'}" on sibling question "${firstHardDenyQuestionId ?? 'unknown'}"${firstHardDenyReason !== undefined ? `: ${firstHardDenyReason}` : '.'}`;
      for (const sibling of layer0Fallthrough) {
        layer0ShortCircuitedCount += 1;
        answers[sibling.questionId] = {
          questionId: sibling.questionId,
          questionType: sibling.questionType,
          status: 'ABSTAIN',
          topOption: 'ABSTAINED',
          confidence: 0,
          probabilities: {},
          rawProbabilities: {},
          debiasedLogits: {},
          temperatureUsed: 1.0,
          conformalSet: [],
          isSingleton: false,
          abstained: true,
          abstentionReason: 'LAYER0_HARD_DENY_SHORT_CIRCUIT',
          resolutionPath: 'layer0_deterministic',
          ...(firstHardDenyRuleId !== undefined ? { deterministicRuleId: firstHardDenyRuleId } : {}),
          deterministicReason: siblingReason,
          schemaHash: sibling.schemaHash,
        };
      }
      layer0Fallthrough.length = 0;
    }

    // Opt-in Stage-0 128D micro pre-router (strictly blocked on noul and guard/risk questions).
    const stage0MatchedQuestions: Record<string, Stage0ReceiptMatch> = {};
    const fallthroughCompiled: CompiledQuestionPrompt[] = [];

    if (stage0Config !== undefined && layer0Fallthrough.length > 0) {
      const explicitSet =
        stage0Config.enabledQuestionIds !== undefined
          ? new Set(stage0Config.enabledQuestionIds)
          : undefined;
      const eligibleIds = new Set<string>();

      for (const compiled of layer0Fallthrough) {
        const qSpec = request.questions[compiled.questionId]!;
        const blocked = isStage0BlockedQuestion(
          compiled.questionId,
          qSpec,
          stage0Config.blockedQuestionIds,
        );
        if (explicitSet !== undefined && explicitSet.has(compiled.questionId) && blocked) {
          throw new DecisionValidationError(
            'ERR_INVALID_PARAMETER',
            `Question "${compiled.questionId}" cannot use opt-in Stage-0 pre-routing (blocked on noul/guard/risk).`,
          );
        }
        const keysMatch =
          compiled.options.length === stage0Config.artifact.optionKeys.length &&
          compiled.options.every((o) => stage0Config.artifact.optionKeys.includes(o.key));
        if (
          !blocked &&
          compiled.questionId === stage0Config.artifact.questionId &&
          keysMatch &&
          (explicitSet === undefined || explicitSet.has(compiled.questionId))
        ) {
          eligibleIds.add(compiled.questionId);
        }
      }

      if (eligibleIds.size > 0) {
        if (stage0Config.embedder !== undefined) {
          throwIfAborted(signal);
          const tStage0 = performance.now();
          stage0Vector = await stage0Config.embedder.embed(
            effectiveContext.text,
            signal !== undefined ? { signal } : undefined,
          );
          throwIfAborted(signal);
          stage0LatencyMs = Math.max(0, performance.now() - tStage0);
          stage0Mode = stage0Config.embedder.mode;
        } else if (
          request.context.embedding !== undefined &&
          request.context.featureSource === 'external_embedder' &&
          request.context.embedding.length === stage0Config.artifact.dimension
        ) {
          stage0Vector = request.context.embedding;
          stage0Mode = 'context_embedding';
          stage0LatencyMs = 0;
        }
      }

      const stage0Threshold = stage0Config.minConfidence ?? stage0Config.artifact.minConfidence;

      for (const compiled of layer0Fallthrough) {
        if (!eligibleIds.has(compiled.questionId) || stage0Vector === undefined) {
          fallthroughCompiled.push(compiled);
          continue;
        }

        const s0 = evaluateStage0PreRouter(stage0Config.artifact, stage0Vector);
        const alignedProbs = compiled.options.map(
          (o) => s0.probabilitiesByOption[o.key] ?? 0,
        );
        const optionKeys = compiled.options.map((o) => o.key);

        let conformalSet: readonly string[] = [s0.topOption];
        let isSingleton = true;
        let nonconformityCut: number | undefined;
        let ordinalInterval: readonly [number, number] | undefined;

        if (conformalQuantiles !== undefined) {
          const numericLevels =
            compiled.questionType === 'score'
              ? compiled.options.map((o) => o.numericValue!)
              : undefined;
          const cRes = buildConformalPredictionSet({
            probabilities: alignedProbs,
            optionKeys,
            language,
            questionType: compiled.questionType,
            quantiles: conformalQuantiles,
            ...(numericLevels !== undefined ? { numericLevels } : {}),
          });
          conformalSet = cRes.conformalSet;
          isSingleton = cRes.isSingleton;
          nonconformityCut = cRes.nonconformityCut;
          ordinalInterval = cRes.ordinalInterval;
        }

        if (s0.confidence >= stage0Threshold && isSingleton) {
          const logitsMap: Record<string, number> = {};
          const rawMap: Record<string, number> = {};
          for (let k = 0; k < compiled.options.length; k++) {
            const key = compiled.options[k]!.key;
            const artIdx = stage0Config.artifact.optionKeys.indexOf(key);
            logitsMap[key] = s0.logits[artIdx] ?? 0;
            rawMap[key] = alignedProbs[k]!;
          }
          const topOpt = compiled.options.find((o) => o.key === s0.topOption);
          let expectedScore: number | undefined;
          if (compiled.questionType === 'score') {
            let sumScore = 0;
            for (let k = 0; k < compiled.options.length; k++) {
              sumScore += (compiled.options[k]!.numericValue ?? 0) * (alignedProbs[k] ?? 0);
            }
            expectedScore = sumScore;
            if (ordinalInterval === undefined && topOpt?.numericValue !== undefined) {
              ordinalInterval = [topOpt.numericValue, topOpt.numericValue];
            }
          }
          stage0MatchedQuestions[compiled.questionId] = {
            mode: stage0Mode,
            latencyMs: stage0LatencyMs,
            confidence: s0.confidence,
          };
          answers[compiled.questionId] = {
            questionId: compiled.questionId,
            questionType: compiled.questionType,
            status: 'DECIDED',
            topOption: s0.topOption,
            ...(topOpt?.numericValue !== undefined ? { topNumericLevel: topOpt.numericValue } : {}),
            ...(expectedScore !== undefined ? { expectedScore } : {}),
            confidence: s0.confidence,
            probabilities: s0.probabilitiesByOption,
            rawProbabilities: rawMap,
            debiasedLogits: logitsMap,
            temperatureUsed: stage0Config.artifact.temperature,
            conformalSet,
            isSingleton: true,
            conformalApplied: conformalQuantiles !== undefined,
            ...(conformalQuantiles?.singletonConfidenceThreshold !== undefined
              ? { singletonConfidenceThreshold: conformalQuantiles.singletonConfidenceThreshold }
              : {}),
            ...(nonconformityCut !== undefined ? { nonconformityCut } : {}),
            ...(ordinalInterval !== undefined ? { ordinalInterval } : {}),
            abstained: false,
            resolutionPath: 'stage0_prerouter',
            stage0Confidence: s0.confidence,
            stage0EmbedderMode: stage0Mode,
            stage0LatencyMs,
            schemaHash: compiled.schemaHash,
          };
        } else {
          fallthroughCompiled.push(compiled);
        }
      }
      if (
        needBackendEmbedding &&
        fallthroughCompiled.length === 0 &&
        Object.keys(stage0MatchedQuestions).length > 0
      ) {
        // Native hidden-state OOD requires at least one neural pass when context.embedding is absent.
        for (const matchedId of Object.keys(stage0MatchedQuestions)) {
          delete stage0MatchedQuestions[matchedId];
          delete answers[matchedId];
        }
        fallthroughCompiled.push(...layer0Fallthrough);
      }
    } else {
      fallthroughCompiled.push(...layer0Fallthrough);
    }

    const stage0MatchedCount = Object.keys(stage0MatchedQuestions).length;
    const isCotBudgetError = (err: unknown): boolean => {
      if (!(err instanceof Error)) {
        return false;
      }
      const code = (err as { code?: unknown }).code;
      if (code === 'ERR_REQUEST_ABORTED') {
        return false;
      }
      return (
        err.name === 'AbortError' ||
        code === 'ERR_COT_TIMEOUT' ||
        code === 'ERR_COT_LATENCY_BUDGET_EXCEEDED' ||
        code === 'ERR_REQUEST_TIMEOUT' ||
        code === 'ETIMEDOUT'
      );
    };

    // Pre-check OOD before System-2 CoT whenever an embedding is already available (context, Stage-0 embedder, or JL sketch).
    let preOodQuery: ReturnType<WhitenedMahalanobisBallTree['queryNearest']> | undefined;
    if (oodTree !== undefined && (fallthroughCompiled.length > 0 || stage0MatchedCount > 0)) {
      if (request.context.embedding !== undefined) {
        if (request.context.featureSource === undefined) {
          throw new OodBallTreeError(
            'ERR_OOD_FEATURE_SOURCE_MISMATCH',
            'DecisionContext.featureSource is required when DecisionContext.embedding is provided.',
          );
        }
        preOodQuery = oodTree.queryNearest(
          request.context.embedding,
          request.context.featureSource,
          language,
        );
      } else if (oodTree.featureSource === 'external_embedder') {
        const expectedOodDim = oodTree.inputDimension ?? oodTree.dimension;
        const canReuseStage0Vector =
          stage0Vector !== undefined &&
          stage0Vector.length === expectedOodDim &&
          (config.oodEmbedder === undefined || config.oodEmbedder === stage0Config?.embedder);
        if (canReuseStage0Vector && stage0Vector !== undefined) {
          preOodQuery = oodTree.queryNearest(stage0Vector, 'external_embedder', language);
        } else if (activeOodEmbedder !== undefined) {
          throwIfAborted(signal);
          const oodVec = await activeOodEmbedder.embed(
            normalizeTextForOod(effectiveContext.text),
            signal !== undefined ? { signal } : undefined,
          );
          throwIfAborted(signal);
          preOodQuery = oodTree.queryNearest(oodVec, 'external_embedder', language);
        } else if (stage0Vector !== undefined) {
          preOodQuery = oodTree.queryNearest(stage0Vector, 'external_embedder', language);
        }
      } else if (oodTree.featureSource === 'signed_ngram_jl_128d') {
        preOodQuery = oodTree.queryNearest(
          computeSignedNgramSketch128d(request.context.text),
          'signed_ngram_jl_128d',
          language,
        );
      }
    }

    const effectiveCotMode = preOodQuery?.isOod === true ? 'off' : cotMode;
    const alwaysCotResults = new Map<
      string,
      { readonly cotRes: ThoughtScoreResult; readonly rawLogits: number[] }
    >();
    const system1Compiled: CompiledQuestionPrompt[] = [];
    const receiptWarnings: string[] = [];
    if (effectiveCotMode !== 'off') {
      receiptWarnings.push(
        'System-2 CoT is EXPERIMENTAL_NON_PRODUCTION (disabled by default; excluded from v1.0.0 GA calibration guarantees).',
      );
    }
    let cotPreStartLatencyMs = 0;
    let cotBudgetExceeded = false;
    let backendEmbedding: readonly number[] | Float32Array | undefined;
    let backendFeatureSource: OodFeatureSource | undefined;

    const resolveCotLogits = async (
      compiled: CompiledQuestionPrompt,
      cotRes: ThoughtScoreResult,
      keyPrefix: string,
      passSignal?: AbortSignal,
    ): Promise<number[] | null> => {
      if (compiled.strategy === 'single_pass_gbnf') {
        return extractOrderedLogits(cotRes.tokenLogits, compiled.tokens);
      }
      const hasAllOptionLogits = compiled.options.every((o) => {
        const val = cotRes.tokenLogits[o.token];
        return typeof val === 'number' && Number.isFinite(val);
      });
      if (hasAllOptionLogits) {
        return compiled.options.map((o) => cotRes.tokenLogits[o.token]!);
      }
      const hasAllBucketLogits = compiled.tokens.every((tok) => {
        const val = cotRes.tokenLogits[tok];
        return typeof val === 'number' && Number.isFinite(val);
      });
      if (hasAllBucketLogits && cotRes.thoughtText !== undefined) {
        const thoughtPrompt = assembleThoughtAnswerPrompt(
          buildThoughtPromptParts(compiled, { brevityProfile: cotBrevityProfile }),
          cotRes.thoughtText,
        );
        const twoPass = await scoreTwoPassCollection(
          compiled,
          thoughtPrompt,
          cotRes,
          keyPrefix,
          'factual',
          passSignal,
        );
        totalPromptTokens += twoPass.promptTokens;
        return twoPass.logits;
      }
      return null;
    };

    const loraCacheTag = config.loraId !== undefined ? `lora=${config.loraId}` : 'lora=default';
    const priorSnapshots = new Map<string, readonly number[]>();
    const queueOrSnapshotPrior = (
      compiledItem: CompiledQuestionPrompt,
      passKey: string,
      pending: PendingPass[],
    ): void => {
      const cacheKey = `${compiledItem.schemaHash}::${activeModelId}::${loraCacheTag}`;
      const cached = priorCache.get(cacheKey);
      if (cached !== undefined) {
        priorSnapshots.set(passKey, cached);
        priorCacheHits++;
      } else {
        priorCacheMisses++;
        pending.push({
          key: passKey,
          request: {
            prompt: compiledItem.priorPrompt,
            gbnfGrammar: compiledItem.gbnfGrammar,
            candidateTokens: compiledItem.tokens,
            questionId: compiledItem.questionId,
            kind: 'prior',
            passIndex: 1,
            ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
            ...(signal !== undefined ? { signal } : {}),
          },
        });
      }
    };
    const resolvePriorLogits = async (
      compiledItem: CompiledQuestionPrompt,
      passKey: string,
      pass1ResultsMap: ReadonlyMap<string, BackendScoreResult>,
      lookupModelId: string,
      storeModelId: string,
    ): Promise<readonly number[]> => {
      const snap = priorSnapshots.get(passKey);
      if (snap !== undefined) {
        return snap;
      }
      const lookupKey = `${compiledItem.schemaHash}::${lookupModelId}::${loraCacheTag}`;
      const storeKey = `${compiledItem.schemaHash}::${storeModelId}::${loraCacheTag}`;
      const cached = priorCache.get(lookupKey) ?? priorCache.get(storeKey);
      if (cached !== undefined) {
        return cached;
      }
      let pRes = pass1ResultsMap.get(passKey);
      if (pRes === undefined) {
        const fallbackExec = await executePasses(
          [
            {
              key: passKey,
              request: {
                prompt: compiledItem.priorPrompt,
                gbnfGrammar: compiledItem.gbnfGrammar,
                candidateTokens: compiledItem.tokens,
                questionId: compiledItem.questionId,
                kind: 'prior',
                passIndex: 1,
                ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
                ...(signal !== undefined ? { signal } : {}),
              },
            },
          ],
          signal,
        );
        totalPromptTokens += fallbackExec.promptTokens;
        pRes = fallbackExec.results.get(passKey)!;
      }
      let pLogits: number[];
      if (compiledItem.strategy === 'radix62_two_pass') {
        const twoPassP = await scoreTwoPassCollection(
          compiledItem,
          compiledItem.priorPrompt,
          pRes,
          passKey,
          'prior',
          signal,
        );
        pLogits = twoPassP.logits;
        totalPromptTokens += twoPassP.promptTokens;
      } else {
        pLogits = extractOrderedLogits(pRes.tokenLogits, compiledItem.tokens);
      }
      priorCache.set(storeKey, pLogits);
      return pLogits;
    };

    const priorLogitsByQ = new Map<string, readonly number[]>();

    if (effectiveCotMode === 'always' && fallthroughCompiled.length > 0) {
      if (typeof config.backend.scoreQuestionWithThought !== 'function') {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          'cotPolicy.mode "always" requires DecisionBackend.scoreQuestionWithThought().',
        );
      }
      const tCotStart = performance.now();
      for (const compiled of fallthroughCompiled) {
        throwIfAborted(signal);
        const elapsedMs = performance.now() - t0;
        if (cotLatencyBudgetMs !== undefined && elapsedMs >= cotLatencyBudgetMs) {
          cotBudgetExceeded = true;
          system1Compiled.push(compiled);
          continue;
        }
        const parts = buildThoughtPromptParts(compiled, { brevityProfile: cotBrevityProfile });
        try {
          const cotRes = await config.backend.scoreQuestionWithThought(compiled, {
            maxThoughtTokens: cotMaxTokens,
            stopSequences: parts.thoughtStopSequences,
            brevityProfile: cotBrevityProfile,
            ...(cotLatencyBudgetMs !== undefined
              ? { timeoutMs: Math.max(1, Math.floor(cotLatencyBudgetMs - elapsedMs)) }
              : {}),
            ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
            ...(needBackendEmbedding && backendEmbedding === undefined ? { extractEmbedding: true } : {}),
            ...(signal !== undefined ? { signal } : {}),
          });
          throwIfAborted(signal);
          totalPromptTokens += cotRes.promptTokens ?? 0;
          if (backendEmbedding === undefined && cotRes.embedding !== undefined) {
            backendEmbedding = cotRes.embedding;
            backendFeatureSource = cotRes.featureSource;
          }
          if (cotRes.modelId !== undefined && config.modelId === undefined) {
            activeModelId = cotRes.modelId;
            lastDetectedModelId = cotRes.modelId;
          }
          const rawLogits = await resolveCotLogits(
            compiled,
            cotRes,
            `cotAlways:${compiled.questionId}`,
            signal,
          );
          if (rawLogits === null) {
            receiptWarnings.push(`COT_TWO_PASS_UNSUPPORTED:${compiled.questionId}`);
            system1Compiled.push(compiled);
            continue;
          }
          alwaysCotResults.set(compiled.questionId, { cotRes, rawLogits });
        } catch (err) {
          throwIfAborted(signal);
          if (cotLatencyBudgetMs !== undefined && isCotBudgetError(err)) {
            cotBudgetExceeded = true;
            system1Compiled.push(compiled);
            continue;
          }
          throw err;
        }
      }
      if (useCotPrior && alwaysCotResults.size > 0) {
        const alwaysPriorLookupModelId = activeModelId;
        const alwaysPriorPending: PendingPass[] = [];
        const alwaysCompiledList: CompiledQuestionPrompt[] = [];
        for (const qId of alwaysCotResults.keys()) {
          const compiled = fallthroughCompiled.find((c) => c.questionId === qId)!;
          alwaysCompiledList.push(compiled);
          queueOrSnapshotPrior(compiled, `cotAlwaysPrior:${qId}`, alwaysPriorPending);
        }
        const alwaysPriorExec = await executePasses(alwaysPriorPending, signal);
        totalPromptTokens += alwaysPriorExec.promptTokens;
        if (alwaysPriorExec.detectedModelId !== undefined && config.modelId === undefined) {
          activeModelId = alwaysPriorExec.detectedModelId;
          lastDetectedModelId = alwaysPriorExec.detectedModelId;
        }
        for (const compiled of alwaysCompiledList) {
          const resolvedPrior = await resolvePriorLogits(
            compiled,
            `cotAlwaysPrior:${compiled.questionId}`,
            alwaysPriorExec.results,
            alwaysPriorLookupModelId,
            activeModelId,
          );
          priorLogitsByQ.set(compiled.questionId, resolvedPrior);
        }
      }
      cotPreStartLatencyMs = Math.max(0, performance.now() - tCotStart);
    } else {
      system1Compiled.push(...fallthroughCompiled);
    }

    // Queue Pass 1 factual/complement/rotation prompts separately from prior prompts so shared
    // document prefixes are never collapsed against `[N/A]` baseline requests in scoreBatch().
    const pass1FactualPending: PendingPass[] = [];
    const pass1PriorPending: PendingPass[] = [];
    for (let i = 0; i < system1Compiled.length; i++) {
      const compiled = system1Compiled[i]!;
      pass1FactualPending.push({
        key: `factual:${compiled.questionId}`,
        request: {
          prompt: compiled.prompt,
          gbnfGrammar: compiled.gbnfGrammar,
          candidateTokens: compiled.tokens,
          questionId: compiled.questionId,
          kind: 'factual',
          passIndex: 1,
          contextPrefix: compiled.contextPrefix,
          contextPrefixLength: compiled.contextPrefixLength,
          ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
          ...(needBackendEmbedding && backendEmbedding === undefined && i === 0 ? { extractEmbedding: true } : {}),
          ...(signal !== undefined ? { signal } : {}),
        },
      });

      if (isPriorDebiasEnabledForQuestion(compiled.questionType)) {
        queueOrSnapshotPrior(compiled, `prior:${compiled.questionId}`, pass1PriorPending);
      }
    }

    // Optional complement prompts for noul questions when evaluateComplement or highAssurance is enabled.
    const complementCompiledMap = new Map<string, CompiledQuestionPrompt>();
    if (request.evaluateComplement || highAssurance.enabled) {
      for (const compiled of system1Compiled) {
        const qId = compiled.questionId;
        const qSpec = request.questions[qId]!;
        if (qSpec.type === 'noul') {
          const compInstructions =
            qSpec.complementInstructions ??
            (language === 'ar'
              ? `عكس التقييم السابق — هل الإجابة نفي (لا) على: ${qSpec.instructions}`
              : `Negated evaluation — is the answer NO to: ${qSpec.instructions}`);
          const compCompiled = compileQuestionPrompt({
            questionId: `${qId}__complement`,
            question: {
              type: 'noul',
              instructions: compInstructions,
            },
            context: effectiveContext,
            ...(resolvedTemplateFormat !== undefined ? { templateFormat: resolvedTemplateFormat } : {}),
          });
          complementCompiledMap.set(qId, compCompiled);
          pass1FactualPending.push({
            key: `comp:${qId}`,
            request: {
              prompt: compCompiled.prompt,
              gbnfGrammar: compCompiled.gbnfGrammar,
              candidateTokens: compCompiled.tokens,
              questionId: compCompiled.questionId,
              kind: 'complement',
              passIndex: 1,
              contextPrefix: compCompiled.contextPrefix,
              contextPrefixLength: compCompiled.contextPrefixLength,
              ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
              ...(signal !== undefined ? { signal } : {}),
            },
          });
          if (isPriorDebiasEnabledForQuestion('noul')) {
            queueOrSnapshotPrior(compCompiled, `compPrior:${qId}`, pass1PriorPending);
          }
        }
      }
    }

    // Optional shared-prefix cyclic choice rotations when highAssurance is enabled (single_pass_gbnf & radix62_two_pass).
    const rotatedCompiledMap = new Map<
      string,
      readonly { readonly shift: number; readonly compiled: CompiledQuestionPrompt }[]
    >();
    if (highAssurance.enabled) {
      for (const compiled of system1Compiled) {
        if (compiled.questionType !== 'choice') {
          continue;
        }
        const qSpec = request.questions[compiled.questionId]!;
        const shifts = computeCyclicShifts(compiled.options.length, highAssurance.choiceRotations);
        const branchList: { readonly shift: number; readonly compiled: CompiledQuestionPrompt }[] = [];
        for (const shift of shifts.slice(1)) {
          const rotCompiled = compileQuestionPrompt({
            questionId: compiled.questionId,
            question: qSpec,
            context: effectiveContext,
            cyclicShift: shift,
            ...(request.permutationSeed !== undefined ? { permutationSeed: request.permutationSeed } : {}),
            ...(resolvedTemplateFormat !== undefined ? { templateFormat: resolvedTemplateFormat } : {}),
            ...(effectiveRadixBase !== undefined ? { radixBase: effectiveRadixBase } : {}),
          });
          branchList.push({ shift, compiled: rotCompiled });
          pass1FactualPending.push({
            key: `rot:${compiled.questionId}:${shift}`,
            request: {
              prompt: rotCompiled.prompt,
              gbnfGrammar: rotCompiled.gbnfGrammar,
              candidateTokens: rotCompiled.tokens,
              questionId: rotCompiled.questionId,
              kind: 'factual',
              passIndex: 1,
              contextPrefix: rotCompiled.contextPrefix,
              contextPrefixLength: rotCompiled.contextPrefixLength,
              ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
              ...(signal !== undefined ? { signal } : {}),
            },
          });
          if (isPriorDebiasEnabledForQuestion('choice')) {
            queueOrSnapshotPrior(
              rotCompiled,
              `rotPrior:${compiled.questionId}:${shift}`,
              pass1PriorPending,
            );
          }
        }
        if (branchList.length > 0) {
          rotatedCompiledMap.set(compiled.questionId, branchList);
        }
      }
    }

    const modelStart = performance.now();
    throwIfAborted(signal);
    const pass1FactualExec = await executePasses(pass1FactualPending, signal);
    const pass1PriorExec = await executePasses(pass1PriorPending, signal);
    throwIfAborted(signal);
    const pass1Results = new Map<string, BackendScoreResult>([
      ...pass1FactualExec.results,
      ...pass1PriorExec.results,
    ]);
    totalPromptTokens += pass1FactualExec.promptTokens + pass1PriorExec.promptTokens;
    const priorLookupModelId = activeModelId;
    const detectedModelId = pass1FactualExec.detectedModelId ?? pass1PriorExec.detectedModelId;
    if (detectedModelId !== undefined && config.modelId === undefined) {
      activeModelId = detectedModelId;
      lastDetectedModelId = detectedModelId;
    }

    // Extract raw logits for factual, prior, and rotated HA branches (including Radix Pass 2 when K > radixBase)
    const factualLogitsByQ = new Map<string, number[]>();
    const rotatedFactualLogitsByKey = new Map<string, number[]>();
    const rotatedPriorLogitsByKey = new Map<string, readonly number[]>();

    for (const compiled of system1Compiled) {
      const fRes = pass1Results.get(`factual:${compiled.questionId}`)!;
      if (backendEmbedding === undefined && fRes.embedding !== undefined) {
        backendEmbedding = fRes.embedding;
        backendFeatureSource = fRes.featureSource;
      }

      if (compiled.strategy === 'radix62_two_pass') {
        const twoPass = await scoreTwoPassCollection(
          compiled,
          compiled.prompt,
          fRes,
          `factual:${compiled.questionId}`,
          'factual',
          signal,
        );
        factualLogitsByQ.set(compiled.questionId, twoPass.logits);
        totalPromptTokens += twoPass.promptTokens;
      } else {
        factualLogitsByQ.set(
          compiled.questionId,
          extractOrderedLogits(fRes.tokenLogits, compiled.tokens),
        );
      }

      if (isPriorDebiasEnabledForQuestion(compiled.questionType)) {
        const resolvedPrior = await resolvePriorLogits(
          compiled,
          `prior:${compiled.questionId}`,
          pass1Results,
          priorLookupModelId,
          activeModelId,
        );
        priorLogitsByQ.set(compiled.questionId, resolvedPrior);
      }

      const rotList = rotatedCompiledMap.get(compiled.questionId);
      if (rotList !== undefined) {
        for (const branch of rotList) {
          const rotKey = `rot:${compiled.questionId}:${branch.shift}`;
          const rotPriorKey = `rotPrior:${compiled.questionId}:${branch.shift}`;
          const rRes = pass1Results.get(rotKey)!;
          if (branch.compiled.strategy === 'radix62_two_pass') {
            const twoPassRot = await scoreTwoPassCollection(
              branch.compiled,
              branch.compiled.prompt,
              rRes,
              rotKey,
              'factual',
              signal,
            );
            rotatedFactualLogitsByKey.set(rotKey, twoPassRot.logits);
            totalPromptTokens += twoPassRot.promptTokens;
          } else {
            rotatedFactualLogitsByKey.set(
              rotKey,
              extractOrderedLogits(rRes.tokenLogits, branch.compiled.tokens),
            );
          }

          if (isPriorDebiasEnabledForQuestion('choice')) {
            const resolvedRotPrior = await resolvePriorLogits(
              branch.compiled,
              rotPriorKey,
              pass1Results,
              priorLookupModelId,
              activeModelId,
            );
            rotatedPriorLogitsByKey.set(rotPriorKey, resolvedRotPrior);
          }
        }
      }
    }
    let modelLatencyMs =
      cotPreStartLatencyMs +
      (system1Compiled.length > 0 ? Math.max(0, performance.now() - modelStart) : 0);

    // OOD Check (runs on fallthrough items AND Stage-0 hits when an embedding is present; skipped when all questions resolved deterministically at Layer-0)
    let oodSummary: OodEvaluationSummary = {
      checked: false,
      abstained: false,
      distance: 0,
      thresholdTau: Infinity,
      gamma: 0,
    };

    if (oodTree !== undefined && (fallthroughCompiled.length > 0 || stage0MatchedCount > 0)) {
      let oodQuery = preOodQuery;
      if (oodQuery === undefined) {
        if (backendEmbedding !== undefined && backendFeatureSource !== undefined) {
          oodQuery = oodTree.queryNearest(backendEmbedding, backendFeatureSource, language);
        } else if (fallthroughCompiled.length > 0) {
          throw new OodBallTreeError(
            'ERR_OOD_FEATURE_SOURCE_MISMATCH',
            `OOD index requires "${oodTree.featureSource}" embeddings, but none were provided by context or backend.`,
            { expectedFeatureSource: oodTree.featureSource },
          );
        }
      }

      if (oodQuery !== undefined) {
        oodSummary = {
          checked: true,
          abstained: oodQuery.isOod,
          distance: oodQuery.distance,
          thresholdTau: oodQuery.thresholdTau,
          gamma: oodQuery.gamma,
          featureSource: oodQuery.featureSource,
          nearestPrototypeIndex: oodQuery.nearestPrototypeIndex,
          ...(oodQuery.languageUsed !== undefined ? { languageUsed: oodQuery.languageUsed } : {}),
          ...(oodQuery.trapSphereTriggered ? { trapSphereTriggered: true } : {}),
          ...(oodQuery.trapSphereId !== undefined ? { trapSphereId: oodQuery.trapSphereId } : {}),
          ...(oodQuery.trapSphereDistance !== undefined ? { trapSphereDistance: oodQuery.trapSphereDistance } : {}),
          ...(oodQuery.trapSphereRadius !== undefined ? { trapSphereRadius: oodQuery.trapSphereRadius } : {}),
        };
      }
    }

    if (stage0MatchedCount > 0 && oodSummary.checked && (oodSummary.abstained || oodSummary.gamma > 0)) {
      const compiledById = new Map(compiledList.map((c) => [c.questionId, c]));
      for (const qId of Object.keys(stage0MatchedQuestions)) {
        const compiled = compiledById.get(qId);
        const existing = answers[qId];
        if (compiled === undefined || existing === undefined) continue;
        const baseVec = compiled.options.map((o) => existing.probabilities[o.key] ?? 0);
        const discountedVec =
          oodSummary.gamma > 0 ? applyEpistemicDiscount(baseVec, oodSummary.gamma) : baseVec;
        let topIdx = 0;
        let maxConf = discountedVec[0] ?? 0;
        for (let i = 1; i < discountedVec.length; i++) {
          if (discountedVec[i]! > maxConf) {
            maxConf = discountedVec[i]!;
            topIdx = i;
          }
        }
        const discountedMap: Record<string, number> = {};
        for (let i = 0; i < compiled.options.length; i++) {
          discountedMap[compiled.options[i]!.key] = discountedVec[i]!;
        }
        const abstainedNow = existing.abstained || oodSummary.abstained;
        const reasonNow: AbstentionReason | undefined = oodSummary.abstained
          ? oodSummary.trapSphereTriggered
            ? 'OOD_TRAP_SPHERE'
            : 'OOD_MANIFOLD_SHIFT'
          : existing.abstentionReason;
        let nextTopNumericLevel = existing.topNumericLevel;
        let nextExpectedScore = existing.expectedScore;
        if (compiled.questionType === 'score') {
          nextTopNumericLevel = compiled.options[topIdx]?.numericValue;
          let sumScore = 0;
          for (let i = 0; i < compiled.options.length; i++) {
            sumScore += (compiled.options[i]!.numericValue ?? 0) * discountedVec[i]!;
          }
          nextExpectedScore = sumScore;
        }
        answers[qId] = {
          ...existing,
          status: abstainedNow ? 'ABSTAIN' : 'DECIDED',
          topOption: compiled.options[topIdx]!.key,
          ...(nextTopNumericLevel !== undefined ? { topNumericLevel: nextTopNumericLevel } : {}),
          ...(nextExpectedScore !== undefined ? { expectedScore: nextExpectedScore } : {}),
          confidence: maxConf,
          probabilities: discountedMap,
          abstained: abstainedNow,
          ...(reasonNow !== undefined ? { abstentionReason: reasonNow } : {}),
        };
      }
    }

    // Calibrate, reconcile (if highAssurance), discount, conformalize, and detect abstention per question
    const scoreSecondaryBranchCalibrated = async (
      branchCompiled: CompiledQuestionPrompt,
      resultKey: string,
      priorResultKey: string,
    ): Promise<number[]> => {
      const preResolved = rotatedFactualLogitsByKey.get(resultKey);
      let bRaw: number[];
      if (preResolved !== undefined) {
        bRaw = preResolved;
      } else {
        const bRes = pass1Results.get(resultKey)!;
        bRaw = extractOrderedLogits(bRes.tokenLogits, branchCompiled.tokens);
      }
      let bDebiased = bRaw;
      if (isPriorDebiasEnabledForQuestion(branchCompiled.questionType)) {
        const bPrior =
          rotatedPriorLogitsByKey.get(priorResultKey) ??
          (await resolvePriorLogits(
            branchCompiled,
            priorResultKey,
            pass1Results,
            priorLookupModelId,
            activeModelId,
          ));
        bDebiased = applyPriorDebiasing(bRaw, bPrior, priorDebiasAlpha);
      }
      return calibrator !== undefined
        ? applyStratifiedCalibration(bDebiased, language, branchCompiled.questionType, calibrator).probabilities
        : softmax(bDebiased);
    };

    const cotOutputTokensByQ = new Map<string, number>();

    const finalizeCotQuestionResult = (
      compiled: CompiledQuestionPrompt,
      cotRes: ThoughtScoreResult,
      rawLogits: number[],
    ): QuestionDecisionResult => {
      const rawProbsVec = softmax(rawLogits);
      const activeCotCal = cotCalibrator ?? calibrator;
      const priorLogits = priorLogitsByQ.get(compiled.questionId);
      const debiasedVec =
        useCotPrior && priorLogits !== undefined
          ? applyPriorDebiasing(rawLogits, priorLogits, priorDebiasAlpha)
          : rawLogits.slice();

      let calibratedProbsVec: number[];
      let temperatureUsed = 1.0;
      if (activeCotCal !== undefined) {
        const calRes = applyStratifiedCalibration(
          debiasedVec,
          language,
          compiled.questionType,
          activeCotCal,
        );
        calibratedProbsVec = calRes.probabilities;
        temperatureUsed = calRes.temperatureUsed;
      } else {
        calibratedProbsVec = softmax(debiasedVec);
      }

      const finalProbsVec =
        oodSummary.gamma > 0
          ? applyEpistemicDiscount(calibratedProbsVec, oodSummary.gamma)
          : calibratedProbsVec;

      let topIdx = 0;
      let maxConf = finalProbsVec[0]!;
      for (let i = 1; i < finalProbsVec.length; i++) {
        if (finalProbsVec[i]! > maxConf) {
          maxConf = finalProbsVec[i]!;
          topIdx = i;
        }
      }

      const optionKeys = compiled.options.map((o) => o.key);
      const topOpt = compiled.options[topIdx]!;
      let conformalSet: readonly string[] = [topOpt.key];
      let isSingleton = true;
      let nonconformityCut: number | undefined;
      let ordinalInterval: readonly [number, number] | undefined;

      const activeCotConformal = cotConformalQuantiles ?? conformalQuantiles;
      if (activeCotConformal !== undefined) {
        const numericLevels =
          compiled.questionType === 'score'
            ? compiled.options.map((o) => o.numericValue!)
            : undefined;
        const cRes = buildConformalPredictionSet({
          probabilities: calibratedProbsVec,
          optionKeys,
          language,
          questionType: compiled.questionType,
          quantiles: activeCotConformal,
          ...(numericLevels !== undefined ? { numericLevels } : {}),
        });
        conformalSet = cRes.conformalSet;
        isSingleton = cRes.isSingleton;
        nonconformityCut = cRes.nonconformityCut;
        ordinalInterval = cRes.ordinalInterval;
      }

      if (cotRes.cotHitCap) {
        isSingleton = false;
      }

      const probabilitiesMap: Record<string, number> = {};
      const rawProbabilitiesMap: Record<string, number> = {};
      const debiasedLogitsMap: Record<string, number> = {};
      for (let i = 0; i < compiled.options.length; i++) {
        const key = compiled.options[i]!.key;
        probabilitiesMap[key] = finalProbsVec[i]!;
        rawProbabilitiesMap[key] = rawProbsVec[i]!;
        debiasedLogitsMap[key] = debiasedVec[i]!;
      }

      const questionAbstained = oodSummary.abstained || cotRes.cotHitCap || !isSingleton;
      const questionAbstentionReason: AbstentionReason | undefined = oodSummary.abstained
        ? oodSummary.trapSphereTriggered
          ? 'OOD_TRAP_SPHERE'
          : 'OOD_MANIFOLD_SHIFT'
        : cotRes.cotHitCap
          ? 'COT_HIT_CAP'
          : !isSingleton
            ? 'CONFORMAL_AMBIGUITY'
            : undefined;

      let expectedScore: number | undefined;
      if (compiled.questionType === 'score') {
        let sumScore = 0;
        for (let i = 0; i < compiled.options.length; i++) {
          sumScore += (compiled.options[i]!.numericValue ?? 0) * finalProbsVec[i]!;
        }
        expectedScore = sumScore;
      }

      cotOutputTokensByQ.set(
        compiled.questionId,
        cotRes.outputTokens ?? cotRes.thoughtTokens,
      );

      return {
        questionId: compiled.questionId,
        questionType: compiled.questionType,
        status: questionAbstained ? 'ABSTAIN' : 'DECIDED',
        topOption: topOpt.key,
        ...(topOpt.numericValue !== undefined ? { topNumericLevel: topOpt.numericValue } : {}),
        ...(expectedScore !== undefined ? { expectedScore } : {}),
        confidence: maxConf,
        probabilities: probabilitiesMap,
        rawProbabilities: rawProbabilitiesMap,
        debiasedLogits: debiasedLogitsMap,
        temperatureUsed,
        conformalSet,
        isSingleton,
        conformalApplied: activeCotConformal !== undefined,
        ...(activeCotConformal?.singletonConfidenceThreshold !== undefined
          ? { singletonConfidenceThreshold: activeCotConformal.singletonConfidenceThreshold }
          : {}),
        ...(nonconformityCut !== undefined ? { nonconformityCut } : {}),
        abstained: questionAbstained,
        ...(questionAbstentionReason !== undefined ? { abstentionReason: questionAbstentionReason } : {}),
        ...(ordinalInterval !== undefined ? { ordinalInterval } : {}),
        resolutionPath: 'system2_cot',
        cotApplied: true,
        thoughtTokens: cotRes.thoughtTokens,
        cotHitCap: cotRes.cotHitCap,
        schemaHash: compiled.schemaHash,
      };
    };

    for (const [qId, entry] of alwaysCotResults.entries()) {
      const compiled = fallthroughCompiled.find((c) => c.questionId === qId)!;
      answers[qId] = finalizeCotQuestionResult(compiled, entry.cotRes, entry.rawLogits);
    }

    for (const compiled of system1Compiled) {
      const rawLogits = factualLogitsByQ.get(compiled.questionId)!;
      const rawProbsVec = softmax(rawLogits);

      const priorLogits = priorLogitsByQ.get(compiled.questionId);
      const debiasedVec =
        isPriorDebiasEnabledForQuestion(compiled.questionType) && priorLogits !== undefined
          ? applyPriorDebiasing(rawLogits, priorLogits, priorDebiasAlpha)
          : rawLogits.slice();

      let calibratedProbsVec: number[];
      let temperatureUsed = 1.0;
      if (calibrator !== undefined) {
        const calRes = applyStratifiedCalibration(
          debiasedVec,
          language,
          compiled.questionType,
          calibrator,
        );
        calibratedProbsVec = calRes.probabilities;
        temperatureUsed = calRes.temperatureUsed;
      } else {
        calibratedProbsVec = softmax(debiasedVec);
      }

      let coherence: ComplementCoherenceReport | undefined;
      let questionHaMeta: QuestionHighAssuranceSummary | undefined;
      let conflictAbstained = false;
      let preOodCoherenceError: number | undefined;
      const compCompiled = complementCompiledMap.get(compiled.questionId);
      const compCalibrated =
        compCompiled !== undefined && compiled.questionType === 'noul'
          ? await scoreSecondaryBranchCalibrated(
              compCompiled,
              `comp:${compiled.questionId}`,
              `compPrior:${compiled.questionId}`,
            )
          : undefined;

      if (highAssurance.enabled && compCalibrated !== undefined) {
        preOodCoherenceError = computeComplementCoherenceError(calibratedProbsVec[0]!, compCalibrated[0]!);
        const preOodRec = reconcileComplementProbabilities(calibratedProbsVec[0]!, compCalibrated[0]!);
        calibratedProbsVec = [preOodRec.pA, preOodRec.pNotA];
        if (
          highAssurance.complementConflictThreshold !== undefined &&
          preOodCoherenceError > highAssurance.complementConflictThreshold
        ) {
          conflictAbstained = true;
        }
        questionHaMeta = {
          branches: 2,
          ...(conflictAbstained ? { conflictAbstained: true } : {}),
        };
      } else if (highAssurance.enabled && compiled.questionType === 'choice') {
        const rotList = rotatedCompiledMap.get(compiled.questionId);
        if (rotList !== undefined && rotList.length > 0) {
          const branchMaps: Record<string, number>[] = [];
          const primaryMap: Record<string, number> = {};
          for (let i = 0; i < compiled.options.length; i++) {
            primaryMap[compiled.options[i]!.key] = calibratedProbsVec[i]!;
          }
          branchMaps.push(primaryMap);
          for (const branch of rotList) {
            const rotCal = await scoreSecondaryBranchCalibrated(
              branch.compiled,
              `rot:${compiled.questionId}:${branch.shift}`,
              `rotPrior:${compiled.questionId}:${branch.shift}`,
            );
            const rotMap: Record<string, number> = {};
            for (let j = 0; j < branch.compiled.options.length; j++) {
              rotMap[branch.compiled.options[j]!.key] = rotCal[j]!;
            }
            branchMaps.push(rotMap);
          }
          const agg = aggregatePermutedDistributionsLogSpace(branchMaps);
          calibratedProbsVec = compiled.options.map((opt) => agg.probabilities[opt.key]!);
          questionHaMeta = {
            branches: agg.permutationCount,
            maxPairwiseTvd: agg.maxPairwiseTvd,
            meanPairwiseTvd: agg.meanPairwiseTvd,
          };
        }
      }

      const finalProbsVec =
        oodSummary.gamma > 0
          ? applyEpistemicDiscount(calibratedProbsVec, oodSummary.gamma)
          : calibratedProbsVec;

      let topIdx = 0;
      let maxConf = finalProbsVec[0]!;
      for (let i = 1; i < finalProbsVec.length; i++) {
        if (finalProbsVec[i]! > maxConf) {
          maxConf = finalProbsVec[i]!;
          topIdx = i;
        }
      }

      const optionKeys = compiled.options.map((o) => o.key);
      const topOpt = compiled.options[topIdx]!;

      let conformalSet: readonly string[] = [topOpt.key];
      let isSingleton = true;
      let nonconformityCut: number | undefined;
      let ordinalInterval: readonly [number, number] | undefined;

      if (conformalQuantiles !== undefined) {
        const numericLevels =
          compiled.questionType === 'score'
            ? compiled.options.map((o) => o.numericValue!)
            : undefined;
        const cRes = buildConformalPredictionSet({
          probabilities: calibratedProbsVec,
          optionKeys,
          language,
          questionType: compiled.questionType,
          quantiles: conformalQuantiles,
          ...(numericLevels !== undefined ? { numericLevels } : {}),
        });
        conformalSet = cRes.conformalSet;
        isSingleton = cRes.isSingleton;
        nonconformityCut = cRes.nonconformityCut;
        ordinalInterval = cRes.ordinalInterval;
      }

      // Conformal ambiguity tracked uniformly in final answer scan below

      if (compCalibrated !== undefined) {
        const compProbs =
          oodSummary.gamma > 0
            ? applyEpistemicDiscount(compCalibrated, oodSummary.gamma)
            : compCalibrated;
        const pCompYes = compProbs[0]!;
        if (highAssurance.enabled && preOodCoherenceError !== undefined) {
          coherence = {
            error: preOodCoherenceError,
            pComplementPositive: pCompYes,
            reconciledPositive: finalProbsVec[0]!,
          };
        } else {
          const pYes = finalProbsVec[0]!;
          const error = computeComplementCoherenceError(pYes, pCompYes);
          const reconciled = reconcileComplementProbabilities(pYes, pCompYes);
          coherence = {
            error,
            pComplementPositive: pCompYes,
            reconciledPositive: reconciled.pA,
          };
        }
      }

      const probabilitiesMap: Record<string, number> = {};
      const rawProbabilitiesMap: Record<string, number> = {};
      const debiasedLogitsMap: Record<string, number> = {};
      for (let i = 0; i < compiled.options.length; i++) {
        const key = compiled.options[i]!.key;
        probabilitiesMap[key] = finalProbsVec[i]!;
        rawProbabilitiesMap[key] = rawProbsVec[i]!;
        debiasedLogitsMap[key] = debiasedVec[i]!;
      }

      const questionAbstained = oodSummary.abstained || conflictAbstained || !isSingleton;
      const questionAbstentionReason: AbstentionReason | undefined = oodSummary.abstained
        ? oodSummary.trapSphereTriggered
          ? 'OOD_TRAP_SPHERE'
          : 'OOD_MANIFOLD_SHIFT'
        : conflictAbstained
          ? 'COHERENCE_CONFLICT'
          : !isSingleton
            ? 'CONFORMAL_AMBIGUITY'
            : undefined;

      let expectedScore: number | undefined;
      if (compiled.questionType === 'score') {
        let sumScore = 0;
        for (let i = 0; i < compiled.options.length; i++) {
          sumScore += (compiled.options[i]!.numericValue ?? 0) * finalProbsVec[i]!;
        }
        expectedScore = sumScore;
      }

      answers[compiled.questionId] = {
        questionId: compiled.questionId,
        questionType: compiled.questionType,
        status: questionAbstained ? 'ABSTAIN' : 'DECIDED',
        topOption: topOpt.key,
        ...(topOpt.numericValue !== undefined ? { topNumericLevel: topOpt.numericValue } : {}),
        ...(expectedScore !== undefined ? { expectedScore } : {}),
        confidence: maxConf,
        probabilities: probabilitiesMap,
        rawProbabilities: rawProbabilitiesMap,
        debiasedLogits: debiasedLogitsMap,
        temperatureUsed,
        conformalSet,
        isSingleton,
        conformalApplied: conformalQuantiles !== undefined,
        ...(conformalQuantiles?.singletonConfidenceThreshold !== undefined
          ? { singletonConfidenceThreshold: conformalQuantiles.singletonConfidenceThreshold }
          : {}),
        ...(nonconformityCut !== undefined ? { nonconformityCut } : {}),
        abstained: questionAbstained,
        ...(questionAbstentionReason !== undefined ? { abstentionReason: questionAbstentionReason } : {}),
        ...(ordinalInterval !== undefined ? { ordinalInterval } : {}),
        ...(coherence !== undefined ? { coherence } : {}),
        ...(questionHaMeta !== undefined ? { highAssurance: questionHaMeta } : {}),
        resolutionPath: 'neural',
        schemaHash: compiled.schemaHash,
      };
    }

    // Opt-in Selective System-2 CoT escalation triggered by conformal ambiguity / Clopper-Pearson threshold / confidence threshold
    if (effectiveCotMode === 'selective' && !oodSummary.abstained && fallthroughCompiled.length > 0) {
      const selectiveTargets = fallthroughCompiled.filter((compiled) => {
        const ans = answers[compiled.questionId];
        if (ans === undefined || ans.resolutionPath !== 'neural') {
          return false;
        }
        if (cotTrigger === 'confidence_threshold') {
          const threshold = cotConfidenceThreshold ?? ans.singletonConfidenceThreshold ?? 0.85;
          const belowThreshold = !Number.isFinite(threshold) || ans.confidence < threshold;
          return cotRequireAmbiguity ? belowThreshold : ans.abstained || belowThreshold;
        }
        const meetsSingletonGate =
          ans.isSingleton &&
          (ans.singletonConfidenceThreshold === undefined ||
            (Number.isFinite(ans.singletonConfidenceThreshold) &&
              ans.confidence >= ans.singletonConfidenceThreshold));
        return cotRequireAmbiguity ? !meetsSingletonGate : ans.abstained || !meetsSingletonGate;
      });

      if (selectiveTargets.length > 0) {
        if (typeof config.backend.scoreQuestionWithThought !== 'function') {
          throw new DecisionValidationError(
            'ERR_INVALID_PARAMETER',
            'cotPolicy.mode "selective" triggered conformal ambiguity escalation, but DecisionBackend.scoreQuestionWithThought() is not implemented.',
          );
        }
        const tSelCot = performance.now();
        for (const compiled of selectiveTargets) {
          throwIfAborted(signal);
          const elapsedMs = performance.now() - t0;
          if (cotLatencyBudgetMs !== undefined && elapsedMs >= cotLatencyBudgetMs) {
            cotBudgetExceeded = true;
            break;
          }
          const parts = buildThoughtPromptParts(compiled, { brevityProfile: cotBrevityProfile });
          try {
            const cotRes = await config.backend.scoreQuestionWithThought(compiled, {
              maxThoughtTokens: cotMaxTokens,
              stopSequences: parts.thoughtStopSequences,
              brevityProfile: cotBrevityProfile,
              ...(cotLatencyBudgetMs !== undefined
                ? { timeoutMs: Math.max(1, Math.floor(cotLatencyBudgetMs - elapsedMs)) }
                : {}),
              ...(config.loraId !== undefined ? { loraId: config.loraId } : {}),
              ...(signal !== undefined ? { signal } : {}),
            });
            throwIfAborted(signal);
            totalPromptTokens += cotRes.promptTokens ?? 0;
            if (cotRes.modelId !== undefined && config.modelId === undefined) {
              activeModelId = cotRes.modelId;
              lastDetectedModelId = cotRes.modelId;
            }
            const rawLogits = await resolveCotLogits(
              compiled,
              cotRes,
              `cotSel:${compiled.questionId}`,
              signal,
            );
            if (rawLogits === null) {
              receiptWarnings.push(`COT_TWO_PASS_UNSUPPORTED:${compiled.questionId}`);
              continue;
            }
            if (useCotPrior && !priorLogitsByQ.has(compiled.questionId)) {
              const selPriorPending: PendingPass[] = [];
              queueOrSnapshotPrior(compiled, `cotSelPrior:${compiled.questionId}`, selPriorPending);
              if (selPriorPending.length > 0) {
                const selPriorExec = await executePasses(selPriorPending, signal);
                totalPromptTokens += selPriorExec.promptTokens;
                priorLogitsByQ.set(
                  compiled.questionId,
                  await resolvePriorLogits(
                    compiled,
                    `cotSelPrior:${compiled.questionId}`,
                    selPriorExec.results,
                    activeModelId,
                    activeModelId,
                  ),
                );
              } else {
                priorLogitsByQ.set(
                  compiled.questionId,
                  await resolvePriorLogits(
                    compiled,
                    `cotSelPrior:${compiled.questionId}`,
                    pass1Results,
                    priorLookupModelId,
                    activeModelId,
                  ),
                );
              }
            }
            answers[compiled.questionId] = finalizeCotQuestionResult(compiled, cotRes, rawLogits);
          } catch (err) {
            throwIfAborted(signal);
            if (cotLatencyBudgetMs !== undefined && isCotBudgetError(err)) {
              cotBudgetExceeded = true;
              break;
            }
            throw err;
          }
        }
        modelLatencyMs += Math.max(0, performance.now() - tSelCot);
      }
    }

    const layer0Count = Object.keys(layer0MatchedQuestions).length;
    const stage0Count = Object.keys(stage0MatchedQuestions).length;
    let neuralCount = 0;
    let cotCount = 0;
    let totalCotOutputTokens = 0;
    let totalCotThoughtTokens = 0;
    let anyCotHitCap = false;
    let anyConflictAbstained = false;
    let anyNonSingleton = false;

    for (const compiled of fallthroughCompiled) {
      const ans = answers[compiled.questionId]!;
      if (ans.resolutionPath === 'system2_cot') {
        cotCount++;
        totalCotThoughtTokens += ans.thoughtTokens ?? 0;
        totalCotOutputTokens += cotOutputTokensByQ.get(compiled.questionId) ?? ans.thoughtTokens ?? 0;
        if (ans.cotHitCap === true) {
          anyCotHitCap = true;
        }
      } else {
        neuralCount++;
      }
      if (ans.abstentionReason === 'COHERENCE_CONFLICT') {
        anyConflictAbstained = true;
      }
      if (!ans.isSingleton) {
        anyNonSingleton = true;
      }
    }

    const effectiveLayer0Count = layer0Count + layer0ShortCircuitedCount;
    const executionPath: ExecutionPath =
      cotCount === compiledList.length
        ? 'system2_cot'
        : neuralCount === compiledList.length
          ? 'neural'
          : effectiveLayer0Count === compiledList.length
            ? 'layer0_deterministic'
            : stage0Count === compiledList.length
              ? 'stage0_prerouter'
              : 'hybrid';

    const nonLayer0Count = compiledList.length - effectiveLayer0Count;
    const anyLayer0ShortCircuited = layer0ShortCircuitedCount > 0;
    const abstained =
      anyLayer0ShortCircuited ||
      (nonLayer0Count > 0 &&
        (oodSummary.abstained || anyCotHitCap || anyConflictAbstained || anyNonSingleton));
    const escalationReason: AbstentionReason | null =
      !abstained
        ? null
        : anyLayer0ShortCircuited
          ? 'LAYER0_HARD_DENY_SHORT_CIRCUIT'
          : oodSummary.abstained
            ? oodSummary.trapSphereTriggered
              ? 'OOD_TRAP_SPHERE'
              : 'OOD_MANIFOLD_SHIFT'
            : anyCotHitCap
              ? 'COT_HIT_CAP'
              : anyConflictAbstained
                ? 'COHERENCE_CONFLICT'
                : anyNonSingleton
                  ? 'CONFORMAL_AMBIGUITY'
                  : null;

    const provenanceAttestation = config.provenanceAttestation ?? config.backend.provenanceAttestation;
    const resolvedLicense = config.resolvedLicense ?? config.backend.resolvedLicense;
    const latencyMs = Math.max(0, performance.now() - t0);
    const status: DecisionOutcomeStatus = abstained ? 'ABSTAIN' : 'DECIDED';
    const timestampIso = new Date().toISOString();
    const requestContextSha256 = computeCanonicalSha256(
      normalizeForReceiptHash({
        text: effectiveContext.text,
        ...(effectiveContext.domain !== undefined ? { domain: effectiveContext.domain } : {}),
        language: effectiveContext.language,
        ...(effectiveContext.metadata !== undefined ? { metadata: effectiveContext.metadata } : {}),
        ...(effectiveContext.featureSource !== undefined
          ? { featureSource: effectiveContext.featureSource }
          : {}),
      }),
    );
    const nonLayer0Answers = compiledList
      .map((c) => answers[c.questionId])
      .filter(
        (ans): ans is QuestionDecisionResult =>
          ans !== undefined && ans.resolutionPath !== 'layer0_deterministic',
      );
    const conformalApplied =
      nonLayer0Answers.length > 0
        ? nonLayer0Answers.every((ans) => ans.conformalApplied === true)
        : conformalQuantiles !== undefined;
    const receiptSingletonThreshold =
      conformalQuantiles?.singletonConfidenceThreshold ??
      (cotCount > 0 ? cotConformalQuantiles?.singletonConfidenceThreshold : undefined);
    const actorId =
      typeof options?.actorId === 'string' && options.actorId.trim().length > 0
        ? options.actorId.trim()
        : undefined;

    const receiptPayload = {
      receiptVersion: 1 as const,
      modelId: activeModelId,
      language,
      outputTokens: cotCount > 0 ? totalCotOutputTokens : (0 as const),
      ...(cotCount > 0
        ? {
            thoughtTokens: totalCotThoughtTokens,
            cotHitCap: anyCotHitCap,
          }
        : {}),
      ...(cotBudgetExceeded ? { cotBudgetExceeded: true } : {}),
      ...(effectiveCotMode !== 'off' ? { cotScopeStatus: 'EXPERIMENTAL_NON_PRODUCTION' as const } : {}),
      wanEgressBytes: 0 as const,
      promptTokens: totalPromptTokens,
      latencyMs,
      questionHashes,
      priorCacheHits,
      priorCacheMisses,
      ...(calibrator !== undefined ? { calibratorSha256: calibrator.artifactSha256 } : {}),
      ...(cotCount > 0 && cotCalibrator !== undefined
        ? { cotCalibratorSha256: cotCalibrator.artifactSha256 }
        : {}),
      ...(conformalQuantiles !== undefined ? { conformalSha256: conformalQuantiles.artifactSha256 } : {}),
      ...(cotCount > 0 && cotConformalQuantiles !== undefined
        ? { cotConformalSha256: cotConformalQuantiles.artifactSha256 }
        : {}),
      ...(receiptSingletonThreshold !== undefined
        ? { singletonConfidenceThreshold: receiptSingletonThreshold }
        : {}),
      ...(oodTree !== undefined ? { oodIndexSha256: oodTree.artifactSha256 } : {}),
      ...(highAssurance.enabled && fallthroughCompiled.length > 0
        ? {
            highAssuranceApplied: true,
            highAssuranceBranches: pass1FactualPending.length,
          }
        : {}),
      executionPath,
      modelLatencyMs,
      ...(layer0Count > 0 ? { layer0MatchedQuestions } : {}),
      ...(stage0Count > 0 ? { stage0MatchedQuestions } : {}),
      ...(provenanceAttestation !== undefined ? { provenanceAttestation } : {}),
      ...(resolvedLicense !== undefined ? { resolvedLicense } : {}),
      ...(receiptWarnings.length > 0 ? { warnings: receiptWarnings } : {}),
      requestContextSha256,
      timestampIso,
      ...(actorId !== undefined ? { actorId } : {}),
      conformalApplied,
    };

    const receiptSha256 = computeVerdictReceiptSha256({
      requestContextSha256,
      answers,
      status,
      abstained,
      ood: oodSummary,
      timestampIso,
      ...(actorId !== undefined ? { actorId } : {}),
    });

    const receipt: TurnDecisionReceipt = {
      ...receiptPayload,
      receiptSha256,
    };

    return {
      status,
      abstained,
      escalationReason,
      language,
      answers,
      ood: oodSummary,
      receipt,
    };
  };

  return {
    init,
    reloadArtifacts,
    evaluate,
    clearPriorCache: () => {
      priorCache.clear();
    },
    getPriorCacheSize: () => priorCache.size,
  };
}
