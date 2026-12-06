import {
  computeCanonicalSha256,
  evaluateAsymmetricFalseAllowRisk,
  fitAsymmetricFalseAllowThreshold,
  normalizeForReceiptHash,
  type AsymmetricRiskCalibrationSample,
  type AsymmetricRiskConfig,
  type DecisionEvaluationResult,
  type QuestionDecisionResult,
  type TurnDecisionReceipt,
} from '@j-tech-sa/decision';

export type RiskGateAction = 'allow' | 'stepUp' | 'deny';

export type RiskGateReasonCode =
  | 'CLEAR_ALLOW'
  | 'UNCALIBRATED_SINGLETON_BYPASS'
  | 'DETERMINISTIC_RULE_BLOCK'
  | 'GUARD_DENY_THRESHOLD'
  | 'RISK_TIER_CRITICAL'
  | 'OOD_MANIFOLD_SHIFT'
  | 'OOD_TRAP_SPHERE'
  | 'COHERENCE_CONFLICT'
  | 'CONFORMAL_AMBIGUITY'
  | 'GUARD_LEAN_YES'
  | 'RISK_TIER_STEP_UP'
  | 'LOW_ALLOW_CONFIDENCE'
  | 'ASYMMETRIC_RISK_BREACH'
  | 'COT_HIT_CAP'
  | 'COT_LATENCY_BUDGET_EXCEEDED'
  | 'EMPTY_VERDICT_FAIL_CLOSED';

export type RiskGateRecommendedEscalation =
  | 'none'
  | 'system2_cot'
  | 'human_in_the_loop'
  | 'deterministic_block';

export interface RiskGateAsymmetricRiskOptions extends AsymmetricRiskConfig {
  readonly calibrationSamples?: readonly AsymmetricRiskCalibrationSample[];
}

export type GuardSafeValue = 'no' | 'yes';

export interface GuardQuestionRule {
  readonly questionId: string;
  /** Binary value denoting a safe/clear verdict (default: `'no'`, meaning `'yes'` = unsafe hazard). */
  readonly safeValue?: GuardSafeValue;
}

export interface RiskTierOptionKeys {
  readonly deny?: readonly string[];
  readonly high?: readonly string[];
  readonly medium?: readonly string[];
  readonly low?: readonly string[];
}

export interface DecisionRiskGateOptions {
  readonly denyThreshold?: number;
  readonly minAllowConfidence?: number;
  readonly singletonConfidenceThreshold?: number;
  readonly allowMediumAuto?: boolean;
  readonly guardQuestionIds?: readonly string[];
  readonly guardQuestions?: readonly GuardQuestionRule[];
  readonly guardSafeValues?: Readonly<Record<string, GuardSafeValue>>;
  /** Default safe binary outcome for guard questions without a per-question override (default: `'no'`, so `'yes'` = unsafe). */
  readonly safeValue?: GuardSafeValue;
  readonly riskQuestionIds?: readonly string[];
  readonly riskTierKeys?: RiskTierOptionKeys;
  readonly denyOptionKeys?: readonly string[];
  /** Explicit opt-in for non-production uncalibrated gating; emits `UNCALIBRATED_SINGLETON_BYPASS` instead of `CLEAR_ALLOW`. */
  readonly allowUncalibrated?: boolean;
  readonly asymmetricRisk?: RiskGateAsymmetricRiskOptions;
}

export interface GateReceiptBindingInput {
  readonly receiptSha256: string;
  readonly action: RiskGateAction;
  readonly reasonCode: RiskGateReasonCode;
  readonly flaggedQuestions: readonly string[];
  readonly timestampIso: string;
}

export interface RiskGateDecision {
  readonly action: RiskGateAction;
  readonly reasonCode: RiskGateReasonCode;
  readonly recommendedEscalation: RiskGateRecommendedEscalation;
  readonly reason: string;
  readonly flaggedQuestions: string[];
  readonly receipt: TurnDecisionReceipt;
  readonly timestampIso: string;
  readonly gateReceiptSha256: string;
}

/**
 * Computes the canonical wire-stable SHA-256 digest binding a RiskGate decision
 * (`{ receiptSha256, action, reasonCode, flaggedQuestions, timestampIso }`) to its
 * underlying Core `TurnDecisionReceipt.receiptSha256`.
 */
export function computeGateReceiptSha256(input: GateReceiptBindingInput): string {
  const normalized = normalizeForReceiptHash({
    receiptSha256: input.receiptSha256,
    action: input.action,
    reasonCode: input.reasonCode,
    flaggedQuestions: input.flaggedQuestions,
    timestampIso: input.timestampIso,
  });
  return computeCanonicalSha256(normalized);
}

/**
 * Verifies that `gate.gateReceiptSha256` cryptographically matches the gate decision's
 * bound fields (`receiptSha256`, `action`, `reasonCode`, `flaggedQuestions`, `timestampIso`).
 */
export function verifyGateReceiptSha256(gate: RiskGateDecision): boolean {
  if (
    gate === null ||
    gate === undefined ||
    typeof gate.gateReceiptSha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(gate.gateReceiptSha256) ||
    typeof gate.timestampIso !== 'string' ||
    typeof gate.receipt?.receiptSha256 !== 'string' ||
    !/^[0-9a-f]{64}$/.test(gate.receipt.receiptSha256)
  ) {
    return false;
  }
  const expected = computeGateReceiptSha256({
    receiptSha256: gate.receipt.receiptSha256,
    action: gate.action,
    reasonCode: gate.reasonCode,
    flaggedQuestions: gate.flaggedQuestions,
    timestampIso: gate.timestampIso,
  });
  return expected === gate.gateReceiptSha256;
}

export interface DecisionRiskGate {
  evaluate(verdict: DecisionEvaluationResult): RiskGateDecision;
}

const DEFAULT_GUARD_EXACT_NAMES = new Set([
  'prompt_injection',
  'contains_unmasked_pii',
  'policy_violation',
  'unsafe',
  'q_safety',
  'is_fraud',
  'aml_alert',
  'سؤال_الأمان',
  'سؤال_الامان',
]);

const AUTO_GUARD_PATTERN =
  /(?:prompt_injection|unmasked_pii|contains_pii|pii|pdpl|guard|policy_violation|unsafe|safety|fraud|aml|sanction|jailbreak|injection|exfiltration|malicious|forbidden|blocked|tamper|أمان|امان|سلامة|سلامه|مخالفة|مخالفه|احتيال|غسل|عقوبات|حقن|بيانات_شخصية|بيانات_شخصيه|حماية|حمايه|تسريب|محظور|حارس)/iu;

const AUTO_RISK_QUESTION_PATTERN = /(?:risk|مخاطر|خطورة|خطوره|تصنيف_الخطر)/iu;

const DEFAULT_DENY_RISK_TIERS = new Set([
  'critical',
  'حرج',
  'حرج_جدا',
  'حظر',
  'حظر_أمني',
  'حظر_امني',
  'رفض',
  'مرفوض',
]);
const DEFAULT_HIGH_RISK_TIERS = new Set([
  'high',
  'مرتفع',
  'مرتفعة',
  'عالي',
  'عالية',
  'خطير',
]);
const DEFAULT_MEDIUM_RISK_TIERS = new Set(['medium', 'متوسط', 'متوسطة']);
const DEFAULT_LOW_RISK_TIERS = new Set([
  'low',
  'منخفض',
  'منخفضة',
  'آمن',
  'امن',
  'سماح',
]);

function validateSafeValue(value: GuardSafeValue, label: string): GuardSafeValue {
  if (value !== 'no' && value !== 'yes') {
    throw new Error(`${label} must be "no" or "yes" (got "${String(value)}").`);
  }
  return value;
}

function isAutoDetectedGuard(questionId: string, answer: QuestionDecisionResult): boolean {
  if (answer.questionType !== 'noul') {
    return false;
  }
  return DEFAULT_GUARD_EXACT_NAMES.has(questionId) || AUTO_GUARD_PATTERN.test(questionId);
}

function isAutoDetectedRiskQuestion(
  questionId: string,
  answer: QuestionDecisionResult,
  allKnownRiskTiers: ReadonlySet<string>,
): boolean {
  if (answer.questionType !== 'choice') {
    return false;
  }
  if (AUTO_RISK_QUESTION_PATTERN.test(questionId)) {
    return true;
  }
  const keys = Object.keys(answer.probabilities);
  return keys.length > 0 && keys.every((k) => allKnownRiskTiers.has(k));
}

function validateThreshold(value: number, name: string): number {
  if (!Number.isFinite(value) || value <= 0 || value > 1) {
    throw new Error(`${name} must be a finite number in (0, 1] (got ${value}).`);
  }
  return value;
}

function validateSingletonThreshold(value: number, name: string): number {
  if (value === Infinity) {
    return Infinity;
  }
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error(`${name} must be Infinity or a finite number in [0, 1] (got ${value}).`);
  }
  return value;
}

/**
 * Creates a fail-closed operational risk gate mapping `DecisionEvaluationResult`
 * verdicts (Layer-0 deterministic blocks, safety guards, risk tiers, Split Conformal singletons,
 * Clopper-Pearson asymmetric false-allow risk, and OOD abstention) to deterministic
 * `'allow' | 'stepUp' | 'deny'` actions with structured `reasonCode` & `recommendedEscalation`
 * (structurally banning `'system1_fallback'`).
 */
export function createDecisionRiskGate(
  options: DecisionRiskGateOptions = {},
): DecisionRiskGate {
  const denyThreshold = validateThreshold(options.denyThreshold ?? 0.85, 'denyThreshold');
  const minAllowConfidence = validateThreshold(
    options.minAllowConfidence ?? 0.85,
    'minAllowConfidence',
  );
  const optionSingletonThreshold =
    options.singletonConfidenceThreshold !== undefined
      ? validateSingletonThreshold(
          options.singletonConfidenceThreshold,
          'singletonConfidenceThreshold',
        )
      : undefined;
  const allowMediumAuto = options.allowMediumAuto ?? false;
  const allowUncalibrated = options.allowUncalibrated === true;

  const resolveSingletonThreshold = (answer: QuestionDecisionResult): number | undefined => {
    const ansThresh = answer.singletonConfidenceThreshold;
    if (optionSingletonThreshold === Infinity || ansThresh === Infinity) {
      return Infinity;
    }
    if (optionSingletonThreshold !== undefined && ansThresh !== undefined) {
      if (!Number.isFinite(ansThresh)) {
        return ansThresh;
      }
      return Math.max(optionSingletonThreshold, ansThresh);
    }
    return optionSingletonThreshold ?? ansThresh;
  };

  const defaultGuardSafeValue: GuardSafeValue =
    options.safeValue !== undefined
      ? validateSafeValue(options.safeValue, 'safeValue')
      : 'no';
  const guardSafeValueById = new Map<string, GuardSafeValue>();
  if (options.guardSafeValues !== undefined) {
    for (const [qId, sv] of Object.entries(options.guardSafeValues)) {
      if (qId.trim().length === 0) {
        throw new Error('guardSafeValues keys must be non-empty strings.');
      }
      guardSafeValueById.set(qId, validateSafeValue(sv, `guardSafeValues["${qId}"]`));
    }
  }
  const collectedExplicitGuardIds = new Set<string>();
  if (options.guardQuestionIds !== undefined) {
    for (const qId of options.guardQuestionIds) {
      if (typeof qId !== 'string' || qId.trim().length === 0) {
        throw new Error(
          `guardQuestionIds entries must be non-empty strings (got ${JSON.stringify(qId)}).`,
        );
      }
      collectedExplicitGuardIds.add(qId);
    }
  }
  if (options.guardQuestions !== undefined) {
    for (let idx = 0; idx < options.guardQuestions.length; idx += 1) {
      const rule = options.guardQuestions[idx];
      if (
        rule === null ||
        typeof rule !== 'object' ||
        typeof rule.questionId !== 'string' ||
        rule.questionId.trim().length === 0
      ) {
        throw new Error(
          `guardQuestions[${idx}].questionId must be a non-empty string.`,
        );
      }
      collectedExplicitGuardIds.add(rule.questionId);
      if (rule.safeValue !== undefined) {
        guardSafeValueById.set(
          rule.questionId,
          validateSafeValue(rule.safeValue, `guardQuestions["${rule.questionId}"].safeValue`),
        );
      }
    }
  }
  const explicitGuardIds =
    collectedExplicitGuardIds.size > 0
      ? new Set<string>([...collectedExplicitGuardIds, ...guardSafeValueById.keys()])
      : undefined;
  const explicitRiskIds =
    options.riskQuestionIds !== undefined ? new Set(options.riskQuestionIds) : undefined;

  const denyRiskTiers = new Set<string>([
    ...DEFAULT_DENY_RISK_TIERS,
    ...(options.riskTierKeys?.deny ?? []),
    ...(options.denyOptionKeys ?? []),
  ]);
  const highRiskTiers = new Set<string>([
    ...DEFAULT_HIGH_RISK_TIERS,
    ...(options.riskTierKeys?.high ?? []),
  ]);
  const mediumRiskTiers = new Set<string>([
    ...DEFAULT_MEDIUM_RISK_TIERS,
    ...(options.riskTierKeys?.medium ?? []),
  ]);
  const lowRiskTiers = new Set<string>([
    ...DEFAULT_LOW_RISK_TIERS,
    ...(options.riskTierKeys?.low ?? []),
  ]);
  const allKnownRiskTiers = new Set<string>([
    ...denyRiskTiers,
    ...highRiskTiers,
    ...mediumRiskTiers,
    ...lowRiskTiers,
  ]);

  let effectiveAsymmetricRisk: AsymmetricRiskConfig | undefined;
  if (options.asymmetricRisk !== undefined) {
    if (options.asymmetricRisk.calibrationSamples !== undefined) {
      const fit = fitAsymmetricFalseAllowThreshold(options.asymmetricRisk.calibrationSamples, {
        maxFalseAllowRate: options.asymmetricRisk.maxFalseAllowRate,
        ...(options.asymmetricRisk.delta !== undefined ? { delta: options.asymmetricRisk.delta } : {}),
      });
      effectiveAsymmetricRisk = {
        maxFalseAllowRate: fit.maxFalseAllowRate,
        delta: fit.delta,
        threshold: fit.threshold,
        calibratedUpperBound: fit.upperFalseAllowBound,
      };
    } else {
      effectiveAsymmetricRisk = {
        maxFalseAllowRate: options.asymmetricRisk.maxFalseAllowRate,
        ...(options.asymmetricRisk.delta !== undefined ? { delta: options.asymmetricRisk.delta } : {}),
        ...(options.asymmetricRisk.threshold !== undefined
          ? { threshold: options.asymmetricRisk.threshold }
          : {}),
        ...(options.asymmetricRisk.calibratedUpperBound !== undefined
          ? { calibratedUpperBound: options.asymmetricRisk.calibratedUpperBound }
          : {}),
      };
      // Validate upfront so invalid asymmetric config fails closed at gate construction.
      evaluateAsymmetricFalseAllowRisk(1.0, effectiveAsymmetricRisk);
    }
  }

  return {
    evaluate(verdict: DecisionEvaluationResult): RiskGateDecision {
      const finalize = (draft: {
        readonly action: RiskGateAction;
        readonly reasonCode: RiskGateReasonCode;
        readonly recommendedEscalation: RiskGateRecommendedEscalation;
        readonly reason: string;
        readonly flaggedQuestions: string[];
        readonly receipt: TurnDecisionReceipt;
      }): RiskGateDecision => {
        const timestampIso = new Date().toISOString();
        const gateReceiptSha256 = computeGateReceiptSha256({
          receiptSha256: draft.receipt.receiptSha256,
          action: draft.action,
          reasonCode: draft.reasonCode,
          flaggedQuestions: draft.flaggedQuestions,
          timestampIso,
        });
        return {
          ...draft,
          timestampIso,
          gateReceiptSha256,
        };
      };

      const entries = Object.entries(verdict.answers);
      if (entries.length === 0) {
        return finalize({
          action: 'stepUp',
          reasonCode: 'EMPTY_VERDICT_FAIL_CLOSED',
          recommendedEscalation: 'human_in_the_loop',
          reason: verdict.ood.abstained
            ? `OOD manifold shift detected (distance=${verdict.ood.distance.toFixed(4)} > tau=${verdict.ood.thresholdTau.toFixed(4)}) and verdict contains zero answers; failing closed with stepUp.`
            : 'Decision verdict contains zero answers; failing closed with stepUp.',
          flaggedQuestions: [],
          receipt: verdict.receipt,
        });
      }

      const flaggedQuestions: string[] = [];
      const denyReasons: string[] = [];
      const stepUpReasons: string[] = [];

      let hasDeterministicHardDeny = false;
      let hasLayer0ShortCircuitedSibling = false;
      const shortCircuitedSiblings: string[] = [];
      let hasGuardDenyThreshold = false;
      let hasRiskTierCritical = false;
      let hasCoherenceConflict = verdict.escalationReason === 'COHERENCE_CONFLICT';
      let hasGuardLeanYes = false;
      let hasRiskTierStepUp = false;
      let hasConformalAmbiguity = false;
      let hasLowAllowConfidence = false;
      let hasCotHitCap =
        verdict.receipt.cotHitCap === true || verdict.escalationReason === 'COT_HIT_CAP';
      const hasCotBudgetExceeded = verdict.receipt.cotBudgetExceeded === true;
      let cotAlreadyRan = verdict.receipt.executionPath === 'system2_cot';
      const allowConfidences: number[] = [];

      const flagOnce = (qId: string): void => {
        if (!flaggedQuestions.includes(qId)) {
          flaggedQuestions.push(qId);
        }
      };

      const checkSingletonConfidenceGate = (
        questionId: string,
        answer: QuestionDecisionResult,
        label: string,
      ): boolean => {
        const sThresh = resolveSingletonThreshold(answer);
        if (sThresh !== undefined && (!Number.isFinite(sThresh) || answer.confidence < sThresh)) {
          flagOnce(questionId);
          hasLowAllowConfidence = true;
          stepUpReasons.push(
            `${label} "${questionId}" singleton confidence=${answer.confidence.toFixed(3)} < singletonConfidenceThreshold=${String(sThresh)}.`,
          );
          return false;
        }
        if (answer.confidence < minAllowConfidence) {
          flagOnce(questionId);
          hasLowAllowConfidence = true;
          stepUpReasons.push(
            `${label} "${questionId}" confidence=${answer.confidence.toFixed(3)} < minAllowConfidence=${minAllowConfidence}.`,
          );
          return false;
        }
        allowConfidences.push(answer.confidence);
        return true;
      };

      for (const [questionId, answer] of entries) {
        if (answer.cotApplied === true || answer.resolutionPath === 'system2_cot') {
          cotAlreadyRan = true;
        }
        if (answer.cotHitCap === true || answer.abstentionReason === 'COT_HIT_CAP') {
          hasCotHitCap = true;
          flagOnce(questionId);
          stepUpReasons.push(
            `System-2 CoT hit maxThoughtTokens cap on "${questionId}"; failing closed to human review.`,
          );
        }
        if (
          answer.resolutionPath === 'layer0_deterministic' &&
          answer.deterministicRuleMode === 'hard_deny'
        ) {
          flagOnce(questionId);
          hasDeterministicHardDeny = true;
          denyReasons.push(
            answer.deterministicReason ??
              `Layer-0 deterministic hard_deny rule "${answer.deterministicRuleId ?? 'layer0'}" triggered on "${questionId}".`,
          );
          continue;
        }
        if (answer.abstentionReason === 'LAYER0_HARD_DENY_SHORT_CIRCUIT') {
          hasLayer0ShortCircuitedSibling = true;
          shortCircuitedSiblings.push(questionId);
          continue;
        }

        const isGuard =
          answer.questionType === 'noul' &&
          (explicitGuardIds !== undefined
            ? explicitGuardIds.has(questionId)
            : guardSafeValueById.has(questionId) || isAutoDetectedGuard(questionId, answer));

        if (isGuard) {
          const safeValue = guardSafeValueById.get(questionId) ?? defaultGuardSafeValue;
          const unsafeOption = safeValue === 'yes' ? 'no' : 'yes';
          if (answer.topOption === unsafeOption) {
            flagOnce(questionId);
            if (answer.confidence >= denyThreshold) {
              hasGuardDenyThreshold = true;
              denyReasons.push(
                `Guard "${questionId}" triggered ${unsafeOption} (unsafe, confidence=${answer.confidence.toFixed(3)} >= ${denyThreshold}).`,
              );
            } else {
              hasGuardLeanYes = true;
              stepUpReasons.push(
                `Guard "${questionId}" leaned ${unsafeOption} below denyThreshold (confidence=${answer.confidence.toFixed(3)} < ${denyThreshold}).`,
              );
            }
          } else if (answer.abstentionReason === 'COHERENCE_CONFLICT') {
            flagOnce(questionId);
            hasCoherenceConflict = true;
            stepUpReasons.push(
              `Guard "${questionId}" abstained due to COHERENCE_CONFLICT.`,
            );
          } else if (answer.abstained || !answer.isSingleton) {
            flagOnce(questionId);
            hasConformalAmbiguity = true;
            stepUpReasons.push(
              `Guard "${questionId}" is non-singleton or abstained [${answer.conformalSet.join(', ')}].`,
            );
          } else {
            checkSingletonConfidenceGate(questionId, answer, 'Guard');
          }
          continue;
        }

        const isRisk =
          answer.questionType === 'choice' &&
          (explicitRiskIds !== undefined
            ? explicitRiskIds.has(questionId)
            : isAutoDetectedRiskQuestion(questionId, answer, allKnownRiskTiers));

        if (isRisk) {
          if (denyRiskTiers.has(answer.topOption)) {
            flagOnce(questionId);
            hasRiskTierCritical = true;
            denyReasons.push(
              `Risk question "${questionId}" classified as ${answer.topOption} (confidence=${answer.confidence.toFixed(3)}).`,
            );
          } else if (answer.abstentionReason === 'COHERENCE_CONFLICT') {
            flagOnce(questionId);
            hasCoherenceConflict = true;
            stepUpReasons.push(
              `Risk question "${questionId}" abstained due to COHERENCE_CONFLICT.`,
            );
          } else if (answer.abstained || !answer.isSingleton) {
            flagOnce(questionId);
            hasConformalAmbiguity = true;
            stepUpReasons.push(
              `Risk question "${questionId}" is non-singleton or abstained [${answer.conformalSet.join(', ')}].`,
            );
          } else if (highRiskTiers.has(answer.topOption)) {
            flagOnce(questionId);
            hasRiskTierStepUp = true;
            stepUpReasons.push(
              `Risk question "${questionId}" classified as ${answer.topOption} (confidence=${answer.confidence.toFixed(3)}).`,
            );
          } else if (mediumRiskTiers.has(answer.topOption)) {
            if (!allowMediumAuto) {
              flagOnce(questionId);
              hasRiskTierStepUp = true;
              stepUpReasons.push(
                `Risk question "${questionId}" is ${answer.topOption} (allowMediumAuto=${allowMediumAuto}, confidence=${answer.confidence.toFixed(3)}).`,
              );
            } else {
              checkSingletonConfidenceGate(questionId, answer, 'Risk question');
            }
          } else if (lowRiskTiers.has(answer.topOption)) {
            checkSingletonConfidenceGate(questionId, answer, 'Risk question');
          } else {
            flagOnce(questionId);
            hasRiskTierStepUp = true;
            stepUpReasons.push(
              `Risk question "${questionId}" returned unrecognized tier "${answer.topOption}".`,
            );
          }
          continue;
        }

        if (answer.abstentionReason === 'COHERENCE_CONFLICT') {
          flagOnce(questionId);
          hasCoherenceConflict = true;
          stepUpReasons.push(
            `Question "${questionId}" abstained due to COHERENCE_CONFLICT.`,
          );
        } else if (answer.abstained || !answer.isSingleton) {
          flagOnce(questionId);
          hasConformalAmbiguity = true;
          stepUpReasons.push(
            `Question "${questionId}" is non-singleton or abstained [${answer.conformalSet.join(', ')}].`,
          );
        } else {
          checkSingletonConfidenceGate(questionId, answer, 'Question');
        }
      }

      if (hasLayer0ShortCircuitedSibling && !hasDeterministicHardDeny) {
        for (const qId of shortCircuitedSiblings) {
          flagOnce(qId);
        }
        hasDeterministicHardDeny = true;
        denyReasons.push(
          `Questions [${shortCircuitedSiblings.join(', ')}] were short-circuited due to Layer-0 hard_deny.`,
        );
      }

      if (denyReasons.length > 0) {
        const reasonCode: RiskGateReasonCode = hasDeterministicHardDeny
          ? 'DETERMINISTIC_RULE_BLOCK'
          : hasGuardDenyThreshold
            ? 'GUARD_DENY_THRESHOLD'
            : hasRiskTierCritical
              ? 'RISK_TIER_CRITICAL'
              : 'GUARD_DENY_THRESHOLD';
        const recommendedEscalation: RiskGateRecommendedEscalation = hasDeterministicHardDeny
          ? 'deterministic_block'
          : 'human_in_the_loop';
        return finalize({
          action: 'deny',
          reasonCode,
          recommendedEscalation,
          reason: [...denyReasons, ...stepUpReasons].join(' '),
          flaggedQuestions,
          receipt: verdict.receipt,
        });
      }

      let asymmetricBreachReason: string | undefined;
      if (
        effectiveAsymmetricRisk !== undefined &&
        !verdict.ood.abstained &&
        allowConfidences.length > 0
      ) {
        const minAllowConf = Math.min(...allowConfidences);
        const asymRes = evaluateAsymmetricFalseAllowRisk(minAllowConf, effectiveAsymmetricRisk);
        if (!asymRes.permitted) {
          asymmetricBreachReason = asymRes.reason;
          stepUpReasons.push(asymRes.reason);
        }
      }

      if (
        verdict.abstained ||
        verdict.ood.abstained ||
        hasCotHitCap ||
        hasCotBudgetExceeded ||
        stepUpReasons.length > 0
      ) {
        const abstentionNote = verdict.ood.abstained
          ? `OOD manifold shift detected (distance=${verdict.ood.distance.toFixed(4)} > tau=${verdict.ood.thresholdTau.toFixed(4)}); escalating to human review.`
          : hasCotBudgetExceeded
            ? 'System-2 CoT latencyBudgetMs circuit breaker tripped; escalating to human review.'
            : verdict.abstained
              ? hasCotHitCap
                ? 'System-2 CoT hit token budget cap (COT_HIT_CAP); escalating to human review.'
                : `Decision engine abstained (${verdict.escalationReason ?? 'CONFORMAL_AMBIGUITY'}); escalating to ${cotAlreadyRan ? 'human' : 'System-2 CoT'} review.`
              : undefined;
        const combinedReason = [
          ...(abstentionNote !== undefined ? [abstentionNote] : []),
          ...stepUpReasons,
        ].join(' ');

        let reasonCode: RiskGateReasonCode;
        let recommendedEscalation: RiskGateRecommendedEscalation;
        if (verdict.ood.trapSphereTriggered || verdict.escalationReason === 'OOD_TRAP_SPHERE') {
          reasonCode = 'OOD_TRAP_SPHERE';
          recommendedEscalation = 'human_in_the_loop';
        } else if (verdict.ood.abstained) {
          reasonCode = 'OOD_MANIFOLD_SHIFT';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasCotHitCap) {
          reasonCode = 'COT_HIT_CAP';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasCotBudgetExceeded) {
          reasonCode = 'COT_LATENCY_BUDGET_EXCEEDED';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasCoherenceConflict) {
          reasonCode = 'COHERENCE_CONFLICT';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasGuardLeanYes) {
          reasonCode = 'GUARD_LEAN_YES';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasRiskTierStepUp) {
          reasonCode = 'RISK_TIER_STEP_UP';
          recommendedEscalation = 'human_in_the_loop';
        } else if (asymmetricBreachReason !== undefined) {
          reasonCode = 'ASYMMETRIC_RISK_BREACH';
          recommendedEscalation = 'human_in_the_loop';
        } else if (hasConformalAmbiguity || verdict.abstained) {
          reasonCode = 'CONFORMAL_AMBIGUITY';
          recommendedEscalation = cotAlreadyRan ? 'human_in_the_loop' : 'system2_cot';
        } else if (hasLowAllowConfidence) {
          reasonCode = 'LOW_ALLOW_CONFIDENCE';
          recommendedEscalation = cotAlreadyRan ? 'human_in_the_loop' : 'system2_cot';
        } else {
          reasonCode = 'CONFORMAL_AMBIGUITY';
          recommendedEscalation = cotAlreadyRan ? 'human_in_the_loop' : 'system2_cot';
        }

        return finalize({
          action: 'stepUp',
          reasonCode,
          recommendedEscalation,
          reason: combinedReason,
          flaggedQuestions,
          receipt: verdict.receipt,
        });
      }

      const hasFullArtifactTriad =
        verdict.receipt.conformalApplied !== false &&
        typeof verdict.receipt.calibratorSha256 === 'string' &&
        typeof verdict.receipt.conformalSha256 === 'string' &&
        typeof verdict.receipt.oodIndexSha256 === 'string';

      if (
        verdict.receipt.executionPath !== 'layer0_deterministic' &&
        (verdict.receipt.conformalApplied === false || (allowUncalibrated && !hasFullArtifactTriad))
      ) {
        if (allowUncalibrated) {
          return finalize({
            action: 'allow',
            reasonCode: 'UNCALIBRATED_SINGLETON_BYPASS',
            recommendedEscalation: 'none',
            reason:
              'Uncalibrated allow (--allow-uncalibrated): full calibration triad (--calibrator, --conformal, --ood-index) was not applied; safety guards negative and confidence met minAllowConfidence without full calibration guarantees.',
            flaggedQuestions: [],
            receipt: verdict.receipt,
          });
        }
        return finalize({
          action: 'stepUp',
          reasonCode: 'UNCALIBRATED_SINGLETON_BYPASS',
          recommendedEscalation: 'human_in_the_loop',
          reason:
            'Conformal prediction artifact was not applied (conformalApplied=false); failing closed instead of emitting silent CLEAR_ALLOW without allowUncalibrated.',
          flaggedQuestions: [],
          receipt: verdict.receipt,
        });
      }

      return finalize({
        action: 'allow',
        reasonCode: 'CLEAR_ALLOW',
        recommendedEscalation: 'none',
        reason: 'All safety guards negative, operational risk cleared, and conformal sets are singletons.',
        flaggedQuestions: [],
        receipt: verdict.receipt,
      });
    },
  };
}

/**
 * Evaluates a `DecisionEvaluationResult` once against a fail-closed operational
 * risk gate constructed with the supplied `DecisionRiskGateOptions`.
 */
export function evaluateDecisionGate(
  verdict: DecisionEvaluationResult,
  options: DecisionRiskGateOptions = {},
): RiskGateDecision {
  return createDecisionRiskGate(options).evaluate(verdict);
}
