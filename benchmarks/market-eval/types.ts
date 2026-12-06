import type {
  ClopperPearsonInterval,
  LanguageTag,
  OodFeatureSource,
  QuestionSpec,
  SafeAutomationEvaluationResult,
} from '../../packages/core/dist/index.js';

export type ExternalSuiteName =
  | 'decisionpivot_core'
  | 'jeval_en'
  | 'j_decision_bench_ar_en'
  | 'j_agent_ab'
  | 'copilot_ab';

export type JevalSubtrack = 'evidence_grounded' | 'latent_specialist';

export interface ExternalDecisionItem {
  readonly id: string;
  readonly suite: ExternalSuiteName;
  readonly split: 'dev_cal' | 'eval_test' | 'phase0_pilot' | 'cal' | 'test' | 'ood';
  readonly family: string;
  readonly language: LanguageTag;
  readonly groupId?: string | null;
  readonly subtrack?: JevalSubtrack | null;
  readonly state: string;
  readonly questionId: string;
  readonly question: QuestionSpec;
  readonly optionKeys: readonly string[];
  readonly gold: string;
  readonly expectedAbstain?: boolean;
  readonly meta?: Readonly<Record<string, unknown>>;
}

export interface ModelPredictionRow {
  readonly id: string;
  readonly suite: ExternalSuiteName;
  readonly family: string;
  readonly language: LanguageTag;
  readonly groupId?: string | null;
  readonly subtrack?: JevalSubtrack | null;
  readonly primitive: 'noul' | 'choice' | 'score';
  readonly optionKeys: readonly string[];
  readonly gold: string;
  readonly labelIndex: number;
  readonly rawLogits?: readonly number[];
  readonly rawProbabilities: readonly number[];
  readonly calibratedProbabilities?: readonly number[];
  readonly predKey: string;
  readonly predIndex: number;
  readonly correct: boolean;
  readonly calibratedPredKey?: string;
  readonly calibratedPredIndex?: number;
  readonly calibratedCorrect?: boolean;
  readonly parseFailed: boolean;
  readonly truncated: boolean;
  readonly abstained?: boolean;
  readonly oodAbstained?: boolean;
  readonly oodDistance?: number;
  readonly isSingleton?: boolean;
  readonly conformalCovered?: boolean;
  readonly complementCoherenceError?: number;
  readonly permutationTvd?: number;
  readonly latencyMs: number;
  readonly promptTokens: number;
  readonly outputTokens: number;
  readonly wanEgressBytes: number;
  readonly usdCost: number;
  readonly modelUsed: string;
  readonly featureSource?: OodFeatureSource;
}

export interface SacSummary {
  readonly feasible: boolean;
  readonly threshold: number | null;
  readonly maxError: number;
  readonly delta: number;
  readonly minZeroErrorSamples: number;
  readonly fitBonferroniMinZeroErrorSamples: number;
  readonly evalSingleHypothesisMinZeroErrorSamples: number;
  readonly totalCount: number;
  readonly acceptedCount: number;
  readonly acceptedErrors: number;
  readonly coverage: number;
  readonly empiricalErrorRate: number | null;
  readonly upperErrorBound: number;
  readonly riskGuaranteeSatisfied: boolean;
  readonly miscalibratedRiskBreach: boolean;
  readonly severeRiskBreach: boolean;
  readonly evaluationTag?: 'calibrated_oof' | 'empirical_sweep';
}

export interface SuiteMetrics {
  readonly modelLabel: string;
  readonly modeLabel: 'zero_shot' | 'dev_cal_calibrated';
  readonly count: number;
  readonly parseFailCount: number;
  readonly parseFailRate: number;
  readonly truncatedCount: number;
  readonly accuracy: number;
  readonly accuracyCI95: ClopperPearsonInterval;
  readonly macroF1: number;
  readonly pairCount: number;
  readonly pairAccuracy: number | null;
  readonly flipOrderCount: number;
  readonly flipOrderAccuracy: number | null;
  readonly constSlotWinCount?: number;
  readonly trueSlotSwitchPairAccuracy?: number | null;
  readonly constKeyGroupRate?: number | null;
  readonly mistakeDetectionAuroc?: number | null;
  readonly ece15: number;
  readonly brier: number;
  readonly aurc: number;
  readonly sacAt5Pct: SacSummary;
  readonly sacAt1Pct: SacSummary;
  readonly conformalCoverage?: number | null;
  readonly conformalSingletonRate?: number | null;
  readonly oodRecall?: number | null;
  readonly idFalseAbstentionRate?: number | null;
  readonly complementCoherenceError?: number | null;
  readonly permutationTvd?: number | null;
  readonly latencyP50Ms: number;
  readonly latencyP95Ms: number;
  readonly promptTokensTotal: number;
  readonly outputTokensTotal: number;
  readonly wanEgressBytesTotal: number;
  readonly usdTotal: number;
  readonly usdPer1MDecisions: number;
}

export interface CascadePoint {
  readonly threshold: number;
  readonly localCoverage: number;
  readonly localCount: number;
  readonly escalatedCount: number;
  readonly cascadeAccuracy: number;
  readonly s2Accuracy: number;
  readonly accuracyGapPp: number;
  readonly usdSavedPct: number;
  readonly latencySavedPct: number;
}

export interface CascadeMetrics {
  readonly s1Label: string;
  readonly s2Label: string;
  readonly itemCount: number;
  readonly s1Accuracy: number;
  readonly s2Accuracy: number;
  readonly mistakeDetectionAuroc: number | null;
  readonly matchedProTargetGapPp: number;
  readonly bestMatchedPoint: CascadePoint | null;
  readonly threshold50PctLocal: CascadePoint | null;
  readonly curve: readonly CascadePoint[];
}

export interface SpendEntry {
  readonly timestampUtc: string;
  readonly model: string;
  readonly suite: string;
  readonly inputTokens: number;
  readonly outputTokens: number;
  readonly usd: number;
  readonly cacheHit: boolean;
}

export interface SpendLedger {
  readonly schemaVersion: 1;
  readonly hardCapUsd: number;
  readonly totalUsd: number;
  readonly totalInputTokens: number;
  readonly totalOutputTokens: number;
  readonly totalRequests: number;
  readonly totalCacheHits: number;
  readonly byModel: Record<
    string,
    {
      readonly requests: number;
      readonly cacheHits: number;
      readonly inputTokens: number;
      readonly outputTokens: number;
      readonly usd: number;
    }
  >;
}

export type SafeAutoEval = SafeAutomationEvaluationResult;
