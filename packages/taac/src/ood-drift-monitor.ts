import {
  computeRecencyWeights,
  type DecisionEvaluationResult,
  type OodEvaluationSummary,
} from '@j-tech-sa/decision';
import type { ShadowOverrideEntry } from './shadow-logger.ts';

export type OodDriftStatus = 'ok' | 'warn' | 'critical';

export interface OodDriftMonitorOptions {
  readonly windowSize?: number;
  readonly minSamplesForAlert?: number;
  readonly warnAbstentionRate?: number;
  readonly criticalAbstentionRate?: number;
  readonly warnP95DistanceRatio?: number;
  readonly criticalP95DistanceRatio?: number;
}

export interface OodDriftSnapshot {
  readonly sampleCount: number;
  readonly windowSize: number;
  readonly abstentionRate: number;
  readonly p95DistanceRatio: number;
  readonly status: OodDriftStatus;
}

export interface OodDriftMonitor {
  record(oodOrVerdict: OodEvaluationSummary | DecisionEvaluationResult): OodDriftSnapshot;
  snapshot(): OodDriftSnapshot;
  reset(): void;
}

interface DriftSample {
  readonly abstained: boolean;
  readonly distanceRatio: number;
}

function isVerdict(input: OodEvaluationSummary | DecisionEvaluationResult): input is DecisionEvaluationResult {
  return 'ood' in input && typeof (input as DecisionEvaluationResult).ood === 'object';
}

function validateRate(value: number, name: string): number {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new Error(`${name} must be a finite number in [0, 1] (got ${value}).`);
  }
  return value;
}

function validatePositive(value: number, name: string): number {
  if (!Number.isFinite(value) || value <= 0) {
    throw new Error(`${name} must be a finite positive number (got ${value}).`);
  }
  return value;
}

/**
 * Standalone circular-buffer OOD drift monitor consuming `verdict.ood` (or `OodEvaluationSummary`)
 * with zero extra model compute, keeping `@j-tech-sa/decision` Core 100% stateless.
 */
export function createOodDriftMonitor(options: OodDriftMonitorOptions = {}): OodDriftMonitor {
  const windowSize = options.windowSize ?? 100;
  if (!Number.isInteger(windowSize) || windowSize < 1) {
    throw new Error(`windowSize must be an integer >= 1 (got ${windowSize}).`);
  }
  const minSamplesForAlert = options.minSamplesForAlert ?? Math.min(20, windowSize);
  if (!Number.isInteger(minSamplesForAlert) || minSamplesForAlert < 1) {
    throw new Error(`minSamplesForAlert must be an integer >= 1 (got ${minSamplesForAlert}).`);
  }

  const warnAbstentionRate = validateRate(options.warnAbstentionRate ?? 0.15, 'warnAbstentionRate');
  const criticalAbstentionRate = validateRate(
    options.criticalAbstentionRate ?? 0.30,
    'criticalAbstentionRate',
  );
  if (criticalAbstentionRate < warnAbstentionRate) {
    throw new Error('criticalAbstentionRate must be >= warnAbstentionRate.');
  }

  const warnP95DistanceRatio = validatePositive(
    options.warnP95DistanceRatio ?? 1.05,
    'warnP95DistanceRatio',
  );
  const criticalP95DistanceRatio = validatePositive(
    options.criticalP95DistanceRatio ?? 1.15,
    'criticalP95DistanceRatio',
  );
  if (criticalP95DistanceRatio < warnP95DistanceRatio) {
    throw new Error('criticalP95DistanceRatio must be >= warnP95DistanceRatio.');
  }

  const buffer = new Array<DriftSample | undefined>(windowSize);
  let writeCursor = 0;
  let filledCount = 0;

  const computeSnapshot = (): OodDriftSnapshot => {
    if (filledCount === 0) {
      return {
        sampleCount: 0,
        windowSize,
        abstentionRate: 0,
        p95DistanceRatio: 0,
        status: 'ok',
      };
    }

    let abstainedCount = 0;
    const ratios: number[] = [];
    for (let i = 0; i < filledCount; i += 1) {
      const sample = buffer[i]!;
      if (sample.abstained) {
        abstainedCount += 1;
      }
      ratios.push(sample.distanceRatio);
    }

    ratios.sort((a, b) => a - b);
    const p95Idx = Math.min(ratios.length - 1, Math.ceil(0.95 * ratios.length) - 1);
    const p95DistanceRatio = ratios[p95Idx] ?? 0;
    const abstentionRate = abstainedCount / filledCount;

    let status: OodDriftStatus = 'ok';
    if (filledCount >= minSamplesForAlert) {
      if (abstentionRate >= criticalAbstentionRate || p95DistanceRatio >= criticalP95DistanceRatio) {
        status = 'critical';
      } else if (abstentionRate >= warnAbstentionRate || p95DistanceRatio >= warnP95DistanceRatio) {
        status = 'warn';
      }
    }

    return {
      sampleCount: filledCount,
      windowSize,
      abstentionRate,
      p95DistanceRatio,
      status,
    };
  };

  return {
    record(oodOrVerdict: OodEvaluationSummary | DecisionEvaluationResult): OodDriftSnapshot {
      const ood = isVerdict(oodOrVerdict) ? oodOrVerdict.ood : oodOrVerdict;
      if (!ood.checked) {
        return computeSnapshot();
      }
      const distanceRatio =
        Number.isFinite(ood.thresholdTau) && ood.thresholdTau > 0
          ? Math.max(0, ood.distance / ood.thresholdTau)
          : 0;
      buffer[writeCursor] = {
        abstained: ood.abstained,
        distanceRatio,
      };
      writeCursor = (writeCursor + 1) % windowSize;
      if (filledCount < windowSize) {
        filledCount += 1;
      }
      return computeSnapshot();
    },

    snapshot(): OodDriftSnapshot {
      return computeSnapshot();
    },

    reset(): void {
      buffer.fill(undefined);
      writeCursor = 0;
      filledCount = 0;
    },
  };
}

export interface OverrideRecencySummary {
  readonly totalEntries: number;
  readonly retainedHumanEntries: number;
  readonly filteredAutoEscalations: number;
  readonly effectiveSampleSize: number;
  readonly halfLifeDays: number;
  readonly referenceTimestampIso: string;
}

/**
 * Summarizes time-weighted effective sample size `N_eff` over `ShadowOverrideEntry` logs
 * before running `j-decision calibrate --from-overrides --half-life-days ...`.
 */
export function summarizeOverrideRecency(
  entries: readonly ShadowOverrideEntry[],
  halfLifeDays: number,
  referenceTimestampIso: string,
): OverrideRecencySummary {
  const retained = entries.filter((e) => e.eventKind !== 'auto_escalation');
  const filteredAutoEscalations = entries.length - retained.length;
  if (retained.length === 0) {
    return {
      totalEntries: entries.length,
      retainedHumanEntries: 0,
      filteredAutoEscalations,
      effectiveSampleSize: 0,
      halfLifeDays,
      referenceTimestampIso,
    };
  }
  const recency = computeRecencyWeights(
    retained.map((e) => e.timestampIso),
    halfLifeDays,
    referenceTimestampIso,
  );
  return {
    totalEntries: entries.length,
    retainedHumanEntries: retained.length,
    filteredAutoEscalations,
    effectiveSampleSize: recency.effectiveSampleSize,
    halfLifeDays,
    referenceTimestampIso,
  };
}
