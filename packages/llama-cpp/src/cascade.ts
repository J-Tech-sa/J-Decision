// SPDX-License-Identifier: Apache-2.0
import { performance } from 'node:perf_hooks';
import {
  type DecisionEngine,
  type DecisionEvaluationResult,
  type DecisionRequest,
  type EvaluateOptions,
} from '@j-tech-sa/decision';
import {
  type SystemOneClient,
  type SystemOneEvaluateInput,
  type SystemOneRequestOptions,
} from './systemone-client.ts';

export const DEFAULT_LOCAL_VRAM_CEILING_MIB = 23_983;

export type CascadeTierId = 'tier1' | 'tier2';

export interface CascadeRiskGateDecision {
  readonly action: 'allow' | 'stepUp' | 'deny' | string;
  readonly reasonCode: string;
  readonly recommendedEscalation?: string;
  readonly reason: string;
  readonly flaggedQuestions: readonly string[];
  readonly [key: string]: unknown;
}

export interface CascadeRiskGateEvaluator {
  evaluate(verdict: DecisionEvaluationResult): CascadeRiskGateDecision;
}

export type CascadeEvaluateReturn =
  | DecisionEvaluationResult
  | {
      readonly verdict: DecisionEvaluationResult;
      readonly gate?: CascadeRiskGateDecision;
    };

export interface CascadeTierConfig {
  /** Optional display/model identifier (e.g., 'J-Decision-4B-Q4_0', 'gemma-4-12b-it', 'IFM/Jais-3-32B'). */
  readonly modelId?: string;
  /** Live `/v1/systemone` client from `createSystemOneClient()`. */
  readonly client?: SystemOneClient;
  /** In-process `DecisionEngine` from `createDecisionEngine()`. */
  readonly engine?: DecisionEngine;
  /** Custom async tier evaluator returning a verdict (and optional RiskGate decision). */
  readonly evaluate?: (
    request: DecisionRequest | SystemOneEvaluateInput,
    options?: SystemOneRequestOptions & EvaluateOptions,
  ) => Promise<CascadeEvaluateReturn>;
  /** Optional RiskGate applied when the tier returns a raw `DecisionEvaluationResult` without a `gate`. */
  readonly riskGate?: CascadeRiskGateEvaluator;
  /** Set `true` when this tier runs on a separate remote host or pooled RPC cluster rather than local VRAM. */
  readonly isRemote?: boolean;
  /** Estimated GPU VRAM usage in MiB used by `hardwareCeilingGuard` when `isRemote !== true`. */
  readonly estimatedVramMib?: number;
}

export interface CascadeHardwareCeilingGuardOptions {
  /** Enable/disable fail-closed combined local VRAM ceiling validation (default: `true`). */
  readonly enabled?: boolean;
  /** Maximum local GPU VRAM budget in MiB (defaults to `23983` for single 24 GB GPU hosts). */
  readonly maxLocalVramMib?: number;
  /** Override Tier 1 estimated VRAM in MiB. */
  readonly tier1EstimatedVramMib?: number;
  /** Override Tier 2 estimated VRAM in MiB. */
  readonly tier2EstimatedVramMib?: number;
}

export interface CascadeEscalationPolicyContext {
  readonly request: DecisionRequest | SystemOneEvaluateInput;
  readonly verdict: DecisionEvaluationResult;
  readonly gate?: CascadeRiskGateDecision;
}

export type CascadeEscalationDecision =
  | boolean
  | {
      readonly escalate: boolean;
      readonly reason?: string;
    };

export interface TieredDecisionCascadeOptions {
  readonly tier1: CascadeTierConfig;
  readonly tier2: CascadeTierConfig;
  /** Default RiskGate applied if a tier returns a verdict without a server-computed `gate`. */
  readonly riskGate?: CascadeRiskGateEvaluator;
  /** Optional local GPU VRAM ceiling guard (fail-closed when `!tier2.isRemote` and `tier1 + tier2 > maxLocalVramMib`). */
  readonly hardwareCeilingGuard?: CascadeHardwareCeilingGuardOptions | false;
  /** Shorthand for `hardwareCeilingGuard.maxLocalVramMib`. */
  readonly maxLocalVramMib?: number;
  /** Optional custom escalation predicate overriding default `verdict.abstained || gate?.action === 'stepUp'`. */
  readonly shouldEscalate?: (
    context: CascadeEscalationPolicyContext,
  ) => CascadeEscalationDecision | Promise<CascadeEscalationDecision>;
}

export interface TieredDecisionCascadeResult {
  readonly tierUsed: CascadeTierId;
  readonly escalated: boolean;
  readonly escalationReason: string | null;
  readonly verdict: DecisionEvaluationResult;
  readonly gate?: CascadeRiskGateDecision;
  readonly tier1Verdict: DecisionEvaluationResult;
  readonly tier1Gate?: CascadeRiskGateDecision;
  readonly tier2Verdict?: DecisionEvaluationResult;
  readonly tier2Gate?: CascadeRiskGateDecision;
  readonly tier1LatencyMs: number;
  readonly tier2LatencyMs?: number;
  readonly totalLatencyMs: number;
  readonly tier1ModelId?: string;
  readonly tier2ModelId?: string;
}

export interface TieredDecisionCascade {
  readonly maxLocalVramMib: number;
  readonly tier2IsRemote: boolean;
  evaluate(
    request: DecisionRequest | SystemOneEvaluateInput,
    options?: SystemOneRequestOptions & EvaluateOptions,
  ): Promise<TieredDecisionCascadeResult>;
  close(): Promise<void>;
}

/**
 * Error thrown fail-closed when a local multi-tier cascade configuration exceeds
 * the host's GPU VRAM ceiling (e.g., local `4B + 32B` on a single 24 GB GPU).
 */
export class CascadeHardwareCeilingError extends Error {
  readonly code = 'ERR_HARDWARE_VRAM_CEILING_EXCEEDED' as const;
  readonly tier1EstimatedVramMib?: number;
  readonly tier2EstimatedVramMib?: number;
  readonly maxLocalVramMib: number;

  constructor(
    message: string,
    details: {
      readonly tier1EstimatedVramMib?: number;
      readonly tier2EstimatedVramMib?: number;
      readonly maxLocalVramMib: number;
    },
  ) {
    super(message);
    this.name = 'CascadeHardwareCeilingError';
    if (details.tier1EstimatedVramMib !== undefined) {
      this.tier1EstimatedVramMib = details.tier1EstimatedVramMib;
    }
    if (details.tier2EstimatedVramMib !== undefined) {
      this.tier2EstimatedVramMib = details.tier2EstimatedVramMib;
    }
    this.maxLocalVramMib = details.maxLocalVramMib;
  }
}

function validateVramMib(value: number, label: string): number {
  if (!Number.isFinite(value) || value < 0) {
    throw new CascadeHardwareCeilingError(`${label} must be a finite number >= 0 (got ${String(value)}).`, {
      maxLocalVramMib: DEFAULT_LOCAL_VRAM_CEILING_MIB,
    });
  }
  return value;
}

/**
 * Validates combined local VRAM budget for a Tier 1 + Tier 2 cascade, failing closed
 * whenever `!tier2IsRemote && (tier1EstimatedVramMib + tier2EstimatedVramMib) > maxLocalVramMib`.
 */
export function assertCascadeHardwareCeiling(params: {
  readonly tier1EstimatedVramMib?: number;
  readonly tier2EstimatedVramMib?: number;
  readonly tier2IsRemote: boolean;
  readonly maxLocalVramMib: number;
  readonly requireEstimatesIfLocal?: boolean;
}): void {
  if (!Number.isFinite(params.maxLocalVramMib) || params.maxLocalVramMib <= 0) {
    throw new CascadeHardwareCeilingError(
      `maxLocalVramMib must be a finite positive number (got ${String(params.maxLocalVramMib)}).`,
      { maxLocalVramMib: params.maxLocalVramMib },
    );
  }
  const t1 =
    params.tier1EstimatedVramMib !== undefined
      ? validateVramMib(params.tier1EstimatedVramMib, 'tier1EstimatedVramMib')
      : undefined;
  const t2 =
    params.tier2EstimatedVramMib !== undefined
      ? validateVramMib(params.tier2EstimatedVramMib, 'tier2EstimatedVramMib')
      : undefined;

  if (t1 !== undefined && t1 > params.maxLocalVramMib) {
    throw new CascadeHardwareCeilingError(
      `Tier 1 local VRAM footprint (${t1} MiB) exceeds maxLocalVramMib (${params.maxLocalVramMib} MiB).`,
      {
        tier1EstimatedVramMib: t1,
        ...(t2 !== undefined ? { tier2EstimatedVramMib: t2 } : {}),
        maxLocalVramMib: params.maxLocalVramMib,
      },
    );
  }

  if (params.tier2IsRemote) {
    return;
  }

  if (t2 !== undefined && t2 > params.maxLocalVramMib) {
    throw new CascadeHardwareCeilingError(
      `Tier 2 local VRAM footprint (${t2} MiB) exceeds maxLocalVramMib (${params.maxLocalVramMib} MiB); set tier2.isRemote: true for pooled/remote Tier 2 RPC.`,
      {
        ...(t1 !== undefined ? { tier1EstimatedVramMib: t1 } : {}),
        tier2EstimatedVramMib: t2,
        maxLocalVramMib: params.maxLocalVramMib,
      },
    );
  }

  if (t1 !== undefined && t2 !== undefined) {
    const combined = t1 + t2;
    if (combined > params.maxLocalVramMib) {
      throw new CascadeHardwareCeilingError(
        `Local Tier 1 + Tier 2 combined VRAM (${t1} + ${t2} = ${combined} MiB) exceeds maxLocalVramMib (${params.maxLocalVramMib} MiB); set tier2.isRemote: true for pooled/remote Tier 2 RPC.`,
        {
          tier1EstimatedVramMib: t1,
          tier2EstimatedVramMib: t2,
          maxLocalVramMib: params.maxLocalVramMib,
        },
      );
    }
    return;
  }

  if (params.requireEstimatesIfLocal) {
    throw new CascadeHardwareCeilingError(
      'hardwareCeilingGuard requires finite tier1EstimatedVramMib and tier2EstimatedVramMib when tier2.isRemote is false.',
      {
        ...(t1 !== undefined ? { tier1EstimatedVramMib: t1 } : {}),
        ...(t2 !== undefined ? { tier2EstimatedVramMib: t2 } : {}),
        maxLocalVramMib: params.maxLocalVramMib,
      },
    );
  }
}

function validateTierTarget(tier: CascadeTierConfig, label: string): void {
  const implCount =
    Number(tier.client !== undefined) +
    Number(tier.engine !== undefined) +
    Number(tier.evaluate !== undefined);
  if (implCount !== 1) {
    throw new Error(
      `${label} must specify exactly one of "client", "engine", or "evaluate" (found ${implCount}).`,
    );
  }
}

function toDecisionRequest(input: DecisionRequest | SystemOneEvaluateInput): DecisionRequest {
  if (typeof input.context !== 'string') {
    return input as DecisionRequest;
  }
  const shorthand = input as SystemOneEvaluateInput;
  return {
    context: {
      text: input.context,
      ...(shorthand.domain !== undefined ? { domain: shorthand.domain } : {}),
      ...(shorthand.language !== undefined ? { language: shorthand.language } : {}),
      ...(shorthand.metadata !== undefined ? { metadata: shorthand.metadata } : {}),
      ...(shorthand.embedding !== undefined ? { embedding: shorthand.embedding } : {}),
      ...(shorthand.featureSource !== undefined ? { featureSource: shorthand.featureSource } : {}),
    },
    questions: shorthand.questions,
    ...(shorthand.permutationSeed !== undefined ? { permutationSeed: shorthand.permutationSeed } : {}),
    ...(shorthand.evaluateComplement !== undefined
      ? { evaluateComplement: shorthand.evaluateComplement }
      : {}),
    ...(shorthand.conformalAlpha !== undefined ? { conformalAlpha: shorthand.conformalAlpha } : {}),
    ...(shorthand.highAssurance !== undefined ? { highAssurance: shorthand.highAssurance } : {}),
    ...(shorthand.cotPolicy !== undefined ? { cotPolicy: shorthand.cotPolicy } : {}),
    ...(shorthand.radixBase !== undefined ? { radixBase: shorthand.radixBase } : {}),
  };
}

function isVerdictEnvelope(
  value: CascadeEvaluateReturn,
): value is { readonly verdict: DecisionEvaluationResult; readonly gate?: CascadeRiskGateDecision } {
  return typeof value === 'object' && value !== null && 'verdict' in value;
}

function isLayer0HardDenyVerdict(
  verdict: DecisionEvaluationResult,
  gate: CascadeRiskGateDecision | undefined,
): boolean {
  if (gate?.action === 'deny') {
    return true;
  }
  if (verdict.escalationReason === 'LAYER0_HARD_DENY_SHORT_CIRCUIT') {
    return true;
  }
  for (const ans of Object.values(verdict.answers)) {
    if (
      ans.resolutionPath === 'layer0_deterministic' &&
      ans.deterministicRuleMode === 'hard_deny'
    ) {
      return true;
    }
  }
  return false;
}

async function executeTier(
  tier: CascadeTierConfig,
  defaultRiskGate: CascadeRiskGateEvaluator | undefined,
  request: DecisionRequest | SystemOneEvaluateInput,
  options?: SystemOneRequestOptions & EvaluateOptions,
): Promise<{
  readonly verdict: DecisionEvaluationResult;
  readonly gate?: CascadeRiskGateDecision;
  readonly latencyMs: number;
  readonly modelId?: string;
}> {
  const t0 = performance.now();
  let verdict: DecisionEvaluationResult;
  let gate: CascadeRiskGateDecision | undefined;
  let modelId = tier.modelId;

  if (tier.client !== undefined) {
    const reqOpts: SystemOneRequestOptions | undefined =
      options?.timeoutMs !== undefined || options?.signal !== undefined
        ? {
            ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}),
            ...(options.signal !== undefined ? { signal: options.signal } : {}),
          }
        : undefined;
    const resp = await tier.client.evaluate(request, reqOpts);
    verdict = resp.verdict;
    gate = resp.gate;
    modelId ??= resp.model;
  } else if (tier.engine !== undefined) {
    const evalOpts: EvaluateOptions | undefined =
      options?.signal !== undefined || options?.actorId !== undefined
        ? {
            ...(options.signal !== undefined ? { signal: options.signal } : {}),
            ...(options.actorId !== undefined ? { actorId: options.actorId } : {}),
          }
        : undefined;
    verdict = await tier.engine.evaluate(toDecisionRequest(request), evalOpts);
  } else {
    const raw = await tier.evaluate!(request, options);
    if (isVerdictEnvelope(raw)) {
      verdict = raw.verdict;
      gate = raw.gate;
    } else {
      verdict = raw;
    }
  }

  const effectiveGate = gate ?? (tier.riskGate ?? defaultRiskGate)?.evaluate(verdict);
  const latencyMs = Math.max(0, performance.now() - t0);
  const resolvedModelId = modelId ?? verdict.receipt?.modelId;

  return {
    verdict,
    ...(effectiveGate !== undefined ? { gate: effectiveGate } : {}),
    latencyMs,
    ...(resolvedModelId !== undefined ? { modelId: resolvedModelId } : {}),
  };
}

/**
 * Creates a calibrated `Tier 1 (4B)` -> `Tier 2 (12B local or 32B remote pooled RPC)`
 * decision cascade with fail-closed local VRAM ceiling enforcement (`hardwareCeilingGuard`).
 *
 * Escalates when `verdict.abstained || gate?.action === 'stepUp'` (never bypassing
 * Layer-0 `hard_deny` / `gate.action === 'deny'` blocks into Tier 2).
 */
export function createTieredDecisionCascade(
  options: TieredDecisionCascadeOptions,
): TieredDecisionCascade {
  validateTierTarget(options.tier1, 'tier1');
  validateTierTarget(options.tier2, 'tier2');

  const tier2IsRemote = options.tier2.isRemote === true;
  const guardCfg =
    options.hardwareCeilingGuard === false ? undefined : options.hardwareCeilingGuard;
  const guardEnabled =
    options.hardwareCeilingGuard !== false && (guardCfg?.enabled ?? true);
  const maxLocalVramMib =
    guardCfg?.maxLocalVramMib ?? options.maxLocalVramMib ?? DEFAULT_LOCAL_VRAM_CEILING_MIB;
  const tier1EstimatedVramMib =
    guardCfg?.tier1EstimatedVramMib ?? options.tier1.estimatedVramMib;
  const tier2EstimatedVramMib =
    guardCfg?.tier2EstimatedVramMib ?? options.tier2.estimatedVramMib;

  if (guardEnabled) {
    assertCascadeHardwareCeiling({
      ...(tier1EstimatedVramMib !== undefined ? { tier1EstimatedVramMib } : {}),
      ...(tier2EstimatedVramMib !== undefined ? { tier2EstimatedVramMib } : {}),
      tier2IsRemote,
      maxLocalVramMib,
      requireEstimatesIfLocal: guardCfg !== undefined,
    });
  }

  return {
    maxLocalVramMib,
    tier2IsRemote,
    async evaluate(
      request: DecisionRequest | SystemOneEvaluateInput,
      evalOptions?: SystemOneRequestOptions & EvaluateOptions,
    ): Promise<TieredDecisionCascadeResult> {
      const tStart = performance.now();
      const t1 = await executeTier(options.tier1, options.riskGate, request, evalOptions);

      let shouldEscalate = false;
      let escalationReason: string | null = null;

      if (options.shouldEscalate !== undefined) {
        const decision = await options.shouldEscalate({
          request,
          verdict: t1.verdict,
          ...(t1.gate !== undefined ? { gate: t1.gate } : {}),
        });
        if (typeof decision === 'boolean') {
          shouldEscalate = decision;
          escalationReason = decision
            ? (t1.verdict.escalationReason ?? t1.gate?.reasonCode ?? 'CUSTOM_ESCALATION_POLICY')
            : null;
        } else {
          shouldEscalate = decision.escalate;
          escalationReason = decision.escalate
            ? (decision.reason ??
              t1.verdict.escalationReason ??
              t1.gate?.reasonCode ??
              'CUSTOM_ESCALATION_POLICY')
            : null;
        }
      } else if (!isLayer0HardDenyVerdict(t1.verdict, t1.gate)) {
        if (t1.verdict.abstained || t1.gate?.action === 'stepUp') {
          shouldEscalate = true;
          escalationReason =
            t1.verdict.escalationReason ??
            t1.gate?.reasonCode ??
            (t1.verdict.abstained ? 'TIER1_ABSTAINED' : 'RISK_GATE_STEP_UP');
        }
      }

      if (!shouldEscalate) {
        return {
          tierUsed: 'tier1',
          escalated: false,
          escalationReason: null,
          verdict: t1.verdict,
          ...(t1.gate !== undefined ? { gate: t1.gate } : {}),
          tier1Verdict: t1.verdict,
          ...(t1.gate !== undefined ? { tier1Gate: t1.gate } : {}),
          tier1LatencyMs: t1.latencyMs,
          totalLatencyMs: Math.max(0, performance.now() - tStart),
          ...(t1.modelId !== undefined ? { tier1ModelId: t1.modelId } : {}),
          ...(options.tier2.modelId !== undefined ? { tier2ModelId: options.tier2.modelId } : {}),
        };
      }

      const t2 = await executeTier(options.tier2, options.riskGate, request, evalOptions);
      return {
        tierUsed: 'tier2',
        escalated: true,
        escalationReason,
        verdict: t2.verdict,
        ...(t2.gate !== undefined ? { gate: t2.gate } : {}),
        tier1Verdict: t1.verdict,
        ...(t1.gate !== undefined ? { tier1Gate: t1.gate } : {}),
        tier2Verdict: t2.verdict,
        ...(t2.gate !== undefined ? { tier2Gate: t2.gate } : {}),
        tier1LatencyMs: t1.latencyMs,
        tier2LatencyMs: t2.latencyMs,
        totalLatencyMs: Math.max(0, performance.now() - tStart),
        ...(t1.modelId !== undefined ? { tier1ModelId: t1.modelId } : {}),
        ...(t2.modelId !== undefined ? { tier2ModelId: t2.modelId } : {}),
      };
    },
    async close(): Promise<void> {
      const closures: Promise<void>[] = [];
      if (options.tier1.client !== undefined) {
        closures.push(options.tier1.client.close());
      }
      if (options.tier2.client !== undefined && options.tier2.client !== options.tier1.client) {
        closures.push(options.tier2.client.close());
      }
      await Promise.all(closures);
    },
  };
}
