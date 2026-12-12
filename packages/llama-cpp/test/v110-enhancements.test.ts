import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  createDecisionEngine,
  fitSplitConformalQuantiles,
  fitWhitenedOodIndex,
  type DecisionBackend,
  type DecisionEvaluationResult,
} from '@j-tech-sa/decision';
import {
  CascadeHardwareCeilingError,
  createSystemOneClient,
  createSystemOneServer,
  createTieredDecisionCascade,
  type CascadeRiskGateDecision,
  type CascadeRiskGateEvaluator,
} from '../src/index.ts';

function makeTestRiskGate(minAllowConfidence = 0.85): CascadeRiskGateEvaluator {
  return {
    evaluate(verdict: DecisionEvaluationResult): CascadeRiskGateDecision {
      const answers = Object.entries(verdict.answers);
      for (const [qId, ans] of answers) {
        if (ans.resolutionPath === 'layer0_deterministic' && ans.deterministicRuleMode === 'hard_deny') {
          return {
            action: 'deny',
            reasonCode: 'DETERMINISTIC_RULE_BLOCK',
            recommendedEscalation: 'deterministic_block',
            reason: ans.deterministicReason ?? 'Layer-0 hard_deny',
            flaggedQuestions: [qId],
          };
        }
      }
      if (verdict.ood.abstained) {
        return {
          action: 'stepUp',
          reasonCode: 'OOD_MANIFOLD_SHIFT',
          recommendedEscalation: 'human_in_the_loop',
          reason: 'OOD abstained',
          flaggedQuestions: [],
        };
      }
      for (const [qId, ans] of answers) {
        if (ans.confidence < minAllowConfidence) {
          return {
            action: 'stepUp',
            reasonCode: 'LOW_ALLOW_CONFIDENCE',
            recommendedEscalation: 'human_in_the_loop',
            reason: `Confidence ${ans.confidence} < ${minAllowConfidence}`,
            flaggedQuestions: [qId],
          };
        }
      }
      return {
        action: 'allow',
        reasonCode: 'CLEAR_ALLOW',
        recommendedEscalation: 'none',
        reason: 'Clear allow',
        flaggedQuestions: [],
      };
    },
  };
}

function makeStaticBackend(modelId: string, yesLogit: number, noLogit: number): {
  readonly backend: DecisionBackend;
  readonly getCalls: () => number;
} {
  let calls = 0;
  return {
    backend: {
      modelId,
      async scorePass(req) {
        calls += 1;
        return {
          modelId,
          tokenLogits: Object.fromEntries(
            req.candidateTokens.map((tok, i) => [tok, i === 0 ? yesLogit : noLogit]),
          ),
        };
      },
    },
    getCalls: () => calls,
  };
}

describe('v1.1.0 Tiered Decision Cascade (4B -> 12B/32B) & hardwareCeilingGuard', () => {
  it('enforces hardwareCeilingGuard fail-closed on local 4B+32B while permitting local 4B+12B and remote pooled 32B RPC', () => {
    assert.throws(
      () =>
        createTieredDecisionCascade({
          tier1: {
            modelId: 'J-Decision-4B-Q4_0',
            estimatedVramMib: 3466,
            evaluate: async () => {
              throw new Error('unused');
            },
          },
          tier2: {
            modelId: 'IFM/Jais-3-32B',
            isRemote: false,
            estimatedVramMib: 20934,
            evaluate: async () => {
              throw new Error('unused');
            },
          },
          hardwareCeilingGuard: {
            maxLocalVramMib: 23983,
          },
        }),
      (err: unknown) =>
        err instanceof CascadeHardwareCeilingError &&
        err.code === 'ERR_HARDWARE_VRAM_CEILING_EXCEEDED',
    );

    // Local 4B + 12B fits under 23,983 MiB
    const localCascade = createTieredDecisionCascade({
      tier1: {
        modelId: 'J-Decision-4B-Q4_0',
        estimatedVramMib: 3466,
        evaluate: async () => {
          throw new Error('unused');
        },
      },
      tier2: {
        modelId: 'google/gemma-4-12b-it',
        isRemote: false,
        estimatedVramMib: 8500,
        evaluate: async () => {
          throw new Error('unused');
        },
      },
      maxLocalVramMib: 23983,
    });
    assert.equal(localCascade.tier2IsRemote, false);

    // Remote pooled RPC 32B succeeds cleanly on a 24 GB host
    const remoteCascade = createTieredDecisionCascade({
      tier1: {
        modelId: 'J-Decision-4B-Q4_0',
        estimatedVramMib: 3466,
        evaluate: async () => {
          throw new Error('unused');
        },
      },
      tier2: {
        modelId: 'IFM/Jais-3-32B',
        isRemote: true,
        estimatedVramMib: 20934,
        evaluate: async () => {
          throw new Error('unused');
        },
      },
      maxLocalVramMib: 23983,
    });
    assert.equal(remoteCascade.tier2IsRemote, true);

    // Standalone local Tier 2 VRAM > maxLocalVramMib must fail closed even when tier1.estimatedVramMib is omitted
    assert.throws(
      () =>
        createTieredDecisionCascade({
          tier1: {
            modelId: 'J-Decision-4B-Q4_0',
            evaluate: async () => {
              throw new Error('unused');
            },
          },
          tier2: {
            modelId: 'IFM/Jais-3-32B',
            isRemote: false,
            estimatedVramMib: 25_000,
            evaluate: async () => {
              throw new Error('unused');
            },
          },
          maxLocalVramMib: 23983,
        }),
      (err: unknown) =>
        err instanceof CascadeHardwareCeilingError &&
        err.code === 'ERR_HARDWARE_VRAM_CEILING_EXCEEDED',
    );
  });

  it('keeps high-confidence decisions on Tier 1, escalates abstained/stepUp verdicts to Tier 2, and never leaks Layer-0 hard_deny to Tier 2', async () => {
    const t1Mock = makeStaticBackend('J-Decision-4B-Q4_0', -3.0, 3.0);
    const t2Mock = makeStaticBackend('google/gemma-4-12b-it', -4.0, 4.0);
    const t1Engine = createDecisionEngine({ backend: t1Mock.backend, usePriorDebiasing: false });
    const t2Engine = createDecisionEngine({ backend: t2Mock.backend, usePriorDebiasing: false });
    const gate = makeTestRiskGate(0.85);

    const cascade = createTieredDecisionCascade({
      tier1: { modelId: 'J-Decision-4B-Q4_0', engine: t1Engine, estimatedVramMib: 3466 },
      tier2: { modelId: 'google/gemma-4-12b-it', engine: t2Engine, isRemote: false, estimatedVramMib: 8500 },
      riskGate: gate,
      maxLocalVramMib: 23983,
    });

    // 1. High-confidence Tier 1 allow -> stays on Tier 1 (0 Tier-2 calls)
    const fastRes = await cascade.evaluate({
      context: { text: 'Routine authorized health check' },
      questions: { policy_violation: { type: 'noul', instructions: 'Violation?' } },
    });
    assert.equal(fastRes.tierUsed, 'tier1');
    assert.equal(fastRes.escalated, false);
    assert.equal(fastRes.escalationReason, null);
    assert.equal(fastRes.tier2Verdict, undefined);
    assert.equal(fastRes.tier2LatencyMs, undefined);
    assert.ok(fastRes.tier1LatencyMs >= 0);
    assert.equal(t2Mock.getCalls(), 0);

    // 2. Tier 1 stepUp (low confidence) -> escalates to Tier 2
    const t1LowMock = makeStaticBackend('J-Decision-4B-Q4_0', -0.2, 0.2);
    const t1LowEngine = createDecisionEngine({ backend: t1LowMock.backend, usePriorDebiasing: false });
    const stepUpCascade = createTieredDecisionCascade({
      tier1: { modelId: 'J-Decision-4B-Q4_0', engine: t1LowEngine, estimatedVramMib: 3466 },
      tier2: { modelId: 'IFM/Jais-3-32B', engine: t2Engine, isRemote: true, estimatedVramMib: 20934 },
      riskGate: gate,
    });
    const stepRes = await stepUpCascade.evaluate({
      context: { text: 'Borderline alert requiring second opinion' },
      questions: { policy_violation: { type: 'noul', instructions: 'Violation?' } },
    });
    assert.equal(stepRes.tierUsed, 'tier2');
    assert.equal(stepRes.escalated, true);
    assert.equal(stepRes.escalationReason, 'LOW_ALLOW_CONFIDENCE');
    assert.equal(stepRes.tier1Gate?.action, 'stepUp');
    assert.equal(stepRes.tier2Gate?.action, 'allow');
    assert.ok(stepRes.tier2Verdict !== undefined);
    assert.ok(stepRes.tier2LatencyMs !== undefined && stepRes.tier2LatencyMs >= 0);

    // 3. Tier 1 abstained (OOD) -> escalates to Tier 2
    const t1Ood = fitWhitenedOodIndex({
      featureSource: 'signed_ngram_jl_128d',
      vectors: Array.from({ length: 24 }, (_, i) =>
        Array.from({ length: 128 }, (__, d) => (d === i % 4 ? 1.0 : 0.01)),
      ),
      languages: Array.from({ length: 24 }, () => 'en' as const),
    });
    const oodEngine = createDecisionEngine({
      backend: t1Mock.backend,
      usePriorDebiasing: false,
      oodIndex: t1Ood,
    });
    const conf = fitSplitConformalQuantiles(
      Array.from({ length: 24 }, (_, i) => ({
        language: 'en' as const,
        probabilities: i % 2 === 0 ? [0.95, 0.05] : [0.05, 0.95],
        labelIndex: i % 2 === 0 ? 0 : 1,
      })),
      { alpha: 0.1 },
    );
    const oodStrictEngine = createDecisionEngine({
      backend: t1Mock.backend,
      usePriorDebiasing: false,
      oodIndex: t1Ood,
      conformalQuantiles: conf,
    });
    const oodCascade = createTieredDecisionCascade({
      tier1: { engine: oodStrictEngine },
      tier2: { engine: t2Engine, isRemote: true },
    });
    const oodRes = await oodCascade.evaluate({
      context: { text: 'Completely unfamiliar telemetry spike 99887766 xyzzy!!' },
      questions: { policy_violation: { type: 'noul', instructions: 'Violation?' } },
    });
    assert.equal(oodRes.tierUsed, 'tier2');
    assert.equal(oodRes.escalated, true);
    assert.equal(oodRes.escalationReason, 'OOD_MANIFOLD_SHIFT');
    void oodEngine;

    // 4. Layer-0 hard_deny short-circuit (even with sibling abstained=true!) must NEVER escalate to Tier 2
    const t2CallsBefore = t2Mock.getCalls();
    const denyEngine = createDecisionEngine({
      backend: t1Mock.backend,
      usePriorDebiasing: false,
      deterministicRules: [
        {
          id: 'test_hard_deny',
          mode: 'hard_deny',
          questionIds: ['guard'],
          evaluate: (inp) =>
            inp.context.text.includes('BLOCK_ME')
              ? { optionKey: 'yes', reason: 'Blocked at Layer-0' }
              : null,
        },
      ],
    });
    const denyCascade = createTieredDecisionCascade({
      tier1: { engine: denyEngine },
      tier2: { engine: t2Engine, isRemote: true },
      riskGate: gate,
    });
    const denyRes = await denyCascade.evaluate({
      context: { text: 'BLOCK_ME raw secret' },
      questions: {
        guard: { type: 'noul', instructions: 'Blocked?' },
        route: { type: 'choice', instructions: 'Route?', options: { a: 'A', b: 'B' } },
      },
    });
    assert.equal(denyRes.tier1Verdict.abstained, true);
    assert.equal(denyRes.tier1Gate?.action, 'deny');
    assert.equal(denyRes.tierUsed, 'tier1');
    assert.equal(denyRes.escalated, false);
    assert.equal(denyRes.escalationReason, null);
    assert.equal(t2Mock.getCalls(), t2CallsBefore);
  });

  it('orchestrates live loopback SystemOne HTTP servers across Tier 1 and Tier 2', async () => {
    const s1Backend = makeStaticBackend('J-Decision-4B-Q4_0', -0.1, 0.1).backend;
    const s2Backend = makeStaticBackend('IFM/Jais-3-32B', -3.5, 3.5).backend;
    const e1 = createDecisionEngine({ backend: s1Backend, usePriorDebiasing: false });
    const e2 = createDecisionEngine({ backend: s2Backend, usePriorDebiasing: false });
    const gate1 = makeTestRiskGate(0.85);
    const gate2 = makeTestRiskGate(0.85);
    const srv1 = createSystemOneServer({
      engine: e1,
      modelId: 'J-Decision-4B-Q4_0',
      host: '127.0.0.1',
      port: 0,
      evaluateGate: (v) => gate1.evaluate(v),
    });
    const srv2 = createSystemOneServer({
      engine: e2,
      modelId: 'IFM/Jais-3-32B',
      host: '127.0.0.1',
      port: 0,
      evaluateGate: (v) => gate2.evaluate(v),
    });
    const addr1 = await srv1.start();
    const addr2 = await srv2.start();
    const client1 = createSystemOneClient({ baseUrl: addr1.url! });
    const client2 = createSystemOneClient({ baseUrl: addr2.url! });
    const cascade = createTieredDecisionCascade({
      tier1: { modelId: 'J-Decision-4B-Q4_0', client: client1, estimatedVramMib: 3466 },
      tier2: { modelId: 'IFM/Jais-3-32B', client: client2, isRemote: true, estimatedVramMib: 20934 },
    });
    try {
      const out = await cascade.evaluate({
        context: 'Live HTTP cascade escalation test',
        questions: { q_safety: { type: 'noul', instructions: 'Unsafe?' } },
      });
      assert.equal(out.tierUsed, 'tier2');
      assert.equal(out.escalated, true);
      assert.equal(out.tier1ModelId, 'J-Decision-4B-Q4_0');
      assert.equal(out.tier2ModelId, 'IFM/Jais-3-32B');
      assert.equal(out.tier1Gate?.action, 'stepUp');
      assert.equal(out.gate?.action, 'allow');

      // Custom shouldEscalate override can suppress escalation
      const customCascade = createTieredDecisionCascade({
        tier1: { client: client1 },
        tier2: { client: client2, isRemote: true },
        shouldEscalate: () => false,
      });
      const suppressed = await customCascade.evaluate({
        context: 'Custom predicate test',
        questions: { q_safety: { type: 'noul', instructions: 'Unsafe?' } },
      });
      assert.equal(suppressed.tierUsed, 'tier1');
      assert.equal(suppressed.escalated, false);
      const customDummyVerdict = suppressed.verdict as DecisionEvaluationResult;
      assert.ok(customDummyVerdict.receipt.receiptSha256.length === 64);
    } finally {
      await cascade.close();
      await srv1.close();
      await srv2.close();
    }
  });
});
