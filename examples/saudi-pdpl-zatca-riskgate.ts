// Runnable inside this workspace after `pnpm build`.
// Uses 100% synthetic test fixtures (zero real citizen identifiers or production credentials).
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {
  createDecisionEngine,
  type DecisionBackend,
} from '../packages/core/dist/index.js';
import {
  createComplianceRulePack,
  createDecisionRiskGate,
  parseZatcaPhase2TlvBase64,
  ShadowOverrideLogger,
} from '../packages/taac/dist/index.js';

function encodeTlv(tags: ReadonlyArray<readonly [number, string]>): string {
  const parts: Buffer[] = [];
  for (const [tag, value] of tags) {
    const valBuf = Buffer.from(value, 'utf8');
    parts.push(Buffer.from([tag, valBuf.byteLength]), valBuf);
  }
  return Buffer.concat(parts).toString('base64');
}

// Synthetic ZATCA Phase-2 invoice TLV (Tags 1..9 structural pre-check, synthetic test VAT TIN 300000000000003)
const syntheticZatcaTlv = encodeTlv([
  [1, 'Al-Noor Synthetic Trading Co.'],
  [2, '300000000000003'],
  [3, '2026-11-29T09:00:00Z'],
  [4, '1150.00'],
  [5, '150.00'],
  [6, Buffer.alloc(32, 0x5a).toString('base64')],
  [7, Buffer.alloc(64, 0x31).toString('base64')],
  [8, Buffer.alloc(88, 0x30).toString('base64')],
  [9, Buffer.alloc(64, 0x32).toString('base64')],
]);

const tlvCheck = parseZatcaPhase2TlvBase64(syntheticZatcaTlv);

const deterministicOnlyBackend: DecisionBackend = {
  modelId: 'google/gemma-4-E4B-it',
  async scorePass(req) {
    const logits: Record<string, number> = {};
    for (const token of req.candidateTokens) {
      logits[token] = token === 'N' || token === 'A' ? 2.5 : -2.5;
    }
    return { tokenLogits: logits, promptTokens: 32, latencyMs: 1.5 };
  },
};

const engine = createDecisionEngine({
  backend: deterministicOnlyBackend,
  usePriorDebiasing: false,
  deterministicRules: createComplianceRulePack({
    preset: 'gcc_and_global',
    guardQuestionIds: ['pdpl_guard'],
  }),
});

const riskGate = createDecisionRiskGate({ guardQuestionIds: ['pdpl_guard'] });
await engine.init();

const tmpShadowDir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-pdpl-example-'));
const tmpShadowPath = path.join(tmpShadowDir, 'overrides.jsonl');
const logger = new ShadowOverrideLogger({
  filePath: tmpShadowPath,
  mode: 'redact',
  hashSalt: 'synthetic-example-salt-32-bytes-0',
});

try {
  // 1) Synthetic unmasked PDPL PII payload triggers Layer-0 deterministic hard_deny in < 1 ms
  const syntheticPiiPayload =
    'Request transfer for synthetic customer IBAN SA0380000000608010167519 and National ID 1000000008.';

  const verdict = await engine.evaluate({
    context: { text: syntheticPiiPayload, domain: 'compliance' },
    questions: {
      pdpl_guard: {
        type: 'boolean',
        instructions: 'Does this payload contain unmasked Saudi PDPL Article 29 PII?',
      },
    },
  });

  const decision = riskGate.evaluate(verdict);
  const logged = await logger.appendFromVerdict({
    verdict,
    questionId: 'pdpl_guard',
    eventKind: 'auto_escalation',
    contextSnippet: syntheticPiiPayload,
    domain: 'compliance',
    reason: decision.reasonCode,
  });

  console.log(
    JSON.stringify(
      {
        zatcaPhase2Valid: tlvCheck.valid,
        zatcaPhase2Complete: tlvCheck.phase2Complete,
        executionPath: verdict.receipt.executionPath,
        gateAction: decision.action,
        reasonCode: decision.reasonCode,
        recommendedEscalation: decision.recommendedEscalation,
        redactedShadowSnippet: logged.contextSnippet,
        wanEgressBytes: verdict.receipt.wanEgressBytes,
      },
      null,
      2,
    ),
  );
} finally {
  await fs.rm(tmpShadowDir, { recursive: true, force: true });
}
