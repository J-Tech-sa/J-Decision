import assert from 'node:assert/strict';
import { createHash, createHmac } from 'node:crypto';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  PdplUnmaskedPiiError,
  ShadowOverrideLogger,
  detectUnmaskedPii,
  isValidLuhn,
  isValidZatcaTin,
  redactUnmaskedPii,
  sanitizePodName,
} from '../src/shadow-logger.ts';
import { createZatcaTinHardDenyRule } from '../src/layer0-rules.ts';
import type { DecisionEvaluationResult } from '@j-tech-sa/decision';

const tempDirs: string[] = [];

async function makeTempLogPath(): Promise<string> {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-taac-'));
  tempDirs.push(dir);
  return path.join(dir, 'nested', 'overrides.jsonl');
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir !== undefined) {
      await fs.rm(dir, { recursive: true, force: true });
    }
  }
});

describe('ShadowOverrideLogger (PDPL Article 29)', () => {
  it('detects and hashes National ID, Iqama, Saudi IBAN, email, and Saudi mobile while preserving pii_ref:<16hex>', async () => {
    const logPath = await makeTempLogPath();
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      mode: 'redact',
      hashSalt: 'test-shadow-salt-32-bytes-012345',
    });

    const written = await logger.append({
      requestSha256: 'a'.repeat(64),
      questionId: 'action_risk',
      modelTopOption: 'high',
      humanSelectedOption: 'low',
      language: 'ar',
      domain: 'citizen_portal',
      contextSnippet:
        'المواطن 1012345672 والمقيم 2098765437 وIBAN SA0380000000608010167519 وبريد user@example.sa وهاتف +966501234567 أو 055 123 4567 مع مرجع pii_ref:abcdef0123456789',
      reason: 'Approved under ticket pii_ref:1234567890123456',
    });

    assert.ok(!written.contextSnippet.includes('1012345672'));
    assert.ok(!written.contextSnippet.includes('2098765437'));
    assert.ok(!written.contextSnippet.includes('SA0380000000608010167519'));
    assert.ok(!written.contextSnippet.includes('user@example.sa'));
    assert.ok(!written.contextSnippet.includes('+966501234567'));
    assert.ok(!written.contextSnippet.includes('055 123 4567'));
    assert.ok(written.contextSnippet.includes('pii_hash:'));
    assert.ok(written.contextSnippet.includes('pii_ref:abcdef0123456789'));
    assert.equal(written.reason, 'Approved under ticket pii_ref:1234567890123456');

    const entries = await logger.readAll();
    assert.equal(entries.length, 1);
    assert.deepEqual(entries[0], written);
  });

  it('rejects unmasked PII in reject mode without echoing raw PII in errors, while allowing pii_ref tokens', async () => {
    const logPath = await makeTempLogPath();
    const logger = new ShadowOverrideLogger({ filePath: logPath, mode: 'reject' });

    const rawNationalId = '1098765439';
    await assert.rejects(
      () =>
        logger.append({
          requestSha256: 'b'.repeat(64),
          questionId: 'contains_unmasked_pii',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'banking',
          contextSnippet: `Customer ID ${rawNationalId} requires review`,
        }),
      (err: unknown) => {
        if (!(err instanceof PdplUnmaskedPiiError)) {
          return false;
        }
        assert.equal(err.code, 'ERR_PDPL_UNMASKED_PII');
        assert.ok(err.categories.includes('national_id'));
        assert.ok(!err.message.includes(rawNationalId));
        return true;
      },
    );

    const cleanEntry = await logger.append({
      requestSha256: 'c'.repeat(64),
      questionId: 'contains_unmasked_pii',
      modelTopOption: 'yes',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'banking',
      contextSnippet: 'Customer pii_ref:0123456789abcdef verified safely.',
    });
    assert.equal(cleanEntry.contextSnippet, 'Customer pii_ref:0123456789abcdef verified safely.');
    assert.equal((await logger.readAll()).length, 1);
  });

  it('handles missing log files cleanly and preserves deterministic redaction hashes', async () => {
    const logPath = await makeTempLogPath();
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      hashSalt: 'test-shadow-salt-32-bytes-012345',
    });
    assert.deepEqual(await logger.readAll(), []);

    const hits = detectUnmaskedPii('ref pii_ref:1012345678abcdef id 1012345672');
    assert.equal(hits.length, 1);
    assert.equal(hits[0]?.category, 'national_id');

    const r1 = redactUnmaskedPii('IBAN SA4420000001234567891234', { allowUnsaltedHash: true });
    const r2 = redactUnmaskedPii('IBAN SA4420000001234567891234', { allowUnsaltedHash: true });
    assert.equal(r1.text, r2.text);
    assert.match(r1.text, /^IBAN pii_hash:[0-9a-f]{16}$/);
  });

  it('detects all 5 canonical categories, Arabic-Indic digits, bidi/ZWSP/tatweel evasion, spaced IBANs/phones, and keeps corporate ZATCA 15-digit TINs opt-in', async () => {
    const sample =
      'citizen 1012345672 iqama 2098765437 iban SA03 8000 0000 6080 1016 7519 phone 966-55-123-4567 email user@example.sa';
    const hits = detectUnmaskedPii(sample);
    assert.deepEqual(
      hits.map((h) => h.category),
      ['national_id', 'iqama', 'saudi_iban', 'phone', 'email'],
    );

    // Cross-script parity: ASCII, Arabic-Indic, Extended Arabic-Indic, and invisible Unicode evasion hash identically
    const s1Salt = 'test-salt-s1-32-bytes-0123456789';
    const asciiRedacted = redactUnmaskedPii('1012345672', { hashSalt: s1Salt });
    const arabicIndicRedacted = redactUnmaskedPii('١٠١٢٣٤٥٦٧٢', { hashSalt: s1Salt });
    const extArabicIndicRedacted = redactUnmaskedPii('۱۰۱۲۳۴۵۶۷۲', { hashSalt: s1Salt });
    const evadedRedacted = redactUnmaskedPii('101\u200B234\u0640567\u00AD\u202A2', { hashSalt: s1Salt });
    assert.equal(asciiRedacted.redactedCount, 1);
    assert.deepEqual(asciiRedacted.categories, ['national_id']);
    assert.equal(arabicIndicRedacted.text, asciiRedacted.text);
    assert.equal(extArabicIndicRedacted.text, asciiRedacted.text);
    assert.equal(evadedRedacted.text, asciiRedacted.text);

    // Spaced/hyphenated IBANs and phones normalize to identical canonical hashes
    const compactIban = redactUnmaskedPii('SA0380000000608010167519', { allowUnsaltedHash: true });
    const spacedIban = redactUnmaskedPii('SA03 8000 0000 6080 1016 7519', { allowUnsaltedHash: true });
    const hyphenIban = redactUnmaskedPii('sa03-8000-0000-6080-1016-7519', { allowUnsaltedHash: true });
    const arIban = redactUnmaskedPii('SA٠٣ ٨٠٠٠ ٠٠٠٠ ٦٠٨٠ ١٠١٦ ٧٥١٩', { allowUnsaltedHash: true });
    assert.equal(spacedIban.text, compactIban.text);
    assert.equal(hyphenIban.text, compactIban.text);
    assert.equal(arIban.text, compactIban.text);

    const pPlus = redactUnmaskedPii('+966501234567', { allowUnsaltedHash: true });
    const p00966 = redactUnmaskedPii('00966 50 123 4567', { allowUnsaltedHash: true });
    const p966 = redactUnmaskedPii('966-50-123-4567', { allowUnsaltedHash: true });
    const p05 = redactUnmaskedPii('050 123 4567', { allowUnsaltedHash: true });
    const pAr = redactUnmaskedPii('٠٥٠\u200C١٢٣\u200F٤٥٦٧', { allowUnsaltedHash: true });
    assert.equal(p00966.text, pPlus.text);
    assert.equal(p966.text, pPlus.text);
    assert.equal(p05.text, pPlus.text);
    assert.equal(pAr.text, pPlus.text);

    // Email with invisible Unicode evasion
    const evadedEmail = redactUnmaskedPii('u\u200Bser@ex\u0640ample.sa', { allowUnsaltedHash: true });
    assert.equal(evadedEmail.redactedCount, 1);
    assert.deepEqual(evadedEmail.categories, ['email']);
    assert.equal(evadedEmail.text, redactUnmaskedPii('user@example.sa', { allowUnsaltedHash: true }).text);

    // ZATCA Phase-2 15-digit corporate TINs are excluded from default natural-person PDPL detection,
    // and match `zatca_tin` cleanly when opted in via `{ includeCorporateTin: true }`
    const zatcaText =
      'ZATCA corporate VAT 310123456789003 and 305123456789003 and ٣١٠١٢٣٤٥٦٧٨٩٠٠٣ with 310\u200B123456789003 and pii_ref:1012345678abcdef';
    assert.deepEqual(detectUnmaskedPii(zatcaText), []);
    const zatcaHits = detectUnmaskedPii(zatcaText, { includeCorporateTin: true });
    assert.equal(zatcaHits.length, 4);
    assert.ok(zatcaHits.every((h) => h.category === 'zatca_tin'));
    const zatcaRedacted = redactUnmaskedPii(zatcaText, {
      allowUnsaltedHash: true,
      includeCorporateTin: true,
    });
    assert.equal(zatcaRedacted.redactedCount, 4);
    assert.deepEqual(zatcaRedacted.categories, ['zatca_tin']);
    assert.ok(zatcaRedacted.text.includes('pii_ref:1012345678abcdef'));
    assert.ok(!zatcaRedacted.text.includes('310123456789003'));

    // Cross-script parity on ZATCA TINs (opt-in)
    assert.equal(
      redactUnmaskedPii('310123456789003', { allowUnsaltedHash: true, includeCorporateTin: true }).text,
      redactUnmaskedPii('٣١٠١٢٣٤٥٦٧٨٩٠٠٣', { allowUnsaltedHash: true, includeCorporateTin: true }).text,
    );

    const logPath = await makeTempLogPath();
    const rejectLogger = new ShadowOverrideLogger({
      filePath: logPath,
      mode: 'reject',
      includeCorporateTin: true,
    });
    await assert.rejects(
      () =>
        rejectLogger.append({
          requestSha256: 'd'.repeat(64),
          questionId: 'zatca_b2b',
          modelTopOption: 'no',
          humanSelectedOption: 'no',
          language: 'ar',
          domain: 'zatca_tax',
          contextSnippet: zatcaText,
        }),
      (err: unknown) => err instanceof PdplUnmaskedPiiError && err.categories.includes('zatca_tin'),
    );
  });

  it('detects all 6 natural-person PDPL Art. 29 categories (+ opt-in zatca_tin) in deterministic precedence order, validates Luhn cards, supports appendFromVerdict, and bans raw hidden states', async () => {
    assert.equal(isValidZatcaTin('310123456789003'), true);
    assert.equal(isValidZatcaTin('110123456789003'), false);
    assert.equal(isValidLuhn('4532015112830366'), true);
    assert.equal(isValidLuhn('4532015112830367'), false);

    // Invalid Luhn 16-digit string should NOT trigger credit_card
    assert.deepEqual(detectUnmaskedPii('ref number 4532-0151-1283-0367'), []);

    // All 6 natural-person categories by default; all 7 when includeCorporateTin: true
    const all7Sample =
      'iban SA0380000000608010167519 email ahmad@example.sa card 4532-0151-1283-0366 tin 310123456789003 phone +966501234567 id 1012345672 iqama 2098765437';
    assert.deepEqual(
      detectUnmaskedPii(all7Sample).map((h) => h.category),
      ['saudi_iban', 'email', 'credit_card', 'phone', 'national_id', 'iqama'],
    );
    const all7Hits = detectUnmaskedPii(all7Sample, { includeCorporateTin: true });
    assert.deepEqual(
      all7Hits.map((h) => h.category),
      ['saudi_iban', 'email', 'credit_card', 'zatca_tin', 'phone', 'national_id', 'iqama'],
    );

    const logPath = await makeTempLogPath();
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      mode: 'redact',
      hashSalt: 'test-shadow-salt-32-bytes-012345',
      includeCorporateTin: true,
    });

    const dummyVerdict: DecisionEvaluationResult = {
      status: 'DECIDED',
      abstained: false,
      escalationReason: null,
      language: 'en',
      answers: {
        q_risk: {
          questionId: 'q_risk',
          questionType: 'choice',
          status: 'DECIDED',
          topOption: 'high',
          confidence: 0.78,
          probabilities: { low: 0.1, medium: 0.12, high: 0.78, critical: 0.0 },
          rawProbabilities: { low: 0.1, medium: 0.12, high: 0.78, critical: 0.0 },
          debiasedLogits: { low: -1.1, medium: -0.9, high: 2.1, critical: -5.0 },
          temperatureUsed: 1.0,
          conformalSet: ['high'],
          isSingleton: true,
          abstained: false,
          resolutionPath: 'neural',
          schemaHash: 'e'.repeat(64),
        },
      },
      ood: {
        checked: true,
        abstained: false,
        distance: 1.4,
        thresholdTau: 3.0,
        gamma: 0,
        featureSource: 'native_hidden_state',
      },
      receipt: {
        receiptVersion: 1,
        modelId: 'google/gemma-4-E4B-it',
        language: 'en',
        outputTokens: 0,
        wanEgressBytes: 0,
        promptTokens: 42,
        latencyMs: 12.5,
        questionHashes: { q_risk: 'e'.repeat(64) },
        priorCacheHits: 0,
        priorCacheMisses: 0,
        receiptSha256: 'f'.repeat(64),
      },
    };

    const eOverride = await logger.appendFromVerdict({
      verdict: dummyVerdict,
      questionId: 'q_risk',
      eventKind: 'human_override',
      humanSelectedOption: 'low',
      domain: 'procurement',
      contextSnippet: 'Card 4532 0151 1283 0366 and TIN 310123456789003',
    });
    assert.equal(eOverride.eventKind, 'human_override');
    assert.equal(eOverride.questionType, 'choice');
    assert.deepEqual(eOverride.optionKeys, ['low', 'medium', 'high', 'critical']);
    assert.deepEqual(eOverride.debiasedLogits, [-1.1, -0.9, 2.1, -5.0]);
    assert.equal(eOverride.oodDistance, 1.4);
    assert.equal(eOverride.receiptSha256, 'f'.repeat(64));
    assert.ok(!eOverride.contextSnippet.includes('4532'));
    assert.ok(!eOverride.contextSnippet.includes('310123456789003'));

    // Rejects raw 2560D hidden-state persistence
    await assert.rejects(
      () =>
        logger.append({
          requestSha256: 'a'.repeat(64),
          questionId: 'q_risk',
          modelTopOption: 'low',
          humanSelectedOption: 'low',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Clean text',
          ...({ embedding: new Array(2560).fill(0.1) } as Record<string, unknown>),
        }),
      (err: unknown) => (err as { code?: string })?.code === 'ERR_RAW_HIDDEN_STATE_FORBIDDEN',
    );
  });

  it('serializes concurrent append operations cleanly without interleaving JSONL lines', async () => {
    const logPath = await makeTempLogPath();
    const logger = new ShadowOverrideLogger({
      filePath: logPath,
      mode: 'redact',
      hashSalt: 'test-shadow-salt-32-bytes-012345',
    });

    await Promise.all(
      Array.from({ length: 12 }, (_, idx) =>
        logger.append({
          requestSha256: String(idx).padStart(64, '0'),
          questionId: 'action_risk',
          modelTopOption: 'medium',
          humanSelectedOption: 'low',
          language: idx % 2 === 0 ? 'en' : 'ar',
          domain: 'ops',
          contextSnippet: `Concurrent entry #${idx}`,
        }),
      ),
    );

    const all = await logger.readAll();
    assert.equal(all.length, 12);
  });

  it('never lets Luhn credit_card shadow a Luhn-valid Saudi ZATCA Phase-2 15-digit TIN (e.g. 300000000000023)', () => {
    const luhnValidTin = '300000000000023';
    assert.equal(isValidZatcaTin(luhnValidTin), true);
    assert.equal(isValidLuhn(luhnValidTin), true);

    const sampleText = `Invoice VAT TIN ${luhnValidTin} submitted.`;
    assert.deepEqual(detectUnmaskedPii(sampleText), []);
    const hits = detectUnmaskedPii(sampleText, { includeCorporateTin: true });
    assert.deepEqual(
      hits.map((h) => [h.category, sampleText.slice(h.start, h.end)]),
      [['zatca_tin', luhnValidTin]],
    );

    const zatcaRule = createZatcaTinHardDenyRule();
    const match = zatcaRule.evaluate({
      questionId: 'zatca_tin_guard',
      question: { type: 'noul', instructions: 'Contains unmasked ZATCA TIN?' },
      context: { text: `Transfer for TIN ${luhnValidTin}` },
      language: 'en',
      optionKeys: ['yes', 'no'],
    });
    assert.ok(match !== null && match.optionKey === 'yes' && match.ruleId === 'taac_zatca_tin_hard_deny');
  });

  it('catches spaced ZATCA TIN, underscore keys, Unicode NFKC/NBSP/en-dash/diacritics, and validates timestampIso/receiptSha256', async () => {
    const spacedLuhnTin = '3000 0000 0000 023';
    assert.deepEqual(detectUnmaskedPii(`VAT ${spacedLuhnTin}`), []);
    assert.deepEqual(
      detectUnmaskedPii(`VAT ${spacedLuhnTin}`, { includeCorporateTin: true }).map((h) => h.category),
      ['zatca_tin'],
    );

    const underscorePayload = 'citizen_1012345672 invoice_310123456789003 phone_0501234567';
    assert.deepEqual(
      detectUnmaskedPii(underscorePayload).map((h) => h.category),
      ['national_id', 'phone'],
    );
    assert.deepEqual(
      detectUnmaskedPii(underscorePayload, { includeCorporateTin: true }).map((h) => h.category),
      ['national_id', 'zatca_tin', 'phone'],
    );
    const underscoreRedacted = redactUnmaskedPii(underscorePayload, {
      hashSalt: 'hmac-key-1-32-bytes-0123456789ab',
      includeCorporateTin: true,
    });
    assert.ok(!underscoreRedacted.text.includes('1012345672'));
    assert.ok(!underscoreRedacted.text.includes('310123456789003'));
    assert.ok(!underscoreRedacted.text.includes('0501234567'));

    const fullwidthTin = '３１０１２３４５６７８９００３';
    const nbspIban = 'SA03\u00A08000\u00A00000\u00A06080\u00A01016\u00A07519';
    const enDashPhone = '050\u2013123\u20134567';
    const diacriticArabicTin = '٣\u064E١\u064F٠\u0650١٢٣٤٥٦٧٨٩٠٠٣';
    for (const [text, expectedCat] of [
      [`id ${fullwidthTin}`, 'zatca_tin'],
      [`iban ${nbspIban}`, 'saudi_iban'],
      [`mobile ${enDashPhone}`, 'phone'],
      [`tin ${diacriticArabicTin}`, 'zatca_tin'],
    ] as const) {
      const hits = detectUnmaskedPii(text, { includeCorporateTin: true });
      assert.equal(hits.length, 1, `Expected 1 hit for "${text}"`);
      assert.equal(hits[0]?.category, expectedCat);
    }

    const logPath = await makeTempLogPath();
    const rejectLogger = new ShadowOverrideLogger({ filePath: logPath, mode: 'reject' });
    await assert.rejects(
      () =>
        rejectLogger.append({
          timestampIso: 'not-iso-id-1012345672',
          requestSha256: 'e'.repeat(64),
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Safe text',
        }),
      /ISO-8601/,
    );
    await assert.rejects(
      () =>
        rejectLogger.append({
          receiptSha256: 'bad-1012345672',
          requestSha256: 'e'.repeat(64),
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Safe text',
        }),
      /64-character.*SHA-256/i,
    );
  });

  it('uses real HMAC-SHA256 when hashSalt is given, fails closed without salt unless allowUnsaltedHash, and blocks symlinks/loose modes', async () => {
    const salt = 'sovereign-hmac-salt-v4-0123456789';
    const salted = redactUnmaskedPii('ID 1012345672', { hashSalt: salt });
    const expectedHmac = `ID pii_hash:${createHmac('sha256', salt).update('1012345672').digest('hex').slice(0, 16)}`;
    const legacyConcatHash = `ID pii_hash:${createHash('sha256').update(`${salt}:1012345672`).digest('hex').slice(0, 16)}`;
    assert.equal(salted.text, expectedHmac);
    assert.notEqual(salted.text, legacyConcatHash);

    const logPath = await makeTempLogPath();
    assert.throws(() => new ShadowOverrideLogger({ filePath: logPath }), /requires a non-empty hashSalt/i);
    assert.throws(() => new ShadowOverrideLogger({ filePath: logPath, mode: 'redact', hashSalt: '   ' }), /non-empty string/i);
    assert.doesNotThrow(() => new ShadowOverrideLogger({ filePath: logPath, mode: 'redact', allowUnsaltedHash: true }));

    // Symlink at target filePath MUST be rejected by O_NOFOLLOW without writing to target
    const symDir = path.dirname(logPath);
    await fs.mkdir(symDir, { recursive: true, mode: 0o700 });
    const realTarget = path.join(symDir, 'victim.txt');
    const symLogPath = path.join(symDir, 'symlink-overrides.jsonl');
    await fs.writeFile(realTarget, 'DO_NOT_TOUCH\n', { mode: 0o600 });
    await fs.symlink(realTarget, symLogPath);
    const symLogger = new ShadowOverrideLogger({ filePath: symLogPath, mode: 'redact', hashSalt: salt });
    await assert.rejects(() =>
      symLogger.append({
        requestSha256: 'a'.repeat(64),
        questionId: 'q',
        modelTopOption: 'yes',
        humanSelectedOption: 'no',
        language: 'en',
        domain: 'ops',
        contextSnippet: 'Clean text',
      }),
    );
    assert.equal(await fs.readFile(realTarget, 'utf8'), 'DO_NOT_TOUCH\n');

    // Pre-existing 0644 file MUST be rejected before writing
    const loosePath = path.join(symDir, 'loose-overrides.jsonl');
    await fs.writeFile(loosePath, '', { mode: 0o644 });
    await fs.chmod(loosePath, 0o644);
    const looseLogger = new ShadowOverrideLogger({ filePath: loosePath, mode: 'redact', hashSalt: salt });
    await assert.rejects(
      () =>
        looseLogger.append({
          requestSha256: 'b'.repeat(64),
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Clean text',
        }),
      /overly permissive mode/i,
    );
    assert.equal(await fs.readFile(loosePath, 'utf8'), '');
  });

  it('Wave 5A-4: enforces allowUnsaltedHash, >=32 salt, parent dir lstat/0o022, requestSha256/reason bounds, and Unicode/separator/JSON-escape PII bypasses', async () => {
    // 1) redactUnmaskedPii fails closed without salt or with <32-char salt unless allowUnsaltedHash: true
    assert.throws(() => redactUnmaskedPii('ID 1012345678'), /allowUnsaltedHash/);
    assert.throws(() => redactUnmaskedPii('ID 1012345678', { hashSalt: 'short-salt' }), /at least 32/);

    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-dec-5a4-'));
    tempDirs.push(dir);
    assert.throws(
      () => new ShadowOverrideLogger({ filePath: path.join(dir, 'a.jsonl'), hashSalt: 'short-salt-123' }),
      /at least 32/,
    );

    // 2) Rejects symlinked parent directory & group/world-writable parent directory
    const realParent = path.join(dir, 'real-parent');
    await fs.mkdir(realParent, { mode: 0o700 });
    const symParent = path.join(dir, 'sym-parent');
    await fs.symlink(realParent, symParent);
    const validSalt = 'wave5a4-shadow-salt-32-bytes-0123';
    const symParentLogger = new ShadowOverrideLogger({
      filePath: path.join(symParent, 'overrides.jsonl'),
      mode: 'redact',
      hashSalt: validSalt,
    });
    await assert.rejects(
      () =>
        symParentLogger.append({
          requestSha256: 'a'.repeat(64),
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Clean',
        }),
      /parent directory/i,
    );

    const groupWritableParent = path.join(dir, 'gw-parent');
    await fs.mkdir(groupWritableParent, { mode: 0o770 });
    await fs.chmod(groupWritableParent, 0o770);
    const gwLogger = new ShadowOverrideLogger({
      filePath: path.join(groupWritableParent, 'overrides.jsonl'),
      mode: 'redact',
      hashSalt: validSalt,
    });
    await assert.rejects(
      () =>
        gwLogger.append({
          requestSha256: 'a'.repeat(64),
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Clean',
        }),
      /overly permissive mode/i,
    );

    // 3) Validates 64-hex requestSha256 & caps reason <= 512 chars after redaction; readAll checks 0o077 mode
    const secureLog = path.join(realParent, 'secure.jsonl');
    const secLogger = new ShadowOverrideLogger({
      filePath: secureLog,
      mode: 'redact',
      hashSalt: validSalt,
    });
    await assert.rejects(
      () =>
        secLogger.append({
          requestSha256: 'not-a-sha256',
          questionId: 'q',
          modelTopOption: 'yes',
          humanSelectedOption: 'no',
          language: 'en',
          domain: 'ops',
          contextSnippet: 'Clean',
        }),
      /64-character.*SHA-256/i,
    );
    const longReasonEntry = await secLogger.append({
      requestSha256: 'f'.repeat(64),
      questionId: 'q',
      modelTopOption: 'yes',
      humanSelectedOption: 'no',
      language: 'en',
      domain: 'ops',
      contextSnippet: 'Clean',
      reason: `User 1012345672 ${'R'.repeat(700)}`,
    });
    assert.ok(longReasonEntry.reason !== undefined);
    assert.equal(longReasonEntry.reason.includes('1012345672'), false);
    assert.ok(longReasonEntry.reason.length <= 512);

    await fs.chmod(secureLog, 0o640);
    await assert.rejects(() => secLogger.readAll(), /overly permissive mode/i);
    await fs.chmod(secureLog, 0o600);
    assert.equal((await secLogger.readAll()).length, 1);

    // 4) All 7 PII bypasses: Cf/Cc/U+206A/U+180E/NUL, multi-space, underscore, +966 (0)50, adjacent prefixes, JSON \uXXXX
    const bypassCases: ReadonlyArray<readonly [string, string]> = [
      ['invisible U+206A/U+180E/NUL ID 101\u206A\u180E\x002345672', 'national_id'],
      ['multi-space card 4532   0151\t\t1283  0366', 'credit_card'],
      ['underscore card 4532_0151_1283_0366', 'credit_card'],
      ['underscore IBAN SA03_8000_0000_6080_1016_7519', 'saudi_iban'],
      ['dot phone 050.123.4567', 'phone'],
      ['paren phone +966 (0)50 123 4567', 'phone'],
      ['adjacent prefix ID1012345672', 'national_id'],
      ['adjacent prefix IQAMA2098765437', 'iqama'],
      ['adjacent prefix TIN300000000000003', 'zatca_tin'],
      ['adjacent prefix IBANSA0380000000608010167519', 'saudi_iban'],
      ['json escape {"id":"\\u0031\\u0030\\u00312345672"}', 'national_id'],
      ['json email {"email":"\\u0075ser@example.sa"}', 'email'],
    ];
    for (const [payload, expectedCategory] of bypassCases) {
      const hits = detectUnmaskedPii(payload, { includeCorporateTin: true });
      assert.ok(
        hits.some((h) => h.category === expectedCategory),
        `Expected category ${expectedCategory} for payload ${JSON.stringify(payload)}, got ${JSON.stringify(hits)}`,
      );
      const red = redactUnmaskedPii(payload, { hashSalt: validSalt, includeCorporateTin: true });
      assert.ok(red.redactedCount >= 1 && red.text.includes('pii_hash:'));
    }

    // Paren Saudi phone canonicalizes identically to compact E.164
    assert.equal(
      redactUnmaskedPii('+966 (0)50 123 4567', { hashSalt: validSalt }).text,
      redactUnmaskedPii('+966501234567', { hashSalt: validSalt }).text,
    );

    // Date-like timestamps starting with 20xx must not trigger false-positive iqama
    assert.deepEqual(detectUnmaskedPii('Timestamp 2026-11-30 10:15 UTC'), []);
  });

  it('fails fast on POSIX FIFO paths via O_NONBLOCK in ShadowOverrideLogger.readAll() and append()', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-fifo-'));
    tempDirs.push(dir);
    const fifoPath = path.join(dir, 'overrides.jsonl');
    const { execFileSync } = await import('node:child_process');
    execFileSync('mkfifo', [fifoPath]);

    const logger = new ShadowOverrideLogger({ filePath: fifoPath, mode: 'reject' });
    await assert.rejects(() => logger.readAll());
    await assert.rejects(() =>
      logger.append({
        decisionId: 'fifo-1',
        requestSha256: 'a'.repeat(64),
        questionId: 'q1',
        modelTopOption: 'yes',
        humanSelectedOption: 'no',
        language: 'en',
        domain: 'ops',
        contextSnippet: 'Clean non-PII snippet',
      }),
    );
  });

  it('sanitizePodName trims dashes linearly without ReDoS and falls back to "pod" on empty input', () => {
    assert.equal(sanitizePodName(''), 'pod');
    assert.equal(sanitizePodName('   ---   '), 'pod');
    assert.equal(sanitizePodName('!!!---!!!'), 'pod');
    assert.equal(sanitizePodName('---my-pod_01.svc---'), 'my-pod_01.svc');
    assert.equal(sanitizePodName('pod/with spaces@123!'), 'pod-with-spaces-123');
    assert.equal(sanitizePodName('a'.repeat(80)).length, 48);

    const t0 = performance.now();
    const adv = `${'-'.repeat(100_000)}pod-node${'-'.repeat(100_000)}`;
    assert.equal(sanitizePodName(adv), 'pod-node');
    assert.ok(performance.now() - t0 < 500, 'sanitizePodName must run in linear time');
  });
});
