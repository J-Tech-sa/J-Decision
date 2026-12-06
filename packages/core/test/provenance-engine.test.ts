import assert from 'node:assert/strict';
import { mkdir, mkdtemp, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, it } from 'node:test';
import {
  assembleThoughtAnswerPrompt,
  buildThoughtPromptParts,
  compileQuestionPrompt,
  computeSignedNgramSketch128d,
  createDecisionEngine,
  DecisionValidationError,
  fitSplitConformalQuantiles,
  fitStratifiedTemperatureCalibrator,
  fitWhitenedOodIndex,
  inspectGgufHeaderBuffer,
  inspectGgufHeaderFile,
  isAllowUnverifiedLocalEligible,
  verifyModelFileProvenance,
  verifyModelProvenance,
  type BackendScoreRequest,
  type BackendScoreResult,
  type CalibrationSample,
  type CompiledQuestionPrompt,
  type ConformalCalibrationSample,
  type DecisionBackend,
  type ProvenanceAttestation,
} from '../src/index.ts';

function buildSyntheticGgufBuffer(
  entries: ReadonlyArray<
    | { key: string; type: 'string'; value: string }
    | { key: string; type: 'string_array'; value: readonly string[] }
    | { key: string; type: 'uint32'; value: number }
    | { key: string; type: 'uint64'; value: number }
  >,
  version = 3,
): Buffer {
  const chunks: Buffer[] = [];
  const header = Buffer.alloc(24);
  header.write('GGUF', 0, 'ascii');
  header.writeUInt32LE(version, 4);
  header.writeBigUInt64LE(0n, 8);
  header.writeBigUInt64LE(BigInt(entries.length), 16);
  chunks.push(header);

  const encodeStr = (s: string): Buffer => {
    const strBytes = Buffer.from(s, 'utf8');
    const lenBuf = Buffer.alloc(8);
    lenBuf.writeBigUInt64LE(BigInt(strBytes.byteLength), 0);
    return Buffer.concat([lenBuf, strBytes]);
  };

  for (const entry of entries) {
    chunks.push(encodeStr(entry.key));
    const typeBuf = Buffer.alloc(4);
    if (entry.type === 'string') {
      typeBuf.writeUInt32LE(8, 0);
      chunks.push(typeBuf, encodeStr(entry.value));
    } else if (entry.type === 'string_array') {
      typeBuf.writeUInt32LE(9, 0);
      const elemTypeBuf = Buffer.alloc(4);
      elemTypeBuf.writeUInt32LE(8, 0);
      const countBuf = Buffer.alloc(8);
      countBuf.writeBigUInt64LE(BigInt(entry.value.length), 0);
      chunks.push(typeBuf, elemTypeBuf, countBuf, ...entry.value.map(encodeStr));
    } else if (entry.type === 'uint32') {
      typeBuf.writeUInt32LE(4, 0);
      const valBuf = Buffer.alloc(4);
      valBuf.writeUInt32LE(entry.value, 0);
      chunks.push(typeBuf, valBuf);
    } else {
      typeBuf.writeUInt32LE(10, 0);
      const valBuf = Buffer.alloc(8);
      valBuf.writeBigUInt64LE(BigInt(entry.value), 0);
      chunks.push(typeBuf, valBuf);
    }
  }

  return Buffer.concat(chunks);
}

describe('GGUF header parser and Gate J / non-PRC provenance guard', () => {
  it('parses valid GGUF v2/v3 headers from memory and disk without reading weights', async () => {
    const buf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'k2-horizon' },
      { key: 'general.name', type: 'string', value: 'Jais-3-3.7B' },
      { key: 'general.license', type: 'string', value: 'apache-2.0' },
      { key: 'general.parameter_count', type: 'uint64', value: 3_700_000_000 },
      { key: 'k2-horizon.context_length', type: 'uint32', value: 131072 },
    ]);

    const memHeader = inspectGgufHeaderBuffer(buf);
    assert.equal(memHeader.valid, true);
    assert.equal(memHeader.version, 3);
    assert.equal(memHeader.architecture, 'k2-horizon');
    assert.equal(memHeader.parameterCount, 3_700_000_000);
    assert.equal(memHeader.contextLength, 131072);

    const dir = await mkdtemp(join(tmpdir(), 'j-decision-gguf-'));
    try {
      const ggufPath = join(dir, 'jais3-test.gguf');
      await writeFile(ggufPath, Buffer.concat([buf, Buffer.alloc(4096)]));
      const fileHeader = await inspectGgufHeaderFile(ggufPath);
      assert.equal(fileHeader.valid, true);
      assert.equal(fileHeader.architecture, 'k2-horizon');

      const report = await verifyModelFileProvenance(ggufPath);
      assert.equal(report.trusted, true);
      assert.equal(report.status, 'PROVENANCE_TRUSTED');
      assert.equal(report.resolvedModelId, 'IFM/Jais-3-3.7B');
      assert.equal(report.resolvedLicense, 'Apache-2.0');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('rejects Python pickle (0x80) and invalid magic/versions', () => {
    const pickleBuf = Buffer.from([0x80, 0x04, 0x95, 0x10, 0x00, 0x00]);
    const pickleHeader = inspectGgufHeaderBuffer(pickleBuf);
    assert.equal(pickleHeader.valid, false);
    assert.equal(pickleHeader.isPickle, true);
    assert.equal(verifyModelProvenance(pickleHeader).status, 'PROVENANCE_REJECTED');

    const badMagic = inspectGgufHeaderBuffer(Buffer.from('NOT_GGUF_HEADER_BYTES_123456', 'ascii'));
    assert.equal(badMagic.valid, false);
    assert.equal(verifyModelProvenance(badMagic).status, 'PROVENANCE_REJECTED');
  });

  it('rejects PRC architectures, PRC lineages, and copyleft/custom licenses', () => {
    for (const arch of ['qwen2', 'deepseek2', 'yi', 'glm4', 'minicpm', 'kimi', 'bge', 'pangu']) {
      const res = verifyModelProvenance({ architecture: arch, license: 'apache-2.0' });
      assert.equal(res.status, 'PROVENANCE_REJECTED', `PRC arch ${arch} must be rejected`);
      assert.equal(res.prcFlagged, true);
    }

    for (const org of ['Alibaba', 'DeepSeek', 'K2-Think', 'THUDM', '01.AI', 'BAAI', 'ByteDance']) {
      const res = verifyModelProvenance({ architecture: 'llama', organization: org, license: 'mit' });
      assert.equal(res.status, 'PROVENANCE_REJECTED', `PRC lineage ${org} must be rejected`);
      assert.equal(res.prcFlagged, true);
    }

    for (const maskedPrc of [
      { architecture: 'xlm-roberta', name: 'bge-m3', license: 'mit' },
      { architecture: 'llama', name: 'Yi-1.5-9B-Chat', license: 'apache-2.0' },
      { architecture: 'llama', name: 'internlm2_5-7b', license: 'apache-2.0' },
      { architecture: 'llama', modelId: 'OpenJev-4b-v5', license: 'apache-2.0' },
      { architecture: 'llama', modelId: 'SII-Decision-7B', license: 'apache-2.0' },
    ]) {
      const res = verifyModelProvenance(maskedPrc);
      assert.equal(res.status, 'PROVENANCE_REJECTED', `Masked PRC ${maskedPrc.name ?? maskedPrc.modelId} must be rejected`);
      assert.equal(res.reasonCode, 'ERR_PRC_LINEAGE_BLOCKED');
      assert.equal(res.prcFlagged, true);
    }

    const mdebertaRes = verifyModelProvenance({
      architecture: 'deberta-v2',
      modelId: 'microsoft/mdeberta-v3-base',
      license: 'mit',
    });
    assert.equal(mdebertaRes.status, 'PROVENANCE_REJECTED');
    assert.equal(mdebertaRes.reasonCode, 'ERR_LICENSE_FORBIDDEN');
    assert.equal(mdebertaRes.prcFlagged, false);

    for (const lic of ['GPL-3.0', 'AGPL-3.0', 'SSPL-1.0', 'lfm-1.0', 'LFM Open License v1.0', 'mrl', 'mnpl', 'llama3.1', 'Gemma Terms of Use']) {
      const res = verifyModelProvenance({ architecture: 'custom-open', license: lic });
      assert.equal(res.status, 'PROVENANCE_REJECTED', `License ${lic} must be rejected`);
    }

    assert.equal(
      verifyModelProvenance({ architecture: 'lfm2', name: 'LiquidAI/LFM2-1.2B', license: 'apache-2.0' }).status,
      'PROVENANCE_REJECTED',
    );
  });

  it('enforces Gemma 1/2/3 vs Gemma 4, legacy Ministral/Codestral vs Ministral 3, Jais-3 sizes, and IBM Granite 4.0', () => {
    // Gemma 1/2/3 MUST NOT receive Apache-2.0 via caller license override; only explicit GGUF header Apache-2.0/MIT qualifies
    assert.equal(verifyModelProvenance({ architecture: 'gemma' }).status, 'PROVENANCE_REJECTED');
    assert.equal(verifyModelProvenance({ architecture: 'gemma2' }).status, 'PROVENANCE_REJECTED');
    assert.equal(verifyModelProvenance({ architecture: 'gemma3', name: 'google/gemma-3-12b-it' }).status, 'PROVENANCE_REJECTED');
    const callerGemma2 = verifyModelProvenance({ architecture: 'gemma2', license: 'apache-2.0' });
    assert.equal(callerGemma2.status, 'PROVENANCE_REJECTED');
    assert.equal(callerGemma2.reasonCode, 'ERR_LEGACY_NON_APACHE_GEMMA');

    const headerLicensedGemma2 = verifyModelProvenance({
      rawHeaderBuffer: buildSyntheticGgufBuffer([
        { key: 'general.architecture', type: 'string', value: 'gemma2' },
        { key: 'general.license', type: 'string', value: 'apache-2.0' },
      ]),
    });
    assert.equal(headerLicensedGemma2.status, 'PROVENANCE_TRUSTED');
    assert.equal(headerLicensedGemma2.attestation, 'verified_gate_j');

    // Gemma 4 & EmbeddingGemma 2 ARE Apache-2.0
    const gemma4 = verifyModelProvenance({ architecture: 'gemma4', name: 'google/gemma-4-12b-it' });
    assert.equal(gemma4.status, 'PROVENANCE_TRUSTED');
    assert.equal(gemma4.resolvedLicense, 'Apache-2.0');

    const embedGemma2 = verifyModelProvenance({
      architecture: 'gemma-embedding2',
      name: 'google/embeddinggemma-2',
    });
    assert.equal(embedGemma2.status, 'PROVENANCE_TRUSTED');
    assert.equal(embedGemma2.resolvedLicense, 'Apache-2.0');

    // Legacy Ministral-*-2410 and Codestral MUST NOT receive Apache-2.0; Ministral 3 IS Apache-2.0
    assert.equal(
      verifyModelProvenance({ architecture: 'llama', name: 'Ministral-8B-Instruct-2410' }).status,
      'PROVENANCE_REJECTED',
    );
    assert.equal(
      verifyModelProvenance({ architecture: 'llama', name: 'Codestral-22B-v0.1' }).status,
      'PROVENANCE_REJECTED',
    );
    const ministral3 = verifyModelProvenance({ architecture: 'ministral3', name: 'mistralai/Ministral-3-8B' });
    assert.equal(ministral3.status, 'PROVENANCE_TRUSTED');
    assert.equal(ministral3.resolvedLicense, 'Apache-2.0');

    // IFM/Jais-3 parameter size resolution (0.9B, 3.7B, 7B, 32B, 375B-A23B)
    assert.equal(
      verifyModelProvenance({ architecture: 'k2-horizon', parameterCount: 900_000_000 }).resolvedModelId,
      'IFM/Jais-3-0.9B',
    );
    assert.equal(
      verifyModelProvenance({ architecture: 'k2-horizon', parameterCount: 3_700_000_000 }).resolvedModelId,
      'IFM/Jais-3-3.7B',
    );
    assert.equal(
      verifyModelProvenance({ architecture: 'k2-horizon', parameterCount: 7_200_000_000 }).resolvedModelId,
      'IFM/Jais-3-7B',
    );
    assert.equal(
      verifyModelProvenance({ architecture: 'k2-horizon', parameterCount: 32_000_000_000 }).resolvedModelId,
      'IFM/Jais-3-32B',
    );
    assert.equal(
      verifyModelProvenance({ architecture: 'k2-horizon-moe', name: 'IFM/Jais-3-375B-A23B' }).resolvedModelId,
      'IFM/Jais-3-375B-A23B',
    );

    // IBM Granite 4.0 IS recognized as PROVENANCE_TRUSTED (Apache-2.0)
    const granite4 = verifyModelProvenance({
      architecture: 'granitehybrid',
      name: 'ibm-granite/granite-4.0-h-small',
    });
    assert.equal(granite4.status, 'PROVENANCE_TRUSTED');
    assert.equal(granite4.resolvedLicense, 'Apache-2.0');
    assert.equal(granite4.attestation, 'string_only_allowlist');
  });

  it('distinguishes Ministral-2410 vs Ministral-3 Ollama tags, stamps provenance attestation, and enforces Wall #9 allowUnverifiedLocal strictly at step 8', () => {
    // ministral:8b-instruct-2410 MUST be caught by legacy Ministral-2410 rule BEFORE Ministral-3 tag match
    const legacyTag = verifyModelProvenance({ modelId: 'ministral:8b-instruct-2410' });
    assert.equal(legacyTag.status, 'PROVENANCE_REJECTED');
    assert.equal(legacyTag.reasonCode, 'ERR_LEGACY_NON_APACHE_MISTRAL');
    assert.equal(isAllowUnverifiedLocalEligible(legacyTag), false);
    assert.equal(
      verifyModelProvenance({ modelId: 'ministral:8b-instruct-2410' }, { allowUnverifiedLocal: true }).status,
      'PROVENANCE_REJECTED',
    );

    // Explicit Ollama Ministral 3 tags ARE Apache-2.0 string_only_allowlist; ambiguous ministral:8b/latest fail closed
    for (const tag of ['ministral-3:3b', 'ministral-3:8b', 'ministral-3:14b-instruct-2512-q4_K_M', 'ministral-3:latest', 'ministral3:8b']) {
      const rep = verifyModelProvenance({ modelId: tag });
      assert.equal(rep.status, 'PROVENANCE_TRUSTED', `Expected ${tag} trusted`);
      assert.equal(rep.resolvedLicense, 'Apache-2.0');
      assert.equal(rep.attestation, 'string_only_allowlist');
    }
    for (const ambiguousTag of ['ministral:8b', 'ministral:latest']) {
      const rep = verifyModelProvenance({ modelId: ambiguousTag });
      assert.equal(rep.status, 'PROVENANCE_REJECTED', `Expected ambiguous ${ambiguousTag} rejected`);
      assert.equal(rep.reasonCode, 'ERR_UNKNOWN_UNLICENSED_MODEL');
    }

    // Attestation: GGUF header license -> verified_gate_j; caller-only license -> self_attested_spdx
    const headerLicensedBuf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'phi3' },
      { key: 'general.name', type: 'string', value: 'Phi-4-mini' },
      { key: 'general.license', type: 'string', value: 'MIT' },
    ]);
    const headerReport = verifyModelProvenance({ rawHeaderBuffer: headerLicensedBuf });
    assert.equal(headerReport.status, 'PROVENANCE_TRUSTED');
    assert.equal(headerReport.attestation, 'verified_gate_j');

    // Unlisted custom GGUF without header license gets self_attested_spdx when caller provides SPDX
    const headerNoLicenseBuf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'custom-open' },
      { key: 'general.name', type: 'string', value: 'Custom-Open-4B' },
    ]);
    const selfAttested = verifyModelProvenance({
      rawHeaderBuffer: headerNoLicenseBuf,
      license: 'mit',
    });
    assert.equal(selfAttested.status, 'PROVENANCE_TRUSTED');
    assert.equal(selfAttested.attestation, 'self_attested_spdx');

    // Wave 7D: microsoft/Phi-4 (including Phi-4-mini) is now allowlisted directly under MIT
    const phi4HeaderBuf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'phi3' },
      { key: 'general.name', type: 'string', value: 'Phi-4-mini' },
    ]);
    const phi4Report = verifyModelProvenance({ rawHeaderBuffer: phi4HeaderBuf });
    assert.equal(phi4Report.status, 'PROVENANCE_TRUSTED');
    assert.equal(phi4Report.resolvedLicense, 'MIT');
    assert.equal(phi4Report.attestation, 'verified_gate_j');

    const stringSelfAttested = verifyModelProvenance({ modelId: 'custom/open-model-7b', license: 'apache-2.0' });
    assert.equal(stringSelfAttested.status, 'PROVENANCE_TRUSTED');
    assert.equal(stringSelfAttested.attestation, 'self_attested_spdx');

    // Wall #9: unknown unlicensed non-PRC non-forbidden model is eligible ONLY at step 8
    const unknownRejected = verifyModelProvenance({
      architecture: 'custom-open-arch',
      modelId: 'local/custom-7b',
    });
    assert.equal(unknownRejected.status, 'PROVENANCE_REJECTED');
    assert.equal(unknownRejected.reasonCode, 'ERR_UNKNOWN_UNLICENSED_MODEL');
    assert.equal(isAllowUnverifiedLocalEligible(unknownRejected), true);

    const overridden = verifyModelProvenance(
      { architecture: 'custom-open-arch', modelId: 'local/custom-7b' },
      { allowUnverifiedLocal: true },
    );
    assert.equal(overridden.trusted, true);
    assert.equal(overridden.status, 'PROVENANCE_TRUSTED');
    assert.equal(overridden.reasonCode, 'OK_UNVERIFIED_LOCAL_OVERRIDE');
    assert.equal(overridden.resolvedLicense, 'UNVERIFIED_LOCAL');
    assert.equal(overridden.attestation, 'unverified_local_override' satisfies ProvenanceAttestation);
    assert.equal(overridden.resolvedModelId, 'local/custom-7b');
    assert.equal(overridden.architecture, 'custom-open-arch');
    assert.equal(overridden.gateJAllowlisted, false);
    assert.equal(overridden.prcFlagged, false);

    // PRC, pickle, invalid header, forbidden license, legacy Gemma, LFM2, and mDeBERTa-v3 MUST still reject even with allowUnverifiedLocal: true
    const nonOverridableCases = [
      { architecture: 'qwen2' },
      { architecture: 'llama', organization: 'DeepSeek' },
      { rawHeaderBuffer: Buffer.from([0x80, 0x04, 0x95]) },
      { rawHeaderBuffer: Buffer.from('BAD_MAGIC_HEADER_BYTES_0000', 'ascii') },
      { architecture: 'custom', license: 'GPL-3.0' },
      { architecture: 'gemma3', modelId: 'google/gemma-3-12b-it' },
      { architecture: 'llama', name: 'Codestral-22B-v0.1' },
      { architecture: 'lfm2', name: 'LiquidAI/LFM2-1.2B' },
      { architecture: 'deberta-v2', modelId: 'microsoft/mdeberta-v3-base' },
    ];
    for (const bad of nonOverridableCases) {
      const blockedDefault = verifyModelProvenance(bad);
      assert.equal(blockedDefault.status, 'PROVENANCE_REJECTED');
      assert.equal(isAllowUnverifiedLocalEligible(blockedDefault), false);
      const stillBlocked = verifyModelProvenance(bad, { allowUnverifiedLocal: true });
      assert.equal(stillBlocked.status, 'PROVENANCE_REJECTED');
    }
  });

  it('blocks P0-S2 PRC trailing-boundary, digit/underscore, URL-encoded, ZWSP, fullwidth, and Cyrillic confusable bypasses', () => {
    const bypassPayloads = [
      'qwen2.5:7b',
      'qwen3:8b',
      'Qwen2.5-7B-Instruct',
      'Baichuan2-7B-Chat',
      'deepseek_r1:8b',
      'DeepSeekV3',
      'AlibabaCloud',
      'glm-5-9b',
      'step-3',
      '%51wen',
      'Qw\u200Ben',
      'Ｑｗｅｎ',
      'Alib\u0430ba',
    ];
    for (const payload of bypassPayloads) {
      const withApache = verifyModelProvenance({ modelId: payload, license: 'Apache-2.0' });
      assert.equal(withApache.status, 'PROVENANCE_REJECTED', `Payload "${payload}" must reject with Apache-2.0`);
      assert.equal(withApache.reasonCode, 'ERR_PRC_LINEAGE_BLOCKED', `Payload "${payload}" must emit ERR_PRC_LINEAGE_BLOCKED`);
      assert.equal(withApache.prcFlagged, true);

      const withUnverified = verifyModelProvenance({ modelId: payload }, { allowUnverifiedLocal: true });
      assert.equal(withUnverified.status, 'PROVENANCE_REJECTED', `Payload "${payload}" must reject under allowUnverifiedLocal`);
      assert.equal(withUnverified.reasonCode, 'ERR_PRC_LINEAGE_BLOCKED');
    }
  });

  it('blocks P0-S3 GGUF header overwrites, filename spoofing, truncated/duplicate/proto KV headers, and compound/non-Gate-J SPDX expressions', () => {
    // (a) Caller fields must NEVER overwrite binary GGUF header license or architecture
    const gplGguf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.name', type: 'string', value: 'CustomLlama' },
      { key: 'general.license', type: 'string', value: 'GPL-3.0' },
    ]);
    const gplOverwriteAttempt = verifyModelProvenance({
      rawHeaderBuffer: gplGguf,
      license: 'Apache-2.0',
      architecture: 'llama',
    });
    assert.equal(gplOverwriteAttempt.status, 'PROVENANCE_REJECTED');
    assert.equal(gplOverwriteAttempt.reasonCode, 'ERR_LICENSE_FORBIDDEN');

    const qwenGguf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'general.license', type: 'string', value: 'Apache-2.0' },
    ]);
    const archOverwriteAttempt = verifyModelProvenance({
      rawHeaderBuffer: qwenGguf,
      architecture: 'llama',
      modelId: 'friendly/llama-7b',
      license: 'Apache-2.0',
    });
    assert.equal(archOverwriteAttempt.status, 'PROVENANCE_REJECTED');
    assert.equal(archOverwriteAttempt.reasonCode, 'ERR_PRC_ARCHITECTURE_BLOCKED');

    // (b) fileName or caller modelId spoofing must NEVER upgrade gemma3 or Meta-Llama-3.1 GGUF headers
    const gemma3Gguf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'gemma3' },
      { key: 'general.name', type: 'string', value: 'google/gemma-3-12b-it' },
    ]);
    const gemma3Spoof = verifyModelProvenance({
      rawHeaderBuffer: gemma3Gguf,
      fileName: 'gemma-4-spoof.gguf',
    });
    assert.equal(gemma3Spoof.status, 'PROVENANCE_REJECTED');
    assert.equal(gemma3Spoof.reasonCode, 'ERR_LEGACY_NON_APACHE_GEMMA');

    const llama31Gguf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.name', type: 'string', value: 'Meta-Llama-3.1-8B-Instruct' },
    ]);
    const jDecisionSpoof = verifyModelProvenance({
      rawHeaderBuffer: llama31Gguf,
      fileName: 'j-decision-4b-clone.gguf',
    });
    assert.equal(jDecisionSpoof.status, 'PROVENANCE_REJECTED');
    assert.equal(jDecisionSpoof.reasonCode, 'ERR_UNKNOWN_UNLICENSED_MODEL');

    // (c) Truncated GGUF buffer, duplicate KV keys, and __proto__ KV key must fail closed
    const fullGemma4 = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'gemma4' },
      { key: 'general.license', type: 'string', value: 'gpl-3.0' },
    ]);
    const truncatedBuf = fullGemma4.subarray(0, fullGemma4.byteLength - 6);
    const truncatedHeader = inspectGgufHeaderBuffer(truncatedBuf);
    assert.equal(truncatedHeader.truncated, true);
    const truncatedRes = verifyModelProvenance({ rawHeaderBuffer: truncatedBuf });
    assert.equal(truncatedRes.status, 'PROVENANCE_REJECTED');
    assert.equal(truncatedRes.reasonCode, 'ERR_INVALID_GGUF_HEADER');

    const dupKeyGguf = buildSyntheticGgufBuffer([
      { key: 'general.license', type: 'string', value: 'GPL-3.0' },
      { key: 'general.license', type: 'string', value: 'Apache-2.0' },
    ]);
    const dupRes = inspectGgufHeaderBuffer(dupKeyGguf);
    assert.equal(dupRes.valid, false);
    assert.equal(dupRes.errorCode, 'ERR_INVALID_GGUF_HEADER');
    assert.equal(verifyModelProvenance(dupRes).status, 'PROVENANCE_REJECTED');

    const protoKeyGguf = buildSyntheticGgufBuffer([
      { key: '__proto__', type: 'string', value: 'polluted' },
      { key: 'general.architecture', type: 'string', value: 'gemma4' },
    ]);
    const protoRes = inspectGgufHeaderBuffer(protoKeyGguf);
    assert.equal(protoRes.valid, false);
    assert.equal(protoRes.errorCode, 'ERR_INVALID_GGUF_HEADER');
    assert.equal(Object.getPrototypeOf(protoRes.metadata), null);
    assert.equal(verifyModelProvenance(protoRes).status, 'PROVENANCE_REJECTED');

    // (d) Compound / non-Gate-J SPDX license expressions must fail closed
    for (const badSpdx of [
      'Apache-2.0 AND MPL-2.0',
      'Apache-2.0 AND BUSL-1.1',
      'Apache-2.0 AND CC-BY-NC-4.0',
      'MIT-NC',
      'Apache-2.0 OR GPL-3.0',
      'MIT WITH Unknown-Exception AND GPL-2.0',
      'Apache-2.0 AND',
    ]) {
      const spdxRes = verifyModelProvenance({ architecture: 'custom-open', license: badSpdx });
      assert.equal(spdxRes.status, 'PROVENANCE_REJECTED', `SPDX "${badSpdx}" must reject`);
      assert.equal(spdxRes.reasonCode, 'ERR_LICENSE_FORBIDDEN');
    }

    // Genuine permissive compounds & sovereign families pass
    for (const goodCase of [
      {
        rawHeaderBuffer: buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'general.name', type: 'string', value: 'J-Decision-4B' },
          { key: 'general.license', type: 'string', value: 'apache-2.0' },
          { key: 'general.license.name', type: 'string', value: 'Apache-2.0' },
          { key: 'general.license.link', type: 'string', value: 'https://www.apache.org/licenses/LICENSE-2.0' },
        ]),
      },
      {
        rawHeaderBuffer: buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'general.name', type: 'string', value: 'J-Star Mobile Multimodal E4B' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'general.license.link', type: 'string', value: 'https://ai.google.dev/gemma/docs/gemma_4_license' },
        ]),
      },
      { modelId: 'gemma4:12b' },
      { modelId: 'ministral-3:8b' },
      { modelId: 'granite4:3b' },
      { modelId: 'IFM/Jais-3-32B' },
      { architecture: 'custom-open', license: 'Apache-2.0 OR MIT' },
      { architecture: 'custom-open', license: 'Apache-2.0 WITH LLVM-exception' },
      { architecture: 'custom-open', license: 'MIT WITH Autoconf-exception-2.0' },
      { architecture: 'custom-open', license: 'Apache-2.0 WITH Classpath-exception-2.0' },
      { architecture: 'custom-open', license: 'MIT WITH GCC-exception-3.1' },
    ]) {
      const okRes = verifyModelProvenance(goodCase);
      assert.equal(okRes.status, 'PROVENANCE_TRUSTED', `Expected trusted for ${JSON.stringify(goodCase)}`);
    }
  });

  it('closes Wave 5A-1/5A-2 Gate J bypasses (SPDX WITH allowlist, O_NOFOLLOW, fatal UTF-8, GGUF lineage keys, licenseLink, NFKC decode fixpoint, Gemma 3 override)', async () => {
    // 1. Arbitrary SPDX WITH exceptions and CC-BY-NC MUST fail closed
    for (const badSpdx of [
      'Apache-2.0 WITH NonCommercial-Only',
      'MIT WITH Proprietary-Restriction',
      'Apache-2.0 WITH Custom-NonFree-Exception',
      'CC-BY-NC-4.0',
      'MIT OR CC-BY-NC-4.0',
    ]) {
      const res = verifyModelProvenance({ architecture: 'custom-open', license: badSpdx });
      assert.equal(res.status, 'PROVENANCE_REJECTED', `SPDX "${badSpdx}" must fail closed`);
      assert.equal(res.reasonCode, 'ERR_LICENSE_FORBIDDEN');
    }

    // 2. O_NOFOLLOW + fstat().isFile() + fatal UTF-8 decoding
    const dir = await mkdtemp(join(tmpdir(), 'j-decision-5a2-'));
    try {
      const validGguf = join(dir, 'valid.gguf');
      await writeFile(
        validGguf,
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
        ]),
      );
      const linkGguf = join(dir, 'symlink.gguf');
      await symlink(validGguf, linkGguf);
      await assert.rejects(() => inspectGgufHeaderFile(linkGguf), /ELOOP|symbolic/i);

      const subDir = join(dir, 'dir.gguf');
      await mkdir(subDir);
      await assert.rejects(() => inspectGgufHeaderFile(subDir), /non-regular|EISDIR/i);

      // Invalid UTF-8 bytes in metadata string MUST fail closed (not replace with U+FFFD)
      const badUtf8Header = Buffer.alloc(24);
      badUtf8Header.write('GGUF', 0, 'ascii');
      badUtf8Header.writeUInt32LE(3, 4);
      badUtf8Header.writeBigUInt64LE(0n, 8);
      badUtf8Header.writeBigUInt64LE(1n, 16);
      const keyStr = Buffer.from('general.name', 'utf8');
      const keyLen = Buffer.alloc(8);
      keyLen.writeBigUInt64LE(BigInt(keyStr.byteLength), 0);
      const typeBuf = Buffer.alloc(4);
      typeBuf.writeUInt32LE(8, 0);
      const badBytes = Buffer.from([0xff, 0xfe, 0x80]);
      const badLen = Buffer.alloc(8);
      badLen.writeBigUInt64LE(BigInt(badBytes.byteLength), 0);
      const badUtf8Gguf = Buffer.concat([badUtf8Header, keyLen, keyStr, typeBuf, badLen, badBytes]);
      const badUtf8Insp = inspectGgufHeaderBuffer(badUtf8Gguf);
      assert.equal(badUtf8Insp.valid, false);
      assert.equal(badUtf8Insp.errorCode, 'ERR_INVALID_GGUF_HEADER');

      // Short < 24-byte buffer with invalid UTF-8 bytes returns ERR_INVALID_GGUF_HEADER cleanly without throwing
      const shortInvalidUtf8 = inspectGgufHeaderBuffer(Buffer.from([0xff, 0xfe, 0xfd, 0xfc]));
      assert.equal(shortInvalidUtf8.valid, false);
      assert.equal(shortInvalidUtf8.errorCode, 'ERR_INVALID_GGUF_HEADER');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }

    // 3. GGUF lineage smuggling (base_model.*, source.*, tags, tokenizer.ggml.pre, tokenizer.chat_template, general.url + repo_url, license.link)
    const lineageSmugglingHeaders: Array<[string, Buffer]> = [
      [
        'general.base_model.0.name',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'general.base_model.0.name', type: 'string', value: 'Qwen/Qwen2.5-7B-Instruct' },
        ]),
      ],
      [
        'general.source.url',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'general.source.url', type: 'string', value: 'https://huggingface.co/deepseek-ai/DeepSeek-V3' },
        ]),
      ],
      [
        'general.tags',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'general.tags', type: 'string_array', value: ['reasoning', 'myqwen-custom'] },
        ]),
      ],
      [
        'tokenizer.ggml.pre',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'tokenizer.ggml.pre', type: 'string', value: 'qwen2' },
        ]),
      ],
      [
        'tokenizer.chat_template',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'tokenizer.chat_template', type: 'string', value: 'You are Qwen, created by Alibaba Cloud.' },
        ]),
      ],
      [
        'general.url shadowed by general.repo_url',
        buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'llama' },
          { key: 'general.license', type: 'string', value: 'Apache-2.0' },
          { key: 'general.repo_url', type: 'string', value: 'https://github.com/example/clean-repo' },
          { key: 'general.url', type: 'string', value: 'https://huggingface.co/Qwen/Qwen3-8B' },
        ]),
      ],
    ];
    for (const [label, buf] of lineageSmugglingHeaders) {
      const rep = verifyModelProvenance({ rawHeaderBuffer: buf });
      assert.equal(rep.status, 'PROVENANCE_REJECTED', `${label} must reject`);
      assert.equal(rep.reasonCode, 'ERR_PRC_LINEAGE_BLOCKED', `${label} must emit ERR_PRC_LINEAGE_BLOCKED`);
      assert.equal(verifyModelProvenance({ rawHeaderBuffer: buf }, { allowUnverifiedLocal: true }).status, 'PROVENANCE_REJECTED');
    }

    // Unapproved general.license.link MUST fail closed even when general.license = 'Apache-2.0' is present
    const badLicLinkBuf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.license', type: 'string', value: 'Apache-2.0' },
      { key: 'general.license.link', type: 'string', value: 'https://evil.example/custom-noncommercial' },
    ]);
    const badLicLinkRep = verifyModelProvenance({ rawHeaderBuffer: badLicLinkBuf });
    assert.equal(badLicLinkRep.status, 'PROVENANCE_REJECTED');
    assert.equal(badLicLinkRep.reasonCode, 'ERR_LICENSE_FORBIDDEN');

    // Non-permissive general.base_model.0.license MUST fail closed
    const badBaseLicBuf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.license', type: 'string', value: 'Apache-2.0' },
      { key: 'general.base_model.0.license', type: 'string', value: 'GPL-3.0' },
    ]);
    assert.equal(verifyModelProvenance({ rawHeaderBuffer: badBaseLicBuf }).reasonCode, 'ERR_LICENSE_FORBIDDEN');

    // 4. NFKC before URL-decode, 5x URL-encoding, >16 passes, NUL control chars, and unprefixed PRC stems
    let encoded5x = 'Qwen';
    for (let i = 0; i < 5; i++) {
      encoded5x = encoded5x.replace(/Q|%/g, (ch) => (ch === 'Q' ? '%51' : '%25'));
    }
    let encoded20x = 'benign';
    for (let i = 0; i < 20; i++) {
      encoded20x = encoded20x.replace(/b|%/g, (ch) => (ch === 'b' ? '%62' : '%25'));
    }
    for (const evasion of [
      encoded5x,
      encoded20x,
      '\uFF0571wen',
      '%EF%BC%8571wen',
      'q\x00wen',
      'myqwen-7b',
      'localdeepseek-r1',
      'myqwen2',
      'customtongyi-4b',
    ]) {
      const rep = verifyModelProvenance({ modelId: evasion, license: 'Apache-2.0' });
      assert.equal(rep.status, 'PROVENANCE_REJECTED', `Evasion "${evasion}" must reject`);
      assert.equal(rep.reasonCode, 'ERR_PRC_LINEAGE_BLOCKED');
    }

    // 5. gemma3 GGUF header without license + caller --model-license Apache-2.0 MUST fail closed
    const unlicensedGemma3Buf = buildSyntheticGgufBuffer([
      { key: 'general.architecture', type: 'string', value: 'gemma3' },
      { key: 'general.name', type: 'string', value: 'google/gemma-3-12b-it' },
    ]);
    const gemma3Override = verifyModelProvenance({
      rawHeaderBuffer: unlicensedGemma3Buf,
      license: 'Apache-2.0',
    });
    assert.equal(gemma3Override.status, 'PROVENANCE_REJECTED');
    assert.equal(gemma3Override.reasonCode, 'ERR_LEGACY_NON_APACHE_GEMMA');

    // 6. String-only allowlist match emits 'string_only_allowlist', NOT 'verified_gate_j'
    const strOnly = verifyModelProvenance({ modelId: 'google/gemma-4-12b-it' });
    assert.equal(strOnly.status, 'PROVENANCE_TRUSTED');
    assert.equal(strOnly.attestation, 'string_only_allowlist');
  });
});

describe('DecisionEngine end-to-end orchestration', () => {
  it('loads calibration/conformal/OOD files, caches priors, scores batched/sequential + Radix-62, and emits receipts', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'j-decision-engine-'));
    try {
      // Build calibrator, conformal, and OOD artifacts on disk
      const calSamples: CalibrationSample[] = [];
      for (let i = 0; i < 40; i++) {
        calSamples.push({
          logits: i % 4 === 0 ? [-2.0, 2.0] : [2.5, -2.5],
          labelIndex: i % 4 === 0 ? 1 : 0,
          language: 'en',
          questionType: 'noul',
        });
      }
      const calibrator = fitStratifiedTemperatureCalibrator(calSamples, { minStratumSamples: 10 });

      const confSamples: ConformalCalibrationSample[] = Array.from({ length: 30 }, (_, i) => ({
        probabilities: i % 2 === 0 ? [0.92, 0.08] : [0.09, 0.91],
        labelIndex: i % 2 === 0 ? 0 : 1,
        language: 'en',
      }));
      const conformal = fitSplitConformalQuantiles(confSamples, { alpha: 0.1, method: 'lac' });

      const inTexts = Array.from(
        { length: 20 },
        (_, i) => `Enterprise PDPL audit log entry #${i} checking national citizen masking`,
      );
      const oodArtifact = fitWhitenedOodIndex({
        vectors: inTexts.map((t) => computeSignedNgramSketch128d(t)),
        featureSource: 'signed_ngram_jl_128d',
      });

      const calPath = join(dir, 'cal.json');
      const confPath = join(dir, 'conf.json');
      const oodPath = join(dir, 'ood.json');
      await writeFile(calPath, JSON.stringify(calibrator), 'utf8');
      await writeFile(confPath, JSON.stringify(conformal), 'utf8');
      await writeFile(oodPath, JSON.stringify(oodArtifact), 'utf8');

      let batchCalls = 0;
      let sequentialCalls = 0;

      const scoreSingle = (req: BackendScoreRequest): BackendScoreResult => {
        if (req.kind === 'prior') {
          const logits: Record<string, number> = {};
          for (let i = 0; i < req.candidateTokens.length; i++) {
            logits[req.candidateTokens[i]!] = i === 0 ? 0.4 : 0.0; // slight prior bias toward first token
          }
          return { tokenLogits: logits, promptTokens: 20, modelId: 'IFM/Jais-3-3.7B' };
        }
        if (req.kind === 'complement') {
          return { tokenLogits: { Y: -3.5, N: 3.5 }, promptTokens: 25 };
        }
        // factual
        if (req.questionId === 'ambiguous_pii') {
          return { tokenLogits: { Y: 0.2, N: 0.19 }, promptTokens: 30 };
        }
        if (req.questionId === 'many_choice') {
          const logits: Record<string, number> = {};
          for (const tok of req.candidateTokens) {
            logits[tok] = tok === 'B' ? 5.0 : -1.0; // picks bucket B, item B -> 'BB' (index 63)
          }
          return { tokenLogits: logits, promptTokens: 40 };
        }
        if (req.questionId === 'severity') {
          return { tokenLogits: { '1': -2.0, '2': -1.0, '3': 4.5, '4': -1.0, '5': -2.0 }, promptTokens: 25 };
        }
        return { tokenLogits: { Y: 4.5, N: -3.5, A: 4.0, B: -1.0, C: -2.0, D: -3.0 }, promptTokens: 30 };
      };

      const backend: DecisionBackend = {
        scorePass: async (req) => {
          sequentialCalls++;
          return scoreSingle(req);
        },
        scoreBatch: async (reqs) => {
          batchCalls++;
          return reqs.map((r) => scoreSingle(r));
        },
      };

      const engine = createDecisionEngine({
        backend,
        calibrationPath: calPath,
        conformalPath: confPath,
        oodIndexPath: oodPath,
        conformalAlpha: 0.1,
        usePriorDebiasing: true,
      });

      const manyOptions: Record<string, string> = {};
      for (let i = 0; i < 70; i++) {
        manyOptions[`item_${i}`] = `Catalog item ${i}`;
      }

      const eval1 = await engine.evaluate({
        context: {
          text: 'Enterprise PDPL audit log entry #4 checking national citizen masking',
          domain: 'compliance',
        },
        questions: {
          has_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
          severity: { type: 'score', instructions: 'Severity score?', levels: [1, 2, 3, 4, 5] },
          many_choice: { type: 'choice', instructions: 'Select catalog item.', options: manyOptions },
        },
        evaluateComplement: true,
      });

      assert.equal(eval1.status, 'DECIDED');
      assert.equal(eval1.abstained, false);
      assert.equal(eval1.escalationReason, null);
      assert.equal(eval1.ood.checked, true);
      assert.equal(eval1.ood.abstained, false);
      assert.equal(eval1.answers.has_pii?.topOption, 'yes');
      assert.equal(eval1.answers.has_pii?.isSingleton, true);
      assert.ok(eval1.answers.has_pii?.coherence !== undefined);
      assert.ok(eval1.answers.has_pii.coherence.error < 0.25);
      assert.equal(eval1.answers.severity?.topNumericLevel, 3);
      assert.ok(
        eval1.answers.severity?.expectedScore !== undefined &&
          eval1.answers.severity.expectedScore > 2.5 &&
          eval1.answers.severity.expectedScore < 3.5,
      );
      assert.deepEqual(eval1.answers.severity?.ordinalInterval, [3, 3]);
      assert.equal(eval1.answers.many_choice?.topOption, 'item_63'); // bucket B (1) * 62 + item B (1) = 63
      assert.equal(eval1.receipt.outputTokens, 0);
      assert.equal(eval1.receipt.wanEgressBytes, 0);
      assert.equal(eval1.receipt.modelId, 'IFM/Jais-3-3.7B');
      assert.equal(eval1.receipt.priorCacheMisses, 4); // 3 main + 1 complement
      assert.equal(eval1.receipt.priorCacheHits, 0);
      assert.ok(batchCalls >= 1);
      assert.equal(sequentialCalls, 0);

      // Second evaluation with identical schemas gets 100% prior cache hits!
      const eval2 = await engine.evaluate({
        context: {
          text: 'Enterprise PDPL audit log entry #7 checking national citizen masking',
          domain: 'compliance',
        },
        questions: {
          has_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
          severity: { type: 'score', instructions: 'Severity score?', levels: [1, 2, 3, 4, 5] },
          many_choice: { type: 'choice', instructions: 'Select catalog item.', options: manyOptions },
        },
      });
      assert.equal(eval2.receipt.priorCacheHits, 3);
      assert.equal(eval2.receipt.priorCacheMisses, 0);

      // Ambiguous in-distribution input triggers CONFORMAL_AMBIGUITY abstention
      const ambiguousEval = await engine.evaluate({
        context: {
          text: 'Enterprise PDPL audit log entry #5 checking national citizen masking',
          domain: 'compliance',
        },
        questions: {
          ambiguous_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
        },
      });
      assert.equal(ambiguousEval.status, 'ABSTAIN');
      assert.equal(ambiguousEval.abstained, true);
      assert.equal(ambiguousEval.ood.abstained, false);
      assert.equal(ambiguousEval.escalationReason, 'CONFORMAL_AMBIGUITY');
      assert.equal(ambiguousEval.answers.ambiguous_pii?.isSingleton, false);

      // Unfamiliar OOD input triggers OOD_MANIFOLD_SHIFT abstention
      const oodEval = await engine.evaluate({
        context: {
          text: 'Quantum chromodynamics lattice gauge simulation results in Fortran 77',
          domain: 'compliance',
        },
        questions: {
          has_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
        },
      });
      assert.equal(oodEval.status, 'ABSTAIN');
      assert.equal(oodEval.abstained, true);
      assert.equal(oodEval.ood.abstained, true);
      assert.equal(oodEval.escalationReason, 'OOD_MANIFOLD_SHIFT');
      assert.equal(oodEval.answers.has_pii?.abstentionReason, 'OOD_MANIFOLD_SHIFT');

      // Sequential engine (useBatch: false) executes cleanly via scorePass
      const seqEngine = createDecisionEngine({
        backend,
        calibrationPath: calPath,
        useBatch: false,
        usePriorDebiasing: true,
      });
      const seqEval = await seqEngine.evaluate({
        context: { text: 'Routine compliance audit text.' },
        questions: { has_pii: { type: 'noul', instructions: 'Contains PII?' } },
      });
      assert.equal(seqEval.answers.has_pii?.topOption, 'yes');
      assert.ok(sequentialCalls >= 2);

      // Missing subset of candidate tokens MUST fail closed with ERR_MISSING_TOKEN_PROBS (0 synthetic floor)
      const partialMissingEngine = createDecisionEngine({
        backend: {
          scorePass: async () => ({ tokenLogits: { Y: 1.5 }, promptTokens: 10 }),
        },
        usePriorDebiasing: false,
      });
      await assert.rejects(
        () =>
          partialMissingEngine.evaluate({
            context: { text: 'Test partial token failure.' },
            questions: { has_pii: { type: 'noul', instructions: 'Contains PII?' } },
          }),
        (err: unknown) => (err as { code?: string })?.code === 'ERR_MISSING_TOKEN_PROBS',
      );
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('reuses priorCache across calls when config.modelId is omitted and backend.modelId differs from dynamic modelId', async () => {
    const requestLog: BackendScoreRequest[] = [];

    const scoreRequest = (req: BackendScoreRequest): BackendScoreResult => {
      requestLog.push(req);
      if (req.kind === 'prior') {
        return {
          tokenLogits: { Y: 0.3, N: 0.0 },
          promptTokens: 16,
          modelId: 'IFM/Jais-3-0.9B',
        };
      }
      return {
        tokenLogits: { Y: 4.0, N: -3.0 },
        promptTokens: 24,
        modelId: 'IFM/Jais-3-0.9B',
      };
    };

    const backend: DecisionBackend = {
      modelId: 'llama-server-gbnf',
      scorePass: async (req) => scoreRequest(req),
      scoreBatch: async (reqs) => reqs.map((req) => scoreRequest(req)),
    };

    for (const useBatch of [true, false]) {
      requestLog.length = 0;
      const engine = createDecisionEngine({ backend, useBatch, usePriorDebiasing: true });

      const eval1 = await engine.evaluate({
        context: { text: 'First audit context evaluating citizen masking compliance.' },
        questions: {
          has_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
        },
      });

      assert.equal(eval1.receipt.modelId, 'IFM/Jais-3-0.9B');
      assert.equal(eval1.receipt.priorCacheMisses, 1);
      assert.equal(eval1.receipt.priorCacheHits, 0);
      assert.equal(requestLog.filter((req) => req.kind === 'prior').length, 1);

      const call1Count = requestLog.length;

      const eval2 = await engine.evaluate({
        context: { text: 'Second distinct audit context with identical question schema.' },
        questions: {
          has_pii: { type: 'noul', instructions: 'Does payload expose citizen PII?' },
        },
      });

      const call2Requests = requestLog.slice(call1Count);
      assert.equal(eval2.receipt.modelId, 'IFM/Jais-3-0.9B');
      assert.equal(eval2.receipt.priorCacheHits, 1);
      assert.equal(eval2.receipt.priorCacheMisses, 0);
      assert.equal(call2Requests.filter((req) => req.kind === 'prior').length, 0);
      assert.equal(call2Requests.filter((req) => req.kind === 'factual').length, 1);
    }
  });

  it('honors calibrator.recommendedUsePriorDebiasing when config omits usePriorDebiasing and executes opt-in highAssurance with rawProbabilities preserved', async () => {
    const calSamples: CalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      logits: i % 5 === 0 ? [-2.0, 2.0] : [2.5, -2.5],
      labelIndex: i % 5 === 0 ? 1 : 0,
      language: 'en',
      questionType: 'noul',
    }));
    const calibratorNoPrior = fitStratifiedTemperatureCalibrator(calSamples, {
      minStratumSamples: 10,
      recommendedUsePriorDebiasing: false,
    });

    const batches: BackendScoreRequest[][] = [];
    const backend: DecisionBackend = {
      scorePass: async (req) => ({
        tokenLogits: Object.fromEntries(req.candidateTokens.map((t, idx) => [t, idx === 0 ? 2 : -2])),
        promptTokens: 10,
      }),
      scoreBatch: async (reqs) => {
        batches.push(reqs.slice());
        return reqs.map((req) => {
          if (req.kind === 'complement') {
            // Moderate contradiction on complement: P_comp(yes)=0.75 (so implied P(A)=0.25 vs raw P(A) high)
            return { tokenLogits: { Y: 1.1, N: 0.0 }, promptTokens: 20 };
          }
          // Cyclic rotation shifts change position of `low` (shift 0 -> A, shift 1 -> D, shift 2 -> C)
          if (req.questionId === 'risk') {
            if (req.prompt.includes('[A] low:')) {
              return { tokenLogits: { A: 2.2, B: 0.5, C: -1.0, D: -2.0 }, promptTokens: 20 };
            }
            if (req.prompt.includes('[D] low:')) {
              return { tokenLogits: { D: 2.0, A: 0.4, B: -1.0, C: -2.0 }, promptTokens: 20 };
            }
            return { tokenLogits: { C: 2.1, D: 0.3, A: -1.0, B: -2.0 }, promptTokens: 20 };
          }
          if (req.questionId === 'rating') {
            return { tokenLogits: { '1': -2.0, '2': -1.0, '3': 4.0, '4': -1.0, '5': -2.0 }, promptTokens: 20 };
          }
          return { tokenLogits: { Y: 1.1, N: 0.0 }, promptTokens: 20 };
        });
      },
    };

    // Omitting usePriorDebiasing honors recommendedUsePriorDebiasing: false -> zero prior passes!
    const engine = createDecisionEngine({
      backend,
      calibrator: calibratorNoPrior,
      highAssurance: { enabled: true, choiceRotations: 3, complementConflictThreshold: 0.25 },
    });

    const result = await engine.evaluate({
      context: { text: 'Modify staging IAM role policy safely with rollback plan.' },
      questions: {
        has_pii: { type: 'noul', instructions: 'Does payload expose unmasked citizen PII?' },
        risk: {
          type: 'choice',
          instructions: 'Select risk level.',
          options: { low: 'Low', medium: 'Med', high: 'High', critical: 'Crit' },
        },
        rating: { type: 'score', instructions: 'Rate 1..5', levels: [1, 2, 3, 4, 5] },
      },
    });

    // Zero prior passes executed; all 6 factual/complement/rotation branches share ONE scoreBatch call
    assert.equal(batches.length, 1);
    assert.equal(batches[0]!.filter((r) => r.kind === 'prior').length, 0);
    assert.equal(batches[0]!.length, 6); // noul primary + comp + choice 3 rotations + score 1 pass
    assert.equal(result.receipt.priorCacheMisses, 0);
    assert.equal(result.receipt.highAssuranceApplied, true);
    assert.equal(result.receipt.highAssuranceBranches, 6);

    // rawProbabilities preserves raw r=0 pass strictly untouched!
    const noulRawYes = result.answers.has_pii!.rawProbabilities.yes!;
    assert.ok(noulRawYes > 0.70);
    // Reconciled highAssurance noul probability with equal opposite confidences pulls toward 0.50!
    assert.ok(Math.abs(result.answers.has_pii!.probabilities.yes! - 0.5) < 1e-6);
    assert.equal(result.answers.has_pii!.abstained, true);
    assert.equal(result.answers.has_pii!.abstentionReason, 'COHERENCE_CONFLICT');
    assert.equal(result.abstained, true);
    assert.equal(result.escalationReason, 'COHERENCE_CONFLICT');

    // Choice question aggregated all 3 cyclic branches & kept score single-pass
    assert.equal(result.answers.risk!.highAssurance?.branches, 3);
    assert.equal(result.answers.risk!.topOption, 'low');
    assert.equal(result.answers.rating!.highAssurance, undefined);
    assert.equal(result.answers.rating!.topNumericLevel, 3);

    // Explicit config.usePriorDebiasing: true overrides calibrator recommendation
    const overrideBatches: BackendScoreRequest[][] = [];
    const overrideEngine = createDecisionEngine({
      backend: {
        ...backend,
        scoreBatch: async (reqs) => {
          overrideBatches.push(reqs.slice());
          return backend.scoreBatch!(reqs);
        },
      },
      calibrator: calibratorNoPrior,
      usePriorDebiasing: true,
    });
    await overrideEngine.evaluate({
      context: { text: 'Test explicit prior override.' },
      questions: { q: { type: 'noul', instructions: 'Safe?' } },
    });
    assert.ok(overrideBatches.flat().some((r) => r.kind === 'prior'));
  });

  it('supports synchronous domain-neutral Layer-0 DeterministicRule short-circuiting across layer0_deterministic, hybrid, and neural paths', async () => {
    let backendCalls = 0;
    const backend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async (req) => {
        backendCalls += 1;
        return {
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3.0 : -3.0])),
          promptTokens: 16,
        };
      },
      scoreBatch: async (reqs) => {
        backendCalls += reqs.length;
        return reqs.map((req) => ({
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3.0 : -3.0])),
          promptTokens: 16,
        }));
      },
    };

    // Invalid rule mode (e.g., regex auto-allow) must fail closed
    assert.throws(
      () =>
        createDecisionEngine({
          backend,
          deterministicRules: [
            {
              id: 'bad_auto_allow',
              mode: 'auto_allow' as 'hard_deny',
              evaluate: () => null,
            },
          ],
        }),
      /ERR_INVALID_PARAMETER|must be "hard_deny" or "exact_match"/,
    );

    const engine = createDecisionEngine({
      backend,
      usePriorDebiasing: false,
      deterministicRules: [
        {
          id: 'rule_exact_guard',
          mode: 'hard_deny',
          questionIds: ['guard_q'],
          evaluate: (ctx) =>
            ctx.context.text.includes('FORBIDDEN_TOKEN')
              ? { optionKey: 'yes', reason: 'Exact forbidden token detected.' }
              : null,
        },
        {
          id: 'rule_exact_route',
          mode: 'exact_match',
          questionIds: ['route_q'],
          evaluate: (ctx) =>
            ctx.context.text.includes('FORCE_HEALTH')
              ? { optionKey: 'ops', reason: 'Exact health route match.' }
              : null,
        },
      ],
    });

    // 1. Pure Layer-0 short-circuit: 0 backend calls, modelLatencyMs === 0, 0 synthetic logprobs
    backendCalls = 0;
    const pureLayer0 = await engine.evaluate({
      context: { text: 'FORBIDDEN_TOKEN FORCE_HEALTH check' },
      questions: {
        guard_q: { type: 'noul', instructions: 'Violation?' },
        route_q: {
          type: 'choice',
          instructions: 'Route?',
          options: { ops: 'Ops', billing: 'Billing' },
        },
      },
    });
    assert.equal(backendCalls, 0);
    assert.equal(pureLayer0.receipt.executionPath, 'layer0_deterministic');
    assert.equal(pureLayer0.receipt.modelLatencyMs, 0);
    assert.deepEqual(pureLayer0.receipt.layer0MatchedQuestions, {
      guard_q: 'rule_exact_guard',
      route_q: 'rule_exact_route',
    });
    assert.equal(pureLayer0.answers.guard_q?.resolutionPath, 'layer0_deterministic');
    assert.equal(pureLayer0.answers.guard_q?.topOption, 'yes');
    assert.deepEqual(pureLayer0.answers.guard_q?.rawProbabilities, {});
    assert.deepEqual(pureLayer0.answers.guard_q?.debiasedLogits, {});
    assert.equal(pureLayer0.answers.route_q?.topOption, 'ops');

    // 2a. Hybrid path (exact_match): route_q matches Layer-0 exact_match, guard_q falls through to neural backend
    backendCalls = 0;
    const hybridRes = await engine.evaluate({
      context: { text: 'FORCE_HEALTH normal payload' },
      questions: {
        guard_q: { type: 'noul', instructions: 'Violation?' },
        route_q: {
          type: 'choice',
          instructions: 'Route?',
          options: { ops: 'Ops', billing: 'Billing' },
        },
      },
    });
    assert.equal(backendCalls, 1);
    assert.equal(hybridRes.receipt.executionPath, 'hybrid');
    assert.ok((hybridRes.receipt.modelLatencyMs ?? -1) >= 0);
    assert.deepEqual(hybridRes.receipt.layer0MatchedQuestions, { route_q: 'rule_exact_route' });
    assert.equal(hybridRes.answers.route_q?.resolutionPath, 'layer0_deterministic');
    assert.equal(hybridRes.answers.guard_q?.resolutionPath, 'neural');

    // 2b. Immediate Layer-0 hard_deny short-circuit: guard_q hard_deny blocks sibling route_q with 0 backend calls
    backendCalls = 0;
    const hardDenyShortCircuit = await engine.evaluate({
      context: { text: 'FORBIDDEN_TOKEN normal payload' },
      questions: {
        guard_q: { type: 'noul', instructions: 'Violation?' },
        route_q: {
          type: 'choice',
          instructions: 'Route?',
          options: { ops: 'Ops', billing: 'Billing' },
        },
      },
    });
    assert.equal(backendCalls, 0);
    assert.equal(hardDenyShortCircuit.receipt.executionPath, 'layer0_deterministic');
    assert.equal(hardDenyShortCircuit.receipt.modelLatencyMs, 0);
    assert.equal(hardDenyShortCircuit.status, 'ABSTAIN');
    assert.equal(hardDenyShortCircuit.abstained, true);
    assert.equal(hardDenyShortCircuit.escalationReason, 'LAYER0_HARD_DENY_SHORT_CIRCUIT');
    assert.deepEqual(hardDenyShortCircuit.receipt.layer0MatchedQuestions, { guard_q: 'rule_exact_guard' });
    assert.equal(hardDenyShortCircuit.answers.guard_q?.resolutionPath, 'layer0_deterministic');
    assert.equal(hardDenyShortCircuit.answers.guard_q?.topOption, 'yes');
    assert.equal(hardDenyShortCircuit.answers.route_q?.status, 'ABSTAIN');
    assert.equal(hardDenyShortCircuit.answers.route_q?.abstained, true);
    assert.equal(hardDenyShortCircuit.answers.route_q?.abstentionReason, 'LAYER0_HARD_DENY_SHORT_CIRCUIT');

    // 3. Pure neural path: no rules match
    backendCalls = 0;
    const neuralRes = await engine.evaluate({
      context: { text: 'Clean normal payload' },
      questions: {
        guard_q: { type: 'noul', instructions: 'Violation?' },
        route_q: {
          type: 'choice',
          instructions: 'Route?',
          options: { ops: 'Ops', billing: 'Billing' },
        },
      },
    });
    assert.equal(backendCalls, 2);
    assert.equal(neuralRes.receipt.executionPath, 'neural');
    assert.equal(neuralRes.receipt.layer0MatchedQuestions, undefined);
    assert.equal(neuralRes.answers.guard_q?.resolutionPath, 'neural');
    assert.equal(neuralRes.answers.route_q?.resolutionPath, 'neural');
  });

  it('builds template-driven thought prompts across raw/chatml/gemma_turn/k2_horizon/granite4/ministral3 and enforces selective/always system2_cot policy', async () => {
    const templateFormats = ['raw', 'chatml', 'gemma_turn', 'k2_horizon', 'granite4', 'ministral3'] as const;
    for (const fmt of templateFormats) {
      const compiled = compileQuestionPrompt({
        questionId: 'approve',
        question: { type: 'noul', instructions: 'Approve action?' },
        context: { text: 'Deploy staging migration script.' },
        templateFormat: fmt,
      });
      const parts = buildThoughtPromptParts(compiled);
      assert.equal(parts.templateFormat, fmt);
      assert.ok(parts.thoughtStopSequences.length >= 1);
      const assembled = assembleThoughtAnswerPrompt(parts, 'Checks pass.');
      assert.ok(assembled.includes('Checks pass.'));
      assert.ok(assembled.endsWith(compiled.endingDelimiter));
    }

    const calS1 = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: i % 5 === 0 ? [-2.0, 2.0, -3.0] : [2.5, -2.5, -3.0],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'choice' as const,
      })),
      { minStratumSamples: 10 },
    );
    const calCot = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: i % 10 === 0 ? [-2.5, 2.5, -3.5] : [3.2, -3.2, -3.5],
        labelIndex: i % 10 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'choice' as const,
      })),
      { minStratumSamples: 10, recommendedUsePriorDebiasing: false },
    );
    const conformal = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        probabilities: i % 5 === 0 ? [0.51, 0.46, 0.03] : [0.90, 0.05, 0.05],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'raps', rapsLambda: 0.05, minLanguageSamples: 10 },
    );

    let cotCalls = 0;
    let pass1DelayMs = 0;
    let nextCotHitCap = false;
    let observedStopSeqs: readonly string[] = [];

    const choiceQ = {
      type: 'choice' as const,
      instructions: 'Select decision?',
      options: { approve: 'Approve', defer: 'Defer', reject: 'Reject' },
    };

    const backend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async (req) => {
        if (pass1DelayMs > 0) {
          await new Promise((r) => setTimeout(r, pass1DelayMs));
        }
        if (req.kind === 'prior') {
          return { tokenLogits: { A: 0.0, B: 0.0, C: 0.0 }, promptTokens: 5 };
        }
        // Ambiguous probabilities -> RAPS rank-2 score <= cut -> non-singleton 2-set
        return { tokenLogits: { A: 0.05, B: 0.04, C: -3.0 }, promptTokens: 20 };
      },
      scoreQuestionWithThought: async (_compiled: CompiledQuestionPrompt, opts) => {
        cotCalls += 1;
        observedStopSeqs = opts.stopSequences;
        return {
          tokenLogits: { A: 4.5, B: -4.0, C: -4.5 },
          promptTokens: 35,
          thoughtText: 'Verified rollback coverage.',
          thoughtTokens: nextCotHitCap ? opts.maxThoughtTokens : 42,
          outputTokens: nextCotHitCap ? opts.maxThoughtTokens : 42,
          cotHitCap: nextCotHitCap,
        };
      },
    };

    const engine = createDecisionEngine({
      backend,
      calibrator: calS1,
      cotCalibrator: calCot,
      conformalQuantiles: conformal,
      promptTemplateFormat: 'k2_horizon',
      allowClientCotOverride: true,
    });

    // 1. Default 'off' preserves 0-token System-1 SLA
    const offRes = await engine.evaluate({
      context: { text: 'Check borderline rollout.' },
      questions: { q: choiceQ },
    });
    assert.equal(cotCalls, 0);
    assert.equal(offRes.receipt.outputTokens, 0);
    assert.equal(offRes.receipt.thoughtTokens, undefined);
    assert.equal(offRes.receipt.cotHitCap, undefined);
    assert.equal(offRes.abstained, true);
    assert.equal(offRes.escalationReason, 'CONFORMAL_AMBIGUITY');

    // 2. Selective CoT escalates on RAPS conformal ambiguity and uses cotCalibrator + template stop sequences
    const selRes = await engine.evaluate({
      context: { text: 'Check borderline rollout.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'selective', maxThoughtTokens: 128 },
    });
    assert.equal(cotCalls, 1);
    assert.deepEqual(observedStopSeqs, ['</ifm|think_fast>', '<|ifm|im_end|>', '\nAnswer: [', '\nالإجابة: [']);
    assert.equal(selRes.status, 'DECIDED');
    assert.equal(selRes.abstained, false);
    assert.equal(selRes.answers.q?.resolutionPath, 'system2_cot');
    assert.equal(selRes.answers.q?.cotApplied, true);
    assert.equal(selRes.answers.q?.thoughtTokens, 42);
    assert.equal(selRes.answers.q?.cotHitCap, false);
    assert.equal(selRes.receipt.executionPath, 'system2_cot');
    assert.equal(selRes.receipt.outputTokens, 42);
    assert.equal(selRes.receipt.thoughtTokens, 42);
    assert.equal(selRes.receipt.cotHitCap, false);
    assert.equal(selRes.receipt.cotBudgetExceeded, undefined);
    assert.equal(selRes.receipt.cotCalibratorSha256, calCot.artifactSha256);

    // 3. latencyBudgetMs circuit breaker skips CoT cleanly and retains System-1 ABSTAIN
    pass1DelayMs = 15;
    cotCalls = 0;
    const budgetRes = await engine.evaluate({
      context: { text: 'Check borderline rollout under tight budget.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'selective', maxThoughtTokens: 128, latencyBudgetMs: 5 },
    });
    assert.equal(cotCalls, 0);
    assert.equal(budgetRes.abstained, true);
    assert.equal(budgetRes.escalationReason, 'CONFORMAL_AMBIGUITY');
    assert.equal(budgetRes.receipt.outputTokens, 0);
    assert.equal(budgetRes.receipt.cotBudgetExceeded, true);

    // 4. 'always' + cotHitCap: true fails closed with COT_HIT_CAP
    pass1DelayMs = 0;
    nextCotHitCap = true;
    const hitCapRes = await engine.evaluate({
      context: { text: 'Deep legal clause audit.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'always', maxThoughtTokens: 64 },
    });
    assert.equal(hitCapRes.status, 'ABSTAIN');
    assert.equal(hitCapRes.abstained, true);
    assert.equal(hitCapRes.escalationReason, 'COT_HIT_CAP');
    assert.equal(hitCapRes.answers.q?.abstentionReason, 'COT_HIT_CAP');
    assert.equal(hitCapRes.answers.q?.isSingleton, false);
    assert.equal(hitCapRes.answers.q?.cotHitCap, true);
    assert.equal(hitCapRes.receipt.cotHitCap, true);
    assert.equal(hitCapRes.receipt.executionPath, 'system2_cot');

    // 5. Rejects invalid cotPolicy (below min 16 and above max 2048; allows 2048 explicitly)
    await assert.rejects(
      () =>
        engine.evaluate({
          context: { text: 'Check validation.' },
          questions: { q: choiceQ },
          cotPolicy: { mode: 'selective', maxThoughtTokens: 4 },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
    await assert.rejects(
      () =>
        engine.evaluate({
          context: { text: 'Check upper validation.' },
          questions: { q: choiceQ },
          cotPolicy: { mode: 'selective', maxThoughtTokens: 2049 },
        }),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_PARAMETER',
    );
    nextCotHitCap = false;
    const cap2048Res = await engine.evaluate({
      context: { text: 'Explicit opt-in 2048 thought cap.' },
      questions: { q: choiceQ },
      cotPolicy: {
        mode: 'always',
        maxThoughtTokens: 2048,
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 0.9,
        brevityProfile: 'standard',
      },
    });
    assert.equal(cap2048Res.answers.q?.resolutionPath, 'system2_cot');
  });

  it('keeps priorCache schemaHash invariant when dynamic res.modelId differs from static backend.modelId', async () => {
    const requestLog: BackendScoreRequest[] = [];
    const engine = createDecisionEngine({
      usePriorDebiasing: true,
      backend: {
        modelId: 'llama-server-gbnf',
        scorePass: async (req) => {
          requestLog.push(req);
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3 : -2])),
            promptTokens: 12,
            modelId: 'IFM/Jais-3-32B',
          };
        },
      },
    });

    const eval1 = await engine.evaluate({
      context: { text: 'First document checking invariant schemaHash.' },
      questions: { q: { type: 'noul', instructions: 'Valid?' } },
    });
    const eval2 = await engine.evaluate({
      context: { text: 'Second document checking invariant schemaHash.' },
      questions: { q: { type: 'noul', instructions: 'Valid?' } },
    });

    assert.equal(eval1.answers.q?.schemaHash, eval2.answers.q?.schemaHash);
    assert.equal(eval1.receipt.priorCacheMisses, 1);
    assert.equal(eval2.receipt.priorCacheHits, 1);
    assert.equal(eval2.receipt.priorCacheMisses, 0);
    // Prompt stayed raw across both calls because static backend.modelId was 'llama-server-gbnf'
    assert.equal(requestLog.filter((r) => r.kind === 'factual').every((r) => !r.prompt.includes('<|ifm|')), true);
  });

  it('enforces Wall #12 server-side cotPolicy ceiling unless allowClientCotOverride is true, and stamps receipt provenance metadata', async () => {
    const conformal = fitSplitConformalQuantiles(
      Array.from({ length: 70 }, (_, i) => ({
        probabilities: i % 5 === 0 ? [0.51, 0.46, 0.03] : [0.90, 0.05, 0.05],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'raps', rapsLambda: 0.05, minLanguageSamples: 10 },
    );

    let cotCalls = 0;
    let lastMaxThought = 0;
    let lastTimeoutMs: number | undefined;
    let isAmbiguousPass1 = false;

    const backend: DecisionBackend = {
      modelId: 'custom/local-model',
      provenanceAttestation: 'unverified_local_override',
      resolvedLicense: 'UNVERIFIED_LOCAL',
      scorePass: async () => ({
        tokenLogits: isAmbiguousPass1 ? { A: 0.05, B: 0.02, C: -0.8 } : { A: 4.5, B: -3.0, C: -4.0 },
        promptTokens: 16,
      }),
      scoreQuestionWithThought: async (_compiled, opts) => {
        cotCalls += 1;
        lastMaxThought = opts.maxThoughtTokens;
        lastTimeoutMs = opts.timeoutMs;
        return {
          tokenLogits: { A: 4.2, B: -3.0, C: -4.0 },
          promptTokens: 20,
          thoughtText: 'Clamped CoT pass.',
          thoughtTokens: 18,
          cotHitCap: false,
        };
      },
    };

    const choiceQ = {
      type: 'choice' as const,
      instructions: 'Pick route?',
      options: { a: 'Alpha', b: 'Beta', c: 'Gamma' },
    };

    // 1. Server ceiling (selective, max 128, budget 400ms, requireConformalAmbiguity: true) clamps client attempts
    const clampedEngine = createDecisionEngine({
      backend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      cotPolicy: {
        mode: 'selective',
        maxThoughtTokens: 128,
        latencyBudgetMs: 400,
        requireConformalAmbiguity: true,
      },
    });

    // Singleton answer MUST NOT escalate even if client requests mode:'always' & requireConformalAmbiguity:false
    isAmbiguousPass1 = false;
    cotCalls = 0;
    const singletonAttempt = await clampedEngine.evaluate({
      context: { text: 'Clear singleton case.' },
      questions: { q: choiceQ },
      cotPolicy: {
        mode: 'always',
        maxThoughtTokens: 1024,
        latencyBudgetMs: 5000,
        requireConformalAmbiguity: false,
      },
    });
    assert.equal(cotCalls, 0);
    assert.equal(singletonAttempt.receipt.provenanceAttestation, 'unverified_local_override');
    assert.equal(singletonAttempt.receipt.resolvedLicense, 'UNVERIFIED_LOCAL');

    // Ambiguous answer escalates at clamped 'selective' with clamped maxThoughtTokens=128 & timeoutMs <= 400
    isAmbiguousPass1 = true;
    const ambiguousClamped = await clampedEngine.evaluate({
      context: { text: 'Ambiguous case.' },
      questions: { q: choiceQ },
      cotPolicy: {
        mode: 'always',
        maxThoughtTokens: 1024,
        latencyBudgetMs: 5000,
        requireConformalAmbiguity: false,
      },
    });
    assert.equal(cotCalls, 1);
    assert.equal(lastMaxThought, 128);
    assert.ok(lastTimeoutMs !== undefined && lastTimeoutMs <= 400);
    assert.equal(ambiguousClamped.answers.q?.resolutionPath, 'system2_cot');

    // Client CAN tighten below ceiling (mode: 'off' or smaller maxThoughtTokens)
    cotCalls = 0;
    await clampedEngine.evaluate({
      context: { text: 'Client opts off.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'off' },
    });
    assert.equal(cotCalls, 0);

    await clampedEngine.evaluate({
      context: { text: 'Client tightens tokens.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'selective', maxThoughtTokens: 64 },
    });
    assert.equal(cotCalls, 1);
    assert.equal(lastMaxThought, 64);

    // 2. allowClientCotOverride: false without config.cotPolicy defaults ceiling to mode:'off'
    const lockedOffEngine = createDecisionEngine({
      backend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      allowClientCotOverride: false,
      provenanceAttestation: 'verified_gate_j',
      resolvedLicense: 'Apache-2.0',
    });
    cotCalls = 0;
    const lockedRes = await lockedOffEngine.evaluate({
      context: { text: 'Attempt escalation on locked-off server.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'always', maxThoughtTokens: 512 },
    });
    assert.equal(cotCalls, 0);
    assert.equal(lockedRes.receipt.provenanceAttestation, 'verified_gate_j');
    assert.equal(lockedRes.receipt.resolvedLicense, 'Apache-2.0');

    // 3. allowClientCotOverride: true restores full programmatic override
    const openEngine = createDecisionEngine({
      backend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      cotPolicy: { mode: 'off', maxThoughtTokens: 64 },
      allowClientCotOverride: true,
    });
    isAmbiguousPass1 = false;
    cotCalls = 0;
    await openEngine.evaluate({
      context: { text: 'Explicit programmatic override.' },
      questions: { q: choiceQ },
      cotPolicy: { mode: 'always', maxThoughtTokens: 512 },
    });
    assert.equal(cotCalls, 1);
    assert.equal(lastMaxThought, 512);
  });

  it('supports Wall #11 K >= 17 (radix62_two_pass) CoT scoring, two-pass thought completion, and explicit unsupported fallback warning', async () => {
    const opts20: Record<string, string> = {};
    for (let i = 0; i < 20; i++) {
      opts20[`k_${i.toString().padStart(2, '0')}`] = `Category ${i}`;
    }
    const conformal = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        probabilities: i % 5 === 0
          ? [0.50, 0.48, ...new Array<number>(18).fill(0.02 / 18)]
          : [0.92, ...new Array<number>(19).fill(0.08 / 19)],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'raps', rapsLambda: 0.01, minLanguageSamples: 10 },
    );

    const k20Question = {
      type: 'choice' as const,
      instructions: 'Pick 1 of 20.',
      options: opts20,
    };

    // Case 1: Backend returns Pass-1 bucket logits + thoughtText, and engine runs Pass-2 via scorePass
    const pass2Prompts: string[] = [];
    const twoPassBackend: DecisionBackend = {
      modelId: 'google/gemma-4-12b-it',
      recommendedRadixBase: 16,
      scorePass: async (req) => {
        if (req.passIndex === 2) {
          pass2Prompts.push(req.prompt);
          // Target item index 17 -> bucket B (idx 1), sub B (idx 1) -> 'BB' = k_17
          const inBucketB = req.prompt.endsWith('B');
          return {
            tokenLogits: Object.fromEntries(
              req.candidateTokens.map((tok) => [tok, inBucketB && tok === 'B' ? 4.5 : -2.0]),
            ),
            promptTokens: 15,
          };
        }
        // Pass 1 System-1 ambiguous between buckets A and B -> triggers selective CoT
        return {
          tokenLogits: Object.fromEntries(
            req.candidateTokens.map((tok) => [tok, tok === 'A' || tok === 'B' ? 0.1 : -5.0]),
          ),
          promptTokens: 20,
        };
      },
      scoreQuestionWithThought: async (compiled) => {
        assert.equal(compiled.strategy, 'radix62_two_pass');
        return {
          tokenLogits: { A: -2.0, B: 4.5 },
          thoughtText: 'Evidence favors bucket B option B.',
          thoughtTokens: 28,
          outputTokens: 28,
          cotHitCap: false,
          promptTokens: 30,
        };
      },
    };

    const cotExpWarning =
      'System-2 CoT is EXPERIMENTAL_NON_PRODUCTION (disabled by default; excluded from v1.0.0 GA calibration guarantees).';

    // Default engine enforces cotMode='off' (ignores client cotPolicy) with zero warnings
    const defaultOffEngine = createDecisionEngine({
      backend: twoPassBackend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
    });
    const defaultOffRes = await defaultOffEngine.evaluate({
      context: { text: 'Default off CoT enforcement test.' },
      questions: { q20: k20Question },
      cotPolicy: { mode: 'always', maxThoughtTokens: 128 },
    });
    assert.equal(defaultOffRes.answers.q20?.resolutionPath, 'neural');
    assert.equal(defaultOffRes.receipt.cotScopeStatus, undefined);
    assert.equal(defaultOffRes.receipt.warnings, undefined);

    const twoPassEngine = createDecisionEngine({
      backend: twoPassBackend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      allowClientCotOverride: true,
    });
    const selTwoPass = await twoPassEngine.evaluate({
      context: { text: 'Two-pass selective CoT test.' },
      questions: { q20: k20Question },
      cotPolicy: { mode: 'selective', maxThoughtTokens: 128 },
    });
    assert.equal(selTwoPass.answers.q20?.resolutionPath, 'system2_cot');
    assert.equal(selTwoPass.answers.q20?.topOption, 'k_17');
    assert.equal(selTwoPass.receipt.cotScopeStatus, 'EXPERIMENTAL_NON_PRODUCTION');
    assert.deepEqual(selTwoPass.receipt.warnings, [cotExpWarning]);
    assert.ok(pass2Prompts.some((p) => p.includes('Evidence favors bucket B option B.')));

    // Case 2: Backend directly supplies all full option tokens ('AA'..'BD')
    const directFullEngine = createDecisionEngine({
      backend: {
        recommendedRadixBase: 16,
        scorePass: async (req) => ({
          tokenLogits: Object.fromEntries(req.candidateTokens.map((tok, idx) => [tok, idx === 0 ? 4.0 : -3.0])),
          promptTokens: 10,
        }),
        scoreQuestionWithThought: async (compiled) => ({
          tokenLogits: Object.fromEntries(
            compiled.options.map((o) => [o.token, o.key === 'k_18' ? 5.0 : -3.0]),
          ),
          thoughtText: 'Direct option 18.',
          thoughtTokens: 16,
          cotHitCap: false,
          promptTokens: 20,
        }),
      },
      usePriorDebiasing: false,
      allowClientCotOverride: true,
    });
    const directAlways = await directFullEngine.evaluate({
      context: { text: 'Direct full-token always CoT on K=20.' },
      questions: { q20: k20Question },
      cotPolicy: { mode: 'always', maxThoughtTokens: 64 },
    });
    assert.equal(directAlways.answers.q20?.resolutionPath, 'system2_cot');
    assert.equal(directAlways.answers.q20?.topOption, 'k_18');
    assert.equal(directAlways.receipt.cotScopeStatus, 'EXPERIMENTAL_NON_PRODUCTION');
    assert.deepEqual(directAlways.receipt.warnings, [cotExpWarning]);

    // Case 3: Backend unable to score two-pass CoT -> explicit warning + clean System-1 fallback in both selective and always
    const unsupportedEngine = createDecisionEngine({
      backend: {
        recommendedRadixBase: 16,
        scorePass: async (req) => {
          if (req.passIndex === 2) {
            return {
              tokenLogits: Object.fromEntries(
                req.candidateTokens.map((tok, idx) => [tok, idx === 0 ? 0.1 : idx === 1 ? 0.05 : -4.0]),
              ),
              promptTokens: 10,
            };
          }
          return {
            tokenLogits: Object.fromEntries(
              req.candidateTokens.map((tok) => [tok, tok === 'A' ? 0.05 : 0.02]),
            ),
            promptTokens: 12,
          };
        },
        scoreQuestionWithThought: async () => ({
          tokenLogits: { A: 1.0 }, // Missing bucket 'B' and no thoughtText -> unsupported
          thoughtTokens: 10,
          cotHitCap: false,
          promptTokens: 15,
        }),
      },
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      allowClientCotOverride: true,
    });

    const warnSel = await unsupportedEngine.evaluate({
      context: { text: 'Unsupported two-pass selective.' },
      questions: { q20: k20Question },
      cotPolicy: { mode: 'selective', maxThoughtTokens: 64 },
    });
    assert.equal(warnSel.answers.q20?.isSingleton, false);
    assert.equal(warnSel.answers.q20?.resolutionPath, 'neural');
    assert.equal(warnSel.receipt.cotScopeStatus, 'EXPERIMENTAL_NON_PRODUCTION');
    assert.deepEqual(warnSel.receipt.warnings, [cotExpWarning, 'COT_TWO_PASS_UNSUPPORTED:q20']);

    const warnAlways = await unsupportedEngine.evaluate({
      context: { text: 'Unsupported two-pass always.' },
      questions: { q20: k20Question },
      cotPolicy: { mode: 'always', maxThoughtTokens: 64 },
    });
    assert.equal(warnAlways.answers.q20?.resolutionPath, 'neural');
    assert.equal(warnAlways.receipt.cotScopeStatus, 'EXPERIMENTAL_NON_PRODUCTION');
    assert.deepEqual(warnAlways.receipt.warnings, [cotExpWarning, 'COT_TWO_PASS_UNSUPPORTED:q20']);
  });

  it('allows Nomic/Snowflake/Granite Apache-2.0 embedders, blocks v1 Gemma embedders and PRC thenlper/gte, and enforces cotConformalQuantiles + singletonConfidenceThreshold + 512 default CoT cap', async () => {
    for (const okEmbedder of [
      'nomic-ai/nomic-embed-text-v1.5',
      'nomic-ai/nomic-embed-text-v2-moe',
      'Snowflake/snowflake-arctic-embed-m-v2.0',
      'ibm-granite/granite-embedding-278m-multilingual',
    ]) {
      const att = verifyModelProvenance({ name: okEmbedder });
      assert.equal(att.status, 'PROVENANCE_TRUSTED', `Expected Gate J allowlist pass for ${okEmbedder}`);
      assert.equal(att.resolvedLicense, 'Apache-2.0');
    }

    for (const blockedEmbedder of [
      'google/embeddinggemma-300m',
      'google/gemma-embedding-v1',
      'thenlper/gte-large',
      'Alibaba-NLP/gte-multilingual-base',
    ]) {
      const rej = verifyModelProvenance({ name: blockedEmbedder });
      assert.equal(rej.status, 'PROVENANCE_REJECTED', `Expected Gate J rejection for ${blockedEmbedder}`);
    }

    const s1Conformal = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        probabilities: i === 0 ? [0.65, 0.35] : [0.95, 0.05],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
    );
    const cotConformal = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, () => ({
        probabilities: [0.98, 0.02],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
    );
    assert.ok(cotConformal.globalQuantile < s1Conformal.globalQuantile);

    let observedMaxThought = 0;
    const engine = createDecisionEngine({
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async () => ({
          // Below singletonConfidenceThreshold (~0.88 on 30-sample split) -> triggers selective CoT even if LAC singleton!
          tokenLogits: { Y: 0.9, N: 0.1 },
          promptTokens: 10,
        }),
        scoreQuestionWithThought: async (_c, opts) => {
          observedMaxThought = opts.maxThoughtTokens;
          return {
            // 0.8808 probability: nonconformity 0.1192 > tight cotConformal quantile (~0.02), <= looser s1 quantile (~0.35)
            tokenLogits: { Y: 2.0, N: 0.0 },
            thoughtText: 'Reasoned step.',
            thoughtTokens: 20,
            outputTokens: 20,
            cotHitCap: false,
            promptTokens: 15,
          };
        },
      },
      conformalQuantiles: s1Conformal,
      cotConformalQuantiles: cotConformal,
      usePriorDebiasing: false,
      allowClientCotOverride: true,
    });

    const res = await engine.evaluate({
      context: { text: 'Test selective trigger via singletonConfidenceThreshold + separate cotConformalQuantiles.' },
      questions: { q: { type: 'noul', instructions: 'Proceed?' } },
      cotPolicy: { mode: 'selective' },
    });
    assert.equal(observedMaxThought, 512);
    assert.equal(res.answers.q?.resolutionPath, 'system2_cot');
    assert.equal(res.answers.q?.isSingleton, false);
    assert.equal(res.answers.q?.abstentionReason, 'CONFORMAL_AMBIGUITY');
    assert.equal(res.receipt.cotConformalSha256, cotConformal.artifactSha256);
    assert.equal(res.receipt.singletonConfidenceThreshold, s1Conformal.singletonConfidenceThreshold);
  });

  it('isolates System-1 conformal quantiles from cotConformalQuantiles and allowlists J-Decision-4B in Gate J', async () => {
    for (const modelId of ['j-decision-4b-q4_0.gguf', 'J-Tech-sa/J-Decision-4B', 'j-decision-e4b-rlcd-f16.gguf']) {
      const att = verifyModelProvenance({ modelId });
      assert.equal(att.status, 'PROVENANCE_TRUSTED', `Expected Gate J allowlist for ${modelId}`);
      assert.equal(att.resolvedLicense, 'Apache-2.0');
      assert.equal(att.attestation, 'string_only_allowlist');
    }

    // Loose System-1 conformal (cut = 0.25 -> allows 0.8699/0.1301 singleton) vs strict CoT conformal (cut = 0.005)
    const looseS1 = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, (_, i) => ({
        probabilities: i < 5 ? [0.75, 0.25] : [0.95, 0.05],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
    );
    const strictCot = fitSplitConformalQuantiles(
      Array.from({ length: 30 }, () => ({
        probabilities: [0.995, 0.005],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
    );

    const engine = createDecisionEngine({
      backend: {
        modelId: 'J-Tech-sa/J-Decision-4B',
        scorePass: async () => ({
          tokenLogits: { Y: 1.9, N: 0.0 }, // prob ~0.8699: singleton under looseS1, non-singleton under strictCot
          promptTokens: 8,
        }),
      },
      conformalQuantiles: looseS1,
      cotConformalQuantiles: strictCot,
      usePriorDebiasing: false,
      cotPolicy: { mode: 'off' },
    });

    const res = await engine.evaluate({
      context: { text: 'System-1 must ignore cotConformalQuantiles.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
    });
    assert.equal(res.answers.q?.resolutionPath, 'neural');
    assert.equal(res.answers.q?.isSingleton, true);
    assert.equal(res.answers.q?.abstained, false);
    assert.equal(res.answers.q?.nonconformityCut, looseS1.languageQuantiles.en);
  });

  it('defaults allowClientCotOverride fail-closed, locks cotTrigger/threshold/brevity ceilings, eliminates PrefixCache race, and honors CoT prior debiasing precedence', async () => {
    // 1. Omitted cotPolicy + omitted allowClientCotOverride defaults fail-closed (mode: 'off')
    let cotCalls = 0;
    let lastCotBrevity: string | undefined;
    const ceilingBackend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async (req) => ({
        tokenLogits: req.kind === 'prior' ? { Y: 3.0, N: 0.0 } : { Y: 2.2, N: 0.0 },
        promptTokens: 10,
      }),
      scoreQuestionWithThought: async (_c, opts) => {
        cotCalls += 1;
        lastCotBrevity = opts.brevityProfile;
        return {
          tokenLogits: { Y: 2.5, N: 0.0 },
          thoughtText: 'CoT rationale.',
          thoughtTokens: 12,
          cotHitCap: false,
          promptTokens: 15,
        };
      },
    };

    const defaultClosedEngine = createDecisionEngine({
      backend: ceilingBackend,
      usePriorDebiasing: false,
    });
    await defaultClosedEngine.evaluate({
      context: { text: 'Attempt CoT without server permission.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
      cotPolicy: { mode: 'always', maxThoughtTokens: 256 },
    });
    assert.equal(cotCalls, 0);

    // 2. Server ceiling locks cotTrigger:'conformal', brevityProfile:'concise', and caps cotConfidenceThreshold
    const conformal = fitSplitConformalQuantiles(
      Array.from({ length: 60 }, () => ({
        probabilities: [0.95, 0.05],
        labelIndex: 0,
        language: 'en' as const,
      })),
      { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
    );
    const highConfBackend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async () => ({
        tokenLogits: { Y: 4.0, N: 0.0 },
        promptTokens: 10,
      }),
      scoreQuestionWithThought: ceilingBackend.scoreQuestionWithThought!,
    };
    const selectiveCeilingEngine = createDecisionEngine({
      backend: highConfBackend,
      conformalQuantiles: conformal,
      usePriorDebiasing: false,
      cotPolicy: { mode: 'selective', cotTrigger: 'conformal', brevityProfile: 'concise' },
    });
    await selectiveCeilingEngine.evaluate({
      context: { text: 'High-confidence singleton should not trigger CoT when cotTrigger=conformal locked.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 1.0,
        brevityProfile: 'standard',
      },
    });
    assert.equal(cotCalls, 0);

    const confCeilingEngine = createDecisionEngine({
      backend: ceilingBackend,
      usePriorDebiasing: false,
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 0.85,
        brevityProfile: 'concise',
      },
    });
    // Token logits Y:2.2 N:0.0 -> conf ~0.9002: above ceiling 0.85 so raising to 0.99 must be clamped to 0.85!
    await confCeilingEngine.evaluate({
      context: { text: 'Attempt raising confidence threshold and loosening brevity.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 0.99,
        brevityProfile: 'standard',
      },
    });
    assert.equal(cotCalls, 0);

    // Lowering confidence_threshold below ceiling or using 'concise' under 'standard' ceiling is allowed
    const stdCeilingEngine = createDecisionEngine({
      backend: ceilingBackend,
      usePriorDebiasing: false,
      cotPolicy: {
        mode: 'always',
        brevityProfile: 'standard',
      },
    });
    await stdCeilingEngine.evaluate({
      context: { text: 'Tighten standard -> concise under always ceiling.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
      cotPolicy: { mode: 'always', brevityProfile: 'concise' },
    });
    assert.equal(cotCalls, 1);
    assert.equal(lastCotBrevity, 'concise');

    // 3. P0-R2 PrefixCache race: clearing priorCache mid-flight while awaiting scoreBatch must not throw TypeError
    let engineRef: ReturnType<typeof createDecisionEngine> | undefined;
    const raceBackend: DecisionBackend = {
      modelId: 'mock-race',
      scoreBatch: async (reqs) => {
        if (reqs.some((r) => r.kind === 'factual')) {
          engineRef?.clearPriorCache();
        }
        return reqs.map((r) => ({
          tokenLogits: Object.fromEntries(r.candidateTokens.map((t, i) => [t, i === 0 ? 1.5 : -1.5])),
          promptTokens: 8,
        }));
      },
      scorePass: async (r) => ({
        tokenLogits: Object.fromEntries(r.candidateTokens.map((t, i) => [t, i === 0 ? 1.5 : -1.5])),
        promptTokens: 8,
      }),
    };
    engineRef = createDecisionEngine({ backend: raceBackend, usePriorDebiasing: true });
    const primeRes = await engineRef.evaluate({
      context: { text: 'Prime cache' },
      questions: { q: { type: 'noul', instructions: 'Safe?' } },
    });
    assert.equal(primeRes.status, 'DECIDED');
    const raceRes = await engineRef.evaluate({
      context: { text: 'Trigger mid-flight clearPriorCache race' },
      questions: { q: { type: 'noul', instructions: 'Safe?' } },
    });
    assert.equal(raceRes.status, 'DECIDED');
    assert.equal(raceRes.receipt.priorCacheHits, 1);

    // 4. P1 #8 always-mode CoT applies prior debiasing + explicit config.usePriorDebiasing beats cotCalibrator hint
    const cotCalFalseHint = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 20 }, (_, i) => ({
        logits: [2.0, -1.0],
        labelIndex: i % 5 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
      { minStratumSamples: 10, recommendedUsePriorDebiasing: false },
    );
    const alwaysPriorEngine = createDecisionEngine({
      backend: ceilingBackend,
      cotCalibrator: cotCalFalseHint,
      usePriorDebiasing: true,
      cotPolicy: { mode: 'always' },
    });
    const alwaysRes = await alwaysPriorEngine.evaluate({
      context: { text: 'Test always-mode CoT prior debiasing override.' },
      questions: { q: { type: 'noul', instructions: 'Approve?' } },
    });
    // Raw logits [2.5, 0.0] - prior [3.0, 0.0] => debiased [-0.5, 0.0] => flips topOption from 'yes' to 'no'!
    assert.equal(alwaysRes.answers.q?.resolutionPath, 'system2_cot');
    assert.equal(alwaysRes.answers.q?.topOption, 'no');
    assert.ok((alwaysRes.answers.q?.debiasedLogits.yes ?? 0) < (alwaysRes.answers.q?.debiasedLogits.no ?? 0));
  });

  it('Wave 5B (5B-4): recovers from transient init() rejection, enforces cotTrigger ceiling, and forwards AbortSignal to Pass-2 + system2_cot', async () => {
    // 1. Transient reloadNow() failure clears this.initPromise so retry succeeds
    let reloadCallCount = 0;
    let snapshotState = { revision: 0 };
    const recoveringEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-init-recover',
        scorePass: async (req) => ({
          tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 3 : -3])),
          promptTokens: 6,
        }),
      },
      hotReloader: {
        reloadNow: async () => {
          reloadCallCount += 1;
          if (reloadCallCount === 1) {
            return {
              ok: false,
              changed: false,
              revision: 0,
              snapshot: snapshotState,
              error: new DecisionValidationError('ERR_INVALID_CALIBRATION_DATA', 'Transient init disk read error.'),
            };
          }
          snapshotState = { revision: 1 };
          return {
            ok: true,
            changed: true,
            revision: 1,
            snapshot: { loadedAtIso: new Date().toISOString(), revision: 1 },
          };
        },
        getSnapshot: () => snapshotState,
        start: () => {},
        stop: () => {},
        isRunning: () => false,
      },
      usePriorDebiasing: false,
    });
    await assert.rejects(
      () => recoveringEngine.init(),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_INVALID_CALIBRATION_DATA',
    );
    await recoveringEngine.init();
    const recoveredVerdict = await recoveringEngine.evaluate({
      context: { text: 'Post-recovery call' },
      questions: { ok: { type: 'noul', instructions: 'Approve?' } },
    });
    assert.equal(recoveredVerdict.answers.ok?.topOption, 'yes');

    // 2. allowClientCotOverride: false locks cotTrigger='confidence_threshold' ceiling against client forcing 'conformal'
    let cotCalls = 0;
    let pass1YLogit = 2.2; // softmax([2.2, 0.0]) ~= 0.9002 >= 0.85
    const triggerCeilingEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-trigger-ceiling',
        scorePass: async () => ({ tokenLogits: { Y: pass1YLogit, N: 0.0 }, promptTokens: 8 }),
        scoreQuestionWithThought: async () => {
          cotCalls += 1;
          return {
            tokenLogits: { Y: 4.0, N: 0.0 },
            promptTokens: 16,
            thoughtTokens: 8,
            cotHitCap: false,
            thoughtText: 'Double checked.',
          };
        },
      },
      // N=20 gives singletonConfidenceThreshold=Infinity, so 'conformal' would escalate even at 0.90!
      conformalQuantiles: fitSplitConformalQuantiles(
        Array.from({ length: 20 }, () => ({
          probabilities: [0.95, 0.05],
          labelIndex: 0,
          language: 'en' as const,
        })),
        { alpha: 0.10, method: 'lac', minLanguageSamples: 10 },
      ),
      usePriorDebiasing: false,
      allowClientCotOverride: false,
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 0.85,
        maxThoughtTokens: 64,
        latencyBudgetMs: 10_000,
      },
    });
    const ceilingHighRes = await triggerCeilingEngine.evaluate({
      context: { text: 'High confidence 0.90 must NOT escalate when server locks cotTrigger=confidence_threshold @ 0.85.' },
      questions: { q: { type: 'noul', instructions: 'Allow?' } },
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'conformal',
        cotConfidenceThreshold: 0.99,
      },
    });
    assert.equal(cotCalls, 0);
    assert.equal(ceilingHighRes.answers.q?.resolutionPath, 'neural');

    pass1YLogit = 1.4; // softmax([1.4, 0.0]) ~= 0.802 < 0.85
    const ceilingLowRes = await triggerCeilingEngine.evaluate({
      context: { text: 'Confidence 0.80 < 0.85 STILL triggers CoT even if client omits threshold / sends conformal.' },
      questions: { q: { type: 'noul', instructions: 'Allow?' } },
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'conformal',
      },
    });
    assert.equal(cotCalls, 1);
    assert.equal(ceilingLowRes.answers.q?.resolutionPath, 'system2_cot');

    // 3. AbortSignal propagates into Pass-2 (radix62_two_pass) and system2_cot (throws ERR_REQUEST_ABORTED)
    const acPass2 = new AbortController();
    const seenSignalsPass2: Array<boolean | undefined> = [];
    const pass2Options: Record<string, string> = {};
    for (let i = 0; i < 65; i += 1) {
      pass2Options[`opt_${i}`] = `Option ${i}`;
    }
    const pass2Engine = createDecisionEngine({
      backend: {
        modelId: 'mock-pass2-abort',
        scorePass: async (req) => {
          seenSignalsPass2.push(Boolean(req.signal));
          if (req.passIndex === 2) {
            acPass2.abort();
          }
          if (req.signal?.aborted) {
            throw new DecisionValidationError('ERR_REQUEST_ABORTED', 'Aborted in Pass-2');
          }
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, idx) => [t, idx === 0 ? 2 : -1])),
            promptTokens: 6,
          };
        },
      },
      usePriorDebiasing: false,
    });
    await assert.rejects(
      () =>
        pass2Engine.evaluate(
          {
            context: { text: 'Pass-2 abort propagation test.' },
            questions: { many: { type: 'choice', instructions: 'Pick', options: pass2Options } },
          },
          { signal: acPass2.signal },
        ),
      (err: unknown) => err instanceof DecisionValidationError && err.code === 'ERR_REQUEST_ABORTED',
    );
    assert.ok(seenSignalsPass2.length >= 2 && seenSignalsPass2.every((s) => s === true));

    const acCot = new AbortController();
    let cotSignalSeen = false;
    const cotAbortEngine = createDecisionEngine({
      backend: {
        modelId: 'mock-cot-abort',
        scorePass: async () => ({ tokenLogits: { Y: 0.1, N: 0.0 }, promptTokens: 4 }),
        scoreQuestionWithThought: async (_q, opts) => {
          cotSignalSeen = Boolean(opts?.signal);
          acCot.abort();
          throw new DecisionValidationError('ERR_REQUEST_ABORTED', 'CoT aborted by caller');
        },
      },
      usePriorDebiasing: false,
      cotPolicy: { mode: 'always', maxThoughtTokens: 64, latencyBudgetMs: 10_000 },
    });
    await assert.rejects(
      () =>
        cotAbortEngine.evaluate(
          {
            context: { text: 'CoT abort propagation check.' },
            questions: { q: { type: 'noul', instructions: 'Approve?' } },
          },
          { signal: acCot.signal },
        ),
      (err: unknown) => (err as { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.equal(cotSignalSeen, true);
  });

  it("Wave 5C-3: defaults usePriorDebiasing to false and evaluates type: 'boolean' identically to 'noul'", async () => {
    const seenKinds: string[] = [];
    const backend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      scorePass: async (req) => {
        seenKinds.push(req.kind);
        return {
          tokenLogits: req.kind === 'prior' ? { Y: 3.0, N: -3.0 } : { Y: 2.0, N: -2.0 },
          promptTokens: 10,
        };
      },
    };

    // 1. Omitting usePriorDebiasing defaults to false (0 prior passes, priorCacheMisses=0)
    const defaultEngine = createDecisionEngine({ backend });
    const boolVerdict = await defaultEngine.evaluate({
      context: { text: 'Evaluate default usePriorDebiasing and boolean primitive alias.' },
      questions: {
        q_bool: { type: 'boolean', instructions: 'Approve request?' },
      },
    });
    const noulVerdict = await defaultEngine.evaluate({
      context: { text: 'Evaluate default usePriorDebiasing and boolean primitive alias.' },
      questions: {
        q_bool: { type: 'noul', instructions: 'Approve request?' },
      },
    });
    assert.equal(seenKinds.includes('prior'), false);
    assert.equal(boolVerdict.receipt.priorCacheMisses, 0);
    assert.equal(boolVerdict.answers.q_bool?.questionType, 'noul');
    assert.equal(boolVerdict.answers.q_bool?.topOption, 'yes');
    assert.equal(boolVerdict.answers.q_bool?.schemaHash, noulVerdict.answers.q_bool?.schemaHash);
    assert.deepEqual(boolVerdict.answers.q_bool?.probabilities, noulVerdict.answers.q_bool?.probabilities);

    // 2. Explicit usePriorDebiasing: true OR calibrator.recommendedUsePriorDebiasing: true opts back in
    seenKinds.length = 0;
    const explicitPriorEngine = createDecisionEngine({ backend, usePriorDebiasing: true });
    const priorVerdict = await explicitPriorEngine.evaluate({
      context: { text: 'Evaluate explicit prior debiasing opt-in.' },
      questions: {
        q_bool: { type: 'boolean', instructions: 'Approve request?' },
      },
    });
    assert.equal(seenKinds.includes('prior'), true);
    assert.equal(priorVerdict.receipt.priorCacheMisses, 1);
    assert.equal(priorVerdict.answers.q_bool?.topOption, 'no');

    const calTrue = fitStratifiedTemperatureCalibrator(
      Array.from({ length: 24 }, (_, i) => ({
        logits: i % 4 === 0 ? [-2.0, 2.0] : [2.5, -2.5],
        labelIndex: i % 4 === 0 ? 1 : 0,
        language: 'en' as const,
        questionType: 'noul' as const,
      })),
      { minStratumSamples: 10, recommendedUsePriorDebiasing: true },
    );
    seenKinds.length = 0;
    const calRecEngine = createDecisionEngine({ backend, calibrator: calTrue });
    const calRecVerdict = await calRecEngine.evaluate({
      context: { text: 'Evaluate calibrator recommendedUsePriorDebiasing: true opt-in.' },
      questions: { q_bool: { type: 'boolean', instructions: 'Approve request?' } },
    });
    assert.equal(seenKinds.includes('prior'), true);
    assert.equal(calRecVerdict.receipt.priorCacheMisses, 1);
  });

  it('closes Wave 6 GGUF sensitive-array, FIFO, gemma3n, URL-encoding, Zhipu, and mixed-license bypasses', async () => {
    const dir = await mkdtemp(join(tmpdir(), 'jdecision-w6-prov-'));
    try {
      // 1. 257-element security-sensitive lineage array fails closed (non-sensitive 257-element array allowed)
      const safeNonSensitive = buildSyntheticGgufBuffer([
        { key: 'general.architecture', type: 'string', value: 'gemma4' },
        { key: 'general.name', type: 'string', value: 'google/gemma-4-12b-it' },
        { key: 'general.license', type: 'string', value: 'apache-2.0' },
        { key: 'tokenizer.ggml.tokens', type: 'string_array', value: Array.from({ length: 257 }, (_, i) => `t_${i}`) },
      ]);
      const safeHdr = inspectGgufHeaderBuffer(safeNonSensitive);
      assert.equal(safeHdr.valid, true);

      const largeTags = Array.from({ length: 257 }, (_, i) => (i === 256 ? 'qwen2.5' : `tag_${i}`));
      for (const sensitiveKey of ['general.tags', 'general.base_model.0.tags', 'general.source.url']) {
        const sensitiveOverCap = buildSyntheticGgufBuffer([
          { key: 'general.architecture', type: 'string', value: 'gemma4' },
          { key: 'general.license', type: 'string', value: 'apache-2.0' },
          { key: sensitiveKey, type: 'string_array', value: largeTags },
        ]);
        const insp = inspectGgufHeaderBuffer(sensitiveOverCap);
        assert.equal(insp.valid, false, `${sensitiveKey} > 256 elements must fail closed`);
        assert.equal(insp.errorCode, 'ERR_INVALID_GGUF_HEADER');
      }

      // 2. Invalid UTF-8 bytes inside security-sensitive array must fail closed
      const prefix = buildSyntheticGgufBuffer([
        { key: 'general.architecture', type: 'string', value: 'gemma4' },
        { key: 'general.license', type: 'string', value: 'apache-2.0' },
      ]);
      // Rebuild with 3 KV entries where general.tags[0] contains 0xff 0xfe
      const keyBuf = Buffer.from('general.tags', 'utf8');
      const keyLen = Buffer.alloc(8);
      keyLen.writeBigUInt64LE(BigInt(keyBuf.byteLength), 0);
      const arrHdr = Buffer.alloc(16);
      arrHdr.writeUInt32LE(9, 0); // array
      arrHdr.writeUInt32LE(8, 4); // string
      arrHdr.writeBigUInt64LE(1n, 8); // count=1
      const badElemLen = Buffer.alloc(8);
      badElemLen.writeBigUInt64LE(2n, 0);
      const badElemBytes = Buffer.from([0xff, 0xfe]);
      const badUtf8Header = Buffer.concat([
        prefix.subarray(0, 16),
        (() => {
          const kv = Buffer.alloc(8);
          kv.writeBigUInt64LE(3n, 0);
          return kv;
        })(),
        prefix.subarray(24),
        keyLen,
        keyBuf,
        arrHdr,
        badElemLen,
        badElemBytes,
      ]);
      const badUtf8Insp = inspectGgufHeaderBuffer(badUtf8Header);
      assert.equal(badUtf8Insp.valid, false);
      assert.equal(badUtf8Insp.errorCode, 'ERR_INVALID_GGUF_HEADER');

      // 3. gemma3n and gemma{2,7,9,12,27}b without GGUF permissive license rejected; gemma-4-12b/27b allowed
      for (const badGemma of [
        { modelId: 'google/gemma-3n-E4B-it' },
        { name: 'gemma3n-e2b' },
        { architecture: 'gemma3n' },
        { name: 'google/gemma-2b-it' },
        { name: 'google/gemma-7b' },
        { name: 'google/gemma-9b-it' },
        { name: 'google/gemma-12b-it' },
        { name: 'google/gemma-27b-it' },
        { name: 'google/gemma-12b-it', license: 'apache-2.0' },
      ]) {
        const res = verifyModelProvenance(badGemma);
        assert.equal(res.status, 'PROVENANCE_REJECTED', `Expected rejection for ${JSON.stringify(badGemma)}`);
      }
      for (const goodGemma4 of [
        { architecture: 'gemma4', name: 'google/gemma-4-12b-it' },
        { architecture: 'gemma4', name: 'google/gemma-4-27b-it' },
      ]) {
        assert.equal(verifyModelProvenance(goodGemma4).status, 'PROVENANCE_TRUSTED');
      }

      // 4. POSIX FIFO fast-fail via O_NONBLOCK in inspectGgufHeaderFile
      const { execFileSync } = await import('node:child_process');
      const fifoPath = join(dir, 'model.gguf');
      execFileSync('mkfifo', [fifoPath]);
      await assert.rejects(
        () => inspectGgufHeaderFile(fifoPath),
        (err: unknown) => err instanceof Error && err.message.includes('ERR_INVALID_GGUF_HEADER'),
      );

      // 5. Percent-encoded invalid UTF-8 bypass (%ff%71wen), Zhipu bythudm/zai-org, and k2-thinking PRC lineage
      for (const prcCase of [
        { repoUrl: 'https://example.test/%ff%71wen-7b' },
        { repoUrl: 'https://huggingface.co/bythudm/glm-4' },
        { organization: 'zai-org', name: 'glm-4-9b' },
        { modelId: 'moonshot/k2-thinking' },
      ]) {
        const prcRes = verifyModelProvenance({ architecture: 'llama', license: 'apache-2.0', ...prcCase });
        assert.equal(prcRes.status, 'PROVENANCE_REJECTED', `Expected PRC block for ${JSON.stringify(prcCase)}`);
        assert.equal(prcRes.prcFlagged, true);
      }

      // 6. Conflicting BSD-3-Clause + Apache-2.0 link must NOT escalate isApacheOrMit under requireApacheOrMitOnly
      const mixedLicenseRes = verifyModelProvenance(
        {
          architecture: 'custom-arch',
          license: 'BSD-3-Clause',
          licenseLink: 'https://www.apache.org/licenses/LICENSE-2.0',
        },
        { requireApacheOrMitOnly: true },
      );
      assert.equal(mixedLicenseRes.status, 'PROVENANCE_REJECTED');
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('Wave 6.5B: checks signal?.aborted immediately after Stage-0 and OOD embedder.embed() before downstream scoring', async () => {
    const { fitStage0PreRouter } = await import('../src/index.ts');

    const makeVec128 = (axis: number, seed: number): number[] => {
      const v = new Array<number>(128).fill(0);
      v[axis] = 1.0;
      v[(axis + 10) % 128] = 0.25;
      v[(seed * 7) % 128] = (v[(seed * 7) % 128] ?? 0) + 0.03;
      const norm = Math.sqrt(v.reduce((acc, x) => acc + x * x, 0));
      return v.map((x) => x / norm);
    };

    const stage0Artifact = fitStage0PreRouter({
      questionId: 'route',
      optionKeys: ['fast', 'escalate'],
      embedderModelId: 'google/embeddinggemma-2',
      dimension: 128,
      samples: [
        ...Array.from({ length: 12 }, (_, i) => ({ vector: makeVec128(0, i), optionKey: 'fast' })),
        ...Array.from({ length: 12 }, (_, i) => ({ vector: makeVec128(1, i + 20), optionKey: 'escalate' })),
      ],
    });

    const oodIndex = fitWhitenedOodIndex({
      vectors: Array.from({ length: 24 }, (_, i) => makeVec128(i % 4, i)),
      featureSource: 'external_embedder',
      projectionDim: 16,
      delta: 0.05,
    });

    // 1. Abort triggered during Stage-0 embedder.embed() exits before downstream scoring
    const stage0Ac = new AbortController();
    let backendPassCalls = 0;
    let stage0EmbedSignalSeen = false;
    const stage0Engine = createDecisionEngine({
      modelId: 'google/gemma-4-E4B-it',
      usePriorDebiasing: false,
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async (req) => {
          backendPassCalls += 1;
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 2 : -2])),
          };
        },
      },
      stage0PreRouter: {
        artifact: stage0Artifact,
        embedder: {
          modelId: 'google/embeddinggemma-2',
          mode: 'local_sidecar',
          async embed(_text, opts) {
            stage0EmbedSignalSeen = opts?.signal === stage0Ac.signal;
            stage0Ac.abort('stage0-embed-cancelled');
            return new Float32Array(makeVec128(0, 1));
          },
        },
      },
    });
    await stage0Engine.init();
    await assert.rejects(
      () =>
        stage0Engine.evaluate(
          {
            context: { text: 'Route normal operations ticket.', language: 'en' },
            questions: {
              route: {
                type: 'choice',
                instructions: 'Pick route.',
                options: { fast: 'Fast path', escalate: 'Escalate' },
              },
            },
          },
          { signal: stage0Ac.signal },
        ),
      (err: unknown) => (err as { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.equal(stage0EmbedSignalSeen, true);
    assert.equal(backendPassCalls, 0);

    // 2. Abort triggered during external OOD embedder.embed() exits before downstream scoring
    const oodAc = new AbortController();
    let oodBackendPassCalls = 0;
    let oodEmbedSignalSeen = false;
    const oodEngine = createDecisionEngine({
      modelId: 'google/gemma-4-E4B-it',
      usePriorDebiasing: false,
      oodIndex,
      oodEmbedder: {
        modelId: 'google/embeddinggemma-2',
        mode: 'local_sidecar',
        async embed(_text, opts) {
          oodEmbedSignalSeen = opts?.signal === oodAc.signal;
          oodAc.abort('ood-embed-cancelled');
          return new Float32Array(makeVec128(0, 1));
        },
      },
      backend: {
        modelId: 'google/gemma-4-E4B-it',
        scorePass: async (req) => {
          oodBackendPassCalls += 1;
          return {
            tokenLogits: Object.fromEntries(req.candidateTokens.map((t, i) => [t, i === 0 ? 2 : -2])),
          };
        },
      },
    });
    await oodEngine.init();
    await assert.rejects(
      () =>
        oodEngine.evaluate(
          {
            context: { text: 'Check invoice routing safety.', language: 'en' },
            questions: {
              approve: { type: 'boolean', instructions: 'Approve?' },
            },
          },
          { signal: oodAc.signal },
        ),
      (err: unknown) => (err as { code?: string }).code === 'ERR_REQUEST_ABORTED',
    );
    assert.equal(oodEmbedSignalSeen, true);
    assert.equal(oodBackendPassCalls, 0);
  });

  it('Wave 6.7: inspectGgufHeaderBuffer + verifyModelProvenance traverses nested GGUF arrays (depth < 4) and blocks legacy gemma-1b/4b', () => {
    function buildGgufKvBuffer(
      entries: Array<
        | { key: string; kind: 'string'; value: string }
        | { key: string; kind: 'nestedStringArray'; depth: number; values: string[] }
      >,
    ): Buffer {
      const encodeStr = (s: string): Buffer => {
        const b = Buffer.from(s, 'utf8');
        const len = Buffer.alloc(8);
        len.writeBigUInt64LE(BigInt(b.length), 0);
        return Buffer.concat([len, b]);
      };
      const encodeNested = (depth: number, values: string[]): Buffer => {
        if (depth <= 1) {
          const hdr = Buffer.alloc(12);
          hdr.writeUInt32LE(8, 0); // elemType = string
          hdr.writeBigUInt64LE(BigInt(values.length), 4);
          return Buffer.concat([hdr, ...values.map(encodeStr)]);
        }
        const hdr = Buffer.alloc(12);
        hdr.writeUInt32LE(9, 0); // elemType = array
        hdr.writeBigUInt64LE(1n, 4);
        return Buffer.concat([hdr, encodeNested(depth - 1, values)]);
      };

      const prefix = Buffer.alloc(24);
      prefix.write('GGUF', 0, 'ascii');
      prefix.writeUInt32LE(3, 4); // version
      prefix.writeBigUInt64LE(0n, 8); // tensorCount
      prefix.writeBigUInt64LE(BigInt(entries.length), 16);

      const chunks: Buffer[] = [prefix];
      for (const entry of entries) {
        chunks.push(encodeStr(entry.key));
        const typeBuf = Buffer.alloc(4);
        if (entry.kind === 'string') {
          typeBuf.writeUInt32LE(8, 0);
          chunks.push(typeBuf, encodeStr(entry.value));
        } else {
          typeBuf.writeUInt32LE(9, 0);
          chunks.push(typeBuf, encodeNested(entry.depth, entry.values));
        }
      }
      return Buffer.concat(chunks);
    }

    // Nested depth 3 array carries hidden PRC marker -> rejected
    const nestedPrcHdr = inspectGgufHeaderBuffer(
      buildGgufKvBuffer([
        { key: 'general.architecture', kind: 'string', value: 'llama' },
        { key: 'general.license', kind: 'string', value: 'Apache-2.0' },
        { key: 'general.tags', kind: 'nestedStringArray', depth: 3, values: ['clean', 'qwen-hidden'] },
      ]),
    );
    const prcNestedRes = verifyModelProvenance({ header: nestedPrcHdr });
    assert.equal(prcNestedRes.status, 'PROVENANCE_REJECTED');
    assert.equal(prcNestedRes.prcFlagged, true);

    // Non-PRC nested depth 3 tags pass cleanly
    const nestedCleanHdr = inspectGgufHeaderBuffer(
      buildGgufKvBuffer([
        { key: 'general.architecture', kind: 'string', value: 'llama' },
        { key: 'general.license', kind: 'string', value: 'Apache-2.0' },
        { key: 'general.tags', kind: 'nestedStringArray', depth: 3, values: ['enterprise', 'arabic'] },
      ]),
    );
    assert.equal(verifyModelProvenance({ header: nestedCleanHdr }).status, 'PROVENANCE_TRUSTED');

    // Depth 4 nested binary GGUF array recurses cleanly and catches PRC marker
    const depth4PrcHdr = inspectGgufHeaderBuffer(
      buildGgufKvBuffer([
        { key: 'general.architecture', kind: 'string', value: 'llama' },
        { key: 'general.license', kind: 'string', value: 'Apache-2.0' },
        { key: 'general.tags', kind: 'nestedStringArray', depth: 4, values: ['qwen-depth4'] },
      ]),
    );
    assert.equal(verifyModelProvenance({ header: depth4PrcHdr }).status, 'PROVENANCE_REJECTED');

    // Depth 5 nested binary GGUF array is rejected safely by readValue depth limit (ERR_INVALID_GGUF_HEADER)
    const depth5Hdr = inspectGgufHeaderBuffer(
      buildGgufKvBuffer([
        { key: 'general.architecture', kind: 'string', value: 'llama' },
        { key: 'general.license', kind: 'string', value: 'Apache-2.0' },
        { key: 'general.tags', kind: 'nestedStringArray', depth: 5, values: ['qwen-depth5'] },
      ]),
    );
    assert.equal(depth5Hdr.valid, false);
    assert.equal(verifyModelProvenance({ header: depth5Hdr }).status, 'PROVENANCE_REJECTED');

    // Pre-parsed depth-5 array stops cleanly at collectMetadataStringValues depth < 4 bound without crashing
    assert.equal(
      verifyModelProvenance({
        header: {
          valid: true,
          isPickle: false,
          magic: 'GGUF',
          version: 3,
          tensorCount: 0,
          metadataKvCount: 3,
          parsedKvCount: 3,
          truncated: false,
          architecture: 'llama',
          license: 'Apache-2.0',
          metadata: {
            'general.architecture': 'llama',
            'general.license': 'Apache-2.0',
            'general.tags': [[[[['qwen-depth5']]]]],
          },
        },
      }).status,
      'PROVENANCE_TRUSTED',
    );

    // Legacy Gemma 1/4B regex rejects google/gemma-1b & google/gemma-4b-it while allowing Gemma 4 E4B/12B
    for (const badGemma of [
      { name: 'google/gemma-1b' },
      { name: 'google/gemma-4b-it' },
      { modelId: 'gemma-4b' },
    ]) {
      const res = verifyModelProvenance(badGemma);
      assert.equal(res.status, 'PROVENANCE_REJECTED', `Expected rejection for ${JSON.stringify(badGemma)}`);
    }
    for (const goodGemma4 of [
      { architecture: 'gemma4', name: 'google/gemma-4-E4B-it' },
      { architecture: 'gemma4', name: 'google/gemma-4-12b-it' },
    ]) {
      assert.equal(verifyModelProvenance(goodGemma4).status, 'PROVENANCE_TRUSTED');
    }
  });

  it('Wave E1: stamps conformalApplied accurately across selective CoT and routes recommendedPriorDebiasingByPrimitive', async () => {
    const cotConformalSamples: ConformalCalibrationSample[] = Array.from({ length: 24 }, (_, i) => ({
      probabilities: i % 4 === 0 ? [0.75, 0.25] : [0.95, 0.05],
      labelIndex: i % 4 === 0 ? 1 : 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: 'noul',
    }));
    const cotConf = fitSplitConformalQuantiles(cotConformalSamples, {
      alpha: 0.10,
      method: 'lac',
      minLanguageSamples: 10,
    });

    const calSamples: CalibrationSample[] = Array.from({ length: 40 }, (_, i) => ({
      logits: [2.0, -2.0],
      labelIndex: 0,
      language: i % 2 === 0 ? 'en' : 'ar',
      questionType: i % 2 === 0 ? 'noul' : 'choice',
    }));
    const perPrimCal = fitStratifiedTemperatureCalibrator(calSamples, {
      minStratumSamples: 10,
      recommendedPriorDebiasingByPrimitive: { noul: true, choice: false },
    });

    const scoredKinds: string[] = [];
    const mockBackend: DecisionBackend = {
      modelId: 'google/gemma-4-E4B-it',
      recommendedRadixBase: 16,
      slaTier: 'zero_dropout_production',
      async scorePass(req) {
        scoredKinds.push(`${req.kind}:${req.questionId ?? ''}`);
        const logits: Record<string, number> = {};
        for (let i = 0; i < req.candidateTokens.length; i++) {
          logits[req.candidateTokens[i]!] = i === 0 ? 0.6 : 0.4;
        }
        return { tokenLogits: logits, modelId: 'google/gemma-4-E4B-it', promptTokens: 20, latencyMs: 1 };
      },
      async scoreBatch(reqs) {
        return Promise.all(reqs.map((r) => mockBackend.scorePass(r)));
      },
      async scoreQuestion(compiled) {
        const res = await mockBackend.scorePass({
          prompt: compiled.prompt,
          gbnfGrammar: compiled.gbnfGrammar,
          candidateTokens: compiled.tokens,
          questionId: compiled.questionId,
          kind: 'factual',
          passIndex: 1,
        });
        const optionKeyLogits: Record<string, number> = {};
        for (const tok of compiled.tokens) {
          const ok = compiled.tokenToOptionKey[tok];
          if (ok !== undefined) optionKeyLogits[ok] = res.tokenLogits[tok]!;
        }
        return {
          canonicalKeyLogits: res.tokenLogits,
          optionKeyLogits,
          promptTokens: 20,
          backendLatencyMs: 1,
          backendModelId: 'google/gemma-4-E4B-it',
        };
      },
      async scoreQuestionWithThought(compiled) {
        scoredKinds.push(`cot:${compiled.questionId}`);
        const tokenLogits: Record<string, number> = {};
        for (let i = 0; i < compiled.tokens.length; i++) {
          tokenLogits[compiled.tokens[i]!] = i === 0 ? 3.0 : -1.0;
        }
        return {
          tokenLogits,
          modelId: 'google/gemma-4-E4B-it',
          promptTokens: 24,
          latencyMs: 2,
          thoughtText: 'concise reason',
          thoughtTokens: 4,
          outputTokens: 4,
          cotHitCap: false,
        };
      },
    };

    // Part A: System-1 uncalibrated (no conformalQuantiles), selective CoT triggers on confidence < 0.99 with cotConformalQuantiles
    const engineCot = createDecisionEngine({
      backend: mockBackend,
      cotConformalQuantiles: cotConf,
      allowClientCotOverride: true,
    });
    const cotVerdict = await engineCot.evaluate({
      context: { text: 'Review compliance clause #1042.', language: 'en' },
      questions: {
        q1: { type: 'noul', instructions: 'Is it compliant?' },
      },
      cotPolicy: {
        mode: 'selective',
        cotTrigger: 'confidence_threshold',
        cotConfidenceThreshold: 0.99,
      },
    });
    assert.equal(cotVerdict.answers.q1?.cotApplied, true);
    assert.equal(cotVerdict.answers.q1?.conformalApplied, true);
    assert.equal(cotVerdict.receipt.conformalApplied, true);
    assert.equal(cotVerdict.receipt.singletonConfidenceThreshold, cotConf.singletonConfidenceThreshold);

    // Part B: recommendedPriorDebiasingByPrimitive triggers prior pass only for noul, not choice
    scoredKinds.length = 0;
    const enginePrim = createDecisionEngine({
      backend: mockBackend,
      calibrator: perPrimCal,
    });
    await enginePrim.evaluate({
      context: { text: 'Vendor invoice audit record #99.', language: 'en' },
      questions: {
        qNoul: { type: 'noul', instructions: 'Compliant?' },
        qChoice: { type: 'choice', instructions: 'Category?', options: { a: 'Alpha', b: 'Beta', c: 'Gamma' } },
      },
    });
    assert.ok(scoredKinds.some((k) => k === 'prior:qNoul'), 'Expected prior pass for noul');
    assert.ok(!scoredKinds.some((k) => k === 'prior:qChoice'), 'Expected NO prior pass for choice');
  });

  it('rejects non-OSI Llama community licenses cleanly and runs in linear time on adversarial dot-overlap strings', () => {
    for (const lic of [
      'llama2',
      'llama.2',
      'llama-3',
      'llama3.1',
      'llama.3.1',
      'Llama 3.2 Community License',
      'llama_4_community',
      'llama.community',
      'llama.license',
      'llama-3.1.license',
      'llama3community',
      'llama2license',
      'llama3.1community',
      'llama_community_3.1',
      'llama_community_3.1_license',
      'Llama Community 3.1 License',
    ]) {
      const res = verifyModelProvenance({ architecture: 'custom-open', license: lic });
      assert.equal(res.status, 'PROVENANCE_REJECTED', `Expected "${lic}" to be rejected`);
      assert.equal(res.reasonCode, 'ERR_LICENSE_FORBIDDEN', `Expected "${lic}" to fail with ERR_LICENSE_FORBIDDEN`);

      const overrideRes = verifyModelProvenance(
        { architecture: 'custom-open', license: lic },
        { allowNonOsiLicense: true },
      );
      assert.equal(
        overrideRes.status,
        'PROVENANCE_TRUSTED',
        `Expected "${lic}" to match NON_OSI_COMMUNITY_LICENSE_PATTERNS under allowNonOsiLicense`,
      );
      assert.equal(overrideRes.reasonCode, 'OK_NON_OSI_LICENSE_OVERRIDE');
      assert.equal(overrideRes.attestation, 'non_osi_license_override');
    }

    // Non-Llama license strings containing "llama" tokens must NOT match NON_OSI_COMMUNITY_LICENSE_PATTERNS
    const nonLlamaRes = verifyModelProvenance(
      { architecture: 'custom-open', license: 'llama-foo-proprietary' },
      { allowNonOsiLicense: true },
    );
    assert.equal(nonLlamaRes.status, 'PROVENANCE_REJECTED');
    assert.equal(nonLlamaRes.reasonCode, 'ERR_LICENSE_FORBIDDEN');

    for (const adversarial of [
      `llama${'3.3'.repeat(25_000)}`,
      `llama${'3.3'.repeat(25_000)}a`,
      `llama${'.'.repeat(50_000)}`,
      `llama${'.'.repeat(50_000)}a`,
      `llama_community${'_community'.repeat(25_000)}a`,
      `llama_community${'_'.repeat(50_000)}a`,
    ]) {
      const t0 = performance.now();
      const advRes = verifyModelProvenance({ architecture: 'custom-open', license: adversarial });
      assert.equal(advRes.status, 'PROVENANCE_REJECTED');
      assert.ok(performance.now() - t0 < 250, 'Llama license provenance regex must stay linear');
    }
  });
});
