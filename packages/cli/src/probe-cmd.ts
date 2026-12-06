import { performance } from 'node:perf_hooks';
import {
  compileQuestionPrompt,
  DecisionValidationError,
  detectPromptTemplateFromModelId,
  verifyModelProvenance,
  type ModelProvenanceReport,
  type PromptTemplateFormat,
  type Stage0EmbedderMode,
} from '@j-tech-sa/decision';
import {
  type CompiledQuestionScoreResult,
  type LocalEmbedderClient,
  type VllmTokenizerSafetyReport,
} from '@j-tech-sa/decision-llama';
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
  parseEmbedderHeaders,
  parseEmbedderModelLicenseFlag,
  parseFiniteNumberFlag,
  parseHeadersAndApiKey,
  parseOodEmbedderDimFlag,
  parsePromptTemplateFlag,
  resolveCliEmbedderClient,
  validateCliHttpUrl,
  validateCliSocketPath,
  type CliBackendKind,
  type CliIo,
  type CliScoringBackend,
} from './cli-utils.ts';

export interface ProbeEmbedderSummary {
  readonly ok: true;
  readonly modelId: string;
  readonly mode: Stage0EmbedderMode;
  readonly dimension: number;
  readonly l2Norm: number;
}

export interface ProbeCommandResult {
  readonly ok: true;
  readonly backend: CliBackendKind;
  readonly backendKind: CompiledQuestionScoreResult['backendKind'];
  readonly slaTier: 'zero_dropout_production' | 'dev_best_effort';
  readonly modelId: string;
  readonly modelIdSource: 'flag' | 'v1_models' | 'api_tags' | 'props' | 'default_local_gguf';
  readonly promptTemplate: PromptTemplateFormat;
  readonly recommendedRadixBase?: number;
  readonly provenance: ModelProvenanceReport;
  readonly tokenizerSafety?: VllmTokenizerSafetyReport;
  readonly scoringProbe: {
    readonly ok: true;
    readonly questionId: 'probe_noul';
    readonly promptTokens: number;
    readonly outputTokens: 0;
    readonly wanEgressBytes: 0;
    readonly latencyMs: number;
    readonly optionKeyLogits: Readonly<Record<string, number>>;
    readonly nativeEmbeddingDim?: number;
  };
  readonly embedder?: ProbeEmbedderSummary;
  readonly outputTokens: 0;
  readonly wanEgressBytes: 0;
  readonly durationMs: number;
}

const PROBE_FLAGS = {
  valueFlags: new Set([
    'backend',
    'socket',
    'url',
    'backend-url',
    'model-id',
    'model-license',
    'prompt-template',
    'embedder-socket',
    'embedder-url',
    'embedder-model-id',
    'ood-embedder-socket',
    'ood-embedder-url',
    'ood-embedder-model-id',
    'embedder-model-license',
    'ood-embedder-model-license',
    'ood-embedder-dim',
    'api-key-env',
    'embedder-api-key-env',
    'upstream-ca',
    'upstream-cert',
    'upstream-key',
    'timeout-ms',
  ]),
  multiValueFlags: new Set(['header', 'embedder-header', 'allowed-lan-domains']),
  booleanFlags: new Set([
    'allow-non-osi-license',
    'allow-unverified-local',
    'embedder-allow-lan',
    'ood-embedder-allow-lan',
    'allow-lan',
    'json',
  ]),
};

export const PROBE_USAGE = `Usage: j-decision probe (--socket <path> | --url <http(s)://...>) [options]

Options:
  --backend <llama|vllm|ollama>    Local scoring backend adapter (default: llama)
  --socket <path.sock>             Local Mode 0660 UDS backend socket
  --url <http(s)://...>            Local loopback/LAN HTTP(S) backend URL (alias: --backend-url)
  --model-id <id>                  Model identifier override (auto-discovered if omitted)
  --model-license <spdx>           Optional explicit SPDX license identifier for Gate J
  --allow-non-osi-license          Opt-in to non-PRC community-licensed weights (e.g. Llama-3.1/3.3; PRC & copyleft still blocked)
  --allow-unverified-local         Allow non-PRC custom local weights lacking Gate J license metadata
  --prompt-template <fmt>          raw | chatml | gemma_turn | k2_horizon | granite4 | ministral3 | llama3 | allam | phi4 | mistral_v03
  --embedder-socket <path.sock>    Optional local UDS embedding sidecar socket
  --embedder-url <http(s)://...>   Optional local HTTP(S) embedding sidecar URL
  --embedder-model-id <id>         Embedder model identifier override (Gate J checked)
  --embedder-model-license <spdx>  Explicit SPDX license identifier for embedder Gate J verification
  --ood-embedder-dim <N|full>      Embedder output dimensionality (default: full)
  --embedder-allow-lan             Allow RFC1918/mDNS/Compose LAN host for --embedder-url
  --api-key-env <ENV>              Read Bearer API key from environment variable for LLM backend
  --header <Name: Value>           Repeatable custom HTTP header for LLM backend
  --embedder-api-key-env <ENV>     Optional Bearer API key ENV for embedding sidecar
  --embedder-header <Name: Value>  Optional repeatable HTTP header for embedding sidecar
  --allow-lan                      Allow RFC1918/mDNS/Compose LAN hosts with --url (0.0 B WAN still enforced)
  --timeout-ms <ms>                Request timeout in ms (default: 60000)
  --json                           Print structured JSON probe report to stdout
`;

/**
 * Executes \`j-decision probe\`: discovers model identity, enforces Gate J / non-PRC provenance,
 * auto-detects prompt template, checks vLLM tokenizer safety, runs a 0-token `noul` scoring probe,
 * and optionally probes an external local embedding sidecar.
 */
export async function runProbeCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<ProbeCommandResult> {
  const t0 = performance.now();
  const parsed = parseCliFlags(args, PROBE_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(PROBE_USAGE);
    throw new CliUsageError('Help requested.');
  }

  const socketPath = parsed.values.get('socket');
  const url = parseAliasedValueFlag(parsed, 'url', 'backend-url');
  if (socketPath === undefined && url === undefined) {
    throw new CliUsageError('Missing required "--socket <path>" or "--url <http(s)://...>" flag.');
  }
  if (socketPath !== undefined && url !== undefined) {
    throw new CliUsageError('Specify either "--socket" or "--url", not both.');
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

  const backendKind = parseCliBackendKind(parsed.values.get('backend'));
  const explicitTemplate = parsePromptTemplateFlag(parsed.values.get('prompt-template'));
  const timeoutMs = parseFiniteNumberFlag(parsed.values, 'timeout-ms', 60_000, { min: 100 });
  const modelLicense = parsed.values.get('model-license');
  const allowNonOsiLicense = parsed.booleans.has('allow-non-osi-license');
  const allowUnverifiedLocal = parsed.booleans.has('allow-unverified-local');
  const headers = parseHeadersAndApiKey(parsed);
  const embedderHeaders = parseEmbedderHeaders(parsed);

  const embedderDimOpt = parseOodEmbedderDimFlag(parsed.values.get('ood-embedder-dim'));
  const embedderLicense = parseEmbedderModelLicenseFlag(parsed);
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
    ...(embedderLicense !== undefined ? { modelLicense: embedderLicense } : {}),
    ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
    ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
    ...(embedderHeaders !== undefined ? { headers: embedderHeaders } : {}),
    timeoutMs,
    preserveFullDim: embedderDimOpt.preserveFullDim,
    ...(embedderDimOpt.targetDim !== undefined ? { targetDim: embedderDimOpt.targetDim } : {}),
    socketFlag: '--embedder-socket',
    urlFlag: '--embedder-url',
  });

  try {
    const explicitModelId = parsed.values.get('model-id');
    let modelId: string;
    let modelIdSource: ProbeCommandResult['modelIdSource'];
    if (explicitModelId !== undefined) {
      modelId = explicitModelId;
      modelIdSource = 'flag';
    } else {
      const discovered = await discoverModelId({
        backendKind,
        ...(socketPath !== undefined ? { socketPath } : {}),
        ...(url !== undefined ? { baseUrl: url } : {}),
        allowLan,
        ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
        ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
        ...(headers !== undefined ? { headers } : {}),
        timeoutMs,
      });
      modelId = discovered.modelId;
      modelIdSource = discovered.source;
    }

    const provenance = verifyModelProvenance(
      {
        modelId,
        ...(modelLicense !== undefined ? { license: modelLicense } : {}),
      },
      {
        ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
        allowUnverifiedLocal,
        throwOnReject: true,
      },
    );
    if (!provenance.trusted) {
      throw new DecisionValidationError('ERR_PROVENANCE_REJECTED', provenance.reason, {
        report: provenance,
      });
    }

    const effectivePromptTemplate =
      explicitTemplate ?? detectPromptTemplateFromModelId(modelId) ?? 'raw';

    let backend: CliScoringBackend | undefined;
    try {
      const built = createCliScoringBackend({
        backendRaw: backendKind,
        ...(socketPath !== undefined ? { socketPath } : {}),
        ...(url !== undefined ? { baseUrl: url } : {}),
        allowLan,
        ...(allowedLanDomains !== undefined ? { allowedLanDomains } : {}),
        ...(upstreamTls !== undefined ? { tls: upstreamTls } : {}),
        modelId,
        ...(modelLicense !== undefined ? { modelLicense } : {}),
        ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
        ...(allowUnverifiedLocal ? { allowUnverifiedLocal } : {}),
        ...(headers !== undefined ? { headers } : {}),
        timeoutMs,
        preferNativeEndpoint: true,
        returnPooledHiddenState: true,
      });
      backend = built.backend;

      let tokenizerSafety: VllmTokenizerSafetyReport | undefined;
      if (backendKind === 'vllm') {
        if (typeof backend.verifyTokenizerSafety !== 'function') {
          throw new Error('vLLM backend does not expose verifyTokenizerSafety().');
        }
        tokenizerSafety = await backend.verifyTokenizerSafety(
          ['Y', 'N', 'A', 'B', '1', '2'],
          timeoutMs,
        );
        if (!tokenizerSafety.safe) {
          throw new DecisionValidationError(
            'ERR_MISSING_TOKEN_PROBS',
            tokenizerSafety.reason ??
              `vLLM tokenizer safety check failed for model "${modelId}".`,
            { tokenizerSafety },
          );
        }
      }

      const compiledProbe = compileQuestionPrompt({
        questionId: 'probe_noul',
        question: {
          type: 'noul',
          instructions: 'Does the input confirm probe readiness?',
        },
        context: {
          text: 'J-Decision probe readiness check.',
          language: 'en',
        },
        templateFormat: effectivePromptTemplate,
      });

      const scoreRes = await backend.scoreQuestion(compiledProbe);
      for (const opt of compiledProbe.options) {
        const logit = scoreRes.optionKeyLogits[opt.key];
        if (typeof logit !== 'number' || !Number.isFinite(logit)) {
          throw new DecisionValidationError(
            'ERR_MISSING_TOKEN_PROBS',
            `Scoring probe omitted finite logit for option "${opt.key}".`,
          );
        }
      }

      let nativeEmbeddingDim: number | undefined;
      if (scoreRes.pooledHiddenState !== undefined) {
        if (
          scoreRes.pooledHiddenState.length === 0 ||
          scoreRes.pooledHiddenState.some((v) => !Number.isFinite(v))
        ) {
          throw new Error('Backend returned empty or non-finite pooledHiddenState.');
        }
        nativeEmbeddingDim = scoreRes.pooledHiddenState.length;
      }

      let embedderSummary: ProbeEmbedderSummary | undefined;
      if (embedderClient !== undefined) {
        const vec = await embedderClient.embed('J-Decision embedder readiness probe.');
        if (vec.length === 0) {
          throw new Error('Embedder sidecar returned empty embedding vector.');
        }
        let normSq = 0;
        for (let i = 0; i < vec.length; i += 1) {
          const val = vec[i]!;
          if (!Number.isFinite(val)) {
            throw new Error(`Embedder sidecar returned non-finite coordinate at index ${i}.`);
          }
          normSq += val * val;
        }
        embedderSummary = {
          ok: true,
          modelId: embedderClient.modelId ?? 'google/embeddinggemma-2',
          mode: embedderClient.mode,
          dimension: vec.length,
          l2Norm: Math.sqrt(normSq),
        };
      }

      const durationMs = Math.max(0, performance.now() - t0);
      const slaTier: 'zero_dropout_production' | 'dev_best_effort' =
        backend.slaTier ??
        (backendKind === 'ollama' ? 'dev_best_effort' : 'zero_dropout_production');
      const result: ProbeCommandResult = {
        ok: true,
        backend: backendKind,
        backendKind: scoreRes.backendKind,
        slaTier,
        modelId,
        modelIdSource,
        promptTemplate: effectivePromptTemplate,
        ...(backend.recommendedRadixBase !== undefined
          ? { recommendedRadixBase: backend.recommendedRadixBase }
          : {}),
        provenance,
        ...(tokenizerSafety !== undefined ? { tokenizerSafety } : {}),
        scoringProbe: {
          ok: true,
          questionId: 'probe_noul',
          promptTokens: scoreRes.promptTokens,
          outputTokens: 0,
          wanEgressBytes: 0,
          latencyMs: scoreRes.backendLatencyMs,
          optionKeyLogits: scoreRes.optionKeyLogits,
          ...(nativeEmbeddingDim !== undefined ? { nativeEmbeddingDim } : {}),
        },
        ...(embedderSummary !== undefined ? { embedder: embedderSummary } : {}),
        outputTokens: 0,
        wanEgressBytes: 0,
        durationMs,
      };

      if (parsed.booleans.has('json')) {
        io.stdout(`${JSON.stringify(result, null, 2)}\n`);
      } else {
        const lines = [
          `Probe PASS (${backendKind}/${scoreRes.backendKind}, slaTier=${slaTier}, model=${modelId} [${modelIdSource}], template=${effectivePromptTemplate}, wanEgressBytes=0)`,
          `  Provenance: ${provenance.status} (${provenance.reasonCode}${provenance.resolvedLicense ? `, license=${provenance.resolvedLicense}` : ''})`,
          `  Scoring probe: yes=${scoreRes.optionKeyLogits.yes?.toFixed(4)} no=${scoreRes.optionKeyLogits.no?.toFixed(4)} (promptTokens=${scoreRes.promptTokens}, outputTokens=0${nativeEmbeddingDim !== undefined ? `, nativeEmbeddingDim=${nativeEmbeddingDim}` : ''})`,
        ];
        if (tokenizerSafety !== undefined) {
          lines.push(
            `  Tokenizer safety: safe=${tokenizerSafety.safe} (tokenizeSupported=${tokenizerSafety.tokenizeSupported})`,
          );
        }
        if (embedderSummary !== undefined) {
          lines.push(
            `  Embedder: ${embedderSummary.modelId} (dim=${embedderSummary.dimension}, l2Norm=${embedderSummary.l2Norm.toFixed(4)})`,
          );
        }
        io.stdout(`${lines.join('\n')}\n`);
      }

      return result;
    } finally {
      if (backend !== undefined) {
        await backend.close();
      }
    }
  } finally {
    if (embedderClient !== undefined) {
      await embedderClient.close();
    }
  }
}
