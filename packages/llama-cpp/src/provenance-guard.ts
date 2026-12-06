import path from 'node:path';
import { verifyModelProvenance, type ModelProvenanceReport } from '@j-tech-sa/decision';

const PLACEHOLDER_MODEL_IDS = new Set([
  'local-gguf',
  'llama-server-gbnf',
  'llama-server-native-decisions',
  'local-embedder',
  'local-model',
  'default',
  'model',
  'unknown',
  'unverified',
]);

export interface BackendProvenanceInput {
  readonly modelId?: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
}

export interface RuntimeProvenanceConfig {
  readonly modelId: string;
  readonly modelLicense?: string;
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal: boolean;
}

function modelIdsEquivalent(reported: string, configured: string): boolean {
  const repLower = reported.trim().toLowerCase();
  const cfgLower = configured.trim().toLowerCase();
  if (repLower === cfgLower) {
    return true;
  }
  const repBase = path.basename(repLower.replace(/\\/g, '/'));
  const cfgBase = path.basename(cfgLower.replace(/\\/g, '/'));
  return repBase.length > 0 && repBase === cfgBase;
}

/**
 * Verifies constructor/factory Gate J & non-PRC provenance, rejecting omitted or
 * placeholder model IDs (even when `modelLicense` is provided) unless `allowUnverifiedLocal` is true.
 */
export function verifyBackendModelProvenance(
  input: BackendProvenanceInput,
): ModelProvenanceReport {
  const trimmedId = input.modelId?.trim();
  const isPlaceholderOrMissing =
    trimmedId === undefined ||
    trimmedId.length === 0 ||
    PLACEHOLDER_MODEL_IDS.has(trimmedId.toLowerCase());

  if (isPlaceholderOrMissing) {
    if (input.modelLicense !== undefined) {
      const licReport = verifyModelProvenance(
        { license: input.modelLicense },
        {
          ...(input.allowNonOsiLicense !== undefined
            ? { allowNonOsiLicense: input.allowNonOsiLicense }
            : {}),
        },
      );
      if (licReport.reasonCode === 'ERR_LICENSE_FORBIDDEN') {
        return verifyModelProvenance(
          { license: input.modelLicense },
          {
            throwOnReject: true,
            ...(input.allowNonOsiLicense !== undefined
              ? { allowNonOsiLicense: input.allowNonOsiLicense }
              : {}),
          },
        );
      }
    }
    return verifyModelProvenance(
      {},
      {
        throwOnReject: true,
        ...(input.allowNonOsiLicense !== undefined
          ? { allowNonOsiLicense: input.allowNonOsiLicense }
          : {}),
        ...(input.allowUnverifiedLocal !== undefined
          ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
          : {}),
      },
    );
  }

  return verifyModelProvenance(
    {
      modelId: trimmedId,
      ...(input.modelLicense !== undefined ? { license: input.modelLicense } : {}),
    },
    {
      throwOnReject: true,
      ...(input.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: input.allowNonOsiLicense }
        : {}),
      ...(input.allowUnverifiedLocal !== undefined
        ? { allowUnverifiedLocal: input.allowUnverifiedLocal }
        : {}),
    },
  );
}

/**
 * Re-verifies runtime `resp.model` identifiers returned by local inference backends
 * against Gate J and non-PRC provenance rules so a swapped upstream model cannot bypass startup checks.
 */
export function assertRuntimeResponseModelProvenance(
  reportedModel: string | undefined,
  configured: RuntimeProvenanceConfig,
): void {
  if (typeof reportedModel !== 'string' || reportedModel.trim().length === 0) {
    return;
  }
  const trimmed = reportedModel.trim();
  const matchesConfigured =
    !PLACEHOLDER_MODEL_IDS.has(configured.modelId.trim().toLowerCase()) &&
    modelIdsEquivalent(trimmed, configured.modelId);

  verifyModelProvenance(
    {
      modelId: trimmed,
      ...(matchesConfigured && configured.modelLicense !== undefined
        ? { license: configured.modelLicense }
        : {}),
    },
    {
      throwOnReject: true,
      ...(configured.allowNonOsiLicense !== undefined
        ? { allowNonOsiLicense: configured.allowNonOsiLicense }
        : {}),
      allowUnverifiedLocal: configured.allowUnverifiedLocal,
    },
  );
}
