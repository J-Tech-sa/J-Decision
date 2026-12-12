import path from 'node:path';
import {
  computeCanonicalSha256,
  inspectGgufHeaderFile,
  isAllowUnverifiedLocalEligible,
  parseSplitConformalArtifact,
  validateStratifiedCalibratorJson,
  verifyModelProvenance,
  WhitenedMahalanobisBallTree,
  type ModelProvenanceReport,
  type OodFeatureSource,
} from '@j-tech-sa/decision';
import {
  CliUsageError,
  DEFAULT_CLI_IO,
  parseCliFlags,
  parseOodArtifactPathFlag,
  readJsonObjectFile,
  validateCliHttpUrl,
  validateCliSocketPath,
  type CliIo,
} from './cli-utils.ts';

export interface ModelVerifyCheck {
  readonly checked: true;
  readonly ok: boolean;
  readonly path: string;
  readonly attestedLocalOverride: boolean;
  readonly report?: ModelProvenanceReport;
  readonly error?: string;
}

export interface ArtifactDigestCheck {
  readonly checked: true;
  readonly ok: boolean;
  readonly path: string;
  readonly artifactSha256?: string;
  readonly featureSource?: OodFeatureSource;
  readonly dimension?: number;
  readonly stratifyByCardinality?: boolean;
  readonly hierarchicalParent?: string;
  readonly recommendedUsePriorDebiasing?: boolean;
  readonly objective?: string;
  readonly error?: string;
}

export interface WanPolicyCheck {
  readonly ok: boolean;
  readonly wanEgressBytes: 0;
  readonly endpointChecked?: string;
  readonly error?: string;
}

export interface VerifyCommandResult {
  readonly ok: boolean;
  readonly exitCode: 0 | 1;
  readonly wanEgressBytes: 0;
  readonly checks: {
    readonly model?: ModelVerifyCheck;
    readonly calibrator?: ArtifactDigestCheck;
    readonly conformal?: ArtifactDigestCheck;
    readonly ood?: ArtifactDigestCheck;
    readonly wanPolicy: WanPolicyCheck;
  };
}

const VERIFY_FLAGS = {
  valueFlags: new Set(['model', 'model-license', 'calibrator', 'conformal', 'ood', 'ood-index', 'url', 'socket']),
  booleanFlags: new Set(['allow-non-osi-license', 'allow-unverified-local', 'allow-lan', 'json']),
};

export const VERIFY_USAGE = `Usage: j-decision verify [options]

Options:
  --model <path.gguf>         Inspect GGUF v2/v3 header against Gate J & non-PRC rules
  --model-license <spdx>      Optional explicit SPDX license identifier for Gate J
  --calibrator <path.json>    Verify StratifiedTemperatureCalibrator SHA-256 & schema
  --conformal <path.json>     Verify SplitConformalArtifact SHA-256 & schema
  --ood <path.json>           Verify OodIndexArtifact SHA-256, featureSource & dimension
  --ood-index <path.json>     Alias for --ood
  --url <http(s)://127.0.0.1> Verify endpoint complies with 0.0 B WAN egress policy
  --socket <path.sock>        Verify local POSIX socket target
  --allow-lan                 Allow RFC1918/mDNS LAN hosts with --url (still 0.0 B WAN)
  --allow-non-osi-license     Opt-in to non-PRC community-licensed weights (e.g. Llama-3.1/3.3; PRC & copyleft still blocked)
  --allow-unverified-local    Allow non-PRC local weights lacking Gate J license metadata
  --json                      Print structured JSON report to stdout
`;

function verifyCalibratorObject(raw: Record<string, unknown>, filePath: string): ArtifactDigestCheck {
  if (typeof raw.artifactSha256 !== 'string' || raw.artifactSha256.length !== 64) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      error: 'Calibrator artifact is missing 64-hex artifactSha256 digest.',
    };
  }
  try {
    const cal = validateStratifiedCalibratorJson(raw);
    return {
      checked: true,
      ok: true,
      path: filePath,
      artifactSha256: cal.artifactSha256,
      ...(cal.stratifyByCardinality !== undefined
        ? { stratifyByCardinality: cal.stratifyByCardinality }
        : {}),
      ...(cal.hierarchicalParent !== undefined ? { hierarchicalParent: cal.hierarchicalParent } : {}),
      ...(cal.recommendedUsePriorDebiasing !== undefined
        ? { recommendedUsePriorDebiasing: cal.recommendedUsePriorDebiasing }
        : {}),
      ...(cal.objective !== undefined ? { objective: cal.objective } : {}),
    };
  } catch (err) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      ...(typeof raw.artifactSha256 === 'string' && raw.artifactSha256.length === 64
        ? { artifactSha256: raw.artifactSha256 }
        : {}),
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function verifyConformalObject(raw: Record<string, unknown>, filePath: string): ArtifactDigestCheck {
  if (raw.schemaVersion !== 1) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      error: `Expected schemaVersion 1, got ${String(raw.schemaVersion)}.`,
    };
  }
  if (typeof raw.artifactSha256 !== 'string' || raw.artifactSha256.length !== 64) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      error: 'Conformal artifact is missing 64-hex artifactSha256 digest.',
    };
  }
  try {
    const parsed = parseSplitConformalArtifact(raw);
    const { artifactSha256, ...rest } = parsed;
    const expected = computeCanonicalSha256(rest);
    if (expected !== raw.artifactSha256) {
      return {
        checked: true,
        ok: false,
        path: filePath,
        artifactSha256: raw.artifactSha256,
        error: `Conformal SHA-256 mismatch (expected ${expected}, found ${raw.artifactSha256}).`,
      };
    }
    return {
      checked: true,
      ok: true,
      path: filePath,
      artifactSha256,
    };
  } catch (err) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

function verifyOodObject(raw: Record<string, unknown>, filePath: string): ArtifactDigestCheck {
  try {
    const tree = WhitenedMahalanobisBallTree.fromJSON(raw);
    const sourceDim = tree.inputDimension ?? tree.dimension;
    if (
      tree.featureSource === 'signed_ngram_jl_128d' &&
      (sourceDim !== 128 ||
        !Number.isInteger(tree.dimension) ||
        tree.dimension < 1 ||
        tree.dimension > 128)
    ) {
      return {
        checked: true,
        ok: false,
        path: filePath,
        artifactSha256: tree.artifactSha256,
        featureSource: tree.featureSource,
        dimension: tree.dimension,
        error: `signed_ngram_jl_128d OOD index must have source dimension 128 and projected dimension in [1, 128] (got sourceDim=${sourceDim}, dimension=${tree.dimension}).`,
      };
    }
    const artifact = tree.toJSON();
    const allFinite =
      Number.isFinite(artifact.thresholdTau) &&
      Number.isFinite(artifact.shrinkageBeta) &&
      artifact.mean.every((v) => Number.isFinite(v)) &&
      artifact.whiteningMatrix.every((v) => Number.isFinite(v)) &&
      artifact.prototypes.every((row) => row.every((v) => Number.isFinite(v)));
    if (!allFinite) {
      return {
        checked: true,
        ok: false,
        path: filePath,
        artifactSha256: tree.artifactSha256,
        featureSource: tree.featureSource,
        dimension: tree.dimension,
        error: 'OOD artifact contains non-finite numeric entries.',
      };
    }
    return {
      checked: true,
      ok: true,
      path: filePath,
      artifactSha256: tree.artifactSha256,
      featureSource: tree.featureSource,
      dimension: tree.dimension,
    };
  } catch (err) {
    return {
      checked: true,
      ok: false,
      path: filePath,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

/**
 * Executes `j-decision verify`: checks GGUF provenance (Wall #9 hardened),
 * artifact SHA-256 digests, OOD featureSource/dimension consistency,
 * and local `0.0 B` WAN egress policy.
 */
export async function runVerifyCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<VerifyCommandResult> {
  const parsed = parseCliFlags(args, VERIFY_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(VERIFY_USAGE);
    throw new CliUsageError('Help requested.');
  }

  const modelPath = parsed.values.get('model');
  const modelLicense = parsed.values.get('model-license');
  const calibratorPath = parsed.values.get('calibrator');
  const conformalPath = parsed.values.get('conformal');
  const oodPath = parseOodArtifactPathFlag(parsed);
  const url = parsed.values.get('url');
  const socket = parsed.values.get('socket');
  const allowNonOsiLicense = parsed.booleans.has('allow-non-osi-license');
  const allowUnverifiedLocal = parsed.booleans.has('allow-unverified-local');
  const allowLan = parsed.booleans.has('allow-lan');

  if (
    modelPath === undefined &&
    calibratorPath === undefined &&
    conformalPath === undefined &&
    oodPath === undefined &&
    url === undefined &&
    socket === undefined
  ) {
    throw new CliUsageError(
      'Specify at least one verification target (--model, --calibrator, --conformal, --ood, --url, or --socket).',
    );
  }

  let modelCheck: ModelVerifyCheck | undefined;
  if (modelPath !== undefined) {
    try {
      const header = await inspectGgufHeaderFile(modelPath);
      const report = verifyModelProvenance(
        {
          header,
          fileName: path.basename(modelPath),
          ...(modelLicense !== undefined ? { license: modelLicense } : {}),
        },
        {
          ...(allowNonOsiLicense ? { allowNonOsiLicense } : {}),
        },
      );

      const eligibleOverride = allowUnverifiedLocal && isAllowUnverifiedLocalEligible(report);
      const ok =
        !header.isPickle &&
        header.valid &&
        !report.prcFlagged &&
        (report.trusted || eligibleOverride);
      const attestedLocalOverride = !report.trusted && eligibleOverride;

      modelCheck = {
        checked: true,
        ok,
        path: modelPath,
        attestedLocalOverride,
        report,
      };
    } catch (err) {
      modelCheck = {
        checked: true,
        ok: false,
        path: modelPath,
        attestedLocalOverride: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  let calibratorCheck: ArtifactDigestCheck | undefined;
  if (calibratorPath !== undefined) {
    try {
      const obj = await readJsonObjectFile(calibratorPath);
      calibratorCheck = verifyCalibratorObject(obj, calibratorPath);
    } catch (err) {
      calibratorCheck = {
        checked: true,
        ok: false,
        path: calibratorPath,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  let conformalCheck: ArtifactDigestCheck | undefined;
  if (conformalPath !== undefined) {
    try {
      const obj = await readJsonObjectFile(conformalPath);
      conformalCheck = verifyConformalObject(obj, conformalPath);
    } catch (err) {
      conformalCheck = {
        checked: true,
        ok: false,
        path: conformalPath,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  let oodCheck: ArtifactDigestCheck | undefined;
  if (oodPath !== undefined) {
    try {
      const obj = await readJsonObjectFile(oodPath);
      oodCheck = verifyOodObject(obj, oodPath);
    } catch (err) {
      oodCheck = {
        checked: true,
        ok: false,
        path: oodPath,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  const wanErrors: string[] = [];
  const checkedEndpoints: string[] = [];
  if (url !== undefined) {
    checkedEndpoints.push(url);
    try {
      validateCliHttpUrl(url, allowLan, '--url');
    } catch (err) {
      wanErrors.push(err instanceof Error ? err.message : String(err));
    }
  }
  if (socket !== undefined) {
    checkedEndpoints.push(socket);
    try {
      validateCliSocketPath(socket, '--socket');
    } catch (err) {
      wanErrors.push(err instanceof Error ? err.message : String(err));
    }
  }

  const wanPolicy: WanPolicyCheck = {
    ok: wanErrors.length === 0,
    wanEgressBytes: 0,
    ...(checkedEndpoints.length > 0 ? { endpointChecked: checkedEndpoints.join(', ') } : {}),
    ...(wanErrors.length > 0 ? { error: wanErrors.join(' ') } : {}),
  };

  const allOk =
    wanPolicy.ok &&
    (modelCheck?.ok ?? true) &&
    (calibratorCheck?.ok ?? true) &&
    (conformalCheck?.ok ?? true) &&
    (oodCheck?.ok ?? true);

  const result: VerifyCommandResult = {
    ok: allOk,
    exitCode: allOk ? 0 : 1,
    wanEgressBytes: 0,
    checks: {
      ...(modelCheck !== undefined ? { model: modelCheck } : {}),
      ...(calibratorCheck !== undefined ? { calibrator: calibratorCheck } : {}),
      ...(conformalCheck !== undefined ? { conformal: conformalCheck } : {}),
      ...(oodCheck !== undefined ? { ood: oodCheck } : {}),
      wanPolicy,
    },
  };

  if (parsed.booleans.has('json')) {
    io.stdout(`${JSON.stringify(result, null, 2)}\n`);
  } else {
    const lines = [`Verification: ${allOk ? 'PASS' : 'FAIL'} (wanEgressBytes=0)`];
    if (modelCheck !== undefined) {
      const detail =
        modelCheck.report !== undefined
          ? `[${modelCheck.report.reasonCode}]${modelCheck.attestedLocalOverride ? ' (local override)' : ''}`
          : `(${modelCheck.error ?? 'error'})`;
      lines.push(
        `  Model (${modelCheck.path}): ${modelCheck.ok ? 'PASS' : 'FAIL'} ${detail}`,
      );
    }
    if (calibratorCheck !== undefined) {
      lines.push(
        `  Calibrator (${calibratorCheck.path}): ${calibratorCheck.ok ? 'PASS' : `FAIL (${calibratorCheck.error})`}`,
      );
    }
    if (conformalCheck !== undefined) {
      lines.push(
        `  Conformal (${conformalCheck.path}): ${conformalCheck.ok ? 'PASS' : `FAIL (${conformalCheck.error})`}`,
      );
    }
    if (oodCheck !== undefined) {
      lines.push(
        `  OOD (${oodCheck.path}): ${
          oodCheck.ok
            ? `PASS (${oodCheck.featureSource}, dim=${oodCheck.dimension})`
            : `FAIL (${oodCheck.error})`
        }`,
      );
    }
    if (!wanPolicy.ok) {
      lines.push(`  WAN Policy: FAIL (${wanPolicy.error})`);
    }
    io.stdout(`${lines.join('\n')}\n`);
  }

  return result;
}
