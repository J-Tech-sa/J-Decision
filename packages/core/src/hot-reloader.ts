import {
  createHash,
  createPrivateKey,
  createPublicKey,
  sign as cryptoSign,
  verify as cryptoVerify,
  type KeyObject,
} from 'node:crypto';
import { constants as fsConstants } from 'node:fs';
import { lstat, open } from 'node:fs/promises';
import path from 'node:path';
import {
  validateStratifiedCalibratorJson,
  type StratifiedTemperatureCalibrator,
} from './calibration.ts';
import {
  parseSplitConformalArtifact,
  type SplitConformalArtifact,
} from './conformal.ts';
import { WhitenedMahalanobisBallTree } from './ood-ball-tree.ts';
import {
  DecisionValidationError,
  computeCanonicalSha256,
  normalizeForReceiptHash,
} from './schema.ts';

export interface ArtifactBundleFileEntry {
  readonly path: string;
  readonly sha256: string;
}

export interface ArtifactBundleArtifactsMap {
  readonly calibrator?: ArtifactBundleFileEntry;
  readonly cotCalibrator?: ArtifactBundleFileEntry;
  readonly conformal?: ArtifactBundleFileEntry;
  readonly cotConformal?: ArtifactBundleFileEntry;
  readonly oodIndex?: ArtifactBundleFileEntry;
}

export interface ArtifactBundleManifest {
  readonly schemaVersion: 1;
  readonly bundleId: string;
  readonly generatedAtIso: string;
  readonly keyId: string;
  readonly sigAlg: 'ed25519';
  readonly signature: string;
  readonly artifacts: ArtifactBundleArtifactsMap;
}

export interface ArtifactBundleSha256Map {
  readonly manifest?: string;
  readonly calibrator?: string;
  readonly cotCalibrator?: string;
  readonly conformal?: string;
  readonly cotConformal?: string;
  readonly oodIndex?: string;
}

export interface HotReloadArtifactSnapshot {
  readonly calibrator?: StratifiedTemperatureCalibrator;
  readonly cotCalibrator?: StratifiedTemperatureCalibrator;
  readonly conformalQuantiles?: SplitConformalArtifact;
  readonly cotConformalQuantiles?: SplitConformalArtifact;
  readonly oodTree?: WhitenedMahalanobisBallTree;
  readonly bundleId?: string;
  readonly artifactSha256s?: ArtifactBundleSha256Map;
  readonly loadedAtIso?: string;
  readonly revision: number;
}

export interface HotReloaderStats {
  readonly revision: number;
  readonly errorCount: number;
  readonly lastError?: string;
}

export interface ArtifactHotReloaderOptions {
  readonly calibrationPath?: string;
  readonly cotCalibrationPath?: string;
  readonly conformalPath?: string;
  readonly cotConformalPath?: string;
  readonly oodIndexPath?: string;
  /** Atomic signed bundle manifest (`manifest.json`) coordinating all artifacts in one swap. */
  readonly manifestPath?: string;
  /** Single Ed25519 public key (PEM string, Buffer, or KeyObject) for verifying `manifest.json`. */
  readonly ed25519PublicKeyPem?: string | Buffer | KeyObject;
  /** Map of `keyId -> Ed25519 public key` for verifying signed `manifest.json` across key rotations. */
  readonly ed25519PublicKeys?: Readonly<Record<string, string | Buffer | KeyObject>>;
  /** Require Ed25519 signature verification when `manifestPath` is configured (default: `true`). */
  readonly requireSignedManifest?: boolean;
  readonly pollIntervalMs?: number;
  readonly conformalAlpha?: number;
  readonly validateSnapshot?: (snapshot: HotReloadArtifactSnapshot) => void;
  readonly onReload?: (snapshot: HotReloadArtifactSnapshot) => void;
  readonly onError?: (error: Error) => void;
}

export interface HotReloadResult {
  readonly ok: boolean;
  readonly changed: boolean;
  readonly revision: number;
  readonly snapshot: HotReloadArtifactSnapshot;
  readonly error?: Error;
}

export interface ArtifactHotReloader {
  reloadNow(): Promise<HotReloadResult>;
  getSnapshot(): HotReloadArtifactSnapshot;
  getStats(): HotReloaderStats;
  registerValidator?(validator: (snapshot: HotReloadArtifactSnapshot) => void): void;
  start(): void;
  stop(): void;
  isRunning(): boolean;
}

interface FileFingerprint {
  readonly mtimeMs: number;
  readonly size: number;
  readonly ino: number;
}

const MAX_ARTIFACT_FILE_BYTES = 64 * 1024 * 1024;
const SHA256_HEX_REGEX = /^[0-9a-f]{64}$/;
const BUNDLE_MANIFEST_SIGNING_PREFIX = 'j-decision-bundle-manifest-v1:';

function sameFingerprint(a: FileFingerprint | undefined, b: FileFingerprint | undefined): boolean {
  if (a === undefined || b === undefined) {
    return a === b;
  }
  return a.mtimeMs === b.mtimeMs && a.size === b.size && a.ino === b.ino;
}

function asEd25519PublicKey(key: string | Buffer | KeyObject, label: string): KeyObject {
  const keyObj =
    typeof key === 'string' || Buffer.isBuffer(key) ? createPublicKey(key) : key;
  if (keyObj.asymmetricKeyType !== 'ed25519') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `${label} must be an Ed25519 public key (got ${String(keyObj.asymmetricKeyType)}).`,
    );
  }
  return keyObj;
}

function asEd25519PrivateKey(key: string | Buffer | KeyObject, label: string): KeyObject {
  const keyObj =
    typeof key === 'string' || Buffer.isBuffer(key) ? createPrivateKey(key) : key;
  if (keyObj.asymmetricKeyType !== 'ed25519') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `${label} must be an Ed25519 private key (got ${String(keyObj.asymmetricKeyType)}).`,
    );
  }
  return keyObj;
}

function computeManifestSigningMessage(
  manifest: Omit<ArtifactBundleManifest, 'signature'>,
): Buffer {
  const canonicalDigest = computeCanonicalSha256(
    normalizeForReceiptHash({
      schemaVersion: manifest.schemaVersion,
      bundleId: manifest.bundleId,
      generatedAtIso: manifest.generatedAtIso,
      keyId: manifest.keyId,
      sigAlg: manifest.sigAlg,
      artifacts: manifest.artifacts,
    }),
  );
  return Buffer.from(`${BUNDLE_MANIFEST_SIGNING_PREFIX}${canonicalDigest}`, 'utf8');
}

function validateManifestEntry(raw: unknown, field: string): ArtifactBundleFileEntry {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Artifact bundle manifest field "artifacts.${field}" must be an object.`,
    );
  }
  const obj = raw as Record<string, unknown>;
  if (
    typeof obj.path !== 'string' ||
    obj.path.trim().length === 0 ||
    obj.path.includes('\0') ||
    path.isAbsolute(obj.path)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Artifact bundle manifest field "artifacts.${field}.path" must be a relative non-empty path.`,
    );
  }
  if (typeof obj.sha256 !== 'string' || !SHA256_HEX_REGEX.test(obj.sha256.toLowerCase())) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Artifact bundle manifest field "artifacts.${field}.sha256" must be a 64-char hex SHA-256 digest.`,
    );
  }
  return {
    path: obj.path,
    sha256: obj.sha256.toLowerCase(),
  };
}

function parseArtifactBundleManifest(raw: unknown): ArtifactBundleManifest {
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest must be a JSON object.',
    );
  }
  const obj = raw as Record<string, unknown>;
  if (obj.schemaVersion !== 1) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Unsupported artifact bundle manifest schemaVersion "${String(obj.schemaVersion)}" (expected 1).`,
    );
  }
  if (typeof obj.bundleId !== 'string' || obj.bundleId.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "bundleId" must be a non-empty string.',
    );
  }
  if (typeof obj.generatedAtIso !== 'string' || !Number.isFinite(Date.parse(obj.generatedAtIso))) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "generatedAtIso" must be a valid ISO-8601 timestamp.',
    );
  }
  if (typeof obj.keyId !== 'string' || obj.keyId.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "keyId" must be a non-empty string.',
    );
  }
  if (obj.sigAlg !== 'ed25519') {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Unsupported artifact bundle manifest sigAlg "${String(obj.sigAlg)}" (expected "ed25519").`,
    );
  }
  if (typeof obj.signature !== 'string' || obj.signature.trim().length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "signature" must be a non-empty Base64 Ed25519 signature.',
    );
  }
  if (typeof obj.artifacts !== 'object' || obj.artifacts === null || Array.isArray(obj.artifacts)) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "artifacts" must be a JSON object.',
    );
  }
  const artObj = obj.artifacts as Record<string, unknown>;
  const allowedSlots = ['calibrator', 'cotCalibrator', 'conformal', 'cotConformal', 'oodIndex'] as const;
  for (const key of Object.keys(artObj)) {
    if (!(allowedSlots as readonly string[]).includes(key)) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Unknown artifact slot "${key}" in bundle manifest.`,
      );
    }
  }
  const artifacts: ArtifactBundleArtifactsMap = {
    ...(artObj.calibrator !== undefined
      ? { calibrator: validateManifestEntry(artObj.calibrator, 'calibrator') }
      : {}),
    ...(artObj.cotCalibrator !== undefined
      ? { cotCalibrator: validateManifestEntry(artObj.cotCalibrator, 'cotCalibrator') }
      : {}),
    ...(artObj.conformal !== undefined
      ? { conformal: validateManifestEntry(artObj.conformal, 'conformal') }
      : {}),
    ...(artObj.cotConformal !== undefined
      ? { cotConformal: validateManifestEntry(artObj.cotConformal, 'cotConformal') }
      : {}),
    ...(artObj.oodIndex !== undefined
      ? { oodIndex: validateManifestEntry(artObj.oodIndex, 'oodIndex') }
      : {}),
  };
  if (Object.keys(artifacts).length === 0) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest "artifacts" must specify at least one artifact entry.',
    );
  }
  return {
    schemaVersion: 1,
    bundleId: obj.bundleId,
    generatedAtIso: obj.generatedAtIso,
    keyId: obj.keyId,
    sigAlg: 'ed25519',
    signature: obj.signature,
    artifacts,
  };
}

/**
 * Signs an atomic `ArtifactBundleManifest` using an Ed25519 private key.
 */
export function signArtifactBundleManifest(input: {
  readonly bundleId: string;
  readonly generatedAtIso?: string;
  readonly keyId: string;
  readonly artifacts: ArtifactBundleArtifactsMap;
  readonly privateKeyPem: string | Buffer | KeyObject;
}): ArtifactBundleManifest {
  const privKey = asEd25519PrivateKey(input.privateKeyPem, 'privateKeyPem');
  const unsigned: Omit<ArtifactBundleManifest, 'signature'> = {
    schemaVersion: 1,
    bundleId: input.bundleId,
    generatedAtIso: input.generatedAtIso ?? new Date().toISOString(),
    keyId: input.keyId,
    sigAlg: 'ed25519',
    artifacts: input.artifacts,
  };
  const parsedUnsigned = parseArtifactBundleManifest({
    ...unsigned,
    signature: 'placeholder',
  });
  const msg = computeManifestSigningMessage({
    schemaVersion: parsedUnsigned.schemaVersion,
    bundleId: parsedUnsigned.bundleId,
    generatedAtIso: parsedUnsigned.generatedAtIso,
    keyId: parsedUnsigned.keyId,
    sigAlg: parsedUnsigned.sigAlg,
    artifacts: parsedUnsigned.artifacts,
  });
  const sig = cryptoSign(null, msg, privKey).toString('base64');
  return {
    ...parsedUnsigned,
    signature: sig,
  };
}

/**
 * Verifies an Ed25519-signed `ArtifactBundleManifest` against a single public key or key map.
 */
export function verifyArtifactBundleManifest(
  rawManifest: unknown,
  publicKeys:
    | string
    | Buffer
    | KeyObject
    | Readonly<Record<string, string | Buffer | KeyObject>>,
): ArtifactBundleManifest {
  const manifest = parseArtifactBundleManifest(rawManifest);
  let pubKeyObj: KeyObject | undefined;
  if (
    typeof publicKeys === 'string' ||
    Buffer.isBuffer(publicKeys) ||
    (typeof publicKeys === 'object' && publicKeys !== null && 'asymmetricKeyType' in publicKeys)
  ) {
    pubKeyObj = asEd25519PublicKey(publicKeys as string | Buffer | KeyObject, 'ed25519PublicKey');
  } else {
    const map = publicKeys as Readonly<Record<string, string | Buffer | KeyObject>>;
    const rawKey = Object.hasOwn(map, manifest.keyId) ? map[manifest.keyId] : undefined;
    if (rawKey === undefined) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Unknown Ed25519 keyId "${manifest.keyId}" in artifact bundle manifest.`,
      );
    }
    pubKeyObj = asEd25519PublicKey(rawKey, `ed25519PublicKeys["${manifest.keyId}"]`);
  }

  let sigBytes: Buffer;
  try {
    sigBytes = Buffer.from(manifest.signature, 'base64');
  } catch {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest signature is not valid Base64.',
    );
  }
  if (sigBytes.length !== 64 || sigBytes.toString('base64') !== manifest.signature) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Artifact bundle manifest signature must be a canonical 64-byte Base64 Ed25519 signature.',
    );
  }
  const msg = computeManifestSigningMessage({
    schemaVersion: manifest.schemaVersion,
    bundleId: manifest.bundleId,
    generatedAtIso: manifest.generatedAtIso,
    keyId: manifest.keyId,
    sigAlg: manifest.sigAlg,
    artifacts: manifest.artifacts,
  });
  const ok = cryptoVerify(null, msg, pubKeyObj, sigBytes);
  if (!ok) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Ed25519 signature verification failed for artifact bundle manifest "${manifest.bundleId}" (keyId="${manifest.keyId}").`,
    );
  }
  return manifest;
}

async function readRegularFileNoFollow(filePath: string): Promise<{
  readonly text: string;
  readonly sha256: string;
  readonly fingerprint: FileFingerprint;
}> {
  const fh = await open(
    filePath,
    fsConstants.O_RDONLY | fsConstants.O_NOFOLLOW | fsConstants.O_NONBLOCK,
  );
  try {
    const st = await fh.stat();
    if (!st.isFile()) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Refusing non-regular artifact file "${filePath}".`,
      );
    }
    if (st.size > MAX_ARTIFACT_FILE_BYTES) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Artifact file "${filePath}" exceeds ${MAX_ARTIFACT_FILE_BYTES} bytes.`,
      );
    }
    const buf = await fh.readFile();
    if (buf.byteLength > MAX_ARTIFACT_FILE_BYTES) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Artifact file "${filePath}" exceeds ${MAX_ARTIFACT_FILE_BYTES} bytes.`,
      );
    }
    const sha256 = createHash('sha256').update(buf).digest('hex');
    return {
      text: buf.toString('utf8'),
      sha256,
      fingerprint: {
        mtimeMs: st.mtimeMs,
        size: st.size,
        ino: st.ino,
      },
    };
  } finally {
    await fh.close();
  }
}

async function getFingerprintNoFollow(filePath: string): Promise<FileFingerprint> {
  const s = await lstat(filePath);
  if (s.isSymbolicLink() || !s.isFile()) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Refusing symlink or non-regular artifact file "${filePath}".`,
    );
  }
  return {
    mtimeMs: s.mtimeMs,
    size: s.size,
    ino: s.ino,
  };
}

async function resolveSafeManifestArtifactPath(
  manifestDir: string,
  relPath: string,
): Promise<string> {
  const resolvedRoot = path.resolve(manifestDir);
  const resolvedTarget = path.resolve(resolvedRoot, relPath);
  if (
    resolvedTarget === resolvedRoot ||
    !resolvedTarget.startsWith(`${resolvedRoot}${path.sep}`)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `Artifact bundle manifest path "${relPath}" escapes manifest directory.`,
    );
  }
  // Ensure no intermediate segment inside the bundle directory is a symlink
  const relativeFromRoot = path.relative(resolvedRoot, resolvedTarget);
  const segments = relativeFromRoot.split(path.sep);
  let cursor = resolvedRoot;
  for (let i = 0; i < segments.length - 1; i += 1) {
    cursor = path.join(cursor, segments[i]!);
    const segStat = await lstat(cursor);
    if (segStat.isSymbolicLink() || !segStat.isDirectory()) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `Artifact bundle path "${relPath}" traverses symlink or non-directory "${cursor}".`,
      );
    }
  }
  return resolvedTarget;
}

/**
 * Watches calibration/conformal/OOD artifacts (or an Ed25519-signed atomic `manifest.json` bundle)
 * on disk using `O_NOFOLLOW` and performs atomic all-or-nothing SHA-256-verified snapshot swaps so
 * corrupt, tampered, or partially written files never break live inference.
 */
export function createArtifactHotReloader(
  options: ArtifactHotReloaderOptions,
): ArtifactHotReloader {
  const pollIntervalMs = options.pollIntervalMs ?? 2_000;
  if (!Number.isFinite(pollIntervalMs) || pollIntervalMs < 20) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      `pollIntervalMs must be finite and >= 20 (got ${String(pollIntervalMs)}).`,
    );
  }
  const hasManifest = options.manifestPath !== undefined;
  const hasIndividualPaths =
    options.calibrationPath !== undefined ||
    options.cotCalibrationPath !== undefined ||
    options.conformalPath !== undefined ||
    options.cotConformalPath !== undefined ||
    options.oodIndexPath !== undefined;

  if (!hasManifest && !hasIndividualPaths) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'ArtifactHotReloader requires manifestPath or at least one of calibrationPath, cotCalibrationPath, conformalPath, cotConformalPath, or oodIndexPath.',
    );
  }
  if (hasManifest && hasIndividualPaths) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Specify either manifestPath (atomic bundle) or individual artifact paths, not both.',
    );
  }

  const requireSignedManifest = options.requireSignedManifest ?? true;
  let manifestPubKeys:
    | KeyObject
    | Readonly<Record<string, KeyObject>>
    | undefined;
  if (options.ed25519PublicKeyPem !== undefined && options.ed25519PublicKeys !== undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'Specify either ed25519PublicKeyPem or ed25519PublicKeys, not both.',
    );
  }
  if (options.ed25519PublicKeyPem !== undefined) {
    manifestPubKeys = asEd25519PublicKey(options.ed25519PublicKeyPem, 'ed25519PublicKeyPem');
  } else if (options.ed25519PublicKeys !== undefined) {
    const parsedKeys: Record<string, KeyObject> = Object.create(null) as Record<string, KeyObject>;
    const entries = Object.entries(options.ed25519PublicKeys);
    if (entries.length === 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        'ed25519PublicKeys must contain at least one keyId entry.',
      );
    }
    for (const [kId, kVal] of entries) {
      if (kId.trim().length === 0) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          'ed25519PublicKeys keys must be non-empty strings.',
        );
      }
      parsedKeys[kId] = asEd25519PublicKey(kVal, `ed25519PublicKeys["${kId}"]`);
    }
    manifestPubKeys = parsedKeys;
  }
  if (hasManifest && requireSignedManifest && manifestPubKeys === undefined) {
    throw new DecisionValidationError(
      'ERR_INVALID_PARAMETER',
      'ArtifactHotReloader manifestPath requires ed25519PublicKeyPem or ed25519PublicKeys (set requireSignedManifest: false only for non-production testing).',
    );
  }

  if (
    options.conformalAlpha !== undefined &&
    (typeof options.conformalAlpha !== 'number' ||
      !Number.isFinite(options.conformalAlpha) ||
      options.conformalAlpha <= 0 ||
      options.conformalAlpha >= 1)
  ) {
    throw new DecisionValidationError(
      'ERR_INVALID_CONFORMAL_CONFIG',
      `conformalAlpha must be strictly in (0, 1), got ${String(options.conformalAlpha)}.`,
    );
  }
  const validators: Array<(snapshot: HotReloadArtifactSnapshot) => void> = [];

  let snapshot: HotReloadArtifactSnapshot = { revision: 0 };
  let errorCount = 0;
  let lastErrorMessage: string | undefined;
  let manifestFp: FileFingerprint | undefined;
  let calFp: FileFingerprint | undefined;
  let cotCalFp: FileFingerprint | undefined;
  let confFp: FileFingerprint | undefined;
  let cotConfFp: FileFingerprint | undefined;
  let oodFp: FileFingerprint | undefined;
  let timer: ReturnType<typeof setInterval> | undefined;
  let inflight: Promise<HotReloadResult> | undefined;

  const validateAndCommit = (
    nextSnapshot: HotReloadArtifactSnapshot,
    commitFingerprints: () => void,
  ): HotReloadResult => {
    if (options.conformalAlpha !== undefined) {
      if (
        nextSnapshot.conformalQuantiles !== undefined &&
        Math.abs(nextSnapshot.conformalQuantiles.alpha - options.conformalAlpha) > 1e-6
      ) {
        throw new DecisionValidationError(
          'ERR_INVALID_CONFORMAL_CONFIG',
          `Configured conformalAlpha (${options.conformalAlpha}) does not match hot-reloaded conformal quantiles alpha (${nextSnapshot.conformalQuantiles.alpha}).`,
        );
      }
      if (
        nextSnapshot.cotConformalQuantiles !== undefined &&
        Math.abs(nextSnapshot.cotConformalQuantiles.alpha - options.conformalAlpha) > 1e-6
      ) {
        throw new DecisionValidationError(
          'ERR_INVALID_CONFORMAL_CONFIG',
          `Configured conformalAlpha (${options.conformalAlpha}) does not match hot-reloaded CoT conformal quantiles alpha (${nextSnapshot.cotConformalQuantiles.alpha}).`,
        );
      }
    }
    options.validateSnapshot?.(nextSnapshot);
    for (const validator of validators) {
      validator(nextSnapshot);
    }
    options.onReload?.(nextSnapshot);

    // Atomic commit only after all changed artifacts & transactional hooks pass
    snapshot = nextSnapshot;
    commitFingerprints();

    return {
      ok: true,
      changed: true,
      revision: snapshot.revision,
      snapshot,
    };
  };

  const performManifestReload = async (manifestPath: string): Promise<HotReloadResult> => {
    const nextManifestFp = await getFingerprintNoFollow(manifestPath);
    if (sameFingerprint(manifestFp, nextManifestFp)) {
      return {
        ok: true,
        changed: false,
        revision: snapshot.revision,
        snapshot,
      };
    }

    const manifestFile = await readRegularFileNoFollow(manifestPath);
    const parsedJson: unknown = JSON.parse(manifestFile.text);
    const manifest = requireSignedManifest
      ? verifyArtifactBundleManifest(parsedJson, manifestPubKeys!)
      : parseArtifactBundleManifest(parsedJson);

    const manifestDir = path.dirname(manifestPath);
    const loadSlot = async <T>(
      slotName: string,
      entry: ArtifactBundleFileEntry | undefined,
      parseFn: (raw: unknown) => T,
    ): Promise<{ readonly value?: T; readonly sha256?: string }> => {
      if (entry === undefined) {
        return {};
      }
      const targetPath = await resolveSafeManifestArtifactPath(manifestDir, entry.path);
      const fileData = await readRegularFileNoFollow(targetPath);
      if (fileData.sha256 !== entry.sha256) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `Artifact bundle manifest SHA-256 mismatch for "${slotName}" ("${entry.path}"): expected ${entry.sha256}, got ${fileData.sha256}.`,
        );
      }
      return {
        value: parseFn(JSON.parse(fileData.text)),
        sha256: fileData.sha256,
      };
    };

    const [calRes, cotCalRes, confRes, cotConfRes, oodRes] = await Promise.all([
      loadSlot('calibrator', manifest.artifacts.calibrator, validateStratifiedCalibratorJson),
      loadSlot('cotCalibrator', manifest.artifacts.cotCalibrator, validateStratifiedCalibratorJson),
      loadSlot('conformal', manifest.artifacts.conformal, parseSplitConformalArtifact),
      loadSlot('cotConformal', manifest.artifacts.cotConformal, parseSplitConformalArtifact),
      loadSlot('oodIndex', manifest.artifacts.oodIndex, (raw) =>
        WhitenedMahalanobisBallTree.fromJSON(raw),
      ),
    ]);

    const artifactSha256s: ArtifactBundleSha256Map = {
      manifest: manifestFile.sha256,
      ...(calRes.sha256 !== undefined ? { calibrator: calRes.sha256 } : {}),
      ...(cotCalRes.sha256 !== undefined ? { cotCalibrator: cotCalRes.sha256 } : {}),
      ...(confRes.sha256 !== undefined ? { conformal: confRes.sha256 } : {}),
      ...(cotConfRes.sha256 !== undefined ? { cotConformal: cotConfRes.sha256 } : {}),
      ...(oodRes.sha256 !== undefined ? { oodIndex: oodRes.sha256 } : {}),
    };

    const nextSnapshot: HotReloadArtifactSnapshot = {
      ...(calRes.value !== undefined ? { calibrator: calRes.value } : {}),
      ...(cotCalRes.value !== undefined ? { cotCalibrator: cotCalRes.value } : {}),
      ...(confRes.value !== undefined ? { conformalQuantiles: confRes.value } : {}),
      ...(cotConfRes.value !== undefined ? { cotConformalQuantiles: cotConfRes.value } : {}),
      ...(oodRes.value !== undefined ? { oodTree: oodRes.value } : {}),
      bundleId: manifest.bundleId,
      artifactSha256s,
      loadedAtIso: new Date().toISOString(),
      revision: snapshot.revision + 1,
    };

    return validateAndCommit(nextSnapshot, () => {
      manifestFp = manifestFile.fingerprint;
    });
  };

  const performReload = async (): Promise<HotReloadResult> => {
    try {
      if (options.manifestPath !== undefined) {
        return await performManifestReload(options.manifestPath);
      }

      const nextCalFp =
        options.calibrationPath !== undefined
          ? await getFingerprintNoFollow(options.calibrationPath)
          : undefined;
      const nextCotCalFp =
        options.cotCalibrationPath !== undefined
          ? await getFingerprintNoFollow(options.cotCalibrationPath)
          : undefined;
      const nextConfFp =
        options.conformalPath !== undefined
          ? await getFingerprintNoFollow(options.conformalPath)
          : undefined;
      const nextCotConfFp =
        options.cotConformalPath !== undefined
          ? await getFingerprintNoFollow(options.cotConformalPath)
          : undefined;
      const nextOodFp =
        options.oodIndexPath !== undefined
          ? await getFingerprintNoFollow(options.oodIndexPath)
          : undefined;

      const calChanged =
        options.calibrationPath !== undefined && !sameFingerprint(calFp, nextCalFp);
      const cotCalChanged =
        options.cotCalibrationPath !== undefined && !sameFingerprint(cotCalFp, nextCotCalFp);
      const confChanged =
        options.conformalPath !== undefined && !sameFingerprint(confFp, nextConfFp);
      const cotConfChanged =
        options.cotConformalPath !== undefined && !sameFingerprint(cotConfFp, nextCotConfFp);
      const oodChanged =
        options.oodIndexPath !== undefined && !sameFingerprint(oodFp, nextOodFp);

      if (!calChanged && !cotCalChanged && !confChanged && !cotConfChanged && !oodChanged) {
        return {
          ok: true,
          changed: false,
          revision: snapshot.revision,
          snapshot,
        };
      }

      let nextCalibrator = snapshot.calibrator;
      let nextCotCalibrator = snapshot.cotCalibrator;
      let nextConformal = snapshot.conformalQuantiles;
      let nextCotConformal = snapshot.cotConformalQuantiles;
      let nextOodTree = snapshot.oodTree;
      const prevDigests = snapshot.artifactSha256s ?? {};
      let nextCalSha = prevDigests.calibrator;
      let nextCotCalSha = prevDigests.cotCalibrator;
      let nextConfSha = prevDigests.conformal;
      let nextCotConfSha = prevDigests.cotConformal;
      let nextOodSha = prevDigests.oodIndex;

      if (calChanged && options.calibrationPath !== undefined) {
        const fileData = await readRegularFileNoFollow(options.calibrationPath);
        nextCalibrator = validateStratifiedCalibratorJson(JSON.parse(fileData.text));
        nextCalSha = fileData.sha256;
      }
      if (cotCalChanged && options.cotCalibrationPath !== undefined) {
        const fileData = await readRegularFileNoFollow(options.cotCalibrationPath);
        nextCotCalibrator = validateStratifiedCalibratorJson(JSON.parse(fileData.text));
        nextCotCalSha = fileData.sha256;
      }
      if (confChanged && options.conformalPath !== undefined) {
        const fileData = await readRegularFileNoFollow(options.conformalPath);
        nextConformal = parseSplitConformalArtifact(JSON.parse(fileData.text));
        nextConfSha = fileData.sha256;
      }
      if (cotConfChanged && options.cotConformalPath !== undefined) {
        const fileData = await readRegularFileNoFollow(options.cotConformalPath);
        nextCotConformal = parseSplitConformalArtifact(JSON.parse(fileData.text));
        nextCotConfSha = fileData.sha256;
      }
      if (oodChanged && options.oodIndexPath !== undefined) {
        const fileData = await readRegularFileNoFollow(options.oodIndexPath);
        nextOodTree = WhitenedMahalanobisBallTree.fromJSON(JSON.parse(fileData.text));
        nextOodSha = fileData.sha256;
      }

      const artifactSha256s: ArtifactBundleSha256Map = {
        ...(nextCalSha !== undefined ? { calibrator: nextCalSha } : {}),
        ...(nextCotCalSha !== undefined ? { cotCalibrator: nextCotCalSha } : {}),
        ...(nextConfSha !== undefined ? { conformal: nextConfSha } : {}),
        ...(nextCotConfSha !== undefined ? { cotConformal: nextCotConfSha } : {}),
        ...(nextOodSha !== undefined ? { oodIndex: nextOodSha } : {}),
      };

      const nextSnapshot: HotReloadArtifactSnapshot = {
        ...(nextCalibrator !== undefined ? { calibrator: nextCalibrator } : {}),
        ...(nextCotCalibrator !== undefined ? { cotCalibrator: nextCotCalibrator } : {}),
        ...(nextConformal !== undefined ? { conformalQuantiles: nextConformal } : {}),
        ...(nextCotConformal !== undefined ? { cotConformalQuantiles: nextCotConformal } : {}),
        ...(nextOodTree !== undefined ? { oodTree: nextOodTree } : {}),
        artifactSha256s,
        loadedAtIso: new Date().toISOString(),
        revision: snapshot.revision + 1,
      };

      return validateAndCommit(nextSnapshot, () => {
        calFp = nextCalFp;
        cotCalFp = nextCotCalFp;
        confFp = nextConfFp;
        cotConfFp = nextCotConfFp;
        oodFp = nextOodFp;
      });
    } catch (err) {
      const error = err instanceof Error ? err : new Error(String(err));
      errorCount += 1;
      lastErrorMessage = error.message;
      options.onError?.(error);
      return {
        ok: false,
        changed: false,
        revision: snapshot.revision,
        snapshot,
        error,
      };
    }
  };

  const reloadNow = async (): Promise<HotReloadResult> => {
    if (inflight !== undefined) {
      return inflight;
    }
    inflight = performReload().finally(() => {
      inflight = undefined;
    });
    return inflight;
  };

  return {
    reloadNow,
    getSnapshot: () => snapshot,
    getStats: () => ({
      revision: snapshot.revision,
      errorCount,
      ...(lastErrorMessage !== undefined ? { lastError: lastErrorMessage } : {}),
    }),
    registerValidator(validator: (snap: HotReloadArtifactSnapshot) => void): void {
      validators.push(validator);
    },
    start(): void {
      if (timer !== undefined) {
        return;
      }
      timer = setInterval(() => {
        void reloadNow();
      }, pollIntervalMs);
      if (typeof timer.unref === 'function') {
        timer.unref();
      }
    },
    stop(): void {
      if (timer !== undefined) {
        clearInterval(timer);
        timer = undefined;
      }
    },
    isRunning: () => timer !== undefined,
  };
}
