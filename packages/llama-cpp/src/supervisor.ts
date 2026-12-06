import { execFile, spawn, type ChildProcess } from 'node:child_process';
import fsSync, { constants as fsConstants } from 'node:fs';
import fs from 'node:fs/promises';
import path from 'node:path';
import { promisify } from 'node:util';
import {
  DecisionValidationError,
  inspectGgufHeaderFile,
  verifyModelProvenance,
  type ModelProvenanceReport,
} from '@j-tech-sa/decision';
import {
  LlamaServerHttpError,
  LlamaUdsHttpClient,
  validateBindHost,
  type RetryOn503Options,
} from './uds-http-client.ts';
import {
  ensurePrivateSocketDirectory,
  safeChmodSocket,
  safeUnlinkSocket,
} from './uds-socket-security.ts';

export const DEFAULT_DECISION_SERVER_PORT = 43180;

/**
 * Error thrown when a local GGUF weight or LoRA file fails Gate J or non-PRC provenance checks.
 */
export class ModelProvenanceError extends Error {
  readonly code = 'ERR_MODEL_PROVENANCE' as const;
  readonly report: ModelProvenanceReport;

  constructor(report: ModelProvenanceReport, message?: string) {
    super(message ?? report.reason);
    this.name = 'ModelProvenanceError';
    this.report = report;
  }
}

export interface LlamaDecisionSupervisorOptions {
  readonly modelPath: string;
  readonly binaryPath?: string;
  readonly socketPath?: string;
  readonly host?: string;
  readonly port?: number;
  readonly allowLanLoopbackOverride?: boolean;
  readonly allowContainerBind?: boolean;
  readonly ctxSize?: number;
  readonly batchSize?: number;
  readonly ubatchSize?: number;
  readonly flashAttn?: 'on' | 'off' | 'auto';
  readonly gpuLayers?: number;
  readonly device?: string;
  readonly threads?: number;
  readonly parallel?: number;
  readonly kvUnified?: boolean;
  readonly swaFull?: boolean;
  readonly cacheRamMib?: number;
  readonly loraPath?: string;
  readonly loraInitWithoutApply?: boolean;
  readonly disableCudaGraphs?: boolean | 'auto';
  readonly allowNonOsiLicense?: boolean;
  readonly allowUnverifiedLocal?: boolean;
  readonly startupTimeoutMs?: number;
  readonly healthPollIntervalMs?: number;
  readonly gracefulStopTimeoutMs?: number;
  readonly env?: Readonly<Record<string, string>>;
}

const ALLOWED_PROCESS_ENV_EXACT = new Set([
  'PATH',
  'HOME',
  'TMPDIR',
  'LANG',
  'TZ',
  'XDG_RUNTIME_DIR',
]);

const ALLOWED_GPU_AND_COMPUTE_ENV_EXACT = new Set([
  'CUDA_VISIBLE_DEVICES',
  'CUDA_DEVICE_ORDER',
  'CUDA_CACHE_DISABLE',
  'CUDA_CACHE_PATH',
  'CUDA_CACHE_MAXSIZE',
  'CUDA_LAUNCH_BLOCKING',
  'CUDA_MODULE_LOADING',
  'VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE',
  'ROCR_VISIBLE_DEVICES',
  'HIP_VISIBLE_DEVICES',
  'HSA_OVERRIDE_GFX_VERSION',
  'OMP_NUM_THREADS',
  'OPENBLAS_NUM_THREADS',
  'MKL_NUM_THREADS',
]);

const ALLOWED_EXTRA_ENV_BASE_EXACT = new Set(['TMPDIR', 'LANG', 'TZ']);
const LOCALE_ENV_KEY_REGEX = /^LC_[A-Z0-9_]+$/;
const SAFE_GGML_ENV_KEY_REGEX = /^GGML_[A-Z0-9_]+$/;
const UNSAFE_GGML_LOAD_KEY_REGEX = /^GGML_.*(?:PATH|DIR|LIB|PRELOAD|PLUGIN|BACKEND)/i;

function isSafeGgmlEnvKey(key: string): boolean {
  return SAFE_GGML_ENV_KEY_REGEX.test(key) && !UNSAFE_GGML_LOAD_KEY_REGEX.test(key);
}

function isAllowlistedProcessEnvKey(key: string): boolean {
  return (
    ALLOWED_PROCESS_ENV_EXACT.has(key) ||
    ALLOWED_GPU_AND_COMPUTE_ENV_EXACT.has(key) ||
    LOCALE_ENV_KEY_REGEX.test(key) ||
    isSafeGgmlEnvKey(key)
  );
}

function isAllowlistedExtraEnvKey(key: string): boolean {
  return (
    ALLOWED_EXTRA_ENV_BASE_EXACT.has(key) ||
    ALLOWED_GPU_AND_COMPUTE_ENV_EXACT.has(key) ||
    LOCALE_ENV_KEY_REGEX.test(key) ||
    isSafeGgmlEnvKey(key)
  );
}

const MAX_STDERR_TAIL_BYTES = 16 * 1024;
const execFileAsync = promisify(execFile);

const DEVICE_ID_REGEX = /^(?:CUDA|MTL|Metal|Vulkan|ROCm|SYCL)\d+$/i;
const SOFTWARE_OR_INTEL_INTEGRATED_REGEX =
  /\b(?:Intel\(R\)\s+Graphics|llvmpipe|lavapipe|Microsoft Basic Render)\b/i;
const INTEL_VENDOR_PREFIX_REGEX = /\bIntel/i;
const INTEL_INTEGRATED_SUFFIX_REGEX =
  /\b(?:UHD|Iris|HD Graphics)\b|\bGraphics\s*\((?:ARL|MTL|RPL|ADL|TGL)\)/i;

function isIntegratedOrSoftwareDevice(description: string): boolean {
  if (SOFTWARE_OR_INTEL_INTEGRATED_REGEX.test(description)) {
    return true;
  }
  const intelIdx = description.search(INTEL_VENDOR_PREFIX_REGEX);
  if (intelIdx < 0) {
    return false;
  }
  return INTEL_INTEGRATED_SUFFIX_REGEX.test(description.slice(intelIdx + 5));
}

/**
 * Selects an explicit `--device` override from `llama-server --list-devices` output
 * only when needed to bypass integrated/software adapters (e.g. `Vulkan0` Intel iGPU
 * preceding `Vulkan1` discrete GPU) or to prefer CUDA over preceding non-CUDA devices.
 */
export function selectPreferredLlamaDevice(listDevicesOutput: string): string | undefined {
  const devices: Array<{ readonly id: string; readonly desc: string }> = [];
  for (const rawLine of listDevicesOutput.split(/\r?\n/)) {
    const colonIdx = rawLine.indexOf(':');
    if (colonIdx <= 0) {
      continue;
    }
    const id = rawLine.slice(0, colonIdx).trim();
    if (!DEVICE_ID_REGEX.test(id)) {
      continue;
    }
    const desc = rawLine.slice(colonIdx + 1).trim();
    if (desc.length === 0) {
      continue;
    }
    devices.push({ id, desc });
  }
  if (devices.length === 0) {
    return undefined;
  }

  const firstDiscreteCuda = devices.find(
    (d) => /^CUDA\d+$/i.test(d.id) && !isIntegratedOrSoftwareDevice(d.desc),
  );
  if (firstDiscreteCuda !== undefined) {
    return devices[0]!.id.toUpperCase() === firstDiscreteCuda.id.toUpperCase()
      ? undefined
      : firstDiscreteCuda.id;
  }

  const firstDevice = devices[0]!;
  if (/^Vulkan\d+$/i.test(firstDevice.id) && isIntegratedOrSoftwareDevice(firstDevice.desc)) {
    const firstDiscreteVulkan = devices.find(
      (d) => /^Vulkan\d+$/i.test(d.id) && !isIntegratedOrSoftwareDevice(d.desc),
    );
    if (firstDiscreteVulkan !== undefined) {
      return firstDiscreteVulkan.id;
    }
  }

  return undefined;
}

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function appendBoundedStderr(current: string, chunk: Buffer | string): string {
  const next = current + (typeof chunk === 'string' ? chunk : chunk.toString('utf8'));
  if (next.length <= MAX_STDERR_TAIL_BYTES) {
    return next;
  }
  return next.slice(next.length - MAX_STDERR_TAIL_BYTES);
}

/**
 * Process supervisor for local `llama-server` instances with fail-closed
 * GGUF Gate J / non-PRC provenance validation, safe loopback/UDS defaults,
 * and scrubbed air-gapped child environments.
 */
export class LlamaDecisionSupervisor {
  readonly modelPath: string;
  readonly binaryPath: string;
  readonly socketPath?: string;
  readonly host: string;
  readonly port: number;
  readonly allowLanLoopbackOverride: boolean;
  readonly allowContainerBind: boolean;
  readonly ctxSize: number;
  readonly batchSize: number;
  readonly ubatchSize: number;
  readonly flashAttn: 'on' | 'off' | 'auto';
  readonly gpuLayers?: number;
  readonly device?: string;
  readonly threads?: number;
  readonly parallel?: number;
  readonly kvUnified?: boolean;
  readonly swaFull?: boolean;
  readonly cacheRamMib?: number;
  readonly loraPath?: string;
  readonly loraInitWithoutApply: boolean;
  readonly disableCudaGraphs: boolean | 'auto';
  readonly allowNonOsiLicense: boolean;
  readonly allowUnverifiedLocal: boolean;
  readonly startupTimeoutMs: number;
  readonly healthPollIntervalMs: number;
  readonly gracefulStopTimeoutMs: number;

  private readonly extraEnv?: Readonly<Record<string, string>>;
  private child: ChildProcess | undefined;
  private exitInfo: { readonly code: number | null; readonly signal: NodeJS.Signals | null } | undefined;
  private spawnError: Error | undefined;
  private resolvedAutoDevice: string | undefined;
  private stderrTail = '';
  private socketPermStopper: (() => void) | undefined;

  constructor(options: LlamaDecisionSupervisorOptions) {
    if (typeof options.modelPath !== 'string' || options.modelPath.trim().length === 0) {
      throw new Error('LlamaDecisionSupervisor requires a non-empty modelPath.');
    }

    const ctxSize = options.ctxSize ?? 4096;
    const batchSize = options.batchSize ?? 512;
    const ubatchSize = options.ubatchSize ?? 512;
    const port = options.port ?? DEFAULT_DECISION_SERVER_PORT;
    const startupTimeoutMs = options.startupTimeoutMs ?? 30_000;
    const healthPollIntervalMs = options.healthPollIntervalMs ?? 150;
    const gracefulStopTimeoutMs = options.gracefulStopTimeoutMs ?? 5_000;

    if (!Number.isInteger(ctxSize) || ctxSize < 128) {
      throw new Error(`Invalid ctxSize "${ctxSize}"; expected integer >= 128.`);
    }
    if (!Number.isInteger(batchSize) || batchSize < 1) {
      throw new Error(`Invalid batchSize "${batchSize}"; expected integer >= 1.`);
    }
    if (!Number.isInteger(ubatchSize) || ubatchSize < 1) {
      throw new Error(`Invalid ubatchSize "${ubatchSize}"; expected integer >= 1.`);
    }
    if (!Number.isInteger(port) || port < 1 || port > 65535) {
      throw new Error(`Invalid port "${port}"; expected integer in [1, 65535].`);
    }

    const allowLan = options.allowLanLoopbackOverride ?? false;
    const allowContainerBind = options.allowContainerBind ?? false;
    const rawHost = options.host ?? '127.0.0.1';
    if (options.socketPath === undefined) {
      const validated = validateBindHost(rawHost, allowLan || allowContainerBind);
      this.host = validated.bareHost;
    } else {
      const sock = options.socketPath.trim();
      if (sock.length === 0 || sock.includes('\0')) {
        throw new Error('Invalid socketPath provided to LlamaDecisionSupervisor.');
      }
      if (!sock.endsWith('.sock')) {
        throw new Error(
          `Invalid socketPath "${sock}": llama-server --host UDS parser requires socketPath to end with ".sock".`,
        );
      }
      const sockByteLen = Buffer.byteLength(sock, 'utf8');
      if (sockByteLen > 107) {
        throw new Error(
          `Invalid socketPath "${sock}" (${sockByteLen} UTF-8 bytes): POSIX sun_path must be <= 107 UTF-8 bytes.`,
        );
      }
      this.socketPath = sock;
      this.host = rawHost;
    }

    if (options.loraPath !== undefined && options.loraPath.trim().length === 0) {
      throw new Error('loraPath must be non-empty when provided.');
    }
    if (options.device !== undefined) {
      const trimmedDevice = options.device.trim();
      if (trimmedDevice.length === 0 || /[\0\r\n]/.test(options.device)) {
        throw new Error('Invalid device provided to LlamaDecisionSupervisor.');
      }
      this.device = trimmedDevice;
    }

    this.modelPath = options.modelPath;
    if (options.binaryPath !== undefined) {
      const trimmedBin = options.binaryPath.trim();
      if (trimmedBin.length === 0 || /[\0\r\n]/.test(options.binaryPath)) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          'Invalid binaryPath provided to LlamaDecisionSupervisor.',
        );
      }
      if (!path.isAbsolute(trimmedBin)) {
        throw new DecisionValidationError(
          'ERR_INVALID_PARAMETER',
          `LlamaDecisionSupervisor binaryPath must be an absolute path (refusing relative or unqualified PATH lookup): "${options.binaryPath}".`,
        );
      }
      this.binaryPath = path.resolve(trimmedBin);
    } else {
      this.binaryPath = 'llama-server';
    }
    this.port = port;
    this.allowLanLoopbackOverride = allowLan;
    this.allowContainerBind = allowContainerBind;
    this.loraInitWithoutApply = options.loraInitWithoutApply ?? false;
    this.disableCudaGraphs = options.disableCudaGraphs ?? 'auto';
    this.ctxSize = ctxSize;
    this.batchSize = batchSize;
    this.ubatchSize = ubatchSize;
    this.flashAttn = options.flashAttn ?? 'on';
    this.allowNonOsiLicense = options.allowNonOsiLicense ?? false;
    this.allowUnverifiedLocal = options.allowUnverifiedLocal ?? false;
    this.startupTimeoutMs = startupTimeoutMs;
    this.healthPollIntervalMs = healthPollIntervalMs;
    this.gracefulStopTimeoutMs = gracefulStopTimeoutMs;

    if (options.gpuLayers !== undefined) {
      this.gpuLayers = options.gpuLayers;
    }
    if (options.threads !== undefined) {
      this.threads = options.threads;
    }
    if (options.parallel !== undefined) {
      this.parallel = options.parallel;
    }
    if (options.kvUnified !== undefined) {
      this.kvUnified = options.kvUnified;
    }
    if (options.swaFull !== undefined) {
      this.swaFull = options.swaFull;
    }
    if (options.cacheRamMib !== undefined) {
      if (!Number.isInteger(options.cacheRamMib) || options.cacheRamMib < -1) {
        throw new Error(`Invalid cacheRamMib (${String(options.cacheRamMib)}); expected integer >= -1.`);
      }
      this.cacheRamMib = options.cacheRamMib;
    }
    if (options.loraPath !== undefined) {
      this.loraPath = options.loraPath;
    }
    if (options.env !== undefined) {
      this.extraEnv = options.env;
    }
  }

  /**
   * Returns the OS process ID of the supervised `llama-server` child, if spawned.
   */
  get pid(): number | undefined {
    return this.child?.pid;
  }

  /**
   * Returns the explicit or auto-selected `--device` override, if any.
   */
  get resolvedDevice(): string | undefined {
    if (this.device !== undefined && this.device !== 'auto') {
      return this.device;
    }
    return this.resolvedAutoDevice;
  }

  private async unlinkSocketIfPresent(): Promise<void> {
    if (this.socketPath === undefined) {
      return;
    }
    await safeUnlinkSocket(this.socketPath);
  }

  private stopSocketPermissionEnforcer(): void {
    if (this.socketPermStopper !== undefined) {
      this.socketPermStopper();
      this.socketPermStopper = undefined;
    }
  }

  private startSocketPermissionEnforcer(child: ChildProcess): void {
    const socketPath = this.socketPath;
    if (socketPath === undefined) {
      return;
    }
    this.stopSocketPermissionEnforcer();

    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const cancel = (): void => {
      stopped = true;
      if (timer !== undefined) {
        clearTimeout(timer);
        timer = undefined;
      }
    };
    this.socketPermStopper = cancel;

    const tick = async (): Promise<void> => {
      if (stopped || this.child !== child || this.exitInfo !== undefined || this.spawnError !== undefined) {
        cancel();
        return;
      }
      try {
        await safeChmodSocket(socketPath, 0o660);
        cancel();
        return;
      } catch (err) {
        const code =
          typeof err === 'object' && err !== null && 'code' in err
            ? (err as { code?: unknown }).code
            : undefined;
        if (code !== 'ENOENT') {
          this.spawnError = err instanceof Error ? err : new Error(String(err));
          try {
            child.kill('SIGTERM');
          } catch {
            // Ignore termination error
          }
          cancel();
          return;
        }
      }
      if (!stopped) {
        timer = setTimeout(() => {
          void tick();
        }, 15);
        timer.unref?.();
      }
    };

    timer = setTimeout(() => {
      void tick();
    }, 15);
    timer.unref?.();
  }

  /**
   * Verifies model GGUF header (and optional LoRA GGUF header) via Gate J and non-PRC rules.
   */
  async validateModelProvenance(): Promise<ModelProvenanceReport> {
    const header = await inspectGgufHeaderFile(this.modelPath);
    const report = verifyModelProvenance(
      {
        header,
        fileName: path.basename(this.modelPath),
      },
      {
        ...(this.allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
        allowUnverifiedLocal: this.allowUnverifiedLocal,
      },
    );

    if (!report.trusted) {
      throw new ModelProvenanceError(report);
    }

    if (this.loraPath !== undefined) {
      const loraHeader = await inspectGgufHeaderFile(this.loraPath);
      const loraReport = verifyModelProvenance(
        {
          header: loraHeader,
          fileName: path.basename(this.loraPath),
        },
        {
          ...(this.allowNonOsiLicense ? { allowNonOsiLicense: true } : {}),
          allowUnverifiedLocal: this.allowUnverifiedLocal,
        },
      );
      if (!loraReport.trusted) {
        throw new ModelProvenanceError(
          loraReport,
          `LoRA adapter "${this.loraPath}" rejected: ${loraReport.reason}`,
        );
      }
    }

    return report;
  }

  /**
   * Builds deterministic, hardened `llama-server` CLI arguments.
   */
  buildLaunchArgs(overrideDevice?: string): string[] {
    const args = [
      '-m',
      this.modelPath,
      '--ctx-size',
      String(this.ctxSize),
      '--flash-attn',
      this.flashAttn,
      '-b',
      String(this.batchSize),
      '-ub',
      String(this.ubatchSize),
      '--no-webui',
      '--offline',
    ];

    if (this.socketPath !== undefined) {
      args.push('--host', this.socketPath);
    } else {
      args.push('--host', this.host, '--port', String(this.port));
    }

    const effectiveDevice =
      overrideDevice ??
      (this.device !== undefined && this.device !== 'auto'
        ? this.device
        : this.resolvedAutoDevice);
    if (effectiveDevice !== undefined) {
      args.push('--device', effectiveDevice);
    }
    if (this.gpuLayers !== undefined) {
      args.push('-ngl', String(this.gpuLayers));
    }
    if (this.threads !== undefined) {
      args.push('-t', String(this.threads));
    }
    if (this.parallel !== undefined) {
      args.push('-np', String(this.parallel));
    }
    if (this.kvUnified) {
      args.push('--kv-unified');
    }
    if (this.swaFull === true || (this.swaFull === undefined && this.kvUnified === true)) {
      args.push('--swa-full');
    }
    if (this.cacheRamMib !== undefined) {
      args.push('--cache-ram', String(this.cacheRamMib));
    }
    if (this.loraPath !== undefined) {
      args.push('--lora', this.loraPath);
    }
    if (this.loraInitWithoutApply) {
      args.push('--lora-init-without-apply');
    }

    return args;
  }

  /**
   * Builds an air-gapped child environment using strict allowlists for compute/locale
   * variables, deriving `LD_LIBRARY_PATH` strictly from the validated `binaryPath` directory,
   * and stripping dynamic-linker injection, cloud credentials, and WAN proxy variables.
   */
  buildSanitizedEnv(): Record<string, string> {
    const out: Record<string, string> = {};
    for (const [k, v] of Object.entries(process.env)) {
      if (v !== undefined && !v.includes('\0') && isAllowlistedProcessEnvKey(k)) {
        out[k] = v;
      }
    }
    if (this.extraEnv !== undefined) {
      for (const [k, v] of Object.entries(this.extraEnv)) {
        if (typeof v === 'string' && !v.includes('\0') && isAllowlistedExtraEnvKey(k)) {
          out[k] = v;
        }
      }
    }
    if (path.isAbsolute(this.binaryPath)) {
      const binaryDir = path.dirname(this.binaryPath);
      const siblingLibDir = path.join(binaryDir, 'lib');
      let hasSiblingLibDir = false;
      try {
        const st = fsSync.lstatSync(siblingLibDir);
        hasSiblingLibDir = !st.isSymbolicLink() && st.isDirectory() && (st.mode & 0o002) === 0;
      } catch {
        hasSiblingLibDir = false;
      }
      if (hasSiblingLibDir) {
        out.LD_LIBRARY_PATH = `${siblingLibDir}${path.delimiter}${binaryDir}`;
      } else if (
        fsSync.existsSync(path.join(binaryDir, 'libllama.so')) ||
        fsSync.existsSync(path.join(binaryDir, 'libggml.so'))
      ) {
        out.LD_LIBRARY_PATH = binaryDir;
      }
    }
    if (this.disableCudaGraphs === 'auto' || this.disableCudaGraphs === true) {
      out.GGML_CUDA_DISABLE_GRAPHS = '1';
    } else if (this.disableCudaGraphs === false) {
      delete out.GGML_CUDA_DISABLE_GRAPHS;
    }
    out.NO_PROXY = '*';
    out.no_proxy = '*';
    out.HF_HUB_OFFLINE = '1';
    out.LLAMA_ARG_OFFLINE = '1';
    return out;
  }

  /**
   * Returns a `LlamaUdsHttpClient` configured for this supervised server's UDS or loopback endpoint.
   */
  createClient(clientOptions?: { readonly retryOn503?: RetryOn503Options }): LlamaUdsHttpClient {
    if (this.socketPath !== undefined) {
      return new LlamaUdsHttpClient({
        socketPath: this.socketPath,
        ...(clientOptions?.retryOn503 !== undefined
          ? { retryOn503: clientOptions.retryOn503 }
          : {}),
      });
    }
    const connectHost =
      this.host === '0.0.0.0'
        ? '127.0.0.1'
        : this.host === '::' || this.host === '0:0:0:0:0:0:0:0'
          ? '::1'
          : this.host;
    const hostPart = connectHost.includes(':') ? `[${connectHost}]` : connectHost;
    return new LlamaUdsHttpClient({
      baseUrl: `http://${hostPart}:${this.port}`,
      allowLanLoopbackOverride: this.allowLanLoopbackOverride,
      ...(clientOptions?.retryOn503 !== undefined
        ? { retryOn503: clientOptions.retryOn503 }
        : {}),
    });
  }

  private async resolveValidatedBinaryPath(): Promise<string> {
    if (!path.isAbsolute(this.binaryPath)) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `LlamaDecisionSupervisor.start() requires an explicit absolute binaryPath (refusing unqualified PATH lookup "${this.binaryPath}").`,
      );
    }
    const st = await fs.lstat(this.binaryPath);
    if (st.isSymbolicLink() || !st.isFile()) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `LlamaDecisionSupervisor binaryPath "${this.binaryPath}" must be a non-symlink regular file.`,
      );
    }
    if ((st.mode & 0o002) !== 0) {
      throw new DecisionValidationError(
        'ERR_INVALID_PARAMETER',
        `LlamaDecisionSupervisor binaryPath "${this.binaryPath}" must not be world-writable.`,
      );
    }
    await fs.access(this.binaryPath, fsConstants.X_OK);
    return this.binaryPath;
  }

  private async resolveAutoDevice(
    sanitizedEnv: Record<string, string>,
    resolvedBinaryPath: string,
  ): Promise<string | undefined> {
    try {
      const { stdout, stderr } = await execFileAsync(resolvedBinaryPath, ['--list-devices'], {
        encoding: 'utf8',
        timeout: 3_000,
        env: sanitizedEnv,
      });
      return selectPreferredLlamaDevice(`${stdout ?? ''}\n${stderr ?? ''}`);
    } catch {
      return undefined;
    }
  }

  /**
   * Validates GGUF provenance and launches `llama-server` without shell interpolation.
   */
  async start(): Promise<ModelProvenanceReport> {
    if (this.child !== undefined && this.exitInfo === undefined && this.spawnError === undefined) {
      throw new Error('LlamaDecisionSupervisor is already running.');
    }

    const resolvedBinaryPath = await this.resolveValidatedBinaryPath();
    const report = await this.validateModelProvenance();

    if (this.socketPath !== undefined) {
      await ensurePrivateSocketDirectory(this.socketPath);
      await this.unlinkSocketIfPresent();
    }

    this.exitInfo = undefined;
    this.spawnError = undefined;
    this.resolvedAutoDevice = undefined;
    this.stderrTail = '';

    const sanitizedEnv = this.buildSanitizedEnv();
    if ((this.device === undefined || this.device === 'auto') && this.gpuLayers !== 0) {
      this.resolvedAutoDevice = await this.resolveAutoDevice(sanitizedEnv, resolvedBinaryPath);
    }

    const child = spawn(resolvedBinaryPath, this.buildLaunchArgs(), {
      shell: false,
      stdio: ['ignore', 'pipe', 'pipe'],
      env: sanitizedEnv,
    });
    this.child = child;
    this.startSocketPermissionEnforcer(child);

    child.stderr?.on('data', (chunk: Buffer | string) => {
      this.stderrTail = appendBoundedStderr(this.stderrTail, chunk);
    });
    child.stdout?.on('data', (chunk: Buffer | string) => {
      this.stderrTail = appendBoundedStderr(this.stderrTail, chunk);
    });
    child.once('error', (err) => {
      this.stopSocketPermissionEnforcer();
      this.spawnError = err;
    });
    child.once('exit', (code, signal) => {
      this.stopSocketPermissionEnforcer();
      this.exitInfo = { code, signal };
    });

    return report;
  }

  /**
   * Polls `GET /health` until the local `llama-server` is ready, enforcing Mode `0660`
   * on Unix Domain Sockets when bound. Fails fast if the child process exits prematurely.
   */
  async waitForHealth(timeoutMs = this.startupTimeoutMs): Promise<{ readonly status: string }> {
    const deadline = Date.now() + timeoutMs;
    const client = this.createClient({ retryOn503: { maxRetries: 0 } });
    let chmodApplied = false;

    try {
      while (Date.now() <= deadline) {
        if (this.spawnError !== undefined) {
          throw new Error(`Failed to spawn "${this.binaryPath}": ${this.spawnError.message}`);
        }
        if (this.exitInfo !== undefined) {
          throw new Error(
            `llama-server exited before becoming healthy (code=${String(this.exitInfo.code)}, signal=${String(this.exitInfo.signal)}): ${this.stderrTail.trim()}`,
          );
        }

        if (this.socketPath !== undefined && !chmodApplied) {
          try {
            await safeChmodSocket(this.socketPath, 0o660);
            chmodApplied = true;
            this.stopSocketPermissionEnforcer();
          } catch (err) {
            const code =
              typeof err === 'object' && err !== null && 'code' in err
                ? (err as { code?: unknown }).code
                : undefined;
            if (code !== 'ENOENT') {
              throw err;
            }
          }
        }

        let isHealthy = false;
        let healthyStatus: string | undefined;
        try {
          const health = await client.getJson<{ readonly status?: string }>('/health', 2_000);
          if (health.status === 'ok' || health.status === undefined) {
            isHealthy = true;
            healthyStatus = health.status ?? 'ok';
          }
        } catch (err) {
          if (err instanceof LlamaServerHttpError && err.statusCode !== 503) {
            throw err;
          }
        }

        if (isHealthy) {
          if (this.socketPath !== undefined && !chmodApplied) {
            await safeChmodSocket(this.socketPath, 0o660);
            chmodApplied = true;
            this.stopSocketPermissionEnforcer();
          }
          return { status: healthyStatus ?? 'ok' };
        }

        await delay(this.healthPollIntervalMs);
      }

      throw new Error(
        `Timed out waiting ${timeoutMs} ms for llama-server /health at ${client.target}.`,
      );
    } finally {
      await client.close();
    }
  }

  /**
   * Gracefully terminates the supervised `llama-server` (`SIGTERM`, then `SIGKILL` after timeout)
   * and unlinks any leftover Unix Domain Socket file.
   */
  async stop(): Promise<void> {
    this.stopSocketPermissionEnforcer();
    const child = this.child;
    try {
      if (child !== undefined && this.exitInfo === undefined && this.spawnError === undefined) {
        await new Promise<void>((resolve) => {
          let settled = false;
          const done = (): void => {
            if (settled) {
              return;
            }
            settled = true;
            clearTimeout(killTimer);
            resolve();
          };

          child.once('exit', done);
          child.once('error', done);

          const killTimer = setTimeout(() => {
            if (!settled) {
              child.kill('SIGKILL');
            }
          }, this.gracefulStopTimeoutMs);

          child.kill('SIGTERM');
        });
      }
    } finally {
      await this.unlinkSocketIfPresent();
    }
  }
}
