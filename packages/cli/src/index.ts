import fs from 'node:fs';
import {
  AUDIT_VERIFY_USAGE,
  runAuditVerifyCommand,
  type AuditVerifyCommandResult,
  type ReceiptVerificationCheck,
} from './audit-verify-cmd.ts';
import {
  CALIBRATE_USAGE,
  runCalibrateCommand,
  type CalibrateCommandResult,
  type CalibrationJsonlRow,
  type OverrideCalibrationSummary,
} from './calibrate-cmd.ts';
import {
  CliUsageError,
  DEFAULT_CLI_IO,
  type CliIo,
} from './cli-utils.ts';
import {
  DEMO_USAGE,
  runDemoCommand,
  type DemoCommandResult,
  type DemoScenarioResult,
} from './demo-cmd.ts';
import {
  EVAL_USAGE,
  runEvalCommand,
  type EvalCommandReport,
  type EvalStratumMetrics,
} from './eval-cmd.ts';
import {
  PROBE_USAGE,
  runProbeCommand,
  type ProbeCommandResult,
  type ProbeEmbedderSummary,
} from './probe-cmd.ts';
import {
  SERVE_USAGE,
  runServeCommand,
  startServeCommand,
  type ServeBackendKind,
  type ServeCommandStartResult,
} from './serve-cmd.ts';
import {
  VALIDATE_CAL_USAGE,
  runValidateCalCommand,
  validateCalibrationDatasetFile,
  type ValidateCalCommandResult,
  type ValidateCalRowIssue,
  type ValidateCalStratumSummary,
} from './validate-cal-cmd.ts';
import {
  VERIFY_USAGE,
  runVerifyCommand,
  type ArtifactDigestCheck,
  type ModelVerifyCheck,
  type VerifyCommandResult,
  type WanPolicyCheck,
} from './verify-cmd.ts';

function readCliVersion(): string {
  const pkgRaw = fs.readFileSync(new URL('../package.json', import.meta.url), 'utf8');
  const pkg = JSON.parse(pkgRaw) as { readonly version?: unknown };
  if (typeof pkg.version !== 'string' || pkg.version.trim().length === 0) {
    throw new Error('Unable to read @j-tech-sa/decision-cli version from package.json.');
  }
  return pkg.version;
}

export const CLI_VERSION: string = readCliVersion();

export {
  AUDIT_VERIFY_USAGE,
  CliUsageError,
  DEMO_USAGE,
  PROBE_USAGE,
  VALIDATE_CAL_USAGE,
  runAuditVerifyCommand,
  runCalibrateCommand,
  runDemoCommand,
  runEvalCommand,
  runProbeCommand,
  runServeCommand,
  runValidateCalCommand,
  runVerifyCommand,
  startServeCommand,
  validateCalibrationDatasetFile,
  type ArtifactDigestCheck,
  type AuditVerifyCommandResult,
  type CalibrateCommandResult,
  type CalibrationJsonlRow,
  type CliIo,
  type DemoCommandResult,
  type DemoScenarioResult,
  type EvalCommandReport,
  type EvalStratumMetrics,
  type ModelVerifyCheck,
  type OverrideCalibrationSummary,
  type ProbeCommandResult,
  type ProbeEmbedderSummary,
  type ReceiptVerificationCheck,
  type ServeBackendKind,
  type ServeCommandStartResult,
  type ValidateCalCommandResult,
  type ValidateCalRowIssue,
  type ValidateCalStratumSummary,
  type VerifyCommandResult,
  type WanPolicyCheck,
};

export const ROOT_CLI_USAGE = `J-Decision CLI (j-decision v${CLI_VERSION}) — Sovereign Calibrated Decision Engine

Usage: j-decision <command> [options]

Commands:
  demo          Run a 100% offline zero-GPU demo (calibrated decisions, PDPL Art. 29 / ZATCA Tags 1..9, OOD guard)
  probe         Auto-discover model, verify Gate J provenance, tokenizer safety, scoring & embedder readiness
  verify        Inspect GGUF Gate J / non-PRC provenance, artifact SHA-256 digests, and 0.0 B WAN policy
  audit-verify  Offline cryptographic verification of keyed SIEM hash chains & decision/gate receipts
  validate-cal  Offline pre-flight validation for calibration JSONL schema, labels, coverage, and balance
  calibrate     Fit stratified temperature scaling, Split Conformal quantiles, and Whitened OOD Ball-Tree
  eval          Evaluate EN/AR datasets against local fixtures or llama.cpp / vLLM / Ollama backends
  serve         Serve /v1/systemone over Mode 0660 UDS or loopback HTTP with llama/vLLM/Ollama adapters

Options:
  -V, -v, --version  Print CLI version (${CLI_VERSION}) and exit
  -h, --help         Show this help message

Run "j-decision <command> --help" for command-specific flags.
`;

/**
 * Dispatches `j-decision` CLI subcommands (`demo`, `probe`, `verify`, `audit-verify`, `calibrate`, `eval`, `serve`)
 * and returns a POSIX process exit code (`0` pass, `1` fail/error, `2` usage error).
 */
export async function runCli(
  argv: readonly string[] = process.argv.slice(2),
  io: CliIo = DEFAULT_CLI_IO,
): Promise<number> {
  const command = argv[0];
  if (command === '--version' || command === '-V' || command === '-v') {
    io.stdout(`${CLI_VERSION}\n`);
    return 0;
  }
  if (command === undefined || command === '-h' || command === '--help') {
    io.stdout(ROOT_CLI_USAGE);
    return command === undefined ? 2 : 0;
  }

  const rest = argv.slice(1);
  if (rest.includes('--help') || rest.includes('-h')) {
    if (command === 'demo') {
      io.stdout(DEMO_USAGE);
      return 0;
    }
    if (command === 'probe') {
      io.stdout(PROBE_USAGE);
      return 0;
    }
    if (command === 'verify') {
      io.stdout(VERIFY_USAGE);
      return 0;
    }
    if (command === 'audit-verify') {
      io.stdout(AUDIT_VERIFY_USAGE);
      return 0;
    }
    if (command === 'validate-cal') {
      io.stdout(VALIDATE_CAL_USAGE);
      return 0;
    }
    if (command === 'calibrate') {
      io.stdout(CALIBRATE_USAGE);
      return 0;
    }
    if (command === 'eval') {
      io.stdout(EVAL_USAGE);
      return 0;
    }
    if (command === 'serve') {
      io.stdout(SERVE_USAGE);
      return 0;
    }
  }

  try {
    switch (command) {
      case 'demo': {
        await runDemoCommand(rest, io);
        return 0;
      }
      case 'probe': {
        await runProbeCommand(rest, io);
        return 0;
      }
      case 'verify': {
        const res = await runVerifyCommand(rest, io);
        return res.exitCode;
      }
      case 'audit-verify': {
        const res = await runAuditVerifyCommand(rest, io);
        return res.exitCode;
      }
      case 'validate-cal': {
        const res = await runValidateCalCommand(rest, io);
        return res.exitCode;
      }
      case 'calibrate': {
        await runCalibrateCommand(rest, io);
        return 0;
      }
      case 'eval': {
        await runEvalCommand(rest, io);
        return 0;
      }
      case 'serve': {
        await runServeCommand(rest, io);
        return 0;
      }
      default: {
        io.stderr(`Unknown command "${command}".\n\n${ROOT_CLI_USAGE}`);
        return 2;
      }
    }
  } catch (err) {
    if (err instanceof CliUsageError) {
      io.stderr(`Error: ${err.message}\n`);
      return err.exitCode;
    }
    io.stderr(`Error: ${err instanceof Error ? err.message : String(err)}\n`);
    return 1;
  }
}
