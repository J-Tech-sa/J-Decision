import fs from 'node:fs/promises';
import {
  detectDominantLanguage,
  MIN_ALLOWED_TEMPERATURE,
  parseSplitConformalArtifact,
  validateStratifiedCalibratorJson,
  WhitenedMahalanobisBallTree,
  type LanguageTag,
  type QuestionPrimitiveType,
} from '@j-tech-sa/decision';
import {
  CliUsageError,
  DEFAULT_CLI_IO,
  parseAliasedValueFlag,
  parseCliFlags,
  parseIntegerFlag,
  type CliIo,
} from './cli-utils.ts';

export interface ValidateCalRowIssue {
  readonly lineNumber: number;
  readonly severity: 'error' | 'warning';
  readonly message: string;
}

export interface ValidateCalStratumSummary {
  readonly stratum: string;
  readonly count: number;
  readonly distinctLabels: number;
  readonly classCounts: Readonly<Record<string, number>>;
}

export interface ValidateCalCommandResult {
  readonly ok: boolean;
  readonly exitCode: 0 | 1;
  readonly inputPath: string;
  readonly totalLines: number;
  readonly validRows: number;
  readonly errorCount: number;
  readonly warningCount: number;
  readonly rowsWithPrecomputedLogits: number;
  readonly rowsMissingLogits: number;
  readonly requiresLiveScoring: boolean;
  readonly rowsWithVectors: number;
  readonly vectorDimension: number | null;
  readonly byLanguage: Readonly<Record<LanguageTag, number>>;
  readonly byPrimitive: Readonly<Record<QuestionPrimitiveType, number>>;
  readonly strata: readonly ValidateCalStratumSummary[];
  readonly errors: readonly ValidateCalRowIssue[];
  readonly warnings: readonly ValidateCalRowIssue[];
  readonly artifactChecks?: {
    readonly calibrator?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
    readonly conformal?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
    readonly oodIndex?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
  };
  readonly wanEgressBytes: 0;
}

const VALIDATE_CAL_FLAGS = {
  valueFlags: new Set([
    'input',
    'dataset',
    'min-samples',
    'min-language-samples',
    'calibrator',
    'conformal',
    'ood-index',
  ]),
  booleanFlags: new Set(['strict', 'json']),
};

export const VALIDATE_CAL_USAGE = `Usage: j-decision validate-cal (--input <cal.jsonl> | <cal.jsonl> | --calibrator <cal.json> | --conformal <conf.json> | --ood-index <ood.json>) [options]

Offline pre-flight validator for calibration JSONL datasets and serialized calibration/conformal/OOD artifacts.

Options:
  --input <path.jsonl>           Calibration JSONL file (alias: --dataset, or positional arg)
  --calibrator <path.json>       Validate StratifiedTemperatureCalibrator JSON & degenerate bounds
  --conformal <path.json>        Validate SplitConformalArtifact JSON & degenerate quantile/LTT bounds
  --ood-index <path.json>        Validate OodIndexArtifact JSON & eigenvalue/projection invariants
  --min-samples <N>              Minimum total valid rows before erroring (default: 20)
  --min-language-samples <N>     Minimum rows per present language before warning (default: 10)
  --strict                       Fail with exit code 1 when any dataset or artifact warnings are present
  --json                         Print structured JSON validation report
`;

function resolveOptionKeys(
  rawType: QuestionPrimitiveType,
  rawOptions: unknown,
  rawLevels: unknown,
  rawLogits: unknown,
): { readonly keys?: readonly string[]; readonly error?: string } {
  if (rawType === 'noul') {
    if (Array.isArray(rawLogits) && rawLogits.length !== 2) {
      return { error: `"noul" row has logits.length=${rawLogits.length}, expected 2.` };
    }
    return { keys: ['yes', 'no'] };
  }
  if (rawType === 'score') {
    if (Array.isArray(rawLevels)) {
      if (
        rawLevels.length < 2 ||
        rawLevels.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        return { error: '"levels" must be an array of >= 2 finite numbers.' };
      }
      return { keys: rawLevels.map((v) => String(v)) };
    }
    if (rawOptions !== undefined) {
      if (Array.isArray(rawOptions) && rawOptions.length >= 2) {
        return { keys: rawOptions.map((v) => String(v)) };
      }
      if (typeof rawOptions === 'object' && rawOptions !== null && !Array.isArray(rawOptions)) {
        const ks = Object.keys(rawOptions);
        if (ks.length >= 2) {
          return { keys: ks };
        }
      }
      return { error: '"options" must contain >= 2 entries.' };
    }
    if (Array.isArray(rawLogits) && rawLogits.length >= 2) {
      return { keys: rawLogits.map((_, idx) => String(idx + 1)) };
    }
    return { keys: ['1', '2', '3', '4', '5'] };
  }
  // choice
  if (Array.isArray(rawOptions)) {
    if (rawOptions.length < 2) {
      return { error: '"choice" row requires >= 2 entries in "options".' };
    }
    const keys: string[] = [];
    for (const entry of rawOptions) {
      if (typeof entry === 'string' && entry.trim().length > 0) {
        keys.push(entry.trim());
      } else if (
        typeof entry === 'object' &&
        entry !== null &&
        typeof (entry as { key?: unknown }).key === 'string' &&
        (entry as { key: string }).key.trim().length > 0
      ) {
        keys.push((entry as { key: string }).key.trim());
      } else {
        return { error: '"options" array entries must be non-empty strings or { key, description } objects.' };
      }
    }
    return { keys };
  }
  if (typeof rawOptions === 'object' && rawOptions !== null) {
    const keys = Object.keys(rawOptions);
    if (keys.length < 2) {
      return { error: '"choice" row requires >= 2 keys in "options".' };
    }
    return { keys };
  }
  if (Array.isArray(rawLogits) && rawLogits.length >= 2) {
    return { keys: rawLogits.map((_, idx) => `opt_${idx}`) };
  }
  return { error: '"choice" row requires "options" (record or array of >= 2 choices) when logits are omitted.' };
}

/**
 * Validates a calibration JSONL file offline without contacting any LLM or writing files.
 */
export async function validateCalibrationDatasetFile(
  inputPath: string,
  options?: {
    readonly minSamples?: number;
    readonly minLanguageSamples?: number;
    readonly strict?: boolean;
  },
): Promise<ValidateCalCommandResult> {
  const minSamples = options?.minSamples ?? 20;
  const minLanguageSamples = options?.minLanguageSamples ?? 10;
  const strict = options?.strict === true;

  const rawText = await fs.readFile(inputPath, 'utf8');
  const lines = rawText.split('\n');
  const errors: ValidateCalRowIssue[] = [];
  const warnings: ValidateCalRowIssue[] = [];
  const seenIds = new Set<string>();

  let totalLines = 0;
  let validRows = 0;
  let rowsWithPrecomputedLogits = 0;
  let rowsMissingLogits = 0;
  let rowsWithVectors = 0;
  let vectorDimension: number | null = null;

  const byLanguage: Record<LanguageTag, number> = { en: 0, ar: 0 };
  const byPrimitive: Record<QuestionPrimitiveType, number> = { noul: 0, choice: 0, score: 0 };
  const strataMap = new Map<string, Map<string, number>>();

  for (let i = 0; i < lines.length; i += 1) {
    const lineNumber = i + 1;
    const line = lines[i];
    if (line === undefined || line.trim().length === 0) {
      continue;
    }
    totalLines += 1;

    let parsed: unknown;
    try {
      parsed = JSON.parse(line);
    } catch (err) {
      errors.push({
        lineNumber,
        severity: 'error',
        message: `Invalid JSON: ${err instanceof Error ? err.message : String(err)}`,
      });
      continue;
    }
    if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
      errors.push({ lineNumber, severity: 'error', message: 'Expected JSON object.' });
      continue;
    }
    const raw = parsed as Record<string, unknown>;
    let rowFailed = false;

    const contextTextRaw = raw.contextText ?? raw.text ?? raw.context_text;
    if (typeof contextTextRaw !== 'string' || contextTextRaw.trim().length === 0) {
      errors.push({
        lineNumber,
        severity: 'error',
        message: '"contextText" (or "text") must be a non-empty string.',
      });
      rowFailed = true;
    }
    const contextText = typeof contextTextRaw === 'string' ? contextTextRaw : '';

    const rawInstructions = typeof raw.instructions === 'string' ? raw.instructions : undefined;
    let language: LanguageTag = 'en';
    if (raw.language !== undefined) {
      if (raw.language !== 'en' && raw.language !== 'ar') {
        errors.push({ lineNumber, severity: 'error', message: '"language" must be "en" or "ar".' });
        rowFailed = true;
      } else {
        language = raw.language;
      }
    } else if (contextText.length > 0) {
      language = detectDominantLanguage(contextText, rawInstructions);
    }

    const rawQType = raw.type ?? raw.questionType ?? raw.primitive;
    const qType = rawQType === 'boolean' ? 'noul' : rawQType;
    if (qType !== 'noul' && qType !== 'choice' && qType !== 'score') {
      errors.push({
        lineNumber,
        severity: 'error',
        message: '"type" must be "noul", "boolean", "choice", or "score".',
      });
      continue;
    }

    let logitsLen: number | undefined;
    if (raw.logits !== undefined) {
      if (
        !Array.isArray(raw.logits) ||
        raw.logits.length < 2 ||
        raw.logits.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: '"logits" must be an array of >= 2 finite numbers.',
        });
        rowFailed = true;
      } else {
        logitsLen = raw.logits.length;
      }
    }

    const optInfo = resolveOptionKeys(qType, raw.options, raw.levels, raw.logits);
    if (optInfo.error !== undefined || optInfo.keys === undefined) {
      errors.push({
        lineNumber,
        severity: 'error',
        message: optInfo.error ?? 'Invalid option schema.',
      });
      rowFailed = true;
    }
    const keys = optInfo.keys ?? [];
    const k = logitsLen ?? keys.length;

    if (logitsLen !== undefined && keys.length > 0 && logitsLen !== keys.length) {
      errors.push({
        lineNumber,
        severity: 'error',
        message: `logits length (${logitsLen}) does not match schema option count (${keys.length}).`,
      });
      rowFailed = true;
    }

    const rawPrior = raw.priorLogits ?? raw.prior_logits;
    if (rawPrior !== undefined) {
      if (
        !Array.isArray(rawPrior) ||
        rawPrior.length < 2 ||
        (k >= 2 && rawPrior.length !== k) ||
        rawPrior.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: '"priorLogits" must be an array of finite numbers matching option count K.',
        });
        rowFailed = true;
      }
    }

    const rawLabelIndex = raw.labelIndex ?? raw.target_index;
    let resolvedLabelIdx: number | undefined;
    if (rawLabelIndex !== undefined) {
      if (
        typeof rawLabelIndex !== 'number' ||
        !Number.isInteger(rawLabelIndex) ||
        rawLabelIndex < 0 ||
        (k >= 2 && rawLabelIndex >= k)
      ) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: `"labelIndex" (${String(rawLabelIndex)}) is out of bounds for K=${k}.`,
        });
        rowFailed = true;
      } else {
        resolvedLabelIdx = rawLabelIndex;
      }
    } else if (raw.expectedAnswer !== undefined && raw.expectedAnswer !== null) {
      let ans =
        typeof raw.expectedAnswer === 'boolean'
          ? raw.expectedAnswer
            ? 'yes'
            : 'no'
          : String(raw.expectedAnswer).trim();
      if (qType === 'noul') {
        const lower = ans.toLowerCase();
        if (lower === 'yes' || lower === 'true') ans = 'yes';
        else if (lower === 'no' || lower === 'false') ans = 'no';
      }
      const foundIdx = keys.findIndex((optKey) => optKey === ans);
      if (foundIdx < 0) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: `"expectedAnswer" ("${ans}") does not match any schema option [${keys.join(', ')}].`,
        });
        rowFailed = true;
      } else {
        resolvedLabelIdx = foundIdx;
      }
    } else {
      errors.push({
        lineNumber,
        severity: 'error',
        message: 'Row requires "labelIndex" or "expectedAnswer".',
      });
      rowFailed = true;
    }

    const rawVector = raw.vector ?? raw.embedding;
    if (rawVector !== undefined) {
      if (
        !Array.isArray(rawVector) ||
        rawVector.length === 0 ||
        rawVector.some((v) => typeof v !== 'number' || !Number.isFinite(v))
      ) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: '"vector" / "embedding" must be a non-empty array of finite numbers.',
        });
        rowFailed = true;
      } else if (vectorDimension === null) {
        vectorDimension = rawVector.length;
      } else if (rawVector.length !== vectorDimension) {
        errors.push({
          lineNumber,
          severity: 'error',
          message: `Inconsistent vector dimension (${rawVector.length} vs ${vectorDimension}).`,
        });
        rowFailed = true;
      }
    }

    if (typeof raw.id === 'string' && raw.id.trim().length > 0) {
      const cleanId = raw.id.trim();
      if (seenIds.has(cleanId)) {
        warnings.push({
          lineNumber,
          severity: 'warning',
          message: `Duplicate row id "${cleanId}".`,
        });
      }
      seenIds.add(cleanId);
    }

    if (rowFailed) {
      continue;
    }

    validRows += 1;
    if (logitsLen !== undefined) {
      rowsWithPrecomputedLogits += 1;
    } else {
      rowsMissingLogits += 1;
    }
    if (rawVector !== undefined) {
      rowsWithVectors += 1;
    }
    byLanguage[language] += 1;
    byPrimitive[qType] += 1;

    const stratumKey = `${language}:${qType}:k${k}`;
    let classMap = strataMap.get(stratumKey);
    if (classMap === undefined) {
      classMap = new Map<string, number>();
      strataMap.set(stratumKey, classMap);
    }
    const lblKey = String(resolvedLabelIdx ?? -1);
    classMap.set(lblKey, (classMap.get(lblKey) ?? 0) + 1);
  }

  if (totalLines === 0) {
    errors.push({ lineNumber: 0, severity: 'error', message: `Dataset "${inputPath}" is empty.` });
  } else if (validRows < minSamples) {
    errors.push({
      lineNumber: 0,
      severity: 'error',
      message: `Valid sample count (${validRows}) is below --min-samples (${minSamples}).`,
    });
  }

  const strata: ValidateCalStratumSummary[] = [];
  for (const [stratum, classMap] of Array.from(strataMap.entries()).sort((a, b) =>
    a[0].localeCompare(b[0]),
  )) {
    const classCounts: Record<string, number> = {};
    let total = 0;
    for (const [lbl, cnt] of classMap.entries()) {
      classCounts[lbl] = cnt;
      total += cnt;
    }
    strata.push({
      stratum,
      count: total,
      distinctLabels: classMap.size,
      classCounts,
    });
    if (classMap.size < 2) {
      warnings.push({
        lineNumber: 0,
        severity: 'warning',
        message: `Stratum "${stratum}" has only ${classMap.size} distinct label class across ${total} rows (calibration cannot separate classes).`,
      });
    }
  }

  for (const lang of ['en', 'ar'] as const) {
    if (byLanguage[lang] > 0 && byLanguage[lang] < minLanguageSamples) {
      warnings.push({
        lineNumber: 0,
        severity: 'warning',
        message: `Language "${lang}" has only ${byLanguage[lang]} rows (< --min-language-samples ${minLanguageSamples}).`,
      });
    }
  }
  if (validRows > 0 && validRows < 104) {
    warnings.push({
      lineNumber: 0,
      severity: 'warning',
      message: `Dataset has ${validRows} rows (< 104 minimum for Bonferroni SAC@5% guarantee; < 528 for SAC@1%).`,
    });
  } else if (validRows >= 104 && validRows < 528) {
    warnings.push({
      lineNumber: 0,
      severity: 'warning',
      message: `Dataset has ${validRows} rows (sufficient for SAC@5%, below 528 minimum for Bonferroni SAC@1%).`,
    });
  }

  const ok = errors.length === 0 && (!strict || warnings.length === 0);
  return {
    ok,
    exitCode: ok ? 0 : 1,
    inputPath,
    totalLines,
    validRows,
    errorCount: errors.length,
    warningCount: warnings.length,
    rowsWithPrecomputedLogits,
    rowsMissingLogits,
    requiresLiveScoring: rowsMissingLogits > 0,
    rowsWithVectors,
    vectorDimension,
    byLanguage,
    byPrimitive,
    strata,
    errors,
    warnings,
    wanEgressBytes: 0,
  };
}

/**
 * Executes `j-decision validate-cal` offline pre-flight calibration dataset and artifact verification.
 */
export async function runValidateCalCommand(
  args: readonly string[],
  io: CliIo = DEFAULT_CLI_IO,
): Promise<ValidateCalCommandResult> {
  const parsed = parseCliFlags(args, VALIDATE_CAL_FLAGS);
  if (parsed.booleans.has('help')) {
    io.stdout(VALIDATE_CAL_USAGE);
    throw new CliUsageError('Help requested.');
  }
  const flagPath = parseAliasedValueFlag(parsed, 'input', 'dataset');
  if (flagPath !== undefined && parsed.positionals.length > 0) {
    throw new CliUsageError(
      'Provide the dataset path either via --input/--dataset or as a positional argument, not both.',
    );
  }
  const inputPath = flagPath ?? parsed.positionals[0];
  const calibratorPath = parsed.values.get('calibrator');
  const conformalPath = parsed.values.get('conformal');
  const oodIndexPath = parsed.values.get('ood-index');
  if (
    inputPath === undefined &&
    calibratorPath === undefined &&
    conformalPath === undefined &&
    oodIndexPath === undefined
  ) {
    throw new CliUsageError(
      'Missing calibration JSONL path (--input <cal.jsonl> or positional arg) or artifact flags (--calibrator, --conformal, --ood-index).',
    );
  }
  const minSamples = parseIntegerFlag(parsed.values, 'min-samples', 20, { min: 1 });
  const minLanguageSamples = parseIntegerFlag(parsed.values, 'min-language-samples', 10, {
    min: 1,
  });
  const strict = parsed.booleans.has('strict');

  const baseResult: ValidateCalCommandResult =
    inputPath !== undefined
      ? await validateCalibrationDatasetFile(inputPath, {
          minSamples,
          minLanguageSamples,
          strict,
        })
      : {
          ok: true,
          exitCode: 0,
          inputPath: calibratorPath ?? conformalPath ?? oodIndexPath ?? '',
          totalLines: 0,
          validRows: 0,
          errorCount: 0,
          warningCount: 0,
          rowsWithPrecomputedLogits: 0,
          rowsMissingLogits: 0,
          requiresLiveScoring: false,
          rowsWithVectors: 0,
          vectorDimension: null,
          byLanguage: { en: 0, ar: 0 },
          byPrimitive: { noul: 0, choice: 0, score: 0 },
          strata: [],
          errors: [],
          warnings: [],
          wanEgressBytes: 0,
        };

  const errors: ValidateCalRowIssue[] = [...baseResult.errors];
  const warnings: ValidateCalRowIssue[] = [...baseResult.warnings];
  const artifactChecks: {
    calibrator?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
    conformal?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
    oodIndex?: { readonly path: string; readonly sha256: string; readonly warnings: readonly string[] };
  } = {};

  if (calibratorPath !== undefined) {
    try {
      const rawJson = JSON.parse(await fs.readFile(calibratorPath, 'utf8')) as unknown;
      const cal = validateStratifiedCalibratorJson(rawJson);
      const calWarn = [...(cal.diagnostics?.warnings ?? [])];
      if (!calWarn.some((w) => w.startsWith('TEMP_CLAMPED:'))) {
        const maxBound = Math.exp(3.5);
        const checkBound = (scope: string, tVal: number): void => {
          if (Math.abs(tVal - MIN_ALLOWED_TEMPERATURE) <= 1e-4 || Math.abs(tVal - maxBound) <= 1e-3) {
            calWarn.push(`TEMP_CLAMPED:${scope}=${tVal.toFixed(6)}`);
          }
        };
        checkBound('global', cal.globalTemperature);
        for (const lang of ['en', 'ar'] as const) {
          const lt = cal.languageTemperatures[lang];
          if (lt !== undefined) checkBound(`language:${lang}`, lt);
        }
        for (const sk of Object.keys(cal.stratumTemperatures).sort()) {
          checkBound(`stratum:${sk}`, cal.stratumTemperatures[sk]!);
        }
      }
      if (!calWarn.some((w) => w.startsWith('OOF_ECE_DEGRADATION:')) && cal.sampleEceAfterOof > cal.sampleEceBefore + 1e-4) {
        calWarn.push(
          `OOF_ECE_DEGRADATION:oofEce=${cal.sampleEceAfterOof.toFixed(6)},rawEce=${cal.sampleEceBefore.toFixed(6)}`,
        );
      }
      for (const w of calWarn) {
        warnings.push({ lineNumber: 0, severity: 'warning', message: `[calibrator] ${w}` });
      }
      artifactChecks.calibrator = {
        path: calibratorPath,
        sha256: cal.artifactSha256,
        warnings: calWarn,
      };
    } catch (err) {
      errors.push({
        lineNumber: 0,
        severity: 'error',
        message: `[calibrator] ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }

  if (conformalPath !== undefined) {
    try {
      const rawJson = JSON.parse(await fs.readFile(conformalPath, 'utf8')) as unknown;
      const conf = parseSplitConformalArtifact(rawJson);
      const confWarn = [...(conf.diagnostics?.warnings ?? [])];
      if (conf.diagnostics === undefined) {
        if (conf.method === 'lac' && typeof conf.globalQuantile === 'number' && Number.isFinite(conf.globalQuantile) && conf.globalQuantile < 0.02) {
          confWarn.push(`LAC_QUANTILE_BELOW_0_02:global=${conf.globalQuantile.toFixed(6)}`);
        }
        if (conf.singletonConfidenceThreshold === 0) {
          confWarn.push('LTT_THRESHOLD_ZERO:singletonConfidenceThreshold=0');
        }
      }
      for (const w of confWarn) {
        warnings.push({ lineNumber: 0, severity: 'warning', message: `[conformal] ${w}` });
      }
      artifactChecks.conformal = {
        path: conformalPath,
        sha256: conf.artifactSha256,
        warnings: confWarn,
      };
    } catch (err) {
      errors.push({
        lineNumber: 0,
        severity: 'error',
        message: `[conformal] ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }

  if (oodIndexPath !== undefined) {
    try {
      const rawJson = JSON.parse(await fs.readFile(oodIndexPath, 'utf8')) as unknown;
      const tree = WhitenedMahalanobisBallTree.fromJSON(rawJson);
      const art = tree.toJSON();
      const oodWarn = [...(art.diagnostics?.warnings ?? [])];
      if (art.diagnostics === undefined) {
        if (art.minEigenRatio >= 0.95) {
          oodWarn.push(`MIN_EIGEN_RATIO_HIGH:minEigenRatio=${art.minEigenRatio.toFixed(4)}`);
        }
        const effectiveRawDim = art.inputDimension ?? art.dimension;
        if (
          effectiveRawDim > 64 &&
          art.projectionMode !== 'pca_residual' &&
          !(art.featureSource === 'signed_ngram_jl_128d' && art.projectionMode === undefined)
        ) {
          oodWarn.push(
            `NON_PCA_RESIDUAL_HIGH_DIM:rawDim=${effectiveRawDim},mode=${art.projectionMode ?? 'none'}`,
          );
        }
      }
      for (const w of oodWarn) {
        warnings.push({ lineNumber: 0, severity: 'warning', message: `[ood-index] ${w}` });
      }
      artifactChecks.oodIndex = {
        path: oodIndexPath,
        sha256: art.artifactSha256,
        warnings: oodWarn,
      };
    } catch (err) {
      errors.push({
        lineNumber: 0,
        severity: 'error',
        message: `[ood-index] ${err instanceof Error ? err.message : String(err)}`,
      });
    }
  }

  const ok = errors.length === 0 && (!strict || warnings.length === 0);
  const result: ValidateCalCommandResult = {
    ...baseResult,
    ok,
    exitCode: ok ? 0 : 1,
    errorCount: errors.length,
    warningCount: warnings.length,
    errors,
    warnings,
    ...(Object.keys(artifactChecks).length > 0 ? { artifactChecks } : {}),
  };

  if (parsed.booleans.has('json')) {
    io.stdout(`${JSON.stringify(result, null, 2)}\n`);
  } else {
    io.stdout(
      `j-decision validate-cal: ${result.ok ? 'PASS' : 'FAIL'} (${result.validRows}/${result.totalLines} valid rows, en=${result.byLanguage.en}, ar=${result.byLanguage.ar}, errors=${result.errorCount}, warnings=${result.warningCount})\n`,
    );
    for (const err of result.errors.slice(0, 20)) {
      io.stderr(`  [error line ${err.lineNumber}] ${err.message}\n`);
    }
    for (const warn of result.warnings.slice(0, 20)) {
      io.stderr(`  [warn  line ${warn.lineNumber}] ${warn.message}\n`);
    }
  }
  return result;
}
