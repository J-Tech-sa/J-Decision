#!/usr/bin/env node
/**
 * J-Decision CodeQL C++ SARIF Scope Filter
 *
 * Parses the exact `+++ b/<path>` targets modified by `cpp-patch/*.patch` and
 * filters a CodeQL SARIF 2.1.0 report so only alerts whose primary/reported
 * locations fall within J-Decision's patched files are uploaded to GitHub Code
 * Scanning (keeping the full upstream `llama-server` C++ build intact while
 * eliminating upstream `llama.cpp` noise outside the patch).
 *
 * Zero third-party dependencies (Node.js built-ins only).
 *
 * Usage:
 *   node scripts/filter-codeql-sarif.mjs \
 *     --patch cpp-patch/0001-server-add-v1-decisions-tree-batch.patch \
 *     --input sarif-results/cpp.sarif \
 *     --output sarif-results/cpp-patched-only.sarif \
 *     [--source-prefix .codeql-llama/src]
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

function trimSlashesAndDotPrefix(rawPath) {
  let normalized = rawPath.replaceAll('\\', '/').trim();
  if (normalized.length === 0) {
    return '';
  }
  normalized = path.posix.normalize(normalized);
  if (normalized === '.' || normalized === '..' || normalized.startsWith('../')) {
    return '';
  }
  while (normalized.startsWith('./')) {
    normalized = normalized.slice(2);
  }
  let start = 0;
  while (start < normalized.length && normalized.charCodeAt(start) === 0x2f /* '/' */) {
    start += 1;
  }
  let end = normalized.length;
  while (end > start && normalized.charCodeAt(end - 1) === 0x2f /* '/' */) {
    end -= 1;
  }
  const trimmed = normalized.slice(start, end);
  if (trimmed === '.' || trimmed === '..' || trimmed.startsWith('../')) {
    return '';
  }
  return trimmed;
}

/**
 * Parses `+++ b/<path>` file entries from a unified diff patch.
 * Requires the standard unified-diff `--- ` header line immediately before
 * `+++ b/<path>` so added hunk lines starting with `++ b/` cannot pollute the allowlist.
 * Fails closed (throws) if no valid target paths are found.
 */
export function parsePatchedFilesFromUnifiedDiff(patchText) {
  if (typeof patchText !== 'string' || patchText.length === 0) {
    throw new Error('Patch content must be a non-empty string.');
  }
  const files = new Set();
  let prevLine = '';
  for (const rawLine of patchText.split('\n')) {
    const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
    const isFileHeader = prevLine.startsWith('--- ') && line.startsWith('+++ b/');
    prevLine = line;
    if (!isFileHeader) {
      continue;
    }
    let rel = line.slice('+++ b/'.length);
    const tabIdx = rel.indexOf('\t');
    if (tabIdx !== -1) {
      rel = rel.slice(0, tabIdx);
    }
    rel = trimSlashesAndDotPrefix(rel);
    if (rel.length === 0 || rel === 'dev/null') {
      continue;
    }
    files.add(rel);
  }
  if (files.size === 0) {
    throw new Error('No "+++ b/<path>" entries found in unified diff patch.');
  }
  return [...files].sort();
}

/**
 * Normalizes a SARIF `artifactLocation.uri` to a forward-slash canonical path form.
 */
export function normalizeSarifUri(rawUri) {
  if (typeof rawUri !== 'string') {
    return '';
  }
  let value = rawUri.trim();
  if (value.length === 0) {
    return '';
  }
  if (value.toLowerCase().startsWith('file://')) {
    value = value.slice('file://'.length);
    if (value.toLowerCase().startsWith('localhost/')) {
      value = value.slice('localhost/'.length);
    }
  }
  try {
    value = decodeURIComponent(value);
  } catch {
    // Preserve raw path if percent-encoding is malformed.
  }
  return trimSlashesAndDotPrefix(value);
}

/**
 * Checks whether a SARIF `artifactLocation.uri` refers to one of the patched files
 * under `sourcePrefix` (e.g. `.codeql-llama/src`) or directly relative to source root.
 */
export function matchesPatchedFile(rawUri, patchedFiles, sourcePrefix = '.codeql-llama/src') {
  const normUri = normalizeSarifUri(rawUri);
  if (normUri.length === 0) {
    return false;
  }
  const normPrefix = trimSlashesAndDotPrefix(sourcePrefix);
  for (const rel of patchedFiles) {
    const normRel = trimSlashesAndDotPrefix(rel);
    if (normRel.length === 0) {
      continue;
    }
    if (normUri === normRel) {
      return true;
    }
    if (normPrefix.length > 0) {
      const prefixed = `${normPrefix}/${normRel}`;
      if (normUri === prefixed || normUri.endsWith(`/${prefixed}`)) {
        return true;
      }
    }
  }
  return false;
}

function resolveLocationUri(location, runArtifacts) {
  const artLoc = location?.physicalLocation?.artifactLocation;
  if (artLoc === null || typeof artLoc !== 'object') {
    return undefined;
  }
  if (typeof artLoc.uri === 'string' && artLoc.uri.length > 0) {
    return artLoc.uri;
  }
  if (
    Number.isInteger(artLoc.index) &&
    Array.isArray(runArtifacts) &&
    artLoc.index >= 0 &&
    artLoc.index < runArtifacts.length
  ) {
    const referenced = runArtifacts[artLoc.index]?.location?.uri;
    if (typeof referenced === 'string' && referenced.length > 0) {
      return referenced;
    }
  }
  return undefined;
}

/**
 * Filters a parsed SARIF 2.1.0 object in-memory, preserving all run metadata
 * (including `run.artifacts` so `artifactLocation.index` references stay intact)
 * while retaining only `run.results` whose reported `locations` touch a patched file.
 */
export function filterSarifObject(sarifObj, patchedFiles, options = {}) {
  if (sarifObj === null || typeof sarifObj !== 'object' || !Array.isArray(sarifObj.runs)) {
    throw new Error('Invalid SARIF input: expected an object with a "runs" array.');
  }
  const patchList = Array.isArray(patchedFiles) ? patchedFiles : [...patchedFiles];
  if (patchList.length === 0) {
    throw new Error('patchedFiles allowlist must be non-empty.');
  }
  const sourcePrefix = options.sourcePrefix ?? '.codeql-llama/src';

  let totalResults = 0;
  let keptResults = 0;
  let droppedResults = 0;

  const filteredRuns = sarifObj.runs.map((run) => {
    if (run === null || typeof run !== 'object' || !Array.isArray(run.results)) {
      return run;
    }
    const artifacts = Array.isArray(run.artifacts) ? run.artifacts : [];
    const nextResults = [];
    for (const result of run.results) {
      totalResults += 1;
      const locations = Array.isArray(result?.locations) ? result.locations : [];
      const inPatchedFile = locations.some((loc) => {
        const uri = resolveLocationUri(loc, artifacts);
        return uri !== undefined && matchesPatchedFile(uri, patchList, sourcePrefix);
      });
      if (inPatchedFile) {
        keptResults += 1;
        nextResults.push(result);
      } else {
        droppedResults += 1;
      }
    }
    return {
      ...run,
      results: nextResults,
    };
  });

  return {
    filteredSarif: {
      ...sarifObj,
      runs: filteredRuns,
    },
    totalResults,
    keptResults,
    droppedResults,
  };
}

function parseCliArgs(argv) {
  const opts = {
    patch: undefined,
    input: undefined,
    output: undefined,
    sourcePrefix: '.codeql-llama/src',
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const next = argv[i + 1];
    if (arg === '--patch' && typeof next === 'string') {
      opts.patch = next;
      i += 1;
    } else if (arg === '--input' && typeof next === 'string') {
      opts.input = next;
      i += 1;
    } else if (arg === '--output' && typeof next === 'string') {
      opts.output = next;
      i += 1;
    } else if (arg === '--source-prefix' && typeof next === 'string') {
      opts.sourcePrefix = next;
      i += 1;
    } else {
      throw new Error(`Unknown or incomplete CLI argument: ${arg}`);
    }
  }
  if (!opts.patch || !opts.input || !opts.output) {
    throw new Error('Required arguments: --patch <file> --input <sarif> --output <sarif>');
  }
  return opts;
}

export function filterSarifFile(options) {
  const patchText = fs.readFileSync(options.patch, 'utf8');
  const patchedFiles = parsePatchedFilesFromUnifiedDiff(patchText);
  const sarifRaw = fs.readFileSync(options.input, 'utf8');
  const sarifObj = JSON.parse(sarifRaw);
  const summary = filterSarifObject(sarifObj, patchedFiles, {
    sourcePrefix: options.sourcePrefix ?? '.codeql-llama/src',
  });
  fs.mkdirSync(path.dirname(path.resolve(options.output)), { recursive: true });
  fs.writeFileSync(options.output, JSON.stringify(summary.filteredSarif, null, 2) + '\n', 'utf8');
  return {
    patchedFiles,
    totalResults: summary.totalResults,
    keptResults: summary.keptResults,
    droppedResults: summary.droppedResults,
  };
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  const opts = parseCliArgs(process.argv.slice(2));
  const res = filterSarifFile(opts);
  console.log(
    `[filter-codeql-sarif] Scoped C++ SARIF to ${res.patchedFiles.length} patched files: kept ${res.keptResults}/${res.totalResults} results (dropped ${res.droppedResults} upstream llama.cpp results).`,
  );
}
