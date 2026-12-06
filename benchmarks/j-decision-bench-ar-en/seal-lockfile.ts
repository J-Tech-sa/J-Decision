#!/usr/bin/env node
/**
 * J-Decision-Bench-AR-EN Dataset Sealer & LOCKFILE.sha256 Verifier
 *
 * Validates all dataset JSONL files (schema, N=1,200 bilingual quotas, zero
 * prompt duplicates, zero cross-split 5-gram leaks), sets POSIX mode 0444,
 * and writes/verifies standard `sha256sum`-compatible `LOCKFILE.sha256`.
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  detectDuplicatePrompts,
  detectFiveGramOverlap,
  parseBenchmarkJsonl,
  validateDatasetQuotas,
  type BenchmarkItem,
} from './schema.ts';

export interface SealOptions {
  datasetDir: string;
  lockfilePath?: string;
  chmodReadOnly?: boolean;
  validateQuotas?: boolean;
}

export interface SealResult {
  ok: boolean;
  lockfilePath: string;
  lockfileSha256: string;
  sealedFiles: string[];
  errors: string[];
}

export interface VerifyLockfileOptions {
  baseDir: string;
  lockfilePath?: string;
  requireReadOnlyMode?: boolean;
  datasetSubdir?: string;
}

export interface VerifyLockfileResult {
  ok: boolean;
  verifiedFiles: number;
  lockfileSha256: string;
  errors: string[];
}

function collectJsonlFiles(dir: string, rootDir: string, out: string[] = []): string[] {
  if (!fs.existsSync(dir)) return out;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectJsonlFiles(full, rootDir, out);
    } else if (entry.isFile() && entry.name.endsWith('.jsonl')) {
      out.push(path.relative(rootDir, full).replace(/\\/g, '/'));
    }
  }
  return out.sort();
}

export function sha256File(filePath: string): string {
  const buf = fs.readFileSync(filePath);
  return crypto.createHash('sha256').update(buf).digest('hex');
}

export function sealDatasetLockfile(options: SealOptions): SealResult {
  const datasetDir = path.resolve(options.datasetDir);
  const lockfilePath = path.resolve(
    options.lockfilePath ?? path.join(path.dirname(datasetDir), 'LOCKFILE.sha256')
  );
  const lockfileBaseDir = path.dirname(lockfilePath);
  const chmodReadOnly = options.chmodReadOnly ?? true;
  const checkQuotas = options.validateQuotas ?? true;
  const errors: string[] = [];

  if (!fs.existsSync(datasetDir)) {
    return {
      ok: false,
      lockfilePath,
      lockfileSha256: '',
      sealedFiles: [],
      errors: [`Dataset directory does not exist: ${datasetDir}`],
    };
  }

  const jsonlRelToDataset = collectJsonlFiles(datasetDir, datasetDir);
  if (jsonlRelToDataset.length === 0) {
    return {
      ok: false,
      lockfilePath,
      lockfileSha256: '',
      sealedFiles: [],
      errors: [`No .jsonl dataset files found in ${datasetDir}`],
    };
  }

  const allItems: BenchmarkItem[] = [];
  for (const rel of jsonlRelToDataset) {
    const full = path.join(datasetDir, rel);
    const parsed = parseBenchmarkJsonl(fs.readFileSync(full, 'utf8'));
    for (const err of parsed.errors) {
      errors.push(`${rel}: ${err}`);
    }
    allItems.push(...parsed.items);
  }

  if (checkQuotas) {
    const quotaRes = validateDatasetQuotas(allItems);
    errors.push(...quotaRes.errors);
  }

  const dupRes = detectDuplicatePrompts(allItems);
  if (!dupRes.ok) {
    for (const dup of dupRes.duplicates) {
      errors.push(`Duplicate prompt detected across ids [${dup.ids.join(', ')}]`);
    }
  }

  const calTexts = allItems.filter((it) => it.split === 'cal').map((it) => `${it.contextText}\n${it.instructions}`);
  const testTexts = allItems.filter((it) => it.split === 'test').map((it) => `${it.contextText}\n${it.instructions}`);
  const oodTexts = allItems.filter((it) => it.split === 'ood').map((it) => `${it.contextText}\n${it.instructions}`);

  const calVsTest = detectFiveGramOverlap(calTexts, testTexts);
  if (calVsTest.hasLeaks) {
    errors.push(`Cross-split 5-gram leak detected between cal and test (${calVsTest.leakedEvalIndices.length} items)`);
  }
  const calVsOod = detectFiveGramOverlap(calTexts, oodTexts);
  if (calVsOod.hasLeaks) {
    errors.push(`Cross-split 5-gram leak detected between cal and ood (${calVsOod.leakedEvalIndices.length} items)`);
  }
  const testVsOod = detectFiveGramOverlap(testTexts, oodTexts);
  if (testVsOod.hasLeaks) {
    errors.push(`Cross-split 5-gram leak detected between test and ood (${testVsOod.leakedEvalIndices.length} items)`);
  }

  if (errors.length > 0) {
    return {
      ok: false,
      lockfilePath,
      lockfileSha256: '',
      sealedFiles: [],
      errors,
    };
  }

  const lockEntries: string[] = [];
  const sealedFiles: string[] = [];

  for (const rel of jsonlRelToDataset) {
    const full = path.join(datasetDir, rel);
    if (chmodReadOnly) {
      fs.chmodSync(full, 0o444);
    }
    const digest = sha256File(full);
    const relFromLockDir = path.relative(lockfileBaseDir, full).replace(/\\/g, '/');
    lockEntries.push(`${digest}  ${relFromLockDir}`);
    sealedFiles.push(relFromLockDir);
  }

  if (fs.existsSync(lockfilePath)) {
    fs.chmodSync(lockfilePath, 0o644);
  }
  fs.writeFileSync(lockfilePath, lockEntries.join('\n') + '\n', 'utf8');
  if (chmodReadOnly) {
    fs.chmodSync(lockfilePath, 0o444);
  }

  return {
    ok: true,
    lockfilePath,
    lockfileSha256: sha256File(lockfilePath),
    sealedFiles,
    errors: [],
  };
}

export function verifyDatasetLockfile(options: VerifyLockfileOptions): VerifyLockfileResult {
  const baseDir = path.resolve(options.baseDir);
  const lockfilePath = path.resolve(options.lockfilePath ?? path.join(baseDir, 'LOCKFILE.sha256'));
  const lockBase = path.dirname(lockfilePath);
  const requireReadOnlyMode = options.requireReadOnlyMode ?? false;
  const datasetSubdir = options.datasetSubdir ?? 'dataset';
  const errors: string[] = [];

  if (!fs.existsSync(lockfilePath)) {
    return {
      ok: false,
      verifiedFiles: 0,
      lockfileSha256: '',
      errors: [`Missing lockfile: ${lockfilePath}`],
    };
  }

  const raw = fs.readFileSync(lockfilePath, 'utf8');
  const lines = raw.split(/\r?\n/).filter((l) => l.trim().length > 0);
  if (lines.length === 0) {
    return {
      ok: false,
      verifiedFiles: 0,
      lockfileSha256: sha256File(lockfilePath),
      errors: ['LOCKFILE.sha256 is empty'],
    };
  }

  const listedRelPaths = new Set<string>();
  let verifiedFiles = 0;

  for (const line of lines) {
    const match = line.match(/^([0-9a-f]{64})\s{2}(.+)$/);
    if (!match) {
      errors.push(`Malformed LOCKFILE.sha256 line: "${line}"`);
      continue;
    }
    const expectedHash = match[1];
    const relPath = match[2];
    if (!expectedHash || !relPath) {
      errors.push(`Malformed LOCKFILE.sha256 entry: "${line}"`);
      continue;
    }
    if (path.isAbsolute(relPath) || relPath.split('/').includes('..')) {
      errors.push(`Forbidden path traversal or absolute path in LOCKFILE.sha256: "${relPath}"`);
      continue;
    }

    const fullPath = path.resolve(lockBase, relPath);
    const lockBaseWithSep = lockBase.endsWith(path.sep) ? lockBase : lockBase + path.sep;
    if (!fullPath.startsWith(lockBaseWithSep)) {
      errors.push(`Lockfile entry escapes base directory: "${relPath}"`);
      continue;
    }
    if (!fs.existsSync(fullPath)) {
      errors.push(`Sealed file missing: "${relPath}"`);
      continue;
    }

    const actualHash = sha256File(fullPath);
    if (actualHash !== expectedHash) {
      errors.push(`SHA-256 mismatch on "${relPath}": expected ${expectedHash}, got ${actualHash}`);
      continue;
    }

    if (requireReadOnlyMode) {
      const mode = fs.statSync(fullPath).mode & 0o777;
      if ((mode & 0o222) !== 0) {
        errors.push(`Sealed file "${relPath}" must be read-only (0444), found mode ${mode.toString(8)}`);
      }
    }

    listedRelPaths.add(relPath.replace(/\\/g, '/'));
    verifiedFiles += 1;
  }

  const datasetDir = path.join(lockBase, datasetSubdir);
  if (fs.existsSync(datasetDir)) {
    const diskJsonlFiles = collectJsonlFiles(datasetDir, lockBase);
    for (const f of diskJsonlFiles) {
      if (!listedRelPaths.has(f)) {
        errors.push(`Unsealed .jsonl file present in dataset directory: "${f}"`);
      }
    }
  }

  return {
    ok: errors.length === 0,
    verifiedFiles,
    lockfileSha256: sha256File(lockfilePath),
    errors,
  };
}

function runCli(): void {
  const args = process.argv.slice(2);
  const mode = args.includes('--verify') ? 'verify' : 'seal';
  const skipQuotas = args.includes('--allow-partial');
  const requireRo = args.includes('--require-readonly');

  let datasetDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), 'dataset');
  let lockfilePath: string | undefined;

  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--dataset' && args[i + 1]) {
      datasetDir = path.resolve(args[i + 1]!);
      i += 1;
    } else if (args[i] === '--lockfile' && args[i + 1]) {
      lockfilePath = path.resolve(args[i + 1]!);
      i += 1;
    }
  }

  if (mode === 'verify') {
    const verifyOpts: VerifyLockfileOptions = {
      baseDir: path.dirname(datasetDir),
      requireReadOnlyMode: requireRo,
    };
    if (lockfilePath !== undefined) verifyOpts.lockfilePath = lockfilePath;
    const res = verifyDatasetLockfile(verifyOpts);
    if (!res.ok) {
      console.error('❌ LOCKFILE.sha256 verification FAILED:');
      for (const e of res.errors) console.error(`  - ${e}`);
      process.exit(1);
    }
    console.log(`✅ Verified ${res.verifiedFiles} sealed files (lockfile sha256:${res.lockfileSha256.slice(0, 12)}...)`);
    return;
  }

  const sealOpts: SealOptions = {
    datasetDir,
    validateQuotas: !skipQuotas,
  };
  if (lockfilePath !== undefined) sealOpts.lockfilePath = lockfilePath;
  const res = sealDatasetLockfile(sealOpts);
  if (!res.ok) {
    console.error('❌ Dataset sealing FAILED:');
    for (const e of res.errors) console.error(`  - ${e}`);
    process.exit(1);
  }
  console.log(`✅ Sealed ${res.sealedFiles.length} files at mode 0444 -> ${res.lockfilePath} (sha256:${res.lockfileSha256.slice(0, 12)}...)`);
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  runCli();
}
