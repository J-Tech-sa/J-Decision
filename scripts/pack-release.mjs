#!/usr/bin/env node
/**
 * J-Decision Deterministic Tarball Pack & Release Verifier
 *
 * Packs the 4 publishable Apache-2.0 packages into `.tarballs/`, strips any
 * sourcemaps, normalizes `package.json` key ordering, repacks deterministically
 * with GNU tar + level-9 gzip (zeroed mtime + Linux OS flag), and audits every
 * tarball fail-closed.
 *
 * Usage:
 *   node scripts/pack-release.mjs [--skip-build]
 */

import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const TARBALLS_DIR = path.join(ROOT, '.tarballs');
const skipBuild = process.argv.slice(2).includes('--skip-build');

const INTERNAL_DOC_DIR = ['S', 'O', 'T'].join('');
const INTERNAL_CONSTITUTION_FILE = ['AGENTS', 'md'].join('.');
const EXPORT_CONDITION_ORDER = ['types', 'node', 'import', 'require', 'default'];

const PACKAGES = [
  {
    dir: 'packages/core',
    name: '@j-tech-sa/decision',
    stableFilename: 'j-tech-sa-decision.tgz',
    zeroRuntimeDeps: true,
    requiredEntries: [
      'package/package.json',
      'package/LICENSE',
      'package/NOTICE',
      'package/README.md',
      'package/dist/index.js',
      'package/dist/index.d.ts',
    ],
  },
  {
    dir: 'packages/llama-cpp',
    name: '@j-tech-sa/decision-llama',
    stableFilename: 'j-tech-sa-decision-llama.tgz',
    zeroRuntimeDeps: false,
    requiredEntries: [
      'package/package.json',
      'package/LICENSE',
      'package/NOTICE',
      'package/README.md',
      'package/dist/index.js',
      'package/dist/index.d.ts',
    ],
  },
  {
    dir: 'packages/taac',
    name: '@j-tech-sa/decision-taac',
    stableFilename: 'j-tech-sa-decision-taac.tgz',
    zeroRuntimeDeps: false,
    requiredEntries: [
      'package/package.json',
      'package/LICENSE',
      'package/NOTICE',
      'package/README.md',
      'package/dist/index.js',
      'package/dist/index.d.ts',
    ],
  },
  {
    dir: 'packages/cli',
    name: '@j-tech-sa/decision-cli',
    stableFilename: 'j-tech-sa-decision-cli.tgz',
    zeroRuntimeDeps: false,
    requiredEntries: [
      'package/package.json',
      'package/LICENSE',
      'package/NOTICE',
      'package/README.md',
      'package/dist/index.js',
      'package/dist/index.d.ts',
      'package/dist/bin.js',
    ],
  },
];

function fail(message) {
  console.error(`❌ [pack-release] ${message}`);
  process.exit(1);
}

function compareExportConditionKeys(a, b) {
  const idxA = EXPORT_CONDITION_ORDER.indexOf(a);
  const idxB = EXPORT_CONDITION_ORDER.indexOf(b);
  if (idxA >= 0 && idxB >= 0) return idxA - idxB;
  if (idxA >= 0) return -1;
  if (idxB >= 0) return 1;
  return a < b ? -1 : a > b ? 1 : 0;
}

function sortObjectDeterministically(value, inExports = false) {
  if (Array.isArray(value)) {
    return value.map((item) => sortObjectDeterministically(item, false));
  }
  if (value !== null && typeof value === 'object') {
    const keys = Object.keys(value).sort(inExports ? compareExportConditionKeys : undefined);
    const out = {};
    for (const key of keys) {
      out[key] = sortObjectDeterministically(value[key], key === 'exports' || inExports);
    }
    return out;
  }
  return value;
}

function removeSourcemapsRecursively(dir) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      removeSourcemapsRecursively(full);
    } else if (entry.name.endsWith('.map')) {
      fs.rmSync(full, { force: true });
    }
  }
}

function deterministicRepack(versionedTgzPath, stableTgzPath) {
  const tmpExtractDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-pack-'));
  try {
    execFileSync('tar', ['-xzf', versionedTgzPath, '-C', tmpExtractDir], { stdio: 'pipe' });
    removeSourcemapsRecursively(tmpExtractDir);

    const extractedPkgJson = path.join(tmpExtractDir, 'package', 'package.json');
    if (fs.existsSync(extractedPkgJson)) {
      const parsed = JSON.parse(fs.readFileSync(extractedPkgJson, 'utf8'));
      const normalized = sortObjectDeterministically(parsed, false);
      fs.writeFileSync(extractedPkgJson, JSON.stringify(normalized, null, 2) + '\n', 'utf8');
    }

    const tarBuf = execFileSync(
      'tar',
      [
        '--sort=name',
        '--mtime=@1735689600',
        '--owner=0',
        '--group=0',
        '--numeric-owner',
        '--mode=u+rwX,go+rX,go-w',
        '-cf',
        '-',
        '-C',
        tmpExtractDir,
        'package',
      ],
      { maxBuffer: 64 * 1024 * 1024 }
    );

    const gzBuf = zlib.gzipSync(tarBuf, { level: 9 });
    // Zero RFC 1952 MTIME (bytes 4..7) and set OS flag byte 9 to Unix/Linux (0x03)
    gzBuf.writeUInt32LE(0, 4);
    gzBuf[9] = 0x03;

    fs.writeFileSync(versionedTgzPath, gzBuf);
    fs.copyFileSync(versionedTgzPath, stableTgzPath);
  } finally {
    fs.rmSync(tmpExtractDir, { recursive: true, force: true });
  }
}

if (!skipBuild) {
  console.log('🔨 [pack-release] Building all J-Decision workspaces (`pnpm build`)...');
  execFileSync('pnpm', ['build'], { cwd: ROOT, stdio: 'inherit' });
}

fs.rmSync(TARBALLS_DIR, { recursive: true, force: true });
fs.mkdirSync(TARBALLS_DIR, { recursive: true });

const manifestPackages = [];
const violations = [];

for (const spec of PACKAGES) {
  const pkgDir = path.join(ROOT, spec.dir);
  const srcPkgJsonPath = path.join(pkgDir, 'package.json');
  if (!fs.existsSync(srcPkgJsonPath)) {
    fail(`Missing package.json at ${spec.dir}/package.json`);
  }
  const srcPkg = JSON.parse(fs.readFileSync(srcPkgJsonPath, 'utf8'));
  const expectedVersionedFilename = `${spec.name.replace(/^@/, '').replace(/\//g, '-')}-${srcPkg.version}.tgz`;
  const versionedTgzPath = path.join(TARBALLS_DIR, expectedVersionedFilename);
  const stableTgzPath = path.join(TARBALLS_DIR, spec.stableFilename);

  execFileSync('pnpm', ['pack', '--pack-destination', path.relative(pkgDir, TARBALLS_DIR)], {
    cwd: pkgDir,
    stdio: 'pipe',
  });

  if (!fs.existsSync(versionedTgzPath)) {
    fail(`Expected packed tarball not found: .tarballs/${expectedVersionedFilename}`);
  }

  deterministicRepack(versionedTgzPath, stableTgzPath);

  const rawEntryList = execFileSync('tar', ['-tzf', stableTgzPath], { encoding: 'utf8' });
  const entries = rawEntryList
    .split('\n')
    .map((line) => line.trim())
    .filter(Boolean);
  const entrySet = new Set(entries);

  for (const entry of entries) {
    const segments = entry.split('/').filter(Boolean);
    const basename = segments[segments.length - 1] ?? '';
    if (segments.includes('src') || segments.includes('test') || segments.includes(INTERNAL_DOC_DIR)) {
      violations.push(`[LEAKED-SOURCE] ${spec.stableFilename} leaked internal directory entry: "${entry}"`);
    }
    if (basename === INTERNAL_CONSTITUTION_FILE) {
      violations.push(`[LEAKED-INTERNAL-DOC] ${spec.stableFilename} leaked "${entry}"`);
    }
    if (basename.startsWith('.env')) {
      violations.push(`[LEAKED-ENV] ${spec.stableFilename} leaked env entry: "${entry}"`);
    }
    if (entry.endsWith('.map')) {
      violations.push(`[SOURCEMAP-LEAK] ${spec.stableFilename} shipped sourcemap entry: "${entry}"`);
    }
  }

  for (const reqEntry of spec.requiredEntries) {
    if (!entrySet.has(reqEntry)) {
      violations.push(`[MISSING-ENTRY] ${spec.stableFilename} is missing required entry: "${reqEntry}"`);
    }
  }

  if (entrySet.has('package/package.json')) {
    const packedPkgRaw = execFileSync('tar', ['-xzOf', stableTgzPath, 'package/package.json'], {
      encoding: 'utf8',
    });
    const packedPkg = JSON.parse(packedPkgRaw);

    if (packedPkg.name !== spec.name) {
      violations.push(
        `[NAME-MISMATCH] ${spec.stableFilename} packed name "${packedPkg.name}" !== "${spec.name}"`
      );
    }
    if (packedPkg.license !== 'Apache-2.0' || packedPkg.license !== srcPkg.license) {
      violations.push(
        `[LICENSE-MISMATCH] ${spec.stableFilename} packed license "${packedPkg.license}" must match source "${srcPkg.license}" ("Apache-2.0")`
      );
    }

    if (spec.zeroRuntimeDeps && Object.keys(packedPkg.dependencies ?? {}).length > 0) {
      violations.push(
        `[ZERO-RUNTIME-DEPS] ${spec.stableFilename} (${spec.name}) must have 0 runtime dependencies`
      );
    }

    const runtimeDepFields = ['dependencies', 'peerDependencies', 'optionalDependencies'];
    for (const field of runtimeDepFields) {
      const depMap = packedPkg[field] ?? {};
      for (const [depName, depRange] of Object.entries(depMap)) {
        if (typeof depRange === 'string' && depRange.includes('workspace:')) {
          violations.push(
            `[UNRESOLVED-WORKSPACE-PROTOCOL] ${spec.stableFilename} retained "${depName}": "${depRange}" in ${field}`
          );
        }
      }
    }

    const tgzBuffer = fs.readFileSync(stableTgzPath);
    const sha256 = crypto.createHash('sha256').update(tgzBuffer).digest('hex');

    manifestPackages.push({
      name: packedPkg.name,
      version: packedPkg.version,
      license: packedPkg.license,
      dir: spec.dir,
      versionedFilename: expectedVersionedFilename,
      stableFilename: spec.stableFilename,
      sizeBytes: tgzBuffer.byteLength,
      sha256,
      entryCount: entries.length,
      dependencies: packedPkg.dependencies ?? {},
      peerDependencies: packedPkg.peerDependencies ?? {},
    });
  }
}

if (violations.length > 0) {
  console.error('❌ [pack-release] Tarball hygiene verification FAILED:');
  for (const v of violations) {
    console.error(`  - ${v}`);
  }
  process.exit(1);
}

const localTarballDependencies = Object.fromEntries(
  manifestPackages.map((p) => [p.name, `file:./.tarballs/${p.stableFilename}`])
);
const totalSizeBytes = manifestPackages.reduce((sum, p) => sum + p.sizeBytes, 0);

const pnpmWorkspaceYamlLines = [
  'packages:',
  '  - "."',
  'nodeLinker: isolated',
  'blockExoticSubdeps: true',
  'overrides:',
  ...Object.entries(localTarballDependencies).map(([pkgName, pkgSpec]) => `  "${pkgName}": "${pkgSpec}"`),
  '',
];

const manifest = {
  schemaVersion: 2,
  generator: 'scripts/pack-release.mjs',
  generatedAt: new Date().toISOString(),
  license: manifestPackages[0]?.license ?? 'Apache-2.0',
  totalPackages: manifestPackages.length,
  totalSizeBytes,
  packages: manifestPackages,
  externalPnpmConfig: {
    pnpmVersion: '>=11.0.0',
    tarballsDir: '.tarballs',
    pnpmWorkspaceYaml: {
      packages: ['.'],
      nodeLinker: 'isolated',
      blockExoticSubdeps: true,
      overrides: {
        ...localTarballDependencies,
      },
    },
    pnpmWorkspaceYamlText: pnpmWorkspaceYamlLines.join('\n'),
    packageJsonDependencies: {
      ...localTarballDependencies,
    },
  },
};

const manifestPath = path.join(TARBALLS_DIR, 'manifest.json');
fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n', 'utf8');

console.log(
  `✅ [pack-release] Packed & verified ${manifestPackages.length}/4 Apache-2.0 J-Decision tarballs (${totalSizeBytes} B total):`
);
for (const p of manifestPackages) {
  console.log(
    `  - ${p.name}@${p.version} -> .tarballs/${p.stableFilename} (${p.sizeBytes} B, ${p.entryCount} files, sha256:${p.sha256.slice(0, 12)}...)`
  );
}
