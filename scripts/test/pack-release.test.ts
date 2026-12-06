import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');

describe('pack-release pnpm v11 manifest generation', () => {
  it('emits valid pnpm v11 pnpm-workspace.yaml overrides without sibling relative paths', () => {
    execFileSync(process.execPath, [path.join(REPO_ROOT, 'scripts', 'pack-release.mjs'), '--skip-build'], {
      cwd: REPO_ROOT,
      stdio: 'pipe',
    });

    const manifestPath = path.join(REPO_ROOT, '.tarballs', 'manifest.json');
    const rawManifest = fs.readFileSync(manifestPath, 'utf8');
    assert.equal(rawManifest.includes('../'), false, 'manifest.json must not contain sibling relative ../ paths');

    const manifest = JSON.parse(rawManifest) as {
      schemaVersion: number;
      totalPackages: number;
      packages: Array<{ name: string; stableFilename: string; sha256: string }>;
      externalPnpmConfig: {
        pnpmVersion: string;
        tarballsDir: string;
        pnpmWorkspaceYaml: {
          packages: string[];
          nodeLinker: string;
          blockExoticSubdeps: boolean;
          overrides: Record<string, string>;
        };
        pnpmWorkspaceYamlText: string;
        packageJsonDependencies: Record<string, string>;
        rootPackageJson?: unknown;
      };
    };

    assert.equal(manifest.schemaVersion, 2);
    assert.equal(manifest.totalPackages, 4);
    assert.equal(manifest.packages.length, 4);
    assert.equal('rootPackageJson' in manifest.externalPnpmConfig, false);
    assert.equal(manifest.externalPnpmConfig.pnpmVersion, '>=11.0.0');
    assert.equal(manifest.externalPnpmConfig.tarballsDir, '.tarballs');
    assert.deepEqual(manifest.externalPnpmConfig.pnpmWorkspaceYaml.packages, ['.']);
    assert.equal(manifest.externalPnpmConfig.pnpmWorkspaceYaml.nodeLinker, 'isolated');
    assert.equal(manifest.externalPnpmConfig.pnpmWorkspaceYaml.blockExoticSubdeps, true);

    const overrides = manifest.externalPnpmConfig.pnpmWorkspaceYaml.overrides;
    const deps = manifest.externalPnpmConfig.packageJsonDependencies;
    assert.deepEqual(Object.keys(overrides).sort(), Object.keys(deps).sort());
    assert.equal(Object.keys(overrides).length, 4);

    for (const pkg of manifest.packages) {
      const expectedRef = `file:./.tarballs/${pkg.stableFilename}`;
      assert.equal(overrides[pkg.name], expectedRef);
      assert.equal(deps[pkg.name], expectedRef);
      assert.ok(manifest.externalPnpmConfig.pnpmWorkspaceYamlText.includes(`"${pkg.name}": "${expectedRef}"`));
    }
    assert.ok(manifest.externalPnpmConfig.pnpmWorkspaceYamlText.startsWith('packages:\n  - "."\n'));
    assert.ok(manifest.externalPnpmConfig.pnpmWorkspaceYamlText.includes('\noverrides:\n'));
  });
});
