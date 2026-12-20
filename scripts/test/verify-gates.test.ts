/**
 * Behavioral Supply-Chain, License, Provenance & Release Hygiene Tests (`Rule T`)
 *
 * Exercises `scripts/verify-gates.mjs` against real isolated workspaces in
 * `os.tmpdir()` and in-memory audits with zero source-file regex grepping.
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import zlib from 'node:zlib';
import {
  ALLOWED_BRAND_PNG_ASSETS,
  MAX_BRAND_PNG_BYTES,
  PNG_MAGIC,
  auditBenchmarkDocRot,
  auditBrandPngAsset,
  auditCandidateArtifacts,
  auditCliFlagsAndCompose,
  auditConformalBonferroniGrid,
  auditDocSigningClaims,
  auditHfReleaseManifest,
  auditJsonCodeFences,
  auditMarkdownLinksAndAssets,
  auditPackageJsonObject,
  auditPnpmLockfile,
  auditPublishableContent,
  auditPythonPyproject,
  auditRetiredProofB,
  auditSealedDatasetLockfile,
  auditSecrets,
  auditTarballs,
  auditTelemetryAndModels,
  auditWorkflowSecurity,
  evaluateLicenseExpression,
  githubHeadingSlug,
  isPrcModelAllowlisted,
  runCliVerification,
} from '../verify-gates.mjs';
import { buildAirgapWorkspace } from '../build-airgap.mjs';
import { fitSplitConformalQuantiles } from '../../packages/core/src/conformal.ts';

const VALID_LOCKFILE_SNIPPET = `lockfileVersion: '9.0'

importers:

  .:
    devDependencies:
      typescript:
        specifier: ^5.9.0
        version: 5.9.3

  packages/cli:
    dependencies:
      '@j-tech-sa/decision':
        specifier: workspace:*
        version: link:../core

  packages/core: {}

  packages/llama-cpp:
    dependencies:
      '@j-tech-sa/decision':
        specifier: workspace:*
        version: link:../core

  packages/taac:
    dependencies:
      '@j-tech-sa/decision':
        specifier: workspace:*
        version: link:../core

packages:

  typescript@5.9.3:
    resolution: {integrity: sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==}

snapshots:

  typescript@5.9.3: {}
`;

function createCleanMockWorkspace(): string {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-gates-'));

  fs.writeFileSync(
    path.join(root, 'README.md'),
    '# J-Decision\n\nBenchmarks on `J-Decision-Bench-AR-EN`: `PENDING_REAL_EXECUTION`.\n',
    'utf8'
  );
  fs.writeFileSync(
    path.join(root, 'AGENTS.md'),
    '# AGENTS.md — Engineering Standards for J-Decision\n',
    'utf8'
  );
  fs.writeFileSync(
    path.join(root, 'pnpm-workspace.yaml'),
    "packages:\n  - 'packages/*'\n\nnodeLinker: isolated\nblockExoticSubdeps: true\n",
    'utf8'
  );
  fs.writeFileSync(
    path.join(root, 'package.json'),
    JSON.stringify({ name: '@j-tech-sa/j-decision-workspace', version: '0.1.0-dev', private: true, license: 'Apache-2.0' }, null, 2) + '\n',
    'utf8'
  );
  fs.writeFileSync(path.join(root, 'tsconfig.base.json'), '{"compilerOptions":{"strict":true}}\n', 'utf8');
  fs.writeFileSync(path.join(root, 'tsconfig.json'), '{"extends":"./tsconfig.base.json","files":[]}\n', 'utf8');
  fs.writeFileSync(path.join(root, 'pnpm-lock.yaml'), VALID_LOCKFILE_SNIPPET, 'utf8');
  fs.writeFileSync(path.join(root, 'LICENSE'), 'Apache License Version 2.0\n', 'utf8');
  fs.writeFileSync(path.join(root, 'NOTICE'), 'J-Decision Copyright 2026 J-Tech (Saudi Arabia)\n', 'utf8');

  const pkgConfigs: Array<{ dir: string; name: string; deps?: Record<string, string> }> = [
    { dir: 'core', name: '@j-tech-sa/decision' },
    { dir: 'llama-cpp', name: '@j-tech-sa/decision-llama', deps: { '@j-tech-sa/decision': 'workspace:*' } },
    { dir: 'taac', name: '@j-tech-sa/decision-taac', deps: { '@j-tech-sa/decision': 'workspace:*' } },
    { dir: 'cli', name: '@j-tech-sa/decision-cli', deps: { '@j-tech-sa/decision': 'workspace:*' } },
  ];

  for (const cfg of pkgConfigs) {
    const pDir = path.join(root, 'packages', cfg.dir);
    fs.mkdirSync(path.join(pDir, 'src'), { recursive: true });
    fs.writeFileSync(path.join(pDir, 'LICENSE'), 'Apache-2.0\n', 'utf8');
    fs.writeFileSync(path.join(pDir, 'NOTICE'), 'J-Tech Notice\n', 'utf8');
    fs.writeFileSync(path.join(pDir, 'README.md'), `# ${cfg.name}\n`, 'utf8');
    fs.writeFileSync(path.join(pDir, 'src', 'index.ts'), 'export const ok = true;\n', 'utf8');
    const pkgObj: Record<string, unknown> = {
      name: cfg.name,
      version: '0.1.0-dev',
      license: 'Apache-2.0',
      files: ['dist', 'README.md', 'LICENSE', 'NOTICE'],
    };
    if (cfg.deps) {
      pkgObj.dependencies = cfg.deps;
    }
    fs.writeFileSync(path.join(pDir, 'package.json'), JSON.stringify(pkgObj, null, 2) + '\n', 'utf8');
  }

  return root;
}

function writeMinimalTarball(tgzPath: string, files: Record<string, string>): void {
  const stageDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdecision-tgz-stage-'));
  try {
    for (const [rel, content] of Object.entries(files)) {
      const full = path.join(stageDir, rel);
      fs.mkdirSync(path.dirname(full), { recursive: true });
      fs.writeFileSync(full, content, 'utf8');
    }
    const tarBuf = execFileSync('tar', ['--sort=name', '--mtime=@1735689600', '-cf', '-', '-C', stageDir, 'package']);
    const gzBuf = zlib.gzipSync(tarBuf, { level: 9 });
    gzBuf.writeUInt32LE(0, 4);
    gzBuf[9] = 0x03;
    fs.mkdirSync(path.dirname(tgzPath), { recursive: true });
    fs.writeFileSync(tgzPath, gzBuf);
  } finally {
    fs.rmSync(stageDir, { recursive: true, force: true });
  }
}

describe('J-Decision Constitutional Gate Verifier', () => {
  it('passes a clean 4-package workspace and enforces --public-cutover removal of internal files', () => {
    const root = createCleanMockWorkspace();
    try {
      const cleanRes = runCliVerification(root, { publicCutover: true });
      assert.equal(cleanRes.ok, true, `Expected clean workspace to pass, got: ${cleanRes.violations.join('; ')}`);

      const agentsPath = path.join(root, 'AGENTS.md');
      const originalAgents = fs.readFileSync(agentsPath, 'utf8');
      fs.rmSync(agentsPath);
      const missingAgentsRes = runCliVerification(root, { publicCutover: true });
      assert.equal(missingAgentsRes.ok, false);
      assert.ok(
        missingAgentsRes.violations.some((v) => v.includes('[ROOT-MISSING]') && v.includes('AGENTS.md')),
        `Expected [ROOT-MISSING] for AGENTS.md, got: ${missingAgentsRes.violations.join('; ')}`
      );
      fs.writeFileSync(agentsPath, originalAgents, 'utf8');

      const internalDir = path.join(root, ['S', 'O', 'T'].join(''));
      fs.mkdirSync(internalDir, { recursive: true });
      fs.writeFileSync(path.join(internalDir, 'PLAN.md'), '# Internal Plan\n', 'utf8');

      const devRes = runCliVerification(root, { publicCutover: false });
      assert.equal(devRes.ok, true, `Expected dev workspace to pass, got: ${devRes.violations.join('; ')}`);

      const cutoverRes = runCliVerification(root, { publicCutover: true });
      assert.equal(cutoverRes.ok, false);
      const cutoverViolations = cutoverRes.violations.filter((v) => v.includes('[PUBLIC-CUTOVER]'));
      assert.equal(cutoverViolations.length, 1);
      assert.ok(cutoverViolations[0].includes(['S', 'O', 'T', '/'].join('')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects PRC dependencies, PRC registry mirrors, and PRC model identifiers outside allowlisted files', () => {
    const root = createCleanMockWorkspace();
    try {
      const cliPkgPath = path.join(root, 'packages', 'cli', 'package.json');
      const cliPkg = JSON.parse(fs.readFileSync(cliPkgPath, 'utf8'));
      cliPkg.dependencies['@qwen/sdk'] = '1.0.0';
      fs.writeFileSync(cliPkgPath, JSON.stringify(cliPkg, null, 2) + '\n', 'utf8');

      fs.writeFileSync(
        path.join(root, 'packages', 'cli', 'src', 'index.ts'),
        'export const defaultModel = "deepseek-r1-7b";\n',
        'utf8'
      );

      const res = runCliVerification(root);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]') && v.includes('@qwen/sdk')));
      assert.ok(res.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]') && v.includes('packages/cli/src/index.ts')));

      const badLock = auditPnpmLockfile(
        VALID_LOCKFILE_SNIPPET.replace(
          'resolution: {integrity: sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==}',
          'resolution: {integrity: sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==, tarball: https://registry.npmmirror.com/typescript/-/typescript-5.9.3.tgz}'
        ),
        { rootDir: root }
      );
      assert.equal(badLock.ok, false);
      assert.ok(badLock.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]')));

      assert.equal(isPrcModelAllowlisted('packages/core/src/provenance.ts'), true);
      assert.equal(isPrcModelAllowlisted('benchmarks/j-decision-bench-ar-en/schema.ts'), true);
      assert.equal(isPrcModelAllowlisted('AGENTS.md'), false);
      assert.equal(isPrcModelAllowlisted('packages/llama-cpp/src/client.ts'), false);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects copyleft licenses in SPDX expressions and installed node_modules packages', () => {
    for (const lic of ['Apache-2.0', 'MIT', 'BSD-3-Clause', '(MIT OR Apache-2.0)', 'ISC']) {
      assert.equal(evaluateLicenseExpression(lic).ok, true);
    }
    for (const bad of ['GPL-3.0-only', '(MIT OR GPL-3.0-only)', 'AGPL-3.0-only', 'BUSL-1.1', 'SSPL-1.0']) {
      assert.equal(evaluateLicenseExpression(bad).ok, false);
    }

    const root = createCleanMockWorkspace();
    try {
      const badNmPkgDir = path.join(root, 'node_modules', '.pnpm', 'evil@1.0.0', 'node_modules', 'evil');
      fs.mkdirSync(badNmPkgDir, { recursive: true });
      fs.writeFileSync(
        path.join(badNmPkgDir, 'package.json'),
        JSON.stringify({ name: 'evil', version: '1.0.0', license: 'GPL-3.0-only' }),
        'utf8'
      );

      const res = runCliVerification(root);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[GATE-J-INSTALLED]') && v.includes('GPL-3.0-only')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects machine-local path leaks anywhere, including internal docs, and rejects internal refs in publishable files', () => {
    const root = createCleanMockWorkspace();
    try {
      const homeLeak = ['', 'home', 'builder', 'J-Decision'].join('/');
      const wsLeak = ['', 'workspace', 'private', 'J-Decision'].join('/');
      const internalDir = path.join(root, ['S', 'O', 'T'].join(''));
      fs.mkdirSync(internalDir, { recursive: true });
      fs.writeFileSync(path.join(internalDir, 'NOTES.md'), `Built at ${homeLeak}\n`, 'utf8');
      fs.writeFileSync(path.join(root, 'packages', 'core', 'README.md'), `Path ${wsLeak}\n`, 'utf8');

      const sotPrefix = ['S', 'O', 'T', '/'].join('');
      const sotRef = sotPrefix + 'PLAN.md';
      const agentsRef = ['AGENTS', 'md'].join('.');
      fs.mkdirSync(path.join(root, 'training'), { recursive: true });
      fs.writeFileSync(path.join(root, 'training', 'README.md'), `See ${agentsRef}\n`, 'utf8');
      assert.equal(auditPublishableContent(`See ${agentsRef}\n`, 'training/README.md').ok, true);

      fs.writeFileSync(path.join(root, 'training', 'README.md'), `See ${sotRef} and ${agentsRef}\n`, 'utf8');

      const res = runCliVerification(root);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('NOTES.md') && v.includes('machine-local')));
      assert.ok(res.violations.some((v) => v.includes('packages/core/README.md') && v.includes('machine-local')));
      assert.ok(res.violations.some((v) => v.includes('[PUBLISH-HYGIENE]') && v.includes('training/README.md') && v.includes(sotPrefix)));
      assert.equal(
        res.violations.some((v) => v.includes('training/README.md') && v.includes(agentsRef)),
        false,
        `Did not expect AGENTS.md reference in training/README.md to trigger a violation, got: ${res.violations.join('; ')}`
      );

      // Public root AGENTS.md itself is audited for internal doc refs, machine paths, Arabic brand spellings, PRC domains, and PRC models
      const arabicBrand = ['جي', 'تك'].join('');
      const agentsSot = auditPublishableContent(`See ${sotRef}\n`, 'AGENTS.md');
      assert.equal(agentsSot.ok, false);
      assert.ok(agentsSot.violations.some((v) => v.includes('[PUBLISH-HYGIENE]') && v.includes(sotPrefix)));

      const agentsHome = auditPublishableContent(`Path ${homeLeak}\n`, 'AGENTS.md');
      assert.equal(agentsHome.ok, false);
      assert.ok(agentsHome.violations.some((v) => v.includes('[PUBLISH-HYGIENE]') && v.includes('machine-local')));

      const agentsWs = auditPublishableContent(`Path ${wsLeak}\n`, 'AGENTS.md');
      assert.equal(agentsWs.ok, false);
      assert.ok(agentsWs.violations.some((v) => v.includes('[PUBLISH-HYGIENE]') && v.includes('machine-local')));

      const agentsBrand = auditPublishableContent(`# ${arabicBrand}\n`, 'AGENTS.md');
      assert.equal(agentsBrand.ok, false);
      assert.ok(agentsBrand.violations.some((v) => v.includes('[BRAND-LAW]')));

      const agentsPrcDomain = auditPublishableContent('Mirror https://modelscope.cn/models/foo\n', 'AGENTS.md');
      assert.equal(agentsPrcDomain.ok, false);
      assert.ok(agentsPrcDomain.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]')));

      const agentsPrcModel = auditTelemetryAndModels('Use deepseek-r1-7b\n', 'AGENTS.md');
      assert.equal(agentsPrcModel.ok, false);
      assert.ok(agentsPrcModel.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]')));

      // End-to-end workspace scan also catches violations inside root AGENTS.md
      fs.writeFileSync(
        path.join(root, 'AGENTS.md'),
        `See ${sotRef} at ${homeLeak} (${arabicBrand}) https://modelscope.cn/models/foo deepseek-r1-7b\n`,
        'utf8'
      );
      const agentsWsRes = runCliVerification(root);
      assert.equal(agentsWsRes.ok, false);
      assert.ok(agentsWsRes.violations.some((v) => v.includes('AGENTS.md') && v.includes('[PUBLISH-HYGIENE]') && v.includes(sotPrefix)));
      assert.ok(agentsWsRes.violations.some((v) => v.includes('AGENTS.md') && v.includes('[PUBLISH-HYGIENE]') && v.includes('machine-local')));
      assert.ok(agentsWsRes.violations.some((v) => v.includes('AGENTS.md') && v.includes('[BRAND-LAW]')));
      assert.ok(agentsWsRes.violations.some((v) => v.includes('AGENTS.md') && v.includes('[ERR_PRC_ORIGIN_DENIED]') && v.includes('domain/origin')));
      assert.ok(agentsWsRes.violations.some((v) => v.includes('AGENTS.md') && v.includes('[ERR_PRC_ORIGIN_DENIED]') && v.includes('model identifier')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects .map files, unresolved workspace:* protocols, or missing NOTICE/LICENSE inside .tarballs', () => {
    const root = createCleanMockWorkspace();
    try {
      writeMinimalTarball(path.join(root, '.tarballs', 'j-tech-sa-decision-taac.tgz'), {
        'package/package.json': JSON.stringify({
          name: '@j-tech-sa/decision-taac',
          version: '0.1.0-dev',
          license: 'Apache-2.0',
          dependencies: { '@j-tech-sa/decision': 'workspace:*' },
        }),
        'package/LICENSE': 'Apache-2.0\n',
        'package/dist/index.js': 'export const ok = true;\n',
        'package/dist/index.js.map': '{"version":3}\n',
        'package/dist/index.d.ts': 'export declare const ok: true;\n',
      });

      const res = runCliVerification(root);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[TARBALL-SOURCEMAP]')));
      assert.ok(res.violations.some((v) => v.includes('[TARBALL-WORKSPACE-LEAK]')));
      assert.ok(res.violations.some((v) => v.includes('[TARBALL-MISSING]') && v.includes('package/NOTICE')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects missing NOTICE, non-zero core runtime deps, WAN telemetry imports, Arabic phonetic brands, and pre-seal benchmark claims', () => {
    const root = createCleanMockWorkspace();
    try {
      fs.rmSync(path.join(root, 'NOTICE'));
      fs.rmSync(path.join(root, 'packages', 'core', 'NOTICE'));

      const corePkgPath = path.join(root, 'packages', 'core', 'package.json');
      const corePkg = JSON.parse(fs.readFileSync(corePkgPath, 'utf8'));
      corePkg.dependencies = { 'some-helper': '1.0.0' };
      fs.writeFileSync(corePkgPath, JSON.stringify(corePkg, null, 2) + '\n', 'utf8');

      const arabicPhonetic = ['جاي', 'ديسيجن'].join(' ');
      fs.writeFileSync(
        path.join(root, 'packages', 'taac', 'src', 'index.ts'),
        `import * as Sentry from '@sentry/node';\nexport const brand = "${arabicPhonetic}";\n`,
        'utf8'
      );

      fs.writeFileSync(
        path.join(root, 'README.md'),
        '# J-Decision\n\nLive observed `J-Decision-Bench-AR-EN` result: ECE: 0.021\n',
        'utf8'
      );

      const res = runCliVerification(root);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[ROOT-MISSING]') && v.includes('NOTICE')));
      assert.ok(res.violations.some((v) => v.includes('[PACK-HYGIENE]') && v.includes('NOTICE')));
      assert.ok(res.violations.some((v) => v.includes('[ZERO-RUNTIME-DEPS]')));
      assert.ok(res.violations.some((v) => v.includes('[TELEMETRY-FORBIDDEN]')));
      assert.ok(res.violations.some((v) => v.includes('[BRAND-LAW]')));
      assert.ok(res.violations.some((v) => v.includes('[BENCHMARK-HONESTY]')));

      // Direct telemetry helper check across all 5 banned SDK patterns
      for (const snippet of [
        "import * as s from '@sentry/node';",
        "import ph from 'posthog-node';",
        "import mx from 'mixpanel';",
        "import amp from 'amplitude';",
        "import ot from '@opentelemetry/exporter-trace-otlp-http';",
      ]) {
        const t = auditTelemetryAndModels(snippet, 'packages/cli/src/index.ts');
        assert.equal(t.ok, false, `Expected telemetry rejection for: ${snippet}`);
      }

      // Direct package check for missing NOTICE in files array
      const pkgAudit = auditPackageJsonObject(
        { name: '@j-tech-sa/decision', license: 'Apache-2.0', files: ['dist', 'LICENSE'] },
        { relPath: 'packages/core/package.json' }
      );
      assert.equal(pkgAudit.ok, false);
      assert.ok(pkgAudit.violations.some((v) => v.includes('containing "NOTICE"')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('rejects orphaned lockfile entries and weak sha1 digests directly via auditPnpmLockfile', () => {
    const sha1Res = auditPnpmLockfile(
      VALID_LOCKFILE_SNIPPET.replace(
        'sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==',
        'sha1-AAAAAAAAAAAAAAAAAAAAAAAAAAA='
      )
    );
    assert.equal(sha1Res.ok, false);
    assert.ok(sha1Res.violations.some((v) => v.includes('sha1')));

    const badOrphan = auditPnpmLockfile(
      `lockfileVersion: '9.0'\nimporters:\n  .: {}\npackages:\n  unused@1.0.0:\n    resolution: {integrity: sha512-jl1vZzPDinLr9eUt3J/t7V6FgNEw9QjvBPdysz9KfQDD41fQrC2Y4vKQdiaUpFT4bXlb1RHhLpp8wtm6M5TgSw==}\nsnapshots:\n  unused@1.0.0: {}\n`
    );
    assert.equal(badOrphan.ok, false);
    assert.ok(badOrphan.violations.some((v) => v.includes('Orphaned lockfile')));
    assert.equal(sha1Res.violations.length >= 1, true);
  });

  it('validates auditPublishableContent behavior on clean vs leaked content', () => {
    assert.equal(auditPublishableContent('export const clean = 1;\n', 'packages/core/src/index.ts').ok, true);
    const bad = auditPublishableContent('https://modelscope.cn/models/foo\n', 'packages/core/README.md');
    assert.equal(bad.ok, false);
    assert.ok(bad.violations.some((v) => v.includes('[ERR_PRC_ORIGIN_DENIED]')));
  });

  it('rejects unspaced and hyphenated Arabic phonetic brand variants across all J-Tech brands (incl. J-Sigma, J-Airlock, J-Cyber)', () => {
    const root = createCleanMockWorkspace();
    try {
      const variants = [
        ['جي', 'تك'].join(''),
        ['جاي', 'تك'].join(''),
        ['جي', 'إيجنت'].join(''),
        ['جاي', 'ستار'].join('-'),
        ['جي', 'تاك'].join('-'),
        ['جاي', 'ديزاين'].join('-'),
        ['جي', 'ديسيجن'].join(''),
        ['جي', 'فويس'].join(''),
        ['جي', 'سيجما'].join(' '),
        ['جي', 'سيغما'].join('-'),
        ['جاي', 'سيغما'].join(''),
        ['جي', 'ايرلوك'].join(' '),
        ['جي', 'إيرلوك'].join('-'),
        ['جاي', 'أيرلوك'].join(''),
        ['جي', 'سايبر'].join(' '),
        ['جاي', 'سايبر'].join('-'),
        ['جيه', 'سايبر'].join(''),
      ];
      for (const variant of variants) {
        const res = auditPublishableContent(`export const x = "${variant}";\n`, 'packages/core/src/index.ts');
        assert.equal(res.ok, false, `Expected [BRAND-LAW] violation for variant "${variant}"`);
        assert.ok(res.violations.some((v) => v.includes('[BRAND-LAW]')));
      }

      fs.writeFileSync(
        path.join(root, 'packages', 'core', 'src', 'index.ts'),
        `export const x = "${['جي', 'تك'].join('')}";\n`,
        'utf8'
      );
      const wsRes = runCliVerification(root);
      assert.equal(wsRes.ok, false);
      assert.ok(wsRes.violations.some((v) => v.includes('[BRAND-LAW]')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('enforces read-only LOCKFILE.sha256 and SHA-256 dataset integrity via auditSealedDatasetLockfile', () => {
    const root = createCleanMockWorkspace();
    const benchDir = path.join(root, 'benchmarks', 'j-decision-bench-ar-en');
    const datasetDir = path.join(benchDir, 'dataset');
    const calPath = path.join(datasetDir, 'cal.jsonl');
    const lockPath = path.join(benchDir, 'LOCKFILE.sha256');
    try {
      fs.mkdirSync(datasetDir, { recursive: true });
      const calText = '{"id":"c1"}\n';
      const calSha = crypto.createHash('sha256').update(calText, 'utf8').digest('hex');
      fs.writeFileSync(calPath, calText, { encoding: 'utf8', mode: 0o444 });
      fs.writeFileSync(lockPath, `${calSha}  dataset/cal.jsonl\n`, { encoding: 'utf8', mode: 0o444 });
      fs.chmodSync(calPath, 0o444);
      fs.chmodSync(lockPath, 0o444);

      const cleanAudit = auditSealedDatasetLockfile(root);
      assert.equal(cleanAudit.ok, true, cleanAudit.violations.join('; '));
      assert.equal(runCliVerification(root).ok, true);
      assert.equal(runCliVerification(root, { strictSealedMode: true }).ok, true);

      // Fresh git clone / CI mode (0644) MUST pass default SHA-256 verification,
      // while --strict-sealed-mode enforces read-only (0444) permissions.
      fs.chmodSync(lockPath, 0o644);
      fs.chmodSync(calPath, 0o644);
      const freshCloneRes = runCliVerification(root);
      assert.equal(freshCloneRes.ok, true, freshCloneRes.violations.join('; '));

      const strictLockRes = runCliVerification(root, { strictSealedMode: true });
      assert.equal(strictLockRes.ok, false);
      assert.ok(strictLockRes.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('LOCKFILE.sha256')));
      assert.ok(strictLockRes.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('read-only')));
      fs.chmodSync(lockPath, 0o444);

      // Tampered sealed dataset file must fail SHA-256 check in BOTH default (CI) and strict modes
      fs.writeFileSync(calPath, '{"id":"tampered"}\n', 'utf8');
      const tamperedDefault = runCliVerification(root);
      assert.equal(tamperedDefault.ok, false);
      assert.ok(tamperedDefault.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('SHA-256 mismatch')));
      assert.equal(
        tamperedDefault.violations.some((v) => v.includes('read-only')),
        false,
      );

      const tamperedStrict = runCliVerification(root, { strictSealedMode: true });
      assert.equal(tamperedStrict.ok, false);
      assert.ok(tamperedStrict.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('read-only')));
      assert.ok(tamperedStrict.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('SHA-256 mismatch')));

      fs.chmodSync(calPath, 0o444);
      const tamperedRo = runCliVerification(root, { strictSealedMode: true });
      assert.equal(tamperedRo.ok, false);
      assert.ok(tamperedRo.violations.some((v) => v.includes('[SEALED-DATASET]') && v.includes('SHA-256 mismatch')));
    } finally {
      if (fs.existsSync(lockPath)) fs.chmodSync(lockPath, 0o644);
      if (fs.existsSync(calPath)) fs.chmodSync(calPath, 0o644);
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('enforces [ZERO-RUNTIME-DEPS] across all 4 TS packages and sdks/python/pyproject.toml', () => {
    const root = createCleanMockWorkspace();
    try {
      const cliPkg = {
        name: '@j-tech-sa/decision-cli',
        version: '0.1.0-dev',
        license: 'Apache-2.0',
        files: ['dist', 'README.md', 'LICENSE', 'NOTICE'],
        dependencies: {
          '@j-tech-sa/decision': 'workspace:*',
          chalk: '^5.0.0',
        },
      };
      const cliAudit = auditPackageJsonObject(cliPkg, { relPath: 'packages/cli/package.json' });
      assert.equal(cliAudit.ok, false);
      assert.ok(cliAudit.violations.some((v) => v.includes('[ZERO-RUNTIME-DEPS]') && v.includes('chalk')));

      const llamaPkg = {
        name: '@j-tech-sa/decision-llama',
        version: '0.1.0-dev',
        license: 'Apache-2.0',
        files: ['dist', 'README.md', 'LICENSE', 'NOTICE'],
        dependencies: {
          '@j-tech-sa/decision': 'workspace:*',
          undici: '^6.0.0',
        },
      };
      const llamaAudit = auditPackageJsonObject(llamaPkg, { relPath: 'packages/llama-cpp/package.json' });
      assert.equal(llamaAudit.ok, false);
      assert.ok(llamaAudit.violations.some((v) => v.includes('[ZERO-RUNTIME-DEPS]') && v.includes('undici')));

      const pyDir = path.join(root, 'sdks', 'python');
      fs.mkdirSync(pyDir, { recursive: true });
      fs.writeFileSync(
        path.join(pyDir, 'pyproject.toml'),
        '[project]\nname = "j-decision"\nversion = "0.1.0.dev0"\nlicense = "Apache-2.0"\ndependencies = []\n',
        'utf8',
      );
      assert.equal(auditPythonPyproject(root).ok, true);

      fs.writeFileSync(
        path.join(pyDir, 'pyproject.toml'),
        '[project]\nname = "j-decision"\nversion = "0.1.0.dev0"\nlicense = "Apache-2.0"\ndependencies = ["requests>=2.31"]\n',
        'utf8',
      );
      const badPy = auditPythonPyproject(root);
      assert.equal(badPy.ok, false);
      assert.ok(badPy.violations.some((v) => v.includes('[ZERO-RUNTIME-DEPS]') && v.includes('requests')));
      assert.equal(runCliVerification(root).ok, false);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('reports public cutover on --public-cutover and catches historical internal doc objects in git history', () => {
    const root = createCleanMockWorkspace();
    try {
      const sotDir = path.join(root, ['S', 'O', 'T'].join(''));
      fs.mkdirSync(sotDir, { recursive: true });
      fs.writeFileSync(path.join(sotDir, 'PLAN.md'), '# Internal Plan\n', 'utf8');

      // Working tree failure uses "public cutover"
      const diskRes = runCliVerification(root, { publicCutover: true });
      assert.equal(diskRes.ok, false);
      assert.ok(diskRes.violations.every((v) => v.includes('public cutover') && !v.includes('Wave 4.1') && !v.includes('Stage 2 Wave 3.5')));

      // Initialize git repo, commit internal doc files (keeping public AGENTS.md), then remove internal docs from HEAD (leaving historical git objects)
      execFileSync('git', ['-C', root, 'init'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.email', 'test@example.com'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.name', 'Test'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'add', '.'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'commit', '-m', 'add internal'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'rm', '-rf', ['S', 'O', 'T'].join('')], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'commit', '-m', 'remove internal from head'], { stdio: 'pipe' });

      // Working tree has no internal doc files, so dev mode passes, but --public-cutover MUST catch history objects
      assert.equal(runCliVerification(root, { publicCutover: false }).ok, true);
      const historyCutoverRes = runCliVerification(root, { publicCutover: true });
      assert.equal(historyCutoverRes.ok, false);
      assert.ok(
        historyCutoverRes.violations.some((v) => v.includes('[PUBLIC-CUTOVER]') && v.includes('public cutover') && v.includes('Git object history'))
      );

      // Re-init clean orphan history WITH public AGENTS.md (no internal docs) and verify --public-cutover passes
      fs.rmSync(path.join(root, '.git'), { recursive: true, force: true });
      assert.equal(fs.existsSync(path.join(root, 'AGENTS.md')), true);
      execFileSync('git', ['-C', root, 'init'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.email', 'engineering@j-tech.sa'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.name', 'J-Tech Engineering'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'add', '.'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'commit', '-m', 'Initial Apache-2.0 public release'], { stdio: 'pipe' });
      const cleanCutoverRes = runCliVerification(root, { publicCutover: true });
      assert.equal(cleanCutoverRes.ok, true, cleanCutoverRes.violations.join('; '));

      // Unreachable/dangling git object MUST be flagged on --public-cutover
      execFileSync('git', ['-C', root, 'hash-object', '-w', '--stdin'], {
        input: 'dangling orphan blob\n',
        stdio: ['pipe', 'pipe', 'pipe'],
      });
      const danglingCutoverRes = runCliVerification(root, { publicCutover: true });
      assert.equal(danglingCutoverRes.ok, false);
      assert.ok(
        danglingCutoverRes.violations.some((v) => v.includes('unreachable/dangling objects')),
        danglingCutoverRes.violations.join('; '),
      );
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('enforces P0-S1 allowGitCheckoutMode vs strictSealedMode, auditSecrets, binary detection, tarball manifest SHA-256, Python optional/build deps, and lockfile overrides/file:/npm:', () => {
    const root = createCleanMockWorkspace();
    try {
      // 1. P0-S1: 0644 sealed dataset passes cryptographic SHA-256 with allowGitCheckoutMode or default, fails strictSealedMode alone, always fails tampered SHA-256
      const benchDir = path.join(root, 'benchmarks', 'j-decision-bench-ar-en');
      const datasetDir = path.join(benchDir, 'dataset');
      fs.mkdirSync(datasetDir, { recursive: true });
      const sampleJsonl = path.join(datasetDir, 'cal.jsonl');
      const jsonlBytes = '{"id":"1"}\n';
      fs.writeFileSync(sampleJsonl, jsonlBytes, { mode: 0o644 });
      const expectedSha = crypto.createHash('sha256').update(jsonlBytes).digest('hex');
      const lockPath = path.join(benchDir, 'LOCKFILE.sha256');
      fs.writeFileSync(lockPath, `${expectedSha}  dataset/cal.jsonl\n`, { mode: 0o644 });
      fs.chmodSync(sampleJsonl, 0o644);
      fs.chmodSync(lockPath, 0o644);

      assert.equal(auditSealedDatasetLockfile(root, { strictSealedMode: true }).ok, false);
      assert.equal(auditSealedDatasetLockfile(root, { strictSealedMode: true, allowGitCheckoutMode: true }).ok, true);
      assert.equal(runCliVerification(root, { strictSealedMode: false }).ok, true);

      fs.writeFileSync(sampleJsonl, '{"id":"tampered"}\n', { mode: 0o444 });
      fs.chmodSync(sampleJsonl, 0o444);
      fs.chmodSync(lockPath, 0o444);
      assert.equal(auditSealedDatasetLockfile(root, { strictSealedMode: false, allowGitCheckoutMode: true }).ok, false);
      fs.chmodSync(sampleJsonl, 0o644);
      fs.chmodSync(lockPath, 0o644);
      fs.rmSync(benchDir, { recursive: true, force: true });

      // 2. Secret scanner detects PEM keys (>=24 base64 chars), ghp_, hf_, AKIA while ignoring short truncated sample snippets
      const pemBody = 'A'.repeat(32);
      const fakePem = ['-----BEGIN EC ', 'PRIVATE KEY-----\n', pemBody, '\n-----END EC ', 'PRIVATE KEY-----'].join('');
      const fakeGhp = ['ghp_', 'A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8'].join('');
      const fakeHf = ['hf_', 'AbCdEfGhIjKlMnOpQrStUvWxYz123456'].join('');
      const fakeAws = ['AKIA', '1234567890ABCDEF'].join('');
      for (const secretSample of [fakePem, fakeGhp, fakeHf, fakeAws]) {
        const secRes = auditSecrets(secretSample, 'packages/cli/src/index.ts');
        assert.equal(secRes.ok, false, `Expected secret violation for ${secretSample.slice(0, 12)}`);
      }
      const syntheticDocSample = '-----BEGIN EC PRIVATE KEY-----\nMHQCAQEEI...';
      assert.equal(auditSecrets(syntheticDocSample, 'training/generate_rlcd_corpus.py').ok, true);

      // 3. Binary detection in walk() flags unexpected binary NUL-containing files
      const binRoot = createCleanMockWorkspace();
      try {
        fs.writeFileSync(path.join(binRoot, 'packages', 'core', 'payload.bin'), Buffer.from([0x7f, 0x45, 0x4c, 0x46, 0x00, 0x01]));
        const binRes = runCliVerification(binRoot);
        assert.equal(binRes.ok, false);
        assert.ok(binRes.violations.some((v) => v.includes('[BINARY-FILE]')), binRes.violations.join('; '));
      } finally {
        fs.rmSync(binRoot, { recursive: true, force: true });
      }

      // 4. Tarball manifest SHA-256 + internal secret/machine-path audit
      const tgzPath = path.join(root, '.tarballs', 'j-tech-sa-decision.tgz');
      writeMinimalTarball(tgzPath, {
        'package/package.json': JSON.stringify({ name: '@j-tech-sa/decision', version: '1.0.0', license: 'Apache-2.0' }),
        'package/LICENSE': 'Apache-2.0\n',
        'package/NOTICE': 'J-Decision\n',
        'package/README.md': '# @j-tech-sa/decision\n',
        'package/dist/index.js': 'export const ok = true;\n',
        'package/dist/index.d.ts': 'export declare const ok: true;\n',
      });
      const goodTgzBuf = fs.readFileSync(tgzPath);
      fs.copyFileSync(tgzPath, path.join(root, '.tarballs', 'j-tech-sa-decision-1.0.0.tgz'));
      fs.writeFileSync(
        path.join(root, '.tarballs', 'manifest.json'),
        JSON.stringify({
          packages: [
            {
              name: '@j-tech-sa/decision',
              stableFilename: 'j-tech-sa-decision.tgz',
              versionedFilename: 'j-tech-sa-decision-1.0.0.tgz',
              sizeBytes: goodTgzBuf.byteLength,
              sha256: crypto.createHash('sha256').update(goodTgzBuf).digest('hex'),
            },
          ],
        }),
        'utf8',
      );
      const validTar = auditTarballs(root);
      assert.equal(validTar.ok, true, validTar.violations.join('; '));

      // Overwrite tarball with leaked secret + wrong hash without updating manifest
      writeMinimalTarball(tgzPath, {
        'package/package.json': JSON.stringify({ name: '@j-tech-sa/decision', version: '1.0.0', license: 'Apache-2.0' }),
        'package/LICENSE': 'Apache-2.0\n',
        'package/NOTICE': 'J-Decision\n',
        'package/dist/index.js': `export const token = "${fakeGhp}";\n`,
        'package/dist/index.d.ts': 'export declare const token: string;\n',
      });
      const badTar = auditTarballs(root);
      assert.equal(badTar.ok, false);
      assert.ok(badTar.violations.some((v) => v.includes('[TARBALL-SHA256]')));
      assert.ok(badTar.violations.some((v) => v.includes('[SECRET-LEAK]')));

      // 5. Python optional-dependencies, build-system, & [project].license checks
      const pyDir = path.join(root, 'sdks', 'python');
      fs.mkdirSync(pyDir, { recursive: true });
      fs.writeFileSync(
        path.join(pyDir, 'pyproject.toml'),
        '[build-system]\nrequires = ["setuptools>=77.0.3"]\n[project]\nlicense = "Apache-2.0"\ndependencies = []\n',
        'utf8',
      );
      assert.equal(auditPythonPyproject(root).ok, true);

      fs.writeFileSync(
        path.join(pyDir, 'pyproject.toml'),
        '[build-system]\nrequires = ["setuptools>=77.0.3"]\n[project]\nlicense = "MIT"\ndependencies = []\n',
        'utf8',
      );
      assert.equal(auditPythonPyproject(root).ok, false);

      fs.writeFileSync(
        path.join(pyDir, 'pyproject.toml'),
        '[build-system]\nrequires = ["setuptools @ https://evil.example/s.whl"]\n[project]\ndependencies = []\n[project.optional-dependencies]\ndev = ["pytest>=8"]\n',
        'utf8',
      );
      const badPyExtras = auditPythonPyproject(root);
      assert.equal(badPyExtras.ok, false);
      assert.ok(badPyExtras.violations.some((v) => v.includes('[ZERO-RUNTIME-DEPS]') && v.includes('optional-dependencies')));
      assert.ok(badPyExtras.violations.some((v) => v.includes('[SUPPLY-CHAIN]') && v.includes('build-system')));

      // 6. Lockfile overrides, file:../, npm:, and escaping link: checks
      const evilLock = `lockfileVersion: '9.0'
overrides:
  helper: npm:evil-pkg@1.0.0
importers:
  packages/cli:
    dependencies:
      '@j-tech-sa/decision':
        specifier: file:../outside
        version: link:../../../outside
      aliaspkg:
        specifier: npm:chalk@^5.0.0
        version: npm:chalk@5.3.0
packages:
  foo@1.0.0:
    resolution: {integrity: sha512-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA}
snapshots:
  foo@1.0.0:
    dependencies:
      bad: link:../../escape
`;
      const evilLockRes = auditPnpmLockfile(evilLock, { rootDir: root });
      assert.equal(evilLockRes.ok, false);
      assert.ok(evilLockRes.violations.some((v) => v.includes('override')));
      assert.ok(evilLockRes.violations.some((v) => v.includes('file:../outside')));
      assert.ok(evilLockRes.violations.some((v) => v.includes('link:../../../outside')));
      assert.ok(evilLockRes.violations.some((v) => v.includes('npm:chalk')));
      assert.ok(evilLockRes.violations.some((v) => v.includes('link:../../escape')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('Wave 5A-1/5A-6: enforces CC-BY-NC ban, SPDX WITH exception allowlist, expanded SECRET_SCAN_PATTERNS, and --public-cutover org email / zero-wave checks', () => {
    assert.equal(evaluateLicenseExpression('Apache-2.0 WITH LLVM-exception').ok, true);
    assert.equal(evaluateLicenseExpression('MIT with LLVM-exception').ok, true);
    assert.equal(evaluateLicenseExpression('Apache-2.0 WITH Custom-Copyleft-exception').ok, false);
    assert.equal(evaluateLicenseExpression('Apache-2.0 WITH evil-exception').ok, false);
    assert.equal(evaluateLicenseExpression('CC-BY-NC-4.0').ok, false);
    assert.equal(evaluateLicenseExpression('CC-BY-NC-SA-4.0').ok, false);

    const syntheticSecrets = [
      ['sk', '-', 'live-', 'A1b2C3d4E5f6G7h8I9j0'].join(''),
      ['AIza', 'SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q'].join(''),
      ['gho', '_', 'A1b2C3d4E5f6G7h8I9j0K1l2'].join(''),
      ['ghu', '_', 'A1b2C3d4E5f6G7h8I9j0K1l2'].join(''),
      ['ghs', '_', 'A1b2C3d4E5f6G7h8I9j0K1l2'].join(''),
      ['ghr', '_', 'A1b2C3d4E5f6G7h8I9j0K1l2'].join(''),
      ['xox', 'b-', '1234567890-abcdef1234'].join(''),
      ['post', 'gres://adminuser:supersecret99@db.local:5432/prod'].join(''),
    ];
    for (const secret of syntheticSecrets) {
      const res = auditSecrets(secret, 'packages/core/src/index.ts');
      assert.equal(res.ok, false, `Expected secret violation for prefix ${secret.slice(0, 6)}`);
    }

    const root = createCleanMockWorkspace();
    try {
      execFileSync('git', ['-C', root, 'init'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.email', 'personal@example.com'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.name', 'Dev'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'add', '.'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'commit', '-m', 'Wave 5A security hardening'], { stdio: 'pipe' });

      // Dev verify:gates ignores org email & wave subject
      assert.equal(runCliVerification(root, { publicCutover: false }).ok, true);

      // Public cutover flags non-@j-tech.sa email and internal Wave commit subject
      const cutoverRes = runCliVerification(root, { publicCutover: true });
      assert.equal(cutoverRes.ok, false);
      assert.ok(cutoverRes.violations.some((v) => v.includes('non-@j-tech.sa')));
      assert.ok(cutoverRes.violations.some((v) => v.includes('internal Wave label')));
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('allows GitHub PR squash-merge identities under --public-cutover while scoping git log to HEAD', () => {
    const root = createCleanMockWorkspace();
    try {
      execFileSync('git', ['-C', root, 'init'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.name', 'J-Tech Maintainer'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'config', 'user.email', 'maintainer@jevent.sa'], { stdio: 'pipe' });
      execFileSync('git', ['-C', root, 'add', '.'], { stdio: 'pipe' });
      execFileSync(
        'git',
        ['-C', root, 'commit', '-m', 'chore(release): align npm scope'],
        {
          stdio: 'pipe',
          env: {
            ...process.env,
            GIT_AUTHOR_EMAIL: 'maintainer@jevent.sa',
            GIT_COMMITTER_EMAIL: 'noreply@github.com',
          },
        }
      );

      // Create an unmerged side branch with a disallowed personal email; HEAD cutover must ignore it.
      execFileSync('git', ['-C', root, 'checkout', '-b', 'side-personal'], { stdio: 'pipe' });
      fs.writeFileSync(path.join(root, 'SIDE_NOTE.txt'), 'side branch\n', 'utf8');
      execFileSync('git', ['-C', root, 'add', 'SIDE_NOTE.txt'], { stdio: 'pipe' });
      execFileSync(
        'git',
        ['-C', root, 'commit', '-m', 'temp side commit'],
        {
          stdio: 'pipe',
          env: {
            ...process.env,
            GIT_AUTHOR_EMAIL: 'personal@example.com',
            GIT_COMMITTER_EMAIL: 'personal@example.com',
          },
        }
      );
      execFileSync('git', ['-C', root, 'checkout', '-'], { stdio: 'pipe' });
      // Also allow Dependabot PR commits when present on HEAD
      fs.writeFileSync(path.join(root, 'DEP_NOTE.txt'), 'dep bump\n', 'utf8');
      execFileSync('git', ['-C', root, 'add', 'DEP_NOTE.txt'], { stdio: 'pipe' });
      execFileSync(
        'git',
        ['-C', root, 'commit', '-m', 'build(deps): bump dependency'],
        {
          stdio: 'pipe',
          env: {
            ...process.env,
            GIT_AUTHOR_EMAIL: '49699333+dependabot[bot]@users.noreply.github.com',
            GIT_COMMITTER_EMAIL: 'noreply@github.com',
          },
        }
      );

      const res = runCliVerification(root, { publicCutover: true });
      assert.equal(res.ok, true, `Expected public cutover pass, got: ${res.violations.join('; ')}`);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it('ALLOWED_BRAND_PNG_ASSETS accepts valid <=128 KiB brand PNGs and fails closed on bad magic, oversize, or unlisted PNGs', () => {
    const validPng = Buffer.concat([PNG_MAGIC, Buffer.from([0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52])]);
    assert.equal(ALLOWED_BRAND_PNG_ASSETS.size, 4);
    assert.equal(MAX_BRAND_PNG_BYTES, 128 * 1024);

    // Positive: all 4 allowlisted PNGs pass both unit check and full CLI walk
    const rootPass = createCleanMockWorkspace();
    try {
      fs.mkdirSync(path.join(rootPass, 'brand', 'assets'), { recursive: true });
      for (const rel of ALLOWED_BRAND_PNG_ASSETS) {
        const dest = path.join(rootPass, rel);
        fs.writeFileSync(dest, validPng);
        const res = auditBrandPngAsset(dest, rel);
        assert.equal(res.ok, true, `${rel} should pass: ${res.violations.join('; ')}`);
      }
      const walkRes = runCliVerification(rootPass);
      assert.equal(walkRes.ok, true, `unexpected violations: ${walkRes.violations.join('; ')}`);
    } finally {
      fs.rmSync(rootPass, { recursive: true, force: true });
    }

    // Negative 1: fake text/magic in an allowlisted PNG path
    const rootFakeMagic = createCleanMockWorkspace();
    try {
      const target = path.join(rootFakeMagic, 'brand', 'assets', 'logo-cyan.png');
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, 'not-a-real-png-header');
      const res = runCliVerification(rootFakeMagic);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[BINARY-FILE]') && v.includes('PNG_MAGIC')));
    } finally {
      fs.rmSync(rootFakeMagic, { recursive: true, force: true });
    }

    // Negative 2: oversize (>128 KiB) allowlisted PNG
    const rootOversize = createCleanMockWorkspace();
    try {
      const target = path.join(rootOversize, 'brand', 'assets', 'logo-black.png');
      fs.mkdirSync(path.dirname(target), { recursive: true });
      fs.writeFileSync(target, Buffer.concat([PNG_MAGIC, Buffer.alloc(MAX_BRAND_PNG_BYTES, 0x11)]));
      const res = runCliVerification(rootOversize);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[BINARY-FILE]') && v.includes('outside allowed')));
    } finally {
      fs.rmSync(rootOversize, { recursive: true, force: true });
    }

    // Negative 3: unlisted PNG outside brand/assets allowlist
    const rootUnlisted = createCleanMockWorkspace();
    try {
      for (const unlisted of ['docs/diagram.png', 'brand/assets/extra.png']) {
        const target = path.join(rootUnlisted, unlisted);
        fs.mkdirSync(path.dirname(target), { recursive: true });
        fs.writeFileSync(target, validPng);
      }
      const res = runCliVerification(rootUnlisted);
      assert.equal(res.ok, false);
      assert.ok(res.violations.some((v) => v.includes('[BINARY-FILE]') && v.includes('docs/diagram.png')));
      assert.ok(res.violations.some((v) => v.includes('[BINARY-FILE]') && v.includes('brand/assets/extra.png')));
    } finally {
      fs.rmSync(rootUnlisted, { recursive: true, force: true });
    }
  });

  it('does not split non-delimiter AND/OR substrings inside proprietary SPDX identifiers', () => {
    for (const badExpr of ['STANDARD', 'BORLAND', 'BORLAND-PROPRIETARY', 'MITANDMIT', 'MIT AND STANDARD', 'MIT AND BORLAND']) {
      const res = evaluateLicenseExpression(badExpr);
      assert.equal(res.ok, false, `Expected ${badExpr} to be rejected`);
    }
    const ok = evaluateLicenseExpression('Apache-2.0 AND MIT');
    assert.equal(ok.ok, true);
  });

  it('Wave 6 anti-rot gates: validates CLI flags, Compose commands, Markdown links/anchors, JSON fences, and HF manifest hygiene', () => {
    // 1. CLI flags & Compose positive vs negative
    const cliRoot = createCleanMockWorkspace();
    try {
      fs.writeFileSync(
        path.join(cliRoot, 'README.md'),
        '# Guide\n\n```bash\nj-decision serve --listen-socket /run/j-decision/s.sock --allow-lan --prior-debiasing\nj-decision --version\n```\n',
        'utf8',
      );
      fs.writeFileSync(
        path.join(cliRoot, 'docker-compose.byo.yml'),
        'services:\n  j-decision:\n    command:\n      - serve\n      - --backend\n      - vllm\n      - --listen-api-key-env\n      - J_DECISION_LISTEN_API_KEY\n',
        'utf8',
      );
      assert.equal(auditCliFlagsAndCompose(cliRoot).ok, true);

      fs.writeFileSync(
        path.join(cliRoot, 'README.md'),
        '# Guide\n\n```bash\nj-decision serve --bogus-flag true\n```\nAlso use --listen-allow-lan and /v1/decisions/score.\n',
        'utf8',
      );
      fs.writeFileSync(
        path.join(cliRoot, 'docker-compose.byo.yml'),
        'services:\n  j-decision:\n    command:\n      - serve\n      - --unknown-compose-flag\n',
        'utf8',
      );
      const cliBad = auditCliFlagsAndCompose(cliRoot);
      assert.equal(cliBad.ok, false);
      assert.ok(cliBad.violations.some((v) => v.includes('--bogus-flag')));
      assert.ok(cliBad.violations.some((v) => v.includes('--listen-allow-lan')));
      assert.ok(cliBad.violations.some((v) => v.includes('/v1/decisions/score')));
      assert.ok(cliBad.violations.some((v) => v.includes('--unknown-compose-flag')));
    } finally {
      fs.rmSync(cliRoot, { recursive: true, force: true });
    }

    // 2. Markdown & HTML link/asset/anchor validator + strict ```json fence validator
    const docRoot = createCleanMockWorkspace();
    try {
      const validPng = Buffer.concat([
        PNG_MAGIC,
        Buffer.from([0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52, 0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0, 0x90, 0x77, 0x53, 0xde]),
      ]);
      fs.mkdirSync(path.join(docRoot, 'brand', 'assets'), { recursive: true });
      fs.mkdirSync(path.join(docRoot, 'docs'), { recursive: true });
      fs.writeFileSync(path.join(docRoot, 'brand', 'assets', 'logo-cyan.png'), validPng);
      fs.writeFileSync(path.join(docRoot, 'docs', 'GUIDE.md'), '## Target Section\n\n```jsonl\n{"a":1}\n{"a":2}\n```\n', 'utf8');
      fs.writeFileSync(
        path.join(docRoot, 'README.md'),
        '# Home\n\n<picture><source srcset="brand/assets/logo-cyan.png"><img src="brand/assets/logo-cyan.png"></picture>\n\nSee [Guide](docs/GUIDE.md#target-section).\n\n```json\n{"ok": true}\n```\n',
        'utf8',
      );
      assert.equal(auditMarkdownLinksAndAssets(docRoot).ok, true);
      assert.equal(auditJsonCodeFences(docRoot).ok, true);

      fs.writeFileSync(
        path.join(docRoot, 'docs', 'CARD.md'),
        '<img src="brand/assets/logo-cyan.png">\n[Broken](GUIDE.md#does-not-exist)\n\n```json\n{"line":1}\n{"line":2}\n```\n',
        'utf8',
      );
      const linkBad = auditMarkdownLinksAndAssets(docRoot);
      assert.equal(linkBad.ok, false);
      assert.ok(linkBad.violations.some((v) => v.includes('brand/assets/logo-cyan.png')));
      assert.ok(linkBad.violations.some((v) => v.includes('#does-not-exist')));
      const jsonBad = auditJsonCodeFences(docRoot);
      assert.equal(jsonBad.ok, false);
      assert.ok(jsonBad.violations.some((v) => v.includes('Invalid ```json fence')));
    } finally {
      fs.rmSync(docRoot, { recursive: true, force: true });
    }

    // 3. HF Release Manifest & Root F16 Alias Guard
    const hfRoot = createCleanMockWorkspace();
    try {
      const artDir = path.join(hfRoot, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final', 'artifacts-v1');
      fs.mkdirSync(path.join(artDir, 'q4_0'), { recursive: true });
      fs.mkdirSync(path.join(hfRoot, 'docs'), { recursive: true });
      const q4Cal = Buffer.from('{"schemaVersion":1}\n', 'utf8');
      const q4CalSha = crypto.createHash('sha256').update(q4Cal).digest('hex');
      fs.writeFileSync(path.join(artDir, 'q4_0', 'calibrator.json'), q4Cal);
      const cardText = '<img src="../brand/assets/logo-cyan.png">\n# Card\n';
      const cardBuf = Buffer.from(cardText, 'utf8');
      const hfCardBuf = Buffer.from(cardText.replaceAll('../brand/assets/', 'brand/assets/'), 'utf8');
      fs.writeFileSync(path.join(hfRoot, 'docs', 'HF-MODEL-CARD.md'), cardBuf);
      const goodManifest = {
        releaseVersion: '1.0.0',
        modelCard: {
          path: 'docs/HF-MODEL-CARD.md',
          bytes: cardBuf.byteLength,
          sha256: crypto.createHash('sha256').update(cardBuf).digest('hex'),
          hfBytes: hfCardBuf.byteLength,
          hfSha256: crypto.createHash('sha256').update(hfCardBuf).digest('hex'),
        },
        artifacts: [
          {
            filename: 'artifacts-v1/q4_0/calibrator.json',
            bytes: q4Cal.byteLength,
            sha256: q4CalSha,
          },
        ],
      };
      const manifestText = JSON.stringify(goodManifest, null, 2) + '\n';
      fs.writeFileSync(path.join(hfRoot, 'docs', 'HF-RELEASE-MANIFEST.json'), manifestText, 'utf8');
      const manifestSha = crypto.createHash('sha256').update(manifestText, 'utf8').digest('hex');
      fs.writeFileSync(path.join(hfRoot, 'docs', 'HF-RELEASE-MANIFEST.json.sha256'), `${manifestSha}  HF-RELEASE-MANIFEST.json\n`, 'utf8');
      assert.equal(auditHfReleaseManifest(hfRoot).ok, true);

      // Bundle mirror checks: matching bundle passes; stale README or unlisted file fails closed
      const bundleDir = path.join(hfRoot, '.j-decision', 'hf-release-bundle');
      fs.mkdirSync(path.join(bundleDir, 'artifacts-v1', 'q4_0'), { recursive: true });
      fs.writeFileSync(path.join(bundleDir, 'README.md'), hfCardBuf);
      fs.writeFileSync(path.join(bundleDir, 'HF-RELEASE-MANIFEST.json'), manifestText, 'utf8');
      fs.writeFileSync(path.join(bundleDir, 'HF-RELEASE-MANIFEST.json.sha256'), `${manifestSha}  HF-RELEASE-MANIFEST.json\n`, 'utf8');
      fs.writeFileSync(path.join(bundleDir, 'artifacts-v1', 'q4_0', 'calibrator.json'), q4Cal);
      assert.equal(auditHfReleaseManifest(hfRoot).ok, true);

      fs.writeFileSync(path.join(bundleDir, 'README.md'), '# Drifted\n', 'utf8');
      fs.writeFileSync(path.join(bundleDir, 'stray-unlisted.txt'), 'oops\n', 'utf8');
      const driftedBundle = auditHfReleaseManifest(hfRoot);
      assert.equal(driftedBundle.ok, false);
      assert.ok(driftedBundle.violations.some((v) => v.includes('[HF-BUNDLE-README-PARITY]')));
      assert.ok(driftedBundle.violations.some((v) => v.includes('[HF-BUNDLE-UNLISTED]')));
      fs.rmSync(bundleDir, { recursive: true, force: true });

      // Missing/stale modelCard.hfSha256 is caught by [HF-MANIFEST-MODELCARD-HF-DIGEST]
      const staleHfCardManifest = {
        ...goodManifest,
        modelCard: { ...goodManifest.modelCard, hfSha256: '0'.repeat(64) },
      };
      fs.writeFileSync(path.join(hfRoot, 'docs', 'HF-RELEASE-MANIFEST.json'), JSON.stringify(staleHfCardManifest, null, 2) + '\n', 'utf8');
      const staleHfCardRes = auditHfReleaseManifest(hfRoot);
      assert.equal(staleHfCardRes.ok, false);
      assert.ok(staleHfCardRes.violations.some((v) => v.includes('[HF-MANIFEST-MODELCARD-HF-DIGEST]')));

      // Inject root alias + internal artifacts-opt-a entry + tamper sidecar
      fs.writeFileSync(path.join(artDir, 'calibrator.json'), '{}\n', 'utf8');
      const badManifest = {
        ...goodManifest,
        artifacts: [
          ...goodManifest.artifacts,
          { filename: 'artifacts-v1/calibrator.json', bytes: 3, sha256: 'a'.repeat(64) },
          { filename: 'artifacts-opt-a/calibrator.json', bytes: 3, sha256: 'b'.repeat(64) },
        ],
      };
      fs.writeFileSync(path.join(hfRoot, 'docs', 'HF-RELEASE-MANIFEST.json'), JSON.stringify(badManifest, null, 2) + '\n', 'utf8');
      const badHf = auditHfReleaseManifest(hfRoot);
      assert.equal(badHf.ok, false);
      assert.ok(badHf.violations.some((v) => v.includes('[HF-MANIFEST-FOOTGUN]')));
      assert.ok(badHf.violations.some((v) => v.includes('[HF-MANIFEST-SHA]')));
      assert.ok(badHf.violations.some((v) => v.includes('[HF-MANIFEST-ROOT-ALIAS]')));
      assert.ok(badHf.violations.some((v) => v.includes('[HF-MANIFEST-INTERNAL]')));
    } finally {
      fs.rmSync(hfRoot, { recursive: true, force: true });
    }
  });

  it('Wave 6.7: enforces Bonferroni LTT conformal grid, CLI subcommand & prose flag lint, doc signing/benchmark anti-rot, workflow SHA pins, and --allow-git-checkout-mode hint', async () => {
    const tmpRoot = createCleanMockWorkspace();
    try {
      // 1. Conformal Bonferroni grid check (valid 0.6 & null pass; legacy continuous 0.4673 fails)
      const { fitSplitConformalQuantiles } = await import('../../packages/core/src/conformal.ts');
      const fit = fitSplitConformalQuantiles(
        Array.from({ length: 60 }, (_, i) => ({
          probabilities: [0.95, 0.05],
          labelIndex: 0,
          language: i % 2 === 0 ? 'en' : 'ar',
        })),
        { alpha: 0.1, method: 'lac' },
      );
      const artDir = path.join(tmpRoot, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final', 'artifacts-v1', 'f16');
      fs.mkdirSync(artDir, { recursive: true });
      const confPath = path.join(artDir, 'conformal.json');
      fs.writeFileSync(
        confPath,
        JSON.stringify({
          ...fit,
          singletonConfidenceThreshold: Number.isFinite(fit.singletonConfidenceThreshold) ? fit.singletonConfidenceThreshold : null,
        }) + '\n',
        'utf8',
      );
      assert.equal(auditConformalBonferroniGrid(tmpRoot).ok, true);

      fs.writeFileSync(
        confPath,
        JSON.stringify({ ...fit, singletonConfidenceThreshold: 0.4672836780634197 }) + '\n',
        'utf8',
      );
      const badGrid = auditConformalBonferroniGrid(tmpRoot);
      assert.equal(badGrid.ok, false);
      assert.ok(badGrid.violations.some((v) => v.includes('[CONFORMAL-BONFERRONI-GRID]')));

      // 2. CLI unknown subcommand & prose subcommand flag mismatch
      fs.mkdirSync(path.join(tmpRoot, 'docs'), { recursive: true });
      fs.writeFileSync(
        path.join(tmpRoot, 'docs', 'BAD_CLI.md'),
        [
          'Run `calibrate` with `--ood-embedder-url http://127.0.0.1:8081` for local OOD.',
          '',
          '```bash',
          'j-decision bogus --json',
          '```',
        ].join('\n'),
        'utf8',
      );
      const badCli = auditCliFlagsAndCompose(tmpRoot);
      assert.equal(badCli.ok, false);
      assert.ok(badCli.violations.some((v) => v.includes('Unknown CLI subcommand "j-decision bogus"')));
      assert.ok(badCli.violations.some((v) => v.includes('Prose flag "--ood-embedder-url" paired with "calibrate"')));

      // 3. Doc signing claims + benchmark doc rot
      fs.writeFileSync(path.join(tmpRoot, 'docs', 'ARCH.md'), 'Emits a Signed TurnDecisionReceipt.\n', 'utf8');
      const badSign = auditDocSigningClaims(tmpRoot);
      assert.equal(badSign.ok, false);
      assert.ok(badSign.violations.some((v) => v.includes('[DOC-SIGNING-CLAIM]')));

      fs.writeFileSync(
        path.join(tmpRoot, 'docs', 'BENCHMARKS.md'),
        'Receipt from 2025-11-25 in .j-decision/hf-release-bundle/dataset-preview/file.jsonl\n',
        'utf8',
      );
      const badBench = auditBenchmarkDocRot(tmpRoot);
      assert.equal(badBench.ok, false);
      assert.ok(badBench.violations.some((v) => v.includes('2025-')));
      assert.ok(badBench.violations.some((v) => v.includes('.j-decision/hf-release-bundle/')));

      // 4. GitHub Workflow security checks
      const wfDir = path.join(tmpRoot, '.github', 'workflows');
      fs.mkdirSync(wfDir, { recursive: true });
      fs.writeFileSync(
        path.join(wfDir, 'ci.yml'),
        [
          'jobs:',
          '  test:',
          '    steps:',
          '      - name: Checkout',
          '        uses: actions/checkout@v4',
        ].join('\n'),
        'utf8',
      );
      const badWf = auditWorkflowSecurity(tmpRoot);
      assert.equal(badWf.ok, false);
      assert.ok(badWf.violations.some((v) => v.includes('must be pinned to a full 40-char')));
      assert.ok(badWf.violations.some((v) => v.includes('persist-credentials: false')));

      // 5. Strict sealed 0444 error message includes --allow-git-checkout-mode hint
      const benchDir = path.join(tmpRoot, 'benchmarks', 'j-decision-bench-ar-en');
      fs.mkdirSync(path.join(benchDir, 'dataset'), { recursive: true });
      const dataBuf = Buffer.from('{"id":1}\n', 'utf8');
      const dataSha = crypto.createHash('sha256').update(dataBuf).digest('hex');
      fs.writeFileSync(path.join(benchDir, 'dataset', 'cal.jsonl'), dataBuf, { mode: 0o644 });
      fs.writeFileSync(path.join(benchDir, 'LOCKFILE.sha256'), `${dataSha}  dataset/cal.jsonl\n`, { mode: 0o644 });
      const lockViolations = [];
      auditSealedDatasetLockfile(tmpRoot, lockViolations, { strictSealedMode: true, allowGitCheckoutMode: false });
      assert.ok(lockViolations.some((v) => v.includes('--allow-git-checkout-mode')));
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('Wave 7D: auditRetiredProofB blocks resurrected Proof B files/docs and build-airgap compiles cleanly with zero node_modules', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-w7d-gate-'));
    try {
      // 1. Clean repo passes auditRetiredProofB
      fs.writeFileSync(path.join(tmpRoot, 'README.md'), '# J-Decision\nSovereign Proof A and Proof C.\n', 'utf8');
      fs.mkdirSync(path.join(tmpRoot, 'docs'), { recursive: true });
      fs.writeFileSync(path.join(tmpRoot, 'docs', 'BENCHMARKS.md'), '# Benchmarks\nProof C sovereign.\n', 'utf8');
      fs.mkdirSync(path.join(tmpRoot, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final'), { recursive: true });
      assert.equal(auditRetiredProofB(tmpRoot).ok, true);

      // 2. Resurrected run-proof-b.ts, active proof-b result file, and doc mention ALL fail closed
      fs.mkdirSync(path.join(tmpRoot, 'benchmarks', 'market-eval', 'copilot-ab'), { recursive: true });
      fs.writeFileSync(
        path.join(tmpRoot, 'benchmarks', 'market-eval', 'copilot-ab', 'run-proof-b.ts'),
        'export {};\n',
        'utf8',
      );
      fs.writeFileSync(
        path.join(tmpRoot, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final', 'proof-b-copilot-ab.json'),
        '{}\n',
        'utf8',
      );
      fs.writeFileSync(path.join(tmpRoot, 'README.md'), '# J-Decision\nProof B hybrid offload.\n', 'utf8');
      const failed = auditRetiredProofB(tmpRoot);
      assert.equal(failed.ok, false);
      assert.ok(failed.violations.some((v) => v.includes('run-proof-b.ts')));
      assert.ok(failed.violations.some((v) => v.includes('proof-b-copilot-ab.json')));
      assert.ok(failed.violations.some((v) => v.includes('README.md:2')));

      // 3. Zero-network air-gap workspace builder compiles all 4 packages cleanly with 0 .map files
      const repoRoot = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', '..');
      const airgapRoot = path.join(tmpRoot, 'airgap');
      for (const pkg of ['core', 'llama-cpp', 'taac', 'cli']) {
        fs.cpSync(path.join(repoRoot, 'packages', pkg, 'src'), path.join(airgapRoot, 'packages', pkg, 'src'), {
          recursive: true,
        });
        fs.copyFileSync(
          path.join(repoRoot, 'packages', pkg, 'package.json'),
          path.join(airgapRoot, 'packages', pkg, 'package.json'),
        );
      }
      const summary = buildAirgapWorkspace(airgapRoot);
      assert.equal(summary.packages, 4);
      assert.ok(summary.compiledFiles >= 35);
      const nmDir = path.join(airgapRoot, 'node_modules', '@j-tech-sa');
      fs.mkdirSync(nmDir, { recursive: true });
      fs.symlinkSync(path.join(airgapRoot, 'packages', 'core'), path.join(nmDir, 'decision'));
      fs.symlinkSync(path.join(airgapRoot, 'packages', 'llama-cpp'), path.join(nmDir, 'decision-llama'));
      fs.symlinkSync(path.join(airgapRoot, 'packages', 'taac'), path.join(nmDir, 'decision-taac'));
      fs.symlinkSync(path.join(airgapRoot, 'packages', 'cli'), path.join(nmDir, 'decision-cli'));
      const ver = execFileSync(
        process.execPath,
        [path.join(airgapRoot, 'packages', 'cli', 'dist', 'bin.js'), '--version'],
        { encoding: 'utf8' },
      ).trim();
      assert.equal(ver, '1.1.0');
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('Wave 8E: auditDocSigningClaims permits keyed Ed25519/HMAC while banning unkeyed SHA-256 signed claims, workflow blocks --prefer-offline, and CLI schema registers audit-verify/validate-cal', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-w8e-gate-'));
    try {
      fs.mkdirSync(path.join(tmpRoot, 'docs'), { recursive: true });

      // 1. Keyed Ed25519 / HMAC-SHA256 signing wording MUST be permitted
      fs.writeFileSync(
        path.join(tmpRoot, 'docs', 'KEYED.md'),
        [
          '# Keyed Signatures',
          'ArtifactHotReloader verifies an Ed25519-signed manifest.json bundle.',
          'SIEM envelopes use HMAC-SHA256 signed chainId records (HMAC-SHA-256 signed checkpoint).',
          'Container images are signed with cosign keyless signing.',
          'Ed25519 previous signed bundle stays active on tamper.',
        ].join('\n') + '\n',
        'utf8',
      );
      const keyedOk = auditDocSigningClaims(tmpRoot);
      assert.equal(keyedOk.ok, true, `Unexpected violations: ${keyedOk.violations.join('; ')}`);

      // 2. Unkeyed SHA-256 "signed" wording MUST still fail closed
      fs.writeFileSync(
        path.join(tmpRoot, 'docs', 'BAD-UNKEYED.md'),
        [
          'Returns a SHA-256-signed verdict.',
          'Output is signed with SHA-256 for integrity.',
          'Reverts to previous signed bundle.',
        ].join('\n') + '\n',
        'utf8',
      );
      const unkeyedFail = auditDocSigningClaims(tmpRoot);
      assert.equal(unkeyedFail.ok, false);
      assert.equal(unkeyedFail.violations.length, 3);

      // 3. auditWorkflowSecurity rejects --prefer-offline silent fallback
      const wfDir = path.join(tmpRoot, '.github', 'workflows');
      fs.mkdirSync(wfDir, { recursive: true });
      fs.writeFileSync(
        path.join(wfDir, 'ci.yml'),
        [
          'jobs:',
          '  test:',
          '    steps:',
          '      - uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262',
          '        with:',
          '          persist-credentials: false',
          '      - run: pnpm install --prefer-offline --ignore-scripts',
        ].join('\n'),
        'utf8',
      );
      const badWf = auditWorkflowSecurity(tmpRoot);
      assert.equal(badWf.ok, false);
      assert.ok(badWf.violations.some((v) => v.includes('--prefer-offline')));

      // 4. auditCliFlagsAndCompose recognizes audit-verify and validate-cal subcommands & flags
      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        [
          '```bash',
          'j-decision audit-verify --log ./audit.jsonl --hmac-keys-env AUDIT_KEYS --verify-pii-clean --json',
          'j-decision validate-cal --input ./cal.jsonl --min-samples 20 --strict --json',
          '```',
        ].join('\n'),
        'utf8',
      );
      const cliOk = auditCliFlagsAndCompose(tmpRoot);
      assert.equal(cliOk.ok, true, `Unexpected CLI violations: ${cliOk.violations.join('; ')}`);

      // 5. auditWorkflowSecurity enforces pip --require-hashes (or --no-deps --no-index), apt version pinning, and requirements-build.txt sha256 hashes
      fs.writeFileSync(
        path.join(wfDir, 'ci.yml'),
        [
          'jobs:',
          '  good:',
          '    runs-on: ubuntu-24.04',
          '    steps:',
          '      - name: Install pip install & apt-get install (title ignored)',
          '        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262',
          '        with:',
          '          persist-credentials: false',
          '      - run: |',
          '          # comment mentioning pip install foo and apt-get install bar',
          '          python3 -m pip install --require-hashes -r .github/requirements-build.txt',
          '          "$TMP_DIR/venv/bin/python" -m pip install --no-deps --no-index "$WHL_PATH"',
          '          sudo apt-get update',
          '          sudo apt-get install -y --no-install-recommends \\',
          "            'cmake=3.28.*' \\",
          "            'ninja-build=1.11.*' > /dev/null",
          "          RUN apt-get update && apt-get install -y --no-install-recommends 'libgomp1=14*' 'ca-certificates=202*' && rm -rf /var/lib/apt/lists/*",
          '          echo "pip install unpinned-doc-example and apt-get install foo"',
        ].join('\n'),
        'utf8',
      );
      fs.writeFileSync(
        path.join(tmpRoot, '.github', 'requirements-build.txt'),
        [
          '# verified hash pin',
          'setuptools==78.1.1 \\',
          '    --hash=sha256:c3a9c4211ff4c309edb8b8c4f1cbfa7ae324c4ba9f91ff254e3d305b9fd54561',
        ].join('\n') + '\n',
        'utf8',
      );
      const goodWf = auditWorkflowSecurity(tmpRoot);
      assert.equal(goodWf.ok, true, `Expected pinned workflow to pass, got: ${goodWf.violations.join('; ')}`);

      fs.writeFileSync(
        path.join(wfDir, 'bad-pins.yml'),
        [
          'jobs:',
          '  bad:',
          '    runs-on: ubuntu-24.04',
          '    steps:',
          '      - run: |',
          '          python3 -m pip install -r .github/requirements-build.txt',
          '          python3 -m pip --no-cache-dir install --no-deps ./pkg.whl',
          '          python3 -m pip --cache-dir /tmp/pip-cache install requests',
          '          sudo apt-get install -y --no-install-recommends \\',
          "            'cmake=3.28.*' \\",
          '            ninja-build \\',
          "            'curl=*'",
          '          sudo apt-get -y install libgomp1',
          '          sudo apt-get -o Dpkg::Options::="--force-confold" install -y gnupg',
          '          RUN apt-get update && apt-get install -y --no-install-recommends libcurl4t64 && rm -rf /var/lib/apt/lists/*',
          '      - run: "sudo apt-get install -y wget && echo done"',
        ].join('\n'),
        'utf8',
      );
      fs.writeFileSync(
        path.join(tmpRoot, '.github', 'requirements-build.txt'),
        [
          'setuptools==78.1.1',
          'setuptools==78.1.1 --hash=sha256:c3a9c4211ff4c309edb8b8c4f1cbfa7ae324c4ba9f91ff254e3d305b9fd54561 evil-unpinned-pkg',
        ].join('\n') + '\n',
        'utf8',
      );
      const unpinnedWf = auditWorkflowSecurity(tmpRoot);
      assert.equal(unpinnedWf.ok, false);
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned pip install') && v.includes('bad-pins.yml:6')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned pip install') && v.includes('bad-pins.yml:7')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned pip install') && v.includes('bad-pins.yml:8')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "ninja-build"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "curl=*"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "libgomp1"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "gnupg"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "libcurl4t64"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('Unpinned apt package "wget"')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('requirements-build.txt:1')));
      assert.ok(unpinnedWf.violations.some((v) => v.includes('requirements-build.txt:2')));
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('Wave E1: validates candidate-artifacts Boundary #4, --pre-squash pending flag, Wave 11B HF manifest checks, active JSON Proof B scan, and serve flag parity', () => {
    const tmpRoot = createCleanMockWorkspace();
    try {
      // 1. Clean 4-package workspace with Wave-labeled git commit + stale HF manifest markers + active Proof B JSON
      for (const reqFile of ['SECURITY.md', 'CHANGELOG.md', 'CONTRIBUTING.md']) {
        fs.writeFileSync(path.join(tmpRoot, reqFile), `# ${reqFile}\nClean.\n`, 'utf8');
      }
      fs.mkdirSync(path.join(tmpRoot, 'docs'), { recursive: true });
      fs.writeFileSync(path.join(tmpRoot, 'docs', 'HF-MODEL-CARD.md'), '# J-Decision-4B\nClean card.\n', 'utf8');
      const cardBuf = fs.readFileSync(path.join(tmpRoot, 'docs', 'HF-MODEL-CARD.md'));
      const cardSha = crypto.createHash('sha256').update(cardBuf).digest('hex');

      const manifestObj = {
        schemaVersion: 2,
        releaseVersion: '1.0.0',
        promotedRunId: 'RUN-041',
        modelCard: {
          path: 'docs/HF-MODEL-CARD.md',
          bytes: cardBuf.byteLength,
          sha256: cardSha,
          hfBytes: cardBuf.byteLength,
          hfSha256: cardSha,
        },
        verifiedBenchmarks: {
          sovereignLiveProofC: { cascade4bToJais3_32bBenignQSafetyFalseAlarms: 22 },
          sealedArEn: { q8_0ArabicComplementCoherenceCaveat: 0.1029 },
        },
        artifacts: [
          {
            id: 'merged_q4_0',
            filename: 'j-decision-4b-q4_0.gguf',
            format: 'gguf',
            bytes: 12,
            sha256: crypto.createHash('sha256').update('expected-gguf').digest('hex'),
          },
        ],
      };
      const manifestRaw = JSON.stringify(manifestObj, null, 2) + '\n';
      const manifestSha = crypto.createHash('sha256').update(manifestRaw, 'utf8').digest('hex');
      fs.writeFileSync(path.join(tmpRoot, 'docs', 'HF-RELEASE-MANIFEST.json'), manifestRaw, 'utf8');
      fs.writeFileSync(
        path.join(tmpRoot, 'docs', 'HF-RELEASE-MANIFEST.json.sha256'),
        `${manifestSha}  HF-RELEASE-MANIFEST.json\n`,
        'utf8',
      );
      fs.mkdirSync(path.join(tmpRoot, '.j-decision', 'models'), { recursive: true });
      fs.writeFileSync(path.join(tmpRoot, '.j-decision', 'models', 'j-decision-4b-q4_0.gguf'), 'stale-gguf-bytes', 'utf8');

      // Git repo with internal "Wave 10" commit subject & org email
      execFileSync('git', ['init', '-q', tmpRoot]);
      execFileSync('git', ['-C', tmpRoot, 'config', 'user.name', 'J-Tech Engineering']);
      execFileSync('git', ['-C', tmpRoot, 'config', 'user.email', 'engineering@j-tech.sa']);
      execFileSync('git', ['-C', tmpRoot, 'add', '.']);
      execFileSync('git', ['-C', tmpRoot, 'commit', '-q', '-m', 'Wave 10 internal checkpoint']);

      // Pre-squash passes Wave subject & defers Wave 11B manifest checks while emitting publicCutoverGitSquashPendingWave11B: true
      const preSquashRes = runCliVerification(tmpRoot, { preSquash: true });
      assert.equal(preSquashRes.ok, true, `Expected preSquash pass, got: ${preSquashRes.violations.join('; ')}`);
      assert.equal(preSquashRes.publicCutoverGitSquashPendingWave11B, true);

      // Strict --public-cutover fails on Wave subject, RUN-041, 22-FA, 0.1029, and local GGUF mismatch
      const strictRes = runCliVerification(tmpRoot, { publicCutover: true, strictSealedMode: true });
      assert.equal(strictRes.ok, false);
      assert.ok(strictRes.violations.some((v) => v.includes('internal Wave label')));
      assert.ok(strictRes.violations.some((v) => v.includes('RUN-041')));
      assert.ok(strictRes.violations.some((v) => v.includes('22-FA')));
      assert.ok(strictRes.violations.some((v) => v.includes('0.1029')));
      assert.ok(strictRes.violations.some((v) => v.includes('HF-MANIFEST-GGUF-PARITY')));

      // Candidate artifacts staging validation (Boundary #4 Two-Surface)
      assert.equal(auditCandidateArtifacts(tmpRoot).ok, true);
      const q4CandDir = path.join(tmpRoot, 'benchmarks', 'market-eval', 'results', 'wave10', 'candidate-artifacts', 'q4_0');
      fs.mkdirSync(q4CandDir, { recursive: true });
      const confObj = fitSplitConformalQuantiles(
        Array.from({ length: 120 }, (_, i) => ({
          probabilities: i % 10 === 0 ? [0.62, 0.38] : [0.95, 0.05],
          labelIndex: 0,
          language: i % 2 === 0 ? ('en' as const) : ('ar' as const),
        })),
        { alpha: 0.10, method: 'lac' },
      );
      const confRaw = JSON.stringify(confObj, (_k, v) => (v === Infinity ? null : v), 2) + '\n';
      const confSha = crypto.createHash('sha256').update(confRaw, 'utf8').digest('hex');
      fs.writeFileSync(path.join(q4CandDir, 'conformal.json'), confRaw, 'utf8');
      fs.writeFileSync(path.join(q4CandDir, 'conformal.json.sha256'), `${confSha}  conformal.json\n`, 'utf8');
      assert.equal(auditCandidateArtifacts(tmpRoot).ok, true);

      // Tamper candidate artifact SHA -> fails closed
      fs.writeFileSync(path.join(q4CandDir, 'conformal.json.sha256'), `${'0'.repeat(64)}  conformal.json\n`, 'utf8');
      const badCand = auditCandidateArtifacts(tmpRoot);
      assert.equal(badCand.ok, false);
      assert.ok(badCand.violations.some((v) => v.includes('CANDIDATE-ARTIFACTS-SHA')));
      fs.writeFileSync(path.join(q4CandDir, 'conformal.json.sha256'), `${confSha}  conformal.json\n`, 'utf8');

      // Referencing candidate-artifacts/ from HF-RELEASE-MANIFEST.json violates Boundary #4 Two-Surface
      fs.writeFileSync(path.join(tmpRoot, 'docs', 'HF-RELEASE-MANIFEST.json'), `${manifestRaw}/* candidate-artifacts/ */`, 'utf8');
      const boundaryFail = auditCandidateArtifacts(tmpRoot);
      assert.equal(boundaryFail.ok, false);
      assert.ok(boundaryFail.violations.some((v) => v.includes('BOUNDARY-4-TWO-SURFACE')));

      // auditRetiredProofB scans active .json receipt manifests too
      const v1FinalDir = path.join(tmpRoot, 'benchmarks', 'market-eval', 'results', 'v1.0.0-final');
      fs.mkdirSync(v1FinalDir, { recursive: true });
      fs.writeFileSync(
        path.join(v1FinalDir, 'proof-c-sovereign-cascade.json'),
        JSON.stringify({ proofBSecondaryCloudNote: { status: 'retired' } }),
        'utf8',
      );
      const proofBJsonFail = auditRetiredProofB(tmpRoot);
      assert.equal(proofBJsonFail.ok, false);
      assert.ok(proofBJsonFail.violations.some((v) => v.includes('proof-c-sovereign-cascade.json')));

      // DEFAULT_CLI_SUBCOMMAND_FLAGS.serve fallback recognizes new Wave 8+ flags even when packages/cli/src is absent
      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        '```bash\nj-decision serve --backend llama --socket /run/j.sock --ops-listen-port 9090 --tls-client-ca ca.pem --allow-fsgroup-dir --allowed-lan-domains .svc.cluster.local\n```\n',
        'utf8',
      );
      const cliFallbackOk = auditCliFlagsAndCompose(tmpRoot);
      assert.equal(cliFallbackOk.ok, true, `Unexpected serve fallback violations: ${cliFallbackOk.violations.join('; ')}`);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('rejects external badge CDN URLs (img.shields.io / badgen.net) in non-code-fenced markdown with [ZERO-WAN-BADGE]', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-zero-wan-badge-'));
    try {
      fs.mkdirSync(path.join(tmpRoot, 'brand', 'assets'), { recursive: true });
      fs.writeFileSync(path.join(tmpRoot, 'brand', 'assets', 'badge-license.svg'), '<svg></svg>\n', 'utf8');
      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        '<img alt="License" src="brand/assets/badge-license.svg" height="20">\n',
        'utf8',
      );
      const cleanRes = auditMarkdownLinksAndAssets(tmpRoot);
      assert.equal(cleanRes.ok, true, `Expected local SVG badge to pass, got: ${cleanRes.violations.join('; ')}`);

      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        [
          '# J-Decision',
          '<img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-09C4FD.svg">',
          '![Status](https://badgen.net/badge/status/ok)',
        ].join('\n') + '\n',
        'utf8',
      );
      const failRes = auditMarkdownLinksAndAssets(tmpRoot);
      assert.equal(failRes.ok, false);
      const extractBadgeHostname = (violation: string): string | undefined => {
        if (!violation.includes('[ZERO-WAN-BADGE]')) {
          return undefined;
        }
        const firstQuote = violation.indexOf('"');
        const secondQuote = firstQuote >= 0 ? violation.indexOf('"', firstQuote + 1) : -1;
        if (firstQuote < 0 || secondQuote <= firstQuote + 1) {
          return undefined;
        }
        try {
          return new URL(violation.slice(firstQuote + 1, secondQuote)).hostname;
        } catch {
          return undefined;
        }
      };
      const badgeHosts = new Set(
        failRes.violations.map(extractBadgeHostname).filter((h): h is string => h !== undefined),
      );
      assert.equal(badgeHosts.has('img.shields.io'), true);
      assert.equal(badgeHosts.has('badgen.net'), true);
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('computes githubHeadingSlug linearly without regex HTML stripping', () => {
    assert.equal(githubHeadingSlug('Hello <code>World</code> & <span>API</span>'), 'hello-world--api');
    assert.equal(githubHeadingSlug('[Link Text](https://example.invalid) `code`'), 'link-text-code');
    assert.equal(githubHeadingSlug('Unclosed < angle bracket 123'), 'unclosed--angle-bracket-123');
    assert.equal(githubHeadingSlug('Nested <a<b>c> Title'), 'nested-c-title');
    const t0 = performance.now();
    const huge = '<'.repeat(100_000) + 'Heading';
    assert.equal(githubHeadingSlug(huge), 'heading');
    assert.ok(performance.now() - t0 < 500, 'githubHeadingSlug must stay linear on unclosed angle brackets');
  });

  it('preserves Arabic combining marks (\\p{M}) in githubHeadingSlug and validates raw & percent-encoded Arabic anchors', () => {
    assert.equal(githubHeadingSlug('تجربة فورية خلال 10 ثوانٍ'), 'تجربة-فورية-خلال-10-ثوانٍ');
    assert.equal(
      githubHeadingSlug('1. الإثبات السيادي المباشر (`Proof C v2` — `600` طلب / `1,800` قرار محلياً بالكامل)'),
      '1-الإثبات-السيادي-المباشر-proof-c-v2--600-طلب--1800-قرار-محلياً-بالكامل',
    );

    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-ar-toc-'));
    try {
      const encodedAnchor = encodeURIComponent('تجربة-فورية-خلال-10-ثوانٍ');
      fs.writeFileSync(
        path.join(tmpRoot, 'README.ar.md'),
        [
          '# J-Decision',
          '',
          '- [تجربة فورية خلال 10 ثوانٍ](#تجربة-فورية-خلال-10-ثوانٍ)',
          `- [رابط مرمز](#${encodedAnchor})`,
          '- [الإثبات السيادي المباشر](#1-الإثبات-السيادي-المباشر-proof-c-v2--600-طلب--1800-قرار-محلياً-بالكامل)',
          '',
          '## تجربة فورية خلال 10 ثوانٍ',
          '',
          '### 1. الإثبات السيادي المباشر (`Proof C v2` — `600` طلب / `1,800` قرار محلياً بالكامل)',
          '',
        ].join('\n'),
        'utf8',
      );

      const cleanRes = auditMarkdownLinksAndAssets(tmpRoot);
      assert.equal(cleanRes.ok, true, `Expected Arabic TOC anchors to pass, got: ${cleanRes.violations.join('; ')}`);

      fs.writeFileSync(
        path.join(tmpRoot, 'README.ar.md'),
        [
          '- [رابط مكسور](#تجربة-غير-موجودة)',
          '',
          '## تجربة فورية خلال 10 ثوانٍ',
          '',
        ].join('\n'),
        'utf8',
      );

      const failRes = auditMarkdownLinksAndAssets(tmpRoot);
      assert.equal(failRes.ok, false);
      assert.ok(
        failRes.violations.some((v) => v.includes('[DOC-ANCHOR-404]') && v.includes('#تجربة-غير-موجودة')),
        `Expected [DOC-ANCHOR-404] for broken Arabic anchor, got: ${failRes.violations.join('; ')}`,
      );
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });

  it('audits npx --yes / -y @j-tech-sa/decision-cli invocations in auditCliFlagsAndCompose', () => {
    const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-npx-lint-'));
    try {
      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        [
          '```bash',
          'npx --yes @j-tech-sa/decision-cli demo --json',
          'npx -y @j-tech-sa/decision-cli@1.0.0 serve --backend llama --backend-url http://127.0.0.1:18080 --model-id google/gemma-4-E4B-it --cot-mode off',
          '```',
        ].join('\n') + '\n',
        'utf8',
      );
      const cleanRes = auditCliFlagsAndCompose(tmpRoot);
      assert.equal(cleanRes.ok, true, `Expected valid npx --yes invocations to pass, got: ${cleanRes.violations.join('; ')}`);

      fs.writeFileSync(
        path.join(tmpRoot, 'README.md'),
        [
          '```bash',
          'npx --yes @j-tech-sa/decision-cli serve --totally-bogus-flag 123',
          'npx -y @j-tech-sa/decision-cli@1.0.0 bogus-subcmd',
          '```',
        ].join('\n') + '\n',
        'utf8',
      );
      const failRes = auditCliFlagsAndCompose(tmpRoot);
      assert.equal(failRes.ok, false);
      assert.ok(failRes.violations.some((v) => v.includes('[CLI-FLAG-LINT]') && v.includes('--totally-bogus-flag')));
      assert.ok(failRes.violations.some((v) => v.includes('[CLI-FLAG-LINT]') && v.includes('bogus-subcmd')));
    } finally {
      fs.rmSync(tmpRoot, { recursive: true, force: true });
    }
  });
});
