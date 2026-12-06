#!/usr/bin/env node
/**
 * Zero-network air-gap TypeScript builder for J-Decision container images.
 *
 * All four J-Decision packages enforce `erasableSyntaxOnly: true` and
 * `verbatimModuleSyntax: true` with zero third-party runtime dependencies,
 * allowing Node >= 22.18 built-in `module.stripTypeScriptTypes` to emit
 * production ESM JavaScript without WAN access, `corepack`, or `pnpm install`.
 */

import fs from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const WORKSPACE_PACKAGES = ['core', 'llama-cpp', 'taac', 'cli'];

/**
 * Rewrites relative ESM import/export specifiers (`.ts`/`.mts`/`.cts` -> `.js`/`.mjs`/`.cjs`)
 * matching `tsconfig.json`'s `rewriteRelativeImportExtensions: true`.
 */
export function rewriteRelativeTsSpecifiers(jsSource) {
  // Static `from './foo.ts'`, side-effect `import './foo.ts'`, and dynamic `import('./foo.ts')`
  return jsSource
    .replace(
      /(\b(?:from|import)\s+['"])(\.\.?\/[^'"\r\n]+?)\.([mc]?)ts(['"])/g,
      '$1$2.$3js$4',
    )
    .replace(
      /(\bimport\s*\(\s*['"])(\.\.?\/[^'"\r\n]+?)\.([mc]?)ts(['"]\s*\))/g,
      '$1$2.$3js$4',
    );
}

/**
 * Compiles all four J-Decision workspace packages from `packages/<pkg>/src` to `packages/<pkg>/dist`
 * with zero network access and zero source maps.
 */
export function buildAirgapWorkspace(rootDir) {
  let compiledFiles = 0;

  for (const pkg of WORKSPACE_PACKAGES) {
    const pkgDir = path.join(rootDir, 'packages', pkg);
    const srcDir = path.join(pkgDir, 'src');
    const distDir = path.join(pkgDir, 'dist');
    if (!fs.existsSync(srcDir)) {
      throw new Error(`Missing source directory: ${srcDir}`);
    }
    fs.rmSync(distDir, { recursive: true, force: true });
    fs.mkdirSync(distDir, { recursive: true });

    const walk = (rel) => {
      const currentSrc = rel ? path.join(srcDir, rel) : srcDir;
      for (const entry of fs.readdirSync(currentSrc, { withFileTypes: true })) {
        const subRel = rel ? path.join(rel, entry.name) : entry.name;
        if (entry.isDirectory()) {
          fs.mkdirSync(path.join(distDir, subRel), { recursive: true });
          walk(subRel);
          continue;
        }
        if (!entry.isFile() || !entry.name.endsWith('.ts') || entry.name.endsWith('.d.ts')) {
          continue;
        }
        const rawTs = fs.readFileSync(path.join(srcDir, subRel), 'utf8');
        const stripped = stripTypeScriptTypes(rawTs, { mode: 'strip' });
        const emitted = rewriteRelativeTsSpecifiers(stripped);
        const outPath = path.join(distDir, subRel.replace(/\.ts$/, '.js'));
        fs.writeFileSync(outPath, emitted, 'utf8');
        compiledFiles += 1;
      }
    };

    walk('');
  }

  const cliBin = path.join(rootDir, 'packages', 'cli', 'dist', 'bin.js');
  if (!fs.existsSync(cliBin)) {
    throw new Error(`Expected compiled CLI entrypoint at ${cliBin}`);
  }
  fs.chmodSync(cliBin, 0o755);

  return { compiledFiles, packages: WORKSPACE_PACKAGES.length };
}

const isMain =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (isMain) {
  const args = process.argv.slice(2);
  let targetRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const rootIdx = args.indexOf('--root');
  if (rootIdx >= 0 && typeof args[rootIdx + 1] === 'string') {
    targetRoot = path.resolve(args[rootIdx + 1]);
  }
  const summary = buildAirgapWorkspace(targetRoot);
  process.stdout.write(
    `Air-gap build complete: compiled ${summary.compiledFiles} files across ${summary.packages} packages (0 WAN bytes, 0 source maps).\n`,
  );
}
