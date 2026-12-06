import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';
import { fileURLToPath } from 'node:url';
import {
  filterSarifFile,
  filterSarifObject,
  matchesPatchedFile,
  normalizeSarifUri,
  parsePatchedFilesFromUnifiedDiff,
} from '../filter-codeql-sarif.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..');

describe('filter-codeql-sarif.mjs (C++ CodeQL SARIF scoping)', () => {
  it('parses the exact 9 patched C++ files from cpp-patch/0001-server-add-v1-decisions-tree-batch.patch', () => {
    const patchPath = path.join(REPO_ROOT, 'cpp-patch', '0001-server-add-v1-decisions-tree-batch.patch');
    const patchText = fs.readFileSync(patchPath, 'utf8');
    const files = parsePatchedFilesFromUnifiedDiff(patchText);
    assert.deepEqual(files, [
      'src/llama-batch.cpp',
      'src/models/mistral3.cpp',
      'tools/server/server-context.cpp',
      'tools/server/server-context.h',
      'tools/server/server-queue.cpp',
      'tools/server/server-queue.h',
      'tools/server/server-task.cpp',
      'tools/server/server-task.h',
      'tools/server/server.cpp',
    ]);
  });

  it('parses GNU timestamps, skips /dev/null deletions, and fails closed on empty/invalid patches', () => {
    const syntheticPatch = [
      'diff --git a/deleted.cpp b/deleted.cpp',
      '--- a/deleted.cpp',
      '+++ /dev/null',
      'diff --git a/tools/server/server.cpp b/tools/server/server.cpp',
      '--- a/tools/server/server.cpp\t2026-12-01 00:00:00 +0000',
      '+++ b/tools/server/server.cpp\t2026-12-01 00:00:01 +0000',
      '@@ -1 +1,2 @@',
      '-old',
      '+new',
      '+++ b/fake/added-hunk-line-not-a-header.cpp',
    ].join('\n');
    assert.deepEqual(parsePatchedFilesFromUnifiedDiff(syntheticPatch), ['tools/server/server.cpp']);

    assert.throws(() => parsePatchedFilesFromUnifiedDiff(''), /non-empty/);
    assert.throws(() => parsePatchedFilesFromUnifiedDiff('--- a/foo.cpp\n+++ /dev/null\n'), /No "\+\+\+ b\/<path>"/);
    assert.throws(() => parsePatchedFilesFromUnifiedDiff('@@ -1 +1 @@\n+++ b/hunk-only.cpp\n'), /No "\+\+\+ b\/<path>"/);
  });

  it('matches patched URIs across relative, ./, Windows, and file:// forms without matching lookalike paths', () => {
    const patched = ['src/llama-batch.cpp', 'tools/server/server-context.cpp'];
    assert.equal(normalizeSarifUri('file:///srv/ci/J-Decision/.codeql-llama/src/src/llama-batch.cpp'), 'srv/ci/J-Decision/.codeql-llama/src/src/llama-batch.cpp');
    assert.equal(matchesPatchedFile('.codeql-llama/src/tools/server/server-context.cpp', patched), true);
    assert.equal(matchesPatchedFile('./.codeql-llama/src/src/llama-batch.cpp', patched), true);
    assert.equal(matchesPatchedFile('.codeql-llama\\src\\tools\\server\\server-context.cpp', patched), true);
    assert.equal(matchesPatchedFile('file:///srv/ci/J-Decision/.codeql-llama/src/tools/server/server-context.cpp', patched), true);
    assert.equal(matchesPatchedFile('.codeql-llama/src/tools/server/../server/server-context.cpp', patched), true);
    assert.equal(matchesPatchedFile('.codeql-llama/src/tools/server/server-context%2Ecpp', patched), true);
    assert.equal(matchesPatchedFile('tools/server/server-context.cpp', patched), true);

    // Must NOT match upstream files, traversal escapes, or unrelated vendor lookalikes
    assert.equal(matchesPatchedFile('.codeql-llama/src/ggml/src/ggml.c', patched), false);
    assert.equal(matchesPatchedFile('.codeql-llama/src/vendor/src/llama-batch.cpp', patched), false);
    assert.equal(matchesPatchedFile('../../../tools/server/server-context.cpp', patched), false);
    assert.equal(matchesPatchedFile('other-dir/tools/server/server-context.cpp', patched), false);
    assert.equal(matchesPatchedFile('', patched), false);
  });

  it('filters SARIF results while preserving run metadata, artifacts array indices, and artifactLocation.index lookups', () => {
    const patched = ['tools/server/server-context.cpp', 'src/llama-batch.cpp'];
    const sarif = {
      version: '2.1.0',
      runs: [
        {
          tool: { driver: { name: 'CodeQL', rules: [{ id: 'cpp/test-rule' }] } },
          automationDetails: { id: '/language:cpp/' },
          artifacts: [
            { location: { uri: '.codeql-llama/src/ggml/src/ggml-cpu.c' } },
            { location: { uri: '.codeql-llama/src/src/llama-batch.cpp' } },
          ],
          results: [
            {
              ruleId: 'cpp/upstream-noise',
              message: { text: 'Upstream ggml alert' },
              locations: [{ physicalLocation: { artifactLocation: { uri: '.codeql-llama/src/ggml/src/ggml-cpu.c', index: 0 } } }],
            },
            {
              ruleId: 'cpp/patched-direct-uri',
              message: { text: 'Alert in patched server-context.cpp' },
              locations: [{ physicalLocation: { artifactLocation: { uri: '.codeql-llama/src/tools/server/server-context.cpp' } } }],
            },
            {
              ruleId: 'cpp/patched-index-only',
              message: { text: 'Alert resolved via artifact index' },
              locations: [{ physicalLocation: { artifactLocation: { index: 1 } } }],
            },
            {
              ruleId: 'cpp/empty-locations',
              message: { text: 'No locations' },
              locations: [],
            },
          ],
        },
      ],
    };

    const res = filterSarifObject(sarif, patched);
    assert.equal(res.totalResults, 4);
    assert.equal(res.keptResults, 2);
    assert.equal(res.droppedResults, 2);
    assert.deepEqual(
      res.filteredSarif.runs[0].results.map((r: { ruleId: string }) => r.ruleId),
      ['cpp/patched-direct-uri', 'cpp/patched-index-only'],
    );
    // Preserve run.artifacts intact so index: 1 stays valid!
    assert.equal(res.filteredSarif.runs[0].artifacts.length, 2);
    assert.equal(res.filteredSarif.runs[0].automationDetails.id, '/language:cpp/');

    assert.throws(() => filterSarifObject({}, patched), /runs/);
    assert.throws(() => filterSarifObject(sarif, []), /non-empty/);
  });

  it('executes cleanly via CLI and filterSarifFile end-to-end', () => {
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'jdec-sarif-filter-'));
    try {
      const inSarif = path.join(tmpDir, 'cpp.sarif');
      const outSarif = path.join(tmpDir, 'cpp-patched-only.sarif');
      const patchPath = path.join(REPO_ROOT, 'cpp-patch', '0001-server-add-v1-decisions-tree-batch.patch');
      fs.writeFileSync(
        inSarif,
        JSON.stringify({
          version: '2.1.0',
          runs: [
            {
              tool: { driver: { name: 'CodeQL' } },
              results: [
                {
                  ruleId: 'cpp/drop-me',
                  locations: [{ physicalLocation: { artifactLocation: { uri: '.codeql-llama/src/common/common.cpp' } } }],
                },
                {
                  ruleId: 'cpp/keep-me',
                  locations: [{ physicalLocation: { artifactLocation: { uri: '.codeql-llama/src/tools/server/server.cpp' } } }],
                },
              ],
            },
          ],
        }),
        'utf8',
      );

      const summary = filterSarifFile({ patch: patchPath, input: inSarif, output: outSarif });
      assert.equal(summary.patchedFiles.length, 9);
      assert.equal(summary.keptResults, 1);
      assert.equal(summary.droppedResults, 1);

      const cliOut = path.join(tmpDir, 'cli-out.sarif');
      const stdout = execFileSync(
        process.execPath,
        [
          path.join(REPO_ROOT, 'scripts', 'filter-codeql-sarif.mjs'),
          '--patch',
          patchPath,
          '--input',
          inSarif,
          '--output',
          cliOut,
          '--source-prefix',
          '.codeql-llama/src',
        ],
        { encoding: 'utf8' },
      );
      assert.match(stdout, /kept 1\/2 results/);
      const parsedOut = JSON.parse(fs.readFileSync(cliOut, 'utf8')) as {
        runs: Array<{ results: Array<{ ruleId: string }> }>;
      };
      assert.deepEqual(
        parsedOut.runs[0]!.results.map((r) => r.ruleId),
        ['cpp/keep-me'],
      );
    } finally {
      fs.rmSync(tmpDir, { recursive: true, force: true });
    }
  });
});
