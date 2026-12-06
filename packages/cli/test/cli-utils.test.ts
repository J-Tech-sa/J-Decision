import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, it } from 'node:test';
import {
  CliUsageError,
  parseCliFlags,
  parseCotPolicyFromFlags,
  parseFiniteNumberFlag,
  parseHeadersAndApiKey,
  parseOodArtifactPathFlag,
  parsePromptTemplateFlag,
  readJsonObjectFile,
  readJsonlFile,
  readRequiredSecretEnv,
  validateCliHttpUrl,
  writeJsonFile,
} from '../src/cli-utils.ts';

const tempDirs: string[] = [];

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir !== undefined) {
      await fs.rm(dir, { recursive: true, force: true });
    }
  }
});

describe('CLI utilities', () => {
  it('parses value flags, multi-value flags, inline = values, booleans, and rejects unknown or missing flags', () => {
    const schema = {
      valueFlags: new Set(['input', 'alpha', 'method', 'api-key-env']),
      multiValueFlags: new Set(['header']),
      booleanFlags: new Set(['json', 'fixtures']),
    };

    const parsed = parseCliFlags(
      [
        '--input',
        'data/cal.jsonl',
        '--alpha=0.10',
        '--header',
        'X-Tenant: riyadh',
        '--header=X-Trace: req:1',
        '--json',
        'extra',
      ],
      schema,
    );
    assert.equal(parsed.values.get('input'), 'data/cal.jsonl');
    assert.equal(parsed.values.get('alpha'), '0.10');
    assert.equal(parsed.values.get('header'), 'X-Trace: req:1');
    assert.deepEqual(parsed.multiValues.get('header'), ['X-Tenant: riyadh', 'X-Trace: req:1']);
    assert.equal(parsed.booleans.has('json'), true);
    assert.equal(parsed.booleans.has('fixtures'), false);
    assert.deepEqual(parsed.positionals, ['extra']);

    assert.equal(
      parseFiniteNumberFlag(parsed.values, 'alpha', 0.1, { min: 0, max: 1, exclusiveBounds: true }),
      0.1,
    );

    assert.throws(() => parseCliFlags(['--bogus', '1'], schema), CliUsageError);
    assert.throws(() => parseCliFlags(['--input'], schema), CliUsageError);
    assert.throws(() => parseCliFlags(['--header'], schema), CliUsageError);
    assert.throws(() => parseCliFlags(['--json=maybe'], schema), CliUsageError);
  });

  it('validates secret env vars, HTTP headers, prompt templates, https URLs, and atomic JSON writes', async () => {
    const schema = {
      valueFlags: new Set(['api-key-env']),
      multiValueFlags: new Set(['header']),
      booleanFlags: new Set<string>(),
    };

    const envKey = 'J_DECISION_TEST_CLI_SECRET';
    const prev = process.env[envKey];
    process.env[envKey] = 'local-secret-value';
    try {
      assert.equal(readRequiredSecretEnv(envKey, '--api-key-env'), 'local-secret-value');
      assert.throws(() => readRequiredSecretEnv('123BAD', '--api-key-env'), CliUsageError);
      assert.throws(() => readRequiredSecretEnv('J_DECISION_UNSET_SECRET', '--api-key-env'), CliUsageError);

      const parsedHeaders = parseHeadersAndApiKey(
        parseCliFlags(
          ['--api-key-env', envKey, '--header', 'X-Tenant: sa:01', '--header', 'X-Mode: local'],
          schema,
        ),
      );
      assert.deepEqual(parsedHeaders, {
        'X-Tenant': 'sa:01',
        'X-Mode': 'local',
        Authorization: 'Bearer local-secret-value',
      });

      assert.throws(
        () =>
          parseHeadersAndApiKey(
            parseCliFlags(['--api-key-env', envKey, '--header', 'authorization: Bearer x'], schema),
          ),
        CliUsageError,
      );
      assert.throws(
        () => parseHeadersAndApiKey(parseCliFlags(['--header', 'Bad Name: x'], schema)),
        CliUsageError,
      );
      assert.throws(
        () => parseHeadersAndApiKey(parseCliFlags(['--header', 'X-Test: a\r\nb'], schema)),
        CliUsageError,
      );
      for (const forbidden of [
        'Host: evil.local',
        'Content-Length: 999',
        'Connection: close',
        'Content-Type: text/plain',
        'Transfer-Encoding: chunked',
        'TE: trailers',
        'Upgrade: websocket',
        'Proxy-Connection: keep-alive',
      ]) {
        assert.throws(
          () => parseHeadersAndApiKey(parseCliFlags(['--header', forbidden], schema)),
          CliUsageError,
        );
      }
      for (const badVal of ['X-Ctrl: a\x01b', 'X-Ctrl: a\x1bb', 'X-Ctrl: a\x7fb']) {
        assert.throws(
          () => parseHeadersAndApiKey(parseCliFlags(['--header', badVal], schema)),
          CliUsageError,
        );
      }
      process.env[envKey] = 'secret\x1b[31m';
      assert.throws(
        () => parseHeadersAndApiKey(parseCliFlags(['--api-key-env', envKey], schema)),
        CliUsageError,
      );
    } finally {
      if (prev === undefined) {
        delete process.env[envKey];
      } else {
        process.env[envKey] = prev;
      }
    }

    assert.equal(parsePromptTemplateFlag('granite4'), 'granite4');
    assert.equal(parsePromptTemplateFlag('ministral3'), 'ministral3');
    assert.throws(() => parsePromptTemplateFlag('unknown_fmt'), CliUsageError);

    assert.equal(validateCliHttpUrl('https://127.0.0.1:8443/v1', false).protocol, 'https:');
    assert.equal(validateCliHttpUrl('https://192.168.1.10:8443', true).hostname, '192.168.1.10');
    assert.throws(() => validateCliHttpUrl('ftp://127.0.0.1:21', false), CliUsageError);
    assert.throws(() => validateCliHttpUrl('http://user:pass@127.0.0.1:8080', false), CliUsageError);
    assert.throws(() => validateCliHttpUrl('http://@127.0.0.1:8080', false), CliUsageError);
    assert.throws(() => validateCliHttpUrl('http://[::1%25lo]:8080', true), CliUsageError);

    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-atomic-'));
    tempDirs.push(dir);
    const outPath = path.join(dir, 'nested', 'artifact.json');
    await writeJsonFile(outPath, { ok: true, count: 42 });
    const parsedOut = JSON.parse(await fs.readFile(outPath, 'utf8')) as { ok: boolean; count: number };
    assert.deepEqual(parsedOut, { ok: true, count: 42 });
    const entries = await fs.readdir(path.dirname(outPath));
    assert.deepEqual(entries, ['artifact.json']);
  });

  it('reads JSONL strictly and fails closed on empty or corrupt JSONL files', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-cli-util-'));
    tempDirs.push(dir);

    const goodPath = path.join(dir, 'good.jsonl');
    await fs.writeFile(goodPath, '{"a":1}\n\n{"b":"ok"}\n', 'utf8');
    const records = await readJsonlFile(goodPath);
    assert.equal(records.length, 2);
    assert.equal(records[0]?.lineNumber, 1);
    assert.equal(records[1]?.lineNumber, 3);

    const emptyPath = path.join(dir, 'empty.jsonl');
    await fs.writeFile(emptyPath, '\n   \n', 'utf8');
    await assert.rejects(() => readJsonlFile(emptyPath), /zero records/);

    const badPath = path.join(dir, 'bad.jsonl');
    await fs.writeFile(badPath, '{"a":1}\n{bad-json\n', 'utf8');
    await assert.rejects(() => readJsonlFile(badPath), /line 2/);
  });

  it('Wave 5C-2: aligns --cot-confidence-threshold bounds to (0, 1] and resolves --ood / --ood-index aliases', () => {
    const schema = {
      valueFlags: new Set(['cot-mode', 'cot-trigger', 'cot-confidence-threshold', 'ood', 'ood-index']),
      booleanFlags: new Set<string>(),
    };

    const ok1 = parseCotPolicyFromFlags(
      parseCliFlags(
        ['--cot-mode', 'selective', '--cot-trigger', 'confidence_threshold', '--cot-confidence-threshold', '1'],
        schema,
      ),
    );
    assert.equal(ok1?.cotConfidenceThreshold, 1);

    const okDec = parseCotPolicyFromFlags(
      parseCliFlags(['--cot-confidence-threshold', '0.85'], schema),
    );
    assert.equal(okDec?.cotConfidenceThreshold, 0.85);

    for (const bad of ['0', '-0.1', '1.01']) {
      assert.throws(
        () =>
          parseCotPolicyFromFlags(
            parseCliFlags(['--cot-confidence-threshold', bad], schema),
          ),
        CliUsageError,
      );
    }

    assert.equal(parseOodArtifactPathFlag(parseCliFlags(['--ood', 'a.json'], schema)), 'a.json');
    assert.equal(parseOodArtifactPathFlag(parseCliFlags(['--ood-index', 'b.json'], schema)), 'b.json');
    assert.equal(
      parseOodArtifactPathFlag(parseCliFlags(['--ood', 'same.json', '--ood-index', 'same.json'], schema)),
      'same.json',
    );
    assert.throws(
      () => parseOodArtifactPathFlag(parseCliFlags(['--ood', 'a.json', '--ood-index', 'b.json'], schema)),
      CliUsageError,
    );
  });

  it('trims readRequiredSecretEnv, rejects control chars, and enforces maxBytes + non-FIFO/non-symlink on readJsonObjectFile', async () => {
    const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'j-decision-cli-utils-w6-'));
    tempDirs.push(dir);

    const envKey = 'J_DECISION_W6_SECRET_TEST';
    const prev = process.env[envKey];
    try {
      process.env[envKey] = '  secret-with-padding  ';
      assert.equal(readRequiredSecretEnv(envKey, '--api-key-env'), 'secret-with-padding');

      for (const badSecret of ['secret\r\nInjected: 1', 'secret\nline2', 'secret\twith\ttab', 'secret\x1bansi', 'secret\x7fdel']) {
        process.env[envKey] = badSecret;
        assert.throws(() => readRequiredSecretEnv(envKey, '--api-key-env'), CliUsageError);
      }
    } finally {
      if (prev === undefined) {
        delete process.env[envKey];
      } else {
        process.env[envKey] = prev;
      }
    }

    const okPath = path.join(dir, 'ok.json');
    await fs.writeFile(okPath, JSON.stringify({ backend: 'vllm' }), 'utf8');
    const okObj = await readJsonObjectFile(okPath, { maxBytes: 1024 });
    assert.equal(okObj.backend, 'vllm');

    const bigPath = path.join(dir, 'big.json');
    await fs.writeFile(bigPath, JSON.stringify({ pad: 'x'.repeat(2048) }), 'utf8');
    await assert.rejects(() => readJsonObjectFile(bigPath, { maxBytes: 256 }), CliUsageError);

    const symPath = path.join(dir, 'sym.json');
    await fs.symlink(okPath, symPath);
    await assert.rejects(() => readJsonObjectFile(symPath, { maxBytes: 1024 }), /ELOOP|regular/i);

    const { execFileSync } = await import('node:child_process');
    const fifoPath = path.join(dir, 'fifo.json');
    execFileSync('mkfifo', [fifoPath]);
    await assert.rejects(() => readJsonObjectFile(fifoPath, { maxBytes: 1024 }), CliUsageError);
  });

  it('Wave 6.7: parseCliFlags tracks explicitFalseBooleans for --flag=false while distinguishing bare/--flag=true', () => {
    const schema = {
      valueFlags: new Set<string>(),
      multiValueFlags: new Set<string>(),
      booleanFlags: new Set(['prior-debiasing', 'json', 'fixtures']),
    };

    const parsedFalse = parseCliFlags(['--prior-debiasing=false', '--json=true', '--fixtures'], schema);
    assert.equal(parsedFalse.booleans.has('prior-debiasing'), false);
    assert.equal(parsedFalse.explicitFalseBooleans?.has('prior-debiasing'), true);
    assert.equal(parsedFalse.booleans.has('json'), true);
    assert.equal(parsedFalse.explicitFalseBooleans?.has('json'), false);
    assert.equal(parsedFalse.booleans.has('fixtures'), true);
    assert.equal(parsedFalse.explicitFalseBooleans?.has('fixtures'), false);

    // Later explicit --flag clears prior explicitFalseBooleans entry
    const flippedTrue = parseCliFlags(['--prior-debiasing=false', '--prior-debiasing'], schema);
    assert.equal(flippedTrue.booleans.has('prior-debiasing'), true);
    assert.equal(flippedTrue.explicitFalseBooleans?.has('prior-debiasing'), false);

    // Later --flag=false overrides earlier bare --flag
    const flippedFalse = parseCliFlags(['--prior-debiasing', '--prior-debiasing=false'], schema);
    assert.equal(flippedFalse.booleans.has('prior-debiasing'), false);
    assert.equal(flippedFalse.explicitFalseBooleans?.has('prior-debiasing'), true);
  });
});
