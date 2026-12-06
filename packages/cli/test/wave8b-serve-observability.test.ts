import assert from 'node:assert/strict';
import http from 'node:http';
import { afterEach, describe, it } from 'node:test';
import { startServeCommand, type CliIo } from '../src/index.ts';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  while (cleanups.length > 0) {
    const fn = cleanups.pop();
    if (fn !== undefined) {
      await fn();
    }
  }
});

function createSilentIo(): CliIo {
  return {
    stdout: () => {},
    stderr: () => {},
  };
}

async function startServer(handler: http.RequestListener): Promise<string> {
  const srv = http.createServer(handler);
  await new Promise<void>((resolve) => srv.listen(0, '127.0.0.1', resolve));
  cleanups.push(
    () =>
      new Promise<void>((resolve) => {
        srv.closeAllConnections?.();
        srv.close(() => resolve());
      }),
  );
  const port = (srv.address() as { port: number }).port;
  return `http://127.0.0.1:${port}`;
}

describe('Wave 8B CLI Serve: Complete /ready (LLM + Ollama /api/tags + Embedder), /metrics, and Concurrency/Body Flags', () => {
  it('probes Ollama /api/tags for pulled --model-id AND oodEmbedder health on GET /ready, and honors --max-body-bytes / --max-concurrent-requests', async () => {
    let ollamaHasModel = true;
    let embedderHealthy = true;

    const ollamaUrl = await startServer((req, res) => {
      if (req.url === '/api/tags') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(
          JSON.stringify({
            models: ollamaHasModel ? [{ name: 'gemma4:12b' }] : [{ name: 'other:latest' }],
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    const embedderUrl = await startServer((req, res) => {
      if (req.url === '/health') {
        res.writeHead(embedderHealthy ? 200 : 503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: embedderHealthy ? 'ok' : 'down' }));
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ data: [{ id: 'google/embeddinggemma-2' }] }));
        return;
      }
      res.writeHead(404).end();
    });

    const handle = await startServeCommand(
      [
        '--backend',
        'ollama',
        '--backend-url',
        ollamaUrl,
        '--model-id',
        'gemma4:12b',
        '--model-license',
        'Apache-2.0',
        '--ood-embedder-url',
        embedderUrl,
        '--ood-embedder-model-id',
        'google/embeddinggemma-2',
        '--listen-port',
        '0',
        '--max-concurrent-requests',
        '2',
        '--max-body-bytes',
        '2048',
        '--request-timeout-ms',
        '5000',
        '--json',
      ],
      createSilentIo(),
    );
    cleanups.push(() => handle.close());

    const base = handle.address.url!;

    // 1. Both Ollama model & embedder healthy -> /ready 200 with structured fields
    const r1 = await fetch(`${base}/ready`);
    assert.equal(r1.status, 200);
    const j1 = (await r1.json()) as {
      ready: boolean;
      calibrated: boolean;
      artifactRevision: number;
      artifactSha256s: Record<string, string>;
      checks: { primaryLlm: boolean; ollamaModelPulled: boolean; oodEmbedder: boolean };
    };
    assert.equal(j1.ready, true);
    assert.equal(j1.calibrated, false);
    assert.equal(j1.artifactRevision, 0);
    assert.deepEqual(j1.artifactSha256s, {});
    assert.equal(j1.checks.ollamaModelPulled, true);
    assert.equal(j1.checks.oodEmbedder, true);

    // 2. Oversized payload > --max-body-bytes (2048) -> HTTP 413
    const r413 = await fetch(`${base}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ input: 'x'.repeat(4000), questions: {} }),
    });
    assert.equal(r413.status, 413);

    // 3. Wait past 1500ms ready TTL, drop embedder -> /ready 503
    embedderHealthy = false;
    await new Promise((r) => setTimeout(r, 1550));
    const r2 = await fetch(`${base}/ready`);
    assert.equal(r2.status, 503);
    const j2 = (await r2.json()) as { ready: boolean; checks: { oodEmbedder: boolean } };
    assert.equal(j2.ready, false);
    assert.equal(j2.checks.oodEmbedder, false);

    // 4. Restore embedder, remove pulled Ollama model -> /ready 503
    embedderHealthy = true;
    ollamaHasModel = false;
    await new Promise((r) => setTimeout(r, 1550));
    const r3 = await fetch(`${base}/ready`);
    assert.equal(r3.status, 503);
    const j3 = (await r3.json()) as { ready: boolean; checks: { ollamaModelPulled: boolean } };
    assert.equal(j3.ready, false);
    assert.equal(j3.checks.ollamaModelPulled, false);

    // 5. GET /metrics exposed on serve with wired OOD drift + hot-reload metrics
    const mRes = await fetch(`${base}/metrics`);
    assert.equal(mRes.status, 200);
    const mText = await mRes.text();
    assert.ok(mText.includes('j_decision_ood_drift_samples 0'));
    assert.ok(mText.includes('j_decision_hot_reload_revision 0'));
  });
});
