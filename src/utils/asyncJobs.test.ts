import { describe, it, afterEach } from 'node:test';
import assert from 'node:assert/strict';
import { fetchActiveJobs, pollAsyncJob } from './asyncJobs.ts';

const originalFetch = globalThis.fetch;

afterEach(() => {
  globalThis.fetch = originalFetch;
});

describe('asyncJobs orphan reattach & polling', () => {
  it('fetchActiveJobs filters active jobs by kind', async () => {
    let seenUrl = '';
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      seenUrl = String(input);
      return new Response(
        JSON.stringify({
          jobs: [
            {
              job_id: 'adopted-e2e-2026-12-31T09-12-14-0f9f52',
              kind: 'simulate',
              status: 'running',
              elapsed_s: 120,
              progress: { stage: 'Stage 4e', sim_calls: 42, cache_hits: 0, overall_pct: 55 },
            },
          ],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      );
    }) as typeof fetch;

    const jobs = await fetchActiveJobs('simulate');
    assert.equal(seenUrl, '/api/jobs/active?kind=simulate');
    assert.equal(jobs.length, 1);
    assert.equal(jobs[0].job_id, 'adopted-e2e-2026-12-31T09-12-14-0f9f52');
  });

  it('pollAsyncJob automatically reattaches to /api/jobs/active after 404 server restart', async () => {
    const calls: string[] = [];
    let reattachedId = '';
    globalThis.fetch = (async (input: RequestInfo | URL) => {
      const url = String(input);
      calls.push(url);
      if (url === '/api/jobs/old-lost-id') {
        return new Response(JSON.stringify({ error: 'Not found' }), {
          status: 404,
          headers: { 'Content-Type': 'application/json' },
        });
      }
      if (url === '/api/jobs/active?kind=simulate') {
        return new Response(
          JSON.stringify({
            jobs: [
              {
                job_id: 'adopted-e2e-new',
                kind: 'simulate',
                status: 'running',
                elapsed_s: 60,
                progress: { stage: 'Reconnected', sim_calls: 10, cache_hits: 0, overall_pct: 40 },
              },
            ],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      if (url === '/api/jobs/adopted-e2e-new') {
        return new Response(
          JSON.stringify({
            job_id: 'adopted-e2e-new',
            kind: 'simulate',
            status: 'completed',
            elapsed_s: 62,
            result: { run_id: 'e2e-new', ok: true },
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } }
        );
      }
      return new Response('unexpected', { status: 500 });
    }) as typeof fetch;

    const ctrl = new AbortController();
    const outcome = await pollAsyncJob<{ run_id: string; ok: boolean }>({
      jobId: 'old-lost-id',
      kind: 'simulate',
      signal: ctrl.signal,
      onProgress: () => {},
      onJobReattached: (id) => {
        reattachedId = id;
      },
    });

    assert.equal(outcome.ok, true);
    if (outcome.ok) {
      assert.equal(outcome.data.run_id, 'e2e-new');
    }
    assert.equal(reattachedId, 'adopted-e2e-new');
    assert.deepEqual(calls, [
      '/api/jobs/old-lost-id',
      '/api/jobs/active?kind=simulate',
      '/api/jobs/adopted-e2e-new',
    ]);
  });
});
