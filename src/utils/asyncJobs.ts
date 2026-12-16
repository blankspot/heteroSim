import { useEffect, useState } from 'react';
import type { ApiErrorState, AsyncJobState, JobProgress } from '../types';

export function useElapsedSeconds(active: boolean): number {
  const [elapsed, setElapsed] = useState(0);
  useEffect(() => {
    if (!active) {
      setElapsed(0);
      return;
    }
    const start = Date.now();
    setElapsed(0);
    const id = window.setInterval(() => {
      setElapsed(Math.floor((Date.now() - start) / 1000));
    }, 500);
    return () => window.clearInterval(id);
  }, [active]);
  return elapsed;
}

function sleepAbortable(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

export function cancelBackendJob(jobId: string | null): void {
  if (!jobId) return;
  void fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
    method: 'POST',
    keepalive: true,
  }).catch(() => {});
}

export type AsyncJobOutcome<T> =
  | { ok: true; data: T }
  | { ok: false; cancelled: true }
  | { ok: false; cancelled?: false; error: ApiErrorState };

async function safeParseJson(resp: Response): Promise<Record<string, unknown> | null> {
  const text = await resp.text();
  if (!text) return null;
  try {
    const parsed = JSON.parse(text);
    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function isRetryableStatus(status: number): boolean {
  return status === 502 || status === 503 || status === 504 || status === 429;
}

export async function runAsyncJob<T>(opts: {
  endpoint: string;
  body: unknown;
  signal: AbortSignal;
  onJobStarted: (jobId: string) => void;
  onProgress: (progress: JobProgress) => void;
}): Promise<AsyncJobOutcome<T>> {
  let startData: Record<string, unknown> | null = null;
  let lastStartErr = 'Failed to start background job';

  for (let attempt = 0; attempt < 3; attempt += 1) {
    if (opts.signal.aborted) return { ok: false, cancelled: true };
    if (attempt > 0) {
      await sleepAbortable(400 * attempt, opts.signal);
    }
    let startResp: Response;
    try {
      startResp = await fetch(`${opts.endpoint}?async=1`, {
        method: 'POST',
        credentials: 'same-origin',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(opts.body),
        signal: opts.signal,
      });
    } catch (err) {
      if (opts.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        return { ok: false, cancelled: true };
      }
      lastStartErr = err instanceof Error ? err.message : 'Network error';
      continue;
    }

    const parsed = await safeParseJson(startResp);
    if (startResp.ok && parsed && typeof parsed.job_id === 'string') {
      startData = parsed;
      break;
    }
    if (isRetryableStatus(startResp.status) || !parsed) {
      lastStartErr = `Server/proxy returned HTTP ${startResp.status}`;
      continue;
    }
    return {
      ok: false,
      error: {
        message: typeof parsed.error === 'string' ? parsed.error : `HTTP ${startResp.status}`,
        details: typeof parsed.details === 'string' ? parsed.details : undefined,
      },
    };
  }

  if (!startData || typeof startData.job_id !== 'string') {
    return {
      ok: false,
      error: {
        message: `Could not reach simulator backend (${lastStartErr}). Try refreshing the preview window and re-running.`,
      },
    };
  }

  const jobId = startData.job_id;
  opts.onJobStarted(jobId);
  if (startData.progress && typeof startData.progress === 'object') {
    opts.onProgress(startData.progress as JobProgress);
  }

  let pollIdx = 0;
  let consecutiveErrors = 0;

  while (!opts.signal.aborted) {
    const delayMs = pollIdx === 0 ? 200 : pollIdx === 1 ? 400 : 1000;
    pollIdx += 1;
    await sleepAbortable(delayMs, opts.signal);

    let pollResp: Response;
    try {
      pollResp = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        method: 'GET',
        credentials: 'same-origin',
        cache: 'no-store',
        signal: opts.signal,
      });
    } catch (err) {
      if (opts.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        return { ok: false, cancelled: true };
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= 8) {
        return {
          ok: false,
          error: {
            message:
              'Lost connection to simulator backend while polling (preview session or container may have restarted). Refresh the page and re-run — completed .co kernels are cached.',
            details: err instanceof Error ? err.message : String(err),
          },
        };
      }
      continue;
    }

    const parsed = await safeParseJson(pollResp);
    if (!pollResp.ok || !parsed) {
      if (pollResp.status === 404) {
        return {
          ok: false,
          error: {
            message:
              'Background simulation job was lost (server restarted). Please click Run again — completed .co kernels are cached.',
          },
        };
      }
      consecutiveErrors += 1;
      if (consecutiveErrors >= 8) {
        return {
          ok: false,
          error: {
            message: `Polling failed (HTTP ${pollResp.status}). Refresh the preview window and try again.`,
          },
        };
      }
      continue;
    }

    consecutiveErrors = 0;
    const job = parsed as unknown as AsyncJobState<T>;
    if (job.progress) {
      opts.onProgress(job.progress);
    }
    if (job.status === 'completed') {
      return { ok: true, data: job.result as T };
    }
    if (job.status === 'cancelled') {
      return { ok: false, cancelled: true };
    }
    if (job.status === 'failed') {
      return {
        ok: false,
        error: {
          message: job.error?.error || 'Execution failed',
          details: job.error?.details,
        },
      };
    }
  }

  return { ok: false, cancelled: true };
}
