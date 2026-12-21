export interface PythonScriptValidation {
  ok: boolean;
  reason?: string;
  lines: number;
  sizeBytes: number;
}

/**
 * Verifies that a downloaded extractor script is genuine Python source rather
 * than an HTML auth/proxy redirect page or JSON error payload.
 */
export function validatePythonScriptContent(text: string): PythonScriptValidation {
  const trimmed = text.trimStart();
  const sizeBytes = new TextEncoder().encode(text).byteLength;
  const lines = text ? text.split(/\r?\n/).length : 0;

  if (!trimmed) {
    return { ok: false, reason: 'Downloaded script is empty.', lines, sizeBytes };
  }
  if (/^<!doctype\s+html/i.test(trimmed) || /^<html[\s>]/i.test(trimmed)) {
    return {
      ok: false,
      reason: 'Server returned an HTML page instead of Python source.',
      lines,
      sizeBytes,
    };
  }
  if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
    return {
      ok: false,
      reason: 'Server returned JSON instead of Python source.',
      lines,
      sizeBytes,
    };
  }
  if (!trimmed.startsWith('#!/usr/bin/env python3')) {
    return {
      ok: false,
      reason: 'Script header does not start with #!/usr/bin/env python3.',
      lines,
      sizeBytes,
    };
  }
  if (!text.includes('def main(')) {
    return {
      ok: false,
      reason: 'Python script appears truncated (missing main entrypoint).',
      lines,
      sizeBytes,
    };
  }
  return { ok: true, lines, sizeBytes };
}

/**
 * Triggers a client-side file download from an in-memory Blob so downloads inside
 * authenticated preview iframes never trigger cross-context proxy redirects.
 */
export function triggerBlobDownload(
  content: string | Blob,
  filename: string,
  mimeType = 'text/plain;charset=utf-8'
): void {
  const blob = content instanceof Blob ? content : new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.rel = 'noopener';
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/**
 * Downloads a workspace artifact via authenticated fetch() + Blob instead of raw
 * <a href> navigation, avoiding proxy HTML redirects in preview iframes.
 */
export async function downloadArtifactViaFetch(relPath: string, filename: string): Promise<void> {
  const res = await fetch(
    `/api/artifacts/read?path=${encodeURIComponent(relPath)}&download=1`,
    { credentials: 'same-origin' }
  );
  if (!res.ok) {
    throw new Error(`Artifact download failed (HTTP ${res.status})`);
  }
  const contentType = (res.headers.get('content-type') || '').toLowerCase();
  const blob = await res.blob();
  if (contentType.includes('text/html') && !/\.html?$/i.test(filename)) {
    throw new Error('Download returned an HTML page instead of the requested artifact.');
  }
  triggerBlobDownload(blob, filename, blob.type || 'application/octet-stream');
}
