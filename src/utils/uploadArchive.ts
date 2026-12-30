import type { ImageCatalogSummary } from '../types';

export const MAX_OFFLINE_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB
export const CHUNK_UPLOAD_BYTES = 30 * 1024 * 1024; // 30 MB per chunk (safely below 32 MiB Cloud Run limit)
export const FALLBACK_SMALL_CHUNK_BYTES = 10 * 1024 * 1024; // 10 MB automatic fallback if a stricter gateway returns HTTP 413

export interface UploadProgress {
  loaded: number;
  total: number;
  pct: number;
  phase: 'uploading' | 'merging' | 'unpacking';
  chunkIndex?: number; // 1-based active chunk number
  totalChunks?: number;
  chunkSizeMb?: number;
}

export interface ChunkSlicePlan {
  index: number;
  start: number;
  end: number;
  size: number;
}

export function formatUploadMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 100 * 1024 * 1024 ? 0 : 1)} MB`;
}

export function shouldUseChunkedUpload(
  totalBytes: number,
  chunkSizeBytes: number = CHUNK_UPLOAD_BYTES
): boolean {
  return totalBytes > chunkSizeBytes;
}

/**
 * Pure deterministic slicer for splitting a file into fixed-size upload chunks (default 30 MB).
 */
export function planArchiveUploadChunks(
  totalBytes: number,
  chunkSizeBytes: number = CHUNK_UPLOAD_BYTES
): ChunkSlicePlan[] {
  if (!Number.isFinite(totalBytes) || totalBytes <= 0) return [];
  const safeChunk = Math.max(1, Math.floor(chunkSizeBytes));
  const slices: ChunkSlicePlan[] = [];
  let offset = 0;
  let index = 0;
  while (offset < totalBytes) {
    const end = Math.min(totalBytes, offset + safeChunk);
    slices.push({
      index,
      start: offset,
      end,
      size: end - offset,
    });
    offset = end;
    index += 1;
  }
  return slices;
}

class HttpUploadError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = 'HttpUploadError';
    this.status = status;
  }
}

function sendSingleRawUpload(
  file: File,
  options: {
    mergeIntoCatalogId?: string;
    onProgress?: (p: UploadProgress) => void;
  }
): Promise<{ catalog: ImageCatalogSummary }> {
  return new Promise((resolve, reject) => {
    const qs = new URLSearchParams({ filename: file.name });
    if (options.mergeIntoCatalogId) {
      qs.set('merge_into_catalog_id', options.mergeIntoCatalogId);
    }

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `/api/image-catalogs/upload-raw?${qs.toString()}`);
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.timeout = 0;

    xhr.upload.onprogress = (ev) => {
      const total = ev.lengthComputable && ev.total > 0 ? ev.total : file.size;
      const pct = total > 0 ? Math.min(100, Math.round((ev.loaded / total) * 100)) : 0;
      options.onProgress?.({ loaded: ev.loaded, total, pct, phase: 'uploading' });
    };
    xhr.upload.onload = () => {
      options.onProgress?.({ loaded: file.size, total: file.size, pct: 100, phase: 'unpacking' });
    };
    xhr.onerror = () => {
      reject(new HttpUploadError('网络异常，离线镜像资产包上传中断。', 0));
    };
    xhr.onabort = () => {
      reject(new HttpUploadError('上传已取消。', 0));
    };
    xhr.onload = () => {
      let data: { catalog?: ImageCatalogSummary; error?: string } = {};
      try {
        data = JSON.parse(xhr.responseText || '{}');
      } catch {
        data = {};
      }
      if (xhr.status < 200 || xhr.status >= 300 || !data.catalog) {
        reject(new HttpUploadError(data.error || `Upload failed (HTTP ${xhr.status})`, xhr.status));
        return;
      }
      resolve({ catalog: data.catalog });
    };

    xhr.send(file);
  });
}

function sendChunkBlob(
  uploadId: string,
  chunkIndex: number,
  blob: Blob,
  onChunkProgress: (loadedInChunk: number) => void
): Promise<void> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open(
      'POST',
      `/api/image-catalogs/upload-chunked/${encodeURIComponent(uploadId)}/chunk?index=${chunkIndex}`
    );
    xhr.setRequestHeader('Content-Type', 'application/octet-stream');
    xhr.timeout = 0;

    xhr.upload.onprogress = (ev) => {
      const loaded = Math.min(blob.size, ev.loaded);
      onChunkProgress(loaded);
    };
    xhr.onerror = () => {
      reject(new HttpUploadError(`第 ${chunkIndex + 1} 分片上传时发生网络错误。`, 0));
    };
    xhr.onabort = () => {
      reject(new HttpUploadError('上传已取消。', 0));
    };
    xhr.onload = () => {
      let data: { ok?: boolean; error?: string } = {};
      try {
        data = JSON.parse(xhr.responseText || '{}');
      } catch {
        data = {};
      }
      if (xhr.status < 200 || xhr.status >= 300 || !data.ok) {
        reject(
          new HttpUploadError(
            data.error || `分片 ${chunkIndex + 1} 上传失败 (HTTP ${xhr.status})`,
            xhr.status
          )
        );
        return;
      }
      onChunkProgress(blob.size);
      resolve();
    };

    xhr.send(blob);
  });
}

async function sleepMs(ms: number): Promise<void> {
  await new Promise((r) => setTimeout(r, ms));
}

async function abortChunkSession(uploadId: string): Promise<void> {
  try {
    await fetch(`/api/image-catalogs/upload-chunked/${encodeURIComponent(uploadId)}`, {
      method: 'DELETE',
    });
  } catch {
    // Best-effort cleanup
  }
}

export async function uploadCatalogArchiveChunked(
  file: File,
  options: {
    mergeIntoCatalogId?: string;
    chunkSizeBytes?: number;
    onProgress?: (p: UploadProgress) => void;
    allowSmallerFallback?: boolean;
  } = {}
): Promise<{ catalog: ImageCatalogSummary }> {
  const chunkSizeBytes = Math.max(1, Math.floor(options.chunkSizeBytes ?? CHUNK_UPLOAD_BYTES));
  const chunkSizeMb = Math.max(1, Math.round(chunkSizeBytes / (1024 * 1024)));
  const slices = planArchiveUploadChunks(file.size, chunkSizeBytes);
  const totalChunks = slices.length;

  const initResp = await fetch('/api/image-catalogs/upload-chunked/init', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename: file.name,
      total_size: file.size,
      chunk_size: chunkSizeBytes,
      total_chunks: totalChunks,
      merge_into_catalog_id: options.mergeIntoCatalogId || undefined,
    }),
  });
  const initData = (await initResp.json().catch(() => ({}))) as {
    upload_id?: string;
    error?: string;
  };
  if (!initResp.ok || !initData.upload_id) {
    throw new HttpUploadError(
      initData.error || `初始化分片上传失败 (HTTP ${initResp.status})`,
      initResp.status
    );
  }

  const uploadId = initData.upload_id;
  try {
    for (const slice of slices) {
      const chunkBlob = file.slice(slice.start, slice.end);
      let attempt = 0;
      const maxAttempts = 3;
      while (attempt < maxAttempts) {
        attempt += 1;
        try {
          await sendChunkBlob(uploadId, slice.index, chunkBlob, (loadedInChunk) => {
            const loaded = Math.min(file.size, slice.start + loadedInChunk);
            const pct = file.size > 0 ? Math.min(99, Math.round((loaded / file.size) * 100)) : 0;
            options.onProgress?.({
              loaded,
              total: file.size,
              pct,
              phase: 'uploading',
              chunkIndex: slice.index + 1,
              totalChunks,
              chunkSizeMb,
            });
          });
          break;
        } catch (err) {
          const status = err instanceof HttpUploadError ? err.status : 0;
          // If an intermediate proxy still rejects this chunk with HTTP 413, fall back once to smaller 10 MB chunks
          if (
            status === 413 &&
            options.allowSmallerFallback !== false &&
            chunkSizeBytes > FALLBACK_SMALL_CHUNK_BYTES
          ) {
            await abortChunkSession(uploadId);
            return uploadCatalogArchiveChunked(file, {
              ...options,
              chunkSizeBytes: FALLBACK_SMALL_CHUNK_BYTES,
              allowSmallerFallback: false,
            });
          }
          const retryable = status === 0 || status === 429 || status >= 500;
          if (!retryable || attempt >= maxAttempts) {
            throw err;
          }
          await sleepMs(attempt * 800);
        }
      }
    }

    options.onProgress?.({
      loaded: file.size,
      total: file.size,
      pct: 100,
      phase: 'merging',
      chunkIndex: totalChunks,
      totalChunks,
      chunkSizeMb,
    });

    const completeResp = await fetch(
      `/api/image-catalogs/upload-chunked/${encodeURIComponent(uploadId)}/complete`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({}),
      }
    );
    const completeData = (await completeResp.json().catch(() => ({}))) as {
      catalog?: ImageCatalogSummary;
      error?: string;
    };
    if (!completeResp.ok || !completeData.catalog) {
      throw new HttpUploadError(
        completeData.error || `合并并解包分片失败 (HTTP ${completeResp.status})`,
        completeResp.status
      );
    }
    return { catalog: completeData.catalog };
  } catch (err) {
    await abortChunkSession(uploadId);
    throw err;
  }
}

/**
 * Upload an offline image catalog or standalone dry-run pack archive (up to 2 GB).
 * Files larger than 30 MB are automatically split into 30 MB chunks to stay under
 * reverse-proxy single-request limits (e.g. Cloud Run 32 MiB HTTP 413 ceiling).
 */
export async function uploadCatalogArchiveRaw(
  file: File,
  options: {
    mergeIntoCatalogId?: string;
    chunkSizeBytes?: number;
    onProgress?: (p: UploadProgress) => void;
  } = {}
): Promise<{ catalog: ImageCatalogSummary }> {
  if (file.size <= 0) {
    throw new Error('上传文件为空，请重新选择有效的离线资产包。');
  }
  if (file.size > MAX_OFFLINE_UPLOAD_BYTES) {
    throw new Error(
      `文件 "${file.name}" 大小为 ${(file.size / (1024 * 1024)).toFixed(1)} MB，超出单包上限 2048 MB。`
    );
  }

  const chunkSizeBytes = options.chunkSizeBytes ?? CHUNK_UPLOAD_BYTES;
  if (shouldUseChunkedUpload(file.size, chunkSizeBytes)) {
    return uploadCatalogArchiveChunked(file, {
      mergeIntoCatalogId: options.mergeIntoCatalogId,
      chunkSizeBytes,
      onProgress: options.onProgress,
      allowSmallerFallback: true,
    });
  }

  try {
    return await sendSingleRawUpload(file, {
      mergeIntoCatalogId: options.mergeIntoCatalogId,
      onProgress: options.onProgress,
    });
  } catch (err) {
    // Automatic fallback if an upstream proxy has a stricter (<30 MB) HTTP 413 limit
    if (err instanceof HttpUploadError && err.status === 413 && file.size > 1024 * 1024) {
      const fallbackChunk = Math.min(FALLBACK_SMALL_CHUNK_BYTES, Math.ceil(file.size / 2));
      return uploadCatalogArchiveChunked(file, {
        mergeIntoCatalogId: options.mergeIntoCatalogId,
        chunkSizeBytes: fallbackChunk,
        onProgress: options.onProgress,
        allowSmallerFallback: false,
      });
    }
    throw err;
  }
}
