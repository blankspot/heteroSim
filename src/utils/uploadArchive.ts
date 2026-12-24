import type { ImageCatalogSummary } from '../types';

export const MAX_OFFLINE_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB

export interface UploadProgress {
  loaded: number;
  total: number;
  pct: number;
  phase: 'uploading' | 'unpacking';
}

export function formatUploadMb(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(bytes >= 100 * 1024 * 1024 ? 0 : 1)} MB`;
}

/**
 * Stream an offline image catalog or standalone dry-run pack archive to `/api/image-catalogs/upload-raw`
 * with real-time upload progress reporting (up to 2 GB, zero base64 inflation).
 */
export function uploadCatalogArchiveRaw(
  file: File,
  options: {
    mergeIntoCatalogId?: string;
    onProgress?: (p: UploadProgress) => void;
  } = {}
): Promise<{ catalog: ImageCatalogSummary }> {
  return new Promise((resolve, reject) => {
    if (file.size <= 0) {
      reject(new Error('Upload file is empty.'));
      return;
    }
    if (file.size > MAX_OFFLINE_UPLOAD_BYTES) {
      reject(
        new Error(
          `File "${file.name}" is ${(file.size / (1024 * 1024)).toFixed(1)} MB (limit: 2048 MB).`
        )
      );
      return;
    }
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
      reject(new Error('Network error while uploading offline catalog archive.'));
    };
    xhr.onabort = () => {
      reject(new Error('Upload cancelled.'));
    };
    xhr.onload = () => {
      let data: { catalog?: ImageCatalogSummary; error?: string } = {};
      try {
        data = JSON.parse(xhr.responseText || '{}');
      } catch {
        data = {};
      }
      if (xhr.status < 200 || xhr.status >= 300 || !data.catalog) {
        reject(new Error(data.error || `Upload failed (HTTP ${xhr.status})`));
        return;
      }
      resolve({ catalog: data.catalog });
    };

    xhr.send(file);
  });
}
