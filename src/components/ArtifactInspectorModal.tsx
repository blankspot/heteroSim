import React, { useEffect, useState } from 'react';
import { Copy, Check, Download, FileCode2, X } from 'lucide-react';
import type { ArtifactEntry } from '../types';
import { downloadArtifactViaFetch, triggerBlobDownload } from '../utils/download';

interface ArtifactInspectorModalProps {
  artifact: ArtifactEntry | null;
  onClose: () => void;
}

function formatBytes(bytes: number): string {
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export const ArtifactInspectorModal: React.FC<ArtifactInspectorModalProps> = ({
  artifact,
  onClose,
}) => {
  const [content, setContent] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [truncated, setTruncated] = useState(false);
  const [sizeBytes, setSizeBytes] = useState(0);
  const [limit, setLimit] = useState(96 * 1024);
  const [copiedPath, setCopiedPath] = useState(false);
  const [copiedContent, setCopiedContent] = useState(false);

  useEffect(() => {
    if (!artifact) return;
    setLimit(96 * 1024);
  }, [artifact]);

  useEffect(() => {
    if (!artifact) return;
    let active = true;
    setLoading(true);
    setError(null);
    fetch(
      `/api/artifacts/read?path=${encodeURIComponent(artifact.rel_path)}&offset=0&limit=${limit}`
    )
      .then(async (resp) => {
        const data = await resp.json();
        if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
        return data as { content: string; truncated: boolean; size_bytes: number };
      })
      .then((data) => {
        if (!active) return;
        setContent(data.content);
        setTruncated(data.truncated);
        setSizeBytes(data.size_bytes);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Failed to load artifact');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [artifact, limit]);

  useEffect(() => {
    if (!artifact) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [artifact, onClose]);

  if (!artifact) return null;

  const handleCopyPath = () => {
    navigator.clipboard?.writeText(artifact.rel_path).catch(() => {});
    setCopiedPath(true);
    window.setTimeout(() => setCopiedPath(false), 1500);
  };

  const handleCopyContent = () => {
    navigator.clipboard?.writeText(content).catch(() => {});
    setCopiedContent(true);
    window.setTimeout(() => setCopiedContent(false), 1500);
  };

  const handleDownload = async () => {
    if (content && !truncated) {
      triggerBlobDownload(content, artifact.name, 'text/plain;charset=utf-8');
      return;
    }
    try {
      await downloadArtifactViaFetch(artifact.rel_path, artifact.name);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Download failed');
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-label={`Inspect artifact ${artifact.name}`}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="bg-white border border-slate-200 rounded-lg w-full max-w-4xl max-h-[85vh] flex flex-col overflow-hidden">
        <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between gap-4">
          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <FileCode2 className="w-4 h-4 text-slate-600 shrink-0" />
              <h3 className="text-sm font-semibold text-slate-900 truncate font-mono">
                {artifact.name}
              </h3>
            </div>
            <div className="text-xs text-slate-500 mt-0.5 flex flex-wrap items-center gap-x-2 font-mono">
              <span className="truncate max-w-md">{artifact.rel_path}</span>
              <span aria-hidden="true">·</span>
              <span>{formatBytes(sizeBytes || artifact.size_bytes)}</span>
            </div>
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleCopyPath}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap"
            >
              {copiedPath ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedPath ? 'Path Copied' : 'Copy Path'}
            </button>
            <button
              type="button"
              onClick={handleCopyContent}
              disabled={!content}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md whitespace-nowrap"
            >
              {copiedContent ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedContent ? 'Copied' : 'Copy Text'}
            </button>
            <button
              type="button"
              onClick={handleDownload}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              Download
            </button>
            <button
              type="button"
              onClick={onClose}
              aria-label="Close artifact inspector"
              className="p-1.5 rounded-md text-slate-500 hover:bg-slate-100 hover:text-slate-900"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto bg-slate-50 p-4">
          {loading ? (
            <div className="py-12 text-center text-xs text-slate-500">
              Loading artifact preview...
            </div>
          ) : error ? (
            <div className="p-3 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800">
              {error}
            </div>
          ) : (
            <>
              <pre className="text-[11px] font-mono leading-relaxed text-slate-800 whitespace-pre overflow-x-auto">
                {content}
              </pre>
              {truncated && (
                <div className="mt-4 pt-3 border-t border-slate-200 flex items-center justify-between gap-3 text-xs text-slate-600">
                  <span>
                    Showing first {formatBytes(content.length)} of {formatBytes(sizeBytes)}. Use
                    Download or inspect locally at <code className="font-mono">{artifact.rel_path}</code>.
                  </span>
                  {limit < 512 * 1024 && (
                    <button
                      type="button"
                      onClick={() => setLimit((prev) => Math.min(512 * 1024, prev * 2))}
                      className="px-3 py-1.5 bg-white border border-slate-300 hover:bg-slate-100 rounded-md text-xs font-medium text-slate-800 whitespace-nowrap"
                    >
                      Load More
                    </button>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
