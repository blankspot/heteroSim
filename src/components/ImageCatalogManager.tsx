import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Database,
  Download,
  GitBranch,
  HardDrive,
  Play,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from 'lucide-react';
import type { ImageCatalogSummary, KernelStoreEntryDto } from '../types';
import { triggerBlobDownload, validatePythonScriptContent } from '../utils/download';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SortableTh } from './SortableTh';
import { KernelCfgModal } from './KernelCfgPanel';
import { useI18n } from '../i18n/I18nContext';
import {
  MAX_OFFLINE_UPLOAD_BYTES,
  formatUploadMb,
  uploadCatalogArchiveRaw,
  type UploadProgress,
} from '../utils/uploadArchive';

const DEFAULT_TARGET_IMAGE = 'lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915';

interface ImageCatalogManagerProps {
  activeCatalogId?: string;
  onUseCatalogInSim: (catalogId: string) => void;
}

export const ImageCatalogManager: React.FC<ImageCatalogManagerProps> = ({
  activeCatalogId,
  onUseCatalogInSim,
}) => {
  const { t } = useI18n();
  const [catalogs, setCatalogs] = useState<ImageCatalogSummary[]>([]);
  const [loadingList, setLoadingList] = useState(false);
  const [listError, setListError] = useState<string | null>(null);

  // Tier-1 CLI helper controls
  const [targetImage, setTargetImage] = useState(DEFAULT_TARGET_IMAGE);
  const [targetArch, setTargetArch] = useState<'gfx942' | 'gfx950'>('gfx942');
  const [packMode, setPackMode] = useState<'curated' | 'full' | 'index'>('curated');
  const [copiedCmd, setCopiedCmd] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [downloadingScript, setDownloadingScript] = useState(false);
  const [copiedScript, setCopiedScript] = useState(false);
  const [scriptNotice, setScriptNotice] = useState<{ kind: 'ok' | 'err'; msg: string } | null>(null);

  // Direct browser upload state
  const [mergeTargetId, setMergeTargetId] = useState<string>('');
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [uploadStatus, setUploadStatus] = useState<{ kind: 'ok' | 'err'; msg: string } | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  // Catalog table sort
  const [catSort, setCatSort] = useState<SortState | null>({ key: 'binaries', dir: 'desc' });

  // KernelStore Inspector state
  const [inspectingId, setInspectingId] = useState<string | null>(null);
  const [inspectLoading, setInspectLoading] = useState(false);
  const [inspectMeta, setInspectMeta] = useState<ImageCatalogSummary | null>(null);
  const [inspectEntries, setInspectEntries] = useState<KernelStoreEntryDto[]>([]);
  const [ksQuery, setKsQuery] = useState('');
  const [ksBinaryFilter, setKsBinaryFilter] = useState<'all' | 'binary' | 'index'>('all');
  const [ksSort, setKsSort] = useState<SortState | null>({ key: 'has_binary', dir: 'desc' });
  const [cfgTarget, setCfgTarget] = useState<{
    coFile: string;
    catalogId?: string;
    kernelFilter?: string;
    arch: string;
  } | null>(null);

  const fetchCatalogs = useCallback(async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const resp = await fetch('/api/image-catalogs');
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      setCatalogs(Array.isArray(data.catalogs) ? data.catalogs : []);
    } catch (err) {
      setListError(err instanceof Error ? err.message : 'Failed to load image catalogs');
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    fetchCatalogs();
  }, [fetchCatalogs]);

  const inspectCatalog = useCallback(async (catalogId: string) => {
    setInspectingId(catalogId);
    setInspectLoading(true);
    try {
      const resp = await fetch(`/api/image-catalogs/${encodeURIComponent(catalogId)}`);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      const loadedEntries: KernelStoreEntryDto[] = Array.isArray(data.entries) ? data.entries : [];
      setInspectMeta(data.catalog ?? null);
      setInspectEntries(loadedEntries);
      setKsBinaryFilter(loadedEntries.some((e) => e.has_binary) ? 'binary' : 'all');
    } catch (err) {
      setUploadStatus({
        kind: 'err',
        msg: err instanceof Error ? err.message : 'Failed to inspect catalog',
      });
    } finally {
      setInspectLoading(false);
    }
  }, []);

  const tier1CliCommand = useMemo(() => {
    const img = targetImage.trim() || DEFAULT_TARGET_IMAGE;
    const outFile =
      packMode === 'index'
        ? `sglang_${targetArch}_index.json`
        : `sglang_${targetArch}_catalog.tar.gz`;
    const budgetFlag = packMode === 'index' ? '' : ' --max-co-mb 256';
    return `python3 hsim_image_ingest.py image-ingest --image ${img} --arch ${targetArch} --pack-mode ${packMode}${budgetFlag} --out ${outFile}`;
  }, [targetImage, targetArch, packMode]);

  const handleCopyCmd = () => {
    navigator.clipboard?.writeText(tier1CliCommand).catch(() => {});
    setCopiedCmd(true);
    window.setTimeout(() => setCopiedCmd(false), 1600);
  };

  const fetchValidatedExtractorScript = useCallback(async () => {
    const resp = await fetch('/api/image-catalogs/download-extractor?format=json', {
      credentials: 'same-origin',
      cache: 'no-store',
    });
    const text = await resp.text();
    let payload: {
      filename?: string;
      content?: string;
      size_bytes?: number;
      lines?: number;
      sha256?: string;
      error?: string;
    };
    try {
      payload = JSON.parse(text);
    } catch {
      throw new Error('Failed to fetch Python script (response was not valid JSON).');
    }
    if (!resp.ok || !payload.content) {
      throw new Error(payload.error || `HTTP ${resp.status}`);
    }
    const check = validatePythonScriptContent(payload.content);
    if (!check.ok) {
      throw new Error(check.reason || 'Downloaded payload failed Python validation.');
    }
    return {
      filename: payload.filename || 'hsim_image_ingest.py',
      content: payload.content,
      sizeBytes: payload.size_bytes ?? check.sizeBytes,
      lines: payload.lines ?? check.lines,
      sha256: payload.sha256 || '',
    };
  }, []);

  const handleDownloadExtractor = async () => {
    setDownloadingScript(true);
    setScriptNotice(null);
    try {
      const script = await fetchValidatedExtractorScript();
      triggerBlobDownload(script.content, script.filename, 'text/x-python;charset=utf-8');
      const kb = (script.sizeBytes / 1024).toFixed(1);
      const shaShort = script.sha256 ? ` · sha256:${script.sha256.slice(0, 10)}` : '';
      setScriptNotice({
        kind: 'ok',
        msg: `Downloaded ${script.filename} (${kb} KB · ${script.lines} lines${shaShort})`,
      });
    } catch (err) {
      setScriptNotice({
        kind: 'err',
        msg: err instanceof Error ? err.message : 'Failed to download hsim_image_ingest.py',
      });
    } finally {
      setDownloadingScript(false);
    }
  };

  const handleCopyExtractor = async () => {
    setScriptNotice(null);
    try {
      const script = await fetchValidatedExtractorScript();
      await navigator.clipboard.writeText(script.content);
      setCopiedScript(true);
      window.setTimeout(() => setCopiedScript(false), 2000);
      setScriptNotice({
        kind: 'ok',
        msg: `Copied ${script.filename} (${script.lines} lines) to clipboard`,
      });
    } catch (err) {
      setScriptNotice({
        kind: 'err',
        msg: err instanceof Error ? err.message : 'Failed to copy Python script',
      });
    }
  };

  const handleUploadFile = async (file: File) => {
    if (file.size > MAX_OFFLINE_UPLOAD_BYTES) {
      setUploadStatus({
        kind: 'err',
        msg: `File "${file.name}" is ${(file.size / (1024 * 1024)).toFixed(1)} MB (limit: 2048 MB).`,
      });
      return;
    }
    setUploading(true);
    setUploadProgress({ loaded: 0, total: file.size, pct: 0, phase: 'uploading' });
    setUploadStatus(null);
    try {
      const { catalog: cat } = await uploadCatalogArchiveRaw(file, {
        mergeIntoCatalogId: mergeTargetId || undefined,
        onProgress: setUploadProgress,
      });
      const drCount = cat.dryrun_pack?.embedded ? (cat.dryrun_pack.files?.length ?? 0) : 0;
      const drNote = drCount > 0 ? `, +${drCount} L3 dry-run JSON` : '';
      setUploadStatus({
        kind: 'ok',
        msg: mergeTargetId
          ? `Merged into "${cat.catalog_id}": ${cat.stats.total_indexed_kernels} indexed kernels (${cat.stats.packed_co_binaries} local .co binaries${drNote}) — active in Simulator.`
          : `Imported catalog "${cat.catalog_id}": ${cat.stats.total_indexed_kernels} indexed kernels, ${cat.stats.packed_co_binaries} local .co binaries${drNote} — active in Simulator.`,
      });
      onUseCatalogInSim(cat.catalog_id);
      await fetchCatalogs();
      await inspectCatalog(cat.catalog_id);
    } catch (err) {
      setUploadStatus({
        kind: 'err',
        msg: err instanceof Error ? err.message : 'Upload failed',
      });
    } finally {
      setUploading(false);
      setUploadProgress(null);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handleDeleteCatalog = async (catalogId: string) => {
    try {
      const resp = await fetch(`/api/image-catalogs/${encodeURIComponent(catalogId)}`, {
        method: 'DELETE',
      });
      if (!resp.ok) {
        const d = await resp.json().catch(() => ({}));
        throw new Error(d.error || `Delete failed (HTTP ${resp.status})`);
      }
      if (inspectingId === catalogId) {
        setInspectingId(null);
        setInspectMeta(null);
        setInspectEntries([]);
      }
      if (mergeTargetId === catalogId) setMergeTargetId('');
      if (activeCatalogId === catalogId) onUseCatalogInSim('');
      await fetchCatalogs();
    } catch (err) {
      setUploadStatus({
        kind: 'err',
        msg: err instanceof Error ? err.message : 'Failed to delete catalog',
      });
    }
  };

  const uploadedCatalogs = useMemo(
    () => catalogs.filter((c) => !c.is_builtin),
    [catalogs]
  );

  const sortedCatalogs = useMemo(() => {
    return sortRows(catalogs, catSort, {
      id: (c) => c.catalog_id,
      arch: (c) => c.gfx_arch,
      framework: (c) => c.framework,
      indexed: (c) => c.stats?.total_indexed_kernels ?? 0,
      binaries: (c) => c.stats?.packed_co_binaries ?? 0,
      registry: (c) => c.stats?.registry_ops_count ?? 0,
    });
  }, [catalogs, catSort]);

  const filteredEntries = useMemo(() => {
    const q = ksQuery.trim().toLowerCase();
    const list = inspectEntries.filter((e) => {
      if (ksBinaryFilter === 'binary' && !e.has_binary) return false;
      if (ksBinaryFilter === 'index' && e.has_binary) return false;
      if (!q) return true;
      return (
        e.filename.toLowerCase().includes(q) ||
        e.role.toLowerCase().includes(q) ||
        e.precision.toLowerCase().includes(q) ||
        e.source.toLowerCase().includes(q) ||
        (e.symbol || '').toLowerCase().includes(q)
      );
    });
    return sortRows(list, ksSort, {
      filename: (e) => e.filename,
      role: (e) => e.role,
      precision: (e) => e.precision,
      tile: (e) => e.tile_m * 1000 + e.tile_n,
      source: (e) => e.source,
      has_binary: (e) => (e.has_binary ? 1 : 0),
      size: (e) => e.size_bytes,
    });
  }, [inspectEntries, ksQuery, ksBinaryFilter, ksSort]);

  const availableInspectBinaryFiles = useMemo(
    () => inspectEntries.filter((e) => e.has_binary).map((e) => e.filename),
    [inspectEntries]
  );

  return (
    <div className="space-y-4">
      {/* Decoupled Offline Image Ingestion & Direct Upload Panel */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Database className="w-4 h-4 text-rose-700" />
              {t(
                'Offline Docker Image Catalog & KernelStore (Direct Upload / Download)',
                '离线 Docker 镜像资产目录与算子库 KernelStore（直传 / 下载）'
              )}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {t(
                'Extract image assets once on your CPU-only Docker host and upload directly here — simulations never block on Docker.',
                '在纯 CPU Docker 主机一次性提取镜像资产包并上传至此，后续所有仿真零阻塞运行。'
              )}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowGuide((v) => !v)}
              aria-expanded={showGuide}
              className={`h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap ${
                showGuide
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
              }`}
            >
              <BookOpen className="w-3.5 h-3.5" />
              {t('Workflow Guide', '使用流程说明')}
              {showGuide ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
            </button>
            <button
              type="button"
              onClick={handleDownloadExtractor}
              disabled={downloadingScript}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              {downloadingScript
                ? t('Downloading...', '下载中...')
                : t('Download hsim_image_ingest.py', '下载 hsim_image_ingest.py')}
            </button>
            <button
              type="button"
              onClick={handleCopyExtractor}
              className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              title={t('Copy full Python script to clipboard', '复制完整 Python 脚本到剪贴板')}
            >
              {copiedScript ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
              {copiedScript ? t('Copied .py', '已复制 .py') : t('Copy .py', '复制 .py')}
            </button>
            <button
              type="button"
              onClick={fetchCatalogs}
              disabled={loadingList}
              className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />
              {t('Refresh', '刷新')}
            </button>
          </div>
        </div>

        {scriptNotice && (
          <div
            className={`px-5 py-2 text-xs border-b flex items-center justify-between gap-2 ${
              scriptNotice.kind === 'ok'
                ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                : 'bg-rose-50 border-rose-200 text-rose-800'
            }`}
          >
            <span className="font-mono text-[11px]">{scriptNotice.msg}</span>
            <button
              type="button"
              onClick={() => setScriptNotice(null)}
              className="text-[11px] underline opacity-75 hover:opacity-100"
            >
              Dismiss
            </button>
          </div>
        )}

        {showGuide && (
          <div className="px-5 py-4 bg-slate-50 border-b border-slate-200 space-y-3 text-xs text-slate-700">
            <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
              <div className="bg-white border border-slate-200 rounded-md p-3 space-y-1">
                <div className="font-semibold text-slate-900">Step 1 · 下载脚本</div>
                <p className="text-[11px] leading-relaxed text-slate-600">
                  点击上方红色按钮下载 <code className="font-mono text-slate-800">hsim_image_ingest.py</code>（纯 Python 标准库，零依赖，无需 GPU）。
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-md p-3 space-y-1">
                <div className="font-semibold text-slate-900">Step 2 · Tier-1 离线入库</div>
                <p className="text-[11px] leading-relaxed text-slate-600">
                  在本地 Docker 主机执行下方左侧命令（每个镜像跑一次），提取框架版本、<code className="font-mono">ServerArgs</code>、核清单与精选 <code className="font-mono">.co</code> 生成 <code className="font-mono">.tar.gz</code>。
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-md p-3 space-y-1">
                <div className="font-semibold text-slate-900">Step 3 · 上传并仿真</div>
                <p className="text-[11px] leading-relaxed text-slate-600">
                  在下方右侧直接上传包，点 <strong>Use in Simulator</strong> 零阻塞仿真；可在 <strong>Inspect</strong> 中检索算子与查看 <code className="font-mono">.co</code> CFG 图。
                </p>
              </div>
              <div className="bg-white border border-slate-200 rounded-md p-3 space-y-1">
                <div className="font-semibold text-slate-900">Step 4 · Tier-2 增量回填</div>
                <p className="text-[11px] leading-relaxed text-slate-600">
                  仿真后在 <strong>L2 Kernel &amp; IO</strong> 下载 <code className="font-mono">missing_kernels.json</code>，本地跑 <code className="font-mono">model-bind</code> 补齐 Triton AOT / 缺失核，切到 <strong>Merge Tier-2</strong> 上传合并。
                </p>
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-md p-3 text-[11px] leading-relaxed text-slate-600">
              <strong className="text-slate-900">Shape 提取与匹配机制：</strong>
              Tier-1 离线提取的是 <code className="font-mono">.co</code> 模板内核的<strong>编译能力标签</strong>（<code className="font-mono">tile_m×tile_n×tile_k</code>、<code className="font-mono">splitK</code>、<code className="font-mono">head_dim</code>、<code className="font-mono">q_seqlen</code>、精度/架构），不依赖运行时 batch；
              真正运行时的算子输入维度由 <strong>L3</strong>（模型结构 + TP/DP/EP 确定静态 <code className="font-mono">N/K/head_dim</code>）与 <strong>L4</strong>（并发与 ISL/OSL/MTP 确定动态 <code className="font-mono">M</code> 与 KV 长度）实时给出，随后在本地 <code className="font-mono">KernelStore</code> 中做 Shape-Aware 选核并按真实维度计算 Grid/Block 与 K-Loop 缩放；仅当遇到强依赖具体 Shape 的 Triton 胶水核时，才由 Tier-2 按导出的 <code className="font-mono">sample_shape</code> 定向编译补齐。（完整文档见 <code className="font-mono">docs/ORCHESTRATOR_USAGE.md</code> 第 5 节）
            </div>
          </div>
        )}

        <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5">
          {/* Left 7 cols: Step 1 local command builder */}
          <div className="lg:col-span-7 space-y-3">
            <div className="text-xs font-semibold text-slate-800">
              {t(
                '1. Run Tier-1 Extractor Locally (No GPU, Zero Host Dependencies)',
                '1. 在本地主机运行 Tier-1 提取器（无需 GPU、零第三方依赖）'
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-12 gap-2.5">
              <div className="sm:col-span-7">
                <label htmlFor="ingest-image-ref" className="block text-[11px] font-medium text-slate-600 mb-1">
                  {t('Target ROCm Docker Image', '目标 ROCm Docker 镜像')}
                </label>
                <input
                  id="ingest-image-ref"
                  type="text"
                  value={targetImage}
                  onChange={(e) => setTargetImage(e.target.value)}
                  className="w-full h-8 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                />
              </div>
              <div className="sm:col-span-2">
                <label htmlFor="ingest-arch" className="block text-[11px] font-medium text-slate-600 mb-1">
                  {t('Arch', '目标架构')}
                </label>
                <select
                  id="ingest-arch"
                  value={targetArch}
                  onChange={(e) => setTargetArch(e.target.value as 'gfx942' | 'gfx950')}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="gfx942">gfx942</option>
                  <option value="gfx950">gfx950</option>
                </select>
              </div>
              <div className="sm:col-span-3">
                <label htmlFor="ingest-mode" className="block text-[11px] font-medium text-slate-600 mb-1">
                  {t('Pack Mode', '打包模式')}
                </label>
                <select
                  id="ingest-mode"
                  value={packMode}
                  onChange={(e) => setPackMode(e.target.value as 'curated' | 'full' | 'index')}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
                >
                  <option value="curated">curated (.co)</option>
                  <option value="full">full (all .co)</option>
                  <option value="index">index (JSON)</option>
                </select>
              </div>
            </div>

            <div className="relative bg-slate-900 text-slate-100 rounded-md p-3 pr-20 font-mono text-[11px] leading-relaxed overflow-x-auto">
              <code>{tier1CliCommand}</code>
              <button
                type="button"
                onClick={handleCopyCmd}
                className="absolute top-2 right-2 h-7 px-2 inline-flex items-center gap-1 text-[11px] font-sans font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded border border-slate-700"
              >
                {copiedCmd ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                {copiedCmd ? t('Copied', '已复制') : t('Copy', '复制')}
              </button>
            </div>
            <p className="text-[11px] text-slate-500">
              {t(
                'Extracts image digest, SGLang/ROCm/AITER versions, ServerArgs defaults, sglang.kernels inventory, and all .co/.so symbols.',
                '自动提取镜像摘要、SGLang/ROCm/AITER 版本、ServerArgs 默认值、sglang.kernels 清单及对应架构全部 .co/.so 算子符号。'
              )}
            </p>
          </div>

          {/* Right 5 cols: Step 2 direct browser upload */}
          <div className="lg:col-span-5 space-y-2.5 flex flex-col">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-800">
                {t('2. Upload Catalog / Tier-2 Pack', '2. 上传离线资产包 / Tier-2 增量包')}
              </span>
              <select
                aria-label="Upload target mode"
                value={mergeTargetId}
                onChange={(e) => setMergeTargetId(e.target.value)}
                className="h-7 px-2 text-[11px] font-mono bg-white border border-slate-300 rounded text-slate-700 max-w-[195px]"
              >
                <option value="">{t('New Catalog (Tier-1)', '新建目录 (Tier-1)')}</option>
                {uploadedCatalogs.map((c) => (
                  <option key={c.catalog_id} value={c.catalog_id}>
                    Merge Tier-2 into: {c.catalog_id}
                  </option>
                ))}
              </select>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragOver(true);
              }}
              onDragLeave={() => setDragOver(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragOver(false);
                const f = e.dataTransfer.files?.[0];
                if (f) void handleUploadFile(f);
              }}
              onClick={() => !uploading && fileInputRef.current?.click()}
              className={`flex-1 min-h-[108px] border-2 border-dashed rounded-md p-4 flex flex-col items-center justify-center text-center cursor-pointer transition-colors ${
                dragOver
                  ? 'border-rose-600 bg-rose-50/50'
                  : 'border-slate-300 bg-slate-50/60 hover:border-slate-400 hover:bg-slate-50'
              }`}
            >
              <Upload className="w-5 h-5 text-slate-500 mb-1.5" />
              <div className="text-xs font-medium text-slate-800">
                {uploading ? 'Validating & unpacking safely...' : 'Drop .tar.gz / .zip / .json or click to upload'}
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {t(
                  'Max 2 GB · streaming upload · supports image catalog & dryrun_pack (.json, .co, .hsaco, .htr)',
                  '最大 2 GB · 流式直传 · 支持镜像资产包与 dryrun_pack (.json, .co, .hsaco, .htr)'
                )}
              </div>
              <input
                ref={fileInputRef}
                type="file"
                accept=".tar.gz,.tgz,.tar,.zip,.json"
                aria-label="Upload image catalog archive or JSON"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) void handleUploadFile(f);
                }}
              />
            </div>

            {uploading && uploadProgress && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
                  <span>
                    {uploadProgress.phase === 'unpacking'
                      ? t('Validating & unpacking offline bundle...', '正在安全校验并解包离线资产...')
                      : `${formatUploadMb(uploadProgress.loaded)} / ${formatUploadMb(uploadProgress.total)} (${uploadProgress.pct}%)`}
                  </span>
                  <span>{uploadProgress.pct}%</span>
                </div>
                <div className="h-1.5 w-full bg-slate-200 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-rose-700 transition-all duration-150"
                    style={{ width: `${uploadProgress.pct}%` }}
                  />
                </div>
              </div>
            )}

            {uploadStatus && (
              <div
                role="status"
                className={`px-3 py-2 rounded-md text-xs border ${
                  uploadStatus.kind === 'ok'
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
                    : 'bg-rose-50 border-rose-200 text-rose-900'
                }`}
              >
                {uploadStatus.msg}
              </div>
            )}
          </div>
        </div>

        {/* Ingested Image Catalogs Table */}
        <div className="border-t border-slate-200">
          <div className="px-5 py-2.5 bg-slate-50 border-b border-slate-200 flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-800">
              Available Image Catalogs ({catalogs.length})
            </span>
            <span className="font-mono text-[11px] text-slate-500">
              Active in Simulator:{' '}
              <strong className="text-slate-900">{activeCatalogId || 'builtin'}</strong>
            </span>
          </div>

          {listError ? (
            <div className="p-4 text-xs text-rose-700">{listError}</div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-white border-b border-slate-200 text-slate-500">
                  <tr>
                    <SortableTh label="Catalog ID / Image Ref" sortKey="id" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-4" />
                    <SortableTh label="Arch" sortKey="arch" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="Framework / Versions" sortKey="framework" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="Indexed Ops" sortKey="indexed" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                    <SortableTh label="Local .co" sortKey="binaries" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                    <SortableTh label="Registry Ops" sortKey="registry" sort={catSort} onSort={(k, d) => setCatSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-3" />
                    <th className="py-2 px-4 font-medium text-right">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {sortedCatalogs.map((cat) => {
                    const isSelected = (activeCatalogId || 'builtin') === cat.catalog_id;
                    const isInspected = inspectingId === cat.catalog_id;
                    const verSummary = cat.versions
                      ? Object.entries(cat.versions)
                          .slice(0, 3)
                          .map(([k, v]) => `${k}=${v}`)
                          .join(' · ')
                      : '';
                    return (
                      <tr
                        key={cat.catalog_id}
                        className={isSelected ? 'bg-rose-50/40' : 'hover:bg-slate-50/70'}
                      >
                        <td className="py-2.5 px-4 max-w-[320px]">
                          <div className="font-mono font-semibold text-slate-900 truncate flex items-center gap-1.5">
                            <span>{cat.catalog_id}</span>
                            {cat.is_builtin && (
                              <span className="px-1.5 py-0.5 text-[10px] font-sans font-medium bg-slate-100 text-slate-600 rounded">
                                built-in
                              </span>
                            )}
                            {isSelected && (
                              <span className="px-1.5 py-0.5 text-[10px] font-sans font-medium bg-rose-100 text-rose-800 rounded">
                                active
                              </span>
                            )}
                          </div>
                          <div className="text-[11px] font-mono text-slate-500 truncate mt-0.5" title={cat.image_ref}>
                            {cat.image_ref}
                          </div>
                        </td>
                        <td className="py-2.5 px-3 font-mono text-slate-700 whitespace-nowrap">
                          {cat.gfx_arch}
                        </td>
                        <td className="py-2.5 px-3">
                          <div className="font-medium text-slate-800">{cat.framework}</div>
                          {verSummary && (
                            <div className="text-[10px] font-mono text-slate-500 truncate max-w-[200px]">
                              {verSummary}
                            </div>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-900">
                          {cat.stats?.total_indexed_kernels ?? 0}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums">
                          <span className="font-semibold text-slate-900">
                            {cat.stats?.packed_co_binaries ?? 0}
                          </span>
                          {cat.stats?.packed_co_mb > 0 && (
                            <span className="text-[10px] text-slate-500 ml-1">
                              ({cat.stats.packed_co_mb}MB)
                            </span>
                          )}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono tabular-nums text-slate-600">
                          {cat.stats?.registry_ops_count ?? 0}
                        </td>
                        <td className="py-2.5 px-4 text-right whitespace-nowrap">
                          <div className="inline-flex items-center gap-1.5">
                            <button
                              type="button"
                              onClick={() => inspectCatalog(cat.catalog_id)}
                              className={`h-7 px-2.5 text-[11px] font-medium rounded border transition-colors ${
                                isInspected
                                  ? 'bg-slate-900 text-white border-slate-900'
                                  : 'bg-white text-slate-700 border-slate-300 hover:bg-slate-50'
                              }`}
                            >
                              Inspect
                            </button>
                            <button
                              type="button"
                              onClick={() => onUseCatalogInSim(cat.is_builtin ? '' : cat.catalog_id)}
                              className="h-7 px-2.5 text-[11px] font-medium text-white bg-rose-700 hover:bg-rose-800 rounded inline-flex items-center gap-1 transition-colors"
                            >
                              <Play className="w-3 h-3" />
                              Use in Simulator
                            </button>
                            {!cat.is_builtin && (
                              <button
                                type="button"
                                aria-label={`Delete catalog ${cat.catalog_id}`}
                                onClick={() => handleDeleteCatalog(cat.catalog_id)}
                                className="h-7 w-7 inline-flex items-center justify-center text-slate-500 hover:text-rose-700 hover:bg-rose-50 rounded border border-slate-200 transition-colors"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </section>

      {/* KernelStore Entries Inspector (Shown when a catalog is inspected) */}
      {inspectingId && (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
                <HardDrive className="w-4 h-4 text-slate-700" />
                KernelStore Inspector: <span className="font-mono text-rose-700">{inspectingId}</span>
              </h3>
              {inspectMeta && (
                <p className="text-[11px] font-mono text-slate-500 mt-0.5 tabular-nums">
                  {inspectMeta.image_ref} · {inspectEntries.length} total entries ·{' '}
                  {inspectEntries.filter((e) => e.has_binary).length} local .co binaries
                  {typeof inspectMeta.stats?.dwarf_enabled_co === 'number' &&
                    ` · ${inspectMeta.stats.dwarf_enabled_co} with DWARF`}
                </p>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
                <input
                  type="search"
                  aria-label="Filter KernelStore entries"
                  value={ksQuery}
                  onChange={(e) => setKsQuery(e.target.value)}
                  placeholder="Filter role, filename, precision..."
                  className="h-8 pl-8 pr-3 text-xs bg-white border border-slate-300 rounded-md w-56"
                />
              </div>
              <div className="flex items-center bg-slate-100 p-0.5 rounded-md">
                {(['binary', 'all', 'index'] as const).map((mode) => {
                  const cnt =
                    mode === 'all'
                      ? inspectEntries.length
                      : mode === 'binary'
                        ? inspectEntries.filter((e) => e.has_binary).length
                        : inspectEntries.filter((e) => !e.has_binary).length;
                  return (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => setKsBinaryFilter(mode)}
                      className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors tabular-nums ${
                        ksBinaryFilter === mode
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {mode === 'all'
                        ? `All (${cnt})`
                        : mode === 'binary'
                          ? `Local .co (${cnt})`
                          : `Index-Only (${cnt})`}
                    </button>
                  );
                })}
              </div>
              {inspectEntries.some((e) => e.has_binary && e.role === 'mori_comm') && (
                <button
                  type="button"
                  onClick={() => {
                    setKsBinaryFilter('binary');
                    setKsQuery((prev) => (prev === 'mori_comm' ? '' : 'mori_comm'));
                  }}
                  className={`h-8 px-2.5 text-[11px] font-medium rounded-md border transition-colors whitespace-nowrap tabular-nums ${
                    ksQuery === 'mori_comm' && ksBinaryFilter === 'binary'
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-emerald-50 text-emerald-800 border-emerald-200 hover:bg-emerald-100'
                  }`}
                >
                  MORI / EP .co ({inspectEntries.filter((e) => e.has_binary && e.role === 'mori_comm').length})
                </button>
              )}
              <button
                type="button"
                onClick={() => setInspectingId(null)}
                className="h-8 px-2.5 text-xs text-slate-600 hover:text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md"
              >
                Close
              </button>
            </div>
          </div>

          {/* S0 Communication Stack Inventory (MORI-EP / DeepEP / MegaMoE / Custom AR / rocSHMEM) */}
          {inspectMeta?.comm_inventory && inspectMeta.comm_inventory.components.length > 0 && (
            <div className="border-b border-slate-200 bg-slate-50/60 px-5 py-3.5 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="font-semibold text-slate-800">
                  S0 Communication Stack Inventory
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {inspectMeta.comm_inventory.components.filter((c) => c.form !== 'absent').length}/
                  {inspectMeta.comm_inventory.components.length} detected
                  {inspectMeta.comm_inventory.init_params?.recommended_transport
                    ? ` · transport=${inspectMeta.comm_inventory.init_params.recommended_transport}`
                    : ''}
                  {inspectMeta.comm_inventory.init_params?.mori_shmem_static_heap_gb
                    ? ` · shmem=${inspectMeta.comm_inventory.init_params.mori_shmem_static_heap_gb}GB`
                    : ''}
                </div>
              </div>
              <div className="overflow-x-auto bg-white border border-slate-200 rounded-md">
                <table className="w-full text-left border-collapse text-[11px]">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                    <tr>
                      <th className="py-1.5 px-3 font-medium">Component</th>
                      <th className="py-1.5 px-3 font-medium">Form</th>
                      <th className="py-1.5 px-3 font-medium">Version / Commit</th>
                      <th className="py-1.5 px-3 font-medium">Transports</th>
                      <th className="py-1.5 px-3 font-medium">Extract Method</th>
                      <th className="py-1.5 px-3 font-medium">Confidence</th>
                      <th className="py-1.5 px-3 font-medium text-right">API Hits</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono">
                    {inspectMeta.comm_inventory.components.map((comp) => {
                      const isPresent = comp.form !== 'absent';
                      return (
                        <tr key={comp.component} className={isPresent ? '' : 'opacity-55'}>
                          <td className="py-1.5 px-3 font-semibold text-slate-900 whitespace-nowrap">
                            {comp.component}
                          </td>
                          <td className="py-1.5 px-3 text-slate-700 whitespace-nowrap">{comp.form}</td>
                          <td className="py-1.5 px-3 text-slate-600 max-w-[160px] truncate" title={comp.version_or_commit}>
                            {comp.version_or_commit || '—'}
                          </td>
                          <td className="py-1.5 px-3 text-slate-700 whitespace-nowrap">
                            {comp.transports.length > 0 ? comp.transports.join(', ') : '—'}
                          </td>
                          <td className="py-1.5 px-3 text-slate-600 whitespace-nowrap">
                            {comp.extract_method}
                          </td>
                          <td className="py-1.5 px-3 font-sans whitespace-nowrap">
                            <span
                              className={`text-[11px] font-medium ${
                                isPresent
                                  ? comp.confidence === 'high'
                                    ? 'text-emerald-700'
                                    : 'text-amber-700'
                                  : 'text-slate-400'
                              }`}
                            >
                              {isPresent ? comp.confidence : 'absent'}
                            </span>
                          </td>
                          <td className="py-1.5 px-3 text-right tabular-nums text-slate-700">
                            {comp.api_hits.length}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Ingest Forensic Diagnostics (MORI Dispatch/Combine & MegaMoE Audit) */}
          {inspectMeta?.ingest_diagnostics && (
            <details className="border-b border-slate-200 bg-amber-50/40 px-5 py-3 text-xs">
              <summary className="cursor-pointer font-semibold text-slate-800 select-none flex items-center justify-between gap-2">
                <span>
                  {t(
                    'Ingest Forensic Diagnostics (MORI Dispatch/Combine & MegaMoE / FlyDSL Audit)',
                    '镜像提取诊断日志（MORI Dispatch/Combine & MegaMoE / FlyDSL 核查结果）'
                  )}
                </span>
                <span className="text-[11px] font-mono text-slate-500">
                  {inspectMeta.extractor_version ? `v${inspectMeta.extractor_version}` : ''}
                </span>
              </summary>
              <div className="mt-2.5 space-y-2 font-mono text-[11px] text-slate-700">
                {Array.isArray(inspectMeta.ingest_diagnostics.verdict) &&
                  inspectMeta.ingest_diagnostics.verdict.length > 0 && (
                    <div className="bg-white border border-amber-200 rounded p-2.5 space-y-1">
                      {inspectMeta.ingest_diagnostics.verdict.map((line, i) => (
                        <div key={i} className="text-slate-900">
                          • {line}
                        </div>
                      ))}
                    </div>
                  )}
                <pre className="bg-slate-900 text-slate-100 rounded p-2.5 overflow-x-auto max-h-64 text-[10px] leading-relaxed">
                  {JSON.stringify(inspectMeta.ingest_diagnostics, null, 2)}
                </pre>
              </div>
            </details>
          )}

          {inspectLoading ? (
            <div className="p-8 text-center text-xs text-slate-500">Loading KernelStore entries...</div>
          ) : (
            <div className="max-h-80 overflow-y-auto overflow-x-auto">
              <table className="w-full text-left border-collapse text-xs">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 sticky top-0 z-10">
                  <tr>
                    <SortableTh label="Kernel / Symbol" sortKey="filename" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-4" />
                    <SortableTh label="Role" sortKey="role" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="Prec" sortKey="precision" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="Tile" sortKey="tile" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="desc" className="py-2 px-3" />
                    <SortableTh label="Source" sortKey="source" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3" />
                    <SortableTh label="Status" sortKey="has_binary" sort={ksSort} onSort={(k, d) => setKsSort((p) => toggleSort(p, k, d))} defaultDir="desc" className="py-2 px-3" />
                    <th className="py-2 px-4 font-medium text-right">CFG</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                  {filteredEntries.slice(0, 200).map((entry) => (
                    <tr key={entry.id} className="hover:bg-slate-50/70">
                      <td className="py-1.5 px-4 text-slate-900 max-w-[340px] truncate" title={entry.filename}>
                        {entry.filename}
                      </td>
                      <td className="py-1.5 px-3 text-slate-700">{entry.role}</td>
                      <td className="py-1.5 px-3 text-slate-600">{entry.precision}</td>
                      <td className="py-1.5 px-3 text-slate-600">
                        {entry.tile_m > 0 ? `${entry.tile_m}x${entry.tile_n}${entry.split_k ? ' splitK' : ''}` : '—'}
                      </td>
                      <td className="py-1.5 px-3 text-slate-600">{entry.source}</td>
                      <td className="py-1.5 px-3 font-sans">
                        {entry.has_binary ? (
                          <span className="px-1.5 py-0.5 text-[10px] font-medium bg-emerald-50 text-emerald-800 border border-emerald-200 rounded">
                            Local .co
                          </span>
                        ) : (
                          <span className="px-1.5 py-0.5 text-[10px] font-medium bg-amber-50 text-amber-800 border border-amber-200 rounded">
                            Index-only
                          </span>
                        )}
                      </td>
                      <td className="py-1.5 px-4 text-right font-sans">
                        {entry.has_binary ? (
                          <button
                            type="button"
                            onClick={() =>
                              setCfgTarget({
                                coFile: entry.filename,
                                catalogId: inspectingId === 'builtin' ? undefined : inspectingId,
                                kernelFilter: entry.symbol || undefined,
                                arch: entry.arch.includes('950') ? 'mi355x' : 'mi300x',
                              })
                            }
                            className="h-6 px-2 text-[11px] font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded inline-flex items-center gap-1"
                          >
                            <GitBranch className="w-3 h-3" />
                            CFG
                          </button>
                        ) : (
                          <span className="text-slate-400">—</span>
                        )}
                      </td>
                    </tr>
                  ))}
                  {filteredEntries.length === 0 && (
                    <tr>
                      <td colSpan={7} className="py-6 text-center font-sans text-xs text-slate-500">
                        No kernels match the current filter.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      {cfgTarget && (
        <KernelCfgModal
          open={Boolean(cfgTarget)}
          onClose={() => setCfgTarget(null)}
          coFile={cfgTarget.coFile}
          catalogId={cfgTarget.catalogId}
          kernelFilter={cfgTarget.kernelFilter}
          availableCoFiles={
            availableInspectBinaryFiles.length > 0 ? availableInspectBinaryFiles : [cfgTarget.coFile]
          }
          arch={cfgTarget.arch}
        />
      )}
    </div>
  );
};
