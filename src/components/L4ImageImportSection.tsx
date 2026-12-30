import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpCircle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Loader2,
  RefreshCw,
  Upload,
  Wrench,
} from 'lucide-react';
import type {
  ImageCatalogSummary,
  ImageCatalogV2Summary,
  ImagePreflightReport,
  SimulationRequest,
} from '../types';
import { triggerBlobDownload } from '../utils/download';
import { DEFAULT_ROCM_IMAGE_REF } from '../utils/imagePreflight';
import {
  formatUploadMb,
  uploadCatalogArchiveRaw,
  type UploadProgress,
} from '../utils/uploadArchive';

interface L4ImageImportSectionProps {
  config: SimulationRequest;
  imageCatalogs: ImageCatalogSummary[];
  activeCatalogId: string;
  targetArch: string;
  binaryMode: 'cycle' | 'fast';
  disabled?: boolean;
  preflightReport: ImagePreflightReport | null;
  preflightLoading: boolean;
  allowMissingOpsConfirmed: boolean;
  expandTier2Signal: number;
  focusSignal?: number;
  onSelectCatalog: (catalogId: string, matchedProfileId?: string | null) => void;
  onRefreshCatalogs: () => void;
  onRefreshPreflight: () => void;
  onToggleAllowMissingOps: (allowed: boolean) => void;
  onSwitchToFast?: () => void;
}

export const L4ImageImportSection: React.FC<L4ImageImportSectionProps> = ({
  config,
  imageCatalogs,
  activeCatalogId,
  targetArch,
  binaryMode,
  disabled = false,
  preflightReport,
  preflightLoading,
  allowMissingOpsConfirmed,
  expandTier2Signal,
  focusSignal = 0,
  onSelectCatalog,
  onRefreshCatalogs,
  onRefreshPreflight,
  onToggleAllowMissingOps,
  onSwitchToFast,
}) => {
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [uploadMsg, setUploadMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [upgradingV2, setUpgradingV2] = useState(false);
  const [upgradeMsg, setUpgradeMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [showTier1Cmd, setShowTier1Cmd] = useState(false);
  const [tier1Framework, setTier1Framework] = useState<'auto' | 'sglang' | 'vllm'>('auto');
  const [tier1GpuBackend, setTier1GpuBackend] = useState<'auto' | 'amdgcn' | 'cuda'>('auto');
  const [showTier2Wizard, setShowTier2Wizard] = useState(false);
  const [copiedTier1, setCopiedTier1] = useState(false);
  const [copiedTier2, setCopiedTier2] = useState(false);
  const sectionRef = useRef<HTMLDivElement | null>(null);
  const tier1FileRef = useRef<HTMLInputElement | null>(null);
  const tier2FileRef = useRef<HTMLInputElement | null>(null);
  const tier2BoxRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (expandTier2Signal > 0) {
      setShowTier2Wizard(true);
      window.setTimeout(() => {
        tier2BoxRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 60);
    }
  }, [expandTier2Signal]);

  useEffect(() => {
    if (focusSignal > 0) {
      window.setTimeout(() => {
        sectionRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      }, 60);
    }
  }, [focusSignal]);

  const userCatalogs = imageCatalogs.filter((c) => !c.is_builtin);
  const activeCatalog = userCatalogs.find((c) => c.catalog_id === activeCatalogId) ?? null;
  const activeIsV2 = activeCatalog?.schema === 'hsim.image_catalog.v2';
  const activeV2Summary: ImageCatalogV2Summary | null = activeCatalog?.v2_summary ?? null;
  const effArch = targetArch.toLowerCase().includes('950') || targetArch.toLowerCase().includes('355') || targetArch.toLowerCase().includes('350')
    ? 'gfx950'
    : 'gfx942';

  useEffect(() => {
    setUpgradeMsg(null);
  }, [activeCatalogId]);

  const handleUpgradeToV2 = async () => {
    if (!activeCatalog || upgradingV2 || disabled) return;
    setUpgradingV2(true);
    setUpgradeMsg(null);
    try {
      const bodyPayload: Record<string, string> = {};
      if (config.sglang_src?.trim()) {
        bodyPayload.sglang_src = config.sglang_src.trim();
      }
      const resp = await fetch(
        `/api/image-catalogs/${encodeURIComponent(activeCatalog.catalog_id)}/upgrade-v2`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(bodyPayload),
        }
      );
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        const msg =
          typeof data?.error === 'string'
            ? data.error
            : `补全镜像语义信息失败 (HTTP ${resp.status})`;
        setUpgradeMsg({ ok: false, text: msg });
        return;
      }
      const domains = data?.catalog?.v2_summary?.domains_populated;
      setUpgradeMsg({
        ok: true,
        text: `已补全「${activeCatalog.catalog_id}」的镜像语义信息${
          typeof domains === 'number' ? `（已填充 ${domains}/6 个语义域）` : ''
        }。`,
      });
      onRefreshCatalogs();
      onRefreshPreflight();
    } catch (err) {
      setUpgradeMsg({
        ok: false,
        text: err instanceof Error ? err.message : '补全镜像语义信息失败',
      });
    } finally {
      setUpgradingV2(false);
    }
  };
  // L4 workload is the default parameter source for the extractor; manual CLI flags win.
  const l4Workload = Object.fromEntries(
    Object.entries({
      model: config.model,
      gpu: config.gpu,
      parallel: config.parallel,
      concurrencies: config.concurrencies.length > 0 ? config.concurrencies : undefined,
      isl: config.isl,
      osl: config.osl,
      num_requests: config.num_requests > 0 ? config.num_requests : undefined,
      mtp_k: config.mtp_k > 0 ? config.mtp_k : undefined,
      mtp_alpha: config.mtp_k > 0 ? config.mtp_alpha : undefined,
      workload_mode: config.workload_mode,
      qps: config.workload_mode === 'open-loop' ? config.qps : undefined,
      launch_cmd: config.launch_cmd.trim() || undefined,
    }).filter(([, v]) => v !== undefined)
  );
  const downloadL4Workload = () => {
    triggerBlobDownload(
      JSON.stringify(l4Workload, null, 2) + '\n',
      'l4_workload.json',
      'application/json;charset=utf-8'
    );
  };
  const tier1Flags = [
    `--image ${DEFAULT_ROCM_IMAGE_REF}`,
    `--from-l4 l4_workload.json`,
    `--arch ${effArch}`,
    tier1Framework !== 'auto' ? `--framework ${tier1Framework}` : '',
    tier1GpuBackend !== 'auto' ? `--gpu-backend ${tier1GpuBackend}` : '',
    `--pack-mode curated`,
    `--max-co-mb 512`,
    `--out ${tier1Framework === 'auto' ? 'sglang' : tier1Framework}_${effArch}_catalog.tar.gz`,
  ].filter(Boolean);
  const tier1Cmd = `python3 hsim_image_ingest.py image-ingest ${tier1Flags.join(' ')}`;

  const uploadArchive = async (file: File, mergeTargetId?: string) => {
    setUploading(true);
    setUploadProgress({ loaded: 0, total: file.size, pct: 0, phase: 'uploading' });
    setUploadMsg(null);
    try {
      const { catalog: cat } = await uploadCatalogArchiveRaw(file, {
        mergeIntoCatalogId: mergeTargetId,
        onProgress: setUploadProgress,
      });
      onRefreshCatalogs();
      if (cat?.catalog_id) {
        onSelectCatalog(cat.catalog_id);
      }
      onRefreshPreflight();
      const drCount = cat?.dryrun_pack?.embedded ? (cat.dryrun_pack.files?.length ?? 0) : 0;
      const drSuffixEn = drCount > 0 ? `, +${drCount} L3 dry-run JSON` : '';
      const drSuffixZh = drCount > 0 ? `，含 ${drCount} 个 L3 框架探针 JSON` : '';
      setUploadMsg({
        ok: true,
        text: mergeTargetId
          ? `已将二次提取增量包合并至「${cat?.catalog_id ?? mergeTargetId}」（共 ${cat?.stats?.packed_co_binaries ?? 0} 个本地 .co${drSuffixZh}）。`
          : `已导入镜像资产「${cat?.catalog_id ?? file.name}」（含 ${cat?.stats?.packed_co_binaries ?? 0} 个本地 .co${drSuffixZh}）。`,
      });
    } catch (err) {
      setUploadMsg({
        ok: false,
        text: err instanceof Error ? err.message : '上传失败',
      });
    } finally {
      setUploading(false);
      setUploadProgress(null);
    }
  };

  const missingOps = preflightReport?.missing_ops ?? [];
  const hasMissing = Boolean(activeCatalogId) && missingOps.length > 0;

  return (
    <div
      ref={sectionRef}
      data-testid="l4-image-import-section"
      className="border border-slate-200 rounded-md p-4 bg-slate-50/70 space-y-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-xs font-semibold text-slate-900">
            {'离线 Docker 镜像导入与算子覆盖校验'}
          </h3>
          <p className="text-[11px] text-slate-500 mt-0.5">
            {'导入或选择镜像后，「公开基准配置文件」将默认自动与镜像框架及架构保持一致；大于 30 MB 自动按 30 MB 分片上传（最大 2 GB）。'}
          </p>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <input
            ref={tier1FileRef}
            type="file"
            accept=".tar.gz,.tgz,.zip,.json,.co,.hsaco,.htr,.htrb"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void uploadArchive(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={uploading || disabled}
            onClick={() => tier1FileRef.current?.click()}
            className="h-8 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md whitespace-nowrap"
          >
            <Upload className="w-3.5 h-3.5" />
            {uploading ? '导入中...' : '导入镜像包'}
          </button>
          <button
            type="button"
            data-testid="l4-export-workload-btn"
            onClick={downloadL4Workload}
            title={'导出当前 L4 负载为 l4_workload.json（镜像提取的默认参数）'}
            className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded-md whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            {'L4 负载'}
          </button>
          <a
            href="/api/image-catalogs/download-extractor"
            className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded-md whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            {'提取脚本'}
          </a>
          <button
            type="button"
            onClick={() => setShowTier1Cmd((v) => !v)}
            className="h-8 px-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 hover:bg-slate-100 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
          >
            {showTier1Cmd ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            {'命令'}
          </button>
        </div>
      </div>

      {/* Image Catalog Selector */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
        <div className="md:col-span-8">
          <label htmlFor="l4-image-catalog-select" className="sr-only">
            {'已导入的 Docker 镜像资产'}
          </label>
          <select
            id="l4-image-catalog-select"
            data-testid="l4-image-catalog-select"
            disabled={disabled}
            value={activeCatalogId}
            onChange={(e) => onSelectCatalog(e.target.value)}
            className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/15 disabled:opacity-60"
          >
            <option value="">
              {'-- 未导入离线 Docker 镜像（Cycle 模式需先导入）--'}
            </option>
            {userCatalogs.map((c) => (
              <option key={c.catalog_id} value={c.catalog_id}>
                [{c.schema === 'hsim.image_catalog.v2' ? '完整包' : '基础包'}] {c.catalog_id} · {c.gfx_arch} · {c.stats?.packed_co_binaries ?? 0} .co ({c.image_ref})
              </option>
            ))}
          </select>
        </div>

        <div className="md:col-span-4 flex flex-wrap items-center justify-between md:justify-end gap-1.5 text-[11px] text-slate-600">
          {activeCatalog ? (
            <>
              <span
                data-testid="l4-catalog-schema-badge"
                className={`px-1.5 py-0.5 rounded text-[10px] font-medium border shrink-0 ${
                  activeIsV2
                    ? 'bg-emerald-50 text-emerald-800 border-emerald-200'
                    : 'bg-amber-50 text-amber-800 border-amber-200'
                }`}
              >
                {activeIsV2 ? '完整语义包' : '基础包'}
              </span>
              {!activeIsV2 && (
                <button
                  type="button"
                  data-testid="l4-upgrade-v2-btn"
                  disabled={upgradingV2 || disabled}
                  onClick={() => void handleUpgradeToV2()}
                  className="h-6 px-2 inline-flex items-center gap-1 text-[10px] font-medium text-amber-950 bg-amber-100 hover:bg-amber-200 disabled:opacity-50 border border-amber-300 rounded whitespace-nowrap shrink-0"
                >
                  {upgradingV2 ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <ArrowUpCircle className="w-3 h-3" />
                  )}
                  {upgradingV2 ? '补全中...' : '补全语义信息'}
                </button>
              )}
              <span className="font-mono tabular-nums truncate">
                {activeCatalog.framework} · {activeCatalog.gfx_arch} · {activeCatalog.stats?.packed_co_binaries ?? 0} .co
              </span>
            </>
          ) : (
            <span className="text-amber-700 font-medium">
              {'未导入镜像'}
            </span>
          )}
          <button
            type="button"
            onClick={() => {
              onRefreshCatalogs();
              onRefreshPreflight();
            }}
            title={'刷新镜像列表与算子覆盖校验'}
            className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-white rounded border border-transparent hover:border-slate-200"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${preflightLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Upgrade-to-v2 feedback banner */}
      {upgradeMsg && (
        <div
          data-testid="l4-upgrade-v2-msg"
          className={`text-xs px-3 py-2 rounded-md border ${
            upgradeMsg.ok
              ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
              : 'bg-rose-50 border-rose-200 text-rose-900'
          }`}
        >
          {upgradeMsg.text}
        </div>
      )}

      {/* 6-Domain image_catalog v2 Coverage Strip */}
      {activeCatalog && activeV2Summary && (
        <div
          data-testid="l4-v2-coverage-strip"
          className="p-2.5 bg-white border border-slate-200 rounded-md space-y-2"
        >
          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
            <span className="font-semibold text-slate-800">
              {'image_catalog v2 六域覆盖摘要'}
            </span>
            <span className="font-mono text-[10px] text-slate-500 tabular-nums">
              {activeV2Summary.domains_populated}/6 域已填充
              {activeV2Summary.gpu_backend ? ` · ${activeV2Summary.gpu_backend}` : ''}
              {activeV2Summary.extraction_disclosures?.count
                ? ` · ${activeV2Summary.extraction_disclosures.count} disclosures`
                : ''}
            </span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-1.5 text-[10px]">
            {[
              {
                label: 'Memory Regions',
                present: activeV2Summary.memory_topology.present,
                detail: `${activeV2Summary.memory_topology.regions_count} regions`,
              },
              {
                label: 'Comm/SDMA',
                present: activeV2Summary.comm_micro_mechanisms.present,
                detail: activeV2Summary.comm_micro_mechanisms.present
                  ? activeV2Summary.comm_micro_mechanisms.sdma_enabled_default
                    ? `SDMA×${activeV2Summary.comm_micro_mechanisms.sdma_engines_per_gpu ?? '?'}`
                    : 'ready'
                  : 'missing',
              },
              {
                label: 'Stream DAG',
                present: activeV2Summary.stream_event_graph.present,
                detail: activeV2Summary.stream_event_graph.present
                  ? `${activeV2Summary.stream_event_graph.streams_count}s/${activeV2Summary.stream_event_graph.nodes_count}n${
                      activeV2Summary.stream_event_graph.dag_acyclic ? ' ✓' : ' !'
                    }`
                  : 'missing',
              },
              {
                label: 'Geometry',
                present: activeV2Summary.kernel_geometry_v2.present,
                detail: `${activeV2Summary.kernel_geometry_v2.count} ops`,
              },
              {
                label: 'Mem Patterns',
                present: activeV2Summary.memory_patterns.present,
                detail: `${activeV2Summary.memory_patterns.count} ops`,
              },
              {
                label: 'Capture Buckets',
                present: activeV2Summary.graph_capture_and_jit.present,
                detail: activeV2Summary.graph_capture_and_jit.present
                  ? `${activeV2Summary.graph_capture_and_jit.capture_buckets_count}${
                      activeV2Summary.graph_capture_and_jit.capture_buckets_max
                        ? ` (≤${activeV2Summary.graph_capture_and_jit.capture_buckets_max})`
                        : ''
                    }`
                  : 'missing',
              },
            ].map((d) => (
              <div
                key={d.label}
                className={`px-2 py-1.5 rounded border font-mono ${
                  d.present
                    ? 'bg-emerald-50/70 border-emerald-200 text-emerald-900'
                    : 'bg-slate-50 border-slate-200 text-slate-400'
                }`}
              >
                <div className="font-sans font-medium truncate text-[10px]">
                  {d.label}
                </div>
                <div className="tabular-nums truncate mt-0.5">{d.detail}</div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Tier-1 CLI helper */}
      {showTier1Cmd && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-700">
            <label className="inline-flex items-center gap-1.5">
              <span className="font-mono text-[10px] text-slate-500">--framework</span>
              <select
                data-testid="l4-tier1-framework-select"
                value={tier1Framework}
                onChange={(e) =>
                  setTier1Framework(e.target.value as 'auto' | 'sglang' | 'vllm')
                }
                className="h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded text-slate-900"
              >
                <option value="auto">auto</option>
                <option value="sglang">sglang</option>
                <option value="vllm">vllm</option>
              </select>
            </label>
            <label className="inline-flex items-center gap-1.5">
              <span className="font-mono text-[10px] text-slate-500">--gpu-backend</span>
              <select
                data-testid="l4-tier1-gpu-backend-select"
                value={tier1GpuBackend}
                onChange={(e) =>
                  setTier1GpuBackend(e.target.value as 'auto' | 'amdgcn' | 'cuda')
                }
                className="h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded text-slate-900"
              >
                <option value="auto">auto</option>
                <option value="amdgcn">amdgcn</option>
                <option value="cuda">cuda</option>
              </select>
            </label>
          </div>
          <div className="p-2.5 bg-slate-900 text-slate-100 rounded-md flex items-center justify-between gap-2 text-[11px] font-mono">
            <code className="overflow-x-auto whitespace-nowrap">{tier1Cmd}</code>
            <button
              type="button"
              onClick={() => {
                navigator.clipboard?.writeText(tier1Cmd).catch(() => {});
                setCopiedTier1(true);
                window.setTimeout(() => setCopiedTier1(false), 1500);
              }}
              className="px-2 py-1 bg-slate-800 hover:bg-slate-700 rounded text-slate-200 inline-flex items-center gap-1 shrink-0"
            >
              {copiedTier1 ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              {copiedTier1 ? '已复制' : '复制'}
            </button>
          </div>
          <p className="text-[10px] text-slate-500">
            {'请先导出 l4_workload.json。L4 负载为默认参数来源；命令行手动参数（如 --parallel tp8）优先级最高。归档包（.tar.gz/.tgz/.zip）内可包含 .htr/.htrb 二进制 trace。'}
          </p>
        </div>
      )}

      {/* Three-layer parallel binding evidence emitted by the extractor */}
      {activeCatalog?.parallel_binding && (
        <div
          data-testid="l4-parallel-binding-summary"
          className="p-2.5 bg-white border border-slate-200 rounded-md space-y-1.5 text-[11px] text-slate-700"
        >
          <div className="font-semibold text-slate-900">
            {'镜像并行绑定（请求 / 激活 / 镜像支持）'}
            <span className="ml-1.5 font-mono text-[10px] font-normal text-slate-500">
              {activeCatalog.parallel_binding.schema || 'hsim.parallel_binding.v2'} · {activeCatalog.gfx_arch}
            </span>
          </div>
          {(() => {
            const pb = activeCatalog.parallel_binding!;
            const req = pb.requested;
            const act = pb.activated;
            const sup = pb.image_supported;
            const reqTopo = req?.topology as { parallel?: string; tp_size?: number; ep_size?: number; pp_size?: number } | undefined;
            const reqDims = req?.active_parallel_dims || [];
            const manual = req?.manual_overrides || [];
            const fieldSrc = req?.field_sources || {};
            const dimRows = Object.entries(act?.activated_by_dim || {}).map(
              ([dim, v]) => `${dim}:${v?.co_count ?? 0} co (${v?.arch_matched_count ?? 0} arch-matched)`
            );
            const supportedDims = Object.entries(sup?.parallel_dimensions_supported || {})
              .filter(([, v]) => v?.supported_in_image)
              .map(([dim]) => dim);
            return (
              <div className="grid grid-cols-1 md:grid-cols-3 gap-2 font-mono text-[10px]">
                <div className="p-2 bg-slate-50 rounded border border-slate-100">
                  <div className="font-semibold text-slate-800 mb-0.5">requested</div>
                  <div>{reqTopo?.parallel || '-'} · dims=[{reqDims.join(',') || '-'}]</div>
                  <div className="text-slate-500">parallel_src={fieldSrc.parallel || '-'}</div>
                  <div className="text-slate-500">manual=[{manual.join(',') || '-'}]</div>
                  <div className="text-slate-500">l4_src={req?.l4_workload_source || '-'}</div>
                </div>
                <div className="p-2 bg-slate-50 rounded border border-slate-100">
                  <div className="font-semibold text-slate-800 mb-0.5">activated</div>
                  <div>packed_co={act?.packed_co_variant_count ?? 0}</div>
                  <div className="text-slate-500">{dimRows.join(' · ') || 'no dim-activated co'}</div>
                  <div className="text-slate-500">jit={act?.jit_compiled_co?.length ?? 0}</div>
                </div>
                <div className="p-2 bg-slate-50 rounded border border-slate-100">
                  <div className="font-semibold text-slate-800 mb-0.5">image_supported</div>
                  <div>dims=[{supportedDims.join(',') || '-'}]</div>
                  <div className="text-slate-500">alltoall={String(sup?.alltoall_primitive_present ?? false)}</div>
                </div>
              </div>
            );
          })()}
        </div>
      )}

      {uploading && uploadProgress && (
        <div className="space-y-1">
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-600 tabular-nums">
            <span>
              {uploadProgress.phase === 'merging'
                ? `正在合并 ${uploadProgress.totalChunks ?? 1} 个分片并安全解包索引...`
                : uploadProgress.phase === 'unpacking'
                  ? '正在安全解包并索引离线资产包...'
                  : uploadProgress.totalChunks && uploadProgress.totalChunks > 1
                    ? `分片上传中 (${uploadProgress.chunkIndex ?? 1}/${uploadProgress.totalChunks} · ${uploadProgress.chunkSizeMb ?? 30} MB/片) · ${formatUploadMb(uploadProgress.loaded)} / ${formatUploadMb(uploadProgress.total)}`
                    : `${formatUploadMb(uploadProgress.loaded)} / ${formatUploadMb(uploadProgress.total)}`}
            </span>
            <span>{uploadProgress.pct}%</span>
          </div>
          <div className="h-1.5 w-full bg-slate-200 rounded-full overflow-hidden">
            <div
              className="h-full bg-slate-900 transition-all duration-150"
              style={{ width: `${uploadProgress.pct}%` }}
            />
          </div>
        </div>
      )}

      {uploadMsg && (
        <div
          className={`text-xs px-3 py-2 rounded-md border ${
            uploadMsg.ok
              ? 'bg-emerald-50 border-emerald-200 text-emerald-900'
              : 'bg-rose-50 border-rose-200 text-rose-900'
          }`}
        >
          {uploadMsg.text}
        </div>
      )}

      {/* Case A: No image imported reminder */}
      {!activeCatalogId && binaryMode === 'cycle' && (
        <div
          data-testid="l4-no-image-reminder"
          className="flex flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 bg-amber-50 border border-amber-200 rounded-md text-xs text-amber-900"
        >
          <div className="flex items-start gap-2 min-w-0">
            <AlertTriangle className="w-4 h-4 text-amber-600 shrink-0 mt-0.5" />
            <div className="space-y-0.5">
              <div className="font-medium">
                {'Cycle 模式需先导入离线 ROCm 镜像资产包才可启动。'}
              </div>
              <div className="text-[11px] text-amber-800">
                {'请点击上方「导入镜像包」上传提取的 .co 资产包，或切换至 Fast 模式进行启发式数值估算。'}
              </div>
            </div>
          </div>
          {onSwitchToFast && (
            <button
              type="button"
              disabled={disabled}
              onClick={onSwitchToFast}
              className="h-7 px-2.5 text-[11px] font-medium text-slate-900 bg-white border border-amber-300 hover:bg-amber-100 disabled:opacity-50 rounded-md whitespace-nowrap shrink-0"
            >
              {'切换至 Fast 模式'}
            </button>
          )}
        </div>
      )}

      {!activeCatalogId && binaryMode === 'fast' && (
        <div className="px-3 py-2 bg-white border border-slate-200 rounded-md text-[11px] text-slate-600">
          {'当前为 Fast 启发式估算模式，无需导入镜像即可直接运行；如需高精度 .co 仿真，可随时导入镜像并切至 Cycle 模式。'}
        </div>
      )}

      {/* Case B: Image imported & fully covered */}
      {activeCatalogId && preflightReport && !hasMissing && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-emerald-50 border border-emerald-200 rounded-md text-xs text-emerald-900">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            <span className="font-medium">
              {`当前模型所需 ${preflightReport.required_count} 类核心算子已全部命中镜像本地 .co`}
            </span>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            {activeCatalog?.dryrun_pack?.embedded && (
              <span className="px-1.5 py-0.5 rounded bg-emerald-100 border border-emerald-300 text-emerald-900 text-[10px] font-medium">
                {'含 L3 框架探针'}
              </span>
            )}
            {preflightReport.matched_profile_id && (
              <span className="text-[11px] font-mono text-emerald-800">
                {'已对齐基准配置：'} {preflightReport.matched_profile_id}
              </span>
            )}
          </div>
        </div>
      )}

      {/* Case C: Image imported with missing operators -> confirmation + inline Tier-2 secondary extraction */}
      {hasMissing && preflightReport && (
        <div
          ref={tier2BoxRef}
          data-testid="l4-missing-ops-panel"
          className="bg-amber-50 border border-amber-300 rounded-md p-3 space-y-2.5"
        >
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div className="flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-700 shrink-0 mt-0.5" />
              <div>
                <div className="text-xs font-semibold text-amber-950">
                  {`当前镜像检测到 ${missingOps.length} 个缺失 .co 算子（已覆盖 ${preflightReport.covered_count}/${preflightReport.required_count}）`}
                </div>
                <div className="text-[11px] text-amber-900 mt-0.5 font-mono">
                  {missingOps.map((m) => m.op_name).join(' · ')}
                </div>
              </div>
            </div>
            <button
              type="button"
              data-testid="l4-toggle-tier2-btn"
              onClick={() => setShowTier2Wizard((v) => !v)}
              className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              <Wrench className="w-3 h-3" />
              {showTier2Wizard
                ? '收起二次提取'
                : '二次提取补齐'}
            </button>
          </div>

          <label className="flex items-center gap-2 text-xs text-amber-950 cursor-pointer select-none">
            <input
              type="checkbox"
              data-testid="l4-allow-missing-checkbox"
              checked={allowMissingOpsConfirmed}
              onChange={(e) => onToggleAllowMissingOps(e.target.checked)}
              className="w-4 h-4 rounded border-amber-400 text-slate-900 focus:ring-slate-900"
            />
            <span>
              {'我已确认允许上述缺失算子（缺失算子将采用回退估算并继续全周期仿真）'}
            </span>
          </label>

          {/* Inline Tier-2 Secondary Extraction Wizard */}
          {showTier2Wizard && (
            <div
              data-testid="l4-inline-tier2-wizard"
              className="pt-2.5 border-t border-amber-200 space-y-2.5"
            >
              <div className="text-[11px] text-amber-950 font-medium">
                {'步骤 1：如尚未导出，请先点击上方「L4 负载」导出 l4_workload.json，再运行定向二次提取命令：'}
              </div>
              <div className="p-2.5 bg-slate-900 text-slate-100 rounded-md flex items-center justify-between gap-2 text-[11px] font-mono">
                <code className="overflow-x-auto whitespace-nowrap">
                  {preflightReport.tier2_cmd}
                </code>
                <button
                  type="button"
                  onClick={() => {
                    navigator.clipboard?.writeText(preflightReport.tier2_cmd || '').catch(() => {});
                    setCopiedTier2(true);
                    window.setTimeout(() => setCopiedTier2(false), 1500);
                  }}
                  className="px-2 py-1 bg-slate-800 hover:bg-slate-700 rounded text-slate-200 inline-flex items-center gap-1 shrink-0"
                >
                  {copiedTier2 ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                  {copiedTier2 ? '已复制' : '复制'}
                </button>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-amber-950">
                  {`步骤 2：直接上传生成的二次提取增量包，将自动合并至当前镜像「${activeCatalogId}」并重新校验：`}
                </span>
                <input
                  ref={tier2FileRef}
                  type="file"
                  accept=".tar.gz,.tgz,.zip,.json,.co,.hsaco,.htr,.htrb"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void uploadArchive(f, activeCatalogId);
                    e.target.value = '';
                  }}
                />
                <button
                  type="button"
                  disabled={uploading}
                  onClick={() => tier2FileRef.current?.click()}
                  className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-50 rounded-md whitespace-nowrap"
                >
                  <Upload className="w-3.5 h-3.5" />
                  {uploading
                    ? '合并上传中...'
                    : '上传并合并二次提取包'}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
