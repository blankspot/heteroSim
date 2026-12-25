import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  RefreshCw,
  Upload,
  Wrench,
} from 'lucide-react';
import type { ImageCatalogSummary, ImagePreflightReport, SimulationRequest } from '../types';
import { useI18n } from '../i18n/I18nContext';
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
  const { t } = useI18n();
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgress | null>(null);
  const [uploadMsg, setUploadMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [showTier1Cmd, setShowTier1Cmd] = useState(false);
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
  const effArch = targetArch.toLowerCase().includes('950') || targetArch.toLowerCase().includes('355') || targetArch.toLowerCase().includes('350')
    ? 'gfx950'
    : 'gfx942';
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
  const tier1Cmd = `python3 hsim_image_ingest.py image-ingest --image ${DEFAULT_ROCM_IMAGE_REF} --from-l4 l4_workload.json --arch ${effArch} --pack-mode curated --max-co-mb 512 --out sglang_${effArch}_catalog.tar.gz`;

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
          ? t(
              `Merged Tier-2 pack into "${cat?.catalog_id ?? mergeTargetId}" (${cat?.stats?.packed_co_binaries ?? 0} local .co${drSuffixEn}).`,
              `已将二次提取增量包合并至「${cat?.catalog_id ?? mergeTargetId}」（共 ${cat?.stats?.packed_co_binaries ?? 0} 个本地 .co${drSuffixZh}）。`
            )
          : t(
              `Imported image catalog "${cat?.catalog_id ?? file.name}" (${cat?.stats?.packed_co_binaries ?? 0} local .co${drSuffixEn}).`,
              `已导入镜像资产「${cat?.catalog_id ?? file.name}」（含 ${cat?.stats?.packed_co_binaries ?? 0} 个本地 .co${drSuffixZh}）。`
            ),
      });
    } catch (err) {
      setUploadMsg({
        ok: false,
        text: err instanceof Error ? err.message : t('Upload failed', '上传失败'),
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
            {t('Offline Docker Image & Operator Assets', '离线 Docker 镜像导入与算子覆盖校验')}
          </h3>
          <p className="text-[11px] text-slate-500 mt-0.5">
            {t(
              'Public benchmark profile automatically stays aligned with the selected image catalog.',
              '导入或选择镜像后，「公开基准配置文件」将默认自动与镜像框架及架构保持一致。'
            )}
          </p>
        </div>
        <div className="flex items-center gap-1.5 shrink-0">
          <input
            ref={tier1FileRef}
            type="file"
            accept=".tar.gz,.tgz,.zip,.json,.co,.hsaco"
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
            {uploading ? t('Uploading...', '导入中...') : t('Import Image Pack', '导入镜像包')}
          </button>
          <button
            type="button"
            data-testid="l4-export-workload-btn"
            onClick={downloadL4Workload}
            title={t(
              'Export current L4 workload as l4_workload.json (default parameters for image extraction)',
              '导出当前 L4 负载为 l4_workload.json（镜像提取的默认参数）'
            )}
            className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded-md whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            {t('L4 Workload', 'L4 负载')}
          </button>
          <a
            href="/api/image-catalogs/download-extractor"
            className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded-md whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            {t('Extractor .py', '提取脚本')}
          </a>
          <button
            type="button"
            onClick={() => setShowTier1Cmd((v) => !v)}
            className="h-8 px-2 text-xs font-medium text-slate-600 bg-white border border-slate-200 hover:bg-slate-100 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
          >
            {showTier1Cmd ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
            {t('Command', '命令')}
          </button>
        </div>
      </div>

      {/* Image Catalog Selector */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-center">
        <div className="md:col-span-8">
          <label htmlFor="l4-image-catalog-select" className="sr-only">
            {t('Imported Docker Image Catalog', '已导入的 Docker 镜像资产')}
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
              {t('-- No Docker image imported (required for Cycle mode) --', '-- 未导入离线 Docker 镜像（Cycle 模式需先导入）--')}
            </option>
            {userCatalogs.map((c) => (
              <option key={c.catalog_id} value={c.catalog_id}>
                {c.catalog_id} · {c.gfx_arch} · {c.stats?.packed_co_binaries ?? 0} .co ({c.image_ref})
              </option>
            ))}
          </select>
        </div>

        <div className="md:col-span-4 flex items-center justify-between md:justify-end gap-2 text-[11px] text-slate-600">
          {activeCatalog ? (
            <span className="font-mono tabular-nums truncate">
              {activeCatalog.framework} · {activeCatalog.gfx_arch} · {activeCatalog.stats?.packed_co_binaries ?? 0} .co
            </span>
          ) : (
            <span className="text-amber-700 font-medium">
              {t('No image selected', '未导入镜像')}
            </span>
          )}
          <button
            type="button"
            onClick={() => {
              onRefreshCatalogs();
              onRefreshPreflight();
            }}
            title={t('Refresh image catalog and coverage check', '刷新镜像列表与算子覆盖校验')}
            className="p-1.5 text-slate-500 hover:text-slate-900 hover:bg-white rounded border border-transparent hover:border-slate-200"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${preflightLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {/* Tier-1 CLI helper */}
      {showTier1Cmd && (
        <div className="space-y-1.5">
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
              {copiedTier1 ? t('Copied', '已复制') : t('Copy', '复制')}
            </button>
          </div>
          <p className="text-[10px] text-slate-500">
            {t(
              'Export l4_workload.json first. L4 workload is the default parameter source; manual CLI flags (e.g. --parallel tp8) have the highest priority.',
              '请先导出 l4_workload.json。L4 负载为默认参数来源；命令行手动参数（如 --parallel tp8）优先级最高。'
            )}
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
            {t('Image Parallel Binding (requested / activated / image_supported)', '镜像并行绑定（请求 / 激活 / 镜像支持）')}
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
          <div className="flex items-center justify-between text-[11px] font-mono text-slate-600">
            <span>
              {uploadProgress.phase === 'unpacking'
                ? t('Unpacking & indexing offline bundle...', '正在安全解包并索引离线资产包...')
                : `${formatUploadMb(uploadProgress.loaded)} / ${formatUploadMb(uploadProgress.total)} (${uploadProgress.pct}%)`}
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
                {t(
                  'Offline image catalog required to launch Cycle mode.',
                  'Cycle 模式需先导入离线 ROCm 镜像资产包才可启动。'
                )}
              </div>
              <div className="text-[11px] text-amber-800">
                {t(
                  'Import an extracted .co image archive above, or switch to Fast mode for heuristic estimation.',
                  '请点击上方「导入镜像包」上传提取的 .co 资产包，或切换至 Fast 模式进行启发式数值估算。'
                )}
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
              {t('Switch to Fast Mode', '切换至 Fast 模式')}
            </button>
          )}
        </div>
      )}

      {!activeCatalogId && binaryMode === 'fast' && (
        <div className="px-3 py-2 bg-white border border-slate-200 rounded-md text-[11px] text-slate-600">
          {t(
            'Fast mode uses heuristic numerical estimation and runs directly without an imported Docker image.',
            '当前为 Fast 启发式估算模式，无需导入镜像即可直接运行；如需高精度 .co 仿真，可随时导入镜像并切至 Cycle 模式。'
          )}
        </div>
      )}

      {/* Case B: Image imported & fully covered */}
      {activeCatalogId && preflightReport && !hasMissing && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 bg-emerald-50 border border-emerald-200 rounded-md text-xs text-emerald-900">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
            <span className="font-medium">
              {t(
                `All ${preflightReport.required_count} required operator roles covered by local .co binaries`,
                `当前模型所需 ${preflightReport.required_count} 类核心算子已全部命中镜像本地 .co`
              )}
            </span>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            {activeCatalog?.dryrun_pack?.embedded && (
              <span className="px-1.5 py-0.5 rounded bg-emerald-100 border border-emerald-300 text-emerald-900 text-[10px] font-medium">
                {t('L3 Dry-Run Embedded', '含 L3 框架探针')}
              </span>
            )}
            {preflightReport.matched_profile_id && (
              <span className="text-[11px] font-mono text-emerald-800">
                {t('Aligned profile:', '已对齐基准配置：')} {preflightReport.matched_profile_id}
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
                  {t(
                    `${missingOps.length} required .co operator(s) missing in this image (${preflightReport.covered_count}/${preflightReport.required_count} covered)`,
                    `当前镜像检测到 ${missingOps.length} 个缺失 .co 算子（已覆盖 ${preflightReport.covered_count}/${preflightReport.required_count}）`
                  )}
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
                ? t('Hide Tier-2 Extraction', '收起二次提取')
                : t('Tier-2 Secondary Extraction', '二次提取补齐')}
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
              {t(
                'Confirm allowing missing operators (use analytic fallback for missing ops and continue simulation)',
                '我已确认允许上述缺失算子（缺失算子将采用回退估算并继续全周期仿真）'
              )}
            </span>
          </label>

          {/* Inline Tier-2 Secondary Extraction Wizard */}
          {showTier2Wizard && (
            <div
              data-testid="l4-inline-tier2-wizard"
              className="pt-2.5 border-t border-amber-200 space-y-2.5"
            >
              <div className="text-[11px] text-amber-950 font-medium">
                {t(
                  'Step 1: Export l4_workload.json above if not yet done, then run targeted Tier-2 extraction on your host:',
                  '步骤 1：如尚未导出，请先点击上方「L4 负载」导出 l4_workload.json，再运行定向二次提取命令：'
                )}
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
                  {copiedTier2 ? t('Copied', '已复制') : t('Copy', '复制')}
                </button>
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-[11px] text-amber-950">
                  {t(
                    `Step 2: Upload the generated Tier-2 patch archive to merge directly into "${activeCatalogId}":`,
                    `步骤 2：直接上传生成的二次提取增量包，将自动合并至当前镜像「${activeCatalogId}」并重新校验：`
                  )}
                </span>
                <input
                  ref={tier2FileRef}
                  type="file"
                  accept=".tar.gz,.tgz,.zip,.json,.co,.hsaco"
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
                    ? t('Merging Tier-2...', '合并上传中...')
                    : t('Upload & Merge Tier-2 Pack', '上传并合并二次提取包')}
                </button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
