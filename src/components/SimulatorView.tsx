import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  Lock,
  Terminal,
  Trash2,
  Zap,
} from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  ImagePreflightReport,
  JobProgress,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';
import type { BinarySimMode } from '../App';
import { validateSimulationConfig } from '../utils/simValidation';
import { formatOrchestratorCli, parseOrchestratorCli } from '../utils/cliCodec';
import { SimulatorConfigPanel } from './SimulatorConfigPanel';
import { LiveProgressMonitor } from './LiveProgressMonitor';
import { useI18n } from '../i18n/I18nContext';

interface SimulatorViewProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload | null;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  config: SimulationRequest;
  binaryMode: BinarySimMode;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  preflightReport: ImagePreflightReport | null;
  preflightLoading: boolean;
  allowMissingOpsConfirmed: boolean;
  expandTier2Signal: number;
  focusImageImportSignal: number;
  onToggleAllowMissingOps: (allowed: boolean) => void;
  onRefreshPreflight: () => void;
  onSwitchBinaryMode: (mode: BinarySimMode) => void;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
  onOpenResultsHistory: (runId?: string) => void;
}

export const SimulatorView: React.FC<SimulatorViewProps> = ({
  catalog,
  runPayload,
  loading,
  elapsedS,
  progress,
  error,
  config,
  binaryMode,
  profileDefaults,
  preflightReport,
  preflightLoading,
  allowMissingOpsConfirmed,
  expandTier2Signal,
  focusImageImportSignal,
  onToggleAllowMissingOps,
  onRefreshPreflight,
  onSwitchBinaryMode,
  onConfigChange,
  onResetDefaults,
  onRun,
  onCancel,
  onOpenResultsHistory,
}) => {
  const { t } = useI18n();
  const [cliText, setCliText] = useState(() => formatOrchestratorCli(config));
  const [cliEditing, setCliEditing] = useState(false);
  const [cliDrawerOpen, setCliDrawerOpen] = useState(false);
  const [cliFeedback, setCliFeedback] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);
  const [cacheEntries, setCacheEntries] = useState<number>(0);
  const [clearingCache, setClearingCache] = useState(false);
  const [cacheNotice, setCacheNotice] = useState<string | null>(null);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  const generatedCli = useMemo(() => formatOrchestratorCli(config), [config]);

  useEffect(() => {
    if (!cliEditing) {
      setCliText(generatedCli);
    }
  }, [generatedCli, cliEditing]);

  useEffect(() => {
    let alive = true;
    fetch('/api/cache/oracle', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (alive && data && typeof data.entries === 'number') {
          setCacheEntries(data.entries);
        }
      })
      .catch(() => {});
    return () => {
      alive = false;
    };
  }, [runPayload?.run_id]);

  const handleClearOracleCache = async () => {
    if (clearingCache || loading) return;
    setClearingCache(true);
    try {
      const resp = await fetch('/api/cache/oracle/clear', { method: 'POST' });
      const data = await resp.json().catch(() => ({}));
      if (resp.ok) {
        const n = typeof data.removed_entries === 'number' ? data.removed_entries : 0;
        setCacheEntries(0);
        setCacheNotice(
          n > 0
            ? t(`Cleared ${n} cached op results`, `已清空 ${n} 条算子缓存`)
            : t('Op cache is empty', '算子缓存已为空')
        );
      } else {
        setCacheNotice(t('Failed to clear cache', '清空缓存失败'));
      }
    } catch {
      setCacheNotice(t('Failed to clear cache', '清空缓存失败'));
    } finally {
      setClearingCache(false);
      window.setTimeout(() => setCacheNotice(null), 3500);
    }
  };

  useEffect(() => {
    if (error && errorBannerRef.current) {
      errorBannerRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [error]);

  const issues = useMemo(
    () => validateSimulationConfig(config, catalog),
    [config, catalog]
  );

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliText).catch(() => {});
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1500);
  };

  const handleApplyCli = () => {
    if (loading) return;
    const parsed = parseOrchestratorCli(
      cliText,
      config,
      catalog.profiles.map((p) => p.profile_id)
    );
    onConfigChange(parsed.config);
    setCliEditing(false);
    if (parsed.appliedFlags.length === 0) {
      setCliFeedback(t('No recognized orchestrator flags found in command.', '命令中未识别到有效的编排器参数。'));
    } else if (parsed.unknownTokens.length > 0) {
      setCliFeedback(
        t(
          `Applied ${parsed.appliedFlags.length} flags (ignored: ${parsed.unknownTokens.slice(0, 3).join(', ')})`,
          `已应用 ${parsed.appliedFlags.length} 项参数（已忽略：${parsed.unknownTokens.slice(0, 3).join(', ')}）`
        )
      );
    } else {
      setCliFeedback(
        t(
          `Applied ${parsed.appliedFlags.length} CLI parameters.`,
          `已将 ${parsed.appliedFlags.length} 项 CLI 参数同步至配置表单。`
        )
      );
    }
    window.setTimeout(() => setCliFeedback(null), 4000);
  };

  return (
    <div className="space-y-4">
      {/* Top Strip: Strict Binary Mode Selector (Cycle vs Fast) + Utilities */}
      <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-xs font-semibold text-slate-700 whitespace-nowrap">
              {t('Simulation Mode', '仿真模式')}
            </span>
            <div
              role="radiogroup"
              aria-label={t('Simulation mode selector', '仿真模式切换')}
              className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-lg"
            >
              <button
                type="button"
                role="radio"
                aria-checked={binaryMode === 'cycle'}
                data-testid="mode-btn-cycle"
                disabled={loading}
                onClick={() => onSwitchBinaryMode('cycle')}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 transition-colors whitespace-nowrap disabled:cursor-not-allowed ${
                  binaryMode === 'cycle'
                    ? 'bg-rose-700 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Cpu className="w-3.5 h-3.5 shrink-0" />
                <span>{t('Cycle · Image .co Precision', 'Cycle · 镜像 .co 高精度仿真')}</span>
              </button>
              <button
                type="button"
                role="radio"
                aria-checked={binaryMode === 'fast'}
                data-testid="mode-btn-fast"
                disabled={loading}
                onClick={() => onSwitchBinaryMode('fast')}
                className={`px-3.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 transition-colors whitespace-nowrap disabled:cursor-not-allowed ${
                  binaryMode === 'fast'
                    ? 'bg-slate-900 text-white shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <Zap className="w-3.5 h-3.5 shrink-0" />
                <span>{t('Fast · Heuristic Estimation', 'Fast · 启发式数值估算')}</span>
              </button>
            </div>
            <span className="text-xs text-slate-500 hidden xl:inline">
              {binaryMode === 'cycle'
                ? t(
                    'Extracts & executes real .co binaries with XCD-IOD & Warp Specialization lockstep',
                    '基于离线镜像提取真实 .co 执行周期级微架构与 XCD-IOD 跨层锁步仿真'
                  )
                : t(
                    'Analytical roofline & steady-state numerical estimation without Docker image',
                    '轻量级 Roofline 与稳态数值解析估算，无需导入离线镜像'
                  )}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center gap-1 border-r border-slate-200 pr-2">
              <span className="text-[11px] font-medium text-slate-500 mr-0.5">
                {t('Parallel:', '并行:')}
              </span>
              {(['ep8', 'tp8', 'dp8ep8'] as const).map((par) => {
                const active = config.parallel === par;
                return (
                  <button
                    key={par}
                    type="button"
                    disabled={loading}
                    onClick={() => onConfigChange({ ...config, parallel: par })}
                    className={`px-2 py-1 text-[11px] font-mono font-medium rounded transition-colors whitespace-nowrap disabled:opacity-50 disabled:cursor-not-allowed ${
                      active
                        ? 'bg-slate-900 text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    {par.toUpperCase()}
                  </button>
                );
              })}
            </div>

            {binaryMode === 'cycle' && (
              <button
                type="button"
                onClick={handleClearOracleCache}
                disabled={clearingCache || loading}
                title={t(
                  'Clear cached .co cycle simulation results',
                  '清空持久化的 .co 算子周期仿真缓存'
                )}
                className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 disabled:cursor-not-allowed rounded-md inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>
                  {cacheNotice
                    ? cacheNotice
                    : cacheEntries > 0
                      ? t(`Clear Cache (${cacheEntries})`, `清空缓存 (${cacheEntries})`)
                      : t('Clear Cache', '清空缓存')}
                </span>
              </button>
            )}

            <button
              type="button"
              aria-expanded={cliDrawerOpen}
              onClick={() => setCliDrawerOpen((v) => !v)}
              className={`px-2.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                cliDrawerOpen
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-700 bg-slate-100 hover:bg-slate-200'
              }`}
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>{t('CLI', 'CLI 命令')}</span>
              {cliDrawerOpen ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </button>
          </div>
        </div>

        {/* Locked-State Banner while Simulation is Running */}
        {loading && (
          <div
            data-testid="config-locked-banner"
            className="pt-2.5 border-t border-slate-100 flex items-center justify-between gap-3 text-xs text-amber-900"
          >
            <div className="flex items-center gap-2">
              <Lock className="w-3.5 h-3.5 text-amber-700 shrink-0" />
              <span className="font-medium">
                {t(
                  'Simulation in progress — all configuration parameters are locked until completion or cancellation.',
                  '仿真正在运行 — 已锁定全部配置参数以保证本次运行一致性，完成后将自动解锁（可切换至顶部「仿真结果」查看历史记录）。'
                )}
              </span>
            </div>
          </div>
        )}

        {/* Collapsible CLI Bar */}
        {cliDrawerOpen && (
          <div className="pt-3 border-t border-slate-100 space-y-2">
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <div className="flex-1 flex items-center gap-2 bg-slate-50 border border-slate-300 rounded-md px-3 py-1.5">
                <Terminal className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                <input
                  type="text"
                  disabled={loading}
                  aria-label={t('Orchestrator CLI command input', '编排器 CLI 命令输入框')}
                  value={cliText}
                  onFocus={() => setCliEditing(true)}
                  onChange={(e) => {
                    setCliEditing(true);
                    setCliText(e.target.value);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleApplyCli();
                    }
                  }}
                  className="w-full bg-transparent text-xs font-mono text-slate-800 focus:outline-none disabled:opacity-60"
                />
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={loading}
                  onClick={handleApplyCli}
                  className="h-9 px-3 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 disabled:cursor-not-allowed rounded-md whitespace-nowrap"
                >
                  {t('Apply CLI', '应用命令')}
                </button>
                <button
                  type="button"
                  onClick={handleCopyCli}
                  className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap"
                >
                  {copiedCli ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedCli ? t('Copied', '已复制') : t('Copy CLI', '复制命令')}
                </button>
              </div>
            </div>
            {cliFeedback && <div className="text-xs text-emerald-800 font-medium">{cliFeedback}</div>}
          </div>
        )}
      </section>

      {error && (
        <div
          ref={errorBannerRef}
          role="alert"
          className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900 space-y-2"
        >
          <div className="flex items-start gap-2 font-semibold">
            <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
            <span>
              {t('Simulation execution failed:', '仿真执行失败：')} {error.message}
            </span>
          </div>
          {error.details && (
            <pre className="p-2.5 bg-white border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto max-h-40 whitespace-pre-wrap">
              {error.details}
            </pre>
          )}
        </div>
      )}

      {/* Real-Time Progress Monitor (Single Progress Bar + Point/ETA) */}
      <LiveProgressMonitor
        config={config}
        loading={loading}
        elapsedS={elapsedS}
        progress={progress}
        runPayload={runPayload}
        hasError={Boolean(error)}
        onOpenResultsHistory={onOpenResultsHistory}
        onCancel={onCancel}
      />

      {/* Full-Width 4-Layer (L4–L1) Parameter Configuration Console (Locked while Running) */}
      <div className="w-full" data-testid="full-width-config-console">
        <SimulatorConfigPanel
          catalog={catalog}
          config={config}
          binaryMode={binaryMode}
          profileDefaults={profileDefaults}
          issues={issues}
          loading={loading}
          elapsedS={elapsedS}
          progress={progress}
          preflightReport={preflightReport}
          preflightLoading={preflightLoading}
          allowMissingOpsConfirmed={allowMissingOpsConfirmed}
          expandTier2Signal={expandTier2Signal}
          focusImageImportSignal={focusImageImportSignal}
          onToggleAllowMissingOps={onToggleAllowMissingOps}
          onRefreshPreflight={onRefreshPreflight}
          onSwitchBinaryMode={onSwitchBinaryMode}
          onConfigChange={onConfigChange}
          onResetDefaults={onResetDefaults}
          onRun={onRun}
          onCancel={onCancel}
        />
      </div>
    </div>
  );
};
