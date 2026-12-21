import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  History,
  Play,
  Terminal,
  Trash2,
} from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  JobProgress,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';
import { validateSimulationConfig } from '../utils/simValidation';
import { formatOrchestratorCli, parseOrchestratorCli } from '../utils/cliCodec';
import { SimulatorConfigPanel } from './SimulatorConfigPanel';
import { SimulationResultViewer } from './SimulationResultViewer';
import { translatePresetLabel, useI18n } from '../i18n/I18nContext';

interface SimulatorViewProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload | null;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  config: SimulationRequest;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
  onOpenStandaloneLayer: (layer: 'l1' | 'l2' | 'l3' | 'l4', bundlePath?: string) => void;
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
  profileDefaults,
  onConfigChange,
  onResetDefaults,
  onRun,
  onCancel,
  onOpenStandaloneLayer,
  onOpenResultsHistory,
}) => {
  const { lang, t } = useI18n();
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
    if (clearingCache) return;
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

  const activePresetId = useMemo(() => {
    const match = catalog.presets.find(
      (p) =>
        p.modes.framework_graph === config.modes.framework_graph &&
        p.modes.kernel_isa === config.modes.kernel_isa &&
        p.modes.microarch === config.modes.microarch &&
        p.modes.serving === config.modes.serving
    );
    return match?.id ?? 'custom';
  }, [catalog.presets, config.modes]);

  const applyPreset = (presetId: string) => {
    const found = catalog.presets.find((p) => p.id === presetId);
    if (!found) return;
    onConfigChange({ ...config, modes: { ...found.modes } });
  };

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliText).catch(() => {});
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1500);
  };

  const handleApplyCli = () => {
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
          `Applied ${parsed.appliedFlags.length} CLI parameters to 5-layer form.`,
          `已将 ${parsed.appliedFlags.length} 项 CLI 参数同步至 5 层配置表单。`
        )
      );
    }
    window.setTimeout(() => setCliFeedback(null), 4000);
  };

  const orderedPresets = useMemo(() => {
    const order = ['full-cycle', 'hybrid-co', 'hybrid-co-fast-serving', 'fast-des', 'full-fast'];
    return [...catalog.presets].sort((a, b) => {
      const ia = order.indexOf(a.id);
      const ib = order.indexOf(b.id);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [catalog.presets]);

  return (
    <div className="space-y-5">
      {/* Top Strip: Fidelity Presets + Bidirectional CLI Command Bar */}
      <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-semibold text-slate-700 mr-1">
              {t('Fidelity Presets:', '保真度预设：')}
            </span>
            {orderedPresets.map((preset) => {
              const active = activePresetId === preset.id;
              const isCycleHeavy =
                preset.modes.kernel_isa === 'cycle' || preset.modes.serving === 'cycle';
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset.id)}
                  title={preset.description}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    active
                      ? isCycleHeavy
                        ? 'bg-rose-700 text-white'
                        : 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {translatePresetLabel(preset.id, preset.label, lang)}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="text-xs font-mono text-slate-500">
              L4={config.modes.serving} · L3={config.modes.framework_graph} · L2=
              {config.modes.kernel_isa} · L1=
              {config.modes.kernel_isa === 'fast' ? 'analytic' : config.modes.microarch}
            </div>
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
              <span>{t('CLI', '命令行 CLI')}</span>
              {cliDrawerOpen ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={handleClearOracleCache}
              disabled={clearingCache || loading}
              title={t(
                'Clear cached L2/L1 .co cycle simulation results so the next Full Cycle run re-simulates every kernel from scratch',
                '清空持久化的 L2/L1 .co 算子周期仿真缓存，下次 Full Cycle 将全部重新执行 C++ 周期仿真'
              )}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap transition-colors"
            >
              <Trash2 className="w-3.5 h-3.5" />
              <span>
                {cacheNotice
                  ? cacheNotice
                  : cacheEntries > 0
                  ? t(`Clear Cache (${cacheEntries})`, `清空算子缓存 (${cacheEntries})`)
                  : t('Clear Cache', '清空算子缓存')}
              </span>
            </button>
            <button
              type="button"
              onClick={() => onOpenResultsHistory(runPayload?.run_id)}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <History className="w-3.5 h-3.5" />
              {t('Results History', '历史结果')}
            </button>
          </div>
        </div>

        {/* Collapsible Bidirectional Power-User CLI Bar (Collapsed by Default) */}
        {cliDrawerOpen && (
          <div className="pt-3 border-t border-slate-100 space-y-2">
            <div className="flex items-center justify-between text-[11px] text-slate-500">
              <span>
                {t(
                  'Bidirectional Orchestrator CLI — edit flags and click Apply CLI to sync all 5 layers, or copy to run in terminal.',
                  '双向编排器命令行 — 修改参数后点击「应用命令」即可同步至 5 层表单，或复制后直接在终端运行。'
                )}
              </span>
            </div>
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <div className="flex-1 flex items-center gap-2 bg-slate-50 border border-slate-300 rounded-md px-3 py-1.5 focus-within:ring-2 focus-within:ring-slate-900/15">
                <Terminal className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                <input
                  type="text"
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
                  className="w-full bg-transparent text-xs font-mono text-slate-800 focus:outline-none"
                  placeholder={t(
                    'Paste or edit: python3 -m orchestrator run --profile ... --serving-mode cycle ...',
                    '粘贴或编辑命令：python3 -m orchestrator run --profile ... --serving-mode cycle ...'
                  )}
                />
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={handleApplyCli}
                  className="h-9 px-3 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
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

      {/* Main 2-Column Simulator Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: 5-Layer Hierarchical Parameter Console */}
        <div className="xl:col-span-5 xl:sticky xl:top-4">
          <SimulatorConfigPanel
            catalog={catalog}
            config={config}
            profileDefaults={profileDefaults}
            issues={issues}
            loading={loading}
            elapsedS={elapsedS}
            progress={progress}
            onConfigChange={onConfigChange}
            onResetDefaults={onResetDefaults}
            onRun={onRun}
            onCancel={onCancel}
          />
        </div>

        {/* Right: Latest Run Live Preview (Full Archive in Simulation Results tab) */}
        <div className="xl:col-span-7 space-y-4 min-w-0">
          {error && (
            <div
              ref={errorBannerRef}
              role="alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900 space-y-2"
            >
              <div className="flex items-start gap-2 font-semibold">
                <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
                <span>{t('Simulation execution failed:', '仿真执行失败：')} {error.message}</span>
              </div>
              {error.details && (
                <pre className="p-2.5 bg-white border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto max-h-40 whitespace-pre-wrap">
                  {error.details}
                </pre>
              )}
            </div>
          )}

          {!runPayload ? (
            <div className="bg-white border border-slate-200 rounded-lg p-8 space-y-5">
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-slate-900">
                  {loading
                    ? t(`Executing 4-Layer Simulation (${elapsedS}s)...`, `正在执行 4 层端到端仿真 (${elapsedS}s)...`)
                    : t('Ready to Run End-to-End Simulation', '就绪：运行端到端全栈仿真')}
                </h3>
                <p className="text-xs text-slate-500">
                  {loading
                    ? progress?.stage ??
                      t(
                        'Running L4 Serving → L3 Framework → L2 Kernel ISA → L1 Microarch',
                        '正在逐层执行：L4 推理服务 → L3 框架计算图 → L2 算子 ISA → L1 微架构'
                      )
                    : t(
                        'Review your top-down configuration on the left (Overall → L4 Serving → L3 Framework → L2 Kernel ISA → L1 Microarch) and start the simulation.',
                        '请在左侧自顶向下确认配置（全局 → L4 服务层 → L3 框架层 → L2 算子层 → L1 微架构层），然后启动仿真。'
                      )}
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs border-t border-slate-100 pt-4">
                <div>
                  <div className="text-slate-500">{t('Target Workload', '目标负载')}</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.model} · ISL {config.isl}/OSL {config.osl}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">{t('Cluster & Parallelism', '集群与并行策略')}</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.gpu.toUpperCase()} · {config.parallel} · {config.deployment_mode}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">{t('Stack Fidelity (L4 → L1)', '分层保真度 (L4 → L1)')}</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.modes.serving} / {config.modes.framework_graph} / {config.modes.kernel_isa} /{' '}
                    {config.modes.kernel_isa === 'fast' ? 'analytic' : config.modes.microarch}
                  </div>
                </div>
              </div>
              {!loading && (
                <div>
                  <button
                    type="button"
                    onClick={() => onRun(config)}
                    className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {t('Run 4-Layer Simulation', '运行 4 层全栈仿真')}
                  </button>
                </div>
              )}
            </div>
          ) : (
            <SimulationResultViewer
              catalog={catalog}
              runPayload={runPayload}
              onOpenStandaloneLayer={onOpenStandaloneLayer}
              headerAction={
                <button
                  type="button"
                  onClick={() => onOpenResultsHistory(runPayload.run_id)}
                  className="px-2 py-1 text-[11px] font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded inline-flex items-center gap-1 whitespace-nowrap"
                >
                  {t('Open Full Results', '查看完整报告')}
                  <ArrowUpRight className="w-3 h-3" />
                </button>
              }
            />
          )}
        </div>
      </div>
    </div>
  );
};
