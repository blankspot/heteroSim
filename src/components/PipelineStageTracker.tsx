import React from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Circle,
  Clock,
  Loader2,
  MinusCircle,
  Play,
  Square,
  Zap,
} from 'lucide-react';
import type { JobProgress, SimulationRequest, SimulationRunPayload } from '../types';
import {
  classifyFidelityProfile,
  derivePipelineStages,
  type PipelineStageItem,
  type PipelineStageStatus,
  type ResultTabTarget,
} from '../utils/pipelineStages';
import { useI18n } from '../i18n/I18nContext';

interface PipelineStageTrackerProps {
  config: SimulationRequest;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  runPayload: SimulationRunPayload | null;
  hasError?: boolean;
  activeResultTab: ResultTabTarget;
  onSelectResultTab: (tab: ResultTabTarget) => void;
  onRunCurrent: () => void;
  onCancel: () => void;
  onQuickScenario: (scenario: 'ep8-full-cycle' | 'tp8-full-cycle' | 'fast-des-preview') => void;
}

function StatusGlyph({ status }: { status: PipelineStageStatus }) {
  switch (status) {
    case 'done':
      return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0" />;
    case 'active':
      return <Loader2 className="w-3.5 h-3.5 text-rose-700 animate-spin shrink-0" />;
    case 'error':
      return <AlertCircle className="w-3.5 h-3.5 text-rose-700 shrink-0" />;
    case 'skipped':
      return <MinusCircle className="w-3.5 h-3.5 text-slate-400 shrink-0" />;
    default:
      return <Circle className="w-3.5 h-3.5 text-slate-300 shrink-0" />;
  }
}

export const PipelineStageTracker: React.FC<PipelineStageTrackerProps> = ({
  config,
  loading,
  elapsedS,
  progress,
  runPayload,
  hasError = false,
  activeResultTab,
  onSelectResultTab,
  onRunCurrent,
  onCancel,
  onQuickScenario,
}) => {
  const { isZh, t } = useI18n();

  const stages: PipelineStageItem[] = derivePipelineStages({
    config,
    loading,
    progress,
    runPayload,
    hasError,
  });

  const activeConfigForProfile: SimulationRequest = runPayload
    ? {
        ...config,
        modes: runPayload.report.modes,
        io_mode:
          (runPayload.report.kernel_summary?.io_simulation?.io_mode as SimulationRequest['io_mode']) ??
          (runPayload.report.config?.io_mode as SimulationRequest['io_mode']) ??
          config.io_mode,
        strict_layer_trace: Boolean(
          runPayload.report.config?.strict_layer_trace ?? runPayload.microscope_report?.strict_layer_trace
        ),
      }
    : config;

  const profile = classifyFidelityProfile(activeConfigForProfile);
  const configProfile = classifyFidelityProfile(config);
  const configDiffersFromLoadedRun = Boolean(
    runPayload && !loading && configProfile.id !== profile.id
  );
  const stageHistory = progress?.stage_history ?? [];
  const recentKernels = progress?.recent_kernels ?? [];

  const statusText = (s: PipelineStageStatus): string => {
    switch (s) {
      case 'done':
        return t('Done', '已完成');
      case 'active':
        return t('Running', '执行中');
      case 'error':
        return t('Error', '异常');
      case 'skipped':
        return t('Off', '未启用');
      default:
        return t('Pending', '待执行');
    }
  };

  return (
    <section
      aria-label={t('Full-Cycle Pipeline Stage Inspector', 'Full-Cycle 流水线阶段追踪器')}
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      {/* Top Pipeline Header */}
      <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
        <div className="min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              {t('Full-Cycle Execution Pipeline', '全周期端到端执行流水线')}
            </h3>
            <span className="text-slate-300">·</span>
            <span
              className={`text-xs font-semibold ${
                profile.isFullCycle ? 'text-rose-700' : 'text-slate-700'
              }`}
            >
              {isZh ? profile.labelZh : profile.labelEn}
            </span>
          </div>
          <div className="text-[11px] font-mono text-slate-500 truncate">
            {profile.stackSummary}
            {runPayload
              ? ` · Run ${runPayload.run_id}`
              : ` · ${config.model} · ${config.gpu.toUpperCase()} ${config.parallel}`}
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {loading ? (
            <>
              <span className="inline-flex items-center gap-1 text-xs font-mono font-semibold text-rose-700 tabular-nums">
                <Clock className="w-3.5 h-3.5" />
                {elapsedS}s
              </span>
              <button
                type="button"
                onClick={onCancel}
                className="h-8 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-rose-800 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
              >
                <Square className="w-3 h-3" />
                {t('Stop', '中止')}
              </button>
            </>
          ) : configDiffersFromLoadedRun ? (
            <span className="text-[11px] text-rose-700 font-medium">
              {t(
                `Showing saved ${profile.labelEn} · Pending: ${configProfile.labelEn}`,
                `当前展示已保存的 ${profile.labelZh} · 左侧待运行：${configProfile.labelZh}`
              )}
            </span>
          ) : (
            <span className="text-[11px] text-slate-500 hidden sm:inline">
              {runPayload
                ? t('Click any stage to inspect its intermediate outputs', '点击任意阶段直接查看该层中间结果')
                : t('Select a scenario or run current pipeline', '可切换预设场景或按当前配置启动')}
            </span>
          )}
        </div>
      </div>

      {/* 6-Stage Clickable Pipeline Strip (gap-px guarantees uniform 1px grid hairlines on 2x3, 3x2, and 6x1) */}
      <div className="grid grid-cols-2 md:grid-cols-3 2xl:grid-cols-6 gap-px bg-slate-200">
        {stages.map((st) => {
          const isSelected = Boolean(runPayload) && activeResultTab === st.targetTab;
          const canJump = Boolean(runPayload);
          const isCurrent = st.status === 'active';
          return (
            <button
              key={st.id}
              type="button"
              disabled={!canJump}
              onClick={() => {
                if (canJump) onSelectResultTab(st.targetTab);
              }}
              className={`text-left p-3 transition-colors flex flex-col justify-between gap-1.5 min-w-0 ${
                isSelected
                  ? 'bg-slate-900 text-white'
                  : isCurrent
                    ? 'bg-rose-50/70 text-slate-900'
                    : canJump
                      ? 'bg-white text-slate-900 hover:bg-slate-50 cursor-pointer'
                      : 'bg-white text-slate-900 cursor-default'
              }`}
            >
              <div className="flex items-center justify-between gap-1.5 w-full">
                <span
                  className={`font-mono text-[10px] font-medium truncate ${
                    isSelected ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  {st.code}
                </span>
                <span className="inline-flex items-center gap-1 shrink-0">
                  <StatusGlyph status={st.status} />
                  <span
                    className={`text-[10px] font-mono ${
                      isSelected
                        ? 'text-slate-200'
                        : st.status === 'active' || st.status === 'error'
                          ? 'text-rose-700 font-semibold'
                          : st.status === 'done'
                            ? 'text-emerald-700'
                            : 'text-slate-400'
                    }`}
                  >
                    {st.elapsedS != null ? `${st.elapsedS}s` : statusText(st.status)}
                  </span>
                </span>
              </div>

              <div className="space-y-0.5 min-w-0">
                <div className="flex items-baseline justify-between gap-1.5">
                  <span className="text-xs font-semibold truncate">
                    {isZh ? st.labelZh : st.labelEn}
                  </span>
                  <span
                    className={`font-mono text-[10px] shrink-0 ${
                      isSelected
                        ? 'text-rose-300'
                        : st.modeBadge.includes('cycle') || st.modeBadge === 'strict'
                          ? 'text-rose-700 font-medium'
                          : 'text-slate-500'
                    }`}
                  >
                    {st.modeBadge}
                  </span>
                </div>
                <p
                  title={isZh ? st.summaryZh : st.summaryEn}
                  className={`text-[11px] leading-snug line-clamp-2 ${
                    isSelected ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  {isZh ? st.summaryZh : st.summaryEn}
                </p>
              </div>
            </button>
          );
        })}
      </div>

      {/* Live Intermediate Execution Feed (shown while running) */}
      {loading && (
        <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex items-center gap-2 min-w-0">
              <Loader2 className="w-3.5 h-3.5 text-rose-700 animate-spin shrink-0" />
              <span className="font-medium text-slate-900 truncate">
                {progress?.stage ||
                  t('Executing end-to-end simulation pipeline...', '正在执行端到端仿真流水线...')}
              </span>
            </div>
            <div className="flex items-center gap-3 font-mono text-[11px] text-slate-600 tabular-nums shrink-0">
              <span>
                {t('.co Sim Calls:', '.co 仿真调用:')}{' '}
                <strong className="text-slate-900">{progress?.sim_calls ?? 0}</strong>
              </span>
              <span>
                {t('Cache Hits:', '缓存命中:')}{' '}
                <strong className="text-slate-900">{progress?.cache_hits ?? 0}</strong>
              </span>
              {progress?.last_kernel && (
                <span className="hidden md:inline truncate max-w-[220px] text-slate-500">
                  {progress.last_kernel}
                </span>
              )}
            </div>
          </div>

          {(stageHistory.length > 0 || recentKernels.length > 0) && (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-2 border-t border-slate-200/80 text-[11px]">
              <div className="space-y-1">
                <div className="font-medium text-slate-600">
                  {t('Intermediate Stage Timeline', '中间阶段执行日志')}
                </div>
                <div className="max-h-28 overflow-y-auto space-y-1 font-mono text-slate-700">
                  {stageHistory.length === 0 ? (
                    <div className="text-slate-400">
                      {t('Waiting for first stage milestone...', '等待首个阶段上报...')}
                    </div>
                  ) : (
                    stageHistory.slice(-8).map((entry, idx) => (
                      <div key={idx} className="flex items-baseline gap-2">
                        <span className="text-slate-400 tabular-nums shrink-0">
                          +{entry.at_s.toFixed(1)}s
                        </span>
                        <span className="truncate">{entry.stage}</span>
                      </div>
                    ))
                  )}
                </div>
              </div>

              <div className="space-y-1">
                <div className="font-medium text-slate-600">
                  {t('Recent .co Kernel Evaluations', '近期算子 .co 仿真轨迹')}
                </div>
                <div className="max-h-28 overflow-y-auto space-y-1 font-mono text-slate-700">
                  {recentKernels.length === 0 ? (
                    <div className="text-slate-400">
                      {t(
                        'No C++ .co kernel calls emitted yet (analytic or pre-L2 stage).',
                        '尚未触发 C++ .co 算子调用（当前处于解析模式或 L2 之前阶段）。'
                      )}
                    </div>
                  ) : (
                    recentKernels
                      .slice()
                      .reverse()
                      .map((k, idx) => (
                        <div key={idx} className="truncate text-slate-700">
                          {k}
                        </div>
                      ))
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Ready-State Quick Launch Bar (only when idle & no loaded run yet) */}
      {!loading && !runPayload && (
        <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            <span className="text-slate-500 mr-1">{t('Quick Scenarios:', '快捷场景：')}</span>
            <button
              type="button"
              onClick={() => onQuickScenario('ep8-full-cycle')}
              className="px-2.5 py-1 text-xs font-medium text-slate-800 bg-white hover:bg-slate-100 border border-slate-300 rounded-md whitespace-nowrap"
            >
              {t('DeepSeek-R1 EP8 · Full Cycle', 'DeepSeek-R1 EP8 · Full Cycle')}
            </button>
            <button
              type="button"
              onClick={() => onQuickScenario('tp8-full-cycle')}
              className="px-2.5 py-1 text-xs font-medium text-slate-800 bg-white hover:bg-slate-100 border border-slate-300 rounded-md whitespace-nowrap"
            >
              {t('DeepSeek-R1 TP8 · Full Cycle', 'DeepSeek-R1 TP8 · Full Cycle')}
            </button>
            <button
              type="button"
              onClick={() => onQuickScenario('fast-des-preview')}
              className="px-2.5 py-1 text-xs font-medium text-slate-700 bg-white hover:bg-slate-100 border border-slate-300 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
            >
              <Zap className="w-3 h-3 text-slate-500" />
              {t('Fast + DES Quick Preview (~2s)', 'Fast + DES 秒级预览 (~2s)')}
            </button>
          </div>
          <button
            type="button"
            onClick={onRunCurrent}
            className={`h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white rounded-md whitespace-nowrap transition-colors ${
              profile.isFullCycle
                ? 'bg-rose-700 hover:bg-rose-800'
                : 'bg-slate-900 hover:bg-slate-800'
            }`}
          >
            <Play className="w-3.5 h-3.5" />
            {profile.isFullCycle
              ? t('Run Full Cycle', '启动 Full Cycle 仿真')
              : t('Run Simulation', '启动仿真')}
          </button>
        </div>
      )}
    </section>
  );
};
