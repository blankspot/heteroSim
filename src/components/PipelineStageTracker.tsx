import React from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  CheckCircle2,
  Circle,
  Clock,
  Loader2,
  MinusCircle,
  Square,
} from 'lucide-react';
import type { JobProgress, SimulationRequest, SimulationRunPayload } from '../types';
import {
  classifyFidelityProfile,
  derivePipelineStages,
  type PipelineStageItem,
  type PipelineStageStatus,
} from '../utils/pipelineStages';
import { useI18n } from '../i18n/I18nContext';

interface PipelineStageTrackerProps {
  config: SimulationRequest;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  runPayload: SimulationRunPayload | null;
  hasError?: boolean;
  onOpenResultsHistory: (runId?: string) => void;
  onCancel: () => void;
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
  onOpenResultsHistory,
  onCancel,
}) => {
  const { isZh, t } = useI18n();

  const stages: PipelineStageItem[] = derivePipelineStages({
    config,
    loading,
    progress,
    runPayload: loading ? null : runPayload,
    hasError,
  });

  const configProfile = classifyFidelityProfile(config);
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
        return t('Ready', '就绪');
    }
  };

  return (
    <section
      aria-label={t('Full-Cycle Pipeline Stage Inspector', 'Full-Cycle 流水线阶段追踪器')}
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      {/* Top Pipeline Header */}
      <div className="px-4 py-3 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center justify-between gap-3">
        <div className="flex-1 min-w-0 space-y-0.5">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-sm font-semibold text-slate-900">
              {t('Full-Cycle Execution Pipeline', '全周期端到端执行流水线')}
            </h3>
            <span className="text-slate-300">·</span>
            <span
              className={`text-xs font-semibold ${
                configProfile.isFullCycle ? 'text-rose-700' : 'text-slate-700'
              }`}
            >
              {isZh ? configProfile.labelZh : configProfile.labelEn}
            </span>
          </div>
          <div className="text-[11px] font-mono text-slate-500 truncate">
            {configProfile.stackSummary} · {config.model} · {config.gpu.toUpperCase()} {config.parallel}
            {config.lockstep_layer
              ? ` · 4e Layers=${config.lockstep_layers || 'representative'}`
              : ''}
          </div>
        </div>

        <div className="flex items-center gap-2.5 shrink-0">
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
          ) : runPayload ? (
            <button
              type="button"
              onClick={() => onOpenResultsHistory(runPayload.run_id)}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-200 rounded-md whitespace-nowrap transition-colors"
            >
              <span>
                {t(
                  `Inspect Latest Result (${runPayload.run_id})`,
                  `在历史结果中查看最新报告 (${runPayload.run_id})`
                )}
              </span>
              <ArrowUpRight className="w-3.5 h-3.5" />
            </button>
          ) : (
            <span className="text-[11px] text-slate-500">
              {t(
                'Completed runs are unified in Results History',
                '运行完成后将在「历史结果记录」统一展示全链路报告'
              )}
            </span>
          )}
        </div>
      </div>

      {/* Full-Width 6-Stage Pipeline Strip */}
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-px bg-slate-200">
        {stages.map((st) => {
          const isCurrent = st.status === 'active';
          return (
            <div
              key={st.id}
              className={`p-3 flex flex-col justify-between gap-1.5 min-w-0 ${
                isCurrent ? 'bg-rose-50/70 text-slate-900' : 'bg-white text-slate-900'
              }`}
            >
              <div className="flex items-center justify-between gap-1.5 w-full">
                <span className="font-mono text-[10px] font-medium text-slate-500 truncate">
                  {st.code}
                </span>
                <span className="inline-flex items-center gap-1 shrink-0">
                  <StatusGlyph status={st.status} />
                  <span
                    className={`text-[10px] font-mono ${
                      st.status === 'active' || st.status === 'error'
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
                      st.modeBadge.includes('cycle') || st.modeBadge === 'strict'
                        ? 'text-rose-700 font-medium'
                        : 'text-slate-500'
                    }`}
                  >
                    {st.modeBadge}
                  </span>
                </div>
                <p
                  title={isZh ? st.summaryZh : st.summaryEn}
                  className="text-[11px] leading-snug text-slate-500 line-clamp-2"
                >
                  {isZh ? st.summaryZh : st.summaryEn}
                </p>
              </div>
            </div>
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
                <span className="hidden md:inline truncate max-w-[260px] text-slate-500">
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
    </section>
  );
};
