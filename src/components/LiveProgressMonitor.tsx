import React from 'react';
import { CheckCircle2, History, Loader2, Square } from 'lucide-react';
import type { JobProgress, SimulationRequest, SimulationRunPayload } from '../types';
import { useI18n } from '../i18n/I18nContext';

interface LiveProgressMonitorProps {
  config: SimulationRequest;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  runPayload: SimulationRunPayload | null;
  hasError: boolean;
  onOpenResultsHistory: (runId?: string) => void;
  onCancel: () => void;
}

function fmtDuration(sec: number | null | undefined): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '—';
  const s = Math.max(0, sec);
  if (s < 60) return `${s.toFixed(1)}s`;
  const m = Math.floor(s / 60);
  const rem = s - m * 60;
  return `${m}m ${rem.toFixed(0)}s`;
}

function inferPlannedSweepCount(config: SimulationRequest): { total: number; firstLabel: string } {
  const buckets =
    config.workload_buckets && config.workload_buckets.length > 0
      ? config.workload_buckets
      : [{ id: 'primary', label: `ISL ${config.isl} / OSL ${config.osl}`, isl: config.isl, osl: config.osl }];
  const isOpen = config.workload_mode === 'open-loop';
  const perBucket = isOpen
    ? Math.max(1, config.qps_points?.length || 1)
    : Math.max(1, config.concurrencies?.length || 1);
  const total = buckets.length * perBucket;
  const firstVal = isOpen
    ? `QPS=${config.qps_points?.[0] ?? config.qps}`
    : `C=${config.concurrencies?.[0] ?? 16}`;
  return {
    total,
    firstLabel: `ISL ${buckets[0].isl} / OSL ${buckets[0].osl} · ${firstVal}`,
  };
}

export const LiveProgressMonitor: React.FC<LiveProgressMonitorProps> = ({
  config,
  loading,
  elapsedS,
  progress,
  runPayload,
  hasError,
  onOpenResultsHistory,
  onCancel,
}) => {
  const { t } = useI18n();
  const planned = inferPlannedSweepCount(config);

  const totalPoints = progress?.total_points ?? planned.total;
  const pointIndex = loading
    ? Math.min(totalPoints, Math.max(1, progress?.point_index ?? 1))
    : runPayload
      ? totalPoints
      : 0;
  const pointConfig = progress?.point_config || planned.firstLabel;
  const graphRegion = loading
    ? progress?.graph_region || progress?.stage || t('Initializing pipeline...', '正在初始化编排器与计算图...')
    : hasError
      ? t('Simulation halted with error', '仿真执行中断，请检查上方错误信息')
      : runPayload
        ? t('Full-cycle sweep completed · results archived in Results History', '全周期扫描已完成，结果已归档至历史结果')
        : t('Ready to launch · configure L4–L1 parameters below', '就绪待运行 · 请在下方确认 L4–L1 配置后启动仿真');

  const rawPct = loading
    ? Math.max(2, Math.min(99, progress?.overall_pct ?? 4))
    : runPayload && !hasError
      ? 100
      : 0;

  const totalElapsedS = loading
    ? Math.max(elapsedS, progress?.total_elapsed_s ?? 0)
    : runPayload?.report?.total_elapsed_s ?? 0;
  const pointElapsedS = loading
    ? (progress?.point_elapsed_s ?? elapsedS)
    : 0;
  const pointEtaS = loading ? (progress?.point_eta_s ?? null) : 0;
  const totalEtaS = loading ? (progress?.total_eta_s ?? null) : 0;

  const barColor = hasError
    ? 'bg-rose-500'
    : loading
      ? 'bg-rose-700'
      : runPayload
        ? 'bg-emerald-600'
        : 'bg-slate-300';

  return (
    <section
      data-testid="live-progress-monitor"
      className="bg-white border border-slate-200 rounded-lg p-4 space-y-3"
    >
      {/* Top Row: Status + Single Progress Bar Readout + Action */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {loading ? (
            <Loader2 className="w-4 h-4 text-rose-700 animate-spin shrink-0" />
          ) : runPayload && !hasError ? (
            <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
          ) : null}
          <h2 className="text-sm font-semibold text-slate-900 whitespace-nowrap">
            {loading
              ? t('Simulation Progress Monitor', '实时仿真进度监控')
              : runPayload && !hasError
                ? t('Latest Run Completed', '最近一次仿真已完成')
                : t('Simulation Progress Monitor', '仿真进度监控')}
          </h2>
          <span className="text-xs text-slate-400">·</span>
          <span className="text-xs font-mono tabular-nums font-semibold text-slate-800">
            {rawPct.toFixed(0)}%
          </span>
          {loading && progress?.last_kernel && (
            <>
              <span className="text-xs text-slate-300 hidden md:inline">·</span>
              <span className="text-[11px] font-mono text-slate-500 truncate max-w-[260px] hidden md:inline">
                {progress.last_kernel}
              </span>
            </>
          )}
        </div>

        <div className="flex items-center gap-2 shrink-0">
          {loading && (
            <button
              type="button"
              onClick={onCancel}
              className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-rose-800 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded-md whitespace-nowrap"
            >
              <Square className="w-3 h-3" />
              {t('Stop', '中止')}
            </button>
          )}
          {!loading && runPayload && (
            <button
              type="button"
              onClick={() => onOpenResultsHistory(runPayload.run_id)}
              className="h-7 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
            >
              <History className="w-3.5 h-3.5" />
              {t('View Results in History', '前往历史结果查看')}
            </button>
          )}
        </div>
      </div>

      {/* Single Clean Progress Bar */}
      <div
        role="progressbar"
        aria-valuenow={Math.round(rawPct)}
        aria-valuemin={0}
        aria-valuemax={100}
        className="w-full h-2.5 bg-slate-100 rounded-full overflow-hidden"
      >
        <div
          className={`h-full rounded-full transition-[width] duration-300 ${barColor}`}
          style={{ width: `${Math.max(loading ? 3 : 0, Math.min(100, rawPct))}%` }}
        />
      </div>

      {/* 4-Column Tabular Real-Time Sweep & ETA Grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3 pt-1 border-t border-slate-100 text-xs">
        <div className="space-y-0.5 min-w-0">
          <div className="text-[11px] text-slate-500">
            {t('Sweep Point & Config', '当前扫描点与配置')}
          </div>
          <div className="font-mono tabular-nums font-semibold text-slate-900">
            {loading
              ? t(`Point ${pointIndex} / ${totalPoints}`, `第 ${pointIndex} / ${totalPoints} 个扫描点`)
              : runPayload
                ? t(`${totalPoints} / ${totalPoints} points done`, `已完成 ${totalPoints} / ${totalPoints} 个扫描点`)
                : t(`${planned.total} planned point(s)`, `待扫描 ${planned.total} 个点`)}
          </div>
          <div className="text-[11px] font-mono text-slate-600 truncate" title={pointConfig}>
            {pointConfig}
          </div>
        </div>

        <div className="space-y-0.5 min-w-0">
          <div className="text-[11px] text-slate-500">
            {t('Active Computation Graph Region', '当前计算图位置')}
          </div>
          <div className="font-medium text-slate-900 truncate" title={graphRegion}>
            {graphRegion}
          </div>
          <div className="text-[11px] font-mono tabular-nums text-slate-500 truncate">
            {loading
              ? t(
                  `L2 calls ${progress?.sim_calls ?? 0} · cache hits ${progress?.cache_hits ?? 0}`,
                  `算子调用 ${progress?.sim_calls ?? 0} · 缓存命中 ${progress?.cache_hits ?? 0}`
                )
              : `${config.model} · ${config.gpu.toUpperCase()} · ${config.parallel.toUpperCase()}`}
          </div>
        </div>

        <div className="space-y-0.5 min-w-0">
          <div className="text-[11px] text-slate-500">
            {t('Current Point Elapsed / ETA', '本扫描点已用 / 预估剩余')}
          </div>
          <div className="font-mono tabular-nums font-semibold text-slate-900">
            {loading
              ? `${fmtDuration(pointElapsedS)} / ${pointEtaS !== null ? fmtDuration(pointEtaS) : t('Estimating...', '估算中...')}`
              : '—'}
          </div>
          <div className="text-[11px] text-slate-500">
            {loading && typeof progress?.point_pct === 'number'
              ? t(`Point progress ${Math.round(progress.point_pct)}%`, `本点完成度 ${Math.round(progress.point_pct)}%`)
              : t('Per-point live telemetry', '单点实时计时与预测')}
          </div>
        </div>

        <div className="space-y-0.5 min-w-0">
          <div className="text-[11px] text-slate-500">
            {t('Total Elapsed / Total ETA', '总用时 / 总预估剩余')}
          </div>
          <div className="font-mono tabular-nums font-semibold text-slate-900">
            {loading
              ? `${fmtDuration(totalElapsedS)} / ${totalEtaS !== null ? fmtDuration(totalEtaS) : t('Estimating...', '估算中...')}`
              : runPayload
                ? `${fmtDuration(totalElapsedS)} / 0.0s`
                : '0.0s / —'}
          </div>
          <div className="text-[11px] text-slate-500">
            {loading
              ? t('Live rolling ETA across sweep points', '基于已完成点动态滚动估算')
              : runPayload
                ? `ID · ${runPayload.run_id}`
                : t('Total wall-clock tracker', '全任务耗时与剩余预测')}
          </div>
        </div>
      </div>
    </section>
  );
};
