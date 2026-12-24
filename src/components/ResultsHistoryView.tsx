import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Clock,
  FolderOpen,
  History,
  Lock,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Trash2,
} from 'lucide-react';
import type {
  CatalogResponse,
  SavedRunSummary,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';
import { formatFixed } from '../utils/simFormat';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SimulationResultViewer } from './SimulationResultViewer';
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

interface ResultsHistoryViewProps {
  catalog: CatalogResponse;
  latestRunPayload: SimulationRunPayload | null;
  initialRunId?: string | null;
  refreshSignal: number;
  simRunning?: boolean;
  onLoadConfigIntoSimulator: (partial: Partial<SimulationRequest>) => void;
  onSwitchToCycleMode?: () => void;
  onOpenSimulator: () => void;
}

function formatRunTimestamp(iso: string): string {
  try {
    const d = new Date(iso);
    if (Number.isNaN(d.getTime())) return iso.slice(0, 19).replace('T', ' ');
    return d.toLocaleString(undefined, {
      month: '2-digit',
      day: '2-digit',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
      hour12: false,
    });
  } catch {
    return iso;
  }
}

export const ResultsHistoryView: React.FC<ResultsHistoryViewProps> = ({
  catalog,
  latestRunPayload,
  initialRunId,
  refreshSignal,
  simRunning = false,
  onLoadConfigIntoSimulator,
  onSwitchToCycleMode,
  onOpenSimulator,
}) => {
  const { t } = useI18n();
  const [runs, setRuns] = useState<SavedRunSummary[]>([]);
  const [loadingList, setLoadingList] = useState(true);
  const [listError, setListError] = useState<string | null>(null);
  const [search, setSearch] = useState('');
  const [selectedRunId, setSelectedRunId] = useState<string | null>(
    initialRunId ?? latestRunPayload?.run_id ?? null
  );
  const [selectedPayload, setSelectedPayload] = useState<SimulationRunPayload | null>(
    latestRunPayload
  );
  const [loadingRun, setLoadingRun] = useState(false);
  const [runError, setRunError] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);

  const [sort, setSort] = useState<
    SortState<'created_at' | 'model' | 'gpu' | 'peak_tot' | 'peak_inter' | 'min_ttft' | 'elapsed_s' | 'points'> | null
  >({ key: 'created_at', dir: 'desc' });

  const fetchRunPayload = useCallback(
    async (runId: string) => {
      if (latestRunPayload && latestRunPayload.run_id === runId) {
        setSelectedPayload(latestRunPayload);
        setRunError(null);
        return;
      }
      setLoadingRun(true);
      setRunError(null);
      try {
        const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
        const data = await res.json();
        if (!res.ok) {
          throw new Error(data.error || `HTTP ${res.status}`);
        }
        setSelectedPayload(data as SimulationRunPayload);
      } catch (err) {
        setRunError(err instanceof Error ? err.message : String(err));
      } finally {
        setLoadingRun(false);
      }
    },
    [latestRunPayload]
  );

  const fetchRunsList = useCallback(async () => {
    setLoadingList(true);
    setListError(null);
    try {
      const res = await fetch('/api/runs');
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      const list = Array.isArray(data.runs) ? (data.runs as SavedRunSummary[]) : [];
      setRuns(list);
      return list;
    } catch (err) {
      setListError(err instanceof Error ? err.message : String(err));
      return [] as SavedRunSummary[];
    } finally {
      setLoadingList(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetchRunsList().then((list) => {
      if (!active) return;
      const targetId =
        initialRunId && list.some((r) => r.run_id === initialRunId)
          ? initialRunId
          : selectedRunId && list.some((r) => r.run_id === selectedRunId)
            ? selectedRunId
            : latestRunPayload?.run_id ?? list[0]?.run_id ?? null;
      if (targetId) {
        setSelectedRunId(targetId);
        fetchRunPayload(targetId);
      }
    });
    return () => {
      active = false;
    };
  }, [refreshSignal, initialRunId]);

  const handleSelectRun = (runId: string) => {
    setSelectedRunId(runId);
    fetchRunPayload(runId);
  };

  const handleDeleteRun = async (runId: string, e: React.MouseEvent) => {
    e.stopPropagation();
    setDeletingId(runId);
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`, { method: 'DELETE' });
      if (!res.ok) return;
      const next = runs.filter((r) => r.run_id !== runId);
      setRuns(next);
      if (selectedRunId === runId) {
        const fallback = next[0]?.run_id ?? null;
        setSelectedRunId(fallback);
        if (fallback) {
          fetchRunPayload(fallback);
        } else {
          setSelectedPayload(null);
        }
      }
    } finally {
      setDeletingId(null);
    }
  };

  const filteredAndSortedRuns = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = q
      ? runs.filter((r) =>
          `${r.run_id} ${r.model} ${r.gpu} ${r.framework} ${r.parallel} ${r.profile}`
            .toLowerCase()
            .includes(q)
        )
      : runs;
    return sortRows(filtered, sort, {
      created_at: (r) => r.created_at,
      model: (r) => r.model,
      gpu: (r) => `${r.gpu} ${r.parallel}`,
      peak_tot: (r) => r.peak_tot_per_gpu,
      peak_inter: (r) => r.peak_interactivity,
      min_ttft: (r) => r.min_ttft_p50_ms,
      elapsed_s: (r) => r.elapsed_s,
      points: (r) => r.num_points,
    });
  }, [runs, search, sort]);

  return (
    <div className="space-y-5">
      {/* Saved Simulation Run History Table */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2">
            <History className="w-4 h-4 text-slate-700" />
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                {t(`Simulation Results History (${runs.length})`, `仿真结果与历史记录 (${runs.length})`)}
              </h2>
              <p className="text-xs text-slate-500">
                {t(
                  'Select any completed Cycle (.co) or Fast (heuristic) run to inspect performance, comm/XCD lockstep, and artifacts.',
                  '选择任意已完成的 Cycle（.co 精仿）或 Fast（启发式估算）记录，查看性能总览、算子通信锁步与产物。'
                )}
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                aria-label={t('Filter saved runs', '筛选历史记录')}
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder={t('Filter model, GPU, run ID...', '筛选模型、GPU、运行 ID...')}
                className="h-8 pl-8 pr-3 text-xs border border-slate-300 rounded-md bg-slate-50 focus:bg-white focus:outline-none focus:ring-2 focus:ring-slate-900/15 w-52"
              />
            </div>
            <button
              type="button"
              onClick={() => fetchRunsList()}
              className="h-8 px-2.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingList ? 'animate-spin' : ''}`} />
              {t('Refresh', '刷新')}
            </button>
            <button
              type="button"
              onClick={onOpenSimulator}
              className="h-8 px-3 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              {t('Simulation Config', '返回仿真配置')}
            </button>
          </div>
        </div>

        {listError && (
          <div className="px-4 py-2.5 bg-rose-50 text-rose-800 text-xs border-b border-rose-200">
            {listError}
          </div>
        )}

        {filteredAndSortedRuns.length === 0 ? (
          <div className="py-10 px-6 text-center text-xs text-slate-500 space-y-2">
            <FolderOpen className="w-6 h-6 mx-auto text-slate-300" />
            <div>
              {loadingList
                ? t('Loading saved simulation runs...', '正在加载历史仿真记录...')
                : runs.length === 0
                  ? t(
                      'No saved simulation runs found yet. Run a Cycle or Fast simulation in the Config tab and it will appear here automatically.',
                      '暂无已保存的仿真记录。在「仿真配置」运行一次 Cycle 或 Fast 仿真后将自动记录在此。'
                    )
                  : t('No saved runs match your filter.', '没有匹配当前筛选条件的记录。')}
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto max-h-64 overflow-y-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-500 z-10">
                <tr>
                  <SortableTh label={t('Run / Time', '运行 ID / 时间')} sortKey="created_at" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="desc" className="py-2 px-3 whitespace-nowrap" />
                  <SortableTh label={t('Model & Framework', '模型与框架')} sortKey="model" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3 whitespace-nowrap" />
                  <SortableTh label={t('GPU / Parallel', 'GPU / 并行策略')} sortKey="gpu" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-2 px-3 whitespace-nowrap" />
                  <th className="py-2 px-2 font-medium whitespace-nowrap">{t('Mode', '仿真模式')}</th>
                  <SortableTh label={t('Peak Tot/GPU', '峰值吞吐/GPU')} sortKey="peak_tot" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                  <SortableTh label={t('Peak Inter', '峰值交互速度')} sortKey="peak_inter" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                  <SortableTh label={t('Min TTFT', '最低 TTFT')} sortKey="min_ttft" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-2 whitespace-nowrap" />
                  <SortableTh label={t('Pts', '点数')} sortKey="points" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="desc" align="right" className="py-2 px-2 whitespace-nowrap" />
                  <SortableTh label={t('Time', '耗时')} sortKey="elapsed_s" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" align="right" className="py-2 px-2 whitespace-nowrap" />
                  <th className="py-2 px-3 font-medium text-right whitespace-nowrap">{t('Actions', '操作')}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                {filteredAndSortedRuns.map((run) => {
                  const isSelected = run.run_id === selectedRunId;
                  const isCycleRun = run.modes?.kernel_isa === 'cycle';
                  return (
                    <tr
                      key={run.run_id}
                      onClick={() => handleSelectRun(run.run_id)}
                      className={`cursor-pointer transition-colors ${
                        isSelected ? 'bg-slate-100/90' : 'hover:bg-slate-50/80'
                      }`}
                    >
                      <td className="py-2 px-3 whitespace-nowrap">
                        <div className={`font-semibold ${isSelected ? 'text-rose-800' : 'text-slate-900'}`}>
                          {run.run_id}
                        </div>
                        <div className="text-[10px] text-slate-500 flex items-center gap-1">
                          <Clock className="w-2.5 h-2.5" />
                          {formatRunTimestamp(run.created_at)}
                        </div>
                      </td>
                      <td className="py-2 px-3 whitespace-nowrap">
                        <div className="text-slate-900 font-semibold">{run.model}</div>
                        <div className="text-[10px] text-slate-500">{run.framework} · {run.profile}</div>
                      </td>
                      <td className="py-2 px-3 whitespace-nowrap">
                        <div className="text-slate-900">{run.gpu}</div>
                        <div className="text-[10px] text-slate-500 uppercase">{run.parallel}</div>
                      </td>
                      <td className="py-2 px-2 text-[11px] whitespace-nowrap">
                        <span className={isCycleRun ? 'font-semibold text-rose-700' : 'text-slate-600'}>
                          {isCycleRun ? 'Cycle · .co' : 'Fast'}
                        </span>
                      </td>
                      <td className="py-2 px-2 text-right font-semibold text-rose-700 whitespace-nowrap">
                        {formatFixed(run.peak_tot_per_gpu, 1)}
                      </td>
                      <td className="py-2 px-2 text-right font-semibold text-slate-900 whitespace-nowrap">
                        {formatFixed(run.peak_interactivity, 1)}
                      </td>
                      <td className="py-2 px-2 text-right text-slate-700 whitespace-nowrap">
                        {formatFixed(run.min_ttft_p50_ms, 0)} ms
                      </td>
                      <td className="py-2 px-2 text-right text-slate-600 whitespace-nowrap">
                        {run.num_points}
                      </td>
                      <td className="py-2 px-2 text-right text-slate-600 whitespace-nowrap">
                        {formatFixed(run.elapsed_s, 1)}s
                      </td>
                      <td className="py-2 px-3 text-right whitespace-nowrap">
                        <button
                          type="button"
                          disabled={deletingId === run.run_id}
                          onClick={(e) => handleDeleteRun(run.run_id, e)}
                          title={t('Delete saved run', '删除此记录')}
                          className="p-1 text-slate-400 hover:text-rose-700 rounded hover:bg-rose-50 transition-colors"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Full-Width Selected Simulation Result Inspection Workspace */}
      {loadingRun ? (
        <div className="bg-white border border-slate-200 rounded-lg py-16 text-center text-sm text-slate-500">
          {t(`Loading saved simulation payload (${selectedRunId})...`, `正在加载历史仿真报告 (${selectedRunId})...`)}
        </div>
      ) : runError ? (
        <div className="bg-rose-50 border border-rose-200 rounded-lg p-4 text-xs text-rose-900">
          {t(`Failed to load run ${selectedRunId}: ${runError}`, `加载记录 ${selectedRunId} 失败：${runError}`)}
        </div>
      ) : selectedPayload ? (
        <SimulationResultViewer
          catalog={catalog}
          runPayload={selectedPayload}
          onSwitchToCycleMode={onSwitchToCycleMode}
          headerAction={
            selectedPayload.request_snapshot ? (
              <button
                type="button"
                disabled={simRunning}
                title={
                  simRunning
                    ? t('Simulation running — configuration is locked', '仿真运行中，配置已锁定')
                    : t('Load this run configuration into the simulator', '将此运行配置加载到仿真配置页')
                }
                onClick={() => onLoadConfigIntoSimulator(selectedPayload.request_snapshot!)}
                className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 disabled:cursor-not-allowed rounded inline-flex items-center gap-1 whitespace-nowrap"
              >
                {simRunning ? <Lock className="w-3 h-3" /> : <SlidersHorizontal className="w-3 h-3" />}
                {t('Load Config', '加载此配置')}
              </button>
            ) : undefined
          }
        />
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg py-14 px-6 text-center text-sm text-slate-500">
          {t(
            'Select a saved simulation run above to inspect Performance Overview, Kernels & XCD Lockstep, and Artifacts.',
            '在上方列表中选择任意历史仿真记录，查看性能总览、算子与通信锁步分析以及产物导出。'
          )}
        </div>
      )}
    </div>
  );
};
