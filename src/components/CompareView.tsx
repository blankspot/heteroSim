import React, { useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { GitCompare, AlertCircle, Square } from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  CompareRequest,
  ComparisonReport,
  JobProgress,
  LayerMode,
  ModuleModes,
  SimulationRequest,
} from '../types';
import { formatFixed, formatSignedPct, parseConcurrencies } from '../utils/simFormat';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

interface CompareViewProps {
  catalog: CatalogResponse;
  result: ComparisonReport | null;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  onCompare: (req: CompareRequest) => void;
  onCancel: () => void;
}

const LAYERS: Array<{ key: keyof ModuleModes; label: string; labelZh: string }> = [
  { key: 'framework_graph', label: 'L3 Framework', labelZh: 'L3 框架图' },
  { key: 'kernel_isa', label: 'L2 Kernel ISA', labelZh: 'L2 算子 ISA' },
  { key: 'microarch', label: 'L1 Microarch', labelZh: 'L1 微架构' },
  { key: 'serving', label: 'L4 Serving', labelZh: 'L4 推理服务' },
];

const QUICK_PAIRS: Array<{
  id: string;
  title: string;
  titleZh: string;
  labelA: string;
  modesA: ModuleModes;
  labelB: string;
  modesB: ModuleModes;
  suggestedConcs?: string;
}> = [
  {
    id: 'des-vs-fast',
    title: 'Fast + DES vs Full Fast',
    titleZh: '快速 + DES 调度 vs 全快速模式',
    labelA: 'Fast-DES',
    modesA: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'cycle' },
    labelB: 'Full-Fast',
    modesB: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
    suggestedConcs: '9, 17, 28',
  },
  {
    id: 'hybrid-fast-vs-fast',
    title: 'Hybrid .co (Fast Serving) vs Full Fast',
    titleZh: '混合 .co（快速服务）vs 全快速模式',
    labelA: 'Hybrid-.co-Fast',
    modesA: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'fast' },
    labelB: 'Full-Fast',
    modesB: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
    suggestedConcs: '9',
  },
  {
    id: 'hybrid-des-vs-hybrid-fast',
    title: 'Hybrid .co + DES vs Hybrid .co + Fast',
    titleZh: '混合 .co + DES vs 混合 .co + 快速服务',
    labelA: 'Hybrid-.co-DES',
    modesA: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'cycle' },
    labelB: 'Hybrid-.co-Fast',
    modesB: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'fast' },
    suggestedConcs: '9',
  },
  {
    id: 'full-cycle-vs-hybrid-des',
    title: 'Full Cycle vs Hybrid .co + DES',
    titleZh: '全栈周期级 vs 混合 .co + DES',
    labelA: 'Full-Cycle',
    modesA: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
    labelB: 'Hybrid-.co-DES',
    modesB: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'cycle' },
    suggestedConcs: '9',
  },
];

function safeParseInt(raw: string, fallback: number): number {
  const v = Number.parseInt(raw, 10);
  return Number.isFinite(v) ? v : fallback;
}

function summarizeModes(m: ModuleModes): string {
  const l1 = m.kernel_isa === 'cycle' ? m.microarch : 'bypass';
  return `L3=${m.framework_graph} L2=${m.kernel_isa} L1=${l1} L4=${m.serving}`;
}

export const CompareView: React.FC<CompareViewProps> = ({
  catalog,
  result,
  loading,
  elapsedS,
  progress,
  error,
  profileDefaults,
  onCompare,
  onCancel,
}) => {
  const { isZh, t } = useI18n();
  const [profile, setProfile] = useState('inferencex_dsr1_mi300x_sglang_v0519');
  const [model, setModel] = useState('deepseek-r1-671b');
  const [gpu, setGpu] = useState('mi300x');
  const [parallel, setParallel] = useState('ep8');
  const [isl, setIsl] = useState(8192);
  const [osl, setOsl] = useState(1024);
  const [mtpK, setMtpK] = useState(1);
  const [concText, setConcText] = useState('9, 17, 28');
  const [labelA, setLabelA] = useState('Fast-DES');
  const [labelB, setLabelB] = useState('Full-Fast');
  const [modesA, setModesA] = useState<ModuleModes>({
    framework_graph: 'fast',
    kernel_isa: 'fast',
    microarch: 'fast',
    serving: 'cycle',
  });
  const [modesB, setModesB] = useState<ModuleModes>({
    framework_graph: 'fast',
    kernel_isa: 'fast',
    microarch: 'fast',
    serving: 'fast',
  });
  const [formError, setFormError] = useState<string | null>(null);
  const [tableSort, setTableSort] = useState<SortState | null>(null);

  const handleProfileChange = (nextProfile: string) => {
    setProfile(nextProfile);
    const defs = profileDefaults[nextProfile];
    if (defs) {
      if (defs.model) setModel(defs.model);
      if (defs.gpu) setGpu(defs.gpu);
      if (defs.parallel) setParallel(defs.parallel);
      if (defs.mtp_k !== undefined) setMtpK(defs.mtp_k);
    }
  };

  const applyQuickPair = (pairId: string) => {
    const found = QUICK_PAIRS.find((p) => p.id === pairId);
    if (!found) return;
    setLabelA(found.labelA);
    setModesA({ ...found.modesA });
    setLabelB(found.labelB);
    setModesB({ ...found.modesB });
    if (found.suggestedConcs) {
      setConcText(found.suggestedConcs);
    }
  };

  const handleRun = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseConcurrencies(concText);
    if (parsed.length === 0) {
      setFormError('Enter at least one valid concurrency integer.');
      return;
    }
    if (isl < 64 || osl < 16) {
      setFormError('Input sequence length must be >= 64 and output length >= 16.');
      return;
    }
    setFormError(null);
    onCompare({
      profile,
      model,
      gpu,
      parallel,
      concurrencies: parsed,
      isl,
      osl,
      mtp_k: mtpK,
      modes_a: modesA,
      modes_b: modesB,
      label_a: labelA.trim() || 'Config-A',
      label_b: labelB.trim() || 'Config-B',
    });
  };

  const renderModeGroup = (
    title: string,
    labelVal: string,
    onLabelChange: (v: string) => void,
    modes: ModuleModes,
    setModes: React.Dispatch<React.SetStateAction<ModuleModes>>
  ) => (
    <div className="border border-slate-200 rounded-md p-3.5 space-y-3 bg-slate-50/40">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-800">{title}</span>
        <input
          type="text"
          aria-label={`${title} label`}
          value={labelVal}
          onChange={(e) => onLabelChange(e.target.value)}
          className="w-40 h-7 px-2 text-xs font-mono bg-white border border-slate-300 rounded text-slate-900"
        />
      </div>
      <div className="grid grid-cols-2 gap-2">
        {LAYERS.map((l) => {
          const l1Bypassed = l.key === 'microarch' && modes.kernel_isa === 'fast';
          return (
            <div
              key={l.key}
              className={`flex items-center justify-between bg-white border border-slate-200 rounded px-2.5 py-1.5 text-xs ${
                l1Bypassed ? 'opacity-60' : ''
              }`}
            >
              <span className={l1Bypassed ? 'text-slate-400' : 'text-slate-700'}>
                {isZh ? l.labelZh : l.label}
              </span>
              {l1Bypassed ? (
                <span
                  className="font-mono text-[11px] text-slate-400"
                  title={t('Active only when L2 Kernel ISA = cycle', '仅在 L2 算子 ISA = cycle 时生效')}
                >
                  {t('bypassed', '已旁路')}
                </span>
              ) : (
                <select
                  aria-label={`${title} ${l.label} mode`}
                  value={modes[l.key]}
                  onChange={(e) =>
                    setModes((prev) => ({ ...prev, [l.key]: e.target.value as LayerMode }))
                  }
                  className="font-mono text-xs bg-transparent text-slate-900 font-medium focus:outline-none"
                >
                  <option value="fast">fast</option>
                  <option value="cycle">cycle</option>
                </select>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );

  const chartRows = (result?.rows ?? []).map((r, idx) => ({
    concurrency:
      r.point_label != null && r.point_label !== ''
        ? /^\d+$/.test(r.point_label)
          ? `C=${r.point_label}`
          : r.point_label
        : r.concurrency != null
          ? `C=${r.concurrency}`
          : `#${idx + 1}`,
    aTot: r.a_tot_tok_s_gpu,
    bTot: r.b_tot_tok_s_gpu,
    aInter: r.a_interactivity,
    bInter: r.b_interactivity,
  }));

  return (
    <div className="space-y-6">
      <form
        onSubmit={handleRun}
        className="bg-white border border-slate-200 rounded-lg p-5 space-y-4"
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              {t('Cross-Mode Fidelity Comparison', '跨模式仿真精度与耗时对比')}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {t(
                'Run two per-layer mode combinations on the same hardware and workload to quantify accuracy vs runtime speedup.',
                '在同一硬件与业务负载下并排运行两组分层精度模式，量化精度偏差 (MAPE) 与仿真加速比。'
              )}
            </p>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="submit"
              disabled={loading}
              className="h-9 px-4 inline-flex items-center gap-2 text-sm font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <GitCompare className="w-4 h-4" />
              {loading
                ? t(`Comparing (${elapsedS}s)...`, `对比运行中 (${elapsedS}s)...`)
                : t('Run Comparison', '运行对比')}
            </button>
            {loading && (
              <button
                type="button"
                onClick={onCancel}
                className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
              >
                <Square className="w-3.5 h-3.5" />
                {t('Cancel', '取消')}
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <span className="text-xs text-slate-500 mr-1">{t('Quick Pairs:', '快捷对比组合：')}</span>
          {QUICK_PAIRS.map((pair) => (
            <button
              key={pair.id}
              type="button"
              onClick={() => applyQuickPair(pair.id)}
              className="px-2.5 py-1 text-xs font-medium rounded-md border border-slate-200 bg-slate-50 text-slate-700 hover:bg-slate-100 transition-colors whitespace-nowrap"
            >
              {isZh ? pair.titleZh : pair.title}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 md:grid-cols-6 gap-3">
          <div className="md:col-span-2">
            <label htmlFor="cmp-profile" className="block text-xs font-medium text-slate-700 mb-1">
              {t('Profile', '基准配置')}
            </label>
            <select
              id="cmp-profile"
              value={profile}
              onChange={(e) => handleProfileChange(e.target.value)}
              className="w-full h-9 px-2.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900"
            >
              {catalog.profiles.map((p) => (
                <option key={p.profile_id} value={p.profile_id}>
                  {p.profile_id}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="cmp-model" className="block text-xs font-medium text-slate-700 mb-1">
              Model
            </label>
            <select
              id="cmp-model"
              value={model}
              onChange={(e) => setModel(e.target.value)}
              className="w-full h-9 px-2.5 text-sm bg-white border border-slate-300 rounded-md text-slate-900"
            >
              {catalog.models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label htmlFor="cmp-gpu" className="block text-xs font-medium text-slate-700 mb-1">
              GPU / Parallel
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              <select
                id="cmp-gpu"
                value={gpu}
                onChange={(e) => setGpu(e.target.value)}
                className="h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
              >
                {catalog.gpus.map((g) => (
                  <option key={g.id} value={g.id}>
                    {g.id}
                  </option>
                ))}
              </select>
              <select
                aria-label="Parallel strategy"
                value={parallel}
                onChange={(e) => setParallel(e.target.value)}
                className="h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
              >
                {catalog.parallels.map((par) => (
                  <option key={par} value={par}>
                    {par}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label htmlFor="cmp-isl" className="block text-xs font-medium text-slate-700 mb-1">
              ISL / OSL
            </label>
            <div className="grid grid-cols-2 gap-1.5">
              <input
                id="cmp-isl"
                type="number"
                min={64}
                max={131072}
                aria-label="Input sequence length"
                value={isl}
                onChange={(e) => setIsl(safeParseInt(e.target.value, 0))}
                className="h-9 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
              />
              <input
                id="cmp-osl"
                type="number"
                min={16}
                max={32768}
                aria-label="Output sequence length"
                value={osl}
                onChange={(e) => setOsl(safeParseInt(e.target.value, 0))}
                className="h-9 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
              />
            </div>
          </div>

          <div>
            <label htmlFor="cmp-conc" className="block text-xs font-medium text-slate-700 mb-1">
              {t('Concurrencies', '并发度列表')}
            </label>
            <input
              id="cmp-conc"
              type="text"
              value={concText}
              onChange={(e) => setConcText(e.target.value)}
              className="w-full h-9 px-2.5 text-sm font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {renderModeGroup(t('Run A (Baseline)', '组 A（基准模式）'), labelA, setLabelA, modesA, setModesA)}
          {renderModeGroup(t('Run B (Candidate)', '组 B（对比模式）'), labelB, setLabelB, modesB, setModesB)}
        </div>

        {loading && (
          <div
            role="status"
            className="flex flex-wrap items-center justify-between gap-3 px-3.5 py-2.5 bg-slate-50 border border-slate-200 rounded-md text-xs"
          >
            <div className="flex items-center gap-2 min-w-0 flex-1">
              <span className="w-2 h-2 rounded-full bg-rose-600 animate-pulse shrink-0" />
              <span className="font-medium text-slate-900 truncate">
                {progress?.stage || 'Comparing modes'}
              </span>
              {progress && (progress.sim_calls > 0 || progress.cache_hits > 0) && (
                <span className="font-mono text-[11px] text-slate-600 truncate">
                  · {progress.sim_calls} .co sims · {progress.cache_hits} hits
                  {progress.last_kernel ? ` · ${progress.last_kernel}` : ''}
                </span>
              )}
            </div>
            <span className="font-mono tabular-nums text-slate-600 shrink-0">
              Elapsed {elapsedS}s
            </span>
          </div>
        )}

        {(formError || error) && (
          <div
            role="alert"
            className="flex items-start gap-2 p-3 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <div className="space-y-1 min-w-0 flex-1">
              <p className="font-mono break-words">{formError || error?.message}</p>
              {!formError && error?.details && (
                <details>
                  <summary className="text-rose-700 cursor-pointer select-none">
                    Show diagnostic traceback
                  </summary>
                  <pre className="mt-1.5 p-2 bg-white/80 border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto whitespace-pre-wrap">
                    {error.details}
                  </pre>
                </details>
              )}
            </div>
          </div>
        )}
      </form>

      {result ? (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">{t('Runtime Speedup (B over A)', '运行加速比 (B 相对 A)')}</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.speedup_b_over_a_x != null
                  ? `${formatFixed(result.speedup_b_over_a_x, 1)}x`
                  : '—'}
              </p>
              <p className="mt-1 text-xs font-mono text-slate-500">
                {formatFixed(result.elapsed_a_s, 3)}s vs {formatFixed(result.elapsed_b_s, 3)}s
              </p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">{t('Interactivity MAPE', '单用户交互速度 MAPE')}</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.inter_mape_pct != null ? `${formatFixed(result.inter_mape_pct, 2)}%` : '—'}
              </p>
              <p className="mt-1 text-xs text-slate-500">{t('Mean abs % divergence', '平均绝对百分比偏差')}</p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">{t('Tot/GPU MAPE', '单卡总吞吐 MAPE')}</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.tot_mape_pct != null ? `${formatFixed(result.tot_mape_pct, 2)}%` : '—'}
              </p>
              <p className="mt-1 text-xs text-slate-500">{t('Throughput divergence', '吞吐量平均偏差')}</p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">{t('Compared Points', '对比并发点数')}</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.matched_points ?? result.rows.length}
              </p>
              <p className="mt-1 text-xs text-slate-500 truncate">
                {result.label_a} vs {result.label_b}
              </p>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
              <h3 className="text-sm font-semibold text-slate-900">
                {t(
                  `Total Throughput / GPU Comparison (${result.label_a} vs ${result.label_b})`,
                  `单卡总吞吐量对比 (${result.label_a} vs ${result.label_b})`
                )}
              </h3>
              <p className="text-[11px] font-mono text-slate-500">
                A: {summarizeModes(result.modes_a)} · B: {summarizeModes(result.modes_b)}
              </p>
            </div>
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartRows} margin={{ top: 8, right: 16, left: 4, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="concurrency" tick={{ fontSize: 12, fill: '#475569' }} />
                  <YAxis tick={{ fontSize: 12, fill: '#475569' }} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#ffffff',
                      borderColor: '#e2e8f0',
                      borderRadius: '6px',
                      fontSize: '12px',
                      fontFamily: 'IBM Plex Mono, monospace',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar
                    dataKey="aTot"
                    name={`${result.label_a} Tot/GPU`}
                    fill="#0f172a"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                  <Bar
                    dataKey="bTot"
                    name={`${result.label_b} Tot/GPU`}
                    fill="#be123c"
                    radius={[4, 4, 0, 0]}
                    isAnimationActive={false}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3.5 border-b border-slate-200">
              <h3 className="text-sm font-semibold text-slate-900">Per-Concurrency Delta Table</h3>
            </div>
            <div className="overflow-x-auto">
              {(() => {
                const sortedRows = sortRows(result.rows, tableSort, {
                  conc: (r) => r.concurrency ?? r.point_label ?? '',
                  a_inter: (r) => r.a_interactivity ?? 0,
                  b_inter: (r) => r.b_interactivity ?? 0,
                  inter_diff: (r) => r.inter_diff_pct ?? 0,
                  a_tot: (r) => r.a_tot_tok_s_gpu ?? 0,
                  b_tot: (r) => r.b_tot_tok_s_gpu ?? 0,
                  tot_diff: (r) => r.tot_diff_pct ?? 0,
                  ttft: (r) => r.a_ttft_p50_ms ?? 0,
                });
                return (
                  <table className="w-full text-xs text-left border-collapse">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                        <SortableTh
                          label="Conc"
                          sortKey="conc"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          className="py-2.5 px-4"
                        />
                        <SortableTh
                          label={`${result.label_a} Inter`}
                          sortKey="a_inter"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label={`${result.label_b} Inter`}
                          sortKey="b_inter"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label="Inter Diff%"
                          sortKey="inter_diff"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label={`${result.label_a} Tot/GPU`}
                          sortKey="a_tot"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label={`${result.label_b} Tot/GPU`}
                          sortKey="b_tot"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label="Tot Diff%"
                          sortKey="tot_diff"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-3"
                        />
                        <SortableTh
                          label="TTFT P50 (A / B ms)"
                          sortKey="ttft"
                          sort={tableSort}
                          onSort={(k) => setTableSort((p) => toggleSort(p, k))}
                          align="right"
                          className="py-2.5 px-4"
                        />
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                      {sortedRows.map((r, idx) => {
                        const rowLabel =
                          r.point_label != null && r.point_label !== ''
                            ? /^\d+$/.test(r.point_label)
                              ? `C=${r.point_label}`
                              : r.point_label
                            : r.concurrency != null
                              ? `C=${r.concurrency}`
                              : `#${idx + 1}`;
                        return (
                          <tr key={`${rowLabel}-${idx}`} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-semibold text-slate-900">{rowLabel}</td>
                            <td className="py-2.5 px-3 text-right text-slate-700">
                              {formatFixed(r.a_interactivity, 2)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-900">
                              {formatFixed(r.b_interactivity, 2)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-amber-700">
                              {formatSignedPct(r.inter_diff_pct, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-700">
                              {formatFixed(r.a_tot_tok_s_gpu, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-900">
                              {formatFixed(r.b_tot_tok_s_gpu, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-rose-700">
                              {formatSignedPct(r.tot_diff_pct, 1)}
                            </td>
                            <td className="py-2.5 px-4 text-right text-slate-700">
                              {formatFixed(r.a_ttft_p50_ms, 1)} / {formatFixed(r.b_ttft_p50_ms, 1)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                );
              })()}
            </div>
          </div>
        </>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
          <p className="text-sm font-medium text-slate-800">
            {t('Ready to run a cross-mode comparison', '跨模式对比分析已就绪')}
          </p>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            {t(
              'Pick a quick pair above or customize Run A / Run B modes, then click "Run Comparison" to evaluate accuracy vs runtime speedup.',
              '选择上方的快捷对比组合，或自定义组 A / 组 B 的分层模式，然后点击「运行对比」量化精度与加速比。'
            )}
          </p>
        </div>
      )}
    </div>
  );
};
