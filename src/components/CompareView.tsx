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
import { GitCompare, AlertCircle } from 'lucide-react';
import type {
  CatalogResponse,
  CompareRequest,
  ComparisonReport,
  LayerMode,
  ModuleModes,
} from '../types';
import { formatFixed, formatSignedPct, parseConcurrencies } from '../utils/simFormat';

interface CompareViewProps {
  catalog: CatalogResponse;
  result: ComparisonReport | null;
  loading: boolean;
  error: string | null;
  onCompare: (req: CompareRequest) => void;
}

const LAYERS: Array<{ key: keyof ModuleModes; label: string }> = [
  { key: 'framework_graph', label: 'L3 Framework' },
  { key: 'kernel_isa', label: 'L2 Kernel ISA' },
  { key: 'microarch', label: 'L1 Microarch' },
  { key: 'serving', label: 'L4 Serving' },
];

export const CompareView: React.FC<CompareViewProps> = ({
  catalog,
  result,
  loading,
  error,
  onCompare,
}) => {
  const [profile, setProfile] = useState('inferencex_dsr1_mi300x_sglang_v0519');
  const [model, setModel] = useState('deepseek-r1-671b');
  const [gpu, setGpu] = useState('mi300x');
  const [parallel, setParallel] = useState('ep8');
  const [concText, setConcText] = useState('9, 17, 28');
  const [labelA, setLabelA] = useState('DES-cycle');
  const [labelB, setLabelB] = useState('SteadyState-fast');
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

  const handleRun = (e: React.FormEvent) => {
    e.preventDefault();
    const parsed = parseConcurrencies(concText);
    if (parsed.length === 0) {
      setFormError('Enter at least one valid concurrency integer.');
      return;
    }
    setFormError(null);
    onCompare({
      profile,
      model,
      gpu,
      parallel,
      concurrencies: parsed,
      isl: 8192,
      osl: 1024,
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
        {LAYERS.map((l) => (
          <div
            key={l.key}
            className="flex items-center justify-between bg-white border border-slate-200 rounded px-2.5 py-1.5 text-xs"
          >
            <span className="text-slate-700">{l.label}</span>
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
          </div>
        ))}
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
              Cross-Mode Fidelity Comparison
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Run two per-layer mode combinations on the same hardware and workload to quantify
              accuracy vs runtime speedup.
            </p>
          </div>
          <button
            type="submit"
            disabled={loading}
            className="h-9 px-4 inline-flex items-center gap-2 text-sm font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <GitCompare className="w-4 h-4" />
            {loading ? 'Comparing Modes...' : 'Run Comparison'}
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
          <div className="md:col-span-2">
            <label htmlFor="cmp-profile" className="block text-xs font-medium text-slate-700 mb-1">
              Profile
            </label>
            <select
              id="cmp-profile"
              value={profile}
              onChange={(e) => setProfile(e.target.value)}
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
            <label htmlFor="cmp-conc" className="block text-xs font-medium text-slate-700 mb-1">
              Concurrencies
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
          {renderModeGroup('Run A (Baseline)', labelA, setLabelA, modesA, setModesA)}
          {renderModeGroup('Run B (Candidate)', labelB, setLabelB, modesB, setModesB)}
        </div>

        {(formError || error) && (
          <div
            role="alert"
            className="flex items-start gap-2 p-3 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-md"
          >
            <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
            <span>{formError || error}</span>
          </div>
        )}
      </form>

      {result ? (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">Runtime Speedup (B over A)</p>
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
              <p className="text-xs text-slate-500">Interactivity MAPE</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.inter_mape_pct != null ? `${formatFixed(result.inter_mape_pct, 2)}%` : '—'}
              </p>
              <p className="mt-1 text-xs text-slate-500">Mean abs % divergence</p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">Tot/GPU MAPE</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.tot_mape_pct != null ? `${formatFixed(result.tot_mape_pct, 2)}%` : '—'}
              </p>
              <p className="mt-1 text-xs text-slate-500">Throughput divergence</p>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-4">
              <p className="text-xs text-slate-500">Compared Points</p>
              <p className="mt-1.5 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                {result.matched_points ?? result.rows.length}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {result.label_a} vs {result.label_b}
              </p>
            </div>
          </div>

          <div className="bg-white border border-slate-200 rounded-lg p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-4">
              Total Throughput / GPU Comparison ({result.label_a} vs {result.label_b})
            </h3>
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
              <table className="w-full text-xs text-left border-collapse">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <th className="py-2.5 px-4 font-medium">Conc</th>
                    <th className="py-2.5 px-3 font-medium text-right">{result.label_a} Inter</th>
                    <th className="py-2.5 px-3 font-medium text-right">{result.label_b} Inter</th>
                    <th className="py-2.5 px-3 font-medium text-right">Inter Diff%</th>
                    <th className="py-2.5 px-3 font-medium text-right">{result.label_a} Tot/GPU</th>
                    <th className="py-2.5 px-3 font-medium text-right">{result.label_b} Tot/GPU</th>
                    <th className="py-2.5 px-3 font-medium text-right">Tot Diff%</th>
                    <th className="py-2.5 px-4 font-medium text-right">TTFT P50 (A / B ms)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                  {result.rows.map((r, idx) => {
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
            </div>
          </div>
        </>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center space-y-2">
          <p className="text-sm font-medium text-slate-800">Ready to run a cross-mode comparison</p>
          <p className="text-xs text-slate-500 max-w-md mx-auto">
            Click &ldquo;Run Comparison&rdquo; above to compare Discrete-Event Simulation (
            <span className="font-mono">serving=cycle</span>) against Steady-State Mean-Field (
            <span className="font-mono">serving=fast</span>).
          </p>
        </div>
      )}
    </div>
  );
};
