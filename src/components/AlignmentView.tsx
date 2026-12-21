import React, { useState } from 'react';
import { RefreshCw, CheckCircle2, XCircle, AlertCircle, Square } from 'lucide-react';
import type { AlignmentReport, ApiErrorState, JobProgress, LayerMode } from '../types';
import { formatFixed, formatSignedPct } from '../utils/simFormat';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SortableTh } from './SortableTh';
import { useI18n } from '../i18n/I18nContext';

interface AlignmentViewProps {
  report: AlignmentReport | null;
  source: string;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  onRunBenchmark: (opts: {
    kernel_mode: LayerMode;
    microarch_mode: LayerMode;
    serving_mode: LayerMode;
  }) => void;
  onCancel: () => void;
}

export const AlignmentView: React.FC<AlignmentViewProps> = ({
  report,
  source,
  loading,
  elapsedS,
  progress,
  error,
  onRunBenchmark,
  onCancel,
}) => {
  const { t } = useI18n();
  const [servingMode, setServingMode] = useState<LayerMode>('cycle');
  const [ax1Sort, setAx1Sort] = useState<SortState | null>(null);
  const [ax2Sort, setAx2Sort] = useState<SortState | null>(null);
  const [ax3Sort, setAx3Sort] = useState<SortState | null>(null);
  const [ax4Sort, setAx4Sort] = useState<SortState | null>(null);
  const [ax6Sort, setAx6Sort] = useState<SortState | null>(null);
  const [ax7Sort, setAx7Sort] = useState<SortState | null>(null);

  const axesSummary = [
    {
      id: 'axis0',
      title: report?.axis0?.axis ?? 'Axis 0: Launch Command Audit',
      ok: report?.axis0?.accuracy_ok ?? false,
      detail: `${report?.axis0?.cases.length ?? 0} profiles audited`,
    },
    {
      id: 'axis1',
      title: report?.axis1?.axis ?? 'Axis 1: InferenceX DeepSeek-R1',
      ok: report?.axis1?.accuracy_ok ?? false,
      detail: `Inter MAPE ${formatFixed(report?.axis1?.interactivity_mape_pct, 1)}% · Tot MAPE ${formatFixed(report?.axis1?.tot_per_chip_mape_pct, 1)}%`,
    },
    {
      id: 'axis2',
      title: report?.axis2?.axis ?? 'Axis 2: GLM-5.3 DP8+EP8 vs TP8',
      ok: report?.axis2?.accuracy_ok ?? false,
      detail: report?.axis2?.smoke_only
        ? 'SMOKE (truncated workload)'
        : report?.axis2?.sign_match_ok
          ? report?.axis2?.worst_abs_err_pp != null
            ? `Signs matched · Worst Δ ${formatFixed(report.axis2.worst_abs_err_pp, 1)} pp`
            : 'Crossover signs matched'
          : 'Crossover sign mismatch',
    },
    {
      id: 'axis3',
      title: report?.axis3?.axis ?? 'Axis 3: QuickReduce Compression',
      ok: report?.axis3?.accuracy_ok ?? false,
      detail: `INT4 MAPE ${formatFixed(report?.axis3?.int4_mape_pct, 1)}% · INT3 MAPE ${formatFixed(report?.axis3?.int3_mape_pct, 1)}%`,
    },
    {
      id: 'axis4',
      title: report?.axis4?.axis ?? 'Axis 4: DeepSeek-V3 NEXTN MTP',
      ok: report?.axis4?.accuracy_ok ?? false,
      detail: report?.axis4?.all_in_band ? 'All concurrencies in target band' : 'Out of band',
    },
    {
      id: 'axis5',
      title: report?.axis5?.axis ?? 'Axis 5: Kimi-K2.5 Decode MLA',
      ok: report?.axis5?.accuracy_ok ?? false,
      detail: `C1 Err ${formatSignedPct(report?.axis5?.c1_err_pct, 1)} · Scale Err ${formatSignedPct(report?.axis5?.scale_err_pct, 1)}`,
    },
    ...(report?.axis6
      ? [
          {
            id: 'axis6',
            title: report.axis6.axis ?? 'Axis 6: Blind Validation — Llama-3.3-70B',
            ok: report.axis6.accuracy_ok ?? false,
            detail: `Blind MAPE ${formatFixed(report.axis6.mape_pct, 1)}% · ${report.axis6.cases.length} Pareto points`,
          },
        ]
      : []),
    ...(report?.axis7
      ? [
          {
            id: 'axis7',
            title: report.axis7.axis ?? 'Axis 7: Blind Validation — MI355X FP4 / PD / FlyDSL',
            ok: report.axis7.accuracy_ok ?? false,
            detail: `FP4/FP8 MAPE ${formatFixed(report.axis7.fp4_fp8_mape_pct, 1)}% · 72g PD + FlyDSL`,
          },
        ]
      : []),
  ];

  const passCount = axesSummary.filter((a) => a.ok).length;
  const totalAxes = axesSummary.length;

  return (
    <div className="space-y-6">
      <div className="bg-white border border-slate-200 rounded-lg p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            {t('8-Axis Silicon Alignment & Blind Validation Suite', '8 轴芯片实测对齐与盲测验证基准套件')}
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            {t('Source:', '数据来源：')} <span className="font-mono text-slate-700">{source}</span>
            {report && (
              <>
                {' · '}{t('Mode', '模式')} <span className="font-mono text-slate-700">{report.mode}</span>
                {' · '}{t('Wall time', '耗时')}{' '}
                <span className="font-mono tabular-nums text-slate-700">
                  {formatFixed(report.elapsed_s, 2)}s
                </span>
                {' · '}
                <span className="font-mono tabular-nums text-slate-700">
                  {t(`${passCount}/${totalAxes} axes passing`, `${passCount}/${totalAxes} 项基准通过`)}
                </span>
              </>
            )}
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <div className="flex items-center bg-slate-100 p-0.5 rounded-md">
            <button
              type="button"
              onClick={() => setServingMode('cycle')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                servingMode === 'cycle'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('DES (cycle)', 'DES 周期调度')}
            </button>
            <button
              type="button"
              onClick={() => setServingMode('fast')}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                servingMode === 'fast'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {t('Steady (fast)', '稳态快速 (fast)')}
            </button>
          </div>

          <button
            type="button"
            disabled={loading}
            onClick={() =>
              onRunBenchmark({
                kernel_mode: 'fast',
                microarch_mode: 'fast',
                serving_mode: servingMode,
              })
            }
            className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            {loading
              ? t(`Running (${elapsedS}s)...`, `基准测试运行中 (${elapsedS}s)...`)
              : t('Re-run Benchmark', '重新运行基准')}
          </button>
          {loading && (
            <button
              type="button"
              onClick={onCancel}
              className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              <Square className="w-3.5 h-3.5" />
              {t('Cancel', '取消')}
            </button>
          )}
        </div>
      </div>

      {loading && progress && (
        <div
          role="status"
          className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 bg-white border border-slate-200 rounded-lg text-xs"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="w-2 h-2 rounded-full bg-rose-600 animate-pulse shrink-0" />
            <span className="font-medium text-slate-900 truncate">{progress.stage}</span>
          </div>
          <span className="font-mono tabular-nums text-slate-600 shrink-0">
            Elapsed {elapsedS}s
          </span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 p-4 text-xs text-rose-800 bg-rose-50 border border-rose-200 rounded-lg"
        >
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <div className="space-y-1 min-w-0 flex-1">
            <p className="font-mono break-words">{error.message}</p>
            {error.details && (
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

      {report ? (
        <>
          {/* Axis Status Grid */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {axesSummary.map((ax) => (
              <div
                key={ax.id}
                className="bg-white border border-slate-200 rounded-lg p-4 flex flex-col justify-between gap-3"
              >
                <div className="flex items-start justify-between gap-2">
                  <h3 className="text-xs font-semibold text-slate-900 leading-snug">{ax.title}</h3>
                  <span
                    className={`inline-flex items-center gap-1 text-xs font-medium shrink-0 ${
                      ax.ok ? 'text-emerald-700' : 'text-rose-700'
                    }`}
                  >
                    {ax.ok ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <XCircle className="w-3.5 h-3.5" />
                    )}
                    {ax.ok ? t('Pass', '通过') : t('Needs Calibration', '待校准')}
                  </span>
                </div>
                <p className="text-xs font-mono text-slate-600 tabular-nums">{ax.detail}</p>
              </div>
            ))}
          </div>

          {/* Axis 1: InferenceX DeepSeek-R1 Table */}
          {report.axis1 && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">{report.axis1.axis}</h3>
                <span className="text-xs font-mono text-slate-600">
                  Monotonic: {report.axis1.monotonic_scaling_ok ? 'Yes' : 'No'}
                </span>
              </div>
              <div className="overflow-x-auto">
                {(() => {
                  const sorted = sortRows(report.axis1.cases, ax1Sort, {
                    gpu: (c) => c.gpu,
                    conc: (c) => c.concurrency,
                    ref_inter: (c) => c.ref_interactivity,
                    sim_inter: (c) => c.sim_interactivity,
                    inter_err: (c) => c.interactivity_err_pct,
                    ref_tot: (c) => c.ref_tot_per_chip,
                    sim_tot: (c) => c.sim_tot_per_chip,
                    tot_err: (c) => c.tot_per_chip_err_pct,
                  });
                  return (
                    <table className="w-full text-xs text-left border-collapse">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                          <SortableTh label="GPU" sortKey="gpu" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                          <SortableTh label="Conc" sortKey="conc" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Ref Inter" sortKey="ref_inter" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Sim Inter" sortKey="sim_inter" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Inter Err%" sortKey="inter_err" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Ref Tot/Chip" sortKey="ref_tot" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Sim Tot/Chip" sortKey="sim_tot" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Tot Err%" sortKey="tot_err" sort={ax1Sort} onSort={(k) => setAx1Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {sorted.map((c, idx) => (
                          <tr key={`${c.gpu}-${c.concurrency}-${idx}`} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-semibold uppercase text-slate-900">
                              {c.gpu}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-700">C={c.concurrency}</td>
                            <td className="py-2.5 px-3 text-right text-slate-600">
                              {formatFixed(c.ref_interactivity, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-900">
                              {formatFixed(c.sim_interactivity, 2)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-amber-700">
                              {formatSignedPct(c.interactivity_err_pct, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-600">
                              {formatFixed(c.ref_tot_per_chip, 0)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-900">
                              {formatFixed(c.sim_tot_per_chip, 1)}
                            </td>
                            <td className="py-2.5 px-4 text-right text-amber-700">
                              {formatSignedPct(c.tot_per_chip_err_pct, 1)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  );
                })()}
              </div>
            </div>
          )}

          {/* Axis 2 & Axis 3 Side-by-Side */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {report.axis2 && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200">
                  <h3 className="text-sm font-semibold text-slate-900">{report.axis2.axis}</h3>
                </div>
                <div className="overflow-x-auto">
                  {(() => {
                    const sorted = sortRows(report.axis2.cases, ax2Sort, {
                      workload: (c) => c.workload,
                      ref_delta: (c) => c.ref_dp8ep8_vs_tp8_pct,
                      sim_delta: (c) => c.sim_dp8ep8_vs_tp8_pct,
                      preempt: (c) => (c.tp8_preemptions ?? 0) + (c.dep_preemptions ?? 0),
                    });
                    return (
                      <table className="w-full text-xs text-left border-collapse">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                            <SortableTh label="Workload" sortKey="workload" sort={ax2Sort} onSort={(k) => setAx2Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                            <SortableTh label="Ref Delta" sortKey="ref_delta" sort={ax2Sort} onSort={(k) => setAx2Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                            <SortableTh label="Sim Delta" sortKey="sim_delta" sort={ax2Sort} onSort={(k) => setAx2Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                            <SortableTh label="Preempt (TP8/DEP)" sortKey="preempt" sort={ax2Sort} onSort={(k) => setAx2Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {sorted.map((c) => (
                            <tr key={c.workload} className="hover:bg-slate-50/70">
                              <td className="py-2.5 px-4 font-sans font-medium text-slate-900">
                                {c.workload}
                              </td>
                              <td className="py-2.5 px-3 text-right text-slate-600">
                                {formatSignedPct(c.ref_dp8ep8_vs_tp8_pct, 1)}
                              </td>
                              <td
                                className={`py-2.5 px-3 text-right font-medium ${
                                  c.sign_match ? 'text-emerald-700' : 'text-rose-700'
                                }`}
                              >
                                {formatSignedPct(c.sim_dp8ep8_vs_tp8_pct, 1)}
                              </td>
                              <td className="py-2.5 px-4 text-right text-slate-700">
                                {c.tp8_preemptions} / {c.dep_preemptions}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    );
                  })()}
                </div>
              </div>
            )}

            {report.axis3 && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200">
                  <h3 className="text-sm font-semibold text-slate-900">{report.axis3.axis}</h3>
                </div>
                <div className="overflow-x-auto">
                  {(() => {
                    const sorted = sortRows(report.axis3.cases, ax3Sort, {
                      model: (c) => c.model,
                      int4: (c) => c.sim_int4_speedup,
                      int3: (c) => c.sim_int3_speedup,
                    });
                    return (
                      <table className="w-full text-xs text-left border-collapse">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                            <SortableTh label="Model" sortKey="model" sort={ax3Sort} onSort={(k) => setAx3Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                            <SortableTh label="INT4 (Ref / Sim)" sortKey="int4" sort={ax3Sort} onSort={(k) => setAx3Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                            <SortableTh label="INT3 (Ref / Sim)" sortKey="int3" sort={ax3Sort} onSort={(k) => setAx3Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {sorted.map((c) => (
                            <tr key={c.model} className="hover:bg-slate-50/70">
                              <td className="py-2.5 px-4 font-medium text-slate-900">{c.model}</td>
                              <td className="py-2.5 px-3 text-right text-slate-700">
                                {formatFixed(c.ref_int4_speedup, 3)}x /{' '}
                                <span className="text-slate-900 font-medium">
                                  {formatFixed(c.sim_int4_speedup, 3)}x
                                </span>
                              </td>
                              <td className="py-2.5 px-4 text-right text-slate-700">
                                {formatFixed(c.ref_int3_speedup, 3)}x /{' '}
                                <span className="text-slate-900 font-medium">
                                  {formatFixed(c.sim_int3_speedup, 3)}x
                                </span>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    );
                  })()}
                </div>
              </div>
            )}
          </div>

          {/* Axis 4 & Axis 0 */}
          {report.axis4 && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200">
                <h3 className="text-sm font-semibold text-slate-900">{report.axis4.axis}</h3>
              </div>
              <div className="overflow-x-auto">
                {(() => {
                  const sorted = sortRows(report.axis4.cases, ax4Sort, {
                    conc: (c) => c.concurrency,
                    base: (c) => c.base_output_tok_s,
                    mtp: (c) => c.mtp_output_tok_s,
                    speedup: (c) => c.sim_speedup,
                    band: (c) => c.ref_speedup_band[0],
                    status: (c) => (c.in_band ? 1 : 0),
                  });
                  return (
                    <table className="w-full text-xs text-left border-collapse">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                          <SortableTh label="Concurrency" sortKey="conc" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                          <SortableTh label="Baseline (tok/s)" sortKey="base" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="MTP (tok/s)" sortKey="mtp" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Sim Speedup" sortKey="speedup" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Target Band" sortKey="band" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Status" sortKey="status" sort={ax4Sort} onSort={(k) => setAx4Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {sorted.map((c) => (
                          <tr key={c.concurrency} className="hover:bg-slate-50/70">
                            <td className="py-2.5 px-4 font-semibold text-slate-900">
                              C={c.concurrency}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-700">
                              {formatFixed(c.base_output_tok_s, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-900">
                              {formatFixed(c.mtp_output_tok_s, 1)}
                            </td>
                            <td className="py-2.5 px-3 text-right font-semibold text-slate-900">
                              {formatFixed(c.sim_speedup, 2)}x
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-600">
                              {c.ref_speedup_band[0]}x – {c.ref_speedup_band[1]}x
                            </td>
                            <td
                              className={`py-2.5 px-4 text-right font-sans font-medium ${
                                c.in_band ? 'text-emerald-700' : 'text-rose-700'
                              }`}
                            >
                              {c.in_band ? 'In Band' : 'Out of Band'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  );
                })()}
              </div>
            </div>
          )}

          {/* Axis 5 & Axis 6 Side-by-Side */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {report.axis5 && report.axis5.cases.length >= 2 && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200">
                  <h3 className="text-sm font-semibold text-slate-900">{report.axis5.axis}</h3>
                </div>
                <div className="p-5 space-y-3 text-xs text-slate-700">
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <span>C=1 Output Throughput (4x MI350X TP=4)</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      Ref {formatFixed(report.axis5.cases[0].ref_c1_out, 2)} vs Sim{' '}
                      {formatFixed(report.axis5.cases[0].sim_c1_out, 2)} tok/s (
                      {formatSignedPct(report.axis5.cases[0].c1_err_pct, 1)})
                    </span>
                  </div>
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <span>C=16 Output Throughput</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      Ref {formatFixed(report.axis5.cases[0].ref_c16_out, 2)} vs Sim{' '}
                      {formatFixed(report.axis5.cases[0].sim_c16_out, 2)} tok/s (
                      {formatSignedPct(report.axis5.cases[0].c16_err_pct, 1)})
                    </span>
                  </div>
                  <div className="flex items-center justify-between border-b border-slate-100 pb-2.5">
                    <span>C=1 to C=16 Scaling Ratio</span>
                    <span className="font-mono tabular-nums text-slate-900">
                      Ref {formatFixed(report.axis5.cases[0].ref_ratio, 2)}x vs Sim{' '}
                      {formatFixed(report.axis5.cases[0].sim_ratio, 2)}x (
                      {formatSignedPct(report.axis5.cases[0].scale_err_pct, 1)})
                    </span>
                  </div>
                  <div className="flex items-center justify-between">
                    <span>Fused Decode MLA Gain (C=1)</span>
                    <span className="font-mono tabular-nums text-emerald-700 font-medium">
                      +{formatFixed(report.axis5.cases[1].fused_gain_pct, 1)}% (
                      {formatFixed(report.axis5.cases[1].sim_unfused_out, 2)} →{' '}
                      {formatFixed(report.axis5.cases[1].sim_fused_out, 2)} tok/s)
                    </span>
                  </div>
                </div>
              </div>
            )}

            {report.axis6 && report.axis6.cases.length > 0 && (
              <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                  <h3 className="text-sm font-semibold text-slate-900">{report.axis6.axis}</h3>
                  <span className="text-xs font-mono text-slate-600 tabular-nums">
                    MAPE {formatFixed(report.axis6.mape_pct, 2)}%
                  </span>
                </div>
                <div className="overflow-x-auto">
                  {(() => {
                    const sorted = sortRows(report.axis6.cases, ax6Sort, {
                      case: (c) => c.case,
                      ref: (c) => c.ref_tot_per_chip,
                      sim: (c) => c.sim_tot_per_chip,
                      err: (c) => c.err_pct,
                    });
                    return (
                      <table className="w-full text-xs text-left border-collapse">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                            <SortableTh label="Configuration" sortKey="case" sort={ax6Sort} onSort={(k) => setAx6Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                            <SortableTh label="Ref Tot/Chip" sortKey="ref" sort={ax6Sort} onSort={(k) => setAx6Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                            <SortableTh label="Sim Tot/Chip" sortKey="sim" sort={ax6Sort} onSort={(k) => setAx6Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                            <SortableTh label="Err%" sortKey="err" sort={ax6Sort} onSort={(k) => setAx6Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                          {sorted.map((c) => (
                            <tr key={c.case} className="hover:bg-slate-50/70">
                              <td className="py-2.5 px-4 font-sans font-medium text-slate-900">
                                {c.case}
                              </td>
                              <td className="py-2.5 px-3 text-right text-slate-600">
                                {formatFixed(c.ref_tot_per_chip, 0)}
                              </td>
                              <td className="py-2.5 px-3 text-right text-slate-900">
                                {formatFixed(c.sim_tot_per_chip, 1)}
                              </td>
                              <td className="py-2.5 px-4 text-right text-amber-700">
                                {formatSignedPct(c.err_pct, 1)}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    );
                  })()}
                </div>
              </div>
            )}
          </div>

          {/* Axis 7: Blind Validation — MI355X FP4/FP8, 72-GPU PD Disagg & FlyDSL */}
          {report.axis7 && report.axis7.cases.length > 0 && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <div className="px-5 py-3.5 border-b border-slate-200 flex items-center justify-between">
                <h3 className="text-sm font-semibold text-slate-900">{report.axis7.axis}</h3>
                <span className="text-xs font-mono text-slate-600 tabular-nums">
                  FP4/FP8 MAPE {formatFixed(report.axis7.fp4_fp8_mape_pct, 2)}%
                </span>
              </div>
              <div className="overflow-x-auto">
                {(() => {
                  const sorted = sortRows(report.axis7.cases, ax7Sort, {
                    metric: (c) => c.metric,
                    ref: (c) => c.ref ?? c.ref_tpot_reduction_pct ?? 0,
                    sim: (c) => c.sim ?? c.sim_tpot_reduction_pct ?? 0,
                    err: (c) => c.err_pct ?? 0,
                  });
                  return (
                    <table className="w-full text-xs text-left border-collapse">
                      <thead>
                        <tr className="bg-slate-50 border-b border-slate-200 text-slate-600">
                          <SortableTh label="Benchmark Case" sortKey="metric" sort={ax7Sort} onSort={(k) => setAx7Sort((p) => toggleSort(p, k))} className="py-2.5 px-4" />
                          <SortableTh label="Reference" sortKey="ref" sort={ax7Sort} onSort={(k) => setAx7Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Simulated" sortKey="sim" sort={ax7Sort} onSort={(k) => setAx7Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-3" />
                          <SortableTh label="Delta / Notes" sortKey="err" sort={ax7Sort} onSort={(k) => setAx7Sort((p) => toggleSort(p, k))} align="right" className="py-2.5 px-4" />
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                        {sorted.map((c) => {
                          const isFlydsl = c.sim_tpot_reduction_pct != null;
                          return (
                            <tr key={c.metric} className="hover:bg-slate-50/70">
                              <td className="py-2.5 px-4 font-sans font-medium text-slate-900">
                                {c.metric}
                              </td>
                              <td className="py-2.5 px-3 text-right text-slate-600">
                                {isFlydsl
                                  ? `-${formatFixed(c.ref_tpot_reduction_pct, 0)}% TPOT / -${formatFixed(c.ref_ttft_reduction_pct, 0)}% TTFT`
                                  : formatFixed(c.ref, 0)}
                              </td>
                              <td className="py-2.5 px-3 text-right text-slate-900">
                                {isFlydsl
                                  ? `-${formatFixed(c.sim_tpot_reduction_pct, 1)}% TPOT / -${formatFixed(c.sim_ttft_reduction_pct, 1)}% TTFT`
                                  : formatFixed(c.sim, 1)}
                              </td>
                              <td className="py-2.5 px-4 text-right text-amber-700">
                                {isFlydsl
                                  ? 'Trend Match'
                                  : c.fp4_vs_fp8_gain_pct != null
                                    ? `${formatSignedPct(c.err_pct, 1)} (FP4 +${formatFixed(c.fp4_vs_fp8_gain_pct, 1)}%)`
                                    : c.pd_interactivity != null
                                      ? `${formatSignedPct(c.err_pct, 1)} (@ ${formatFixed(c.pd_interactivity, 1)}u vs ${formatFixed(c.coloc_at_50u, 0)} coloc)`
                                      : formatSignedPct(c.err_pct, 1)}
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
          )}
        </>
      ) : (
        <div className="bg-white border border-slate-200 rounded-lg p-10 text-center text-sm text-slate-500">
          {loading
            ? t('Loading alignment report...', '正在加载 8 轴对齐基准报告...')
            : t('No alignment report available.', '暂无可用的对齐基准报告。')}
        </div>
      )}
    </div>
  );
};
