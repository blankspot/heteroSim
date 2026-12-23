import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Download,
  FileSearch,
  Layers,
  Microscope,
  Network,
} from 'lucide-react';
import type {
  ArtifactEntry,
  E2EPipelineReport,
  MicroscopePointReport,
  MicroscopeReport,
} from '../types';
import { formatFixed } from '../utils/simFormat';
import { downloadArtifactViaFetch } from '../utils/download';
import { useI18n } from '../i18n/I18nContext';
import { LockstepTimelinePanel } from './LockstepTimelinePanel';
import { CommBlockingSwimlane } from './CommBlockingSwimlane';

interface MicroscopeResultPanelProps {
  report: E2EPipelineReport;
  microscopeReport?: MicroscopeReport | null;
  artifacts?: ArtifactEntry[];
  defaultGpuArch?: string;
  defaultNumGpus?: number;
  onInspectArtifact: (artifact: ArtifactEntry) => void;
  onSwitchToFullCycle?: () => void;
  onEnableLockstepInConfig?: (numGpus?: number) => void;
}

function shortBasename(p?: string): string {
  if (!p) return '—';
  const parts = p.split('/');
  return parts[parts.length - 1] || p;
}

function findArtifactBySuffix(
  artifacts: ArtifactEntry[] | undefined,
  suffix: string
): ArtifactEntry | undefined {
  if (!artifacts || !suffix) return undefined;
  return artifacts.find(
    (a) => a.rel_path.endsWith(suffix) || a.name === suffix || a.abs_path === suffix
  );
}

export const MicroscopeResultPanel: React.FC<MicroscopeResultPanelProps> = ({
  report,
  microscopeReport,
  artifacts,
  defaultGpuArch,
  defaultNumGpus,
  onInspectArtifact,
  onSwitchToFullCycle,
  onEnableLockstepInConfig,
}) => {
  const { t } = useI18n();
  const [selectedPointIdx, setSelectedPointIdx] = useState(0);

  const ks = report.kernel_summary;
  const msSummary = ks?.microscope ?? null;
  const msError = ks?.microscope_error ?? null;
  const cfgAudit = ks?.cfg_comm_audit ?? null;
  const missingOps = microscopeReport?.missing_operators ?? ks?.missing_operators ?? [];
  const missingCount =
    microscopeReport?.missing_operator_count ?? ks?.missing_operator_count ?? missingOps.length;

  const points: MicroscopePointReport[] = microscopeReport?.points ?? [];
  const lockstepReport = microscopeReport?.lockstep_layer ?? null;
  const hasLockstep = Boolean(lockstepReport || ks?.lockstep_layer);

  const [subView, setSubView] = useState<'microscope' | 'lockstep'>(() =>
    lockstepReport && points.length === 0 ? 'lockstep' : 'microscope'
  );

  const activePoint: MicroscopePointReport | null =
    points.length > 0 ? points[Math.min(selectedPointIdx, points.length - 1)] : null;

  const accounting = microscopeReport?.accounting ?? msSummary?.accounting ?? null;
  const strictMode = Boolean(
    microscopeReport?.strict_layer_trace ?? msSummary?.strict_layer_trace ?? report.config?.strict_layer_trace
  );

  const stage4dArtifactIo = useMemo(() => {
    const p = activePoint?.stage_4d?.io_study_path;
    return findArtifactBySuffix(artifacts, p ? shortBasename(p) : 'io_study.json');
  }, [artifacts, activePoint?.stage_4d?.io_study_path]);

  const stage4dArtifactPerfetto = useMemo(() => {
    const p = activePoint?.stage_4d?.perfetto_path;
    return findArtifactBySuffix(artifacts, p ? shortBasename(p) : 'perfetto_timeline.json');
  }, [artifacts, activePoint?.stage_4d?.perfetto_path]);

  const microscopeJsonArtifact = useMemo(
    () => findArtifactBySuffix(artifacts, 'microscope_report.json'),
    [artifacts]
  );

  const hasMicroscopeData = Boolean(
    (microscopeReport && (points.length > 0 || (microscopeReport.stage_4b_count ?? 0) > 0)) ||
      (msSummary && ((msSummary.stage_4b_count ?? 0) > 0 || (msSummary.stage_4c_count ?? 0) > 0 || (msSummary.stage_4d_count ?? 0) > 0))
  );

  const resolvedGpuArch = defaultGpuArch ?? report.framework_summary?.gpu ?? 'mi300x';
  const resolvedNumGpus =
    defaultNumGpus ??
    lockstepReport?.num_gpus ??
    ks?.lockstep_layer?.num_gpus ??
    ks?.effective_gpus ??
    8;

  return (
    <div className="space-y-4">
      {/* Stage 3.5 Sub-View Switcher: 4b-4d vs 4e N-GPU Lockstep */}
      <div
        role="tablist"
        aria-label={t('Stage 3.5 Microscope sub-views', 'Stage 3.5 微观显微镜子视图')}
        className="bg-white border border-slate-200 rounded-lg p-1.5 grid grid-cols-1 sm:grid-cols-2 gap-1.5"
      >
        <button
          type="button"
          role="tab"
          aria-selected={subView === 'microscope'}
          onClick={() => setSubView('microscope')}
          className={`px-3 py-2 rounded-md text-xs font-medium transition-colors flex items-center justify-between gap-2 ${
            subView === 'microscope'
              ? 'bg-slate-900 text-white'
              : 'bg-slate-50 text-slate-700 hover:bg-slate-100'
          }`}
        >
          <span className="truncate">
            {t('4b–4d · CFG / L1 Ablation / 8-Rank IO', '4b–4d · CFG / L1 消融 / 8 卡 IO')}
          </span>
          <span className="font-mono text-[10px] opacity-80 tabular-nums shrink-0">
            {hasMicroscopeData
              ? `${microscopeReport?.stage_4b_count ?? msSummary?.stage_4b_count ?? 0} ops`
              : t('Off', '未开启')}
          </span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={subView === 'lockstep'}
          onClick={() => setSubView('lockstep')}
          className={`px-3 py-2 rounded-md text-xs font-medium transition-colors flex items-center justify-between gap-2 ${
            subView === 'lockstep'
              ? 'bg-rose-700 text-white'
              : 'bg-slate-50 text-slate-700 hover:bg-slate-100'
          }`}
        >
          <span className="truncate">
            {t('4e · N-GPU Cross-Layer Lockstep Timeline', '4e · 任意 N 卡跨整层锁步时间轴')}
          </span>
          <span className="font-mono text-[10px] opacity-80 tabular-nums shrink-0">
            {hasLockstep
              ? `${lockstepReport?.num_gpus ?? ks?.lockstep_layer?.num_gpus ?? resolvedNumGpus}G${
                  lockstepReport?.closed_loop || ks?.lockstep_layer?.closed_loop
                    ? ` · ${t('L4 Closed-Loop', 'L4 闭环')}`
                    : ''
                }`
              : t('Launch / Ready', '可即时运行')}
          </span>
        </button>
      </div>

      {subView === 'lockstep' ? (
        <LockstepTimelinePanel
          report={lockstepReport}
          defaultModelId={report.serving_report?.model || 'deepseek-r1-671b'}
          defaultGpuArch={resolvedGpuArch}
          defaultNumGpus={resolvedNumGpus}
          artifacts={artifacts}
          onInspectArtifact={onInspectArtifact}
          onEnableLockstepInConfig={onEnableLockstepInConfig}
        />
      ) : (
      <>
      {/* Error Alert if Stage 3.5 reported an error */}
      {msError && (
        <div
          role="alert"
          className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-xs text-rose-900 flex items-start gap-2"
        >
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5 text-rose-700" />
          <div>
            <div className="font-semibold">
              {t('Stage 3.5 Microscope reported an error', 'Stage 3.5 微观显微镜执行异常')}
            </div>
            <div className="font-mono mt-0.5">{msError}</div>
          </div>
        </div>
      )}

      {/* Empty State when Microscope was not enabled in this run */}
      {!hasMicroscopeData && !msError && (
        <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-4">
          <div className="flex items-start gap-3">
            <Microscope className="w-5 h-5 text-slate-500 shrink-0 mt-0.5" />
            <div className="space-y-1">
              <h3 className="text-sm font-semibold text-slate-900">
                {t(
                  'Stage 3.5 Microscope (4b / 4c / 4d) Not Enabled in This Run',
                  '本次运行未启用 Stage 3.5 微观显微镜（4b / 4c / 4d）'
                )}
              </h3>
              <p className="text-xs text-slate-600 leading-relaxed max-w-2xl">
                {t(
                  'This run used a fast or lightweight preset without --with-microscope. Switch to Full Cycle (or enable --with-microscope / --strict-layer-trace in L2 Kernel ISA settings) to capture real .co CFG/Comm-IR inspection (4b), L1 microarchitecture ablations (4c), and 8-rank C++ Scale-Up IO studies with Perfetto timelines (4d).',
                  '当前结果来自轻量/快速模式，未开启 --with-microscope。切换到 Full Cycle 预设（或在 L2 算子层勾选「微观显微镜 / 严格逐层追溯」）后，将自动产出真实 .co 控制流与通信 IR 分析（4b）、L1 微架构消融实验（4c）以及 8 卡 C++ Scale-Up IO 与 Perfetto 时间轴（4d）。'
                )}
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 pt-2 border-t border-slate-100 text-xs">
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">Stage 4b · .co CFG &amp; Comm-IR</div>
              <p className="text-slate-600">
                {t(
                  'Disassembles real AMDGPU .co kernels into basic-block CFGs, checks DWARF/LDS/launch resolution, and emits .htr traces.',
                  '反汇编真实 AMDGPU .co 二进制生成基本块 CFG，校验 DWARF/LDS 与 Launch 几何，导出 .htr 指令追踪流。'
                )}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">Stage 4c · L1 Microarch Ablation</div>
              <p className="text-slate-600">
                {t(
                  'Runs baseline heterosim_cpu alongside --zero-io-limit and --force-peer-local counterfactuals to isolate IO & NUNA stalls.',
                  '运行基线 heterosim_cpu 并对比 --zero-io-limit / --force-peer-local 反事实消融，定量拆解 IO 与 NUNA 停顿。'
                )}
              </p>
            </div>
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
              <div className="font-mono text-[11px] font-semibold text-slate-900">Stage 4d · 8-Rank Scale-Up IO</div>
              <p className="text-slate-600">
                {t(
                  'Executes 8-rank full-mesh C++ collective simulation (MegaMoE / MORI-EP / AllReduce) with Perfetto JSON export.',
                  '执行 8 卡全互联 C++ 集合通信仿真（MegaMoE / MORI-EP / AllReduce），并生成可下载的 Perfetto 时间轴。'
                )}
              </p>
            </div>
          </div>

          {onSwitchToFullCycle && (
            <div className="pt-1">
              <button
                type="button"
                onClick={onSwitchToFullCycle}
                className="h-9 px-4 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 rounded-md transition-colors"
              >
                <Microscope className="w-3.5 h-3.5" />
                {t('Switch Config to Full Cycle Mainline', '将左侧配置切换为 Full Cycle 主线')}
              </button>
            </div>
          )}
        </section>
      )}

      {/* Full Microscope Content when present */}
      {hasMicroscopeData && (
        <>
          {/* Summary & Single-Source-of-Truth Accounting Strip */}
          <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  {t(
                    'Stage 3.5 Microscope — Microarchitecture & IO Proof Ledger',
                    'Stage 3.5 微观显微镜 — 微架构与 IO 闭环证据链'
                  )}
                </h3>
                <div className="text-xs font-mono text-slate-500 mt-0.5">
                  {accounting?.feedback_mode === 'closed_loop_4b4c4d_plus_4e_lockstep'
                    ? t(
                        'Mode: Strict L4→L1 + 4e Cross-Layer Lockstep Closed-Loop',
                        '模式：严格 L4→L1 + 4e 跨整层锁步双闭环反馈'
                      )
                    : accounting?.feedback_mode === 'closed_loop_4e_lockstep'
                      ? t(
                          'Mode: 4e Cross-Layer Lockstep Closed-Loop into L4',
                          '模式：4e 跨整层真实 .co 锁步闭环接入 L4'
                        )
                      : strictMode
                        ? t(
                            'Mode: Strict L4→L1 Closed-Loop Trace (--strict-layer-trace)',
                            '模式：严格 L4→L1 全闭环追溯 (--strict-layer-trace)'
                          )
                        : t(
                            'Mode: Sidecar Diagnostic Observation (--with-microscope)',
                            '模式：侧车诊断观测 (--with-microscope)'
                          )}
                  {accounting && typeof accounting.double_counting_guard === 'string'
                    ? ` · ${accounting.double_counting_guard}`
                    : ''}
                </div>
              </div>
              <div className="flex items-center gap-2 shrink-0">
                {microscopeJsonArtifact && (
                  <button
                    type="button"
                    onClick={() => onInspectArtifact(microscopeJsonArtifact)}
                    className="h-8 px-2.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
                  >
                    <FileSearch className="w-3.5 h-3.5" />
                    microscope_report.json
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 pt-2 border-t border-slate-100">
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <div className="text-[11px] text-slate-500">{t('Stage 4b · .co CFG', 'Stage 4b · .co 控制流')}</div>
                <div className="text-xl font-bold font-mono text-slate-900 tabular-nums mt-0.5">
                  {microscopeReport?.stage_4b_count ?? msSummary?.stage_4b_count ?? 0}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {t('real .co binaries audited', '个真实 .co 算子已反汇编')}
                </div>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <div className="text-[11px] text-slate-500">{t('Stage 4c · L1 Ablations', 'Stage 4c · L1 微架构消融')}</div>
                <div className="text-xl font-bold font-mono text-slate-900 tabular-nums mt-0.5">
                  {microscopeReport?.stage_4c_count ?? msSummary?.stage_4c_count ?? 0}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {t('counterfactual studies', '组反事实消融对照')}
                </div>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <div className="text-[11px] text-slate-500">{t('Stage 4d · 8-Rank IO', 'Stage 4d · 8卡 Scale-Up IO')}</div>
                <div className="text-xl font-bold font-mono text-slate-900 tabular-nums mt-0.5">
                  {microscopeReport?.stage_4d_count ?? msSummary?.stage_4d_count ?? 0}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {t('full-mesh C++ studies', '组全互联 C++ IO 仿真')}
                </div>
              </div>
              <div className="p-3 bg-slate-50 border border-slate-200 rounded-md">
                <div className="text-[11px] text-slate-500">{t('Missing / Unbound Ops', '缺失 / 未绑定算子')}</div>
                <div
                  className={`text-xl font-bold font-mono tabular-nums mt-0.5 ${
                    missingCount > 0 ? 'text-amber-700' : 'text-emerald-700'
                  }`}
                >
                  {missingCount}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
                  {missingCount === 0
                    ? t('100% bound to real .co', '全部命中真实 .co')
                    : t('candidates for backfill', '个待补齐算子')}
                </div>
              </div>
            </div>

            {/* Workload Point Switcher */}
            {points.length > 1 && (
              <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-slate-100">
                <span className="text-xs font-medium text-slate-600 mr-1">
                  {t('Workload Point:', '工作负载点：')}
                </span>
                {points.map((pt, idx) => {
                  const active = idx === selectedPointIdx;
                  return (
                    <button
                      key={pt.point_context.label || idx}
                      type="button"
                      onClick={() => setSelectedPointIdx(idx)}
                      className={`px-2.5 py-1 text-xs font-mono rounded-md transition-colors whitespace-nowrap ${
                        active
                          ? 'bg-slate-900 text-white'
                          : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                      }`}
                    >
                      {pt.point_context.label}
                    </button>
                  );
                })}
              </div>
            )}
          </section>

          {/* Active Point Details: Stage 4b, 4c, 4d */}
          {activePoint && (
            <>
              {/* Stage 4b: Real .co CFG & Comm-IR Table */}
              <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Layers className="w-4 h-4 text-slate-600" />
                    <h4 className="text-sm font-semibold text-slate-900">
                      {t('Stage 4b · Real .co CFG & Comm-IR Disassembly', 'Stage 4b · 真实 .co 控制流与通信 IR 分析')}
                    </h4>
                  </div>
                  <span className="text-xs font-mono text-slate-500 tabular-nums">
                    {activePoint.point_context.label} · {activePoint.stage_4b.length} kernel(s)
                  </span>
                </div>

                {activePoint.stage_4b.length === 0 ? (
                  <div className="p-4 text-xs text-slate-500">
                    {t('No .co kernels captured in Stage 4b for this point.', '当前工作点未记录 Stage 4b 算子。')}
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <tr>
                          <th className="py-2 px-3 font-medium">Role / Op</th>
                          <th className="py-2 px-2 font-medium">.co Binary</th>
                          <th className="py-2 px-2 font-medium text-right">CFG BBs</th>
                          <th className="py-2 px-2 font-medium text-right">LDS (KiB)</th>
                          <th className="py-2 px-2 font-medium text-right">L1 Cycles</th>
                          <th className="py-2 px-2 font-medium text-right">Wall (µs)</th>
                          <th className="py-2 px-2 font-medium text-right">IPC</th>
                          <th className="py-2 px-3 font-medium text-right">Unresolved</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                        {activePoint.stage_4b.map((item, idx) => (
                          <tr key={`${item.role}-${idx}`} className="hover:bg-slate-50/70">
                            <td className="py-2 px-3">
                              <div className="font-semibold text-slate-900">{item.role}</div>
                              <div className="text-[10px] text-slate-500">{item.op}</div>
                            </td>
                            <td className="py-2 px-2 text-slate-700 max-w-[200px] truncate" title={item.co_file}>
                              {shortBasename(item.co_file)}
                              {item.has_dwarf && (
                                <span className="ml-1.5 text-[10px] text-emerald-700">DWARF</span>
                              )}
                            </td>
                            <td className="py-2 px-2 text-right">{item.cfg_blocks}</td>
                            <td className="py-2 px-2 text-right">
                              {item.lds_kib != null ? formatFixed(item.lds_kib, 1) : '—'}
                            </td>
                            <td className="py-2 px-2 text-right">
                              {item.l1_metrics ? item.l1_metrics.cycles.toLocaleString() : '—'}
                            </td>
                            <td className="py-2 px-2 text-right font-semibold text-rose-700">
                              {item.l1_metrics ? formatFixed(item.l1_metrics.wall_us, 2) : '—'}
                            </td>
                            <td className="py-2 px-2 text-right">
                              {item.l1_metrics ? formatFixed(item.l1_metrics.ipc, 2) : '—'}
                            </td>
                            <td
                              className={`py-2 px-3 text-right ${
                                item.unresolved_count > 0 ? 'text-amber-700 font-semibold' : 'text-emerald-700'
                              }`}
                            >
                              {item.unresolved_count}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              {/* Stage 4c: L1 Microarch Ablation Comparison */}
              <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
                <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Cpu className="w-4 h-4 text-slate-600" />
                    <h4 className="text-sm font-semibold text-slate-900">
                      {t(
                        'Stage 4c · L1 Microarch Baseline vs Counterfactual Ablations',
                        'Stage 4c · L1 微架构基线与反事实消融对比'
                      )}
                    </h4>
                  </div>
                  <span className="text-xs font-mono text-slate-500">
                    {activePoint.stage_4c.length} trace(s)
                  </span>
                </div>

                {activePoint.stage_4c.length === 0 ? (
                  <div className="p-4 text-xs text-slate-500">
                    {t('No L1 microarch ablation traces in this point.', '当前工作点无 Stage 4c 消融记录。')}
                  </div>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500">
                        <tr>
                          <th className="py-2 px-3 font-medium">Kernel / Trace</th>
                          <th className="py-2 px-2 font-medium text-right">Base Cycles</th>
                          <th className="py-2 px-2 font-medium text-right">Base Wall (µs)</th>
                          <th className="py-2 px-2 font-medium text-right">IPC</th>
                          <th className="py-2 px-2 font-medium text-right">Δ zero_io_limit</th>
                          <th className="py-2 px-3 font-medium text-right">Δ force_peer_local</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                        {activePoint.stage_4c.map((item, idx) => {
                          const zeroIo = item.ablations?.zero_io_limit;
                          const peerLocal = item.ablations?.force_peer_local;
                          return (
                            <tr key={idx} className="hover:bg-slate-50/70">
                              <td className="py-2 px-3">
                                <div className="font-semibold text-slate-900">
                                  {item.role || item.op || shortBasename(item.htr_path)}
                                </div>
                                <div className="text-[10px] text-slate-500">
                                  {item.arch} · {item.fidelity}
                                </div>
                              </td>
                              <td className="py-2 px-2 text-right">
                                {item.baseline ? item.baseline.cycles.toLocaleString() : '—'}
                              </td>
                              <td className="py-2 px-2 text-right font-semibold text-slate-900">
                                {item.baseline ? formatFixed(item.baseline.wall_us, 2) : '—'}
                              </td>
                              <td className="py-2 px-2 text-right">
                                {item.baseline ? formatFixed(item.baseline.ipc, 2) : '—'}
                              </td>
                              <td className="py-2 px-2 text-right text-rose-700">
                                {zeroIo?.delta_wall_us != null
                                  ? `${zeroIo.delta_wall_us >= 0 ? '+' : ''}${formatFixed(zeroIo.delta_wall_us, 2)} µs`
                                  : zeroIo?.error
                                    ? 'err'
                                    : '—'}
                              </td>
                              <td className="py-2 px-3 text-right text-amber-700">
                                {peerLocal?.delta_wall_us != null
                                  ? `${peerLocal.delta_wall_us >= 0 ? '+' : ''}${formatFixed(peerLocal.delta_wall_us, 2)} µs`
                                  : peerLocal?.error
                                    ? 'err'
                                    : '—'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              {/* Stage 4d: 8-Rank Scale-Up IO Co-Sim Study */}
              {activePoint.stage_4d && (
                <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Network className="w-4 h-4 text-rose-700" />
                      <div>
                        <h4 className="text-sm font-semibold text-slate-900">
                          {t(
                            'Stage 4d · 8-Rank Full-Mesh C++ Scale-Up IO Study',
                            'Stage 4d · 8 卡全互联 C++ Scale-Up IO 仿真'
                          )}
                        </h4>
                        <div className="text-[11px] font-mono text-slate-500">
                          {activePoint.stage_4d.hardware_id} · {activePoint.stage_4d.kernel_path} ·{' '}
                          {activePoint.stage_4d.sim_scale} · {activePoint.stage_4d.fidelity}
                        </div>
                      </div>
                    </div>
                    <div className="flex items-center gap-2 shrink-0">
                      {stage4dArtifactIo && (
                        <button
                          type="button"
                          onClick={() => onInspectArtifact(stage4dArtifactIo)}
                          className="h-8 px-2.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
                        >
                          <ArrowUpRight className="w-3.5 h-3.5" />
                          io_study.json
                        </button>
                      )}
                      {stage4dArtifactPerfetto && (
                        <button
                          type="button"
                          onClick={() =>
                            downloadArtifactViaFetch(
                              stage4dArtifactPerfetto.rel_path,
                              stage4dArtifactPerfetto.name
                            )
                          }
                          className="h-8 px-2.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md inline-flex items-center gap-1 whitespace-nowrap"
                        >
                          <Download className="w-3.5 h-3.5" />
                          Perfetto JSON
                        </button>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 border-t border-slate-100 font-mono text-xs tabular-nums">
                    <div>
                      <div className="font-sans text-[11px] text-slate-500">
                        {t('Simulated Ranks', '仿真卡数 (Ranks)')}
                      </div>
                      <div className="text-base font-bold text-slate-900 mt-0.5">
                        {activePoint.stage_4d.simulated_ranks ?? 8}
                      </div>
                    </div>
                    <div>
                      <div className="font-sans text-[11px] text-slate-500">
                        {t('Total Cycles', '总周期数 (Cycles)')}
                      </div>
                      <div className="text-base font-bold text-slate-900 mt-0.5">
                        {activePoint.stage_4d.cycles.toLocaleString()}
                      </div>
                    </div>
                    <div>
                      <div className="font-sans text-[11px] text-slate-500">
                        {t('Wall Latency', '物理耗时 (Wall µs)')}
                      </div>
                      <div className="text-base font-bold text-rose-700 mt-0.5">
                        {formatFixed(activePoint.stage_4d.wall_us, 2)} µs
                      </div>
                    </div>
                    <div>
                      <div className="font-sans text-[11px] text-slate-500">
                        {t('Accounting Role', '记账归属')}
                      </div>
                      <div className="text-xs font-semibold text-slate-800 mt-1 truncate">
                        {activePoint.stage_4d.accounting_role ?? 'closed_loop'}
                      </div>
                    </div>
                  </div>

                  {activePoint.stage_4d.stalls && Object.keys(activePoint.stage_4d.stalls).length > 0 && (
                    <div className="pt-2 border-t border-slate-100">
                      <div className="text-[11px] font-medium text-slate-600 mb-1.5">
                        {t('C++ Microarch & Fabric Stall Counters', 'C++ 微架构与互联停顿计数器')}
                      </div>
                      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 font-mono text-[11px] tabular-nums">
                        {Object.entries(activePoint.stage_4d.stalls)
                          .filter(([, v]) => typeof v === 'number' && v > 0)
                          .slice(0, 12)
                          .map(([k, v]) => (
                            <div
                              key={k}
                              className="px-2.5 py-1.5 bg-slate-50 border border-slate-200 rounded"
                            >
                              <div className="text-[10px] text-slate-500 truncate" title={k}>
                                {k}
                              </div>
                              <div className="font-semibold text-slate-900">
                                {Number(v).toLocaleString()}
                              </div>
                            </div>
                          ))}
                      </div>
                    </div>
                  )}
                </section>
              )}

              {/* Stage 4d Communication IO / Compute Blocking & Queueing Swimlane */}
              {activePoint.stage_4d && (
                <CommBlockingSwimlane
                  timeline={activePoint.stage_4d.comm_blocking_timeline}
                  fallbackStage4d={activePoint.stage_4d}
                />
              )}
            </>
          )}
        </>
      )}

      {/* CFG / Comm-IR Audit Ledger (available whenever L2 ran in cycle mode) */}
      {cfgAudit && Object.keys(cfgAudit).length > 0 && (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <h4 className="text-sm font-semibold text-slate-900">
              {t('L2 .co CFG & Comm-IR Audit Summary', 'L2 .co 控制流与通信 IR 审计汇总')}
            </h4>
            <span className="text-xs font-mono text-slate-500">
              {Object.keys(cfgAudit).length} entries
            </span>
          </div>
          <div className="p-4 grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs font-mono">
            {Object.entries(cfgAudit)
              .slice(0, 12)
              .map(([key, val]) => (
                <div
                  key={key}
                  className="px-3 py-2 bg-slate-50 border border-slate-200 rounded flex items-center justify-between gap-2"
                >
                  <span className="text-slate-600 truncate" title={key}>
                    {key}
                  </span>
                  <span className="text-slate-900 font-semibold truncate">
                    {typeof val === 'object' ? JSON.stringify(val) : String(val)}
                  </span>
                </div>
              ))}
          </div>
        </section>
      )}

      {/* Missing / Unbound Operators Ledger */}
      {missingOps.length > 0 && (
        <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-600" />
              <h4 className="text-sm font-semibold text-slate-900">
                {t('Missing / Analytic-Fallback Operators', '缺失 .co / 解析回退算子清单')}
              </h4>
            </div>
            <span className="text-xs font-mono text-amber-700 font-semibold tabular-nums">
              {missingOps.length} op(s)
            </span>
          </div>
          <div className="divide-y divide-slate-100 text-xs font-mono">
            {missingOps.slice(0, 20).map((rawOp, i) => {
              const op = rawOp as Record<string, unknown>;
              const detailText = typeof op.detail === 'string' && op.detail.trim() ? op.detail.trim() : '';
              const archText = typeof op.arch === 'string' && op.arch.trim() ? op.arch.trim() : '';
              return (
                <div key={i} className="px-4 py-2 space-y-0.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-semibold text-slate-900">
                      {String(op.op ?? op.name ?? op.role ?? `op_${i}`)}
                      {archText ? (
                        <span className="ml-1.5 text-[11px] font-normal text-slate-500">
                          ({archText})
                        </span>
                      ) : null}
                    </span>
                    <span className="text-amber-800">
                      {String(op.reason ?? op.source ?? op.fallback_htr ?? op.fallback ?? 'analytic_fallback')}
                    </span>
                  </div>
                  {detailText && (
                    <div className="text-[11px] text-slate-500 break-all">
                      {detailText}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        </section>
      )}

      {hasMicroscopeData && missingOps.length === 0 && !msError && (
        <div className="px-4 py-2.5 bg-emerald-50 border border-emerald-200 rounded-lg text-xs text-emerald-900 flex items-center gap-2">
          <CheckCircle2 className="w-4 h-4 text-emerald-700 shrink-0" />
          <span>
            {t(
              'All inspected operators resolved to real AMDGPU .co binaries with zero missing-operator fallbacks.',
              '所有受检算子均已绑定真实 AMDGPU .co 二进制，零算子缺失回退。'
            )}
          </span>
        </div>
      )}
      </>
      )}
    </div>
  );
};
