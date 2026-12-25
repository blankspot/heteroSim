import React, { useMemo, useState } from 'react';
import {
  ChevronDown,
  ChevronUp,
  Cpu,
  Database,
  GitBranch,
  Layers,
  Network,
  Sparkles,
} from 'lucide-react';
import type {
  CommWindowV3Report,
  CommWindowV3Surface,
  LockstepLayerReport,
} from '../types';

interface CommWindowV3PanelProps {
  report?: CommWindowV3Report | null;
  lockstepReport?: LockstepLayerReport | null;
}

const ROLE_META: Record<
  string,
  {
    labelEn: string;
    labelZh: string;
    execClass: string;
    waitClass: string;
    accentText: string;
  }
> = {
  warp_sender: {
    labelEn: 'Sender / Push',
    labelZh: '发送 / 推送 Warp',
    execClass: 'bg-slate-800',
    waitClass: 'bg-amber-400',
    accentText: 'text-slate-900',
  },
  warp_signal: {
    labelEn: 'Signal / Flag',
    labelZh: '信号 / 标志 Warp',
    execClass: 'bg-violet-600',
    waitClass: 'bg-amber-400',
    accentText: 'text-violet-700',
  },
  warp_receiver: {
    labelEn: 'Receiver / Wait',
    labelZh: '接收 / 等待 Warp',
    execClass: 'bg-sky-600',
    waitClass: 'bg-amber-400',
    accentText: 'text-sky-700',
  },
  warp_reducer: {
    labelEn: 'Reducer / Epilogue',
    labelZh: '归约 / 尾声 Warp',
    execClass: 'bg-emerald-600',
    waitClass: 'bg-amber-400',
    accentText: 'text-emerald-700',
  },
};

function fmtUs(v: number | undefined | null): string {
  if (v === undefined || v === null || !Number.isFinite(v)) return '—';
  if (Math.abs(v) >= 100) return v.toFixed(1);
  if (Math.abs(v) >= 10) return v.toFixed(2);
  return v.toFixed(3);
}

function fmtBytes(bytes: number | undefined | null): string {
  if (!bytes || !Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

function opDisplayName(surface: CommWindowV3Surface): string {
  const k = (surface.op_kind || surface.op_q || '').toLowerCase();
  if (k.includes('dispatch')) return 'MORI EP Dispatch (全对全分发)';
  if (k.includes('combine')) return 'MORI EP Combine (全对全聚合)';
  if (k.includes('allreduce')) return 'TP All-Reduce (自定义归约)';
  return surface.op_q || surface.op_kind || '通信窗口';
}

export const CommWindowV3Panel: React.FC<CommWindowV3PanelProps> = ({
  report,
  lockstepReport,
}) => {
  const surfaces = report?.surfaces ?? [];
  const [selectedIdx, setSelectedIdx] = useState(0);
  const [showXcdTable, setShowXcdTable] = useState(false);

  const activeSurface: CommWindowV3Surface | null = useMemo(() => {
    if (!surfaces.length) return null;
    return surfaces[Math.min(selectedIdx, surfaces.length - 1)];
  }, [surfaces, selectedIdx]);

  const hasLegacyCommWindow = Boolean(report && report.enabled && activeSurface);
  const unifiedXcdIo = lockstepReport?.xcd_io ?? null;
  const unifiedWarpPhases = lockstepReport?.warp_phases ?? [];
  const hasUnifiedStage4e = Boolean(
    !hasLegacyCommWindow &&
      lockstepReport &&
      ((unifiedXcdIo && unifiedXcdIo.enabled) || unifiedWarpPhases.length > 0)
  );

  if (!hasLegacyCommWindow && !hasUnifiedStage4e) {
    return null;
  }

  const prov = hasLegacyCommWindow ? activeSurface?.catalog_provenance ?? null : null;
  const xcdIo = hasLegacyCommWindow ? activeSurface?.xcd_io ?? null : unifiedXcdIo;
  const ctaRed = hasLegacyCommWindow ? activeSurface?.cta_reduction ?? null : null;
  const warpSpec = hasLegacyCommWindow ? activeSurface?.warp_specialization ?? null : null;
  const warpPhases = hasLegacyCommWindow
    ? activeSurface?.warp_phases ?? []
    : unifiedWarpPhases;
  const anchors = hasLegacyCommWindow ? activeSurface?.anchors ?? [] : [];

  const maxPhaseEndUs = Math.max(
    1e-3,
    ...warpPhases.map((p) => Number(p.end_us || p.max_dur_us || 0))
  );
  const maxIodQueueUs = Math.max(
    1e-3,
    ...(xcdIo?.by_iod ?? []).map((b) => Number(b.avg_iod_queue_us || 0))
  );
  const localPct = xcdIo ? Math.max(0, Math.min(100, Number(xcdIo.local_iod_pct || 0))) : 0;
  const crossPct = Math.max(0, 100 - localPct);

  return (
    <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      {/* Header */}
      <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 bg-slate-50/70">
        <div className="flex items-center gap-2 min-w-0">
          <Network className="w-4 h-4 text-rose-700 shrink-0" />
          <div className="min-w-0">
            <h4 className="text-sm font-semibold text-slate-900 truncate">
              {hasUnifiedStage4e
                ? 'Stage 4e 统一锁步 · XCD→IOD 亲和排队与 Warp Specialization 流水线'
                : '混合通信窗口 v3 · XCD→IOD 亲和排队、Warp 分工与代表层拟合'}
            </h4>
            <p className="text-[11px] text-slate-500 truncate">
              {hasUnifiedStage4e
                ? '来自连续多卡 C++ 锁步仿真的直接微架构遥测 · 无独立响应面代理'
                : '基于上传镜像 .co 与调优参数 · 每 XCD 单代表 CTA 计算 + 全 CTA IO 注入 · L4 逐卡时钟账本'}
            </p>
          </div>
        </div>
        {hasLegacyCommWindow && report ? (
          <div className="flex items-center gap-2 text-[11px] font-mono text-slate-600 tabular-nums shrink-0">
            <span>
              {report.total_anchor_runs} {'锚点'} → {report.total_fitted_layers}{' '}
              {'层拟合'}
            </span>
            <span className="text-slate-300">|</span>
            <span>
              {report.surface_builds} {'构建'} / {report.surface_hits}{' '}
              {'命中'}
            </span>
          </div>
        ) : (
          <div className="flex items-center gap-2 text-[11px] font-mono text-slate-600 tabular-nums shrink-0">
            <span>
              {xcdIo?.n_iods ?? 4} IODs · {lockstepReport?.num_gpus ?? 8}G
            </span>
            <span className="text-slate-300">|</span>
            <span>
              {warpPhases.length} {'个 Warp 角色'}
            </span>
          </div>
        )}
      </div>

      {/* Surface Selector Tabs (Legacy Comm-Window v3) */}
      {hasLegacyCommWindow && surfaces.length > 1 && (
        <div className="px-4 py-2 border-b border-slate-100 bg-white flex flex-wrap gap-1.5">
          {surfaces.map((s, idx) => {
            const active = idx === Math.min(selectedIdx, surfaces.length - 1);
            return (
              <button
                key={`${s.op_kind}-${s.payload_bytes_per_rank}-${idx}`}
                type="button"
                onClick={() => setSelectedIdx(idx)}
                className={`px-2.5 py-1.5 rounded text-xs font-medium transition-colors flex items-center gap-2 ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                }`}
              >
                <span>{opDisplayName(s)}</span>
                <span className="font-mono text-[10px] opacity-80 tabular-nums">
                  {fmtBytes(s.payload_bytes_per_rank)} · {s.fitted_layer_count}L
                </span>
              </button>
            );
          })}
        </div>
      )}

      <div className="p-4 space-y-4">
        {/* Top Provenance & Summary Strip (Legacy Comm-Window v3) */}
        {hasLegacyCommWindow && activeSurface && (
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
          {/* Catalog Provenance */}
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
              <Database className="w-3.5 h-3.5 text-slate-600 shrink-0" />
              <span>{'镜像 .co 与调优溯源'}</span>
            </div>
            <div
              className="font-mono text-xs font-semibold text-slate-900 truncate"
              title={prov?.co_source || ''}
            >
              {prov?.co_source || activeSurface.op_q}
            </div>
            <div className="text-[11px] text-slate-600 font-mono truncate" title={prov?.launch_detail || ''}>
              {prov?.launch_source || 'heuristic'}
              {prov?.ep_variant ? ` · ${prov.ep_variant}` : ''}
            </div>
          </div>

          {/* Per-XCD CTA Reduction */}
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
              <Cpu className="w-3.5 h-3.5 text-slate-600 shrink-0" />
              <span>{'每 XCD 代表 CTA 缩放'}</span>
            </div>
            <div className="font-mono text-sm font-bold text-slate-900 tabular-nums">
              {ctaRed?.total_ctas_per_rank ?? '—'} → {ctaRed?.sim_ctas_per_rank ?? '—'}{' '}
              <span className="text-xs font-semibold text-emerald-700">
                ({ctaRed?.factor ? `${ctaRed.factor.toFixed(1)}×` : '1×'})
              </span>
            </div>
            <div className="text-[11px] text-slate-600">
              {'每 XCD 1 代表 CTA 计算 + 全量 IO 注入'}
            </div>
          </div>

          {/* Representative Layer Fitting */}
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
              <Layers className="w-3.5 h-3.5 text-slate-600 shrink-0" />
              <span>{'代表层响应面拟合'}</span>
            </div>
            <div className="font-mono text-sm font-bold text-slate-900 tabular-nums">
              {activeSurface.anchor_count} {'锚点'} → {activeSurface.fitted_layer_count}{' '}
              {'层'}
            </div>
            <div className="text-[11px] text-slate-600 font-mono tabular-nums">
              {fmtBytes(activeSurface.payload_bytes_per_rank)} / rank · {activeSurface.num_gpus}G ·{' '}
              {activeSurface.eval_count} {'次插值'}
            </div>
          </div>

          {/* Catalog Measured Anchor */}
          <div className="p-3 bg-slate-50 border border-slate-200 rounded-md space-y-1">
            <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
              <Sparkles className="w-3.5 h-3.5 text-slate-600 shrink-0" />
              <span>{'镜像实测基准对照'}</span>
            </div>
            <div className="font-mono text-sm font-bold text-slate-900 tabular-nums">
              {prov?.measured_latency_us && prov.measured_latency_us > 0
                ? `${fmtUs(prov.measured_latency_us)} µs`
                : '无实测锚点'}
              {prov?.measured_bandwidth_gbps && prov.measured_bandwidth_gbps > 0 ? (
                <span className="text-xs font-normal text-slate-500 ml-1.5">
                  ({prov.measured_bandwidth_gbps.toFixed(1)} GB/s)
                </span>
              ) : null}
            </div>
            <div className="text-[11px] text-slate-600 font-mono truncate">
              {prov?.recommended_transport
                ? `${'传输'}: ${prov.recommended_transport}`
                : prov?.catalog_id || activeSurface.comm_pattern}
            </div>
          </div>
        </div>
        )}

        {/* Section 1: XCD -> IOD Locality & Per-IOD Egress Port Queueing */}
        {xcdIo && xcdIo.enabled && (
          <div className="border border-slate-200 rounded-md p-3.5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h5 className="text-xs font-semibold text-slate-900">
                  {'XCD 作为 IO 起点 · 跨 IOD 亲和映射与出端口排队'}
                </h5>
                <p className="text-[11px] text-slate-500">
                  {'通信请求从源 XCD 发起，按目标卡亲和哈希路由至本地或跨 IOD 出端口并计入排队延迟'}
                </p>
              </div>
              <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
                <span className="text-emerald-700 font-semibold">
                  {'本地 IOD'}: {localPct.toFixed(1)}%
                </span>
                <span className="text-rose-700 font-semibold">
                  {'跨 IOD'}: {crossPct.toFixed(1)}%
                </span>
                <span className="text-slate-700">
                  {'总流量'}: {fmtBytes(xcdIo.total_tx_bytes)}
                </span>
              </div>
            </div>

            {/* Stacked Local vs Cross-IOD Bar */}
            <div className="w-full h-2.5 bg-slate-100 rounded overflow-hidden flex">
              <div
                className="bg-emerald-600 h-full transition-all"
                style={{ width: `${localPct}%` }}
                title={`${'本地 IOD'}: ${localPct.toFixed(1)}% (${xcdIo.local_iod_reqs.toLocaleString()} reqs)`}
              />
              <div
                className="bg-rose-600 h-full transition-all"
                style={{ width: `${crossPct}%` }}
                title={`${'跨 IOD'}: ${crossPct.toFixed(1)}% (${xcdIo.cross_iod_reqs.toLocaleString()} reqs)`}
              />
            </div>

            {/* Per-IOD Egress Port Cards */}
            {xcdIo.by_iod && xcdIo.by_iod.length > 0 && (
              <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2">
                {xcdIo.by_iod.map((b) => {
                  const qPct = Math.min(100, (Number(b.avg_iod_queue_us || 0) / maxIodQueueUs) * 100);
                  return (
                    <div
                      key={`iod-${b.iod}`}
                      className="p-2.5 bg-slate-50 border border-slate-200 rounded text-[11px] space-y-1.5"
                    >
                      <div className="flex items-center justify-between font-mono">
                        <span className="font-semibold text-slate-900">IOD {b.iod}</span>
                        <span className="text-slate-500 tabular-nums">{b.tx_mb.toFixed(2)} MiB</span>
                      </div>
                      <div className="flex items-center justify-between text-[10px] text-slate-600 font-mono tabular-nums">
                        <span>
                          {'本地'}: {b.local_iod_pct.toFixed(1)}%
                        </span>
                        <span>
                          {'跨跳'}: {fmtUs(b.avg_hop_us)} µs
                        </span>
                      </div>
                      <div>
                        <div className="flex items-center justify-between text-[10px] font-mono tabular-nums mb-0.5">
                          <span className="text-violet-700 font-medium">
                            {'端口排队'}
                          </span>
                          <span className="font-semibold text-violet-900">
                            {fmtUs(b.avg_iod_queue_us)} µs/req
                          </span>
                        </div>
                        <div className="w-full h-1.5 bg-slate-200 rounded overflow-hidden">
                          <div
                            className="h-full bg-violet-600 rounded"
                            style={{ width: `${Math.max(4, qPct)}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            {/* Collapsible Per-XCD Origin Table */}
            {xcdIo.by_xcd && xcdIo.by_xcd.length > 0 && (
              <div className="pt-1">
                <button
                  type="button"
                  onClick={() => setShowXcdTable((v) => !v)}
                  className="text-[11px] font-medium text-slate-600 hover:text-slate-900 flex items-center gap-1"
                >
                  {showXcdTable ? (
                    <ChevronUp className="w-3.5 h-3.5" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {showXcdTable
                      ? '收起逐 XCD 发起明细'
                      : `展开逐 XCD 发起明细（${xcdIo.by_xcd.length} 个 XCD）`}
                  </span>
                </button>
                {showXcdTable && (
                  <div className="mt-2 overflow-x-auto border border-slate-200 rounded">
                    <table className="w-full text-left border-collapse text-[11px] font-mono tabular-nums">
                      <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 font-sans">
                        <tr>
                          <th className="py-1.5 px-2.5 font-medium">XCD</th>
                          <th className="py-1.5 px-2 font-medium">{'归属 IOD'}</th>
                          <th className="py-1.5 px-2 font-medium text-right">{'请求数'}</th>
                          <th className="py-1.5 px-2 font-medium text-right">{'本地占比'}</th>
                          <th className="py-1.5 px-2 font-medium text-right">{'流量 (MiB)'}</th>
                          <th className="py-1.5 px-2 font-medium text-right">{'平均跨跳'}</th>
                          <th className="py-1.5 px-2.5 font-medium text-right">
                            {'平均排队'}
                          </th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {xcdIo.by_xcd.map((row) => (
                          <tr key={`xcd-${row.xcd}`} className="hover:bg-slate-50/80">
                            <td className="py-1.5 px-2.5 font-semibold text-slate-900">XCD {row.xcd}</td>
                            <td className="py-1.5 px-2 text-slate-600">IOD {row.src_iod}</td>
                            <td className="py-1.5 px-2 text-right text-slate-800">
                              {row.total_reqs.toLocaleString()}
                            </td>
                            <td className="py-1.5 px-2 text-right text-emerald-700">
                              {row.local_iod_pct.toFixed(1)}%
                            </td>
                            <td className="py-1.5 px-2 text-right text-slate-800">
                              {row.tx_mb.toFixed(2)}
                            </td>
                            <td className="py-1.5 px-2 text-right text-slate-700">
                              {fmtUs(row.avg_hop_us)}
                            </td>
                            <td className="py-1.5 px-2.5 text-right text-violet-700 font-semibold">
                              {fmtUs(row.avg_iod_queue_us)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {/* Section 2: Warp Specialization Multi-Role Pipeline + Optional Legacy Anchors */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-3.5">
          {/* Warp Specialization Roles */}
          <div className={`${anchors.length > 0 ? 'lg:col-span-7' : 'lg:col-span-12'} border border-slate-200 rounded-md p-3.5 space-y-3`}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5">
                <GitBranch className="w-3.5 h-3.5 text-slate-700 shrink-0" />
                <h5 className="text-xs font-semibold text-slate-900">
                  {'Warp Specialization 多角色流水线'}
                </h5>
              </div>
              <span className="font-mono text-[11px] text-slate-500 tabular-nums">
                {warpSpec?.sim_waves_per_cta ?? warpPhases.length} {'波前/CTA'}
                {warpSpec?.mode ? ` · ${warpSpec.mode}` : ''}
              </span>
            </div>

            {warpPhases.length > 0 ? (
              <div className="space-y-2.5">
                {warpPhases.map((p) => {
                  const meta = ROLE_META[p.role] ?? {
                    labelEn: p.role,
                    labelZh: p.role,
                    execClass: 'bg-slate-700',
                    waitClass: 'bg-amber-400',
                    accentText: 'text-slate-800',
                  };
                  const roleWaves = warpSpec?.role_counts?.[p.role];
                  const leftPct = Math.max(0, Math.min(95, (p.start_us / maxPhaseEndUs) * 100));
                  const spanPct = Math.max(
                    3,
                    Math.min(100 - leftPct, (Math.max(p.avg_dur_us, p.end_us - p.start_us) / maxPhaseEndUs) * 100)
                  );
                  const totalDur = Math.max(1e-6, p.active_exec_us + p.avg_ev_wait_us);
                  const waitSharePct = Math.min(100, (p.avg_ev_wait_us / totalDur) * 100);
                  const execSharePct = Math.max(0, 100 - waitSharePct);

                  return (
                    <div key={p.role} className="space-y-1">
                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px]">
                        <div className="flex items-center gap-2">
                          <span className={`font-semibold ${meta.accentText}`}>
                            {meta.labelZh}
                          </span>
                          {roleWaves !== undefined && (
                            <span className="font-mono text-[10px] text-slate-500">
                              {roleWaves}w/CTA
                            </span>
                          )}
                        </div>
                        <div className="font-mono text-[11px] text-slate-600 tabular-nums">
                          <span>
                            {'执行'} <strong className="text-slate-900">{fmtUs(p.active_exec_us)}</strong> µs
                          </span>
                          <span className="mx-1.5 text-slate-300">/</span>
                          <span>
                            {'等待'}{' '}
                            <strong className={p.avg_ev_wait_us > 0.1 ? 'text-amber-700' : 'text-slate-700'}>
                              {fmtUs(p.avg_ev_wait_us)}
                            </strong>{' '}
                            µs
                          </span>
                        </div>
                      </div>
                      <div className="relative w-full h-4 bg-slate-100 rounded overflow-hidden">
                        <div
                          className="absolute top-0 bottom-0 flex rounded overflow-hidden"
                          style={{ left: `${leftPct}%`, width: `${spanPct}%` }}
                          title={`${p.role}: ${fmtUs(p.start_us)} → ${fmtUs(p.end_us)} µs (exec ${fmtUs(p.active_exec_us)} µs, wait ${fmtUs(p.avg_ev_wait_us)} µs)`}
                        >
                          {waitSharePct > 0.5 && (
                            <div
                              className={`${meta.waitClass} h-full`}
                              style={{ width: `${waitSharePct}%` }}
                            />
                          )}
                          <div
                            className={`${meta.execClass} h-full`}
                            style={{ width: `${execSharePct}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  );
                })}
                <div className="flex items-center justify-between text-[10px] text-slate-500 pt-1 border-t border-slate-100 font-mono">
                  <div className="flex items-center gap-3">
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-2.5 rounded-sm bg-slate-800 inline-block" />
                      {'有效执行 / IO'}
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="w-2.5 h-2.5 rounded-sm bg-amber-400 inline-block" />
                      {'事件 / 信号等待'}
                    </span>
                  </div>
                  <span className="tabular-nums">0 → {fmtUs(maxPhaseEndUs)} µs</span>
                </div>
              </div>
            ) : (
              <div className="text-xs text-slate-500 py-4 text-center">
                {'未记录到专用 Warp 分阶段数据。'}
              </div>
            )}
          </div>

          {/* Response-Surface Arrival-Offset Anchors (Legacy Comm-Window v3 only) */}
          {anchors.length > 0 && (
          <div className="lg:col-span-5 border border-slate-200 rounded-md p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2">
              <h5 className="text-xs font-semibold text-slate-900">
                {'到达偏斜响应面锚点'}
              </h5>
              <span className="text-[11px] font-mono text-slate-500 tabular-nums">
                {anchors.length} {'锚点'}
              </span>
            </div>
            <p className="text-[11px] text-slate-500">
              {'仅对 1 个代表层跑少量偏移锚点，其余同构层直接按逐卡到达向量插值拟合完成时钟。'}
            </p>
            <div className="overflow-x-auto border border-slate-200 rounded">
              <table className="w-full text-left border-collapse text-[11px] font-mono tabular-nums">
                <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 font-sans">
                  <tr>
                    <th className="py-1.5 px-2.5 font-medium">{'锚点'}</th>
                    <th className="py-1.5 px-2 font-medium text-right">{'偏斜'}</th>
                    <th className="py-1.5 px-2 font-medium text-right">{'窗口耗时'}</th>
                    <th className="py-1.5 px-2.5 font-medium text-right">{'尾差'}</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {anchors.map((a) => (
                    <tr key={a.label} className="hover:bg-slate-50/80">
                      <td className="py-1.5 px-2.5 font-semibold text-slate-900 capitalize">
                        {a.label}
                      </td>
                      <td className="py-1.5 px-2 text-right text-slate-700">{fmtUs(a.skew_us)}</td>
                      <td className="py-1.5 px-2 text-right font-semibold text-rose-700">
                        {fmtUs(a.max_end_rel_us)}
                      </td>
                      <td className="py-1.5 px-2.5 text-right text-slate-600">
                        {fmtUs(a.finish_tail_us)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          )}
        </div>
      </div>
    </section>
  );
};
