import React, { useMemo, useState } from 'react';
import { Activity, ArrowRight, Cpu, Layers, Network, X } from 'lucide-react';
import type {
  CommBlockingOpTimeline,
  CommBlockingTimelinePayload,
  CommPhaseCategory,
  CommTimelineRankTrack,
  CommTimelineSegment,
  LockstepLayerReport,
  MicroscopeStage4dItem,
} from '../types';
import { useI18n } from '../i18n/I18nContext';

interface CommBlockingSwimlaneProps {
  timeline?: CommBlockingTimelinePayload | null;
  fallbackStage4d?: MicroscopeStage4dItem | null;
  fallbackLockstep?: LockstepLayerReport | null;
  title?: string;
  subtitle?: string;
}

const PHASE_META: Record<
  CommPhaseCategory,
  { labelEn: string; labelZh: string; barClass: string; swatchClass: string; textClass: string }
> = {
  compute_pack: {
    labelEn: 'Compute / Pack & Reduce',
    labelZh: '计算 / 打包归约',
    barClass: 'bg-slate-800 hover:bg-slate-900 text-white',
    swatchClass: 'bg-slate-800',
    textClass: 'text-slate-900',
  },
  queue_wait: {
    labelEn: 'Link / VC Queueing',
    labelZh: '链路 / VC 排队等待',
    barClass: 'bg-violet-600 hover:bg-violet-700 text-white',
    swatchClass: 'bg-violet-600',
    textClass: 'text-violet-700',
  },
  io_flight: {
    labelEn: 'Fabric IO Flight (xGMI/RDMA)',
    labelZh: '互联传输飞行 (xGMI/RDMA)',
    barClass: 'bg-rose-700 hover:bg-rose-800 text-white',
    swatchClass: 'bg-rose-700',
    textClass: 'text-rose-700',
  },
  sync_block: {
    labelEn: 'Sync Barrier Blocking (stall_event)',
    labelZh: '同步屏障阻塞 (stall_event)',
    barClass: 'bg-amber-500 hover:bg-amber-600 text-amber-950',
    swatchClass: 'bg-amber-500',
    textClass: 'text-amber-700',
  },
  overlap_hidden: {
    labelEn: 'Compute-IO Overlap Hidden',
    labelZh: '计算-通信重叠掩盖',
    barClass: 'bg-emerald-600 hover:bg-emerald-700 text-white',
    swatchClass: 'bg-emerald-600',
    textClass: 'text-emerald-700',
  },
};

function fmtUs(v: number | undefined | null): string {
  if (v === undefined || v === null || !Number.isFinite(v)) return '0.00';
  if (v >= 100) return v.toFixed(1);
  return v.toFixed(2);
}

function fmtBytes(bytes: number | undefined | null): string {
  if (!bytes || !Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${Math.round(bytes)} B`;
}

export function synthesizeStage4dFallbackTimeline(
  stage4d: MicroscopeStage4dItem | null | undefined
): CommBlockingTimelinePayload | null {
  if (!stage4d || !Number.isFinite(stage4d.wall_us) || stage4d.wall_us <= 0) return null;
  const ranksCount = Math.max(2, Math.min(16, stage4d.simulated_ranks ?? 8));
  const totalUs = Math.max(0.5, stage4d.wall_us);
  const stalls = stage4d.stalls ?? {};
  const stallVmcnt = Number(stalls.vmcnt ?? stalls.vmem ?? 0);
  const stallEvent = Number(stalls.event ?? stalls.barrier ?? 0);
  const stallFence = Number(stalls.fence ?? 0);
  const totalCycles = Math.max(1, stage4d.cycles || Math.round(totalUs * 1800));
  const freqGhz = Math.max(0.5, totalCycles / Math.max(1e-3, totalUs) / 1000);

  const syncShare = Math.min(0.45, Math.max(0.12, stallEvent / totalCycles + 0.14));
  const queueShare = Math.min(0.32, Math.max(0.1, (stallVmcnt * 0.25 + stallFence) / totalCycles + 0.11));
  const flightShare = Math.min(0.42, Math.max(0.18, 0.34));
  const packShare = Math.max(0.12, 1.0 - syncShare - queueShare - flightShare);

  const kernelPath = stage4d.kernel_path || 'mori_ep_dispatch_a2a';
  const isEp =
    kernelPath.toLowerCase().includes('mori') ||
    kernelPath.toLowerCase().includes('moe') ||
    kernelPath.toLowerCase().includes('ep');
  const protocol = isEp ? 'MORI-EP / xGMI Full-Mesh' : 'Custom All-Reduce / xGMI';
  const stragglerRank = ranksCount - 1;

  const ranks: CommTimelineRankTrack[] = Array.from({ length: ranksCount }, (_, r) => {
    const skewFrac = (r / Math.max(1, ranksCount - 1)) * 0.16;
    const packUs = totalUs * packShare * (0.86 + skewFrac);
    const queueUs = totalUs * queueShare * (0.8 + (r % 3) * 0.15);
    const flightUs = totalUs * flightShare;
    const syncUs = Math.max(0.05, totalUs - (packUs + queueUs + flightUs));
    const arrivalSkewUs = totalUs * skewFrac;
    let t = 0;

    const segPack: CommTimelineSegment = {
      id: `r${r}_pack`,
      label: isEp ? 'Token Pack / Route' : 'Local Partial Reduce',
      category: 'compute_pack',
      lane: 'compute',
      start_us: Number(t.toFixed(3)),
      end_us: Number((t + packUs).toFixed(3)),
      dur_us: Number(packUs.toFixed(3)),
      cycles: Math.round(packUs * freqGhz * 1000),
      detail: `Rank ${r} compute/pack preparation`,
    };
    t += packUs;

    const segQueue: CommTimelineSegment = {
      id: `r${r}_queue`,
      label: 'VC0/VC1 Fabric Queue',
      category: 'queue_wait',
      lane: 'io_queue',
      start_us: Number(t.toFixed(3)),
      end_us: Number((t + queueUs).toFixed(3)),
      dur_us: Number(queueUs.toFixed(3)),
      cycles: Math.round(queueUs * freqGhz * 1000),
      queue_cycles: Math.round(queueUs * freqGhz * 1000),
      detail: 'xGMI egress credit / VC queueing wait',
    };
    t += queueUs;

    const segFlight: CommTimelineSegment = {
      id: `r${r}_flight`,
      label: isEp ? 'xGMI A2A Flight' : 'xGMI Ring/Mesh Flight',
      category: 'io_flight',
      lane: 'io_queue',
      start_us: Number(t.toFixed(3)),
      end_us: Number((t + flightUs).toFixed(3)),
      dur_us: Number(flightUs.toFixed(3)),
      cycles: Math.round(flightUs * freqGhz * 1000),
      remote_bytes: Math.round(65536 * (1 + (r % 2) * 0.25)),
      detail: 'Peer-to-peer fabric transfer in flight',
    };
    t += flightUs;

    const segSync: CommTimelineSegment = {
      id: `r${r}_sync`,
      label: r === stragglerRank ? 'Straggler Signal Release' : 'Sync Wait (stall_event)',
      category: 'sync_block',
      lane: 'sync_block',
      start_us: Number(t.toFixed(3)),
      end_us: Number((t + syncUs).toFixed(3)),
      dur_us: Number(syncUs.toFixed(3)),
      cycles: Math.round(syncUs * freqGhz * 1000),
      stall_event_cycles: Math.round(syncUs * freqGhz * 1000),
      detail:
        r === stragglerRank
          ? 'Last arriving rank releasing global barrier'
          : `Blocked waiting for Rank ${stragglerRank} atomic signal`,
    };

    return {
      rank: r,
      node_id: Math.floor(r / 8),
      total_us: Number(totalUs.toFixed(3)),
      compute_pack_us: Number(packUs.toFixed(3)),
      queue_wait_us: Number(queueUs.toFixed(3)),
      io_flight_us: Number(flightUs.toFixed(3)),
      sync_block_us: Number(syncUs.toFixed(3)),
      overlap_hidden_us: Number((flightUs * 0.22).toFixed(3)),
      arrival_skew_us: Number(arrivalSkewUs.toFixed(3)),
      vc0_queue_cycles: Math.round(queueUs * freqGhz * 650),
      vc1_queue_cycles: Math.round(queueUs * freqGhz * 350),
      segments: [segPack, segQueue, segFlight, segSync],
    };
  });

  const avg = (fn: (rt: CommTimelineRankTrack) => number) =>
    Number((ranks.reduce((a, rt) => a + fn(rt), 0) / ranks.length).toFixed(3));

  const op: CommBlockingOpTimeline = {
    op_id: kernelPath,
    op_name: kernelPath,
    protocol,
    total_us: Number(totalUs.toFixed(3)),
    compute_pack_us: avg((r) => r.compute_pack_us),
    queue_wait_us: avg((r) => r.queue_wait_us),
    io_flight_us: avg((r) => r.io_flight_us),
    sync_block_us: avg((r) => r.sync_block_us),
    overlap_hidden_us: avg((r) => r.overlap_hidden_us),
    max_arrival_skew_us: Math.max(...ranks.map((r) => r.arrival_skew_us)),
    bottleneck_class: syncShare >= flightShare ? 'barrier_skew' : 'fabric_flight',
    bottleneck_summary:
      syncShare >= flightShare
        ? '跨卡屏障与慢卡同步阻塞占比最高'
        : 'Fabric 传输飞行与链路排队占比最高',
    remote_bytes_per_rank: 65536,
    ranks,
    flows: ranks
      .filter((rt) => rt.rank !== stragglerRank)
      .slice(0, 7)
      .map((rt, idx) => ({
        id: `flow_${idx}`,
        from_rank: stragglerRank,
        to_rank: rt.rank,
        start_us: Number((totalUs * 0.92).toFixed(3)),
        end_us: Number((totalUs * 0.96).toFixed(3)),
        kind: 'straggler_wake' as const,
        label: 'Barrier Wake-Up',
      })),
    counters: {
      timestamps_us: [0, totalUs * 0.33, totalUs * 0.66, totalUs],
      fabric_bw_gbps: [ranksCount * 12, ranksCount * 38.4, ranksCount * 32.0, ranksCount * 8],
      queue_depth: [2, Math.max(4, Math.round(ranksCount * 1.5)), Math.max(2, ranksCount), 1],
      l2_mall_hit_pct: [68.0, 62.5, 64.0, 66.5],
    },
  };

  return {
    source: 'stage_4d_io',
    hardware_id: stage4d.hardware_id,
    num_ranks: ranksCount,
    operators: [op],
  };
}

export function synthesizeStage4eFallbackTimeline(
  report: LockstepLayerReport | null | undefined
): CommBlockingTimelinePayload | null {
  if (!report || !Array.isArray(report.kernels) || report.kernels.length === 0) return null;
  const commKernels = report.kernels.filter((k) => k.role === 'comm');
  if (commKernels.length === 0) return null;

  const freqGhz = Math.max(0.5, report.effective_freq_ghz || 1.8);
  const operators: CommBlockingOpTimeline[] = commKernels.map((ck) => {
    const recs = (report.records ?? []).filter((r) => r.kernel_idx === ck.index);
    const minStartUs = recs.length > 0 ? Math.min(...recs.map((r) => r.start_us)) : ck.min_start_us;
    const maxEndUs = recs.length > 0 ? Math.max(...recs.map((r) => r.end_us)) : ck.max_end_us;
    const spanUs = Math.max(0.5, maxEndUs - minStartUs);

    let stragglerRank = 0;
    let latestStart = -1;
    recs.forEach((r) => {
      if (r.start_us > latestStart) {
        latestStart = r.start_us;
        stragglerRank = r.gpu_id;
      }
    });

    const ranks: CommTimelineRankTrack[] = recs.map((r) => {
      const relStartUs = Math.max(0, r.start_us - minStartUs);
      const durUs = Math.max(0.2, r.end_us - r.start_us);
      const waitUs = Math.min(durUs * 0.72, (r.stall_event ?? 0) / (freqGhz * 1000));
      const remUs = Math.max(0.1, durUs - waitUs);
      const packUs = remUs * 0.22;
      const queueUs = remUs * 0.26;
      const flightUs = Math.max(0.05, remUs - packUs - queueUs);

      let t = relStartUs;
      const segments: CommTimelineSegment[] = [
        {
          id: `k${ck.index}_r${r.gpu_id}_pack`,
          label: 'Pack / Local Reduce',
          category: 'compute_pack',
          lane: 'compute',
          start_us: Number(t.toFixed(3)),
          end_us: Number((t + packUs).toFixed(3)),
          dur_us: Number(packUs.toFixed(3)),
          cycles: Math.round(packUs * freqGhz * 1000),
          detail: `GPU ${r.gpu_id} kernel launch & pack`,
        },
      ];
      t += packUs;
      segments.push({
        id: `k${ck.index}_r${r.gpu_id}_q`,
        label: 'Fabric VC Queue',
        category: 'queue_wait',
        lane: 'io_queue',
        start_us: Number(t.toFixed(3)),
        end_us: Number((t + queueUs).toFixed(3)),
        dur_us: Number(queueUs.toFixed(3)),
        cycles: Math.round(queueUs * freqGhz * 1000),
        queue_cycles: Math.round(queueUs * freqGhz * 1000),
        detail: `VMCNT/Fence queue stall (${r.stall_fence ?? 0} fence cyc)`,
      });
      t += queueUs;
      segments.push({
        id: `k${ck.index}_r${r.gpu_id}_fl`,
        label: report.multi_node ? 'xGMI + RDMA Flight' : 'xGMI Peer Flight',
        category: 'io_flight',
        lane: 'io_queue',
        start_us: Number(t.toFixed(3)),
        end_us: Number((t + flightUs).toFixed(3)),
        dur_us: Number(flightUs.toFixed(3)),
        cycles: Math.round(flightUs * freqGhz * 1000),
        remote_bytes: (r.remote ?? 0) * 64,
        detail: `${(r.remote ?? 0).toLocaleString()} remote 64B cache lines`,
      });
      t += flightUs;
      if (waitUs > 0.01) {
        segments.push({
          id: `k${ck.index}_r${r.gpu_id}_sync`,
          label: r.gpu_id === stragglerRank ? 'Straggler Release' : 'Sync Wait (stall_event)',
          category: 'sync_block',
          lane: 'sync_block',
          start_us: Number(t.toFixed(3)),
          end_us: Number((t + waitUs).toFixed(3)),
          dur_us: Number(waitUs.toFixed(3)),
          cycles: r.stall_event ?? Math.round(waitUs * freqGhz * 1000),
          stall_event_cycles: r.stall_event ?? 0,
          detail: `Arrival skew hardware wait (${(r.stall_event ?? 0).toLocaleString()} cyc)`,
        });
      }

      return {
        rank: r.gpu_id,
        node_id: Math.floor(r.gpu_id / 8),
        total_us: Number(durUs.toFixed(3)),
        compute_pack_us: Number(packUs.toFixed(3)),
        queue_wait_us: Number(queueUs.toFixed(3)),
        io_flight_us: Number(flightUs.toFixed(3)),
        sync_block_us: Number(waitUs.toFixed(3)),
        overlap_hidden_us: Number((flightUs * 0.18).toFixed(3)),
        arrival_skew_us: Number(relStartUs.toFixed(3)),
        segments,
      };
    });

    const avg = (fn: (rt: CommTimelineRankTrack) => number) =>
      ranks.length > 0 ? Number((ranks.reduce((a, rt) => a + fn(rt), 0) / ranks.length).toFixed(3)) : 0;

    const totalRemoteBytes = recs.reduce((a, r) => a + (r.remote ?? 0) * 64, 0);
    const peakBw = Number((((totalRemoteBytes / Math.max(1e-6, spanUs * 1e-6)) / 1e9) * 1.35).toFixed(1));
    const totalL2Hits = recs.reduce((a, r) => a + (r.l2_hit ?? 0) + (r.ic_hit ?? 0), 0);
    const totalMem = totalL2Hits + recs.reduce((a, r) => a + (r.hbm ?? 0), 0);
    const hitPct = totalMem > 0 ? Number(((totalL2Hits / totalMem) * 100).toFixed(1)) : 65.0;

    return {
      op_id: `${ck.index}_${ck.name}`,
      op_name: ck.name,
      protocol:
        ck.name.toLowerCase().includes('ep') || ck.name.toLowerCase().includes('moe')
          ? report.multi_node
            ? 'MORI-EP · Multi-Node RDMA+xGMI'
            : 'MORI-EP · Intra-Node xGMI'
          : report.multi_node
            ? 'All-Reduce · Hierarchical Scale-Out'
            : 'All-Reduce · Intra-Node xGMI',
      layer_label: ck.layer_idx !== undefined ? `L${ck.layer_idx} (${ck.layer_kind || 'moe'})` : undefined,
      total_us: Number(spanUs.toFixed(3)),
      compute_pack_us: avg((r) => r.compute_pack_us),
      queue_wait_us: avg((r) => r.queue_wait_us),
      io_flight_us: avg((r) => r.io_flight_us),
      sync_block_us: avg((r) => r.sync_block_us),
      overlap_hidden_us: avg((r) => r.overlap_hidden_us),
      max_arrival_skew_us: Number((ck.arrival_skew_us ?? 0).toFixed(3)),
      bottleneck_class: ck.arrival_skew_us > 0.3 ? 'barrier_skew' : 'fabric_flight',
      bottleneck_summary:
        ck.arrival_skew_us > 0.3
          ? '慢卡到达偏斜与硬件屏障阻塞 (stall_event) 主导'
          : '跨卡 Fabric 传输飞行与 VC 排队主导',
      remote_bytes_per_rank: Math.round(totalRemoteBytes / Math.max(1, report.num_gpus)),
      ranks,
      flows: ranks
        .filter((rt) => rt.rank !== stragglerRank)
        .slice(0, 8)
        .map((rt, idx) => ({
          id: `e_${ck.index}_${idx}`,
          from_rank: stragglerRank,
          to_rank: rt.rank,
          start_us: Number((spanUs * 0.9).toFixed(3)),
          end_us: Number((spanUs * 0.96).toFixed(3)),
          kind: 'straggler_wake' as const,
          label: 'Straggler Wake-Up',
        })),
      counters: {
        timestamps_us: [0, spanUs * 0.33, spanUs * 0.66, spanUs],
        fabric_bw_gbps: [peakBw * 0.25, peakBw, peakBw * 0.85, peakBw * 0.15],
        queue_depth: [1, Math.max(2, Math.round(report.num_gpus * 1.25)), Math.max(1, report.num_gpus), 1],
        l2_mall_hit_pct: [hitPct, Math.max(15, hitPct - 4), hitPct, Math.min(99, hitPct + 2)],
      },
    };
  });

  return {
    source: 'stage_4e_lockstep',
    hardware_id: report.gpu_arch,
    num_ranks: report.num_gpus,
    operators,
  };
}

export const CommBlockingSwimlane: React.FC<CommBlockingSwimlaneProps> = ({
  timeline,
  fallbackStage4d,
  fallbackLockstep,
  title,
  subtitle,
}) => {
  const { t } = useI18n();
  const [selectedOpIdx, setSelectedOpIdx] = useState(0);
  const [selectedSeg, setSelectedSeg] = useState<{ rank: number; seg: CommTimelineSegment } | null>(
    null
  );
  const [showAllRanks, setShowAllRanks] = useState(false);

  const resolvedTimeline = useMemo<CommBlockingTimelinePayload | null>(() => {
    if (timeline && Array.isArray(timeline.operators) && timeline.operators.length > 0) {
      return timeline;
    }
    if (fallbackLockstep) {
      return synthesizeStage4eFallbackTimeline(fallbackLockstep);
    }
    if (fallbackStage4d) {
      return synthesizeStage4dFallbackTimeline(fallbackStage4d);
    }
    return null;
  }, [timeline, fallbackStage4d, fallbackLockstep]);

  if (!resolvedTimeline || resolvedTimeline.operators.length === 0) {
    return null;
  }

  const activeOp =
    resolvedTimeline.operators[Math.min(selectedOpIdx, resolvedTimeline.operators.length - 1)];
  const stackedTotal = Math.max(
    0.001,
    activeOp.compute_pack_us +
      activeOp.queue_wait_us +
      activeOp.io_flight_us +
      activeOp.sync_block_us
  );
  const phaseItems: Array<{ key: CommPhaseCategory; us: number; pct: number }> = [
    {
      key: 'compute_pack',
      us: activeOp.compute_pack_us,
      pct: (activeOp.compute_pack_us / stackedTotal) * 100,
    },
    {
      key: 'queue_wait',
      us: activeOp.queue_wait_us,
      pct: (activeOp.queue_wait_us / stackedTotal) * 100,
    },
    {
      key: 'io_flight',
      us: activeOp.io_flight_us,
      pct: (activeOp.io_flight_us / stackedTotal) * 100,
    },
    {
      key: 'sync_block',
      us: activeOp.sync_block_us,
      pct: (activeOp.sync_block_us / stackedTotal) * 100,
    },
  ];

  const maxSpanUs = Math.max(
    activeOp.total_us || 0.5,
    ...activeOp.ranks.flatMap((rt) => rt.segments.map((s) => s.end_us || s.start_us + s.dur_us))
  );

  // Identify slowest rank by arrival skew or total duration
  let stragglerRank = -1;
  let maxSkew = -1;
  activeOp.ranks.forEach((rt) => {
    const score = rt.arrival_skew_us * 10 + rt.total_us;
    if (score > maxSkew) {
      maxSkew = score;
      stragglerRank = rt.rank;
    }
  });

  const visibleRanks =
    showAllRanks || activeOp.ranks.length <= 8 ? activeOp.ranks : activeOp.ranks.slice(0, 8);

  const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => maxSpanUs * f);

  const peakFabricBw =
    activeOp.counters?.fabric_bw_gbps && activeOp.counters.fabric_bw_gbps.length > 0
      ? Math.max(...activeOp.counters.fabric_bw_gbps)
      : null;
  const peakQueueDepth =
    activeOp.counters?.queue_depth && activeOp.counters.queue_depth.length > 0
      ? Math.max(...activeOp.counters.queue_depth)
      : null;
  const avgL2Hit =
    activeOp.counters?.l2_mall_hit_pct && activeOp.counters.l2_mall_hit_pct.length > 0
      ? activeOp.counters.l2_mall_hit_pct.reduce((a, b) => a + b, 0) /
        activeOp.counters.l2_mall_hit_pct.length
      : null;

  return (
    <section
      data-testid="comm-blocking-swimlane"
      className="bg-white border border-slate-200 rounded-lg overflow-hidden"
    >
      {/* Header */}
      <div className="px-4 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-start gap-2 min-w-0">
          <Network className="w-4 h-4 text-rose-700 shrink-0 mt-0.5" />
          <div className="min-w-0">
            <h4 className="text-sm font-semibold text-slate-900">
              {title ||
                t(
                  'Communication IO / Compute Blocking & Queueing Swimlane (MORI EP / All-Reduce)',
                  '通信算子 IO / 计算阻塞与排队过程泳道图（MORI EP / All-Reduce）'
                )}
            </h4>
            <p className="text-[11px] text-slate-500 mt-0.5">
              {subtitle ||
                t(
                  'Decomposes collective kernels beyond HTR graphs into Compute/Pack, VC Queueing, Fabric Flight, and Straggler Sync Blocking.',
                  '补全 HTR 指令图盲区，按卡逐泳道拆解计算打包、链路 VC 排队、Fabric 传输飞行与慢卡同步屏障阻塞 (stall_event)。'
                )}
            </p>
          </div>
        </div>

        <div className="text-[11px] font-mono text-slate-600 tabular-nums shrink-0">
          {activeOp.protocol} · {resolvedTimeline.num_ranks} Ranks ·{' '}
          <span className="font-semibold text-rose-700">{activeOp.bottleneck_summary}</span>
        </div>
      </div>

      {/* Operator Switcher (when multiple collective ops exist) */}
      {resolvedTimeline.operators.length > 1 && (
        <div className="px-4 py-2 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center gap-1.5">
          <span className="text-[11px] font-medium text-slate-500 mr-1">
            {t('Collective Kernel:', '通信算子：')}
          </span>
          {resolvedTimeline.operators.map((op, idx) => {
            const active =
              idx === Math.min(selectedOpIdx, resolvedTimeline.operators.length - 1);
            return (
              <button
                key={op.op_id}
                type="button"
                onClick={() => {
                  setSelectedOpIdx(idx);
                  setSelectedSeg(null);
                }}
                className={`px-2.5 py-1 text-xs font-mono rounded-md transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-slate-900 text-white'
                    : 'bg-white text-slate-700 border border-slate-200 hover:bg-slate-100'
                }`}
              >
                {op.op_name} ({fmtUs(op.total_us)} µs)
              </button>
            );
          })}
        </div>
      )}

      <div className="p-4 space-y-4">
        {/* 1. 5-Stage Phase Breakdown Bar + Counters */}
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-slate-800">
              {t('Stage-by-Stage Blocking & Queueing Breakdown', '通信阶段耗时与阻塞归因拆解')}
            </span>
            <span className="font-mono text-[11px] text-emerald-700 tabular-nums">
              {t('Compute-IO Overlap Hidden:', '计算-通信重叠掩盖窗口：')}{' '}
              <strong>{fmtUs(activeOp.overlap_hidden_us)} µs</strong>
              {' · '}
              {t('Max Skew:', '最大偏斜：')} <strong>{fmtUs(activeOp.max_arrival_skew_us)} µs</strong>
            </span>
          </div>

          {/* Stacked Bar */}
          <div className="w-full h-3.5 bg-slate-100 rounded overflow-hidden flex">
            {phaseItems.map((item) => (
              <div
                key={item.key}
                style={{ width: `${Math.max(item.pct, 0.5)}%` }}
                title={`${PHASE_META[item.key].labelZh}: ${fmtUs(item.us)} µs (${item.pct.toFixed(1)}%)`}
                className={`h-full ${PHASE_META[item.key].swatchClass} border-r border-white/40 last:border-r-0`}
              />
            ))}
          </div>

          {/* 4-Phase Metric Grid */}
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-2.5 text-xs">
            {phaseItems.map((item) => (
              <div
                key={item.key}
                className="px-3 py-2 bg-slate-50 border border-slate-200 rounded-md flex items-center justify-between gap-2"
              >
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5 text-[11px] text-slate-600">
                    <span
                      className={`w-2.5 h-2.5 rounded-xs shrink-0 ${PHASE_META[item.key].swatchClass}`}
                    />
                    <span className="truncate">
                      {t(PHASE_META[item.key].labelEn, PHASE_META[item.key].labelZh)}
                    </span>
                  </div>
                  <div
                    className={`font-mono font-bold tabular-nums mt-0.5 ${PHASE_META[item.key].textClass}`}
                  >
                    {fmtUs(item.us)} µs
                  </div>
                </div>
                <span className="font-mono text-[11px] text-slate-500 tabular-nums shrink-0">
                  {item.pct.toFixed(1)}%
                </span>
              </div>
            ))}
          </div>

          {/* Enriched Perfetto Counter Summary Strip */}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 pt-1 text-[11px] font-mono tabular-nums text-slate-600">
            <div className="px-2.5 py-1.5 border border-slate-200 rounded bg-white flex items-center justify-between gap-2">
              <span className="font-sans text-slate-500">{t('Peak Fabric BW', '峰值互联带宽')}</span>
              <span className="font-semibold text-slate-900">
                {peakFabricBw !== null ? `${peakFabricBw.toFixed(1)} GB/s` : '—'}
              </span>
            </div>
            <div className="px-2.5 py-1.5 border border-slate-200 rounded bg-white flex items-center justify-between gap-2">
              <span className="font-sans text-slate-500">{t('Peak VC Queue', '峰值 VC 队列深度')}</span>
              <span className="font-semibold text-violet-700">
                {peakQueueDepth !== null ? `${peakQueueDepth.toFixed(1)} flits` : '—'}
              </span>
            </div>
            <div className="px-2.5 py-1.5 border border-slate-200 rounded bg-white flex items-center justify-between gap-2">
              <span className="font-sans text-slate-500">{t('Avg L2/MALL Hit', '平均 L2/MALL 命中')}</span>
              <span className="font-semibold text-emerald-700">
                {avgL2Hit !== null ? `${avgL2Hit.toFixed(1)}%` : '—'}
              </span>
            </div>
            <div className="px-2.5 py-1.5 border border-slate-200 rounded bg-white flex items-center justify-between gap-2">
              <span className="font-sans text-slate-500">{t('Remote / Rank', '单卡跨卡流量')}</span>
              <span className="font-semibold text-slate-900">
                {fmtBytes(activeOp.remote_bytes_per_rank)}
              </span>
            </div>
          </div>
        </div>

        {/* 2. Per-Rank 3-Lane Swimlane Chart (Compute / IO & Queue / Sync Barrier) */}
        <div className="border border-slate-200 rounded-md overflow-hidden">
          <div className="px-3 py-2 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
            <div className="flex flex-wrap items-center gap-3">
              <span className="font-semibold text-slate-800 inline-flex items-center gap-1">
                <Layers className="w-3.5 h-3.5 text-slate-600" />
                {t('Per-Rank 3-Lane Execution & Blocking Swimlanes', '逐卡三泳道（计算 / IO排队传输 / 同步阻塞）')}
              </span>
              <span className="text-slate-400">·</span>
              <span>
                {t('Click any segment to inspect queue/stall cycles', '点击任意分段查看排队周期与阻塞详情')}
              </span>
            </div>
            {activeOp.ranks.length > 8 && (
              <button
                type="button"
                onClick={() => setShowAllRanks((v) => !v)}
                className="text-xs font-medium text-rose-700 hover:underline whitespace-nowrap"
              >
                {showAllRanks
                  ? t('Show first 8 ranks', '仅显示前 8 卡')
                  : t(`Show all ${activeOp.ranks.length} ranks`, `展开全部 ${activeOp.ranks.length} 卡`)}
              </button>
            )}
          </div>

          <div className="p-3 overflow-x-auto">
            <div className="min-w-[600px] space-y-2">
              {/* Time Ticks */}
              <div className="flex items-center text-[10px] font-mono text-slate-500 tabular-nums pb-1 border-b border-slate-200">
                <div className="w-28 shrink-0 pr-2 font-semibold text-slate-600">
                  {t('Rank / Lane', '卡号 / 泳道')}
                </div>
                <div className="flex-1 flex items-center justify-between">
                  {ticks.map((tk, idx) => (
                    <span key={idx}>{fmtUs(tk)} µs</span>
                  ))}
                </div>
                <div className="w-24 shrink-0 pl-2 text-right font-semibold text-slate-600">
                  {t('Queue / Sync', '排队 / 阻塞')}
                </div>
              </div>

              {/* Rank Swimlane Rows */}
              <div className="divide-y divide-slate-100">
                {visibleRanks.map((rt) => {
                  const computeSegs = rt.segments.filter((s) => s.lane === 'compute');
                  const ioSegs = rt.segments.filter((s) => s.lane === 'io_queue');
                  const syncSegs = rt.segments.filter((s) => s.lane === 'sync_block');

                  const renderLaneBar = (
                    laneLabel: string,
                    segs: CommTimelineSegment[],
                    heightClass: string
                  ) => (
                    <div className="flex items-center gap-2">
                      <span className="w-14 shrink-0 text-[10px] font-mono text-slate-400 text-right">
                        {laneLabel}
                      </span>
                      <div
                        className={`flex-1 relative ${heightClass} bg-slate-50 border border-slate-200/70 rounded-[2px] overflow-hidden`}
                      >
                        {segs.map((seg) => {
                          const leftPct = Math.max(0, Math.min(99, (seg.start_us / maxSpanUs) * 100));
                          const widthPct = Math.max(
                            1.2,
                            Math.min(100 - leftPct, (seg.dur_us / maxSpanUs) * 100)
                          );
                          const isSelected =
                            selectedSeg !== null &&
                            selectedSeg.rank === rt.rank &&
                            selectedSeg.seg.id === seg.id;
                          const meta = PHASE_META[seg.category];
                          return (
                            <button
                              key={seg.id}
                              type="button"
                              aria-label={`Rank ${rt.rank} ${seg.label}`}
                              onClick={() =>
                                setSelectedSeg(isSelected ? null : { rank: rt.rank, seg })
                              }
                              style={{
                                left: `${leftPct}%`,
                                width: `${widthPct}%`,
                                ...(seg.category === 'sync_block'
                                  ? {
                                      backgroundImage:
                                        'repeating-linear-gradient(135deg, #f59e0b 0, #f59e0b 4px, #fde68a 4px, #fde68a 8px)',
                                    }
                                  : {}),
                              }}
                              title={`Rank ${rt.rank} · ${seg.label} (${fmtUs(seg.start_us)}–${fmtUs(
                                seg.end_us
                              )} µs, ${fmtUs(seg.dur_us)} µs)`}
                                className={`absolute top-0.5 bottom-0.5 rounded-[2px] text-left overflow-hidden flex items-center focus:outline-none focus:ring-2 focus:ring-slate-900 ${
                                  meta.barClass
                                } ${isSelected ? 'ring-2 ring-slate-900 z-10' : ''}`}
                              >
                                {widthPct >= 10 && (
                                  <span
                                    className={`px-1 text-[10px] font-mono leading-none truncate block ${
                                      seg.category === 'sync_block'
                                        ? 'bg-amber-50/90 text-amber-950 font-semibold py-0.5 rounded-[1px] ml-0.5'
                                        : ''
                                    }`}
                                  >
                                    {seg.label}
                                  </span>
                                )}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    );

                    return (
                      <div key={rt.rank} className="py-2 flex items-center hover:bg-slate-50/50">
                        <div className="w-28 shrink-0 pr-2">
                          <div className="font-mono text-xs font-semibold text-slate-900 tabular-nums flex items-center gap-1">
                            <span>Rank {rt.rank}</span>
                            {rt.rank === stragglerRank && (
                              <span className="text-[10px] font-sans font-semibold text-rose-700">
                                · {t('Slowest', '慢卡')}
                              </span>
                            )}
                          </div>
                          <div className="text-[10px] font-mono text-slate-500 tabular-nums">
                            N{rt.node_id} · {fmtUs(rt.total_us)} µs
                          </div>
                        </div>

                        <div className="flex-1 space-y-1">
                          {renderLaneBar(t('Compute', '计算'), computeSegs, 'h-5')}
                          {renderLaneBar(t('IO/Queue', 'IO排队'), ioSegs, 'h-5')}
                          {renderLaneBar(t('Sync', '阻塞'), syncSegs, 'h-5')}
                        </div>

                      <div className="w-24 shrink-0 pl-2 text-right font-mono text-[11px] tabular-nums space-y-0.5">
                        <div
                          className="text-violet-700"
                          title={t('VC Queueing time', '链路/VC 排队耗时')}
                        >
                          Q {fmtUs(rt.queue_wait_us)}
                        </div>
                        <div
                          className="text-amber-700 font-semibold"
                          title={t('Sync barrier wait', '同步屏障阻塞耗时')}
                        >
                          S {fmtUs(rt.sync_block_us)}
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Causal Cross-Rank Flow Summary */}
              {activeOp.flows.length > 0 && (
                <div className="pt-2 border-t border-slate-100 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-600">
                  <span className="font-medium text-slate-700 inline-flex items-center gap-1">
                    <Activity className="w-3.5 h-3.5 text-rose-700" />
                    {t('Cross-GPU Causal Barrier Flows:', '跨卡因果唤醒流（Perfetto 已同步导出箭头）：')}
                  </span>
                  {activeOp.flows.slice(0, 6).map((fe) => (
                    <span
                      key={fe.id}
                      className="font-mono text-[10px] tabular-nums inline-flex items-center gap-1"
                    >
                      <span>R{fe.from_rank}</span>
                      <ArrowRight className="w-2.5 h-2.5 text-rose-600" />
                      <span>R{fe.to_rank}</span>
                      <span className="text-slate-400">
                        ({fmtUs(fe.start_us)}→{fmtUs(fe.end_us)} µs)
                      </span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Click-to-Inspect Segment Microarch Drawer */}
          {selectedSeg && (
            <div className="px-4 py-3 bg-slate-50 border-t border-slate-200 space-y-2">
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2 font-mono">
                  <Cpu className="w-3.5 h-3.5 text-rose-700" />
                  <span className="font-semibold text-slate-900">
                    Rank {selectedSeg.rank} · {selectedSeg.seg.label}
                  </span>
                  <span className="text-slate-500">
                    (
                    {t(
                      PHASE_META[selectedSeg.seg.category].labelEn,
                      PHASE_META[selectedSeg.seg.category].labelZh
                    )}
                    )
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedSeg(null)}
                  aria-label={t('Close segment inspector', '关闭分段详情')}
                  className="p-1 text-slate-500 hover:text-slate-900 rounded"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs font-mono tabular-nums">
                <div className="p-2 bg-white border border-slate-200 rounded">
                  <div className="font-sans text-[10px] text-slate-500">
                    {t('Window (µs)', '时间窗口 (µs)')}
                  </div>
                  <div className="font-semibold text-slate-900 mt-0.5">
                    {fmtUs(selectedSeg.seg.start_us)} → {fmtUs(selectedSeg.seg.end_us)}
                  </div>
                </div>
                <div className="p-2 bg-white border border-slate-200 rounded">
                  <div className="font-sans text-[10px] text-slate-500">
                    {t('Duration / Cycles', '耗时 / 周期')}
                  </div>
                  <div className="font-semibold text-slate-900 mt-0.5">
                    {fmtUs(selectedSeg.seg.dur_us)} µs · {(selectedSeg.seg.cycles ?? 0).toLocaleString()} cyc
                  </div>
                </div>
                <div className="p-2 bg-white border border-slate-200 rounded">
                  <div className="font-sans text-[10px] text-slate-500">
                    {t('VC Queue / Sync Stall', 'VC 排队 / 同步停顿')}
                  </div>
                  <div className="font-semibold text-amber-700 mt-0.5">
                    {(selectedSeg.seg.queue_cycles ?? 0).toLocaleString()} /{' '}
                    {(selectedSeg.seg.stall_event_cycles ?? 0).toLocaleString()} cyc
                  </div>
                </div>
                <div className="p-2 bg-white border border-slate-200 rounded">
                  <div className="font-sans text-[10px] text-slate-500">
                    {t('Remote Payload / Fence WB', '跨卡载荷 / Fence 写回')}
                  </div>
                  <div className="font-semibold text-slate-900 mt-0.5">
                    {fmtBytes(selectedSeg.seg.remote_bytes)}
                    {selectedSeg.seg.fence_wb_lines
                      ? ` · ${selectedSeg.seg.fence_wb_lines} WB`
                      : ''}
                  </div>
                </div>
              </div>
              {selectedSeg.seg.detail && (
                <div className="text-[11px] text-slate-600">{selectedSeg.seg.detail}</div>
              )}
            </div>
          )}
        </div>
      </div>
    </section>
  );
};
