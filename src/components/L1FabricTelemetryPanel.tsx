import React, { useState } from 'react';
import type { L1FabricTelemetry, L1HtrMemioResult } from '../types';
import { formatFixed } from '../utils/simFormat';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SortableTh } from './SortableTh';

interface L1FabricTelemetryPanelProps {
  telemetry?: L1FabricTelemetry;
  htrMemio?: L1HtrMemioResult | null;
}

function formatBytesCompact(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 B';
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${bytes} B`;
}

export const L1FabricTelemetryPanel: React.FC<L1FabricTelemetryPanelProps> = ({
  telemetry,
  htrMemio,
}) => {
  const topo = telemetry?.topology;
  const fb = telemetry?.feedback;
  const fab = topo ?? fb;
  const fabAtomic = telemetry?.fabric_atomic;
  const atomic = telemetry?.atomic;
  const events = telemetry?.events;
  const sdma = telemetry?.sdma;
  const links = telemetry?.links ?? [];
  const [linkSort, setLinkSort] = useState<SortState | null>({ key: 'tx_bytes', dir: 'desc' });

  const hasAnyTelemetry =
    Boolean(fab) ||
    Boolean(fabAtomic) ||
    Boolean(atomic && Object.keys(atomic).length > 0) ||
    Boolean(events && Object.keys(events).length > 0) ||
    Boolean(sdma && Object.keys(sdma).length > 0) ||
    links.length > 0;

  if (!hasAnyTelemetry && !htrMemio) {
    return null;
  }

  const memioMeta = (htrMemio?.metadata ?? {}) as Record<string, unknown>;
  const memioCoh = (memioMeta.coherence ?? null) as Record<string, unknown> | null;
  const memioAtomic = (memioMeta.atomics ?? null) as Record<string, unknown> | null;

  return (
    <div className="space-y-4">
      {/* Topology Fabric / Feedback Telemetry */}
      {fab && (
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              {topo ? 'Topology-Aware Fabric Feedback (L1 Cycle)' : 'Cycle Fabric Feedback'}
            </h3>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
              {topo ? `${topo.routes} routes · unrouted ${topo.unrouted}` : 'aggregate fabric'} ·
              makespan {fab.fabric_makespan_cycle.toLocaleString()} cyc
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Remote Reqs (Stalled)</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {fab.remote_reqs.toLocaleString()} ({fab.stalled_reqs.toLocaleString()})
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Fabric TX / Packets</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {formatBytesCompact(fab.tx_bytes)} · {fab.packets.toLocaleString()} pkts
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Queue / Credit Stall</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {fab.queue_cycles.toLocaleString()} / {fab.credit_stall_cycles.toLocaleString()} cyc
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Scoreboard Stall</div>
              <div className="text-rose-700 font-semibold mt-0.5">
                {fab.scoreboard_stall_cycles.toLocaleString()} cyc
              </div>
            </div>
          </div>

          {topo && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono text-slate-600 tabular-nums pt-1 border-t border-slate-100">
              <span>ECN Marks: {topo.ecn_marks.toLocaleString()}</span>
              <span>·</span>
              <span>CNP Sent: {topo.cnp_sent.toLocaleString()}</span>
              <span>·</span>
              <span>PFC Frames: {topo.pfc_frames.toLocaleString()}</span>
              <span>·</span>
              <span>PFC Pause: {topo.pfc_pause_cycles.toLocaleString()} cyc</span>
              <span>·</span>
              <span>Shared Clock: {topo.shared_clock_cycle.toLocaleString()} cyc</span>
            </div>
          )}
        </div>
      )}

      {/* IF Atomic Unit, Event Sync & SDMA Telemetry */}
      {(fabAtomic || atomic || events || sdma) && (
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            IF Atomic RMW, Event Sync &amp; SDMA Engine Counters
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs font-mono tabular-nums">
            {(atomic || fabAtomic) && (
              <div className="border border-slate-200 rounded-md p-3 space-y-1">
                <div className="text-[11px] font-sans font-semibold text-slate-700">
                  Infinity Fabric Atomics (P2)
                </div>
                <div className="text-slate-900">
                  IF Reqs: {(fabAtomic?.if_atomic_reqs ?? atomic?.if_reqs ?? 0).toLocaleString()}
                </div>
                {atomic && (
                  <div className="text-slate-600">
                    Downgraded: {(atomic.downgraded ?? 0).toLocaleString()} · Unsupported:{' '}
                    {(atomic.unsupported ?? 0).toLocaleString()}
                  </div>
                )}
                {fabAtomic && (
                  <div className="text-slate-600">
                    Serialize: {fabAtomic.serialize_cycles.toLocaleString()} cyc · Exec:{' '}
                    {fabAtomic.exec_cycles.toLocaleString()} cyc
                  </div>
                )}
              </div>
            )}

            {events && (
              <div className="border border-slate-200 rounded-md p-3 space-y-1">
                <div className="text-[11px] font-sans font-semibold text-slate-700">
                  Signal / Event Waits (P3-A)
                </div>
                <div className="text-slate-900">
                  Waits: {(events.waits ?? 0).toLocaleString()} · Wakes:{' '}
                  {(events.wakes ?? 0).toLocaleString()}
                </div>
                <div className="text-slate-600">
                  Timeouts: {(events.timeouts ?? 0).toLocaleString()}
                  {typeof events.wait_cycles === 'number'
                    ? ` · Wait: ${events.wait_cycles.toLocaleString()} cyc`
                    : ''}
                </div>
              </div>
            )}

            {sdma && (
              <div className="border border-slate-200 rounded-md p-3 space-y-1">
                <div className="text-[11px] font-sans font-semibold text-slate-700">
                  Async SDMA Offload (P3-A)
                </div>
                <div className="text-slate-900">
                  Ops: {(sdma.ops ?? 0).toLocaleString()} · Bytes:{' '}
                  {formatBytesCompact(sdma.bytes ?? 0)}
                </div>
                <div className="text-slate-600">
                  {typeof sdma.busy_cycles === 'number'
                    ? `Busy: ${sdma.busy_cycles.toLocaleString()} cyc`
                    : typeof sdma.cycles === 'number'
                      ? `Cycles: ${sdma.cycles.toLocaleString()} cyc`
                      : 'Completed cleanly'}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Per-Link Fabric Table */}
      {links.length > 0 && (
        <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              Active Per-Link Fabric Telemetry ([FabricLink])
            </h3>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
              {links.length} active links
            </span>
          </div>
          <div className="overflow-x-auto">
            {(() => {
              const sortedLinks = sortRows(links, linkSort, {
                id: (l) => l.id,
                kind: (l) => l.kind,
                bw: (l) => l.bw_gbps,
                lat: (l) => l.latency_us,
                tx_bytes: (l) => l.tx_bytes,
                packets: (l) => l.packets,
                queue: (l) => l.queue_cycles,
                credit: (l) => l.credit_stall_cycles,
                ecn: (l) => l.ecn_marks + l.pfc_frames,
              });
              return (
                <table className="w-full text-xs text-left">
                  <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                    <tr>
                      <SortableTh label="Link ID" sortKey="id" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} className="py-2 px-3" />
                      <SortableTh label="Kind" sortKey="kind" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} className="py-2 px-3" />
                      <SortableTh label="BW (GB/s)" sortKey="bw" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="Lat (us)" sortKey="lat" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="TX" sortKey="tx_bytes" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="Pkts" sortKey="packets" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="Queue Cyc" sortKey="queue" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="Credit Stall" sortKey="credit" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                      <SortableTh label="ECN / PFC" sortKey="ecn" sort={linkSort} onSort={(k) => setLinkSort((p) => toggleSort(p, k))} align="right" className="py-2 px-3" />
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100 font-mono tabular-nums">
                    {sortedLinks.map((lk) => (
                      <tr key={lk.id} className="hover:bg-slate-50">
                        <td className="py-2 px-3 text-slate-900 font-medium">{lk.id}</td>
                        <td className="py-2 px-3 text-slate-600">{lk.kind}</td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {formatFixed(lk.bw_gbps, 1)}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {formatFixed(lk.latency_us, 3)}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-900">
                          {formatBytesCompact(lk.tx_bytes)}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {lk.packets.toLocaleString()}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {lk.queue_cycles.toLocaleString()}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {lk.credit_stall_cycles.toLocaleString()}
                        </td>
                        <td className="py-2 px-3 text-right text-slate-700">
                          {lk.ecn_marks} / {lk.pfc_frames}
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

      {/* HTR-to-MemIO Coherence & Capability Audit */}
      {htrMemio && (
        <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-500">
              HTR-to-MemIO Coherence &amp; IF Atomic Capability Audit
            </h3>
            <span className="text-[11px] font-mono text-slate-500 tabular-nums">
              {htrMemio.htr_summary.workgroups} WGs · {htrMemio.htr_summary.vmem_ops} VMEM ops ·{' '}
              {htrMemio.htr_summary.sdma_ops} SDMA ops
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono tabular-nums">
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Remote / Local Ops</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {htrMemio.htr_summary.remote_ops.toLocaleString()} /{' '}
                {htrMemio.htr_summary.local_ops.toLocaleString()}
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Atomics (System Scope)</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {htrMemio.htr_summary.atomics.toLocaleString()} (
                {htrMemio.htr_summary.system_scope_atomics.toLocaleString()})
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">Downgraded / Unsup IF</div>
              <div
                className={`font-semibold mt-0.5 ${
                  htrMemio.htr_summary.downgraded_atomics > 0 ||
                  htrMemio.htr_summary.unsupported_if_atomics > 0
                    ? 'text-amber-700'
                    : 'text-emerald-700'
                }`}
              >
                {htrMemio.htr_summary.downgraded_atomics} /{' '}
                {htrMemio.htr_summary.unsupported_if_atomics}
              </div>
            </div>
            <div className="border border-slate-100 rounded p-2.5 bg-slate-50">
              <div className="text-slate-500 font-sans">MemIO Makespan</div>
              <div className="text-slate-900 font-semibold mt-0.5">
                {formatFixed(htrMemio.total_us ?? htrMemio.makespan_us ?? 0, 2)} us
              </div>
            </div>
          </div>

          {(memioCoh || memioAtomic) && (
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono text-slate-600 tabular-nums pt-1 border-t border-slate-100">
              {memioCoh && (
                <>
                  <span>Coherence: {String(memioCoh.protocol ?? 'moesi').toUpperCase()}</span>
                  <span>·</span>
                  <span>Invalidations: {Number(memioCoh.invalidations ?? 0).toLocaleString()}</span>
                  <span>·</span>
                  <span>Dirty Recalls: {Number(memioCoh.dirty_recalls ?? 0).toLocaleString()}</span>
                </>
              )}
              {memioAtomic && (
                <>
                  <span>·</span>
                  <span>
                    Atomic Contention: {formatFixed(Number(memioAtomic.contention_us ?? 0), 2)} us
                  </span>
                </>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
