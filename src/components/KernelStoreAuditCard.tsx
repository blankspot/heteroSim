import React, { useMemo, useState } from 'react';
import { Check, Copy, Database, Download } from 'lucide-react';
import type { KernelStoreAudit } from '../types';
import { sortRows, toggleSort, type SortState } from '../utils/tableSort';
import { SortableTh } from './SortableTh';

const DEFAULT_ROCM_IMAGE = 'lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915';

interface KernelStoreAuditCardProps {
  audit: KernelStoreAudit;
  modelName?: string;
}

export const KernelStoreAuditCard: React.FC<KernelStoreAuditCardProps> = ({
  audit,
  modelName = 'deepseek-r1-671b',
}) => {
  const [sort, setSort] = useState<SortState | null>({ key: 'match_tier', dir: 'asc' });
  const [copiedCmd, setCopiedCmd] = useState(false);

  const effectiveImageRef = useMemo(() => {
    if (
      audit.image_ref &&
      audit.image_ref !== 'builtin-50-aiter-co' &&
      !audit.image_ref.startsWith('rootfs://')
    ) {
      return audit.image_ref;
    }
    return DEFAULT_ROCM_IMAGE;
  }, [audit.image_ref]);

  const tier2CliCommand = useMemo(() => {
    const cleanModel = (modelName || 'deepseek-r1-671b').replace(/[^a-zA-Z0-9._-]/g, '_');
    return `python3 hsim_image_ingest.py model-bind --image ${effectiveImageRef} --model ${cleanModel} --arch ${audit.arch || 'gfx942'} --missing-json missing_kernels.json --out model_bind_${cleanModel}.tar.gz`;
  }, [effectiveImageRef, modelName, audit.arch]);

  const sortedMissing = useMemo(() => {
    return sortRows(audit.missing_requests ?? [], sort, {
      op_name: (r) => r.op_name,
      role: (r) => r.role,
      precision: (r) => r.precision,
      match_tier: (r) =>
        r.match_tier === 'missing_co' ? 0 : r.match_tier === 'index_only' ? 1 : 2,
      current_fallback: (r) => r.current_fallback,
      suggested_source: (r) => r.suggested_source,
    });
  }, [audit.missing_requests, sort]);

  const handleDownloadMissingJson = () => {
    const payload = {
      schema: 'hsim.missing_kernels.v1',
      generated_at: new Date().toISOString(),
      model: modelName,
      arch: audit.arch,
      catalog_id: audit.catalog_id,
      image_ref: effectiveImageRef,
      counts: audit.counts,
      missing_requests: audit.missing_requests ?? [],
    };
    const blob = new Blob([JSON.stringify(payload, null, 2) + '\n'], {
      type: 'application/json;charset=utf-8',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'missing_kernels.json';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  };

  const handleCopyTier2 = () => {
    navigator.clipboard?.writeText(tier2CliCommand).catch(() => {});
    setCopiedCmd(true);
    window.setTimeout(() => setCopiedCmd(false), 1600);
  };

  return (
    <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-xs font-semibold text-slate-900 flex items-center gap-1.5">
            <Database className="w-3.5 h-3.5 text-rose-700" />
            KernelStore Coverage &amp; Tier-2 Backfill Audit (Non-Blocking)
          </h3>
          <p className="text-[11px] font-mono text-slate-500 mt-0.5">
            Catalog: <strong className="text-slate-800">{audit.catalog_id}</strong> ({audit.arch}) ·{' '}
            {audit.store_binary_entries} local .co / {audit.store_total_entries} indexed ·{' '}
            {audit.unique_dag_ops} unique L3 DAG ops · Real Binary Coverage{' '}
            <strong className="text-slate-900">{audit.real_binary_coverage_pct}%</strong>
          </p>
        </div>

        {(audit.missing_requests?.length ?? 0) > 0 && (
          <button
            type="button"
            onClick={handleDownloadMissingJson}
            className="h-7 px-2.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 rounded transition-colors whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" />
            Download missing_kernels.json ({audit.missing_requests.length})
          </button>
        )}
      </div>

      {/* 4-tier Coverage KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5 font-mono tabular-nums">
        <div className="p-2.5 bg-emerald-50/60 border border-emerald-200 rounded">
          <div className="text-[10px] font-sans text-emerald-800">Exact .co Match</div>
          <div className="text-base font-bold text-emerald-900 mt-0.5">
            {audit.counts.exact_co}
          </div>
          <div className="text-[10px] text-emerald-700">{audit.exact_coverage_pct}% of DAG ops</div>
        </div>
        <div className="p-2.5 bg-slate-50 border border-slate-200 rounded">
          <div className="text-[10px] font-sans text-slate-600">Approx Tile .co</div>
          <div className="text-base font-bold text-slate-900 mt-0.5">
            {audit.counts.approx_tile_co}
          </div>
          <div className="text-[10px] text-slate-500">shape-extrapolated .co</div>
        </div>
        <div className="p-2.5 bg-amber-50/70 border border-amber-200 rounded">
          <div className="text-[10px] font-sans text-amber-800">Index-Only (No .co)</div>
          <div className="text-base font-bold text-amber-900 mt-0.5">
            {audit.counts.index_only}
          </div>
          <div className="text-[10px] text-amber-700">found in image, not packed</div>
        </div>
        <div className="p-2.5 bg-rose-50/70 border border-rose-200 rounded">
          <div className="text-[10px] font-sans text-rose-800">Missing .co (Synthetic)</div>
          <div className="text-base font-bold text-rose-900 mt-0.5">
            {audit.counts.missing_co}
          </div>
          <div className="text-[10px] text-rose-700">analytic / synthetic fallback</div>
        </div>
      </div>

      {/* Missing / Backfill Candidates Table */}
      {sortedMissing.length > 0 && (
        <>
          <div className="overflow-x-auto border border-slate-200 rounded max-h-56 overflow-y-auto">
            <table className="w-full text-left border-collapse text-[11px]">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 sticky top-0">
                <tr>
                  <SortableTh label="DAG Op" sortKey="op_name" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2.5" />
                  <SortableTh label="Role" sortKey="role" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                  <SortableTh label="Prec" sortKey="precision" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                  <SortableTh label="Tier" sortKey="match_tier" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2" />
                  <th className="py-1.5 px-2 font-medium">Shape</th>
                  <SortableTh label="Backfill" sortKey="suggested_source" sort={sort} onSort={(k, d) => setSort((p) => toggleSort(p, k, d))} defaultDir="asc" className="py-1.5 px-2.5" />
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono text-[11px] tabular-nums">
                {sortedMissing.map((req, i) => (
                  <tr key={`${req.op_name}-${i}`} className="hover:bg-slate-50/70">
                    <td className="py-1.5 px-2.5 text-slate-900 font-medium max-w-[170px] truncate" title={req.op_name}>
                      {req.op_name}
                    </td>
                    <td className="py-1.5 px-2 text-slate-700 whitespace-nowrap">{req.role}</td>
                    <td className="py-1.5 px-2 text-slate-600">{req.precision}</td>
                    <td className="py-1.5 px-2 font-sans whitespace-nowrap">
                      <span
                        className={`px-1.5 py-0.5 text-[10px] font-medium rounded border ${
                          req.match_tier === 'missing_co'
                            ? 'bg-rose-50 text-rose-800 border-rose-200'
                            : req.match_tier === 'index_only'
                              ? 'bg-amber-50 text-amber-800 border-amber-200'
                              : 'bg-slate-100 text-slate-700 border-slate-200'
                        }`}
                      >
                        {req.match_tier}
                      </span>
                    </td>
                    <td className="py-1.5 px-2 text-slate-600 whitespace-nowrap">
                      M={req.sample_shape.M}
                      {req.sample_shape.N > 0 ? `×${req.sample_shape.N}` : ''}
                      {req.sample_shape.K > 0 ? `×${req.sample_shape.K}` : ''}
                    </td>
                    <td className="py-1.5 px-2.5 text-slate-700 whitespace-nowrap">{req.suggested_source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="space-y-1.5">
            <div className="text-[11px] font-medium text-slate-700">
              Tier-2 Backfill Command (Run locally on Docker host, then upload &amp; merge in Profiles &amp; Kernels):
            </div>
            <div className="relative bg-slate-900 text-slate-100 rounded-md p-2.5 pr-20 font-mono text-[11px] overflow-x-auto">
              <code>{tier2CliCommand}</code>
              <button
                type="button"
                onClick={handleCopyTier2}
                className="absolute top-1.5 right-2 h-6 px-2 inline-flex items-center gap-1 text-[10px] font-sans font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded border border-slate-700"
              >
                {copiedCmd ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                {copiedCmd ? 'Copied' : 'Copy'}
              </button>
            </div>
          </div>
        </>
      )}
    </section>
  );
};
