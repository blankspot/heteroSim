import React, { useMemo, useState } from 'react';
import { GitBranch, Search } from 'lucide-react';
import type { CatalogResponse } from '../types';
import { KernelCfgModal } from './KernelCfgPanel';
import { ImageCatalogManager } from './ImageCatalogManager';

interface CatalogViewProps {
  catalog: CatalogResponse;
  activeImageCatalogId?: string;
  onSelectProfileForSim: (profileId: string) => void;
  onSelectImageCatalogForSim: (catalogId: string) => void;
}

export const CatalogView: React.FC<CatalogViewProps> = ({
  catalog,
  activeImageCatalogId,
  onSelectProfileForSim,
  onSelectImageCatalogForSim,
}) => {
  const [selectedProfileId, setSelectedProfileId] = useState(
    catalog.profiles[0]?.profile_id ?? ''
  );
  const [kernelQuery, setKernelQuery] = useState('');
  const [archFilter, setArchFilter] = useState<'all' | 'gfx942' | 'gfx950' | 'shared'>('all');
  const [cfgCoFile, setCfgCoFile] = useState<string | null>(null);

  const selectedProfile = useMemo(
    () => catalog.profiles.find((p) => p.profile_id === selectedProfileId) ?? catalog.profiles[0],
    [catalog.profiles, selectedProfileId]
  );

  const filteredKernels = useMemo(() => {
    const q = kernelQuery.trim().toLowerCase();
    return catalog.kernels.sample_files.filter((name) => {
      const lower = name.toLowerCase();
      if (archFilter === 'shared') {
        if (lower.includes('gfx942') || lower.includes('gfx950')) return false;
      } else if (archFilter !== 'all' && !lower.includes(archFilter)) {
        return false;
      }
      if (q && !lower.includes(q)) return false;
      return true;
    });
  }, [catalog.kernels.sample_files, kernelQuery, archFilter]);

  return (
    <div className="space-y-6">
      {/* Offline Docker Image Catalog & KernelStore Manager */}
      <ImageCatalogManager
        activeCatalogId={activeImageCatalogId}
        onUseCatalogInSim={onSelectImageCatalogForSim}
      />

      {/* Profiles Explorer */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-lg overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Framework Profiles</h2>
            <span className="text-xs font-mono text-slate-500">{catalog.profiles.length} recipes</span>
          </div>
          <div className="divide-y divide-slate-100">
            {catalog.profiles.map((p) => {
              const active = selectedProfile?.profile_id === p.profile_id;
              return (
                <button
                  key={p.profile_id}
                  type="button"
                  onClick={() => setSelectedProfileId(p.profile_id)}
                  className={`w-full text-left px-4 py-3 transition-colors ${
                    active ? 'bg-rose-50/70' : 'hover:bg-slate-50'
                  }`}
                >
                  <div className="text-xs font-semibold text-slate-900 truncate">
                    {p.display_name}
                  </div>
                  <div className="text-xs text-slate-500 mt-1 font-mono truncate">
                    {p.framework} · {p.profile_id}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-lg p-5 space-y-4">
          {selectedProfile ? (
            <>
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <h3 className="text-base font-semibold text-slate-900">
                    {selectedProfile.display_name}
                  </h3>
                  <p className="text-xs text-slate-500 mt-1 font-mono">
                    {selectedProfile.profile_id} · {selectedProfile.framework}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => onSelectProfileForSim(selectedProfile.profile_id)}
                  className="px-3.5 py-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  Load in Simulator
                </button>
              </div>

              {selectedProfile.provenance && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-2.5 text-xs pt-3 border-t border-slate-100">
                  <div>
                    <span className="text-slate-500 block">Hardware</span>
                    <span className="text-slate-900 font-medium">
                      {selectedProfile.provenance.hardware ?? '—'}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Model</span>
                    <span className="text-slate-900 font-medium">
                      {selectedProfile.provenance.model ?? '—'}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Docker Image</span>
                    <span className="font-mono text-slate-800 break-all">
                      {selectedProfile.provenance.docker_image ?? '—'}
                    </span>
                  </div>
                  <div>
                    <span className="text-slate-500 block">Workload</span>
                    <span className="text-slate-900">
                      {selectedProfile.provenance.workload ?? '—'}
                    </span>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-x-6 gap-y-3 pt-3 border-t border-slate-100 text-xs">
                <div className="min-w-0">
                  <span className="text-slate-500 block">Scheduler</span>
                  <span className="font-mono text-slate-900 break-words">
                    {selectedProfile.scheduler_policy ?? '—'}
                  </span>
                </div>
                <div className="min-w-0">
                  <span className="text-slate-500 block">HIP Graph</span>
                  <span className="font-mono text-slate-900 break-words">
                    {selectedProfile.hip_graph_mode ?? '—'}
                  </span>
                </div>
                <div className="min-w-0">
                  <span className="text-slate-500 block">Chunked Prefill</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {selectedProfile.chunked_prefill_size ?? '—'}
                  </span>
                </div>
                <div className="min-w-0">
                  <span className="text-slate-500 block">GPU Mem Util</span>
                  <span className="font-mono tabular-nums text-slate-900">
                    {selectedProfile.gpu_mem_utilization ?? '—'}
                  </span>
                </div>
              </div>

              {selectedProfile.provenance?.launch_command && (
                <div className="pt-3 border-t border-slate-100 space-y-1.5">
                  <span className="text-xs font-medium text-slate-700">Reference Launch Command</span>
                  <pre className="p-3 text-xs font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-md overflow-x-auto whitespace-pre-wrap break-all">
                    {selectedProfile.provenance.launch_command}
                  </pre>
                </div>
              )}
            </>
          ) : (
            <p className="text-sm text-slate-500">Select a profile to inspect its parameters.</p>
          )}
        </div>
      </div>

      {/* Real AMDGPU .co Kernel Assets Table */}
      <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Bundled AMDGPU AITER Code Objects (<code className="font-mono text-xs">.co</code>)
            </h3>
            <p className="text-xs text-slate-500 mt-0.5 font-mono">
              {catalog.kernels.total_co_files} total · {catalog.kernels.gfx942_count} gfx942 ·{' '}
              {catalog.kernels.gfx950_count} gfx950 · {catalog.kernels.other_count} shared · heterosim_cpu{' '}
              {catalog.has_heterosim_cpu ? 'compiled' : 'not built'}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2" />
              <input
                type="search"
                aria-label="Filter kernel code objects"
                value={kernelQuery}
                onChange={(e) => setKernelQuery(e.target.value)}
                placeholder="Search .co kernels..."
                className="h-8 pl-8 pr-3 text-xs bg-white border border-slate-300 rounded-md text-slate-900 w-52 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
              />
            </div>

            <div className="flex items-center bg-slate-100 p-0.5 rounded-md">
              {(['all', 'gfx942', 'gfx950', 'shared'] as const).map((arch) => (
                <button
                  key={arch}
                  type="button"
                  onClick={() => setArchFilter(arch)}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    archFilter === arch
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {arch}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="max-h-72 overflow-y-auto divide-y divide-slate-100">
          {filteredKernels.map((file) => (
            <div
              key={file}
              className="px-5 py-2 flex items-center justify-between gap-3 text-xs hover:bg-slate-50/70"
            >
              <span className="font-mono text-slate-800 break-all">{file}</span>
              <div className="flex items-center gap-3 shrink-0">
                <span className="font-mono text-slate-500">
                  {file.includes('gfx950')
                    ? 'CDNA4 (gfx950)'
                    : file.includes('gfx942')
                      ? 'CDNA3 (gfx942)'
                      : 'Shared'}
                </span>
                <button
                  type="button"
                  aria-label={`Inspect CFG for ${file}`}
                  onClick={() => setCfgCoFile(file)}
                  className="h-6 px-2 text-[11px] font-medium text-rose-700 bg-rose-50 hover:bg-rose-100 border border-rose-200 rounded inline-flex items-center gap-1 transition-colors"
                >
                  <GitBranch className="w-3 h-3" />
                  CFG
                </button>
              </div>
            </div>
          ))}
          {filteredKernels.length === 0 && (
            <div className="py-8 text-center text-xs text-slate-500">
              No kernel code objects match &ldquo;{kernelQuery}&rdquo;.
            </div>
          )}
        </div>
      </div>

      {cfgCoFile && (
        <KernelCfgModal
          open={Boolean(cfgCoFile)}
          onClose={() => setCfgCoFile(null)}
          coFile={cfgCoFile}
          availableCoFiles={catalog.kernels.sample_files}
          arch={cfgCoFile.includes('gfx950') ? 'mi355x' : 'mi300x'}
        />
      )}
    </div>
  );
};
