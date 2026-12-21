import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  ArrowDownRight,
  ArrowUpLeft,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Cpu,
  FileCode2,
  GitBranch,
  Layers,
  Loader2,
  Maximize2,
  Network,
  Play,
  RefreshCw,
  Search,
  Terminal,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  ArtifactEntry,
  CfgEdgeKind,
  CfgFilterMode,
  KernelCfgBlock,
  KernelCfgEdge,
  KernelCfgResponse,
  LayerMode,
} from '../types';
import { computeCfgLayout, filterCfgGraph } from '../utils/cfgLayout';

export interface KernelCfgPanelProps {
  availableCoFiles: string[];
  initialCoFile?: string;
  catalogId?: string;
  kernelFilter?: string;
  initialArch?: string;
  initialAutoRunL1?: boolean;
  onInspectArtifact?: (artifact: ArtifactEntry) => void;
  compact?: boolean;
}

const ARCH_OPTIONS = [
  { id: 'mi300x', label: 'MI300X (gfx942)' },
  { id: 'mi325x', label: 'MI325X (gfx942)' },
  { id: 'mi350x', label: 'MI350X (gfx950)' },
  { id: 'mi355x', label: 'MI355X (gfx950)' },
];

const MIX_COLORS: Record<string, string> = {
  MFMA: '#be123c', // rose-700
  VMEM: '#334155', // slate-700
  LDS: '#0284c7',  // sky-600
  ALU: '#059669',  // emerald-600
  SYNC: '#d97706', // amber-600
  SALU: '#64748b', // slate-500
  CTRL: '#9333ea', // purple-600
  OTHER: '#cbd5e1', // slate-300
};

const OP_TEXT_CLASS: Record<string, string> = {
  MFMA: 'text-rose-700 font-semibold',
  VMEM: 'text-slate-900 font-semibold',
  LDS: 'text-sky-700 font-semibold',
  ALU: 'text-emerald-700',
  SYNC: 'text-amber-700 font-medium',
  SALU: 'text-slate-600',
  CTRL: 'text-purple-700 font-semibold',
  OTHER: 'text-slate-400',
};

function edgeStrokeStyle(kind: CfgEdgeKind, highlighted: boolean): {
  stroke: string;
  strokeWidth: number;
  dash?: string;
  markerId: string;
  textColor: string;
} {
  if (kind === 'loop_back') {
    return {
      stroke: '#be123c',
      strokeWidth: highlighted ? 2.6 : 1.9,
      markerId: 'cfg-arrow-rose',
      textColor: '#9f1239',
    };
  }
  if (kind === 'branch_taken') {
    return {
      stroke: '#d97706',
      strokeWidth: highlighted ? 2.3 : 1.5,
      dash: '5 3',
      markerId: 'cfg-arrow-amber',
      textColor: '#b45309',
    };
  }
  if (kind === 'exit_guard') {
    return {
      stroke: highlighted ? '#64748b' : '#94a3b8',
      strokeWidth: highlighted ? 1.8 : 1.2,
      dash: '3 4',
      markerId: 'cfg-arrow-muted',
      textColor: '#64748b',
    };
  }
  return {
    stroke: highlighted ? '#0f172a' : '#475569',
    strokeWidth: highlighted ? 2.2 : 1.4,
    markerId: highlighted ? 'cfg-arrow-dark' : 'cfg-arrow-slate',
    textColor: '#334155',
  };
}

function defaultArchForCo(coFile: string, fallbackArch = 'mi300x'): string {
  if (coFile.includes('gfx950')) return 'mi355x';
  if (coFile.includes('gfx942')) return 'mi300x';
  return fallbackArch || 'mi300x';
}

function pickInitialCo(available: string[], preferred?: string): string {
  if (preferred) return preferred;
  const preferredDefaults = [
    'fmoe_stage1_fp8_128x128_pf3.co',
    'fp8gemm_bf16_blockscale_BpreShuffle_128x128.co',
    'gfx942_fmha_v4_fwd_fwd_hd128_i8fp8.co',
  ];
  for (const name of preferredDefaults) {
    if (available.includes(name)) return name;
  }
  return available[0] ?? '';
}

export const KernelCfgPanel: React.FC<KernelCfgPanelProps> = ({
  availableCoFiles,
  initialCoFile,
  catalogId,
  kernelFilter,
  initialArch = 'mi300x',
  initialAutoRunL1 = false,
  onInspectArtifact,
  compact = false,
}) => {
  const effectiveCoFiles = useMemo(() => {
    if (initialCoFile && !availableCoFiles.includes(initialCoFile)) {
      return [initialCoFile, ...availableCoFiles];
    }
    return availableCoFiles;
  }, [availableCoFiles, initialCoFile]);

  const initialSelectedCo = useMemo(
    () => pickInitialCo(effectiveCoFiles, initialCoFile),
    [effectiveCoFiles, initialCoFile],
  );

  const [coFile, setCoFile] = useState<string>(initialSelectedCo);
  const [selectedKernelFilter, setSelectedKernelFilter] = useState<string>(kernelFilter ?? '');
  const [coSearch, setCoSearch] = useState<string>('');
  const [loopIters, setLoopIters] = useState<number>(8);
  const [branchProb, setBranchProb] = useState<number>(0.25);
  const [primaryLoopOnly, setPrimaryLoopOnly] = useState<boolean>(false);
  const [arch, setArch] = useState<string>(defaultArchForCo(initialSelectedCo, initialArch));
  const [fidelity, setFidelity] = useState<LayerMode>('cycle');
  const [ctas, setCtas] = useState<number>(4);

  const [filterMode, setFilterMode] = useState<CfgFilterMode>('all');
  const [zoom, setZoom] = useState<number>(0.92);
  const [selectedBlockId, setSelectedBlockId] = useState<string>('');
  const [inspectorTab, setInspectorTab] = useState<'block' | 'htr'>('block');

  const [loading, setLoading] = useState<boolean>(false);
  const [loadingStage, setLoadingStage] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<KernelCfgResponse | null>(null);
  const [copiedCli, setCopiedCli] = useState<boolean>(false);
  const [copiedHtr, setCopiedHtr] = useState<boolean>(false);
  const [commIrOpen, setCommIrOpen] = useState<boolean>(false);

  const canvasViewportRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const didAutoLoadRef = useRef<string>('');

  // Sync if parent explicitly passes a new initialCoFile or kernelFilter (e.g. modal opened for a different operator)
  useEffect(() => {
    if (initialCoFile && initialCoFile !== coFile) {
      setCoFile(initialCoFile);
      setArch(defaultArchForCo(initialCoFile, initialArch));
    }
  }, [initialCoFile, initialArch]);

  useEffect(() => {
    setSelectedKernelFilter(kernelFilter ?? '');
  }, [kernelFilter, initialCoFile]);

  const filteredCoFiles = useMemo(() => {
    const q = coSearch.trim().toLowerCase();
    if (!q) return effectiveCoFiles;
    const matches = effectiveCoFiles.filter((f) => f.toLowerCase().includes(q));
    if (coFile && !matches.includes(coFile) && effectiveCoFiles.includes(coFile)) {
      return [coFile, ...matches];
    }
    return matches;
  }, [effectiveCoFiles, coSearch, coFile]);

  const groupedCoFiles = useMemo(() => {
    const gfx942: string[] = [];
    const gfx950: string[] = [];
    const shared: string[] = [];
    for (const f of filteredCoFiles) {
      if (f.includes('gfx950')) gfx950.push(f);
      else if (f.includes('gfx942')) gfx942.push(f);
      else shared.push(f);
    }
    return { gfx942, gfx950, shared };
  }, [filteredCoFiles]);

  const fetchCfg = useCallback(
    async (opts?: {
      targetCo?: string;
      targetKernelFilter?: string;
      runL1Sim?: boolean;
      targetArch?: string;
      targetFidelity?: LayerMode;
      targetCtas?: number;
    }) => {
      const targetCo = opts?.targetCo ?? coFile;
      if (!targetCo) return;
      const targetKernelFilter =
        opts?.targetKernelFilter !== undefined ? opts.targetKernelFilter : selectedKernelFilter;
      const runL1Sim = opts?.runL1Sim ?? false;
      const targetArch = opts?.targetArch ?? arch;
      const targetFidelity = opts?.targetFidelity ?? fidelity;
      const targetCtas = opts?.targetCtas ?? ctas;

      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      setLoading(true);
      setError(null);
      setLoadingStage(
        runL1Sim
          ? `Decoding ${targetCo} & running L1 ${targetFidelity} simulation on ${targetArch}...`
          : `Decoding ELF ${targetCo} into Basic-Block CFG...`,
      );

      try {
        const res = await fetch('/api/layers/cfg', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          signal: ctrl.signal,
          body: JSON.stringify({
            co_file: targetCo,
            catalog_id: catalogId,
            kernel_filter: targetKernelFilter || undefined,
            loop_iters: loopIters,
            branch_prob: branchProb,
            primary_loop_only: primaryLoopOnly,
            run_l1_sim: runL1Sim,
            arch: targetArch,
            fidelity: targetFidelity,
            ctas: targetCtas,
            waves_per_cta: 4,
          }),
        });
        const payload = await res.json();
        if (!res.ok) {
          throw new Error(payload?.error || `CFG request failed (${res.status})`);
        }
        const data = payload as KernelCfgResponse;
        setResponse(data);
        // Auto-select the first primary-loop header or entry block
        const firstHot =
          data.cfg.blocks.find((b) => b.in_primary_loop && b.is_loop_header) ??
          data.cfg.blocks.find((b) => b.in_primary_loop) ??
          data.cfg.blocks[0];
        setSelectedBlockId(firstHot?.id ?? '');
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to extract CFG');
      } finally {
        setLoading(false);
        setLoadingStage('');
      }
    },
    [coFile, catalogId, selectedKernelFilter, loopIters, branchProb, primaryLoopOnly, arch, fidelity, ctas],
  );

  // Auto-load initial kernel CFG once per distinct (coFile, catalogId, kernelFilter)
  useEffect(() => {
    if (!coFile) return;
    const key = `${catalogId ?? 'builtin'}:${coFile}:${kernelFilter ?? ''}:${initialAutoRunL1 ? 'l1' : 'l2'}`;
    if (didAutoLoadRef.current === key) return;
    didAutoLoadRef.current = key;
    void fetchCfg({
      targetCo: coFile,
      targetKernelFilter: kernelFilter ?? '',
      runL1Sim: initialAutoRunL1,
    });
  }, [coFile, catalogId, kernelFilter, initialAutoRunL1, fetchCfg]);

  useEffect(() => {
    return () => {
      didAutoLoadRef.current = '';
      abortRef.current?.abort();
    };
  }, []);

  const cfg = response?.cfg ?? null;

  const filteredGraph = useMemo(() => {
    if (!cfg) return { blocks: [] as KernelCfgBlock[], edges: [] as KernelCfgEdge[] };
    return filterCfgGraph(cfg.blocks, cfg.edges, filterMode);
  }, [cfg, filterMode]);

  const layout = useMemo(
    () => computeCfgLayout(filteredGraph.blocks, filteredGraph.edges),
    [filteredGraph],
  );

  const selectedBlock = useMemo(() => {
    if (!cfg) return null;
    return cfg.blocks.find((b) => b.id === selectedBlockId) ?? cfg.blocks[0] ?? null;
  }, [cfg, selectedBlockId]);

  const incomingEdges = useMemo(() => {
    if (!cfg || !selectedBlock) return [];
    return cfg.edges.filter((e) => e.dst === selectedBlock.id);
  }, [cfg, selectedBlock]);

  const outgoingEdges = useMemo(() => {
    if (!cfg || !selectedBlock) return [];
    return cfg.edges.filter((e) => e.src === selectedBlock.id);
  }, [cfg, selectedBlock]);

  const blockById = useMemo(() => {
    const map = new Map<string, KernelCfgBlock>();
    if (cfg) {
      for (const b of cfg.blocks) map.set(b.id, b);
    }
    return map;
  }, [cfg]);

  const handleFitView = () => {
    const el = canvasViewportRef.current;
    if (!el || layout.width <= 0) {
      setZoom(0.9);
      return;
    }
    const availW = Math.max(320, el.clientWidth - 24);
    const scale = Math.max(0.45, Math.min(1.15, availW / layout.width));
    setZoom(Number(scale.toFixed(2)));
  };

  const handleCoChange = (nextCo: string) => {
    setCoFile(nextCo);
    setSelectedKernelFilter('');
    const nextArch = defaultArchForCo(nextCo, arch);
    setArch(nextArch);
    void fetchCfg({ targetCo: nextCo, targetKernelFilter: '', targetArch: nextArch, runL1Sim: false });
  };

  const handleKernelSymbolChange = (nextSymbol: string) => {
    setSelectedKernelFilter(nextSymbol);
    void fetchCfg({ targetKernelFilter: nextSymbol, runL1Sim: false });
  };

  const handleFidelityChange = (nextFid: LayerMode) => {
    setFidelity(nextFid);
    setCtas(nextFid === 'cycle' ? 4 : 16);
  };

  const handleCopyCli = () => {
    if (!response?.cli_command) return;
    void navigator.clipboard?.writeText(response.cli_command).then(() => {
      setCopiedCli(true);
      window.setTimeout(() => setCopiedCli(false), 1500);
    });
  };

  const handleCopyHtr = () => {
    if (!cfg?.htr_preview.lines.length) return;
    void navigator.clipboard?.writeText(cfg.htr_preview.lines.join('\n')).then(() => {
      setCopiedHtr(true);
      window.setTimeout(() => setCopiedHtr(false), 1500);
    });
  };

  const topStalls = useMemo(() => {
    if (!cfg?.l1_overlay?.stalls) return [];
    return Object.entries(cfg.l1_overlay.stalls)
      .filter(([, pct]) => pct > 0.1)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 6);
  }, [cfg]);

  return (
    <div className="space-y-4">
      {/* Control Strip */}
      <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-end gap-3">
          <div className="flex-1 min-w-[260px] space-y-1">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="cfg-co-select"
                className="text-xs font-semibold uppercase tracking-wider text-slate-500"
              >
                AMDGPU Kernel Code Object (.co)
              </label>
              {availableCoFiles.length > 8 && (
                <div className="relative">
                  <Search className="w-3 h-3 text-slate-400 absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    type="search"
                    aria-label="Filter CFG .co kernels"
                    value={coSearch}
                    onChange={(e) => setCoSearch(e.target.value)}
                    placeholder="Filter 50 .co..."
                    className="h-6 pl-6 pr-2 text-[11px] bg-slate-50 border border-slate-200 rounded text-slate-800 w-36 focus:outline-none focus:border-rose-700"
                  />
                </div>
              )}
            </div>
            <select
              id="cfg-co-select"
              value={coFile}
              onChange={(e) => handleCoChange(e.target.value)}
              className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
            >
              {groupedCoFiles.shared.length > 0 && (
                <optgroup label={`Shared / AITER (${groupedCoFiles.shared.length})`}>
                  {groupedCoFiles.shared.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </optgroup>
              )}
              {groupedCoFiles.gfx942.length > 0 && (
                <optgroup label={`CDNA3 gfx942 (${groupedCoFiles.gfx942.length})`}>
                  {groupedCoFiles.gfx942.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </optgroup>
              )}
              {groupedCoFiles.gfx950.length > 0 && (
                <optgroup label={`CDNA4 gfx950 (${groupedCoFiles.gfx950.length})`}>
                  {groupedCoFiles.gfx950.map((f) => (
                    <option key={f} value={f}>
                      {f}
                    </option>
                  ))}
                </optgroup>
              )}
            </select>
          </div>

          <div className="w-24 space-y-1">
            <label
              htmlFor="cfg-loop-iters"
              className="text-xs font-semibold uppercase tracking-wider text-slate-500 block"
            >
              Loop Iters
            </label>
            <input
              id="cfg-loop-iters"
              type="number"
              min={1}
              max={64}
              value={loopIters}
              onChange={(e) => setLoopIters(Math.max(1, Math.min(64, Number(e.target.value) || 1)))}
              className="w-full h-9 px-2.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            />
          </div>

          <div className="w-24 space-y-1">
            <label
              htmlFor="cfg-branch-prob"
              className="text-xs font-semibold uppercase tracking-wider text-slate-500 block"
            >
              Branch Prob
            </label>
            <input
              id="cfg-branch-prob"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={branchProb}
              onChange={(e) => setBranchProb(Math.max(0, Math.min(1, Number(e.target.value) || 0)))}
              className="w-full h-9 px-2.5 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            />
          </div>

          <div className="w-36 space-y-1">
            <label
              htmlFor="cfg-l1-arch"
              className="text-xs font-semibold uppercase tracking-wider text-slate-500 block"
            >
              L1 Target Arch
            </label>
            <select
              id="cfg-l1-arch"
              value={arch}
              onChange={(e) => setArch(e.target.value)}
              className="w-full h-9 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900"
            >
              {ARCH_OPTIONS.map((a) => (
                <option key={a.id} value={a.id}>
                  {a.label}
                </option>
              ))}
            </select>
          </div>

          <div className="space-y-1">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-500 block">
              L1 Fidelity
            </span>
            <div className="inline-flex h-9 rounded-md border border-slate-300 bg-slate-50 p-0.5 text-xs">
              <button
                type="button"
                onClick={() => handleFidelityChange('cycle')}
                className={`px-2.5 rounded font-mono transition-colors ${
                  fidelity === 'cycle'
                    ? 'bg-rose-700 text-white font-semibold'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                cycle
              </button>
              <button
                type="button"
                onClick={() => handleFidelityChange('fast')}
                className={`px-2.5 rounded font-mono transition-colors ${
                  fidelity === 'fast'
                    ? 'bg-slate-900 text-white font-semibold'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                fast
              </button>
            </div>
          </div>

          <div className="w-20 space-y-1">
            <label
              htmlFor="cfg-ctas"
              className="text-xs font-semibold uppercase tracking-wider text-slate-500 block"
            >
              CTAs
            </label>
            <input
              id="cfg-ctas"
              type="number"
              min={1}
              max={64}
              value={ctas}
              onChange={(e) => setCtas(Math.max(1, Math.min(64, Number(e.target.value) || 1)))}
              className="w-full h-9 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md text-slate-900"
            />
          </div>
        </div>

        {cfg?.metadata?.available_kernels && cfg.metadata.available_kernels.length > 1 && (
          <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100">
            <label
              htmlFor="cfg-kernel-symbol-select"
              className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 whitespace-nowrap"
            >
              Kernel Symbol ({cfg.metadata.available_kernels.length} in .co)
            </label>
            <select
              id="cfg-kernel-symbol-select"
              value={selectedKernelFilter || cfg.metadata.kernel_name || ''}
              onChange={(e) => handleKernelSymbolChange(e.target.value)}
              className="flex-1 min-w-[240px] h-8 px-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-rose-700"
            >
              <option value="">Auto (largest kernel in .co)</option>
              {cfg.metadata.available_kernels.map((sym) => (
                <option key={sym} value={sym}>
                  {sym}
                </option>
              ))}
            </select>
          </div>
        )}

        <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-slate-100">
          <label className="inline-flex items-center gap-2 text-xs text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={primaryLoopOnly}
              onChange={(e) => setPrimaryLoopOnly(e.target.checked)}
              className="rounded border-slate-300 text-rose-700 focus:ring-rose-600"
            />
            <span>Expand primary compute loop only (keep auxiliary loops at trip=1)</span>
          </label>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={loading || !coFile}
              onClick={() => void fetchCfg({ runL1Sim: false })}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 disabled:opacity-50 rounded-md transition-colors"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
              Extract L2 CFG
            </button>
            <button
              type="button"
              disabled={loading || !coFile}
              onClick={() => void fetchCfg({ runL1Sim: true })}
              className="h-8 px-3.5 inline-flex items-center gap-1.5 text-xs font-semibold text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-50 rounded-md transition-colors"
            >
              {loading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Run L1 {fidelity === 'cycle' ? 'Cycle' : 'Fast'} Overlay
            </button>
          </div>
        </div>
      </div>

      {/* Loading / Error Banners */}
      {loading && (
        <div className="bg-slate-50 border border-slate-200 rounded-lg px-4 py-3 flex items-center gap-2.5 text-xs text-slate-700">
          <Loader2 className="w-4 h-4 animate-spin text-rose-700 shrink-0" />
          <span className="font-mono">{loadingStage || 'Processing CFG...'}</span>
        </div>
      )}

      {error && (
        <div className="bg-rose-50 border border-rose-200 rounded-lg px-4 py-3 flex items-start gap-2.5 text-xs text-rose-800">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">CFG extraction failed</div>
            <div className="font-mono mt-0.5">{error}</div>
          </div>
        </div>
      )}

      {cfg && (
        <>
          {/* 4-Card KPI Strip */}
          <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <GitBranch className="w-3.5 h-3.5 text-rose-700" />
                L2 CFG Topology
              </div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-xl font-bold text-slate-900">{cfg.metadata.cfg_blocks}</span>
                <span className="text-xs text-slate-500">BBs · {cfg.metadata.cfg_edges} edges · {cfg.metadata.cfg_loops} loops</span>
              </div>
              <div className="mt-1 text-[11px] font-mono text-slate-500 truncate">
                Primary loop: {cfg.metadata.primary_loop_blocks} BBs{' '}
                {cfg.metadata.primary_loop_pc ? `(${cfg.metadata.primary_loop_pc})` : '(linear)'}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <Layers className="w-3.5 h-3.5 text-slate-600" />
                Static ISA Mix
              </div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-xl font-bold text-slate-900">
                  {cfg.metadata.total_insts.toLocaleString()}
                </span>
                <span className="text-xs text-slate-500">insts</span>
              </div>
              <div className="mt-1 text-[11px] font-mono text-slate-600 tabular-nums">
                MFMA {cfg.metadata.summary.MFMA ?? 0} · VMEM{' '}
                {(cfg.metadata.summary.LD ?? 0) +
                  (cfg.metadata.summary.ST ?? 0) +
                  (cfg.metadata.summary.ASYNC ?? 0) +
                  (cfg.metadata.summary.ATOMIC ?? 0)}{' '}
                · LDS {cfg.metadata.summary.LDS ?? 0}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <Cpu className="w-3.5 h-3.5 text-slate-600" />
                ELF Regs &amp; LDS
              </div>
              <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                <span className="text-xl font-bold text-slate-900">{cfg.metadata.vgprs}</span>
                <span className="text-xs text-slate-500">
                  VGPR · {cfg.metadata.agprs} AGPR · {cfg.metadata.sgprs} SGPR
                </span>
              </div>
              <div className="mt-1 text-[11px] font-mono text-slate-500 tabular-nums">
                LDS {(cfg.metadata.lds_bytes / 1024).toFixed(1)} KB · RAW deps{' '}
                {cfg.metadata.raw_edges.toLocaleString()}
              </div>
            </div>

            <div className="bg-white border border-slate-200 rounded-lg p-3.5">
              <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1.5">
                <Activity className="w-3.5 h-3.5 text-rose-700" />
                L1 Dynamic Execution
              </div>
              {cfg.l1_overlay ? (
                <>
                  <div className="mt-1.5 flex items-baseline gap-2 font-mono tabular-nums">
                    <span className="text-xl font-bold text-rose-700">
                      {cfg.l1_overlay.cycles.toLocaleString()}
                    </span>
                    <span className="text-xs text-slate-500">
                      cyc ({cfg.l1_overlay.wall_us.toFixed(1)} us)
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] font-mono text-slate-600 tabular-nums">
                    IPC {cfg.l1_overlay.ipc.toFixed(2)} · SQC{' '}
                    {cfg.l1_overlay.sqc_hit_pct > 0
                      ? `${cfg.l1_overlay.sqc_hit_pct.toFixed(1)}%`
                      : 'N/A'}{' '}
                    · SIMT div {cfg.l1_overlay.simt_div_branches}
                  </div>
                </>
              ) : (
                <>
                  <div className="mt-1.5 text-sm font-medium text-slate-700">Static L2 CFG Only</div>
                  <div className="mt-1 text-[11px] text-slate-500">
                    Click <span className="font-semibold text-rose-700">Run L1 Overlay</span> for cycles, SQC &amp; stalls
                  </div>
                </>
              )}
            </div>
          </div>

          {/* L1 Microarch Telemetry Strip (when L1 overlay is active) */}
          {cfg.l1_overlay && (
            <div className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span className="text-xs font-semibold uppercase tracking-wider text-slate-700">
                    L1 Microarch CFG Telemetry
                  </span>
                  <span className="text-xs font-mono text-slate-500">
                    {cfg.l1_overlay.arch} · {cfg.l1_overlay.fidelity} · {cfg.l1_overlay.ctas} CTAs ×{' '}
                    {cfg.l1_overlay.waves_per_cta} waves · {cfg.l1_overlay.insts.toLocaleString()} dyn insts ·{' '}
                    {cfg.l1_overlay.host_engine_ms.toFixed(0)} ms host
                  </span>
                </div>
                {cfg.l1_overlay.roofline && (
                  <span className="text-xs font-mono text-slate-700">{cfg.l1_overlay.roofline}</span>
                )}
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 xl:grid-cols-6 gap-2.5 text-xs font-mono tabular-nums">
                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">SQC I-Cache</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {cfg.l1_overlay.sqc_hit_pct > 0 ? `${cfg.l1_overlay.sqc_hit_pct.toFixed(2)}%` : 'fast mode'}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    {cfg.l1_overlay.sqc_hit.toLocaleString()} hit / {cfg.l1_overlay.sqc_miss} miss
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">sL1 Scalar Cache</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {cfg.l1_overlay.sl1_hit_pct > 0 ? `${cfg.l1_overlay.sl1_hit_pct.toFixed(1)}%` : 'fast mode'}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    {cfg.l1_overlay.sl1_hit} hit / {cfg.l1_overlay.sl1_miss} miss
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">L1D / L2 / HBM</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {cfg.l1_overlay.l1_hit.toLocaleString()} / {cfg.l1_overlay.l2_hit.toLocaleString()}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    HBM reqs: {cfg.l1_overlay.hbm.toLocaleString()}
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">RF Bank Conflicts</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {cfg.l1_overlay.rf_rd_bank_conflicts.toLocaleString()} rd
                  </div>
                  <div className="text-[10px] text-slate-500">
                    {cfg.l1_overlay.rf_wb_bank_conflicts.toLocaleString()} wb
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">SIMT Divergence</div>
                  <div className="text-slate-900 font-semibold mt-0.5">
                    {cfg.l1_overlay.simt_div_branches.toLocaleString()} branches
                  </div>
                  <div className="text-[10px] text-slate-500">
                    DVFS {cfg.l1_overlay.dvfs_freq_ghz.toFixed(2)} GHz
                  </div>
                </div>

                <div className="bg-slate-50 border border-slate-200 rounded px-2.5 py-2">
                  <div className="text-[10px] uppercase text-slate-500">Top Pipeline Stall</div>
                  <div className="text-rose-700 font-semibold mt-0.5">
                    {topStalls[0] ? `${topStalls[0][0]} ${topStalls[0][1].toFixed(1)}%` : 'None'}
                  </div>
                  <div className="text-[10px] text-slate-500">
                    {topStalls[1] ? `2nd: ${topStalls[1][0]} ${topStalls[1][1].toFixed(1)}%` : '—'}
                  </div>
                </div>
              </div>

              {topStalls.length > 0 && (
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-1 text-[11px] font-mono text-slate-600">
                  <span className="text-slate-500 uppercase font-sans text-[10px] font-semibold">Stall Mix:</span>
                  {topStalls.map(([k, pct]) => (
                    <span key={k} className="inline-flex items-center gap-1.5">
                      <span>{k}</span>
                      <span className="w-14 h-1.5 bg-slate-100 rounded overflow-hidden inline-block">
                        <span
                          className="block h-full bg-rose-700"
                          style={{ width: `${Math.min(100, pct)}%` }}
                        />
                      </span>
                      <span className="text-slate-900 font-medium tabular-nums">{pct.toFixed(1)}%</span>
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {cfg.l1_error && (
            <div className="bg-amber-50 border border-amber-200 rounded-lg px-4 py-2.5 text-xs text-amber-900 font-mono">
              L1 overlay warning: {cfg.l1_error}
            </div>
          )}

          {/* S3 Communication IR Annotations (Collapsible) */}
          {cfg.comm_ir && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <button
                type="button"
                onClick={() => setCommIrOpen((v) => !v)}
                aria-expanded={commIrOpen}
                className="w-full px-4 py-2.5 bg-slate-50/70 hover:bg-slate-50 flex flex-wrap items-center justify-between gap-2 text-left transition-colors"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <Network className="w-3.5 h-3.5 text-rose-700 shrink-0" />
                  <span className="font-semibold text-slate-900">
                    S3 Communication IR Annotations
                  </span>
                  <span className="font-mono text-[11px] text-slate-600">
                    family={cfg.comm_ir.kernel_family} · transport={cfg.comm_ir.transport_config} ·{' '}
                    {cfg.comm_ir.annotations.length} ops · {cfg.comm_ir.folded_waits.length} folded waits
                  </span>
                </div>
                <div className="flex items-center gap-3 text-[11px] font-mono text-slate-500 tabular-nums">
                  {cfg.comm_ir.validation?.co_residency_warning && (
                    <span className="text-amber-700 font-semibold">LDS co-residency alert</span>
                  )}
                  {cfg.comm_ir.unresolved_mem_ops.length > 0 && (
                    <span className="text-amber-700">
                      {cfg.comm_ir.unresolved_mem_ops.length} unresolved mem
                    </span>
                  )}
                  <span>
                    {cfg.comm_ir.provenance} ({cfg.comm_ir.confidence})
                  </span>
                  {commIrOpen ? (
                    <ChevronUp className="w-3.5 h-3.5 text-slate-500" />
                  ) : (
                    <ChevronDown className="w-3.5 h-3.5 text-slate-500" />
                  )}
                </div>
              </button>

              {commIrOpen && (
                <div className="p-4 border-t border-slate-200 space-y-3 text-xs">
                  {cfg.comm_ir.validation?.co_residency_warning && (
                    <div className="px-3 py-2 rounded-md bg-amber-50 border border-amber-200 text-amber-900 text-[11px]">
                      {cfg.comm_ir.validation.co_residency_warning}
                    </div>
                  )}

                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                    <div className="border border-slate-200 rounded-md p-3 space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Primitive Breakdown
                      </div>
                      {Object.keys(cfg.comm_ir.primitive_counts).length === 0 ? (
                        <div className="text-[11px] text-slate-500">
                          Pure compute kernel (no inter-rank comm ops detected).
                        </div>
                      ) : (
                        <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px] tabular-nums">
                          {Object.entries(cfg.comm_ir.primitive_counts).map(([prim, cnt]) => (
                            <div
                              key={prim}
                              className="flex items-center justify-between bg-slate-50 px-2 py-1 rounded"
                            >
                              <span className="text-slate-600 truncate">{prim}</span>
                              <span className="font-semibold text-slate-900">{cnt}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="border border-slate-200 rounded-md p-3 space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Wave Role Table ({cfg.comm_ir.wave_role_table.length})
                      </div>
                      {cfg.comm_ir.wave_role_table.length === 0 ? (
                        <div className="text-[11px] text-slate-500">
                          Uniform wave role (no producer/consumer split).
                        </div>
                      ) : (
                        <div className="space-y-1 font-mono text-[11px]">
                          {cfg.comm_ir.wave_role_table.map((wr, idx) => (
                            <div
                              key={`${wr.role}-${idx}`}
                              className="flex items-center justify-between gap-2 bg-slate-50 px-2 py-1 rounded"
                            >
                              <span className="font-semibold text-slate-900">{wr.role}</span>
                              <span className="text-slate-600 truncate">
                                waves {wr.waves} · {wr.assignment}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>

                    <div className="border border-slate-200 rounded-md p-3 space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Spin-Wait Folding &amp; Guard (§5.7 / P3)
                      </div>
                      <div className="font-mono text-[11px] text-slate-700 space-y-1 tabular-nums">
                        <div>Folded spin loops: {cfg.comm_ir.folded_waits.length}</div>
                        <div>
                          Unresolved global mem ops:{' '}
                          <span
                            className={
                              cfg.comm_ir.unresolved_mem_ops.length > 0
                                ? 'text-amber-700 font-semibold'
                                : 'text-emerald-700 font-semibold'
                            }
                          >
                            {cfg.comm_ir.unresolved_mem_ops.length}
                          </span>
                        </div>
                        {cfg.comm_ir.folded_waits.slice(0, 2).map((fw, idx) => (
                          <div key={idx} className="text-[10px] text-slate-500 truncate">
                            {fw.block_id}: wait_until({fw.cmp}, coop={fw.coop_scope})
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>

                  {cfg.comm_ir.annotations.length > 0 && (
                    <div className="border border-slate-200 rounded-md overflow-hidden">
                      <div className="max-h-52 overflow-y-auto overflow-x-auto">
                        <table className="w-full text-left border-collapse text-[11px] font-mono">
                          <thead className="bg-slate-50 border-b border-slate-200 text-slate-500 sticky top-0">
                            <tr>
                              <th className="py-1.5 px-2.5 font-medium">BB / Op</th>
                              <th className="py-1.5 px-2.5 font-medium">Primitive</th>
                              <th className="py-1.5 px-2.5 font-medium">Addr Class</th>
                              <th className="py-1.5 px-2.5 font-medium">Access Pattern</th>
                              <th className="py-1.5 px-2.5 font-medium">Cache / Scope</th>
                              <th className="py-1.5 px-2.5 font-medium">Coop</th>
                              <th className="py-1.5 px-2.5 font-medium">Buffer / Peer</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {cfg.comm_ir.annotations.slice(0, 60).map((ann, idx) => {
                              const patLabel =
                                typeof ann.access_pattern?.kind === 'string'
                                  ? ann.access_pattern.kind
                                  : typeof ann.access_pattern?.mode === 'string'
                                    ? ann.access_pattern.mode
                                    : Object.values(ann.access_pattern || {})
                                        .filter((v) => typeof v === 'string' || typeof v === 'number')
                                        .slice(0, 2)
                                        .join(':') || 'direct';
                              return (
                                <tr key={`${ann.block_id}-${ann.op_index}-${idx}`} className="hover:bg-slate-50/70">
                                  <td className="py-1 px-2.5 text-slate-600 whitespace-nowrap">
                                    {ann.block_id} · #{ann.op_index} ({ann.opcode})
                                  </td>
                                  <td className="py-1 px-2.5 font-semibold text-rose-700 whitespace-nowrap">
                                    {ann.primitive}
                                    {ann.sig_op ? `:${ann.sig_op}` : ''}
                                  </td>
                                  <td className="py-1 px-2.5 text-slate-700 whitespace-nowrap">
                                    {ann.addr_class}
                                  </td>
                                  <td className="py-1 px-2.5 text-slate-600 whitespace-nowrap">
                                    {patLabel}
                                  </td>
                                  <td className="py-1 px-2.5 text-slate-600 whitespace-nowrap">
                                    {ann.cache_policy} / {ann.scope}
                                  </td>
                                  <td className="py-1 px-2.5 text-slate-600 whitespace-nowrap">
                                    {ann.coop_scope}
                                  </td>
                                  <td className="py-1 px-2.5 text-slate-700 whitespace-nowrap">
                                    {ann.buffer_id} · {ann.peer_rank}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Main Split Canvas: Interactive CFG Graph (left) + Selected Block / .htr Inspector (right) */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* Left: Interactive SVG CFG Canvas */}
            <div className="xl:col-span-7 2xl:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
              {/* Graph Toolbar */}
              <div className="px-4 py-2.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 bg-slate-50/70">
                <div className="flex items-center gap-1.5">
                  {(
                    [
                      { id: 'all', label: `All (${cfg.blocks.length})` },
                      { id: 'primary_loop', label: `Primary Loop (${cfg.metadata.primary_loop_blocks})` },
                      { id: 'hot_path', label: 'Hot Path' },
                    ] as const
                  ).map((f) => (
                    <button
                      key={f.id}
                      type="button"
                      onClick={() => setFilterMode(f.id)}
                      className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                        filterMode === f.id
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/70'
                      }`}
                    >
                      {f.label}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    aria-label="Zoom out CFG"
                    onClick={() => setZoom((z) => Math.max(0.45, Number((z - 0.12).toFixed(2))))}
                    className="h-7 w-7 inline-flex items-center justify-center rounded border border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                  >
                    <ZoomOut className="w-3.5 h-3.5" />
                  </button>
                  <span className="text-xs font-mono tabular-nums text-slate-600 w-11 text-center">
                    {Math.round(zoom * 100)}%
                  </span>
                  <button
                    type="button"
                    aria-label="Zoom in CFG"
                    onClick={() => setZoom((z) => Math.min(1.5, Number((z + 0.12).toFixed(2))))}
                    className="h-7 w-7 inline-flex items-center justify-center rounded border border-slate-200 bg-white text-slate-700 hover:bg-slate-100"
                  >
                    <ZoomIn className="w-3.5 h-3.5" />
                  </button>
                  <button
                    type="button"
                    aria-label="Fit CFG to viewport"
                    onClick={handleFitView}
                    className="h-7 px-2 inline-flex items-center gap-1 rounded border border-slate-200 bg-white text-xs text-slate-700 hover:bg-slate-100"
                  >
                    <Maximize2 className="w-3 h-3" />
                    Fit
                  </button>
                </div>
              </div>

              {/* Legend */}
              <div className="px-4 py-2 border-b border-slate-100 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-600 bg-white">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-3 h-2.5 rounded-xs bg-rose-50 border border-rose-500 inline-block" />
                  Primary Loop BB
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 bg-rose-700 inline-block" />
                  Loop Back-Edge
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 border-t-2 border-dashed border-amber-600 inline-block" />
                  Cond Branch
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 border-t border-dashed border-slate-400 inline-block" />
                  Exit Guard (p=0)
                </span>
                <span className="inline-flex items-center gap-1.5 ml-auto font-mono text-[10px]">
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 bg-rose-700 inline-block" />MFMA</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 bg-slate-700 inline-block" />VMEM</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 bg-sky-600 inline-block" />LDS</span>
                  <span className="inline-flex items-center gap-1"><span className="w-2 h-2 bg-emerald-600 inline-block" />ALU</span>
                </span>
              </div>

              {/* Scrollable SVG Canvas */}
              <div
                ref={canvasViewportRef}
                data-testid="cfg-svg-canvas"
                className={`overflow-auto bg-slate-50/40 ${compact ? 'h-[500px]' : 'h-[600px]'}`}
              >
                <svg
                  width={Math.max(360, Math.round(layout.width * zoom))}
                  height={Math.max(260, Math.round(layout.height * zoom))}
                  viewBox={`0 0 ${layout.width} ${layout.height}`}
                  className="block mx-auto select-none"
                >
                  <defs>
                    <marker id="cfg-arrow-slate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#475569" />
                    </marker>
                    <marker id="cfg-arrow-dark" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#0f172a" />
                    </marker>
                    <marker id="cfg-arrow-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#be123c" />
                    </marker>
                    <marker id="cfg-arrow-amber" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#d97706" />
                    </marker>
                    <marker id="cfg-arrow-muted" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
                      <path d="M 0 1.5 L 8.5 5 L 0 8.5 z" fill="#94a3b8" />
                    </marker>
                  </defs>

                  {/* Edges */}
                  {layout.edges.map((le) => {
                    const isConnected =
                      selectedBlock && (le.edge.src === selectedBlock.id || le.edge.dst === selectedBlock.id);
                    const style = edgeStrokeStyle(le.edge.kind, Boolean(isConnected));
                    const opacity = selectedBlock ? (isConnected ? 1 : 0.42) : 0.85;
                    return (
                      <g key={le.edge.id} opacity={opacity}>
                        <path
                          d={le.path}
                          fill="none"
                          stroke={style.stroke}
                          strokeWidth={style.strokeWidth}
                          strokeDasharray={style.dash}
                          markerEnd={`url(#${style.markerId})`}
                        />
                        {le.edge.label && (
                          <g transform={`translate(${le.labelX}, ${le.labelY})`}>
                            <rect
                              x={-28}
                              y={-9}
                              width={56}
                              height={16}
                              rx={3}
                              fill="#ffffff"
                              fillOpacity={0.92}
                              stroke={le.edge.kind === 'loop_back' ? '#fecdd3' : '#e2e8f0'}
                              strokeWidth={0.8}
                            />
                            <text
                              textAnchor="middle"
                              dominantBaseline="central"
                              fontSize="9.5"
                              fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                              fontWeight={le.edge.kind === 'loop_back' ? 700 : 500}
                              fill={style.textColor}
                            >
                              {le.edge.label}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })}

                  {/* Basic Block Nodes */}
                  {layout.nodes.map((node) => {
                    const b = node.block;
                    const isSelected = selectedBlock?.id === b.id;
                    const isHot = b.in_primary_loop || b.est_cycle_share_pct >= 10;
                    const fill = isSelected
                      ? '#fff1f2'
                      : b.in_primary_loop
                        ? '#fff7f8'
                        : b.is_entry || b.is_exit
                          ? '#f8fafc'
                          : '#ffffff';
                    const stroke = isSelected
                      ? '#be123c'
                      : b.in_primary_loop
                        ? '#e11d48'
                        : b.is_entry || b.is_exit
                          ? '#334155'
                          : '#cbd5e1';
                    const strokeWidth = isSelected ? 2.4 : b.in_primary_loop ? 1.5 : 1.1;

                    const totalMix = Math.max(1, b.inst_count);
                    const mixOrder: Array<keyof KernelCfgBlock['inst_mix']> = [
                      'MFMA',
                      'VMEM',
                      'LDS',
                      'ALU',
                      'SYNC',
                      'SALU',
                      'CTRL',
                      'OTHER',
                    ];
                    const barWidth = node.width - 20;
                    let barX = 10;

                    const badgeText = b.is_entry
                      ? 'ENTRY'
                      : b.is_exit
                        ? 'EXIT'
                        : b.is_loop_header
                          ? 'LOOP HDR'
                          : b.is_loop_latch
                            ? 'LATCH'
                            : b.in_primary_loop
                              ? 'LOOP'
                              : '';

                    const hotLabel = cfg.l1_overlay
                      ? `${b.est_cycle_share_pct.toFixed(1)}%`
                      : `×${b.est_exec_count >= 10 ? Math.round(b.est_exec_count) : b.est_exec_count.toFixed(1)}`;

                    return (
                      <g
                        key={b.id}
                        transform={`translate(${node.x}, ${node.y})`}
                        role="button"
                        tabIndex={0}
                        aria-label={`Basic block ${b.label}, ${b.inst_count} instructions, ${b.start_pc} to ${b.end_pc}`}
                        onClick={() => setSelectedBlockId(b.id)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedBlockId(b.id);
                          }
                        }}
                        className="cursor-pointer focus:outline-none"
                      >
                        <rect
                          x={0}
                          y={0}
                          width={node.width}
                          height={node.height}
                          rx={6}
                          fill={fill}
                          stroke={stroke}
                          strokeWidth={strokeWidth}
                        />

                        {/* Top Row: Label + Role Tag + Hotness */}
                        <text
                          x={10}
                          y={19}
                          fontSize="11.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fontWeight={700}
                          fill="#0f172a"
                        >
                          {b.label.length > 14 ? `${b.label.slice(0, 13)}…` : b.label}
                        </text>

                        {badgeText && (
                          <text
                            x={node.width - 54}
                            y={18}
                            textAnchor="end"
                            fontSize="8.5"
                            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                            fontWeight={700}
                            fill={b.in_primary_loop ? '#be123c' : '#475569'}
                          >
                            {badgeText}
                          </text>
                        )}

                        <text
                          x={node.width - 10}
                          y={19}
                          textAnchor="end"
                          fontSize="10.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fontWeight={700}
                          fill={isHot ? '#be123c' : '#64748b'}
                        >
                          {hotLabel}
                        </text>

                        {/* Middle Row: PC Range + Inst Count */}
                        <text
                          x={10}
                          y={37}
                          fontSize="9.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fill="#64748b"
                        >
                          {b.start_pc}..{b.end_pc}
                        </text>
                        <text
                          x={node.width - 10}
                          y={37}
                          textAnchor="end"
                          fontSize="9.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fill="#334155"
                        >
                          {b.inst_count} insts
                        </text>

                        {/* Sub-detail Row: Dominant ops */}
                        <text
                          x={10}
                          y={54}
                          fontSize="9"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fill="#475569"
                        >
                          {`MFMA:${b.inst_mix.MFMA}  VMEM:${b.inst_mix.VMEM}  LDS:${b.inst_mix.LDS}  ALU:${b.inst_mix.ALU}`}
                        </text>

                        {/* Bottom Proportional ISA Mix Bar */}
                        <rect x={10} y={64} width={barWidth} height={7} rx={2} fill="#e2e8f0" />
                        {mixOrder.map((k) => {
                          const cnt = b.inst_mix[k];
                          if (!cnt) return null;
                          const segW = (cnt / totalMix) * barWidth;
                          const segX = barX;
                          barX += segW;
                          return (
                            <rect
                              key={k}
                              x={segX}
                              y={64}
                              width={Math.max(1, segW)}
                              height={7}
                              fill={MIX_COLORS[k]}
                            />
                          );
                        })}
                      </g>
                    );
                  })}
                </svg>
              </div>
            </div>

            {/* Right: Block Inspector & .htr Preview */}
            <div className="xl:col-span-5 2xl:col-span-4 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
              {/* Sub-tabs */}
              <div className="px-4 py-2.5 border-b border-slate-200 flex items-center justify-between gap-2 bg-slate-50/70">
                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setInspectorTab('block')}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors ${
                      inspectorTab === 'block'
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/70'
                    }`}
                  >
                    Block Inspector
                  </button>
                  <button
                    type="button"
                    onClick={() => setInspectorTab('htr')}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors inline-flex items-center gap-1 ${
                      inspectorTab === 'htr'
                        ? 'bg-slate-900 text-white'
                        : 'text-slate-600 hover:text-slate-900 hover:bg-slate-200/70'
                    }`}
                  >
                    <FileCode2 className="w-3.5 h-3.5" />
                    .htr Trace ({cfg.htr_preview.total_lines})
                  </button>
                </div>
                <span className="text-[11px] font-mono text-slate-500">
                  {cfg.metadata.arch_hint}
                </span>
              </div>

              {inspectorTab === 'block' && selectedBlock ? (
                <div className={`p-4 space-y-4 overflow-y-auto ${compact ? 'h-[540px]' : 'h-[640px]'}`}>
                  {/* Selected Block Header */}
                  <div className="space-y-1.5 pb-3 border-b border-slate-100">
                    <div className="flex items-center justify-between gap-2">
                      <h4 className="text-sm font-mono font-bold text-slate-900">
                        {selectedBlock.label}
                        <span className="ml-2 text-xs font-normal text-slate-500">
                          (#{selectedBlock.idx})
                        </span>
                      </h4>
                      <span className="text-xs font-mono text-slate-600">
                        {selectedBlock.start_pc}..{selectedBlock.end_pc}
                      </span>
                    </div>
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono text-slate-600 tabular-nums">
                      <span>{selectedBlock.inst_count} insts</span>
                      <span>
                        Est exec: ×
                        {selectedBlock.est_exec_count >= 10
                          ? Math.round(selectedBlock.est_exec_count)
                          : selectedBlock.est_exec_count.toFixed(1)}
                      </span>
                      <span className="text-rose-700 font-semibold">
                        Share: {selectedBlock.est_cycle_share_pct.toFixed(1)}%
                      </span>
                      {cfg.l1_overlay && (
                        <span>~{selectedBlock.est_cycles.toLocaleString()} cyc</span>
                      )}
                    </div>
                    <div className="text-[11px] text-slate-500 font-mono">
                      Terminator:{' '}
                      <span className="text-slate-800 font-semibold">
                        {selectedBlock.terminator.kind}
                      </span>
                      {selectedBlock.terminator.target_label
                        ? ` -> ${selectedBlock.terminator.target_label}`
                        : ''}
                      {selectedBlock.terminator.trip > 0
                        ? ` (trip=${selectedBlock.terminator.trip})`
                        : ''}
                      {selectedBlock.terminator.kind === 'cbr_prob'
                        ? ` (p=${selectedBlock.terminator.prob.toFixed(2)})`
                        : ''}
                    </div>
                  </div>

                  {/* Predecessors & Successors Navigation */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1">
                        <ArrowUpLeft className="w-3 h-3" />
                        Incoming ({incomingEdges.length})
                      </div>
                      {incomingEdges.length === 0 ? (
                        <div className="text-[11px] text-slate-400 font-mono">Entry (none)</div>
                      ) : (
                        <div className="space-y-1">
                          {incomingEdges.map((e) => {
                            const srcB = blockById.get(e.src);
                            return (
                              <button
                                key={e.id}
                                type="button"
                                onClick={() => setSelectedBlockId(e.src)}
                                className="w-full text-left px-2 py-1 rounded border border-slate-200 hover:border-rose-300 hover:bg-rose-50/50 text-[11px] font-mono flex items-center justify-between gap-1"
                              >
                                <span className="text-slate-900 truncate">{srcB?.label ?? e.src}</span>
                                <span
                                  className={
                                    e.kind === 'loop_back' ? 'text-rose-700 font-semibold' : 'text-slate-500'
                                  }
                                >
                                  {e.label || e.kind}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>

                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1">
                        <ArrowDownRight className="w-3 h-3" />
                        Outgoing ({outgoingEdges.length})
                      </div>
                      {outgoingEdges.length === 0 ? (
                        <div className="text-[11px] text-slate-400 font-mono">Exit (none)</div>
                      ) : (
                        <div className="space-y-1">
                          {outgoingEdges.map((e) => {
                            const dstB = blockById.get(e.dst);
                            return (
                              <button
                                key={e.id}
                                type="button"
                                onClick={() => setSelectedBlockId(e.dst)}
                                className="w-full text-left px-2 py-1 rounded border border-slate-200 hover:border-rose-300 hover:bg-rose-50/50 text-[11px] font-mono flex items-center justify-between gap-1"
                              >
                                <span className="text-slate-900 truncate">{dstB?.label ?? e.dst}</span>
                                <span
                                  className={
                                    e.kind === 'loop_back' ? 'text-rose-700 font-semibold' : 'text-slate-500'
                                  }
                                >
                                  {e.label || e.kind}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Per-Block ISA Mix */}
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                      Instruction Mix
                    </div>
                    <div className="grid grid-cols-4 gap-1.5 text-[11px] font-mono tabular-nums">
                      {(
                        ['MFMA', 'VMEM', 'LDS', 'ALU', 'SALU', 'SYNC', 'CTRL', 'OTHER'] as const
                      ).map((k) => (
                        <div
                          key={k}
                          className="border border-slate-200 rounded px-2 py-1 flex items-center justify-between"
                        >
                          <span className="text-slate-500">{k}</span>
                          <span className="font-semibold text-slate-900">
                            {selectedBlock.inst_mix[k]}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Decoded IR Instructions Table */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        Decoded L2 IR Instructions
                      </span>
                      {selectedBlock.ops_truncated && (
                        <span className="text-[10px] font-mono text-slate-400">
                          first {selectedBlock.sample_ops.length} of {selectedBlock.inst_count}
                        </span>
                      )}
                    </div>
                    <div className="border border-slate-200 rounded-md overflow-hidden">
                      <div className="max-h-64 overflow-y-auto">
                        <table className="w-full text-[11px] font-mono">
                          <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                            <tr>
                              <th className="text-left px-2 py-1.5 font-medium">PC</th>
                              <th className="text-left px-2 py-1.5 font-medium">Op</th>
                              <th className="text-left px-2 py-1.5 font-medium">Operands / Target</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {selectedBlock.sample_ops.map((op, i) => (
                              <tr key={`${op.pc}-${i}`} className="hover:bg-slate-50/80">
                                <td className="px-2 py-1 text-slate-400 whitespace-nowrap">{op.pc || '—'}</td>
                                <td className={`px-2 py-1 whitespace-nowrap ${OP_TEXT_CLASS[op.group] ?? 'text-slate-800'}`}>
                                  {op.op}
                                </td>
                                <td className="px-2 py-1 text-slate-700 break-all">{op.detail}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className={`p-4 flex flex-col gap-3 ${compact ? 'h-[540px]' : 'h-[640px]'}`}>
                  <div className="flex items-center justify-between gap-2">
                    <div className="text-xs text-slate-600">
                      Compact L2 → L1 <code className="font-mono">.htr</code> CFG trace (
                      {cfg.htr_preview.total_lines} lines)
                    </div>
                    <button
                      type="button"
                      onClick={handleCopyHtr}
                      className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded"
                    >
                      {copiedHtr ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
                      {copiedHtr ? 'Copied' : 'Copy'}
                    </button>
                  </div>

                  <pre className="flex-1 p-3 text-[11px] font-mono text-slate-800 bg-slate-50 border border-slate-200 rounded-md overflow-auto leading-relaxed">
                    {cfg.htr_preview.lines.join('\n')}
                    {cfg.htr_preview.truncated
                      ? `\n... (${cfg.htr_preview.total_lines - cfg.htr_preview.lines.length} more lines in cfg_trace.htr)`
                      : ''}
                  </pre>

                  {response?.artifacts && response.artifacts.length > 0 && onInspectArtifact && (
                    <div className="flex flex-wrap items-center gap-2 pt-1">
                      {response.artifacts.map((art) => (
                        <button
                          key={art.rel_path}
                          type="button"
                          onClick={() => onInspectArtifact(art)}
                          className="h-7 px-2.5 text-xs font-mono text-slate-800 bg-slate-100 hover:bg-slate-200 rounded border border-slate-200"
                        >
                          Open {art.name}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>

          {/* Reproducible CLI Bar */}
          {response?.cli_command && (
            <div className="bg-slate-900 text-slate-100 rounded-lg px-3.5 py-2 flex items-center justify-between gap-3">
              <div className="flex items-center gap-2 min-w-0">
                <Terminal className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                <code className="text-xs font-mono text-slate-100 truncate select-all">
                  {response.cli_command}
                </code>
              </div>
              <button
                type="button"
                onClick={handleCopyCli}
                className="h-7 px-2.5 inline-flex items-center gap-1 text-xs font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded shrink-0"
              >
                {copiedCli ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                {copiedCli ? 'Copied' : 'Copy CLI'}
              </button>
            </div>
          )}
        </>
      )}
    </div>
  );
};

export interface KernelCfgModalProps {
  open: boolean;
  onClose: () => void;
  coFile: string;
  catalogId?: string;
  kernelFilter?: string;
  availableCoFiles: string[];
  arch?: string;
  operatorLabel?: string;
  onInspectArtifact?: (artifact: ArtifactEntry) => void;
}

export const KernelCfgModal: React.FC<KernelCfgModalProps> = ({
  open,
  onClose,
  coFile,
  catalogId,
  kernelFilter,
  availableCoFiles,
  arch = 'mi300x',
  operatorLabel,
  onInspectArtifact,
}) => {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 bg-slate-950/50 flex items-center justify-center p-4"
      role="dialog"
      aria-modal="true"
      aria-label={`L2/L1 CFG Inspector for ${coFile}`}
    >
      <div className="bg-slate-50 border border-slate-200 rounded-xl shadow-xl w-full max-w-[1360px] max-h-[92vh] flex flex-col overflow-hidden">
        <div className="px-5 py-3.5 bg-white border-b border-slate-200 flex items-center justify-between gap-3">
          <div className="min-w-0">
            <h3 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <GitBranch className="w-4 h-4 text-rose-700 shrink-0" />
              <span>L2/L1 Control Flow Graph (CFG) Inspector</span>
              {operatorLabel && (
                <span className="text-xs font-mono font-normal text-slate-500 truncate">
                  · {operatorLabel}
                </span>
              )}
            </h3>
            <p className="text-xs font-mono text-slate-500 truncate mt-0.5">
              {coFile}
              {kernelFilter ? ` :: ${kernelFilter}` : ''}
              {catalogId ? ` (catalog: ${catalogId})` : ''}
            </p>
          </div>
          <button
            type="button"
            aria-label="Close CFG inspector"
            onClick={onClose}
            className="h-8 w-8 inline-flex items-center justify-center rounded-md border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-100 shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>
        <div className="p-4 overflow-y-auto">
          <KernelCfgPanel
            availableCoFiles={availableCoFiles.length > 0 ? availableCoFiles : [coFile]}
            initialCoFile={coFile}
            catalogId={catalogId}
            kernelFilter={kernelFilter}
            initialArch={arch}
            onInspectArtifact={onInspectArtifact}
            compact
          />
        </div>
      </div>
    </div>
  );
};
