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
  HelpCircle,
  Layers,
  Loader2,
  Maximize2,
  Network,
  Play,
  RefreshCw,
  Search,
  Terminal,
  Workflow,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import type {
  ArtifactEntry,
  CfgEdgeKind,
  CfgFilterMode,
  CfgKernelCatalogSummary,
  CfgKernelListItem,
  CfgKernelListResponse,
  KernelCfgBlock,
  KernelCfgEdge,
  KernelCfgResponse,
  LayerMode,
} from '../types';
import { computeCfgLayout, filterCfgGraph } from '../utils/cfgLayout';
import {
  fallbackBlockSemantics,
  getLoopKindBadge,
  glossIrOp,
  mapHtrLinesByBlock,
  type AnnotatedHtrLine,
} from '../utils/htrAnnotator';
import { useI18n } from '../i18n/I18nContext';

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

function edgeStrokeStyle(edge: KernelCfgEdge, highlighted: boolean, isZh: boolean): {
  stroke: string;
  strokeWidth: number;
  dash?: string;
  markerId: string;
  textColor: string;
  label: string;
} {
  const kind: CfgEdgeKind = edge.kind;
  if (kind === 'loop_back') {
    const lk = getLoopKindBadge(edge, isZh);
    return {
      stroke: lk.stroke,
      strokeWidth: highlighted ? 2.6 : edge.loop_kind === 'spin_wait' || edge.loop_kind === 'aux_loop' ? 1.6 : 2.0,
      dash: lk.dash,
      markerId: lk.markerId,
      textColor: lk.textColor,
      label: lk.label,
    };
  }
  if (kind === 'branch_taken') {
    return {
      stroke: '#d97706',
      strokeWidth: highlighted ? 2.3 : 1.5,
      dash: '5 3',
      markerId: 'cfg-arrow-amber',
      textColor: '#b45309',
      label: edge.label,
    };
  }
  if (kind === 'exit_guard') {
    return {
      stroke: highlighted ? '#64748b' : '#94a3b8',
      strokeWidth: highlighted ? 1.8 : 1.2,
      dash: '3 4',
      markerId: 'cfg-arrow-muted',
      textColor: '#64748b',
      label: edge.label,
    };
  }
  return {
    stroke: highlighted ? '#0f172a' : '#475569',
    strokeWidth: highlighted ? 2.2 : 1.4,
    markerId: highlighted ? 'cfg-arrow-dark' : 'cfg-arrow-slate',
    textColor: '#334155',
    label: edge.label,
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
  const { isZh } = useI18n();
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
  const [activeCatalogId, setActiveCatalogId] = useState<string>(catalogId || 'builtin');
  const [selectedKernelFilter, setSelectedKernelFilter] = useState<string>(kernelFilter ?? '');
  const [symbolSearch, setSymbolSearch] = useState<string>('');
  const [coSearch, setCoSearch] = useState<string>('');
  const [remoteKernelItems, setRemoteKernelItems] = useState<CfgKernelListItem[]>([]);
  const [remoteCatalogs, setRemoteCatalogs] = useState<CfgKernelCatalogSummary[]>([]);
  const [loopIters, setLoopIters] = useState<number>(8);
  const [branchProb, setBranchProb] = useState<number>(0.25);
  const [primaryLoopOnly, setPrimaryLoopOnly] = useState<boolean>(false);
  const [arch, setArch] = useState<string>(defaultArchForCo(initialSelectedCo, initialArch));
  const [fidelity, setFidelity] = useState<LayerMode>('cycle');
  const [ctas, setCtas] = useState<number>(4);

  const [filterMode, setFilterMode] = useState<CfgFilterMode>('all');
  const [graphViewMode, setGraphViewMode] = useState<'cfg' | 'htr_flow'>('cfg');
  const [zoom, setZoom] = useState<number>(0.92);
  // Click-to-inspect: starts empty so user sees the clean node-and-arrow graph first
  const [selectedBlockId, setSelectedBlockId] = useState<string>('');
  const [inspectorTab, setInspectorTab] = useState<'block' | 'htr'>('block');

  const [loading, setLoading] = useState<boolean>(false);
  const [loadingStage, setLoadingStage] = useState<string>('');
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<KernelCfgResponse | null>(null);
  const [copiedCli, setCopiedCli] = useState<boolean>(false);
  const [copiedHtr, setCopiedHtr] = useState<boolean>(false);
  const [commIrOpen, setCommIrOpen] = useState<boolean>(false);
  const [loopDiagOpen, setLoopDiagOpen] = useState<boolean>(false);
  const [rawHtrOpen, setRawHtrOpen] = useState<boolean>(false);
  const [cliOpen, setCliOpen] = useState<boolean>(false);

  const canvasViewportRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const didAutoLoadRef = useRef<string>('');

  // Load unified .co list (uploaded Image Catalogs + built-in AITER .co)
  useEffect(() => {
    let cancelled = false;
    fetch('/api/cfg/kernels', { cache: 'no-store' })
      .then((r) => (r.ok ? r.json() : null))
      .then((data: CfgKernelListResponse | null) => {
        if (cancelled || !data || !Array.isArray(data.items)) return;
        setRemoteKernelItems(data.items);
        setRemoteCatalogs(Array.isArray(data.catalogs) ? data.catalogs : []);
      })
      .catch(() => {
        // Fallback to availableCoFiles prop
      });
    return () => {
      cancelled = true;
    };
  }, []);

  // Sync if parent explicitly passes a new initialCoFile / catalogId / kernelFilter
  useEffect(() => {
    if (initialCoFile && initialCoFile !== coFile) {
      setCoFile(initialCoFile);
      setArch(defaultArchForCo(initialCoFile, initialArch));
    }
  }, [initialCoFile, initialArch]);

  useEffect(() => {
    if (catalogId) {
      setActiveCatalogId(catalogId);
    }
  }, [catalogId]);

  useEffect(() => {
    setSelectedKernelFilter(kernelFilter ?? '');
  }, [kernelFilter, initialCoFile]);

  const allCoItems = useMemo<CfgKernelListItem[]>(() => {
    const out: CfgKernelListItem[] = [];
    const seen = new Set<string>();
    const makeKey = (cid: string, fn: string) => `${cid}::${fn}`;

    // If modal opened with an explicit initialCoFile + catalogId that hasn't loaded yet, include it
    if (initialCoFile) {
      const cid = catalogId || 'builtin';
      const k = makeKey(cid, initialCoFile);
      const remoteMatch = remoteKernelItems.find((i) => i.filename === initialCoFile && i.catalog_id === cid);
      if (!remoteMatch) {
        seen.add(k);
        out.push({
          filename: initialCoFile,
          catalog_id: cid,
          catalog_label: cid === 'builtin' ? 'Built-in AITER .co Library' : cid,
          is_builtin: cid === 'builtin',
          arch: initialCoFile.includes('gfx950') ? 'gfx950' : initialCoFile.includes('gfx942') ? 'gfx942' : 'shared',
          role: 'selected',
          source: cid === 'builtin' ? 'builtin_aiter_co' : 'image_catalog',
          symbol: kernelFilter ?? '',
          kernels: kernelFilter ? [kernelFilter] : [],
          size_bytes: 0,
          is_comm: /mori|allreduce|all_reduce|dispatch|combine|shmem/i.test(`${initialCoFile} ${kernelFilter ?? ''}`),
          has_mori_dispatch: /mori/i.test(initialCoFile) && /dispatch/i.test(`${initialCoFile} ${kernelFilter ?? ''}`),
          has_mori_combine: /mori/i.test(initialCoFile) && /combine/i.test(`${initialCoFile} ${kernelFilter ?? ''}`),
        });
      }
    }

    for (const item of remoteKernelItems) {
      const k = makeKey(item.catalog_id, item.filename);
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(item);
    }

    // Fallback built-in entries from prop before remote fetch completes
    for (const fn of effectiveCoFiles) {
      const k = makeKey('builtin', fn);
      if (seen.has(k)) continue;
      seen.add(k);
      out.push({
        filename: fn,
        catalog_id: 'builtin',
        catalog_label: 'Built-in AITER .co Library',
        is_builtin: true,
        arch: fn.includes('gfx950') ? 'gfx950' : fn.includes('gfx942') ? 'gfx942' : 'shared',
        role: 'compute',
        source: 'builtin_aiter_co',
        symbol: '',
        kernels: [],
        size_bytes: 0,
        is_comm: /allreduce|mori/i.test(fn),
        has_mori_dispatch: false,
        has_mori_combine: false,
      });
    }
    return out;
  }, [remoteKernelItems, effectiveCoFiles, initialCoFile, catalogId, kernelFilter]);

  const activeSelectValue = `${activeCatalogId || 'builtin'}::${coFile}`;

  const filteredCoItems = useMemo(() => {
    const q = coSearch.trim().toLowerCase();
    if (!q) return allCoItems;
    const matches = allCoItems.filter((item) => {
      const hay = `${item.filename} ${item.role} ${item.symbol} ${item.kernels.join(' ')} ${item.catalog_id}`.toLowerCase();
      return hay.includes(q);
    });
    const currentItem = allCoItems.find((i) => `${i.catalog_id}::${i.filename}` === activeSelectValue);
    if (currentItem && !matches.some((i) => `${i.catalog_id}::${i.filename}` === activeSelectValue)) {
      return [currentItem, ...matches];
    }
    return matches;
  }, [allCoItems, coSearch, activeSelectValue]);

  const groupedCoItems = useMemo(() => {
    const uploadedComm: CfgKernelListItem[] = [];
    const uploadedByCat = new Map<string, { label: string; items: CfgKernelListItem[] }>();
    const builtinShared: CfgKernelListItem[] = [];
    const builtinGfx942: CfgKernelListItem[] = [];
    const builtinGfx950: CfgKernelListItem[] = [];

    for (const item of filteredCoItems) {
      if (!item.is_builtin) {
        if (item.is_comm) {
          uploadedComm.push(item);
        } else {
          const prev = uploadedByCat.get(item.catalog_id);
          if (prev) prev.items.push(item);
          else uploadedByCat.set(item.catalog_id, { label: item.catalog_label || item.catalog_id, items: [item] });
        }
      } else if (item.filename.includes('gfx950')) {
        builtinGfx950.push(item);
      } else if (item.filename.includes('gfx942')) {
        builtinGfx942.push(item);
      } else {
        builtinShared.push(item);
      }
    }

    // Sort comm items so MORI dispatch/combine & MORI kernels appear first
    uploadedComm.sort((a, b) => {
      const score = (x: CfgKernelListItem) =>
        (x.has_mori_dispatch || x.has_mori_combine ? 100 : 0) +
        (x.role === 'mori_comm' || x.filename.toLowerCase().includes('mori') ? 50 : 0) +
        (x.filename.toLowerCase().includes('all_reduce') || x.filename.toLowerCase().includes('allreduce') ? 20 : 0);
      const diff = score(b) - score(a);
      return diff !== 0 ? diff : a.filename.localeCompare(b.filename);
    });

    return {
      uploadedComm,
      uploadedComputeGroups: Array.from(uploadedByCat.entries()),
      builtinShared,
      builtinGfx942,
      builtinGfx950,
    };
  }, [filteredCoItems]);

  const uploadedCount = useMemo(() => allCoItems.filter((i) => !i.is_builtin).length, [allCoItems]);
  const moriCatalogStatus = useMemo(() => {
    if (remoteCatalogs.length === 0) return null;
    const anyDispatch = remoteCatalogs.some((c) => c.has_mori_dispatch);
    const anyCombine = remoteCatalogs.some((c) => c.has_mori_combine);
    const moriFiles = remoteCatalogs.flatMap((c) => c.mori_co_files);
    const epVariant = remoteCatalogs.find((c) => c.mori_ep_variant)?.mori_ep_variant || '';
    return { anyDispatch, anyCombine, moriFiles, epVariant, totalCatalogs: remoteCatalogs.length };
  }, [remoteCatalogs]);

  const fetchCfg = useCallback(
    async (opts?: {
      targetCo?: string;
      targetCatalogId?: string;
      targetKernelFilter?: string;
      runL1Sim?: boolean;
      targetArch?: string;
      targetFidelity?: LayerMode;
      targetCtas?: number;
    }) => {
      const targetCo = opts?.targetCo ?? coFile;
      if (!targetCo) return;
      const targetCatalogId = opts?.targetCatalogId !== undefined ? opts.targetCatalogId : activeCatalogId;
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
            catalog_id: targetCatalogId && targetCatalogId !== 'builtin' ? targetCatalogId : undefined,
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
        // Reset selection so user gets a clean node-and-arrow overview before clicking into a block
        setSelectedBlockId('');
      } catch (err) {
        if ((err as Error).name === 'AbortError') return;
        setError(err instanceof Error ? err.message : 'Failed to extract CFG');
      } finally {
        setLoading(false);
        setLoadingStage('');
      }
    },
    [coFile, activeCatalogId, selectedKernelFilter, loopIters, branchProb, primaryLoopOnly, arch, fidelity, ctas],
  );

  // Auto-load initial kernel CFG once per distinct (coFile, activeCatalogId, kernelFilter)
  useEffect(() => {
    if (!coFile) return;
    const key = `${activeCatalogId || 'builtin'}:${coFile}:${kernelFilter ?? ''}:${initialAutoRunL1 ? 'l1' : 'l2'}`;
    if (didAutoLoadRef.current === key) return;
    didAutoLoadRef.current = key;
    void fetchCfg({
      targetCo: coFile,
      targetCatalogId: activeCatalogId,
      targetKernelFilter: kernelFilter ?? '',
      runL1Sim: initialAutoRunL1,
    });
  }, [coFile, activeCatalogId, kernelFilter, initialAutoRunL1, fetchCfg]);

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
    if (!cfg || !selectedBlockId) return null;
    return cfg.blocks.find((b) => b.id === selectedBlockId) ?? null;
  }, [cfg, selectedBlockId]);

  const htrByBlock = useMemo(() => {
    if (!cfg) {
      return {
        headerLines: [] as AnnotatedHtrLine[],
        byBlockId: new Map<string, AnnotatedHtrLine[]>(),
      };
    }
    return mapHtrLinesByBlock(cfg.htr_preview.lines, cfg.blocks);
  }, [cfg]);

  const loopDiagByBlockId = useMemo(() => {
    const map = new Map<string, NonNullable<NonNullable<typeof cfg>['metadata']['loop_diagnostics']>['loops'][number]>();
    for (const lp of cfg?.metadata?.loop_diagnostics?.loops ?? []) {
      map.set(lp.latch_id, lp);
      if (!map.has(lp.header_id)) map.set(lp.header_id, lp);
    }
    return map;
  }, [cfg]);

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

  const handleCoChange = (compositeValue: string) => {
    const sepIdx = compositeValue.indexOf('::');
    const nextCatalogId = sepIdx !== -1 ? compositeValue.slice(0, sepIdx) : 'builtin';
    const nextCo = sepIdx !== -1 ? compositeValue.slice(sepIdx + 2) : compositeValue;
    setActiveCatalogId(nextCatalogId);
    setCoFile(nextCo);
    setSelectedKernelFilter('');
    setSymbolSearch('');
    const nextArch = defaultArchForCo(nextCo, arch);
    setArch(nextArch);
    void fetchCfg({
      targetCo: nextCo,
      targetCatalogId: nextCatalogId,
      targetKernelFilter: '',
      targetArch: nextArch,
      runL1Sim: false,
    });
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
          <div className="flex-1 min-w-[280px] space-y-1">
            <div className="flex items-center justify-between gap-2">
              <label
                htmlFor="cfg-co-select"
                className="text-xs font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-2"
              >
                <span>AMDGPU Kernel Code Object (.co)</span>
                {uploadedCount > 0 && (
                  <span className="normal-case font-mono text-[10px] text-emerald-700 bg-emerald-50 border border-emerald-200 px-1.5 py-0.5 rounded">
                    {isZh
                      ? `含 ${uploadedCount} 个镜像 .co + ${allCoItems.length - uploadedCount} 内置`
                      : `${uploadedCount} image .co + ${allCoItems.length - uploadedCount} built-in`}
                  </span>
                )}
              </label>
              {allCoItems.length > 8 && (
                <div className="relative">
                  <Search className="w-3 h-3 text-slate-400 absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    type="search"
                    aria-label="Filter CFG .co kernels"
                    value={coSearch}
                    onChange={(e) => setCoSearch(e.target.value)}
                    placeholder={
                      isZh
                        ? `搜索 ${allCoItems.length} 个 .co / 算子名...`
                        : `Filter ${allCoItems.length} .co / symbol...`
                    }
                    className="h-6 pl-6 pr-2 text-[11px] bg-slate-50 border border-slate-200 rounded text-slate-800 w-48 focus:outline-none focus:border-rose-700"
                  />
                </div>
              )}
            </div>
            <select
              id="cfg-co-select"
              value={activeSelectValue}
              onChange={(e) => handleCoChange(e.target.value)}
              className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:ring-2 focus:ring-rose-600/20 focus:border-rose-700"
            >
              {groupedCoItems.uploadedComm.length > 0 && (
                <optgroup
                  label={
                    isZh
                      ? `已上传镜像 · 通信 / MORI / AllReduce (${groupedCoItems.uploadedComm.length})`
                      : `Uploaded Image · Comm / MORI / AllReduce (${groupedCoItems.uploadedComm.length})`
                  }
                >
                  {groupedCoItems.uploadedComm.map((item) => {
                    const val = `${item.catalog_id}::${item.filename}`;
                    const tag = item.has_mori_dispatch || item.has_mori_combine
                      ? ' [MORI EP]'
                      : item.role && item.role !== 'other'
                        ? ` [${item.role}]`
                        : '';
                    return (
                      <option key={val} value={val}>
                        {item.filename}
                        {tag}
                      </option>
                    );
                  })}
                </optgroup>
              )}
              {groupedCoItems.uploadedComputeGroups.map(([cid, grp]) => (
                <optgroup
                  key={cid}
                  label={
                    isZh
                      ? `已上传镜像 · ${grp.label} (${grp.items.length})`
                      : `Uploaded Image · ${grp.label} (${grp.items.length})`
                  }
                >
                  {grp.items.map((item) => {
                    const val = `${item.catalog_id}::${item.filename}`;
                    return (
                      <option key={val} value={val}>
                        {item.filename}
                        {item.role && item.role !== 'other' ? ` [${item.role}]` : ''}
                      </option>
                    );
                  })}
                </optgroup>
              ))}
              {groupedCoItems.builtinShared.length > 0 && (
                <optgroup label={`Built-in Shared / AITER (${groupedCoItems.builtinShared.length})`}>
                  {groupedCoItems.builtinShared.map((item) => {
                    const val = `${item.catalog_id}::${item.filename}`;
                    return (
                      <option key={val} value={val}>
                        {item.filename}
                      </option>
                    );
                  })}
                </optgroup>
              )}
              {groupedCoItems.builtinGfx942.length > 0 && (
                <optgroup label={`Built-in CDNA3 gfx942 (${groupedCoItems.builtinGfx942.length})`}>
                  {groupedCoItems.builtinGfx942.map((item) => {
                    const val = `${item.catalog_id}::${item.filename}`;
                    return (
                      <option key={val} value={val}>
                        {item.filename}
                      </option>
                    );
                  })}
                </optgroup>
              )}
              {groupedCoItems.builtinGfx950.length > 0 && (
                <optgroup label={`Built-in CDNA4 gfx950 (${groupedCoItems.builtinGfx950.length})`}>
                  {groupedCoItems.builtinGfx950.map((item) => {
                    const val = `${item.catalog_id}::${item.filename}`;
                    return (
                      <option key={val} value={val}>
                        {item.filename}
                      </option>
                    );
                  })}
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

        {moriCatalogStatus &&
          (!moriCatalogStatus.anyDispatch || !moriCatalogStatus.anyCombine) &&
          (/mori|dispatch|combine/i.test(coSearch) || /libmori/i.test(coFile)) && (
            <div className="bg-amber-50/90 border border-amber-200 rounded-md px-3 py-2 text-[11px] text-amber-900 flex items-start gap-2">
              <AlertCircle className="w-3.5 h-3.5 text-amber-600 shrink-0 mt-0.5" />
              <div>
                {isZh ? (
                  <>
                    <span className="font-semibold">当前镜像目录尚未提取到 MORI Dispatch / Combine 的 .co 二进制：</span>
                    已上传镜像中的 <span className="font-mono">libmori_pybinds_gfx942_fb.co</span> 仅包含{' '}
                    <span className="font-mono">GatherFragmentsKernel</span>；MORI{' '}
                    {moriCatalogStatus.epVariant ? `(${moriCatalogStatus.epVariant}) ` : ''}的{' '}
                    <span className="font-mono">dispatch/combine</span> 算子位于{' '}
                    <span className="font-mono">libmori_ops.so</span>（超大 fatbin）或{' '}
                    <span className="font-mono">libmori_ops_v2.so</span>（运行时 JIT 渲染编译）。请下载最新版{' '}
                    <span className="font-mono">hsim_image_ingest.py</span> 重新提取镜像（已放宽 fatbin 上限至 48MB 并支持纯 CPU{' '}
                    <span className="font-mono">hipcc --genco</span> 离线编译 MORI dispatch/combine .co）。
                  </>
                ) : (
                  <>
                    <span className="font-semibold">MORI Dispatch / Combine .co binaries not yet present in uploaded catalog:</span>{' '}
                    <span className="font-mono">libmori_pybinds_gfx942_fb.co</span> only contains{' '}
                    <span className="font-mono">GatherFragmentsKernel</span>; MORI{' '}
                    {moriCatalogStatus.epVariant ? `(${moriCatalogStatus.epVariant}) ` : ''}
                    <span className="font-mono">dispatch/combine</span> kernels live in{' '}
                    <span className="font-mono">libmori_ops.so</span> (oversized fatbin) or{' '}
                    <span className="font-mono">libmori_ops_v2.so</span> (runtime JIT). Re-run the updated{' '}
                    <span className="font-mono">hsim_image_ingest.py</span> (48 MB fatbin cap + CPU-only{' '}
                    <span className="font-mono">hipcc --genco</span> fallback for MORI dispatch/combine).
                  </>
                )}
              </div>
            </div>
          )}

        {cfg?.metadata?.available_kernels && cfg.metadata.available_kernels.length > 1 && (() => {
          const allSyms = cfg.metadata.available_kernels;
          const qSym = symbolSearch.trim().toLowerCase();
          const shownSyms = qSym ? allSyms.filter((s) => s.toLowerCase().includes(qSym)) : allSyms;
          const activeSym = selectedKernelFilter || cfg.metadata.kernel_name || '';
          const totalSyms = cfg.metadata.total_available_kernels ?? allSyms.length;
          return (
            <div className="flex flex-wrap items-center gap-2 pt-2 border-t border-slate-100">
              <label
                htmlFor="cfg-kernel-symbol-select"
                className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 whitespace-nowrap"
              >
                {isZh
                  ? `Kernel 符号 (${totalSyms} 个在 .co 内)`
                  : `Kernel Symbol (${totalSyms} in .co)`}
              </label>
              {allSyms.length > 6 && (
                <div className="relative">
                  <Search className="w-3 h-3 text-slate-400 absolute left-2 top-1/2 -translate-y-1/2" />
                  <input
                    type="search"
                    value={symbolSearch}
                    onChange={(e) => setSymbolSearch(e.target.value)}
                    placeholder={isZh ? '筛选 dispatch / combine...' : 'Filter dispatch / combine...'}
                    className="h-8 pl-6 pr-2 text-[11px] bg-slate-50 border border-slate-200 rounded-md text-slate-800 w-44 focus:outline-none focus:border-rose-700"
                  />
                </div>
              )}
              <select
                id="cfg-kernel-symbol-select"
                value={activeSym}
                onChange={(e) => handleKernelSymbolChange(e.target.value)}
                className="flex-1 min-w-[240px] h-8 px-2 text-xs font-mono bg-slate-50 border border-slate-300 rounded-md text-slate-900 focus:outline-none focus:border-rose-700"
              >
                <option value="">
                  {isZh ? '自动 (选择 .co 中最大算子)' : 'Auto (largest kernel in .co)'}
                </option>
                {activeSym && !shownSyms.includes(activeSym) && (
                  <option value={activeSym}>{activeSym}</option>
                )}
                {shownSyms.map((sym) => (
                  <option key={sym} value={sym}>
                    {sym}
                  </option>
                ))}
              </select>
            </div>
          );
        })()}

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

          {/* Loop Trip Diagnostics Strip (Explains primary vs auto-folded spin-wait / aux loops) */}
          {cfg.metadata.loop_diagnostics && cfg.metadata.loop_diagnostics.total_loops > 0 && (
            <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
              <button
                type="button"
                onClick={() => setLoopDiagOpen((v) => !v)}
                aria-expanded={loopDiagOpen}
                className="w-full px-4 py-2 bg-slate-50/70 hover:bg-slate-50 flex flex-wrap items-center justify-between gap-2 text-left transition-colors"
              >
                <div className="flex flex-wrap items-center gap-2 text-xs">
                  <HelpCircle className="w-3.5 h-3.5 text-amber-600 shrink-0" />
                  <span className="font-semibold text-slate-900">
                    {isZh ? 'HTR 循环次数识别' : 'HTR Loop Trip Resolution'}
                  </span>
                  <span className="font-mono text-[11px] text-slate-600 tabular-nums">
                    {isZh
                      ? `主循环 ${cfg.metadata.loop_diagnostics.primary_loops} 个 (×${cfg.metadata.params.loop_iters} 运行时参数) · 轮询等待 ${cfg.metadata.loop_diagnostics.spin_wait_loops} 个 (自动折叠 ×1) · 辅助循环 ${cfg.metadata.loop_diagnostics.aux_loops} 个 (×1)`
                      : `Primary ${cfg.metadata.loop_diagnostics.primary_loops} (×${cfg.metadata.params.loop_iters} runtime param) · Spin-wait ${cfg.metadata.loop_diagnostics.spin_wait_loops} (folded ×1) · Aux ${cfg.metadata.loop_diagnostics.aux_loops} (×1)`}
                  </span>
                </div>
                <span className="inline-flex items-center gap-1 text-[11px] text-slate-500">
                  {isZh ? (loopDiagOpen ? '收起说明' : '为何主循环由 Loop Iters 控制？') : loopDiagOpen ? 'Hide' : 'Why Loop Iters?'}
                  {loopDiagOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                </span>
              </button>
              {loopDiagOpen && (
                <div className="px-4 py-3 border-t border-slate-200 space-y-2.5 text-xs">
                  <p className="text-slate-700 leading-relaxed">
                    {isZh
                      ? cfg.metadata.loop_diagnostics.why_runtime_param_zh
                      : cfg.metadata.loop_diagnostics.why_runtime_param_en}
                  </p>
                  <div className="divide-y divide-slate-100 border border-slate-200 rounded-md overflow-hidden">
                    {cfg.metadata.loop_diagnostics.loops.map((lp) => (
                      <button
                        key={lp.edge_id}
                        type="button"
                        onClick={() => setSelectedBlockId(lp.latch_id)}
                        className="w-full px-3 py-1.5 text-left hover:bg-slate-50 flex flex-wrap items-center justify-between gap-2 text-[11px]"
                      >
                        <span className="font-mono text-slate-800">
                          {lp.latch_label} → {lp.header_label}
                        </span>
                        <span className="text-slate-600 flex-1 min-w-[200px]">
                          {isZh ? lp.explanation_zh : lp.explanation_en}
                        </span>
                        <span
                          className={`font-mono font-semibold tabular-nums ${
                            lp.loop_kind === 'spin_wait'
                              ? 'text-amber-700'
                              : lp.loop_kind === 'aux_loop'
                                ? 'text-slate-600'
                                : 'text-rose-700'
                          }`}
                        >
                          trip={lp.trip} ({lp.loop_kind})
                        </span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Main Split Canvas: Interactive Node-and-Arrow Graph (left) + Click-to-Inspect Details (right) */}
          <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-start">
            {/* Left: Interactive SVG CFG / HTR Flow Canvas */}
            <div className="xl:col-span-7 2xl:col-span-8 bg-white border border-slate-200 rounded-lg overflow-hidden flex flex-col">
              {/* Graph Toolbar */}
              <div className="px-4 py-2.5 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2 bg-slate-50/70">
                <div className="flex flex-wrap items-center gap-2">
                  {/* View Mode Switch: CFG Flow vs HTR Flow */}
                  <div className="inline-flex rounded border border-slate-200 bg-white p-0.5">
                    <button
                      type="button"
                      onClick={() => setGraphViewMode('cfg')}
                      className={`px-2 py-1 text-xs font-medium rounded inline-flex items-center gap-1 transition-colors ${
                        graphViewMode === 'cfg'
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <GitBranch className="w-3 h-3" />
                      {isZh ? 'CFG 控制流图' : 'CFG Flow'}
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setGraphViewMode('htr_flow');
                        setInspectorTab('htr');
                      }}
                      className={`px-2 py-1 text-xs font-medium rounded inline-flex items-center gap-1 transition-colors ${
                        graphViewMode === 'htr_flow'
                          ? 'bg-slate-900 text-white'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <Workflow className="w-3 h-3" />
                      {isZh ? 'HTR 指令流图' : 'HTR Flow'}
                    </button>
                  </div>

                  {/* Scope Filter */}
                  <div className="flex items-center gap-1">
                    {(
                      [
                        { id: 'all', label: isZh ? `全部 (${cfg.blocks.length})` : `All (${cfg.blocks.length})` },
                        {
                          id: 'primary_loop',
                          label: isZh
                            ? `主循环 (${cfg.metadata.primary_loop_blocks})`
                            : `Primary (${cfg.metadata.primary_loop_blocks})`,
                        },
                        { id: 'hot_path', label: isZh ? '热路径' : 'Hot Path' },
                      ] as const
                    ).map((f) => (
                      <button
                        key={f.id}
                        type="button"
                        onClick={() => setFilterMode(f.id)}
                        className={`px-2 py-1 text-xs font-medium rounded transition-colors ${
                          filterMode === f.id
                            ? 'bg-slate-200 text-slate-900'
                            : 'text-slate-500 hover:text-slate-900 hover:bg-slate-100'
                        }`}
                      >
                        {f.label}
                      </button>
                    ))}
                  </div>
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

              {/* Minimal Legend */}
              <div className="px-4 py-1.5 border-b border-slate-100 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-600 bg-white">
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 bg-rose-700 inline-block" />
                  {isZh ? '主循环 (×Loop Iters)' : 'Primary Loop'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 border-t-2 border-dashed border-amber-600 inline-block" />
                  {isZh ? '轮询等待 (折叠 ×1) / 条件分支' : 'Spin-Wait (×1) / Branch'}
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="w-4 h-0.5 border-t border-dashed border-slate-400 inline-block" />
                  {isZh ? '辅助循环 / 退出保护' : 'Aux Loop / Exit Guard'}
                </span>
                <span className="ml-auto text-slate-400">
                  {isZh ? '点击节点查看指令详情' : 'Click any node to inspect'}
                </span>
              </div>

              {/* Scrollable SVG Canvas */}
              <div
                ref={canvasViewportRef}
                data-testid="cfg-svg-canvas"
                className={`overflow-auto bg-slate-50/40 ${compact ? 'h-[500px]' : 'h-[580px]'}`}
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
                    const style = edgeStrokeStyle(le.edge, Boolean(isConnected), isZh);
                    const opacity = selectedBlock ? (isConnected ? 1 : 0.35) : 0.88;
                    const lbl = style.label;
                    const pillW = Math.max(54, Math.min(104, lbl.length * 6.5 + 14));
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
                        {lbl && (
                          <g transform={`translate(${le.labelX}, ${le.labelY})`}>
                            <rect
                              x={-pillW / 2}
                              y={-9}
                              width={pillW}
                              height={16}
                              rx={3}
                              fill="#ffffff"
                              fillOpacity={0.94}
                              stroke={
                                le.edge.loop_kind === 'spin_wait'
                                  ? '#fde68a'
                                  : le.edge.kind === 'loop_back'
                                    ? '#fecdd3'
                                    : '#e2e8f0'
                              }
                              strokeWidth={0.8}
                            />
                            <text
                              textAnchor="middle"
                              dominantBaseline="central"
                              fontSize="9"
                              fontFamily="ui-sans-serif, system-ui, sans-serif"
                              fontWeight={le.edge.kind === 'loop_back' ? 700 : 500}
                              fill={style.textColor}
                            >
                              {lbl}
                            </text>
                          </g>
                        )}
                      </g>
                    );
                  })}

                  {/* Human-Readable Semantic Basic-Block / HTR Stage Nodes */}
                  {layout.nodes.map((node) => {
                    const b = node.block;
                    const sem = fallbackBlockSemantics(b);
                    const isSelected = selectedBlock?.id === b.id;
                    const isComm =
                      sem.role === 'comm_put' || sem.role === 'comm_get' || sem.role === 'comm_sync';
                    const isHot = b.in_primary_loop || b.est_cycle_share_pct >= 10;

                    const fill = isSelected
                      ? '#eff6ff'
                      : sem.role === 'comm_sync'
                        ? '#fffbeb'
                        : isComm
                          ? '#f5f3ff'
                          : b.in_primary_loop
                            ? '#fff7f8'
                            : b.is_entry || b.is_exit
                              ? '#f8fafc'
                              : '#ffffff';
                    const stroke = isSelected
                      ? '#2563eb'
                      : sem.role === 'comm_sync'
                        ? '#d97706'
                        : isComm
                          ? '#7c3aed'
                          : b.in_primary_loop
                            ? '#e11d48'
                            : b.is_entry || b.is_exit
                              ? '#475569'
                              : '#cbd5e1';
                    const strokeWidth = isSelected ? 2.2 : b.in_primary_loop || isComm ? 1.5 : 1.15;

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

                    const titleText = isZh ? sem.titleZh : sem.titleEn;
                    const truncTitle =
                      titleText.length > (isZh ? 14 : 21)
                        ? `${titleText.slice(0, isZh ? 13 : 20)}…`
                        : titleText;

                    const hotLabel = cfg.l1_overlay
                      ? `${b.est_cycle_share_pct.toFixed(1)}%`
                      : `×${b.est_exec_count >= 10 ? Math.round(b.est_exec_count) : b.est_exec_count.toFixed(1)}`;

                    const blockHtrLines = htrByBlock.byBlockId.get(b.id) ?? [];
                    const subLine =
                      graphViewMode === 'htr_flow'
                        ? `${b.label} · HTR ${blockHtrLines.length > 0 ? `${blockHtrLines.length}L` : `${b.inst_count} ops`}`
                        : `${b.label} · ${b.inst_count} ${isZh ? '条指令' : 'insts'}`;

                    return (
                      <g
                        key={b.id}
                        transform={`translate(${node.x}, ${node.y})`}
                        role="button"
                        tabIndex={0}
                        aria-label={`${titleText} (${b.label}), ${b.inst_count} instructions`}
                        onClick={() => {
                          setSelectedBlockId((prev) => (prev === b.id ? '' : b.id));
                          if (graphViewMode === 'htr_flow') setInspectorTab('htr');
                        }}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedBlockId((prev) => (prev === b.id ? '' : b.id));
                          }
                        }}
                        className="cursor-pointer focus:outline-none"
                      >
                        <rect
                          x={0}
                          y={0}
                          width={node.width}
                          height={node.height}
                          rx={7}
                          fill={fill}
                          stroke={stroke}
                          strokeWidth={strokeWidth}
                        />

                        {/* Row 1: Human-Readable Semantic Title + Hotness */}
                        <text
                          x={10}
                          y={21}
                          fontSize="11.5"
                          fontFamily="ui-sans-serif, system-ui, sans-serif"
                          fontWeight={600}
                          fill={isSelected ? '#1d4ed8' : '#0f172a'}
                        >
                          {truncTitle}
                        </text>
                        <text
                          x={node.width - 10}
                          y={21}
                          textAnchor="end"
                          fontSize="10.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fontWeight={700}
                          fill={isHot ? '#be123c' : '#64748b'}
                        >
                          {hotLabel}
                        </text>

                        {/* Row 2: Quiet Block ID + Inst / HTR Count */}
                        <text
                          x={10}
                          y={40}
                          fontSize="9.5"
                          fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                          fill="#64748b"
                        >
                          {subLine.length > 26 ? `${subLine.slice(0, 25)}…` : subLine}
                        </text>
                        {(b.is_entry || b.is_exit || b.is_loop_header) && (
                          <text
                            x={node.width - 10}
                            y={40}
                            textAnchor="end"
                            fontSize="8.5"
                            fontFamily="ui-monospace, SFMono-Regular, Menlo, monospace"
                            fontWeight={600}
                            fill={b.in_primary_loop ? '#be123c' : '#64748b'}
                          >
                            {b.is_entry ? 'ENTRY' : b.is_exit ? 'EXIT' : 'LOOP'}
                          </text>
                        )}

                        {/* Thin Bottom Proportional ISA Mix Bar */}
                        <rect x={10} y={54} width={barWidth} height={4.5} rx={2} fill="#e2e8f0" />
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
                              y={54}
                              width={Math.max(1, segW)}
                              height={4.5}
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

            {/* Right: Click-to-Inspect Semantic & HTR Detail Panel */}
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
                    {isZh ? '节点详情' : 'Block Details'}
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
                    {isZh ? 'HTR 语义指令' : 'HTR Trace'} ({cfg.htr_preview.total_lines})
                  </button>
                </div>
                {selectedBlock && (
                  <button
                    type="button"
                    onClick={() => setSelectedBlockId('')}
                    className="p-1 text-slate-400 hover:text-slate-700 rounded hover:bg-slate-200/60"
                    title={isZh ? '返回执行总览' : 'Clear selection'}
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              {/* Empty Selection State: Calm Human-Readable Execution Story */}
              {!selectedBlock && inspectorTab === 'block' ? (
                <div className={`p-4 space-y-4 overflow-y-auto ${compact ? 'h-[536px]' : 'h-[616px]'}`}>
                  <div className="space-y-1">
                    <div className="text-xs font-semibold text-slate-900">
                      {isZh ? '核函数执行流程导览' : 'Kernel Execution Overview'}
                    </div>
                    <p className="text-xs text-slate-500 leading-relaxed">
                      {isZh
                        ? '点击左侧图中的任意节点（或下方任一阶段），查看这段指令具体在做什么、循环跳数来源以及逐条反汇编/HTR 语义。'
                        : 'Click any node in the graph (or any stage below) to inspect what its instructions do, its loop trip source, and decoded IR / HTR trace.'}
                    </p>
                  </div>

                  {/* Ordered clickable semantic stages */}
                  <div className="space-y-1.5">
                    {cfg.blocks.slice(0, 12).map((blk) => {
                      const sem = fallbackBlockSemantics(blk);
                      const lp = loopDiagByBlockId.get(blk.id);
                      return (
                        <button
                          key={blk.id}
                          type="button"
                          onClick={() => setSelectedBlockId(blk.id)}
                          className="w-full text-left px-3 py-2 rounded-md border border-slate-200 hover:border-blue-300 hover:bg-blue-50/30 transition-colors space-y-0.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <span className="text-xs font-semibold text-slate-900">
                              {blk.idx + 1}. {isZh ? sem.titleZh : sem.titleEn}
                            </span>
                            <span className="text-[11px] font-mono text-slate-500 tabular-nums shrink-0">
                              {blk.inst_count} ops · ×{blk.est_exec_count >= 10 ? Math.round(blk.est_exec_count) : blk.est_exec_count.toFixed(1)}
                            </span>
                          </div>
                          <div className="text-[11px] text-slate-600 line-clamp-2">
                            {isZh ? sem.summaryZh : sem.summaryEn}
                          </div>
                          {lp && (
                            <div className="text-[10px] font-mono text-amber-700 pt-0.5">
                              {isZh ? lp.explanation_zh : lp.explanation_en}
                            </div>
                          )}
                        </button>
                      );
                    })}
                    {cfg.blocks.length > 12 && (
                      <div className="text-[11px] text-slate-400 text-center pt-1">
                        {isZh
                          ? `共 ${cfg.blocks.length} 个基本块，可直接点击左侧画布中的节点查看`
                          : `${cfg.blocks.length} total blocks — click any node on the canvas to inspect`}
                      </div>
                    )}
                  </div>
                </div>
              ) : inspectorTab === 'block' && selectedBlock ? (
                <div className={`p-4 space-y-4 overflow-y-auto ${compact ? 'h-[536px]' : 'h-[616px]'}`}>
                  {/* Plain-language "What This Block Does" Box */}
                  {(() => {
                    const sem = fallbackBlockSemantics(selectedBlock);
                    const lp = loopDiagByBlockId.get(selectedBlock.id);
                    return (
                      <div className="space-y-2 pb-3 border-b border-slate-100">
                        <div className="flex items-start justify-between gap-2">
                          <div>
                            <h4 className="text-sm font-semibold text-slate-900">
                              {isZh ? sem.titleZh : sem.titleEn}
                            </h4>
                            <div className="text-[11px] font-mono text-slate-500 mt-0.5">
                              {selectedBlock.label} (#{selectedBlock.idx}) · {selectedBlock.start_pc}..{selectedBlock.end_pc}
                            </div>
                          </div>
                          <span className="text-xs font-mono font-semibold text-rose-700 tabular-nums shrink-0">
                            {selectedBlock.est_cycle_share_pct.toFixed(1)}%
                          </span>
                        </div>

                        <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200 text-xs text-slate-700 leading-relaxed">
                          <span className="font-semibold text-slate-900">
                            {isZh ? '这段指令在做什么：' : 'What this block does: '}
                          </span>
                          {isZh ? sem.summaryZh : sem.summaryEn}
                        </div>

                        {lp && (
                          <div className="p-2 rounded-md bg-amber-50/70 border border-amber-200 text-[11px] text-amber-900">
                            {isZh ? lp.explanation_zh : lp.explanation_en}
                          </div>
                        )}

                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono text-slate-600 tabular-nums">
                          <span>{selectedBlock.inst_count} insts</span>
                          <span>
                            exec ×
                            {selectedBlock.est_exec_count >= 10
                              ? Math.round(selectedBlock.est_exec_count)
                              : selectedBlock.est_exec_count.toFixed(1)}
                          </span>
                          {cfg.l1_overlay && <span>~{selectedBlock.est_cycles.toLocaleString()} cyc</span>}
                          <span>
                            term: {selectedBlock.terminator.kind}
                            {selectedBlock.terminator.target_label ? ` → ${selectedBlock.terminator.target_label}` : ''}
                            {selectedBlock.terminator.trip > 0 ? ` (trip=${selectedBlock.terminator.trip})` : ''}
                          </span>
                        </div>
                      </div>
                    );
                  })()}

                  {/* Predecessors & Successors Navigation */}
                  <div className="grid grid-cols-2 gap-3">
                    <div className="space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-500 flex items-center gap-1">
                        <ArrowUpLeft className="w-3 h-3" />
                        {isZh ? '前驱节点' : 'Incoming'} ({incomingEdges.length})
                      </div>
                      {incomingEdges.length === 0 ? (
                        <div className="text-[11px] text-slate-400 font-mono">{isZh ? '入口（无）' : 'Entry (none)'}</div>
                      ) : (
                        <div className="space-y-1">
                          {incomingEdges.map((e) => {
                            const srcB = blockById.get(e.src);
                            const srcSem = srcB ? fallbackBlockSemantics(srcB) : null;
                            return (
                              <button
                                key={e.id}
                                type="button"
                                onClick={() => setSelectedBlockId(e.src)}
                                className="w-full text-left px-2 py-1 rounded border border-slate-200 hover:border-blue-300 hover:bg-blue-50/40 text-[11px] flex items-center justify-between gap-1"
                              >
                                <span className="text-slate-900 truncate">
                                  {srcSem ? (isZh ? srcSem.titleZh : srcSem.titleEn) : e.src}
                                </span>
                                <span className="font-mono text-[10px] text-slate-500 shrink-0">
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
                        {isZh ? '后继节点' : 'Outgoing'} ({outgoingEdges.length})
                      </div>
                      {outgoingEdges.length === 0 ? (
                        <div className="text-[11px] text-slate-400 font-mono">{isZh ? '退出（无）' : 'Exit (none)'}</div>
                      ) : (
                        <div className="space-y-1">
                          {outgoingEdges.map((e) => {
                            const dstB = blockById.get(e.dst);
                            const dstSem = dstB ? fallbackBlockSemantics(dstB) : null;
                            return (
                              <button
                                key={e.id}
                                type="button"
                                onClick={() => setSelectedBlockId(e.dst)}
                                className="w-full text-left px-2 py-1 rounded border border-slate-200 hover:border-blue-300 hover:bg-blue-50/40 text-[11px] flex items-center justify-between gap-1"
                              >
                                <span className="text-slate-900 truncate">
                                  {dstSem ? (isZh ? dstSem.titleZh : dstSem.titleEn) : e.dst}
                                </span>
                                <span className="font-mono text-[10px] text-slate-500 shrink-0">
                                  {e.label || e.kind}
                                </span>
                              </button>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Decoded IR Instructions Table with Human-Readable Gloss */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                        {isZh ? '反汇编指令与语义说明' : 'Decoded Instructions & Meaning'}
                      </span>
                      {selectedBlock.ops_truncated && (
                        <span className="text-[10px] font-mono text-slate-400">
                          {selectedBlock.sample_ops.length} / {selectedBlock.inst_count}
                        </span>
                      )}
                    </div>
                    <div className="border border-slate-200 rounded-md overflow-hidden">
                      <div className="max-h-64 overflow-y-auto">
                        <table className="w-full text-[11px]">
                          <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                            <tr>
                              <th className="text-left px-2 py-1.5 font-medium font-mono">Op</th>
                              <th className="text-left px-2 py-1.5 font-medium">
                                {isZh ? '作用说明' : 'Meaning'}
                              </th>
                              <th className="text-left px-2 py-1.5 font-medium font-mono">
                                {isZh ? '操作数' : 'Operands'}
                              </th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {selectedBlock.sample_ops.map((op, i) => {
                              const g = glossIrOp(op.op, op.group);
                              return (
                                <tr key={`${op.pc}-${i}`} className="hover:bg-slate-50/80">
                                  <td
                                    className={`px-2 py-1 font-mono whitespace-nowrap ${
                                      OP_TEXT_CLASS[op.group] ?? 'text-slate-800'
                                    }`}
                                  >
                                    {op.op}
                                  </td>
                                  <td className="px-2 py-1 text-slate-600 whitespace-nowrap">
                                    {isZh ? g.zh : g.en}
                                  </td>
                                  <td className="px-2 py-1 font-mono text-slate-500 break-all text-[10px]">
                                    {op.detail}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                /* HTR Annotated View + Collapsible Raw .htr Trace */
                <div className={`p-4 flex flex-col gap-3 overflow-y-auto ${compact ? 'h-[536px]' : 'h-[616px]'}`}>
                  {selectedBlock ? (
                    (() => {
                      const sem = fallbackBlockSemantics(selectedBlock);
                      const lines = htrByBlock.byBlockId.get(selectedBlock.id) ?? [];
                      return (
                        <div className="space-y-2.5">
                          <div className="p-2.5 rounded-md bg-slate-50 border border-slate-200 space-y-1">
                            <div className="flex items-center justify-between gap-2">
                              <span className="text-xs font-semibold text-slate-900">
                                {isZh ? sem.titleZh : sem.titleEn}
                              </span>
                              <span className="text-[11px] font-mono text-slate-500">
                                {selectedBlock.label} · {lines.length} HTR lines
                              </span>
                            </div>
                            <p className="text-xs text-slate-600 leading-relaxed">
                              {isZh ? sem.summaryZh : sem.summaryEn}
                            </p>
                          </div>

                          {lines.length > 0 ? (
                            <div className="border border-slate-200 rounded-md overflow-hidden">
                              <div className="max-h-72 overflow-y-auto">
                                <table className="w-full text-[11px]">
                                  <thead className="bg-slate-50 text-slate-500 sticky top-0 border-b border-slate-200">
                                    <tr>
                                      <th className="text-left px-2 py-1.5 font-mono font-medium">HTR</th>
                                      <th className="text-left px-2 py-1.5 font-medium">
                                        {isZh ? '人类可读语义' : 'What it does'}
                                      </th>
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-slate-100">
                                    {lines.slice(0, 80).map((ln) => (
                                      <tr key={ln.lineNo} className="hover:bg-slate-50/70">
                                        <td
                                          className={`px-2 py-1 font-mono text-[10.5px] whitespace-nowrap ${
                                            ln.isComm
                                              ? 'text-violet-700 font-semibold'
                                              : ln.isControl
                                                ? 'text-rose-700 font-semibold'
                                                : 'text-slate-800'
                                          }`}
                                        >
                                          {ln.raw.length > 34 ? `${ln.raw.slice(0, 33)}…` : ln.raw}
                                        </td>
                                        <td className="px-2 py-1 text-slate-600">
                                          {isZh ? ln.glossZh : ln.glossEn}
                                        </td>
                                      </tr>
                                    ))}
                                  </tbody>
                                </table>
                              </div>
                            </div>
                          ) : (
                            <div className="text-xs text-slate-500 p-2 border border-slate-200 rounded bg-slate-50/50">
                              {isZh
                                ? '该基本块在截断预览范围之外或已被折叠，可展开下方完整 .htr 查看。'
                                : 'This block falls outside the preview slice or was folded; expand raw .htr below.'}
                            </div>
                          )}
                        </div>
                      );
                    })()
                  ) : (
                    <div className="p-3 rounded-md bg-slate-50 border border-slate-200 text-xs text-slate-600 leading-relaxed">
                      {isZh
                        ? '点击左侧图中的任意基本块节点，即可逐行对照查看该块生成的 .htr 指令及其通俗中文解释。'
                        : 'Click any block node on the left to inspect its generated .htr instructions with plain-language explanations.'}
                    </div>
                  )}

                  {/* Collapsible Full Raw .htr Trace (for power users) */}
                  <div className="border border-slate-200 rounded-md overflow-hidden mt-auto">
                    <div className="px-3 py-2 bg-slate-50 flex items-center justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setRawHtrOpen((v) => !v)}
                        className="flex items-center gap-1.5 text-xs font-medium text-slate-700 hover:text-slate-900"
                      >
                        {rawHtrOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
                        <span>
                          {isZh ? '原始 cfg_trace.htr 文本（高级）' : 'Raw cfg_trace.htr (Power User)'} (
                          {cfg.htr_preview.total_lines})
                        </span>
                      </button>
                      <button
                        type="button"
                        onClick={handleCopyHtr}
                        className="h-6 px-2 inline-flex items-center gap-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-100 rounded"
                      >
                        {copiedHtr ? <Check className="w-3 h-3 text-emerald-700" /> : <Copy className="w-3 h-3" />}
                        {copiedHtr ? 'Copied' : 'Copy'}
                      </button>
                    </div>
                    {rawHtrOpen && (
                      <pre className="max-h-56 p-3 text-[11px] font-mono text-slate-800 bg-white border-t border-slate-200 overflow-auto leading-relaxed">
                        {cfg.htr_preview.lines.join('\n')}
                        {cfg.htr_preview.truncated
                          ? `\n... (${cfg.htr_preview.total_lines - cfg.htr_preview.lines.length} more lines in cfg_trace.htr)`
                          : ''}
                      </pre>
                    )}
                  </div>

                  {response?.artifacts && response.artifacts.length > 0 && onInspectArtifact && (
                    <div className="flex flex-wrap items-center gap-2">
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

          {/* Collapsible Reproducible CLI Bar (hidden by default for clean UI, 1-click for power users) */}
          {response?.cli_command && (
            <div className="border border-slate-200 rounded-lg overflow-hidden bg-white">
              <button
                type="button"
                onClick={() => setCliOpen((v) => !v)}
                className="w-full px-3.5 py-2 flex items-center justify-between text-xs text-slate-600 hover:bg-slate-50"
              >
                <span className="inline-flex items-center gap-1.5 font-medium">
                  <Terminal className="w-3.5 h-3.5 text-slate-500" />
                  {isZh ? '可复现命令行 (Power User CLI)' : 'Reproducible CLI Command (Power User)'}
                </span>
                {cliOpen ? <ChevronUp className="w-3.5 h-3.5" /> : <ChevronDown className="w-3.5 h-3.5" />}
              </button>
              {cliOpen && (
                <div className="bg-slate-900 text-slate-100 px-3.5 py-2 flex items-center justify-between gap-3">
                  <code className="text-xs font-mono text-slate-100 truncate select-all">
                    {response.cli_command}
                  </code>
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
