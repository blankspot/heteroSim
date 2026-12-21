import React, { useEffect, useState } from 'react';
import {
  ArrowDown,
  ArrowRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Cpu,
  GitBranch,
  Layers,
  Network,
  Play,
  Server,
  SlidersHorizontal,
  Terminal,
} from 'lucide-react';
import type { CatalogResponse, ImageCatalogSummary, SimulationRequest, SimulationRunPayload } from '../types';
import { formatOrchestratorCli } from '../utils/cliCodec';

export type ArchitectureLayerKey = 'l4' | 'l3' | 'l2' | 'l1' | 'io_cosim';

interface StackArchitectureViewProps {
  catalog: CatalogResponse;
  simConfig: SimulationRequest;
  latestRun: SimulationRunPayload | null;
  simLoading: boolean;
  onRunQuickSim: () => void;
  onNavigateTab: (
    tab: 'simulator' | 'results' | 'layers' | 'io_modeling' | 'compare' | 'alignment' | 'catalog',
    opts?: { standaloneLayer?: 'l1' | 'l2' | 'l3' | 'l4' }
  ) => void;
}

interface LayerSpec {
  id: ArchitectureLayerKey;
  index: string;
  tierTag: string;
  title: string;
  subtitle: string;
  modulePath: string;
  summary: string;
  inputs: string[];
  mechanisms: Array<{ name: string; detail: string }>;
  outputs: string[];
  fastMode: string;
  cycleMode: string;
  handoffLabel?: string;
  cliExamples: Array<{ label: string; cmd: string }>;
  primaryActionLabel: string;
  secondaryActionLabel: string;
}

const STACK_LAYERS: LayerSpec[] = [
  {
    id: 'l4',
    index: '01',
    tierTag: 'Layer 4 · Business & Serving',
    title: 'Inference Serving & Request Scheduler',
    subtitle: 'Traffic, Prefill/Decode Batching, KV Block Pool & SLOs',
    modulePath: 'modules/serving/',
    summary:
      'Models real inference service behavior from user traffic down to per-step GPU batching. Answers business KPIs: TTFT P50/P99, ITL, Interactivity (tok/s/user), Throughput per GPU, Preemptions, and SLO-compliant Goodput.',
    inputs: [
      'Workload traffic: ISL/OSL buckets, closed-loop concurrency or open-loop QPS, prefix cache hit rate',
      'Serving policy: Colocated vs. Prefill/Decode (PD) disaggregated topology, MTP speculative tokens',
      'FrameworkBundle from L3 (HBM/KV capacity & execution DAG) + OperatorOracle step latencies from L2',
    ],
    mechanisms: [
      {
        name: 'Continuous & Chunked-Prefill Scheduler',
        detail: 'Decides per-step batch composition (prefill chunks, decode tokens, mixed steps) and enforces max_running_requests.',
      },
      {
        name: 'KV Block Pool & Preemption',
        detail: 'Tracks real HBM KV block occupancy, prefix reuse, and watermark-triggered recompute/preemption under load.',
      },
      {
        name: 'PD Disaggregation & Host Overhead',
        detail: 'Models layer-pipelined or bulk RDMA KV transfer between prefill and decode pools plus HIP-Graph host launch overhead.',
      },
    ],
    outputs: [
      'ServingMetricsReport (JSON): TTFT/ITL percentiles, Interactivity, Tot/GPU, Comm%, KV%, Preemptions',
      'SLO Pass/Fail Goodput frontier and optional public InferenceX reference comparison',
    ],
    fastMode:
      'SteadyStateServingModel: sub-second mean-field steady-state solver for rapid multi-concurrency and multi-bucket parameter sweeps.',
    cycleMode:
      'SingleNodeServingDES: event-driven discrete-event simulator stepping request arrivals, queue waits, KV allocations, and per-iteration batches.',
    handoffLabel: 'Queries per-step operator cost via OperatorOracle · consumes FrameworkBundle',
    cliExamples: [
      {
        label: 'Standalone L4 DES Serving Sweep',
        cmd: 'python3 -m modules.serving.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode cycle --concurrencies 9,17,28',
      },
      {
        label: 'End-to-End 4-Layer Orchestrator',
        cmd: 'python3 -m orchestrator run --profile inferencex_dsr1_mi300x_sglang_v0519 --serving-mode cycle --kernel-mode fast',
      },
    ],
    primaryActionLabel: 'Configure in E2E Simulator',
    secondaryActionLabel: 'Open L4 Serving Sandbox',
  },
  {
    id: 'l3',
    index: '02',
    tierTag: 'Layer 3 · Inference Framework',
    title: 'Framework Graph, HBM Budget & Launch Parser',
    subtitle: 'SGLang / vLLM AST, Docker Image Catalog & Operator DAG',
    modulePath: 'modules/framework_graph/',
    summary:
      'Translates a serving framework (SGLang or vLLM), model architecture (Dense / MoE / MLA / MTP), and parallelism (TP/EP/DP) into an exact per-layer operator DAG, HBM memory budget, and HIP-Graph capture plan.',
    inputs: [
      'Public profile, custom framework overrides, launch command (--launch-cmd), or uploaded Docker image catalog',
      'Model config (hidden_dim, MoE experts, MLA latent dim, FP8/INT4/BF16 precision & KV dtype)',
      'Hardware memory spec (HBM capacity, GPU count, TP/EP/DP parallelism)',
    ],
    mechanisms: [
      {
        name: 'AST / CLI & Container Extraction',
        detail: 'Parses SGLang/vLLM flags, ATOM/TileLang operator dispatch, and real container kernel catalogs (hsim_image_ingest.py).',
      },
      {
        name: 'HBM & KV Capacity Solver',
        detail: 'Partitions GPU HBM into model weights, activations/workspace, CUDA/HIP graph headroom, and usable KV cache blocks.',
      },
      {
        name: 'Execution DAG & Piecewise HIP-Graph',
        detail: 'Synthesizes Prefill/Decode operator graphs, MoE dispatch/combine boundaries, and captured vs. eager graph segments.',
      },
    ],
    outputs: [
      'FrameworkBundle (JSON): normalized model, parallelism, HBM budget, operator graph, and backend routing metadata',
      'Visual PyTorch/Operator DAG and Piecewise HIP-Graph breakdown',
    ],
    fastMode:
      'Calibrated profile + HuggingFace config rule synthesis generating the full FrameworkBundle and HBM budget in milliseconds.',
    cycleMode:
      'Strict launch CLI/AST extraction, optional container rootfs/Docker probe, and PyTorch Dry-Run trace ingestion.',
    handoffLabel: 'Hands off FrameworkBundle (JSON) to L2 Kernel ISA & L4 Serving',
    cliExamples: [
      {
        label: 'Standalone L3 Framework Bundle Extraction',
        cmd: 'python3 -m modules.framework_graph.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
      },
      {
        label: 'Offline Docker Image Catalog Ingest (CPU-only)',
        cmd: 'python3 tools/hsim_image_ingest.py image-ingest --image lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915 --arch gfx942 --out catalog.tar.gz',
      },
    ],
    primaryActionLabel: 'Inspect Profiles & Image Catalogs',
    secondaryActionLabel: 'Open L3 Framework Sandbox',
  },
  {
    id: 'l2',
    index: '03',
    tierTag: 'Layer 2 · Kernel ISA & Comm IR',
    title: 'Operator Cost Oracle, .co CFG & L2-IO Planner',
    subtitle: 'AMDGPU .co Disassembly, S3 Comm IR & Collective Algorithms',
    modulePath: 'modules/kernel_isa/',
    summary:
      'Bridges high-level tensor operators to GPU machine code and network flows. Disassembles real AMDGPU .co / HSACO binaries into Basic-Block CFGs, annotates device-initiated communication primitives (S3 Comm IR), and plans AllReduce/AllToAll/KV collective phases.',
    inputs: [
      'Per-operator tensor shapes (M, N, K, active tokens, KV length) & selected backend (AITER / MORI / ATOM / TileLang / RCCL)',
      'Real precompiled AMDGPU .co / .hip_fatbin binaries (gfx942 / gfx950) and HSACO metadata',
      'SystemTopology & collective request (AllReduce, AllToAll, PD KV transfer)',
    ],
    mechanisms: [
      {
        name: 'Binary .co Disassembler & CFG Builder',
        detail: 'Decodes CDNA3/4 machine instructions (MFMA, VMEM, LDS, WAITCNT, BARRIER, CBR) into loop-annotated basic blocks.',
      },
      {
        name: 'S3 Communication IR Annotation',
        detail: 'Overlays structured comm semantics (put, put_signal, get, wait_until, quiet, fence) onto CFG blocks and folds spin-wait loops.',
      },
      {
        name: 'L2-IO Collective Planner & Multi-Objective Autotune',
        detail: 'Generates Ring / Tree / RHD / OneShot / TwoShot / SHARP phase schedules and builds compact .htr instruction traces for L1.',
      },
    ],
    outputs: [
      'OperatorOracle latency/bandwidth breakdown (KernelCostReport) back to L4 Serving',
      'Compact .htr CFG/Comm instruction trace (TraceJob) + FabricMessageStream down to L1 C++ Engine',
    ],
    fastMode:
      'Calibrated Roofline + Wave/DVFS + QuickReduce/MORI analytic models with ATOM/TileLang backend traits.',
    cycleMode:
      'Real .co CFG disassembly, two-point loop differential tracing (.htr), and direct invocation of the L1 C++ microarch simulator.',
    handoffLabel: 'Emits TraceJob (.htr) & FabricMessageStream into L1 C++ Microarch',
    cliExamples: [
      {
        label: 'Standalone L2 Operator Oracle',
        cmd: 'python3 -m modules.kernel_isa.cli --profile inferencex_dsr1_mi300x_sglang_v0519 --mode fast',
      },
      {
        label: 'L2-IO Collective Evaluation',
        cmd: 'python3 -m modules.kernel_isa.io_cli --arch mi300x --collective allreduce --bytes 16777216 --algo autotune',
      },
      {
        label: 'Extract CFG & S3 Comm IR from .co Binary',
        cmd: 'python3 -m modules.kernel_isa.src.cfg_inspector --co all_reduce.co --json',
      },
    ],
    primaryActionLabel: 'Open L2 Kernel & CFG Sandbox',
    secondaryActionLabel: 'Open Scale-Up IO Co-Sim',
  },
  {
    id: 'l1',
    index: '04',
    tierTag: 'Layer 1 · GPU Silicon & Fabric',
    title: 'CDNA3/4 Microarchitecture & Interconnect Engine',
    subtitle: 'C++17 Cycle-Level CU Pipeline, Cache/HBM, SDMA & NUNA Fabric',
    modulePath: 'modules/microarch/',
    summary:
      'The physical hardware foundation written in C++17 (heterosim_cpu). Simulates GPU Compute Units, wave scoreboards, VGPR 4-bank conflicts, L1/L2/HBM memory hierarchy, multi-IOD NUNA routing, 4-stage SDMA engines, xGMI/NVLink switches, and RDMA DCQCN/PFC congestion.',
    inputs: [
      'TraceJob (.htr) instruction stream with compute, remote LD/ST, causal signals, tickets, and fences',
      'SystemTopology & hardware preset (MI300X 4-IOD, MI355X 2-IOD, NVLink-class switch, or custom GPU/IO spec)',
      'Calibration data (calibration.json & calibration_io.json with provenance tracking)',
    ],
    mechanisms: [
      {
        name: 'CU Pipeline, VGPR Bank & SIMT Divergence',
        detail: 'Models wavefront scheduling, MFMA/VALU/SALU issue pipelines, VGPR 4-bank conflicts, SQC instruction cache, and scoreboard stalls.',
      },
      {
        name: 'Memory Hierarchy, Coherence & NUNA Multi-IOD',
        detail: 'Simulates per-XCD L2 slices, dirty writeback fences, MESI/MOESI directory probe filters, and cross-IOD NUNA hop latency.',
      },
      {
        name: 'Unified Fabric, 4-Stage SDMA & QoS VC Isolation',
        detail: 'Runs shared-clock fabric feedback (--fabric-feedback), 4-stage SDMA offload, virtual-channel QoS isolation, and DCQCN/PFC flow control.',
      },
    ],
    outputs: [
      'MicroarchMetrics: Cycles, Wall µs, IPC, Stall Breakdown, L1/L2/HBM hits, Remote Reqs & Fabric Queue telemetry',
      'Perfetto timeline traces & ASTRA-sim 3.0 device-initiated tracks',
    ],
    fastMode:
      'Calibrated fast C++ / analytical path (--fidelity fast) aligned against microbenchmark calibration.json.',
    cycleMode:
      'Strict cycle-accurate C++17 engine (--fidelity cycle --fabric-feedback) with VGPR 4-bank, FR-FCFS HBM, causal signals, and packet fabric.',
    handoffLabel: 'Feeds calibrated kernel cycles & fabric stalls back up to L2 & L4',
    cliExamples: [
      {
        label: 'Run C++ Microarch Cycle Simulation',
        cmd: 'python3 -m modules.microarch.cli --arch mi300x-hf --workload moe-decode --mode cycle',
      },
      {
        label: 'Run Unified IO Validation & DSE Suite',
        cmd: 'python3 tools/io_suite.py all',
      },
    ],
    primaryActionLabel: 'Open L1 Microarch Sandbox',
    secondaryActionLabel: 'Open Scale-Up IO Co-Sim',
  },
  {
    id: 'io_cosim',
    index: 'IO',
    tierTag: 'Cross-Layer · L2 Comm IR ↔ L1 Fabric',
    title: 'Scale-Up Instruction-Level IO Co-Simulation (S0–S7)',
    subtitle: 'Persistent MegaMoE, MORI-EP, NUNA 4-IOD, SDMA vs. LSA & Shadow Sync',
    modulePath: 'modules/kernel_isa/src/io_modeling_studio.py · tools/io_suite.py',
    summary:
      'Dedicated cross-layer workbench coupling L2 device-initiated communication kernels (AITER MegaMoE, MORI-EP, Custom/Quick All-Reduce) directly to the L1 unified scale-up fabric graph — available in both fast Analytic S4–S7 mode and real C++ heterosim_cpu execution.',
    inputs: [
      'Scale-Up hardware topology (MI355X 2-IOD xGMI, MI300X 4-IOD xGMI3, or 8-GPU NVLink-class single-hop switch)',
      'Kernel path & transport (LSA CU load/store, SDMA engine offload, or GDA NIC direct)',
      'MoE token routing skew (Hot Experts / Zipf / EPLB), NUNA port hash, and background KV transfer load',
    ],
    mechanisms: [
      {
        name: 'Persistent Dynamic Tiles & Write-Through Sync',
        detail: 'Models ticket/tile claiming, thread-0 flag polling, and sc0 write-through stores that avoid ~6 µs full-device L2 dirty writebacks.',
      },
      {
        name: 'Routing Incast, NUNA Dispersion & KV Interference',
        detail: 'Quantifies 6-way stalls: wait_vmcnt, wait_flag_spin, wait_release_ack, wait_hbm, wait_inter_iod, and wait_credit under QoS VC isolation.',
      },
      {
        name: '10-Check C++ Mechanism Verification & Trace Export',
        detail: 'Runs automated C++ heterosim_cpu sanity checks and exports interactive Perfetto JSON & ASTRA-sim 3.0 execution timelines.',
      },
    ],
    outputs: [
      '6-way Stall Breakdown (µs), Compute-Comm Overlap%, Rank Incast, NUNA Dispersion & C++ telemetry',
      'Downloadable Perfetto JSON and ASTRA-sim 3.0 tracks',
    ],
    fastMode:
      'Analytic S4–S7 Co-Sim: instant exploration of routing skew, EPLB, NUNA port hashing, and SDMA/LSA crossover.',
    cycleMode:
      'C++ Microarch (heterosim_cpu): compiles comm .htr traces and executes real causal signals, fences, tickets, and fabric queues.',
    cliExamples: [
      {
        label: 'Run Full IO Validation & DSE Suite (M0 + 10 C++ checks + DSE)',
        cmd: 'python3 tools/io_suite.py all',
      },
      {
        label: 'Calibrate Scale-Up Microbenchmarks (B1–B7)',
        cmd: 'python3 tools/calibrate_io.py --scaleup-template /tmp/scaleup_b1_b7.json',
      },
    ],
    primaryActionLabel: 'Open Scale-Up IO Co-Sim',
    secondaryActionLabel: 'Inspect S0 Image Inventory',
  },
];

const WORKFLOW_STEPS = [
  {
    num: '1',
    title: 'Define Inference Workload',
    desc: 'Select model, GPU cluster, ISL/OSL buckets & SLO targets',
    actionLabel: 'Open Simulator',
    targetTab: 'simulator' as const,
  },
  {
    num: '2',
    title: 'Run 4-Layer Simulation',
    desc: 'Pick Fast + DES or Cycle .co fidelity and sweep concurrency',
    actionLabel: 'Quick Run Now',
    targetTab: 'run' as const,
  },
  {
    num: '3',
    title: 'Drill Down (L4 → L1)',
    desc: 'Inspect Serving queues, Framework DAG, .co CFG or C++ stalls',
    actionLabel: 'Layer Sandbox',
    targetTab: 'layers' as const,
  },
  {
    num: '4',
    title: 'IO Co-Sim & Validation',
    desc: 'Analyze MegaMoE/NUNA/SDMA IO or run 8-Axis alignment',
    actionLabel: 'Scale-Up IO',
    targetTab: 'io_modeling' as const,
  },
];

export const StackArchitectureView: React.FC<StackArchitectureViewProps> = ({
  catalog,
  simConfig,
  latestRun,
  simLoading,
  onRunQuickSim,
  onNavigateTab,
}) => {
  const [selectedLayer, setSelectedLayer] = useState<ArchitectureLayerKey>('l4');
  const [cliExpanded, setCliExpanded] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [imageCatalogs, setImageCatalogs] = useState<ImageCatalogSummary[]>([]);

  useEffect(() => {
    let active = true;
    fetch('/api/image-catalogs')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (active && d && Array.isArray(d.catalogs)) {
          setImageCatalogs(d.catalogs);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);

  const layer = STACK_LAYERS.find((l) => l.id === selectedLayer) ?? STACK_LAYERS[0];
  const currentOrchestratorCli = formatOrchestratorCli(simConfig);

  const handleCopy = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text).then(() => {
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey((prev) => (prev === key ? null : prev)), 1500);
    });
  };

  const handlePrimaryLayerAction = (id: ArchitectureLayerKey) => {
    if (id === 'l4') onNavigateTab('simulator');
    else if (id === 'l3') onNavigateTab('catalog');
    else if (id === 'l2') onNavigateTab('layers', { standaloneLayer: 'l2' });
    else if (id === 'l1') onNavigateTab('layers', { standaloneLayer: 'l1' });
    else onNavigateTab('io_modeling');
  };

  const handleSecondaryLayerAction = (id: ArchitectureLayerKey) => {
    if (id === 'l4') onNavigateTab('layers', { standaloneLayer: 'l4' });
    else if (id === 'l3') onNavigateTab('layers', { standaloneLayer: 'l3' });
    else if (id === 'l2') onNavigateTab('io_modeling');
    else if (id === 'l1') onNavigateTab('io_modeling');
    else onNavigateTab('catalog');
  };

  const activeLayerModeLabel = (id: ArchitectureLayerKey): string => {
    if (id === 'l4') return `Active: ${simConfig.modes.serving}`;
    if (id === 'l3') return `Active: ${simConfig.modes.framework_graph}`;
    if (id === 'l2') return `Active: ${simConfig.modes.kernel_isa}`;
    if (id === 'l1') {
      return simConfig.modes.kernel_isa === 'fast'
        ? 'Active: analytic'
        : `Active: ${simConfig.modes.microarch}`;
    }
    return 'Analytic / C++ heterosim_cpu';
  };

  return (
    <div className="space-y-6">
      {/* Hero Orientation Banner + 4-Step Guided Usage Strip */}
      <section className="bg-white border border-slate-200 rounded-lg p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4">
          <div className="space-y-1.5 max-w-3xl">
            <div className="text-xs font-medium text-slate-500">
              Top-Down Simulation Architecture · Business Workload to GPU Silicon
            </div>
            <h2 className="text-xl font-bold tracking-tight text-slate-900">
              How HeteroSim-GPU Models End-to-End LLM Inference
            </h2>
            <p className="text-sm text-slate-600 leading-relaxed">
              Follow the stack top-down from serving traffic and SLOs (Layer 4) through framework execution graphs (Layer 3), real AMDGPU kernel ISA and communication IR (Layer 2), down to the C++17 GPU microarchitecture and interconnect fabric (Layer 1). Click any layer below to inspect its mechanism or jump straight into simulation.
            </p>
          </div>
          <div className="flex items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => onNavigateTab('simulator')}
              className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 rounded-md transition-colors whitespace-nowrap"
            >
              <SlidersHorizontal className="w-3.5 h-3.5" />
              Configure Simulator
            </button>
            <button
              type="button"
              disabled={simLoading}
              onClick={onRunQuickSim}
              className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 disabled:opacity-50 rounded-md transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {simLoading ? 'Running Simulation...' : 'Run 4-Layer Simulation'}
            </button>
          </div>
        </div>

        {/* 4-Step Workflow Guide */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 pt-4 border-t border-slate-100">
          {WORKFLOW_STEPS.map((step) => (
            <button
              key={step.num}
              type="button"
              onClick={() => {
                if (step.targetTab === 'run') onRunQuickSim();
                else if (step.targetTab === 'layers') onNavigateTab('layers', { standaloneLayer: 'l4' });
                else onNavigateTab(step.targetTab);
              }}
              className="text-left p-3.5 rounded-md border border-slate-200 hover:border-slate-400 hover:bg-slate-50/70 transition-colors flex flex-col justify-between gap-2.5 group"
            >
              <div className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono font-semibold text-slate-400">Step {step.num}</span>
                  <ArrowRight className="w-3.5 h-3.5 text-slate-400 group-hover:text-slate-900 group-hover:translate-x-0.5 transition-transform" />
                </div>
                <div className="text-sm font-semibold text-slate-900">{step.title}</div>
                <div className="text-xs text-slate-600 leading-snug">{step.desc}</div>
              </div>
              <div className="text-xs font-medium text-slate-900 pt-1">
                {step.actionLabel}
              </div>
            </button>
          ))}
        </div>
      </section>

      {/* Main Interactive Top-Down Architecture Explorer (Left: Stack Map, Right: Mechanism Inspector) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 5 Columns: Top-Down Vertical Stack Diagram */}
        <section
          aria-label="Top-down simulation stack"
          className="xl:col-span-5 bg-white border border-slate-200 rounded-lg p-5 space-y-2.5"
        >
          <div className="flex items-center justify-between pb-2 border-b border-slate-100">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Top-Down Architecture Map
              </h3>
              <p className="text-xs text-slate-500 mt-0.5">
                Select a layer to inspect inputs, internal logic &amp; contracts
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500">L4 → L1</span>
          </div>

          <div className="space-y-1">
            {STACK_LAYERS.slice(0, 4).map((item, idx) => {
              const active = selectedLayer === item.id;
              const Icon =
                item.id === 'l4'
                  ? Server
                  : item.id === 'l3'
                    ? GitBranch
                    : item.id === 'l2'
                      ? Layers
                      : Cpu;
              return (
                <React.Fragment key={item.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedLayer(item.id)}
                    className={`w-full text-left p-3.5 rounded-md border transition-colors ${
                      active
                        ? 'bg-slate-900 text-white border-slate-900'
                        : 'bg-white text-slate-900 border-slate-200 hover:border-slate-400 hover:bg-slate-50'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex items-center gap-2 min-w-0">
                        <Icon
                          className={`w-4 h-4 shrink-0 ${
                            active ? 'text-rose-300' : 'text-slate-500'
                          }`}
                        />
                        <span
                          className={`text-xs font-mono ${
                            active ? 'text-slate-300' : 'text-slate-500'
                          }`}
                        >
                          {item.tierTag}
                        </span>
                      </div>
                      <span
                        className={`text-[11px] font-mono shrink-0 ${
                          active ? 'text-slate-300' : 'text-slate-500'
                        }`}
                      >
                        {activeLayerModeLabel(item.id)}
                      </span>
                    </div>
                    <div className="text-sm font-semibold mt-1">{item.title}</div>
                    <div
                      className={`text-xs mt-0.5 ${
                        active ? 'text-slate-300' : 'text-slate-600'
                      }`}
                    >
                      {item.subtitle}
                    </div>
                  </button>

                  {idx < 3 && item.handoffLabel && (
                    <div className="flex items-center gap-2 px-3 py-1 text-[11px] text-slate-500">
                      <ArrowDown className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      <span className="truncate font-mono">{item.handoffLabel}</span>
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>

          {/* Cross-Layer Scale-Up IO Co-Sim Bridge */}
          <div className="pt-3 border-t border-slate-200">
            <button
              type="button"
              onClick={() => setSelectedLayer('io_cosim')}
              className={`w-full text-left p-3.5 rounded-md border transition-colors ${
                selectedLayer === 'io_cosim'
                  ? 'bg-slate-900 text-white border-slate-900'
                  : 'bg-slate-50 text-slate-900 border-slate-200 hover:border-slate-400'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Network
                    className={`w-4 h-4 shrink-0 ${
                      selectedLayer === 'io_cosim' ? 'text-rose-300' : 'text-rose-700'
                    }`}
                  />
                  <span
                    className={`text-xs font-mono ${
                      selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-500'
                    }`}
                  >
                    Cross-Layer · L2 Comm IR ↔ L1 Fabric
                  </span>
                </div>
                <span
                  className={`text-[11px] font-mono ${
                    selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-500'
                  }`}
                >
                  S0–S7
                </span>
              </div>
              <div className="text-sm font-semibold mt-1">
                Scale-Up Instruction-Level IO Co-Sim
              </div>
              <div
                className={`text-xs mt-0.5 ${
                  selectedLayer === 'io_cosim' ? 'text-slate-300' : 'text-slate-600'
                }`}
              >
                MegaMoE · MORI-EP · NUNA Multi-IOD · SDMA vs. LSA · C++ Verification
              </div>
            </button>
          </div>
        </section>

        {/* Right 7 Columns: Selected Layer Mechanism Inspector */}
        <section className="xl:col-span-7 bg-white border border-slate-200 rounded-lg p-6 space-y-5">
          {/* Header */}
          <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-slate-200">
            <div className="space-y-1">
              <div className="text-xs font-mono text-slate-500">
                {layer.tierTag} · {layer.modulePath}
              </div>
              <h3 className="text-lg font-bold text-slate-900">{layer.title}</h3>
              <p className="text-sm text-slate-600 leading-relaxed max-w-2xl">
                {layer.summary}
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => handlePrimaryLayerAction(layer.id)}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md transition-colors whitespace-nowrap"
              >
                {layer.primaryActionLabel}
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => handleSecondaryLayerAction(layer.id)}
                className="h-9 px-3.5 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap"
              >
                {layer.secondaryActionLabel}
              </button>
            </div>
          </div>

          {/* Inputs -> Mechanisms -> Outputs */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-900">Inputs to This Layer</h4>
              <ul className="space-y-1.5 text-xs text-slate-600 leading-relaxed list-disc pl-4">
                {layer.inputs.map((inp, idx) => (
                  <li key={idx}>{inp}</li>
                ))}
              </ul>
            </div>
            <div className="space-y-2">
              <h4 className="text-xs font-semibold text-slate-900">Outputs &amp; Contracts</h4>
              <ul className="space-y-1.5 text-xs text-slate-600 leading-relaxed list-disc pl-4">
                {layer.outputs.map((out, idx) => (
                  <li key={idx}>{out}</li>
                ))}
              </ul>
            </div>
          </div>

          {/* Core Internal Mechanisms */}
          <div className="space-y-2.5 pt-3 border-t border-slate-100">
            <h4 className="text-xs font-semibold text-slate-900">How It Works Internally</h4>
            <div className="divide-y divide-slate-100 border border-slate-200 rounded-md">
              {layer.mechanisms.map((mech) => (
                <div key={mech.name} className="px-4 py-3 flex flex-col sm:flex-row sm:items-baseline gap-1 sm:gap-4">
                  <div className="text-xs font-semibold text-slate-900 sm:w-52 shrink-0">
                    {mech.name}
                  </div>
                  <div className="text-xs text-slate-600 leading-relaxed">{mech.detail}</div>
                </div>
              ))}
            </div>
          </div>

          {/* Fast vs Cycle Mode Comparison */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
            <div className="p-3.5 bg-slate-50 rounded-md border border-slate-200 space-y-1">
              <div className="text-xs font-semibold text-slate-900">Fast Mode (Analytic / Calibrated)</div>
              <p className="text-xs text-slate-600 leading-relaxed">{layer.fastMode}</p>
            </div>
            <div className="p-3.5 bg-slate-50 rounded-md border border-slate-200 space-y-1">
              <div className="text-xs font-semibold text-rose-900">Cycle Mode (Strict Mechanistic)</div>
              <p className="text-xs text-slate-600 leading-relaxed">{layer.cycleMode}</p>
            </div>
          </div>

          {/* Collapsible Power-User CLI Drawer (Collapsed by Default!) */}
          <div className="border-t border-slate-200 pt-3">
            <button
              type="button"
              onClick={() => setCliExpanded((v) => !v)}
              aria-expanded={cliExpanded}
              className="w-full flex items-center justify-between py-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 transition-colors"
            >
              <span className="inline-flex items-center gap-2">
                <Terminal className="w-3.5 h-3.5 text-slate-500" />
                <span>Power-User CLI Commands ({layer.cliExamples.length + 1})</span>
              </span>
              <span className="inline-flex items-center gap-1 text-slate-500">
                <span>{cliExpanded ? 'Hide CLI' : 'Show CLI'}</span>
                {cliExpanded ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </span>
            </button>

            {cliExpanded && (
              <div className="mt-2.5 space-y-2.5">
                {layer.cliExamples.map((ex, idx) => {
                  const key = `${layer.id}-${idx}`;
                  return (
                    <div key={key} className="space-y-1">
                      <div className="text-[11px] font-medium text-slate-600">{ex.label}</div>
                      <div className="bg-slate-900 text-slate-100 rounded-md px-3 py-2 flex items-center justify-between gap-3">
                        <code className="text-[11px] font-mono text-slate-100 overflow-x-auto whitespace-nowrap">
                          {ex.cmd}
                        </code>
                        <button
                          type="button"
                          onClick={() => handleCopy(key, ex.cmd)}
                          className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded shrink-0"
                        >
                          {copiedKey === key ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                          {copiedKey === key ? 'Copied' : 'Copy'}
                        </button>
                      </div>
                    </div>
                  );
                })}
                <div className="space-y-1">
                  <div className="text-[11px] font-medium text-slate-600">
                    Current Workspace E2E Orchestrator Command
                  </div>
                  <div className="bg-slate-900 text-slate-100 rounded-md px-3 py-2 flex items-center justify-between gap-3">
                    <code className="text-[11px] font-mono text-slate-100 overflow-x-auto whitespace-nowrap">
                      {currentOrchestratorCli}
                    </code>
                    <button
                      type="button"
                      onClick={() => handleCopy('current-orch', currentOrchestratorCli)}
                      className="h-7 px-2.5 inline-flex items-center gap-1 text-[11px] font-medium bg-slate-800 hover:bg-slate-700 text-slate-100 rounded shrink-0"
                    >
                      {copiedKey === 'current-orch' ? (
                        <Check className="w-3 h-3 text-emerald-400" />
                      ) : (
                        <Copy className="w-3 h-3" />
                      )}
                      {copiedKey === 'current-orch' ? 'Copied' : 'Copy'}
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Bottom Readiness Strip: Active Config, Loaded Assets & Recent Run */}
      <section className="bg-white border border-slate-200 rounded-lg p-5">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 divide-y md:divide-y-0 md:divide-x divide-slate-200">
          <div className="pt-2 md:pt-0">
            <div className="text-xs text-slate-500">Active Simulation Target</div>
            <div className="text-sm font-semibold text-slate-900 font-mono mt-1 truncate">
              {simConfig.model}
            </div>
            <div className="text-xs text-slate-500 font-mono mt-0.5">
              {simConfig.gpu.toUpperCase()} · {simConfig.parallel} · ISL {simConfig.isl} / OSL {simConfig.osl}
            </div>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">Loaded Benchmark Profiles</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1">
              {catalog.profiles.length} profiles · {catalog.models.length} models
            </div>
            <button
              type="button"
              onClick={() => onNavigateTab('catalog')}
              className="text-xs font-medium text-slate-700 hover:text-slate-900 underline mt-0.5"
            >
              Browse Profiles &amp; Kernels
            </button>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">Compiled AMDGPU .co Assets</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1">
              {catalog.kernels.total_co_files} built-in · {imageCatalogs.length} image catalog(s)
            </div>
            <div className="text-xs text-slate-500 mt-0.5 truncate">
              {imageCatalogs.length > 0
                ? `${imageCatalogs[0].stats?.packed_co_binaries ?? 0} real container .co ready`
                : 'Upload Docker image catalog in Profiles & Kernels'}
            </div>
          </div>

          <div className="pt-3 md:pt-0 md:pl-4">
            <div className="text-xs text-slate-500">Latest Simulation Run</div>
            <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-1 truncate">
              {latestRun ? latestRun.run_id : 'No run in this session'}
            </div>
            <div className="flex items-center gap-3 mt-0.5 text-xs">
              {latestRun ? (
                <button
                  type="button"
                  onClick={() => onNavigateTab('results')}
                  className="font-medium text-slate-700 hover:text-slate-900 underline"
                >
                  Open Results
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => onNavigateTab('compare')}
                  className="font-medium text-slate-700 hover:text-slate-900 underline"
                >
                  Compare Fast vs. Cycle
                </button>
              )}
              <button
                type="button"
                onClick={() => onNavigateTab('alignment')}
                className="font-medium text-slate-700 hover:text-slate-900 underline"
              >
                8-Axis Alignment
              </button>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
