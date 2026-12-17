import type {
  CatalogResponse,
  CustomGpuMicroarch,
  IoFabricConfig,
  SimulationRequest,
} from '../types';
import { getGpuPresetSpec } from './hwPresets';

export type ValidationSeverity = 'error' | 'warning' | 'info';
export type ValidationCategory = 'conflict' | 'physical' | 'simulator_limit';
export type ConfigLayerTab = 'overall' | 'l3' | 'l2' | 'l1' | 'l4';

export interface ValidationIssue {
  id: string;
  severity: ValidationSeverity;
  category?: ValidationCategory;
  layer: ConfigLayerTab;
  title: string;
  detail: string;
  fixLabel?: string;
  fixPatch?: Partial<SimulationRequest>;
}

const PRECISION_BYTES: Record<string, number> = {
  int4: 0.5625,
  fp4: 0.53125,
  mxfp4: 0.53125,
  fp8: 1.0,
  bf16: 2.0,
  fp16: 2.0,
};

const HBM_MAX_BW_PER_STACK_GBPS: Record<string, number> = {
  HBM3: 850,
  HBM3E: 1350,
  HBM4: 2200,
  GDDR7: 500,
  Custom: 2500,
};

const HBM_MAX_GB_PER_STACK: Record<string, number> = {
  HBM3: 36,
  HBM3E: 48,
  HBM4: 64,
  GDDR7: 16,
  Custom: 96,
};

/**
 * Resolve total GPU count implied by a parallelism topology string (e.g. ep8 -> 8, dp8ep8 -> 8, tp8_pp8 -> 64).
 */
export function resolveParallelGpuCount(parallel: string): {
  gpus: number;
  hasEp: boolean;
  hasTp: boolean;
  hasDp: boolean;
  hasPp: boolean;
} {
  const low = String(parallel || '').trim().toLowerCase();
  const matches = Array.from(low.matchAll(/(tp|dp|pp|ep)(\d+)/g));
  const dims: Record<string, number> = {};
  for (const m of matches) {
    dims[m[1]] = Math.max(1, Number.parseInt(m[2], 10));
  }
  const tp = dims.tp ?? 1;
  const dp = dims.dp ?? 1;
  const pp = dims.pp ?? 1;
  const ep = dims.ep ?? 1;
  const gpus =
    dims.tp || dims.dp || dims.pp ? Math.max(tp * dp * pp, ep) : ep;
  return {
    gpus: Math.max(1, gpus),
    hasEp: 'ep' in dims,
    hasTp: 'tp' in dims,
    hasDp: 'dp' in dims,
    hasPp: 'pp' in dims,
  };
}

/**
 * Resolve the effective GPU microarchitecture spec active for a request.
 */
export function resolveActiveGpuSpec(cfg: SimulationRequest): {
  spec: CustomGpuMicroarch;
  presetId: string;
  isCustom: boolean;
  supportsCycleCo: boolean;
  nativeSimulatorGpu: 'mi300x' | 'mi325x' | 'mi350x' | 'mi355x';
} {
  const presetId = cfg.gpu_preset_id || cfg.gpu || 'mi300x';
  const preset = getGpuPresetSpec(presetId);
  const isCustom = cfg.gpu_arch_mode === 'custom' && Boolean(cfg.custom_gpu);
  const spec = isCustom && cfg.custom_gpu ? cfg.custom_gpu : preset.spec;
  const supportsCycleCo = !isCustom && preset.supports_cycle_co;
  return {
    spec,
    presetId: preset.id,
    isCustom,
    supportsCycleCo,
    nativeSimulatorGpu: preset.native_simulator_gpu,
  };
}

/**
 * Check physical realizability and simulator fidelity boundaries for custom/preset GPU microarch & IO fabric.
 * Explicitly blocks impossible architectures or unsimulatable cycle-mode targets instead of force-running.
 */
export function validateHardwareAndIoFeasibility(
  cfg: SimulationRequest
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];
  const resolved = resolveActiveGpuSpec(cfg);
  const gpu = resolved.spec;
  const io: IoFabricConfig | undefined = cfg.io_fabric;
  const topo = resolveParallelGpuCount(cfg.parallel);

  // --- A. Simulator Fidelity Boundaries (Compute ISA vs Cycle .co) ---
  const wantsCycleCo =
    cfg.modes.kernel_isa === 'cycle' || cfg.modes.microarch === 'cycle';

  if (wantsCycleCo && !resolved.supportsCycleCo) {
    const reason = resolved.isCustom
      ? `Custom GPU "${gpu.name || 'Custom'}" alters microarchitecture parameters (CUs/caches/HBM/ISA) that cannot be faithfully executed by fixed precompiled CDNA3/CDNA4 .co binaries in heterosim_cpu.`
      : `${gpu.name} (${gpu.isa_family.toUpperCase()}) is an analytic hardware template; HeteroSim-GPU's cycle-level L2/L1 .co engine only executes native AMD CDNA3 (gfx942) and CDNA4 (gfx950) binaries.`;
    issues.push({
      id: 'sim-limit-non-cdna-cycle',
      severity: 'error',
      category: 'simulator_limit',
      layer: 'l1',
      title: 'Cycle-level .co simulation unsupported for this GPU architecture',
      detail: `${reason} Switch L2 Kernel ISA & L1 Microarch to fast analytic roofline mode (L4 DES serving can remain cycle).`,
      fixLabel: 'Switch L2/L1 to fast (keep L4 cycle)',
      fixPatch: {
        modes: {
          ...cfg.modes,
          kernel_isa: 'fast',
          microarch: 'fast',
        },
      },
    });
  }

  // --- B. Physical Microarchitecture Realizability (Compute) ---
  if (!Number.isFinite(gpu.cus) || gpu.cus < 1 || gpu.cus > 2048) {
    issues.push({
      id: 'phys-gpu-cus-bounds',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'Compute Unit (CU/SM) count physically out of range',
      detail: `Configured CUs = ${gpu.cus}. Supported single-package silicon range is 1 to 2,048 CUs.`,
    });
  }

  if (!Number.isFinite(gpu.xcds) || gpu.xcds < 1 || gpu.xcds > 32) {
    issues.push({
      id: 'phys-gpu-xcds-bounds',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'Compute chiplet (XCD/die) count invalid',
      detail: `Configured XCDs = ${gpu.xcds}. Must be an integer in [1, 32].`,
    });
  } else if (gpu.cus < gpu.xcds || gpu.cus % gpu.xcds !== 0) {
    issues.push({
      id: 'phys-gpu-cus-xcds-indivisible',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'CU count is not evenly divisible across XCD chiplets',
      detail:
        gpu.cus < gpu.xcds
          ? `${gpu.cus} CUs is fewer than ${gpu.xcds} XCDs (each XCD requires at least 1 CU). Increase CUs or reduce XCDs so CUs >= XCDs and CUs % XCDs === 0.`
          : `${gpu.cus} CUs cannot be symmetrically partitioned across ${gpu.xcds} XCDs (remainder ${gpu.cus % gpu.xcds}). Adjust CUs or XCDs so CUs % XCDs === 0.`,
    });
  }

  if (!Number.isFinite(gpu.clock_ghz) || gpu.clock_ghz < 0.4 || gpu.clock_ghz > 4.2) {
    issues.push({
      id: 'phys-gpu-clock-bounds',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'Boost clock frequency exceeds physical silicon envelope',
      detail: `Configured boost clock = ${gpu.clock_ghz} GHz. Realistic datacenter GPU clocks lie in [0.40, 4.20] GHz.`,
    });
  }

  if (!Number.isFinite(gpu.tdp_watts) || gpu.tdp_watts < 75 || gpu.tdp_watts > 3000) {
    issues.push({
      id: 'phys-gpu-tdp-bounds',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'Package TDP power envelope is physically implausible',
      detail: `Configured TDP = ${gpu.tdp_watts} W. Valid package power range is 75 W to 3,000 W.`,
    });
  }

  if (!Number.isFinite(gpu.hbm_stacks) || gpu.hbm_stacks < 1 || gpu.hbm_stacks > 16) {
    issues.push({
      id: 'phys-hbm-stacks',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'HBM stack count exceeds interposer packaging limits',
      detail: `Configured HBM stacks = ${gpu.hbm_stacks}. CoWoS/2.5D interposer packaging supports 1 to 16 stacks.`,
    });
  } else {
    const maxBwPerStack = HBM_MAX_BW_PER_STACK_GBPS[gpu.hbm_gen] ?? 1500;
    const maxTotalBw = gpu.hbm_stacks * maxBwPerStack;
    if (gpu.hbm_peak_gbps <= 0 || gpu.hbm_peak_gbps > maxTotalBw) {
      issues.push({
        id: 'phys-hbm-bw-exceeds-stacks',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: `HBM peak bandwidth exceeds ${gpu.hbm_gen} pin-rate physics`,
        detail: `${gpu.hbm_peak_gbps} GB/s across ${gpu.hbm_stacks} × ${gpu.hbm_gen} stacks requires ${(gpu.hbm_peak_gbps / gpu.hbm_stacks).toFixed(0)} GB/s/stack, exceeding the physical ceiling (~${maxBwPerStack} GB/s/stack, max ${maxTotalBw} GB/s total).`,
      });
    }

    const maxGbPerStack = HBM_MAX_GB_PER_STACK[gpu.hbm_gen] ?? 48;
    const maxTotalGb = gpu.hbm_stacks * maxGbPerStack;
    if (gpu.hbm_gb <= 0 || gpu.hbm_gb > maxTotalGb) {
      issues.push({
        id: 'phys-hbm-cap-exceeds-stacks',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: `HBM capacity exceeds ${gpu.hbm_gen} stack density limits`,
        detail: `${gpu.hbm_gb} GB across ${gpu.hbm_stacks} × ${gpu.hbm_gen} stacks implies ${(gpu.hbm_gb / gpu.hbm_stacks).toFixed(1)} GB/stack, exceeding the max ${maxGbPerStack} GB/stack (${maxTotalGb} GB total).`,
      });
    }
  }

  if (gpu.hbm_stream_eff <= 0.1 || gpu.hbm_stream_eff > 0.99) {
    issues.push({
      id: 'phys-hbm-eff',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'HBM streaming efficiency out of physical range',
      detail: `HBM efficiency = ${gpu.hbm_stream_eff}. Real memory controllers achieve between 0.10 and 0.99 of theoretical peak.`,
    });
  }

  if (gpu.hbm_lat_ns < 80 || gpu.hbm_lat_ns > 2000) {
    issues.push({
      id: 'phys-hbm-lat',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'HBM access latency physically impossible',
      detail: `Configured HBM latency = ${gpu.hbm_lat_ns} ns. Physical DRAM + NoC round-trip latency must be in [80, 2000] ns.`,
    });
  }

  // Matrix pipeline TFLOPS sanity (upper bound ~16384 ops/clk/CU for FP8, ~32768 for FP4)
  if (gpu.cus > 0 && gpu.clock_ghz > 0) {
    const maxPlausibleFp8Tflops = gpu.cus * gpu.clock_ghz * 16.384; // 16,384 FP8 FLOPs/clk/CU ceiling
    if (gpu.fp8_tflops <= 0 || gpu.fp8_tflops > maxPlausibleFp8Tflops) {
      issues.push({
        id: 'phys-fp8-tflops-impossible',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'FP8 Tensor/Matrix TFLOPS exceeds CU × clock physics',
        detail: `${gpu.fp8_tflops.toFixed(0)} TFLOPS on ${gpu.cus} CUs @ ${gpu.clock_ghz} GHz requires ${((gpu.fp8_tflops * 1000) / (gpu.cus * gpu.clock_ghz)).toFixed(0)} FP8 FLOPs/clk/CU (physical ceiling ~16,384 FLOPs/clk/CU, max ${maxPlausibleFp8Tflops.toFixed(0)} TFLOPS).`,
      });
    }
    if (gpu.bf16_tflops <= 0 || gpu.bf16_tflops > gpu.fp8_tflops * 1.05) {
      issues.push({
        id: 'phys-bf16-gt-fp8',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'BF16 TFLOPS cannot exceed FP8 TFLOPS',
        detail: `Configured BF16 (${gpu.bf16_tflops} TFLOPS) > FP8 (${gpu.fp8_tflops} TFLOPS) or <= 0. Narrower FP8 matrix pipes must be >= BF16 throughput.`,
      });
    }
    if (gpu.fp4_tflops <= 0 || gpu.fp4_tflops > gpu.fp8_tflops * 2.5) {
      issues.push({
        id: 'phys-fp4-ratio-impossible',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'FP4 TFLOPS ratio to FP8 violates matrix pipe scaling',
        detail: `Configured FP4 (${gpu.fp4_tflops} TFLOPS) vs FP8 (${gpu.fp8_tflops} TFLOPS). Native FP4 scales at most ~2× FP8 (up to ${(gpu.fp8_tflops * 2.5).toFixed(0)} TFLOPS).`,
      });
    }
  }

  if (gpu.l2_bw_gbps > 0 && gpu.hbm_peak_gbps > 0 && gpu.l2_bw_gbps < gpu.hbm_peak_gbps) {
    issues.push({
      id: 'phys-l2-slower-than-hbm',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'L2 cache bandwidth is lower than HBM bandwidth',
      detail: `L2 BW (${gpu.l2_bw_gbps} GB/s) < HBM peak BW (${gpu.hbm_peak_gbps} GB/s), violating memory hierarchy bandwidth monotonicity.`,
    });
  }

  if (gpu.lds_kb_per_cu < 16 || gpu.lds_kb_per_cu > 1024) {
    issues.push({
      id: 'phys-lds-bounds',
      severity: 'error',
      category: 'physical',
      layer: 'l1',
      title: 'LDS / Shared Memory per CU out of range',
      detail: `LDS per CU = ${gpu.lds_kb_per_cu} KB. Supported physical SRAM range is 16 KB to 1,024 KB per CU.`,
    });
  }

  if (
    (cfg.precision === 'fp4' || cfg.precision === 'mxfp4') &&
    !gpu.native_fp4
  ) {
    issues.push({
      id: 'hw-fp4-emulated-warn',
      severity: 'warning',
      category: 'simulator_limit',
      layer: 'l1',
      title: `${cfg.precision.toUpperCase()} selected on GPU without native FP4 tensor pipes`,
      detail: `${gpu.name} has native_fp4=false; FP4 weights will be modeled as dequantized/emulated without 2× FP4 tensor speedup.`,
    });
  }

  // --- C. IO / Interconnect Fabric Realizability & Simulator Boundaries ---
  if (io) {
    if (io.scale_up_links_per_gpu < 1 || io.scale_up_links_per_gpu > 64) {
      issues.push({
        id: 'phys-io-su-links',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up links per GPU out of physical range',
        detail: `Configured ${io.scale_up_links_per_gpu} scale-up links/GPU. Valid range is 1 to 64 links.`,
      });
    }

    if (!Number.isFinite(io.scale_up_bw_per_link_gbs) || io.scale_up_bw_per_link_gbs <= 0 || io.scale_up_bw_per_link_gbs > 400) {
      issues.push({
        id: 'phys-io-su-bw',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up per-link bandwidth out of physical SerDes range',
        detail: `Configured ${io.scale_up_bw_per_link_gbs} GB/s/dir per link. Valid physical range is (0, 400] GB/s/dir.`,
      });
    }

    if (Number.isFinite(io.gpus_per_node) && io.gpus_per_node > 8) {
      issues.push({
        id: 'sim-limit-io-gpn-gt8',
        severity: 'warning',
        category: 'simulator_limit',
        layer: 'l1',
        title: 'GPUs per node > 8 exceeds native 8-GPU OAM mesh model',
        detail: `Configured ${io.gpus_per_node} GPUs/node. L2-IO topology.py models up to 8 GPUs per intra-node mesh and clamps gpus_per_node to 8 for fabric traces; fast oracle honors the larger intra-node domain.`,
      });
    }

    // Protocol-specific physical ceilings
    if (io.scale_up_preset === 'pcie_gen5' && io.scale_up_bw_per_link_gbs > 68) {
      issues.push({
        id: 'phys-pcie5-bw-violation',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'PCIe Gen5 x16 bandwidth exceeds specification ceiling (64 GB/s/dir)',
        detail: `Configured ${io.scale_up_bw_per_link_gbs} GB/s/dir on PCIe Gen5 x16. Switch to PCIe Gen6 (126 GB/s/dir) or Custom Link for higher link rates.`,
      });
    }
    if (io.scale_up_preset === 'pcie_gen6' && io.scale_up_bw_per_link_gbs > 132) {
      issues.push({
        id: 'phys-pcie6-bw-violation',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'PCIe Gen6 x16 bandwidth exceeds specification ceiling (126 GB/s/dir)',
        detail: `Configured ${io.scale_up_bw_per_link_gbs} GB/s/dir on PCIe Gen6 x16. Switch to Custom Link for custom SerDes speeds.`,
      });
    }

    if (!Number.isFinite(io.scale_up_wire_eff) || io.scale_up_wire_eff <= 0.1 || io.scale_up_wire_eff > 0.995) {
      issues.push({
        id: 'phys-io-su-eff',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up wire/FLIT efficiency out of valid range',
        detail: `Wire efficiency = ${io.scale_up_wire_eff}. Must be in (0.10, 0.995] to account for FLIT headers & FEC overhead.`,
      });
    }

    if (!Number.isFinite(io.scale_up_link_lat_ns) || io.scale_up_link_lat_ns < 40 || io.scale_up_link_lat_ns > 100000) {
      issues.push({
        id: 'phys-io-su-lat',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up link latency violates SerDes/FEC physical floor',
        detail: `Configured link latency = ${io.scale_up_link_lat_ns} ns. Physical SerDes + PHY + FEC latency cannot be < 40 ns.`,
      });
    }

    if (!Number.isFinite(io.scale_up_flit_bytes) || io.scale_up_flit_bytes < 32 || io.scale_up_flit_bytes > 16384) {
      issues.push({
        id: 'phys-io-su-flit',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up FLIT / packet size out of range',
        detail: `Configured FLIT/frame size = ${io.scale_up_flit_bytes} B. Supported range is 32 B to 16,384 B.`,
      });
    }

    if (
      io.scale_up_flow_control !== 'best_effort' &&
      (!Number.isFinite(io.scale_up_credit_kb) || io.scale_up_credit_kb <= 0)
    ) {
      issues.push({
        id: 'phys-io-credit-zero',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Credit-based flow control configured with 0 KB credit buffer',
        detail: `Flow control "${io.scale_up_flow_control}" requires a positive credit buffer window (> 0 KB) to prevent immediate deadlock.`,
      });
    }

    if (!Number.isFinite(io.scale_up_packet_loss_rate) || io.scale_up_packet_loss_rate < 0 || io.scale_up_packet_loss_rate > 0.25) {
      issues.push({
        id: 'phys-io-su-loss-bounds',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-up packet loss rate out of simulatable bounds',
        detail: `Packet loss = ${(io.scale_up_packet_loss_rate * 100).toFixed(2)}%. Loss > 25% causes link collapse and cannot be simulated as a steady-state LLM serving fabric.`,
      });
    } else if (io.scale_up_packet_loss_rate > 0.05) {
      issues.push({
        id: 'sim-limit-su-loss-severe',
        severity: 'error',
        category: 'simulator_limit',
        layer: 'l1',
        title: 'Scale-up packet loss > 5% exceeds stable link-retransmit regime',
        detail: `Configured scale-up packet loss = ${(io.scale_up_packet_loss_rate * 100).toFixed(1)}%. Reduce packet loss to <= 5% (0.05) to simulate steady-state collective execution.`,
      });
    } else if (
      io.scale_up_packet_loss_rate > 0 &&
      io.scale_up_flow_control === 'cbfc_llr'
    ) {
      issues.push({
        id: 'io-su-loss-on-cbfc-warn',
        severity: 'warning',
        category: 'physical',
        layer: 'l1',
        title: 'Non-zero packet loss configured on lossless CBFC+LLR link',
        detail: `CBFC+LLR links recover CRC errors via link-layer retry (${io.scale_up_retry_lat_us} us). Effective bandwidth & tail latency will be penalized by the ${(io.scale_up_packet_loss_rate * 100).toFixed(2)}% retransmit rate.`,
      });
    }

    if (!Number.isFinite(io.scale_out_bw_per_nic_gbs) || io.scale_out_bw_per_nic_gbs <= 0 || io.scale_out_bw_per_nic_gbs > 400) {
      issues.push({
        id: 'phys-io-so-bw',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Scale-out NIC bandwidth out of physical range',
        detail: `Configured ${io.scale_out_bw_per_nic_gbs} GB/s per NIC. Valid range is (0, 400] GB/s (up to 3.2 Tbps).`,
      });
    }

    if (!Number.isFinite(io.scale_out_packet_loss_rate) || io.scale_out_packet_loss_rate < 0 || io.scale_out_packet_loss_rate > 0.05) {
      issues.push({
        id: 'phys-io-so-loss',
        severity: 'error',
        category: 'simulator_limit',
        layer: 'l1',
        title: 'Scale-out packet loss rate exceeds RDMA/RoCE stable limit (5%)',
        detail: `Configured scale-out loss = ${(io.scale_out_packet_loss_rate * 100).toFixed(2)}%. RDMA/RoCEv2 fabrics collapse above 5% packet loss; set in [0, 0.05].`,
      });
    }

    if (!Number.isFinite(io.scale_out_buffer_mb) || io.scale_out_buffer_mb < 4 || io.scale_out_buffer_mb > 2048) {
      issues.push({
        id: 'phys-io-so-buf',
        severity: 'error',
        category: 'physical',
        layer: 'l1',
        title: 'Switch shared buffer pool out of range',
        detail: `Configured switch buffer = ${io.scale_out_buffer_mb} MB. Realistic datacenter switch ASICs have 4 MB to 2,048 MB shared packet buffers.`,
      });
    }

    if (io.in_network_reduction && (!Number.isFinite(io.sharp_reduce_gbps) || io.sharp_reduce_gbps <= 0)) {
      issues.push({
        id: 'phys-io-sharp-bw-zero',
        severity: 'error',
        category: 'conflict',
        layer: 'l1',
        title: 'In-network reduction (SHARP) enabled with 0 GB/s reduction rate',
        detail: 'Set SHARP reduction throughput > 0 GB/s or disable in-network reduction.',
      });
    }

    if (io.collective_algo === 'nvls_sharp' && !io.in_network_reduction) {
      issues.push({
        id: 'conflict-nvls-without-sharp',
        severity: 'error',
        category: 'conflict',
        layer: 'l1',
        title: 'NVLS/SHARP collective algorithm requires in-network reduction',
        detail: 'Collective algorithm is set to "nvls_sharp", but in_network_reduction is disabled. Enable SHARP in-network reduction or switch algorithm to auto/ring/tree.',
      });
    }

    if (io.io_fidelity === 'packet' && topo.gpus > 32) {
      issues.push({
        id: 'sim-limit-packet-large-cluster',
        severity: 'warning',
        category: 'simulator_limit',
        layer: 'l1',
        title: 'Packet-level L2-IO fidelity on >32 GPUs may increase probe time',
        detail: `Packet-level event simulation across ${topo.gpus} GPUs traces individual MTUs/FLITs. Use flow-level fidelity for rapid large-cluster sweeps.`,
      });
    }
  }

  return issues;
}

/**
 * Perform comprehensive cross-layer consistency, physical realizability,
 * and simulator capability validation prior to launching a HeteroSim-GPU simulation.
 */
export function validateSimulationConfig(
  cfg: SimulationRequest,
  catalog?: CatalogResponse | null
): ValidationIssue[] {
  const issues: ValidationIssue[] = [];

  const modelSpec = catalog?.models.find((m) => m.id === cfg.model);
  const activeGpu = resolveActiveGpuSpec(cfg);
  const topo = resolveParallelGpuCount(cfg.parallel);

  // 0. Hardware microarchitecture & IO fabric feasibility checks
  issues.push(...validateHardwareAndIoFeasibility(cfg));

  // 1. Workload sweep, multi-dimensional buckets, and sequence bounds (Overall / L4)
  if (cfg.workload_mode === 'closed-loop') {
    if (!cfg.concurrencies || cfg.concurrencies.length === 0) {
      issues.push({
        id: 'l4-empty-conc',
        severity: 'error',
        category: 'conflict',
        layer: 'l4',
        title: 'No concurrency sweep points specified',
        detail: 'Closed-loop serving requires at least one integer concurrency in [1, 2048].',
        fixLabel: 'Use C=9, 17, 28',
        fixPatch: { concurrencies: [9, 17, 28] },
      });
    } else if (cfg.concurrencies.some((c) => !Number.isInteger(c) || c < 1 || c > 2048)) {
      issues.push({
        id: 'l4-invalid-conc',
        severity: 'error',
        category: 'conflict',
        layer: 'l4',
        title: 'Concurrency value out of range',
        detail: 'Each concurrency point must be an integer between 1 and 2048.',
      });
    }
  } else {
    const qpsList = cfg.qps_points && cfg.qps_points.length > 0 ? cfg.qps_points : [cfg.qps];
    if (qpsList.some((q) => !Number.isFinite(q) || q <= 0 || q > 1000)) {
      issues.push({
        id: 'l4-invalid-qps',
        severity: 'error',
        category: 'conflict',
        layer: 'l4',
        title: 'Invalid open-loop QPS rate',
        detail: 'Open-loop offered load QPS must be > 0 and <= 1000 req/s.',
        fixLabel: 'Reset QPS = 2.0',
        fixPatch: { qps: 2.0, qps_points: [1.0, 2.0, 4.0] },
      });
    }
  }

  // Multi-dimensional workload buckets validation
  if (cfg.workload_buckets && cfg.workload_buckets.length > 0) {
    if (cfg.workload_buckets.length > 6) {
      issues.push({
        id: 'overall-too-many-buckets',
        severity: 'error',
        category: 'simulator_limit',
        layer: 'overall',
        title: 'Too many (ISL, OSL) workload buckets selected',
        detail: `Selected ${cfg.workload_buckets.length} buckets. Keep multi-dimensional sweeps to <= 6 (ISL, OSL) buckets per run.`,
      });
    }
    for (const b of cfg.workload_buckets) {
      if (b.isl < 64 || b.isl > 131072 || b.osl < 16 || b.osl > 32768) {
        issues.push({
          id: `overall-bucket-bounds-${b.id}`,
          severity: 'error',
          category: 'conflict',
          layer: 'overall',
          title: `Workload bucket "${b.label}" sequence length out of bounds`,
          detail: `ISL=${b.isl} (valid 64..131,072), OSL=${b.osl} (valid 16..32,768).`,
          fixLabel: 'Reset to 8192 / 1024',
          fixPatch: {
            isl: 8192,
            osl: 1024,
            workload_buckets: [
              { id: 'inferencex_8k1k', label: 'InferenceX Standard (8K / 1K)', isl: 8192, osl: 1024 },
            ],
          },
        });
      }
    }
  } else {
    if (cfg.isl < 64 || cfg.isl > 131072) {
      issues.push({
        id: 'l4-isl-bounds',
        severity: 'error',
        category: 'conflict',
        layer: 'l4',
        title: 'Input sequence length (ISL) out of bounds',
        detail: 'ISL must be between 64 and 131,072 tokens.',
        fixLabel: 'Set ISL = 8192',
        fixPatch: { isl: 8192 },
      });
    }
    if (cfg.osl < 16 || cfg.osl > 32768) {
      issues.push({
        id: 'l4-osl-bounds',
        severity: 'error',
        category: 'conflict',
        layer: 'l4',
        title: 'Output sequence length (OSL) out of bounds',
        detail: 'OSL must be between 16 and 32,768 tokens.',
        fixLabel: 'Set OSL = 1024',
        fixPatch: { osl: 1024 },
      });
    }
  }

  if (cfg.slo_targets?.enabled) {
    if (cfg.slo_targets.ttft_p99_ms <= 0 || cfg.slo_targets.itl_mean_ms <= 0) {
      issues.push({
        id: 'overall-slo-invalid',
        severity: 'error',
        category: 'conflict',
        layer: 'overall',
        title: 'Invalid SLO latency threshold',
        detail: 'TTFT P99 SLO and ITL Mean SLO must be strictly positive (ms).',
      });
    }
  }

  if (cfg.mtp_k < 0 || cfg.mtp_k > 8) {
    issues.push({
      id: 'l4-mtp-k',
      severity: 'error',
      category: 'conflict',
      layer: 'l4',
      title: 'MTP draft steps out of bounds',
      detail: 'MTP Draft K must be an integer in [0, 8].',
      fixLabel: 'Set MTP K = 1',
      fixPatch: { mtp_k: 1 },
    });
  }

  if (cfg.mtp_k > 0 && (cfg.mtp_alpha <= 0 || cfg.mtp_alpha > 1.0)) {
    issues.push({
      id: 'l4-mtp-alpha',
      severity: 'error',
      category: 'conflict',
      layer: 'l4',
      title: 'MTP acceptance rate (alpha) invalid',
      detail: 'When MTP Draft K > 0, MTP Alpha must be in (0, 1.0].',
      fixLabel: 'Set Alpha = 0.8',
      fixPatch: { mtp_alpha: 0.8 },
    });
  }

  if (cfg.prefix_hit_rate < 0 || cfg.prefix_hit_rate > 0.95) {
    issues.push({
      id: 'l4-prefix-hit',
      severity: 'error',
      category: 'conflict',
      layer: 'l4',
      title: 'Prefix cache hit rate out of range',
      detail: 'Prefix hit rate must be in [0.0, 0.95].',
      fixLabel: 'Set Hit Rate = 0',
      fixPatch: { prefix_hit_rate: 0 },
    });
  }

  // 2. Parallelism & Hardware HBM consistency (Overall / L3)
  if (modelSpec && modelSpec.n_routed === 0 && topo.hasEp) {
    issues.push({
      id: 'overall-ep-on-dense',
      severity: 'error',
      category: 'conflict',
      layer: 'overall',
      title: 'Expert parallelism selected for a dense model',
      detail: `${modelSpec.name} has 0 routed experts (dense architecture), so "${cfg.parallel}" is invalid. Use tensor parallelism (e.g. tp8 or tp4).`,
      fixLabel: 'Switch to tp8',
      fixPatch: { parallel: 'tp8' },
    });
  }

  if (modelSpec && activeGpu.spec.hbm_gb > 0) {
    const bytesPerParam =
      cfg.precision !== 'auto' && PRECISION_BYTES[cfg.precision]
        ? PRECISION_BYTES[cfg.precision]
        : modelSpec.weight_bytes_per_param && modelSpec.weight_bytes_per_param > 0
          ? modelSpec.weight_bytes_per_param
          : 1.0; // Conservative FP8 baseline when model metadata omits weight_bytes_per_param
    const precLabel =
      cfg.precision !== 'auto'
        ? cfg.precision.toUpperCase()
        : modelSpec.weight_precision
          ? `${modelSpec.weight_precision.toUpperCase()} native`
          : 'FP8 est.';
    const totalWeightGb = modelSpec.total_params_b * bytesPerParam;
    const weightsPerGpuGb = totalWeightGb / topo.gpus;
    const memUtil =
      cfg.input_source === 'custom' && cfg.custom_profile
        ? cfg.custom_profile.gpu_mem_utilization
        : 0.88;
    const usableHbmGb = activeGpu.spec.hbm_gb * memUtil;
    if (weightsPerGpuGb > usableHbmGb * 0.98) {
      issues.push({
        id: 'overall-hbm-oom',
        severity: 'error',
        category: 'physical',
        layer: 'overall',
        title: 'Estimated model weights exceed per-GPU HBM capacity',
        detail: `${modelSpec.name} (~${totalWeightGb.toFixed(0)} GB @ ${precLabel}) across ${topo.gpus}× ${activeGpu.spec.name} (${activeGpu.spec.hbm_gb} GB) needs ~${weightsPerGpuGb.toFixed(1)} GB/GPU, exceeding ~${usableHbmGb.toFixed(1)} GB usable HBM.`,
        fixLabel: modelSpec.n_routed > 0 ? 'Use ep8' : 'Use tp8',
        fixPatch: { parallel: modelSpec.n_routed > 0 ? 'ep8' : 'tp8' },
      });
    }
  }

  // 3. L3 Framework extraction & custom profile checks
  if (cfg.from_docker.trim() && cfg.from_rootfs.trim()) {
    issues.push({
      id: 'l3-docker-rootfs-conflict',
      severity: 'error',
      category: 'conflict',
      layer: 'l3',
      title: 'Conflicting AST sources: Docker image and rootfs both set',
      detail: 'Specify either --from-docker or --from-rootfs, not both simultaneously.',
      fixLabel: 'Clear rootfs',
      fixPatch: { from_rootfs: '' },
    });
  }

  if (
    cfg.modes.framework_graph === 'fast' &&
    (cfg.from_docker.trim() || cfg.from_rootfs.trim() || cfg.enable_pytorch_dryrun)
  ) {
    issues.push({
      id: 'l3-fast-with-cycle-inputs',
      severity: 'warning',
      category: 'conflict',
      layer: 'l3',
      title: 'L3 cycle-mode inputs set while L3 is in fast mode',
      detail: 'Docker/rootfs AST extraction and PyTorch meta dry-run require L3 Framework Graph = cycle.',
      fixLabel: 'Set L3 to cycle',
      fixPatch: { modes: { ...cfg.modes, framework_graph: 'cycle' } },
    });
  }

  if (cfg.input_source === 'custom' && cfg.custom_profile) {
    const cp = cfg.custom_profile;
    if (cp.gpu_mem_utilization < 0.2 || cp.gpu_mem_utilization > 0.98) {
      issues.push({
        id: 'l3-mem-util',
        severity: 'error',
        category: 'conflict',
        layer: 'l3',
        title: 'GPU memory utilization out of valid range',
        detail: 'Custom gpu_mem_utilization must be between 0.20 and 0.98.',
      });
    }
    if (cp.chunked_prefill_size < 256 || cp.chunked_prefill_size > 131072) {
      issues.push({
        id: 'l3-chunk-size',
        severity: 'error',
        category: 'conflict',
        layer: 'l3',
        title: 'Chunked prefill size out of valid range',
        detail: 'Chunked prefill size must be between 256 and 131,072 tokens.',
      });
    }
    if (cp.kv_high_watermark < 0.5 || cp.kv_high_watermark > 0.995) {
      issues.push({
        id: 'l3-kv-watermark',
        severity: 'error',
        category: 'conflict',
        layer: 'l3',
        title: 'KV high watermark out of range',
        detail: 'KV high watermark must be in [0.50, 0.995].',
      });
    }
  }

  // 4. L2 & L1 cross-layer fidelity consistency
  if (cfg.modes.kernel_isa === 'fast' && cfg.modes.microarch === 'cycle' && activeGpu.supportsCycleCo) {
    issues.push({
      id: 'l1-bypassed-by-l2-fast',
      severity: 'warning',
      category: 'conflict',
      layer: 'l1',
      title: 'L1 Microarch (cycle) is bypassed while L2 Kernel ISA is fast',
      detail: 'In end-to-end runs, L2 fast uses analytic rooflines without invoking heterosim_cpu. Enable L2=cycle or use the L1 Standalone runner.',
      fixLabel: 'Enable L2 cycle',
      fixPatch: { modes: { ...cfg.modes, kernel_isa: 'cycle' } },
    });
  }

  if (cfg.backend === 'gpu') {
    issues.push({
      id: 'l1-gpu-backend-warn',
      severity: 'warning',
      category: 'simulator_limit',
      layer: 'l1',
      title: 'CUDA/ROCm GPU backend requested',
      detail: 'This host environment typically runs heterosim_cpu. Switch backend to cpu unless heterosim_gpu is built on a GPU host.',
      fixLabel: 'Switch to cpu',
      fixPatch: { backend: 'cpu' },
    });
  }

  if (cfg.no_cal && cfg.modes.microarch === 'fast' && cfg.modes.kernel_isa === 'cycle') {
    issues.push({
      id: 'l1-nocal-fast',
      severity: 'warning',
      category: 'conflict',
      layer: 'l1',
      title: 'Calibration disabled (--no-cal) in L1 fast mode',
      detail: 'L1 fast mode relies on calibration.json anchors; --no-cal is primarily used for uncalibrated L1 cycle inspection.',
      fixLabel: 'Re-enable calibration',
      fixPatch: { no_cal: false },
    });
  }

  // 5. L4 DES-only options when L4 is fast
  if (
    cfg.modes.serving === 'fast' &&
    (cfg.workload_dist !== 'fixed' ||
      cfg.num_requests > 0 ||
      (cfg.warmup_reqs !== null && cfg.warmup_reqs > 0))
  ) {
    issues.push({
      id: 'l4-des-params-in-fast',
      severity: 'warning',
      category: 'conflict',
      layer: 'l4',
      title: 'DES-specific workload parameters configured under L4 fast mode',
      detail: 'Workload distribution, request count, and warmup count primarily govern the Discrete-Event Scheduler (L4 = cycle).',
      fixLabel: 'Switch L4 to cycle (DES)',
      fixPatch: { modes: { ...cfg.modes, serving: 'cycle' } },
    });
  }

  // 6. Runtime / cycle guidance (info)
  if (cfg.modes.kernel_isa === 'cycle' && activeGpu.supportsCycleCo && cfg.concurrencies.length >= 3 && cfg.workload_mode === 'closed-loop') {
    issues.push({
      id: 'l2-cycle-runtime-advisory',
      severity: 'info',
      layer: 'l2',
      title: 'Cold .co cycle sweep with 3+ concurrencies',
      detail: `Evaluating ${cfg.concurrencies.length} concurrency points with L2=cycle (L1=${cfg.modes.microarch}) invokes heterosim_cpu for uncached .co kernels. Subsequent runs reuse the persistent cache.`,
    });
  }

  // 7. Public profile vs hardware provenance drift (info)
  if (cfg.input_source === 'public' && catalog) {
    const prof = catalog.profiles.find((p) => p.profile_id === cfg.profile);
    const hwText = (prof?.provenance?.hardware ?? '').toLowerCase();
    if (
      hwText &&
      (activeGpu.isCustom || !hwText.includes(activeGpu.presetId.toLowerCase()))
    ) {
      issues.push({
        id: 'overall-profile-gpu-drift',
        severity: 'info',
        layer: 'overall',
        title: 'Target GPU differs from public profile provenance',
        detail: `Profile "${cfg.profile}" was collected on "${prof?.provenance?.hardware}". Simulation remains valid, or switch to Custom Environment to explore arbitrary hardware trends without reference overlays.`,
      });
    }
  }

  return issues;
}

export function hasBlockingErrors(issues: ValidationIssue[]): boolean {
  return issues.some((i) => i.severity === 'error');
}
