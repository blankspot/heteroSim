import React, { useState } from 'react';
import { ChevronDown, ChevronRight, Copy, Cpu, Network, Settings2 } from 'lucide-react';
import { ParamHelp } from './ParamHelp';
import type {
  AccelTier,
  CatalogResponse,
  CustomGpuMicroarch,
  GpuIsaFamily,
  HbmGenOption,
  IoFabricConfig,
  ScaleUpFlowControl,
  ScaleUpTopology,
  SimulationRequest,
} from '../types';
import {
  buildIoConfigForGpu,
  DEFAULT_IO_FABRIC,
  getGpuPresetSpec,
  GPU_MICROARCH_PRESETS,
  IO_SCALE_OUT_PRESETS,
  IO_SCALE_UP_PRESETS,
} from '../utils/hwPresets';

type L1SubTab = 'compute' | 'io' | 'flags';

function safeInt(raw: string, fallback: number): number {
  const n = Number.parseInt(raw, 10);
  return Number.isFinite(n) ? n : fallback;
}

function safeFloat(raw: string, fallback: number): number {
  const n = Number.parseFloat(raw);
  return Number.isFinite(n) ? n : fallback;
}

interface L1MicroarchConfigSectionProps {
  catalog: CatalogResponse;
  config: SimulationRequest;
  onConfigChange: (next: SimulationRequest) => void;
}

export const L1MicroarchConfigSection: React.FC<L1MicroarchConfigSectionProps> = ({
  catalog,
  config,
  onConfigChange,
}) => {
  const [subTab, setSubTab] = useState<L1SubTab>('compute');
  const [showAdvancedL1, setShowAdvancedL1] = useState(false);

  const gpuArchMode = config.gpu_arch_mode ?? 'preset';
  const presetId = config.gpu_preset_id || config.gpu || 'mi300x';
  const preset = getGpuPresetSpec(presetId);
  const gpuSpec: CustomGpuMicroarch =
    gpuArchMode === 'custom' && config.custom_gpu ? config.custom_gpu : preset.spec;
  const io: IoFabricConfig = config.io_fabric ?? DEFAULT_IO_FABRIC;

  const updateGpuField = (patch: Partial<CustomGpuMicroarch>) => {
    const nextSpec: CustomGpuMicroarch = { ...gpuSpec, ...patch };
    onConfigChange({
      ...config,
      gpu_arch_mode: 'custom',
      custom_gpu: nextSpec,
    });
  };

  const selectGpuPreset = (id: string) => {
    const p = getGpuPresetSpec(id);
    onConfigChange({
      ...config,
      gpu: p.native_simulator_gpu,
      gpu_arch_mode: 'preset',
      gpu_preset_id: p.id,
      custom_gpu: { ...p.spec },
      io_fabric: buildIoConfigForGpu(p.id),
    });
  };

  const clonePresetToCustom = () => {
    onConfigChange({
      ...config,
      gpu_arch_mode: 'custom',
      gpu_preset_id: preset.id,
      custom_gpu: {
        ...preset.spec,
        name: `${preset.spec.name} (Custom)`,
      },
    });
  };

  const updateIo = (patch: Partial<IoFabricConfig>) => {
    onConfigChange({
      ...config,
      io_fabric: { ...io, ...patch },
    });
  };

  const selectScaleUpPreset = (id: string) => {
    const p = IO_SCALE_UP_PRESETS.find((item) => item.id === id);
    if (!p) return;
    updateIo({ ...p.defaults, scale_up_preset: p.id });
  };

  const selectScaleOutPreset = (id: string) => {
    const p = IO_SCALE_OUT_PRESETS.find((item) => item.id === id);
    if (!p) return;
    updateIo({ ...p.defaults, scale_out_preset: p.id });
  };

  // Derived architecture telemetry
  const effHbmBw = gpuSpec.hbm_peak_gbps * gpuSpec.hbm_stream_eff;
  const ridgeFp8 = effHbmBw > 0 ? (gpuSpec.fp8_tflops * 1000) / effHbmBw : 0;
  const cusPerXcd = gpuSpec.xcds > 0 ? gpuSpec.cus / gpuSpec.xcds : gpuSpec.cus;

  const suAggUnidirGbs = io.scale_up_links_per_gpu * io.scale_up_bw_per_link_gbs;
  const suAggEffGbs = suAggUnidirGbs * io.scale_up_wire_eff * Math.max(0.25, 1 - io.scale_up_packet_loss_rate * 3);
  const soAggGbs = io.scale_out_nics_per_gpu * io.scale_out_bw_per_nic_gbs;
  const rttUs = ((io.scale_up_link_lat_ns + io.scale_up_switch_lat_ns) * 2) / 1000;
  const bdpPerLinkKb = (io.scale_up_bw_per_link_gbs * rttUs) / 1.024; // GB/s * us = KB

  const isCustomOrTemplate = gpuArchMode === 'custom' || !preset.supports_cycle_co;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="pb-2 border-b border-slate-100">
        <div className="text-xs font-semibold text-slate-900">
          L1 微架构：计算芯片与互联网络（IO / Fabric）
        </div>
        <div className="text-[11px] text-slate-500">
          配置预置或自定义 GPU 微架构参数，以及节点内/跨节点互联拓扑与链路特性。
        </div>
      </div>

      {/* 3-Tab Submenu inside L1 */}
      <div className="grid grid-cols-3 gap-1 p-1 bg-slate-100 rounded-lg">
        {[
          { id: 'compute' as const, label: '计算微架构', icon: Cpu },
          { id: 'io' as const, label: 'IO / 互联网络', icon: Network },
          { id: 'flags' as const, label: '引擎参数', icon: Settings2 },
        ].map((t) => {
          const Icon = t.icon;
          const active = subTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setSubTab(t.id)}
              className={`py-1.5 px-2 text-xs font-medium rounded-md transition-colors inline-flex items-center justify-center gap-1.5 whitespace-nowrap ${
                active
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              <Icon className="w-3.5 h-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {/* ==================== SUB-TAB 1: COMPUTE MICROARCH ==================== */}
      {subTab === 'compute' && (
        <div className="space-y-3.5">
          {/* Predefined vs Custom GPU Mode */}
          <div className="grid grid-cols-2 gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => selectGpuPreset(preset.id)}
              className={`py-1.5 px-2.5 text-xs font-medium rounded transition-colors ${
                gpuArchMode === 'preset'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              预置硬件型号
            </button>
            <button
              type="button"
              onClick={clonePresetToCustom}
              className={`py-1.5 px-2.5 text-xs font-medium rounded transition-colors ${
                gpuArchMode === 'custom'
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Custom GPU Microarch
            </button>
          </div>

          {/* Preset Selector */}
          <div className="flex items-end gap-2">
            <div className="flex-1 min-w-0">
              <label htmlFor="l1-gpu-preset" className="block text-xs font-medium text-slate-700 mb-1">
                {gpuArchMode === 'preset' ? 'GPU Model Preset' : 'Base Architecture Template'}
              </label>
              <select
                id="l1-gpu-preset"
                value={preset.id}
                onChange={(e) => selectGpuPreset(e.target.value)}
                className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
              >
                {GPU_MICROARCH_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>
            {gpuArchMode === 'preset' && (
              <button
                type="button"
                onClick={clonePresetToCustom}
                title="Fork this preset into an editable Custom GPU Microarchitecture"
                className="h-9 px-2.5 inline-flex items-center gap-1 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 border border-slate-300 rounded-md whitespace-nowrap shrink-0"
              >
                <Copy className="w-3.5 h-3.5" />
                Customize
              </button>
            )}
          </div>

          {/* Live Roofline Summary Strip */}
          <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums text-slate-700">
            <div>
              Eff HBM BW: <span className="font-semibold text-slate-900">{(effHbmBw / 1000).toFixed(2)} TB/s</span>
            </div>
            <div>
              FP8 Ridge: <span className="font-semibold text-slate-900">{ridgeFp8.toFixed(0)} FLOP/B</span>
            </div>
            <div>
              XCD Grid:{' '}
              <span className="font-semibold text-slate-900">
                {gpuSpec.xcds}×{Number.isInteger(cusPerXcd) ? cusPerXcd : cusPerXcd.toFixed(1)} CUs
              </span>
            </div>
            <div>
              Cycle .co:{' '}
              <span
                className={`font-semibold ${
                  !isCustomOrTemplate
                    ? 'text-emerald-700'
                    : gpuSpec.isa_family.startsWith('cdna')
                    ? 'text-indigo-700'
                    : 'text-amber-700'
                }`}
              >
                {!isCustomOrTemplate
                  ? '原生 CDNA .co'
                  : gpuSpec.isa_family.startsWith('cdna')
                  ? 'CDNA .co + 自定义微架构覆写'
                  : 'Fast-Analytic 估算'}
              </span>
            </div>
          </div>

          {/* Editable Identity when Custom */}
          {gpuArchMode === 'custom' && (
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label htmlFor="l1-custom-name" className="block text-[11px] font-medium text-slate-700 mb-1">
                  Custom GPU Name
                </label>
                <input
                  id="l1-custom-name"
                  type="text"
                  value={gpuSpec.name}
                  onChange={(e) => updateGpuField({ name: e.target.value })}
                  className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                />
              </div>
              <div>
                <label htmlFor="l1-custom-isa" className="block text-[11px] font-medium text-slate-700 mb-1">
                  ISA Family
                </label>
                <select
                  id="l1-custom-isa"
                  value={gpuSpec.isa_family}
                  onChange={(e) => updateGpuField({ isa_family: e.target.value as GpuIsaFamily })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value="cdna3">cdna3</option>
                  <option value="cdna4">cdna4</option>
                  <option value="hopper">hopper</option>
                  <option value="blackwell">blackwell</option>
                  <option value="custom">custom</option>
                </select>
              </div>
            </div>
          )}

          {/* Core & Die Topology */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Compute Units, Die Topology &amp; Clock
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="l1-cus" className="block text-[11px] text-slate-600 mb-0.5">CUs / SMs</label>
                <input
                  id="l1-cus"
                  type="number"
                  min={1}
                  max={2048}
                  value={gpuSpec.cus}
                  onChange={(e) => updateGpuField({ cus: safeInt(e.target.value, gpuSpec.cus) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-xcds" className="block text-[11px] text-slate-600 mb-0.5">XCDs (Dies)</label>
                <input
                  id="l1-xcds"
                  type="number"
                  min={1}
                  max={32}
                  value={gpuSpec.xcds}
                  onChange={(e) => updateGpuField({ xcds: safeInt(e.target.value, gpuSpec.xcds) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-iods" className="block text-[11px] text-slate-600 mb-0.5">IODs</label>
                <input
                  id="l1-iods"
                  type="number"
                  min={1}
                  max={16}
                  value={gpuSpec.iods}
                  onChange={(e) => updateGpuField({ iods: safeInt(e.target.value, gpuSpec.iods) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-clk" className="block text-[11px] text-slate-600 mb-0.5">Clock (GHz)</label>
                <input
                  id="l1-clk"
                  type="number"
                  step={0.05}
                  value={gpuSpec.clock_ghz}
                  onChange={(e) => updateGpuField({ clock_ghz: safeFloat(e.target.value, gpuSpec.clock_ghz) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-tdp" className="block text-[11px] text-slate-600 mb-0.5">TDP (W)</label>
                <input
                  id="l1-tdp"
                  type="number"
                  step={25}
                  value={gpuSpec.tdp_watts}
                  onChange={(e) => updateGpuField({ tdp_watts: safeFloat(e.target.value, gpuSpec.tdp_watts) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-wave" className="block text-[11px] text-slate-600 mb-0.5">Wave Size</label>
                <select
                  id="l1-wave"
                  value={gpuSpec.wave_size}
                  onChange={(e) => updateGpuField({ wave_size: safeInt(e.target.value, 64) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value={64}>64 (CDNA)</option>
                  <option value={32}>32 (Warp)</option>
                </select>
              </div>
              <div>
                <label htmlFor="l1-simds" className="block text-[11px] text-slate-600 mb-0.5">SIMDs / CU</label>
                <input
                  id="l1-simds"
                  type="number"
                  min={1}
                  max={16}
                  value={gpuSpec.simds_per_cu}
                  onChange={(e) => updateGpuField({ simds_per_cu: safeInt(e.target.value, 4) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-wavescu" className="block text-[11px] text-slate-600 mb-0.5">Waves / CU</label>
                <input
                  id="l1-wavescu"
                  type="number"
                  min={4}
                  max={128}
                  value={gpuSpec.waves_per_cu}
                  onChange={(e) => updateGpuField({ waves_per_cu: safeInt(e.target.value, 32) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-launch" className="block text-[11px] text-slate-600 mb-0.5">Launch (us)</label>
                <input
                  id="l1-launch"
                  type="number"
                  step={0.1}
                  value={gpuSpec.launch_lat_us}
                  onChange={(e) => updateGpuField({ launch_lat_us: safeFloat(e.target.value, 3.2) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>
          </div>

          {/* Matrix / Vector Compute Throughput */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Matrix &amp; Vector Compute Throughput
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="l1-bf16" className="block text-[11px] text-slate-600 mb-0.5">BF16 TFLOPS</label>
                <input
                  id="l1-bf16"
                  type="number"
                  step={50}
                  value={gpuSpec.bf16_tflops}
                  onChange={(e) => updateGpuField({ bf16_tflops: safeFloat(e.target.value, gpuSpec.bf16_tflops) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-fp8" className="block text-[11px] text-slate-600 mb-0.5">FP8 TFLOPS</label>
                <input
                  id="l1-fp8"
                  type="number"
                  step={50}
                  value={gpuSpec.fp8_tflops}
                  onChange={(e) => updateGpuField({ fp8_tflops: safeFloat(e.target.value, gpuSpec.fp8_tflops) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-fp4" className="block text-[11px] text-slate-600 mb-0.5">FP4 TFLOPS</label>
                <input
                  id="l1-fp4"
                  type="number"
                  step={100}
                  value={gpuSpec.fp4_tflops}
                  onChange={(e) => updateGpuField({ fp4_tflops: safeFloat(e.target.value, gpuSpec.fp4_tflops) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-2 items-center">
              <div>
                <label htmlFor="l1-sfu" className="block text-[11px] text-slate-600 mb-0.5">SFU ops/clk/CU</label>
                <input
                  id="l1-sfu"
                  type="number"
                  min={1}
                  max={256}
                  value={gpuSpec.sfu_ops_clk_cu}
                  onChange={(e) => updateGpuField({ sfu_ops_clk_cu: safeFloat(e.target.value, 16) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <label className="flex items-center gap-2 text-xs text-slate-700 pt-4 cursor-pointer">
                <input
                  type="checkbox"
                  checked={gpuSpec.native_fp4}
                  onChange={(e) => updateGpuField({ native_fp4: e.target.checked })}
                  className="rounded border-slate-300"
                />
                Native FP4 Matrix Pipes
              </label>
            </div>
          </div>

          {/* HBM Subsystem */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              HBM Memory Subsystem
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="l1-hbm-gen" className="block text-[11px] text-slate-600 mb-0.5">HBM Gen</label>
                <select
                  id="l1-hbm-gen"
                  value={gpuSpec.hbm_gen}
                  onChange={(e) => updateGpuField({ hbm_gen: e.target.value as HbmGenOption })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value="HBM3">HBM3</option>
                  <option value="HBM3E">HBM3E</option>
                  <option value="HBM4">HBM4</option>
                  <option value="GDDR7">GDDR7</option>
                  <option value="Custom">Custom</option>
                </select>
              </div>
              <div>
                <label htmlFor="l1-hbm-gb" className="block text-[11px] text-slate-600 mb-0.5">Capacity (GB)</label>
                <input
                  id="l1-hbm-gb"
                  type="number"
                  step={16}
                  value={gpuSpec.hbm_gb}
                  onChange={(e) => updateGpuField({ hbm_gb: safeFloat(e.target.value, gpuSpec.hbm_gb) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-hbm-stacks" className="block text-[11px] text-slate-600 mb-0.5">Stacks</label>
                <input
                  id="l1-hbm-stacks"
                  type="number"
                  min={1}
                  max={16}
                  value={gpuSpec.hbm_stacks}
                  onChange={(e) => updateGpuField({ hbm_stacks: safeInt(e.target.value, gpuSpec.hbm_stacks) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-hbm-bw" className="block text-[11px] text-slate-600 mb-0.5">Peak BW (GB/s)</label>
                <input
                  id="l1-hbm-bw"
                  type="number"
                  step={100}
                  value={gpuSpec.hbm_peak_gbps}
                  onChange={(e) => updateGpuField({ hbm_peak_gbps: safeFloat(e.target.value, gpuSpec.hbm_peak_gbps) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-hbm-eff" className="block text-[11px] text-slate-600 mb-0.5">Stream Eff</label>
                <input
                  id="l1-hbm-eff"
                  type="number"
                  step={0.01}
                  value={gpuSpec.hbm_stream_eff}
                  onChange={(e) => updateGpuField({ hbm_stream_eff: safeFloat(e.target.value, 0.85) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-hbm-lat" className="block text-[11px] text-slate-600 mb-0.5">Latency (ns)</label>
                <input
                  id="l1-hbm-lat"
                  type="number"
                  step={10}
                  value={gpuSpec.hbm_lat_ns}
                  onChange={(e) => updateGpuField({ hbm_lat_ns: safeFloat(e.target.value, 350) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>
          </div>

          {/* Caches, LDS & Register File */}
          <div className="space-y-2 pt-2 border-t border-slate-100">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              VGPR, LDS, L1 / L2 / MALL Cache Hierarchy
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="l1-vgpr" className="block text-[11px] text-slate-600 mb-0.5">VGPR / SIMD</label>
                <input
                  id="l1-vgpr"
                  type="number"
                  step={64}
                  value={gpuSpec.vgprs_per_simd}
                  onChange={(e) => updateGpuField({ vgprs_per_simd: safeInt(e.target.value, 512) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-lds" className="block text-[11px] text-slate-600 mb-0.5">LDS (KB/CU)</label>
                <input
                  id="l1-lds"
                  type="number"
                  step={16}
                  value={gpuSpec.lds_kb_per_cu}
                  onChange={(e) => updateGpuField({ lds_kb_per_cu: safeInt(e.target.value, 64) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-mshr" className="block text-[11px] text-slate-600 mb-0.5">L1 MSHR</label>
                <input
                  id="l1-mshr"
                  type="number"
                  step={16}
                  value={gpuSpec.l1_mshr}
                  onChange={(e) => updateGpuField({ l1_mshr: safeInt(e.target.value, 128) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-l2mb" className="block text-[11px] text-slate-600 mb-0.5">L2 Total (MB)</label>
                <input
                  id="l1-l2mb"
                  type="number"
                  step={4}
                  value={gpuSpec.l2_mb_total}
                  onChange={(e) => updateGpuField({ l2_mb_total: safeFloat(e.target.value, 32) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-l2bw" className="block text-[11px] text-slate-600 mb-0.5">L2 BW (GB/s)</label>
                <input
                  id="l1-l2bw"
                  type="number"
                  step={1000}
                  value={gpuSpec.l2_bw_gbps}
                  onChange={(e) => updateGpuField({ l2_bw_gbps: safeFloat(e.target.value, 34406) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-mall" className="block text-[11px] text-slate-600 mb-0.5">MALL/L3 (MB)</label>
                <input
                  id="l1-mall"
                  type="number"
                  step={16}
                  value={gpuSpec.mall_mb}
                  onChange={(e) => updateGpuField({ mall_mb: safeFloat(e.target.value, 256) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-mallbw" className="block text-[11px] text-slate-600 mb-0.5">MALL BW (GB/s)</label>
                <input
                  id="l1-mallbw"
                  type="number"
                  step={500}
                  value={gpuSpec.mall_bw_gbps}
                  onChange={(e) => updateGpuField({ mall_bw_gbps: safeFloat(e.target.value, 17203) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-sdf" className="block text-[11px] text-slate-600 mb-0.5">SDF Lanes</label>
                <input
                  id="l1-sdf"
                  type="number"
                  min={1}
                  max={32}
                  value={gpuSpec.sdf_lanes}
                  onChange={(e) => updateGpuField({ sdf_lanes: safeInt(e.target.value, 4) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="l1-l1kb" className="block text-[11px] text-slate-600 mb-0.5">L1 (KB/CU)</label>
                <input
                  id="l1-l1kb"
                  type="number"
                  step={16}
                  value={gpuSpec.l1_kb_per_cu}
                  onChange={(e) => updateGpuField({ l1_kb_per_cu: safeInt(e.target.value, 32) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>
          </div>
        </div>
      )}

      {/* ==================== SUB-TAB 2: IO / INTERCONNECT FABRIC ==================== */}
      {subTab === 'io' && (
        <div className="space-y-3.5">
          {/* Live Fabric Summary Strip */}
          <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md grid grid-cols-2 gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums text-slate-700">
            <div>
              Scale-Up Egress:{' '}
              <span className="font-semibold text-slate-900">
                {suAggUnidirGbs.toFixed(0)} GB/s ({suAggEffGbs.toFixed(0)} eff)
              </span>
            </div>
            <div>
              Scale-Out/GPU: <span className="font-semibold text-slate-900">{soAggGbs.toFixed(0)} GB/s</span>
            </div>
            <div>
              Link BDP vs Credit:{' '}
              <span
                className={`font-semibold ${
                  io.scale_up_credit_kb < bdpPerLinkKb ? 'text-amber-700' : 'text-emerald-700'
                }`}
              >
                {bdpPerLinkKb.toFixed(1)} KB / {io.scale_up_credit_kb} KB
              </span>
            </div>
            <div>
              1-Way Hop:{' '}
              <span className="font-semibold text-slate-900">
                {((io.scale_up_link_lat_ns + io.scale_up_switch_lat_ns) / 1000).toFixed(2)} us
              </span>
            </div>
          </div>

          {/* Scale-Up Link Section */}
          <div className="space-y-2.5">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Scale-Up Fabric (Intra-Node / Pod: xGMI · NVLink · UALink · SUE · PCIe · Custom)
            </div>
            <div>
              <label htmlFor="io-su-preset" className="block text-xs font-medium text-slate-700 mb-1">
                Scale-Up Link Technology Preset
              </label>
              <select
                id="io-su-preset"
                value={io.scale_up_preset}
                onChange={(e) => selectScaleUpPreset(e.target.value)}
                className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
              >
                {IO_SCALE_UP_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
              <p className="text-[11px] text-slate-500 mt-1">
                {IO_SCALE_UP_PRESETS.find((p) => p.id === io.scale_up_preset)?.description}
              </p>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor="io-su-tech" className="block text-[11px] text-slate-600 mb-0.5">
                  Link Label (e.g. UCLink / SUE)
                </label>
                <input
                  id="io-su-tech"
                  type="text"
                  value={io.scale_up_tech}
                  onChange={(e) => updateIo({ scale_up_tech: e.target.value })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                />
              </div>
              <div>
                <label htmlFor="io-su-topo" className="block text-[11px] text-slate-600 mb-0.5">
                  Scale-Up Topology
                </label>
                <select
                  id="io-su-topo"
                  value={io.scale_up_topology}
                  onChange={(e) => updateIo({ scale_up_topology: e.target.value as ScaleUpTopology })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value="full_mesh">full_mesh</option>
                  <option value="nvswitch_full_bisection">nvswitch_full_bisection</option>
                  <option value="pod_switch_single_hop">pod_switch_single_hop</option>
                  <option value="pcie_switch_tree">pcie_switch_tree</option>
                  <option value="ring_2d">ring_2d</option>
                  <option value="custom">custom</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="io-su-links" className="block text-[11px] text-slate-600 mb-0.5">Links / GPU</label>
                <input
                  id="io-su-links"
                  type="number"
                  min={1}
                  max={64}
                  value={io.scale_up_links_per_gpu}
                  onChange={(e) => updateIo({ scale_up_links_per_gpu: safeInt(e.target.value, 7) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-bw" className="block text-[11px] text-slate-600 mb-0.5">BW/Link (GB/s)</label>
                <input
                  id="io-su-bw"
                  type="number"
                  step={2}
                  value={io.scale_up_bw_per_link_gbs}
                  onChange={(e) => updateIo({ scale_up_bw_per_link_gbs: safeFloat(e.target.value, 64) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-eff" className="block text-[11px] text-slate-600 mb-0.5">Wire Eff (0-1)</label>
                <input
                  id="io-su-eff"
                  type="number"
                  step={0.01}
                  value={io.scale_up_wire_eff}
                  onChange={(e) => updateIo({ scale_up_wire_eff: safeFloat(e.target.value, 0.753) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-flit" className="block text-[11px] text-slate-600 mb-0.5">FLIT / Frame (B)</label>
                <input
                  id="io-su-flit"
                  type="number"
                  step={64}
                  value={io.scale_up_flit_bytes}
                  onChange={(e) => updateIo({ scale_up_flit_bytes: safeInt(e.target.value, 128) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-lat" className="block text-[11px] text-slate-600 mb-0.5">Link Lat (ns)</label>
                <input
                  id="io-su-lat"
                  type="number"
                  step={25}
                  value={io.scale_up_link_lat_ns}
                  onChange={(e) => updateIo({ scale_up_link_lat_ns: safeFloat(e.target.value, 450) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-swlat" className="block text-[11px] text-slate-600 mb-0.5">Switch Lat (ns)</label>
                <input
                  id="io-su-swlat"
                  type="number"
                  step={25}
                  value={io.scale_up_switch_lat_ns}
                  onChange={(e) => updateIo({ scale_up_switch_lat_ns: safeFloat(e.target.value, 0) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-cred" className="block text-[11px] text-slate-600 mb-0.5">Credit Buf (KB)</label>
                <input
                  id="io-su-cred"
                  type="number"
                  step={32}
                  value={io.scale_up_credit_kb}
                  onChange={(e) => updateIo({ scale_up_credit_kb: safeInt(e.target.value, 64) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-loss" className="block text-[11px] text-slate-600 mb-0.5">Pkt Loss (0-0.05)</label>
                <input
                  id="io-su-loss"
                  type="number"
                  step={0.001}
                  value={io.scale_up_packet_loss_rate}
                  onChange={(e) => updateIo({ scale_up_packet_loss_rate: safeFloat(e.target.value, 0) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-su-retry" className="block text-[11px] text-slate-600 mb-0.5">Retry Lat (us)</label>
                <input
                  id="io-su-retry"
                  type="number"
                  step={0.2}
                  value={io.scale_up_retry_lat_us}
                  onChange={(e) => updateIo({ scale_up_retry_lat_us: safeFloat(e.target.value, 1.2) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label htmlFor="io-su-fmt" className="block text-[11px] text-slate-600 mb-0.5">Transport Format</label>
                <select
                  id="io-su-fmt"
                  value={io.scale_up_transport_format}
                  onChange={(e) => updateIo({ scale_up_transport_format: e.target.value })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value="if_128b_flit_rsfec">IF 128B FLIT + RS-FEC</option>
                  <option value="nvlink_256b_flit">NVLink 256B FLIT</option>
                  <option value="ualink_680b_flit">UALink 680B FLIT (802.3dj)</option>
                  <option value="sue_2kb_packed_eth">SUE 2KB Dynamic Packed Eth</option>
                  <option value="pcie_tlp_128b130b">PCIe5 TLP 128b/130b</option>
                  <option value="pcie6_256b_flit_fec">PCIe6 256B FLIT + FEC</option>
                  <option value="custom_flit">Custom Framing / Optical</option>
                </select>
              </div>
              <div>
                <label htmlFor="io-su-fc" className="block text-[11px] text-slate-600 mb-0.5">Flow Control</label>
                <select
                  id="io-su-fc"
                  value={io.scale_up_flow_control}
                  onChange={(e) => updateIo({ scale_up_flow_control: e.target.value as ScaleUpFlowControl })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                >
                  <option value="cbfc_llr">CBFC + LLR (Lossless)</option>
                  <option value="cbfc_pfc_ecn">CBFC / PFC + ECN</option>
                  <option value="credit_based">Credit-Based (PCIe/IB)</option>
                  <option value="best_effort">Best Effort (Lossy)</option>
                </select>
              </div>
            </div>
          </div>

          {/* Scale-Out & Collective Engine */}
          <div className="space-y-2.5 pt-3 border-t border-slate-100">
            <div className="text-[11px] font-semibold uppercase tracking-wide text-slate-500">
              Scale-Out Network (RoCEv2 · InfiniBand · UEC) &amp; Collective Algorithm
            </div>
            <div>
              <label htmlFor="io-so-preset" className="block text-xs font-medium text-slate-700 mb-1">
                Scale-Out Fabric Preset
              </label>
              <select
                id="io-so-preset"
                value={io.scale_out_preset}
                onChange={(e) => selectScaleOutPreset(e.target.value)}
                className="w-full h-9 px-2.5 text-xs bg-white border border-slate-300 rounded-md text-slate-900"
              >
                {IO_SCALE_OUT_PRESETS.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.label}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div>
                <label htmlFor="io-gpn" className="block text-[11px] text-slate-600 mb-0.5">GPUs / Node</label>
                <input
                  id="io-gpn"
                  type="number"
                  min={1}
                  max={72}
                  value={io.gpus_per_node}
                  onChange={(e) => updateIo({ gpus_per_node: safeInt(e.target.value, 8) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-nics" className="block text-[11px] text-slate-600 mb-0.5">NICs / GPU</label>
                <input
                  id="io-nics"
                  type="number"
                  min={1}
                  max={8}
                  value={io.scale_out_nics_per_gpu}
                  onChange={(e) => updateIo({ scale_out_nics_per_gpu: safeInt(e.target.value, 1) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-nic-bw" className="block text-[11px] text-slate-600 mb-0.5">BW/NIC (GB/s)</label>
                <input
                  id="io-nic-bw"
                  type="number"
                  step={10}
                  value={io.scale_out_bw_per_nic_gbs}
                  onChange={(e) => updateIo({ scale_out_bw_per_nic_gbs: safeFloat(e.target.value, 50) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-mtu" className="block text-[11px] text-slate-600 mb-0.5">MTU (Bytes)</label>
                <input
                  id="io-mtu"
                  type="number"
                  step={512}
                  value={io.scale_out_mtu_bytes}
                  onChange={(e) => updateIo({ scale_out_mtu_bytes: safeInt(e.target.value, 4096) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-so-buf" className="block text-[11px] text-slate-600 mb-0.5">Switch Buf (MB)</label>
                <input
                  id="io-so-buf"
                  type="number"
                  step={16}
                  value={io.scale_out_buffer_mb}
                  onChange={(e) => updateIo({ scale_out_buffer_mb: safeInt(e.target.value, 64) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-so-loss" className="block text-[11px] text-slate-600 mb-0.5">RDMA Loss</label>
                <input
                  id="io-so-loss"
                  type="number"
                  step={0.001}
                  value={io.scale_out_packet_loss_rate}
                  onChange={(e) => updateIo({ scale_out_packet_loss_rate: safeFloat(e.target.value, 0) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-so-hop" className="block text-[11px] text-slate-600 mb-0.5">NIC Hop (us)</label>
                <input
                  id="io-so-hop"
                  type="number"
                  step={0.1}
                  value={io.scale_out_hop_lat_us}
                  onChange={(e) => updateIo({ scale_out_hop_lat_us: safeFloat(e.target.value, 1.4) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-so-sw" className="block text-[11px] text-slate-600 mb-0.5">Leaf Switch (us)</label>
                <input
                  id="io-so-sw"
                  type="number"
                  step={0.1}
                  value={io.scale_out_switch_lat_us}
                  onChange={(e) => updateIo({ scale_out_switch_lat_us: safeFloat(e.target.value, 0.8) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
              <div>
                <label htmlFor="io-ecn" className="block text-[11px] text-slate-600 mb-0.5">ECN Max Prob</label>
                <input
                  id="io-ecn"
                  type="number"
                  step={0.05}
                  value={io.ecn_max_prob}
                  onChange={(e) => updateIo({ ecn_max_prob: safeFloat(e.target.value, 0.5) })}
                  className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                />
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2 pt-1">
              <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={io.dcqcn_enabled}
                  onChange={(e) => updateIo({ dcqcn_enabled: e.target.checked })}
                  className="rounded border-slate-300"
                />
                DCQCN
              </label>
              <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={io.pfc_enabled}
                  onChange={(e) => updateIo({ pfc_enabled: e.target.checked })}
                  className="rounded border-slate-300"
                />
                PFC
              </label>
              <label className="flex items-center gap-1.5 text-xs text-slate-700 cursor-pointer">
                <input
                  type="checkbox"
                  checked={io.comm_compute_overlap}
                  onChange={(e) => updateIo({ comm_compute_overlap: e.target.checked })}
                  className="rounded border-slate-300"
                />
                Overlap
              </label>
            </div>
          </div>
        </div>
      )}

      {/* ==================== SUB-TAB 3: SIMULATOR ENGINE FLAGS ==================== */}
      {subTab === 'flags' && (() => {
        const accelTier: AccelTier = config.accel_tier ?? 'zero_loss';
        const adaptiveScale = config.adaptive_xcd_scale ?? 1;
        const fastWindowMult = config.fast_window_mult ?? 1.0;
        return (
        <div className="space-y-3.5">
          {/* Acceleration Tier Toggle */}
          <div className="space-y-1.5">
            <label className="block text-xs font-medium text-slate-700">
              仿真精度与加速模式 (<code className="font-mono text-[11px]">--accel-tier</code>)
              <ParamHelp tip="精确无损逐周期完整执行所有算子；快速近似允许对相似形状使用分段代理加速（误差 ≤1%）。" />
            </label>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 p-1 bg-slate-100 rounded-md">
              <button
                type="button"
                data-testid="l1-accel-tier-zero-loss"
                onClick={() => onConfigChange({ ...config, accel_tier: 'zero_loss' })}
                className={`px-3 py-2 text-left rounded transition-colors ${
                  accelTier === 'zero_loss'
                    ? 'bg-white text-slate-900 shadow-xs border border-emerald-200'
                    : 'text-slate-600 hover:text-slate-900 border border-transparent'
                }`}
              >
                <div className="text-xs font-semibold flex items-center gap-1.5">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      accelTier === 'zero_loss' ? 'bg-emerald-600' : 'bg-slate-400'
                    }`}
                  />
                  精确无损（默认）
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  逐周期全量仿真，严格确定性
                </div>
              </button>
              <button
                type="button"
                data-testid="l1-accel-tier-near-lossless"
                onClick={() => onConfigChange({ ...config, accel_tier: 'near_lossless' })}
                className={`px-3 py-2 text-left rounded transition-colors ${
                  accelTier === 'near_lossless'
                    ? 'bg-white text-slate-900 shadow-xs border border-amber-300'
                    : 'text-slate-600 hover:text-slate-900 border border-transparent'
                }`}
              >
                <div className="text-xs font-semibold flex items-center gap-1.5">
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      accelTier === 'near_lossless' ? 'bg-amber-500' : 'bg-slate-400'
                    }`}
                  />
                  快速近似
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  允许 ≤1% 误差的分段代理加速与抽检
                </div>
              </button>
            </div>
          </div>

          <div>
            <label className="block text-xs font-medium text-slate-700 mb-1">
              硬件机理校准（Empirical Calibration）
              <ParamHelp tip="加载真实 GPU 微基准校准参数（L2/HBM 带宽、MFMA 流水线与功耗频率模型），关闭则使用纯理论硬件参数。" />
            </label>
            <div className="grid grid-cols-2 gap-1 p-0.5 bg-slate-100 rounded-md h-9 max-w-xs">
              <button
                type="button"
                onClick={() => onConfigChange({ ...config, no_cal: false })}
                className={`text-xs font-medium rounded ${
                  !config.no_cal ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-500'
                }`}
              >
                启用校准 (with-cal)
              </button>
              <button
                type="button"
                onClick={() => onConfigChange({ ...config, no_cal: true })}
                className={`text-xs font-medium rounded ${
                  config.no_cal ? 'bg-slate-900 text-white' : 'text-slate-500'
                }`}
              >
                关闭校准 (no-cal)
              </button>
            </div>
          </div>

          <div>
            <label htmlFor="l1-calfile" className="block text-xs font-medium text-slate-700 mb-1">
              校准 JSON 路径 (<code className="font-mono text-[11px]">--cal-file</code>)
            </label>
            <input
              id="l1-calfile"
              type="text"
              value={config.cal_file}
              onChange={(e) => onConfigChange({ ...config, cal_file: e.target.value })}
              placeholder="默认: modules/microarch/config/calibration.json"
              className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md"
            />
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div>
              <label htmlFor="l1-threads" className="block text-xs font-medium text-slate-700 mb-1">
                单 Worker OpenMP 线程数（0 = 自动上限）
                <ParamHelp tip="每个 C++ 微架构仿真进程使用的 CPU 线程数；填 0 时根据宿主机核数与 GPU/XCD 数自动分配。" />
              </label>
              <input
                id="l1-threads"
                type="number"
                min={0}
                max={128}
                value={config.threads}
                onChange={(e) =>
                  onConfigChange({ ...config, threads: safeInt(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
              />
              <p className="text-[10px] text-slate-500 mt-1 font-mono">
                0 = 智能自动上限 min(hw, min(8, gpus×xcds))
              </p>
            </div>
            <div>
              <label htmlFor="l1-workers" className="block text-xs font-medium text-slate-700 mb-1">
                并发 Worker 数（0 = 自动）
                <ParamHelp tip="同时并行运行的算子仿真进程数；填 0 时按宿主机可用 CPU 与内存预算自动规划。" />
              </label>
              <input
                id="l1-workers"
                type="number"
                min={0}
                max={64}
                value={config.workers}
                onChange={(e) =>
                  onConfigChange({ ...config, workers: safeInt(e.target.value, 0) })
                }
                className="w-full h-9 px-2.5 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
              />
            </div>
          </div>

          {/* L1 Subjective Tuning Coefficient: ISA Efficiency Calibration Multiplier */}
          <div className="p-2.5 bg-slate-50 border border-slate-200 rounded-md space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="l1-isa-eta-scale" className="text-xs font-medium text-slate-800">
                L1 指令效率修正系数 (<code className="font-mono text-[10px] text-slate-500">isa_eta_scale</code>)
                <ParamHelp tip="单卡算子执行效率全局缩放倍率：1.0 为实测基准；调小偏保守（耗时拉长），调大偏乐观（耗时缩短）。" />
              </label>
              <span className="text-[10px] font-mono text-slate-500">默认 1.0（基准无缩放）</span>
            </div>
            <div className="flex items-center gap-3">
              <input
                id="l1-isa-eta-scale"
                type="number"
                min={0.5}
                max={1.5}
                step={0.05}
                value={config.sim_tuning?.isa_eta_scale ?? 1.0}
                onChange={(e) => {
                  const v = Math.max(0.5, Math.min(1.5, safeFloat(e.target.value, 1.0)));
                  onConfigChange({
                    ...config,
                    sim_tuning: { ...(config.sim_tuning ?? {}), isa_eta_scale: v },
                  });
                }}
                className="w-24 h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
              />
              <span className="text-[11px] text-slate-500">
                用于敏感性分析：小于 1.0 模拟更保守的频率/执行效率，大于 1.0 模拟更乐观的硬件表现。
              </span>
            </div>
          </div>

          {/* Persistent SQLite WAL Cache */}
          <label className="flex items-start gap-2 p-2.5 bg-slate-50 border border-slate-200 rounded-md text-xs text-slate-700 cursor-pointer select-none">
            <input
              id="l1-persistent-cache"
              data-testid="l1-persistent-cache-checkbox"
              type="checkbox"
              checked={Boolean(config.persistent_cache_enabled)}
              onChange={(e) =>
                onConfigChange({ ...config, persistent_cache_enabled: e.target.checked })
              }
              className="mt-0.5 rounded border-slate-300 text-slate-900 focus:ring-slate-900"
            />
            <span>
              <span className="font-medium text-slate-900">
                跨进程 SQLite WAL 持久化缓存
              </span>{' '}
              <code className="font-mono text-[10px] text-slate-500">
                HSIM_PERSISTENT_CACHE_DIR
              </code>
              <span className="block text-[11px] text-slate-500 mt-0.5">
                默认关闭；开启后将跨进程复用经 SHA-256 指纹校验的算子仿真结果。
              </span>
            </span>
          </label>

          {/* Collapsible Advanced Diagnostics & Optional Layer 2 Near-Lossless Params */}
          <div className="border border-slate-200 rounded-md overflow-hidden">
            <button
              type="button"
              data-testid="l1-advanced-diag-toggle"
              aria-expanded={showAdvancedL1}
              onClick={() => setShowAdvancedL1((v) => !v)}
              className="w-full px-3 py-2 bg-slate-50 hover:bg-slate-100 flex items-center justify-between gap-2 text-xs font-medium text-slate-800 transition-colors"
            >
              <span className="inline-flex items-center gap-1.5">
                {showAdvancedL1 ? (
                  <ChevronDown className="w-3.5 h-3.5 text-slate-500" />
                ) : (
                  <ChevronRight className="w-3.5 h-3.5 text-slate-500" />
                )}
                <span>高级诊断与可选近似加速参数 (L1)</span>
              </span>
              <span className="text-[10px] font-mono text-slate-500">
                默认关闭 · 通信/同步算子自动禁用
              </span>
            </button>

            {showAdvancedL1 && (
              <div
                data-testid="l1-advanced-diag-panel"
                className="p-3 bg-white border-t border-slate-200 space-y-3"
              >
                <p className="text-[11px] text-amber-800 bg-amber-50 border border-amber-200 rounded px-2.5 py-1.5">
                  以下诊断与可选近似加速参数默认全部关闭；启用后遇到通信/同步算子将自动禁用近似以保障精度与确定性。
                </p>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                    <input
                      id="l1-backend-serial"
                      type="checkbox"
                      checked={Boolean(config.backend_serial)}
                      onChange={(e) =>
                        onConfigChange({ ...config, backend_serial: e.target.checked })
                      }
                      className="mt-0.5 rounded border-slate-300 text-slate-900"
                    />
                    <span>
                      <span className="font-medium text-slate-900">串行诊断后端</span>{' '}
                      <code className="font-mono text-[10px] text-slate-500">--backend-serial</code>
                      <span className="block text-[10px] text-slate-500">
                        退回单线程串行执行以对比 Bit-Exact 确定性。
                      </span>
                    </span>
                  </label>

                  <label className="flex items-start gap-2 text-xs text-slate-700 cursor-pointer select-none">
                    <input
                      id="l1-steady-early-stop"
                      type="checkbox"
                      checked={Boolean(config.steady_early_stop)}
                      onChange={(e) =>
                        onConfigChange({ ...config, steady_early_stop: e.target.checked })
                      }
                      className="mt-0.5 rounded border-slate-300 text-slate-900"
                    />
                    <span>
                      <span className="font-medium text-slate-900">稳态早停</span>{' '}
                      <code className="font-mono text-[10px] text-slate-500">
                        --steady-early-stop
                      </code>
                      <span className="block text-[10px] text-slate-500">
                        默认关闭；通信/同步算子自动禁用。
                      </span>
                    </span>
                  </label>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2 border-t border-slate-100">
                  <div>
                    <label
                      htmlFor="l1-adaptive-xcd-scale"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      自适应 XCD 缩放{' '}
                      <code className="font-mono text-[10px] text-slate-500">
                        --adaptive-xcd-scale
                      </code>
                    </label>
                    <select
                      id="l1-adaptive-xcd-scale"
                      value={adaptiveScale}
                      onChange={(e) =>
                        onConfigChange({
                          ...config,
                          adaptive_xcd_scale: safeInt(e.target.value, 1) as 1 | 2 | 4 | 8,
                        })
                      }
                      className="w-full h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md"
                    >
                      <option value={1}>1 (关闭 · 默认全量)</option>
                      <option value={2}>2 (2x 缩采样)</option>
                      <option value={4}>4 (4x 缩采样)</option>
                      <option value={8}>8 (8x 缩采样)</option>
                    </select>
                  </div>

                  <div>
                    <label
                      htmlFor="l1-fast-window-mult"
                      className="block text-xs font-medium text-slate-700 mb-1"
                    >
                      长循环快进窗口倍率{' '}
                      <code className="font-mono text-[10px] text-slate-500">
                        --fast-window
                      </code>
                    </label>
                    <div className="flex items-center gap-2">
                      <input
                        id="l1-fast-window-mult"
                        type="number"
                        min={1.0}
                        max={2.0}
                        step={0.1}
                        value={fastWindowMult}
                        onChange={(e) => {
                          const raw = safeFloat(e.target.value, 1.0);
                          const clamped = Math.max(1.0, Math.min(2.0, Math.round(raw * 10) / 10));
                          onConfigChange({ ...config, fast_window_mult: clamped });
                        }}
                        className="w-24 h-8 px-2 text-xs font-mono bg-white border border-slate-300 rounded-md tabular-nums"
                      />
                      <input
                        type="range"
                        aria-label="M4 --fast-window 滑块"
                        min={1.0}
                        max={2.0}
                        step={0.1}
                        value={fastWindowMult}
                        onChange={(e) =>
                          onConfigChange({
                            ...config,
                            fast_window_mult: safeFloat(e.target.value, 1.0),
                          })
                        }
                        className="flex-1 accent-slate-900"
                      />
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {catalog.host_resources && (
            <div className="p-3 bg-slate-50 border border-slate-200 rounded-md text-[11px] font-mono text-slate-600 leading-relaxed">
              宿主机自动调优基线: {catalog.host_resources.summary} · 引擎基线:{' '}
              <span className="text-slate-800">
                heterosim_cpu 常驻进程池 + 二进制缓存内存映射 + 多核并行
              </span>{' '}
              · 引擎二进制{' '}
              {catalog.has_heterosim_cpu ? '已就绪 (heterosim_cpu)' : '首次 Cycle 运行时自动编译'}
            </div>
          )}
        </div>
        );
      })()}
    </div>
  );
};
