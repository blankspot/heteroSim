import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Network,
  Play,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type {
  IoM0InventoryDto,
  IoMicroarchStudyPayload,
  IoMicroarchVerificationPayload,
  IoStudyConfigDto,
  IoStudyPayload,
  IoVerificationPayload,
} from '../types';
import { triggerBlobDownload } from '../utils/download';
import { useI18n } from '../i18n/I18nContext';

const DEFAULT_IO_CONFIG: IoStudyConfigDto = {
  hardware_id: 'cdna4_mi355x_xgmi',
  kernel_path: 'aiter_megamoe_fused',
  phase: 'decode',
  transport: 'lsa',
  num_ranks: 8,
  num_experts: 256,
  top_k: 8,
  tokens_per_rank: 32,
  hidden_dim: 7168,
  moe_inter_dim: 2048,
  dtype: 'fp8',
  routing_dist: 'hot_experts',
  hot_experts_count: 4,
  hot_experts_share: 0.75,
  zipf_alpha: 1.0,
  eplb_enabled: false,
  redundant_experts: 32,
  seed: 42,
  va_mode: 'structured',
  page_size_kb: 2048,
  compute_partition: 'SPX',
  memory_partition: 'NPS1',
  address_port_hash: 'nuna_locality_aware',
  cu_placement: 'xcd_striped',
  use_write_through_sync: true,
  fuse_shared_expert: false,
  bg_kv_gbps: 0,
  qos_vc_isolation: true,
  engine: 'analytic',
  sim_scale: 'full',
};

type SubTabId = 'stalls' | 'routing_va' | 'verification';

const STALL_LABELS: Array<{ key: keyof IoStudyPayload['result']['stall_breakdown_us']; label: string; color: string }> = [
  { key: 'compute_active', label: 'Compute Active (MFMA/ALU)', color: '#0f172a' },
  { key: 'wait_vmcnt', label: 'wait_vmcnt (Fabric IO)', color: '#be123c' },
  { key: 'wait_flag_spin', label: 'wait_flag_spin (Sync/Skew)', color: '#d97706' },
  { key: 'wait_release_ack', label: 'wait_release_ack (Fence/Release)', color: '#ea580c' },
  { key: 'wait_hbm', label: 'wait_hbm (Weights/KV)', color: '#2563eb' },
  { key: 'wait_inter_iod', label: 'wait_inter_iod (NUNA Cross-IOD)', color: '#7c3aed' },
  { key: 'wait_credit', label: 'wait_credit (Incast/KV QoS)', color: '#0d9488' },
  { key: 'kernel_launch', label: 'Kernel Launch / Ticket Gate', color: '#64748b' },
];

export const IoModelingView: React.FC = () => {
  const { t } = useI18n();
  const [cfg, setCfg] = useState<IoStudyConfigDto>(DEFAULT_IO_CONFIG);
  const [study, setStudy] = useState<IoStudyPayload | null>(null);
  const [microStudy, setMicroStudy] = useState<IoMicroarchStudyPayload | null>(null);
  const [verification, setVerification] = useState<IoVerificationPayload | null>(null);
  const [microVerification, setMicroVerification] = useState<IoMicroarchVerificationPayload | null>(null);
  const [m0Inventory, setM0Inventory] = useState<IoM0InventoryDto | null>(null);
  const [subTab, setSubTab] = useState<SubTabId>('stalls');
  const [loading, setLoading] = useState(false);
  const [verifying, setVerifying] = useState(false);
  const [exporting, setExporting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [exportNotice, setExportNotice] = useState<string | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [showCli, setShowCli] = useState(false);
  const [showCppDetails, setShowCppDetails] = useState(false);
  const [copiedCli, setCopiedCli] = useState(false);

  const isMicroarch = cfg.engine === 'microarch';

  const ioCliCommand = useMemo(() => {
    const parts = [
      'python3 -m modules.kernel_isa.src.io_modeling_studio',
      `--engine ${cfg.engine ?? 'analytic'}`,
      `--hardware ${cfg.hardware_id}`,
      `--kernel-path ${cfg.kernel_path}`,
      `--transport ${cfg.transport}`,
      `--phase ${cfg.phase}`,
      `--tokens-per-rank ${cfg.tokens_per_rank}`,
      `--routing-dist ${cfg.routing_dist}`,
      `--address-port-hash ${cfg.address_port_hash}`,
      `--memory-partition ${cfg.memory_partition}`,
    ];
    if (cfg.bg_kv_gbps > 0) parts.push(`--bg-kv-gbps ${cfg.bg_kv_gbps}`);
    if (cfg.eplb_enabled) parts.push('--eplb');
    if (!cfg.use_write_through_sync) parts.push('--no-write-through-sync');
    if (!cfg.qos_vc_isolation) parts.push('--no-qos-vc-isolation');
    if (cfg.engine === 'microarch' && cfg.sim_scale) parts.push(`--sim-scale ${cfg.sim_scale}`);
    return parts.join(' ');
  }, [cfg]);

  const handleCopyIoCli = () => {
    void navigator.clipboard?.writeText(ioCliCommand).then(() => {
      setCopiedCli(true);
      window.setTimeout(() => setCopiedCli(false), 1500);
    });
  };

  const runStudy = useCallback(async (nextCfg: IoStudyConfigDto) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/io-modeling/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(nextCfg),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (nextCfg.engine === 'microarch' || data.engine === 'microarch') {
        setMicroStudy(data as IoMicroarchStudyPayload);
      } else {
        setStudy(data as IoStudyPayload);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to run unified IO co-simulation');
    } finally {
      setLoading(false);
    }
  }, []);

  const runVerify = useCallback(async (nextCfg: IoStudyConfigDto) => {
    setVerifying(true);
    setError(null);
    try {
      const resp = await fetch('/api/io-modeling/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(nextCfg),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      if (nextCfg.engine === 'microarch' || data.engine === 'microarch') {
        setMicroVerification(data as IoMicroarchVerificationPayload);
      } else {
        setVerification(data as IoVerificationPayload);
      }
      setSubTab('verification');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Verification suite failed');
    } finally {
      setVerifying(false);
    }
  }, []);

  const exportPerfetto = useCallback(async () => {
    setExporting(true);
    setExportNotice(null);
    try {
      const resp = await fetch('/api/io-modeling/perfetto', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      const fname = `hsim_io_${cfg.engine ?? 'analytic'}_${cfg.hardware_id}_${cfg.kernel_path}_${cfg.phase}.perfetto.json`;
      triggerBlobDownload(JSON.stringify(data, null, 2), fname, 'application/json;charset=utf-8');
      setExportNotice(`Exported ${fname} (${Array.isArray(data.traceEvents) ? data.traceEvents.length : 0} events) — open in ui.perfetto.dev`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Perfetto export failed');
    } finally {
      setExporting(false);
    }
  }, [cfg]);

  const exportAstraSim3 = useCallback(async () => {
    setExporting(true);
    setExportNotice(null);
    try {
      const resp = await fetch('/api/io-modeling/astrasim3', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cfg),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      const fname = `hsim_io_${cfg.engine ?? 'analytic'}_${cfg.hardware_id}_${cfg.kernel_path}.astrasim3.json`;
      triggerBlobDownload(JSON.stringify(data, null, 2), fname, 'application/json;charset=utf-8');
      setExportNotice(`Exported ${fname} (ASTRA-sim 3.0 device-initiated primitive tracks)`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ASTRA-sim 3.0 export failed');
    } finally {
      setExporting(false);
    }
  }, [cfg]);

  useEffect(() => {
    runStudy(DEFAULT_IO_CONFIG);
    fetch('/api/io-modeling/m0-inventory')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setM0Inventory(d as IoM0InventoryDto);
      })
      .catch(() => {});
  }, [runStudy]);

  const stallChartData = useMemo(() => {
    if (!study) return [];
    const sb = study.result.stall_breakdown_us;
    return STALL_LABELS.map((item) => ({
      name: item.label,
      us: sb[item.key] ?? 0,
      color: item.color,
    })).filter((d) => d.us > 0.01);
  }, [study]);

  const rankRecvChartData = useMemo(() => {
    if (!study) return [];
    const mean =
      study.routing.rank_recv_tokens.reduce((a, b) => a + b, 0) /
      Math.max(1, study.routing.rank_recv_tokens.length);
    return study.routing.rank_recv_tokens.map((toks, idx) => ({
      rank: `Rank ${idx}`,
      tokens: toks,
      isHot: toks > mean * 1.25,
    }));
  }, [study]);

  const updateCfg = <K extends keyof IoStudyConfigDto>(key: K, val: IoStudyConfigDto[K]) => {
    setCfg((prev) => ({ ...prev, [key]: val }));
  };

  const applyPreset = (preset: 'megamoe_decode' | 'megamoe_prefill' | 'mi300x_nuna' | 'mixed_kv') => {
    let next: IoStudyConfigDto;
    if (preset === 'megamoe_decode') {
      next = { ...DEFAULT_IO_CONFIG, hardware_id: 'cdna4_mi355x_xgmi', kernel_path: 'aiter_megamoe_fused', phase: 'decode', tokens_per_rank: 32, routing_dist: 'hot_experts', eplb_enabled: false, bg_kv_gbps: 0 };
    } else if (preset === 'megamoe_prefill') {
      next = { ...DEFAULT_IO_CONFIG, hardware_id: 'cdna4_mi355x_xgmi', kernel_path: 'aiter_megamoe_fused', phase: 'prefill', tokens_per_rank: 512, routing_dist: 'hot_experts', eplb_enabled: false, bg_kv_gbps: 0 };
    } else if (preset === 'mi300x_nuna') {
      next = { ...DEFAULT_IO_CONFIG, hardware_id: 'cdna3_mi300x_xgmi', kernel_path: 'mori_ep_staged', phase: 'decode', tokens_per_rank: 32, routing_dist: 'zipf', address_port_hash: 'low_bits_baseline', cu_placement: 'round_robin', use_write_through_sync: false };
    } else {
      next = { ...DEFAULT_IO_CONFIG, hardware_id: 'cdna4_mi355x_xgmi', kernel_path: 'mixed_kv_interference', phase: 'decode', tokens_per_rank: 32, routing_dist: 'hot_experts', bg_kv_gbps: 240, qos_vc_isolation: false };
    }
    setCfg(next);
    runStudy(next);
  };

  return (
    <div className="space-y-4">
      {/* Control Panel */}
      <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
        <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 flex items-center gap-2">
              <Network className="w-4 h-4 text-rose-700" />
              {t('Unified Scale-Up IO Co-Simulation Studio (S4–S7)', '统一 Scale-Up IO 协同仿真工作台 (S4–S7)')}
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {t(
                'Single-node 8-GPU xGMI / NVLink Switch unified graph · Persistent MegaMoE dynamic tiles · NUNA multi-IOD · SDMA vs LSA · Shadow Sync & Verification',
                '单机 8 卡 xGMI / NVLink 交换统一拓扑 · Persistent MegaMoE 动态 Tile · NUNA 多 IOD · SDMA vs LSA · 影子同步与自动校验'
              )}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => runStudy(cfg)}
              disabled={loading}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-white bg-rose-700 hover:bg-rose-800 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <Play className="w-3.5 h-3.5" />
              {loading ? t('Simulating...', '仿真中...') : t('Run Co-Sim', '运行协同仿真')}
            </button>
            <button
              type="button"
              onClick={() => runVerify(cfg)}
              disabled={verifying}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-800 bg-white border border-slate-300 hover:bg-slate-50 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-700" />
              {verifying ? t('Verifying...', '校验中...') : t('Run Verification (§9)', '运行机制校验 (§9)')}
            </button>
            <button
              type="button"
              onClick={exportPerfetto}
              disabled={exporting}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              {exporting ? t('Exporting...', '导出中...') : 'Perfetto JSON'}
            </button>
            <button
              type="button"
              onClick={exportAstraSim3}
              disabled={exporting}
              className="h-8 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 disabled:opacity-60 rounded-md transition-colors whitespace-nowrap"
            >
              <Download className="w-3.5 h-3.5" />
              ASTRA-sim 3.0
            </button>
          </div>
        </div>

        {/* Engine Toggle & M0 Container Ground-Truth Status */}
        <div className="px-5 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3 text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <span className="text-slate-500 font-medium">{t('Engine:', '仿真引擎：')}</span>
            <div className="inline-flex items-center gap-0.5 p-0.5 bg-slate-200/80 rounded-md">
              <button
                type="button"
                onClick={() => {
                  const next: IoStudyConfigDto = { ...cfg, engine: 'analytic' };
                  setCfg(next);
                  runStudy(next);
                }}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
                  !isMicroarch ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t('Analytic S4–S7', '解析模型 S4–S7')}
              </button>
              <button
                type="button"
                onClick={() => {
                  const next: IoStudyConfigDto = { ...cfg, engine: 'microarch' };
                  setCfg(next);
                  runStudy(next);
                }}
                className={`px-2.5 py-1 text-[11px] font-medium rounded transition-colors ${
                  isMicroarch ? 'bg-rose-700 text-white shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t('C++ Microarch (heterosim_cpu)', 'C++ 微架构引擎 (heterosim_cpu)')}
              </button>
            </div>
            {isMicroarch && (
              <label className="inline-flex items-center gap-1.5 text-[11px] text-slate-600">
                <span>Sim Scale:</span>
                <select
                  value={cfg.sim_scale ?? 'full'}
                  onChange={(e) => {
                    const next: IoStudyConfigDto = {
                      ...cfg,
                      sim_scale: e.target.value as 'full' | 'hybrid_2rep',
                    };
                    setCfg(next);
                  }}
                  className="h-6 px-1.5 text-[11px] bg-white border border-slate-300 rounded"
                >
                  <option value="full">full</option>
                  <option value="hybrid_2rep">hybrid_2rep</option>
                </select>
              </label>
            )}
          </div>
          {m0Inventory?.extracted_profiles_summary?.present && (
            <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-600 tabular-nums">
              <span className="text-emerald-800">
                M0 · sglang {m0Inventory.extracted_profiles_summary.source_commits?.sglang ?? '-'} · aiter {m0Inventory.extracted_profiles_summary.source_commits?.aiter ?? '-'} · mori {m0Inventory.extracted_profiles_summary.source_commits?.mori ?? '-'}
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span>
                FlyDSL EP8 {m0Inventory.extracted_profiles_summary.flydsl_dispatch_rules ?? 0}D/{m0Inventory.extracted_profiles_summary.flydsl_combine_rules ?? 0}C
              </span>
              <span aria-hidden="true" className="text-slate-300">·</span>
              <span className="text-amber-800" title="See docs/IO_CALIBRATION_RUNBOOK.md">
                uncalibrated_estimate
              </span>
            </div>
          )}
        </div>

        {/* Quick Scenario Presets */}
        <div className="px-5 py-2.5 bg-slate-50 border-b border-slate-200 flex flex-wrap items-center gap-2 text-xs">
          <span className="text-slate-500 font-medium">{t('Presets:', '典型场景预设：')}</span>
          <button
            type="button"
            onClick={() => applyPreset('megamoe_decode')}
            className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-400 rounded whitespace-nowrap"
          >
            {t('MI355X MegaMoE Decode (4@75%)', 'MI355X MegaMoE 解码 (4热点@75%)')}
          </button>
          <button
            type="button"
            onClick={() => applyPreset('megamoe_prefill')}
            className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-400 rounded whitespace-nowrap"
          >
            {t('MI355X MegaMoE Prefill (512 tok)', 'MI355X MegaMoE 预填充 (512 tok)')}
          </button>
          <button
            type="button"
            onClick={() => applyPreset('mi300x_nuna')}
            className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-400 rounded whitespace-nowrap"
          >
            {t('MI300X 4-IOD NUNA Staged', 'MI300X 4-IOD NUNA 分阶段')}
          </button>
          <button
            type="button"
            onClick={() => applyPreset('mixed_kv')}
            className="px-2.5 py-1 text-[11px] font-medium text-slate-700 bg-white border border-slate-200 hover:border-slate-400 rounded whitespace-nowrap"
          >
            {t('Decode + 240 GB/s Bulk KV', '解码 + 240 GB/s 背景 KV 干扰')}
          </button>
        </div>

        {/* Parameter Grid */}
        <div className="p-5 space-y-4">
          <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
            <div className="md:col-span-4">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                {t('Unified IO Hardware Graph (§7.8)', '统一 IO 硬件互联图 (§7.8)')}
              </label>
              <select
                value={cfg.hardware_id}
                onChange={(e) => updateCfg('hardware_id', e.target.value)}
                className="w-full h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-1 focus:ring-rose-600"
              >
                <option value="cdna4_mi355x_xgmi">MI355X · CDNA4 · 8 XCD · 2 IOD · xGMI Mesh</option>
                <option value="cdna3_mi300x_xgmi">MI300X · CDNA3 · 8 XCD · 4 IOD · xGMI3 Mesh</option>
                <option value="scaleup_nvlink_switch">8-GPU NVLink5-Class Single-Hop Switch</option>
              </select>
            </div>
            <div className="md:col-span-4">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                {t('Kernel / Communication Path (M1–M4)', '通信内核与执行路径 (M1–M4)')}
              </label>
              <select
                value={cfg.kernel_path}
                onChange={(e) => updateCfg('kernel_path', e.target.value)}
                className="w-full h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md focus:outline-none focus:ring-1 focus:ring-rose-600"
              >
                <option value="aiter_megamoe_fused">AITER MegaMoE Fused Persistent (M3/M4)</option>
                <option value="mori_ep_staged">MORI-EP Staged Dispatch → GEMM → Combine (M3)</option>
                <option value="deepep_intranode">ROCm DeepEP Intranode Ring Buffer (M3)</option>
                <option value="custom_allreduce_1stage">AITER Custom All-Reduce 1-Stage (M1)</option>
                <option value="custom_allreduce_2stage">AITER Custom All-Reduce 2-Stage (M1)</option>
                <option value="mixed_kv_interference">Mixed Decode EP/TP + Bulk KV Transfer (M4)</option>
              </select>
            </div>
            <div className="md:col-span-2">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                {t('Transport (§5.10)', '传输引擎 (§5.10)')}
              </label>
              <select
                value={cfg.transport}
                onChange={(e) => updateCfg('transport', e.target.value as 'lsa' | 'sdma' | 'gda')}
                className="w-full h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md"
              >
                <option value="lsa">LSA (CU Load/Store)</option>
                <option value="sdma">SDMA Engine Offload</option>
                <option value="gda">GDA (NIC Direct)</option>
              </select>
            </div>
            <div className="md:col-span-2">
              <label className="block text-[11px] font-medium text-slate-600 mb-1">
                {t('Phase / Tokens', '阶段 / 每卡 Token 数')}
              </label>
              <div className="flex gap-1.5">
                <select
                  value={cfg.phase}
                  onChange={(e) => {
                    const p = e.target.value as 'decode' | 'prefill';
                    setCfg((prev) => ({
                      ...prev,
                      phase: p,
                      tokens_per_rank: p === 'decode' ? 32 : 512,
                    }));
                  }}
                  className="w-1/2 h-8 px-1.5 text-xs bg-white border border-slate-300 rounded-md"
                >
                  <option value="decode">Decode</option>
                  <option value="prefill">Prefill</option>
                </select>
                <input
                  type="number"
                  min={1}
                  max={4096}
                  value={cfg.tokens_per_rank}
                  onChange={(e) => updateCfg('tokens_per_rank', Math.max(1, Number(e.target.value) || 1))}
                  className="w-1/2 h-8 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
                  title={t('Tokens per rank', '每张卡处理的 Token 数')}
                />
              </div>
            </div>
          </div>

          {/* Collapsible Advanced Fabric, NUNA & Mechanism Controls (Collapsed by Default) */}
          <div className="border-t border-slate-100 pt-3 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <button
                type="button"
                aria-expanded={showAdvanced}
                onClick={() => setShowAdvanced((v) => !v)}
                className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 hover:text-slate-900"
              >
                <SlidersHorizontal className="w-3.5 h-3.5 text-slate-500" />
                <span>
                  {t('Advanced Fabric, Routing & Mechanism Parameters', '高级互联、路由偏斜与机制开关参数')}
                </span>
                {showAdvanced ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
              </button>
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-slate-500">
                <span>
                  {cfg.routing_dist} · {cfg.address_port_hash} · {cfg.memory_partition} ·{' '}
                  {cfg.use_write_through_sync ? 'WT-sync' : 'DevRelease'} ·{' '}
                  {cfg.qos_vc_isolation ? 'QoS-VC' : 'Shared-VC'}
                </span>
                <button
                  type="button"
                  aria-expanded={showCli}
                  onClick={() => setShowCli((v) => !v)}
                  className={`px-2 py-1 rounded text-[11px] font-sans font-medium inline-flex items-center gap-1 transition-colors ${
                    showCli
                      ? 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  <Terminal className="w-3 h-3" />
                  <span>{t('CLI', '命令行')}</span>
                </button>
              </div>
            </div>

            {showAdvanced && (
              <div className="space-y-3 pt-1">
                {/* Row 2: Routing (S4) & NUNA / Partition / VA */}
                <div className="grid grid-cols-1 md:grid-cols-12 gap-3">
                  <div className="md:col-span-3">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">S4 MoE Routing Distribution (§6.1)</label>
                    <select
                      value={cfg.routing_dist}
                      onChange={(e) => updateCfg('routing_dist', e.target.value as 'uniform' | 'hot_experts' | 'zipf')}
                      className="w-full h-8 px-2.5 text-xs bg-white border border-slate-300 rounded-md"
                    >
                      <option value="hot_experts">Hot Experts (4 experts @ 75%)</option>
                      <option value="zipf">Zipf (α = {cfg.zipf_alpha.toFixed(1)})</option>
                      <option value="uniform">Uniform Balanced</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">NUNA Addr Hash (§7.9)</label>
                    <select
                      value={cfg.address_port_hash}
                      onChange={(e) => updateCfg('address_port_hash', e.target.value as 'low_bits_baseline' | 'nuna_locality_aware')}
                      className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                    >
                      <option value="nuna_locality_aware">Locality-Aware</option>
                      <option value="low_bits_baseline">Low-Bits Baseline</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">CU Placement</label>
                    <select
                      value={cfg.cu_placement}
                      onChange={(e) => updateCfg('cu_placement', e.target.value as 'round_robin' | 'xcd_striped')}
                      className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                    >
                      <option value="xcd_striped">XCD-Striped</option>
                      <option value="round_robin">Round-Robin</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">VA Synthesis (§8)</label>
                    <select
                      value={cfg.va_mode}
                      onChange={(e) => updateCfg('va_mode', e.target.value as 'structured' | 'random_offset')}
                      className="w-full h-8 px-2 text-xs bg-white border border-slate-300 rounded-md"
                    >
                      <option value="structured">Structured Affine</option>
                      <option value="random_offset">Random Offset</option>
                    </select>
                  </div>
                  <div className="md:col-span-1">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">NPS</label>
                    <select
                      value={cfg.memory_partition}
                      onChange={(e) => updateCfg('memory_partition', e.target.value as 'NPS1' | 'NPS2' | 'NPS4')}
                      className="w-full h-8 px-1.5 text-xs bg-white border border-slate-300 rounded-md"
                    >
                      <option value="NPS1">NPS1</option>
                      <option value="NPS2">NPS2</option>
                      <option value="NPS4">NPS4</option>
                    </select>
                  </div>
                  <div className="md:col-span-2">
                    <label className="block text-[11px] font-medium text-slate-600 mb-1">BG Bulk KV (GB/s)</label>
                    <input
                      type="number"
                      min={0}
                      max={600}
                      step={20}
                      value={cfg.bg_kv_gbps}
                      onChange={(e) => updateCfg('bg_kv_gbps', Math.max(0, Number(e.target.value) || 0))}
                      className="w-full h-8 px-2 text-xs font-mono tabular-nums bg-white border border-slate-300 rounded-md"
                    />
                  </div>
                </div>

                {/* Row 3: Feature Toggles */}
                <div className="flex flex-wrap items-center gap-5 pt-1 text-xs text-slate-700 border-t border-slate-100">
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={cfg.use_write_through_sync}
                      onChange={(e) => updateCfg('use_write_through_sync', e.target.checked)}
                      className="rounded border-slate-300 text-rose-700 focus:ring-rose-600"
                    />
                    <span>Write-Through Sync (sc0 + WG fence, avoids ~6 µs device release)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={cfg.eplb_enabled}
                      onChange={(e) => updateCfg('eplb_enabled', e.target.checked)}
                      className="rounded border-slate-300 text-rose-700 focus:ring-rose-600"
                    />
                    <span>EPLB (+32 Redundant Experts)</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={cfg.fuse_shared_expert}
                      onChange={(e) => updateCfg('fuse_shared_expert', e.target.checked)}
                      className="rounded border-slate-300 text-rose-700 focus:ring-rose-600"
                    />
                    <span>Fuse Shared Expert</span>
                  </label>
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={cfg.qos_vc_isolation}
                      onChange={(e) => updateCfg('qos_vc_isolation', e.target.checked)}
                      className="rounded border-slate-300 text-rose-700 focus:ring-rose-600"
                    />
                    <span>QoS / VC Isolation</span>
                  </label>
                </div>
              </div>
            )}

            {/* Collapsible Power-User CLI Drawer */}
            {showCli && (
              <div className="bg-slate-900 text-slate-100 rounded-md p-3 space-y-2">
                <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                  <span>
                    {t(
                      'Equivalent Scale-Up IO Co-Sim CLI (also see: python3 tools/io_suite.py all)',
                      '等效 Scale-Up IO 协同仿真 CLI 命令（完整验证与 DSE 套件见：python3 tools/io_suite.py all）'
                    )}
                  </span>
                  <button
                    type="button"
                    onClick={handleCopyIoCli}
                    className="h-6 px-2 inline-flex items-center gap-1 bg-slate-800 hover:bg-slate-700 text-slate-100 rounded text-[11px]"
                  >
                    {copiedCli ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
                    {copiedCli ? t('Copied', '已复制') : t('Copy CLI', '复制命令')}
                  </button>
                </div>
                <code className="block text-[11px] font-mono text-slate-100 break-all select-all">
                  {ioCliCommand}
                </code>
              </div>
            )}
          </div>
        </div>

        {error && (
          <div className="px-5 py-2.5 bg-rose-50 border-t border-rose-200 text-xs text-rose-800 flex items-center gap-2">
            <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
            <span>{error}</span>
          </div>
        )}
        {exportNotice && (
          <div className="px-5 py-2 bg-emerald-50 border-t border-emerald-200 text-xs text-emerald-800 font-mono flex items-center justify-between gap-2">
            <span>{exportNotice}</span>
            <button type="button" onClick={() => setExportNotice(null)} className="underline text-[11px]">Dismiss</button>
          </div>
        )}
      </section>

      {/* C++ Microarch (heterosim_cpu) Real Execution Telemetry */}
      {isMicroarch && microStudy && (
        <section className="bg-white border border-rose-200 rounded-lg overflow-hidden">
          <div className="px-5 py-3 bg-rose-50/60 border-b border-rose-200 flex flex-wrap items-center justify-between gap-2">
            <div className="text-xs font-semibold text-rose-900">
              Real C++ Microarchitecture Execution (heterosim_cpu · {microStudy.result.bundle_meta.cpu_arch})
            </div>
            <div className="text-[11px] font-mono text-rose-800">
              Ranks simulated: [{microStudy.result.bundle_meta.active_ranks.join(', ')}] · scale={microStudy.result.bundle_meta.sim_scale}
            </div>
          </div>
          <div className="p-5 space-y-4">
            <div className="grid grid-cols-2 md:grid-cols-6 gap-3">
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">Cycles</div>
                <div className="text-base font-semibold font-mono tabular-nums text-slate-900">{microStudy.result.cycles.toLocaleString()}</div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">Wall Time</div>
                <div className="text-base font-semibold font-mono tabular-nums text-slate-900">{microStudy.result.wall_us.toFixed(2)} µs</div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">Insts / CTAs</div>
                <div className="text-base font-semibold font-mono tabular-nums text-slate-900">
                  {microStudy.result.insts.toLocaleString()} / {microStudy.result.ctas}
                </div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">Remote Reqs</div>
                <div className="text-base font-semibold font-mono tabular-nums text-rose-700">{microStudy.result.remote.toLocaleString()}</div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">L1 / L2 Hits</div>
                <div className="text-base font-semibold font-mono tabular-nums text-slate-900">
                  {microStudy.result.l1_hit} / {microStudy.result.l2_hit}
                </div>
              </div>
              <div className="border border-slate-200 rounded-md px-3 py-2">
                <div className="text-[11px] text-slate-500">HBM / L2 WB</div>
                <div className="text-base font-semibold font-mono tabular-nums text-slate-900">
                  {microStudy.result.hbm} / {microStudy.result.l2_wb}
                </div>
              </div>
            </div>
            <div className="pt-1 border-t border-slate-100">
              <button
                type="button"
                aria-expanded={showCppDetails}
                onClick={() => setShowCppDetails((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900"
              >
                {showCppDetails ? <ChevronDown className="w-3.5 h-3.5" /> : <ChevronRight className="w-3.5 h-3.5" />}
                <span>
                  {showCppDetails
                    ? t('Hide Detailed C++ Fabric & Signal Sub-Counters', '收起 C++ 互联与信号微架构子计数器')
                    : t(
                        'Show Detailed C++ Fabric & Signal Sub-Counters (Fence / Events / Persistent / QoS / Topology)',
                        '展开 C++ 互联与信号微架构子计数器（Fence / Events / Persistent / QoS / Topology）'
                      )}
                </span>
              </button>
              {showCppDetails && (
                <div className="mt-3 grid grid-cols-1 md:grid-cols-5 gap-3 text-[11px] font-mono tabular-nums">
                  <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    <div className="text-slate-500 mb-0.5">Fence</div>
                    <div>insts={microStudy.result.fabric_telemetry.fence?.insts ?? 0}</div>
                    <div>wb_lines={microStudy.result.fabric_telemetry.fence?.wb_lines ?? 0}</div>
                    <div>stall={microStudy.result.fabric_telemetry.fence?.stall_cycles ?? 0} cyc</div>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    <div className="text-slate-500 mb-0.5">Events</div>
                    <div>waits={microStudy.result.fabric_telemetry.events?.waits ?? 0}</div>
                    <div>wakes={microStudy.result.fabric_telemetry.events?.wakes ?? 0}</div>
                    <div>timeouts={microStudy.result.fabric_telemetry.events?.timeouts ?? 0}</div>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    <div className="text-slate-500 mb-0.5">Persistent</div>
                    <div>tickets={microStudy.result.fabric_telemetry.persistent?.tickets ?? 0}</div>
                    <div>tiles={microStudy.result.fabric_telemetry.persistent?.tiles ?? 0}</div>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    <div className="text-slate-500 mb-0.5">Fabric QoS</div>
                    <div>vc0_q={microStudy.result.fabric_telemetry.qos?.vc0_queue_cycles ?? 0}</div>
                    <div>vc1_q={microStudy.result.fabric_telemetry.qos?.vc1_queue_cycles ?? 0}</div>
                  </div>
                  <div className="bg-slate-50 border border-slate-200 rounded px-3 py-2">
                    <div className="text-slate-500 mb-0.5">Topology</div>
                    <div>fab_stall={microStudy.result.fabric_telemetry.topology?.scoreboard_stall_cycles ?? 0}</div>
                    <div>fab_q={microStudy.result.fabric_telemetry.topology?.queue_cycles ?? 0}</div>
                  </div>
                </div>
              )}
            </div>
          </div>
        </section>
      )}

      {/* Real C++ Verification Suite (when engine=microarch) */}
      {isMicroarch && microVerification && (
        <section className="bg-white border border-slate-200 rounded-lg p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-900">
              C++ Microarchitecture Mechanism Verification (heterosim_cpu)
            </h3>
            <span className="font-mono text-xs font-semibold text-emerald-700">
              {microVerification.summary.passed}/{microVerification.summary.total} PASS
            </span>
          </div>
          <div className="overflow-x-auto border border-slate-200 rounded-md">
            <table className="w-full text-xs">
              <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                <tr>
                  <th className="py-2 px-3 text-left font-medium">Check</th>
                  <th className="py-2 px-3 text-left font-medium">Status</th>
                  <th className="py-2 px-3 text-left font-medium">Measured Output</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {microVerification.checks.map((c) => (
                  <tr key={c.id}>
                    <td className="py-2 px-3 font-medium text-slate-900 whitespace-nowrap">{c.title}</td>
                    <td className="py-2 px-3 whitespace-nowrap">
                      <span className={`font-mono text-[11px] font-semibold ${c.status === 'pass' ? 'text-emerald-700' : 'text-rose-700'}`}>
                        {c.status.toUpperCase()}
                      </span>
                    </td>
                    <td className="py-2 px-3 font-mono text-[11px] text-slate-700">{c.measured}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {study && (
        <>
          {/* KPI Summary Strip */}
          <section className="grid grid-cols-2 md:grid-cols-6 gap-3">
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('Total Layer Latency', '单层总耗时')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {study.result.total_us.toFixed(1)} µs
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {study.kernel_meta.milestone} · {study.config.transport.toUpperCase()}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('Exposed Comm', '暴露通信耗时')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-rose-700 mt-0.5">
                {study.result.exposed_comm_us.toFixed(1)} µs
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {t(
                  `${((100 * study.result.exposed_comm_us) / Math.max(0.1, study.result.total_us)).toFixed(1)}% of total`,
                  `占总耗时 ${((100 * study.result.exposed_comm_us) / Math.max(0.1, study.result.total_us)).toFixed(1)}%`
                )}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('Compute-Comm Overlap', '计算-通信重叠率')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-emerald-700 mt-0.5">
                {study.result.overlap_ratio_pct.toFixed(1)}%
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {t(`Compute ${study.result.compute_active_us.toFixed(1)} µs`, `计算活跃 ${study.result.compute_active_us.toFixed(1)} µs`)}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('Rank Incast / Expert Skew', 'Rank Incast / 专家偏斜')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {study.routing.rank_incast_max_mean.toFixed(2)}× / {study.routing.physical_expert_max_mean.toFixed(1)}×
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {study.routing.eplb_enabled ? `EPLB +${study.routing.redundant_experts}` : study.routing.distribution}
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('NUNA Dispersion', 'NUNA 跨 IOD 色散')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {study.result.nuna_dispersion.toFixed(2)}×
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {study.hardware.iods_per_gpu} IOD · {t('Cross-IOD', '跨 IOD')} {study.va_layout.cross_iod_traffic_pct}%
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-lg px-4 py-3">
              <div className="text-[11px] text-slate-500">{t('Wire P99 / Port Util', '链路 P99 / 端口利用率')}</div>
              <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
                {study.result.latency_summary_us.p99.toFixed(1)} µs
              </div>
              <div className="text-[11px] text-slate-500 mt-0.5">
                {t('Util', '利用率')} {study.result.fabric_port_util_pct.toFixed(1)}% · {study.result.wire_bytes_per_rank_kb} KB
              </div>
            </div>
          </section>

          {/* Sub-Tab Navigation */}
          <section className="bg-white border border-slate-200 rounded-lg overflow-hidden">
            <div className="px-5 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
              <div className="inline-flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => setSubTab('stalls')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    subTab === 'stalls' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {t('Stall Breakdown & Fabric (S5/S7)', '停顿归因与互联分析 (S5/S7)')}
                </button>
                <button
                  type="button"
                  onClick={() => setSubTab('routing_va')}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    subTab === 'routing_va' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {t('Routing Schedule & VA Layout (S4)', '路由偏斜与虚拟地址布局 (S4)')}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setSubTab('verification');
                    if (!verification) runVerify(cfg);
                  }}
                  className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap ${
                    subTab === 'verification' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {t('Verification & Public Anchors (S6)', '自动校验与公开趋势锚点 (S6)')}
                </button>
              </div>
              <div className="text-xs text-slate-500">
                {study.kernel_meta.label} · {study.hardware.arch}
              </div>
            </div>

            {subTab === 'stalls' && (
              <div className="p-5 space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Left 7 cols: 6-way Stall Breakdown Chart */}
                  <div className="lg:col-span-7 space-y-2">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-semibold text-slate-900">
                        {t('6-Way Stall & Active Time Breakdown (µs)', '6 路停顿与计算活跃时间拆解 (µs)')}
                      </h3>
                      <span className="text-[11px] font-mono text-slate-500">
                        {t('Total', '总计')} {study.result.total_us.toFixed(2)} µs
                      </span>
                    </div>
                    <div className="h-64 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={stallChartData} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" horizontal={false} />
                          <XAxis type="number" tick={{ fontSize: 11, fill: '#475569' }} unit=" µs" />
                          <YAxis type="category" dataKey="name" width={190} tick={{ fontSize: 11, fill: '#334155' }} />
                          <Tooltip
                            formatter={(val) => [`${Number(val ?? 0).toFixed(2)} µs`, 'Duration']}
                          />
                          <Bar dataKey="us" radius={[0, 3, 3, 0]}>
                            {stallChartData.map((entry) => (
                              <Cell key={entry.name} fill={entry.color} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>

                  {/* Right 5 cols: Side-by-Side Comparison + Shadow Sync Audit */}
                  <div className="lg:col-span-5 space-y-4">
                    <div>
                      <h3 className="text-xs font-semibold text-slate-900 mb-2">
                        {t('Side-by-Side Architecture Comparison', '架构方案横向对比')}
                      </h3>
                      <div className="overflow-x-auto border border-slate-200 rounded-md">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                            <tr>
                              <th className="py-2 px-3 text-left font-medium">{t('Variant', '对比方案')}</th>
                              <th className="py-2 px-2.5 text-right font-medium">{t('Total µs', '总耗时 µs')}</th>
                              <th className="py-2 px-2.5 text-right font-medium">{t('Overlap', '重叠率')}</th>
                              <th className="py-2 px-3 text-right font-medium">{t('vs Primary', '相对当前')}</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            <tr className="bg-slate-50/70 font-medium">
                              <td className="py-2 px-3 text-slate-900">
                                {t(`Primary (${study.kernel_meta.milestone})`, `当前方案 (${study.kernel_meta.milestone})`)}
                              </td>
                              <td className="py-2 px-2.5 text-right font-mono tabular-nums">{study.result.total_us.toFixed(1)}</td>
                              <td className="py-2 px-2.5 text-right font-mono tabular-nums">{study.result.overlap_ratio_pct.toFixed(0)}%</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-500">1.00×</td>
                            </tr>
                            {study.comparisons.map((c) => (
                              <tr key={c.label}>
                                <td className="py-2 px-3 text-slate-700">{c.label}</td>
                                <td className="py-2 px-2.5 text-right font-mono tabular-nums">{c.total_us.toFixed(1)}</td>
                                <td className="py-2 px-2.5 text-right font-mono tabular-nums">{c.overlap_ratio_pct.toFixed(0)}%</td>
                                <td className={`py-2 px-3 text-right font-mono tabular-nums font-medium ${c.speedup_vs_primary > 1.05 ? 'text-emerald-700' : c.speedup_vs_primary < 0.95 ? 'text-rose-700' : 'text-slate-700'}`}>
                                  {c.speedup_vs_primary.toFixed(2)}×
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="border border-slate-200 rounded-md p-3.5 space-y-2 text-xs">
                      <div className="font-semibold text-slate-900">
                        {t('Shadow Sync & Persistent WG Audit', '影子同步与持久化 WG 审计')}
                      </div>
                      <div className="grid grid-cols-2 gap-y-1.5 gap-x-4 text-[11px]">
                        <div className="text-slate-500">Persistent Grid</div>
                        <div className="font-mono tabular-nums text-right text-slate-900">
                          {study.result.shadow_sync_audit.persistent_wg_count} WG × {study.result.shadow_sync_audit.waves_per_wg} waves
                        </div>
                        <div className="text-slate-500">LDS Footprint</div>
                        <div className="font-mono tabular-nums text-right text-slate-900">
                          {study.result.shadow_sync_audit.lds_kib_used} / {study.result.shadow_sync_audit.lds_kib_limit} KiB
                          {study.result.shadow_sync_audit.co_residency_blocked ? ' (no co-res)' : ''}
                        </div>
                        <div className="text-slate-500">Wait Match / Deadlocks</div>
                        <div className="font-mono tabular-nums text-right text-emerald-700">
                          {study.result.shadow_sync_audit.wait_match_rate_pct}% · 0 deadlocks
                        </div>
                        <div className="text-slate-500">Signals / Epochs</div>
                        <div className="font-mono tabular-nums text-right text-slate-900">
                          {study.result.shadow_sync_audit.sync_signals_issued} sigs · {study.result.shadow_sync_audit.epoch_transitions} epochs
                        </div>
                        {study.result.kv_degradation_pct > 0 && (
                          <>
                            <div className="text-slate-500">BG KV Latency Hit</div>
                            <div className="font-mono tabular-nums text-right text-amber-700">
                              +{study.result.kv_degradation_pct.toFixed(1)}% ({cfg.qos_vc_isolation ? 'QoS isolated' : 'shared VC'})
                            </div>
                          </>
                        )}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Bottom Tables: Per-Tag Latencies & Per-IOD Metrics */}
                <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2 border-t border-slate-100">
                  <div>
                    <h3 className="text-xs font-semibold text-slate-900 mb-2">Per-Tag Fabric Latency Distribution</h3>
                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                          <tr>
                            <th className="py-2 px-3 text-left font-medium">Tag</th>
                            <th className="py-2 px-3 text-right font-medium">P50 µs</th>
                            <th className="py-2 px-3 text-right font-medium">P99 µs</th>
                            <th className="py-2 px-3 text-right font-medium">Max µs</th>
                            <th className="py-2 px-3 text-right font-medium">Payload</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {study.result.per_tag_latencies.map((t) => (
                            <tr key={t.tag}>
                              <td className="py-2 px-3 font-mono text-[11px] text-slate-900">{t.tag}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{t.p50_us.toFixed(2)}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{t.p99_us.toFixed(2)}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{t.max_us.toFixed(2)}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums text-slate-600">{t.bytes_kb} KB</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>

                  <div>
                    <h3 className="text-xs font-semibold text-slate-900 mb-2">Per-IOD Cross-IOD &amp; MALL Breakdown</h3>
                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                          <tr>
                            <th className="py-2 px-3 text-left font-medium">IOD</th>
                            <th className="py-2 px-3 text-right font-medium">XCDs</th>
                            <th className="py-2 px-3 text-right font-medium">Traffic Share</th>
                            <th className="py-2 px-3 text-right font-medium">Cross-IOD</th>
                            <th className="py-2 px-3 text-right font-medium">MALL Hit</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {study.result.per_iod_metrics.map((iod) => (
                            <tr key={iod.iod_id}>
                              <td className="py-2 px-3 font-mono text-[11px] text-slate-900">{iod.iod_id}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{iod.xcds_attached}</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{iod.traffic_share_pct.toFixed(1)}%</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums">{iod.cross_iod_pct.toFixed(1)}%</td>
                              <td className="py-2 px-3 text-right font-mono tabular-nums text-emerald-700">{iod.mall_hit_pct.toFixed(1)}%</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>
              </div>
            )}

            {subTab === 'routing_va' && (
              <div className="p-5 space-y-6">
                <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
                  {/* Rank Incast Bar Chart */}
                  <div className="lg:col-span-7 space-y-2">
                    <div className="flex items-center justify-between">
                      <h3 className="text-xs font-semibold text-slate-900">Per-Rank Received Token Load (Incast Skew)</h3>
                      <span className="text-[11px] font-mono text-slate-500">
                        Max/Mean {study.routing.rank_incast_max_mean.toFixed(2)}× · Remote {study.routing.remote_fraction_pct}%
                      </span>
                    </div>
                    <div className="h-56 w-full">
                      <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={rankRecvChartData} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                          <XAxis dataKey="rank" tick={{ fontSize: 11, fill: '#475569' }} />
                          <YAxis tick={{ fontSize: 11, fill: '#475569' }} />
                          <Tooltip />
                          <Bar dataKey="tokens" radius={[3, 3, 0, 0]}>
                            {rankRecvChartData.map((entry) => (
                              <Cell key={entry.rank} fill={entry.isHot ? '#be123c' : '#334155'} />
                            ))}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="text-[11px] text-slate-500 flex flex-wrap gap-4">
                      <span>Temporal Drift (Alcor): Lag-1 {study.routing.temporal_drift.lag_1_overlap_pct}%</span>
                      <span>·</span>
                      <span>Lag-100 {study.routing.temporal_drift.lag_100_overlap_pct}%</span>
                      <span>·</span>
                      <span>Lag-500 {study.routing.temporal_drift.lag_500_overlap_pct}%</span>
                    </div>
                  </div>

                  {/* Top Hot Experts */}
                  <div className="lg:col-span-5 space-y-2">
                    <h3 className="text-xs font-semibold text-slate-900">Top Hot Logical Experts &amp; EPLB Replicas</h3>
                    <div className="overflow-x-auto border border-slate-200 rounded-md">
                      <table className="w-full text-xs">
                        <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                          <tr>
                            <th className="py-2 px-3 text-left font-medium">Expert ID</th>
                            <th className="py-2 px-3 text-right font-medium">Routed Tokens</th>
                            <th className="py-2 px-3 text-right font-medium">Physical Replicas</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-100">
                          {study.routing.top_hot_experts.map((ex) => (
                            <tr key={ex.expert_id}>
                              <td className="py-1.5 px-3 font-mono text-[11px]">E{ex.expert_id}</td>
                              <td className="py-1.5 px-3 text-right font-mono tabular-nums">{ex.tokens}</td>
                              <td className="py-1.5 px-3 text-right font-mono tabular-nums">
                                {ex.replicas} {ex.replicas > 1 ? '(EPLB)' : ''}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                </div>

                {/* 3-Tier Virtual Address Layout Table */}
                <div className="pt-2 border-t border-slate-100 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h3 className="text-xs font-semibold text-slate-900">3-Tier Virtual Address Synthesizer (§8)</h3>
                    <div className="text-[11px] font-mono text-slate-600">
                      VA={study.va_layout.va_mode} · Page={study.va_layout.page_size_kb}KB · {study.va_layout.memory_partition} · SymmHeap={study.va_layout.symm_heap_total_gb}GB / {study.va_layout.mori_static_heap_gb}GB · HBM Imbalance={study.va_layout.hbm_stack_imbalance_max_mean}×
                    </div>
                  </div>
                  {study.va_layout.heap_warning && (
                    <div className="px-3 py-2 bg-amber-50 border border-amber-200 rounded text-xs text-amber-800">
                      {study.va_layout.heap_warning}
                    </div>
                  )}
                  <div className="overflow-x-auto border border-slate-200 rounded-md">
                    <table className="w-full text-xs">
                      <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                        <tr>
                          <th className="py-2 px-3 text-left font-medium">Buffer ID</th>
                          <th className="py-2 px-3 text-left font-medium">Base VA</th>
                          <th className="py-2 px-3 text-right font-medium">Size (MB)</th>
                          <th className="py-2 px-3 text-left font-medium">Rank Alignment</th>
                          <th className="py-2 px-3 text-left font-medium">Cache Policy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {study.va_layout.regions.map((r) => (
                          <tr key={r.buffer_id}>
                            <td className="py-2 px-3 font-mono text-[11px] text-slate-900">{r.buffer_id}</td>
                            <td className="py-2 px-3 font-mono text-[11px] text-slate-600">{r.base_va}</td>
                            <td className="py-2 px-3 text-right font-mono tabular-nums">{r.size_mb.toLocaleString()}</td>
                            <td className="py-2 px-3 text-slate-700">{r.aligned_across_ranks ? 'Symmetric across ranks' : 'Per-rank local'}</td>
                            <td className="py-2 px-3 font-mono text-[11px] text-slate-700">{r.cache_policy}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            )}

            {subTab === 'verification' && (
              <div className="p-5 space-y-5">
                {!verification ? (
                  <div className="py-8 text-center text-xs text-slate-500">
                    {verifying ? 'Running §9 self-checks and §9.1 public anchor trend benchmarks...' : 'Click "Run Verification (§9)" above to execute automated validation.'}
                  </div>
                ) : (
                  <>
                    <div className="px-4 py-2.5 bg-slate-50 border border-slate-200 rounded-md text-xs text-slate-700 flex flex-wrap items-center justify-between gap-2">
                      <span>{verification.disclaimer}</span>
                      <span className="font-mono font-semibold text-emerald-700 whitespace-nowrap">
                        Self-Checks {verification.summary.self_checks_passed}/{verification.summary.self_checks_total} · Public Anchors {verification.summary.anchors_aligned}/{verification.summary.anchors_total}
                      </span>
                    </div>

                    <div>
                      <h3 className="text-xs font-semibold text-slate-900 mb-2">Automated Simulator Self-Checks (§9)</h3>
                      <div className="overflow-x-auto border border-slate-200 rounded-md">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                            <tr>
                              <th className="py-2 px-3 text-left font-medium">Check</th>
                              <th className="py-2 px-3 text-left font-medium">Status</th>
                              <th className="py-2 px-3 text-left font-medium">Measured Result</th>
                              <th className="py-2 px-3 text-left font-medium">Expectation</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {verification.self_checks.map((c) => (
                              <tr key={c.id}>
                                <td className="py-2 px-3 font-medium text-slate-900 whitespace-nowrap">{c.title}</td>
                                <td className="py-2 px-3 whitespace-nowrap">
                                  <span className={`inline-flex items-center gap-1 font-mono text-[11px] font-semibold ${c.status === 'pass' ? 'text-emerald-700' : c.status === 'warn' ? 'text-amber-700' : 'text-rose-700'}`}>
                                    <CheckCircle2 className="w-3.5 h-3.5" />
                                    {c.status.toUpperCase()}
                                  </span>
                                </td>
                                <td className="py-2 px-3 font-mono text-[11px] text-slate-700">{c.measured}</td>
                                <td className="py-2 px-3 text-slate-600">{c.expectation}</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div>
                      <h3 className="text-xs font-semibold text-slate-900 mb-2">Published MI355X / MI300X / Alcor Trend Anchors (§9.1)</h3>
                      <div className="overflow-x-auto border border-slate-200 rounded-md">
                        <table className="w-full text-xs">
                          <thead className="bg-slate-50 border-b border-slate-200 text-[11px] text-slate-600">
                            <tr>
                              <th className="py-2 px-3 text-left font-medium">Reference</th>
                              <th className="py-2 px-3 text-left font-medium">Published Qualitative Trend</th>
                              <th className="py-2 px-3 text-left font-medium">Simulator Output</th>
                              <th className="py-2 px-3 text-left font-medium">Alignment</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100">
                            {verification.public_anchors.map((a) => (
                              <tr key={a.id}>
                                <td className="py-2 px-3 font-medium text-slate-900 whitespace-nowrap">{a.reference}</td>
                                <td className="py-2 px-3 text-slate-600">{a.published_trend}</td>
                                <td className="py-2 px-3 font-mono text-[11px] text-slate-900 whitespace-nowrap">{a.sim_result}</td>
                                <td className="py-2 px-3 whitespace-nowrap">
                                  <span className={`font-mono text-[11px] font-semibold ${a.aligned ? 'text-emerald-700' : 'text-rose-700'}`}>
                                    {a.aligned ? 'ALIGNED' : 'DIVERGED'}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </>
                )}
              </div>
            )}
          </section>
        </>
      )}
    </div>
  );
};
