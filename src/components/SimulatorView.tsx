import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowUpRight,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  History,
  Play,
  Terminal,
} from 'lucide-react';
import type {
  ApiErrorState,
  CatalogResponse,
  JobProgress,
  SimulationRequest,
  SimulationRunPayload,
} from '../types';
import { validateSimulationConfig } from '../utils/simValidation';
import { formatOrchestratorCli, parseOrchestratorCli } from '../utils/cliCodec';
import { SimulatorConfigPanel } from './SimulatorConfigPanel';
import { SimulationResultViewer } from './SimulationResultViewer';

interface SimulatorViewProps {
  catalog: CatalogResponse;
  runPayload: SimulationRunPayload | null;
  loading: boolean;
  elapsedS: number;
  progress: JobProgress | null;
  error: ApiErrorState | null;
  config: SimulationRequest;
  profileDefaults: Record<string, Partial<SimulationRequest>>;
  onConfigChange: (next: SimulationRequest) => void;
  onResetDefaults: () => void;
  onRun: (req: SimulationRequest) => void;
  onCancel: () => void;
  onOpenStandaloneLayer: (layer: 'l1' | 'l2' | 'l3' | 'l4', bundlePath?: string) => void;
  onOpenResultsHistory: (runId?: string) => void;
}

export const SimulatorView: React.FC<SimulatorViewProps> = ({
  catalog,
  runPayload,
  loading,
  elapsedS,
  progress,
  error,
  config,
  profileDefaults,
  onConfigChange,
  onResetDefaults,
  onRun,
  onCancel,
  onOpenStandaloneLayer,
  onOpenResultsHistory,
}) => {
  const [cliText, setCliText] = useState(() => formatOrchestratorCli(config));
  const [cliEditing, setCliEditing] = useState(false);
  const [cliDrawerOpen, setCliDrawerOpen] = useState(false);
  const [cliFeedback, setCliFeedback] = useState<string | null>(null);
  const [copiedCli, setCopiedCli] = useState(false);
  const errorBannerRef = useRef<HTMLDivElement | null>(null);

  const generatedCli = useMemo(() => formatOrchestratorCli(config), [config]);

  useEffect(() => {
    if (!cliEditing) {
      setCliText(generatedCli);
    }
  }, [generatedCli, cliEditing]);

  useEffect(() => {
    if (error && errorBannerRef.current) {
      errorBannerRef.current.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }, [error]);

  const issues = useMemo(
    () => validateSimulationConfig(config, catalog),
    [config, catalog]
  );

  const activePresetId = useMemo(() => {
    const match = catalog.presets.find(
      (p) =>
        p.modes.framework_graph === config.modes.framework_graph &&
        p.modes.kernel_isa === config.modes.kernel_isa &&
        p.modes.microarch === config.modes.microarch &&
        p.modes.serving === config.modes.serving
    );
    return match?.id ?? 'custom';
  }, [catalog.presets, config.modes]);

  const applyPreset = (presetId: string) => {
    const found = catalog.presets.find((p) => p.id === presetId);
    if (!found) return;
    onConfigChange({ ...config, modes: { ...found.modes } });
  };

  const handleCopyCli = () => {
    navigator.clipboard?.writeText(cliText).catch(() => {});
    setCopiedCli(true);
    window.setTimeout(() => setCopiedCli(false), 1500);
  };

  const handleApplyCli = () => {
    const parsed = parseOrchestratorCli(
      cliText,
      config,
      catalog.profiles.map((p) => p.profile_id)
    );
    onConfigChange(parsed.config);
    setCliEditing(false);
    if (parsed.appliedFlags.length === 0) {
      setCliFeedback('No recognized orchestrator flags found in command.');
    } else if (parsed.unknownTokens.length > 0) {
      setCliFeedback(
        `Applied ${parsed.appliedFlags.length} flags (ignored: ${parsed.unknownTokens.slice(0, 3).join(', ')})`
      );
    } else {
      setCliFeedback(`Applied ${parsed.appliedFlags.length} CLI parameters to 5-layer form.`);
    }
    window.setTimeout(() => setCliFeedback(null), 4000);
  };

  const orderedPresets = useMemo(() => {
    const order = ['full-cycle', 'hybrid-co', 'hybrid-co-fast-serving', 'fast-des', 'full-fast'];
    return [...catalog.presets].sort((a, b) => {
      const ia = order.indexOf(a.id);
      const ib = order.indexOf(b.id);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
  }, [catalog.presets]);

  return (
    <div className="space-y-5">
      {/* Top Strip: Fidelity Presets + Bidirectional CLI Command Bar */}
      <section className="bg-white border border-slate-200 rounded-lg p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-xs font-semibold text-slate-700 mr-1">Fidelity Presets:</span>
            {orderedPresets.map((preset) => {
              const active = activePresetId === preset.id;
              const isCycleHeavy =
                preset.modes.kernel_isa === 'cycle' || preset.modes.serving === 'cycle';
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => applyPreset(preset.id)}
                  title={preset.description}
                  className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    active
                      ? isCycleHeavy
                        ? 'bg-rose-700 text-white'
                        : 'bg-slate-900 text-white'
                      : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div className="text-xs font-mono text-slate-500">
              L4={config.modes.serving} · L3={config.modes.framework_graph} · L2=
              {config.modes.kernel_isa} · L1=
              {config.modes.kernel_isa === 'fast' ? 'analytic' : config.modes.microarch}
            </div>
            <button
              type="button"
              aria-expanded={cliDrawerOpen}
              onClick={() => setCliDrawerOpen((v) => !v)}
              className={`px-2.5 py-1.5 text-xs font-medium rounded-md inline-flex items-center gap-1.5 whitespace-nowrap transition-colors ${
                cliDrawerOpen
                  ? 'bg-slate-900 text-white'
                  : 'text-slate-700 bg-slate-100 hover:bg-slate-200'
              }`}
            >
              <Terminal className="w-3.5 h-3.5" />
              <span>CLI</span>
              {cliDrawerOpen ? (
                <ChevronDown className="w-3.5 h-3.5" />
              ) : (
                <ChevronRight className="w-3.5 h-3.5" />
              )}
            </button>
            <button
              type="button"
              onClick={() => onOpenResultsHistory(runPayload?.run_id)}
              className="px-2.5 py-1.5 text-xs font-medium text-slate-800 bg-slate-100 hover:bg-slate-200 rounded-md inline-flex items-center gap-1.5 whitespace-nowrap"
            >
              <History className="w-3.5 h-3.5" />
              Results History
            </button>
          </div>
        </div>

        {/* Collapsible Bidirectional Power-User CLI Bar (Collapsed by Default) */}
        {cliDrawerOpen && (
          <div className="pt-3 border-t border-slate-100 space-y-2">
            <div className="flex items-center justify-between text-[11px] text-slate-500">
              <span>
                Bidirectional Orchestrator CLI — edit flags and click Apply CLI to sync all 5 layers, or copy to run in terminal.
              </span>
            </div>
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2">
              <div className="flex-1 flex items-center gap-2 bg-slate-50 border border-slate-300 rounded-md px-3 py-1.5 focus-within:ring-2 focus-within:ring-slate-900/15">
                <Terminal className="w-3.5 h-3.5 text-slate-500 shrink-0" />
                <input
                  type="text"
                  aria-label="Orchestrator CLI command input"
                  value={cliText}
                  onFocus={() => setCliEditing(true)}
                  onChange={(e) => {
                    setCliEditing(true);
                    setCliText(e.target.value);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      handleApplyCli();
                    }
                  }}
                  className="w-full bg-transparent text-xs font-mono text-slate-800 focus:outline-none"
                  placeholder="Paste or edit: python3 -m orchestrator run --profile ... --serving-mode cycle ..."
                />
              </div>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  onClick={handleApplyCli}
                  className="h-9 px-3 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md whitespace-nowrap"
                >
                  Apply CLI
                </button>
                <button
                  type="button"
                  onClick={handleCopyCli}
                  className="h-9 px-3 inline-flex items-center gap-1.5 text-xs font-medium text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-md whitespace-nowrap"
                >
                  {copiedCli ? <Check className="w-3.5 h-3.5 text-emerald-700" /> : <Copy className="w-3.5 h-3.5" />}
                  {copiedCli ? 'Copied' : 'Copy CLI'}
                </button>
              </div>
            </div>
            {cliFeedback && <div className="text-xs text-emerald-800 font-medium">{cliFeedback}</div>}
          </div>
        )}
      </section>

      {/* Main 2-Column Simulator Workbench */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: 5-Layer Hierarchical Parameter Console */}
        <div className="xl:col-span-5 xl:sticky xl:top-4">
          <SimulatorConfigPanel
            catalog={catalog}
            config={config}
            profileDefaults={profileDefaults}
            issues={issues}
            loading={loading}
            elapsedS={elapsedS}
            progress={progress}
            onConfigChange={onConfigChange}
            onResetDefaults={onResetDefaults}
            onRun={onRun}
            onCancel={onCancel}
          />
        </div>

        {/* Right: Latest Run Live Preview (Full Archive in Simulation Results tab) */}
        <div className="xl:col-span-7 space-y-4 min-w-0">
          {error && (
            <div
              ref={errorBannerRef}
              role="alert"
              className="p-4 bg-rose-50 border border-rose-200 rounded-lg text-sm text-rose-900 space-y-2"
            >
              <div className="flex items-start gap-2 font-semibold">
                <AlertCircle className="w-4 h-4 mt-0.5 shrink-0" />
                <span>Simulation execution failed: {error.message}</span>
              </div>
              {error.details && (
                <pre className="p-2.5 bg-white border border-rose-200 rounded text-[11px] font-mono text-rose-900 overflow-x-auto max-h-40 whitespace-pre-wrap">
                  {error.details}
                </pre>
              )}
            </div>
          )}

          {!runPayload ? (
            <div className="bg-white border border-slate-200 rounded-lg p-8 space-y-5">
              <div className="space-y-1">
                <h3 className="text-sm font-semibold text-slate-900">
                  {loading
                    ? `Executing 4-Layer Simulation (${elapsedS}s)...`
                    : 'Ready to Run End-to-End Simulation'}
                </h3>
                <p className="text-xs text-slate-500">
                  {loading
                    ? progress?.stage ?? 'Running L4 Serving → L3 Framework → L2 Kernel ISA → L1 Microarch'
                    : 'Review your top-down configuration on the left (Overall → L4 Serving → L3 Framework → L2 Kernel ISA → L1 Microarch) and start the simulation.'}
                </p>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 text-xs border-t border-slate-100 pt-4">
                <div>
                  <div className="text-slate-500">Target Workload</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.model} · ISL {config.isl}/OSL {config.osl}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Cluster &amp; Parallelism</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.gpu.toUpperCase()} · {config.parallel} · {config.deployment_mode}
                  </div>
                </div>
                <div>
                  <div className="text-slate-500">Stack Fidelity (L4 → L1)</div>
                  <div className="font-mono font-semibold text-slate-900 mt-0.5">
                    {config.modes.serving} / {config.modes.framework_graph} / {config.modes.kernel_isa} /{' '}
                    {config.modes.kernel_isa === 'fast' ? 'analytic' : config.modes.microarch}
                  </div>
                </div>
              </div>
              {!loading && (
                <div>
                  <button
                    type="button"
                    onClick={() => onRun(config)}
                    className="h-9 px-4 inline-flex items-center gap-2 text-xs font-medium text-white bg-slate-900 hover:bg-slate-800 rounded-md"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Run 4-Layer Simulation
                  </button>
                </div>
              )}
            </div>
          ) : (
            <SimulationResultViewer
              catalog={catalog}
              runPayload={runPayload}
              onOpenStandaloneLayer={onOpenStandaloneLayer}
              headerAction={
                <button
                  type="button"
                  onClick={() => onOpenResultsHistory(runPayload.run_id)}
                  className="px-2 py-1 text-[11px] font-medium text-blue-700 bg-blue-50 hover:bg-blue-100 border border-blue-200 rounded inline-flex items-center gap-1 whitespace-nowrap"
                >
                  Open Full Results
                  <ArrowUpRight className="w-3 h-3" />
                </button>
              }
            />
          )}
        </div>
      </div>
    </div>
  );
};
