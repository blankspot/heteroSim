import express from 'express';
import { execFile } from 'node:child_process';
import { constants as fsConstants, promises as fs } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';
import type { CatalogResponse, LayerMode, ModuleModes, ProfileEntry } from './src/types';

const execFileAsync = promisify(execFile);
const REPO_ROOT = process.cwd();
const PORT = 3000;
const HOST = '0.0.0.0';
const WEB_ORACLE_CACHE_JSON = path.join(os.tmpdir(), 'heterosim_web_oracle_cache.json');

const ALLOWED_MODES = new Set<LayerMode>(['fast', 'cycle']);
const ALLOWED_GPUS = new Set(['mi300x', 'mi325x', 'mi350x', 'mi355x']);
const ALLOWED_PARALLELS = [
  'ep8',
  'tp8',
  'tp4',
  'tp2',
  'dp8ep8',
  'ep16',
  'ep32',
  'ep64',
  'ep128',
  'tp8_pp8',
];
const SAFE_ID_RE = /^[a-zA-Z0-9._-]+$/;

function sanitizeMode(value: unknown, fallback: LayerMode = 'fast'): LayerMode {
  return value === 'cycle' || value === 'fast' ? value : fallback;
}

function sanitizeModes(input: Partial<ModuleModes> | undefined, fallback: ModuleModes): ModuleModes {
  return {
    framework_graph: sanitizeMode(input?.framework_graph, fallback.framework_graph),
    kernel_isa: sanitizeMode(input?.kernel_isa, fallback.kernel_isa),
    microarch: sanitizeMode(input?.microarch, fallback.microarch),
    serving: sanitizeMode(input?.serving, fallback.serving),
  };
}

function sanitizeInt(value: unknown, min: number, max: number, fallback: number): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, Math.round(num)));
}

function sanitizeFloat(value: unknown, min: number, max: number, fallback: number): number {
  const num = typeof value === 'number' ? value : Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.min(max, Math.max(min, num));
}

function sanitizeConcurrencies(input: unknown): number[] {
  if (!Array.isArray(input)) return [9, 17, 28];
  const set = new Set<number>();
  for (const item of input) {
    const n = Number(item);
    if (Number.isInteger(n) && n >= 1 && n <= 2048) {
      set.add(n);
    }
  }
  const arr = Array.from(set).sort((a, b) => a - b).slice(0, 12);
  return arr.length > 0 ? arr : [9, 17, 28];
}

function sanitizeId(value: unknown, fallback: string): string {
  if (typeof value === 'string' && SAFE_ID_RE.test(value.trim())) {
    return value.trim();
  }
  return fallback;
}

async function runPython(
  args: string[],
  timeoutMs = 120_000,
  signal?: AbortSignal
): Promise<{ stdout: string; stderr: string }> {
  return execFileAsync('python3', args, {
    cwd: REPO_ROOT,
    timeout: timeoutMs,
    maxBuffer: 16 * 1024 * 1024,
    signal,
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
  });
}

let cachedCatalog: CatalogResponse | null = null;
let buildingHeterosimCpu: Promise<void> | null = null;

async function ensureExecutable(binPath: string): Promise<boolean> {
  try {
    await fs.access(binPath, fsConstants.X_OK);
    return true;
  } catch {
    try {
      const st = await fs.stat(binPath);
      if (st.isFile()) {
        await fs.chmod(binPath, 0o755);
        await fs.access(binPath, fsConstants.X_OK);
        return true;
      }
    } catch {
      return false;
    }
    return false;
  }
}

async function checkHasHeterosimCpu(): Promise<boolean> {
  const candidates = [
    path.join(REPO_ROOT, 'modules', 'microarch', 'heterosim_cpu'),
    path.join(REPO_ROOT, 'heterosim_cpu'),
  ];
  for (const binPath of candidates) {
    if (await ensureExecutable(binPath)) {
      return true;
    }
  }
  return false;
}

async function ensureHeterosimCpu(): Promise<void> {
  if (await checkHasHeterosimCpu()) return;
  if (!buildingHeterosimCpu) {
    const jobs = Math.max(1, Math.min(8, os.cpus().length || 2));
    buildingHeterosimCpu = execFileAsync('make', [`-j${jobs}`, 'heterosim_cpu'], {
      cwd: REPO_ROOT,
      timeout: 180_000,
      maxBuffer: 8 * 1024 * 1024,
    })
      .then(() => {
        if (cachedCatalog) cachedCatalog.has_heterosim_cpu = true;
      })
      .finally(() => {
        buildingHeterosimCpu = null;
      });
  }
  await buildingHeterosimCpu;
  if (!(await checkHasHeterosimCpu())) {
    throw new Error('Failed to build heterosim_cpu binary. Run `make heterosim_cpu` in the repository root.');
  }
}

function formatPythonError(
  err: unknown,
  fallback: string
): { status: number; error: string; details?: string } {
  const rec = err as {
    stderr?: string;
    killed?: boolean;
    signal?: string;
    code?: string;
    name?: string;
    message?: string;
  };
  if (rec?.name === 'AbortError' || rec?.code === 'ABORT_ERR') {
    return { status: 499, error: 'Simulation cancelled by user.' };
  }
  if (rec?.killed && rec?.signal === 'SIGTERM') {
    return {
      status: 504,
      error:
        'Simulation timed out before completing. Try fewer concurrency points (e.g. C=9) or run Hybrid .co + Fast Serving first to warm the .co oracle cache.',
      details: rec.stderr?.trim() || rec.message,
    };
  }
  const raw = (rec?.stderr?.trim() || (err instanceof Error ? err.message : fallback)).trim();
  const lines = raw
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);
  const lastLine = lines.length > 0 ? lines[lines.length - 1] : fallback;
  const isUserConfigError =
    /^(ValueError|KeyError):/i.test(lastLine) ||
    /HBM OOM/i.test(lastLine) ||
    /exceeds usable HBM/i.test(lastLine);
  const cleanMsg = lastLine.replace(/^(ValueError|RuntimeError|FileNotFoundError|KeyError):\s*/i, '');
  return {
    status: isUserConfigError ? 400 : 500,
    error: cleanMsg || fallback,
    details: lines.length > 1 ? raw : undefined,
  };
}

async function buildCatalog(): Promise<CatalogResponse> {
  const hasHeterosimCpu = await checkHasHeterosimCpu();
  if (cachedCatalog) {
    cachedCatalog.has_heterosim_cpu = hasHeterosimCpu;
    return cachedCatalog;
  }

  let version = '0.0.0';
  try {
    version = (await fs.readFile(path.join(REPO_ROOT, 'VERSION'), 'utf-8')).trim();
  } catch {
    // ignore missing VERSION
  }

  const profilesDir = path.join(REPO_ROOT, 'modules', 'framework_graph', 'assets', 'profiles');
  const profiles: ProfileEntry[] = [];
  try {
    const files = (await fs.readdir(profilesDir)).filter((f) => f.endsWith('.json')).sort();
    for (const file of files) {
      const content = await fs.readFile(path.join(profilesDir, file), 'utf-8');
      const parsed = JSON.parse(content) as Record<string, unknown>;
      profiles.push({
        profile_id: String(parsed.profile_id ?? file.replace(/\.json$/, '')),
        framework: String(parsed.framework ?? 'unknown'),
        display_name: String(parsed.display_name ?? parsed.profile_id ?? file),
        scheduler_policy: typeof parsed.scheduler_policy === 'string' ? parsed.scheduler_policy : undefined,
        chunked_prefill_size: typeof parsed.chunked_prefill_size === 'number' ? parsed.chunked_prefill_size : undefined,
        max_running_requests: typeof parsed.max_running_requests === 'number' ? parsed.max_running_requests : undefined,
        hip_graph_mode: typeof parsed.hip_graph_mode === 'string' ? parsed.hip_graph_mode : undefined,
        kv_block_size: typeof parsed.kv_block_size === 'number' ? parsed.kv_block_size : undefined,
        gpu_mem_utilization: typeof parsed.gpu_mem_utilization === 'number' ? parsed.gpu_mem_utilization : undefined,
        spec_algorithm: typeof parsed.spec_algorithm === 'string' ? parsed.spec_algorithm : undefined,
        provenance:
          parsed.provenance && typeof parsed.provenance === 'object'
            ? (parsed.provenance as ProfileEntry['provenance'])
            : undefined,
        raw: parsed,
      });
    }
  } catch (err) {
    console.warn('Failed reading profiles directory:', err);
  }

  const coDir = path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'real_aiter_co');
  let coFiles: string[] = [];
  try {
    coFiles = (await fs.readdir(coDir)).filter((f) => f.endsWith('.co')).sort();
  } catch {
    coFiles = [];
  }

  let manifestExists = false;
  try {
    await fs.access(path.join(REPO_ROOT, 'modules', 'kernel_isa', 'assets', 'kernel_manifest.json'));
    manifestExists = true;
  } catch {
    manifestExists = false;
  }

  // Introspect BUILTIN_MODELS and GPU_REGISTRY directly from Python source
  const introspectCode = `
import json
from modules.framework_graph.src.adapter import BUILTIN_MODELS, GPU_HBM_GB
from modules.kernel_isa.src.gpu_registry import GPU_REGISTRY
models = []
for k, v in BUILTIN_MODELS.items():
    models.append({
        "id": k,
        "name": v.get("name", k),
        "attn_type": v.get("attn_type", "gqa"),
        "num_layers": int(v.get("num_layers", 0)),
        "total_params_b": float(v.get("total_params_b", 0.0)),
        "n_routed": int(v.get("n_routed", 0)),
        "topk": int(v.get("topk", 0)),
    })
gpus = []
for k, v in GPU_REGISTRY.items():
    gpus.append({
        "id": k,
        "name": v.get("name", f"AMD Instinct {k.upper()}"),
        "gfx_arch": v.get("gfx_arch", ""),
        "hbm_gb": float(GPU_HBM_GB.get(k, 192.0)),
        "cus": int(v.get("cus", 0)),
    })
print(json.dumps({"models": models, "gpus": gpus}))
`;

  let models: CatalogResponse['models'] = [];
  let gpus: CatalogResponse['gpus'] = [];
  try {
    const { stdout } = await runPython(['-c', introspectCode], 15_000);
    const data = JSON.parse(stdout) as {
      models: CatalogResponse['models'];
      gpus: CatalogResponse['gpus'];
    };
    models = data.models;
    gpus = data.gpus;
  } catch (err) {
    console.warn('Python catalog introspection failed:', err);
  }

  const gfx942Count = coFiles.filter((f) => f.includes('gfx942')).length;
  const gfx950Count = coFiles.filter((f) => f.includes('gfx950')).length;

  cachedCatalog = {
    version,
    has_heterosim_cpu: hasHeterosimCpu,
    profiles,
    models,
    gpus,
    parallels: ALLOWED_PARALLELS,
    presets: [
      {
        id: 'full-fast',
        label: 'Full Fast',
        modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'fast' },
        description: 'Sub-20ms steady-state mean-field sweep for rapid hyperparameter exploration.',
      },
      {
        id: 'fast-des',
        label: 'Fast + DES',
        modes: { framework_graph: 'fast', kernel_isa: 'fast', microarch: 'fast', serving: 'cycle' },
        description: 'Event-driven discrete-event serving scheduler with calibrated roofline operator costs.',
      },
      {
        id: 'hybrid-co-fast-serving',
        label: 'Hybrid .co + Fast Serving',
        modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'fast' },
        description: 'Real AMDGPU .co disassembly via heterosim_cpu combined with fast steady-state extrapolation.',
      },
      {
        id: 'hybrid-co',
        label: 'Hybrid .co + DES',
        modes: { framework_graph: 'fast', kernel_isa: 'cycle', microarch: 'fast', serving: 'cycle' },
        description: 'Real .co instruction simulation paired with full discrete-event scheduling.',
      },
      {
        id: 'full-cycle',
        label: 'Full Cycle',
        modes: { framework_graph: 'cycle', kernel_isa: 'cycle', microarch: 'cycle', serving: 'cycle' },
        description: 'Maximum mechanistic fidelity across all four simulator layers.',
      },
    ],
    kernels: {
      total_co_files: coFiles.length,
      gfx942_count: gfx942Count,
      gfx950_count: gfx950Count,
      other_count: Math.max(0, coFiles.length - gfx942Count - gfx950Count),
      manifest_exists: manifestExists,
      sample_files: coFiles,
    },
  };

  return cachedCatalog;
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '2mb' }));

  app.get('/api/health', (_req, res) => {
    res.json({ status: 'ok', service: 'heterosim-gpu-workbench' });
  });

  app.get('/api/catalog', async (_req, res) => {
    try {
      const catalog = await buildCatalog();
      res.json(catalog);
    } catch (err) {
      res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to load catalog' });
    }
  });

  app.get('/api/alignment', async (_req, res) => {
    const jsonPath = path.join(REPO_ROOT, 'tools', 'alignment_out', 'alignment_report.json');
    const mdPath = path.join(REPO_ROOT, 'tools', 'alignment_out', 'alignment_report.md');
    try {
      const rawJson = await fs.readFile(jsonPath, 'utf-8');
      let markdown = '';
      try {
        markdown = await fs.readFile(mdPath, 'utf-8');
      } catch {
        markdown = '';
      }
      res.json({
        report: JSON.parse(rawJson),
        markdown,
        source: 'tools/alignment_out/alignment_report.json',
      });
    } catch (err) {
      res.status(404).json({
        error: 'No saved alignment report found.',
        details: err instanceof Error ? err.message : String(err),
      });
    }
  });

  app.post('/api/alignment/run', async (req, res) => {
    const kernelMode = sanitizeMode(req.body?.kernel_mode, 'fast');
    const microarchMode = sanitizeMode(req.body?.microarch_mode, 'fast');
    const servingMode = sanitizeMode(req.body?.serving_mode, 'cycle');
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-align-'));
    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });

    try {
      if (kernelMode === 'cycle') {
        await ensureHeterosimCpu();
      }
      const args = [
        '-m',
        'orchestrator',
        'benchmark',
        '--kernel-mode',
        kernelMode,
        '--microarch-mode',
        microarchMode,
        '--serving-mode',
        servingMode,
        '--axes',
        '0,1,2,3,4,5,6,7',
        '--out-dir',
        tmpDir,
      ];
      if (kernelMode === 'cycle') {
        args.push('--cache-json', WEB_ORACLE_CACHE_JSON);
      }
      await runPython(args, kernelMode === 'cycle' ? 600_000 : 180_000, abortCtrl.signal);
      const rawJson = await fs.readFile(path.join(tmpDir, 'alignment_report.json'), 'utf-8');
      let markdown = '';
      try {
        markdown = await fs.readFile(path.join(tmpDir, 'alignment_report.md'), 'utf-8');
      } catch {
        markdown = '';
      }
      res.json({
        report: JSON.parse(rawJson),
        markdown,
        source: `live(${kernelMode}/${microarchMode}/${servingMode})`,
      });
    } catch (err) {
      if (res.writableEnded || abortCtrl.signal.aborted) return;
      const formatted = formatPythonError(err, 'Alignment benchmark failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
  });

  app.post('/api/simulate', async (req, res) => {
    const body = req.body ?? {};
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const parallel = ALLOWED_PARALLELS.includes(String(body.parallel)) ? String(body.parallel) : 'ep8';
    const modes = sanitizeModes(body.modes, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'fast',
    });
    const concurrencies = sanitizeConcurrencies(body.concurrencies);
    const isl = sanitizeInt(body.isl, 64, 131072, 8192);
    const osl = sanitizeInt(body.osl, 16, 32768, 1024);
    const mtpK = sanitizeInt(body.mtp_k, 0, 8, 0);
    const mtpAlpha = sanitizeFloat(body.mtp_alpha, 0.0, 1.0, 0.8);
    const prefixHitRate = sanitizeFloat(body.prefix_hit_rate, 0.0, 1.0, 0.0);

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-run-'));
    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const usesCycleKernel = modes.kernel_isa === 'cycle';
      if (usesCycleKernel) {
        await ensureHeterosimCpu();
      }
      const args = [
        '-m',
        'orchestrator',
        'run',
        '--profile',
        profile,
        '--model',
        model,
        '--gpu',
        gpu,
        '--parallel',
        parallel,
        '--framework-mode',
        modes.framework_graph,
        '--kernel-mode',
        modes.kernel_isa,
        '--microarch-mode',
        modes.microarch,
        '--serving-mode',
        modes.serving,
        '--isl',
        String(isl),
        '--osl',
        String(osl),
        '--mtp-k',
        String(mtpK),
        '--mtp-alpha',
        String(mtpAlpha),
        '--prefix-hit-rate',
        String(prefixHitRate),
        '--concurrencies',
        ...concurrencies.map(String),
        '--out-dir',
        tmpDir,
      ];
      if (usesCycleKernel) {
        args.push('--cache-json', WEB_ORACLE_CACHE_JSON);
      }

      await runPython(args, usesCycleKernel ? 600_000 : 180_000, abortCtrl.signal);
      const reportRaw = await fs.readFile(path.join(tmpDir, 'e2e_report.json'), 'utf-8');
      const mdRaw = await fs.readFile(path.join(tmpDir, 'e2e_report.md'), 'utf-8').catch(() => '');

      res.json({
        report: JSON.parse(reportRaw),
        markdown: mdRaw,
      });
    } catch (err) {
      if (res.writableEnded) return;
      const formatted = formatPythonError(err, 'Simulation failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
  });

  app.post('/api/compare', async (req, res) => {
    const body = req.body ?? {};
    const profile = sanitizeId(body.profile, 'inferencex_dsr1_mi300x_sglang_v0519');
    const model = sanitizeId(body.model, 'deepseek-r1-671b');
    const gpu = ALLOWED_GPUS.has(String(body.gpu)) ? String(body.gpu) : 'mi300x';
    const parallel = ALLOWED_PARALLELS.includes(String(body.parallel)) ? String(body.parallel) : 'ep8';
    const concurrencies = sanitizeConcurrencies(body.concurrencies);
    const isl = sanitizeInt(body.isl, 64, 131072, 8192);
    const osl = sanitizeInt(body.osl, 16, 32768, 1024);
    const modesA = sanitizeModes(body.modes_a, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'cycle',
    });
    const modesB = sanitizeModes(body.modes_b, {
      framework_graph: 'fast',
      kernel_isa: 'fast',
      microarch: 'fast',
      serving: 'fast',
    });
    const labelA =
      typeof body.label_a === 'string' && body.label_a.trim().length > 0
        ? body.label_a.trim().slice(0, 48)
        : 'DES-cycle';
    const labelB =
      typeof body.label_b === 'string' && body.label_b.trim().length > 0
        ? body.label_b.trim().slice(0, 48)
        : 'SteadyState-fast';

    const toModeStr = (m: ModuleModes) =>
      `framework_graph=${m.framework_graph},kernel_isa=${m.kernel_isa},microarch=${m.microarch},serving=${m.serving}`;

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'hsim-cmp-'));
    const abortCtrl = new AbortController();
    res.on('close', () => {
      if (!res.writableEnded) abortCtrl.abort();
    });
    try {
      const usesCycleKernel = modesA.kernel_isa === 'cycle' || modesB.kernel_isa === 'cycle';
      if (usesCycleKernel) {
        await ensureHeterosimCpu();
      }
      const args = [
        '-m',
        'orchestrator',
        'compare',
        '--profile',
        profile,
        '--model',
        model,
        '--gpu',
        gpu,
        '--parallel',
        parallel,
        '--isl',
        String(isl),
        '--osl',
        String(osl),
        '--concurrencies',
        ...concurrencies.map(String),
        '--modes-a',
        toModeStr(modesA),
        '--modes-b',
        toModeStr(modesB),
        '--label-a',
        labelA,
        '--label-b',
        labelB,
        '--out-dir',
        tmpDir,
      ];
      if (usesCycleKernel) {
        args.push('--cache-json', WEB_ORACLE_CACHE_JSON);
      }

      await runPython(args, usesCycleKernel ? 600_000 : 180_000, abortCtrl.signal);
      const compRaw = await fs.readFile(path.join(tmpDir, 'comparison.json'), 'utf-8');
      const mdRaw = await fs.readFile(path.join(tmpDir, 'comparison.md'), 'utf-8').catch(() => '');

      res.json({
        ...JSON.parse(compRaw),
        markdown: mdRaw,
      });
    } catch (err) {
      if (res.writableEnded) return;
      const formatted = formatPythonError(err, 'Comparison failed');
      res.status(formatted.status).json({ error: formatted.error, details: formatted.details });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true }).catch(() => {});
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true, hmr: false },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(REPO_ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, HOST, () => {
    console.log(`HeteroSim-GPU Workbench listening on http://${HOST}:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
