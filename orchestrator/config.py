"""
orchestrator/config.py — Per-module mode presets, CLI mode-string parser, and config loader.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from contracts import ModuleModes, PipelineConfig, validate_mode

MODE_PRESETS: Dict[str, Dict[str, str]] = {
    "full-fast": {
        "framework_graph": "fast",
        "kernel_isa": "fast",
        "microarch": "fast",
        "serving": "fast",
    },
    "fast-des": {
        "framework_graph": "fast",
        "kernel_isa": "fast",
        "microarch": "fast",
        "serving": "cycle",
    },
    "hybrid-co": {
        "framework_graph": "fast",
        "kernel_isa": "cycle",
        "microarch": "fast",
        "serving": "cycle",
    },
    "hybrid-co-fast-serving": {
        "framework_graph": "fast",
        "kernel_isa": "cycle",
        "microarch": "fast",
        "serving": "fast",
    },
    "deep-cycle": {
        "framework_graph": "cycle",
        "kernel_isa": "cycle",
        "microarch": "cycle",
        "serving": "cycle",
    },
    "full-cycle": {
        "framework_graph": "cycle",
        "kernel_isa": "cycle",
        "microarch": "cycle",
        "serving": "cycle",
    },
    "lockstep-layer": {
        "framework_graph": "cycle",
        "kernel_isa": "cycle",
        "microarch": "cycle",
        "serving": "cycle",
    },
}

# Preset-specific pipeline defaults. Explicit CLI flags / overrides always take precedence.
# - `deep-cycle`: previous unified E2E cycle-mode preset (microarch IO + all-loops + cosim + fabric),
#                 without Stage 3.5 microscope or Stage 4e continuous lockstep.
# - `full-cycle`: default strict top-down L4 -> L3 -> L2 -> L1 finest-granularity preset combining
#                 `deep-cycle` with extracted 4b/4c/4d trace+ablation+Perfetto execution, accounting
#                 guards, and closed-loop Stage 4e N-GPU cross-layer real `.co` lockstep execution
#                 (`lockstep_scope="both"`). Opt out via `--no-lockstep-layer` or `--preset deep-cycle`.
# - `lockstep-layer`: backwards-compatible alias for `full-cycle` with Stage 4e lockstep enabled.
PRESET_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "deep-cycle": {
        "io_mode": "microarch",
        "io_algo": "autotune",
        "enable_cosim": True,
        "fabric_topology": True,
        "all_loops": True,
        "with_microscope": False,
        "strict_layer_trace": False,
        "lockstep_layer": False,
    },
    "full-cycle": {
        "io_mode": "microarch",
        "io_algo": "autotune",
        "enable_cosim": True,
        "fabric_topology": True,
        "all_loops": True,
        "with_microscope": True,
        "strict_layer_trace": True,
        "lockstep_layer": True,
        "lockstep_scope": "both",
    },
    "lockstep-layer": {
        "io_mode": "microarch",
        "io_algo": "autotune",
        "enable_cosim": True,
        "fabric_topology": True,
        "all_loops": True,
        "with_microscope": True,
        "strict_layer_trace": True,
        "lockstep_layer": True,
        "lockstep_scope": "both",
    },
}

_ALIASES = {
    "fg": "framework_graph",
    "framework": "framework_graph",
    "framework_graph": "framework_graph",
    "ki": "kernel_isa",
    "kernel": "kernel_isa",
    "kernel_isa": "kernel_isa",
    "ma": "microarch",
    "microarch": "microarch",
    "sv": "serving",
    "serving": "serving",
}


def parse_modes_string(spec: str, base: Optional[ModuleModes] = None) -> ModuleModes:
    """Parse e.g. 'framework_graph=fast,kernel_isa=cycle,microarch=fast,serving=cycle'."""
    cur = base.to_dict() if base is not None else ModuleModes().to_dict()
    if not spec:
        return ModuleModes.from_dict(cur)
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            raise ValueError(f"Invalid mode override {token!r}; expected module=cycle|fast")
        k, v = token.split("=", 1)
        canon = _ALIASES.get(k.strip().lower())
        if not canon:
            raise ValueError(f"Unknown module {k!r}; expected one of framework_graph, kernel_isa, microarch, serving")
        cur[canon] = validate_mode(v, canon)
    return ModuleModes.from_dict(cur)


def resolve_pipeline_config(
    config_path: str = "",
    preset: str = "",
    modes_str: str = "",
    framework_mode: Optional[str] = None,
    kernel_mode: Optional[str] = None,
    microarch_mode: Optional[str] = None,
    serving_mode: Optional[str] = None,
    overrides: Optional[dict] = None,
    **extra_overrides,
) -> PipelineConfig:
    if config_path:
        cfg = PipelineConfig.from_json(config_path)
    else:
        cfg = PipelineConfig()

    if preset:
        if preset not in MODE_PRESETS:
            raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(MODE_PRESETS.keys())}")
        cfg.modes = ModuleModes(**MODE_PRESETS[preset])
        for pk, pv in (PRESET_DEFAULTS.get(preset) or {}).items():
            setattr(cfg, pk, pv)

    if modes_str:
        cfg.modes = parse_modes_string(modes_str, base=cfg.modes)

    if framework_mode:
        cfg.modes.framework_graph = validate_mode(framework_mode, "framework_graph")
    if kernel_mode:
        cfg.modes.kernel_isa = validate_mode(kernel_mode, "kernel_isa")
    if microarch_mode:
        cfg.modes.microarch = validate_mode(microarch_mode, "microarch")
    if serving_mode:
        cfg.modes.serving = validate_mode(serving_mode, "serving")

    merged_overrides = dict(overrides or {})
    if extra_overrides:
        merged_overrides.update(extra_overrides)

    if merged_overrides:
        valid_fields = set(PipelineConfig.__dataclass_fields__.keys())
        for k, v in merged_overrides.items():
            if k not in valid_fields:
                raise ValueError(
                    f"Unknown PipelineConfig override key {k!r}; valid keys: {sorted(valid_fields)}"
                )
            if v is not None:
                setattr(cfg, k, v)
        cfg.__post_init__()
    return cfg
