"""Layer 3: Inference framework extraction (SGLang/vLLM/AITER), HBM budget modeling, and execution DAG tracing."""
from .src.adapter import (
    BUILTIN_MODELS,
    FRAMEWORK_PROFILES,
    calibrate_profile_from_rocprofv3,
    compute_model_hbm_budget,
    default_profiles_dir,
    inspect_docker_framework_metadata,
    load_framework_profile,
    load_hf_config,
    load_model_spec,
    pad_to_hip_graph_bucket,
)
from .src.image_extractor import (
    extract_backend_plugins_from_tree,
    extract_framework_profile,
    parse_launch_command,
)
from .src.dryrun_tracer import (
    build_graph_from_model_spec,
    trace_from_rocprofv3_csv,
    trace_via_pytorch_meta_dryrun,
)
from .src.pipeline import build_framework_bundle
from .analyzer import analyze_framework_bundle, audit_all_profiles, compare_framework_modes

__all__ = [
    "BUILTIN_MODELS",
    "FRAMEWORK_PROFILES",
    "calibrate_profile_from_rocprofv3",
    "compute_model_hbm_budget",
    "default_profiles_dir",
    "inspect_docker_framework_metadata",
    "load_framework_profile",
    "load_hf_config",
    "load_model_spec",
    "pad_to_hip_graph_bucket",
    "extract_backend_plugins_from_tree",
    "extract_framework_profile",
    "parse_launch_command",
    "build_graph_from_model_spec",
    "trace_from_rocprofv3_csv",
    "trace_via_pytorch_meta_dryrun",
    "build_framework_bundle",
    "analyze_framework_bundle",
    "audit_all_profiles",
    "compare_framework_modes",
]
