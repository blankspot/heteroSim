"""
modules/serving/src/pd_disagg.py — First-Principles Prefill-Decode (PD) Disaggregation Engine.

Models large-scale disaggregated LLM serving (DeepSeek Mooncake 32P+144D, SGLang sgl-router,
vLLM NIXL, AMD MI355X 4P+5D / 1P+2D / 2P+6D clusters) strictly from hardware & network physics:
  - Dedicated Prefill Pool: `num_prefill_instances` replicas, each running `prefill_parallel`
    (e.g. `ep8` / `tp8` / `ep16`), executing chunked prefill at full compute utilization with
    zero decode-step interleaving.
  - Dedicated Decode Pool: `num_decode_instances` replicas, each running `decode_parallel`
    (e.g. `ep8` / `dp16_ep16` / `dp32_ep32` / `dp64_ep64` / `dp128_ep128`), executing pure
    Full-HIP-Graph decode steps with ZERO prefill head-of-line blocking!
  - Physical RDMA KV-Cache Transfer (Mooncake / NIXL / HiCache):
      * Exact per-request KV bytes:
          - MLA (DeepSeek-R1/V3, GLM-5.3, Kimi-K2.5):
            `L * ((kv_lora + qk_rope) * kv_bpe + dsa_indexer_bytes)` per token (~35 KB/tok FP8!)
          - GQA (Llama-3.3-70B, Qwen3-235B):
            `L * 2 * n_kv_heads * head_dim * kv_bpe` per token (~164-328 KB/tok!)
      * Transferred over per-GPU 400G/800G RoCEv2/IB RDMA NICs (`run_xgmi_comm(..., mode="p2p")`)
        either layer-by-layer pipelined during prefill or bulk at prefill completion.
  - Exact 3-stage pipeline flow conservation (`lambda_cluster = min(lambda_P, lambda_KV, lambda_D)`):
      * Derives aggregate cluster `tot_tok_s_gpu` & `out_tok_s_gpu` across ALL `N_P + N_D` GPUs,
        user `interactivity` (pure decode, zero prefill stalls), `ttft_ms` (prefill + KV RDMA),
        stage utilizations (`prefill_util`, `kv_rdma_util`, `decode_util`), and optimal P:D split.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional

from modules.framework_graph.src.adapter import (
    compute_model_hbm_budget,
    estimate_hip_graph_workspace_gb,
    estimate_spec_draft_weight_gb,
    resolve_parallel_topology,
)
from modules.framework_graph.src.dryrun_tracer import build_graph_from_model_spec
from modules.kernel_isa.src.gpu_registry import default_manifest_path
from modules.serving.src.moe_routing import expected_normal_max
from modules.serving.src.step_oracle import HeteroSimStepOracle

_KV_IO_ENGINE_CACHE: Dict[tuple, Any] = {}


def compute_kv_transfer_bytes(model: Dict[str, Any], seq_len: int) -> int:
    """
    Exact KV-cache payload (bytes) transferred from a Prefill instance to a Decode instance
    for a single request of prompt length `seq_len`.
    """
    n_layers = max(1, int(model.get("num_layers", 61)))
    kv_bpe = float(model.get("kv_dtype_bytes", 1.0 if model.get("attn_type") == "mla" else 2.0))
    if model.get("attn_type") == "mla":
        kv_dim = int(model.get("kv_compressed", int(model.get("kv_lora", 512)) + int(model.get("qk_rope", 64))))
        dsa_idx = float(model.get("dsa_indexer_bytes_per_tok", 0))
        per_tok_layer = kv_dim * kv_bpe + dsa_idx
    else:
        n_kv_heads = max(1, int(model.get("n_kv_heads", 8)))
        head_dim = max(1, int(model.get("head_dim", 128)))
        per_tok_layer = 2.0 * n_kv_heads * head_dim * kv_bpe
    return int(round(max(1, int(seq_len)) * n_layers * per_tok_layer))


class DisaggregatedPDServingModel:
    """
    First-principles Prefill-Decode (PD) Disaggregated Serving Simulator for multi-node
    (16/32/64/128+ GPU) AMD Instinct clusters.
    """

    def __init__(
        self,
        cache,
        model: Dict[str, Any],
        gpu: Dict[str, Any],
        profile: Dict[str, Any],
        num_prefill_instances: int = 1,
        num_decode_instances: int = 2,
        prefill_parallel: str = "ep8",
        decode_parallel: str = "ep8",
        mtp_k: int = 0,
        mtp_alpha: float = 0.80,
        kv_transfer_mode: str = "layer_pipelined",  # 'layer_pipelined' (Mooncake/NIXL) | 'bulk'
    ):
        self.cache = cache
        self.model = model
        self.base_gpu = copy.deepcopy(gpu)
        self.profile = copy.deepcopy(profile)
        self.num_p_inst = max(1, int(num_prefill_instances))
        self.num_d_inst = max(1, int(num_decode_instances))
        self.prefill_parallel = str(prefill_parallel)
        self.decode_parallel = str(decode_parallel)
        self.mtp_k = max(0, int(mtp_k))
        self.mtp_alpha = float(mtp_alpha)
        self.kv_transfer_mode = str(kv_transfer_mode).lower()

        # Resolve independent Prefill and Decode instance topologies
        self.p_topo = resolve_parallel_topology(
            parallel=self.prefill_parallel,
            num_gpus=int(gpu.get("num_gpus", 8)),
            profile=self.profile,
            model=self.model,
        )
        self.d_topo = resolve_parallel_topology(
            parallel=self.decode_parallel,
            num_gpus=int(gpu.get("num_gpus", 8)),
            profile=self.profile,
            model=self.model,
        )
        self.p_gpus_per_inst = int(self.p_topo["world_size"])
        self.d_gpus_per_inst = int(self.d_topo["world_size"])
        self.total_p_gpus = self.num_p_inst * self.p_gpus_per_inst
        self.total_d_gpus = self.num_d_inst * self.d_gpus_per_inst
        self.total_gpus = self.total_p_gpus + self.total_d_gpus

        # Build dedicated Prefill and Decode step oracles (zero cross-phase interference)
        p_gpu = copy.deepcopy(self.base_gpu)
        p_gpu["num_gpus"] = self.p_gpus_per_inst
        d_gpu = copy.deepcopy(self.base_gpu)
        d_gpu["num_gpus"] = self.d_gpus_per_inst

        p_graph = build_graph_from_model_spec(
            self.model,
            framework=self.profile.get("framework", "sglang"),
            parallel=self.prefill_parallel,
            tp_size=self.p_topo["attn_tp_size"],
            dp_size=self.p_topo["dp_size"],
            ep_size=self.p_topo["ep_size"],
            gfx_arch=p_gpu["gfx_arch"],
            manifest_path=default_manifest_path(),
            profile=self.profile,
            topology=self.p_topo,
        )
        d_graph = build_graph_from_model_spec(
            self.model,
            framework=self.profile.get("framework", "sglang"),
            parallel=self.decode_parallel,
            tp_size=self.d_topo["attn_tp_size"],
            dp_size=self.d_topo["dp_size"],
            ep_size=self.d_topo["ep_size"],
            gfx_arch=d_gpu["gfx_arch"],
            manifest_path=default_manifest_path(),
            profile=self.profile,
            topology=self.d_topo,
        )

        # Prefill instances do not run speculative draft steps; Decode instances run full MTP
        self.p_oracle = HeteroSimStepOracle(
            self.cache, self.model, p_gpu, self.profile,
            parallel=self.prefill_parallel, mtp_k=0, mtp_alpha=self.mtp_alpha,
            exec_graph=p_graph, topology=self.p_topo,
        )
        self.d_oracle = HeteroSimStepOracle(
            self.cache, self.model, d_gpu, self.profile,
            parallel=self.decode_parallel, mtp_k=self.mtp_k, mtp_alpha=self.mtp_alpha,
            exec_graph=d_graph, topology=self.d_topo,
        )
        d_kv_scale_ov = float(self.profile.get("kv_scale_overhead_ratio", 0.0) or 0.0)
        if d_kv_scale_ov == 0.0 and float(self.model.get("kv_dtype_bytes", 2.0)) <= 1.0:
            d_kv_scale_ov = 0.03125
        self.d_hbm_budget = compute_model_hbm_budget(
            self.model,
            d_gpu.get("name_key", "mi355x"),
            parallel=self.decode_parallel,
            num_gpus=self.d_topo["world_size"],
            gpu_mem_util=self.profile.get("gpu_mem_utilization", 0.85),
            eplb_num_redundant_experts=(
                self.profile.get("eplb_num_redundant_experts", 0)
                if self.profile.get("eplb_enabled", False) else 0
            ),
            activation_headroom_gb=self.profile.get("activation_headroom_gb", 14.0),
            kv_scale_overhead_ratio=d_kv_scale_ov,
            spec_draft_weight_gb=estimate_spec_draft_weight_gb(self.model, self.profile, topology=self.d_topo),
            topology=self.d_topo,
            hip_graph_workspace_gb=estimate_hip_graph_workspace_gb(self.profile),
            framework=self.profile.get("framework", ""),
        )

    def _expected_accepted_tokens(self, use_mtp: bool) -> float:
        if not use_mtp or self.mtp_k <= 0:
            return 1.0
        # Explicit --mtp-k overrides profile spec_num_steps (Review M-02).
        steps = max(1, int(self.mtp_k))
        topk = max(1, int(self.profile.get("spec_eagle_topk", 1)))
        eff_alpha = min(0.97, 1.0 - math.pow(1.0 - self.mtp_alpha, math.sqrt(topk)))
        acc = 1.0
        p_stay = 1.0
        for _ in range(steps):
            p_stay *= eff_alpha
            acc += p_stay
        return acc

    def _eval_kv_rdma_transfer(self, seq_len: int) -> Dict[str, float]:
        """
        Compute physical RDMA KV-cache transfer latency & sustainable bandwidth per Prefill instance.
        In MLA (DP-Attention), each DP rank holds the full latent KV for its prompts and transfers
        via its dedicated RDMA NIC (1 NIC per GPU). In GQA TP=T, T GPUs transfer their 1/T KV head
        shards in parallel across T independent NIC rails!
        """
        total_kv_bytes = compute_kv_transfer_bytes(self.model, seq_len)
        p_attn_tp = max(1, int(self.p_topo["attn_tp_size"]))
        p_pp = max(1, int(self.p_topo["pp_size"]))
        # Each GPU in the owning Prefill TP*PP group sends its local KV shard over its own RDMA NIC
        send_nics_per_req = max(1, p_attn_tp * p_pp)
        bytes_per_nic = float(total_kv_bytes) / float(send_nics_per_req)

        multi_arch = self.base_gpu["multi_arch"]
        gpn = int(self.profile.get("gpus_per_node", self.p_topo.get("gpus_per_node", 8)))
        rdma_gbps = self.profile.get("inter_node_nic_gbps", None)
        rdma_lat = self.profile.get("inter_node_rdma_lat_us", None)

        # Single-request bulk RDMA P2P time via per-GPU NIC rail
        n_layers = max(1, int(self.model.get("num_layers", 61)))
        if self.kv_transfer_mode == "layer_pipelined":
            # Each layer's KV shard is pushed asynchronously as soon as that layer completes:
            # exposed tail latency after final layer = 1 layer's RDMA P2P transfer + handshake RTT
            one_layer_bytes = bytes_per_nic / float(n_layers)
            exposed_us = self.cache.run_xgmi_comm(
                multi_arch, int(round(one_layer_bytes)), mode="p2p",
                num_gpus=max(self.total_gpus, gpn * 2), gpus_per_node=gpn,
                rdma_bw_gbps=rdma_gbps, rdma_lat_us=rdma_lat,
            )
            full_us = self.cache.run_xgmi_comm(
                multi_arch, int(round(bytes_per_nic)), mode="p2p",
                num_gpus=max(self.total_gpus, gpn * 2), gpus_per_node=gpn,
                rdma_bw_gbps=rdma_gbps, rdma_lat_us=rdma_lat,
            )
        else:
            full_us = self.cache.run_xgmi_comm(
                multi_arch, int(round(bytes_per_nic)), mode="p2p",
                num_gpus=max(self.total_gpus, gpn * 2), gpus_per_node=gpn,
                rdma_bw_gbps=rdma_gbps, rdma_lat_us=rdma_lat,
            )
            exposed_us = full_us

        # Aggregate sustainable RDMA KV bandwidth across ALL Prefill-side NICs (bounded by Decode-side NICs too)
        active_fabric_nics = min(self.total_p_gpus, self.total_d_gpus)
        eff_nic_gbs = (bytes_per_nic / max(1e-3, full_us)) * 1e-3  # GB/s per NIC including protocol latency
        cluster_kv_bw_gbs = active_fabric_nics * eff_nic_gbs
        max_kv_req_s = (cluster_kv_bw_gbs * 1e9) / max(1.0, float(total_kv_bytes))
        return {
            "kv_bytes_per_req": total_kv_bytes,
            "kv_bytes_per_req_mb": round(total_kv_bytes / (1024.0 * 1024.0), 3),
            "kv_full_transfer_ms": full_us / 1000.0,
            "kv_exposed_ms": exposed_us / 1000.0,
            "max_kv_req_s": max_kv_req_s,
            "cluster_kv_bw_gbs": round(cluster_kv_bw_gbs, 2),
        }

    def evaluate_kv_transfer_network(self, isl: int, num_reqs: int = 1, fidelity: str = "flow") -> Dict[str, Any]:
        """Detailed die-aware network simulation for the PD KV-cache RDMA transfer path.

        Uses the shared L2-io / L1-memio engine (leaf/spine RDMA topology, PCIe/NIC links,
        link utilization, queueing, credit/ECN metrics).  Returns a compact summary suitable
        for serving reports; the authoritative legacy scalar model above is unchanged.
        """
        try:
            from contracts import build_system_topology
            from modules.kernel_isa.src.l2_io.engine import L2IoEngine
        except Exception as exc:  # pragma: no cover - defensive for standalone use
            return {"error": f"{type(exc).__name__}: {exc}"}
        arch = str(self.base_gpu.get("name_key") or "").lower()
        if arch not in ("mi300x", "mi325x", "mi350x", "mi355x"):
            arch = "mi355x" if str(self.base_gpu.get("gfx_arch", "")) == "gfx950" else "mi300x"
        gpn = max(1, min(8, int(self.profile.get("gpus_per_node", 8) or 8)))
        total_gpus = max(2, int(self.total_gpus))
        nodes = int(math.ceil(total_gpus / float(gpn)))
        src_gpu = 0
        dst_gpu = min(total_gpus - 1, int(self.total_p_gpus))
        kv_bytes = compute_kv_transfer_bytes(self.model, isl) * max(1, int(num_reqs))
        cache_key = (arch, total_gpus, gpn, nodes, fidelity)
        eng = _KV_IO_ENGINE_CACHE.get(cache_key)
        if eng is None:
            topo = build_system_topology(arch=arch, gpus=total_gpus, nodes=nodes, gpus_per_node=gpn)
            eng = L2IoEngine(topology=topo, fidelity=fidelity)
            _KV_IO_ENGINE_CACHE[cache_key] = eng
        res = eng.evaluate(
            "pd_kv_transfer", int(kv_bytes), participants=[src_gpu, dst_gpu],
            protocol="rdma", metadata={"pairs": [[src_gpu, dst_gpu]]},
        )
        top_links = [
            {
                "link_id": lm["link_id"], "kind": lm["kind"],
                "utilization_pct": lm["utilization_pct"],
                "avg_queue_delay_us": lm["avg_queue_delay_us"],
                "credit_stalls": lm["credit_stalls"], "ecn_marks": lm["ecn_marks"],
            }
            for lm in res.get("link_metrics", [])[:5]
        ]
        return {
            "source": "l2_io/l1_memio",
            "fidelity": fidelity,
            "topology": eng.topology.name,
            "topology_summary": eng.topology.summary(),
            "src_gpu": src_gpu, "dst_gpu": dst_gpu,
            "kv_bytes": int(kv_bytes),
            "total_us": res["total_us"],
            "exposed_io_us": res["exposed_io_us"],
            "latency_p99_us": res["latency_p99_us"],
            "bottlenecks": res.get("bottlenecks", [])[:3],
            "top_links": top_links,
            "num_messages": res.get("metadata", {}).get("num_flows", 0),
        }

    def run(
        self,
        decode_concurrency_per_inst: int = 64,
        isl: int = 8192,
        osl: int = 1024,
        prefix_hit_rate: float = 0.0,
        prefill_batch_tokens: Optional[int] = None,
        include_network_detail: bool = True,
    ) -> Dict[str, Any]:
        """
        Evaluate steady-state disaggregated serving at `decode_concurrency_per_inst` active decode
        sequences per Decode instance.
        """
        eff_isl = max(1, int(round(isl * (1.0 - max(0.0, min(0.95, prefix_hit_rate))))))
        avg_dec_kv = int(round(isl + osl * 0.5))
        avg_pf_kv = int(round(eff_isl * 0.5))

        # --- Stage 1: Dedicated Prefill Pool ---
        # All DP ranks in a Prefill instance process prompt chunks in parallel (zero decode interference!)
        p_dp = max(1, int(self.p_topo["dp_size"]))
        chunk_sz = max(64, int(self.profile.get("chunked_prefill_size", 8192)))
        pf_tok_per_rank = int(prefill_batch_tokens) if prefill_batch_tokens else min(eff_isl, chunk_sz)
        pf_tok_total_inst = pf_tok_per_rank * p_dp
        pf_res = self.p_oracle.eval_step(
            dec_seqs=0,
            dec_seqs_max_rank=0,
            pf_tokens=pf_tok_total_inst,
            pf_tok_max_rank=pf_tok_per_rank,
            avg_dec_kv=0,
            avg_pf_kv=avg_pf_kv,
        )
        pf_step_ms = max(1e-3, float(pf_res["step_ms"]))
        # Requests per second produced by 1 Prefill instance & full Prefill pool
        pf_inst_in_tok_s = (pf_tok_total_inst * 1000.0) / pf_step_ms
        lambda_prefill_pool = (self.num_p_inst * pf_inst_in_tok_s) / float(eff_isl)
        n_chunks_req = max(1.0, math.ceil(eff_isl / float(pf_tok_per_rank)))
        req_prefill_ms = n_chunks_req * pf_step_ms

        # --- Stage 2: Inter-Node RDMA KV-Cache Transfer ---
        kv_info = self._eval_kv_rdma_transfer(isl)
        lambda_kv_fabric = kv_info["max_kv_req_s"]
        kv_network = self.evaluate_kv_transfer_network(isl) if include_network_detail else {}

        # --- Stage 3: Dedicated Decode Pool (Pure Full-HIP-Graph, Zero Prefill Stalls) ---
        d_dp = max(1, int(self.d_topo["dp_size"]))
        max_kv_seqs = max(1, int(self.d_hbm_budget["total_cluster_kv_tokens"] // max(1, isl + osl)))
        eff_dec_conc_inst = max(1, min(int(decode_concurrency_per_inst), max_kv_seqs))
        mean_dec_rank = eff_dec_conc_inst / float(d_dp)
        if d_dp > 1:
            # First-principles DP-attention rank straggler from heterogeneous OSL completion times:
            # shortest_queue / round_robin keeps variance ~0.35x of pure multinomial across d_dp ranks
            sigma_rank = math.sqrt(max(0.0, mean_dec_rank * (1.0 - 1.0 / float(d_dp))))
            dec_max_rank = max(1, int(math.ceil(mean_dec_rank + 0.35 * expected_normal_max(d_dp) * sigma_rank)))
        else:
            dec_max_rank = max(1, int(eff_dec_conc_inst))
        dec_res = self.d_oracle.eval_step(
            dec_seqs=eff_dec_conc_inst,
            dec_seqs_max_rank=dec_max_rank,
            pf_tokens=0,
            pf_tok_max_rank=0,
            avg_dec_kv=avg_dec_kv,
            avg_pf_kv=0,
        )
        dec_step_ms = max(1e-3, float(dec_res["step_ms"]))
        acc_tok = self._expected_accepted_tokens(bool(dec_res.get("use_mtp", False)))
        tpot_ms = dec_step_ms / max(1.0, acc_tok)
        interactivity = 1000.0 / max(1e-6, tpot_ms)

        d_inst_out_tok_s = eff_dec_conc_inst * interactivity
        lambda_decode_pool = (self.num_d_inst * d_inst_out_tok_s) / float(max(1, osl))

        # --- Flow Conservation Across P -> KV-RDMA -> D ---
        lambda_cluster = min(lambda_prefill_pool, lambda_kv_fabric, lambda_decode_pool)
        if lambda_prefill_pool <= lambda_decode_pool and lambda_prefill_pool <= lambda_kv_fabric:
            bottleneck = "prefill"
        elif lambda_kv_fabric <= lambda_decode_pool:
            bottleneck = "kv_rdma"
        else:
            bottleneck = "decode"

        prefill_util = min(1.0, lambda_cluster / max(1e-9, lambda_prefill_pool))
        kv_rdma_util = min(1.0, lambda_cluster / max(1e-9, lambda_kv_fabric))
        decode_util = min(1.0, lambda_cluster / max(1e-9, lambda_decode_pool))

        # Aggregate cluster throughput normalized per GPU across ALL (Prefill + Decode) chips!
        cluster_in_tok_s = lambda_cluster * isl
        cluster_out_tok_s = lambda_cluster * osl
        out_tok_s_gpu = cluster_out_tok_s / float(self.total_gpus)
        tot_tok_s_gpu = (cluster_in_tok_s + cluster_out_tok_s) / float(self.total_gpus)

        # Effective TTFT = Prefill compute + exposed RDMA KV transfer (+ mild M/D/1 queueing near saturation)
        q_mult = 1.0 + (0.5 * prefill_util / max(0.08, 1.0 - min(0.92, prefill_util))) * 0.25
        ttft_ms = req_prefill_ms * q_mult + kv_info["kv_exposed_ms"]

        return {
            "mode": "pd_disaggregated",
            "kv_transfer_mode": self.kv_transfer_mode,
            "kv_network": kv_network,
            "num_prefill_instances": self.num_p_inst,
            "num_decode_instances": self.num_d_inst,
            "total_prefill_gpus": self.total_p_gpus,
            "total_decode_gpus": self.total_d_gpus,
            "total_gpus": self.total_gpus,
            "decode_concurrency_per_inst": eff_dec_conc_inst,
            "total_decode_concurrency": eff_dec_conc_inst * self.num_d_inst,
            "interactivity": round(interactivity, 2),
            "tpot_ms": round(tpot_ms, 3),
            "ttft_ms": round(ttft_ms, 2),
            "prefill_step_ms": round(pf_step_ms, 2),
            "decode_step_ms": round(dec_step_ms, 2),
            "kv_bytes_per_req_mb": kv_info["kv_bytes_per_req_mb"],
            "kv_full_transfer_ms": round(kv_info["kv_full_transfer_ms"], 3),
            "kv_exposed_ms": round(kv_info["kv_exposed_ms"], 3),
            "cluster_kv_bw_gbs": kv_info["cluster_kv_bw_gbs"],
            "goodput_req_s": round(lambda_cluster, 3),
            "cluster_out_tok_s": round(cluster_out_tok_s, 1),
            "out_tok_s_gpu": round(out_tok_s_gpu, 2),
            "tot_tok_s_gpu": round(tot_tok_s_gpu, 2),
            "prefill_util": round(prefill_util, 4),
            "kv_rdma_util": round(kv_rdma_util, 4),
            "decode_util": round(decode_util, 4),
            "bottleneck_stage": bottleneck,
            "decode_moe_straggler_skew": round(float(dec_res.get("moe_straggler_skew", 1.0)), 4),
            "decode_comm_share_pct": round(100.0 * float(dec_res.get("comm_ms", 0.0)) / max(1e-6, float(dec_res.get("gpu_ms", 1.0))), 2),
        }


def recommend_pd_split(
    cache,
    model: Dict[str, Any],
    gpu: Dict[str, Any],
    profile: Dict[str, Any],
    total_nodes: int = 8,
    decode_concurrency_per_inst: int = 64,
    isl: int = 8192,
    osl: int = 1024,
    prefill_parallel: str = "ep8",
    decode_parallel: str = "ep8",
    mtp_k: int = 1,
    mtp_alpha: float = 0.80,
) -> Dict[str, Any]:
    """
    Search all integer `(P, D)` splits with `P + D = total_nodes` (assuming 1 node per P/D instance
    or scaled by instance size) and return the split maximizing aggregate `tot_tok_s_gpu`.
    """
    best: Optional[Dict[str, Any]] = None
    candidates: List[Dict[str, Any]] = []
    for p_nodes in range(1, max(2, total_nodes)):
        d_nodes = total_nodes - p_nodes
        if d_nodes < 1:
            continue
        sim = DisaggregatedPDServingModel(
            cache, model, gpu, profile,
            num_prefill_instances=p_nodes,
            num_decode_instances=d_nodes,
            prefill_parallel=prefill_parallel,
            decode_parallel=decode_parallel,
            mtp_k=mtp_k,
            mtp_alpha=mtp_alpha,
        )
        r = sim.run(decode_concurrency_per_inst=decode_concurrency_per_inst, isl=isl, osl=osl,
                    include_network_detail=False)
        candidates.append(r)
        if best is None or r["tot_tok_s_gpu"] > best["tot_tok_s_gpu"]:
            best = r
    return {"best": best, "all_splits": candidates}
