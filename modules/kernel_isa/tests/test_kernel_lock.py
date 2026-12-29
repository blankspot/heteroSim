"""Unit tests for Extraction-Time Kernel Lock (`contracts/kernel_lock.py` & `modules/kernel_isa/src/kernel_lock.py`)."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from contracts.kernel_lock import (
    KERNEL_LOCK_SCHEMA,
    KernelLockEntry,
    KernelLockError,
    KernelLockTable,
    LockedKernelStep,
    bucket_m_for_lock,
)
from modules.framework_graph import build_framework_bundle
from modules.kernel_isa.src.kernel_lock import build_kernel_lock_table, verify_kernel_lock
from modules.kernel_isa.src.lockstep_layer import build_default_layer_kernels

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _find_v3_catalog_dir() -> str:
    root = os.path.join(REPO_ROOT, "runs", "image_catalogs")
    if not os.path.isdir(root):
        return ""
    for name in sorted(os.listdir(root)):
        cand = os.path.join(root, name)
        if (
            os.path.isfile(os.path.join(cand, "dispatch_tables.json"))
            and os.path.isfile(os.path.join(cand, "golden_dispatch.json"))
            and os.path.isfile(os.path.join(cand, "kernel_store.json"))
            and os.path.isfile(os.path.join(cand, "dryrun", "sglang_srt_src.tar.gz"))
        ):
            return cand
    return ""


class TestKernelLockContract(unittest.TestCase):
    def test_bucket_m_for_lock_monotonic(self) -> None:
        self.assertEqual(bucket_m_for_lock(1), 1)
        self.assertEqual(bucket_m_for_lock(3), 4)
        self.assertEqual(bucket_m_for_lock(16), 16)
        self.assertEqual(bucket_m_for_lock(17), 32)
        self.assertEqual(bucket_m_for_lock(99999), 8192)

    def test_fail_fast_and_allow_unlocked_critical_disclosure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Create empty catalog with 0 binaries -> every op is unresolved
            with open(os.path.join(td, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump({"catalog_id": "empty_test_cat", "gfx_arch": "gfx942"}, f)
            with open(os.path.join(td, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump({"entries": []}, f)
            eg = {
                "dense_layer_ops": [
                    {"name": "fused_qkv_a_proj_with_mqa", "op_type": "gemm", "co_role": "gemm_fp8", "params": {"N": 2112, "K": 7168, "precision": "fp8"}},
                ],
            }
            with self.assertRaises(KernelLockError):
                build_kernel_lock_table(eg, catalog_dir=td, gfx_arch="gfx942", allow_unlocked=False)

            tbl = build_kernel_lock_table(eg, catalog_dir=td, gfx_arch="gfx942", allow_unlocked=True)
            self.assertFalse(tbl.summary()["locked_ok"])
            self.assertIn("decode:fused_qkv_a_proj_with_mqa", tbl.summary()["unresolved_ops"])
            disc_entries = (tbl.disclosures or {}).get("entries") or []
            self.assertTrue(
                any(d.get("code") == "l2.kernel_lock_allow_unlocked_active" and d.get("severity") == "critical" for d in disc_entries),
                f"Expected critical allow_unlocked disclosure, got {disc_entries}",
            )

    def test_save_load_roundtrip(self) -> None:
        step = LockedKernelStep(
            order=0, stage="main", co_file="foo.co", co_path="/tmp/foo.co",
            symbol="foo_kernel", sha256="abc", catalog_id="cat1", tile=[16, 32, 128], num_warps=2, num_stages=2,
        )
        tbl = KernelLockTable(
            catalog_id="cat1",
            gfx_arch="gfx942",
            model="deepseek-r1-671b",
            parallel="ep8",
            entries=[
                KernelLockEntry(
                    op_name="q_b_proj", phase="decode", m_bucket=16, op_type="gemm",
                    kernels=[step], resolution="exact",
                )
            ],
        )
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "01b_kernel_lock.json")
            tbl.save(p)
            loaded = KernelLockTable.load(p)
            self.assertEqual(loaded.schema, KERNEL_LOCK_SCHEMA)
            hit = loaded.require("q_b_proj", phase="decode", m_tokens=12)
            self.assertEqual(hit.primary_kernel.co_file, "foo.co")
            self.assertEqual(hit.primary_kernel.tile, [16, 32, 128])


class TestKernelLockRealCatalog(unittest.TestCase):
    def setUp(self) -> None:
        self.cat_dir = _find_v3_catalog_dir()
        if not self.cat_dir:
            self.skipTest("No v3 unpacked catalog with dispatch_tables.json + golden_dispatch.json found.")

    def test_four_phase_strict_lock_and_golden_match(self) -> None:
        b = build_framework_bundle(
            mode="cycle",
            profile="inferencex_dsr1_mi300x_sglang_v0519",
            model="deepseek-r1-671b",
            gpu="mi300x",
            parallel="ep8",
            sglang_src=os.path.join(self.cat_dir, "dryrun", "sglang_srt_src.tar.gz"),
        )
        tbl = build_kernel_lock_table(
            b.execution_graph,
            catalog_dir=self.cat_dir,
            gfx_arch="gfx942",
            model="deepseek-r1-671b",
            parallel="ep8",
            model_spec=b.model_spec,
            profile=b.framework_profile,
            allow_unlocked=False,
        )
        summ = tbl.summary()
        self.assertTrue(summ["locked_ok"], f"Unresolved ops: {summ['unresolved_ops']}")
        self.assertEqual(summ["unresolved_ops"], [])
        self.assertEqual(summ["coverage_pct"], 100.0)
        gv = tbl.golden_verification
        self.assertTrue(gv.get("present"))
        self.assertGreater(gv.get("checked", 0), 40)
        self.assertEqual(gv.get("failed", -1), 0, f"Golden mismatches: {gv.get('mismatches')}")

        # Decode MLA -> 3-kernel ordered sequence [metadata, main, reduce]
        mla_dec = tbl.require("mla_core_attention", phase="decode", m_tokens=16)
        self.assertEqual([k.stage for k in mla_dec.kernels], ["metadata", "main", "reduce"])
        self.assertIn("mla_metadata", mla_dec.kernels[0].co_file)
        self.assertIn("mla_reduce", mla_dec.kernels[2].co_file)

        # Prefill MLA -> fwd_hd192x128_bf16_rtz.co
        mla_pf = tbl.require("mla_core_attention", phase="prefill", m_tokens=512)
        self.assertEqual(mla_pf.primary_kernel.co_file, "fwd_hd192x128_bf16_rtz.co")

        # FMoE: M=16 -> 2-stage CK2Stages; M=256 -> 1-stage fused MoE + fused_into_1stage
        fmoe1_m16 = tbl.require("aiter_fmoe_fp8_stage1", phase="decode", m_tokens=16)
        fmoe2_m16 = tbl.require("aiter_fmoe_fp8_stage2", phase="decode", m_tokens=16)
        self.assertFalse(fmoe1_m16.dispatch.get("run_1stage"))
        self.assertEqual(fmoe1_m16.primary_kernel.stage, "stage1")
        self.assertEqual(fmoe2_m16.primary_kernel.stage, "stage2")
        self.assertIn("ck2stages", fmoe2_m16.primary_kernel.co_file.lower())

        fmoe1_m256 = tbl.require("aiter_fmoe_fp8_stage1", phase="prefill", m_tokens=256)
        fmoe2_m256 = tbl.require("aiter_fmoe_fp8_stage2", phase="prefill", m_tokens=256)
        self.assertTrue(fmoe1_m256.dispatch.get("run_1stage"))
        self.assertEqual(fmoe1_m256.primary_kernel.stage, "1stage")
        self.assertTrue(fmoe2_m256.dispatch.get("fused_into_1stage"))

        # MORI dispatch vs combine separation
        disp = tbl.require("mori_ep_dispatch_a2a", phase="decode")
        comb = tbl.require("mori_ep_combine_a2a", phase="decode")
        self.assertIn("dispatch", disp.primary_kernel.co_file.lower())
        self.assertIn("combine", comb.primary_kernel.co_file.lower())
        self.assertEqual(comb.primary_kernel.symbol, "EpCombineIntraNodeKernel_bf16_p2p")

        # ATen & SwiGLU sanity (never _fft_conjugat or vLLM _C_)
        t_to = tbl.require("torch_to", phase="decode")
        self.assertNotIn("fft", t_to.primary_kernel.co_file.lower())
        self.assertNotIn("catarray", t_to.primary_kernel.symbol.lower())
        swiglu = tbl.require("dense_act_swiglu", phase="decode")
        self.assertIn("module_activation", swiglu.primary_kernel.co_file.lower())

        # MTP composite proxy & Tail
        proxy = tbl.require("mtp_decoder_layer_proxy", phase="mtp")
        self.assertEqual(proxy.resolution, "composite")
        self.assertTrue(proxy.is_composite_layer)
        lm_head = tbl.require("lm_head_proj", phase="tail", m_tokens=16)
        self.assertEqual(lm_head.resolution, "exact")

        # Lockstep consumer uses KernelLockTable directly (expands 3-kernel MLA and skips fused_into_1stage at M=256)
        from modules.kernel_isa.src.execution_binding import (
            build_comm_plan_from_execution_graph,
            build_layer_op_plan_from_execution_graph,
        )
        comm_plan = build_comm_plan_from_execution_graph(b.execution_graph)
        op_plan = build_layer_op_plan_from_execution_graph(b.execution_graph)
        dec_specs = build_default_layer_kernels(
            num_gpus=8, gpu_arch="mi300x", batch_tokens=16, phase="decode",
            layer_plan=[{"index": 3, "kind": "moe"}],
            comm_plan=comm_plan,
            comm_hints={"layer_op_plan": op_plan, "kernel_lock": tbl},
        )
        dec_names = [s["name"] for s in dec_specs]
        self.assertIn("mla_core_attention__metadata", dec_names)
        self.assertIn("mla_core_attention", dec_names)
        self.assertIn("mla_core_attention__reduce", dec_names)
        self.assertIn("aiter_fmoe_fp8_stage1", dec_names)
        self.assertIn("aiter_fmoe_fp8_stage2", dec_names)

        pf_specs = build_default_layer_kernels(
            num_gpus=8, gpu_arch="mi300x", batch_tokens=256, phase="prefill",
            layer_plan=[{"index": 3, "kind": "moe"}],
            comm_plan=comm_plan,
            comm_hints={"layer_op_plan": op_plan, "kernel_lock": tbl},
        )
        pf_names = [s["name"] for s in pf_specs]
        self.assertIn("aiter_fmoe_fp8_stage1", pf_names)
        self.assertNotIn("aiter_fmoe_fp8_stage2", pf_names)  # fused into 1-stage at M=256!

        # verify_kernel_lock summary
        v = verify_kernel_lock(tbl)
        self.assertTrue(v["locked_ok"])
        self.assertEqual(v["real_binary_coverage_pct"], 100.0)


if __name__ == "__main__":
    unittest.main()
