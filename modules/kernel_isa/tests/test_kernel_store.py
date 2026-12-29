"""Unit tests for modules.kernel_isa.src.kernel_store."""
from __future__ import annotations

import json
import os
import tempfile
import unittest

from modules.kernel_isa.src.kernel_store import (
    CATALOG_SCHEMA,
    STORE_SCHEMA,
    KernelStore,
    infer_kernel_metadata,
)


class TestKernelStore(unittest.TestCase):
    def test_infer_kernel_metadata_parses_arch_role_precision_tile(self) -> None:
        m = infer_kernel_metadata("a8w8_blockscale_bpreshuffle_fp8_128x128_splitK_gfx942.co")
        self.assertEqual(m["arch"], "gfx942")
        self.assertEqual(m["precision"], "fp8")
        self.assertEqual(m["role"], "gemm_fp8_skinny")
        self.assertEqual(m["tile_m"], 128)
        self.assertEqual(m["tile_n"], 128)
        self.assertTrue(m["split_k"])

        mla = infer_kernel_metadata("mla_a8w8_qh16_qseqlen4_gqaratio16_ps_gfx942.co")
        self.assertEqual(mla["role"], "mla_decode_mtp")
        self.assertEqual(mla["q_seqlen"], 4)
        self.assertEqual(mla["gqa_ratio"], 16)

        glue = infer_kernel_metadata("sgl_fused_rmsnorm_fp8_gfx942.co")
        self.assertEqual(glue["role"], "glue_rmsnorm")

    def test_load_builtin_co_assets(self) -> None:
        store = KernelStore.load(include_builtin=True)
        self.assertGreaterEqual(len(store.entries), 40)
        self.assertTrue(all(e.has_binary for e in store.entries))

        gemm = store.select_kernel(arch="gfx942", role="gemm_fp8", precision="fp8", M=16, N=7168, K=7168)
        self.assertIn(gemm.match_tier, ("exact_co", "approx_tile_co"))
        self.assertIsNotNone(gemm.entry)
        self.assertTrue(gemm.entry.has_binary)

        missing = store.select_kernel(arch="gfx942", role="glue_sampler", precision="bf16", M=16)
        self.assertEqual(missing.match_tier, "missing_co")

    def test_uploaded_catalog_takes_precedence_and_handles_index_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "co"), exist_ok=True)
            dummy_co = os.path.join(tmp, "co", "custom_rmsnorm_fp8_gfx942.co")
            with open(dummy_co, "wb") as f:
                f.write(b"\x7fELF" + b"\x00" * 64)

            with open(os.path.join(tmp, "image_catalog.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "schema": CATALOG_SCHEMA,
                        "catalog_id": "sglang_v0519_test",
                        "image_ref": "lmsysorg/sglang-rocm:v0.5.19-rocm700-mi30x-20260915",
                        "gfx_arch": "gfx942",
                    },
                    f,
                )

            with open(os.path.join(tmp, "kernel_store.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "schema": STORE_SCHEMA,
                        "entries": [
                            {
                                "id": "cat:rmsnorm",
                                "filename": "custom_rmsnorm_fp8_gfx942.co",
                                "rel_path": "co/custom_rmsnorm_fp8_gfx942.co",
                                "arch": "gfx942",
                                "role": "glue_rmsnorm",
                                "precision": "fp8",
                                "source": "triton_aot",
                            },
                            {
                                "id": "cat:sampler_idx",
                                "filename": "sgl_sampler_gfx942.co",
                                "rel_path": "",
                                "arch": "gfx942",
                                "role": "glue_sampler",
                                "precision": "bf16",
                                "source": "sgl_kernel_so",
                            },
                        ],
                    },
                    f,
                )

            store = KernelStore.load(catalog_dir=tmp, include_builtin=True)
            norm_res = store.select_kernel(arch="gfx942", role="glue_rmsnorm", precision="fp8", M=16)
            self.assertEqual(norm_res.match_tier, "exact_co")
            self.assertEqual(norm_res.entry.catalog_id, "sglang_v0519_test")
            self.assertTrue(norm_res.entry.has_binary)

            samp_res = store.select_kernel(arch="gfx942", role="glue_sampler", precision="bf16", M=16)
            self.assertEqual(samp_res.match_tier, "index_only")
            self.assertFalse(samp_res.entry.has_binary)

            audit = store.audit_execution_graph(
                {
                    "moe_layer_ops": [
                        {"name": "qkv_proj", "op_type": "gemm", "params": {"N": 2112, "K": 7168}},
                        {"name": "input_rmsnorm", "op_type": "glue", "params": {"H": 7168}},
                        {"name": "moe_stage1", "op_type": "fmoe", "params": {"moe_inter_local": 2048, "H": 7168}},
                        {"name": "moe_align", "op_type": "glue", "params": {"H": 7168}},
                    ],
                    "tail_ops": [
                        {"name": "greedy_sampler", "op_type": "glue", "params": {}},
                    ],
                },
                arch="gfx942",
                M_sample=16,
                default_precision="fp8",
            )
            self.assertEqual(audit["catalog_id"], "sglang_v0519_test")
            self.assertEqual(audit["unique_dag_ops"], 5)
            self.assertGreaterEqual(audit["counts"]["exact_co"], 2)
            self.assertEqual(audit["counts"]["index_only"], 1)
            self.assertGreaterEqual(len(audit["missing_requests"]), 1)
            missing_names = {r["op_name"] for r in audit["missing_requests"]}
            self.assertIn("greedy_sampler", missing_names)
            self.assertIn("moe_align", missing_names)


class TestSafeCatalogUnpackAndIngest(unittest.TestCase):
    def test_rootfs_ingest_and_safe_unpack_and_tier2_merge(self) -> None:
        import subprocess
        from tools.safe_catalog_unpack import install_or_merge_catalog

        with tempfile.TemporaryDirectory() as tmp:
            rootfs = os.path.join(tmp, "fake_rootfs")
            os.makedirs(rootfs, exist_ok=True)
            with open(os.path.join(rootfs, "gfx942_fp8gemm_128x128_BpreShuffle.co"), "wb") as f:
                f.write(b"\x7fELF" + b"\x01" * 128)
            tar_out = os.path.join(tmp, "sglang_test.tar.gz")
            proc = subprocess.run(
                [
                    "python3",
                    "tools/hsim_image_ingest.py",
                    "image-ingest",
                    "--rootfs",
                    rootfs,
                    "--arch",
                    "gfx942",
                    "--pack-mode",
                    "curated",
                    "--catalog-id",
                    "sglang_test_v0519",
                    "--out",
                    tar_out,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.isfile(tar_out))

            catalogs_root = os.path.join(tmp, "catalogs")
            installed = install_or_merge_catalog(tar_out, "sglang_test.tar.gz", catalogs_root)
            self.assertEqual(installed["catalog_id"], "sglang_test_v0519")
            self.assertEqual(installed["stats"]["packed_co_binaries"], 1)
            self.assertIn("comm_inventory", installed)
            self.assertEqual(installed["comm_inventory"]["schema"], "hsim.comm_inventory.v1")
            self.assertIn("dwarf_enabled_co", installed["stats"])

            # Verify 'Property' never false-matches 'rope'
            prop_meta = infer_kernel_metadata("module_custom.so", "PyProperty_Type")
            self.assertNotEqual(prop_meta["role"], "glue_rope_kv")

            # Tier-2 JSON merge adding a real kernel + a pybind11 noise symbol (must be dropped)
            tier2_json = os.path.join(tmp, "tier2.json")
            with open(tier2_json, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "image_catalog": {"pack_kind": "model_bind", "gfx_arch": "gfx942"},
                        "kernel_store": {
                            "entries": [
                                {
                                    "filename": "sgl_rmsnorm_fp8_gfx942.co",
                                    "arch": "gfx942",
                                    "role": "glue_rmsnorm",
                                    "precision": "fp8",
                                    "source": "triton_aot",
                                },
                                {
                                    "filename": "module_custom_all_reduce.so::PyProperty_Type",
                                    "arch": "gfx942",
                                    "role": "comm_allreduce",
                                    "source": "aiter_so",
                                    "symbol": "PyProperty_Type",
                                },
                            ]
                        },
                    },
                    f,
                )
            merged = install_or_merge_catalog(
                tier2_json, "tier2.json", catalogs_root, merge_catalog_id="sglang_test_v0519"
            )
            self.assertEqual(merged["stats"]["total_indexed_kernels"], 2)
            self.assertEqual(merged["last_merge"]["added_entries"], 1)
            self.assertIn("comm_inventory", merged)

    def test_rejects_tar_slip_symlink_and_disallowed_ext(self) -> None:
        import io
        import tarfile
        import zipfile
        from tools.safe_catalog_unpack import UnsafeArchiveError, safe_extract_archive

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Tar-slip ../ traversal
            bad_tar = os.path.join(tmp, "evil_traversal.tar.gz")
            with tarfile.open(bad_tar, "w:gz") as tf:
                info = tarfile.TarInfo("../escape.json")
                data = b"{}"
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
            with self.assertRaises(UnsafeArchiveError):
                safe_extract_archive(bad_tar, os.path.join(tmp, "out1"))

            # 2. Symlink in tar
            sym_tar = os.path.join(tmp, "evil_sym.tar.gz")
            with tarfile.open(sym_tar, "w:gz") as tf:
                info = tarfile.TarInfo("image_catalog.json")
                info.type = tarfile.SYMTYPE
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            with self.assertRaises(UnsafeArchiveError):
                safe_extract_archive(sym_tar, os.path.join(tmp, "out2"))

            # 3. Disallowed .sh / .py extension in zip
            bad_zip = os.path.join(tmp, "evil_ext.zip")
            with zipfile.ZipFile(bad_zip, "w") as zf:
                zf.writestr("exploit.py", "print('pwn')")
            with self.assertRaises(UnsafeArchiveError):
                safe_extract_archive(bad_zip, os.path.join(tmp, "out3"))

    def test_embedded_dryrun_ingest_unpack_and_l3_autoconume(self) -> None:
        import subprocess
        import tarfile
        from unittest import mock
        from modules.framework_graph.src.pipeline import build_framework_bundle
        from tools.safe_catalog_unpack import install_or_merge_catalog

        with tempfile.TemporaryDirectory() as tmp:
            rootfs = os.path.join(tmp, "fake_sglang_rootfs")
            srt_models = os.path.join(rootfs, "sglang", "srt", "models")
            os.makedirs(srt_models, exist_ok=True)
            with open(os.path.join(srt_models, "deepseek_v2.py"), "w", encoding="utf-8") as f:
                f.write("class DeepseekV3ForCausalLM:\n    def forward(self):\n        pass\n")
            with open(os.path.join(rootfs, "gfx942_fp8gemm_128x128_BpreShuffle.co"), "wb") as f:
                f.write(b"\x7fELF" + b"\x01" * 128)

            tar_out = os.path.join(tmp, "sglang_embedded.tar.gz")
            proc = subprocess.run(
                [
                    "python3",
                    "tools/hsim_image_ingest.py",
                    "image-ingest",
                    "--rootfs",
                    rootfs,
                    "--arch",
                    "gfx942",
                    "--launch-cmd",
                    "--tp-size 8 --dp-size 8 --ep-size 8 --enable-dp-attention --moe-a2a-backend mori",
                    "--catalog-id",
                    "sglang_dr_test",
                    "--out",
                    tar_out,
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            with tarfile.open(tar_out, "r:gz") as tf:
                names = set(tf.getnames())
            for req in (
                "dryrun/dryrun_pack.json",
                "dryrun/framework_profile.json",
                "dryrun/deepseek_exec_info.json",
                "dryrun/runtime_probe.json",
            ):
                self.assertIn(req, names, f"Missing embedded file {req}")

            catalogs_root = os.path.join(tmp, "catalogs")
            installed = install_or_merge_catalog(tar_out, "sglang_embedded.tar.gz", catalogs_root)
            self.assertTrue((installed.get("dryrun_pack") or {}).get("embedded"))
            self.assertIn("hip_graph_mode", (installed.get("dryrun_pack") or {}).get("sim_overrides_keys") or [])

            cat_dir = os.path.join(catalogs_root, "sglang_dr_test")
            for req in (
                "dryrun_pack.json",
                "framework_profile.json",
                "deepseek_exec_info.json",
                "runtime_probe.json",
            ):
                self.assertTrue(os.path.isfile(os.path.join(cat_dir, "dryrun", req)))

            # Tier-2 merge preserves embedded dryrun/
            tier2_json = os.path.join(tmp, "tier2.json")
            with open(tier2_json, "w", encoding="utf-8") as f:
                json.dump({"image_catalog": {"pack_kind": "model_bind", "gfx_arch": "gfx942"}, "kernel_store": {"entries": []}}, f)
            merged = install_or_merge_catalog(tier2_json, "tier2.json", catalogs_root, merge_catalog_id="sglang_dr_test")
            self.assertTrue((merged.get("dryrun_pack") or {}).get("embedded"))

            # Standalone dryrun_pack.tar.gz upload (zero .co files)
            standalone_tar = os.path.join(tmp, "standalone_dryrun.tar.gz")
            with tarfile.open(standalone_tar, "w:gz") as tf:
                for fn in ("dryrun_pack.json", "framework_profile.json", "deepseek_exec_info.json"):
                    tf.add(os.path.join(cat_dir, "dryrun", fn), arcname=fn)
            standalone = install_or_merge_catalog(standalone_tar, "standalone_dryrun.tar.gz", catalogs_root)
            self.assertTrue((standalone.get("dryrun_pack") or {}).get("embedded"))

            # L3 auto-consumes embedded dryrun/ for matching framework (sglang), ignores for mismatched (vllm)
            with mock.patch.dict(os.environ, {"HSIM_IMAGE_CATALOG_DIR": cat_dir}):
                b_sgl = build_framework_bundle(
                    mode="cycle", profile="sglang", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8"
                )
                self.assertEqual(b_sgl.provenance.get("dryrun_pack_source"), "image_catalog_embedded")
                self.assertEqual(b_sgl.framework_profile.get("moe_a2a_backend"), "mori")
                self.assertEqual(b_sgl.framework_profile.get("hip_graph_mode"), "full_decode_only")

                # Explicit launch_cmd always wins over embedded dry-run
                b_ov = build_framework_bundle(
                    mode="cycle", profile="sglang", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8",
                    launch_cmd="--moe-a2a-backend deepep_normal",
                )
                self.assertEqual(b_ov.framework_profile.get("moe_a2a_backend"), "deepep_normal")

                # Mismatched framework must NOT apply sglang overrides
                b_vllm = build_framework_bundle(
                    mode="cycle", profile="vllm", model="deepseek-r1-671b", gpu="mi300x", parallel="ep8"
                )
                self.assertNotEqual(b_vllm.provenance.get("dryrun_pack_source"), "image_catalog_embedded")

    def test_metadata_classification_and_composite_audit_regressions(self) -> None:
        from modules.kernel_isa.src.kernel_store import infer_kernel_metadata

        # C++ mangled `Li4E` must NOT misclassify FP8 CK2Stages kernels as int4
        m_ck = infer_kernel_metadata(
            "module_moe_ck2stages_f8_f8_preshuffle_on_b16_silu_per_1x128_mulWeightStage2_splitk_gfx942_fb.co",
            "_ZN2ck15kernel_moe_gemmINS_25GridwiseMoeGemmILi4ELi16EEEEE",
            "gfx942",
        )
        self.assertEqual(m_ck["precision"], "fp8")
        self.assertEqual(m_ck["role"], "fmoe_fp8_s2")

        # f8_fp4x2 Stage2 must stay in fp4 bucket, NOT masquerade as fmoe_fp8_s2
        m_fp4 = infer_kernel_metadata(
            "module_moe_ck2stages_f8_fp4x2_preshuffle_off_b16_silu_per_1x32_mulWeightStage2_tu0_gfx942_fb.co",
            "",
            "gfx942",
        )
        self.assertEqual(m_fp4["precision"], "fp4")
        self.assertEqual(m_fp4["role"], "fmoe_fp4_s2")

        # Collective, activation, and ATen glue_stream roles
        self.assertEqual(infer_kernel_metadata("librccl_gfx942_fb.co", "_Z10allgather6ILb0EEvPv", "gfx942")["role"], "allgather")
        self.assertEqual(infer_kernel_metadata("module_fused_ar_gfx942_fb.co", "_ZN5aiter33reduce_scatter_cross_device_storeIDF16bLi8EEEv", "gfx942")["role"], "reduce_scatter")
        self.assertEqual(infer_kernel_metadata("module_activation_gfx942_fb.co", "_ZN5aiter25swiglu_act_and_mul_kernelIfDF16bLi16EEEv", "gfx942")["role"], "glue_activation")
        self.assertEqual(infer_kernel_metadata("libtorch_hip_gfx942_fb.co", "_ZN2at6native12_GLOBAL__N_135CatArrayBatchedCopy_alignedK_contig", "gfx942")["role"], "glue_stream")

        # Composite layer proxy is accounted for as covered (not missing standalone .co)
        ks = KernelStore()
        audit = ks.audit_execution_graph(
            {
                "mtp_draft_ops": [
                    {"name": "mtp_decoder_layer_proxy", "op_type": "composite", "is_composite_layer": True, "reuses_layer_kind": "moe"}
                ]
            },
            arch="gfx942",
            default_precision="fp8",
        )
        self.assertEqual(audit["counts"]["missing_co"], 0)
        self.assertEqual(audit["counts"]["exact_co"], 1)
        self.assertEqual(audit["matches"][0]["source"], "composite_layer_reuse")

        # Auxiliary KV-cache / metadata / reduce / Philox / backward kernels must NEVER be misclassified as MLA/FMHA
        self.assertEqual(
            infer_kernel_metadata("module_cache_gfx942_fb.co", "_ZN5aiter31concat_and_cache_mla_opt_kernel", "gfx942")["role"],
            "glue_rope_kv",
        )
        self.assertEqual(
            infer_kernel_metadata("module_mla_metadata_gfx942_fb.co", "_Z24kn_get_mla_metadata_v1_0", "gfx942")["role"],
            "other",
        )
        self.assertEqual(
            infer_kernel_metadata("module_mla_reduce_gfx942_fb.co", "_Z16kn_mla_reduce_v1", "gfx942")["role"],
            "other",
        )
        self.assertEqual(
            infer_kernel_metadata("module_fmha_v3_fwd_gfx942_fb.co", "_ZN5aiter20ParsePhiloxCudaState", "gfx942")["role"],
            "other",
        )
        self.assertEqual(
            infer_kernel_metadata("gfx942_fmha_v3_bwd_bwd_hd192_128_bf16_rtna_pssk_group.co", "", "gfx942")["role"],
            "other",
        )
        self.assertEqual(
            infer_kernel_metadata("fwd_hd128_fp8.co", "_ZN5aiter18fmha_fwd_hd128_fp8E", "gfx942")["role"],
            "fmha_prefill",
        )


if __name__ == "__main__":
    unittest.main()
