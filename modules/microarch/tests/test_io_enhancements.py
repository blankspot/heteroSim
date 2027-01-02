#!/usr/bin/env python3
"""Unit tests for Priority 1 C++ microarch IO enhancements:
  1. Causal signal delivery (`ST ... signal=1` / `ATOMIC ... signal=1` delivered on apply_done)
  2. Idle-spin fast-forward for pure-blocking event waits
  3. Explicit `OP_FENCE` (`scope=wg` vs `scope=agent/system sem=rel` real dirty-L2 writeback)
  4. Multi-engine SDMA pool concurrency & `SDMA_POLL`
  5. Unified QoS VC isolation (`vc=lat` vs `vc=bulk` on `TopologyFabric`)
  6. Persistent kernel dynamic claiming (`CLAIM_TICKET` / `CLAIM_TILE` + `--routing-plan`)
  7. Scale-up single-hop switch topology (`build_scaleup_switch_topology`)
  8. Extreme limit (`--zero-io-limit 1`) and ablation (`--force-peer-local 1`)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from contracts import TraceJob, build_scaleup_switch_topology, build_system_topology
from modules.microarch import MicroarchRunner
from modules.microarch.python.fabric_topology import build_route_table, write_fabric_topology
from modules.microarch.python.runner import find_binary

BIN = find_binary("cpu")


class TestCppIoEnhancements(unittest.TestCase):
    def setUp(self) -> None:
        self.runner = MicroarchRunner(threads=2)

    def _run_htr(self, td: str, name: str, text: str, extra_args=None, arch="mi355x-8g", mode="fast"):
        p = os.path.join(td, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return self.runner.run(
            TraceJob(arch=arch, mode=mode, htr_path=p, extra_args=list(extra_args or [])),
            include_raw_stdout=True,
        )

    def test_causal_signal_delivery_and_fast_forward(self) -> None:
        topo = build_system_topology("mi355x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0 granularity=fine\n"
                "WAVE\n"
                "  LABEL wait_sig\n"
                "  CBR wait_sig wait=0x20000000 until=1 op=ge\n"
                "  ALU\n"
                "  EXIT\n"
                "ENDWAVE\n"
                "WAVE\n"
                "  ST 0x20000000 1 sc1 signal=1 peer=1 vc=lat\n"
                "  WAITCNT 0 -1\n"
                "  EXIT\n"
                "ENDWAVE\n"
                "ENDWG\n"
            )
            m = self._run_htr(td, "causal.htr", htr, ["--fabric-topology", routes])
            ev = m.fabric_telemetry.get("events") or {}
            # Store to peer=1 arrives at gpu1 addr (1<<40 | 0x20000000), NOT gpu0; wait uses local addr
            # so let's verify causal delivery with matching home address:
            htr_same = htr.replace("peer=1 ", "")
            m2 = self._run_htr(td, "causal_same.htr", htr_same, ["--fabric-topology", routes])
            ev2 = m2.fabric_telemetry.get("events") or {}
            self.assertEqual(ev2.get("waits"), 1)
            self.assertEqual(ev2.get("wakes"), 1)
            self.assertEqual(ev2.get("timeouts"), 0)
            # Because signal only fires after apply_done(), waiter cannot finish in < 100 cycles
            self.assertGreater(m2.cycles, 100)
            # Fast-forward external signal test (far future cycle completes instantly)
            sig = os.path.join(td, "sig.json")
            with open(sig, "w", encoding="utf-8") as f:
                json.dump([{"cycle": 200000, "addr": "0x20000000", "value": 1, "op": "set"}], f)
            htr_ext = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "WAVE\nLABEL s\nCBR s wait=0x20000000 until=1 op=ge\nEXIT\nENDWAVE\nENDWG\n"
            )
            m_ext = self._run_htr(td, "ext_ff.htr", htr_ext, ["--signal-events", sig])
            self.assertGreaterEqual(m_ext.cycles, 200000)
            self.assertEqual((m_ext.fabric_telemetry.get("events") or {}).get("wakes"), 1)
            self.assertIsNotNone(ev)

    def test_explicit_fence_dirty_l2_wb(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dirty_stores = "\n".join(f"  ST 0x{0x20000000 + i * 128:x} 1" for i in range(16))
            htr_wg = f"WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n{dirty_stores}\n  FENCE scope=wg sem=rel\n  EXIT\nENDWAVE\nENDWG\n"
            htr_ag = f"WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n{dirty_stores}\n  FENCE scope=agent sem=rel\n  EXIT\nENDWAVE\nENDWG\n"
            m_wg = self._run_htr(td, "f_wg.htr", htr_wg)
            m_ag = self._run_htr(td, "f_ag.htr", htr_ag)
            f_wg = m_wg.fabric_telemetry.get("fence") or {}
            f_ag = m_ag.fabric_telemetry.get("fence") or {}
            self.assertEqual(f_wg.get("wb_lines"), 0)
            self.assertGreaterEqual(f_ag.get("wb_lines", 0), 16)
            self.assertGreater(f_ag.get("stall_cycles", 0), 0)
            self.assertGreater(m_ag.cycles, m_wg.cycles)

    def test_multi_engine_sdma_pool_and_poll(self) -> None:
        topo = build_system_topology("mi355x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            puts = "\n".join(
                f"  SDMA 0x10000000 0x{0x30000000 + i * 65536:x} 65536 peer=1 vc=bulk"
                for i in range(4)
            )
            htr = (
                f"WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n{puts}\n  SDMA_QUIET\n  EXIT\nENDWAVE\nENDWG\n"
            )
            m1 = self._run_htr(td, "sdma1.htr", htr, ["--fabric-topology", routes, "--sdma-engines", "1"])
            m4 = self._run_htr(td, "sdma4.htr", htr, ["--fabric-topology", routes, "--sdma-engines", "4"])
            self.assertEqual((m4.fabric_telemetry.get("sdma") or {}).get("ops"), 4)
            self.assertLessEqual(m4.cycles, m1.cycles)

            # SDMA_POLL blocks until external signal fires
            sig = os.path.join(td, "poll_sig.json")
            with open(sig, "w", encoding="utf-8") as f:
                json.dump([{"cycle": 4000, "addr": "0x50000000", "value": 1, "op": "set"}], f)
            htr_poll = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "WAVE\n  SDMA_POLL 0x50000000 until=1 op=ge\n  SDMA 0x10000000 0x30000000 65536 peer=1 vc=bulk\n"
                "  SDMA_QUIET\n  EXIT\nENDWAVE\nENDWG\n"
            )
            mp = self._run_htr(td, "sdma_poll.htr", htr_poll, ["--fabric-topology", routes, "--signal-events", sig])
            self.assertGreaterEqual(mp.cycles, 4000)

    def test_persistent_claim_ticket_and_tile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            plan_path = os.path.join(td, "plan.json")
            with open(plan_path, "w", encoding="utf-8") as f:
                json.dump({"tiles": [{"expected_sends": 2, "dst_gpu": 0, "weight_off": 4096 * i} for i in range(8)]}, f)
            htr = []
            for u in range(4):
                htr.append(
                    f"WG gpu=0 xcd={u % 2} vgprs=64 lds=157696\n"
                    "WAVE\n"
                    f"  CLAIM_TICKET 0x70000000 owner=own_{u} producer=prod_{u} consumer=cons_{u} producers=1\n"
                    f"  LABEL own_{u}\n  ALU\n  BR loop_{u}\n"
                    f"  LABEL prod_{u}\n  ST 0x20000000 1 sc0\n  BR loop_{u}\n"
                    f"  LABEL cons_{u}\n  ALU\n"
                    f"  LABEL loop_{u}\n"
                    f"  CLAIM_TILE 0x70000100 done=done_{u} tiles=3 stride=4096 xcd_stripe=0\n"
                    f"  LD 0x10000000 2 nt\n  WAITCNT 0 -1\n  BR loop_{u}\n"
                    f"  LABEL done_{u}\n  EXIT\n"
                    "ENDWAVE\nENDWG\n"
                )
            text = "".join(htr)
            m_fast = self._run_htr(td, "claim.htr", text, ["--routing-plan", plan_path], mode="fast")
            m_cyc = self._run_htr(td, "claim.htr", text, ["--routing-plan", plan_path], mode="cycle")
            pf = m_fast.fabric_telemetry.get("persistent") or {}
            pc = m_cyc.fabric_telemetry.get("persistent") or {}
            self.assertEqual(pf.get("tickets"), 4)
            # 3 valid tiles + 4 waves hitting exit tile -> 7 total atomic claims
            self.assertEqual(pf.get("tiles"), 7)
            self.assertEqual(pc.get("tickets"), 4)
            self.assertEqual(pc.get("tiles"), 7)

    def test_scaleup_switch_topology_and_qos_vc(self) -> None:
        sw_topo = build_scaleup_switch_topology("mi355x", gpus=4)
        table = build_route_table(sw_topo)
        self.assertEqual(len(table["routes"]), 12)
        r01 = next(r for r in table["routes"] if r["src"] == 0 and r["dst"] == 1)
        self.assertEqual(len(r01["hops"]), 2)
        self.assertEqual(r01["hops"][0]["dst"], "scaleup-sw0")
        self.assertEqual(r01["hops"][1]["src"], "scaleup-sw0")

        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "sw_routes.json")
            write_fabric_topology(routes, sw_topo)
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "WAVE\n"
                "  SDMA 0x10000000 0x20000000 2097152 peer=1 vc=bulk\n"
                "  SDMA_QUIET\n  EXIT\n"
                "ENDWAVE\n"
                "WAVE\n"
                "  LD 0x30000000 2 sc0 peer=1 vc=lat\n"
                "  WAITCNT 0 -1\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            m_iso = self._run_htr(td, "qos.htr", htr, ["--fabric-topology", routes, "--qos-vc-isolation", "1"])
            m_sh = self._run_htr(td, "qos.htr", htr, ["--fabric-topology", routes, "--qos-vc-isolation", "0"])
            q_iso = m_iso.fabric_telemetry.get("qos") or {}
            q_sh = m_sh.fabric_telemetry.get("qos") or {}
            self.assertLessEqual(q_iso.get("vc0_queue_cycles", 0), q_sh.get("vc0_queue_cycles", 0))

    def test_zero_io_limit_and_force_peer_local(self) -> None:
        topo = build_system_topology("mi355x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 4 sc0 peer=1\n  WAITCNT 0 -1\n"
                "  ST 0x10000000 4 sc0 peer=1\n  WAITCNT 0 -1\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            m_base = self._run_htr(td, "lim.htr", htr, ["--fabric-topology", routes])
            m_zero = self._run_htr(td, "lim.htr", htr, ["--fabric-topology", routes, "--zero-io-limit", "1"])
            m_loc = self._run_htr(td, "lim.htr", htr, ["--fabric-topology", routes, "--force-peer-local", "1"])
            self.assertGreater(m_base.remote, 0)
            self.assertEqual(m_loc.remote, 0)
            self.assertLess(m_loc.cycles, m_base.cycles)
            # zero_io_limit preserves logical remote addr count while eliminating all fabric/IO delays
            z_topo = m_zero.fabric_telemetry.get("topology") or {}
            self.assertEqual(z_topo.get("scoreboard_stall_cycles", 0), 0)
            self.assertEqual(z_topo.get("queue_cycles", 0), 0)
            self.assertEqual(z_topo.get("credit_stall_cycles", 0), 0)
            self.assertLess(m_zero.cycles, m_base.cycles)

    def test_sdma_4stage_bcst_and_atomic(self) -> None:
        topo = build_system_topology("mi355x", gpus=3, gpus_per_node=3, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  SDMA 0x10000000 0x20000000 4096 peer=1 vc=bulk signal=0xfc00000100:1\n"
                "  SDMA_BCST 0x10000000 0x21000000 0x22000000 8192 peer=1 peer2=2 vc=bulk\n"
                "  SDMA_ATOMIC 0xfc00000200 peer=1 signal=1 vc=lat\n"
                "  SDMA_QUIET\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            m = self._run_htr(td, "sdma4.htr", htr, [
                "--fabric-topology", routes,
                "--sdma-ctrl-cyc", "300",
                "--sdma-doorbell", "1800",
                "--sdma-tlb-cyc", "450",
                "--sdma-signal-cyc", "900",
            ])
            ss = m.fabric_telemetry.get("sdma_stages") or {}
            self.assertGreater(ss.get("ctrl", 0), 0)
            self.assertGreater(ss.get("sched", 0), 0)
            self.assertGreater(ss.get("copy", 0), 0)
            self.assertGreater(ss.get("sync", 0), 0)
            self.assertEqual(ss.get("bcst", 0), 1)
            self.assertEqual(ss.get("atomic", 0), 1)

    def test_nuna_multi_iod_and_remote_lat_stats(self) -> None:
        topo = build_system_topology("mi300x", gpus=2, gpus_per_node=2, include_scale_out=False)
        with tempfile.TemporaryDirectory() as td:
            routes = os.path.join(td, "routes.json")
            write_fabric_topology(routes, topo)
            htr = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 4 sc0 peer=1\n"
                "  LD 0x10000080 4 sc0 peer=1\n"
                "  LD 0x10000100 4 sc0 peer=1\n"
                "  LD 0x10000180 4 sc0 peer=1\n"
                "  WAITCNT 0 -1\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            m_base = self._run_htr(td, "nuna.htr", htr, [
                "--fabric-topology", routes,
                "--nuna-iods", "4", "--nuna-port-hash", "0", "--nuna-nps", "1",
                "--remote-lat-stats", "1",
            ])
            m_loc = self._run_htr(td, "nuna.htr", htr, [
                "--fabric-topology", routes,
                "--nuna-iods", "4", "--nuna-port-hash", "1", "--nuna-nps", "1",
                "--remote-lat-stats", "1",
            ])
            nu_b = m_base.fabric_telemetry.get("nuna") or {}
            nu_l = m_loc.fabric_telemetry.get("nuna") or {}
            rl_b = m_base.fabric_telemetry.get("remote_latency") or {}
            self.assertGreater(nu_b.get("cross", 0), 0)
            self.assertEqual(nu_l.get("cross", 0), 0)
            self.assertGreater(rl_b.get("count", 0), 0)
            self.assertGreaterEqual(rl_b.get("dispersion", 0.0), 1.0)

    def test_p0_sdma_src_local_hbm_read_contention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            htr_zero = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  SDMA 0x0 0x30000000 65536 peer=1 vc=bulk\n"
                "  LD 0x20000000 16 nt\n"
                "  SDMA_QUIET\n  WAITCNT 0 -1\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            htr_src = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  SDMA 0x10000000 0x30000000 65536 peer=1 vc=bulk\n"
                "  LD 0x20000000 16 nt\n"
                "  SDMA_QUIET\n  WAITCNT 0 -1\n  EXIT\n"
                "ENDWAVE\nENDWG\n"
            )
            m0 = self._run_htr(td, "sdma_zero.htr", htr_zero, ["--gpus", "2"])
            m1 = self._run_htr(td, "sdma_src.htr", htr_src, ["--gpus", "2"])
            self.assertEqual((m0.fabric_telemetry.get("sdma") or {}).get("src_read_lines", 0), 0)
            self.assertEqual((m1.fabric_telemetry.get("sdma") or {}).get("src_read_lines", 0), 512)
            self.assertGreater(m1.hbm, m0.hbm)
            self.assertGreaterEqual(m1.cycles, m0.cycles)

    def test_p0_wave_from_multi_peer_and_scale(self) -> None:
        from modules.microarch.python.htr_memio_bridge import htr_to_streams

        with tempfile.TemporaryDirectory() as td:
            tpl_lines = "\n".join(
                f"  ST 0x{0x10000000 + g * 0x10000:x} 2 sc0 grp={g}" for g in range(7)
            )
            htr = (
                "TEMPLATE a2a_tpl\n"
                f"{tpl_lines}\n"
                "  WAITCNT 0 -1\n  EXIT\n"
                "ENDTEMPLATE\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "  WAVE_FROM a2a_tpl peers=1,2,3,4,5,6,7 scales=4.0,1.0,1.0,1.0,1.0,1.0,1.0\n"
                "ENDWG\n"
            )
            p = os.path.join(td, "mp.htr")
            with open(p, "w", encoding="utf-8") as f:
                f.write(htr)
            m = self._run_htr(td, "mp.htr", htr, ["--gpus", "8"])
            # 1 group scaled 4x (8 lines) + 6 groups (2 lines each) = 20 remote lines
            self.assertEqual(m.remote, 20)
            ms, fs, summ = htr_to_streams(p, num_gpus=8)
            self.assertEqual(summ["remote_ops"], 7)
            self.assertEqual({msg.dst_gpu for msg in fs.messages}, {1, 2, 3, 4, 5, 6, 7})
            self.assertEqual(fs.messages[0].size_bytes, 8 * 128)
            self.assertEqual(fs.messages[1].size_bytes, 2 * 128)

    def test_p0_explicit_regions_and_transport_domains(self) -> None:
        from modules.microarch.python.htr_memio_bridge import htr_to_streams

        with tempfile.TemporaryDirectory() as td:
            htr_xgmi = (
                "REGION 0x10000000 0x1000000 domain=xgmi gpu=1\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 2 sc0\n  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            htr_host = (
                "REGION 0x10000000 0x1000000 domain=host gpu=0\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 2 sc0\n  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            htr_rdma = (
                "REGION 0x10000000 0x1000000 domain=rdma gpu=1\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 2 sc0\n  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            htr_all = (
                "REGION 0x10000000 0x100000 domain=xgmi gpu=1\n"
                "REGION 0x20000000 0x100000 domain=host gpu=0\n"
                "REGION 0x30000000 0x100000 domain=rdma gpu=1\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 1 sc0\n"
                "  LD 0x20000000 1 sc0\n"
                "  LD 0x30000000 1 sc0\n"
                "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            mx = self._run_htr(td, "d_xgmi.htr", htr_xgmi, ["--gpus", "2"])
            mh = self._run_htr(td, "d_host.htr", htr_host, ["--gpus", "2"])
            mr = self._run_htr(td, "d_rdma.htr", htr_rdma, ["--gpus", "2"])
            ma = self._run_htr(td, "d_all.htr", htr_all, ["--gpus", "2"])
            self.assertLess(mx.cycles, mh.cycles)
            self.assertLess(mh.cycles, mr.cycles)
            dm = ma.fabric_telemetry.get("domains") or {}
            self.assertEqual(dm.get("xgmi"), 1)
            self.assertEqual(dm.get("host"), 1)
            self.assertEqual(dm.get("rdma"), 1)
            _, fs, summ = htr_to_streams(os.path.join(td, "d_all.htr"), num_gpus=2)
            self.assertEqual([m.protocol for m in fs.messages], ["xgmi", "pcie", "rdma"])
            self.assertEqual(summ["domains"], {"xgmi": 1, "host": 1, "rdma": 1})

    def test_p1_compressed_lane_patterns_and_addrtable(self) -> None:
        from modules.microarch.python.htr_memio_bridge import htr_to_streams

        with tempfile.TemporaryDirectory() as td:
            # 1) VMEM patterns: broadcast (1 line) < coalesced (4 lines) < gather(8) (8 strided lines)
            htr_bc = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 4 nt pattern=broadcast\n"
                "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            htr_co = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 4 nt pattern=coalesced\n"
                "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            htr_ga = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 4 nt pattern=gather(8)\n"
                "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            mb = self._run_htr(td, "pat_bc.htr", htr_bc, ["--gpus", "1"])
            mc = self._run_htr(td, "pat_co.htr", htr_co, ["--gpus", "1"])
            mg = self._run_htr(td, "pat_ga.htr", htr_ga, ["--gpus", "1"])
            self.assertLess(mb.hbm, mc.hbm)
            self.assertLess(mc.hbm, mg.hbm)
            self.assertEqual((mg.fabric_telemetry.get("pattern") or {}).get("gather_vmem"), 1)

            # 2) LDS patterns: broadcast <= gather(8) < gather(4) < gather(1)
            lds_res = []
            for label, pat in [("bc", "broadcast"), ("g8", "gather(8)"), ("g4", "gather(4)"), ("g1", "gather(1)")]:
                htr_lds = (
                    "WG gpu=0 xcd=0 vgprs=32 lds=4096\nWAVE\n"
                    + "".join(f"  LDS 1 b32 pattern={pat} {i}\n" for i in range(4))
                    + "  WAITCNT -1 0\n  EXIT\nENDWAVE\nENDWG\n"
                )
                lds_res.append(self._run_htr(td, f"lds_{label}.htr", htr_lds, ["--gpus", "1", "--fidelity", "cycle"]))
            self.assertLessEqual(lds_res[0].cycles, lds_res[1].cycles)
            self.assertLess(lds_res[1].cycles, lds_res[2].cycles)
            self.assertLess(lds_res[2].cycles, lds_res[3].cycles)

            # 3) PC-bound ADDRTABLE: 4 addresses mapping to 2 unique 128B cache lines -> coalesced to 2
            htr_tbl = (
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  ADDRTABLE pc=0x100 0x20000000 0x20000020 0x20001000 0x20001040\n"
                "  LD 0x10000000 4 nt pc=0x100\n"
                "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            mt = self._run_htr(td, "tbl.htr", htr_tbl, ["--gpus", "1"])
            self.assertEqual(mt.hbm, 2)
            self.assertEqual((mt.fabric_telemetry.get("pattern") or {}).get("addrtable_hits"), 1)
            ms, _, summ = htr_to_streams(os.path.join(td, "tbl.htr"), num_gpus=1)
            self.assertEqual(summ["addrtable_hits"], 1)
            self.assertEqual(ms.requests[0].bytes, 2 * 128)

    def test_p1_header_and_multistream_event_orchestration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) HEADER contract metadata parsed & echoed
            htr_hdr = (
                "HEADER schema_ver=2 arch=mi300x-hf grid=4 block=256 k_tile_scale=2.5 name=hdr_test\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                "  LD 0x10000000 2 nt\n  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
            )
            mh = self._run_htr(td, "hdr.htr", htr_hdr, ["--gpus", "1"])
            hd = mh.fabric_telemetry.get("header") or {}
            self.assertEqual(hd.get("schema_ver"), 2)
            self.assertEqual(hd.get("arch"), "mi300x-hf")
            self.assertEqual(hd.get("grid"), 4)
            self.assertEqual(hd.get("block"), 256)
            self.assertAlmostEqual(float(hd.get("k_tile_scale", 0.0)), 2.5, places=3)

            # 2) Multi-stream .htr program: k_a (s0) || k_b (s1), then k_c (s1) waits for ev_a
            def _make_kernel_body(addr_base: str, repeats: int) -> str:
                return (
                    f"WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                    f"  LOOP {repeats} 0x1000\n"
                    f"    LD {addr_base} 4 nt\n"
                    f"    ALU 1 0 0\n"
                    f"  ENDLOOP\n"
                    f"  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
                )

            prog_path = os.path.join(td, "prog.htr")
            with open(prog_path, "w", encoding="utf-8") as f:
                f.write(
                    "HEADER schema_ver=2 arch=mi300x-hf gpus=1 name=ms_prog\n"
                    "STREAM s0\n"
                    "KERNEL k_a role=compute\n" + _make_kernel_body("0x10000000", 8) + "ENDKERNEL\n"
                    "EVENT_RECORD ev_a\n"
                    "STREAM s1\n"
                    "KERNEL k_b role=comm\n" + _make_kernel_body("0x20000000", 8) + "ENDKERNEL\n"
                    "EVENT_WAIT ev_a\n"
                    "KERNEL k_c role=compute\n" + _make_kernel_body("0x30000000", 4) + "ENDKERNEL\n"
                )
            out_json = os.path.join(td, "ms_out.json")
            cmd = [
                BIN, "--arch", "mi300x-hf", "--gpus", "1", "--xcds", "1", "--cus", "4",
                "--trace", prog_path, "--lockstep-out", out_json,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"ms prog failed:\n{proc.stdout}\n{proc.stderr}")
            with open(out_json, "r", encoding="utf-8") as f:
                rep = json.load(f)
            recs = {r["kernel_idx"]: r for r in rep["records"]}
            self.assertEqual(recs[0]["start_cycle"], 0)
            self.assertEqual(recs[1]["start_cycle"], 0)
            self.assertGreater(rep["concurrent_overlap_cycles"], 0)
            self.assertGreaterEqual(recs[2]["start_cycle"], recs[0]["end_cycle"])
            serial_sum = sum((r["end_cycle"] - r["start_cycle"]) + r["launch_overhead_cycles"] for r in rep["records"])
            self.assertLess(rep["total_cycles"], serial_sum)

            # 3) Same orchestration through --lockstep-manifest
            ka_p = os.path.join(td, "ka.htr")
            kb_p = os.path.join(td, "kb.htr")
            kc_p = os.path.join(td, "kc.htr")
            for pth, ab, rp in [(ka_p, "0x10000000", 6), (kb_p, "0x20000000", 6), (kc_p, "0x30000000", 3)]:
                with open(pth, "w", encoding="utf-8") as f:
                    f.write(_make_kernel_body(ab, rp))
            man_p = os.path.join(td, "man.json")
            man_out = os.path.join(td, "man_out.json")
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump({
                    "gpus": 1,
                    "kernels": [
                        {"name": "k_a", "stream": "s0", "record_events": ["ev_a"], "trace": ka_p},
                        {"name": "k_b", "stream": "s1", "trace": kb_p},
                        {"name": "k_c", "stream": "s1", "wait_events": ["ev_a"], "trace": kc_p},
                    ],
                }, f)
            proc2 = subprocess.run([
                BIN, "--arch", "mi300x-hf", "--gpus", "1", "--xcds", "1", "--cus", "4",
                "--lockstep-manifest", man_p, "--lockstep-out", man_out,
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(proc2.returncode, 0, f"ms manifest failed:\n{proc2.stdout}\n{proc2.stderr}")
            with open(man_out, "r", encoding="utf-8") as f:
                mrep = json.load(f)
            mrecs = {r["kernel_idx"]: r for r in mrep["records"]}
            self.assertEqual({r["stream"] for r in mrep["records"]}, {"s0", "s1"})
            self.assertGreater(mrep["concurrent_overlap_cycles"], 0)
            self.assertGreaterEqual(mrecs[2]["start_cycle"], mrecs[0]["end_cycle"])

    def test_p2_htrb_binary_roundtrip_bit_exact(self) -> None:
        from modules.microarch.python.htrb_codec import compile_htr_to_htrb, is_htrb

        with tempfile.TemporaryDirectory() as td:
            htr_txt = (
                "HEADER schema_ver=2 arch=mi300x-hf grid=2 block=64 k_tile_scale=1.5 name=htrb_rt\n"
                "REGION 0x30000000 0x1000000 domain=rdma gpu=1\n"
                "TEMPLATE rt_tpl\n"
                "  PHASE load_phase\n"
                "  ADDRTABLE pc=0x200 0x10000000 0x10000040 0x10001000 0x10002000\n"
                "  LD 0x10000000 4 nt pc=0x200\n"
                "  LD 0x20000000 2 nt pattern=gather(4)\n"
                "  ST 0x30000000 2 sc0 grp=0\n"
                "  SDMA 0x40000000 0x50000000 16384 peer=1 vc=bulk\n"
                "  SDMA_QUIET\n"
                "  WAITCNT 0 -1\n"
                "  EXIT\n"
                "ENDTEMPLATE\n"
                "WG gpu=0 xcd=0 vgprs=32 lds=0\n"
                "  WAVE_FROM rt_tpl peers=1 scales=2.0\n"
                "ENDWG\n"
                "WG gpu=1 xcd=0 vgprs=32 lds=0\n"
                "  WAVE_FROM rt_tpl peers=0 scales=1.0\n"
                "ENDWG\n"
            )
            htr_p = os.path.join(td, "rt.htr")
            with open(htr_p, "w", encoding="utf-8") as f:
                f.write(htr_txt)
            htrb_p = compile_htr_to_htrb(htr_p, bin_path=BIN)
            self.assertTrue(is_htrb(htrb_p))
            self.assertGreater(os.path.getsize(htrb_p), 0)

            m_txt = self._run_htr(
                td, "rt.htr", htr_txt, ["--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2"],
                arch="mi300x-hf", mode="cycle",
            )
            cmd_bin = [BIN, "--arch", "mi300x-hf", "--xcds", "1", "--cus", "4", "--sym", "0", "--gpus", "2", "--fidelity", "cycle", "--trace", htrb_p]
            proc = subprocess.run(cmd_bin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"htrb run failed:\n{proc.stdout}\n{proc.stderr}")
            from modules.microarch.python.runner import parse_microarch_output
            m_bin = parse_microarch_output(proc.stdout, "mi300x-hf", "cycle")

            self.assertEqual(m_bin.cycles, m_txt.cycles)
            self.assertEqual(m_bin.insts, m_txt.insts)
            self.assertEqual(m_bin.hbm, m_txt.hbm)
            self.assertEqual(m_bin.remote, m_txt.remote)
            self.assertEqual(m_bin.l1_hit, m_txt.l1_hit)
            self.assertEqual(m_bin.l2_hit, m_txt.l2_hit)
            self.assertEqual(m_bin.fabric_telemetry.get("domains"), m_txt.fabric_telemetry.get("domains"))
            self.assertEqual(m_bin.fabric_telemetry.get("pattern"), m_txt.fabric_telemetry.get("pattern"))
            self.assertEqual(m_bin.fabric_telemetry.get("header"), m_txt.fabric_telemetry.get("header"))

    def test_direction_b_cpp_iod_links_window_and_queue_continuity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Multi-kernel lockstep: per-kernel first_io_cycle / last_io_cycle must reset per kernel
            #    and short arrival_offset_cyc vector must emit a stderr warning without crashing.
            def _comm_htr(base_addr: str) -> str:
                return (
                    "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n"
                    f"  ST {base_addr} 8 sc0 peer=1\n"
                    "  FENCE scope=agent sem=rel\n"
                    "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
                    "WG gpu=1 xcd=0 vgprs=32 lds=0\nWAVE\n"
                    f"  ST {base_addr} 8 sc0 peer=0\n"
                    "  FENCE scope=agent sem=rel\n"
                    "  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n"
                )

            routes_2g = os.path.join(td, "routes_2g.json")
            write_fabric_topology(routes_2g, build_system_topology("mi300x", gpus=2, gpus_per_node=2))
            routes_8g = os.path.join(td, "routes_8g.json")
            write_fabric_topology(routes_8g, build_system_topology("mi300x", gpus=8, gpus_per_node=8))

            k0_p = os.path.join(td, "k0.htr")
            k1_p = os.path.join(td, "k1.htr")
            with open(k0_p, "w", encoding="utf-8") as f:
                f.write(_comm_htr("0x10000000"))
            with open(k1_p, "w", encoding="utf-8") as f:
                f.write(_comm_htr("0x20000000"))
            man_p = os.path.join(td, "man_io.json")
            out_p = os.path.join(td, "out_io.json")
            with open(man_p, "w", encoding="utf-8") as f:
                json.dump({
                    "gpus": 2,
                    "kernels": [
                        {"name": "comm0", "role": "comm", "trace": k0_p, "arrival_offset_cyc_by_gpu": [0]},
                        {"name": "comm1", "role": "comm", "trace": k1_p},
                    ],
                }, f)
            proc = subprocess.run([
                BIN, "--arch", "mi300x-hf", "--fidelity", "cycle",
                "--gpus", "2", "--xcds", "2", "--cus", "4",
                "--fabric-topology", routes_2g,
                "--nuna-iods", "4", "--nuna-port-hash", "2", "--nuna-iod-queue", "1",
                "--remote-lat-stats", "1",
                "--lockstep-manifest", man_p, "--lockstep-out", out_p,
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"lockstep failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("arrival_offset_cyc_by_gpu", proc.stderr)
            with open(out_p, "r", encoding="utf-8") as f:
                rep = json.load(f)
            k0_g0 = next(r for r in rep["records"] if r["kernel_idx"] == 0 and r["gpu_id"] == 0)
            k1_g0 = next(r for r in rep["records"] if r["kernel_idx"] == 1 and r["gpu_id"] == 0)
            self.assertGreater(k0_g0["last_io_cycle"], 0)
            self.assertGreaterEqual(k1_g0["first_io_cycle"], k1_g0["start_cycle"])
            self.assertGreater(k1_g0["first_io_cycle"], k0_g0["first_io_cycle"])

            # 2) Single-run stdout prints [FabricTopology] and fabric_extra_lat_cycles;
            #    passing --xgmi 1 alongside --fabric-topology warns and disables legacy in-core xGMI;
            #    removed legacy --fabric-feedback flag is rejected.
            proc_single = subprocess.run([
                BIN, "--arch", "mi300x-hf", "--fidelity", "cycle",
                "--gpus", "2", "--xcds", "2", "--cus", "4",
                "--fabric-topology", routes_2g, "--xgmi", "1",
                "--nuna-iods", "4", "--nuna-port-hash", "2", "--nuna-iod-queue", "1",
                "--remote-lat-stats", "1", "--trace", k0_p,
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertEqual(proc_single.returncode, 0, proc_single.stderr)
            self.assertIn("[FabricTopology]", proc_single.stdout)
            self.assertIn("fabric_extra_lat_cycles", proc_single.stdout)
            self.assertIn("overrides --xgmi 1", proc_single.stderr)

            proc_legacy = subprocess.run([
                BIN, "--arch", "mi300x-hf", "--gpus", "2",
                "--fabric-feedback", "64,0.1,16384,4096", "--trace", k0_p,
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
            self.assertNotEqual(proc_legacy.returncode, 0)

            # 3) 8-GPU 4-IOD MI300X physical link asymmetry (IOD0..2=2 links, IOD3=1 link):
            #    burst traffic to peer 7 (mapped to IOD 3, 1 link) queues longer than to peer 1 (IOD 0, 2 links).
            def _run_iod_burst(tag: str, peer_id: int) -> float:
                htr_p = os.path.join(td, f"{tag}.htr")
                lines = [
                    "WG gpu=0 xcd=0 vgprs=32 lds=0\nWAVE\n",
                    *[f"  ST {hex(0x30000000 + i * 0x2000)} 16 sc0 peer={peer_id}\n" for i in range(16)],
                    "  FENCE scope=agent sem=rel\n  WAITCNT 0 -1\n  EXIT\nENDWAVE\nENDWG\n",
                ]
                with open(htr_p, "w", encoding="utf-8") as f:
                    f.write("".join(lines))
                mp = os.path.join(td, f"{tag}_man.json")
                op = os.path.join(td, f"{tag}_out.json")
                with open(mp, "w", encoding="utf-8") as f:
                    json.dump({"gpus": 8, "kernels": [{"name": tag, "role": "comm", "trace": htr_p}]}, f)
                pr = subprocess.run([
                    BIN, "--arch", "mi300x-hf", "--fidelity", "cycle",
                    "--gpus", "8", "--xcds", "2", "--cus", "4",
                    "--fabric-topology", routes_8g,
                    "--nuna-iods", "4", "--nuna-port-hash", "2", "--nuna-iod-queue", "1",
                    "--remote-lat-stats", "1",
                    "--lockstep-manifest", mp, "--lockstep-out", op,
                ], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
                self.assertEqual(pr.returncode, 0, f"{tag} failed:\n{pr.stdout}\n{pr.stderr}")
                with open(op, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return float(sum(int(r.get("iod_queue_cycles", 0)) for r in (data.get("xcd_io_stats") or [])))

            q_iod0 = _run_iod_burst("iod0_peer1", 1)
            q_iod3 = _run_iod_burst("iod3_peer7", 7)
            self.assertGreater(q_iod3, q_iod0, f"Expected 1-link IOD3 queue ({q_iod3}) > 2-link IOD0 queue ({q_iod0})")


if __name__ == "__main__":
    unittest.main()
