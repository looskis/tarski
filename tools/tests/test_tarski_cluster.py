#!/usr/bin/env python3
"""Unit tests for tools/tarski-cluster.py (2-node and N-node daisy-chain recipes)."""

import importlib.util
import pathlib
import unittest

MODULE_PATH = pathlib.Path(__file__).resolve().parent.parent / "tarski-cluster.py"
SPEC = importlib.util.spec_from_file_location("tarski_cluster", MODULE_PATH)
TC = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(TC)


class TestTarskiCluster(unittest.TestCase):
    def test_two_node_links_and_routes(self):
        links = TC.build_daisy_chain_links(2)
        self.assertEqual(len(links), 1)
        self.assertEqual(links[0].left_ip, "10.42.0.1")
        self.assertEqual(links[0].right_ip, "10.42.0.2")
        routes = TC.build_static_routes(2, links)
        self.assertEqual(routes, {1: [], 2: []})

    def test_four_node_daisy_chain_routes(self):
        links = TC.build_daisy_chain_links(4)
        self.assertEqual(len(links), 3)
        routes = TC.build_static_routes(4, links)
        # Node 1 needs routes to hops 1 and 2 via 10.42.0.2
        self.assertEqual(
            routes[1],
            [
                "ip route replace 10.42.1.0/30 via 10.42.0.2",
                "ip route replace 10.42.2.0/30 via 10.42.0.2",
            ],
        )
        # Node 4 needs routes to hops 0 and 1 via 10.42.2.1
        self.assertEqual(
            routes[4],
            [
                "ip route replace 10.42.0.0/30 via 10.42.2.1",
                "ip route replace 10.42.1.0/30 via 10.42.2.1",
            ],
        )
        # Middle nodes need single-hop forwarding in both directions
        self.assertEqual(routes[2], ["ip route replace 10.42.2.0/30 via 10.42.1.2"])
        self.assertEqual(routes[3], ["ip route replace 10.42.0.0/30 via 10.42.1.1"])

    def test_parse_nhi_irqs(self):
        sample = """
 125: 901 0 0 AIC2 67378 Level 411f00000.nhi-txring0
 126: 4878663 0 0 AIC2 67379 Level 411f00000.nhi-txring1
 138: 7953251 0 0 AIC2 67391 Level 411f00000.nhi-rxring1
"""
        parsed = TC.parse_nhi_irqs(sample)
        self.assertEqual(
            parsed,
            [
                (125, "411f00000.nhi-txring0"),
                (126, "411f00000.nhi-txring1"),
                (138, "411f00000.nhi-rxring1"),
            ],
        )

    def test_memory_budget_inkling2_and_gemma4(self):
        g4_2 = TC.check_memory_budget(2, 15.77, "gemma4", 12.0)
        self.assertTrue(g4_2["fits"])
        self.assertLess(g4_2["per_node_total_gib"], 11.0)

        ink_2 = TC.check_memory_budget(2, 16.27, "inkling2", 12.0)
        self.assertTrue(ink_2["fits"])

        # 70B Q4_K_M (~42 GiB) does not fit on 2x16 GiB, but fits on 5x16 GiB daisy chain!
        big_2 = TC.check_memory_budget(2, 42.0, "gemma4", 12.0)
        self.assertFalse(big_2["fits"])
        big_5 = TC.check_memory_budget(5, 42.0, "gemma4", 12.0)
        self.assertTrue(big_5["fits"])

    def test_plan_omits_taskset_and_locks_performance_governor(self):
        import argparse
        args = argparse.Namespace(
            nodes=3,
            model_class="inkling2",
            model_path="/models/inkling2.gguf",
            model_gib=16.27,
            usable_ram_gib=12.0,
            bin_dir="/usr/local/bin",
            worker_device="CPU",
            threads=9,
            compute_cpus="0-4,7-11",
            base_port=50052,
            ctx=4096,
            slots=4,
            json=True,
        )
        plan = TC.generate_plan(args)
        self.assertEqual(len(plan["workers"]), 3)
        for w in plan["workers"]:
            self.assertNotIn("taskset", w["command"])
            self.assertIn("TARSKI_RPC_PACK=1", w["command"])
        self.assertTrue(any("scaling_governor" in s for s in plan["linux_sysctl_tuning"]))
        self.assertIn("-sm tensor", plan["coordinator_bench"])
        self.assertIn("-fa 0 -b 256 -ub 64", plan["coordinator_bench"])
        self.assertTrue(plan["memory_budget"]["fits"])

    def test_vulkan_worker_enables_uma_cpu_add_and_gpu_mem_limit(self):
        import argparse
        args = argparse.Namespace(
            nodes=2,
            model_class="gemma4",
            model_path="/models/gemma4.gguf",
            model_gib=15.77,
            usable_ram_gib=12.0,
            bin_dir="/usr/local/bin",
            worker_device="Vulkan0",
            threads=9,
            compute_cpus="0-4,7-11",
            base_port=50052,
            ctx=8192,
            slots=16,
            json=True,
        )
        plan = TC.generate_plan(args)
        for w in plan["workers"]:
            self.assertIn("TARSKI_RPC_UMA_CPU_ADD=1", w["command"])
            self.assertIn("GGML_VK_MAX_NODES_PER_SUBMIT=2000", w["command"])
        self.assertTrue(any("gpu_mem_limit_pct" in s for s in plan["linux_sysctl_tuning"]))


if __name__ == "__main__":
    unittest.main()
