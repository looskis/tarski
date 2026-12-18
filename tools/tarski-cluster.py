#!/usr/bin/env python3
"""Generalizable 2-to-N daisy-chained USB4 distributed inference toolkit for Tarski OS.

Generates reproducible point-to-point subnet plans, static daisy-chain routes,
USB4 NHI IRQ affinity and low-latency sysctl tuning, RDMA (rdma_rxe / siw)
binding, per-node IRQ-isolated ggml-rpc-server commands, and symmetric 1/N
P2P AllReduce Tensor Parallel (-sm tensor) recipes for Inkling 2 and Gemma 4.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass, asdict
from typing import List, Sequence


MODEL_PROFILES = {
    "gemma4": {
        "name": "Gemma 4 (e.g. 26B-A4B MoE / 31B Dense)",
        "flash_attn": "on",
        "batch_args": [],
        "extra_env": {"TARSKI_RPC_PACK": "1"},
        "mirrored_overhead_gib": 0.8,
        "recommended_split_mode": "tensor",
    },
    "inkling2": {
        "name": "Inkling 2 (e.g. Inkling 2 Mini 26.4B Recurrent-Loop MoE)",
        "flash_attn": "off",
        "batch_args": ["-b", "256", "-ub", "64"],
        "extra_env": {"TARSKI_RPC_PACK": "1"},
        "mirrored_overhead_gib": 1.1,
        "recommended_split_mode": "tensor",
    },
}


@dataclass
class HopLink:
    hop_index: int
    left_node: int
    right_node: int
    subnet: str
    left_ip: str
    right_ip: str


def build_daisy_chain_links(n_nodes: int, base_third_octet: int = 0) -> List[HopLink]:
    """Allocate /30 point-to-point USB4 subnets for a linear N-node daisy chain."""
    if n_nodes < 2:
        raise ValueError("Daisy chain requires at least 2 nodes")
    links: List[HopLink] = []
    for hop in range(n_nodes - 1):
        third = base_third_octet + hop
        links.append(
            HopLink(
                hop_index=hop,
                left_node=hop + 1,
                right_node=hop + 2,
                subnet=f"10.42.{third}.0/30",
                left_ip=f"10.42.{third}.1",
                right_ip=f"10.42.{third}.2",
            )
        )
    return links


def node_primary_ip(node_idx: int, links: Sequence[HopLink]) -> str:
    """Return the canonical USB4 RPC endpoint IP for 1-based node_idx."""
    if node_idx == 1:
        return links[0].left_ip
    return links[node_idx - 2].right_ip


def build_static_routes(n_nodes: int, links: Sequence[HopLink]) -> dict[int, List[str]]:
    """Build static IPv4 routes so every node in a daisy chain reaches all peers."""
    routes: dict[int, List[str]] = {i: [] for i in range(1, n_nodes + 1)}
    for node in range(1, n_nodes + 1):
        # Forward hops to the right (node -> node+1 -> ...)
        if node < n_nodes:
            next_hop_right = links[node - 1].right_ip
            for target_hop in range(node, len(links)):
                routes[node].append(
                    f"ip route replace {links[target_hop].subnet} via {next_hop_right}"
                )
        # Backward hops to the left (node -> node-1 -> ...)
        if node > 1:
            next_hop_left = links[node - 2].left_ip
            for target_hop in range(0, node - 2):
                routes[node].append(
                    f"ip route replace {links[target_hop].subnet} via {next_hop_left}"
                )
    return routes


def check_memory_budget(
    n_nodes: int,
    model_gib: float,
    model_class: str,
    usable_ram_per_node_gib: float = 12.0,
    kv_and_scratch_gib: float = 1.2,
) -> dict:
    """Estimate symmetric 1/N Tensor Parallel per-node RAM footprint."""
    profile = MODEL_PROFILES[model_class]
    mirrored = profile["mirrored_overhead_gib"]
    sharded = max(0.0, model_gib - mirrored)
    per_node_weights = (sharded / n_nodes) + mirrored
    per_node_total = per_node_weights + kv_and_scratch_gib
    headroom = usable_ram_per_node_gib - per_node_total
    return {
        "nodes": n_nodes,
        "model_class": model_class,
        "model_gib": round(model_gib, 2),
        "per_node_weights_gib": round(per_node_weights, 2),
        "per_node_total_gib": round(per_node_total, 2),
        "usable_ram_per_node_gib": round(usable_ram_per_node_gib, 2),
        "headroom_gib": round(headroom, 2),
        "fits": headroom >= 0.5,
    }


def parse_nhi_irqs(interrupts_text: str) -> List[tuple[int, str]]:
    """Extract Apple USB4/Thunderbolt NHI TX/RX ring IRQs from /proc/interrupts."""
    found: List[tuple[int, str]] = []
    for line in interrupts_text.splitlines():
        if "nhi-txring" in line or "nhi-rxring" in line:
            m = re.match(r"^\s*(\d+):.*\s(\S+nhi-(?:tx|rx)ring\d+)\s*$", line)
            if m:
                found.append((int(m.group(1)), m.group(2)))
    return found


def generate_plan(args: argparse.Namespace) -> dict:
    links = build_daisy_chain_links(args.nodes)
    routes = build_static_routes(args.nodes, links)
    profile = MODEL_PROFILES[args.model_class]

    rpc_endpoints: List[str] = []
    worker_cmds: List[dict] = []
    for node in range(1, args.nodes + 1):
        ip = node_primary_ip(node, links)
        port = args.base_port + (node - 1)
        rpc_endpoints.append(f"{ip}:{port}")
        # Note: pin hardware USB4 NHI IRQs to E-cores (tune-linux), NOT the RPC server
        # process itself; taskset on ggml-rpc-server caused thread contention (-22% decode).
        env_prefix = "TARSKI_RPC_PACK=1"
        if args.worker_device.startswith("Vulkan"):
            env_prefix += " TARSKI_RPC_UMA_CPU_ADD=1 GGML_VK_MAX_NODES_PER_SUBMIT=2000"
        cmd = (
            f"{env_prefix} {args.bin_dir}/ggml-rpc-server "
            f"-H {ip} -p {port} -d {args.worker_device} -t {args.threads}"
        )
        worker_cmds.append({"node": node, "endpoint": f"{ip}:{port}", "command": cmd})

    dev_list_cli = ",".join(f"RPC{i}" for i in range(args.nodes))
    dev_list_bench = "/".join(f"RPC{i}" for i in range(args.nodes))
    rpc_arg = ",".join(rpc_endpoints)
    batch_str = (" " + " ".join(profile["batch_args"])) if profile["batch_args"] else ""
    fa_bench = "1" if profile["flash_attn"] == "on" else "0"

    coord_bench = (
        f"TARSKI_RPC_PACK=1 {args.bin_dir}/llama-bench -m {args.model_path} "
        f"--rpc {rpc_arg} -dev {dev_list_bench} -ngl 99 -sm tensor "
        f"-fa {fa_bench}{batch_str} -t {args.threads} -p 512,2048 -n 128 -r 3 -o md"
    )
    coord_server = (
        f"TARSKI_RPC_PACK=1 {args.bin_dir}/llama-server -m {args.model_path} "
        f"--rpc {rpc_arg} -dev {dev_list_cli} -ngl 99 -sm tensor "
        f"-fa {profile['flash_attn']}{batch_str} -c {args.ctx} -np {args.slots} "
        f"-t {args.threads} --host 0.0.0.0 --port 8080"
    )

    plan = {
        "nodes": args.nodes,
        "model_class": args.model_class,
        "model_description": profile["name"],
        "links": [asdict(l) for l in links],
        "linux_sysctl_tuning": [
            "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done",
            "echo 3924000 > /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq  # sustained thermal sweet spot",
            "sysctl -w net.ipv4.ip_forward=1",
            "sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1",
            "sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216",
            "ip link set dev thunderbolt0 mtu 9000  # Linux<->Linux: unlocks rxe0 RoCEv2 MTU 4096 (69 us min RTT); keep 1500 for macOS bridge0",
            "echo 80 > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct  # raises Vulkan0 heap from 7.26 -> 11.6 GiB/node (23.3 GiB dual-GPU)",
        ],
        "static_routes": routes,
        "workers": worker_cmds,
        "coordinator_bench": coord_bench,
        "coordinator_server": coord_server,
    }
    if args.model_gib is not None:
        plan["memory_budget"] = check_memory_budget(
            args.nodes, args.model_gib, args.model_class, args.usable_ram_gib
        )
    return plan


def cmd_tune_linux(args: argparse.Namespace) -> int:
    if not os.path.exists("/proc/interrupts"):
        print("Error: /proc/interrupts not found (run on Linux)", file=sys.stderr)
        return 1
    irqs = parse_nhi_irqs(open("/proc/interrupts", "r", encoding="utf-8").read())
    irq_cpus = [c.strip() for c in args.irq_cpus.split(",") if c.strip()]
    actions: List[str] = []

    for idx, (irq_num, name) in enumerate(irqs):
        cpu = irq_cpus[idx % len(irq_cpus)]
        actions.append(f"echo {cpu} > /proc/irq/{irq_num}/smp_affinity_list  # {name}")

    actions.extend(
        [
            "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done",
            "sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1",
            "sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216",
        ]
    )
    if args.forward:
        actions.append("sysctl -w net.ipv4.ip_forward=1")
    if args.mtu:
        actions.append(f"ip link set dev {args.iface} mtu {args.mtu}")
    if args.rdma == "rxe":
        actions.append(f"modprobe rdma_rxe && rdma link add rxe0 type rxe netdev {args.iface}")
    elif args.rdma == "siw":
        actions.append(f"modprobe siw && rdma link add siw0 type siw netdev {args.iface}")
    if args.gpu_mem_limit_pct:
        actions.append(
            f"echo {args.gpu_mem_limit_pct} > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct"
        )

    print("# Tarski OS USB4 Low-Latency Tuning Actions")
    for act in actions:
        print(act)

    if args.apply:
        if os.geteuid() != 0:
            print("Error: --apply requires root privileges", file=sys.stderr)
            return 1
        for act in actions:
            cmd = act.split("  #")[0]
            subprocess.run(["sh", "-c", cmd], check=True)
        print("Applied all tuning actions successfully.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Generate 2-to-N daisy-chain cluster recipe")
    p_plan.add_argument("--nodes", type=int, default=2, help="Number of daisy-chained nodes (>=2)")
    p_plan.add_argument("--model-class", choices=sorted(MODEL_PROFILES), required=True)
    p_plan.add_argument("--model-path", default="/path/to/model.gguf")
    p_plan.add_argument("--model-gib", type=float, default=None, help="Optional model weight size in GiB")
    p_plan.add_argument("--usable-ram-gib", type=float, default=12.0)
    p_plan.add_argument("--bin-dir", default="/usr/local/bin")
    p_plan.add_argument("--worker-device", default="CPU", help="RPC worker device (CPU, MTL0, Vulkan0)")
    p_plan.add_argument("--threads", type=int, default=9)
    p_plan.add_argument("--compute-cpus", default="0-4,7-11", help="Linux taskset CPU list off IRQ cores")
    p_plan.add_argument("--base-port", type=int, default=50052)
    p_plan.add_argument("--ctx", type=int, default=4096)
    p_plan.add_argument("--slots", type=int, default=4)
    p_plan.add_argument("--json", action="store_true", help="Emit JSON output")

    p_mem = sub.add_parser("memory-check", help="Check symmetric 1/N TP per-node RAM fit")
    p_mem.add_argument("--nodes", type=int, required=True)
    p_mem.add_argument("--model-class", choices=sorted(MODEL_PROFILES), required=True)
    p_mem.add_argument("--model-gib", type=float, required=True)
    p_mem.add_argument("--usable-ram-gib", type=float, default=12.0)

    p_tune = sub.add_parser("tune-linux", help="Print or apply Linux USB4 IRQ + low-latency sysctls")
    p_tune.add_argument("--iface", default="thunderbolt0")
    p_tune.add_argument("--irq-cpus", default="5,6", help="Comma-separated E-core IDs for USB4 NHI IRQs")
    p_tune.add_argument("--mtu", type=int, default=0, help="Optional MTU (9000 for Linux<->Linux rxe0 RoCEv2 MTU 4096)")
    p_tune.add_argument("--rdma", choices=("none", "rxe", "siw"), default="none")
    p_tune.add_argument("--gpu-mem-limit-pct", type=int, default=0, help="Optional G18G Vulkan VRAM limit pct (e.g. 80 -> 11.6 GiB/node on 16 GiB M6)")
    p_tune.add_argument("--forward", action="store_true", help="Enable IPv4 forwarding for N>=3 daisy chains")
    p_tune.add_argument("--apply", action="store_true", help="Execute commands (requires root)")

    args = parser.parse_args(argv)
    if args.cmd == "plan":
        plan = generate_plan(args)
        if args.json:
            print(json.dumps(plan, indent=2))
        else:
            print(f"=== Tarski OS {plan['nodes']}-Node Daisy-Chain Plan ({plan['model_description']}) ===")
            print("\n1. Point-to-Point USB4 Subnets:")
            for l in plan["links"]:
                print(f"   Hop {l['hop_index']}: Node {l['left_node']} ({l['left_ip']}) <---> Node {l['right_node']} ({l['right_ip']}) [{l['subnet']}]")
            if any(plan["static_routes"].values()):
                print("\n2. Static Daisy-Chain Routes:")
                for n, rlist in plan["static_routes"].items():
                    for r in rlist:
                        print(f"   Node {n}: {r}")
            print("\n3. Per-Node Workers (symmetric 1/N P2P -sm tensor):")
            for w in plan["workers"]:
                print(f"   Node {w['node']} ({w['endpoint']}):\n     {w['command']}")
            print(f"\n4. Coordinator Benchmark:\n   {plan['coordinator_bench']}")
            print(f"\n5. Coordinator Multi-Stream Server:\n   {plan['coordinator_server']}")
            if "memory_budget" in plan:
                mb = plan["memory_budget"]
                status = "PASS" if mb["fits"] else "TIGHT/FAIL"
                print(f"\n6. Memory Budget ({status}): {mb['per_node_total_gib']} GiB / {mb['usable_ram_per_node_gib']} GiB per node (headroom {mb['headroom_gib']} GiB)")
        return 0
    if args.cmd == "memory-check":
        res = check_memory_budget(args.nodes, args.model_gib, args.model_class, args.usable_ram_gib)
        print(json.dumps(res, indent=2))
        return 0 if res["fits"] else 2
    if args.cmd == "tune-linux":
        return cmd_tune_linux(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
