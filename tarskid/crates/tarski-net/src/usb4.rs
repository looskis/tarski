use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use tarski_proto::{FabricPlan, NodeId, OsKind, RaftNodeInfo, Usb4HopPlan};

/// Parse Apple USB4/Thunderbolt NHI TX/RX ring IRQs from Linux `/proc/interrupts`.
pub fn parse_nhi_irqs(interrupts_text: &str) -> Vec<(u32, String)> {
    let mut found = Vec::new();
    for line in interrupts_text.lines() {
        if !line.contains("nhi-txring") && !line.contains("nhi-rxring") {
            continue;
        }
        let Some((irq_part, rest)) = line.split_once(':') else {
            continue;
        };
        let Ok(irq_num) = irq_part.trim().parse::<u32>() else {
            continue;
        };
        if let Some(name) = rest.split_whitespace().last()
            && (name.contains("nhi-txring") || name.contains("nhi-rxring"))
        {
            found.push((irq_num, name.to_string()));
        }
    }
    found
}

/// Deterministically compute a 2-to-N USB4 daisy-chain `/30` subnet & routing plan from
/// the replicated cluster node list (RFC-0001 §7.2, superseding `tools/tarski-cluster.py`).
///
/// Nodes are sorted canonically by `NodeId` so every node computes the exact same `/30` hops:
/// - Both peers Linux (`TarskiLinux` / `Linux`) -> `MTU 9000` + `rxe0` RoCEv2 (`MTU 4096`)
/// - Either peer macOS (`MacOs`) -> `MTU 1500` (`bridge0` compatibility)
pub fn plan_usb4_fabric(nodes: &[RaftNodeInfo]) -> FabricPlan {
    let mut ordered = nodes.to_vec();
    ordered.sort_by_key(|n| n.node_id);

    let mut links = Vec::new();
    for hop in 0..ordered.len().saturating_sub(1) {
        let left = &ordered[hop];
        let right = &ordered[hop + 1];
        let both_linux = left.profile.os != OsKind::MacOs && right.profile.os != OsKind::MacOs;
        let (mtu, rdma_mode) = if both_linux {
            (9000, "rxe0 (RoCEv2 MTU 4096)".to_string())
        } else {
            (1500, "tcp (macOS bridge0 compat)".to_string())
        };
        links.push(Usb4HopPlan {
            hop_index: hop,
            left_node: left.node_id,
            left_name: left.name.clone(),
            right_node: right.node_id,
            right_name: right.name.clone(),
            subnet: format!("10.42.{hop}.0/30"),
            left_ip: format!("10.42.{hop}.1"),
            right_ip: format!("10.42.{hop}.2"),
            mtu,
            rdma_mode,
        });
    }

    let mut static_routes: Vec<(NodeId, Vec<String>)> = Vec::new();
    let n = ordered.len();
    for idx in 0..n {
        let mut routes = Vec::new();
        // Forward hops to the right.
        if idx + 1 < n {
            let next_right = &links[idx].right_ip;
            for link in links.iter().skip(idx + 1) {
                routes.push(format!(
                    "ip route replace {} via {}",
                    link.subnet, next_right
                ));
            }
        }
        // Backward hops to the left.
        if idx >= 2 {
            let next_left = &links[idx - 1].left_ip;
            for link in links.iter().take(idx - 1) {
                routes.push(format!(
                    "ip route replace {} via {}",
                    link.subnet, next_left
                ));
            }
        }
        if !routes.is_empty() {
            static_routes.push((ordered[idx].node_id, routes));
        }
    }

    let linux_tuning_cmds = vec![
        "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done".into(),
        "echo 3924000 > /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq".into(),
        "sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1".into(),
        "sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216".into(),
        "echo 80 > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct".into(),
    ];

    FabricPlan {
        links,
        static_routes,
        linux_tuning_cmds,
    }
}

/// Build peer-aware Linux USB4 tuning commands (E-core NHI IRQ pinning, sysctls, MTU, `rxe0` RDMA,
/// and optional runtime VRAM heap scaling).
pub fn build_linux_tune_commands(
    iface: &str,
    irq_cpus: &str,
    peer_os: Option<OsKind>,
    gpu_mem_limit_pct: Option<u8>,
    enable_forward: bool,
    interrupts_text: &str,
) -> Vec<String> {
    let mut cmds = Vec::new();
    let cpus: Vec<&str> = irq_cpus
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if !cpus.is_empty() {
        for (idx, (irq_num, name)) in parse_nhi_irqs(interrupts_text).into_iter().enumerate() {
            let cpu = cpus[idx % cpus.len()];
            cmds.push(format!(
                "echo {cpu} > /proc/irq/{irq_num}/smp_affinity_list  # {name}"
            ));
        }
    }
    cmds.push("for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done".into());
    cmds.push(
        "sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1".into(),
    );
    cmds.push("sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216".into());
    if enable_forward {
        cmds.push("sysctl -w net.ipv4.ip_forward=1".into());
    }
    let linux_peer = !matches!(peer_os, Some(OsKind::MacOs));
    if linux_peer {
        cmds.push(format!("ip link set dev {iface} mtu 9000"));
        cmds.push(format!(
            "modprobe rdma_rxe && (rdma link show rxe0 >/dev/null 2>&1 || rdma link add rxe0 type rxe netdev {iface})"
        ));
    } else {
        cmds.push(format!("ip link set dev {iface} mtu 1500"));
    }
    if let Some(pct) = gpu_mem_limit_pct
        && (50..=90).contains(&pct)
    {
        cmds.push(format!(
            "echo {pct} > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct"
        ));
    }
    cmds
}

/// Model architecture family for offline 2-to-N USB4 daisy-chain planning & RAM budgeting
/// (native Rust replacement for `tools/tarski-cluster.py`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OfflineModelClass {
    Gemma4,
    Inkling2,
}

impl OfflineModelClass {
    pub fn description(self) -> &'static str {
        match self {
            Self::Gemma4 => "Gemma 4 (e.g. 26B-A4B MoE / 31B Dense)",
            Self::Inkling2 => "Inkling 2 (e.g. Inkling 2 Mini 26.4B Recurrent-Loop MoE)",
        }
    }

    pub fn flash_attn(self) -> &'static str {
        match self {
            Self::Gemma4 => "on",
            Self::Inkling2 => "off",
        }
    }

    pub fn mirrored_overhead_gib(self) -> f64 {
        match self {
            Self::Gemma4 => 0.8,
            Self::Inkling2 => 1.1,
        }
    }

    pub fn batch_args(self) -> &'static str {
        match self {
            Self::Gemma4 => "",
            Self::Inkling2 => " -b 256 -ub 64",
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct OfflineHopLink {
    pub hop_index: usize,
    pub left_node: usize,
    pub right_node: usize,
    pub subnet: String,
    pub left_ip: String,
    pub right_ip: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryBudget {
    pub nodes: usize,
    pub model_class: OfflineModelClass,
    pub model_gib: f64,
    pub per_node_weights_gib: f64,
    pub per_node_total_gib: f64,
    pub usable_ram_per_node_gib: f64,
    pub headroom_gib: f64,
    pub fits: bool,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct OfflineWorkerCmd {
    pub node: usize,
    pub endpoint: String,
    pub command: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OfflineClusterPlan {
    pub nodes: usize,
    pub model_class: OfflineModelClass,
    pub model_description: String,
    pub links: Vec<OfflineHopLink>,
    pub linux_sysctl_tuning: Vec<String>,
    pub static_routes: BTreeMap<usize, Vec<String>>,
    pub workers: Vec<OfflineWorkerCmd>,
    pub coordinator_bench: String,
    pub coordinator_server: String,
    pub memory_budget: Option<MemoryBudget>,
}

#[derive(Debug, Clone)]
pub struct OfflinePlanArgs {
    pub nodes: usize,
    pub model_class: OfflineModelClass,
    pub model_gib: Option<f64>,
    pub usable_ram_gib: f64,
    pub bin_dir: String,
    pub model_path: String,
    pub worker_device: String,
    pub threads: u32,
    pub base_port: u16,
    pub ctx: u32,
    pub slots: u32,
}

/// Allocate `/30` point-to-point USB4 subnets for an N-node daisy chain (`N >= 2`).
pub fn build_daisy_chain_links(
    n_nodes: usize,
    base_third_octet: usize,
) -> Result<Vec<OfflineHopLink>, String> {
    if n_nodes < 2 {
        return Err("daisy chain requires at least 2 nodes".into());
    }
    let mut links = Vec::with_capacity(n_nodes - 1);
    for hop in 0..(n_nodes - 1) {
        let third = base_third_octet + hop;
        links.push(OfflineHopLink {
            hop_index: hop,
            left_node: hop + 1,
            right_node: hop + 2,
            subnet: format!("10.42.{third}.0/30"),
            left_ip: format!("10.42.{third}.1"),
            right_ip: format!("10.42.{third}.2"),
        });
    }
    Ok(links)
}

/// Canonical USB4 endpoint IP for 1-based `node_idx`.
pub fn node_primary_ip(node_idx: usize, links: &[OfflineHopLink]) -> String {
    if node_idx == 1 {
        links[0].left_ip.clone()
    } else {
        links[node_idx - 2].right_ip.clone()
    }
}

/// Build bidirectional static IPv4 routes so every node in a daisy chain reaches all peers.
pub fn build_static_routes(
    n_nodes: usize,
    links: &[OfflineHopLink],
) -> BTreeMap<usize, Vec<String>> {
    let mut routes: BTreeMap<usize, Vec<String>> = (1..=n_nodes).map(|i| (i, Vec::new())).collect();
    for node in 1..=n_nodes {
        let entry = routes.get_mut(&node).unwrap();
        if node < n_nodes {
            let next_right = &links[node - 1].right_ip;
            for link in links.iter().skip(node) {
                entry.push(format!("ip route replace {} via {next_right}", link.subnet));
            }
        }
        if node > 1 {
            let next_left = &links[node - 2].left_ip;
            for link in links.iter().take(node.saturating_sub(2)) {
                entry.push(format!("ip route replace {} via {next_left}", link.subnet));
            }
        }
    }
    routes
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Estimate symmetric `1/N` tensor-parallel per-node RAM footprint.
pub fn check_memory_budget(
    n_nodes: usize,
    model_gib: f64,
    model_class: OfflineModelClass,
    usable_ram_per_node_gib: f64,
    kv_and_scratch_gib: f64,
) -> MemoryBudget {
    let mirrored = model_class.mirrored_overhead_gib();
    let sharded = (model_gib - mirrored).max(0.0);
    let per_node_weights = (sharded / (n_nodes.max(1) as f64)) + mirrored;
    let per_node_total = per_node_weights + kv_and_scratch_gib;
    let headroom = usable_ram_per_node_gib - per_node_total;
    MemoryBudget {
        nodes: n_nodes,
        model_class,
        model_gib: round2(model_gib),
        per_node_weights_gib: round2(per_node_weights),
        per_node_total_gib: round2(per_node_total),
        usable_ram_per_node_gib: round2(usable_ram_per_node_gib),
        headroom_gib: round2(headroom),
        fits: headroom >= 0.5,
    }
}

/// Generate a complete offline 2-to-N USB4 daisy-chain plan (subnets, routes, RPC workers, coordinator).
pub fn generate_offline_plan(args: &OfflinePlanArgs) -> Result<OfflineClusterPlan, String> {
    let links = build_daisy_chain_links(args.nodes, 0)?;
    let static_routes = build_static_routes(args.nodes, &links);
    let mut rpc_endpoints = Vec::with_capacity(args.nodes);
    let mut workers = Vec::with_capacity(args.nodes);

    for node in 1..=args.nodes {
        let ip = node_primary_ip(node, &links);
        let port = args.base_port + (node as u16 - 1);
        let endpoint = format!("{ip}:{port}");
        rpc_endpoints.push(endpoint.clone());
        let env_prefix = if args.worker_device.starts_with("Vulkan") {
            "TARSKI_RPC_PACK=1 TARSKI_RPC_UMA_CPU_ADD=1 GGML_VK_MAX_NODES_PER_SUBMIT=2000"
        } else {
            "TARSKI_RPC_PACK=1"
        };
        let command = format!(
            "{env_prefix} {}/ggml-rpc-server -H {ip} -p {port} -d {} -t {}",
            args.bin_dir, args.worker_device, args.threads
        );
        workers.push(OfflineWorkerCmd {
            node,
            endpoint,
            command,
        });
    }

    let dev_list_cli = (0..args.nodes)
        .map(|i| format!("RPC{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let dev_list_bench = (0..args.nodes)
        .map(|i| format!("RPC{i}"))
        .collect::<Vec<_>>()
        .join("/");
    let rpc_arg = rpc_endpoints.join(",");
    let batch_str = args.model_class.batch_args();
    let fa_bench = if args.model_class.flash_attn() == "on" {
        "1"
    } else {
        "0"
    };

    let coordinator_bench = format!(
        "TARSKI_RPC_PACK=1 {}/llama-bench -m {} --rpc {rpc_arg} -dev {dev_list_bench} -ngl 99 -sm tensor -fa {fa_bench}{batch_str} -t {} -p 512,2048 -n 128 -r 3 -o md",
        args.bin_dir, args.model_path, args.threads
    );
    let coordinator_server = format!(
        "TARSKI_RPC_PACK=1 {}/llama-server -m {} --rpc {rpc_arg} -dev {dev_list_cli} -ngl 99 -sm tensor -fa {}{batch_str} -c {} -np {} -t {} --host 0.0.0.0 --port 8080",
        args.bin_dir,
        args.model_path,
        args.model_class.flash_attn(),
        args.ctx,
        args.slots,
        args.threads
    );

    let memory_budget = args.model_gib.map(|gib| {
        check_memory_budget(args.nodes, gib, args.model_class, args.usable_ram_gib, 1.2)
    });

    Ok(OfflineClusterPlan {
        nodes: args.nodes,
        model_class: args.model_class,
        model_description: args.model_class.description().into(),
        links,
        linux_sysctl_tuning: vec![
            "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo performance > $p/scaling_governor; done".into(),
            "echo 3924000 > /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq  # sustained thermal sweet spot".into(),
            "sysctl -w net.ipv4.ip_forward=1".into(),
            "sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1".into(),
            "sysctl -w net.core.rmem_max=16777216 net.core.wmem_max=16777216".into(),
            "ip link set dev thunderbolt0 mtu 9000  # Linux<->Linux: unlocks rxe0 RoCEv2 MTU 4096 (69 us min RTT); keep 1500 for macOS bridge0".into(),
            "echo 80 > /sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct  # raises Vulkan0 heap from 7.26 -> 11.6 GiB/node (23.3 GiB dual-GPU)".into(),
        ],
        static_routes,
        workers,
        coordinator_bench,
        coordinator_server,
        memory_budget,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_proto::{NodeProfile, NodeRole, RaftRole};

    fn fake_node(byte: u8, name: &str, os: OsKind) -> RaftNodeInfo {
        let mut profile = NodeProfile::detect_local(NodeRole::Worker);
        profile.os = os;
        RaftNodeInfo {
            node_id: NodeId::from_bytes([byte; 32]),
            name: name.into(),
            ctrl_addr: format!("127.0.0.1:{}", 7420 + byte as u16),
            raft_role: RaftRole::Voter,
            profile,
            joined_at_ms: 0,
        }
    }

    #[test]
    fn fabric_plan_selects_peer_aware_mtu_and_daisy_routes() {
        let n1 = fake_node(1, "m6-1", OsKind::TarskiLinux);
        let n2 = fake_node(2, "m6-2", OsKind::TarskiLinux);
        let n3 = fake_node(3, "mac-3", OsKind::MacOs);

        let plan = plan_usb4_fabric(&[n3.clone(), n1.clone(), n2.clone()]);
        assert_eq!(plan.links.len(), 2);
        // Hop 0: Linux <-> Linux => MTU 9000 + rxe0
        assert_eq!(plan.links[0].subnet, "10.42.0.0/30");
        assert_eq!(plan.links[0].mtu, 9000);
        assert!(plan.links[0].rdma_mode.contains("rxe0"));
        // Hop 1: Linux <-> macOS => MTU 1500
        assert_eq!(plan.links[1].subnet, "10.42.1.0/30");
        assert_eq!(plan.links[1].mtu, 1500);
        // 3-node daisy chain generates static routes for ends (node 1 and node 3).
        assert_eq!(plan.static_routes.len(), 2);
    }

    #[test]
    fn parses_apple_nhi_irqs_from_proc_interrupts() {
        let sample = "\
 105:   1204   0   0   GICv3 312 Level  502000000.acio-nhi-txring0
 106:   9821   0   0   GICv3 313 Level  502000000.acio-nhi-rxring0
 107:    512   0   0   GICv3 314 Level  eth0
";
        let irqs = parse_nhi_irqs(sample);
        assert_eq!(irqs.len(), 2);
        assert_eq!(irqs[0].0, 105);
        assert_eq!(irqs[1].0, 106);

        let cmds = build_linux_tune_commands(
            "thunderbolt0",
            "5,6",
            Some(OsKind::TarskiLinux),
            Some(80),
            true,
            sample,
        );
        assert!(
            cmds.iter()
                .any(|c| c.contains("/proc/irq/105/smp_affinity_list"))
        );
        assert!(cmds.iter().any(|c| c.contains("mtu 9000")));
        assert!(cmds.iter().any(|c| c.contains("rdma_rxe")));
        assert!(cmds.iter().any(|c| c.contains("gpu_mem_limit_pct")));
    }

    #[test]
    fn offline_two_and_four_node_daisy_chain_routes() {
        let links2 = build_daisy_chain_links(2, 0).unwrap();
        assert_eq!(links2.len(), 1);
        assert_eq!(links2[0].left_ip, "10.42.0.1");
        assert_eq!(links2[0].right_ip, "10.42.0.2");
        let routes2 = build_static_routes(2, &links2);
        assert!(routes2[&1].is_empty());
        assert!(routes2[&2].is_empty());

        let links4 = build_daisy_chain_links(4, 0).unwrap();
        assert_eq!(links4.len(), 3);
        let routes4 = build_static_routes(4, &links4);
        assert_eq!(
            routes4[&1],
            vec![
                "ip route replace 10.42.1.0/30 via 10.42.0.2",
                "ip route replace 10.42.2.0/30 via 10.42.0.2",
            ]
        );
        assert_eq!(
            routes4[&4],
            vec![
                "ip route replace 10.42.0.0/30 via 10.42.2.1",
                "ip route replace 10.42.1.0/30 via 10.42.2.1",
            ]
        );
    }

    #[test]
    fn offline_memory_budget_and_plan_omit_taskset_and_enable_vulkan_uma() {
        let b2 = check_memory_budget(2, 16.27, OfflineModelClass::Inkling2, 12.0, 1.2);
        assert!(b2.fits);
        let b1 = check_memory_budget(1, 16.27, OfflineModelClass::Inkling2, 12.0, 1.2);
        assert!(!b1.fits);

        let plan = generate_offline_plan(&OfflinePlanArgs {
            nodes: 2,
            model_class: OfflineModelClass::Gemma4,
            model_gib: Some(15.77),
            usable_ram_gib: 12.0,
            bin_dir: "./build/bin".into(),
            model_path: "./model.gguf".into(),
            worker_device: "Vulkan0".into(),
            threads: 9,
            base_port: 50052,
            ctx: 4096,
            slots: 4,
        })
        .unwrap();
        assert!(plan.memory_budget.as_ref().unwrap().fits);
        assert!(plan.workers.iter().all(|w| !w.command.contains("taskset")));
        assert!(
            plan.workers
                .iter()
                .all(|w| w.command.contains("TARSKI_RPC_UMA_CPU_ADD=1"))
        );
        assert!(
            plan.linux_sysctl_tuning
                .iter()
                .any(|c| c.contains("scaling_governor"))
        );
        assert!(
            plan.linux_sysctl_tuning
                .iter()
                .any(|c| c.contains("gpu_mem_limit_pct"))
        );
    }
}
