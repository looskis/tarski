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
                routes.push(format!("ip route replace {} via {}", link.subnet, next_right));
            }
        }
        // Backward hops to the left.
        if idx >= 2 {
            let next_left = &links[idx - 1].left_ip;
            for link in links.iter().take(idx - 1) {
                routes.push(format!("ip route replace {} via {}", link.subnet, next_left));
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
    cmds.push("sysctl -w net.core.busy_poll=50 net.core.busy_read=50 net.ipv4.tcp_low_latency=1".into());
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
        assert!(cmds.iter().any(|c| c.contains("/proc/irq/105/smp_affinity_list")));
        assert!(cmds.iter().any(|c| c.contains("mtu 9000")));
        assert!(cmds.iter().any(|c| c.contains("rdma_rxe")));
        assert!(cmds.iter().any(|c| c.contains("gpu_mem_limit_pct")));
    }
}
