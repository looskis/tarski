use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

use tarski_proto::{
    LinkKind, LinkTelemetry, NodeId, NodeReadinessState, NodeReservationSummary, NodeTelemetry,
    SandboxTier, now_unix_ms,
};

use crate::{
    available_scratch_mib, compute_storm_state, current_rss_kib, host_cpu_count, local_boot_id,
    next_report_seq,
};

static TOTAL_MEM_MIB: OnceLock<u64> = OnceLock::new();

fn run_cmd(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn total_mem_mib() -> u64 {
    *TOTAL_MEM_MIB.get_or_init(|| {
        run_cmd("sysctl", &["-n", "hw.memsize"])
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(16384)
    })
}

fn avail_mem_mib() -> u64 {
    let Some(text) = run_cmd("vm_stat", &[]) else {
        return total_mem_mib() / 2;
    };
    let mut page_size = 16384u64;
    let mut free_pages = 0u64;
    let mut inactive_pages = 0u64;
    let mut speculative_pages = 0u64;
    let mut purgeable_pages = 0u64;

    for line in text.lines() {
        if let Some(idx) = line.find("page size of ") {
            let rest = &line[idx + "page size of ".len()..];
            if let Some(num) = rest.split_whitespace().next()
                && let Ok(ps) = num.parse::<u64>()
            {
                page_size = ps;
            }
            continue;
        }
        let parse_val = |prefix: &str| -> Option<u64> {
            line.strip_prefix(prefix)?
                .trim()
                .trim_end_matches('.')
                .parse::<u64>()
                .ok()
        };
        if let Some(v) = parse_val("Pages free:") {
            free_pages = v;
        } else if let Some(v) = parse_val("Pages inactive:") {
            inactive_pages = v;
        } else if let Some(v) = parse_val("Pages speculative:") {
            speculative_pages = v;
        } else if let Some(v) = parse_val("Pages purgeable:") {
            purgeable_pages = v;
        }
    }

    let avail_bytes = (free_pages + inactive_pages + speculative_pages + purgeable_pages)
        .saturating_mul(page_size);
    avail_bytes / (1024 * 1024)
}

fn cpu_load_1m() -> f32 {
    let Some(text) = run_cmd("sysctl", &["-n", "vm.loadavg"]) else {
        return 0.0;
    };
    text.trim()
        .trim_matches(|c| c == '{' || c == '}')
        .split_whitespace()
        .next()
        .and_then(|s| s.parse::<f32>().ok())
        .unwrap_or(0.0)
}

fn thermal_pressure() -> String {
    if let Some(text) = run_cmd("pmset", &["-g", "therm"]) {
        for line in text.lines() {
            if line.contains("CPU_Speed_Limit")
                && let Some(val) = line.split('=').nth(1)
                && let Ok(limit) = val.trim().parse::<u32>()
            {
                if limit <= 50 {
                    return "critical".into();
                } else if limit <= 75 {
                    return "serious".into();
                } else if limit < 100 {
                    return "fair".into();
                }
            }
        }
    }
    "nominal".into()
}

fn collect_links() -> Vec<LinkTelemetry> {
    let mut by_iface: BTreeMap<String, LinkTelemetry> = BTreeMap::new();

    // Parse `netstat -ibn` for active interfaces, MTU, IPv4, and RX/TX byte & error counters.
    if let Some(text) = run_cmd("netstat", &["-ibn"]) {
        for line in text.lines().skip(1) {
            let cols: Vec<&str> = line.split_whitespace().collect();
            if cols.len() < 11 {
                continue;
            }
            let iface = cols[0].trim_end_matches('*').to_string();
            if iface.starts_with("lo")
                || iface.starts_with("gif")
                || iface.starts_with("stf")
                || iface.starts_with("awdl")
                || iface.starts_with("llw")
                || iface.starts_with("anpi")
                || iface.starts_with("ap")
            {
                continue;
            }
            let mtu = cols[1].parse::<u32>().unwrap_or(1500);
            let kind = if iface.starts_with("bridge") {
                LinkKind::Usb4
            } else if iface.starts_with("en") {
                LinkKind::Lan
            } else if iface.starts_with("utun") {
                LinkKind::WireGuard
            } else {
                LinkKind::Unknown
            };
            let entry = by_iface
                .entry(iface.clone())
                .or_insert_with(|| LinkTelemetry {
                    iface,
                    kind,
                    ip: None,
                    mtu,
                    link_up: !cols[0].ends_with('*'),
                    speed_mbps: if kind == LinkKind::Usb4 {
                        Some(40_000)
                    } else {
                        None
                    },
                    rdma_device: None,
                    rx_bytes: 0,
                    tx_bytes: 0,
                    rx_errors: 0,
                    rx_drops: 0,
                });
            if cols[2].starts_with("<Link#") {
                // Standard macOS `netstat -ibn` link row columns:
                // Name Mtu Network Address Ipkts Ierrs Ibytes Opkts Oerrs Obytes Coll
                if cols.len() >= 10 {
                    entry.rx_errors = cols[5].parse().unwrap_or(entry.rx_errors);
                    entry.rx_bytes = cols[6].parse().unwrap_or(entry.rx_bytes);
                    entry.tx_bytes = cols[9].parse().unwrap_or(entry.tx_bytes);
                }
            } else if cols[3].contains('.') && entry.ip.is_none() {
                entry.ip = Some(cols[3].to_string());
                entry.link_up = true;
            }
        }
    }

    by_iface
        .into_values()
        .filter(|l| l.ip.is_some() || (l.kind == LinkKind::Usb4 && l.link_up))
        .collect()
}

pub fn collect(node_id: NodeId) -> NodeTelemetry {
    let mem_total_mib = total_mem_mib();
    let mem_avail_mib = avail_mem_mib();
    // Apple Silicon unified memory allows ~75% Metal wired working set by default.
    let vram_budget_mib = (mem_total_mib * 75) / 100;
    let pressure = thermal_pressure();
    let storm_state = compute_storm_state(mem_avail_mib, 0.0, 0.0, None, &pressure);

    NodeTelemetry {
        node_id,
        ts_ms: now_unix_ms(),
        boot_id: local_boot_id().to_string(),
        report_seq: next_report_seq(),
        host_cpus: host_cpu_count(),
        mem_total_mib,
        mem_avail_mib,
        scratch_avail_mib: available_scratch_mib(Path::new("/")),
        psi_mem_some_avg10: 0.0,
        psi_mem_full_avg10: 0.0,
        vram_limit_pct: Some(75),
        vram_budget_mib,
        temp_soc_c: None,
        temp_vrm_c: None,
        temp_nvme_c: None,
        thermal_pressure: pressure,
        fan_rpm: None,
        cpu_load_1m: cpu_load_1m(),
        links: collect_links(),
        storm_state,
        daemon_rss_kib: current_rss_kib(),
        readiness: NodeReadinessState::Ready,
        reservations: NodeReservationSummary::default(),
        guest_profiles: Vec::new(),
        sandbox_tiers: vec![SandboxTier::TierA],
        services: Vec::new(),
    }
}
