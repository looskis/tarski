use std::fs;
use std::path::Path;

use tarski_proto::{
    LinkKind, LinkTelemetry, NodeId, NodeReadinessState, NodeReservationSummary, NodeTelemetry,
    SandboxTier, now_unix_ms,
};

use crate::{
    available_scratch_mib, compute_storm_state, current_rss_kib, host_cpu_count, local_boot_id,
    next_report_seq, parse_linux_aurora_gpu_memory, parse_linux_meminfo, parse_linux_psi,
};

fn read_u64(path: &Path) -> Option<u64> {
    fs::read_to_string(path).ok()?.trim().parse::<u64>().ok()
}

fn read_gpu_mem_limit_pct() -> Option<u8> {
    let p = Path::new("/sys/devices/platform/soc/580000000.gpu/gpu_mem_limit_pct");
    fs::read_to_string(p).ok()?.trim().parse::<u8>().ok()
}

fn read_aurora_gpu_memory(mem_total_mib: u64) -> Option<(u64, Option<u8>)> {
    let text = fs::read_to_string("/sys/devices/platform/soc/580000000.gpu/gpu_memory").ok()?;
    parse_linux_aurora_gpu_memory(&text, mem_total_mib)
}

fn read_load_1m() -> f32 {
    fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse::<f32>().ok())
        .unwrap_or(0.0)
}

fn read_thermals_and_fan() -> (Option<f32>, Option<f32>, Option<f32>, Option<u32>) {
    let mut temp_soc: Option<f32> = None;
    let mut temp_vrm: Option<f32> = None;
    let mut temp_nvme: Option<f32> = None;
    let mut fan_rpm: Option<u32> = None;

    if let Ok(entries) = fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let dir = entry.path();
            let name = fs::read_to_string(dir.join("name"))
                .unwrap_or_default()
                .trim()
                .to_lowercase();
            if fan_rpm.is_none()
                && let Some(rpm) = read_u64(&dir.join("fan1_input"))
            {
                fan_rpm = Some(rpm as u32);
            }
            if let Ok(files) = fs::read_dir(&dir) {
                for f in files.flatten() {
                    let fname = f.file_name().to_string_lossy().into_owned();
                    if fname.starts_with("temp") && fname.ends_with("_input") {
                        let Some(milli) = read_u64(&f.path()) else {
                            continue;
                        };
                        let c = (milli as f32) / 1000.0;
                        if !(0.0..150.0).contains(&c) {
                            continue;
                        }
                        let label_path = dir.join(fname.replace("_input", "_label"));
                        let label = fs::read_to_string(label_path)
                            .unwrap_or_default()
                            .to_lowercase();
                        if name.contains("nvme") || label.contains("nvme") {
                            temp_nvme = Some(temp_nvme.map_or(c, |prev| prev.max(c)));
                        } else if label.contains("vrm") || label.contains("tvdp") {
                            temp_vrm = Some(temp_vrm.map_or(c, |prev| prev.max(c)));
                        } else {
                            temp_soc = Some(temp_soc.map_or(c, |prev| prev.max(c)));
                        }
                    }
                }
            }
        }
    }

    // Fallback to /sys/class/thermal if hwmon had no SoC sensor.
    if temp_soc.is_none()
        && let Ok(entries) = fs::read_dir("/sys/class/thermal")
    {
        for entry in entries.flatten() {
            let dir = entry.path();
            if let Some(milli) = read_u64(&dir.join("temp")) {
                let c = (milli as f32) / 1000.0;
                if (0.0..150.0).contains(&c) {
                    temp_soc = Some(temp_soc.map_or(c, |prev| prev.max(c)));
                }
            }
        }
    }

    (temp_soc, temp_vrm, temp_nvme, fan_rpm)
}

fn find_rdma_device_for_netdev(iface: &str) -> Option<String> {
    let entries = fs::read_dir("/sys/class/infiniband").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.starts_with("rxe") || name.starts_with("siw") {
            let parent = entry.path().join("parent");
            if let Ok(p) = fs::read_to_string(parent)
                && p.trim() == iface
            {
                return Some(name);
            }
        }
    }
    None
}

fn collect_links() -> Vec<LinkTelemetry> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/net") else {
        return out;
    };
    for entry in entries.flatten() {
        let iface = entry.file_name().to_string_lossy().into_owned();
        if iface == "lo" {
            continue;
        }
        let dir = entry.path();
        let kind = if iface.starts_with("thunderbolt") {
            LinkKind::Usb4
        } else if iface.starts_with("en") || iface.starts_with("eth") {
            LinkKind::Lan
        } else if iface.starts_with("wg") {
            LinkKind::WireGuard
        } else {
            LinkKind::Unknown
        };
        if kind == LinkKind::Unknown {
            continue;
        }
        let operstate = fs::read_to_string(dir.join("operstate"))
            .unwrap_or_default()
            .trim()
            .to_string();
        let link_up = operstate == "up" || operstate == "unknown";
        let mtu = read_u64(&dir.join("mtu")).unwrap_or(1500) as u32;
        let speed_mbps = read_u64(&dir.join("speed")).filter(|&s| s > 0 && s < 1_000_000);
        let stats = dir.join("statistics");
        out.push(LinkTelemetry {
            rdma_device: find_rdma_device_for_netdev(&iface),
            iface,
            kind,
            ip: None,
            mtu,
            link_up,
            speed_mbps,
            rx_bytes: read_u64(&stats.join("rx_bytes")).unwrap_or(0),
            tx_bytes: read_u64(&stats.join("tx_bytes")).unwrap_or(0),
            rx_errors: read_u64(&stats.join("rx_errors")).unwrap_or(0),
            rx_drops: read_u64(&stats.join("rx_dropped")).unwrap_or(0),
        });
    }
    out.sort_by(|a, b| a.iface.cmp(&b.iface));
    out
}

pub fn collect(node_id: NodeId) -> NodeTelemetry {
    let mem_text = fs::read_to_string("/proc/meminfo").unwrap_or_default();
    let (mem_total_mib, mem_avail_mib) = parse_linux_meminfo(&mem_text);
    let psi_text = fs::read_to_string("/proc/pressure/memory").unwrap_or_default();
    let (psi_some, psi_full) = parse_linux_psi(&psi_text);
    let (vram_budget_mib, vram_limit_pct) = if let Some(pct) = read_gpu_mem_limit_pct() {
        ((mem_total_mib * pct as u64) / 100, Some(pct))
    } else if let Some((mib, pct)) = read_aurora_gpu_memory(mem_total_mib) {
        (mib, pct)
    } else {
        ((mem_total_mib * 50) / 100, None)
    };
    let (temp_soc_c, temp_vrm_c, temp_nvme_c, fan_rpm) = read_thermals_and_fan();
    let max_temp = [temp_soc_c, temp_vrm_c]
        .into_iter()
        .flatten()
        .reduce(f32::max);
    let pressure = match max_temp {
        Some(t) if t >= 88.0 => "critical",
        Some(t) if t >= 83.0 => "serious",
        Some(t) if t >= 78.0 => "fair",
        _ => "nominal",
    }
    .to_string();
    let storm_state = compute_storm_state(mem_avail_mib, psi_some, psi_full, max_temp, &pressure);

    NodeTelemetry {
        node_id,
        ts_ms: now_unix_ms(),
        boot_id: local_boot_id().to_string(),
        report_seq: next_report_seq(),
        host_cpus: host_cpu_count(),
        mem_total_mib,
        mem_avail_mib,
        scratch_avail_mib: available_scratch_mib(Path::new("/var/lib/tarski"))
            .max(available_scratch_mib(Path::new("/"))),
        psi_mem_some_avg10: psi_some,
        psi_mem_full_avg10: psi_full,
        vram_limit_pct,
        vram_budget_mib,
        temp_soc_c,
        temp_vrm_c,
        temp_nvme_c,
        thermal_pressure: pressure,
        fan_rpm,
        cpu_load_1m: read_load_1m(),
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
