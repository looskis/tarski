#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;

use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use tarski_proto::{NodeId, NodeTelemetry, StormState};
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
use tarski_proto::{NodeReadinessState, NodeReservationSummary, SandboxTier};

static BOOT_ID: OnceLock<String> = OnceLock::new();
static REPORT_SEQ: AtomicU64 = AtomicU64::new(0);

/// Stable per-daemon-incarnation boot identity (`<kernel_boot_id>:p<pid>-<start_ms>` on Linux,
/// or `boot-<pid>-<start_ms>` elsewhere).
///
/// Changes on BOTH a kernel reboot and a `tarskid` daemon restart so peers immediately detect
/// daemon restarts via `HeartbeatOutcome::RebootDetected`, accept the new `report_seq = 1`, and
/// invalidate any in-memory scheduling promises from the prior daemon incarnation.
pub fn local_boot_id() -> &'static str {
    BOOT_ID
        .get_or_init(|| {
            let incarnation = format!("p{}-{}", std::process::id(), tarski_proto::now_unix_ms());
            #[cfg(target_os = "linux")]
            if let Ok(raw) = std::fs::read_to_string("/proc/sys/kernel/random/boot_id") {
                let trimmed = raw.trim();
                if !trimmed.is_empty() {
                    return format!("{trimmed}:{incarnation}");
                }
            }
            format!("boot-{incarnation}")
        })
        .as_str()
}

pub fn next_report_seq() -> u64 {
    REPORT_SEQ.fetch_add(1, Ordering::Relaxed) + 1
}

pub fn host_cpu_count() -> u32 {
    std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1)
}

/// Available filesystem space in MiB for `path` (used to advertise scratch headroom).
pub fn available_scratch_mib(path: &Path) -> u64 {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
            return 0;
        };
        let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::statvfs(cpath.as_ptr(), &mut st) };
        if rc != 0 {
            return 0;
        }
        let avail_bytes = (st.f_bavail as u128).saturating_mul(st.f_frsize as u128);
        (avail_bytes / (1024 * 1024)) as u64
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        0
    }
}

/// Compute the 4-state physics-aware storm backpressure state (RFC-0001 §6.3).
pub fn compute_storm_state(
    mem_avail_mib: u64,
    psi_mem_some_avg10: f32,
    psi_mem_full_avg10: f32,
    max_temp_c: Option<f32>,
    thermal_pressure: &str,
) -> StormState {
    let temp = max_temp_c.unwrap_or(0.0);
    if temp >= 88.0 || mem_avail_mib < 512 || thermal_pressure == "critical" {
        return StormState::Red;
    }
    if temp >= 83.0
        || psi_mem_full_avg10 > 2.0
        || mem_avail_mib < 1024
        || thermal_pressure == "serious"
    {
        return StormState::Orange;
    }
    if temp >= 78.0
        || psi_mem_some_avg10 >= 5.0
        || mem_avail_mib < 2048
        || thermal_pressure == "fair"
    {
        return StormState::Yellow;
    }
    StormState::Green
}

/// Collect live hardware physics telemetry for the local host (macOS or Linux).
pub fn collect_local_telemetry(node_id: NodeId) -> NodeTelemetry {
    #[cfg(target_os = "macos")]
    {
        macos::collect(node_id)
    }
    #[cfg(target_os = "linux")]
    {
        linux::collect(node_id)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        NodeTelemetry {
            node_id,
            ts_ms: tarski_proto::now_unix_ms(),
            boot_id: local_boot_id().to_string(),
            report_seq: next_report_seq(),
            host_cpus: host_cpu_count(),
            mem_total_mib: 0,
            mem_avail_mib: 0,
            scratch_avail_mib: available_scratch_mib(Path::new(".")),
            psi_mem_some_avg10: 0.0,
            psi_mem_full_avg10: 0.0,
            vram_limit_pct: None,
            vram_budget_mib: 0,
            temp_soc_c: None,
            temp_vrm_c: None,
            temp_nvme_c: None,
            thermal_pressure: "nominal".into(),
            fan_rpm: None,
            cpu_load_1m: 0.0,
            links: Vec::new(),
            storm_state: StormState::Green,
            daemon_rss_kib: current_rss_kib(),
            readiness: NodeReadinessState::Ready,
            reservations: NodeReservationSummary::default(),
            guest_profiles: Vec::new(),
            sandbox_tiers: vec![SandboxTier::TierA],
            services: Vec::new(),
        }
    }
}

/// Best-effort current process resident memory in KiB.
pub fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                return rest.split_whitespace().next()?.parse::<u64>().ok();
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}

/// Parse Linux `/proc/pressure/memory` text into `(some_avg10, full_avg10)`.
pub fn parse_linux_psi(text: &str) -> (f32, f32) {
    let mut some = 0.0f32;
    let mut full = 0.0f32;
    for line in text.lines() {
        for tok in line.split_whitespace() {
            if let Some(val) = tok.strip_prefix("avg10=")
                && let Ok(parsed) = val.parse::<f32>()
            {
                if line.starts_with("some ") {
                    some = parsed;
                } else if line.starts_with("full ") {
                    full = parsed;
                }
            }
        }
    }
    (some, full)
}

/// Parse Linux `/proc/meminfo` text into `(total_mib, avail_mib)`.
pub fn parse_linux_meminfo(text: &str) -> (u64, u64) {
    let mut total_kib = 0u64;
    let mut avail_kib = 0u64;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:")
            && let Some(num) = rest.split_whitespace().next()
        {
            total_kib = num.parse().unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:")
            && let Some(num) = rest.split_whitespace().next()
        {
            avail_kib = num.parse().unwrap_or(0);
        }
    }
    (total_kib / 1024, avail_kib / 1024)
}

/// Parse `drm_aurora` `/sys/devices/platform/soc/580000000.gpu/gpu_memory` text into
/// `(vram_budget_mib, derived_limit_pct)`.
///
/// Prefers `client_limit` (bytes), falling back to `limit` (bytes).
pub fn parse_linux_aurora_gpu_memory(text: &str, mem_total_mib: u64) -> Option<(u64, Option<u8>)> {
    let mut limit_bytes: Option<u64> = None;
    let mut client_limit_bytes: Option<u64> = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else {
            continue;
        };
        let Some(val) = parts.next().and_then(|s| s.parse::<u64>().ok()) else {
            continue;
        };
        match key {
            "client_limit" => client_limit_bytes = Some(val),
            "limit" => limit_bytes = Some(val),
            _ => {}
        }
    }
    let bytes = client_limit_bytes.or(limit_bytes)?;
    if bytes == 0 {
        return None;
    }
    let mib = bytes / (1024 * 1024);
    let pct = mib
        .saturating_mul(100)
        .checked_div(mem_total_mib)
        .map(|p| p.min(100) as u8);
    Some((mib, pct))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storm_state_matches_rfc_thresholds() {
        assert_eq!(
            compute_storm_state(8192, 0.5, 0.0, Some(62.0), "nominal"),
            StormState::Green
        );
        assert_eq!(
            compute_storm_state(1800, 1.0, 0.0, Some(70.0), "nominal"),
            StormState::Yellow
        );
        assert_eq!(
            compute_storm_state(4096, 6.5, 0.0, Some(79.0), "nominal"),
            StormState::Yellow
        );
        assert_eq!(
            compute_storm_state(4096, 8.0, 3.1, Some(84.0), "nominal"),
            StormState::Orange
        );
        assert_eq!(
            compute_storm_state(4096, 0.0, 0.0, Some(88.5), "nominal"),
            StormState::Red
        );
        assert_eq!(
            compute_storm_state(400, 0.0, 0.0, Some(50.0), "nominal"),
            StormState::Red
        );
        assert_eq!(
            compute_storm_state(8192, 0.0, 0.0, None, "serious"),
            StormState::Orange
        );
    }

    #[test]
    fn linux_parsers_and_local_collector_work() {
        let psi = "some avg10=4.25 avg60=1.00 avg300=0.50 total=123\nfull avg10=0.75 avg60=0.20 avg300=0.10 total=45\n";
        assert_eq!(parse_linux_psi(psi), (4.25, 0.75));

        let mem = "MemTotal:       16384000 kB\nMemFree:         2048000 kB\nMemAvailable:   12288000 kB\n";
        assert_eq!(parse_linux_meminfo(mem), (16000, 12000));

        let aurora_gpu = "limit 13706850304\nclient_limit 13217319936\nheld_limit 7832485888\n";
        assert_eq!(
            parse_linux_aurora_gpu_memory(aurora_gpu, 14939),
            Some((12605, Some(84)))
        );
        assert_eq!(
            parse_linux_aurora_gpu_memory("limit 10737418240\n", 16000),
            Some((10240, Some(64)))
        );

        let t = collect_local_telemetry(NodeId::from_bytes([0x01; 32]));
        assert!(t.mem_total_mib > 0, "expected real host mem_total_mib > 0");
        assert!(t.ts_ms > 0);
        let pid_marker = format!("p{}-", std::process::id());
        assert!(
            t.boot_id.contains(&pid_marker),
            "boot_id must include per-daemon incarnation marker '{pid_marker}': {}",
            t.boot_id
        );
        assert_eq!(t.boot_id, local_boot_id());
    }
}
