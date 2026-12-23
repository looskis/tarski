/// Best-effort current process resident memory in KiB (used by `tarski status` to monitor the
/// `< 50 MiB` RFC-0001 idle RSS budget).
pub fn current_rss_kib() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:") {
                let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
                return Some(kib);
            }
        }
        None
    }

    #[cfg(target_os = "macos")]
    {
        // Use `ps -o rss= -p <pid>` to avoid unsafe Mach FFI while reporting exact live RSS KiB.
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        String::from_utf8_lossy(&out.stdout).trim().parse::<u64>().ok()
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        None
    }
}
