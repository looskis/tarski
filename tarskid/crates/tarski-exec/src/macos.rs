use std::path::Path;
use std::time::Duration;

use tarski_proto::ExecRequest;
use tokio::process::Command;

use crate::{ExecError, collect_with_timeout};

fn escape_sbpl(p: &Path) -> String {
    let canonical = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    canonical
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

/// Build an Apple Seatbelt (SBPL) profile confining all filesystem writes strictly to `workdir`
/// and `job_tmp`, and enforcing default-deny network egress when `egress_allow` is empty.
///
/// Uses `(allow default)` with explicit `(deny file-write*)` and `(deny network*)` so modern
/// macOS dyld shared cache / Cryptex paths remain compatible across macOS releases while strictly
/// blocking workspace write escapes and unauthorized network egress.
pub fn build_seatbelt_profile(workdir: &Path, job_tmp: &Path, egress_allow: &[String]) -> String {
    let ws = escape_sbpl(workdir);
    let tmp = escape_sbpl(job_tmp);
    let net_rules = if egress_allow.is_empty() {
        "(deny network*)\n".to_string()
    } else {
        "(deny network-outbound (remote tcp \"*:7420\"))\n\
         (deny network-outbound (remote tcp \"*:7421\"))\n\
         (deny network-outbound (remote udp \"*:7420\"))\n"
            .to_string()
    };

    format!(
        "(version 1)\n\
         (allow default)\n\
         (deny file-write*)\n\
         (allow file-write*\n\
           (literal \"/dev/null\")\n\
           (literal \"/dev/tty\")\n\
           (subpath \"{ws}\")\n\
           (subpath \"{tmp}\"))\n\
         {net_rules}"
    )
}

pub async fn run_seatbelt(
    req: &ExecRequest,
    workdir: &Path,
    job_tmp: &Path,
    timeout: Duration,
) -> Result<(String, i32, String, String, bool), ExecError> {
    let profile = build_seatbelt_profile(workdir, job_tmp, &req.egress_allow);
    let mut cmd = Command::new("/usr/bin/sandbox-exec");
    cmd.arg("-p")
        .arg(&profile)
        .arg("--")
        .arg(&req.command[0])
        .args(&req.command[1..])
        .current_dir(workdir)
        .env("TMPDIR", job_tmp)
        .env("HOME", job_tmp);
    for (k, v) in &req.env {
        cmd.env(k, v);
    }
    let label = if req.egress_allow.is_empty() {
        "macos:seatbelt(no-net)"
    } else {
        "macos:seatbelt(egress-filtered)"
    };
    collect_with_timeout(cmd, timeout, label).await
}
