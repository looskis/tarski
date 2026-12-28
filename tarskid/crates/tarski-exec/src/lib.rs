pub mod backend;
#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
pub mod microvm;
pub mod reservation;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static EXEC_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

use tarski_proto::{
    ArchKind, ExecRequest, ExecResult, FailureClass, GuestProfileSpec, NodeId, OsKind, SandboxTier,
};
use thiserror::Error;

pub use backend::{BackendFuture, GuestSupervisorBackend};
pub use microvm::{CloudHypervisorBackend, MicroVmBackend, MicroVmSpec};
pub use reservation::{
    ActiveReservationSnapshot, DEFAULT_HOST_LOCK_PATH, HostCapacityConfig, HostLockGuard,
    HostLockMode, HostReservationTable,
};

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("empty command")]
    EmptyCommand,
    #[error("sandbox tier {0:?} unavailable on this host: {1}")]
    SandboxUnavailable(SandboxTier, String),
    #[error("execution failed: {0}")]
    Failed(String),
}

/// Local sandboxed execution runner (`tarski-execd`, RFC-0001 §6.2).
#[derive(Clone)]
pub struct ExecRunner {
    node_id: NodeId,
    scratch_root: PathBuf,
}

impl ExecRunner {
    pub fn new(node_id: NodeId, data_dir: &Path) -> Result<Self, ExecError> {
        let scratch_root = data_dir.join("exec_tmp");
        std::fs::create_dir_all(&scratch_root)?;
        Ok(Self {
            node_id,
            scratch_root,
        })
    }

    /// Detect which sandbox tiers are supported on this host.
    pub fn supported_tiers(&self) -> Vec<SandboxTier> {
        let mut tiers = vec![SandboxTier::TierA];
        if CloudHypervisorBackend::default().is_available() {
            tiers.push(SandboxTier::TierB);
        }
        tiers
    }

    /// Advertise guest profiles negotiated on this host based on available sandbox backends.
    pub fn advertised_profiles(
        &self,
        host_cpus: u32,
        allocatable_mem_mib: u64,
        scratch_mib: u64,
    ) -> Vec<GuestProfileSpec> {
        let os = if cfg!(target_os = "macos") {
            OsKind::MacOs
        } else {
            OsKind::TarskiLinux
        };
        let arch = if cfg!(target_arch = "aarch64") {
            ArchKind::Aarch64
        } else {
            ArchKind::X86_64
        };
        let mut profiles = Vec::new();
        if CloudHypervisorBackend::default().is_available() {
            profiles.push(GuestProfileSpec::cloud_hypervisor_default(
                host_cpus,
                allocatable_mem_mib,
                scratch_mib,
                os,
                arch,
            ));
        }
        profiles
    }

    /// Execute `req` inside the requested sandbox tier rooted at `workdir`.
    pub async fn run(&self, req: &ExecRequest, workdir: &Path) -> Result<ExecResult, ExecError> {
        if req.command.is_empty() {
            return Err(ExecError::EmptyCommand);
        }
        std::fs::create_dir_all(workdir)?;
        let seq = EXEC_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let job_tmp = self
            .scratch_root
            .join(format!("job_{}_{seq}", tarski_proto::now_unix_ms()));
        std::fs::create_dir_all(&job_tmp)?;

        if req.sandbox == SandboxTier::TierB {
            let vmm = CloudHypervisorBackend::default();
            if let Err(reason) = vmm.availability_reason() {
                let _ = std::fs::remove_dir_all(&job_tmp);
                return Err(ExecError::SandboxUnavailable(
                    SandboxTier::TierB,
                    format!("{reason} (use TierA or schedule onto a KVM Linux peer)"),
                ));
            }
        }

        let start = Instant::now();
        let timeout = Duration::from_secs(req.timeout_secs.clamp(1, 3600));

        #[cfg(target_os = "macos")]
        let outcome = macos::run_seatbelt(req, workdir, &job_tmp, timeout).await;

        #[cfg(target_os = "linux")]
        let outcome = if req.sandbox == SandboxTier::TierB {
            CloudHypervisorBackend::default()
                .run_exec(req, workdir, &job_tmp, timeout)
                .await
        } else {
            linux::run_linux_sandbox(req, workdir, &job_tmp, timeout).await
        };

        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        let outcome = run_basic(req, workdir, &job_tmp, timeout).await;

        let _ = std::fs::remove_dir_all(&job_tmp);
        let (sandbox_used, exit_code, stdout, stderr, timed_out) = outcome?;

        let failure_class = if timed_out {
            Some(FailureClass::Timeout)
        } else if exit_code != 0 {
            Some(FailureClass::TaskFailed)
        } else {
            None
        };

        Ok(ExecResult {
            executed_on: self.node_id,
            sandbox_used,
            exit_code,
            stdout,
            stderr,
            elapsed_ms: start.elapsed().as_millis() as u64,
            timed_out,
            output_snap_id: None,
            committed_outputs: Vec::new(),
            failure_class,
        })
    }
}

/// Generate per-tenant Linux `nftables` egress policy rules blocking internal USB4 `/30` subnets
/// (`10.42.0.0/16`) and all `tarskid` / `ggml-rpc` cluster ports (RFC-0001 §6.2).
pub fn build_nftables_egress_policy(veth_iface: &str, egress_allow: &[String]) -> String {
    let mut out = format!(
        "table inet tarski_sandbox {{\n\
         \tchain forward_{veth_iface} {{\n\
         \t\ttype filter hook forward priority 0; policy drop;\n\
         \t\tiifname \"{veth_iface}\" ip daddr 10.42.0.0/16 drop\n\
         \t\tiifname \"{veth_iface}\" tcp dport {{ 7420, 7421, 50052-50099 }} drop\n\
         \t\tiifname \"{veth_iface}\" udp dport {{ 7420 }} drop\n\
         \t\tct state established,related accept\n"
    );
    for dest in egress_allow {
        if let Some((host, port)) = dest.rsplit_once(':')
            && let Ok(p) = port.parse::<u16>()
        {
            out.push_str(&format!(
                "\t\t# allow {host}:{p} via resolved IP set\n\
                 \t\tiifname \"{veth_iface}\" tcp dport {p} accept\n"
            ));
        }
    }
    out.push_str("\t}\n}\n");
    out
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
async fn run_basic(
    req: &ExecRequest,
    workdir: &Path,
    job_tmp: &Path,
    timeout: Duration,
) -> Result<(String, i32, String, String, bool), ExecError> {
    let mut cmd = tokio::process::Command::new(&req.command[0]);
    cmd.args(&req.command[1..])
        .current_dir(workdir)
        .env("TMPDIR", job_tmp)
        .kill_on_drop(true);
    for (k, v) in &req.env {
        cmd.env(k, v);
    }
    collect_with_timeout(cmd, timeout, "basic").await
}

pub(crate) async fn collect_with_timeout(
    mut cmd: tokio::process::Command,
    timeout: Duration,
    sandbox_label: &str,
) -> Result<(String, i32, String, String, bool), ExecError> {
    cmd.stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);
    let child = cmd.spawn()?;
    let wait_fut = async {
        let out = child.wait_with_output().await?;
        Ok::<_, std::io::Error>(out)
    };
    match tokio::time::timeout(timeout, wait_fut).await {
        Ok(Ok(out)) => Ok((
            sandbox_label.to_string(),
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
            false,
        )),
        Ok(Err(e)) => Err(ExecError::Io(e)),
        Err(_) => Ok((
            sandbox_label.to_string(),
            124,
            String::new(),
            format!("execution timed out after {}s", timeout.as_secs()),
            true,
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_proto::{PriorityClass, TenantId};

    #[tokio::test]
    async fn sandbox_allows_workspace_writes_and_blocks_outside_escape() {
        let dir = tempfile::tempdir().unwrap();
        let ws = dir.path().join("ws_live");
        let outside = dir.path().join("outside_secret.txt");
        std::fs::create_dir_all(&ws).unwrap();

        let runner = ExecRunner::new(NodeId::from_bytes([7; 32]), dir.path()).unwrap();

        // 1. Writing inside workspace succeeds cleanly.
        let ok_req = ExecRequest {
            contract_version: tarski_proto::EXEC_CONTRACT_VERSION,
            tenant_id: TenantId::new(),
            job_id: None,
            attempt: None,
            workspace_id: None,
            command: vec![
                "/bin/sh".into(),
                "-c".into(),
                "echo hello_tarski > result.txt && cat result.txt".into(),
            ],
            sandbox: SandboxTier::TierA,
            priority: PriorityClass::P1ForegroundAgent,
            egress_allow: Vec::new(),
            timeout_secs: 10,
            memory_max_mib: 512,
            resources: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
            env: Vec::new(),
        };
        let res = runner.run(&ok_req, &ws).await.unwrap();
        assert_eq!(res.exit_code, 0, "stderr: {}", res.stderr);
        assert_eq!(res.stdout.trim(), "hello_tarski");
        assert!(ws.join("result.txt").exists());

        // 2. Attempting to write outside the CoW workspace MUST fail inside Seatbelt / Landlock!
        let escape_req = ExecRequest {
            command: vec![
                "/bin/sh".into(),
                "-c".into(),
                format!("echo pwned > '{}'", outside.display()),
            ],
            ..ok_req
        };
        let esc = runner.run(&escape_req, &ws).await.unwrap();
        assert_ne!(
            esc.exit_code, 0,
            "sandbox must block writes outside workspace (used={}, stdout={}, stderr={})",
            esc.sandbox_used, esc.stdout, esc.stderr
        );
        assert!(!outside.exists());
    }

    #[test]
    fn nftables_policy_blocks_usb4_and_cluster_ports() {
        let rules = build_nftables_egress_policy("veth_t1", &["github.com:443".into()]);
        assert!(rules.contains("10.42.0.0/16 drop"));
        assert!(rules.contains("7420, 7421, 50052-50099"));
        assert!(rules.contains("tcp dport 443 accept"));
    }
}
