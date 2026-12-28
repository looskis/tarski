use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use std::time::Duration;

#[cfg(target_os = "linux")]
use tarski_proto::ExecRequest;
use tarski_proto::SandboxTier;

#[cfg(target_os = "linux")]
use crate::{ExecError, collect_with_timeout};

/// Parameters for launching an isolated Tier B KVM or Apple `Virtualization.framework` microVM.
#[derive(Debug, Clone)]
pub struct MicroVmSpec {
    pub kernel_path: PathBuf,
    pub initramfs_path: Option<PathBuf>,
    pub rootfs_path: Option<PathBuf>,
    pub workspace_virtiofs_sock: PathBuf,
    pub vcpus: u32,
    pub memory_mib: u64,
    pub cmdline: String,
}

/// Pluggable Tier B microVM backend trait (RFC-0001 §6.2 & §12 Decision #3).
///
/// Initially implemented via `CloudHypervisorBackend` (`aarch64` / `x86_64` Linux KVM + native
/// `virtio-fs`), while keeping a clean seam to plug in a purpose-built Rust KVM VMM later.
pub trait MicroVmBackend: Send + Sync {
    fn name(&self) -> &'static str;
    fn sandbox_tier(&self) -> SandboxTier {
        SandboxTier::TierB
    }
    fn is_available(&self) -> bool;
    fn build_launch_args(&self, spec: &MicroVmSpec) -> Vec<String>;
}

#[derive(Debug, Clone)]
pub struct CloudHypervisorBackend {
    pub binary: String,
    pub virtiofsd_binary: String,
    pub vm_dir: PathBuf,
}

impl Default for CloudHypervisorBackend {
    fn default() -> Self {
        let binary = std::env::var("TARSKI_CLOUD_HYPERVISOR_BIN")
            .unwrap_or_else(|_| "cloud-hypervisor".to_string());
        let virtiofsd_binary = std::env::var("TARSKI_VIRTIOFSD_BIN").unwrap_or_else(|_| {
            for candidate in ["/usr/lib/virtiofsd", "/usr/libexec/virtiofsd", "virtiofsd"] {
                if Path::new(candidate).is_file() {
                    return candidate.to_string();
                }
            }
            "virtiofsd".to_string()
        });
        let vm_dir = PathBuf::from(
            std::env::var("TARSKI_VM_DIR").unwrap_or_else(|_| "/var/lib/tarski/vm".to_string()),
        );
        Self {
            binary,
            virtiofsd_binary,
            vm_dir,
        }
    }
}

impl CloudHypervisorBackend {
    pub fn resolve_assets(&self) -> Option<(PathBuf, Option<PathBuf>, Option<PathBuf>)> {
        let kernel = self.vm_dir.join("Image");
        if !kernel.is_file() {
            return None;
        }
        let initramfs = {
            let p = self.vm_dir.join("initramfs.cpio.gz");
            p.is_file().then_some(p)
        };
        let rootfs = ["rootfs.erofs", "rootfs.img"]
            .iter()
            .map(|name| self.vm_dir.join(name))
            .find(|p| p.is_file());
        if initramfs.is_none() && rootfs.is_none() {
            return None;
        }
        Some((kernel, initramfs, rootfs))
    }

    pub fn availability_reason(&self) -> Result<(), String> {
        if !cfg!(target_os = "linux") {
            return Err("Tier B KVM microVMs require a Linux host with /dev/kvm".into());
        }
        if !Path::new("/dev/kvm").exists() {
            return Err("/dev/kvm not present on this host".into());
        }
        let ch_ok = std::process::Command::new(&self.binary)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !ch_ok {
            return Err(format!(
                "'{}' binary not found or not executable",
                self.binary
            ));
        }
        let fs_ok = std::process::Command::new(&self.virtiofsd_binary)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !fs_ok {
            return Err(format!(
                "'{}' binary not found or not executable",
                self.virtiofsd_binary
            ));
        }
        if self.resolve_assets().is_none() {
            return Err(format!(
                "missing guest kernel Image + initramfs.cpio.gz/rootfs under {}",
                self.vm_dir.display()
            ));
        }
        Ok(())
    }

    #[cfg(target_os = "linux")]
    pub async fn run_exec(
        &self,
        req: &ExecRequest,
        workdir: &Path,
        job_tmp: &Path,
        timeout: Duration,
    ) -> Result<(String, i32, String, String, bool), ExecError> {
        let (kernel_path, initramfs_path, rootfs_path) =
            self.resolve_assets().ok_or_else(|| {
                ExecError::SandboxUnavailable(
                    SandboxTier::TierB,
                    format!("guest VM assets missing in {}", self.vm_dir.display()),
                )
            })?;

        let ws_owned = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
        let run_script = ws_owned.join(".tarski-vm-run.sh");
        let stdout_file = ws_owned.join(".tarski-vm-stdout");
        let stderr_file = ws_owned.join(".tarski-vm-stderr");
        let exit_file = ws_owned.join(".tarski-vm-exit");

        for p in [&run_script, &stdout_file, &stderr_file, &exit_file] {
            let _ = std::fs::remove_file(p);
        }

        std::fs::write(
            &run_script,
            build_guest_runner_script(&req.command, &req.env),
        )?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&run_script, std::fs::Permissions::from_mode(0o755));
        }

        let sock_path = job_tmp.join("virtiofs.sock");
        let _ = std::fs::remove_file(&sock_path);

        let mut fs_child = tokio::process::Command::new(&self.virtiofsd_binary)
            .arg("--socket-path")
            .arg(&sock_path)
            .arg("--shared-dir")
            .arg(&ws_owned)
            .args(["--sandbox", "none", "--cache", "never"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| ExecError::Failed(format!("failed to start virtiofsd: {e}")))?;

        let mut sock_ready = false;
        for _ in 0..60 {
            if sock_path.exists() {
                sock_ready = true;
                break;
            }
            if let Ok(Some(st)) = fs_child.try_wait() {
                let _ = cleanup_vm_files(&[&run_script, &stdout_file, &stderr_file, &exit_file]);
                return Err(ExecError::Failed(format!(
                    "virtiofsd exited early with status {st}"
                )));
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        if !sock_ready {
            let _ = fs_child.kill().await;
            let _ = cleanup_vm_files(&[&run_script, &stdout_file, &stderr_file, &exit_file]);
            return Err(ExecError::Failed(
                "timed out waiting for virtiofsd socket".into(),
            ));
        }

        let cmdline = if rootfs_path.is_some() && initramfs_path.is_none() {
            "console=ttyAMA0 root=/dev/vda ro quiet tarski_vm_exec=1".to_string()
        } else {
            "console=ttyAMA0 quiet rdinit=/init tarski_vm_exec=1".to_string()
        };

        let requested_vcpus = req
            .resources
            .as_ref()
            .map(|r| r.cpu_slots)
            .unwrap_or(2)
            .clamp(1, 10);
        let requested_mem_mib = req
            .resources
            .as_ref()
            .map(|r| r.memory_mib)
            .unwrap_or(req.memory_max_mib)
            .clamp(256, 10_240);

        let spec = MicroVmSpec {
            kernel_path,
            initramfs_path,
            rootfs_path,
            workspace_virtiofs_sock: sock_path.clone(),
            vcpus: requested_vcpus,
            memory_mib: requested_mem_mib,
            cmdline,
        };

        let mut vm_cmd = tokio::process::Command::new(&self.binary);
        vm_cmd.args(self.build_launch_args(&spec));
        let outcome = collect_with_timeout(vm_cmd, timeout, self.name()).await;

        let _ = fs_child.kill().await;
        let _ = fs_child.wait().await;
        let _ = std::fs::remove_file(&sock_path);

        let (label, vmm_rc, serial_out, serial_err, timed_out) = outcome?;
        let guest_exit = std::fs::read_to_string(&exit_file)
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok());
        let guest_stdout = std::fs::read_to_string(&stdout_file).ok();
        let guest_stderr = std::fs::read_to_string(&stderr_file).ok();

        let _ = cleanup_vm_files(&[&run_script, &stdout_file, &stderr_file, &exit_file]);

        if timed_out {
            return Ok((label, 124, String::new(), serial_err, true));
        }

        match guest_exit {
            Some(code) => Ok((
                label,
                code,
                guest_stdout.unwrap_or_default(),
                guest_stderr.unwrap_or_default(),
                false,
            )),
            None => Ok((
                label,
                if vmm_rc == 0 { 1 } else { vmm_rc },
                serial_out,
                format!(
                    "microVM exited before writing guest exit marker (vmm_rc={vmm_rc})\n{serial_err}"
                ),
                false,
            )),
        }
    }
}

impl MicroVmBackend for CloudHypervisorBackend {
    fn name(&self) -> &'static str {
        "linux:kvm:cloud-hypervisor"
    }

    fn is_available(&self) -> bool {
        self.availability_reason().is_ok()
    }

    fn build_launch_args(&self, spec: &MicroVmSpec) -> Vec<String> {
        let mut args = vec!["--kernel".into(), spec.kernel_path.display().to_string()];
        if let Some(ref initramfs) = spec.initramfs_path {
            args.push("--initramfs".into());
            args.push(initramfs.display().to_string());
        }
        if let Some(ref rootfs) = spec.rootfs_path {
            args.push("--disk".into());
            args.push(format!("path={},readonly=on", rootfs.display()));
        }
        args.extend([
            "--fs".into(),
            format!(
                "tag=workspace,socket={},num_queues=1,queue_size=512",
                spec.workspace_virtiofs_sock.display()
            ),
            "--cpus".into(),
            format!("boot={}", spec.vcpus.max(1)),
            "--memory".into(),
            format!("size={}M,shared=on", spec.memory_mib.max(256)),
            "--cmdline".into(),
            spec.cmdline.clone(),
            "--serial".into(),
            "tty".into(),
            "--console".into(),
            "off".into(),
        ]);
        args
    }
}

pub fn shell_quote(arg: &str) -> String {
    format!("'{}'", arg.replace('\'', "'\"'\"'"))
}

pub fn build_guest_runner_script(command: &[String], env: &[(String, String)]) -> String {
    let mut script = String::from("#!/bin/sh\ncd /workspace || exit 127\n");
    for (k, v) in env {
        if k.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && !k.is_empty() {
            script.push_str(&format!("export {k}={}\n", shell_quote(v)));
        }
    }
    let quoted_cmd = command
        .iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ");
    script.push_str(&format!(
        "{quoted_cmd} >/workspace/.tarski-vm-stdout 2>/workspace/.tarski-vm-stderr\n\
         rc=$?\n\
         printf '%d\\n' \"$rc\" >/workspace/.tarski-vm-exit\n\
         sync\n\
         exit 0\n"
    ));
    script
}

#[cfg(target_os = "linux")]
fn cleanup_vm_files(paths: &[&Path]) -> std::io::Result<()> {
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_hypervisor_args_include_readonly_rootfs_initramfs_and_virtiofs_workspace() {
        let vmm = CloudHypervisorBackend::default();
        let args = vmm.build_launch_args(&MicroVmSpec {
            kernel_path: PathBuf::from("/var/lib/tarski/vm/Image"),
            initramfs_path: Some(PathBuf::from("/var/lib/tarski/vm/initramfs.cpio.gz")),
            rootfs_path: Some(PathBuf::from("/var/lib/tarski/cas/blobs/rootfs.erofs")),
            workspace_virtiofs_sock: PathBuf::from("/run/tarski/virtiofs-ws1.sock"),
            vcpus: 2,
            memory_mib: 1024,
            cmdline: "console=ttyAMA0 root=/dev/vda ro".into(),
        });
        assert!(args.iter().any(|a| a.contains("readonly=on")));
        assert!(args.iter().any(|a| a.contains("initramfs.cpio.gz")));
        assert!(args.iter().any(|a| a.contains("tag=workspace")));
        assert!(args.iter().any(|a| a.contains("size=1024M,shared=on")));
    }

    #[test]
    fn guest_runner_script_quotes_command_and_captures_exit() {
        let script = build_guest_runner_script(
            &["/bin/sh".into(), "-c".into(), "echo 'hi there'".into()],
            &[("FOO".into(), "bar baz".into())],
        );
        assert!(script.contains("export FOO='bar baz'"));
        assert!(script.contains("/workspace/.tarski-vm-exit"));
        assert!(script.contains("'/bin/sh' '-c'"));
    }
}
