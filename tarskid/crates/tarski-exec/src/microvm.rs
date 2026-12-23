use std::path::{Path, PathBuf};

use tarski_proto::SandboxTier;

/// Parameters for launching an isolated Tier B KVM or Apple `Virtualization.framework` microVM.
#[derive(Debug, Clone)]
pub struct MicroVmSpec {
    pub kernel_path: PathBuf,
    pub rootfs_path: PathBuf,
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
}

impl Default for CloudHypervisorBackend {
    fn default() -> Self {
        Self {
            binary: std::env::var("TARSKI_CLOUD_HYPERVISOR_BIN")
                .unwrap_or_else(|_| "cloud-hypervisor".to_string()),
        }
    }
}

impl MicroVmBackend for CloudHypervisorBackend {
    fn name(&self) -> &'static str {
        "linux:kvm:cloud-hypervisor"
    }

    fn is_available(&self) -> bool {
        if !cfg!(target_os = "linux") || !Path::new("/dev/kvm").exists() {
            return false;
        }
        std::process::Command::new(&self.binary)
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    }

    fn build_launch_args(&self, spec: &MicroVmSpec) -> Vec<String> {
        vec![
            "--kernel".into(),
            spec.kernel_path.display().to_string(),
            "--disk".into(),
            format!("path={},readonly=on", spec.rootfs_path.display()),
            "--fs".into(),
            format!(
                "tag=workspace,socket={}",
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
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cloud_hypervisor_args_include_readonly_rootfs_and_virtiofs_workspace() {
        let vmm = CloudHypervisorBackend::default();
        let args = vmm.build_launch_args(&MicroVmSpec {
            kernel_path: PathBuf::from("/var/lib/tarski/vm/Image"),
            rootfs_path: PathBuf::from("/var/lib/tarski/cas/blobs/rootfs.erofs"),
            workspace_virtiofs_sock: PathBuf::from("/run/tarski/virtiofs-ws1.sock"),
            vcpus: 2,
            memory_mib: 1024,
            cmdline: "console=ttyAMA0 root=/dev/vda ro".into(),
        });
        assert!(args.iter().any(|a| a.contains("readonly=on")));
        assert!(args.iter().any(|a| a.contains("tag=workspace")));
        assert!(args.iter().any(|a| a.contains("size=1024M,shared=on")));
    }
}
