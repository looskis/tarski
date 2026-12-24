use std::ffi::CString;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

static CGROUP_SEQ: AtomicU64 = AtomicU64::new(0);

use tarski_proto::{ExecRequest, PriorityClass};
use tokio::process::Command;

use crate::{ExecError, collect_with_timeout};

// Linux Landlock ABI syscalls (identical syscall numbers on aarch64 and x86_64 Linux 5.13+):
const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;

const LANDLOCK_RULE_PATH_BENEATH: u32 = 1;
const LANDLOCK_ACCESS_FS_EXECUTE: u64 = 1 << 0;
const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 1;
const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 2;
const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 3;
const LANDLOCK_ACCESS_FS_REMOVE_DIR: u64 = 1 << 4;
const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 5;
const LANDLOCK_ACCESS_FS_MAKE_CHAR: u64 = 1 << 6;
const LANDLOCK_ACCESS_FS_MAKE_DIR: u64 = 1 << 7;
const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 8;
const LANDLOCK_ACCESS_FS_MAKE_SOCK: u64 = 1 << 9;
const LANDLOCK_ACCESS_FS_MAKE_FIFO: u64 = 1 << 10;
const LANDLOCK_ACCESS_FS_MAKE_BLOCK: u64 = 1 << 11;
const LANDLOCK_ACCESS_FS_MAKE_SYM: u64 = 1 << 12;

const FS_RO: u64 =
    LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR;
const FS_RW: u64 = FS_RO
    | LANDLOCK_ACCESS_FS_WRITE_FILE
    | LANDLOCK_ACCESS_FS_REMOVE_DIR
    | LANDLOCK_ACCESS_FS_REMOVE_FILE
    | LANDLOCK_ACCESS_FS_MAKE_DIR
    | LANDLOCK_ACCESS_FS_MAKE_REG
    | LANDLOCK_ACCESS_FS_MAKE_SYM;
const FS_ALL_V1: u64 = FS_RW
    | LANDLOCK_ACCESS_FS_MAKE_CHAR
    | LANDLOCK_ACCESS_FS_MAKE_SOCK
    | LANDLOCK_ACCESS_FS_MAKE_FIFO
    | LANDLOCK_ACCESS_FS_MAKE_BLOCK;

#[repr(C)]
struct LandlockRulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
struct LandlockPathBeneathAttr {
    allowed_access: u64,
    parent_fd: libc::c_int,
}

fn add_landlock_path(ruleset_fd: libc::c_int, path: &Path, access: u64) {
    let Ok(cpath) = CString::new(path.as_os_str().as_bytes()) else {
        return;
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
    if fd < 0 {
        return;
    }
    let attr = LandlockPathBeneathAttr {
        allowed_access: access,
        parent_fd: fd,
    };
    unsafe {
        libc::syscall(
            SYS_LANDLOCK_ADD_RULE,
            ruleset_fd,
            LANDLOCK_RULE_PATH_BENEATH,
            &attr as *const LandlockPathBeneathAttr,
            0u32,
        );
        libc::close(fd);
    }
}

/// Apply Linux Landlock LSM filesystem confinement inside the child `pre_exec` hook.
fn apply_landlock(workdir: &Path, job_tmp: &Path) -> io::Result<()> {
    unsafe {
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
            return Err(io::Error::last_os_error());
        }
        let attr = LandlockRulesetAttr {
            handled_access_fs: FS_ALL_V1,
        };
        let ruleset_fd = libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const LandlockRulesetAttr,
            std::mem::size_of::<LandlockRulesetAttr>(),
            0u32,
        ) as libc::c_int;
        if ruleset_fd < 0 {
            // Kernel does not expose Landlock LSM; preserve NO_NEW_PRIVS and continue.
            return Ok(());
        }

        // Read-only system toolchains and virtual filesystems.
        for ro in [
            "/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/proc", "/dev",
        ] {
            add_landlock_path(ruleset_fd, Path::new(ro), FS_RO);
        }
        // /dev/null is a char device (non-directory), so only file access rights are valid in Landlock.
        add_landlock_path(
            ruleset_fd,
            Path::new("/dev/null"),
            LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_WRITE_FILE,
        );
        // Full read-write strictly confined to the CoW workspace + job-private temp dir.
        add_landlock_path(ruleset_fd, workdir, FS_RW);
        add_landlock_path(ruleset_fd, job_tmp, FS_RW);

        let rc = libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0u32);
        libc::close(ruleset_fd);
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Best-effort cgroups v2 per-job memory/CPU/pids slice under `/sys/fs/cgroup/tarski.slice/`.
fn create_job_cgroup(req: &ExecRequest) -> Option<PathBuf> {
    let bucket = match req.priority {
        PriorityClass::P0Interactive | PriorityClass::P1ForegroundAgent => "interactive",
        PriorityClass::P2SwarmBatch | PriorityClass::P3Background => "batch",
    };
    let parent = PathBuf::from("/sys/fs/cgroup/tarski.slice").join(bucket);
    if !parent.exists() && std::fs::create_dir_all(&parent).is_err() {
        return None;
    }
    let seq = CGROUP_SEQ.fetch_add(1, Ordering::Relaxed);
    let cg = parent.join(format!("job-{}-{seq}", tarski_proto::now_unix_ms()));
    if std::fs::create_dir(&cg).is_err() {
        return None;
    }
    let mem_max = req.memory_max_mib.max(64) * 1024 * 1024;
    let mem_high = (mem_max * 85) / 100;
    let cpu_weight = match req.priority {
        PriorityClass::P0Interactive => "200",
        PriorityClass::P1ForegroundAgent => "100",
        PriorityClass::P2SwarmBatch => "50",
        PriorityClass::P3Background => "20",
    };
    let _ = std::fs::write(cg.join("memory.max"), mem_max.to_string());
    let _ = std::fs::write(cg.join("memory.high"), mem_high.to_string());
    let _ = std::fs::write(cg.join("pids.max"), "256");
    let _ = std::fs::write(cg.join("cpu.weight"), cpu_weight);
    Some(cg)
}

pub async fn run_linux_sandbox(
    req: &ExecRequest,
    workdir: &Path,
    job_tmp: &Path,
    timeout: Duration,
) -> Result<(String, i32, String, String, bool), ExecError> {
    let cgroup_dir = create_job_cgroup(req);
    let ws_owned = std::fs::canonicalize(workdir).unwrap_or_else(|_| workdir.to_path_buf());
    let tmp_owned = std::fs::canonicalize(job_tmp).unwrap_or_else(|_| job_tmp.to_path_buf());
    let cg_procs = cgroup_dir.as_ref().map(|d| d.join("cgroup.procs"));

    let mut cmd = Command::new(&req.command[0]);
    cmd.args(&req.command[1..])
        .current_dir(&ws_owned)
        .env("TMPDIR", &tmp_owned)
        .env("HOME", &tmp_owned);
    for (k, v) in &req.env {
        cmd.env(k, v);
    }

    let isolate_net = req.egress_allow.is_empty();
    unsafe {
        cmd.pre_exec(move || {
            if let Some(ref procs_file) = cg_procs {
                let _ = std::fs::write(procs_file, std::process::id().to_string());
            }
            if isolate_net {
                // Drop outbound network via a fresh net namespace: try direct CLONE_NEWNET when
                // CAP_SYS_ADMIN is present (e.g. tarskid.service), else unprivileged user+net ns
                // with a 1:1 uid/gid map so workspace file ownership is preserved cleanly.
                if libc::unshare(libc::CLONE_NEWNET) != 0 {
                    let uid = libc::geteuid();
                    let gid = libc::getegid();
                    if libc::unshare(libc::CLONE_NEWUSER | libc::CLONE_NEWNET) == 0 {
                        let _ = std::fs::write("/proc/self/setgroups", "deny");
                        let _ = std::fs::write("/proc/self/uid_map", format!("{uid} {uid} 1\n"));
                        let _ = std::fs::write("/proc/self/gid_map", format!("{gid} {gid} 1\n"));
                    }
                }
            }
            apply_landlock(&ws_owned, &tmp_owned)
        });
    }

    let label = match (cgroup_dir.is_some(), isolate_net) {
        (true, true) => "linux:landlock+cgroupv2+netns",
        (true, false) => "linux:landlock+cgroupv2",
        (false, true) => "linux:landlock+netns",
        (false, false) => "linux:landlock",
    };

    let result = collect_with_timeout(cmd, timeout, label).await;
    if let Some(cg) = cgroup_dir {
        let _ = std::fs::remove_dir(cg);
    }
    result
}
