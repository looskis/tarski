use std::fs;
use std::io;
use std::path::Path;

use tarski_cas::cow_clone_dir;
use tarski_proto::CowFsKind;

/// Pluggable OS-native Copy-on-Write directory backend (APFS `clonefile`, Btrfs subvolumes, or reflink).
pub trait CowDirBackend: Send + Sync {
    fn kind(&self) -> CowFsKind;
    fn create_dir(&self, path: &Path) -> io::Result<()>;
    fn clone_dir(&self, src: &Path, dst: &Path, read_only: bool) -> io::Result<()>;
    fn delete_dir(&self, path: &Path) -> io::Result<()>;
}

/// Detect the strongest available CoW workspace backend for `workspaces_root`.
pub fn detect_backend(workspaces_root: &Path) -> Box<dyn CowDirBackend> {
    let _ = fs::create_dir_all(workspaces_root);

    #[cfg(target_os = "macos")]
    {
        Box::new(ApfsBackend)
    }

    #[cfg(target_os = "linux")]
    {
        if is_btrfs_path(workspaces_root) && btrfs_cli_available() {
            return Box::new(BtrfsBackend);
        }
        Box::new(ReflinkBackend)
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        Box::new(ReflinkBackend)
    }
}

#[cfg(target_os = "macos")]
pub struct ApfsBackend;

#[cfg(target_os = "macos")]
impl CowDirBackend for ApfsBackend {
    fn kind(&self) -> CowFsKind {
        CowFsKind::Apfs
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        fs::create_dir_all(path)
    }

    fn clone_dir(&self, src: &Path, dst: &Path, read_only: bool) -> io::Result<()> {
        cow_clone_dir(src, dst)?;
        if read_only {
            set_tree_writable(dst, false)?;
        } else {
            // Cloning a read-only snapshot inherits read-only mode bits on APFS; restore write bits.
            set_tree_writable(dst, true)?;
        }
        Ok(())
    }

    fn delete_dir(&self, path: &Path) -> io::Result<()> {
        if !path.exists() {
            return Ok(());
        }
        let _ = set_tree_writable(path, true);
        fs::remove_dir_all(path)
    }
}

#[cfg(target_os = "linux")]
pub struct BtrfsBackend;

#[cfg(target_os = "linux")]
impl CowDirBackend for BtrfsBackend {
    fn kind(&self) -> CowFsKind {
        CowFsKind::Btrfs
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let status = std::process::Command::new("btrfs")
            .args(["subvolume", "create"])
            .arg(path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        match status {
            Ok(s) if s.success() => Ok(()),
            _ => fs::create_dir_all(path),
        }
    }

    fn clone_dir(&self, src: &Path, dst: &Path, read_only: bool) -> io::Result<()> {
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if dst.exists() {
            self.delete_dir(dst)?;
        }
        let mut cmd = std::process::Command::new("btrfs");
        cmd.args(["subvolume", "snapshot"]);
        if read_only {
            cmd.arg("-r");
        }
        cmd.arg(src)
            .arg(dst)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        match cmd.status() {
            Ok(s) if s.success() => Ok(()),
            _ => {
                cow_clone_dir(src, dst)?;
                set_tree_writable(dst, !read_only)?;
                Ok(())
            }
        }
    }

    fn delete_dir(&self, path: &Path) -> io::Result<()> {
        if !path.exists() {
            return Ok(());
        }
        // Clear read-only flag first so deleting RO snapshot subvolumes succeeds cleanly.
        let _ = std::process::Command::new("btrfs")
            .args(["property", "set", "-ts"])
            .arg(path)
            .args(["ro", "false"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        let status = std::process::Command::new("btrfs")
            .args(["subvolume", "delete"])
            .arg(path)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status();
        if matches!(status, Ok(s) if s.success()) {
            return Ok(());
        }
        let _ = set_tree_writable(path, true);
        fs::remove_dir_all(path)
    }
}

#[cfg(target_os = "linux")]
fn is_btrfs_path(path: &Path) -> bool {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    const BTRFS_SUPER_MAGIC: u64 = 0x9123_683E;
    let Ok(c_path) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    let mut stat: libc::statfs = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::statfs(c_path.as_ptr(), &mut stat) };
    #[allow(clippy::unnecessary_cast)]
    let f_type = stat.f_type as u64;
    rc == 0 && f_type == BTRFS_SUPER_MAGIC
}

#[cfg(target_os = "linux")]
fn btrfs_cli_available() -> bool {
    std::process::Command::new("btrfs")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[allow(dead_code)]
pub struct ReflinkBackend;

impl CowDirBackend for ReflinkBackend {
    fn kind(&self) -> CowFsKind {
        CowFsKind::Reflink
    }

    fn create_dir(&self, path: &Path) -> io::Result<()> {
        fs::create_dir_all(path)
    }

    fn clone_dir(&self, src: &Path, dst: &Path, read_only: bool) -> io::Result<()> {
        cow_clone_dir(src, dst)?;
        set_tree_writable(dst, !read_only)?;
        Ok(())
    }

    fn delete_dir(&self, path: &Path) -> io::Result<()> {
        if !path.exists() {
            return Ok(());
        }
        let _ = set_tree_writable(path, true);
        fs::remove_dir_all(path)
    }
}

fn set_tree_writable(root: &Path, writable: bool) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        // When making writable, chmod directories BEFORE descending; when read-only, AFTER.
        if writable {
            let meta = fs::symlink_metadata(root)?;
            if !meta.file_type().is_symlink() {
                let mut perms = meta.permissions();
                perms.set_mode(perms.mode() | 0o200);
                fs::set_permissions(root, perms)?;
            }
        }
        if root.is_dir() {
            for entry in fs::read_dir(root)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    set_tree_writable(&path, writable)?;
                } else if !entry.file_type()?.is_symlink() {
                    let mut perms = fs::symlink_metadata(&path)?.permissions();
                    let mode = if writable {
                        perms.mode() | 0o200
                    } else {
                        perms.mode() & !0o222
                    };
                    perms.set_mode(mode);
                    fs::set_permissions(&path, perms)?;
                }
            }
        }
        if !writable {
            let meta = fs::symlink_metadata(root)?;
            if !meta.file_type().is_symlink() {
                let mut perms = meta.permissions();
                perms.set_mode(perms.mode() & !0o222);
                fs::set_permissions(root, perms)?;
            }
        }
    }
    #[cfg(not(unix))]
    let _ = (root, writable);
    Ok(())
}
