use std::fs;
use std::io;
use std::path::Path;

#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum CloneMethod {
    ApfsClonefile,
    LinuxFiclone,
    CopyFallback,
}

/// Zero-copy Copy-on-Write file clone using APFS `clonefile(2)` on macOS or `FICLONE` on Linux
/// (Btrfs/XFS), falling back cleanly to a regular copy across filesystems.
pub fn cow_clone_file(src: &Path, dst: &Path) -> io::Result<CloneMethod> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() {
        fs::remove_file(dst)?;
    }

    #[cfg(target_os = "macos")]
    {
        if try_apfs_clonefile(src, dst)? {
            return Ok(CloneMethod::ApfsClonefile);
        }
    }

    #[cfg(target_os = "linux")]
    {
        if try_linux_ficlone(src, dst)? {
            return Ok(CloneMethod::LinuxFiclone);
        }
    }

    fs::copy(src, dst)?;
    Ok(CloneMethod::CopyFallback)
}

/// Zero-copy Copy-on-Write directory clone using APFS `clonefile(2)` on macOS (instant O(1)
/// directory tree clone) or recursive `cow_clone_file` on Linux/other platforms.
pub fn cow_clone_dir(src: &Path, dst: &Path) -> io::Result<CloneMethod> {
    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    if dst.exists() {
        fs::remove_dir_all(dst)?;
    }

    #[cfg(target_os = "macos")]
    {
        if try_apfs_clonefile(src, dst)? {
            return Ok(CloneMethod::ApfsClonefile);
        }
    }

    copy_dir_recursive_reflink(src, dst)
}

fn copy_dir_recursive_reflink(src: &Path, dst: &Path) -> io::Result<CloneMethod> {
    fs::create_dir_all(dst)?;
    let mut method = CloneMethod::CopyFallback;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if ty.is_dir() {
            let sub = copy_dir_recursive_reflink(&entry.path(), &dst_path)?;
            if sub != CloneMethod::CopyFallback {
                method = sub;
            }
        } else if ty.is_symlink() {
            #[cfg(unix)]
            {
                let target = fs::read_link(entry.path())?;
                std::os::unix::fs::symlink(target, &dst_path)?;
            }
        } else if ty.is_file() {
            let m = cow_clone_file(&entry.path(), &dst_path)?;
            if m != CloneMethod::CopyFallback {
                method = m;
            }
        }
    }
    Ok(method)
}

#[cfg(target_os = "macos")]
fn try_apfs_clonefile(src: &Path, dst: &Path) -> io::Result<bool> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    unsafe extern "C" {
        fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32)
        -> libc::c_int;
    }

    let c_src = CString::new(src.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in src path"))?;
    let c_dst = CString::new(dst.as_os_str().as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "interior NUL in dst path"))?;

    let rc = unsafe { clonefile(c_src.as_ptr(), c_dst.as_ptr(), 0) };
    if rc == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EXDEV) | Some(libc::ENOTSUP) | Some(libc::EINVAL) => Ok(false),
        _ => Err(err),
    }
}

#[cfg(target_os = "linux")]
fn try_linux_ficlone(src: &Path, dst: &Path) -> io::Result<bool> {
    use std::os::unix::io::AsRawFd;

    // Linux `_IOW(0x94, 9, int)` = 0x40049409
    const FICLONE: libc::c_ulong = 0x4004_9409;

    let src_file = fs::File::open(src)?;
    let dst_file = fs::File::create(dst)?;
    let rc = unsafe { libc::ioctl(dst_file.as_raw_fd(), FICLONE as _, src_file.as_raw_fd()) };
    if rc == 0 {
        // Preserve mode bits cleanly.
        if let Ok(meta) = src_file.metadata() {
            let _ = dst_file.set_permissions(meta.permissions());
        }
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    drop(dst_file);
    let _ = fs::remove_file(dst);
    match err.raw_os_error() {
        Some(libc::EXDEV) | Some(libc::EOPNOTSUPP) | Some(libc::EINVAL) | Some(libc::EBADF) => {
            Ok(false)
        }
        _ => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cow_clone_file_and_dir_preserve_contents() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("model.bin");
        let dst = dir.path().join("model_clone.bin");
        fs::write(&src, b"tarski zero-copy cow test payload").unwrap();

        let method = cow_clone_file(&src, &dst).unwrap();
        assert_eq!(
            fs::read(&dst).unwrap(),
            b"tarski zero-copy cow test payload"
        );
        #[cfg(target_os = "macos")]
        assert_eq!(method, CloneMethod::ApfsClonefile);
        #[cfg(not(target_os = "macos"))]
        let _ = method;

        // Mutating the clone MUST NOT mutate the original (Copy-on-Write isolation).
        fs::write(&dst, b"mutated clone").unwrap();
        assert_eq!(
            fs::read(&src).unwrap(),
            b"tarski zero-copy cow test payload"
        );

        let d_src = dir.path().join("ws_src");
        fs::create_dir_all(d_src.join("sub")).unwrap();
        fs::write(d_src.join("sub/a.txt"), b"hello").unwrap();
        let d_dst = dir.path().join("ws_dst");
        cow_clone_dir(&d_src, &d_dst).unwrap();
        assert_eq!(fs::read(d_dst.join("sub/a.txt")).unwrap(), b"hello");
    }
}
