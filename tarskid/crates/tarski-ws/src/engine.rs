use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::io::{self, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use tarski_cas::{CasError, CasStore};
use tarski_proto::{
    CowFsKind, DiffChangeKind, Digest, MergeConflict, SnapId, TenantId, WorkspaceDiffEntry,
    WorkspaceEntryKind, WorkspaceFileEntry, WorkspaceId, WorkspaceManifest, WorkspaceSnapRecord,
};
use thiserror::Error;

use crate::backend::{CowDirBackend, detect_backend};
use crate::fastcdc::chunk_bytes;

#[derive(Debug, Error)]
pub enum WorkspaceError {
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
    #[error("cas error: {0}")]
    Cas(#[from] CasError),
    #[error("workspace or snapshot not found: {0}")]
    NotFound(String),
    #[error("unsafe workspace relative path: {0}")]
    InvalidPath(String),
}

/// OS-native Copy-on-Write workspace manager (RFC-0001 §5.2).
#[derive(Clone)]
pub struct WorkspaceEngine {
    root: PathBuf,
    backend: Arc<dyn CowDirBackend>,
}

impl WorkspaceEngine {
    pub fn open(data_dir: &Path) -> Result<Self, WorkspaceError> {
        let root = data_dir.join("workspaces");
        fs::create_dir_all(&root)?;
        let backend: Arc<dyn CowDirBackend> = Arc::from(detect_backend(&root));
        Ok(Self { root, backend })
    }

    pub fn backend_kind(&self) -> CowFsKind {
        self.backend.kind()
    }

    pub fn ws_dir(&self, tenant_id: TenantId, ws_id: WorkspaceId) -> PathBuf {
        self.root
            .join("tenants")
            .join(tenant_id.to_string())
            .join(ws_id.to_string())
    }

    pub fn live_dir(&self, tenant_id: TenantId, ws_id: WorkspaceId) -> PathBuf {
        self.ws_dir(tenant_id, ws_id).join("live")
    }

    pub fn snap_dir(&self, tenant_id: TenantId, ws_id: WorkspaceId, snap_id: SnapId) -> PathBuf {
        self.ws_dir(tenant_id, ws_id)
            .join("snaps")
            .join(snap_id.to_string())
    }

    /// Create a fresh workspace (optionally populated via CoW clone from `from_dir`).
    pub fn create_workspace(
        &self,
        tenant_id: TenantId,
        ws_id: WorkspaceId,
        from_dir: Option<&Path>,
    ) -> Result<PathBuf, WorkspaceError> {
        let ws = self.ws_dir(tenant_id, ws_id);
        fs::create_dir_all(ws.join("snaps"))?;
        let live = self.live_dir(tenant_id, ws_id);
        if let Some(src) = from_dir {
            if !src.is_dir() {
                return Err(WorkspaceError::NotFound(src.display().to_string()));
            }
            self.backend.clone_dir(src, &live, false)?;
        } else {
            self.backend.create_dir(&live)?;
        }
        Ok(live)
    }

    /// Instant O(1) CoW fork from an existing snapshot (or live directory) into a new workspace.
    pub fn fork_workspace(
        &self,
        tenant_id: TenantId,
        src_ws: WorkspaceId,
        snap_id: Option<SnapId>,
        dst_ws: WorkspaceId,
    ) -> Result<PathBuf, WorkspaceError> {
        let src_path = match snap_id {
            Some(sid) => self.snap_dir(tenant_id, src_ws, sid),
            None => self.live_dir(tenant_id, src_ws),
        };
        if !src_path.exists() {
            return Err(WorkspaceError::NotFound(src_path.display().to_string()));
        }
        let dst_ws_root = self.ws_dir(tenant_id, dst_ws);
        fs::create_dir_all(dst_ws_root.join("snaps"))?;
        let dst_live = self.live_dir(tenant_id, dst_ws);
        self.backend.clone_dir(&src_path, &dst_live, false)?;
        Ok(dst_live)
    }

    /// Create an immutable CoW snapshot of `live/`, FastCDC-chunk its files into `cas`, and
    /// persist its deterministic Merkle `WorkspaceManifest`.
    pub fn snapshot(
        &self,
        tenant_id: TenantId,
        ws_id: WorkspaceId,
        snap_id: SnapId,
        cas: &CasStore,
    ) -> Result<WorkspaceManifest, WorkspaceError> {
        let live = self.live_dir(tenant_id, ws_id);
        if !live.exists() {
            return Err(WorkspaceError::NotFound(live.display().to_string()));
        }
        let snap = self.snap_dir(tenant_id, ws_id, snap_id);
        if let Some(parent) = snap.parent() {
            fs::create_dir_all(parent)?;
        }
        self.backend.clone_dir(&live, &snap, true)?;

        let manifest = index_tree_into_cas(&snap, cas)?;
        cas.save_ws_manifest(&manifest)?;
        Ok(manifest)
    }

    /// Roll back `live/` atomically to an immutable CoW snapshot without mutating the snapshot.
    pub fn rollback(
        &self,
        tenant_id: TenantId,
        ws_id: WorkspaceId,
        snap_id: SnapId,
    ) -> Result<PathBuf, WorkspaceError> {
        let snap = self.snap_dir(tenant_id, ws_id, snap_id);
        if !snap.exists() {
            return Err(WorkspaceError::NotFound(snap.display().to_string()));
        }
        let live = self.live_dir(tenant_id, ws_id);
        let staging = self.ws_dir(tenant_id, ws_id).join("live_rollback_tmp");
        let _ = self.backend.delete_dir(&staging);
        self.backend.clone_dir(&snap, &staging, false)?;
        let old = self.ws_dir(tenant_id, ws_id).join("live_old_tmp");
        let _ = self.backend.delete_dir(&old);
        if live.exists() {
            fs::rename(&live, &old)?;
        }
        fs::rename(&staging, &live)?;
        let _ = self.backend.delete_dir(&old);
        Ok(live)
    }

    /// Hydrate a synced `WorkspaceManifest` on a receiving peer using FastCDC chunks in `cas`.
    ///
    /// If `parent_snap_id` already exists locally, starts from an instant O(1) CoW clone of that
    /// parent snapshot and writes only added/modified files + removes deleted paths.
    pub fn hydrate_snapshot(
        &self,
        tenant_id: TenantId,
        ws_id: WorkspaceId,
        snap_id: SnapId,
        parent_snap_id: Option<SnapId>,
        manifest: &WorkspaceManifest,
        cas: &CasStore,
    ) -> Result<PathBuf, WorkspaceError> {
        let ws_root = self.ws_dir(tenant_id, ws_id);
        fs::create_dir_all(ws_root.join("snaps"))?;

        let stage = ws_root.join(format!("hydrate_{snap_id}"));
        let _ = self.backend.delete_dir(&stage);

        let mut base_files: BTreeMap<String, WorkspaceFileEntry> = BTreeMap::new();
        if let Some(pid) = parent_snap_id {
            let p_dir = self.snap_dir(tenant_id, ws_id, pid);
            if p_dir.exists() {
                self.backend.clone_dir(&p_dir, &stage, false)?;
                // Index existing files if we know the parent manifest, otherwise overwrite changed files.
                if let Ok(existing) = index_tree_readonly(&stage) {
                    for f in existing {
                        base_files.insert(f.path.clone(), f);
                    }
                }
            } else {
                self.backend.create_dir(&stage)?;
            }
        } else {
            self.backend.create_dir(&stage)?;
        }

        let new_paths: HashSet<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
        // Remove files that were deleted relative to `parent_snap`.
        for old_path in base_files.keys() {
            if !new_paths.contains(old_path.as_str()) {
                let target = safe_join(&stage, old_path)?;
                if target.exists() {
                    let _ = fs::remove_file(&target);
                }
            }
        }

        // Materialize added or modified files from verified FastCDC chunks in CAS.
        for entry in &manifest.files {
            if let Some(prev) = base_files.get(&entry.path)
                && prev.digest == entry.digest
                && prev.mode == entry.mode
            {
                continue;
            }
            let dst = safe_join(&stage, &entry.path)?;
            materialize_file_from_chunks(&dst, entry, cas)?;
        }

        // Commit read-only snapshot and refresh `live/` via O(1) CoW clone.
        let snap_path = self.snap_dir(tenant_id, ws_id, snap_id);
        let _ = self.backend.delete_dir(&snap_path);
        self.backend.clone_dir(&stage, &snap_path, true)?;

        let live = self.live_dir(tenant_id, ws_id);
        let old = ws_root.join("live_sync_old");
        let _ = self.backend.delete_dir(&old);
        if live.exists() {
            fs::rename(&live, &old)?;
        }
        fs::rename(&stage, &live)?;
        let _ = self.backend.delete_dir(&old);

        cas.save_ws_manifest(manifest)?;
        Ok(live)
    }

    /// Perform a 3-way LCA merge of `src_manifest` into `dst_ws`'s `live/` directory against
    /// optional common ancestor `base_manifest`.
    ///
    /// Clean non-overlapping edits from `src` are applied to `dst/live/`; conflicting paths are
    /// never silently clobbered and are returned in `conflicts`.
    pub fn apply_three_way_merge(
        &self,
        base: Option<&WorkspaceManifest>,
        src: &WorkspaceManifest,
        dst: &WorkspaceManifest,
        tenant_id: TenantId,
        dst_ws: WorkspaceId,
        cas: &CasStore,
    ) -> Result<(Vec<String>, Vec<MergeConflict>), WorkspaceError> {
        let base_map: BTreeMap<&str, &WorkspaceFileEntry> = base
            .map(|m| m.files.iter().map(|f| (f.path.as_str(), f)).collect())
            .unwrap_or_default();
        let src_map: BTreeMap<&str, &WorkspaceFileEntry> =
            src.files.iter().map(|f| (f.path.as_str(), f)).collect();
        let dst_map: BTreeMap<&str, &WorkspaceFileEntry> =
            dst.files.iter().map(|f| (f.path.as_str(), f)).collect();

        let all_paths: BTreeSet<&str> = base_map
            .keys()
            .chain(src_map.keys())
            .chain(dst_map.keys())
            .copied()
            .collect();

        let dst_live = self.live_dir(tenant_id, dst_ws);
        if !dst_live.exists() {
            return Err(WorkspaceError::NotFound(dst_live.display().to_string()));
        }

        let mut applied = Vec::new();
        let mut conflicts = Vec::new();

        for path in all_paths {
            let b = base_map.get(path).map(|e| e.digest);
            let s = src_map.get(path).map(|e| e.digest);
            let d = dst_map.get(path).map(|e| e.digest);

            if s == d {
                // Identical in both branches (including both deleted).
                continue;
            }
            if d == b {
                // Unchanged in dst, changed in src -> cleanly apply src!
                let target = safe_join(&dst_live, path)?;
                match src_map.get(path) {
                    Some(src_entry) => materialize_file_from_chunks(&target, src_entry, cas)?,
                    None => {
                        if target.exists() {
                            fs::remove_file(&target)?;
                        }
                    }
                }
                applied.push(path.to_string());
            } else if s == b {
                // Unchanged in src, changed only in dst -> keep dst as-is.
                continue;
            } else {
                // Divergent modification in both src and dst -> surface conflict cleanly!
                conflicts.push(MergeConflict {
                    path: path.to_string(),
                    base_digest: b,
                    src_digest: s,
                    dst_digest: d,
                });
            }
        }

        Ok((applied, conflicts))
    }
}

/// Compute structured file-level diff between two `WorkspaceManifest`s.
pub fn diff_manifests(a: &WorkspaceManifest, b: &WorkspaceManifest) -> Vec<WorkspaceDiffEntry> {
    let map_a: BTreeMap<&str, &WorkspaceFileEntry> =
        a.files.iter().map(|f| (f.path.as_str(), f)).collect();
    let map_b: BTreeMap<&str, &WorkspaceFileEntry> =
        b.files.iter().map(|f| (f.path.as_str(), f)).collect();
    let all: BTreeSet<&str> = map_a.keys().chain(map_b.keys()).copied().collect();

    let mut out = Vec::new();
    for path in all {
        match (map_a.get(path), map_b.get(path)) {
            (None, Some(nb)) => out.push(WorkspaceDiffEntry {
                path: path.to_string(),
                kind: DiffChangeKind::Added,
                old_size: None,
                new_size: Some(nb.size),
            }),
            (Some(oa), None) => out.push(WorkspaceDiffEntry {
                path: path.to_string(),
                kind: DiffChangeKind::Deleted,
                old_size: Some(oa.size),
                new_size: None,
            }),
            (Some(oa), Some(nb)) if oa.digest != nb.digest || oa.mode != nb.mode => {
                out.push(WorkspaceDiffEntry {
                    path: path.to_string(),
                    kind: DiffChangeKind::Modified,
                    old_size: Some(oa.size),
                    new_size: Some(nb.size),
                });
            }
            _ => {}
        }
    }
    out
}

/// Find the lowest common ancestor snapshot ID between two snapshot chains (for 3-way merges).
pub fn find_lca_snapshot<F>(a: SnapId, b: SnapId, get_snap: F) -> Option<SnapId>
where
    F: Fn(SnapId) -> Option<WorkspaceSnapRecord>,
{
    let mut ancestors_a = HashSet::new();
    let mut cur = Some(a);
    while let Some(id) = cur {
        if !ancestors_a.insert(id) {
            break;
        }
        cur = get_snap(id).and_then(|s| s.parent_snap_id);
    }

    let mut cur_b = Some(b);
    let mut seen_b = HashSet::new();
    while let Some(id) = cur_b {
        if ancestors_a.contains(&id) {
            return Some(id);
        }
        if !seen_b.insert(id) {
            break;
        }
        cur_b = get_snap(id).and_then(|s| s.parent_snap_id);
    }
    None
}

fn safe_join(root: &Path, rel: &str) -> Result<PathBuf, WorkspaceError> {
    let p = Path::new(rel);
    if p.is_absolute() {
        return Err(WorkspaceError::InvalidPath(rel.to_string()));
    }
    for comp in p.components() {
        match comp {
            Component::Normal(_) => {}
            _ => return Err(WorkspaceError::InvalidPath(rel.to_string())),
        }
    }
    Ok(root.join(p))
}

fn materialize_file_from_chunks(
    dst: &Path,
    entry: &WorkspaceFileEntry,
    cas: &CasStore,
) -> Result<(), WorkspaceError> {
    match &entry.kind {
        WorkspaceEntryKind::Directory => {
            fs::create_dir_all(dst)?;
            #[cfg(unix)]
            if entry.mode != 0 {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(dst, fs::Permissions::from_mode(entry.mode & 0o777));
            }
            return Ok(());
        }
        WorkspaceEntryKind::Symlink { target } => {
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent)?;
            }
            if dst.symlink_metadata().is_ok() {
                let _ = fs::remove_file(dst);
            }
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(target, dst)?;
            }
            #[cfg(not(unix))]
            {
                fs::write(dst, target.as_bytes())?;
            }
            return Ok(());
        }
        WorkspaceEntryKind::Regular => {}
    }

    if let Some(parent) = dst.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = dst.with_extension("tarski_ws_tmp");
    let mut f = fs::File::create(&tmp)?;
    let mut hasher = blake3::Hasher::new();
    for &chunk_digest in &entry.chunks {
        let bytes = cas
            .get_chunk(chunk_digest)?
            .ok_or_else(|| CasError::NotFound(chunk_digest.to_string()))?;
        hasher.update(&bytes);
        f.write_all(&bytes)?;
    }
    f.flush()?;
    drop(f);

    let actual = Digest(*hasher.finalize().as_bytes());
    if actual != entry.digest {
        let _ = fs::remove_file(&tmp);
        return Err(WorkspaceError::Cas(CasError::DigestMismatch {
            expected: entry.digest,
            actual,
        }));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = if entry.mode == 0 {
            0o644
        } else {
            entry.mode & 0o777
        };
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(mode));
    }
    fs::rename(&tmp, dst)?;
    Ok(())
}

pub(crate) fn walk_entries_sorted(cur: &Path, out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(cur)?.collect::<Result<_, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let ty = entry.file_type()?;
        let path = entry.path();
        if ty.is_symlink() || ty.is_file() {
            out.push(path);
        } else if ty.is_dir() {
            let before = out.len();
            walk_entries_sorted(&path, out)?;
            if out.len() == before {
                // Preserve empty directories explicitly.
                out.push(path);
            }
        }
    }
    Ok(())
}

fn file_mode(meta: &fs::Metadata) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o777
    }
    #[cfg(not(unix))]
    {
        let _ = meta;
        0o644
    }
}

fn index_tree_readonly(root: &Path) -> Result<Vec<WorkspaceFileEntry>, WorkspaceError> {
    let mut abs_entries = Vec::new();
    walk_entries_sorted(root, &mut abs_entries)?;
    let mut out = Vec::with_capacity(abs_entries.len());
    for abs in abs_entries {
        let rel = abs
            .strip_prefix(root)
            .map_err(|e| WorkspaceError::InvalidPath(e.to_string()))?
            .to_string_lossy()
            .replace('\\', "/");
        let meta = fs::symlink_metadata(&abs)?;
        if meta.file_type().is_symlink() {
            let target = fs::read_link(&abs)?.to_string_lossy().into_owned();
            out.push(WorkspaceFileEntry {
                path: rel,
                size: target.len() as u64,
                mode: 0o777,
                digest: Digest::hash(target.as_bytes()),
                chunks: Vec::new(),
                kind: WorkspaceEntryKind::Symlink { target },
            });
        } else if meta.file_type().is_dir() {
            out.push(WorkspaceFileEntry {
                path: rel,
                size: 0,
                mode: file_mode(&meta),
                digest: Digest::hash(b"tarski-dir-v1"),
                chunks: Vec::new(),
                kind: WorkspaceEntryKind::Directory,
            });
        } else {
            let data = fs::read(&abs)?;
            out.push(WorkspaceFileEntry {
                path: rel,
                size: data.len() as u64,
                mode: file_mode(&meta),
                digest: Digest::hash(&data),
                chunks: Vec::new(),
                kind: WorkspaceEntryKind::Regular,
            });
        }
    }
    Ok(out)
}

pub(crate) fn index_tree_into_cas(
    root: &Path,
    cas: &CasStore,
) -> Result<WorkspaceManifest, WorkspaceError> {
    let mut abs_entries = Vec::new();
    walk_entries_sorted(root, &mut abs_entries)?;

    let mut files = Vec::with_capacity(abs_entries.len());
    let mut total_bytes = 0u64;
    let mut tree_hasher = blake3::Hasher::new();
    tree_hasher.update(b"tarski-ws-manifest-v1\0");

    for abs in abs_entries {
        let rel = abs
            .strip_prefix(root)
            .map_err(|e| WorkspaceError::InvalidPath(e.to_string()))?
            .to_string_lossy()
            .replace('\\', "/");
        let meta = fs::symlink_metadata(&abs)?;
        let entry = if meta.file_type().is_symlink() {
            let target = fs::read_link(&abs)?.to_string_lossy().into_owned();
            let digest = Digest::hash(target.as_bytes());
            tree_hasher.update(b"L");
            tree_hasher.update(rel.as_bytes());
            tree_hasher.update(&[0]);
            tree_hasher.update(target.as_bytes());
            tree_hasher.update(&[0]);
            WorkspaceFileEntry {
                path: rel,
                size: target.len() as u64,
                mode: 0o777,
                digest,
                chunks: Vec::new(),
                kind: WorkspaceEntryKind::Symlink { target },
            }
        } else if meta.file_type().is_dir() {
            let mode = file_mode(&meta);
            let digest = Digest::hash(b"tarski-dir-v1");
            tree_hasher.update(b"D");
            tree_hasher.update(rel.as_bytes());
            tree_hasher.update(&[0]);
            tree_hasher.update(&mode.to_le_bytes());
            WorkspaceFileEntry {
                path: rel,
                size: 0,
                mode,
                digest,
                chunks: Vec::new(),
                kind: WorkspaceEntryKind::Directory,
            }
        } else {
            let mode = file_mode(&meta);
            let data = fs::read(&abs)?;
            let size = data.len() as u64;
            let file_digest = Digest::hash(&data);
            let mut chunk_digests = Vec::new();
            for slice in chunk_bytes(&data) {
                chunk_digests.push(cas.put_chunk(slice)?);
            }
            tree_hasher.update(b"F");
            tree_hasher.update(rel.as_bytes());
            tree_hasher.update(&[0]);
            tree_hasher.update(&mode.to_le_bytes());
            tree_hasher.update(&size.to_le_bytes());
            tree_hasher.update(file_digest.as_bytes());
            total_bytes += size;
            WorkspaceFileEntry {
                path: rel,
                size,
                mode,
                digest: file_digest,
                chunks: chunk_digests,
                kind: WorkspaceEntryKind::Regular,
            }
        };
        files.push(entry);
    }

    Ok(WorkspaceManifest {
        manifest_digest: Digest(*tree_hasher.finalize().as_bytes()),
        files,
        total_bytes,
    })
}

pub(crate) fn materialize_workspace_entry(
    dst: &Path,
    entry: &WorkspaceFileEntry,
    cas: &CasStore,
) -> Result<(), WorkspaceError> {
    materialize_file_from_chunks(dst, entry, cas)
}

pub(crate) fn safe_join_rel(root: &Path, rel: &str) -> Result<PathBuf, WorkspaceError> {
    safe_join(root, rel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cow_workspace_snapshot_fork_diff_merge_and_rollback() {
        let dir = tempfile::tempdir().unwrap();
        let cas = CasStore::open(dir.path()).unwrap();
        let engine = WorkspaceEngine::open(dir.path()).unwrap();

        let tid = TenantId::new();
        let ws_main = WorkspaceId::new();
        let live_main = engine.create_workspace(tid, ws_main, None).unwrap();
        fs::write(live_main.join("README.md"), b"v1\n").unwrap();
        fs::write(live_main.join("shared.txt"), b"base\n").unwrap();

        // Base snapshot.
        let s0 = SnapId::new();
        let m0 = engine.snapshot(tid, ws_main, s0, &cas).unwrap();
        assert_eq!(m0.files.len(), 2);

        // Fork agent branch from s0.
        let ws_agent = WorkspaceId::new();
        let live_agent = engine
            .fork_workspace(tid, ws_main, Some(s0), ws_agent)
            .unwrap();
        fs::write(live_agent.join("feature.rs"), b"pub fn hi() {}\n").unwrap();
        fs::write(live_agent.join("shared.txt"), b"agent_edit\n").unwrap();
        let s_agent = SnapId::new();
        let m_agent = engine.snapshot(tid, ws_agent, s_agent, &cas).unwrap();

        // Meanwhile main edits README.md (non-overlapping) and shared.txt (conflicting!).
        fs::write(live_main.join("README.md"), b"v2\n").unwrap();
        fs::write(live_main.join("shared.txt"), b"main_edit\n").unwrap();
        let s1 = SnapId::new();
        let m1 = engine.snapshot(tid, ws_main, s1, &cas).unwrap();

        // Verify diff(s0, s_agent).
        let diff = diff_manifests(&m0, &m_agent);
        assert_eq!(diff.len(), 2);

        // 3-way merge applies feature.rs cleanly and reports shared.txt as MergeConflict (no clobber!).
        let (applied, conflicts) = engine
            .apply_three_way_merge(Some(&m0), &m_agent, &m1, tid, ws_main, &cas)
            .unwrap();
        assert_eq!(applied, vec!["feature.rs".to_string()]);
        assert_eq!(conflicts.len(), 1);
        assert_eq!(conflicts[0].path, "shared.txt");
        assert_eq!(
            fs::read(live_main.join("feature.rs")).unwrap(),
            b"pub fn hi() {}\n"
        );
        assert_eq!(
            fs::read(live_main.join("shared.txt")).unwrap(),
            b"main_edit\n"
        );

        // Rollback main to s0 -> feature.rs disappears and README.md returns to v1!
        engine.rollback(tid, ws_main, s0).unwrap();
        assert!(!live_main.join("feature.rs").exists());
        assert_eq!(fs::read(live_main.join("README.md")).unwrap(), b"v1\n");
    }
}
