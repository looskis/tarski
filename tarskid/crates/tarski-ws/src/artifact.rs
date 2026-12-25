use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use tarski_cas::{CasError, CasStore};
use tarski_proto::{
    ArtifactAcl, ArtifactManifest, Digest, InputBinding, NamedOutputSpec, NodeId, TenantId,
    WorkspaceEntryKind, WorkspaceFileEntry, now_unix_ms,
};
use thiserror::Error;

use crate::engine::{
    WorkspaceError, index_tree_into_cas, materialize_workspace_entry, safe_join_rel,
};
use crate::fastcdc::chunk_bytes;

#[derive(Debug, Error)]
pub enum ArtifactError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("cas error: {0}")]
    Cas(#[from] CasError),
    #[error("workspace error: {0}")]
    Workspace(#[from] WorkspaceError),
    #[error("unsafe output or mount path: {0}")]
    UnsafePath(String),
    #[error("required output '{name}' missing at '{path}'")]
    MissingRequiredOutput { name: String, path: String },
    #[error("artifact not found: {0}")]
    NotFound(String),
    #[error("unauthorized artifact access for {0}")]
    Unauthorized(String),
    #[error("producer mismatch for artifact '{name}': expected {expected}, got {actual}")]
    ProducerMismatch {
        name: String,
        expected: String,
        actual: String,
    },
    #[error("peer pull failed for chunk {chunk}: {reason}")]
    PeerPullFailed { chunk: String, reason: String },
}

/// Statistics returned after pulling and materializing an immutable task input artifact.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ArtifactPullStats {
    pub artifact_digest: Digest,
    pub files_materialized: u32,
    pub chunks_fetched: u32,
    pub chunks_reused: u32,
    pub bytes_fetched: u64,
    pub source_node: Option<NodeId>,
}

#[derive(Debug, Default)]
struct RegistryInner {
    manifests: HashMap<Digest, ArtifactManifest>,
    locality: HashMap<Digest, HashSet<NodeId>>,
    /// Map of `artifact_digest -> set of pin holder IDs` (e.g. `"run:<id>"`, `"task:<id>"`).
    pins: HashMap<Digest, HashSet<String>>,
}

/// Thread-safe registry for immutable task artifacts, tenant/run ACLs, replica locality,
/// dependency pinning, and cleanup (unified-compute §10).
#[derive(Default)]
pub struct ArtifactRegistry {
    inner: Mutex<RegistryInner>,
}

impl ArtifactRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Capture declared named outputs from `workdir` into `cas` and publish their immutable
    /// manifests atomically. If any `required: true` output is missing, escapes `workdir`, or
    /// cannot be verified, returns `Err` so the caller fails the task's output commit.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_and_publish_outputs(
        &self,
        workdir: &Path,
        specs: &[NamedOutputSpec],
        acl: &ArtifactAcl,
        producer_task_id: &str,
        producer_attempt_id: &str,
        producer_node: NodeId,
        cas: &CasStore,
    ) -> Result<Vec<ArtifactManifest>, ArtifactError> {
        let workdir_canon = fs::canonicalize(workdir)?;
        let mut staged: Vec<ArtifactManifest> = Vec::with_capacity(specs.len());

        for spec in specs {
            let target = safe_join_rel(&workdir_canon, &spec.path)
                .map_err(|_| ArtifactError::UnsafePath(spec.path.clone()))?;

            let meta = match fs::symlink_metadata(&target) {
                Ok(m) => m,
                Err(_) if !spec.required => continue,
                Err(_) => {
                    return Err(ArtifactError::MissingRequiredOutput {
                        name: spec.name.clone(),
                        path: spec.path.clone(),
                    });
                }
            };

            // Verify non-symlink parent components cannot escape workdir via directory symlinks.
            if let Some(parent) = target.parent()
                && let Ok(parent_canon) = fs::canonicalize(parent)
                && !parent_canon.starts_with(&workdir_canon)
            {
                return Err(ArtifactError::UnsafePath(spec.path.clone()));
            }

            let (files, total_bytes, artifact_digest) = if meta.file_type().is_dir() {
                let dir_canon = fs::canonicalize(&target)?;
                if !dir_canon.starts_with(&workdir_canon) {
                    return Err(ArtifactError::UnsafePath(spec.path.clone()));
                }
                let ws_manifest = index_tree_into_cas(&target, cas)?;
                if spec.required && ws_manifest.files.is_empty() {
                    return Err(ArtifactError::MissingRequiredOutput {
                        name: spec.name.clone(),
                        path: spec.path.clone(),
                    });
                }
                (
                    ws_manifest.files,
                    ws_manifest.total_bytes,
                    ws_manifest.manifest_digest,
                )
            } else if meta.file_type().is_symlink() {
                let link_target = fs::read_link(&target)?.to_string_lossy().into_owned();
                let entry_name = target
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| spec.name.clone());
                let digest = Digest::hash(link_target.as_bytes());
                let entry = WorkspaceFileEntry {
                    path: entry_name,
                    size: link_target.len() as u64,
                    mode: 0o777,
                    digest,
                    chunks: Vec::new(),
                    kind: WorkspaceEntryKind::Symlink {
                        target: link_target,
                    },
                };
                let manifest_digest = compute_single_entry_digest(&entry);
                (vec![entry], 0, manifest_digest)
            } else {
                let data = fs::read(&target)?;
                let size = data.len() as u64;
                let file_digest = Digest::hash(&data);
                let mut chunks = Vec::new();
                for slice in chunk_bytes(&data) {
                    chunks.push(cas.put_chunk(slice)?);
                }
                let mode = file_mode_unix(&meta);
                let entry_name = target
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| spec.name.clone());
                let entry = WorkspaceFileEntry {
                    path: entry_name,
                    size,
                    mode,
                    digest: file_digest,
                    chunks,
                    kind: WorkspaceEntryKind::Regular,
                };
                let manifest_digest = compute_single_entry_digest(&entry);
                (vec![entry], size, manifest_digest)
            };

            staged.push(ArtifactManifest {
                artifact_digest,
                name: spec.name.clone(),
                acl: acl.clone(),
                producer_task_id: producer_task_id.to_string(),
                producer_attempt_id: producer_attempt_id.to_string(),
                producer_node,
                files,
                total_bytes,
                created_at_ms: now_unix_ms(),
            });
        }

        // Publish all validated manifests atomically only after every required output succeeded.
        let mut inner = self.inner.lock().expect("artifact lock");
        let run_pin = format!("run:{}", acl.run_id);
        for m in &staged {
            inner.manifests.insert(m.artifact_digest, m.clone());
            inner
                .locality
                .entry(m.artifact_digest)
                .or_default()
                .insert(producer_node);
            inner
                .pins
                .entry(m.artifact_digest)
                .or_default()
                .insert(run_pin.clone());
        }
        Ok(staged)
    }

    /// Verify tenant/run/consumer authorization before revealing or serving an artifact manifest.
    pub fn authorize_and_get(
        &self,
        digest: Digest,
        tenant_id: TenantId,
        run_id: &str,
        consumer_task_id: &str,
    ) -> Result<(ArtifactManifest, Vec<NodeId>), ArtifactError> {
        let inner = self.inner.lock().expect("artifact lock");
        let Some(manifest) = inner.manifests.get(&digest) else {
            return Err(ArtifactError::NotFound(digest.to_string()));
        };
        if !manifest.acl.permits(tenant_id, run_id, consumer_task_id) {
            return Err(ArtifactError::Unauthorized(format!(
                "artifact {} (name='{}') denied for tenant={} run={} task={}",
                digest, manifest.name, tenant_id, run_id, consumer_task_id
            )));
        }
        let mut holders: Vec<NodeId> = inner
            .locality
            .get(&digest)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        holders.sort();
        Ok((manifest.clone(), holders))
    }

    /// Return known locality replicas for `digest` (used by scheduler for locality-aware placement).
    pub fn holders_of(&self, digest: Digest) -> Vec<NodeId> {
        let inner = self.inner.lock().expect("artifact lock");
        let mut holders: Vec<NodeId> = inner
            .locality
            .get(&digest)
            .map(|s| s.iter().copied().collect())
            .unwrap_or_default();
        holders.sort();
        holders
    }

    /// Register a committed `ArtifactManifest` produced on another node so its metadata,
    /// ACL, run pin, and producer locality are known locally.
    pub fn register_manifest(&self, manifest: ArtifactManifest) {
        let mut inner = self.inner.lock().expect("artifact lock");
        let digest = manifest.artifact_digest;
        let producer = manifest.producer_node;
        let run_pin = format!("run:{}", manifest.acl.run_id);
        inner.manifests.insert(digest, manifest);
        inner.locality.entry(digest).or_default().insert(producer);
        inner.pins.entry(digest).or_default().insert(run_pin);
    }

    /// Pull missing verified chunks for an authorized `InputBinding` from a locality peer and
    /// materialize the immutable file tree under `consumer_workdir/<binding.mount_path>`.
    #[allow(clippy::too_many_arguments)]
    pub fn pull_and_materialize_input<F>(
        &self,
        binding: &InputBinding,
        tenant_id: TenantId,
        run_id: &str,
        consumer_task_id: &str,
        consumer_workdir: &Path,
        local_node: NodeId,
        local_cas: &CasStore,
        mut peer_fetch: F,
    ) -> Result<ArtifactPullStats, ArtifactError>
    where
        F: FnMut(NodeId, Digest) -> Result<Vec<u8>, String>,
    {
        let (manifest, holders) =
            self.authorize_and_get(binding.artifact_digest, tenant_id, run_id, consumer_task_id)?;

        if manifest.producer_task_id != binding.producer_task_id
            || manifest.producer_attempt_id != binding.producer_attempt_id
        {
            return Err(ArtifactError::ProducerMismatch {
                name: binding.name.clone(),
                expected: format!(
                    "{}:{}",
                    binding.producer_task_id, binding.producer_attempt_id
                ),
                actual: format!(
                    "{}:{}",
                    manifest.producer_task_id, manifest.producer_attempt_id
                ),
            });
        }

        let workdir_canon = fs::canonicalize(consumer_workdir)?;
        let mount_root = if binding.mount_path.is_empty() || binding.mount_path == "." {
            workdir_canon.clone()
        } else {
            safe_join_rel(&workdir_canon, &binding.mount_path)
                .map_err(|_| ArtifactError::UnsafePath(binding.mount_path.clone()))?
        };
        fs::create_dir_all(&mount_root)?;

        // Prefer a remote peer holder when pulling missing chunks.
        let preferred_peer = holders
            .iter()
            .copied()
            .find(|&n| n != local_node)
            .or_else(|| holders.first().copied());

        let mut chunks_fetched = 0u32;
        let mut chunks_reused = 0u32;
        let mut bytes_fetched = 0u64;
        let mut seen_chunks: HashSet<Digest> = HashSet::new();

        for entry in &manifest.files {
            for &chunk_digest in &entry.chunks {
                if !seen_chunks.insert(chunk_digest) {
                    continue;
                }
                if local_cas.has_chunk(chunk_digest) {
                    chunks_reused += 1;
                    continue;
                }
                let mut fetched_ok = false;
                let mut last_err = String::from("no peer holds chunk");
                let mut try_peers: Vec<NodeId> = Vec::new();
                if let Some(p) = preferred_peer {
                    try_peers.push(p);
                }
                for &h in &holders {
                    if !try_peers.contains(&h) {
                        try_peers.push(h);
                    }
                }
                for peer in try_peers {
                    match peer_fetch(peer, chunk_digest) {
                        Ok(bytes) => {
                            local_cas.put_chunk_verified(chunk_digest, &bytes)?;
                            chunks_fetched += 1;
                            bytes_fetched += bytes.len() as u64;
                            fetched_ok = true;
                            break;
                        }
                        Err(e) => {
                            last_err = e;
                        }
                    }
                }
                if !fetched_ok {
                    return Err(ArtifactError::PeerPullFailed {
                        chunk: chunk_digest.to_string(),
                        reason: last_err,
                    });
                }
            }
        }

        // Materialize all files, symlinks, and empty directories into mount_root.
        for entry in &manifest.files {
            let dst = safe_join_rel(&mount_root, &entry.path)
                .map_err(|_| ArtifactError::UnsafePath(entry.path.clone()))?;
            materialize_workspace_entry(&dst, entry, local_cas)?;
        }

        // Record local replica locality for subsequent consumers on this host.
        {
            let mut inner = self.inner.lock().expect("artifact lock");
            inner
                .locality
                .entry(binding.artifact_digest)
                .or_default()
                .insert(local_node);
        }

        Ok(ArtifactPullStats {
            artifact_digest: binding.artifact_digest,
            files_materialized: manifest.files.len() as u32,
            chunks_fetched,
            chunks_reused,
            bytes_fetched,
            source_node: preferred_peer,
        })
    }

    /// Pin an artifact for a specific dependency holder (e.g., `"task:test-group-1"`).
    pub fn pin(&self, digest: Digest, holder: &str) {
        let mut inner = self.inner.lock().expect("artifact lock");
        if inner.manifests.contains_key(&digest) {
            inner
                .pins
                .entry(digest)
                .or_default()
                .insert(holder.to_string());
        }
    }

    /// Release a dependency pin held by `holder`.
    pub fn unpin(&self, digest: Digest, holder: &str) {
        let mut inner = self.inner.lock().expect("artifact lock");
        if let Some(set) = inner.pins.get_mut(&digest) {
            set.remove(holder);
        }
    }

    /// Release all run-scoped pins for `run_id` (e.g. after completion or cancellation).
    pub fn release_run_pins(&self, run_id: &str) {
        let mut inner = self.inner.lock().expect("artifact lock");
        let run_pin = format!("run:{run_id}");
        for set in inner.pins.values_mut() {
            set.remove(&run_pin);
        }
    }

    /// Reclaim all unpinned artifacts from the registry and return their reclaimed digests.
    pub fn gc_unpinned(&self) -> Vec<Digest> {
        let mut inner = self.inner.lock().expect("artifact lock");
        let unpinned: Vec<Digest> = inner
            .manifests
            .keys()
            .copied()
            .filter(|d| inner.pins.get(d).is_none_or(|s| s.is_empty()))
            .collect();
        for d in &unpinned {
            inner.manifests.remove(d);
            inner.locality.remove(d);
            inner.pins.remove(d);
        }
        unpinned
    }
}

fn compute_single_entry_digest(entry: &WorkspaceFileEntry) -> Digest {
    let mut h = blake3::Hasher::new();
    h.update(b"tarski-artifact-single-v1\0");
    h.update(entry.path.as_bytes());
    h.update(&[0]);
    h.update(&entry.mode.to_le_bytes());
    h.update(&entry.size.to_le_bytes());
    h.update(entry.digest.as_bytes());
    Digest(*h.finalize().as_bytes())
}

fn file_mode_unix(meta: &fs::Metadata) -> u32 {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_node_producer_consumer_preserves_modes_symlinks_reuses_chunks_and_enforces_acl() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let cas_a = CasStore::open(dir_a.path()).unwrap();
        let cas_b = CasStore::open(dir_b.path()).unwrap();

        let ws_a = dir_a.path().join("ws_producer");
        let ws_b1 = dir_b.path().join("ws_consumer_1");
        let ws_b2 = dir_b.path().join("ws_consumer_2");
        fs::create_dir_all(ws_a.join("out/empty_dir")).unwrap();
        fs::create_dir_all(&ws_b1).unwrap();
        fs::create_dir_all(&ws_b2).unwrap();

        // Create executable binary, symlink, and empty directory inside producer output subtree.
        let bin_path = ws_a.join("out/run_tests.sh");
        fs::write(&bin_path, b"#!/bin/sh\necho ok\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&bin_path, fs::Permissions::from_mode(0o755)).unwrap();
            std::os::unix::fs::symlink("run_tests.sh", ws_a.join("out/latest")).unwrap();
        }

        let tenant_1 = TenantId::new();
        let tenant_2 = TenantId::new();
        let node_a = NodeId::from_bytes([1; 32]);
        let node_b = NodeId::from_bytes([2; 32]);

        let reg = ArtifactRegistry::new();
        let acl = ArtifactAcl {
            tenant_id: tenant_1,
            run_id: "run-100".into(),
            authorized_consumers: vec!["consumer-1".into(), "consumer-2".into()],
        };

        let manifests = reg
            .capture_and_publish_outputs(
                &ws_a,
                &[
                    NamedOutputSpec {
                        name: "test-bundle".into(),
                        path: "out".into(),
                        required: true,
                    },
                    NamedOutputSpec {
                        name: "optional-diag".into(),
                        path: "does-not-exist".into(),
                        required: false,
                    },
                ],
                &acl,
                "build-tests",
                "att-1",
                node_a,
                &cas_a,
            )
            .unwrap();
        assert_eq!(manifests.len(), 1);
        let bundle = &manifests[0];
        assert_eq!(reg.holders_of(bundle.artifact_digest), vec![node_a]);

        let binding = InputBinding {
            name: "test-bundle".into(),
            artifact_digest: bundle.artifact_digest,
            mount_path: "inputs/bundle".into(),
            producer_run_id: "run-100".into(),
            producer_task_id: "build-tests".into(),
            producer_attempt_id: "att-1".into(),
        };

        // Negative ACL tests: another tenant, another run, or unlisted task with the exact digest MUST fail!
        assert!(matches!(
            reg.pull_and_materialize_input(
                &binding,
                tenant_2,
                "run-100",
                "consumer-1",
                &ws_b1,
                node_b,
                &cas_b,
                |_, _| Ok(Vec::new()),
            ),
            Err(ArtifactError::Unauthorized(_))
        ));
        assert!(matches!(
            reg.pull_and_materialize_input(
                &binding,
                tenant_1,
                "run-999",
                "consumer-1",
                &ws_b1,
                node_b,
                &cas_b,
                |_, _| Ok(Vec::new()),
            ),
            Err(ArtifactError::Unauthorized(_))
        ));
        assert!(matches!(
            reg.pull_and_materialize_input(
                &binding,
                tenant_1,
                "run-100",
                "unlisted-task",
                &ws_b1,
                node_b,
                &cas_b,
                |_, _| Ok(Vec::new()),
            ),
            Err(ArtifactError::Unauthorized(_))
        ));

        // Authorized consumer-1 on Node B pulls chunks from Node A's CAS.
        let stats1 = reg
            .pull_and_materialize_input(
                &binding,
                tenant_1,
                "run-100",
                "consumer-1",
                &ws_b1,
                node_b,
                &cas_b,
                |peer, chunk| {
                    assert_eq!(peer, node_a);
                    cas_a
                        .get_chunk(chunk)
                        .map_err(|e| e.to_string())?
                        .ok_or_else(|| "missing on peer".into())
                },
            )
            .unwrap();
        assert!(stats1.chunks_fetched >= 1);
        assert_eq!(stats1.chunks_reused, 0);

        let mat_bin = ws_b1.join("inputs/bundle/run_tests.sh");
        assert_eq!(fs::read(&mat_bin).unwrap(), b"#!/bin/sh\necho ok\n");
        assert!(ws_b1.join("inputs/bundle/empty_dir").is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&mat_bin).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o755, "executable bit must be preserved losslessly");
            let link = fs::read_link(ws_b1.join("inputs/bundle/latest")).unwrap();
            assert_eq!(link.to_string_lossy(), "run_tests.sh");
        }

        // Second consumer on Node B reuses 100% of local CAS chunks (0 bytes fetched!).
        let stats2 = reg
            .pull_and_materialize_input(
                &binding,
                tenant_1,
                "run-100",
                "consumer-2",
                &ws_b2,
                node_b,
                &cas_b,
                |_, _| {
                    panic!(
                        "second consumer on Node B should reuse local chunks with zero peer fetches"
                    )
                },
            )
            .unwrap();
        assert_eq!(stats2.chunks_fetched, 0);
        assert_eq!(stats2.bytes_fetched, 0);
        assert!(stats2.chunks_reused >= 1);

        // Pin & cleanup lifecycle after cancellation/completion.
        reg.pin(bundle.artifact_digest, "consumer-hold");
        reg.release_run_pins("run-100");
        assert!(
            reg.gc_unpinned().is_empty(),
            "pinned artifact must survive GC"
        );
        reg.unpin(bundle.artifact_digest, "consumer-hold");
        assert_eq!(reg.gc_unpinned(), vec![bundle.artifact_digest]);
    }

    #[test]
    fn missing_required_output_or_path_traversal_fails_commit_atomically() {
        let dir = tempfile::tempdir().unwrap();
        let cas = CasStore::open(dir.path()).unwrap();
        let ws = dir.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        fs::write(ws.join("good.bin"), b"ok").unwrap();

        let reg = ArtifactRegistry::new();
        let acl = ArtifactAcl {
            tenant_id: TenantId::new(),
            run_id: "run-fail".into(),
            authorized_consumers: vec!["*".into()],
        };

        // Required second output missing -> entire commit MUST fail and publish zero manifests.
        let err = reg
            .capture_and_publish_outputs(
                &ws,
                &[
                    NamedOutputSpec {
                        name: "good".into(),
                        path: "good.bin".into(),
                        required: true,
                    },
                    NamedOutputSpec {
                        name: "missing-report".into(),
                        path: "report.xml".into(),
                        required: true,
                    },
                ],
                &acl,
                "t1",
                "att-1",
                NodeId::from_bytes([1; 32]),
                &cas,
            )
            .unwrap_err();
        assert!(matches!(err, ArtifactError::MissingRequiredOutput { .. }));

        // Path traversal escape -> rejected cleanly.
        let esc = reg
            .capture_and_publish_outputs(
                &ws,
                &[NamedOutputSpec {
                    name: "escape".into(),
                    path: "../outside".into(),
                    required: true,
                }],
                &acl,
                "t1",
                "att-2",
                NodeId::from_bytes([1; 32]),
                &cas,
            )
            .unwrap_err();
        assert!(matches!(esc, ArtifactError::UnsafePath(_)));
    }
}
