use serde::{Deserialize, Serialize};

use crate::ids::{Digest, NodeId, SnapId, TenantId, WorkspaceId};

/// ALPN for high-throughput TCP+TLS 1.3 CAS bulk streaming (RFC-0001 §4).
pub const ALPN_CAS: &[u8] = b"tarski-cas/1";

/// Fixed 4 MiB chunk size for immutable GGUF / disk image blobs (zero-copy mmap + range streaming).
pub const BLOB_CHUNK_SIZE: usize = 4 * 1024 * 1024;

/// Content-addressed manifest indexing 4 MiB BLAKE3 chunks over a single contiguous blob file.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct BlobManifest {
    pub manifest_digest: Digest,
    pub total_bytes: u64,
    pub chunk_size: u32,
    pub chunks: Vec<Digest>,
    pub original_name: Option<String>,
}

/// Named model blob entry replicated in OpenRaft (`models` table).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ModelRecord {
    pub slug: String,
    pub manifest_digest: Digest,
    pub total_bytes: u64,
    pub chunk_count: u32,
    pub created_at_ms: u64,
}

/// Cluster-wide summary of a CAS blob / model.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct CasBlobInfo {
    pub manifest_digest: Digest,
    pub slug: Option<String>,
    pub total_bytes: u64,
    pub chunk_count: u32,
    pub local_present: bool,
    pub holders: Vec<NodeId>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CasPullResult {
    pub manifest_digest: Digest,
    pub total_bytes: u64,
    pub transferred_bytes: u64,
    pub chunks_fetched: u32,
    pub chunks_reused: u32,
    pub elapsed_ms: u64,
    pub throughput_mb_s: f64,
    pub materialized_path: Option<String>,
}

/// Lossless filesystem entry type for workspace & task artifact trees.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceEntryKind {
    #[default]
    Regular,
    Symlink {
        target: String,
    },
    Directory,
}

/// FastCDC-chunked file/symlink/dir entry inside a CoW workspace or task artifact Merkle manifest.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceFileEntry {
    pub path: String,
    pub size: u64,
    pub mode: u32,
    pub digest: Digest,
    pub chunks: Vec<Digest>,
    #[serde(default)]
    pub kind: WorkspaceEntryKind,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceManifest {
    pub manifest_digest: Digest,
    pub files: Vec<WorkspaceFileEntry>,
    pub total_bytes: u64,
}

/// Declared output contract for a task attempt (unified-compute §7 & §10).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct NamedOutputSpec {
    pub name: String,
    /// Relative path (file or directory subtree) inside the task workspace.
    pub path: String,
    #[serde(default = "default_required_true")]
    pub required: bool,
}

fn default_required_true() -> bool {
    true
}

/// Immutable input binding attaching an accepted producer artifact into a consumer workspace.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct InputBinding {
    pub name: String,
    pub artifact_digest: Digest,
    /// Relative mount destination inside the consumer workspace.
    pub mount_path: String,
    pub producer_run_id: String,
    pub producer_task_id: String,
    pub producer_attempt_id: String,
}

/// Tenant- and run-scoped authorization scope for an immutable task artifact.
/// Mere knowledge of an `artifact_digest` never grants read/pull permission.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ArtifactAcl {
    pub tenant_id: TenantId,
    pub run_id: String,
    /// Explicit consumer task IDs allowed to read this artifact (`["*"]` = any task in the same tenant+run).
    #[serde(default)]
    pub authorized_consumers: Vec<String>,
}

impl ArtifactAcl {
    pub fn permits(&self, tenant_id: TenantId, run_id: &str, consumer_task_id: &str) -> bool {
        if self.tenant_id != tenant_id || self.run_id != run_id {
            return false;
        }
        self.authorized_consumers.is_empty()
            || self
                .authorized_consumers
                .iter()
                .any(|c| c == "*" || c == consumer_task_id)
    }
}

/// Immutable, content-addressed task output manifest published only after full capture & verification.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ArtifactManifest {
    pub artifact_digest: Digest,
    pub name: String,
    pub acl: ArtifactAcl,
    pub producer_task_id: String,
    pub producer_attempt_id: String,
    pub producer_node: NodeId,
    pub files: Vec<WorkspaceFileEntry>,
    pub total_bytes: u64,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceRecord {
    pub id: WorkspaceId,
    pub tenant_id: TenantId,
    pub name: String,
    pub parent_workspace_id: Option<WorkspaceId>,
    pub head_snap_id: Option<SnapId>,
    pub origin_node: NodeId,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceSnapRecord {
    pub snap_id: SnapId,
    pub workspace_id: WorkspaceId,
    pub parent_snap_id: Option<SnapId>,
    pub manifest_digest: Digest,
    pub label: String,
    pub file_count: u32,
    pub total_bytes: u64,
    pub origin_node: NodeId,
    pub created_at_ms: u64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiffChangeKind {
    Added,
    Modified,
    Deleted,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceDiffEntry {
    pub path: String,
    pub kind: DiffChangeKind,
    pub old_size: Option<u64>,
    pub new_size: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceSyncResult {
    pub workspace_id: WorkspaceId,
    pub snap_id: SnapId,
    pub target_node: NodeId,
    pub total_files: u32,
    pub changed_files: u32,
    pub chunks_sent: u32,
    pub chunks_skipped: u32,
    pub bytes_sent: u64,
    pub total_bytes: u64,
    pub elapsed_ms: u64,
    pub throughput_mb_s: f64,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct MergeConflict {
    pub path: String,
    pub base_digest: Option<Digest>,
    pub src_digest: Option<Digest>,
    pub dst_digest: Option<Digest>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceMergeResult {
    pub src_ws: WorkspaceId,
    pub dst_ws: WorkspaceId,
    pub lca_snap: Option<SnapId>,
    pub merged_snap: Option<SnapId>,
    pub applied_files: Vec<String>,
    pub conflicts: Vec<MergeConflict>,
}
