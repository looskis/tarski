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

/// FastCDC-chunked file entry inside a CoW workspace Merkle manifest.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceFileEntry {
    pub path: String,
    pub size: u64,
    pub mode: u32,
    pub digest: Digest,
    pub chunks: Vec<Digest>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceManifest {
    pub manifest_digest: Digest,
    pub files: Vec<WorkspaceFileEntry>,
    pub total_bytes: u64,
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
