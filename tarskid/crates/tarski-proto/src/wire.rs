use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

use crate::compute::{
    ExecRequest, ExecResult, InferPoolSpec, InferPoolStatus, InferReply, InferRequest,
    NodeScheduleSnapshot,
};
use crate::ids::{ClusterId, Digest, JobId, NodeId, SnapId, TenantId, WorkspaceId};
use crate::meta::{
    JobChannel, JobRecord, MetaCommand, MetaResponse, NodeProfile, OsKind, RaftNodeInfo, RaftRole,
    TenantRecord,
};
use crate::storage::{
    ArtifactManifest, BlobManifest, CasBlobInfo, CasPullResult, WorkspaceDiffEntry,
    WorkspaceManifest, WorkspaceMergeResult, WorkspaceRecord, WorkspaceSnapRecord,
    WorkspaceSyncResult,
};
use crate::telemetry::{FabricPlan, NodeTelemetry};

/// ALPN for authenticated peer-to-peer control, Raft, telemetry, and workspace negotiation.
pub const ALPN_CTRL: &[u8] = b"tarski-ctrl/1";

/// ALPN for zero-trust node enrollment (server authenticated via pinned Cluster CA fingerprint,
/// client authenticated via single-use enrollment token + CSR proof-of-possession).
pub const ALPN_ENROLL: &[u8] = b"tarski-enroll/1";

/// Hard upper bound for a single control frame (16 MiB).
pub const MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Error)]
pub enum WireError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("frame size {0} exceeds maximum {MAX_FRAME_BYTES}")]
    FrameTooLarge(usize),
    #[error("cbor encode error: {0}")]
    Encode(String),
    #[error("cbor decode error: {0}")]
    Decode(String),
}

pub fn encode_cbor<T: Serialize>(value: &T) -> Result<Vec<u8>, WireError> {
    let mut buf = Vec::new();
    ciborium::into_writer(value, &mut buf).map_err(|e| WireError::Encode(e.to_string()))?;
    Ok(buf)
}

pub fn decode_cbor<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, WireError> {
    ciborium::from_reader(bytes).map_err(|e| WireError::Decode(e.to_string()))
}

/// Write a 4-byte big-endian length-prefixed CBOR frame.
pub async fn write_frame<W, T>(writer: &mut W, msg: &T) -> Result<(), WireError>
where
    W: AsyncWrite + Unpin,
    T: Serialize,
{
    let payload = encode_cbor(msg)?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge(payload.len()));
    }
    let len = (payload.len() as u32).to_be_bytes();
    writer.write_all(&len).await?;
    writer.write_all(&payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Read a 4-byte big-endian length-prefixed CBOR frame.
pub async fn read_frame<R, T>(reader: &mut R) -> Result<T, WireError>
where
    R: AsyncRead + Unpin,
    T: DeserializeOwned,
{
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_FRAME_BYTES {
        return Err(WireError::FrameTooLarge(len));
    }
    let mut payload = vec![0u8; len];
    reader.read_exact(&mut payload).await?;
    decode_cbor(&payload)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollRequest {
    pub token: String,
    pub node_id: NodeId,
    pub node_name: String,
    pub ctrl_addr: String,
    pub csr_pem: String,
    pub profile: NodeProfile,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollResponse {
    pub cluster_id: ClusterId,
    pub ca_cert_pem: String,
    pub node_cert_pem: String,
    pub leader_id: NodeId,
    pub leader_addr: String,
    pub assigned_role: RaftRole,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WsApplySyncRequest {
    pub workspace: WorkspaceRecord,
    pub snap: WorkspaceSnapRecord,
    pub manifest: WorkspaceManifest,
    pub source_node: NodeId,
    pub source_cas_addr: String,
}

/// Authenticated peer-to-peer control RPCs sent over `tarski-ctrl/1` QUIC streams.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PeerRpcRequest {
    Ping {
        from: NodeId,
    },
    RaftAppendEntries(Vec<u8>),
    RaftVote(Vec<u8>),
    RaftPreVote(Vec<u8>),
    RaftInstallSnapshot(Vec<u8>),
    RevokeBroadcast {
        rev_epoch: u64,
    },
    ForwardMetaWrite(MetaCommand),
    /// Soft-state physics telemetry heartbeat (never written to Raft).
    TelemetryGossip(Box<NodeTelemetry>),
    /// Batch CAS chunk/blob existence probe + peer's `tarski-cas/1` bulk TCP address.
    CasStatDigests {
        digests: Vec<Digest>,
    },
    /// Fetch a `BlobManifest` by its manifest digest.
    CasGetManifest {
        manifest_digest: Digest,
    },
    /// Fetch a `WorkspaceManifest` by its manifest digest.
    WsGetManifest {
        manifest_digest: Digest,
    },
    /// Instruct a peer to pull missing FastCDC chunks over `tarski-cas/1` and hydrate a CoW snapshot.
    WsApplySync(Box<WsApplySyncRequest>),
    /// Fetch an authorized immutable task `ArtifactManifest` + peer `tarski-cas/1` address.
    ArtifactGetManifest {
        artifact_digest: Digest,
        tenant_id: TenantId,
        run_id: String,
        consumer_task_id: String,
    },
    /// Execute a sandboxed tool command on a remote peer (`tarski-execd`).
    RemoteExec(Box<ExecRequest>),
    /// Route an inference request to a remote peer hosting the target capability tier.
    RemoteInfer(Box<InferRequest>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PeerRpcResponse {
    Pong {
        node_id: NodeId,
        cluster_id: ClusterId,
        rev_epoch: u64,
    },
    RaftReply(Vec<u8>),
    Ack,
    MetaWriteResult(Result<MetaResponse, String>),
    CasHaveDigests {
        present: Vec<Digest>,
        cas_addr: String,
    },
    CasManifest(Option<BlobManifest>),
    WsManifest(Option<WorkspaceManifest>),
    WsSyncApplied {
        chunks_fetched: u32,
        chunks_skipped: u32,
        bytes_fetched: u64,
    },
    ArtifactManifest {
        manifest: Box<ArtifactManifest>,
        cas_addr: String,
    },
    ExecCompleted(Box<ExecResult>),
    InferCompleted(Box<InferReply>),
    Error(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClusterStatus {
    pub node_id: NodeId,
    pub node_name: String,
    pub cluster_id: ClusterId,
    pub ctrl_addr: String,
    pub cas_addr: String,
    pub http_addr: Option<String>,
    pub raft_state: String,
    pub leader_id: Option<NodeId>,
    pub current_term: u64,
    pub last_applied_index: Option<u64>,
    pub rev_epoch: u64,
    pub voters: Vec<NodeId>,
    pub learners: Vec<NodeId>,
    pub nodes: Vec<RaftNodeInfo>,
    pub telemetry: Vec<NodeTelemetry>,
    pub rss_kib: Option<u64>,
}

/// Local Unix socket control RPCs between `tarski` CLI / Cockpit and `tarskid`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LocalRequest {
    Status,
    MintJoinToken {
        role: RaftRole,
        ttl_secs: u64,
    },
    PromoteVoter {
        node_id: NodeId,
    },
    CreateTenant {
        name: String,
        quota_vram_mib: u64,
        quota_storage_gib: u64,
        priority_weight: u32,
    },
    ListTenants,
    CreateJob {
        tenant_id: TenantId,
        title: String,
        prompt: String,
        channel: JobChannel,
    },
    AmendJob {
        job_id: JobId,
        text: String,
        channel: JobChannel,
    },
    GetJob {
        job_id: JobId,
    },
    ListJobs {
        tenant_id: Option<TenantId>,
    },
    CancelJob {
        job_id: JobId,
        reason: String,
    },
    RevokeEpoch {
        reason: String,
    },
    // --- M1.2 Fabric ---
    FabricPlan,
    FabricTune {
        iface: String,
        irq_cpus: String,
        peer_os: Option<OsKind>,
        gpu_mem_limit_pct: Option<u8>,
        apply: bool,
    },
    // --- M1.3 CAS ---
    CasImport {
        path: String,
        slug: Option<String>,
    },
    CasList,
    CasPull {
        target: String,
        from_node: Option<NodeId>,
        materialize_path: Option<String>,
    },
    // --- M1.4 CoW Workspaces ---
    WsCreate {
        tenant_id: TenantId,
        name: String,
        from_dir: Option<String>,
    },
    WsList {
        tenant_id: Option<TenantId>,
    },
    WsPath {
        ws_id: WorkspaceId,
    },
    WsSnapshot {
        ws_id: WorkspaceId,
        label: String,
    },
    WsListSnapshots {
        ws_id: WorkspaceId,
    },
    WsFork {
        ws_id: WorkspaceId,
        snap_id: Option<SnapId>,
        new_name: String,
    },
    WsDiff {
        ws_id: WorkspaceId,
        snap_a: SnapId,
        snap_b: SnapId,
    },
    WsSync {
        ws_id: WorkspaceId,
        target_node: NodeId,
    },
    WsMerge {
        src_ws: WorkspaceId,
        dst_ws: WorkspaceId,
    },
    WsRollback {
        ws_id: WorkspaceId,
        snap_id: SnapId,
    },
    // --- Stage 2: Elastic Inference, Sandboxed Exec & Storm Scheduler ---
    InferStartPool(Box<InferPoolSpec>),
    InferStopPool {
        pool_id: String,
    },
    InferListPools,
    InferAsk(Box<InferRequest>),
    ExecRun {
        req: Box<ExecRequest>,
        target_node: Option<NodeId>,
    },
    SchedStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LocalResponse {
    Status(ClusterStatus),
    JoinToken {
        token: String,
        cluster_id: ClusterId,
        leader_addr: String,
        role: RaftRole,
        expires_at_ms: u64,
    },
    Ok,
    Tenant(TenantRecord),
    Tenants(Vec<TenantRecord>),
    Job(JobRecord),
    Jobs(Vec<JobRecord>),
    Revoked {
        rev_epoch: u64,
    },
    FabricPlan(FabricPlan),
    FabricTuneResult {
        commands: Vec<String>,
        applied: bool,
    },
    CasImported(CasBlobInfo),
    CasBlobs(Vec<CasBlobInfo>),
    CasPulled(CasPullResult),
    Workspace(WorkspaceRecord),
    Workspaces(Vec<WorkspaceRecord>),
    WorkspacePath(String),
    WorkspaceSnap(WorkspaceSnapRecord),
    WorkspaceSnaps(Vec<WorkspaceSnapRecord>),
    WorkspaceDiff(Vec<WorkspaceDiffEntry>),
    WorkspaceSynced(WorkspaceSyncResult),
    WorkspaceMerged(WorkspaceMergeResult),
    InferPool(InferPoolStatus),
    InferPools(Vec<InferPoolStatus>),
    InferReplied(Box<InferReply>),
    ExecCompleted(Box<ExecResult>),
    SchedSnapshot(Vec<NodeScheduleSnapshot>),
    Error(String),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn frame_roundtrip_over_duplex() {
        let (mut client, mut server) = tokio::io::duplex(4096);
        let req = PeerRpcRequest::Ping {
            from: NodeId::from_bytes([0x11; 32]),
        };
        write_frame(&mut client, &req).await.unwrap();
        let decoded: PeerRpcRequest = read_frame(&mut server).await.unwrap();
        match decoded {
            PeerRpcRequest::Ping { from } => assert_eq!(from, NodeId::from_bytes([0x11; 32])),
            _ => panic!("unexpected variant"),
        }
    }
}
