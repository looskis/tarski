use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::capability::SandboxTier;
use crate::ids::{Digest, JobId, NodeId, SnapId, TenantId};
use crate::storage::{ModelRecord, WorkspaceRecord, WorkspaceSnapRecord};

pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeRole {
    Workstation,
    Worker,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OsKind {
    TarskiLinux,
    Linux,
    MacOs,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchKind {
    Aarch64,
    X86_64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EngineKind {
    CpuSme2,
    VulkanG18G,
    DualAne,
    Metal4,
    Cuda,
    VulkanGeneric,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CowFsKind {
    Btrfs,
    Apfs,
    Reflink,
    Copy,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RaftRole {
    Voter,
    Learner,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodeProfile {
    pub os: OsKind,
    pub arch: ArchKind,
    pub engines: Vec<EngineKind>,
    pub usable_ram_mib: u64,
    pub vram_mib: u64,
    pub cow_fs: CowFsKind,
    pub sandbox_tiers: Vec<SandboxTier>,
    pub role: NodeRole,
    pub display_attached: bool,
}

impl NodeProfile {
    /// Detect sensible defaults for the current host OS and architecture.
    pub fn detect_local(role: NodeRole) -> Self {
        let os = if cfg!(target_os = "macos") {
            OsKind::MacOs
        } else if cfg!(target_os = "linux")
            && (std::path::Path::new("/etc/tarski").exists()
                || std::path::Path::new("/sys/devices/platform/soc/580000000.gpu").exists())
        {
            OsKind::TarskiLinux
        } else {
            OsKind::Linux
        };
        let arch = if cfg!(target_arch = "aarch64") {
            ArchKind::Aarch64
        } else {
            ArchKind::X86_64
        };
        let cow_fs = match os {
            OsKind::MacOs => CowFsKind::Apfs,
            OsKind::TarskiLinux => CowFsKind::Btrfs,
            OsKind::Linux => CowFsKind::Reflink,
        };
        let engines = match (os, arch) {
            (OsKind::MacOs, ArchKind::Aarch64) => vec![EngineKind::Metal4],
            (OsKind::TarskiLinux, ArchKind::Aarch64) => {
                vec![
                    EngineKind::CpuSme2,
                    EngineKind::VulkanG18G,
                    EngineKind::DualAne,
                ]
            }
            _ => vec![EngineKind::VulkanGeneric],
        };
        Self {
            os,
            arch,
            engines,
            usable_ram_mib: 12 * 1024,
            vram_mib: 11 * 1024,
            cow_fs,
            sandbox_tiers: vec![SandboxTier::TierA],
            role,
            display_attached: matches!(role, NodeRole::Workstation),
        }
    }
}

/// OpenRaft `Node` metadata replicated in Raft membership config and the `nodes` table.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct RaftNodeInfo {
    pub node_id: NodeId,
    pub name: String,
    pub ctrl_addr: String,
    pub raft_role: RaftRole,
    pub profile: NodeProfile,
    pub joined_at_ms: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct TenantRecord {
    pub id: TenantId,
    pub name: String,
    pub quota_vram_mib: u64,
    pub quota_storage_gib: u64,
    pub priority_weight: u32,
    pub created_at_ms: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct EnrollmentTokenRecord {
    pub token_hash: Digest,
    pub role: RaftRole,
    pub expires_at_ms: u64,
    pub used_by: Option<NodeId>,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Running,
    WaitingApproval,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobChannel {
    Voice,
    Text,
    Cli,
    Cockpit,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum JobEventKind {
    Created {
        prompt: String,
        channel: JobChannel,
    },
    Amended {
        text: String,
        channel: JobChannel,
    },
    StepDispatched {
        node_id: NodeId,
        summary: String,
    },
    WorkspaceSnapshotted {
        snap_id: SnapId,
        manifest: Digest,
    },
    ApprovalRequested {
        gate: String,
        summary: String,
    },
    ApprovalResolved {
        gate: String,
        approved: bool,
        by: String,
    },
    ArtifactPublished {
        name: String,
        digest: Digest,
    },
    Finished {
        status: JobStatus,
        reason: String,
    },
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct JobEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub kind: JobEventKind,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct JobRecord {
    pub id: JobId,
    pub tenant_id: TenantId,
    pub title: String,
    pub status: JobStatus,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub events: Vec<JobEvent>,
}

/// Deterministic state-machine commands replicated through OpenRaft (`tarski-meta`).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub enum MetaCommand {
    RegisterNode(RaftNodeInfo),
    UpsertTenant(TenantRecord),
    CreateEnrollmentToken(EnrollmentTokenRecord),
    ConsumeEnrollmentToken {
        token_hash: Digest,
        node_id: NodeId,
        now_ms: u64,
    },
    BumpRevocationEpoch {
        reason: String,
        ts_ms: u64,
    },
    CreateJob {
        id: JobId,
        tenant_id: TenantId,
        title: String,
        prompt: String,
        channel: JobChannel,
        ts_ms: u64,
    },
    AppendJobEvent {
        job_id: JobId,
        kind: JobEventKind,
        ts_ms: u64,
    },
    RegisterModel(ModelRecord),
    UpsertWorkspace(WorkspaceRecord),
    RecordSnapshot(WorkspaceSnapRecord),
}

impl std::fmt::Display for MetaCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RegisterNode(n) => write!(f, "RegisterNode({})", n.node_id.short()),
            Self::UpsertTenant(t) => write!(f, "UpsertTenant({})", t.name),
            Self::CreateEnrollmentToken(t) => write!(f, "CreateEnrollmentToken({:?})", t.role),
            Self::ConsumeEnrollmentToken { node_id, .. } => {
                write!(f, "ConsumeEnrollmentToken({})", node_id.short())
            }
            Self::BumpRevocationEpoch { reason, .. } => {
                write!(f, "BumpRevocationEpoch({reason})")
            }
            Self::CreateJob { id, title, .. } => write!(f, "CreateJob({id}, {title})"),
            Self::AppendJobEvent { job_id, .. } => write!(f, "AppendJobEvent({job_id})"),
            Self::RegisterModel(m) => write!(f, "RegisterModel({})", m.slug),
            Self::UpsertWorkspace(w) => write!(f, "UpsertWorkspace({}:{})", w.id, w.name),
            Self::RecordSnapshot(s) => write!(f, "RecordSnapshot({})", s.snap_id),
        }
    }
}

/// Response returned to callers of Raft `client_write`.
#[derive(Debug, Clone, Eq, PartialEq, Default, Serialize, Deserialize)]
pub enum MetaResponse {
    #[default]
    Ack,
    Tenant(TenantRecord),
    TokenConsumed {
        role: RaftRole,
    },
    TokenRejected {
        reason: String,
    },
    RevocationEpoch(u64),
    Job(JobRecord),
    Model(ModelRecord),
    Workspace(WorkspaceRecord),
    Snapshot(WorkspaceSnapRecord),
    Error(String),
}
