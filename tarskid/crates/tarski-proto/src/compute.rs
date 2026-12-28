use serde::{Deserialize, Serialize};

use crate::capability::{InferTier, SandboxTier};
use crate::ids::{JobId, NodeId, SnapId, TenantId, WorkspaceId};
use crate::meta::{ArchKind, OsKind};
use crate::storage::{ArtifactManifest, InputBinding, NamedOutputSpec};
use crate::telemetry::{GuestProfileSpec, NodeReadinessState, StormState};

/// Versioned resource & execution contract identifier between Tarski and worker backends (e.g. Runski).
pub const EXEC_CONTRACT_VERSION: u32 = 1;

fn default_contract_version() -> u32 {
    EXEC_CONTRACT_VERSION
}

/// Workload scheduling priority class (RFC-0001 §6.1).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorityClass {
    /// Human voice/text interactive sessions.
    P0Interactive,
    /// Foreground single-agent reasoning/tool steps.
    P1ForegroundAgent,
    /// Parallel continuous-batching agent swarms.
    P2SwarmBatch,
    /// Background maintenance / indexing / low-priority builds.
    P3Background,
}

/// Durable three-level execution identity (`run`, `task`, `attempt`) plus monotonic fencing generation.
#[derive(Debug, Clone, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub struct AttemptIdentity {
    pub run_id: String,
    pub task_id: String,
    pub attempt_id: String,
    pub owner_generation: u64,
}

/// Explicit per-task resource & platform contract negotiated before execution.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ResourceRequirements {
    #[serde(default = "default_cpu_slots")]
    pub cpu_slots: u32,
    #[serde(default = "default_mem_mib")]
    pub memory_mib: u64,
    #[serde(default)]
    pub scratch_mib: u64,
    #[serde(default = "default_dram_bw")]
    pub dram_bw_cost: u32,
    #[serde(default)]
    pub guest_profile: Option<String>,
    #[serde(default)]
    pub exclusive_host: bool,
    #[serde(default)]
    pub required_services: Vec<String>,
    #[serde(default)]
    pub required_os: Option<OsKind>,
    #[serde(default)]
    pub required_arch: Option<ArchKind>,
}

fn default_cpu_slots() -> u32 {
    1
}

fn default_mem_mib() -> u64 {
    1024
}

fn default_dram_bw() -> u32 {
    30
}

impl Default for ResourceRequirements {
    fn default() -> Self {
        Self {
            cpu_slots: 1,
            memory_mib: 1024,
            scratch_mib: 0,
            dram_bw_cost: 30,
            guest_profile: None,
            exclusive_host: false,
            required_services: Vec::new(),
            required_os: None,
            required_arch: None,
        }
    }
}

/// Reservation handshake offer sent by the coordinator to a candidate worker before staging/exec.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReservationOffer {
    #[serde(default = "default_contract_version")]
    pub contract_version: u32,
    pub attempt: AttemptIdentity,
    pub tenant_id: TenantId,
    pub node_id: NodeId,
    pub sandbox: SandboxTier,
    pub priority: PriorityClass,
    pub resources: ResourceRequirements,
    pub lease_ttl_secs: u64,
    pub issued_at_ms: u64,
}

/// Worker-signed/acknowledged reservation receipt bounding guest allocation until expiry.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReservationReceipt {
    pub reservation_id: String,
    pub node_id: NodeId,
    pub boot_id: String,
    pub attempt: AttemptIdentity,
    pub granted_profile: Option<GuestProfileSpec>,
    pub expires_at_ms: u64,
}

/// Explicit rejection returned when a worker declines a reservation offer.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ReservationRejection {
    pub reason: String,
    pub retryable: bool,
    pub readiness: NodeReadinessState,
}

/// Failure classification distinguishing assertion/compile failures from retryable infrastructure faults.
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    TaskFailed,
    Timeout,
    ResourceExhausted,
    InvalidOutput,
    MissingInput,
    WorkerUnresponsive,
    Cancelled,
    PolicyRejected,
    Infrastructure,
}

impl FailureClass {
    pub fn is_infrastructure_retryable(self) -> bool {
        matches!(self, Self::WorkerUnresponsive | Self::Infrastructure)
    }
}

/// Verified hardware-specific model architecture profile (supersedes `tools/tarski-cluster.py`).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelArchProfile {
    Gemma4,
    Inkling2,
    Qwen,
    Generic,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferBackendKind {
    LlamaCppLocal,
    LlamaCppDistributedVulkanLayer,
    LlamaCppDistributedCpuTensor,
    LlamaCppDistributedMetal,
    MlxMacOs,
    ExternalHttp,
}

/// Request to launch or register a resident multi-tenant inference pool.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct InferPoolSpec {
    pub pool_id: String,
    pub tier: InferTier,
    pub model_slug: String,
    pub arch: ModelArchProfile,
    pub backend: InferBackendKind,
    pub slots: u32,
    pub ctx_size: u32,
    /// Optional external base URL (e.g. `http://127.0.0.1:18080`) when attaching to an already
    /// running `llama-server` or `mlx_lm.server`, or managed automatically when `None`.
    pub endpoint_url: Option<String>,
    /// Peer `ggml-rpc-server` endpoints (real USB4/mesh IPs, never `127.0.0.1`) for distributed pools.
    pub rpc_endpoints: Vec<String>,
    /// Explicit local path to `.gguf` (otherwise auto-resolved from CAS `models/<model_slug>`).
    pub model_path: Option<String>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct InferPoolStatus {
    pub spec: InferPoolSpec,
    pub running: bool,
    pub managed_pid: Option<u32>,
    pub endpoint_url: String,
    pub active_slots: u32,
    pub total_requests: u64,
    pub kv_erases_performed: u64,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct InferRequest {
    pub tenant_id: TenantId,
    pub job_id: Option<JobId>,
    pub tier: InferTier,
    pub priority: PriorityClass,
    pub model_hint: Option<String>,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: u32,
    pub temperature_tenths: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferReply {
    pub pool_id: String,
    pub model: String,
    pub content: String,
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub elapsed_ms: u64,
    pub tok_per_sec: f64,
    pub slot_erased_for_tenant_isolation: bool,
}

/// Sandboxed tool execution request (`tarski-execd`, RFC-0001 §6.2 + unified-compute §7).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecRequest {
    #[serde(default = "default_contract_version")]
    pub contract_version: u32,
    pub tenant_id: TenantId,
    pub job_id: Option<JobId>,
    #[serde(default)]
    pub attempt: Option<AttemptIdentity>,
    pub workspace_id: Option<WorkspaceId>,
    pub command: Vec<String>,
    pub sandbox: SandboxTier,
    pub priority: PriorityClass,
    pub egress_allow: Vec<String>,
    pub timeout_secs: u64,
    pub memory_max_mib: u64,
    #[serde(default)]
    pub resources: Option<ResourceRequirements>,
    #[serde(default)]
    pub inputs: Vec<InputBinding>,
    #[serde(default)]
    pub outputs: Vec<NamedOutputSpec>,
    pub env: Vec<(String, String)>,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecResult {
    pub executed_on: NodeId,
    pub sandbox_used: String,
    pub exit_code: i32,
    pub stdout: String,
    pub stderr: String,
    pub elapsed_ms: u64,
    pub timed_out: bool,
    pub output_snap_id: Option<SnapId>,
    #[serde(default)]
    pub committed_outputs: Vec<ArtifactManifest>,
    #[serde(default)]
    pub failure_class: Option<FailureClass>,
}

/// Live coupled resource, freshness & storm-backpressure state reported by `tarski-sched`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeScheduleSnapshot {
    pub node_id: NodeId,
    pub node_name: String,
    pub storm_state: StormState,
    #[serde(default)]
    pub readiness: NodeReadinessState,
    #[serde(default)]
    pub boot_id: String,
    #[serde(default)]
    pub report_seq: u64,
    #[serde(default)]
    pub telemetry_age_ms: Option<u64>,
    #[serde(default)]
    pub host_cpus: u32,
    #[serde(default)]
    pub reserved_vcpus: u32,
    pub dram_bw_used: u32,
    pub dram_bw_budget: u32,
    pub mem_avail_mib: u64,
    #[serde(default)]
    pub reserved_mem_mib: u64,
    #[serde(default)]
    pub scratch_avail_mib: u64,
    #[serde(default)]
    pub reserved_scratch_mib: u64,
    pub vram_budget_mib: u64,
    pub active_exec_jobs: u32,
    pub active_infer_pools: u32,
    #[serde(default)]
    pub reserved_guest_slots: u32,
    #[serde(default)]
    pub exclusive_host_held: bool,
    pub schedulable: bool,
    pub frozen_batch_cgroups: u32,
    #[serde(default)]
    pub guest_profiles: Vec<GuestProfileSpec>,
    #[serde(default)]
    pub sandbox_tiers: Vec<SandboxTier>,
    #[serde(default)]
    pub services: Vec<String>,
    #[serde(default)]
    pub exclusion_reason: Option<String>,
}
