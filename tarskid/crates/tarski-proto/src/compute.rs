use serde::{Deserialize, Serialize};

use crate::capability::{InferTier, SandboxTier};
use crate::ids::{JobId, NodeId, SnapId, TenantId, WorkspaceId};
use crate::telemetry::StormState;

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

/// Sandboxed tool execution request (`tarski-execd`, RFC-0001 §6.2).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecRequest {
    pub tenant_id: TenantId,
    pub job_id: Option<JobId>,
    pub workspace_id: Option<WorkspaceId>,
    pub command: Vec<String>,
    pub sandbox: SandboxTier,
    pub priority: PriorityClass,
    pub egress_allow: Vec<String>,
    pub timeout_secs: u64,
    pub memory_max_mib: u64,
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
}

/// Live coupled resource & storm-backpressure state reported by `tarski-sched`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeScheduleSnapshot {
    pub node_id: NodeId,
    pub node_name: String,
    pub storm_state: StormState,
    pub dram_bw_used: u32,
    pub dram_bw_budget: u32,
    pub mem_avail_mib: u64,
    pub vram_budget_mib: u64,
    pub active_exec_jobs: u32,
    pub active_infer_pools: u32,
    pub schedulable: bool,
    pub frozen_batch_cgroups: u32,
}
