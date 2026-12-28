use serde::{Deserialize, Serialize};

use crate::capability::SandboxTier;
use crate::ids::NodeId;
use crate::meta::{ArchKind, OsKind};

/// 4-state physics-aware storm backpressure level (RFC-0001 §6.3).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StormState {
    Green,
    Yellow,
    Orange,
    Red,
}

/// Authoritative node execution readiness state (unified-compute §6).
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeReadinessState {
    Joining,
    #[default]
    Ready,
    Busy,
    Draining,
    Stale,
    Quarantined,
    Offline,
}

/// Advertised guest / execution profile supported by a worker host.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct GuestProfileSpec {
    pub name: String,
    pub sandbox_tier: SandboxTier,
    pub vcpus: u32,
    pub memory_mib: u64,
    pub scratch_mib: u64,
    #[serde(default)]
    pub exclusive_host: bool,
    #[serde(default = "default_one_guest")]
    pub max_concurrent_guests: u32,
    pub os: OsKind,
    pub arch: ArchKind,
    #[serde(default)]
    pub image_digest: Option<String>,
    #[serde(default)]
    pub supported_services: Vec<String>,
}

fn default_one_guest() -> u32 {
    1
}

impl GuestProfileSpec {
    /// Standard Runski 10-vCPU, 10-GiB exclusive guest profile preserved across migration.
    pub fn runski_large_default(os: OsKind, arch: ArchKind) -> Self {
        Self {
            name: "runski-large-10c-10g".into(),
            sandbox_tier: SandboxTier::TierB,
            vcpus: 10,
            memory_mib: 10_240,
            scratch_mib: 20_480,
            exclusive_host: true,
            max_concurrent_guests: 1,
            os,
            arch,
            image_digest: None,
            supported_services: vec!["postgres".into()],
        }
    }

    /// Native Cloud Hypervisor Tier B microVM profile with negotiated vCPU/RAM ceilings.
    pub fn cloud_hypervisor_default(
        host_cpus: u32,
        max_mem_mib: u64,
        max_scratch_mib: u64,
        os: OsKind,
        arch: ArchKind,
    ) -> Self {
        Self {
            name: "tarski-ch-microvm".into(),
            sandbox_tier: SandboxTier::TierB,
            vcpus: host_cpus.clamp(2, 10),
            memory_mib: max_mem_mib.clamp(256, 10_240),
            scratch_mib: max_scratch_mib,
            exclusive_host: false,
            max_concurrent_guests: 2,
            os,
            arch,
            image_digest: None,
            supported_services: Vec::new(),
        }
    }
}

/// Live resource reservations currently held on a node, reported in gossip telemetry.
#[derive(Debug, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct NodeReservationSummary {
    #[serde(default)]
    pub active_exec_jobs: u32,
    #[serde(default)]
    pub active_infer_pools: u32,
    #[serde(default)]
    pub dram_bw_used: u32,
    #[serde(default)]
    pub frozen_batch_cgroups: u32,
    #[serde(default)]
    pub reserved_vcpus: u32,
    #[serde(default)]
    pub reserved_mem_mib: u64,
    #[serde(default)]
    pub reserved_scratch_mib: u64,
    #[serde(default)]
    pub reserved_guest_slots: u32,
    #[serde(default)]
    pub reserved_services: u32,
    #[serde(default)]
    pub exclusive_host_held: bool,
}

/// Empirical directional transfer measurement between two cluster peers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PathMeasurement {
    pub from_node: NodeId,
    pub to_node: NodeId,
    pub link_kind: LinkKind,
    pub throughput_mb_s: f64,
    pub rtt_ms: f64,
    pub sample_bytes: u64,
    pub failures: u32,
    pub measured_at_ms: u64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkKind {
    Usb4,
    Lan,
    WireGuard,
    Unknown,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct LinkTelemetry {
    pub iface: String,
    pub kind: LinkKind,
    pub ip: Option<String>,
    pub mtu: u32,
    pub link_up: bool,
    pub speed_mbps: Option<u64>,
    pub rdma_device: Option<String>,
    pub rx_bytes: u64,
    pub tx_bytes: u64,
    pub rx_errors: u64,
    pub rx_drops: u64,
}

/// Real-time coupled node hardware physics & reservation snapshot gossiped over `tarski-ctrl/1`
/// (kept out of Raft).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTelemetry {
    pub node_id: NodeId,
    pub ts_ms: u64,
    #[serde(default)]
    pub boot_id: String,
    #[serde(default)]
    pub report_seq: u64,
    #[serde(default)]
    pub host_cpus: u32,
    pub mem_total_mib: u64,
    pub mem_avail_mib: u64,
    #[serde(default)]
    pub scratch_avail_mib: u64,
    pub psi_mem_some_avg10: f32,
    pub psi_mem_full_avg10: f32,
    pub vram_limit_pct: Option<u8>,
    pub vram_budget_mib: u64,
    pub temp_soc_c: Option<f32>,
    pub temp_vrm_c: Option<f32>,
    pub temp_nvme_c: Option<f32>,
    pub thermal_pressure: String,
    pub fan_rpm: Option<u32>,
    pub cpu_load_1m: f32,
    pub links: Vec<LinkTelemetry>,
    pub storm_state: StormState,
    pub daemon_rss_kib: Option<u64>,
    #[serde(default)]
    pub readiness: NodeReadinessState,
    #[serde(default)]
    pub reservations: NodeReservationSummary,
    #[serde(default)]
    pub guest_profiles: Vec<GuestProfileSpec>,
    #[serde(default)]
    pub sandbox_tiers: Vec<SandboxTier>,
    #[serde(default)]
    pub services: Vec<String>,
}

/// Planned point-to-point USB4 `/30` hop (RFC-0001 §7.2).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct Usb4HopPlan {
    pub hop_index: usize,
    pub left_node: NodeId,
    pub left_name: String,
    pub right_node: NodeId,
    pub right_name: String,
    pub subnet: String,
    pub left_ip: String,
    pub right_ip: String,
    pub mtu: u32,
    pub rdma_mode: String,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct FabricPlan {
    pub links: Vec<Usb4HopPlan>,
    pub static_routes: Vec<(NodeId, Vec<String>)>,
    pub linux_tuning_cmds: Vec<String>,
}
