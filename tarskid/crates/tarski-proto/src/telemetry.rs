use serde::{Deserialize, Serialize};

use crate::ids::NodeId;

/// 4-state physics-aware storm backpressure level (RFC-0001 §6.3).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StormState {
    Green,
    Yellow,
    Orange,
    Red,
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

/// Real-time coupled node hardware physics snapshot gossiped over `tarski-ctrl/1` (kept out of Raft).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeTelemetry {
    pub node_id: NodeId,
    pub ts_ms: u64,
    pub mem_total_mib: u64,
    pub mem_avail_mib: u64,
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
