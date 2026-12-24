use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tarski_proto::{
    InferTier, NodeId, NodeRole, NodeScheduleSnapshot, NodeTelemetry, PriorityClass, RaftNodeInfo,
    SandboxTier, StormState,
};
use tracing::{debug, warn};

/// Coupled unified DRAM-bandwidth points per Apple Silicon / unified-memory node (RFC-0001 §6.3).
pub const DRAM_BW_BUDGET: u32 = 100;
pub const COST_INFER_SWARM_BATCH: u32 = 75;
pub const COST_INFER_HEAVY_REASON: u32 = 70;
pub const COST_INFER_INSTANT: u32 = 40;
pub const COST_EXEC_JOB: u32 = 30;

const RED_RECOVERY_HOLD: Duration = Duration::from_secs(15);
const RED_RECOVERY_TEMP_C: f32 = 74.0;
const RED_RECOVERY_MEM_MIB: u64 = 2048;

pub fn dram_cost_for_tier(tier: InferTier) -> u32 {
    match tier {
        InferTier::Instant => COST_INFER_INSTANT,
        InferTier::SwarmBatch => COST_INFER_SWARM_BATCH,
        InferTier::HeavyReason => COST_INFER_HEAVY_REASON,
    }
}

#[derive(Debug, Clone)]
struct LocalReservationState {
    storm_state: StormState,
    red_locked_until: Option<Instant>,
    red_cool_since: Option<Instant>,
    active_exec_jobs: u32,
    active_infer_pools: u32,
    dram_bw_used: u32,
    frozen_batch_cgroups: u32,
    governor_performance: bool,
}

impl Default for LocalReservationState {
    fn default() -> Self {
        Self {
            storm_state: StormState::Green,
            red_locked_until: None,
            red_cool_since: None,
            active_exec_jobs: 0,
            active_infer_pools: 0,
            dram_bw_used: 0,
            frozen_batch_cgroups: 0,
            governor_performance: false,
        }
    }
}

/// Physics-aware storm backpressure & coupled DRAM-BW scheduler (RFC-0001 §6.3).
pub struct StormScheduler {
    local_node_id: NodeId,
    local_name: String,
    state: Mutex<LocalReservationState>,
}

/// RAII guard releasing coupled DRAM-BW points and active job counts when an exec or infer job ends.
pub struct ResourceLease<'a> {
    sched: &'a StormScheduler,
    dram_cost: u32,
    is_exec: bool,
}

impl Drop for ResourceLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.sched.state.lock() {
            guard.dram_bw_used = guard.dram_bw_used.saturating_sub(self.dram_cost);
            if self.is_exec {
                guard.active_exec_jobs = guard.active_exec_jobs.saturating_sub(1);
            } else {
                guard.active_infer_pools = guard.active_infer_pools.saturating_sub(1);
            }
        }
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum AdmissionError {
    StormBackpressure {
        state: StormState,
        reason: String,
    },
    DramBandwidthSaturated {
        used: u32,
        requested: u32,
        budget: u32,
    },
    InsufficientMemory {
        avail_mib: u64,
        required_mib: u64,
    },
}

impl std::fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StormBackpressure { state, reason } => {
                write!(f, "storm backpressure ({state:?}): {reason}")
            }
            Self::DramBandwidthSaturated {
                used,
                requested,
                budget,
            } => write!(
                f,
                "unified DRAM bandwidth budget saturated ({used}+{requested} > {budget})"
            ),
            Self::InsufficientMemory {
                avail_mib,
                required_mib,
            } => write!(
                f,
                "insufficient unified RAM ({avail_mib} MiB available < {required_mib} MiB required)"
            ),
        }
    }
}

impl StormScheduler {
    pub fn new(local_node_id: NodeId, local_name: String) -> Self {
        Self {
            local_node_id,
            local_name,
            state: Mutex::new(LocalReservationState::default()),
        }
    }

    /// Feed a fresh local `NodeTelemetry` sample into the 4-state hysteresis controller.
    ///
    /// On Linux, applies best-effort cgroup v2 batch freezing when entering `Orange`/`Red` and
    /// unfreezes when recovering back to `Green`/`Yellow`.
    pub fn on_local_telemetry(&self, sample: &NodeTelemetry) -> StormState {
        let now = Instant::now();
        let max_temp = [sample.temp_soc_c, sample.temp_vrm_c]
            .into_iter()
            .flatten()
            .reduce(f32::max);

        let (prev_state, next_state) = {
            let mut guard = self.state.lock().expect("sched lock");
            let prev = guard.storm_state;
            let raw = sample.storm_state;

            let effective = if raw == StormState::Red {
                guard.red_cool_since = None;
                guard.red_locked_until = Some(now + RED_RECOVERY_HOLD);
                StormState::Red
            } else if prev == StormState::Red {
                // Hysteresis exit: require temp < 74C & avail >= 2048 MiB continuously for 15 s.
                let cool_enough = max_temp.is_none_or(|t| t < RED_RECOVERY_TEMP_C)
                    && sample.mem_avail_mib >= RED_RECOVERY_MEM_MIB
                    && sample.thermal_pressure == "nominal";
                if cool_enough {
                    let since = *guard.red_cool_since.get_or_insert(now);
                    if now.duration_since(since) >= RED_RECOVERY_HOLD {
                        guard.red_locked_until = None;
                        guard.red_cool_since = None;
                        raw
                    } else {
                        StormState::Red
                    }
                } else {
                    guard.red_cool_since = None;
                    StormState::Red
                }
            } else {
                raw
            };
            guard.storm_state = effective;
            (prev, effective)
        };

        if prev_state != next_state {
            warn!(
                node = %self.local_name,
                from = ?prev_state,
                to = ?next_state,
                avail_mib = sample.mem_avail_mib,
                temp = ?max_temp,
                "storm backpressure state transition"
            );
            let should_freeze = matches!(next_state, StormState::Orange | StormState::Red);
            let frozen = apply_linux_batch_freeze(should_freeze);
            if let Ok(mut guard) = self.state.lock() {
                guard.frozen_batch_cgroups = frozen;
            }
            if next_state == StormState::Red {
                apply_linux_governor(false);
                if let Ok(mut guard) = self.state.lock() {
                    guard.governor_performance = false;
                }
            }
        }
        next_state
    }

    /// Coordinate Linux `cpufreq` governor (`performance` capped at 3.924 GHz during active
    /// distributed inference, relaxing back to `schedutil` when idle or thermally pressured).
    pub fn sync_governor_for_inference(&self, active_distributed: bool) {
        let mut guard = self.state.lock().expect("sched lock");
        let want_perf = active_distributed
            && matches!(guard.storm_state, StormState::Green | StormState::Yellow);
        if want_perf != guard.governor_performance {
            apply_linux_governor(want_perf);
            guard.governor_performance = want_perf;
        }
    }

    pub fn current_storm_state(&self) -> StormState {
        self.state.lock().expect("sched lock").storm_state
    }

    /// Try to admit a local sandboxed execution job, returning an RAII `ResourceLease`.
    pub fn try_admit_exec(
        &self,
        priority: PriorityClass,
        mem_needed_mib: u64,
        latest_telemetry: Option<&NodeTelemetry>,
    ) -> Result<ResourceLease<'_>, AdmissionError> {
        let mut guard = self.state.lock().expect("sched lock");
        let storm = guard.storm_state;
        match storm {
            StormState::Red if priority != PriorityClass::P0Interactive => {
                return Err(AdmissionError::StormBackpressure {
                    state: storm,
                    reason: "node is draining in RED state".into(),
                });
            }
            StormState::Orange
                if matches!(
                    priority,
                    PriorityClass::P2SwarmBatch | PriorityClass::P3Background
                ) =>
            {
                return Err(AdmissionError::StormBackpressure {
                    state: storm,
                    reason: "batch execution suspended in ORANGE state".into(),
                });
            }
            StormState::Yellow if priority == PriorityClass::P3Background => {
                return Err(AdmissionError::StormBackpressure {
                    state: storm,
                    reason: "background execution deferred in YELLOW state".into(),
                });
            }
            _ => {}
        }

        if let Some(tel) = latest_telemetry
            && tel.mem_avail_mib > 0
            && tel.mem_avail_mib < mem_needed_mib.saturating_add(512)
            && priority != PriorityClass::P0Interactive
        {
            return Err(AdmissionError::InsufficientMemory {
                avail_mib: tel.mem_avail_mib,
                required_mib: mem_needed_mib.saturating_add(512),
            });
        }

        // Enforce coupled unified DRAM-BW budget for non-interactive batch work so heavy compiles
        // don't collapse active inference on the same 125 GB/s DRAM bus.
        let cost = COST_EXEC_JOB;
        if priority != PriorityClass::P0Interactive
            && guard.dram_bw_used.saturating_add(cost) > DRAM_BW_BUDGET
        {
            return Err(AdmissionError::DramBandwidthSaturated {
                used: guard.dram_bw_used,
                requested: cost,
                budget: DRAM_BW_BUDGET,
            });
        }

        guard.dram_bw_used = guard.dram_bw_used.saturating_add(cost);
        guard.active_exec_jobs = guard.active_exec_jobs.saturating_add(1);
        Ok(ResourceLease {
            sched: self,
            dram_cost: cost,
            is_exec: true,
        })
    }

    /// Record active resident inference pools so coupled DRAM-BW budgeting accounts for them.
    pub fn set_active_infer_pools(&self, pool_tiers: &[InferTier]) {
        let mut guard = self.state.lock().expect("sched lock");
        let exec_bw = guard.active_exec_jobs.saturating_mul(COST_EXEC_JOB);
        let infer_bw: u32 = pool_tiers.iter().map(|t| dram_cost_for_tier(*t)).sum();
        guard.active_infer_pools = pool_tiers.len() as u32;
        guard.dram_bw_used = exec_bw.saturating_add(infer_bw).min(DRAM_BW_BUDGET * 2);
    }

    /// Build cluster-wide schedule visibility snapshot for `tarski sched status`.
    pub fn cluster_snapshot(
        &self,
        nodes: &[RaftNodeInfo],
        telemetry: &HashMap<NodeId, NodeTelemetry>,
    ) -> Vec<NodeScheduleSnapshot> {
        let local = self.state.lock().expect("sched lock").clone();
        let mut out = Vec::with_capacity(nodes.len());
        for n in nodes {
            let tel = telemetry.get(&n.node_id);
            let is_local = n.node_id == self.local_node_id;
            let storm = if is_local {
                local.storm_state
            } else {
                tel.map(|t| t.storm_state).unwrap_or(StormState::Green)
            };
            out.push(NodeScheduleSnapshot {
                node_id: n.node_id,
                node_name: n.name.clone(),
                storm_state: storm,
                dram_bw_used: if is_local { local.dram_bw_used } else { 0 },
                dram_bw_budget: DRAM_BW_BUDGET,
                mem_avail_mib: tel
                    .map(|t| t.mem_avail_mib)
                    .unwrap_or(n.profile.usable_ram_mib),
                vram_budget_mib: tel.map(|t| t.vram_budget_mib).unwrap_or(n.profile.vram_mib),
                active_exec_jobs: if is_local { local.active_exec_jobs } else { 0 },
                active_infer_pools: if is_local {
                    local.active_infer_pools
                } else {
                    0
                },
                schedulable: storm != StormState::Red,
                frozen_batch_cgroups: if is_local {
                    local.frozen_batch_cgroups
                } else {
                    0
                },
            });
        }
        out.sort_by(|a, b| a.node_name.cmp(&b.node_name));
        out
    }

    /// Pick the healthiest cluster node for a sandboxed execution job (preferring headless Worker
    /// nodes with GREEN thermal/memory headroom over interactive Workstations).
    pub fn pick_exec_node(
        &self,
        nodes: &[RaftNodeInfo],
        telemetry: &HashMap<NodeId, NodeTelemetry>,
        priority: PriorityClass,
        sandbox: SandboxTier,
        explicit_target: Option<NodeId>,
    ) -> Option<NodeId> {
        if let Some(target) = explicit_target {
            return Some(target);
        }
        let local_state = self.state.lock().expect("sched lock").clone();
        let mut best: Option<(i64, NodeId)> = None;

        for n in nodes {
            // For Tier B microVM, prefer nodes advertising TierB (still allow fallback if none advertise).
            let supports_tier = n.profile.sandbox_tiers.contains(&sandbox);
            let tel = telemetry.get(&n.node_id);
            let is_local = n.node_id == self.local_node_id;
            let storm = if is_local {
                local_state.storm_state
            } else {
                tel.map(|t| t.storm_state).unwrap_or(StormState::Green)
            };

            if storm == StormState::Red && priority != PriorityClass::P0Interactive {
                continue;
            }
            if storm == StormState::Orange
                && matches!(
                    priority,
                    PriorityClass::P2SwarmBatch | PriorityClass::P3Background
                )
            {
                continue;
            }

            let mut score: i64 = 0;
            if supports_tier {
                score += 10_000;
            }
            // Prefer headless Worker nodes over interactive Workstations for heavy tool runs!
            if n.profile.role == NodeRole::Worker {
                score += 2_000;
            }
            score += match storm {
                StormState::Green => 5_000,
                StormState::Yellow => 2_000,
                StormState::Orange => 500,
                StormState::Red => -10_000,
            };
            let avail_mib = tel
                .map(|t| t.mem_avail_mib)
                .unwrap_or(n.profile.usable_ram_mib) as i64;
            score += (avail_mib / 64).min(2_000);
            if is_local {
                let bw_headroom = DRAM_BW_BUDGET.saturating_sub(local_state.dram_bw_used) as i64;
                score += bw_headroom * 15;
            } else {
                score += 750;
            }

            if let Some(t) = tel {
                if let Some(temp) = t.temp_soc_c {
                    score += ((90.0 - temp).max(0.0) * 20.0) as i64;
                }
                score -= (t.cpu_load_1m * 100.0) as i64;
            }

            if best.is_none_or(|(best_score, _)| score > best_score) {
                best = Some((score, n.node_id));
            }
        }
        best.map(|(_, id)| id).or(Some(self.local_node_id))
    }
}

/// Best-effort Linux cgroups v2 freeze/unfreeze of batch job slices under `/sys/fs/cgroup/tarski.slice/batch/`.
fn apply_linux_batch_freeze(freeze: bool) -> u32 {
    #[cfg(target_os = "linux")]
    {
        let root = std::path::Path::new("/sys/fs/cgroup/tarski.slice/batch");
        let Ok(entries) = std::fs::read_dir(root) else {
            return 0;
        };
        let val = if freeze { "1" } else { "0" };
        let mut count = 0u32;
        for e in entries.flatten() {
            let f = e.path().join("cgroup.freeze");
            if f.exists() && std::fs::write(&f, val).is_ok() {
                count += 1;
            }
        }
        count
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = freeze;
        0
    }
}

/// Best-effort Linux cpufreq governor toggle (RFC-0001 §2.1 & §6.3: `performance` at 3.924 GHz
/// sustained ceiling during distributed decode, relaxing to `schedutil` when idle).
fn apply_linux_governor(performance: bool) {
    #[cfg(target_os = "linux")]
    {
        let gov = if performance {
            "performance"
        } else {
            "schedutil"
        };
        let root = std::path::Path::new("/sys/devices/system/cpu/cpufreq");
        let Ok(entries) = std::fs::read_dir(root) else {
            return;
        };
        for e in entries.flatten() {
            let p = e.path();
            let gov_file = p.join("scaling_governor");
            if gov_file.exists() {
                let _ = std::fs::write(&gov_file, gov);
            }
        }
        if performance {
            let cap = root.join("policy0/scaling_max_freq");
            if cap.exists() {
                let _ = std::fs::write(&cap, "3924000");
            }
        }
        debug!(governor = gov, "updated linux cpufreq governor");
    }
    #[cfg(not(target_os = "linux"))]
    {
        debug!(
            performance,
            "cpufreq governor toggle is a no-op on non-Linux"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_proto::{NodeProfile, RaftRole};

    fn dummy_telemetry(
        node_id: NodeId,
        storm: StormState,
        avail_mib: u64,
        temp: Option<f32>,
    ) -> NodeTelemetry {
        NodeTelemetry {
            node_id,
            ts_ms: 1,
            mem_total_mib: 16384,
            mem_avail_mib: avail_mib,
            psi_mem_some_avg10: 0.0,
            psi_mem_full_avg10: 0.0,
            vram_limit_pct: Some(80),
            vram_budget_mib: 12288,
            temp_soc_c: temp,
            temp_vrm_c: None,
            temp_nvme_c: None,
            thermal_pressure: "nominal".into(),
            fan_rpm: None,
            cpu_load_1m: 0.5,
            links: Vec::new(),
            storm_state: storm,
            daemon_rss_kib: Some(12000),
        }
    }

    #[test]
    fn storm_scheduler_enforces_dram_budget_and_orange_backpressure() {
        let nid = NodeId::from_bytes([1; 32]);
        let sched = StormScheduler::new(nid, "mini-1".into());
        let green = dummy_telemetry(nid, StormState::Green, 8192, Some(60.0));
        assert_eq!(sched.on_local_telemetry(&green), StormState::Green);

        // Resident SwarmBatch inference takes 75 DRAM-BW pts -> leaves 25 pts (< 30 for P2 exec).
        sched.set_active_infer_pools(&[InferTier::SwarmBatch]);
        let batch_err = sched
            .try_admit_exec(PriorityClass::P2SwarmBatch, 512, Some(&green))
            .err()
            .unwrap();
        assert!(matches!(
            batch_err,
            AdmissionError::DramBandwidthSaturated { .. }
        ));

        // P0Interactive is still protected and admitted!
        let _p0 = sched
            .try_admit_exec(PriorityClass::P0Interactive, 256, Some(&green))
            .unwrap();

        // Transition to ORANGE suspends P2/P3 batch work immediately.
        sched.set_active_infer_pools(&[]);
        let orange = dummy_telemetry(nid, StormState::Orange, 900, Some(84.5));
        assert_eq!(sched.on_local_telemetry(&orange), StormState::Orange);
        assert!(matches!(
            sched.try_admit_exec(PriorityClass::P2SwarmBatch, 256, Some(&orange)),
            Err(AdmissionError::StormBackpressure {
                state: StormState::Orange,
                ..
            })
        ));
    }

    #[test]
    fn placement_prefers_cool_headless_worker_over_hot_workstation() {
        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let sched = StormScheduler::new(n1, "workstation-1".into());

        let nodes = vec![
            RaftNodeInfo {
                node_id: n1,
                name: "workstation-1".into(),
                ctrl_addr: "10.42.0.1:7420".into(),
                raft_role: RaftRole::Voter,
                profile: NodeProfile::detect_local(NodeRole::Workstation),
                joined_at_ms: 0,
            },
            RaftNodeInfo {
                node_id: n2,
                name: "worker-2".into(),
                ctrl_addr: "10.42.0.2:7420".into(),
                raft_role: RaftRole::Voter,
                profile: NodeProfile::detect_local(NodeRole::Worker),
                joined_at_ms: 0,
            },
        ];
        let mut tel = HashMap::new();
        tel.insert(
            n1,
            dummy_telemetry(n1, StormState::Yellow, 2500, Some(80.0)),
        );
        tel.insert(
            n2,
            dummy_telemetry(n2, StormState::Green, 11000, Some(54.0)),
        );

        let picked = sched.pick_exec_node(
            &nodes,
            &tel,
            PriorityClass::P2SwarmBatch,
            SandboxTier::TierA,
            None,
        );
        assert_eq!(picked, Some(n2));
    }
}
