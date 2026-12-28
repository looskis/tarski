use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tarski_proto::{
    InferTier, NodeId, NodeReadinessState, NodeReservationSummary, NodeRole, NodeScheduleSnapshot,
    NodeTelemetry, PriorityClass, RaftNodeInfo, ResourceRequirements, SandboxTier, StormState,
};
use tracing::{debug, warn};

/// Coupled unified DRAM-bandwidth points per Apple Silicon / unified-memory node (RFC-0001 §6.3).
pub const DRAM_BW_BUDGET: u32 = 100;
pub const COST_INFER_SWARM_BATCH: u32 = 75;
pub const COST_INFER_HEAVY_REASON: u32 = 70;
pub const COST_INFER_INSTANT: u32 = 40;
pub const COST_EXEC_JOB: u32 = 30;

/// Default peer heartbeat freshness window: 3 missed 2-second gossip intervals = stale.
pub const DEFAULT_TELEMETRY_STALE_AFTER: Duration = Duration::from_secs(6);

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
    reserved_vcpus: u32,
    reserved_mem_mib: u64,
    reserved_scratch_mib: u64,
    reserved_guest_slots: u32,
    reserved_services: u32,
    exclusive_host_held: bool,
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
            reserved_vcpus: 0,
            reserved_mem_mib: 0,
            reserved_scratch_mib: 0,
            reserved_guest_slots: 0,
            reserved_services: 0,
            exclusive_host_held: false,
        }
    }
}

impl LocalReservationState {
    fn to_summary(&self) -> NodeReservationSummary {
        NodeReservationSummary {
            active_exec_jobs: self.active_exec_jobs,
            active_infer_pools: self.active_infer_pools,
            dram_bw_used: self.dram_bw_used,
            frozen_batch_cgroups: self.frozen_batch_cgroups,
            reserved_vcpus: self.reserved_vcpus,
            reserved_mem_mib: self.reserved_mem_mib,
            reserved_scratch_mib: self.reserved_scratch_mib,
            reserved_guest_slots: self.reserved_guest_slots,
            reserved_services: self.reserved_services,
            exclusive_host_held: self.exclusive_host_held,
        }
    }
}

/// Monotonically timestamped peer telemetry record (never relies on peer wall clocks).
#[derive(Debug, Clone)]
pub struct ObservedTelemetry {
    pub telemetry: NodeTelemetry,
    pub received_at: Instant,
}

/// Outcome of recording a peer's telemetry heartbeat.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HeartbeatOutcome {
    Accepted,
    RebootDetected,
    IgnoredOutOfOrder,
}

/// Explainable placement decision including exclusions and strongest rejected alternative.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PlacementDecision {
    pub chosen_node: NodeId,
    pub score: i64,
    pub reason: String,
    pub excluded: Vec<(NodeId, String)>,
    pub strongest_rejected: Option<(NodeId, i64, String)>,
}

/// Hard placement failure when no eligible node satisfies platform, freshness, or capacity rules.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct PlacementError {
    pub reason: String,
    pub excluded: Vec<(NodeId, String)>,
}

impl std::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.reason)
    }
}

impl std::error::Error for PlacementError {}

/// Physics-aware storm backpressure, freshness-checked inventory & coupled DRAM-BW scheduler.
pub struct StormScheduler {
    local_node_id: NodeId,
    local_name: String,
    stale_after: Duration,
    state: Mutex<LocalReservationState>,
    observed: Mutex<HashMap<NodeId, ObservedTelemetry>>,
}

/// RAII guard releasing coupled DRAM-BW points and active job counts when an exec or infer job ends.
pub struct ResourceLease<'a> {
    sched: &'a StormScheduler,
    dram_cost: u32,
    vcpus: u32,
    mem_mib: u64,
    scratch_mib: u64,
    exclusive_host: bool,
    is_exec: bool,
}

impl Drop for ResourceLease<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.sched.state.lock() {
            guard.dram_bw_used = guard.dram_bw_used.saturating_sub(self.dram_cost);
            guard.reserved_vcpus = guard.reserved_vcpus.saturating_sub(self.vcpus);
            guard.reserved_mem_mib = guard.reserved_mem_mib.saturating_sub(self.mem_mib);
            guard.reserved_scratch_mib =
                guard.reserved_scratch_mib.saturating_sub(self.scratch_mib);
            if self.exclusive_host {
                guard.exclusive_host_held = false;
                guard.reserved_guest_slots = guard.reserved_guest_slots.saturating_sub(1);
            }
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
    HostExclusiveBusy,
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
            Self::HostExclusiveBusy => {
                write!(f, "exclusive host guest slot is already reserved")
            }
        }
    }
}

impl StormScheduler {
    pub fn new(local_node_id: NodeId, local_name: String) -> Self {
        Self::with_stale_after(local_node_id, local_name, DEFAULT_TELEMETRY_STALE_AFTER)
    }

    pub fn with_stale_after(
        local_node_id: NodeId,
        local_name: String,
        stale_after: Duration,
    ) -> Self {
        Self {
            local_node_id,
            local_name,
            stale_after,
            state: Mutex::new(LocalReservationState::default()),
            observed: Mutex::new(HashMap::new()),
        }
    }

    /// Export current local reservation counters so `tarskid` publishes real load in gossip telemetry.
    pub fn local_reservation_summary(&self) -> NodeReservationSummary {
        self.state.lock().expect("sched lock").to_summary()
    }

    /// Synchronize worker-side host reservation counts (e.g. from `HostReservationTable`) into scheduler state.
    pub fn sync_external_reservations(&self, summary: &NodeReservationSummary) {
        let mut guard = self.state.lock().expect("sched lock");
        guard.reserved_vcpus = summary.reserved_vcpus;
        guard.reserved_mem_mib = summary.reserved_mem_mib;
        guard.reserved_scratch_mib = summary.reserved_scratch_mib;
        guard.reserved_guest_slots = summary.reserved_guest_slots;
        guard.reserved_services = summary.reserved_services;
        guard.exclusive_host_held = summary.exclusive_host_held;
    }

    /// Record a freshly received peer or local telemetry report using the receiver's monotonic clock.
    pub fn record_telemetry(&self, telemetry: NodeTelemetry, now: Instant) -> HeartbeatOutcome {
        let mut map = self.observed.lock().expect("observed lock");
        if let Some(prev) = map.get(&telemetry.node_id) {
            let same_boot = !telemetry.boot_id.is_empty()
                && !prev.telemetry.boot_id.is_empty()
                && telemetry.boot_id == prev.telemetry.boot_id;
            let rebooted = !telemetry.boot_id.is_empty()
                && !prev.telemetry.boot_id.is_empty()
                && telemetry.boot_id != prev.telemetry.boot_id;

            if same_boot
                && telemetry.report_seq > 0
                && prev.telemetry.report_seq > 0
                && telemetry.report_seq <= prev.telemetry.report_seq
            {
                return HeartbeatOutcome::IgnoredOutOfOrder;
            }
            let outcome = if rebooted {
                HeartbeatOutcome::RebootDetected
            } else {
                HeartbeatOutcome::Accepted
            };
            map.insert(
                telemetry.node_id,
                ObservedTelemetry {
                    telemetry,
                    received_at: now,
                },
            );
            return outcome;
        }
        map.insert(
            telemetry.node_id,
            ObservedTelemetry {
                telemetry,
                received_at: now,
            },
        );
        HeartbeatOutcome::Accepted
    }

    /// Feed a fresh local `NodeTelemetry` sample into the 4-state hysteresis controller.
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
                prev = ?prev_state,
                next = ?next_state,
                mem_avail_mib = sample.mem_avail_mib,
                temp_soc_c = ?sample.temp_soc_c,
                "storm backpressure state transition"
            );
            let should_freeze = matches!(next_state, StormState::Orange | StormState::Red);
            let was_frozen = matches!(prev_state, StormState::Orange | StormState::Red);
            if should_freeze && !was_frozen {
                let frozen = apply_linux_batch_freeze(true);
                self.state.lock().expect("sched lock").frozen_batch_cgroups = frozen;
            } else if !should_freeze && was_frozen {
                let _ = apply_linux_batch_freeze(false);
                self.state.lock().expect("sched lock").frozen_batch_cgroups = 0;
            }
        }

        let want_perf = {
            let guard = self.state.lock().expect("sched lock");
            guard.active_infer_pools > 0 && next_state == StormState::Green
        };
        {
            let mut guard = self.state.lock().expect("sched lock");
            if guard.governor_performance != want_perf {
                guard.governor_performance = want_perf;
                apply_linux_governor(want_perf);
            }
        }

        let mut enriched = sample.clone();
        enriched.storm_state = next_state;
        enriched.reservations = self.local_reservation_summary();
        let _ = self.record_telemetry(enriched, now);

        next_state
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
        self.try_admit_exec_with_resources(
            priority,
            &ResourceRequirements {
                memory_mib: mem_needed_mib,
                ..ResourceRequirements::default()
            },
            latest_telemetry,
        )
    }

    /// Try to admit a local execution with full resource requirements (aligned planned & actual cost).
    pub fn try_admit_exec_with_resources(
        &self,
        priority: PriorityClass,
        resources: &ResourceRequirements,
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

        if guard.exclusive_host_held || (resources.exclusive_host && guard.active_exec_jobs > 0) {
            return Err(AdmissionError::HostExclusiveBusy);
        }

        if let Some(tel) = latest_telemetry
            && tel.mem_avail_mib > 0
            && tel.mem_avail_mib < resources.memory_mib.saturating_add(512)
            && priority != PriorityClass::P0Interactive
        {
            return Err(AdmissionError::InsufficientMemory {
                avail_mib: tel.mem_avail_mib,
                required_mib: resources.memory_mib.saturating_add(512),
            });
        }

        let cost = resources.dram_bw_cost.max(1);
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
        guard.reserved_vcpus = guard.reserved_vcpus.saturating_add(resources.cpu_slots);
        guard.reserved_mem_mib = guard.reserved_mem_mib.saturating_add(resources.memory_mib);
        guard.reserved_scratch_mib = guard
            .reserved_scratch_mib
            .saturating_add(resources.scratch_mib);
        if resources.exclusive_host {
            guard.exclusive_host_held = true;
            guard.reserved_guest_slots = guard.reserved_guest_slots.saturating_add(1);
        }

        Ok(ResourceLease {
            sched: self,
            dram_cost: cost,
            vcpus: resources.cpu_slots,
            mem_mib: resources.memory_mib,
            scratch_mib: resources.scratch_mib,
            exclusive_host: resources.exclusive_host,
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

    /// Toggle Linux CPU governor to `performance` while distributed inference is resident and Green.
    pub fn sync_governor_for_inference(&self, has_distributed_pool: bool) {
        let mut guard = self.state.lock().expect("sched lock");
        let want_perf = has_distributed_pool && guard.storm_state == StormState::Green;
        if guard.governor_performance != want_perf {
            guard.governor_performance = want_perf;
            apply_linux_governor(want_perf);
        }
    }

    /// Build trustworthy cluster-wide schedule visibility snapshot at monotonic instant `now`.
    ///
    /// Never zeroes remote reservation counters and never defaults missing or stale peer
    /// telemetry to `Green`/`schedulable = true`.
    pub fn cluster_snapshot_at(
        &self,
        nodes: &[RaftNodeInfo],
        fallback_telemetry: &HashMap<NodeId, NodeTelemetry>,
        now: Instant,
    ) -> Vec<NodeScheduleSnapshot> {
        let local = self.state.lock().expect("sched lock").clone();
        let observed = self.observed.lock().expect("observed lock").clone();
        let mut out = Vec::with_capacity(nodes.len());

        for n in nodes {
            let is_local = n.node_id == self.local_node_id;
            let obs = observed.get(&n.node_id);
            let fallback = fallback_telemetry.get(&n.node_id);

            let (tel_opt, age_ms) = match obs {
                Some(entry) => (
                    Some(&entry.telemetry),
                    Some(now.saturating_duration_since(entry.received_at).as_millis() as u64),
                ),
                None => match fallback {
                    Some(t) => (Some(t), Some(0)),
                    None => (None, None),
                },
            };

            let Some(tel) = tel_opt else {
                out.push(NodeScheduleSnapshot {
                    node_id: n.node_id,
                    node_name: n.name.clone(),
                    storm_state: StormState::Red,
                    readiness: NodeReadinessState::Offline,
                    boot_id: String::new(),
                    report_seq: 0,
                    telemetry_age_ms: None,
                    host_cpus: 0,
                    reserved_vcpus: 0,
                    dram_bw_used: 0,
                    dram_bw_budget: DRAM_BW_BUDGET,
                    mem_avail_mib: 0,
                    reserved_mem_mib: 0,
                    scratch_avail_mib: 0,
                    reserved_scratch_mib: 0,
                    vram_budget_mib: 0,
                    active_exec_jobs: 0,
                    active_infer_pools: 0,
                    reserved_guest_slots: 0,
                    exclusive_host_held: false,
                    schedulable: false,
                    frozen_batch_cgroups: 0,
                    guest_profiles: Vec::new(),
                    sandbox_tiers: n.profile.sandbox_tiers.clone(),
                    services: Vec::new(),
                    exclusion_reason: Some("no telemetry observed (unknown capacity)".into()),
                });
                continue;
            };

            let stale =
                !is_local && age_ms.is_some_and(|ms| Duration::from_millis(ms) > self.stale_after);

            let storm = if is_local {
                local.storm_state
            } else {
                tel.storm_state
            };

            let res = if is_local {
                local.to_summary()
            } else {
                tel.reservations.clone()
            };

            let (readiness, exclusion_reason) = if stale {
                (
                    NodeReadinessState::Stale,
                    Some(format!(
                        "telemetry stale ({}ms > {}ms)",
                        age_ms.unwrap_or(0),
                        self.stale_after.as_millis()
                    )),
                )
            } else if matches!(
                tel.readiness,
                NodeReadinessState::Joining
                    | NodeReadinessState::Draining
                    | NodeReadinessState::Quarantined
                    | NodeReadinessState::Offline
                    | NodeReadinessState::Stale
            ) {
                (
                    tel.readiness,
                    Some(format!("node readiness is {:?}", tel.readiness)),
                )
            } else if storm == StormState::Red {
                (
                    NodeReadinessState::Draining,
                    Some("node in RED storm backpressure".into()),
                )
            } else if res.exclusive_host_held {
                (
                    NodeReadinessState::Busy,
                    Some("exclusive host guest slot occupied".into()),
                )
            } else if res.dram_bw_used >= DRAM_BW_BUDGET {
                (
                    NodeReadinessState::Busy,
                    Some(format!(
                        "DRAM bandwidth saturated ({}/{})",
                        res.dram_bw_used, DRAM_BW_BUDGET
                    )),
                )
            } else {
                (NodeReadinessState::Ready, None)
            };

            let schedulable = matches!(
                readiness,
                NodeReadinessState::Ready | NodeReadinessState::Busy
            ) && !res.exclusive_host_held
                && storm != StormState::Red;

            let sandbox_tiers = if tel.sandbox_tiers.is_empty() {
                n.profile.sandbox_tiers.clone()
            } else {
                tel.sandbox_tiers.clone()
            };

            out.push(NodeScheduleSnapshot {
                node_id: n.node_id,
                node_name: n.name.clone(),
                storm_state: storm,
                readiness,
                boot_id: tel.boot_id.clone(),
                report_seq: tel.report_seq,
                telemetry_age_ms: age_ms,
                host_cpus: tel.host_cpus,
                reserved_vcpus: res.reserved_vcpus,
                dram_bw_used: res.dram_bw_used,
                dram_bw_budget: DRAM_BW_BUDGET,
                mem_avail_mib: tel.mem_avail_mib,
                reserved_mem_mib: res.reserved_mem_mib,
                scratch_avail_mib: tel.scratch_avail_mib,
                reserved_scratch_mib: res.reserved_scratch_mib,
                vram_budget_mib: tel.vram_budget_mib,
                active_exec_jobs: res.active_exec_jobs,
                active_infer_pools: res.active_infer_pools,
                reserved_guest_slots: res.reserved_guest_slots,
                exclusive_host_held: res.exclusive_host_held,
                schedulable,
                frozen_batch_cgroups: res.frozen_batch_cgroups,
                guest_profiles: tel.guest_profiles.clone(),
                sandbox_tiers,
                services: tel.services.clone(),
                exclusion_reason,
            });
        }

        out.sort_by(|a, b| a.node_name.cmp(&b.node_name));
        out
    }

    /// Convenience wrapper using `Instant::now()`.
    pub fn cluster_snapshot(
        &self,
        nodes: &[RaftNodeInfo],
        telemetry: &HashMap<NodeId, NodeTelemetry>,
    ) -> Vec<NodeScheduleSnapshot> {
        self.cluster_snapshot_at(nodes, telemetry, Instant::now())
    }

    /// Evaluate hard eligibility & physics-aware placement across `nodes` at `now`.
    ///
    /// Hard checks apply to **every** route including manual pins (`explicit_target`) and fallback:
    /// stale/offline nodes, exclusive-busy hosts, incompatible sandbox/OS/arch/profile/services,
    /// and insufficient RAM/scratch/CPU/DRAM-BW are never silently bypassed.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_exec_placement(
        &self,
        nodes: &[RaftNodeInfo],
        telemetry: &HashMap<NodeId, NodeTelemetry>,
        priority: PriorityClass,
        sandbox: SandboxTier,
        resources: &ResourceRequirements,
        explicit_target: Option<NodeId>,
        now: Instant,
    ) -> Result<PlacementDecision, PlacementError> {
        let snaps = self.cluster_snapshot_at(nodes, telemetry, now);
        let snap_by_id: HashMap<NodeId, &NodeScheduleSnapshot> =
            snaps.iter().map(|s| (s.node_id, s)).collect();
        let observed = self.observed.lock().expect("observed lock").clone();

        let mut excluded: Vec<(NodeId, String)> = Vec::new();
        let mut eligible: Vec<(i64, NodeId, String)> = Vec::new();

        let candidate_nodes: Vec<&RaftNodeInfo> = if let Some(pin) = explicit_target {
            match nodes.iter().find(|n| n.node_id == pin) {
                Some(n) => vec![n],
                None => {
                    return Err(PlacementError {
                        reason: format!(
                            "pinned target node {} is not in cluster membership",
                            pin.short()
                        ),
                        excluded,
                    });
                }
            }
        } else {
            nodes.iter().collect()
        };

        for n in candidate_nodes {
            let Some(snap) = snap_by_id.get(&n.node_id) else {
                excluded.push((n.node_id, "missing snapshot".into()));
                continue;
            };

            if let Some(reason) = hard_ineligibility_reason(n, snap, priority, sandbox, resources) {
                excluded.push((n.node_id, reason));
                continue;
            }

            let mut score: i64 = 0;
            if n.profile.role == NodeRole::Worker {
                score += 2_000;
            }
            score += match snap.storm_state {
                StormState::Green => 5_000,
                StormState::Yellow => 2_000,
                StormState::Orange => 500,
                StormState::Red => -10_000,
            };
            score += ((snap.mem_avail_mib / 64) as i64).min(2_000);
            let bw_headroom = snap.dram_bw_budget.saturating_sub(snap.dram_bw_used) as i64;
            score += bw_headroom * 15;
            score -= (snap.active_exec_jobs as i64) * 350;
            score -= (snap.active_infer_pools as i64) * 250;

            let tel_opt = observed
                .get(&n.node_id)
                .map(|o| &o.telemetry)
                .or_else(|| telemetry.get(&n.node_id));
            if let Some(t) = tel_opt {
                if let Some(temp) = t.temp_soc_c {
                    score += ((90.0 - temp).max(0.0) * 20.0) as i64;
                }
                score -= (t.cpu_load_1m * 100.0) as i64;
            }

            let reason = format!(
                "{} ready ({:?}, mem={}MiB, bw={}/{}, exec={})",
                n.name,
                snap.storm_state,
                snap.mem_avail_mib,
                snap.dram_bw_used,
                snap.dram_bw_budget,
                snap.active_exec_jobs
            );
            eligible.push((score, n.node_id, reason));
        }

        if eligible.is_empty() {
            let summary = excluded
                .iter()
                .map(|(id, r)| format!("{}: {r}", id.short()))
                .collect::<Vec<_>>()
                .join("; ");
            return Err(PlacementError {
                reason: format!("no eligible host satisfies hard constraints ({summary})"),
                excluded,
            });
        }

        eligible.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let (best_score, chosen_node, reason) = eligible[0].clone();
        let strongest_rejected = eligible.get(1).cloned().map(|(s, id, r)| (id, s, r));

        Ok(PlacementDecision {
            chosen_node,
            score: best_score,
            reason,
            excluded,
            strongest_rejected,
        })
    }

    /// Pick the healthiest eligible cluster node for a sandboxed execution job.
    /// Returns `None` when no node (or the explicitly pinned node) passes hard eligibility checks.
    pub fn pick_exec_node(
        &self,
        nodes: &[RaftNodeInfo],
        telemetry: &HashMap<NodeId, NodeTelemetry>,
        priority: PriorityClass,
        sandbox: SandboxTier,
        explicit_target: Option<NodeId>,
    ) -> Option<NodeId> {
        self.evaluate_exec_placement(
            nodes,
            telemetry,
            priority,
            sandbox,
            &ResourceRequirements::default(),
            explicit_target,
            Instant::now(),
        )
        .ok()
        .map(|d| d.chosen_node)
    }
}

fn hard_ineligibility_reason(
    node: &RaftNodeInfo,
    snap: &NodeScheduleSnapshot,
    priority: PriorityClass,
    sandbox: SandboxTier,
    req: &ResourceRequirements,
) -> Option<String> {
    if snap.telemetry_age_ms.is_none() || snap.readiness == NodeReadinessState::Offline {
        return Some("offline or missing telemetry".into());
    }
    if snap.readiness == NodeReadinessState::Stale {
        return Some(
            snap.exclusion_reason
                .clone()
                .unwrap_or_else(|| "stale telemetry".into()),
        );
    }
    if matches!(
        snap.readiness,
        NodeReadinessState::Joining
            | NodeReadinessState::Draining
            | NodeReadinessState::Quarantined
    ) {
        return Some(format!("node state is {:?}", snap.readiness));
    }
    if snap.storm_state == StormState::Red && priority != PriorityClass::P0Interactive {
        return Some("node in RED storm backpressure".into());
    }
    if snap.storm_state == StormState::Orange
        && matches!(
            priority,
            PriorityClass::P2SwarmBatch | PriorityClass::P3Background
        )
    {
        return Some("batch work suspended in ORANGE storm state".into());
    }
    if snap.storm_state == StormState::Yellow && priority == PriorityClass::P3Background {
        return Some("background work deferred in YELLOW storm state".into());
    }
    if !snap.sandbox_tiers.contains(&sandbox) {
        return Some(format!("sandbox tier {:?} unsupported", sandbox));
    }
    if let Some(req_os) = req.required_os
        && node.profile.os != req_os
    {
        return Some(format!(
            "OS mismatch (host={:?}, required={:?})",
            node.profile.os, req_os
        ));
    }
    if let Some(req_arch) = req.required_arch
        && node.profile.arch != req_arch
    {
        return Some(format!(
            "arch mismatch (host={:?}, required={:?})",
            node.profile.arch, req_arch
        ));
    }
    if snap.exclusive_host_held {
        return Some("exclusive host slot already occupied".into());
    }
    if req.exclusive_host && (snap.active_exec_jobs > 0 || snap.reserved_guest_slots > 0) {
        return Some("exclusive host requested while host has active jobs".into());
    }
    if let Some(ref profile_name) = req.guest_profile {
        let Some(profile) = snap.guest_profiles.iter().find(|p| p.name == *profile_name) else {
            return Some(format!("guest profile '{profile_name}' not advertised"));
        };
        if profile.sandbox_tier != sandbox {
            return Some(format!(
                "guest profile '{profile_name}' sandbox {:?} != {:?}",
                profile.sandbox_tier, sandbox
            ));
        }
        if req.cpu_slots > profile.vcpus {
            return Some(format!(
                "requested {} vCPUs exceeds profile '{}' cap ({})",
                req.cpu_slots, profile_name, profile.vcpus
            ));
        }
        if req.memory_mib > profile.memory_mib {
            return Some(format!(
                "requested {} MiB RAM exceeds profile '{}' cap ({} MiB)",
                req.memory_mib, profile_name, profile.memory_mib
            ));
        }
        if req.scratch_mib > profile.scratch_mib {
            return Some(format!(
                "requested {} MiB scratch exceeds profile '{}' cap ({} MiB)",
                req.scratch_mib, profile_name, profile.scratch_mib
            ));
        }
        if snap.reserved_guest_slots >= profile.max_concurrent_guests {
            return Some(format!(
                "guest profile '{profile_name}' at concurrency cap ({}/{})",
                snap.reserved_guest_slots, profile.max_concurrent_guests
            ));
        }
    }
    for svc in &req.required_services {
        let in_node_svcs = snap.services.iter().any(|s| s == svc);
        let in_profile_svcs = req
            .guest_profile
            .as_ref()
            .and_then(|pname| snap.guest_profiles.iter().find(|p| p.name == *pname))
            .is_some_and(|p| p.supported_services.iter().any(|s| s == svc));
        if !in_node_svcs && !in_profile_svcs {
            return Some(format!("required service '{svc}' unavailable"));
        }
    }
    if snap.host_cpus > 0 {
        let free_cpus = snap.host_cpus.saturating_sub(snap.reserved_vcpus);
        if req.cpu_slots > free_cpus {
            return Some(format!(
                "insufficient free CPUs (free={}, requested={})",
                free_cpus, req.cpu_slots
            ));
        }
    }
    if snap.mem_avail_mib < req.memory_mib {
        return Some(format!(
            "insufficient available RAM ({} MiB < {} MiB)",
            snap.mem_avail_mib, req.memory_mib
        ));
    }
    if req.scratch_mib > 0 {
        let free_scratch = snap
            .scratch_avail_mib
            .saturating_sub(snap.reserved_scratch_mib);
        if free_scratch < req.scratch_mib {
            return Some(format!(
                "insufficient scratch space ({free_scratch} MiB < {} MiB)",
                req.scratch_mib
            ));
        }
    }
    if priority != PriorityClass::P0Interactive
        && snap.dram_bw_used.saturating_add(req.dram_bw_cost) > snap.dram_bw_budget
    {
        return Some(format!(
            "DRAM bandwidth saturated ({}+{} > {})",
            snap.dram_bw_used, req.dram_bw_cost, snap.dram_bw_budget
        ));
    }
    None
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

/// Best-effort Linux cpufreq governor toggle (RFC-0001 §2.1 & §6.3).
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
    use tarski_proto::{ArchKind, GuestProfileSpec, NodeProfile, OsKind, RaftRole};

    fn dummy_telemetry(
        node_id: NodeId,
        storm: StormState,
        avail_mib: u64,
        temp: Option<f32>,
    ) -> NodeTelemetry {
        NodeTelemetry {
            node_id,
            ts_ms: 1,
            boot_id: format!("boot-{}", node_id.short()),
            report_seq: 1,
            host_cpus: 12,
            mem_total_mib: 16384,
            mem_avail_mib: avail_mib,
            scratch_avail_mib: 40_960,
            psi_mem_some_avg10: 0.0,
            psi_mem_full_avg10: 0.0,
            vram_limit_pct: Some(80),
            vram_budget_mib: 12000,
            temp_soc_c: temp,
            temp_vrm_c: temp,
            temp_nvme_c: Some(38.0),
            thermal_pressure: "nominal".into(),
            fan_rpm: Some(1800),
            cpu_load_1m: 0.2,
            links: Vec::new(),
            storm_state: storm,
            daemon_rss_kib: Some(12_000),
            readiness: NodeReadinessState::Ready,
            reservations: NodeReservationSummary::default(),
            guest_profiles: Vec::new(),
            sandbox_tiers: vec![SandboxTier::TierA],
            services: Vec::new(),
        }
    }

    fn make_node(byte: u8, name: &str, role: NodeRole, os: OsKind, arch: ArchKind) -> RaftNodeInfo {
        let mut profile = NodeProfile::detect_local(role);
        profile.os = os;
        profile.arch = arch;
        profile.sandbox_tiers = vec![SandboxTier::TierA];
        RaftNodeInfo {
            node_id: NodeId::from_bytes([byte; 32]),
            name: name.into(),
            ctrl_addr: format!("10.42.0.{byte}:7420"),
            raft_role: RaftRole::Voter,
            profile,
            joined_at_ms: 0,
        }
    }

    #[test]
    fn storm_scheduler_enforces_dram_budget_and_orange_backpressure() {
        let nid = NodeId::from_bytes([1; 32]);
        let sched = StormScheduler::new(nid, "m6-worker".into());

        sched.set_active_infer_pools(&[InferTier::SwarmBatch]);
        let err = sched
            .try_admit_exec(
                PriorityClass::P2SwarmBatch,
                512,
                Some(&dummy_telemetry(nid, StormState::Green, 8192, Some(55.0))),
            )
            .err()
            .expect("must reject saturated DRAM BW");
        assert!(matches!(err, AdmissionError::DramBandwidthSaturated { .. }));

        let lease = sched
            .try_admit_exec(
                PriorityClass::P0Interactive,
                512,
                Some(&dummy_telemetry(nid, StormState::Green, 8192, Some(55.0))),
            )
            .expect("P0 interactive must bypass batch DRAM cap");
        drop(lease);

        let st =
            sched.on_local_telemetry(&dummy_telemetry(nid, StormState::Orange, 800, Some(84.5)));
        assert_eq!(st, StormState::Orange);
        let err = sched
            .try_admit_exec(PriorityClass::P2SwarmBatch, 512, None)
            .err()
            .expect("ORANGE must reject P2 batch");
        assert!(matches!(err, AdmissionError::StormBackpressure { .. }));

        let st = sched.on_local_telemetry(&dummy_telemetry(nid, StormState::Red, 400, Some(89.0)));
        assert_eq!(st, StormState::Red);
        let st_still_red =
            sched.on_local_telemetry(&dummy_telemetry(nid, StormState::Green, 6000, Some(60.0)));
        assert_eq!(st_still_red, StormState::Red);
    }

    #[test]
    fn placement_prefers_cool_headless_worker_over_hot_workstation() {
        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let sched = StormScheduler::new(n1, "workstation".into());

        let nodes = vec![
            make_node(
                1,
                "workstation",
                NodeRole::Workstation,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
            make_node(
                2,
                "worker",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
        ];

        let mut tel = HashMap::new();
        tel.insert(
            n1,
            dummy_telemetry(n1, StormState::Yellow, 4096, Some(80.0)),
        );
        tel.insert(
            n2,
            dummy_telemetry(n2, StormState::Green, 11000, Some(52.0)),
        );

        let chosen = sched
            .pick_exec_node(
                &nodes,
                &tel,
                PriorityClass::P2SwarmBatch,
                SandboxTier::TierA,
                None,
            )
            .unwrap();
        assert_eq!(chosen, n2);
    }

    #[test]
    fn missing_and_stale_peers_are_excluded_and_never_default_to_green() {
        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let n3 = NodeId::from_bytes([3; 32]);
        let sched = StormScheduler::with_stale_after(n1, "m6-1".into(), Duration::from_secs(6));
        let nodes = vec![
            make_node(
                1,
                "m6-1",
                NodeRole::Workstation,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
            make_node(
                2,
                "m6-2",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
            make_node(
                3,
                "m6-3",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
        ];

        let t0 = Instant::now();
        sched.record_telemetry(
            dummy_telemetry(n1, StormState::Green, 10_000, Some(45.0)),
            t0,
        );
        sched.record_telemetry(
            dummy_telemetry(n2, StormState::Green, 12_000, Some(40.0)),
            t0,
        );
        // n3 never reported telemetry!

        // Advance 10 seconds: refresh n1, let n2 go stale!
        let t1 = t0 + Duration::from_secs(10);
        let mut fresh_n1 = dummy_telemetry(n1, StormState::Green, 10_000, Some(45.0));
        fresh_n1.report_seq = 2;
        sched.record_telemetry(fresh_n1, t1);

        let empty = HashMap::new();
        let snaps = sched.cluster_snapshot_at(&nodes, &empty, t1);
        let s2 = snaps.iter().find(|s| s.node_id == n2).unwrap();
        let s3 = snaps.iter().find(|s| s.node_id == n3).unwrap();
        assert_eq!(s2.readiness, NodeReadinessState::Stale);
        assert!(!s2.schedulable);
        assert_eq!(s3.readiness, NodeReadinessState::Offline);
        assert!(!s3.schedulable);
        assert_eq!(s3.mem_avail_mib, 0);

        // Placement must pick fresh n1 and report exclusions for stale n2 and missing n3.
        let dec = sched
            .evaluate_exec_placement(
                &nodes,
                &empty,
                PriorityClass::P2SwarmBatch,
                SandboxTier::TierA,
                &ResourceRequirements::default(),
                None,
                t1,
            )
            .unwrap();
        assert_eq!(dec.chosen_node, n1);
        assert_eq!(dec.excluded.len(), 2);

        // Hard pin to stale n2 MUST be rejected (never silently allowed).
        let pin_err = sched
            .evaluate_exec_placement(
                &nodes,
                &empty,
                PriorityClass::P2SwarmBatch,
                SandboxTier::TierA,
                &ResourceRequirements::default(),
                Some(n2),
                t1,
            )
            .unwrap_err();
        assert!(pin_err.reason.contains("stale"));
    }

    #[test]
    fn remote_reservations_and_competing_exclusive_hosts_are_respected() {
        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let sched = StormScheduler::new(n1, "m6-1".into());
        let nodes = vec![
            make_node(
                1,
                "m6-1",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
            make_node(
                2,
                "m6-2",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
        ];

        let t0 = Instant::now();
        let mut tel1 = dummy_telemetry(n1, StormState::Green, 12_000, Some(45.0));
        tel1.sandbox_tiers = vec![SandboxTier::TierA, SandboxTier::TierB];
        tel1.guest_profiles = vec![GuestProfileSpec::runski_large_default(
            OsKind::TarskiLinux,
            ArchKind::Aarch64,
        )];
        tel1.reservations = NodeReservationSummary {
            active_exec_jobs: 1,
            dram_bw_used: 80,
            reserved_vcpus: 10,
            reserved_mem_mib: 10_240,
            reserved_guest_slots: 1,
            exclusive_host_held: true,
            ..Default::default()
        };

        let mut tel2 = dummy_telemetry(n2, StormState::Green, 12_000, Some(45.0));
        tel2.sandbox_tiers = vec![SandboxTier::TierA, SandboxTier::TierB];
        tel2.guest_profiles = vec![GuestProfileSpec::runski_large_default(
            OsKind::TarskiLinux,
            ArchKind::Aarch64,
        )];
        tel2.reservations = NodeReservationSummary {
            active_exec_jobs: 1,
            dram_bw_used: 30,
            reserved_vcpus: 2,
            reserved_mem_mib: 1024,
            ..Default::default()
        };

        sched.record_telemetry(tel1.clone(), t0);
        sched.record_telemetry(tel2, t0);
        sched.sync_external_reservations(&tel1.reservations);

        // Remote counters for n2 MUST reflect actual reservations (not zeroed!).
        let empty = HashMap::new();
        let snaps = sched.cluster_snapshot_at(&nodes, &empty, t0);
        let s2 = snaps.iter().find(|s| s.node_id == n2).unwrap();
        assert_eq!(s2.active_exec_jobs, 1);
        assert_eq!(s2.dram_bw_used, 30);
        assert_eq!(s2.reserved_vcpus, 2);

        // Requesting Runski 10-vCPU/10-GiB exclusive profile must reject busy n1 and also reject n2 (active_exec_jobs=1).
        let runski_req = ResourceRequirements {
            cpu_slots: 10,
            memory_mib: 10_240,
            scratch_mib: 8_192,
            dram_bw_cost: 30,
            guest_profile: Some("runski-large-10c-10g".into()),
            exclusive_host: true,
            required_services: vec!["postgres".into()],
            required_os: Some(OsKind::TarskiLinux),
            required_arch: Some(ArchKind::Aarch64),
        };
        let err = sched
            .evaluate_exec_placement(
                &nodes,
                &empty,
                PriorityClass::P1ForegroundAgent,
                SandboxTier::TierB,
                &runski_req,
                None,
                t0,
            )
            .unwrap_err();
        assert_eq!(err.excluded.len(), 2);

        // Once n2 frees its slot, n2 becomes eligible and wins cleanly!
        let mut tel2_free = dummy_telemetry(n2, StormState::Green, 12_000, Some(45.0));
        tel2_free.report_seq = 2;
        tel2_free.sandbox_tiers = vec![SandboxTier::TierA, SandboxTier::TierB];
        tel2_free.guest_profiles = vec![GuestProfileSpec::runski_large_default(
            OsKind::TarskiLinux,
            ArchKind::Aarch64,
        )];
        assert_eq!(
            sched.record_telemetry(tel2_free, t0),
            HeartbeatOutcome::Accepted
        );

        let dec = sched
            .evaluate_exec_placement(
                &nodes,
                &empty,
                PriorityClass::P1ForegroundAgent,
                SandboxTier::TierB,
                &runski_req,
                None,
                t0,
            )
            .unwrap();
        assert_eq!(dec.chosen_node, n2);
    }

    #[test]
    fn incompatible_host_pin_and_reboot_sequence_are_handled_strictly() {
        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let sched = StormScheduler::new(n1, "m6-1".into());
        let nodes = vec![
            make_node(
                1,
                "mac-host",
                NodeRole::Workstation,
                OsKind::MacOs,
                ArchKind::Aarch64,
            ),
            make_node(
                2,
                "linux-worker",
                NodeRole::Worker,
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            ),
        ];

        let t0 = Instant::now();
        let mut tel1 = dummy_telemetry(n1, StormState::Green, 12_000, None);
        tel1.boot_id = "boot-a".into();
        tel1.report_seq = 5;
        assert_eq!(
            sched.record_telemetry(tel1.clone(), t0),
            HeartbeatOutcome::Accepted
        );

        // Out-of-order seq on same boot is ignored.
        let mut old_seq = tel1.clone();
        old_seq.report_seq = 4;
        assert_eq!(
            sched.record_telemetry(old_seq, t0),
            HeartbeatOutcome::IgnoredOutOfOrder
        );

        // Reboot with new boot_id resets sequence tracking and reports RebootDetected.
        let mut rebooted = tel1;
        rebooted.boot_id = "boot-b".into();
        rebooted.report_seq = 1;
        assert_eq!(
            sched.record_telemetry(rebooted, t0),
            HeartbeatOutcome::RebootDetected
        );

        sched.record_telemetry(
            dummy_telemetry(n2, StormState::Green, 12_000, Some(42.0)),
            t0,
        );

        // Requesting Linux + Tier B pinned to mac-host MUST fail hard!
        let req = ResourceRequirements {
            required_os: Some(OsKind::TarskiLinux),
            ..ResourceRequirements::default()
        };
        let empty = HashMap::new();
        let err = sched
            .evaluate_exec_placement(
                &nodes,
                &empty,
                PriorityClass::P1ForegroundAgent,
                SandboxTier::TierB,
                &req,
                Some(n1),
                t0,
            )
            .unwrap_err();
        assert!(err.reason.contains("sandbox") || err.reason.contains("OS"));
    }
}
