pub mod continuous;

use std::collections::{HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tarski_proto::{
    ClusterId, JobId, NamedOutputSpec, NodeId, NodeScheduleSnapshot, PriorityClass,
    ResourceRequirements, SandboxTier, SnapId, StormState, WorkspaceId, WorkspaceSyncResult,
};
use tarski_sched::COST_EXEC_JOB;
use thiserror::Error;

pub use continuous::{
    ActiveLeaseHandle, AttemptRecord, CommitOutcome, ContinuousRunEngine, DurableRunState,
    ScheduledDispatch, TaskLifecycleState, TaskRecord,
};

#[derive(Debug, Error)]
pub enum CiError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid pipeline JSON: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid pipeline definition: {0}")]
    InvalidPipeline(String),
    #[error("scheduling failed: {0}")]
    Scheduling(String),
}

fn default_mem_mib() -> u64 {
    1024
}

fn default_timeout_secs() -> u64 {
    120
}

fn default_dram_cost() -> u32 {
    COST_EXEC_JOB
}

fn default_tenant() -> String {
    "ci".to_string()
}

fn default_priority() -> PriorityClass {
    PriorityClass::P2SwarmBatch
}

fn default_sandbox() -> SandboxTier {
    SandboxTier::TierA
}

fn default_isolate_forks() -> bool {
    true
}

/// Declared immutable input referencing an accepted named output from an upstream task.
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct DeclaredInputRef {
    pub name: String,
    pub from_task: String,
    pub artifact_name: String,
    pub mount_path: String,
}

/// Retry policy distinguishing assertion failures from retryable infrastructure faults.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetryPolicy {
    #[default]
    Never,
    InfrastructureOnly {
        max_retries: u32,
    },
}

/// Specification of a single CI job inside a pipeline DAG (backward compatible with v0 manifests).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiJobSpec {
    pub id: String,
    pub cmd: Vec<String>,
    #[serde(default)]
    pub needs: Vec<String>,
    #[serde(default)]
    pub inputs: Vec<DeclaredInputRef>,
    #[serde(default)]
    pub outputs: Vec<NamedOutputSpec>,
    #[serde(default)]
    pub node: Option<String>,
    #[serde(default = "default_mem_mib")]
    pub mem_mib: u64,
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    #[serde(default)]
    pub priority: Option<PriorityClass>,
    #[serde(default)]
    pub sandbox: Option<SandboxTier>,
    #[serde(default = "default_dram_cost")]
    pub dram_cost: u32,
    #[serde(default)]
    pub guest_profile: Option<String>,
    #[serde(default)]
    pub resources: Option<ResourceRequirements>,
    #[serde(default)]
    pub env: Vec<(String, String)>,
    #[serde(default)]
    pub egress_allow: Vec<String>,
    #[serde(default)]
    pub retry_policy: RetryPolicy,
    #[serde(default)]
    pub estimated_duration_ms: Option<u64>,
}

impl CiJobSpec {
    pub fn effective_resources(&self) -> ResourceRequirements {
        match &self.resources {
            Some(r) => {
                let mut out = r.clone();
                if out.guest_profile.is_none() {
                    out.guest_profile = self.guest_profile.clone();
                }
                out
            }
            None => ResourceRequirements {
                memory_mib: self.mem_mib,
                dram_bw_cost: self.dram_cost,
                guest_profile: self.guest_profile.clone(),
                ..ResourceRequirements::default()
            },
        }
    }
}

/// Top-level CI pipeline manifest loaded from JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiPipelineSpec {
    pub name: String,
    #[serde(default = "default_tenant")]
    pub tenant: String,
    #[serde(default = "default_priority")]
    pub priority: PriorityClass,
    #[serde(default = "default_sandbox")]
    pub sandbox: SandboxTier,
    #[serde(default = "default_isolate_forks")]
    pub isolate_forks: bool,
    pub jobs: Vec<CiJobSpec>,
}

/// Execution outcome of a single CI job.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiJobOutcome {
    pub id: String,
    pub wave: usize,
    pub status: String,
    pub node_name: String,
    pub node_id: Option<NodeId>,
    pub storm_state: Option<StormState>,
    pub workspace_id: Option<WorkspaceId>,
    pub fork_ms: u64,
    pub sync: Option<WorkspaceSyncResult>,
    pub sandbox_used: String,
    pub exit_code: i32,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub wall_ms: u64,
    pub output_snap_id: Option<SnapId>,
    pub stdout: String,
    pub stderr: String,
}

/// Aggregate report produced by `tarski ci run`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CiRunReport {
    pub pipeline: String,
    pub tenant: String,
    pub cluster_id: ClusterId,
    pub coordinator_node: String,
    pub ledger_job_id: Option<JobId>,
    pub base_workspace_id: Option<WorkspaceId>,
    pub ws_create_ms: u64,
    pub ws_snap_ms: u64,
    pub ws_snap_files: u32,
    pub ws_snap_bytes: u64,
    pub total_wall_ms: u64,
    pub summed_exec_ms: u64,
    pub passed: bool,
    pub jobs: Vec<CiJobOutcome>,
}

/// Load and validate a CI pipeline manifest from disk.
pub fn load_pipeline(path: &Path) -> Result<CiPipelineSpec, CiError> {
    let raw = std::fs::read_to_string(path)?;
    let spec: CiPipelineSpec = serde_json::from_str(&raw)?;
    validate_pipeline(&spec)?;
    Ok(spec)
}

/// Validate a pipeline definition (non-empty jobs, unique IDs, non-empty commands, acyclic DAG).
pub fn validate_pipeline(spec: &CiPipelineSpec) -> Result<(), CiError> {
    if spec.jobs.is_empty() {
        return Err(CiError::InvalidPipeline(format!(
            "pipeline '{}' defines no jobs",
            spec.name
        )));
    }
    let mut seen = HashSet::new();
    for job in &spec.jobs {
        if job.id.trim().is_empty() || !seen.insert(job.id.as_str()) {
            return Err(CiError::InvalidPipeline(format!(
                "duplicate or empty job id '{}'",
                job.id
            )));
        }
        if job.cmd.is_empty() {
            return Err(CiError::InvalidPipeline(format!(
                "job '{}' has an empty cmd list",
                job.id
            )));
        }
    }
    let _ = resolve_dag_waves(&spec.jobs)?;
    Ok(())
}

/// Topologically group pipeline jobs into parallel execution waves.
pub fn resolve_dag_waves(jobs: &[CiJobSpec]) -> Result<Vec<Vec<CiJobSpec>>, CiError> {
    let known: HashSet<&str> = jobs.iter().map(|j| j.id.as_str()).collect();
    for job in jobs {
        for dep in &job.needs {
            if !known.contains(dep.as_str()) {
                return Err(CiError::InvalidPipeline(format!(
                    "job '{}' depends on unknown job '{}'",
                    job.id, dep
                )));
            }
        }
    }

    let mut completed: HashSet<String> = HashSet::new();
    let mut remaining: Vec<CiJobSpec> = jobs.to_vec();
    let mut waves: Vec<Vec<CiJobSpec>> = Vec::new();

    while !remaining.is_empty() {
        let ready: Vec<CiJobSpec> = remaining
            .iter()
            .filter(|j| j.needs.iter().all(|dep| completed.contains(dep)))
            .cloned()
            .collect();
        if ready.is_empty() {
            let stuck: Vec<&str> = remaining.iter().map(|j| j.id.as_str()).collect();
            return Err(CiError::InvalidPipeline(format!(
                "dependency cycle detected among jobs: {}",
                stuck.join(", ")
            )));
        }
        for j in &ready {
            completed.insert(j.id.clone());
        }
        remaining.retain(|j| !completed.contains(&j.id));
        waves.push(ready);
    }
    Ok(waves)
}

fn storm_penalty(state: StormState) -> f64 {
    match state {
        StormState::Green => 0.0,
        StormState::Yellow => 45.0,
        StormState::Orange => 120.0,
        StormState::Red => 1000.0,
    }
}

/// Physics-aware placement score (higher is better), or `None` when ineligible.
pub fn score_node_for_job(
    node: &NodeScheduleSnapshot,
    job: &CiJobSpec,
    planned_jobs: u32,
    planned_dram_bw: u32,
    planned_mem_mib: u64,
) -> Option<f64> {
    if !node.schedulable || node.storm_state == StormState::Red {
        return None;
    }
    let avail_mem = node.mem_avail_mib.saturating_sub(planned_mem_mib);
    if avail_mem < job.mem_mib {
        return None;
    }
    let projected_bw = node.dram_bw_used as i64 + planned_dram_bw as i64 + job.dram_cost as i64;
    let headroom_bw = (node.dram_bw_budget as i64 - projected_bw) as f64;
    let mem_bonus = (avail_mem.min(16_384) as f64) / 256.0;
    let load_penalty = ((node.active_exec_jobs + planned_jobs) as f64) * 35.0
        + (node.active_infer_pools as f64) * 25.0;
    Some(headroom_bw * 2.0 + mem_bonus - storm_penalty(node.storm_state) - load_penalty)
}

/// Assign each job in a parallel wave to the best cluster node using live `tarski-sched` snapshots.
pub fn plan_wave_placement(
    wave: &[CiJobSpec],
    nodes: &[NodeScheduleSnapshot],
) -> Result<HashMap<String, NodeScheduleSnapshot>, CiError> {
    if nodes.is_empty() {
        return Err(CiError::Scheduling(
            "no cluster nodes reported by `tarski sched`".into(),
        ));
    }

    let mut planned_jobs: HashMap<NodeId, u32> = HashMap::new();
    let mut planned_bw: HashMap<NodeId, u32> = HashMap::new();
    let mut planned_mem: HashMap<NodeId, u64> = HashMap::new();
    let mut assignments: HashMap<String, NodeScheduleSnapshot> = HashMap::new();

    for job in wave {
        let chosen = if let Some(ref requested) = job.node {
            nodes
                .iter()
                .find(|n| {
                    n.node_name == *requested
                        || n.node_id.to_string() == *requested
                        || n.node_id.short() == *requested
                })
                .cloned()
                .ok_or_else(|| {
                    CiError::Scheduling(format!(
                        "job '{}' requested unknown node '{}'",
                        job.id, requested
                    ))
                })?
        } else {
            let mut candidates: Vec<(f64, &NodeScheduleSnapshot)> = nodes
                .iter()
                .filter_map(|n| {
                    let pj = *planned_jobs.get(&n.node_id).unwrap_or(&0);
                    let pb = *planned_bw.get(&n.node_id).unwrap_or(&0);
                    let pm = *planned_mem.get(&n.node_id).unwrap_or(&0);
                    score_node_for_job(n, job, pj, pb, pm).map(|score| (score, n))
                })
                .collect();

            if candidates.is_empty() {
                let mut fallback: Vec<&NodeScheduleSnapshot> =
                    nodes.iter().filter(|n| n.schedulable).collect();
                if fallback.is_empty() {
                    return Err(CiError::Scheduling(format!(
                        "no schedulable nodes available for job '{}' (cluster under storm backpressure)",
                        job.id
                    )));
                }
                fallback.sort_by(|a, b| {
                    let pa = *planned_jobs.get(&a.node_id).unwrap_or(&0);
                    let pb = *planned_jobs.get(&b.node_id).unwrap_or(&0);
                    pa.cmp(&pb)
                        .then_with(|| a.active_exec_jobs.cmp(&b.active_exec_jobs))
                        .then_with(|| b.mem_avail_mib.cmp(&a.mem_avail_mib))
                        .then_with(|| a.node_name.cmp(&b.node_name))
                });
                fallback[0].clone()
            } else {
                candidates.sort_by(|a, b| {
                    b.0.total_cmp(&a.0)
                        .then_with(|| a.1.node_name.cmp(&b.1.node_name))
                });
                candidates[0].1.clone()
            }
        };

        *planned_jobs.entry(chosen.node_id).or_insert(0) += 1;
        *planned_bw.entry(chosen.node_id).or_insert(0) += job.dram_cost;
        *planned_mem.entry(chosen.node_id).or_insert(0) += job.mem_mib;
        assignments.insert(job.id.clone(), chosen);
    }

    Ok(assignments)
}

/// Format a human-readable summary table for a completed distributed CI run.
pub fn format_report(report: &CiRunReport, show_output: bool) -> String {
    let mut lines = Vec::new();
    lines.push(format!(
        "Tarski Distributed CI  ·  {}  ({})",
        report.pipeline,
        if report.passed { "PASS" } else { "FAIL" }
    ));
    lines.push(format!(
        "Cluster: {}  |  Coordinator: {}  |  Ledger: {}",
        report.cluster_id.short(),
        report.coordinator_node,
        report
            .ledger_job_id
            .map(|id| id.to_string())
            .unwrap_or_else(|| "-".into())
    ));
    if let Some(ws_id) = report.base_workspace_id {
        lines.push(format!(
            "Base CoW Workspace: {} ({} files, {} B, create={}ms, snap={}ms)",
            ws_id,
            report.ws_snap_files,
            report.ws_snap_bytes,
            report.ws_create_ms,
            report.ws_snap_ms
        ));
    }
    lines.push(String::new());
    let header = format!(
        "{:<4}  {:<24}  {:<12}  {:<7}  {:>7}  {:<30}  {}",
        "WAVE", "JOB", "NODE", "STATUS", "EXEC", "SYNC DELTA", "SANDBOX"
    );
    let sep = "-".repeat(header.len());
    lines.push(header);
    lines.push(sep);
    for r in &report.jobs {
        let sync_str = match &r.sync {
            Some(s) => format!(
                "{}B sent / {} reused ({}ms)",
                s.bytes_sent, s.chunks_skipped, s.elapsed_ms
            ),
            None => "local CoW (0B wire)".into(),
        };
        lines.push(format!(
            "{:<4}  {:<24}  {:<12}  {:<7}  {:>5}ms  {:<30}  {}",
            r.wave,
            r.id,
            r.node_name,
            r.status,
            r.elapsed_ms,
            sync_str,
            if r.sandbox_used.is_empty() {
                "-"
            } else {
                &r.sandbox_used
            }
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "Wall time: {} ms  |  Summed sandbox exec: {} ms",
        report.total_wall_ms, report.summed_exec_ms
    ));
    if show_output {
        for r in &report.jobs {
            lines.push(format!(
                "\n--- [{} @ {} rc={}] ---",
                r.id, r.node_name, r.exit_code
            ));
            if !r.stdout.trim_end().is_empty() {
                lines.push(r.stdout.trim_end().to_string());
            }
            if !r.stderr.trim_end().is_empty() {
                lines.push(format!("[stderr]\n{}", r.stderr.trim_end()));
            }
        }
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_node(
        byte: u8,
        name: &str,
        storm: StormState,
        dram_used: u32,
        mem_mib: u64,
        active_infer: u32,
    ) -> NodeScheduleSnapshot {
        NodeScheduleSnapshot {
            node_id: NodeId::from_bytes([byte; 32]),
            node_name: name.into(),
            storm_state: storm,
            readiness: tarski_proto::NodeReadinessState::Ready,
            boot_id: format!("boot-{byte}"),
            report_seq: 1,
            telemetry_age_ms: Some(100),
            host_cpus: 12,
            reserved_vcpus: 0,
            dram_bw_used: dram_used,
            dram_bw_budget: 100,
            mem_avail_mib: mem_mib,
            reserved_mem_mib: 0,
            scratch_avail_mib: 40_000,
            reserved_scratch_mib: 0,
            vram_budget_mib: 12_000,
            active_exec_jobs: 0,
            active_infer_pools: active_infer,
            reserved_guest_slots: 0,
            exclusive_host_held: false,
            schedulable: storm != StormState::Red,
            frozen_batch_cgroups: 0,
            guest_profiles: Vec::new(),
            sandbox_tiers: vec![SandboxTier::TierA],
            services: Vec::new(),
            exclusion_reason: None,
        }
    }

    fn job(id: &str, needs: &[&str]) -> CiJobSpec {
        CiJobSpec {
            id: id.into(),
            cmd: vec!["/bin/true".into()],
            needs: needs.iter().map(|s| (*s).into()).collect(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            node: None,
            mem_mib: 512,
            timeout_secs: 60,
            priority: None,
            sandbox: None,
            dram_cost: COST_EXEC_JOB,
            guest_profile: None,
            resources: None,
            env: Vec::new(),
            egress_allow: Vec::new(),
            retry_policy: RetryPolicy::Never,
            estimated_duration_ms: None,
        }
    }

    #[test]
    fn resolves_dag_waves_and_rejects_cycles() {
        let jobs = vec![
            job("lint", &[]),
            job("build", &[]),
            job("test", &["build"]),
            job("gate", &["lint", "test"]),
        ];
        let waves = resolve_dag_waves(&jobs).unwrap();
        let names: Vec<Vec<String>> = waves
            .into_iter()
            .map(|w| w.into_iter().map(|j| j.id).collect())
            .collect();
        assert_eq!(
            names,
            vec![vec!["lint", "build"], vec!["test"], vec!["gate"]]
        );

        let cyclic = vec![job("a", &["b"]), job("b", &["a"])];
        assert!(resolve_dag_waves(&cyclic).is_err());
    }

    #[test]
    fn spreads_parallel_jobs_across_healthy_neighbors() {
        let nodes = vec![
            fake_node(1, "m6-mini-1", StormState::Green, 0, 12_000, 0),
            fake_node(2, "m6-mini-2", StormState::Green, 0, 12_000, 0),
        ];
        let wave = vec![
            job("j1", &[]),
            job("j2", &[]),
            job("j3", &[]),
            job("j4", &[]),
        ];
        let placed = plan_wave_placement(&wave, &nodes).unwrap();
        let n1 = placed
            .values()
            .filter(|n| n.node_name == "m6-mini-1")
            .count();
        let n2 = placed
            .values()
            .filter(|n| n.node_name == "m6-mini-2")
            .count();
        assert_eq!(n1, 2);
        assert_eq!(n2, 2);
    }

    #[test]
    fn avoids_hot_and_saturated_nodes() {
        let nodes = vec![
            fake_node(1, "hot-node", StormState::Orange, 80, 12_000, 1),
            fake_node(2, "cool-node", StormState::Green, 0, 12_000, 0),
            fake_node(3, "red-node", StormState::Red, 0, 12_000, 0),
        ];
        let wave = vec![job("compile", &[])];
        let placed = plan_wave_placement(&wave, &nodes).unwrap();
        assert_eq!(placed["compile"].node_name, "cool-node");
    }

    #[test]
    fn loads_json_pipeline_and_formats_report() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pipe.json");
        std::fs::write(
            &path,
            r#"{
              "name": "sample",
              "tenant": "ci",
              "jobs": [
                {"id": "a", "cmd": ["/bin/true"]},
                {"id": "b", "cmd": ["/bin/true"], "needs": ["a"]}
              ]
            }"#,
        )
        .unwrap();
        let spec = load_pipeline(&path).unwrap();
        assert_eq!(spec.name, "sample");
        assert_eq!(spec.priority, PriorityClass::P2SwarmBatch);
        assert_eq!(spec.sandbox, SandboxTier::TierA);

        let report = CiRunReport {
            pipeline: "sample".into(),
            tenant: "ci".into(),
            cluster_id: ClusterId::from_ca_der(b"test-cluster"),
            coordinator_node: "m6-mini-1".into(),
            ledger_job_id: None,
            base_workspace_id: None,
            ws_create_ms: 0,
            ws_snap_ms: 0,
            ws_snap_files: 0,
            ws_snap_bytes: 0,
            total_wall_ms: 42,
            summed_exec_ms: 20,
            passed: true,
            jobs: vec![CiJobOutcome {
                id: "a".into(),
                wave: 1,
                status: "passed".into(),
                node_name: "m6-mini-1".into(),
                node_id: Some(NodeId::from_bytes([2; 32])),
                storm_state: Some(StormState::Green),
                workspace_id: None,
                fork_ms: 0,
                sync: None,
                sandbox_used: "linux:landlock+cgroupv2+netns".into(),
                exit_code: 0,
                timed_out: false,
                elapsed_ms: 20,
                wall_ms: 25,
                output_snap_id: None,
                stdout: "ok\n".into(),
                stderr: String::new(),
            }],
        };
        let rendered = format_report(&report, true);
        assert!(rendered.contains("PASS"));
        assert!(rendered.contains("linux:landlock+cgroupv2+netns"));
    }
}
