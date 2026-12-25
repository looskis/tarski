use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use tarski_ci::{
    CiJobOutcome, CiJobSpec, CiPipelineSpec, CiRunReport, CommitOutcome, ContinuousRunEngine,
    ScheduledDispatch, TaskLifecycleState, format_report, load_pipeline, resolve_dag_waves,
};
use tarski_proto::{
    ArtifactManifest, EXEC_CONTRACT_VERSION, ExecRequest, FailureClass, JobChannel, LocalRequest,
    LocalResponse, NodeScheduleSnapshot, TenantId, WorkspaceId, now_unix_ms,
};
use tarski_ws::ArtifactRegistry;
use tokio::task::JoinSet;

use crate::call_daemon;

type JobExecOutput = (CiJobOutcome, Vec<ArtifactManifest>, Option<FailureClass>);

#[derive(Debug, Clone)]
pub struct CiRunOptions {
    pub pipeline_path: PathBuf,
    pub from_dir: Option<PathBuf>,
    pub base_ws: Option<WorkspaceId>,
    pub record_ledger: bool,
    pub show_output: bool,
    pub report_json: Option<PathBuf>,
    pub checkpoint_path: Option<PathBuf>,
    pub recover_from: Option<PathBuf>,
    pub emit_json: bool,
}

async fn ensure_tenant(socket: &Path, name: &str) -> Result<TenantId, String> {
    match call_daemon(socket, LocalRequest::ListTenants).await? {
        LocalResponse::Tenants(list) => {
            if let Some(found) = list.into_iter().find(|t| t.name == name) {
                return Ok(found.id);
            }
        }
        LocalResponse::Error(e) => return Err(e),
        other => return Err(format!("unexpected tenant list response: {other:?}")),
    }

    match call_daemon(
        socket,
        LocalRequest::CreateTenant {
            name: name.to_string(),
            quota_vram_mib: 12_288,
            quota_storage_gib: 100,
            priority_weight: 10,
        },
    )
    .await?
    {
        LocalResponse::Tenant(t) => Ok(t.id),
        LocalResponse::Error(e) => Err(e),
        other => Err(format!("unexpected tenant create response: {other:?}")),
    }
}

pub async fn run_ci_pipeline(socket: &Path, opts: CiRunOptions) -> Result<(), String> {
    let started = Instant::now();
    let status = match call_daemon(socket, LocalRequest::Status).await? {
        LocalResponse::Status(s) => s,
        LocalResponse::Error(e) => return Err(e),
        other => return Err(format!("unexpected status response: {other:?}")),
    };
    let local_node_id = status.node_id;
    let local_node_name = status.node_name;
    let cluster_id = status.cluster_id;

    let (mut engine, pipeline, tenant_id) = if let Some(ref ckpt) = opts.recover_from {
        let (eng, _recovered) = ContinuousRunEngine::recover_from_checkpoint(ckpt, now_unix_ms())
            .map_err(|e| format!("failed to recover checkpoint: {e}"))?;
        let pipe = eng.state().pipeline.clone();
        let tid = eng.state().tenant_id;
        (eng, pipe, tid)
    } else {
        let pipe: CiPipelineSpec = load_pipeline(&opts.pipeline_path)
            .map_err(|e| format!("failed to load pipeline: {e}"))?;
        let tid = ensure_tenant(socket, &pipe.tenant).await?;
        let run_id = format!("ci-{}-{}", pipe.name, now_unix_ms());
        let eng = ContinuousRunEngine::new(run_id, pipe.clone(), tid, local_node_id, now_unix_ms())
            .map_err(|e| e.to_string())?;
        (eng, pipe, tid)
    };

    // Keep topological depth solely for the `wave` column in CiRunReport (never as a barrier!).
    let waves = resolve_dag_waves(&pipeline.jobs).map_err(|e| e.to_string())?;
    let mut wave_by_id: HashMap<String, usize> = HashMap::new();
    let mut order_by_id: HashMap<String, usize> = HashMap::new();
    for (idx, job) in pipeline.jobs.iter().enumerate() {
        order_by_id.insert(job.id.clone(), idx);
    }
    for (w_idx, wave) in waves.iter().enumerate() {
        for job in wave {
            wave_by_id.insert(job.id.clone(), w_idx + 1);
        }
    }

    let ledger_job_id = if opts.record_ledger {
        match call_daemon(
            socket,
            LocalRequest::CreateJob {
                tenant_id,
                title: format!("CI: {}", pipeline.name),
                prompt: format!(
                    "Continuous distributed CI run ({} jobs) via native Rust `tarski ci run`",
                    pipeline.jobs.len()
                ),
                channel: JobChannel::Cli,
            },
        )
        .await?
        {
            LocalResponse::Job(job) => Some(job.id),
            LocalResponse::Error(e) => return Err(e),
            other => return Err(format!("unexpected job create response: {other:?}")),
        }
    } else {
        None
    };

    let mut base_ws_id = opts.base_ws;
    let mut ws_create_ms = 0u64;
    let mut ws_snap_ms = 0u64;
    let mut ws_snap_files = 0u32;
    let mut ws_snap_bytes = 0u64;

    if base_ws_id.is_none()
        && let Some(ref from_dir) = opts.from_dir
    {
        let abs = std::fs::canonicalize(from_dir)
            .unwrap_or_else(|_| from_dir.clone())
            .display()
            .to_string();
        let t0 = Instant::now();
        let ws_name = format!("ci-{}-{}", pipeline.name, now_unix_ms() / 1000);
        let ws = match call_daemon(
            socket,
            LocalRequest::WsCreate {
                tenant_id,
                name: ws_name,
                from_dir: Some(abs),
            },
        )
        .await?
        {
            LocalResponse::Workspace(w) => w,
            LocalResponse::Error(e) => return Err(e),
            other => return Err(format!("unexpected ws create response: {other:?}")),
        };
        ws_create_ms = t0.elapsed().as_millis() as u64;
        base_ws_id = Some(ws.id);
    }

    if let Some(ws_id) = base_ws_id {
        let t1 = Instant::now();
        let snap = match call_daemon(
            socket,
            LocalRequest::WsSnapshot {
                ws_id,
                label: "ci-base".into(),
            },
        )
        .await?
        {
            LocalResponse::WorkspaceSnap(s) => s,
            LocalResponse::Error(e) => return Err(e),
            other => return Err(format!("unexpected ws snapshot response: {other:?}")),
        };
        ws_snap_ms = t1.elapsed().as_millis() as u64;
        ws_snap_files = snap.file_count;
        ws_snap_bytes = snap.total_bytes;
    }

    // Seed artifact locality registry with any previously committed outputs on recovery.
    let artifacts = ArtifactRegistry::new();
    for task in engine.state().tasks.values() {
        for m in task.accepted_outputs.values() {
            artifacts.register_manifest(m.clone());
        }
    }

    let mut outcomes_by_id: HashMap<String, CiJobOutcome> = HashMap::new();
    let mut join_set: JoinSet<(ScheduledDispatch, Result<JobExecOutput, String>)> = JoinSet::new();

    // Event-driven continuous scheduling loop: as soon as task A commits, dependent task C is
    // immediately dispatched without waiting for unrelated task B to finish.
    while !engine.is_complete() {
        let nodes: Vec<NodeScheduleSnapshot> =
            match call_daemon(socket, LocalRequest::SchedStatus).await? {
                LocalResponse::SchedSnapshot(s) => s,
                LocalResponse::Error(e) => return Err(e),
                other => return Err(format!("unexpected sched response: {other:?}")),
            };
        let node_by_id: HashMap<_, _> = nodes.iter().map(|n| (n.node_id, n.clone())).collect();

        let dispatches = engine.plan_ready_dispatches(&nodes, &[], &artifacts, 150);
        for dispatch in dispatches {
            let Some(task) = engine.state().tasks.get(&dispatch.task_id) else {
                continue;
            };
            let job = task.spec.clone();
            let lease_ms = job.timeout_secs.saturating_add(30).saturating_mul(1000);
            let now = now_unix_ms();
            let res_id = format!("res-{}", dispatch.attempt.attempt_id);
            engine
                .mark_reserved(&dispatch, res_id, now.saturating_add(lease_ms), now)
                .map_err(|e| e.to_string())?;
            let _ = engine.mark_attempt_phase(&dispatch.attempt, TaskLifecycleState::Executing);

            if let Some(ref ckpt) = opts.checkpoint_path {
                engine
                    .save_checkpoint(ckpt)
                    .map_err(|e| format!("checkpoint save failed: {e}"))?;
            }

            let target = node_by_id[&dispatch.node_id].clone();
            let socket_owned = socket.to_path_buf();
            let pipeline_name = pipeline.name.clone();
            let isolate_forks = pipeline.isolate_forks;
            let wave_num = *wave_by_id.get(&job.id).unwrap_or(&1);
            let dispatch_clone = dispatch.clone();

            join_set.spawn(async move {
                let res = execute_ci_job(
                    &socket_owned,
                    &pipeline_name,
                    tenant_id,
                    ledger_job_id,
                    local_node_id,
                    base_ws_id,
                    isolate_forks,
                    wave_num,
                    job,
                    dispatch_clone.clone(),
                    target,
                )
                .await;
                (dispatch_clone, res)
            });
        }

        if join_set.is_empty() {
            let ready = engine.ready_queue();
            if !ready.is_empty() {
                let summary: Vec<String> = nodes
                    .iter()
                    .map(|n| {
                        format!(
                            "{}({:?}, excl={:?})",
                            n.node_name, n.readiness, n.exclusion_reason
                        )
                    })
                    .collect();
                return Err(format!(
                    "no eligible cluster node for ready task(s) [{}]; cluster inventory: {}",
                    ready.join(", "),
                    summary.join("; ")
                ));
            }
            break;
        }

        if let Some(joined) = join_set.join_next().await {
            let (dispatch, exec_res) = joined.map_err(|e| format!("task join error: {e}"))?;
            let wave_num = *wave_by_id.get(&dispatch.task_id).unwrap_or(&1);

            match exec_res {
                Ok((outcome, committed_outputs, failure_class)) => {
                    for m in &committed_outputs {
                        artifacts.register_manifest(m.clone());
                    }
                    let commit = engine.commit_attempt(
                        &dispatch.attempt,
                        outcome.exit_code,
                        committed_outputs,
                        failure_class,
                        now_unix_ms(),
                    );
                    if !matches!(commit, CommitOutcome::RequeuedForRetry { .. }) {
                        outcomes_by_id.insert(dispatch.task_id.clone(), outcome);
                    }
                }
                Err(err_msg) => {
                    let commit = engine.commit_attempt(
                        &dispatch.attempt,
                        -1,
                        Vec::new(),
                        Some(FailureClass::Infrastructure),
                        now_unix_ms(),
                    );
                    if !matches!(commit, CommitOutcome::RequeuedForRetry { .. }) {
                        outcomes_by_id.insert(
                            dispatch.task_id.clone(),
                            CiJobOutcome {
                                id: dispatch.task_id.clone(),
                                wave: wave_num,
                                status: "failed".into(),
                                node_name: dispatch.node_name.clone(),
                                node_id: Some(dispatch.node_id),
                                storm_state: None,
                                workspace_id: None,
                                fork_ms: 0,
                                sync: None,
                                sandbox_used: String::new(),
                                exit_code: -1,
                                timed_out: false,
                                elapsed_ms: 0,
                                wall_ms: 0,
                                output_snap_id: None,
                                stdout: String::new(),
                                stderr: err_msg,
                            },
                        );
                    }
                }
            }

            if let Some(ref ckpt) = opts.checkpoint_path {
                engine
                    .save_checkpoint(ckpt)
                    .map_err(|e| format!("checkpoint save failed: {e}"))?;
            }
        }
    }

    // Populate skipped/cancelled entries for tasks whose upstream dependencies failed.
    let mut all_results: Vec<CiJobOutcome> = Vec::with_capacity(pipeline.jobs.len());
    for job in &pipeline.jobs {
        if let Some(o) = outcomes_by_id.remove(&job.id) {
            all_results.push(o);
        } else {
            let wave_num = *wave_by_id.get(&job.id).unwrap_or(&1);
            let st = engine
                .state()
                .tasks
                .get(&job.id)
                .map(|t| t.state)
                .unwrap_or(TaskLifecycleState::Cancelled);
            let status_str = match st {
                TaskLifecycleState::Committed => "passed",
                TaskLifecycleState::Failed => "failed",
                _ => "skipped",
            };
            all_results.push(CiJobOutcome {
                id: job.id.clone(),
                wave: wave_num,
                status: status_str.into(),
                node_name: "-".into(),
                node_id: None,
                storm_state: None,
                workspace_id: None,
                fork_ms: 0,
                sync: None,
                sandbox_used: String::new(),
                exit_code: if status_str == "passed" { 0 } else { -1 },
                timed_out: false,
                elapsed_ms: 0,
                wall_ms: 0,
                output_snap_id: None,
                stdout: String::new(),
                stderr: if status_str == "skipped" {
                    "dependency failed".into()
                } else {
                    String::new()
                },
            });
        }
    }

    all_results.sort_by_key(|o| {
        (
            o.wave,
            *order_by_id.get(&o.id).unwrap_or(&usize::MAX),
            o.id.clone(),
        )
    });

    let total_wall_ms = started.elapsed().as_millis() as u64;
    let summed_exec_ms: u64 = all_results.iter().map(|r| r.elapsed_ms).sum();
    let passed = engine.all_committed();
    let passed_count = all_results.iter().filter(|r| r.status == "passed").count();

    if let Some(job_id) = ledger_job_id {
        let summary = format!(
            "CI {}: {} ({}/{} passed, wall={}ms, exec_sum={}ms)",
            pipeline.name,
            if passed { "PASSED" } else { "FAILED" },
            passed_count,
            all_results.len(),
            total_wall_ms,
            summed_exec_ms
        );
        let _ = call_daemon(
            socket,
            LocalRequest::AmendJob {
                job_id,
                text: summary,
                channel: JobChannel::Cli,
            },
        )
        .await;
    }

    let report = CiRunReport {
        pipeline: pipeline.name,
        tenant: pipeline.tenant,
        cluster_id,
        coordinator_node: local_node_name,
        ledger_job_id,
        base_workspace_id: base_ws_id,
        ws_create_ms,
        ws_snap_ms,
        ws_snap_files,
        ws_snap_bytes,
        total_wall_ms,
        summed_exec_ms,
        passed,
        jobs: all_results,
    };

    if let Some(ref path) = opts.report_json {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let body = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
        std::fs::write(path, format!("{body}\n")).map_err(|e| e.to_string())?;
    }

    if opts.emit_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!("{}", format_report(&report, opts.show_output));
    }

    if passed {
        Ok(())
    } else {
        Err(format!(
            "CI pipeline '{}' failed ({}/{} jobs passed)",
            report.pipeline,
            passed_count,
            report.jobs.len()
        ))
    }
}

#[allow(clippy::too_many_arguments)]
async fn execute_ci_job(
    socket: &Path,
    pipeline_name: &str,
    tenant_id: TenantId,
    ledger_job_id: Option<tarski_proto::JobId>,
    local_node_id: tarski_proto::NodeId,
    base_ws_id: Option<WorkspaceId>,
    isolate_forks: bool,
    wave_num: usize,
    job: CiJobSpec,
    dispatch: ScheduledDispatch,
    target: NodeScheduleSnapshot,
) -> Result<JobExecOutput, String> {
    let mut job_ws_id = base_ws_id;
    let mut fork_ms = 0u64;
    let mut sync_info = None;

    if let Some(base_id) = base_ws_id
        && isolate_forks
    {
        let tf = Instant::now();
        let fork_name = format!("{}-{}-{}", pipeline_name, job.id, now_unix_ms() % 100_000);
        match call_daemon(
            socket,
            LocalRequest::WsFork {
                ws_id: base_id,
                snap_id: None,
                new_name: fork_name,
            },
        )
        .await?
        {
            LocalResponse::Workspace(w) => {
                job_ws_id = Some(w.id);
                fork_ms = tf.elapsed().as_millis() as u64;
            }
            LocalResponse::Error(e) => return Err(format!("ws fork for '{}': {e}", job.id)),
            other => return Err(format!("unexpected ws fork response: {other:?}")),
        }
    }

    if let Some(ws_id) = job_ws_id
        && target.node_id != local_node_id
    {
        match call_daemon(
            socket,
            LocalRequest::WsSync {
                ws_id,
                target_node: target.node_id,
            },
        )
        .await?
        {
            LocalResponse::WorkspaceSynced(s) => sync_info = Some(s),
            LocalResponse::Error(e) => return Err(format!("ws sync for '{}': {e}", job.id)),
            other => return Err(format!("unexpected ws sync response: {other:?}")),
        }
    }

    let memory_max_mib = dispatch.resources.memory_mib;
    let req = ExecRequest {
        contract_version: EXEC_CONTRACT_VERSION,
        tenant_id,
        job_id: ledger_job_id,
        attempt: Some(dispatch.attempt),
        workspace_id: job_ws_id,
        command: job.cmd,
        sandbox: dispatch.sandbox,
        priority: dispatch.priority,
        resources: Some(dispatch.resources),
        inputs: dispatch.inputs,
        outputs: dispatch.outputs,
        egress_allow: dispatch.egress_allow,
        timeout_secs: job.timeout_secs,
        memory_max_mib,
        env: dispatch.env,
    };

    let te = Instant::now();
    let res = match call_daemon(
        socket,
        LocalRequest::ExecRun {
            req: Box::new(req),
            target_node: Some(target.node_id),
        },
    )
    .await?
    {
        LocalResponse::ExecCompleted(r) => *r,
        LocalResponse::Error(e) => {
            return Err(format!("exec '{}' on {}: {e}", job.id, target.node_name));
        }
        other => return Err(format!("unexpected exec response: {other:?}")),
    };
    let wall_ms = te.elapsed().as_millis() as u64;
    let ok = !res.timed_out && res.exit_code == 0;
    let committed_outputs = res.committed_outputs;
    let failure_class = res.failure_class;

    let outcome = CiJobOutcome {
        id: job.id,
        wave: wave_num,
        status: if ok { "passed" } else { "failed" }.into(),
        node_name: target.node_name,
        node_id: Some(target.node_id),
        storm_state: Some(target.storm_state),
        workspace_id: job_ws_id,
        fork_ms,
        sync: sync_info,
        sandbox_used: res.sandbox_used,
        exit_code: res.exit_code,
        timed_out: res.timed_out,
        elapsed_ms: res.elapsed_ms,
        wall_ms,
        output_snap_id: res.output_snap_id,
        stdout: res.stdout,
        stderr: res.stderr,
    };

    Ok((outcome, committed_outputs, failure_class))
}
