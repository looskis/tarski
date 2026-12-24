use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

use tarski_ci::{
    CiJobOutcome, CiJobSpec, CiPipelineSpec, CiRunReport, format_report, load_pipeline,
    plan_wave_placement, resolve_dag_waves,
};
use tarski_proto::{
    ExecRequest, JobChannel, LocalRequest, LocalResponse, NodeScheduleSnapshot, TenantId,
    WorkspaceId, now_unix_ms,
};
use tokio::task::JoinSet;

use crate::call_daemon;

#[derive(Debug, Clone)]
pub struct CiRunOptions {
    pub pipeline_path: PathBuf,
    pub from_dir: Option<PathBuf>,
    pub base_ws: Option<WorkspaceId>,
    pub record_ledger: bool,
    pub show_output: bool,
    pub report_json: Option<PathBuf>,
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
    let pipeline: CiPipelineSpec =
        load_pipeline(&opts.pipeline_path).map_err(|e| format!("failed to load pipeline: {e}"))?;
    let waves = resolve_dag_waves(&pipeline.jobs).map_err(|e| e.to_string())?;

    let started = Instant::now();
    let status = match call_daemon(socket, LocalRequest::Status).await? {
        LocalResponse::Status(s) => s,
        LocalResponse::Error(e) => return Err(e),
        other => return Err(format!("unexpected status response: {other:?}")),
    };
    let local_node_id = status.node_id;
    let local_node_name = status.node_name;
    let cluster_id = status.cluster_id;

    let tenant_id = ensure_tenant(socket, &pipeline.tenant).await?;

    let ledger_job_id = if opts.record_ledger {
        match call_daemon(
            socket,
            LocalRequest::CreateJob {
                tenant_id,
                title: format!("CI: {}", pipeline.name),
                prompt: format!(
                    "Distributed CI run ({} jobs) via native Rust `tarski ci run`",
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

    let mut all_results: Vec<CiJobOutcome> = Vec::new();
    let mut failed_jobs: HashSet<String> = HashSet::new();

    for (idx, wave) in waves.iter().enumerate() {
        let wave_num = idx + 1;
        let nodes: Vec<NodeScheduleSnapshot> =
            match call_daemon(socket, LocalRequest::SchedStatus).await? {
                LocalResponse::SchedSnapshot(s) => s,
                LocalResponse::Error(e) => return Err(e),
                other => return Err(format!("unexpected sched response: {other:?}")),
            };
        let placements = plan_wave_placement(wave, &nodes).map_err(|e| e.to_string())?;

        let mut join_set: JoinSet<Result<(usize, CiJobOutcome), String>> = JoinSet::new();
        for (order_idx, job) in wave.iter().cloned().enumerate() {
            let dep_failed = job.needs.iter().any(|d| failed_jobs.contains(d));
            if dep_failed {
                let outcome = CiJobOutcome {
                    id: job.id,
                    wave: wave_num,
                    status: "skipped".into(),
                    node_name: "-".into(),
                    node_id: None,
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
                    stderr: "dependency failed".into(),
                };
                join_set.spawn(async move { Ok((order_idx, outcome)) });
                continue;
            }

            let target = placements[&job.id].clone();
            let socket_owned = socket.to_path_buf();
            let pipeline_name = pipeline.name.clone();
            let isolate_forks = pipeline.isolate_forks;
            let default_priority = pipeline.priority;
            let default_sandbox = pipeline.sandbox;

            join_set.spawn(async move {
                let outcome = execute_ci_job(
                    &socket_owned,
                    &pipeline_name,
                    tenant_id,
                    ledger_job_id,
                    local_node_id,
                    base_ws_id,
                    isolate_forks,
                    default_priority,
                    default_sandbox,
                    wave_num,
                    job,
                    target,
                )
                .await?;
                Ok((order_idx, outcome))
            });
        }

        let mut wave_outcomes: HashMap<usize, CiJobOutcome> = HashMap::new();
        while let Some(res) = join_set.join_next().await {
            let (order_idx, outcome) = res.map_err(|e| format!("task join error: {e}"))??;
            if outcome.status != "passed" {
                failed_jobs.insert(outcome.id.clone());
            }
            wave_outcomes.insert(order_idx, outcome);
        }
        for order_idx in 0..wave.len() {
            if let Some(o) = wave_outcomes.remove(&order_idx) {
                all_results.push(o);
            }
        }
    }

    let total_wall_ms = started.elapsed().as_millis() as u64;
    let summed_exec_ms: u64 = all_results.iter().map(|r| r.elapsed_ms).sum();
    let passed = all_results.iter().all(|r| r.status == "passed");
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
    default_priority: tarski_proto::PriorityClass,
    default_sandbox: tarski_proto::SandboxTier,
    wave_num: usize,
    job: CiJobSpec,
    target: NodeScheduleSnapshot,
) -> Result<CiJobOutcome, String> {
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

    let req = ExecRequest {
        tenant_id,
        job_id: ledger_job_id,
        workspace_id: job_ws_id,
        command: job.cmd,
        sandbox: job.sandbox.unwrap_or(default_sandbox),
        priority: job.priority.unwrap_or(default_priority),
        egress_allow: Vec::new(),
        timeout_secs: job.timeout_secs,
        memory_max_mib: job.mem_mib,
        env: Vec::new(),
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

    Ok(CiJobOutcome {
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
    })
}
