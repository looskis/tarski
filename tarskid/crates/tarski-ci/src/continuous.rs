use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde::{Deserialize, Serialize};
use tarski_proto::{
    ArtifactManifest, AttemptIdentity, FailureClass, InputBinding, NamedOutputSpec, NodeId,
    NodeReadinessState, NodeScheduleSnapshot, PathMeasurement, PriorityClass, ResourceRequirements,
    SandboxTier, StormState, TenantId,
};
use tarski_ws::ArtifactRegistry;

use crate::{CiError, CiJobSpec, CiPipelineSpec, RetryPolicy, validate_pipeline};

/// Lifecycle state of a single logical task inside a continuous CI run (unified-compute §9).
#[derive(Debug, Copy, Clone, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskLifecycleState {
    Waiting,
    Ready,
    Reserved,
    Staging,
    Executing,
    Verifying,
    Committed,
    Failed,
    Cancelled,
}

impl TaskLifecycleState {
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Committed | Self::Failed | Self::Cancelled)
    }

    pub fn is_in_flight(self) -> bool {
        matches!(
            self,
            Self::Reserved | Self::Staging | Self::Executing | Self::Verifying
        )
    }
}

/// Durable record of one execution attempt of a task on one worker node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttemptRecord {
    pub identity: AttemptIdentity,
    pub node_id: NodeId,
    pub node_name: String,
    pub reservation_id: String,
    pub lease_expires_at_ms: u64,
    pub state: TaskLifecycleState,
    pub started_at_ms: u64,
    pub finished_at_ms: Option<u64>,
    pub exit_code: Option<i32>,
    pub failure_class: Option<FailureClass>,
    pub committed_outputs: Vec<ArtifactManifest>,
    pub placement_reason: String,
    pub rejected_alternative: Option<String>,
}

/// Durable per-task state tracking generation fencing and single accepted verdict.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRecord {
    pub spec: CiJobSpec,
    pub state: TaskLifecycleState,
    pub current_generation: u64,
    pub infra_retries_used: u32,
    pub attempts: Vec<AttemptRecord>,
    pub accepted_attempt_id: Option<String>,
    pub accepted_outputs: HashMap<String, ArtifactManifest>,
}

/// Durable run checkpoint persisted across coordinator restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DurableRunState {
    pub run_id: String,
    pub pipeline: CiPipelineSpec,
    pub tenant_id: TenantId,
    pub coordinator_node: NodeId,
    pub run_generation: u64,
    pub cancelled: bool,
    pub created_at_ms: u64,
    pub tasks: BTreeMap<String, TaskRecord>,
}

/// A ready task paired with its resolved immutable input bindings, declared outputs, per-task
/// environment/egress bindings, exact resource requirements, and chosen placement.
#[derive(Debug, Clone)]
pub struct ScheduledDispatch {
    pub attempt: AttemptIdentity,
    pub task_id: String,
    pub node_id: NodeId,
    pub node_name: String,
    pub inputs: Vec<InputBinding>,
    pub outputs: Vec<NamedOutputSpec>,
    pub env: Vec<(String, String)>,
    pub egress_allow: Vec<String>,
    pub resources: ResourceRequirements,
    pub sandbox: SandboxTier,
    pub priority: PriorityClass,
    pub predicted_finish_ms: u64,
    pub predicted_transfer_ms: u64,
    pub placement_reason: String,
    pub rejected_alternative: Option<String>,
}

/// Outcome of attempting to commit a task attempt's result under single-winner generation fencing.
#[derive(Debug, Clone, Eq, PartialEq)]
pub enum CommitOutcome {
    Committed {
        newly_ready: Vec<String>,
    },
    FailedTerminal {
        failure_class: FailureClass,
        reason: String,
    },
    RequeuedForRetry {
        next_generation: u64,
        reason: String,
    },
    RejectedStaleGeneration {
        expected_generation: u64,
        got_generation: u64,
    },
    RejectedAlreadyCommitted {
        accepted_attempt_id: String,
    },
    RejectedCancelled,
    RejectedMissingRequiredOutput {
        missing_name: String,
    },
}

/// Active lease handle returned on cancellation so the runtime can tear down running helpers.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ActiveLeaseHandle {
    pub task_id: String,
    pub attempt_id: String,
    pub node_id: NodeId,
    pub reservation_id: String,
}

/// Continuous, event-driven, durable DAG scheduler replacing whole-wave barriers (unified-compute §8–9).
pub struct ContinuousRunEngine {
    state: DurableRunState,
    critical_path_ms: HashMap<String, u64>,
}

impl ContinuousRunEngine {
    pub fn new(
        run_id: String,
        pipeline: CiPipelineSpec,
        tenant_id: TenantId,
        coordinator_node: NodeId,
        now_ms: u64,
    ) -> Result<Self, CiError> {
        validate_pipeline(&pipeline)?;
        let critical_path_ms = compute_critical_paths(&pipeline.jobs);
        let mut tasks = BTreeMap::new();
        for job in &pipeline.jobs {
            tasks.insert(
                job.id.clone(),
                TaskRecord {
                    spec: job.clone(),
                    state: TaskLifecycleState::Waiting,
                    current_generation: 0,
                    infra_retries_used: 0,
                    attempts: Vec::new(),
                    accepted_attempt_id: None,
                    accepted_outputs: HashMap::new(),
                },
            );
        }
        let mut engine = Self {
            state: DurableRunState {
                run_id,
                pipeline,
                tenant_id,
                coordinator_node,
                run_generation: 1,
                cancelled: false,
                created_at_ms: now_ms,
                tasks,
            },
            critical_path_ms,
        };
        let _ = engine.promote_ready_tasks();
        Ok(engine)
    }

    pub fn state(&self) -> &DurableRunState {
        &self.state
    }

    pub fn is_complete(&self) -> bool {
        self.state.tasks.values().all(|t| t.state.is_terminal())
    }

    pub fn all_committed(&self) -> bool {
        !self.state.cancelled
            && self
                .state
                .tasks
                .values()
                .all(|t| t.state == TaskLifecycleState::Committed)
    }

    pub fn save_checkpoint(&self, path: &Path) -> Result<(), CiError> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tarski_ckpt_tmp");
        let body = serde_json::to_string_pretty(&self.state)?;
        std::fs::write(&tmp, body)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Recover durable run state after a coordinator restart: preserves all committed tasks and
    /// accepted outputs, fences orphaned in-flight attempts by bumping generation, and requeues
    /// only eligible replayable work.
    pub fn recover_from_checkpoint(
        path: &Path,
        now_ms: u64,
    ) -> Result<(Self, Vec<String>), CiError> {
        let raw = std::fs::read_to_string(path)?;
        let mut state: DurableRunState = serde_json::from_str(&raw)?;
        state.run_generation = state.run_generation.saturating_add(1);
        let critical_path_ms = compute_critical_paths(&state.pipeline.jobs);

        let mut recovered_tasks = Vec::new();
        for task in state.tasks.values_mut() {
            if task.state.is_in_flight() {
                if let Some(last) = task.attempts.last_mut()
                    && !last.state.is_terminal()
                {
                    last.state = TaskLifecycleState::Failed;
                    last.finished_at_ms = Some(now_ms);
                    last.failure_class = Some(FailureClass::WorkerUnresponsive);
                }
                if state.cancelled {
                    task.state = TaskLifecycleState::Cancelled;
                } else {
                    task.current_generation = task.current_generation.saturating_add(1);
                    task.state = TaskLifecycleState::Ready;
                    recovered_tasks.push(task.spec.id.clone());
                }
            }
        }

        let mut engine = Self {
            state,
            critical_path_ms,
        };
        if !engine.state.cancelled {
            let _ = engine.promote_ready_tasks();
        }
        Ok((engine, recovered_tasks))
    }

    /// Promote all `Waiting` tasks whose ordering `needs` and declared `inputs` have committed.
    /// Does NOT wait for unrelated tasks in the same wave!
    pub fn promote_ready_tasks(&mut self) -> Vec<String> {
        if self.state.cancelled {
            return Vec::new();
        }
        let mut newly_ready = Vec::new();
        let ids: Vec<String> = self.state.tasks.keys().cloned().collect();

        for id in ids {
            let Some(task) = self.state.tasks.get(&id) else {
                continue;
            };
            if task.state != TaskLifecycleState::Waiting {
                continue;
            }
            let mut dep_failed = false;
            let mut all_ready = true;

            for dep in &task.spec.needs {
                match self.state.tasks.get(dep).map(|t| t.state) {
                    Some(TaskLifecycleState::Committed) => {}
                    Some(TaskLifecycleState::Failed | TaskLifecycleState::Cancelled) => {
                        dep_failed = true;
                        break;
                    }
                    _ => {
                        all_ready = false;
                    }
                }
            }
            for inp in &task.spec.inputs {
                match self.state.tasks.get(&inp.from_task) {
                    Some(prod) if prod.state == TaskLifecycleState::Committed => {
                        if !prod.accepted_outputs.contains_key(&inp.artifact_name) {
                            dep_failed = true;
                            break;
                        }
                    }
                    Some(prod)
                        if matches!(
                            prod.state,
                            TaskLifecycleState::Failed | TaskLifecycleState::Cancelled
                        ) =>
                    {
                        dep_failed = true;
                        break;
                    }
                    _ => {
                        all_ready = false;
                    }
                }
            }

            if dep_failed {
                if let Some(t) = self.state.tasks.get_mut(&id) {
                    t.state = TaskLifecycleState::Cancelled;
                }
            } else if all_ready {
                if let Some(t) = self.state.tasks.get_mut(&id) {
                    t.state = TaskLifecycleState::Ready;
                }
                newly_ready.push(id);
            }
        }
        newly_ready
    }

    /// Return all currently `Ready` task IDs sorted by longest remaining critical path first.
    pub fn ready_queue(&self) -> Vec<String> {
        let mut ready: Vec<(u64, String)> = self
            .state
            .tasks
            .values()
            .filter(|t| t.state == TaskLifecycleState::Ready)
            .map(|t| {
                let cp = *self.critical_path_ms.get(&t.spec.id).unwrap_or(&0);
                (cp, t.spec.id.clone())
            })
            .collect();
        ready.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        ready.into_iter().map(|(_, id)| id).collect()
    }

    /// Plan the next dispatchable tasks from the ready queue using live capacity, locality,
    /// empirical path transfer speeds, and automatic local fallback when remote staging loses.
    pub fn plan_ready_dispatches(
        &self,
        nodes: &[NodeScheduleSnapshot],
        paths: &[PathMeasurement],
        artifacts: &ArtifactRegistry,
        remote_setup_overhead_ms: u64,
    ) -> Vec<ScheduledDispatch> {
        if self.state.cancelled {
            return Vec::new();
        }
        let mut planned_jobs: HashMap<NodeId, u32> = HashMap::new();
        let mut planned_bw: HashMap<NodeId, u32> = HashMap::new();
        let mut planned_mem: HashMap<NodeId, u64> = HashMap::new();
        let mut planned_cpus: HashMap<NodeId, u32> = HashMap::new();
        let mut planned_exclusive: HashSet<NodeId> = HashSet::new();

        let mut dispatches = Vec::new();
        for task_id in self.ready_queue() {
            let Some(task) = self.state.tasks.get(&task_id) else {
                continue;
            };
            let sandbox = task.spec.sandbox.unwrap_or(self.state.pipeline.sandbox);
            let priority = task.spec.priority.unwrap_or(self.state.pipeline.priority);
            let mut resources = task.spec.effective_resources();
            let resolved_inputs = match self.resolve_inputs(&task.spec) {
                Ok(i) => i,
                Err(_) => continue,
            };

            let mut candidates: Vec<(u64, u64, &NodeScheduleSnapshot, String)> = Vec::new();
            for node in nodes {
                if let Some(ref pin) = task.spec.node
                    && node.node_name != *pin
                    && node.node_id.to_string() != *pin
                    && node.node_id.short() != *pin
                {
                    continue;
                }
                if !is_node_eligible_for_dispatch(
                    node,
                    sandbox,
                    priority,
                    &resources,
                    planned_jobs.get(&node.node_id).copied().unwrap_or(0),
                    planned_bw.get(&node.node_id).copied().unwrap_or(0),
                    planned_mem.get(&node.node_id).copied().unwrap_or(0),
                    planned_cpus.get(&node.node_id).copied().unwrap_or(0),
                    planned_exclusive.contains(&node.node_id),
                ) {
                    continue;
                }

                let transfer_ms = estimate_input_transfer_ms(
                    node.node_id,
                    &resolved_inputs,
                    &self.state.tasks,
                    artifacts,
                    paths,
                );
                let is_local = node.node_id == self.state.coordinator_node;
                let setup_ms = if is_local {
                    0
                } else {
                    remote_setup_overhead_ms
                };
                let compute_ms = task.spec.estimated_duration_ms.unwrap_or(10_000);
                // Charge queueing/contention penalty for already-active + planned tasks on this node.
                let concurrency_load =
                    node.active_exec_jobs + planned_jobs.get(&node.node_id).copied().unwrap_or(0);
                let contention_ms = (concurrency_load as u64) * (compute_ms / 2).max(500);
                let storm_ms = match node.storm_state {
                    StormState::Green => 0,
                    StormState::Yellow => 2_500,
                    StormState::Orange => 10_000,
                    StormState::Red => 60_000,
                };
                let predicted_finish_ms =
                    transfer_ms + setup_ms + compute_ms + contention_ms + storm_ms;
                let reason = format!(
                    "{} pred_finish={}ms (xfer={}ms setup={}ms load={})",
                    node.node_name, predicted_finish_ms, transfer_ms, setup_ms, concurrency_load
                );
                candidates.push((predicted_finish_ms, transfer_ms, node, reason));
            }

            if candidates.is_empty() {
                continue;
            }
            // Prefer lowest predicted finish time; tie-break favoring coordinator local execution
            // (cost-aware fallback: avoid paying remote staging for zero latency gain).
            candidates.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| {
                        let a_loc = a.2.node_id == self.state.coordinator_node;
                        let b_loc = b.2.node_id == self.state.coordinator_node;
                        b_loc.cmp(&a_loc)
                    })
                    .then_with(|| a.2.node_name.cmp(&b.2.node_name))
            });

            let (best_finish, best_xfer, chosen, reason) = candidates[0].clone();
            let rejected_alt = candidates.get(1).map(|c| c.3.clone());

            let matched_exclusive = matched_profile_for_node(chosen, sandbox, &resources)
                .is_some_and(|p| p.exclusive_host);
            if matched_exclusive {
                resources.exclusive_host = true;
            }

            let next_gen = task.current_generation + 1;
            let attempt = AttemptIdentity {
                run_id: self.state.run_id.clone(),
                task_id: task.spec.id.clone(),
                attempt_id: format!("{}-g{}", task.spec.id, next_gen),
                owner_generation: next_gen,
            };

            *planned_jobs.entry(chosen.node_id).or_insert(0) += 1;
            *planned_bw.entry(chosen.node_id).or_insert(0) += resources.dram_bw_cost;
            *planned_mem.entry(chosen.node_id).or_insert(0) += resources.memory_mib;
            *planned_cpus.entry(chosen.node_id).or_insert(0) += resources.cpu_slots;
            if resources.exclusive_host {
                planned_exclusive.insert(chosen.node_id);
            }

            dispatches.push(ScheduledDispatch {
                attempt,
                task_id: task.spec.id.clone(),
                node_id: chosen.node_id,
                node_name: chosen.node_name.clone(),
                inputs: resolved_inputs,
                outputs: task.spec.outputs.clone(),
                env: task.spec.env.clone(),
                egress_allow: task.spec.egress_allow.clone(),
                resources,
                sandbox,
                priority,
                predicted_finish_ms: best_finish,
                predicted_transfer_ms: best_xfer,
                placement_reason: reason,
                rejected_alternative: rejected_alt,
            });
        }
        dispatches
    }

    /// Record an accepted worker reservation and transition the task from `Ready` -> `Reserved`.
    pub fn mark_reserved(
        &mut self,
        dispatch: &ScheduledDispatch,
        reservation_id: String,
        lease_expires_at_ms: u64,
        now_ms: u64,
    ) -> Result<(), CiError> {
        let task =
            self.state.tasks.get_mut(&dispatch.task_id).ok_or_else(|| {
                CiError::Scheduling(format!("unknown task '{}'", dispatch.task_id))
            })?;
        if task.state != TaskLifecycleState::Ready {
            return Err(CiError::Scheduling(format!(
                "task '{}' is {:?}, not Ready",
                dispatch.task_id, task.state
            )));
        }
        task.current_generation = dispatch.attempt.owner_generation;
        task.state = TaskLifecycleState::Reserved;
        task.attempts.push(AttemptRecord {
            identity: dispatch.attempt.clone(),
            node_id: dispatch.node_id,
            node_name: dispatch.node_name.clone(),
            reservation_id,
            lease_expires_at_ms,
            state: TaskLifecycleState::Reserved,
            started_at_ms: now_ms,
            finished_at_ms: None,
            exit_code: None,
            failure_class: None,
            committed_outputs: Vec::new(),
            placement_reason: dispatch.placement_reason.clone(),
            rejected_alternative: dispatch.rejected_alternative.clone(),
        });
        Ok(())
    }

    /// Transition an active attempt through `Staging` / `Executing` / `Verifying`.
    pub fn mark_attempt_phase(
        &mut self,
        attempt: &AttemptIdentity,
        phase: TaskLifecycleState,
    ) -> Result<(), CiError> {
        let task =
            self.state.tasks.get_mut(&attempt.task_id).ok_or_else(|| {
                CiError::Scheduling(format!("unknown task '{}'", attempt.task_id))
            })?;
        if task.current_generation != attempt.owner_generation {
            return Err(CiError::Scheduling(format!(
                "stale generation {} for task '{}' (current={})",
                attempt.owner_generation, attempt.task_id, task.current_generation
            )));
        }
        task.state = phase;
        if let Some(rec) = task
            .attempts
            .iter_mut()
            .rev()
            .find(|a| a.identity == *attempt)
        {
            rec.state = phase;
        }
        Ok(())
    }

    /// Reconcile expired leases (e.g. lost/crashed worker) at `now_ms`.
    /// Requeues replayable tasks (`RetryPolicy::InfrastructureOnly`) with a bumped generation so
    /// stale completions from the lost worker can never commit.
    pub fn reconcile_expired_leases(&mut self, now_ms: u64) -> Vec<String> {
        let mut requeued = Vec::new();
        for task in self.state.tasks.values_mut() {
            if !task.state.is_in_flight() {
                continue;
            }
            let expired = task
                .attempts
                .last()
                .is_some_and(|a| !a.state.is_terminal() && a.lease_expires_at_ms <= now_ms);
            if !expired {
                continue;
            }
            if let Some(last) = task.attempts.last_mut() {
                last.state = TaskLifecycleState::Failed;
                last.finished_at_ms = Some(now_ms);
                last.failure_class = Some(FailureClass::WorkerUnresponsive);
            }
            match task.spec.retry_policy {
                RetryPolicy::InfrastructureOnly { max_retries }
                    if task.infra_retries_used < max_retries && !self.state.cancelled =>
                {
                    task.infra_retries_used += 1;
                    task.current_generation += 1;
                    task.state = TaskLifecycleState::Ready;
                    requeued.push(task.spec.id.clone());
                }
                _ => {
                    task.state = TaskLifecycleState::Failed;
                }
            }
        }
        let _ = self.promote_ready_tasks();
        requeued
    }

    /// Authoritative single-winner commit rule for a completed task attempt.
    pub fn commit_attempt(
        &mut self,
        attempt: &AttemptIdentity,
        exit_code: i32,
        outputs: Vec<ArtifactManifest>,
        failure_class: Option<FailureClass>,
        now_ms: u64,
    ) -> CommitOutcome {
        if self.state.cancelled {
            return CommitOutcome::RejectedCancelled;
        }
        let Some(task) = self.state.tasks.get_mut(&attempt.task_id) else {
            return CommitOutcome::FailedTerminal {
                failure_class: FailureClass::Infrastructure,
                reason: format!("unknown task '{}'", attempt.task_id),
            };
        };
        if let Some(ref accepted) = task.accepted_attempt_id {
            return CommitOutcome::RejectedAlreadyCommitted {
                accepted_attempt_id: accepted.clone(),
            };
        }
        if attempt.owner_generation != task.current_generation {
            return CommitOutcome::RejectedStaleGeneration {
                expected_generation: task.current_generation,
                got_generation: attempt.owner_generation,
            };
        }

        // Check declared required outputs before accepting a 0 exit code!
        let mut by_name: HashMap<String, ArtifactManifest> = HashMap::new();
        for m in &outputs {
            by_name.insert(m.name.clone(), m.clone());
        }
        if exit_code == 0 && failure_class.is_none() {
            for spec in &task.spec.outputs {
                if spec.required && !by_name.contains_key(&spec.name) {
                    if let Some(rec) = task
                        .attempts
                        .iter_mut()
                        .rev()
                        .find(|a| a.identity == *attempt)
                    {
                        rec.state = TaskLifecycleState::Failed;
                        rec.finished_at_ms = Some(now_ms);
                        rec.exit_code = Some(exit_code);
                        rec.failure_class = Some(FailureClass::InvalidOutput);
                    }
                    let missing = spec.name.clone();
                    task.state = TaskLifecycleState::Failed;
                    let _ = self.promote_ready_tasks();
                    return CommitOutcome::RejectedMissingRequiredOutput {
                        missing_name: missing,
                    };
                }
            }

            if let Some(rec) = task
                .attempts
                .iter_mut()
                .rev()
                .find(|a| a.identity == *attempt)
            {
                rec.state = TaskLifecycleState::Committed;
                rec.finished_at_ms = Some(now_ms);
                rec.exit_code = Some(0);
                rec.committed_outputs = outputs;
            }
            task.accepted_attempt_id = Some(attempt.attempt_id.clone());
            task.accepted_outputs = by_name;
            task.state = TaskLifecycleState::Committed;

            let newly_ready = self.promote_ready_tasks();
            return CommitOutcome::Committed { newly_ready };
        }

        let class = failure_class.unwrap_or(FailureClass::TaskFailed);
        if let Some(rec) = task
            .attempts
            .iter_mut()
            .rev()
            .find(|a| a.identity == *attempt)
        {
            rec.state = TaskLifecycleState::Failed;
            rec.finished_at_ms = Some(now_ms);
            rec.exit_code = Some(exit_code);
            rec.failure_class = Some(class);
        }

        if class.is_infrastructure_retryable()
            && let RetryPolicy::InfrastructureOnly { max_retries } = task.spec.retry_policy
            && task.infra_retries_used < max_retries
        {
            task.infra_retries_used += 1;
            task.current_generation += 1;
            task.state = TaskLifecycleState::Ready;
            return CommitOutcome::RequeuedForRetry {
                next_generation: task.current_generation,
                reason: format!("retryable {:?} failure", class),
            };
        }

        task.state = TaskLifecycleState::Failed;
        let _ = self.promote_ready_tasks();
        CommitOutcome::FailedTerminal {
            failure_class: class,
            reason: format!(
                "task '{}' failed with {:?} (exit={exit_code})",
                attempt.task_id, class
            ),
        }
    }

    /// Cancel the run, freeze new admissions, and return all in-flight worker leases to tear down.
    pub fn cancel_run(&mut self, now_ms: u64) -> Vec<ActiveLeaseHandle> {
        self.state.cancelled = true;
        let mut leases = Vec::new();
        for task in self.state.tasks.values_mut() {
            if !task.state.is_terminal() {
                if task.state.is_in_flight()
                    && let Some(last) = task.attempts.last_mut()
                    && !last.state.is_terminal()
                {
                    leases.push(ActiveLeaseHandle {
                        task_id: task.spec.id.clone(),
                        attempt_id: last.identity.attempt_id.clone(),
                        node_id: last.node_id,
                        reservation_id: last.reservation_id.clone(),
                    });
                    last.state = TaskLifecycleState::Cancelled;
                    last.finished_at_ms = Some(now_ms);
                    last.failure_class = Some(FailureClass::Cancelled);
                }
                task.state = TaskLifecycleState::Cancelled;
            }
        }
        leases
    }

    pub fn is_finished(&self) -> bool {
        self.state.tasks.values().all(|t| t.state.is_terminal())
    }

    pub fn passed(&self) -> bool {
        !self.state.cancelled
            && self
                .state
                .tasks
                .values()
                .all(|t| t.state == TaskLifecycleState::Committed)
    }

    fn resolve_inputs(&self, spec: &CiJobSpec) -> Result<Vec<InputBinding>, CiError> {
        let mut out = Vec::with_capacity(spec.inputs.len());
        for inp in &spec.inputs {
            let prod = self.state.tasks.get(&inp.from_task).ok_or_else(|| {
                CiError::InvalidPipeline(format!("missing producer task '{}'", inp.from_task))
            })?;
            let manifest = prod
                .accepted_outputs
                .get(&inp.artifact_name)
                .ok_or_else(|| {
                    CiError::Scheduling(format!(
                        "producer '{}' has not committed output '{}'",
                        inp.from_task, inp.artifact_name
                    ))
                })?;
            out.push(InputBinding {
                name: inp.name.clone(),
                artifact_digest: manifest.artifact_digest,
                mount_path: inp.mount_path.clone(),
                producer_run_id: self.state.run_id.clone(),
                producer_task_id: prod.spec.id.clone(),
                producer_attempt_id: manifest.producer_attempt_id.clone(),
            });
        }
        Ok(out)
    }
}

fn compute_critical_paths(jobs: &[CiJobSpec]) -> HashMap<String, u64> {
    let by_id: HashMap<&str, &CiJobSpec> = jobs.iter().map(|j| (j.id.as_str(), j)).collect();
    let mut dependents: HashMap<&str, Vec<&str>> = HashMap::new();
    for j in jobs {
        for dep in &j.needs {
            dependents
                .entry(dep.as_str())
                .or_default()
                .push(j.id.as_str());
        }
        for inp in &j.inputs {
            dependents
                .entry(inp.from_task.as_str())
                .or_default()
                .push(j.id.as_str());
        }
    }

    fn dfs<'a>(
        id: &'a str,
        by_id: &HashMap<&'a str, &'a CiJobSpec>,
        dependents: &HashMap<&'a str, Vec<&'a str>>,
        memo: &mut HashMap<String, u64>,
    ) -> u64 {
        if let Some(&v) = memo.get(id) {
            return v;
        }
        let own = by_id
            .get(id)
            .and_then(|j| j.estimated_duration_ms)
            .unwrap_or(10_000);
        let child_max = dependents
            .get(id)
            .map(|kids| {
                kids.iter()
                    .map(|k| dfs(k, by_id, dependents, memo))
                    .max()
                    .unwrap_or(0)
            })
            .unwrap_or(0);
        let total = own.saturating_add(child_max);
        memo.insert(id.to_string(), total);
        total
    }

    let mut memo = HashMap::new();
    for j in jobs {
        dfs(&j.id, &by_id, &dependents, &mut memo);
    }
    memo
}

#[allow(clippy::too_many_arguments)]
fn is_node_eligible_for_dispatch(
    node: &NodeScheduleSnapshot,
    sandbox: SandboxTier,
    priority: PriorityClass,
    req: &ResourceRequirements,
    planned_jobs: u32,
    planned_bw: u32,
    planned_mem: u64,
    planned_cpus: u32,
    planned_exclusive: bool,
) -> bool {
    if !node.schedulable
        || matches!(
            node.readiness,
            NodeReadinessState::Offline
                | NodeReadinessState::Stale
                | NodeReadinessState::Draining
                | NodeReadinessState::Quarantined
                | NodeReadinessState::Joining
        )
    {
        return false;
    }
    if node.storm_state == StormState::Red && priority != PriorityClass::P0Interactive {
        return false;
    }
    if node.storm_state == StormState::Orange
        && matches!(
            priority,
            PriorityClass::P2SwarmBatch | PriorityClass::P3Background
        )
    {
        return false;
    }
    if !node.sandbox_tiers.contains(&sandbox) {
        return false;
    }
    let matched_profile = matched_profile_for_node(node, sandbox, req);
    if (req.guest_profile.is_some() || sandbox == SandboxTier::TierB) && matched_profile.is_none() {
        return false;
    }
    let effective_exclusive =
        req.exclusive_host || matched_profile.is_some_and(|p| p.exclusive_host);
    if node.exclusive_host_held || planned_exclusive {
        return false;
    }
    if effective_exclusive && (node.active_exec_jobs > 0 || planned_jobs > 0) {
        return false;
    }
    if node.mem_avail_mib.saturating_sub(planned_mem) < req.memory_mib {
        return false;
    }
    if node.host_cpus > 0 {
        let free_cpus = node
            .host_cpus
            .saturating_sub(node.reserved_vcpus.saturating_add(planned_cpus));
        if req.cpu_slots > free_cpus {
            return false;
        }
    }
    if req.scratch_mib > 0 && node.scratch_avail_mib > 0 {
        let free_scratch = node
            .scratch_avail_mib
            .saturating_sub(node.reserved_scratch_mib);
        if free_scratch < req.scratch_mib {
            return false;
        }
    }
    for svc in &req.required_services {
        let has_svc = node.services.iter().any(|s| s == svc)
            || node
                .guest_profiles
                .iter()
                .any(|p| p.supported_services.iter().any(|s| s == svc));
        if !has_svc {
            return false;
        }
    }
    priority == PriorityClass::P0Interactive
        || node
            .dram_bw_used
            .saturating_add(planned_bw)
            .saturating_add(req.dram_bw_cost)
            <= node.dram_bw_budget
}

fn matched_profile_for_node<'a>(
    node: &'a NodeScheduleSnapshot,
    sandbox: SandboxTier,
    req: &ResourceRequirements,
) -> Option<&'a tarski_proto::GuestProfileSpec> {
    if let Some(ref prof_name) = req.guest_profile {
        return node.guest_profiles.iter().find(|p| {
            p.name == *prof_name
                && p.sandbox_tier == sandbox
                && req.cpu_slots <= p.vcpus
                && req.memory_mib <= p.memory_mib
                && req.scratch_mib <= p.scratch_mib
                && req.required_os.is_none_or(|os| p.os == os)
                && req.required_arch.is_none_or(|arch| p.arch == arch)
                && req
                    .required_services
                    .iter()
                    .all(|svc| p.supported_services.iter().any(|s| s == svc))
        });
    }
    if sandbox == SandboxTier::TierB {
        return node.guest_profiles.iter().find(|p| {
            p.sandbox_tier == SandboxTier::TierB
                && req.cpu_slots <= p.vcpus
                && req.memory_mib <= p.memory_mib
                && req.scratch_mib <= p.scratch_mib
                && req.required_os.is_none_or(|os| p.os == os)
                && req.required_arch.is_none_or(|arch| p.arch == arch)
                && req
                    .required_services
                    .iter()
                    .all(|svc| p.supported_services.iter().any(|s| s == svc))
        });
    }
    None
}

fn estimate_input_transfer_ms(
    target_node: NodeId,
    inputs: &[InputBinding],
    tasks: &BTreeMap<String, TaskRecord>,
    artifacts: &ArtifactRegistry,
    paths: &[PathMeasurement],
) -> u64 {
    let mut total_ms = 0u64;
    for inp in inputs {
        let holders = artifacts.holders_of(inp.artifact_digest);
        if holders.contains(&target_node) {
            continue;
        }
        let bytes = tasks
            .get(&inp.producer_task_id)
            .and_then(|t| {
                t.accepted_outputs
                    .values()
                    .find(|m| m.artifact_digest == inp.artifact_digest)
            })
            .map(|m| m.total_bytes)
            .unwrap_or(0);
        if bytes == 0 {
            continue;
        }
        // Pick fastest measured path from any holder to target_node (conservative 25 MB/s fallback).
        let best_mb_s = holders
            .iter()
            .filter_map(|&h| {
                paths
                    .iter()
                    .find(|p| {
                        p.from_node == h && p.to_node == target_node && p.throughput_mb_s > 0.0
                    })
                    .map(|p| p.throughput_mb_s)
            })
            .fold(0.0f64, f64::max);
        let rate_mb_s = if best_mb_s > 0.0 { best_mb_s } else { 25.0 };
        let ms = ((bytes as f64) / (rate_mb_s * 1_000_000.0) * 1000.0).ceil() as u64;
        total_ms = total_ms.saturating_add(ms.max(1));
    }
    total_ms
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_cas::CasStore;
    use tarski_proto::{ArtifactAcl, LinkKind, NamedOutputSpec};

    use crate::DeclaredInputRef;

    fn snap(byte: u8, name: &str, mem_mib: u64) -> NodeScheduleSnapshot {
        NodeScheduleSnapshot {
            node_id: NodeId::from_bytes([byte; 32]),
            node_name: name.into(),
            storm_state: StormState::Green,
            readiness: NodeReadinessState::Ready,
            boot_id: format!("boot-{byte}"),
            report_seq: 1,
            telemetry_age_ms: Some(100),
            host_cpus: 12,
            reserved_vcpus: 0,
            dram_bw_used: 0,
            dram_bw_budget: 100,
            mem_avail_mib: mem_mib,
            reserved_mem_mib: 0,
            scratch_avail_mib: 40_000,
            reserved_scratch_mib: 0,
            vram_budget_mib: 12_000,
            active_exec_jobs: 0,
            active_infer_pools: 0,
            reserved_guest_slots: 0,
            exclusive_host_held: false,
            schedulable: true,
            frozen_batch_cgroups: 0,
            guest_profiles: Vec::new(),
            sandbox_tiers: vec![SandboxTier::TierA, SandboxTier::TierB],
            services: Vec::new(),
            exclusion_reason: None,
        }
    }

    fn base_job(id: &str, est_ms: u64) -> CiJobSpec {
        CiJobSpec {
            id: id.into(),
            cmd: vec!["/bin/true".into()],
            needs: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            node: None,
            mem_mib: 512,
            timeout_secs: 60,
            priority: None,
            sandbox: None,
            dram_cost: 30,
            guest_profile: None,
            resources: None,
            env: Vec::new(),
            egress_allow: Vec::new(),
            retry_policy: RetryPolicy::InfrastructureOnly { max_retries: 2 },
            estimated_duration_ms: Some(est_ms),
        }
    }

    #[test]
    fn task_c_starts_immediately_after_a_while_slow_b_continues_plus_worker_loss_and_stale_commit()
    {
        let dir = tempfile::tempdir().unwrap();
        let cas = CasStore::open(dir.path()).unwrap();
        let ws_a = dir.path().join("ws_a");
        std::fs::create_dir_all(&ws_a).unwrap();
        std::fs::write(ws_a.join("bundle.bin"), b"compiled-test-suite").unwrap();

        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let nodes = vec![snap(1, "mini-1", 12_000), snap(2, "mini-2", 12_000)];
        let tid = TenantId::new();
        let artifacts = ArtifactRegistry::new();

        // A produces `bundle`; C depends ONLY on A's output; B is an unrelated slow task!
        let mut job_a = base_job("A-build", 5_000);
        job_a.outputs.push(NamedOutputSpec {
            name: "bundle".into(),
            path: "bundle.bin".into(),
            required: true,
        });
        let job_b = base_job("B-slow-docs", 240_000);
        let mut job_c = base_job("C-tests", 15_000);
        job_c.needs.push("A-build".into());
        job_c.inputs.push(DeclaredInputRef {
            name: "tests".into(),
            from_task: "A-build".into(),
            artifact_name: "bundle".into(),
            mount_path: "inputs/tests".into(),
        });

        let pipeline = CiPipelineSpec {
            name: "continuous-dag".into(),
            tenant: "ci".into(),
            priority: PriorityClass::P2SwarmBatch,
            sandbox: SandboxTier::TierA,
            isolate_forks: true,
            jobs: vec![job_a, job_b, job_c],
        };

        let mut engine =
            ContinuousRunEngine::new("run-1".into(), pipeline, tid, n1, 1_000).unwrap();
        let d1 = engine.plan_ready_dispatches(&nodes, &[], &artifacts, 500);
        assert_eq!(d1.len(), 2); // Both A and B are ready immediately!
        for d in &d1 {
            engine
                .mark_reserved(d, format!("res-{}", d.task_id), 10_000, 1_000)
                .unwrap();
            engine
                .mark_attempt_phase(&d.attempt, TaskLifecycleState::Executing)
                .unwrap();
        }

        // A finishes and publishes its required artifact while B is STILL EXECUTING!
        let att_a = d1.iter().find(|d| d.task_id == "A-build").unwrap();
        let acl = ArtifactAcl {
            tenant_id: tid,
            run_id: "run-1".into(),
            authorized_consumers: vec!["*".into()],
        };
        let outs_a = artifacts
            .capture_and_publish_outputs(
                &ws_a,
                &[NamedOutputSpec {
                    name: "bundle".into(),
                    path: "bundle.bin".into(),
                    required: true,
                }],
                &acl,
                "A-build",
                &att_a.attempt.attempt_id,
                att_a.node_id,
                &cas,
            )
            .unwrap();

        let commit_a = engine.commit_attempt(&att_a.attempt, 0, outs_a, None, 6_000);
        assert_eq!(
            commit_a,
            CommitOutcome::Committed {
                newly_ready: vec!["C-tests".into()]
            }
        );
        // Verify B is STILL executing while C is already Ready!
        assert_eq!(
            engine.state().tasks["B-slow-docs"].state,
            TaskLifecycleState::Executing
        );
        assert_eq!(
            engine.state().tasks["C-tests"].state,
            TaskLifecycleState::Ready
        );

        // Dispatch C immediately (bound to A's accepted artifact digest!).
        let d2 = engine.plan_ready_dispatches(&nodes, &[], &artifacts, 500);
        assert_eq!(d2.len(), 1);
        let disp_c1 = &d2[0];
        assert_eq!(disp_c1.task_id, "C-tests");
        assert_eq!(disp_c1.inputs.len(), 1);
        engine
            .mark_reserved(disp_c1, "res-c1".into(), 12_000, 6_100)
            .unwrap();
        engine
            .mark_attempt_phase(&disp_c1.attempt, TaskLifecycleState::Executing)
            .unwrap();

        // Simulate worker loss for C (lease expires at 12_000; B's lease was refreshed/not expired yet -> set now=12_500).
        // First commit B cleanly at 9_000 so only C expires at 12_500.
        let att_b = d1.iter().find(|d| d.task_id == "B-slow-docs").unwrap();
        assert!(matches!(
            engine.commit_attempt(&att_b.attempt, 0, Vec::new(), None, 9_000),
            CommitOutcome::Committed { .. }
        ));

        let requeued = engine.reconcile_expired_leases(12_500);
        assert_eq!(requeued, vec!["C-tests".to_string()]);
        assert_eq!(engine.state().tasks["C-tests"].current_generation, 2);

        // Reassign C on a surviving node (generation 3 on next dispatch!).
        let d3 = engine.plan_ready_dispatches(&[snap(2, "mini-2", 12_000)], &[], &artifacts, 500);
        let disp_c2 = &d3[0];
        assert_eq!(disp_c2.node_id, n2);
        engine
            .mark_reserved(disp_c2, "res-c2".into(), 30_000, 12_600)
            .unwrap();

        // Late/stale completion from lost worker's old attempt (disp_c1) MUST be rejected!
        let stale = engine.commit_attempt(&disp_c1.attempt, 0, Vec::new(), None, 13_000);
        assert!(matches!(
            stale,
            CommitOutcome::RejectedStaleGeneration { .. }
        ));

        // Fresh attempt commits cleanly; run finishes with one accepted verdict!
        let ok_c = engine.commit_attempt(&disp_c2.attempt, 0, Vec::new(), None, 15_000);
        assert!(matches!(ok_c, CommitOutcome::Committed { .. }));
        assert!(engine.is_finished());
        assert!(engine.passed());
    }

    #[test]
    fn checkpoint_restart_recovery_preserves_committed_tasks_and_local_fallback_rejects_slow_link()
    {
        let dir = tempfile::tempdir().unwrap();
        let cas = CasStore::open(dir.path()).unwrap();
        let ws = dir.path().join("ws_big");
        std::fs::create_dir_all(&ws).unwrap();
        // Write a 2 MiB artifact on coordinator n1.
        std::fs::write(ws.join("big.bin"), vec![42u8; 2 * 1024 * 1024]).unwrap();

        let n1 = NodeId::from_bytes([1; 32]);
        let n2 = NodeId::from_bytes([2; 32]);
        let tid = TenantId::new();
        let artifacts = ArtifactRegistry::new();

        let mut prod = base_job("prod", 1_000);
        prod.outputs.push(NamedOutputSpec {
            name: "big".into(),
            path: "big.bin".into(),
            required: true,
        });
        let mut cons = base_job("cons", 2_000);
        cons.inputs.push(DeclaredInputRef {
            name: "big".into(),
            from_task: "prod".into(),
            artifact_name: "big".into(),
            mount_path: "in".into(),
        });

        let pipe = CiPipelineSpec {
            name: "recovery-test".into(),
            tenant: "ci".into(),
            priority: PriorityClass::P2SwarmBatch,
            sandbox: SandboxTier::TierA,
            isolate_forks: true,
            jobs: vec![prod, cons],
        };

        let mut engine = ContinuousRunEngine::new("run-rec".into(), pipe, tid, n1, 100).unwrap();
        let d = engine.plan_ready_dispatches(&[snap(1, "mini-1", 12_000)], &[], &artifacts, 100);
        engine
            .mark_reserved(&d[0], "res-p".into(), 10_000, 100)
            .unwrap();

        let acl = ArtifactAcl {
            tenant_id: tid,
            run_id: "run-rec".into(),
            authorized_consumers: vec!["*".into()],
        };
        let outs = artifacts
            .capture_and_publish_outputs(
                &ws,
                &[NamedOutputSpec {
                    name: "big".into(),
                    path: "big.bin".into(),
                    required: true,
                }],
                &acl,
                "prod",
                &d[0].attempt.attempt_id,
                n1,
                &cas,
            )
            .unwrap();
        assert!(matches!(
            engine.commit_attempt(&d[0].attempt, 0, outs, None, 500),
            CommitOutcome::Committed { .. }
        ));

        // Simulate slow Wi-Fi link (1 MB/s) to n2 -> transfer takes ~2,097 ms + 500 ms setup.
        // Local fallback on n1 (0 ms transfer, 0 ms setup) MUST win!
        let slow_path = vec![PathMeasurement {
            from_node: n1,
            to_node: n2,
            link_kind: LinkKind::Lan,
            throughput_mb_s: 1.0,
            rtt_ms: 5.0,
            sample_bytes: 1_000_000,
            failures: 0,
            measured_at_ms: 500,
        }];
        let dc = engine.plan_ready_dispatches(
            &[snap(1, "mini-1", 12_000), snap(2, "mini-2", 12_000)],
            &slow_path,
            &artifacts,
            500,
        );
        assert_eq!(
            dc[0].node_id, n1,
            "local fallback must win over slow remote transfer"
        );
        assert!(dc[0].rejected_alternative.is_some());

        // Start consumer, save checkpoint, then simulate coordinator crash & restart!
        engine
            .mark_reserved(&dc[0], "res-c".into(), 20_000, 600)
            .unwrap();
        let ckpt = dir.path().join("run-ckpt.json");
        engine.save_checkpoint(&ckpt).unwrap();

        let (recovered, requeued) =
            ContinuousRunEngine::recover_from_checkpoint(&ckpt, 900).unwrap();
        assert_eq!(
            recovered.state().tasks["prod"].state,
            TaskLifecycleState::Committed
        );
        assert_eq!(requeued, vec!["cons".to_string()]);
        assert_eq!(
            recovered.state().tasks["cons"].state,
            TaskLifecycleState::Ready
        );
    }
}
