# Tarski ↔ External Guest Supervisor Execution Contract (`v1`)

This document defines the versioned boundary (`EXEC_CONTRACT_VERSION = 1`) between Tarski's cluster runtime (`tarski-proto`, `tarski-sched`, `tarski-exec`, `tarski-ws`, `tarski-ci`, `tarskid`) and an external guest supervisor backend (such as a private microVM runner implementing `GuestSupervisorBackend`).

---

## 1. Ownership Boundary

| Concern | Owner | Notes |
| --- | --- | --- |
| Cluster membership, mTLS PKI, single-use join tokens, revocation | **Tarski** | OpenRaft `0.10` + SQLite WAL (`tarski-auth`, `tarski-meta`, `tarski-net`) |
| Live capacity inventory, monotonic heartbeat freshness, boot identity | **Tarski** | `NodeTelemetry`, `StormScheduler::record_telemetry`, `cluster_snapshot_at` |
| Continuous DAG scheduling, leases, generation fencing, single-winner commit | **Tarski** | `ContinuousRunEngine` (`tarski-ci`), `AttemptIdentity`, `CommitOutcome` |
| Worker-side atomic reservation, lease pinning, shared host lock (`SH`/`EX`) | **Tarski** | `HostReservationTable`, `HostLockGuard` (`tarski-exec::reservation`) |
| Immutable task input/output CAS manifests, ACLs, locality, pinning, GC | **Tarski** | `ArtifactRegistry` (`tarski-ws::artifact`), `tarski-cas/1` mTLS TCP |
| External CI admission, repository credentials, external policy, public actions | **External Supervisor / Runner** | Keeps tenant secrets and external job admission outside Tarski core |
| Workload-specific guest image, VM boot, test/build harness adapters | **External Supervisor / Runner** | Implements `GuestSupervisorBackend` (`tarski-exec::backend`) |
| Physical host cabling and network topology | **Operator** | Tarski measures actual peer transfer paths and accounts for staging cost |

---

## 2. Shared Host Lock Inode & `SH`/`EX` Exclusion Rules

The canonical Linux host lock path is `tarski_exec::DEFAULT_HOST_LOCK_PATH = "/run/tarski/host_exec.lock"` (overridable via `TARSKI_HOST_LOCK_PATH` or `DaemonOptions.host_lock_path`).

### 2.1 Root-Provisioned Inode Preserved Across Service Restarts

- Provisioned on boot by `os/systemd/tarski-host-lock.conf` (`systemd-tmpfiles.d`) and idempotently ensured by `ExecStartPre` in `os/systemd/tarskid.service`:
  - Parent `/run/tarski`: `0750 root:wheel` (non-root `wheel` users can traverse and open files inside, and **cannot** unlink or replace the lock inode).
  - Lock file `/run/tarski/host_exec.lock`: `0660 root:wheel`.
- `tarskid.service` deliberately omits `RuntimeDirectory=tarski` so stopping or restarting `tarskid` never unlinks `/run/tarski` or `/run/tarski/host_exec.lock` while a standalone guest holds `flock` on that inode.
- `HostLockGuard::try_acquire_mode` opens the existing inode without `O_CREAT` first (falling back to creating only on `ErrorKind::NotFound` for isolated tests) and never unlinks or replaces the file.

### 2.2 Locking Matrix (`flock` Non-Blocking)

| Caller | `flock` Mode | Interaction |
| --- | --- | --- |
| Every ordinary native / Tier A execution (including legacy unversioned requests) | `LOCK_SH \| LOCK_NB` (`HostLockMode::Shared`) | Multiple Tier A tasks coexist; blocks any standalone `LOCK_EX \| LOCK_NB` guest; blocked while any `LOCK_EX` guest runs |
| Daemon-reserved exclusive / Tier B guest execution | `LOCK_EX \| LOCK_NB` (`HostLockMode::Exclusive`), held by `tarskid` | Blocks all other Tier A, Tier B, and standalone exclusive guests; **daemon-dispatched `GuestSupervisorBackend` MUST NOT reacquire `LOCK_EX` on the same inode** (doing so would self-block against the daemon's guard) |
| Independently launched standalone external guest supervisor | `LOCK_EX \| LOCK_NB` (`HostLockGuard::try_acquire`) | Blocks all daemon Tier A and Tier B reservations while held; fails immediately (`EWOULDBLOCK`) if any daemon Tier A (`SH`) or Tier B (`EX`) job is active |

### 2.3 Post-Staging Claim, Pinning Through Teardown & Token-Fenced Release

1. `HostReservationTable::try_reserve` atomically validates `EXEC_CONTRACT_VERSION = 1`, `node_id`, drain status, profile negotiation, capacity, and acquires the OS `HostLockGuard` (`Shared` or `Exclusive`).
2. After workspace/input staging completes and **immediately before** calling the backend, the daemon calls `HostReservationTable::begin_execution(reservation_id, tenant_id, node_id, boot_id, attempt, resources, now_ms)`:
   - Re-verifies active, unexpired lease and exact binding across `tenant_id`, `node_id`, `boot_id`, `attempt`, and `resources`.
   - Sets `executing = true` and issues a unique monotonic `execution_token`.
   - Rejects any second concurrent execution claiming the same `reservation_id`.
3. `HostReservationTable::reap_expired` **only** reaps unstarted reservations (`!executing && expires_at_ms <= now_ms`); an executing reservation's `HostLockGuard` remains pinned until confirmed teardown.
4. On timeout or backend error, the daemon calls `backend.cancel(reservation_id, attempt).await` and awaits confirmed teardown **before** releasing the lock.
5. `HostReservationTable::release_execution(reservation_id, execution_token)` releases the reservation and OS lock only when the caller presents the matching `execution_token`; if staging failed before `begin_execution`, `release_if_unstarted(reservation_id)` releases only if `!executing` so a duplicate caller with the same receipt can never release an active execution's lock.

---

## 3. Narrow Backend Interface (`tarski_exec::backend`)

The following signatures match `tarskid/crates/tarski-exec/src/backend.rs` exactly:

```rust
pub type BackendFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

pub trait GuestSupervisorBackend: Send + Sync {
    fn backend_name(&self) -> &'static str;
    fn advertised_profiles(&self) -> Vec<GuestProfileSpec>;
    fn probe(&self) -> BackendFuture<'_, Result<(), String>>;
    fn execute<'a>(
        &'a self,
        receipt: &'a ReservationReceipt,
        req: &'a ExecRequest,
        workdir: &'a Path,
    ) -> BackendFuture<'a, Result<ExecResult, ExecError>>;
    fn cancel<'a>(
        &'a self,
        reservation_id: &'a str,
        attempt: &'a AttemptIdentity,
    ) -> BackendFuture<'a, Result<(), ExecError>>;
}
```

### Opt-In Daemon Registration & Dispatch Seam (`tarskid::daemon`)

Private external adapters register in-process without modifying Tarski core:

- **Startup injection:** `DaemonHandle::start_with_options(data_dir, DaemonOptions { listen_override, host_lock_path, guest_backends })`
- **Runtime registration:** `DaemonHandle::register_guest_backend(&self, backend: Arc<dyn GuestSupervisorBackend>) -> Result<Vec<GuestProfileSpec>, DaemonError>`
- **Active receipt lookup:** `DaemonHandle::active_reservation(&self, reservation_id: &str) -> Option<ActiveReservationSnapshot>` (bound to `tenant_id`, `node_id`, `boot_id`, `expires_at_ms`, `attempt`, `resources`, `sandbox`, `lock_mode`, `executing`)
- **Explicit cancellation:** `DaemonHandle::cancel_reservation(&self, reservation_id: &str, attempt: &AttemptIdentity) -> Result<(), DaemonError>`

Behavior guaranteed by `tarskid`:

1. **Probe gating:** `probe().await` runs before advertising any backend's profiles, services, or `SandboxTier::TierB` capability into `HostReservationTable`, initial `NodeTelemetry`, and periodic gossip (`tarski --json sched`). Failed probes are logged and never advertised.
2. **Exact dispatch, zero Tier A fallback:** When `req.sandbox == SandboxTier::TierB` or `receipt.granted_profile.is_some()`, `execute_locally` dispatches strictly to the probed `GuestSupervisorBackend` advertising `granted_profile.name` (or native `cloud-hypervisor-default` when available). If no Tier B backend matches, execution fails explicitly — never falling back to Tier A.
3. **Negotiated profiles (`GuestProfileSpec`):**
   - `GuestProfileSpec::runski_large_default`: `"runski-large-10c-10g"`, `SandboxTier::TierB`, `10 vCPU`, `10_240 MiB` RAM, `20_480 MiB` scratch, `exclusive_host: true`, `max_concurrent_guests: 1`, `supported_services: ["postgres"]`.
   - `GuestProfileSpec::cloud_hypervisor_default`: negotiates `vcpus` (`1..=min(host_cpus, 10)`) and `memory_mib` (`256..=min(allocatable_mem_mib, 10_240)`) from `ExecRequest.resources`.

---

## 4. Exact Tier B Propagation Through Continuous DAGs (`tarski-ci`)

- `CiJobSpec` supports per-task `sandbox`, `guest_profile`, `resources: Option<ResourceRequirements>`, `inputs: Vec<DeclaredInputRef>`, `outputs: Vec<NamedOutputSpec>`, `env: Vec<(String, String)>`, and `egress_allow: Vec<String>`.
- `ContinuousRunEngine::plan_ready_dispatches` checks strict `sandbox_tiers.contains(&sandbox)`, profile bounds (`vcpus`, `memory_mib`, `scratch_mib`, `required_os`, `required_arch`, `required_services`), and profile-implied `exclusive_host`, carrying `resources`, `inputs`, `outputs`, `env`, and `egress_allow` intact on `ScheduledDispatch` into `ExecRequest`.
- Each task attempt carries `AttemptIdentity { run_id, task_id, attempt_id, owner_generation }`; single-winner commit enforces `owner_generation == task.current_generation` and required output presence (`FailureClass::InvalidOutput` on missing/escaped required outputs).

---

## 5. Immutable Task Inputs & Required Outputs

1. **Declared outputs (`NamedOutputSpec`):** Captured atomically via `ArtifactRegistry::capture_and_publish_outputs` after exit `0`, preserving POSIX modes (`mode & 0o777`), symlinks (`WorkspaceEntryKind::Symlink`), and empty directories (`WorkspaceEntryKind::Directory`). Missing required outputs or path escapes fail commit with `FailureClass::InvalidOutput`.
2. **Declared inputs (`InputBinding`):** Consumers bind explicitly to `(producer_task_id, producer_attempt_id, artifact_digest, mount_path)`. Peer fetches (`PeerRpcRequest::ArtifactGetManifest`) enforce `ArtifactAcl` `(tenant_id, run_id, consumer_task_id)`; missing chunks pull over mTLS `tarski-cas/1` and verify BLAKE3 before materialization.
