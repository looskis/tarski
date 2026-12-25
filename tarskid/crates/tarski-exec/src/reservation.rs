use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use tarski_proto::{
    AttemptIdentity, EXEC_CONTRACT_VERSION, GuestProfileSpec, NodeId, NodeReadinessState,
    NodeReservationSummary, ReservationOffer, ReservationReceipt, ReservationRejection,
    ResourceRequirements, SandboxTier, TenantId, now_unix_ms,
};

static RES_SEQ: AtomicU64 = AtomicU64::new(0);
static EXEC_TOKEN_SEQ: AtomicU64 = AtomicU64::new(0);

/// Canonical root-provisioned shared host exclusion lock inode on Linux nodes.
/// Parent `/run/tarski` is `0750 root:wheel` (non-writable by non-root so the inode cannot be
/// replaced) and the lock file itself is `0660 root:wheel`, recreated on every boot.
pub const DEFAULT_HOST_LOCK_PATH: &str = "/run/tarski/host_exec.lock";

/// Lock mode acquired on the shared host lock inode.
/// - `Shared` (`LOCK_SH | LOCK_NB`): held by every ordinary non-exclusive native/Tier A execution
///   so multiple Tier A tasks coexist while preventing overlap with standalone exclusive guests.
/// - `Exclusive` (`LOCK_EX | LOCK_NB`): held by exclusive/Tier B reservations and standalone
///   external guest supervisors (e.g. Runski) so exclusive VMs never overlap native or guest work.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum HostLockMode {
    Shared,
    Exclusive,
}

/// OS-level non-blocking advisory lock (`flock`) shared across native Tarski workers and external
/// host supervisors (e.g. standalone Runski) so the same physical host is never double-allocated.
///
/// The lock file is never unlinked or replaced; it opens the existing root-provisioned inode first
/// (so non-root `wheel` processes inside a `0750 root:wheel` parent directory do not require
/// directory write permission), falling back to creating the file only when absent (e.g. in tests).
#[derive(Debug)]
pub struct HostLockGuard {
    path: PathBuf,
    mode: HostLockMode,
    _file: File,
}

impl HostLockGuard {
    /// Atomically acquire the exclusive host lock (`LOCK_EX | LOCK_NB`) without blocking.
    pub fn try_acquire(path: &Path) -> Result<Self, String> {
        Self::try_acquire_mode(path, HostLockMode::Exclusive)
    }

    /// Atomically acquire the shared host lock (`LOCK_SH | LOCK_NB`) without blocking.
    pub fn try_acquire_shared(path: &Path) -> Result<Self, String> {
        Self::try_acquire_mode(path, HostLockMode::Shared)
    }

    /// Atomically acquire the shared or exclusive host lock on `path` without blocking.
    pub fn try_acquire_mode(path: &Path, mode: HostLockMode) -> Result<Self, String> {
        // Open existing root-provisioned inode without O_CREAT first so non-root `wheel`
        // processes can lock a 0660 file inside a 0750 root:wheel parent directory.
        let file = match OpenOptions::new().read(true).write(true).open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == ErrorKind::NotFound => {
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|err| format!("failed to create lock parent dir: {err}"))?;
                }
                OpenOptions::new()
                    .create(true)
                    .read(true)
                    .write(true)
                    .truncate(false)
                    .open(path)
                    .map_err(|err| format!("failed to open host lock {}: {err}", path.display()))?
            }
            Err(e) => {
                return Err(format!("failed to open host lock {}: {e}", path.display()));
            }
        };

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            let op = match mode {
                HostLockMode::Shared => libc::LOCK_SH | libc::LOCK_NB,
                HostLockMode::Exclusive => libc::LOCK_EX | libc::LOCK_NB,
            };
            let rc = unsafe { libc::flock(file.as_raw_fd(), op) };
            if rc != 0 {
                let err = std::io::Error::last_os_error();
                return Err(format!(
                    "shared host lock {} ({mode:?}) is held by another process ({err})",
                    path.display()
                ));
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            mode,
            _file: file,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn mode(&self) -> HostLockMode {
        self.mode
    }
}

/// Static + operator-configured host capacity and negotiated guest profiles for a worker node.
#[derive(Debug, Clone)]
pub struct HostCapacityConfig {
    pub node_id: NodeId,
    pub boot_id: String,
    pub host_cpus: u32,
    pub allocatable_mem_mib: u64,
    pub allocatable_scratch_mib: u64,
    pub profiles: Vec<GuestProfileSpec>,
    pub lock_file_path: PathBuf,
    pub draining: bool,
}

/// Public snapshot of an active reservation bound to tenant, node, boot, expiry, attempt, and resources.
#[derive(Debug, Clone, Eq, PartialEq)]
pub struct ActiveReservationSnapshot {
    pub receipt: ReservationReceipt,
    pub tenant_id: TenantId,
    pub sandbox: SandboxTier,
    pub resources: ResourceRequirements,
    pub exclusive_host: bool,
    pub lock_mode: HostLockMode,
    pub executing: bool,
}

#[derive(Debug)]
struct ActiveReservation {
    receipt: ReservationReceipt,
    tenant_id: TenantId,
    sandbox: SandboxTier,
    resources: ResourceRequirements,
    exclusive_host: bool,
    executing: bool,
    execution_token: Option<u64>,
    host_lock: HostLockGuard,
}

impl ActiveReservation {
    fn snapshot(&self) -> ActiveReservationSnapshot {
        ActiveReservationSnapshot {
            receipt: self.receipt.clone(),
            tenant_id: self.tenant_id,
            sandbox: self.sandbox,
            resources: self.resources.clone(),
            exclusive_host: self.exclusive_host,
            lock_mode: self.host_lock.mode(),
            executing: self.executing,
        }
    }
}

/// Worker-side atomic reservation allocator with lease expiry, profile negotiation, generation
/// tracking, and shared OS-level host exclusion (`LOCK_SH` for native work, `LOCK_EX` for exclusive).
pub struct HostReservationTable {
    cfg: Mutex<HostCapacityConfig>,
    active: Mutex<HashMap<String, ActiveReservation>>,
}

impl HostReservationTable {
    pub fn new(cfg: HostCapacityConfig) -> Self {
        Self {
            cfg: Mutex::new(cfg),
            active: Mutex::new(HashMap::new()),
        }
    }

    pub fn set_draining(&self, draining: bool) {
        self.cfg.lock().expect("cfg lock").draining = draining;
    }

    pub fn lock_file_path(&self) -> PathBuf {
        self.cfg.lock().expect("cfg lock").lock_file_path.clone()
    }

    pub fn advertised_profiles(&self) -> Vec<GuestProfileSpec> {
        self.cfg.lock().expect("cfg lock").profiles.clone()
    }

    /// Update the set of negotiated guest profiles advertised by probed backends on this host.
    pub fn update_profiles(&self, profiles: Vec<GuestProfileSpec>) {
        self.cfg.lock().expect("cfg lock").profiles = profiles;
    }

    /// Reap all unstarted reservations whose hard lease deadline has passed.
    ///
    /// Reservations that have entered active execution (`executing == true`) keep their OS
    /// `HostLockGuard` pinned until confirmed teardown calls `release_execution` (or forced
    /// cancellation teardown calls `release`), so a running guest's lock is never dropped early.
    pub fn reap_expired(&self, now_ms: u64) -> usize {
        let mut active = self.active.lock().expect("active lock");
        let before = active.len();
        active.retain(|_, entry| entry.executing || entry.receipt.expires_at_ms > now_ms);
        before.saturating_sub(active.len())
    }

    /// Atomically evaluate and reserve capacity for `offer` at `now_ms`.
    ///
    /// Acquires `HostLockMode::Exclusive` (`LOCK_EX | LOCK_NB`) for exclusive/Tier B reservations
    /// and `HostLockMode::Shared` (`LOCK_SH | LOCK_NB`) for all non-exclusive native executions.
    pub fn try_reserve(
        &self,
        offer: &ReservationOffer,
        now_ms: u64,
    ) -> Result<ReservationReceipt, ReservationRejection> {
        self.reap_expired(now_ms);
        let cfg = self.cfg.lock().expect("cfg lock").clone();

        if offer.contract_version != EXEC_CONTRACT_VERSION {
            return Err(ReservationRejection {
                reason: format!(
                    "unsupported execution contract version {} (worker supports {})",
                    offer.contract_version, EXEC_CONTRACT_VERSION
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if offer.node_id != cfg.node_id {
            return Err(ReservationRejection {
                reason: format!(
                    "offer target {} does not match local node {}",
                    offer.node_id.short(),
                    cfg.node_id.short()
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if cfg.draining {
            return Err(ReservationRejection {
                reason: "worker is draining and refusing new reservations".into(),
                retryable: true,
                readiness: NodeReadinessState::Draining,
            });
        }

        let granted_profile = negotiate_profile(&cfg, offer)?;
        let wants_exclusive = offer.resources.exclusive_host
            || granted_profile.as_ref().is_some_and(|p| p.exclusive_host);

        let mut active = self.active.lock().expect("active lock");

        // Idempotent retry of the exact same attempt identity & generation returns existing receipt
        // ONLY if not already executing; a duplicate attempt while execution is in progress is
        // rejected so a second execution can never overlap or release the first execution's lock.
        if let Some(existing) = active
            .values()
            .find(|r| r.receipt.attempt == offer.attempt && r.tenant_id == offer.tenant_id)
        {
            if existing.executing {
                return Err(ReservationRejection {
                    reason: format!(
                        "reservation '{}' for attempt '{}' is already executing",
                        existing.receipt.reservation_id, offer.attempt.attempt_id
                    ),
                    retryable: false,
                    readiness: NodeReadinessState::Busy,
                });
            }
            return Ok(existing.receipt.clone());
        }

        // Check in-table exclusive host exclusion before touching the OS lock.
        if active.values().any(|r| r.exclusive_host) {
            return Err(ReservationRejection {
                reason: "host is currently held by an exclusive guest reservation".into(),
                retryable: true,
                readiness: NodeReadinessState::Busy,
            });
        }
        if wants_exclusive && !active.is_empty() {
            return Err(ReservationRejection {
                reason: format!(
                    "exclusive host reservation declined while {} active reservation(s) exist",
                    active.len()
                ),
                retryable: true,
                readiness: NodeReadinessState::Busy,
            });
        }

        // Check profile concurrency limit if a profile was negotiated.
        if let Some(ref prof) = granted_profile {
            let same_prof_count = active
                .values()
                .filter(|r| {
                    r.receipt
                        .granted_profile
                        .as_ref()
                        .is_some_and(|p| p.name == prof.name)
                })
                .count() as u32;
            if same_prof_count >= prof.max_concurrent_guests {
                return Err(ReservationRejection {
                    reason: format!(
                        "guest profile '{}' concurrency limit reached ({}/{})",
                        prof.name, same_prof_count, prof.max_concurrent_guests
                    ),
                    retryable: true,
                    readiness: NodeReadinessState::Busy,
                });
            }
        }

        let used_cpus: u32 = active.values().map(|r| r.resources.cpu_slots).sum();
        let used_mem: u64 = active.values().map(|r| r.resources.memory_mib).sum();
        let used_scratch: u64 = active.values().map(|r| r.resources.scratch_mib).sum();

        if used_cpus.saturating_add(offer.resources.cpu_slots) > cfg.host_cpus {
            return Err(ReservationRejection {
                reason: format!(
                    "insufficient CPU slots (used={}, requested={}, host={})",
                    used_cpus, offer.resources.cpu_slots, cfg.host_cpus
                ),
                retryable: true,
                readiness: NodeReadinessState::Busy,
            });
        }
        if used_mem.saturating_add(offer.resources.memory_mib) > cfg.allocatable_mem_mib {
            return Err(ReservationRejection {
                reason: format!(
                    "insufficient memory (used={}MiB, requested={}MiB, allocatable={}MiB)",
                    used_mem, offer.resources.memory_mib, cfg.allocatable_mem_mib
                ),
                retryable: true,
                readiness: NodeReadinessState::Busy,
            });
        }
        if used_scratch.saturating_add(offer.resources.scratch_mib) > cfg.allocatable_scratch_mib {
            return Err(ReservationRejection {
                reason: format!(
                    "insufficient scratch (used={}MiB, requested={}MiB, allocatable={}MiB)",
                    used_scratch, offer.resources.scratch_mib, cfg.allocatable_scratch_mib
                ),
                retryable: true,
                readiness: NodeReadinessState::Busy,
            });
        }

        // Every reservation takes the OS-level shared host lock:
        // - Exclusive / Tier B takes LOCK_EX | LOCK_NB
        // - Ordinary native / Tier A takes LOCK_SH | LOCK_NB
        // This prevents standalone external supervisors (taking LOCK_EX | LOCK_NB) from overlapping
        // native Tier A jobs, while allowing multiple native Tier A jobs to share the host cleanly.
        let lock_mode = if wants_exclusive {
            HostLockMode::Exclusive
        } else {
            HostLockMode::Shared
        };
        let host_lock = match HostLockGuard::try_acquire_mode(&cfg.lock_file_path, lock_mode) {
            Ok(guard) => guard,
            Err(reason) => {
                return Err(ReservationRejection {
                    reason,
                    retryable: true,
                    readiness: NodeReadinessState::Busy,
                });
            }
        };

        let seq = RES_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        let reservation_id = format!("res_{}_{}_{}", cfg.node_id.short(), now_ms, seq);
        let ttl_ms = offer.lease_ttl_secs.clamp(5, 7200).saturating_mul(1000);
        let receipt = ReservationReceipt {
            reservation_id: reservation_id.clone(),
            node_id: cfg.node_id,
            boot_id: cfg.boot_id,
            attempt: offer.attempt.clone(),
            granted_profile,
            expires_at_ms: now_ms.saturating_add(ttl_ms),
        };

        active.insert(
            reservation_id,
            ActiveReservation {
                receipt: receipt.clone(),
                tenant_id: offer.tenant_id,
                sandbox: offer.sandbox,
                resources: offer.resources.clone(),
                exclusive_host: wants_exclusive,
                executing: false,
                execution_token: None,
                host_lock,
            },
        );
        Ok(receipt)
    }

    /// Atomically verify full binding after staging and claim exclusive execution ownership of
    /// `reservation_id` immediately before invoking the backend.
    ///
    /// Pins `executing = true` so `reap_expired` cannot drop the `HostLockGuard` while the guest
    /// is running or tearing down, and returns a unique `execution_token` required to release the
    /// lock via `release_execution` (preventing a duplicate execution from releasing another's lock).
    #[allow(clippy::too_many_arguments)]
    pub fn begin_execution(
        &self,
        reservation_id: &str,
        tenant_id: TenantId,
        node_id: NodeId,
        boot_id: &str,
        attempt: &AttemptIdentity,
        resources: &ResourceRequirements,
        now_ms: u64,
    ) -> Result<(ActiveReservationSnapshot, u64), String> {
        self.reap_expired(now_ms);
        let mut active = self.active.lock().expect("active lock");
        let Some(entry) = active.get_mut(reservation_id) else {
            return Err(format!(
                "reservation '{reservation_id}' is inactive or expired"
            ));
        };
        if entry.receipt.expires_at_ms <= now_ms {
            return Err(format!("reservation '{reservation_id}' has expired"));
        }
        if entry.executing {
            return Err(format!(
                "reservation '{reservation_id}' is already claimed by an active execution"
            ));
        }
        if entry.tenant_id != tenant_id {
            return Err(format!(
                "reservation '{reservation_id}' tenant mismatch (expected {}, got {})",
                entry.tenant_id, tenant_id
            ));
        }
        if entry.receipt.node_id != node_id {
            return Err(format!(
                "reservation '{reservation_id}' node mismatch (expected {}, got {})",
                entry.receipt.node_id.short(),
                node_id.short()
            ));
        }
        if entry.receipt.boot_id != boot_id {
            return Err(format!(
                "reservation '{reservation_id}' boot_id mismatch (expected '{}', got '{}')",
                entry.receipt.boot_id, boot_id
            ));
        }
        if entry.receipt.attempt != *attempt {
            return Err(format!(
                "reservation '{reservation_id}' attempt mismatch (expected {:?}, got {:?})",
                entry.receipt.attempt, attempt
            ));
        }
        if entry.resources != *resources {
            return Err(format!(
                "reservation '{reservation_id}' resource binding mismatch"
            ));
        }
        let token = EXEC_TOKEN_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
        entry.executing = true;
        entry.execution_token = Some(token);
        Ok((entry.snapshot(), token))
    }

    /// Release an executing reservation AFTER confirmed teardown, checking `execution_token` so a
    /// duplicate/stale caller with the same `reservation_id` can NEVER release the active owner's lock.
    pub fn release_execution(&self, reservation_id: &str, execution_token: u64) -> bool {
        let mut active = self.active.lock().expect("active lock");
        let matches_owner = active
            .get(reservation_id)
            .is_some_and(|e| e.execution_token == Some(execution_token));
        if matches_owner {
            active.remove(reservation_id).is_some()
        } else {
            false
        }
    }

    /// Release a reservation only if it has NOT entered active execution (e.g., staging failed
    /// before `begin_execution`). Never drops an executing reservation's lock.
    pub fn release_if_unstarted(&self, reservation_id: &str) -> bool {
        let mut active = self.active.lock().expect("active lock");
        let unstarted = active.get(reservation_id).is_some_and(|e| !e.executing);
        if unstarted {
            active.remove(reservation_id).is_some()
        } else {
            false
        }
    }

    /// Force-release a reservation after explicit operator/cancel teardown, freeing the OS lock.
    pub fn release(&self, reservation_id: &str) -> bool {
        self.active
            .lock()
            .expect("active lock")
            .remove(reservation_id)
            .is_some()
    }

    /// Return the full active reservation binding if unexpired (or actively executing) at `now_ms`.
    pub fn get_active(
        &self,
        reservation_id: &str,
        now_ms: u64,
    ) -> Option<ActiveReservationSnapshot> {
        self.reap_expired(now_ms);
        self.active
            .lock()
            .expect("active lock")
            .get(reservation_id)
            .filter(|r| r.executing || r.receipt.expires_at_ms > now_ms)
            .map(ActiveReservation::snapshot)
    }

    /// Validate that `reservation_id` is active, unexpired, and matches `attempt`.
    pub fn verify_active(
        &self,
        reservation_id: &str,
        attempt: &AttemptIdentity,
        now_ms: u64,
    ) -> bool {
        self.get_active(reservation_id, now_ms)
            .is_some_and(|r| r.receipt.attempt == *attempt)
    }

    /// Full strict binding verification across tenant, node, boot, expiry, attempt, and resources.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_active_binding(
        &self,
        reservation_id: &str,
        tenant_id: TenantId,
        node_id: NodeId,
        boot_id: &str,
        attempt: &AttemptIdentity,
        resources: &ResourceRequirements,
        now_ms: u64,
    ) -> Result<ActiveReservationSnapshot, String> {
        let Some(snap) = self.get_active(reservation_id, now_ms) else {
            return Err(format!(
                "reservation '{reservation_id}' is inactive or expired"
            ));
        };
        if snap.tenant_id != tenant_id {
            return Err(format!(
                "reservation '{reservation_id}' tenant mismatch (expected {}, got {})",
                snap.tenant_id, tenant_id
            ));
        }
        if snap.receipt.node_id != node_id {
            return Err(format!(
                "reservation '{reservation_id}' node mismatch (expected {}, got {})",
                snap.receipt.node_id.short(),
                node_id.short()
            ));
        }
        if snap.receipt.boot_id != boot_id {
            return Err(format!(
                "reservation '{reservation_id}' boot_id mismatch (expected '{}', got '{}')",
                snap.receipt.boot_id, boot_id
            ));
        }
        if snap.receipt.attempt != *attempt {
            return Err(format!(
                "reservation '{reservation_id}' attempt mismatch (expected {:?}, got {:?})",
                snap.receipt.attempt, attempt
            ));
        }
        if snap.resources != *resources {
            return Err(format!(
                "reservation '{reservation_id}' resource binding mismatch"
            ));
        }
        Ok(snap)
    }

    /// Export live reservation counters for `NodeTelemetry.reservations`.
    pub fn summary(&self) -> NodeReservationSummary {
        self.reap_expired(now_unix_ms());
        let active = self.active.lock().expect("active lock");
        let mut s = NodeReservationSummary::default();
        for entry in active.values() {
            s.active_exec_jobs = s.active_exec_jobs.saturating_add(1);
            s.dram_bw_used = s.dram_bw_used.saturating_add(entry.resources.dram_bw_cost);
            s.reserved_vcpus = s.reserved_vcpus.saturating_add(entry.resources.cpu_slots);
            s.reserved_mem_mib = s
                .reserved_mem_mib
                .saturating_add(entry.resources.memory_mib);
            s.reserved_scratch_mib = s
                .reserved_scratch_mib
                .saturating_add(entry.resources.scratch_mib);
            s.reserved_services = s
                .reserved_services
                .saturating_add(entry.resources.required_services.len() as u32);
            if entry.receipt.granted_profile.is_some() || entry.exclusive_host {
                s.reserved_guest_slots = s.reserved_guest_slots.saturating_add(1);
            }
            if entry.exclusive_host {
                s.exclusive_host_held = true;
            }
        }
        s
    }
}

fn negotiate_profile(
    cfg: &HostCapacityConfig,
    offer: &ReservationOffer,
) -> Result<Option<GuestProfileSpec>, ReservationRejection> {
    if let Some(ref requested_name) = offer.resources.guest_profile {
        let Some(prof) = cfg.profiles.iter().find(|p| p.name == *requested_name) else {
            return Err(ReservationRejection {
                reason: format!("requested guest profile '{requested_name}' is not supported"),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        };
        if prof.sandbox_tier != offer.sandbox {
            return Err(ReservationRejection {
                reason: format!(
                    "profile '{}' provides {:?}, not requested {:?}",
                    prof.name, prof.sandbox_tier, offer.sandbox
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if offer.resources.cpu_slots > prof.vcpus || offer.resources.memory_mib > prof.memory_mib {
            return Err(ReservationRejection {
                reason: format!(
                    "requested {} vCPU / {} MiB exceeds profile '{}' ({} vCPU / {} MiB)",
                    offer.resources.cpu_slots,
                    offer.resources.memory_mib,
                    prof.name,
                    prof.vcpus,
                    prof.memory_mib
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if offer.resources.scratch_mib > prof.scratch_mib {
            return Err(ReservationRejection {
                reason: format!(
                    "requested {} MiB scratch exceeds profile '{}' ({} MiB)",
                    offer.resources.scratch_mib, prof.name, prof.scratch_mib
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if let Some(os) = offer.resources.required_os
            && prof.os != os
        {
            return Err(ReservationRejection {
                reason: format!(
                    "profile '{}' guest OS {:?} does not match required {:?}",
                    prof.name, prof.os, os
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        if let Some(arch) = offer.resources.required_arch
            && prof.arch != arch
        {
            return Err(ReservationRejection {
                reason: format!(
                    "profile '{}' guest arch {:?} does not match required {:?}",
                    prof.name, prof.arch, arch
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        }
        for svc in &offer.resources.required_services {
            if !prof.supported_services.iter().any(|s| s == svc) {
                return Err(ReservationRejection {
                    reason: format!("profile '{}' does not provide service '{svc}'", prof.name),
                    retryable: false,
                    readiness: NodeReadinessState::Ready,
                });
            }
        }
        return Ok(Some(prof.clone()));
    }

    if offer.sandbox == SandboxTier::TierB {
        let Some(prof) = cfg.profiles.iter().find(|p| {
            p.sandbox_tier == SandboxTier::TierB
                && offer.resources.cpu_slots <= p.vcpus
                && offer.resources.memory_mib <= p.memory_mib
                && offer.resources.scratch_mib <= p.scratch_mib
                && offer.resources.required_os.is_none_or(|os| p.os == os)
                && offer
                    .resources
                    .required_arch
                    .is_none_or(|arch| p.arch == arch)
                && offer
                    .resources
                    .required_services
                    .iter()
                    .all(|svc| p.supported_services.iter().any(|s| s == svc))
        }) else {
            return Err(ReservationRejection {
                reason: format!(
                    "no Tier B guest profile fits {} vCPU / {} MiB RAM / {} MiB scratch",
                    offer.resources.cpu_slots,
                    offer.resources.memory_mib,
                    offer.resources.scratch_mib
                ),
                retryable: false,
                readiness: NodeReadinessState::Ready,
            });
        };
        return Ok(Some(prof.clone()));
    }

    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_proto::{ArchKind, OsKind, PriorityClass, TenantId};

    fn make_table(lock_path: PathBuf) -> (NodeId, HostReservationTable) {
        let nid = NodeId::from_bytes([9; 32]);
        let table = HostReservationTable::new(HostCapacityConfig {
            node_id: nid,
            boot_id: "boot-9".into(),
            host_cpus: 12,
            allocatable_mem_mib: 12_288,
            allocatable_scratch_mib: 32_768,
            profiles: vec![
                GuestProfileSpec::runski_large_default(OsKind::TarskiLinux, ArchKind::Aarch64),
                GuestProfileSpec::cloud_hypervisor_default(
                    10,
                    10_240,
                    20_480,
                    OsKind::TarskiLinux,
                    ArchKind::Aarch64,
                ),
            ],
            lock_file_path: lock_path,
            draining: false,
        });
        (nid, table)
    }

    fn runski_offer(nid: NodeId, attempt_id: &str) -> ReservationOffer {
        ReservationOffer {
            contract_version: EXEC_CONTRACT_VERSION,
            attempt: AttemptIdentity {
                run_id: "run-1".into(),
                task_id: "test-group-01".into(),
                attempt_id: attempt_id.into(),
                owner_generation: 1,
            },
            tenant_id: TenantId::new(),
            node_id: nid,
            sandbox: SandboxTier::TierB,
            priority: PriorityClass::P1ForegroundAgent,
            resources: ResourceRequirements {
                cpu_slots: 10,
                memory_mib: 10_240,
                scratch_mib: 8_192,
                dram_bw_cost: 30,
                guest_profile: Some("runski-large-10c-10g".into()),
                exclusive_host: true,
                required_services: vec!["postgres".into()],
                required_os: Some(OsKind::TarskiLinux),
                required_arch: Some(ArchKind::Aarch64),
            },
            lease_ttl_secs: 30,
            issued_at_ms: 1_000,
        }
    }

    fn native_tier_a_offer(nid: NodeId, attempt_id: &str) -> ReservationOffer {
        ReservationOffer {
            contract_version: EXEC_CONTRACT_VERSION,
            attempt: AttemptIdentity {
                run_id: "run-native".into(),
                task_id: format!("native-{attempt_id}"),
                attempt_id: attempt_id.into(),
                owner_generation: 1,
            },
            tenant_id: TenantId::new(),
            node_id: nid,
            sandbox: SandboxTier::TierA,
            priority: PriorityClass::P2SwarmBatch,
            resources: ResourceRequirements {
                cpu_slots: 1,
                memory_mib: 512,
                scratch_mib: 256,
                dram_bw_cost: 30,
                ..ResourceRequirements::default()
            },
            lease_ttl_secs: 30,
            issued_at_ms: 1_000,
        }
    }

    #[test]
    fn atomic_reservation_prevents_double_allocation_and_reclaims_on_expiry() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("host_exec.lock");
        let (nid, table) = make_table(lock_path.clone());

        let offer1 = runski_offer(nid, "att-1");
        let r1 = table.try_reserve(&offer1, 1_000).unwrap();
        assert_eq!(
            r1.granted_profile.as_ref().unwrap().name,
            "runski-large-10c-10g"
        );
        assert_eq!(r1.granted_profile.as_ref().unwrap().vcpus, 10);
        assert_eq!(r1.granted_profile.as_ref().unwrap().memory_mib, 10_240);

        // Full binding verification passes for exact tuple and rejects wrong tenant/boot/resources.
        let snap = table
            .verify_active_binding(
                &r1.reservation_id,
                offer1.tenant_id,
                nid,
                "boot-9",
                &offer1.attempt,
                &offer1.resources,
                2_000,
            )
            .unwrap();
        assert_eq!(snap.lock_mode, HostLockMode::Exclusive);
        assert!(
            table
                .verify_active_binding(
                    &r1.reservation_id,
                    TenantId::new(),
                    nid,
                    "boot-9",
                    &offer1.attempt,
                    &offer1.resources,
                    2_000,
                )
                .is_err()
        );
        assert!(
            table
                .verify_active_binding(
                    &r1.reservation_id,
                    offer1.tenant_id,
                    nid,
                    "wrong-boot",
                    &offer1.attempt,
                    &offer1.resources,
                    2_000,
                )
                .is_err()
        );

        // Competing reservation MUST be rejected while exclusive host is held.
        let err = table
            .try_reserve(&runski_offer(nid, "att-2"), 2_000)
            .unwrap_err();
        assert!(err.retryable);
        assert_eq!(err.readiness, NodeReadinessState::Busy);

        // External process trying to acquire EX or SH on the same OS flock MUST fail!
        assert!(HostLockGuard::try_acquire(&lock_path).is_err());
        assert!(HostLockGuard::try_acquire_shared(&lock_path).is_err());

        // After lease expiry (1_000 + 30_000 = 31_000), competing attempt succeeds and re-locks!
        let r2 = table
            .try_reserve(&runski_offer(nid, "att-2"), 32_000)
            .unwrap();
        assert_ne!(r1.reservation_id, r2.reservation_id);
        assert!(table.release(&r2.reservation_id));

        // While standalone external Runski holds LOCK_EX|NB, BOTH native Tier A and Tier B MUST block!
        let ext_lock = HostLockGuard::try_acquire(&lock_path).unwrap();
        let err_tier_a = table
            .try_reserve(&native_tier_a_offer(nid, "att-native-blocked"), 33_000)
            .unwrap_err();
        assert!(err_tier_a.reason.contains("shared host lock"));
        let err_tier_b = table
            .try_reserve(&runski_offer(nid, "att-3"), 33_000)
            .unwrap_err();
        assert!(err_tier_b.reason.contains("shared host lock"));
        drop(ext_lock);
    }

    #[test]
    fn shared_tier_a_locks_coexist_and_block_standalone_exclusive_guests() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("host_exec.lock");
        let (nid, table) = make_table(lock_path.clone());

        // Two concurrent native Tier A jobs both acquire LOCK_SH|NB and coexist cleanly.
        let a1 = table
            .try_reserve(&native_tier_a_offer(nid, "a1"), 1_000)
            .unwrap();
        let a2 = table
            .try_reserve(&native_tier_a_offer(nid, "a2"), 1_000)
            .unwrap();
        assert_eq!(
            table
                .get_active(&a1.reservation_id, 1_500)
                .unwrap()
                .lock_mode,
            HostLockMode::Shared
        );

        // Standalone Runski trying to take LOCK_EX|NB MUST be blocked while ANY Tier A job runs!
        assert!(
            HostLockGuard::try_acquire(&lock_path).is_err(),
            "standalone exclusive lock must fail while shared Tier A jobs are active"
        );
        // Release one Tier A job — second still holds LOCK_SH, so EX must STILL fail!
        assert!(table.release(&a1.reservation_id));
        assert!(HostLockGuard::try_acquire(&lock_path).is_err());

        // Release second Tier A job — now EX succeeds cleanly!
        assert!(table.release(&a2.reservation_id));
        let ext = HostLockGuard::try_acquire(&lock_path).unwrap();
        drop(ext);
    }

    #[test]
    fn executing_lock_survives_reap_expired_and_duplicate_execution_cannot_release_it() {
        let dir = tempfile::tempdir().unwrap();
        let lock_path = dir.path().join("host_exec.lock");
        let (nid, table) = make_table(lock_path.clone());

        let offer = runski_offer(nid, "att-exec-pin");
        let r1 = table.try_reserve(&offer, 1_000).unwrap();

        // Claim execution immediately before backend launch.
        let (snap, exec_token) = table
            .begin_execution(
                &r1.reservation_id,
                offer.tenant_id,
                nid,
                "boot-9",
                &offer.attempt,
                &offer.resources,
                2_000,
            )
            .unwrap();
        assert!(snap.executing);

        // Even past lease expiry (1_000 + 30_000 = 31_000), reap_expired MUST NOT drop the lock!
        assert_eq!(table.reap_expired(99_000), 0);
        assert!(
            HostLockGuard::try_acquire(&lock_path).is_err(),
            "OS host lock must remain pinned while guest is executing past lease expiry"
        );

        // A second execution with the same receipt/attempt MUST fail to claim AND MUST NOT release!
        assert!(
            table
                .begin_execution(
                    &r1.reservation_id,
                    offer.tenant_id,
                    nid,
                    "boot-9",
                    &offer.attempt,
                    &offer.resources,
                    2_500,
                )
                .is_err()
        );
        assert!(table.try_reserve(&offer, 2_500).is_err());
        assert!(!table.release_if_unstarted(&r1.reservation_id));
        assert!(!table.release_execution(&r1.reservation_id, exec_token + 999));
        // Lock MUST STILL be held by the first execution!
        assert!(HostLockGuard::try_acquire(&lock_path).is_err());

        // Only the rightful owner holding `exec_token` can release after confirmed teardown!
        assert!(table.release_execution(&r1.reservation_id, exec_token));
        let ext = HostLockGuard::try_acquire(&lock_path).unwrap();
        drop(ext);
    }

    #[test]
    fn rejects_wrong_contract_version_and_oversized_profile_request() {
        let dir = tempfile::tempdir().unwrap();
        let (nid, table) = make_table(dir.path().join("host_exec.lock"));

        let mut bad_ver = runski_offer(nid, "att-ver");
        bad_ver.contract_version = 99;
        let err = table.try_reserve(&bad_ver, 1_000).unwrap_err();
        assert!(!err.retryable);

        let mut oversized = runski_offer(nid, "att-big");
        oversized.resources.memory_mib = 15_360; // exceeds 10 GiB Runski profile cap
        let err = table.try_reserve(&oversized, 1_000).unwrap_err();
        assert!(!err.retryable);
        assert!(err.reason.contains("exceeds profile"));
    }
}
