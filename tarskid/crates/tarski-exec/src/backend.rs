use std::future::Future;
use std::path::Path;
use std::pin::Pin;

use tarski_proto::{
    AttemptIdentity, ExecRequest, ExecResult, GuestProfileSpec, ReservationReceipt,
};

use crate::ExecError;

/// Boxed `Send` future returned by `GuestSupervisorBackend` methods.
pub type BackendFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Narrow, versioned supervisor backend interface implemented by external disposable-VM runtimes
/// (such as a private 10-vCPU / 10-GiB guest supervisor) as well as native Tarski backends.
///
/// Design boundary:
/// - Tarski owns cluster inventory, atomic reservations, shared host locking, artifact capture,
///   and continuous DAG progression.
/// - The daemon acquires and holds the host lock (`HostLockGuard`) for `receipt` across the full
///   `execute` + `cancel` teardown lifecycle; daemon-dispatched backends MUST NOT reacquire the
///   shared host lock on their own (doing so would self-deadlock against the daemon's guard).
/// - External supervisors retain admission, credentials, external policy, VM launch mechanics,
///   and workload-specific adapters behind this narrow interface.
pub trait GuestSupervisorBackend: Send + Sync {
    /// Human-readable backend identifier (e.g. `"runski:kvm:large-10c-10g"`).
    fn backend_name(&self) -> &'static str;

    /// Guest profiles this backend can execute on the local host.
    fn advertised_profiles(&self) -> Vec<GuestProfileSpec>;

    /// Fast, side-effect-free capability probe run before advertising profiles or `TierB` readiness.
    fn probe(&self) -> BackendFuture<'_, Result<(), String>>;

    /// Execute an already-reserved attempt inside a disposable guest rooted at `workdir`.
    fn execute<'a>(
        &'a self,
        receipt: &'a ReservationReceipt,
        req: &'a ExecRequest,
        workdir: &'a Path,
    ) -> BackendFuture<'a, Result<ExecResult, ExecError>>;

    /// Immediate cancellation and confirmed guest teardown for an active reservation & attempt.
    /// The daemon awaits confirmed teardown before releasing the reservation and host lock.
    fn cancel<'a>(
        &'a self,
        reservation_id: &'a str,
        attempt: &'a AttemptIdentity,
    ) -> BackendFuture<'a, Result<(), ExecError>>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tarski_proto::{
        ArchKind, EXEC_CONTRACT_VERSION, NodeId, OsKind, PriorityClass, ReservationOffer,
        ResourceRequirements, SandboxTier, TenantId,
    };

    use crate::reservation::{HostCapacityConfig, HostReservationTable};

    struct MockGuestSupervisor {
        cancelled: AtomicBool,
    }

    impl GuestSupervisorBackend for MockGuestSupervisor {
        fn backend_name(&self) -> &'static str {
            "runski:kvm:large-10c-10g"
        }

        fn advertised_profiles(&self) -> Vec<GuestProfileSpec> {
            vec![GuestProfileSpec::runski_large_default(
                OsKind::TarskiLinux,
                ArchKind::Aarch64,
            )]
        }

        fn probe(&self) -> BackendFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }

        fn execute<'a>(
            &'a self,
            receipt: &'a ReservationReceipt,
            req: &'a ExecRequest,
            _workdir: &'a Path,
        ) -> BackendFuture<'a, Result<ExecResult, ExecError>> {
            Box::pin(async move {
                assert_eq!(req.contract_version, EXEC_CONTRACT_VERSION);
                assert_eq!(receipt.granted_profile.as_ref().unwrap().vcpus, 10);
                Ok(ExecResult {
                    executed_on: receipt.node_id,
                    sandbox_used: self.backend_name().into(),
                    exit_code: 0,
                    stdout: "guest_supervisor_ok\n".into(),
                    stderr: String::new(),
                    elapsed_ms: 12,
                    timed_out: false,
                    output_snap_id: None,
                    committed_outputs: Vec::new(),
                    failure_class: None,
                })
            })
        }

        fn cancel<'a>(
            &'a self,
            _reservation_id: &'a str,
            _attempt: &'a AttemptIdentity,
        ) -> BackendFuture<'a, Result<(), ExecError>> {
            Box::pin(async move {
                self.cancelled.store(true, Ordering::SeqCst);
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn runski_backend_conformance_probe_reserve_execute_and_cancel() {
        let dir = tempfile::tempdir().unwrap();
        let backend = MockGuestSupervisor {
            cancelled: AtomicBool::new(false),
        };
        backend.probe().await.unwrap();

        let nid = NodeId::from_bytes([4; 32]);
        let table = HostReservationTable::new(HostCapacityConfig {
            node_id: nid,
            boot_id: "boot-4".into(),
            host_cpus: 12,
            allocatable_mem_mib: 12_288,
            allocatable_scratch_mib: 32_768,
            profiles: backend.advertised_profiles(),
            lock_file_path: dir.path().join("host_exec.lock"),
            draining: false,
        });

        let attempt = AttemptIdentity {
            run_id: "run-42".into(),
            task_id: "guest-test-1".into(),
            attempt_id: "att-1".into(),
            owner_generation: 1,
        };
        let offer = ReservationOffer {
            contract_version: EXEC_CONTRACT_VERSION,
            attempt: attempt.clone(),
            tenant_id: TenantId::new(),
            node_id: nid,
            sandbox: SandboxTier::TierB,
            priority: PriorityClass::P1ForegroundAgent,
            resources: ResourceRequirements {
                cpu_slots: 10,
                memory_mib: 10_240,
                scratch_mib: 16_384,
                dram_bw_cost: 30,
                guest_profile: Some("runski-large-10c-10g".into()),
                exclusive_host: true,
                required_services: vec!["postgres".into()],
                required_os: Some(OsKind::TarskiLinux),
                required_arch: Some(ArchKind::Aarch64),
            },
            lease_ttl_secs: 60,
            issued_at_ms: 100,
        };
        let receipt = table.try_reserve(&offer, 100).unwrap();

        let req = ExecRequest {
            contract_version: EXEC_CONTRACT_VERSION,
            tenant_id: offer.tenant_id,
            job_id: None,
            attempt: Some(attempt.clone()),
            workspace_id: None,
            command: vec!["/bin/true".into()],
            sandbox: SandboxTier::TierB,
            priority: PriorityClass::P1ForegroundAgent,
            egress_allow: Vec::new(),
            timeout_secs: 30,
            memory_max_mib: 10_240,
            resources: Some(offer.resources),
            inputs: Vec::new(),
            outputs: Vec::new(),
            env: Vec::new(),
        };
        let res = backend.execute(&receipt, &req, dir.path()).await.unwrap();
        assert_eq!(res.exit_code, 0);
        assert_eq!(res.sandbox_used, "runski:kvm:large-10c-10g");

        backend
            .cancel(&receipt.reservation_id, &attempt)
            .await
            .unwrap();
        assert!(backend.cancelled.load(Ordering::SeqCst));
        assert!(table.release(&receipt.reservation_id));
    }
}
