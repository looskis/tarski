use std::collections::{BTreeSet, HashMap};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tarski_auth::ca::{
    DEFAULT_NODE_CERT_TTL_HOURS, create_node_csr, load_node_cert_bundle, save_node_cert_bundle,
};
use tarski_auth::token::hash_join_token;
use tarski_auth::{ClusterCa, NodeIdentity, generate_join_token, parse_join_token};
use tarski_cas::{CasBulkClient, CasBulkServer, CasError, CasStore};
use tarski_exec::{
    ActiveReservationSnapshot, DEFAULT_HOST_LOCK_PATH, ExecError, ExecRunner,
    GuestSupervisorBackend, HostCapacityConfig, HostReservationTable,
};
use tarski_infer::{ClusterInferRouter, InferenceManager, OpenAiGateway};
use tarski_meta::{MetaEngine, MetaError};
use tarski_net::{
    EnrollHandler, EnrollReply, MeshTransport, NetError, PeerHandler, build_linux_tune_commands,
    enroll_with_leader, plan_usb4_fabric,
};
use tarski_proto::{
    ArtifactAcl, AttemptIdentity, BlobManifest, CasBlobInfo, CasPullResult, ClusterId,
    ClusterStatus, Digest, EXEC_CONTRACT_VERSION, EnrollRequest, EnrollResponse,
    EnrollmentTokenRecord, ExecRequest, ExecResult, FailureClass, GuestProfileSpec, InferReply,
    InferRequest, InputBinding, JobEventKind, JobId, JobStatus, LocalRequest, LocalResponse,
    MetaCommand, MetaResponse, ModelRecord, NodeId, NodeProfile, NodeRole, NodeTelemetry, OsKind,
    PeerRpcRequest, PeerRpcResponse, RaftNodeInfo, RaftRole, ReservationOffer,
    ResourceRequirements, SandboxTier, SnapId, TenantId, TenantRecord, WorkspaceId,
    WorkspaceManifest, WorkspaceMergeResult, WorkspaceRecord, WorkspaceSnapRecord,
    WorkspaceSyncResult, WsApplySyncRequest, now_unix_ms, read_frame, write_frame,
};
use tarski_sched::{HeartbeatOutcome, StormScheduler};
use tarski_telemetry::{collect_local_telemetry, current_rss_kib, local_boot_id};
use tarski_ws::{
    ArtifactRegistry, WorkspaceEngine, WorkspaceError, diff_manifests, find_lca_snapshot,
};
use thiserror::Error;
use tokio::net::UnixListener;
use tokio::sync::{RwLock, watch};
use tracing::{info, warn};

use crate::config::NodeConfig;

#[derive(Debug, Error)]
pub enum DaemonError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("auth error: {0}")]
    Auth(#[from] tarski_auth::AuthError),
    #[error("meta error: {0}")]
    Meta(#[from] MetaError),
    #[error("net error: {0}")]
    Net(#[from] NetError),
    #[error("cas error: {0}")]
    Cas(#[from] CasError),
    #[error("workspace error: {0}")]
    Workspace(#[from] WorkspaceError),
    #[error("exec error: {0}")]
    Exec(#[from] ExecError),
    #[error("wire error: {0}")]
    Wire(#[from] tarski_proto::WireError),
    #[error("invalid address '{0}': {1}")]
    AddrParse(String, std::net::AddrParseError),
    #[error("already initialized at {0}")]
    AlreadyInitialized(PathBuf),
    #[error("operation failed: {0}")]
    Other(String),
}

fn extra_sans_for_addr(addr: &str) -> Vec<String> {
    if let Ok(sock) = addr.parse::<SocketAddr>() {
        let ip = sock.ip();
        if !ip.is_unspecified() {
            return vec![ip.to_string()];
        }
    }
    Vec::new()
}

/// Initialize a brand-new Tarski cluster on this node (generates Cluster CA + Node identity + mTLS cert).
pub fn init_cluster(
    data_dir: &Path,
    node_name: &str,
    listen_addr: &str,
    role: NodeRole,
) -> Result<NodeConfig, DaemonError> {
    if NodeConfig::path(data_dir).exists() {
        return Err(DaemonError::AlreadyInitialized(data_dir.to_path_buf()));
    }
    let id_dir = NodeConfig::identity_dir(data_dir);
    let identity = NodeIdentity::generate()?;
    identity.save_to_dir(&id_dir)?;

    let ca = ClusterCa::generate(node_name)?;
    ca.save_to_dir(&id_dir)?;

    let sans = extra_sans_for_addr(listen_addr);
    let issued = ca.issue_for_identity(&identity, &sans, DEFAULT_NODE_CERT_TTL_HOURS)?;
    save_node_cert_bundle(&id_dir, &issued.ca_cert_pem, &issued.node_cert_pem)?;

    let cfg = NodeConfig {
        node_id: identity.node_id(),
        node_name: node_name.to_string(),
        cluster_id: ca.cluster_id(),
        listen_addr: listen_addr.to_string(),
        role,
        initial_raft_role: RaftRole::Voter,
        bootstrap_single_node: true,
        has_ca: true,
        seed_leader: None,
    };
    cfg.save(data_dir)?;
    Ok(cfg)
}

/// Enroll this node into an existing cluster using a single-use pinned join token.
pub async fn join_cluster(
    data_dir: &Path,
    node_name: &str,
    listen_addr: &str,
    raw_token: &str,
    role: NodeRole,
) -> Result<NodeConfig, DaemonError> {
    if NodeConfig::path(data_dir).exists() {
        return Err(DaemonError::AlreadyInitialized(data_dir.to_path_buf()));
    }
    let parsed = parse_join_token(raw_token)?;
    let id_dir = NodeConfig::identity_dir(data_dir);
    let identity = NodeIdentity::generate()?;
    identity.save_to_dir(&id_dir)?;

    let sans = extra_sans_for_addr(listen_addr);
    let csr_pem = create_node_csr(&identity, &sans)?;
    let mut profile = NodeProfile::detect_local(role);
    profile.cow_fs = tarski_ws::detect_backend(&data_dir.join("workspaces")).kind();
    let req = EnrollRequest {
        token: raw_token.to_string(),
        node_id: identity.node_id(),
        node_name: node_name.to_string(),
        ctrl_addr: listen_addr.to_string(),
        csr_pem,
        profile,
    };

    let resp = enroll_with_leader(&parsed.leader_addr, parsed.cluster_id, req).await?;
    save_node_cert_bundle(&id_dir, &resp.ca_cert_pem, &resp.node_cert_pem)?;

    let cfg = NodeConfig {
        node_id: identity.node_id(),
        node_name: node_name.to_string(),
        cluster_id: resp.cluster_id,
        listen_addr: listen_addr.to_string(),
        role,
        initial_raft_role: resp.assigned_role,
        bootstrap_single_node: false,
        has_ca: false,
        seed_leader: Some((resp.leader_id, resp.leader_addr)),
    };
    cfg.save(data_dir)?;
    Ok(cfg)
}

/// Startup options for `DaemonHandle::start_with_options`, including the opt-in in-process
/// `GuestSupervisorBackend` registration seam and shared host lock path override.
#[derive(Default)]
pub struct DaemonOptions {
    pub listen_override: Option<String>,
    pub host_lock_path: Option<PathBuf>,
    pub guest_backends: Vec<Arc<dyn GuestSupervisorBackend>>,
}

fn resolve_host_lock_path(data_dir: &Path, explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    if let Ok(env_path) = std::env::var("TARSKI_HOST_LOCK_PATH")
        && !env_path.trim().is_empty()
    {
        return PathBuf::from(env_path.trim());
    }
    if data_dir == Path::new("/var/lib/tarski") || Path::new("/run/tarski").exists() {
        return PathBuf::from(DEFAULT_HOST_LOCK_PATH);
    }
    data_dir.join("host_exec.lock")
}

fn collect_capabilities(
    exec: &ExecRunner,
    backends: &[Arc<dyn GuestSupervisorBackend>],
    host_cpus: u32,
    avail_mem_mib: u64,
    avail_scratch_mib: u64,
) -> (Vec<SandboxTier>, Vec<GuestProfileSpec>, Vec<String>) {
    let mut profiles: Vec<GuestProfileSpec> = Vec::new();
    let mut seen_names: BTreeSet<String> = BTreeSet::new();

    for backend in backends {
        for p in backend.advertised_profiles() {
            if seen_names.insert(p.name.clone()) {
                profiles.push(p);
            }
        }
    }
    for p in exec.advertised_profiles(host_cpus, avail_mem_mib, avail_scratch_mib) {
        if seen_names.insert(p.name.clone()) {
            profiles.push(p);
        }
    }

    let mut tiers = exec.supported_tiers();
    if profiles
        .iter()
        .any(|p| p.sandbox_tier == SandboxTier::TierB)
        && !tiers.contains(&SandboxTier::TierB)
    {
        tiers.push(SandboxTier::TierB);
    }

    let mut services_set: BTreeSet<String> = BTreeSet::new();
    for p in &profiles {
        for s in &p.supported_services {
            services_set.insert(s.clone());
        }
    }
    (tiers, profiles, services_set.into_iter().collect())
}

struct DaemonState {
    data_dir: PathBuf,
    cfg: NodeConfig,
    actual_addr: SocketAddr,
    cas_addr: SocketAddr,
    http_addr: SocketAddr,
    meta: MetaEngine,
    mesh: MeshTransport,
    cas: CasStore,
    cas_client: CasBulkClient,
    ws: WorkspaceEngine,
    artifacts: Arc<ArtifactRegistry>,
    sched: StormScheduler,
    host_reservations: Arc<HostReservationTable>,
    guest_backends: RwLock<Vec<Arc<dyn GuestSupervisorBackend>>>,
    infer: InferenceManager,
    exec: ExecRunner,
    telemetry: RwLock<HashMap<NodeId, NodeTelemetry>>,
    cached_rev_epoch: AtomicU64,
}

const READ_AFTER_WRITE_WAIT: Duration = Duration::from_secs(5);

impl DaemonState {
    fn sync_rev_epoch_from_store(&self) -> u64 {
        let store_epoch = self.meta.reader().rev_epoch().unwrap_or(1);
        self.cached_rev_epoch
            .fetch_max(store_epoch, Ordering::SeqCst);
        self.cached_rev_epoch.load(Ordering::SeqCst)
    }

    fn current_rev_epoch(&self) -> u64 {
        self.sync_rev_epoch_from_store()
    }

    /// Bounded event-driven wait until a leader-committed `MetaResponse` is applied to this
    /// follower/learner's local SQLite state machine (guarantees read-your-writes visibility).
    async fn wait_for_local_visibility(
        &self,
        resp: &MetaResponse,
        timeout: Duration,
    ) -> Result<(), String> {
        let visible = match resp {
            MetaResponse::Workspace(w) => {
                let wid = w.id;
                let head = w.head_snap_id;
                let updated = w.updated_at_ms;
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        r.get_workspace(wid).ok().flatten().is_some_and(|local| {
                            local.updated_at_ms >= updated
                                && (head.is_none() || local.head_snap_id == head)
                        })
                    })
                    .await
            }
            MetaResponse::Snapshot(s) => {
                let sid = s.snap_id;
                let wid = s.workspace_id;
                let created = s.created_at_ms;
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        let snap_ok = r.get_snapshot(sid).ok().flatten().is_some();
                        let ws_ok = r.get_workspace(wid).ok().flatten().is_some_and(|w| {
                            w.head_snap_id == Some(sid)
                                || (w.head_snap_id.is_some() && w.updated_at_ms >= created)
                        });
                        snap_ok && ws_ok
                    })
                    .await
            }
            MetaResponse::Tenant(t) => {
                let tid = t.id;
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        r.list_tenants()
                            .ok()
                            .is_some_and(|list| list.iter().any(|x| x.id == tid))
                    })
                    .await
            }
            MetaResponse::Job(j) => {
                let jid = j.id;
                let min_events = j.events.len();
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        r.get_job(jid)
                            .ok()
                            .flatten()
                            .is_some_and(|local| local.events.len() >= min_events)
                    })
                    .await
            }
            MetaResponse::Model(m) => {
                let slug = m.slug.clone();
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        r.get_model_by_slug(&slug).ok().flatten().is_some()
                    })
                    .await
            }
            MetaResponse::RevocationEpoch(ep) => {
                let target = *ep;
                self.meta
                    .wait_for_local_state(timeout, move |r| {
                        r.rev_epoch().ok().is_some_and(|cur| cur >= target)
                    })
                    .await
            }
            MetaResponse::Ack
            | MetaResponse::TokenConsumed { .. }
            | MetaResponse::TokenRejected { .. }
            | MetaResponse::Error(_) => true,
        };
        if visible {
            Ok(())
        } else {
            Err(format!(
                "forwarded metadata write committed on leader did not apply locally within {}ms",
                timeout.as_millis()
            ))
        }
    }

    async fn resolve_workspace_with_wait(
        &self,
        ws_id: WorkspaceId,
        timeout: Duration,
    ) -> Result<WorkspaceRecord, String> {
        if let Some(ws) = self
            .meta
            .reader()
            .get_workspace(ws_id)
            .map_err(|e| e.to_string())?
        {
            return Ok(ws);
        }
        let is_leader = self.meta.current_leader() == Some(self.cfg.node_id);
        if !is_leader {
            let _ = self
                .meta
                .wait_for_local_state(timeout, move |r| {
                    r.get_workspace(ws_id).ok().flatten().is_some()
                })
                .await;
        }
        self.meta
            .reader()
            .get_workspace(ws_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("workspace {ws_id} not found"))
    }

    /// Execute a Raft write locally if leader, otherwise forward over mTLS to the current leader
    /// and wait (bounded) for local Raft state-machine application before returning.
    async fn write_or_forward(&self, cmd: MetaCommand) -> Result<MetaResponse, String> {
        match self.meta.write(cmd.clone()).await {
            Ok(resp) => Ok(resp),
            Err(MetaError::NotLeader(Some(leader_id))) => {
                let leader_addr = self
                    .resolve_node_addr(leader_id)
                    .ok_or_else(|| format!("leader {} address unknown", leader_id.short()))?;
                match self
                    .mesh
                    .call_peer(
                        leader_id,
                        &leader_addr,
                        PeerRpcRequest::ForwardMetaWrite(cmd),
                    )
                    .await
                {
                    Ok(PeerRpcResponse::MetaWriteResult(Ok(resp))) => {
                        self.wait_for_local_visibility(&resp, READ_AFTER_WRITE_WAIT)
                            .await?;
                        Ok(resp)
                    }
                    Ok(PeerRpcResponse::MetaWriteResult(Err(e))) => Err(e),
                    Ok(PeerRpcResponse::Error(e)) => Err(e),
                    Ok(other) => Err(format!("unexpected forward reply: {other:?}")),
                    Err(e) => Err(format!("forward to leader failed: {e}")),
                }
            }
            Err(e) => Err(e.to_string()),
        }
    }

    fn resolve_node_addr(&self, node_id: NodeId) -> Option<String> {
        if let Ok(Some(node)) = self.meta.reader().get_node(node_id) {
            return Some(node.ctrl_addr);
        }
        let metrics = self.meta.metrics();
        if let Some(addr) = metrics
            .membership_config
            .membership()
            .get_node(&node_id)
            .map(|n| n.ctrl_addr.clone())
        {
            return Some(addr);
        }
        if let Some((seed_id, seed_addr)) = &self.cfg.seed_leader
            && *seed_id == node_id
        {
            return Some(seed_addr.clone());
        }
        None
    }

    fn all_peer_nodes(&self) -> Vec<RaftNodeInfo> {
        let mut by_id: HashMap<NodeId, RaftNodeInfo> = HashMap::new();
        for n in self.meta.reader().list_nodes().unwrap_or_default() {
            by_id.insert(n.node_id, n);
        }
        let metrics = self.meta.metrics();
        for (nid, info) in metrics.membership_config.membership().nodes() {
            by_id.entry(*nid).or_insert_with(|| info.clone());
        }
        by_id.remove(&self.cfg.node_id);
        let mut peers: Vec<RaftNodeInfo> = by_id.into_values().collect();
        peers.sort_by_key(|n| n.node_id);
        peers
    }

    fn has_all_manifest_chunks(&self, manifest: &tarski_proto::ArtifactManifest) -> bool {
        manifest
            .files
            .iter()
            .flat_map(|f| f.chunks.iter())
            .all(|d| self.cas.has_chunk(*d))
    }

    /// Broadcast a newly committed revocation epoch to all peers concurrently (`< 100 ms` target).
    async fn broadcast_revocation(&self, rev_epoch: u64) {
        self.cached_rev_epoch.fetch_max(rev_epoch, Ordering::SeqCst);
        let mut tasks = Vec::new();
        for node in self.all_peer_nodes() {
            let mesh = self.mesh.clone();
            tasks.push(tokio::spawn(async move {
                let _ = tokio::time::timeout(
                    Duration::from_millis(500),
                    mesh.call_peer(
                        node.node_id,
                        &node.ctrl_addr,
                        PeerRpcRequest::RevokeBroadcast { rev_epoch },
                    ),
                )
                .await;
            }));
        }
        for t in tasks {
            let _ = t.await;
        }
    }

    /// Collect local physics telemetry and gossip it to peers over `tarski-ctrl/1` (never Raft).
    async fn refresh_and_gossip_telemetry(&self) {
        let nid = self.cfg.node_id;
        let mut sample =
            match tokio::task::spawn_blocking(move || collect_local_telemetry(nid)).await {
                Ok(s) => s,
                Err(_) => return,
            };
        let backends = self.guest_backends.read().await.clone();
        let (tiers, profiles, services) = collect_capabilities(
            &self.exec,
            &backends,
            sample.host_cpus,
            sample.mem_avail_mib,
            sample.scratch_avail_mib,
        );
        self.host_reservations.update_profiles(profiles.clone());
        self.host_reservations.reap_expired(now_unix_ms());
        self.sched
            .sync_external_reservations(&self.host_reservations.summary());
        sample.sandbox_tiers = tiers;
        sample.guest_profiles = profiles;
        sample.services = services;
        self.sched.on_local_telemetry(&sample);
        sample.reservations = self.sched.local_reservation_summary();
        let _ = self.sched.record_telemetry(sample.clone(), Instant::now());
        self.telemetry.write().await.insert(nid, sample.clone());

        for peer in self.all_peer_nodes() {
            let mesh = self.mesh.clone();
            let s = sample.clone();
            tokio::spawn(async move {
                let _ = tokio::time::timeout(
                    Duration::from_millis(800),
                    mesh.call_peer(
                        peer.node_id,
                        &peer.ctrl_addr,
                        PeerRpcRequest::TelemetryGossip(Box::new(s)),
                    ),
                )
                .await;
            });
        }
    }

    async fn fetch_ws_manifest_anywhere(
        &self,
        digest: Digest,
    ) -> Result<WorkspaceManifest, String> {
        if let Ok(Some(m)) = self.cas.get_ws_manifest(digest) {
            return Ok(m);
        }
        for peer in self.all_peer_nodes() {
            if let Ok(PeerRpcResponse::WsManifest(Some(m))) = self
                .mesh
                .call_peer(
                    peer.node_id,
                    &peer.ctrl_addr,
                    PeerRpcRequest::WsGetManifest {
                        manifest_digest: digest,
                    },
                )
                .await
            {
                let _ = self.cas.save_ws_manifest(&m);
                return Ok(m);
            }
        }
        Err(format!("workspace manifest {digest} not found in cluster"))
    }

    async fn handle_peer_rpc(&self, _peer_id: NodeId, req: PeerRpcRequest) -> PeerRpcResponse {
        match req {
            PeerRpcRequest::Ping { .. } => PeerRpcResponse::Pong {
                node_id: self.cfg.node_id,
                cluster_id: self.cfg.cluster_id,
                rev_epoch: self.current_rev_epoch(),
            },
            PeerRpcRequest::RaftAppendEntries(raw) => {
                match self.meta.handle_append_entries_bytes(&raw).await {
                    Ok(reply) => PeerRpcResponse::RaftReply(reply),
                    Err(e) => PeerRpcResponse::Error(e.to_string()),
                }
            }
            PeerRpcRequest::RaftVote(raw) => match self.meta.handle_vote_bytes(&raw).await {
                Ok(reply) => PeerRpcResponse::RaftReply(reply),
                Err(e) => PeerRpcResponse::Error(e.to_string()),
            },
            PeerRpcRequest::RaftPreVote(raw) => match self.meta.handle_pre_vote_bytes(&raw).await {
                Ok(reply) => PeerRpcResponse::RaftReply(reply),
                Err(e) => PeerRpcResponse::Error(e.to_string()),
            },
            PeerRpcRequest::RaftInstallSnapshot(raw) => {
                match self.meta.handle_install_snapshot_bytes(&raw).await {
                    Ok(reply) => PeerRpcResponse::RaftReply(reply),
                    Err(e) => PeerRpcResponse::Error(e.to_string()),
                }
            }
            PeerRpcRequest::RevokeBroadcast { rev_epoch } => {
                self.cached_rev_epoch.fetch_max(rev_epoch, Ordering::SeqCst);
                info!(rev_epoch, "applied live cluster revocation epoch broadcast");
                PeerRpcResponse::Ack
            }
            PeerRpcRequest::ForwardMetaWrite(cmd) => {
                let res = self.meta.write(cmd).await.map_err(|e| e.to_string());
                if let Ok(MetaResponse::RevocationEpoch(ep)) = &res {
                    self.cached_rev_epoch.fetch_max(*ep, Ordering::SeqCst);
                }
                PeerRpcResponse::MetaWriteResult(res)
            }
            PeerRpcRequest::TelemetryGossip(sample) => {
                let nid = sample.node_id;
                let boot_id = sample.boot_id.clone();
                let outcome = self
                    .sched
                    .record_telemetry((*sample).clone(), Instant::now());
                if outcome == HeartbeatOutcome::RebootDetected {
                    warn!(
                        node = %nid.short(),
                        boot_id = %boot_id,
                        "peer reboot detected via boot_id change"
                    );
                }
                if outcome != HeartbeatOutcome::IgnoredOutOfOrder {
                    self.telemetry.write().await.insert(nid, *sample);
                }
                PeerRpcResponse::Ack
            }
            PeerRpcRequest::CasStatDigests { digests } => {
                let cas = self.cas.clone();
                let present = tokio::task::spawn_blocking(move || cas.stat_digests(&digests))
                    .await
                    .unwrap_or_default();
                PeerRpcResponse::CasHaveDigests {
                    present,
                    cas_addr: self.cas_addr.to_string(),
                }
            }
            PeerRpcRequest::CasGetManifest { manifest_digest } => {
                let cas = self.cas.clone();
                match tokio::task::spawn_blocking(move || cas.get_blob_manifest(manifest_digest))
                    .await
                {
                    Ok(Ok(m)) => PeerRpcResponse::CasManifest(m),
                    Ok(Err(e)) => PeerRpcResponse::Error(e.to_string()),
                    Err(e) => PeerRpcResponse::Error(e.to_string()),
                }
            }
            PeerRpcRequest::WsGetManifest { manifest_digest } => {
                let cas = self.cas.clone();
                match tokio::task::spawn_blocking(move || cas.get_ws_manifest(manifest_digest))
                    .await
                {
                    Ok(Ok(m)) => PeerRpcResponse::WsManifest(m),
                    Ok(Err(e)) => PeerRpcResponse::Error(e.to_string()),
                    Err(e) => PeerRpcResponse::Error(e.to_string()),
                }
            }
            PeerRpcRequest::WsApplySync(req) => {
                let WsApplySyncRequest {
                    workspace,
                    snap,
                    manifest,
                    source_node,
                    source_cas_addr,
                } = *req;
                // Collect unique FastCDC chunk digests required by `manifest`.
                let unique_chunks: Vec<Digest> = manifest
                    .files
                    .iter()
                    .flat_map(|f| f.chunks.iter().copied())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect();

                let (chunks_fetched, chunks_skipped, bytes_fetched) = match self
                    .cas_client
                    .pull_chunks(&self.cas, source_node, &source_cas_addr, &unique_chunks)
                    .await
                {
                    Ok(stats) => stats,
                    Err(e) => return PeerRpcResponse::Error(format!("chunk pull failed: {e}")),
                };

                let ws_eng = self.ws.clone();
                let cas = self.cas.clone();
                let tid = workspace.tenant_id;
                let wid = workspace.id;
                let sid = snap.snap_id;
                let parent_sid = snap.parent_snap_id;
                let hydrate_res = tokio::task::spawn_blocking(move || {
                    ws_eng.hydrate_snapshot(tid, wid, sid, parent_sid, &manifest, &cas)
                })
                .await;

                match hydrate_res {
                    Ok(Ok(_live_path)) => PeerRpcResponse::WsSyncApplied {
                        chunks_fetched,
                        chunks_skipped,
                        bytes_fetched,
                    },
                    Ok(Err(e)) => PeerRpcResponse::Error(format!("workspace hydrate failed: {e}")),
                    Err(e) => PeerRpcResponse::Error(e.to_string()),
                }
            }
            PeerRpcRequest::ArtifactGetManifest {
                artifact_digest,
                tenant_id,
                run_id,
                consumer_task_id,
            } => match self.artifacts.authorize_and_get(
                artifact_digest,
                tenant_id,
                &run_id,
                &consumer_task_id,
            ) {
                Ok((manifest, _holders)) => {
                    // Only advertise this node's CAS address when 100% of the manifest's chunks
                    // are verified and present in local CAS (never advertise an incomplete holder).
                    let cas_addr = if self.has_all_manifest_chunks(&manifest) {
                        self.cas_addr.to_string()
                    } else {
                        String::new()
                    };
                    PeerRpcResponse::ArtifactManifest {
                        manifest: Box::new(manifest),
                        cas_addr,
                    }
                }
                Err(e) => PeerRpcResponse::Error(e.to_string()),
            },
            PeerRpcRequest::RemoteExec(req) => match self.execute_locally(&req).await {
                Ok(res) => PeerRpcResponse::ExecCompleted(Box::new(res)),
                Err(e) => PeerRpcResponse::Error(e),
            },
            PeerRpcRequest::RemoteInfer(req) => match self.infer.infer(&req).await {
                Ok(reply) => PeerRpcResponse::InferCompleted(Box::new(reply)),
                Err(e) => PeerRpcResponse::Error(e.to_string()),
            },
        }
    }

    async fn stage_input_binding(
        &self,
        binding: &InputBinding,
        tenant_id: TenantId,
        run_id: &str,
        consumer_task_id: &str,
        workdir: &Path,
    ) -> Result<(), String> {
        let mut complete_sources: Vec<(NodeId, String)> = Vec::new();
        let manifest = match self.artifacts.authorize_and_get(
            binding.artifact_digest,
            tenant_id,
            run_id,
            consumer_task_id,
        ) {
            Ok((m, _holders)) => m,
            Err(_) => {
                // Fetch authorized manifest from peers (digest knowledge alone never authorizes!).
                // Never register locally until all chunks are pulled & verified; keep scanning if
                // a peer returns an empty `cas_addr` (metadata-only or incomplete holder).
                let mut found_manifest: Option<tarski_proto::ArtifactManifest> = None;
                let mut last_err =
                    format!("artifact {} not found on any peer", binding.artifact_digest);
                for peer in self.all_peer_nodes() {
                    match self
                        .mesh
                        .call_peer(
                            peer.node_id,
                            &peer.ctrl_addr,
                            PeerRpcRequest::ArtifactGetManifest {
                                artifact_digest: binding.artifact_digest,
                                tenant_id,
                                run_id: run_id.to_string(),
                                consumer_task_id: consumer_task_id.to_string(),
                            },
                        )
                        .await
                    {
                        Ok(PeerRpcResponse::ArtifactManifest { manifest, cas_addr }) => {
                            let is_complete = !cas_addr.trim().is_empty();
                            if found_manifest.is_none() {
                                found_manifest = Some(*manifest);
                            }
                            if is_complete {
                                complete_sources.push((peer.node_id, cas_addr));
                                break;
                            }
                        }
                        Ok(PeerRpcResponse::Error(e)) => {
                            last_err = e;
                        }
                        _ => {}
                    }
                }
                found_manifest.ok_or(last_err)?
            }
        };

        // Ensure all required chunks are present and BLAKE3-verified in local CAS BEFORE
        // registering the manifest locally (so we never advertise incomplete chunks to peers).
        let unique_chunks: Vec<Digest> = manifest
            .files
            .iter()
            .flat_map(|f| f.chunks.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut remaining: Vec<Digest> = unique_chunks
            .iter()
            .copied()
            .filter(|d| !self.cas.has_chunk(*d))
            .collect();

        if !remaining.is_empty() {
            // 1. Try any peer that already confirmed it holds 100% of the chunks.
            for (peer_id, peer_cas_addr) in &complete_sources {
                if remaining.is_empty() {
                    break;
                }
                if let Err(e) = self
                    .cas_client
                    .pull_chunks(&self.cas, *peer_id, peer_cas_addr, &remaining)
                    .await
                {
                    warn!(
                        peer = %peer_id.short(),
                        error = %e,
                        "complete artifact source pull failed; falling back to peer chunk stat"
                    );
                }
                remaining.retain(|d| !self.cas.has_chunk(*d));
            }

            // 2. Fall back to CasStatDigests across all peers (prioritizing the producer node),
            // pulling only the chunks each peer actually holds until all chunks are verified.
            if !remaining.is_empty() {
                let mut peers = self.all_peer_nodes();
                let producer = manifest.producer_node;
                peers.sort_by_key(|p| (p.node_id != producer, p.node_id));

                for peer in peers {
                    if remaining.is_empty() {
                        break;
                    }
                    if let Ok(PeerRpcResponse::CasHaveDigests { present, cas_addr }) = self
                        .mesh
                        .call_peer(
                            peer.node_id,
                            &peer.ctrl_addr,
                            PeerRpcRequest::CasStatDigests {
                                digests: remaining.clone(),
                            },
                        )
                        .await
                        && !present.is_empty()
                        && !cas_addr.trim().is_empty()
                    {
                        if let Err(e) = self
                            .cas_client
                            .pull_chunks(&self.cas, peer.node_id, &cas_addr, &present)
                            .await
                        {
                            warn!(
                                peer = %peer.node_id.short(),
                                error = %e,
                                "fallback artifact chunk pull failed; trying next peer"
                            );
                        }
                        remaining.retain(|d| !self.cas.has_chunk(*d));
                    }
                }
            }

            if !remaining.is_empty() {
                return Err(format!(
                    "missing {} chunk(s) for input artifact '{}' ({})",
                    remaining.len(),
                    binding.name,
                    binding.artifact_digest
                ));
            }
        }

        // Register locally ONLY after 100% of chunks are verified in local CAS.
        self.artifacts.register_manifest(manifest);

        let artifacts = self.artifacts.clone();
        let cas = self.cas.clone();
        let binding_owned = binding.clone();
        let run_owned = run_id.to_string();
        let task_owned = consumer_task_id.to_string();
        let workdir_owned = workdir.to_path_buf();
        let local_node = self.cfg.node_id;
        tokio::task::spawn_blocking(move || {
            artifacts.pull_and_materialize_input(
                &binding_owned,
                tenant_id,
                &run_owned,
                &task_owned,
                &workdir_owned,
                local_node,
                &cas,
                |_peer, digest| Err(format!("chunk {digest} not cached locally after pull")),
            )
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        Ok(())
    }

    async fn find_guest_backend_for_profile(
        &self,
        profile: &GuestProfileSpec,
    ) -> Option<Arc<dyn GuestSupervisorBackend>> {
        let backends = self.guest_backends.read().await;
        backends
            .iter()
            .find(|b| {
                b.advertised_profiles()
                    .iter()
                    .any(|p| p.name == profile.name && p.sandbox_tier == profile.sandbox_tier)
            })
            .cloned()
    }

    async fn execute_locally(&self, req: &ExecRequest) -> Result<ExecResult, String> {
        let resources = req
            .resources
            .clone()
            .unwrap_or_else(|| ResourceRequirements {
                memory_mib: req.memory_max_mib,
                ..ResourceRequirements::default()
            });

        let latest = self.telemetry.read().await.get(&self.cfg.node_id).cloned();
        let _lease = self
            .sched
            .try_admit_exec_with_resources(req.priority, &resources, latest.as_ref())
            .map_err(|e| e.to_string())?;

        // EVERY execution (including ordinary legacy Tier A) reserves through HostReservationTable
        // so non-exclusive native jobs hold LOCK_SH|NB and exclusive/Tier B jobs hold LOCK_EX|NB
        // on the root-provisioned shared host lock inode through confirmed teardown.
        let attempt = req.attempt.clone().unwrap_or_else(|| AttemptIdentity {
            run_id: "adhoc".into(),
            task_id: "exec".into(),
            attempt_id: format!("adhoc-{}", now_unix_ms()),
            owner_generation: 1,
        });
        let now = now_unix_ms();
        let offer = ReservationOffer {
            contract_version: if req.contract_version == 0 {
                EXEC_CONTRACT_VERSION
            } else {
                req.contract_version
            },
            node_id: self.cfg.node_id,
            tenant_id: req.tenant_id,
            attempt: attempt.clone(),
            sandbox: req.sandbox,
            priority: req.priority,
            resources: resources.clone(),
            lease_ttl_secs: req.timeout_secs.saturating_add(30).max(60),
            issued_at_ms: now,
        };
        let receipt = self
            .host_reservations
            .try_reserve(&offer, now)
            .map_err(|rej| format!("worker reservation rejected: {}", rej.reason))?;
        self.sched
            .sync_external_reservations(&self.host_reservations.summary());

        let mut exec_token: Option<u64> = None;

        let run_result = async {
            // Initial binding validation before staging.
            self.host_reservations.verify_active_binding(
                &receipt.reservation_id,
                req.tenant_id,
                self.cfg.node_id,
                local_boot_id(),
                &receipt.attempt,
                &resources,
                now_unix_ms(),
            )?;

            let (workdir, ws_opt) = if let Some(ws_id) = req.workspace_id {
                let ws = self
                    .resolve_workspace_with_wait(ws_id, READ_AFTER_WRITE_WAIT)
                    .await?;
                let dir = self.ws.live_dir(ws.tenant_id, ws.id);
                (dir, Some(ws))
            } else {
                let suffix = format!("{}_{}", attempt.run_id, attempt.attempt_id);
                let fallback = self.data_dir.join("exec_scratch").join(suffix);
                std::fs::create_dir_all(&fallback).map_err(|e| e.to_string())?;
                (fallback, None)
            };

            let run_id = attempt.run_id.clone();
            let task_id = attempt.task_id.clone();
            let attempt_id = attempt.attempt_id.clone();

            for binding in &req.inputs {
                self.stage_input_binding(binding, req.tenant_id, &run_id, &task_id, &workdir)
                    .await?;
            }

            // Re-verify active receipt & full binding AFTER staging, immediately before calling the
            // backend. Pins the OS HostLockGuard against reap_expired through confirmed teardown
            // and guarantees a duplicate execution with the same receipt cannot overlap or steal it.
            let (_claimed_snap, token) = self.host_reservations.begin_execution(
                &receipt.reservation_id,
                req.tenant_id,
                self.cfg.node_id,
                local_boot_id(),
                &receipt.attempt,
                &resources,
                now_unix_ms(),
            )?;
            exec_token = Some(token);

            let mut res = if req.sandbox == SandboxTier::TierB || receipt.granted_profile.is_some()
            {
                let Some(ref prof) = receipt.granted_profile else {
                    return Err(
                        "Tier B execution requires a negotiated guest profile (no Tier A fallback)"
                            .into(),
                    );
                };
                if let Some(backend) = self.find_guest_backend_for_profile(prof).await {
                    let timeout = Duration::from_secs(req.timeout_secs.clamp(1, 3600));
                    match tokio::time::timeout(timeout, backend.execute(&receipt, req, &workdir))
                        .await
                    {
                        Ok(Ok(r)) => r,
                        Ok(Err(e)) => {
                            // Confirm guest teardown BEFORE releasing the reservation & host lock.
                            let _ = backend
                                .cancel(&receipt.reservation_id, &receipt.attempt)
                                .await;
                            return Err(format!(
                                "guest supervisor '{}' failed: {e}",
                                backend.backend_name()
                            ));
                        }
                        Err(_) => {
                            // Timed out: confirm guest teardown BEFORE releasing the host lock.
                            let _ = backend
                                .cancel(&receipt.reservation_id, &receipt.attempt)
                                .await;
                            ExecResult {
                                executed_on: self.cfg.node_id,
                                sandbox_used: backend.backend_name().into(),
                                exit_code: -1,
                                stdout: String::new(),
                                stderr: format!(
                                    "guest execution timed out after {}s; teardown confirmed",
                                    timeout.as_secs()
                                ),
                                elapsed_ms: timeout.as_millis() as u64,
                                timed_out: true,
                                output_snap_id: None,
                                committed_outputs: Vec::new(),
                                failure_class: Some(FailureClass::Timeout),
                            }
                        }
                    }
                } else if prof.name == "cloud-hypervisor-default" {
                    // Native Cloud Hypervisor path (refuses if unavailable; never falls back to Tier A).
                    self.exec
                        .run(req, &workdir)
                        .await
                        .map_err(|e| e.to_string())?
                } else {
                    return Err(format!(
                        "no registered Tier B guest supervisor backend for profile '{}' (no Tier A fallback)",
                        prof.name
                    ));
                }
            } else {
                self.exec
                    .run(req, &workdir)
                    .await
                    .map_err(|e| e.to_string())?
            };

            // Capture declared named outputs; failed required output capture MUST fail the commit.
            if res.exit_code == 0 && !res.timed_out && !req.outputs.is_empty() {
                let acl = ArtifactAcl {
                    tenant_id: req.tenant_id,
                    run_id: run_id.clone(),
                    authorized_consumers: Vec::new(),
                };
                let artifacts = self.artifacts.clone();
                let cas = self.cas.clone();
                let specs = req.outputs.clone();
                let wd = workdir.clone();
                let node_id = self.cfg.node_id;
                let capture = tokio::task::spawn_blocking(move || {
                    artifacts.capture_and_publish_outputs(
                        &wd,
                        &specs,
                        &acl,
                        &task_id,
                        &attempt_id,
                        node_id,
                        &cas,
                    )
                })
                .await
                .map_err(|e| e.to_string())?;

                match capture {
                    Ok(manifests) => {
                        res.committed_outputs = manifests;
                    }
                    Err(e) => {
                        res.exit_code = 1;
                        res.failure_class = Some(FailureClass::InvalidOutput);
                        if !res.stderr.is_empty() {
                            res.stderr.push('\n');
                        }
                        res.stderr
                            .push_str(&format!("required output capture failed: {e}"));
                    }
                }
            }

            if res.exit_code == 0
                && let Some(ws) = ws_opt
                && let Ok((snap, _)) = self.snapshot_ws_internal(&ws, "exec-output".into()).await
            {
                res.output_snap_id = Some(snap.snap_id);
            }
            Ok(res)
        }
        .await;

        // Release reservation & OS host lock ONLY AFTER execution and any cancel teardown completed:
        // - If this call claimed `exec_token`, release ONLY by matching `exec_token`.
        // - If it failed before `begin_execution`, release only if still unstarted (never stealing
        //   an active execution's lock).
        if let Some(token) = exec_token {
            self.host_reservations
                .release_execution(&receipt.reservation_id, token);
        } else {
            self.host_reservations
                .release_if_unstarted(&receipt.reservation_id);
        }
        self.sched
            .sync_external_reservations(&self.host_reservations.summary());
        run_result
    }

    async fn route_infer(&self, req: &InferRequest) -> Result<InferReply, String> {
        match self.infer.infer(req).await {
            Ok(reply) => Ok(reply),
            Err(tarski_infer::InferError::NoPoolForTier(_)) => {
                // Transparently route across the mTLS mesh to a peer hosting the target tier.
                for peer in self.all_peer_nodes() {
                    if let Ok(PeerRpcResponse::InferCompleted(reply)) = self
                        .mesh
                        .call_peer(
                            peer.node_id,
                            &peer.ctrl_addr,
                            PeerRpcRequest::RemoteInfer(Box::new(req.clone())),
                        )
                        .await
                    {
                        return Ok(*reply);
                    }
                }
                Err(format!(
                    "no resident inference pool in cluster for tier {:?}",
                    req.tier
                ))
            }
            Err(e) => Err(e.to_string()),
        }
    }

    async fn sync_ws_to_peer(
        &self,
        ws_id: WorkspaceId,
        target_node: NodeId,
    ) -> Result<WorkspaceSyncResult, String> {
        let start = Instant::now();
        let ws = self
            .meta
            .reader()
            .get_workspace(ws_id)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| format!("workspace {ws_id} not found"))?;
        let peer_addr = self
            .resolve_node_addr(target_node)
            .ok_or_else(|| format!("target node {} not found", target_node.short()))?;

        let (snap, manifest) = self.snapshot_ws_internal(&ws, "sync".into()).await?;
        let changed_files = if let Some(pid) = snap.parent_snap_id
            && let Ok(Some(psnap)) = self.meta.reader().get_snapshot(pid)
            && let Ok(Some(pm)) = self.cas.get_ws_manifest(psnap.manifest_digest)
        {
            diff_manifests(&pm, &manifest).len() as u32
        } else {
            manifest.files.len() as u32
        };

        let total_files = manifest.files.len() as u32;
        let total_bytes = manifest.total_bytes;

        match self
            .mesh
            .call_peer(
                target_node,
                &peer_addr,
                PeerRpcRequest::WsApplySync(Box::new(WsApplySyncRequest {
                    workspace: ws,
                    snap: snap.clone(),
                    manifest,
                    source_node: self.cfg.node_id,
                    source_cas_addr: self.cas_addr.to_string(),
                })),
            )
            .await
        {
            Ok(PeerRpcResponse::WsSyncApplied {
                chunks_fetched,
                chunks_skipped,
                bytes_fetched,
            }) => {
                let elapsed = start.elapsed();
                let secs = elapsed.as_secs_f64().max(0.000_1);
                let throughput_mb_s = (bytes_fetched as f64) / (1024.0 * 1024.0) / secs;
                Ok(WorkspaceSyncResult {
                    workspace_id: ws_id,
                    snap_id: snap.snap_id,
                    target_node,
                    total_files,
                    changed_files,
                    chunks_sent: chunks_fetched,
                    chunks_skipped,
                    bytes_sent: bytes_fetched,
                    total_bytes,
                    elapsed_ms: elapsed.as_millis() as u64,
                    throughput_mb_s,
                })
            }
            Ok(PeerRpcResponse::Error(e)) => Err(e),
            Ok(other) => Err(format!("unexpected sync reply: {other:?}")),
            Err(e) => Err(e.to_string()),
        }
    }

    async fn handle_enroll(self: &Arc<Self>, req: EnrollRequest) -> EnrollReply {
        if !self.cfg.has_ca {
            return EnrollReply::Err("this node does not hold the Cluster CA".into());
        }
        let token_hash = match hash_join_token(&req.token) {
            Ok(h) => h,
            Err(e) => return EnrollReply::Err(e.to_string()),
        };

        let consume_res = match self
            .meta
            .write(MetaCommand::ConsumeEnrollmentToken {
                token_hash,
                node_id: req.node_id,
                now_ms: now_unix_ms(),
            })
            .await
        {
            Ok(r) => r,
            Err(e) => return EnrollReply::Err(format!("failed to verify token in Raft: {e}")),
        };

        let assigned_role = match consume_res {
            MetaResponse::TokenConsumed { role } => role,
            MetaResponse::TokenRejected { reason } => return EnrollReply::Err(reason),
            other => return EnrollReply::Err(format!("unexpected token reply: {other:?}")),
        };

        let ca = match ClusterCa::load_from_dir(&NodeConfig::identity_dir(&self.data_dir)) {
            Ok(ca) => ca,
            Err(e) => return EnrollReply::Err(format!("CA load error: {e}")),
        };
        let extra_sans = extra_sans_for_addr(&req.ctrl_addr);
        let issued = match ca.issue_from_csr(
            req.node_id,
            &req.csr_pem,
            &extra_sans,
            DEFAULT_NODE_CERT_TTL_HOURS,
        ) {
            Ok(cert) => cert,
            Err(e) => return EnrollReply::Err(format!("CSR rejected: {e}")),
        };

        let peer_info = RaftNodeInfo {
            node_id: req.node_id,
            name: req.node_name.clone(),
            ctrl_addr: req.ctrl_addr.clone(),
            raft_role: RaftRole::Learner,
            profile: req.profile,
            joined_at_ms: now_unix_ms(),
        };
        if let Err(e) = self
            .meta
            .raft()
            .add_learner(req.node_id, peer_info.clone(), false)
            .await
        {
            return EnrollReply::Err(format!("raft add_learner failed: {e}"));
        }

        if matches!(assigned_role, RaftRole::Voter) {
            let state = Arc::downgrade(self);
            let peer_id = req.node_id;
            let peer_addr = req.ctrl_addr.clone();
            tokio::spawn(async move {
                for _ in 0..100 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    let Some(st) = state.upgrade() else {
                        return;
                    };
                    if st
                        .mesh
                        .call_peer(
                            peer_id,
                            &peer_addr,
                            PeerRpcRequest::Ping {
                                from: st.cfg.node_id,
                            },
                        )
                        .await
                        .is_ok()
                    {
                        match st.meta.promote_voter(peer_id).await {
                            Ok(()) => {
                                info!(peer = %peer_id.short(), "promoted enrolled peer to Raft Voter");
                                return;
                            }
                            Err(e) => {
                                warn!(peer = %peer_id.short(), "retrying voter promotion: {e}");
                            }
                        }
                    }
                }
                warn!(peer = %peer_id.short(), "timed out waiting to promote peer to Voter");
            });
        }

        info!(
            peer = %req.node_id.short(),
            name = %req.node_name,
            role = ?assigned_role,
            "enrolled new cluster node"
        );
        EnrollReply::Ok(EnrollResponse {
            cluster_id: issued.cluster_id,
            ca_cert_pem: issued.ca_cert_pem,
            node_cert_pem: issued.node_cert_pem,
            leader_id: self.cfg.node_id,
            leader_addr: self.actual_addr.to_string(),
            assigned_role,
        })
    }

    async fn handle_cas_list(&self) -> Result<Vec<CasBlobInfo>, String> {
        let cas = self.cas.clone();
        let local_blobs = tokio::task::spawn_blocking(move || cas.list_local_blobs())
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let models = self
            .meta
            .reader()
            .list_models()
            .map_err(|e| e.to_string())?;

        let mut by_digest: HashMap<Digest, CasBlobInfo> = HashMap::new();
        for m in models {
            by_digest.insert(
                m.manifest_digest,
                CasBlobInfo {
                    manifest_digest: m.manifest_digest,
                    slug: Some(m.slug),
                    total_bytes: m.total_bytes,
                    chunk_count: m.chunk_count,
                    local_present: false,
                    holders: Vec::new(),
                },
            );
        }
        for b in local_blobs {
            let entry = by_digest
                .entry(b.manifest_digest)
                .or_insert_with(|| CasBlobInfo {
                    manifest_digest: b.manifest_digest,
                    slug: b.original_name.clone(),
                    total_bytes: b.total_bytes,
                    chunk_count: b.chunks.len() as u32,
                    local_present: false,
                    holders: Vec::new(),
                });
            entry.local_present = true;
            if !entry.holders.contains(&self.cfg.node_id) {
                entry.holders.push(self.cfg.node_id);
            }
        }

        let all_digests: Vec<Digest> = by_digest.keys().copied().collect();
        if !all_digests.is_empty() {
            for peer in self.all_peer_nodes() {
                if let Ok(PeerRpcResponse::CasHaveDigests { present, .. }) = self
                    .mesh
                    .call_peer(
                        peer.node_id,
                        &peer.ctrl_addr,
                        PeerRpcRequest::CasStatDigests {
                            digests: all_digests.clone(),
                        },
                    )
                    .await
                {
                    for d in present {
                        if let Some(info) = by_digest.get_mut(&d)
                            && !info.holders.contains(&peer.node_id)
                        {
                            info.holders.push(peer.node_id);
                        }
                    }
                }
            }
        }

        let mut out: Vec<CasBlobInfo> = by_digest.into_values().collect();
        out.sort_by(|a, b| {
            a.slug
                .cmp(&b.slug)
                .then(a.manifest_digest.cmp(&b.manifest_digest))
        });
        Ok(out)
    }

    async fn handle_cas_pull(
        &self,
        target: &str,
        from_node: Option<NodeId>,
        materialize_path: Option<String>,
    ) -> Result<CasPullResult, String> {
        let (manifest_digest, matched_slug) = if let Ok(d) = target.parse::<Digest>() {
            (d, None)
        } else if let Ok(Some(m)) = self.meta.reader().get_model_by_slug(target) {
            (m.manifest_digest, Some(m.slug))
        } else {
            return Err(format!("unknown CAS digest or model slug '{target}'"));
        };

        // Already cached locally?
        if self.cas.has_blob(manifest_digest) {
            let m = self
                .cas
                .get_blob_manifest(manifest_digest)
                .map_err(|e| e.to_string())?
                .ok_or_else(|| "local manifest missing".to_string())?;
            let mat =
                self.maybe_materialize(manifest_digest, matched_slug.as_deref(), materialize_path)?;
            return Ok(CasPullResult {
                manifest_digest,
                total_bytes: m.total_bytes,
                transferred_bytes: 0,
                chunks_fetched: 0,
                chunks_reused: m.chunks.len() as u32,
                elapsed_ms: 0,
                throughput_mb_s: 0.0,
                materialized_path: mat,
            });
        }

        // Locate a peer holding `manifest_digest` and discover its `tarski-cas/1` bulk TCP address.
        let candidates: Vec<RaftNodeInfo> = match from_node {
            Some(pid) => self
                .all_peer_nodes()
                .into_iter()
                .filter(|n| n.node_id == pid)
                .collect(),
            None => self.all_peer_nodes(),
        };

        let mut source: Option<(NodeId, String, String)> = None;
        for peer in candidates {
            if let Ok(PeerRpcResponse::CasHaveDigests { present, cas_addr }) = self
                .mesh
                .call_peer(
                    peer.node_id,
                    &peer.ctrl_addr,
                    PeerRpcRequest::CasStatDigests {
                        digests: vec![manifest_digest],
                    },
                )
                .await
                && present.contains(&manifest_digest)
            {
                source = Some((peer.node_id, peer.ctrl_addr, cas_addr));
                break;
            }
        }
        let Some((peer_id, peer_ctrl_addr, peer_cas_addr)) = source else {
            return Err(format!("no reachable peer holds {manifest_digest}"));
        };

        let manifest: BlobManifest = match self
            .mesh
            .call_peer(
                peer_id,
                &peer_ctrl_addr,
                PeerRpcRequest::CasGetManifest { manifest_digest },
            )
            .await
        {
            Ok(PeerRpcResponse::CasManifest(Some(m))) => m,
            Ok(PeerRpcResponse::CasManifest(None)) => {
                return Err("peer did not return blob manifest".into());
            }
            Ok(PeerRpcResponse::Error(e)) => return Err(e),
            Ok(other) => return Err(format!("unexpected manifest reply: {other:?}")),
            Err(e) => return Err(e.to_string()),
        };

        let mut res = self
            .cas_client
            .pull_blob(&self.cas, peer_id, &peer_cas_addr, &manifest)
            .await
            .map_err(|e| e.to_string())?;
        res.materialized_path =
            self.maybe_materialize(manifest_digest, matched_slug.as_deref(), materialize_path)?;
        Ok(res)
    }

    fn maybe_materialize(
        &self,
        manifest_digest: Digest,
        slug: Option<&str>,
        explicit_path: Option<String>,
    ) -> Result<Option<String>, String> {
        if let Some(p) = explicit_path {
            self.cas
                .materialize_blob(manifest_digest, Path::new(&p))
                .map_err(|e| e.to_string())?;
            return Ok(Some(p));
        }
        if let Some(s) = slug {
            let out = self
                .cas
                .materialize_model_slug(s, manifest_digest)
                .map_err(|e| e.to_string())?;
            return Ok(Some(out.display().to_string()));
        }
        Ok(None)
    }

    async fn snapshot_ws_internal(
        &self,
        ws: &WorkspaceRecord,
        label: String,
    ) -> Result<(WorkspaceSnapRecord, WorkspaceManifest), String> {
        let snap_id = SnapId::new();
        let ws_eng = self.ws.clone();
        let cas = self.cas.clone();
        let tid = ws.tenant_id;
        let wid = ws.id;
        let manifest =
            tokio::task::spawn_blocking(move || ws_eng.snapshot(tid, wid, snap_id, &cas))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;

        let rec = WorkspaceSnapRecord {
            snap_id,
            workspace_id: ws.id,
            parent_snap_id: ws.head_snap_id,
            manifest_digest: manifest.manifest_digest,
            label,
            file_count: manifest.files.len() as u32,
            total_bytes: manifest.total_bytes,
            origin_node: self.cfg.node_id,
            created_at_ms: now_unix_ms(),
        };
        match self
            .write_or_forward(MetaCommand::RecordSnapshot(rec.clone()))
            .await
        {
            Ok(MetaResponse::Snapshot(s)) => Ok((s, manifest)),
            Ok(other) => Err(format!("unexpected snapshot reply: {other:?}")),
            Err(e) => Err(e),
        }
    }

    async fn handle_local_request(&self, req: LocalRequest) -> LocalResponse {
        match req {
            LocalRequest::Status => {
                let metrics = self.meta.metrics();
                let mem = metrics.membership_config.membership();
                let voters: Vec<NodeId> = mem.voter_ids().collect();
                let learners: Vec<NodeId> = mem.non_write_voter_ids().collect();
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                let mut telemetry: Vec<NodeTelemetry> =
                    self.telemetry.read().await.values().cloned().collect();
                telemetry.sort_by_key(|t| t.node_id);
                LocalResponse::Status(ClusterStatus {
                    node_id: self.cfg.node_id,
                    node_name: self.cfg.node_name.clone(),
                    cluster_id: self.cfg.cluster_id,
                    ctrl_addr: self.actual_addr.to_string(),
                    cas_addr: self.cas_addr.to_string(),
                    http_addr: Some(self.http_addr.to_string()),
                    raft_state: format!("{:?}", metrics.state),
                    leader_id: metrics.current_leader,
                    current_term: metrics.current_term,
                    last_applied_index: metrics.last_applied.map(|l| l.index),
                    rev_epoch: self.current_rev_epoch(),
                    voters,
                    learners,
                    nodes,
                    telemetry,
                    rss_kib: current_rss_kib(),
                })
            }
            LocalRequest::MintJoinToken { role, ttl_secs } => {
                if !self.cfg.has_ca {
                    return LocalResponse::Error(
                        "run 'cluster token' on the node holding the Cluster CA".into(),
                    );
                }
                let leader_addr = self.actual_addr.to_string();
                let tok = generate_join_token(self.cfg.cluster_id, &leader_addr);
                let expires_at_ms = now_unix_ms().saturating_add(ttl_secs.max(10) * 1_000);
                let cmd = MetaCommand::CreateEnrollmentToken(EnrollmentTokenRecord {
                    token_hash: tok.token_hash,
                    role,
                    expires_at_ms,
                    used_by: None,
                });
                match self.write_or_forward(cmd).await {
                    Ok(_) => LocalResponse::JoinToken {
                        token: tok.raw,
                        cluster_id: self.cfg.cluster_id,
                        leader_addr,
                        role,
                        expires_at_ms,
                    },
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::PromoteVoter { node_id } => {
                match self.meta.promote_voter(node_id).await {
                    Ok(()) => LocalResponse::Ok,
                    Err(e) => LocalResponse::Error(e.to_string()),
                }
            }
            LocalRequest::CreateTenant {
                name,
                quota_vram_mib,
                quota_storage_gib,
                priority_weight,
            } => {
                let record = TenantRecord {
                    id: TenantId::new(),
                    name,
                    quota_vram_mib,
                    quota_storage_gib,
                    priority_weight,
                    created_at_ms: now_unix_ms(),
                };
                match self
                    .write_or_forward(MetaCommand::UpsertTenant(record))
                    .await
                {
                    Ok(MetaResponse::Tenant(t)) => LocalResponse::Tenant(t),
                    Ok(other) => LocalResponse::Error(format!("unexpected response: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::ListTenants => match self.meta.reader().list_tenants() {
                Ok(list) => LocalResponse::Tenants(list),
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::CreateJob {
                tenant_id,
                title,
                prompt,
                channel,
            } => {
                let cmd = MetaCommand::CreateJob {
                    id: JobId::new(),
                    tenant_id,
                    title,
                    prompt,
                    channel,
                    ts_ms: now_unix_ms(),
                };
                match self.write_or_forward(cmd).await {
                    Ok(MetaResponse::Job(job)) => LocalResponse::Job(job),
                    Ok(MetaResponse::Error(e)) => LocalResponse::Error(e),
                    Ok(other) => LocalResponse::Error(format!("unexpected response: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::AmendJob {
                job_id,
                text,
                channel,
            } => {
                let cmd = MetaCommand::AppendJobEvent {
                    job_id,
                    kind: JobEventKind::Amended { text, channel },
                    ts_ms: now_unix_ms(),
                };
                match self.write_or_forward(cmd).await {
                    Ok(MetaResponse::Job(job)) => LocalResponse::Job(job),
                    Ok(MetaResponse::Error(e)) => LocalResponse::Error(e),
                    Ok(other) => LocalResponse::Error(format!("unexpected response: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::GetJob { job_id } => match self.meta.reader().get_job(job_id) {
                Ok(Some(job)) => LocalResponse::Job(job),
                Ok(None) => LocalResponse::Error(format!("job {job_id} not found")),
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::ListJobs { tenant_id } => match self.meta.reader().list_jobs(tenant_id) {
                Ok(jobs) => LocalResponse::Jobs(jobs),
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::CancelJob { job_id, reason } => {
                let cmd = MetaCommand::AppendJobEvent {
                    job_id,
                    kind: JobEventKind::Finished {
                        status: JobStatus::Cancelled,
                        reason,
                    },
                    ts_ms: now_unix_ms(),
                };
                match self.write_or_forward(cmd).await {
                    Ok(MetaResponse::Job(job)) => LocalResponse::Job(job),
                    Ok(MetaResponse::Error(e)) => LocalResponse::Error(e),
                    Ok(other) => LocalResponse::Error(format!("unexpected response: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::RevokeEpoch { reason } => {
                let cmd = MetaCommand::BumpRevocationEpoch {
                    reason,
                    ts_ms: now_unix_ms(),
                };
                match self.write_or_forward(cmd).await {
                    Ok(MetaResponse::RevocationEpoch(ep)) => {
                        self.broadcast_revocation(ep).await;
                        LocalResponse::Revoked { rev_epoch: ep }
                    }
                    Ok(other) => LocalResponse::Error(format!("unexpected response: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }

            // --- M1.2 Fabric ---
            LocalRequest::FabricPlan => {
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                LocalResponse::FabricPlan(plan_usb4_fabric(&nodes))
            }
            LocalRequest::FabricTune {
                iface,
                irq_cpus,
                peer_os,
                gpu_mem_limit_pct,
                apply,
            } => {
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                let forward = nodes.len() >= 3;
                let detected_peer_os = peer_os.or_else(|| {
                    if self
                        .all_peer_nodes()
                        .iter()
                        .any(|n| n.profile.os == OsKind::MacOs)
                    {
                        Some(OsKind::MacOs)
                    } else {
                        Some(OsKind::TarskiLinux)
                    }
                });
                let interrupts = std::fs::read_to_string("/proc/interrupts").unwrap_or_default();
                let commands = build_linux_tune_commands(
                    &iface,
                    &irq_cpus,
                    detected_peer_os,
                    gpu_mem_limit_pct,
                    forward,
                    &interrupts,
                );
                let mut applied = false;
                if apply {
                    if !cfg!(target_os = "linux") {
                        return LocalResponse::Error(
                            "--apply Linux USB4 tuning is only supported on Linux nodes".into(),
                        );
                    }
                    for c in &commands {
                        let shell_cmd = c.split("  #").next().unwrap_or(c);
                        let status = std::process::Command::new("sh")
                            .args(["-c", shell_cmd])
                            .status();
                        match status {
                            Ok(s) if s.success() => {}
                            Ok(s) => {
                                return LocalResponse::Error(format!(
                                    "tuning command exited {s}: {shell_cmd}"
                                ));
                            }
                            Err(e) => return LocalResponse::Error(e.to_string()),
                        }
                    }
                    applied = true;
                }
                LocalResponse::FabricTuneResult { commands, applied }
            }

            // --- M1.3 CAS ---
            LocalRequest::CasImport { path, slug } => {
                let cas = self.cas.clone();
                let src = PathBuf::from(&path);
                let orig = slug.clone();
                let imported = tokio::task::spawn_blocking(move || cas.import_blob(&src, orig))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r.map_err(|e| e.to_string()));
                let (manifest, _method) = match imported {
                    Ok(pair) => pair,
                    Err(e) => return LocalResponse::Error(e),
                };

                if let Some(ref s) = slug {
                    if let Err(e) = self.cas.materialize_model_slug(s, manifest.manifest_digest) {
                        return LocalResponse::Error(format!("model materialize failed: {e}"));
                    }
                    let model_rec = ModelRecord {
                        slug: s.clone(),
                        manifest_digest: manifest.manifest_digest,
                        total_bytes: manifest.total_bytes,
                        chunk_count: manifest.chunks.len() as u32,
                        created_at_ms: now_unix_ms(),
                    };
                    if let Err(e) = self
                        .write_or_forward(MetaCommand::RegisterModel(model_rec))
                        .await
                    {
                        return LocalResponse::Error(e);
                    }
                }

                LocalResponse::CasImported(CasBlobInfo {
                    manifest_digest: manifest.manifest_digest,
                    slug: slug.or(manifest.original_name),
                    total_bytes: manifest.total_bytes,
                    chunk_count: manifest.chunks.len() as u32,
                    local_present: true,
                    holders: vec![self.cfg.node_id],
                })
            }
            LocalRequest::CasList => match self.handle_cas_list().await {
                Ok(list) => LocalResponse::CasBlobs(list),
                Err(e) => LocalResponse::Error(e),
            },
            LocalRequest::CasPull {
                target,
                from_node,
                materialize_path,
            } => match self
                .handle_cas_pull(&target, from_node, materialize_path)
                .await
            {
                Ok(res) => LocalResponse::CasPulled(res),
                Err(e) => LocalResponse::Error(e),
            },

            // --- M1.4 CoW Workspaces ---
            LocalRequest::WsCreate {
                tenant_id,
                name,
                from_dir,
            } => {
                let ws_id = WorkspaceId::new();
                let ws_eng = self.ws.clone();
                let from_path = from_dir.as_ref().map(PathBuf::from);
                let create_res = tokio::task::spawn_blocking(move || {
                    ws_eng.create_workspace(tenant_id, ws_id, from_path.as_deref())
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r.map_err(|e| e.to_string()));
                if let Err(e) = create_res {
                    return LocalResponse::Error(e);
                }

                let now = now_unix_ms();
                let mut rec = WorkspaceRecord {
                    id: ws_id,
                    tenant_id,
                    name,
                    parent_workspace_id: None,
                    head_snap_id: None,
                    origin_node: self.cfg.node_id,
                    created_at_ms: now,
                    updated_at_ms: now,
                };
                if let Err(e) = self
                    .write_or_forward(MetaCommand::UpsertWorkspace(rec.clone()))
                    .await
                {
                    return LocalResponse::Error(e);
                }
                if from_dir.is_some() {
                    match self.snapshot_ws_internal(&rec, "init".into()).await {
                        Ok((snap, _)) => rec.head_snap_id = Some(snap.snap_id),
                        Err(e) => return LocalResponse::Error(e),
                    }
                }
                LocalResponse::Workspace(rec)
            }
            LocalRequest::WsList { tenant_id } => {
                match self.meta.reader().list_workspaces(tenant_id) {
                    Ok(list) => LocalResponse::Workspaces(list),
                    Err(e) => LocalResponse::Error(e.to_string()),
                }
            }
            LocalRequest::WsPath { ws_id } => match self.meta.reader().get_workspace(ws_id) {
                Ok(Some(ws)) => {
                    let p = self.ws.live_dir(ws.tenant_id, ws.id);
                    LocalResponse::WorkspacePath(p.display().to_string())
                }
                Ok(None) => LocalResponse::Error(format!("workspace {ws_id} not found")),
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::WsSnapshot { ws_id, label } => {
                let ws = match self.meta.reader().get_workspace(ws_id) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        return LocalResponse::Error(format!("workspace {ws_id} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                match self.snapshot_ws_internal(&ws, label).await {
                    Ok((snap, _)) => LocalResponse::WorkspaceSnap(snap),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::WsListSnapshots { ws_id } => {
                match self.meta.reader().list_snapshots(ws_id) {
                    Ok(snaps) => LocalResponse::WorkspaceSnaps(snaps),
                    Err(e) => LocalResponse::Error(e.to_string()),
                }
            }
            LocalRequest::WsFork {
                ws_id,
                snap_id,
                new_name,
            } => {
                let src_ws = match self.meta.reader().get_workspace(ws_id) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        return LocalResponse::Error(format!("workspace {ws_id} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let chosen_snap = snap_id.or(src_ws.head_snap_id);
                let new_ws_id = WorkspaceId::new();
                let ws_eng = self.ws.clone();
                let tid = src_ws.tenant_id;
                let fork_res = tokio::task::spawn_blocking(move || {
                    ws_eng.fork_workspace(tid, ws_id, chosen_snap, new_ws_id)
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r.map_err(|e| e.to_string()));
                if let Err(e) = fork_res {
                    return LocalResponse::Error(e);
                }
                let now = now_unix_ms();
                let new_rec = WorkspaceRecord {
                    id: new_ws_id,
                    tenant_id: src_ws.tenant_id,
                    name: new_name,
                    parent_workspace_id: Some(ws_id),
                    head_snap_id: chosen_snap,
                    origin_node: self.cfg.node_id,
                    created_at_ms: now,
                    updated_at_ms: now,
                };
                match self
                    .write_or_forward(MetaCommand::UpsertWorkspace(new_rec.clone()))
                    .await
                {
                    Ok(MetaResponse::Workspace(w)) => LocalResponse::Workspace(w),
                    Ok(other) => LocalResponse::Error(format!("unexpected fork reply: {other:?}")),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::WsDiff {
                ws_id: _,
                snap_a,
                snap_b,
            } => {
                let sa = match self.meta.reader().get_snapshot(snap_a) {
                    Ok(Some(s)) => s,
                    Ok(None) => {
                        return LocalResponse::Error(format!("snapshot {snap_a} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let sb = match self.meta.reader().get_snapshot(snap_b) {
                    Ok(Some(s)) => s,
                    Ok(None) => {
                        return LocalResponse::Error(format!("snapshot {snap_b} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let ma = match self.fetch_ws_manifest_anywhere(sa.manifest_digest).await {
                    Ok(m) => m,
                    Err(e) => return LocalResponse::Error(e),
                };
                let mb = match self.fetch_ws_manifest_anywhere(sb.manifest_digest).await {
                    Ok(m) => m,
                    Err(e) => return LocalResponse::Error(e),
                };
                LocalResponse::WorkspaceDiff(diff_manifests(&ma, &mb))
            }
            LocalRequest::WsSync { ws_id, target_node } => {
                match self.sync_ws_to_peer(ws_id, target_node).await {
                    Ok(res) => LocalResponse::WorkspaceSynced(res),
                    Err(e) => LocalResponse::Error(e),
                }
            }
            LocalRequest::WsMerge { src_ws, dst_ws } => {
                let src = match self.meta.reader().get_workspace(src_ws) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        return LocalResponse::Error(format!("workspace {src_ws} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let dst = match self.meta.reader().get_workspace(dst_ws) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        return LocalResponse::Error(format!("workspace {dst_ws} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let Some(src_sid) = src.head_snap_id else {
                    return LocalResponse::Error("source workspace has no snapshot yet".into());
                };
                let Some(dst_sid) = dst.head_snap_id else {
                    return LocalResponse::Error(
                        "destination workspace has no snapshot yet".into(),
                    );
                };
                let lca_snap = find_lca_snapshot(src_sid, dst_sid, |id| {
                    self.meta.reader().get_snapshot(id).ok().flatten()
                });

                let src_snap = match self.meta.reader().get_snapshot(src_sid) {
                    Ok(Some(s)) => s,
                    _ => return LocalResponse::Error("source snapshot record missing".into()),
                };
                let dst_snap = match self.meta.reader().get_snapshot(dst_sid) {
                    Ok(Some(s)) => s,
                    _ => return LocalResponse::Error("destination snapshot record missing".into()),
                };
                let src_m = match self
                    .fetch_ws_manifest_anywhere(src_snap.manifest_digest)
                    .await
                {
                    Ok(m) => m,
                    Err(e) => return LocalResponse::Error(e),
                };
                let dst_m = match self
                    .fetch_ws_manifest_anywhere(dst_snap.manifest_digest)
                    .await
                {
                    Ok(m) => m,
                    Err(e) => return LocalResponse::Error(e),
                };
                let base_m = if let Some(lca_id) = lca_snap
                    && let Ok(Some(lca_rec)) = self.meta.reader().get_snapshot(lca_id)
                {
                    self.fetch_ws_manifest_anywhere(lca_rec.manifest_digest)
                        .await
                        .ok()
                } else {
                    None
                };

                let ws_eng = self.ws.clone();
                let cas = self.cas.clone();
                let tid = dst.tenant_id;
                let merge_out = tokio::task::spawn_blocking(move || {
                    ws_eng.apply_three_way_merge(base_m.as_ref(), &src_m, &dst_m, tid, dst_ws, &cas)
                })
                .await
                .map_err(|e| e.to_string())
                .and_then(|r| r.map_err(|e| e.to_string()));

                let (applied_files, conflicts) = match merge_out {
                    Ok(pair) => pair,
                    Err(e) => return LocalResponse::Error(e),
                };

                let merged_snap = if conflicts.is_empty() && !applied_files.is_empty() {
                    match self
                        .snapshot_ws_internal(&dst, format!("merge:{src_ws}"))
                        .await
                    {
                        Ok((s, _)) => Some(s.snap_id),
                        Err(e) => return LocalResponse::Error(e),
                    }
                } else {
                    None
                };

                LocalResponse::WorkspaceMerged(WorkspaceMergeResult {
                    src_ws,
                    dst_ws,
                    lca_snap,
                    merged_snap,
                    applied_files,
                    conflicts,
                })
            }
            LocalRequest::WsRollback { ws_id, snap_id } => {
                let mut ws = match self.meta.reader().get_workspace(ws_id) {
                    Ok(Some(w)) => w,
                    Ok(None) => {
                        return LocalResponse::Error(format!("workspace {ws_id} not found"));
                    }
                    Err(e) => return LocalResponse::Error(e.to_string()),
                };
                let ws_eng = self.ws.clone();
                let tid = ws.tenant_id;
                let rb = tokio::task::spawn_blocking(move || ws_eng.rollback(tid, ws_id, snap_id))
                    .await
                    .map_err(|e| e.to_string())
                    .and_then(|r| r.map_err(|e| e.to_string()));
                if let Err(e) = rb {
                    return LocalResponse::Error(e);
                }
                ws.head_snap_id = Some(snap_id);
                ws.updated_at_ms = now_unix_ms();
                match self
                    .write_or_forward(MetaCommand::UpsertWorkspace(ws))
                    .await
                {
                    Ok(MetaResponse::Workspace(w)) => LocalResponse::Workspace(w),
                    Ok(other) => {
                        LocalResponse::Error(format!("unexpected rollback reply: {other:?}"))
                    }
                    Err(e) => LocalResponse::Error(e),
                }
            }

            // --- Stage 2: Elastic Inference, Sandboxed Exec & Storm Scheduler ---
            LocalRequest::InferStartPool(spec) => match self.infer.start_pool(*spec).await {
                Ok(status) => {
                    let tiers = self.infer.active_tiers().await;
                    self.sched.set_active_infer_pools(&tiers);
                    self.sched
                        .sync_governor_for_inference(self.infer.has_distributed_pool().await);
                    LocalResponse::InferPool(status)
                }
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::InferStopPool { pool_id } => match self.infer.stop_pool(&pool_id).await {
                Ok(()) => {
                    let tiers = self.infer.active_tiers().await;
                    self.sched.set_active_infer_pools(&tiers);
                    self.sched
                        .sync_governor_for_inference(self.infer.has_distributed_pool().await);
                    LocalResponse::Ok
                }
                Err(e) => LocalResponse::Error(e.to_string()),
            },
            LocalRequest::InferListPools => {
                LocalResponse::InferPools(self.infer.list_pools().await)
            }
            LocalRequest::InferAsk(req) => match self.route_infer(&req).await {
                Ok(reply) => LocalResponse::InferReplied(Box::new(reply)),
                Err(e) => LocalResponse::Error(e),
            },
            LocalRequest::ExecRun { req, target_node } => {
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                let tel = self.telemetry.read().await.clone();
                let resources = req
                    .resources
                    .clone()
                    .unwrap_or_else(|| ResourceRequirements {
                        memory_mib: req.memory_max_mib,
                        ..ResourceRequirements::default()
                    });
                let decision = match self.sched.evaluate_exec_placement(
                    &nodes,
                    &tel,
                    req.priority,
                    req.sandbox,
                    &resources,
                    target_node,
                    Instant::now(),
                ) {
                    Ok(d) => d,
                    Err(e) => return LocalResponse::Error(format!("placement rejected: {e}")),
                };
                let chosen = decision.chosen_node;

                if chosen == self.cfg.node_id {
                    match self.execute_locally(&req).await {
                        Ok(res) => LocalResponse::ExecCompleted(Box::new(res)),
                        Err(e) => LocalResponse::Error(e),
                    }
                } else {
                    // Cross-node burst: automatically FastCDC-delta-sync CoW workspace to peer first!
                    if let Some(ws_id) = req.workspace_id
                        && let Err(e) = self.sync_ws_to_peer(ws_id, chosen).await
                    {
                        return LocalResponse::Error(format!(
                            "pre-exec workspace sync to {} failed: {e}",
                            chosen.short()
                        ));
                    }
                    let Some(peer_addr) = self.resolve_node_addr(chosen) else {
                        return LocalResponse::Error(format!(
                            "selected exec peer {} address unknown",
                            chosen.short()
                        ));
                    };
                    match self
                        .mesh
                        .call_peer(chosen, &peer_addr, PeerRpcRequest::RemoteExec(req))
                        .await
                    {
                        Ok(PeerRpcResponse::ExecCompleted(res)) => {
                            for m in &res.committed_outputs {
                                self.artifacts.register_manifest(m.clone());
                            }
                            LocalResponse::ExecCompleted(res)
                        }
                        Ok(PeerRpcResponse::Error(e)) => LocalResponse::Error(e),
                        Ok(other) => {
                            LocalResponse::Error(format!("unexpected remote exec reply: {other:?}"))
                        }
                        Err(e) => LocalResponse::Error(e.to_string()),
                    }
                }
            }
            LocalRequest::SchedStatus => {
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                let tel = self.telemetry.read().await.clone();
                LocalResponse::SchedSnapshot(self.sched.cluster_snapshot(&nodes, &tel))
            }
        }
    }
}

struct DeferredDaemonInferRouter {
    state: std::sync::OnceLock<std::sync::Weak<DaemonState>>,
}

impl ClusterInferRouter for DeferredDaemonInferRouter {
    fn route_infer<'a>(
        &'a self,
        req: &'a InferRequest,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<InferReply, String>> + Send + 'a>>
    {
        Box::pin(async move {
            let Some(st) = self.state.get().and_then(|w| w.upgrade()) else {
                return Err("daemon inference router not initialized".into());
            };
            st.route_infer(req).await
        })
    }
}

/// Live handle to a running `tarskid` instance (used both by the CLI binary and integration tests).
pub struct DaemonHandle {
    state: Arc<DaemonState>,
    cas_server: CasBulkServer,
    http_gateway: OpenAiGateway,
    socket_path: PathBuf,
    shutdown_tx: watch::Sender<bool>,
    tasks: Vec<tokio::task::JoinHandle<()>>,
}

impl DaemonHandle {
    /// Start `tarskid` from an initialized or enrolled `data_dir`.
    pub async fn start(
        data_dir: &Path,
        listen_override: Option<&str>,
    ) -> Result<Self, DaemonError> {
        Self::start_with_options(
            data_dir,
            DaemonOptions {
                listen_override: listen_override.map(ToString::to_string),
                ..DaemonOptions::default()
            },
        )
        .await
    }

    /// Start `tarskid` with explicit options, including opt-in `GuestSupervisorBackend` instances
    /// and a custom shared host lock path.
    pub async fn start_with_options(
        data_dir: &Path,
        opts: DaemonOptions,
    ) -> Result<Self, DaemonError> {
        let mut cfg = NodeConfig::load(data_dir)?;
        if let Some(ov) = opts.listen_override {
            cfg.listen_addr = ov;
        }
        let id_dir = NodeConfig::identity_dir(data_dir);
        let identity = NodeIdentity::load_from_dir(&id_dir)?;
        let (ca_pem, node_pem, cluster_id) = load_node_cert_bundle(&id_dir)?;
        if identity.node_id() != cfg.node_id || cluster_id != cfg.cluster_id {
            return Err(DaemonError::Other(
                "identity on disk does not match node.json".into(),
            ));
        }

        let bind_addr: SocketAddr = cfg
            .listen_addr
            .parse()
            .map_err(|e| DaemonError::AddrParse(cfg.listen_addr.clone(), e))?;
        let mesh = MeshTransport::bind(bind_addr, &ca_pem, &node_pem, identity.key_pem())?;
        let actual_addr = mesh.local_addr()?;

        let cas = CasStore::open(data_dir)?;
        let cas_client = CasBulkClient::new(&ca_pem, &node_pem, identity.key_pem())?;
        let ws = WorkspaceEngine::open(data_dir)?;
        let sched = StormScheduler::new(cfg.node_id, cfg.node_name.clone());
        let infer = InferenceManager::new(cas.models_dir().to_path_buf());
        let exec = ExecRunner::new(cfg.node_id, data_dir)?;

        // Probe opt-in guest supervisor backends before advertising profiles or Tier B readiness.
        let mut probed_backends: Vec<Arc<dyn GuestSupervisorBackend>> = Vec::new();
        for backend in opts.guest_backends {
            match backend.probe().await {
                Ok(()) => {
                    info!(
                        backend = backend.backend_name(),
                        profiles = backend.advertised_profiles().len(),
                        "registered probed GuestSupervisorBackend"
                    );
                    probed_backends.push(backend);
                }
                Err(reason) => {
                    warn!(
                        backend = backend.backend_name(),
                        reason = %reason,
                        "guest supervisor backend probe failed; not advertising its profiles"
                    );
                }
            }
        }

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

        // Start OpenAI-compatible HTTP gateway (prefer 127.0.0.1:8080 when ctrl is :7420, else ephemeral).
        let preferred_http: SocketAddr = if actual_addr.port() == 7420 {
            "127.0.0.1:8080".parse().unwrap()
        } else {
            SocketAddr::new(
                "127.0.0.1".parse().unwrap(),
                actual_addr.port().saturating_add(2),
            )
        };
        let gw_router = Arc::new(DeferredDaemonInferRouter {
            state: std::sync::OnceLock::new(),
        });
        let router_dyn: Arc<dyn ClusterInferRouter> = gw_router.clone();
        let http_gateway = match OpenAiGateway::start_with_router(
            preferred_http,
            infer.clone(),
            Some(router_dyn.clone()),
            shutdown_rx.clone(),
        )
        .await
        {
            Ok(gw) => gw,
            Err(_) => {
                OpenAiGateway::start_with_router(
                    "127.0.0.1:0".parse().unwrap(),
                    infer.clone(),
                    Some(router_dyn),
                    shutdown_rx.clone(),
                )
                .await?
            }
        };
        let http_addr = http_gateway.local_addr();

        // Bind dedicated TCP+TLS 1.3 `tarski-cas/1` bulk server on `ctrl_port + 1` (fallback `:0`).
        let preferred_cas_addr =
            SocketAddr::new(actual_addr.ip(), actual_addr.port().saturating_add(1));
        let cas_server = match CasBulkServer::start(
            preferred_cas_addr,
            &ca_pem,
            &node_pem,
            identity.key_pem(),
            cas.clone(),
            shutdown_rx.clone(),
        )
        .await
        {
            Ok(srv) => srv,
            Err(_) => {
                let ephemeral = SocketAddr::new(actual_addr.ip(), 0);
                CasBulkServer::start(
                    ephemeral,
                    &ca_pem,
                    &node_pem,
                    identity.key_pem(),
                    cas.clone(),
                    shutdown_rx.clone(),
                )
                .await?
            }
        };
        let cas_addr = cas_server.local_addr();

        let meta = MetaEngine::start(
            cfg.node_id,
            &NodeConfig::meta_dir(data_dir),
            Arc::new(mesh.clone()),
        )
        .await?;

        if cfg.bootstrap_single_node {
            let metrics = meta.metrics();
            let already_bootstrapped = metrics.last_log_index.is_some()
                || metrics
                    .membership_config
                    .membership()
                    .nodes()
                    .next()
                    .is_some();
            if !already_bootstrapped {
                let mut profile = NodeProfile::detect_local(cfg.role);
                profile.cow_fs = ws.backend_kind();
                let (boot_tiers, _, _) =
                    collect_capabilities(&exec, &probed_backends, 1, 2048, 1024);
                profile.sandbox_tiers = boot_tiers;
                let self_info = RaftNodeInfo {
                    node_id: cfg.node_id,
                    name: cfg.node_name.clone(),
                    ctrl_addr: actual_addr.to_string(),
                    raft_role: RaftRole::Voter,
                    profile,
                    joined_at_ms: now_unix_ms(),
                };
                meta.initialize_single_node(self_info).await?;
            }
            cfg.bootstrap_single_node = false;
            cfg.listen_addr = actual_addr.to_string();
            cfg.save(data_dir)?;
        }

        let initial_rev = meta.reader().rev_epoch().unwrap_or(1);
        let init_node_id = cfg.node_id;
        let mut initial_sample =
            tokio::task::spawn_blocking(move || collect_local_telemetry(init_node_id))
                .await
                .ok();
        let mut init_map = HashMap::new();
        let (init_cpus, init_mem, init_scratch, init_profiles) =
            if let Some(ref mut s) = initial_sample {
                let (tiers, profiles, services) = collect_capabilities(
                    &exec,
                    &probed_backends,
                    s.host_cpus,
                    s.mem_avail_mib,
                    s.scratch_avail_mib,
                );
                s.sandbox_tiers = tiers;
                s.guest_profiles = profiles.clone();
                s.services = services;
                sched.on_local_telemetry(s);
                s.reservations = sched.local_reservation_summary();
                let _ = sched.record_telemetry(s.clone(), Instant::now());
                let tuple = (
                    s.host_cpus.max(1),
                    s.mem_total_mib.max(2048),
                    s.scratch_avail_mib.max(1024),
                    profiles,
                );
                init_map.insert(init_node_id, s.clone());
                tuple
            } else {
                let (_, profiles, _) = collect_capabilities(&exec, &probed_backends, 1, 2048, 1024);
                (1, 2048, 1024, profiles)
            };

        let host_lock_path = resolve_host_lock_path(data_dir, opts.host_lock_path);
        let host_reservations = Arc::new(HostReservationTable::new(HostCapacityConfig {
            node_id: cfg.node_id,
            boot_id: local_boot_id().to_string(),
            host_cpus: init_cpus,
            allocatable_mem_mib: init_mem,
            allocatable_scratch_mib: init_scratch,
            profiles: init_profiles,
            lock_file_path: host_lock_path,
            draining: false,
        }));
        let artifacts = Arc::new(ArtifactRegistry::new());

        let state = Arc::new(DaemonState {
            data_dir: data_dir.to_path_buf(),
            cfg,
            actual_addr,
            cas_addr,
            http_addr,
            meta,
            mesh: mesh.clone(),
            cas,
            cas_client,
            ws,
            artifacts,
            sched,
            host_reservations,
            guest_backends: RwLock::new(probed_backends),
            infer,
            exec,
            telemetry: RwLock::new(init_map),
            cached_rev_epoch: AtomicU64::new(initial_rev),
        });

        let _ = gw_router.state.set(Arc::downgrade(&state));

        let peer_state = Arc::downgrade(&state);
        let peer_handler: PeerHandler = Arc::new(move |peer_id, req| {
            let weak = peer_state.clone();
            Box::pin(async move {
                match weak.upgrade() {
                    Some(st) => st.handle_peer_rpc(peer_id, req).await,
                    None => PeerRpcResponse::Error("daemon shutting down".into()),
                }
            })
        });

        let enroll_state = Arc::downgrade(&state);
        let enroll_handler: EnrollHandler = Arc::new(move |req| {
            let weak = enroll_state.clone();
            Box::pin(async move {
                match weak.upgrade() {
                    Some(st) => st.handle_enroll(req).await,
                    None => EnrollReply::Err("daemon shutting down".into()),
                }
            })
        });

        let quic_task = mesh.spawn_acceptor(peer_handler, enroll_handler, shutdown_rx.clone());

        // Background telemetry collector & gossip loop (every 2 s, strictly outside Raft).
        let tel_state = Arc::downgrade(&state);
        let mut tel_shutdown = shutdown_rx.clone();
        let tel_task = tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            loop {
                tokio::select! {
                    _ = tel_shutdown.changed() => {
                        if *tel_shutdown.borrow() {
                            break;
                        }
                    }
                    _ = interval.tick() => {
                        let Some(st) = tel_state.upgrade() else { break; };
                        st.refresh_and_gossip_telemetry().await;
                    }
                }
            }
        });

        let socket_path = NodeConfig::socket_path(data_dir);
        if socket_path.exists() {
            let _ = std::fs::remove_file(&socket_path);
        }
        let unix_listener = UnixListener::bind(&socket_path)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600));
        }

        let sock_state = Arc::downgrade(&state);
        let mut sock_shutdown = shutdown_rx.clone();
        let unix_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = sock_shutdown.changed() => {
                        if *sock_shutdown.borrow() {
                            break;
                        }
                    }
                    accepted = unix_listener.accept() => {
                        let Ok((mut stream, _)) = accepted else { break; };
                        let weak = sock_state.clone();
                        tokio::spawn(async move {
                            let Some(st) = weak.upgrade() else { return; };
                            let req: LocalRequest = match read_frame(&mut stream).await {
                                Ok(r) => r,
                                Err(_) => return,
                            };
                            let resp = st.handle_local_request(req).await;
                            let _ = write_frame(&mut stream, &resp).await;
                        });
                    }
                }
            }
        });

        info!(
            node = %state.cfg.node_id.short(),
            name = %state.cfg.node_name,
            cluster = %state.cfg.cluster_id.short(),
            ctrl = %actual_addr,
            cas = %cas_addr,
            http = %http_addr,
            cow = ?state.ws.backend_kind(),
            socket = %socket_path.display(),
            "tarskid started"
        );

        Ok(Self {
            state,
            cas_server,
            http_gateway,
            socket_path,
            shutdown_tx,
            tasks: vec![quic_task, tel_task, unix_task],
        })
    }

    pub fn node_id(&self) -> NodeId {
        self.state.cfg.node_id
    }

    pub fn cluster_id(&self) -> ClusterId {
        self.state.cfg.cluster_id
    }

    pub fn ctrl_addr(&self) -> SocketAddr {
        self.state.actual_addr
    }

    pub fn cas_addr(&self) -> SocketAddr {
        self.state.cas_addr
    }

    pub fn http_addr(&self) -> SocketAddr {
        self.state.http_addr
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn cached_rev_epoch(&self) -> u64 {
        self.state.current_rev_epoch()
    }

    pub fn meta(&self) -> &MetaEngine {
        &self.state.meta
    }

    /// Return the configured shared host exclusion lock path (`HostLockGuard` inode).
    pub fn host_lock_path(&self) -> PathBuf {
        self.state.host_reservations.lock_file_path()
    }

    /// Probe and register an opt-in `GuestSupervisorBackend` at runtime, propagating its profiles,
    /// services, and `SandboxTier::TierB` capability into reservations and live cluster gossip.
    pub async fn register_guest_backend(
        &self,
        backend: Arc<dyn GuestSupervisorBackend>,
    ) -> Result<Vec<GuestProfileSpec>, DaemonError> {
        backend.probe().await.map_err(|reason| {
            DaemonError::Other(format!(
                "guest supervisor '{}' probe failed: {reason}",
                backend.backend_name()
            ))
        })?;
        let profiles = backend.advertised_profiles();
        self.state.guest_backends.write().await.push(backend);
        self.state.refresh_and_gossip_telemetry().await;
        Ok(profiles)
    }

    /// Look up the full active reservation binding (tenant, node, boot, expiry, resources, attempt).
    pub fn active_reservation(&self, reservation_id: &str) -> Option<ActiveReservationSnapshot> {
        self.state
            .host_reservations
            .get_active(reservation_id, now_unix_ms())
    }

    /// Cancel an active guest reservation, awaiting confirmed teardown before releasing the lease
    /// and host lock.
    pub async fn cancel_reservation(
        &self,
        reservation_id: &str,
        attempt: &AttemptIdentity,
    ) -> Result<(), DaemonError> {
        let snap = self
            .state
            .host_reservations
            .get_active(reservation_id, now_unix_ms())
            .ok_or_else(|| {
                DaemonError::Other(format!("reservation '{reservation_id}' not active"))
            })?;
        if snap.receipt.attempt != *attempt {
            return Err(DaemonError::Other(format!(
                "reservation '{reservation_id}' attempt mismatch"
            )));
        }
        if let Some(ref prof) = snap.receipt.granted_profile
            && let Some(backend) = self.state.find_guest_backend_for_profile(prof).await
        {
            backend
                .cancel(reservation_id, attempt)
                .await
                .map_err(DaemonError::Exec)?;
        }
        self.state.host_reservations.release(reservation_id);
        self.state
            .sched
            .sync_external_reservations(&self.state.host_reservations.summary());
        Ok(())
    }

    /// Execute a local request directly (same path as `tarski` CLI over Unix socket).
    pub async fn local_call(&self, req: LocalRequest) -> LocalResponse {
        self.state.handle_local_request(req).await
    }

    /// Cleanly stop inference workers, OpenRaft, QUIC, CAS TCP server, HTTP gateway, and Unix socket.
    pub async fn shutdown(self) -> Result<(), DaemonError> {
        let Self {
            state,
            cas_server,
            http_gateway,
            socket_path,
            shutdown_tx,
            tasks,
        } = self;
        let _ = shutdown_tx.send(true);
        state.infer.shutdown_all().await;
        state.mesh.close_and_drain().await;
        cas_server.stop().await;
        http_gateway.stop().await;
        state.meta.shutdown().await?;
        for t in tasks {
            let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
        }
        let _ = std::fs::remove_file(&socket_path);
        drop(state);
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok(())
    }
}
