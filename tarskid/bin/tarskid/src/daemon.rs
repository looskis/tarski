use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use tarski_auth::ca::{
    DEFAULT_NODE_CERT_TTL_HOURS, create_node_csr, load_node_cert_bundle, save_node_cert_bundle,
};
use tarski_auth::token::hash_join_token;
use tarski_auth::{ClusterCa, NodeIdentity, generate_join_token, parse_join_token};
use tarski_meta::{MetaEngine, MetaError};
use tarski_net::{EnrollHandler, EnrollReply, MeshTransport, NetError, PeerHandler, enroll_with_leader};
use tarski_proto::{
    ClusterId, ClusterStatus, EnrollRequest, EnrollResponse, EnrollmentTokenRecord, JobEventKind,
    JobId, JobStatus, LocalRequest, LocalResponse, MetaCommand, MetaResponse, NodeId, NodeProfile,
    NodeRole, PeerRpcRequest, PeerRpcResponse, RaftNodeInfo, RaftRole, TenantId, TenantRecord,
    now_unix_ms, read_frame, write_frame,
};
use thiserror::Error;
use tokio::net::UnixListener;
use tokio::sync::watch;
use tracing::{info, warn};

use crate::config::NodeConfig;
use crate::rss::current_rss_kib;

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
    let req = EnrollRequest {
        token: raw_token.to_string(),
        node_id: identity.node_id(),
        node_name: node_name.to_string(),
        ctrl_addr: listen_addr.to_string(),
        csr_pem,
        profile: NodeProfile::detect_local(role),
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

struct DaemonState {
    data_dir: PathBuf,
    cfg: NodeConfig,
    actual_addr: SocketAddr,
    meta: MetaEngine,
    mesh: MeshTransport,
    cached_rev_epoch: AtomicU64,
}

impl DaemonState {
    fn sync_rev_epoch_from_store(&self) -> u64 {
        let store_epoch = self.meta.reader().rev_epoch().unwrap_or(1);
        self.cached_rev_epoch.fetch_max(store_epoch, Ordering::SeqCst);
        self.cached_rev_epoch.load(Ordering::SeqCst)
    }

    fn current_rev_epoch(&self) -> u64 {
        self.sync_rev_epoch_from_store()
    }

    /// Execute a Raft write locally if leader, otherwise forward over mTLS to the current leader.
    async fn write_or_forward(&self, cmd: MetaCommand) -> Result<MetaResponse, String> {
        match self.meta.write(cmd.clone()).await {
            Ok(resp) => Ok(resp),
            Err(MetaError::NotLeader(Some(leader_id))) => {
                let leader_addr = self
                    .resolve_node_addr(leader_id)
                    .ok_or_else(|| format!("leader {} address unknown", leader_id.short()))?;
                match self
                    .mesh
                    .call_peer(leader_id, &leader_addr, PeerRpcRequest::ForwardMetaWrite(cmd))
                    .await
                {
                    Ok(PeerRpcResponse::MetaWriteResult(res)) => res,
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

    /// Broadcast a newly committed revocation epoch to all peers concurrently (`< 100 ms` target).
    async fn broadcast_revocation(&self, rev_epoch: u64) {
        self.cached_rev_epoch.fetch_max(rev_epoch, Ordering::SeqCst);
        let nodes = self.meta.reader().list_nodes().unwrap_or_default();
        let mut tasks = Vec::new();
        for node in nodes {
            if node.node_id == self.cfg.node_id {
                continue;
            }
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

        // 1. Atomically consume the single-use enrollment token in Raft.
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

        // 2. Load Cluster CA, verify CSR proof-of-possession, and issue mTLS leaf cert.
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

        // 3. Add joining peer into OpenRaft as a non-blocking Learner first so this RPC returns
        //    immediately before the joining node starts listening.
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

        // 4. If enrolled as Voter, promote automatically once the peer starts listening and catches up.
        if matches!(assigned_role, RaftRole::Voter) {
            let state = self.clone();
            let peer_id = req.node_id;
            let peer_addr = req.ctrl_addr.clone();
            tokio::spawn(async move {
                for _ in 0..100 {
                    tokio::time::sleep(Duration::from_millis(150)).await;
                    if state
                        .mesh
                        .call_peer(
                            peer_id,
                            &peer_addr,
                            PeerRpcRequest::Ping {
                                from: state.cfg.node_id,
                            },
                        )
                        .await
                        .is_ok()
                    {
                        match state.meta.promote_voter(peer_id).await {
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

    async fn handle_local_request(&self, req: LocalRequest) -> LocalResponse {
        match req {
            LocalRequest::Status => {
                let metrics = self.meta.metrics();
                let mem = metrics.membership_config.membership();
                let voters: Vec<NodeId> = mem.voter_ids().collect();
                let learners: Vec<NodeId> = mem.non_write_voter_ids().collect();
                let nodes = self.meta.reader().list_nodes().unwrap_or_default();
                LocalResponse::Status(ClusterStatus {
                    node_id: self.cfg.node_id,
                    node_name: self.cfg.node_name.clone(),
                    cluster_id: self.cfg.cluster_id,
                    ctrl_addr: self.actual_addr.to_string(),
                    raft_state: format!("{:?}", metrics.state),
                    leader_id: metrics.current_leader,
                    current_term: metrics.current_term,
                    last_applied_index: metrics.last_applied.map(|l| l.index),
                    rev_epoch: self.current_rev_epoch(),
                    voters,
                    learners,
                    nodes,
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
            LocalRequest::PromoteVoter { node_id } => match self.meta.promote_voter(node_id).await {
                Ok(()) => LocalResponse::Ok,
                Err(e) => LocalResponse::Error(e.to_string()),
            },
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
                match self.write_or_forward(MetaCommand::UpsertTenant(record)).await {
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
        }
    }
}

/// Live handle to a running `tarskid` instance (used both by the CLI binary and integration tests).
pub struct DaemonHandle {
    state: Arc<DaemonState>,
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
        let mut cfg = NodeConfig::load(data_dir)?;
        if let Some(ov) = listen_override {
            cfg.listen_addr = ov.to_string();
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

        let meta = MetaEngine::start(
            cfg.node_id,
            &NodeConfig::meta_dir(data_dir),
            Arc::new(mesh.clone()),
        )
        .await?;

        // Bootstrap single-node Raft cluster once on first boot after `tarskid init`.
        if cfg.bootstrap_single_node {
            let metrics = meta.metrics();
            let already_bootstrapped = metrics.last_log_index.is_some()
                || metrics.membership_config.membership().nodes().next().is_some();
            if !already_bootstrapped {
                let self_info = RaftNodeInfo {
                    node_id: cfg.node_id,
                    name: cfg.node_name.clone(),
                    ctrl_addr: actual_addr.to_string(),
                    raft_role: RaftRole::Voter,
                    profile: NodeProfile::detect_local(cfg.role),
                    joined_at_ms: now_unix_ms(),
                };
                meta.initialize_single_node(self_info).await?;
            }
            cfg.bootstrap_single_node = false;
            cfg.listen_addr = actual_addr.to_string();
            cfg.save(data_dir)?;
        }

        let initial_rev = meta.reader().rev_epoch().unwrap_or(1);
        let state = Arc::new(DaemonState {
            data_dir: data_dir.to_path_buf(),
            cfg,
            actual_addr,
            meta,
            mesh: mesh.clone(),
            cached_rev_epoch: AtomicU64::new(initial_rev),
        });

        let (shutdown_tx, shutdown_rx) = watch::channel(false);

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

        // Bind local Unix domain socket for `tarski` CLI and Cockpit clients.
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
            addr = %actual_addr,
            socket = %socket_path.display(),
            "tarskid started"
        );

        Ok(Self {
            state,
            socket_path,
            shutdown_tx,
            tasks: vec![quic_task, unix_task],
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

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    pub fn cached_rev_epoch(&self) -> u64 {
        self.state.current_rev_epoch()
    }

    pub fn meta(&self) -> &MetaEngine {
        &self.state.meta
    }

    /// Execute a local request directly (same path as `tarski` CLI over Unix socket).
    pub async fn local_call(&self, req: LocalRequest) -> LocalResponse {
        self.state.handle_local_request(req).await
    }

    /// Cleanly stop OpenRaft, network listeners, and Unix socket so the UDP port is released
    /// deterministically before `shutdown()` returns.
    pub async fn shutdown(self) -> Result<(), DaemonError> {
        let Self {
            state,
            socket_path,
            shutdown_tx,
            tasks,
        } = self;
        let _ = shutdown_tx.send(true);
        // Close QUIC first so any in-flight Raft replication RPCs unblock immediately.
        state.mesh.close_and_drain().await;
        state.meta.shutdown().await?;
        for t in tasks {
            let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
        }
        let _ = std::fs::remove_file(&socket_path);
        drop(state);
        // Allow Quinn's UDP socket driver task to finish dropping the socket descriptor.
        tokio::time::sleep(Duration::from_millis(50)).await;
        Ok(())
    }
}
