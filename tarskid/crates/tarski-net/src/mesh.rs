use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use rustls::pki_types::CertificateDer;
use serde::{Deserialize, Serialize};
use tarski_auth::{
    build_quinn_client_config, build_quinn_enroll_client_config, build_quinn_server_config,
    extract_peer_node_id,
};
use tarski_meta::network::{BoxFuture, RaftRpcTransport};
use tarski_proto::{
    ALPN_CTRL, ALPN_ENROLL, ClusterId, EnrollRequest, EnrollResponse, NodeId, PeerRpcRequest,
    PeerRpcResponse, read_frame, write_frame,
};
use thiserror::Error;
use tokio::sync::{RwLock, watch};
use tracing::{debug, warn};

#[derive(Debug, Error)]
pub enum NetError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("auth error: {0}")]
    Auth(#[from] tarski_auth::AuthError),
    #[error("wire error: {0}")]
    Wire(#[from] tarski_proto::WireError),
    #[error("invalid socket address '{0}': {1}")]
    AddrParse(String, std::net::AddrParseError),
    #[error("quic connect error: {0}")]
    Connect(#[from] quinn::ConnectError),
    #[error("quic connection error: {0}")]
    Connection(#[from] quinn::ConnectionError),
    #[error("quic write error: {0}")]
    Write(#[from] quinn::WriteError),
    #[error("enrollment rejected: {0}")]
    EnrollRejected(String),
    #[error("unexpected rpc response: {0}")]
    UnexpectedResponse(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum EnrollReply {
    Ok(EnrollResponse),
    Err(String),
}

pub type PeerHandler = Arc<
    dyn Fn(NodeId, PeerRpcRequest) -> Pin<Box<dyn Future<Output = PeerRpcResponse> + Send>>
        + Send
        + Sync,
>;

pub type EnrollHandler =
    Arc<dyn Fn(EnrollRequest) -> Pin<Box<dyn Future<Output = EnrollReply> + Send>> + Send + Sync>;

/// Compute a bounded per-RPC deadline so control/heartbeat/Raft RPCs fail fast while
/// synchronous long-running `RemoteExec` and bulk `WsApplySync` calls get adequate headroom
/// for staging, execution, output capture, and confirmed guest teardown.
pub fn rpc_timeout_for(req: &PeerRpcRequest) -> std::time::Duration {
    use std::time::Duration;
    match req {
        PeerRpcRequest::Ping { .. }
        | PeerRpcRequest::TelemetryGossip(_)
        | PeerRpcRequest::RevokeBroadcast { .. }
        | PeerRpcRequest::RaftAppendEntries(_)
        | PeerRpcRequest::RaftVote(_)
        | PeerRpcRequest::RaftPreVote(_) => Duration::from_secs(3),
        PeerRpcRequest::ForwardMetaWrite(_)
        | PeerRpcRequest::CasStatDigests { .. }
        | PeerRpcRequest::CasGetManifest { .. }
        | PeerRpcRequest::WsGetManifest { .. }
        | PeerRpcRequest::ArtifactGetManifest { .. } => Duration::from_secs(10),
        PeerRpcRequest::RaftInstallSnapshot(_) => Duration::from_secs(30),
        PeerRpcRequest::WsApplySync(sync_req) => {
            // 120s base + 1s per 4 MiB of workspace payload, clamped to 120s..=900s.
            let extra = sync_req.manifest.total_bytes / (4 * 1024 * 1024);
            Duration::from_secs(120u64.saturating_add(extra).clamp(120, 900))
        }
        PeerRpcRequest::RemoteExec(exec_req) => {
            // Requested execution timeout (1..=3600s) + 300s headroom for input staging,
            // output capture/CAS chunking, and confirmed guest teardown.
            let exec_secs = exec_req.timeout_secs.clamp(1, 3600);
            Duration::from_secs(exec_secs.saturating_add(300))
        }
        PeerRpcRequest::RemoteInfer(_) => Duration::from_secs(300),
    }
}

/// Authenticated QUIC mTLS 1.3 control mesh (`tarski-ctrl/1`) + pinned enrollment (`tarski-enroll/1`).
#[derive(Clone)]
pub struct MeshTransport {
    endpoint: quinn::Endpoint,
    peers: Arc<RwLock<HashMap<NodeId, quinn::Connection>>>,
    closed: Arc<AtomicBool>,
}

impl MeshTransport {
    pub fn bind(
        bind_addr: SocketAddr,
        ca_cert_pem: &str,
        node_cert_pem: &str,
        node_key_pem: &str,
    ) -> Result<Self, NetError> {
        let server_cfg = build_quinn_server_config(ca_cert_pem, node_cert_pem, node_key_pem)?;
        let client_cfg = build_quinn_client_config(ca_cert_pem, node_cert_pem, node_key_pem)?;
        let mut endpoint = quinn::Endpoint::server(server_cfg, bind_addr)?;
        endpoint.set_default_client_config(client_cfg);
        Ok(Self {
            endpoint,
            peers: Arc::new(RwLock::new(HashMap::new())),
            closed: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.endpoint.local_addr()?)
    }

    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.endpoint.close(0u32.into(), b"shutdown");
    }

    /// Close all active connections, flush `CONNECTION_CLOSE`, and immediately release the bound
    /// listen port so in-process restarts do not collide with Quinn's RFC 9000 draining timer.
    pub async fn close_and_drain(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.peers.write().await.clear();
        self.endpoint.close(0u32.into(), b"shutdown");
        let _ = tokio::time::timeout(
            std::time::Duration::from_millis(50),
            self.endpoint.wait_idle(),
        )
        .await;
        // Rebind twice onto ephemeral sockets: `quinn::Endpoint::rebind` moves the previous socket
        // into `inner.prev_socket`, so a second `rebind` displaces and drops the original UDP FD.
        let dummy_bind = match self.endpoint.local_addr() {
            Ok(a) if a.is_ipv6() => "[::1]:0",
            _ => "127.0.0.1:0",
        };
        for _ in 0..2 {
            if let Ok(dummy) = std::net::UdpSocket::bind(dummy_bind) {
                let _ = self.endpoint.rebind(dummy);
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }

    async fn get_or_connect(
        &self,
        target: NodeId,
        addr: &str,
    ) -> Result<quinn::Connection, NetError> {
        {
            let guard = self.peers.read().await;
            if let Some(conn) = guard.get(&target)
                && conn.close_reason().is_none()
            {
                return Ok(conn.clone());
            }
        }

        let sock_addr: SocketAddr = addr
            .parse()
            .map_err(|e| NetError::AddrParse(addr.to_string(), e))?;
        // Verify the remote server's TLS certificate specifically owns `target`'s NodeId SAN.
        let sni = target.san_dns_name();
        let conn = self.endpoint.connect(sock_addr, &sni)?.await?;
        let mut guard = self.peers.write().await;
        guard.insert(target, conn.clone());
        Ok(conn)
    }

    /// Execute a single authenticated request-response RPC over a QUIC bidirectional stream
    /// using the per-RPC bounded deadline from `rpc_timeout_for`.
    pub async fn call_peer(
        &self,
        target: NodeId,
        addr: &str,
        req: PeerRpcRequest,
    ) -> Result<PeerRpcResponse, NetError> {
        let timeout = rpc_timeout_for(&req);
        self.call_peer_with_timeout(target, addr, req, timeout)
            .await
    }

    /// Execute a single authenticated request-response RPC with an explicit bounded deadline.
    /// Connection setup and request framing fail fast (`<= min(timeout, 10s)`), while reading the
    /// response honors the full `timeout` (keeping QUIC alive via 2s transport keep-alives).
    pub async fn call_peer_with_timeout(
        &self,
        target: NodeId,
        addr: &str,
        req: PeerRpcRequest,
        timeout: std::time::Duration,
    ) -> Result<PeerRpcResponse, NetError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(NetError::UnexpectedResponse("mesh transport closed".into()));
        }
        let deadline = tokio::time::Instant::now() + timeout;
        let connect_budget = timeout.min(std::time::Duration::from_secs(10));

        let mut recv = tokio::time::timeout(connect_budget, async {
            let conn = self.get_or_connect(target, addr).await?;
            let open_res = conn.open_bi().await;
            let (mut send, recv) = match open_res {
                Ok(pair) => pair,
                Err(_) => {
                    // Connection became stale between check and open_bi; reconnect once.
                    self.peers.write().await.remove(&target);
                    let fresh = self.get_or_connect(target, addr).await?;
                    fresh.open_bi().await?
                }
            };
            write_frame(&mut send, &req).await?;
            let _ = send.finish();
            Ok::<_, NetError>(recv)
        })
        .await
        .map_err(|_| {
            NetError::UnexpectedResponse(format!(
                "peer rpc connect/send timed out after {}s",
                connect_budget.as_secs()
            ))
        })??;

        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        tokio::time::timeout(remaining, async {
            let resp: PeerRpcResponse = read_frame(&mut recv).await?;
            Ok(resp)
        })
        .await
        .map_err(|_| {
            NetError::UnexpectedResponse(format!("peer rpc timed out after {}s", timeout.as_secs()))
        })?
    }

    /// Spawn the inbound QUIC acceptor serving both `tarski-ctrl/1` (strict mTLS) and
    /// `tarski-enroll/1` (single-use enrollment token).
    pub fn spawn_acceptor(
        &self,
        peer_handler: PeerHandler,
        enroll_handler: EnrollHandler,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> tokio::task::JoinHandle<()> {
        let endpoint = self.endpoint.clone();
        tokio::spawn(async move {
            let mut conns = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    incoming = endpoint.accept() => {
                        let Some(incoming) = incoming else { break; };
                        let peer_h = peer_handler.clone();
                        let enroll_h = enroll_handler.clone();
                        let conn_shutdown = shutdown_rx.clone();
                        conns.spawn(async move {
                            let conn = match incoming.await {
                                Ok(c) => c,
                                Err(e) => {
                                    debug!("quic handshake failed: {e}");
                                    return;
                                }
                            };
                            let alpn = conn
                                .handshake_data()
                                .and_then(|h| h.downcast::<quinn::crypto::rustls::HandshakeData>().ok())
                                .and_then(|h| h.protocol);

                            match alpn.as_deref() {
                                Some(ALPN_CTRL) => handle_ctrl_conn(conn, peer_h, conn_shutdown).await,
                                Some(ALPN_ENROLL) => handle_enroll_conn(conn, enroll_h).await,
                                other => {
                                    warn!("closing connection with unexpected ALPN: {:?}", other);
                                    conn.close(2u32.into(), b"unsupported ALPN");
                                }
                            }
                        });
                    }
                }
            }
            // Abort and reap all connection tasks before returning so no handler/Endpoint clones leak.
            conns.abort_all();
            while conns.join_next().await.is_some() {}
        })
    }
}

async fn handle_ctrl_conn(
    conn: quinn::Connection,
    handler: PeerHandler,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    // Strictly require a Cluster CA-verified client certificate with a valid NodeId SAN.
    let peer_node_id = conn
        .peer_identity()
        .and_then(|id| id.downcast::<Vec<CertificateDer<'static>>>().ok())
        .and_then(|certs| certs.first().cloned())
        .and_then(|leaf| extract_peer_node_id(leaf.as_ref()).ok());

    let Some(peer_id) = peer_node_id else {
        warn!(
            remote = %conn.remote_address(),
            "rejecting unauthenticated tarski-ctrl/1 connection"
        );
        conn.close(1u32.into(), b"mTLS client certificate required");
        return;
    };

    loop {
        tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    conn.close(0u32.into(), b"shutdown");
                    break;
                }
            }
            stream = conn.accept_bi() => {
                match stream {
                    Ok((mut send, mut recv)) => {
                        let h = handler.clone();
                        tokio::spawn(async move {
                            let req: PeerRpcRequest = match read_frame(&mut recv).await {
                                Ok(r) => r,
                                Err(e) => {
                                    debug!(peer = %peer_id.short(), "ctrl read error: {e}");
                                    return;
                                }
                            };
                            let resp = h(peer_id, req).await;
                            if let Err(e) = write_frame(&mut send, &resp).await {
                                debug!(peer = %peer_id.short(), "ctrl write error: {e}");
                            }
                            let _ = send.finish();
                        });
                    }
                    Err(_) => break,
                }
            }
        }
    }
}

async fn handle_enroll_conn(conn: quinn::Connection, handler: EnrollHandler) {
    if let Ok((mut send, mut recv)) = conn.accept_bi().await {
        let reply = match read_frame::<_, EnrollRequest>(&mut recv).await {
            Ok(req) => handler(req).await,
            Err(e) => EnrollReply::Err(format!("malformed enrollment request: {e}")),
        };
        let _ = write_frame(&mut send, &reply).await;
        let _ = send.finish();
    }
    // Give the peer a brief moment to read the reply before closing the enrollment connection.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    conn.close(0u32.into(), b"enrollment complete");
}

impl RaftRpcTransport for MeshTransport {
    fn send_append_entries<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            match self
                .call_peer(target, addr, PeerRpcRequest::RaftAppendEntries(payload))
                .await
            {
                Ok(PeerRpcResponse::RaftReply(bytes)) => Ok(bytes),
                Ok(PeerRpcResponse::Error(e)) => Err(e),
                Ok(other) => Err(format!("unexpected raft append reply: {other:?}")),
                Err(e) => Err(e.to_string()),
            }
        })
    }

    fn send_vote<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            match self
                .call_peer(target, addr, PeerRpcRequest::RaftVote(payload))
                .await
            {
                Ok(PeerRpcResponse::RaftReply(bytes)) => Ok(bytes),
                Ok(PeerRpcResponse::Error(e)) => Err(e),
                Ok(other) => Err(format!("unexpected raft vote reply: {other:?}")),
                Err(e) => Err(e.to_string()),
            }
        })
    }

    fn send_pre_vote<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            match self
                .call_peer(target, addr, PeerRpcRequest::RaftPreVote(payload))
                .await
            {
                Ok(PeerRpcResponse::RaftReply(bytes)) => Ok(bytes),
                Ok(PeerRpcResponse::Error(e)) => Err(e),
                Ok(other) => Err(format!("unexpected raft pre_vote reply: {other:?}")),
                Err(e) => Err(e.to_string()),
            }
        })
    }

    fn send_install_snapshot<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
        Box::pin(async move {
            match self
                .call_peer(target, addr, PeerRpcRequest::RaftInstallSnapshot(payload))
                .await
            {
                Ok(PeerRpcResponse::RaftReply(bytes)) => Ok(bytes),
                Ok(PeerRpcResponse::Error(e)) => Err(e),
                Ok(other) => Err(format!("unexpected raft snapshot reply: {other:?}")),
                Err(e) => Err(e.to_string()),
            }
        })
    }
}

/// Enroll a brand-new node against `leader_addr` using `tarski-enroll/1`, cryptographically
/// pinning the server's Cluster Root CA DER against `expected_cluster_id`.
pub async fn enroll_with_leader(
    leader_addr: &str,
    expected_cluster_id: ClusterId,
    req: EnrollRequest,
) -> Result<EnrollResponse, NetError> {
    let sock_addr: SocketAddr = leader_addr
        .parse()
        .map_err(|e| NetError::AddrParse(leader_addr.to_string(), e))?;
    let bind_addr: SocketAddr = if sock_addr.is_ipv6() {
        "[::]:0".parse().unwrap()
    } else {
        "0.0.0.0:0".parse().unwrap()
    };
    let client_ep = quinn::Endpoint::client(bind_addr)?;
    let enroll_cfg = build_quinn_enroll_client_config(expected_cluster_id)?;
    let sni = sock_addr.ip().to_string();
    let conn = client_ep.connect_with(enroll_cfg, sock_addr, &sni)?.await?;

    let (mut send, mut recv) = conn.open_bi().await?;
    write_frame(&mut send, &req).await?;
    let _ = send.finish();
    let reply: EnrollReply = read_frame(&mut recv).await?;
    conn.close(0u32.into(), b"done");
    client_ep.wait_idle().await;

    match reply {
        EnrollReply::Ok(resp) => Ok(resp),
        EnrollReply::Err(msg) => Err(NetError::EnrollRejected(msg)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tarski_proto::{
        Digest, EXEC_CONTRACT_VERSION, ExecRequest, PriorityClass, SandboxTier, SnapId, TenantId,
        WorkspaceId, WorkspaceManifest, WorkspaceRecord, WorkspaceSnapRecord, WsApplySyncRequest,
    };

    #[test]
    fn rpc_timeouts_separate_short_control_from_long_exec_and_sync() {
        let nid = NodeId::from_bytes([1; 32]);
        assert_eq!(
            rpc_timeout_for(&PeerRpcRequest::Ping { from: nid }),
            Duration::from_secs(3)
        );
        assert_eq!(
            rpc_timeout_for(&PeerRpcRequest::RaftAppendEntries(Vec::new())),
            Duration::from_secs(3)
        );

        let exec_req = ExecRequest {
            contract_version: EXEC_CONTRACT_VERSION,
            tenant_id: TenantId::new(),
            job_id: None,
            attempt: None,
            workspace_id: None,
            command: vec!["/bin/true".into()],
            sandbox: SandboxTier::TierB,
            priority: PriorityClass::P1ForegroundAgent,
            resources: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
            egress_allow: Vec::new(),
            timeout_secs: 900,
            memory_max_mib: 10_240,
            env: Vec::new(),
        };
        assert_eq!(
            rpc_timeout_for(&PeerRpcRequest::RemoteExec(Box::new(exec_req))),
            Duration::from_secs(1200)
        );

        let sync_req = WsApplySyncRequest {
            workspace: WorkspaceRecord {
                id: WorkspaceId::new(),
                tenant_id: TenantId::new(),
                name: "w".into(),
                parent_workspace_id: None,
                head_snap_id: None,
                origin_node: nid,
                created_at_ms: 0,
                updated_at_ms: 0,
            },
            snap: WorkspaceSnapRecord {
                snap_id: SnapId::new(),
                workspace_id: WorkspaceId::new(),
                parent_snap_id: None,
                manifest_digest: Digest::hash(b"m"),
                label: "l".into(),
                file_count: 1,
                total_bytes: 512 * 1024 * 1024,
                origin_node: nid,
                created_at_ms: 0,
            },
            manifest: WorkspaceManifest {
                manifest_digest: Digest::hash(b"m"),
                files: Vec::new(),
                total_bytes: 512 * 1024 * 1024,
            },
            source_node: nid,
            source_cas_addr: "127.0.0.1:7421".into(),
        };
        assert_eq!(
            rpc_timeout_for(&PeerRpcRequest::WsApplySync(Box::new(sync_req))),
            Duration::from_secs(248)
        );
    }
}
