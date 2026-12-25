use std::net::UdpSocket;
use std::time::{Duration, Instant};

use tarski_auth::ca::DEFAULT_NODE_CERT_TTL_HOURS;
use tarski_auth::{ClusterCa, NodeIdentity};
use tarski_proto::{
    ChatMessage, ExecRequest, InferBackendKind, InferPoolSpec, InferRequest, InferTier, JobChannel,
    LocalRequest, LocalResponse, ModelArchProfile, NodeRole, PeerRpcRequest, PriorityClass,
    RaftRole, SandboxTier, read_frame, write_frame,
};
use tarskid::{DaemonHandle, init_cluster, join_cluster};
use tokio::net::UnixStream;

fn reserve_free_udp_addr() -> String {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.local_addr().unwrap().to_string()
}

async fn wait_until<F, Fut>(timeout: Duration, mut pred: F) -> bool
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = bool>,
{
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if pred().await {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    pred().await
}

#[tokio::test]
async fn two_node_mtls_enrollment_replication_and_restart_survival() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let dir_attacker = tempfile::tempdir().unwrap();

    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    // 1. Initialize and start Node 1 (bootstrap leader).
    init_cluster(dir1.path(), "m6-node-1", &addr1, NodeRole::Workstation).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    // 2. Mint single-use Voter join token on Node 1.
    let token = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };

    // 3. Enroll Node 2 using the pinned join token.
    let cfg2 = join_cluster(dir2.path(), "m6-node-2", &addr2, &token, NodeRole::Worker)
        .await
        .unwrap();
    assert_eq!(cfg2.cluster_id, d1.cluster_id());
    assert_eq!(cfg2.initial_raft_role, RaftRole::Voter);

    // 4. Reusing the single-use token from another node MUST be rejected!
    let replay_addr = reserve_free_udp_addr();
    let replay_res = join_cluster(
        dir_attacker.path(),
        "rogue-node",
        &replay_addr,
        &token,
        NodeRole::Worker,
    )
    .await;
    assert!(replay_res.is_err(), "single-use token replay must fail");

    // 5. Start Node 2 and wait for mTLS Raft replication & automatic Voter promotion.
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    let promoted = wait_until(Duration::from_secs(10), || async {
        match d1.local_call(LocalRequest::Status).await {
            LocalResponse::Status(s) => s.voters.len() == 2,
            _ => false,
        }
    })
    .await;
    assert!(promoted, "node 2 should be promoted to Raft Voter");
    assert_eq!(
        d2.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    // 6. Create tenant + voice job on Node 1, then amend it via Node 2 (write-forwarding over mTLS!).
    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "personal".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 200,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    let job = match d1
        .local_call(LocalRequest::CreateJob {
            tenant_id: tenant.id,
            title: "Nightly Swarm".into(),
            prompt: "Benchmark Dual-GPU Gemma 4 at conc=24".into(),
            channel: JobChannel::Voice,
        })
        .await
    {
        LocalResponse::Job(j) => j,
        other => panic!("expected Job, got {other:?}"),
    };

    // Wait for Node 2 to replicate the job creation before amending from Node 2.
    let replicated_create = wait_until(Duration::from_secs(5), || async {
        matches!(
            d2.local_call(LocalRequest::GetJob { job_id: job.id }).await,
            LocalResponse::Job(_)
        )
    })
    .await;
    assert!(replicated_create, "node 2 should replicate created job");

    // Submit amendment directly to Node 2 -> forwarded over mTLS to leader Node 1 -> replicated back.
    let amended = match d2
        .local_call(LocalRequest::AmendJob {
            job_id: job.id,
            text: "Include Btrfs error counter check".into(),
            channel: JobChannel::Text,
        })
        .await
    {
        LocalResponse::Job(j) => j,
        other => panic!("expected amended Job from follower forward, got {other:?}"),
    };
    assert_eq!(amended.events.len(), 2);

    // 7. Verify fast cluster-wide revocation epoch broadcast (< 100 ms target).
    let revoke_start = Instant::now();
    let new_epoch = match d1
        .local_call(LocalRequest::RevokeEpoch {
            reason: "mid-flight agent kill".into(),
        })
        .await
    {
        LocalResponse::Revoked { rev_epoch } => rev_epoch,
        other => panic!("expected Revoked, got {other:?}"),
    };
    assert_eq!(new_epoch, 2);
    let rev_propagated = wait_until(Duration::from_millis(500), || async {
        d2.cached_rev_epoch() >= 2
    })
    .await;
    assert!(rev_propagated, "revocation epoch must propagate to peer");
    let elapsed = revoke_start.elapsed();
    assert!(
        elapsed < Duration::from_millis(500),
        "revocation propagation too slow: {elapsed:?}"
    );

    // 8. Verify real Unix domain socket CLI path on Node 1 & inspect RSS.
    {
        let mut sock = UnixStream::connect(d1.socket_path()).await.unwrap();
        write_frame(&mut sock, &LocalRequest::Status).await.unwrap();
        let resp: LocalResponse = read_frame(&mut sock).await.unwrap();
        match resp {
            LocalResponse::Status(s) => {
                assert_eq!(s.voters.len(), 2);
                assert_eq!(s.rev_epoch, 2);
                if let Some(rss) = s.rss_kib {
                    assert!(
                        rss < 256 * 1024,
                        "sanity check: test binary RSS unexpectedly huge ({rss} KiB)"
                    );
                }
            }
            other => panic!("expected Status over unix socket, got {other:?}"),
        }
    }

    // 9. Cleanly shut down BOTH nodes and restart from the exact same data_dirs.
    let node1_id = d1.node_id();
    let node2_id = d2.node_id();
    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();

    let d1_re = DaemonHandle::start(dir1.path(), None).await.unwrap();
    let d2_re = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert_eq!(d1_re.node_id(), node1_id);
    assert_eq!(d2_re.node_id(), node2_id);

    let leader_after = d1_re.meta().wait_for_leader(Duration::from_secs(5)).await;
    assert!(
        leader_after.is_some(),
        "quorum must elect leader after full restart"
    );
    assert_eq!(
        d2_re.meta().wait_for_leader(Duration::from_secs(5)).await,
        leader_after
    );

    // Verify exact durable SQLite state survived on both restarted nodes.
    for d in [&d1_re, &d2_re] {
        assert_eq!(d.cached_rev_epoch(), 2);
        match d.local_call(LocalRequest::GetJob { job_id: job.id }).await {
            LocalResponse::Job(j) => {
                assert_eq!(j.title, "Nightly Swarm");
                assert_eq!(j.events.len(), 2);
            }
            other => panic!("expected persisted Job after restart, got {other:?}"),
        }
        match d.local_call(LocalRequest::ListTenants).await {
            LocalResponse::Tenants(ts) => {
                assert_eq!(ts.len(), 1);
                assert_eq!(ts[0].name, "personal");
            }
            other => panic!("expected persisted Tenants after restart, got {other:?}"),
        }
    }

    d2_re.shutdown().await.unwrap();
    d1_re.shutdown().await.unwrap();
}

#[tokio::test]
async fn learner_node_syncs_and_forwards_without_affecting_leader_quorum() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "m6-core", &addr1, NodeRole::Worker).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Learner,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };

    join_cluster(
        dir2.path(),
        "macbook-learner",
        &addr2,
        &tok,
        NodeRole::Workstation,
    )
    .await
    .unwrap();
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert_eq!(
        d2.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    // Learner creates tenant via write-forwarding to leader.
    let tenant = match d2
        .local_call(LocalRequest::CreateTenant {
            name: "team-a".into(),
            quota_vram_mib: 8192,
            quota_storage_gib: 50,
            priority_weight: 5,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected forwarded Tenant from learner, got {other:?}"),
    };

    let synced = wait_until(Duration::from_secs(5), || async {
        matches!(
            d2.local_call(LocalRequest::ListTenants).await,
            LocalResponse::Tenants(ref list) if list.iter().any(|t| t.id == tenant.id)
        )
    })
    .await;
    assert!(synced, "learner must receive replicated tenant");

    // Verify membership stays 1 voter + 1 learner.
    match d1.local_call(LocalRequest::Status).await {
        LocalResponse::Status(s) => {
            assert_eq!(s.voters.len(), 1);
            assert_eq!(s.learners.len(), 1);
        }
        other => panic!("expected Status, got {other:?}"),
    }

    // Learner disconnects (laptop sleeps) — single-voter leader MUST remain writable!
    d2.shutdown().await.unwrap();
    let post_sleep = d1
        .local_call(LocalRequest::CreateJob {
            tenant_id: tenant.id,
            title: "Background job while laptop asleep".into(),
            prompt: "Keep working".into(),
            channel: JobChannel::Cli,
        })
        .await;
    assert!(
        matches!(post_sleep, LocalResponse::Job(_)),
        "leader must continue committing writes when learner disconnects: {post_sleep:?}"
    );

    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn rogue_ca_client_is_rejected_on_ctrl_alpn() {
    let dir1 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    init_cluster(dir1.path(), "m6-node-1", &addr1, NodeRole::Worker).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();

    // Create a completely separate Cluster CA and try to connect to Node 1's ctrl port.
    let rogue_ca = ClusterCa::generate("rogue").unwrap();
    let rogue_id = NodeIdentity::generate().unwrap();
    let rogue_cert = rogue_ca
        .issue_for_identity(
            &rogue_id,
            &["127.0.0.1".into()],
            DEFAULT_NODE_CERT_TTL_HOURS,
        )
        .unwrap();
    let rogue_mesh = tarski_net::MeshTransport::bind(
        "127.0.0.1:0".parse().unwrap(),
        &rogue_cert.ca_cert_pem,
        &rogue_cert.node_cert_pem,
        rogue_id.key_pem(),
    )
    .unwrap();

    let res = rogue_mesh
        .call_peer(
            d1.node_id(),
            &d1.ctrl_addr().to_string(),
            PeerRpcRequest::Ping {
                from: rogue_id.node_id(),
            },
        )
        .await;
    assert!(
        res.is_err(),
        "peer from untrusted CA must be rejected by strict mTLS"
    );

    rogue_mesh.close();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn two_node_telemetry_cas_bulk_pull_and_cow_workspace_fastcdc_sync() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "mac-1", &addr1, NodeRole::Workstation).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let token = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "mac-2", &addr2, &token, NodeRole::Worker)
        .await
        .unwrap();
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert!(
        wait_until(Duration::from_secs(10), || async {
            matches!(
                d1.local_call(LocalRequest::Status).await,
                LocalResponse::Status(s) if s.voters.len() == 2 && s.telemetry.len() == 2
            )
        })
        .await,
        "both nodes must join quorum and exchange live telemetry before cross-node placement"
    );

    // 1. M1.2: Verify live physics telemetry gossip reaches both nodes + USB4 fabric plan works.
    let telemetry_synced = wait_until(Duration::from_secs(6), || async {
        match d1.local_call(LocalRequest::Status).await {
            LocalResponse::Status(s) => s.telemetry.len() == 2,
            _ => false,
        }
    })
    .await;
    assert!(
        telemetry_synced,
        "both nodes should exchange live telemetry"
    );

    match d1.local_call(LocalRequest::FabricPlan).await {
        LocalResponse::FabricPlan(plan) => {
            assert_eq!(plan.links.len(), 1);
            assert_eq!(plan.links[0].subnet, "10.42.0.0/30");
        }
        other => panic!("expected FabricPlan, got {other:?}"),
    }

    // 2. M1.3: Import a 10 MiB synthetic GGUF on Node 1, pull over mTLS TCP `tarski-cas/1` on Node 2.
    let gguf_src = dir1.path().join("gemma4-mini-test.gguf");
    let gguf_bytes: Vec<u8> = (0..(10 * 1024 * 1024))
        .map(|i| ((i * 17 + 3) % 251) as u8)
        .collect();
    std::fs::write(&gguf_src, &gguf_bytes).unwrap();

    let imported = match d1
        .local_call(LocalRequest::CasImport {
            path: gguf_src.display().to_string(),
            slug: Some("gemma4-test.gguf".into()),
        })
        .await
    {
        LocalResponse::CasImported(b) => b,
        other => panic!("expected CasImported, got {other:?}"),
    };
    assert_eq!(imported.chunk_count, 3);

    // Wait for Raft model slug replication on Node 2.
    assert!(
        wait_until(Duration::from_secs(5), || async {
            d2.meta()
                .reader()
                .get_model_by_slug("gemma4-test.gguf")
                .ok()
                .flatten()
                .is_some()
        })
        .await
    );

    let pulled = match d2
        .local_call(LocalRequest::CasPull {
            target: "gemma4-test.gguf".into(),
            from_node: None,
            materialize_path: None,
        })
        .await
    {
        LocalResponse::CasPulled(r) => r,
        other => panic!("expected CasPulled, got {other:?}"),
    };
    assert_eq!(pulled.chunks_fetched, 3);
    assert_eq!(pulled.transferred_bytes, gguf_bytes.len() as u64);
    let mat_path = pulled
        .materialized_path
        .expect("model slug auto-materialized");
    assert_eq!(std::fs::read(&mat_path).unwrap(), gguf_bytes);

    // Second pull must reuse all 3 chunks (0 bytes transferred).
    let pulled_again = match d2
        .local_call(LocalRequest::CasPull {
            target: "gemma4-test.gguf".into(),
            from_node: None,
            materialize_path: None,
        })
        .await
    {
        LocalResponse::CasPulled(r) => r,
        other => panic!("expected dedup CasPulled, got {other:?}"),
    };
    assert_eq!(pulled_again.chunks_fetched, 0);
    assert_eq!(pulled_again.chunks_reused, 3);

    // 3. M1.4: Cross-node CoW workspace snapshot, FastCDC delta sync, fork, 3-way merge & rollback.
    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "swarm".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    let ws_main = match d1
        .local_call(LocalRequest::WsCreate {
            tenant_id: tenant.id,
            name: "repo-main".into(),
            from_dir: None,
        })
        .await
    {
        LocalResponse::Workspace(w) => w,
        other => panic!("expected Workspace, got {other:?}"),
    };
    let live1 = match d1
        .local_call(LocalRequest::WsPath { ws_id: ws_main.id })
        .await
    {
        LocalResponse::WorkspacePath(p) => std::path::PathBuf::from(p),
        other => panic!("expected WorkspacePath, got {other:?}"),
    };

    // Populate a non-repeating 3 MiB binary asset + two source files so every FastCDC chunk is distinct.
    let mut big_asset = Vec::with_capacity(3 * 1024 * 1024);
    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    for _ in 0..(3 * 1024 * 1024 / 8) {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        big_asset.extend_from_slice(&rng.to_le_bytes());
    }
    std::fs::write(live1.join("dataset.bin"), &big_asset).unwrap();
    std::fs::write(live1.join("main.rs"), b"fn main() { println!(\"v1\"); }\n").unwrap();
    std::fs::write(live1.join("shared.toml"), b"ver = 1\n").unwrap();

    let s0 = match d1
        .local_call(LocalRequest::WsSnapshot {
            ws_id: ws_main.id,
            label: "base".into(),
        })
        .await
    {
        LocalResponse::WorkspaceSnap(s) => s,
        other => panic!("expected WorkspaceSnap, got {other:?}"),
    };

    // Initial full sync to Node 2.
    let sync1 = match d1
        .local_call(LocalRequest::WsSync {
            ws_id: ws_main.id,
            target_node: d2.node_id(),
        })
        .await
    {
        LocalResponse::WorkspaceSynced(r) => r,
        other => panic!("expected WorkspaceSynced, got {other:?}"),
    };
    assert!(sync1.bytes_sent >= 3 * 1024 * 1024);

    // Edit ONLY main.rs (~40 bytes) -> incremental FastCDC delta sync must skip the 3 MiB dataset!
    std::fs::write(
        live1.join("main.rs"),
        b"fn main() { println!(\"v2-delta\"); }\n",
    )
    .unwrap();
    let sync2 = match d1
        .local_call(LocalRequest::WsSync {
            ws_id: ws_main.id,
            target_node: d2.node_id(),
        })
        .await
    {
        LocalResponse::WorkspaceSynced(r) => r,
        other => panic!("expected delta WorkspaceSynced, got {other:?}"),
    };
    assert!(
        sync2.chunks_skipped >= 3 && sync2.bytes_sent < 4096,
        "expected FastCDC delta sync to skip 3 MiB asset: {sync2:?}"
    );

    // Verify Node 2's hydrated live workspace matches byte-for-byte!
    let live2 = match d2
        .local_call(LocalRequest::WsPath { ws_id: ws_main.id })
        .await
    {
        LocalResponse::WorkspacePath(p) => std::path::PathBuf::from(p),
        other => panic!("expected WorkspacePath on node 2, got {other:?}"),
    };
    assert_eq!(std::fs::read(live2.join("dataset.bin")).unwrap(), big_asset);
    assert_eq!(
        std::fs::read(live2.join("main.rs")).unwrap(),
        b"fn main() { println!(\"v2-delta\"); }\n"
    );

    // Fork from s0, diverge cleanly + with a conflict, verify 3-way LCA merge + rollback.
    let ws_fork = match d1
        .local_call(LocalRequest::WsFork {
            ws_id: ws_main.id,
            snap_id: Some(s0.snap_id),
            new_name: "agent-branch".into(),
        })
        .await
    {
        LocalResponse::Workspace(w) => w,
        other => panic!("expected forked Workspace, got {other:?}"),
    };
    let live_fork = match d1
        .local_call(LocalRequest::WsPath { ws_id: ws_fork.id })
        .await
    {
        LocalResponse::WorkspacePath(p) => std::path::PathBuf::from(p),
        other => panic!("expected fork WorkspacePath, got {other:?}"),
    };
    std::fs::write(live_fork.join("agent_helper.rs"), b"pub fn help() {}\n").unwrap();
    std::fs::write(live_fork.join("shared.toml"), b"ver = 2 # agent\n").unwrap();
    d1.local_call(LocalRequest::WsSnapshot {
        ws_id: ws_fork.id,
        label: "agent-done".into(),
    })
    .await;

    std::fs::write(live1.join("shared.toml"), b"ver = 3 # main\n").unwrap();
    d1.local_call(LocalRequest::WsSnapshot {
        ws_id: ws_main.id,
        label: "main-edit".into(),
    })
    .await;

    let merged = match d1
        .local_call(LocalRequest::WsMerge {
            src_ws: ws_fork.id,
            dst_ws: ws_main.id,
        })
        .await
    {
        LocalResponse::WorkspaceMerged(m) => m,
        other => panic!("expected WorkspaceMerged, got {other:?}"),
    };
    assert_eq!(merged.lca_snap, Some(s0.snap_id));
    assert_eq!(merged.applied_files, vec!["agent_helper.rs".to_string()]);
    assert_eq!(merged.conflicts.len(), 1);
    assert_eq!(merged.conflicts[0].path, "shared.toml");
    assert!(live1.join("agent_helper.rs").exists());

    // Roll back main to s0.
    d1.local_call(LocalRequest::WsRollback {
        ws_id: ws_main.id,
        snap_id: s0.snap_id,
    })
    .await;
    assert!(!live1.join("agent_helper.rs").exists());
    assert_eq!(
        std::fs::read(live1.join("shared.toml")).unwrap(),
        b"ver = 1\n"
    );

    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn two_node_stage2_cross_node_sandboxed_exec_and_multitenant_infer_routing() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "m6-workstation", &addr1, NodeRole::Workstation).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "m6-worker", &addr2, &tok, NodeRole::Worker)
        .await
        .unwrap();
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert!(
        wait_until(Duration::from_secs(10), || async {
            matches!(
                d1.local_call(LocalRequest::Status).await,
                LocalResponse::Status(s) if s.voters.len() == 2 && s.telemetry.len() == 2
            )
        })
        .await,
        "both nodes must join quorum and exchange live telemetry before cross-node placement"
    );

    // Create two isolated tenants.
    let tenant_a = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "tenant-a".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant A, got {other:?}"),
    };
    let tenant_b = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "tenant-b".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant B, got {other:?}"),
    };

    // 1. Cross-node sandboxed execution burst: create workspace on Workstation (Node 1),
    //    let StormScheduler auto-pick headless Worker (Node 2) -> auto FastCDC sync -> sandboxed exec!
    let ws = match d1
        .local_call(LocalRequest::WsCreate {
            tenant_id: tenant_a.id,
            name: "burst-build".into(),
            from_dir: None,
        })
        .await
    {
        LocalResponse::Workspace(w) => w,
        other => panic!("expected Workspace, got {other:?}"),
    };
    let live1 = match d1.local_call(LocalRequest::WsPath { ws_id: ws.id }).await {
        LocalResponse::WorkspacePath(p) => std::path::PathBuf::from(p),
        other => panic!("expected WorkspacePath, got {other:?}"),
    };
    std::fs::write(live1.join("src.txt"), b"from_workstation\n").unwrap();

    let exec_res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: tarski_proto::EXEC_CONTRACT_VERSION,
                tenant_id: tenant_a.id,
                job_id: None,
                attempt: None,
                workspace_id: Some(ws.id),
                command: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "cat src.txt && echo compiled_ok > build.out && cat build.out".into(),
                ],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P2SwarmBatch,
                resources: None,
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: Vec::new(),
                timeout_secs: 15,
                memory_max_mib: 512,
                env: Vec::new(),
            }),
            target_node: None, // automatic placement -> prefers headless Worker (Node 2)!
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected ExecCompleted, got {other:?}"),
    };
    assert_eq!(exec_res.exit_code, 0, "stderr: {}", exec_res.stderr);
    assert_eq!(
        exec_res.executed_on,
        d2.node_id(),
        "scheduler should prefer Worker Node 2 over Workstation Node 1"
    );
    assert!(exec_res.stdout.contains("from_workstation"));
    assert!(exec_res.stdout.contains("compiled_ok"));
    assert!(exec_res.output_snap_id.is_some());

    // 2. Multi-tenant cross-node inference routing + KV slot erasure verification:
    //    Attach a mock llama-server on Worker Node 2, query it from Workstation Node 1!
    let mock_tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_tcp.local_addr().unwrap();
    let mock_srv = tokio::spawn(async move {
        for _ in 0..6 {
            let Ok((mut s, _)) = mock_tcp.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.contains("action=erase") {
                    r#"{"erased":true}"#
                } else {
                    r#"{"model":"gemma4-26b","choices":[{"message":{"role":"assistant","content":"tarski_ok"}}],"usage":{"prompt_tokens":8,"completion_tokens":2}}"#
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = s.write_all(resp.as_bytes()).await;
            });
        }
    });

    match d2
        .local_call(LocalRequest::InferStartPool(Box::new(InferPoolSpec {
            pool_id: "worker-gemma4".into(),
            tier: InferTier::SwarmBatch,
            model_slug: "gemma4-26b".into(),
            arch: ModelArchProfile::Gemma4,
            backend: InferBackendKind::ExternalHttp,
            slots: 1,
            ctx_size: 4096,
            endpoint_url: Some(format!("http://{mock_addr}")),
            rpc_endpoints: Vec::new(),
            model_path: None,
        })))
        .await
    {
        LocalResponse::InferPool(p) => assert!(p.running),
        other => panic!("expected InferPool, got {other:?}"),
    }

    // Query SwarmBatch from Node 1 (no local pool!) -> automatically routes over mTLS to Node 2!
    let r_a = match d1
        .local_call(LocalRequest::InferAsk(Box::new(InferRequest {
            tenant_id: tenant_a.id,
            job_id: None,
            tier: InferTier::SwarmBatch,
            priority: PriorityClass::P1ForegroundAgent,
            model_hint: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "tenant A prompt".into(),
            }],
            max_tokens: 32,
            temperature_tenths: None,
        })))
        .await
    {
        LocalResponse::InferReplied(r) => *r,
        other => panic!("expected routed InferReplied for tenant A, got {other:?}"),
    };
    assert_eq!(r_a.content, "tarski_ok");
    assert!(!r_a.slot_erased_for_tenant_isolation);

    // Tenant B hits same single slot -> MUST trigger KV erase on Node 2!
    let r_b = match d1
        .local_call(LocalRequest::InferAsk(Box::new(InferRequest {
            tenant_id: tenant_b.id,
            job_id: None,
            tier: InferTier::SwarmBatch,
            priority: PriorityClass::P0Interactive,
            model_hint: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "tenant B prompt".into(),
            }],
            max_tokens: 32,
            temperature_tenths: None,
        })))
        .await
    {
        LocalResponse::InferReplied(r) => *r,
        other => panic!("expected routed InferReplied for tenant B, got {other:?}"),
    };
    assert_eq!(r_b.content, "tarski_ok");
    assert!(
        r_b.slot_erased_for_tenant_isolation,
        "switching from tenant A to tenant B must erase KV slot"
    );

    // Verify storm scheduler snapshot reflects Node 2's active pool and coupled DRAM-BW budget.
    match d2.local_call(LocalRequest::SchedStatus).await {
        LocalResponse::SchedSnapshot(snaps) => {
            let n2 = snaps.iter().find(|s| s.node_id == d2.node_id()).unwrap();
            assert_eq!(n2.active_infer_pools, 1);
            assert_eq!(n2.dram_bw_used, 75);
        }
        other => panic!("expected SchedSnapshot, got {other:?}"),
    }

    mock_srv.abort();
    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn two_node_unified_compute_continuous_dag_artifact_handoff_and_required_output_enforcement()
{
    use std::collections::HashMap;
    use std::sync::Arc;
    use tarski_ci::{
        CiJobSpec, CiPipelineSpec, CommitOutcome, ContinuousRunEngine, DeclaredInputRef,
        RetryPolicy, TaskLifecycleState,
    };
    use tarski_proto::{
        EXEC_CONTRACT_VERSION, FailureClass, NamedOutputSpec, NodeReadinessState,
        ResourceRequirements, now_unix_ms,
    };
    use tarski_ws::ArtifactRegistry;
    use tokio::task::JoinSet;

    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "coord-ws", &addr1, NodeRole::Workstation).unwrap();
    let d1 = Arc::new(DaemonHandle::start(dir1.path(), None).await.unwrap());
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "worker-1", &addr2, &tok, NodeRole::Worker)
        .await
        .unwrap();
    let d2 = Arc::new(DaemonHandle::start(dir2.path(), None).await.unwrap());
    assert!(
        wait_until(Duration::from_secs(10), || {
            let d1 = d1.clone();
            async move {
                matches!(
                    d1.local_call(LocalRequest::Status).await,
                    LocalResponse::Status(s) if s.voters.len() == 2 && s.telemetry.len() == 2
                )
            }
        })
        .await,
        "both nodes must replicate membership and live heartbeats"
    );

    // 1. Trustworthy cluster inventory reports fresh readiness, CPU, scratch, and zero false defaults.
    let snaps = match d1.local_call(LocalRequest::SchedStatus).await {
        LocalResponse::SchedSnapshot(s) => s,
        other => panic!("expected SchedSnapshot, got {other:?}"),
    };
    assert_eq!(snaps.len(), 2);
    for s in &snaps {
        assert_eq!(s.readiness, NodeReadinessState::Ready);
        assert!(s.schedulable);
        assert!(s.telemetry_age_ms.is_some());
        assert!(s.host_cpus >= 1);
        assert!(!s.boot_id.is_empty());
    }

    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "unified-ci".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    // 2. Hard eligibility check MUST reject impossible resource requests (never silently fall back locally).
    let impossible = d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: None,
                workspace_id: None,
                command: vec!["/bin/sh".into(), "-c".into(), "echo should_not_run".into()],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P2SwarmBatch,
                resources: Some(ResourceRequirements {
                    memory_mib: 999_999,
                    ..ResourceRequirements::default()
                }),
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: Vec::new(),
                timeout_secs: 10,
                memory_max_mib: 999_999,
                env: Vec::new(),
            }),
            target_node: None,
        })
        .await;
    assert!(
        matches!(impossible, LocalResponse::Error(ref e) if e.contains("placement rejected")),
        "impossible RAM request must be rejected by hard eligibility checks, got {impossible:?}"
    );

    // 3. Single submitted synthetic DAG across 2 live nodes:
    //    - A (fast producer on worker-1) emits required output `build-out` with mode 0o755 + symlink.
    //    - B (slow independent task on coord-ws, sleeps 1.2s).
    //    - C (consumer pinned to coord-ws, depends ONLY on A's `build-out`) pulls verified chunks over
    //      mTLS `tarski-cas/1` from worker-1 and starts IMMEDIATELY while B is still running!
    let pipeline = CiPipelineSpec {
        name: "synthetic-unified-dag".into(),
        tenant: "unified-ci".into(),
        sandbox: SandboxTier::TierA,
        priority: PriorityClass::P1ForegroundAgent,
        isolate_forks: false,
        jobs: vec![
            CiJobSpec {
                id: "task-a".into(),
                cmd: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "mkdir -p dist/bin && printf '#!/bin/sh\\necho artifact_ok\\n' > dist/bin/app && chmod 755 dist/bin/app && ln -s app dist/bin/latest".into(),
                ],
                needs: Vec::new(),
                inputs: Vec::new(),
                outputs: vec![NamedOutputSpec {
                    name: "build-out".into(),
                    path: "dist".into(),
                    required: true,
                }],
                sandbox: Some(SandboxTier::TierA),
                priority: None,
                mem_mib: 256,
                dram_cost: 30,
                guest_profile: None,
                timeout_secs: 20,
                node: Some("worker-1".into()),
                resources: None,
                env: Vec::new(),
                egress_allow: Vec::new(),
                retry_policy: RetryPolicy::default(),
                estimated_duration_ms: Some(150),
            },
            CiJobSpec {
                id: "task-b".into(),
                cmd: vec!["/bin/sh".into(), "-c".into(), "sleep 1.2 && echo slow_b_done".into()],
                needs: Vec::new(),
                inputs: Vec::new(),
                outputs: Vec::new(),
                sandbox: Some(SandboxTier::TierA),
                priority: None,
                mem_mib: 256,
                dram_cost: 30,
                guest_profile: None,
                timeout_secs: 20,
                node: Some("coord-ws".into()),
                resources: None,
                env: Vec::new(),
                egress_allow: Vec::new(),
                retry_policy: RetryPolicy::default(),
                estimated_duration_ms: Some(1200),
            },
            CiJobSpec {
                id: "task-c".into(),
                cmd: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "test -x staged/bin/app && test \"$(readlink staged/bin/latest)\" = \"app\" && staged/bin/app".into(),
                ],
                needs: vec!["task-a".into()],
                inputs: vec![DeclaredInputRef {
                    name: "from-a".into(),
                    from_task: "task-a".into(),
                    artifact_name: "build-out".into(),
                    mount_path: "staged".into(),
                }],
                outputs: Vec::new(),
                sandbox: Some(SandboxTier::TierA),
                priority: None,
                mem_mib: 256,
                dram_cost: 30,
                guest_profile: None,
                timeout_secs: 20,
                node: Some("coord-ws".into()),
                resources: None,
                env: Vec::new(),
                egress_allow: Vec::new(),
                retry_policy: RetryPolicy::default(),
                estimated_duration_ms: Some(150),
            },
        ],
    };

    let mut engine = ContinuousRunEngine::new(
        "run-live-unified-1".into(),
        pipeline,
        tenant.id,
        d1.node_id(),
        now_unix_ms(),
    )
    .unwrap();
    let artifacts = ArtifactRegistry::new();
    let ckpt_path = dir1.path().join("run_ckpt.json");

    let mut started_at: HashMap<String, Instant> = HashMap::new();
    let mut finished_at: HashMap<String, Instant> = HashMap::new();
    let mut outputs_stdout: HashMap<String, String> = HashMap::new();
    let mut join_set = JoinSet::new();

    while !engine.is_complete() {
        let sched_snaps = match d1.local_call(LocalRequest::SchedStatus).await {
            LocalResponse::SchedSnapshot(s) => s,
            other => panic!("expected SchedSnapshot, got {other:?}"),
        };
        let dispatches = engine.plan_ready_dispatches(&sched_snaps, &[], &artifacts, 100);
        for disp in dispatches {
            let task_spec = engine.state().tasks[&disp.task_id].spec.clone();
            let now = now_unix_ms();
            engine
                .mark_reserved(
                    &disp,
                    format!("res-{}", disp.attempt.attempt_id),
                    now + 30_000,
                    now,
                )
                .unwrap();
            engine
                .mark_attempt_phase(&disp.attempt, TaskLifecycleState::Executing)
                .unwrap();
            started_at.insert(disp.task_id.clone(), Instant::now());

            let d1_clone = d1.clone();
            let req = ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: Some(disp.attempt.clone()),
                workspace_id: None,
                command: task_spec.cmd,
                sandbox: disp.sandbox,
                priority: disp.priority,
                resources: Some(disp.resources.clone()),
                inputs: disp.inputs.clone(),
                outputs: task_spec.outputs,
                egress_allow: Vec::new(),
                timeout_secs: task_spec.timeout_secs,
                memory_max_mib: task_spec.mem_mib,
                env: Vec::new(),
            };
            join_set.spawn(async move {
                let resp = d1_clone
                    .local_call(LocalRequest::ExecRun {
                        req: Box::new(req),
                        target_node: Some(disp.node_id),
                    })
                    .await;
                (disp, resp, Instant::now())
            });
        }

        let (disp, resp, done_ts) = join_set.join_next().await.unwrap().unwrap();
        finished_at.insert(disp.task_id.clone(), done_ts);
        let res = match resp {
            LocalResponse::ExecCompleted(r) => *r,
            other => panic!("expected ExecCompleted for {}, got {other:?}", disp.task_id),
        };
        assert_eq!(
            res.exit_code, 0,
            "task {} failed: stderr={}",
            disp.task_id, res.stderr
        );
        outputs_stdout.insert(disp.task_id.clone(), res.stdout);
        for m in &res.committed_outputs {
            artifacts.register_manifest(m.clone());
        }
        let outcome = engine.commit_attempt(
            &disp.attempt,
            res.exit_code,
            res.committed_outputs,
            res.failure_class,
            now_unix_ms(),
        );
        assert!(
            matches!(outcome, CommitOutcome::Committed { .. }),
            "unexpected commit outcome for {}: {outcome:?}",
            disp.task_id
        );
        engine.save_checkpoint(&ckpt_path).unwrap();
    }

    assert!(engine.all_committed(), "single verified verdict must pass");
    assert!(
        outputs_stdout["task-c"].contains("artifact_ok"),
        "consumer task-c must execute pulled artifact binary: {:?}",
        outputs_stdout["task-c"]
    );
    assert!(
        started_at["task-c"] < finished_at["task-b"],
        "continuous scheduler MUST start task-c immediately after task-a while slow task-b is still running"
    );

    // 4. Required output missing MUST fail commit even if command exits 0!
    let missing_out_res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: Some(tarski_proto::AttemptIdentity {
                    run_id: "run-missing-out".into(),
                    task_id: "bad-producer".into(),
                    attempt_id: "bad-producer-g1".into(),
                    owner_generation: 1,
                }),
                workspace_id: None,
                command: vec!["/bin/sh".into(), "-c".into(), "true".into()],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P1ForegroundAgent,
                resources: None,
                inputs: Vec::new(),
                outputs: vec![NamedOutputSpec {
                    name: "must-exist".into(),
                    path: "never-created.bin".into(),
                    required: true,
                }],
                egress_allow: Vec::new(),
                timeout_secs: 10,
                memory_max_mib: 256,
                env: Vec::new(),
            }),
            target_node: Some(d2.node_id()),
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected ExecCompleted with failed commit, got {other:?}"),
    };
    assert_ne!(
        missing_out_res.exit_code, 0,
        "missing required output must fail task commit"
    );
    assert_eq!(
        missing_out_res.failure_class,
        Some(FailureClass::InvalidOutput)
    );
    assert!(missing_out_res.committed_outputs.is_empty());

    Arc::try_unwrap(d2).ok().unwrap().shutdown().await.unwrap();
    Arc::try_unwrap(d1).ok().unwrap().shutdown().await.unwrap();
}

#[tokio::test]
async fn two_node_guest_supervisor_backend_registration_dispatch_host_lock_and_teardown() {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use tarski_ci::{CiJobSpec, CiPipelineSpec, ContinuousRunEngine, RetryPolicy};
    use tarski_exec::{BackendFuture, ExecError, GuestSupervisorBackend, HostLockGuard};
    use tarski_proto::{
        ArchKind, AttemptIdentity, EXEC_CONTRACT_VERSION, ExecResult, FailureClass,
        GuestProfileSpec, NamedOutputSpec, OsKind, ReservationReceipt, ResourceRequirements,
        now_unix_ms,
    };
    use tarski_ws::ArtifactRegistry;
    use tarskid::DaemonOptions;

    struct TestGuestBackend {
        lock_path: PathBuf,
        exec_count: AtomicUsize,
        cancel_saw_lock_held: AtomicBool,
        cancel_count: AtomicUsize,
    }

    impl GuestSupervisorBackend for TestGuestBackend {
        fn backend_name(&self) -> &'static str {
            "runski:kvm:large-10c-10g"
        }

        fn advertised_profiles(&self) -> Vec<GuestProfileSpec> {
            let mut p = GuestProfileSpec::runski_large_default(
                if cfg!(target_os = "macos") {
                    OsKind::MacOs
                } else {
                    OsKind::TarskiLinux
                },
                if cfg!(target_arch = "aarch64") {
                    ArchKind::Aarch64
                } else {
                    ArchKind::X86_64
                },
            );
            // Keep memory/CPU within test host headroom while preserving exclusive_host=true.
            p.vcpus = 2;
            p.memory_mib = 512;
            p.scratch_mib = 1024;
            vec![p]
        }

        fn probe(&self) -> BackendFuture<'_, Result<(), String>> {
            Box::pin(async { Ok(()) })
        }

        fn execute<'a>(
            &'a self,
            receipt: &'a ReservationReceipt,
            req: &'a ExecRequest,
            workdir: &'a Path,
        ) -> BackendFuture<'a, Result<ExecResult, ExecError>> {
            let lock_path = self.lock_path.clone();
            let wd = workdir.to_path_buf();
            Box::pin(async move {
                self.exec_count.fetch_add(1, Ordering::SeqCst);
                // Daemon holds EX host lock for this receipt: standalone external EX MUST fail!
                assert!(
                    HostLockGuard::try_acquire(&lock_path).is_err(),
                    "daemon must hold exclusive OS host lock during guest execution"
                );
                assert_eq!(
                    receipt.granted_profile.as_ref().unwrap().name,
                    "runski-large-10c-10g"
                );
                assert!(
                    req.env
                        .iter()
                        .any(|(k, v)| k == "RUNSKI_GROUP" && v == "g1"),
                    "per-task env binding must reach Tier B backend"
                );
                assert!(
                    req.egress_allow.iter().any(|e| e == "registry.example:443"),
                    "per-task egress binding must reach Tier B backend"
                );

                if req.command.first().map(String::as_str) == Some("SLEEP_TIMEOUT") {
                    tokio::time::sleep(Duration::from_secs(5)).await;
                }

                std::fs::write(wd.join("guest_verdict.txt"), b"tier_b_guest_ok\n")?;
                Ok(ExecResult {
                    executed_on: receipt.node_id,
                    sandbox_used: self.backend_name().into(),
                    exit_code: 0,
                    stdout: "guest_ran_ok\n".into(),
                    stderr: String::new(),
                    elapsed_ms: 5,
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
            let lock_path = self.lock_path.clone();
            Box::pin(async move {
                // Host lock MUST STILL be held until cancel/teardown completes!
                let still_locked = HostLockGuard::try_acquire(&lock_path).is_err();
                self.cancel_saw_lock_held
                    .store(still_locked, Ordering::SeqCst);
                self.cancel_count.fetch_add(1, Ordering::SeqCst);
                Ok(())
            })
        }
    }

    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let lock_path = dir2.path().join("host_exec.lock");
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "coord-ws", &addr1, NodeRole::Workstation).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "guest-worker", &addr2, &tok, NodeRole::Worker)
        .await
        .unwrap();

    let backend = Arc::new(TestGuestBackend {
        lock_path: lock_path.clone(),
        exec_count: AtomicUsize::new(0),
        cancel_saw_lock_held: AtomicBool::new(false),
        cancel_count: AtomicUsize::new(0),
    });
    let d2 = DaemonHandle::start_with_options(
        dir2.path(),
        DaemonOptions {
            listen_override: None,
            host_lock_path: Some(lock_path.clone()),
            guest_backends: vec![backend.clone()],
        },
    )
    .await
    .unwrap();
    assert_eq!(d2.host_lock_path(), lock_path);

    // Wait for Raft quorum + gossip propagation of guest-worker's TierB + profile + postgres service!
    let propagated = wait_until(Duration::from_secs(10), || async {
        match d1.local_call(LocalRequest::SchedStatus).await {
            LocalResponse::SchedSnapshot(snaps) => snaps.iter().any(|s| {
                s.node_id == d2.node_id()
                    && s.sandbox_tiers.contains(&SandboxTier::TierB)
                    && s.guest_profiles
                        .iter()
                        .any(|p| p.name == "runski-large-10c-10g")
                    && s.services.iter().any(|svc| svc == "postgres")
            }),
            _ => false,
        }
    })
    .await;
    assert!(
        propagated,
        "coord-ws must observe guest-worker TierB, runski-large-10c-10g profile, and postgres service"
    );

    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "guest-ci".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    // 1. Standalone external Runski holding LOCK_EX|NB MUST block an ordinary unversioned Tier A job!
    let standalone_guard = HostLockGuard::try_acquire(&lock_path).unwrap();
    let blocked_native = d2
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: 0, // legacy unversioned request!
                tenant_id: tenant.id,
                job_id: None,
                attempt: None,
                workspace_id: None,
                command: vec!["/bin/sh".into(), "-c".into(), "echo overlap".into()],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P2SwarmBatch,
                resources: None,
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: Vec::new(),
                timeout_secs: 10,
                memory_max_mib: 256,
                env: Vec::new(),
            }),
            target_node: Some(d2.node_id()),
        })
        .await;
    assert!(
        matches!(blocked_native, LocalResponse::Error(ref e) if e.contains("shared host lock")),
        "ordinary legacy Tier A job must take LOCK_SH|NB and block while standalone EX lock is held: {blocked_native:?}"
    );
    drop(standalone_guard);

    // 2. Tier B request pinned to coord-ws (no Tier B backend) MUST fail — NO automatic Tier A fallback!
    let no_fallback = d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: None,
                workspace_id: None,
                command: vec!["/bin/true".into()],
                sandbox: SandboxTier::TierB,
                priority: PriorityClass::P1ForegroundAgent,
                resources: Some(ResourceRequirements {
                    cpu_slots: 2,
                    memory_mib: 512,
                    scratch_mib: 512,
                    dram_bw_cost: 30,
                    guest_profile: Some("runski-large-10c-10g".into()),
                    exclusive_host: true,
                    required_services: vec!["postgres".into()],
                    required_os: None,
                    required_arch: None,
                }),
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: Vec::new(),
                timeout_secs: 10,
                memory_max_mib: 512,
                env: Vec::new(),
            }),
            target_node: Some(d1.node_id()),
        })
        .await;
    assert!(
        matches!(no_fallback, LocalResponse::Error(ref e) if e.contains("placement rejected")),
        "Tier B on Tier A-only host must be rejected with no Tier A fallback: {no_fallback:?}"
    );

    // 3. ContinuousRunEngine plans & dispatches Tier B DAG job with exact resources/profile/env/egress/outputs!
    let pipeline = CiPipelineSpec {
        name: "tier-b-guest-dag".into(),
        tenant: "guest-ci".into(),
        sandbox: SandboxTier::TierB,
        priority: PriorityClass::P1ForegroundAgent,
        isolate_forks: false,
        jobs: vec![CiJobSpec {
            id: "guest-group-1".into(),
            cmd: vec!["RUN_GUEST".into()],
            needs: Vec::new(),
            inputs: Vec::new(),
            outputs: vec![NamedOutputSpec {
                name: "verdict".into(),
                path: "guest_verdict.txt".into(),
                required: true,
            }],
            node: None, // scheduler automatically picks guest-worker (only Tier B capable node!)
            mem_mib: 512,
            dram_cost: 30,
            guest_profile: Some("runski-large-10c-10g".into()),
            timeout_secs: 15,
            priority: None,
            sandbox: Some(SandboxTier::TierB),
            resources: Some(ResourceRequirements {
                cpu_slots: 2,
                memory_mib: 512,
                scratch_mib: 512,
                dram_bw_cost: 30,
                guest_profile: Some("runski-large-10c-10g".into()),
                exclusive_host: true,
                required_services: vec!["postgres".into()],
                required_os: None,
                required_arch: None,
            }),
            env: vec![("RUNSKI_GROUP".into(), "g1".into())],
            egress_allow: vec!["registry.example:443".into()],
            retry_policy: RetryPolicy::Never,
            estimated_duration_ms: Some(100),
        }],
    };

    let engine = ContinuousRunEngine::new(
        "run-tier-b-1".into(),
        pipeline,
        tenant.id,
        d1.node_id(),
        now_unix_ms(),
    )
    .unwrap();
    let snaps = match d1.local_call(LocalRequest::SchedStatus).await {
        LocalResponse::SchedSnapshot(s) => s,
        other => panic!("expected SchedSnapshot, got {other:?}"),
    };
    let dispatches = engine.plan_ready_dispatches(&snaps, &[], &ArtifactRegistry::new(), 50);
    assert_eq!(dispatches.len(), 1);
    let disp = dispatches[0].clone();
    assert_eq!(disp.node_id, d2.node_id());
    assert_eq!(
        disp.resources.guest_profile.as_deref(),
        Some("runski-large-10c-10g")
    );

    let res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: Some(disp.attempt),
                workspace_id: None,
                command: vec!["RUN_GUEST".into()],
                sandbox: disp.sandbox,
                priority: disp.priority,
                resources: Some(disp.resources.clone()),
                inputs: disp.inputs,
                outputs: disp.outputs,
                egress_allow: disp.egress_allow,
                timeout_secs: 15,
                memory_max_mib: disp.resources.memory_mib,
                env: disp.env,
            }),
            target_node: Some(disp.node_id),
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected ExecCompleted from GuestSupervisorBackend, got {other:?}"),
    };
    assert_eq!(res.exit_code, 0, "stderr: {}", res.stderr);
    assert_eq!(res.sandbox_used, "runski:kvm:large-10c-10g");
    assert_eq!(res.committed_outputs.len(), 1);
    assert_eq!(res.committed_outputs[0].name, "verdict");
    assert_eq!(backend.exec_count.load(Ordering::SeqCst), 1);

    // 4. Timeout teardown: cancel MUST run while host lock is STILL held, then release after cancel!
    let timeout_res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: Some(AttemptIdentity {
                    run_id: "run-timeout".into(),
                    task_id: "slow-guest".into(),
                    attempt_id: "slow-guest-g1".into(),
                    owner_generation: 1,
                }),
                workspace_id: None,
                command: vec!["SLEEP_TIMEOUT".into()],
                sandbox: SandboxTier::TierB,
                priority: PriorityClass::P1ForegroundAgent,
                resources: Some(ResourceRequirements {
                    cpu_slots: 2,
                    memory_mib: 512,
                    scratch_mib: 512,
                    dram_bw_cost: 30,
                    guest_profile: Some("runski-large-10c-10g".into()),
                    exclusive_host: true,
                    required_services: vec!["postgres".into()],
                    required_os: None,
                    required_arch: None,
                }),
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: vec!["registry.example:443".into()],
                timeout_secs: 1,
                memory_max_mib: 512,
                env: vec![("RUNSKI_GROUP".into(), "g1".into())],
            }),
            target_node: Some(d2.node_id()),
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected timed-out ExecCompleted, got {other:?}"),
    };
    assert!(timeout_res.timed_out);
    assert_eq!(timeout_res.failure_class, Some(FailureClass::Timeout));
    assert_eq!(backend.cancel_count.load(Ordering::SeqCst), 1);
    assert!(
        backend.cancel_saw_lock_held.load(Ordering::SeqCst),
        "host lock must remain held until backend.cancel teardown completes"
    );
    // After confirmed teardown, host lock MUST be free again!
    let post_teardown_lock = HostLockGuard::try_acquire(&lock_path).unwrap();
    drop(post_teardown_lock);

    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn learner_ws_create_snapshot_fork_and_exec_read_after_write_visibility() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let seed_dir = tempfile::tempdir().unwrap();
    std::fs::write(seed_dir.path().join("source.txt"), b"pinned-source-v1\n").unwrap();

    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "raft-leader", &addr1, NodeRole::Worker).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Learner,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "ci-learner", &addr2, &tok, NodeRole::Worker)
        .await
        .unwrap();
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert_eq!(
        d2.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );
    assert!(
        wait_until(Duration::from_secs(8), || async {
            matches!(
                d2.local_call(LocalRequest::Status).await,
                LocalResponse::Status(s) if s.learners.len() == 1 && s.telemetry.len() == 2
            )
        })
        .await,
        "learner must replicate membership and live telemetry"
    );

    // 1. CreateTenant on learner -> immediately visible on learner with zero sleep!
    let tenant = match d2
        .local_call(LocalRequest::CreateTenant {
            name: "learner-raw".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant from learner, got {other:?}"),
    };
    match d2.local_call(LocalRequest::ListTenants).await {
        LocalResponse::Tenants(list) => assert!(list.iter().any(|t| t.id == tenant.id)),
        other => panic!("expected immediate tenant visibility on learner, got {other:?}"),
    }

    // 2. WsCreate (with from_dir -> UpsertWorkspace + RecordSnapshot) on learner -> immediate reads!
    let base_ws = match d2
        .local_call(LocalRequest::WsCreate {
            tenant_id: tenant.id,
            name: "base-repo".into(),
            from_dir: Some(seed_dir.path().display().to_string()),
        })
        .await
    {
        LocalResponse::Workspace(w) => w,
        other => panic!("expected Workspace from learner WsCreate, got {other:?}"),
    };
    assert!(base_ws.head_snap_id.is_some());
    assert!(matches!(
        d2.local_call(LocalRequest::WsPath { ws_id: base_ws.id })
            .await,
        LocalResponse::WorkspacePath(_)
    ));

    // 3. WsSnapshot on learner -> immediately reflected in WsListSnapshots!
    let snap2 = match d2
        .local_call(LocalRequest::WsSnapshot {
            ws_id: base_ws.id,
            label: "ci-base".into(),
        })
        .await
    {
        LocalResponse::WorkspaceSnap(s) => s,
        other => panic!("expected WorkspaceSnap from learner, got {other:?}"),
    };
    match d2
        .local_call(LocalRequest::WsListSnapshots { ws_id: base_ws.id })
        .await
    {
        LocalResponse::WorkspaceSnaps(snaps) => {
            assert!(
                snaps.iter().any(|s| s.snap_id == snap2.snap_id),
                "snapshot must be immediately visible on learner after WsSnapshot"
            );
        }
        other => panic!("expected WorkspaceSnaps, got {other:?}"),
    }

    // 4. Rapid consecutive WsFork -> immediate ExecRun on learner (exact canary CI race path)!
    for i in 0..5 {
        let forked = match d2
            .local_call(LocalRequest::WsFork {
                ws_id: base_ws.id,
                snap_id: None,
                new_name: format!("fork-{i}"),
            })
            .await
        {
            LocalResponse::Workspace(w) => w,
            other => panic!("expected forked Workspace #{i}, got {other:?}"),
        };
        let res = match d2
            .local_call(LocalRequest::ExecRun {
                req: Box::new(tarski_proto::ExecRequest {
                    contract_version: tarski_proto::EXEC_CONTRACT_VERSION,
                    tenant_id: tenant.id,
                    job_id: None,
                    attempt: None,
                    workspace_id: Some(forked.id),
                    command: vec!["/bin/sh".into(), "-c".into(), "cat source.txt".into()],
                    sandbox: SandboxTier::TierA,
                    priority: PriorityClass::P1ForegroundAgent,
                    resources: None,
                    inputs: Vec::new(),
                    outputs: Vec::new(),
                    egress_allow: Vec::new(),
                    timeout_secs: 15,
                    memory_max_mib: 256,
                    env: Vec::new(),
                }),
                target_node: Some(d2.node_id()),
            })
            .await
        {
            LocalResponse::ExecCompleted(r) => *r,
            other => panic!(
                "immediate ExecRun after WsFork #{i} on learner must not race with Raft apply, got {other:?}"
            ),
        };
        assert_eq!(res.exit_code, 0, "stderr: {}", res.stderr);
        assert!(res.stdout.contains("pinned-source-v1"));
        assert!(res.output_snap_id.is_some());
    }

    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn two_node_remote_exec_survives_past_control_rpc_timeout() {
    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();

    init_cluster(dir1.path(), "coord-node", &addr1, NodeRole::Workstation).unwrap();
    let d1 = DaemonHandle::start(dir1.path(), None).await.unwrap();
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let tok = match d1
        .local_call(LocalRequest::MintJoinToken {
            role: RaftRole::Voter,
            ttl_secs: 300,
        })
        .await
    {
        LocalResponse::JoinToken { token, .. } => token,
        other => panic!("expected JoinToken, got {other:?}"),
    };
    join_cluster(dir2.path(), "slow-worker", &addr2, &tok, NodeRole::Worker)
        .await
        .unwrap();
    let d2 = DaemonHandle::start(dir2.path(), None).await.unwrap();
    assert!(
        wait_until(Duration::from_secs(10), || async {
            matches!(
                d1.local_call(LocalRequest::Status).await,
                LocalResponse::Status(s) if s.voters.len() == 2 && s.telemetry.len() == 2
            )
        })
        .await
    );

    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "long-exec".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    // Execute a remote command on Node 2 that sleeps 4.0s (> 3s control RPC timeout).
    let start = Instant::now();
    let res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: tarski_proto::EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: None,
                workspace_id: None,
                command: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "sleep 4 && echo remote_long_ok".into(),
                ],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P1ForegroundAgent,
                resources: None,
                inputs: Vec::new(),
                outputs: Vec::new(),
                egress_allow: Vec::new(),
                timeout_secs: 20,
                memory_max_mib: 256,
                env: Vec::new(),
            }),
            target_node: Some(d2.node_id()),
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected long RemoteExec (>3s) to succeed, got {other:?}"),
    };
    assert_eq!(res.exit_code, 0, "stderr: {}", res.stderr);
    assert_eq!(res.executed_on, d2.node_id());
    assert!(res.stdout.contains("remote_long_ok"));
    assert!(
        start.elapsed() >= Duration::from_secs(4),
        "remote exec should have run full 4s sleep"
    );

    d2.shutdown().await.unwrap();
    d1.shutdown().await.unwrap();
}

#[tokio::test]
async fn four_node_concurrent_artifact_fanout_skips_incomplete_manifest_holders() {
    use std::sync::Arc;
    use tarski_proto::{AttemptIdentity, EXEC_CONTRACT_VERSION, InputBinding, NamedOutputSpec};
    use tokio::task::JoinSet;

    let dir1 = tempfile::tempdir().unwrap();
    let dir2 = tempfile::tempdir().unwrap();
    let dir3 = tempfile::tempdir().unwrap();
    let dir4 = tempfile::tempdir().unwrap();
    let addr1 = reserve_free_udp_addr();
    let addr2 = reserve_free_udp_addr();
    let addr3 = reserve_free_udp_addr();
    let addr4 = reserve_free_udp_addr();

    // Node 1 = coordinator (holds manifest metadata after RemoteExec, ZERO chunks locally!).
    // Node 2 = producer (holds 100% of the multi-chunk artifact).
    // Node 3 & Node 4 = concurrent consumers fanning out simultaneously (plus Node 1 consuming too).
    init_cluster(dir1.path(), "coord-n1", &addr1, NodeRole::Workstation).unwrap();
    let d1 = Arc::new(DaemonHandle::start(dir1.path(), None).await.unwrap());
    assert_eq!(
        d1.meta().wait_for_leader(Duration::from_secs(5)).await,
        Some(d1.node_id())
    );

    let mut enrolled = Vec::new();
    for (dir, name, addr) in [
        (&dir2, "prod-n2", &addr2),
        (&dir3, "cons-n3", &addr3),
        (&dir4, "cons-n4", &addr4),
    ] {
        let tok = match d1
            .local_call(LocalRequest::MintJoinToken {
                role: RaftRole::Learner,
                ttl_secs: 300,
            })
            .await
        {
            LocalResponse::JoinToken { token, .. } => token,
            other => panic!("expected JoinToken, got {other:?}"),
        };
        join_cluster(dir.path(), name, addr, &tok, NodeRole::Worker)
            .await
            .unwrap();
        enrolled.push(Arc::new(
            DaemonHandle::start(dir.path(), None).await.unwrap(),
        ));
    }
    let d2 = enrolled.remove(0);
    let d3 = enrolled.remove(0);
    let d4 = enrolled.remove(0);

    assert!(
        wait_until(Duration::from_secs(10), || {
            let d1 = d1.clone();
            async move {
                matches!(
                    d1.local_call(LocalRequest::Status).await,
                    LocalResponse::Status(s) if s.nodes.len() == 4 && s.telemetry.len() == 4
                )
            }
        })
        .await,
        "all 4 nodes must replicate membership and live telemetry"
    );
    // Ensure consumers also replicated all 4 nodes so they can discover peers.
    for dn in [&d3, &d4] {
        assert!(
            wait_until(Duration::from_secs(8), || {
                let dn = dn.clone();
                async move {
                    matches!(
                        dn.local_call(LocalRequest::Status).await,
                        LocalResponse::Status(s) if s.nodes.len() == 4
                    )
                }
            })
            .await
        );
    }

    let tenant = match d1
        .local_call(LocalRequest::CreateTenant {
            name: "fanout-ci".into(),
            quota_vram_mib: 12288,
            quota_storage_gib: 100,
            priority_weight: 10,
        })
        .await
    {
        LocalResponse::Tenant(t) => t,
        other => panic!("expected Tenant, got {other:?}"),
    };

    // Produce a multi-chunk (~1.5 MiB) artifact on prod-n2 via coord-n1:
    // coord-n1 registers the manifest metadata on RemoteExec return, while having ZERO chunks!
    let prod_res = match d1
        .local_call(LocalRequest::ExecRun {
            req: Box::new(ExecRequest {
                contract_version: EXEC_CONTRACT_VERSION,
                tenant_id: tenant.id,
                job_id: None,
                attempt: Some(AttemptIdentity {
                    run_id: "run-fanout".into(),
                    task_id: "archive".into(),
                    attempt_id: "archive-g1".into(),
                    owner_generation: 1,
                }),
                workspace_id: None,
                command: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "dd if=/dev/urandom of=tests.bundle bs=1024 count=1536 2>/dev/null && cksum tests.bundle".into(),
                ],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P1ForegroundAgent,
                resources: None,
                inputs: Vec::new(),
                outputs: vec![NamedOutputSpec {
                    name: "tests.bundle".into(),
                    path: "tests.bundle".into(),
                    required: true,
                }],
                egress_allow: Vec::new(),
                timeout_secs: 20,
                memory_max_mib: 256,
                env: Vec::new(),
            }),
            target_node: Some(d2.node_id()),
        })
        .await
    {
        LocalResponse::ExecCompleted(r) => *r,
        other => panic!("expected producer ExecCompleted, got {other:?}"),
    };
    assert_eq!(prod_res.exit_code, 0, "stderr: {}", prod_res.stderr);
    let expected_cksum = prod_res.stdout.trim().to_string();
    assert_eq!(prod_res.committed_outputs.len(), 1);
    let art = prod_res.committed_outputs[0].clone();
    assert!(art.total_bytes >= 1536 * 1024);

    // Concurrently fan out 3 consumers across cons-n3, cons-n4, and coord-n1 simultaneously!
    // Even though coord-n1 holds metadata without chunks (and cons-n3/cons-n4 race to pull),
    // no node ever advertises its cas_addr until it holds 100% of chunks locally.
    let mut set = JoinSet::new();
    for (idx, target) in [d3.node_id(), d4.node_id(), d1.node_id()]
        .into_iter()
        .enumerate()
    {
        let d1_c = d1.clone();
        let art_c = art.clone();
        set.spawn(async move {
            let resp = d1_c
                .local_call(LocalRequest::ExecRun {
                    req: Box::new(ExecRequest {
                        contract_version: EXEC_CONTRACT_VERSION,
                        tenant_id: tenant.id,
                        job_id: None,
                        attempt: Some(AttemptIdentity {
                            run_id: "run-fanout".into(),
                            task_id: format!("pair-{idx}"),
                            attempt_id: format!("pair-{idx}-g1"),
                            owner_generation: 1,
                        }),
                        workspace_id: None,
                        command: vec![
                            "/bin/sh".into(),
                            "-c".into(),
                            "cksum incoming/tests.bundle".into(),
                        ],
                        sandbox: SandboxTier::TierA,
                        priority: PriorityClass::P1ForegroundAgent,
                        resources: None,
                        inputs: vec![InputBinding {
                            name: "bundle".into(),
                            producer_run_id: "run-fanout".into(),
                            producer_task_id: art_c.producer_task_id.clone(),
                            producer_attempt_id: art_c.producer_attempt_id.clone(),
                            artifact_digest: art_c.artifact_digest,
                            mount_path: "incoming".into(),
                        }],
                        outputs: Vec::new(),
                        egress_allow: Vec::new(),
                        timeout_secs: 30,
                        memory_max_mib: 256,
                        env: Vec::new(),
                    }),
                    target_node: Some(target),
                })
                .await;
            (idx, target, resp)
        });
    }

    while let Some(joined) = set.join_next().await {
        let (idx, target, resp) = joined.unwrap();
        let res = match resp {
            LocalResponse::ExecCompleted(r) => *r,
            other => panic!(
                "concurrent consumer pair-{idx} on {} failed: {other:?}",
                target.short()
            ),
        };
        assert_eq!(res.exit_code, 0, "pair-{idx} stderr: {}", res.stderr);
        assert_eq!(res.executed_on, target);
        // Strip leading `incoming/` from cksum output to compare exact CRC + byte count!
        let actual_cksum = res.stdout.trim().replace("incoming/", "");
        assert_eq!(actual_cksum, expected_cksum);
    }

    Arc::try_unwrap(d4).ok().unwrap().shutdown().await.unwrap();
    Arc::try_unwrap(d3).ok().unwrap().shutdown().await.unwrap();
    Arc::try_unwrap(d2).ok().unwrap().shutdown().await.unwrap();
    Arc::try_unwrap(d1).ok().unwrap().shutdown().await.unwrap();
}
