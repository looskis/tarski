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
                LocalResponse::Status(s) if s.voters.len() == 2
            )
        })
        .await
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
                LocalResponse::Status(s) if s.voters.len() == 2
            )
        })
        .await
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
                tenant_id: tenant_a.id,
                job_id: None,
                workspace_id: Some(ws.id),
                command: vec![
                    "/bin/sh".into(),
                    "-c".into(),
                    "cat src.txt && echo compiled_ok > build.out && cat build.out".into(),
                ],
                sandbox: SandboxTier::TierA,
                priority: PriorityClass::P2SwarmBatch,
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
