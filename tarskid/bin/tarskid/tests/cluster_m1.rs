use std::net::UdpSocket;
use std::time::{Duration, Instant};

use tarski_auth::{ClusterCa, NodeIdentity};
use tarski_auth::ca::DEFAULT_NODE_CERT_TTL_HOURS;
use tarski_proto::{
    JobChannel, LocalRequest, LocalResponse, NodeRole, PeerRpcRequest, RaftRole, read_frame,
    write_frame,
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
    assert!(leader_after.is_some(), "quorum must elect leader after full restart");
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

    join_cluster(dir2.path(), "macbook-learner", &addr2, &tok, NodeRole::Workstation)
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
        .issue_for_identity(&rogue_id, &["127.0.0.1".into()], DEFAULT_NODE_CERT_TTL_HOURS)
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
