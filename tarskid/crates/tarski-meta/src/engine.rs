use std::collections::{BTreeMap, BTreeSet};
use std::io::Cursor;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use openraft::async_runtime::WatchReceiver;
use openraft::raft::{AppendEntriesRequest, StreamAppendResult, VoteRequest};
use openraft::{Config, RaftMetrics, SnapshotPolicy};
use tarski_proto::{
    MetaCommand, MetaResponse, NodeId, RaftNodeInfo, RaftRole, decode_cbor, encode_cbor,
};
use thiserror::Error;

use crate::log_store::SqliteLogStore;
use crate::network::{FullSnapshotRpc, RaftNetworkFactoryAdapter, RaftRpcTransport};
use crate::state_machine::{MetaReader, SqliteStateMachine};
use crate::types::{Raft, Snapshot, TypeConfig};

#[derive(Debug, Error)]
pub enum MetaError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("raft config error: {0}")]
    Config(String),
    #[error("raft error: {0}")]
    Raft(String),
    #[error("serialization error: {0}")]
    Codec(String),
    #[error("not leader (current leader: {0:?})")]
    NotLeader(Option<NodeId>),
}

/// High-level embedded OpenRaft + SQLite WAL metadata engine.
#[derive(Clone)]
pub struct MetaEngine {
    node_id: NodeId,
    raft: Raft,
    reader: MetaReader,
}

impl MetaEngine {
    /// Open or create `<meta_dir>/{raft_log.db,meta.db}` and start the OpenRaft instance.
    pub async fn start(
        node_id: NodeId,
        meta_dir: &Path,
        transport: Arc<dyn RaftRpcTransport>,
    ) -> Result<Self, MetaError> {
        let log_store = SqliteLogStore::open(meta_dir)?;
        let sm = SqliteStateMachine::open(meta_dir)?;
        let reader = sm.reader();

        let cfg = Config {
            cluster_name: "tarski".to_string(),
            heartbeat_interval: 200,
            election_timeout_min: 600,
            election_timeout_max: 1200,
            snapshot_policy: SnapshotPolicy::LogsSinceLast(2_000),
            max_in_snapshot_log_to_keep: 200,
            enable_pre_vote: Some(true),
            ..Default::default()
        };
        let cfg = Arc::new(
            cfg.validate()
                .map_err(|e| MetaError::Config(e.to_string()))?,
        );

        let network = RaftNetworkFactoryAdapter::new(transport);
        let raft = Raft::new(node_id, cfg, network, log_store, sm)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;

        Ok(Self {
            node_id,
            raft,
            reader,
        })
    }

    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    pub fn raft(&self) -> &Raft {
        &self.raft
    }

    pub fn reader(&self) -> &MetaReader {
        &self.reader
    }

    /// Initialize a brand-new 1-node cluster (only called once during `tarskid init`).
    pub async fn initialize_single_node(&self, self_info: RaftNodeInfo) -> Result<(), MetaError> {
        let mut members = BTreeMap::new();
        members.insert(self.node_id, self_info);
        self.raft
            .initialize(members)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        Ok(())
    }

    /// Snapshot the latest OpenRaft metrics for status and membership inspection.
    pub fn metrics(&self) -> RaftMetrics<TypeConfig> {
        self.raft.metrics().borrow_watched().clone()
    }

    /// Wait until this node observes a known Raft leader (or timeout).
    pub async fn wait_for_leader(&self, timeout: Duration) -> Option<NodeId> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut rx = self.raft.metrics();
        loop {
            if let Some(leader) = rx.borrow_watched().current_leader {
                return Some(leader);
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return None;
            }
            if tokio::time::timeout(remaining, rx.changed()).await.is_err() {
                return rx.borrow_watched().current_leader;
            }
        }
    }

    /// Return current Raft leader `NodeId` if known.
    pub fn current_leader(&self) -> Option<NodeId> {
        self.raft.metrics().borrow_watched().current_leader
    }

    /// Wait (event-driven on OpenRaft's metrics watch channel, bounded by `timeout`) until a
    /// local state-machine predicate becomes true (used for follower/learner read-after-write
    /// visibility after forwarded writes or cross-node RPCs).
    pub async fn wait_for_local_state<F>(&self, timeout: Duration, mut pred: F) -> bool
    where
        F: FnMut(&MetaReader) -> bool,
    {
        if pred(&self.reader) {
            return true;
        }
        let deadline = tokio::time::Instant::now() + timeout;
        let mut rx = self.raft.metrics();
        loop {
            if pred(&self.reader) {
                return true;
            }
            let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
            if remaining.is_zero() {
                return pred(&self.reader);
            }
            // Wait for the next Raft metrics/apply update (capped at 25 ms so a racing apply
            // between `pred()` and `changed()` can never stall until `deadline`).
            let step = remaining.min(Duration::from_millis(25));
            let _ = tokio::time::timeout(step, rx.changed()).await;
        }
    }

    /// Submit a durable state-machine command on the Raft leader.
    pub async fn write(&self, cmd: MetaCommand) -> Result<MetaResponse, MetaError> {
        match self.raft.client_write(cmd).await {
            Ok(resp) => Ok(resp.data),
            Err(err) => {
                if let Some(fwd) = err.forward_to_leader() {
                    let leader = fwd.leader_id.or_else(|| self.current_leader());
                    return Err(MetaError::NotLeader(leader));
                }
                Err(MetaError::Raft(err.to_string()))
            }
        }
    }

    /// Add a peer as a Learner, optionally promoting it to Voter immediately.
    pub async fn add_peer(&self, info: RaftNodeInfo, role: RaftRole) -> Result<(), MetaError> {
        let peer_id = info.node_id;
        self.raft
            .add_learner(peer_id, info, true)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;

        if matches!(role, RaftRole::Voter) {
            self.promote_voter(peer_id).await?;
        }
        Ok(())
    }

    /// Promote an existing Learner node into the Raft Voter set (retaining existing learners).
    pub async fn promote_voter(&self, peer_id: NodeId) -> Result<(), MetaError> {
        let metrics = self.metrics();
        let mut voters: BTreeSet<NodeId> =
            metrics.membership_config.membership().voter_ids().collect();
        voters.insert(peer_id);
        self.raft
            .change_membership(voters, true)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        Ok(())
    }

    /// Handle inbound CBOR-encoded `AppendEntriesRequest` from a peer over `tarski-ctrl/1`.
    pub async fn handle_append_entries_bytes(&self, raw: &[u8]) -> Result<Vec<u8>, MetaError> {
        let req: AppendEntriesRequest<TypeConfig> =
            decode_cbor(raw).map_err(|e| MetaError::Codec(e.to_string()))?;
        let res = self
            .raft
            .append_entries(req)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        let wire: StreamAppendResult<TypeConfig> = res.map_err(Into::into);
        encode_cbor(&wire).map_err(|e| MetaError::Codec(e.to_string()))
    }

    /// Handle inbound CBOR-encoded `VoteRequest` from a peer over `tarski-ctrl/1`.
    pub async fn handle_vote_bytes(&self, raw: &[u8]) -> Result<Vec<u8>, MetaError> {
        let req: VoteRequest<TypeConfig> =
            decode_cbor(raw).map_err(|e| MetaError::Codec(e.to_string()))?;
        let res = self
            .raft
            .vote(req)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        encode_cbor(&res).map_err(|e| MetaError::Codec(e.to_string()))
    }

    /// Handle inbound CBOR-encoded `PreVote` request from a peer over `tarski-ctrl/1`.
    pub async fn handle_pre_vote_bytes(&self, raw: &[u8]) -> Result<Vec<u8>, MetaError> {
        let req: VoteRequest<TypeConfig> =
            decode_cbor(raw).map_err(|e| MetaError::Codec(e.to_string()))?;
        let res = self
            .raft
            .pre_vote(req)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        encode_cbor(&res).map_err(|e| MetaError::Codec(e.to_string()))
    }

    /// Handle inbound CBOR-encoded `FullSnapshotRpc` from a peer over `tarski-ctrl/1`.
    pub async fn handle_install_snapshot_bytes(&self, raw: &[u8]) -> Result<Vec<u8>, MetaError> {
        let req: FullSnapshotRpc = decode_cbor(raw).map_err(|e| MetaError::Codec(e.to_string()))?;
        let snap = Snapshot {
            meta: req.meta,
            snapshot: Cursor::new(req.payload),
        };
        let res = self
            .raft
            .install_full_snapshot(req.vote, snap)
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))?;
        encode_cbor(&res).map_err(|e| MetaError::Codec(e.to_string()))
    }

    /// Gracefully flush and stop OpenRaft background tasks.
    pub async fn shutdown(&self) -> Result<(), MetaError> {
        self.raft
            .shutdown()
            .await
            .map_err(|e| MetaError::Raft(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::BoxFuture;
    use tarski_proto::{
        JobChannel, JobEventKind, JobId, NodeProfile, NodeRole, TenantId, TenantRecord, now_unix_ms,
    };

    struct NoopTransport;

    impl RaftRpcTransport for NoopTransport {
        fn send_append_entries<'a>(
            &'a self,
            _: NodeId,
            _: &'a str,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
            Box::pin(async { Err("noop".into()) })
        }

        fn send_vote<'a>(
            &'a self,
            _: NodeId,
            _: &'a str,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
            Box::pin(async { Err("noop".into()) })
        }

        fn send_pre_vote<'a>(
            &'a self,
            _: NodeId,
            _: &'a str,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
            Box::pin(async { Err("noop".into()) })
        }

        fn send_install_snapshot<'a>(
            &'a self,
            _: NodeId,
            _: &'a str,
            _: Vec<u8>,
        ) -> BoxFuture<'a, Result<Vec<u8>, String>> {
            Box::pin(async { Err("noop".into()) })
        }
    }

    #[tokio::test]
    async fn single_node_raft_persists_tenants_and_jobs_across_restart() {
        let dir = tempfile::tempdir().unwrap();
        let meta_dir = dir.path().join("meta");
        let node_id = NodeId::from_bytes([0x42; 32]);
        let info = RaftNodeInfo {
            node_id,
            name: "mini-1".into(),
            ctrl_addr: "127.0.0.1:7420".into(),
            raft_role: RaftRole::Voter,
            profile: NodeProfile::detect_local(NodeRole::Worker),
            joined_at_ms: now_unix_ms(),
        };

        let tenant_id = TenantId::new();
        let job_id = JobId::new();
        {
            let eng = MetaEngine::start(node_id, &meta_dir, Arc::new(NoopTransport))
                .await
                .unwrap();
            eng.initialize_single_node(info.clone()).await.unwrap();
            assert_eq!(
                eng.wait_for_leader(Duration::from_secs(5)).await,
                Some(node_id)
            );

            eng.write(MetaCommand::UpsertTenant(TenantRecord {
                id: tenant_id,
                name: "personal".into(),
                quota_vram_mib: 12288,
                quota_storage_gib: 100,
                priority_weight: 10,
                created_at_ms: now_unix_ms(),
            }))
            .await
            .unwrap();

            eng.write(MetaCommand::CreateJob {
                id: job_id,
                tenant_id,
                title: "Voice task".into(),
                prompt: "Run benchmark soak".into(),
                channel: JobChannel::Voice,
                ts_ms: now_unix_ms(),
            })
            .await
            .unwrap();

            eng.write(MetaCommand::AppendJobEvent {
                job_id,
                kind: JobEventKind::Amended {
                    text: "Also capture thermal curve".into(),
                    channel: JobChannel::Text,
                },
                ts_ms: now_unix_ms(),
            })
            .await
            .unwrap();

            let rev = eng
                .write(MetaCommand::BumpRevocationEpoch {
                    reason: "test".into(),
                    ts_ms: now_unix_ms(),
                })
                .await
                .unwrap();
            assert_eq!(rev, MetaResponse::RevocationEpoch(2));
            eng.shutdown().await.unwrap();
        }

        // Restart cleanly from disk and verify exact state replay.
        let eng2 = MetaEngine::start(node_id, &meta_dir, Arc::new(NoopTransport))
            .await
            .unwrap();
        assert_eq!(
            eng2.wait_for_leader(Duration::from_secs(5)).await,
            Some(node_id)
        );
        assert_eq!(eng2.reader().rev_epoch().unwrap(), 2);
        let tenants = eng2.reader().list_tenants().unwrap();
        assert_eq!(tenants.len(), 1);
        assert_eq!(tenants[0].name, "personal");

        let job = eng2.reader().get_job(job_id).unwrap().unwrap();
        assert_eq!(job.events.len(), 2);
        assert_eq!(job.title, "Voice task");
        eng2.shutdown().await.unwrap();
    }
}
