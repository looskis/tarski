use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use openraft::AnyError;
use openraft::errors::{RPCError, ReplicationClosed, StreamingError, Unreachable};
use openraft::network::{RPCOption, RaftNetworkFactory, RaftNetworkV2};
use openraft::raft::{
    AppendEntriesRequest, AppendResult, SnapshotResponse, StreamAppendResult, VoteRequest,
    VoteResponse,
};
use serde::{Deserialize, Serialize};
use tarski_proto::{NodeId, RaftNodeInfo, decode_cbor, encode_cbor};

use crate::types::{Snapshot, SnapshotData, SnapshotMeta, TypeConfig, Vote};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Wire payload for OpenRaft v2 `full_snapshot` transfer over `tarski-ctrl/1`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullSnapshotRpc {
    pub vote: Vote,
    pub meta: SnapshotMeta,
    pub payload: Vec<u8>,
}

/// Transport abstraction implemented by `tarski-net`'s QUIC mTLS mesh (or in-memory test harnesses).
pub trait RaftRpcTransport: Send + Sync + 'static {
    fn send_append_entries<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>>;

    fn send_vote<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>>;

    fn send_pre_vote<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>>;

    fn send_install_snapshot<'a>(
        &'a self,
        target: NodeId,
        addr: &'a str,
        payload: Vec<u8>,
    ) -> BoxFuture<'a, Result<Vec<u8>, String>>;
}

fn rpc_unreachable(msg: impl std::fmt::Display) -> RPCError<TypeConfig> {
    RPCError::Unreachable(Unreachable::new(&AnyError::error(msg.to_string())))
}

fn stream_unreachable(msg: impl std::fmt::Display) -> StreamingError<TypeConfig> {
    StreamingError::Unreachable(Unreachable::new(&AnyError::error(msg.to_string())))
}

#[derive(Clone)]
pub struct RaftNetworkFactoryAdapter {
    transport: Arc<dyn RaftRpcTransport>,
}

impl RaftNetworkFactoryAdapter {
    pub fn new(transport: Arc<dyn RaftRpcTransport>) -> Self {
        Self { transport }
    }
}

pub struct RaftPeerClient {
    target: NodeId,
    addr: String,
    transport: Arc<dyn RaftRpcTransport>,
}

impl RaftNetworkFactory<TypeConfig> for RaftNetworkFactoryAdapter {
    type Network = RaftPeerClient;

    async fn new_client(&mut self, target: NodeId, node: &RaftNodeInfo) -> Self::Network {
        RaftPeerClient {
            target,
            addr: node.ctrl_addr.clone(),
            transport: self.transport.clone(),
        }
    }
}

impl RaftNetworkV2<TypeConfig> for RaftPeerClient {
    type SnapshotData = SnapshotData;

    async fn append_entries(
        &mut self,
        rpc: AppendEntriesRequest<TypeConfig>,
        _option: RPCOption,
    ) -> Result<AppendResult<TypeConfig>, RPCError<TypeConfig>> {
        let bytes = encode_cbor(&rpc).map_err(rpc_unreachable)?;
        let reply = self
            .transport
            .send_append_entries(self.target, &self.addr, bytes)
            .await
            .map_err(rpc_unreachable)?;
        let stream_res: StreamAppendResult<TypeConfig> =
            decode_cbor(&reply).map_err(rpc_unreachable)?;
        Ok(stream_res.map_err(Into::into))
    }

    async fn vote(
        &mut self,
        rpc: VoteRequest<TypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<TypeConfig>, RPCError<TypeConfig>> {
        let bytes = encode_cbor(&rpc).map_err(rpc_unreachable)?;
        let reply = self
            .transport
            .send_vote(self.target, &self.addr, bytes)
            .await
            .map_err(rpc_unreachable)?;
        decode_cbor(&reply).map_err(rpc_unreachable)
    }

    async fn pre_vote(
        &mut self,
        rpc: VoteRequest<TypeConfig>,
        _option: RPCOption,
    ) -> Result<VoteResponse<TypeConfig>, RPCError<TypeConfig>> {
        let bytes = encode_cbor(&rpc).map_err(rpc_unreachable)?;
        let reply = self
            .transport
            .send_pre_vote(self.target, &self.addr, bytes)
            .await
            .map_err(rpc_unreachable)?;
        decode_cbor(&reply).map_err(rpc_unreachable)
    }

    async fn full_snapshot(
        &mut self,
        vote: Vote,
        snapshot: Snapshot,
        cancel: impl Future<Output = ReplicationClosed> + openraft::OptionalSend + 'static,
        _option: RPCOption,
    ) -> Result<SnapshotResponse<TypeConfig>, StreamingError<TypeConfig>> {
        let req = FullSnapshotRpc {
            vote,
            meta: snapshot.meta,
            payload: snapshot.snapshot.into_inner(),
        };
        let bytes = encode_cbor(&req).map_err(stream_unreachable)?;
        let send_fut = self
            .transport
            .send_install_snapshot(self.target, &self.addr, bytes);

        tokio::select! {
            closed = cancel => Err(StreamingError::Closed(closed)),
            res = send_fut => {
                let reply = res.map_err(stream_unreachable)?;
                decode_cbor(&reply).map_err(stream_unreachable)
            }
        }
    }
}
