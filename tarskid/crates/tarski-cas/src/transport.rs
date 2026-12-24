use std::net::SocketAddr;
use std::time::Instant;

use rustls::pki_types::ServerName;
use serde::{Deserialize, Serialize};
use tarski_auth::{build_cas_tls_client_config, build_cas_tls_server_config};
use tarski_proto::{BlobManifest, CasPullResult, Digest, NodeId, read_frame, write_frame};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::watch;
use tokio_rustls::{TlsAcceptor, TlsConnector};
use tracing::{debug, warn};

use crate::store::{CasError, CasStore};

const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum CasBulkRequest {
    GetBlobChunks {
        manifest_digest: Digest,
        chunk_indices: Vec<u32>,
    },
    GetChunks {
        digests: Vec<Digest>,
    },
}

/// Dedicated mTLS 1.3 TCP bulk streaming server (`tarski-cas/1`, RFC-0001 §4).
///
/// Serves raw 4 MiB blob slices and FastCDC workspace chunks over kernel TCP + TLS 1.3 so
/// 40 Gbps USB4 / LAN links saturate multi-GB/s without head-of-line blocking `tarski-ctrl/1`.
pub struct CasBulkServer {
    local_addr: SocketAddr,
    task: tokio::task::JoinHandle<()>,
}

impl CasBulkServer {
    pub async fn start(
        bind_addr: SocketAddr,
        ca_cert_pem: &str,
        node_cert_pem: &str,
        node_key_pem: &str,
        store: CasStore,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> Result<Self, CasError> {
        let tls_cfg = build_cas_tls_server_config(ca_cert_pem, node_cert_pem, node_key_pem)?;
        let acceptor = TlsAcceptor::from(tls_cfg);
        let listener = TcpListener::bind(bind_addr).await?;
        let local_addr = listener.local_addr()?;

        let task = tokio::spawn(async move {
            let mut conns = tokio::task::JoinSet::new();
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => {
                        let Ok((tcp, _peer)) = accepted else { break; };
                        let _ = tcp.set_nodelay(true);
                        let acc = acceptor.clone();
                        let st = store.clone();
                        conns.spawn(async move {
                            let mut tls = match acc.accept(tcp).await {
                                Ok(s) => s,
                                Err(e) => {
                                    debug!("cas tls handshake rejected: {e}");
                                    return;
                                }
                            };
                            if let Err(e) = serve_cas_stream(&mut tls, &st).await {
                                debug!("cas bulk stream ended: {e}");
                            }
                        });
                    }
                }
            }
            conns.abort_all();
            while conns.join_next().await.is_some() {}
        });

        Ok(Self { local_addr, task })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub async fn stop(self) {
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), self.task).await;
    }
}

async fn write_chunk_ok<W: AsyncWriteExt + Unpin>(w: &mut W, bytes: &[u8]) -> Result<(), CasError> {
    let mut hdr = [0u8; 5];
    hdr[0] = STATUS_OK;
    hdr[1..5].copy_from_slice(&(bytes.len() as u32).to_be_bytes());
    w.write_all(&hdr).await?;
    w.write_all(bytes).await?;
    Ok(())
}

async fn write_chunk_err<W: AsyncWriteExt + Unpin>(w: &mut W, msg: &str) -> Result<(), CasError> {
    let b = msg.as_bytes();
    let mut hdr = [0u8; 5];
    hdr[0] = STATUS_ERR;
    hdr[1..5].copy_from_slice(&(b.len() as u32).to_be_bytes());
    w.write_all(&hdr).await?;
    w.write_all(b).await?;
    Ok(())
}

async fn read_chunk_frame<R: AsyncReadExt + Unpin>(r: &mut R) -> Result<Vec<u8>, CasError> {
    let mut hdr = [0u8; 5];
    r.read_exact(&mut hdr).await?;
    let status = hdr[0];
    let len = u32::from_be_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
    if len > 32 * 1024 * 1024 {
        return Err(CasError::Transfer(format!("chunk frame too large: {len}")));
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).await?;
    if status == STATUS_OK {
        Ok(buf)
    } else {
        let msg = String::from_utf8_lossy(&buf).into_owned();
        Err(CasError::Transfer(msg))
    }
}

async fn serve_cas_stream<S>(stream: &mut S, store: &CasStore) -> Result<(), CasError>
where
    S: AsyncReadExt + AsyncWriteExt + Unpin,
{
    let req: CasBulkRequest = read_frame(stream).await?;
    match req {
        CasBulkRequest::GetBlobChunks {
            manifest_digest,
            chunk_indices,
        } => {
            for idx in chunk_indices {
                let st = store.clone();
                let res =
                    tokio::task::spawn_blocking(move || st.read_blob_chunk(manifest_digest, idx))
                        .await
                        .map_err(|e| CasError::Transfer(e.to_string()))?;
                match res {
                    Ok(bytes) => write_chunk_ok(stream, &bytes).await?,
                    Err(e) => {
                        write_chunk_err(stream, &e.to_string()).await?;
                        break;
                    }
                }
            }
        }
        CasBulkRequest::GetChunks { digests } => {
            for digest in digests {
                let st = store.clone();
                let res = tokio::task::spawn_blocking(move || st.get_chunk(digest))
                    .await
                    .map_err(|e| CasError::Transfer(e.to_string()))?;
                match res {
                    Ok(Some(bytes)) => write_chunk_ok(stream, &bytes).await?,
                    Ok(None) => {
                        write_chunk_err(stream, &format!("chunk {digest} missing")).await?;
                        break;
                    }
                    Err(e) => {
                        write_chunk_err(stream, &e.to_string()).await?;
                        break;
                    }
                }
            }
        }
    }
    stream.flush().await?;
    Ok(())
}

/// Authenticated mTLS 1.3 TCP bulk client (`tarski-cas/1`).
#[derive(Clone)]
pub struct CasBulkClient {
    connector: TlsConnector,
}

impl CasBulkClient {
    pub fn new(
        ca_cert_pem: &str,
        node_cert_pem: &str,
        node_key_pem: &str,
    ) -> Result<Self, CasError> {
        let tls_cfg = build_cas_tls_client_config(ca_cert_pem, node_cert_pem, node_key_pem)?;
        Ok(Self {
            connector: TlsConnector::from(tls_cfg),
        })
    }

    async fn connect(
        &self,
        peer_id: NodeId,
        peer_cas_addr: &str,
    ) -> Result<tokio_rustls::client::TlsStream<TcpStream>, CasError> {
        let tcp = TcpStream::connect(peer_cas_addr).await?;
        let _ = tcp.set_nodelay(true);
        let sni = ServerName::try_from(peer_id.san_dns_name())
            .map_err(|e| CasError::Transfer(format!("invalid peer SNI: {e}")))?;
        let tls = self.connector.connect(sni, tcp).await?;
        Ok(tls)
    }

    /// Pull all missing 4 MiB chunks of `manifest` from `peer_cas_addr`, BLAKE3-verifying every
    /// chunk before direct-offset `pwrite` into the preallocated blob, then atomically commit.
    pub async fn pull_blob(
        &self,
        store: &CasStore,
        peer_id: NodeId,
        peer_cas_addr: &str,
        manifest: &BlobManifest,
    ) -> Result<CasPullResult, CasError> {
        let start = Instant::now();
        let total_chunks = manifest.chunks.len() as u32;

        if store.has_blob(manifest.manifest_digest) {
            return Ok(CasPullResult {
                manifest_digest: manifest.manifest_digest,
                total_bytes: manifest.total_bytes,
                transferred_bytes: 0,
                chunks_fetched: 0,
                chunks_reused: total_chunks,
                elapsed_ms: start.elapsed().as_millis() as u64,
                throughput_mb_s: 0.0,
                materialized_path: None,
            });
        }

        let st_prep = store.clone();
        let m_prep = manifest.clone();
        let missing = tokio::task::spawn_blocking(move || st_prep.prepare_staging_blob(&m_prep))
            .await
            .map_err(|e| CasError::Transfer(e.to_string()))??;
        let reused = total_chunks.saturating_sub(missing.len() as u32);
        let mut transferred_bytes = 0u64;

        if !missing.is_empty() {
            let mut tls = self.connect(peer_id, peer_cas_addr).await?;
            write_frame(
                &mut tls,
                &CasBulkRequest::GetBlobChunks {
                    manifest_digest: manifest.manifest_digest,
                    chunk_indices: missing.clone(),
                },
            )
            .await?;

            for idx in &missing {
                let bytes = read_chunk_frame(&mut tls).await?;
                transferred_bytes += bytes.len() as u64;
                let st_w = store.clone();
                let m_w = manifest.clone();
                let idx_copy = *idx;
                tokio::task::spawn_blocking(move || {
                    st_w.write_staging_chunk(&m_w, idx_copy, &bytes)
                })
                .await
                .map_err(|e| CasError::Transfer(e.to_string()))??;
            }
            let _ = tls.shutdown().await;
        }

        let st_fin = store.clone();
        let m_fin = manifest.clone();
        tokio::task::spawn_blocking(move || st_fin.finalize_staging_blob(&m_fin))
            .await
            .map_err(|e| CasError::Transfer(e.to_string()))??;

        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64().max(0.000_1);
        let throughput_mb_s = (transferred_bytes as f64) / (1024.0 * 1024.0) / secs;

        Ok(CasPullResult {
            manifest_digest: manifest.manifest_digest,
            total_bytes: manifest.total_bytes,
            transferred_bytes,
            chunks_fetched: missing.len() as u32,
            chunks_reused: reused,
            elapsed_ms: elapsed.as_millis() as u64,
            throughput_mb_s,
            materialized_path: None,
        })
    }

    /// Pull a batch of missing FastCDC workspace chunks from `peer_cas_addr` into `store`,
    /// verifying each chunk's BLAKE3 digest on arrival.
    pub async fn pull_chunks(
        &self,
        store: &CasStore,
        peer_id: NodeId,
        peer_cas_addr: &str,
        digests: &[Digest],
    ) -> Result<(u32, u32, u64), CasError> {
        let mut missing = Vec::new();
        let mut skipped = 0u32;
        for &d in digests {
            if store.has_chunk(d) {
                skipped += 1;
            } else {
                missing.push(d);
            }
        }
        if missing.is_empty() {
            return Ok((0, skipped, 0));
        }

        let mut tls = self.connect(peer_id, peer_cas_addr).await?;
        write_frame(
            &mut tls,
            &CasBulkRequest::GetChunks {
                digests: missing.clone(),
            },
        )
        .await?;

        let mut bytes_fetched = 0u64;
        for expected in &missing {
            let data = read_chunk_frame(&mut tls).await?;
            bytes_fetched += data.len() as u64;
            let st = store.clone();
            let exp = *expected;
            tokio::task::spawn_blocking(move || st.put_chunk_verified(exp, &data))
                .await
                .map_err(|e| CasError::Transfer(e.to_string()))??;
        }
        if let Err(e) = tls.shutdown().await {
            warn!("cas chunk pull close notice: {e}");
        }
        Ok((missing.len() as u32, skipped, bytes_fetched))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tarski_auth::ca::DEFAULT_NODE_CERT_TTL_HOURS;
    use tarski_auth::{ClusterCa, NodeIdentity};

    #[tokio::test]
    async fn mtls_tcp_bulk_server_streams_and_verifies_multi_chunk_blob() {
        let ca = ClusterCa::generate("cas-test").unwrap();
        let id1 = NodeIdentity::generate().unwrap();
        let id2 = NodeIdentity::generate().unwrap();
        let c1 = ca
            .issue_for_identity(&id1, &["127.0.0.1".into()], DEFAULT_NODE_CERT_TTL_HOURS)
            .unwrap();
        let c2 = ca
            .issue_for_identity(&id2, &["127.0.0.1".into()], DEFAULT_NODE_CERT_TTL_HOURS)
            .unwrap();

        let d1 = tempfile::tempdir().unwrap();
        let d2 = tempfile::tempdir().unwrap();
        let store1 = CasStore::open(d1.path()).unwrap();
        let store2 = CasStore::open(d2.path()).unwrap();

        // 10 MiB test blob (3 chunks).
        let src = d1.path().join("weights.gguf");
        let payload: Vec<u8> = (0..(10 * 1024 * 1024))
            .map(|i| ((i * 31) % 256) as u8)
            .collect();
        fs::write(&src, &payload).unwrap();
        let (manifest, _) = store1.import_blob(&src, None).unwrap();

        let (tx, rx) = watch::channel(false);
        let server = CasBulkServer::start(
            "127.0.0.1:0".parse().unwrap(),
            &c1.ca_cert_pem,
            &c1.node_cert_pem,
            id1.key_pem(),
            store1.clone(),
            rx,
        )
        .await
        .unwrap();

        let client = CasBulkClient::new(&c2.ca_cert_pem, &c2.node_cert_pem, id2.key_pem()).unwrap();
        let res = client
            .pull_blob(
                &store2,
                id1.node_id(),
                &server.local_addr().to_string(),
                &manifest,
            )
            .await
            .unwrap();
        assert_eq!(res.chunks_fetched, 3);
        assert_eq!(res.transferred_bytes, payload.len() as u64);
        assert!(store2.has_blob(manifest.manifest_digest));
        assert_eq!(
            fs::read(store2.blob_path(manifest.manifest_digest)).unwrap(),
            payload
        );

        // Second pull is 100% deduplicated (0 bytes transferred).
        let res2 = client
            .pull_blob(
                &store2,
                id1.node_id(),
                &server.local_addr().to_string(),
                &manifest,
            )
            .await
            .unwrap();
        assert_eq!(res2.chunks_fetched, 0);
        assert_eq!(res2.chunks_reused, 3);

        let _ = tx.send(true);
        server.stop().await;
    }
}
