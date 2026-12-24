pub mod ca;
pub mod capability;
pub mod identity;
pub mod tls;
pub mod token;

pub use ca::{ClusterCa, IssuedNodeCert};
pub use capability::{attenuate_capability, sign_capability, verify_capability};
pub use identity::NodeIdentity;
pub use tls::{
    build_cas_tls_client_config, build_cas_tls_server_config, build_quinn_client_config,
    build_quinn_enroll_client_config, build_quinn_server_config, ensure_crypto_provider,
    extract_peer_node_id,
};
pub use token::{JoinToken, generate_join_token, parse_join_token};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum AuthError {
    #[error("i/o error: {0}")]
    Io(#[from] std::io::Error),
    #[error("certificate error: {0}")]
    Rcgen(#[from] rcgen::Error),
    #[error("tls error: {0}")]
    Rustls(#[from] rustls::Error),
    #[error("quic tls config error: {0}")]
    QuinnTls(#[from] quinn::crypto::rustls::NoInitialCipherSuite),
    #[error("key parse error: {0}")]
    KeyParse(String),
    #[error("x509 parse error: {0}")]
    X509Parse(String),
    #[error("csr proof-of-possession mismatch: {0}")]
    CsrMismatch(String),
    #[error("invalid join token: {0}")]
    InvalidJoinToken(String),
    #[error("peer certificate missing valid NodeId SAN")]
    MissingNodeIdSan,
}
