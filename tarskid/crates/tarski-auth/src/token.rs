use rand::RngExt;
use tarski_proto::{ClusterId, Digest};

use crate::AuthError;

const JOIN_PREFIX: &str = "tarski_join_";

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct JoinToken {
    pub raw: String,
    pub cluster_id: ClusterId,
    pub leader_addr: String,
    pub token_hash: Digest,
}

/// Generate a single-use enrollment token pinning the Cluster Root CA fingerprint and leader address:
/// `tarski_join_<64-hex-cluster-id>_<64-hex-secret>@<leader-addr>`.
pub fn generate_join_token(cluster_id: ClusterId, leader_addr: &str) -> JoinToken {
    let mut secret = [0u8; 32];
    rand::rng().fill(&mut secret);
    let secret_hex = hex::encode(secret);
    let body = format!("{JOIN_PREFIX}{}_{secret_hex}", cluster_id.as_hex());
    let token_hash = Digest::hash(body.as_bytes());
    let raw = format!("{body}@{leader_addr}");
    JoinToken {
        raw,
        cluster_id,
        leader_addr: leader_addr.to_string(),
        token_hash,
    }
}

/// Parse and validate a join token string.
pub fn parse_join_token(raw: &str) -> Result<JoinToken, AuthError> {
    let (body, leader_addr) = raw
        .rsplit_once('@')
        .ok_or_else(|| AuthError::InvalidJoinToken("missing '@<leader-addr>' suffix".into()))?;
    if leader_addr.is_empty() {
        return Err(AuthError::InvalidJoinToken("empty leader address".into()));
    }
    let rest = body
        .strip_prefix(JOIN_PREFIX)
        .ok_or_else(|| AuthError::InvalidJoinToken("missing 'tarski_join_' prefix".into()))?;
    let (cluster_hex, secret_hex) = rest
        .split_once('_')
        .ok_or_else(|| AuthError::InvalidJoinToken("missing cluster/secret separator".into()))?;
    let cluster_id = ClusterId::from_hex(cluster_hex)
        .map_err(|e| AuthError::InvalidJoinToken(format!("bad cluster fingerprint: {e}")))?;
    let secret_bytes = hex::decode(secret_hex)
        .map_err(|e| AuthError::InvalidJoinToken(format!("bad secret hex: {e}")))?;
    if secret_bytes.len() != 32 {
        return Err(AuthError::InvalidJoinToken(
            "secret must be 32 random bytes".into(),
        ));
    }
    let token_hash = Digest::hash(body.as_bytes());
    Ok(JoinToken {
        raw: raw.to_string(),
        cluster_id,
        leader_addr: leader_addr.to_string(),
        token_hash,
    })
}

/// Extract the hashable secret body (`tarski_join_<cluster>_<secret>`) from either a full
/// `body@addr` token or a bare `body`.
pub fn hash_join_token(raw: &str) -> Result<Digest, AuthError> {
    let body = raw.rsplit_once('@').map(|(b, _)| b).unwrap_or(raw);
    if !body.starts_with(JOIN_PREFIX) {
        return Err(AuthError::InvalidJoinToken(
            "missing 'tarski_join_' prefix".into(),
        ));
    }
    Ok(Digest::hash(body.as_bytes()))
}
