use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use thiserror::Error;
use uuid::Uuid;

#[derive(Debug, Error)]
pub enum IdError {
    #[error("invalid prefix: expected '{expected}', got '{actual}'")]
    InvalidPrefix {
        expected: &'static str,
        actual: String,
    },
    #[error("invalid hex encoding: {0}")]
    InvalidHex(#[from] hex::FromHexError),
    #[error("invalid byte length: expected {expected}, got {actual}")]
    InvalidLength { expected: usize, actual: usize },
    #[error("invalid uuid: {0}")]
    InvalidUuid(#[from] uuid::Error),
}

fn parse_prefixed_32(s: &str, prefix: &'static str) -> Result<[u8; 32], IdError> {
    let hex_part = s
        .strip_prefix(prefix)
        .ok_or_else(|| IdError::InvalidPrefix {
            expected: prefix,
            actual: s.chars().take(16).collect(),
        })?;
    let bytes = hex::decode(hex_part)?;
    if bytes.len() != 32 {
        return Err(IdError::InvalidLength {
            expected: 32,
            actual: bytes.len(),
        });
    }
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

/// Canonical 32-byte Ed25519 public key identifying a node across mTLS, Raft, and storage.
///
/// Serializes as `"node_<64-hex>"` so it works identically as a map key in both JSON and CBOR.
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct NodeId(pub [u8; 32]);

impl NodeId {
    pub const PREFIX: &'static str = "node_";

    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// RFC 1035-compliant DNS SAN embedded in the node's mTLS X.509 certificate
    /// (`<32-hex>.<32-hex>.node.tarski.internal`, each label <= 63 chars).
    pub fn san_dns_name(&self) -> String {
        format!(
            "{}.{}.node.tarski.internal",
            hex::encode(&self.0[..16]),
            hex::encode(&self.0[16..])
        )
    }

    /// Extract a canonical `NodeId` from a certificate DNS SAN
    /// `<32-hex>.<32-hex>.node.tarski.internal`.
    pub fn from_san_dns_name(dns: &str) -> Result<Self, IdError> {
        let rest =
            dns.strip_suffix(".node.tarski.internal")
                .ok_or_else(|| IdError::InvalidPrefix {
                    expected: "*.*.node.tarski.internal",
                    actual: dns.to_string(),
                })?;
        let (hi, lo) = rest.split_once('.').ok_or_else(|| IdError::InvalidPrefix {
            expected: "<32-hex>.<32-hex>.node.tarski.internal",
            actual: dns.to_string(),
        })?;
        let mut bytes = hex::decode(hi)?;
        bytes.extend_from_slice(&hex::decode(lo)?);
        if bytes.len() != 32 {
            return Err(IdError::InvalidLength {
                expected: 32,
                actual: bytes.len(),
            });
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&bytes);
        Ok(Self(out))
    }

    /// Short human-readable form (`node_<12-hex>`).
    pub fn short(&self) -> String {
        format!("{}{}", Self::PREFIX, hex::encode(&self.0[..6]))
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", Self::PREFIX, hex::encode(self.0))
    }
}

impl fmt::Debug for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NodeId({})", self.short())
    }
}

impl FromStr for NodeId {
    type Err = IdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(parse_prefixed_32(s, Self::PREFIX)?))
    }
}

impl Serialize for NodeId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for NodeId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        NodeId::from_str(&s).map_err(serde::de::Error::custom)
    }
}

/// BLAKE3-256 fingerprint of the Cluster Root CA certificate DER.
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct ClusterId(pub [u8; 32]);

impl ClusterId {
    pub const PREFIX: &'static str = "cluster_";

    pub fn from_ca_der(ca_der: &[u8]) -> Self {
        Self(*blake3::hash(ca_der).as_bytes())
    }

    pub fn as_hex(&self) -> String {
        hex::encode(self.0)
    }

    pub fn from_hex(s: &str) -> Result<Self, IdError> {
        let bytes = hex::decode(s)?;
        if bytes.len() != 32 {
            return Err(IdError::InvalidLength {
                expected: 32,
                actual: bytes.len(),
            });
        }
        let mut out = [0u8; 32];
        out.copy_from_slice(&bytes);
        Ok(Self(out))
    }

    pub fn short(&self) -> String {
        format!("{}{}", Self::PREFIX, hex::encode(&self.0[..6]))
    }
}

impl fmt::Display for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", Self::PREFIX, hex::encode(self.0))
    }
}

impl fmt::Debug for ClusterId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ClusterId({})", self.short())
    }
}

impl FromStr for ClusterId {
    type Err = IdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(parse_prefixed_32(s, Self::PREFIX)?))
    }
}

impl Serialize for ClusterId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for ClusterId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        ClusterId::from_str(&s).map_err(serde::de::Error::custom)
    }
}

/// Canonical BLAKE3-256 content digest (`b3:<64-hex>`).
#[derive(Copy, Clone, Default, Eq, PartialEq, Ord, PartialOrd, Hash)]
pub struct Digest(pub [u8; 32]);

impl Digest {
    pub const PREFIX: &'static str = "b3:";

    pub fn hash(data: &[u8]) -> Self {
        Self(*blake3::hash(data).as_bytes())
    }

    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", Self::PREFIX, hex::encode(self.0))
    }
}

impl fmt::Debug for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Digest(b3:{})", hex::encode(&self.0[..6]))
    }
}

impl FromStr for Digest {
    type Err = IdError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(Self(parse_prefixed_32(s, Self::PREFIX)?))
    }
}

impl Serialize for Digest {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_string())
    }
}

impl<'de> Deserialize<'de> for Digest {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Digest::from_str(&s).map_err(serde::de::Error::custom)
    }
}

macro_rules! define_uuid_id {
    ($name:ident, $prefix:literal) => {
        #[derive(Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash)]
        pub struct $name(pub Uuid);

        impl $name {
            pub const PREFIX: &'static str = $prefix;

            pub fn new() -> Self {
                Self(Uuid::now_v7())
            }

            pub const fn from_uuid(u: Uuid) -> Self {
                Self(u)
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self(Uuid::nil())
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", Self::PREFIX, self.0)
            }
        }

        impl fmt::Debug for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}({})", stringify!($name), self)
            }
        }

        impl FromStr for $name {
            type Err = IdError;

            fn from_str(s: &str) -> Result<Self, Self::Err> {
                let raw = s.strip_prefix(Self::PREFIX).unwrap_or(s);
                Ok(Self(Uuid::parse_str(raw)?))
            }
        }

        impl Serialize for $name {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(&self.to_string())
            }
        }

        impl<'de> Deserialize<'de> for $name {
            fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                let s = String::deserialize(deserializer)?;
                Self::from_str(&s).map_err(serde::de::Error::custom)
            }
        }
    };
}

define_uuid_id!(TenantId, "tenant_");
define_uuid_id!(JobId, "job_");
define_uuid_id!(WorkspaceId, "ws_");
define_uuid_id!(SnapId, "snap_");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn node_id_roundtrips_str_san_and_json() {
        let id = NodeId::from_bytes([0xab; 32]);
        let s = id.to_string();
        assert_eq!(NodeId::from_str(&s).unwrap(), id);

        let san = id.san_dns_name();
        assert_eq!(NodeId::from_san_dns_name(&san).unwrap(), id);

        let digest = Digest::hash(b"tarski");
        assert_eq!(Digest::from_str(&digest.to_string()).unwrap(), digest);

        let job = JobId::new();
        assert_eq!(JobId::from_str(&job.to_string()).unwrap(), job);
    }
}
