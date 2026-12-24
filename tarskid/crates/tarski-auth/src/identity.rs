use std::fs;
use std::path::Path;

use ed25519_dalek::pkcs8::DecodePrivateKey;
use ed25519_dalek::{Signature, Signer, SigningKey, VerifyingKey};
use rcgen::{KeyPair, PKCS_ED25519};
use tarski_proto::NodeId;

use crate::AuthError;

/// Persistent Ed25519 node identity shared across X.509 mTLS certificates and capability signing.
pub struct NodeIdentity {
    node_id: NodeId,
    signing_key: SigningKey,
    key_pem: String,
}

impl NodeIdentity {
    /// Generate a fresh Ed25519 identity using the OS CSPRNG.
    pub fn generate() -> Result<Self, AuthError> {
        let kp = KeyPair::generate_for(&PKCS_ED25519)?;
        let pem = kp.serialize_pem();
        Self::from_pkcs8_pem(&pem)
    }

    /// Load an Ed25519 identity from PKCS#8 PEM.
    pub fn from_pkcs8_pem(pem: &str) -> Result<Self, AuthError> {
        let signing_key = SigningKey::from_pkcs8_pem(pem)
            .map_err(|e| AuthError::KeyParse(e.to_string()))?;
        let verifying: VerifyingKey = signing_key.verifying_key();
        let node_id = NodeId::from_bytes(verifying.to_bytes());
        Ok(Self {
            node_id,
            signing_key,
            key_pem: pem.to_string(),
        })
    }

    /// Save the private key with restrictive `0600` permissions on Unix.
    pub fn save_to_dir(&self, identity_dir: &Path) -> Result<(), AuthError> {
        fs::create_dir_all(identity_dir)?;
        set_dir_permissions_0700(identity_dir)?;
        let key_path = identity_dir.join("node.key");
        write_secret_file(&key_path, self.key_pem.as_bytes())?;
        Ok(())
    }

    /// Load `<identity_dir>/node.key`.
    pub fn load_from_dir(identity_dir: &Path) -> Result<Self, AuthError> {
        let pem = fs::read_to_string(identity_dir.join("node.key"))?;
        Self::from_pkcs8_pem(&pem)
    }

    pub fn node_id(&self) -> NodeId {
        self.node_id
    }

    pub fn key_pem(&self) -> &str {
        &self.key_pem
    }

    pub fn rcgen_key_pair(&self) -> Result<KeyPair, AuthError> {
        Ok(KeyPair::from_pem(&self.key_pem)?)
    }

    pub fn sign(&self, msg: &[u8]) -> Signature {
        self.signing_key.sign(msg)
    }
}

pub(crate) fn set_dir_permissions_0700(path: &Path) -> Result<(), std::io::Error> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}

pub(crate) fn write_secret_file(path: &Path, content: &[u8]) -> Result<(), std::io::Error> {
    fs::write(path, content)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}
