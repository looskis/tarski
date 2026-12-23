use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use tarski_proto::{CapabilityClaims, CapabilityError, SignedCapabilityToken};

use crate::identity::NodeIdentity;

/// Sign capability claims with a node's Ed25519 identity.
pub fn sign_capability(
    issuer: &NodeIdentity,
    claims: CapabilityClaims,
) -> Result<SignedCapabilityToken, CapabilityError> {
    let msg = claims.signing_bytes()?;
    let sig = issuer.sign(&msg);
    Ok(SignedCapabilityToken {
        claims,
        issuer: issuer.node_id(),
        signature: sig.to_bytes().to_vec(),
    })
}

/// Verify cryptographic signature, expiration, and cluster revocation epoch.
pub fn verify_capability(
    token: &SignedCapabilityToken,
    cluster_rev_epoch: u64,
    now_unix_s: u64,
) -> Result<(), CapabilityError> {
    if token.claims.exp_unix_s <= now_unix_s {
        return Err(CapabilityError::Expired {
            exp_unix_s: token.claims.exp_unix_s,
            now_unix_s,
        });
    }
    if token.claims.rev_epoch < cluster_rev_epoch {
        return Err(CapabilityError::Revoked {
            token_epoch: token.claims.rev_epoch,
            cluster_epoch: cluster_rev_epoch,
        });
    }
    let vk = VerifyingKey::from_bytes(token.issuer.as_bytes())
        .map_err(|_| CapabilityError::InvalidSignature)?;
    let sig_bytes: [u8; 64] = token
        .signature
        .as_slice()
        .try_into()
        .map_err(|_| CapabilityError::InvalidSignature)?;
    let sig = Signature::from_bytes(&sig_bytes);
    let msg = token.claims.signing_bytes()?;
    vk.verify(&msg, &sig)
        .map_err(|_| CapabilityError::InvalidSignature)?;
    Ok(())
}

/// Verify `parent`, ensure `child_claims` strictly narrows `parent.claims`, and sign the attenuated token.
pub fn attenuate_capability(
    issuer: &NodeIdentity,
    parent: &SignedCapabilityToken,
    child_claims: CapabilityClaims,
    cluster_rev_epoch: u64,
    now_unix_s: u64,
) -> Result<SignedCapabilityToken, CapabilityError> {
    verify_capability(parent, cluster_rev_epoch, now_unix_s)?;
    parent.claims.check_attenuation(&child_claims)?;
    sign_capability(issuer, child_claims)
}
