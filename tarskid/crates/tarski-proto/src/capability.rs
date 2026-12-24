use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::ids::{JobId, NodeId, TenantId, WorkspaceId};
use crate::wire::encode_cbor;

pub const CAPABILITY_DOMAIN_SEP: &[u8] = b"tarski-capability-v1\0";

#[derive(Debug, Error, Eq, PartialEq)]
pub enum CapabilityError {
    #[error("capability token expired at {exp_unix_s} (now={now_unix_s})")]
    Expired { exp_unix_s: u64, now_unix_s: u64 },
    #[error(
        "capability token revoked: token rev_epoch={token_epoch} < cluster rev_epoch={cluster_epoch}"
    )]
    Revoked {
        token_epoch: u64,
        cluster_epoch: u64,
    },
    #[error("invalid signature")]
    InvalidSignature,
    #[error("attenuation violation: {0}")]
    AttenuationViolation(String),
    #[error("serialization failed: {0}")]
    Encoding(String),
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkspaceMode {
    Ro,
    Rw,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct WorkspaceGrant {
    pub id: WorkspaceId,
    pub mode: WorkspaceMode,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InferTier {
    Instant,
    SwarmBatch,
    HeavyReason,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct InferGrant {
    pub tiers: Vec<InferTier>,
    pub max_tokens: u64,
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxTier {
    /// Namespaces + Landlock + seccomp + cgroups v2 + nftables (Linux), or Seatbelt (macOS).
    TierA,
    /// Hardened KVM microVM (Linux) or Apple Virtualization.framework microVM (macOS).
    TierB,
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct ExecGrant {
    pub min_sandbox: SandboxTier,
    pub egress_allow: Vec<String>,
    pub max_wall_s: u64,
}

/// Attenuated claims carried inside an Ed25519-signed capability token (RFC-0001 §8.1).
#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct CapabilityClaims {
    pub tid: TenantId,
    pub jid: JobId,
    pub sub: String,
    pub ws: Vec<WorkspaceGrant>,
    pub infer: InferGrant,
    pub exec: ExecGrant,
    pub human_gates: Vec<String>,
    pub rev_epoch: u64,
    pub exp_unix_s: u64,
}

impl CapabilityClaims {
    /// Canonical domain-separated bytes signed by the issuing node.
    pub fn signing_bytes(&self) -> Result<Vec<u8>, CapabilityError> {
        let payload = encode_cbor(self).map_err(|e| CapabilityError::Encoding(e.to_string()))?;
        let mut out = Vec::with_capacity(CAPABILITY_DOMAIN_SEP.len() + payload.len());
        out.extend_from_slice(CAPABILITY_DOMAIN_SEP);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    /// Verify that `child` strictly narrows (or equals) `self` along every permission dimension.
    pub fn check_attenuation(&self, child: &Self) -> Result<(), CapabilityError> {
        if child.tid != self.tid {
            return Err(CapabilityError::AttenuationViolation(
                "tenant id cannot change".into(),
            ));
        }
        if child.jid != self.jid {
            return Err(CapabilityError::AttenuationViolation(
                "job id cannot change".into(),
            ));
        }
        if child.exp_unix_s > self.exp_unix_s {
            return Err(CapabilityError::AttenuationViolation(
                "expiry cannot exceed parent token".into(),
            ));
        }
        if child.rev_epoch < self.rev_epoch {
            return Err(CapabilityError::AttenuationViolation(
                "revocation epoch cannot decrease".into(),
            ));
        }
        // Workspace grants must be a subset with mode <= parent mode.
        for cws in &child.ws {
            let parent_ws = self.ws.iter().find(|p| p.id == cws.id).ok_or_else(|| {
                CapabilityError::AttenuationViolation(format!(
                    "workspace {} not granted by parent",
                    cws.id
                ))
            })?;
            if cws.mode > parent_ws.mode {
                return Err(CapabilityError::AttenuationViolation(format!(
                    "workspace {} mode escalated from {:?} to {:?}",
                    cws.id, parent_ws.mode, cws.mode
                )));
            }
        }
        // Inference tiers & token budget.
        let parent_tiers: BTreeSet<_> = self.infer.tiers.iter().copied().collect();
        for tier in &child.infer.tiers {
            if !parent_tiers.contains(tier) {
                return Err(CapabilityError::AttenuationViolation(format!(
                    "inference tier {:?} not granted by parent",
                    tier
                )));
            }
        }
        if child.infer.max_tokens > self.infer.max_tokens {
            return Err(CapabilityError::AttenuationViolation(
                "max_tokens cannot exceed parent".into(),
            ));
        }
        // Execution sandbox can only strengthen (TierA -> TierB), wall-time can only shrink,
        // and egress allowlist must be a subset.
        if child.exec.min_sandbox < self.exec.min_sandbox {
            return Err(CapabilityError::AttenuationViolation(
                "min_sandbox cannot weaken below parent".into(),
            ));
        }
        if child.exec.max_wall_s > self.exec.max_wall_s {
            return Err(CapabilityError::AttenuationViolation(
                "max_wall_s cannot exceed parent".into(),
            ));
        }
        let parent_egress: BTreeSet<_> = self.exec.egress_allow.iter().collect();
        for dest in &child.exec.egress_allow {
            if !parent_egress.contains(dest) {
                return Err(CapabilityError::AttenuationViolation(format!(
                    "egress destination '{dest}' not allowed by parent"
                )));
            }
        }
        // Human gates can only be added, never removed.
        let child_gates: BTreeSet<_> = child.human_gates.iter().collect();
        for gate in &self.human_gates {
            if !child_gates.contains(gate) {
                return Err(CapabilityError::AttenuationViolation(format!(
                    "human gate '{gate}' cannot be removed"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Serialize, Deserialize)]
pub struct SignedCapabilityToken {
    pub claims: CapabilityClaims,
    pub issuer: NodeId,
    pub signature: Vec<u8>,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_claims(ws: WorkspaceId) -> CapabilityClaims {
        CapabilityClaims {
            tid: TenantId::new(),
            jid: JobId::new(),
            sub: "agent_root".into(),
            ws: vec![WorkspaceGrant {
                id: ws,
                mode: WorkspaceMode::Rw,
            }],
            infer: InferGrant {
                tiers: vec![InferTier::Instant, InferTier::SwarmBatch],
                max_tokens: 200_000,
            },
            exec: ExecGrant {
                min_sandbox: SandboxTier::TierA,
                egress_allow: vec!["github.com:443".into(), "crates.io:443".into()],
                max_wall_s: 600,
            },
            human_gates: vec!["git_push".into()],
            rev_epoch: 3,
            exp_unix_s: 1_900_000_000,
        }
    }

    #[test]
    fn attenuation_allows_narrowing_and_rejects_widening() {
        let ws = WorkspaceId::new();
        let parent = sample_claims(ws);

        let mut narrowed = parent.clone();
        narrowed.sub = "agent_sub".into();
        narrowed.ws[0].mode = WorkspaceMode::Ro;
        narrowed.infer.tiers = vec![InferTier::Instant];
        narrowed.infer.max_tokens = 50_000;
        narrowed.exec.min_sandbox = SandboxTier::TierB;
        narrowed.exec.egress_allow = vec!["crates.io:443".into()];
        narrowed.exec.max_wall_s = 120;
        narrowed.human_gates.push("workspace_merge_main".into());
        narrowed.exp_unix_s -= 100;
        assert!(parent.check_attenuation(&narrowed).is_ok());

        let mut widened_egress = parent.clone();
        widened_egress
            .exec
            .egress_allow
            .push("evil.invalid:443".into());
        assert!(parent.check_attenuation(&widened_egress).is_err());

        let mut dropped_gate = parent.clone();
        dropped_gate.human_gates.clear();
        assert!(parent.check_attenuation(&dropped_gate).is_err());

        let mut weakened_sandbox = narrowed.clone();
        weakened_sandbox.exec.min_sandbox = SandboxTier::TierA;
        assert!(narrowed.check_attenuation(&weakened_sandbox).is_err());
    }
}
