use std::fs;
use std::path::Path;

use rcgen::{
    BasicConstraints, CertificateParams, CertificateSigningRequestParams, DistinguishedName,
    DnType, ExtendedKeyUsagePurpose, IsCa, Issuer, KeyPair, KeyUsagePurpose, PKCS_ED25519,
    PublicKeyData,
};
use tarski_proto::{ClusterId, NodeId};
use time::{Duration, OffsetDateTime};

use crate::AuthError;
use crate::identity::{NodeIdentity, set_dir_permissions_0700, write_secret_file};

pub const DEFAULT_NODE_CERT_TTL_HOURS: i64 = 24 * 30; // 30 days (auto-renewable)

#[derive(Debug, Clone)]
pub struct IssuedNodeCert {
    pub ca_cert_pem: String,
    pub node_cert_pem: String,
    pub cluster_id: ClusterId,
}

/// Offline-capable Ed25519 Cluster Root CA persisted under `<data_dir>/identity/ca.{crt,key}`.
pub struct ClusterCa {
    cluster_id: ClusterId,
    ca_cert_pem: String,
    ca_key_pem: String,
}

/// Compute an X.509 `(not_before, not_after)` window tolerant of bare-metal/VM first-boot
/// unsynced RTC clocks (e.g. 1970-01-01 before NTP sets the wall clock).
///
/// - `not_before` is anchored at the Unix epoch (`1970-01-01T00:00:00Z`) so peers booted before
///   NTP sync never reject valid cluster certs as `NotValidYet`.
/// - When `now` is synced (`year >= 2025`), `not_after = now + ttl` (normal rotation window).
/// - When `now` is pre-NTP (`year < 2025`), `not_after` is floored to `2038-01-01T00:00:00Z`
///   so jumping the clock forward via NTP never invalidates first-boot CA/node certificates.
pub(crate) fn cert_validity_window(
    now: OffsetDateTime,
    ttl: Duration,
) -> (OffsetDateTime, OffsetDateTime) {
    let not_before = OffsetDateTime::UNIX_EPOCH;
    let raw_after = now + ttl;
    let not_after = if now.year() < 2025 {
        let floor = OffsetDateTime::from_unix_timestamp(2_145_916_800) // 2038-01-01T00:00:00Z
            .unwrap_or(raw_after);
        if raw_after > floor { raw_after } else { floor }
    } else {
        raw_after
    };
    (not_before, not_after)
}

impl ClusterCa {
    /// Generate a brand-new Cluster Root CA.
    pub fn generate(cluster_name: &str) -> Result<Self, AuthError> {
        let kp = KeyPair::generate_for(&PKCS_ED25519)?;
        let mut params = CertificateParams::default();
        params.is_ca = IsCa::Ca(BasicConstraints::Constrained(0));
        params.key_usages = vec![KeyUsagePurpose::KeyCertSign, KeyUsagePurpose::CrlSign];
        let mut dn = DistinguishedName::new();
        dn.push(
            DnType::CommonName,
            format!("Tarski Cluster CA ({cluster_name})"),
        );
        dn.push(DnType::OrganizationName, "Tarski OS");
        params.distinguished_name = dn;
        let (not_before, not_after) =
            cert_validity_window(OffsetDateTime::now_utc(), Duration::days(3650));
        params.not_before = not_before;
        params.not_after = not_after;

        let cert = params.self_signed(&kp)?;
        let cluster_id = ClusterId::from_ca_der(cert.der().as_ref());
        Ok(Self {
            cluster_id,
            ca_cert_pem: cert.pem(),
            ca_key_pem: kp.serialize_pem(),
        })
    }

    pub fn save_to_dir(&self, identity_dir: &Path) -> Result<(), AuthError> {
        fs::create_dir_all(identity_dir)?;
        set_dir_permissions_0700(identity_dir)?;
        fs::write(identity_dir.join("ca.crt"), self.ca_cert_pem.as_bytes())?;
        write_secret_file(&identity_dir.join("ca.key"), self.ca_key_pem.as_bytes())?;
        Ok(())
    }

    pub fn load_from_dir(identity_dir: &Path) -> Result<Self, AuthError> {
        let ca_cert_pem = fs::read_to_string(identity_dir.join("ca.crt"))?;
        let ca_key_pem = fs::read_to_string(identity_dir.join("ca.key"))?;
        let ca_der = pem_to_single_der(&ca_cert_pem)?;
        let cluster_id = ClusterId::from_ca_der(&ca_der);
        // Validate reloadability immediately.
        let kp = KeyPair::from_pem(&ca_key_pem)?;
        let _ = Issuer::from_ca_cert_pem(&ca_cert_pem, kp)?;
        Ok(Self {
            cluster_id,
            ca_cert_pem,
            ca_key_pem,
        })
    }

    pub fn cluster_id(&self) -> ClusterId {
        self.cluster_id
    }

    pub fn ca_cert_pem(&self) -> &str {
        &self.ca_cert_pem
    }

    /// Issue a leaf mTLS certificate directly for a local node identity (used during `cluster init`).
    pub fn issue_for_identity(
        &self,
        identity: &NodeIdentity,
        extra_sans: &[String],
        ttl_hours: i64,
    ) -> Result<IssuedNodeCert, AuthError> {
        let csr_pem = create_node_csr(identity, extra_sans)?;
        self.issue_from_csr(identity.node_id(), &csr_pem, extra_sans, ttl_hours)
    }

    /// Verify CSR proof-of-possession against `expected_node_id` and issue a Cluster CA-signed
    /// mutual-TLS leaf certificate containing `<node_id>.tarski.internal` in its DNS SAN.
    pub fn issue_from_csr(
        &self,
        expected_node_id: NodeId,
        csr_pem: &str,
        extra_sans: &[String],
        ttl_hours: i64,
    ) -> Result<IssuedNodeCert, AuthError> {
        let csr = CertificateSigningRequestParams::from_pem(csr_pem)?;

        // Verify the CSR's Ed25519 public key strictly matches the claimed NodeId.
        let raw_pub = csr.public_key.der_bytes();
        if csr.public_key.algorithm() != &PKCS_ED25519
            || raw_pub.len() != 32
            || raw_pub != expected_node_id.as_bytes()
        {
            return Err(AuthError::CsrMismatch(format!(
                "CSR public key does not match claimed {}",
                expected_node_id.short()
            )));
        }

        // Rebuild leaf parameters authoritatively on the CA (never trusting arbitrary CA/EKU flags in CSR).
        let mut sans = vec![
            expected_node_id.san_dns_name(),
            "localhost".to_string(),
            "127.0.0.1".to_string(),
            "::1".to_string(),
        ];
        for san in extra_sans {
            if !san.is_empty() && !sans.contains(san) {
                sans.push(san.clone());
            }
        }

        let mut params = CertificateParams::new(sans)?;
        params.is_ca = IsCa::ExplicitNoCa;
        params.key_usages = vec![KeyUsagePurpose::DigitalSignature];
        params.extended_key_usages = vec![
            ExtendedKeyUsagePurpose::ServerAuth,
            ExtendedKeyUsagePurpose::ClientAuth,
        ];
        let mut dn = DistinguishedName::new();
        dn.push(DnType::CommonName, expected_node_id.to_string());
        dn.push(DnType::OrganizationName, "Tarski OS");
        params.distinguished_name = dn;
        let (not_before, not_after) =
            cert_validity_window(OffsetDateTime::now_utc(), Duration::hours(ttl_hours.max(1)));
        params.not_before = not_before;
        params.not_after = not_after;

        let ca_kp = KeyPair::from_pem(&self.ca_key_pem)?;
        let issuer = Issuer::from_ca_cert_pem(&self.ca_cert_pem, ca_kp)?;
        let leaf = params.signed_by(&csr.public_key, &issuer)?;

        Ok(IssuedNodeCert {
            ca_cert_pem: self.ca_cert_pem.clone(),
            node_cert_pem: leaf.pem(),
            cluster_id: self.cluster_id,
        })
    }
}

/// Create a PKCS#10 CSR signed by `identity`'s Ed25519 private key.
pub fn create_node_csr(
    identity: &NodeIdentity,
    extra_sans: &[String],
) -> Result<String, AuthError> {
    let mut sans = vec![identity.node_id().san_dns_name()];
    for s in extra_sans {
        if !s.is_empty() && !sans.contains(s) {
            sans.push(s.clone());
        }
    }
    let mut params = CertificateParams::new(sans)?;
    let mut dn = DistinguishedName::new();
    dn.push(DnType::CommonName, identity.node_id().to_string());
    params.distinguished_name = dn;
    let kp = identity.rcgen_key_pair()?;
    let csr = params.serialize_request(&kp)?;
    Ok(csr.pem()?)
}

pub fn save_node_cert_bundle(
    identity_dir: &Path,
    ca_cert_pem: &str,
    node_cert_pem: &str,
) -> Result<(), AuthError> {
    fs::create_dir_all(identity_dir)?;
    set_dir_permissions_0700(identity_dir)?;
    fs::write(identity_dir.join("ca.crt"), ca_cert_pem.as_bytes())?;
    fs::write(identity_dir.join("node.crt"), node_cert_pem.as_bytes())?;
    Ok(())
}

pub fn load_node_cert_bundle(
    identity_dir: &Path,
) -> Result<(String, String, ClusterId), AuthError> {
    let ca_cert_pem = fs::read_to_string(identity_dir.join("ca.crt"))?;
    let node_cert_pem = fs::read_to_string(identity_dir.join("node.crt"))?;
    let ca_der = pem_to_single_der(&ca_cert_pem)?;
    let cluster_id = ClusterId::from_ca_der(&ca_der);
    Ok((ca_cert_pem, node_cert_pem, cluster_id))
}

pub(crate) fn pem_to_single_der(pem_str: &str) -> Result<Vec<u8>, AuthError> {
    use rustls::pki_types::CertificateDer;
    use rustls::pki_types::pem::PemObject;
    let cert = CertificateDer::from_pem_slice(pem_str.as_bytes())
        .map_err(|e| AuthError::X509Parse(e.to_string()))?;
    Ok(cert.as_ref().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cert_validity_window_survives_unsynced_1970_boot_and_ntp_jump() {
        let epoch_1970 = OffsetDateTime::UNIX_EPOCH + Duration::seconds(60);
        let (nb, na) =
            cert_validity_window(epoch_1970, Duration::hours(DEFAULT_NODE_CERT_TTL_HOURS));
        assert_eq!(nb, OffsetDateTime::UNIX_EPOCH);
        assert!(
            na.year() >= 2038,
            "pre-NTP cert must survive jump to 2026+, got {na}"
        );

        // Normal synced clock preserves the exact TTL while keeping 1970 peer compatibility.
        let synced_2026 = OffsetDateTime::from_unix_timestamp(1_798_000_000).unwrap();
        let (nb2, na2) = cert_validity_window(synced_2026, Duration::hours(24 * 30));
        assert_eq!(nb2, OffsetDateTime::UNIX_EPOCH);
        assert_eq!(na2, synced_2026 + Duration::hours(24 * 30));
    }
}
