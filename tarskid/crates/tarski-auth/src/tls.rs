use std::sync::{Arc, OnceLock};

use quinn::crypto::rustls::{QuicClientConfig, QuicServerConfig};
use rustls::client::WebPkiServerVerifier;
use rustls::client::danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier};
use rustls::crypto::CryptoProvider;
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName, UnixTime};
use rustls::server::WebPkiClientVerifier;
use rustls::{DigitallySignedStruct, RootCertStore, SignatureScheme};
use tarski_proto::{ALPN_CAS, ALPN_CTRL, ALPN_ENROLL, ClusterId, NodeId};
use x509_parser::extensions::GeneralName;
use x509_parser::prelude::FromDer;

use crate::AuthError;

static RING_PROVIDER: OnceLock<Arc<CryptoProvider>> = OnceLock::new();

/// Install and return the process-wide `ring` crypto provider for `rustls`.
#[allow(deprecated)]
pub fn ensure_crypto_provider() -> Arc<CryptoProvider> {
    RING_PROVIDER
        .get_or_init(|| {
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let _ = CryptoProvider::install_default(rustls::crypto::ring::default_provider());
            provider
        })
        .clone()
}

fn load_cert_der(pem: &str) -> Result<CertificateDer<'static>, AuthError> {
    CertificateDer::from_pem_slice(pem.as_bytes()).map_err(|e| AuthError::X509Parse(e.to_string()))
}

fn load_key_der(pem: &str) -> Result<PrivateKeyDer<'static>, AuthError> {
    PrivateKeyDer::from_pem_slice(pem.as_bytes()).map_err(|e| AuthError::KeyParse(e.to_string()))
}

/// Build the `quinn::ServerConfig` for `tarskid` listening on `:7420`.
///
/// Serves the full chain `[node_cert, ca_cert]` so joining peers using `ALPN_ENROLL` can verify
/// the Cluster Root CA fingerprint cryptographically on the first handshake.
///
/// TLS client verification is rooted strictly in `ca_cert_pem` with `allow_unauthenticated()`
/// solely for `ALPN_ENROLL`; the acceptor MUST reject any `ALPN_CTRL` connection without a
/// verified client certificate carrying a valid `<node_id>.tarski.internal` SAN.
pub fn build_quinn_server_config(
    ca_cert_pem: &str,
    node_cert_pem: &str,
    node_key_pem: &str,
) -> Result<quinn::ServerConfig, AuthError> {
    let provider = ensure_crypto_provider();
    let ca_der = load_cert_der(ca_cert_pem)?;
    let node_der = load_cert_der(node_cert_pem)?;
    let key_der = load_key_der(node_key_pem)?;

    let mut roots = RootCertStore::empty();
    roots.add(ca_der.clone())?;
    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
            .allow_unauthenticated()
            .build()
            .map_err(|e| AuthError::X509Parse(e.to_string()))?;

    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![node_der, ca_der], key_der)?;
    tls_cfg.alpn_protocols = vec![ALPN_CTRL.to_vec(), ALPN_ENROLL.to_vec()];

    let quic_cfg = QuicServerConfig::try_from(tls_cfg)?;
    let mut server_cfg = quinn::ServerConfig::with_crypto(Arc::new(quic_cfg));
    let mut transport = quinn::TransportConfig::default();
    transport.keep_alive_interval(Some(std::time::Duration::from_secs(2)));
    transport.max_idle_timeout(Some(
        std::time::Duration::from_secs(10)
            .try_into()
            .expect("valid idle timeout"),
    ));
    server_cfg.transport_config(Arc::new(transport));
    Ok(server_cfg)
}

/// Build strict mTLS 1.3 `quinn::ClientConfig` for authenticated `tarski-ctrl/1` peer connections.
pub fn build_quinn_client_config(
    ca_cert_pem: &str,
    node_cert_pem: &str,
    node_key_pem: &str,
) -> Result<quinn::ClientConfig, AuthError> {
    let provider = ensure_crypto_provider();
    let ca_der = load_cert_der(ca_cert_pem)?;
    let node_der = load_cert_der(node_cert_pem)?;
    let key_der = load_key_der(node_key_pem)?;

    let mut roots = RootCertStore::empty();
    roots.add(ca_der.clone())?;

    let mut tls_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_client_auth_cert(vec![node_der, ca_der], key_der)?;
    tls_cfg.alpn_protocols = vec![ALPN_CTRL.to_vec()];

    let quic_cfg = QuicClientConfig::try_from(tls_cfg)?;
    let mut client_cfg = quinn::ClientConfig::new(Arc::new(quic_cfg));
    let mut transport = quinn::TransportConfig::default();
    transport.keep_alive_interval(Some(std::time::Duration::from_secs(2)));
    transport.max_idle_timeout(Some(
        std::time::Duration::from_secs(10)
            .try_into()
            .expect("valid idle timeout"),
    ));
    client_cfg.transport_config(Arc::new(transport));
    Ok(client_cfg)
}

/// Build zero-trust enrollment `quinn::ClientConfig` (`tarski-enroll/1`) that cryptographically
/// pins the server's Cluster Root CA DER against `expected_cluster_id` (from the join token)
/// before trusting the server leaf cert and TLS 1.3 handshake signature.
pub fn build_quinn_enroll_client_config(
    expected_cluster_id: ClusterId,
) -> Result<quinn::ClientConfig, AuthError> {
    let provider = ensure_crypto_provider();
    let verifier = Arc::new(PinnedClusterVerifier {
        expected_cluster_id,
        provider: provider.clone(),
    });
    let mut tls_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .dangerous()
        .with_custom_certificate_verifier(verifier)
        .with_no_client_auth();
    tls_cfg.alpn_protocols = vec![ALPN_ENROLL.to_vec()];

    let quic_cfg = QuicClientConfig::try_from(tls_cfg)?;
    Ok(quinn::ClientConfig::new(Arc::new(quic_cfg)))
}

/// Build strict mTLS 1.3 `rustls::ServerConfig` for TCP bulk CAS streaming (`ALPN_CAS`).
pub fn build_cas_tls_server_config(
    ca_cert_pem: &str,
    node_cert_pem: &str,
    node_key_pem: &str,
) -> Result<Arc<rustls::ServerConfig>, AuthError> {
    let provider = ensure_crypto_provider();
    let ca_der = load_cert_der(ca_cert_pem)?;
    let node_der = load_cert_der(node_cert_pem)?;
    let key_der = load_key_der(node_key_pem)?;

    let mut roots = RootCertStore::empty();
    roots.add(ca_der.clone())?;
    let client_verifier =
        WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider.clone())
            .build()
            .map_err(|e| AuthError::X509Parse(e.to_string()))?;

    let mut tls_cfg = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_client_cert_verifier(client_verifier)
        .with_single_cert(vec![node_der, ca_der], key_der)?;
    tls_cfg.alpn_protocols = vec![ALPN_CAS.to_vec()];
    Ok(Arc::new(tls_cfg))
}

/// Build strict mTLS 1.3 `rustls::ClientConfig` for TCP bulk CAS streaming (`ALPN_CAS`).
pub fn build_cas_tls_client_config(
    ca_cert_pem: &str,
    node_cert_pem: &str,
    node_key_pem: &str,
) -> Result<Arc<rustls::ClientConfig>, AuthError> {
    let provider = ensure_crypto_provider();
    let ca_der = load_cert_der(ca_cert_pem)?;
    let node_der = load_cert_der(node_cert_pem)?;
    let key_der = load_key_der(node_key_pem)?;

    let mut roots = RootCertStore::empty();
    roots.add(ca_der.clone())?;

    let mut tls_cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(&[&rustls::version::TLS13])?
        .with_root_certificates(roots)
        .with_client_auth_cert(vec![node_der, ca_der], key_der)?;
    tls_cfg.alpn_protocols = vec![ALPN_CAS.to_vec()];
    Ok(Arc::new(tls_cfg))
}

#[derive(Debug)]
struct PinnedClusterVerifier {
    expected_cluster_id: ClusterId,
    provider: Arc<CryptoProvider>,
}

impl ServerCertVerifier for PinnedClusterVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &ServerName<'_>,
        ocsp_response: &[u8],
        now: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        // Server must include the Cluster Root CA certificate in its presented chain.
        let ca_cert = intermediates.last().ok_or_else(|| {
            rustls::Error::General("enrollment server did not present Cluster CA cert".into())
        })?;
        let actual = ClusterId::from_ca_der(ca_cert.as_ref());
        if actual != self.expected_cluster_id {
            return Err(rustls::Error::General(format!(
                "cluster CA fingerprint mismatch: expected {}, got {}",
                self.expected_cluster_id.short(),
                actual.short()
            )));
        }

        // Verify the leaf cert chains cleanly to the pinned Cluster Root CA.
        let mut roots = RootCertStore::empty();
        roots
            .add(ca_cert.clone().into_owned())
            .map_err(|e| rustls::Error::General(e.to_string()))?;
        let webpki =
            WebPkiServerVerifier::builder_with_provider(Arc::new(roots), self.provider.clone())
                .build()
                .map_err(|e| rustls::Error::General(e.to_string()))?;
        webpki.verify_server_cert(end_entity, &[], server_name, ocsp_response, now)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(
            message,
            cert,
            dss,
            &self.provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        self.provider
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// Extract the authenticated `NodeId` from a verified peer X.509 certificate's DNS SAN.
pub fn extract_peer_node_id(cert_der: &[u8]) -> Result<NodeId, AuthError> {
    let (_, cert) = x509_parser::certificate::X509Certificate::from_der(cert_der)
        .map_err(|e| AuthError::X509Parse(e.to_string()))?;
    let san = cert
        .subject_alternative_name()
        .map_err(|e| AuthError::X509Parse(e.to_string()))?
        .ok_or(AuthError::MissingNodeIdSan)?;
    for name in &san.value.general_names {
        if let GeneralName::DNSName(dns) = name
            && let Ok(node_id) = NodeId::from_san_dns_name(dns)
        {
            return Ok(node_id);
        }
    }
    Err(AuthError::MissingNodeIdSan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ca::{ClusterCa, DEFAULT_NODE_CERT_TTL_HOURS, create_node_csr};
    use crate::capability::{attenuate_capability, sign_capability, verify_capability};
    use crate::identity::NodeIdentity;
    use crate::token::{generate_join_token, parse_join_token};
    use tarski_proto::{
        CapabilityClaims, CapabilityError, ExecGrant, InferGrant, InferTier, JobId, SandboxTier,
        TenantId, WorkspaceGrant, WorkspaceId, WorkspaceMode,
    };

    #[test]
    fn ca_issues_and_verifies_node_cert_and_rejects_csr_spoofing() {
        let ca = ClusterCa::generate("test").unwrap();
        let node1 = NodeIdentity::generate().unwrap();
        let node2 = NodeIdentity::generate().unwrap();

        let issued = ca
            .issue_for_identity(&node1, &["10.42.0.1".into()], DEFAULT_NODE_CERT_TTL_HOURS)
            .unwrap();
        let cert_der = load_cert_der(&issued.node_cert_pem).unwrap();
        assert_eq!(
            extract_peer_node_id(cert_der.as_ref()).unwrap(),
            node1.node_id()
        );

        // CSR signed by node2 claiming node1's NodeId must be rejected!
        let node2_csr = create_node_csr(&node2, &[]).unwrap();
        assert!(
            ca.issue_from_csr(
                node1.node_id(),
                &node2_csr,
                &[],
                DEFAULT_NODE_CERT_TTL_HOURS
            )
            .is_err()
        );
    }

    #[test]
    fn join_token_and_capability_lifecycle() {
        let ca = ClusterCa::generate("test").unwrap();
        let tok = generate_join_token(ca.cluster_id(), "127.0.0.1:7420");
        let parsed = parse_join_token(&tok.raw).unwrap();
        assert_eq!(parsed.cluster_id, ca.cluster_id());
        assert_eq!(parsed.leader_addr, "127.0.0.1:7420");
        assert_eq!(parsed.token_hash, tok.token_hash);

        let id = NodeIdentity::generate().unwrap();
        let ws = WorkspaceId::new();
        let claims = CapabilityClaims {
            tid: TenantId::new(),
            jid: JobId::new(),
            sub: "agent".into(),
            ws: vec![WorkspaceGrant {
                id: ws,
                mode: WorkspaceMode::Rw,
            }],
            infer: InferGrant {
                tiers: vec![InferTier::Instant, InferTier::SwarmBatch],
                max_tokens: 100_000,
            },
            exec: ExecGrant {
                min_sandbox: SandboxTier::TierA,
                egress_allow: vec!["github.com:443".into()],
                max_wall_s: 300,
            },
            human_gates: vec!["git_push".into()],
            rev_epoch: 5,
            exp_unix_s: 2_000_000_000,
        };
        let signed = sign_capability(&id, claims.clone()).unwrap();
        assert!(verify_capability(&signed, 5, 1_900_000_000).is_ok());
        assert_eq!(
            verify_capability(&signed, 6, 1_900_000_000),
            Err(CapabilityError::Revoked {
                token_epoch: 5,
                cluster_epoch: 6
            })
        );

        let mut child = claims;
        child.ws[0].mode = WorkspaceMode::Ro;
        child.infer.max_tokens = 10_000;
        let child_tok = attenuate_capability(&id, &signed, child, 5, 1_900_000_000).unwrap();
        assert!(verify_capability(&child_tok, 5, 1_900_000_000).is_ok());
    }

    #[tokio::test]
    async fn quic_mtls_and_pinned_enrollment_handshake() {
        let ca = ClusterCa::generate("quic-test").unwrap();
        let server_id = NodeIdentity::generate().unwrap();
        let client_id = NodeIdentity::generate().unwrap();

        let server_cert = ca
            .issue_for_identity(&server_id, &[], DEFAULT_NODE_CERT_TTL_HOURS)
            .unwrap();
        let client_cert = ca
            .issue_for_identity(&client_id, &[], DEFAULT_NODE_CERT_TTL_HOURS)
            .unwrap();

        let server_cfg = build_quinn_server_config(
            &server_cert.ca_cert_pem,
            &server_cert.node_cert_pem,
            server_id.key_pem(),
        )
        .unwrap();
        let server_ep =
            quinn::Endpoint::server(server_cfg, "127.0.0.1:0".parse().unwrap()).unwrap();
        let addr = server_ep.local_addr().unwrap();

        let accept_task = tokio::spawn(async move {
            let conn = server_ep.accept().await.unwrap().await.unwrap();
            let certs = conn
                .peer_identity()
                .unwrap()
                .downcast::<Vec<CertificateDer<'static>>>()
                .unwrap();
            let peer_node = extract_peer_node_id(certs[0].as_ref()).unwrap();
            // Also accept a second connection (pinned enrollment).
            let enroll_conn = server_ep.accept().await.unwrap().await.unwrap();
            let alpn = enroll_conn
                .handshake_data()
                .unwrap()
                .downcast::<quinn::crypto::rustls::HandshakeData>()
                .unwrap()
                .protocol
                .unwrap();
            (peer_node, alpn)
        });

        // 1. Authenticated mTLS ctrl connection.
        let mut client_ep = quinn::Endpoint::client("127.0.0.1:0".parse().unwrap()).unwrap();
        let client_cfg = build_quinn_client_config(
            &client_cert.ca_cert_pem,
            &client_cert.node_cert_pem,
            client_id.key_pem(),
        )
        .unwrap();
        client_ep.set_default_client_config(client_cfg);
        let _c1 = client_ep.connect(addr, "localhost").unwrap().await.unwrap();

        // 2. Pinned enrollment connection with correct ClusterId succeeds.
        let enroll_cfg = build_quinn_enroll_client_config(ca.cluster_id()).unwrap();
        let _c2 = client_ep
            .connect_with(enroll_cfg, addr, "localhost")
            .unwrap()
            .await
            .unwrap();

        let (seen_peer, seen_alpn) = accept_task.await.unwrap();
        assert_eq!(seen_peer, client_id.node_id());
        assert_eq!(seen_alpn.as_slice(), ALPN_ENROLL);

        // 3. Pinned enrollment with wrong ClusterId MUST fail!
        let bad_ca = ClusterCa::generate("attacker").unwrap();
        let bad_cfg = build_quinn_enroll_client_config(bad_ca.cluster_id()).unwrap();
        // Spawn a single accept so the handshake runs to completion and rejects.
        let server_cfg2 = build_quinn_server_config(
            &server_cert.ca_cert_pem,
            &server_cert.node_cert_pem,
            server_id.key_pem(),
        )
        .unwrap();
        let server_ep2 =
            quinn::Endpoint::server(server_cfg2, "127.0.0.1:0".parse().unwrap()).unwrap();
        let addr2 = server_ep2.local_addr().unwrap();
        let _t = tokio::spawn(async move {
            let _ = server_ep2.accept().await;
        });
        assert!(
            client_ep
                .connect_with(bad_cfg, addr2, "localhost")
                .unwrap()
                .await
                .is_err()
        );
    }
}
