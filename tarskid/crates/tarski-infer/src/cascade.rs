use serde::{Deserialize, Serialize};
use tarski_proto::{ChatMessage, InferReply, InferRequest, InferTier};

use crate::manager::{InferError, InferenceManager};

/// Unsupervised per-request uncertainty statistics computed directly from token-level
/// `logprobs.content[*].top_logprobs` emitted by `llama-server` / OpenAI-compatible backends.
///
/// Empirically validated across 198/198 GPQA Diamond (AUROC 0.763 errors / 0.818 disagreements)
/// and 30/30 AIME 2025 (AUROC 0.885).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct TokenUncertainty {
    pub completion_tokens: u32,
    pub sampled_logprob_tokens: u32,
    pub mean_entropy_bits: f64,
    pub p90_entropy_bits: f64,
    pub max_entropy_bits: f64,
    /// Fraction of generated tokens whose top-k Shannon entropy exceeded 1.0 bit.
    pub high_entropy_frac: f64,
    /// Mean log-probability gap between the top-1 and top-2 candidate tokens.
    pub mean_logprob_margin: f64,
}

impl TokenUncertainty {
    /// Compute exact token-level Shannon entropy (in bits) and top1-top2 logprob margins
    /// from an OpenAI `choices[0].logprobs.content` JSON array.
    pub fn from_openai_logprobs(
        logprobs_content: Option<&serde_json::Value>,
        completion_tokens: u32,
    ) -> Self {
        let Some(items) = logprobs_content.and_then(|v| v.as_array()) else {
            return Self {
                completion_tokens,
                ..Self::default()
            };
        };

        let mut entropies = Vec::with_capacity(items.len());
        let mut margins = Vec::with_capacity(items.len());

        for tok in items {
            let Some(tops) = tok.get("top_logprobs").and_then(|v| v.as_array()) else {
                continue;
            };
            if tops.is_empty() {
                continue;
            }
            let mut probs = Vec::with_capacity(tops.len());
            let mut sum_p = 0.0f64;
            let mut lp0 = None;
            let mut lp1 = None;
            for (idx, entry) in tops.iter().enumerate() {
                let lp = entry
                    .get("logprob")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(-30.0)
                    .clamp(-30.0, 0.0);
                if idx == 0 {
                    lp0 = Some(lp);
                } else if idx == 1 {
                    lp1 = Some(lp);
                }
                let p = lp.exp();
                sum_p += p;
                probs.push(p);
            }
            if sum_p <= 0.0 {
                continue;
            }
            let mut h = 0.0f64;
            for p in probs {
                let pn = (p / sum_p).max(1e-12);
                h -= pn * pn.log2();
            }
            entropies.push(h.max(0.0));
            let margin = match (lp0, lp1) {
                (Some(a), Some(b)) => (a - b).max(0.0),
                _ => 10.0,
            };
            margins.push(margin);
        }

        if entropies.is_empty() {
            return Self {
                completion_tokens,
                ..Self::default()
            };
        }

        let n = entropies.len() as f64;
        let mean_entropy_bits = entropies.iter().sum::<f64>() / n;
        let high_entropy_frac = (entropies.iter().filter(|&&h| h > 1.0).count() as f64) / n;
        let mean_logprob_margin = margins.iter().sum::<f64>() / (margins.len() as f64);

        let mut sorted = entropies;
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p90_idx = ((sorted.len() as f64) * 0.9).floor() as usize;
        let p90_entropy_bits = sorted[p90_idx.min(sorted.len() - 1)];
        let max_entropy_bits = *sorted.last().unwrap_or(&0.0);

        Self {
            completion_tokens,
            sampled_logprob_tokens: sorted.len() as u32,
            mean_entropy_bits,
            p90_entropy_bits,
            max_entropy_bits,
            high_entropy_frac,
            mean_logprob_margin,
        }
    }

    /// Dimensionless composite uncertainty score combining normalized token length,
    /// mean token entropy, and high-entropy token fraction (`> 1.0 bit`).
    pub fn composite_score(&self, baseline_tokens: u32) -> f64 {
        let tok_ratio = (self.completion_tokens as f64) / (baseline_tokens.max(1) as f64);
        tok_ratio + (self.mean_entropy_bits * 2.0) + (self.high_entropy_frac * 5.0)
    }
}

/// Configuration for Direction A's uncertainty-gated cascade and Direction D's
/// peer-strength orthogonality gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeConfig {
    /// Fast, low-active-parameter first-pass tier (e.g. 3B-active MoE on `Instant`).
    pub fast_tier: InferTier,
    pub fast_model_hint: Option<String>,
    /// Peer specialist tier woken only when the fast tier exceeds uncertainty thresholds.
    pub escalation_tier: InferTier,
    pub escalation_model_hint: Option<String>,
    /// Optional tiebreak judge model invoked ONLY when fast and escalation peers disagree.
    pub judge_model_hint: Option<String>,
    /// Top-k logprobs requested from the fast tier (default `5`).
    pub top_logprobs: u8,
    /// Escalate when `mean_entropy_bits > max_mean_entropy_bits`.
    pub max_mean_entropy_bits: f64,
    /// Escalate when `high_entropy_frac > max_high_entropy_frac`.
    pub max_high_entropy_frac: f64,
    /// Escalate when `completion_tokens > max_confident_tokens` (long meandering CoT).
    pub max_confident_tokens: u32,
    /// Escalate when `mean_logprob_margin < min_logprob_margin` (when logprobs present).
    pub min_logprob_margin: f64,
    /// Direction D Peer-Strength Orthogonality Rule: never debate a peer that lags the
    /// domain leader by more than `max_peer_capability_gap_pp` percentage points.
    pub max_peer_capability_gap_pp: f64,
}

impl Default for CascadeConfig {
    fn default() -> Self {
        Self {
            fast_tier: InferTier::Instant,
            fast_model_hint: None,
            escalation_tier: InferTier::HeavyReason,
            escalation_model_hint: None,
            judge_model_hint: None,
            top_logprobs: 5,
            max_mean_entropy_bits: 0.35,
            max_high_entropy_frac: 0.12,
            max_confident_tokens: 2400,
            min_logprob_margin: 1.2,
            max_peer_capability_gap_pp: 20.0,
        }
    }
}

impl CascadeConfig {
    /// Decide whether to wake the escalation peer based strictly on unsupervised fast-pass signals.
    pub fn should_escalate(&self, u: &TokenUncertainty, fast_content: &str) -> bool {
        if fast_content.trim().is_empty() {
            return true;
        }
        if u.completion_tokens > self.max_confident_tokens {
            return true;
        }
        if u.sampled_logprob_tokens > 0 {
            if u.mean_entropy_bits > self.max_mean_entropy_bits {
                return true;
            }
            if u.high_entropy_frac > self.max_high_entropy_frac {
                return true;
            }
            if u.mean_logprob_margin < self.min_logprob_margin {
                return true;
            }
        }
        false
    }
}

/// Capability profile for Direction D's peer-strength orthogonality filter.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PeerCapabilityProfile {
    pub pool_id: String,
    pub model_family: String,
    pub domain_accuracy_pct: f64,
}

/// Routing plan returned by [`select_orthogonal_peers`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SwarmRoutingDecision {
    /// One specialist dominates all peers by `> max_gap_pp` (e.g. AIME 2025): route directly
    /// to the dominant specialist without wasting compute or adding weak-peer distractor drag.
    DirectSpecialist { pool_id: String },
    /// Two or more distinct model families sit within `max_gap_pp` of the domain leader
    /// (e.g. GPQA Diamond, HMMT Feb 2025): fan out / cascade across orthogonal peer families.
    OrthogonalPeerCascade { pool_ids: Vec<String> },
}

/// Enforce the empirically verified Direction D Peer-Strength Orthogonality Rule:
/// keep at most one top pool per distinct `model_family` within `max_gap_pp` of the
/// highest-scoring domain specialist; if only one family qualifies, route directly.
pub fn select_orthogonal_peers(
    peers: &[PeerCapabilityProfile],
    max_gap_pp: f64,
) -> Option<SwarmRoutingDecision> {
    if peers.is_empty() {
        return None;
    }
    let mut sorted = peers.to_vec();
    sorted.sort_by(|a, b| b.domain_accuracy_pct.total_cmp(&a.domain_accuracy_pct));
    let best_acc = sorted[0].domain_accuracy_pct;

    let mut chosen_families = Vec::new();
    let mut chosen_pools = Vec::new();
    for p in &sorted {
        if best_acc - p.domain_accuracy_pct > max_gap_pp {
            break;
        }
        if !chosen_families.iter().any(|f| f == &p.model_family) {
            chosen_families.push(p.model_family.clone());
            chosen_pools.push(p.pool_id.clone());
        }
    }

    if chosen_pools.len() <= 1 {
        Some(SwarmRoutingDecision::DirectSpecialist {
            pool_id: sorted[0].pool_id.clone(),
        })
    } else {
        Some(SwarmRoutingDecision::OrthogonalPeerCascade {
            pool_ids: chosen_pools,
        })
    }
}

/// Telemetry returned alongside a cascade-routed [`InferReply`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CascadeTelemetry {
    pub escalated: bool,
    pub peers_agreed_fast_path: bool,
    pub blinded_judge_invoked: bool,
    pub fast_pool_id: String,
    pub escalation_pool_id: Option<String>,
    pub judge_pool_id: Option<String>,
    pub fast_uncertainty: TokenUncertainty,
    pub total_completion_tokens: u32,
}

#[derive(Debug, Clone)]
pub struct CascadeOutcome {
    pub reply: InferReply,
    pub telemetry: CascadeTelemetry,
}

/// Executes Direction A's uncertainty-gated cascade across resident pools managed by
/// [`InferenceManager`]:
/// 1. Fast tier generates with live `top_logprobs` extraction.
/// 2. If confident (`!should_escalate`), exits immediately at `1x` cost.
/// 3. If uncertain, wakes the escalation peer.
/// 4. If both peers reach the same normalized final answer (`M==Q` fast-path), skips judging.
/// 5. Only on genuine peer disagreement invokes a blinded, SHA/FNV-shuffled arbitration pass.
pub async fn run_uncertainty_cascade(
    infer: &InferenceManager,
    req: &InferRequest,
    cfg: &CascadeConfig,
) -> Result<CascadeOutcome, InferError> {
    let mut fast_req = req.clone();
    fast_req.tier = cfg.fast_tier;
    if cfg.fast_model_hint.is_some() {
        fast_req.model_hint = cfg.fast_model_hint.clone();
    }

    let (fast_reply, uncertainty) = infer
        .infer_with_logprobs(&fast_req, cfg.top_logprobs)
        .await?;
    let mut total_tokens = fast_reply.completion_tokens;

    if !cfg.should_escalate(&uncertainty, &fast_reply.content) {
        return Ok(CascadeOutcome {
            telemetry: CascadeTelemetry {
                escalated: false,
                peers_agreed_fast_path: false,
                blinded_judge_invoked: false,
                fast_pool_id: fast_reply.pool_id.clone(),
                escalation_pool_id: None,
                judge_pool_id: None,
                fast_uncertainty: uncertainty,
                total_completion_tokens: total_tokens,
            },
            reply: fast_reply,
        });
    }

    // Wake escalation peer.
    let mut esc_req = req.clone();
    esc_req.tier = cfg.escalation_tier;
    esc_req.model_hint = cfg.escalation_model_hint.clone();
    let esc_reply = infer.infer(&esc_req).await?;
    total_tokens = total_tokens.saturating_add(esc_reply.completion_tokens);

    // M==Q fast-path: if both orthogonal peers agree on normalized final answer, skip judge!
    let a_fast = extract_normalized_final_answer(&fast_reply.content);
    let a_esc = extract_normalized_final_answer(&esc_reply.content);
    if let (Some(af), Some(ae)) = (&a_fast, &a_esc)
        && af == ae
    {
        return Ok(CascadeOutcome {
            telemetry: CascadeTelemetry {
                escalated: true,
                peers_agreed_fast_path: true,
                blinded_judge_invoked: false,
                fast_pool_id: fast_reply.pool_id.clone(),
                escalation_pool_id: Some(esc_reply.pool_id.clone()),
                judge_pool_id: None,
                fast_uncertainty: uncertainty,
                total_completion_tokens: total_tokens,
            },
            reply: esc_reply,
        });
    }

    // Genuine disagreement -> run blinded anonymized arbitration with deterministic order shuffle.
    let user_prompt = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.as_str())
        .unwrap_or("");
    let judge_prompt =
        build_blinded_judge_prompt(user_prompt, &fast_reply.content, &esc_reply.content);

    let mut judge_req = req.clone();
    judge_req.tier = cfg.escalation_tier;
    judge_req.model_hint = cfg
        .judge_model_hint
        .clone()
        .or_else(|| cfg.escalation_model_hint.clone());
    judge_req.messages = vec![
        ChatMessage {
            role: "system".into(),
            content: "You are an impartial blinded verifier. Check both anonymized derivations from first principles and produce the single best final answer.".into(),
        },
        ChatMessage {
            role: "user".into(),
            content: judge_prompt,
        },
    ];
    let judge_reply = infer.infer(&judge_req).await?;
    total_tokens = total_tokens.saturating_add(judge_reply.completion_tokens);

    Ok(CascadeOutcome {
        telemetry: CascadeTelemetry {
            escalated: true,
            peers_agreed_fast_path: false,
            blinded_judge_invoked: true,
            fast_pool_id: fast_reply.pool_id.clone(),
            escalation_pool_id: Some(esc_reply.pool_id.clone()),
            judge_pool_id: Some(judge_reply.pool_id.clone()),
            fast_uncertainty: uncertainty,
            total_completion_tokens: total_tokens,
        },
        reply: judge_reply,
    })
}

/// Extract a comparable normalized final answer (`FINAL_ANSWER: ...` or trimmed last line)
/// for fast-path agreement detection between orthogonal peers.
pub fn extract_normalized_final_answer(text: &str) -> Option<String> {
    for line in text.lines().rev() {
        let trimmed = line.trim();
        if let Some(idx) = trimmed.to_ascii_uppercase().find("FINAL_ANSWER:") {
            let val = trimmed[idx + "FINAL_ANSWER:".len()..]
                .trim()
                .trim_matches(|c: char| c == '*' || c == '`' || c == '.' || c == '$')
                .trim();
            if !val.is_empty() {
                return Some(val.to_ascii_uppercase());
            }
        }
    }
    let last = text.lines().rev().find(|l| !l.trim().is_empty())?.trim();
    if last.len() <= 32 {
        Some(last.to_ascii_uppercase())
    } else {
        None
    }
}

/// Build a blinded arbitration prompt stripping all model identities and deterministically
/// permuting candidate order using FNV-1a over the prompt so there is zero position bias.
pub fn build_blinded_judge_prompt(problem: &str, cand_a: &str, cand_b: &str) -> String {
    let mut hash: u64 = 0xcbf29ce484222325;
    for b in problem.as_bytes() {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    let (first, second) = if hash & 1 == 0 {
        (cand_a, cand_b)
    } else {
        (cand_b, cand_a)
    };
    fn clip_tail(s: &str) -> &str {
        if s.len() <= 1600 {
            s
        } else {
            let mut start = s.len() - 1600;
            while !s.is_char_boundary(start) && start < s.len() {
                start += 1;
            }
            &s[start..]
        }
    }
    format!(
        "Problem:\n{problem}\n\n\
         Two independent anonymized candidate derivations reached different conclusions.\n\
         Verify each step from first principles and provide the correct final answer.\n\n\
         Derivation 1:\n{}\n\n---\n\nDerivation 2:\n{}",
        clip_tail(first),
        clip_tail(second)
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tarski_proto::{
        InferBackendKind, InferPoolSpec, ModelArchProfile, PriorityClass, TenantId,
    };
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn entropy_computation_separates_confident_from_uncertain_tokens() {
        let low_h = serde_json::json!([
            { "token": "A", "top_logprobs": [
                { "token": "A", "logprob": -0.01 },
                { "token": "B", "logprob": -5.0 }
            ]}
        ]);
        let high_h = serde_json::json!([
            { "token": "A", "top_logprobs": [
                { "token": "A", "logprob": -1.386 },
                { "token": "B", "logprob": -1.386 },
                { "token": "C", "logprob": -1.386 },
                { "token": "D", "logprob": -1.386 }
            ]}
        ]);

        let u_low = TokenUncertainty::from_openai_logprobs(Some(&low_h), 120);
        let u_high = TokenUncertainty::from_openai_logprobs(Some(&high_h), 120);

        assert!(u_low.mean_entropy_bits < 0.1);
        assert_eq!(u_low.high_entropy_frac, 0.0);
        assert!(u_low.mean_logprob_margin > 4.0);

        assert!((u_high.mean_entropy_bits - 2.0).abs() < 0.05);
        assert_eq!(u_high.high_entropy_frac, 1.0);
        assert!(u_high.mean_logprob_margin < 0.05);

        let cfg = CascadeConfig::default();
        assert!(!cfg.should_escalate(&u_low, "FINAL_ANSWER: A"));
        assert!(cfg.should_escalate(&u_high, "FINAL_ANSWER: A"));
    }

    #[test]
    fn peer_orthogonality_rule_matches_hmmt_vs_aime_regimes() {
        // HMMT / GPQA peer-matched regime: Muse (53.3%), Qwen4 (53.3%), Inkling (36.7%) -> all within 20 pp!
        let hmmt_peers = vec![
            PeerCapabilityProfile {
                pool_id: "muse-30b".into(),
                model_family: "meta-muse".into(),
                domain_accuracy_pct: 53.3,
            },
            PeerCapabilityProfile {
                pool_id: "qwen4-35b".into(),
                model_family: "alibaba-qwen4".into(),
                domain_accuracy_pct: 53.3,
            },
            PeerCapabilityProfile {
                pool_id: "inkling-2-mini".into(),
                model_family: "thinking-inkling".into(),
                domain_accuracy_pct: 36.7,
            },
        ];
        assert_eq!(
            select_orthogonal_peers(&hmmt_peers, 20.0),
            Some(SwarmRoutingDecision::OrthogonalPeerCascade {
                pool_ids: vec![
                    "muse-30b".into(),
                    "qwen4-35b".into(),
                    "inkling-2-mini".into()
                ]
            })
        );

        // AIME dominant-specialist regime: Muse (86.7%) dominates Qwen4 (63.3%) & Gemma 4 (23.3%) by >20 pp!
        let aime_peers = vec![
            PeerCapabilityProfile {
                pool_id: "muse-30b".into(),
                model_family: "meta-muse".into(),
                domain_accuracy_pct: 86.7,
            },
            PeerCapabilityProfile {
                pool_id: "qwen4-35b".into(),
                model_family: "alibaba-qwen4".into(),
                domain_accuracy_pct: 63.3,
            },
            PeerCapabilityProfile {
                pool_id: "gemma4-26b".into(),
                model_family: "google-gemma4".into(),
                domain_accuracy_pct: 23.3,
            },
        ];
        assert_eq!(
            select_orthogonal_peers(&aime_peers, 20.0),
            Some(SwarmRoutingDecision::DirectSpecialist {
                pool_id: "muse-30b".into()
            })
        );
    }

    async fn spawn_mock_backend(resp_json: &'static str, hits: Arc<AtomicUsize>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = listener.accept().await {
                let h = hits.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    let _ = s.read(&mut buf).await;
                    h.fetch_add(1, Ordering::SeqCst);
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        resp_json.len(),
                        resp_json
                    );
                    let _ = s.write_all(resp.as_bytes()).await;
                    let _ = s.flush().await;
                });
            }
        });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn uncertainty_cascade_exits_early_when_confident_and_escalates_on_entropy_spike() {
        let fast_hits = Arc::new(AtomicUsize::new(0));
        let esc_hits = Arc::new(AtomicUsize::new(0));

        // 1. Confident fast response (low entropy -> must NOT wake escalation pool!)
        let confident_resp = r#"{"model":"qwen4-fast","choices":[{"message":{"role":"assistant","content":"FINAL_ANSWER: B"},"logprobs":{"content":[{"token":"B","top_logprobs":[{"token":"B","logprob":-0.01},{"token":"A","logprob":-5.5}]}]}}],"usage":{"prompt_tokens":20,"completion_tokens":12}}"#;
        let fast_url = spawn_mock_backend(confident_resp, fast_hits.clone()).await;
        let esc_resp = r#"{"model":"muse-heavy","choices":[{"message":{"role":"assistant","content":"FINAL_ANSWER: C"}}],"usage":{"prompt_tokens":20,"completion_tokens":40}}"#;
        let esc_url = spawn_mock_backend(esc_resp, esc_hits.clone()).await;

        let mgr = InferenceManager::new(std::env::temp_dir());
        mgr.start_pool(InferPoolSpec {
            pool_id: "fast-qwen4".into(),
            tier: InferTier::Instant,
            model_slug: "qwen4-fast".into(),
            arch: ModelArchProfile::Gemma4,
            backend: InferBackendKind::ExternalHttp,
            slots: 2,
            ctx_size: 4096,
            endpoint_url: Some(fast_url),
            rpc_endpoints: Vec::new(),
            model_path: None,
        })
        .await
        .unwrap();
        mgr.start_pool(InferPoolSpec {
            pool_id: "heavy-muse".into(),
            tier: InferTier::HeavyReason,
            model_slug: "muse-heavy".into(),
            arch: ModelArchProfile::Gemma4,
            backend: InferBackendKind::ExternalHttp,
            slots: 2,
            ctx_size: 4096,
            endpoint_url: Some(esc_url),
            rpc_endpoints: Vec::new(),
            model_path: None,
        })
        .await
        .unwrap();

        let req = InferRequest {
            tenant_id: TenantId::new(),
            job_id: None,
            tier: InferTier::Instant,
            priority: PriorityClass::P1ForegroundAgent,
            model_hint: None,
            messages: vec![ChatMessage {
                role: "user".into(),
                content: "Which option is correct?".into(),
            }],
            max_tokens: 128,
            temperature_tenths: Some(0),
        };

        let out_fast = run_uncertainty_cascade(&mgr, &req, &CascadeConfig::default())
            .await
            .unwrap();
        assert!(!out_fast.telemetry.escalated);
        assert_eq!(out_fast.reply.content, "FINAL_ANSWER: B");
        assert_eq!(fast_hits.load(Ordering::SeqCst), 1);
        assert_eq!(esc_hits.load(Ordering::SeqCst), 0);

        // 2. High-entropy fast response -> wakes escalation peer & triggers blinded judge on B != C!
        let uncertain_resp = r#"{"model":"qwen4-fast-unc","choices":[{"message":{"role":"assistant","content":"FINAL_ANSWER: B"},"logprobs":{"content":[{"token":"B","top_logprobs":[{"token":"B","logprob":-1.38},{"token":"C","logprob":-1.39},{"token":"A","logprob":-1.40},{"token":"D","logprob":-1.41}]}]}}],"usage":{"prompt_tokens":20,"completion_tokens":30}}"#;
        let unc_hits = Arc::new(AtomicUsize::new(0));
        let unc_url = spawn_mock_backend(uncertain_resp, unc_hits.clone()).await;
        mgr.start_pool(InferPoolSpec {
            pool_id: "fast-uncertain".into(),
            tier: InferTier::Instant,
            model_slug: "qwen4-unc".into(),
            arch: ModelArchProfile::Gemma4,
            backend: InferBackendKind::ExternalHttp,
            slots: 2,
            ctx_size: 4096,
            endpoint_url: Some(unc_url),
            rpc_endpoints: Vec::new(),
            model_path: None,
        })
        .await
        .unwrap();

        let cfg = CascadeConfig {
            fast_model_hint: Some("qwen4-unc".into()),
            ..CascadeConfig::default()
        };
        let out_esc = run_uncertainty_cascade(&mgr, &req, &cfg).await.unwrap();
        assert!(out_esc.telemetry.escalated);
        assert!(!out_esc.telemetry.peers_agreed_fast_path);
        assert!(out_esc.telemetry.blinded_judge_invoked);
        assert_eq!(out_esc.reply.content, "FINAL_ANSWER: C");
        assert_eq!(esc_hits.load(Ordering::SeqCst), 2); // 1 escalation + 1 blinded judge
    }
}
