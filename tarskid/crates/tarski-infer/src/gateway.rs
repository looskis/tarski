use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;

use tarski_proto::{ChatMessage, InferReply, InferRequest, InferTier, PriorityClass, TenantId};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::sync::watch;
use tracing::debug;

use crate::cascade::{CascadeConfig, CascadeTelemetry, run_uncertainty_cascade};
use crate::manager::InferenceManager;

/// Optional cluster-wide inference router plugged in by `tarskid` so a single OpenAI gateway
/// endpoint transparently routes requests across all nodes in the mTLS mesh (`RemoteInfer`).
pub trait ClusterInferRouter: Send + Sync + 'static {
    fn route_infer<'a>(
        &'a self,
        req: &'a InferRequest,
    ) -> Pin<Box<dyn Future<Output = Result<InferReply, String>> + Send + 'a>>;
}

/// Lightweight, zero-dependency OpenAI-compatible HTTP/1.1 gateway served directly by `tarskid`.
///
/// Endpoints:
/// - `GET  /healthz`
/// - `GET  /v1/models`
/// - `POST /v1/chat/completions` (honors `X-Tarski-Tenant`, `X-Tarski-Tier`, `X-Tarski-Priority`,
///   and supports both JSON and `"stream": true` SSE responses)
pub struct OpenAiGateway {
    local_addr: SocketAddr,
    task: tokio::task::JoinHandle<()>,
}

impl OpenAiGateway {
    pub async fn start(
        bind_addr: SocketAddr,
        infer: InferenceManager,
        shutdown_rx: watch::Receiver<bool>,
    ) -> std::io::Result<Self> {
        Self::start_with_router(bind_addr, infer, None, shutdown_rx).await
    }

    pub async fn start_with_router(
        bind_addr: SocketAddr,
        infer: InferenceManager,
        router: Option<Arc<dyn ClusterInferRouter>>,
        mut shutdown_rx: watch::Receiver<bool>,
    ) -> std::io::Result<Self> {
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
                        let Ok((stream, _)) = accepted else { break; };
                        let mgr = infer.clone();
                        let rtr = router.clone();
                        conns.spawn(async move {
                            if let Err(e) = handle_http_conn(stream, mgr, rtr).await {
                                debug!("http gateway conn ended: {e}");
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

async fn write_http_json<W: AsyncWriteExt + Unpin>(
    w: &mut W,
    status: u16,
    reason: &str,
    body: &str,
) -> std::io::Result<()> {
    let resp = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    );
    w.write_all(resp.as_bytes()).await?;
    w.flush().await
}

async fn write_http_sse<W: AsyncWriteExt + Unpin>(
    w: &mut W,
    events: &[String],
) -> std::io::Result<()> {
    let mut body = String::new();
    for ev in events {
        body.push_str("data: ");
        body.push_str(ev);
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    let resp = format!(
        "HTTP/1.1 200 OK\r\n\
         Content-Type: text/event-stream\r\n\
         Cache-Control: no-cache\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\
         \r\n\
         {body}",
        body.len()
    );
    w.write_all(resp.as_bytes()).await?;
    w.flush().await
}

async fn handle_http_conn(
    stream: tokio::net::TcpStream,
    infer: InferenceManager,
    router: Option<Arc<dyn ClusterInferRouter>>,
) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let mut reader = BufReader::new(stream);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).await? == 0 {
        return Ok(());
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_len = 0usize;
    let mut tenant_hdr: Option<String> = None;
    let mut tier_hdr: Option<String> = None;
    let mut prio_hdr: Option<String> = None;
    let mut cascade_hdr = false;

    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line).await?;
        if n == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let k_low = k.trim().to_ascii_lowercase();
            let v_trim = v.trim();
            match k_low.as_str() {
                "content-length" => content_len = v_trim.parse().unwrap_or(0),
                "x-tarski-tenant" => tenant_hdr = Some(v_trim.to_string()),
                "x-tarski-tier" => tier_hdr = Some(v_trim.to_string()),
                "x-tarski-priority" => prio_hdr = Some(v_trim.to_string()),
                "x-tarski-cascade" => {
                    cascade_hdr = matches!(
                        v_trim.to_ascii_lowercase().as_str(),
                        "1" | "true" | "on" | "yes"
                    );
                }
                _ => {}
            }
        }
    }

    if content_len > 8 * 1024 * 1024 {
        let mut w = reader.into_inner();
        return write_http_json(
            &mut w,
            413,
            "Payload Too Large",
            r#"{"error":"body too large"}"#,
        )
        .await;
    }

    let mut body = vec![0u8; content_len];
    if content_len > 0 {
        reader.read_exact(&mut body).await?;
    }
    let mut stream = reader.into_inner();

    match (method, path) {
        ("GET", "/healthz") => {
            let pools = infer.list_pools().await;
            let json = serde_json::json!({
                "ok": true,
                "resident_pools": pools.len()
            })
            .to_string();
            write_http_json(&mut stream, 200, "OK", &json).await
        }
        ("GET", "/v1/models") => {
            let pools = infer.list_pools().await;
            let data: Vec<serde_json::Value> = pools
                .iter()
                .map(|p| {
                    serde_json::json!({
                        "id": p.spec.model_slug,
                        "object": "model",
                        "owned_by": "tarski",
                        "tarski_pool": p.spec.pool_id,
                        "tarski_tier": p.spec.tier,
                        "running": p.running,
                    })
                })
                .collect();
            let json = serde_json::json!({ "object": "list", "data": data }).to_string();
            write_http_json(&mut stream, 200, "OK", &json).await
        }
        ("POST", "/v1/chat/completions") => {
            let parsed: serde_json::Value = match serde_json::from_slice(&body) {
                Ok(v) => v,
                Err(e) => {
                    let err =
                        serde_json::json!({ "error": format!("invalid JSON: {e}") }).to_string();
                    return write_http_json(&mut stream, 400, "Bad Request", &err).await;
                }
            };
            let messages: Vec<ChatMessage> = parsed["messages"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|m| ChatMessage {
                            role: m["role"].as_str().unwrap_or("user").to_string(),
                            content: m["content"].as_str().unwrap_or("").to_string(),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let max_tokens = parsed["max_tokens"].as_u64().unwrap_or(256) as u32;
            let model_hint = parsed["model"].as_str().map(str::to_string);
            let tenant_id = tenant_hdr
                .as_deref()
                .and_then(|s| s.parse::<TenantId>().ok())
                .unwrap_or_default();
            let tier = match tier_hdr.as_deref() {
                Some("swarm_batch") => InferTier::SwarmBatch,
                Some("heavy_reason") => InferTier::HeavyReason,
                _ => InferTier::Instant,
            };
            let priority = match prio_hdr.as_deref() {
                Some("p0") => PriorityClass::P0Interactive,
                Some("p2") => PriorityClass::P2SwarmBatch,
                Some("p3") => PriorityClass::P3Background,
                _ => PriorityClass::P1ForegroundAgent,
            };

            let want_stream = parsed["stream"].as_bool().unwrap_or(false);
            let want_cascade = cascade_hdr
                || parsed["tarski_cascade"].as_bool().unwrap_or(false)
                || model_hint.as_deref() == Some("tarski-cascade");
            let req = InferRequest {
                tenant_id,
                job_id: None,
                tier,
                priority,
                model_hint: if model_hint.as_deref() == Some("tarski-cascade") {
                    None
                } else {
                    model_hint
                },
                messages,
                max_tokens,
                temperature_tenths: parsed["temperature"]
                    .as_f64()
                    .map(|t| (t * 10.0).round() as u32),
            };
            let result: Result<(InferReply, Option<CascadeTelemetry>), String> = if want_cascade {
                let mut cfg = CascadeConfig::default();
                if let Some(h) = parsed["tarski_max_entropy_bits"].as_f64() {
                    cfg.max_mean_entropy_bits = h;
                }
                if let Some(t) = parsed["tarski_max_confident_tokens"].as_u64() {
                    cfg.max_confident_tokens = t as u32;
                }
                run_uncertainty_cascade(&infer, &req, &cfg)
                    .await
                    .map(|o| (o.reply, Some(o.telemetry)))
                    .map_err(|e| e.to_string())
            } else {
                match &router {
                    Some(r) => r.route_infer(&req).await.map(|rep| (rep, None)),
                    None => infer
                        .infer(&req)
                        .await
                        .map(|rep| (rep, None))
                        .map_err(|e| e.to_string()),
                }
            };
            match result {
                Ok((reply, cascade_meta)) if want_stream => {
                    let id = format!("chatcmpl-tarski-{}", reply.pool_id);
                    let chunk1 = serde_json::json!({
                        "id": id,
                        "object": "chat.completion.chunk",
                        "model": reply.model,
                        "choices": [{
                            "index": 0,
                            "delta": { "role": "assistant", "content": reply.content },
                            "finish_reason": serde_json::Value::Null
                        }]
                    })
                    .to_string();
                    let chunk2 = serde_json::json!({
                        "id": format!("chatcmpl-tarski-{}", reply.pool_id),
                        "object": "chat.completion.chunk",
                        "model": reply.model,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": reply.prompt_tokens,
                            "completion_tokens": reply.completion_tokens,
                            "total_tokens": reply.prompt_tokens + reply.completion_tokens
                        },
                        "tarski": {
                            "pool_id": reply.pool_id,
                            "elapsed_ms": reply.elapsed_ms,
                            "tok_per_sec": reply.tok_per_sec,
                            "kv_slot_erased": reply.slot_erased_for_tenant_isolation,
                            "cascade": cascade_meta
                        }
                    })
                    .to_string();
                    write_http_sse(&mut stream, &[chunk1, chunk2]).await
                }
                Ok((reply, cascade_meta)) => {
                    let oai = serde_json::json!({
                        "id": format!("chatcmpl-tarski-{}", reply.pool_id),
                        "object": "chat.completion",
                        "model": reply.model,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": reply.content },
                            "finish_reason": "stop"
                        }],
                        "usage": {
                            "prompt_tokens": reply.prompt_tokens,
                            "completion_tokens": reply.completion_tokens,
                            "total_tokens": reply.prompt_tokens + reply.completion_tokens
                        },
                        "tarski": {
                            "pool_id": reply.pool_id,
                            "elapsed_ms": reply.elapsed_ms,
                            "tok_per_sec": reply.tok_per_sec,
                            "kv_slot_erased": reply.slot_erased_for_tenant_isolation,
                            "cascade": cascade_meta
                        }
                    })
                    .to_string();
                    write_http_json(&mut stream, 200, "OK", &oai).await
                }
                Err(e) => {
                    let err = serde_json::json!({ "error": e }).to_string();
                    write_http_json(&mut stream, 503, "Service Unavailable", &err).await
                }
            }
        }
        _ => write_http_json(&mut stream, 404, "Not Found", r#"{"error":"not found"}"#).await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tarski_proto::{InferBackendKind, InferPoolSpec, ModelArchProfile};

    use crate::http_client::post_json;

    #[tokio::test]
    async fn gateway_routes_openai_requests_and_erases_kv_across_tenants() {
        // Spawn a tiny mock llama-server recording `/slots/...?action=erase` calls.
        let mock_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let mock_addr = mock_listener.local_addr().unwrap();
        let erase_count = Arc::new(AtomicUsize::new(0));
        let erase_c = erase_count.clone();
        let mock_task = tokio::spawn(async move {
            for _ in 0..6 {
                let Ok((mut s, _)) = mock_listener.accept().await else {
                    break;
                };
                let ec = erase_c.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let n = s.read(&mut buf).await.unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    if req.starts_with("POST /slots/") && req.contains("action=erase") {
                        ec.fetch_add(1, Ordering::SeqCst);
                        let _ = write_http_json(&mut s, 200, "OK", r#"{"erased":true}"#).await;
                    } else {
                        let resp = r#"{"model":"gemma4-mock","choices":[{"message":{"role":"assistant","content":"42"}}],"usage":{"prompt_tokens":10,"completion_tokens":4}}"#;
                        let _ = write_http_json(&mut s, 200, "OK", resp).await;
                    }
                });
            }
        });

        let mgr = InferenceManager::new(std::env::temp_dir());
        mgr.start_pool(InferPoolSpec {
            pool_id: "mock-1".into(),
            tier: InferTier::Instant,
            model_slug: "gemma4-mock".into(),
            arch: ModelArchProfile::Gemma4,
            backend: InferBackendKind::ExternalHttp,
            slots: 1,
            ctx_size: 2048,
            endpoint_url: Some(format!("http://{mock_addr}")),
            rpc_endpoints: Vec::new(),
            model_path: None,
        })
        .await
        .unwrap();

        let (tx, rx) = watch::channel(false);
        let gw = OpenAiGateway::start("127.0.0.1:0".parse().unwrap(), mgr.clone(), rx)
            .await
            .unwrap();
        let base = format!("http://{}", gw.local_addr());

        // Tenant A request (cold slot -> no erase needed).
        let (st1, body1) = post_json(
            &base,
            "/v1/chat/completions",
            r#"{"model":"gemma4-mock","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await
        .unwrap();
        assert_eq!(st1, 200);
        assert!(body1.contains("\"content\":\"42\""));

        // Tenant A SSE streaming request.
        let (st_sse, body_sse) = post_json(
            &base,
            "/v1/chat/completions",
            r#"{"model":"gemma4-mock","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await
        .unwrap();
        assert_eq!(st_sse, 200);
        assert!(body_sse.contains("data: "));
        assert!(body_sse.contains("\"object\":\"chat.completion.chunk\""));
        assert!(body_sse.contains("data: [DONE]"));

        // Tenant B request on same single slot -> MUST trigger KV erase!
        let reply_b = mgr
            .infer(&InferRequest {
                tenant_id: TenantId::new(),
                job_id: None,
                tier: InferTier::Instant,
                priority: PriorityClass::P0Interactive,
                model_hint: None,
                messages: vec![ChatMessage {
                    role: "user".into(),
                    content: "secret".into(),
                }],
                max_tokens: 16,
                temperature_tenths: None,
            })
            .await
            .unwrap();
        assert!(reply_b.slot_erased_for_tenant_isolation);
        assert_eq!(erase_count.load(Ordering::SeqCst), 1);

        let _ = tx.send(true);
        gw.stop().await;
        mock_task.abort();
    }
}
