use std::collections::HashMap;
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tarski_proto::{
    InferBackendKind, InferPoolSpec, InferPoolStatus, InferReply, InferRequest, InferTier,
};
use thiserror::Error;
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, Notify, RwLock};
use tracing::{info, warn};

use crate::cascade::TokenUncertainty;
use crate::http_client::post_json;
use crate::profile::build_llama_server_plan;
use crate::slots::SlotTable;

#[derive(Debug, Error)]
pub enum InferError {
    #[error("pool already exists: {0}")]
    PoolExists(String),
    #[error("no resident inference pool available for tier {0:?}")]
    NoPoolForTier(InferTier),
    #[error("pool not found: {0}")]
    PoolNotFound(String),
    #[error("invalid pool specification: {0}")]
    InvalidSpec(String),
    #[error("backend spawn failed: {0}")]
    Spawn(String),
    #[error("backend request failed: {0}")]
    Backend(String),
}

struct ManagedPool {
    spec: InferPoolSpec,
    endpoint_url: String,
    child: Mutex<Option<Child>>,
    slots: Mutex<SlotTable>,
    slot_notify: Notify,
    total_requests: Mutex<u64>,
    last_error: Mutex<Option<String>>,
}

/// Elastic multi-tenant inference supervisor (`tarski-inferd`, RFC-0001 §6.1).
///
/// Manages deduplicated resident model pools, strictly isolates KV cache slots per tenant,
/// and routes capability-tier requests (`Instant` / `SwarmBatch` / `HeavyReason`).
#[derive(Clone)]
pub struct InferenceManager {
    models_dir: PathBuf,
    pools: Arc<RwLock<HashMap<String, Arc<ManagedPool>>>>,
}

impl InferenceManager {
    pub fn new(models_dir: PathBuf) -> Self {
        Self {
            models_dir,
            pools: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    pub async fn active_tiers(&self) -> Vec<InferTier> {
        self.pools
            .read()
            .await
            .values()
            .map(|p| p.spec.tier)
            .collect()
    }

    pub async fn has_distributed_pool(&self) -> bool {
        self.pools.read().await.values().any(|p| {
            matches!(
                p.spec.backend,
                InferBackendKind::LlamaCppDistributedVulkanLayer
                    | InferBackendKind::LlamaCppDistributedCpuTensor
                    | InferBackendKind::LlamaCppDistributedMetal
            )
        })
    }

    /// Launch or attach a resident multi-tenant inference pool.
    pub async fn start_pool(&self, spec: InferPoolSpec) -> Result<InferPoolStatus, InferError> {
        {
            let guard = self.pools.read().await;
            if guard.contains_key(&spec.pool_id) {
                return Err(InferError::PoolExists(spec.pool_id));
            }
        }

        let (endpoint_url, child_opt) =
            if spec.backend == InferBackendKind::ExternalHttp || spec.endpoint_url.is_some() {
                let url = spec
                    .endpoint_url
                    .clone()
                    .ok_or_else(|| InferError::InvalidSpec("missing endpoint_url".into()))?;
                (url, None)
            } else {
                let model_path = spec.model_path.clone().unwrap_or_else(|| {
                    let safe = spec.model_slug.replace(['/', '\\'], "_");
                    self.models_dir.join(safe).display().to_string()
                });
                let port = pick_free_tcp_port()?;
                let plan = build_llama_server_plan(&spec, &model_path, port, 9)
                    .map_err(InferError::InvalidSpec)?;

                let mut cmd = Command::new(&plan.binary);
                cmd.args(&plan.args);
                for (k, v) in &plan.env {
                    cmd.env(k, v);
                }
                cmd.kill_on_drop(true);
                let child = cmd.spawn().map_err(|e| {
                    InferError::Spawn(format!("failed to launch '{}': {e}", plan.binary))
                })?;
                info!(
                    pool = %spec.pool_id,
                    bin = %plan.binary,
                    endpoint = %plan.endpoint_url,
                    tier = ?spec.tier,
                    "launched managed inference pool"
                );
                (plan.endpoint_url, Some(child))
            };

        let slots = SlotTable::new(spec.slots.max(1));
        let pool = Arc::new(ManagedPool {
            spec: spec.clone(),
            endpoint_url,
            child: Mutex::new(child_opt),
            slots: Mutex::new(slots),
            slot_notify: Notify::new(),
            total_requests: Mutex::new(0),
            last_error: Mutex::new(None),
        });

        let status = pool_status(&pool).await;
        self.pools.write().await.insert(spec.pool_id, pool);
        Ok(status)
    }

    /// Stop a resident pool and kill any managed worker subprocess (reclaiming VRAM immediately).
    pub async fn stop_pool(&self, pool_id: &str) -> Result<(), InferError> {
        let pool = self
            .pools
            .write()
            .await
            .remove(pool_id)
            .ok_or_else(|| InferError::PoolNotFound(pool_id.to_string()))?;
        let mut child_guard = pool.child.lock().await;
        if let Some(mut c) = child_guard.take() {
            let _ = c.kill().await;
            let _ = c.wait().await;
        }
        Ok(())
    }

    /// Terminate all managed worker subprocesses cleanly on daemon shutdown.
    pub async fn shutdown_all(&self) {
        let ids: Vec<String> = self.pools.read().await.keys().cloned().collect();
        for id in ids {
            let _ = self.stop_pool(&id).await;
        }
    }

    pub async fn list_pools(&self) -> Vec<InferPoolStatus> {
        let pools: Vec<Arc<ManagedPool>> = self.pools.read().await.values().cloned().collect();
        let mut out = Vec::with_capacity(pools.len());
        for p in pools {
            out.push(pool_status(&p).await);
        }
        out.sort_by(|a, b| a.spec.pool_id.cmp(&b.spec.pool_id));
        out
    }

    /// Route an inference request by capability tier + optional model hint, enforcing strict
    /// per-tenant KV slot erasure before sending prompts across tenant boundaries.
    pub async fn infer(&self, req: &InferRequest) -> Result<InferReply, InferError> {
        let (reply, _) = self.infer_inner(req, None).await?;
        Ok(reply)
    }

    /// Execute an inference request while also requesting `top_logprobs` from the backend so
    /// [`crate::cascade::run_uncertainty_cascade`] can compute live token-level Shannon entropy.
    pub async fn infer_with_logprobs(
        &self,
        req: &InferRequest,
        top_logprobs: u8,
    ) -> Result<(InferReply, TokenUncertainty), InferError> {
        self.infer_inner(req, Some(top_logprobs.max(1))).await
    }

    async fn infer_inner(
        &self,
        req: &InferRequest,
        top_logprobs: Option<u8>,
    ) -> Result<(InferReply, TokenUncertainty), InferError> {
        let pool = self
            .select_pool(req.tier, req.model_hint.as_deref())
            .await?;

        // Acquire a tenant-isolated slot (waiting cleanly if all continuous-batching slots are busy).
        let alloc = loop {
            if let Some(a) = pool.slots.lock().await.try_acquire(req.tenant_id) {
                break a;
            }
            let _ =
                tokio::time::timeout(Duration::from_millis(200), pool.slot_notify.notified()).await;
        };

        let start = Instant::now();
        let res = self
            .execute_on_pool(
                &pool,
                req,
                alloc.slot_id,
                alloc.requires_kv_erase,
                top_logprobs,
            )
            .await;

        pool.slots.lock().await.release(alloc.slot_id);
        pool.slot_notify.notify_one();

        match res {
            Ok((mut reply, uncertainty)) => {
                let elapsed = start.elapsed();
                reply.elapsed_ms = elapsed.as_millis() as u64;
                reply.tok_per_sec = if elapsed.as_secs_f64() > 0.0 && reply.completion_tokens > 0 {
                    (reply.completion_tokens as f64) / elapsed.as_secs_f64()
                } else {
                    0.0
                };
                reply.slot_erased_for_tenant_isolation = alloc.requires_kv_erase;
                *pool.total_requests.lock().await += 1;
                *pool.last_error.lock().await = None;
                Ok((reply, uncertainty))
            }
            Err(e) => {
                *pool.last_error.lock().await = Some(e.to_string());
                Err(e)
            }
        }
    }

    async fn select_pool(
        &self,
        tier: InferTier,
        model_hint: Option<&str>,
    ) -> Result<Arc<ManagedPool>, InferError> {
        let guard = self.pools.read().await;
        if let Some(hint) = model_hint
            && let Some(p) = guard
                .values()
                .find(|p| p.spec.model_slug == hint || p.spec.pool_id == hint)
        {
            return Ok(p.clone());
        }
        if let Some(p) = guard.values().find(|p| p.spec.tier == tier) {
            return Ok(p.clone());
        }
        // Fallback to any resident pool if requested tier isn't explicitly split yet.
        guard
            .values()
            .next()
            .cloned()
            .ok_or(InferError::NoPoolForTier(tier))
    }

    async fn execute_on_pool(
        &self,
        pool: &ManagedPool,
        req: &InferRequest,
        slot_id: u32,
        requires_kv_erase: bool,
        top_logprobs: Option<u8>,
    ) -> Result<(InferReply, TokenUncertainty), InferError> {
        // Security invariant (RFC-0001 §6.1): explicitly erase KV slot on cross-tenant reuse.
        if requires_kv_erase {
            let erase_path = format!("/slots/{slot_id}?action=erase");
            if let Err(e) = post_json(&pool.endpoint_url, &erase_path, "{}").await {
                warn!(
                    pool = %pool.spec.pool_id,
                    slot_id,
                    "backend KV slot erase warning (continuing with cache_prompt=false): {e}"
                );
            }
        }

        let messages_json: Vec<serde_json::Value> = req
            .messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();
        let mut payload = serde_json::json!({
            "model": req.model_hint.as_deref().unwrap_or(&pool.spec.model_slug),
            "messages": messages_json,
            "max_tokens": req.max_tokens.max(1),
            "id_slot": slot_id,
            // Only reuse KV prefix cache when staying on the same tenant's warm slot!
            "cache_prompt": !requires_kv_erase,
            "stream": false
        });
        if let Some(t) = req.temperature_tenths {
            payload["temperature"] = serde_json::json!((t as f64) / 10.0);
        }
        if let Some(k) = top_logprobs {
            payload["logprobs"] = serde_json::json!(true);
            payload["top_logprobs"] = serde_json::json!(k);
        }

        let body_str =
            serde_json::to_string(&payload).map_err(|e| InferError::Backend(e.to_string()))?;
        let (status, resp_body) = post_json(&pool.endpoint_url, "/v1/chat/completions", &body_str)
            .await
            .map_err(InferError::Backend)?;
        if !(200..300).contains(&status) {
            return Err(InferError::Backend(format!(
                "backend returned HTTP {status}: {resp_body}"
            )));
        }

        let parsed: serde_json::Value = serde_json::from_str(&resp_body)
            .map_err(|e| InferError::Backend(format!("invalid backend JSON: {e}")))?;
        let content = parsed["choices"][0]["message"]["content"]
            .as_str()
            .unwrap_or("")
            .to_string();
        let model = parsed["model"]
            .as_str()
            .unwrap_or(&pool.spec.model_slug)
            .to_string();
        let prompt_tokens = parsed["usage"]["prompt_tokens"].as_u64().unwrap_or(0) as u32;
        let completion_tokens = parsed["usage"]["completion_tokens"].as_u64().unwrap_or(0) as u32;
        let uncertainty = TokenUncertainty::from_openai_logprobs(
            parsed["choices"][0]["logprobs"].get("content"),
            completion_tokens,
        );

        Ok((
            InferReply {
                pool_id: pool.spec.pool_id.clone(),
                model,
                content,
                prompt_tokens,
                completion_tokens,
                elapsed_ms: 0,
                tok_per_sec: 0.0,
                slot_erased_for_tenant_isolation: requires_kv_erase,
            },
            uncertainty,
        ))
    }
}

async fn pool_status(pool: &ManagedPool) -> InferPoolStatus {
    let mut child_guard = pool.child.lock().await;
    let (running, managed_pid) = match child_guard.as_mut() {
        Some(c) => match c.try_wait() {
            Ok(None) => (true, c.id()),
            _ => (false, None),
        },
        None => (true, None),
    };
    let slots = pool.slots.lock().await;
    let total_requests = *pool.total_requests.lock().await;
    let last_error = pool.last_error.lock().await.clone();
    InferPoolStatus {
        spec: pool.spec.clone(),
        running,
        managed_pid,
        endpoint_url: pool.endpoint_url.clone(),
        active_slots: slots.active_count(),
        total_requests,
        kv_erases_performed: slots.kv_erases_performed,
        last_error,
    }
}

fn pick_free_tcp_port() -> Result<u16, InferError> {
    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| InferError::Spawn(format!("failed to reserve backend port: {e}")))?;
    Ok(listener
        .local_addr()
        .map_err(|e| InferError::Spawn(e.to_string()))?
        .port())
}
