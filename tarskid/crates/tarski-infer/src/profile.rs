use tarski_proto::{InferBackendKind, InferPoolSpec, ModelArchProfile};

#[derive(Debug, Clone, Eq, PartialEq)]
pub struct LlamaLaunchPlan {
    pub binary: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub endpoint_url: String,
}

/// Build an empirically verified `llama-server` command line and environment encoding Tarski's
/// Apple M6 & multi-OS distributed inference rules (RFC-0001 §6.1).
pub fn build_llama_server_plan(
    spec: &InferPoolSpec,
    model_path: &str,
    bind_port: u16,
    threads: u32,
) -> Result<LlamaLaunchPlan, String> {
    if spec.rpc_endpoints.len() >= 2
        && spec
            .rpc_endpoints
            .iter()
            .any(|ep| ep.starts_with("127.0.0.1:") || ep.starts_with("localhost:"))
    {
        return Err(
            "distributed rpc_endpoints must use routable USB4/mesh IPs, never 127.0.0.1 (RFC-0001 §6.1)"
                .into(),
        );
    }

    let mut args = vec![
        "-m".into(),
        model_path.to_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        bind_port.to_string(),
        "-c".into(),
        spec.ctx_size.max(512).to_string(),
        "-np".into(),
        spec.slots.max(1).to_string(),
        "-t".into(),
        threads.max(1).to_string(),
        "--slots".into(),
    ];

    let mut env = vec![("TARSKI_RPC_PACK".into(), "1".into())];

    // Empirically verified architecture constraints:
    match spec.arch {
        ModelArchProfile::Inkling2 => {
            // Prevents 5x relative-bias prefill regression (-fa off) and L2/RAM spill (-ub 64).
            args.extend([
                "-fa".into(),
                "off".into(),
                "-b".into(),
                "256".into(),
                "-ub".into(),
                "64".into(),
            ]);
        }
        ModelArchProfile::Gemma4 | ModelArchProfile::Qwen | ModelArchProfile::Generic => {
            args.extend(["-fa".into(), "on".into()]);
        }
    }

    // Engine & split-mode selection (strictly omitting `-ts` for symmetric 1/N power-of-2 alignment).
    match spec.backend {
        InferBackendKind::LlamaCppLocal => {
            args.extend(["-ngl".into(), "99".into()]);
        }
        InferBackendKind::LlamaCppDistributedVulkanLayer => {
            // Dual-GPU Vulkan continuous batching record topology (147.74 tok/s @ conc=24 Gemma 4).
            args.extend(["-ngl".into(), "99".into(), "-sm".into(), "layer".into()]);
            env.push(("GGML_VK_MAX_NODES_PER_SUBMIT".into(), "2000".into()));
            if !spec.rpc_endpoints.is_empty() {
                args.extend(["--rpc".into(), spec.rpc_endpoints.join(",")]);
                let devs: Vec<String> = (0..spec.rpc_endpoints.len())
                    .map(|i| format!("RPC{i}"))
                    .collect();
                args.extend(["-dev".into(), devs.join(",")]);
            }
        }
        InferBackendKind::LlamaCppDistributedCpuTensor
        | InferBackendKind::LlamaCppDistributedMetal => {
            // Symmetric 1/N P2P Tensor Parallelism over rxe0 RDMA / 40 Gbps USB4.
            args.extend(["-ngl".into(), "99".into(), "-sm".into(), "tensor".into()]);
            env.push(("TARSKI_RPC_UMA_CPU_ADD".into(), "1".into()));
            if !spec.rpc_endpoints.is_empty() {
                args.extend(["--rpc".into(), spec.rpc_endpoints.join(",")]);
                let devs: Vec<String> = (0..spec.rpc_endpoints.len())
                    .map(|i| format!("RPC{i}"))
                    .collect();
                args.extend(["-dev".into(), devs.join(",")]);
            }
        }
        InferBackendKind::MlxMacOs => {
            return Ok(LlamaLaunchPlan {
                binary: "mlx_lm.server".into(),
                args: vec![
                    "--model".into(),
                    model_path.to_string(),
                    "--host".into(),
                    "127.0.0.1".into(),
                    "--port".into(),
                    bind_port.to_string(),
                ],
                env: Vec::new(),
                endpoint_url: format!("http://127.0.0.1:{bind_port}"),
            });
        }
        InferBackendKind::ExternalHttp => {
            let url = spec
                .endpoint_url
                .clone()
                .ok_or_else(|| "ExternalHttp backend requires endpoint_url".to_string())?;
            return Ok(LlamaLaunchPlan {
                binary: String::new(),
                args: Vec::new(),
                env: Vec::new(),
                endpoint_url: url,
            });
        }
    }

    let binary =
        std::env::var("TARSKI_LLAMA_SERVER_BIN").unwrap_or_else(|_| "llama-server".to_string());
    Ok(LlamaLaunchPlan {
        binary,
        args,
        env,
        endpoint_url: format!("http://127.0.0.1:{bind_port}"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tarski_proto::InferTier;

    #[test]
    fn inkling2_and_gemma4_profiles_enforce_verified_flags() {
        let ink = InferPoolSpec {
            pool_id: "ink".into(),
            tier: InferTier::HeavyReason,
            model_slug: "inkling2.gguf".into(),
            arch: ModelArchProfile::Inkling2,
            backend: InferBackendKind::LlamaCppDistributedCpuTensor,
            slots: 4,
            ctx_size: 4096,
            endpoint_url: None,
            rpc_endpoints: vec!["10.42.0.1:50052".into(), "10.42.0.2:50053".into()],
            model_path: None,
        };
        let plan = build_llama_server_plan(&ink, "/models/inkling2.gguf", 18080, 9).unwrap();
        assert!(plan.args.windows(2).any(|w| w == ["-fa", "off"]));
        assert!(plan.args.windows(2).any(|w| w == ["-ub", "64"]));
        assert!(plan.args.windows(2).any(|w| w == ["-sm", "tensor"]));
        assert!(!plan.args.contains(&"-ts".to_string()));

        // Reject loopback RPC endpoints in distributed mode.
        let mut bad = ink;
        bad.rpc_endpoints[0] = "127.0.0.1:50052".into();
        assert!(build_llama_server_plan(&bad, "/models/inkling2.gguf", 18080, 9).is_err());
    }
}
