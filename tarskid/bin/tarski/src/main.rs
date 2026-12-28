mod ci_runner;
mod upstream;

use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use tarski_net::usb4::{
    OfflineModelClass, OfflinePlanArgs, build_linux_tune_commands, check_memory_budget,
    generate_offline_plan,
};
use tarski_proto::{
    ChatMessage, ExecRequest, InferBackendKind, InferPoolSpec, InferRequest, InferTier, JobChannel,
    JobId, LocalRequest, LocalResponse, ModelArchProfile, NodeId, OsKind, PriorityClass, RaftRole,
    SandboxTier, SnapId, TenantId, WorkspaceId, read_frame, write_frame,
};
use tokio::net::UnixStream;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum RaftRoleArg {
    Voter,
    Learner,
}

impl From<RaftRoleArg> for RaftRole {
    fn from(r: RaftRoleArg) -> Self {
        match r {
            RaftRoleArg::Voter => RaftRole::Voter,
            RaftRoleArg::Learner => RaftRole::Learner,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ChannelArg {
    Voice,
    Text,
    Cli,
    Cockpit,
}

impl From<ChannelArg> for JobChannel {
    fn from(c: ChannelArg) -> Self {
        match c {
            ChannelArg::Voice => JobChannel::Voice,
            ChannelArg::Text => JobChannel::Text,
            ChannelArg::Cli => JobChannel::Cli,
            ChannelArg::Cockpit => JobChannel::Cockpit,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum PeerOsArg {
    TarskiLinux,
    Linux,
    Macos,
}

impl From<PeerOsArg> for OsKind {
    fn from(o: PeerOsArg) -> Self {
        match o {
            PeerOsArg::TarskiLinux => OsKind::TarskiLinux,
            PeerOsArg::Linux => OsKind::Linux,
            PeerOsArg::Macos => OsKind::MacOs,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum TierArg {
    Instant,
    SwarmBatch,
    HeavyReason,
}

impl From<TierArg> for InferTier {
    fn from(t: TierArg) -> Self {
        match t {
            TierArg::Instant => InferTier::Instant,
            TierArg::SwarmBatch => InferTier::SwarmBatch,
            TierArg::HeavyReason => InferTier::HeavyReason,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum PriorityArg {
    P0,
    P1,
    P2,
    P3,
}

impl From<PriorityArg> for PriorityClass {
    fn from(p: PriorityArg) -> Self {
        match p {
            PriorityArg::P0 => PriorityClass::P0Interactive,
            PriorityArg::P1 => PriorityClass::P1ForegroundAgent,
            PriorityArg::P2 => PriorityClass::P2SwarmBatch,
            PriorityArg::P3 => PriorityClass::P3Background,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ArchProfileArg {
    Gemma4,
    Inkling2,
    Qwen,
    Generic,
}

impl From<ArchProfileArg> for ModelArchProfile {
    fn from(a: ArchProfileArg) -> Self {
        match a {
            ArchProfileArg::Gemma4 => ModelArchProfile::Gemma4,
            ArchProfileArg::Inkling2 => ModelArchProfile::Inkling2,
            ArchProfileArg::Qwen => ModelArchProfile::Qwen,
            ArchProfileArg::Generic => ModelArchProfile::Generic,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum InferBackendArg {
    Local,
    VulkanLayer,
    CpuTensor,
    Metal,
    Mlx,
    External,
}

impl From<InferBackendArg> for InferBackendKind {
    fn from(b: InferBackendArg) -> Self {
        match b {
            InferBackendArg::Local => InferBackendKind::LlamaCppLocal,
            InferBackendArg::VulkanLayer => InferBackendKind::LlamaCppDistributedVulkanLayer,
            InferBackendArg::CpuTensor => InferBackendKind::LlamaCppDistributedCpuTensor,
            InferBackendArg::Metal => InferBackendKind::LlamaCppDistributedMetal,
            InferBackendArg::Mlx => InferBackendKind::MlxMacOs,
            InferBackendArg::External => InferBackendKind::ExternalHttp,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum SandboxArg {
    TierA,
    TierB,
}

impl From<SandboxArg> for SandboxTier {
    fn from(s: SandboxArg) -> Self {
        match s {
            SandboxArg::TierA => SandboxTier::TierA,
            SandboxArg::TierB => SandboxTier::TierB,
        }
    }
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum OfflineModelClassArg {
    Gemma4,
    Inkling2,
}

impl From<OfflineModelClassArg> for OfflineModelClass {
    fn from(m: OfflineModelClassArg) -> Self {
        match m {
            OfflineModelClassArg::Gemma4 => OfflineModelClass::Gemma4,
            OfflineModelClassArg::Inkling2 => OfflineModelClass::Inkling2,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "tarski",
    about = "Tarski OS cluster, CAS, CoW workspace & swarm CLI"
)]
struct Cli {
    /// Path to local tarskid Unix socket.
    #[arg(
        long,
        env = "TARSKI_SOCKET",
        default_value = "/var/lib/tarski/tarskid.sock"
    )]
    socket: PathBuf,

    /// Emit raw JSON output.
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Show node, Raft quorum, membership, live physics telemetry, and daemon RSS.
    Status,
    /// Cluster enrollment and Raft membership management.
    Cluster {
        #[command(subcommand)]
        sub: ClusterCmd,
    },
    /// Auto-forming USB4/RDMA daisy-chain planner and Linux hardware tuner.
    Fabric {
        #[command(subcommand)]
        sub: FabricCmd,
    },
    /// Zero-duplicate BLAKE3 Content-Addressed Storage mesh (GGUFs, rootfs blobs).
    Cas {
        #[command(subcommand)]
        sub: CasCmd,
    },
    /// Cross-OS Copy-on-Write workspaces (APFS clonefile on macOS, Btrfs on Linux).
    Ws {
        #[command(subcommand)]
        sub: WsCmd,
    },
    /// Multi-tenant elastic inference plane (capability tiers, KV slot isolation, OpenAI `/v1`).
    Infer {
        #[command(subcommand)]
        sub: InferCmd,
    },
    /// Sandboxed tool execution (Linux Landlock+cgroups, macOS Seatbelt, cross-node burst).
    Exec {
        #[command(subcommand)]
        sub: ExecCmd,
    },
    /// Physics-aware storm backpressure and coupled DRAM-bandwidth scheduler status.
    Sched,
    /// Multi-tenant quota management.
    Tenant {
        #[command(subcommand)]
        sub: TenantCmd,
    },
    /// Durable multi-channel job ledger (voice/text/CLI/Cockpit).
    Job {
        #[command(subcommand)]
        sub: JobCmd,
    },
    /// Physics-aware multi-node distributed CI DAG runner (native Rust, zero Python).
    Ci {
        #[command(subcommand)]
        sub: CiCmd,
    },
    /// Upstream source pin verification and patch preparation (replaces tools/omarchy.py).
    Upstream {
        #[command(subcommand)]
        sub: UpstreamCmd,
    },
    /// Increment and broadcast the cluster-wide capability revocation epoch.
    Revoke {
        #[arg(long, default_value = "operator revocation")]
        reason: String,
    },
}

#[derive(Debug, Subcommand)]
enum ClusterCmd {
    /// Mint a single-use pinned join token for enrolling a peer node.
    Token {
        #[arg(long, value_enum, default_value = "voter")]
        role: RaftRoleArg,
        #[arg(long, default_value_t = 600)]
        ttl_secs: u64,
    },
    /// Promote an enrolled Raft Learner to a voting quorum member.
    Promote { node_id: NodeId },
}

#[derive(Debug, Subcommand)]
enum FabricCmd {
    /// Generate the deterministic 2-to-N USB4 `/30` subnet, MTU/RDMA, and route plan.
    Plan,
    /// Print or apply peer-aware Linux USB4 NHI IRQ, sysctl, MTU, and `rxe0` RDMA tuning.
    Tune {
        #[arg(long, default_value = "thunderbolt0")]
        iface: String,
        #[arg(long, default_value = "5,6")]
        irq_cpus: String,
        #[arg(long, value_enum)]
        peer_os: Option<PeerOsArg>,
        #[arg(long)]
        gpu_mem_limit_pct: Option<u8>,
        #[arg(long)]
        apply: bool,
    },
    /// Offline 2-to-N USB4 daisy-chain subnet, route, and RPC planner (no daemon required).
    OfflinePlan {
        #[arg(long, default_value_t = 2)]
        nodes: usize,
        #[arg(long, value_enum, default_value = "gemma4")]
        model_class: OfflineModelClassArg,
        #[arg(long)]
        model_gib: Option<f64>,
        #[arg(long, default_value_t = 12.0)]
        usable_ram_gib: f64,
        #[arg(long, default_value = "./build/bin")]
        bin_dir: String,
        #[arg(long, default_value = "./model.gguf")]
        model_path: String,
        #[arg(long, default_value = "Vulkan0")]
        worker_device: String,
        #[arg(long, default_value_t = 9)]
        threads: u32,
        #[arg(long, default_value_t = 50052)]
        base_port: u16,
        #[arg(long, default_value_t = 4096)]
        ctx: u32,
        #[arg(long, default_value_t = 4)]
        slots: u32,
    },
    /// Estimate symmetric 1/N per-node RAM budget for a distributed model (no daemon required).
    Budget {
        #[arg(long, default_value_t = 2)]
        nodes: usize,
        #[arg(long)]
        model_gib: f64,
        #[arg(long, value_enum, default_value = "gemma4")]
        model_class: OfflineModelClassArg,
        #[arg(long, default_value_t = 12.0)]
        usable_ram_gib: f64,
    },
    /// Offline Linux USB4 NHI IRQ, governor, sysctl, MTU, and RDMA tuner (no daemon required).
    TuneLocal {
        #[arg(long, default_value = "thunderbolt0")]
        iface: String,
        #[arg(long, default_value = "5,6")]
        irq_cpus: String,
        #[arg(long, value_enum)]
        peer_os: Option<PeerOsArg>,
        #[arg(long)]
        gpu_mem_limit_pct: Option<u8>,
        #[arg(long)]
        forward: bool,
        #[arg(long)]
        apply: bool,
    },
}

#[derive(Debug, Subcommand)]
enum CiCmd {
    /// Run a distributed CI pipeline JSON across healthy cluster nodes using CoW workspaces.
    Run {
        #[arg(long)]
        pipeline: PathBuf,
        #[arg(long)]
        from_dir: Option<PathBuf>,
        #[arg(long)]
        ws: Option<WorkspaceId>,
        #[arg(long)]
        no_ledger: bool,
        #[arg(long)]
        show_output: bool,
        #[arg(long)]
        report_json: Option<PathBuf>,
        /// Optional durable run checkpoint path for restart recovery.
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        /// Resume an interrupted run from an existing durable checkpoint file.
        #[arg(long)]
        recover: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum UpstreamCmd {
    /// Check or prepare the pinned optional Omarchy desktop source checkout.
    Omarchy {
        #[command(subcommand)]
        sub: OmarchyCmd,
    },
}

#[derive(Debug, Subcommand)]
enum OmarchyCmd {
    /// Compare the pinned Omarchy commit against GitHub's latest release.
    Status {
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
    /// Clone and apply Tarski's Omarchy patches into a new destination directory.
    Prepare {
        destination: PathBuf,
        #[arg(long)]
        first_run_only: bool,
        #[arg(long, conflicts_with = "latest")]
        tag: Option<String>,
        #[arg(long)]
        latest: bool,
        #[arg(long)]
        repo_root: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum CasCmd {
    /// Import a local file (e.g. GGUF model) into the CAS via zero-copy CoW clone.
    Import {
        path: String,
        /// Optional cluster-wide model slug (replicated in Raft and materialized under `models/`).
        #[arg(long)]
        slug: Option<String>,
    },
    /// List local and cluster-wide CAS blobs/models and which nodes hold them.
    List,
    /// Pull a CAS blob by digest (`b3:...`) or model slug over `tarski-cas/1` mTLS TCP.
    Pull {
        target: String,
        /// Optional peer node name or NodeId to pull from.
        #[arg(long)]
        from: Option<String>,
        /// Optional destination path to materialize via zero-copy CoW clone.
        #[arg(long)]
        materialize: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum WsCmd {
    /// Create a new CoW workspace (optionally CoW-cloned from an existing directory).
    Create {
        #[arg(long)]
        tenant: String,
        #[arg(long)]
        name: String,
        #[arg(long)]
        from_dir: Option<String>,
    },
    /// List workspaces across the cluster.
    List {
        #[arg(long)]
        tenant: Option<String>,
    },
    /// Print the live on-disk directory path of a workspace.
    Path { ws_id: WorkspaceId },
    /// Create an immutable CoW snapshot and FastCDC-chunk changed files into CAS.
    Snapshot {
        ws_id: WorkspaceId,
        #[arg(long, default_value = "manual")]
        label: String,
    },
    /// List snapshots recorded for a workspace.
    Snapshots { ws_id: WorkspaceId },
    /// Instant O(1) CoW fork of a workspace (from head or a specific snapshot).
    Fork {
        ws_id: WorkspaceId,
        #[arg(long)]
        name: String,
        #[arg(long)]
        snap: Option<SnapId>,
    },
    /// Show file-level diff between two workspace snapshots.
    Diff {
        ws_id: WorkspaceId,
        snap_a: SnapId,
        snap_b: SnapId,
    },
    /// FastCDC delta-sync a workspace to another node over `tarski-cas/1`.
    Sync {
        ws_id: WorkspaceId,
        /// Target peer node name (e.g. `mini-2`) or full `NodeId`.
        #[arg(long)]
        to: String,
    },
    /// 3-way LCA merge `src_ws` into `dst_ws` (auto-applies clean edits, reports conflicts).
    Merge {
        src_ws: WorkspaceId,
        dst_ws: WorkspaceId,
    },
    /// Atomically roll back a workspace's live directory to an earlier snapshot.
    Rollback { ws_id: WorkspaceId, snap_id: SnapId },
}

#[derive(Debug, Subcommand)]
enum InferCmd {
    /// Start or attach a resident multi-tenant inference pool.
    Start {
        #[arg(long)]
        pool_id: String,
        #[arg(long, value_enum, default_value = "instant")]
        tier: TierArg,
        #[arg(long)]
        model: String,
        #[arg(long, value_enum, default_value = "gemma4")]
        arch: ArchProfileArg,
        #[arg(long, value_enum, default_value = "local")]
        backend: InferBackendArg,
        #[arg(long, default_value_t = 4)]
        slots: u32,
        #[arg(long, default_value_t = 4096)]
        ctx: u32,
        #[arg(long)]
        endpoint_url: Option<String>,
        #[arg(long)]
        model_path: Option<String>,
        #[arg(long, value_delimiter = ',')]
        rpc: Vec<String>,
    },
    /// Stop a resident inference pool and reclaim its GPU VRAM.
    Stop { pool_id: String },
    /// List active resident inference pools and KV slot erase counters.
    List,
    /// Send a prompt through capability-tier routing & tenant-isolated KV slots.
    Ask {
        #[arg(long)]
        tenant: String,
        #[arg(long, value_enum, default_value = "instant")]
        tier: TierArg,
        #[arg(long, value_enum, default_value = "p1")]
        priority: PriorityArg,
        #[arg(long)]
        model: Option<String>,
        #[arg(long, default_value_t = 256)]
        max_tokens: u32,
        prompt: String,
    },
}

#[derive(Debug, Subcommand)]
enum ExecCmd {
    /// Run a command inside a Tier A (Landlock/cgroups/Seatbelt) or Tier B (KVM) sandbox.
    Run {
        #[arg(long)]
        tenant: String,
        #[arg(long)]
        ws: Option<WorkspaceId>,
        /// Target peer node name or NodeId (omit for automatic physics-aware placement).
        #[arg(long)]
        node: Option<String>,
        #[arg(long, value_enum, default_value = "tier-a")]
        sandbox: SandboxArg,
        #[arg(long, value_enum, default_value = "p1")]
        priority: PriorityArg,
        #[arg(long, value_delimiter = ',')]
        egress: Vec<String>,
        #[arg(long, default_value_t = 60)]
        timeout_secs: u64,
        #[arg(long, default_value_t = 1024)]
        mem_mib: u64,
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },
}

#[derive(Debug, Subcommand)]
enum TenantCmd {
    Create {
        name: String,
        #[arg(long, default_value_t = 12288)]
        vram_mib: u64,
        #[arg(long, default_value_t = 100)]
        storage_gib: u64,
        #[arg(long, default_value_t = 10)]
        weight: u32,
    },
    List,
}

#[derive(Debug, Subcommand)]
enum JobCmd {
    Create {
        #[arg(long)]
        tenant: String,
        #[arg(long)]
        title: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, value_enum, default_value = "cli")]
        channel: ChannelArg,
    },
    Amend {
        job_id: JobId,
        #[arg(long)]
        text: String,
        #[arg(long, value_enum, default_value = "text")]
        channel: ChannelArg,
    },
    Inspect {
        job_id: JobId,
    },
    List {
        #[arg(long)]
        tenant: Option<String>,
    },
    Cancel {
        job_id: JobId,
        #[arg(long, default_value = "cancelled by operator")]
        reason: String,
    },
}

async fn call_daemon(socket: &Path, req: LocalRequest) -> Result<LocalResponse, String> {
    let mut stream = UnixStream::connect(socket)
        .await
        .map_err(|e| format!("failed to connect to {}: {e}", socket.display()))?;
    write_frame(&mut stream, &req)
        .await
        .map_err(|e| e.to_string())?;
    read_frame(&mut stream).await.map_err(|e| e.to_string())
}

async fn resolve_tenant_id(socket: &Path, raw: &str) -> Result<TenantId, String> {
    if let Ok(id) = raw.parse::<TenantId>() {
        return Ok(id);
    }
    match call_daemon(socket, LocalRequest::ListTenants).await? {
        LocalResponse::Tenants(list) => list
            .into_iter()
            .find(|t| t.name == raw)
            .map(|t| t.id)
            .ok_or_else(|| format!("tenant '{raw}' not found")),
        LocalResponse::Error(e) => Err(e),
        other => Err(format!("unexpected tenant list response: {other:?}")),
    }
}

async fn resolve_node_id(socket: &Path, raw: &str) -> Result<NodeId, String> {
    if let Ok(id) = raw.parse::<NodeId>() {
        return Ok(id);
    }
    match call_daemon(socket, LocalRequest::Status).await? {
        LocalResponse::Status(s) => s
            .nodes
            .into_iter()
            .find(|n| n.name == raw || n.node_id.short() == raw)
            .map(|n| n.node_id)
            .ok_or_else(|| format!("node '{raw}' not found")),
        LocalResponse::Error(e) => Err(e),
        other => Err(format!("unexpected status response: {other:?}")),
    }
}

fn fmt_bytes(b: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const KIB: f64 = 1024.0;
    let f = b as f64;
    if f >= GIB {
        format!("{:.2} GiB", f / GIB)
    } else if f >= MIB {
        format!("{:.2} MiB", f / MIB)
    } else if f >= KIB {
        format!("{:.1} KiB", f / KIB)
    } else {
        format!("{b} B")
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

async fn run(cli: Cli) -> Result<(), String> {
    let req = match cli.cmd {
        Command::Status => LocalRequest::Status,
        Command::Cluster { sub } => match sub {
            ClusterCmd::Token { role, ttl_secs } => LocalRequest::MintJoinToken {
                role: role.into(),
                ttl_secs,
            },
            ClusterCmd::Promote { node_id } => LocalRequest::PromoteVoter { node_id },
        },
        Command::Fabric { sub } => match sub {
            FabricCmd::Plan => LocalRequest::FabricPlan,
            FabricCmd::Tune {
                iface,
                irq_cpus,
                peer_os,
                gpu_mem_limit_pct,
                apply,
            } => LocalRequest::FabricTune {
                iface,
                irq_cpus,
                peer_os: peer_os.map(Into::into),
                gpu_mem_limit_pct,
                apply,
            },
            FabricCmd::OfflinePlan {
                nodes,
                model_class,
                model_gib,
                usable_ram_gib,
                bin_dir,
                model_path,
                worker_device,
                threads,
                base_port,
                ctx,
                slots,
            } => {
                let plan = generate_offline_plan(&OfflinePlanArgs {
                    nodes,
                    model_class: model_class.into(),
                    model_gib,
                    usable_ram_gib,
                    bin_dir,
                    model_path,
                    worker_device,
                    threads,
                    base_port,
                    ctx,
                    slots,
                })?;
                println!(
                    "{}",
                    serde_json::to_string_pretty(&plan).map_err(|e| e.to_string())?
                );
                return Ok(());
            }
            FabricCmd::Budget {
                nodes,
                model_gib,
                model_class,
                usable_ram_gib,
            } => {
                let budget =
                    check_memory_budget(nodes, model_gib, model_class.into(), usable_ram_gib, 1.2);
                println!(
                    "{}",
                    serde_json::to_string_pretty(&budget).map_err(|e| e.to_string())?
                );
                return Ok(());
            }
            FabricCmd::TuneLocal {
                iface,
                irq_cpus,
                peer_os,
                gpu_mem_limit_pct,
                forward,
                apply,
            } => {
                let interrupts = std::fs::read_to_string("/proc/interrupts").unwrap_or_default();
                let cmds = build_linux_tune_commands(
                    &iface,
                    &irq_cpus,
                    peer_os.map(Into::into),
                    gpu_mem_limit_pct,
                    forward,
                    &interrupts,
                );
                if cli.json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&cmds).map_err(|e| e.to_string())?
                    );
                } else {
                    println!("# Tarski OS USB4 Low-Latency Tuning Actions");
                    for c in &cmds {
                        println!("{c}");
                    }
                }
                if apply {
                    for c in &cmds {
                        let shell_cmd = c.split("  #").next().unwrap_or(c);
                        let status = std::process::Command::new("sh")
                            .args(["-c", shell_cmd])
                            .status()
                            .map_err(|e| e.to_string())?;
                        if !status.success() {
                            return Err(format!("tuning command failed: {shell_cmd}"));
                        }
                    }
                }
                return Ok(());
            }
        },
        Command::Ci { sub } => match sub {
            CiCmd::Run {
                pipeline,
                from_dir,
                ws,
                no_ledger,
                show_output,
                report_json,
                checkpoint,
                recover,
            } => {
                return ci_runner::run_ci_pipeline(
                    &cli.socket,
                    ci_runner::CiRunOptions {
                        pipeline_path: pipeline,
                        from_dir,
                        base_ws: ws,
                        record_ledger: !no_ledger,
                        show_output,
                        report_json,
                        checkpoint_path: checkpoint,
                        recover_from: recover,
                        emit_json: cli.json,
                    },
                )
                .await;
            }
        },
        Command::Upstream { sub } => match sub {
            UpstreamCmd::Omarchy { sub } => match sub {
                OmarchyCmd::Status { repo_root } => {
                    return upstream::omarchy_status(repo_root.as_deref());
                }
                OmarchyCmd::Prepare {
                    destination,
                    first_run_only,
                    tag,
                    latest,
                    repo_root,
                } => {
                    return upstream::omarchy_prepare(
                        repo_root.as_deref(),
                        &destination,
                        tag.as_deref(),
                        latest,
                        first_run_only,
                    );
                }
            },
        },
        Command::Cas { sub } => match sub {
            CasCmd::Import { path, slug } => {
                let abs = std::fs::canonicalize(&path)
                    .unwrap_or_else(|_| PathBuf::from(&path))
                    .display()
                    .to_string();
                LocalRequest::CasImport { path: abs, slug }
            }
            CasCmd::List => LocalRequest::CasList,
            CasCmd::Pull {
                target,
                from,
                materialize,
            } => {
                let from_node = match from {
                    Some(f) => Some(resolve_node_id(&cli.socket, &f).await?),
                    None => None,
                };
                LocalRequest::CasPull {
                    target,
                    from_node,
                    materialize_path: materialize,
                }
            }
        },
        Command::Ws { sub } => match sub {
            WsCmd::Create {
                tenant,
                name,
                from_dir,
            } => {
                let tenant_id = resolve_tenant_id(&cli.socket, &tenant).await?;
                let from_abs = from_dir.map(|p| {
                    std::fs::canonicalize(&p)
                        .unwrap_or_else(|_| PathBuf::from(&p))
                        .display()
                        .to_string()
                });
                LocalRequest::WsCreate {
                    tenant_id,
                    name,
                    from_dir: from_abs,
                }
            }
            WsCmd::List { tenant } => {
                let tenant_id = match tenant {
                    Some(t) => Some(resolve_tenant_id(&cli.socket, &t).await?),
                    None => None,
                };
                LocalRequest::WsList { tenant_id }
            }
            WsCmd::Path { ws_id } => LocalRequest::WsPath { ws_id },
            WsCmd::Snapshot { ws_id, label } => LocalRequest::WsSnapshot { ws_id, label },
            WsCmd::Snapshots { ws_id } => LocalRequest::WsListSnapshots { ws_id },
            WsCmd::Fork { ws_id, name, snap } => LocalRequest::WsFork {
                ws_id,
                snap_id: snap,
                new_name: name,
            },
            WsCmd::Diff {
                ws_id,
                snap_a,
                snap_b,
            } => LocalRequest::WsDiff {
                ws_id,
                snap_a,
                snap_b,
            },
            WsCmd::Sync { ws_id, to } => {
                let target_node = resolve_node_id(&cli.socket, &to).await?;
                LocalRequest::WsSync { ws_id, target_node }
            }
            WsCmd::Merge { src_ws, dst_ws } => LocalRequest::WsMerge { src_ws, dst_ws },
            WsCmd::Rollback { ws_id, snap_id } => LocalRequest::WsRollback { ws_id, snap_id },
        },
        Command::Infer { sub } => match sub {
            InferCmd::Start {
                pool_id,
                tier,
                model,
                arch,
                backend,
                slots,
                ctx,
                endpoint_url,
                model_path,
                rpc,
            } => LocalRequest::InferStartPool(Box::new(InferPoolSpec {
                pool_id,
                tier: tier.into(),
                model_slug: model,
                arch: arch.into(),
                backend: backend.into(),
                slots,
                ctx_size: ctx,
                endpoint_url,
                rpc_endpoints: rpc,
                model_path,
            })),
            InferCmd::Stop { pool_id } => LocalRequest::InferStopPool { pool_id },
            InferCmd::List => LocalRequest::InferListPools,
            InferCmd::Ask {
                tenant,
                tier,
                priority,
                model,
                max_tokens,
                prompt,
            } => {
                let tenant_id = resolve_tenant_id(&cli.socket, &tenant).await?;
                LocalRequest::InferAsk(Box::new(InferRequest {
                    tenant_id,
                    job_id: None,
                    tier: tier.into(),
                    priority: priority.into(),
                    model_hint: model,
                    messages: vec![ChatMessage {
                        role: "user".into(),
                        content: prompt,
                    }],
                    max_tokens,
                    temperature_tenths: None,
                }))
            }
        },
        Command::Exec { sub } => match sub {
            ExecCmd::Run {
                tenant,
                ws,
                node,
                sandbox,
                priority,
                egress,
                timeout_secs,
                mem_mib,
                command,
            } => {
                let tenant_id = resolve_tenant_id(&cli.socket, &tenant).await?;
                let target_node = match node {
                    Some(n) => Some(resolve_node_id(&cli.socket, &n).await?),
                    None => None,
                };
                LocalRequest::ExecRun {
                    req: Box::new(ExecRequest {
                        contract_version: tarski_proto::EXEC_CONTRACT_VERSION,
                        tenant_id,
                        job_id: None,
                        attempt: None,
                        workspace_id: ws,
                        command,
                        sandbox: sandbox.into(),
                        priority: priority.into(),
                        resources: None,
                        inputs: Vec::new(),
                        outputs: Vec::new(),
                        egress_allow: egress,
                        timeout_secs,
                        memory_max_mib: mem_mib,
                        env: Vec::new(),
                    }),
                    target_node,
                }
            }
        },
        Command::Sched => LocalRequest::SchedStatus,
        Command::Tenant { sub } => match sub {
            TenantCmd::Create {
                name,
                vram_mib,
                storage_gib,
                weight,
            } => LocalRequest::CreateTenant {
                name,
                quota_vram_mib: vram_mib,
                quota_storage_gib: storage_gib,
                priority_weight: weight,
            },
            TenantCmd::List => LocalRequest::ListTenants,
        },
        Command::Job { sub } => match sub {
            JobCmd::Create {
                tenant,
                title,
                prompt,
                channel,
            } => {
                let tenant_id = resolve_tenant_id(&cli.socket, &tenant).await?;
                LocalRequest::CreateJob {
                    tenant_id,
                    title,
                    prompt,
                    channel: channel.into(),
                }
            }
            JobCmd::Amend {
                job_id,
                text,
                channel,
            } => LocalRequest::AmendJob {
                job_id,
                text,
                channel: channel.into(),
            },
            JobCmd::Inspect { job_id } => LocalRequest::GetJob { job_id },
            JobCmd::List { tenant } => {
                let tenant_id = match tenant {
                    Some(t) => Some(resolve_tenant_id(&cli.socket, &t).await?),
                    None => None,
                };
                LocalRequest::ListJobs { tenant_id }
            }
            JobCmd::Cancel { job_id, reason } => LocalRequest::CancelJob { job_id, reason },
        },
        Command::Revoke { reason } => LocalRequest::RevokeEpoch { reason },
    };

    let resp = call_daemon(&cli.socket, req).await?;
    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&resp).map_err(|e| e.to_string())?
        );
        return if matches!(resp, LocalResponse::Error(_)) {
            Err("daemon returned error".into())
        } else {
            Ok(())
        };
    }

    match resp {
        LocalResponse::Status(s) => {
            println!("Node:       {} ({})", s.node_name, s.node_id.short());
            println!("Cluster:    {}", s.cluster_id.short());
            println!(
                "Endpoints:  ctrl={} | cas={} | openai=http://{}",
                s.ctrl_addr,
                s.cas_addr,
                s.http_addr.as_deref().unwrap_or("-")
            );
            println!(
                "Raft:       {} | term={} | applied={:?} | leader={}",
                s.raft_state,
                s.current_term,
                s.last_applied_index,
                s.leader_id
                    .map(|l| l.short())
                    .unwrap_or_else(|| "none".into())
            );
            println!(
                "Quorum:     {} voter(s), {} learner(s) | rev_epoch={}",
                s.voters.len(),
                s.learners.len(),
                s.rev_epoch
            );
            if let Some(rss) = s.rss_kib {
                println!("Daemon RSS: {:.1} MiB ({} KiB)", rss as f64 / 1024.0, rss);
            }
            if !s.nodes.is_empty() {
                println!("Nodes:");
                for n in &s.nodes {
                    let tel = s.telemetry.iter().find(|t| t.node_id == n.node_id);
                    let phys = match tel {
                        Some(t) => {
                            let temp_str = match t.temp_soc_c {
                                Some(c) => format!("{c:.1}C"),
                                None => t.thermal_pressure.clone(),
                            };
                            let rss_str = t
                                .daemon_rss_kib
                                .map(|k| format!("{:.1}MiB", k as f64 / 1024.0))
                                .unwrap_or_else(|| "-".into());
                            format!(
                                " | [{:?}] RAM {}/{} MiB VRAM={}MiB load={:.2} therm={} rss={}",
                                t.storm_state,
                                t.mem_avail_mib,
                                t.mem_total_mib,
                                t.vram_budget_mib,
                                t.cpu_load_1m,
                                temp_str,
                                rss_str
                            )
                        }
                        None => String::new(),
                    };
                    println!(
                        "  - {} ({}) [{}] {:?} {:?}/{:?} cow={:?}{}",
                        n.name,
                        n.node_id.short(),
                        n.ctrl_addr,
                        n.raft_role,
                        n.profile.os,
                        n.profile.arch,
                        n.profile.cow_fs,
                        phys
                    );
                    if let Some(t) = tel {
                        for l in &t.links {
                            println!(
                                "      link {} ({:?}) mtu={} up={} ip={} rdma={} rx={} tx={} err={}",
                                l.iface,
                                l.kind,
                                l.mtu,
                                l.link_up,
                                l.ip.as_deref().unwrap_or("-"),
                                l.rdma_device.as_deref().unwrap_or("-"),
                                fmt_bytes(l.rx_bytes),
                                fmt_bytes(l.tx_bytes),
                                l.rx_errors + l.rx_drops
                            );
                        }
                    }
                }
            }
        }
        LocalResponse::JoinToken {
            token,
            role,
            expires_at_ms,
            ..
        } => {
            println!("Join token ({:?}, expires_ms={}):", role, expires_at_ms);
            println!("{token}");
        }
        LocalResponse::Ok => println!("OK"),
        LocalResponse::FabricPlan(plan) => {
            if plan.links.is_empty() {
                println!("Single-node cluster (add >= 2 nodes for USB4 daisy-chain hops).");
            } else {
                println!("USB4 Point-to-Point Daisy-Chain Plan:");
                for h in &plan.links {
                    println!(
                        "  Hop {}: {} ({}) <--> {} ({}) [{}] mtu={} {}",
                        h.hop_index,
                        h.left_name,
                        h.left_ip,
                        h.right_name,
                        h.right_ip,
                        h.subnet,
                        h.mtu,
                        h.rdma_mode
                    );
                }
            }
            if !plan.static_routes.is_empty() {
                println!("Static Daisy-Chain Routes:");
                for (nid, routes) in &plan.static_routes {
                    for r in routes {
                        println!("  {}: {}", nid.short(), r);
                    }
                }
            }
        }
        LocalResponse::FabricTuneResult { commands, applied } => {
            println!(
                "# Tarski OS Linux USB4 Tuning ({})",
                if applied { "APPLIED" } else { "dry-run" }
            );
            for c in commands {
                println!("{c}");
            }
        }
        LocalResponse::CasImported(b) => {
            println!(
                "Imported CAS blob {} | size={} ({} chunks) | slug={}",
                b.manifest_digest,
                fmt_bytes(b.total_bytes),
                b.chunk_count,
                b.slug.as_deref().unwrap_or("-")
            );
        }
        LocalResponse::CasBlobs(list) => {
            if list.is_empty() {
                println!("(no CAS blobs cached)");
            }
            for b in list {
                let holders: Vec<String> = b.holders.iter().map(|n| n.short()).collect();
                println!(
                    "{}  {}  chunks={}  local={}  slug={}  holders=[{}]",
                    b.manifest_digest,
                    fmt_bytes(b.total_bytes),
                    b.chunk_count,
                    b.local_present,
                    b.slug.as_deref().unwrap_or("-"),
                    holders.join(",")
                );
            }
        }
        LocalResponse::CasPulled(r) => {
            println!(
                "Pulled {} | total={} | transferred={} ({} fetched, {} reused) | {} ms ({:.1} MB/s)",
                r.manifest_digest,
                fmt_bytes(r.total_bytes),
                fmt_bytes(r.transferred_bytes),
                r.chunks_fetched,
                r.chunks_reused,
                r.elapsed_ms,
                r.throughput_mb_s
            );
            if let Some(p) = r.materialized_path {
                println!("Materialized (CoW): {p}");
            }
        }
        LocalResponse::Workspace(w) => {
            println!(
                "Workspace {} ({}) | tenant={} | head_snap={}",
                w.id,
                w.name,
                w.tenant_id,
                w.head_snap_id
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "none".into())
            );
        }
        LocalResponse::Workspaces(list) => {
            for w in list {
                println!(
                    "{}  {}  tenant={}  head={}",
                    w.id,
                    w.name,
                    w.tenant_id,
                    w.head_snap_id
                        .map(|s| s.to_string())
                        .unwrap_or_else(|| "none".into())
                );
            }
        }
        LocalResponse::WorkspacePath(p) => println!("{p}"),
        LocalResponse::WorkspaceSnap(s) => {
            println!(
                "Snapshot {} | ws={} | label={} | files={} ({}) | manifest={}",
                s.snap_id,
                s.workspace_id,
                s.label,
                s.file_count,
                fmt_bytes(s.total_bytes),
                s.manifest_digest
            );
        }
        LocalResponse::WorkspaceSnaps(list) => {
            for s in list {
                println!(
                    "{}  label={}  parent={}  files={}  size={}",
                    s.snap_id,
                    s.label,
                    s.parent_snap_id
                        .map(|p| p.to_string())
                        .unwrap_or_else(|| "-".into()),
                    s.file_count,
                    fmt_bytes(s.total_bytes)
                );
            }
        }
        LocalResponse::WorkspaceDiff(entries) => {
            if entries.is_empty() {
                println!("(no differences)");
            }
            for e in entries {
                println!("  {:?}  {}", e.kind, e.path);
            }
        }
        LocalResponse::WorkspaceSynced(r) => {
            println!(
                "Synced ws={} snap={} -> {} | files={} (changed={}) | chunks sent={} skipped={} | sent={} / {} | {} ms ({:.1} MB/s)",
                r.workspace_id,
                r.snap_id,
                r.target_node.short(),
                r.total_files,
                r.changed_files,
                r.chunks_sent,
                r.chunks_skipped,
                fmt_bytes(r.bytes_sent),
                fmt_bytes(r.total_bytes),
                r.elapsed_ms,
                r.throughput_mb_s
            );
        }
        LocalResponse::WorkspaceMerged(r) => {
            println!(
                "Merged {} -> {} (lca={:?}, merged_snap={:?})",
                r.src_ws, r.dst_ws, r.lca_snap, r.merged_snap
            );
            println!(
                "  applied ({}): {:?}",
                r.applied_files.len(),
                r.applied_files
            );
            if !r.conflicts.is_empty() {
                println!("  CONFLICTS ({}):", r.conflicts.len());
                for c in &r.conflicts {
                    println!("    ! {}", c.path);
                }
            }
        }
        LocalResponse::Tenant(t) => {
            println!(
                "Tenant {} ({}) | vram={} MiB | storage={} GiB | weight={}",
                t.name, t.id, t.quota_vram_mib, t.quota_storage_gib, t.priority_weight
            );
        }
        LocalResponse::Tenants(list) => {
            for t in list {
                println!(
                    "{}  {}  vram={}MiB  storage={}GiB  weight={}",
                    t.id, t.name, t.quota_vram_mib, t.quota_storage_gib, t.priority_weight
                );
            }
        }
        LocalResponse::Job(job) => {
            println!(
                "Job {} | tenant={} | status={:?} | title={}",
                job.id, job.tenant_id, job.status, job.title
            );
            for ev in &job.events {
                println!("  #{} [{}] {:?}", ev.seq, ev.ts_ms, ev.kind);
            }
        }
        LocalResponse::Jobs(jobs) => {
            for j in jobs {
                println!(
                    "{}  {:?}  events={}  {}",
                    j.id,
                    j.status,
                    j.events.len(),
                    j.title
                );
            }
        }
        LocalResponse::Revoked { rev_epoch } => {
            println!("Revoked active capability tokens; new cluster rev_epoch={rev_epoch}");
        }
        LocalResponse::InferPool(p) => {
            println!(
                "Pool {} | tier={:?} | model={} | running={} | url={} | slots={}/{} | kv_erases={}",
                p.spec.pool_id,
                p.spec.tier,
                p.spec.model_slug,
                p.running,
                p.endpoint_url,
                p.active_slots,
                p.spec.slots,
                p.kv_erases_performed
            );
        }
        LocalResponse::InferPools(list) => {
            if list.is_empty() {
                println!("(no resident inference pools)");
            }
            for p in list {
                println!(
                    "{}  tier={:?}  model={}  running={}  url={}  reqs={}  kv_erases={}",
                    p.spec.pool_id,
                    p.spec.tier,
                    p.spec.model_slug,
                    p.running,
                    p.endpoint_url,
                    p.total_requests,
                    p.kv_erases_performed
                );
            }
        }
        LocalResponse::InferReplied(r) => {
            println!(
                "[pool={} model={} {}ms {:.1}tok/s kv_erased={}]",
                r.pool_id, r.model, r.elapsed_ms, r.tok_per_sec, r.slot_erased_for_tenant_isolation
            );
            println!("{}", r.content);
        }
        LocalResponse::ExecCompleted(r) => {
            println!(
                "[node={} sandbox={} exit={} {}ms timed_out={} snap={}]",
                r.executed_on.short(),
                r.sandbox_used,
                r.exit_code,
                r.elapsed_ms,
                r.timed_out,
                r.output_snap_id
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| "-".into())
            );
            if !r.stdout.is_empty() {
                print!("{}", r.stdout);
            }
            if !r.stderr.is_empty() {
                eprint!("{}", r.stderr);
            }
            if r.exit_code != 0 {
                return Err(format!(
                    "sandboxed command exited with status {}",
                    r.exit_code
                ));
            }
        }
        LocalResponse::SchedSnapshot(snaps) => {
            println!("Cluster Storm Scheduler & Capacity Inventory Snapshot:");
            for s in snaps {
                let age = s
                    .telemetry_age_ms
                    .map(|ms| format!("{ms}ms"))
                    .unwrap_or_else(|| "none".into());
                let excl = s
                    .exclusion_reason
                    .as_deref()
                    .map(|r| format!(" | excl={r}"))
                    .unwrap_or_default();
                println!(
                    "  - {} ({}) [{:?}/{:?}] age={} schedulable={} | vCPU={}/{} DRAM_BW={}/{} | RAM_avail={}MiB (rsv={}MiB) | scratch={}MiB | VRAM={}MiB | exec={} infer={} excl_lock={}{}",
                    s.node_name,
                    s.node_id.short(),
                    s.readiness,
                    s.storm_state,
                    age,
                    s.schedulable,
                    s.reserved_vcpus,
                    s.host_cpus,
                    s.dram_bw_used,
                    s.dram_bw_budget,
                    s.mem_avail_mib,
                    s.reserved_mem_mib,
                    s.scratch_avail_mib,
                    s.vram_budget_mib,
                    s.active_exec_jobs,
                    s.active_infer_pools,
                    s.exclusive_host_held,
                    excl
                );
            }
        }
        LocalResponse::Error(e) => return Err(e),
    }
    Ok(())
}
