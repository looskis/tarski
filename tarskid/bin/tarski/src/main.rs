use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use tarski_proto::{
    JobChannel, JobId, LocalRequest, LocalResponse, NodeId, RaftRole, TenantId, read_frame,
    write_frame,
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

#[derive(Debug, Parser)]
#[command(name = "tarski", about = "Tarski OS cluster & swarm CLI")]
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
    /// Show node, Raft quorum, membership, revocation epoch, and RSS telemetry.
    Status,
    /// Cluster enrollment and Raft membership management.
    Cluster {
        #[command(subcommand)]
        sub: ClusterCmd,
    },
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
    Promote {
        node_id: NodeId,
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

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let res = run(cli).await;
    if let Err(e) = res {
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
            println!("Address:    {}", s.ctrl_addr);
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
                    println!(
                        "  - {} ({}) [{}] {:?} {:?}/{:?}",
                        n.name,
                        n.node_id.short(),
                        n.ctrl_addr,
                        n.raft_role,
                        n.profile.os,
                        n.profile.arch
                    );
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
        LocalResponse::Error(e) => return Err(e),
    }
    Ok(())
}
