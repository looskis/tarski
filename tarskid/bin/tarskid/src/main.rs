use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use tarski_proto::NodeRole;
use tarskid::{DaemonHandle, init_cluster, join_cluster};
use tracing_subscriber::EnvFilter;

#[derive(Copy, Clone, Debug, ValueEnum)]
enum RoleArg {
    Workstation,
    Worker,
}

impl From<RoleArg> for NodeRole {
    fn from(r: RoleArg) -> Self {
        match r {
            RoleArg::Workstation => NodeRole::Workstation,
            RoleArg::Worker => NodeRole::Worker,
        }
    }
}

#[derive(Debug, Parser)]
#[command(name = "tarskid", about = "Tarski OS native multi-plane swarm daemon")]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Initialize a new cluster (Cluster Root CA, Ed25519 identity, mTLS cert, Raft store).
    Init {
        #[arg(long, default_value = "/var/lib/tarski")]
        data_dir: PathBuf,
        #[arg(long, default_value = "tarski-node-1")]
        name: String,
        #[arg(long, default_value = "127.0.0.1:7420")]
        listen: String,
        #[arg(long, value_enum, default_value = "worker")]
        role: RoleArg,
    },
    /// Enroll into an existing Tarski cluster using a single-use pinned join token.
    Join {
        #[arg(long, default_value = "/var/lib/tarski")]
        data_dir: PathBuf,
        #[arg(long, default_value = "tarski-node-2")]
        name: String,
        #[arg(long, default_value = "127.0.0.1:7421")]
        listen: String,
        #[arg(long)]
        token: String,
        #[arg(long, value_enum, default_value = "worker")]
        role: RoleArg,
    },
    /// Run the daemon until SIGINT/SIGTERM.
    Run {
        #[arg(long, default_value = "/var/lib/tarski")]
        data_dir: PathBuf,
        #[arg(long)]
        listen: Option<String>,
    },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Command::Init {
            data_dir,
            name,
            listen,
            role,
        } => {
            let cfg = init_cluster(&data_dir, &name, &listen, role.into())?;
            println!("Initialized Tarski cluster:");
            println!("  cluster_id: {}", cfg.cluster_id);
            println!("  node_id:    {}", cfg.node_id);
            println!("  listen:     {}", cfg.listen_addr);
            println!("  data_dir:   {}", data_dir.display());
            println!(
                "Start daemon with: tarskid run --data-dir {}",
                data_dir.display()
            );
        }
        Command::Join {
            data_dir,
            name,
            listen,
            token,
            role,
        } => {
            let cfg = join_cluster(&data_dir, &name, &listen, &token, role.into()).await?;
            println!("Enrolled into Tarski cluster:");
            println!("  cluster_id: {}", cfg.cluster_id);
            println!("  node_id:    {}", cfg.node_id);
            println!("  raft_role:  {:?}", cfg.initial_raft_role);
            println!("  listen:     {}", cfg.listen_addr);
            println!(
                "Start daemon with: tarskid run --data-dir {}",
                data_dir.display()
            );
        }
        Command::Run { data_dir, listen } => {
            let handle = DaemonHandle::start(&data_dir, listen.as_deref()).await?;
            wait_for_shutdown_signal().await?;
            tracing::info!("received shutdown signal, draining tarskid...");
            handle.shutdown().await?;
        }
    }
    Ok(())
}

async fn wait_for_shutdown_signal() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate())?;
        tokio::select! {
            res = tokio::signal::ctrl_c() => { res?; }
            _ = sigterm.recv() => {}
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        tokio::signal::ctrl_c().await?;
        Ok(())
    }
}
