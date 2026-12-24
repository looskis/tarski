use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use tarski_proto::{ClusterId, NodeId, NodeRole, RaftRole};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeConfig {
    pub node_id: NodeId,
    pub node_name: String,
    pub cluster_id: ClusterId,
    pub listen_addr: String,
    pub role: NodeRole,
    pub initial_raft_role: RaftRole,
    pub bootstrap_single_node: bool,
    pub has_ca: bool,
    #[serde(default)]
    pub seed_leader: Option<(NodeId, String)>,
}

impl NodeConfig {
    pub fn path(data_dir: &Path) -> PathBuf {
        data_dir.join("node.json")
    }

    pub fn identity_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("identity")
    }

    pub fn meta_dir(data_dir: &Path) -> PathBuf {
        data_dir.join("meta")
    }

    pub fn socket_path(data_dir: &Path) -> PathBuf {
        data_dir.join("tarskid.sock")
    }

    pub fn save(&self, data_dir: &Path) -> std::io::Result<()> {
        fs::create_dir_all(data_dir)?;
        let raw = serde_json::to_string_pretty(self)
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        fs::write(Self::path(data_dir), raw)
    }

    pub fn load(data_dir: &Path) -> std::io::Result<Self> {
        let raw = fs::read_to_string(Self::path(data_dir))?;
        serde_json::from_str(&raw).map_err(|e| std::io::Error::other(e.to_string()))
    }
}
