pub mod backend;
pub mod engine;
pub mod fastcdc;

pub use backend::{CowDirBackend, detect_backend};
pub use engine::{WorkspaceEngine, WorkspaceError, diff_manifests, find_lca_snapshot};
pub use fastcdc::chunk_bytes;
