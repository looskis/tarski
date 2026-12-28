pub mod cascade;
pub mod gateway;
pub mod http_client;
pub mod latent;
pub mod manager;
pub mod profile;
pub mod slots;

pub use cascade::{
    CascadeConfig, CascadeOutcome, CascadeTelemetry, PeerCapabilityProfile, SwarmRoutingDecision,
    TokenUncertainty, run_uncertainty_cascade, select_orthogonal_peers,
};
pub use gateway::{ClusterInferRouter, OpenAiGateway};
pub use latent::{
    DEFAULT_BRIDGE_DIM, DEFAULT_LATENT_TOKENS, LATENT_PACKET_MAGIC, LatentBridgeSpec, LatentDType,
    LatentPacket, LatentPacketHeader, LatentPacketShape,
};
pub use manager::{InferError, InferenceManager};
pub use profile::{LlamaLaunchPlan, build_llama_server_plan};
pub use slots::{SlotAllocation, SlotTable};
