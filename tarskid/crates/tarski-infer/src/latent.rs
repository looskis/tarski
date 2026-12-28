use serde::{Deserialize, Serialize};

/// Magic bytes identifying a Tarski Direction-C continuous latent wire packet (`TARSKIL1`).
pub const LATENT_PACKET_MAGIC: [u8; 8] = *b"TARSKIL1";
/// Default number of Perceiver-compressed latent thought vectors per hop (`M = 16`).
pub const DEFAULT_LATENT_TOKENS: u16 = 16;
/// Default bridge latent width (`d_bridge = 1024` -> `16 * 1024 * 2 B = 32,768 B` BF16).
pub const DEFAULT_BRIDGE_DIM: u16 = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum LatentDType {
    Bf16 = 1,
    Fp16 = 2,
    Fp32 = 3,
}

impl LatentDType {
    pub const fn bytes_per_elem(self) -> usize {
        match self {
            Self::Bf16 | Self::Fp16 => 2,
            Self::Fp32 => 4,
        }
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            1 => Some(Self::Bf16),
            2 => Some(Self::Fp16),
            3 => Some(Self::Fp32),
            _ => None,
        }
    }
}

/// Compact fixed-size header for transferring compressed mid-layer (`L/2`, `3L/4`, `L-1`)
/// latent thought packets across heterogeneous nodes over 40 Gbps USB4 / RoCEv2.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentPacketHeader {
    pub source_family_hash: u32,
    pub target_family_hash: u32,
    pub m_latents: u16,
    pub d_bridge: u16,
    pub dtype: LatentDType,
    /// Silent continuous loop iteration index (`K = 1..=3`, `0` = raw unbridged).
    pub loop_step: u8,
    /// Transformer layer indices tapped on the source model (e.g. `[18, 27, 35]`).
    pub tap_layers: [u16; 3],
    pub payload_checksum: u64,
}

impl LatentPacketHeader {
    pub const WIRE_SIZE: usize = 36;

    pub fn expected_payload_bytes(&self) -> usize {
        (self.m_latents as usize) * (self.d_bridge as usize) * self.dtype.bytes_per_elem()
    }
}

/// Complete continuous latent packet exchanged between heterogeneous model families
/// (`32 KB` BF16 by default — `~6.5 us` wire serialization time at 40 Gbps USB4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LatentPacket {
    pub header: LatentPacketHeader,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentPacketShape {
    pub m_latents: u16,
    pub d_bridge: u16,
    pub dtype: LatentDType,
    pub loop_step: u8,
    pub tap_layers: [u16; 3],
}

impl LatentPacket {
    pub fn new(
        source_family: &str,
        target_family: &str,
        shape: LatentPacketShape,
        payload: Vec<u8>,
    ) -> Result<Self, String> {
        let expected =
            (shape.m_latents as usize) * (shape.d_bridge as usize) * shape.dtype.bytes_per_elem();
        if payload.len() != expected {
            return Err(format!(
                "latent payload size mismatch: got {} bytes, expected {expected} ({}x{} {:?})",
                payload.len(),
                shape.m_latents,
                shape.d_bridge,
                shape.dtype
            ));
        }
        let header = LatentPacketHeader {
            source_family_hash: fnv1a_32(source_family.as_bytes()),
            target_family_hash: fnv1a_32(target_family.as_bytes()),
            m_latents: shape.m_latents,
            d_bridge: shape.d_bridge,
            dtype: shape.dtype,
            loop_step: shape.loop_step,
            tap_layers: shape.tap_layers,
            payload_checksum: fnv1a_64(&payload),
        };
        Ok(Self { header, payload })
    }

    /// Encode header + payload into a single contiguous wire frame.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(LatentPacketHeader::WIRE_SIZE + self.payload.len());
        out.extend_from_slice(&LATENT_PACKET_MAGIC);
        out.extend_from_slice(&self.header.source_family_hash.to_le_bytes());
        out.extend_from_slice(&self.header.target_family_hash.to_le_bytes());
        out.extend_from_slice(&self.header.m_latents.to_le_bytes());
        out.extend_from_slice(&self.header.d_bridge.to_le_bytes());
        out.push(self.header.dtype as u8);
        out.push(self.header.loop_step);
        for l in self.header.tap_layers {
            out.extend_from_slice(&l.to_le_bytes());
        }
        out.extend_from_slice(&self.header.payload_checksum.to_le_bytes());
        debug_assert_eq!(out.len(), LatentPacketHeader::WIRE_SIZE);
        out.extend_from_slice(&self.payload);
        out
    }

    /// Decode and integrity-check a wire frame.
    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < LatentPacketHeader::WIRE_SIZE {
            return Err(format!(
                "truncated latent packet: {} < {} header bytes",
                bytes.len(),
                LatentPacketHeader::WIRE_SIZE
            ));
        }
        if bytes[0..8] != LATENT_PACKET_MAGIC {
            return Err("invalid latent packet magic".into());
        }
        let source_family_hash = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let target_family_hash = u32::from_le_bytes(bytes[12..16].try_into().unwrap());
        let m_latents = u16::from_le_bytes(bytes[16..18].try_into().unwrap());
        let d_bridge = u16::from_le_bytes(bytes[18..20].try_into().unwrap());
        let dtype = LatentDType::from_u8(bytes[20])
            .ok_or_else(|| format!("unknown latent dtype tag {}", bytes[20]))?;
        let loop_step = bytes[21];
        let tap_layers = [
            u16::from_le_bytes(bytes[22..24].try_into().unwrap()),
            u16::from_le_bytes(bytes[24..26].try_into().unwrap()),
            u16::from_le_bytes(bytes[26..28].try_into().unwrap()),
        ];
        let payload_checksum = u64::from_le_bytes(bytes[28..36].try_into().unwrap());

        let header = LatentPacketHeader {
            source_family_hash,
            target_family_hash,
            m_latents,
            d_bridge,
            dtype,
            loop_step,
            tap_layers,
            payload_checksum,
        };
        let payload = bytes[LatentPacketHeader::WIRE_SIZE..].to_vec();
        let expected = header.expected_payload_bytes();
        if payload.len() != expected {
            return Err(format!(
                "latent payload length mismatch: got {}, expected {expected}",
                payload.len()
            ));
        }
        let actual_cksum = fnv1a_64(&payload);
        if actual_cksum != header.payload_checksum {
            return Err(format!(
                "latent packet checksum mismatch: expected {:#x}, got {:#x}",
                header.payload_checksum, actual_cksum
            ));
        }
        Ok(Self { header, payload })
    }

    /// Estimate pure serialization wire time in microseconds over a link of `link_gbps` Gbps.
    pub fn estimated_wire_us(&self, link_gbps: f64) -> f64 {
        if link_gbps <= 0.0 {
            return 0.0;
        }
        let total_bits = ((LatentPacketHeader::WIRE_SIZE + self.payload.len()) * 8) as f64;
        total_bits / (link_gbps * 1_000.0)
    }
}

/// Declarative bridge descriptor attaching a trained Perceiver/KV-prefix adapter between two
/// heterogeneous resident pools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentBridgeSpec {
    pub bridge_id: String,
    pub source_family: String,
    pub target_family: String,
    pub m_latents: u16,
    pub d_bridge: u16,
    pub dtype: LatentDType,
    pub max_silent_loops: u8,
    pub weights_path: String,
}

fn fnv1a_32(data: &[u8]) -> u32 {
    let mut h: u32 = 0x811c9dc5;
    for &b in data {
        h ^= b as u32;
        h = h.wrapping_mul(0x01000193);
    }
    h
}

fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_32kb_bf16_latent_packet_and_detects_corruption() {
        let payload = vec![0x3Cu8; 16 * 1024 * 2]; // exact 32,768 bytes
        let pkt = LatentPacket::new(
            "qwen3-4b",
            "phi-4-mini-reasoning",
            LatentPacketShape {
                m_latents: DEFAULT_LATENT_TOKENS,
                d_bridge: DEFAULT_BRIDGE_DIM,
                dtype: LatentDType::Bf16,
                loop_step: 2,
                tap_layers: [18, 27, 35],
            },
            payload,
        )
        .unwrap();

        let wire = pkt.encode();
        assert_eq!(wire.len(), LatentPacketHeader::WIRE_SIZE + 32_768);
        assert!(pkt.estimated_wire_us(40.0) < 10.0);

        let decoded = LatentPacket::decode(&wire).unwrap();
        assert_eq!(decoded, pkt);

        // Flip 1 bit in payload -> checksum MUST reject!
        let mut tampered = wire;
        tampered[100] ^= 0x01;
        assert!(LatentPacket::decode(&tampered).is_err());
    }
}
